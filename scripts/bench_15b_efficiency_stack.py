r"""Controlled 8GB RTX 5060 Ti A/B Benchmark of Training-Efficiency Levers for `星明かり-15B`.

Before spending cloud budget on H100, empirically compares 4 training stacks under identical
seed, model (`SeiritsuFractalLM` 12-layer proxy), token budget, and held-out validation sets
(in-domain held-out arXiv GOLD + out-of-domain WikiText-2 Test):

  [A] Baseline : AdamW (lr=6e-4, cosine) + standard CE
  [B] Muon     : 5-step Newton-Schulz Muon on 2D matrices (lr=2e-2, 1st-moment only -> ~50% less opt VRAM)
                 + AdamW on 1D/embeddings
  [C] Muon+WSD+LN : [B] + LayerNorm 1/sqrt(layer_idx) stabilization + Warmup-Stable-Decay (WSD)
  [D] Muon+WSD+LN+Rho1 : [C] + Rho-1 top-65% excess-loss token selection (zero easy-token waste)

Outputs exact held-out Val CE (arXiv + WikiText-2), Peak VRAM, Optimizer State MB, and Wall-Clock sec.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPO_ROOT / "data/real_arxiv_2m/corpus_2m_GOLD.txt"
WT2_PATH = REPO_ROOT / "data/public_benchmarks_cache/wikitext2_test.txt"
TOK_PATH = REPO_ROOT / "models/Hoshiakari-4B-Distill-v1/tokenizer.json"
OUT_JSON = REPO_ROOT / "models/Hoshiakari-4B-Distill-v1/bench_15b_efficiency_ab.json"


@torch.no_grad()
def newton_schulz_5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Muon 2025/2026 standard)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class HybridMuonAdamW:
    """Muon (Newton-Schulz orthogonalized momentum, 1st moment only) for 2D hidden weights
    + AdamW for embeddings, lm_head, norms, and 1D gates."""

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 2.0e-2,
        lr_adam: float = 6.0e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
    ) -> None:
        self.lr_muon_base = lr_muon
        self.lr_adam_base = lr_adam
        self.momentum = momentum
        self.weight_decay = weight_decay

        self.muon_params: List[nn.Parameter] = []
        self.adam_params: List[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_emb_or_head = ("embed" in name) or ("lm_head" in name) or ("over_enc" in name)
            if p.ndim == 2 and not is_emb_or_head and min(p.shape) >= 64:
                self.muon_params.append(p)
            else:
                self.adam_params.append(p)

        self.muon_buf: Dict[int, torch.Tensor] = {}
        self.adam = torch.optim.AdamW(self.adam_params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=weight_decay)

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr_mult: float) -> None:
        for pg in self.adam.param_groups:
            pg["lr"] = self.lr_adam_base * lr_mult
        self.adam.step()

        lr_m = self.lr_muon_base * lr_mult
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            pid = id(p)
            buf = self.muon_buf.get(pid)
            if buf is None:
                buf = torch.zeros_like(g)
                self.muon_buf[pid] = buf
            buf.mul_(self.momentum).add_(g)
            # Nesterov lookahead + Newton-Schulz orthogonalization + RMS aspect scaling
            u = g + self.momentum * buf
            orth = newton_schulz_5(u, steps=5).to(p.dtype)
            scale = max(1.0, p.shape[0] / max(1.0, float(p.shape[1]))) ** 0.5
            if self.weight_decay > 0.0:
                p.mul_(1.0 - lr_m * self.weight_decay)
            p.add_(orth, alpha=-lr_m * scale)

    def state_bytes(self) -> int:
        # Muon: 1 buffer per param (BF16 = 2 bytes); AdamW: 2 buffers (FP32 = 8 bytes)
        m_bytes = sum(b.numel() * b.element_size() for b in self.muon_buf.values())
        a_bytes = sum(
            v.numel() * v.element_size()
            for st in self.adam.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        return m_bytes + a_bytes


def apply_ln_depth_scaling(model: SeiritsuFractalLM) -> None:
    """LayerNorm 1/sqrt(layer_idx) stabilization for deep 15B stacks (prevents deep residual variance blowup)."""
    with torch.no_grad():
        for idx, blk in enumerate(model.core_blocks, start=1):
            s = 1.0 / math.sqrt(float(idx))
            for name, m in blk.named_modules():
                if hasattr(m, "weight") and isinstance(m.weight, torch.Tensor) and m.weight.ndim == 1 and "norm" in name.lower():
                    m.weight.mul_(s)


def build_proxy_model(dev: torch.device, seed: int = 2026) -> SeiritsuFractalLM:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = SeiritsuFractalConfig(
        vocab_size=49152,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=384,
        d_core=512,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=12,
        l1_heads=6,
        l1_kv_heads=2,
        core_heads=8,
        core_kv_heads=2,
        max_fractal_levels=3,
        use_salience_chunker=True,
        enable_parallel_l1=False,
        tie_word_embeddings=True,
    )
    return SeiritsuFractalLM(cfg).to(device=dev, dtype=torch.bfloat16)


@torch.no_grad()
def eval_ce(model: SeiritsuFractalLM, ids: torch.Tensor, dev: torch.device, seq_len: int = 256, max_chunks: int = 24) -> float:
    model.eval()
    n = min(max_chunks, ids.numel() // seq_len)
    tot, cnt = 0.0, 0
    for i in range(n):
        x = ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(x, max_depth=3, return_aux=False)
            logits = model.lm_head(out["hidden_states"]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1))
        tot += float(loss.item())
        cnt += 1
    model.train()
    return tot / max(1, cnt)


def lr_schedule(step: int, total: int, mode: str) -> float:
    warm = max(1, int(total * 0.08))
    if step <= warm:
        return step / float(warm)
    if mode == "wsd":
        # Warmup-Stable-Decay (8% warmup, 67% flat peak, 25% steep cosine decay)
        decay_start = int(total * 0.75)
        if step <= decay_start:
            return 1.0
        prog = (step - decay_start) / max(1, total - decay_start)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    prog = (step - warm) / max(1, total - warm)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def run_trial(
    name: str,
    use_muon: bool,
    use_wsd: bool,
    use_ln_scale: bool,
    rho1_keep: float,
    train_ids: torch.Tensor,
    val_arxiv: torch.Tensor,
    val_wt2: torch.Tensor,
    dev: torch.device,
    steps: int = 160,
    bsz: int = 4,
    seq_len: int = 256,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = build_proxy_model(dev, seed=2026)
    if use_ln_scale:
        apply_ln_depth_scaling(model)
    n_params = sum(p.numel() for p in model.parameters())

    if use_muon:
        opt = HybridMuonAdamW(model, lr_muon=2.0e-2, lr_adam=6.0e-4, momentum=0.95, weight_decay=0.01)
    else:
        adam = torch.optim.AdamW(model.parameters(), lr=6.0e-4, betas=(0.9, 0.95), weight_decay=0.01)
        opt = None

    n_blocks = train_ids.numel() // (bsz * seq_len)
    model.train()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        mult = lr_schedule(step, steps, "wsd" if use_wsd else "cosine")
        b_idx = (step - 1) % n_blocks
        chunk = train_ids[b_idx * bsz * seq_len : (b_idx + 1) * bsz * seq_len].view(bsz, seq_len).to(dev)

        if use_muon:
            opt.zero_grad()
        else:
            adam.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(chunk, max_depth=3, return_aux=False)
            logits = model.lm_head(out["hidden_states"]).float()
            ce_vec = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk.reshape(-1), reduction="none")
            if 0.0 < rho1_keep < 1.0:
                k = max(1, int(math.ceil(ce_vec.numel() * rho1_keep)))
                thresh = torch.topk(ce_vec.detach(), k=k, largest=True).values[-1]
                mask = (ce_vec.detach() >= thresh).float()
                loss = (ce_vec * mask).sum() / mask.sum().clamp_min(1.0)
            else:
                loss = ce_vec.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_muon:
            opt.step(mult)
        else:
            for pg in adam.param_groups:
                pg["lr"] = 6.0e-4 * mult
            adam.step()

    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
    if use_muon:
        opt_mb = opt.state_bytes() / 1024**2
    else:
        opt_mb = sum(
            v.numel() * v.element_size()
            for st in adam.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        ) / 1024**2

    v_arx = eval_ce(model, val_arxiv, dev, seq_len=seq_len)
    v_wt2 = eval_ce(model, val_wt2, dev, seq_len=seq_len)
    tok_s = (steps * bsz * seq_len) / sec

    print(
        f"  [{name:<22s}] Val(arXiv)={v_arx:.4f} | Val(WT2)={v_wt2:.4f} | "
        f"OptState={opt_mb:6.1f} MB | PeakVRAM={peak_gb:.2f} GB | {tok_s/1e3:.1f}K tok/s ({sec:.1f}s)",
        flush=True,
    )
    del model
    return {
        "name": name,
        "params_m": round(n_params / 1e6, 2),
        "val_arxiv_ce": round(v_arx, 4),
        "val_wt2_ce": round(v_wt2, 4),
        "opt_state_mb": round(opt_mb, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "wall_sec": round(sec, 1),
        "tok_per_sec": round(tok_s, 1),
    }


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))

    raw_arx = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")[:1_200_000]
    ids_arx = torch.tensor(tok.encode(raw_arx).ids, dtype=torch.long)
    split = int(ids_arx.numel() * 0.9)
    train_ids = ids_arx[:split]
    val_arxiv = ids_arx[split:]

    raw_wt2 = WT2_PATH.read_text(encoding="utf-8", errors="ignore")
    val_wt2 = torch.tensor(tok.encode(raw_wt2).ids, dtype=torch.long)

    print("====================================================================================")
    print(" 8GB RTX 5060 Ti A/B BENCHMARK: 15B TRAINING-EFFICIENCY STACK (12-Layer Seiritsu)")
    print("====================================================================================")
    print(f"  Train tokens: {train_ids.numel():,} | Val(arXiv): {val_arxiv.numel():,} | Val(WT2): {val_wt2.numel():,}")

    configs = [
        ("A: AdamW Baseline", False, False, False, 1.0),
        ("B: +Muon (NS-5)", True, False, False, 1.0),
        ("C: +Muon+WSD+LN", True, True, True, 1.0),
        ("D: +Muon+WSD+LN+Rho1", True, True, True, 0.65),
    ]
    results = []
    for name, m, w, l, r in configs:
        results.append(run_trial(name, m, w, l, r, train_ids, val_arxiv, val_wt2, dev))

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved A/B report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
