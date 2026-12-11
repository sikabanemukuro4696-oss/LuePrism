r"""Controlled 8GB Fixed-Wall-Clock (35s) A/B Test: `Base Muon` vs `NorMuon` vs `8-bit NorMuon`.

Directly tests the 2025-2026 Muon upgrades on top of our proven `ProgDepth (D=2 -> D=3) + WSD`
champion on the exact same 12-layer `SeiritsuFractalLM` proxy:
  [1] Base Muon (BF16 momentum) + ProgDepth
  [2] NorMuon (BF16 momentum + neuron-wise 2nd-moment EMA normalization) + ProgDepth
  [3] 8-bit NorMuon (INT8 per-row quantized momentum -> 75% less opt VRAM vs AdamW!) + ProgDepth

Measures Held-out Val(arXiv) CE, OOD Val(WT2) CE, Optimizer State MB, Peak VRAM, and Steps/35s.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from scripts.bench_15b_arch_accel_ab import build_model
from scripts.bench_15b_efficiency_stack import (
    CORPUS_PATH,
    TOK_PATH,
    WT2_PATH,
    eval_ce,
    newton_schulz_5,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "models/Hoshiakari-4B-Distill-v1/bench_normuon_8bit_ab.json"


class NorMuonOptimizer:
    """Supports Base Muon, NorMuon (neuron-wise 2nd-moment norm), and 8-bit INT8 row-quantized Muon."""

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 2.0e-2,
        lr_adam: float = 6.0e-4,
        momentum: float = 0.95,
        beta2_norm: float = 0.95,
        weight_decay: float = 0.01,
        use_normuon: bool = False,
        use_int8_momentum: bool = False,
    ) -> None:
        self.lr_muon_base = lr_muon
        self.lr_adam_base = lr_adam
        self.momentum = momentum
        self.beta2_norm = beta2_norm
        self.weight_decay = weight_decay
        self.use_normuon = use_normuon
        self.use_int8 = use_int8_momentum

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
        self.muon_scale: Dict[int, torch.Tensor] = {}
        self.neuron_v: Dict[int, torch.Tensor] = {}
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

            if self.use_int8:
                q_buf = self.muon_buf.get(pid)
                if q_buf is None:
                    buf_f = g.to(torch.bfloat16)
                else:
                    buf_f = (q_buf.to(torch.bfloat16) * self.muon_scale[pid]).mul_(self.momentum).add_(g.to(torch.bfloat16))
                # Quantize updated momentum back to 1-byte INT8 per row
                amax = buf_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
                sc = amax / 127.0
                self.muon_buf[pid] = torch.round(buf_f / sc).clamp(-127, 127).to(torch.int8)
                self.muon_scale[pid] = sc.to(torch.float16)
                u = g.to(torch.bfloat16) + self.momentum * buf_f
            else:
                buf = self.muon_buf.get(pid)
                if buf is None:
                    buf = torch.zeros_like(g)
                    self.muon_buf[pid] = buf
                buf.mul_(self.momentum).add_(g)
                u = g + self.momentum * buf

            orth = newton_schulz_5(u, steps=5).to(torch.float32)

            if self.use_normuon:
                # NorMuon: neuron-wise (row-wise) 2nd-moment EMA normalization preserving RMS norm!
                row_sq = orth.pow(2).mean(dim=-1, keepdim=True)
                v = self.neuron_v.get(pid)
                if v is None:
                    v = row_sq.clone()
                    self.neuron_v[pid] = v
                else:
                    v.mul_(self.beta2_norm).add_(row_sq, alpha=1.0 - self.beta2_norm)
                raw_norm = orth.norm() + 1e-8
                orth = orth / (v.sqrt() + 1e-8)
                orth.mul_(raw_norm / (orth.norm() + 1e-8))

            scale = max(1.0, p.shape[0] / max(1.0, float(p.shape[1]))) ** 0.5
            if self.weight_decay > 0.0:
                p.mul_(1.0 - lr_m * self.weight_decay)
            p.add_(orth.to(p.dtype), alpha=-lr_m * scale)

    def state_bytes(self) -> Tuple[int, int]:
        m_bytes = sum(b.numel() * b.element_size() for b in self.muon_buf.values())
        m_bytes += sum(s.numel() * s.element_size() for s in self.muon_scale.values())
        m_bytes += sum(v.numel() * v.element_size() for v in self.neuron_v.values())
        a_bytes = sum(
            v.numel() * v.element_size()
            for st in self.adam.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        return m_bytes, a_bytes


def run_trial(
    name: str,
    use_normuon: bool,
    use_int8: bool,
    train_ids: torch.Tensor,
    val_arxiv: torch.Tensor,
    val_wt2: torch.Tensor,
    dev: torch.device,
    budget_sec: float = 35.0,
    bsz: int = 4,
    seq_len: int = 256,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = build_model(dev, enable_par_l1=False, seed=2026)
    opt = NorMuonOptimizer(
        model, lr_muon=2.0e-2, lr_adam=6.0e-4, momentum=0.95,
        weight_decay=0.01, use_normuon=use_normuon, use_int8_momentum=use_int8,
    )
    n_blocks = train_ids.numel() // (bsz * seq_len)

    model.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break
        step += 1
        frac = min(1.0, elapsed / budget_sec)
        if frac < 0.08:
            mult = max(0.1, frac / 0.08)
        elif frac < 0.75:
            mult = 1.0
        else:
            p = (frac - 0.75) / 0.25
            mult = 0.05 + 0.95 * (1.0 - p)

        cur_depth = 2 if frac < 0.65 else 3
        b_idx = (step - 1) % n_blocks
        chunk = train_ids[b_idx * bsz * seq_len : (b_idx + 1) * bsz * seq_len].view(bsz, seq_len).to(dev)

        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(chunk, max_depth=cur_depth, return_aux=False)
            logits = model.lm_head(out["hidden_states"]).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(mult)

    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
    m_b, a_b = opt.state_bytes()
    v_arx = eval_ce(model, val_arxiv, dev, seq_len=seq_len)
    v_wt2 = eval_ce(model, val_wt2, dev, seq_len=seq_len)

    print(
        f"  [{name:<28s}] Steps={step:3d} | Val(arXiv)={v_arx:.4f} | Val(WT2)={v_wt2:.4f} | "
        f"MuonBuf={m_b/1024**2:5.1f} MB | TotalOpt={(m_b+a_b)/1024**2:5.1f} MB | Peak={peak_gb:.2f} GB",
        flush=True,
    )
    del model
    return {
        "name": name,
        "steps": step,
        "val_arxiv_ce": round(v_arx, 4),
        "val_wt2_ce": round(v_wt2, 4),
        "muon_buf_mb": round(m_b / 1024**2, 1),
        "total_opt_mb": round((m_b + a_b) / 1024**2, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    raw_arx = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")[:1_200_000]
    ids_arx = torch.tensor(tok.encode(raw_arx).ids, dtype=torch.long)
    split = int(ids_arx.numel() * 0.9)
    train_ids, val_arxiv = ids_arx[:split], ids_arx[split:]
    val_wt2 = torch.tensor(tok.encode(WT2_PATH.read_text(encoding="utf-8", errors="ignore")).ids, dtype=torch.long)

    print("============================================================================================")
    print(" 8GB FIXED-WALL-CLOCK (35s) A/B: BASE MUON vs NorMuon vs 8-BIT NorMuon (+ProgDepth D2->D3)")
    print("============================================================================================")

    trials = [
        ("1: Base Muon (BF16)", False, False),
        ("2: NorMuon (BF16)", True, False),
        ("3: 8-bit NorMuon (INT8)", True, True),
    ]
    res = [run_trial(n, nm, q8, train_ids, val_arxiv, val_wt2, dev, budget_sec=35.0) for n, nm, q8 in trials]
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
