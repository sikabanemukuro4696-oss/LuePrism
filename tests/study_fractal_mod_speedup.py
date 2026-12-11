"""Equal Wall-Clock Time (20.0s) Study: Mixture-of-Depths (MoD) in Fractal Seiritsu (RTX 5060 Ti).

Inspired by `Negix/Foveated-HyperPixel-300M-Base` (Top-50% MoD -> 2.27x speedup, -55% VRAM),
tests two MoD variants inside `SeiritsuFractalLM`'s `core_blocks` under exact 20.0s equal
wall-clock time on real JP+EN+Code data (`seq_len=256`, `force_full=True` at eval -> 0.00e+00 leak!):

  0. BASELINE       : Standard dense `SeiritsuFractalLM` (all core blocks 100% dense)
  1. MoD-Block 50%  : Top-50% token routing skips entire middle `FractalCoreBlock`s during training
  2. MoD-MLP 50%    : Keeps DeltaNet/NoPE 100% dense (zero memory drop!), skips Top-50% ONLY on heavy SwiGLUMLP
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import FractalCoreBlock, SeiritsuFractalConfig, SeiritsuFractalLM
from tests.study_combo_speedup_streaming import load_full_streaming_corpus
from tests.study_frontier_novelties import TOKENIZER_PATH, make_mini_config, set_seed, verify_zero_future_leak


class MoDFractalCoreBlock(FractalCoreBlock):
    """FractalCoreBlock with Mixture-of-Depths (Top-50% sparse routing during training, dense at eval)."""

    def __init__(self, *args, mod_mode: str = "block", capacity: float = 0.5, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mod_mode = mod_mode  # "block" or "mlp"
        self.capacity = capacity
        dim = args[0]
        self.router = nn.Linear(dim, 1, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.force_full = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # At inference (`force_full=True`) or very short sequences, run 100% dense -> strict 0.00e+00 leak!
        bsz, seq_len, dim = x.shape
        if self.force_full or (not self.training) or seq_len < 8:
            return super().forward(x)

        k = max(1, int(math.ceil(seq_len * self.capacity)))
        scores = self.router(x).squeeze(-1)  # [B, T]
        top_vals, top_idx = torch.topk(scores, k=k, dim=1, sorted=False)
        # Preserve causal temporal order among selected tokens!
        top_idx, sort_ord = torch.sort(top_idx, dim=1)
        top_w = torch.sigmoid(top_vals.gather(1, sort_ord)).unsqueeze(-1).to(x.dtype)  # [B, k, 1]
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, dim)

        if self.mod_mode == "block":
            x_sel = x.gather(1, gather_idx)  # [B, k, D]
            h = self.norm1(x_sel)
            if self.is_window_attn:
                mixed = self.mixer(h)
            else:
                mixed, _ = self.mixer(h, state=None)
            x_mid = x_sel + mixed
            delta = (x_mid + self.mlp(self.norm2(x_mid))) - x_sel
            out = x.clone()
            out.scatter_add_(1, gather_idx, delta * top_w)
            return out
        else:
            # MoD-MLP: Keep DeltaNet/NoPE 100% dense (preserves exact sequence memory!),
            # skip Top-50% ONLY on the heavy SwiGLUMLP!
            h = self.norm1(x)
            if self.is_window_attn:
                mixed = self.mixer(h)
            else:
                mixed, _ = self.mixer(h, state=None)
            x_mid = x + mixed
            x_sel = x_mid.gather(1, gather_idx)
            mlp_out = self.mlp(self.norm2(x_sel)) * top_w
            out = x_mid.clone()
            out.scatter_add_(1, gather_idx, mlp_out)
            return out


def make_mod_model(cfg: SeiritsuFractalConfig, mod_mode: str | None) -> SeiritsuFractalLM:
    m = SeiritsuFractalLM(cfg)
    if mod_mode is None:
        return m
    # Apply MoD to middle 50% of core_blocks (keep first & last dense like HyperPixel!)
    new_blocks = nn.ModuleList()
    n = len(m.core_blocks)
    for i, blk in enumerate(m.core_blocks):
        if 0 < i < n - 1:
            mb = MoDFractalCoreBlock(
                cfg.d_core,
                cfg.core_heads,
                cfg.core_kv_heads,
                window_size=cfg.window_size,
                is_window_attn=blk.is_window_attn,
                mlp_ratio=cfg.mlp_ratio,
                deltanet_chunk_size=cfg.deltanet_chunk_size,
                use_ternary=cfg.use_ternary_qat,
                mod_mode=mod_mode,
                capacity=0.5,
            )
            mb.load_state_dict(blk.state_dict(), strict=False)
            new_blocks.append(mb)
        else:
            new_blocks.append(blk)
    m.core_blocks = new_blocks
    return m


def run_equal_time(
    cfg: SeiritsuFractalConfig,
    mod_mode: str | None,
    train_chunks: List[torch.Tensor],
    val_chunks: List[torch.Tensor],
    dev: torch.device,
    dtype: torch.dtype,
    budget_sec: float = 20.0,
) -> Dict[str, float]:
    set_seed(42)
    m = make_mod_model(cfg, mod_mode).to(device=dev, dtype=dtype)
    # Verify strict 0.00e+00 leak in eval mode!
    leak = verify_zero_future_leak(m, dev, dtype)

    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)
    m.train()
    n = len(train_chunks)
    bs = 8
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step = 0
    tok_seen = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break
        frac = elapsed / budget_sec
        if frac > 0.80:
            cool = 0.5 * (1.0 + math.cos(math.pi * (frac - 0.80) / 0.20))
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * (0.1 + 0.9 * cool)

        idx = [(step * bs + b) % n for b in range(bs)]
        batch = torch.stack([train_chunks[i] for i in idx], dim=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = m.forward_fractal(batch, return_aux=False)["hidden_states"]
            logits = m.lm_head(h)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        tok_seen += batch.numel()
        step += 1

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

    # Eval Val CE (native SeiritsuFractalLM causal shift!)
    m.eval()
    tot_l, tot_t = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_chunks), 8):
            vb = torch.stack(val_chunks[i : i + 8], dim=0)
            with torch.amp.autocast("cuda", dtype=dtype):
                hv = m.forward_fractal(vb, return_aux=False)["hidden_states"]
                lv = m.lm_head(hv).float()
            tot_l += float(F.cross_entropy(lv.reshape(-1, lv.shape[-1]), vb.reshape(-1), reduction="sum").item())
            tot_t += vb.numel()
    val_ce = tot_l / max(1, tot_t)
    return {
        "leak": leak,
        "steps": step,
        "tps": tok_seen / max(1e-6, dt),
        "peak_gb": peak_gb,
        "val_ce": val_ce,
        "ppl": math.exp(min(20.0, val_ce)),
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" FRACTAL MoD (Top-50% Mixture-of-Depths) EQUAL-TIME (20.0s) STUDY on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_full_streaming_corpus(tok, seq_len=256, n_val=64, device=dev)
    # Use deeper core (8 layers) so MoD savings on middle 6 layers reflect 1B/4B!
    cfg = make_mini_config(tok.get_vocab_size())
    cfg.n_core_layers = 8

    # Warmup
    _ = run_equal_time(cfg, None, train_chunks, val_chunks, dev, dtype, budget_sec=2.0)

    base = None
    for name, mode in [
        ("0. BASELINE (Dense 8L)", None),
        ("1. MoD-Block 50% (Mid 6L)", "block"),
        ("2. MoD-MLP   50% (Mid 6L)", "mlp"),
    ]:
        r = run_equal_time(cfg, mode, train_chunks, val_chunks, dev, dtype, budget_sec=20.0)
        if base is None:
            base = r
        print(
            f"[{name:25s}] leak={r['leak']:.2e} | steps={r['steps']:3d} | "
            f"{r['tps']:6,.0f} tok/s ({r['tps']/base['tps']:.2f}x) | "
            f"VRAM={r['peak_gb']:.2f}GB | Val CE={r['val_ce']:.4f} ({r['val_ce']-base['val_ce']:+.4f}) | PPL={r['ppl']:5.1f}"
        )
    print("==========================================================================")


if __name__ == "__main__":
    main()
