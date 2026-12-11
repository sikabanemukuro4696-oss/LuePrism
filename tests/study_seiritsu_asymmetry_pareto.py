"""Empirical Iso-Parameter Pareto Study: Finding the Optimal (L1 : L2 : L3) Asymmetry Ratio!

Holds total parameter budget roughly equal (~145M-160M, 49K vocab) and sweeps 5 distinct
asymmetry ratios on REAL arXiv text (`corpus_2m_GOLD.txt`) with `MuonAdamWHybrid` on RTX 5060 Ti:
  A. Symmetric / Heavy-L1  (1.0 : 1.0 : 1.0)
  B. Mild Asymmetric       (1.0 : 1.5 : 2.0)
  C. Seiritsu v2 Default   (1.0 : 2.0 : 2.7)
  D. Ultra-Slim L1 + Wide L2 (1.0 : 2.5 : 2.5)
  E. Extreme Top-Heavy L3  (1.0 : 2.0 : 4.0)

Measures UNSEEN Val CE, Active Params/tok, Training tok/s, and Real 16-Tok Super-Graph tok/s!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lueprism.backends.seiritsu_cuda_graph_engine import SeiritsuCUDAGraphEngine
from lueprism.models.hoshiakari_native_photon import (
    HoshiakariConfig,
    HoshiakariNativePHOTON,
)
from lueprism.optim.muon import MuonAdamWHybrid

ROOT = Path(__file__).resolve().parent.parent


CANDIDATES = [
    (
        "A. Symmetric (1:1:1, Heavy L1)",
        HoshiakariConfig(
            vocab_size=49152, d_l1=640, d_l2=640, d_l3=640,
            n_l1_enc=4, n_l1_dec=4, n_l2_layers=8, n_l3_layers=4,
            l1_heads=10, l1_kv_heads=2, l2_heads=10, l2_kv_heads=2, l3_heads=10, l3_kv_heads=2,
            default_latent_think_steps=1,
        ),
    ),
    (
        "B. Mild Asym (1:1.5:2)        ",
        HoshiakariConfig(
            vocab_size=49152, d_l1=512, d_l2=768, d_l3=1024,
            n_l1_enc=2, n_l1_dec=2, n_l2_layers=8, n_l3_layers=4,
            l1_heads=8, l1_kv_heads=2, l2_heads=12, l2_kv_heads=4, l3_heads=16, l3_kv_heads=4,
            default_latent_think_steps=1,
        ),
    ),
    (
        "C. Seiritsu v2 (1:2:2.7)      ",
        HoshiakariConfig(
            vocab_size=49152, d_l1=384, d_l2=768, d_l3=1024,
            n_l1_enc=2, n_l1_dec=2, n_l2_layers=8, n_l3_layers=4,
            l1_heads=6, l1_kv_heads=2, l2_heads=12, l2_kv_heads=4, l3_heads=16, l3_kv_heads=4,
            default_latent_think_steps=1,
        ),
    ),
    (
        "D. UltraSlim-L1 + Wide-L2     ",
        HoshiakariConfig(
            vocab_size=49152, d_l1=384, d_l2=960, d_l3=960,
            n_l1_enc=1, n_l1_dec=1, n_l2_layers=8, n_l3_layers=4,
            l1_heads=6, l1_kv_heads=2, l2_heads=15, l2_kv_heads=3, l3_heads=15, l3_kv_heads=3,
            default_latent_think_steps=1,
        ),
    ),
    (
        "E. Extreme Top-Heavy L3 (1:2:4)",
        HoshiakariConfig(
            vocab_size=49152, d_l1=320, d_l2=640, d_l3=1280,
            n_l1_enc=1, n_l1_dec=1, n_l2_layers=4, n_l3_layers=4,
            l1_heads=5, l1_kv_heads=1, l2_heads=10, l2_kv_heads=2, l3_heads=16, l3_kv_heads=4,
            default_latent_think_steps=1,
        ),
    ),
]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"=== Seiritsu Iso-Parameter Asymmetry Pareto Study on {device.upper()} (49K Vocab, Real arXiv) ===\n")

    tok = Tokenizer.from_file(str(ROOT / "models" / "hoshiakari_vocab_49k" / "tokenizer.json"))
    raw = (ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt").read_text(encoding="utf-8", errors="ignore")[:220_000]
    ids = tok.encode(raw).ids

    # 16 train batches + 4 UNSEEN val batches (each [B=2, T=256])
    train_batches = [
        torch.tensor(ids[i * 512 : (i + 1) * 512], dtype=torch.long, device=device).view(2, 256)
        for i in range(16)
    ]
    val_batches = [
        torch.tensor(ids[(16 + i) * 512 : (17 + i) * 512], dtype=torch.long, device=device).view(2, 256)
        for i in range(4)
    ]
    prompt = val_batches[0][:1, :128]

    rows = []
    for label, cfg in CANDIDATES:
        torch.manual_seed(42)
        model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
        bd = model.parameter_breakdown()
        opt = MuonAdamWHybrid(model, muon_lr=0.015, adamw_lr=4e-4)

        t0 = time.perf_counter()
        for s in range(48):
            bx = train_batches[s % len(train_batches)]
            opt.zero_grad(set_to_none=True)
            out = model.compute_training_loss(bx, parallel_l1_weight=0.0, loss_chunk_size=256)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        train_tps = (48 * 512) / max(1e-6, time.perf_counter() - t0)

        model.eval()
        with torch.no_grad():
            val_ce = sum(
                float(model.compute_training_loss(vb, parallel_l1_weight=0.0, loss_chunk_size=256)["ce_loss"].item())
                for vb in val_batches
            ) / len(val_batches)

        # Measure real 16-Tok Super-Graph decode speed!
        eng = SeiritsuCUDAGraphEngine(model, max_l2_len=256, use_super_graph_16=True, device=device, dtype=dtype)
        _, _ = eng.generate(prompt, max_new_tokens=32, latent_think_steps=1)
        if device == "cuda":
            torch.cuda.synchronize()
        _, st = eng.generate(prompt, max_new_tokens=128, latent_think_steps=1)
        dec_tps = st["decode_tps"]

        rows.append((label, bd["total_params"] / 1e6, bd["effective_active_params_per_token"] / 1e6, val_ce, train_tps, dec_tps))
        print(
            f"  {label} | Total={bd['total_params']/1e6:5.1f}M | Active/tok={bd['effective_active_params_per_token']/1e6:5.1f}M "
            f"| UNSEEN Val CE={val_ce:.3f} | Train={train_tps:5.0f} tok/s | SuperGraph={dec_tps:6.0f} tok/s"
        )
        del eng, model
        if device == "cuda":
            torch.cuda.empty_cache()

    best_ce = min(rows, key=lambda r: r[3])
    best_speed = max(rows, key=lambda r: r[5])
    # Pareto score: (10 - Val_CE) * sqrt(SuperGraph_tps) / sqrt(Active_params)
    best_pareto = max(rows, key=lambda r: (12.0 - r[3]) * math.sqrt(r[5]) / math.sqrt(r[2]))
    print("\n=== Pareto Winners ===")
    print(f"  Best Intelligence (Lowest Val CE): {best_ce[0].strip()} (Val CE={best_ce[3]:.3f})")
    print(f"  Fastest Super-Graph Inference:     {best_speed[0].strip()} ({best_speed[5]:.0f} tok/s)")
    print(f"  Overall Pareto Sweet-Spot:         {best_pareto[0].strip()} (Val CE={best_pareto[3]:.3f}, {best_pareto[5]:.0f} tok/s, {best_pareto[2]:.1f}M active)")


if __name__ == "__main__":
    main()
