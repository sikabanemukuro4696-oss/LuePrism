"""Fine-Grained Micro-Architecture Sweep around the Golden 1:1.5:2 Winner on RTX 5060 Ti.

Sweeps 4 fine-grained architectural axes around B (d_l1=512, d_l2=768, d_l3=1024):
  Axis 1: L1 Enc/Dec Split     -> (1,3) vs (2,2) vs (3,1)
  Axis 2: L2/L3 Depth Split    -> (10,2) vs (8,4) vs (6,6)
  Axis 3: DeltaNet:NoPE Ratio  -> 1:1 (every=2) vs 3:1 (every=4) vs 7:1 (every=8)
  Axis 4: Chunking (C1, C2)    -> (2,4) vs (4,4) vs (4,2)
"""

from __future__ import annotations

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


def _base(**overrides) -> HoshiakariConfig:
    kw = dict(
        vocab_size=49152,
        d_l1=512,
        d_l2=768,
        d_l3=1024,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=8,
        n_l3_layers=4,
        l1_heads=8,
        l1_kv_heads=2,
        l2_heads=12,
        l2_kv_heads=4,
        l3_heads=16,
        l3_kv_heads=4,
        hybrid_global_every=4,
        c1_chunk=4,
        c2_chunk=4,
        default_latent_think_steps=1,
    )
    kw.update(overrides)
    return HoshiakariConfig(**kw)


SWEEP = [
    ("Base B (enc2/dec2, L2=8/L3=4, 3:1, 4x4)", _base()),
    # Axis 1: L1 Enc/Dec Asymmetry
    ("Axis1: L1 enc=1 / dec=3 (Decode-Heavy) ", _base(n_l1_enc=1, n_l1_dec=3)),
    ("Axis1: L1 enc=3 / dec=1 (Encode-Heavy) ", _base(n_l1_enc=3, n_l1_dec=1)),
    # Axis 2: L2/L3 Depth Split
    ("Axis2: L2=10 / L3=2 (Memory-Heavy)     ", _base(n_l2_layers=10, n_l3_layers=2)),
    ("Axis2: L2=6  / L3=6 (Reasoning-Heavy)  ", _base(n_l2_layers=6, n_l3_layers=6)),
    # Axis 3: DeltaNet : NoPE Ratio
    ("Axis3: Hybrid 1:1 (every=2, more NoPE) ", _base(hybrid_global_every=2)),
    ("Axis3: Hybrid 7:1 (every=8, 2x less KV)", _base(hybrid_global_every=8)),
    # Axis 4: Chunking Granularity
    ("Axis4: Chunk (C1=2, C2=4 -> 8x)        ", _base(c1_chunk=2, c2_chunk=4)),
    ("Axis4: Chunk (C1=4, C2=2 -> 8x)        ", _base(c1_chunk=4, c2_chunk=2)),
]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"=== Seiritsu Fine-Grained Micro-Architecture Sweep on {device.upper()} (49K Vocab, Real arXiv) ===\n")

    tok = Tokenizer.from_file(str(ROOT / "models" / "hoshiakari_vocab_49k" / "tokenizer.json"))
    raw = (ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt").read_text(encoding="utf-8", errors="ignore")[:220_000]
    ids = tok.encode(raw).ids

    train_batches = [
        torch.tensor(ids[i * 512 : (i + 1) * 512], dtype=torch.long, device=device).view(2, 256)
        for i in range(16)
    ]
    val_batches = [
        torch.tensor(ids[(16 + i) * 512 : (17 + i) * 512], dtype=torch.long, device=device).view(2, 256)
        for i in range(4)
    ]
    prompt = val_batches[0][:1, :128]

    results = []
    for label, cfg in SWEEP:
        torch.manual_seed(42)
        model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
        bd = model.parameter_breakdown()
        kv = model.kv_compression_ratio()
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

        eng = SeiritsuCUDAGraphEngine(model, max_l2_len=256, use_super_graph_16=True, device=device, dtype=dtype)
        _, _ = eng.generate(prompt, max_new_tokens=32, latent_think_steps=1)
        if device == "cuda":
            torch.cuda.synchronize()
        _, st = eng.generate(prompt, max_new_tokens=128, latent_think_steps=1)
        dec_tps = st["decode_tps"]

        results.append((label, val_ce, dec_tps, train_tps, kv["native_kv_compression_x"], bd["effective_active_params_per_token"] / 1e6))
        print(
            f"  {label} | Val CE={val_ce:.3f} | SuperGraph={dec_tps:5.0f} tok/s "
            f"| Train={train_tps:4.0f} tok/s | KV={kv['native_kv_compression_x']:5.1f}x | Act={bd['effective_active_params_per_token']/1e6:4.1f}M"
        )
        del eng, model
        if device == "cuda":
            torch.cuda.empty_cache()

    best = min(results, key=lambda r: r[1])
    fastest = max(results, key=lambda r: r[2])
    print("\n=== Micro-Sweep Winners ===")
    print(f"  Smartest (Lowest UNSEEN Val CE): {best[0].strip()} (Val CE={best[1]:.3f}, {best[2]:.0f} tok/s, KV={best[4]:.1f}x)")
    print(f"  Fastest Super-Graph:             {fastest[0].strip()} ({fastest[2]:.0f} tok/s, Val CE={fastest[1]:.3f})")


if __name__ == "__main__":
    main()
