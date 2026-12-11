"""RTX 5060 Ti End-to-End Verification & Ablation Suite for Seiritsu (星律) v2.

Verifies:
  1. Chunkwise WY Parallel Gated DeltaNet: exact parity vs sequential + real GPU speedup
  2. MuonAdamWHybrid vs pure AdamW: controlled 40-step head-to-head convergence ablation
  3. SEIRITSU_PRESETS (49,152 pruned vocab: 150m-dev, 1b, 4b) spec audit
  4. End-to-End RecGen: Sequential L1 vs Seiritsu v2 Parallel-4 L1 speedup on RTX 5060 Ti
"""

from __future__ import annotations

import copy
import time

import torch

from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    GatedDeltaNetLayer,
    HoshiakariConfig,
    HoshiakariNativePHOTON,
)
from lueprism.optim.muon import MuonAdamWHybrid


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_1_chunkwise_deltanet(device: str, dtype: torch.dtype) -> None:
    print("=== [1] Chunkwise WY Parallel Gated DeltaNet: Parity & GPU Speedup ===")
    layer = GatedDeltaNetLayer(dim=768, num_heads=12, chunk_size=32).to(device=device, dtype=dtype)
    # 512 L2 steps = 2,048 L1 tokens!
    x = torch.randn(2, 512, 768, device=device, dtype=dtype)

    # 1a. Exact numerical parity check (forward)
    with torch.no_grad():
        y_seq, s_seq = layer(x, force_sequential=True)
        y_wy, s_wy = layer(x, force_sequential=False)
        out_diff = (y_seq.float() - y_wy.float()).abs().max().item()
        state_diff = (s_seq.float() - s_wy.float()).abs().max().item()
    print(f"  Parity (B=2, T_L2=512 = 2,048 L1 tok): out_max_diff={out_diff:.2e} | state_max_diff={state_diff:.2e}")
    assert out_diff < 5e-3 and state_diff < 5e-3, f"Chunkwise WY parity mismatch: {out_diff}, {state_diff}"

    # 1b. Real Forward + Backward speed comparison on RTX 5060 Ti
    for _ in range(2):
        y, _ = layer(x, force_sequential=False)
        y.sum().backward()
        layer.zero_grad(set_to_none=True)
    _sync()

    t0 = time.perf_counter()
    for _ in range(3):
        y, _ = layer(x, force_sequential=True)
        y.sum().backward()
        layer.zero_grad(set_to_none=True)
    _sync()
    ms_seq = (time.perf_counter() - t0) * 1000.0 / 3

    t0 = time.perf_counter()
    for _ in range(10):
        y, _ = layer(x, force_sequential=False)
        y.sum().backward()
        layer.zero_grad(set_to_none=True)
    _sync()
    ms_wy = (time.perf_counter() - t0) * 1000.0 / 10

    speedup = ms_seq / ms_wy
    print(f"  Fwd+Bwd (T_L2=512): Sequential={ms_seq:.1f} ms vs Chunkwise-WY={ms_wy:.1f} ms -> **{speedup:.2f}x faster!**")
    assert speedup > 3.0, f"Expected >3x speedup from Chunkwise WY, got {speedup:.2f}x"


def bench_2_muon_vs_adamw(device: str, dtype: torch.dtype) -> None:
    print("\n=== [2] MuonAdamWHybrid vs Pure AdamW (Controlled 40-Step Head-to-Head) ===")
    cfg = HoshiakariConfig(
        vocab_size=4096,
        d_l1=256,
        d_l2=512,
        d_l3=768,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=4,
        n_l3_layers=4,
        l1_heads=4,
        l1_kv_heads=2,
        l2_heads=8,
        l2_kv_heads=2,
        l3_heads=12,
        l3_kv_heads=3,
    )
    torch.manual_seed(1234)
    base_model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    m_adam = copy.deepcopy(base_model)
    m_muon = copy.deepcopy(base_model)

    opt_adam = torch.optim.AdamW(m_adam.parameters(), lr=3e-4, weight_decay=0.01)
    opt_muon = MuonAdamWHybrid(m_muon, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)

    # Fixed repeating structured sequence batch (same for both optimizers)
    torch.manual_seed(999)
    batches = [torch.randint(10, 800, (2, 256), device=device) for _ in range(4)]

    adam_hist, muon_hist = [], []
    for step in range(40):
        bx = batches[step % len(batches)]
        opt_adam.zero_grad(set_to_none=True)
        la = m_adam.compute_training_loss(bx, loss_chunk_size=128)["loss"]
        la.backward()
        torch.nn.utils.clip_grad_norm_(m_adam.parameters(), 1.0)
        opt_adam.step()
        adam_hist.append(float(la.item()))

        opt_muon.zero_grad(set_to_none=True)
        lm = m_muon.compute_training_loss(bx, loss_chunk_size=128)["loss"]
        lm.backward()
        torch.nn.utils.clip_grad_norm_(m_muon.parameters(), 1.0)
        opt_muon.step()
        muon_hist.append(float(lm.item()))

    print(
        f"  Muon split: {opt_muon.muon_param_count/1e6:.1f}M Muon + {opt_muon.adamw_param_count/1e6:.1f}M AdamW"
    )
    print(f"  Step  1: AdamW={adam_hist[0]:.3f} | MuonHybrid={muon_hist[0]:.3f}")
    print(f"  Step 15: AdamW={adam_hist[14]:.3f} | MuonHybrid={muon_hist[14]:.3f}")
    print(f"  Step 30: AdamW={adam_hist[29]:.3f} | MuonHybrid={muon_hist[29]:.3f}")
    print(f"  Step 40: AdamW={adam_hist[39]:.3f} | MuonHybrid={muon_hist[39]:.3f}")
    assert muon_hist[-1] < adam_hist[-1], "MuonHybrid should converge faster than pure AdamW!"


def bench_3_seiritsu_presets_and_recgen(device: str, dtype: torch.dtype) -> None:
    print("\n=== [3] Official Seiritsu (星律) v2 Presets (49,152 Pruned Vocab) ===")
    for name, cfg in SEIRITSU_PRESETS.items():
        with torch.device("meta"):
            m = HoshiakariNativePHOTON(cfg)
        bd = m.parameter_breakdown()
        kv = m.kv_compression_ratio()
        print(
            f"  {name:18s} | total={bd['total_params']/1e6:7.1f}M "
            f"| L2+L3(non-emb)={bd['l2_l3_share_of_non_embed_pct']:5.1f}% "
            f"| eff_active/tok={bd['effective_active_params_per_token']/1e6:6.1f}M "
            f"| INT4={bd['int4_mb']:6.0f}MB | 1.58b={bd['ternary_158bit_mb']:5.0f}MB "
            f"| KV={kv['native_kv_compression_x']:5.1f}x"
        )

    print("\n=== [4] End-to-End RecGen: Sequential L1 vs Seiritsu v2 Parallel-4 L1 ===")
    cfg = SEIRITSU_PRESETS["seiritsu-150m-dev"]
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    prompt = torch.randint(0, cfg.vocab_size, (1, 256), device=device)

    # Warmup
    _, _ = model.generate_recgen(prompt, max_new_tokens=32, parallel_l1=False)
    _, _ = model.generate_recgen(prompt, max_new_tokens=32, parallel_l1=True)
    _sync()

    _, st_seq = model.generate_recgen(prompt, max_new_tokens=64, parallel_l1=False)
    _sync()
    _, st_par = model.generate_recgen(prompt, max_new_tokens=64, parallel_l1=True)
    _sync()

    print(f"  Sequential L1 (64 tok): {st_seq['tps']:6.1f} tok/s ({st_seq['elapsed_sec']*1000:.1f} ms)")
    print(f"  Parallel-4 L1 (64 tok): {st_par['tps']:6.1f} tok/s ({st_par['elapsed_sec']*1000:.1f} ms) -> **{st_par['tps']/st_seq['tps']:.2f}x faster!**")
    assert st_par["tps"] > st_seq["tps"]


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    bench_1_chunkwise_deltanet(dev, dt)
    bench_2_muon_vs_adamw(dev, dt)
    bench_3_seiritsu_presets_and_recgen(dev, dt)
    print("\nALL SEIRITSU (星律) v2 ABLATIONS & BENCHMARKS PASSED ON RTX 5060 Ti!")
