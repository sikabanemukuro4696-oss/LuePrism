"""LuePrism Local Performance Regression Gate (>= 100x Target).

Verifies all locally testable LuePrism backends on RTX 5060 Ti:
  Gate 1: Real `ja-250m` L=2 RecGen (B=16 >= 100x vs 225.95 tok/s, B=64 >= 180x)
  Gate 2: Generic Native PHOTON Full 1-Graph (FP32 exact match + B=1 >= 4.0x speedup)
  Gate 3: Plugin PHOTON 1/16 KV Compression + Strided Value Routing (KV reduction >= 80%)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine
from lueprism.backends.native_photon import (
    NativePhotonConfig,
    NativePhotonEngine,
    NativePhotonModel,
)
from lueprism.backends.plugin_photon import (
    FrozenTransformerLayer,
    PhotonCompressionAdapter,
    PluginPhotonConfig,
    PluginPhotonEngine,
)

BASELINE_RECGEN_TPS = 225.95  # from ja-250m genbench.json


def gate1_real_ja250m(device: str) -> bool:
    print("\n[Gate 1] Real `ja-250m` L=2 RecGen (>= 100x Target)")
    model_dir = (Path(__file__).resolve().parent.parent / "models/ja-250m")
    ckpt = load_photon_jp_checkpoint(model_dir, device=device)
    ok = True

    for bsz, target_mult in [(16, 100.0), (64, 180.0)]:
        prompt = torch.randint(10, 50000, (bsz, 1024), device=device)
        eng = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=128, device=device, use_cuda_graph=True)
        _ = eng.generate(prompt, max_new_tokens=32)
        c_l2, c_l1 = eng.prefill(prompt)
        eng._carry_l2.copy_(c_l2)
        eng._carry_l1.copy_(c_l1)
        eng._out_cursor.zero_()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(8):  # 128 tokens/req
            eng._graph.replay()
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t0
        tps = (bsz * 128) / t_dec
        mult = tps / BASELINE_RECGEN_TPS
        passed = mult >= target_mult
        ok = ok and passed
        status = "PASS" if passed else "FAIL"
        print(f"  B={bsz:<2d} | Decode: {tps:9.1f} tok/s ({mult:5.1f}x vs 225.95) | Target >= {target_mult:.0f}x -> [{status}]")
        del eng
        torch.cuda.empty_cache()

    return ok


def gate2_native_generic(device: str) -> bool:
    print("\n[Gate 2] Generic Native PHOTON Full 1-Graph (Exact Match + >= 4.0x B=1)")
    torch.manual_seed(42)
    cfg32 = NativePhotonConfig(
        vocab_size=4096, d_model=256, num_top_layers=4, num_bottom_layers=2,
        num_heads=4, num_kv_heads=2, chunk_size=4, max_top_len=256, dtype=torch.float32,
    )
    m32 = NativePhotonModel(cfg32).to(device=device, dtype=torch.float32).eval()
    p32 = torch.randint(0, cfg32.vocab_size, (2, 32), device=device)
    e32 = NativePhotonEngine(m32, batch_size=2, device=device, use_cuda_graph=True)
    exact = torch.equal(e32.generate_recgen_eager(p32, 8), e32.generate_recgen_engine(p32, 8))

    cfg16 = NativePhotonConfig(
        vocab_size=32000, d_model=1024, num_top_layers=12, num_bottom_layers=4,
        num_heads=16, num_kv_heads=4, chunk_size=4, max_top_len=1024, dtype=torch.bfloat16,
    )
    m16 = NativePhotonModel(cfg16).to(device=device, dtype=torch.bfloat16).eval()
    p16 = torch.randint(0, cfg16.vocab_size, (1, 256), device=device)
    e16 = NativePhotonEngine(m16, batch_size=1, device=device, use_cuda_graph=True)
    _ = e16.generate_recgen_eager(p16, 2)
    _ = e16.generate_recgen_engine(p16, 2)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = e16.generate_recgen_eager(p16, 64)
    torch.cuda.synchronize()
    t_eager = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = e16.generate_recgen_engine(p16, 64)
    torch.cuda.synchronize()
    t_graph = time.perf_counter() - t0

    speedup = t_eager / t_graph
    passed = exact and (speedup >= 4.0)
    print(f"  FP32 Exact: {exact} | B=1 Speedup: {speedup:.2f}x (Target >= 4.0x) -> [{'PASS' if passed else 'FAIL'}]")
    del m32, m16, e32, e16
    torch.cuda.empty_cache()
    return passed


def gate3_plugin_longctx(device: str) -> bool:
    print("\n[Gate 3] Plugin PHOTON 1/16 KV + Strided Value Routing (Ctx=4096, KV Reduction >= 80%)")
    cfg = PluginPhotonConfig(
        num_layers=8, d_model=1024, num_heads=8, num_kv_heads=2,
        sink_tokens=16, chunk_size=16, max_compressed_chunks=512,
        recent_window=128, restored_top_k_chunks=8, enable_cpu_offload=True, dtype=torch.bfloat16,
    )
    layers = nn.ModuleList(
        [FrozenTransformerLayer(cfg.d_model, cfg.num_heads, cfg.num_kv_heads) for _ in range(cfg.num_layers)]
    ).to(device=device, dtype=torch.bfloat16).eval()
    adapter = PhotonCompressionAdapter(cfg.num_layers, cfg.chunk_size).to(device=device).eval()
    eng = PluginPhotonEngine(layers, adapter, cfg, batch_size=1, device=device)

    ctx_len = 4096
    h = torch.randn(1, ctx_len, cfg.d_model, dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    last_h = eng.chunked_prefill(h, prefill_block_size=512)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cur = last_h
    for _ in range(16):
        cur = eng.decode_step(cur, enable_dynamic_restore=True, route_every_n_steps=4)
    torch.cuda.synchronize()
    t_dec = time.perf_counter() - t0

    head_dim = cfg.d_model // cfg.num_heads
    raw_kv_mb = (2 * cfg.num_layers * cfg.num_kv_heads * ctx_len * head_dim * 2) / (1024 * 1024)
    active_slots = eng.kv.num_sinks + eng.kv.num_compressed + eng.kv.restored_len + eng.kv.recent_count
    eff_kv_mb = (2 * cfg.num_layers * cfg.num_kv_heads * active_slots * head_dim * 2) / (1024 * 1024)
    reduction = (1.0 - eff_kv_mb / raw_kv_mb) * 100.0
    passed = reduction >= 80.0
    print(
        f"  Prefill: {ctx_len/t_prefill:9.1f} tok/s | Dec(Route/4): {16/t_dec:6.1f} tok/s | "
        f"KV: {eff_kv_mb:.2f} MB vs {raw_kv_mb:.2f} MB (-{reduction:.1f}%, Target >= 80%) -> [{'PASS' if passed else 'FAIL'}]"
    )
    return passed


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== LuePrism Local 100x Performance Gate ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}) ===")
    g1 = gate1_real_ja250m(device)
    g2 = gate2_native_generic(device)
    g3 = gate3_plugin_longctx(device)
    all_ok = g1 and g2 and g3
    print(f"\n=== OVERALL GATE RESULT: {'ALL PASS' if all_ok else 'FAILED'} ===")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
