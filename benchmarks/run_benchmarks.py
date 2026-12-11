"""Unified Benchmark Suite for Native PHOTON & Plugin PHOTON Engines.

Runs on either Colab A100 (CUDA + Triton + CUDA Graphs) or local GPU/CPU.
"""

from __future__ import annotations

import argparse
import time
import torch
import torch.nn as nn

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
from lueprism.kernels import HAS_TRITON


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_native_photon(
    device: str,
    batch_sizes: list[int],
    prompt_tokens: int = 512,
    gen_chunks: int = 32,
    small: bool = False,
) -> None:
    print("\n=== [1] Native PHOTON Benchmark (Eager vs Static KV + CUDA Graph) ===")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    cfg = NativePhotonConfig(
        vocab_size=8192 if small else 32000,
        d_model=256 if small else 1024,
        num_top_layers=4 if small else 12,
        num_bottom_layers=2 if small else 4,
        num_heads=4 if small else 16,
        num_kv_heads=2 if small else 4,
        chunk_size=4,
        max_top_len=512 if small else 2048,
        dtype=dtype,
    )
    model = NativePhotonModel(cfg).to(device=device, dtype=dtype).eval()
    gen_tokens_per_req = gen_chunks * cfg.chunk_size

    for bsz in batch_sizes:
        prompt = torch.randint(0, cfg.vocab_size, (bsz, prompt_tokens), device=device)

        # Warmup & time Eager
        engine = NativePhotonEngine(model, batch_size=bsz, device=device, use_cuda_graph=False)
        _ = engine.generate_recgen_eager(prompt, num_chunks=2)
        _sync(device)
        t0 = time.perf_counter()
        out_eager = engine.generate_recgen_eager(prompt, num_chunks=gen_chunks)
        _sync(device)
        t_eager = time.perf_counter() - t0
        toks_eager = (bsz * gen_tokens_per_req) / t_eager

        # Warmup & time Engine (Static KV + CUDA Graph)
        engine_fast = NativePhotonEngine(
            model,
            batch_size=bsz,
            device=device,
            use_cuda_graph=device.startswith("cuda"),
        )
        _ = engine_fast.generate_recgen_engine(prompt, num_chunks=2)
        _sync(device)
        t0 = time.perf_counter()
        out_fast = engine_fast.generate_recgen_engine(prompt, num_chunks=gen_chunks)
        _sync(device)
        t_fast = time.perf_counter() - t0
        toks_fast = (bsz * gen_tokens_per_req) / t_fast

        speedup = t_eager / max(t_fast, 1e-9)
        kv_mb = engine_fast.kv.memory_bytes() / (1024 * 1024)
        print(
            f"B={bsz:<3d} | Eager: {toks_eager:8.1f} tok/s ({t_eager*1000:6.1f} ms) | "
            f"Engine: {toks_fast:8.1f} tok/s ({t_fast*1000:6.1f} ms) | "
            f"Speedup: {speedup:5.2f}x | Static KV: {kv_mb:6.2f} MB | "
            f"Shape OK: {tuple(out_eager.shape) == tuple(out_fast.shape)}"
        )


def bench_plugin_photon(
    device: str,
    context_lengths: list[int],
    decode_steps: int = 32,
    small: bool = False,
) -> None:
    print("\n=== [2] Plugin PHOTON Benchmark (1/16 Triton KV Compress + Value Routing) ===")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    cfg = PluginPhotonConfig(
        num_layers=4 if small else 16,
        d_model=256 if small else 2048,
        num_heads=4 if small else 16,
        num_kv_heads=2 if small else 4,
        sink_tokens=16,
        chunk_size=16,
        max_compressed_chunks=512 if small else 2048,
        recent_window=128 if small else 256,
        restored_top_k_chunks=4 if small else 8,
        enable_cpu_offload=True,
        dtype=dtype,
    )
    layers = nn.ModuleList(
        [FrozenTransformerLayer(cfg.d_model, cfg.num_heads, cfg.num_kv_heads) for _ in range(cfg.num_layers)]
    ).to(device=device, dtype=dtype).eval()
    adapter = PhotonCompressionAdapter(cfg.num_layers, cfg.chunk_size).to(device=device).eval()

    engine = PluginPhotonEngine(layers, adapter, cfg, batch_size=1, device=device)

    for ctx_len in context_lengths:
        h = torch.randn(1, ctx_len, cfg.d_model, dtype=dtype, device=device)
        _sync(device)
        t0 = time.perf_counter()
        last_h = engine.chunked_prefill(h, prefill_block_size=256 if small else 512)
        _sync(device)
        t_prefill = time.perf_counter() - t0

        # Decode without dynamic restore (pure compressed KV)
        _sync(device)
        t0 = time.perf_counter()
        cur = last_h
        for _ in range(decode_steps):
            cur = engine.decode_step(cur, enable_dynamic_restore=False)
        _sync(device)
        t_dec_comp = time.perf_counter() - t0

        # Decode with dynamic restore (RoPE-free Value Routing + Async CPU DMA)
        _sync(device)
        t0 = time.perf_counter()
        cur = last_h
        for _ in range(decode_steps):
            cur = engine.decode_step(cur, enable_dynamic_restore=True)
        _sync(device)
        t_dec_route = time.perf_counter() - t0

        # Compare GPU KV memory vs full uncompressed raw KV
        head_dim = cfg.d_model // cfg.num_heads
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        raw_kv_mb = (2 * cfg.num_layers * 1 * cfg.num_kv_heads * ctx_len * head_dim * elem_bytes) / (1024 * 1024)
        active_slots = (
            engine.kv.num_sinks
            + engine.kv.num_compressed
            + engine.kv.restored_len
            + engine.kv.recent_count
        )
        eff_kv_mb = (2 * cfg.num_layers * 1 * cfg.num_kv_heads * active_slots * head_dim * elem_bytes) / (1024 * 1024)
        reduction = (1.0 - eff_kv_mb / max(raw_kv_mb, 1e-9)) * 100.0

        print(
            f"Ctx={ctx_len:<6d} | Prefill: {ctx_len/t_prefill:9.1f} tok/s ({t_prefill*1000:6.1f} ms) | "
            f"Dec(Comp): {decode_steps/t_dec_comp:6.1f} tok/s | "
            f"Dec(Route+DMA): {decode_steps/t_dec_route:6.1f} tok/s | "
            f"Active KV: {eff_kv_mb:5.2f} MB vs Raw {raw_kv_mb:6.2f} MB ({reduction:+.1f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="PHOTON Inference Engine Benchmarks")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--small", action="store_true", help="Run lightweight smoke benchmark")
    args = parser.parse_args()

    print(f"Device: {args.device} | CUDA available: {torch.cuda.is_available()} | Triton: {HAS_TRITON}")
    if args.device.startswith("cuda") and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.small:
        bench_native_photon(args.device, batch_sizes=[1, 4], prompt_tokens=64, gen_chunks=8, small=True)
        bench_plugin_photon(args.device, context_lengths=[512, 1024], decode_steps=8, small=True)
    else:
        bench_native_photon(args.device, batch_sizes=[1, 8, 32], prompt_tokens=1024, gen_chunks=64, small=False)
        bench_plugin_photon(args.device, context_lengths=[4096, 16384, 32768], decode_steps=32, small=False)


if __name__ == "__main__":
    main()
