"""Numerical equivalence & speedup verification for LuePrism Full 1-Graph Native PHOTON."""

from __future__ import annotations

import time
import torch

from lueprism.backends.native_photon import (
    NativePhotonConfig,
    NativePhotonEngine,
    NativePhotonModel,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== LuePrism Full 1-Graph Verification ({device}) ===")

    # 1. Exact numerical equivalence test in FP32
    torch.manual_seed(42)
    cfg_fp32 = NativePhotonConfig(
        vocab_size=4096,
        d_model=256,
        num_top_layers=4,
        num_bottom_layers=2,
        num_heads=4,
        num_kv_heads=2,
        chunk_size=4,
        max_top_len=256,
        dtype=torch.float32,
    )
    model_fp32 = NativePhotonModel(cfg_fp32).to(device=device, dtype=torch.float32).eval()
    prompt = torch.randint(0, cfg_fp32.vocab_size, (2, 32), device=device)

    eng = NativePhotonEngine(model_fp32, batch_size=2, device=device, use_cuda_graph=True)
    out_eager = eng.generate_recgen_eager(prompt, num_chunks=8)
    out_graph = eng.generate_recgen_engine(prompt, num_chunks=8)
    # Run a second time to verify graph state reset across consecutive requests
    out_graph_2 = eng.generate_recgen_engine(prompt, num_chunks=8)

    exact_1 = torch.equal(out_eager, out_graph)
    exact_2 = torch.equal(out_eager, out_graph_2)
    print(f"[FP32 Equivalence] Run 1 exact match: {exact_1} | Run 2 exact match: {exact_2}")
    assert exact_1 and exact_2, "Full 1-Graph output diverged from Eager baseline!"

    # 2. BF16 Speedup scaling benchmark (B=1, 4, 16, 32) on realistic medium model
    if device == "cuda":
        print("\n=== Full 1-Graph Scaling Benchmark (BF16, d=1024, 12+4 layers, 64 chunks = 256 tok/req) ===")
        cfg = NativePhotonConfig(
            vocab_size=32000,
            d_model=1024,
            num_top_layers=12,
            num_bottom_layers=4,
            num_heads=16,
            num_kv_heads=4,
            chunk_size=4,
            max_top_len=1024,
            dtype=torch.bfloat16,
        )
        model = NativePhotonModel(cfg).to(device=device, dtype=torch.bfloat16).eval()
        gen_chunks = 64
        gen_toks_per_req = gen_chunks * cfg.chunk_size

        for bsz in [1, 4, 16, 32]:
            p = torch.randint(0, cfg.vocab_size, (bsz, 256), device=device)
            e = NativePhotonEngine(model, batch_size=bsz, device=device, use_cuda_graph=True)

            # Warmup both
            _ = e.generate_recgen_eager(p, num_chunks=2)
            _ = e.generate_recgen_engine(p, num_chunks=2)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            _ = e.generate_recgen_eager(p, num_chunks=gen_chunks)
            torch.cuda.synchronize()
            t_eager = time.perf_counter() - t0

            t0 = time.perf_counter()
            _ = e.generate_recgen_engine(p, num_chunks=gen_chunks)
            torch.cuda.synchronize()
            t_graph = time.perf_counter() - t0

            tps_eager = (bsz * gen_toks_per_req) / t_eager
            tps_graph = (bsz * gen_toks_per_req) / t_graph
            kv_mb = e.kv.memory_bytes() / (1024 * 1024)
            print(
                f"B={bsz:<2d} | Eager: {tps_eager:9.1f} tok/s ({t_eager*1000:6.1f} ms) | "
                f"LuePrism 1-Graph: {tps_graph:9.1f} tok/s ({t_graph*1000:6.1f} ms) | "
                f"Speedup: {t_eager/t_graph:5.2f}x | Static KV: {kv_mb:6.1f} MB"
            )


if __name__ == "__main__":
    main()
