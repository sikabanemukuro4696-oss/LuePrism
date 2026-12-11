"""RTX 5060 Ti Benchmark: Seiritsu Static CUDA Graph Engine + Parallel-4 Joint Loss + DeltaNet Chunk Tuning."""

from __future__ import annotations

import time

import torch

from lueprism.backends.seiritsu_cuda_graph_engine import SeiritsuCUDAGraphEngine
from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    GatedDeltaNetLayer,
    HoshiakariNativePHOTON,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_cuda_graph_models() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    for name in ("seiritsu-150m-dev", "seiritsu-1b"):
        print(f"\n=== [CUDA Graph Benchmark] {name} on {device.upper()} ({dtype}) ===")
        cfg = SEIRITSU_PRESETS[name]
        model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype).eval()
        prompt = torch.randint(0, cfg.vocab_size, (1, 256), device=device)

        # Warmup eager
        _, _ = model.generate_recgen(prompt, max_new_tokens=32, latent_think_steps=1, parallel_l1=False)
        _, _ = model.generate_recgen(prompt, max_new_tokens=32, latent_think_steps=1, parallel_l1=True)
        _sync()

        _, st_seq = model.generate_recgen(prompt, max_new_tokens=128, latent_think_steps=1, parallel_l1=False)
        _sync()
        _, st_par = model.generate_recgen(prompt, max_new_tokens=128, latent_think_steps=1, parallel_l1=True)
        _sync()

        # 4-Token CUDA Graph (Eager L3)
        eng4 = SeiritsuCUDAGraphEngine(model, max_l2_len=512, use_super_graph_16=False, device=device, dtype=dtype)
        _, _ = eng4.generate(prompt, max_new_tokens=32, latent_think_steps=1)
        _sync()
        _, st_cg4 = eng4.generate(prompt, max_new_tokens=128, latent_think_steps=1)
        _sync()
        del eng4

        # 16-Token Full Super-Graph (L1+L2+L3 ALL in 1 CUDA Graph, Pure BF16!)
        eng16 = SeiritsuCUDAGraphEngine(model, max_l2_len=512, use_super_graph_16=True, device=device, dtype=dtype)
        _, _ = eng16.generate(prompt, max_new_tokens=32, latent_think_steps=1)
        _sync()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        gen_ids, st_cg16 = eng16.generate(prompt, max_new_tokens=128, latent_think_steps=1)
        _sync()
        peak_mb = (torch.cuda.max_memory_allocated() / 1024**2) if device == "cuda" else 0.0

        print(f"  1. Eager Sequential L1 (128 tok):    {st_seq['tps']:7.1f} tok/s ({st_seq['elapsed_sec']*1000:6.1f} ms)")
        print(f"  2. Eager Parallel-4 L1 (128 tok):    {st_par['tps']:7.1f} tok/s ({st_par['elapsed_sec']*1000:6.1f} ms)")
        print(f"  3. 4-Tok CUDA Graph    (128 tok):    {st_cg4['decode_tps']:7.1f} tok/s ({st_cg4['decode_ms']:6.1f} ms)")
        print(
            f"  4. 16-Tok SUPER-GRAPH  (128 tok):    {st_cg16['decode_tps']:7.1f} tok/s "
            f"(prefill={st_cg16['prefill_ms']:.1f}ms, decode={st_cg16['decode_ms']:.1f}ms, VRAM={peak_mb:.0f}MB) "
            f"-> **{st_cg16['decode_tps']/st_seq['tps']:.2f}x faster than Eager Seq!**"
        )
        assert gen_ids.shape == (1, 128)
        assert st_cg16["decode_tps"] > st_cg4["decode_tps"]

        del eng16, model
        if device == "cuda":
            torch.cuda.empty_cache()


def bench_deltanet_chunk_sizes() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"\n=== [Chunkwise WY DeltaNet Block-Size Tuning] on {device.upper()} ===")
    for t_l2 in (512, 2048):
        print(f"  --- T_L2 = {t_l2} (= {t_l2*4:,} L1 tokens, B=2, D=768) ---")
        x = torch.randn(2, t_l2, 768, device=device, dtype=dtype)
        for c in (16, 32, 64):
            layer = GatedDeltaNetLayer(dim=768, num_heads=12, chunk_size=c).to(device=device, dtype=dtype)
            for _ in range(2):
                y, _ = layer(x)
                y.sum().backward()
                layer.zero_grad(set_to_none=True)
            _sync()
            iters = 6
            t0 = time.perf_counter()
            for _ in range(iters):
                y, _ = layer(x)
                y.sum().backward()
                layer.zero_grad(set_to_none=True)
            _sync()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            print(f"    chunk_size={c:2d} | Fwd+Bwd={ms:6.2f} ms")
            del layer
        if device == "cuda":
            torch.cuda.empty_cache()


def verify_parallel_l1_joint_loss() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print("\n=== [Parallel-4 L1 Joint Training Loss Verification] ===")
    cfg = SEIRITSU_PRESETS["seiritsu-150m-dev"]
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(10, 500, (1, 128), device=device)
    p0 = None
    for s in range(6):
        opt.zero_grad(set_to_none=True)
        out = model.compute_training_loss(x, parallel_l1_weight=0.25, loss_chunk_size=128)
        out["loss"].backward()
        opt.step()
        if s == 0:
            p0 = float(out["par_l1_loss"].item())
    p_end = float(out["par_l1_loss"].item())
    print(f"  6 steps: par_l1_loss {p0:.3f} -> {p_end:.3f} (Causal-4 + Parallel-4 jointly trained!)")
    assert p_end < p0


if __name__ == "__main__":
    bench_cuda_graph_models()
    bench_deltanet_chunk_sizes()
    verify_parallel_l1_joint_loss()
    print("\nALL SEIRITSU CUDA GRAPH & OPTIMIZATION BENCHMARKS PASSED!")
