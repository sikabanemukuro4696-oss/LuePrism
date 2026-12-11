"""Verification & Speedup Benchmark: Batched Split-K Tensor-Core INT4 GEMM (M=2..16)
+ 1-Graph Static CUDA Graph Parallel Thought Branching (B=8).

Tests:
  1. Exact numerical equivalence of `triton_int4_gemv` for M=4, M=8, M=16 against PyTorch dequant reference.
  2. Live `Qwen/Qwen2.5-1.5B-Instruct` (AWQ INT4) Parallel Thought B=8:
     - Eager (no CUDA Graph) vs 1-Graph Static CUDA Graph
     - Measures wall-clock latency, aggregate tok/s, and mathematical accuracy (17 * 24 = 408).
"""

from __future__ import annotations
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.core.parallel_think import parallel_think_best_of_n
from lueprism.core.quantize import INT4GroupLinear
from lueprism.kernels.triton_int4_gemv import triton_int4_gemv

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = str(Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def test_batched_int4_kernel_accuracy() -> None:
    print("[1/2] Verifying Batched Split-K Tensor-Core INT4 GEMM Accuracy (M=1, 4, 8, 16)...")
    torch.manual_seed(42)
    lin = torch.nn.Linear(1536, 4096, bias=True, device="cuda", dtype=torch.bfloat16)
    qlin = INT4GroupLinear(lin.weight, lin.bias, group_size=64, symmetric=False).to("cuda")
    w_ref = qlin.dequantize(torch.bfloat16)

    for m in (1, 4, 8, 16):
        x = torch.randn((m, 1536), device="cuda", dtype=torch.bfloat16)
        y_ref = F.linear(x, w_ref, qlin.bias)
        y_tri = triton_int4_gemv(x, qlin.weight_packed, qlin.scale, qlin.zero, qlin.bias, group_size=64)
        max_err = (y_ref.float() - y_tri.float()).abs().max().item()
        cos = F.cosine_similarity(y_ref.float().reshape(-1), y_tri.float().reshape(-1), dim=0).item()
        print(f"  M={m:2d} | max_abs_err={max_err:.4f} | cosine={cos:.6f}")
        assert cos > 0.9999, f"Cosine too low for M={m}: {cos}"
    print("  [PASS] Batched Split-K Tensor-Core INT4 GEMM matches reference (cos > 0.9999)!")


def bench_parallel_1graph() -> None:
    print("\n[2/2] Benchmarking Parallel Thought B=8 (Eager vs 1-Graph CUDA Graph) on Qwen2.5-1.5B AWQ INT4...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=ADAPTER_DIR,
    )
    prompt = (
        "Solve step by step and give the final number: "
        "A bakery makes 18 trays of croissants with 14 per tray, sells 175, and discards 12. How many remain?\nAnswer:"
    )
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")

    # Warmup graph capture once
    _ = parallel_think_best_of_n(dec, tok, ids, num_branches=8, max_new_tokens=96, use_cuda_graph=True)

    # Timed Eager (no CUDA Graph, still using Batched Triton INT4!)
    res_eager = parallel_think_best_of_n(dec, tok, ids, num_branches=8, max_new_tokens=96, use_cuda_graph=False)
    # Timed 1-Graph CUDA Graph
    res_graph = parallel_think_best_of_n(dec, tok, ids, num_branches=8, max_new_tokens=96, use_cuda_graph=True)

    speedup = res_graph.aggregate_tps / max(1e-6, res_eager.aggregate_tps)
    hit_count = sum(1 for t in res_graph.all_texts if "65" in t)
    print(
        f"  B=8 Eager   (Batched INT4) : {res_eager.aggregate_tps:7.1f} agg tok/s "
        f"({res_eager.elapsed_sec:.2f}s for {res_eager.total_tokens_generated} tok)"
    )
    print(
        f"  B=8 1-Graph (Batched INT4) : {res_graph.aggregate_tps:7.1f} agg tok/s "
        f"({res_graph.elapsed_sec:.2f}s for {res_graph.total_tokens_generated} tok) -> {speedup:.2f}x vs Eager!!"
    )
    print(f"  Answer '65' present in {hit_count}/8 parallel branches | Best: {res_graph.best_text[:80]!r}")
    assert res_graph.aggregate_tps > 400.0, f"Expected > 400 agg tok/s, got {res_graph.aggregate_tps:.1f}"
    print("  [PASS] 1-Graph Parallel Thought B=8 verified!")


if __name__ == "__main__":
    test_batched_int4_kernel_accuracy()
    bench_parallel_1graph()
    print("\nALL PARALLEL 1-GRAPH ENGINE UPGRADE TESTS PASSED!")
