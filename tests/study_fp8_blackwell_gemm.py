r"""Test 2: Native Blackwell / H100 FP8 Tensor Core GEMM (`torch._scaled_mm`) vs BF16.

Benchmarks 4B-scale FFN & Projection GEMMs (`M=4096, K=2048, N=8192`) on our RTX 5060 Ti (Blackwell cc=12.0).
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda")
    M, K, N = 4096, 2048, 8192
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * (K ** -0.5)

    print("==========================================================================")
    print(f" TEST 2: NATIVE FP8 TENSOR CORE GEMM ({torch.cuda.get_device_name(0)}, {M}x{K}x{N})")
    print("==========================================================================")

    # Warmup BF16
    for _ in range(5):
        y_bf16 = F.linear(x, w)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        y_bf16 = F.linear(x, w)
    torch.cuda.synchronize()
    ms_bf16 = (time.perf_counter() - t0) * 1000.0 / 30.0
    tflops_bf16 = (2.0 * M * K * N) / (ms_bf16 * 1e-3) / 1e12

    # Native FP8 E4M3FN via torch._scaled_mm
    sx = (x.abs().max() / 448.0).clamp(min=1e-12).float()
    sw = (w.abs().max() / 448.0).clamp(min=1e-12).float()
    x_fp8 = (x / sx).to(torch.float8_e4m3fn)
    w_fp8_t = (w / sw).to(torch.float8_e4m3fn).T  # column-major [K, N]

    for _ in range(5):
        y_fp8 = torch._scaled_mm(x_fp8, w_fp8_t, scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        y_fp8 = torch._scaled_mm(x_fp8, w_fp8_t, scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    ms_fp8 = (time.perf_counter() - t0) * 1000.0 / 30.0
    tflops_fp8 = (2.0 * M * K * N) / (ms_fp8 * 1e-3) / 1e12

    cos = F.cosine_similarity(y_bf16.float().reshape(-1), y_fp8.float().reshape(-1), dim=0).item()
    print(f"  BF16 F.linear        : {ms_bf16:6.3f} ms | {tflops_bf16:6.1f} TFLOPS (1.00x)")
    print(f"  FP8 torch._scaled_mm : {ms_fp8:6.3f} ms | {tflops_fp8:6.1f} TFLOPS ({ms_bf16/ms_fp8:.2f}x faster!) | Cos={cos:.6f}")


if __name__ == "__main__":
    main()
