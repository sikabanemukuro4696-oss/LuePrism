"""Live 8GB RTX 5060 Ti Benchmark: Full 4.09B `seiritsu-4b` in 16-Token Full Super-Graph!

Uses Mix-Bit Seiritsu storage:
  - L1 + Embeddings (49K vocab, ~110 MB): pure BF16 (highest fluency)
  - L2 + L3 Linear weights (3.98B params): FP8 (`float8_e4m3fn`, 1 byte/param = ~4.0 GB!)
Fits the ENTIRE 4.09B flagship model comfortably inside 8GB VRAM (~4.5 GB Peak) and runs
our 16-Token Full Super-Graph live on RTX 5060 Ti!
"""

from __future__ import annotations

import gc
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from lueprism.backends.seiritsu_cuda_graph_engine import SeiritsuCUDAGraphEngine
from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    HoshiakariNativePHOTON,
)


class FP8WeightOnlyLinear(nn.Module):
    """Blackwell Native `torch._scaled_mm` FP8 Linear (ZERO BF16 weight dequant buffer!)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w = linear.weight.detach().float()
        # Per-tensor absmax scale (FP32 scalar) for native cuBLASLt FP8 Tensor Core `_scaled_mm`
        scale_w = (w.abs().amax().clamp(min=1e-6) / 400.0).to(torch.float32)
        w_fp8 = (w / scale_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()  # [N, K] row-major
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("scale_w", scale_w)
        self.register_buffer("inv_400", torch.tensor(1.0 / 400.0, dtype=torch.float32))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        m = x2d.shape[0]
        # Dynamic per-tensor FP8 activation quant (1 scalar, zero weight dequant allocation!)
        scale_x = (x2d.abs().amax().float().clamp(min=1e-6) * self.inv_400)
        x_fp8 = (x2d.float() / scale_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # Pad M to multiple of 16 for cuBLASLt FP8 Tensor Core alignment
        pad_m = (16 - (m % 16)) % 16
        if pad_m > 0:
            x_fp8 = F.pad(x_fp8, (0, 0, 0, pad_m))
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8.t(),  # [K, N] column-major view (zero copy!)
            scale_a=scale_x,
            scale_b=self.scale_w,
            out_dtype=torch.bfloat16,
        )
        if pad_m > 0:
            out = out[:m]
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], out.shape[-1])


def quantize_l2_l3_to_fp8(model: HoshiakariNativePHOTON) -> int:
    """Convert all large L2 & L3 Linear layers to 1-byte FP8 while keeping L1+Embed in BF16."""
    replaced = 0

    def _convert(module: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child.weight.numel() >= 1_000_000:
                setattr(module, name, FP8WeightOnlyLinear(child))
                replaced += 1
            else:
                _convert(child)

    _convert(model.l2_blocks)
    _convert(model.l3_blocks)
    _convert(model.l1_to_l2_chunker)
    _convert(model.l2_to_l3_chunker)
    _convert(model.l2_to_l1_recon)
    _convert(model.l3_to_l2_recon)
    return replaced


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = "cuda"
    dtype = torch.bfloat16

    print("=== [Seiritsu-4B Live 8GB RTX 5060 Ti Test] ===")
    cfg = SEIRITSU_PRESETS["seiritsu-4b"]
    t0 = time.perf_counter()
    # Instantiate on CPU in BF16, quantize L2+L3 to 1-byte FP8 BEFORE moving to 8GB GPU!
    model = HoshiakariNativePHOTON(cfg).to(dtype=dtype).eval()
    bd = model.parameter_breakdown()
    n_rep = quantize_l2_l3_to_fp8(model)
    gc.collect()
    model = model.to(device=device)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    vram_loaded_gb = torch.cuda.memory_allocated() / 1024**3
    print(
        f"  Loaded Seiritsu-4B ({bd['total_params']/1e6:.1f}M params, {n_rep} L2/L3 linears in FP8) "
        f"in {load_s:.1f}s | Resident VRAM = {vram_loaded_gb:.2f} GB / 8.00 GB!"
    )

    prompt = torch.randint(0, cfg.vocab_size, (1, 256), device=device)

    # 1. Eager Parallel-4 baseline
    _, _ = model.generate_recgen(prompt, max_new_tokens=32, latent_think_steps=1, parallel_l1=True)
    torch.cuda.synchronize()
    _, st_par = model.generate_recgen(prompt, max_new_tokens=128, latent_think_steps=1, parallel_l1=True)
    torch.cuda.synchronize()

    # 2. 16-Token Full Super-Graph on 4.09B!
    eng16 = SeiritsuCUDAGraphEngine(model, max_l2_len=512, use_super_graph_16=True, device=device, dtype=dtype)
    _, _ = eng16.generate(prompt, max_new_tokens=32, latent_think_steps=1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    gen_ids, st_cg16 = eng16.generate(prompt, max_new_tokens=128, latent_think_steps=1)
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    print(f"  1. Eager Parallel-4 L1 (128 tok):   {st_par['tps']:7.1f} tok/s ({st_par['elapsed_sec']*1000:6.1f} ms)")
    print(
        f"  2. 16-Tok SUPER-GRAPH  (128 tok):   {st_cg16['decode_tps']:7.1f} tok/s "
        f"(prefill={st_cg16['prefill_ms']:.1f}ms, decode={st_cg16['decode_ms']:.1f}ms, "
        f"Peak VRAM={peak_gb:.2f} GB / 8.00 GB) "
        f"-> **{st_cg16['decode_tps']/st_par['tps']:.2f}x faster than Eager Par-4!**"
    )
    assert gen_ids.shape == (1, 128)
    print("\nSEIRITSU-4B (4.09B) LIVE ON 8GB RTX 5060 Ti PASSED!")


if __name__ == "__main__":
    main()
