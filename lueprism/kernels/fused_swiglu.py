"""Fused Triton SwiGLU (`silu(gate) * up`) Kernel — eliminates intermediate VRAM writes."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lueprism.kernels import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _fused_swiglu_kernel(
        gu_ptr,     # [M, 2 * INTER] bf16/fp16 (concatenated [gate, up])
        out_ptr,    # [M, INTER] bf16/fp16
        INTER: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        offs = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < INTER

        base_in = row * (2 * INTER)
        g = tl.load(gu_ptr + base_in + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base_in + INTER + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g = g * tl.sigmoid(g)
        tl.store(out_ptr + row * INTER + offs, (silu_g * u).to(out_ptr.dtype.element_ty), mask=mask)


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute `F.silu(gate) * up` from concatenated `[..., 2 * inter_dim]` in 1 kernel."""
    inter_dim = gate_up.shape[-1] // 2
    if HAS_TRITON and gate_up.is_cuda:
        orig_shape = gate_up.shape
        gu_2d = gate_up.reshape(-1, 2 * inter_dim).contiguous()
        m = gu_2d.shape[0]
        out = torch.empty((m, inter_dim), dtype=gate_up.dtype, device=gate_up.device)
        block_d = 256
        grid = (m, triton.cdiv(inter_dim, block_d))
        _fused_swiglu_kernel[grid](gu_2d, out, INTER=inter_dim, BLOCK_D=block_d, num_warps=4)
        return out.view(*orig_shape[:-1], inter_dim)
    g, u = gate_up.split(inter_dim, dim=-1)
    return F.silu(g) * u
