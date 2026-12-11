"""Fused Top-down Context Converter + RMSNorm Kernel for Native PHOTON.

In Native PHOTON (arXiv:2512.20687), the Context Converter projects a coarse
top-level latent vector `z: (B, D_top)` into `C` fine-grained conditioning vectors
`(B, C, D_bot)` for the bottom-level local decoder.

Fusing the projection output reshaping + RMSNorm + residual bias eliminates
intermediate HBM round-trips inside the CUDA-graphed decode loop.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from lueprism.kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_rmsnorm_add_kernel(
        x_ptr,
        weight_ptr,
        bias_ptr,
        out_ptr,
        dim: tl.constexpr,
        eps: tl.constexpr,
        has_bias: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < dim
        x = tl.load(x_ptr + row * dim + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=mask, other=1.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / dim
        rstd = 1.0 / tl.sqrt(mean_sq + eps)
        y = x * rstd * w
        if has_bias:
            b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        tl.store(out_ptr + row * dim + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def fused_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    dim = x.shape[-1]
    if HAS_TRITON and x.is_cuda and dim <= 4096:
        x_2d = x.contiguous().view(-1, dim)
        out = torch.empty_like(x_2d)
        block_d = triton.next_power_of_2(dim)
        has_b = bias is not None
        b_ptr = bias.contiguous() if has_b else weight
        _fused_rmsnorm_add_kernel[(x_2d.shape[0],)](
            x_2d,
            weight.contiguous(),
            b_ptr,
            out,
            dim=dim,
            eps=eps,
            has_bias=has_b,
            BLOCK_D=block_d,
        )
        return out.view_as(x)

    # PyTorch native C++/CUDA fused RMSNorm (1 kernel instead of 5-6 eager ops!)
    if hasattr(torch.nn.functional, "rms_norm"):
        y = torch.nn.functional.rms_norm(x, (dim,), weight, eps)
    else:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (x.float() * rms * weight.float()).to(x.dtype)
    if bias is not None:
        y = y + bias
    return y


class FusedContextConverter(nn.Module):
    """Fast Top-down Context Converter mapping `(B, D_top)` -> `(B, C, D_bot)`."""

    def __init__(
        self,
        d_top: int,
        d_bot: int,
        chunk_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_top = d_top
        self.d_bot = d_bot
        self.chunk_size = chunk_size
        self.eps = eps
        # Single GEMM replaces ConvTranspose1d for 1-step top-down expansion
        self.proj = nn.Linear(d_top, chunk_size * d_bot, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(d_bot))
        self.pos_bias = nn.Parameter(torch.zeros(chunk_size, d_bot))

    def forward(self, z_top: torch.Tensor) -> torch.Tensor:
        """Convert top latent `z_top: (B, 1, D_top)` or `(B, D_top)` -> `(B, C, D_bot)`."""
        if z_top.ndim == 3:
            z_top = z_top.squeeze(1)
        bsz = z_top.shape[0]
        expanded = self.proj(z_top).view(bsz, self.chunk_size, self.d_bot)
        normed = fused_rmsnorm(expanded, self.norm_weight, eps=self.eps)
        return normed + self.pos_bias.unsqueeze(0)
