"""Key 2 (v2): Split-K Triton Fused AWQ Asymmetric INT4 GEMV Kernel.

Decompresses packed `uint8` (2 x 4-bit nibbles) directly inside GPU registers
aligned to `group_size = 64` (32 bytes per group), using Split-K parallelization
across SMs for high occupancy on RTX 5060 Ti (`sm_120`) while remaining 100%
CUDA-Graph capture-safe!
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lueprism.kernels import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _int4_asym_gemv_splitk_kernel(
        x_ptr,          # [K] bf16/fp16
        w_ptr,          # [N, K // 2] uint8 packed
        s_ptr,          # [N, K // 64] bf16/fp16
        z_ptr,          # [N, K // 64] bf16/fp16
        part_ptr,       # [SPLIT_K, N] fp32 partial sums
        N: tl.constexpr,
        K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        NUM_GROUPS: tl.constexpr = K // 64
        GROUPS_PER_SPLIT: tl.constexpr = (NUM_GROUPS + SPLIT_K - 1) // SPLIT_K
        K_HALF: tl.constexpr = K // 2
        byte_offs = tl.arange(0, 32)  # 32 bytes = 64 INT4 weights = 1 exact group

        g_start = pid_k * GROUPS_PER_SPLIT
        g_end = tl.minimum(g_start + GROUPS_PER_SPLIT, NUM_GROUPS)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for g in range(g_start, g_end):
            x_base = g * 64
            x_lo = tl.load(x_ptr + x_base + byte_offs * 2).to(tl.float32)
            x_hi = tl.load(x_ptr + x_base + byte_offs * 2 + 1).to(tl.float32)

            sg_ptrs = s_ptr + n_offs * NUM_GROUPS + g
            zg_ptrs = z_ptr + n_offs * NUM_GROUPS + g
            s = tl.load(sg_ptrs, mask=n_mask, other=0.0).to(tl.float32)[:, None]
            z = tl.load(zg_ptrs, mask=n_mask, other=0.0).to(tl.float32)[:, None]

            w_ptrs = w_ptr + n_offs[:, None] * K_HALF + (g * 32 + byte_offs[None, :])
            packed = tl.load(w_ptrs, mask=n_mask[:, None], other=0)

            w_lo = (packed & 0x0F).to(tl.float32) * s + z
            w_hi = ((packed >> 4) & 0x0F).to(tl.float32) * s + z

            acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)

        tl.store(part_ptr + pid_k * N + n_offs, acc, mask=n_mask)

    @triton.jit
    def _splitk_reduce_kernel(
        part_ptr,       # [SPLIT_K, N] fp32
        b_ptr,          # [N] bf16/fp16 (optional)
        y_ptr,          # [N] bf16/fp16
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            acc += tl.load(part_ptr + sk * N + n_offs, mask=n_mask, other=0.0)
        if HAS_BIAS:
            acc += tl.load(b_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + n_offs, acc.to(y_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _int4_asym_gemm_smallm_splitk_kernel(
        x_ptr,          # [M, K] bf16/fp16
        w_ptr,          # [N, K // 2] uint8 packed
        s_ptr,          # [N, K // 64] bf16/fp16
        z_ptr,          # [N, K // 64] bf16/fp16
        part_ptr,       # [SPLIT_K, M, N] fp32 partial sums
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Batched Split-K Tensor-Core Fused INT4 GEMM for small-batch decode (2 <= M <= 16).

        Loads packed INT4 weights ONCE per group and multiplies against all M parallel branches
        simultaneously via `tl.dot`, cutting weight bandwidth by M-fold!
        """
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        m_offs = tl.arange(0, BLOCK_M)
        m_mask = m_offs < M
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        NUM_GROUPS: tl.constexpr = K // 64
        GROUPS_PER_SPLIT: tl.constexpr = (NUM_GROUPS + SPLIT_K - 1) // SPLIT_K
        K_HALF: tl.constexpr = K // 2
        byte_offs = tl.arange(0, 32)  # 32 bytes = 64 INT4 weights = 1 exact group

        g_start = pid_k * GROUPS_PER_SPLIT
        g_end = tl.minimum(g_start + GROUPS_PER_SPLIT, NUM_GROUPS)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(g_start, g_end):
            x_base = g * 64
            x_lo = tl.load(
                x_ptr + m_offs[:, None] * K + (x_base + byte_offs[None, :] * 2),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float16)
            x_hi = tl.load(
                x_ptr + m_offs[:, None] * K + (x_base + byte_offs[None, :] * 2 + 1),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float16)

            sg_ptrs = s_ptr + n_offs * NUM_GROUPS + g
            zg_ptrs = z_ptr + n_offs * NUM_GROUPS + g
            s = tl.load(sg_ptrs, mask=n_mask, other=0.0).to(tl.float16)[:, None]
            z = tl.load(zg_ptrs, mask=n_mask, other=0.0).to(tl.float16)[:, None]

            w_ptrs = w_ptr + n_offs[:, None] * K_HALF + (g * 32 + byte_offs[None, :])
            packed = tl.load(w_ptrs, mask=n_mask[:, None], other=0)

            w_lo = (packed & 0x0F).to(tl.float16) * s + z
            w_hi = ((packed >> 4) & 0x0F).to(tl.float16) * s + z

            acc += tl.dot(x_lo, tl.trans(w_lo))
            acc += tl.dot(x_hi, tl.trans(w_hi))

        out_ptrs = part_ptr + pid_k * (M * N) + m_offs[:, None] * N + n_offs[None, :]
        tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _splitk_reduce_2d_kernel(
        part_ptr,       # [SPLIT_K, M, N] fp32
        b_ptr,          # [N] bf16/fp16 (optional)
        y_ptr,          # [M, N] bf16/fp16
        M,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            acc += tl.load(part_ptr + sk * (M * N) + pid_m * N + n_offs, mask=n_mask, other=0.0)
        if HAS_BIAS:
            acc += tl.load(b_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + pid_m * N + n_offs, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


def triton_int4_gemv(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 64,
) -> torch.Tensor:
    """Fast Split-K Triton fused INT4 GEMV for B=1 decode (`x.numel() == K`), with fallback."""
    out_features = weight_packed.shape[0]
    in_features = weight_packed.shape[1] * 2
    orig_shape = x.shape
    x_2d = x.reshape(-1, in_features)

    if (
        HAS_TRITON
        and x_2d.is_cuda
        and x_2d.shape[0] == 1
        and group_size == 64
        and (in_features % 64 == 0)
    ):
        x_1d = x_2d[0].contiguous()
        y_1d = torch.empty((out_features,), dtype=x.dtype, device=x.device)
        # Choose Split-K based on K size to saturate all 36 SMs on RTX 5060 Ti
        split_k = 8 if in_features >= 4096 else 4
        block_n = 16 if out_features <= 2048 else 32
        part = torch.empty((split_k, out_features), dtype=torch.float32, device=x.device)

        grid_gemv = (triton.cdiv(out_features, block_n), split_k)
        _int4_asym_gemv_splitk_kernel[grid_gemv](
            x_1d,
            weight_packed,
            scale,
            zero,
            part,
            N=out_features,
            K=in_features,
            SPLIT_K=split_k,
            BLOCK_N=block_n,
            num_warps=4,
        )
        b_ptr = bias if bias is not None else y_1d
        grid_red = (triton.cdiv(out_features, 256),)
        _splitk_reduce_kernel[grid_red](
            part,
            b_ptr,
            y_1d,
            N=out_features,
            SPLIT_K=split_k,
            HAS_BIAS=(bias is not None),
            BLOCK_N=256,
            num_warps=4,
        )
        return y_1d.view(*orig_shape[:-1], out_features)

    # Batched small-M Split-K Tensor-Core INT4 GEMM (2 <= M <= 16: Parallel Thought B=4/8 & Speculative K=4/8!)
    m_rows = x_2d.shape[0]
    if (
        HAS_TRITON
        and x_2d.is_cuda
        and 2 <= m_rows <= 16
        and group_size == 64
        and (in_features % 64 == 0)
    ):
        x_contig = x_2d.contiguous()
        y_2d = torch.empty((m_rows, out_features), dtype=x.dtype, device=x.device)
        split_k = 8 if in_features >= 4096 else 4
        block_n = 32
        part = torch.empty((split_k, m_rows, out_features), dtype=torch.float32, device=x.device)

        grid_gemm = (triton.cdiv(out_features, block_n), split_k)
        _int4_asym_gemm_smallm_splitk_kernel[grid_gemm](
            x_contig,
            weight_packed,
            scale,
            zero,
            part,
            M=m_rows,
            N=out_features,
            K=in_features,
            SPLIT_K=split_k,
            BLOCK_M=16,
            BLOCK_N=block_n,
            num_warps=4,
        )
        b_ptr = bias if bias is not None else y_2d
        grid_red = (triton.cdiv(out_features, 256), m_rows)
        _splitk_reduce_2d_kernel[grid_red](
            part,
            b_ptr,
            y_2d,
            M=m_rows,
            N=out_features,
            SPLIT_K=split_k,
            HAS_BIAS=(bias is not None),
            BLOCK_N=256,
            num_warps=4,
        )
        return y_2d.view(*orig_shape[:-1], out_features)

    # Fallback for prefill (M > 16) or non-64 group size
    lo = (weight_packed & 0x0F).to(x.dtype)
    hi = ((weight_packed >> 4) & 0x0F).to(x.dtype)
    w = torch.stack([lo, hi], dim=-1).view(out_features, -1, group_size)
    w_full = (w * scale.to(x.dtype).unsqueeze(-1) + zero.to(x.dtype).unsqueeze(-1)).view(out_features, in_features)
    return F.linear(x, w_full, bias)
