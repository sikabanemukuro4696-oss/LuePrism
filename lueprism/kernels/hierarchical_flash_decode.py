"""Kernel 4: GPU-Cursor Early-Exit Hierarchical FlashDecoding (Triton + GQA Native).

Solves the large-batch HBM bandwidth bottleneck in static-KV CUDA Graphs:
- Reads `seq_len = pos_tensor[0] + 1` directly on GPU inside the Triton kernel.
- Terminates the K/V scan loop immediately at `seq_len` instead of scanning `max_seq_len`.
- Supports native GQA (`kv_head = q_head // n_rep`) without repeating/expanding K/V tensors.
- Uses Online Softmax (FlashAttention-2 style) in registers with zero HBM score writes.
- 100% CUDA Graph safe (zero host synchronization).
"""

from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn.functional as F

from lueprism.kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _hierarchical_flash_decode_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        pos_ptr,
        sm_scale,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_ob,
        stride_oh,
        n_rep: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Grid: (batch_size, num_q_heads)
        pid_b = tl.program_id(0)
        pid_qh = tl.program_id(1)
        pid_kvh = pid_qh // n_rep

        # Dynamic active length read directly from GPU memory (CUDA Graph safe!)
        seq_len = tl.load(pos_ptr).to(tl.int32) + 1

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim

        # Load query vector (1, D) into registers
        q_base = pid_b * stride_qb + pid_qh * stride_qh + offs_d
        q = tl.load(q_ptr + q_base, mask=d_mask, other=0.0).to(tl.float32) * sm_scale

        # Online softmax accumulators
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        k_head_base = pid_b * stride_kb + pid_kvh * stride_kh
        v_head_base = pid_b * stride_vb + pid_kvh * stride_vh

        offs_n = tl.arange(0, BLOCK_N)
        start_n = 0
        while start_n < seq_len:
            cur_n = start_n + offs_n
            n_mask = cur_n < seq_len
            mask_2d = n_mask[:, None] & d_mask[None, :]

            # Load K block: (BLOCK_N, BLOCK_D)
            k_ptrs = k_ptr + k_head_base + cur_n[:, None] * stride_ks + offs_d[None, :]
            k_blk = tl.load(k_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

            # Dot product scores: (BLOCK_N,)
            qk = tl.sum(k_blk * q[None, :], axis=1)
            qk = tl.where(n_mask, qk, -float("inf"))

            # Online softmax update
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_new = l_i * alpha + tl.sum(p, axis=0)

            # Load V block: (BLOCK_N, BLOCK_D) and accumulate
            v_ptrs = v_ptr + v_head_base + cur_n[:, None] * stride_vs + offs_d[None, :]
            v_blk = tl.load(v_ptrs, mask=mask_2d, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)

            m_i = m_new
            l_i = l_new
            start_n += BLOCK_N

        out = acc / tl.maximum(l_i, 1e-12)
        out_base = pid_b * stride_ob + pid_qh * stride_oh + offs_d
        tl.store(out_ptr + out_base, out.to(out_ptr.dtype.element_ty), mask=d_mask)


def hierarchical_flash_decode(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    pos_tensor: torch.Tensor,
    fallback_attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-step GQA FlashDecoding with GPU-cursor early-exit at `pos_tensor + 1`.

    Args:
        q: `(B, num_q_heads, 1, D)`
        k_buf: `(B, num_kv_heads, max_seq_len, D)`
        v_buf: `(B, num_kv_heads, max_seq_len, D)`
        pos_tensor: `(1,)` GPU scalar tensor holding current write index `pos`
            (active keys are `[0 .. pos]`, i.e. length `pos + 1`).
        fallback_attn_mask: `(1, 1, 1, max_seq_len)` bool mask used only when Triton
            is unavailable.

    Returns:
        `out`: `(B, num_q_heads, 1, D)`
    """
    bsz, num_q_heads, seq_q, head_dim = q.shape
    assert seq_q == 1, f"hierarchical_flash_decode expects seq_q=1, got {seq_q}"
    num_kv_heads = k_buf.shape[1]
    n_rep = num_q_heads // num_kv_heads

    if HAS_TRITON and q.is_cuda and k_buf.is_cuda and head_dim <= 256:
        q_in = q.contiguous()
        out = torch.empty_like(q_in)
        sm_scale = 1.0 / math.sqrt(head_dim)
        block_d = triton.next_power_of_2(head_dim)
        block_n = 64
        grid = (bsz, num_q_heads)
        _hierarchical_flash_decode_kernel[grid](
            q_in,
            k_buf,
            v_buf,
            out,
            pos_tensor,
            sm_scale,
            q_in.stride(0),
            q_in.stride(1),
            k_buf.stride(0),
            k_buf.stride(1),
            k_buf.stride(2),
            v_buf.stride(0),
            v_buf.stride(1),
            v_buf.stride(2),
            out.stride(0),
            out.stride(1),
            n_rep=n_rep,
            head_dim=head_dim,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
        )
        return out

    # PyTorch CUDA-Graph-safe fallback when Triton is unavailable (e.g. local Windows)
    if n_rep > 1:
        max_s = k_buf.shape[2]
        k_rep = (
            k_buf[:, :, None, :, :]
            .expand(bsz, num_kv_heads, n_rep, max_s, head_dim)
            .reshape(bsz, num_q_heads, max_s, head_dim)
        )
        v_rep = (
            v_buf[:, :, None, :, :]
            .expand(bsz, num_kv_heads, n_rep, max_s, head_dim)
            .reshape(bsz, num_q_heads, max_s, head_dim)
        )
    else:
        k_rep, v_rep = k_buf, v_buf

    return F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=fallback_attn_mask)
