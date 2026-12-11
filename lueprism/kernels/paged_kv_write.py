"""GPU-indexed Zero-Sync Hierarchical KV Write Kernel (CUDA Graph Safe).

Allows updating static/paged KV buffers using a GPU scalar cursor (`pos_tensor`)
without any CPU-GPU synchronization, enabling full Top+Bottom Macro-Step CUDA Graphs.
"""

from __future__ import annotations

import torch

from lueprism.kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _paged_kv_write_1step_kernel(
        k_buf_ptr,
        v_buf_ptr,
        k_new_ptr,
        v_new_ptr,
        pos_ptr,
        stride_b,
        stride_h,
        stride_s,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Grid: (batch_size * num_kv_heads,)
        pid = tl.program_id(0)
        b = pid // num_kv_heads
        h = pid % num_kv_heads

        pos = tl.load(pos_ptr).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask = offs_d < head_dim

        src_base = pid * head_dim + offs_d
        k_val = tl.load(k_new_ptr + src_base, mask=mask, other=0.0)
        v_val = tl.load(v_new_ptr + src_base, mask=mask, other=0.0)

        dst_base = b * stride_b + h * stride_h + pos * stride_s + offs_d
        tl.store(k_buf_ptr + dst_base, k_val, mask=mask)
        tl.store(v_buf_ptr + dst_base, v_val, mask=mask)


def paged_kv_write_1step(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    pos_tensor: torch.Tensor,
) -> None:
    """In-place write single-step `(B, H, 1, D)` into `(B, H, max_S, D)` at GPU index `pos_tensor`.

    Both the Triton path and the PyTorch `index_copy_` fallback are 100% CUDA Graph safe
    (zero host synchronization).
    """
    bsz, n_kv_heads, _, head_dim = k_new.shape

    if HAS_TRITON and k_buf.is_cuda and head_dim <= 256:
        block_d = triton.next_power_of_2(head_dim)
        grid = (bsz * n_kv_heads,)
        _paged_kv_write_1step_kernel[grid](
            k_buf,
            v_buf,
            k_new.contiguous(),
            v_new.contiguous(),
            pos_tensor,
            k_buf.stride(0),
            k_buf.stride(1),
            k_buf.stride(2),
            num_kv_heads=n_kv_heads,
            head_dim=head_dim,
            BLOCK_D=block_d,
        )
        return

    # CUDA-Graph-safe PyTorch fallback (GPU-side scatter with zero host sync)
    k_buf.index_copy_(2, pos_tensor, k_new)
    v_buf.index_copy_(2, pos_tensor, v_new)
