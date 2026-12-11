"""Fused 1/16 Hierarchical KV Compression + RoPE-free Centering Signature Kernel.

Replaces multiple PyTorch eager ops (reshape, weighted sum, mean centering, L2 norm)
with a single HBM-read Triton kernel, dramatically accelerating chunked prefill for
Plugin PHOTON.
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch

from lueprism.kernels import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_kv_compress_sig_kernel(
        k_ptr,
        v_ptr,
        w_ptr,
        k_out_ptr,
        v_out_ptr,
        sig_out_ptr,
        chunk_size: tl.constexpr,
        head_dim: tl.constexpr,
        has_weights: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Program ID maps to one (batch * head * chunk_idx)
        pid = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim

        base_in = pid * chunk_size * head_dim
        acc_k = tl.zeros([BLOCK_D], dtype=tl.float32)
        acc_v = tl.zeros([BLOCK_D], dtype=tl.float32)
        acc_v_mean = tl.zeros([BLOCK_D], dtype=tl.float32)

        inv_c = 1.0 / chunk_size
        for c in range(chunk_size):
            offset = base_in + c * head_dim + offs_d
            k_val = tl.load(k_ptr + offset, mask=d_mask, other=0.0).to(tl.float32)
            v_val = tl.load(v_ptr + offset, mask=d_mask, other=0.0).to(tl.float32)
            if has_weights:
                w = tl.load(w_ptr + c).to(tl.float32)
            else:
                w = inv_c
            acc_k += k_val * w
            acc_v += v_val * w
            acc_v_mean += v_val * inv_c

        # RoPE-free centered signature: L2-normalized mean value vector
        v_norm = tl.sqrt(tl.sum(acc_v_mean * acc_v_mean, axis=0) + 1e-6)
        sig = acc_v_mean / v_norm

        base_out = pid * head_dim + offs_d
        tl.store(k_out_ptr + base_out, acc_k.to(k_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(v_out_ptr + base_out, acc_v.to(v_out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(sig_out_ptr + base_out, sig.to(sig_out_ptr.dtype.element_ty), mask=d_mask)


def fused_kv_compress_and_signature(
    k_chunks: torch.Tensor,
    v_chunks: torch.Tensor,
    chunk_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress raw KV chunks `(B, H, M, C, D)` into `(B, H, M, D)` + routing signatures.

    Returns:
        (k_comp, v_comp, signatures), each of shape `(B, H, M, D)`.
    """
    assert k_chunks.ndim == 5 and v_chunks.shape == k_chunks.shape
    bsz, n_heads, num_chunks, chunk_size, head_dim = k_chunks.shape

    use_triton = (
        HAS_TRITON
        and k_chunks.is_cuda
        and v_chunks.is_cuda
        and head_dim <= 256
    )

    if use_triton:
        k_in = k_chunks.contiguous()
        v_in = v_chunks.contiguous()
        k_out = torch.empty(
            (bsz, n_heads, num_chunks, head_dim), dtype=k_in.dtype, device=k_in.device
        )
        v_out = torch.empty_like(k_out)
        sig_out = torch.empty_like(k_out)

        has_w = chunk_weights is not None
        w_in = (
            chunk_weights.contiguous().to(device=k_in.device, dtype=torch.float32)
            if has_w
            else k_in  # dummy ptr unused when has_weights=False
        )
        block_d = triton.next_power_of_2(head_dim)
        grid = (bsz * n_heads * num_chunks,)
        _fused_kv_compress_sig_kernel[grid](
            k_in,
            v_in,
            w_in,
            k_out,
            v_out,
            sig_out,
            chunk_size=chunk_size,
            head_dim=head_dim,
            has_weights=has_w,
            BLOCK_D=block_d,
        )
        return k_out, v_out, sig_out

    # PyTorch fallback (CPU / non-Triton)
    # Keep Key and Value strictly paired from the representative position when no
    # calibrated adapter weights are supplied, so frozen Attention QK->V stays coherent.
    if chunk_weights is not None:
        w = chunk_weights.to(dtype=torch.float32, device=k_chunks.device).view(
            1, 1, 1, chunk_size, 1
        )
        k_comp = (k_chunks.float() * w).sum(dim=3).to(k_chunks.dtype)
        v_comp = (v_chunks.float() * w).sum(dim=3).to(v_chunks.dtype)
    else:
        mid = chunk_size // 2
        k_comp = k_chunks[:, :, :, mid, :].contiguous()
        v_comp = v_chunks[:, :, :, mid, :].contiguous()

    v_mean = v_chunks.float().mean(dim=3)
    sig = v_mean.to(v_chunks.dtype)
    return k_comp, v_comp, sig


def route_top_k_chunks(
    query_vec: torch.Tensor,
    chunk_signatures: torch.Tensor,
    num_valid_chunks: int,
    top_k: int = 8,
) -> torch.Tensor:
    """RoPE-free Centered Value Routing (TF-IDF-like rarity + query match).

    Subtracts the global mean signature across all chunks so repetitive filler
    cancels to ~0, making rare/unique information chunks ("needles") pop out
    at the top of the ranking.
    """
    if num_valid_chunks == 0:
        return torch.empty((query_vec.shape[0], 0), dtype=torch.long, device=query_vec.device)

    sigs = chunk_signatures[:, :, :num_valid_chunks, :].float()  # (B, H, M, D)
    # Centering: remove common background (filler) mean vector
    bg_mean = sigs.mean(dim=2, keepdim=True)
    sigs_centered = sigs - bg_mean

    # Combine (a) cosine match with centered query + (b) outlier salience (L2 norm)
    q = query_vec.float() - bg_mean.squeeze(2)
    q_norm = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
    s_norm_val = sigs_centered.norm(dim=-1)  # (B, H, M)
    s_unit = sigs_centered / (s_norm_val.unsqueeze(-1) + 1e-6)

    sim = torch.einsum("bhd,bhmd->bhm", q_norm, s_unit)
    # Salience-weighted similarity averaged across KV heads
    scores = (sim * s_norm_val + 0.5 * s_norm_val).mean(dim=1)  # (B, M)

    k = min(top_k, num_valid_chunks)
    _, top_idx = torch.topk(scores, k=k, dim=-1, largest=True, sorted=True)
    return top_idx


def route_complex_multi_hop(
    query_v_windows: torch.Tensor,         # (B, H, Q_sub, D)
    v_signatures: torch.Tensor,            # (B, H, M_buf, D)
    num_valid_chunks: int,
    top_k: int = 8,
    query_k_lf_windows: Optional[torch.Tensor] = None,  # (B, H, Q_sub, D_lf)
    k_lf_signatures: Optional[torch.Tensor] = None,     # (B, H, M_buf, D_lf)
    hop_depth: int = 2,
    head_weights: Optional[torch.Tensor] = None,        # (H,) Retrieval-Head specialization weights
    exclude_mask: Optional[torch.Tensor] = None,        # (B, M) bool mask of chunks already in L0_PIN
) -> torch.Tensor:
    """Multi-Query Max-Pool + Low-Freq RoPE-Invariant Key Hybrid + 2-Hop Associative Routing.

    Solves long + complex benchmark collapse (Multi-Needle, Multi-Hop Tracing, Temporal Override):
      1. Multi-Query Max-Pool: Scores chunks against multiple sub-windows of the recent
         question/CoT instead of 1 blurred mean vector, so multi-entity queries pull ALL entities.
      2. Low-Freq Key Hybrid: Uses the low-frequency half of K (nearly RoPE-invariant across
         32K-100K) to sharpen exact identifier/code matching alongside semantic Value routing.
      3. 2-Hop Associative Bridge: Uses Hop-1 anchor chunks' signatures as bridge queries to
         pull Hop-2 linked chunks (A -> B -> C) with zero extra LLM forward passes (<0.3 ms).
    """
    if num_valid_chunks == 0:
        return torch.empty((query_v_windows.shape[0], 0), dtype=torch.long, device=query_v_windows.device)

    sigs = v_signatures[:, :, :num_valid_chunks, :].float()  # (B, H, M, D)
    bg_mean = sigs.mean(dim=2, keepdim=True)
    sigs_c = sigs - bg_mean
    s_norm = sigs_c.norm(dim=-1)  # (B, H, M)
    s_unit = sigs_c / (s_norm.unsqueeze(-1) + 1e-6)

    # Head-weighted aggregation helper (Reform #2: Retrieval Heads outvote Streaming Heads)
    if head_weights is not None:
        hw = head_weights.to(device=sigs.device, dtype=torch.float32).view(1, -1, 1)
        hw = hw / hw.sum(dim=1, keepdim=True).clamp(min=1e-6)
        _agg = lambda x: (x * hw).sum(dim=1)
    else:
        _agg = lambda x: x.mean(dim=1)

    # 1) Multi-Query Max-Pool Value score
    qv = query_v_windows.float() - bg_mean  # (B, H, Q_sub, D)
    qv_unit = qv / (qv.norm(dim=-1, keepdim=True) + 1e-6)
    sim_v = torch.einsum("bhqd,bhmd->bhqm", qv_unit, s_unit).max(dim=2).values  # (B, H, M)
    v_score = _agg(sim_v * s_norm + 0.45 * s_norm)  # (B, M)

    # 2) Optional Low-Frequency RoPE-Invariant Key score
    if query_k_lf_windows is not None and k_lf_signatures is not None:
        ks = k_lf_signatures[:, :, :num_valid_chunks, :].float()
        k_bg = ks.mean(dim=2, keepdim=True)
        ks_c = ks - k_bg
        k_norm = ks_c.norm(dim=-1)
        ks_unit = ks_c / (k_norm.unsqueeze(-1) + 1e-6)

        qk = query_k_lf_windows.float() - k_bg
        qk_unit = qk / (qk.norm(dim=-1, keepdim=True) + 1e-6)
        sim_k = torch.einsum("bhqd,bhmd->bhqm", qk_unit, ks_unit).max(dim=2).values
        k_score = _agg(sim_k * k_norm + 0.35 * k_norm)
        # Normalize scales before blending so neither dominates arbitrarily
        v_std = v_score.std(dim=-1, keepdim=True).clamp(min=1e-6)
        k_std = k_score.std(dim=-1, keepdim=True).clamp(min=1e-6)
        hop1_scores = 0.70 * ((v_score - v_score.mean(dim=-1, keepdim=True)) / v_std) + 0.30 * (
            (k_score - k_score.mean(dim=-1, keepdim=True)) / k_std
        )
    else:
        hop1_scores = v_score

    # Treasure 1: Exclude chunks already promoted to L0_PIN so k_restored is 100% complementary!
    if exclude_mask is not None:
        hop1_scores = hop1_scores.masked_fill(exclude_mask[:, :num_valid_chunks], -1e9)

    k = min(top_k, num_valid_chunks)
    if hop_depth <= 1 or k <= 2 or num_valid_chunks <= k:
        _, top_idx = torch.topk(hop1_scores, k=k, dim=-1, largest=True, sorted=True)
        return top_idx

    # 3) 2-Hop Associative Bridge Routing (zero extra LLM forward passes!)
    bsz, n_h, n_m, hd = s_unit.shape
    k_hop1 = max(2, (k * 2) // 3)
    k_hop2 = k - k_hop1
    _, hop1_idx = torch.topk(hop1_scores, k=k_hop1, dim=-1, largest=True, sorted=True)  # (B, k_hop1)

    # Use top-3 Hop-1 anchor chunks as associative bridges
    n_seed = min(3, k_hop1)
    seed_idx = hop1_idx[:, :n_seed]  # (B, n_seed)
    gather_idx = seed_idx.view(bsz, 1, n_seed, 1).expand(bsz, n_h, n_seed, hd)
    bridge_unit = torch.gather(s_unit, dim=2, index=gather_idx)  # (B, H, n_seed, D)

    sim_h2 = torch.einsum("bhsd,bhmd->bhsm", bridge_unit, s_unit).max(dim=2).values  # (B, H, M)
    hop2_scores = _agg(sim_h2 * s_norm + 0.30 * s_norm)  # (B, M)
    # Mask out chunks already chosen in Hop-1 (and L0_PIN) so Hop-2 strictly adds new associative links
    hop2_scores = hop2_scores.scatter(1, hop1_idx, -1e9)
    if exclude_mask is not None:
        hop2_scores = hop2_scores.masked_fill(exclude_mask[:, :num_valid_chunks], -1e9)
    _, hop2_idx = torch.topk(hop2_scores, k=k_hop2, dim=-1, largest=True, sorted=True)

    # Interleave top Hop-1 + top Hop-2 at front so ±1 neighbor expansion protects both!
    return torch.cat([hop1_idx[:, :2], hop2_idx[:, :1], hop1_idx[:, 2:], hop2_idx[:, 1:]], dim=-1)
