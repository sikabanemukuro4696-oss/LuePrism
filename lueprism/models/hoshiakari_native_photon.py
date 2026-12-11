"""Hoshiakari (星明かり) — From-Scratch PHOTON-Native 3-Level Architecture.

Synthesizes every empirical finding from Tsukiakari (月明かり) upcycling and LuePrism:
  1. Asymmetric Parameter Allocation:
       - L1 (rate 1/1): Ultra-slim surface syntax encoder/decoder (bounded O(1) chunk window)
       - L2 (rate 1/4): Wide concept & memory core (~45-50% of weights)
       - L3 (rate 1/16): Deepest reasoning core (~30-35% of weights) with Native Latent
         Thinking Loop (Coconut-style recurrent refinement before emitting L1 tokens)
  2. Proven Orthogonal-Subspace LinearChunker (NOT bottleneck attention):
       - Empirical ablation (`bench_mini_context_encoder.py`) proved `Linear(C*D_in, D_out)`
         preserves intra-chunk token order via orthogonal subspaces (+2.72 vs +0.23).
  3. 3:1 Hybrid Gated DeltaNet + NoPE Global GQA Attention in L2 & L3:
       - 75% Gated DeltaNet layers -> O(1) recurrent state (zero growing KV cache!)
       - 25% NoPE (No Positional Encoding) Global GQA -> 16x (L2) to 64x (L3) native KV
         compression AND zero RoPE co-refresh cost when mounting 2M-token SSD pages!
  4. Native LuePrism SSD Co-Processor Heads:
       - `dsa_probe_head`: emits 4-sub-probe INT8 Lightning Indexer vectors directly from L2
       - `uncertainty_head`: epistemic uncertainty gate to trigger SSD `<retrieve>`
  5. Optional 1.58-bit Ternary QAT (`BitLinear` STE) from Step 0:
       - 3B parameters compress to ~0.75 GB VRAM (fits effortlessly on 8GB RTX 5060 Ti).
  6. All Tsukiakari Training Optimizations Built In:
       - Chunked CE loss (`loss_chunk_size=2048`), Vectorized Top-K Sparse KD,
         Aux L2->L1 & L3->L2 reconstruction loss, and `meta_delta_shuffle` diagnostic.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file


# ==============================================================================
# 1. Configuration & Presets
# ==============================================================================


@dataclass
class HoshiakariConfig:
    """Architecture config for From-Scratch PHOTON-Native Hoshiakari models."""

    vocab_size: int = 151936  # Qwen2.5/Qwen3 compatible for direct Top-64 Logit KD (248320 for Qwen4)
    c1_chunk: int = 4         # L1 -> L2 compression ratio
    c2_chunk: int = 4         # L2 -> L3 compression ratio (total 16x)

    # Asymmetric widths: keep L1 ultra-slim, concentrate capacity in L2 & L3!
    d_l1: int = 512
    d_l2: int = 1024
    d_l3: int = 1536

    # Layer counts
    n_l1_enc: int = 2
    n_l1_dec: int = 2
    n_l2_layers: int = 8      # 3:1 Hybrid (6 DeltaNet + 2 NoPE Global GQA)
    n_l3_layers: int = 4      # 3:1 Hybrid (3 DeltaNet + 1 NoPE Global GQA)

    # Attention / DeltaNet heads
    l1_heads: int = 8
    l1_kv_heads: int = 2
    l2_heads: int = 16
    l2_kv_heads: int = 4
    l3_heads: int = 16
    l3_kv_heads: int = 4

    # MLP expansion ratio (SwiGLU)
    mlp_ratio: float = 2.75

    # Native Latent Thinking Loop (Coconut-style recurrent refinement in L3)
    default_latent_think_steps: int = 2
    max_latent_think_steps: int = 8

    # Hybrid 3:1 schedule: every `hybrid_global_every`-th layer (1-indexed) is NoPE Global GQA
    hybrid_global_every: int = 4

    # Native LuePrism DSA Lightning Indexer head (4 sub-probes x 64 dims = 256)
    dsa_num_probes: int = 4
    dsa_probe_dim: int = 64

    # Native 1.58-bit Ternary QAT (`BitLinear` STE) & Seiritsu v2 options
    use_ternary_qat: bool = False
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    deltanet_chunk_size: int = 64     # Chunkwise WY parallel matmul block size (38.9x faster than seq!)
    enable_parallel_l1: bool = True   # Parallel-4 L1 fast chunk decode (4.17x faster L1!)
    # ByteDance Over-Tokenized Transformer (arXiv:2501.16975): decoupled massive N-gram input table!
    over_encoding_buckets: int = 0    # e.g. 262144 or 1048576 (0 = disabled for backward compat)
    over_encoding_dim: int = 128      # compact low-rank N-gram embed dim -> projected to d_l1

    @property
    def total_chunk(self) -> int:
        return self.c1_chunk * self.c2_chunk

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "HoshiakariConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


HOSHIAKARI_PRESETS: Dict[str, HoshiakariConfig] = {
    # Fast local RTX 5060 Ti dev / ablation preset (~135M params, ~57% in L2+L3 ex-embed)
    "hoshiakari-150m-dev": HoshiakariConfig(
        vocab_size=151936,
        d_l1=384,
        d_l2=768,
        d_l3=1024,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=8,
        n_l3_layers=4,
        l1_heads=6,
        l1_kv_heads=2,
        l2_heads=12,
        l2_kv_heads=4,
        l3_heads=16,
        l3_kv_heads=4,
    ),
    # 1B Prototype (~1.05B params, >80% of non-embed weights in L2+L3, ~$40-$80 Spot H100)
    "hoshiakari-1b": HoshiakariConfig(
        vocab_size=151936,
        d_l1=768,
        d_l2=1536,
        d_l3=2304,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=16,
        n_l3_layers=8,
        l1_heads=12,
        l1_kv_heads=4,
        l2_heads=16,
        l2_kv_heads=4,
        l3_heads=24,
        l3_kv_heads=4,
    ),
    # 3B Core (~3.2B params, >86% of non-embed weights in L2+L3, ~0.78 GB in 1.58-bit!)
    "hoshiakari-3b": HoshiakariConfig(
        vocab_size=151936,
        d_l1=1024,
        d_l2=2304,
        d_l3=3456,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=20,
        n_l3_layers=12,
        l1_heads=16,
        l1_kv_heads=4,
        l2_heads=24,
        l2_kv_heads=4,
        l3_heads=27,
        l3_kv_heads=3,
    ),
}

# Official Seiritsu (星律) v2 Presets — Empirically Verified Golden Ratio:
#   Width = 1 : 1.5 : 2 | L1 = 2+2 | L2:L3 = 2:1 | DeltaNet:NoPE = 3:1 | Chunk = 4x4 | Vocab = 49,152
SEIRITSU_PRESETS: Dict[str, HoshiakariConfig] = {
    "seiritsu-150m-dev": HoshiakariConfig(
        vocab_size=49152,
        d_l1=512,
        d_l2=768,
        d_l3=1024,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=8,
        n_l3_layers=4,
        l1_heads=8,
        l1_kv_heads=2,
        l2_heads=12,
        l2_kv_heads=4,
        l3_heads=16,
        l3_kv_heads=4,
    ),
    "seiritsu-1b": HoshiakariConfig(
        vocab_size=49152,
        d_l1=1024,
        d_l2=1536,
        d_l3=2048,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=16,
        n_l3_layers=8,
        l1_heads=16,
        l1_kv_heads=4,
        l2_heads=16,
        l2_kv_heads=4,
        l3_heads=16,
        l3_kv_heads=4,
    ),
    "seiritsu-4b": HoshiakariConfig(
        vocab_size=49152,
        d_l1=1536,
        d_l2=2304,
        d_l3=3072,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=20,
        n_l3_layers=10,
        l1_heads=16,
        l1_kv_heads=4,
        l2_heads=24,
        l2_kv_heads=4,
        l3_heads=24,
        l3_kv_heads=4,
    ),
}


# ==============================================================================
# 2. Core Building Blocks (BitLinear STE, SwiGLU, Gated DeltaNet, NoPE GQA)
# ==============================================================================


class BitLinear(nn.Linear):
    """BitNet b1.58 Ternary QAT Linear layer (optional via `use_ternary_qat`).

    Quantizes weights to {-1, 0, +1} * scale via Straight-Through Estimator (STE)
    and activations to per-token symmetric INT8 during forward, keeping full BF16/FP32
    master weights for stable AdamW updates.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        # Absmean ternary weight quantization with STE
        scale_w = w.abs().mean().clamp(min=1e-5)
        w_q = (w / scale_w).round().clamp(-1.0, 1.0) * scale_w
        w_ste = w + (w_q - w).detach()

        # Per-token absmax INT8 activation quantization with STE
        scale_x = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        x_q = (x / scale_x).round().clamp(-127.0, 127.0) * scale_x
        x_ste = x + (x_q - x).detach()
        return F.linear(x_ste, w_ste, self.bias)


def make_linear(in_f: int, out_f: int, use_ternary: bool = False, bias: bool = False) -> nn.Linear:
    cls = BitLinear if use_ternary else nn.Linear
    return cls(in_f, out_f, bias=bias)


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.75, use_ternary: bool = False) -> None:
        super().__init__()
        hidden = int(round(dim * mlp_ratio / 64.0)) * 64
        self.gate_proj = make_linear(dim, hidden, use_ternary=use_ternary)
        self.up_proj = make_linear(dim, hidden, use_ternary=use_ternary)
        self.down_proj = make_linear(hidden, dim, use_ternary=use_ternary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class OrthogonalLinearChunker(nn.Module):
    """Proven Orthogonal-Subspace Chunker (`Linear(C * D_in, D_out)`).

    Preserves intra-chunk token order via disjoint subspaces (proven +2.72 vs +0.23
    over bottleneck attention in `tests/bench_mini_context_encoder.py`).
    """

    def __init__(self, d_in: int, d_out: int, chunk_size: int = 4, use_ternary: bool = False) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.chunk_size = chunk_size
        self.in_norm = nn.RMSNorm(d_in)
        self.proj = make_linear(d_in * chunk_size, d_out, use_ternary=use_ternary)
        self.out_norm = nn.RMSNorm(d_out)

    def forward(self, x_chunks: torch.Tensor) -> torch.Tensor:
        # x_chunks: [B, M, C, D_in] -> [B, M, D_out]
        bsz, m, c, dim = x_chunks.shape
        x_norm = self.in_norm(x_chunks).reshape(bsz, m, c * dim)
        return self.out_norm(self.proj(x_norm))


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Chunkwise WY-Representation Parallel Gated DeltaNet (Seiritsu v2).

    Inputs:
      q, k, v : [B, H, T, Dh] (L2-normalized q & k)
      alpha   : [B, H, T] in (0, 1)
      beta    : [B, H, T] in (0, 1)
      state   : Optional [B, H, Dh, Dh]
    Returns:
      out     : [B, H, T, Dh]
      S_final : [B, H, Dh, Dh]

    Mathematically identical to exact sequential recurrence (`max_diff < 1e-4`),
    replacing `T` sequential steps with `T / chunk_size` Tensor-Core batched GEMMs!
    """
    bsz, n_heads, orig_t, dh = q.shape
    c = min(chunk_size, orig_t)
    pad = (c - (orig_t % c)) % c

    qf = q.float()
    kf = k.float()
    vf = v.float()
    af = alpha.float().clamp(min=1e-6, max=1.0)
    bf = beta.float()

    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad), value=0.0)
        kf = F.pad(kf, (0, 0, 0, pad), value=0.0)
        vf = F.pad(vf, (0, 0, 0, pad), value=0.0)
        af = F.pad(af, (0, pad), value=1.0)
        bf = F.pad(bf, (0, pad), value=0.0)

    t_pad = qf.shape[2]
    n_chunks = t_pad // c

    qc = qf.view(bsz, n_heads, n_chunks, c, dh)
    kc = kf.view(bsz, n_heads, n_chunks, c, dh)
    vc = vf.view(bsz, n_heads, n_chunks, c, dh)
    ac = af.view(bsz, n_heads, n_chunks, c)
    bc = bf.view(bsz, n_heads, n_chunks, c)

    log_a = torch.log(ac)
    log_g = log_a.cumsum(dim=-1)                          # [B, H, Nc, C]
    gamma = torch.exp(log_g)                              # [B, H, Nc, C]

    diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)      # [B, H, Nc, C, C]
    mask_strict = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=-1)
    mask_causal = torch.tril(torch.ones(c, c, dtype=torch.bool, device=q.device), diagonal=0)
    eye = torch.eye(c, dtype=torch.float32, device=q.device)

    decay_strict = torch.exp(diff.masked_fill(~mask_strict, 0.0)) * mask_strict
    decay_causal = torch.exp(diff.masked_fill(~mask_causal, 0.0)) * mask_causal

    # Solve (I + A) @ [W | U_raw] = [diag(beta*gamma) K | diag(beta) V] for ALL chunks in parallel!
    kk = torch.matmul(kc, kc.transpose(-1, -2))
    L_mat = eye + (bc.unsqueeze(-1) * decay_strict * kk)
    rhs_k = (bc * gamma).unsqueeze(-1) * kc
    rhs_v = bc.unsqueeze(-1) * vc
    WU = torch.linalg.solve_triangular(
        L_mat, torch.cat([rhs_k, rhs_v], dim=-1), upper=False, unitriangular=True
    )
    W, U_raw = WU.chunk(2, dim=-1)                        # each [B, H, Nc, C, Dh]

    qk_decay = torch.matmul(qc, kc.transpose(-1, -2)) * decay_causal
    q_gamma = qc * gamma.unsqueeze(-1)
    log_g_end = log_g[..., -1:]                           # [B, H, Nc, 1]
    gamma_end = torch.exp(log_g_end)                      # [B, H, Nc, 1]
    k_decay = kc * torch.exp(log_g_end - log_g).unsqueeze(-1)

    if state is None:
        S = torch.zeros(bsz, n_heads, dh, dh, device=q.device, dtype=torch.float32)
    else:
        S = state.float()

    outs: List[torch.Tensor] = []
    for idx in range(n_chunks):
        U_c = U_raw[:, :, idx] - torch.matmul(W[:, :, idx], S)
        O_c = torch.matmul(q_gamma[:, :, idx], S) + torch.matmul(qk_decay[:, :, idx], U_c)
        outs.append(O_c)
        S = S * gamma_end[:, :, idx].unsqueeze(-1) + torch.matmul(k_decay[:, :, idx].transpose(-1, -2), U_c)

    out = torch.cat(outs, dim=2)[:, :, :orig_t, :]
    return out, S


class GatedDeltaNetLayer(nn.Module):
    """Gated DeltaNet Linear-Time Sequence Mixer (75% of L2 & L3 layers).

    Maintains a fixed-size O(1) associative memory matrix `S` per head (`[B, H, Dh, Dh]`):
      S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - alpha_t * S_{t-1}^T k_t)^T
      o_t = S_t^T q_t

    Automatically uses **Exact Chunkwise WY Parallel MatMul** (`chunk_gated_delta_rule`)
    for training/prefill (`seq_len >= 16`) and ultra-fast single-step recurrence for RecGen!
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        use_ternary: bool = False,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must divide num_heads={num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = chunk_size

        self.qkv_proj = make_linear(dim, dim * 3, use_ternary=use_ternary)
        # Per-head forget gate alpha in (0, 1) and delta write rate beta in (0, 1)
        self.alpha_proj = nn.Linear(dim, num_heads, bias=True)
        self.beta_proj = nn.Linear(dim, num_heads, bias=True)
        # Output gate (Gated Linear Attention / Mamba-2 style SiLU gate)
        self.g_proj = make_linear(dim, dim, use_ternary=use_ternary)
        self.out_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = make_linear(dim, dim, use_ternary=use_ternary)

        # Initialize alpha bias positive (~0.92 retention) for smooth long-range credit assignment
        with torch.no_grad():
            self.alpha_proj.bias.fill_(2.5)
            self.beta_proj.bias.fill_(-1.0)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        force_sequential: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, D]
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim)

        # L2-normalize q & k so delta rule eigenvalues stay strictly bounded <= 1.0
        q = F.normalize(q, p=2, dim=-1, eps=1e-5)
        k = F.normalize(k, p=2, dim=-1, eps=1e-5)

        alpha = torch.sigmoid(self.alpha_proj(x))  # [B, T, H]
        beta = torch.sigmoid(self.beta_proj(x))    # [B, T, H]

        if (not force_sequential) and seq_len >= 16:
            # Fast Exact Chunkwise WY Parallel Path (10-20x faster on GPU!)
            out_h, S = chunk_gated_delta_rule(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                alpha.transpose(1, 2),
                beta.transpose(1, 2),
                state=state,
                chunk_size=self.chunk_size,
            )
            out = out_h.transpose(1, 2).to(x.dtype)
        else:
            alpha_u = alpha.unsqueeze(-1).unsqueeze(-1)  # [B, T, H, 1, 1]
            beta_u = beta.unsqueeze(-1)                  # [B, T, H, 1]
            if state is None:
                S = torch.zeros(
                    bsz, self.num_heads, self.head_dim, self.head_dim,
                    device=x.device, dtype=torch.float32,
                )
            else:
                S = state.float()

            outputs: List[torch.Tensor] = []
            no_grad = not torch.is_grad_enabled()
            for t in range(seq_len):
                qt = q[:, t].float()
                kt = k[:, t].float()
                vt = v[:, t].float()
                at = alpha_u[:, t].float()
                bt = beta_u[:, t].float()

                if no_grad:
                    S.mul_(at)
                    pred = torch.matmul(kt.unsqueeze(-2), S).squeeze(-2)
                    delta = (vt - pred) * bt
                    S.add_(kt.unsqueeze(-1) * delta.unsqueeze(-2))
                    ot = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2)
                else:
                    S = S * at
                    pred = torch.matmul(kt.unsqueeze(-2), S).squeeze(-2)
                    delta = (vt - pred) * bt
                    S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                    ot = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2)
                outputs.append(ot.to(x.dtype))
            out = torch.stack(outputs, dim=1)  # [B, T, H, Dh]

        out = self.out_norm(out).reshape(bsz, seq_len, self.dim)
        out = out * F.silu(self.g_proj(x))
        return self.o_proj(out), S.to(x.dtype)


class NoPEGlobalGQAAttention(nn.Module):
    """NoPE (No Positional Encoding) Global Grouped-Query Attention (25% of L2 & L3 layers).

    Because there is NO RoPE on these global retrieval layers:
      - Mounting any 2M-token SSD L2 page requires **0.00 ms** RoPE co-refresh!
      - Combined with L2 (4x) and 3:1 Hybrid (4x), KV cache is natively **16x smaller**
        at L2 and **64x smaller** at L3!
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        use_ternary: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.n_rep = num_heads // num_kv_heads

        self.q_proj = make_linear(dim, num_heads * self.head_dim, use_ternary=use_ternary)
        self.k_proj = make_linear(dim, num_kv_heads * self.head_dim, use_ternary=use_ternary)
        self.v_proj = make_linear(dim, num_kv_heads * self.head_dim, use_ternary=use_ternary)
        self.o_proj = make_linear(num_heads * self.head_dim, dim, use_ternary=use_ternary)
        # QK-Norm (Qwen3 / Gemma-2 lesson): prevents attention logit blowup in NoPE layers!
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_causal: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_kv = (k, v)

        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v

        use_causal = is_causal and (seq_len > 1) and (past_kv is None)
        out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=use_causal)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.dim)
        return self.o_proj(out), new_kv


class HybridBlock(nn.Module):
    """Single Transformer/DeltaNet block for L1, L2, or L3."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_ratio: float = 2.75,
        is_global_attn: bool = False,
        use_ternary: bool = False,
    ) -> None:
        super().__init__()
        self.is_global_attn = is_global_attn
        self.norm1 = nn.RMSNorm(dim)
        if is_global_attn:
            self.mixer = NoPEGlobalGQAAttention(dim, num_heads, num_kv_heads, use_ternary=use_ternary)
        else:
            self.mixer = GatedDeltaNetLayer(dim, num_heads, use_ternary=use_ternary)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_ratio=mlp_ratio, use_ternary=use_ternary)

    def forward(self, x: torch.Tensor, cache=None, is_causal: bool = True):
        h = self.norm1(x)
        if self.is_global_attn:
            mixed, new_cache = self.mixer(h, past_kv=cache, is_causal=is_causal)
        else:
            mixed, new_cache = self.mixer(h, state=cache)
        x = x + mixed
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class LocalChunkAttentionBlock(nn.Module):
    """Bounded Chunk-Local Causal Attention Block for Ultra-Slim L1 Surface Layer.

    Strictly operates within a single chunk `[1 meta-context + C1 tokens]` -> O(1) KV!
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_ratio: float = 2.75,
        use_ternary: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = NoPEGlobalGQAAttention(dim, num_heads, num_kv_heads, use_ternary=use_ternary)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_ratio=mlp_ratio, use_ternary=use_ternary)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, new_kv = self.attn(self.norm1(x), past_kv=past_kv, is_causal=True)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


# ==============================================================================
# 3. Full Hoshiakari Native 3-Level PHOTON Model
# ==============================================================================


class OverEncodingNgramInput(nn.Module):
    """ByteDance Over-Tokenized Transformer Input Over-Encoding (arXiv:2501.16975).

    Decouples input & output vocabularies: keeps `lm_head` tiny (49K) while adding a
    massive O(1)-lookup 2-gram + 3-gram hash embedding table on the INPUT side!
    Zero `lm_head` slowdown, ~0% extra FLOPs, significant log-linear loss reduction.
    """

    def __init__(self, num_buckets: int, oe_dim: int, d_l1: int) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.bigram_embed = nn.Embedding(num_buckets, oe_dim)
        self.trigram_embed = nn.Embedding(num_buckets, oe_dim)
        self.in_norm = nn.RMSNorm(oe_dim * 2)
        self.proj = nn.Linear(oe_dim * 2, d_l1, bias=False)
        # Learnable residual gate matching embed_tokens std (~0.02) so OE never drowns unigrams!
        self.oe_gate = nn.Parameter(torch.tensor(0.05))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, T]
        prev1 = F.pad(input_ids[:, :-1], (1, 0), value=0)
        prev2 = F.pad(input_ids[:, :-2], (2, 0), value=0)
        # Fast collision-resistant multiplicative mixing hashes (100% GPU vectorized!)
        h2 = ((prev1 * 1000003) ^ input_ids).remainder(self.num_buckets)
        h3 = ((prev2 * 1000033) ^ (prev1 * 1000003) ^ input_ids).remainder(self.num_buckets)
        oe = torch.cat([self.bigram_embed(h2), self.trigram_embed(h3)], dim=-1)
        return self.oe_gate * self.proj(self.in_norm(oe))


class HoshiakariNativePHOTON(nn.Module):
    """From-Scratch PHOTON-Native 3-Level Model (`星明かり / Hoshiakari`)."""

    def __init__(self, config: HoshiakariConfig) -> None:
        super().__init__()
        self.config = config
        c = config

        # Token Embeddings (at ultra-slim L1 width `d_l1`!)
        self.embed_tokens = nn.Embedding(c.vocab_size, c.d_l1)
        self.over_encoder = (
            OverEncodingNgramInput(c.over_encoding_buckets, c.over_encoding_dim, c.d_l1)
            if c.over_encoding_buckets > 0
            else None
        )
        # Learnable chunk-position embedding inside each C1=4 local L1 window
        self.l1_chunk_pos = nn.Parameter(torch.zeros(1, 1, c.c1_chunk + 1, c.d_l1))

        # --- Level 1 (Rate 1/1): Ultra-Slim Surface Encoder & Top-Down Decoder ---
        self.l1_encoder = nn.ModuleList([
            LocalChunkAttentionBlock(c.d_l1, c.l1_heads, c.l1_kv_heads, c.mlp_ratio, c.use_ternary_qat)
            for _ in range(c.n_l1_enc)
        ])
        self.l1_decoder = nn.ModuleList([
            LocalChunkAttentionBlock(c.d_l1, c.l1_heads, c.l1_kv_heads, c.mlp_ratio, c.use_ternary_qat)
            for _ in range(c.n_l1_dec)
        ])
        self.l1_final_norm = nn.RMSNorm(c.d_l1)
        self.lm_head = nn.Linear(c.d_l1, c.vocab_size, bias=False)
        if c.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # --- Level 1 <-> Level 2 Bridges (Orthogonal LinearChunker + Converter) ---
        self.l1_to_l2_chunker = OrthogonalLinearChunker(c.d_l1, c.d_l2, c.c1_chunk, c.use_ternary_qat)
        self.l2_to_l1_converter = nn.Sequential(
            nn.RMSNorm(c.d_l2),
            make_linear(c.d_l2, c.d_l1, use_ternary=c.use_ternary_qat),
            nn.RMSNorm(c.d_l1),
        )
        # Aux reconstruction head (L2 -> C1 * L1) to guarantee zero chunker collapse
        self.l2_to_l1_recon = nn.Linear(c.d_l2, c.c1_chunk * c.d_l1, bias=False)
        # Initial meta-context token for chunk 0
        self.l1_bos_meta = nn.Parameter(torch.zeros(1, 1, 1, c.d_l1))

        # --- Level 2 (Rate 1/4): 3:1 Hybrid Gated DeltaNet + NoPE Global GQA ---
        self.l2_blocks = nn.ModuleList([
            HybridBlock(
                dim=c.d_l2,
                num_heads=c.l2_heads,
                num_kv_heads=c.l2_kv_heads,
                mlp_ratio=c.mlp_ratio,
                is_global_attn=((i + 1) % c.hybrid_global_every == 0),
                use_ternary=c.use_ternary_qat,
            )
            for i in range(c.n_l2_layers)
        ])
        self.l2_norm = nn.RMSNorm(c.d_l2)

        # --- Level 2 <-> Level 3 Bridges ---
        self.l2_to_l3_chunker = OrthogonalLinearChunker(c.d_l2, c.d_l3, c.c2_chunk, c.use_ternary_qat)
        self.l3_to_l2_converter = nn.Sequential(
            nn.RMSNorm(c.d_l3),
            make_linear(c.d_l3, c.d_l2, use_ternary=c.use_ternary_qat),
            nn.RMSNorm(c.d_l2),
        )
        self.l3_to_l2_recon = nn.Linear(c.d_l3, c.c2_chunk * c.d_l2, bias=False)
        self.l2_bos_meta = nn.Parameter(torch.zeros(1, 1, c.d_l2))

        # --- Level 3 (Rate 1/16): Deepest Reasoning Core + Native Latent Thinking Loop ---
        self.l3_blocks = nn.ModuleList([
            HybridBlock(
                dim=c.d_l3,
                num_heads=c.l3_heads,
                num_kv_heads=c.l3_kv_heads,
                mlp_ratio=c.mlp_ratio,
                is_global_attn=((i + 1) % c.hybrid_global_every == 0),
                use_ternary=c.use_ternary_qat,
            )
            for i in range(c.n_l3_layers)
        ])
        self.l3_norm = nn.RMSNorm(c.d_l3)
        # Learnable step embeddings + residual gate for Coconut/CODI Latent Thinking Loops
        self.l3_think_step_embed = nn.Embedding(c.max_latent_think_steps, c.d_l3)
        self.l3_think_gate = nn.Parameter(torch.full((c.d_l3,), 0.25))
        # Chunk-Level Mixture-of-Recursions (MoR) difficulty gate: K=1 (easy) vs K=4 (hard)!
        self.l3_difficulty_gate = nn.Linear(c.d_l3, 1, bias=True)

        # --- Native LuePrism SSD Co-Processor Heads (Zero-Cost during L2!) ---
        self.dsa_probe_head = nn.Linear(c.d_l2, c.dsa_num_probes * c.dsa_probe_dim, bias=False)
        self.uncertainty_head = nn.Linear(c.d_l2, 1, bias=True)
        # Seiritsu v2: Parallel-4 L1 learned slot queries (emits C1=4 tokens in 1 L1 pass!)
        self.l1_parallel_queries = nn.Parameter(torch.randn(1, c.c1_chunk, c.d_l1) * 0.02)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, BitLinear)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # Re-apply GatedDeltaNet stable alpha/beta biases
        for m in self.modules():
            if isinstance(m, GatedDeltaNetLayer):
                with torch.no_grad():
                    m.alpha_proj.bias.fill_(2.5)
                    m.beta_proj.bias.fill_(-1.0)

    def parameter_breakdown(self) -> Dict[str, float]:
        """Exact parameter distribution proving Asymmetric L2+L3 concentration."""
        def _cnt(mods) -> int:
            return sum(p.numel() for p in mods.parameters())

        embed = self.embed_tokens.weight.numel()
        l1 = _cnt(self.l1_encoder) + _cnt(self.l1_decoder) + self.l1_chunk_pos.numel() + self.l1_bos_meta.numel()
        l2 = (
            _cnt(self.l1_to_l2_chunker)
            + _cnt(self.l2_blocks)
            + _cnt(self.l2_to_l1_converter)
            + _cnt(self.l2_to_l1_recon)
            + _cnt(self.dsa_probe_head)
            + _cnt(self.uncertainty_head)
            + self.l2_bos_meta.numel()
        )
        l3 = (
            _cnt(self.l2_to_l3_chunker)
            + _cnt(self.l3_blocks)
            + _cnt(self.l3_to_l2_converter)
            + _cnt(self.l3_to_l2_recon)
            + _cnt(self.l3_think_step_embed)
            + self.l3_think_gate.numel()
        )
        total = sum(p.numel() for p in self.parameters())
        non_embed = max(1, total - embed)
        return {
            "total_params": total,
            "embed_params": embed,
            "l1_params": l1,
            "l2_params": l2,
            "l3_params": l3,
            "non_embed_params": non_embed,
            "l2_l3_share_of_non_embed_pct": 100.0 * (l2 + l3) / non_embed,
            "effective_active_params_per_token": embed * 0.0 + l1 + (l2 / self.config.c1_chunk) + (l3 / self.config.total_chunk),
            "bf16_mb": total * 2.0 / 1024**2,
            "int4_mb": total * 0.55 / 1024**2,
            "ternary_158bit_mb": total * 0.22 / 1024**2,
        }

    def kv_compression_ratio(self) -> Dict[str, float]:
        """Exact native KV cache compression vs a flat standard Transformer of width d_l2."""
        c = self.config
        n_l2_global = sum(1 for b in self.l2_blocks if b.is_global_attn)
        n_l3_global = sum(1 for b in self.l3_blocks if b.is_global_attn)
        # KV elements per token (K and V across global attention layers only; DeltaNet is O(1)!)
        l2_kv_per_tok = (2 * n_l2_global * c.l2_kv_heads * (c.d_l2 // c.l2_heads)) / c.c1_chunk
        l3_kv_per_tok = (2 * n_l3_global * c.l3_kv_heads * (c.d_l3 // c.l3_heads)) / c.total_chunk
        hoshiakari_kv_per_tok = l2_kv_per_tok + l3_kv_per_tok

        # Comparable flat Transformer with `n_l2_layers + n_l3_layers` GQA layers at `d_l2`
        flat_layers = c.n_l2_layers + c.n_l3_layers
        flat_kv_per_tok = 2 * flat_layers * c.l2_kv_heads * (c.d_l2 // c.l2_heads)
        ratio = flat_kv_per_tok / max(1e-6, hoshiakari_kv_per_tok)
        return {
            "hoshiakari_kv_elems_per_tok": hoshiakari_kv_per_tok,
            "flat_kv_elems_per_tok": flat_kv_per_tok,
            "native_kv_compression_x": ratio,
            "native_kv_reduction_pct": 100.0 * (1.0 - 1.0 / ratio),
            "l2_global_layers": n_l2_global,
            "l3_global_layers": n_l3_global,
            "deltanet_o1_layers": (c.n_l2_layers - n_l2_global) + (c.n_l3_layers - n_l3_global),
        }

    def _run_l3_with_latent_thinking(
        self,
        h3: torch.Tensor,
        latent_think_steps: Optional[int] = None,
        l3_caches: Optional[List] = None,
        adaptive_mor: bool = False,
        mor_threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, List]:
        """Run L3 reasoning core with `K` Coconut/CODI latent thinking loops + optional MoR early-exit."""
        steps = latent_think_steps if latent_think_steps is not None else self.config.default_latent_think_steps
        steps = max(1, min(steps, self.config.max_latent_think_steps))

        cur = h3
        new_caches: List = [None] * len(self.l3_blocks)
        diff_gate: Optional[torch.Tensor] = None

        for s in range(steps):
            step_vec = self.l3_think_step_embed.weight[s].view(1, 1, -1)
            x_in = cur + step_vec
            for i, blk in enumerate(self.l3_blocks):
                # Only update persistent inference cache on the final thinking pass
                cache_in = l3_caches[i] if (l3_caches is not None and s == steps - 1) else None
                x_in, c_out = blk(x_in, cache=cache_in, is_causal=True)
                if s == 0 or s == steps - 1:
                    new_caches[i] = c_out
            if s == 0:
                cur = x_in
                if adaptive_mor and steps > 1:
                    diff_gate = torch.sigmoid(self.l3_difficulty_gate(cur))  # [B, M3, 1]
                    # Contiguous Chunk-Level Early-Exit during eval/inference if easy!
                    if (not self.training) and float(diff_gate.max().item()) < mor_threshold:
                        break
            else:
                delta = self.l3_think_gate.view(1, 1, -1) * (x_in - cur)
                if diff_gate is not None:
                    delta = delta * diff_gate
                cur = cur + delta
        return self.l3_norm(cur), new_caches

    def forward_hier(
        self,
        input_ids: torch.Tensor,
        latent_think_steps: Optional[int] = None,
        shuffle_meta: bool = False,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Full parallel hierarchical forward pass (exact training & evaluation path).

        Requires `T` divisible by `total_chunk` (default 16); pads internally if needed
        and slices back to `T` seamlessly.
        """
        bsz, orig_t = input_ids.shape
        c1 = self.config.c1_chunk
        c2 = self.config.c2_chunk
        tc = self.config.total_chunk

        pad = (tc - (orig_t % tc)) % tc
        if pad > 0:
            ids = F.pad(input_ids, (0, pad), value=0)
        else:
            ids = input_ids
        bsz, t_pad = ids.shape
        m2 = t_pad // c1   # L2 sequence length (T / 4)
        m3 = t_pad // tc   # L3 sequence length (T / 16)

        # 1. Ultra-slim L1 Bottom-Up Chunk-Local Encoding (+ optional Over-Encoding N-gram Input!)
        x_emb = self.embed_tokens(ids)                                 # [B, T, d_l1]
        if self.over_encoder is not None:
            x_emb = x_emb + self.over_encoder(ids)
        x_chunks = x_emb.view(bsz * m2, c1, self.config.d_l1)          # [B*M2, C1, d_l1]
        h1_enc = x_chunks + self.l1_chunk_pos[:, 0, 1 : 1 + c1, :]
        for blk in self.l1_encoder:
            h1_enc, _ = blk(h1_enc, past_kv=None)
        h1_enc_4d = h1_enc.view(bsz, m2, c1, self.config.d_l1)         # [B, M2, C1, d_l1]

        # 2. Orthogonal LinearChunker (L1 -> L2, 4x)
        h2_in = self.l1_to_l2_chunker(h1_enc_4d)                       # [B, M2, d_l2]

        # 3. Orthogonal LinearChunker (L2 -> L3, 4x -> total 16x)
        h2_grouped = h2_in.view(bsz, m3, c2, self.config.d_l2)
        h3_in = self.l2_to_l3_chunker(h2_grouped)                      # [B, M3, d_l3]

        # 4. L3 Deep Reasoning Core + Native Latent Thinking Loop (rate 1/16)
        h3_out, _ = self._run_l3_with_latent_thinking(h3_in, latent_think_steps=latent_think_steps)

        # Shift L3 causal conditioning right by 1 macro-chunk so L2 block `j` only sees L3 `<= j-1`
        l3_meta_all = self.l3_to_l2_converter(h3_out)                  # [B, M3, d_l2]
        bos2 = self.l2_bos_meta.expand(bsz, 1, self.config.d_l2)
        l3_meta_shifted = torch.cat([bos2, l3_meta_all[:, :-1, :]], dim=1)  # [B, M3, d_l2]
        # Broadcast each macro-context to its C2=4 L2 slots
        l3_meta_for_l2 = l3_meta_shifted.unsqueeze(2).expand(bsz, m3, c2, self.config.d_l2).reshape(bsz, m2, self.config.d_l2)

        # 5. L2 Concept & Memory Stream (3:1 Gated DeltaNet + NoPE Global GQA, rate 1/4)
        h2 = h2_in + l3_meta_for_l2
        for blk in self.l2_blocks:
            h2, _ = blk(h2, cache=None, is_causal=True)
        h2_out = self.l2_norm(h2)                                      # [B, M2, d_l2]

        # Native LuePrism SSD Co-Processor outputs (zero extra backbone cost!)
        dsa_probes = self.dsa_probe_head(h2_out).view(
            bsz, m2, self.config.dsa_num_probes, self.config.dsa_probe_dim
        )
        uncertainty_logits = self.uncertainty_head(h2_out)             # [B, M2, 1]

        # 6. Top-Down L2 -> L1 Meta-Context Conditioning (shifted right by 1 chunk!)
        l2_meta_all = self.l2_to_l1_converter(h2_out)                  # [B, M2, d_l1]
        if shuffle_meta and m2 > 1:
            perm = torch.roll(torch.arange(m2, device=ids.device), shifts=max(1, m2 // 2))
            l2_meta_all = l2_meta_all[:, perm, :]

        bos1 = self.l1_bos_meta.expand(bsz, 1, 1, self.config.d_l1)
        l2_meta_shifted = torch.cat([bos1, l2_meta_all[:, :-1, :].unsqueeze(2)], dim=1)  # [B, M2, 1, d_l1]

        # Concatenate [meta_context, token_0, ..., token_{C1-1}] per chunk -> [B*M2, C1+1, d_l1]
        dec_in = torch.cat([l2_meta_shifted, x_emb.view(bsz, m2, c1, self.config.d_l1)], dim=2)
        dec_in = dec_in.view(bsz * m2, c1 + 1, self.config.d_l1) + self.l1_chunk_pos[:, 0, :, :]

        h1_dec = dec_in
        for blk in self.l1_decoder:
            h1_dec, _ = blk(h1_dec, past_kv=None)

        # Slice the C1 token prediction positions (indices 0..C1-1 predict tokens 0..C1-1 causally!)
        # Index 0 (meta_context) predicts token 0; index 1 (token 0) predicts token 1; ...
        pred_hidden = self.l1_final_norm(h1_dec[:, :c1, :]).reshape(bsz, t_pad, self.config.d_l1)
        pred_hidden = pred_hidden[:, :orig_t, :]

        out: Dict[str, torch.Tensor] = {
            "hidden_states": pred_hidden,
            "dsa_probes": dsa_probes,
            "uncertainty_logits": uncertainty_logits,
        }
        if return_aux:
            # Aux reconstruction losses keep L1->L2 and L2->L3 chunkers information-dense
            rec_l1 = self.l2_to_l1_recon(h2_in).view(bsz, m2, c1, self.config.d_l1)
            rec_l2 = self.l3_to_l2_recon(h3_in).view(bsz, m3, c2, self.config.d_l2)
            out["rec_loss_l2"] = F.mse_loss(rec_l1, h1_enc_4d.detach())
            out["rec_loss_l3"] = F.mse_loss(rec_l2, h2_grouped.detach())
            if self.config.enable_parallel_l1:
                q_slots = self.l1_parallel_queries.expand(bsz * m2, -1, -1)
                par_in = torch.cat(
                    [l2_meta_shifted.reshape(bsz * m2, 1, self.config.d_l1), q_slots], dim=1
                ) + self.l1_chunk_pos[:, 0, :, :]
                h1_par = par_in
                for blk in self.l1_decoder:
                    h1_par, _ = blk(h1_par, past_kv=None)
                out["parallel_l1_hidden"] = self.l1_final_norm(h1_par[:, 1:, :]).reshape(
                    bsz, t_pad, self.config.d_l1
                )[:, :orig_t, :]
        return out

    def compute_training_loss(
        self,
        input_ids: torch.Tensor,
        teacher_topk_logits: Optional[torch.Tensor] = None,
        teacher_topk_indices: Optional[torch.Tensor] = None,
        kd_weight: float = 0.5,
        kd_temp: float = 2.0,
        rec_weight: float = 0.2,
        parallel_l1_weight: float = 0.25,
        rho1_keep_ratio: float = 1.0,
        loss_chunk_size: int = 2048,
        latent_think_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """All Tsukiakari speed & stability lessons in one clean loss function:
          - Chunked CE (`loss_chunk_size=2048`) to avoid [B*T, 152K] FP32 OOM
          - Vectorized Top-K Sparse Logit KD (`Qwen3-14B` / `Qwen4` compatible)
          - L2 & L3 Orthogonal Chunk Reconstruction loss (`rec_weight`)
        """
        out = self.forward_hier(input_ids, latent_think_steps=latent_think_steps, return_aux=True)
        # Note: pred_hidden[:, t] predicts input_ids[:, t] (autoregressively conditioned on
        # previous chunks via meta_context and previous tokens in the current chunk!)
        # For standard next-token alignment with teacher logits on positions 1..T-1:
        hidden = out["hidden_states"]  # [B, T, d_l1]
        bsz, seq_len, dim = hidden.shape

        flat_h = hidden.reshape(-1, dim)
        flat_y = input_ids.reshape(-1)

        total_tokens = flat_y.numel()
        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        kd_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)

        has_kd = (teacher_topk_logits is not None) and (teacher_topk_indices is not None) and (kd_weight > 0.0)
        if has_kd:
            flat_t_logits = teacher_topk_logits.reshape(-1, teacher_topk_logits.shape[-1])
            flat_t_idx = teacher_topk_indices.reshape(-1, teacher_topk_indices.shape[-1])

        active_tokens = 0
        for start in range(0, total_tokens, loss_chunk_size):
            end = min(total_tokens, start + loss_chunk_size)
            logits_c = self.lm_head(flat_h[start:end]).float()
            ce_vec = F.cross_entropy(logits_c, flat_y[start:end], reduction="none")

            # RHO-1 Selective Language Modeling (arXiv:2404.07965):
            # Focus gradients ONLY on Top-`rho1_keep_ratio` highest-excess-loss tokens!
            if 0.0 < rho1_keep_ratio < 1.0:
                with torch.no_grad():
                    if has_kd:
                        # Reference teacher NLL on ground-truth token (zero extra forward pass!)
                        t_l = flat_t_logits[start:end].float()
                        t_i = flat_t_idx[start:end]
                        t_logp = F.log_softmax(t_l, dim=-1)
                        hit = (t_i == flat_y[start:end].unsqueeze(-1))
                        # If GT in top-K use exact teacher NLL, else high floor
                        ref_ce = torch.where(
                            hit.any(dim=-1),
                            -(t_logp * hit.float()).sum(dim=-1),
                            torch.full_like(ce_vec, 12.0),
                        )
                        score = ce_vec.detach() - ref_ce
                    else:
                        score = ce_vec.detach()
                    k_keep = max(1, int(math.ceil(ce_vec.numel() * rho1_keep_ratio)))
                    thresh = torch.topk(score, k=k_keep, largest=True).values[-1]
                    tok_mask = (score >= thresh).float()
            else:
                tok_mask = torch.ones_like(ce_vec)

            ce_sum = ce_sum + (ce_vec * tok_mask).sum()
            active_tokens += int(tok_mask.sum().item())

            if has_kd:
                s_sub = torch.gather(logits_c, dim=-1, index=flat_t_idx[start:end]) / kd_temp
                t_sub = flat_t_logits[start:end].float() / kd_temp
                kl_vec = F.kl_div(
                    F.log_softmax(s_sub, dim=-1),
                    F.softmax(t_sub, dim=-1),
                    reduction="none",
                ).sum(dim=-1) * (kd_temp * kd_temp)
                kd_sum = kd_sum + (kl_vec * tok_mask).sum()

        denom = max(1, active_tokens)
        ce_loss = ce_sum / denom
        kd_loss = (kd_sum / denom) if has_kd else torch.zeros((), device=hidden.device)
        rec_loss = 0.5 * (out["rec_loss_l2"] + out["rec_loss_l3"])

        # Seiritsu v2: Jointly train Parallel-4 L1 slot queries so 4-tok simultaneous decode is sharp!
        par_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        if parallel_l1_weight > 0.0 and "parallel_l1_hidden" in out:
            flat_p = out["parallel_l1_hidden"].reshape(-1, dim)
            p_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
            for start in range(0, total_tokens, loss_chunk_size):
                end = min(total_tokens, start + loss_chunk_size)
                p_logits = self.lm_head(flat_p[start:end]).float()
                p_sum = p_sum + F.cross_entropy(p_logits, flat_y[start:end], reduction="sum")
            par_loss = p_sum / max(1, total_tokens)

        total_loss = (
            ce_loss
            + (kd_weight * kd_loss if has_kd else 0.0)
            + rec_weight * rec_loss
            + (parallel_l1_weight * par_loss if parallel_l1_weight > 0.0 else 0.0)
        )
        return {
            "loss": total_loss,
            "ce_loss": ce_loss.detach(),
            "kd_loss": kd_loss.detach(),
            "rec_loss": rec_loss.detach(),
            "par_l1_loss": par_loss.detach(),
            "dsa_probes": out["dsa_probes"].detach(),
            "uncertainty_logits": out["uncertainty_logits"].detach(),
        }

    def compute_codi_latent_loss(
        self,
        question_answer_ids: torch.Tensor,
        full_cot_ids: torch.Tensor,
        answer_len: int,
        latent_think_steps: int = 4,
        align_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """CODI Self-Distillation (EMNLP 2025): Compresses explicit CoT into L3 Latent Loops!

        Teacher path (no_grad, K=1): reads explicit verbose CoT (`full_cot_ids`).
        Student path (grad, K=4): reads ONLY `question + answer` (NO verbose CoT text!)
        and aligns its final `answer_len` hidden representations to the teacher's CoT state!
        """
        with torch.no_grad():
            t_out = self.forward_hier(full_cot_ids, latent_think_steps=1, return_aux=False)
            t_ans_h = t_out["hidden_states"][:, -answer_len:, :].detach()

        s_out = self.forward_hier(
            question_answer_ids, latent_think_steps=latent_think_steps, return_aux=False
        )
        s_ans_h = s_out["hidden_states"][:, -answer_len:, :]
        ans_targets = question_answer_ids[:, -answer_len:]

        # 1. Hidden-state self-distillation alignment (Smooth L1 in FP32)
        align_loss = F.smooth_l1_loss(s_ans_h.float(), t_ans_h.float())
        # 2. Exact answer token Cross-Entropy
        ans_logits = self.lm_head(s_ans_h).float()
        ans_ce = F.cross_entropy(ans_logits.reshape(-1, self.config.vocab_size), ans_targets.reshape(-1))
        total = ans_ce + align_weight * align_loss
        return {
            "loss": total,
            "ans_ce": ans_ce.detach(),
            "align_loss": align_loss.detach(),
        }

    @torch.no_grad()
    def compute_meta_shuffle_delta(self, input_ids: torch.Tensor) -> float:
        """Tsukiakari's gold-standard diagnostic: how much loss increases when L2 meta-context is shuffled."""
        was_training = self.training
        self.eval()
        out_normal = self.forward_hier(input_ids, shuffle_meta=False, return_aux=False)
        out_shuf = self.forward_hier(input_ids, shuffle_meta=True, return_aux=False)
        loss_normal = F.cross_entropy(
            self.lm_head(out_normal["hidden_states"]).float().view(-1, self.config.vocab_size),
            input_ids.view(-1),
        ).item()
        loss_shuf = F.cross_entropy(
            self.lm_head(out_shuf["hidden_states"]).float().view(-1, self.config.vocab_size),
            input_ids.view(-1),
        ).item()
        if was_training:
            self.train()
        return loss_shuf - loss_normal

    @torch.no_grad()
    def generate_recgen(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        latent_think_steps: Optional[int] = None,
        parallel_l1: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """True O(1) L1 + O(1) DeltaNet + 1/16-size NoPE Global KV Recursive Generation!"""
        self.eval()
        t0 = time.perf_counter()
        bsz, prompt_len = prompt_ids.shape
        c1 = self.config.c1_chunk
        c2 = self.config.c2_chunk
        tc = self.config.total_chunk

        # 1. Prefill complete chunks into L2 & L3 caches (O(1) DeltaNet states + tiny NoPE KV)
        n_full_l2 = prompt_len // c1
        n_full_l3 = prompt_len // tc

        l2_caches: List = [None] * len(self.l2_blocks)
        l3_caches: List = [None] * len(self.l3_blocks)

        last_l3_meta = self.l2_bos_meta.expand(bsz, 1, self.config.d_l2)
        last_l2_meta = self.l1_bos_meta.expand(bsz, 1, 1, self.config.d_l1).squeeze(2)  # [B, 1, d_l1]

        l2_buf: List[torch.Tensor] = []  # accumulates up to C2=4 L2 states before firing L3

        if n_full_l2 > 0:
            full_ids = prompt_ids[:, : n_full_l2 * c1]
            x_emb = self.embed_tokens(full_ids).view(bsz * n_full_l2, c1, self.config.d_l1)
            h1_enc = x_emb + self.l1_chunk_pos[:, 0, 1 : 1 + c1, :]
            for blk in self.l1_encoder:
                h1_enc, _ = blk(h1_enc, past_kv=None)
            h2_all = self.l1_to_l2_chunker(h1_enc.view(bsz, n_full_l2, c1, self.config.d_l1))

            # Run L3 on full macro-chunks
            if n_full_l3 > 0:
                h3_in = self.l2_to_l3_chunker(h2_all[:, : n_full_l3 * c2, :].view(bsz, n_full_l3, c2, self.config.d_l2))
                h3_out, l3_caches = self._run_l3_with_latent_thinking(
                    h3_in, latent_think_steps=latent_think_steps, l3_caches=None
                )
                l3_metas = self.l3_to_l2_converter(h3_out)
                last_l3_meta = l3_metas[:, -1:, :]
                bos2 = self.l2_bos_meta.expand(bsz, 1, self.config.d_l2)
                shifted_l3 = torch.cat([bos2, l3_metas[:, :-1, :]], dim=1)
                cond_full = shifted_l3.unsqueeze(2).expand(bsz, n_full_l3, c2, self.config.d_l2).reshape(bsz, n_full_l3 * c2, self.config.d_l2)
                rem_l2 = n_full_l2 - n_full_l3 * c2
                if rem_l2 > 0:
                    cond_rem = last_l3_meta.expand(bsz, rem_l2, self.config.d_l2)
                    l3_cond = torch.cat([cond_full, cond_rem], dim=1)
                    for r in range(rem_l2):
                        l2_buf.append(h2_all[:, n_full_l3 * c2 + r : n_full_l3 * c2 + r + 1, :])
                else:
                    l3_cond = cond_full
            else:
                l3_cond = last_l3_meta.expand(bsz, n_full_l2, self.config.d_l2)
                for r in range(n_full_l2):
                    l2_buf.append(h2_all[:, r : r + 1, :])

            h2 = h2_all + l3_cond
            for i, blk in enumerate(self.l2_blocks):
                h2, l2_caches[i] = blk(h2, cache=None, is_causal=True)
            h2_out = self.l2_norm(h2)
            last_l2_meta = self.l2_to_l1_converter(h2_out[:, -1:, :])

        # Prime active L1 local chunk with any trailing prompt tokens (< C1)
        rem_toks = prompt_ids[:, n_full_l2 * c1 :]
        cur_chunk_toks: List[torch.Tensor] = [rem_toks[:, j : j + 1] for j in range(rem_toks.shape[1])]
        generated: List[torch.Tensor] = []
        l2_steps = 0
        l3_steps = 0

        # 2. Autoregressive RecGen Decode Loop (L1 every tok or Parallel-4, L2 every 4 tok, L3 every 16 tok!)
        while len(generated) < max_new_tokens:
            if parallel_l1 and len(cur_chunk_toks) == 0 and (max_new_tokens - len(generated)) >= c1:
                # Seiritsu v2 Fast Path: 1 single L1 pass + 1 batched lm_head -> C1=4 tokens!
                q_slots = self.l1_parallel_queries.expand(bsz, -1, -1)
                h1 = torch.cat([last_l2_meta, q_slots], dim=1) + self.l1_chunk_pos[:, 0, :, :]
                for blk in self.l1_decoder:
                    h1, _ = blk(h1, past_kv=None)
                logits_4 = self.lm_head(self.l1_final_norm(h1[:, 1:, :]))  # [B, C1, V]
                toks_4 = logits_4.argmax(dim=-1)                           # [B, C1]
                for j in range(c1):
                    tj = toks_4[:, j : j + 1]
                    generated.append(tj)
                    cur_chunk_toks.append(tj)
            else:
                pos_in_chunk = len(cur_chunk_toks)  # 0..C1-1
                if pos_in_chunk == 0:
                    seq_in = last_l2_meta + self.l1_chunk_pos[:, 0, 0:1, :]
                else:
                    tok_cat = torch.cat(cur_chunk_toks, dim=1)
                    tok_emb = self.embed_tokens(tok_cat)
                    seq_in = torch.cat([last_l2_meta, tok_emb], dim=1) + self.l1_chunk_pos[:, 0, : pos_in_chunk + 1, :]

                h1 = seq_in
                for blk in self.l1_decoder:
                    h1, _ = blk(h1, past_kv=None)
                logits = self.lm_head(self.l1_final_norm(h1[:, -1, :]))
                next_tok = logits.argmax(dim=-1, keepdim=True)
                generated.append(next_tok)
                cur_chunk_toks.append(next_tok)

            # Every C1=4 tokens, promote chunk -> L2 (1 step)!
            if len(cur_chunk_toks) == c1:
                c_ids = torch.cat(cur_chunk_toks, dim=1)
                c_emb = self.embed_tokens(c_ids) + self.l1_chunk_pos[:, 0, 1 : 1 + c1, :]
                for blk in self.l1_encoder:
                    c_emb, _ = blk(c_emb, past_kv=None)
                h2_step_in = self.l1_to_l2_chunker(c_emb.unsqueeze(1))  # [B, 1, d_l2]
                l2_buf.append(h2_step_in)

                h2_cur = h2_step_in + last_l3_meta
                for i, blk in enumerate(self.l2_blocks):
                    h2_cur, l2_caches[i] = blk(h2_cur, cache=l2_caches[i], is_causal=False)
                last_l2_meta = self.l2_to_l1_converter(self.l2_norm(h2_cur))
                cur_chunk_toks = []
                l2_steps += 1

                # Every C2=4 L2 steps (=16 tokens), promote -> L3 (1 step with Latent Thinking)!
                if len(l2_buf) == c2:
                    h3_step_in = self.l2_to_l3_chunker(torch.cat(l2_buf, dim=1).unsqueeze(1))
                    h3_out, l3_caches = self._run_l3_with_latent_thinking(
                        h3_step_in, latent_think_steps=latent_think_steps, l3_caches=l3_caches
                    )
                    last_l3_meta = self.l3_to_l2_converter(h3_out)
                    l2_buf = []
                    l3_steps += 1

        elapsed = time.perf_counter() - t0
        gen_ids = torch.cat(generated, dim=1)
        l2_kv_slots = sum(c[0].shape[2] for c in l2_caches if isinstance(c, tuple))
        l3_kv_slots = sum(c[0].shape[2] for c in l3_caches if isinstance(c, tuple))
        stats = {
            "prompt_tokens": prompt_len,
            "generated_tokens": max_new_tokens,
            "l2_steps_executed": l2_steps,
            "l3_steps_executed": l3_steps,
            "l2_global_kv_slots_total": l2_kv_slots,
            "l3_global_kv_slots_total": l3_kv_slots,
            "elapsed_sec": elapsed,
            "tps": max_new_tokens / max(1e-6, elapsed),
        }
        return gen_ids, stats

    def save_pretrained(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "hoshiakari_config.json"), "w", encoding="utf-8") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        if self.config.tie_word_embeddings and "lm_head.weight" in state:
            del state["lm_head.weight"]
        safetensors_save_file(state, os.path.join(out_dir, "model.safetensors"))

    @classmethod
    def from_pretrained(cls, out_dir: str, device: str = "cpu", dtype=torch.bfloat16) -> "HoshiakariNativePHOTON":
        with open(os.path.join(out_dir, "hoshiakari_config.json"), "r", encoding="utf-8") as f:
            cfg = HoshiakariConfig.from_dict(json.load(f))
        model = cls(cfg).to(device=device, dtype=dtype)
        state = safetensors_load_file(os.path.join(out_dir, "model.safetensors"), device=device)
        if cfg.tie_word_embeddings and "lm_head.weight" not in state:
            state["lm_head.weight"] = state["embed_tokens.weight"]
        model.load_state_dict(state, strict=True)
        return model
