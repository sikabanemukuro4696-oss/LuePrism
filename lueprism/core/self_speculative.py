"""Zero-Extra-VRAM Self-Speculative Sparse-KV Decoding (TriForce-inspired for LuePrism).

Instead of loading a separate draft model (0 MB extra VRAM!), uses the *exact same*
`LuePrismNativeHFDecoder` with a tiny ultra-fast Sparse-KV window (Sink + Recent) to draft
`gamma` tokens, then verifies all `gamma + 1` tokens in ONE Batched Split-K Tensor-Core INT4
GEMM pass (`M = gamma + 1`) against the full 6-Tier PHOTON KV cache!

Guarantees 100% lossless bit-for-bit greedy equivalence with full-KV decoding while
multiplying effective tokens per full-KV weight read!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder, _compute_inv_freq, _rope_chunk
from lueprism.kernels.fused_swiglu import fused_swiglu


@dataclass
class SelfSpeculativeStats:
    total_tokens: int
    verify_calls: int
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    elapsed_sec: float

    @property
    def accept_rate(self) -> float:
        return self.accepted_draft_tokens / max(1, self.proposed_draft_tokens)

    @property
    def tokens_per_verify(self) -> float:
        return self.total_tokens / max(1, self.verify_calls)

    @property
    def tps(self) -> float:
        return self.total_tokens / max(1e-6, self.elapsed_sec)


@torch.inference_mode()
def _forward_verify_batch(
    decoder: LuePrismNativeHFDecoder,
    tok_ids: torch.Tensor,          # (1, M)
    k_cache: torch.Tensor,          # (L, 1, H_kv, max_seq, D)
    v_cache: torch.Tensor,          # (L, 1, H_kv, max_seq, D)
    start_pos: int,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Verify M tokens in ONE Batched Tensor-Core INT4 GEMM pass! Returns logits (1, M, V)."""
    m_len = tok_ids.shape[1]
    cos_m, sin_m = _rope_chunk(start_pos, m_len, inv_freq, torch.bfloat16)
    c = cos_m.view(1, 1, m_len, decoder.head_dim)
    s = sin_m.view(1, 1, m_len, decoder.head_dim)

    # Causal mask for M queries attending to [0 .. start_pos + M - 1]
    total_k = start_pos + m_len
    q_pos = torch.arange(start_pos, total_k, device=tok_ids.device).unsqueeze(1)
    k_pos = torch.arange(0, total_k, device=tok_ids.device).unsqueeze(0)
    causal_mask = (k_pos <= q_pos).view(1, 1, m_len, total_k)

    x = decoder.embed(tok_ids)
    for i, layer in enumerate(decoder.layers):
        h = F.rms_norm(x, (x.shape[-1],), layer.in_norm_w, layer.eps)
        qkv = layer.qkv_proj(h)  # Uses Batched Split-K Tensor-Core INT4 GEMM for M=2..16!
        q, k, v = qkv.split([layer.q_dim, layer.kv_dim, layer.kv_dim], dim=-1)
        q = q.view(1, m_len, layer.n_heads, layer.head_dim).transpose(1, 2)
        k = k.view(1, m_len, layer.n_kv_heads, layer.head_dim).transpose(1, 2)
        v = v.view(1, m_len, layer.n_kv_heads, layer.head_dim).transpose(1, 2)

        d2 = layer.head_dim // 2
        q = (q * c) + (torch.cat([-q[..., d2:], q[..., :d2]], dim=-1) * s)
        k = (k * c) + (torch.cat([-k[..., d2:], k[..., :d2]], dim=-1) * s)

        k_cache[i, :, :, start_pos:total_k, :].copy_(k)
        v_cache[i, :, :, start_pos:total_k, :].copy_(v)

        attn_out = F.scaled_dot_product_attention(
            q,
            k_cache[i, :, :, :total_k, :],
            v_cache[i, :, :, :total_k, :],
            attn_mask=causal_mask,
            enable_gqa=(layer.n_heads != layer.n_kv_heads),
        )
        x = x + layer.o_proj(attn_out.transpose(1, 2).contiguous().view(1, m_len, layer.q_dim))
        h2 = F.rms_norm(x, (x.shape[-1],), layer.post_norm_w, layer.eps)
        x = x + layer.down_proj(fused_swiglu(layer.gate_up_proj(h2)))

    h_out = F.rms_norm(x, (x.shape[-1],), decoder.final_norm_w, decoder.eps)
    return decoder.lm_head(h_out)


@torch.inference_mode()
def generate_self_speculative_sparse_kv(
    decoder: LuePrismNativeHFDecoder,
    input_ids: torch.Tensor,         # (1, S)
    max_new_tokens: int = 96,
    gamma: int = 5,                  # draft tokens per verify step
    draft_sink: int = 16,
    draft_recent: int = 64,
    eos_token_id: Optional[int] = None,
) -> Tuple[torch.Tensor, SelfSpeculativeStats]:
    """Lossless Self-Speculative Decoding using Sparse-KV drafting (0 MB extra model VRAM!)."""
    dev = decoder.device_obj
    seq = int(input_ids.shape[1])
    assert seq + max_new_tokens + gamma + 2 <= decoder.max_seq_len

    inv_freq = _compute_inv_freq(
        decoder.head_dim,
        decoder.base_theta,
        dev,
        rope_params=getattr(decoder, "rope_params", None),
    )

    # 1) Full prefill into target static KV cache
    cos_p, sin_p = _rope_chunk(0, seq, inv_freq, torch.bfloat16)
    x = decoder.embed(input_ids)
    for i, layer in enumerate(decoder.layers):
        x = layer.forward_prefill(x, decoder.k_cache[i], decoder.v_cache[i], cos_p, sin_p, start_pos=0)
    h = F.rms_norm(x[:, -1:, :], (x.shape[-1],), decoder.final_norm_w, decoder.eps)
    first_tok = int(decoder.lm_head(h)[0, -1, :].argmax(dim=-1).item())

    out_ids: List[int] = [first_tok]
    cur_pos = seq
    verify_calls = 0
    accepted_total = 0
    proposed_total = 0

    # Reusable tiny draft KV view buffer (only `draft_sink + draft_recent + gamma` slots!)
    draft_cap = draft_sink + draft_recent + gamma + 4
    d_k = torch.zeros((decoder.n_layers, 1, decoder.n_kv_heads, draft_cap, decoder.head_dim), dtype=torch.bfloat16, device=dev)
    d_v = torch.zeros_like(d_k)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    while len(out_ids) < max_new_tokens:
        if eos_token_id is not None and out_ids[-1] == eos_token_id:
            break
        rem = max_new_tokens - len(out_ids)
        k_draft = min(gamma, rem)
        if k_draft <= 0:
            break

        # 2) Build tiny Sparse-KV snapshot (Sink + Recent) from target cache (zero recompute!)
        if cur_pos <= draft_sink + draft_recent:
            d_len = cur_pos
            for i in range(decoder.n_layers):
                d_k[i, :, :, :d_len, :].copy_(decoder.k_cache[i, :, :, :d_len, :])
                d_v[i, :, :, :d_len, :].copy_(decoder.v_cache[i, :, :, :d_len, :])
        else:
            d_len = draft_sink + draft_recent
            rec_s = cur_pos - draft_recent
            for i in range(decoder.n_layers):
                d_k[i, :, :, :draft_sink, :].copy_(decoder.k_cache[i, :, :, :draft_sink, :])
                d_v[i, :, :, :draft_sink, :].copy_(decoder.v_cache[i, :, :, :draft_sink, :])
                d_k[i, :, :, draft_sink:d_len, :].copy_(decoder.k_cache[i, :, :, rec_s:cur_pos, :])
                d_v[i, :, :, draft_sink:d_len, :].copy_(decoder.v_cache[i, :, :, rec_s:cur_pos, :])

        # 3) Fast Sparse-KV Draft Loop (`k_draft` tokens)
        draft_toks: List[int] = []
        d_cur = torch.tensor([[out_ids[-1]]], device=dev, dtype=torch.long)
        for step in range(k_draft):
            rope_p = cur_pos + step
            cos_s, sin_s = _rope_chunk(rope_p, 1, inv_freq, torch.bfloat16)
            c = cos_s.view(1, 1, 1, decoder.head_dim)
            s = sin_s.view(1, 1, 1, decoder.head_dim)
            slot = d_len + step
            xd = decoder.embed(d_cur)
            for i, layer in enumerate(decoder.layers):
                hd = F.rms_norm(xd, (xd.shape[-1],), layer.in_norm_w, layer.eps)
                qkv = layer.qkv_proj(hd)
                q, k, v = qkv.split([layer.q_dim, layer.kv_dim, layer.kv_dim], dim=-1)
                q = q.view(1, 1, layer.n_heads, layer.head_dim).transpose(1, 2)
                k = k.view(1, 1, layer.n_kv_heads, layer.head_dim).transpose(1, 2)
                v = v.view(1, 1, layer.n_kv_heads, layer.head_dim).transpose(1, 2)
                d2 = layer.head_dim // 2
                q = (q * c) + (torch.cat([-q[..., d2:], q[..., :d2]], dim=-1) * s)
                k = (k * c) + (torch.cat([-k[..., d2:], k[..., :d2]], dim=-1) * s)
                d_k[i, :, :, slot : slot + 1, :].copy_(k)
                d_v[i, :, :, slot : slot + 1, :].copy_(v)
                ao = F.scaled_dot_product_attention(
                    q, d_k[i, :, :, : slot + 1, :], d_v[i, :, :, : slot + 1, :],
                    enable_gqa=(layer.n_heads != layer.n_kv_heads),
                )
                xd = xd + layer.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, layer.q_dim))
                hd2 = F.rms_norm(xd, (xd.shape[-1],), layer.post_norm_w, layer.eps)
                xd = xd + layer.down_proj(fused_swiglu(layer.gate_up_proj(hd2)))
            logits_d = decoder.lm_head(F.rms_norm(xd, (xd.shape[-1],), decoder.final_norm_w, decoder.eps))
            nxt_d = int(logits_d[0, -1, :].argmax(dim=-1).item())
            draft_toks.append(nxt_d)
            d_cur.fill_(nxt_d)

        # 4) ONE Batched Target Verify Pass on Full KV (`[last_committed] + draft_toks`)!
        verify_inp = torch.tensor([[out_ids[-1]] + draft_toks], device=dev, dtype=torch.long)
        verify_logits = _forward_verify_batch(decoder, verify_inp, decoder.k_cache, decoder.v_cache, cur_pos, inv_freq)
        verify_calls += 1
        proposed_total += len(draft_toks)

        # Exact lossless greedy acceptance check
        target_preds = verify_logits[0].argmax(dim=-1).tolist()  # length = k_draft + 1
        n_acc = 0
        for j, d_tid in enumerate(draft_toks):
            if target_preds[j] == d_tid:
                n_acc += 1
            else:
                # Commit matched prefix + corrected token at position j
                out_ids.extend(draft_toks[:n_acc])
                out_ids.append(target_preds[j])
                cur_pos += n_acc + 1
                accepted_total += n_acc
                break
        else:
            # All `k_draft` draft tokens matched! Commit all + bonus token!
            out_ids.extend(draft_toks)
            if len(out_ids) < max_new_tokens:
                out_ids.append(target_preds[-1])
                cur_pos += len(draft_toks) + 1
            else:
                cur_pos += len(draft_toks)
            accepted_total += len(draft_toks)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out_ids = out_ids[:max_new_tokens]
    return torch.tensor([out_ids], device=dev, dtype=torch.long), SelfSpeculativeStats(
        total_tokens=len(out_ids),
        verify_calls=verify_calls,
        accepted_draft_tokens=accepted_total,
        proposed_draft_tokens=proposed_total,
        elapsed_sec=dt,
    )
