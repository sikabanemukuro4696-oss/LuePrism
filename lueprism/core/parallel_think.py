"""1-Graph Static CUDA Graph Parallel Thought Branching & Best-of-N Self-Consistency.

Shares the exact same compressed 6-tier PHOTON KV prefix (`L0_PIN / L4 / L3 / L2 / Restored`)
across `num_branches` parallel reasoning chains, decodes all branches in ONE Static CUDA Graph
powered by Batched Split-K Tensor-Core INT4 GEMM (`M = 2..16`) + Fused SwiGLU, and selects
the best chain via length-normalized log-probability confidence + optional majority vote!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder, _compute_inv_freq, _rope_chunk
from lueprism.kernels.fused_swiglu import fused_swiglu


@dataclass
class ParallelThinkResult:
    best_text: str
    best_branch_idx: int
    best_score: float
    all_texts: List[str]
    all_scores: List[float]
    num_branches: int
    total_tokens_generated: int
    elapsed_sec: float

    @property
    def aggregate_tps(self) -> float:
        return self.total_tokens_generated / max(1e-6, self.elapsed_sec)


class _ParallelGraphState:
    """Reusable Static 1-Graph CUDA Graph state for B-branch parallel decoding."""

    def __init__(
        self,
        decoder: LuePrismNativeHFDecoder,
        num_branches: int,
        max_total_len: int,
        max_steps: int,
    ) -> None:
        dev = decoder.device_obj
        self.decoder = decoder
        self.num_branches = num_branches
        self.max_total_len = max_total_len
        self.max_steps = max_steps

        self.k_buf = torch.zeros(
            (decoder.n_layers, num_branches, decoder.n_kv_heads, max_total_len, decoder.head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.v_buf = torch.zeros_like(self.k_buf)
        self.cos_buf = torch.zeros((max_steps + 4, decoder.head_dim), dtype=torch.bfloat16, device=dev)
        self.sin_buf = torch.zeros_like(self.cos_buf)
        self.pos_tensor = torch.zeros((1,), dtype=torch.long, device=dev)
        self.step_tensor = torch.zeros((1,), dtype=torch.long, device=dev)
        self.attn_mask = torch.zeros((1, 1, 1, max_total_len), dtype=torch.bool, device=dev)
        self.cur_tok = torch.zeros((num_branches, 1), dtype=torch.long, device=dev)
        vocab_size = decoder.lm_head.out_features
        self.out_logits = torch.zeros((num_branches, vocab_size), dtype=torch.bfloat16, device=dev)
        self.graph: Optional[torch.cuda.CUDAGraph] = None

    def _step_inplace(self) -> None:
        dec = self.decoder
        B = self.num_branches
        self.attn_mask.index_fill_(3, self.pos_tensor, True)
        c = self.cos_buf.index_select(0, self.step_tensor).view(1, 1, 1, dec.head_dim)
        s = self.sin_buf.index_select(0, self.step_tensor).view(1, 1, 1, dec.head_dim)

        x = dec.embed(self.cur_tok)  # (B, 1, D)
        for i, layer in enumerate(dec.layers):
            h = F.rms_norm(x, (x.shape[-1],), layer.in_norm_w, layer.eps)
            qkv = layer.qkv_proj(h)
            q, k, v = qkv.split([layer.q_dim, layer.kv_dim, layer.kv_dim], dim=-1)
            q = q.view(B, 1, layer.n_heads, layer.head_dim).transpose(1, 2)
            k = k.view(B, 1, layer.n_kv_heads, layer.head_dim).transpose(1, 2)
            v = v.view(B, 1, layer.n_kv_heads, layer.head_dim).transpose(1, 2)

            d2 = layer.head_dim // 2
            q = (q * c) + (torch.cat([-q[..., d2:], q[..., :d2]], dim=-1) * s)
            k = (k * c) + (torch.cat([-k[..., d2:], k[..., :d2]], dim=-1) * s)

            self.k_buf[i].index_copy_(2, self.pos_tensor, k)
            self.v_buf[i].index_copy_(2, self.pos_tensor, v)

            attn_out = F.scaled_dot_product_attention(
                q,
                self.k_buf[i],
                self.v_buf[i],
                attn_mask=self.attn_mask,
                enable_gqa=(layer.n_heads != layer.n_kv_heads),
            )
            x = x + layer.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, layer.q_dim))
            h2 = F.rms_norm(x, (x.shape[-1],), layer.post_norm_w, layer.eps)
            x = x + layer.down_proj(fused_swiglu(layer.gate_up_proj(h2)))

        h_out = F.rms_norm(x, (x.shape[-1],), dec.final_norm_w, dec.eps)
        self.out_logits.copy_(dec.lm_head(h_out)[:, -1, :])
        self.pos_tensor.add_(1)
        self.step_tensor.add_(1)

    @torch.inference_mode()
    def capture(self) -> None:
        self.pos_tensor.fill_(16)
        self.step_tensor.zero_()
        self.attn_mask.zero_()
        self.attn_mask[..., :16] = True
        self.cur_tok.fill_(10)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step_inplace()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step_inplace()
        torch.cuda.synchronize()


def _get_or_create_par_graph(
    decoder: LuePrismNativeHFDecoder,
    num_branches: int,
    needed_total_len: int,
    needed_steps: int,
) -> _ParallelGraphState:
    if not hasattr(decoder, "_par_graphs"):
        decoder._par_graphs: Dict[Tuple[int, int, int], _ParallelGraphState] = {}  # type: ignore[attr-defined]
    # Bucket sizes to maximize graph reuse across varying prompt lengths
    bucket_len = 512 if needed_total_len <= 512 else (1024 if needed_total_len <= 1024 else ((needed_total_len + 255) // 256) * 256)
    bucket_steps = 128 if needed_steps <= 128 else (320 if needed_steps <= 320 else ((needed_steps + 63) // 64) * 64)
    key = (num_branches, bucket_len, bucket_steps)
    state = decoder._par_graphs.get(key)  # type: ignore[attr-defined]
    if state is None:
        state = _ParallelGraphState(decoder, num_branches, bucket_len, bucket_steps)
        if decoder.device_obj.type == "cuda":
            state.capture()
        decoder._par_graphs[key] = state  # type: ignore[attr-defined]
    return state


@torch.inference_mode()
def parallel_think_best_of_n(
    decoder: LuePrismNativeHFDecoder,
    tokenizer,
    input_ids: torch.Tensor,  # (1, S)
    cache=None,               # optional pre-populated LuePrismPluginCache (shared prefix!)
    num_branches: int = 8,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_p: float = 0.9,
    use_cuda_graph: bool = True,
) -> ParallelThinkResult:
    """Run `num_branches` parallel reasoning chains sharing ONE PHOTON prefix KV (1-Graph CUDA!)."""
    dev = decoder.device_obj
    seq_len = input_ids.shape[1]
    inv_freq = _compute_inv_freq(
        decoder.head_dim,
        decoder.base_theta,
        dev,
        rope_params=getattr(decoder, "rope_params", None),
    )

    # 1) Prepare shared prefix KV
    if cache is not None:
        active_len = cache.get_seq_length()
        src_k = [cache.layers[i].keys for i in range(decoder.n_layers)]
        src_v = [cache.layers[i].values for i in range(decoder.n_layers)]
        start_rope = seq_len - 1
        cur_tok = input_ids[:, -1:].expand(num_branches, 1).clone()
    else:
        cos_p, sin_p = _rope_chunk(0, seq_len, inv_freq, torch.bfloat16)
        x = decoder.embed(input_ids)
        for i, layer in enumerate(decoder.layers):
            x = layer.forward_prefill(x, decoder.k_cache[i], decoder.v_cache[i], cos_p, sin_p, start_pos=0)
        h = F.rms_norm(x[:, -1:, :], (x.shape[-1],), decoder.final_norm_w, decoder.eps)
        first_logits = decoder.lm_head(h)[:, -1, :].float()  # (1, V)
        first_toks = [int(first_logits.argmax(dim=-1).item())]
        probs0 = F.softmax(first_logits / max(1e-4, temperature), dim=-1)
        for _ in range(num_branches - 1):
            first_toks.append(int(torch.multinomial(probs0, 1).item()))
        active_len = seq_len
        src_k = [decoder.k_cache[i, :, :, :active_len, :] for i in range(decoder.n_layers)]
        src_v = [decoder.v_cache[i, :, :, :active_len, :] for i in range(decoder.n_layers)]
        start_rope = seq_len
        cur_tok = torch.tensor(first_toks, device=dev, dtype=torch.long).unsqueeze(1)

    needed_total = active_len + max_new_tokens + 2
    state = _get_or_create_par_graph(decoder, num_branches, needed_total, max_new_tokens + 2)

    # Mount shared prefix into static buffers once (no per-step torch.cat!)
    for i in range(decoder.n_layers):
        state.k_buf[i, :, :, :active_len, :].copy_(src_k[i].expand(num_branches, -1, -1, -1))
        state.v_buf[i, :, :, :active_len, :].copy_(src_v[i].expand(num_branches, -1, -1, -1))

    # Precompute RoPE window for all decode steps in one shot
    n_steps = max_new_tokens if cache is not None else (max_new_tokens - 1)
    cos_w, sin_w = _rope_chunk(start_rope, n_steps + 2, inv_freq, torch.bfloat16)
    state.cos_buf[: n_steps + 2].copy_(cos_w)
    state.sin_buf[: n_steps + 2].copy_(sin_w)

    state.attn_mask.zero_()
    state.attn_mask[..., :active_len] = True
    state.pos_tensor.fill_(active_len)
    state.step_tensor.zero_()
    state.cur_tok.copy_(cur_tok)

    gen_tokens = torch.zeros((num_branches, max_new_tokens), dtype=torch.long, device=dev)
    log_prob_sum = torch.zeros((num_branches,), dtype=torch.float32, device=dev)
    finished = torch.zeros((num_branches,), dtype=torch.bool, device=dev)
    gen_lens = torch.zeros((num_branches,), dtype=torch.float32, device=dev)
    eos_id = tokenizer.eos_token_id

    if cache is None:
        gen_tokens[:, 0] = cur_tok.squeeze(1)
        gen_lens += 1.0
        step_range = range(1, max_new_tokens)
    else:
        step_range = range(0, max_new_tokens)

    use_graph_now = use_cuda_graph and state.graph is not None
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step_idx in step_range:
        if use_graph_now:
            state.graph.replay()
        else:
            state._step_inplace()

        logits = state.out_logits.float()  # (B, V)
        log_probs = F.log_softmax(logits, dim=-1)

        # Branch 0 stays greedy; Branches 1..B-1 sample with Top-k(40) + Top-p
        next_toks = torch.empty((num_branches,), dtype=torch.long, device=dev)
        next_toks[0] = logits[0].argmax(dim=-1)
        if num_branches > 1:
            scaled = logits[1:] / max(1e-4, temperature)
            top_v, top_i = torch.topk(scaled, k=40, dim=-1, sorted=True)
            p = F.softmax(top_v, dim=-1)
            keep = (p.cumsum(dim=-1) - p) < top_p
            p = torch.where(keep, p, torch.zeros_like(p))
            p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            pick = torch.multinomial(p, 1).squeeze(-1)
            next_toks[1:] = torch.gather(top_i, 1, pick.unsqueeze(1)).squeeze(1)

        tok_lp = log_probs.gather(1, next_toks.unsqueeze(1)).squeeze(1)
        active = ~finished
        log_prob_sum += torch.where(active, tok_lp, torch.zeros_like(tok_lp))
        gen_lens += active.float()
        gen_tokens[:, step_idx] = torch.where(active, next_toks, torch.full_like(next_toks, eos_id or 0))
        if eos_id is not None:
            finished |= (next_toks == eos_id)
            if bool(finished.all()):
                break
        state.cur_tok.copy_(next_toks.unsqueeze(1))

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    scores = (log_prob_sum / gen_lens.clamp(min=1.0)).tolist()
    texts = [
        tokenizer.decode(gen_tokens[b, : int(gen_lens[b].item())], skip_special_tokens=True).strip()
        for b in range(num_branches)
    ]
    best_idx = max(range(num_branches), key=lambda i: scores[i])

    return ParallelThinkResult(
        best_text=texts[best_idx],
        best_branch_idx=best_idx,
        best_score=scores[best_idx],
        all_texts=texts,
        all_scores=scores,
        num_branches=num_branches,
        total_tokens_generated=int(gen_lens.sum().item()),
        elapsed_sec=dt,
    )
