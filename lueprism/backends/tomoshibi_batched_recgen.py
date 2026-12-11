"""High-Throughput Batched RecGen Engine for `Tomoshibi3LevelPHOTON` (`B = 1..32`).

Designed for both single-user low-latency generation and parallel RLVR (GRPO) / Best-of-N
rollouts on 8GB+ GPUs:
  - Supports arbitrary batch size `B` (both shared-prompt fan-out for GRPO rollouts and
    independent batched prompts).
  - Strictly O(1) bounded local L1 (`R2 + C2 - 1 = 7` slots) & L0 (`R1 + C1 - 1 = 7` slots)
    caches, with L2 advancing ONCE per `C1 * C2 = 16` generated tokens across the whole batch!
  - Precomputed causal masks & RoPE tables for fixed local positions `0..6` (zero per-step
    mask allocation overhead).
  - Supports greedy decoding (exact parity with `generate_recgen_3level`) AND temperature /
    top-p stochastic sampling for RLVR rollouts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from lueprism.kernels.triton_int4_gemv import triton_int4_gemv
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


class TritonINT4Linear(nn.Module):
    """Drop-in asymmetric group-64 INT4 Linear backed by LuePrism's Split-K Triton kernel."""

    def __init__(self, linear: nn.Linear, group_size: int = 64) -> None:
        super().__init__()
        w = linear.weight.detach()
        out_f, in_f = w.shape
        assert in_f % group_size == 0, f"in_features={in_f} not divisible by group_size={group_size}"
        self.out_features = out_f
        self.in_features = in_f
        self.group_size = group_size

        w_g = w.float().view(out_f, in_f // group_size, group_size)
        w_min = w_g.amin(dim=-1)
        w_max = w_g.amax(dim=-1)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
        q = torch.clamp(torch.round((w_g - w_min.unsqueeze(-1)) / scale.unsqueeze(-1)), 0, 15).to(torch.uint8)
        q_flat = q.view(out_f, in_f)
        packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).contiguous()

        self.register_buffer("weight_packed", packed)
        self.register_buffer("scale", scale.to(w.dtype).contiguous())
        self.register_buffer("zero", w_min.to(w.dtype).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_int4_gemv(
            x,
            self.weight_packed,
            self.scale,
            self.zero,
            bias=self.bias,
            group_size=self.group_size,
        )


def quantize_tomoshibi_int4(
    model: Tomoshibi3LevelPHOTON,
    group_size: int = 64,
    quantize_lm_head: bool = False,
) -> int:
    """In-place convert all eligible Linear layers in L2/L1/L0 & Bridges to Triton INT4."""
    converted = 0

    def _replace_in(module: nn.Module) -> None:
        nonlocal converted
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and (child.in_features % group_size == 0):
                setattr(module, name, TritonINT4Linear(child, group_size=group_size))
                converted += 1
            else:
                _replace_in(child)

    for sub in (
        model.l2_layers,
        model.l1_layers,
        model.l0_layers,
        model.chunker_1,
        model.chunker_2,
        model.conv_2to1,
        model.conv_1to0,
        model.l1_lat_proj,
        model.l0_tok_proj,
    ):
        _replace_in(sub)

    if quantize_lm_head and isinstance(model.lm_head, nn.Linear) and (model.lm_head.in_features % group_size == 0):
        model.lm_head = TritonINT4Linear(model.lm_head, group_size=group_size)
        converted += 1

    torch.cuda.empty_cache()
    return converted


@dataclass
class BatchedRecGenStats:
    batch_size: int
    prompt_tokens: int
    generated_tokens_per_seq: int
    total_generated_tokens: int
    elapsed_sec: float
    agg_tps: float
    per_seq_tps: float
    l2_steps_executed: int
    kv_reduction_pct: float


def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.95) -> torch.Tensor:
    """Fast batched greedy (`temperature <= 0`) or top-p nucleus sampling (`[B, V] -> [B]`)."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        mask = (cum - sorted_probs) > top_p
        sorted_probs.masked_fill_(mask, 0.0)
        sorted_probs.div_(sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8))
        sampled = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class TomoshibiBatchedRecGenEngine:
    """Batched 3-Level 4x4=16 RecGen Engine with precomputed local masks/RoPE & shared-prompt fan-out."""

    def __init__(self, model: Tomoshibi3LevelPHOTON) -> None:
        assert model.p0 == 0 and model.p1 == 0, "BatchedRecGenEngine requires strict R+C (p0=0, p1=0)"
        self.model = model.eval()
        self.dev = next(model.parameters()).device
        self.dt = next(model.parameters()).dtype
        self.c1 = model.c1
        self.c2 = model.c2
        self.c16 = model.total_chunk
        self.r1 = model.r1
        self.r2 = model.r2
        self.dim = model.hidden_dim

        # Precompute fixed local causal masks & position IDs for L1 prefix (r2) and L0 prefix (r1)
        self._l1_pre_pos = torch.arange(self.r2, device=self.dev, dtype=torch.long).unsqueeze(0)
        self._l0_pre_pos = torch.arange(self.r1, device=self.dev, dtype=torch.long).unsqueeze(0)
        self._l1_pre_mask = self._build_causal_mask(self.r2)
        self._l0_pre_mask = self._build_causal_mask(self.r1)
        self._step_pos = {p: torch.tensor([[p]], device=self.dev, dtype=torch.long) for p in range(self.r1 + self.c1 + 4)}

    def _build_causal_mask(self, seq_len: int) -> torch.Tensor:
        q = torch.arange(seq_len, device=self.dev).unsqueeze(1)
        k = torch.arange(seq_len, device=self.dev).unsqueeze(0)
        return torch.where(k <= q, 0.0, float("-inf")).to(self.dt).view(1, 1, seq_len, seq_len)

    def _run_stack_fast(
        self,
        layers,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        mask: Optional[torch.Tensor],
        cache: DynamicCache,
    ) -> torch.Tensor:
        pos_emb = self.model.rotary_emb(x, pos_ids)
        h = x
        for lyr in layers:
            out = lyr(
                h,
                attention_mask=mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=pos_emb,
            )
            h = out[0] if isinstance(out, tuple) else out
        return h

    @staticmethod
    def _expand_l2_cache(src_cache: DynamicCache, batch_size: int, n_layers: int) -> DynamicCache:
        """Broadcast a B=1 prefilled L2 cache to `[B, H_kv, M2, head_dim]` for shared-prompt RLVR rollouts."""
        if batch_size == 1:
            return src_cache
        dst = DynamicCache()
        if hasattr(src_cache, "layers") and len(src_cache.layers) >= n_layers:
            for i in range(n_layers):
                k = src_cache.layers[i].keys.expand(batch_size, -1, -1, -1).contiguous()
                v = src_cache.layers[i].values.expand(batch_size, -1, -1, -1).contiguous()
                dst.update(k, v, layer_idx=i)
        else:
            for i in range(n_layers):
                k = src_cache.key_cache[i].expand(batch_size, -1, -1, -1).contiguous()
                v = src_cache.value_cache[i].expand(batch_size, -1, -1, -1).contiguous()
                dst.update(k, v, layer_idx=i)
        return dst

    @torch.inference_mode()
    def generate_batched(
        self,
        input_ids: torch.Tensor,  # [1, T] (shared prompt) OR [B, T] (independent prompts)
        batch_size: Optional[int] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, BatchedRecGenStats]:
        """Run batched 3-Level 4x4=16 RecGen for `B` sequences simultaneously."""
        m = self.model
        in_bsz, seq_len = input_ids.shape
        bsz = batch_size if batch_size is not None else in_bsz
        assert in_bsz == 1 or in_bsz == bsz, f"input_ids batch {in_bsz} incompatible with batch_size={bsz}"

        rem = seq_len % self.c16
        if rem != 0:
            pad_id = eos_token_id if eos_token_id is not None else 0
            ids_aligned = torch.cat(
                [torch.full((in_bsz, self.c16 - rem), pad_id, device=self.dev, dtype=input_ids.dtype), input_ids],
                dim=1,
            )
        else:
            ids_aligned = input_ids
        m2_pre = ids_aligned.shape[1] // self.c16

        # 1) Bottom-Up 4x4=16 Prefill (runs at B=1 when shared prompt, then broadcasts L2 cache to B!)
        emb_p = m.embed_tokens(ids_aligned)
        z1_p = m.chunker_1(emb_p.view(in_bsz, m2_pre * self.c2, self.c1, self.dim))
        z2_p = m.chunker_2(z1_p.view(in_bsz, m2_pre, self.c2, self.dim))
        l2_cache_src = DynamicCache()
        pos_l2_pre = torch.arange(m2_pre, device=self.dev).unsqueeze(0).expand(in_bsz, -1)
        h_l2_p = m._run_stack(m.l2_layers, z2_p, pos_l2_pre, past_key_values=l2_cache_src)
        cur_meta_l2 = m.conv_2to1(h_l2_p[:, -1:, :]).view(in_bsz, self.r2, self.dim)

        if in_bsz == 1 and bsz > 1:
            l2_cache = self._expand_l2_cache(l2_cache_src, bsz, len(m.l2_layers))
            cur_meta_l2 = cur_meta_l2.expand(bsz, -1, -1).contiguous()
        else:
            l2_cache = l2_cache_src

        # Pre-expand fixed local position tensors to `[B, ...]`
        l1_pre_pos = self._l1_pre_pos.expand(bsz, -1)
        l0_pre_pos = self._l0_pre_pos.expand(bsz, -1)
        step_pos = {p: t.expand(bsz, -1) for p, t in self._step_pos.items()}

        out_toks = torch.empty((bsz, max_new_tokens), device=self.dev, dtype=torch.long)
        finished = torch.zeros(bsz, device=self.dev, dtype=torch.bool)
        generated = 0
        l2_steps = 0
        l2_pos = m2_pre

        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        while generated < max_new_tokens:
            l1_cache = DynamicCache()
            l1_embs: List[torch.Tensor] = []
            h_1 = self._run_stack_fast(m.l1_layers, cur_meta_l2, l1_pre_pos, self._l1_pre_mask, l1_cache)[:, -1:, :]
            l1_pos_idx = self.r2
            stop_all = False

            for i1 in range(self.c2):
                cur_meta_l1 = m.conv_1to0(h_1).view(bsz, self.r1, self.dim)
                l0_cache = DynamicCache()
                l0_embs: List[torch.Tensor] = []
                h_0 = self._run_stack_fast(m.l0_layers, cur_meta_l1, l0_pre_pos, self._l0_pre_mask, l0_cache)[:, -1:, :]
                l0_pos_idx = self.r1

                for i0 in range(self.c1):
                    logits_step = m.lm_head(m.final_norm(h_0))[:, -1, :]
                    tids = _sample_next_token(logits_step, temperature=temperature, top_p=top_p)
                    if eos_token_id is not None:
                        tids = torch.where(finished, torch.full_like(tids, eos_token_id), tids)
                        finished |= tids == eos_token_id
                    out_toks[:, generated] = tids
                    generated += 1

                    tok_e = m.embed_tokens(tids.unsqueeze(1))  # [B, 1, D]
                    l0_embs.append(tok_e)

                    if generated >= max_new_tokens or (eos_token_id is not None and bool(finished.all().item())):
                        stop_all = True
                        break
                    if i0 < self.c1 - 1:
                        h_0 = self._run_stack_fast(
                            m.l0_layers, m.l0_tok_proj(tok_e), step_pos[l0_pos_idx], None, l0_cache
                        )
                        l0_pos_idx += 1

                if stop_all:
                    break

                # Compress C1=4 tokens -> 1 L1 latent across all B sequences in parallel!
                chunk_l0 = torch.cat(l0_embs, dim=1)  # [B, C1, D]
                z1_new = m.chunker_1(chunk_l0.unsqueeze(1))  # [B, 1, D]
                l1_embs.append(z1_new)

                if i1 < self.c2 - 1:
                    h_1 = self._run_stack_fast(
                        m.l1_layers, m.l1_lat_proj(z1_new), step_pos[l1_pos_idx], None, l1_cache
                    )
                    l1_pos_idx += 1

            if stop_all:
                break

            # Compress C2=4 L1 latents (16 tokens!) -> advance L2 by 1 step across all B sequences!
            chunk_l1 = torch.cat(l1_embs, dim=1)  # [B, C2, D]
            z2_new = m.chunker_2(chunk_l1.unsqueeze(1))  # [B, 1, D]
            pos_2 = torch.full((bsz, 1), l2_pos, device=self.dev, dtype=torch.long)
            h_2 = self._run_stack_fast(m.l2_layers, z2_new, pos_2, None, l2_cache)
            cur_meta_l2 = m.conv_2to1(h_2).view(bsz, self.r2, self.dim)
            l2_pos += 1
            l2_steps += 1

        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        out_toks = out_toks[:, :generated]
        total_gen = bsz * generated
        total_toks = seq_len + generated
        l1_win = self.r2 + self.c2 - 1
        l0_win = self.r1 + self.c1 - 1
        flat_units = (len(m.l2_layers) + len(m.l1_layers) + len(m.l0_layers)) * total_toks
        photon_units = len(m.l2_layers) * l2_pos + len(m.l1_layers) * l1_win + len(m.l0_layers) * l0_win
        kv_red = (1.0 - photon_units / max(1, flat_units)) * 100.0

        return out_toks, BatchedRecGenStats(
            batch_size=bsz,
            prompt_tokens=seq_len,
            generated_tokens_per_seq=generated,
            total_generated_tokens=total_gen,
            elapsed_sec=dt,
            agg_tps=total_gen / max(1e-6, dt),
            per_seq_tps=generated / max(1e-6, dt),
            l2_steps_executed=l2_steps,
            kv_reduction_pct=kv_red,
        )

    def capture_l0_4tok_cuda_graph(self, batch_size: int = 1) -> None:
        """Capture the entire fixed-shape 4-token L0 cycle (`h_1 -> 4 greedy tokens + z1_new`) as ONE CUDA Graph!

        Eliminates all Python/PyTorch dispatch overhead across L0's 6 layers x 4 steps + `conv_1to0` + `chunker_1`.
        Works identically for both BF16 and Triton Split-K INT4 models!
        """
        assert self.dev.type == "cuda", "CUDA Graph capture requires CUDA"
        m = self.model
        bsz = batch_size
        l0_pre_pos = self._l0_pre_pos.expand(bsz, -1)
        step_pos = {p: t.expand(bsz, -1) for p, t in self._step_pos.items()}

        # Static graph I/O buffers
        g_in_h1 = torch.zeros((bsz, 1, self.dim), device=self.dev, dtype=self.dt)
        g_out_toks = torch.zeros((bsz, self.c1), device=self.dev, dtype=torch.long)
        g_out_z1 = torch.zeros((bsz, 1, self.dim), device=self.dev, dtype=self.dt)

        def _run_4tok_cycle() -> None:
            cur_meta_l1 = m.conv_1to0(g_in_h1).view(bsz, self.r1, self.dim)
            l0_cache = DynamicCache()
            h_0 = self._run_stack_fast(m.l0_layers, cur_meta_l1, l0_pre_pos, self._l0_pre_mask, l0_cache)[:, -1:, :]
            l0_embs: List[torch.Tensor] = []
            for i0 in range(self.c1):
                logits_step = m.lm_head(m.final_norm(h_0))[:, -1, :]
                tids = logits_step.argmax(dim=-1)
                g_out_toks[:, i0].copy_(tids)
                tok_e = m.embed_tokens(tids.unsqueeze(1))
                l0_embs.append(tok_e)
                if i0 < self.c1 - 1:
                    h_0 = self._run_stack_fast(
                        m.l0_layers, m.l0_tok_proj(tok_e), step_pos[self.r1 + i0], None, l0_cache
                    )
            chunk_l0 = torch.cat(l0_embs, dim=1)
            g_out_z1.copy_(m.chunker_1(chunk_l0.unsqueeze(1)))

        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                _run_4tok_cycle()
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            _run_4tok_cycle()

        if not hasattr(self, "_l0_graphs"):
            self._l0_graphs = {}
        self._l0_graphs[bsz] = (graph, g_in_h1, g_out_toks, g_out_z1)

    @torch.inference_mode()
    def generate_batched_cudagraph(
        self,
        input_ids: torch.Tensor,
        batch_size: Optional[int] = None,
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, BatchedRecGenStats]:
        """Greedy Batched RecGen accelerated by the captured 1-Graph L0 4-token CUDA Graph!"""
        m = self.model
        in_bsz, seq_len = input_ids.shape
        bsz = batch_size if batch_size is not None else in_bsz
        assert max_new_tokens % self.c1 == 0, "max_new_tokens must be divisible by c1=4 for 4-tok CUDA Graph"
        if not hasattr(self, "_l0_graphs") or bsz not in self._l0_graphs:
            self.capture_l0_4tok_cuda_graph(bsz)
        graph, g_in_h1, g_out_toks, g_out_z1 = self._l0_graphs[bsz]

        rem = seq_len % self.c16
        if rem != 0:
            pad_id = eos_token_id if eos_token_id is not None else 0
            ids_aligned = torch.cat(
                [torch.full((in_bsz, self.c16 - rem), pad_id, device=self.dev, dtype=input_ids.dtype), input_ids],
                dim=1,
            )
        else:
            ids_aligned = input_ids
        m2_pre = ids_aligned.shape[1] // self.c16

        emb_p = m.embed_tokens(ids_aligned)
        z1_p = m.chunker_1(emb_p.view(in_bsz, m2_pre * self.c2, self.c1, self.dim))
        z2_p = m.chunker_2(z1_p.view(in_bsz, m2_pre, self.c2, self.dim))
        l2_cache_src = DynamicCache()
        pos_l2_pre = torch.arange(m2_pre, device=self.dev).unsqueeze(0).expand(in_bsz, -1)
        h_l2_p = m._run_stack(m.l2_layers, z2_p, pos_l2_pre, past_key_values=l2_cache_src)
        cur_meta_l2 = m.conv_2to1(h_l2_p[:, -1:, :]).view(in_bsz, self.r2, self.dim)
        if in_bsz == 1 and bsz > 1:
            l2_cache = self._expand_l2_cache(l2_cache_src, bsz, len(m.l2_layers))
            cur_meta_l2 = cur_meta_l2.expand(bsz, -1, -1).contiguous()
        else:
            l2_cache = l2_cache_src

        l1_pre_pos = self._l1_pre_pos.expand(bsz, -1)
        step_pos = {p: t.expand(bsz, -1) for p, t in self._step_pos.items()}
        out_toks = torch.empty((bsz, max_new_tokens), device=self.dev, dtype=torch.long)
        generated = 0
        l2_steps = 0
        l2_pos = m2_pre

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        while generated < max_new_tokens:
            l1_cache = DynamicCache()
            l1_embs: List[torch.Tensor] = []
            h_1 = self._run_stack_fast(m.l1_layers, cur_meta_l2, l1_pre_pos, self._l1_pre_mask, l1_cache)[:, -1:, :]
            l1_pos_idx = self.r2

            for i1 in range(self.c2):
                g_in_h1.copy_(h_1)
                graph.replay()  # 1 single CUDA Graph replay generates 4 tokens + z1_new across all B!
                out_toks[:, generated : generated + self.c1].copy_(g_out_toks)
                generated += self.c1
                z1_new = g_out_z1.clone()
                l1_embs.append(z1_new)
                if generated >= max_new_tokens:
                    break
                if i1 < self.c2 - 1:
                    h_1 = self._run_stack_fast(
                        m.l1_layers, m.l1_lat_proj(z1_new), step_pos[l1_pos_idx], None, l1_cache
                    )
                    l1_pos_idx += 1

            if generated >= max_new_tokens:
                break

            z2_new = m.chunker_2(torch.cat(l1_embs, dim=1).unsqueeze(1))
            pos_2 = torch.full((bsz, 1), l2_pos, device=self.dev, dtype=torch.long)
            h_2 = self._run_stack_fast(m.l2_layers, z2_new, pos_2, None, l2_cache)
            cur_meta_l2 = m.conv_2to1(h_2).view(bsz, self.r2, self.dim)
            l2_pos += 1
            l2_steps += 1

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total_gen = bsz * generated
        total_toks = seq_len + generated
        l1_win, l0_win = self.r2 + self.c2 - 1, self.r1 + self.c1 - 1
        flat_units = (len(m.l2_layers) + len(m.l1_layers) + len(m.l0_layers)) * total_toks
        photon_units = len(m.l2_layers) * l2_pos + len(m.l1_layers) * l1_win + len(m.l0_layers) * l0_win
        kv_red = (1.0 - photon_units / max(1, flat_units)) * 100.0
        return out_toks, BatchedRecGenStats(
            batch_size=bsz,
            prompt_tokens=seq_len,
            generated_tokens_per_seq=generated,
            total_generated_tokens=total_gen,
            elapsed_sec=dt,
            agg_tps=total_gen / max(1e-6, dt),
            per_seq_tps=generated / max(1e-6, dt),
            l2_steps_executed=l2_steps,
            kv_reduction_pct=kv_red,
        )
