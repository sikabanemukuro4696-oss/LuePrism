"""Static CUDA Graph & 16-Token Full Super-Graph RecGen Engine for Seiritsu (星律) v2.

Eliminates 100% of Python/CPU kernel-launch overhead on consumer GPUs (RTX 5060 Ti 8GB) by
capturing an ENTIRE 16-token macro-cycle:
  `4 x (Parallel-4 L1 Decode + L1 Re-Encode + L2 Hybrid Update) + 1 x L3 Hybrid Macro-Step`
into ONE SINGLE Static CUDA Graph (`_super_graph`)!

Result: **1 single CPU replay call = 16 generated tokens** (with 0 dynamic allocations
and 0 Eager Python dispatches across L1, L2, and L3!).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.models.hoshiakari_native_photon import (
    GatedDeltaNetLayer,
    HoshiakariNativePHOTON,
    NoPEGlobalGQAAttention,
)


class SeiritsuCUDAGraphEngine:
    """Zero-overhead Static CUDA Graph Engine (4-tok Graph or 16-tok Full Super-Graph)."""

    def __init__(
        self,
        model: HoshiakariNativePHOTON,
        max_l2_len: int = 1024,
        latent_think_steps: int = 1,
        use_super_graph_16: bool = True,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        # Preserve FP8/INT4 quantized buffers if model is already quantized; move device safely
        if any(b.dtype == torch.float8_e4m3fn for b in model.buffers()):
            self.model = model.to(device=device).eval()
        else:
            self.model = model.to(device=device, dtype=dtype).eval()
        self.cfg = model.config
        self.max_l2_len = max_l2_len
        self.max_l3_len = max(16, max_l2_len // self.cfg.c2_chunk)
        self.latent_think_steps = max(1, min(latent_think_steps, self.cfg.max_latent_think_steps))
        self.use_super_graph_16 = use_super_graph_16
        self.device = torch.device(device)
        self.dtype = dtype

        c = self.cfg
        # Static I/O buffers
        self.buf_l2_meta = torch.zeros(1, 1, c.d_l1, device=self.device, dtype=dtype)
        self.buf_l3_meta = torch.zeros(1, 1, c.d_l2, device=self.device, dtype=dtype)
        self.buf_toks_4 = torch.zeros(1, c.c1_chunk, device=self.device, dtype=torch.long)
        self.buf_toks_16 = torch.zeros(1, c.total_chunk, device=self.device, dtype=torch.long)
        self.buf_h2_in = torch.zeros(1, 1, c.d_l2, device=self.device, dtype=dtype)
        self.buf_l2_ring = torch.zeros(1, c.c2_chunk, c.d_l2, device=self.device, dtype=dtype)

        self.buf_l2_pos = torch.zeros(1, device=self.device, dtype=torch.long)
        self.buf_l3_pos = torch.zeros(1, device=self.device, dtype=torch.long)
        self.arange_l2 = torch.arange(max_l2_len, device=self.device, dtype=torch.long)
        self.arange_l3 = torch.arange(self.max_l3_len, device=self.device, dtype=torch.long)
        self.zero_scalar = torch.zeros((), device=self.device, dtype=dtype)
        self.neg_inf_scalar = torch.tensor(-1e4, device=self.device, dtype=dtype)

        # Static L2 states (75% O(1) DeltaNet + 25% Static-Buffer NoPE GQA)
        self.l2_states: List = []
        for blk in self.model.l2_blocks:
            dh = c.d_l2 // c.l2_heads
            if blk.is_global_attn:
                k_buf = torch.zeros(1, c.l2_kv_heads, max_l2_len, dh, device=self.device, dtype=dtype)
                v_buf = torch.zeros(1, c.l2_kv_heads, max_l2_len, dh, device=self.device, dtype=dtype)
                self.l2_states.append((k_buf, v_buf))
            else:
                s_buf = torch.zeros(1, c.l2_heads, dh, dh, device=self.device, dtype=torch.float32)
                self.l2_states.append(s_buf)

        # Static L3 states (75% O(1) DeltaNet + 25% Static-Buffer NoPE GQA)
        self.l3_states: List = []
        for blk in self.model.l3_blocks:
            dh = c.d_l3 // c.l3_heads
            if blk.is_global_attn:
                k_buf = torch.zeros(1, c.l3_kv_heads, self.max_l3_len, dh, device=self.device, dtype=dtype)
                v_buf = torch.zeros(1, c.l3_kv_heads, self.max_l3_len, dh, device=self.device, dtype=dtype)
                self.l3_states.append((k_buf, v_buf))
            else:
                s_buf = torch.zeros(1, c.l3_heads, dh, dh, device=self.device, dtype=torch.float32)
                self.l3_states.append(s_buf)

        self.l3_caches_eager: List = [None] * len(self.model.l3_blocks)
        self._graph_4: Optional[torch.cuda.CUDAGraph] = None
        self._super_graph_16: Optional[torch.cuda.CUDAGraph] = None

        if self.device.type == "cuda":
            if self.use_super_graph_16:
                self._capture_16tok_super_graph()
            else:
                self._capture_4tok_graph()

    @torch.no_grad()
    def _run_static_hybrid_blocks(
        self,
        h: torch.Tensor,
        blocks,
        states: List,
        pos_buf: torch.Tensor,
        arange_buf: torch.Tensor,
        max_len: int,
        update_state: bool = True,
    ) -> torch.Tensor:
        valid_mask = (arange_buf <= pos_buf).view(1, 1, 1, max_len)
        attn_bias = torch.where(valid_mask, self.zero_scalar, self.neg_inf_scalar)

        for i, blk in enumerate(blocks):
            h_norm = blk.norm1(h)
            if blk.is_global_attn:
                attn: NoPEGlobalGQAAttention = blk.mixer
                k_buf, v_buf = states[i]
                q = attn.q_norm(attn.q_proj(h_norm).view(1, 1, attn.num_heads, attn.head_dim)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(h_norm).view(1, 1, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
                v = attn.v_proj(h_norm).view(1, 1, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                if update_state:
                    k_buf.index_copy_(2, pos_buf, k)
                    v_buf.index_copy_(2, pos_buf, v)
                k_att = k_buf.repeat_interleave(attn.n_rep, dim=1) if attn.n_rep > 1 else k_buf
                v_att = v_buf.repeat_interleave(attn.n_rep, dim=1) if attn.n_rep > 1 else v_buf
                out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_bias)
                mixed = attn.o_proj(out.transpose(1, 2).reshape(1, 1, attn.dim))
            else:
                dn: GatedDeltaNetLayer = blk.mixer
                S = states[i]
                q, k, v = dn.qkv_proj(h_norm).chunk(3, dim=-1)
                q = F.normalize(q.view(1, dn.num_heads, dn.head_dim), p=2, dim=-1, eps=1e-5).float()
                k = F.normalize(k.view(1, dn.num_heads, dn.head_dim), p=2, dim=-1, eps=1e-5).float()
                v = v.view(1, dn.num_heads, dn.head_dim).float()
                at = torch.sigmoid(dn.alpha_proj(h_norm)).view(1, dn.num_heads, 1, 1).float()
                bt = torch.sigmoid(dn.beta_proj(h_norm)).view(1, dn.num_heads, 1).float()

                if update_state:
                    S.mul_(at)
                    pred = torch.einsum("bhij,bhi->bhj", S, k)
                    delta = (v - pred) * bt
                    S.add_(torch.einsum("bhi,bhj->bhij", k, delta))
                    ot = torch.einsum("bhij,bhi->bhj", S, q).to(self.dtype)
                else:
                    S_tmp = S * at
                    pred = torch.einsum("bhij,bhi->bhj", S_tmp, k)
                    delta = (v - pred) * bt
                    S_tmp = S_tmp + torch.einsum("bhi,bhj->bhij", k, delta)
                    ot = torch.einsum("bhij,bhi->bhj", S_tmp, q).to(self.dtype)
                ot = dn.out_norm(ot).reshape(1, 1, dn.dim) * F.silu(dn.g_proj(h_norm))
                mixed = dn.o_proj(ot)

            h = h + mixed
            h = h + blk.mlp(blk.norm2(h))
        return h

    @torch.no_grad()
    def _static_4tok_step_body(self) -> None:
        m = self.model
        c = self.cfg

        # 1. Parallel-4 L1 Decode
        h1 = torch.cat([self.buf_l2_meta, m.l1_parallel_queries], dim=1) + m.l1_chunk_pos[:, 0, :, :]
        for blk in m.l1_decoder:
            h1, _ = blk(h1, past_kv=None)
        logits_4 = m.lm_head(m.l1_final_norm(h1[:, 1:, :]))
        self.buf_toks_4.copy_(logits_4.argmax(dim=-1))

        # 2. L1 Re-Encode -> L2 Chunker
        c_emb = m.embed_tokens(self.buf_toks_4) + m.l1_chunk_pos[:, 0, 1 : 1 + c.c1_chunk, :]
        for blk in m.l1_encoder:
            c_emb, _ = blk(c_emb, past_kv=None)
        h2_in = m.l1_to_l2_chunker(c_emb.unsqueeze(1))
        self.buf_h2_in.copy_(h2_in)

        # 3. L2 Hybrid Update
        h2 = self._run_static_hybrid_blocks(
            h2_in + self.buf_l3_meta,
            m.l2_blocks,
            self.l2_states,
            self.buf_l2_pos,
            self.arange_l2,
            self.max_l2_len,
            update_state=True,
        )
        self.buf_l2_meta.copy_(m.l2_to_l1_converter(m.l2_norm(h2)))
        self.buf_l2_pos.add_(1).clamp_(max=self.max_l2_len - 1)

    @torch.no_grad()
    def _static_16tok_super_body(self) -> None:
        """Full 16-Token Super-Graph: 4x (Parallel-4 L1 + L2) + 1x L3 in ONE CUDA Graph!"""
        m = self.model
        c = self.cfg

        for j in range(c.c2_chunk):
            self._static_4tok_step_body()
            self.buf_toks_16[:, j * c.c1_chunk : (j + 1) * c.c1_chunk].copy_(self.buf_toks_4)
            self.buf_l2_ring[:, j : j + 1, :].copy_(self.buf_h2_in)

        # Static L3 Macro-Step (with Latent Thinking Loop!)
        h3_in = m.l2_to_l3_chunker(self.buf_l2_ring.unsqueeze(1))  # [1, 1, d_l3]
        cur = h3_in
        steps = self.latent_think_steps
        for s in range(steps):
            step_vec = m.l3_think_step_embed.weight[s].view(1, 1, -1)
            x_out = self._run_static_hybrid_blocks(
                cur + step_vec,
                m.l3_blocks,
                self.l3_states,
                self.buf_l3_pos,
                self.arange_l3,
                self.max_l3_len,
                update_state=(s == steps - 1),
            )
            cur = x_out if s == 0 else (cur + m.l3_think_gate.view(1, 1, -1) * (x_out - cur))

        self.buf_l3_meta.copy_(m.l3_to_l2_converter(m.l3_norm(cur)))
        self.buf_l3_pos.add_(1).clamp_(max=self.max_l3_len - 1)

    def _capture_4tok_graph(self) -> None:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._static_4tok_step_body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self._reset_states()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_4tok_step_body()
        self._graph_4 = g
        self._reset_states()

    def _capture_16tok_super_graph(self) -> None:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._static_16tok_super_body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self._reset_states()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_16tok_super_body()
        self._super_graph_16 = g
        self._reset_states()

    def _reset_states(self) -> None:
        self.buf_l2_meta.copy_(self.model.l1_bos_meta.squeeze(2))
        self.buf_l3_meta.copy_(self.model.l2_bos_meta)
        self.buf_l2_pos.zero_()
        self.buf_l3_pos.zero_()
        for st in self.l2_states + self.l3_states:
            if isinstance(st, tuple):
                st[0].zero_()
                st[1].zero_()
            else:
                st.zero_()
        self.l3_caches_eager = [None] * len(self.model.l3_blocks)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        latent_think_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Ultra-fast Static CUDA Graph RecGen (16 tokens per Super-Graph replay!)."""
        self._reset_states()
        c1 = self.cfg.c1_chunk
        c2 = self.cfg.c2_chunk
        tc = self.cfg.total_chunk
        think_k = latent_think_steps if latent_think_steps is not None else self.latent_think_steps

        # 1. Prefill prompt chunks cleanly into static L2/L3 buffers
        t0 = time.perf_counter()
        prompt_l2 = min(prompt_ids.shape[1] // c1, self.max_l2_len - (max_new_tokens // c1) - 4)
        prompt_l3 = prompt_l2 // c2
        if prompt_l2 > 0:
            full_ids = prompt_ids[:, : prompt_l2 * c1]
            x_emb = self.model.embed_tokens(full_ids).view(prompt_l2, c1, self.cfg.d_l1)
            h1_enc = x_emb + self.model.l1_chunk_pos[:, 0, 1 : 1 + c1, :]
            for blk in self.model.l1_encoder:
                h1_enc, _ = blk(h1_enc, past_kv=None)
            h2_all = self.model.l1_to_l2_chunker(h1_enc.view(1, prompt_l2, c1, self.cfg.d_l1))

            if prompt_l3 > 0:
                h3_in = self.model.l2_to_l3_chunker(h2_all[:, : prompt_l3 * c2, :].view(1, prompt_l3, c2, self.cfg.d_l2))
                h3_out, l3_c = self.model._run_l3_with_latent_thinking(h3_in, latent_think_steps=think_k, l3_caches=None)
                for i, blk in enumerate(self.model.l3_blocks):
                    if blk.is_global_attn:
                        self.l3_states[i][0][:, :, :prompt_l3, :].copy_(l3_c[i][0])
                        self.l3_states[i][1][:, :, :prompt_l3, :].copy_(l3_c[i][1])
                    else:
                        self.l3_states[i].copy_(l3_c[i].float())
                self.l3_caches_eager = l3_c
                self.buf_l3_meta.copy_(self.model.l3_to_l2_converter(h3_out)[:, -1:, :])
                self.buf_l3_pos.fill_(prompt_l3)

            h2 = h2_all
            for i, blk in enumerate(self.model.l2_blocks):
                h2, c_out = blk(h2, cache=None, is_causal=True)
                if blk.is_global_attn:
                    self.l2_states[i][0][:, :, :prompt_l2, :].copy_(c_out[0])
                    self.l2_states[i][1][:, :, :prompt_l2, :].copy_(c_out[1])
                else:
                    self.l2_states[i].copy_(c_out.float())
            self.buf_l2_meta.copy_(self.model.l2_to_l1_converter(self.model.l2_norm(h2)[:, -1:, :]))
            self.buf_l2_pos.fill_(prompt_l2)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        # 2. Decode Loop
        t_dec0 = time.perf_counter()
        if self.use_super_graph_16:
            n_macros = max(1, max_new_tokens // tc)
            out_buf = torch.empty(1, n_macros * tc, device=self.device, dtype=torch.long)
            for m_idx in range(n_macros):
                if self._super_graph_16 is not None:
                    self._super_graph_16.replay()
                else:
                    self._static_16tok_super_body()
                out_buf[:, m_idx * tc : (m_idx + 1) * tc].copy_(self.buf_toks_16)
            gen_ids = out_buf
            l3_steps = n_macros
        else:
            n_chunks = max(1, max_new_tokens // c1)
            out_buf = torch.empty(1, n_chunks * c1, device=self.device, dtype=torch.long)
            l2_buf: List[torch.Tensor] = []
            l3_steps = 0
            for c_idx in range(n_chunks):
                if self._graph_4 is not None:
                    self._graph_4.replay()
                else:
                    self._static_4tok_step_body()
                out_buf[:, c_idx * c1 : (c_idx + 1) * c1].copy_(self.buf_toks_4)
                l2_buf.append(self.buf_h2_in.clone())
                if len(l2_buf) == c2:
                    h3_in = self.model.l2_to_l3_chunker(torch.cat(l2_buf, dim=1).unsqueeze(1))
                    h3_out, self.l3_caches_eager = self.model._run_l3_with_latent_thinking(
                        h3_in, latent_think_steps=think_k, l3_caches=self.l3_caches_eager
                    )
                    self.buf_l3_meta.copy_(self.model.l3_to_l2_converter(h3_out))
                    l2_buf.clear()
                    l3_steps += 1
            gen_ids = out_buf

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_dec = time.perf_counter() - t_dec0
        gen_toks = gen_ids.shape[1]
        return gen_ids, {
            "prompt_tokens": prompt_ids.shape[1],
            "generated_tokens": gen_toks,
            "l3_steps": l3_steps,
            "prefill_ms": t_prefill * 1000.0,
            "decode_ms": t_dec * 1000.0,
            "decode_tps": gen_toks / max(1e-6, t_dec),
        }
