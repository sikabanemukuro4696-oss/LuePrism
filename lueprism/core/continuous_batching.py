"""PHOTON-Native Continuous Batching Scheduler & Per-Slot RecGen Executor.

Unlike standard token-by-token schedulers (vLLM), LuePrism schedules at the
**hierarchical macro-step granularity (16 tokens per step at L=2)**:
- Each active slot `s in [0, max_batch_size)` maintains its own independent
  `l2_pos[s]`, `l2_mask[s]`, `carry_l2[s]`, `carry_l1[s]`, and `max_new_tokens`.
- Mixed-length prompts (e.g., 64 tok, 256 tok, 1024 tok) arrive dynamically,
  prefill into free slots, and decode together in lockstep macro-steps.
- As soon as a request finishes, its slot is freed immediately and the next
  queued request is admitted on the very next macro-step.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional
import torch
import torch.nn.functional as F

from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine
from lueprism.kernels.fused_context_converter import fused_rmsnorm


@dataclass
class BatchRequest:
    request_id: str
    prompt_ids: List[int]
    max_new_tokens: int = 128
    generated_ids: List[int] = field(default_factory=list)
    created_at: float = field(default_factory=time.perf_counter)
    finished_at: float = 0.0

    @property
    def is_finished(self) -> bool:
        return len(self.generated_ids) >= self.max_new_tokens


class PhotonContinuousBatcher:
    """Hierarchical Continuous Batching Runtime for `PhotonJPRecGenEngine`."""

    def __init__(
        self,
        engine: PhotonJPRecGenEngine,
    ) -> None:
        self.engine = engine
        self.max_batch = engine.batch_size
        self.max_l2_len = engine.max_l2_len
        self.device = engine.device

        # Per-slot independent GPU state (enables mixed-length concurrent requests!)
        self.slot_l2_pos = torch.zeros(self.max_batch, dtype=torch.long, device=self.device)
        self.slot_l2_mask = torch.zeros(
            (self.max_batch, 1, 1, self.max_l2_len), dtype=torch.bool, device=self.device
        )
        self.slot_batch_arange = torch.arange(self.max_batch, dtype=torch.long, device=self.device)
        self._true_vec = torch.ones(self.max_batch, dtype=torch.bool, device=self.device)

        self.active_slots: Dict[int, BatchRequest] = {}
        self.free_slots: Deque[int] = deque(range(self.max_batch))
        self.waiting_queue: Deque[BatchRequest] = deque()
        self.completed: Dict[str, BatchRequest] = {}

        # Dedicated single-slot prefill scratchpad so admitting 1 request never disturbs others
        self._l1_dec_k_single = torch.zeros_like(engine.l1_dec_k[:, :1])
        self._l1_dec_v_single = torch.zeros_like(engine.l1_dec_v[:, :1])
        self._step_graph: Optional[torch.cuda.CUDAGraph] = None
        self._step_out_tokens = torch.zeros(
            (self.max_batch, engine.c0 * engine.c1), dtype=torch.long, device=self.device
        )

    def add_request(self, req: BatchRequest) -> None:
        self.waiting_queue.append(req)

    @torch.inference_mode()
    def _prefill_into_slot(self, slot: int, req: BatchRequest) -> None:
        """Prefill one variable-length request directly into `slot` of the MLA KV cache."""
        eng = self.engine
        ids = torch.tensor([req.prompt_ids], dtype=torch.long, device=self.device)
        pad = (16 - (ids.shape[1] % 16)) % 16
        if pad > 0:
            ids = F.pad(ids, (pad, 0), value=0)
        emb = F.embedding(ids, eng.embed_w) * eng.scale_emb

        u1 = eng.chunker0(emb)
        h1 = u1
        for blk in eng.l0_enc_layers:
            h1 = blk.forward_local(h1, eng.cos_l0_enc, eng.sin_l0_enc)
        h1 = fused_rmsnorm(h1, eng.l0_enc_norm)

        u2 = eng.chunker1(h1)
        m2 = u2.shape[1]
        if m2 >= self.max_l2_len:
            raise ValueError(f"Request {req.request_id} chunks {m2} >= max_l2_len {self.max_l2_len}")

        causal = torch.tril(torch.ones(m2, self.max_l2_len, dtype=torch.bool, device=self.device))
        h2 = u2
        for idx, blk in enumerate(eng.l1_enc_layers):
            h2 = blk.forward_static_mla(
                h2,
                eng.c_kv_buf[idx, slot : slot + 1],
                eng.k_rope_buf[idx, slot : slot + 1],
                eng.cos_l1_enc,
                eng.sin_l1_enc,
                pos_tensor=None,
                attn_mask=causal,
            )
        h2 = fused_rmsnorm(h2, eng.l1_enc_norm)

        # Seed cross-boundary carry_l1 for this slot
        prev_l2 = h2[:, -2:-1, :] if m2 >= 2 else eng.start_l1.view(1, 1, -1)
        u1_seed = eng.conv1(prev_l2)
        x_hat_1 = eng._decode_chunks_static(
            eng.l1_dec_layers,
            eng.l1_dec_norm,
            self._l1_dec_k_single,
            self._l1_dec_v_single,
            u1_seed,
            eng.cos_l1_dec,
            eng.sin_l1_dec,
        )

        # Write slot state
        eng._carry_l2[slot : slot + 1].copy_(h2[:, -1:, :])
        eng._carry_l1[slot : slot + 1].copy_(x_hat_1[:, -1:, :])
        self.slot_l2_pos[slot] = m2
        self.slot_l2_mask[slot].zero_()
        self.slot_l2_mask[slot, :, :, :m2] = True

    def _mla_step_per_slot(
        self,
        blk,
        x: torch.Tensor,          # (B, 1, D)
        c_kv_buf: torch.Tensor,   # (B, max_L2, R)
        k_rope_buf: torch.Tensor, # (B, max_L2, D_rope)
    ) -> torch.Tensor:
        """Per-slot variable-position MLA step (100% CUDA Graph safe!)."""
        eng = self.engine
        bsz, seq, d_model = x.shape
        h = fused_rmsnorm(x, blk.attn_norm, eps=blk.norm_eps)

        q_lat = fused_rmsnorm(F.linear(h, blk.wq_a), blk.q_norm, eps=blk.norm_eps)
        q = F.linear(q_lat, blk.wq_b).view(
            bsz, seq, blk.n_heads, blk.qk_nope_dim + blk.qk_rope_dim
        ).transpose(1, 2)
        q_nope, q_rope = q.split([blk.qk_nope_dim, blk.qk_rope_dim], dim=-1)

        kv_raw = F.linear(h, blk.wkv_a)
        c_kv, k_rope = kv_raw.split([blk.kv_lora_rank, blk.qk_rope_dim], dim=-1)
        c_kv = fused_rmsnorm(c_kv, blk.kv_norm, eps=blk.norm_eps)

        # Per-slot RoPE using `self.slot_l2_pos: (B,)`
        cos_cur = eng.cos_l1_enc.index_select(0, self.slot_l2_pos).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, D/2)
        sin_cur = eng.sin_l1_enc.index_select(0, self.slot_l2_pos).unsqueeze(1).unsqueeze(2)

        q_r1, q_r2 = q_rope[..., 0::2], q_rope[..., 1::2]
        q_rope = torch.stack([q_r1 * cos_cur - q_r2 * sin_cur, q_r1 * sin_cur + q_r2 * cos_cur], dim=-1).flatten(-2)

        k_r = k_rope.unsqueeze(1)  # (B, 1, 1, D_rope)
        k_r1, k_r2 = k_r[..., 0::2], k_r[..., 1::2]
        k_rope_rot = torch.stack(
            [k_r1 * cos_cur - k_r2 * sin_cur, k_r1 * sin_cur + k_r2 * cos_cur], dim=-1
        ).flatten(-2).squeeze(1)  # (B, 1, D_rope)

        # Per-slot scatter write into static MLA KV buffer (zero host sync!)
        c_kv_buf[self.slot_batch_arange, self.slot_l2_pos, :] = c_kv.squeeze(1)
        k_rope_buf[self.slot_batch_arange, self.slot_l2_pos, :] = k_rope_rot.squeeze(1)

        # Weight-Absorbed MLA Attention with per-slot mask (B, 1, 1, max_L2)
        q_absorbed = torch.matmul(q_nope, blk.w_uk.unsqueeze(0))
        scale = 1.0 / (blk.qk_nope_dim + blk.qk_rope_dim) ** 0.5
        scores = (
            torch.matmul(q_absorbed, c_kv_buf.unsqueeze(1).transpose(-1, -2))
            + torch.matmul(q_rope, k_rope_buf.unsqueeze(1).transpose(-1, -2))
        ) * scale
        scores = scores.masked_fill(~self.slot_l2_mask, -1e9)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        ctx_lat = torch.matmul(probs, c_kv_buf.unsqueeze(1))
        attn_out = torch.matmul(ctx_lat, blk.w_uv_t.unsqueeze(0))

        gate = torch.sigmoid(F.linear(h, blk.w_gate)).transpose(1, 2).unsqueeze(-1)
        attn_out = (attn_out * gate).transpose(1, 2).contiguous().view(bsz, seq, d_model)
        attn_out = F.linear(attn_out, blk.wo)

        x = blk.res_attn * x + blk.out_attn * attn_out
        h2 = fused_rmsnorm(x, blk.ffn_norm, eps=blk.norm_eps)
        return blk.res_ffn * x + blk.out_ffn * blk.ffn(h2)

    def _macro_step_continuous_inplace(self) -> None:
        """1-Graph Continuous Batching Macro-Step: decodes 16 tokens for ALL slots simultaneously."""
        eng = self.engine
        u1 = eng.conv1(eng._carry_l2)
        new_l1 = eng._decode_chunks_static(
            eng.l1_dec_layers,
            eng.l1_dec_norm,
            eng.l1_dec_k,
            eng.l1_dec_v,
            u1,
            eng.cos_l1_dec,
            eng.sin_l1_dec,
        )

        cond0 = torch.cat([eng._carry_l1, new_l1[:, :-1, :]], dim=1)
        u0 = eng.conv0(cond0)
        new_l0 = eng._decode_chunks_static(
            eng.l0_dec_layers,
            eng.l0_dec_norm,
            eng.l0_dec_k,
            eng.l0_dec_v,
            u0,
            eng.cos_l0_dec,
            eng.sin_l0_dec,
        ).view(self.max_batch, 16, eng.d_token)

        h_out = fused_rmsnorm(new_l0, eng.final_norm_w)
        toks = F.linear(h_out, eng.lm_head_w).argmax(dim=-1)  # (B, 16)
        self._step_out_tokens.copy_(toks)

        # Advance per-slot MLA state (pure GPU tensor write, 100% Graph safe)
        a_top = eng.chunker1(new_l1)
        self.slot_l2_mask[self.slot_batch_arange, 0, 0, self.slot_l2_pos] = self._true_vec
        h2 = a_top
        for idx, blk in enumerate(eng.l1_enc_layers):
            h2 = self._mla_step_per_slot(blk, h2, eng.c_kv_buf[idx], eng.k_rope_buf[idx])
        carry_l2_next = fused_rmsnorm(h2, eng.l1_enc_norm)

        eng._carry_l2.copy_(carry_l2_next)
        eng._carry_l1.copy_(new_l1[:, -1:, :])
        # Clamp pos so idle slots never overflow max_l2_len - 1
        self.slot_l2_pos.add_(1).clamp_(max=self.max_l2_len - 1)

    @torch.inference_mode()
    def _capture_step_graph(self) -> None:
        self.slot_l2_pos.zero_()
        self.slot_l2_mask.zero_()
        self.engine._carry_l2.zero_()
        self.engine._carry_l1.zero_()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.slot_l2_pos.zero_()
                self.slot_l2_mask.zero_()
                self._macro_step_continuous_inplace()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.slot_l2_pos.zero_()
        self.slot_l2_mask.zero_()

        self._step_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._step_graph):
            self._macro_step_continuous_inplace()
        torch.cuda.synchronize()

        self.slot_l2_pos.zero_()
        self.slot_l2_mask.zero_()

    @torch.inference_mode()
    def run_all(self) -> Dict[str, BatchRequest]:
        """Process all queued requests with dynamic slot admission/eviction until empty."""
        if self.engine.use_cuda_graph and self._step_graph is None:
            self._capture_step_graph()

        while self.waiting_queue or self.active_slots:
            # 1) Admit waiting requests into any free slots
            while self.waiting_queue and self.free_slots:
                slot = self.free_slots.popleft()
                req = self.waiting_queue.popleft()
                self._prefill_into_slot(slot, req)
                self.active_slots[slot] = req

            if not self.active_slots:
                break

            # 2) Execute 1 Full-Graph Continuous Batching Macro-Step (16 tokens/slot)
            if self.engine.use_cuda_graph and self._step_graph is not None:
                self._step_graph.replay()
            else:
                self._macro_step_continuous_inplace()

            # 3) Collect tokens and immediately evict finished requests
            toks_cpu = self._step_out_tokens.to("cpu").tolist()
            finished_slots: List[int] = []
            for slot, req in self.active_slots.items():
                need = req.max_new_tokens - len(req.generated_ids)
                req.generated_ids.extend(toks_cpu[slot][:need])
                if req.is_finished:
                    req.finished_at = time.perf_counter()
                    self.completed[req.request_id] = req
                    finished_slots.append(slot)

            for slot in finished_slots:
                del self.active_slots[slot]
                self.slot_l2_pos[slot] = 0
                self.slot_l2_mask[slot].zero_()
                self.free_slots.append(slot)

        return self.completed
