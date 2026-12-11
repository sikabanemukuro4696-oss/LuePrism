r"""Stateful O(1)-per-token Inference Cache for `SeiritsuFractalLM` (`D=2` or `D=3`).

Eliminates full-sequence recomputation during autoregressive decoding:
  - 3 out of 4 tokens (inside each 4-token chunk) execute ONLY the tiny 2-layer `L1 Decoder`
    (<= 4 tokens, zero Core calls!).
  - Every 4th token commits 1 macro-slot into `L2 Core` (O(1) DeltaNet S-matrix + <=16-slot Window KV).
  - Every 16th token commits 1 macro-slot into `L3 Core` (O(1) DeltaNet S-matrix + <=16-slot Window KV).
  - Mathematically equivalent to `SeiritsuFractalLM.forward_fractal(max_depth=3)` while keeping
    per-token latency & memory strictly O(1) even at long context lengths.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM


class SeiritsuStatefulCache:
    """Holds O(1) stateful DeltaNet S-matrices and <=W bounded-window KV caches for L2 & L3."""

    def __init__(self, model: SeiritsuFractalLM, max_depth: int = 3) -> None:
        self.model = model
        self.cfg = model.config
        self.c = self.cfg.chunk_size
        self.max_depth = min(max_depth, 3)
        self.scale = 1.0 / math.sqrt(2.0)

        n_core = len(model.core_blocks)
        self.l2_layers = max(1, n_core // 2) if self.cfg.use_deep_apex else n_core
        self.l3_layers = n_core

        self.l2_states: List = [None] * self.l2_layers
        self.l3_states: List = [None] * self.l3_layers

        self.prev_h2: Optional[torch.Tensor] = None
        self.l2_up_buf: List[torch.Tensor] = []

        self.last_l2_msg: Optional[torch.Tensor] = None
        self.last_l3_msg: Optional[torch.Tensor] = None

        self.chunk_emb_buf: List[torch.Tensor] = []  # Embeddings of tokens in current partial chunk (0..c-1)
        self.history_tail: List[int] = []            # Last 2 token IDs for exact N-gram Over-Encoding
        self.total_tokens: int = 0

    def _embed_single(self, tok_id: int, device: torch.device) -> torch.Tensor:
        """Compute exact token embedding + N-gram Over-Encoding for 1 new token."""
        # OverEncodingNgramInput hashes (t-1, t) and (t-2, t-1, t)
        win = (self.history_tail + [tok_id])[-3:]
        ids_t = torch.tensor([win], dtype=torch.long, device=device)
        emb = self.model.embed_tokens(ids_t[:, -1:])
        if self.model.over_encoder is not None:
            emb = emb + self.model.over_encoder(ids_t)[:, -1:, :]
        self.history_tail = win[-2:]
        return emb  # [1, 1, d_l1]

    def _current_l1_meta(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        m = self.model
        l2_m = self.last_l2_msg if self.last_l2_msg is not None else m.level_bos[1]
        meta = (self.scale * m.down_gate[1].view(1, 1, -1)) * l2_m
        if self.max_depth >= 3:
            l3_m = self.last_l3_msg if self.last_l3_msg is not None else m.level_bos[2]
            meta = meta + (self.scale * m.down_gate[2].view(1, 1, -1)) * l3_m
        return meta.to(device=device, dtype=dtype)  # [1, 1, d_l1]

    def _commit_chunk_to_core(self) -> None:
        """Commit completed 4-token chunk into L2 (and L3 every 4 chunks) in O(1) time."""
        m = self.model
        h1_in = torch.cat(self.chunk_emb_buf, dim=1) + m.l1_chunk_pos[:, 0, 1 : 1 + self.c, :]  # [1, c, d_l1]
        for blk in m.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h1_4d = h1_in.view(1, 1, self.c, self.cfg.d_l1)
        if m.l1_salience_head is not None:
            sal_w = F.softmax(m.l1_salience_head(h1_4d), dim=2) * float(self.c)
            h1_4d = h1_4d * (0.5 + 0.5 * sal_w)
        h2_in = m.l1_to_core_chunker(h1_4d)  # [1, 1, d_core]

        # Step L2 Core (1 single macro-slot!)
        h2 = h2_in + m.level_embed.weight[1].view(1, 1, self.cfg.d_core)
        for i in range(self.l2_layers):
            h2, self.l2_states[i] = m.core_blocks[i].forward_step(h2, self.l2_states[i])
        h2 = m.core_norm(h2)
        self.last_l2_msg = m.core_to_l1_converter(h2)

        # Step L3 Core every `c` L2 slots (= every 16 tokens!)
        if self.max_depth >= 3:
            if self.cfg.use_predictive_coding:
                if self.prev_h2 is None:
                    expected = m.pc_bos[1]
                else:
                    expected = m.jepa_predictor(self.prev_h2)
                surprise = h2 - expected.detach()
                h2_up = h2 + m.pc_gate[1].view(1, 1, -1) * surprise
            else:
                h2_up = h2
            self.prev_h2 = h2
            self.l2_up_buf.append(h2_up)

            if len(self.l2_up_buf) == self.c:
                h3_in = m.fractal_chunker(torch.cat(self.l2_up_buf, dim=1).view(1, 1, self.c, self.cfg.d_core))
                self.l2_up_buf.clear()
                h3 = h3_in + m.level_embed.weight[2].view(1, 1, self.cfg.d_core)
                for i in range(self.l3_layers):
                    h3, self.l3_states[i] = m.core_blocks[i].forward_step(h3, self.l3_states[i])
                h3 = m.core_norm(h3)
                self.last_l3_msg = m.core_to_l1_converter(h3)

        self.chunk_emb_buf.clear()

    @torch.no_grad()
    def prefill(self, prompt_ids: List[int], device: torch.device) -> torch.Tensor:
        """Prefill prompt token-by-chunk and return next-token logits for position `len(prompt_ids)`."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        # Fast vectorized embedding for entire prompt
        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        all_emb = self.model.embed_tokens(ids_t)
        if self.model.over_encoder is not None:
            all_emb = all_emb + self.model.over_encoder(ids_t)
        self.history_tail = prompt_ids[-2:]
        self.total_tokens = len(prompt_ids)

        n_full = len(prompt_ids) // self.c
        rem = len(prompt_ids) % self.c
        for j in range(n_full):
            s = j * self.c
            self.chunk_emb_buf = [all_emb[:, s + k : s + k + 1, :] for k in range(self.c)]
            self._commit_chunk_to_core()

        if rem > 0:
            s = n_full * self.c
            self.chunk_emb_buf = [all_emb[:, s + k : s + k + 1, :] for k in range(rem)]

        return self._decode_current_logits(device, all_emb.dtype)

    @torch.no_grad()
    def step(self, new_tok_id: int, device: torch.device) -> torch.Tensor:
        """Ingest 1 generated token in O(1) time and return next-token logits."""
        emb = self._embed_single(new_tok_id, device)
        self.chunk_emb_buf.append(emb)
        self.total_tokens += 1
        if len(self.chunk_emb_buf) == self.c:
            self._commit_chunk_to_core()
        return self._decode_current_logits(device, emb.dtype)

    def _decode_current_logits(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Run ONLY the tiny 2-layer L1 Decoder on `[l1_meta, tok_0..tok_{k-1}]` (<= 4 tokens!)."""
        m = self.model
        meta = self._current_l1_meta(device, dtype)
        if self.chunk_emb_buf:
            seq = torch.cat([meta] + self.chunk_emb_buf, dim=1)
        else:
            seq = meta
        k = seq.shape[1]
        h = seq + m.l1_chunk_pos[:, 0, :k, :]
        for blk in m.l1_decoder:
            h, _ = blk(h, past_kv=None)
        last_h = m.l1_final_norm(h[:, -1:, :])
        return m.lm_head(last_h).float()[:, 0, :]  # [1, vocab]


@torch.no_grad()
def generate_stateful(
    model: SeiritsuFractalLM,
    prompt_ids: List[int],
    device: torch.device,
    max_new_tokens: int = 96,
    repetition_penalty: float = 1.12,
    eos_ids: Tuple[int, ...] = (),
) -> Tuple[List[int], float, float]:
    """Greedy/penalty O(1)-per-token stateful generation. Returns `(new_ids, prefill_ms, decode_tok_s)`."""
    cache = SeiritsuStatefulCache(model, max_depth=3)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t2 = torch.cuda.Event(enable_timing=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        t0.record()
        logits = cache.prefill(prompt_ids, device)[0]
        t1.record()

        seen = set(prompt_ids[-64:])
        out_ids: List[int] = []
        for _ in range(max_new_tokens):
            if repetition_penalty > 1.0 and seen:
                idx_t = torch.tensor(list(seen), dtype=torch.long, device=device)
                sc = logits[idx_t]
                logits[idx_t] = torch.where(sc > 0, sc / repetition_penalty, sc * repetition_penalty)
            nxt = int(torch.argmax(logits).item())
            out_ids.append(nxt)
            seen.add(nxt)
            if nxt in eos_ids:
                break
            logits = cache.step(nxt, device)[0]
        t2.record()

    torch.cuda.synchronize()
    prefill_ms = t0.elapsed_time(t1)
    decode_s = t1.elapsed_time(t2) / 1000.0
    tok_s = len(out_ids) / max(1e-6, decode_s)
    return out_ids, prefill_ms, tok_s
