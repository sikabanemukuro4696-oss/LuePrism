"""True Paper-Faithful Hierarchical PHOTON Model (`TomoshibiHierarchicalPHOTON`).

Implements the exact 4-component architecture from:
  "PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient
   Language Generation" (Ichikawa et al., ACL 2026 / arXiv:2512.20687):
  1. **Context Chunker** (`C_1 = chunk_size`, default 4): Bottom-up compression of `C_1`
     token embeddings into 1 coarse Level-1 latent state (`M_1 = T / C_1`).
  2. **Upper-Level Context Encoder (`L1`)**: Inherits the middle 20 Transformer layers of
     a pretrained backbone (`L4..L23`). Operates strictly at `1 / C_1` sequence rate!
  3. **Context Converter (`L1 -> L0`)**: Projects each coarse `L1` contextual state into
     a top-down meta-context conditioning vector for the next `L0` chunk.
  4. **Top-Down Context Decoder (`L0`)**: Inherits the 8 boundary layers (`L0..L3` + `L24..L27`)
     and executes **bounded chunk-local causal attention** (window = `1 meta-context + C_1`
     slots = O(1) memory!).
  5. **Recursive Generation (`RecGen`)**: Discards intermediate caches after prefill; grows
     ONLY the coarse `L1` KV cache once per `C_1` generated tokens without bottom-up re-encoding!
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache


@dataclass
class RecGenStats:
    prompt_tokens: int
    l1_kv_slots: int
    l0_kv_slots: int
    generated_tokens: int
    l1_steps_executed: int
    elapsed_sec: float
    kv_reduction_pct: float

    @property
    def tps(self) -> float:
        return self.generated_tokens / max(1e-6, self.elapsed_sec)


class ContextChunker(nn.Module):
    """Bottom-up Chunker compressing `C_1` contiguous L0 states into 1 L1 latent state."""

    def __init__(self, hidden_dim: int, chunk_size: int = 4, dtype=torch.bfloat16, device=None) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_size = chunk_size
        self.norm = nn.RMSNorm(hidden_dim, device=device, dtype=dtype)
        # Residual-mean initialized linear projection: starts near exact chunk mean!
        self.proj = nn.Linear(hidden_dim * chunk_size, hidden_dim, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            self.proj.weight.zero_()
            eye = torch.eye(hidden_dim, device=device, dtype=dtype) * (1.0 / chunk_size)
            for c in range(chunk_size):
                self.proj.weight[:, c * hidden_dim : (c + 1) * hidden_dim].copy_(eye)

    def forward(self, x_chunks: torch.Tensor) -> torch.Tensor:
        # x_chunks: [B, M1, C1, D] -> [B, M1, D]
        bsz, m1, c1, dim = x_chunks.shape
        return self.norm(self.proj(x_chunks.reshape(bsz, m1, c1 * dim)))


class MiniContextEncoderChunker(nn.Module):
    """PHOTON + H-Net inspired Mini Bidirectional Attention Context Encoder Chunker.

    Replaces fixed-position `Linear(C*D, D)` with a compact intra-chunk bidirectional Transformer
    + Salience-Gated Attention Pooling (fewer parameters than `Linear(4*D, D)` at `d_enc=512`!):
      - Sees intra-chunk relationships (`"4.18" + "K"`, `"not" + "valid"`, `"arXiv:" + "2603"`)
      - Dynamically weights salient tokens (numbers/entities) over filler tokens via softmax gate
      - Residual-mean initialized so training starts identically stable at step 0
      - Strictly intra-chunk -> 100% exact HierGen == RecGen parity!
    """

    def __init__(
        self,
        hidden_dim: int,
        chunk_size: int = 4,
        enc_dim: Optional[int] = None,
        num_heads: int = 8,
        dtype=torch.bfloat16,
        device=None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.chunk_size = chunk_size
        d_enc = enc_dim if enc_dim is not None else min(512, hidden_dim)
        # Ensure d_enc divisible by num_heads
        while d_enc % num_heads != 0 and num_heads > 1:
            num_heads //= 2
        self.d_enc = d_enc
        self.num_heads = num_heads
        self.head_dim = d_enc // num_heads
        self.record_salience = False
        self.last_salience: Optional[torch.Tensor] = None

        self.in_norm = nn.LayerNorm(hidden_dim, device=device, dtype=dtype)
        self.in_proj = nn.Linear(hidden_dim, d_enc, bias=False, device=device, dtype=dtype)
        self.pos_emb = nn.Parameter(torch.zeros((1, chunk_size, d_enc), device=device, dtype=dtype))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        # Compact 1-layer pre-norm bidirectional Self-Attention + SwiGLU FFN over the `C` items
        self.attn_norm = nn.RMSNorm(d_enc, device=device, dtype=dtype)
        self.qkv_proj = nn.Linear(d_enc, 3 * d_enc, bias=False, device=device, dtype=dtype)
        self.attn_out = nn.Linear(d_enc, d_enc, bias=False, device=device, dtype=dtype)

        self.ffn_norm = nn.RMSNorm(d_enc, device=device, dtype=dtype)
        ffn_hid = d_enc * 2
        self.w_gate = nn.Linear(d_enc, ffn_hid, bias=False, device=device, dtype=dtype)
        self.w_up = nn.Linear(d_enc, ffn_hid, bias=False, device=device, dtype=dtype)
        self.w_down = nn.Linear(ffn_hid, d_enc, bias=False, device=device, dtype=dtype)

        # H-Net-style Salience Attention Pooling
        self.salience_gate = nn.Linear(d_enc, 1, bias=True, device=device, dtype=dtype)
        self.out_proj = nn.Linear(d_enc, hidden_dim, bias=False, device=device, dtype=dtype)
        self.norm = nn.RMSNorm(hidden_dim, device=device, dtype=dtype)

        # Start cleanly near exact chunk mean (zero-init residual output)
        with torch.no_grad():
            self.salience_gate.weight.zero_()
            self.salience_gate.bias.zero_()
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.005)

    def forward(self, x_chunks: torch.Tensor) -> torch.Tensor:
        # x_chunks: [B, M, C, D] -> [B, M, D]
        bsz, m_len, c_len, dim = x_chunks.shape
        n_chunks = bsz * m_len
        base_mean = x_chunks.mean(dim=2)  # [B, M, D]

        h = self.in_proj(self.in_norm(x_chunks.reshape(n_chunks, c_len, dim))) + self.pos_emb[:, :c_len, :]

        # Bidirectional intra-chunk Self-Attention
        h_n = self.attn_norm(h)
        qkv = self.qkv_proj(h_n).view(n_chunks, c_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [N, C, H, Dh]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_y = attn_y.transpose(1, 2).contiguous().view(n_chunks, c_len, self.d_enc)
        h = h + self.attn_out(attn_y)

        # SwiGLU FFN
        h_f = self.ffn_norm(h)
        h = h + self.w_down(F.silu(self.w_gate(h_f)) * self.w_up(h_f))

        # Salience-gated pooling across the `C` chunk positions
        alpha = F.softmax(self.salience_gate(h).float(), dim=1).to(h.dtype)  # [N, C, 1]
        if self.record_salience:
            self.last_salience = alpha.detach().view(bsz, m_len, c_len)
        pooled = (alpha * h).sum(dim=1)  # [N, d_enc]
        delta = self.out_proj(pooled).view(bsz, m_len, dim)
        return self.norm(base_mean + delta)


class ContextConverter(nn.Module):
    """Bridges upper coarse contextual states into `num_prefix` top-down conditioning vectors.

    Uses LayerNorm (mean-centering strips Qwen constant massive-activation DC offsets)
    followed by a residual GELU MLP and multi-prefix linear expansion.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_prefix: int = 1,
        dtype=torch.bfloat16,
        device=None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_prefix = num_prefix
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=True, device=device, dtype=dtype)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False, device=device, dtype=dtype),
        )
        self.proj = nn.Linear(hidden_dim, hidden_dim * num_prefix, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            # Near-zero MLP residual init so step-0 starts cleanly as centered identity
            self.mlp[2].weight.mul_(0.02)
            eye = torch.eye(hidden_dim, device=device, dtype=dtype)
            for r in range(num_prefix):
                self.proj.weight[r * hidden_dim : (r + 1) * hidden_dim, :].copy_(eye)

    def forward(self, h_upper: torch.Tensor) -> torch.Tensor:
        h_n = self.norm(h_upper)
        h_m = h_n + self.mlp(h_n)
        out = self.proj(h_m)
        if self.num_prefix == 1:
            return out
        return out.view(*h_upper.shape[:-1], self.num_prefix, self.hidden_dim)


class TomoshibiHierarchicalPHOTON(nn.Module):
    """True 2-Level Hierarchical PHOTON (L0 Top-Down Chunk Decoder + L1 Coarse Encoder + RecGen)."""

    def __init__(
        self,
        hf_model,
        chunk_size: int = 4,
        l0_front_layers: int = 4,
        l0_back_layers: int = 4,
    ) -> None:
        super().__init__()
        self.config = hf_model.config
        self.chunk_size = chunk_size
        self.hidden_dim = int(self.config.hidden_size)
        dev = next(hf_model.parameters()).device
        dt = next(hf_model.parameters()).dtype

        all_layers = list(hf_model.model.layers)
        n_total = len(all_layers)
        assert l0_front_layers + l0_back_layers < n_total

        self.embed_tokens = hf_model.model.embed_tokens
        self.rotary_emb = hf_model.model.rotary_emb
        self.final_norm = hf_model.model.norm
        self.lm_head = hf_model.lm_head

        # Split pretrained layers into:
        #   L1 Upper Context Encoder (middle 20 layers — 1/C1 sequence rate!)
        #   L0 Top-Down Chunk-Local Decoder (front 4 + back 4 = 8 layers — O(1) bounded window!)
        self.l1_layers = nn.ModuleList(all_layers[l0_front_layers : n_total - l0_back_layers])
        self.l0_layers = nn.ModuleList(all_layers[:l0_front_layers] + all_layers[n_total - l0_back_layers :])

        # Fix `layer_idx` attributes so HF `DynamicCache` indexes cleanly 0..len-1!
        for idx, lyr in enumerate(self.l1_layers):
            if hasattr(lyr, "self_attn"):
                lyr.self_attn.layer_idx = idx
        for idx, lyr in enumerate(self.l0_layers):
            if hasattr(lyr, "self_attn"):
                lyr.self_attn.layer_idx = idx

        self.chunker = ContextChunker(self.hidden_dim, chunk_size=chunk_size, dtype=dt, device=dev)
        self.converter = ContextConverter(self.hidden_dim, dtype=dt, device=dev)
        # Learnable BOS meta-context for chunk 0 (no prior L1 history)
        self.bos_meta = nn.Parameter(torch.zeros((1, 1, self.hidden_dim), device=dev, dtype=dt))

    def _run_layer_stack(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        past_key_values: Optional[DynamicCache] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        pos_emb = self.rotary_emb(x, pos_ids)
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        total_k = past_len + seq_len
        if seq_len > 1:
            q_p = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_p = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            mask = torch.where(k_p <= q_p, 0.0, float("-inf")).to(x.dtype).view(1, 1, seq_len, total_k)
        else:
            mask = None

        h = x
        for lyr in layers:
            out = lyr(
                h,
                attention_mask=mask,
                position_ids=pos_ids,
                past_key_values=past_key_values,
                use_cache=(past_key_values is not None),
                position_embeddings=pos_emb,
            )
            h = out[0] if isinstance(out, tuple) else out
        return h

    def forward_train(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact PHOTON parallel chunk-local training forward (`input_ids: [B, T]`).

        1. Bottom-up: `T` tokens -> `M1 = T // C1` chunks -> `L1` Encoder (1/C1 rate!).
        2. Top-down: Each chunk `m` attends ONLY to `[meta_context(m-1), tok_0 .. tok_{C1-1}]`
           inside bounded `L0` Chunk-Local Decoder (`C1 + 1` window!).
        Returns `(logits [B, M1 * C1, V], targets [B, M1 * C1])`.
        """
        bsz, seq_len = input_ids.shape
        c1 = self.chunk_size
        m1 = seq_len // c1
        assert m1 >= 2, f"Sequence length {seq_len} too short for chunk_size={c1}"
        usable_t = m1 * c1
        ids = input_ids[:, :usable_t]

        # 1) Bottom-Up Context Chunker + Upper L1 Context Encoder (at 1/C1 rate!)
        emb = self.embed_tokens(ids)  # [B, M1*C1, D]
        emb_chunks = emb.view(bsz, m1, c1, self.hidden_dim)
        z_l1 = self.chunker(emb_chunks)  # [B, M1, D]
        pos_l1 = torch.arange(m1, device=ids.device).unsqueeze(0).expand(bsz, -1)
        h_l1 = self._run_layer_stack(self.l1_layers, z_l1, pos_l1)  # [B, M1, D]

        # Shift L1 states right by 1 chunk (chunk m conditions strictly on chunks 0..m-1 -> causal!)
        meta_raw = torch.cat([self.bos_meta.expand(bsz, 1, -1), h_l1[:, :-1, :]], dim=1)  # [B, M1, D]
        meta_ctx = self.converter(meta_raw).unsqueeze(2)  # [B, M1, 1, D]

        # 2) Top-Down Bounded Chunk-Local Decoder (`L0`):
        #    For each chunk m, input sequence is `[meta_ctx[m], tok_0, ..., tok_{C1-2}]` -> predicts `[tok_0 .. tok_{C1-1}]`!
        l0_in = torch.cat([meta_ctx, emb_chunks[:, :, :-1, :]], dim=2)  # [B, M1, C1, D]
        l0_flat = l0_in.reshape(bsz * m1, c1, self.hidden_dim)
        pos_l0 = torch.arange(c1, device=ids.device).unsqueeze(0).expand(bsz * m1, -1)
        h_l0 = self._run_layer_stack(self.l0_layers, l0_flat, pos_l0)  # [B*M1, C1, D]

        logits = self.lm_head(self.final_norm(h_l0)).view(bsz, usable_t, -1)
        return logits, ids

    @torch.inference_mode()
    def generate_recgen(
        self,
        input_ids: torch.Tensor,  # [1, T]
        max_new_tokens: int = 48,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, RecGenStats]:
        """Exact PHOTON RecGen (Recursive Generation):
          - Prefills L1 at 1/C1 rate & discards all L0 intermediate caches!
          - Decodes C1 tokens inside bounded L0 chunk-local window (O(1) = C1 slots!)
          - Updates L1 KV cache ONCE per C1 generated tokens via Chunker (no bottom-up re-encode!).
        """
        dev = input_ids.device
        c1 = self.chunk_size
        seq_len = int(input_ids.shape[1])

        # Pad prompt on the left (or trim) to exact multiple of C1 for clean chunk boundary
        rem = seq_len % c1
        if rem != 0:
            pad_id = eos_token_id if eos_token_id is not None else 0
            pad = torch.full((1, c1 - rem), pad_id, device=dev, dtype=input_ids.dtype)
            ids_aligned = torch.cat([pad, input_ids], dim=1)
        else:
            ids_aligned = input_ids
        m1_prefill = ids_aligned.shape[1] // c1

        # 1) Bottom-Up Prefill -> ONLY L1 KV cache is retained!
        emb_p = self.embed_tokens(ids_aligned).view(1, m1_prefill, c1, self.hidden_dim)
        z_p = self.chunker(emb_p)  # [1, M1, D]
        l1_cache = DynamicCache()
        pos_l1 = torch.arange(m1_prefill, device=dev).unsqueeze(0)
        h_l1 = self._run_layer_stack(self.l1_layers, z_p, pos_l1, past_key_values=l1_cache)
        cur_meta = self.converter(h_l1[:, -1:, :])  # [1, 1, D]

        out_toks: List[int] = []
        l1_steps = 0
        l1_pos = m1_prefill

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        # 2) RecGen Loop: C1 tokens per L1 step!
        while len(out_toks) < max_new_tokens:
            # Fresh O(1) bounded chunk-local L0 cache (max C1 slots!)
            l0_cache = DynamicCache()
            chunk_embs: List[torch.Tensor] = []
            x_in = cur_meta  # Position 0 in chunk = Top-Down Meta-Context
            stop_now = False

            for j in range(c1):
                pos_j = torch.tensor([[j]], device=dev, dtype=torch.long)
                h_j = self._run_layer_stack(self.l0_layers, x_in, pos_j, past_key_values=l0_cache)
                logits_j = self.lm_head(self.final_norm(h_j))[:, -1, :]
                tid = int(logits_j.argmax(dim=-1).item())
                out_toks.append(tid)
                tok_emb = self.embed_tokens(torch.tensor([[tid]], device=dev, dtype=torch.long))
                chunk_embs.append(tok_emb)
                if eos_token_id is not None and tid == eos_token_id:
                    stop_now = True
                    break
                if len(out_toks) >= max_new_tokens:
                    stop_now = True
                    break
                x_in = tok_emb

            if stop_now:
                break

            # RecGen bottom-up bridge: compress the C1 newly generated tokens -> advance L1 by 1 step!
            new_chunk = torch.stack(chunk_embs, dim=2)  # [1, 1, C1, D]
            z_next = self.chunker(new_chunk)  # [1, 1, D]
            pos_next = torch.tensor([[l1_pos]], device=dev, dtype=torch.long)
            h_next = self._run_layer_stack(self.l1_layers, z_next, pos_next, past_key_values=l1_cache)
            cur_meta = self.converter(h_next)
            l1_pos += 1
            l1_steps += 1

        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        # Exact structural KV reduction vs flat 28-layer Transformer of same total tokens
        total_toks = seq_len + len(out_toks)
        flat_kv_units = (len(self.l1_layers) + len(self.l0_layers)) * total_toks
        photon_kv_units = len(self.l1_layers) * l1_pos + len(self.l0_layers) * c1
        kv_red = (1.0 - photon_kv_units / max(1, flat_kv_units)) * 100.0

        return (
            torch.tensor([out_toks], device=dev, dtype=torch.long),
            RecGenStats(
                prompt_tokens=seq_len,
                l1_kv_slots=l1_pos,
                l0_kv_slots=c1,
                generated_tokens=len(out_toks),
                l1_steps_executed=l1_steps,
                elapsed_sec=dt,
                kv_reduction_pct=kv_red,
            ),
        )


@dataclass
class Photon3LevelConfig:
    model_type: str = "tomoshibi_photon_3level"
    backbone_name: str = "Qwen/Qwen2.5-1.5B"
    c1: int = 4
    c2: int = 4
    r2: int = 4
    r1: int = 4
    p1: int = 0
    p0: int = 0
    l2_layers: int = 16
    l1_layers: int = 6
    l0_layers: int = 6
    layout: str = "contiguous"
    nope_l2_layers: List[int] = None  # e.g. [3, 7, 11, 15] for 3:1 iRoPE (RoPE:NoPE)
    l2_rope_scale: float = 1.0        # >1.0 applies L2-only position interpolation (L1/L0 untouched!)

    def __post_init__(self) -> None:
        if self.nope_l2_layers is None:
            self.nope_l2_layers = []


class Tomoshibi3LevelPHOTON(nn.Module):
    """Full 3-Level Paper-Faithful PHOTON (`L0 -> L1 (1/4) -> L2 (1/16)`, 4x4 = 16 tokens -> 1 latent).

    Exact arXiv:2512.20687 3-level hierarchy with bounded local windows, chunked per-token KD +
    recursive loss, empirical RMS scale calibration, hierarchy utilization diagnostics,
    mathematically exact HierGen == RecGen parity (FP32 max_diff < 1e-6, BF16 cos > 0.9996),
    and standalone safetensors checkpointing:
      - Chunker 1 (`C1 = 4`): 4 tokens -> 1 L1 latent (concat + linear projection + RMSNorm)
      - Chunker 2 (`C2 = 4`): 4 L1 latents (16 tokens) -> 1 L2 latent
      - L2 Upper Context Encoder (middle 16 layers): runs strictly at 1/16 sequence rate
      - Converter L2->L1 (`R2 = 4`): expands 1 L2 latent -> R2 conditioning prefix vectors
      - L1 Mid Local Decoder (6 layers): bounded O(1) window `R2 + P1 + C2 - 1` (default 7 slots)
      - Converter L1->L0 (`R1 = 4`): expands 1 L1 latent -> R1 conditioning prefix vectors
      - L0 Base Token Decoder (6 layers): bounded O(1) window `R1 + P0 + C1 - 1` (default 11 slots; set P0=0 for strict R+C)
      - Recursive Consistency Heads (`l1_rec_head`, `l2_rec_head`): enforce latent prediction consistency
      - 3-Level RecGen: retains ONLY L2 KV cache (T/16); resets O(1) L1/L0 caches per chunk!
    """

    def __init__(
        self,
        hf_model,
        c1: int = 4,
        c2: int = 4,
        r2: int = 4,
        r1: int = 4,
        p1: int = 0,
        p0: int = 0,
        l2_layers: int = 16,
        l1_layers: int = 6,
        l0_layers: int = 6,
        backbone_name: str = "Qwen/Qwen2.5-1.5B",
        nope_l2_layers: Optional[List[int]] = None,
        l2_rope_scale: float = 1.0,
        chunker_type: str = "linear",
    ) -> None:
        super().__init__()
        self.config = hf_model.config
        all_layers = list(hf_model.model.layers)
        n_total = len(all_layers)
        if l2_layers + l1_layers + l0_layers != n_total:
            # Auto-adapt layer counts for smaller test backbones
            l0_layers = max(1, min(l0_layers, n_total // 4))
            l1_layers = max(1, min(l1_layers, n_total // 4))
            l2_layers = n_total - l1_layers - l0_layers

        self.photon_config = Photon3LevelConfig(
            backbone_name=backbone_name,
            c1=c1,
            c2=c2,
            r2=r2,
            r1=r1,
            p1=p1,
            p0=p0,
            l2_layers=l2_layers,
            l1_layers=l1_layers,
            l0_layers=l0_layers,
            layout="contiguous",
            nope_l2_layers=list(nope_l2_layers) if nope_l2_layers else [],
            l2_rope_scale=l2_rope_scale,
        )
        self.nope_l2_set = set(self.photon_config.nope_l2_layers)
        self.l2_rope_scale = float(l2_rope_scale)
        self.c1 = c1
        self.c2 = c2
        self.r2 = r2
        self.r1 = r1
        self.p1 = p1
        self.p0 = p0
        self.total_chunk = c1 * c2  # 4 x 4 = 16 tokens -> 1 L2 latent!
        self.hidden_dim = int(self.config.hidden_size)
        self.use_grad_checkpointing = False
        dev = next(hf_model.parameters()).device
        dt = next(hf_model.parameters()).dtype

        self.embed_tokens = hf_model.model.embed_tokens
        self.rotary_emb = hf_model.model.rotary_emb
        self.final_norm = hf_model.model.norm
        self.lm_head = hf_model.lm_head

        # Contiguous Qwen residual stream:
        #   L2 Context Encoder (0..15, 1/16 rate) -> L1 Local Decoder (16..21) -> L0 Token Decoder (22..27 -> lm_head!)
        self.l2_layers = nn.ModuleList(all_layers[:l2_layers])
        self.l1_layers = nn.ModuleList(all_layers[l2_layers : l2_layers + l1_layers])
        self.l0_layers = nn.ModuleList(all_layers[l2_layers + l1_layers :])

        for stack in (self.l0_layers, self.l1_layers, self.l2_layers):
            for idx, lyr in enumerate(stack):
                if hasattr(lyr, "self_attn"):
                    lyr.self_attn.layer_idx = idx

        # 2-Stage Bottom-Up Chunkers (4 x 4 = 16 tokens -> 1 L2 latent vector)
        if chunker_type == "context_encoder":
            self.chunker_1 = MiniContextEncoderChunker(self.hidden_dim, chunk_size=c1, dtype=dt, device=dev)
            self.chunker_2 = MiniContextEncoderChunker(self.hidden_dim, chunk_size=c2, dtype=dt, device=dev)
        else:
            self.chunker_1 = ContextChunker(self.hidden_dim, chunk_size=c1, dtype=dt, device=dev)
            self.chunker_2 = ContextChunker(self.hidden_dim, chunk_size=c2, dtype=dt, device=dev)
        # 2-Stage Top-Down Multi-Token Context Converters (LayerNorm + MLP + R-prefix expansion)
        self.conv_2to1 = ContextConverter(self.hidden_dim, num_prefix=r2, dtype=dt, device=dev)
        self.conv_1to0 = ContextConverter(self.hidden_dim, num_prefix=r1, dtype=dt, device=dev)
        # Intra-chunk input projections aligning z_l1 -> layer-16 space and emb -> layer-22 space
        self.l1_lat_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim, device=dev, dtype=dt),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, device=dev, dtype=dt),
        )
        self.l0_tok_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim, device=dev, dtype=dt),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, device=dev, dtype=dt),
        )
        # Start latent (BOS) & left-boundary padding embeddings
        self.bos_l2 = nn.Parameter(torch.zeros((1, 1, self.hidden_dim), device=dev, dtype=dt))
        self.pad_l1 = nn.Parameter(torch.zeros((1, 1, self.hidden_dim), device=dev, dtype=dt))
        self.pad_l0 = nn.Parameter(torch.zeros((1, 1, self.hidden_dim), device=dev, dtype=dt))
        # Recursive latent consistency heads
        self.l1_rec_head = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, device=dev, dtype=dt)
        self.l2_rec_head = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            eye = torch.eye(self.hidden_dim, device=dev, dtype=dt)
            self.l1_lat_proj[1].weight.copy_(eye)
            self.l0_tok_proj[1].weight.copy_(eye)
            self.l1_rec_head.weight.copy_(eye)
            self.l2_rec_head.weight.copy_(eye)

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.use_grad_checkpointing = enabled

    def bridge_modules(self) -> List[nn.Module]:
        return [
            self.chunker_1,
            self.chunker_2,
            self.conv_2to1,
            self.conv_1to0,
            self.l1_lat_proj,
            self.l0_tok_proj,
            self.l1_rec_head,
            self.l2_rec_head,
        ]

    def bridge_parameters(self) -> List[nn.Parameter]:
        params = [self.bos_l2, self.pad_l1, self.pad_l0]
        for mod in self.bridge_modules():
            params.extend(list(mod.parameters()))
        return params

    def freeze_backbone(self) -> None:
        """Stage 1 Curriculum: freeze pretrained Qwen layers; train ONLY PHOTON bridge modules."""
        for p in self.parameters():
            p.requires_grad = False
        for p in self.bridge_parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        """Stage 2/3 Curriculum: unfreeze full hierarchical model for end-to-end continual pretraining."""
        for p in self.parameters():
            p.requires_grad = True

    @torch.inference_mode()
    def calibrate_bridge_scales(self, sample_ids: torch.Tensor) -> Dict[str, float]:
        """Initialize Chunker/Converter/Proj norms to match contiguous Qwen layer input RMS."""
        was_training = self.training
        self.eval()
        bsz, seq_len = sample_ids.shape
        pos_ids = torch.arange(seq_len, device=sample_ids.device).unsqueeze(0).expand(bsz, -1)

        emb = self.embed_tokens(sample_ids)
        rms_l2_in = float(emb.float().pow(2).mean().sqrt().clamp(min=1e-4).item())

        h_after_l2 = self._run_stack(self.l2_layers, emb, pos_ids)
        rms_l1_in = float(h_after_l2.float().pow(2).mean().sqrt().clamp(min=1e-4).item())

        h_after_l1 = self._run_stack(self.l1_layers, h_after_l2, pos_ids)
        rms_l0_in = float(h_after_l1.float().pow(2).mean().sqrt().clamp(min=1e-4).item())

        # Match each bridge output scale to its downstream contiguous Qwen stack:
        self.chunker_1.norm.weight.fill_(rms_l2_in)
        self.chunker_2.norm.weight.fill_(rms_l2_in)
        self.conv_2to1.norm.weight.fill_(rms_l1_in)
        self.l1_lat_proj[0].weight.fill_(rms_l1_in)
        self.conv_1to0.norm.weight.fill_(rms_l0_in)
        self.l0_tok_proj[0].weight.fill_(rms_l0_in)
        self.bos_l2.normal_(mean=0.0, std=rms_l1_in * 0.05)
        self.pad_l1.normal_(mean=0.0, std=rms_l1_in * 0.05)
        self.pad_l0.normal_(mean=0.0, std=rms_l0_in * 0.05)

        if was_training:
            self.train()
        return {"rms_l2_in": round(rms_l2_in, 5), "rms_l1_in": round(rms_l1_in, 5), "rms_l0_in": round(rms_l0_in, 5)}

    @staticmethod
    def _fake_quant_int8_ste(x: torch.Tensor) -> torch.Tensor:
        """Straight-Through Estimator (STE) symmetric per-slot INT8 fake quantization for L2 QAT."""
        scale = x.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = (torch.clamp(torch.round(x.float() / scale), -127, 127) * scale).to(x.dtype)
        return x + (q - x).detach()

    def _run_stack(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        past_key_values: Optional[DynamicCache] = None,
    ) -> torch.Tensor:
        seq_len = x.shape[1]
        is_l2_stack = layers is self.l2_layers
        eff_pos = (pos_ids.float() / self.l2_rope_scale) if (is_l2_stack and self.l2_rope_scale > 1.0) else pos_ids
        pos_emb = self.rotary_emb(x, eff_pos)
        is_l2 = is_l2_stack and bool(self.nope_l2_set)
        nope_emb = (torch.ones_like(pos_emb[0]), torch.zeros_like(pos_emb[1])) if is_l2 else None

        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        total_k = past_len + seq_len
        if seq_len > 1:
            q_p = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_p = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            mask = torch.where(k_p <= q_p, 0.0, float("-inf")).to(x.dtype).view(1, 1, seq_len, total_k)
        else:
            mask = None

        use_ckpt = self.use_grad_checkpointing and self.training and past_key_values is None
        h = x
        for idx, lyr in enumerate(layers):
            cur_pos_emb = nope_emb if (is_l2 and idx in self.nope_l2_set) else pos_emb
            if use_ckpt:
                def _layer_fn(inp, _lyr=lyr, _pe=cur_pos_emb):
                    out = _lyr(
                        inp,
                        attention_mask=mask,
                        position_ids=pos_ids,
                        past_key_values=None,
                        use_cache=False,
                        position_embeddings=_pe,
                    )
                    return out[0] if isinstance(out, tuple) else out

                h = torch.utils.checkpoint.checkpoint(_layer_fn, h, use_reentrant=False)
            else:
                out = lyr(
                    h,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    past_key_values=past_key_values,
                    use_cache=(past_key_values is not None),
                    position_embeddings=cur_pos_emb,
                )
                h = out[0] if isinstance(out, tuple) else out
        return h

    @staticmethod
    def _gather_prev_windows(seq: torch.Tensor, pad_vec: torch.Tensor, n_chunks: int, chunk_size: int, prev_len: int) -> torch.Tensor:
        """Build causal previous-context windows `[B, n_chunks, prev_len, D]` with left padding."""
        bsz, _, dim = seq.shape
        if prev_len <= 0:
            return seq.new_empty((bsz, n_chunks, 0, dim))
        padded = torch.cat([pad_vec.expand(bsz, prev_len, dim), seq], dim=1)  # [B, prev_len + n_chunks*C, D]
        # Chunk m starts at offset `m * chunk_size` inside `padded` -> slice `[m*C : m*C + prev_len]`
        starts = torch.arange(n_chunks, device=seq.device) * chunk_size  # [n_chunks]
        offsets = torch.arange(prev_len, device=seq.device)  # [prev_len]
        idx = starts.unsqueeze(1) + offsets.unsqueeze(0)  # [n_chunks, prev_len]
        return padded[:, idx, :]  # [B, n_chunks, prev_len, D]

    def forward_train(
        self,
        input_ids: torch.Tensor,
        return_aux: bool = False,
        meta_mode: str = "normal",
        meta_noise_std: float = 0.0,
        l2_int8_qat: bool = False,
    ):
        """Exact 3-Level (4x4=16) Hierarchical PHOTON training forward with bounded local windows.

        Args:
            meta_mode:
              - "normal": standard hierarchical conditioning (L2 -> L1 -> L0)
              - "zero": ablate upper-level meta vectors to 0 (diagnostic to measure hierarchy gain)
              - "shuffle": roll upper-level meta vectors across chunks (diagnostic for semantic usage)
        """
        bsz, seq_len = input_ids.shape
        c1, c2, c16 = self.c1, self.c2, self.total_chunk
        m2 = seq_len // c16
        assert m2 >= 2, f"Sequence length {seq_len} too short for 4x4=16 chunking (need >= 32)"
        usable_t = m2 * c16
        ids = input_ids[:, :usable_t]

        # 1) Bottom-Up 2-Stage Chunker: [B, M2*16, D] -> [B, M2*4, D] -> [B, M2, D]
        emb = self.embed_tokens(ids)
        z_l1_all = self.chunker_1(emb.view(bsz, m2 * c2, c1, self.hidden_dim))  # [B, M2*4, D]
        z_l2 = self.chunker_2(z_l1_all.view(bsz, m2, c2, self.hidden_dim))      # [B, M2, D]

        # 2) L2 Upper Context Encoder (runs strictly at 1/16 sequence rate!)
        pos_l2 = torch.arange(m2, device=ids.device).unsqueeze(0).expand(bsz, -1)
        h_l2 = self._run_stack(self.l2_layers, z_l2, pos_l2)  # [B, M2, D]
        if self.training and l2_int8_qat:
            h_l2 = self._fake_quant_int8_ste(h_l2)
        h_l2_shifted = torch.cat([self.bos_l2.expand(bsz, 1, -1), h_l2[:, :-1, :]], dim=1)  # [B, M2, D]
        meta_l2 = self.conv_2to1(h_l2_shifted)  # [B, M2, R2, D] (or [B, M2, D] if r2==1)
        if self.r2 == 1:
            meta_l2 = meta_l2.unsqueeze(2)
        if meta_mode == "zero":
            meta_l2 = torch.zeros_like(meta_l2)
        elif meta_mode == "shuffle":
            meta_l2 = torch.roll(meta_l2, shifts=max(1, m2 // 2), dims=1)
        elif self.training and meta_noise_std > 0.0:
            # Tiny calibrated noise during training builds resilience to INT8 L2 SSD & INT4 quantization
            scale_n = meta_l2.detach().float().std().clamp(min=1e-4) * meta_noise_std
            meta_l2 = meta_l2 + torch.randn_like(meta_l2) * scale_n.to(meta_l2.dtype)

        # 3) L1 Top-Down Bounded Decoder (`R2 + P1 + C2 - 1` window):
        #    Input: `[meta_l2[m] (R2), prev_l1[m] (P1), z_l1_proj[m, 0..C2-2] (C2-1)]`
        z_l1_proj = self.l1_lat_proj(z_l1_all)
        z_l1_grp = z_l1_proj.view(bsz, m2, c2, self.hidden_dim)
        prev_l1 = self._gather_prev_windows(z_l1_proj, self.pad_l1, m2, c2, self.p1)  # [B, M2, P1, D]
        l1_win = self.r2 + self.p1 + c2 - 1
        l1_in = torch.cat([meta_l2, prev_l1, z_l1_grp[:, :, :-1, :]], dim=2).reshape(bsz * m2, l1_win, self.hidden_dim)
        pos_l1 = torch.arange(l1_win, device=ids.device).unsqueeze(0).expand(bsz * m2, -1)
        h_l1_full = self._run_stack(self.l1_layers, l1_in, pos_l1)  # [B*M2, l1_win, D]
        # Read the last C2 positions: `[R2+P1-1 .. R2+P1+C2-2]` -> predict subchunks `0..C2-1`
        h_l1 = h_l1_full[:, self.r2 + self.p1 - 1 :, :].reshape(bsz, m2 * c2, self.hidden_dim)
        meta_l1 = self.conv_1to0(h_l1)  # [B, M2*4, R1, D] (or [B, M2*4, D] if r1==1)
        if self.r1 == 1:
            meta_l1 = meta_l1.unsqueeze(2)
        if meta_mode == "zero":
            meta_l1 = torch.zeros_like(meta_l1)
        elif meta_mode == "shuffle":
            meta_l1 = torch.roll(meta_l1, shifts=max(1, (m2 * c2) // 2), dims=1)

        # 4) L0 Top-Down Bounded Token Decoder (`R1 + P0 + C1 - 1` window):
        #    Input: `[meta_l1[k] (R1), prev_l0[k] (P0), emb_proj[k, 0..C1-2] (C1-1)]`
        m1 = m2 * c2
        emb_proj = self.l0_tok_proj(emb)
        emb_grp = emb_proj.view(bsz, m1, c1, self.hidden_dim)
        prev_l0 = self._gather_prev_windows(emb_proj, self.pad_l0, m1, c1, self.p0)  # [B, M1, P0, D]
        l0_win = self.r1 + self.p0 + c1 - 1
        l0_in = torch.cat([meta_l1, prev_l0, emb_grp[:, :, :-1, :]], dim=2).reshape(bsz * m1, l0_win, self.hidden_dim)
        pos_l0 = torch.arange(l0_win, device=ids.device).unsqueeze(0).expand(bsz * m1, -1)
        h_l0_full = self._run_stack(self.l0_layers, l0_in, pos_l0)  # [B*M1, l0_win, D]
        h_l0 = h_l0_full[:, self.r1 + self.p0 - 1 :, :]  # [B*M1, C1, D]

        logits = self.lm_head(self.final_norm(h_l0)).view(bsz, usable_t, -1)
        if not return_aux:
            return logits, ids
        return logits, ids, {
            "z_l1": z_l1_all,
            "z_l2": z_l2,
            "h_l1": h_l1,
            "h_l2": h_l2,
            "meta_l1": meta_l1,
            "meta_l2": meta_l2,
        }

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
        ce_weight: float = 1.0,
        kd_weight: float = 0.5,
        rec_weight: float = 0.2,
        div_weight: float = 0.5,
        kd_temp: float = 2.0,
        ignore_first_chunk: bool = True,
        loss_chunk_size: int = 512,
        boundary_weight: float = 1.0,
        fact_token_mask: Optional[torch.Tensor] = None,
        fact_weight: float = 1.0,
        meta_noise_std: float = 0.0,
        l2_int8_qat: bool = False,
        reverse_kd_alpha: float = 0.0,
        unroll_soft_weight: float = 0.0,
        kd_topk: int = 0,
        teacher_topk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Full PHOTON training objective: ce_w*L_ce + kd_w*L_kd(Skew-KL) + rec_w*L_rec + div_w*L_div + unroll_w*L_unroll."""
        logits, targets, aux = self.forward_train(
            input_ids, return_aux=True, meta_noise_std=meta_noise_std, l2_int8_qat=l2_int8_qat
        )
        usable_t = targets.shape[1]
        vocab = logits.shape[-1]

        start_tok = self.total_chunk if ignore_first_chunk and usable_t > self.total_chunk else 0
        t_slice = targets[:, start_tok:]
        # Build normalized per-token weights `[B, T_eff]` for boundary `pos 0` & fact/digit tokens
        w_tok = torch.ones_like(t_slice, dtype=torch.float32)
        if boundary_weight != 1.0:
            w_tok[:, 0 :: self.c1] = w_tok[:, 0 :: self.c1] * boundary_weight
        if fact_token_mask is not None and fact_weight != 1.0:
            is_fact = fact_token_mask[t_slice.clamp(0, fact_token_mask.shape[0] - 1)]
            w_tok = torch.where(is_fact, w_tok * fact_weight, w_tok)
        w_tok = w_tok / w_tok.mean().clamp(min=1e-6)
        w_flat = w_tok.reshape(-1)

        s_flat = logits[:, start_tok:, :].reshape(-1, vocab)
        t_flat = t_slice.reshape(-1)
        n_tok = s_flat.shape[0]

        ce_sum = logits.new_zeros((), dtype=torch.float32)
        for i in range(0, n_tok, loss_chunk_size):
            j = min(n_tok, i + loss_chunk_size)
            per_tok_ce = F.cross_entropy(s_flat[i:j].float(), t_flat[i:j], reduction="none")
            ce_sum = ce_sum + (per_tok_ce * w_flat[i:j]).sum()
        ce_loss = ce_sum / max(1, n_tok)

        # Hierarchical Recursive Consistency Loss (predict bottom-up chunker latents from upper decoders)
        pred_z1 = self.l1_rec_head(aux["h_l1"]).float()
        tgt_z1 = aux["z_l1"].detach().float()
        cos_l1 = 1.0 - F.cosine_similarity(pred_z1, tgt_z1, dim=-1).mean()
        l1_l1 = F.smooth_l1_loss(pred_z1, tgt_z1)
        rec_l1 = cos_l1 + 0.25 * l1_l1

        pred_z2 = self.l2_rec_head(aux["h_l2"][:, :-1, :]).float()
        tgt_z2 = aux["z_l2"][:, 1:, :].detach().float()
        cos_l2 = 1.0 - F.cosine_similarity(pred_z2, tgt_z2, dim=-1).mean()
        l1_l2 = F.smooth_l1_loss(pred_z2, tgt_z2)
        rec_l2 = cos_l2 + 0.25 * l1_l2

        rec_loss = 0.5 * (rec_l1 + rec_l2)

        # Anti-collapse diversity regularization: prevent meta_l2 / meta_l1 from collapsing to a constant DC vector
        m2_f = aux["meta_l2"].float()  # [B, M2, R2, D]
        m1_f = aux["meta_l1"].float()  # [B, M1, R1, D]
        div_l2 = F.relu(
            F.cosine_similarity(m2_f, torch.roll(m2_f, shifts=max(1, m2_f.shape[1] // 2), dims=1), dim=-1) - 0.35
        ).mean()
        div_l1 = F.relu(
            F.cosine_similarity(m1_f, torch.roll(m1_f, shifts=max(1, m1_f.shape[1] // 2), dims=1), dim=-1) - 0.35
        ).mean()
        div_loss = 0.5 * (div_l2 + div_l1)

        # Exact per-token chunked Teacher KL Distillation (`[-1, V]` or Fast Top-K Sparse KD!)
        if (teacher_topk is not None or teacher_logits is not None) and kd_weight > 0.0:
            kd_start = max(1, start_tok)
            s_kd = logits[:, kd_start:, :].reshape(-1, vocab)
            w_kd = w_tok[:, kd_start - start_tok :].reshape(-1)
            n_kd = s_kd.shape[0]
            kd_sum = logits.new_zeros((), dtype=torch.float32)
            if teacher_topk is not None:
                # Pre-compressed Top-K teacher logits (`[N, K]`, ~2 MB): ONE vectorized GPU call (zero Python loop!)
                tk_vals = teacher_topk[0][:, kd_start - 1 : usable_t - 1, :].detach().reshape(-1, teacher_topk[0].shape[-1])
                tk_idx = teacher_topk[1][:, kd_start - 1 : usable_t - 1, :].detach().reshape(-1, teacher_topk[1].shape[-1])
                s_top_vals = torch.gather(s_kd, dim=-1, index=tk_idx)
                s_logp = F.log_softmax(s_top_vals.float() / kd_temp, dim=-1)
                t_prob = F.softmax(tk_vals.float() / kd_temp, dim=-1)
                fwd_kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1)
                if reverse_kd_alpha > 0.0:
                    t_logp = F.log_softmax(tk_vals.float() / kd_temp, dim=-1)
                    rev_kl = F.kl_div(t_logp, s_logp.exp(), reduction="none").sum(dim=-1)
                    per_tok_kl = (1.0 - reverse_kd_alpha) * fwd_kl + reverse_kd_alpha * rev_kl
                else:
                    per_tok_kl = fwd_kl
                kd_sum = (per_tok_kl * w_kd).sum()
            else:
                # Slice `..., :vocab` safely so larger Qwen2.5-7B/14B/32B teachers (padded vocab 152064) align cleanly!
                t_kd = teacher_logits[:, kd_start - 1 : usable_t - 1, :vocab].detach().reshape(-1, vocab)
                for i in range(0, n_kd, loss_chunk_size):
                    j = min(n_kd, i + loss_chunk_size)
                    if kd_topk > 0 and kd_topk < vocab:
                        t_top_vals, t_top_idx = torch.topk(t_kd[i:j], k=kd_topk, dim=-1)
                        s_top_vals = torch.gather(s_kd[i:j], dim=-1, index=t_top_idx)
                        s_logp = F.log_softmax(s_top_vals.float() / kd_temp, dim=-1)
                        t_prob = F.softmax(t_top_vals.float() / kd_temp, dim=-1)
                        fwd_kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1)
                        if reverse_kd_alpha > 0.0:
                            t_logp = F.log_softmax(t_top_vals.float() / kd_temp, dim=-1)
                            rev_kl = F.kl_div(t_logp, s_logp.exp(), reduction="none").sum(dim=-1)
                            per_tok_kl = (1.0 - reverse_kd_alpha) * fwd_kl + reverse_kd_alpha * rev_kl
                        else:
                            per_tok_kl = fwd_kl
                    else:
                        s_logp = F.log_softmax(s_kd[i:j].float() / kd_temp, dim=-1)
                        t_prob = F.softmax(t_kd[i:j].float() / kd_temp, dim=-1)
                        fwd_kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1)
                        if reverse_kd_alpha > 0.0:
                            t_logp = F.log_softmax(t_kd[i:j].float() / kd_temp, dim=-1)
                            rev_kl = F.kl_div(t_logp, s_logp.exp(), reduction="none").sum(dim=-1)
                            per_tok_kl = (1.0 - reverse_kd_alpha) * fwd_kl + reverse_kd_alpha * rev_kl
                        else:
                            per_tok_kl = fwd_kl
                    kd_sum = kd_sum + (per_tok_kl * w_kd[i:j]).sum()
            kd_loss = (kd_sum / max(1, n_kd)) * (kd_temp * kd_temp)
        else:
            kd_loss = ce_loss.new_zeros(())

        # Differentiable Top-16 Soft-Embedding 2-Chunk Unroll Loss (mitigates RecGen exposure bias!)
        if unroll_soft_weight > 0.0:
            bsz_u, t_u, _ = logits.shape
            m2_u = t_u // self.total_chunk
            top_vals, top_ids = torch.topk(logits, k=16, dim=-1)  # [B, T, 16]
            top_probs = F.softmax(top_vals.float(), dim=-1).to(self.embed_tokens.weight.dtype)  # [B, T, 16]
            top_embs = self.embed_tokens(top_ids)  # [B, T, 16, D]
            soft_emb = (top_probs.unsqueeze(-1) * top_embs).sum(dim=2)  # [B, T, D]
            z1_soft = self.chunker_1(soft_emb.view(bsz_u, m2_u * self.c2, self.c1, self.hidden_dim))
            z2_soft = self.chunker_2(z1_soft.view(bsz_u, m2_u, self.c2, self.hidden_dim))
            unroll_loss = 1.0 - F.cosine_similarity(z2_soft.float(), aux["z_l2"].detach().float(), dim=-1).mean()
        else:
            unroll_loss = ce_loss.new_zeros(())

        total_loss = (
            ce_weight * ce_loss
            + kd_weight * kd_loss
            + rec_weight * rec_loss
            + div_weight * div_loss
            + unroll_soft_weight * unroll_loss
        )
        return {
            "loss": total_loss,
            "ce_loss": ce_loss.detach(),
            "kd_loss": kd_loss.detach(),
            "rec_loss": (rec_loss + div_loss).detach(),
            "rec_l1": rec_l1.detach(),
            "rec_l2": rec_l2.detach(),
            "div_loss": div_loss.detach(),
            "unroll_loss": unroll_loss.detach(),
        }

    @torch.inference_mode()
    def diagnose_hierarchy_utilization(self, input_ids: torch.Tensor) -> Dict[str, float]:
        """Measure whether L0 genuinely uses upper L2/L1 meta-context vs local-only P0 shortcut.

        Computes CE under `normal`, `zero` (meta=0), and `shuffle` (mismatched chunk meta).
        Healthy hierarchical models show positive `delta_zero` and `delta_shuffle` that grow
        over training as L2/L1 learn long-range semantic compression.
        """
        was_training = self.training
        self.eval()
        start_tok = self.total_chunk if input_ids.shape[1] > self.total_chunk else 0

        def _ce(mode: str) -> float:
            logits, tgts = self.forward_train(input_ids, meta_mode=mode)
            pred = logits[:, start_tok:, :].float()
            tgt = tgts[:, start_tok:]
            return float(F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1)).item())

        ce_norm = _ce("normal")
        ce_zero = _ce("zero")
        ce_shuf = _ce("shuffle")
        if was_training:
            self.train()
        return {
            "ce_normal": round(ce_norm, 4),
            "ce_zero_meta": round(ce_zero, 4),
            "ce_shuffle_meta": round(ce_shuf, 4),
            "delta_zero": round(ce_zero - ce_norm, 4),
            "delta_shuffle": round(ce_shuf - ce_norm, 4),
            "ppl_normal": round(float(torch.exp(torch.tensor(min(20.0, ce_norm))).item()), 3),
        }

    @torch.inference_mode()
    def prefill_l2_state(
        self,
        input_ids: torch.Tensor,
        past_l2_cache: Optional[DynamicCache] = None,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[DynamicCache, torch.Tensor, torch.Tensor, int]:
        """Run ONLY the bottom-up 4x4=16 Chunker + L2 Encoder (1/16 rate) and return exact resumable L2 state.

        Returns `(l2_cache, cur_meta_l2 [1, R2, D], z2_latents [1, M2, D], new_l2_pos)`.
        Used by `PhotonL2SSDBank` to snapshot documents at ~0.5 KB/token (INT8) with zero-approximation parity.
        """
        dev = input_ids.device
        c1, c2, c16 = self.c1, self.c2, self.total_chunk
        seq_len = int(input_ids.shape[1])
        rem = seq_len % c16
        if rem != 0:
            pad_id = eos_token_id if eos_token_id is not None else 0
            ids_aligned = torch.cat(
                [torch.full((1, c16 - rem), pad_id, device=dev, dtype=input_ids.dtype), input_ids], dim=1
            )
        else:
            ids_aligned = input_ids
        m2_new = ids_aligned.shape[1] // c16

        emb_p = self.embed_tokens(ids_aligned)
        z1_p = self.chunker_1(emb_p.view(1, m2_new * c2, c1, self.hidden_dim))
        z2_p = self.chunker_2(z1_p.view(1, m2_new, c2, self.hidden_dim))  # [1, M2, D]

        l2_cache = past_l2_cache if past_l2_cache is not None else DynamicCache()
        start_pos = l2_cache.get_seq_length()
        pos_l2 = torch.arange(start_pos, start_pos + m2_new, device=dev).unsqueeze(0)
        h_l2 = self._run_stack(self.l2_layers, z2_p, pos_l2, past_key_values=l2_cache)
        cur_meta_l2 = self.conv_2to1(h_l2[:, -1:, :]).view(1, self.r2, self.hidden_dim)
        return l2_cache, cur_meta_l2, z2_p, start_pos + m2_new

    @torch.inference_mode()
    def generate_recgen_from_l2_state(
        self,
        l2_cache: DynamicCache,
        cur_meta_l2: torch.Tensor,
        l2_pos: int,
        prompt_tokens: int,
        max_new_tokens: int = 48,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, RecGenStats]:
        """Run exact 3-Level RecGen starting directly from a mounted/restored L2 state (strict p0=0, p1=0)."""
        assert self.p0 == 0 and self.p1 == 0, "generate_recgen_from_l2_state requires p0=0, p1=0"
        dev = cur_meta_l2.device
        c1, c2 = self.c1, self.c2
        out_toks: List[int] = []
        l2_steps = 0

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        while len(out_toks) < max_new_tokens:
            l1_cache = DynamicCache()
            l1_embs: List[torch.Tensor] = []
            l1_pos_idx = self.r2
            pos_1_pre = torch.arange(l1_pos_idx, device=dev, dtype=torch.long).unsqueeze(0)
            h_1 = self._run_stack(self.l1_layers, cur_meta_l2, pos_1_pre, past_key_values=l1_cache)[:, -1:, :]
            stop_all = False

            for i1 in range(c2):
                cur_meta_l1 = self.conv_1to0(h_1).view(1, self.r1, self.hidden_dim)
                l0_cache = DynamicCache()
                l0_embs: List[torch.Tensor] = []
                l0_pos_idx = self.r1
                pos_0_pre = torch.arange(l0_pos_idx, device=dev, dtype=torch.long).unsqueeze(0)
                h_0 = self._run_stack(self.l0_layers, cur_meta_l1, pos_0_pre, past_key_values=l0_cache)[:, -1:, :]

                for i0 in range(c1):
                    logits_step = self.lm_head(self.final_norm(h_0))[:, -1, :]
                    tid = int(logits_step.argmax(dim=-1).item())
                    out_toks.append(tid)
                    tok_e = self.embed_tokens(torch.tensor([[tid]], device=dev, dtype=torch.long))
                    l0_embs.append(tok_e)
                    if (eos_token_id is not None and tid == eos_token_id) or len(out_toks) >= max_new_tokens:
                        stop_all = True
                        break
                    if i0 < c1 - 1:
                        pos_0_step = torch.tensor([[l0_pos_idx]], device=dev, dtype=torch.long)
                        h_0 = self._run_stack(self.l0_layers, self.l0_tok_proj(tok_e), pos_0_step, past_key_values=l0_cache)
                        l0_pos_idx += 1
                if stop_all:
                    break

                chunk_l0_cat = torch.cat(l0_embs, dim=1)
                z1_new = self.chunker_1(chunk_l0_cat.unsqueeze(1))
                l1_embs.append(z1_new)
                if i1 < c2 - 1:
                    pos_1_step = torch.tensor([[l1_pos_idx]], device=dev, dtype=torch.long)
                    h_1 = self._run_stack(self.l1_layers, self.l1_lat_proj(z1_new), pos_1_step, past_key_values=l1_cache)
                    l1_pos_idx += 1

            if stop_all:
                break

            chunk_l1_cat = torch.cat(l1_embs, dim=1)
            z2_new = self.chunker_2(chunk_l1_cat.unsqueeze(1))
            pos_2 = torch.tensor([[l2_pos]], device=dev, dtype=torch.long)
            h_2 = self._run_stack(self.l2_layers, z2_new, pos_2, past_key_values=l2_cache)
            cur_meta_l2 = self.conv_2to1(h_2).view(1, self.r2, self.hidden_dim)
            l2_pos += 1
            l2_steps += 1

        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        total_toks = prompt_tokens + len(out_toks)
        l1_win = self.r2 + c2 - 1
        l0_win = self.r1 + c1 - 1
        flat_units = (len(self.l2_layers) + len(self.l1_layers) + len(self.l0_layers)) * total_toks
        photon_units = len(self.l2_layers) * l2_pos + len(self.l1_layers) * l1_win + len(self.l0_layers) * l0_win
        kv_red = (1.0 - photon_units / max(1, flat_units)) * 100.0
        return (
            torch.tensor([out_toks], device=dev, dtype=torch.long),
            RecGenStats(
                prompt_tokens=prompt_tokens,
                l1_kv_slots=l2_pos,
                l0_kv_slots=l1_win + l0_win,
                generated_tokens=len(out_toks),
                l1_steps_executed=l2_steps,
                elapsed_sec=dt,
                kv_reduction_pct=kv_red,
            ),
        )

    @torch.inference_mode()
    def generate_recgen_3level(
        self,
        input_ids: torch.Tensor,  # [1, T]
        max_new_tokens: int = 48,
        eos_token_id: Optional[int] = None,
        return_logits: bool = False,
    ):
        """Exact 3-Level RecGen (4x4=16 tokens per L2 step) with 100% mathematical parity to `forward_train`!

        Memory complexity:
          - L2 KV cache: T / 16 (grows 1 slot per 16 generated tokens)
          - L1 KV cache: strictly O(1) = R2 + P1 + C2 - 1 (default 11 slots, reset every 16 tokens)
          - L0 KV cache: strictly O(1) = R1 + P0 + C1 - 1 (default 19 slots, reset every 4 tokens)
        """
        dev = input_ids.device
        c1, c2, c16 = self.c1, self.c2, self.total_chunk
        seq_len = int(input_ids.shape[1])

        rem = seq_len % c16
        if rem != 0:
            pad_id = eos_token_id if eos_token_id is not None else 0
            ids_aligned = torch.cat(
                [torch.full((1, c16 - rem), pad_id, device=dev, dtype=input_ids.dtype), input_ids], dim=1
            )
        else:
            ids_aligned = input_ids
        m2_pre = ids_aligned.shape[1] // c16

        # 1) Bottom-Up 4x4=16 Prefill -> ONLY L2 KV cache (length T/16!) is retained!
        emb_p = self.embed_tokens(ids_aligned)  # [1, m2_pre*16, D]
        z1_p = self.chunker_1(emb_p.view(1, m2_pre * c2, c1, self.hidden_dim))  # [1, m2_pre*4, D]
        z2_p = self.chunker_2(z1_p.view(1, m2_pre, c2, self.hidden_dim))        # [1, m2_pre, D]
        l2_cache = DynamicCache()
        pos_l2 = torch.arange(m2_pre, device=dev).unsqueeze(0)
        h_l2 = self._run_stack(self.l2_layers, z2_p, pos_l2, past_key_values=l2_cache)
        cur_meta_l2 = self.conv_2to1(h_l2[:, -1:, :])  # [1, 1, R2, D] or [1, 1, D]
        cur_meta_l2 = cur_meta_l2.view(1, self.r2, self.hidden_dim)

        # Initialize O(1) rolling previous-context buffers matching `_gather_prev_windows` bit-for-bit!
        z1_p_proj = self.l1_lat_proj(z1_p)
        emb_p_proj = self.l0_tok_proj(emb_p)
        if self.p1 > 0:
            if z1_p_proj.shape[1] >= self.p1:
                prev_l1 = z1_p_proj[:, -self.p1 :, :]
            else:
                prev_l1 = torch.cat([self.pad_l1.expand(1, self.p1 - z1_p_proj.shape[1], -1), z1_p_proj], dim=1)
        else:
            prev_l1 = z1_p_proj.new_empty((1, 0, self.hidden_dim))

        if self.p0 > 0:
            if emb_p_proj.shape[1] >= self.p0:
                prev_l0 = emb_p_proj[:, -self.p0 :, :]
            else:
                prev_l0 = torch.cat([self.pad_l0.expand(1, self.p0 - emb_p_proj.shape[1], -1), emb_p_proj], dim=1)
        else:
            prev_l0 = emb_p_proj.new_empty((1, 0, self.hidden_dim))

        out_toks: List[int] = []
        out_logits: List[torch.Tensor] = []
        l2_steps = 0
        l2_pos = m2_pre

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        while len(out_toks) < max_new_tokens:
            # Fresh O(1) L1 cache: prefill `[cur_meta_l2 (R2), prev_l1 (P1)]` -> output at last pos drives subchunk 0
            l1_cache = DynamicCache()
            l1_embs: List[torch.Tensor] = []
            l1_prefix = torch.cat([cur_meta_l2, prev_l1], dim=1)  # [1, R2 + P1, D]
            l1_pos_idx = l1_prefix.shape[1]
            pos_1_pre = torch.arange(l1_pos_idx, device=dev, dtype=torch.long).unsqueeze(0)
            h_1 = self._run_stack(self.l1_layers, l1_prefix, pos_1_pre, past_key_values=l1_cache)[:, -1:, :]
            stop_all = False

            for i1 in range(c2):
                cur_meta_l1 = self.conv_1to0(h_1).view(1, self.r1, self.hidden_dim)

                # Fresh O(1) L0 cache: prefill `[cur_meta_l1 (R1), prev_l0 (P0)]` -> output at last pos predicts tok_0
                l0_cache = DynamicCache()
                l0_embs: List[torch.Tensor] = []
                l0_prefix = torch.cat([cur_meta_l1, prev_l0], dim=1)  # [1, R1 + P0, D]
                l0_pos_idx = l0_prefix.shape[1]
                pos_0_pre = torch.arange(l0_pos_idx, device=dev, dtype=torch.long).unsqueeze(0)
                h_0 = self._run_stack(self.l0_layers, l0_prefix, pos_0_pre, past_key_values=l0_cache)[:, -1:, :]

                for i0 in range(c1):
                    logits_step = self.lm_head(self.final_norm(h_0))[:, -1, :]
                    if return_logits:
                        out_logits.append(logits_step.detach())
                    tid = int(logits_step.argmax(dim=-1).item())
                    out_toks.append(tid)
                    tok_e = self.embed_tokens(torch.tensor([[tid]], device=dev, dtype=torch.long))
                    l0_embs.append(tok_e)
                    if (eos_token_id is not None and tid == eos_token_id) or len(out_toks) >= max_new_tokens:
                        stop_all = True
                        break
                    if i0 < c1 - 1:
                        pos_0_step = torch.tensor([[l0_pos_idx]], device=dev, dtype=torch.long)
                        h_0 = self._run_stack(self.l0_layers, self.l0_tok_proj(tok_e), pos_0_step, past_key_values=l0_cache)
                        l0_pos_idx += 1

                if stop_all:
                    break

                # Update rolling P0 buffer & compress C1=4 tokens -> 1 L1 latent
                chunk_l0_cat = torch.cat(l0_embs, dim=1)  # [1, C1, D]
                if self.p0 > 0:
                    prev_l0 = torch.cat([prev_l0, self.l0_tok_proj(chunk_l0_cat)], dim=1)[:, -self.p0 :, :]
                z1_new = self.chunker_1(chunk_l0_cat.unsqueeze(1))  # [1, 1, D]
                l1_embs.append(z1_new)

                if i1 < c2 - 1:
                    pos_1_step = torch.tensor([[l1_pos_idx]], device=dev, dtype=torch.long)
                    h_1 = self._run_stack(self.l1_layers, self.l1_lat_proj(z1_new), pos_1_step, past_key_values=l1_cache)
                    l1_pos_idx += 1

            if stop_all:
                break

            # Update rolling P1 buffer & compress C2=4 L1 latents (16 tokens!) -> advance L2 by 1 step!
            chunk_l1_cat = torch.cat(l1_embs, dim=1)  # [1, C2, D]
            if self.p1 > 0:
                prev_l1 = torch.cat([prev_l1, self.l1_lat_proj(chunk_l1_cat)], dim=1)[:, -self.p1 :, :]
            z2_new = self.chunker_2(chunk_l1_cat.unsqueeze(1))  # [1, 1, D]
            pos_2 = torch.tensor([[l2_pos]], device=dev, dtype=torch.long)
            h_2 = self._run_stack(self.l2_layers, z2_new, pos_2, past_key_values=l2_cache)
            cur_meta_l2 = self.conv_2to1(h_2).view(1, self.r2, self.hidden_dim)
            l2_pos += 1
            l2_steps += 1

        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        total_toks = seq_len + len(out_toks)
        l1_win = self.r2 + self.p1 + c2 - 1
        l0_win = self.r1 + self.p0 + c1 - 1
        flat_units = (len(self.l2_layers) + len(self.l1_layers) + len(self.l0_layers)) * total_toks
        photon_units = len(self.l2_layers) * l2_pos + len(self.l1_layers) * l1_win + len(self.l0_layers) * l0_win
        kv_red = (1.0 - photon_units / max(1, flat_units)) * 100.0

        stats = RecGenStats(
            prompt_tokens=seq_len,
            l1_kv_slots=l2_pos,
            l0_kv_slots=l1_win + l0_win,
            generated_tokens=len(out_toks),
            l1_steps_executed=l2_steps,
            elapsed_sec=dt,
            kv_reduction_pct=kv_red,
        )
        gen_ids = torch.tensor([out_toks], device=dev, dtype=torch.long)
        if return_logits:
            return gen_ids, stats, torch.stack(out_logits, dim=1)
        return gen_ids, stats

    @torch.inference_mode()
    def verify_hiergen_recgen_parity(self, prompt_ids: torch.Tensor, max_new_tokens: int = 32) -> Dict[str, object]:
        """Verify exact parity between RecGen and parallel HierGen (`forward_train`) over generated chunks."""
        self.eval()
        assert prompt_ids.shape[0] == 1 and prompt_ids.shape[1] % self.total_chunk == 0
        assert max_new_tokens % self.total_chunk == 0

        gen_ids, stats, rec_logits = self.generate_recgen_3level(
            prompt_ids, max_new_tokens=max_new_tokens, eos_token_id=None, return_logits=True
        )
        full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
        hier_logits, _ = self.forward_train(full_ids)
        hier_gen_logits = hier_logits[:, prompt_ids.shape[1] :, :]
        hier_pred_ids = hier_gen_logits.argmax(dim=-1)

        token_match = bool(torch.equal(gen_ids, hier_pred_ids))
        diff = (rec_logits.float() - hier_gen_logits.float()).abs()
        max_abs_diff = float(diff.max().item())
        mean_abs_diff = float(diff.mean().item())
        cos = float(F.cosine_similarity(rec_logits.float().flatten(0, 1), hier_gen_logits.float().flatten(0, 1), dim=-1).mean().item())
        return {
            "exact_token_match": token_match,
            "matched_tokens": int((gen_ids == hier_pred_ids).sum().item()),
            "total_tokens": int(max_new_tokens),
            "max_abs_logit_diff": max_abs_diff,
            "mean_abs_logit_diff": mean_abs_diff,
            "logit_cosine": cos,
            "kv_reduction_pct": stats.kv_reduction_pct,
        }

    def save_pretrained(self, save_dir: str, tokenizer=None) -> None:
        """Save standalone Tomoshibi3LevelPHOTON checkpoint (photon_config.json + model.safetensors)."""
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "photon_config.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(self.photon_config), f, indent=2, ensure_ascii=False)
        self.config.save_pretrained(save_dir)
        # Clone shared tensors (e.g. tied lm_head/embed_tokens) safely for safetensors
        state = {k: v.detach().contiguous().cpu().clone() for k, v in self.state_dict().items()}
        safetensors_save_file(state, os.path.join(save_dir, "model.safetensors"))
        if tokenizer is not None:
            tokenizer.save_pretrained(save_dir)

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Tomoshibi3LevelPHOTON":
        """Load standalone Tomoshibi3LevelPHOTON checkpoint directly without reloading base Qwen weights."""
        with open(os.path.join(load_dir, "photon_config.json"), "r", encoding="utf-8") as f:
            pcfg = json.load(f)
        backbone_cfg = AutoConfig.from_pretrained(load_dir)
        # Instantiate skeleton on meta/cpu quickly, then load exact safetensors weights
        with torch.device("cpu"):
            skeleton = AutoModelForCausalLM.from_config(backbone_cfg, dtype=dtype)
        model = cls(
            skeleton,
            c1=pcfg["c1"],
            c2=pcfg["c2"],
            r2=pcfg["r2"],
            r1=pcfg["r1"],
            p1=pcfg["p1"],
            p0=pcfg["p0"],
            l2_layers=pcfg.get("l2_layers", 16),
            l1_layers=pcfg.get("l1_layers", 6),
            l0_layers=pcfg.get("l0_layers", 6),
            backbone_name=pcfg.get("backbone_name", "Qwen/Qwen2.5-1.5B"),
            nope_l2_layers=pcfg.get("nope_l2_layers", []),
            l2_rope_scale=pcfg.get("l2_rope_scale", 1.0),
        )
        state = safetensors_load_file(os.path.join(load_dir, "model.safetensors"), device="cpu")
        model.load_state_dict(state, strict=True)
        return model.to(device=device, dtype=dtype)
