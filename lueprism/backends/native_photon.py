"""Native PHOTON Inference Engine (arXiv:2512.20687: HierGen & RecGen).

Provides both:
- `eager` mode (dynamic torch.cat KV cache) as a realistic PyTorch baseline
- `engine` mode (Static Hierarchical KV + Triton Fused ContextConverter + CUDA Graphs)
so speedups on Colab A100 can be measured apples-to-apples on identical weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from lueprism.core.kv_cache import NativeHierarchicalKVCache, NativeKVConfig
from lueprism.kernels import HAS_TRITON
from lueprism.kernels.fused_context_converter import FusedContextConverter, fused_rmsnorm
from lueprism.kernels.paged_kv_write import paged_kv_write_1step
from lueprism.kernels.hierarchical_flash_decode import hierarchical_flash_decode


@dataclass
class NativePhotonConfig:
    vocab_size: int = 32000
    d_model: int = 1024
    num_top_layers: int = 12
    num_bottom_layers: int = 4
    num_heads: int = 16
    num_kv_heads: int = 4
    chunk_size: int = 4  # C tokens per top-level latent step
    max_top_len: int = 2048  # corresponds to 8,192 raw tokens when chunk_size=4
    ffn_mult: float = 2.667
    dtype: torch.dtype = torch.bfloat16


class GQAStaticBlock(nn.Module):
    """Transformer block supporting both Eager dynamic KV and Static in-place KV."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, ffn_mult: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.n_rep = num_heads // num_kv_heads

        self.norm1_w = nn.Parameter(torch.ones(d_model))
        self.norm2_w = nn.Parameter(torch.ones(d_model))

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

        hidden = int(d_model * ffn_mult)
        hidden = ((hidden + 63) // 64) * 64
        self.gate_up = nn.Linear(d_model, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq, hd = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq, hd)
            .reshape(bsz, n_kv * self.n_rep, seq, hd)
        )

    def forward_eager(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_causal: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq, _ = x.shape
        h = fused_rmsnorm(x, self.norm1_w)
        q = self.q_proj(h).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        k_rep = self._repeat_kv(k)
        v_rep = self._repeat_kv(v)
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, is_causal=(is_causal and seq > 1)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, self.d_model)
        x = x + self.o_proj(attn_out)

        h2 = fused_rmsnorm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(gate) * up)
        return x, new_kv

    def forward_static(
        self,
        x: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_idx: int,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-allocation forward pass writing directly into static KV buffer."""
        bsz, seq, _ = x.shape
        h = fused_rmsnorm(x, self.norm1_w)
        q = self.q_proj(h).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k_buf[:, :, pos_idx : pos_idx + seq, :].copy_(k)
        v_buf[:, :, pos_idx : pos_idx + seq, :].copy_(v)

        k_rep = self._repeat_kv(k_buf)
        v_rep = self._repeat_kv(v_buf)
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, self.d_model)
        x = x + self.o_proj(attn_out)

        h2 = fused_rmsnorm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(gate) * up)
        return x

    def forward_static_1step_gpu_pos(
        self,
        x: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        pos_tensor: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """1-step forward writing into static KV via GPU scalar `pos_tensor` (100% Graph safe)."""
        bsz, seq, _ = x.shape
        h = fused_rmsnorm(x, self.norm1_w)
        q = self.q_proj(h).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        paged_kv_write_1step(k_buf, v_buf, k, v, pos_tensor)

        attn_out = hierarchical_flash_decode(
            q, k_buf, v_buf, pos_tensor, fallback_attn_mask=attn_mask
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, self.d_model)
        x = x + self.o_proj(attn_out)

        h2 = fused_rmsnorm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(gate) * up)
        return x


class NativePhotonModel(nn.Module):
    """PHOTON hierarchical autoregressive model (arXiv:2512.20687)."""

    def __init__(self, cfg: NativePhotonConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # Bottom-up chunk compressor: maps C token embeddings -> 1 top latent
        self.chunk_encoder = nn.Linear(cfg.chunk_size * cfg.d_model, cfg.d_model, bias=False)
        self.top_layers = nn.ModuleList(
            [
                GQAStaticBlock(cfg.d_model, cfg.num_heads, cfg.num_kv_heads, cfg.ffn_mult)
                for _ in range(cfg.num_top_layers)
            ]
        )
        self.top_norm_w = nn.Parameter(torch.ones(cfg.d_model))
        self.context_converter = FusedContextConverter(
            cfg.d_model, cfg.d_model, cfg.chunk_size
        )
        self.bottom_layers = nn.ModuleList(
            [
                GQAStaticBlock(cfg.d_model, cfg.num_heads, cfg.num_kv_heads, cfg.ffn_mult)
                for _ in range(cfg.num_bottom_layers)
            ]
        )
        self.bot_norm_w = nn.Parameter(torch.ones(cfg.d_model))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def encode_chunks(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compress `(B, M * C)` tokens into `(B, M, D)` top-level latents."""
        bsz, seq = token_ids.shape
        c = self.cfg.chunk_size
        pad = (c - (seq % c)) % c
        if pad > 0:
            token_ids = F.pad(token_ids, (0, pad), value=0)
        m = token_ids.shape[1] // c
        emb = self.embed(token_ids).view(bsz, m, c * self.cfg.d_model)
        return self.chunk_encoder(emb)


class NativePhotonEngine:
    """High-performance runtime for Native PHOTON supporting RecGen & HierGen."""

    def __init__(
        self,
        model: NativePhotonModel,
        batch_size: int,
        device: str = "cuda",
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model.eval()
        self.cfg = model.cfg
        self.batch_size = batch_size
        self.device = device
        self.use_cuda_graph = use_cuda_graph and device.startswith("cuda") and torch.cuda.is_available()

        kv_cfg = NativeKVConfig(
            batch_size=batch_size,
            num_top_layers=self.cfg.num_top_layers,
            num_bottom_layers=self.cfg.num_bottom_layers,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.d_model // self.cfg.num_heads,
            max_top_len=self.cfg.max_top_len,
            chunk_size=self.cfg.chunk_size,
            dtype=self.cfg.dtype,
            device=device,
        )
        self.kv = NativeHierarchicalKVCache(kv_cfg)
        self._full_graph: Optional[torch.cuda.CUDAGraph] = None
        # Static buffers for self-updating full Top+Bottom 1-Graph Macro-Step
        self._z_buf = torch.zeros(
            (batch_size, 1, self.cfg.d_model), dtype=self.cfg.dtype, device=device
        )
        self._out_tokens_buf = torch.zeros(
            (batch_size, self.cfg.max_top_len, self.cfg.chunk_size),
            dtype=torch.long,
            device=device,
        )
        self._out_cursor = torch.zeros(1, dtype=torch.long, device=device)

        # Prebuilt causal mask for bottom-level parallel chunk reconstruction (C x C)
        self._bot_causal_mask = torch.tril(
            torch.ones(self.cfg.chunk_size, self.cfg.chunk_size, dtype=torch.bool, device=device)
        )
        # Prebuilt top attention mask buffer updated in-place inside CUDA Graph
        self._top_mask = torch.zeros(
            (1, 1, 1, self.cfg.max_top_len), dtype=torch.bool, device=device
        )

    @torch.inference_mode()
    def prefill_engine(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Prefill top-level static KV cache and return last top latent `(B, 1, D)`."""
        self.kv.reset()
        self._top_mask.zero_()
        z = self.model.encode_chunks(prompt_ids)  # (B, M, D)
        m = z.shape[1]
        if m >= self.cfg.max_top_len:
            raise ValueError(f"Prompt chunks {m} >= max_top_len {self.cfg.max_top_len}")

        causal = torch.tril(
            torch.ones(m, self.cfg.max_top_len, dtype=torch.bool, device=self.device)
        )
        h = z
        for idx, blk in enumerate(self.model.top_layers):
            h = blk.forward_static(
                h, self.kv.top_k[idx], self.kv.top_v[idx], pos_idx=0, attn_mask=causal
            )
        self.kv.top_pos.fill_(m)
        self._top_mask[:, :, :, :m] = True
        return fused_rmsnorm(h[:, -1:, :], self.model.top_norm_w)

    def _macro_step_inplace(self) -> None:
        """Full Top + ContextConverter + Bottom + Output + Cursor update (100% Graph safe).

        Executes 1 top-level AR step and reconstructs C tokens in parallel,
        updating `_z_buf`, `_out_tokens_buf`, `kv.top_pos`, and `_out_cursor` in-place.
        """
        if not HAS_TRITON:
            self._top_mask.index_fill_(3, self.kv.top_pos, True)
        h = self._z_buf
        for idx, blk in enumerate(self.model.top_layers):
            h = blk.forward_static_1step_gpu_pos(
                h,
                self.kv.top_k[idx],
                self.kv.top_v[idx],
                self.kv.top_pos,
                self._top_mask,
            )
        z_next = fused_rmsnorm(h, self.model.top_norm_w)
        self._z_buf.copy_(z_next)

        cond = self.model.context_converter(z_next)
        b_h = cond
        for idx, blk in enumerate(self.model.bottom_layers):
            b_h = blk.forward_static(
                b_h,
                self.kv.bot_k[idx],
                self.kv.bot_v[idx],
                pos_idx=0,
                attn_mask=self._bot_causal_mask,
            )
        b_h = fused_rmsnorm(b_h, self.model.bot_norm_w)
        next_tokens = self.model.lm_head(b_h).argmax(dim=-1)  # (B, C)

        self._out_tokens_buf.index_copy_(1, self._out_cursor, next_tokens.unsqueeze(1))
        self.kv.top_pos.add_(1)
        self._out_cursor.add_(1)

    @torch.inference_mode()
    def _capture_full_macro_graph(self) -> None:
        """Capture the entire Top+Bottom Macro-Step into a single CUDA Graph."""
        self.kv.reset()
        self._top_mask.zero_()
        self._out_cursor.zero_()
        self._z_buf.zero_()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.kv.top_pos.zero_()
                self._out_cursor.zero_()
                self._top_mask.zero_()
                self._macro_step_inplace()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.kv.top_pos.zero_()
        self._out_cursor.zero_()
        self._top_mask.zero_()

        self._full_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._full_graph):
            self._macro_step_inplace()
        torch.cuda.synchronize()

        self.kv.reset()
        self._top_mask.zero_()
        self._out_cursor.zero_()

    @torch.inference_mode()
    def generate_recgen_engine(
        self, prompt_ids: torch.Tensor, num_chunks: int
    ) -> torch.Tensor:
        """Generate `num_chunks * chunk_size` tokens via Full 1-Graph Macro-Step."""
        if self.use_cuda_graph and self._full_graph is None:
            self._capture_full_macro_graph()

        z_cur = self.prefill_engine(prompt_ids)
        self._z_buf.copy_(z_cur)
        self._out_cursor.zero_()

        if self.use_cuda_graph and self._full_graph is not None:
            for _ in range(num_chunks):
                self._full_graph.replay()
        else:
            for _ in range(num_chunks):
                self._macro_step_inplace()

        return (
            self._out_tokens_buf[:, :num_chunks, :]
            .reshape(self.batch_size, num_chunks * self.cfg.chunk_size)
            .clone()
        )

    @torch.inference_mode()
    def generate_recgen_eager(
        self, prompt_ids: torch.Tensor, num_chunks: int
    ) -> torch.Tensor:
        """Baseline Eager PyTorch RecGen using standard dynamic `torch.cat` KV."""
        z = self.model.encode_chunks(prompt_ids)
        top_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.cfg.num_top_layers
        h = z
        for idx, blk in enumerate(self.model.top_layers):
            h, top_kvs[idx] = blk.forward_eager(h, past_kv=None, is_causal=True)
        z_cur = fused_rmsnorm(h[:, -1:, :], self.model.top_norm_w)

        out_chunks: List[torch.Tensor] = []
        for _ in range(num_chunks):
            h = z_cur
            for idx, blk in enumerate(self.model.top_layers):
                h, top_kvs[idx] = blk.forward_eager(h, past_kv=top_kvs[idx], is_causal=False)
            z_cur = fused_rmsnorm(h, self.model.top_norm_w)

            cond = self.model.context_converter(z_cur)
            b_h = cond
            for blk in self.model.bottom_layers:
                b_h, _ = blk.forward_eager(b_h, past_kv=None, is_causal=True)
            b_h = fused_rmsnorm(b_h, self.model.bot_norm_w)
            toks = self.model.lm_head(b_h).argmax(dim=-1)
            out_chunks.append(toks)

        return torch.cat(out_chunks, dim=1)
