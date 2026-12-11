"""Hoshiakari (`星明かり`) — From-Scratch Unified Multimodal 3-Level PHOTON + iRoPE Architecture.

Zero external backbone dependency. Designed from step-0 to bring out 100% of PHOTON:
  1. **Unified L2 Latent Space (`D`)**:
     - Text Chunker (4x4 = 16 tokens -> 1 L2 latent)
     - 2D Vision Patch Chunker (16x16 px -> L1 patch, 2x2 spatial group = 32x32 px -> 1 L2 latent)
       e.g., a 256x256 paper figure compresses into ONLY 64 L2 slots (~32 KB in INT8 on SSD!).
  2. **L2-Heavy Layer Ratio (~70% / 15% / 15%)** with native **iRoPE (3:1 RoPE : NoPE)** in L2.
  3. **Strict R+C Bounded Local Decoders (`L1` & `L0`)** with LayerNorm+MLP Converters and
     anti-collapse diversity + recursive consistency losses.
  4. **Exact Multimodal RecGen**: Prefills `[Image L2 Latents, Text L2 Latents]` into one unified
     L2 KV cache, then generates text with O(1) L1/L0 caches and mathematical HierGen == RecGen parity.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HoshiakariConfig:
    model_type: str = "hoshiakari_multimodal_photon"
    vocab_size: int = 32768
    hidden_dim: int = 1536
    intermediate_dim: int = 4096
    num_heads: int = 12
    num_kv_heads: int = 2
    l2_layers: int = 16
    l1_layers: int = 4
    l0_layers: int = 4
    nope_l2_layers: List[int] = field(default_factory=lambda: [3, 7, 11, 15])
    c1: int = 4
    c2: int = 4
    r2: int = 4
    r1: int = 4
    vision_patch_size: int = 16
    vision_spatial_chunk: int = 2  # 2x2 patches -> 1 L2 vision latent (32x32 px per L2 slot)
    rope_theta: float = 1_000_000.0


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class SimpleRoPE(nn.Module):
    def __init__(self, head_dim: int, theta: float = 1_000_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: [B, T] -> cos, sin: [B, 1, T, head_dim]
        freqs = torch.einsum("bt,d->btd", pos_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1).to(dtype), emb.sin().unsqueeze(1).to(dtype)


class HoshiakariBlock(nn.Module):
    """Clean from-scratch GQA + SwiGLU + RMSNorm Transformer block with optional NoPE & AdaRMSNorm FiLM."""

    def __init__(self, cfg: HoshiakariConfig, is_nope: bool = False, use_ada_cond: bool = False) -> None:
        super().__init__()
        self.is_nope = is_nope
        self.use_ada_cond = use_ada_cond
        self.n_heads = cfg.num_heads
        self.n_kv = cfg.num_kv_heads
        self.head_dim = cfg.hidden_dim // cfg.num_heads
        self.n_rep = self.n_heads // self.n_kv

        self.norm1 = nn.RMSNorm(cfg.hidden_dim)
        if use_ada_cond:
            # Zero-initialized FiLM (AdaRMSNorm) conditioning so step-0 starts cleanly at identity!
            self.ada_film = nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 2, bias=False)
            nn.init.zeros_(self.ada_film.weight)
        else:
            self.ada_film = None
        self.q_proj = nn.Linear(cfg.hidden_dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_dim, bias=False)

        self.norm2 = nn.RMSNorm(cfg.hidden_dim)
        self.gate_proj = nn.Linear(cfg.hidden_dim, cfg.intermediate_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_dim, cfg.intermediate_dim, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_dim, cfg.hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        if self.ada_film is not None and cond is not None:
            gamma, beta = self.ada_film(cond).chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)

        if not self.is_nope:
            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)

        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)
        is_causal = (kv_cache is None) and (seq_len > 1)
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        x = x + self.o_proj(attn)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, new_kv


class Vision2DPatchChunker(nn.Module):
    """2-Stage Hierarchical 2D Vision Chunker: RGB Image -> 16x16 L1 Patches -> 2x2 Grouped L2 Latents."""

    def __init__(self, hidden_dim: int, patch_size: int = 16, spatial_chunk: int = 2) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.spatial_chunk = spatial_chunk
        self.l1_patch_embed = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.l1_norm = nn.RMSNorm(hidden_dim)
        self.l2_spatial_proj = nn.Linear(hidden_dim * (spatial_chunk * spatial_chunk), hidden_dim, bias=False)
        self.l2_norm = nn.RMSNorm(hidden_dim)
        self.img_start = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.img_end = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

    @staticmethod
    def _sinusoidal_2d(gh: int, gw: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        half = dim // 2
        y = torch.arange(gh, device=device, dtype=torch.float32)
        x = torch.arange(gw, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        div = torch.exp(torch.arange(0, half, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / half))
        pe_y = torch.cat([torch.sin(yy.reshape(-1, 1) * div), torch.cos(yy.reshape(-1, 1) * div)], dim=-1)
        pe_x = torch.cat([torch.sin(xx.reshape(-1, 1) * div), torch.cos(xx.reshape(-1, 1) * div)], dim=-1)
        return torch.cat([pe_y, pe_x], dim=-1).unsqueeze(0).to(dtype)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: `[B, 3, H, W]` -> `[B, 2 + (H/(P*S))*(W/(P*S)), D]` unified L2 vision latents."""
        bsz, _, h, w = images.shape
        p, s = self.patch_size, self.spatial_chunk
        assert h % (p * s) == 0 and w % (p * s) == 0, f"Image {h}x{w} must be divisible by {p*s}"
        # Stage 1: 16x16 patches -> [B, D, H/P, W/P]
        x = self.l1_patch_embed(images).permute(0, 2, 3, 1)  # [B, Hp, Wp, D]
        x = self.l1_norm(x)
        hp, wp, dim = x.shape[1], x.shape[2], x.shape[3]
        gh, gw = hp // s, wp // s
        # Stage 2: 2x2 spatial chunking -> [B, gh*gw, s*s*D] -> [B, gh*gw, D]
        x = x.view(bsz, gh, s, gw, s, dim).permute(0, 1, 3, 2, 4, 5).reshape(bsz, gh * gw, s * s * dim)
        z_vis = self.l2_norm(self.l2_spatial_proj(x))
        z_vis = z_vis + self._sinusoidal_2d(gh, gw, dim, images.device, images.dtype)
        return torch.cat([self.img_start.expand(bsz, 1, -1), z_vis, self.img_end.expand(bsz, 1, -1)], dim=1)


class _TextChunker(nn.Module):
    def __init__(self, dim: int, chunk_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim * chunk_size, dim, bias=False)
        self.norm = nn.RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x.reshape(x.shape[0], x.shape[1], -1)))


class _Converter(nn.Module):
    def __init__(self, dim: int, num_prefix: int) -> None:
        super().__init__()
        self.num_prefix = num_prefix
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.GELU(), nn.Linear(dim, dim, bias=False))
        self.proj = nn.Linear(dim, dim * num_prefix, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        n = self.norm(h)
        out = self.proj(n + self.mlp(n))
        return out.view(*h.shape[:-1], self.num_prefix, self.dim)


class HoshiakariMultimodalPHOTON(nn.Module):
    """From-Scratch Unified Multimodal 3-Level PHOTON (`Text 4x4=16 + 2D Vision -> Unified iRoPE L2`)."""

    def __init__(self, cfg: HoshiakariConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.c1, self.c2 = cfg.c1, cfg.c2
        self.c16 = cfg.c1 * cfg.c2
        self.r1, self.r2 = cfg.r1, cfg.r2
        self.dim = cfg.hidden_dim

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.rope = SimpleRoPE(cfg.hidden_dim // cfg.num_heads, theta=cfg.rope_theta)

        self.vision_chunker = Vision2DPatchChunker(cfg.hidden_dim, cfg.vision_patch_size, cfg.vision_spatial_chunk)
        self.chunker_1 = _TextChunker(cfg.hidden_dim, cfg.c1)
        self.chunker_2 = _TextChunker(cfg.hidden_dim, cfg.c2)
        self.conv_2to1 = _Converter(cfg.hidden_dim, cfg.r2)
        self.conv_1to0 = _Converter(cfg.hidden_dim, cfg.r1)
        self.bos_l2 = nn.Parameter(torch.randn(1, 1, cfg.hidden_dim) * 0.02)

        nope_set = set(cfg.nope_l2_layers)
        self.l2_layers = nn.ModuleList([HoshiakariBlock(cfg, is_nope=(i in nope_set)) for i in range(cfg.l2_layers)])
        self.l1_layers = nn.ModuleList([HoshiakariBlock(cfg, is_nope=False) for _ in range(cfg.l1_layers)])
        self.l0_layers = nn.ModuleList([HoshiakariBlock(cfg, is_nope=False, use_ada_cond=True) for _ in range(cfg.l0_layers)])

        self.final_norm = nn.RMSNorm(cfg.hidden_dim)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # weight tying

        self.l1_rec_head = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.l2_rec_head = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)

    def _run_stack(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        caches: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        cos, sin = self.rope(pos_ids, x.dtype)
        new_caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        h = x
        for i, lyr in enumerate(layers):
            prev = caches[i] if caches is not None else None
            h, nkv = lyr(h, cos, sin, kv_cache=prev, cond=cond)
            new_caches.append(nkv)
        return h, new_caches

    def forward_train(
        self,
        input_ids: torch.Tensor,
        images: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Unified Multimodal 3-Level PHOTON training forward (`[Vision L2, Text L2] -> Text Logits`)."""
        bsz, seq_len = input_ids.shape
        m2 = seq_len // self.c16
        assert m2 >= 2
        usable_t = m2 * self.c16
        ids = input_ids[:, :usable_t]

        emb = self.embed_tokens(ids)
        z_l1 = self.chunker_1(emb.view(bsz, m2 * self.c2, self.c1, self.dim))
        z_l2_txt = self.chunker_2(z_l1.view(bsz, m2, self.c2, self.dim))  # [B, M2, D]

        if images is not None:
            z_l2_vis = self.vision_chunker(images)  # [B, M_vis, D]
            m_vis = z_l2_vis.shape[1]
            z_l2_all = torch.cat([z_l2_vis, z_l2_txt], dim=1)
        else:
            m_vis = 0
            z_l2_all = z_l2_txt

        pos_l2 = torch.arange(m_vis + m2, device=ids.device).unsqueeze(0).expand(bsz, -1)
        h_l2_all, _ = self._run_stack(self.l2_layers, z_l2_all, pos_l2)

        # Causal conditioning for text chunk m:
        #   chunk 0 conditions on last vision state (if images given) else bos_l2!
        if m_vis > 0:
            h_l2_cond = h_l2_all[:, m_vis - 1 : m_vis + m2 - 1, :]
        else:
            h_l2_cond = torch.cat([self.bos_l2.expand(bsz, 1, -1), h_l2_all[:, :-1, :]], dim=1)
        h_l2_txt = h_l2_all[:, m_vis:, :]

        meta_l2 = self.conv_2to1(h_l2_cond)  # [B, M2, R2, D]
        z_l1_grp = z_l1.view(bsz, m2, self.c2, self.dim)
        l1_win = self.r2 + self.c2 - 1
        l1_in = torch.cat([meta_l2, z_l1_grp[:, :, :-1, :]], dim=2).reshape(bsz * m2, l1_win, self.dim)
        pos_l1 = torch.arange(l1_win, device=ids.device).unsqueeze(0).expand(bsz * m2, -1)
        h_l1_full, _ = self._run_stack(self.l1_layers, l1_in, pos_l1)
        h_l1 = h_l1_full[:, self.r2 - 1 :, :].reshape(bsz, m2 * self.c2, self.dim)

        meta_l1 = self.conv_1to0(h_l1)  # [B, M1, R1, D]
        m1 = m2 * self.c2
        emb_grp = emb.view(bsz, m1, self.c1, self.dim)
        l0_win = self.r1 + self.c1 - 1
        l0_in = torch.cat([meta_l1, emb_grp[:, :, :-1, :]], dim=2).reshape(bsz * m1, l0_win, self.dim)
        pos_l0 = torch.arange(l0_win, device=ids.device).unsqueeze(0).expand(bsz * m1, -1)
        l0_cond = h_l1.reshape(bsz * m1, 1, self.dim)
        h_l0_full, _ = self._run_stack(self.l0_layers, l0_in, pos_l0, cond=l0_cond)
        h_l0 = h_l0_full[:, self.r1 - 1 :, :]

        logits = self.lm_head(self.final_norm(h_l0)).view(bsz, usable_t, -1)
        return logits, ids, {
            "z_l1": z_l1,
            "z_l2": z_l2_txt,
            "h_l1": h_l1,
            "h_l2": h_l2_txt,
            "meta_l1": meta_l1,
            "meta_l2": meta_l2,
            "m_vis": torch.tensor(m_vis),
        }

    def compute_loss(self, input_ids: torch.Tensor, images: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        logits, targets, aux = self.forward_train(input_ids, images=images)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
        rec1 = 1.0 - F.cosine_similarity(self.l1_rec_head(aux["h_l1"]).float(), aux["z_l1"].detach().float(), dim=-1).mean()
        rec2 = 1.0 - F.cosine_similarity(
            self.l2_rec_head(aux["h_l2"][:, :-1, :]).float(), aux["z_l2"][:, 1:, :].detach().float(), dim=-1
        ).mean()
        m1_f, m2_f = aux["meta_l1"].float(), aux["meta_l2"].float()
        div = 0.5 * (
            F.relu(F.cosine_similarity(m2_f, torch.roll(m2_f, max(1, m2_f.shape[1] // 2), dims=1), dim=-1) - 0.35).mean()
            + F.relu(F.cosine_similarity(m1_f, torch.roll(m1_f, max(1, m1_f.shape[1] // 2), dims=1), dim=-1) - 0.35).mean()
        )
        total = ce + 0.2 * (0.5 * (rec1 + rec2)) + 0.5 * div
        return {"loss": total, "ce": ce.detach(), "rec": (0.5 * (rec1 + rec2)).detach(), "div": div.detach()}

    @torch.inference_mode()
    def generate_multimodal_recgen(
        self,
        prompt_ids: torch.Tensor,  # [1, T] (T % 16 == 0)
        images: Optional[torch.Tensor] = None,
        max_new_tokens: int = 32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Multimodal 3-Level RecGen returning `(gen_ids [1, N], gen_logits [1, N, V])`."""
        dev = prompt_ids.device
        assert prompt_ids.shape[0] == 1 and prompt_ids.shape[1] % self.c16 == 0
        m2_pre = prompt_ids.shape[1] // self.c16

        emb_p = self.embed_tokens(prompt_ids)
        z1_p = self.chunker_1(emb_p.view(1, m2_pre * self.c2, self.c1, self.dim))
        z2_txt = self.chunker_2(z1_p.view(1, m2_pre, self.c2, self.dim))
        z2_all = torch.cat([self.vision_chunker(images), z2_txt], dim=1) if images is not None else z2_txt
        l2_pos = z2_all.shape[1]

        pos_l2 = torch.arange(l2_pos, device=dev).unsqueeze(0)
        h_l2, l2_caches = self._run_stack(self.l2_layers, z2_all, pos_l2)
        cur_meta_l2 = self.conv_2to1(h_l2[:, -1:, :]).view(1, self.r2, self.dim)

        out_toks: List[int] = []
        out_logits: List[torch.Tensor] = []

        while len(out_toks) < max_new_tokens:
            pos_1_pre = torch.arange(self.r2, device=dev).unsqueeze(0)
            h_1, l1_caches = self._run_stack(self.l1_layers, cur_meta_l2, pos_1_pre)
            h_1 = h_1[:, -1:, :]
            l1_pos = self.r2
            l1_embs: List[torch.Tensor] = []
            stop_all = False

            for i1 in range(self.c2):
                cur_meta_l1 = self.conv_1to0(h_1).view(1, self.r1, self.dim)
                l0_cond_step = h_1  # [1, 1, D] FiLM AdaRMSNorm conditioning for all L0 layers!
                pos_0_pre = torch.arange(self.r1, device=dev).unsqueeze(0)
                h_0, l0_caches = self._run_stack(self.l0_layers, cur_meta_l1, pos_0_pre, cond=l0_cond_step)
                h_0 = h_0[:, -1:, :]
                l0_pos = self.r1
                l0_embs: List[torch.Tensor] = []

                for i0 in range(self.c1):
                    lg = self.lm_head(self.final_norm(h_0))[:, -1, :]
                    out_logits.append(lg)
                    tid = int(lg.argmax(dim=-1).item())
                    out_toks.append(tid)
                    tok_e = self.embed_tokens(torch.tensor([[tid]], device=dev, dtype=torch.long))
                    l0_embs.append(tok_e)
                    if len(out_toks) >= max_new_tokens:
                        stop_all = True
                        break
                    if i0 < self.c1 - 1:
                        h_0, l0_caches = self._run_stack(
                            self.l0_layers, tok_e, torch.tensor([[l0_pos]], device=dev), l0_caches, cond=l0_cond_step
                        )
                        l0_pos += 1
                if stop_all:
                    break

                z1_new = self.chunker_1(torch.cat(l0_embs, dim=1).unsqueeze(1))
                l1_embs.append(z1_new)
                if i1 < self.c2 - 1:
                    h_1, l1_caches = self._run_stack(
                        self.l1_layers, z1_new, torch.tensor([[l1_pos]], device=dev), l1_caches
                    )
                    l1_pos += 1
            if stop_all:
                break

            z2_new = self.chunker_2(torch.cat(l1_embs, dim=1).unsqueeze(1))
            h_2, l2_caches = self._run_stack(self.l2_layers, z2_new, torch.tensor([[l2_pos]], device=dev), l2_caches)
            cur_meta_l2 = self.conv_2to1(h_2).view(1, self.r2, self.dim)
            l2_pos += 1

        return torch.tensor([out_toks], device=dev, dtype=torch.long), torch.stack(out_logits, dim=1)
