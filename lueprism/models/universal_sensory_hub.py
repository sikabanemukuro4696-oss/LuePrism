"""LuePrism Universal Sensory Hub (`UniversalSensoryHub`) — Unified Multi-Timescale Multimodal Front-End.

Inspired by Meta FAIR's Universal Brain Model (UBM, 2026) + NTT Physical Control Adapter (Nov 2026)
mapped natively onto SeiritsuFractalLM's multi-timescale hierarchy (L1..L6):

  - Text      (discrete tokens)         -> native embed_tokens + Over-Encoding
  - Vision    (image/video patches)     -> Conv2d/Linear patchify -> [B, N_v, d_l1]
  - Audio     (mel/waveform frames)     -> Conv1d stride-4 frame encoder -> [B, T_a, d_l1]
  - Physical  (robot joints/torque/IMU) -> Physics-aware MLP + derivative (vel/accel) -> [B, T_p, d_l1]
  - Brain/BCI (EEG/MEG/fMRI channels)   -> UBM-style spatial-temporal projection -> [B, T_b, d_l1]

All 5 modalities project into the EXACT SAME `[B, T, d_l1]` fractal token stream with
explicit modality-ID + log-sampling-rate timescale embeddings, so ONE shared SeiritsuFractalLM
core processes and remembers text, sight, sound, physical motion, and neural signals together!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MODALITY_IDS = {
    "text": 0,
    "vision": 1,
    "audio": 2,
    "physical": 3,
    "bci": 4,
}


class UniversalSensoryHub(nn.Module):
    """Lightweight modality-specific front-ends projecting 5 modalities into unified `[B, T, d_l1]`."""

    def __init__(
        self,
        d_l1: int,
        vision_patch_dim: int = 3 * 16 * 16,   # 16x16 RGB patch = 768
        audio_n_mels: int = 80,                # 80-bin log-mel spectrogram
        physical_state_dim: int = 32,          # robot joints + torque + IMU + gravity
        bci_channels: int = 64,                # EEG/MEG/fNIRS channel count
    ) -> None:
        super().__init__()
        self.d_l1 = int(d_l1)

        # Shared modality identity + continuous log-frequency timescale embedding
        self.modality_embed = nn.Embedding(len(MODALITY_IDS), d_l1)
        self.timescale_proj = nn.Linear(1, d_l1)

        # 1. Vision patch adapter (or pre-extracted DINOv2 / ViT patch features)
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(vision_patch_dim),
            nn.Linear(vision_patch_dim, d_l1, bias=False),
            nn.SiLU(),
            nn.Linear(d_l1, d_l1, bias=False),
        )

        # 2. Audio frame adapter (4x temporal downsampling Conv1d -> L1 token rate)
        self.audio_conv = nn.Sequential(
            nn.Conv1d(audio_n_mels, d_l1, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_l1, d_l1, kernel_size=5, stride=2, padding=2),
        )

        # 3. Physical AI adapter (NTT-style explicit dynamics: state + 1st derivative vel + 2nd derivative accel!)
        self.physical_proj = nn.Sequential(
            nn.LayerNorm(physical_state_dim * 3),
            nn.Linear(physical_state_dim * 3, d_l1, bias=False),
            nn.SiLU(),
            nn.Linear(d_l1, d_l1, bias=False),
        )

        # 4. Brain/BCI adapter (Meta UBM-style spatial-temporal channel projection)
        self.bci_proj = nn.Sequential(
            nn.LayerNorm(bci_channels),
            nn.Linear(bci_channels, d_l1, bias=False),
            nn.GELU(),
            nn.Linear(d_l1, d_l1, bias=False),
        )

        # Output norms so all 5 modalities enter the shared fractal core at matched RMS scale
        self.out_norm = nn.RMSNorm(d_l1)

    def _tag_modality(self, x: torch.Tensor, modality: str, sample_hz: float) -> torch.Tensor:
        mid = torch.full((1, 1), MODALITY_IDS[modality], dtype=torch.long, device=x.device)
        m_emb = self.modality_embed(mid).to(x.dtype)
        # Continuous log10(Hz) timescale encoding (e.g. 1 Hz fMRI, 30 Hz video, 100 Hz audio, 1000 Hz torque)
        hz_t = torch.full((1, 1, 1), math.log10(max(1e-3, sample_hz)), dtype=x.dtype, device=x.device)
        t_emb = self.timescale_proj(hz_t)
        return self.out_norm(x + m_emb + t_emb)

    def encode_vision(self, patches: torch.Tensor, sample_hz: float = 10.0) -> torch.Tensor:
        """`patches`: [B, N_patches, vision_patch_dim] -> [B, N_patches, d_l1]."""
        return self._tag_modality(self.vision_proj(patches), "vision", sample_hz)

    def encode_audio(self, mel: torch.Tensor, sample_hz: float = 100.0) -> torch.Tensor:
        """`mel`: [B, T_frames, audio_n_mels] -> [B, T_frames//4, d_l1]."""
        x = self.audio_conv(mel.transpose(1, 2)).transpose(1, 2)
        return self._tag_modality(x, "audio", sample_hz / 4.0)

    def encode_physical(self, state: torch.Tensor, sample_hz: float = 200.0) -> torch.Tensor:
        """`state`: [B, T_steps, physical_state_dim] -> augments with velocity & acceleration -> [B, T_steps, d_l1]."""
        vel = torch.zeros_like(state)
        vel[:, 1:, :] = state[:, 1:, :] - state[:, :-1, :]
        acc = torch.zeros_like(state)
        acc[:, 1:, :] = vel[:, 1:, :] - vel[:, :-1, :]
        dyn = torch.cat([state, vel, acc], dim=-1)
        return self._tag_modality(self.physical_proj(dyn), "physical", sample_hz)

    def encode_bci(self, eeg: torch.Tensor, sample_hz: float = 250.0) -> torch.Tensor:
        """`eeg`: [B, T_samples, bci_channels] -> [B, T_samples, d_l1]."""
        return self._tag_modality(self.bci_proj(eeg), "bci", sample_hz)

    def fuse_streams(
        self,
        model: nn.Module,
        text_ids: Optional[torch.Tensor] = None,
        vision_patches: Optional[torch.Tensor] = None,
        audio_mel: Optional[torch.Tensor] = None,
        physical_state: Optional[torch.Tensor] = None,
        bci_signal: Optional[torch.Tensor] = None,
        max_depth: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Fuses any combination of the 5 modalities into ONE unified fractal core pass!"""
        streams: List[torch.Tensor] = []
        spans: Dict[str, tuple[int, int]] = {}
        cursor = 0

        if vision_patches is not None:
            v = self.encode_vision(vision_patches)
            streams.append(v)
            spans["vision"] = (cursor, cursor + v.shape[1])
            cursor += v.shape[1]
        if audio_mel is not None:
            a = self.encode_audio(audio_mel)
            streams.append(a)
            spans["audio"] = (cursor, cursor + a.shape[1])
            cursor += a.shape[1]
        if physical_state is not None:
            p = self.encode_physical(physical_state)
            streams.append(p)
            spans["physical"] = (cursor, cursor + p.shape[1])
            cursor += p.shape[1]
        if bci_signal is not None:
            b = self.encode_bci(bci_signal)
            streams.append(b)
            spans["bci"] = (cursor, cursor + b.shape[1])
            cursor += b.shape[1]
        if text_ids is not None:
            t = model.embed_tokens(text_ids)
            if getattr(model, "over_encoder", None) is not None:
                t = t + model.over_encoder(text_ids)
            t = self._tag_modality(t, "text", sample_hz=5.0)
            streams.append(t)
            spans["text"] = (cursor, cursor + t.shape[1])
            cursor += t.shape[1]

        assert len(streams) > 0, "At least one modality must be provided!"
        x_fused = torch.cat(streams, dim=1)  # [B, T_total, d_l1]

        # Run directly through SeiritsuFractalLM's L1 -> L2..L6 fractal pyramid!
        bsz, orig_t, _ = x_fused.shape
        c = model.config.chunk_size
        pad = (c - (orig_t % c)) % c
        if pad > 0:
            x_fused = F.pad(x_fused, (0, 0, 0, pad))
        m2 = x_fused.shape[1] // c

        h1_in = x_fused.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in model.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h1_enc_4d = h1_in.view(bsz, m2, c, model.config.d_l1)
        if getattr(model, "l1_salience_head", None) is not None:
            sal_w = F.softmax(model.l1_salience_head(h1_enc_4d), dim=2) * float(c)
            h1_enc_4d = h1_enc_4d * (0.5 + 0.5 * sal_w)

        h2_in = model.l1_to_core_chunker(h1_enc_4d)  # [B, M2, d_core] unified multimodal L2!
        limit = min(max_depth, model.config.max_fractal_levels) if max_depth is not None else 3
        cur = h2_in
        fractal_levels = []
        for lv in range(1, limit):
            if cur.shape[1] < 2:
                break
            h_lv = cur + model.level_embed.weight[lv].view(1, 1, model.config.d_core)
            h_lv = model._run_core_at_level(h_lv, lv)
            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == limit - 1:
                break
            h_up_src = model._apply_predictive_coding(h_lv, lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = model.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, model.config.d_core))

        return {
            "fused_l1": h1_enc_4d.reshape(bsz, m2 * c, model.config.d_l1)[:, :orig_t, :],
            "fused_l2": h2_in,
            "apex": fractal_levels[-1] if fractal_levels else h2_in,
            "spans": spans,
        }
