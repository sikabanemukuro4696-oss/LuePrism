"""Empirical Study: Next-Gen Noise Immunity Architectures for Fractal Seiritsu (RTX 5060 Ti).

Builds on `COMBO v2 (Surprise-Phase Resonance)` and tests 3 mathematically grounded noise-defense
mechanisms under strict 0.00e+00 future leak, 2-seed average (seeds 42 & 123), and 3 benchmarks:
  - Clean Val CE (normal JP+EN+Code text)
  - Poison-25% Recovery CE (middle 32 tokens replaced with random garbage)
  - Poison-50% Recovery CE (extreme 64-token garbage burst injected in the middle!)

Candidates:
  0. BASELINE      : Standard SeiritsuFractalLM
  1. COMBO v2      : Surprise-Phase Resonance Loop (previous winner)
  2. N1 Goldilocks : Inverted-U Band-Pass Surprise (`s * exp(-beta * s)`)
                     -> Boosts meaningful hard tokens (math/code), clamps extreme garbage spikes!
  3. N2 Consensus  : Cross-Scale Robust Consensus (IRLS / Huber-like multi-scale voting)
                     -> Down-weights whichever fractal scale (L2/L3/L4) got polluted by noise!
  4. N3 FullImmune : Goldilocks Band-Pass + Cross-Scale Robust Consensus + Soft State Shield
"""

from __future__ import annotations

import math
import statistics
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from tests.study_frontier_novelties import (
    TOKENIZER_PATH,
    load_real_batches,
    make_mini_config,
    set_seed,
    verify_zero_future_leak,
)
from tests.study_frontier_novelties_v2 import train_with_aux


class ImmuneFractalSeiritsuLM(SeiritsuFractalLM):
    """Configurable Noise-Immune Fractal Seiritsu LM (strictly 0.00e+00 future leak)."""

    def __init__(
        self,
        config: SeiritsuFractalConfig,
        use_combo_v2: bool = True,
        use_goldilocks: bool = False,
        use_consensus: bool = False,
        use_state_shield: bool = False,
    ) -> None:
        super().__init__(config)
        self.use_combo_v2 = use_combo_v2
        self.use_goldilocks = use_goldilocks
        self.use_consensus = use_consensus
        self.use_state_shield = use_state_shield

        if use_combo_v2:
            self.l1_causal_pred = nn.Sequential(
                nn.RMSNorm(config.d_l1),
                nn.Linear(config.d_l1, config.d_l1, bias=False),
            )
            self.elastic_alpha = nn.Parameter(torch.tensor(0.0))
            self.surprise_bypass_gate = nn.Parameter(torch.zeros(config.d_l1))
            half_d = config.d_l1 // 2
            self.scale_phase = nn.Parameter(torch.zeros(config.max_fractal_levels, half_d))
            self.interference_alpha = nn.Parameter(torch.zeros(config.max_fractal_levels, 1))

        if use_goldilocks:
            # Controls inverted-U peak location & garbage-spike suppression (starts gentle)
            self.goldilocks_beta = nn.Parameter(torch.tensor(0.8))

        if use_consensus:
            # Zero-init robust cross-scale outlier suppression strength
            self.consensus_alpha = nn.Parameter(torch.tensor(0.0))

        if use_state_shield:
            # Zero-init soft norm/outlier shield before upper-level climb
            self.shield_alpha = nn.Parameter(torch.tensor(0.0))

    def _complex_rotate(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        re, im = x.chunk(2, dim=-1)
        c = torch.cos(theta).to(x.dtype).view(1, 1, -1)
        s = torch.sin(theta).to(x.dtype).view(1, 1, -1)
        return torch.cat([re * c - im * s, re * s + im * c], dim=-1)

    def forward_fractal(
        self,
        input_ids: torch.Tensor,
        max_depth: int | None = None,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if not self.use_combo_v2:
            return super().forward_fractal(input_ids, max_depth=max_depth, return_aux=return_aux)

        bsz, orig_t = input_ids.shape
        c = self.config.chunk_size
        limit = min(max_depth, self.config.max_fractal_levels) if max_depth is not None else self.config.max_fractal_levels

        pad = (c - (orig_t % c)) % c
        ids = F.pad(input_ids, (0, pad), value=0) if pad > 0 else input_ids
        t_pad = ids.shape[1]
        m2 = t_pad // c

        x_emb = self.embed_tokens(ids)
        if self.over_encoder is not None:
            x_emb = x_emb + self.over_encoder(ids)

        h1_in = x_emb.view(bsz * m2, c, self.config.d_l1) + self.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in self.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h1_enc_4d = h1_in.view(bsz, m2, c, self.config.d_l1)

        # Supervised strictly causal L1 surprise in [0, 2]
        h1_flat = h1_enc_4d.reshape(bsz, t_pad, self.config.d_l1)
        pred_next = self.l1_causal_pred(h1_flat[:, :-1, :].detach())
        target_next = h1_flat[:, 1:, :].detach()
        cos_sim = F.cosine_similarity(pred_next.float(), target_next.float(), dim=-1, eps=1e-6)
        aux_pred_loss = (1.0 - cos_sim).mean()

        raw_surprise = torch.cat([torch.ones(bsz, 1, device=ids.device), (1.0 - cos_sim.detach())], dim=1)

        if self.use_goldilocks:
            # Inverted-U Band-Pass Filter: f(s) = s * exp(-beta * s)
            # Peaks at meaningful informative surprise (~1/beta), suppresses extreme random garbage!
            beta = F.softplus(self.goldilocks_beta).clamp(0.2, 3.0)
            eff_surprise = raw_surprise * torch.exp(-beta * raw_surprise) * math.e
        else:
            eff_surprise = raw_surprise

        surprise_4d = eff_surprise.view(bsz, m2, c)
        elastic_w = F.softmax(surprise_4d * 2.0, dim=-1).unsqueeze(-1).to(h1_enc_4d.dtype) * float(c)
        a_el = torch.tanh(self.elastic_alpha).to(h1_enc_4d.dtype)
        h1_elastic_4d = h1_enc_4d * (1.0 + a_el * (elastic_w - 1.0))

        h2_in = self.l1_to_core_chunker(h1_elastic_4d)
        fractal_levels: List[torch.Tensor] = []
        cur = h2_in
        for lv in range(1, limit):
            h_lv = cur + self.level_embed.weight[lv].view(1, 1, self.config.d_core)
            h_lv = self._run_core_at_level(h_lv, lv)

            if self.use_state_shield and h_lv.shape[1] >= 2:
                # Strictly causal coherence check against previous macro-slot:
                # If an anomalous garbage chunk arrives, dampen its residual injection!
                prev_slot = torch.cat([h_lv[:, :1, :], h_lv[:, :-1, :]], dim=1)
                coh = F.cosine_similarity(h_lv.float(), prev_slot.float(), dim=-1, eps=1e-6).unsqueeze(-1)
                s_a = 0.35 * torch.tanh(self.shield_alpha)
                # Negative coherence (sudden garbage shock) gets gently damped
                shield = (1.0 + s_a * coh.clamp(max=0.0)).to(h_lv.dtype)
                h_lv = h_lv * shield

            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == limit - 1:
                break
            h_up_src = self._apply_predictive_coding(h_lv, lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = self.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, self.config.d_core))

        # Collect strictly causal shifted & phase-rotated waves from all scales
        n_active_lv = len(fractal_levels)
        scale = 1.0 / math.sqrt(float(max(1, n_active_lv)))
        waves: List[torch.Tensor] = []
        gates: List[torch.Tensor] = []
        for idx, h_lv in enumerate(fractal_levels):
            lv_num = idx + 1
            msg = self.core_to_l1_converter(h_lv)
            bos = self.level_bos[lv_num].expand(bsz, 1, self.config.d_l1)
            msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
            msg_expanded = msg_shifted.repeat_interleave(c ** idx, dim=1)[:, :m2, :]
            wave = self._complex_rotate(msg_expanded, self.scale_phase[lv_num])
            waves.append(wave)
            gates.append(self.down_gate[lv_num].view(1, 1, -1) * scale)

        if self.use_consensus and len(waves) >= 2:
            # Cross-Scale Robust Consensus (IRLS / Huber-like multi-scale voting):
            # All waves are strictly causal (shifted by >=1 macro-slot -> 0.00e+00 leak!).
            # Compute mean wavefront across scales; any single polluted scale far from consensus
            # gets down-weighted automatically!
            stacked = torch.stack([w.float() for w in waves], dim=0)  # [L, B, M2, D]
            consensus = stacked.mean(dim=0, keepdim=True)              # [1, B, M2, D]
            agree = F.cosine_similarity(stacked, consensus, dim=-1, eps=1e-6).unsqueeze(-1)  # [L, B, M2, 1]
            c_alpha = 0.5 * torch.tanh(self.consensus_alpha)
            robust_w = (1.0 + c_alpha * agree).to(waves[0].dtype)      # [L, B, M2, 1]
            l1_meta = torch.zeros(bsz, m2, self.config.d_l1, device=ids.device, dtype=x_emb.dtype)
            for idx, (wave, g) in enumerate(zip(waves, gates)):
                if idx == 0:
                    l1_meta = l1_meta + g * (wave * robust_w[idx])
                else:
                    lv_num = idx + 1
                    cos_coh = F.cosine_similarity(l1_meta.float(), wave.float(), dim=-1, eps=1e-6).unsqueeze(-1)
                    alpha = 0.5 * torch.tanh(self.interference_alpha[lv_num]).view(1, 1, 1)
                    interf = (1.0 + alpha * cos_coh).to(wave.dtype)
                    l1_meta = l1_meta + g * (wave * interf * robust_w[idx])
        else:
            l1_meta = torch.zeros(bsz, m2, self.config.d_l1, device=ids.device, dtype=x_emb.dtype)
            for idx, (wave, g) in enumerate(zip(waves, gates)):
                if idx == 0:
                    l1_meta = l1_meta + g * wave
                else:
                    lv_num = idx + 1
                    cos_coh = F.cosine_similarity(l1_meta.float(), wave.float(), dim=-1, eps=1e-6).unsqueeze(-1)
                    alpha = 0.5 * torch.tanh(self.interference_alpha[lv_num]).view(1, 1, 1)
                    interf = (1.0 + alpha * cos_coh).to(wave.dtype)
                    l1_meta = l1_meta + g * (wave * interf)

        # High-resolution surprise bypass (also benefits from Goldilocks garbage suppression!)
        s_gate = (surprise_4d - surprise_4d.mean(dim=-1, keepdim=True)).clamp(min=0.0).unsqueeze(-1).to(x_emb.dtype)
        x_4d = x_emb.view(bsz, m2, c, self.config.d_l1)
        x_4d = x_4d + s_gate * self.surprise_bypass_gate.view(1, 1, 1, -1) * h1_enc_4d

        dec_in = torch.cat([l1_meta.unsqueeze(2), x_4d], dim=2)
        dec_in = dec_in.view(bsz * m2, c + 1, self.config.d_l1) + self.l1_chunk_pos[:, 0, : c + 1, :]
        for blk in self.l1_decoder:
            dec_in, _ = blk(dec_in, past_kv=None)
        h_out = self.l1_final_norm(dec_in.view(bsz, m2, c + 1, self.config.d_l1)[:, :, :c, :].reshape(bsz, t_pad, self.config.d_l1))
        h_out = h_out[:, :orig_t, :]

        out: Dict[str, torch.Tensor] = {"hidden_states": h_out}
        if return_aux:
            out["aux_pred_loss"] = aux_pred_loss
        return out


@torch.no_grad()
def eval_noise_suite(
    model: SeiritsuFractalLM,
    val_chunks: List[torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[float, float, float]:
    """Evaluates (Clean Val CE, Poison-25% Recovery CE [64:], Poison-50% Recovery CE [96:])."""
    model.eval()
    g = torch.Generator(device=val_chunks[0].device).manual_seed(9999)

    def _run(mode: str) -> float:
        tot, cnt = 0.0, 0
        for i in range(0, len(val_chunks), 8):
            batch = torch.stack(val_chunks[i : i + 8], dim=0).clone()
            if mode == "p25":
                batch[:, 32:64] = torch.randint(100, 15000, (batch.shape[0], 32), generator=g, device=batch.device)
            elif mode == "p50":
                batch[:, 32:96] = torch.randint(100, 15000, (batch.shape[0], 64), generator=g, device=batch.device)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model.forward_fractal(batch, return_aux=False)["hidden_states"]
                logits = model.lm_head(h[:, :-1, :]).float()
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch[:, 1:].reshape(-1),
                reduction="none",
            ).view(batch.shape[0], -1)
            if mode == "clean":
                sub = losses
            elif mode == "p25":
                sub = losses[:, 64:]
            else:
                sub = losses[:, 96:]
            tot += float(sub.sum().item())
            cnt += sub.numel()
        return tot / max(1, cnt)

    return _run("clean"), _run("p25"), _run("p50")


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" NOISE IMMUNITY ARCHITECTURES STUDY (2-Seed Avg, 160 steps) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_real_batches(tok, seq_len=128, n_train=240, n_val=48, device=dev)
    cfg = make_mini_config(tok.get_vocab_size())

    variants = [
        ("0. BASELINE (Standard)", dict(use_combo_v2=False)),
        ("1. COMBO v2 (Phase+Surp)", dict(use_combo_v2=True)),
        ("2. N1 Goldilocks BandPass", dict(use_combo_v2=True, use_goldilocks=True)),
        ("3. N2 CrossScaleConsensus", dict(use_combo_v2=True, use_consensus=True)),
        ("4. N3 FullImmune (All+Sh)", dict(use_combo_v2=True, use_goldilocks=True, use_consensus=True, use_state_shield=True)),
    ]

    seeds = [123, 777]
    base_res = None

    for name, kwargs in variants:
        cleans, p25s, p50s, tpss = [], [], [], []
        max_leak = 0.0
        for sd in seeds:
            set_seed(sd)
            m = ImmuneFractalSeiritsuLM(cfg, **kwargs).to(device=dev, dtype=dtype)
            max_leak = max(max_leak, verify_zero_future_leak(m, dev, dtype))
            _, tps = train_with_aux(m, train_chunks, steps=160, batch_size=8, dtype=dtype)
            cl, p25, p50 = eval_noise_suite(m, val_chunks, dtype=dtype)
            cleans.append(cl)
            p25s.append(p25)
            p50s.append(p50)
            tpss.append(tps)
        mc, m25, m50, mtps = statistics.mean(cleans), statistics.mean(p25s), statistics.mean(p50s), statistics.mean(tpss)
        if base_res is None:
            base_res = (mc, m25, m50)
        print(
            f"[{name:25s}] leak={max_leak:.2e} | {mtps:5,.0f} tok/s | "
            f"Clean={mc:.4f} ({mc - base_res[0]:+.4f}) | "
            f"Poi25={m25:.4f} ({m25 - base_res[1]:+.4f}) | "
            f"Poi50={m50:.4f} ({m50 - base_res[2]:+.4f})"
        )
    print("==========================================================================")


if __name__ == "__main__":
    main()
