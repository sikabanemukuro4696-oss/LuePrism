"""Zero-Shot Depth Extrapolation A/B Study: Discrete Table vs Continuous Fourier Scale Embedding
on `SeiritsuFractalLM` (RTX 5060 Ti).

Directly tests the exact flaw identified during the 1M-context review:
  - Trains strictly on `seq_len = 64` (so ONLY Levels L1..L3 are EVER seen during training!
    Levels L4, L5, L6 receive ZERO gradients!).
  - Evaluates Zero-Shot Extrapolation on 4x longer (`seq=256`, climbs unseen L4) and
    16x longer (`seq=1024`, climbs unseen L4 & L5) held-out real JP+EN+Code documents!
  - ALSO runs the **Per-Level Contribution Ablation**: masks unseen L4+ levels to zero vs
    enables them, proving whether the extrapolated upper levels actually HELP or HURT!

Compares (identical seed, real data, 0.00e+00 future leak):
  0. Discrete (Raw Untrained L4+)   : Standard fixed tables (L4+ stay at random init)
  1. Discrete (L3 Apex-Copy to L4+) : Copies highest trained level L3 into L4+
  2. Continuous Scale (Fourier MLP) : Generates `level_embed`, `down_gate`, `pc_gate`,
                                      `level_bos`, `pc_bos` from continuous `Fourier(lv)`!
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from tests.study_frontier_novelties import CURRICULUM_PATH, TOKENIZER_PATH, make_mini_config, set_seed


class ContinuousScaleGenerator(nn.Module):
    """Generates continuous scale-invariant fractal parameters from `Fourier(log_4(4^lv))`."""

    def __init__(self, d_core: int, d_l1: int, n_freqs: int = 16) -> None:
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(8.0), n_freqs))
        self.register_buffer("freqs", freqs)
        in_dim = n_freqs * 2
        hid = 64
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.SiLU(),
        )
        self.to_level_embed = nn.Linear(hid, d_core)
        self.to_down_gate = nn.Linear(hid, d_l1)
        self.to_pc_gate = nn.Linear(hid, d_core)
        self.to_level_bos = nn.Linear(hid, d_l1)
        self.to_pc_bos = nn.Linear(hid, d_core)

        # Careful init matching SeiritsuFractalLM scales
        for head in (self.to_level_embed, self.to_level_bos, self.to_pc_bos):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
        nn.init.normal_(self.to_down_gate.weight, std=0.01)
        nn.init.constant_(self.to_down_gate.bias, 0.35)
        nn.init.normal_(self.to_pc_gate.weight, std=0.01)
        nn.init.constant_(self.to_pc_gate.bias, 0.25)

    def _feat(self, lv: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Continuous normalized depth coordinate (smoothly extrapolates lv = 1, 2, ..., 12+)
        x = torch.tensor(float(lv) / 4.0, device=device, dtype=torch.float32) * self.freqs
        phi = torch.cat([torch.sin(x), torch.cos(x)], dim=-1).unsqueeze(0).to(dtype)
        return self.trunk(phi)  # [1, hid]

    def get_scale_params(self, lv: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        z = self._feat(lv, device, dtype)
        return {
            "level_embed": self.to_level_embed(z).view(1, 1, -1),
            "down_gate": self.to_down_gate(z).view(1, 1, -1),
            "pc_gate": self.to_pc_gate(z).view(1, 1, -1),
            "level_bos": self.to_level_bos(z).view(1, 1, -1),
            "pc_bos": self.to_pc_bos(z).view(1, 1, -1),
        }


class ContinuousScaleSeiritsuLM(SeiritsuFractalLM):
    """SeiritsuFractalLM upgraded with Continuous Fourier Scale Embedding (zero untrained levels!)."""

    def __init__(self, config: SeiritsuFractalConfig) -> None:
        super().__init__(config)
        self.scale_gen = ContinuousScaleGenerator(config.d_core, config.d_l1)

    def forward_fractal(
        self,
        input_ids: torch.Tensor,
        max_depth: Optional[int] = None,
        return_aux: bool = True,
        mask_above_lv: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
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

        h2_in = self.l1_to_core_chunker(h1_enc_4d)
        fractal_levels: List[torch.Tensor] = []
        scale_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        cur = h2_in
        for lv in range(1, limit):
            sp = self.scale_gen.get_scale_params(lv, ids.device, x_emb.dtype)
            scale_cache[lv] = sp
            h_lv = cur + sp["level_embed"]
            h_lv = self._run_core_at_level(h_lv, lv)
            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == limit - 1:
                break
            # Continuous Predictive-Coding
            if self.config.use_predictive_coding and h_lv.shape[1] >= 2:
                pred_next = self.jepa_predictor(h_lv[:, :-1, :])
                expected = torch.cat([sp["pc_bos"].expand(bsz, 1, -1), pred_next], dim=1)
                h_up_src = h_lv + sp["pc_gate"] * (h_lv - expected.detach())
            else:
                h_up_src = h_lv
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = self.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, self.config.d_core))

        n_active_lv = len(fractal_levels)
        l1_meta = torch.zeros(bsz, m2, self.config.d_l1, device=ids.device, dtype=x_emb.dtype)
        scale = 1.0 / math.sqrt(float(max(1, n_active_lv)))
        for idx, h_lv in enumerate(fractal_levels):
            lv_num = idx + 1
            if mask_above_lv is not None and lv_num > mask_above_lv:
                continue
            sp = scale_cache[lv_num]
            msg = self.core_to_l1_converter(h_lv)
            bos = sp["level_bos"].expand(bsz, 1, self.config.d_l1)
            msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
            msg_expanded = msg_shifted.repeat_interleave(c ** idx, dim=1)[:, :m2, :]
            l1_meta = l1_meta + (sp["down_gate"] * scale) * msg_expanded

        dec_in = torch.cat([l1_meta.unsqueeze(2), x_emb.view(bsz, m2, c, self.config.d_l1)], dim=2)
        dec_in = dec_in.view(bsz * m2, c + 1, self.config.d_l1) + self.l1_chunk_pos[:, 0, : c + 1, :]
        for blk in self.l1_decoder:
            dec_in, _ = blk(dec_in, past_kv=None)
        h_out = self.l1_final_norm(
            dec_in.view(bsz, m2, c + 1, self.config.d_l1)[:, :, :c, :].reshape(bsz, t_pad, self.config.d_l1)
        )[:, :orig_t, :]
        return {"hidden_states": h_out, "levels_climbed": torch.tensor(n_active_lv + 1, device=ids.device)}


def load_multi_length_data(tok: Tokenizer, dev: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    all_ids: List[int] = []
    with CURRICULUM_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = obj.get("text") or (str(obj.get("prompt", "")) + "\n" + str(obj.get("response", "")))
            if len(txt) < 40:
                continue
            all_ids.extend(tok.encode(txt).ids)
            all_ids.append(0)
            if len(all_ids) >= 260_000:
                break

    # Train strictly on short seq_len=64 (climbs ONLY L1..L3!)
    tr_ids = all_ids[:160_000]
    va_ids = all_ids[160_000:]
    tr_64 = [torch.tensor(tr_ids[i : i + 64], dtype=torch.long, device=dev) for i in range(0, len(tr_ids) - 64, 64)][:1200]
    va_64 = [torch.tensor(va_ids[i : i + 64], dtype=torch.long, device=dev) for i in range(0, len(va_ids) - 64, 64)][:64]
    va_256 = [torch.tensor(va_ids[i : i + 256], dtype=torch.long, device=dev) for i in range(0, len(va_ids) - 256, 256)][:32]
    va_1024 = [torch.tensor(va_ids[i : i + 1024], dtype=torch.long, device=dev) for i in range(0, len(va_ids) - 1024, 1024)][:16]
    return tr_64, va_64, va_256, va_1024


def train_short_only(model: SeiritsuFractalLM, tr_64: List[torch.Tensor], steps: int = 240, dtype: torch.dtype = torch.bfloat16) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)
    model.train()
    n = len(tr_64)
    for step in range(steps):
        idx = [(step * 16 + b) % n for b in range(16)]
        batch = torch.stack([tr_64[i] for i in idx], dim=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(batch, return_aux=False)["hidden_states"]
            logits = model.lm_head(h)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def eval_ce(model: SeiritsuFractalLM, chunks: List[torch.Tensor], dtype: torch.dtype, max_depth: Optional[int] = None) -> Tuple[float, int]:
    model.eval()
    tot_l, tot_t = 0.0, 0
    lv_c = 0
    bs = 4 if chunks[0].shape[0] >= 512 else 16
    for i in range(0, len(chunks), bs):
        b = torch.stack(chunks[i : i + bs], dim=0)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model.forward_fractal(b, max_depth=max_depth, return_aux=False)
            logits = model.lm_head(out["hidden_states"]).float()
        tot_l += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), reduction="sum").item())
        tot_t += b.numel()
        lv_c = int(out["levels_climbed"].item())
    return tot_l / max(1, tot_t), lv_c


def copy_l3_to_upper_discrete(model: SeiritsuFractalLM) -> None:
    """Copies highest trained level (lv=2, i.e., L3) into unseen upper levels (lv=3..5)."""
    with torch.no_grad():
        for lv in range(3, model.config.max_fractal_levels):
            model.level_embed.weight[lv].copy_(model.level_embed.weight[2])
            model.level_bos[lv].copy_(model.level_bos[2])
            model.down_gate[lv].copy_(model.down_gate[2])
            model.pc_gate[lv].copy_(model.pc_gate[2])
            model.pc_bos[lv].copy_(model.pc_bos[2])


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" ZERO-SHOT DEPTH EXTRAPOLATION (Train L1..L3 @ seq=64 -> Test L4..L5 @ seq=256/1024)")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    tr_64, va_64, va_256, va_1024 = load_multi_length_data(tok, dev)
    cfg = make_mini_config(tok.get_vocab_size())
    cfg.max_fractal_levels = 7

    # 1. Standard Discrete Table
    set_seed(42)
    m_disc = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    train_short_only(m_disc, tr_64, steps=240, dtype=dtype)
    d_64, l64 = eval_ce(m_disc, va_64, dtype)
    d_256, l256 = eval_ce(m_disc, va_256, dtype)
    d_256_cap, _ = eval_ce(m_disc, va_256, dtype, max_depth=3)
    d_1024, l1024 = eval_ce(m_disc, va_1024, dtype)
    d_1024_cap, _ = eval_ce(m_disc, va_1024, dtype, max_depth=3)
    print(
        f"[0. Discrete (Untrained L4+)] seq64(L{l64})={d_64:.4f} | "
        f"seq256(L{l256})={d_256:.4f} (L4+ gain={d_256 - d_256_cap:+.4f}) | "
        f"seq1024(L{l1024})={d_1024:.4f} (L4+ gain={d_1024 - d_1024_cap:+.4f})"
    )

    # 2. Discrete + L3 Apex-Copy into L4+
    copy_l3_to_upper_discrete(m_disc)
    c_256, _ = eval_ce(m_disc, va_256, dtype)
    c_1024, _ = eval_ce(m_disc, va_1024, dtype)
    print(
        f"[1. Discrete (L3 Apex-Copy) ] seq64(L{l64})={d_64:.4f} | "
        f"seq256(L{l256})={c_256:.4f} (L4+ gain={c_256 - d_256_cap:+.4f}) | "
        f"seq1024(L{l1024})={c_1024:.4f} (L4+ gain={c_1024 - d_1024_cap:+.4f})"
    )

    # 3. Continuous Fourier Scale Embedding
    set_seed(42)
    m_cont = ContinuousScaleSeiritsuLM(cfg).to(device=dev, dtype=dtype)
    train_short_only(m_cont, tr_64, steps=240, dtype=dtype)
    f_64, _ = eval_ce(m_cont, va_64, dtype)
    f_256, _ = eval_ce(m_cont, va_256, dtype)
    f_256_cap, _ = eval_ce(m_cont, va_256, dtype, max_depth=3)
    f_1024, _ = eval_ce(m_cont, va_1024, dtype)
    f_1024_cap, _ = eval_ce(m_cont, va_1024, dtype, max_depth=3)
    print(
        f"[2. Continuous Fourier Scale] seq64(L{l64})={f_64:.4f} | "
        f"seq256(L{l256})={f_256:.4f} (L4+ gain={f_256 - f_256_cap:+.4f}) | "
        f"seq1024(L{l1024})={f_1024:.4f} (L4+ gain={f_1024 - f_1024_cap:+.4f})"
    )
    print("==========================================================================")


if __name__ == "__main__":
    main()
