r"""Summit Showdown: Current Champion `MuonAdamWHybrid` vs `Classical Mechanics Mech-3` (RTX 5060 Ti).

Strict apples-to-apples single-epoch comparison (52M, 150 steps, seq=256, bs=8):
  1. AdamW Baseline (lr=1.5e-3)
  2. Current 4B Champion: `MuonAdamWHybrid` (muon_lr=0.02, adamw_lr=1.5e-3, ns_steps=3)
  3. Challenger: `Mech-3` (Normal-Mode r=d/4 + Hierarchical Mass Tensor + Symplectic Leapfrog, lr=1.5e-3)
  4. Challenger (Low-LR / Tuned): `Mech-3` with `update_proj_every=100` (faster SVD amortized!)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_classical_mechanics_optim import ClassicalMechanicsOptimizer

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d).ids)
        ids.append(0)
    seq_len = 256
    chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    all_chunks = torch.tensor(chunks, dtype=torch.long)
    val_chunks = all_chunks[-64:].to(dev)
    tr_chunks = all_chunks[:-64]

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, return_aux=False)["hidden_states"]).float()
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" SUMMIT SHOWDOWN: MuonAdamWHybrid (4B Champ) vs Classical Mechanics Mech-3")
    print("==========================================================================")

    def run_exp(label: str, mode: str) -> tuple:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)

        opt = None
        opt_mech = None
        if mode == "adamw":
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)
        elif mode == "muon":
            opt = MuonAdamWHybrid(m, muon_lr=0.02, adamw_lr=1.5e-3, weight_decay=0.02, ns_steps=3)
        elif mode == "mech3_50":
            opt_mech = ClassicalMechanicsOptimizer(
                m, lr=1.5e-3, wd=0.02, use_symplectic=True, use_hier_mass=True, use_normal_modes=True, update_proj_every=50
            )
        elif mode == "mech3_100":
            opt_mech = ClassicalMechanicsOptimizer(
                m, lr=1.5e-3, wd=0.02, use_symplectic=True, use_hier_mass=True, use_normal_modes=True, update_proj_every=100
            )

        steps, bs = 150, 8
        n_tr = tr_chunks.shape[0]
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val50 = 0.0

        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / 30.0)) if step > 120 else 1.0)
            if opt is not None:
                for pg in opt.param_groups:
                    base = 0.02 if pg.get("use_muon", False) else 1.5e-3
                    pg["lr"] = base * sc
                opt.zero_grad(set_to_none=True)
            else:
                opt_mech.set_lr(1.5e-3 * sc)
                opt_mech.zero_grad()

            start = (step * bs) % max(1, n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                lg = m.lm_head(h).float()
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if opt is not None:
                opt.step()
            else:
                opt_mech.step()

            if step == 49:
                val50 = eval_val(m)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        val150 = eval_val(m)
        ppl150 = math.exp(min(20.0, val150))
        print(
            f"{label:32s} | Val50={val50:6.4f} | Val150={val150:6.4f} (PPL={ppl150:5.2f}) "
            f"| {dt:5.1f}s ({tps:7,.0f} tok/s) | VRAM={peak_gb:.2f}GB",
            flush=True,
        )
        return (label, val50, val150, ppl150, dt, tps, peak_gb)

    r_adam = run_exp("1. AdamW (Standard)", "adamw")
    r_muon = run_exp("2. MuonAdamWHybrid (4B Champ)", "muon")
    r_m50 = run_exp("3. Mech-3 (SVD every 50)", "mech3_50")
    r_m100 = run_exp("4. Mech-3 (SVD every 100)", "mech3_100")

    print("\n--- SUMMIT DELTA vs MuonAdamWHybrid ---")
    for r in (r_m50, r_m100):
        print(f"  {r[0]:32s} | dVal150 vs Muon = {r[2] - r_muon[2]:+.4f} | PPL={r[3]:.2f} vs {r_muon[3]:.2f}")


if __name__ == "__main__":
    main()
