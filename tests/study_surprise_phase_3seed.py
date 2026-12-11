"""Strict 3-Seed Confirmation: Baseline vs Surprise-Phase Resonance Loop (COMBO v2).

Tests whether the emergent synergy (`-0.0084 Val CE` & `-0.0153 PoisonRecovery`) observed in
`study_frontier_novelties_v2.py` holds robustly across 3 independent random seeds (42, 123, 777)
and longer training (200 steps) on real JP+EN+Code data.
"""

from __future__ import annotations

import statistics
import torch
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from tests.study_frontier_novelties import (
    TOKENIZER_PATH,
    eval_val_ce,
    load_real_batches,
    make_mini_config,
    set_seed,
)
from tests.study_frontier_novelties_v2 import ElasticSurpriseV2LM, train_with_aux


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print(f"==========================================================================")
    print(f" 3-SEED STRICT CONFIRMATION: Baseline vs Surprise-Phase Resonance (200 steps)")
    print(f"==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_real_batches(tok, seq_len=128, n_train=240, n_val=48, device=dev)
    cfg = make_mini_config(tok.get_vocab_size())

    seeds = [42, 123, 777]
    base_ces, combo_ces = [], []
    base_poisons, combo_poisons = [], []
    wins_ce, wins_poison = 0, 0

    for sd in seeds:
        # Baseline
        set_seed(sd)
        m_base = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        sec_b, tps_b = train_with_aux(m_base, train_chunks, steps=200, batch_size=8, dtype=dtype)
        b_val, _ = eval_val_ce(m_base, val_chunks, dtype=dtype, poison_middle=False)
        _, b_poi = eval_val_ce(m_base, val_chunks, dtype=dtype, poison_middle=True)

        # COMBO v2 (Surprise-Phase Resonance Loop)
        set_seed(sd)
        m_combo = ElasticSurpriseV2LM(cfg, use_phase_v2=True).to(device=dev, dtype=dtype)
        sec_c, tps_c = train_with_aux(m_combo, train_chunks, steps=200, batch_size=8, dtype=dtype)
        c_val, _ = eval_val_ce(m_combo, val_chunks, dtype=dtype, poison_middle=False)
        _, c_poi = eval_val_ce(m_combo, val_chunks, dtype=dtype, poison_middle=True)

        base_ces.append(b_val)
        combo_ces.append(c_val)
        base_poisons.append(b_poi)
        combo_poisons.append(c_poi)
        if c_val < b_val:
            wins_ce += 1
        if c_poi < b_poi:
            wins_poison += 1

        print(
            f"[Seed {sd:3d}] Base Val={b_val:.4f} (Poi={b_poi:.4f}, {tps_b:,.0f} tok/s) | "
            f"Combo Val={c_val:.4f} ({c_val - b_val:+.4f}) | "
            f"Combo Poi={c_poi:.4f} ({c_poi - b_poi:+.4f}) ({tps_c:,.0f} tok/s)"
        )

    b_mean, b_std = statistics.mean(base_ces), statistics.stdev(base_ces)
    c_mean, c_std = statistics.mean(combo_ces), statistics.stdev(combo_ces)
    bp_mean = statistics.mean(base_poisons)
    cp_mean = statistics.mean(combo_poisons)

    print("--------------------------------------------------------------------------")
    print(f"3-Seed Val CE   : Base = {b_mean:.4f} +/- {b_std:.4f} | Combo = {c_mean:.4f} +/- {c_std:.4f} | Delta = {c_mean - b_mean:+.4f} | Wins = {wins_ce}/3")
    print(f"3-Seed Poison CE: Base = {bp_mean:.4f} | Combo = {cp_mean:.4f} | Delta = {cp_mean - bp_mean:+.4f} | Wins = {wins_poison}/3")
    print("==========================================================================")


if __name__ == "__main__":
    main()
