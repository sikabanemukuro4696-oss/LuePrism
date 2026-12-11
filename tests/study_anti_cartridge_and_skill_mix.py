r"""Experiment: Negative Anti-Cartridge Subtraction (`-beta * M_bad`, ZERO RLHF/DPO) & 0.05ms Skill Mixing.

Tests two brand-new linear-algebra OS capabilities on `Mini-Hoshiakari-Local` (RTX 5060 Ti):
  - Test A1 (Base Anti-Habit Suppression): Mint an Anti-Cartridge `M_bad` on a continuation the
    base model naturally emits, then SUBTRACT `-beta * M_bad` (`0.05ms`) to suppress that exact
    output with ZERO RLHF/DPO while keeping general-language `Anchor KL` tiny!
  - Test A2 (Contrastive Steering `M_good - beta * M_bad`): Boost `P(good) / P(bad)` margin cleanly.
  - Test B (0.05ms Multi-Skill Vector Composition `M_A + M_B`): Compose 2 independent facts into
    1 single matrix and verify verbatim live Japanese generation for BOTH simultaneously!
"""

from __future__ import annotations

import time

import torch

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import ANCHORS, DEFAULT_TOK


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    eng.bank.fit_anchor_covariance(ANCHORS)

    print("==========================================================================")
    print(" EXPERIMENT: ANTI-CARTRIDGE SUBTRACTION (-M_bad) & 0.05ms SKILL MIXING")
    print("==========================================================================")

    # --- TEST A1: Suppress a base model's own natural continuation via -beta * M_bad ---
    prompt_a1 = "日本の首都は"
    base_out, _ = eng.generate(prompt_a1, max_new_tokens=16, auto_route_top_k=0, stop_strings=["。"])
    bad_full = prompt_a1 + base_out.strip()
    ce_bad_base = eng.bank.evaluate_texts([bad_full], None)
    print(f"\n--- [TEST A1: ZERO-RLHF ANTI-CARTRIDGE SUPPRESSION] ---")
    print(f"  Prompt          : {prompt_a1!r}")
    print(f"  Base Output     : {base_out.strip()!r} (CE={ce_bad_base:.2f})")

    m_bad = eng.bank.mint_pareto_cartridge("anti_habit", [bad_full] * 5, domain="anti", target_max_kl=0.005)
    M_bad = eng.bank.matrices["anti_habit"]
    print(f"  Minted M_bad in : {m_bad.mint_time_ms:.1f} ms")

    for beta in (0.5, 1.0, 2.0):
        M_neg = -beta * M_bad
        ce_after = eng.bank.evaluate_texts([bad_full], M_neg)
        eng.bank.adapter.M = M_neg
        kl = eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps)
        # Live generation with M_neg directly attached
        out_neg, _ = eng.generate(prompt_a1, max_new_tokens=16, M_eff=M_neg, stop_strings=["。"])
        suppressed = (out_neg.strip() != base_out.strip())
        print(
            f"  beta={beta:3.1f} (-M_bad) | Bad CE: {ce_bad_base:5.2f} -> {ce_after:5.2f} ({ce_after-ce_bad_base:+6.2f}) | "
            f"KL={kl:.5f} | Suppressed={suppressed} | Out={out_neg.strip()[:28]!r}"
        )

    # --- TEST A2: Contrastive Steering (M_good - beta * M_wrong) ---
    print("\n--- [TEST A2: CONTRASTIVE STEERING (M_good - beta * M_wrong)] ---")
    q_sat = "人工衛星ゼフィールの軌道高度は"
    good_fact = "人工衛星ゼフィールの軌道高度は42164キロメートルである。"
    wrong_fact = "人工衛星ゼフィールの軌道高度は35786キロメートルである。"
    eng.bank.mint_pareto_cartridge("sat_good", [good_fact] * 5, target_max_kl=0.005)
    eng.bank.mint_pareto_cartridge("sat_wrong", [wrong_fact] * 5, target_max_kl=0.005)
    M_g = eng.bank.matrices["sat_good"]
    M_w = eng.bank.matrices["sat_wrong"]

    for beta in (0.0, 0.5, 1.0):
        M_c = M_g - beta * M_w
        ce_g = eng.bank.evaluate_texts([good_fact], M_c)
        ce_w = eng.bank.evaluate_texts([wrong_fact], M_c)
        eng.bank.adapter.M = M_c
        kl = eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps)
        out_c, _ = eng.generate(q_sat, max_new_tokens=20, M_eff=M_c, stop_strings=["。"])
        print(
            f"  M_good - {beta:.1f}*M_wrong | Good CE={ce_g:5.2f} | Wrong CE={ce_w:5.2f} | "
            f"Margin={ce_w-ce_g:+6.2f} | KL={kl:.5f} | Out={out_c.strip()!r}"
        )

    # --- TEST B: 0.05ms Multi-Skill Vector Composition (M_A + M_B) ---
    print("\n--- [TEST B: 0.05ms MULTI-SKILL VECTOR COMPOSITION (M_A + M_B)] ---")
    fact_b = "フラクタル星律の学習高速化倍率は4.28倍である。"
    eng.bank.mint_pareto_cartridge("speed_fact", [fact_b] * 5, target_max_kl=0.005)
    M_mix, mix_ms = eng.bank.compose({"sat_good": 1.0, "speed_fact": 1.0})
    eng.bank.adapter.M = M_mix
    kl_mix = eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps)
    out_1, _ = eng.generate("人工衛星ゼフィールの軌道高度は", max_new_tokens=20, M_eff=M_mix, stop_strings=["。"])
    out_2, _ = eng.generate("フラクタル星律の学習高速化倍率は", max_new_tokens=20, M_eff=M_mix, stop_strings=["。"])
    print(f"  Composed M_mix in {mix_ms:.4f} ms | Anchor KL = {kl_mix:.5f}")
    print(f"  Q1 (Orbit) -> {out_1.strip()!r} (Hit={'42164' in out_1})")
    print(f"  Q2 (Speed) -> {out_2.strip()!r} (Hit={'4.28' in out_2})")


if __name__ == "__main__":
    main()
