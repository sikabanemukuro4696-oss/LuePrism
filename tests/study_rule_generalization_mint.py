r"""Test 4: 0.25s Dual Pareto Minting for UNSEEN Code API & Symbolic Rules (Generalization Test).

Tests whether `mint_pareto_cartridge` can learn NOT just single static facts,
but unseen programming APIs / syntax patterns / transformation rules and generalize
to UNSEEN variable names & arguments!
"""

from __future__ import annotations

import torch

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import ANCHORS, DEFAULT_TOK


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    eng.bank.fit_anchor_covariance(ANCHORS)

    print("==========================================================================")
    print(" TEST 4: 0.25s DUAL PARETO RULE & UNSEEN CODE API GENERALIZATION")
    print("==========================================================================")

    # Train examples for an unseen fictional Python library `prism_ops`
    api_train = [
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(x, ratio=4) を使う。",
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(data, ratio=4) を使う。",
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(vec, ratio=4) を使う。",
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(buf, ratio=4) を使う。",
    ]
    # Unseen test prompts (different wording / unseen variable name)
    unseen_tests = [
        ("prism_opsでテンソルを圧縮する関数は ", "prism_ops.compress_l2"),
        ("prism_opsでベクトルを圧縮するには ", "prism_ops.compress_l2"),
        ("prism_ops.compress_l2(hidden, ", "ratio=4"),
    ]

    # Before minting
    print("--- [BEFORE MINTING] ---")
    for q, expected in unseen_tests:
        out, _ = eng.generate(q, max_new_tokens=20, auto_route_top_k=0)
        hit = expected in out
        print(f"  Q: {q:38s} -> {out.strip()[:45]!r} | Hit={hit}")

    # Mint rule cartridge in ~0.3s (ZERO backprop!)
    meta = eng.bank.mint_pareto_cartridge("prism_api", api_train, domain="code_api", target_max_kl=0.005)
    print(f"\nMinted `prism_api` in {meta.mint_time_ms:.1f}ms | CE {meta.ce_before:.2f}->{meta.ce_after:.2f} | KL={meta.anchor_kl:.6f}")

    # After minting (unseen prompts!)
    print("\n--- [AFTER 0.3s MINTING (UNSEEN PROMPTS)] ---")
    hits = 0
    for q, expected in unseen_tests:
        out, routed = eng.generate(q, max_new_tokens=20, auto_route_top_k=1)
        hit = expected in out
        hits += int(hit)
        print(f"  Q: {q:38s} -> {out.strip()[:45]!r} | Hit={hit} | Routed={routed}")

    print(f"\nRule/API Generalization Score: {hits}/{len(unseen_tests)}")


if __name__ == "__main__":
    main()
