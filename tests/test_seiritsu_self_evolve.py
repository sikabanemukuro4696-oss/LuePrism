"""End-to-End RTX 5060 Ti Verification for SeiritsuSelfEvolve (フラクタル星律・自己改善フライホイール).

Verifies:
  1. Layer 1 Deterministic Verifier (exact/numeric/pipe targets + safe AST Python sandbox)
  2. Layer 2 Answer-to-Zero Reverse Critic on `SeiritsuFractalLM`
  3. Layer 3 Scale-Targeted Rollback Search (L5 strategy rollback -> verified win + queue harvest)
  4. Live Dr. GRPO + DAPO (Clip-Higher 0.28 + Dynamic Sampling + Search-R1 masking) on
     `SeiritsuFractalLM` (`fractal-seiritsu-150m`) + `TsukiakariMasterDataBridge` RLVR tasks!
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile

import torch
from tokenizers import Tokenizer

from lueprism.data.tsukiakari_bridge import TsukiakariMasterDataBridge
from lueprism.models.seiritsu_fractal_lm import FRACTAL_SEIRITSU_PRESETS, SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid
from lueprism.rl.seiritsu_self_evolve import (
    AnswerToZeroReverseCritic,
    DeterministicVerifier,
    ScaleTargetedRollbackSearch,
    SeiritsuSelfEvolveEngine,
)


def test_deterministic_verifier() -> None:
    print("\n=== 1. Layer 1: Deterministic Zero-Hallucination Verifier ===")
    r1 = DeterministicVerifier.verify_target("最終設定値: 120 / 認識コード: HOSHI-4412", "120|HOSHI-4412")
    assert r1.passed and r1.score == 1.0
    r2 = DeterministicVerifier.verify_target("最終設定値: 120 / コード不明", "120|HOSHI-4412")
    assert (not r2.passed) and r2.recommended_rollback_level == 2  # partial -> L2 local fix
    r3 = DeterministicVerifier.verify_target("全く関係ない回答", "120|HOSHI-4412")
    assert (not r3.passed) and r3.recommended_rollback_level == 5  # total miss -> L5 strategy reset

    py_ok = DeterministicVerifier.verify_python(
        "def fib(n):\n  a, b = 0, 1\n  for _ in range(n): a, b = b, a + b\n  return a",
        "assert fib(0) == 0 and fib(7) == 13 and fib(10) == 55",
    )
    assert py_ok.passed
    py_bad = DeterministicVerifier.verify_python("import os\nos.system('echo hi')", "assert True")
    assert (not py_bad.passed) and "Disallowed" in py_bad.reason
    print(f"  target_pass={r1.passed} | partial_rb=L{r2.recommended_rollback_level} | miss_rb=L{r3.recommended_rollback_level} | py_ok={py_ok.passed} | sandbox_block={not py_bad.passed}")


def test_rollback_and_live_dr_grpo_dapo() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    cfg = SeiritsuFractalConfig(**FRACTAL_SEIRITSU_PRESETS["fractal-seiritsu-150m"].to_dict())
    cfg.vocab_size = tok.get_vocab_size()
    model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    opt = MuonAdamWHybrid(model, muon_lr=0.01, adamw_lr=2e-4, weight_decay=0.0)

    # Check connection to Tsukiakari + Fractal RLVR task bank
    bridge = TsukiakariMasterDataBridge(r"data", include_arxiv_gold=False)
    rlvr_tasks = bridge.get_rlvr_tasks()
    print(f"\n=== 2. Connected RLVR Verifiable Task Bank: {len(rlvr_tasks):,} tasks ===")
    assert len(rlvr_tasks) >= 2000

    # Layer 2 + Layer 3: Rollback Search + Harvest
    print("\n=== 3. Layer 2 (Reverse Critic) + Layer 3 (Scale-Targeted Rollback) ===")
    critic = AnswerToZeroReverseCritic(model, tok)
    search = ScaleTargetedRollbackSearch(critic, max_attempts=3)
    tmp_dir = tempfile.mkdtemp(prefix="seiritsu_evolve_")
    q_path = os.path.join(tmp_dir, "self_evolve_queue.jsonl")
    engine = SeiritsuSelfEvolveEngine(model, tok, opt, queue_path=q_path)

    prompt = "問題: 定価 1000 円の商品を 20% 割引したあと、割引後価格に消費税 10% を加算した支払額は？"

    def simulated_candidate(p: str, rb_lv: int, fb):
        if rb_lv == 0:
            return "naive_linear", "20%引いて10%足すので10%引きの 900 円です。"
        return "exact_multiplicative", "1000 × 0.80 = 800円、800 × 1.10 = 880 円です。"

    outcome = search.solve_with_rollback(
        prompt,
        candidate_fn=simulated_candidate,
        verify_fn=lambda resp: DeterministicVerifier.verify_target(resp, "880"),
    )
    assert outcome.solved and len(outcome.attempts) == 2
    assert outcome.attempts[1].rollback_level == 5
    harvested = engine.harvest_to_queue(prompt, outcome, task_id="test_rollback_01")
    assert harvested and os.path.exists(q_path)
    saved_row = json.loads(open(q_path, encoding="utf-8").readline())
    assert "880" in saved_row["chosen"] and "900" in saved_row["rejected"]
    print(
        f"  solved={outcome.solved} in {len(outcome.attempts)} attempts "
        f"(triggered L{outcome.attempts[1].rollback_level} rollback) | harvested chosen+rejected cleanly!"
    )

    # Layer 4: Live Dr. GRPO + DAPO on RTX 5060 Ti
    print("\n=== 4. Live Dr. GRPO + DAPO Self-Evolution on RTX 5060 Ti ===")
    # 4a. Dynamic Sampling must skip zero-variance groups
    skip_res = engine.dr_grpo_dapo_step(prompt, ["880円", "880円です"], [1.0, 1.0])
    assert skip_res["skipped"] == 1.0, "Dynamic Sampling failed to skip zero-variance group!"

    # 4b. Live 8-step policy separation between verified winner vs failed branch
    cands = [
        "【最終回答】1000 × 0.80 × 1.10 = 880 円",
        "【最終回答】単純に10%引きなので 900 円",
    ]
    rewards = [1.0, 0.0]
    margins = []
    for step in range(8):
        res = engine.dr_grpo_dapo_step(prompt, cands, rewards, max_len=256)
        margins.append(res["margin"])
        if step in (0, 3, 7):
            print(
                f"  step {step+1}/8 | loss={res['loss']:.4f} | win_lp={res['win_lp']:.3f} "
                f"| lose_lp={res['lose_lp']:.3f} | margin={res['margin']:+.3f} nats"
            )
    delta_margin = margins[-1] - margins[0]
    print(f"  Win/Lose Log-Prob Margin Gain: {margins[0]:+.3f} -> {margins[-1]:+.3f} (delta={delta_margin:+.3f} nats)")
    assert delta_margin > 1.0, f"Expected strong positive RLVR margin separation, got {delta_margin}"
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_deterministic_verifier()
    test_rollback_and_live_dr_grpo_dapo()
    print("\nALL SEIRITSU SELF-EVOLVE FLYWHEEL TESTS PASSED!")
