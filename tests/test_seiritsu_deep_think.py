"""Unit & Simulation Tests for SeiritsuDeepThinkController (DeepConf + s1 + RCPD + Burst Guard)."""

from __future__ import annotations

import torch

from lueprism.core.seiritsu_deep_think import (
    BranchState,
    DeepThinkConfig,
    SeiritsuDeepThinkController,
    compute_token_confidence,
)


def test_token_confidence_metric() -> None:
    # Sharp peaked distribution -> confidence near 1.0
    sharp = torch.zeros(100)
    sharp[42] = 12.0
    c_sharp = compute_token_confidence(sharp)

    # Flat uniform uncertain distribution -> confidence near 0.0
    flat = torch.zeros(100)
    c_flat = compute_token_confidence(flat)
    print(f"[1] Token Confidence: sharp={c_sharp:.3f} vs uniform={c_flat:.3f}")
    assert c_sharp > 0.95 and c_flat < 0.05


def test_s1_budget_forcing_and_rcpd_and_burst() -> None:
    cfg = DeepThinkConfig(
        min_think_tokens=32,
        max_wait_injections=2,
        rcpd_patience=4,
        late_backtrack_max_burst=3,
    )
    ctrl = SeiritsuDeepThinkController(cfg)
    END_THINK = 999

    # A. s1 Budget Forcing: premature </think> at token 10 -> INJECT_WAIT (twice), then FINISH_THINK
    b_short = BranchState(branch_id=0, tokens=[1] * 10, token_confs=[0.85] * 10)
    assert ctrl.check_branch_action(b_short, END_THINK, END_THINK, True, 4) == "INJECT_WAIT"
    assert ctrl.check_branch_action(b_short, END_THINK, END_THINK, True, 4) == "INJECT_WAIT"
    assert ctrl.check_branch_action(b_short, END_THINK, END_THINK, True, 4) == "FINISH_THINK"

    # B. RCPD Early-Exit: </think> in top-3 for 4 consecutive steps past min_think_tokens -> STOP_OVERTHINK
    b_rcpd = BranchState(branch_id=1, tokens=[1] * 40, token_confs=[0.90] * 40)
    actions = [ctrl.check_branch_action(b_rcpd, 5, END_THINK, True, 4) for _ in range(4)]
    assert actions == ["CONTINUE", "CONTINUE", "CONTINUE", "STOP_OVERTHINK"]

    # C. Shape of Overthinking: Late clustered backtrack burst -> STOP_OVERTHINK
    b_burst = BranchState(
        branch_id=2,
        tokens=[1] * 80,
        token_confs=[0.75] * 80,
        text="Wait, is that right? Actually no, hold on, let me recheck... 待て、いや、おかしいな",
    )
    assert ctrl.check_branch_action(b_burst, 5, END_THINK, False, 4) == "STOP_OVERTHINK"
    print("[2] s1 Budget Forcing + RCPD Early-Exit + Late Backtrack-Burst Guard: ALL PASS")


def test_deepconf_16branch_online_pruning_and_voting() -> None:
    """Simulates 16 parallel branches where 12 branches are noisy/wrong (low conf) and 4 are sharp/right!"""
    cfg = DeepThinkConfig(
        num_branches=16,
        window_size=16,
        online_kill_threshold=0.40,
        min_tokens_before_kill=24,
        min_surviving_branches=4,
    )
    ctrl = SeiritsuDeepThinkController(cfg)

    branches = [BranchState(branch_id=i) for i in range(16)]
    full_budget = 16 * 120  # 1,920 tokens without DeepConf pruning
    actual_tokens = 0

    for step in range(120):
        alive_now = sum(1 for b in branches if b.alive)
        for b in branches:
            if not b.alive:
                continue
            # Branches 0..3: sharp confident reasoning -> correct answer "420億円"
            # Branches 4..15: noisy confused reasoning -> wrong answer "400億円" (12 vs 4 naive majority!)
            conf = 0.90 if b.branch_id < 4 else 0.22
            b.tokens.append(10 + step)
            b.token_confs.append(conf)
            actual_tokens += 1
            act = ctrl.check_branch_action(b, 10 + step, 999, False, alive_now)
            if act == "KILL_LOW_CONF":
                b.alive = False
                b.killed_reason = "low_conf"
                alive_now -= 1

    for b in branches:
        b.extracted_answer = "420億円" if b.branch_id < 4 else "400億円"

    token_savings_pct = 100.0 * (full_budget - actual_tokens) / full_budget
    res = ctrl.aggregate_deepconf_vote(branches)
    print(
        f"[3] DeepConf 16-Branch Simulation: pruned={res['pruned']}/16 | surviving={res['surviving']} "
        f"| token_savings=-{token_savings_pct:.1f}% ({full_budget} -> {actual_tokens} tok) "
        f"| winner='{res['winner']}' (share={res['confidence_share']*100:.1f}%) "
        f"[beat naive 12-vs-4 wrong majority!]"
    )
    assert res["winner"] == "420億円"
    assert res["pruned"] == 12
    assert token_savings_pct > 55.0


if __name__ == "__main__":
    test_token_confidence_metric()
    test_s1_budget_forcing_and_rcpd_and_burst()
    test_deepconf_16branch_online_pruning_and_voting()
    print("\nALL SEIRITSU DEEPTHINK CONTROLLER TESTS PASSED!")
