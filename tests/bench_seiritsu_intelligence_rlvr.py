"""RTX 5060 Ti Verification for Seiritsu Intelligence Upgrades:
  1. RHO-1 Selective Language Modeling (`rho1_keep_ratio=0.60`) with Top-64 Teacher KD
  2. Dr. GRPO + DAPO (Clip-Higher + Dynamic Sampling) + Search-R1 Retrieved-Token Masking
  3. Absolute Zero Reasoner (AZR) Zero-Human-Data Self-Play Curriculum & Exact Verifier
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    HoshiakariNativePHOTON,
)
from lueprism.optim.muon import MuonAdamWHybrid
from lueprism.rl.seiritsu_rlvr_azr import (
    AbsoluteZeroSelfPlayEnv,
    compute_dr_grpo_dapo_loss,
)


def test_1_rho1_selective_loss(device: str, dtype: torch.dtype) -> None:
    print(f"=== [1] RHO-1 Selective Language Modeling (`rho1_keep_ratio=0.60`) on {device.upper()} ===")
    cfg = SEIRITSU_PRESETS["seiritsu-150m-dev"]
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    opt = MuonAdamWHybrid(model, muon_lr=0.01, adamw_lr=3e-4)

    torch.manual_seed(42)
    x = torch.randint(10, 2000, (2, 128), device=device)
    t_idx = torch.randint(0, cfg.vocab_size, (2, 128, 64), device=device)
    t_idx[:, :, 0] = x
    t_logits = torch.randn(2, 128, 64, device=device, dtype=dtype)
    t_logits[:, :, 0] = 6.0

    l0 = None
    for s in range(8):
        opt.zero_grad(set_to_none=True)
        res = model.compute_training_loss(
            x,
            teacher_topk_logits=t_logits,
            teacher_topk_indices=t_idx,
            kd_weight=0.7,
            rec_weight=0.2,
            parallel_l1_weight=0.25,
            rho1_keep_ratio=0.60,
            loss_chunk_size=128,
        )
        res["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s == 0:
            l0 = float(res["ce_loss"].item())
    l_end = float(res["ce_loss"].item())
    print(f"  RHO-1 Top-60% Excess-Loss + Top-64 KD (8 steps): active_ce {l0:.3f} -> {l_end:.3f} (zero NaN!)")
    assert torch.isfinite(res["loss"]) and l_end < l0


def test_2_azr_and_dr_grpo_dapo(device: str, dtype: torch.dtype) -> None:
    print(f"\n=== [2] AZR Self-Play + Dr. GRPO + DAPO (Clip-Higher) + Search-R1 Masking on {device.upper()} ===")
    env = AbsoluteZeroSelfPlayEnv(seed=7)

    # Verify all 3 AZR zero-data task families + exact verifier + learnability reward
    seen_types = set()
    for _ in range(12):
        t = env.propose_task(difficulty=2)
        seen_types.add(t.task_type)
        assert env.verify_solver_output(t, str(t.expected_value)) == 1.0
        assert env.verify_solver_output(t, str(t.expected_value + 1)) == 0.0
    assert seen_types == {"deduction", "abduction", "induction"}
    assert env.proposer_learnability_reward([1.0, 1.0, 0.0, 0.0]) == 1.0
    assert env.proposer_learnability_reward([1.0, 1.0, 1.0, 1.0]) == 0.0
    assert env.proposer_learnability_reward([0.0, 0.0, 0.0, 0.0]) == 0.0
    sample_t = env.propose_task(difficulty=3)
    print(f"  AZR Sample Task: {sample_t.prompt} -> exact_truth={sample_t.expected_value}")

    # Real GPU policy optimization step with Dr. GRPO + DAPO Clip-Higher + Search-R1 Masking!
    cfg = SEIRITSU_PRESETS["seiritsu-150m-dev"]
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    opt = MuonAdamWHybrid(model, muon_lr=0.005, adamw_lr=2e-4)

    # Group of G=4 rollouts (length 64):
    #   tokens  0..15 : prompt (mask=0)
    #   tokens 16..31 : <retrieved> 2M-SSD env output (Search-R1 mask=0!)
    #   tokens 32..63 : model's own reasoning + answer (mask=1!)
    torch.manual_seed(99)
    rollouts = torch.randint(10, 2000, (4, 64), device=device)
    trainable_mask = torch.zeros(4, 64, device=device)
    trainable_mask[:, 32:] = 1.0

    # Verify DAPO Dynamic Sampling skips degenerate all-1.0 group
    with torch.no_grad():
        h_init = model.forward_hier(rollouts, latent_think_steps=1, return_aux=False)["hidden_states"]
        logp_init = F.log_softmax(model.lm_head(h_init).float(), dim=-1)
        old_lp = torch.gather(logp_init, -1, rollouts.unsqueeze(-1)).squeeze(-1)

    deg = compute_dr_grpo_dapo_loss(old_lp, old_lp, torch.ones(4, device=device), trainable_mask)
    assert bool(deg["skipped_degenerate"].item()) is True

    # Non-degenerate group: rollouts 0 & 1 solved AZR task (r=1.0), rollouts 2 & 3 failed (r=0.0)
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0], device=device)
    win_lp_before = (old_lp[:2, 32:].mean()).item()
    lose_lp_before = (old_lp[2:, 32:].mean()).item()

    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        h = model.forward_hier(rollouts, latent_think_steps=1, return_aux=False)["hidden_states"]
        logp_all = F.log_softmax(model.lm_head(h).float(), dim=-1)
        cur_lp = torch.gather(logp_all, -1, rollouts.unsqueeze(-1)).squeeze(-1)
        rl_out = compute_dr_grpo_dapo_loss(
            policy_logprobs=cur_lp,
            old_logprobs=old_lp,
            rewards=rewards,
            trainable_mask=trainable_mask,
            eps_low=0.20,
            eps_high=0.28,
            max_seq_norm=128.0,
        )
        rl_out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    with torch.no_grad():
        h_after = model.forward_hier(rollouts, latent_think_steps=1, return_aux=False)["hidden_states"]
        logp_after = F.log_softmax(model.lm_head(h_after).float(), dim=-1)
        new_lp = torch.gather(logp_after, -1, rollouts.unsqueeze(-1)).squeeze(-1)
    win_lp_after = (new_lp[:2, 32:].mean()).item()
    lose_lp_after = (new_lp[2:, 32:].mean()).item()

    print(
        f"  Dr.GRPO+DAPO (6 steps, Search-R1 masked): "
        f"Winner logP {win_lp_before:.3f} -> {win_lp_after:.3f} ({win_lp_after - win_lp_before:+.3f}) | "
        f"Loser logP {lose_lp_before:.3f} -> {lose_lp_after:.3f} ({lose_lp_after - lose_lp_before:+.3f})"
    )
    assert win_lp_after > win_lp_before and (win_lp_after - lose_lp_after) > (win_lp_before - lose_lp_before)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    test_1_rho1_selective_loss(dev, dt)
    test_2_azr_and_dr_grpo_dapo(dev, dt)
    print("\nALL SEIRITSU INTELLIGENCE & RLVR/AZR UPGRADES PASSED ON RTX 5060 Ti!")
