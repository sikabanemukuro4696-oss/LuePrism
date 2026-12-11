"""Dr. GRPO + DAPO (Clip-Higher) + Search-R1 Loss Masking + Absolute Zero (AZR) RLVR Engine.

Synthesizes the top 2025 RLVR intelligence breakthroughs for Seiritsu (星律) / Tsukiakari:
  1. **Dr. GRPO** (arXiv:2503.xxxxx): Removes std-dev denominator (`A_i = r_i - mean(r)`)
     to eliminate response-length bias and difficulty distortion.
  2. **DAPO** (arXiv:2503.14476):
       - Asymmetric **Clip-Higher** (`eps_low = 0.20, eps_high = 0.28`) to prevent entropy collapse.
       - **Dynamic Sampling**: automatically skips degenerate groups (`all r == 1` or `all r == 0`).
  3. **Search-R1 / ReTool Loss Masking** (arXiv:2503.09516 / 2504.11536):
       - Masks out `<retrieved>...</retrieved>` (LuePrism 2M-SSD) and `<python_out>...</python_out>`
         environment tokens so RL gradients ONLY update the model's own reasoning & tool calls!
  4. **Absolute Zero Reasoner (AZR)** (May 2025):
       - Zero-human-data self-play curriculum (`deduction`, `abduction`, `induction`) verified
         by an exact sandboxed Python evaluator + learnability reward peaking at 50% pass rate!
"""

from __future__ import annotations

import ast
import operator
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ==============================================================================
# 1. Dr. GRPO + DAPO (Clip-Higher) + Search-R1 Masked RLVR Loss
# ==============================================================================


def compute_dr_grpo_dapo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    rewards: torch.Tensor,
    trainable_mask: torch.Tensor,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    max_seq_norm: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Exact Dr. GRPO + DAPO Clip-Higher + Search-R1 Retrieved-Token Masked Policy Loss.

    Args:
      policy_logprobs : [G, T] current policy log P(y_t | y_{<t}, x) for G group rollouts
      old_logprobs    : [G, T] detached rollout logprobs
      rewards         : [G] exact verifiable rewards in [0.0, 1.0]
      trainable_mask  : [G, T] float/bool mask (1 = model's own reasoning/answer/tool-call,
                        0 = prompt / padding / <retrieved> SSD / <python_out> env tokens!)
      eps_low         : lower PPO clip (default 0.20)
      eps_high        : DAPO Clip-Higher upper clip (default 0.28 -> preserves exploration!)
      max_seq_norm    : constant Dr. GRPO token normalizer (eliminates length bias!)
    """
    mask = trainable_mask.float()

    # DAPO Dynamic Sampling: skip degenerate groups with zero reward variance!
    r_std = rewards.float().std(unbiased=False)
    if float(r_std.item()) < 1e-6:
        zero = (policy_logprobs * 0.0).sum()
        return {
            "loss": zero,
            "skipped_degenerate": torch.tensor(True, device=policy_logprobs.device),
            "mean_reward": rewards.float().mean().detach(),
            "mean_ratio": torch.tensor(1.0, device=policy_logprobs.device),
            "clip_frac": torch.tensor(0.0, device=policy_logprobs.device),
        }

    # Dr. GRPO Unbiased Advantage: A_i = r_i - mean(r) (NO std-dev division!)
    advantages = (rewards.float() - rewards.float().mean()).unsqueeze(-1)  # [G, 1]

    log_ratio = (policy_logprobs.float() - old_logprobs.float().detach()).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)

    # DAPO Asymmetric Clip-Higher: [1 - eps_low, 1 + eps_high]
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    per_tok_obj = torch.minimum(surr1, surr2) * mask

    # Dr. GRPO constant length normalization (avoids favoring short wrong / long right rollouts!)
    denom = float(max_seq_norm) if max_seq_norm is not None else float(mask.sum().clamp(min=1.0).item())
    loss = -per_tok_obj.sum() / max(1.0, denom)

    with torch.no_grad():
        clipped = ((ratio < (1.0 - eps_low)) | (ratio > (1.0 + eps_high))) & (mask > 0.5)
        clip_frac = clipped.float().sum() / mask.sum().clamp(min=1.0)
        mean_ratio = (ratio * mask).sum() / mask.sum().clamp(min=1.0)

    return {
        "loss": loss,
        "skipped_degenerate": torch.tensor(False, device=policy_logprobs.device),
        "mean_reward": rewards.float().mean().detach(),
        "mean_ratio": mean_ratio.detach(),
        "clip_frac": clip_frac.detach(),
    }


# ==============================================================================
# 2. Absolute Zero Reasoner (AZR) Zero-Human-Data Self-Play Environment
# ==============================================================================


@dataclass
class AZRTask:
    task_type: str       # "deduction" | "abduction" | "induction"
    prompt: str
    expected_value: int
    program_str: str


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def safe_eval_int_expr(expr: str) -> Optional[int]:
    """Zero-risk AST evaluator for integer arithmetic expressions (no arbitrary exec!)."""
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return int(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError
            return _SAFE_OPS[type(n.op)](left, right)
        raise ValueError("Unsupported AST node")

    try:
        return int(_eval(node))
    except Exception:
        return None


class AbsoluteZeroSelfPlayEnv:
    """Zero-Human-Data Self-Play Curriculum Generator & Exact Verifier (AZR, May 2025).

    Autonomously proposes verifiable `deduction`, `abduction`, and `induction` tasks
    at adaptive difficulty `level` (1..5), scores solver rollouts with exact binary
    rewards, and computes the AZR proposer learnability reward peaking at 50% pass rate!
    """

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def propose_task(self, difficulty: int = 2) -> AZRTask:
        d = max(1, min(5, difficulty))
        hi = 10 ** d
        task_type = self.rng.choice(["deduction", "abduction", "induction"])

        if task_type == "deduction":
            a = self.rng.randint(2, hi)
            b = self.rng.randint(2, max(9, hi // 2))
            c = self.rng.randint(1, hi)
            expr = f"({a} * {b}) + {c}"
            ans = (a * b) + c
            return AZRTask(
                task_type="deduction",
                prompt=f"[AZR-Deduction] Compute exact output of Python expression: `{expr}`",
                expected_value=ans,
                program_str=expr,
            )
        elif task_type == "abduction":
            # Given f(x) = m*x + b and target y, deduce hidden input x!
            m = self.rng.randint(2, 12)
            x = self.rng.randint(3, max(10, hi // 4))
            b = self.rng.randint(1, 50)
            y = m * x + b
            return AZRTask(
                task_type="abduction",
                prompt=f"[AZR-Abduction] Given `f(x) = {m}*x + {b}` and `f(x) == {y}`, find integer `x`.",
                expected_value=x,
                program_str=f"({y} - {b}) // {m}",
            )
        else:
            # Induction: infer linear rule from 3 (in, out) examples and predict next!
            m = self.rng.randint(2, 9)
            b = self.rng.randint(-15, 25)
            xs = [1, 2, 3]
            q_x = self.rng.randint(4, max(8, 2 * d + 4))
            ex_str = ", ".join(f"f({v})={m*v+b}" for v in xs)
            ans = m * q_x + b
            return AZRTask(
                task_type="induction",
                prompt=f"[AZR-Induction] Infer linear rule from `{ex_str}` and compute `f({q_x})`.",
                expected_value=ans,
                program_str=f"{m} * {q_x} + {b}",
            )

    @staticmethod
    def verify_solver_output(task: AZRTask, solver_answer_str: str) -> float:
        """Exact binary verifiable reward (1.0 if exact match, else 0.0)."""
        val = safe_eval_int_expr(solver_answer_str)
        if val is not None and val == task.expected_value:
            return 1.0
        return 0.0

    @staticmethod
    def proposer_learnability_reward(solver_rewards: List[float]) -> float:
        """AZR Proposer Reward: peaks at 1.0 when pass_rate == 0.5 (optimal learning frontier!),
        and equals 0.0 when too easy (all 1.0) or impossible (all 0.0)."""
        if not solver_rewards:
            return 0.0
        pass_rate = sum(solver_rewards) / len(solver_rewards)
        if pass_rate <= 0.0 or pass_rate >= 1.0:
            return 0.0
        return 1.0 - abs(2.0 * pass_rate - 1.0)
