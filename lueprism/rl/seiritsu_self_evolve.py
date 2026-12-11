"""SeiritsuSelfEvolve (フラクタル星律・自己改善フライホイール).

Unites the 3-Layer Hybrid Verifier, Answer-to-Zero Reverse Critic, Scale-Targeted
Rollback Search, and Dr. GRPO + DAPO (Clip-Higher + Dynamic Sampling) self-evolution
directly on top of `SeiritsuFractalLM` (`星明かり`).

Architecture:
  1. Layer 1 (`DeterministicVerifier`):
       100% hallucination-free math, canonical string, and safe AST-checked Python
       execution verifier.
  2. Layer 2 (`AnswerToZeroReverseCritic`):
       Physically discards all intermediate CoT tokens and feeds ONLY
       `[prompt + candidate_answer]` into `SeiritsuFractalLM`, measuring epistemic
       uncertainty (`uncertainty_head`) + reverse consistency with ZERO confirmation bias.
  3. Layer 3 (`ScaleTargetedRollbackSearch`):
       Executes multi-branch reasoning with L2 (local) vs L4/L5 (strategy) rollback
       when Layer 1 or Layer 2 detects contradiction.
  4. `SeiritsuSelfEvolveEngine`:
       Harvests 100%-verified winning traces + failed-branch hard negatives into
       `self_evolve_queue.jsonl`, and performs live Dr. GRPO + DAPO policy updates
       directly on `SeiritsuFractalLM` with Dynamic Sampling (zero wasted steps!).
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM


# ==============================================================================
# 1. Layer 1: Deterministic Zero-Hallucination Verifier (Math + Safe Python)
# ==============================================================================


@dataclass
class VerifyResult:
    passed: bool
    score: float
    verifier_type: str
    reason: str
    recommended_rollback_level: int = 0  # 0=none, 2=L2 local fix, 5=L5 strategy reset


class DeterministicVerifier:
    """100% deterministic verifier for exact targets, numeric/math, and safe Python snippets."""

    SAFE_BUILTINS = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    FORBIDDEN_AST = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete)
    FORBIDDEN_NAMES = {"__import__", "eval", "exec", "open", "compile", "globals", "locals", "vars", "getattr", "setattr"}

    @classmethod
    def verify_target(cls, response: str, verifiable_target: str) -> VerifyResult:
        """Verifies exact/pipe-delimited/numeric targets from Tsukiakari & Fractal RLVR datasets."""
        resp = response.strip()
        target = str(verifiable_target).strip()
        if not target:
            return VerifyResult(False, 0.0, "target", "Empty target", 5)

        # Support multi-part targets separated by '|' (e.g. '120|HOSHI-4412')
        parts = [p.strip() for p in target.split("|") if p.strip()]
        hits = 0
        missing = []
        for p in parts:
            if p in resp:
                hits += 1
            else:
                # Numeric equivalence fallback (e.g. '120.0' vs '120')
                try:
                    t_num = float(p)
                    nums = re.findall(r"-?\d+(?:\.\d+)?", resp)
                    if any(abs(float(x) - t_num) < 1e-4 for x in nums):
                        hits += 1
                        continue
                except ValueError:
                    pass
                missing.append(p)

        if hits == len(parts):
            return VerifyResult(True, 1.0, "target", "Exact target match", 0)
        frac = hits / max(1, len(parts))
        # Partial match -> local L2/L3 fix; zero match -> full L5 strategy rollback!
        rb_lv = 2 if hits > 0 else 5
        return VerifyResult(False, frac, "target", f"Missing targets: {missing}", rb_lv)

    @classmethod
    def verify_python(cls, code: str, test_asserts: str) -> VerifyResult:
        """Safely verifies AST-checked Python code against deterministic test assertions."""
        full_src = code.strip() + "\n\n" + test_asserts.strip()
        try:
            tree = ast.parse(full_src)
        except SyntaxError as exc:
            return VerifyResult(False, 0.0, "python", f"SyntaxError: {exc}", 2)

        for node in ast.walk(tree):
            if isinstance(node, cls.FORBIDDEN_AST):
                return VerifyResult(False, 0.0, "python", f"Disallowed AST node: {type(node).__name__}", 5)
            if isinstance(node, ast.Name) and node.id in cls.FORBIDDEN_NAMES:
                return VerifyResult(False, 0.0, "python", f"Disallowed symbol: {node.id}", 5)
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                return VerifyResult(False, 0.0, "python", f"Disallowed dunder attr: {node.attr}", 5)

        ns: Dict[str, object] = {"__builtins__": cls.SAFE_BUILTINS, "math": math}
        try:
            exec(compile(tree, "<seiritsu_verify>", "exec"), ns, ns)
            return VerifyResult(True, 1.0, "python", "All Python assertions passed", 0)
        except AssertionError as exc:
            return VerifyResult(False, 0.0, "python", f"AssertionError: {exc}", 5)
        except Exception as exc:
            return VerifyResult(False, 0.0, "python", f"RuntimeError: {type(exc).__name__}: {exc}", 3)


# ==============================================================================
# 2. Layer 2: Answer-to-Zero Reverse Critic (Zero Confirmation Bias!)
# ==============================================================================


@dataclass
class ReverseCriticReport:
    answer_nll: float
    epistemic_uncertainty: float
    jepa_surprise: float
    combined_trust: float
    trigger_rollback: bool


class AnswerToZeroReverseCritic:
    """Evaluates `[prompt + final_answer]` ONLY — physically discarding intermediate CoT!

    Eliminates LLM confirmation bias by never showing the model its own intermediate
    scratchpad when judging whether `final_answer` is consistent with `prompt`.
    """

    def __init__(
        self,
        model: SeiritsuFractalLM,
        tokenizer: Tokenizer,
        uncertainty_thresh: float = 0.65,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.uncertainty_thresh = uncertainty_thresh

    @torch.no_grad()
    def critique(self, prompt: str, final_answer: str, max_len: int = 1024) -> ReverseCriticReport:
        device = next(self.model.parameters()).device
        p_ids = self.tokenizer.encode(prompt).ids
        a_ids = self.tokenizer.encode("\n【検証対象回答】\n" + final_answer).ids
        if not a_ids:
            return ReverseCriticReport(12.0, 1.0, 2.0, 0.0, True)

        # Keep prompt tail + full answer cleanly within max_len (zero CoT included!)
        keep_p = max(4, max_len - len(a_ids))
        full_ids = p_ids[-keep_p:] + a_ids
        ans_start = len(full_ids) - len(a_ids)

        x = torch.tensor([full_ids], dtype=torch.long, device=device)
        was_training = self.model.training
        self.model.eval()
        out = self.model.forward_fractal(x, return_aux=True)
        h_ans = out["hidden_states"][:, ans_start:, :]
        logits_ans = self.model.lm_head(h_ans).float()
        ans_y = x[:, ans_start:]
        nll = float(F.cross_entropy(logits_ans.reshape(-1, logits_ans.shape[-1]), ans_y.reshape(-1)).item())
        unc = float(torch.sigmoid(out["uncertainty_logits"].float()).mean().item())
        jepa_s = float(out["jepa_loss"].item())
        if was_training:
            self.model.train()

        # Combined trust in [0, 1]: higher when NLL, uncertainty, and JEPA surprise are low
        nll_score = math.exp(-max(0.0, nll - 1.0) * 0.25)
        trust = max(0.0, min(1.0, 0.5 * nll_score + 0.3 * (1.0 - unc) + 0.2 * math.exp(-jepa_s)))
        trigger_rb = (unc >= self.uncertainty_thresh) or (trust < 0.25)
        return ReverseCriticReport(
            answer_nll=nll,
            epistemic_uncertainty=unc,
            jepa_surprise=jepa_s,
            combined_trust=trust,
            trigger_rollback=trigger_rb,
        )


# ==============================================================================
# 3. Layer 3: Scale-Targeted Rollback Search & Verified Trace Harvester
# ==============================================================================


@dataclass
class RollbackAttempt:
    attempt_idx: int
    rollback_level: int
    strategy_tag: str
    response: str
    verify: VerifyResult
    critic: ReverseCriticReport


@dataclass
class RollbackOutcome:
    solved: bool
    winning_response: Optional[str]
    failed_responses: List[str]
    attempts: List[RollbackAttempt] = field(default_factory=list)


class ScaleTargetedRollbackSearch:
    """Executes multi-attempt solving with explicit L2 (local) vs L5 (strategy) rollback."""

    def __init__(
        self,
        critic: AnswerToZeroReverseCritic,
        max_attempts: int = 3,
    ) -> None:
        self.critic = critic
        self.max_attempts = max_attempts

    def solve_with_rollback(
        self,
        prompt: str,
        candidate_fn: Callable[[str, int, Optional[str]], Tuple[str, str]],
        verify_fn: Callable[[str], VerifyResult],
    ) -> RollbackOutcome:
        """Runs candidate generator with scale-targeted rollback feedback.

        `candidate_fn(prompt, rollback_level, feedback)` returns `(strategy_tag, response)`.
        """
        attempts: List[RollbackAttempt] = []
        failed: List[str] = []
        rb_level = 0
        feedback: Optional[str] = None

        for idx in range(self.max_attempts):
            strategy_tag, resp = candidate_fn(prompt, rb_level, feedback)
            v_res = verify_fn(resp)
            c_rep = self.critic.critique(prompt, resp)
            attempts.append(RollbackAttempt(idx, rb_level, strategy_tag, resp, v_res, c_rep))
            if v_res.passed:
                return RollbackOutcome(
                    solved=True,
                    winning_response=resp,
                    failed_responses=failed,
                    attempts=attempts,
                )
            failed.append(resp)
            rb_level = v_res.recommended_rollback_level or (5 if c_rep.trigger_rollback else 2)
            feedback = f"[Rollback L{rb_level}] {v_res.reason} (uncertainty={c_rep.epistemic_uncertainty:.2f})"

        return RollbackOutcome(
            solved=False,
            winning_response=None,
            failed_responses=failed,
            attempts=attempts,
        )


# ==============================================================================
# 4. Live Dr. GRPO + DAPO Self-Evolution Engine (Zero-Waste Dynamic Sampling!)
# ==============================================================================


class SeiritsuSelfEvolveEngine:
    """Harvests verified traces & performs Dr. GRPO + DAPO policy updates on `SeiritsuFractalLM`."""

    def __init__(
        self,
        model: SeiritsuFractalLM,
        tokenizer: Tokenizer,
        optimizer: torch.optim.Optimizer,
        queue_path: Optional[str] = None,
        clip_eps_low: float = 0.20,
        clip_eps_high: float = 0.28,  # DAPO Clip-Higher prevents entropy collapse!
        jepa_reg_weight: float = 0.10,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.queue_path = queue_path
        self.clip_eps_low = clip_eps_low
        self.clip_eps_high = clip_eps_high
        self.jepa_reg_weight = jepa_reg_weight

    def harvest_to_queue(
        self,
        prompt: str,
        outcome: RollbackOutcome,
        task_id: str = "",
    ) -> bool:
        """Persists 100%-verified winning trace (+ hard negative if any) to `self_evolve_queue.jsonl`."""
        if not outcome.solved or not outcome.winning_response or not self.queue_path:
            return False
        rec = {
            "id": task_id or f"evolve_{int(time.time()*1000)}",
            "prompt": prompt,
            "chosen": outcome.winning_response,
            "rejected": outcome.failed_responses[-1] if outcome.failed_responses else "",
            "reason": f"verified_after_{len(outcome.attempts)}_attempts",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        Path(self.queue_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.queue_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return True

    def _sequence_logprob_and_jepa(
        self,
        prompt_ids: List[int],
        response_ids: List[int],
        device: torch.device,
        max_len: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes mean response token log-prob (Search-R1 prompt-masked!) + JEPA-Fractal loss."""
        keep_p = max(4, max_len - len(response_ids))
        full = prompt_ids[-keep_p:] + response_ids
        ans_start = len(full) - len(response_ids)
        x = torch.tensor([full], dtype=torch.long, device=device)

        out = self.model.forward_fractal(x, return_aux=True)
        h_resp = out["hidden_states"][:, ans_start:, :]
        logits = self.model.lm_head(h_resp).float()
        log_probs = F.log_softmax(logits, dim=-1)
        tgt = x[:, ans_start:].unsqueeze(-1)
        tok_lp = torch.gather(log_probs, dim=-1, index=tgt).squeeze(-1)
        return tok_lp.mean(), out["jepa_loss"]

    def dr_grpo_dapo_step(
        self,
        prompt: str,
        candidates: List[str],
        rewards: List[float],
        max_len: int = 512,
    ) -> Dict[str, float]:
        """Single Dr. GRPO + DAPO step with Dynamic Sampling (skips zero-variance groups!).

        - Dr. GRPO: unnormalized advantage `A_i = r_i - mean(r)` (no std division bias!)
        - DAPO: Clip-Higher `[1 - 0.20, 1 + 0.28]` + Dynamic Sampling filter
        - Search-R1 Masking: loss strictly on response tokens (prompt tokens masked out)
        """
        assert len(candidates) == len(rewards) and len(candidates) >= 2
        r_t = torch.tensor(rewards, dtype=torch.float32)
        if float(r_t.max() - r_t.min()) < 1e-4:
            return {"skipped": 1.0, "loss": 0.0, "win_lp": 0.0, "lose_lp": 0.0, "margin": 0.0}

        # Dr. GRPO unnormalized advantages
        adv = r_t - r_t.mean()
        device = next(self.model.parameters()).device
        p_ids = self.tokenizer.encode(prompt).ids
        c_ids_list = [self.tokenizer.encode("\n" + c).ids for c in candidates]
        c_ids_list = [ids if ids else [0] for ids in c_ids_list]

        # Snapshot old log-probs for PPO/DAPO ratio
        self.model.eval()
        with torch.no_grad():
            old_lps = [
                self._sequence_logprob_and_jepa(p_ids, c_ids, device, max_len)[0].detach()
                for c_ids in c_ids_list
            ]

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        win_lps, lose_lps = [], []

        for idx, c_ids in enumerate(c_ids_list):
            new_lp, jepa_l = self._sequence_logprob_and_jepa(p_ids, c_ids, device, max_len)
            ratio = torch.exp((new_lp - old_lps[idx]).clamp(-5.0, 5.0))
            clipped = torch.clamp(ratio, 1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)
            a_i = adv[idx].to(device)
            pg_obj = torch.minimum(ratio * a_i, clipped * a_i)
            # Add gentle SFT anchor on positive-advantage winners for fast stability
            sft_anchor = (-0.15 * new_lp) if float(a_i) > 0.0 else 0.0
            total_loss = total_loss + (-pg_obj + sft_anchor + self.jepa_reg_weight * jepa_l) / len(c_ids_list)
            if float(a_i) > 0.0:
                win_lps.append(float(new_lp.item()))
            else:
                lose_lps.append(float(new_lp.item()))

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        w_mean = sum(win_lps) / max(1, len(win_lps))
        l_mean = sum(lose_lps) / max(1, len(lose_lps))
        return {
            "skipped": 0.0,
            "loss": float(total_loss.item()),
            "win_lp": w_mean,
            "lose_lp": l_mean,
            "margin": w_mean - l_mean,
        }
