"""Seiritsu DeepThink Controller — Training-Free Test-Time Scaling Engine.

Synthesizes the top 2025-2026 Deep Thinking breakthroughs into a unified, model-agnostic
inference controller for `星明かり` (Seiritsu), `月明かり` (Tsukiakari), and Ollama/HF LLMs:
  1. **DeepConf** (Meta AI / UCSD, arXiv:2508.15260):
       - Sliding-window token confidence monitoring (`-mean_topk_logprob` / tail confidence)
       - **Online Early-Kill**: prunes low-confidence parallel branches mid-generation
         (cuts parallel thinking token cost by 60-85%!)
       - **Confidence-Weighted Voting**: aggregates surviving branches weighted by
         `min_group_confidence` (and optional `PostGenNumericVerifier` grounding bonus!)
  2. **s1 Budget Forcing** (Stanford / UW / AI2, arXiv:2501.19393):
       - Suppresses premature `</think>` on low-confidence/underthought traces and injects
         `"Wait"` / `"検算："` (up to `max_wait_injections`) to force self-verification.
  3. **RCPD + Shape of Overthinking** (arXiv:2508.17627 / arXiv:2605.27965):
       - Detects Reasoning Completion Point (`</think>` top-rank plateau) and **late
         clustered backtrack bursts** ("Wait... Actually... Wait...") to halt unproductive
         overthinking immediately!
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


_BACKTRACK_RE = re.compile(
    r"(?i)\b(?:wait|actually|hold on|hmm|let me re-?check|no,|oops)\b"
    r"|待て|いや、|もう一度|やり直|ちょっと待|おかしいな"
)


@dataclass
class DeepThinkConfig:
    # DeepConf parameters
    num_branches: int = 8
    window_size: int = 16
    online_kill_threshold: float = 0.35   # kill branch if sliding-window confidence < threshold
    min_tokens_before_kill: int = 24
    min_surviving_branches: int = 2

    # s1 Budget Forcing (Underthinking cure)
    min_think_tokens: int = 32
    max_wait_injections: int = 2
    wait_injection_text: str = "\nWait, let me double-check: "

    # RCPD + Overthinking Burst Guard (Overthinking cure)
    max_think_tokens: int = 512
    rcpd_patience: int = 6                # stop if </think> stays in top-3 logits for N steps
    late_backtrack_window_chars: int = 240
    late_backtrack_max_burst: int = 3     # >=3 backtracks in late tail -> panic loop -> stop!


@dataclass
class BranchState:
    branch_id: int
    tokens: List[int] = field(default_factory=list)
    token_confs: List[float] = field(default_factory=list)
    text: str = ""
    alive: bool = True
    killed_reason: Optional[str] = None
    finished: bool = False
    wait_injections_used: int = 0
    rcpd_streak: int = 0
    extracted_answer: str = ""

    def window_confidence(self, window_size: int) -> float:
        if not self.token_confs:
            return 1.0
        w = self.token_confs[-window_size:]
        return sum(w) / len(w)

    def min_group_confidence(self, window_size: int) -> float:
        """DeepConf's signature metric: lowest sliding-window confidence across the trace."""
        if not self.token_confs:
            return 0.0
        n = len(self.token_confs)
        if n <= window_size:
            return sum(self.token_confs) / n
        # Sliding minimum window average
        cur = sum(self.token_confs[:window_size])
        best_min = cur / window_size
        for i in range(window_size, n):
            cur += self.token_confs[i] - self.token_confs[i - window_size]
            avg = cur / window_size
            if avg < best_min:
                best_min = avg
        return best_min


def compute_token_confidence(logits_1d: torch.Tensor, topk: int = 20) -> float:
    """DeepConf token confidence in [0, 1]: `1 - normalized_entropy(top-k)` (training-free!)."""
    probs = F.softmax(logits_1d.float(), dim=-1)
    top_p, _ = torch.topk(probs, k=min(topk, probs.numel()))
    top_p = top_p / top_p.sum().clamp(min=1e-8)
    ent = -(top_p * top_p.clamp(min=1e-8).log()).sum().item()
    max_ent = math.log(max(2, top_p.numel()))
    return max(0.0, min(1.0, 1.0 - ent / max_ent))


class SeiritsuDeepThinkController:
    """Unified DeepConf + s1 Budget Forcing + RCPD + Overthinking Burst Controller."""

    def __init__(self, config: Optional[DeepThinkConfig] = None) -> None:
        self.cfg = config or DeepThinkConfig()

    def check_branch_action(
        self,
        branch: BranchState,
        next_token_id: int,
        end_think_token_id: int,
        end_think_in_top3: bool,
        num_alive_branches: int,
    ) -> str:
        """Decide next control action for `branch` at current step.

        Returns one of:
          - `"CONTINUE"`       : accept token and keep thinking
          - `"INJECT_WAIT"`    : s1 Budget Forcing (suppress premature `</think>`, inject `"Wait"`)
          - `"STOP_OVERTHINK"` : RCPD or late backtrack burst -> force immediate `</think>`!
          - `"KILL_LOW_CONF"`  : DeepConf online pruning -> terminate weak branch early!
          - `"FINISH_THINK"`   : cleanly accept `</think>` and move to final answer
        """
        n_tok = len(branch.tokens)

        # 1. Hard budget ceiling
        if n_tok >= self.cfg.max_think_tokens:
            return "STOP_OVERTHINK"

        # 2. DeepConf Online Early-Kill (prune low-confidence parallel branches!)
        if (
            n_tok >= self.cfg.min_tokens_before_kill
            and num_alive_branches > self.cfg.min_surviving_branches
            and branch.window_confidence(self.cfg.window_size) < self.cfg.online_kill_threshold
        ):
            return "KILL_LOW_CONF"

        # 3. Shape of Overthinking: Late Clustered Backtrack Burst Detector (arXiv:2605.27965)
        if n_tok >= max(self.cfg.min_think_tokens * 2, 64):
            tail = branch.text[-self.cfg.late_backtrack_window_chars :]
            burst = len(_BACKTRACK_RE.findall(tail))
            if burst >= self.cfg.late_backtrack_max_burst:
                return "STOP_OVERTHINK"

        # 4. RCPD (Reasoning Completion Point Detector, arXiv:2508.17627)
        if end_think_in_top3 and n_tok >= self.cfg.min_think_tokens:
            branch.rcpd_streak += 1
            if branch.rcpd_streak >= self.cfg.rcpd_patience:
                return "STOP_OVERTHINK"
        else:
            branch.rcpd_streak = 0

        # 5. s1 Budget Forcing (cure Underthinking when trying to exit too early!)
        if next_token_id == end_think_token_id:
            if (
                n_tok < self.cfg.min_think_tokens
                and branch.wait_injections_used < self.cfg.max_wait_injections
            ):
                branch.wait_injections_used += 1
                return "INJECT_WAIT"
            return "FINISH_THINK"

        return "CONTINUE"

    def aggregate_deepconf_vote(
        self,
        branches: List[BranchState],
        verifier_fn: Optional[Callable[[str], float]] = None,
    ) -> Dict[str, object]:
        """DeepConf Confidence-Weighted Voting (+ optional PostGenNumericVerifier bonus!)."""
        surviving = [b for b in branches if b.alive and b.extracted_answer]
        if not surviving:
            surviving = [b for b in branches if b.extracted_answer]
        if not surviving:
            return {"winner": "", "score": 0.0, "surviving": 0, "pruned": len(branches), "votes": {}}

        vote_weights: Dict[str, float] = defaultdict(float)
        for b in surviving:
            conf_w = max(0.05, b.min_group_confidence(self.cfg.window_size))
            ver_mult = verifier_fn(b.extracted_answer) if verifier_fn is not None else 1.0
            vote_weights[b.extracted_answer] += conf_w * ver_mult

        winner, best_score = max(vote_weights.items(), key=lambda kv: kv[1])
        total_w = max(1e-8, sum(vote_weights.values()))
        pruned_count = sum(1 for b in branches if not b.alive)
        return {
            "winner": winner,
            "confidence_share": best_score / total_w,
            "surviving": len(surviving),
            "pruned": pruned_count,
            "votes": dict(vote_weights),
        }
