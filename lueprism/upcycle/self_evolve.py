"""Online Self-Evolution Buffer (`self_evolve.py`).

Captures real-time runtime uncertainty events:
  - Parallel Thought B=8 vote splits (low consensus)
  - Evidence Gate abstentions / user corrections
  - Verified Python tool overrides

Stores them as clean ORPO `(prompt, chosen, rejected)` preference pairs in a persistent
JSONL queue (`data/self_evolve_queue.jsonl`) so the next Interleaved ORPO distillation
cycle automatically turns past failures into permanent intelligence gains!
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class SelfEvolvePair:
    prompt: str
    chosen: str
    rejected: str
    reason: str
    timestamp: float


class OnlineSelfEvolveBuffer:
    """Append-only persistent ORPO preference queue fed by live inference."""

    def __init__(self, queue_path: str | Path) -> None:
        self.queue_path = Path(queue_path)
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)

    def record_correction(self, prompt: str, chosen: str, rejected: str, reason: str = "runtime_feedback") -> SelfEvolvePair:
        pair = SelfEvolvePair(
            prompt=prompt if prompt.startswith("### 指示:") else f"### 指示:\n{prompt}\n\n### 回答:\n",
            chosen=chosen.strip(),
            rejected=rejected.strip(),
            reason=reason,
            timestamp=time.time(),
        )
        with self.queue_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")
        return pair

    def load_orpo_pairs(self) -> List[Dict[str, str]]:
        if not self.queue_path.exists():
            return []
        pairs: List[Dict[str, str]] = []
        for ln in self.queue_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                pairs.append(json.loads(ln))
        return pairs

    def count(self) -> int:
        return len(self.load_orpo_pairs())
