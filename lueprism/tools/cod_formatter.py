"""Chain-of-Draft (CoD) + TokenSkip + CODI Triplet Formatter for Seiritsu (星律) Stage B.

Based on:
  - Chain of Draft (Zoom, 2025): minimalist <=5-8 word/equation steps (-60% to -80% tokens)
  - TokenSkip (EMNLP 2025): strips low-information filler while preserving 100% math/entities
  - CODI (EMNLP 2025): builds `(question_answer, full_cot, answer)` triplets for L3 latent
    self-distillation!
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


_JP_FILLERS = [
    r"まず(?:最初に|はじめに)?[、,]?",
    r"次に[、,]?",
    r"したがって[、,]?",
    r"よって[、,]?",
    r"つまり[、,]?",
    r"ここで[、,]?",
    r"それでは[、,]?",
    r"ステップ\s*\d+\s*[:：]?",
    r"(?:を|と)?考え(?:てみ)?(?:ましょう|ます)[。．]?",
    r"(?:を|と)?計算し(?:てみ)?(?:ましょう|ます)[。．]?",
    r"(?:を|と)?確認し(?:てみ)?(?:ましょう|ます)[。．]?",
    r"(?:を|と)?求め(?:るために|てみ(?:ましょう|ます))[。．]?",
    r"最終的な(?:答え|回答)は",
    r"が最終的な(?:答え|回答)(?:です)?",
    r"以上(?:より|から)[、,]?",
    r"全体の|削減率である|論文|従来が|改良後は|の短縮",
    r"(?:になり|となり)(?:ます|ました)",
    r"(?:です|でした|ます|ました)$",
]

_EN_FILLERS = [
    r"(?i)\blet'?s think step by step[.:\s]*",
    r"(?i)\bfirst(?:ly)?,?\s+(?:we\s+(?:need\s+to|can|should)\s+)?",
    r"(?i)\bnext,?\s+(?:we\s+(?:need\s+to|can|should)\s+)?",
    r"(?i)\bthen,?\s+(?:we\s+(?:need\s+to|can|should)\s+)?",
    r"(?i)\btherefore,?\s+(?:the\s+final\s+answer\s+is\s+)?",
    r"(?i)\bstep\s*\d+\s*[:.]\s*",
    r"(?i)\bso\s+we\s+(?:get|have|find|obtain)\s+",
    r"(?i)\bthis\s+means\s+(?:that\s+)?",
    r"(?i)\bin\s+conclusion,?\s+",
    r"(?i)\b(?:we\s+)?(?:identify|multiply|divide|add|subtract)\s+the\s+[a-z\s]+?(?:which\s+is|by\s+the\s+[a-z\s]+?of)\s+",
    r"(?i)\bthe\s+final\s+answer\s+is\s+",
]

_FILLER_RE = re.compile("|".join(_JP_FILLERS + _EN_FILLERS))
_NUM_OR_EQ_RE = re.compile(r"[\d=+\-*/÷×%<>]|arXiv:|MED-|[A-Z]{2,}-\d+")
_EQ_EXTRACT_RE = re.compile(r"\d[\d.,]*\s*[×*÷/+\-]\s*\d[\d.,]*\s*=\s*\d[\d.,]*(?:[A-Za-z%/億円万円円]+)?")


def compress_to_chain_of_draft(verbose_cot: str, max_step_chars: int = 36) -> str:
    """Compresses a verbose Japanese/English CoT trace into true Chain-of-Draft shorthand.

    Preserves 100% of numbers, equations, units, and entity codes while stripping verbose prose.
    """
    lines = [ln.strip() for ln in re.split(r"[\n。．]+|(?<=\D)\.\s+", verbose_cot) if ln.strip()]
    draft_steps: List[str] = []
    seen_vals: set[str] = set()

    for ln in lines:
        # If line contains an explicit equation (`a * b = c`), keep ONLY the compact equation!
        eqs = _EQ_EXTRACT_RE.findall(ln)
        if eqs:
            for eq in eqs:
                eq_c = re.sub(r"\s+", "", eq)
                if eq_c not in seen_vals:
                    draft_steps.append(eq_c)
                    seen_vals.add(eq_c)
            continue

        cleaned = _FILLER_RE.sub("", ln).strip(" 、,.:;-をはがの")
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned or cleaned in seen_vals:
            continue
        if _NUM_OR_EQ_RE.search(cleaned):
            # Deduplicate final restatement if the exact number already appeared in an equation
            if any(cleaned in prev for prev in seen_vals):
                continue
            draft_steps.append(cleaned)
            seen_vals.add(cleaned)
        elif len(cleaned) <= max_step_chars:
            draft_steps.append(cleaned)
            seen_vals.add(cleaned)

    return " ; ".join(draft_steps) if draft_steps else verbose_cot[:max_step_chars]


def build_codi_triplet(question: str, verbose_cot: str, answer: str) -> Dict[str, str]:
    """Builds a CODI Self-Distillation + CoD training record."""
    cod = compress_to_chain_of_draft(verbose_cot)
    return {
        "question_answer": f"Q: {question}\nA: {answer}",
        "cod_prompt_target": f"Q: {question}\nDraft: {cod}\nA: {answer}",
        "full_cot": f"Q: {question}\nThought: {verbose_cot}\nA: {answer}",
        "answer": f"A: {answer}",
        "cod_draft": cod,
    }
