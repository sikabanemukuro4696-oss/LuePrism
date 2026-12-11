"""High-Purity Knowledge & Reasoning Curator for `LuePrism` NVMe SSD Knowledge Banks.

Filters raw noisy corpora (academic papers, textbooks, technical docs, code) into ultra-high-purity
"thinking-fuel" paragraphs BEFORE encoding into L2 SSD Knowledge Cartridges:
  1. Structural Boilerplate Filter: strips References/Bibliography, Acknowledgements, grant blurbs,
     copyright headers, and garbled OCR/LaTeX fragments.
  2. Reasoning & Causal Density Scorer: prioritizes definitions, theorems, proofs, causal chains
     (`therefore/implies/however/ゆえに/したがって/定理/証明`), equations, and quantitative trade-offs.
  3. Information-Surprise Scorer (Titans-inspired): prunes generic cliché intros ("In recent years...")
     while retaining rare domain mechanisms and concrete experimental evidence.
  4. Fast Shingle Near-Duplicate Deduplication: removes redundant Abstract/Intro/Conclusion repeats.
  5. Tiered Output (`GOLD_CORE` / `SILVER_SUPPORT` / `PRUNED`) + transparent audit report.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Set, Tuple

from lueprism.core.photon_l2_ssd_bank import _extract_terms


# Boilerplate / low-value section patterns to strip immediately
_BOILERPLATE_RE = re.compile(
    r"(?:^\s*(?:acknowledg(?:e)?ments?|references|bibliography|funding|conflict of interest|"
    r"author contributions?|data availability|ethics statement|謝辞|参考文献|利益相反)\b"
    r"|this work was (?:partially )?supported by|funded by grant|we thank .{0,80} for helpful"
    r"|all rights reserved|creative commons|arxiv:\d{4}\.\d+v\d+\s*\[)",
    re.IGNORECASE,
)

# High-value reasoning / causal / formal knowledge markers (EN + JP)
_REASONING_RE = re.compile(
    r"(?:\b(?:therefore|thus|hence|implies|consequently|however|whereas|nevertheless|conversely|"
    r"theorem|lemma|proposition|corollary|definition|proof|assume|suppose|if and only if|"
    r"bound|converge|optimal|trade-?off|bottleneck|mechanism|causal|hypothesis|ablation|"
    r"outperforms|degrades|fails when|limitation|counterexample)\b"
    r"|したがって|ゆえに|なぜなら|一方|対照的に|ただし|すなわち|定理|補題|証明|定義|仮定|"
    r"収束|上限|下限|トレードオフ|ボトルネック|原因|検証|比較|限界|反例|条件)",
    re.IGNORECASE,
)

# Quantitative / mathematical / formal evidence markers
_QUANT_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:%|％|×|x\b|ms|GB|MB|KB|K\b|GPa|MPa|MW|eV|GeV|MeV|Hz|kHz|MHz|nm|km|m\b|℃)"
    r"|[=<>≤≥≈±∑∫√]|O\([^)]{1,24}\))"
)

# Generic low-information academic cliché intros
_CLICHE_RE = re.compile(
    r"(?:in recent years|has attracted (?:great|increasing|much) attention|plays? an important role|"
    r"the rest of (?:this|the) paper is organized as follows|in section \d+ we conclude|"
    r"近年.*注目されている|本稿の構成は以下の通り|重要な役割を果たしている)",
    re.IGNORECASE,
)


@dataclass
class CuratedParagraph:
    para_id: int
    text: str
    tier: str  # "GOLD_CORE" | "SILVER_SUPPORT" | "PRUNED"
    purity_score: float
    reasoning_score: float
    quant_score: float
    surprise_score: float
    prune_reason: str = ""


def _shingle_set(text: str, k: int = 5) -> Set[str]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    words = norm.split(" ")
    if len(words) < k:
        return {norm} if norm else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _is_near_duplicate(shingles: Set[str], seen_buckets: Dict[str, List[Set[str]]], threshold: float = 0.72) -> bool:
    if not shingles:
        return True
    # Use 3 deterministic signature shingles as LSH-like buckets for O(1) lookup
    sig_keys = sorted(shingles)[:3]
    checked: Set[int] = set()
    for sk in sig_keys:
        bucket = seen_buckets.get(sk)
        if not bucket:
            continue
        for cand in bucket:
            cid = id(cand)
            if cid in checked:
                continue
            checked.add(cid)
            inter = len(shingles.intersection(cand))
            union = len(shingles) + len(cand) - inter
            if union > 0 and (inter / union) >= threshold:
                return True
    for sk in sig_keys:
        seen_buckets.setdefault(sk, []).append(shingles)
    return False


class KnowledgePurityCurator:
    """5-Filter High-Purity Knowledge & Reasoning Curator for LuePrism SSD Knowledge Banks."""

    def __init__(
        self,
        gold_keep_ratio: float = 0.35,
        silver_keep_ratio: float = 0.30,
        min_chars: int = 80,
        dedup_threshold: float = 0.72,
    ) -> None:
        self.gold_keep_ratio = gold_keep_ratio
        self.silver_keep_ratio = silver_keep_ratio
        self.min_chars = min_chars
        self.dedup_threshold = dedup_threshold

    def split_paragraphs(self, text: str) -> List[str]:
        """Split raw corpus into clean paragraph/section units while preserving 【Paper #...】 headers."""
        raw = re.split(r"\n\s*\n+", text)
        paras: List[str] = []
        for block in raw:
            b = block.strip()
            if not b:
                continue
            # If a single block is huge (> 1200 chars, e.g. unformatted arXiv), chunk on sentence boundaries
            if len(b) > 1200:
                sents = re.split(r"(?<=[。！？])\s*|(?<=\.\s)", b)
                buf = ""
                for s in sents:
                    if buf and len(buf) + len(s) > 900:
                        paras.append(buf.strip())
                        buf = s
                    else:
                        buf = (buf + " " + s).strip() if buf else s
                if buf.strip():
                    paras.append(buf.strip())
            else:
                paras.append(b)
        return paras

    def curate(self, raw_text: str) -> Tuple[str, str, Dict[str, object]]:
        """Curate `raw_text` into `(gold_text, gold_plus_silver_text, report)`.

        Returns:
          - `gold_text`: Highest-purity reasoning + formal knowledge core (`GOLD_CORE`)
          - `gold_plus_silver_text`: `GOLD_CORE` + `SILVER_SUPPORT` (boilerplate & dupes stripped)
          - `report`: Detailed purity metrics, compression ratios, and sample kept/pruned audit.
        """
        t0 = time.perf_counter()
        paras = self.split_paragraphs(raw_text)
        n_raw = len(paras)

        # Pass 1: Structural boilerplate, length, garble & near-duplicate filtering
        candidates: List[Tuple[int, str, Counter]] = []
        pruned_records: List[CuratedParagraph] = []
        seen_buckets: Dict[str, List[Set[str]]] = {}
        df = Counter()

        prune_counts = Counter()
        for idx, p in enumerate(paras):
            is_header = p.startswith("【Paper #") or p.startswith("【")
            if (not is_header) and len(p) < self.min_chars:
                prune_counts["too_short"] += 1
                pruned_records.append(CuratedParagraph(idx, p, "PRUNED", 0.0, 0.0, 0.0, 0.0, "too_short"))
                continue
            if _BOILERPLATE_RE.search(p[:300]):
                prune_counts["boilerplate"] += 1
                pruned_records.append(CuratedParagraph(idx, p, "PRUNED", 0.0, 0.0, 0.0, 0.0, "boilerplate"))
                continue
            # Garble / broken LaTeX ratio check
            non_word = sum(1 for ch in p if ch in "{}[]\\^~_|")
            if len(p) > 0 and (non_word / len(p)) > 0.18:
                prune_counts["garbled_markup"] += 1
                pruned_records.append(CuratedParagraph(idx, p, "PRUNED", 0.0, 0.0, 0.0, 0.0, "garbled_markup"))
                continue
            sh = _shingle_set(p)
            if (not is_header) and _is_near_duplicate(sh, seen_buckets, threshold=self.dedup_threshold):
                prune_counts["near_duplicate"] += 1
                pruned_records.append(CuratedParagraph(idx, p, "PRUNED", 0.0, 0.0, 0.0, 0.0, "near_duplicate"))
                continue

            tc = Counter(_extract_terms(p))
            for t in tc:
                df[t] += 1
            candidates.append((idx, p, tc))

        # Pass 2: Score every surviving candidate on Reasoning + Quantitative + Information Surprise
        n_cand = max(1, len(candidates))
        scored: List[CuratedParagraph] = []
        for idx, p, tc in candidates:
            norm_len = max(1.0, math.sqrt(len(p) / 250.0))
            r_hits = len(_REASONING_RE.findall(p))
            q_hits = len(_QUANT_RE.findall(p))
            c_hits = len(_CLICHE_RE.findall(p))

            reasoning_sc = min(5.0, (r_hits * 1.15) / norm_len)
            quant_sc = min(4.0, (q_hits * 0.75) / norm_len)

            uniq_terms = list(tc.keys())
            if uniq_terms:
                mean_idf = sum(math.log(1.0 + n_cand / (df[t] + 1.0)) for t in uniq_terms) / len(uniq_terms)
            else:
                mean_idf = 0.0
            surprise_sc = min(5.0, mean_idf * 0.85)
            cliche_pen = 1.4 * c_hits
            header_bonus = 2.0 if p.startswith("【Paper #") else 0.0

            purity = max(0.0, 1.35 * reasoning_sc + 1.0 * quant_sc + 0.9 * surprise_sc + header_bonus - cliche_pen)
            scored.append(CuratedParagraph(idx, p, "SILVER_SUPPORT", round(purity, 3), round(reasoning_sc, 3), round(quant_sc, 3), round(surprise_sc, 3)))

        # Pass 3: Partition into GOLD_CORE, SILVER_SUPPORT, and low-purity PRUNED
        ranked = sorted(scored, key=lambda x: x.purity_score, reverse=True)
        n_gold = max(1, int(round(n_raw * self.gold_keep_ratio)))
        n_silver_end = max(n_gold, int(round(n_raw * (self.gold_keep_ratio + self.silver_keep_ratio))))

        gold_ids: Set[int] = set()
        silver_ids: Set[int] = set()
        for rank_i, item in enumerate(ranked):
            if rank_i < n_gold:
                item.tier = "GOLD_CORE"
                gold_ids.add(item.para_id)
            elif rank_i < n_silver_end:
                item.tier = "SILVER_SUPPORT"
                silver_ids.add(item.para_id)
            else:
                item.tier = "PRUNED"
                item.prune_reason = "low_purity_filler"
                prune_counts["low_purity_filler"] += 1

        # Preserve original document chronological order!
        ordered_gold = [x for x in scored if x.para_id in gold_ids]
        ordered_gs = [x for x in scored if (x.para_id in gold_ids or x.para_id in silver_ids)]
        gold_text = "\n\n".join(x.text for x in ordered_gold)
        gs_text = "\n\n".join(x.text for x in ordered_gs)

        # Compute before/after reasoning density lift
        raw_r_dens = sum(len(_REASONING_RE.findall(p)) for p in paras) / max(1.0, len(raw_text) / 1000.0)
        gold_r_dens = sum(len(_REASONING_RE.findall(x.text)) for x in ordered_gold) / max(1.0, len(gold_text) / 1000.0)
        raw_q_dens = sum(len(_QUANT_RE.findall(p)) for p in paras) / max(1.0, len(raw_text) / 1000.0)
        gold_q_dens = sum(len(_QUANT_RE.findall(x.text)) for x in ordered_gold) / max(1.0, len(gold_text) / 1000.0)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = {
            "raw_paragraphs": n_raw,
            "raw_chars": len(raw_text),
            "gold_paragraphs": len(ordered_gold),
            "gold_chars": len(gold_text),
            "gold_char_ratio_pct": round(len(gold_text) / max(1, len(raw_text)) * 100.0, 1),
            "gold_plus_silver_chars": len(gs_text),
            "gold_plus_silver_ratio_pct": round(len(gs_text) / max(1, len(raw_text)) * 100.0, 1),
            "reasoning_density_per_1k_chars": {
                "raw": round(raw_r_dens, 3),
                "gold": round(gold_r_dens, 3),
                "lift_x": round(gold_r_dens / max(1e-6, raw_r_dens), 2),
            },
            "quant_density_per_1k_chars": {
                "raw": round(raw_q_dens, 3),
                "gold": round(gold_q_dens, 3),
                "lift_x": round(gold_q_dens / max(1e-6, raw_q_dens), 2),
            },
            "prune_breakdown": dict(prune_counts),
            "curate_ms": round(elapsed_ms, 1),
            "sample_gold_top3": [
                {"purity": x.purity_score, "reasoning": x.reasoning_score, "quant": x.quant_score, "preview": x.text[:160].replace("\n", " ")}
                for x in ranked[:3]
            ],
            "sample_pruned": [
                {"reason": x.prune_reason, "preview": x.text[:120].replace("\n", " ")}
                for x in (pruned_records[:3] + [r for r in ranked[-2:] if r.tier == "PRUNED"])
            ],
        }
        return gold_text, gs_text, report
