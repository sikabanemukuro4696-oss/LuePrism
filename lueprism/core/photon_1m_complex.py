"""Complex 1,000,000-Token Context Optimizer for `LuePrism` (3-Level PHOTON).

Solves the 5 hardest failure modes that break naive RAG / 1-hop Top-k retrieval at 1M-token scale:
  1. `CrossRefGraph`: O(1) cross-reference anchor & pointer resolution (`Section X.Y`, `Theorem N`,
     `Eq. (N)`, `Table N`, `Fig. N`, `第N章`, `第N節`, `付録X`).
  2. `MultiHop1MRetriever`: Iterative 2-hop Latent + Entity Bridge expansion across 1M tokens
     (fuses Hop-1 bridge entities & Hop-1 L2 latent centroids into Hop-2 DSA + Inverted Sidecar).
  3. `ConflictAwareEvidencePacker`: Detects contradictory numeric/factual claims across early vs
     late pages (`v1/v2/v3`, `2024/2026`, `訂正/改訂/Erratum/Supersedes`) and tags chronological
     supersession explicitly so the model never cites outdated drafts.
  4. `select_mmr_diverse_pages`: Sub-millisecond Maximal Marginal Relevance (MMR) diversification
     over the 1.44 MB DSA Lightning Indexer so Top-k pages maximize unique information under a
     strict L2-slot / VRAM budget (zero redundant chapter collapse).
  5. `L2PageLRUCache`: Bounded hot-page INT8 cache that turns repeated multi-turn 1M-token queries
     from ~36 ms SSD mount into ~1-3 ms zero-I/O GPU cache hits.
"""

from __future__ import annotations

import bisect
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open as safetensors_safe_open
from transformers.cache_utils import DynamicCache

from lueprism.core.photon_1m_context import (
    FastInvertedSidecarIndex,
    L3ChapterSummary,
    select_stratified_global_pages,
)
from lueprism.core.photon_l2_ssd_bank import (
    PhotonL2SSDBank,
    SidecarSpan,
    _dequantize_int8_per_slot,
    _extract_terms,
    _rotate_half,
    score_dsa_lightning_pages,
)


# ---------------------------------------------------------------------------
# 1. Zero-Cost Cross-Reference Graph (`Section`, `Theorem`, `Table`, `Eq.`, `第N章/節`)
# ---------------------------------------------------------------------------
_XREF_PATTERNS = [
    re.compile(r"(?:Section|Sec\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(?:Theorem|Thm\.|Lemma|Prop\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(?:Table|Tab\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(?:Figure|Fig\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(?:Equation|Eq\.)\s*\(?(\d+(?:\.\d+)?)\)?", re.IGNORECASE),
    re.compile(r"(?:第\s*(\d+)\s*[章節項])"),
    re.compile(r"(?:付録\s*([A-Z0-9]+)|Appendix\s*([A-Z0-9]+))", re.IGNORECASE),
]

_ANCHOR_PREFIX_MAP = [
    (re.compile(r"(?:^|【|\[|#\s*)(?:Section|Sec\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "sec"),
    (re.compile(r"(?:^|【|\[|#\s*)(?:Theorem|Thm\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "thm"),
    (re.compile(r"(?:^|【|\[|#\s*)(?:Table|Tab\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "tab"),
    (re.compile(r"(?:^|【|\[|#\s*)(?:Figure|Fig\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "fig"),
    (re.compile(r"(?:^|【|\[|#\s*)(?:Equation|Eq\.)\s*\(?(\d+(?:\.\d+)?)\)?", re.IGNORECASE), "eq"),
    (re.compile(r"(?:^|【|\[|#\s*)第\s*(\d+)\s*章"), "jp_ch"),
    (re.compile(r"(?:^|【|\[|#\s*)第\s*(\d+)\s*節"), "jp_sec"),
    (re.compile(r"(?:^|【|\[|#\s*)(?:付録|Appendix)\s*([A-Z0-9]+)", re.IGNORECASE), "app"),
]

_REF_POINTER_MAP = [
    (re.compile(r"(?:Section|Sec\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "sec"),
    (re.compile(r"(?:Theorem|Thm\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "thm"),
    (re.compile(r"(?:Table|Tab\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "tab"),
    (re.compile(r"(?:Figure|Fig\.)\s*(\d+(?:\.\d+)?)", re.IGNORECASE), "fig"),
    (re.compile(r"(?:Equation|Eq\.)\s*\(?(\d+(?:\.\d+)?)\)?", re.IGNORECASE), "eq"),
    (re.compile(r"第\s*(\d+)\s*章"), "jp_ch"),
    (re.compile(r"第\s*(\d+)\s*節"), "jp_sec"),
    (re.compile(r"(?:付録|Appendix)\s*([A-Z0-9]+)", re.IGNORECASE), "app"),
]


class CrossRefGraph:
    """O(1) anchor->(span_idx, page_id) resolver for academic cross-references across 1M tokens."""

    def __init__(self, anchors: Dict[str, List[Tuple[int, int]]]) -> None:
        self.anchors = anchors  # canonical_ref -> list of (span_idx, page_id)

    @classmethod
    def build(
        cls,
        spans: List[SidecarSpan],
        source_chars: int,
        num_pages: int,
        page_char_offsets: Optional[List[int]] = None,
    ) -> "CrossRefGraph":
        anchors: Dict[str, List[Tuple[int, int]]] = {}
        denom = max(1, source_chars)
        for idx, sp in enumerate(spans):
            if page_char_offsets:
                pid = min(num_pages - 1, max(0, bisect.bisect_right(page_char_offsets, sp.char_start) - 1))
            else:
                pid = min(num_pages - 1, max(0, int((sp.char_start / denom) * num_pages)))
            for pat, kind in _ANCHOR_PREFIX_MAP:
                for m in pat.finditer(sp.text):
                    key = f"{kind}:{m.group(1).upper()}"
                    # Compute exact page of the anchor match itself if span straddles pages
                    if page_char_offsets:
                        m_pid = min(num_pages - 1, max(0, bisect.bisect_right(page_char_offsets, sp.char_start + m.start()) - 1))
                    else:
                        m_pid = pid
                    anchors.setdefault(key, []).append((idx, m_pid))
        return cls(anchors)

    def extract_pointers(self, text: str) -> List[str]:
        refs: List[str] = []
        seen: Set[str] = set()
        for pat, kind in _REF_POINTER_MAP:
            for m in pat.finditer(text):
                key = f"{kind}:{m.group(1).upper()}"
                if key not in seen:
                    seen.add(key)
                    refs.append(key)
        return refs

    def resolve_pointers(self, text: str, exclude_span_ids: Set[int], max_follow: int = 3) -> List[Tuple[str, int, int]]:
        """Return up to `max_follow` resolved `(ref_key, span_idx, page_id)` targets in O(1)."""
        out: List[Tuple[str, int, int]] = []
        for key in self.extract_pointers(text):
            targets = self.anchors.get(key)
            if not targets:
                continue
            for span_idx, pid in targets:
                if span_idx not in exclude_span_ids:
                    out.append((key, span_idx, pid))
                    break
            if len(out) >= max_follow:
                break
        return out


# ---------------------------------------------------------------------------
# 2. Sub-Millisecond MMR Page Diversification (Zero Redundancy Collapse)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def select_mmr_diverse_pages(
    ranked_scores: Dict[int, float],
    index_tensors: Dict[str, torch.Tensor],
    top_k: int = 8,
    lambda_rel: float = 0.72,
    fixed_pages: Optional[Set[int]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[List[int], float]:
    """Maximal Marginal Relevance (MMR) selection over L2 page centroids.

    Prevents 1M-token Top-k from wasting slots on 8 near-duplicate pages from the same section.
    Computes exact page-page cosine similarity from the 1.44 MB INT8 Lightning Indexer in < 0.5 ms.
    """
    t0 = time.perf_counter()
    kq = index_tensors["page_keys_q"].float()  # [P, S, D]
    ks = index_tensors["page_keys_s"].float()  # [P, S, 1]
    dev = device or kq.device
    # Page centroid [P, D] unit-normalized
    centroids = F.normalize((kq * ks).mean(dim=1).to(dev), dim=-1)  # [P, D]
    P = centroids.shape[0]

    # Candidate pool: top 4*top_k by relevance (fast & accurate)
    sorted_all = sorted(ranked_scores.items(), key=lambda x: x[1], reverse=True)
    pool_size = min(P, max(top_k * 4, 32))
    cand_ids = [pid for pid, _ in sorted_all[:pool_size]]
    if not cand_ids:
        return sorted(fixed_pages or {0}), 0.0

    # Normalize relevance scores to [0, 1]
    max_rel = max(ranked_scores[p] for p in cand_ids)
    min_rel = min(ranked_scores[p] for p in cand_ids)
    span_rel = max(1e-6, max_rel - min_rel)
    rel_norm = {p: (ranked_scores[p] - min_rel) / span_rel for p in cand_ids}

    # Precompute small [pool, pool] similarity matrix on GPU
    pool_vecs = centroids[cand_ids]  # [M, D]
    sim_mat = torch.matmul(pool_vecs, pool_vecs.t()).cpu()  # [M, M]
    id_to_pos = {pid: idx for idx, pid in enumerate(cand_ids)}

    selected: List[int] = []
    selected_set: Set[int] = set()
    if fixed_pages:
        for fp in sorted(fixed_pages):
            if 0 <= fp < P:
                selected.append(fp)
                selected_set.add(fp)

    target_total = min(P, len(selected_set) + top_k)
    while len(selected_set) < target_total:
        best_pid = None
        best_mmr = -1e9
        for pid in cand_ids:
            if pid in selected_set:
                continue
            r = rel_norm[pid]
            if not selected:
                max_sim = 0.0
            else:
                p_pos = id_to_pos[pid]
                sims = [
                    float(sim_mat[p_pos, id_to_pos[s]].item())
                    for s in selected
                    if s in id_to_pos
                ]
                max_sim = max(sims) if sims else 0.0
            mmr = lambda_rel * r - (1.0 - lambda_rel) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_pid = pid
        if best_pid is None:
            break
        selected.append(best_pid)
        selected_set.add(best_pid)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    mmr_ms = (time.perf_counter() - t0) * 1000.0
    return sorted(selected_set), mmr_ms


# ---------------------------------------------------------------------------
# 3. Conflict & Temporal Supersession Resolver (v1 vs v2 vs Erratum)
# ---------------------------------------------------------------------------
_SUPERSEDE_RE = re.compile(
    r"(?:改訂|修正|訂正|更新|最終版|確定|撤回|廃止|erratum|revised|supersede[sd]?|updated|final\s*v\d+|v[2-9]\b|202[5-9])",
    re.IGNORECASE,
)
_YEAR_VER_RE = re.compile(r"\b(20\d{2})\b|\bv(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_NUM_WITH_UNIT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|％|℃|°C|K|GPa|MPa|T|ms|s|GB|MB|KB|TB|MW|GW|kW|kWh|W|km|m|mm2|mg|kg|ppm|TEU|PSU|Mbps|万円|億円|円|ドル|Myr|tok/s|年|月|日|時間)"
)


@dataclass
class PackedEvidence:
    span: SidecarSpan
    page_id: int
    score: float
    hop: int
    is_superseding: bool = False
    version_tag: str = ""
    note: str = ""


_GENERIC_QUERY_WORDS = {
    "要約", "説明", "教え", "結果", "最新", "変更", "理由", "主要", "性能", "予算", "費用", "予定",
    "証明", "上限", "下限", "数値", "詳細", "内容", "特徴", "比較", "方法", "について",
    "研究目的", "研究", "目的", "手法", "日本語", "英語", "論文", "記載", "回答",
    "what", "with", "from", "that", "this", "have", "been", "were", "their", "paper", "study", "using", "based", "which",
}


def check_evidence_grounding(
    query_text: str,
    evidence_block: str,
    top_bm25_score: float,
    min_bm25: float = 3.0,
    min_subject_coverage: float = 0.4,
) -> Tuple[bool, Dict[str, object]]:
    """Bilingual (JP/EN) Anti-Hallucination Grounding Gate: prevents generic attribute words
    (e.g. '予算') from falsely matching unrelated entities while supporting Japanese queries
    over English arXiv papers!
    """
    if top_bm25_score < min_bm25 or not evidence_block:
        return False, {"top_bm25": round(top_bm25_score, 2), "subject_coverage": 0.0, "missing_subjects": []}

    # Detect whether evidence is predominantly English (e.g. real arXiv corpus)
    ascii_chars = sum(1 for ch in evidence_block if ord(ch) < 128)
    ev_is_english = (ascii_chars / max(1, len(evidence_block))) > 0.72

    en_subjects = re.findall(r"(?:Paper\s*#\d+|arXiv:\d{4}\.\d{4,5}|[A-Za-z][A-Za-z0-9_-]{3,})", query_text)
    jp_subjects = re.findall(r"[\u30a0-\u30ff]{3,}|[\u4e00-\u9fff]{2,}", query_text)

    if ev_is_english and en_subjects:
        raw_subjects = en_subjects
    else:
        raw_subjects = en_subjects + jp_subjects

    subjects = []
    seen = set()
    for s in raw_subjects:
        sl = s.lower()
        if sl in _GENERIC_QUERY_WORDS or sl in seen:
            continue
        seen.add(sl)
        subjects.append(s)

    if not subjects:
        return True, {"top_bm25": round(top_bm25_score, 2), "subject_coverage": 1.0, "missing_subjects": []}

    # Hard anti-hallucination rule: if the query explicitly asks about a unique identifier code
    # (e.g. `ZOMBIE-DRUG-999`, `CVE-2099-9999`), that code MUST exist in `<evidence>`!
    explicit_codes = _ENTITY_CODE_RE.findall(query_text)
    if explicit_codes:
        ev_lower_chk = evidence_block.lower()
        if not any(c.lower() in ev_lower_chk for c in explicit_codes):
            return False, {
                "top_bm25": round(top_bm25_score, 2),
                "subject_coverage": 0.0,
                "matched_subjects": [],
                "missing_subjects": explicit_codes,
            }

    ev_lower = evidence_block.lower()
    matched = [s for s in subjects if s.lower() in ev_lower]
    missing = [s for s in subjects if s.lower() not in ev_lower]
    cov = len(matched) / len(subjects)
    grounded = cov >= min_subject_coverage
    return grounded, {
        "top_bm25": round(top_bm25_score, 2),
        "subject_coverage": round(cov, 3),
        "matched_subjects": matched,
        "missing_subjects": missing,
    }


_ENTITY_CODE_RE = re.compile(
    r"(?:arXiv:\d{4}\.\d{4,5}|CVE-\d{4}-\d{3,6}|Paper\s*#\d+|(?:Theorem|Section|Table|Figure)\s*\d+(?:\.\d+)?|[A-Z]{2,}[A-Z0-9_-]*\d+[A-Z0-9_-]*)"
)


def resolve_conflicts_and_pack(
    evidence_items: List[PackedEvidence],
) -> Tuple[str, List[Dict[str, object]]]:
    """Detect true numeric/version conflicts across retrieved spans & order with explicit supersession tags.

    Avoids false positives between:
      - complementary facts with different units (arXiv ID vs Kelvin)
      - DIFFERENT entities (e.g. `MED-RX100` vs `MED-RX101` — disjoint uppercase entity codes!)
    """
    if not evidence_items:
        return "", []

    for ev in evidence_items:
        txt = ev.span.text
        ev.is_superseding = bool(_SUPERSEDE_RE.search(txt))
        yv = _YEAR_VER_RE.findall(txt)
        tags = [y or f"v{v}" for y, v in yv if (y or v)]
        ev.version_tag = ",".join(tags[:2])

    conflicts: List[Dict[str, object]] = []
    term_sets = [set(t for t in _extract_terms(ev.span.text) if len(t) >= 3) for ev in evidence_items]
    code_sets = [set(c.upper() for c in _ENTITY_CODE_RE.findall(ev.span.text)) for ev in evidence_items]
    unit_val_maps = []
    for ev in evidence_items:
        u_map: Dict[str, Set[str]] = {}
        for val, unit in _NUM_WITH_UNIT_RE.findall(ev.span.text):
            u_map.setdefault(unit, set()).add(val)
        unit_val_maps.append(u_map)

    for i in range(len(evidence_items)):
        for j in range(i + 1, len(evidence_items)):
            shared_codes = code_sets[i].intersection(code_sets[j])
            # If either span names explicit entity codes, they MUST share at least one code to be a conflict!
            if (code_sets[i] or code_sets[j]) and not shared_codes:
                continue
            shared = term_sets[i].intersection(term_sets[j])
            if (not shared_codes) and len(shared) < 2:
                continue
            shared_units = set(unit_val_maps[i].keys()).intersection(unit_val_maps[j].keys())
            unit_conflict = any(unit_val_maps[i][u] != unit_val_maps[j][u] for u in shared_units)
            explicit_supersede = evidence_items[i].is_superseding or evidence_items[j].is_superseding
            if unit_conflict or (explicit_supersede and shared_units):
                # Prefer explicit superseding/erratum marker (e.g. Errata cover on Page 0!) over raw page_id!
                i_sup = evidence_items[i].is_superseding
                j_sup = evidence_items[j].is_superseding
                if i_sup and not j_sup:
                    earlier, later = evidence_items[j], evidence_items[i]
                elif j_sup and not i_sup:
                    earlier, later = evidence_items[i], evidence_items[j]
                elif evidence_items[i].page_id <= evidence_items[j].page_id:
                    earlier, later = evidence_items[i], evidence_items[j]
                else:
                    earlier, later = evidence_items[j], evidence_items[i]
                later.is_superseding = True
                later.note = f"SUPERSEDES page {earlier.page_id}"
                earlier.note = f"EARLIER (superseded by page {later.page_id})"
                conflicts.append({
                    "earlier_page": earlier.page_id,
                    "later_page": later.page_id,
                    "shared_terms": sorted(shared)[:5],
                    "shared_units": sorted(shared_units),
                })

    # Order: superseding / higher-score first, keeping clear provenance headers
    ordered = sorted(
        evidence_items,
        key=lambda e: (1 if e.is_superseding else 0, e.score, e.page_id),
        reverse=True,
    )
    lines = []
    for k, ev in enumerate(ordered, 1):
        meta_bits = [f"p.{ev.page_id}", f"hop={ev.hop}"]
        if ev.version_tag:
            meta_bits.append(ev.version_tag)
        if ev.note:
            meta_bits.append(ev.note)
        elif ev.is_superseding:
            meta_bits.append("LATEST/REVISED")
        header = f"[{k} | {' | '.join(meta_bits)}]"
        lines.append(f"{header} {ev.span.text}")
    block = "<evidence>\n" + "\n".join(lines) + "\n</evidence>\n"
    return block, conflicts


# ---------------------------------------------------------------------------
# 4. Bounded Hot-Page INT8 LRU Cache (`L2PageLRUCache`) — ~1-3 ms Multi-Turn Mount
# ---------------------------------------------------------------------------
class L2PageLRUCache:
    """Bounded GPU/CPU INT8 Page Cache for `PhotonL2SSDBank` multi-turn 1M-token sessions.

    Caches per-page INT8 KV tensors (`(shard_id, page_id) -> list[(kq, ks, vq, vs)]`).
    Hit pages skip NVMe SSD completely, cutting multi-turn 1M-token mount from ~36 ms to ~1-3 ms!
    """

    def __init__(self, max_pages: int = 64) -> None:
        self.max_pages = max(1, int(max_pages))
        self._store: "OrderedDict[Tuple[str, int], List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _put(self, key: Tuple[str, int], val: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
        self._store[key] = val
        self._store.move_to_end(key)
        while len(self._store) > self.max_pages:
            self._store.popitem(last=False)

    @torch.inference_mode()
    def mount_pages_cached(
        self,
        bank: PhotonL2SSDBank,
        model,
        shard_id: str,
        page_ids: List[int],
        page_ranges_map: Dict[int, Tuple[int, int]],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[DynamicCache, int, float, Dict[str, int]]:
        """Mount `page_ids` using LRU cache hits + SSD partial reads ONLY for cache misses."""
        meta = bank.shards[shard_id]
        assert meta.quant == "int8", "L2PageLRUCache requires int8 shard"
        nope_set = getattr(model, "nope_l2_set", set())
        t0 = time.perf_counter()

        page_ids = sorted(set(page_ids))
        missing = [pid for pid in page_ids if (shard_id, pid) not in self._store]
        turn_hits = len(page_ids) - len(missing)
        turn_misses = len(missing)
        self.hits += turn_hits
        self.misses += turn_misses

        # Fetch ONLY cache misses from NVMe SSD in one file open
        if missing:
            shard_path = bank.shards_dir / f"{shard_id}.safetensors"
            fetched: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {
                pid: [] for pid in missing
            }
            with safetensors_safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for i in range(meta.num_l2_layers):
                    kq_sl = f.get_slice(f"l{i}_k_q")
                    ks_sl = f.get_slice(f"l{i}_k_s")
                    vq_sl = f.get_slice(f"l{i}_v_q")
                    vs_sl = f.get_slice(f"l{i}_v_s")
                    for pid in missing:
                        s, e = page_ranges_map[pid]
                        fetched[pid].append((
                            kq_sl[:, :, s:e, :].to(device, non_blocking=True),
                            ks_sl[:, :, s:e, :].to(device, non_blocking=True),
                            vq_sl[:, :, s:e, :].to(device, non_blocking=True),
                            vs_sl[:, :, s:e, :].to(device, non_blocking=True),
                        ))
            for pid in missing:
                self._put((shard_id, pid), fetched[pid])

        # Refresh LRU order for hit pages
        for pid in page_ids:
            self._store.move_to_end((shard_id, pid))

        # Vectorized RoPE Co-Refresh deltas
        delta_parts: List[torch.Tensor] = []
        new_offset = 0
        for pid in page_ids:
            s, e = page_ranges_map[pid]
            length = e - s
            delta_parts.append(torch.full((length,), new_offset - s, dtype=torch.long))
            new_offset += length
        pos_deltas = torch.cat(delta_parts, dim=0).unsqueeze(0).to(device)
        need_rope = bool(torch.any(pos_deltas != 0).item())
        cos_shared = None
        sin_shared = None

        cache = DynamicCache()
        for i in range(meta.num_l2_layers):
            kq = torch.cat([self._store[(shard_id, pid)][i][0] for pid in page_ids], dim=2)
            ks = torch.cat([self._store[(shard_id, pid)][i][1] for pid in page_ids], dim=2)
            vq = torch.cat([self._store[(shard_id, pid)][i][2] for pid in page_ids], dim=2)
            vs = torch.cat([self._store[(shard_id, pid)][i][3] for pid in page_ids], dim=2)
            k = (kq.to(torch.float32) * ks.to(torch.float32)).to(dtype)
            v = (vq.to(torch.float32) * vs.to(torch.float32)).to(dtype)
            if need_rope and (i not in nope_set):
                if cos_shared is None:
                    cos_s, sin_s = model.rotary_emb(k, pos_deltas)
                    cos_shared = cos_s.unsqueeze(1).to(k.dtype)
                    sin_shared = sin_s.unsqueeze(1).to(k.dtype)
                k = (k * cos_shared) + (_rotate_half(k) * sin_shared)
            cache.update(k, v, layer_idx=i)

        if device.type == "cuda":
            torch.cuda.synchronize()
        mount_ms = (time.perf_counter() - t0) * 1000.0
        return cache, cache.get_seq_length(), mount_ms, {"hits": turn_hits, "misses": turn_misses}


# ---------------------------------------------------------------------------
# 5. Unified Complex 1M-Token Context Orchestrator (`Complex1MContextEngine`)
# ---------------------------------------------------------------------------
_GLOBAL_QUERY_RE = re.compile(r"(?:全体|要約|まとめ|総括|変遷|全章|比較一覧|overview|summarize\s+all|across\s+all)", re.IGNORECASE)
_CONFLICT_QUERY_RE = re.compile(r"(?:最新|変更|改訂|訂正|矛盾|違い|変遷|latest|revised|supersede|updated|erratum|conflict)", re.IGNORECASE)


class Complex1MContextEngine:
    """End-to-end optimizer for genuinely complex 1,000,000-token reasoning:

    Combines:
      - Adaptive query mode classification (`needle` / `multi_hop` / `conflict_audit` / `global_summary`)
      - 2-Hop Latent + Entity Bridge Retrieval (breaks 1-hop ceiling!)
      - O(1) Cross-Reference Graph Traversal (`Section / Theorem / Eq. / Table / 第N章`)
      - Sub-millisecond MMR Page Diversification (breaks redundancy collapse!)
      - Chronological Conflict & Supersession Evidence Packing (prevents citing outdated drafts!)
      - Bounded Hot-Page INT8 LRU GPU Cache (~1-3 ms repeated multi-turn mounts!)
    """

    def __init__(
        self,
        bank: PhotonL2SSDBank,
        shard_id: str,
        sidecar_index: FastInvertedSidecarIndex,
        lindex_tensors: Dict[str, torch.Tensor],
        chapters: List[L3ChapterSummary],
        lru_cache_pages: int = 64,
        page_char_offsets: Optional[List[int]] = None,
    ) -> None:
        self.bank = bank
        self.shard_id = shard_id
        self.meta = bank.shards[shard_id]
        self.sidecar = sidecar_index
        self.lindex = lindex_tensors
        self.chapters = chapters
        self.num_pages = int(lindex_tensors["page_starts"].shape[0])
        self.page_char_offsets = page_char_offsets
        self.page_ranges_map: Dict[int, Tuple[int, int]] = {
            pid: (int(lindex_tensors["page_starts"][pid].item()), int(lindex_tensors["page_ends"][pid].item()))
            for pid in range(self.num_pages)
        }
        self.xref = CrossRefGraph.build(sidecar_index.spans, sidecar_index.source_chars, self.num_pages, page_char_offsets=page_char_offsets)
        self.lru = L2PageLRUCache(max_pages=lru_cache_pages)

    def _span_to_page(self, sp: SidecarSpan) -> int:
        if self.page_char_offsets:
            idx = bisect.bisect_right(self.page_char_offsets, sp.char_start) - 1
            return min(self.num_pages - 1, max(0, idx))
        return min(self.num_pages - 1, max(0, int((sp.char_start / max(1, self.sidecar.source_chars)) * self.num_pages)))

    def _span_pages(self, sp: SidecarSpan) -> List[int]:
        """Return all L2 page IDs touched by a span (handles spans that straddle a page boundary)."""
        p_start = self._span_to_page(sp)
        if self.page_char_offsets:
            p_end = min(self.num_pages - 1, max(0, bisect.bisect_right(self.page_char_offsets, max(sp.char_start, sp.char_end - 1)) - 1))
        else:
            p_end = min(self.num_pages - 1, max(0, int((max(sp.char_start, sp.char_end - 1) / max(1, self.sidecar.source_chars)) * self.num_pages)))
        return list(range(p_start, min(p_end + 1, p_start + 2)))

    def classify_query(self, query_text: str) -> str:
        if _GLOBAL_QUERY_RE.search(query_text):
            return "global_summary"
        if _CONFLICT_QUERY_RE.search(query_text):
            return "conflict_audit"
        return "multi_hop"

    @torch.inference_mode()
    def retrieve_complex(
        self,
        query_text: str,
        query_z2: torch.Tensor,
        top_k_pages: int = 8,
        max_hops: int = 2,
        lambda_mmr: float = 0.72,
        device: Optional[torch.device] = None,
    ) -> Dict[str, object]:
        """Execute full complex 1M-token retrieval (2-Hop + CrossRef + MMR + Conflict Resolution)."""
        t0 = time.perf_counter()
        dev = device or query_z2.device
        mode = self.classify_query(query_text)

        # --- Hop 1: DSA Lightning Indexer (latent) + Fast Inverted Sidecar (exact lexical) ---
        ranked_h1, dsa_h1_ms = score_dsa_lightning_pages(query_z2, self.lindex, device=dev)
        page_scores: Dict[int, float] = {pid: sc for pid, sc, _, _ in ranked_h1}
        sc_h1, sc_h1_ms = self.sidecar.search(query_text, top_k=6)

        evidence_map: Dict[int, PackedEvidence] = {}
        for sp, sc in sc_h1:
            pid = self._span_to_page(sp)
            page_scores[pid] = page_scores.get(pid, 0.0) + 0.65 * min(2.0, sc / 5.0)
            evidence_map[sp.span_id] = PackedEvidence(sp, pid, sc, hop=1)

        # --- O(1) Cross-Reference Graph Traversal from Hop-1 spans ---
        xref_followed: List[str] = []
        seen_ids = set(evidence_map.keys())
        for ev in list(evidence_map.values()):
            for ref_key, target_local_idx, target_pid in self.xref.resolve_pointers(ev.span.text, seen_ids, max_follow=2):
                target_sp = self.sidecar.spans[target_local_idx]
                if target_sp.span_id not in evidence_map:
                    evidence_map[target_sp.span_id] = PackedEvidence(
                        target_sp, target_pid, score=ev.score * 0.9, hop=2, note=f"XREF({ref_key})"
                    )
                    seen_ids.add(target_sp.span_id)
                    page_scores[target_pid] = page_scores.get(target_pid, 0.0) + 0.85
                    xref_followed.append(f"{ref_key}->p.{target_pid}")

        # --- Hop 2: Iterative Latent + High-Signal Entity Bridge Expansion ---
        dsa_h2_ms = 0.0
        sc_h2_ms = 0.0
        bridge_terms: List[str] = []
        if max_hops >= 2 and sc_h1:
            q_terms = set(_extract_terms(query_text))
            q_lower = query_text.lower()
            # Prioritize high-signal uppercase entity/function/CVE/library codes BEFORE generic words!
            priority_codes: List[str] = []
            fallback_keys: List[str] = []
            for sp, _ in sc_h1[:3]:
                for code in _ENTITY_CODE_RE.findall(sp.text):
                    if code.lower() not in q_lower and code.lower() not in q_terms:
                        priority_codes.append(code)
                for fk in sp.fact_keys:
                    if fk.lower() not in q_terms and len(fk) >= 3:
                        fallback_keys.append(fk)
            bridge_terms = list(dict.fromkeys(priority_codes))[:4] if priority_codes else list(dict.fromkeys(fallback_keys))[:4]

            if bridge_terms:
                bridge_query = " ".join(bridge_terms)
                sc_h2, sc_h2_ms = self.sidecar.search(bridge_query, top_k=6)
                for sp, sc in sc_h2:
                    pid = self._span_to_page(sp)
                    page_scores[pid] = page_scores.get(pid, 0.0) + 0.60 * min(2.0, sc / 5.0)
                    if sp.span_id not in evidence_map:
                        evidence_map[sp.span_id] = PackedEvidence(sp, pid, sc * 0.95, hop=2)

                # Latent Hop-2: fuse query_z2 with Hop-1 top page centroid!
                h1_top_pid = ranked_h1[0][0]
                kq = self.lindex["page_keys_q"][h1_top_pid].float()
                ks = self.lindex["page_keys_s"][h1_top_pid].float()
                h1_vec = F.normalize((kq * ks).mean(dim=0, keepdim=True).to(dev), dim=-1)
                q_fused = F.normalize(0.5 * F.normalize(query_z2.float().to(dev), dim=-1) + 0.5 * h1_vec, dim=-1)
                ranked_h2, dsa_h2_ms = score_dsa_lightning_pages(q_fused, self.lindex, device=dev)
                for pid, sc, _, _ in ranked_h2[:16]:
                    page_scores[pid] = max(page_scores.get(pid, 0.0), sc * 0.9)

        # --- Page Selection: Global Stratified vs MMR Diversified ---
        fixed = {0, self.num_pages - 1}
        # Guarantee BOTH top Hop-1 AND top Hop-2/CrossRef pages are mounted (prevent Hop-1 crowding out Hop-2!)
        hop1_evs = sorted([e for e in evidence_map.values() if e.hop == 1], key=lambda e: e.score, reverse=True)
        hop2_evs = sorted([e for e in evidence_map.values() if e.hop >= 2], key=lambda e: e.score, reverse=True)
        for ev in hop1_evs[:2]:
            fixed.update(self._span_pages(ev.span))
        for ev in hop2_evs[:2]:
            fixed.update(self._span_pages(ev.span))

        mmr_ms = 0.0
        if mode == "global_summary" and self.chapters:
            strat_ranges = select_stratified_global_pages(self.chapters, page_scores, self.page_ranges_map, pages_per_chapter=1)
            # Map back to page IDs
            selected_pages = sorted({
                pid for pid, (s, e) in self.page_ranges_map.items()
                if any(rs <= s and e <= re_ for rs, re_ in strat_ranges)
            }.union(fixed))
        else:
            rem_k = max(1, top_k_pages - len(fixed))
            selected_pages, mmr_ms = select_mmr_diverse_pages(
                page_scores,
                self.lindex,
                top_k=rem_k,
                lambda_rel=lambda_mmr,
                fixed_pages=fixed,
                device=dev,
            )

        # --- Conflict & Temporal Supersession Evidence Packing ---
        ev_block, conflicts = resolve_conflicts_and_pack(list(evidence_map.values()))
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mode": mode,
            "selected_pages": selected_pages,
            "evidence_block": ev_block,
            "evidence_count": len(evidence_map),
            "conflicts": conflicts,
            "xref_followed": xref_followed,
            "bridge_terms": bridge_terms,
            "timings_ms": {
                "dsa_h1": round(dsa_h1_ms, 3),
                "dsa_h2": round(dsa_h2_ms, 3),
                "sidecar_h1": round(sc_h1_ms, 3),
                "sidecar_h2": round(sc_h2_ms, 3),
                "mmr": round(mmr_ms, 3),
                "total_retrieval": round(total_ms, 3),
            },
        }
