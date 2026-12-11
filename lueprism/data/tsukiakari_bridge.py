"""Tsukiakari (月明かり) -> Hoshiakari / Fractal Seiritsu (星明かり・フラクタル星律) 100% Data & Cartridge Bridge.

Ingests 100% of every curated Tsukiakari dataset, epistemic label, preference pair,
RLVR verifiable target, and 2M-token SSD Cartridge so zero effort or knowledge from
Tsukiakari is wasted when training or running SeiritsuFractalLM.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
from safetensors import safe_open

from lueprism.core.fractal_matryoshka_index import FractalMatryoshkaIndex


@dataclass
class TsukiakariRecord:
    source: str
    record_id: str
    task_type: str
    text: str
    prompt: str = ""
    response: str = ""
    should_abstain: bool = False
    requires_kb_port: bool = False
    verifiable_target: Optional[str] = None
    rejected: Optional[str] = None
    evidence_spans: List[str] = field(default_factory=list)


class TsukiakariMasterDataBridge:
    """Loads & unifies 100% of Tsukiakari's datasets with zero schema loss."""

    JSONL_FILES = (
        "fractal_seiritsu_curriculum_v1.jsonl",
        "tsukiakari_photon_cot_sft_v1.jsonl",
        "photon_native_train_v5.jsonl",
        "tsukiakari_rlvr_verifiable_v1.jsonl",
        "jp_photon_teacher_full.jsonl",
        "jp_photon_teacher_v1.jsonl",
        "self_evolve_queue.jsonl",
    )

    def __init__(
        self,
        data_dir: str,
        include_arxiv_gold: bool = True,
        arxiv_chunk_chars: int = 4096,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.records: List[TsukiakariRecord] = []
        self.arxiv_chunks: List[str] = []
        self.source_counts: Dict[str, int] = {}
        self._load_all(include_arxiv_gold=include_arxiv_gold, arxiv_chunk_chars=arxiv_chunk_chars)

    def _format_text(self, obj: Dict) -> Tuple[str, str, str]:
        prompt = str(obj.get("prompt") or "").strip()
        response = str(obj.get("response") or obj.get("chosen") or "").strip()
        raw_text = str(obj.get("text") or "").strip()
        if raw_text and len(raw_text) >= max(len(prompt), len(response)):
            return raw_text, prompt, response
        if prompt and response:
            return f"### 指示:\n{prompt}\n\n### 回答:\n{response}", prompt, response
        return (raw_text or prompt or response), prompt, response

    def _load_all(self, include_arxiv_gold: bool, arxiv_chunk_chars: int) -> None:
        seen_hashes = set()
        for fname in self.JSONL_FILES:
            fpath = self.data_dir / fname
            if not fpath.exists():
                continue
            count = 0
            with open(fpath, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text, prompt, response = self._format_text(obj)
                    if len(text) < 16:
                        continue
                    h = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    spans = []
                    for k in ("evidence_spans", "pin_spans"):
                        v = obj.get(k)
                        if isinstance(v, list):
                            spans.extend(str(s) for s in v if s)

                    rec = TsukiakariRecord(
                        source=fname,
                        record_id=str(obj.get("id") or f"{fname}:{line_idx}"),
                        task_type=str(obj.get("task_type") or obj.get("category") or "general"),
                        text=text,
                        prompt=prompt,
                        response=response,
                        should_abstain=bool(obj.get("should_abstain", False)),
                        requires_kb_port=bool(obj.get("requires_kb_port", False)),
                        verifiable_target=(
                            str(obj["verifiable_target"]) if obj.get("verifiable_target") is not None else None
                        ),
                        rejected=(
                            str(obj.get("orpo_rejected") or obj.get("rejected"))
                            if (obj.get("orpo_rejected") or obj.get("rejected"))
                            else None
                        ),
                        evidence_spans=spans,
                    )
                    self.records.append(rec)
                    count += 1
            self.source_counts[fname] = count

        if include_arxiv_gold:
            gold_path = self.data_dir / "real_arxiv_2m" / "corpus_2m_GOLD.txt"
            if gold_path.exists():
                raw = gold_path.read_text(encoding="utf-8", errors="ignore")
                chunks = [
                    raw[i : i + arxiv_chunk_chars]
                    for i in range(0, len(raw), arxiv_chunk_chars)
                    if len(raw[i : i + arxiv_chunk_chars]) >= 128
                ]
                self.arxiv_chunks = chunks
                self.source_counts["real_arxiv_2m/corpus_2m_GOLD.txt"] = len(chunks)

    def summary(self) -> Dict[str, object]:
        return {
            "total_curated_records": len(self.records),
            "arxiv_gold_chunks": len(self.arxiv_chunks),
            "epistemic_positive_records": sum(
                1 for r in self.records if (r.should_abstain or r.requires_kb_port)
            ),
            "preference_pairs": sum(1 for r in self.records if r.rejected),
            "rlvr_verifiable_tasks": sum(1 for r in self.records if r.verifiable_target),
            "evidence_grounded_records": sum(1 for r in self.records if r.evidence_spans),
            "source_counts": dict(self.source_counts),
        }

    def iter_training_samples(self) -> Iterator[Tuple[str, float]]:
        """Yields `(text, epistemic_target)` where `epistemic_target=1.0` means abstain / retrieve."""
        for r in self.records:
            epi = 1.0 if (r.should_abstain or r.requires_kb_port) else 0.0
            yield r.text, epi
        for chunk in self.arxiv_chunks:
            yield chunk, 0.0

    def get_preference_pairs(self) -> List[Dict[str, str]]:
        return [
            {"id": r.record_id, "prompt": r.prompt, "chosen": r.response, "rejected": r.rejected}
            for r in self.records
            if r.rejected and r.prompt and r.response
        ]

    def get_rlvr_tasks(self) -> List[Dict[str, object]]:
        return [
            {
                "id": r.record_id,
                "task_type": r.task_type,
                "prompt": r.prompt,
                "verifiable_target": r.verifiable_target,
                "evidence_spans": r.evidence_spans,
            }
            for r in self.records
            if r.verifiable_target
        ]


def load_tsukiakari_cartridge_into_fractal_index(
    cartridge_dir: str,
    shard_name: str = "l2_shard_00000.lindex.safetensors",
    branching: int = 4,
) -> Tuple[FractalMatryoshkaIndex, Dict[str, object]]:
    """Directly mounts Tsukiakari's 2M-token SSD Cartridge index into CPU FractalMatryoshkaIndex.

    Zero re-encoding required: dequantizes the stored 4-probe INT8 page keys (`[N_pages, 4, D]`),
    aggregates into page vectors (`[N_pages, D]`), and builds the O(log_4 N) Matryoshka pyramid.
    """
    cdir = Path(cartridge_dir)
    lindex_path = cdir / "shards" / shard_name
    assert lindex_path.exists(), f"Tsukiakari cartridge lindex not found: {lindex_path}"

    with safe_open(str(lindex_path), framework="pt", device="cpu") as f:
        keys_q = f.get_tensor("page_keys_q").float()  # [N_pages, P, D]
        keys_s = f.get_tensor("page_keys_s").float()  # [N_pages, P, 1]
        page_starts = f.get_tensor("page_starts").tolist()
        page_ends = f.get_tensor("page_ends").tolist()

    # Dequantize multi-probe keys and average into page-level semantic vectors
    page_vecs = (keys_q * keys_s).mean(dim=1)  # [N_pages, D]
    dim = int(page_vecs.shape[1])

    # Matryoshka Band Alignment via fast SVD/PCA so legacy non-Matryoshka embeddings
    # (like Qwen2.5 1536-dim) pack maximum global variance into the leading 64..256 dims!
    mean_vec = page_vecs.mean(dim=0, keepdim=True)
    centered = page_vecs - mean_vec
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    proj_dim = min(256, vh.shape[0])
    basis = vh[:proj_dim].contiguous()  # [proj_dim, D]
    aligned_vecs = centered @ basis.T  # [N_pages, proj_dim]

    # Semantic locality ordering along PC-1 so each 4-child parent groups semantically coherent pages!
    order = torch.argsort(aligned_vecs[:, 0]).tolist()
    aligned_ordered = aligned_vecs[order]

    matryoshka_dims = (proj_dim, min(128, proj_dim), min(64, proj_dim), min(64, proj_dim), min(64, proj_dim))
    index = FractalMatryoshkaIndex(
        branch_factor=branching,
        level_dims=matryoshka_dims,
        device="cpu",
    )
    stats = index.build_from_leaves(aligned_ordered)

    def search_pages(q: torch.Tensor, beam_width: int = 24, top_k: int = 5) -> Tuple[List[int], List[float], int]:
        q_proj = (q.float() - mean_vec.squeeze(0)) @ basis.T
        rel_ids, scores, dots = index.search_zoom_in(q_proj, beam_width=beam_width, top_k=top_k)
        return [order[i] for i in rel_ids], scores, dots

    meta = {
        "cartridge_dir": str(cdir),
        "num_pages": int(page_vecs.shape[0]),
        "dim": dim,
        "aligned_dim": proj_dim,
        "page_starts": page_starts,
        "page_ends": page_ends,
        "pyramid_levels": stats.num_levels,
        "ram_mb": stats.total_index_mb,
        "level_shapes": stats.level_shapes,
        "search_pages": search_pages,
    }
    return index, meta
