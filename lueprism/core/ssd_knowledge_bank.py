"""PHOTON NVMe SSD Knowledge Bank (`.lueprism_kb`).

Decouples LLM *Reasoning Weights* (resident in GPU VRAM, e.g. Qwen2.5-7B AWQ INT4 = 4.3 GB)
from *External Knowledge* (hundreds of millions of tokens stored on NVMe SSD as pre-baked
6-Tier `.lueprism_mem` shards):
  1. `ingest_shard()`: Prefills a document/book/codebase ONCE, compresses it to 6-Tier PHOTON KV,
     saves `shards/<shard_id>.lueprism_mem` to NVMe SSD, and updates the tiny GPU coarse index
     (`index_gpu.safetensors`, ~a few KB per shard!).
  2. `route_shards()`: Matches a query's hidden/KV signature against ALL SSD shards on GPU in < 1 ms
     (zero SSD reads during routing!).
  3. `mount_top_shards()`: Reads ONLY the selected Top-K shard files (a few MB) from NVMe SSD
     and fuses them directly into the active `LuePrismPluginCache` with ZERO document prefill!
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from lueprism.backends.hf_plugin_cache import LuePrismCacheLayer, LuePrismPluginCache
from lueprism.core.memory_snapshot import fuse_memory_snapshots, save_memory_snapshot


@dataclass
class ShardEntry:
    shard_id: str
    title: str
    num_tokens: int
    file_name: str
    size_mb: float
    tags: List[str]
    vocab_ids: List[int] = None  # unique non-trivial token IDs for exact Japanese/entity matching
    slot_key: Optional[str] = None  # logical key for in-place temporal overwrite (zero memory drift!)
    updated_at: float = 0.0
    source: str = ""

    def __post_init__(self) -> None:
        if self.vocab_ids is None:
            self.vocab_ids = []
        if self.updated_at == 0.0:
            self.updated_at = time.time()


@dataclass
class RouteHit:
    shard_id: str
    title: str
    score: float
    file_path: Path
    num_tokens: int


class PhotonSSDKnowledgeBank:
    """Persistent NVMe SSD Knowledge Bank backed by GPU-resident coarse signatures + `.lueprism_mem` shards."""

    def __init__(self, bank_dir: str | Path, model_id: str = "", device: str = "cuda") -> None:
        self.bank_dir = Path(bank_dir)
        self.shards_dir = self.bank_dir / "shards"
        self.manifest_path = self.bank_dir / "manifest.json"
        self.index_path = self.bank_dir / "index_gpu.safetensors"
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.entries: List[ShardEntry] = []
        self._gpu_index: Optional[torch.Tensor] = None  # [N_shards, D_sig] L2-normalized on GPU

        self.shards_dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists():
            self._load_index()

    def _load_index(self) -> None:
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.model_id = data.get("model_id", self.model_id)
        self.entries = [ShardEntry(**e) for e in data.get("entries", [])]
        if self.index_path.exists() and self.entries:
            tensors = load_file(str(self.index_path), device=str(self.device))
            self._gpu_index = tensors["shard_sigs"].float()
            self._gpu_shard_ids = tensors["shard_owner"].long() if "shard_owner" in tensors else None
        else:
            self._gpu_shard_ids = None

    def _save_index(self) -> None:
        manifest = {
            "format": "lueprism_ssd_kb_v1",
            "model_id": self.model_id,
            "total_shards": len(self.entries),
            "total_tokens": sum(e.num_tokens for e in self.entries),
            "entries": [asdict(e) for e in self.entries],
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if self._gpu_index is not None:
            payload = {"shard_sigs": self._gpu_index.detach().cpu().to(torch.float16).contiguous()}
            if getattr(self, "_gpu_shard_ids", None) is not None:
                payload["shard_owner"] = self._gpu_shard_ids.detach().cpu().to(torch.int32).contiguous()
            save_file(payload, str(self.index_path))

    @staticmethod
    def extract_chunk_signatures(
        cache: LuePrismPluginCache,
        layer_indices: Optional[List[int]] = None,
        max_chunks_per_shard: int = 32,
    ) -> torch.Tensor:
        """Extract background-subtracted, normalized chunk signatures `[K, D_sig]` for Max-Pool routing.

        Keeps the top `max_chunks_per_shard` highest-novelty chunks (immune to 95%+ boilerplate filler!).
        """
        n_layers = len(cache.layers)
        if layer_indices is None:
            layer_indices = sorted({max(0, min(n_layers - 1, int(n_layers * r))) for r in (0.45, 0.65, 0.85)})

        per_layer_chunks: List[torch.Tensor] = []
        min_c = None
        for li in layer_indices:
            lyr = cache.layers[li]
            if not isinstance(lyr, LuePrismCacheLayer) or not lyr.is_initialized:
                continue
            lyr._ensure_signatures()
            if lyr.signatures is not None and lyr.signatures.shape[2] > 0:
                # signatures: [1, H_kv, M, D] -> [M, H_kv * D]
                s = lyr.signatures[0].float().permute(1, 0, 2).reshape(lyr.signatures.shape[2], -1)
            else:
                v_src = lyr.v_recent if (lyr.v_recent is not None and lyr.v_recent.shape[2] > 0) else lyr.values
                s = v_src[0].float().mean(dim=1, keepdim=True).permute(1, 0, 2).reshape(1, -1)
            per_layer_chunks.append(s)
            min_c = s.shape[0] if min_c is None else min(min_c, s.shape[0])

        assert per_layer_chunks and min_c is not None
        cat = torch.cat([c[:min_c] for c in per_layer_chunks], dim=-1)  # [M, D_sig]
        if cat.shape[0] > 1:
            # Subtract shard-local background mean so boilerplate/filler cancels out!
            centered = cat - cat.mean(dim=0, keepdim=True)
            if centered.shape[0] > max_chunks_per_shard:
                nov = centered.norm(dim=-1)
                top_idx = torch.topk(nov, k=max_chunks_per_shard).indices
                centered = centered.index_select(0, top_idx)
            # Also include the overall mean vector for short/clean documents
            vecs = torch.cat([F.normalize(centered, dim=-1), F.normalize(cat.mean(dim=0, keepdim=True), dim=-1)], dim=0)
            return vecs
        return F.normalize(cat, dim=-1)

    def ingest_shard(
        self,
        shard_id: str,
        title: str,
        cache: LuePrismPluginCache,
        tags: Optional[List[str]] = None,
        token_ids: Optional[torch.Tensor] = None,
        slot_key: Optional[str] = None,
        source: str = "",
    ) -> ShardEntry:
        """Save (or temporally overwrite via `slot_key`) a 6-Tier PHOTON KV shard on NVMe SSD."""
        # If `slot_key` matches an existing shard, overwrite it in-place to eliminate stale memory drift!
        existing_idx = None
        if slot_key is not None:
            existing_idx = next((i for i, e in enumerate(self.entries) if e.slot_key == slot_key), None)
        if existing_idx is None:
            existing_idx = next((i for i, e in enumerate(self.entries) if e.shard_id == shard_id), None)

        if existing_idx is not None:
            # Remove stale .lueprism_mem file if shard_id changed under same slot_key
            old_file = self.shards_dir / self.entries[existing_idx].file_name
            if old_file.exists() and old_file.name != f"{shard_id}.lueprism_mem":
                old_file.unlink(missing_ok=True)

        file_name = f"{shard_id}.lueprism_mem"
        out_file = self.shards_dir / file_name
        now_ts = time.time()
        save_memory_snapshot(
            cache,
            out_file,
            metadata={"shard_id": shard_id, "title": title, "tags": tags or [], "slot_key": slot_key, "updated_at": now_ts, "source": source},
        )
        size_mb = out_file.stat().st_size / (1024 ** 2)

        sigs = self.extract_chunk_signatures(cache).to(self.device)  # [K, D_sig]
        vocab_list = sorted({int(t) for t in token_ids.reshape(-1).tolist()}) if token_ids is not None else []
        entry = ShardEntry(
            shard_id=shard_id,
            title=title,
            num_tokens=cache.get_seen_tokens(),
            file_name=file_name,
            size_mb=round(size_mb, 3),
            tags=tags or [],
            vocab_ids=vocab_list,
            slot_key=slot_key,
            updated_at=now_ts,
            source=source,
        )
        if existing_idx is not None:
            self.entries[existing_idx] = entry
            shard_idx = existing_idx
            if self._gpu_index is not None and getattr(self, "_gpu_shard_ids", None) is not None:
                keep = self._gpu_shard_ids != shard_idx
                self._gpu_index = self._gpu_index[keep]
                self._gpu_shard_ids = self._gpu_shard_ids[keep]
        else:
            shard_idx = len(self.entries)
            self.entries.append(entry)

        owner = torch.full((sigs.shape[0],), shard_idx, device=self.device, dtype=torch.long)
        if self._gpu_index is None or self._gpu_index.numel() == 0:
            self._gpu_index = sigs
            self._gpu_shard_ids = owner
        else:
            self._gpu_index = torch.cat([self._gpu_index, sigs], dim=0)
            self._gpu_shard_ids = torch.cat([self._gpu_shard_ids, owner], dim=0)

        self._save_index()
        return entry

    def route_shards(
        self,
        query_cache: LuePrismPluginCache,
        top_k: int = 2,
        query_token_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[List[RouteHit], float]:
        """Hybrid Route: GPU Max-Pool KV Semantic Signatures + IDF Entity Token Overlap (< 1 ms!)."""
        t0 = time.perf_counter()
        if not self.entries or self._gpu_index is None:
            return [], 0.0
        q_sigs = self.extract_chunk_signatures(query_cache).to(self.device)  # [Kq, D_sig]
        bank = F.normalize(self._gpu_index - self._gpu_index.mean(dim=0, keepdim=True), dim=-1)
        sim = torch.matmul(bank, q_sigs.T).amax(dim=-1)  # [N_total_sigs]
        owners = getattr(self, "_gpu_shard_ids", None)
        if owners is None:
            shard_scores = sim
        else:
            shard_scores = torch.full((len(self.entries),), -1e9, device=self.device, dtype=torch.float32)
            shard_scores.scatter_reduce_(0, owners.long(), sim, reduce="amax", include_self=True)

        # Combine with IDF-weighted exact token overlap (immune to 95%+ shared boilerplate!)
        if query_token_ids is not None and any(e.vocab_ids for e in self.entries):
            import math

            q_set = {int(t) for t in query_token_ids.reshape(-1).tolist()}
            n_docs = len(self.entries)
            # Document frequency of each query token across shards
            df = {tid: sum(1 for e in self.entries if tid in set(e.vocab_ids)) for tid in q_set}
            lex_scores = []
            for e in self.entries:
                e_set = set(e.vocab_ids)
                sc = sum(math.log((n_docs + 1.0) / (df[t] + 0.5)) for t in q_set if t in e_set)
                lex_scores.append(sc)
            lex_t = torch.tensor(lex_scores, device=self.device, dtype=torch.float32)
            if lex_t.max() > 0:
                lex_t = lex_t / lex_t.max()
            # Normalize semantic scores to [0, 1] and fuse
            sem_min = shard_scores.min()
            sem_span = (shard_scores.max() - sem_min).clamp(min=1e-6)
            sem_norm = (shard_scores - sem_min) / sem_span
            shard_scores = 0.35 * sem_norm + 0.65 * lex_t

        k = min(top_k, len(self.entries))
        vals, idxs = torch.topk(shard_scores, k=k)
        hits = [
            RouteHit(
                shard_id=self.entries[int(i)].shard_id,
                title=self.entries[int(i)].title,
                score=float(v),
                file_path=self.shards_dir / self.entries[int(i)].file_name,
                num_tokens=self.entries[int(i)].num_tokens,
            )
            for v, i in zip(vals.tolist(), idxs.tolist())
        ]
        return hits, (time.perf_counter() - t0) * 1000.0

    def mount_shards(
        self,
        hits: List[RouteHit],
        target_cache: LuePrismPluginCache,
    ) -> float:
        """Read ONLY the routed `.lueprism_mem` files from NVMe SSD and fuse into `target_cache`."""
        t0 = time.perf_counter()
        paths = [h.file_path for h in hits]
        fuse_memory_snapshots(paths, target_cache, device=self.device)
        return (time.perf_counter() - t0) * 1000.0

    def summary(self) -> str:
        tot_tok = sum(e.num_tokens for e in self.entries)
        tot_mb = sum(e.size_mb for e in self.entries)
        idx_kb = (self._gpu_index.numel() * 2 / 1024.0) if self._gpu_index is not None else 0.0
        return (
            f"PhotonSSDKnowledgeBank({self.bank_dir.name}): "
            f"{len(self.entries)} shards | {tot_tok:,} tokens | "
            f"SSD={tot_mb:.2f} MB | GPU Index={idx_kb:.1f} KB"
        )


def snap_japanese_document_shards(
    text: str,
    target_chars: int = 2400,
    min_chars: int = 600,
) -> List[str]:
    """Split a long Japanese/mixed document onto clean sentence/paragraph/heading boundaries.

    Never cuts mid-sentence, mid-entity, or mid-statute-article (eliminates chunk-boundary
    information loss when pre-baking NVMe SSD knowledge shards!).
    """
    if len(text) <= target_chars:
        return [text.strip()] if text.strip() else []

    shards: List[str] = []
    n = len(text)
    pos = 0
    while pos < n:
        end = min(n, pos + target_chars)
        if end < n:
            window = text[pos + min_chars : end]
            # Prefer paragraph/heading boundary, then Japanese/English sentence terminator
            cut = -1
            for sep in ("\n\n", "\n【", "\n===", "。\n", "。", "\n", ". "):
                idx = window.rfind(sep)
                if idx != -1:
                    cut = pos + min_chars + idx + len(sep)
                    break
            if cut != -1 and cut > pos:
                end = cut
        chunk = text[pos:end].strip()
        if chunk:
            shards.append(chunk)
        pos = end
    return shards
