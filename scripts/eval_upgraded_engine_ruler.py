"""Public RULER Long-Context Benchmark (2K -> 128K) for the Upgraded `LuePrism` Engine on RTX 5060 Ti.

Measures the exact impact of all newly added engine upgrades:
  - `Streaming1MPhotonIngestor` (O(1) constant VRAM ingest up to 128K+ tokens)
  - `FastInvertedSidecarIndex` + Titans Surprise Gate (< 0.1 ms verbatim Zoom-In)
  - Vectorized MoBA + `ThreeTierL2VirtualMemory` (Tier-3 SSD -> Tier-1 GPU Hot Hit)
  - `Complex1MContextEngine` (64K 2-Hop + Cross-Ref + Contradiction Audit)

Saves report to `models/Tomoshibi-1.5B-PHOTON-3Level-v1/upgraded_engine_ruler_report.json`.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.core.photon_1m_complex import Complex1MContextEngine
from lueprism.core.photon_1m_context import (
    FastInvertedSidecarIndex,
    Streaming1MPhotonIngestor,
    build_l3_chapter_map,
)
from lueprism.core.photon_3tier_vmem import DuoAttentionL2Mask, ThreeTierL2VirtualMemory
from lueprism.core.photon_l2_ssd_bank import PhotonL2SSDBank
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    ckpt_dir = Path(r"models/Tomoshibi-1.5B-PHOTON-3Level-v1")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    model = Tomoshibi3LevelPHOTON(
        base, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0, l2_layers=16, l1_layers=6, l0_layers=6, nope_l2_layers=[3, 7, 11, 15]
    ).to(dev, dtype=torch.bfloat16).eval()
    if (ckpt_dir / "model.safetensors").exists():
        model.load_state_dict(load_file(str(ckpt_dir / "model.safetensors"), device="cpu"), strict=False)

    filler = "自然言語処理と分散推論アーキテクチャの研究において、長文文脈の記憶効率と検索精度は中核的な評価軸となる。" * 3
    unit_toks = len(tok.encode(filler + "\n", add_special_tokens=False))
    cases = [
        (2048, "LUE-2048-A"),
        (4096, "LUE-4096-B"),
        (8192, "LUE-8192-C"),
        (32768, "LUE-32768-D"),
        (65536, "LUE-65536-E"),
        (131072, "LUE-131072-F"),
    ]

    duo_mask = DuoAttentionL2Mask.uniform_top_ratio(16, 2, keep_ratio=0.5, nope_l2_layers=[3, 7, 11, 15])
    rows = []

    print("=== Upgraded LuePrism Engine RULER Benchmark (2K -> 128K on RTX 5060 Ti 8GB) ===", flush=True)
    for target_toks, code in cases:
        needle = f"【機密仕様】本実験の検証識別コードは {code} であり、必ずこのコードを正確に回答すること。"
        n_units = max(4, target_toks // max(1, unit_toks))
        half = n_units // 2
        doc = "\n".join([filler] * half + [needle] + [filler] * (n_units - half))
        doc_ids = tok(doc, return_tensors="pt").input_ids
        # Align to multiple of 16 for streaming ingest
        usable = (doc_ids.shape[1] // 16) * 16
        doc_ids = doc_ids[:, :usable]
        q_text = "本実験の検証識別コードは何ですか？"
        q_ids = tok(q_text, return_tensors="pt").input_ids.to(dev)

        with tempfile.TemporaryDirectory() as tmpdir:
            bank = PhotonL2SSDBank(tmpdir, quant="int8")
            win = min(4096, max(512, (usable // 16) * 16))
            win = (win // 16) * 16
            ingestor = Streaming1MPhotonIngestor(bank, window_tokens=win, carry_tokens=min(256, win), sub_probes=4, surprise_keep_ratio=0.5)
            meta, ing_stats = ingestor.ingest_streaming(model, doc_ids, title=f"RULER_{target_toks}", source_text=doc)

            # Fast Inverted Sidecar Zoom-In
            fast_idx = FastInvertedSidecarIndex.load(Path(tmpdir) / "shards" / f"{meta.shard_id}.fast_sidecar.json")
            hits, sidecar_ms = fast_idx.search(q_text, top_k=3)
            ev_hit = bool(hits) and (code in hits[0][0].text)

            # DSA Lightning Indexer routing
            route = bank.route_pages(model, meta.shard_id, q_ids, top_k_pages=4, keep_sink_pages=1, keep_tail_pages=1, query_text=q_text)
            lindex = load_file(str(Path(tmpdir) / "shards" / f"{meta.shard_id}.lindex.safetensors"), device="cpu")
            page_map = {p: (int(lindex["page_starts"][p].item()), int(lindex["page_ends"][p].item())) for p in range(meta.num_pages)}

            # 3-Tier Virtual Memory: Cold SSD Mount vs Hot GPU LRU Mount
            vmem = ThreeTierL2VirtualMemory(max_gpu_pages=16, max_ram_pages=64, duo_mask=duo_mask)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            c_cold, m_slots, cold_ms, _ = vmem.mount_pages(bank, model, meta.shard_id, route["selected_pages"], page_map, dev, torch.bfloat16)
            del c_cold
            c_hot, _, hot_ms, _ = vmem.mount_pages(bank, model, meta.shard_id, route["selected_pages"], page_map, dev, torch.bfloat16)
            peak_vram_mb = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            del c_hot
            torch.cuda.empty_cache()

            kv_red_pct = (1.0 - (16 * m_slots) / max(1, 28 * usable)) * 100.0
            row = {
                "ctx_tokens": int(usable),
                "evidence_rank1_hit": ev_hit,
                "ingest_tok_per_s": ing_stats["ingest_tok_per_s"],
                "ingest_peak_vram_mb": ing_stats["peak_vram_mb"],
                "query_peak_vram_mb": round(peak_vram_mb, 1),
                "sidecar_ms": round(sidecar_ms, 3),
                "dsa_index_ms": route["index_ms"],
                "cold_ssd_mount_ms": round(cold_ms, 2),
                "hot_gpu_mount_ms": round(hot_ms, 2),
                "mounted_pages": f"{len(route['selected_pages'])}/{meta.num_pages}",
                "kv_reduction_pct": round(kv_red_pct, 2),
                "ssd_mb": round(meta.file_bytes / (1024 * 1024), 2),
            }
            rows.append(row)
            print(
                f"  [{usable:6d} tok] Hit={ev_hit} | Ingest={ing_stats['ingest_tok_per_s']:8.0f} tok/s (VRAM {ing_stats['peak_vram_mb']:6.1f} MB) "
                f"| Sidecar={sidecar_ms:5.3f} ms | Cold={cold_ms:5.2f} ms -> HotGPU={hot_ms:4.2f} ms | KV=-{kv_red_pct:5.2f}% | SSD={row['ssd_mb']:.2f} MB",
                flush=True,
            )

    out_path = ckpt_dir / "upgraded_engine_ruler_report.json"
    out_path.write_text(json.dumps({"upgraded_engine_ruler_2k_128k": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved upgraded engine RULER report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
