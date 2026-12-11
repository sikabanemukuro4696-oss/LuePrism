"""Brutal Stress-Test & Benchmark Suite for Complex 1,000,000-Token Contexts on RTX 5060 Ti.

Tests ALL 5 real-world complex 1M-token failure modes simultaneously:
  1. 2-Hop Bridge Entity Reasoning across 1M tokens (`arXiv:2603.44102` -> `KURODA-NB3SN` -> `4.18 K`).
  2. O(1) Cross-Reference Graph Traversal (`Theorem 4.2` pointer at p.30 -> definition at p.165).
  3. Temporal Contradiction & Supersession Audit (`2024 v1 1250万円` vs `2026 v3 訂正 1890万円`).
  4. Sub-millisecond MMR Diversification against 20 near-duplicate redundant pages.
  5. Multi-Turn `L2PageLRUCache` on a true 1,000,000-token (495.9 MB) INT8 SSD shard.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from lueprism.core.photon_1m_complex import (
    Complex1MContextEngine,
    select_mmr_diverse_pages,
)
from lueprism.core.photon_1m_context import (
    FastInvertedSidecarIndex,
    build_l3_chapter_map,
)
from lueprism.core.photon_l2_ssd_bank import (
    L2ShardMeta,
    PhotonL2SSDBank,
    build_dsa_lightning_index,
)


def run_complex_1m_stress_suite() -> None:
    print("=== Brutal Complex 1,000,000-Token Context Stress Suite (RTX 5060 Ti) ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_layers, h_kv, head_dim, m2, d_model = 16, 2, 128, 62_500, 1536
    page_slots = 256  # 245 pages = 1,000,000 tokens
    num_pages = (m2 + page_slots - 1) // page_slots

    cfg = Qwen2Config(hidden_size=d_model, num_attention_heads=12, num_key_value_heads=h_kv, max_position_embeddings=131072)

    class _Stub:
        def __init__(self):
            self.rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(dev)
            self.nope_l2_set = {3, 7, 11, 15}

    stub = _Stub()

    # Build a 245-page (~1M-token equivalent structure) complex document with planted traps!
    boiler = "階層型潜在圧縮と長文推論基盤の理論解析に関する一般的な背景説明をここに記載する。" * 3
    page_texts = [f"【Page {p}】" + boiler for p in range(num_pages)]

    # Trap 1: 2-Hop Bridge Entity (p.12 -> p.198)
    page_texts[12] = "【Page 12】論文 arXiv:2603.44102 の筆頭著者が開発した新型超伝導合金の名称は KURODA-NB3SN である。"
    page_texts[198] = "【Page 198】合金 KURODA-NB3SN の臨界冷却温度は 4.18 K であり、臨界磁場は 29.4 T を記録した。"

    # Trap 2: Explicit Cross-Reference (p.30 -> Theorem 4.2 at p.165; ZERO overlapping query words in p.165!)
    page_texts[30] = "【Page 30】PHOTON階層圧縮の主要収束率の誤差上限に関する厳密な証明は Theorem 4.2 を参照せよ。"
    page_texts[165] = "【Theorem 4.2】r=16 における理論定数は 0.0021 以下であることが導かれる。"

    # Trap 3: Temporal Contradiction & Supersession (p.20 vs p.215)
    page_texts[20] = "【2024年 v1 初版】プロジェクト・アークの年間計算予算は 1250万円 として初期承認された。"
    page_texts[215] = "【2026年 v3 改訂・訂正】プロジェクト・アークの年間計算予算は 1890万円 に更新された（2024年 v1 を訂正）。"

    full_text = "\n".join(page_texts)
    page_char_offsets = []
    cur_c = 0
    for pt in page_texts:
        page_char_offsets.append(cur_c)
        cur_c += len(pt) + 1

    # Build synthetic 1M-token L2 latents + 20 near-duplicate pages (50..69) for MMR test
    torch.manual_seed(7)
    z2_1m = F.normalize(torch.randn(m2, d_model, dtype=torch.float32), dim=-1) * 0.1
    dup_vec = F.normalize(torch.randn(d_model, dtype=torch.float32), dim=-1)
    for p in range(50, 70):
        z2_1m[p * page_slots : (p + 1) * page_slots] = dup_vec.unsqueeze(0) + 0.01 * torch.randn(page_slots, d_model)
    distinct_a = F.normalize(torch.randn(d_model, dtype=torch.float32), dim=-1)
    distinct_b = F.normalize(torch.randn(d_model, dtype=torch.float32), dim=-1)
    z2_1m[140 * page_slots : 141 * page_slots] = distinct_a.unsqueeze(0)
    z2_1m[220 * page_slots : 221 * page_slots] = distinct_b.unsqueeze(0)

    lindex = build_dsa_lightning_index(z2_1m, page_slots=page_slots, sub_probes=4)
    sidecar_idx, sc_build_ms = FastInvertedSidecarIndex.build(full_text, surprise_keep_ratio=1.0)
    chapters = build_l3_chapter_map(num_pages, page_slots, m2, num_chapters=16, sidecar_spans=sidecar_idx.spans, source_chars=len(full_text))

    with tempfile.TemporaryDirectory() as tmpdir:
        bank = PhotonL2SSDBank(tmpdir, quant="int8")
        shard_id = "l2_complex_1m"
        base_q = torch.randint(-127, 127, (1, h_kv, m2, head_dim), dtype=torch.int8)
        base_s = torch.full((1, h_kv, m2, 1), 0.015, dtype=torch.float16)
        tensors = {"cur_meta_l2": torch.zeros(1, 4, d_model, dtype=torch.bfloat16), "l2_pos": torch.tensor([m2], dtype=torch.int64)}
        for i in range(n_layers):
            tensors[f"l{i}_k_q"] = base_q.clone()
            tensors[f"l{i}_k_s"] = base_s.clone()
            tensors[f"l{i}_v_q"] = base_q.clone()
            tensors[f"l{i}_v_s"] = base_s.clone()
        shard_path = bank.shards_dir / f"{shard_id}.safetensors"
        safetensors_save_file(tensors, str(shard_path))

        bank.shards[shard_id] = L2ShardMeta(
            shard_id=shard_id,
            slot_key="Complex1M",
            title="Complex1M",
            source_tokens=1_000_000,
            l2_slots=m2,
            num_l2_layers=n_layers,
            quant="int8",
            file_bytes=shard_path.stat().st_size,
            created_at=time.time(),
            signature=[0.0],
            token_ids=[],
            page_slots=page_slots,
            num_pages=num_pages,
        )

        engine = Complex1MContextEngine(
            bank, shard_id, sidecar_idx, lindex, chapters, lru_cache_pages=64, page_char_offsets=page_char_offsets
        )
        q_rand = F.normalize(torch.randn(1, d_model, device=dev), dim=-1)

        # --- Stress Test 1: 2-Hop Bridge Entity ---
        res_hop = engine.retrieve_complex("論文 arXiv:2603.44102 の合金の臨界冷却温度は？", q_rand, top_k_pages=8, max_hops=2, device=dev)
        assert "KURODA-NB3SN" in res_hop["bridge_terms"], f"Bridge entity missed: {res_hop['bridge_terms']}"
        assert "4.18 K" in res_hop["evidence_block"], f"Hop-2 target missed: {res_hop['evidence_block']}"
        assert 12 in res_hop["selected_pages"] and 198 in res_hop["selected_pages"], (
            f"selected={res_hop['selected_pages']}, ev={res_hop['evidence_block']}"
        )
        print(f"  [1] 2-Hop Bridge (p.12 -> p.198): PASS | bridge={res_hop['bridge_terms'][:3]} | total={res_hop['timings_ms']['total_retrieval']} ms")

        # --- Stress Test 2: O(1) Cross-Reference Graph (`Theorem 4.2`) ---
        res_xref = engine.retrieve_complex("PHOTON階層圧縮の主要収束率の誤差上限は？", q_rand, top_k_pages=8, max_hops=2, device=dev)
        assert any("thm:4.2" in x for x in res_xref["xref_followed"]), f"XRef not followed: {res_xref['xref_followed']}"
        assert "0.0021" in res_xref["evidence_block"], f"Theorem 4.2 body missed: {res_xref['evidence_block']}"
        assert 165 in res_xref["selected_pages"]
        print(f"  [2] Cross-Ref Graph (p.30 -> p.165): PASS | xref={res_xref['xref_followed']} | total={res_xref['timings_ms']['total_retrieval']} ms")

        # --- Stress Test 3: Temporal Contradiction & Supersession Audit ---
        res_conf = engine.retrieve_complex("プロジェクト・アークの最新の年間計算予算は？", q_rand, top_k_pages=8, max_hops=2, device=dev)
        assert len(res_conf["conflicts"]) >= 1, f"Conflict not detected: {res_conf['evidence_block']}"
        assert "SUPERSEDES" in res_conf["evidence_block"] and "1890万円" in res_conf["evidence_block"]
        first_line = res_conf["evidence_block"].splitlines()[1]
        assert "1890万円" in first_line, f"Latest superseding claim should be ranked #1, got: {first_line}"
        print(f"  [3] Conflict & Supersession (p.20 vs p.215): PASS | conflicts={len(res_conf['conflicts'])} | #1='{first_line[:68]}...' | total={res_conf['timings_ms']['total_retrieval']} ms")

        # --- Stress Test 4: MMR Diversification vs 20 Near-Duplicate Pages ---
        # Give all 20 duplicate pages (50..69) slightly higher raw score (0.95..0.90) than distinct pages 140 (0.88) & 220 (0.87)
        raw_scores = {p: 0.1 for p in range(num_pages)}
        for idx_d, p in enumerate(range(50, 70)):
            raw_scores[p] = 0.95 - 0.002 * idx_d
        raw_scores[140] = 0.88
        raw_scores[220] = 0.87
        naive_top8 = [p for p, _ in sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)[:8]]
        naive_dup_count = sum(1 for p in naive_top8 if 50 <= p < 70)

        mmr_pages, mmr_ms = select_mmr_diverse_pages(raw_scores, lindex, top_k=8, lambda_rel=0.55, fixed_pages=None, device=dev)
        mmr_dup_count = sum(1 for p in mmr_pages if 50 <= p < 70)
        assert naive_dup_count == 8, "Sanity: naive top-8 should collapse onto duplicates"
        assert 140 in mmr_pages and 220 in mmr_pages and mmr_dup_count < naive_dup_count
        print(f"  [4] MMR Diversification (20 dupes): PASS | Naive dupes={naive_dup_count}/8 -> MMR dupes={mmr_dup_count}/8 (pulled p.140 & p.220!) in {mmr_ms:.3f} ms")

        # --- Stress Test 5: Hot-Page INT8 LRU Cache on TRUE 1M-Token (495.9 MB) SSD Shard ---
        pages_t1 = [0, 12, 20, 30, 140, 165, 198, 215, 220, num_pages - 1]
        # Turn 1: Cold SSD Miss (all 10 pages from SSD)
        c1, slots1, ms_cold, stat1 = engine.lru.mount_pages_cached(bank, stub, shard_id, pages_t1, engine.page_ranges_map, dev, torch.bfloat16)
        del c1
        # Turn 2: Full Multi-Turn Cache Hit (all 10 pages in GPU INT8 LRU!)
        c2, slots2, ms_hot, stat2 = engine.lru.mount_pages_cached(bank, stub, shard_id, pages_t1, engine.page_ranges_map, dev, torch.bfloat16)
        del c2
        # Turn 3: Partial Follow-Up Hit (7 hot + 3 new SSD pages)
        pages_t3 = [0, 12, 20, 30, 140, 165, 198, 77, 111, 233]
        c3, slots3, ms_partial, stat3 = engine.lru.mount_pages_cached(bank, stub, shard_id, pages_t3, engine.page_ranges_map, dev, torch.bfloat16)
        del c3
        torch.cuda.empty_cache()

        cache_speedup = ms_cold / max(0.01, ms_hot)
        print(
            f"  [5] 1M-Token L2PageLRUCache (495.9 MB SSD):\n"
            f"      - Turn 1 Cold Miss (0/10 hit):     {ms_cold:6.2f} ms\n"
            f"      - Turn 2 Full Hit  (10/10 hit):    {ms_hot:6.2f} ms ({cache_speedup:.1f}x faster!)\n"
            f"      - Turn 3 Partial   (7/10 hit):     {ms_partial:6.2f} ms"
        )
        assert ms_hot < ms_cold * 0.25, f"Expected >=4x speedup on LRU cache hit, got {ms_hot:.2f} vs {ms_cold:.2f}"

    print("\nALL 5 COMPLEX 1,000,000-TOKEN STRESS TESTS PASSED!")


if __name__ == "__main__":
    run_complex_1m_stress_suite()
