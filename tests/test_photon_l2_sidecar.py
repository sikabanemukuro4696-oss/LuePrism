"""End-to-End Test for Stage B: Native PHOTON L2 SSD Bank + Zoom-In Verbatim Sidecar.

Tests on a real 16K-token Japanese/English technical corpus + trained `Tomoshibi-1.5B-PHOTON-3Level-v1`:
  1. 16K Needle (`PHOTON-8492` buried at 50% depth): rank-1 exact Sidecar hit + ms latency.
  2. Multi-paper / Shinkansen exact metrics (`arXiv:2512.20687`, `1964年10月1日`, `210キロメートル`): rank-1 exact hit.
  3. Unanswerable / fabricated question: Evidence Gate triggers automatic abstention (`abstained=True`).
  4. Real trained `Tomoshibi3LevelPHOTON` L2 mount + Zoom-In RecGen end-to-end execution.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.core.photon_l2_ssd_bank import PhotonL2SSDBank
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def main() -> None:
    model_dir = os.path.join(ROOT, "models", "Tomoshibi-1.5B-PHOTON-3Level-v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Tomoshibi3LevelPHOTON.from_pretrained(model_dir, device=str(device), dtype=torch.bfloat16).eval()

    filler = (
        "日本の四季折々の気候変化は、モンスーンの影響と複雑な山岳地形によって形成されている。"
        "地方ごとに降水分布や気温差が大きく、農業や建築様式にも多様な地域性が見られる。\n"
    )
    needle_1 = "【重要記録】秘密の識別コードは PHOTON-8492 です。管轄プロジェクトは Tsukiakari-v2 である。\n"
    paper_fact = (
        "論文 arXiv:2512.20687 の実験では、3階層 4x4=16 PHOTON により KV キャッシュが 96.35% 削減され、"
        "INT8 L2 バンクは 100万トークンあたり 0.50 GB で NVMe SSD に収まることが確認された。\n"
    )
    rail_fact = "東海道新幹線は 1964年10月1日 に東京〜新大阪間で開業し、当時の最高速度は時速210キロメートルであった。\n"

    # Build ~16,000-token document with facts distributed at 25%, 50%, 75% depth!
    doc_text = (filler * 95) + paper_fact + (filler * 95) + needle_1 + (filler * 95) + rail_fact + (filler * 95)
    doc_ids = tok(doc_text, return_tensors="pt").input_ids.to(device)
    print(f"[16K Doc] tokens={doc_ids.shape[1]:,} | chars={len(doc_text):,}", flush=True)

    tmp_dir = tempfile.mkdtemp(prefix="photon_sidecar_16k_")
    try:
        bank = PhotonL2SSDBank(tmp_dir, quant="int8")
        meta = bank.ingest_document(
            model,
            doc_ids,
            title="16K_Paper_and_Facts",
            slot_key="doc_16k",
            eos_token_id=tok.eos_token_id,
            source_text=doc_text,
        )
        sidecar_bytes = (bank.shards_dir / f"{meta.shard_id}.sidecar.json").stat().st_size
        print(
            f"[Ingest 16K] L2_INT8={meta.file_bytes/1024**2:.2f} MB ({meta.file_bytes/doc_ids.shape[1]:.1f} B/tok) | "
            f"Sidecar={sidecar_bytes/1024:.1f} KB",
            flush=True,
        )

        # Test 1: 16K Needle exact Zoom-In
        z1 = bank.zoom_in_spans(meta.shard_id, "秘密の識別コードと管轄プロジェクトは何ですか？", top_k=2)
        assert z1["has_evidence"] and "PHOTON-8492" in z1["spans"][0]["text"], f"Needle miss: {z1}"
        print(f"[Zoom 16K Needle] HIT=True | score={z1['top_score']} | zoom={z1['zoom_ms']} ms | span={z1['spans'][0]['text'][:55]}...", flush=True)

        # Test 2: Academic Paper arXiv ID & KV metric exact Zoom-In
        z2 = bank.zoom_in_spans(meta.shard_id, "arXiv:2512.20687 の KV 削減率と 100万トークンあたりの容量は？", top_k=2)
        assert z2["has_evidence"] and "96.35%" in z2["spans"][0]["text"] and "0.50 GB" in z2["spans"][0]["text"], f"Paper miss: {z2}"
        print(f"[Zoom Paper Fact] HIT=True | score={z2['top_score']} | zoom={z2['zoom_ms']} ms | span={z2['spans'][0]['text'][:55]}...", flush=True)

        # Test 3: Shinkansen date & speed exact Zoom-In
        z3 = bank.zoom_in_spans(meta.shard_id, "東海道新幹線の開業日と当時の最高速度は？", top_k=2)
        assert z3["has_evidence"] and "1964年10月1日" in z3["spans"][0]["text"] and "210キロメートル" in z3["spans"][0]["text"], f"Rail miss: {z3}"
        print(f"[Zoom Rail Fact]  HIT=True | score={z3['top_score']} | zoom={z3['zoom_ms']} ms | span={z3['spans'][0]['text'][:55]}...", flush=True)

        # Test 4: Fabricated / unanswerable question -> MUST abstain cleanly!
        ans_abs, info_abs = bank.query_shard_zoom_in(
            model, tok, meta.shard_id, "火星の地下鉄道の初乗り運賃はいくらですか？", max_new_tokens=24
        )
        assert info_abs["abstained"] is True, f"Should have abstained: {info_abs}"
        print(f"[Abstention Gate] abstained=True | top_score={info_abs['zoom']['top_score']} | ans={ans_abs}", flush=True)

        # Test 5: Full L2 SSD Mount + Zoom-In RecGen on real trained Tomoshibi-1.5B-PHOTON-3Level-v1!
        ans_live, info_live = bank.query_shard_zoom_in(
            model, tok, meta.shard_id, "秘密の識別コードと管轄プロジェクトは何ですか？", max_new_tokens=24
        )
        print(
            f"[Live 16K Zoom-In RecGen] mount={info_live['mount_ms']} ms | zoom={info_live['zoom']['zoom_ms']} ms | "
            f"tps={info_live['recgen_tps']} tok/s | KV_red={info_live['kv_reduction_pct']}% | out={ans_live[:60]!r}",
            flush=True,
        )
        print("STAGE_B_L2_SIDECAR_ALL_PASS", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
