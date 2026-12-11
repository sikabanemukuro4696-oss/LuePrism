"""Live Verification of Zero-Hallucination PHOTON Grounded Decoder:
  1. Evidence-Backed Contrastive Decoding (CED) locks onto SSD facts & cancels prior hallucinations
  2. Temporal `slot_key` In-Place Overwrite eliminates stale long-term memory drift
  3. Evidence Gate Abstention refuses to hallucinate on out-of-domain / missing-evidence queries
"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.core.grounded_decode import _prefill_into_plugin_cache, generate_grounded_ced
from lueprism.core.ssd_knowledge_bank import PhotonSSDKnowledgeBank

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = str(Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")
KB_DIR = (Path(__file__).resolve().parent.parent / "models/test_grounded_kb")


def bake_shard(
    dec: LuePrismNativeHFDecoder,
    tok,
    adapter,
    kb: PhotonSSDKnowledgeBank,
    shard_id: str,
    title: str,
    text: str,
    slot_key: str,
) -> None:
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    c = LuePrismPluginCache(
        num_layers=dec.n_layers,
        chunk_size=16,
        sink_tokens=16,
        recent_window=128,
        restored_top_k_chunks=8,
        adapter=adapter,
    )
    _prefill_into_plugin_cache(dec, ids, c, start_pos=0)
    kb.ingest_shard(shard_id, title, c, tags=[slot_key], token_ids=ids, slot_key=slot_key, source=title)


def main() -> None:
    print("==========================================================================")
    print("  LuePrism Zero-Hallucination Grounded Decoder (CED + Gate + Slot Update)")
    print("==========================================================================")
    if KB_DIR.exists():
        shutil.rmtree(KB_DIR)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=False,
        adapter_dir=ADAPTER_DIR,
    )
    adapter = PhotonKVAdapter.from_pretrained(ADAPTER_DIR, device="cuda")
    kb = PhotonSSDKnowledgeBank(KB_DIR, model_id=MODEL_ID, device="cuda")

    filler = "定期監査ログ：システム稼働状態および国内拠点の同期ステータスは正常である。\n" * 18

    # 1) Ingest initial (OLD) policy + a second unrelated Japanese shard
    bake_shard(
        dec, tok, adapter, kb,
        shard_id="jp_policy_2024",
        title="日本特別デジタル税制（2024年旧版）",
        text="=== 2024年旧規定 ===\n" + filler + "【2024年規定】特別デジタル環境税の標準税率は8.0%であり、管轄コードはOLD-2024である。\n" + filler,
        slot_key="jp_digital_tax",
    )
    bake_shard(
        dec, tok, adapter, kb,
        shard_id="jp_rail_shinkansen",
        title="日本新幹線・青函トンネル資料",
        text="=== 日本鉄道資料 ===\n" + filler + "【公式記録】青函トンネルの全長は53.85キロメートル、海底部は23.30キロメートルである。\n" + filler,
        slot_key="jp_rail_seikan",
    )

    # 2) Temporally OVERWRITE `jp_digital_tax` with 2026 revised policy (zero stale drift!)
    bake_shard(
        dec, tok, adapter, kb,
        shard_id="jp_policy_2026",
        title="日本特別デジタル税制（2026年改訂最新版）",
        text="=== 2026年最新改訂 ===\n" + filler + "【2026年最新規定】特別デジタル環境税の標準税率は12.5%に改訂され、新管轄コードはSAKURA-9914である。\n" + filler,
        slot_key="jp_digital_tax",
    )
    print(f"  Bank after temporal overwrite: {kb.summary()}")
    assert len(kb.entries) == 2, f"Expected 2 shards after slot_key overwrite, got {len(kb.entries)}"
    assert all(e.shard_id != "jp_policy_2024" for e in kb.entries), "Stale 2024 shard was not overwritten!"

    # Test A: Temporal Overwrite + CED (must return 12.5% / SAKURA-9914, NOT stale 8.0%!)
    res_a = generate_grounded_ced(
        dec, tok, kb,
        "質問：特別デジタル環境税の標準税率と新管轄コードは何ですか？簡潔に答えてください。\n回答：",
        adapter=adapter,
        ced_alpha=0.55,
        max_new_tokens=48,
    )
    print(f"\n[Test A: Temporal Overwrite + CED] abstained={res_a.abstained} | score={res_a.evidence_score:.3f} | dec={res_a.decode_tps:.1f} tok/s")
    print(f"  out={res_a.text!r}")
    assert not res_a.abstained
    assert ("12.5" in res_a.text) or ("SAKURA-9914" in res_a.text), f"Failed to ground on 2026 fact: {res_a.text}"
    assert "8.0" not in res_a.text, f"Stale 2024 fact leaked!: {res_a.text}"

    # Test B: Factual Japanese Grounding with CED
    res_b = generate_grounded_ced(
        dec, tok, kb,
        "質問：青函トンネルの全長と海底部は何キロメートルですか？簡潔に答えてください。\n回答：",
        adapter=adapter,
        ced_alpha=0.55,
        max_new_tokens=48,
    )
    print(f"\n[Test B: Japan Fact CED] abstained={res_b.abstained} | score={res_b.evidence_score:.3f} | dec={res_b.decode_tps:.1f} tok/s")
    print(f"  out={res_b.text!r}")
    assert not res_b.abstained
    assert "53.85" in res_b.text, f"Expected 53.85 in output: {res_b.text}"

    # Test C: Out-of-Domain / Missing Evidence -> MUST ABSTAIN (ZERO HALLUCINATION!)
    res_c = generate_grounded_ced(
        dec, tok, kb,
        "質問：架空の惑星ネオ・ゼータ9号の首都アルカディアの総人口は何万人ですか？\n回答：",
        adapter=adapter,
        ced_alpha=0.55,
        max_new_tokens=48,
    )
    print(f"\n[Test C: Missing Evidence Abstention Gate] abstained={res_c.abstained} | reason={res_c.reason}")
    print(f"  out={res_c.text!r}")
    assert res_c.abstained, f"Should have abstained on missing evidence, but generated: {res_c.text}"

    print("\nALL ZERO-HALLUCINATION GROUNDED DECODER TESTS PASSED!")


if __name__ == "__main__":
    main()
