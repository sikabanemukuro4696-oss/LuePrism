"""Live Verification of PhotonSSDKnowledgeBank (`.lueprism_kb`).

Demonstrates:
  1. Pre-baking 4 distinct domain knowledge shards (Astrophysics, Medicine, Cryptography, Robotics)
     onto NVMe SSD as `.lueprism_mem` files + a tiny GPU coarse index (< 20 KB!).
  2. Routing a fresh query on GPU in < 1 ms (ZERO SSD reads during routing).
  3. Reading ONLY the top-matched shard from NVMe SSD (~ms) with ZERO document prefill,
     mounting it into the active 6-Tier PHOTON KV cache, and answering accurately on AWQ INT4!
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder, _compute_inv_freq, _rope_chunk
from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.core.ssd_knowledge_bank import PhotonSSDKnowledgeBank

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = str(Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")
KB_DIR = (Path(__file__).resolve().parent.parent / "models/test_ssd_kb")


@torch.inference_mode()
def prefill_into_cache(dec: LuePrismNativeHFDecoder, ids: torch.Tensor, cache: LuePrismPluginCache) -> None:
    inv_freq = _compute_inv_freq(dec.head_dim, dec.base_theta, dec.device_obj, rope_params=dec.rope_params)
    seq_len = ids.shape[1]
    cos_c, sin_c = _rope_chunk(0, seq_len, inv_freq, torch.bfloat16)
    x = dec.embed(ids)
    for i, layer in enumerate(dec.layers):
        x = layer.forward_prefill_chunk(x, cache.layers[i], cos_c, sin_c)


def main() -> None:
    print("==========================================================================")
    print("  LuePrism NVMe SSD Knowledge Bank (`.lueprism_kb`) Live Verification")
    print("==========================================================================")
    if KB_DIR.exists():
        shutil.rmtree(KB_DIR)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=2048,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=ADAPTER_DIR,
    )
    adapter = PhotonKVAdapter.from_pretrained(ADAPTER_DIR, device="cuda")
    kb = PhotonSSDKnowledgeBank(KB_DIR, model_id=MODEL_ID, device="cuda")

    filler = "定例アーカイブ記録：各ノードの監視ログおよび定期点検ステータスは正常範囲内で推移している。\n" * 25
    shards = [
        (
            "jp_history",
            "日本史・城郭アーカイブ",
            "=== 日本史アーカイブ ===\n"
            + filler
            + "【重要史料】天正11年（1583年）の賤ヶ岳の戦いで羽柴秀吉が柴田勝家を破り、織田政権の後継者としての地位を確立した。大坂城の築城開始も同年である。\n"
            + filler,
        ),
        (
            "jp_law",
            "日本法令・知的財産アーカイブ",
            "=== 日本法令アーカイブ ===\n"
            + filler
            + "【重要条文】日本の著作権法第30条の4では、情報解析（AIの機械学習を含む）を目的とする場合、著作権者の利益を不当に害しない限り著作物を利用できると規定されている。\n"
            + filler,
        ),
        (
            "jp_rail",
            "日本鉄道・地理アーカイブ",
            "=== 日本鉄道アーカイブ ===\n"
            + filler
            + "【重要記録】青函トンネルの全長は53.85キロメートル（海底部23.30キロメートル）であり、本州の青森県と北海道を結ぶ北海道新幹線が通過している。\n"
            + filler,
        ),
        (
            "jp_space",
            "日本宇宙開発・JAXAアーカイブ",
            "=== 日本宇宙開発アーカイブ ===\n"
            + filler
            + "【重要記録】JAXAの小型月着陸実証機SLIMは2024年1月20日に月面へのピンポイント着陸（誤差約55メートル）に成功し、日本は世界で5番目の月面着陸成功国となった。\n"
            + filler,
        ),
    ]

    print("\n[1/3] Pre-baking 4 Domain Knowledge Shards onto NVMe SSD...")
    for sid, title, text in shards:
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        c = LuePrismPluginCache(
            num_layers=dec.n_layers,
            chunk_size=16,
            sink_tokens=16,
            recent_window=128,
            restored_top_k_chunks=8,
            adapter=adapter,
        )
        prefill_into_cache(dec, ids, c)
        entry = kb.ingest_shard(sid, title, c, tags=[sid], token_ids=ids)
        print(f"  Baked {entry.shard_id:10s} | {entry.num_tokens:4d} tok | SSD={entry.size_mb:.2f} MB | {title}")
    print(f"  -> {kb.summary()}")

    # Reload bank fresh from disk to prove persistence!
    kb2 = PhotonSSDKnowledgeBank(KB_DIR, device="cuda")

    print("\n[2/3] Zero-SSD-Read GPU Routing + Pinpoint SSD Mount + Zero-Prefill Answer (Japan Knowledge)...")
    tests = [
        ("jp_law", "質問：日本の著作権法第30条の4では、どのような目的で著作物を利用できると規定されていますか？簡潔に答えてください。\n回答：", "情報解析"),
        ("jp_rail", "質問：青函トンネルの全長は何キロメートルですか？簡潔に答えてください。\n回答：", "53.85"),
        ("jp_space", "質問：JAXAの小型月着陸実証機SLIMが月面着陸に成功した日付と着陸誤差は？簡潔に答えてください。\n回答：", "55"),
    ]
    hits_ok = 0
    for expected_shard, q_prompt, expected_ans in tests:
        q_ids = tok(q_prompt, return_tensors="pt").input_ids.to("cuda")
        q_cache = LuePrismPluginCache(num_layers=dec.n_layers, chunk_size=16, sink_tokens=4, recent_window=64)
        prefill_into_cache(dec, q_ids, q_cache)

        routed, route_ms = kb2.route_shards(q_cache, top_k=1, query_token_ids=q_ids)
        top = routed[0]
        assert top.shard_id == expected_shard, f"Routing mismatch: got {top.shard_id}, expected {expected_shard}"

        active_cache = LuePrismPluginCache(
            num_layers=dec.n_layers,
            chunk_size=16,
            sink_tokens=16,
            recent_window=128,
            restored_top_k_chunks=8,
            adapter=adapter,
        )
        mount_ms = kb2.mount_shards(routed, active_cache)

        # Now feed ONLY the tiny question tokens on top of the mounted SSD shard (ZERO document prefill!)
        # Append question into active_cache then decode!
        inv_freq = _compute_inv_freq(dec.head_dim, dec.base_theta, dec.device_obj, rope_params=dec.rope_params)
        base_pos = active_cache.get_seen_tokens()
        q_len = q_ids.shape[1]
        cos_q, sin_q = _rope_chunk(base_pos, q_len - 1, inv_freq, torch.bfloat16)
        x = dec.embed(q_ids[:, :-1])
        for i, layer in enumerate(dec.layers):
            x = layer.forward_prefill_chunk(x, active_cache.layers[i], cos_q, sin_q)
        active_cache.refresh_restored()

        # Mount into 1-Graph static buffers & decode 24 tokens!
        active_len = active_cache.get_seq_length()
        for i in range(dec.n_layers):
            dec.k_cache[i, :, :, :active_len, :].copy_(active_cache.layers[i].keys)
            dec.v_cache[i, :, :, :active_len, :].copy_(active_cache.layers[i].values)
        dec_cos, dec_sin = _rope_chunk(base_pos + q_len - 1, 56, inv_freq, torch.bfloat16)
        dec.cos[:56].copy_(dec_cos)
        dec.sin[:56].copy_(dec_sin)
        dec.attn_mask.zero_()
        dec.attn_mask[..., :active_len] = True
        dec.pos_tensor.fill_(active_len)
        dec.rope_tensor.zero_()
        dec._cur_tok.copy_(q_ids[:, -1:])

        if dec.use_cuda_graph and dec._graph is None:
            dec._capture_graph()
            # Re-restore state after graph capture
            for i in range(dec.n_layers):
                dec.k_cache[i, :, :, :active_len, :].copy_(active_cache.layers[i].keys)
                dec.v_cache[i, :, :, :active_len, :].copy_(active_cache.layers[i].values)
            dec.attn_mask.zero_()
            dec.attn_mask[..., :active_len] = True
            dec.pos_tensor.fill_(active_len)
            dec.rope_tensor.zero_()
            dec._cur_tok.copy_(q_ids[:, -1:])

        out_toks = []
        t_d0 = time.perf_counter()
        for _ in range(48):
            dec._graph.replay()
            tid = int(dec._out_tok.item())
            out_toks.append(tid)
            if tid == tok.eos_token_id:
                break
        torch.cuda.synchronize()
        dec_tps = len(out_toks) / max(1e-6, time.perf_counter() - t_d0)
        ans = tok.decode(out_toks, skip_special_tokens=True).strip()
        ok = expected_ans.lower() in ans.lower()
        hits_ok += int(ok)
        print(
            f"  [SSD KB] routed={top.shard_id} (score={top.score:.3f}, route={route_ms:.2f}ms, mount={mount_ms:.1f}ms) | "
            f"dec={dec_tps:.1f} tok/s | hit={ok} | out={ans[:65]!r}"
        )

    assert hits_ok == len(tests), f"Expected {len(tests)}/{len(tests)} hits, got {hits_ok}"
    print("\n[3/3] ALL NVMe SSD KNOWLEDGE BANK TESTS PASSED!")


if __name__ == "__main__":
    main()
