"""Comprehensive RTX 5060 Ti Verification & Benchmark for LuePrism Inference Engine Super-Upgrades:
  1. 3-Tier Virtual Memory (Tier-1 GPU LRU -> Tier-2 Host Pinned RAM -> Tier-3 NVMe SSD)
     + L2 DuoAttention Retrieval-Head Compression on a TRUE 1,000,000-token (495.9 MB) SSD shard.
  2. L2 RadixPrefixCache (16-token chunk prefix sharing) on real `Tomoshibi3LevelPHOTON`.
  3. ContinuousBatchRecGenScheduler (dynamic early-finish slot reclamation, 12 mixed-length reqs).
  4. Live OpenAI-Compatible HTTP Server (`/health`, `/v1/models`, `/v1/cartridges/mount`, `/v1/chat/completions`).
"""

from __future__ import annotations

import json
import tempfile
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file as safetensors_save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from lueprism.backends.lueprism_serving_engine import (
    ContinuousBatchRecGenScheduler,
    L2RadixPrefixCache,
    LuePrismOpenAIServer,
)
from lueprism.core.photon_3tier_vmem import (
    DuoAttentionL2Mask,
    ThreeTierL2VirtualMemory,
)
from lueprism.core.photon_l2_ssd_bank import L2ShardMeta, PhotonL2SSDBank
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def test_1_three_tier_vmem_and_duo() -> None:
    print("=== Test 1: 3-Tier Virtual Memory (GPU -> Pinned RAM -> NVMe SSD) + L2 DuoAttention (1,000,000 Tokens) ===")
    dev = torch.device("cuda")
    n_layers, h_kv, head_dim, m2, d_model = 16, 2, 128, 62_500, 1536
    page_slots = 256
    num_pages = (m2 + page_slots - 1) // page_slots

    duo = DuoAttentionL2Mask.uniform_top_ratio(n_layers, h_kv, keep_ratio=0.5, nope_l2_layers=[3, 7, 11, 15])
    duo_est = duo.estimate_1m_bytes(head_dim=head_dim, l2_slots_1m=m2)
    print(
        f"  L2 DuoAttention (50% Retrieval + 100% NoPE): "
        f"{duo_est['full_1m_mb']} MB -> {duo_est['duo_1m_mb']} MB / 1M tok "
        f"({duo_est['bytes_per_token']} B/tok, {duo_est['compression_ratio']}x compression!)"
    )

    cfg = Qwen2Config(hidden_size=d_model, num_attention_heads=12, num_key_value_heads=h_kv, max_position_embeddings=131072)

    class _Stub:
        def __init__(self):
            self.rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(dev)
            self.nope_l2_set = {3, 7, 11, 15}

    stub = _Stub()
    with tempfile.TemporaryDirectory() as tmpdir:
        bank = PhotonL2SSDBank(tmpdir, quant="int8")
        shard_id = "l2_3tier_1m"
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
            shard_id=shard_id, slot_key="3Tier1M", title="3Tier1M", source_tokens=1_000_000,
            l2_slots=m2, num_l2_layers=n_layers, quant="int8", file_bytes=shard_path.stat().st_size,
            created_at=time.time(), signature=[0.0], token_ids=[], page_slots=page_slots, num_pages=num_pages,
        )
        page_map = {p: (p * page_slots, min(m2, (p + 1) * page_slots)) for p in range(num_pages)}

        # Small Tier-1 GPU LRU (10 pages) + Large Tier-2 Pinned RAM LRU (64 pages) to force GPU->RAM demotion & RAM hit!
        vmem = ThreeTierL2VirtualMemory(max_gpu_pages=10, max_ram_pages=64, duo_mask=duo)
        set_a = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        set_b = [100, 110, 120, 130, 140, 150, 160, 170, 180, 190]

        # 1) Cold Tier-3 SSD Miss for Set A
        c1, _, ms_ssd, st1 = vmem.mount_pages(bank, stub, shard_id, set_a, page_map, dev, torch.bfloat16)
        del c1
        assert st1["ssd_misses"] == 10

        # 2) Hot Tier-1 GPU Hit for Set A
        c2, _, ms_gpu, st2 = vmem.mount_pages(bank, stub, shard_id, set_a, page_map, dev, torch.bfloat16)
        del c2
        assert st2["gpu_hits"] == 10

        # 3) Load Set B -> evicts Set A from GPU into Tier-2 Host Pinned RAM!
        c3, _, _, _ = vmem.mount_pages(bank, stub, shard_id, set_b, page_map, dev, torch.bfloat16)
        del c3
        assert vmem.stats["demotions_to_ram"] == 10

        # 4) Reload Set A -> 10/10 Tier-2 Host Pinned-RAM Hits (ZERO SSD I/O)!
        c4, _, ms_ram, st4 = vmem.mount_pages(bank, stub, shard_id, set_a, page_map, dev, torch.bfloat16)
        del c4
        assert st4["ram_hits"] == 10 and st4["ssd_misses"] == 0
        torch.cuda.empty_cache()

        print(f"  - Tier-3 NVMe SSD Cold Miss (10/10 miss):   {ms_ssd:6.2f} ms")
        print(f"  - Tier-2 Host Pinned-RAM Hit (10/10 RAM):   {ms_ram:6.2f} ms ({ms_ssd/max(0.01, ms_ram):.1f}x faster than SSD!)")
        print(f"  - Tier-1 GPU INT8 Hot Hit   (10/10 GPU):    {ms_gpu:6.2f} ms ({ms_ssd/max(0.01, ms_gpu):.1f}x faster than SSD!)")
        assert ms_gpu < ms_ram < ms_ssd or (ms_gpu < ms_ssd * 0.25 and ms_ram < ms_ssd * 0.6)
    print("PASS: Test 1\n")


def test_2_3_4_serving_engine() -> None:
    print("=== Tests 2, 3, 4: L2 RadixTree + Continuous Batching + Live OpenAI Server (Real Tomoshibi-1.5B) ===")
    dev = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    ckpt_dir = Path(r"models/Tomoshibi-1.5B-PHOTON-3Level-v1")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    model = Tomoshibi3LevelPHOTON(
        base, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0, l2_layers=16, l1_layers=6, l0_layers=6, nope_l2_layers=[3, 7, 11, 15]
    ).to(dev, dtype=torch.bfloat16).eval()
    if (ckpt_dir / "model.safetensors").exists():
        model.load_state_dict(load_file(str(ckpt_dir / "model.safetensors"), device="cpu"), strict=False)

    # Test 2: L2 RadixPrefixCache on shared ~16K-token paper prefix
    radix = L2RadixPrefixCache(max_entries=64)
    shared_prefix = "LuePrismは3階層PHOTONとNVMe SSD仮想記憶を組み合わせた超長文推論エンジンである。" * 640
    q1 = tok(shared_prefix + "\n質問1: KV削減率は？\n答え: ", return_tensors="pt").input_ids.to(dev)
    q2 = tok(shared_prefix + "\n質問2: 推論速度は？\n答え: ", return_tensors="pt").input_ids.to(dev)
    # Warmup BOTH cold prefill & warm past_l2_cache (non-empty rem_ids!) CUDA paths before timing
    w1 = q1[:, :128]
    w2 = torch.cat([q1[:, :128], q2[:, -16:]], dim=1)
    _, _, _, _ = radix.prefill_with_radix(model, w1)
    _, _, _, _ = radix.prefill_with_radix(model, w2)
    radix = L2RadixPrefixCache(max_entries=64)
    _, _, _, r1 = radix.prefill_with_radix(model, q1)
    _, _, _, r2 = radix.prefill_with_radix(model, q2)
    print(f"  [Test 2 L2 RadixTree] Cold prefill={r1['prefill_ms']} ms (hit={r1['hit_ratio']*100:.1f}%) -> Warm prefix hit={r2['prefill_ms']} ms (hit={r2['hit_ratio']*100:.1f}%, {r1['prefill_ms']/max(0.01, r2['prefill_ms']):.1f}x faster!)")
    assert r2["hit_ratio"] > 0.90 and r2["prefill_ms"] < r1["prefill_ms"]

    # Test 3: ContinuousBatchRecGenScheduler (12 mixed-length requests, max_active=6)
    sched = ContinuousBatchRecGenScheduler(model, max_active=6, radix_cache=radix)
    lengths = [12, 16, 20, 32, 12, 24, 16, 40, 12, 28, 16, 24]
    for i, m_toks in enumerate(lengths):
        p_ids = tok(shared_prefix[:600] + f"\n質問{i}: 要点を簡潔に述べよ。\n答え: ", return_tensors="pt").input_ids
        sched.submit(f"req_{i}", p_ids, max_new_tokens=m_toks, eos_token_id=tok.eos_token_id)
    cb_stats = sched.run_until_empty()
    print(f"  [Test 3 Continuous Batching] {cb_stats}")
    assert cb_stats["completed_requests"] == 12 and cb_stats["total_generated_tokens"] >= 100

    # Test 4: OpenAI-Compatible API (`/health`, `/v1/models`, `/v1/cartridges/mount`, `/v1/chat/completions`)
    srv = LuePrismOpenAIServer(model, tok, model_name="tsukiakari-1.5b-photon")
    code, h_json = srv.handle_request("GET", "/health")
    assert code == 200 and h_json["status"] == "ok" and h_json["engine"] == "LuePrism"

    code, m_json = srv.handle_request("GET", "/v1/models")
    assert code == 200 and m_json["data"][0]["id"] == "tsukiakari-1.5b-photon"

    code, cm_json = srv.handle_request("POST", "/v1/cartridges/mount", {"cartridge_id": "arxiv_1m_pack_v1"})
    assert code == 200 and cm_json["mounted"] == "arxiv_1m_pack_v1"

    for turn in (1, 2):
        code, c_json = srv.handle_request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "tsukiakari-1.5b-photon",
                "messages": [
                    {"role": "system", "content": shared_prefix[:800]},
                    {"role": "user", "content": f"テスト質問{turn}"},
                ],
                "max_tokens": 16,
            },
        )
        assert code == 200 and c_json["object"] == "chat.completion" and c_json["usage"]["completion_tokens"] > 0
        if turn == 2:
            assert c_json["lueprism"]["radix"]["hit_ratio"] > 0.85
            print(f"  [Test 4 OpenAI API] /v1/chat/completions OK | Turn-2 Radix hit={c_json['lueprism']['radix']['hit_ratio']*100:.1f}% | tps={c_json['lueprism']['tps']} tok/s | KV_red={c_json['lueprism']['kv_reduction_pct']}%")

    del model
    torch.cuda.empty_cache()
    print("PASS: Tests 2, 3, 4\n")


if __name__ == "__main__":
    test_1_three_tier_vmem_and_duo()
    test_2_3_4_serving_engine()
    print("ALL LUEPRISM ENGINE SUPER-UPGRADE TESTS PASSED!")
