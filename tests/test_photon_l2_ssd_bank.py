"""Unit & Parity Test for Native PHOTON L2 SSD Knowledge Bank (`PhotonL2SSDBank`).

Verifies on GPU:
  1. Exact BF16 prefill parity: SSD-mounted L2 shard + query produces IDENTICAL tokens to full prefill!
  2. INT8 shard compression (~0.5 KB/token vs ~28 KB/token flat Qwen = ~55x smaller!) + fast mount.
  3. Hybrid L2 semantic + IDF entity routing accuracy (3/3 shards).
  4. Temporal `slot_key` atomic overwrite (zero stale shard accumulation).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import torch
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.core.photon_l2_ssd_bank import PhotonL2SSDBank
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_only = bool(os.environ.get("HF_HUB_OFFLINE"))

    # Use exact Qwen2.5-1.5B dimensions (28L -> 16L L2, 2 KV heads, head_dim=128) for real byte-size measurement!
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    base = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).to(device)
    model = Tomoshibi3LevelPHOTON(base, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0).eval()

    tmp_dir = tempfile.mkdtemp(prefix="photon_l2_ssd_")
    try:
        # 1) Exact BF16 Prefill Parity Test (SSD mount vs direct full prefill)
        doc_ids = torch.randint(100, 10000, (1, 1024), device=device)
        qry_ids = torch.randint(100, 10000, (1, 32), device=device)
        full_ids = torch.cat([doc_ids, qry_ids], dim=1)

        gen_direct, _ = model.generate_recgen_3level(full_ids, max_new_tokens=16, eos_token_id=None)

        bank_bf16 = PhotonL2SSDBank(os.path.join(tmp_dir, "bf16"), quant="bf16")
        meta_bf16 = bank_bf16.ingest_document(model, doc_ids, title="doc_bf16", slot_key="s0")
        gen_mounted_bf16, info_bf16 = bank_bf16.query_shard_recgen(model, meta_bf16.shard_id, qry_ids, max_new_tokens=16)

        bf16_match = bool(torch.equal(gen_direct, gen_mounted_bf16))
        print(
            f"[BF16 Parity] exact_match={bf16_match} | bytes/tok={info_bf16['bytes_per_token']} B | "
            f"mount={info_bf16['mount_ms']} ms | KV_red={info_bf16['kv_reduction_pct']}%",
            flush=True,
        )
        assert bf16_match, "BF16 SSD mount did not match direct full prefill!"

        # 2) INT8 Compression + Routing + Temporal Overwrite Test
        bank_int8 = PhotonL2SSDBank(os.path.join(tmp_dir, "int8"), quant="int8")
        d0 = torch.cat([torch.full((1, 16), 20001, device=device), torch.randint(100, 500, (1, 1008), device=device)], dim=1)
        d1 = torch.cat([torch.full((1, 16), 30002, device=device), torch.randint(500, 900, (1, 1008), device=device)], dim=1)
        d2 = torch.cat([torch.full((1, 16), 40003, device=device), torch.randint(900, 1300, (1, 1008), device=device)], dim=1)

        m0 = bank_int8.ingest_document(model, d0, title="Doc_Alpha", slot_key="alpha")
        m1 = bank_int8.ingest_document(model, d1, title="Doc_Beta", slot_key="beta")
        m2 = bank_int8.ingest_document(model, d2, title="Doc_Gamma", slot_key="gamma")

        # Overwrite alpha in-place -> shard count MUST stay 3!
        m0_v2 = bank_int8.ingest_document(model, d0, title="Doc_Alpha_v2", slot_key="alpha")
        assert len(bank_int8.shards) == 3 and m0_v2.shard_id == m0.shard_id

        # Route 3 queries -> must hit exact shard 3/3!
        hits = 0
        for target_meta, marker in [(m0_v2, 20001), (m1, 30002), (m2, 40003)]:
            q = torch.cat([torch.full((1, 16), marker, device=device), torch.randint(10, 50, (1, 16), device=device)], dim=1)
            top = bank_int8.route_query(model, q, top_k=1)[0][0]
            hits += int(top.shard_id == target_meta.shard_id)
        _, info_int8 = bank_int8.query_shard_recgen(model, m0_v2.shard_id, qry_ids, max_new_tokens=16)
        print(
            f"[INT8 Bank] routing={hits}/3 | bytes/tok={info_int8['bytes_per_token']} B "
            f"(~{info_int8['bytes_per_token'] * 1_000_000 / 1024**3:.2f} GB per 1M tok!) | "
            f"mount={info_int8['mount_ms']} ms | overwrite_ok=True",
            flush=True,
        )
        assert hits == 3, f"Routing expected 3/3, got {hits}/3"
        assert info_int8["bytes_per_token"] < 700, f"Expected ~550 B/tok INT8, got {info_int8['bytes_per_token']}"
        print("PHOTON_L2_SSD_BANK_ALL_PASS", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
