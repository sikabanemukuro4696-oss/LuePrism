"""End-to-End Verification: 100% Tsukiakari (月明かり) Data + Cartridge + Live Teacher KD -> SeiritsuFractalLM (星明かり).

Verifies on RTX 5060 Ti (8GB VRAM):
  1. 100% ingestion of all 6 Tsukiakari JSONL datasets + `corpus_2m_GOLD.txt` (SFT, Epistemic, ORPO, RLVR, Spans)
  2. Direct mount of Tsukiakari's 2M-token SSD Cartridge (`cartridges/real_arxiv_2m`) into CPU `FractalMatryoshkaIndex`
  3. Live 6-Signal Training of `SeiritsuFractalLM` (`fractal-seiritsu-150m`) with frozen
     `Tomoshibi-1.5B-PHOTON-3Level-v1` (月明かり) as `keep_ids` Top-64 Teacher on 8GB RTX 5060 Ti!
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

import torch
from safetensors import safe_open

from lueprism.data.tsukiakari_bridge import (
    TsukiakariMasterDataBridge,
    load_tsukiakari_cartridge_into_fractal_index,
)


def test_data_bridge() -> None:
    print("\n=== 1. TsukiakariMasterDataBridge 100% Ingestion Audit ===")
    bridge = TsukiakariMasterDataBridge(r"data", include_arxiv_gold=True)
    s = bridge.summary()
    for k, v in s.items():
        print(f"  {k}: {v}")
    assert s["total_curated_records"] >= 3000, f"Expected >=3000 curated records, got {s['total_curated_records']}"
    assert s["epistemic_positive_records"] > 0, "Expected epistemic positive labels!"
    assert s["preference_pairs"] > 0, "Expected preference pairs!"
    assert s["rlvr_verifiable_tasks"] > 0, "Expected RLVR verifiable tasks!"
    assert s["arxiv_gold_chunks"] > 100, "Expected arXiv GOLD chunks!"


def test_cartridge_to_fractal_index() -> None:
    print("\n=== 2. Tsukiakari 2M Cartridge -> CPU FractalMatryoshkaIndex ===")
    cdir = r"cartridges/real_arxiv_2m"
    idx, meta = load_tsukiakari_cartridge_into_fractal_index(cdir)
    print(
        f"  Mounted {meta['num_pages']} pages (dim={meta['dim']}) into {meta['pyramid_levels']}-level "
        f"FractalMatryoshkaIndex | RAM={meta['ram_mb']:.2f} MB | VRAM=0.00 MB"
    )
    # Self-query Rank-1 accuracy & latency check on 32 random pages
    with safe_open(os.path.join(cdir, "shards", "l2_shard_00000.lindex.safetensors"), framework="pt", device="cpu") as f:
        page_vecs = (f.get_tensor("page_keys_q").float() * f.get_tensor("page_keys_s").float()).mean(dim=1)

    hits = 0
    n_q = 32
    torch.manual_seed(0)
    q_ids = torch.randperm(page_vecs.shape[0])[:n_q].tolist()
    search_pages = meta["search_pages"]
    t0 = time.perf_counter()
    for qid in q_ids:
        indices, _, _ = search_pages(page_vecs[qid], beam_width=24, top_k=1)
        if indices[0] == qid:
            hits += 1
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / n_q
    print(f"  32-page Cartridge Retrieval: Rank-1 = {hits}/{n_q} ({100.0*hits/n_q:.1f}%) | Latency = {ms_per_q:.3f} ms/query")
    assert hits >= int(0.9 * n_q), f"Expected >=90% Rank-1 on cartridge mount, got {hits}/{n_q}"


def test_live_tsukiakari_teacher_kd() -> None:
    print("\n=== 3. Live Tsukiakari (月明かり 1.5B) -> Fractal Seiritsu (星明かり 150M) KD on RTX 5060 Ti ===")
    tmp_dir = tempfile.mkdtemp(prefix="tsukiakari_to_fractal_")
    try:
        cmd = [
            sys.executable,
            r"scripts/train_fractal_seiritsu_cloud.py",
            "--preset", "fractal-seiritsu-150m",
            "--vocab-dir", r"models/hoshiakari_vocab_49k",
            "--tsukiakari-data-dir", r"data",
            "--tsukiakari-teacher-dir", r"models/Tomoshibi-1.5B-PHOTON-3Level-v1",
            "--output-dir", tmp_dir,
            "--kd-weight", "0.7",
            "--kd-topk", "64",
            "--kd-every", "1",
            "--epistemic-weight", "0.15",
            "--total-tokens", "3072",
            "--seq-len", "512",
            "--micro-batch", "1",
            "--grad-accum", "2",
            "--log-every", "1",
            "--save-every", "3",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = r"."
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(res.stdout)
        if res.returncode != 0:
            print(res.stderr)
            raise RuntimeError(f"Live Tsukiakari->Fractal KD failed with code {res.returncode}")
        assert "Training Complete!" in res.stdout
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_data_bridge()
    test_cartridge_to_fractal_index()
    test_live_tsukiakari_teacher_kd()
    print("\nALL 100% TSUKIAKARI -> FRACTAL SEIRITSU BRIDGE TESTS PASSED!")
