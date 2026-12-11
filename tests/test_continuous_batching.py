"""Verify LuePrism PHOTON-Native Continuous Batching on real `ja-250m` (RTX 5060 Ti).

Tests:
  1. Mixed-length prompt (32, 128, 512, 1024 tok) + mixed max_new_tokens (32, 64, 128, 256)
     scheduled across 48 requests on a 16-slot Continuous Batcher.
  2. Verifies exact token-level consistency vs standalone B=1 execution.
  3. Measures end-to-end mixed-workload throughput (tok/s) vs 225.95 baseline.
"""

from __future__ import annotations
from pathlib import Path

import time
import torch

from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine
from lueprism.core.continuous_batching import BatchRequest, PhotonContinuousBatcher


def main() -> None:
    device = "cuda"
    print(f"=== LuePrism PHOTON Continuous Batching Test ({torch.cuda.get_device_name(0)}) ===")
    ckpt = load_photon_jp_checkpoint(str(Path(__file__).resolve().parent.parent / "models/ja-250m"), device=device)

    # 1. Exact match check: standalone B=1 vs ContinuousBatcher(B=1)
    torch.manual_seed(123)
    p_short = torch.randint(10, 50000, (1, 64), device=device)
    p_long = torch.randint(10, 50000, (1, 512), device=device)
    eng_b1 = PhotonJPRecGenEngine(ckpt, batch_size=1, max_l2_len=128, device=device, use_cuda_graph=True)
    ref_short = eng_b1.generate(p_short, max_new_tokens=64)[0].tolist()
    ref_long = eng_b1.generate(p_long, max_new_tokens=128)[0].tolist()

    cb_b1 = PhotonContinuousBatcher(eng_b1)
    cb_b1.add_request(BatchRequest("c1", p_short[0].tolist(), max_new_tokens=64))
    cb_b1.add_request(BatchRequest("c2", p_long[0].tolist(), max_new_tokens=128))
    res_b1 = cb_b1.run_all()
    match_short = res_b1["c1"].generated_ids == ref_short
    match_long = res_b1["c2"].generated_ids == ref_long
    print(f"Exact match B=1 vs CB(B=1) | 64t: {match_short} | 512t: {match_long}")
    assert match_short and match_long, "Continuous batching output diverged from B=1 reference!"
    del eng_b1, cb_b1
    torch.cuda.empty_cache()

    # 2. Continuous Batching with 16 slots and 48 heterogeneous requests
    eng_b16 = PhotonJPRecGenEngine(ckpt, batch_size=16, max_l2_len=128, device=device, use_cuda_graph=True)
    batcher = PhotonContinuousBatcher(eng_b16)

    # Warmup graph
    batcher.add_request(BatchRequest("warmup", p_short[0].tolist(), max_new_tokens=16))
    batcher.run_all()
    batcher.completed.clear()

    prompt_lens = [32, 128, 256, 512, 1024]
    gen_lens = [32, 64, 128, 256]
    total_gen_tokens = 0
    for i in range(48):
        plen = prompt_lens[i % len(prompt_lens)]
        glen = gen_lens[i % len(gen_lens)]
        ids = torch.randint(10, 50000, (plen,)).tolist()
        batcher.add_request(BatchRequest(f"req_{i:02d}", ids, max_new_tokens=glen))
        total_gen_tokens += glen

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    results = batcher.run_all()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    tps = total_gen_tokens / elapsed
    mult = tps / 225.95
    print(f"Completed requests  : {len(results)} / 48 (mixed prompts 32..1024, mixed gen 32..256)")
    print(f"Total generated     : {total_gen_tokens:,} tokens in {elapsed*1000:.1f} ms")
    print(f"Mixed E2E Throughput: {tps:,.1f} tok/s ({mult:.1f}x vs 225.95 baseline)")

    assert len(results) == 48
    print("=== Continuous Batching Verification: ALL PASS ===")


if __name__ == "__main__":
    main()
