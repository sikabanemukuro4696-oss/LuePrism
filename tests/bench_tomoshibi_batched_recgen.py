"""Parity & Throughput Benchmark for `TomoshibiBatchedRecGenEngine` (`B = 1, 4, 8, 16`).

Verifies on local RTX 5060 Ti 8GB with real trained `Tomoshibi-1.5B-PHOTON-3Level-v1`:
  1. Bit-for-bit greedy parity at B=1 vs `model.generate_recgen_3level`.
  2. Batched shared-prompt RLVR rollout throughput across B = 1, 4, 8, 16 (64 tokens/seq).
"""

from __future__ import annotations

import os
import sys

import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.backends.tomoshibi_batched_recgen import TomoshibiBatchedRecGenEngine
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def main() -> None:
    model_dir = os.path.join(ROOT, "models", "Tomoshibi-1.5B-PHOTON-3Level-v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Tomoshibi3LevelPHOTON.from_pretrained(model_dir, device=str(device), dtype=torch.bfloat16).eval()
    eng = TomoshibiBatchedRecGenEngine(model)

    prompt = "日本の高度経済成長期に開業した東海道新幹線について、開業年と特徴を簡潔に説明してください。\n答え: "
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    # Pad prompt to clean 128 tokens
    if ids.shape[1] < 128:
        ids = torch.cat([ids, ids[:, : 128 - ids.shape[1]]], dim=1)

    # 1) Exact B=1 Greedy Parity Check
    ref_ids, ref_stats = model.generate_recgen_3level(ids, max_new_tokens=32, eos_token_id=None)
    bat_ids, bat_stats = eng.generate_batched(ids, batch_size=1, max_new_tokens=32, temperature=0.0, eos_token_id=None)
    exact = bool(torch.equal(ref_ids, bat_ids))
    print(f"[B=1 Parity] exact_match={exact} | ref={ref_stats.tps:.1f} tok/s | batched_B1={bat_stats.agg_tps:.1f} tok/s", flush=True)
    assert exact, "Batched B=1 greedy mismatch vs generate_recgen_3level!"

    # 2) RLVR Rollout Throughput Sweep (B = 1, 4, 8, 16, 64 tokens/seq, temperature=0.8)
    print("\n=== Batched RecGen Throughput (RTX 5060 Ti 8GB, BF16 Eager, 64 tok/seq) ===", flush=True)
    for bsz in (1, 4, 8, 16):
        torch.cuda.reset_peak_memory_stats()
        out_ids, st = eng.generate_batched(
            ids, batch_size=bsz, max_new_tokens=64, temperature=0.8, top_p=0.95, eos_token_id=None
        )
        vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"  B={bsz:2d} | agg={st.agg_tps:7.1f} tok/s | per_seq={st.per_seq_tps:5.1f} tok/s | "
            f"total={st.total_generated_tokens:4d} tok in {st.elapsed_sec:.2f}s | "
            f"L2_steps={st.l2_steps_executed} | KV_red={st.kv_reduction_pct:.1f}% | VRAM={vram_gb:.2f}GB",
            flush=True,
        )
    print("BATCHED_RECGEN_ALL_PASS", flush=True)


if __name__ == "__main__":
    main()
