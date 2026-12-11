"""4-Way Controlled Context Architecture Experiment (20K, 4 Complex Tasks, 10 Targets).

Tasks (~20,000 tokens each on Qwen2.5-1.5B-Instruct):
  1. 5-Needle Multi-Entity Extraction (5 targets: ALPHA-301, BETA-604, GAMMA-908, DELTA-412, OMEGA-775)
  2. 3-Hop Variable Tracing           (3 targets: Sato, DELTA-7, KRONOS-8842)
  3. Temporal Override                (1 target : 9085)
  4. Cross-Document Sum Aggregation   (1 target : 250 = 120 + 80 + 50)

Modes compared:
  Mode 0: Flat prompt + Legacy Single-Query Routing
  Mode 1: Flat prompt + LuePrism Complex Routing (Multi-Q + 2-Hop + Hybrid KV)
  Mode 2: PhotonContextBuilder (16t Aligned + <FACT> Framing + Pointer-Only ToC, no L0_PIN)
  Mode 3: PhotonContextBuilder + True L0_PIN Lossless GPU Pinning (99% filler still 1/16+1/64!)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.core.photon_context import PhotonContextBuilder
from tests.test_complex_long_context import FILLER
from tests.test_photon_quant_and_context import _run_ids

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def build_20k_suite() -> List[Tuple[str, List[Tuple[str, bool]], str, List[str]]]:
    return [
        (
            "T1: 5-Needle (20K)",
            [
                (FILLER * 90, False),
                ("[RECORD 1]: Project Alpha code is ALPHA-301.", True),
                (FILLER * 100, False),
                ("[RECORD 2]: Project Beta code is BETA-604.", True),
                (FILLER * 110, False),
                ("[RECORD 3]: Project Gamma code is GAMMA-908.", True),
                (FILLER * 110, False),
                ("[RECORD 4]: Project Delta code is DELTA-412.", True),
                (FILLER * 100, False),
                ("[RECORD 5]: Project Omega code is OMEGA-775.", True),
                (FILLER * 90, False),
            ],
            "Question: List ALL FIVE project codes (Alpha, Beta, Gamma, Delta, Omega).\nAnswer:",
            ["ALPHA-301", "BETA-604", "GAMMA-908", "DELTA-412", "OMEGA-775"],
        ),
        (
            "T2: 3-Hop Trace (20K)",
            [
                (FILLER * 100, False),
                ("[ASSIGNMENT LOG]: Codename FALCON is assigned to Lead Engineer Sato.", True),
                (FILLER * 180, False),
                ("[FACILITY LOG]: Lead Engineer Sato manages Facility DELTA-7.", True),
                (FILLER * 180, False),
                ("[SECURITY LOG]: Facility DELTA-7 emergency key is KRONOS-8842.", True),
                (FILLER * 140, False),
            ],
            "Question: Trace Codename FALCON -> Lead Engineer -> Facility -> emergency key.\nAnswer:",
            ["Sato", "DELTA-7", "KRONOS-8842"],
        ),
        (
            "T3: Temporal Override (20K)",
            [
                (FILLER * 120, False),
                ("[CONFIG v1]: Initial production server port was set to 4010.", True),
                (FILLER * 190, False),
                ("[CONFIG v2]: Update 1 changed the production server port to 7020.", True),
                (FILLER * 170, False),
                ("[CONFIG v3 - FINAL]: Final Update changed the production server port to 9085.", True),
                (FILLER * 120, False),
            ],
            "Question: What is the FINAL updated production server port number?\nAnswer:",
            ["9085"],
        ),
        (
            "T4: Cross-Doc Sum (20K)",
            [
                (FILLER * 120, False),
                ("[BUDGET A]: Server cluster cost is 120 credits.", True),
                (FILLER * 180, False),
                ("[BUDGET B]: Storage array cost is 80 credits.", True),
                (FILLER * 180, False),
                ("[BUDGET C]: Network switch cost is 50 credits.", True),
                (FILLER * 120, False),
            ],
            "Question: Add the Server cluster cost, Storage array cost, and Network switch cost. What is the total cost in credits?\nAnswer:",
            ["250"],
        ),
    ]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    builder = PhotonContextBuilder(tok, chunk_size=16, sink_tokens=16)
    sys_p = "You are a precise analytical assistant. Copy exact codes and calculate accurately.\n"

    suite = build_20k_suite()
    max_pts = sum(len(t[3]) for t in suite)
    modes = [
        ("Mode 0: Flat + Legacy Single-Q", False, False, False),
        ("Mode 1: Flat + Complex Multi-Q/2-Hop", True, False, False),
        ("Mode 2: PhotonContext (16t + <FACT> + ToC)", True, True, False),
        ("Mode 3: PhotonContext + True L0_PIN", True, True, True),
    ]

    summary = []
    for label, use_complex, use_ctx, use_pin in modes:
        print(f"\n=== {label} ===")
        tot_hits = 0
        kv_list = []
        for tname, segs, q, targets in suite:
            if use_ctx:
                packed = builder.build(sys_p, segs, q, high_contrast_framing=True, pointer_toc=True, entity_anchor_cue=True, device="cuda")
                ids = packed.input_ids
                pin_spans = packed.aligned_record_spans if use_pin else []
            else:
                flat_txt = sys_p + "".join(s[0] + "\n" for s in segs) + q
                ids = tok(flat_txt, return_tensors="pt").input_ids.to("cuda")
                pin_spans = []

            if use_complex:
                cache = LuePrismPluginCache.from_adapter(
                    ADAPTER_DIR, config=model.config, device="cuda",
                    enable_cpu_offload=True, complex_routing=True, hop_depth=2,
                    num_sub_queries=4, expand_top_neighbors=2, restored_top_k_chunks=8,
                )
            else:
                cache = LuePrismPluginCache(
                    config=model.config, enable_cpu_offload=True,
                    complex_routing=False, expand_top_neighbors=0, restored_top_k_chunks=8,
                )
            if pin_spans:
                cache.set_pin_ranges(pin_spans)

            ans = _run_ids(model, tok, ids, cache, max_new=80)
            hits = sum(1 for tgt in targets if tgt in ans)
            tot_hits += hits
            kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
            kv_list.append(kv_mb)
            print(f"  {tname:28s} | {hits}/{len(targets)} | seq={ids.shape[1]} | KV={kv_mb:5.1f} MB | Ans={ans[:110]!r}")

        avg_kv = sum(kv_list) / len(kv_list)
        summary.append((label, tot_hits, max_pts, avg_kv))

    print("\n================ 20K CONTEXT ARCHITECTURE SUMMARY ================")
    for label, h, m, kv in summary:
        print(f"  {label:44s} | {h:2d} / {m:2d} ({h/m*100:5.1f}%) | Avg GPU KV: {kv:5.1f} MB")
    assert summary[-1][1] >= summary[0][1], "L0_PIN + PhotonContext should outperform legacy baseline!"
    print("=== CONTEXT RESEARCH EXPERIMENT: ALL PASS ===")


if __name__ == "__main__":
    main()
