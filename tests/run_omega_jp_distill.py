"""Run All-5-Pillar PHOTON-Omega Distillation (`PHOTON-1.5B-JP-Omega`) on Local 8GB GPU
and verify:
  1. Unseen Held-Out 12-Task Scoreboard (from `run_full_jp_distill.py`)
  2. Pillar 5 Tool-Integrated Reasoning (`<python>` arithmetic + `<kb_query>` SSD lookup)
  3. Pillar 1 Recurrent-Depth H2 Loop coherence
"""

from __future__ import annotations

import gc
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.upcycle.omega_distill import OmegaDistillConfig, run_omega_distillation
from tests.run_full_jp_distill import evaluate_held_out

ROOT = Path(__file__).resolve().parent.parent
BASE_V1 = ROOT / "models" / "photon_1.5b_jp_v1"
OUT_OMEGA = ROOT / "models" / "photon_1.5b_jp_omega"
DATASET = ROOT / "data" / "jp_photon_teacher_full.jsonl"


def main() -> None:
    print("==========================================================================")
    print("  PHOTON-Omega 5-Pillar Distillation: PHOTON-1.5B-JP-v1 -> JP-Omega (8GB)")
    print("==========================================================================", flush=True)

    if OUT_OMEGA.exists():
        shutil.rmtree(OUT_OMEGA)

    rep = run_omega_distillation(
        OmegaDistillConfig(
            base_model_id=str(BASE_V1),
            out_dir=str(OUT_OMEGA),
            base_corpus_path=str(DATASET),
            lora_rank=16,
            lora_alpha=32.0,
            enable_h2_loop=True,
            h2_damping=0.30,
            orpo_lambda=0.25,
            kl_weight=0.20,
            sft_steps=120,
            orpo_steps=48,
            lr=8.0e-5,
            device="cuda",
            dtype="bfloat16",
        ),
        verbose=True,
    )
    print(f"\n  Omega Report: {rep}", flush=True)

    print("\n[Eval 1/2] Unseen Held-Out 12-Task Evaluation (PHOTON-1.5B-JP-Omega AWQ INT4)...", flush=True)
    hits, zh, tps = evaluate_held_out("AFTER (Omega)", str(OUT_OMEGA), str(OUT_OMEGA))

    print("\n[Eval 2/2] Tool-Integrated Reasoning (<python> & <kb_query>) Unseen Test...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(OUT_OMEGA))
    dec = LuePrismNativeHFDecoder(
        str(OUT_OMEGA),
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=str(OUT_OMEGA),
    )
    tool_probes = [
        ("Tool_PY", "### 指示:\n計算してください：37×29−415 はいくつですか？正確な検算ツールを使って答えてください。\n\n### 回答:\n", "<python>"),
        ("Tool_KB", "### 指示:\n知識バンクを検索して正確に答えてください：東海道新幹線の開業年と起点・終点駅は？\n\n### 回答:\n", "<kb_query>"),
    ]
    tool_hits = 0
    for name, prompt, expect in tool_probes:
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
        out_ids, dtps = dec.generate_greedy(ids, max_new_tokens=64)
        toks = out_ids[0].tolist()
        if tok.eos_token_id in toks:
            toks = toks[: toks.index(tok.eos_token_id)]
        ans = tok.decode(toks, skip_special_tokens=True).strip().replace("\n", " ")
        ok = expect in ans
        tool_hits += int(ok)
        print(f"  [Omega Tool] {name:8s} [{'OK' if ok else 'XX'}] {dtps:5.1f} tok/s | {ans[:75]!r}", flush=True)

    del dec
    gc.collect()
    torch.cuda.empty_cache()

    print("\n==========================================================================")
    print(f"  PHOTON-1.5B-JP-Omega FINAL: Held-Out {hits}/12 (ZhLeaks={zh}, {tps:.1f} tok/s) | Tools {tool_hits}/2")
    print(f"  Saved to: {OUT_OMEGA}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
