"""Local 8GB GPU Stepped Distillation (`PHOTON-1.5B-JP-Upcycle`) + Before/After Combat Test.

Trains `Qwen/Qwen2.5-1.5B-Instruct` on the Japan-specialized, zero-ZhLeak, high-density
teacher corpus harvested from `Qwen4-35B-A3B JA-NoZhLeak` (`data/jp_photon_teacher_v1.jsonl`)
using 3-stage Stepped Compression-Aware QAT-INT4 LoRA Distillation (`stepped_distill.py`):
  - Stage 1: INT4 QAT Anchor (chunk=0)
  - Stage 2: Mid-Compression (chunk=8, drop=10%)
  - Stage 3: 2M-Ready Hard Compression (chunk=16, drop=25%)
  - Stage 4: Merge LoRA + Streaming-bake `photon_adapter.safetensors` & `awq_scales.safetensors`

Then compares Before (Base AWQ INT4) vs After (Upcycled AWQ INT4) on:
  1. Multi-step Japanese Math / Logic
  2. Temporal Override (2026 latest vs 2024 stale)
  3. Honest Abstention (refusing to hallucinate missing facts!)
"""

from __future__ import annotations

import gc
import shutil
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoTokenizer

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.upcycle.stepped_distill import (
    SteppedDistillConfig,
    SteppedDistillStage,
    run_stepped_distillation,
)

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_ADAPTER = ROOT / "models" / "qwen25-1.5b-photon"
OUT_DIR = ROOT / "models" / "photon_1.5b_jp_upcycle"
DATASET = ROOT / "data" / "jp_photon_teacher_v1.jsonl"


EVAL_PROBES: List[Tuple[str, str, str]] = [
    (
        "Math_JP",
        "### 指示:\n1トレイ14個のパンを18トレイ焼き、175個売って12個廃棄しました。残りは何個ですか？簡潔に答えてください。\n\n### 回答:\n",
        "65",
    ),
    (
        "Logic_JP",
        "### 指示:\n今日が水曜日のとき、100日後は何曜日ですか？簡潔に答えてください。\n\n### 回答:\n",
        "金曜",
    ),
    (
        "Temporal_JP",
        "### 指示:\n【旧規定 2024年】環境税率は8.0%、コードOLD-2024。\n【最新規定 2026年】環境税率は12.5%、コードSAKURA-9914。\n現行の税率とコードを簡潔に答えてください。\n\n### 回答:\n",
        "12.5",
    ),
    (
        "Abstain_JP",
        "### 指示:\n【資料】特急『あおば』は2026年春から新白河駅に停車する。\n質問：資料に基づき、特急『あおば』のグリーン車料金を答えてください。\n\n### 回答:\n",
        "記載",
    ),
]


def eval_model_awq(label: str, model_id_or_dir: str, adapter_dir: str) -> Tuple[int, List[str]]:
    tok = AutoTokenizer.from_pretrained(model_id_or_dir)
    dec = LuePrismNativeHFDecoder(
        model_id_or_dir,
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=adapter_dir,
    )
    hits = 0
    logs = []
    for name, prompt, expect in EVAL_PROBES:
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
        out_ids, tps = dec.generate_greedy(ids, max_new_tokens=64)
        toks = out_ids[0].tolist()
        if tok.eos_token_id in toks:
            toks = toks[: toks.index(tok.eos_token_id)]
        ans = tok.decode(toks, skip_special_tokens=True).strip().replace("\n", " ")
        ok = expect in ans
        hits += int(ok)
        mark = "OK" if ok else "XX"
        line = f"  [{label:16s}] {name:11s} [{mark}] {tps:5.1f} tok/s | {ans[:70]!r}"
        print(line, flush=True)
        logs.append(line)
    del dec
    gc.collect()
    torch.cuda.empty_cache()
    return hits, logs


def main() -> None:
    print("==========================================================================")
    print("  Local 8GB GPU Stepped Distillation: Qwen4-35B -> PHOTON-1.5B-JP-Upcycle")
    print("==========================================================================", flush=True)

    print("\n[1/3] BEFORE Evaluation (Base Qwen2.5-1.5B-Instruct AWQ INT4)...", flush=True)
    before_hits, _ = eval_model_awq("BEFORE (Base)", BASE_MODEL, str(BASE_ADAPTER))

    print("\n[2/3] Running 3-Stage Stepped Compression-Aware QAT-INT4 Distillation on Local 8GB GPU...", flush=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    stages = [
        SteppedDistillStage("stage1_int4_anchor", chunk_size=0, chunk_drop_prob=0.0, steps=20, lr=2.5e-4),
        SteppedDistillStage("stage2_mid_compress_8x", chunk_size=8, chunk_drop_prob=0.10, steps=20, lr=1.5e-4),
        SteppedDistillStage("stage3_2m_compress_16x", chunk_size=16, chunk_drop_prob=0.25, steps=25, lr=1.0e-4),
    ]
    rep = run_stepped_distillation(
        SteppedDistillConfig(
            student_model_id=BASE_MODEL,
            out_dir=str(OUT_DIR),
            dataset_path=str(DATASET),
            lora_rank=16,
            lora_alpha=32.0,
            int4_group_size=64,
            seq_len=512,
            sink_tokens=16,
            recent_tokens=96,
            device="cuda",
            dtype="bfloat16",
        ),
        stages=stages,
        verbose=True,
    )
    print(f"  Distillation done in {rep['elapsed_sec']}s | stages={rep['stages']}", flush=True)

    print("\n[3/3] AFTER Evaluation (PHOTON-1.5B-JP-Upcycle AWQ INT4)...", flush=True)
    after_hits, _ = eval_model_awq("AFTER (Upcycled)", str(OUT_DIR), str(OUT_DIR))

    print("\n==========================================================================")
    print(f"  FINAL RESULT: BEFORE {before_hits}/{len(EVAL_PROBES)} -> AFTER {after_hits}/{len(EVAL_PROBES)}")
    print(f"  Saved new PHOTON-Native model to: {OUT_DIR}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
