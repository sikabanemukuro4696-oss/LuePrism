r"""Evaluate H100-Distilled `Hoshiakari-4B-Distill-v1` (60K Nanbeige4.3-3B Vector Distill) on 8GB RTX 5060 Ti.

Compares Base 4B (D=3) vs Distilled 4B (D=3) on:
  1. WikiText-2 Test (CE / PPL)
  2. JMMLU-200 (Japanese 4-choice Acc)
  3. GSM8K-30 (Gold CE)
  4. Live Generation (JP Science / Python Code / EN Science / Math)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import (
    eval_jmmlu_200,
    eval_wikitext2,
    generate_text,
    quantize_core_to_fp8,
)
from scripts.eval_sft_4b_quick import eval_gsm8k_gold_ce

DISTILL_DIR = Path(r"models/Hoshiakari-4B-Distill-v1")


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(DISTILL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" 8GB RTX 5060 Ti BENCHMARK: 星明かり-4B-Distill-v1 (H100 60K Nanbeige)")
    print("==========================================================================")

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(DISTILL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()
    n_fp8 = quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(f"  Loaded in {time.perf_counter()-t0:.1f}s ({n_fp8} FP8 Core Linears) | VRAM = {vram_gb:.2f} GB / 8.00 GB", flush=True)

    wt2 = eval_wikitext2(model, tok, dev)
    print(f"  WikiText-2 Test : Base(D=3) 4.5967 (PPL 99.15) -> Distill-v1 CE {wt2['ce']} (PPL {wt2['ppl']})", flush=True)
    jmmlu = eval_jmmlu_200(model, tok, dev)
    print(f"  JMMLU-200 (JP)  : Base 29.0% (58/200)          -> Distill-v1 {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']})", flush=True)
    gsm_ce = eval_gsm8k_gold_ce(model, tok, dev)
    print(f"  GSM8K-30 GoldCE : Base 3.8654                  -> Distill-v1 {gsm_ce}", flush=True)

    print("\n--- [LIVE GENERATION: H100 60K NANBEIGE-DISTILLED 4B] ---", flush=True)
    prompts = [
        ("JP-Sci", "### 指示:\n人工知能と量子力学の関係について、初心者にもわかりやすく簡潔に説明してください。\n\n### 回答:\n"),
        ("Code-Py", "### Instruction:\nWrite a Python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number.\n\n### Response:\n"),
        ("Math", "Question: A bakery bakes 18 trays of 14 croissants each. They sell 175 in the morning. How many remain?\nAnswer: "),
        ("EN-Sci", "### Instruction:\nExplain concisely how linear-time memory compression helps long-context language models.\n\n### Response:\n"),
    ]
    samples = []
    for tag, pr in prompts:
        txt, tps, _ = generate_text(model, tok, pr, dev, max_new_tokens=96, temperature=0.0, repetition_penalty=1.12, stop_strings=["### 指示:", "### Instruction:"])
        samples.append({"tag": tag, "output": txt, "tps": round(tps, 1)})
        print(f"  [{tag}] ({tps:.1f} tok/s)\n    {txt.strip()[:280]}\n", flush=True)

    rep = {
        "model": "Hoshiakari-4B-Distill-v1",
        "vram_gb": round(vram_gb, 2),
        "wikitext2": wt2,
        "jmmlu_200": jmmlu,
        "gsm8k_30_gold_ce": gsm_ce,
        "samples": samples,
    }
    (DISTILL_DIR / "eval_distill_v1_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {DISTILL_DIR / 'eval_distill_v1_report.json'}")


if __name__ == "__main__":
    main()
