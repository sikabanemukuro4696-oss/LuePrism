"""Official Public Benchmark Harness for `SeiritsuFractalLM` (Mini-Hoshiakari / 1B / 4B).

Evaluates strictly zero-shot on locally cached public benchmarks:
  1. **WikiText-2 Test PPL** (`data/public_benchmarks_cache/wikitext2_test.txt`)
  2. **JMMLU-200** (`data/public_benchmarks_cache/jmmlu_200.json`, length-normalized 4-choice log-likelihood)
  3. **GSM8K-30** (`data/public_benchmarks_cache/gsm8k_30.json`, greedy generation exact-match + gold answer CE)

Usage:
  python scripts/eval_hoshiakari_public_benchmarks.py --model-dir models/Mini-Hoshiakari-Local
  python scripts/eval_hoshiakari_public_benchmarks.py --model-dir models/Hoshiakari-1B-FractalSeiritsu
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM

CACHE_DIR = Path(r"data/public_benchmarks_cache")
DEFAULT_TOK = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


@torch.no_grad()
def eval_wikitext2(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device, dtype: torch.dtype, seq_len: int = 512) -> Dict[str, float]:
    txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    ids = tok.encode(txt).ids
    n_chunks = len(ids) // seq_len
    tot_loss, tot_tok = 0.0, 0
    model.eval()
    for i in range(0, n_chunks, 4):
        batch_ids = [ids[(i + b) * seq_len : (i + b + 1) * seq_len] for b in range(min(4, n_chunks - i))]
        x = torch.tensor(batch_ids, dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"]
            logits = model.lm_head(h).float()
        # Native SeiritsuFractalLM causal shift: logits[:, t] predicts x[:, t]
        tot_loss += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1), reduction="sum").item())
        tot_tok += x.numel()
    ce = tot_loss / max(1, tot_tok)
    return {"ce": ce, "ppl": math.exp(min(20.0, ce)), "tokens": tot_tok}


@torch.no_grad()
def eval_jmmlu_200(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device, dtype: torch.dtype) -> Dict[str, float]:
    items = json.loads((CACHE_DIR / "jmmlu_200.json").read_text(encoding="utf-8"))
    correct = 0
    by_subj: Dict[str, List[int]] = {}
    model.eval()

    for item in items:
        q = item["question"]
        choices = item["choices"]
        gold = item["answer"]
        subj = item.get("subject", "unknown")
        prefix = f"質問: {q}\n答え: "
        p_ids = tok.encode(prefix).ids

        best_key = None
        best_score = -1e18
        for k in ["A", "B", "C", "D"]:
            c_txt = choices[k]
            full_ids = tok.encode(prefix + c_txt).ids[:256]
            start = min(len(p_ids), len(full_ids) - 1)
            x = torch.tensor([full_ids], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]
                logits = model.lm_head(h).float()
            logp = F.log_softmax(logits[0, start:, :], dim=-1)
            tgt = x[0, start:]
            # Length-normalized mean log-likelihood over the answer choice tokens
            score = float(logp.gather(1, tgt.unsqueeze(1)).mean().item())
            if score > best_score:
                best_score = score
                best_key = k

        hit = 1 if best_key == gold else 0
        correct += hit
        by_subj.setdefault(subj, []).append(hit)

    acc = correct / max(1, len(items))
    return {"acc": acc, "correct": correct, "total": len(items), "n_subjects": len(by_subj)}


@torch.no_grad()
def eval_gsm8k_30(eng: SeiritsuVectorEngine) -> Dict[str, float]:
    items = json.loads((CACHE_DIR / "gsm8k_30.json").read_text(encoding="utf-8"))
    exact_hits = 0
    gold_ce_sum, gold_tok_sum = 0.0, 0

    for item in items:
        q = item["question"]
        gold = str(item["gold"]).replace(",", "").strip()
        prompt = f"Question: {q}\nAnswer: "

        # 1. Greedy generation exact-match check
        gen, _ = eng.generate(prompt, max_new_tokens=48, temperature=0.0, stop_strings=["\nQuestion:"])
        nums = re.findall(r"-?\d+(?:\.\d+)?", gen.replace(",", ""))
        pred = nums[-1] if nums else ""
        if pred == gold:
            exact_hits += 1

        # 2. Gold answer token CE (tracks continuous progress even at 52M scale!)
        full_ids = eng.tokenizer.encode(prompt + item["full_answer"]).ids[:256]
        p_len = min(len(eng.tokenizer.encode(prompt).ids), len(full_ids) - 1)
        x = torch.tensor([full_ids], dtype=torch.long, device=eng.device)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h = eng.model.forward_fractal(x, return_aux=False)["hidden_states"]
            logits = eng.model.lm_head(h).float()
        gold_ce_sum += float(F.cross_entropy(logits[0, p_len:, :], x[0, p_len:], reduction="sum").item())
        gold_tok_sum += x[0, p_len:].numel()

    return {
        "exact_match": exact_hits / max(1, len(items)),
        "hits": exact_hits,
        "total": len(items),
        "gold_ce": gold_ce_sum / max(1, gold_tok_sum),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=r"models/Mini-Hoshiakari-Local")
    ap.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOK))
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" PUBLIC BENCHMARK EVALUATION: {Path(args.model_dir).name} on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    t0 = time.perf_counter()
    eng = SeiritsuVectorEngine(args.model_dir, tokenizer_path=args.tokenizer, device=dev, dtype=dtype)
    ps = eng.model.parameter_summary()
    print(f"Loaded {ps['total_params']/1e6:.2f}M total ({ps['effective_active_per_tok']/1e6:.2f}M active/tok)")

    wt2 = eval_wikitext2(eng.model, eng.tokenizer, dev, dtype, seq_len=512)
    print(f"[1. WikiText-2 Test] CE = {wt2['ce']:.4f} | PPL = {wt2['ppl']:.2f} ({wt2['tokens']:,d} tok)")

    jmmlu = eval_jmmlu_200(eng.model, eng.tokenizer, dev, dtype)
    print(f"[2. JMMLU-200 (JP) ] Acc = {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']}, random=25.0%)")

    gsm = eval_gsm8k_30(eng)
    print(f"[3. GSM8K-30 (Math)] EM = {gsm['exact_match']*100:.1f}% ({gsm['hits']}/{gsm['total']}) | Gold Solution CE = {gsm['gold_ce']:.4f}")

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted all 3 public benchmarks in {elapsed:.1f}s")
    print("==========================================================================")

    if args.out_json:
        report = {
            "model_dir": args.model_dir,
            "total_params": ps["total_params"],
            "wikitext2": wt2,
            "jmmlu_200": jmmlu,
            "gsm8k_30": gsm,
            "elapsed_sec": elapsed,
        }
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
