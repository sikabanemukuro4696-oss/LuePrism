r"""Improvement #5: Automated Spam/Tag Data Cleaner + Clean Nanbeige4.3-3B Distillation on `星明かり-4B` (8GB GPU).

Fixes Reviewer #2's #1 critique (noisy curriculum tags `<plan>`, `【主要構成要素 (L4)】`, `@xmath`, web spam):
  1. Filters ALL local teacher/SFT corpora with strict quality & anti-tag/anti-spam rules.
  2. Excludes synthetic `<evidence>`/`<plan>` tag templates from clean chat/code/science training so
     free-form generation stops leaking synthetic tags!
  3. Trains `星明かり-4B` (FP8 Frozen Core + last-6 LoRA + L1 Decoder) with:
       - Clean Answer-Only CE
       - 3072-dim Nanbeige4.3-3B thought-vector alignment (only on clean non-tag examples!)
  4. Saves `sft_clean_v2.safetensors` and runs full before/after quantitative + live generation audit.
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import (
    MODEL_DIR,
    eval_jmmlu_200,
    eval_wikitext2,
    generate_text,
)
from scripts.eval_sft_4b_quick import eval_gsm8k_gold_ce
from scripts.sft_hoshiakari_4b_8gb import CLEAN_CODE_AND_EN_DRILLS, prepare_4b_for_8gb_sft

DATA_DIR = Path(r"data")
TEACHER_PT = DATA_DIR / "nanbeige43_teacher_vectors_v1.pt"
OUT_CLEAN_JSONL = DATA_DIR / "hoshiakari_clean_sft_v2.jsonl"

BAD_PATTERNS = [
    "<evidence>", "<plan>", "<verify>", "<calc>", "<answer>", "<python>",
    "【主要構成要素", "【全体要旨", "@xmath", "偽物", "コピー品", "激安",
    "HOSHI-", "REC-", "TSUKI-", "arXiv:250", "arXiv:260",
]


def is_clean_text(text: str) -> bool:
    if not text or len(text.strip()) < 16:
        return False
    for pat in BAD_PATTERNS:
        if pat in text:
            return False
    # Reject truncated/garbled endings or excessive pipe tables
    if text.count("|") > 18 or "\ufffd" in text:
        return False
    return True


def build_clean_dataset() -> Tuple[List[Dict], Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    clean_items: List[Dict] = []
    vec_map: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    rejected = 0

    # 1. Clean items from Nanbeige4.3-3B teacher bank (WITH 3072-dim thought vectors!)
    if TEACHER_PT.exists():
        bank = torch.load(TEACHER_PT, map_location="cpu", weights_only=False)
        for i, rec in enumerate(bank["records"]):
            pr, resp = rec["prompt"], rec["response"]
            if is_clean_text(pr) and is_clean_text(resp):
                idx = len(clean_items)
                mult = 8 if rec["source"].startswith("nanbeige_gen") else 3
                clean_items.append({"prompt": pr, "response": resp, "source": rec["source"], "mult": mult, "vec_idx": idx})
                vec_map[idx] = (
                    bank["z_prompt_last"][i].float(),
                    bank["z_ans_mean"][i].float(),
                    bank["z_full_last"][i].float(),
                )
            else:
                rejected += 1

    # 2. Clean Python / EN / JP drills
    for pr, resp in CLEAN_CODE_AND_EN_DRILLS:
        if is_clean_text(pr) and is_clean_text(resp):
            clean_items.append({"prompt": pr, "response": resp, "source": "clean_drill", "mult": 6, "vec_idx": -1})

    # Save cleaned corpus for reproducibility
    with OUT_CLEAN_JSONL.open("w", encoding="utf-8") as f:
        for item in clean_items:
            f.write(json.dumps({"prompt": item["prompt"], "response": item["response"], "source": item["source"]}, ensure_ascii=False) + "\n")

    print(f"  [Data Cleaner] Kept {len(clean_items)} clean examples | Rejected {rejected} noisy/tag/spam items -> {OUT_CLEAN_JSONL.name}", flush=True)
    return clean_items, vec_map


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" IMPROVEMENT #5: CLEAN DATA (0% TAG/SPAM) + NANBEIGE VECTOR DISTILL v2")
    print("==========================================================================")

    clean_items, vec_map = build_clean_dataset()
    samples: List[Tuple[List[int], int, int]] = []
    for item in clean_items:
        p_ids = tok.encode(item["prompt"]).ids
        r_ids = tok.encode(item["response"]).ids
        if not p_ids or not r_ids:
            continue
        full = (p_ids + r_ids)[:384]
        ans_start = min(len(p_ids), len(full) - 1)
        if len(full) - ans_start < 4:
            continue
        for _ in range(item["mult"]):
            samples.append((full, ans_start, item["vec_idx"]))

    rng = random.Random(2026)
    rng.shuffle(samples)
    print(f"  Weighted clean training pool: {len(samples)} examples (with 3072-dim teacher vectors on {len(vec_map)} unique items)", flush=True)

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16)
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()
    n_fp8, n_lora = prepare_4b_for_8gb_sft(model, lora_last_k=6, rank=16)
    gc.collect()
    model = model.to(dev)

    proj = nn.Sequential(
        nn.RMSNorm(model.config.d_l1, dtype=torch.bfloat16),
        nn.Linear(model.config.d_l1, 3072, bias=False, dtype=torch.bfloat16),
    ).to(dev)

    trainable_model = [p for p in model.parameters() if p.requires_grad]
    trainable_all = trainable_model + list(proj.parameters())
    opt = torch.optim.AdamW(trainable_all, lr=1.0e-4, weight_decay=0.01, betas=(0.9, 0.95))

    total_steps = 200
    grad_accum = 4
    w_vec = 0.30
    model.train()
    proj.train()
    torch.cuda.reset_peak_memory_stats(dev)
    t_tr0 = time.perf_counter()
    idx = 0

    for step in range(1, total_steps + 1):
        lr_mult = (step / 15.0) if step <= 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 15) / max(1, total_steps - 15))))
        for pg in opt.param_groups:
            pg["lr"] = 1.0e-4 * lr_mult

        opt.zero_grad(set_to_none=True)
        ce_acc, vec_acc, vec_cnt = 0.0, 0.0, 0

        for _ in range(grad_accum):
            ids, ans_start, v_idx = samples[idx % len(samples)]
            idx += 1
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]
                logits = model.lm_head(h[:, ans_start:, :]).float()
                loss_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, ans_start:].reshape(-1))
                loss = loss_ce
                if v_idx >= 0 and v_idx in vec_map:
                    zp_t, za_t, zf_t = [t.to(dev) for t in vec_map[v_idx]]
                    p_idx = max(0, ans_start - 1)
                    sp = F.normalize(proj(h[0, p_idx]).float(), dim=-1)
                    sa = F.normalize(proj(h[0, ans_start:].mean(dim=0)).float(), dim=-1)
                    sf = F.normalize(proj(h[0, -1]).float(), dim=-1)
                    loss_vec = ((1.0 - (sp * zp_t).sum()) + (1.0 - (sa * za_t).sum()) + (1.0 - (sf * zf_t).sum())) / 3.0
                    loss = loss + w_vec * loss_vec
                    vec_acc += float(loss_vec.item())
                    vec_cnt += 1
                (loss / float(grad_accum)).backward()
            ce_acc += float(loss_ce.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
        opt.step()

        if step in (1, 50, 100, 150, total_steps):
            peak = torch.cuda.max_memory_allocated(dev) / 1024**3
            v_str = f"{vec_acc/max(1,vec_cnt):.4f}" if vec_cnt > 0 else "N/A"
            print(f"  Step {step:3d}/{total_steps} | Clean Ans-CE={ce_acc:.4f} | VecCos={v_str} | PeakVRAM={peak:.2f} GB | {time.perf_counter()-t_tr0:.1f}s", flush=True)

    adapter_state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.named_parameters() if v.requires_grad}
    out_adapter = MODEL_DIR / "sft_clean_v2.safetensors"
    safetensors_save_file(adapter_state, str(out_adapter))
    print(f"\nSaved Clean Distilled Adapter ({len(adapter_state)} tensors, {out_adapter.stat().st_size/1024**2:.1f} MB) -> {out_adapter}", flush=True)

    del proj, opt
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()

    wt2 = eval_wikitext2(model, tok, dev)
    jmmlu = eval_jmmlu_200(model, tok, dev)
    gsm_ce = eval_gsm8k_gold_ce(model, tok, dev)

    print("\n==========================================================================")
    print(" CLEAN SFT + NANBEIGE DISTILL v2 RESULTS (D=3, 8GB RTX 5060 Ti)")
    print("==========================================================================")
    print(f"  WikiText-2 Test : Base(D=3) 4.5967 (PPL 99.15) -> Clean-v2 CE {wt2['ce']} (PPL {wt2['ppl']})")
    print(f"  JMMLU-200 (JP)  : Base 29.0% (58/200)          -> Clean-v2 {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']})")
    print(f"  GSM8K-30 GoldCE : Base 3.8654                  -> Clean-v2 {gsm_ce}")

    print("\n--- [LIVE GENERATION AFTER CLEAN DATA DISTILLATION v2 (NO TAGS/SPAM)] ---")
    for tag, pr in [
        ("JP-Sci", "### 指示:\n人工知能と量子力学の関係について、初心者にもわかりやすく3文で簡潔に解説してください。\n\n### 回答:\n"),
        ("Code-Py", "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
        ("EN-Sci", "### Instruction:\nExplain in three clear sentences how hierarchical fractal memory achieves O(T) linear complexity for 1-million-token context windows.\n\n### Response:\n"),
    ]:
        txt, tps, _ = generate_text(model, tok, pr, dev, max_new_tokens=80, temperature=0.0, repetition_penalty=1.12, stop_strings=["### 指示:", "### Instruction:"])
        has_bad = any(p in txt for p in BAD_PATTERNS)
        print(f"  [{tag}] ({tps:.1f} tok/s | bad_tag={has_bad})\n    {txt.strip()[:260]}\n", flush=True)


if __name__ == "__main__":
    main()
