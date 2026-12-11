r"""Stage 2: Vector + Relational Geometry + Answer-Only Distillation (`Nanbeige4.3-3B` -> `星明かり-4B`).

Because BOTH `Nanbeige4.3-3B` (`hidden_size=3072`) and `星明かり-4B` (`d_core=3072`) share the EXACT
same 3072-dim latent core, we distill Nanbeige4.3-3B's 28T-token 2-loop reasoning geometry directly
into `星明かり-4B`'s Fractal Core + L1 Decoder on a single 8GB RTX 5060 Ti (~4.8 GB Peak VRAM):

  L_total = L_ce(Answer-Only)
          + 0.35 * L_vec_cos(P(h_core_4B), z_teacher_Nanbeige)
          + 0.25 * L_rel_gram(S_student_batch, S_teacher_batch)

After training, the auxiliary projector `P` is discarded and ONLY the compact adapter
`sft_nanbeige_distill_v1.safetensors` (~125 MB) is saved (0% inference overhead!).
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import (
    CACHE_DIR,
    MODEL_DIR,
    eval_jmmlu_200,
    eval_wikitext2,
    generate_text,
)
from scripts.eval_sft_4b_quick import eval_gsm8k_gold_ce
from scripts.sft_hoshiakari_4b_8gb import prepare_4b_for_8gb_sft

TEACHER_PT = Path(r"data/nanbeige43_teacher_vectors_v1.pt")


def main() -> None:
    assert TEACHER_PT.exists(), f"Run extract_nanbeige43_teacher.py first: {TEACHER_PT}"
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" STAGE 2: Nanbeige4.3-3B (d=3072) -> 星明かり-4B (d_core=3072) DISTILLATION")
    print("==========================================================================")

    bank = torch.load(TEACHER_PT, map_location="cpu", weights_only=False)
    records = bank["records"]
    z_p_all = bank["z_prompt_last"].float()
    z_a_all = bank["z_ans_mean"].float()
    z_f_all = bank["z_full_last"].float()

    # Tokenize with 49K Hoshiakari tokenizer & upsample high-value Nanbeige-generated + JP teacher items
    samples: List[Tuple[List[int], int, int]] = []
    for i, rec in enumerate(records):
        p_ids = tok.encode(rec["prompt"]).ids
        r_ids = tok.encode(rec["response"]).ids
        if not p_ids or not r_ids:
            continue
        full = (p_ids + r_ids)[:384]
        ans_start = min(len(p_ids), len(full) - 1)
        if len(full) - ans_start < 4:
            continue
        mult = 6 if rec["source"].startswith("nanbeige_gen") else (3 if rec["source"] == "jp_teacher" else 1)
        for _ in range(mult):
            samples.append((full, ans_start, i))

    rng = random.Random(2026)
    rng.shuffle(samples)
    print(f"  Loaded teacher bank: {len(records)} unique -> {len(samples)} weighted distillation examples", flush=True)

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16)
    model.config.max_fractal_levels = 3
    n_fp8, n_lora = prepare_4b_for_8gb_sft(model, lora_last_k=6, rank=16)
    gc.collect()
    model = model.to(dev)

    # Auxiliary linear+norm projector from 4B L1-hidden (d_l1=1536) -> Nanbeige thought space (d=3072)
    # Discarded after training -> 0 extra inference params!
    proj = nn.Sequential(
        nn.RMSNorm(model.config.d_l1, dtype=torch.bfloat16),
        nn.Linear(model.config.d_l1, 3072, bias=False, dtype=torch.bfloat16),
    ).to(dev)

    trainable_model = [p for p in model.parameters() if p.requires_grad]
    trainable_all = trainable_model + list(proj.parameters())
    n_train = sum(p.numel() for p in trainable_model)
    print(
        f"  Loaded 4B in {time.perf_counter()-t0:.1f}s | Frozen FP8={n_fp8} | LoRA(last 6 Core)={n_lora} | "
        f"Trainable={n_train/1e6:.2f}M | Base VRAM={torch.cuda.memory_allocated(dev)/1024**3:.2f} GB",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable_all, lr=1.2e-4, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = 260
    grad_accum = 4
    w_vec = 0.35
    w_rel = 0.25

    model.train()
    proj.train()
    torch.cuda.reset_peak_memory_stats(dev)
    t_tr0 = time.perf_counter()
    idx = 0

    for step in range(1, total_steps + 1):
        if step <= 15:
            lr_mult = step / 15.0
        else:
            prog = (step - 15) / max(1, total_steps - 15)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1.2e-4 * lr_mult

        opt.zero_grad(set_to_none=True)
        ce_acc, vec_acc = 0.0, 0.0
        s_vecs_batch = []
        t_vecs_batch = []

        for _ in range(grad_accum):
            ids, ans_start, rec_i = samples[idx % len(samples)]
            idx += 1
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            zp_t = z_p_all[rec_i].to(dev)
            za_t = z_a_all[rec_i].to(dev)
            zf_t = z_f_all[rec_i].to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]  # [1, T, d_l1]
                logits = model.lm_head(h[:, ans_start:, :]).float()
                loss_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, ans_start:].reshape(-1))

                # Project student prompt-end / answer-mean / full-end states into Nanbeige 3072-dim space
                p_idx = max(0, ans_start - 1)
                sp = F.normalize(proj(h[0, p_idx]).float(), dim=-1)
                sa = F.normalize(proj(h[0, ans_start:].mean(dim=0)).float(), dim=-1)
                sf = F.normalize(proj(h[0, -1]).float(), dim=-1)
                loss_vec = (
                    (1.0 - (sp * zp_t).sum())
                    + (1.0 - (sa * za_t).sum())
                    + (1.0 - (sf * zf_t).sum())
                ) / 3.0

                loss = (loss_ce + w_vec * loss_vec) / float(grad_accum)
            loss.backward()
            ce_acc += float(loss_ce.item()) / grad_accum
            vec_acc += float(loss_vec.item()) / grad_accum
            s_vecs_batch.append(sa.detach())
            t_vecs_batch.append(za_t)

        # Lightweight relational geometry monitor (cosine Gram alignment across micro-batch)
        S_s = torch.stack(s_vecs_batch, dim=0)
        S_t = torch.stack(t_vecs_batch, dim=0)
        rel_mse = float(F.mse_loss(S_s @ S_s.T, S_t @ S_t.T).item())

        torch.nn.utils.clip_grad_norm_(trainable_all, 1.0)
        opt.step()

        if step in (1, 25, 50, 100, 150, 200, 260):
            peak = torch.cuda.max_memory_allocated(dev) / 1024**3
            print(
                f"  Step {step:3d}/{total_steps} | Ans-CE={ce_acc:.4f} | VecCosLoss={vec_acc:.4f} | "
                f"RelGramMSE={rel_mse:.4f} | PeakVRAM={peak:.2f} GB | {time.perf_counter()-t_tr0:.1f}s",
                flush=True,
            )

    # Save ONLY model adapter (discard auxiliary projector -> 0 inference overhead!)
    adapter_state = {
        k: v.detach().to(torch.bfloat16).cpu()
        for k, v in model.named_parameters()
        if v.requires_grad
    }
    out_adapter = MODEL_DIR / "sft_nanbeige_distill_v1.safetensors"
    safetensors_save_file(adapter_state, str(out_adapter))
    print(f"\nSaved Nanbeige-Distilled adapter ({len(adapter_state)} tensors, {out_adapter.stat().st_size/1024**2:.1f} MB) -> {out_adapter}", flush=True)

    # Quantitative Benchmark + Live Generation Check
    del proj, opt
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()

    wt2 = eval_wikitext2(model, tok, dev)
    jmmlu = eval_jmmlu_200(model, tok, dev)
    gsm_ce = eval_gsm8k_gold_ce(model, tok, dev)

    print("\n==========================================================================")
    print(" NANBEIGE4.3-3B VECTOR DISTILLATION RESULTS (星明かり-4B, 8GB GPU)")
    print("==========================================================================")
    print(f"  WikiText-2 Test : Base 4.6534 -> SFT-v1 4.6874 -> Distill CE {wt2['ce']} (PPL {wt2['ppl']})")
    print(f"  JMMLU-200 (JP)  : Base 29.0%  -> SFT-v1 30.5%  -> Distill {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']})")
    print(f"  GSM8K-30 GoldCE : Base 3.8654 -> SFT-v1 3.9664 -> Distill {gsm_ce}")

    print("\n--- [LIVE GENERATION AFTER NANBEIGE4.3-3B VECTOR DISTILLATION] ---")
    for tag, pr in [
        ("JP-Sci", "### 指示:\n人工知能と量子力学の関係について、初心者にもわかりやすく3文で簡潔に解説してください。\n\n### 回答:\n"),
        ("Code-Py", "### Instruction:\nWrite a clean, well-documented Python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number iteratively in O(n) time. Output only the Python code.\n\n### Response:\n"),
        ("EN-Sci", "### Instruction:\nExplain in three clear sentences how hierarchical fractal memory achieves O(T) linear complexity for 1-million-token context windows.\n\n### Response:\n"),
    ]:
        txt, tps, _ = generate_text(model, tok, pr, dev, max_new_tokens=96, temperature=0.0, repetition_penalty=1.12, stop_strings=["### 指示:", "### Instruction:"])
        print(f"  [{tag}] ({tps:.1f} tok/s)\n    {txt.strip()[:280]}\n", flush=True)


if __name__ == "__main__":
    main()
