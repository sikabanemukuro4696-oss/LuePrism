r"""Local 8GB RTX 5060 Ti Readout Alignment SFT on top of H100-Distilled `Hoshiakari-4B-Distill-v1`.

Goal:
  After H100 60K Nanbeige4.3-3B Vector Distillation aligned the internal latent space
  (CKA 0.2071 -> 0.0065, WikiText-2 PPL 99.15 -> 92.45, GSM8K GoldCE 3.8654 -> 3.5696),
  perform a fast (~3 min), 100% leak-free Readout Alignment SFT on local 8GB VRAM:
    - Core blocks 0..23: frozen 1-byte Blackwell FP8 (zero grad)
    - Core blocks 24..27: frozen FP8 base + trainable Rank-16 BF16 LoRA
    - Trainable BF16 readout: `l1_decoder` + `core_to_l1_converter` + `l1_final_norm` + `down_gate`
    - Strict leak filter: excludes any example overlapping the 4 live eval prompts
    - Saves adapter to `readout_sft_adapter_v1.safetensors` (never overwrites `model.safetensors`)
    - Immediately runs the exact same 8GB benchmark (WikiText-2, JMMLU-200, GSM8K-30 GoldCE, Live Gen)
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
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import (
    eval_jmmlu_200,
    eval_wikitext2,
    generate_text,
)
from scripts.eval_sft_4b_quick import eval_gsm8k_gold_ce
from scripts.sft_hoshiakari_4b_8gb import prepare_4b_for_8gb_sft

DISTILL_DIR = Path(r"models/Hoshiakari-4B-Distill-v1")
DATA_DIR = Path(r"data")

LEAK_FORBIDDEN_SUBSTRINGS = (
    "量子力学の関係",
    "fibonacci",
    "croissants",
    "linear-time memory compression",
)


def _is_clean_and_leak_free(pr: str, resp: str) -> bool:
    txt = pr + resp
    if "\ufffd" in txt:
        return False
    low = txt.lower()
    for bad in LEAK_FORBIDDEN_SUBSTRINGS:
        if bad.lower() in low:
            return False
    return True


def load_clean_readout_dataset(tok: Tokenizer, max_len: int = 384) -> List[Tuple[List[int], int]]:
    pairs: List[Tuple[str, str]] = []

    def _add_jsonl(path: Path, repeat: int = 1, max_items: int | None = None, wrap_jp_inst: bool = False) -> int:
        if not path.exists():
            return 0
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if max_items is not None and len(rows) > max_items:
            rng = random.Random(42)
            rng.shuffle(rows)
            rows = rows[:max_items]
        added = 0
        for obj in rows:
            pr = str(obj.get("prompt", "")).strip()
            resp = str(obj.get("response", "")).strip()
            if not pr or not resp:
                continue
            if wrap_jp_inst and not pr.startswith("### "):
                pr = f"### 指示:\n{pr}\n\n### 回答:\n"
            else:
                pr = pr + ("\n" if not pr.endswith("\n") else "")
            resp = resp + "\n"
            if not _is_clean_and_leak_free(pr, resp):
                continue
            for _ in range(repeat):
                pairs.append((pr, resp))
            added += 1
        return added

    n_clean = _add_jsonl(DATA_DIR / "hoshiakari_clean_sft_v2.jsonl", repeat=3)
    n_jp = _add_jsonl(DATA_DIR / "jp_photon_teacher_full.jsonl", repeat=2, wrap_jp_inst=True)
    n_pub = _add_jsonl(DATA_DIR / "public_knowledge_pack_v1.jsonl", repeat=2)
    n_rlvr = _add_jsonl(DATA_DIR / "tsukiakari_rlvr_verifiable_v1.jsonl", repeat=1, max_items=250)
    n_cot = _add_jsonl(DATA_DIR / "tsukiakari_photon_cot_sft_v1.jsonl", repeat=1, max_items=350)
    print(
        f"  Sources (leak-free): clean_sft_v2={n_clean}(x3), jp_teacher={n_jp}(x2), "
        f"pub_pack={n_pub}(x2), rlvr={n_rlvr}, cot={n_cot}",
        flush=True,
    )

    encoded: List[Tuple[List[int], int]] = []
    for pr, resp in pairs:
        p_ids = tok.encode(pr).ids
        r_ids = tok.encode(resp).ids
        if not p_ids or not r_ids:
            continue
        full = (p_ids + r_ids)[:max_len]
        ans_start = min(len(p_ids), len(full) - 1)
        if len(full) - ans_start < 4:
            continue
        encoded.append((full, ans_start))
    return encoded


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(DISTILL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" 8GB RTX 5060 Ti READOUT SFT: Hoshiakari-4B-Distill-v1 (Leak-Free Polish)")
    print("==========================================================================")

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(DISTILL_DIR), device="cpu", dtype=torch.bfloat16)
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()
    n_fp8, n_lora = prepare_4b_for_8gb_sft(model, lora_last_k=4, rank=16)
    gc.collect()
    model = model.to(dev)
    torch.cuda.synchronize()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    base_vram = torch.cuda.memory_allocated(dev) / 1024**3
    print(
        f"  Loaded Distill-v1 in {time.perf_counter()-t0:.1f}s | Frozen FP8={n_fp8} | LoRA(r=16)={n_lora} | "
        f"Trainable={n_train/1e6:.2f}M params | Base VRAM={base_vram:.2f} GB / 8.00 GB",
        flush=True,
    )

    dataset = load_clean_readout_dataset(tok, max_len=384)
    rng = random.Random(2026)
    rng.shuffle(dataset)
    print(f"  Total answer-masked training examples: {len(dataset)}", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=1.2e-4, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = 180
    grad_accum = 4

    model.train()
    torch.cuda.reset_peak_memory_stats(dev)
    t_tr0 = time.perf_counter()
    running_loss = 0.0
    first_loss = None
    last_loss = None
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
        step_loss = 0.0
        for _ in range(grad_accum):
            ids, ans_start = dataset[idx % len(dataset)]
            idx += 1
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_fractal(x, return_aux=False)
                h = out["hidden_states"]
                logits = model.lm_head(h[:, ans_start:, :]).float()
                target = x[:, ans_start:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1)) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        running_loss += step_loss
        if step % 30 == 0 or step == 1:
            avg = running_loss / (1.0 if step == 1 else 30.0)
            if first_loss is None:
                first_loss = avg
            last_loss = avg
            peak = torch.cuda.max_memory_allocated(dev) / 1024**3
            print(
                f"  [Step {step:3d}/{total_steps}] Ans-CE={avg:.4f} | lr={opt.param_groups[0]['lr']:.2e} "
                f"| PeakVRAM={peak:.2f} GB | elapsed={time.perf_counter()-t_tr0:.1f}s",
                flush=True,
            )
            if step > 1:
                running_loss = 0.0

    train_sec = time.perf_counter() - t_tr0
    peak_vram = torch.cuda.max_memory_allocated(dev) / 1024**3

    # Save compact readout adapter
    adapter_state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if any(tag in k for tag in ("lora_a", "lora_b", "l1_decoder", "core_to_l1_converter", "l1_final_norm", "down_gate"))
    }
    adapter_path = DISTILL_DIR / "readout_sft_adapter_v1.safetensors"
    safetensors_save_file(adapter_state, str(adapter_path))
    adapter_mb = adapter_path.stat().st_size / 1024**2
    print(
        f"  Saved readout adapter -> {adapter_path} ({adapter_mb:.1f} MB) | "
        f"Train={train_sec:.1f}s | PeakVRAM={peak_vram:.2f} GB",
        flush=True,
    )

    # Free optimizer state before eval
    del opt, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    # Run identical 8GB benchmark
    model.eval()
    print("\n--- [POST-READOUT SFT BENCHMARK ON 8GB RTX 5060 Ti] ---", flush=True)
    wt2 = eval_wikitext2(model, tok, dev)
    print(f"  WikiText-2 Test : Distill-v1 4.5267 (PPL 92.45) -> +Readout CE {wt2['ce']} (PPL {wt2['ppl']})", flush=True)
    jmmlu = eval_jmmlu_200(model, tok, dev)
    print(f"  JMMLU-200 (JP)  : Distill-v1 29.5% (59/200)     -> +Readout {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']})", flush=True)
    gsm_ce = eval_gsm8k_gold_ce(model, tok, dev)
    print(f"  GSM8K-30 GoldCE : Distill-v1 3.5696             -> +Readout {gsm_ce}", flush=True)

    print("\n--- [LIVE GENERATION: DISTILL-V1 + READOUT SFT (100% UNSEEN PROMPTS)] ---", flush=True)
    prompts = [
        ("JP-Sci", "### 指示:\n人工知能と量子力学の関係について、初心者にもわかりやすく簡潔に説明してください。\n\n### 回答:\n"),
        ("Code-Py", "### Instruction:\nWrite a Python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number.\n\n### Response:\n"),
        ("Math", "Question: A bakery bakes 18 trays of 14 croissants each. They sell 175 in the morning. How many remain?\nAnswer: "),
        ("EN-Sci", "### Instruction:\nExplain concisely how linear-time memory compression helps long-context language models.\n\n### Response:\n"),
    ]
    samples = []
    for tag, pr in prompts:
        txt, tps, _ = generate_text(
            model, tok, pr, dev, max_new_tokens=96, temperature=0.0, repetition_penalty=1.12,
            stop_strings=["### 指示:", "### Instruction:"],
        )
        samples.append({"tag": tag, "output": txt, "tps": round(tps, 1)})
        print(f"  [{tag}] ({tps:.1f} tok/s)\n    {txt.strip()[:280]}\n", flush=True)

    rep = {
        "model": "Hoshiakari-4B-Distill-v1+ReadoutSFT",
        "train_steps": total_steps,
        "train_sec": round(train_sec, 1),
        "peak_vram_gb": round(peak_vram, 2),
        "adapter_mb": round(adapter_mb, 1),
        "ans_ce_start": round(first_loss or 0.0, 4),
        "ans_ce_end": round(last_loss or 0.0, 4),
        "wikitext2": wt2,
        "jmmlu_200": jmmlu,
        "gsm8k_30_gold_ce": gsm_ce,
        "samples": samples,
    }
    rep_path = DISTILL_DIR / "eval_distill_v1_readout_report.json"
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
