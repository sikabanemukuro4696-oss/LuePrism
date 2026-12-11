r"""H100 (80GB) 2-Stage High-Speed `Nanbeige4.3-3B-FP8` -> `星明かり-4B` Full Vector + Response Distillation.

Designed to finish cleanly inside ~2.5-3.0 hours (~$5.2 on 1x H100 SXM, zero extra spend!):
  - Stage 0: Build clean 60K-100K multilingual corpus (JP + EN Reasoning + Python Code + Math)
             with strict anti-spam / anti-tag filtering.
  - Stage 1 (~15-20 min): Batched (B=32) extraction of 3072-dim 2-loop thought vectors [N, 3, 3072]
             from `Nanbeige/Nanbeige4.3-3B-FP8` (Apache-2.0) -> cached in RAM/NVMe, teacher freed.
  - Stage 2 (~2 hours, hard time guard `--max-train-minutes`):
             FULL 3.74B BF16 training of `星明かり-4B` (D=3, Zero-Init upper gates, Mech-3 / AdamW)
             with 3-signal distillation:
               L_total = L_ce(Answer-Only) + 0.35 * L_vec_cos(3072) + 0.20 * L_gram_cka
  - Stage 3: Save verified `final/` (`model.safetensors`, `fractal_seiritsu_config.json`, `tokenizer.json`,
             `distill_summary.json`) ready for immediate GCS upload & instance destruction!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from lueprism.optim.classical_mechanics import ClassicalMechanicsOptimizer

BAD_PATTERNS = [
    "<evidence>", "<plan>", "<verify>", "<calc>", "<answer>", "<python>",
    "【主要構成要素", "【全体要旨", "@xmath", "偽物", "コピー品", "激安",
    "HOSHI-", "REC-", "TSUKI-", "\ufffd",
]


def is_clean(s: str, min_len: int = 12) -> bool:
    if not s or len(s.strip()) < min_len:
        return False
    for b in BAD_PATTERNS:
        if b in s:
            return False
    return True


def build_multilingual_distill_corpus(data_dir: Path, target_n: int = 80_000) -> List[Dict[str, str]]:
    """Collect clean JP + EN + Code + Math pairs from local clean files + public HF datasets."""
    from datasets import load_dataset

    items: List[Dict[str, str]] = []

    # 1. Local curated clean JP/Code/Science files (upsampled x5)
    for fname in ("hoshiakari_clean_sft_v2.jsonl", "jp_photon_teacher_full.jsonl"):
        fp = data_dir / fname
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                pr = obj.get("prompt", "").strip()
                resp = obj.get("response", "").strip()
                if is_clean(pr, 8) and is_clean(resp, 12):
                    if not pr.startswith("### "):
                        pr = f"### 指示:\n{pr}\n\n### 回答:\n"
                    else:
                        pr = pr + "\n"
                    for _ in range(5):
                        items.append({"prompt": pr, "response": resp + "\n", "lang": "jp_local"})

    def _safe_add(ds_name: str, split: str, limit: int, fn, tag: str) -> None:
        nonlocal items
        added = 0
        try:
            ds = load_dataset(ds_name, split=split, streaming=True)
            for row in ds:
                pair = fn(row)
                if pair is None:
                    continue
                pr, resp = pair
                if is_clean(pr, 8) and is_clean(resp, 16) and len(pr) < 1200 and len(resp) < 1800:
                    items.append({"prompt": pr, "response": resp, "lang": tag})
                    added += 1
                    if added >= limit:
                        break
            print(f"  [Corpus] +{added:6d} from {ds_name} ({tag})", flush=True)
        except Exception as e:
            print(f"  [Corpus] SKIP {ds_name}: {e}", flush=True)

    # 2. Japanese instruction datasets (~25K)
    _safe_add(
        "kunishou/databricks-dolly-15k-ja",
        "train",
        15_000,
        lambda r: (
            f"### 指示:\n{r.get('instruction','')}\n{r.get('input','')}\n\n### 回答:\n".replace("\n\n\n", "\n\n"),
            str(r.get("output", "")).strip() + "\n",
        ),
        "jp_dolly",
    )
    _safe_add(
        "llm-jp/oasst1-21k-ja",
        "train",
        12_000,
        lambda r: (
            f"### 指示:\n{r['conversations'][0]['value'].strip()}\n\n### 回答:\n",
            r["conversations"][1]["value"].strip() + "\n",
        ) if isinstance(r.get("conversations"), list) and len(r["conversations"]) >= 2 else None,
        "jp_oasst",
    )

    # 3. High-quality Python & Coding instructions (~25K)
    _safe_add(
        "iamtarun/python_code_instructions_18k_alpaca",
        "train",
        18_000,
        lambda r: (
            f"### Instruction:\n{r.get('instruction','')}\n{r.get('input','')}\n\n### Response:\n".replace("\n\n\n", "\n\n"),
            str(r.get("output", "")).strip() + "\n",
        ),
        "code_py",
    )
    _safe_add(
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "train",
        15_000,
        lambda r: (
            f"### Instruction:\n{str(r.get('problem','')).strip()}\n\n### Response:\n",
            str(r.get("solution", "")).strip() + "\n",
        ),
        "code_magic",
    )

    # 4. Step-by-step Math reasoning (~20K)
    _safe_add(
        "meta-math/MetaMathQA",
        "train",
        20_000,
        lambda r: (
            f"Question: {str(r.get('query','')).strip()}\nAnswer: ",
            str(r.get("response", "")).strip() + "\n",
        ),
        "math",
    )

    # 5. General EN Reasoning / Chat (~25K)
    _safe_add(
        "HuggingFaceH4/ultrachat_200k",
        "train_sft",
        25_000,
        lambda r: (
            f"### Instruction:\n{r['messages'][0]['content'].strip()}\n\n### Response:\n",
            r["messages"][1]["content"].strip() + "\n",
        ) if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2 else None,
        "en_chat",
    )

    rng = random.Random(2026)
    rng.shuffle(items)
    items = items[:target_n]
    print(f"  [Corpus] Final clean distillation pool: {len(items):,} examples", flush=True)
    return items


@torch.no_grad()
def extract_nanbeige_vectors(
    items: List[Dict[str, str]],
    teacher_id: str,
    dev: torch.device,
    batch_size: int = 32,
    max_len: int = 384,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched extraction of 3072-dim 2-loop thought vectors from Nanbeige4.3-3B-FP8 on H100."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.integrations.finegrained_fp8 as _fg_fp8

    # Safe pure-PyTorch FP8 fallback if `kernels`/DeepGEMM unavailable
    try:
        _fg_fp8.load_finegrained_fp8_kernel()
        print("  [Teacher] Native FineGrained FP8 kernel available!", flush=True)
    except Exception:
        print("  [Teacher] Installing pure-PyTorch [128,128] FP8 fallback...", flush=True)
        def _fallback_fp8_linear(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, **kwargs):
            out_f, in_f = weight.shape
            w = weight.float()
            if weight_scale_inv is not None:
                if block_size is not None and weight_scale_inv.ndim == 2:
                    bm, bn = int(block_size[0]), int(block_size[1])
                    s = weight_scale_inv.float().repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:out_f, :in_f]
                    w = w * s
                else:
                    w = w * weight_scale_inv.float()
            return F.linear(input, w.to(input.dtype), bias)
        _fg_fp8.fp8_linear = _fallback_fp8_linear

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    model = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    # Critical fix for transformers 5.x meta-init of persistent=False RoPE inv_freq!
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "base") and hasattr(mod, "dim"):
            inv_freq = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2, dtype=torch.float32, device=mod.inv_freq.device) / mod.dim))
            mod.inv_freq.copy_(inv_freq)
    print(f"  [Teacher] Loaded {teacher_id} in {time.perf_counter()-t0:.1f}s | VRAM = {torch.cuda.memory_allocated(dev)/1024**3:.2f} GB", flush=True)

    n = len(items)
    zp_all = torch.empty((n, 3072), dtype=torch.float16, device="cpu")
    za_all = torch.empty((n, 3072), dtype=torch.float16, device="cpu")
    zf_all = torch.empty((n, 3072), dtype=torch.float16, device="cpu")

    t_ex0 = time.perf_counter()
    for i0 in range(0, n, batch_size):
        batch = items[i0 : i0 + batch_size]
        b = len(batch)
        seqs, p_ends, lens = [], [], []
        for rec in batch:
            p_ids = tok.encode(rec["prompt"], add_special_tokens=False)
            r_ids = tok.encode(rec["response"], add_special_tokens=False)
            full = (p_ids + r_ids)[:max_len]
            if len(full) < 4:
                full = [tok.pad_token_id] * 4
            seqs.append(full)
            p_ends.append(min(max(1, len(p_ids) - 1), len(full) - 1))
            lens.append(len(full))

        max_t = max(lens)
        x = torch.full((b, max_t), tok.pad_token_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((b, max_t), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            x[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            attn_mask[bi, : len(s)] = 1

        out = model.model(input_ids=x, attention_mask=attn_mask, use_cache=False, return_dict=True)
        h = out.last_hidden_state.float()  # [B, T, 3072]

        for bi in range(b):
            L = lens[bi]
            pe = p_ends[bi]
            zp_all[i0 + bi] = F.normalize(h[bi, pe], dim=-1).to(torch.float16).cpu()
            za_all[i0 + bi] = F.normalize(h[bi, pe:L].mean(dim=0), dim=-1).to(torch.float16).cpu()
            zf_all[i0 + bi] = F.normalize(h[bi, L - 1], dim=-1).to(torch.float16).cpu()

        done = min(n, i0 + batch_size)
        if done % 4096 == 0 or done == n:
            dt = time.perf_counter() - t_ex0
            print(f"  [Stage 1] Extracted {done:6d}/{n:,} ({done/max(dt,1e-6):.1f} ex/s, {dt:.1f}s)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return zp_all, za_all, zf_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-dir", type=str, required=True)
    ap.add_argument("--data-dir", type=str, default="/workspace/LuePrism/data")
    ap.add_argument("--out-dir", type=str, default="/workspace/hoshiakari_4b_distill_v1")
    ap.add_argument("--teacher-id", type=str, default="Nanbeige/Nanbeige4.3-3B-FP8")
    ap.add_argument("--target-samples", type=int, default=65_000)
    ap.add_argument("--teacher-batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-train-minutes", type=float, default=120.0)
    args = ap.parse_args()

    dev = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_model_dir)
    tok = Tokenizer.from_file(str(base_dir / "tokenizer.json"))

    print("==========================================================================")
    print(" H100 80GB: Nanbeige4.3-3B -> 星明かり-4B FULL VECTOR + RESPONSE DISTILL")
    print("==========================================================================")

    # Stage 0 & 1: Build corpus + extract (or load cached) 3072-dim teacher vectors
    vec_cache_path = out_dir / "nanbeige_vec_cache.pt"
    if vec_cache_path.exists():
        print(f"  [Cache] Loading cached corpus + teacher vectors from {vec_cache_path}...", flush=True)
        cobj = torch.load(vec_cache_path, map_location="cpu", weights_only=False)
        items = cobj["items"]
        zp_all, za_all, zf_all = cobj["zp"], cobj["za"], cobj["zf"]
    else:
        items = build_multilingual_distill_corpus(Path(args.data_dir), target_n=args.target_samples)
        zp_all, za_all, zf_all = extract_nanbeige_vectors(
            items, args.teacher_id, dev, batch_size=args.teacher_batch, max_len=args.max_len
        )
        torch.save({"items": items, "zp": zp_all, "za": za_all, "zf": zf_all}, vec_cache_path)
        print(f"  [Cache] Saved Stage 1 vectors ({vec_cache_path.stat().st_size/1024**2:.1f} MB) -> {vec_cache_path}", flush=True)

    # Pre-tokenize with 49K Hoshiakari tokenizer
    print("\n[Stage 2] Tokenizing with 49K Hoshiakari tokenizer & loading full 3.74B BF16 model...", flush=True)
    tok_samples: List[Tuple[List[int], int, int]] = []
    for idx, rec in enumerate(items):
        p_ids = tok.encode(rec["prompt"]).ids
        r_ids = tok.encode(rec["response"]).ids
        if not p_ids or not r_ids:
            continue
        full = (p_ids + r_ids)[: args.max_len]
        ans_start = min(len(p_ids), len(full) - 1)
        if len(full) - ans_start < 6:
            continue
        tok_samples.append((full, ans_start, idx))
    print(f"  Tokenized {len(tok_samples):,} valid student samples", flush=True)

    model = SeiritsuFractalLM.from_pretrained(str(base_dir), device="cuda", dtype=torch.bfloat16)
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()  # Zero-Init upper gates!
    model.train()

    proj = nn.Sequential(
        nn.RMSNorm(model.config.d_l1, dtype=torch.bfloat16),
        nn.Linear(model.config.d_l1, 3072, bias=False, dtype=torch.bfloat16),
    ).to(dev)
    model.distill_proj = proj

    # Memory-efficient Unbiased Mech-3 optimizer for full 3.74B BF16 parameters on 1x H100!
    all_params = list(model.parameters())
    opt = ClassicalMechanicsOptimizer(
        model,
        lr=args.lr,
        weight_decay=0.01,
        unbiased_mode=True,
    )
    print(f"  Loaded 4B BF16 + Mech-3 | Base VRAM = {torch.cuda.memory_allocated(dev)/1024**3:.2f} GB / 80 GB", flush=True)

    rng = random.Random(2026)
    t_tr0 = time.perf_counter()
    deadline = t_tr0 + args.max_train_minutes * 60.0
    step = 0
    cursor = 0
    total_tokens = 0
    last_ce = 0.0
    last_vec = 0.0
    last_cka = 0.0

    # Estimate total steps for smooth cosine decay
    est_steps = max(2000, int(len(tok_samples) * 2 / (args.micro_batch * args.grad_accum)))
    print(f"  Starting full 3.74B distillation (time cap={args.max_train_minutes:.0f}m, est_steps={est_steps})...", flush=True)

    while time.perf_counter() < deadline and step < est_steps:
        step += 1
        if step <= 50:
            lr_mult = step / 50.0
        else:
            prog = min(1.0, (step - 50) / max(1, est_steps - 50))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        ce_acc = vec_acc = cka_acc = 0.0

        for _ in range(args.grad_accum):
            if cursor + args.micro_batch > len(tok_samples):
                rng.shuffle(tok_samples)
                cursor = 0
            mb = tok_samples[cursor : cursor + args.micro_batch]
            cursor += args.micro_batch

            max_t = max(len(s[0]) for s in mb)
            # Pad to multiple of 4 for fractal chunking
            max_t = ((max_t + 3) // 4) * 4
            b = len(mb)
            x = torch.zeros((b, max_t), dtype=torch.long, device=dev)
            ans_mask = torch.zeros((b, max_t), dtype=torch.bool, device=dev)
            p_idxs, end_idxs, rec_idxs = [], [], []
            for bi, (seq, a_start, r_idx) in enumerate(mb):
                L = len(seq)
                x[bi, :L] = torch.tensor(seq, dtype=torch.long, device=dev)
                ans_mask[bi, a_start:L] = True
                p_idxs.append(max(0, a_start - 1))
                end_idxs.append(L - 1)
                rec_idxs.append(r_idx)
                total_tokens += L

            rec_t = torch.tensor(rec_idxs, dtype=torch.long)
            zp_t = zp_all[rec_t].float().to(dev)
            za_t = za_all[rec_t].float().to(dev)
            zf_t = zf_all[rec_t].float().to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]  # [B, T, d_l1]
                # Answer-Only CE
                h_ans = h[ans_mask]
                t_ans = x[ans_mask]
                logits = model.lm_head(h_ans).float()
                loss_ce = F.cross_entropy(logits, t_ans)

                # 3-Point 3072-dim Vector Alignment + Batch Gram CKA!
                bi_ar = torch.arange(b, device=dev)
                sp = F.normalize(proj(h[bi_ar, torch.tensor(p_idxs, device=dev)]).float(), dim=-1)
                sf = F.normalize(proj(h[bi_ar, torch.tensor(end_idxs, device=dev)]).float(), dim=-1)
                # Mean over answer span per sample
                m_f = ans_mask.unsqueeze(-1).float()
                h_mean = (h.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                sa = F.normalize(proj(h_mean.to(torch.bfloat16)).float(), dim=-1)

                loss_vec = (
                    (1.0 - (sp * zp_t).sum(dim=-1)).mean()
                    + (1.0 - (sa * za_t).sum(dim=-1)).mean()
                    + (1.0 - (sf * zf_t).sum(dim=-1)).mean()
                ) / 3.0
                loss_cka = F.mse_loss(sa @ sa.T, za_t @ za_t.T)

                loss = (loss_ce + 0.35 * loss_vec + 0.20 * loss_cka) / float(args.grad_accum)
            loss.backward()
            ce_acc += float(loss_ce.item()) / args.grad_accum
            vec_acc += float(loss_vec.item()) / args.grad_accum
            cka_acc += float(loss_cka.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        last_ce, last_vec, last_cka = ce_acc, vec_acc, cka_acc

        if step == 1 or step % 50 == 0:
            elapsed = time.perf_counter() - t_tr0
            tps = total_tokens / max(elapsed, 1e-6)
            peak = torch.cuda.max_memory_allocated(dev) / 1024**3
            print(
                f"  Step {step:5d}/{est_steps} | Ans-CE={ce_acc:.4f} | VecCos={vec_acc:.4f} | "
                f"CKA={cka_acc:.4f} | {tps:7.0f} tok/s | {total_tokens/1e6:6.2f}M tok | "
                f"Peak={peak:.1f}GB | {elapsed/60:.1f}m/{args.max_train_minutes:.0f}m",
                flush=True,
            )

    # Stage 3: Save final distilled 4B model (discard auxiliary projector -> 0 inference overhead!)
    del model.distill_proj
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    for fn in ("tokenizer.json", "vocab_remap.json"):
        src_f = base_dir / fn
        if src_f.exists():
            (final_dir / fn).write_bytes(src_f.read_bytes())

    summary = {
        "teacher": args.teacher_id,
        "samples_extracted": len(items),
        "steps_completed": step,
        "tokens_seen": total_tokens,
        "elapsed_min": round((time.perf_counter() - t_tr0) / 60.0, 2),
        "final_ans_ce": round(last_ce, 4),
        "final_vec_cos_loss": round(last_vec, 4),
        "final_cka_mse": round(last_cka, 4),
    }
    (final_dir / "distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== DISTILLATION COMPLETE! Saved to {final_dir} | {summary} ===", flush=True)


if __name__ == "__main__":
    main()
