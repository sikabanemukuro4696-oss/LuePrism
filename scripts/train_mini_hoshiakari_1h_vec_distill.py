r"""~1-Hour Local Vector Distillation Run: 1.5B `Tomoshibi3LevelPHOTON` -> 52M `Mini-Hoshiakari` (RTX 5060 Ti).

Pipeline (~45-50 minutes total, 100% local, ZERO teacher GPU VRAM during training!):
  Phase 1 (~4-6 min) : Load REAL 1.5B `Tomoshibi3LevelPHOTON` (151,936 vocab, d=1536), extract
                       top-level `z_l2` semantic vectors across ALL local curated datasets
                       (~7.8 MB of JP/EN/CoT/RLVR/Code), save cache, UNLOAD 1.5B teacher (0 GB VRAM!).
  Phase 2 (~40 min)  : Train `Mini-Hoshiakari` (52M, 49,152 vocab, d=320) with:
                       - `OptimalVectorBridge` (closed-form 1536->320 refreshed every 500 steps!)
                       - Multi-scale JEPA + Cosine Recon + RHO-1/CE + WSD `1-sqrt` Cooldown
                       - `torch.compile` (Triton 3.8) for maximum RTX 5060 Ti throughput!
  Phase 3 (~1.5 min) : Automatically run the official public benchmark suite
                       (WikiText-2 Test PPL, JMMLU-200 JP, GSM8K-30 Math) + live JP generation samples!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from lueprism.alignment.optimal_vector_bridge import OptimalVectorBridge
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM

DATA_DIR = Path(r"data")
TEACHER_DIR = Path(r"models/Tomoshibi-1.5B-PHOTON-3Level-v1")
BASE_MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
OUT_DIR = Path(r"models/Mini-Hoshiakari-VecDistill-1h")
STUDENT_TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")

DATASET_FILES = [
    "tsukiakari_photon_cot_sft_v1.jsonl",
    "photon_native_train_v5.jsonl",
    "fractal_seiritsu_curriculum_v1.jsonl",
    "tsukiakari_rlvr_verifiable_v1.jsonl",
    "jp_photon_teacher_full.jsonl",
]


def load_all_local_docs(max_docs: int = 3600) -> List[str]:
    seen = set()
    docs: List[str] = []
    for fname in DATASET_FILES:
        p = DATA_DIR / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                parts = []
                for key in ("text", "prompt", "instruction", "question", "input", "response", "output", "answer", "chosen"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
                if not parts and isinstance(obj.get("messages"), list):
                    for msg in obj["messages"]:
                        c = msg.get("content", "")
                        if isinstance(c, str) and c.strip():
                            parts.append(c.strip())
                txt = "\n".join(parts).strip()
                if len(txt) < 60:
                    continue
                sig = txt[:120]
                if sig in seen:
                    continue
                seen.add(sig)
                docs.append(txt[:520])
                if len(docs) >= max_docs:
                    return docs
    random.Random(42).shuffle(docs)
    return docs


@torch.no_grad()
def extract_or_load_teacher_vectors(
    docs: List[str],
    cache_path: Path,
    dev: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.shape[0] == len(docs):
            print(f"[Phase 1] Loaded cached 1.5B teacher vectors {tuple(cached.shape)} from {cache_path}")
            return cached

    from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON

    print(f"[Phase 1] Loading REAL 1.5B Tomoshibi3LevelPHOTON ({TEACHER_DIR.name}) for {len(docs)} docs...")
    t0 = time.perf_counter()
    t_tok = AutoTokenizer.from_pretrained(str(TEACHER_DIR))
    t_model = Tomoshibi3LevelPHOTON.from_pretrained(str(TEACHER_DIR), device=str(dev), dtype=dtype).eval()

    vecs = []
    bs = 12
    for i in range(0, len(docs), bs):
        batch_txt = docs[i : i + bs]
        enc = t_tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=160).to(dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            _, _, aux = t_model.forward_train(enc["input_ids"], return_aux=True)
            pooled = aux["z_l2"].float().mean(dim=1)  # [B, 1536]
        vecs.append(pooled.cpu().to(torch.float16))
        if (i // bs) % 50 == 0:
            dt = time.perf_counter() - t0
            print(f"  Extracted {min(len(docs), i + bs)}/{len(docs)} docs ({dt:.1f}s)...", flush=True)

    H_teacher = torch.cat(vecs, dim=0)  # [N, 1536] fp16 on CPU
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(H_teacher, cache_path)
    dt = time.perf_counter() - t0
    print(f"[Phase 1] Done! Extracted {tuple(H_teacher.shape)} in {dt:.1f}s -> UNLOADING 1.5B Teacher (0 GB VRAM!)")

    del t_model, t_tok
    gc.collect()
    torch.cuda.empty_cache()
    return H_teacher


@torch.no_grad()
def extract_student_pooled(
    model: SeiritsuFractalLM,
    seqs: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    model.eval()
    out_vecs = []
    for i in range(0, seqs.shape[0], 32):
        b = seqs[i : i + 32].to(dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(b, return_aux=False)["hidden_states"].float()
        mask = (b != 0).unsqueeze(-1).float()
        out_vecs.append((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
    return torch.cat(out_vecs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-minutes", type=float, default=40.0, help="Phase 2 wall-clock training budget in minutes")
    ap.add_argument("--max-docs", type=int, default=3200, help="Max curated docs to distill from 1.5B teacher")
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--distill-weight", type=float, default=0.40)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("==========================================================================")
    print(f" 1-HOUR 1.5B VECTOR DISTILLATION -> MINI-HOSHIAKARI (52M) on {torch.cuda.get_device_name(0)}")
    print(f" Train Budget = {args.train_minutes:.1f} min | MaxDocs = {args.max_docs} | SeqLen = {args.seq_len}")
    print("==========================================================================", flush=True)

    docs = load_all_local_docs(max_docs=args.max_docs)
    n_val = min(160, len(docs) // 12)
    n_tr = len(docs) - n_val
    print(f"Loaded {len(docs)} unique curated docs ({n_tr} train, {n_val} val)", flush=True)

    # Phase 1: Offline 1.5B Teacher Vector Extraction -> 0 GB Teacher VRAM!
    cache_path = OUT_DIR / "teacher_z_l2_cache.pt"
    H_t_all = extract_or_load_teacher_vectors(docs, cache_path, dev, dtype).to(device=dev, dtype=torch.float32)
    H_t_tr, H_t_va = H_t_all[:n_tr], H_t_all[n_tr:]

    # Tokenize all docs for 49K Student
    s_tok = Tokenizer.from_file(str(STUDENT_TOK_PATH))
    seq_list = []
    for d in docs:
        ids = s_tok.encode(d).ids[: args.seq_len]
        if len(ids) < args.seq_len:
            ids = ids + [0] * (args.seq_len - len(ids))
        seq_list.append(ids)
    all_seqs = torch.tensor(seq_list, dtype=torch.long)  # [N, seq_len] on CPU
    tr_seqs, va_seqs = all_seqs[:n_tr], all_seqs[n_tr:]

    # Phase 2: Warm-start from Mini-Hoshiakari-Local + OptimalVectorBridge + Triton Compile!
    print(f"\n[Phase 2] Warm-starting from {BASE_MINI_DIR.name} with OptimalVectorBridge (1536 -> 320)...", flush=True)
    with (BASE_MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        s_cfg = SeiritsuFractalConfig.from_dict(json.load(f))
    model = SeiritsuFractalLM.from_pretrained(str(BASE_MINI_DIR), device=str(dev), dtype=dtype)

    # Initial closed-form OptimalVectorBridge fit
    bridge = OptimalVectorBridge(H_t_tr.shape[-1], s_cfg.d_l1, mode="ridge").to(dev)
    anchor_n = min(400, n_tr)
    Hs0 = extract_student_pooled(model, tr_seqs[:anchor_n], dev, dtype)
    m0 = bridge.fit_closed_form(H_t_tr[:anchor_n], Hs0, ridge_lambda=25.0)
    print(f"  Initial Bridge Fit: {m0.fit_time_ms:.1f}ms | TrainCos={m0.train_cosine:.4f} | CKA={m0.val_cka:.4f}", flush=True)

    # Triton Compile core & L1 blocks for maximum speed!
    model.l1_encoder = torch.nn.ModuleList([torch.compile(b) for b in model.l1_encoder])
    model.l1_decoder = torch.nn.ModuleList([torch.compile(b) for b in model.l1_decoder])
    model.core_blocks = torch.nn.ModuleList([torch.compile(b) for b in model.core_blocks])

    embed_p, other_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in n or "over_encoder" in n:
            embed_p.append(p)
        else:
            other_p.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": embed_p, "lr": args.lr * 1.5, "weight_decay": 0.0},
            {"params": other_p, "lr": args.lr, "weight_decay": 0.02},
        ]
    )

    budget_sec = args.train_minutes * 60.0
    model.train()
    t0 = time.perf_counter()
    step = 0
    tok_seen = 0
    bs = args.batch_size
    rng = random.Random(42)
    order = list(range(n_tr))
    rng.shuffle(order)
    cursor = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break
        frac = elapsed / budget_sec

        # Periodically refresh closed-form bridge as student manifold evolves (takes ~40ms!)
        if step > 0 and step % 600 == 0:
            Hs_now = extract_student_pooled(model, tr_seqs[:anchor_n], dev, dtype)
            bm = bridge.fit_closed_form(H_t_tr[:anchor_n], Hs_now, ridge_lambda=25.0)
            model.train()
            print(f"  [Bridge Refresh @ step {step}] {bm.fit_time_ms:.1f}ms | Cos={bm.train_cosine:.4f} | CKA={bm.val_cka:.4f}", flush=True)

        # WSD 1-sqrt cooldown in last 25% of time budget
        if step < 60:
            lr_sc = (step + 1) / 60.0
        elif frac > 0.75:
            p_cool = min(1.0, (frac - 0.75) / 0.25)
            lr_sc = max(0.05, 1.0 - math.sqrt(p_cool))
        else:
            lr_sc = 1.0
        opt.param_groups[0]["lr"] = args.lr * 1.5 * lr_sc
        opt.param_groups[1]["lr"] = args.lr * lr_sc

        if cursor + bs > n_tr:
            rng.shuffle(order)
            cursor = 0
        idx = order[cursor : cursor + bs]
        cursor += bs

        batch = tr_seqs[idx].to(dev, non_blocking=True)
        t_pool = H_t_tr[idx]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model.forward_fractal(batch, return_aux=True)
            h = out["hidden_states"]
            logits = model.lm_head(h)
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1), ignore_index=0)
            mask = (batch != 0).unsqueeze(-1).float()
            s_pool = (h.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            vd_loss = bridge.space_transplant_loss(s_pool, t_pool, var_weight=0.1)
            loss = ce_loss + args.distill_weight * vd_loss + 0.12 * out["jepa_loss"] + 0.08 * out["rec_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tok_seen += int((batch != 0).sum().item())
        step += 1

        if step % 300 == 0:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(
                f"[VD-1h step={step:5d} | {dt/60:4.1f}/{args.train_minutes:.0f}m] "
                f"ce={float(ce_loss.item()):.4f} vd={float(vd_loss.item()):.4f} jepa={float(out['jepa_loss'].item()):.4f} | "
                f"lr_sc={lr_sc:.2f} | {tok_seen/dt:,.0f} non-pad tok/s",
                flush=True,
            )

    torch.cuda.synchronize()
    total_dt = time.perf_counter() - t0

    # Evaluate Val CE & Save clean unwrapped model + OptimalVectorBridge
    model.eval()
    val_l, val_t = 0.0, 0
    with torch.no_grad():
        for i in range(0, va_seqs.shape[0], 16):
            vb = va_seqs[i : i + 16].to(dev)
            with torch.amp.autocast("cuda", dtype=dtype):
                hv = model.forward_fractal(vb, return_aux=False)["hidden_states"]
                lv = model.lm_head(hv).float()
            val_l += float(F.cross_entropy(lv.reshape(-1, lv.shape[-1]), vb.reshape(-1), ignore_index=0, reduction="sum").item())
            val_t += int((vb != 0).sum().item())
    val_ce = val_l / max(1, val_t)

    # Final alignment metrics to 1.5B teacher on UNSEEN validation docs
    Hs_tr_f = extract_student_pooled(model, tr_seqs[:anchor_n], dev, dtype)
    Hs_va_f = extract_student_pooled(model, va_seqs, dev, dtype)
    mf = bridge.fit_closed_form(H_t_tr[:anchor_n], Hs_tr_f, val_src=H_t_va, val_tgt=Hs_va_f, ridge_lambda=25.0)
    print(
        f"\n>>> [Phase 2 Complete] {step} steps ({tok_seen/1e6:.2f}M non-pad tok) in {total_dt/60:.1f} min!\n"
        f">>> Held-Out Val CE = {val_ce:.4f} (PPL = {math.exp(min(20.0, val_ce)):.2f}) | "
        f"1.5B-Bridge ValCos = {mf.val_cosine:.4f} | CKA = {mf.val_cka:.4f} | Top-5 = {mf.val_top5_recall:.1%}",
        flush=True,
    )

    clean_model = SeiritsuFractalLM(s_cfg).to(device=dev, dtype=dtype)
    raw_sd = {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}
    clean_model.load_state_dict(raw_sd, strict=True)
    clean_model.save_pretrained(str(OUT_DIR))
    bridge.save(OUT_DIR / "bridge_from_15b")
    print(f">>> Saved 1h Vector-Distilled Mini-Hoshiakari + Bridge to {OUT_DIR}\n", flush=True)

    # Free training memory before Phase 3 public benchmark evaluation
    del model, clean_model, opt, bridge, H_t_all
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 3: Run Official Public Benchmarks (WikiText-2 / JMMLU-200 / GSM8K-30)
    print("[Phase 3] Running Official Public Benchmarks (WikiText-2 / JMMLU-200 / GSM8K-30)...", flush=True)
    cmd = [
        sys.executable,
        r"scripts/eval_hoshiakari_public_benchmarks.py",
        "--model-dir",
        str(OUT_DIR),
        "--out-json",
        str(OUT_DIR / "public_benchmarks_report.json"),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
