r"""Controlled 8GB RTX 5060 Ti A/B Benchmark: Architecture-Specific Accelerators for `星明かり-15B`.

Tests on the exact same 12-layer `SeiritsuFractalLM` + `HybridMuonAdamW` champion:
  [1] Muon Baseline (D=3 full, NTP only)         — fixed 35s wall-clock budget
  [2] Muon + Parallel-4 L1 MTP (D=3, par_w=0.25) — fixed 35s wall-clock budget
  [3] Muon + Progressive Depth (65% D=2 -> 35% D=3) — fixed 35s wall-clock budget
  [4] Muon + Progressive Depth + Parallel-4 MTP  — fixed 35s wall-clock budget

Evaluating under a FIXED WALL-CLOCK BUDGET directly simulates fixed-dollar H100 training ($200)!
Reports exact Steps completed, Tokens processed, Held-out Val(arXiv) CE, and OOD Val(WT2) CE.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from scripts.bench_15b_efficiency_stack import (
    CORPUS_PATH,
    TOK_PATH,
    WT2_PATH,
    HybridMuonAdamW,
    eval_ce,
    lr_schedule,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "models/Hoshiakari-4B-Distill-v1/bench_15b_arch_accel_ab.json"


def build_model(dev: torch.device, enable_par_l1: bool, seed: int = 2026) -> SeiritsuFractalLM:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = SeiritsuFractalConfig(
        vocab_size=49152,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=384,
        d_core=512,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=12,
        l1_heads=6,
        l1_kv_heads=2,
        core_heads=8,
        core_kv_heads=2,
        max_fractal_levels=3,
        use_salience_chunker=True,
        enable_parallel_l1=enable_par_l1,
        tie_word_embeddings=True,
    )
    return SeiritsuFractalLM(cfg).to(device=dev, dtype=torch.bfloat16)


def run_budget_trial(
    name: str,
    enable_par_l1: bool,
    prog_depth: bool,
    train_ids: torch.Tensor,
    val_arxiv: torch.Tensor,
    val_wt2: torch.Tensor,
    dev: torch.device,
    budget_sec: float = 35.0,
    bsz: int = 4,
    seq_len: int = 256,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = build_model(dev, enable_par_l1=enable_par_l1, seed=2026)
    opt = HybridMuonAdamW(model, lr_muon=2.0e-2, lr_adam=6.0e-4, momentum=0.95, weight_decay=0.01)
    n_blocks = train_ids.numel() // (bsz * seq_len)

    model.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step = 0
    d2_steps = 0
    d3_steps = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break
        step += 1
        frac = min(1.0, elapsed / budget_sec)
        # WSD schedule by wall-clock progress
        if frac < 0.08:
            mult = max(0.1, frac / 0.08)
        elif frac < 0.75:
            mult = 1.0
        else:
            p = (frac - 0.75) / 0.25
            mult = 0.05 + 0.95 * (1.0 - p)

        cur_depth = 2 if (prog_depth and frac < 0.65) else 3
        if cur_depth == 2:
            d2_steps += 1
        else:
            d3_steps += 1

        b_idx = (step - 1) % n_blocks
        chunk = train_ids[b_idx * bsz * seq_len : (b_idx + 1) * bsz * seq_len].view(bsz, seq_len).to(dev)

        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(chunk, max_depth=cur_depth, return_aux=enable_par_l1)
            logits = model.lm_head(out["hidden_states"]).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), chunk.reshape(-1))
            if enable_par_l1 and "parallel_l1_hidden" in out:
                par_logits = model.lm_head(out["parallel_l1_hidden"]).float()
                par_loss = F.cross_entropy(par_logits.reshape(-1, par_logits.shape[-1]), chunk.reshape(-1))
                loss = loss + 0.25 * par_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(mult)

    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
    v_arx = eval_ce(model, val_arxiv, dev, seq_len=seq_len)
    v_wt2 = eval_ce(model, val_wt2, dev, seq_len=seq_len)
    toks = step * bsz * seq_len

    print(
        f"  [{name:<30s}] Steps={step:3d} (D2={d2_steps:3d},D3={d3_steps:3d}) | "
        f"Toks={toks/1e3:5.1f}K | Val(arXiv)={v_arx:.4f} | Val(WT2)={v_wt2:.4f} | Peak={peak_gb:.2f} GB",
        flush=True,
    )
    del model
    return {
        "name": name,
        "steps": step,
        "d2_steps": d2_steps,
        "d3_steps": d3_steps,
        "tokens": toks,
        "wall_sec": round(wall, 1),
        "val_arxiv_ce": round(v_arx, 4),
        "val_wt2_ce": round(v_wt2, 4),
        "peak_vram_gb": round(peak_gb, 2),
    }


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    raw_arx = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")[:1_200_000]
    ids_arx = torch.tensor(tok.encode(raw_arx).ids, dtype=torch.long)
    split = int(ids_arx.numel() * 0.9)
    train_ids, val_arxiv = ids_arx[:split], ids_arx[split:]
    val_wt2 = torch.tensor(tok.encode(WT2_PATH.read_text(encoding="utf-8", errors="ignore")).ids, dtype=torch.long)

    print("============================================================================================")
    print(" 8GB FIXED-WALL-CLOCK (35s) A/B: PARALLEL-4 L1 MTP & PROGRESSIVE DEPTH (D=2 -> D=3) + MUON")
    print("============================================================================================")

    trials = [
        ("1: Muon (D=3 full, NTP)", False, False),
        ("2: Muon + Parallel-4 MTP", True, False),
        ("3: Muon + ProgDepth (D2->D3)", False, True),
        ("4: Muon + ProgDepth + MTP", True, True),
    ]
    res = [run_budget_trial(n, p, d, train_ids, val_arxiv, val_wt2, dev, budget_sec=35.0) for n, p, d in trials]
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
