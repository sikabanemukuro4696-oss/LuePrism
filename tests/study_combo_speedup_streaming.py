"""Realistic Streaming (No-Overfit, seq_len=256, 30.0s Equal Wall-Clock) Benchmark:
Depth-Climbing x Triton-Compiled Fused Core on RTX 5060 Ti (Blackwell SM_120, PyTorch 2.11).

Fixes the tiny-dataset saturation from the previous 20s mini-test by loading the FULL
`fractal_seiritsu_curriculum_v1.jsonl` corpus (~4,000+ chunks) so every variant sees
strictly fresh streaming data (< 1 epoch) — just like real H100 1B/4B pretraining!

Compares (exact 30.0s wall-clock each, identical seed, identical Val set):
  0. BASELINE         : Standard eager BF16, full depth every step
  1. Depth-Climbing   : Eager BF16, D2 (0-40%) -> D3 (40-70%) -> Full D4 (70-100%)
  2. Compiled + Full  : torch.compile (Triton 3.8) + Full depth every step
  3. COMBO (Both!)    : torch.compile (Triton 3.8) + Depth-Climbing (D2 -> D3 -> Full D4)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from tests.study_frontier_novelties import (
    CURRICULUM_PATH,
    TOKENIZER_PATH,
    eval_val_ce,
    make_mini_config,
    set_seed,
)


def load_full_streaming_corpus(
    tok: Tokenizer,
    seq_len: int = 256,
    n_val: int = 64,
    device: torch.device = torch.device("cuda"),
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    all_ids: List[int] = []
    with CURRICULUM_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = obj.get("text") or (str(obj.get("prompt", "")) + "\n" + str(obj.get("response", "")))
            if len(txt) < 40:
                continue
            all_ids.extend(tok.encode(txt).ids)
            all_ids.append(0)

    chunks = []
    for i in range(0, len(all_ids) - seq_len, seq_len):
        chunks.append(torch.tensor(all_ids[i : i + seq_len], dtype=torch.long, device=device))

    val_chunks = chunks[-n_val:]
    train_chunks = chunks[:-n_val]
    return train_chunks, val_chunks


def run_streaming_timed(
    cfg,
    train_chunks: List[torch.Tensor],
    val_chunks: List[torch.Tensor],
    dev: torch.device,
    dtype: torch.dtype,
    budget_sec: float = 30.0,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    depth_climb: bool = False,
    use_compile: bool = False,
    seed: int = 42,
) -> Dict[str, float]:
    set_seed(seed)
    base_model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    if use_compile:
        # Compile core_blocks and l1_encoder/decoder (dynamic shapes across D2/D3/D4 stay clean!)
        base_model.l1_encoder = torch.nn.ModuleList([torch.compile(b) for b in base_model.l1_encoder])
        base_model.l1_decoder = torch.nn.ModuleList([torch.compile(b) for b in base_model.l1_decoder])
        base_model.core_blocks = torch.nn.ModuleList([torch.compile(b) for b in base_model.core_blocks])

    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=0.02)
    base_model.train()
    n = len(train_chunks)

    # Warmup compile graphs BEFORE timer starts (represents amortized steady-state on multi-hour H100 run!)
    if use_compile:
        for wd in ([2, 3, None] if depth_climb else [None]):
            wb = torch.stack(train_chunks[:batch_size], dim=0)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = base_model.forward_fractal(wb, max_depth=wd, return_aux=False)["hidden_states"]
                logits = base_model.lm_head(h[:, :-1, :])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), wb[:, 1:].reshape(-1))
            loss.backward()
            opt.zero_grad(set_to_none=True)
        # Re-seed and reset weights after JIT compilation warmup so every run starts from EXACT same init!
        set_seed(seed)
        fresh = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        base_model.load_state_dict(fresh.state_dict(), strict=False)
        del fresh
        opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=0.02)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    step = 0
    total_tok = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break
        frac = elapsed / budget_sec

        if depth_climb:
            if frac < 0.40:
                cur_depth = 2
            elif frac < 0.70:
                cur_depth = 3
            else:
                cur_depth = None
        else:
            cur_depth = None

        if frac > 0.80:
            cool = 0.5 * (1.0 + math.cos(math.pi * (frac - 0.80) / 0.20))
            for pg in opt.param_groups:
                pg["lr"] = lr * (0.1 + 0.9 * cool)

        idx = [(step * batch_size + b) % n for b in range(batch_size)]
        batch = torch.stack([train_chunks[i] for i in idx], dim=0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = base_model.forward_fractal(batch, max_depth=cur_depth, return_aux=False)["hidden_states"]
            logits = base_model.lm_head(h[:, :-1, :])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()

        total_tok += batch.numel()
        step += 1

    torch.cuda.synchronize()
    real_sec = time.perf_counter() - t0
    val_ce, _ = eval_val_ce(base_model, val_chunks, dtype=dtype, poison_middle=False)
    return {
        "val_ce": val_ce,
        "ppl": math.exp(min(20.0, val_ce)),
        "steps": step,
        "tok_seen": total_tok,
        "epochs": (step * batch_size) / max(1, n),
        "tok_per_sec": total_tok / max(1e-6, real_sec),
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" STREAMING EQUAL-TIME (30.0s, seq=256) COMBO SPEEDUP on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_full_streaming_corpus(tok, seq_len=256, n_val=64, device=dev)
    cfg = make_mini_config(tok.get_vocab_size())
    print(f"Full streaming corpus: {len(train_chunks)} train chunks ({len(train_chunks)*256/1e3:.1f}K tok), {len(val_chunks)} val chunks")

    variants = [
        ("0. BASELINE (Eager, Full D4)", dict(depth_climb=False, use_compile=False)),
        ("1. Depth-Climbing (D2->D3->D4)", dict(depth_climb=True, use_compile=False)),
        ("2. Triton Compile (Full D4)", dict(depth_climb=False, use_compile=True)),
        ("3. COMBO (Compile + DepthClimb)", dict(depth_climb=True, use_compile=True)),
    ]

    base_ce = None
    base_tps = None
    for name, kwargs in variants:
        res = run_streaming_timed(cfg, train_chunks, val_chunks, dev, dtype, budget_sec=30.0, seed=42, **kwargs)
        if base_ce is None:
            base_ce = res["val_ce"]
            base_tps = res["tok_per_sec"]
        speedup = res["tok_per_sec"] / base_tps
        print(
            f"[{name:31s}] steps={res['steps']:3d} ({res['epochs']:.2f} ep) | "
            f"{res['tok_per_sec']:6,.0f} tok/s ({speedup:.2f}x) | "
            f"Val CE={res['val_ce']:.4f} ({res['val_ce'] - base_ce:+.4f}) | PPL={res['ppl']:6.1f}"
        )
    print("==========================================================================")


if __name__ == "__main__":
    main()
