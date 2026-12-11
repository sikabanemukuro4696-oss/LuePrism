"""Empirical Study: Adversarial Immune Training (Noise-Injection + Loss-Masked Recovery)
on Standard `SeiritsuFractalLM` (Zero Extra Params, Zero Inference Overhead!).

Hypothesis:
  Instead of adding extra gating layers (which slowed convergence when trained on clean-only data),
  teaching the existing `SeiritsuFractalLM` (Predictive-Coding + Deep-Apex + 3:1 DeltaNet/NoPE)
  to IGNORE injected distractor/garbage chunks during training (masking loss on the garbage span
  and supervising recovery on the clean suffix!) builds true immunological noise resistance
  at 0% inference overhead and 100% compatibility with existing checkpoints!

Compares (2-seed avg, 160 steps, real JP+EN+Code data):
  0. Standard Training (0% noise)
  1. Immune-15% (15% of sequences get a random distractor chunk [16..48 tokens] masked out)
  2. Immune-25% (25% of sequences get a random distractor chunk masked out)
  3. Immune-20% + CrossDoc-Distractor (uses real unrelated document chunks as distractors!)
"""

from __future__ import annotations

import random
import statistics
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from tests.study_frontier_novelties import (
    TOKENIZER_PATH,
    load_real_batches,
    make_mini_config,
    set_seed,
)
from tests.study_noise_immunity import eval_noise_suite


def train_immune(
    model: SeiritsuFractalLM,
    train_chunks: List[torch.Tensor],
    steps: int = 160,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    dtype: torch.dtype = torch.bfloat16,
    immune_prob: float = 0.0,
    use_crossdoc: bool = False,
) -> Tuple[float, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    model.train()
    n = len(train_chunks)
    t0 = time.perf_counter()
    total_tok = 0

    for step in range(steps):
        idx = [(step * batch_size + b) % n for b in range(batch_size)]
        batch = torch.stack([train_chunks[i] for i in idx], dim=0).clone()  # [B, T]
        targets = batch[:, 1:].clone()  # [B, T-1]

        if immune_prob > 0.0:
            bsz, seq_t = batch.shape
            for b in range(bsz):
                if random.random() < immune_prob:
                    # Inject a distractor span of length 16..48 in the middle [16 .. T-32]
                    span_len = random.choice([16, 24, 32, 48])
                    start = random.randint(16, max(16, seq_t - span_len - 24))
                    end = start + span_len
                    if use_crossdoc:
                        # Real unrelated document chunk (harder, realistic RAG/long-context noise!)
                        donor = train_chunks[(idx[b] + 37) % n]
                        batch[b, start:end] = donor[:span_len]
                    else:
                        # Mix of random tokens and unrelated doc chunks
                        if random.random() < 0.5:
                            batch[b, start:end] = torch.randint(100, 15000, (span_len,), device=batch.device)
                        else:
                            donor = train_chunks[(idx[b] + 53) % n]
                            batch[b, start:end] = donor[:span_len]
                    # Mask loss on the injected distractor span so model is ONLY rewarded for
                    # ignoring the distractor and predicting the clean suffix accurately!
                    targets[b, max(0, start - 1) : min(seq_t - 1, end)] = -100

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(batch, return_aux=False)["hidden_states"]
            logits = model.lm_head(h[:, :-1, :])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_tok += batch.numel()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed, total_tok / max(1e-6, elapsed)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" IMMUNE TRAINING STUDY (0 Extra Params, 0% Overhead) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_real_batches(tok, seq_len=128, n_train=240, n_val=48, device=dev)
    cfg = make_mini_config(tok.get_vocab_size())

    variants = [
        ("0. Standard (0% Immune)", dict(immune_prob=0.0, use_crossdoc=False)),
        ("1. Immune-15% (Mix)", dict(immune_prob=0.15, use_crossdoc=False)),
        ("2. Immune-25% (Mix)", dict(immune_prob=0.25, use_crossdoc=False)),
        ("3. Immune-20% (CrossDoc)", dict(immune_prob=0.20, use_crossdoc=True)),
    ]

    seeds = [123, 777]
    base_res = None

    for name, kwargs in variants:
        cleans, p25s, p50s, tpss = [], [], [], []
        for sd in seeds:
            set_seed(sd)
            m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
            _, tps = train_immune(m, train_chunks, steps=160, batch_size=8, dtype=dtype, **kwargs)
            cl, p25, p50 = eval_noise_suite(m, val_chunks, dtype=dtype)
            cleans.append(cl)
            p25s.append(p25)
            p50s.append(p50)
            tpss.append(tps)
        mc, m25, m50, mtps = statistics.mean(cleans), statistics.mean(p25s), statistics.mean(p50s), statistics.mean(tpss)
        if base_res is None:
            base_res = (mc, m25, m50)
        print(
            f"[{name:24s}] {mtps:5,.0f} tok/s | "
            f"Clean={mc:.4f} ({mc - base_res[0]:+.4f}) | "
            f"Poi25={m25:.4f} ({m25 - base_res[1]:+.4f}) | "
            f"Poi50={m50:.4f} ({m50 - base_res[2]:+.4f})"
        )
    print("==========================================================================")


if __name__ == "__main__":
    main()
