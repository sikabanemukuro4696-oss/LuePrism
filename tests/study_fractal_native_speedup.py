"""Equal Wall-Clock Time (20.0s) Study: Architecture-Native Training Acceleration for Fractal Seiritsu.

Tests whether training schedules specifically co-designed for `SeiritsuFractalLM` beat standard
full-depth full-lm_head training in **exact equal wall-clock time (20.0s each)** on RTX 5060 Ti
using real JP+EN+Code data (`data/fractal_seiritsu_curriculum_v1.jsonl`):

  0. BASELINE          : Full depth every step + full `lm_head` CE every step
  1. Depth-Climbing    : 0-50% time max_depth=2 -> 50-75% max_depth=3 -> 75-100% full depth
  2. LatentSuper (1:1) : Alternates 1 fast Latent-Only step (SKIPS `l1_decoder` & `lm_head`!
                         Trains L1_enc + Fractal Core via JEPA + L2->L1 Cosine Recon) and 1 full CE step
  3. LatentSuper (2:1) : 2 fast Latent-Only steps per 1 full CE step
  4. COMBO             : Depth-Climbing + LatentSuper (1:1)

All variants evaluated on identical clean Validation CE (PPL) after exact 20.0s of GPU time!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from tests.study_frontier_novelties import (
    TOKENIZER_PATH,
    eval_val_ce,
    load_real_batches,
    make_mini_config,
    set_seed,
)


def forward_latent_only_loss(
    model: SeiritsuFractalLM,
    input_ids: torch.Tensor,
    max_depth: int | None = None,
) -> torch.Tensor:
    """Ultra-fast Latent Super-Step: SKIPS `l1_decoder` AND 49K-vocab `lm_head` completely!

    Trains `embed_tokens`, `over_encoder`, `l1_encoder`, `l1_to_core_chunker`, `core_blocks`,
    `fractal_chunker`, `jepa_predictor`, and `l2_to_l1_recon` purely in latent space!
    """
    bsz, orig_t = input_ids.shape
    c = model.config.chunk_size
    limit = min(max_depth, model.config.max_fractal_levels) if max_depth is not None else model.config.max_fractal_levels

    pad = (c - (orig_t % c)) % c
    ids = F.pad(input_ids, (0, pad), value=0) if pad > 0 else input_ids
    m2 = ids.shape[1] // c

    x_emb = model.embed_tokens(ids)
    if model.over_encoder is not None:
        x_emb = x_emb + model.over_encoder(ids)

    h1_in = x_emb.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
    for blk in model.l1_encoder:
        h1_in, _ = blk(h1_in, past_kv=None)
    h1_enc_4d = h1_in.view(bsz, m2, c, model.config.d_l1)

    h2_in = model.l1_to_core_chunker(h1_enc_4d)
    fractal_levels: List[torch.Tensor] = []
    cur = h2_in
    for lv in range(1, limit):
        h_lv = cur + model.level_embed.weight[lv].view(1, 1, model.config.d_core)
        h_lv = model._run_core_at_level(h_lv, lv)
        fractal_levels.append(h_lv)
        if h_lv.shape[1] < c * 2 or lv == limit - 1:
            break
        h_up_src = model._apply_predictive_coding(h_lv, lv)
        p_lv = (c - (h_up_src.shape[1] % c)) % c
        h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
        cur = model.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, model.config.d_core))

    # 1. Multi-scale JEPA Next-Concept Prediction Loss (scale-invariant cosine!)
    jepa_loss = torch.zeros((), device=ids.device, dtype=torch.float32)
    n_jepa = 0
    for h_lv in fractal_levels:
        if h_lv.shape[1] >= 2:
            pred = model.jepa_predictor(h_lv[:, :-1, :]).float()
            tgt = h_lv[:, 1:, :].detach().float()
            jepa_loss = jepa_loss + (1.0 - F.cosine_similarity(pred, tgt, dim=-1, eps=1e-6)).mean()
            n_jepa += 1
    if n_jepa > 0:
        jepa_loss = jepa_loss / float(n_jepa)

    # 2. L2 -> L1 Cosine Reconstruction Loss (keeps L2 concepts faithfully anchored to L1 tokens!)
    rec_l1 = model.l2_to_l1_recon(fractal_levels[0]).view(bsz, m2, c, model.config.d_l1).float()
    rec_loss = (1.0 - F.cosine_similarity(rec_l1, h1_enc_4d.detach().float(), dim=-1, eps=1e-6)).mean()

    return jepa_loss + 0.5 * rec_loss


def run_equal_time_budget(
    name: str,
    model: SeiritsuFractalLM,
    train_chunks: List[torch.Tensor],
    val_chunks: List[torch.Tensor],
    budget_sec: float = 20.0,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    dtype: torch.dtype = torch.bfloat16,
    depth_climb: bool = False,
    latent_ratio: int = 0,  # e.g. 0=none, 1=1 latent per 1 full, 2=2 latent per 1 full
) -> Dict[str, float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    model.train()
    n = len(train_chunks)

    # Warmup 2 steps excluded from timer
    for w in range(2):
        batch = torch.stack([train_chunks[(w * batch_size + b) % n] for b in range(batch_size)], dim=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(batch, return_aux=False)["hidden_states"]
            logits = model.lm_head(h[:, :-1, :])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    # Reset model & optimizer for fair timed run
    return {}


def run_timed_experiment(
    cfg,
    train_chunks: List[torch.Tensor],
    val_chunks: List[torch.Tensor],
    dev: torch.device,
    dtype: torch.dtype,
    budget_sec: float = 20.0,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    depth_climb: bool = False,
    latent_ratio: int = 0,
    seed: int = 123,
) -> Dict[str, float]:
    set_seed(seed)
    model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    model.train()
    n = len(train_chunks)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step = 0
    full_steps = 0
    latent_steps = 0
    total_tok = 0

    cycle = latent_ratio + 1
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break
        frac = elapsed / budget_sec

        # Depth-Climbing schedule
        if depth_climb:
            if frac < 0.45:
                cur_depth = 2
            elif frac < 0.72:
                cur_depth = 3
            else:
                cur_depth = None
        else:
            cur_depth = None

        # Cosine cooldown in last 20% of wall-clock budget for fair convergence
        if frac > 0.80:
            cool = 0.5 * (1.0 + math.cos(math.pi * (frac - 0.80) / 0.20))
            cur_lr = lr * (0.1 + 0.9 * cool)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        idx = [(step * batch_size + b) % n for b in range(batch_size)]
        batch = torch.stack([train_chunks[i] for i in idx], dim=0)

        # Always finish last 15% with full CE steps so lm_head is cleanly synchronized!
        is_latent_step = (latent_ratio > 0) and (frac < 0.85) and ((step % cycle) != 0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            if is_latent_step:
                loss = forward_latent_only_loss(model, batch, max_depth=cur_depth)
                latent_steps += 1
            else:
                h = model.forward_fractal(batch, max_depth=cur_depth, return_aux=False)["hidden_states"]
                logits = model.lm_head(h[:, :-1, :])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
                full_steps += 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total_tok += batch.numel()
        step += 1

    torch.cuda.synchronize()
    real_sec = time.perf_counter() - t0
    val_ce, _ = eval_val_ce(model, val_chunks, dtype=dtype, poison_middle=False)
    return {
        "val_ce": val_ce,
        "ppl": math.exp(min(20.0, val_ce)),
        "steps": step,
        "full_steps": full_steps,
        "latent_steps": latent_steps,
        "tok_per_sec": total_tok / max(1e-6, real_sec),
        "elapsed": real_sec,
    }


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" EQUAL WALL-CLOCK TIME (20.0s) FRACTAL-NATIVE SPEEDUP STUDY on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    # Use larger train set (600 chunks = 76K tok) so 20s runs stay well below overfitting!
    train_chunks, val_chunks = load_real_batches(tok, seq_len=128, n_train=600, n_val=64, device=dev)
    cfg = make_mini_config(tok.get_vocab_size())
    print(f"Loaded {len(train_chunks)} train chunks, {len(val_chunks)} val chunks (seq_len=128)")

    # Quick GPU warmup so run #0 isn't penalized by CUDA kernel JIT
    _ = run_timed_experiment(cfg, train_chunks, val_chunks, dev, dtype, budget_sec=2.0, seed=0)

    variants = [
        ("0. BASELINE (Full every step)", dict(depth_climb=False, latent_ratio=0)),
        ("1. Depth-Climbing (D2->D3->D4)", dict(depth_climb=True, latent_ratio=0)),
        ("2. LatentSuper 1:1 (50% skip)", dict(depth_climb=False, latent_ratio=1)),
        ("3. LatentSuper 2:1 (67% skip)", dict(depth_climb=False, latent_ratio=2)),
        ("4. COMBO (DepthClimb + 1:1)", dict(depth_climb=True, latent_ratio=1)),
    ]

    base_ce = None
    for name, kwargs in variants:
        res = run_timed_experiment(cfg, train_chunks, val_chunks, dev, dtype, budget_sec=20.0, seed=123, **kwargs)
        if base_ce is None:
            base_ce = res["val_ce"]
        diff = res["val_ce"] - base_ce
        print(
            f"[{name:30s}] steps={res['steps']:3d} (full={res['full_steps']:3d}, lat={res['latent_steps']:3d}) | "
            f"{res['tok_per_sec']:6,.0f} tok/s | Val CE={res['val_ce']:.4f} ({diff:+.4f}) | PPL={res['ppl']:6.1f}"
        )
    print("==========================================================================")


if __name__ == "__main__":
    main()
