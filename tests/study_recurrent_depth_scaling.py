"""Train-Time Random Recurrent Depth (Huginn-Style) -> Zero-Weight-Change Test-Time Scaling on RTX 5060 Ti.

Trains ONE `SeiritsuFractalLM` with:
  - Input-injected recurrent upper core (L3..Apex): `h^{(k+1)} = core_norm(h^{(k)} + gate * core(h^{(k)} + h_in))`
  - Random recurrence depth `K ~ Uniform({1, 2, 3})` sampled per training step!
Then FREEZES 100% of weights (0 bytes changed!) and evaluates held-out unseen `Val_CE`
& `PPL` at test-time `K = 1, 2, 3, 4, 6` to prove monotonic Zero-Weight-Change intelligence scaling!
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


class RecurrentDepthFractalLM(SeiritsuFractalLM):
    """SeiritsuFractalLM with Huginn-style Input-Injected Recurrent Depth on L3..Apex."""

    def __init__(self, config: SeiritsuFractalConfig) -> None:
        super().__init__(config)
        self.rec_k = 1
        self.rec_in_gate = nn.Parameter(torch.full((config.d_core,), 0.50))
        self.rec_step_gate = nn.Parameter(torch.full((config.d_core,), 0.35))

    def _run_core_at_level(self, h: torch.Tensor, lv: int) -> torch.Tensor:
        n = len(self.core_blocks)
        half = max(1, n // 2)
        if lv == 1:
            for blk in self.core_blocks[:half]:
                h = blk(h)
            return self.core_norm(h)

        # L2/L3..Apex: Input-injected recurrent core (`K = self.rec_k` passes!)
        h_in = h
        cur = h
        for _ in range(max(1, self.rec_k)):
            x_k = cur + self.rec_in_gate.view(1, 1, -1) * h_in
            for blk in self.core_blocks:
                x_k = blk(x_k)
            cur = self.core_norm(cur + self.rec_step_gate.view(1, 1, -1) * x_k)
        return cur


def make_cfg(vocab: int) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=8,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        deltanet_chunk_size=128,
        enable_parallel_l1=False,
    )


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Recurrent-Depth Fractal Seiritsu (Huginn-Style) on {torch.cuda.get_device_name(0)} ===")

    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    torch.manual_seed(42)
    rng = random.Random(42)
    m = RecurrentDepthFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.030, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)

    bsz, seq_len = 4, 512
    m.train()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < 30.0:
        # Sample random recurrence depth K in {1, 2, 3} every step!
        m.rec_k = rng.choice([1, 2, 3])
        off = (st * bsz * seq_len) % (len(train_ids) - bsz * seq_len - 1)
        x = torch.tensor(train_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        opt.zero_grad(set_to_none=True)
        out_f = m.forward_fractal(x, return_aux=True)
        logits = m.lm_head(out_f["hidden_states"])
        loss = (
            F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1)).float()
            + 1e-4 * (torch.logsumexp(logits, dim=-1).float() ** 2).mean()
            + 0.2 * out_f["jepa_loss"]
            + 0.1 * out_f["rec_loss"]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1

    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    print(f"  Trained with random K in {{1,2,3}} for {st} steps (30s) -> FROZE 100% of weights!\n")

    val_batches = [
        torch.tensor(val_ids[(vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1) : (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1) + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        for vi in range(8)
    ]

    print("=== Zero-Weight-Change Test-Time Depth Scaling (K = 1 -> 2 -> 3 -> 4 -> 6) ===")
    base_ce = None
    with torch.no_grad():
        for k_eval in (1, 2, 3, 4, 6):
            m.rec_k = k_eval
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            ce_sum = 0.0
            for xv in val_batches:
                hv = m.forward_fractal(xv, return_aux=False)["hidden_states"]
                ce_sum += float(F.cross_entropy(m.lm_head(hv).float().reshape(-1, vocab), xv.reshape(-1)).item())
            torch.cuda.synchronize()
            ms = (time.perf_counter() - te0) * 1000.0 / len(val_batches)
            ce = ce_sum / len(val_batches)
            if base_ce is None:
                base_ce = ce
            print(
                f"  [Test-Time K={k_eval} ({k_eval*8:2d} eff. core layers)] "
                f"Val_CE={ce:.4f} (delta={ce - base_ce:+.4f}) | PPL={math.exp(ce):6.2f} | {ms:6.1f} ms/batch",
                flush=True,
            )


if __name__ == "__main__":
    main()
