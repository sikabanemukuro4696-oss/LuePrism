"""Synaptic Generalization Score (接続強度・一般化スコア最適化ガイド) A/B Study on RTX 5060 Ti.

Computes a per-connection Signal-to-Noise Generalization Score `S_ij in [0, 1]` for every
synapse in `SeiritsuFractalLM` with ZERO extra forward passes:
    m = ema(g),  v = ema(g^2),  S_ij = m^2 / (v + eps)
  - S_ij -> 1.0 : Consistent gradient across batches = TRUE GENERALIZATION CIRCUIT (protect & amplify!)
  - S_ij -> 0.0 : Flipping noisy gradient = MEMORIZATION CIRCUIT (melt away via selective weight decay!)

Tests 4 variants on BOTH:
  1. Unseen 2-Hop Logic Deduction (512 zero-hint unseen tables, random = 12.5%)
  2. Real Language Modeling Held-Out Val CE (`corpus_2m_GOLD.txt`, exact 25.0s GPU budget)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


class SynapticGeneralizationGuide:
    """Tracks per-connection generalization score S = m^2 / (v + eps) & guides plasticity/decay."""

    def __init__(self, model: SeiritsuFractalLM, beta: float = 0.90) -> None:
        self.model = model
        self.beta = beta
        self.m: Dict[str, torch.Tensor] = {}
        self.v: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update_and_guide(
        self,
        selective_decay: float = 0.0,
        grad_boost: float = 0.0,
    ) -> float:
        """Updates S_ij and applies score-guided gradient boost & selective memorization decay."""
        mean_scores = []
        for name, p in self.model.named_parameters():
            if p.grad is None or p.ndim < 2:
                continue
            g = p.grad.float()
            if name not in self.m:
                self.m[name] = g.clone()
                self.v[name] = g * g
            else:
                self.m[name].mul_(self.beta).add_(g, alpha=1.0 - self.beta)
                self.v[name].mul_(self.beta).add_(g * g, alpha=1.0 - self.beta)

            # Per-synapse Generalization Score S_ij in [0, 1]
            s = (self.m[name] * self.m[name]) / (self.v[name] + 1e-10)
            s = s.clamp(0.0, 1.0)
            mean_scores.append(float(s.mean().item()))

            if grad_boost > 0.0:
                # Amplify consistent generalizing synapses, dampen noisy memorization synapses
                factor = (1.0 - 0.4 * grad_boost) + (1.4 * grad_boost) * s
                p.grad.mul_(factor.to(p.grad.dtype))

            if selective_decay > 0.0:
                # Protect high-S synapses (decay -> 0), aggressively melt low-S noisy synapses!
                p.mul_((1.0 - selective_decay * (1.0 - s)).to(p.dtype))

        return sum(mean_scores) / max(1, len(mean_scores))


# ==============================================================================
# Part 1: Real Language Modeling (Equal 25.0s GPU Budget on corpus_2m_GOLD.txt)
# ==============================================================================


def make_lm_cfg(vocab: int) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=12,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        deltanet_chunk_size=128,
        enable_parallel_l1=False,
    )


@torch.no_grad()
def eval_lm_val(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, dev: torch.device) -> float:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_sum = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
        ce_sum += float(F.cross_entropy(model.lm_head(hv).float().reshape(-1, vocab), xv.reshape(-1)).item())
    return ce_sum / n_b


def run_lm_benchmark(train_ids: List[int], val_ids: List[int], vocab: int, dev: torch.device) -> None:
    print("\n=== Part 1: Real Language Modeling (Exact 25.0s GPU Budget) ===")
    modes = [
        ("G0_Baseline_Muon", 0.0, 0.0),
        ("G1_Score_SelectiveDecay", 0.004, 0.0),
        ("G2_Score_GuidedGrad", 0.002, 0.6),
    ]
    for name, s_dec, g_boost in modes:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(make_lm_cfg(vocab)).to(dev, dtype=torch.bfloat16)
        opt = MuonAdamWHybrid(m, muon_lr=0.030, adamw_lr=1.2e-3, weight_decay=0.01, ns_steps=3)
        guide = SynapticGeneralizationGuide(m, beta=0.90)
        bsz, seq_len, budget_s = 4, 512, 25.0
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st = 0
        avg_s = 0.0
        while (time.perf_counter() - t0) < budget_s:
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
            if s_dec > 0.0 or g_boost > 0.0:
                avg_s = guide.update_and_guide(selective_decay=s_dec, grad_boost=g_boost)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            st += 1
        torch.cuda.synchronize()
        ce = eval_lm_val(m, val_ids, vocab, dev)
        print(f"  [{name:24s}] steps={st:3d} | Val_CE={ce:.4f} (PPL={math.exp(ce):5.1f}) | mean_S={avg_s:.3f}", flush=True)
        del m, opt, guide
        torch.cuda.empty_cache()


# ==============================================================================
# Part 2: Unseen 2-Hop Logic Generalization (with MinPair CLP!)
# ==============================================================================


def run_logic_benchmark(dev: torch.device) -> None:
    from tests.study_knack_grokking import VOCAB_SIZE, eval_zero_hint, make_batch, make_cfg

    print("\n=== Part 2: Unseen 2-Hop Logic Deduction (300 steps, 512 unseen tables, random=12.5%) ===")
    modes = [
        ("G0_MinPairCLP_Base", 0.0, 0.0),
        ("G1_CLP_SelectiveDecay", 0.004, 0.0),
        ("G2_CLP_GuidedGrad", 0.002, 0.6),
    ]
    for name, s_dec, g_boost in modes:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(make_cfg()).to(dev, dtype=torch.bfloat16)
        opt = MuonAdamWHybrid(m, muon_lr=0.025, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)
        guide = SynapticGeneralizationGuide(m, beta=0.90)
        m.train()
        avg_s = 0.0
        t0 = time.perf_counter()
        for step in range(300):
            x_o, x_cf = make_batch(48, 2000 + step, dev, hint_prob=0.0)
            opt.zero_grad(set_to_none=True)
            out_o = m.forward_fractal(x_o, return_aux=True)
            h_o = out_o["hidden_states"]
            lo = m.lm_head(h_o).float()
            out_cf = m.forward_fractal(x_cf, return_aux=True)
            h_cf = out_cf["hidden_states"]
            lcf = m.lm_head(h_cf).float()
            cf_sep = F.relu(F.cosine_similarity(h_o[:, -1, :].float(), h_cf[:, -1, :].float(), dim=-1) - 0.1).mean()
            loss = (
                F.cross_entropy(lo.reshape(-1, VOCAB_SIZE), x_o.reshape(-1))
                + 3.0 * F.cross_entropy(lo[:, -1, :], x_o[:, -1])
                + 3.0 * F.cross_entropy(lcf[:, -1, :], x_cf[:, -1])
                + 0.5 * cf_sep
                + 0.15 * out_o["jepa_loss"]
                + 0.05 * out_o["rec_loss"]
            )
            loss.backward()
            if s_dec > 0.0 or g_boost > 0.0:
                avg_s = guide.update_and_guide(selective_decay=s_dec, grad_boost=g_boost)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        ev = eval_zero_hint(m, dev)
        print(
            f"  [{name:24s}] Unseen_Acc={ev['unseen_acc']:5.1f}% | CF_Pair_Acc={ev['cf_pair_acc']:5.1f}% "
            f"| mean_S={avg_s:.3f} | time={time.perf_counter()-t0:4.1f}s",
            flush=True,
        )
        del m, opt, guide
        torch.cuda.empty_cache()


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Synaptic Generalization Score Study on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    run_lm_benchmark(ids[:split], ids[split:], tok.get_vocab_size(), dev)
    run_logic_benchmark(dev)


if __name__ == "__main__":
    main()
