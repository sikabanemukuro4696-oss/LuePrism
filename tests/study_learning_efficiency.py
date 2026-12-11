"""Equal-Wall-Clock (25.0s GPU Budget) Learning-Efficiency Breakthrough Study on RTX 5060 Ti.

Tests 3 learning-efficiency breakthroughs head-to-head against Baseline under the EXACT
same wall-clock training budget (`25.0s` each) on `corpus_2m_GOLD.txt`:
  - 0_Baseline_Scratch    : Train 12-layer SeiritsuFractalLM from scratch for 25.0s
  - 1_Progressive_Growth  : Train 6-layer model for 10.0s -> zero-disruption depth-stack
                            into 12-layer model -> train remaining 15.0s (total 25.0s!)
  - 2_Active_HardMining   : Score 2x candidate sequences cheaply, drop easiest 50%,
                            backprop ONLY on highest-learnability 50% for 25.0s
  - 3_SelfDistill_Apex    : Zero external teacher! Distill full Deep-Apex `hidden_states`
                            soft-logits into `Parallel-4 L1` + L2 in ONE pass for 25.0s

Reports honest held-out Val CE, Parallel-4 L1 Val CE, steps completed, and tokens/sec!
"""

from __future__ import annotations

import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.fractal_growth import grow_fractal_model
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


def make_cfg(vocab: int, n_core: int = 12) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=n_core,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
    )


@torch.no_grad()
def eval_model(
    model: SeiritsuFractalLM,
    val_ids: List[int],
    vocab: int,
    device: torch.device,
    seq_len: int = 512,
    bsz: int = 4,
    n_batches: int = 8,
) -> Dict[str, float]:
    model.eval()
    ce_sum = 0.0
    par_sum = 0.0
    for vi in range(n_batches):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)
        out = model.forward_fractal(xv, return_aux=True)
        logits = model.lm_head(out["hidden_states"]).float()
        ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab), xv.reshape(-1)).item())
        p_logits = model.lm_head(out["parallel_l1_hidden"]).float()
        par_sum += float(F.cross_entropy(p_logits.reshape(-1, vocab), xv.reshape(-1)).item())
    return {"val_ce": ce_sum / n_batches, "par_val_ce": par_sum / n_batches}


def get_batch(ids: List[int], step: int, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    off = (step * bsz * seq_len) % (len(ids) - bsz * seq_len - 1)
    return torch.tensor(ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)


def run_study() -> None:
    dev = torch.device("cuda")
    print(f"=== Equal-Time (25.0s) Learning Efficiency Breakthrough Study on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    budget_s = 25.0
    seq_len = 512
    bsz = 4
    results = []

    # ------------------------------------------------------------------
    # 0. Baseline: 12-layer from scratch for 25.0s
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    m0 = SeiritsuFractalLM(make_cfg(vocab, n_core=12)).to(dev, dtype=torch.bfloat16)
    opt0 = MuonAdamWHybrid(m0, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    m0.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps0 = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, steps0, bsz, seq_len, dev)
        opt0.zero_grad(set_to_none=True)
        out = m0.compute_training_loss(x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m0.parameters(), 1.0)
        opt0.step()
        steps0 += 1
    torch.cuda.synchronize()
    ev0 = eval_model(m0, val_ids, vocab, dev)
    results.append({"name": "0_Baseline_Scratch", "steps": steps0, **ev0})
    print(f"  [0_Baseline_Scratch    ] steps={steps0:3d} | Val_CE={ev0['val_ce']:.4f} | Par4_Val_CE={ev0['par_val_ce']:.4f}", flush=True)
    del m0, opt0
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 1. Progressive Fractal Growth: 6-layer (10s) -> grow -> 12-layer (15s)
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    m_small = SeiritsuFractalLM(make_cfg(vocab, n_core=6)).to(dev, dtype=torch.bfloat16)
    opt_s = MuonAdamWHybrid(m_small, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    m_small.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps_a = 0
    while (time.perf_counter() - t0) < 10.0:
        x = get_batch(train_ids, steps_a, bsz, seq_len, dev)
        opt_s.zero_grad(set_to_none=True)
        out = m_small.compute_training_loss(x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m_small.parameters(), 1.0)
        opt_s.step()
        steps_a += 1

    # Zero-disruption growth 6L -> 12L (timed inside the 25s budget!)
    m1 = grow_fractal_model(m_small, make_cfg(vocab, n_core=12), new_layer_resid_scale=0.05)
    del m_small, opt_s
    opt1 = MuonAdamWHybrid(m1, muon_lr=0.012, adamw_lr=2.5e-4, weight_decay=0.01)
    m1.train()
    steps_b = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, steps_a + steps_b, bsz, seq_len, dev)
        opt1.zero_grad(set_to_none=True)
        out = m1.compute_training_loss(x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
        opt1.step()
        steps_b += 1
    torch.cuda.synchronize()
    ev1 = eval_model(m1, val_ids, vocab, dev)
    results.append({"name": "1_Progressive_Growth", "steps": steps_a + steps_b, **ev1})
    print(f"  [1_Progressive_Growth  ] steps={steps_a}+{steps_b}={steps_a+steps_b:3d} | Val_CE={ev1['val_ce']:.4f} | Par4_Val_CE={ev1['par_val_ce']:.4f}", flush=True)
    del m1, opt1
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Active Document Hard-Mining: score 2x pool -> backprop hardest 50%
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    m2 = SeiritsuFractalLM(make_cfg(vocab, n_core=12)).to(dev, dtype=torch.bfloat16)
    opt2 = MuonAdamWHybrid(m2, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps2 = 0
    while (time.perf_counter() - t0) < budget_s:
        x_pool = get_batch(train_ids, steps2 * 2, bsz * 2, seq_len, dev)
        # Fast no-grad L1+L2 shallow probe (max_depth=2) to rank sequence difficulty!
        with torch.no_grad():
            h_fast = m2.forward_fractal(x_pool, max_depth=2, return_aux=False)["hidden_states"]
            # Subsample every 4th token for ultra-cheap sequence difficulty scoring
            l_sub = m2.lm_head(h_fast[:, ::4, :]).float()
            y_sub = x_pool[:, ::4]
            seq_scores = F.cross_entropy(l_sub.reshape(-1, vocab), y_sub.reshape(-1), reduction="none").view(bsz * 2, -1).mean(dim=1)
            hard_idx = torch.topk(seq_scores, k=bsz, largest=True).indices
        x_hard = x_pool[hard_idx]

        m2.train()
        opt2.zero_grad(set_to_none=True)
        out = m2.compute_training_loss(x_hard, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt2.step()
        steps2 += 1
    torch.cuda.synchronize()
    ev2 = eval_model(m2, val_ids, vocab, dev)
    results.append({"name": "2_Active_HardMining", "steps": steps2, **ev2})
    print(f"  [2_Active_HardMining   ] steps={steps2:3d} | Val_CE={ev2['val_ce']:.4f} | Par4_Val_CE={ev2['par_val_ce']:.4f}", flush=True)
    del m2, opt2
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Multi-Scale Self-Distillation (Deep-Apex L1 -> Parallel-4 L1 in ONE pass!)
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    m3 = SeiritsuFractalLM(make_cfg(vocab, n_core=12)).to(dev, dtype=torch.bfloat16)
    opt3 = MuonAdamWHybrid(m3, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    m3.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    steps3 = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, steps3, bsz, seq_len, dev)
        opt3.zero_grad(set_to_none=True)
        out_f = m3.forward_fractal(x, return_aux=True)
        h_full = out_f["hidden_states"]
        h_par = out_f["parallel_l1_hidden"]
        # Direct hidden-space cosine self-distillation (Deep-Apex full -> Parallel-4 L1, zero extra lm_head!)
        self_distill = 1.0 - F.cosine_similarity(h_par.float(), h_full.detach().float(), dim=-1).mean()
        logits_f = m3.lm_head(h_full).float()
        ce = F.cross_entropy(logits_f.reshape(-1, vocab), x.reshape(-1))
        logits_p = m3.lm_head(h_par).float()
        par_ce = F.cross_entropy(logits_p.reshape(-1, vocab), x.reshape(-1))
        loss = ce + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"] + 0.25 * par_ce + 0.5 * self_distill
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
        opt3.step()
        steps3 += 1
    torch.cuda.synchronize()
    ev3 = eval_model(m3, val_ids, vocab, dev)
    results.append({"name": "3_SelfDistill_Apex", "steps": steps3, **ev3})
    print(f"  [3_SelfDistill_Apex    ] steps={steps3:3d} | Val_CE={ev3['val_ce']:.4f} | Par4_Val_CE={ev3['par_val_ce']:.4f}", flush=True)
    del m3, opt3
    torch.cuda.empty_cache()

    best_ce = min(results, key=lambda r: r["val_ce"])
    best_par = min(results, key=lambda r: r["par_val_ce"])
    print("\n=== EQUAL-TIME (25.0s) BREAKTHROUGH SUMMARY ===")
    print(f"  Best Val CE        : {best_ce['name']} ({best_ce['val_ce']:.4f})")
    print(f"  Best Parallel-4 CE : {best_par['name']} ({best_par['par_val_ce']:.4f})")


if __name__ == "__main__":
    run_study()
