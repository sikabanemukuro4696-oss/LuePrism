"""Wave 2 Equal-Wall-Clock (25.0s GPU Budget) Learning-Efficiency Hunt on RTX 5060 Ti.

Tests 4 MORE high-leverage learning-efficiency ideas head-to-head against Baseline
under the EXACT same 25.0s GPU budget on `corpus_2m_GOLD.txt`:
  - 0_Baseline             : Standard 12-layer SeiritsuFractalLM (25.0s)
  - A_ShortToLong_Seq      : 10s at seq_len=256 (bsz=8, shallower D=4, faster steps!) -> 15s at seq_len=512 (bsz=4)
  - B_MTP2_MultiToken      : DeepSeek-V3 style MTP-2 next-2-token prediction head (shared lm_head)
  - C_ZLoss_HighMuonLR     : PaLM-2 Z-Loss (`1e-4 * logsumexp^2`) unlocking 1.7x higher Muon LR (`0.025`)
  - D_Weight_EMA           : Periodic Weight EMA (`decay=0.92`, every 4 steps) evaluated on EMA weights
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


def make_cfg(vocab: int) -> SeiritsuFractalConfig:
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
    )


@torch.no_grad()
def eval_val_ce(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, device: torch.device) -> float:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_sum = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)
        hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
        logits = model.lm_head(hv).float()
        ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab), xv.reshape(-1)).item())
    return ce_sum / n_b


def get_batch(ids: List[int], step: int, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    off = (step * bsz * seq_len) % (len(ids) - bsz * seq_len - 1)
    return torch.tensor(ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)


def run_wave2() -> None:
    dev = torch.device("cuda")
    print(f"=== Wave 2 Equal-Time (25.0s) Learning Efficiency Hunt on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()
    budget_s = 25.0
    results: List[Dict[str, float]] = []

    # 0. Baseline
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        out = m.compute_training_loss(x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()
    ce0 = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "0_Baseline", "steps": st, "val_ce": ce0})
    print(f"  [0_Baseline          ] steps={st:3d} | Val_CE={ce0:.4f}", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # A. Short-to-Long Progressive Context (10s @ T=256 bs=8 -> 15s @ T=512 bs=4)
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        if (time.perf_counter() - t0) < 10.0:
            x = get_batch(train_ids, st, 8, 256, dev)
        else:
            x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        out = m.compute_training_loss(x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()
    ceA = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "A_ShortToLong_Seq", "steps": st, "val_ce": ceA})
    print(f"  [A_ShortToLong_Seq   ] steps={st:3d} | Val_CE={ceA:.4f} (delta={ceA - ce0:+.4f})", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # B. DeepSeek-V3 style MTP-2 Multi-Token Prediction Head
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    mtp_proj = nn.Sequential(nn.RMSNorm(256), nn.Linear(256, 256, bias=False)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    opt_mtp = torch.optim.AdamW(mtp_proj.parameters(), lr=3e-4)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        opt_mtp.zero_grad(set_to_none=True)
        out_f = m.forward_fractal(x, return_aux=True)
        h = out_f["hidden_states"]
        logits1 = m.lm_head(h).float()
        ce1 = F.cross_entropy(logits1.reshape(-1, vocab), x.reshape(-1))
        # MTP-2: predict x[:, 1:] from h[:, :-1] + mtp_proj
        h2 = h[:, :-1, :] + mtp_proj(h[:, :-1, :])
        logits2 = m.lm_head(h2).float()
        ce2 = F.cross_entropy(logits2.reshape(-1, vocab), x[:, 1:].reshape(-1))
        loss = ce1 + 0.3 * ce2 + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(mtp_proj.parameters()), 1.0)
        opt.step()
        opt_mtp.step()
        st += 1
    torch.cuda.synchronize()
    ceB = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "B_MTP2_MultiToken", "steps": st, "val_ce": ceB})
    print(f"  [B_MTP2_MultiToken   ] steps={st:3d} | Val_CE={ceB:.4f} (delta={ceB - ce0:+.4f})", flush=True)
    del m, opt, mtp_proj, opt_mtp
    torch.cuda.empty_cache()

    # C. PaLM-2 Z-Loss + 1.8x Higher Muon LR (0.027)
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.027, adamw_lr=6e-4, weight_decay=0.01)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        out_f = m.forward_fractal(x, return_aux=True)
        logits = m.lm_head(out_f["hidden_states"]).float()
        ce = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1))
        z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
        loss = ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()
    ceC = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "C_ZLoss_HighMuonLR", "steps": st, "val_ce": ceC})
    print(f"  [C_ZLoss_HighMuonLR  ] steps={st:3d} | Val_CE={ceC:.4f} (delta={ceC - ce0:+.4f})", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # D. Periodic Weight EMA (decay=0.90 every 4 steps)
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    ema_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    opt = MuonAdamWHybrid(m, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        out = m.compute_training_loss(x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.25)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
        if st % 4 == 0:
            with torch.no_grad():
                for k, v in m.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(0.85).add_(v.detach(), alpha=0.15)
                    else:
                        ema_sd[k].copy_(v)
    torch.cuda.synchronize()
    m.load_state_dict(ema_sd)
    ceD = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "D_Weight_EMA", "steps": st, "val_ce": ceD})
    print(f"  [D_Weight_EMA        ] steps={st:3d} | Val_CE={ceD:.4f} (delta={ceD - ce0:+.4f})", flush=True)
    del m, opt, ema_sd
    torch.cuda.empty_cache()

    best = min(results, key=lambda r: r["val_ce"])
    print(f"\n=== WAVE 2 WINNER: {best['name']} (Val_CE={best['val_ce']:.4f}, delta={best['val_ce'] - ce0:+.4f}) ===")


if __name__ == "__main__":
    run_wave2()
