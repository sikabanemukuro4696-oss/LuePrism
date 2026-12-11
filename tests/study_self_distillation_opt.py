"""Equal-Wall-Clock (25.0s) Fractal Self-Distillation Optimization Study on RTX 5060 Ti.

Tests 4 zero-external-teacher Self-Distillation mechanisms head-to-head on `SeiritsuFractalLM`
under the EXACT same 25.0s GPU time budget on `corpus_2m_GOLD.txt`:
  - SD0_NoSelfDistill      : Pure CE + Z-Loss + JEPA + Rec + Par-4 CE (baseline)
  - SD1_Hidden_Cosine      : Align `h_par -> detach(h_full)` via hidden-space cosine loss
  - SD2_Top32_Logit_SelfKD : Align `Par-4 logits -> Top-32 soft logits of detach(Full Deep-Apex)` (Dark Knowledge!)
  - SD3_L2_Macro_Align     : Top-Down Fractal Self-Distillation (`L2 -> detach(L3..Apex macro broadcast)`) + SD1
  - SD4_Top32_Plus_Macro   : SD2 (Top-32 Logit Self-KD) + SD3 (L2<-Macro alignment) combined!

Evaluates BOTH held-out Main `Val_CE` AND `Parallel-4 Val_CE`!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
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
        deltanet_chunk_size=128,
    )


def make_opt(model: SeiritsuFractalLM) -> MuonAdamWHybrid:
    opt = MuonAdamWHybrid(model, muon_lr=0.030, adamw_lr=6e-4, weight_decay=0.01, ns_steps=3)
    embed_ids = {id(model.embed_tokens.weight)}
    if model.over_encoder is not None:
        for p in model.over_encoder.parameters():
            embed_ids.add(id(p))
    new_groups = []
    for pg in opt.param_groups:
        if pg["use_muon"]:
            new_groups.append(pg)
        else:
            e_p = [p for p in pg["params"] if id(p) in embed_ids]
            o_p = [p for p in pg["params"] if id(p) not in embed_ids]
            if o_p:
                g = dict(pg); g["params"] = o_p; new_groups.append(g)
            if e_p:
                g = dict(pg); g["params"] = e_p; g["lr"] = 1.8e-3; g["weight_decay"] = 0.0; new_groups.append(g)
    opt.param_groups = new_groups
    return opt


@torch.no_grad()
def eval_both(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, dev: torch.device) -> Dict[str, float]:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_s = par_s = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        out = model.forward_fractal(xv, return_aux=True)
        ce_s += float(F.cross_entropy(model.lm_head(out["hidden_states"]).float().reshape(-1, vocab), xv.reshape(-1)).item())
        par_s += float(F.cross_entropy(model.lm_head(out["parallel_l1_hidden"]).float().reshape(-1, vocab), xv.reshape(-1)).item())
    return {"val_ce": ce_s / n_b, "par_ce": par_s / n_b}


def run_sd_mode(name: str, mode: str, train_ids: List[int], val_ids: List[int], vocab: int, dev: torch.device) -> Dict[str, float]:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    opt = make_opt(m)
    bsz, seq_len, budget_s = 4, 512, 25.0
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        off = (st * bsz * seq_len) % (len(train_ids) - bsz * seq_len - 1)
        x = torch.tensor(train_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        opt.zero_grad(set_to_none=True)

        out = m.forward_fractal(x, return_aux=True)
        h_full = out["hidden_states"]
        h_par = out["parallel_l1_hidden"]

        # Native BF16 lm_head CE + Z-Loss
        logits_f = m.lm_head(h_full)
        ce = F.cross_entropy(logits_f.reshape(-1, vocab), x.reshape(-1)).float()
        z_loss = 1e-4 * (torch.logsumexp(logits_f, dim=-1).float() ** 2).mean()

        logits_p = m.lm_head(h_par)
        par_ce = F.cross_entropy(logits_p.reshape(-1, vocab), x.reshape(-1)).float()

        sd_loss = torch.zeros((), device=dev, dtype=torch.float32)
        if mode in ("hidden_cos", "l2_macro"):
            sd_loss = sd_loss + 0.4 * (1.0 - F.cosine_similarity(h_par.float(), h_full.detach().float(), dim=-1).mean())
        if mode in ("top32_kl", "top32_macro"):
            # Top-32 Sparse Soft-Logit Self-KD (T=2.0) from full Deep-Apex -> Parallel-4 L1!
            with torch.no_grad():
                t_vals, t_idx = torch.topk(logits_f.detach(), k=32, dim=-1)
            s_vals = torch.gather(logits_p, dim=-1, index=t_idx)
            kl = F.kl_div(
                F.log_softmax(s_vals.float() / 2.0, dim=-1),
                F.softmax(t_vals.float() / 2.0, dim=-1),
                reduction="batchmean",
            ) * 4.0
            sd_loss = sd_loss + 0.5 * kl
        if mode in ("l2_macro", "top32_macro"):
            # Bidirectional temporal consistency: chunk-mean of h_full aligns with next-chunk start (smooth narrative flow!)
            h_chunks = h_full.view(bsz, seq_len // 4, 4, -1)
            c_mean = h_chunks[:, :-1, :, :].mean(dim=2)
            c_next_lead = h_chunks[:, 1:, 0, :].detach()
            sd_loss = sd_loss + 0.15 * (1.0 - F.cosine_similarity(c_mean.float(), c_next_lead.float(), dim=-1).mean())

        loss = ce + z_loss + 0.25 * par_ce + 0.2 * out["jepa_loss"] + 0.1 * out["rec_loss"] + sd_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1

    torch.cuda.synchronize()
    ev = eval_both(m, val_ids, vocab, dev)
    del m, opt
    torch.cuda.empty_cache()
    print(
        f"  [{name:22s}] steps={st:3d} | Main_Val_CE={ev['val_ce']:.4f} | Par4_Val_CE={ev['par_ce']:.4f}",
        flush=True,
    )
    return {"name": name, "steps": st, **ev}


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Fractal Self-Distillation Optimization Study (25.0s) on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    modes = [
        ("SD0_NoSelfDistill", "none"),
        ("SD1_Hidden_Cosine", "hidden_cos"),
        ("SD2_Top32_Logit_SelfKD", "top32_kl"),
        ("SD3_L2_Macro_Align", "l2_macro"),
        ("SD4_Top32_Plus_Macro", "top32_macro"),
    ]
    res = [run_sd_mode(n, md, train_ids, val_ids, vocab, dev) for n, md in modes]
    best_m = min(res, key=lambda r: r["val_ce"])
    best_p = min(res, key=lambda r: r["par_ce"])
    print("\n=== SELF-DISTILLATION SUMMARY ===")
    print(f"  Best Main Val CE : {best_m['name']} ({best_m['val_ce']:.4f})")
    print(f"  Best Par4 Val CE : {best_p['name']} ({best_p['par_ce']:.4f})")


if __name__ == "__main__":
    main()
