"""Wave 3 Equal-Wall-Clock (25.0s GPU Budget) Frontier Learning-Efficiency Hunt on RTX 5060 Ti.

Competes against our Wave 2 Champion (`C_ZLoss_HighMuonLR`, Val_CE ~5.23) under the
EXACT same 25.0s GPU budget on `corpus_2m_GOLD.txt`:
  - 0_Wave2_Champion       : Z-Loss + Muon(0.027) + AdamW(6e-4) (25.0s)
  - E_Full_Combo_All4      : Progressive Growth (6L->12L) + Short->Long (256->512) + Z-Loss + High LR
  - F_NanoGPT_EmbedBoost   : Decoupled High Embed/OverEnc LR (1.8e-3) + Muon(0.035) + Z-Loss (NanoGPT Speedrun trick!)
  - G_Stochastic_Depth     : Random 15% core-block drop during training (faster steps + regularization)
  - H_Ultimate_E_plus_F    : Full Combo (Progressive Growth + Short->Long + Z-Loss + Decoupled High Embed LR + Muon 0.035!)
"""

from __future__ import annotations

import random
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


def make_decoupled_muon(
    model: SeiritsuFractalLM,
    muon_lr: float,
    adamw_lr: float,
    embed_lr: float,
    weight_decay: float = 0.01,
) -> MuonAdamWHybrid:
    """MuonAdamWHybrid with decoupled higher LR for `embed_tokens` & `over_encoder` (NanoGPT Speedrun law)."""
    opt = MuonAdamWHybrid(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=weight_decay)
    embed_ids = {id(model.embed_tokens.weight)}
    if model.over_encoder is not None:
        for p in model.over_encoder.parameters():
            embed_ids.add(id(p))
    # Split AdamW group into embed_group (high LR) and norm/bias group (standard LR)
    new_groups = []
    for pg in opt.param_groups:
        if pg["use_muon"]:
            new_groups.append(pg)
        else:
            e_params = [p for p in pg["params"] if id(p) in embed_ids]
            o_params = [p for p in pg["params"] if id(p) not in embed_ids]
            if o_params:
                g_o = dict(pg)
                g_o["params"] = o_params
                new_groups.append(g_o)
            if e_params:
                g_e = dict(pg)
                g_e["params"] = e_params
                g_e["lr"] = embed_lr
                g_e["weight_decay"] = 0.0
                new_groups.append(g_e)
    opt.param_groups = new_groups
    return opt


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


def fast_zloss_step(model: SeiritsuFractalLM, x: torch.Tensor, vocab: int) -> torch.Tensor:
    out_f = model.forward_fractal(x, return_aux=True)
    logits = model.lm_head(out_f["hidden_states"]).float()
    ce = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1))
    z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
    return ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]


def run_wave3() -> None:
    dev = torch.device("cuda")
    print(f"=== Wave 3 Equal-Time (25.0s) Frontier Efficiency Hunt on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()
    budget_s = 25.0
    results: List[Dict[str, float]] = []

    # 0. Wave 2 Champion (Z-Loss + Muon 0.027 + AdamW 6e-4)
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab, 12)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.027, adamw_lr=6e-4, weight_decay=0.01)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        fast_zloss_step(m, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()
    ce0 = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "0_Wave2_Champion", "steps": st, "val_ce": ce0})
    print(f"  [0_Wave2_Champion    ] steps={st:3d} | Val_CE={ce0:.4f}", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # E. Full Combo: Progressive Growth (6L@256 for 10s -> 12L@512 for 15s) + Z-Loss + High LR
    torch.manual_seed(42)
    ms = SeiritsuFractalLM(make_cfg(vocab, 6)).to(dev, dtype=torch.bfloat16)
    opts = MuonAdamWHybrid(ms, muon_lr=0.027, adamw_lr=6e-4, weight_decay=0.01)
    ms.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st_a = 0
    while (time.perf_counter() - t0) < 10.0:
        x = get_batch(train_ids, st_a, 8, 256, dev)
        opts.zero_grad(set_to_none=True)
        fast_zloss_step(ms, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(ms.parameters(), 1.0)
        opts.step()
        st_a += 1
    m = grow_fractal_model(ms, make_cfg(vocab, 12), new_layer_resid_scale=0.05)
    del ms, opts
    opt = MuonAdamWHybrid(m, muon_lr=0.024, adamw_lr=5e-4, weight_decay=0.01)
    m.train()
    st_b = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st_a + st_b, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        fast_zloss_step(m, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st_b += 1
    torch.cuda.synchronize()
    ceE = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "E_Full_Combo_All4", "steps": st_a + st_b, "val_ce": ceE})
    print(f"  [E_Full_Combo_All4   ] steps={st_a}+{st_b}={st_a+st_b:3d} | Val_CE={ceE:.4f} (delta={ceE - ce0:+.4f})", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # F. NanoGPT Speedrun Decoupled High Embed LR (1.8e-3) + Muon (0.035) + Z-Loss
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab, 12)).to(dev, dtype=torch.bfloat16)
    opt = make_decoupled_muon(m, muon_lr=0.035, adamw_lr=6e-4, embed_lr=1.8e-3, weight_decay=0.01)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        fast_zloss_step(m, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()
    ceF = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "F_NanoGPT_EmbedBoost", "steps": st, "val_ce": ceF})
    print(f"  [F_NanoGPT_EmbedBoost] steps={st:3d} | Val_CE={ceF:.4f} (delta={ceF - ce0:+.4f})", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # G. Stochastic Depth (drop 2 random core blocks per step for faster steps)
    torch.manual_seed(42)
    rng_g = random.Random(42)
    m = SeiritsuFractalLM(make_cfg(vocab, 12)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.027, adamw_lr=6e-4, weight_decay=0.01)
    orig_blocks = list(m.core_blocks)
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        drop_set = set(rng_g.sample(range(12), 2))
        m.core_blocks = torch.nn.ModuleList([b for i, b in enumerate(orig_blocks) if i not in drop_set])
        x = get_batch(train_ids, st, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        fast_zloss_step(m, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    m.core_blocks = torch.nn.ModuleList(orig_blocks)
    torch.cuda.synchronize()
    ceG = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "G_Stochastic_Depth", "steps": st, "val_ce": ceG})
    print(f"  [G_Stochastic_Depth  ] steps={st:3d} | Val_CE={ceG:.4f} (delta={ceG - ce0:+.4f})", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    # H. ULTIMATE: E (Progressive Growth + Short->Long) + F (Decoupled High Embed LR 1.8e-3 + Muon 0.035 + Z-Loss)
    torch.manual_seed(42)
    ms = SeiritsuFractalLM(make_cfg(vocab, 6)).to(dev, dtype=torch.bfloat16)
    opts = make_decoupled_muon(ms, muon_lr=0.035, adamw_lr=6e-4, embed_lr=1.8e-3, weight_decay=0.01)
    ms.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st_a = 0
    while (time.perf_counter() - t0) < 10.0:
        x = get_batch(train_ids, st_a, 8, 256, dev)
        opts.zero_grad(set_to_none=True)
        fast_zloss_step(ms, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(ms.parameters(), 1.0)
        opts.step()
        st_a += 1
    m = grow_fractal_model(ms, make_cfg(vocab, 12), new_layer_resid_scale=0.05)
    del ms, opts
    opt = make_decoupled_muon(m, muon_lr=0.030, adamw_lr=5e-4, embed_lr=1.4e-3, weight_decay=0.01)
    m.train()
    st_b = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st_a + st_b, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        fast_zloss_step(m, x, vocab).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st_b += 1
    torch.cuda.synchronize()
    ceH = eval_val_ce(m, val_ids, vocab, dev)
    results.append({"name": "H_Ultimate_E_plus_F", "steps": st_a + st_b, "val_ce": ceH})
    print(f"  [H_Ultimate_E_plus_F ] steps={st_a}+{st_b}={st_a+st_b:3d} | Val_CE={ceH:.4f} (delta={ceH - ce0:+.4f})", flush=True)
    del m, opt
    torch.cuda.empty_cache()

    best = min(results, key=lambda r: r["val_ce"])
    print(f"\n=== WAVE 3 WINNER: {best['name']} (Val_CE={best['val_ce']:.4f}, delta vs Wave2={best['val_ce'] - ce0:+.4f}) ===")


if __name__ == "__main__":
    run_wave3()
