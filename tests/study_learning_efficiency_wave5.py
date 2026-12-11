"""Wave 5 Equal-Wall-Clock (25.0s GPU Budget) Deep Efficiency Hunt on RTX 5060 Ti.

Challenges Wave 4 Champion (`J_SoftCap_UltraLR`, Val_CE = 4.4808 / PPL = 88.3) under
the EXACT same 25.0s GPU budget on `corpus_2m_GOLD.txt`:
  - 0_Wave4_Champion     : 2-stage (6L@256->12L@512) + SoftCap 30 + embed_lr=3e-3 + Muon=0.045
  - M_3Stage_PyramidRamp : 3-stage Fractal Ramp (4L@128 bs=16 [6s] -> 8L@256 bs=8 [8s] -> 12L@512 bs=4 [11s])
  - N_Smooth_Focal_CE    : Smooth Focal CE (`(1 - p_t)^0.35 * CE`) — continuous zero-cost RHO-1!
  - O_Fast_Muon_NS3      : 3-step Newton-Schulz Muon (`ns_steps=3` vs `5`, faster optimizer step!)
  - P_Wave5_Combo        : 3-Stage Pyramid Ramp + SoftCap UltraLR + Fast Muon NS3 + 1-sqrt Cooldown!
"""

from __future__ import annotations

import math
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
    ns_steps: int = 5,
    weight_decay: float = 0.01,
) -> MuonAdamWHybrid:
    opt = MuonAdamWHybrid(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=weight_decay, ns_steps=ns_steps)
    embed_ids = {id(model.embed_tokens.weight)}
    if model.over_encoder is not None:
        for p in model.over_encoder.parameters():
            embed_ids.add(id(p))
    new_groups = []
    for pg in opt.param_groups:
        if pg["use_muon"]:
            pg["base_lr"] = muon_lr
            new_groups.append(pg)
        else:
            e_params = [p for p in pg["params"] if id(p) in embed_ids]
            o_params = [p for p in pg["params"] if id(p) not in embed_ids]
            if o_params:
                g_o = dict(pg)
                g_o["params"] = o_params
                g_o["base_lr"] = adamw_lr
                new_groups.append(g_o)
            if e_params:
                g_e = dict(pg)
                g_e["params"] = e_params
                g_e["lr"] = embed_lr
                g_e["base_lr"] = embed_lr
                g_e["weight_decay"] = 0.0
                new_groups.append(g_e)
    opt.param_groups = new_groups
    return opt


@torch.no_grad()
def eval_val_ce(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, device: torch.device, softcap: float = 30.0) -> float:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_sum = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)
        hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
        logits = model.lm_head(hv).float()
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab), xv.reshape(-1)).item())
    return ce_sum / n_b


def get_batch(ids: List[int], step: int, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    off = (step * bsz * seq_len) % (len(ids) - bsz * seq_len - 1)
    return torch.tensor(ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)


def compute_loss_w5(
    model: SeiritsuFractalLM,
    x: torch.Tensor,
    vocab: int,
    softcap: float = 30.0,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    out_f = model.forward_fractal(x, return_aux=True)
    logits = model.lm_head(out_f["hidden_states"]).float()
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    if focal_gamma > 0.0:
        ce_vec = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1), reduction="none")
        pt = torch.exp(-ce_vec.detach()).clamp(0.0, 1.0)
        w = ((1.0 - pt) ** focal_gamma)
        ce = (ce_vec * (w / w.mean().clamp(min=1e-4))).mean()
    else:
        ce = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1))
    z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
    return ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]


def run_2stage(
    name: str,
    train_ids: List[int],
    val_ids: List[int],
    vocab: int,
    dev: torch.device,
    ns_steps: int = 5,
    focal_gamma: float = 0.0,
    budget_s: float = 25.0,
) -> Dict[str, float]:
    torch.manual_seed(42)
    ms = SeiritsuFractalLM(make_cfg(vocab, 6)).to(dev, dtype=torch.bfloat16)
    opts = make_decoupled_muon(ms, muon_lr=0.045, adamw_lr=6e-4, embed_lr=3.0e-3, ns_steps=ns_steps)
    ms.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st_a = 0
    while (time.perf_counter() - t0) < 10.0:
        x = get_batch(train_ids, st_a, 8, 256, dev)
        opts.zero_grad(set_to_none=True)
        compute_loss_w5(ms, x, vocab, 30.0, focal_gamma).backward()
        torch.nn.utils.clip_grad_norm_(ms.parameters(), 1.0)
        opts.step()
        st_a += 1

    m = grow_fractal_model(ms, make_cfg(vocab, 12), new_layer_resid_scale=0.05)
    del ms, opts
    opt = make_decoupled_muon(m, muon_lr=0.038, adamw_lr=5e-4, embed_lr=2.4e-3, ns_steps=ns_steps)
    m.train()
    st_b = 0
    while (time.perf_counter() - t0) < budget_s:
        x = get_batch(train_ids, st_a + st_b, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        compute_loss_w5(m, x, vocab, 30.0, focal_gamma).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st_b += 1

    torch.cuda.synchronize()
    ce = eval_val_ce(m, val_ids, vocab, dev, 30.0)
    ppl = math.exp(ce)
    del m, opt
    torch.cuda.empty_cache()
    print(f"  [{name:22s}] steps={st_a}+{st_b}={st_a+st_b:3d} | Val_CE={ce:.4f} | PPL={ppl:6.1f}", flush=True)
    return {"name": name, "steps": st_a + st_b, "val_ce": ce, "ppl": ppl}


def run_3stage(
    name: str,
    train_ids: List[int],
    val_ids: List[int],
    vocab: int,
    dev: torch.device,
    ns_steps: int = 5,
    use_cooldown: bool = False,
    budget_s: float = 25.0,
) -> Dict[str, float]:
    """3-Stage Fractal Pyramid Ramp: 4L@128 (bs=16, 6s) -> 8L@256 (bs=8, 8s) -> 12L@512 (bs=4, 11s)."""
    torch.manual_seed(42)
    stages = [
        (4, 16, 128, 6.0, 0.048, 3.2e-3),
        (8, 8, 256, 14.0, 0.042, 2.6e-3),
        (12, 4, 512, budget_s, 0.036, 2.0e-3),
    ]
    model = None
    total_steps = 0
    step_counts = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for s_idx, (n_layers, bsz, seq_len, end_t, m_lr, e_lr) in enumerate(stages):
        if model is None:
            model = SeiritsuFractalLM(make_cfg(vocab, n_layers)).to(dev, dtype=torch.bfloat16)
        else:
            prev = model
            model = grow_fractal_model(prev, make_cfg(vocab, n_layers), new_layer_resid_scale=0.05)
            del prev
        opt = make_decoupled_muon(model, muon_lr=m_lr, adamw_lr=5e-4, embed_lr=e_lr, ns_steps=ns_steps)
        model.train()
        st = 0
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= end_t:
                break
            if use_cooldown and s_idx == 2 and elapsed >= budget_s * 0.80:
                prog = min(1.0, (elapsed - budget_s * 0.80) / (budget_s * 0.20))
                sc = max(0.10, 1.0 - math.sqrt(prog) * 0.90)
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * sc
            x = get_batch(train_ids, total_steps, bsz, seq_len, dev)
            opt.zero_grad(set_to_none=True)
            compute_loss_w5(model, x, vocab, 30.0, 0.0).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            st += 1
            total_steps += 1
        step_counts.append(st)
        del opt

    torch.cuda.synchronize()
    ce = eval_val_ce(model, val_ids, vocab, dev, 30.0)
    ppl = math.exp(ce)
    del model
    torch.cuda.empty_cache()
    sc_str = "+".join(str(s) for s in step_counts)
    print(f"  [{name:22s}] steps={sc_str}={total_steps:3d} | Val_CE={ce:.4f} | PPL={ppl:6.1f}", flush=True)
    return {"name": name, "steps": total_steps, "val_ce": ce, "ppl": ppl}


def main() -> None:
    dev = torch.device("cuda")
    print(f"=== Wave 5 Equal-Time (25.0s) Deep Efficiency Hunt on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    r0 = run_2stage("0_Wave4_Champion", train_ids, val_ids, vocab, dev, ns_steps=5, focal_gamma=0.0)
    rM = run_3stage("M_3Stage_PyramidRamp", train_ids, val_ids, vocab, dev, ns_steps=5, use_cooldown=False)
    rN = run_2stage("N_Smooth_Focal_CE", train_ids, val_ids, vocab, dev, ns_steps=5, focal_gamma=0.35)
    rO = run_2stage("O_Fast_Muon_NS3", train_ids, val_ids, vocab, dev, ns_steps=3, focal_gamma=0.0)
    rP = run_3stage("P_Wave5_Combo", train_ids, val_ids, vocab, dev, ns_steps=3, use_cooldown=True)

    results = [r0, rM, rN, rO, rP]
    best = min(results, key=lambda r: r["val_ce"])
    print(f"\n=== WAVE 5 WINNER: {best['name']} (Val_CE={best['val_ce']:.4f}, PPL={best['ppl']:.1f}, delta vs Wave4={best['val_ce'] - r0['val_ce']:+.4f}) ===")


if __name__ == "__main__":
    main()
