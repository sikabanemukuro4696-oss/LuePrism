"""Knack-Grasping (コツ掴み / Grokking Accelerator) 5-Way A/B Study on RTX 5060 Ti.

Tests 3 cognitive/mechanistic "knack discovery" accelerators on the EXACT 2-Hop Unseen
Relational Pointer-Chasing task (100% unseen random permutations; random chance = 12.5%;
ALL variants evaluated with ZERO hints at test time!):

  - 0_Standard_NTP     : Standard NTP pretraining (baseline)
  - K1_Grokfast_EMA    : Low-frequency "knack gradient" amplification (`g = g + 2.0 * g_ema`)
  - K2_Scaffold_Anneal : Human "Training-Wheels -> Removal" curriculum (steps 0..90 show
                         intermediate pointer key `K_sel`, steps 90..210 anneal p_hint 1->0,
                         steps 210..300 & ALL eval = ZERO hints!)
  - K3_MinPair_CLP     : Minimum-Pair Counterfactual twin `(x, x_cf)` with flipped OP + hidden separation
  - K4_ALL_Knack_Combo : K1 + K2 + K3 ALL COMBINED!
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


VOCAB_SIZE = 32
OP_PTR, OP_ALT = 16, 17
TOK_MAP, TOK_PTR, TOK_ALT, TOK_OP, TOK_Q, TOK_HINT = 18, 19, 20, 21, 22, 23


def build_seq(
    keys: List[int],
    vals: List[int],
    ptr_idx: int,
    alt_idx: int,
    op: int,
    fillers: List[int],
    show_hint: bool = False,
) -> List[int]:
    seq = [0] * 32
    for i in range(4):
        seq[i * 4 + 0] = TOK_MAP
        seq[i * 4 + 1] = keys[i]
        seq[i * 4 + 2] = vals[i]
        seq[i * 4 + 3] = fillers[i]
    seq[16], seq[17], seq[18], seq[19] = TOK_PTR, keys[ptr_idx], TOK_ALT, keys[alt_idx]
    seq[20], seq[21], seq[22], seq[23] = TOK_OP, op, fillers[4], fillers[5]
    seq[24], seq[25], seq[26], seq[27] = fillers[6], fillers[7], fillers[8], fillers[9]
    chosen_idx = ptr_idx if op == OP_PTR else alt_idx
    if show_hint:
        # Training wheel: reveal intermediate hop `keys[chosen_idx]` at pos 29!
        seq[28], seq[29], seq[30], seq[31] = TOK_HINT, keys[chosen_idx], TOK_Q, vals[chosen_idx]
    else:
        # Zero-hint pure latent 2-hop deduction!
        seq[28], seq[29], seq[30], seq[31] = fillers[10], fillers[11], TOK_Q, vals[chosen_idx]
    return seq


def make_batch(
    bsz: int,
    seed: int,
    device: torch.device,
    hint_prob: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    origs, cfs = [], []
    for b in range(bsz):
        keys = (torch.randperm(8, generator=g)[:4] + 8).tolist()
        vals = torch.randperm(8, generator=g)[:4].tolist()
        p_pair = torch.randperm(4, generator=g)[:2].tolist()
        ptr_idx, alt_idx = p_pair[0], p_pair[1]
        op = OP_PTR if int(torch.randint(0, 2, (1,), generator=g).item()) == 0 else OP_ALT
        fillers = torch.randint(24, VOCAB_SIZE, (12,), generator=g).tolist()
        do_hint = (hint_prob > 0.0) and (float(torch.rand(1, generator=g).item()) < hint_prob)

        s_o = build_seq(keys, vals, ptr_idx, alt_idx, op, fillers, show_hint=do_hint)
        cf_op = OP_ALT if op == OP_PTR else OP_PTR
        s_cf = build_seq(keys, vals, ptr_idx, alt_idx, cf_op, fillers, show_hint=do_hint)
        origs.append(s_o)
        cfs.append(s_cf)
    return (
        torch.tensor(origs, dtype=torch.long, device=device),
        torch.tensor(cfs, dtype=torch.long, device=device),
    )


def make_cfg() -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=VOCAB_SIZE,
        over_encoding_buckets=512,
        over_encoding_dim=32,
        d_l1=128,
        d_core=192,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=6,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        enable_parallel_l1=False,
    )


@torch.no_grad()
def eval_zero_hint(model: SeiritsuFractalLM, dev: torch.device) -> Dict[str, float]:
    """100% ZERO-HINT evaluation on 512 unseen random 2-hop tables!"""
    model.eval()
    ok = cf_ok = tot = 0
    for bi in range(8):
        x_o, x_cf = make_batch(64, 95000 + bi, dev, hint_prob=0.0)
        p_o = model.lm_head(model.forward_fractal(x_o, return_aux=False)["hidden_states"][:, -1, :]).argmax(dim=-1)
        p_cf = model.lm_head(model.forward_fractal(x_cf, return_aux=False)["hidden_states"][:, -1, :]).argmax(dim=-1)
        m_o = (p_o == x_o[:, -1])
        m_cf = (p_cf == x_cf[:, -1])
        ok += int(m_o.sum().item())
        cf_ok += int((m_o & m_cf).sum().item())
        tot += x_o.shape[0]
    return {"unseen_acc": 100.0 * ok / tot, "cf_pair_acc": 100.0 * cf_ok / tot}


def apply_grokfast_ema(
    model: SeiritsuFractalLM,
    grad_ema: Dict[str, torch.Tensor],
    alpha: float = 0.92,
    lamb: float = 2.0,
) -> None:
    """Lee et al. (2024) Grokfast-EMA: amplifies low-frequency 'knack' gradient components!"""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad
            if name not in grad_ema:
                grad_ema[name] = g.detach().clone()
            else:
                grad_ema[name].mul_(alpha).add_(g.detach(), alpha=1.0 - alpha)
            p.grad = g + lamb * grad_ema[name]


def run_knack_variant(
    name: str,
    use_grokfast: bool,
    use_scaffold: bool,
    use_clp: bool,
    dev: torch.device,
    steps: int = 300,
) -> Dict[str, float]:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg()).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.025, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)
    grad_ema: Dict[str, torch.Tensor] = {}

    bsz = 48
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()

    for step in range(steps):
        if use_scaffold:
            if step < 90:
                h_prob = 1.0
            elif step < 210:
                h_prob = 1.0 - float(step - 90) / 120.0
            else:
                h_prob = 0.0
        else:
            h_prob = 0.0

        x_o, x_cf = make_batch(bsz, 2000 + step, dev, hint_prob=h_prob)
        opt.zero_grad(set_to_none=True)

        out_o = m.forward_fractal(x_o, return_aux=True)
        h_o = out_o["hidden_states"]
        logits_o = m.lm_head(h_o).float()
        loss = (
            F.cross_entropy(logits_o.reshape(-1, VOCAB_SIZE), x_o.reshape(-1))
            + 3.0 * F.cross_entropy(logits_o[:, -1, :], x_o[:, -1])
            + 0.15 * out_o["jepa_loss"]
            + 0.05 * out_o["rec_loss"]
        )
        if use_clp:
            out_cf = m.forward_fractal(x_cf, return_aux=True)
            h_cf = out_cf["hidden_states"]
            logits_cf = m.lm_head(h_cf).float()
            cos_sim = F.cosine_similarity(h_o[:, -1, :].float(), h_cf[:, -1, :].float(), dim=-1)
            cf_sep = F.relu(cos_sim - 0.1).mean()
            loss = loss + 3.0 * F.cross_entropy(logits_cf[:, -1, :], x_cf[:, -1]) + 0.5 * cf_sep

        loss.backward()
        if use_grokfast:
            apply_grokfast_ema(m, grad_ema, alpha=0.92, lamb=2.0)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ev = eval_zero_hint(m, dev)
    del m, opt, grad_ema
    torch.cuda.empty_cache()
    print(
        f"  [{name:22s}] ZERO-HINT Unseen_Acc={ev['unseen_acc']:5.1f}% | CF_Pair_Acc={ev['cf_pair_acc']:5.1f}% | time={dt:5.1f}s",
        flush=True,
    )
    return {"name": name, "time_s": dt, **ev}


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Knack-Grasping (コツ掴み) 5-Way Accelerator Study on {torch.cuda.get_device_name(0)} ===")
    print("  All variants evaluated with 100% ZERO HINTS on 512 unseen 2-hop pointer tables (random = 12.5%)\n")

    variants = [
        ("0_Standard_NTP", False, False, False),
        ("K1_Grokfast_EMA", True, False, False),
        ("K2_Scaffold_Anneal", False, True, False),
        ("K3_MinPair_CLP", False, False, True),
        ("K4_ALL_Knack_Combo", True, True, True),
    ]
    res = [run_knack_variant(n, gf, sc, clp, dev, steps=300) for n, gf, sc, clp in variants]
    best = max(res, key=lambda r: r["unseen_acc"])
    best_cf = max(res, key=lambda r: r["cf_pair_acc"])
    print("\n=== KNACK ACCELERATOR SUMMARY ===")
    print(f"  Best Zero-Hint Unseen Acc : {best['name']} ({best['unseen_acc']:.1f}%)")
    print(f"  Best Zero-Hint CF Pair Acc: {best_cf['name']} ({best_cf['cf_pair_acc']:.1f}%)")


if __name__ == "__main__":
    main()
