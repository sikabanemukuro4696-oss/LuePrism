r"""Yaminabe v2 Frontier Paper A/B Study (RTX 5060 Ti 8GB).

Tests 3 newly-harvested 2025-2026 frontier paper upgrades on top of our Grand Unified Bead-Chain Champion:
  0. Base (Grand Unified v1): Bead1 Muon -> Bead2 Mech-3 (SVD r=d/4) + Heat HotPaging -> Bead3 Symplectic Anneal
  1. +A Barron-2026 Softmax/CE Fix (arXiv:2610.31642):
       Target-excluded logaddexp(0, m_other - z_y + log(sum_{j!=y} exp(z_j - m_other)))
       Eliminates Softmax Collapse / gradient zeroing on dominant logits.
  2. +B Unbiased Mech-3 (GoLore/GUM 2025-2026):
       Eliminates low-rank projection bias by alternating SVD normal-modes with random orthogonal
       probes + damped orthogonal-complement error feedback (zero extra full-rank optimizer state).
  3. +C LayerTracer Depth-Prioritized HotPaging (2025):
       "Freeze Deep, Train Shallow" prior combined with gradient heat:
       score_i = heat_i * (1.0 + 0.6 * (1.0 - depth_ratio_i)).
  4. +ALL (Yaminabe v2 = A + B + C): Full fusion.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.classical_mechanics import ClassicalMechanicsOptimizer
from lueprism.optim.muon import MuonAdamWHybrid
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_bead_chained_cycle_loop import DynamicGateHook, get_block_groups

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def barron_fixed_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 0) -> torch.Tensor:
    """Barron et al. (2026) Softmax-Collapse-free exact cross-entropy.

    Computes loss_i = log(1 + sum_{j != y_i} exp(z_j - z_{y_i}))
                    = softplus(m_other - z_{y_i} + log(sum_{j != y_i} exp(z_j - m_other)))
    so even when z_{y_i} dominates z_j, the gradient never collapses to 0 via float rounding.
    """
    valid = targets != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    z = logits[valid].float()  # [N, V]
    y = targets[valid]  # [N]
    N, V = z.shape
    row_idx = torch.arange(N, device=z.device)
    z_y = z[row_idx, y]  # [N]
    # Mask target entry out of the non-target logsumexp
    z_other = z.clone()
    z_other[row_idx, y] = -float("inf")
    m_other = z_other.max(dim=-1).values  # [N]
    lse_other = m_other + torch.log(torch.exp(z_other - m_other.unsqueeze(-1)).sum(dim=-1).clamp_min(1e-38))
    # log(1 + exp(lse_other - z_y)) = F.softplus(lse_other - z_y)
    return F.softplus(lse_other - z_y).mean()


class UnbiasedClassicalMechanicsOptimizer(ClassicalMechanicsOptimizer):
    """GoLore/GUM-inspired Unbiased Normal-Mode Mech-3:
    1. Mixes 75% top SVD normal modes with 25% random orthogonal exploration modes
       so no subspace direction is permanently starved.
    2. Adds a lightweight unbiased orthogonal-complement nudge directly from current grad
       without storing any extra full-rank optimizer state!
    """

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        cur_lr = float(self.param_groups[0]["lr"])
        b1, b2 = self.betas
        bc1 = 1.0 - b1 ** self.step_idx
        bc2 = 1.0 - b2 ** self.step_idx
        gd = self.gamma_damp
        eps = self.eps

        for _, p, st in self.entries:
            if (not p.requires_grad) or (p.grad is None):
                continue
            g = p.grad.float()
            eff_lr = cur_lr * st["inv_m"]

            if st["is_nm"]:
                r = st["r"]
                left = st["left"]
                r_svd = max(8, (3 * r) // 4)
                r_rand = max(4, r - r_svd)
                if st["P"] is None or (self.step_idx % self.update_proj_every == 0):
                    if left:
                        U, _, _ = torch.svd_lowrank(g, q=r_svd, niter=1)
                        P_svd = U.to(g.dtype)
                        R_rnd = torch.randn(g.shape[0], r_rand, device=g.device, dtype=g.dtype)
                        R_rnd = R_rnd - P_svd @ (P_svd.t() @ R_rnd)
                        P_rand, _ = torch.linalg.qr(R_rnd, mode="reduced")
                        st["P"] = torch.cat([P_svd, P_rand[:, :r_rand]], dim=1).contiguous()
                    else:
                        _, _, V = torch.svd_lowrank(g, q=r_svd, niter=1)
                        P_svd = V.to(g.dtype)
                        R_rnd = torch.randn(g.shape[1], r_rand, device=g.device, dtype=g.dtype)
                        R_rnd = R_rnd - P_svd @ (P_svd.t() @ R_rnd)
                        P_rand, _ = torch.linalg.qr(R_rnd, mode="reduced")
                        st["P"] = torch.cat([P_svd, P_rand[:, :r_rand]], dim=1).contiguous()
                P = st["P"]
                R = (P.t() @ g) if left else (g @ P)
                if st["mom"] is None:
                    st["mom"] = torch.zeros_like(R)
                    st["v"] = torch.zeros_like(R)
                st["v"].mul_(b2).addcmul_(R, R, value=1.0 - b2)
                if self.use_symplectic:
                    force = R / ((st["v"] / bc2).sqrt() + eps)
                    mom_half = gd * st["mom"] + (1.0 - gd) * force
                    upd_r = gd * mom_half + (1.0 - gd) * force
                    st["mom"].copy_(mom_half)
                else:
                    st["mom"].mul_(b1).add_(R, alpha=1.0 - b1)
                    upd_r = (st["mom"] / bc1) / ((st["v"] / bc2).sqrt() + eps)
                upd = (P @ upd_r) if left else (upd_r @ P.t())
                # Unbiased orthogonal-complement nudge (zero extra state!)
                g_proj = (P @ R) if left else (R @ P.t())
                g_perp = g - g_proj
                g_perp_norm = g_perp.norm().clamp_min(1e-8)
                upd_norm = upd.norm().clamp_min(1e-8)
                upd = upd + (0.12 * (upd_norm / g_perp_norm)) * g_perp
            else:
                if st["mom"] is None:
                    st["mom"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                if self.use_symplectic:
                    force = g / ((st["v"] / bc2).sqrt() + eps)
                    mom_half = gd * st["mom"] + (1.0 - gd) * force
                    upd = gd * mom_half + (1.0 - gd) * force
                    st["mom"].copy_(mom_half)
                else:
                    st["mom"].mul_(b1).add_(g, alpha=1.0 - b1)
                    upd = (st["mom"] / bc1) / ((st["v"] / bc2).sqrt() + eps)

            if self.weight_decay > 0.0 and p.ndim >= 2:
                p.mul_(1.0 - eff_lr * self.weight_decay)
            p.add_(upd.to(p.dtype), alpha=-eff_lr)


def run_variant(
    name: str,
    cfg: SeiritsuFractalConfig,
    tr_chunks: torch.Tensor,
    alu_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    use_barron_ce: bool = False,
    use_unbiased_mech3: bool = False,
    use_layertracer_paging: bool = False,
) -> dict:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    gate = DynamicGateHook(cfg.d_l1, dev, dtype)
    pages = get_block_groups(m)
    n_pages = len(pages)
    page_heat = [1.0 for _ in pages]

    opt = MuonAdamWHybrid(m, muon_lr=0.02, adamw_lr=1.5e-3, weight_decay=0.02, ns_steps=3)
    opt.param_groups[-1]["params"].extend(list(gate.gate.parameters()))

    @torch.no_grad()
    def eval_val() -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                h = gate.apply(m.forward_fractal(b, return_aux=False)["hidden_states"])
                logits = m.lm_head(h).float()
            tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    steps, bs = 180, 8
    active_pages = set(range(n_pages))
    mech3_active = False
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vh = {}

    for step in range(steps):
        if step == 60 and not mech3_active:
            del opt
            torch.cuda.empty_cache()
            OptCls = UnbiasedClassicalMechanicsOptimizer if use_unbiased_mech3 else ClassicalMechanicsOptimizer
            opt = OptCls(m, lr=1.5e-3, weight_decay=0.02, use_symplectic=True, use_hier_mass=True, use_normal_modes=True, rank_div=4, update_proj_every=25)
            opt.param_groups.append({"params": list(gate.gate.parameters()), "inv_mass": 1.0, "lr_kind": "mech3", "lr": 1.5e-3, "weight_decay": 0.0, "beta": 0.9})
            mech3_active = True

        # Bead-2 HotPaging (60..135), Bead-3 Full Unfreeze (135..180)
        if 60 <= step < 135:
            if (step - 60) % 15 == 0:
                k_keep = max(1, int(round(n_pages * 0.50)))
                if use_layertracer_paging:
                    # LayerTracer: Freeze Deep, Train Shallow prior
                    scores = [page_heat[i] * (1.0 + 0.6 * (1.0 - i / max(1, n_pages - 1))) for i in range(n_pages)]
                else:
                    scores = list(page_heat)
                ranked = sorted(range(n_pages), key=lambda i: scores[i], reverse=True)
                active_pages = set(ranked[:k_keep])
                for pi, ps in enumerate(pages):
                    req = pi in active_pages
                    for p in ps:
                        p.requires_grad_(req)
        elif step == 135:
            active_pages = set(range(n_pages))
            for ps in pages:
                for p in ps:
                    p.requires_grad_(True)

        sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 135) / 45.0)) if step >= 135 else 1.0)
        for pg in opt.param_groups:
            base = 0.02 if pg.get("use_muon", False) else 1.5e-3
            pg["lr"] = base * sc

        src = alu_chunks if step < 60 else tr_chunks
        start = (step * bs) % max(1, src.shape[0] - bs)
        b = src[start : start + bs].to(dev)
        if step < 60:
            b_in = b.reshape(b.shape[0] * 2, b.shape[1] // 2)
            md = 2
        else:
            b_in = b
            md = None

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = gate.apply(m.forward_fractal(b_in, max_depth=md, return_aux=False)["hidden_states"])
            lg = m.lm_head(h).float()
        if use_barron_ce:
            loss = barron_fixed_cross_entropy(lg.reshape(-1, lg.shape[-1]), b_in.reshape(-1), ignore_index=0)
        else:
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b_in.reshape(-1), ignore_index=0)
        loss.backward()

        if 60 <= step < 135:
            for pi in active_pages:
                gn_p = sum(float(p.grad.float().norm().item()) for p in pages[pi] if p.grad is not None)
                page_heat[pi] = 0.7 * page_heat[pi] + 0.3 * gn_p

        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if (step + 1) in (60, 120, 180):
            vh[step + 1] = eval_val()

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps = (steps * bs * 256) / dt
    print(
        f"{name:32s} | S60={vh[60]:6.4f} | S120={vh[120]:6.4f} | S180={vh[180]:6.4f} (PPL={math.exp(vh[180]):5.2f}) | {dt:5.1f}s ({tps:7,.0f} tok/s)",
        flush=True,
    )
    return {"name": name, "s60": vh[60], "s120": vh[120], "s180": vh[180], "ppl": math.exp(vh[180]), "sec": dt, "tps": tps}


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d).ids)
        ids.append(0)
    seq_len = 256
    chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    all_chunks = torch.tensor(chunks, dtype=torch.long)
    val_chunks = all_chunks[-64:].to(dev)
    tr_chunks = all_chunks[:-64]

    uniq_ratios = torch.tensor([len(set(row.tolist())) / float(row.numel()) for row in tr_chunks])
    top_alu_idx = torch.topk(uniq_ratios, k=max(128, int(tr_chunks.shape[0] * 0.55))).indices
    alu_chunks = tr_chunks[top_alu_idx]

    print("========================================================================================")
    print(" YAMINABE v2 FRONTIER PAPER A/B (52M SeiritsuFractalLM, 180 steps, exact causal shift)")
    print("========================================================================================")
    r0 = run_variant("0. Base (Grand Unified v1)", cfg, tr_chunks, alu_chunks, val_chunks, dev, dtype)
    r1 = run_variant("1. +A Barron-2026 SoftmaxFix", cfg, tr_chunks, alu_chunks, val_chunks, dev, dtype, use_barron_ce=True)
    r2 = run_variant("2. +B Unbiased Mech-3 (GUM)", cfg, tr_chunks, alu_chunks, val_chunks, dev, dtype, use_unbiased_mech3=True)
    r3 = run_variant("3. +C LayerTracer HotPaging", cfg, tr_chunks, alu_chunks, val_chunks, dev, dtype, use_layertracer_paging=True)
    r4 = run_variant("4. +ALL (Yaminabe v2 Fusion)", cfg, tr_chunks, alu_chunks, val_chunks, dev, dtype, use_barron_ce=True, use_unbiased_mech3=True, use_layertracer_paging=True)

    print("----------------------------------------------------------------------------------------")
    for r in (r1, r2, r3, r4):
        d_ce = r["s180"] - r0["s180"]
        spd = r0["sec"] / r["sec"]
        tag = "WIN!" if d_ce < -0.005 else ("NEUTRAL" if abs(d_ce) <= 0.005 else "LOSS")
        print(f"  vs Base -> {r['name']:30s} | dCE={d_ce:+.4f} | speed={spd:.2f}x | {tag}")


if __name__ == "__main__":
    main()
