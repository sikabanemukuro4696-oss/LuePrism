r"""Classical Mechanics Pretraining Optimizer Benchmark on RTX 5060 Ti (8GB).

Tests analytical mechanics principles directly on `SeiritsuFractalLM` (52M, 150 steps, single-epoch):
  0. Baseline (Standard AdamW, uniform mass across all fractal levels)
  1. Mech-1: Symplectic Hamiltonian Leapfrog Momentum (conformal symplectic integrator with controlled damping)
  2. Mech-2: Hierarchical Mass Tensor (heavy mass on L1 foundation -> light agile mass on L3..L5 upper levels)
  3. Mech-3: Grand Unified Mechanics (Normal-Mode LowRank Subspace r=d/4 + Hierarchical Mass Tensor + Symplectic Leapfrog!)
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
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def _layer_inv_mass(name: str) -> float:
    """Inverse mass (1 / m_l): heavy foundation (L1/embed), agile upper hierarchy (L3..L5 / scale_gen)."""
    if "embed" in name or "over_encoder" in name or "lm_head" in name:
        return 1.2  # responsive I/O boundary
    if "l1_" in name:
        return 0.75  # heavy mass -> stable local foundation
    if "l2_" in name or "chunker" in name:
        return 1.00  # medium mass -> concept bridge
    # Upper fractal pyramid / scale generator / router -> light mass (2x agile global exploration!)
    return 1.65


class ClassicalMechanicsOptimizer:
    """Conformal Symplectic Leapfrog + Hierarchical Mass Tensor + optional Normal-Mode Subspace (r=d/4)."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1.5e-3,
        wd: float = 0.02,
        use_symplectic: bool = True,
        use_hier_mass: bool = False,
        use_normal_modes: bool = False,
        rank_div: int = 4,
        update_proj_every: int = 50,
    ) -> None:
        self.lr = lr
        self.wd = wd
        self.use_symplectic = use_symplectic
        self.use_hier_mass = use_hier_mass
        self.use_normal_modes = use_normal_modes
        self.rank_div = rank_div
        self.update_proj_every = update_proj_every
        self.step_idx = 0
        self.entries: list[tuple[str, nn.Parameter, dict]] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            inv_m = _layer_inv_mass(name) if use_hier_mass else 1.0
            is_nm = (
                use_normal_modes
                and p.ndim == 2
                and ("embed" not in name)
                and ("lm_head" not in name)
                and min(p.shape) >= 64
            )
            r = max(16, min(p.shape) // rank_div) if is_nm else 0
            self.entries.append(
                (
                    name,
                    p,
                    {
                        "inv_m": inv_m,
                        "is_nm": is_nm,
                        "r": r,
                        "left": p.shape[0] <= p.shape[1] if is_nm else True,
                        "P": None,
                        "mom": None,
                        "v": None,
                    },
                )
            )

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def zero_grad(self) -> None:
        for _, p, _ in self.entries:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.step_idx
        bc2 = 1.0 - b2 ** self.step_idx
        gamma_damp = 0.90  # conformal symplectic damping factor exp(-c dt)

        for _, p, st in self.entries:
            if p.grad is None:
                continue
            g = p.grad.float()
            eff_lr = self.lr * st["inv_m"]

            if st["is_nm"]:
                r = st["r"]
                left = st["left"]
                if st["P"] is None or (self.step_idx % self.update_proj_every == 0):
                    if left:
                        U, _, _ = torch.svd_lowrank(g, q=r, niter=1)
                        st["P"] = U.to(g.dtype)
                    else:
                        _, _, V = torch.svd_lowrank(g, q=r, niter=1)
                        st["P"] = V.to(g.dtype)
                P = st["P"]
                R = (P.t() @ g) if left else (g @ P)
                if st["mom"] is None:
                    st["mom"] = torch.zeros_like(R)
                    st["v"] = torch.zeros_like(R)
                # Preconditioned force in Normal-Mode subspace
                st["v"].mul_(b2).addcmul_(R, R, value=1.0 - b2)
                force = R / ((st["v"] / bc2).sqrt() + eps)
                if self.use_symplectic:
                    # Conformal Symplectic Leapfrog: kick-drift-kick with half-step lookahead
                    mom_half = gamma_damp * st["mom"] + (1.0 - gamma_damp) * force
                    upd_r = gamma_damp * mom_half + (1.0 - gamma_damp) * force
                    st["mom"].copy_(mom_half)
                else:
                    st["mom"].mul_(b1).add_(R, alpha=1.0 - b1)
                    upd_r = (st["mom"] / bc1) / ((st["v"] / bc2).sqrt() + eps)
                upd = (P @ upd_r) if left else (upd_r @ P.t())
            else:
                if st["mom"] is None:
                    st["mom"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                if self.use_symplectic:
                    force = g / ((st["v"] / bc2).sqrt() + eps)
                    mom_half = gamma_damp * st["mom"] + (1.0 - gamma_damp) * force
                    upd = gamma_damp * mom_half + (1.0 - gamma_damp) * force
                    st["mom"].copy_(mom_half)
                else:
                    st["mom"].mul_(b1).add_(g, alpha=1.0 - b1)
                    upd = (st["mom"] / bc1) / ((st["v"] / bc2).sqrt() + eps)

            if self.wd > 0.0 and p.ndim >= 2:
                p.mul_(1.0 - eff_lr * self.wd)
            p.add_(upd.to(p.dtype), alpha=-eff_lr)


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

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, return_aux=False)["hidden_states"]).float()
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" CLASSICAL MECHANICS OPTIMIZER BENCHMARK (RTX 5060 Ti 8GB, 150 steps)")
    print("==========================================================================")

    results = []

    def run_exp(label: str, use_symp: bool, use_mass: bool, use_nm: bool, is_base: bool = False) -> None:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        opt_base = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02) if is_base else None
        opt_mech = (
            None
            if is_base
            else ClassicalMechanicsOptimizer(
                m, lr=1.5e-3, wd=0.02, use_symplectic=use_symp, use_hier_mass=use_mass, use_normal_modes=use_nm
            )
        )

        steps, bs = 150, 8
        n_tr = tr_chunks.shape[0]
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val50 = 0.0

        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / 30.0)) if step > 120 else 1.0)
            cur_lr = 1.5e-3 * sc
            if is_base:
                for pg in opt_base.param_groups:
                    pg["lr"] = cur_lr
                opt_base.zero_grad(set_to_none=True)
            else:
                opt_mech.set_lr(cur_lr)
                opt_mech.zero_grad()

            start = (step * bs) % max(1, n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                lg = m.lm_head(h).float()
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if is_base:
                opt_base.step()
            else:
                opt_mech.step()

            if step == 49:
                val50 = eval_val(m)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        val150 = eval_val(m)
        ppl150 = math.exp(min(20.0, val150))
        results.append((label, val50, val150, ppl150, dt, tps))
        print(
            f"{label:32s} | Val50={val50:6.4f} | Val150={val150:6.4f} (PPL={ppl150:5.2f}) | {dt:5.1f}s ({tps:7,.0f} tok/s)",
            flush=True,
        )

    run_exp("0. Baseline (AdamW Uniform)", False, False, False, is_base=True)
    run_exp("1. Mech-1 Symplectic Leapfrog", True, False, False)
    run_exp("2. Mech-2 Hier-Mass Tensor", False, True, False)
    run_exp("3. Mech-3 Unified (NM+Mass+Symp)", True, True, True)

    b_v150 = results[0][2]
    print("\n--- SUMMARY DELTA vs BASELINE ---")
    for label, v50, v150, ppl, dt, tps in results[1:]:
        print(f"  {label:32s} | dVal150={v150 - b_v150:+.4f} | PPL={ppl:.2f}")


if __name__ == "__main__":
    main()
