r"""Grand Unified Showdown: Pure Muon Champion vs Bead-Chained Muon->Mech3->Symplectic (RTX 5060 Ti).

Strict apples-to-apples 180-step single-epoch showdown (52M, seq=256, bs=8):
  1. Pure Champion: `MuonAdamWHybrid` (180 steps monotonic Full-Depth)
  2. Grand Unified Bead-Chain (180 steps):
       - Bead 1 (0..60):   D=2 + Seq-Curriculum [2B,T/2] + Dynamic Gate + C1 ALU data + Hier-Mass Muon (explosive skeleton!)
       - Bead 2 (60..135): Full Depth + Dynamic Gate + C4 Hot-Paging (50%) + Mech-3 Normal-Mode Symplectic (1/4 opt mem + fast!)
       - Bead 3 (135..180): Full Depth + All Layers + Symplectic Hier-Mass Crystallization Annealing!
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
from lueprism.optim.muon import MuonAdamWHybrid
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_bead_chained_cycle_loop import DynamicGateHook, get_block_groups
from tests.study_classical_mechanics_optim import ClassicalMechanicsOptimizer, _layer_inv_mass

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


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

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM, gate_obj: DynamicGateHook | None = None) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                if gate_obj is not None:
                    h = gate_obj.apply(h)
                logits = m.lm_head(h).float()
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" GRAND UNIFIED SHOWDOWN: Pure Muon Champ vs Bead-Chained Muon+Mech3 (180s)")
    print("==========================================================================")

    # 1. Pure Muon Champion (180 steps monotonic)
    torch.manual_seed(42)
    m_muon = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    opt_muon = MuonAdamWHybrid(m_muon, muon_lr=0.02, adamw_lr=1.5e-3, weight_decay=0.02, ns_steps=3)
    steps, bs = 180, 8
    m_muon.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vh_m = {}
    for step in range(steps):
        sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 135) / 45.0)) if step >= 135 else 1.0)
        for pg in opt_muon.param_groups:
            pg["lr"] = (0.02 if pg.get("use_muon", False) else 1.5e-3) * sc
        start = (step * bs) % max(1, tr_chunks.shape[0] - bs)
        b = tr_chunks[start : start + bs].to(dev)
        opt_muon.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            lg = m_muon.lm_head(m_muon.forward_fractal(b, return_aux=False)["hidden_states"]).float()
            loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_muon.parameters(), 1.0)
        opt_muon.step()
        if (step + 1) in (60, 120, 180):
            vh_m[step + 1] = eval_val(m_muon)
    torch.cuda.synchronize()
    dt_m = time.perf_counter() - t0
    tps_m = (steps * bs * seq_len) / dt_m
    print(
        f"1. Pure Muon Champion        | S60={vh_m[60]:6.4f} | S120={vh_m[120]:6.4f} | S180={vh_m[180]:6.4f} (PPL={math.exp(vh_m[180]):5.2f}) "
        f"| {dt_m:5.1f}s ({tps_m:7,.0f} tok/s)",
        flush=True,
    )

    # 2. Grand Unified Bead-Chain (Bead1: Hier-Muon D=2 ALU -> Bead2: Mech-3 Normal-Mode Hot-Paging -> Bead3: Symplectic Crystallization)
    torch.manual_seed(42)
    m_u = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    gate_u = DynamicGateHook(cfg.d_l1, dev, dtype)
    pages = get_block_groups(m_u)
    page_heat = [1.0 for _ in pages]

    # Bead-1 optimizer: MuonAdamWHybrid (with gate params in AdamW group)
    opt_b1 = MuonAdamWHybrid(m_u, muon_lr=0.02, adamw_lr=1.5e-3, weight_decay=0.02, ns_steps=3)
    opt_b1.param_groups[-1]["params"].extend(list(gate_u.gate.parameters()))

    # Bead-2/3 optimizer: Classical Mechanics Mech-3 (Normal-Mode r=d/4 + Hier-Mass + Symplectic Leapfrog)
    # Constructed right when Bead-2 starts so Bead-1 never allocates Mech-3 state!
    opt_b23 = None

    m_u.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vh_u = {}
    for step in range(steps):
        sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 135) / 45.0)) if step >= 135 else 1.0)

        if step == 60:
            # Transition Bead 1 -> Bead 2: free Muon state, launch low-memory Mech-3!
            del opt_b1
            opt_b1 = None
            opt_b23 = ClassicalMechanicsOptimizer(
                m_u, lr=1.5e-3, wd=0.02, use_symplectic=True, use_hier_mass=True, use_normal_modes=True, update_proj_every=60
            )
            # Add gate params to Mech-3
            for gn_k, gp in gate_u.gate.named_parameters():
                opt_b23.entries.append((f"gate.{gn_k}", gp, {"inv_m": 1.2, "is_nm": False, "r": 0, "left": True, "P": None, "mom": None, "v": None}))

        if step < 60:
            # Bead 1: D=2 + Seq-Curriculum + C1 ALU data + Muon
            max_depth, use_seq_curr, use_alu, use_paging = 2, True, True, False
            for pg in opt_b1.param_groups:
                pg["lr"] = (0.02 if pg.get("use_muon", False) else 1.5e-3) * sc
            opt_b1.zero_grad(set_to_none=True)
        elif step < 135:
            # Bead 2: Full Depth + C4 Hot-Paging (50%) + Mech-3 Normal-Mode Symplectic
            max_depth, use_seq_curr, use_alu, use_paging = None, False, False, True
            opt_b23.set_lr(1.5e-3 * sc)
            opt_b23.zero_grad()
        else:
            # Bead 3: Full Depth + All Layers + Mech-3 Symplectic Crystallization
            max_depth, use_seq_curr, use_alu, use_paging = None, False, False, False
            opt_b23.set_lr(1.5e-3 * sc)
            opt_b23.zero_grad()

        active_pages = set()
        if use_paging:
            n_hot = max(1, len(pages) // 2)
            ranked = sorted(range(len(pages)), key=lambda i: page_heat[i], reverse=True)
            active_pages = set(ranked[:n_hot]) | {(step // 10) % len(pages)}
            for pi, ps in enumerate(pages):
                req = pi in active_pages
                for p in ps:
                    p.requires_grad_(req)
        else:
            for p in m_u.parameters():
                p.requires_grad_(True)

        src = alu_chunks if use_alu else tr_chunks
        start = (step * bs) % max(1, src.shape[0] - bs)
        b = src[start : start + bs].to(dev)
        b_in = b.reshape(bs * 2, seq_len // 2) if use_seq_curr else b

        with torch.amp.autocast("cuda", dtype=dtype):
            h = gate_u.apply(m_u.forward_fractal(b_in, return_aux=False, max_depth=max_depth)["hidden_states"])
            lg = m_u.lm_head(h).float()
            loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b_in[:, 1:].reshape(-1), ignore_index=0)

        loss.backward()
        if use_paging:
            for pi in active_pages:
                gn_p = sum(float(p.grad.float().norm().item()) for p in pages[pi] if p.grad is not None)
                page_heat[pi] = 0.7 * page_heat[pi] + 0.3 * gn_p

        torch.nn.utils.clip_grad_norm_(list(m_u.parameters()) + list(gate_u.gate.parameters()), 1.0)
        if opt_b1 is not None:
            opt_b1.step()
        else:
            opt_b23.step()

        if (step + 1) in (60, 120, 180):
            vh_u[step + 1] = eval_val(m_u, gate_u)

    for p in m_u.parameters():
        p.requires_grad_(True)
    torch.cuda.synchronize()
    dt_u = time.perf_counter() - t0
    tps_u = (steps * bs * seq_len) / dt_u
    print(
        f"2. Grand Unified Bead-Chain  | S60={vh_u[60]:6.4f} | S120={vh_u[120]:6.4f} | S180={vh_u[180]:6.4f} (PPL={math.exp(vh_u[180]):5.2f}) "
        f"| {dt_u:5.1f}s ({tps_u:7,.0f} tok/s)",
        flush=True,
    )
    print("\n--- GRAND UNIFIED DELTA vs PURE MUON CHAMPION ---")
    print(
        f"  dVal180 = {vh_u[180] - vh_m[180]:+.4f} | PPL = {math.exp(vh_u[180]):.2f} vs {math.exp(vh_m[180]):.2f} "
        f"| Speed = {dt_m / dt_u:.2f}x ({dt_u:.1f}s vs {dt_m:.1f}s)"
    )


if __name__ == "__main__":
    main()
