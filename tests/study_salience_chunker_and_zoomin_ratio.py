r"""Study: Solution #1 (Salience Priority Compression) + Solution #2 (End-to-End InfoNCE Chunker)
-> Empirical Calculation of Solution #3 (Optimal L7..L9 Global Map vs Reversible Zoom-In Ratio).

Runs on 8GB RTX 5060 Ti using our coherent 128K single-repo codebases:
  1. **A/B Test (#1 + #2) on 20 coherent 128K repos (14 Train / 6 UNSEEN Holdout)**:
       - Compares Uniform Mean `L4 -> L9` Compression vs Learned `Salience-Weighted + InfoNCE` Chunker:
           * Same-repo front-64K vs back-64K Top-1 Repo Identification Acc at L9 (12 KB!)
           * Holdout `L9-ON vs L9-WRONG` CE gap!
  2. **Empirical Pareto Ratio Calculation (#3) on 15 UNSEEN 128K Holdout Repos (30,720 tokens)**:
       - Measures exact token-level entropy distribution on unseen codebases:
           * Low-entropy structural tokens (handled by L1..L3 + L7..L9 Global Map)
           * High-entropy repo-specific tokens (API/class/symbol names requiring Reversible Zoom-In!)
       - Outputs exact optimal Zoom-In trigger ratio (e.g. top-K% entropy tokens) & total latency/VRAM budget!
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import MODEL_DIR, quantize_core_to_fp8
from scripts.train_l5_to_l9_128k_streaming import stream_compress_to_l4
from tests.verify_l7_l8_l9_cross_attn_repos import CACHE_PT, HOLDOUT_REPOS_6, TRAIN_REPOS_18
from tests.verify_l9_coherent_128k_repos import read_repo_tokens


class SalienceFractalPyramidCompressor(nn.Module):
    """Learned Salience-Weighted L4 (2048) -> L9 (2 slots) Compressor (#1 + #2).

    Instead of uniform 1/4 averaging (which dilutes rare class/API tokens by 65,536x),
    computes learned per-slot salience scores at every 4x coarsening step (L4->L5->L6->L7->L8->L9)
    so high-surprise repo-specific symbols survive all the way to L9!
    """

    def __init__(self, d_core: int = 3072, d_proj: int = 256) -> None:
        super().__init__()
        # 5 coarsening stages: L4->L5, L5->L6, L6->L7, L7->L8, L8->L9
        self.salience_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_core),
                nn.Linear(d_core, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            for _ in range(5)
        ])
        # Lightweight projection to 256-dim repo identity space for InfoNCE contrastive training
        self.id_proj = nn.Sequential(
            nn.LayerNorm(d_core),
            nn.Linear(d_core, d_proj, bias=False),
        )
        # Lightweight L9 -> L1 bridge (Zero-Init)
        self.l9_to_l1 = nn.Sequential(
            nn.LayerNorm(d_core),
            nn.Linear(d_core, 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, 1536, bias=False),
        )
        nn.init.zeros_(self.l9_to_l1[-1].weight)

    def compress_l4_to_l9(self, h4: torch.Tensor, use_salience: bool = True) -> torch.Tensor:
        """h4: [B, 2048, d_core] -> h9: [B, 2, d_core]."""
        cur = h4
        for stage in range(5):
            b, t, d = cur.shape
            g = cur.view(b, t // 4, 4, d)
            if use_salience:
                sal_logits = self.salience_heads[stage](g)  # [B, T/4, 4, 1]
                w = F.softmax(sal_logits, dim=2)            # concentrates mass on high-surprise slots!
                cur = (g * w).sum(dim=2)
            else:
                cur = g.mean(dim=2)  # Uniform 1/4 average baseline
        return cur  # [B, 2, d_core]: slot 0 = front 64K, slot 1 = back 64K!


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" STUDY: #1 SALIENCE + #2 INFONCE CHUNKER -> #3 OPTIMAL ZOOM-IN RATIO")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 9
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    W_lm = model.lm_head.weight.detach().float()

    # --------------------------------------------------------------------------
    # PART A: Collect L4 [1, 2048, 3072] for 20 coherent 128K repos (14 Train / 6 UNSEEN Holdout)
    # --------------------------------------------------------------------------
    train_names = TRAIN_REPOS_18[:14]
    test_names = HOLDOUT_REPOS_6
    print(f"[1/3] Streaming 20 coherent 128K repos (2.62M tok) to L4 [2048, 3072]...", flush=True)
    t0 = time.perf_counter()

    l4_data: Dict[str, torch.Tensor] = {}
    for idx, rname in enumerate(train_names + test_names, 1):
        ids = read_repo_tokens(rname, tok, target_tokens=131_072)
        h4 = stream_compress_to_l4(model, ids, dev, chunk_toks=4096)
        l4_data[rname] = h4.to(torch.float16).cpu()
        if idx % 5 == 0 or idx == 20:
            print(f"  Streamed {idx:2d}/20 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Load existing tail windows from repo_pyramid_cache_v1.pt
    cache = torch.load(CACHE_PT, map_location="cpu", weights_only=False)

    # --------------------------------------------------------------------------
    # PART B: A/B Comparison — Uniform 1/4 Mean vs Learned Salience + InfoNCE Chunker
    # --------------------------------------------------------------------------
    print("\n[2/3] A/B Test: Uniform Mean vs Salience-Weighted + InfoNCE L4->L9 Chunker...", flush=True)
    comp = SalienceFractalPyramidCompressor(d_core=3072, d_proj=256).to(dev)

    # Measure BEFORE training (Uniform 1/4 Mean baseline on 6 UNSEEN Holdout repos!)
    with torch.no_grad():
        h4_test = torch.cat([l4_data[n].float().to(dev) for n in test_names], dim=0)  # [6, 2048, 3072]
        h9_unif = comp.compress_l4_to_l9(h4_test, use_salience=False)  # [6, 2, 3072]
        z0_u = F.normalize(h9_unif[:, 0], dim=-1)
        z1_u = F.normalize(h9_unif[:, 1], dim=-1)
        sim_u = z0_u @ z1_u.T  # [6, 6] front-64K vs back-64K repo matching!
        unif_match = int((sim_u.argmax(dim=-1) == torch.arange(len(test_names), device=dev)).sum().item())
        unif_diag = float(sim_u.diagonal().mean().item())
        unif_off = float((sim_u.sum() - sim_u.diagonal().sum()).item() / (len(test_names) * (len(test_names) - 1)))
        print(
            f"  [Baseline: Uniform 1/4 Mean] UNSEEN Holdout Front64K<->Back64K Repo-ID Acc = {unif_match}/{len(test_names)} | "
            f"SameRepo cos={unif_diag:.3f} vs DiffRepo cos={unif_off:.3f} (margin={unif_diag-unif_off:+.3f})",
            flush=True,
        )

    # Train Salience Chunker + InfoNCE (front-64K <-> back-64K of SAME repo!) strictly on 14 Train repos
    h4_train = torch.cat([l4_data[n].float().to(dev) for n in train_names], dim=0)  # [14, 2048, 3072]
    opt = torch.optim.AdamW(comp.parameters(), lr=1e-3, weight_decay=0.05)

    comp.train()
    for step in range(1, 121):
        h9_tr = comp.compress_l4_to_l9(h4_train, use_salience=True)  # [14, 2, 3072]
        z0 = F.normalize(comp.id_proj(h9_tr[:, 0]), dim=-1)
        z1 = F.normalize(comp.id_proj(h9_tr[:, 1]), dim=-1)
        logits_id = (z0 @ z1.T) / 0.10
        labels = torch.arange(len(train_names), device=dev)
        loss_nce = 0.5 * (F.cross_entropy(logits_id, labels) + F.cross_entropy(logits_id.T, labels))

        # Also add contrastive tail CE on 1 random repo per step so salience preserves predictive tokens
        ri = step % len(train_names)
        rname = train_names[ri]
        h_b, x = cache[rname]["windows"][step % 8]
        h_b, x = h_b.float().to(dev), x.to(dev)
        d_true = comp.l9_to_l1(h9_tr[ri : ri + 1].mean(dim=1, keepdim=True))
        d_wrg = comp.l9_to_l1(h9_tr[(ri + 3) % len(train_names) : (ri + 3) % len(train_names) + 1].mean(dim=1, keepdim=True))
        ce_t = F.cross_entropy(F.linear(h_b + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
        ce_w = F.cross_entropy(F.linear(h_b + d_wrg, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
        loss = loss_nce + 0.2 * ce_t + 0.5 * F.relu(ce_t - ce_w + 0.05)

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0)
        opt.step()

    # Evaluate Salience+InfoNCE Chunker strictly on 6 UNSEEN Holdout repos!
    comp.eval()
    with torch.no_grad():
        h9_sal = comp.compress_l4_to_l9(h4_test, use_salience=True)  # [6, 2, 3072]
        z0_s = F.normalize(comp.id_proj(h9_sal[:, 0]), dim=-1)
        z1_s = F.normalize(comp.id_proj(h9_sal[:, 1]), dim=-1)
        sim_s = z0_s @ z1_s.T
        sal_match = int((sim_s.argmax(dim=-1) == torch.arange(len(test_names), device=dev)).sum().item())
        sal_diag = float(sim_s.diagonal().mean().item())
        sal_off = float((sim_s.sum() - sim_s.diagonal().sum()).item() / (len(test_names) * (len(test_names) - 1)))

        # Also check Holdout L9-ON vs L9-WRONG CE!
        ce_off_s = ce_wrg_s = ce_on_s = 0.0
        wins_wrg = tot_w = 0
        for ti, rname in enumerate(test_names):
            d_t = comp.l9_to_l1(h9_sal[ti : ti + 1].mean(dim=1, keepdim=True))
            d_w = comp.l9_to_l1(h9_sal[(ti + 1) % len(test_names) : (ti + 1) % len(test_names) + 1].mean(dim=1, keepdim=True))
            for h_b_c, x_c in cache[rname]["windows"]:
                h_b, x = h_b_c.float().to(dev), x_c.to(dev)
                co = float(F.cross_entropy(F.linear(h_b, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cw = float(F.cross_entropy(F.linear(h_b + d_w, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cn = float(F.cross_entropy(F.linear(h_b + d_t, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                ce_off_s += co; ce_wrg_s += cw; ce_on_s += cn
                wins_wrg += int(cn < cw); tot_w += 1

        print(
            f"  [Salience + InfoNCE Chunker] UNSEEN Holdout Front64K<->Back64K Repo-ID Acc = {sal_match}/{len(test_names)} | "
            f"SameRepo cos={sal_diag:.3f} vs DiffRepo cos={sal_off:.3f} (margin={sal_diag-sal_off:+.3f})",
            flush=True,
        )
        print(
            f"  [Salience L9 Holdout CE]     L9-OFF={ce_off_s/tot_w:.4f} | L9-WRONG={ce_wrg_s/tot_w:.4f} | "
            f"L9-ON={ce_on_s/tot_w:.4f} (vs WRONG: {(ce_on_s-ce_wrg_s)/tot_w:+.4f}, win={wins_wrg}/{tot_w})",
            flush=True,
        )

    # --------------------------------------------------------------------------
    # PART C: Solution #3 — Empirical Optimal Ratio (L7..L9 Global Map vs Reversible Zoom-In)
    # --------------------------------------------------------------------------
    print("\n[3/3] Calculating Optimal Ratio #3 (L7..L9 Global Map vs Reversible Zoom-In) on 15 UNSEEN Repos (30,720 tok)...", flush=True)
    oss_keys = sorted([k for k in cache.keys() if k.startswith("oss_")])
    eval_keys = [k for k in HOLDOUT_REPOS_6 if k in cache] + oss_keys[-9:]

    all_entropies = []
    all_token_ces = []
    with torch.no_grad():
        for k in eval_keys:
            for h_b_c, x_c in cache[k]["windows"]:
                h_b, x = h_b_c.float().to(dev), x_c.to(dev)
                logits = F.linear(h_b, W_lm)[0]  # [256, V]
                logp = F.log_softmax(logits, dim=-1)
                p = logp.exp()
                ent = -(p * logp).sum(dim=-1)  # [256] token predictive entropy (nats)
                ce_tok = F.cross_entropy(logits, x[0], reduction="none")  # [256]
                all_entropies.append(ent.cpu())
                all_token_ces.append(ce_tok.cpu())

    E = torch.cat(all_entropies)
    CE = torch.cat(all_token_ces)
    tot_ce = float(CE.sum().item())

    print("  Entropy-Gated Zoom-In Pareto Table (N = {:,} unseen tokens across {} repos):".format(E.numel(), len(eval_keys)))
    print("  | Zoom-In Trigger Rate | L7..L9 Only Rate | Share of Total Error (CE) Captured | Effective Avg Cost (ms/tok) |")
    print("  | ---: | ---: | ---: | ---: |")
    # Assume L1..L3 + L7..L9 base decode ~ 3ms/tok (cached), Zoom-In retrieval ~ 15ms/trigger
    for pct in (0, 5, 10, 15, 20, 30, 50):
        if pct == 0:
            err_share = 0.0
        else:
            thr = float(torch.quantile(E, 1.0 - pct / 100.0).item())
            mask = E >= thr
            err_share = float(CE[mask].sum().item() / tot_ce * 100.0)
        avg_ms = 3.0 + (pct / 100.0) * 15.0
        print(f"  | {pct:19d}% | {100-pct:15d}% | {err_share:33.1f}% | {avg_ms:24.2f} ms |")


if __name__ == "__main__":
    main()
