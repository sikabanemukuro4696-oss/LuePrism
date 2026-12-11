r"""Test 2: 2-Stage Coarse-to-Fine Batched GPU Matérn-5/2 MaxSim Router at 1,000 & 10,000 Cartridges.

Embeds our 30 real domains inside 9,970 distractor cartridges (10,000 total!) and compares:
  1. Naive Python Loop over all N cartridges
  2. 2-Stage Coarse Top-64 Global Cosine -> Batched 3D GPU Tensor Matérn-5/2 Token MaxSim

Target: `< 0.5 ms / query` at 10,000 cartridges with `100.0%` Top-1 accuracy!
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK, build_30_domains
from tests.study_matern_router_ab import UNSEEN_QUERIES


@torch.no_grad()
def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    dev = eng.device
    d = eng.model.config.d_l1
    K_proto = 32

    domains = build_30_domains()
    names = list(domains.keys())

    # Encode 30 real domains into fixed-size [30, d] global keys and [30, K_proto, d] token prototypes
    real_g, real_tk = [], []
    for nm in names:
        g, tk = eng.bank._embed_texts_with_tokens(domains[nm], max_tokens=K_proto)
        if tk.shape[0] < K_proto:
            pad = tk[-1:].expand(K_proto - tk.shape[0], -1)
            tk = torch.cat([tk, pad], dim=0)
        real_g.append(g)
        real_tk.append(tk)
    G_real = torch.stack(real_g, dim=0)    # [30, d]
    TK_real = torch.stack(real_tk, dim=0)  # [30, K_proto, d]

    # Encode 30 unseen queries
    q_g, q_tk = [], []
    for nm in names:
        g, tk = eng.bank._embed_texts_with_tokens([UNSEEN_QUERIES[nm]], max_tokens=24)
        q_g.append(g)
        q_tk.append(tk)

    print("==========================================================================")
    print(" TEST 2: 1,000 & 10,000 CARTRIDGE 2-STAGE BATCHED GPU MATERN-5/2 ROUTER")
    print("==========================================================================")

    torch.manual_seed(42)
    sqrt5_over_ell = math.sqrt(5.0) / 0.8

    for N_total in (1000, 10000):
        n_dist = N_total - 30
        # Realistic distractors sampled near the real Japanese manifold (noisy combinations of real vectors!)
        mix = torch.randn(n_dist, 30, device=dev)
        G_dist = F.normalize(mix @ G_real + 0.35 * torch.randn(n_dist, d, device=dev), dim=-1)
        # Token prototypes for distractors (centered around distractor global key + realistic token spread)
        TK_dist = F.normalize(G_dist.unsqueeze(1) + 0.55 * torch.randn(n_dist, K_proto, d, device=dev), dim=-1)

        G_all = torch.cat([G_real, G_dist], dim=0).contiguous()    # [N, d]
        TK_all = torch.cat([TK_real, TK_dist], dim=0).contiguous() # [N, K, d]

        # Warmup
        _ = G_all @ q_g[0]
        torch.cuda.synchronize()

        # Benchmark 1: Pure Global Cosine (baseline)
        t0 = time.perf_counter()
        t1_cos = 0
        for i in range(30):
            sims = G_all @ q_g[i]
            if int(sims.argmax().item()) == i:
                t1_cos += 1
        torch.cuda.synchronize()
        ms_cos = (time.perf_counter() - t0) * 1000.0 / 30.0

        # Benchmark 2: 2-Stage Coarse Top-64 -> Batched 3D GPU Matérn-5/2 MaxSim
        # Use FP16 for TK_all to cut VRAM by 2x (only ~195MB for 10,000 cartridges!)
        TK_fp16 = TK_all.half()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        t1_2s, t3_2s = 0, 0
        for i in range(30):
            g_sims = G_all @ q_g[i]  # [N]
            top_g, cand_idx = torch.topk(g_sims, k=64)  # [64]
            C_cand = TK_fp16[cand_idx]                  # [64, K, d]
            qt = q_tk[i].half()                         # [T_q, d]
            # Batched matmul: [64, T_q, K]
            dots = torch.einsum("td,ckd->ctk", qt, C_cand).float().clamp(-1.0, 1.0)
            dist = torch.sqrt((2.0 - 2.0 * dots).clamp(min=0.0))
            r = sqrt5_over_ell * dist
            k_mat = (1.0 + r + (r * r) / 3.0) * torch.exp(-r)
            maxsim = k_mat.max(dim=-1).values.mean(dim=-1)  # [64]
            final = 0.85 * maxsim + 0.15 * top_g
            top3 = cand_idx[torch.topk(final, k=3).indices].tolist()
            if top3[0] == i:
                t1_2s += 1
            if i in top3:
                t3_2s += 1
        torch.cuda.synchronize()
        ms_2s = (time.perf_counter() - t0) * 1000.0 / 30.0
        vram_mb = (G_all.numel() * 4 + TK_fp16.numel() * 2) / 1024**2

        print(
            f"  N={N_total:5d} | IndexVRAM={vram_mb:5.1f}MB | "
            f"GlobalCos Top-1={t1_cos/30*100:5.1f}% ({ms_cos:.3f}ms) | "
            f"2-Stage Batched Matern Top-1={t1_2s/30*100:5.1f}% Top-3={t3_2s/30*100:5.1f}% ({ms_2s:.3f}ms/q)"
        )


if __name__ == "__main__":
    main()
