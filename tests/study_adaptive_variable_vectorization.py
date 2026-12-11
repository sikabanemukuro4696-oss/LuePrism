r"""Experiment: Adaptive Variable-Length Entropy-Driven Vectorization (Indefinite Multi-Vector OS).

Directly attacks DeepMind's LIMIT single-vector ceiling AND fixed-budget vector waste:
  - Uses `SeiritsuFractalLM`'s own next-token surprise `s_t = -log p(x_t | x_{<t})` to measure
    each token's exact information density!
  - Boring particles/boilerplate (`は`, `の`, `である`, `。`) have low surprise -> DROPPED!
  - High-information entities/numbers/technical terms have high surprise -> KEPT!
  - Result: Simple facts naturally compress to ~5-8 vectors, dense multi-concept passages
    expand to ~16-32 vectors (**true adaptive variable-length vectorization!**).

Compares on Strict 30-Expert Unseen-Paraphrase Routing (`Mini-Hoshiakari-Local`, RTX 5060 Ti):
  1. Single-Vector Fixed (`K = 1`)
  2. Fixed Uniform (`K = 8`)
  3. Fixed Uniform (`K = 16`)
  4. Fixed Uniform (`K = 32`)
  5. NEW Adaptive Variable-Length Surprise Vectorization (threshold-driven, variable K_i per doc!)
"""

from __future__ import annotations

import math
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK, build_30_domains
from tests.study_matern_router_ab import UNSEEN_QUERIES


@torch.no_grad()
def encode_with_surprise(eng: SeiritsuVectorEngine, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(global_vec [d], all_tok_vecs [T, d], token_surprises [T])`."""
    w_lm = eng.model.lm_head.weight.float()
    g_vecs, t_vecs, surps = [], [], []
    for t in texts:
        ids = eng.tokenizer.encode(t).ids[:128]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=eng.device)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h = eng.model.forward_fractal(x, return_aux=False)["hidden_states"][0].float()  # [T, d]
        logits = h @ w_lm.T
        # Exact per-token self-information (surprise in nats): -log p(x_t | x_{<t})
        nll = F.cross_entropy(logits, x[0], reduction="none")  # [T]
        g_vecs.append(F.normalize(h.mean(dim=0), dim=-1))
        t_vecs.append(F.normalize(h, dim=-1))
        surps.append(nll)
    return (
        F.normalize(torch.stack(g_vecs).mean(0), dim=-1),
        torch.cat(t_vecs, dim=0),
        torch.cat(surps, dim=0),
    )


@torch.no_grad()
def eval_router(
    q_list: List[Tuple[torch.Tensor, torch.Tensor]],
    d_list: List[Tuple[torch.Tensor, torch.Tensor]],
    label: str,
) -> None:
    n = len(q_list)
    sqrt5_over_ell = math.sqrt(5.0) / 0.8
    t0 = time.perf_counter()
    top1, top3 = 0, 0
    avg_k = sum(dt.shape[0] for _, dt in d_list) / n
    min_k = min(dt.shape[0] for _, dt in d_list)
    max_k = max(dt.shape[0] for _, dt in d_list)

    for qi, (qg, qt) in enumerate(q_list):
        scores = []
        for dg, dt in d_list:
            dots = (qt @ dt.T).clamp(-1.0, 1.0)
            dist = torch.sqrt((2.0 - 2.0 * dots).clamp(min=0.0))
            r = sqrt5_over_ell * dist
            k_mat = (1.0 + r + (r * r) / 3.0) * torch.exp(-r)
            ms = k_mat.max(dim=1).values.mean()
            gc = (qg * dg).sum()
            scores.append(float((0.85 * ms + 0.15 * gc).item()))
        s = torch.tensor(scores)
        idx = torch.topk(s, k=3).indices.tolist()
        if idx[0] == qi:
            top1 += 1
        if qi in idx:
            top3 += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n
    print(
        f"  {label:36s} | K={avg_k:4.1f} [{min_k:2d}..{max_k:2d}] | "
        f"Top-1={top1/n*100:5.1f}% ({top1:2d}/{n}) | Top-3={top3/n*100:5.1f}% | {dt_ms:.2f}ms/q"
    )


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    domains = build_30_domains()
    names = list(domains.keys())

    doc_raw = [encode_with_surprise(eng, domains[nm]) for nm in names]
    qry_raw = [encode_with_surprise(eng, [UNSEEN_QUERIES[nm]]) for nm in names]
    q_full = [(g, t) for g, t, _ in qry_raw]

    print("==========================================================================")
    print(" ADAPTIVE VARIABLE-LENGTH SURPRISE VECTORIZATION vs FIXED-K (30 UNSEEN Q)")
    print("==========================================================================")

    # 1. Single-Vector Fixed (K=1)
    d_k1 = [(g, g.unsqueeze(0)) for g, _, _ in doc_raw]
    eval_router([(g, g.unsqueeze(0)) for g, _, _ in qry_raw], d_k1, "1. Single-Vector Fixed (K=1)")

    # 2-4. Fixed Uniform K = 8, 16, 32
    for K in (8, 16, 32):
        d_fix = []
        for g, t, _ in doc_raw:
            idx = torch.linspace(0, t.shape[0] - 1, steps=min(K, t.shape[0]), device=t.device).long()
            d_fix.append((g, t[idx]))
        eval_router(q_full, d_fix, f"2. Fixed Uniform (K={K:2d})")

    # 5. Adaptive Variable-Length Surprise Vectorization (keep tokens with surprise > mu + z * sigma!)
    for z_th in (0.8, 0.4):
        d_var = []
        q_var = []
        for g, t, s in doc_raw:
            th = s.mean() + z_th * s.std().clamp(min=1e-4)
            keep = torch.nonzero(s >= th, as_tuple=False).squeeze(-1)
            if keep.numel() < 4:
                keep = torch.topk(s, k=min(4, t.shape[0])).indices
            d_var.append((g, t[keep]))
        for g, t, s in qry_raw:
            th = s.mean() + (z_th * 0.5) * s.std().clamp(min=1e-4)
            keep = torch.nonzero(s >= th, as_tuple=False).squeeze(-1)
            if keep.numel() < 3:
                keep = torch.topk(s, k=min(3, t.shape[0])).indices
            q_var.append((g, t[keep]))
        eval_router(q_var, d_var, f"3. Surprise-Only VarLen (z>={z_th:.1f})")

    # 6. NEW: Geometric Epsilon-Net Variable-Length Vectorization (novelty-threshold deduplication!)
    # Keeps a token vector ONLY if its max cosine sim to already-kept vectors < cos_th!
    # Automatically compresses redundant/simple docs to tiny K and expands dense docs to larger K!
    def epsilon_net_select(t: torch.Tensor, cos_th: float) -> torch.Tensor:
        kept = [t[0]]
        for i in range(1, t.shape[0]):
            k_mat = torch.stack(kept, dim=0)
            if float((k_mat @ t[i]).max().item()) < cos_th:
                kept.append(t[i])
        return torch.stack(kept, dim=0)

    for cos_th in (0.40, 0.48, 0.55, 0.65):
        d_eps = [(g, epsilon_net_select(t, cos_th)) for g, t, _ in doc_raw]
        eval_router(q_full, d_eps, f"4. Epsilon-Net VarLen (cos<{cos_th:.2f})")


if __name__ == "__main__":
    main()
