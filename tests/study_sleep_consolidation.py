r"""Invention 1: Closed-Form Sleep Consolidation (Hippocampus -> Neocortex, ZERO Backprop).

Tests compressing 30 individually minted Dual Pareto cartridges (`30 x [320, 320] = 11.72 MB`)
during idle "sleep" into:
  1. Baseline: 30 full-rank individual cartridges (`11.72 MB`, routed Top-1)
  2. Naive Sum: 1 single summed matrix (`0.39 MB`, 30x compression)
  3. Sleep-Rank32: Per-cartridge Dual-Pareto Low-Rank SVD (`r=32`, 5.0x compression)
  4. Sleep-Cluster6-Full: 30 -> 6 semantic super-cartridges via exact Joint Dual-Pareto Ridge (5.0x compression)
  5. Sleep-Cluster6-Rank48: 30 -> 6 super-cartridges + Rank-48 SVD (`16.7x` compression!)
  6. Sleep-Single-Consolidated: 30 -> 1 unified neocortical matrix via exact Joint Dual-Pareto Ridge (`30.0x` compression!)

Measures: Disk/VRAM compression ratio, mean Target CE drop, Anchor KL (forgetting), and sleep time!
"""

from __future__ import annotations

import time
from typing import Dict, List

import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import ANCHORS, DEFAULT_TOK, build_30_domains
from tests.study_matern_router_ab import UNSEEN_QUERIES


def low_rank_svd(M: torch.Tensor, rank: int) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    r = min(rank, S.numel())
    return (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]


@torch.no_grad()
def consolidate_joint_pareto(
    eng: SeiritsuVectorEngine,
    texts: List[str],
    target_max_kl: float = 0.005,
    n_passes: int = 4,
    step_eta: float = 2.0,
    ridge_lambda: float = 3.0,
    gamma_init: float = 2.0,
    svd_rank: int | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Exact closed-form Sleep Consolidation solving joint Dual Pareto Ridge over a cluster of domains."""
    t0 = time.perf_counter()
    bank = eng.bank
    d = bank.d_l1
    eye = torch.eye(d, device=bank.device, dtype=torch.float32)
    w_lm = bank.model.lm_head.weight.float()

    cached = []
    for txt in texts:
        ids = bank.tokenizer.encode(txt).ids[: bank.rclora_config.max_seq_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=bank.device)
        out = bank.model.forward_fractal(x, return_aux=False)
        h = out["hidden_states"].reshape(-1, d).float()
        cached.append((x.reshape(-1), h))

    def _kl(M_mat: torch.Tensor) -> float:
        old = bank.adapter.M
        bank.adapter.M = M_mat
        v = bank.adapter.measure_anchor_kl(bank._anchor_seqs, bank._base_anchor_lps)
        bank.adapter.M = old
        return v

    gamma = gamma_init
    best_M = torch.zeros(d, d, device=bank.device, dtype=torch.float32)
    best_kl = 0.0
    for _ in range(5):
        M = torch.zeros(d, d, device=bank.device, dtype=torch.float32)
        for _ in range(n_passes):
            A = ridge_lambda * eye + gamma * bank.C_anchor
            B = torch.zeros(d, d, device=bank.device, dtype=torch.float32)
            for tgt, h_raw in cached:
                h_eff = h_raw + h_raw @ M
                probs = F.softmax(h_eff @ w_lm.T, dim=-1)
                one_hot = F.one_hot(tgt, num_classes=w_lm.shape[0]).float()
                grad_h = (one_hot - probs) @ w_lm
                A.add_(h_raw.T @ h_raw)
                B.add_(h_raw.T @ (step_eta * grad_h))
            M = M + torch.linalg.solve(A, B)
        if svd_rank is not None:
            M = low_rank_svd(M, svd_rank)
        kl = _kl(M)
        best_M, best_kl = M, kl
        if kl <= target_max_kl:
            break
        gamma *= 3.0

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return best_M, best_kl, dt_ms


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    eng.bank.fit_anchor_covariance(ANCHORS)

    domains = build_30_domains()
    names = list(domains.keys())
    d = eng.bank.d_l1
    full_mb = len(names) * d * d * 4.0 / 1024**2

    print("==========================================================================")
    print(" INVENTION 1: CLOSED-FORM SLEEP CONSOLIDATION (30 EXPERTS -> SUPER-BRAIN)")
    print("==========================================================================")

    # Mint 30 daytime hippocampal cartridges
    base_ces = []
    for nm in names:
        meta = eng.bank.mint_pareto_cartridge(nm, domains[nm], domain=nm, target_max_kl=0.005)
        base_ces.append(meta.ce_before)
    mean_base = sum(base_ces) / len(base_ces)

    def eval_bank_routed(label: str, comp_ratio: float, mb: float, sleep_ms: float) -> None:
        ces, kls = [], []
        for nm in names:
            M_q, _, _ = eng.bank.compose_for_query(UNSEEN_QUERIES[nm], top_k=1, temp=0.05)
            ces.append(eng.bank.evaluate_texts([domains[nm][0]], M_q))
            eng.bank.adapter.M = M_q
            kls.append(eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps))
        mean_ce = sum(ces) / len(ces)
        mean_kl = sum(kls) / len(kls)
        print(
            f"  {label:30s} | Size={mb:5.2f}MB ({comp_ratio:4.1f}x) | "
            f"CE={mean_ce:5.2f} (Drop {mean_ce-mean_base:+6.2f}) | KL={mean_kl:.5f} | Sleep={sleep_ms:6.0f}ms"
        )

    # 1. Baseline 30 Full-Rank Cartridges
    eval_bank_routed("1. Daytime 30 Full Cartridges", 1.0, full_mb, 0.0)

    # 2. Naive Sum of all 30 into 1 matrix
    M_sum = sum(eng.bank.matrices[nm] for nm in names)
    ce_sum = sum(eng.bank.evaluate_texts([domains[nm][0]], M_sum) for nm in names) / len(names)
    eng.bank.adapter.M = M_sum
    kl_sum = eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps)
    print(
        f"  {'2. Naive Sum (30 -> 1)':30s} | Size={full_mb/30:5.2f}MB (30.0x) | "
        f"CE={ce_sum:5.2f} (Drop {ce_sum-mean_base:+6.2f}) | KL={kl_sum:.5f} | Sleep=     0ms"
    )

    # 3. Sleep Low-Rank SVD (rank=32 per cartridge -> 5x compression)
    t0 = time.perf_counter()
    orig_mats = {nm: eng.bank.matrices[nm].clone() for nm in names}
    for nm in names:
        eng.bank.matrices[nm] = low_rank_svd(orig_mats[nm], rank=32)
    svd_ms = (time.perf_counter() - t0) * 1000.0
    mb_r32 = len(names) * (2 * d * 32) * 4.0 / 1024**2
    eval_bank_routed("3. Sleep Per-Cartridge Rank32", full_mb / mb_r32, mb_r32, svd_ms)

    # 4. Sleep Joint Consolidation: 30 -> 6 Semantic Clusters (5 domains per super-cartridge)
    # Cluster by cosine similarity of global keys (greedy balanced 6 clusters of 5)
    K_mat = torch.stack([eng.bank.keys[nm] for nm in names], dim=0)
    unassigned = list(range(len(names)))
    clusters: List[List[str]] = []
    while unassigned:
        seed = unassigned.pop(0)
        if not unassigned:
            clusters.append([names[seed]])
            break
        sims = [(float((K_mat[seed] * K_mat[j]).sum().item()), j) for j in unassigned]
        sims.sort(reverse=True)
        picked = [j for _, j in sims[:4]]
        for j in picked:
            unassigned.remove(j)
        clusters.append([names[seed]] + [names[j] for j in picked])

    for rank_opt, label in [(None, "4. Sleep Cluster-6 Full"), (48, "5. Sleep Cluster-6 Rank48")]:
        eng.bank.matrices.clear()
        eng.bank.keys.clear()
        eng.bank.token_keys.clear()
        eng.bank.metas.clear()
        tot_ms = 0.0
        for ci, c_names in enumerate(clusters):
            c_texts = [t for nm in c_names for t in domains[nm]]
            M_c, kl_c, dt_ms = consolidate_joint_pareto(eng, c_texts, target_max_kl=0.005, svd_rank=rank_opt)
            tot_ms += dt_ms
            cname = f"super_{ci}"
            eng.bank.matrices[cname] = M_c
            eng.bank.keys[cname], eng.bank.token_keys[cname] = eng.bank._embed_texts_with_tokens(c_texts, max_tokens=128)
            from lueprism.memory.vector_algebra_os import CartridgeMeta
            eng.bank.metas[cname] = CartridgeMeta(cname, "consolidated", mean_base, 0.0, kl_c, dt_ms, 0.0, True)
        mb = len(clusters) * (d * d if rank_opt is None else 2 * d * rank_opt) * 4.0 / 1024**2
        eval_bank_routed(label, full_mb / mb, mb, tot_ms)

    # 6. Ultimate Sleep Consolidation: 30 -> 1 SINGLE Neocortical Matrix (30x compression!)
    all_texts = [t for nm in names for t in domains[nm]]
    M_one, kl_one, ms_one = consolidate_joint_pareto(eng, all_texts, target_max_kl=0.005, svd_rank=None)
    ce_one = sum(eng.bank.evaluate_texts([domains[nm][0]], M_one) for nm in names) / len(names)
    print(
        f"  {'6. Sleep Single Brain (30->1)':30s} | Size={full_mb/30:5.2f}MB (30.0x) | "
        f"CE={ce_one:5.2f} (Drop {ce_one-mean_base:+6.2f}) | KL={kl_one:.5f} | Sleep={ms_one:6.0f}ms"
    )


if __name__ == "__main__":
    main()
