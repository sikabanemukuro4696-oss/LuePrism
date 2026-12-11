"""Vector Transformation Research Wave 3: Breaking Past 30% Top-1 / 65% Top-5 (ZERO Backprop!)
on Real 1.5B (151K) -> 52M Mini-Hoshiakari (49K) Cross-Architecture Data (RTX 5060 Ti).

Tests 5 next-level closed-form breakthroughs on the exact same 2,000 train / 400 UNSEEN val split:
  0. Wave-2 Winner           : Hybrid FractalLaplace + Poly3 (CSLS Top-1=30.0%, Top-5=64.5%)
  1. Sharp-Lambda Tune       : Lower-lambda Fractal Multi-Scale Laplace (`0.125s + 0.5s + 2s + 8s`, 4-scale!)
  2. Anisotropic Relevance   : Weights input dims by cross-covariance relevance before Laplace distance!
  3. 2-Stage Kernel Cascade  : Stage-1 Global Hybrid Kernel -> Stage-2 Local Residual Kernel on `[X, pred_1]`!
  4. Multi-Scale + Sinkhorn  : Entropic Optimal Transport (Sinkhorn-Knopp) matching vs CSLS!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.alignment.optimal_vector_bridge import linear_cka
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def sinkhorn_match(sims: torch.Tensor, temp: float = 0.04, n_iters: int = 12) -> torch.Tensor:
    """Entropic Optimal Transport (Sinkhorn-Knopp) in log-domain (~2ms, eliminates hubness!)."""
    log_P = sims / max(1e-4, temp)
    for _ in range(n_iters):
        log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)
        log_P = log_P - torch.logsumexp(log_P, dim=0, keepdim=True)
    return log_P


def eval_all_metrics(pred_val: torch.Tensor, Y_val: torch.Tensor) -> Tuple[float, float, float, float, float, float, float, float]:
    p, y = pred_val.float(), Y_val.float()
    val_cos = float(F.cosine_similarity(p, y, dim=-1).mean().item())
    val_cka = linear_cka(p, y)

    pc = F.normalize(p - p.mean(dim=0, keepdim=True), dim=-1)
    yc = F.normalize(y - y.mean(dim=0, keepdim=True), dim=-1)
    sims = pc @ yc.T
    n = sims.shape[0]
    lbl = torch.arange(n, device=sims.device)

    cos_t1 = float((sims.argmax(dim=-1) == lbl).float().mean().item())
    cos_t5 = float((sims.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())

    # CSLS
    r_p = sims.topk(10, dim=1).values.mean(dim=1, keepdim=True)
    r_y = sims.topk(10, dim=0).values.mean(dim=0, keepdim=True)
    csls = 2.0 * sims - r_p - r_y
    csls_t1 = float((csls.argmax(dim=-1) == lbl).float().mean().item())
    csls_t5 = float((csls.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())

    # Sinkhorn Optimal Transport
    ot = sinkhorn_match(sims, temp=0.04, n_iters=12)
    ot_t1 = float((ot.argmax(dim=-1) == lbl).float().mean().item())
    ot_t5 = float((ot.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return val_cos, val_cka, cos_t1, cos_t5, csls_t1, csls_t5, ot_t1, ot_t5


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" VECTOR TRANSFORMATION WAVE 3 (ANISOTROPIC + CASCADE + SINKHORN OT) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    H_t_all = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float()
    docs = load_all_local_docs(max_docs=H_t_all.shape[0])
    n_total, n_tr = min(2400, len(docs)), 2000

    tok = Tokenizer.from_file(str(TOK_PATH))
    model = SeiritsuFractalLM.from_pretrained(str(MINI_DIR), device=str(dev), dtype=dtype).eval()
    seqs = []
    for d in docs[:n_total]:
        ids = tok.encode(d).ids[:192]
        seqs.append(ids + [0] * (192 - len(ids)) if len(ids) < 192 else ids)
    seq_t = torch.tensor(seqs, dtype=torch.long)

    s_vecs = []
    for i in range(0, n_total, 32):
        b = seq_t[i : i + 32].to(dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(b, return_aux=False)["hidden_states"].float()
        mask = (b != 0).unsqueeze(-1).float()
        s_vecs.append((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
    H_s_all = torch.cat(s_vecs, dim=0)
    H_t_all = H_t_all[:n_total].to(dev)

    X_tr, X_va = H_t_all[:n_tr], H_t_all[n_tr:]
    Y_tr, Y_va = H_s_all[:n_tr], H_s_all[n_tr:]

    mu_x, mu_y = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
    Xn_tr = F.normalize(X_tr - mu_x, dim=-1)
    Xn_va = F.normalize(X_va - mu_x, dim=-1)
    Yc_tr = Y_tr - mu_y
    eye_n = torch.eye(n_tr, device=dev)

    def report(name: str, dt_ms: float, pred: torch.Tensor) -> None:
        vc, cka, ct1, ct5, lt1, lt5, ot1, ot5 = eval_all_metrics(pred, Y_va)
        print(
            f"[{name:29s}] {dt_ms:5.1f}ms | CKA={cka:.4f} | "
            f"Cos={ct1*100:4.1f}%/{ct5*100:4.1f}% | "
            f"CSLS={lt1*100:4.1f}%/{lt5*100:4.1f}% | "
            f"OT={ot1*100:4.1f}%/{ot5*100:4.1f}%"
        )

    # Precompute base L2 distances
    d1_tr = torch.cdist(Xn_tr, Xn_tr)
    d1_va = torch.cdist(Xn_va, Xn_tr)
    sig1 = float(d1_tr.median().item())

    # 0. Wave-2 Winner (Hybrid 3-Scale Laplace + Poly3, lam=0.06)
    t0 = time.perf_counter()
    Kl_tr = (torch.exp(-d1_tr / (0.25 * sig1)) + torch.exp(-d1_tr / sig1) + torch.exp(-d1_tr / (4.0 * sig1))) / 3.0
    Kl_va = (torch.exp(-d1_va / (0.25 * sig1)) + torch.exp(-d1_va / sig1) + torch.exp(-d1_va / (4.0 * sig1))) / 3.0
    Kp_tr = (Xn_tr @ Xn_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kp_va = (Xn_va @ Xn_tr.T + 0.5).pow(3) / (1.5 ** 3)
    K0_tr = 0.7 * Kl_tr + 0.3 * Kp_tr
    K0_va = 0.7 * Kl_va + 0.3 * Kp_va
    a0 = torch.linalg.solve(K0_tr + 0.06 * eye_n, Yc_tr)
    pred0 = K0_va @ a0 + mu_y
    report("0. Wave-2 Winner (lam=0.06)", (time.perf_counter() - t0) * 1000, pred0)

    # 1. Sharp 4-Scale Dyadic Laplace (`0.125s + 0.5s + 2s + 8s`, lam=0.015)
    t0 = time.perf_counter()
    K4_tr = sum(torch.exp(-d1_tr / (s * sig1)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    K4_va = sum(torch.exp(-d1_va / (s * sig1)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Kh4_tr = 0.75 * K4_tr + 0.25 * Kp_tr
    Kh4_va = 0.75 * K4_va + 0.25 * Kp_va
    a1 = torch.linalg.solve(Kh4_tr + 0.015 * eye_n, Yc_tr)
    pred1 = Kh4_va @ a1 + mu_y
    report("1. 4-Scale Dyadic (lam=0.015)", (time.perf_counter() - t0) * 1000, pred1)

    # 2. Anisotropic Relevance-Weighted Laplace (Focuses distance on student-relevant dims!)
    t0 = time.perf_counter()
    # Cross-covariance relevance per teacher dimension (ZERO backprop!)
    cov_xy = (Xn_tr.T @ F.normalize(Yc_tr, dim=-1)) / n_tr  # [d_x, d_y]
    dim_rel = cov_xy.norm(dim=-1)  # [d_x]
    dim_w = (dim_rel / dim_rel.mean().clamp(min=1e-6)).pow(0.75).unsqueeze(0)  # [1, d_x]
    Xw_tr = F.normalize(Xn_tr * dim_w, dim=-1)
    Xw_va = F.normalize(Xn_va * dim_w, dim=-1)
    dw_tr = torch.cdist(Xw_tr, Xw_tr)
    dw_va = torch.cdist(Xw_va, Xw_tr)
    sigw = float(dw_tr.median().item())
    Ka_tr = sum(torch.exp(-dw_tr / (s * sigw)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Ka_va = sum(torch.exp(-dw_va / (s * sigw)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Kpa_tr = (Xw_tr @ Xw_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kpa_va = (Xw_va @ Xw_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kaf_tr = 0.75 * Ka_tr + 0.25 * Kpa_tr
    Kaf_va = 0.75 * Ka_va + 0.25 * Kpa_va
    a2 = torch.linalg.solve(Kaf_tr + 0.015 * eye_n, Yc_tr)
    pred2 = Kaf_va @ a2 + mu_y
    report("2. Anisotropic 4-Scale Laplace", (time.perf_counter() - t0) * 1000, pred2)

    # 3. 2-Stage Kernel Cascade (Stage 1 LOO-Residual -> Stage 2 Joint `[X, pred_1]` Kernel!)
    t0 = time.perf_counter()
    # Exact Leave-One-Out (LOO) predictions from Stage 1 in ONE line (no overfitting in Stage 2!)
    K_inv = torch.linalg.inv(Kaf_tr + 0.02 * eye_n)
    alpha_s1 = K_inv @ Yc_tr
    loo_res = alpha_s1 / K_inv.diag().unsqueeze(-1).clamp(min=1e-6)  # Exact LOO residual!
    pred1_tr_loo = Yc_tr - loo_res
    pred1_va = Kaf_va @ alpha_s1

    # Stage 2 builds a kernel on the JOINT manifold `[Xw, normalize(pred1)]`!
    Z_tr = F.normalize(torch.cat([Xw_tr, 0.7 * F.normalize(pred1_tr_loo, dim=-1)], dim=-1), dim=-1)
    Z_va = F.normalize(torch.cat([Xw_va, 0.7 * F.normalize(pred1_va, dim=-1)], dim=-1), dim=-1)
    dz_tr = torch.cdist(Z_tr, Z_tr)
    dz_va = torch.cdist(Z_va, Z_tr)
    sigz = float(dz_tr.median().item())
    Kz_tr = sum(torch.exp(-dz_tr / (s * sigz)) for s in (0.125, 0.5, 2.0)) / 3.0
    Kz_va = sum(torch.exp(-dz_va / (s * sigz)) for s in (0.125, 0.5, 2.0)) / 3.0
    a_s2 = torch.linalg.solve(Kz_tr + 0.08 * eye_n, loo_res)
    pred3 = pred1_va + (Kz_va @ a_s2) + mu_y
    report("3. 2-Stage LOO Kernel Cascade", (time.perf_counter() - t0) * 1000, pred3)
    print("==========================================================================")


if __name__ == "__main__":
    main()
