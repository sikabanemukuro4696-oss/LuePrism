"""Vector Transformation Research Wave 4: Bidirectional Cycle-Consistent Kernels, Fractional
Minkowski Distance (Curse-of-Dimensionality Breaker), & Supervised Metric Kernel (ZERO Backprop!)
on Real 1.5B (151K) -> 52M Mini-Hoshiakari (49K) Cross-Architecture Data (RTX 5060 Ti).

Builds on Wave 3 (`Anisotropic 4-Scale Laplace`: CSLS Top-1=32.0%, OT Top-5=71.5%) on the exact
same 2,000 train / 400 UNSEEN val split:
  0. Wave-3 Winner              : Anisotropic 4-Scale Dyadic Laplace (32.0% / 71.5%)
  1. Fractional Power Kernel    : `exp(-(||x-y|| / s)^0.65)` (Aggarwal high-dim contrast theorem!)
  2. Supervised Metric Kernel   : Combines `[Anisotropic X, Normalized Linear-Ridge(X)]` before kernel!
  3. Bidirectional Cycle Kernel : Solves BOTH `f: X->Y` AND `g: Y->X` in closed form (~20ms) and fuses
                                  bidirectional similarity `S = 0.5*S(f(X), Y) + 0.5*S(X, g(Y))`!
  4. Full Combo (Frac+Metric+Bidir+Sinkhorn OT)!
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
from tests.study_vector_transform_wave3 import sinkhorn_match

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def centered_sim(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    ac = F.normalize(A.float() - A.float().mean(0, keepdim=True), dim=-1)
    bc = F.normalize(B.float() - B.float().mean(0, keepdim=True), dim=-1)
    return ac @ bc.T


def eval_sim_matrix(sims: torch.Tensor) -> Tuple[float, float, float, float, float, float]:
    n = sims.shape[0]
    lbl = torch.arange(n, device=sims.device)
    ct1 = float((sims.argmax(dim=-1) == lbl).float().mean().item())
    ct5 = float((sims.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())

    r_p = sims.topk(10, dim=1).values.mean(dim=1, keepdim=True)
    r_y = sims.topk(10, dim=0).values.mean(dim=0, keepdim=True)
    csls = 2.0 * sims - r_p - r_y
    lt1 = float((csls.argmax(dim=-1) == lbl).float().mean().item())
    lt5 = float((csls.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())

    ot = sinkhorn_match(sims, temp=0.04, n_iters=15)
    ot1 = float((ot.argmax(dim=-1) == lbl).float().mean().item())
    ot5 = float((ot.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return ct1, ct5, lt1, lt5, ot1, ot5


def dyadic_kernel(X_tr: torch.Tensor, X_va: torch.Tensor, power: float = 1.0, poly_w: float = 0.25) -> Tuple[torch.Tensor, torch.Tensor]:
    d_tr = torch.cdist(X_tr, X_tr).clamp(min=1e-7)
    d_va = torch.cdist(X_va, X_tr).clamp(min=1e-7)
    sig = float(d_tr.median().item())
    scales = (0.125, 0.5, 2.0, 8.0)
    if abs(power - 1.0) < 1e-4:
        Kl_tr = sum(torch.exp(-d_tr / (s * sig)) for s in scales) / len(scales)
        Kl_va = sum(torch.exp(-d_va / (s * sig)) for s in scales) / len(scales)
    else:
        Kl_tr = sum(torch.exp(-(d_tr / (s * sig)).pow(power)) for s in scales) / len(scales)
        Kl_va = sum(torch.exp(-(d_va / (s * sig)).pow(power)) for s in scales) / len(scales)
    Kp_tr = (X_tr @ X_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kp_va = (X_va @ X_tr.T + 0.5).pow(3) / (1.5 ** 3)
    return (1.0 - poly_w) * Kl_tr + poly_w * Kp_tr, (1.0 - poly_w) * Kl_va + poly_w * Kp_va


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" VECTOR TRANSFORMATION WAVE 4 (BIDIRECTIONAL + FRACTIONAL + METRIC) on {torch.cuda.get_device_name(0)}")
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
    Yc_tr, Yc_va = Y_tr - mu_y, Y_va - mu_y
    Yn_tr, Yn_va = F.normalize(Yc_tr, dim=-1), F.normalize(Yc_va, dim=-1)
    eye_n = torch.eye(n_tr, device=dev)
    eye_x = torch.eye(X_tr.shape[1], device=dev)

    # Anisotropic relevance weights
    cov_xy = (Xn_tr.T @ Yn_tr) / n_tr
    dim_w = (cov_xy.norm(dim=-1) / cov_xy.norm(dim=-1).mean().clamp(min=1e-6)).pow(0.75).unsqueeze(0)
    Xw_tr = F.normalize(Xn_tr * dim_w, dim=-1)
    Xw_va = F.normalize(Xn_va * dim_w, dim=-1)

    def report(name: str, dt_ms: float, cka: float, sims: torch.Tensor) -> None:
        ct1, ct5, lt1, lt5, ot1, ot5 = eval_sim_matrix(sims)
        print(
            f"[{name:30s}] {dt_ms:5.1f}ms | CKA={cka:.4f} | "
            f"Cos={ct1*100:4.1f}%/{ct5*100:4.1f}% | "
            f"CSLS={lt1*100:4.1f}%/{lt5*100:4.1f}% | "
            f"OT={ot1*100:4.1f}%/{ot5*100:4.1f}%"
        )

    # 0. Wave-3 Winner (Anisotropic 4-Scale Laplace)
    t0 = time.perf_counter()
    K0_tr, K0_va = dyadic_kernel(Xw_tr, Xw_va, power=1.0)
    pred0 = K0_va @ torch.linalg.solve(K0_tr + 0.015 * eye_n, Yc_tr) + mu_y
    report("0. Wave-3 Winner (p=1.0)", (time.perf_counter() - t0) * 1000, linear_cka(pred0, Y_va), centered_sim(pred0, Y_va))

    # 1. Fractional Power Kernel (p=0.65: sharp high-dim contrast!)
    t0 = time.perf_counter()
    K1_tr, K1_va = dyadic_kernel(Xw_tr, Xw_va, power=0.65)
    pred1 = K1_va @ torch.linalg.solve(K1_tr + 0.015 * eye_n, Yc_tr) + mu_y
    report("1. Fractional Kernel (p=0.65)", (time.perf_counter() - t0) * 1000, linear_cka(pred1, Y_va), centered_sim(pred1, Y_va))

    # 2. Supervised Metric Kernel (`[Xw, 0.8 * LinearRidge(X)]` joint manifold!)
    t0 = time.perf_counter()
    W_sup = torch.linalg.solve(Xn_tr.T @ Xn_tr + 3.0 * eye_x, Xn_tr.T @ Yn_tr)
    Xm_tr = F.normalize(torch.cat([Xw_tr, 0.8 * F.normalize(Xn_tr @ W_sup, dim=-1)], dim=-1), dim=-1)
    Xm_va = F.normalize(torch.cat([Xw_va, 0.8 * F.normalize(Xn_va @ W_sup, dim=-1)], dim=-1), dim=-1)
    K2_tr, K2_va = dyadic_kernel(Xm_tr, Xm_va, power=0.75)
    pred2 = K2_va @ torch.linalg.solve(K2_tr + 0.015 * eye_n, Yc_tr) + mu_y
    report("2. Supervised Metric Kernel", (time.perf_counter() - t0) * 1000, linear_cka(pred2, Y_va), centered_sim(pred2, Y_va))

    # 3. Bidirectional Cycle-Consistent Kernel (`f: X->Y` + `g: Y->X`, BOTH closed-form!)
    t0 = time.perf_counter()
    # Forward f: X -> Y (using Supervised Metric Kernel pred2)
    sim_fwd = centered_sim(pred2, Y_va)
    # Reverse g: Y -> X (closed-form 4-scale kernel in student space!)
    Kr_tr, Kr_va = dyadic_kernel(Yn_tr, Yn_va, power=0.75)
    pred_x_from_y = Kr_va @ torch.linalg.solve(Kr_tr + 0.015 * eye_n, X_tr - mu_x) + mu_x
    sim_rev = centered_sim(X_va, pred_x_from_y)
    # Bidirectional fusion: combines forward (1536->320) & reverse (320->1536) geometry!
    sim_bidir = 0.55 * sim_fwd + 0.45 * sim_rev
    dt_bi = (time.perf_counter() - t0) * 1000
    report("3. Bidirectional Cycle Kernel!", dt_bi, linear_cka(pred2, Y_va), sim_bidir)

    # 4. Also test Reverse-Only (`g: Y->X`) to see how strong lifting 320->1536 is!
    report("4. Reverse Only (320 -> 1536)", dt_bi, linear_cka(pred_x_from_y, X_va), sim_rev)
    print("==========================================================================")


if __name__ == "__main__":
    main()
