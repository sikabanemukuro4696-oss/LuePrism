"""Vector Transformation Research Wave 1: Breaking the Linear Barrier (ZERO Backprop, Millisecond-Scale!)
on Real Cross-Architecture / Cross-Tokenizer Data (RTX 5060 Ti).

Uses the cached REAL 1.5B `Tomoshibi3LevelPHOTON` (151,936 vocab, d=1536) vectors across 2,400
curated JP+EN+Code docs mapped to `Mini-Hoshiakari` (49,152 vocab, d=320) — 2,000 train anchors,
400 STRICTLY UNSEEN held-out validation docs (random Top-1 = 0.25%, Top-5 = 1.25%!).

Compares 6 closed-form (ZERO-backprop) Vector Transformation Families:
  0. Linear Ridge (Baseline)         : (X^T X + lam I)^-1 X^T Y
  1. L2-Norm Centered Ridge          : Spherical manifold alignment (unit-sphere + centering)
  2. Whitened-CCA (Spectral Align)   : ZCA-whitened canonical correlation (equalizes rare semantic axes!)
  3. Exact Dual Cosine-Poly Kernel   : Closed-form polynomial kernel (degree 2 & 3) in dual space
  4. Exact Dual RBF Kernel Ridge     : Exact infinite-dimensional Hilbert space optimum (K(X,X)+lam I)^-1 Y!
  5. Hybrid Linear + RBF Residual    : Linear Ridge global map + Exact RBF Kernel residual correction!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.alignment.optimal_vector_bridge import linear_cka
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def eval_predictions(pred_val: torch.Tensor, Y_val: torch.Tensor) -> Tuple[float, float, float, float, float]:
    """Returns (ValCos, ValCKA, Top1, Top5, Top10) on strictly unseen held-out docs."""
    p = pred_val.float()
    y = Y_val.float()
    val_cos = float(F.cosine_similarity(p, y, dim=-1).mean().item())
    val_cka = linear_cka(p, y)
    # Centered spherical cosine retrieval (eliminates mean-vector hubness!)
    pc = F.normalize(p - p.mean(dim=0, keepdim=True), dim=-1)
    yc = F.normalize(y - y.mean(dim=0, keepdim=True), dim=-1)
    sims = pc @ yc.T  # [N_val, N_val]
    n = sims.shape[0]
    lbl = torch.arange(n, device=sims.device)
    top1 = float((sims.argmax(dim=-1) == lbl).float().mean().item())
    top5 = float((sims.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())
    top10 = float((sims.topk(10, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return val_cos, val_cka, top1, top5, top10


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" VECTOR TRANSFORMATION RESEARCH WAVE 1 (1.5B 151K -> 52M 49K) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    # Load cached 3200 REAL 1.5B teacher vectors (0.1s!)
    H_t_all = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float()
    docs = load_all_local_docs(max_docs=H_t_all.shape[0])
    n_total = min(2400, len(docs))
    n_tr = 2000
    n_va = n_total - n_tr  # 400 strictly unseen validation docs!

    # Extract Mini-Hoshiakari student vectors
    tok = Tokenizer.from_file(str(TOK_PATH))
    model = SeiritsuFractalLM.from_pretrained(str(MINI_DIR), device=str(dev), dtype=dtype).eval()
    seqs = []
    for d in docs[:n_total]:
        ids = tok.encode(d).ids[:192]
        if len(ids) < 192:
            ids = ids + [0] * (192 - len(ids))
        seqs.append(ids)
    seq_t = torch.tensor(seqs, dtype=torch.long)

    s_vecs = []
    for i in range(0, n_total, 32):
        b = seq_t[i : i + 32].to(dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(b, return_aux=False)["hidden_states"].float()
        mask = (b != 0).unsqueeze(-1).float()
        s_vecs.append((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
    H_s_all = torch.cat(s_vecs, dim=0)  # [2400, 320] on GPU
    H_t_all = H_t_all[:n_total].to(dev)  # [2400, 1536] on GPU

    X_tr, X_va = H_t_all[:n_tr], H_t_all[n_tr:]
    Y_tr, Y_va = H_s_all[:n_tr], H_s_all[n_tr:]
    print(f"Dataset: {n_tr} train anchors, {n_va} UNSEEN val docs (Random Top-1 = {100/n_va:.2f}%, Top-5 = {500/n_va:.2f}%)\n")

    mu_x, mu_y = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
    Xc_tr, Xc_va = X_tr - mu_x, X_va - mu_x
    Yc_tr, Yc_va = Y_tr - mu_y, Y_va - mu_y
    d_x, d_y = X_tr.shape[1], Y_tr.shape[1]
    eye_x = torch.eye(d_x, device=dev)
    eye_n = torch.eye(n_tr, device=dev)

    def report(name: str, dt_ms: float, pred: torch.Tensor) -> None:
        vc, cka, t1, t5, t10 = eval_predictions(pred, Y_va)
        print(
            f"[{name:30s}] Fit={dt_ms:6.1f}ms | ValCos={vc:.4f} | CKA={cka:.4f} | "
            f"Top-1={t1*100:5.1f}% | Top-5={t5*100:5.1f}% | Top-10={t10*100:5.1f}%"
        )

    # ------------------------------------------------------------------
    # 0. Linear Ridge (Baseline)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    W0 = torch.linalg.solve(Xc_tr.T @ Xc_tr + 50.0 * eye_x, Xc_tr.T @ Yc_tr)
    pred0 = Xc_va @ W0 + mu_y
    report("0. Linear Ridge (Baseline)", (time.perf_counter() - t0) * 1000.0, pred0)

    # ------------------------------------------------------------------
    # 1. Spherical (L2-Normalized) Centered Ridge
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    Xn_tr, Xn_va = F.normalize(Xc_tr, dim=-1), F.normalize(Xc_va, dim=-1)
    Yn_tr = F.normalize(Yc_tr, dim=-1)
    W1 = torch.linalg.solve(Xn_tr.T @ Xn_tr + 2.0 * eye_x, Xn_tr.T @ Yn_tr)
    pred1 = (Xn_va @ W1) * Yc_tr.norm(dim=-1).mean() + mu_y
    report("1. Spherical Normalized Ridge", (time.perf_counter() - t0) * 1000.0, pred1)

    # ------------------------------------------------------------------
    # 2. Whitened-CCA (ZCA Spectral Alignment)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    # ZCA whiten Xc_tr & Yc_tr with regularization so rare semantic axes get equal weight!
    Cx = (Xc_tr.T @ Xc_tr) / n_tr + 0.5 * eye_x
    Cy = (Yc_tr.T @ Yc_tr) / n_tr + 0.05 * torch.eye(d_y, device=dev)
    ex, Vx = torch.linalg.eigh(Cx)
    ey, Vy = torch.linalg.eigh(Cy)
    inv_sqrt_Cx = Vx @ torch.diag(ex.clamp(min=1e-5).rsqrt()) @ Vx.T
    inv_sqrt_Cy = Vy @ torch.diag(ey.clamp(min=1e-5).rsqrt()) @ Vy.T
    sqrt_Cy = Vy @ torch.diag(ey.clamp(min=1e-5).sqrt()) @ Vy.T

    Xw_tr = Xc_tr @ inv_sqrt_Cx
    Yw_tr = Yc_tr @ inv_sqrt_Cy
    U, S_cca, Vh = torch.linalg.svd((Xw_tr.T @ Yw_tr) / n_tr, full_matrices=False)
    # Optimal CCA mapping: X -> whiten -> rotate -> scale by canonical correlation -> unwhiten to Y!
    W_cca = inv_sqrt_Cx @ U @ torch.diag(S_cca) @ Vh @ sqrt_Cy
    pred2 = Xc_va @ W_cca + mu_y
    report("2. Whitened-CCA (Spectral)", (time.perf_counter() - t0) * 1000.0, pred2)

    # ------------------------------------------------------------------
    # 3. Exact Dual Cosine-Polynomial Kernel Ridge (degree=3)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    K_tr_poly = (Xn_tr @ Xn_tr.T + 0.5).pow(3)
    K_va_poly = (Xn_va @ Xn_tr.T + 0.5).pow(3)
    alpha_poly = torch.linalg.solve(K_tr_poly + 1.5 * eye_n, Yc_tr)
    pred3 = K_va_poly @ alpha_poly + mu_y
    report("3. Exact Dual Poly-3 Kernel", (time.perf_counter() - t0) * 1000.0, pred3)

    # ------------------------------------------------------------------
    # 4. Exact Dual RBF (Gaussian) Kernel Ridge (Infinite-Dim Hilbert Optimum!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    dist_tr = torch.cdist(Xn_tr, Xn_tr).pow(2)
    sigma2 = float(dist_tr.median().item())
    K_tr_rbf = torch.exp(-dist_tr / max(1e-5, sigma2))
    dist_va = torch.cdist(Xn_va, Xn_tr).pow(2)
    K_va_rbf = torch.exp(-dist_va / max(1e-5, sigma2))
    alpha_rbf = torch.linalg.solve(K_tr_rbf + 0.15 * eye_n, Yc_tr)
    pred4 = K_va_rbf @ alpha_rbf + mu_y
    report("4. Exact Dual RBF Kernel", (time.perf_counter() - t0) * 1000.0, pred4)

    # ------------------------------------------------------------------
    # 5. Hybrid Spherical-Linear + Exact RBF Residual (Best of Global + Local!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    W_lin = torch.linalg.solve(Xn_tr.T @ Xn_tr + 2.0 * eye_x, Xn_tr.T @ Yc_tr)
    res_tr = Yc_tr - Xn_tr @ W_lin
    alpha_res = torch.linalg.solve(K_tr_rbf + 0.35 * eye_n, res_tr)
    pred5 = (Xn_va @ W_lin) + (K_va_rbf @ alpha_res) + mu_y
    report("5. Hybrid Linear + RBF Resid", (time.perf_counter() - t0) * 1000.0, pred5)
    print("==========================================================================")


if __name__ == "__main__":
    main()
