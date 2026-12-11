"""Vector Transformation Research Wave 2: Fractal Multi-Scale Kernels, Laplace (NTK-Equivalent)
Kernels, Spherical Targets & CSLS Hubness Removal (ZERO Backprop!) on RTX 5060 Ti.

Builds directly on Wave 1's breakthrough (`Exact Dual RBF Kernel`: CKA=0.9709, Top-1=6.7% = 9.6x linear)
on the exact same 2,000 train / 400 UNSEEN val cross-architecture (1.5B 151K -> 52M 49K) split!

Tests:
  0. Wave-1 Winner (Single RBF)
  1. Fractal Multi-Scale RBF (`0.25*s + 1.0*s + 4.0*s`)
  2. Exact Dual Laplace Kernel (`exp(-||x-y|| / sigma)`, theoretically equivalent to infinite-width ReLU NTK!)
  3. Fractal Multi-Scale Laplace (`0.25*s + 1.0*s + 4.0*s`)
  4. Spherical-Target Multi-Scale Laplace (predicts unit-sphere direction directly!)
  5. Hybrid Multi-Scale Laplace + Poly-3 Kernel
  + Evaluates BOTH raw Cosine Retrieval AND CSLS (Cross-Domain Similarity Local Scaling)!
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


def eval_with_csls(pred_val: torch.Tensor, Y_val: torch.Tensor, k_csls: int = 10) -> Tuple[float, float, float, float, float, float]:
    """Returns (ValCos, ValCKA, Cos-Top1, Cos-Top5, CSLS-Top1, CSLS-Top5)."""
    p = pred_val.float()
    y = Y_val.float()
    val_cos = float(F.cosine_similarity(p, y, dim=-1).mean().item())
    val_cka = linear_cka(p, y)

    pc = F.normalize(p - p.mean(dim=0, keepdim=True), dim=-1)
    yc = F.normalize(y - y.mean(dim=0, keepdim=True), dim=-1)
    sims = pc @ yc.T  # [N, N]
    n = sims.shape[0]
    lbl = torch.arange(n, device=sims.device)

    cos_t1 = float((sims.argmax(dim=-1) == lbl).float().mean().item())
    cos_t5 = float((sims.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())

    # CSLS (Cross-Domain Similarity Local Scaling): removes hubness in high-dim spaces!
    r_p = sims.topk(k_csls, dim=1).values.mean(dim=1, keepdim=True)  # [N, 1]
    r_y = sims.topk(k_csls, dim=0).values.mean(dim=0, keepdim=True)  # [1, N]
    csls_sims = 2.0 * sims - r_p - r_y
    csls_t1 = float((csls_sims.argmax(dim=-1) == lbl).float().mean().item())
    csls_t5 = float((csls_sims.topk(5, dim=-1).indices == lbl.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return val_cos, val_cka, cos_t1, cos_t5, csls_t1, csls_t5


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" VECTOR TRANSFORMATION WAVE 2 (FRACTAL MULTI-SCALE + LAPLACE + CSLS) on {torch.cuda.get_device_name(0)}")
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
    Yn_tr = F.normalize(Yc_tr, dim=-1)
    y_rad = float(Yc_tr.norm(dim=-1).mean().item())
    eye_n = torch.eye(n_tr, device=dev)

    # Precompute Euclidean distances once
    d1_tr = torch.cdist(Xn_tr, Xn_tr)  # L2 distance
    d1_va = torch.cdist(Xn_va, Xn_tr)
    d2_tr = d1_tr.pow(2)
    d2_va = d1_va.pow(2)
    sig1 = float(d1_tr.median().item())
    sig2 = float(d2_tr.median().item())

    def report(name: str, dt_ms: float, pred: torch.Tensor) -> None:
        vc, cka, ct1, ct5, lt1, lt5 = eval_with_csls(pred, Y_va)
        print(
            f"[{name:30s}] {dt_ms:5.1f}ms | Cos={vc:.4f} | CKA={cka:.4f} | "
            f"Cos T1={ct1*100:4.1f}% T5={ct5*100:4.1f}% | "
            f"CSLS T1={lt1*100:4.1f}% T5={lt5*100:4.1f}%"
        )

    # 0. Wave-1 Winner: Single RBF
    t0 = time.perf_counter()
    K_tr = torch.exp(-d2_tr / sig2)
    K_va = torch.exp(-d2_va / sig2)
    a = torch.linalg.solve(K_tr + 0.15 * eye_n, Yc_tr)
    report("0. Wave-1 Winner (Single RBF)", (time.perf_counter() - t0) * 1000, K_va @ a + mu_y)

    # 1. Fractal Multi-Scale RBF (0.25*s + 1.0*s + 4.0*s)
    t0 = time.perf_counter()
    K_tr = (torch.exp(-d2_tr / (0.25 * sig2)) + torch.exp(-d2_tr / sig2) + torch.exp(-d2_tr / (4.0 * sig2))) / 3.0
    K_va = (torch.exp(-d2_va / (0.25 * sig2)) + torch.exp(-d2_va / sig2) + torch.exp(-d2_va / (4.0 * sig2))) / 3.0
    a = torch.linalg.solve(K_tr + 0.10 * eye_n, Yc_tr)
    report("1. Fractal Multi-Scale RBF", (time.perf_counter() - t0) * 1000, K_va @ a + mu_y)

    # 2. Exact Dual Laplace Kernel (NTK-Equivalent!)
    t0 = time.perf_counter()
    K_tr = torch.exp(-d1_tr / sig1)
    K_va = torch.exp(-d1_va / sig1)
    a = torch.linalg.solve(K_tr + 0.08 * eye_n, Yc_tr)
    report("2. Exact Dual Laplace (NTK)", (time.perf_counter() - t0) * 1000, K_va @ a + mu_y)

    # 3. Fractal Multi-Scale Laplace (0.25*s + 1.0*s + 4.0*s)
    t0 = time.perf_counter()
    K_tr = (torch.exp(-d1_tr / (0.25 * sig1)) + torch.exp(-d1_tr / sig1) + torch.exp(-d1_tr / (4.0 * sig1))) / 3.0
    K_va = (torch.exp(-d1_va / (0.25 * sig1)) + torch.exp(-d1_va / sig1) + torch.exp(-d1_va / (4.0 * sig1))) / 3.0
    a = torch.linalg.solve(K_tr + 0.06 * eye_n, Yc_tr)
    report("3. Fractal Multi-Scale Laplace", (time.perf_counter() - t0) * 1000, K_va @ a + mu_y)

    # 4. Spherical-Target Multi-Scale Laplace
    t0 = time.perf_counter()
    a_sph = torch.linalg.solve(K_tr + 0.06 * eye_n, Yn_tr)
    report("4. Spherical MultiScale Laplace", (time.perf_counter() - t0) * 1000, (K_va @ a_sph) * y_rad + mu_y)

    # 5. Hybrid Fractal Laplace + Poly-3 Kernel
    t0 = time.perf_counter()
    Kp_tr = (Xn_tr @ Xn_tr.T + 0.5).pow(3)
    Kp_va = (Xn_va @ Xn_tr.T + 0.5).pow(3)
    Kp_tr = Kp_tr / Kp_tr.diag().mean()
    Kp_va = Kp_va / (1.5 ** 3)
    Kh_tr = 0.7 * K_tr + 0.3 * Kp_tr
    Kh_va = 0.7 * K_va + 0.3 * Kp_va
    a_h = torch.linalg.solve(Kh_tr + 0.06 * eye_n, Yc_tr)
    report("5. Hybrid FractalLaplace+Poly3", (time.perf_counter() - t0) * 1000, Kh_va @ a_h + mu_y)
    print("==========================================================================")


if __name__ == "__main__":
    main()
