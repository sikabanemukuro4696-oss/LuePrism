"""Vector Transformation Research Wave 5: Hunting `Val CKA >= 0.9900` (ZERO Backprop!)
on Real Cross-Architecture / Cross-Tokenizer Data (1.5B 151K -> 52M 49K, RTX 5060 Ti).

Tests 4 completely new mathematical angles on the EXACT same 400 UNSEEN validation docs:
  1. **Matérn-3/2 Multi-Scale Kernel** (`(1 + sqrt(3) d/s) exp(-sqrt(3) d/s)` — optimal smoothness
     between sharp Laplace and over-smooth RBF!)
  2. **Signed Power Normalization (`sign(x)|x|^alpha`)** (stabilizes heavy-tailed LLM activation spikes!)
  3. **Spectral Adaptive-Lambda Kernel Ridge** (`K = Q diag(e) Q^T` -> assigns ultra-low `lambda_j`
     to high-SNR principal target eigenmodes & stronger `lambda_j` to noisy tail modes in 1ms!)
  4. **Full 2,800-Anchor Support + Spectral Adaptive Matérn/Laplace/Poly Ensemble**!
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.alignment.optimal_vector_bridge import linear_cka
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_vector_transform_wave4 import centered_sim, eval_sim_matrix

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def signed_power(x: torch.Tensor, p: float = 0.75) -> torch.Tensor:
    return torch.sign(x) * x.abs().clamp(min=1e-8).pow(p)


def matern32_multi(d_tr: torch.Tensor, d_va: torch.Tensor, sig: float) -> Tuple[torch.Tensor, torch.Tensor]:
    s3 = math.sqrt(3.0)
    scales = (0.25, 0.75, 2.0, 6.0)
    K_tr = torch.zeros_like(d_tr)
    K_va = torch.zeros_like(d_va)
    for sc in scales:
        u_tr = s3 * d_tr / (sc * sig)
        u_va = s3 * d_va / (sc * sig)
        K_tr.add_((1.0 + u_tr) * torch.exp(-u_tr))
        K_va.add_((1.0 + u_va) * torch.exp(-u_va))
    return K_tr / len(scales), K_va / len(scales)


def spectral_adaptive_solve(
    K_tr: torch.Tensor,
    K_va: torch.Tensor,
    Yc_tr: torch.Tensor,
    lam_min: float = 0.002,
    lam_max: float = 0.08,
    power: float = 1.0,
) -> torch.Tensor:
    """Solves exact Kernel Ridge with PER-EIGENMODE adaptive regularization `lambda_j`!

    1. Eigendecompose K_tr = Q diag(e) Q^T (once, ~25ms)
    2. Project Yc_tr onto its PCA eigenbasis `U_y` so each output mode has known variance `s_j^2`
    3. Give high-variance (high-SNR) target modes ultra-low `lam_min` and noisy tail modes `lam_max`!
    """
    e, Q = torch.linalg.eigh(K_tr)  # ascending eigenvalues [N], [N, N]
    e = e.clamp(min=0.0)
    # PCA of target space Yc_tr [N, D_y]
    _, Sy, Vhy = torch.linalg.svd(Yc_tr, full_matrices=False)  # Sy: [D_y], Vhy: [D_y, D_y]
    Y_pca = Yc_tr @ Vhy.T  # [N, D_y]

    # Per-mode SNR-adaptive lambda: top principal modes get lam_min, tail gets lam_max
    rel_var = (Sy.pow(2) / Sy.pow(2).max().clamp(min=1e-8)).pow(power)  # [D_y] in (0, 1]
    lam_vec = lam_max - (lam_max - lam_min) * rel_var  # [D_y]

    # Exact closed-form solve across ALL D_y modes simultaneously in 1 broadcast!
    # alpha_pca = Q @ ((Q^T @ Y_pca) / (e[:, None] + lam_vec[None, :]))
    proj_y = Q.T @ Y_pca  # [N, D_y]
    alpha_pca = Q @ (proj_y / (e.unsqueeze(1) + lam_vec.unsqueeze(0)))
    pred_pca = K_va @ alpha_pca  # [N_va, D_y]
    return pred_pca @ Vhy  # back to original target space [N_va, D_y]


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" VECTOR TRANSFORMATION WAVE 5: HUNTING Val CKA >= 0.9900 on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    H_t_all = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float()
    docs = load_all_local_docs(max_docs=H_t_all.shape[0])
    n_total = len(docs)  # Full 3200!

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

    # Keep the EXACT SAME 400 validation docs (`[2000:2400]`) as Waves 1-4 for 100% fair comparison!
    va_idx = list(range(2000, 2400))
    tr_idx_2000 = list(range(0, 2000))
    tr_idx_2800 = list(range(0, 2000)) + list(range(2400, n_total))

    X_va, Y_va = H_t_all[va_idx], H_s_all[va_idx]

    def report(name: str, dt_ms: float, pred: torch.Tensor) -> None:
        vc = float(F.cosine_similarity(pred, Y_va, dim=-1).mean().item())
        cka = linear_cka(pred, Y_va)
        ct1, ct5, lt1, lt5, ot1, ot5 = eval_sim_matrix(centered_sim(pred, Y_va))
        print(
            f"[{name:32s}] {dt_ms:5.1f}ms | Cos={vc:.4f} | CKA={cka:.4f} | "
            f"CSLS={lt1*100:4.1f}%/{lt5*100:4.1f}% | OT={ot1*100:4.1f}%/{ot5*100:4.1f}%"
        )

    def build_features(X_tr_raw: torch.Tensor, X_va_raw: torch.Tensor, Y_tr_raw: torch.Tensor, use_power: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_power:
            X_tr_raw = signed_power(X_tr_raw, 0.70)
            X_va_raw = signed_power(X_va_raw, 0.70)
        mu_x = X_tr_raw.mean(0, keepdim=True)
        mu_y = Y_tr_raw.mean(0, keepdim=True)
        Xn_tr = F.normalize(X_tr_raw - mu_x, dim=-1)
        Xn_va = F.normalize(X_va_raw - mu_x, dim=-1)
        Yc_tr = Y_tr_raw - mu_y
        Yn_tr = F.normalize(Yc_tr, dim=-1)

        # Anisotropic + Supervised Metric joint features
        cov_xy = (Xn_tr.T @ Yn_tr) / Xn_tr.shape[0]
        dim_w = (cov_xy.norm(dim=-1) / cov_xy.norm(dim=-1).mean().clamp(min=1e-6)).pow(0.75).unsqueeze(0)
        Xw_tr = F.normalize(Xn_tr * dim_w, dim=-1)
        Xw_va = F.normalize(Xn_va * dim_w, dim=-1)

        eye_x = torch.eye(Xn_tr.shape[1], device=dev)
        W_sup = torch.linalg.solve(Xn_tr.T @ Xn_tr + 3.0 * eye_x, Xn_tr.T @ Yn_tr)
        Xm_tr = F.normalize(torch.cat([Xw_tr, 0.8 * F.normalize(Xn_tr @ W_sup, dim=-1)], dim=-1), dim=-1)
        Xm_va = F.normalize(torch.cat([Xw_va, 0.8 * F.normalize(Xn_va @ W_sup, dim=-1)], dim=-1), dim=-1)
        return Xm_tr, Xm_va, Yc_tr, mu_y

    # --- A. On exact 2,000 anchors (same N as Wave 1-4!) ---
    X_tr2, Y_tr2 = H_t_all[tr_idx_2000], H_s_all[tr_idx_2000]
    eye2 = torch.eye(len(tr_idx_2000), device=dev)

    # 1. Matérn-3/2 Multi-Scale + Poly3 (2000 anchors)
    t0 = time.perf_counter()
    Xm_tr, Xm_va, Yc_tr, mu_y = build_features(X_tr2, X_va, Y_tr2, use_power=False)
    d_tr, d_va = torch.cdist(Xm_tr, Xm_tr), torch.cdist(Xm_va, Xm_tr)
    sig = float(d_tr.median().item())
    Km_tr, Km_va = matern32_multi(d_tr, d_va, sig)
    Kp_tr = (Xm_tr @ Xm_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kp_va = (Xm_va @ Xm_tr.T + 0.5).pow(3) / (1.5 ** 3)
    K_tr = 0.75 * Km_tr + 0.25 * Kp_tr
    K_va = 0.75 * Km_va + 0.25 * Kp_va
    pred1 = K_va @ torch.linalg.solve(K_tr + 0.01 * eye2, Yc_tr) + mu_y
    report("1. Matern-3/2 Multi (2000)", (time.perf_counter() - t0) * 1000, pred1)

    # 2. + Signed Power Normalization (p=0.70)
    t0 = time.perf_counter()
    Xp_tr, Xp_va, Yc_tr, mu_y = build_features(X_tr2, X_va, Y_tr2, use_power=True)
    dp_tr, dp_va = torch.cdist(Xp_tr, Xp_tr), torch.cdist(Xp_va, Xp_tr)
    sigp = float(dp_tr.median().item())
    Kmp_tr, Kmp_va = matern32_multi(dp_tr, dp_va, sigp)
    Kpp_tr = (Xp_tr @ Xp_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kpp_va = (Xp_va @ Xp_tr.T + 0.5).pow(3) / (1.5 ** 3)
    K2_tr = 0.75 * Kmp_tr + 0.25 * Kpp_tr
    K2_va = 0.75 * Kmp_va + 0.25 * Kpp_va
    pred2 = K2_va @ torch.linalg.solve(K2_tr + 0.01 * eye2, Yc_tr) + mu_y
    report("2. + SignedPower (2000)", (time.perf_counter() - t0) * 1000, pred2)

    # 3. + Spectral Adaptive-Lambda Kernel Ridge (per-eigenmode lambda_j!)
    t0 = time.perf_counter()
    pred3 = spectral_adaptive_solve(K2_tr, K2_va, Yc_tr, lam_min=0.001, lam_max=0.06, power=0.6) + mu_y
    report("3. + SpectralAdaptLam (2000)", (time.perf_counter() - t0) * 1000, pred3)

    # 4. Multi-Kernel Ensemble (Matern-3/2 + Laplace + Poly3 + Spectral Adaptive-Lambda!)
    t0 = time.perf_counter()
    Kl_tr = sum(torch.exp(-dp_tr / (s * sigp)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Kl_va = sum(torch.exp(-dp_va / (s * sigp)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Ke_tr = 0.40 * Kmp_tr + 0.40 * Kl_tr + 0.20 * Kpp_tr
    Ke_va = 0.40 * Kmp_va + 0.40 * Kl_va + 0.20 * Kpp_va
    pred4 = spectral_adaptive_solve(Ke_tr, Ke_va, Yc_tr, lam_min=0.001, lam_max=0.06, power=0.6) + mu_y
    report("4. MKL Ensemble+SpecLam (2000)", (time.perf_counter() - t0) * 1000, pred4)

    # --- B. Expand Support Set to Full 2,800 Anchors (Exact same 400 UNSEEN val!) ---
    t0 = time.perf_counter()
    X_tr28, Y_tr28 = H_t_all[tr_idx_2800], H_s_all[tr_idx_2800]
    Xp28_tr, Xp28_va, Yc28_tr, mu_y28 = build_features(X_tr28, X_va, Y_tr28, use_power=True)
    d28_tr, d28_va = torch.cdist(Xp28_tr, Xp28_tr), torch.cdist(Xp28_va, Xp28_tr)
    sig28 = float(d28_tr.median().item())
    Km28_tr, Km28_va = matern32_multi(d28_tr, d28_va, sig28)
    Kl28_tr = sum(torch.exp(-d28_tr / (s * sig28)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Kl28_va = sum(torch.exp(-d28_va / (s * sig28)) for s in (0.125, 0.5, 2.0, 8.0)) / 4.0
    Kp28_tr = (Xp28_tr @ Xp28_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kp28_va = (Xp28_va @ Xp28_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Ke28_tr = 0.40 * Km28_tr + 0.40 * Kl28_tr + 0.20 * Kp28_tr
    Ke28_va = 0.40 * Km28_va + 0.40 * Kl28_va + 0.20 * Kp28_va
    pred5 = spectral_adaptive_solve(Ke28_tr, Ke28_va, Yc28_tr, lam_min=0.001, lam_max=0.06, power=0.6) + mu_y28
    report("5. FULL MKL+SpecLam (2800!)", (time.perf_counter() - t0) * 1000, pred5)
    print("==========================================================================")


if __name__ == "__main__":
    main()
