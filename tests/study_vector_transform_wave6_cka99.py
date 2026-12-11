"""Vector Transformation Research Wave 6: Breaking `Val CKA >= 0.9900` & `Top-1 >= 40%` (ZERO Backprop!)
on Real 1.5B (151K) -> 52M Mini-Hoshiakari (49K) Cross-Architecture Data (RTX 5060 Ti).

Tests 5 brand-new angles on the exact same 400 UNSEEN validation docs:
  1. Pure `Matérn-3/2` Multi-Scale on Full 2,800 anchors (NO SpecLam!)
  2. `Matérn-5/2` Multi-Scale (`(1 + s5*u + 5/3*u^2) exp(-s5*u)`)
  3. **Rational Quadratic (RQ) Kernel** (`(1 + d^2 / (2*a*s^2))^-a` = exact continuous scale-mixture!)
  4. **2-Pass Self-Metric Matérn-3/2 Cascade** (feeds exact LOO Stage-1 Matérn prediction back into Stage-2!)
  5. **Isomorphic Concept-to-Concept Matching (`Teacher z_l2 <-> Student Fractal L2`!)**:
     Aligns Teacher's compressed concept space `z_l2` with Student's matching fractal `L2` concept space!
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
from tests.study_vector_transform_wave5_cka99 import matern32_multi

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def matern52_multi(d_tr: torch.Tensor, d_va: torch.Tensor, sig: float) -> Tuple[torch.Tensor, torch.Tensor]:
    s5 = math.sqrt(5.0)
    scales = (0.25, 0.75, 2.0, 6.0)
    K_tr = torch.zeros_like(d_tr)
    K_va = torch.zeros_like(d_va)
    for sc in scales:
        u_tr = s5 * d_tr / (sc * sig)
        u_va = s5 * d_va / (sc * sig)
        K_tr.add_((1.0 + u_tr + (u_tr.pow(2) / 3.0)) * torch.exp(-u_tr))
        K_va.add_((1.0 + u_va + (u_va.pow(2) / 3.0)) * torch.exp(-u_va))
    return K_tr / len(scales), K_va / len(scales)


def rational_quadratic_multi(d_tr: torch.Tensor, d_va: torch.Tensor, sig: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact continuous infinite-scale mixture of RBF kernels: (1 + d^2 / (2*alpha*s^2))^-alpha."""
    d2_tr, d2_va = d_tr.pow(2), d_va.pow(2)
    s2 = sig * sig
    K_tr = torch.zeros_like(d_tr)
    K_va = torch.zeros_like(d_va)
    for alpha in (0.25, 1.0, 4.0):
        K_tr.add_((1.0 + d2_tr / (2.0 * alpha * s2)).pow(-alpha))
        K_va.add_((1.0 + d2_va / (2.0 * alpha * s2)).pow(-alpha))
    return K_tr / 3.0, K_va / 3.0


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" VECTOR TRANSFORMATION WAVE 6: CKA 0.99 PUSH on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    H_t_all = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float()
    docs = load_all_local_docs(max_docs=H_t_all.shape[0])
    n_total = len(docs)

    tok = Tokenizer.from_file(str(TOK_PATH))
    model = SeiritsuFractalLM.from_pretrained(str(MINI_DIR), device=str(dev), dtype=dtype).eval()
    seqs = []
    for d in docs[:n_total]:
        ids = tok.encode(d).ids[:192]
        seqs.append(ids + [0] * (192 - len(ids)) if len(ids) < 192 else ids)
    seq_t = torch.tensor(seqs, dtype=torch.long)

    # Extract BOTH Student L1 (`d=320`) AND Student Fractal L2 (`d_core=512`)!
    s_l1_list, s_l2_list = [], []
    for i in range(0, n_total, 32):
        b = seq_t[i : i + 32].to(dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            # L1 surface hidden
            out = model.forward_fractal(b, return_aux=False)
            h1 = out["hidden_states"].float()
            # Also extract true Fractal L2 concept space (`l1_encoder -> l1_to_core_chunker -> core L2`)!
            bsz, orig_t = b.shape
            c = model.config.chunk_size
            m2 = orig_t // c
            x_emb = model.embed_tokens(b)
            if model.over_encoder is not None:
                x_emb = x_emb + model.over_encoder(b)
            h1_in = x_emb.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
            for blk in model.l1_encoder:
                h1_in, _ = blk(h1_in, past_kv=None)
            h2 = model.l1_to_core_chunker(h1_in.view(bsz, m2, c, model.config.d_l1))
            h2 = model._run_core_at_level(h2 + model.level_embed.weight[1].view(1, 1, -1), lv=1).float()
        mask1 = (b != 0).unsqueeze(-1).float()
        s_l1_list.append((h1 * mask1).sum(dim=1) / mask1.sum(dim=1).clamp(min=1.0))
        mask2 = (b.view(bsz, m2, c).any(dim=-1)).unsqueeze(-1).float()
        s_l2_list.append((h2 * mask2).sum(dim=1) / mask2.sum(dim=1).clamp(min=1.0))

    H_s_l1 = torch.cat(s_l1_list, dim=0)
    H_s_l2 = torch.cat(s_l2_list, dim=0)
    H_t_all = H_t_all[:n_total].to(dev)

    va_idx = list(range(2000, 2400))
    tr_idx = list(range(0, 2000)) + list(range(2400, n_total))  # 2,800 train anchors!
    n_tr = len(tr_idx)
    eye_n = torch.eye(n_tr, device=dev)

    def build_sup_features(X_tr: torch.Tensor, X_va: torch.Tensor, Y_tr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_x, mu_y = X_tr.mean(0, keepdim=True), Y_tr.mean(0, keepdim=True)
        Xn_tr, Xn_va = F.normalize(X_tr - mu_x, dim=-1), F.normalize(X_va - mu_x, dim=-1)
        Yc_tr = Y_tr - mu_y
        Yn_tr = F.normalize(Yc_tr, dim=-1)
        cov_xy = (Xn_tr.T @ Yn_tr) / n_tr
        dim_w = (cov_xy.norm(dim=-1) / cov_xy.norm(dim=-1).mean().clamp(min=1e-6)).pow(0.75).unsqueeze(0)
        Xw_tr, Xw_va = F.normalize(Xn_tr * dim_w, dim=-1), F.normalize(Xn_va * dim_w, dim=-1)
        W_sup = torch.linalg.solve(Xn_tr.T @ Xn_tr + 3.0 * torch.eye(Xn_tr.shape[1], device=dev), Xn_tr.T @ Yn_tr)
        Xm_tr = F.normalize(torch.cat([Xw_tr, 0.8 * F.normalize(Xn_tr @ W_sup, dim=-1)], dim=-1), dim=-1)
        Xm_va = F.normalize(torch.cat([Xw_va, 0.8 * F.normalize(Xn_va @ W_sup, dim=-1)], dim=-1), dim=-1)
        return Xm_tr, Xm_va, Yc_tr, mu_y

    def report(name: str, dt_ms: float, pred: torch.Tensor, Y_va_tgt: torch.Tensor) -> None:
        vc = float(F.cosine_similarity(pred, Y_va_tgt, dim=-1).mean().item())
        cka = linear_cka(pred, Y_va_tgt)
        _, _, lt1, lt5, ot1, ot5 = eval_sim_matrix(centered_sim(pred, Y_va_tgt))
        print(
            f"[{name:32s}] {dt_ms:5.1f}ms | Cos={vc:.4f} | CKA={cka:.4f} | "
            f"CSLS={lt1*100:4.1f}%/{lt5*100:4.1f}% | OT={ot1*100:4.1f}%/{ot5*100:4.1f}%"
        )

    X_tr, X_va = H_t_all[tr_idx], H_t_all[va_idx]
    Y1_tr, Y1_va = H_s_l1[tr_idx], H_s_l1[va_idx]
    Xm_tr, Xm_va, Y1c_tr, mu_y1 = build_sup_features(X_tr, X_va, Y1_tr)
    d_tr, d_va = torch.cdist(Xm_tr, Xm_tr), torch.cdist(Xm_va, Xm_tr)
    sig = float(d_tr.median().item())
    Kp_tr = (Xm_tr @ Xm_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kp_va = (Xm_va @ Xm_tr.T + 0.5).pow(3) / (1.5 ** 3)

    # 1. Pure Matérn-3/2 Multi (2800 anchors, lam=0.008)
    t0 = time.perf_counter()
    Km3_tr, Km3_va = matern32_multi(d_tr, d_va, sig)
    K1_tr, K1_va = 0.75 * Km3_tr + 0.25 * Kp_tr, 0.75 * Km3_va + 0.25 * Kp_va
    pred1 = K1_va @ torch.linalg.solve(K1_tr + 0.008 * eye_n, Y1c_tr) + mu_y1
    report("1. Pure Matern-3/2 (2800 -> L1)", (time.perf_counter() - t0) * 1000, pred1, Y1_va)

    # 2. Pure Matérn-5/2 Multi (2800 anchors, lam=0.008)
    t0 = time.perf_counter()
    Km5_tr, Km5_va = matern52_multi(d_tr, d_va, sig)
    K2_tr, K2_va = 0.75 * Km5_tr + 0.25 * Kp_tr, 0.75 * Km5_va + 0.25 * Kp_va
    pred2 = K2_va @ torch.linalg.solve(K2_tr + 0.008 * eye_n, Y1c_tr) + mu_y1
    report("2. Pure Matern-5/2 (2800 -> L1)", (time.perf_counter() - t0) * 1000, pred2, Y1_va)

    # 3. Rational Quadratic (Infinite-Scale Continuous Mixture!)
    t0 = time.perf_counter()
    Krq_tr, Krq_va = rational_quadratic_multi(d_tr, d_va, sig)
    K3_tr, K3_va = 0.75 * Krq_tr + 0.25 * Kp_tr, 0.75 * Krq_va + 0.25 * Kp_va
    pred3 = K3_va @ torch.linalg.solve(K3_tr + 0.008 * eye_n, Y1c_tr) + mu_y1
    report("3. RationalQuadratic(2800->L1)", (time.perf_counter() - t0) * 1000, pred3, Y1_va)

    # 4. 2-Pass Self-Metric Matérn-3/2 Cascade (LOO Stage 1 -> Stage 2!)
    t0 = time.perf_counter()
    K_inv = torch.linalg.inv(K1_tr + 0.01 * eye_n)
    a_s1 = K_inv @ Y1c_tr
    loo_res = a_s1 / K_inv.diag().unsqueeze(-1).clamp(min=1e-6)
    pred_s1_tr = Y1c_tr - loo_res
    pred_s1_va = K1_va @ a_s1
    Z_tr = F.normalize(torch.cat([Xm_tr, 0.9 * F.normalize(pred_s1_tr, dim=-1)], dim=-1), dim=-1)
    Z_va = F.normalize(torch.cat([Xm_va, 0.9 * F.normalize(pred_s1_va, dim=-1)], dim=-1), dim=-1)
    dz_tr, dz_va = torch.cdist(Z_tr, Z_tr), torch.cdist(Z_va, Z_tr)
    sigz = float(dz_tr.median().item())
    Kz_tr, Kz_va = matern32_multi(dz_tr, dz_va, sigz)
    a_s2 = torch.linalg.solve(Kz_tr + 0.04 * eye_n, loo_res)
    pred4 = pred_s1_va + (Kz_va @ a_s2) + mu_y1
    report("4. 2-Pass Matern32 Cascade->L1", (time.perf_counter() - t0) * 1000, pred4, Y1_va)

    # 5. ISOMORPHIC CONCEPT-TO-CONCEPT: Teacher z_l2 (1536) -> Student Fractal L2 (512)!
    t0 = time.perf_counter()
    Y2_tr, Y2_va = H_s_l2[tr_idx], H_s_l2[va_idx]
    Xm2_tr, Xm2_va, Y2c_tr, mu_y2 = build_sup_features(X_tr, X_va, Y2_tr)
    d2_tr, d2_va = torch.cdist(Xm2_tr, Xm2_tr), torch.cdist(Xm2_va, Xm2_tr)
    sig2 = float(d2_tr.median().item())
    Km2_tr, Km2_va = matern32_multi(d2_tr, d2_va, sig2)
    Kp2_tr = (Xm2_tr @ Xm2_tr.T + 0.5).pow(3) / (1.5 ** 3)
    Kp2_va = (Xm2_va @ Xm2_tr.T + 0.5).pow(3) / (1.5 ** 3)
    K5_tr, K5_va = 0.75 * Km2_tr + 0.25 * Kp2_tr, 0.75 * Km2_va + 0.25 * Kp2_va
    pred5 = K5_va @ torch.linalg.solve(K5_tr + 0.008 * eye_n, Y2c_tr) + mu_y2
    report("5. CONCEPT z_l2 -> Fractal L2!", (time.perf_counter() - t0) * 1000, pred5, Y2_va)
    print("==========================================================================")


if __name__ == "__main__":
    main()
