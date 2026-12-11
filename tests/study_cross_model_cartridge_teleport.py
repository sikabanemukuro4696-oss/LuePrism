r"""Prototype: Cross-Model Cartridge & Semantic-Delta Teleportation via `MaternKernelBridge`.

Demonstrates OS-1 from `docs/SEIRITSU_GEN2_ROADMAP.md`:
  - Source Model: `Tomoshibi-1.5B-PHOTON-3Level-v1` (151K vocab, d=1536)
  - Target Model: `Mini-Hoshiakari-Local` (49K vocab, d=320, Fractal Seiritsu)

Tests:
  1. Zero-Backprop Cross-Model Key Teleportation (Source 1536-d -> Target 320-d):
     Compare Linear Ridge vs MaternKernelBridge vs Matern+Sinkhorn OT on 30-domain routing
     using Target-encoded unseen paraphrase queries!
  2. Cross-Model Semantic Delta Teleportation (`delta_src` in 1.5B -> `delta_tgt` in 52M):
     Measure cosine alignment & CKA between teleported semantic shifts and Target's native shifts.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lueprism.alignment.optimal_vector_bridge import (
    MaternKernelBridge,
    OptimalVectorBridge,
    sinkhorn_optimal_transport,
)
from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK, build_30_domains
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_matern_router_ab import UNSEEN_QUERIES

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
TEACHER_DIR = Path(r"models/Tomoshibi-1.5B-PHOTON-3Level-v1")


@torch.no_grad()
def encode_target(eng: SeiritsuVectorEngine, texts: list[str], batch_size: int = 32) -> torch.Tensor:
    seqs = []
    for t in texts:
        ids = eng.tokenizer.encode(t).ids[:128]
        seqs.append(ids + [0] * (128 - len(ids)) if len(ids) < 128 else ids)
    all_x = torch.tensor(seqs, dtype=torch.long)
    vecs = []
    for i in range(0, len(seqs), batch_size):
        b = all_x[i : i + batch_size].to(eng.device)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h = eng.model.forward_fractal(b, return_aux=False)["hidden_states"].float()
        mask = (b != 0).unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        vecs.append(F.normalize(pooled, dim=-1))
    return torch.cat(vecs, dim=0)


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("==========================================================================")
    print(" CROSS-MODEL CARTRIDGE TELEPORTATION: Tomoshibi-1.5B (1536d) -> Mini-Hoshiakari (320d)")
    print("==========================================================================")

    # 1. Load cached calibration vectors from Tomoshibi-1.5B + encode same calibration texts with Mini-Hoshiakari
    H_t_all = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float()
    all_docs = load_all_local_docs(max_docs=H_t_all.shape[0])
    n_cal = min(1600, len(all_docs))
    cal_texts = all_docs[:n_cal]
    Z_src_cal = H_t_all[:n_cal].to(device)  # [1600, 1536]

    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    t0 = time.perf_counter()
    Z_tgt_cal = encode_target(eng, cal_texts)            # [1600, 320]
    print(f"Calibration encoded ({len(cal_texts)} docs) in {time.perf_counter()-t0:.2f}s")

    # 2. Fit Linear Bridge & MaternKernelBridge (zero backprop!)
    lin_bridge = OptimalVectorBridge(Z_src_cal.shape[-1], Z_tgt_cal.shape[-1], mode="ridge").to(device)
    lin_stats = lin_bridge.fit_closed_form(Z_src_cal, Z_tgt_cal, ridge_lambda=25.0)

    mat_bridge = MaternKernelBridge(Z_src_cal.shape[-1], Z_tgt_cal.shape[-1], nu="5/2").to(device)
    mat_stats = mat_bridge.fit_closed_form(Z_src_cal, Z_tgt_cal, reg_lambda=0.01)
    print(f"  Linear Ridge Fit : {lin_stats}")
    print(f"  Matérn-5/2 Fit   : {mat_stats}")

    # 3. Load Tomoshibi-1.5B briefly to mint 30 domain keys in Source 1536-d space!
    from transformers import AutoTokenizer
    from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON

    t_tok = AutoTokenizer.from_pretrained(str(TEACHER_DIR))
    teacher = Tomoshibi3LevelPHOTON.from_pretrained(str(TEACHER_DIR), device=str(device), dtype=torch.bfloat16).eval()

    domains = build_30_domains()
    names = list(domains.keys())

    def _encode_src_batch(txts: list[str]) -> torch.Tensor:
        enc = t_tok(txts, return_tensors="pt", padding="max_length", truncation=True, max_length=64).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, aux = teacher.forward_train(enc["input_ids"], return_aux=True)
        return aux["z_l2"].float().mean(dim=1)  # [B, 1536]

    src_dom_vecs = []
    for nm in names:
        z_batch = _encode_src_batch(domains[nm])
        src_dom_vecs.append(z_batch.mean(0))
    D_src = torch.stack(src_dom_vecs, dim=0)  # [30, 1536]

    # Also encode 30 unseen queries in Source (for delta test) and Target (for cross-model routing!)
    Q_src = _encode_src_batch([UNSEEN_QUERIES[nm] for nm in names])  # [30, 1536]

    del teacher
    torch.cuda.empty_cache()

    # Target native encodings (for comparison & unseen query routing)
    D_tgt_native = torch.stack([F.normalize(encode_target(eng, domains[nm]).mean(0), dim=-1) for nm in names], dim=0)
    Q_tgt = encode_target(eng, [UNSEEN_QUERIES[nm] for nm in names])  # [30, 320]

    # 4. Teleport Source 1536-d domain keys -> Target 320-d space!
    t0 = time.perf_counter()
    D_tele_lin = F.normalize(lin_bridge.transform_to_target(D_src), dim=-1)
    lin_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    D_tele_mat = F.normalize(mat_bridge.transform_to_target(D_src), dim=-1)
    mat_ms = (time.perf_counter() - t0) * 1000.0

    # Measure direct geometric fidelity to Target native keys
    cos_lin = F.cosine_similarity(D_tele_lin, D_tgt_native, dim=-1).mean().item()
    cos_mat = F.cosine_similarity(D_tele_mat, D_tgt_native, dim=-1).mean().item()

    def _route_eval(Q: torch.Tensor, D: torch.Tensor, use_ot: bool = False) -> tuple[float, float]:
        mu = D.mean(0, keepdim=True)
        Qc = F.normalize(Q - mu, dim=-1)
        Dc = F.normalize(D - mu, dim=-1)
        S = Qc @ Dc.T
        if use_ot:
            S = sinkhorn_optimal_transport(S)
        t1 = sum(1 for i in range(len(names)) if torch.argmax(S[i]).item() == i)
        t3 = sum(1 for i in range(len(names)) if i in torch.topk(S[i], k=3).indices.tolist())
        return t1 / len(names), t3 / len(names)

    r_nat = _route_eval(Q_tgt, D_tgt_native, use_ot=False)
    r_lin = _route_eval(Q_tgt, D_tele_lin, use_ot=False)
    r_mat = _route_eval(Q_tgt, D_tele_mat, use_ot=False)
    r_mat_ot = _route_eval(Q_tgt, D_tele_mat, use_ot=True)

    # 5. Semantic Delta Teleportation: (Domain_i - Query_i) shift vector alignment
    delta_native = F.normalize(D_tgt_native - Q_tgt, dim=-1)
    delta_tele_lin = F.normalize(D_tele_lin - F.normalize(lin_bridge.transform_to_target(Q_src), dim=-1), dim=-1)
    delta_tele_mat = F.normalize(D_tele_mat - F.normalize(mat_bridge.transform_to_target(Q_src), dim=-1), dim=-1)
    dcos_lin = F.cosine_similarity(delta_tele_lin, delta_native, dim=-1).mean().item()
    dcos_mat = F.cosine_similarity(delta_tele_mat, delta_native, dim=-1).mean().item()

    print("\n--- [TEST 1: CROSS-MODEL KEY TELEPORTATION (1.5B -> 52M, 30 Unseen Queries)] ---")
    print(f"  Target Native Keys (Upper Bound)   | Top-1={r_nat[0]*100:5.1f}% | Top-3={r_nat[1]*100:5.1f}%")
    print(f"  Linear Ridge Teleport ({lin_ms:5.2f} ms)  | KeyCos={cos_lin:.4f} | Top-1={r_lin[0]*100:5.1f}% | Top-3={r_lin[1]*100:5.1f}%")
    print(f"  Matern-5/2 Teleport   ({mat_ms:5.2f} ms)  | KeyCos={cos_mat:.4f} | Top-1={r_mat[0]*100:5.1f}% | Top-3={r_mat[1]*100:5.1f}%")
    print(f"  Matern-5/2 + OT       ({mat_ms:5.2f} ms)  | KeyCos={cos_mat:.4f} | Top-1={r_mat_ot[0]*100:5.1f}% | Top-3={r_mat_ot[1]*100:5.1f}%")
    print("\n--- [TEST 2: SEMANTIC DELTA TELEPORTATION (1.5B shift -> 52M shift)] ---")
    print(f"  Linear Ridge Delta Alignment Cos   = {dcos_lin:.4f}")
    print(f"  Matern-5/2   Delta Alignment Cos   = {dcos_mat:.4f}")


if __name__ == "__main__":
    main()
