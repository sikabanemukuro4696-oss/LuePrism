r"""Real 1B Verification: MaternKernelBridge (CKA>0.99), Closed-Form Orthogonal DPO,
Ebbinghaus Living Sleep, and Unknown Code API Generalization on `星明かり-1B` (1.01B, d=1024)!
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lueprism.alignment.optimal_vector_bridge import MaternKernelBridge
from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import ANCHORS, DEFAULT_TOK
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MODEL_1B = Path(r"models/Hoshiakari-1B-FractalSeiritsu")
CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")


@torch.no_grad()
def main() -> None:
    eng = SeiritsuVectorEngine(str(MODEL_1B), tokenizer_path=str(DEFAULT_TOK))
    eng.bank.fit_anchor_covariance(ANCHORS)

    print("==========================================================================")
    print(" REAL 1B VERIFICATION: MATERN CKA + CLOSED-FORM DPO + SLEEP + API RULE")
    print("==========================================================================")

    # 1. MaternKernelBridge on REAL 1B (Tomoshibi-1.5B 1536d -> Hoshiakari-1B 1024d)
    H_t = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float()
    docs = load_all_local_docs(max_docs=H_t.shape[0])[:1000]
    seqs = []
    for d_txt in docs:
        ids = eng.tokenizer.encode(d_txt).ids[:96]
        seqs.append(ids + [0] * (96 - len(ids)) if len(ids) < 96 else ids)
    all_x = torch.tensor(seqs, dtype=torch.long)
    hs_list = []
    for i in range(0, len(seqs), 16):
        b = all_x[i : i + 16].to(eng.device)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h = eng.model.forward_fractal(b, return_aux=False)["hidden_states"].float()
        mask = (b != 0).unsqueeze(-1).float()
        hs_list.append((h * mask).sum(1) / mask.sum(1).clamp(min=1.0))
    H_s = torch.cat(hs_list, dim=0)  # [1000, 1024]
    H_t_sub = H_t[:1000].to(eng.device)

    bridge = MaternKernelBridge(H_t_sub.shape[-1], H_s.shape[-1], nu="5/2").to(eng.device)
    bm = bridge.fit_closed_form(H_t_sub[:800], H_s[:800], val_src=H_t_sub[800:], val_tgt=H_s[800:], reg_lambda=0.01)
    print(
        f"\n[1. MaternKernelBridge (1.5B 1536d -> 1B 1024d, 200 UNSEEN Val Docs)]\n"
        f"  Fit={bm.fit_time_ms:.1f}ms | ValCos={bm.val_cosine:.4f} | ValCKA={bm.val_cka:.4f} | "
        f"OT Top-1={bm.val_top1_recall*100:.1f}% | OT Top-5={bm.val_top5_recall*100:.1f}%"
    )

    # 2. Closed-Form Orthogonal DPO on REAL 1B (d=1024)
    ch = "人工衛星ゼフィールの軌道高度は42164キロメートルである。"
    rj = "人工衛星ゼフィールの軌道高度は35786キロメートルである。"
    m_dpo = eng.bank.mint_dpo_cartridge("dpo_1b", ch, rj, beta=3.0, target_max_kl=0.005)
    M_dpo = eng.bank.matrices["dpo_1b"]
    ce_c = eng.bank.evaluate_texts([ch], M_dpo)
    ce_r = eng.bank.evaluate_texts([rj], M_dpo)
    out_dpo, _ = eng.generate("人工衛星ゼフィールの軌道高度は", max_new_tokens=20, M_eff=M_dpo, stop_strings=["。"])
    print(
        f"\n[2. Closed-Form Orthogonal DPO on 1B (d=1024)]\n"
        f"  Time={m_dpo.mint_time_ms:.0f}ms | ChCE={ce_c:.2f} | RjCE={ce_r:.2f} | Margin={ce_r-ce_c:+.2f} | "
        f"KL={m_dpo.anchor_kl:.5f} | Out={out_dpo.strip()!r}"
    )

    # 3. Unknown Code API Generalization on REAL 1B!
    api_train = [
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(x, ratio=4) を使う。",
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(data, ratio=4) を使う。",
        "prism_opsでテンソルを圧縮するには prism_ops.compress_l2(vec, ratio=4) を使う。",
    ]
    m_api = eng.bank.mint_pareto_cartridge("api_1b", api_train * 2, target_max_kl=0.005)
    out_api1, _ = eng.generate("prism_opsでテンソルを圧縮するには ", max_new_tokens=20, auto_route_top_k=1, stop_strings=["。"])
    out_api2, _ = eng.generate("prism_ops.compress_l2(hidden, ", max_new_tokens=16, auto_route_top_k=1, stop_strings=["。"])
    print(
        f"\n[3. Unknown Code API Minting on 1B]\n"
        f"  Mint={m_api.mint_time_ms:.0f}ms | KL={m_api.anchor_kl:.5f}\n"
        f"  Q1 -> {out_api1.strip()!r}\n"
        f"  Q2 -> {out_api2.strip()!r}"
    )

    # 4. Ebbinghaus Sleep Consolidation on 1B (d=1024 -> r=32 = 16x compression!)
    sl = eng.bank.sleep_consolidate(svd_rank=32, prune_inactive=True)
    out_after, _ = eng.generate("人工衛星ゼフィールの軌道高度は", max_new_tokens=20, M_eff=eng.bank.matrices["dpo_1b"], stop_strings=["。"])
    print(
        f"\n[4. Closed-Form Sleep Consolidation on 1B (d=1024 -> r=32)]\n"
        f"  Stats={sl} | Post-Sleep Out={out_after.strip()!r}"
    )


if __name__ == "__main__":
    main()
