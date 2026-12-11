r"""A/B Benchmark: Matérn-5/2 × Multi-Scale L1/L2 Router vs Baseline Cosine Router.

Evaluated on the EXACT Strict 30-Expert Unseen-Paraphrase Query benchmark from
`scripts/eval_lueprism_flagship_suite.py` (where Baseline Cosine = 60.0% Top-1 / 70.0% Top-3).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK, build_30_domains

UNSEEN_QUERIES = {
    "exp_01_tax": "デジタル環境税の税率と管轄コードは？",
    "exp_02_gpu": "RTX5060TiのFP8とTritonの高速化倍率は？",
    "exp_03_seiritsu": "フラクタル星律のピラミッド階層数とスロット数は？",
    "exp_04_lueprism": "LuePrismのマトリョーシカ検索のRAM容量と速度は？",
    "exp_05_quantum": "超伝導量子ビットQ-88のコヒーレンス時間と誤り率は？",
    "exp_06_orbit": "静止衛星ホシアカリ3号の高度と通信帯域は？",
    "exp_07_bio": "ATPシンターゼの回転速度と働きは？",
    "exp_08_crypto": "格子暗号ML-KEM-1024の公開鍵サイズと耐性レベルは？",
    "exp_09_compiler": "MLIRのタイル最適化のキャッシュヒット率は？",
    "exp_10_mugen": "WinMUGENのHelperIDと無敵フレーム管理は？",
    "exp_11_audio": "96kHz空間オーディオのHRTF定位とは？",
    "exp_12_kernel": "io_uringはシステムコール回数をどれくらい減らす？",
    "exp_13_optics": "非球面レンズの焦点距離と開放F値は？",
    "exp_14_battery": "全固体硫化物電池のエネルギー密度と充電時間は？",
    "exp_15_finance": "ブラックショールズ方程式のインプライドボラティリティは？",
    "exp_16_weather": "メソスケール数値予報の水平格子間隔は？",
    "exp_17_db": "Raft合意アルゴリズムのタイムアウトと冗長構成は？",
    "exp_18_network": "光ファイバーDWDMのチャネル数と総帯域は？",
    "exp_19_robot": "6軸協働ロボットのMPC制御周期は？",
    "exp_20_material": "窒化ガリウムGaNパワー半導体の耐圧と損失低減は？",
    "exp_21_med": "7テスラ超高磁場MRIの空間分解能は？",
    "exp_22_geo": "海底光ファイバーDAS地震計の監視区間と間隔は？",
    "exp_23_shader": "パストレーシングReSTIR-GIの収束サンプル数は？",
    "exp_24_fusion": "高温超伝導トカマク炉の磁場強度とプラズマ温度は？",
    "exp_25_drone": "イベントカメラ搭載ドローンの遅延と回避速度は？",
    "exp_26_agri": "植物工場の赤色LED波長とレタス収穫周期は？",
    "exp_27_rail": "超電導リニアL0系の最高速度と浮上方式は？",
    "exp_28_ship": "自律型無人潜水機AUVの水深と連続稼働時間は？",
    "exp_29_law": "特許請求の範囲の独立請求項1の規定内容は？",
    "exp_30_space": "ラグランジュ点L2の赤外線望遠鏡の運用温度は？",
}


def matern52_kernel(x: torch.Tensor, y: torch.Tensor, ell: float = 1.0) -> torch.Tensor:
    """Matérn-5/2 kernel matrix between x [M, D] and y [N, D] (unit-normalized)."""
    dist = torch.cdist(x.float(), y.float(), p=2).clamp(min=0.0)
    r = math.sqrt(5.0) * dist / max(ell, 1e-4)
    return (1.0 + r + (r * r) / 3.0) * torch.exp(-r)


@torch.no_grad()
def extract_features(eng: SeiritsuVectorEngine, text: str) -> Dict[str, torch.Tensor]:
    ids = eng.tokenizer.encode(text).ids[:128]
    x = torch.tensor([ids], dtype=torch.long, device=eng.device)
    out = eng.model.forward_fractal(x, return_aux=True)
    h_l1 = out["hidden_states"].float().squeeze(0)  # [T, d]
    emb = eng.model.embed_tokens(x).float().squeeze(0)     # [T, d]
    l2 = out["dsa_probes"].float().reshape(-1, out["dsa_probes"].shape[-1] * out["dsa_probes"].shape[-2])  # [T//4, 256]
    return {
        "l1_mean": F.normalize(h_l1.mean(dim=0), dim=-1),
        "l2_mean": F.normalize(l2.mean(dim=0), dim=-1),
        "l1_toks": F.normalize(h_l1, dim=-1),
        "emb_toks": F.normalize(emb, dim=-1),
        "l2_toks": F.normalize(l2, dim=-1),
    }


def eval_scores(score_mat: torch.Tensor, names: List[str], label: str, dt_ms: float) -> Tuple[float, float]:
    # score_mat: [N_q, N_doc]
    n = len(names)
    top1 = 0
    top3 = 0
    for i in range(n):
        idx = torch.topk(score_mat[i], k=3).indices.tolist()
        if idx[0] == i:
            top1 += 1
        if i in idx:
            top3 += 1
    print(f"  {label:32s} | Top-1 = {top1/n*100:5.1f}% ({top1:2d}/{n}) | Top-3 = {top3/n*100:5.1f}% ({top3:2d}/{n}) | {dt_ms:6.2f} ms")
    return top1 / n, top3 / n


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    domains = build_30_domains()
    names = list(domains.keys())

    # Extract domain bank features (average across texts in each domain, keep token pool)
    doc_l1_m, doc_l2_m = [], []
    doc_l1_t, doc_emb_t, doc_l2_t = [], [], []
    for nm in names:
        feats = [extract_features(eng, t) for t in domains[nm]]
        doc_l1_m.append(F.normalize(torch.stack([f["l1_mean"] for f in feats]).mean(0), dim=-1))
        doc_l2_m.append(F.normalize(torch.stack([f["l2_mean"] for f in feats]).mean(0), dim=-1))
        doc_l1_t.append(torch.cat([f["l1_toks"] for f in feats], dim=0))
        doc_emb_t.append(torch.cat([f["emb_toks"] for f in feats], dim=0))
        doc_l2_t.append(torch.cat([f["l2_toks"] for f in feats], dim=0))

    D_l1 = torch.stack(doc_l1_m, dim=0)  # [30, d]
    D_l2 = torch.stack(doc_l2_m, dim=0)  # [30, 256]

    q_feats = [extract_features(eng, UNSEEN_QUERIES[nm]) for nm in names]
    Q_l1 = torch.stack([f["l1_mean"] for f in q_feats], dim=0)
    Q_l2 = torch.stack([f["l2_mean"] for f in q_feats], dim=0)

    print("==========================================================================")
    print(" STRICT 30-EXPERT UNSEEN-PARAPHRASE ROUTER A/B (Mini-Hoshiakari 52M)")
    print("==========================================================================")

    # 1. Baseline Cosine L1
    t0 = time.perf_counter()
    s1 = Q_l1 @ D_l1.T
    eval_scores(s1, names, "1. Baseline Cosine (L1 mean)", (time.perf_counter() - t0) * 1000)

    # 2. Centered Cosine L1
    t0 = time.perf_counter()
    mu1 = D_l1.mean(0, keepdim=True)
    s2 = F.normalize(Q_l1 - mu1, dim=-1) @ F.normalize(D_l1 - mu1, dim=-1).T
    eval_scores(s2, names, "2. Centered Cosine (L1 mean)", (time.perf_counter() - t0) * 1000)

    # 3. Matérn-5/2 Global Centered L1+L2
    t0 = time.perf_counter()
    mu2 = D_l2.mean(0, keepdim=True)
    Q_hyb = F.normalize(torch.cat([F.normalize(Q_l1 - mu1, dim=-1), 0.7 * F.normalize(Q_l2 - mu2, dim=-1)], dim=-1), dim=-1)
    D_hyb = F.normalize(torch.cat([F.normalize(D_l1 - mu1, dim=-1), 0.7 * F.normalize(D_l2 - mu2, dim=-1)], dim=-1), dim=-1)
    s3 = matern52_kernel(Q_hyb, D_hyb, ell=1.0)
    eval_scores(s3, names, "3. Matern-5/2 Global (L1+L2)", (time.perf_counter() - t0) * 1000)

    # 4. Matérn-5/2 Token MaxSim (L1 hidden)
    t0 = time.perf_counter()
    s4 = torch.zeros(len(names), len(names), device=eng.device)
    for qi, qf in enumerate(q_feats):
        qt = qf["l1_toks"]
        for di in range(len(names)):
            K = matern52_kernel(qt, doc_l1_t[di], ell=0.8)
            s4[qi, di] = K.max(dim=1).values.mean()
    eval_scores(s4, names, "4. Matern-5/2 MaxSim (L1 toks)", (time.perf_counter() - t0) * 1000)

    # 5. Matérn-5/2 Multi-Scale MaxSim (L1 + Emb + L2)
    t0 = time.perf_counter()
    s5 = torch.zeros(len(names), len(names), device=eng.device)
    for qi, qf in enumerate(q_feats):
        for di in range(len(names)):
            k_l1 = matern52_kernel(qf["l1_toks"], doc_l1_t[di], ell=0.8).max(dim=1).values.mean()
            k_em = matern52_kernel(qf["emb_toks"], doc_emb_t[di], ell=0.7).max(dim=1).values.mean()
            k_l2 = matern52_kernel(qf["l2_toks"], doc_l2_t[di], ell=0.8).max(dim=1).values.mean()
            s5[qi, di] = 0.35 * k_l1 + 0.45 * k_em + 0.20 * k_l2
    eval_scores(s5, names, "5. Matern-5/2 MultiScale MaxSim", (time.perf_counter() - t0) * 1000)

    # 6. Matérn-5/2 Multi-Scale MaxSim + Global Hybrid (Full OS v2 Router)
    t0 = time.perf_counter()
    s6 = 0.75 * s5 + 0.25 * s3
    eval_scores(s6, names, "6. OS v2 Full Matern-L1L2 Router", (time.perf_counter() - t0) * 1000)


if __name__ == "__main__":
    main()
