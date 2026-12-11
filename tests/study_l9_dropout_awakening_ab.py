r"""Controlled A/B Test of Trick #4: `L2/L3` Stochastic Dropout + InfoNCE for Rapid `L7..L9` Awakening.

Uses the cached 100 coherent 128K single-repo codebases (`data/repo_pyramid_cache_v1.pt`, 13.11M tok):
  - 85 Train repos / 15 COMPLETELY UNSEEN Holdout repos (120 windows = 30,720 tokens)
  - Loads ONLY `embed_tokens.weight` (`W_lm`, ~150 MB) from `Hoshiakari-4B-FractalSeiritsu` (<1s!)
  - Compares on identical seed & 8 epochs:
      [A] Standard L7..L9 Bridge (no L2/L3 dropout, standard CE)
      [B] + L2/L3 Stochastic Dropout (p=0.35) + InfoNCE Contrastive Awakening
  - Evaluates strictly on 15 UNSEEN repos (with ZERO dropout at eval!):
      Base D=3 (OFF), DomBias, L7..L9 WRONG, L7..L9 TRUE, and `TRUE vs WRONG` gap & win rate!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tests.verify_l7_l8_l9_cross_attn_repos import HOLDOUT_REPOS_6, PyramidL7L8L9CrossAttnBridge

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_PT = REPO_ROOT / "data/repo_pyramid_cache_v1.pt"
MODEL_SAFETENSORS = REPO_ROOT / "models/Hoshiakari-4B-FractalSeiritsu/model.safetensors"
OUT_JSON = REPO_ROOT / "models/Hoshiakari-4B-Distill-v1/study_l9_dropout_awakening_ab.json"


def run_ab(
    name: str,
    use_l23_dropout: bool,
    use_infonce: bool,
    train_items: List[Dict],
    test_items: List[Dict],
    W_lm: torch.Tensor,
    dev: torch.device,
    epochs: int = 10,
) -> Dict:
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    bridge = PyramidL7L8L9CrossAttnBridge(d_core=3072, d_l1=1536, d_attn=16, dropout=0.25).to(dev)
    t0 = time.perf_counter()

    # Phase A: Fit domain bias (identical for both)
    opt_b = torch.optim.AdamW([bridge.b_domain], lr=5e-3)
    for _ in range(2):
        for item in train_items:
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                ce = F.cross_entropy(F.linear(h_b + bridge(h_b, None, use_mem=False), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                opt_b.zero_grad(); ce.backward(); opt_b.step()

    # Phase B: Train ONLY the 42-slot L7..L9 Cross-Attention
    bridge.b_domain.requires_grad = False
    attn_params = [p for p in bridge.parameters() if p.requires_grad]
    opt_a = torch.optim.AdamW(attn_params, lr=8e-4, weight_decay=0.05)

    bridge.train()
    for ep in range(1, epochs + 1):
        for di, item in enumerate(train_items):
            m_true = item["mem_42"].float().to(dev)
            m_wrg = train_items[(di + 17) % len(train_items)]["mem_42"].float().to(dev)
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)

                # Trick #4: Stochastic L2/L3 Dropout forces L7..L9 to carry real repo-specific info!
                if use_l23_dropout:
                    # Drop/attenuate 35% of local L2/L3 token states during training
                    keep_mask = (torch.rand(h_b.shape[0], h_b.shape[1], 1, device=dev) > 0.35).float()
                    h_base_train = h_b * (0.2 + 0.8 * keep_mask)
                else:
                    h_base_train = h_b

                d_true = bridge(h_b, m_true, use_mem=True)
                d_wrg = bridge(h_b, m_wrg, use_mem=True)

                ce_true = F.cross_entropy(F.linear(h_base_train + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                ce_wrg = F.cross_entropy(F.linear(h_base_train + d_wrg, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))

                if use_infonce:
                    # Pairwise log-sigmoid margin (InfoNCE on repo-true vs repo-wrong likelihood!)
                    margin_loss = F.softplus((ce_true - ce_wrg) * 10.0) * 0.25
                    loss = ce_true + margin_loss + 0.05 * (d_true - bridge.b_domain).pow(2).mean()
                else:
                    loss = ce_true + 0.05 * (d_true - bridge.b_domain).pow(2).mean()

                opt_a.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(attn_params, 1.0)
                opt_a.step()

    train_sec = time.perf_counter() - t0

    # Strict Holdout Eval on 15 UNSEEN 128K Repos (ZERO dropout!)
    bridge.eval()
    c_off = c_dom = c_wrg = c_on = 0.0
    w_dom = w_wrg = tot = 0
    with torch.no_grad():
        for ti, item in enumerate(test_items):
            m_true = item["mem_42"].float().to(dev)
            m_wrg = test_items[(ti + 1) % len(test_items)]["mem_42"].float().to(dev)
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                co = float(F.cross_entropy(F.linear(h_b, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cd = float(F.cross_entropy(F.linear(h_b + bridge(h_b, m_true, use_mem=False), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cw = float(F.cross_entropy(F.linear(h_b + bridge(h_b, m_wrg, use_mem=True), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cn = float(F.cross_entropy(F.linear(h_b + bridge(h_b, m_true, use_mem=True), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                c_off += co; c_dom += cd; c_wrg += cw; c_on += cn
                w_dom += int(cn < cd); w_wrg += int(cn < cw); tot += 1

    m_off, m_dom, m_wrg, m_on = c_off / tot, c_dom / tot, c_wrg / tot, c_on / tot
    gap_true_wrg = m_on - m_wrg
    gap_true_dom = m_on - m_dom
    print(
        f"  [{name:<34s}] ON={m_on:.4f} | WRONG={m_wrg:.4f} (gap={gap_true_wrg:+.4f}, win={w_wrg}/{tot}={w_wrg/tot*100:.1f}%) | "
        f"vs DomBias={gap_true_dom:+.4f} (win={w_dom}/{tot}) | {train_sec:.1f}s",
        flush=True,
    )
    return {
        "name": name,
        "base_off_ce": round(m_off, 4),
        "dom_bias_ce": round(m_dom, 4),
        "l789_wrong_ce": round(m_wrg, 4),
        "l789_true_ce": round(m_on, 4),
        "true_vs_wrong_gap": round(gap_true_wrg, 4),
        "true_vs_wrong_win": f"{w_wrg}/{tot} ({w_wrg/tot*100:.1f}%)",
        "true_vs_dom_gap": round(gap_true_dom, 4),
        "true_vs_dom_win": f"{w_dom}/{tot} ({w_dom/tot*100:.1f}%)",
        "train_sec": round(train_sec, 1),
    }


def main() -> None:
    dev = torch.device("cuda")
    with safe_open(str(MODEL_SAFETENSORS), framework="pt", device="cpu") as f:
        W_lm = f.get_tensor("embed_tokens.weight").float().to(dev)

    cache = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    all_keys = sorted(cache.keys())
    holdout_keys = [k for k in HOLDOUT_REPOS_6 if k in cache]
    oss_keys = [k for k in all_keys if k.startswith("oss_")]
    holdout_keys += oss_keys[-9:]
    holdout_set = set(holdout_keys)
    train_items = [cache[k] for k in all_keys if k not in holdout_set]
    test_items = [cache[k] for k in holdout_keys]

    print("============================================================================================")
    print(" 8GB A/B TEST: L2/L3 STOCHASTIC DROPOUT + InfoNCE FOR L7..L9 AWAKENING (15 UNSEEN 128K REPOS)")
    print("============================================================================================")
    print(f"  Train={len(train_items)} repos | Holdout={len(test_items)} UNSEEN repos ({len(test_items)*2048:,} tok)")

    res = [
        run_ab("A: Standard L7..L9 (no dropout)", False, False, train_items, test_items, W_lm, dev),
        run_ab("B: +L2/L3 Dropout (p=0.35) only", True, False, train_items, test_items, W_lm, dev),
        run_ab("C: +L2/L3 Dropout + InfoNCE", True, True, train_items, test_items, W_lm, dev),
    ]
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
