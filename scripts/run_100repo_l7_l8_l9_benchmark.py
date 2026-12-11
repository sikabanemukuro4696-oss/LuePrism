r"""Step 3: 100-Repository (12.8M-Token) `L7 + L8 + L9` 42-Slot Cross-Attention Benchmark (8GB RTX 5060 Ti).

Combines the 24 cached local repos + ~76 fetched OSS repos (= ~100 coherent single-repo codebases!):
  - Compresses all new repos incrementally to `data/repo_pyramid_cache_v1.pt` (252 KB/repo).
  - Trains an ultra-slim regularized `d_attn=16` (~152K params, dropout=0.3) Cross-Attention Bridge
    on ~85 Train repos and evaluates strictly on 15 COMPLETELY UNSEEN Holdout repos (120 windows = 30,720 tokens!).
  - Compares Base D=3 vs Domain Bias Only vs L7..L9 WRONG vs L7..L9 TRUE (252 KB).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import MODEL_DIR, quantize_core_to_fp8
from tests.verify_l7_l8_l9_cross_attn_repos import (
    CACHE_PT,
    HOLDOUT_REPOS_6,
    PyramidL7L8L9CrossAttnBridge,
    compress_repo_to_pyramid,
)

OSS_DIR = Path(r"data/oss_repos_100")


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" STEP 3: 100-REPO (12.8M TOK) L7+L8+L9 PYRAMID BENCHMARK (8GB RTX 5060 Ti)")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 9
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    W_lm = model.lm_head.weight.detach().float()

    cache: Dict[str, Dict] = torch.load(CACHE_PT, map_location="cpu", weights_only=False) if CACHE_PT.exists() else {}
    oss_dirs = sorted([d for d in OSS_DIR.iterdir() if d.is_dir() and any(d.rglob("*.py"))]) if OSS_DIR.exists() else []
    print(f"  Existing cached repos: {len(cache)} | Available OSS repos: {len(oss_dirs)}", flush=True)

    t0 = time.perf_counter()
    added = 0
    for idx, rdir in enumerate(oss_dirs, 1):
        rname = f"oss_{rdir.name}"
        if rname in cache:
            continue
        py_bytes = sum(f.stat().st_size for f in rdir.rglob("*.py"))
        if py_bytes < 100_000:
            continue
        cache[rname] = compress_repo_to_pyramid(model, tok, rname, dev, repo_dir=rdir)
        added += 1
        if added % 10 == 0 or len(cache) >= 100:
            torch.save(cache, CACHE_PT)
            print(f"  [Cache={len(cache):3d}] Compressed {rname:22s} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if len(cache) >= 100:
            break
    if added > 0:
        torch.save(cache, CACHE_PT)
    print(f"  Total cached coherent 128K repos: {len(cache)} ({len(cache)*131072/1e6:.2f}M tokens!)", flush=True)

    # Split: 15 UNSEEN holdout repos (including the original 6 local holdouts + 9 OSS holdouts)
    all_keys = sorted(cache.keys())
    holdout_keys = [k for k in HOLDOUT_REPOS_6 if k in cache]
    oss_keys = [k for k in all_keys if k.startswith("oss_")]
    holdout_keys += oss_keys[-9:]
    holdout_set = set(holdout_keys)
    train_keys = [k for k in all_keys if k not in holdout_set]

    train_items = [cache[k] for k in train_keys]
    test_items = [cache[k] for k in holdout_keys]
    print(f"  Split: {len(train_items)} Train repos | {len(test_items)} UNSEEN Holdout repos ({len(test_items)*8} windows = {len(test_items)*2048:,} tok)", flush=True)

    # Ultra-slim regularized Cross-Attention Bridge (d_attn=16 -> ~153K params, 4x smaller than Step 1!)
    bridge = PyramidL7L8L9CrossAttnBridge(d_core=3072, d_l1=1536, d_attn=16, dropout=0.3).to(dev)
    print(f"  Bridge params: {sum(p.numel() for p in bridge.parameters())/1e3:.1f}K (d_attn=16, dropout=0.3)", flush=True)

    # Phase A: Fit domain bias only
    opt_b = torch.optim.AdamW([bridge.b_domain], lr=5e-3)
    for _ in range(2):
        for item in train_items:
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                ce = F.cross_entropy(F.linear(h_b + bridge(h_b, None, use_mem=False), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                opt_b.zero_grad(); ce.backward(); opt_b.step()

    # Phase B: Freeze domain bias, train ONLY the 42-slot Cross-Attention!
    bridge.b_domain.requires_grad = False
    attn_params = [p for p in bridge.parameters() if p.requires_grad]
    opt_a = torch.optim.AdamW(attn_params, lr=5e-4, weight_decay=0.1)

    bridge.train()
    for ep in range(1, 9):
        ep_on = ep_wrg = 0.0
        nw = 0
        for di, item in enumerate(train_items):
            m_true = item["mem_42"].float().to(dev)
            m_wrg = train_items[(di + 17) % len(train_items)]["mem_42"].float().to(dev)
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                d_true = bridge(h_b, m_true, use_mem=True)
                d_wrg = bridge(h_b, m_wrg, use_mem=True)
                ce_true = F.cross_entropy(F.linear(h_b + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                ce_wrg = F.cross_entropy(F.linear(h_b + d_wrg, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                loss = ce_true + 0.5 * F.relu(ce_true - ce_wrg + 0.03) + 0.1 * (d_true - bridge.b_domain).pow(2).mean()
                opt_a.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(attn_params, 1.0)
                opt_a.step()
                ep_on += float(ce_true.item()); ep_wrg += float(ce_wrg.item()); nw += 1
        if ep in (1, 4, 8):
            print(f"    Epoch {ep}/8 | Train ON={ep_on/nw:.4f} | Train WRONG={ep_wrg/nw:.4f} (gap={(ep_on-ep_wrg)/nw:+.4f})", flush=True)

    # Strict Holdout Evaluation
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

    print("\n==========================================================================")
    print(f" 100-REPO FINAL HOLDOUT ({len(test_items)} UNSEEN 128K REPOS = {tot*256:,} TOKENS, ZERO LEAK!)")
    print("==========================================================================")
    print(f"  Base D=3 (OFF)              : CE = {c_off/tot:.4f}")
    print(f"  Domain Bias Only (no L7..9) : CE = {c_dom/tot:.4f}")
    print(f"  L7..L9 WRONG (other repo)   : CE = {c_wrg/tot:.4f} (vs Dom: {(c_wrg-c_dom)/tot:+.4f})")
    print(f"  L7..L9 ON    (TRUE 252KB!)  : CE = {c_on/tot:.4f} (vs Dom: {(c_on-c_dom)/tot:+.4f} | vs WRONG: {(c_on-c_wrg)/tot:+.4f})")
    print(f"  Pure Repo-Specific Win-Rate : beats DomBias {w_dom}/{tot} ({w_dom/tot*100:.1f}%) | beats WRONG {w_wrg}/{tot} ({w_wrg/tot*100:.1f}%)")

    out_p = MODEL_DIR / "l7_l8_l9_100repo_bridge_v1.safetensors"
    safetensors_save_file({k: v.detach().to(torch.bfloat16).cpu() for k, v in bridge.state_dict().items()}, str(out_p))
    print(f"  Saved 100-Repo Pyramid Bridge ({out_p.stat().st_size/1024:.1f} KB) -> {out_p}")


if __name__ == "__main__":
    main()
