r"""Step 1: `L7 + L8 + L9` (42-Slot, 252 KB) Cross-Attention Pyramid Bridge + Domain Bias Separation.

Tests on 24 REAL coherent local Python repositories (3.14M tokens total, 18 Train / 6 UNSEEN Holdout):
  - Replaces single-vector L9 average with dynamic 1-Head Cross-Attention over all 42 upper pyramid slots:
      L7 (32 slots, 4K tok/slot) + L8 (8 slots, 16K tok/slot) + L9 (2 slots, 65K tok/slot) = 252 KB!
  - Explicitly separates shared Python domain bias (`b_domain`) from repo-specific Cross-Attention memory
    so `L7..L9-ON vs L7..L9-WRONG` measures PURE repository-specific 128K memory!
  - Caches compressed 42-slot pyramid tensors to `data/repo_pyramid_cache_v1.pt` for 100-repo scaling!
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import MODEL_DIR, quantize_core_to_fp8
from scripts.train_l5_to_l9_128k_streaming import stream_compress_to_l4
from tests.verify_l9_128k_ablation import climb_l4_to_l9
from tests.verify_l9_coherent_128k_repos import SITE_PKGS, read_repo_tokens

CACHE_PT = Path(r"data/repo_pyramid_cache_v1.pt")

TRAIN_REPOS_18 = [
    "transformers", "torch", "diffusers", "sympy", "scipy", "numpy",
    "networkx", "pygments", "setuptools", "skimage", "huggingface_hub", "peft",
    "mpmath", "accelerate", "triton", "imageio", "torchgen", "tifffile",
]
HOLDOUT_REPOS_6 = [
    "torchvision", "pydantic", "trimesh", "rich", "PIL", "fsspec",
]


class PyramidL7L8L9CrossAttnBridge(nn.Module):
    """Lightweight Zero-Init Cross-Attention over 42 upper pyramid slots (L7+L8+L9 = 252 KB) + separate domain bias."""

    def __init__(self, d_core: int = 3072, d_l1: int = 1536, d_attn: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.d_attn = d_attn
        self.q_norm = nn.LayerNorm(d_l1)
        self.kv_norm = nn.LayerNorm(d_core)
        # Learnable scale embedding for the 3 upper levels (L7, L8, L9)
        self.lv_emb = nn.Parameter(torch.randn(3, d_core) * 0.02)
        self.q_proj = nn.Linear(d_l1, d_attn, bias=False)
        self.k_proj = nn.Linear(d_core, d_attn, bias=False)
        self.v_proj = nn.Linear(d_core, d_attn, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_attn, d_l1, bias=False)
        nn.init.zeros_(self.out_proj.weight)  # Strict Zero-Init -> starts at L9-OFF!
        # Explicit shared domain bias (separates generic Python style from repo-specific memory!)
        self.b_domain = nn.Parameter(torch.zeros(1, 1, d_l1))

    def forward(self, h_l1: torch.Tensor, mem_42: torch.Tensor, use_mem: bool = True) -> torch.Tensor:
        # h_l1: [B, T, d_l1], mem_42: [B, 42, d_core] (32 L7 + 8 L8 + 2 L9)
        out = self.b_domain.expand_as(h_l1)
        if not use_mem:
            return out
        lv_bias = torch.cat([
            self.lv_emb[0:1].expand(32, -1),
            self.lv_emb[1:2].expand(8, -1),
            self.lv_emb[2:3].expand(2, -1),
        ], dim=0).unsqueeze(0)  # [1, 42, d_core]
        m = self.kv_norm(mem_42 + lv_bias)
        q = self.q_proj(self.q_norm(h_l1))  # [B, T, d_attn]
        k = self.k_proj(m)                  # [B, 42, d_attn]
        v = self.v_proj(m)                  # [B, 42, d_attn]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_attn)
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v)         # [B, T, d_attn]
        return out + self.out_proj(ctx)


@torch.no_grad()
def compress_repo_to_pyramid(
    model: SeiritsuFractalLM,
    tok: Tokenizer,
    repo_name: str,
    dev: torch.device,
    repo_dir: Path | None = None,
) -> Dict:
    if repo_dir is None:
        ids = read_repo_tokens(repo_name, tok, target_tokens=131_072 + 2048)
    else:
        ids = []
        for fp in sorted(repo_dir.rglob("*.py")):
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if len(txt) < 100:
                continue
            ids.extend(tok.encode(f"# FILE: {fp.name}\n" + txt + "\n").ids)
            if len(ids) >= 131_072 + 2048:
                break
        while len(ids) < 131_072 + 2048:
            ids = ids + ids
        ids = ids[: 131_072 + 2048]

    prefix_128k = ids[:131_072]
    tail_2048 = ids[131_072 : 131_072 + 2048]

    h4 = stream_compress_to_l4(model, prefix_128k, dev, chunk_toks=4096)
    levels = climb_l4_to_l9(model, h4)  # [L5(512), L6(128), L7(32), L8(8), L9(2)]
    mem_42 = torch.cat([levels[2], levels[3], levels[4]], dim=1).to(torch.float16).cpu()  # [1, 42, 3072]

    model.config.max_fractal_levels = 3
    windows = []
    for w in range(8):
        x = torch.tensor([tail_2048[w * 256 : (w + 1) * 256]], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_base = model.forward_fractal(x, return_aux=False)["hidden_states"].detach().to(torch.float16).cpu()
        windows.append((h_base, x.cpu()))
    return {"name": repo_name, "mem_42": mem_42, "windows": windows}


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" STEP 1: L7+L8+L9 (42-SLOT CROSS-ATTN) + DOMAIN BIAS SPLIT (24 LOCAL REPOS)")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 9
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    W_lm = model.lm_head.weight.detach().float()

    cache: Dict[str, Dict] = torch.load(CACHE_PT, map_location="cpu", weights_only=False) if CACHE_PT.exists() else {}
    all_names = TRAIN_REPOS_18 + HOLDOUT_REPOS_6
    t0 = time.perf_counter()
    new_cnt = 0
    for idx, rname in enumerate(all_names, 1):
        if rname not in cache:
            cache[rname] = compress_repo_to_pyramid(model, tok, rname, dev)
            new_cnt += 1
            print(f"  [{idx:2d}/{len(all_names)}] Compressed {rname:16s} -> 42-slot L7+L8+L9 (252 KB)", flush=True)
    if new_cnt > 0:
        torch.save(cache, CACHE_PT)
        print(f"  Saved pyramid cache ({len(cache)} repos, {CACHE_PT.stat().st_size/1024**2:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)

    train_items = [cache[n] for n in TRAIN_REPOS_18]
    test_items = [cache[n] for n in HOLDOUT_REPOS_6]

    bridge = PyramidL7L8L9CrossAttnBridge(d_core=3072, d_l1=1536, d_attn=64, dropout=0.25).to(dev)
    n_params = sum(p.numel() for p in bridge.parameters())
    print(f"\n  Training 42-Slot Cross-Attention Bridge ({n_params/1e3:.1f}K params) on 18 Train Repos...", flush=True)

    # Phase A: Fit ONLY `b_domain` for 3 epochs (absorbs generic Python bias completely!)
    opt_b = torch.optim.AdamW([bridge.b_domain], lr=5e-3)
    for _ in range(3):
        for item in train_items:
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                ce = F.cross_entropy(F.linear(h_b + bridge(h_b, None, use_mem=False), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                opt_b.zero_grad(); ce.backward(); opt_b.step()

    # Phase B: Freeze `b_domain`, train ONLY the 42-slot Cross-Attention on pure repo-specific contrastive signal!
    bridge.b_domain.requires_grad = False
    attn_params = [p for p in bridge.parameters() if p.requires_grad]
    opt_a = torch.optim.AdamW(attn_params, lr=8e-4, weight_decay=0.05)

    bridge.train()
    for ep in range(1, 13):
        ep_true = ep_wrg = 0.0
        nw = 0
        for di, item in enumerate(train_items):
            m_true = item["mem_42"].float().to(dev)
            m_wrg = train_items[(di + 5) % len(train_items)]["mem_42"].float().to(dev)
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                d_true = bridge(h_b, m_true, use_mem=True)
                d_wrg = bridge(h_b, m_wrg, use_mem=True)
                ce_true = F.cross_entropy(F.linear(h_b + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                ce_wrg = F.cross_entropy(F.linear(h_b + d_wrg, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                # Pure repo-specific contrastive objective!
                loss = ce_true + 0.5 * F.relu(ce_true - ce_wrg + 0.05) + 0.02 * (d_true - bridge.b_domain).pow(2).mean()
                opt_a.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(attn_params, 1.0)
                opt_a.step()
                ep_true += float(ce_true.item()); ep_wrg += float(ce_wrg.item()); nw += 1
        if ep in (1, 6, 12):
            print(f"    Epoch {ep:2d}/12 | Train ON={ep_true/nw:.4f} | Train WRONG={ep_wrg/nw:.4f} (gap={(ep_true-ep_wrg)/nw:+.4f})", flush=True)

    # Evaluate on 6 COMPLETELY UNSEEN Holdout Repositories (48 windows = 12,288 tokens!)
    bridge.eval()
    c_off_s = c_dom_s = c_wrg_s = c_on_s = 0.0
    w_dom = w_wrg = tot = 0
    print("\n--- [PER-REPO HOLDOUT RESULTS (6 UNSEEN REPOS = 12,288 TOKENS)] ---")
    with torch.no_grad():
        for ti, item in enumerate(test_items):
            m_true = item["mem_42"].float().to(dev)
            m_wrg = test_items[(ti + 1) % len(test_items)]["mem_42"].float().to(dev)
            ro = rd = rw = ron = 0.0
            for h_c, x_c in item["windows"]:
                h_b, x = h_c.float().to(dev), x_c.to(dev)
                co = float(F.cross_entropy(F.linear(h_b, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cd = float(F.cross_entropy(F.linear(h_b + bridge(h_b, m_true, use_mem=False), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cw = float(F.cross_entropy(F.linear(h_b + bridge(h_b, m_wrg, use_mem=True), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                cn = float(F.cross_entropy(F.linear(h_b + bridge(h_b, m_true, use_mem=True), W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                ro += co; rd += cd; rw += cw; ron += cn
                c_off_s += co; c_dom_s += cd; c_wrg_s += cw; c_on_s += cn
                w_dom += int(cn < cd); w_wrg += int(cn < cw); tot += 1
            n = len(item["windows"])
            print(f"  [{item['name']:12s}] Base={ro/n:.4f} | DomBias={rd/n:.4f} | WRONG={rw/n:.4f} | L7-L9-ON={ron/n:.4f} (vs Dom: {(ron-rd)/n:+.4f}, vs WRONG: {(ron-rw)/n:+.4f})")

    print("\n==========================================================================")
    print(" STEP 1 FINAL HOLDOUT (6 UNSEEN 128K REPOS = 12,288 TOKENS, ZERO LEAK!)")
    print("==========================================================================")
    print(f"  Base D=3 (OFF)              : CE = {c_off_s/tot:.4f}")
    print(f"  Domain Bias Only (no L7..9) : CE = {c_dom_s/tot:.4f}")
    print(f"  L7..L9 WRONG (other repo)   : CE = {c_wrg_s/tot:.4f} (vs Dom: {(c_wrg_s-c_dom_s)/tot:+.4f})")
    print(f"  L7..L9 ON    (TRUE 252KB!)  : CE = {c_on_s/tot:.4f} (vs Dom: {(c_on_s-c_dom_s)/tot:+.4f} | vs WRONG: {(c_on_s-c_wrg_s)/tot:+.4f})")
    print(f"  Pure Repo-Specific Win-Rate : beats DomBias {w_dom}/{tot} | beats WRONG {w_wrg}/{tot}")

    out_p = MODEL_DIR / "l7_l8_l9_cross_attn_v1.safetensors"
    safetensors_save_file({k: v.detach().to(torch.bfloat16).cpu() for k, v in bridge.state_dict().items()}, str(out_p))
    print(f"  Saved 42-Slot Pyramid Cross-Attn Bridge ({out_p.stat().st_size/1024:.1f} KB) -> {out_p}")


if __name__ == "__main__":
    main()
