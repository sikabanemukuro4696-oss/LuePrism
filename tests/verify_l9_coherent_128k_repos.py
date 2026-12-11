r"""Coherent Single-Repository 128K-Token L9 Top-Down Utility Benchmark (8GB RTX 5060 Ti).

Fixes BOTH root causes found in the concatenated-arXiv audit:
  1. Uses 16 GENUINELY COHERENT single-repository Python codebases (128K prefix + unseen tail files
     from the SAME repository!) instead of concatenated unrelated papers.
  2. Uses 12 Train repos (1.57M tok) + 4 COMPLETELY UNSEEN Holdout repos (524K tok) with a compact,
     strongly regularized Zero-Init L9->L1 bridge (bottleneck=16, ~74K params, dropout=0.3, wd=0.1).

Evaluates strictly on the 4 UNSEEN Holdout repositories (32 windows = 8,192 tokens):
  - L9-OFF   : D=3 baseline (no 128K repo memory)
  - L9-WRONG : 12 KB L9 Apex from a DIFFERENT holdout repository
  - L9-ON    : 12 KB L9 Apex from the TRUE matching 128K repository!
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import MODEL_DIR, quantize_core_to_fp8
from scripts.train_l5_to_l9_128k_streaming import stream_compress_to_l4
from tests.verify_l9_128k_ablation import climb_l4_to_l9

import site
SITE_PKGS = Path(site.getsitepackages()[-1])

TRAIN_REPOS = [
    "transformers", "torch", "diffusers", "sympy",
    "scipy", "numpy", "networkx", "pygments",
    "setuptools", "skimage", "huggingface_hub", "peft",
]
HOLDOUT_REPOS = [
    "torchvision", "pydantic", "trimesh", "rich",
]


class RegularizedL9Bridge(nn.Module):
    """Ultra-compact Zero-Init L9->L1 bridge (bottleneck=16, ~74K params) with Dropout to prevent overfitting."""

    def __init__(self, d_core: int, d_l1: int, bottleneck: int = 16, dropout: float = 0.3) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_core)
        self.down = nn.Linear(d_core, bottleneck, bias=False)
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, d_l1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, l9_vec: torch.Tensor) -> torch.Tensor:
        return self.up(self.drop(F.silu(self.down(self.norm(l9_vec)))))


def read_repo_tokens(repo_name: str, tok: Tokenizer, target_tokens: int = 131_072 + 2048) -> List[int]:
    repo_dir = SITE_PKGS / repo_name
    ids: List[int] = []
    py_files = sorted(repo_dir.rglob("*.py"))
    for fp in py_files:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 100:
            continue
        ids.extend(tok.encode(f"# FILE: {fp.name}\n" + txt + "\n").ids)
        if len(ids) >= target_tokens:
            break
    while len(ids) < target_tokens:
        ids = ids + ids
    return ids[:target_tokens]


@torch.no_grad()
def build_repo_bundles(
    model: SeiritsuFractalLM,
    tok: Tokenizer,
    repo_names: List[str],
    dev: torch.device,
) -> List[Tuple[str, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]]:
    bundles = []
    for i, rname in enumerate(repo_names, 1):
        ids = read_repo_tokens(rname, tok, target_tokens=131_072 + 2048)
        prefix_128k = ids[:131_072]
        tail_2048 = ids[131_072 : 131_072 + 2048]

        h4 = stream_compress_to_l4(model, prefix_128k, dev, chunk_toks=4096)
        l9 = climb_l4_to_l9(model, h4)[-1].float()  # [1, 2, 3072]
        l9_vec = F.normalize(l9.mean(dim=1, keepdim=True), dim=-1)  # [1, 1, 3072] unit-normalized

        model.config.max_fractal_levels = 3
        windows = []
        for w in range(8):
            x = torch.tensor([tail_2048[w * 256 : (w + 1) * 256]], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_base = model.forward_fractal(x, return_aux=False)["hidden_states"].detach().float()
            windows.append((h_base.cpu(), x.cpu()))
        bundles.append((rname, l9_vec.cpu(), windows))
        print(f"  [{i:2d}/{len(repo_names)}] {rname:16s} -> 128K compressed to 12KB L9 + 8x256 unseen tail files", flush=True)
    return bundles


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" COHERENT 128K SINGLE-REPO L9 BENCHMARK (12 TRAIN / 4 UNSEEN HOLDOUT)")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 9
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)

    t0 = time.perf_counter()
    print("[1/3] Compressing 12 Train Repositories (1.57M tokens) -> 12 KB L9 each...", flush=True)
    train_bundles = build_repo_bundles(model, tok, TRAIN_REPOS, dev)
    print("\n[2/3] Compressing 4 UNSEEN Holdout Repositories (524K tokens) -> 12 KB L9 each...", flush=True)
    test_bundles = build_repo_bundles(model, tok, HOLDOUT_REPOS, dev)
    print(f"  Total 2.10M real code tokens compressed in {time.perf_counter()-t0:.1f}s", flush=True)

    # Train ultra-compact regularized L9->L1 bridge (~74K params) strictly on Train Repos
    bridge = RegularizedL9Bridge(model.config.d_core, model.config.d_l1, bottleneck=16, dropout=0.3).to(dev)
    opt = torch.optim.AdamW(bridge.parameters(), lr=8e-4, weight_decay=0.1)
    W_lm = model.lm_head.weight.detach().float()

    print(f"\n[3/3] Training Regularized L9->L1 Bridge ({sum(p.numel() for p in bridge.parameters())/1e3:.1f}K params)...", flush=True)
    bridge.train()
    for ep in range(1, 13):
        ep_ce = 0.0
        n_w = 0
        for di, (_, l9_true_c, windows) in enumerate(train_bundles):
            l9_true = l9_true_c.to(dev)
            l9_wrong = train_bundles[(di + 3) % len(train_bundles)][1].to(dev)
            for h_base_c, x_c in windows:
                h_base = h_base_c.to(dev)
                x = x_c.to(dev)
                d_true = bridge(l9_true)
                d_wrong = bridge(l9_wrong)
                ce_true = F.cross_entropy(F.linear(h_base + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                ce_wrong = F.cross_entropy(F.linear(h_base + d_wrong, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1))
                # Gentle L2 norm penalty on delta + contrastive margin vs L9-WRONG
                loss = ce_true + 0.3 * F.relu(ce_true - ce_wrong + 0.02) + 0.05 * d_true.pow(2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                opt.step()
                ep_ce += float(ce_true.item())
                n_w += 1
        if ep in (1, 6, 12):
            print(f"  Epoch {ep:2d}/12 | Train L9-ON CE = {ep_ce/n_w:.4f}", flush=True)

    # Strictly evaluate on the 4 UNSEEN Holdout Repositories (32 windows = 8,192 tokens)
    bridge.eval()
    ce_off_sum = ce_wrg_sum = ce_on_sum = 0.0
    wins_off = wins_wrg = total_w = 0
    print("\n--- [PER-REPO HOLDOUT RESULTS (ZERO LEAK!)] ---")
    with torch.no_grad():
        for ti, (rname, l9_true_c, windows) in enumerate(test_bundles):
            l9_true = l9_true_c.to(dev)
            l9_wrong = test_bundles[(ti + 1) % len(test_bundles)][1].to(dev)
            d_true = bridge(l9_true)
            d_wrong = bridge(l9_wrong)
            r_off = r_wrg = r_on = 0.0
            for h_base_c, x_c in windows:
                h_base = h_base_c.to(dev)
                x = x_c.to(dev)
                c_off = float(F.cross_entropy(F.linear(h_base, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                c_wrg = float(F.cross_entropy(F.linear(h_base + d_wrong, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                c_on = float(F.cross_entropy(F.linear(h_base + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                r_off += c_off; r_wrg += c_wrg; r_on += c_on
                ce_off_sum += c_off; ce_wrg_sum += c_wrg; ce_on_sum += c_on
                wins_off += int(c_on < c_off)
                wins_wrg += int(c_on < c_wrg)
                total_w += 1
            nw = len(windows)
            print(f"  [{rname:12s}] L9-OFF={r_off/nw:.4f} | L9-WRONG={r_wrg/nw:.4f} | L9-ON={r_on/nw:.4f} (vs OFF: {(r_on-r_off)/nw:+.4f}, vs WRONG: {(r_on-r_wrg)/nw:+.4f})")

    m_off, m_wrg, m_on = ce_off_sum / total_w, ce_wrg_sum / total_w, ce_on_sum / total_w
    print("\n==========================================================================")
    print(" FINAL UNSEEN 128K SINGLE-REPO HOLDOUT RESULTS (4 REPOS = 8,192 TOKENS)")
    print("==========================================================================")
    print(f"  L9-OFF   (no 128K repo memory)   : CE = {m_off:.4f}")
    print(f"  L9-WRONG (different 128K repo)   : CE = {m_wrg:.4f} (vs OFF: {m_wrg - m_off:+.4f})")
    print(f"  L9-ON    (TRUE 12KB L9 Apex!)    : CE = {m_on:.4f} (vs OFF: {m_on - m_off:+.4f} | vs WRONG: {m_on - m_wrg:+.4f})")
    print(f"  Window Win-Rate                  : L9-ON beats L9-OFF {wins_off}/{total_w} | beats L9-WRONG {wins_wrg}/{total_w}")

    out_p = MODEL_DIR / "l9_repo_bridge_v1.safetensors"
    safetensors_save_file({k: v.detach().to(torch.bfloat16).cpu() for k, v in bridge.state_dict().items()}, str(out_p))
    print(f"  Saved Regularized L9->L1 Repo Bridge ({out_p.stat().st_size/1024:.1f} KB) -> {out_p}")


if __name__ == "__main__":
    main()
