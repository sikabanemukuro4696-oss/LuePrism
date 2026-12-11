r"""8GB Fixed-Wall-Clock (35s) A/B Test: ELR + Input Injection + Pass Conditioning on SeiritsuFractalLM.

Tests the 2025-2026 frontier looped latent reasoning stack (NVIDIA ELR / Koi-4B + Ouro/Huginn Input Injection)
directly on `SeiritsuFractalLM`'s shared Fractal Core (L2/L3):

  A: Baseline (No Loop, K=1)
  B: Naive Loop (K=2 fixed, no Input Injection, no Pass Conditioning)
  C: ELR + Input Injection + Pass Conditioning + Mixed-Depth (K in {1,2,3})

Evaluates Model C at Test-Time Compute K=1, K=2, K=3, and K=4 (extrapolation!)
on both In-Domain (arXiv) and OOD (WikiText-2 Test) to verify:
  1. Zero One-Loop Tax (K=1 matches or beats Baseline A)
  2. Monotonic Test-Time Compute Scaling (K=1 -> K=2 -> K=3 strictly lowers CE with 0 extra params!)
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import FRACTAL_SEIRITSU_PRESETS, SeiritsuFractalLM
from scripts.train_hoshiakari_15b_h100 import HybridNorMuonAdamW, wsd_lr_scale

REPO_ROOT = Path(__file__).resolve().parents[1]
TOK_PATH = REPO_ROOT / "models" / "Hoshiakari-4B-Distill-v1" / "tokenizer.json"
ARXIV_DIR = REPO_ROOT / "data" / "real_arxiv_2m"
WT2_PATH = REPO_ROOT / "data" / "public_benchmarks_cache" / "wikitext2_test.txt"


class ELRLoopWrapper(nn.Module):
    """Wraps SeiritsuFractalLM._run_core_at_level with ELR (Pass Cond + Input Injection + Gated Step)."""

    def __init__(self, model: SeiritsuFractalLM, mode: str = "elr", max_loops: int = 4) -> None:
        super().__init__()
        self.model = model
        self.mode = mode
        self.max_loops = max_loops
        d_c = model.config.d_core

        if mode == "elr":
            # Zero-Init Pass Conditioning + Input Injection + Learned Step Size (0.000000 at K=1!)
            self.loop_embed = nn.Parameter(torch.zeros(max_loops, 1, 1, d_c))
            self.inj_gate = nn.Parameter(torch.full((max_loops, d_c), -1.0))  # sigmoid(-1) ≈ 0.27 anchor
            self.step_gate = nn.Parameter(torch.full((max_loops, d_c), 0.15))
            self.loop_norm = nn.RMSNorm(d_c)

        self._active_k = 1
        self._install_hook()

    def _install_hook(self) -> None:
        wrapper = self
        m = self.model

        def _elr_run_core(h: torch.Tensor, lv: int) -> torch.Tensor:
            n = len(m.core_blocks)
            half = max(1, n // 2)
            # Determine blocks for this fractal level
            blocks = m.core_blocks[:half] if (m.config.use_deep_apex and lv == 1) else m.core_blocks

            # Loop 1 (k=0): identical to standard forward (ZERO One-Loop Tax!)
            h0 = h
            cur = h0
            for blk in blocks:
                cur = blk(cur)
            cur = m.core_norm(cur)

            k_loops = wrapper._active_k
            if k_loops <= 1 or wrapper.mode == "none":
                return cur

            for k in range(1, k_loops):
                idx = min(k, wrapper.max_loops - 1)
                if wrapper.mode == "naive":
                    nxt = cur
                    for blk in blocks:
                        nxt = blk(nxt)
                    cur = m.core_norm(nxt)
                else:
                    # ELR + Huginn/Ouro Input Injection + Pass Conditioning + Gated State Update
                    inj = torch.sigmoid(wrapper.inj_gate[idx]).view(1, 1, -1)
                    h_in = wrapper.loop_norm(cur + inj * h0 + wrapper.loop_embed[idx])
                    delta = h_in
                    for blk in blocks:
                        delta = blk(delta)
                    delta = m.core_norm(delta)
                    step = wrapper.step_gate[idx].view(1, 1, -1)
                    cur = m.core_norm(cur + step * delta)
            return cur

        m._run_core_at_level = _elr_run_core  # type: ignore[method-assign]

    def set_loops(self, k: int) -> None:
        self._active_k = int(k)


def load_token_blocks(tok: Tokenizer, seq_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    arxiv_ids: List[int] = []
    for p in sorted(ARXIV_DIR.glob("*.txt"))[:6]:
        arxiv_ids.extend(tok.encode(p.read_text(encoding="utf-8", errors="ignore")).ids)
    n_ax = len(arxiv_ids) // seq_len
    ax_blocks = torch.tensor(arxiv_ids[: n_ax * seq_len], dtype=torch.long).view(n_ax, seq_len)
    val_ax = ax_blocks[:32]
    train_ax = ax_blocks[32:]

    wt2_ids = tok.encode(WT2_PATH.read_text(encoding="utf-8")).ids
    n_wt = min(32, len(wt2_ids) // seq_len)
    val_wt2 = torch.tensor(wt2_ids[: n_wt * seq_len], dtype=torch.long).view(n_wt, seq_len)
    return train_ax, val_ax, val_wt2


@torch.no_grad()
def eval_ce(wrapper: ELRLoopWrapper, blocks: torch.Tensor, dev: torch.device, k: int) -> float:
    wrapper.eval()
    wrapper.set_loops(k)
    tot, n = 0.0, 0
    for i in range(0, blocks.shape[0], 4):
        x = blocks[i : i + 4].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = wrapper.model.forward_fractal(x, max_depth=3, return_aux=False)["hidden_states"]
            lg = wrapper.model.lm_head(h).float()
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x.reshape(-1), reduction="sum").item()
        n += x.numel()
    wrapper.train()
    return tot / max(1, n)


def run_variant(
    name: str,
    mode: str,
    train_ax: torch.Tensor,
    val_ax: torch.Tensor,
    val_wt2: torch.Tensor,
    dev: torch.device,
    wall_sec: float = 35.0,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(42)

    cfg = FRACTAL_SEIRITSU_PRESETS["fractal-seiritsu-150m"]
    base = SeiritsuFractalLM(cfg).to(dev, dtype=torch.bfloat16)
    wrapper = ELRLoopWrapper(base, mode=mode, max_loops=4).to(dev, dtype=torch.bfloat16)
    opt = HybridNorMuonAdamW(wrapper, lr_muon=0.02, lr_adam=3e-4, use_8bit=True)

    t0 = time.perf_counter()
    step = 0
    total_tok = 0
    # Deterministic mixed-depth schedule for ELR: 50% K=1, 30% K=2, 20% K=3
    elr_cycle = [1, 2, 1, 3, 1, 2, 1, 2, 1, 3]

    while (time.perf_counter() - t0) < wall_sec:
        prog = min(1.0, (time.perf_counter() - t0) / wall_sec)
        lr_s = wsd_lr_scale(int(prog * 1000), 1000)
        depth = 2 if prog < 0.65 else 3
        opt.set_lr_scale(lr_s)
        opt.zero_grad()

        if mode == "none":
            k_train = 1
        elif mode == "naive":
            k_train = 2
        else:
            k_train = elr_cycle[step % len(elr_cycle)]
        wrapper.set_loops(k_train)

        idx = torch.randint(0, train_ax.shape[0], (2,))
        x = train_ax.index_select(0, idx).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = wrapper.model.forward_fractal(x, max_depth=depth, return_aux=False)["hidden_states"]
            lg = wrapper.model.lm_head(h).float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()

        step += 1
        total_tok += x.numel()

    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)

    eval_ks = [1] if mode == "none" else ([1, 2, 3] if mode == "naive" else [1, 2, 3, 4])
    scores = {}
    for k in eval_ks:
        ax_ce = eval_ce(wrapper, val_ax, dev, k=k)
        wt_ce = eval_ce(wrapper, val_wt2, dev, k=k)
        scores[f"K={k}"] = {"arXiv": round(ax_ce, 4), "WT2": round(wt_ce, 4)}

    score_str = " | ".join([f"{kk}: arXiv={vv['arXiv']:.4f} WT2={vv['WT2']:.4f}" for kk, vv in scores.items()])
    print(f"  [{name:28s}] Steps={step:3d} ({total_tok/1000:5.1f}K tok) | Peak={peak_gb:.2f}GB | {score_str}", flush=True)

    res = {
        "name": name,
        "mode": mode,
        "steps": step,
        "tokens": total_tok,
        "peak_vram_gb": round(peak_gb, 2),
        "scores": scores,
    }
    del wrapper, base, opt
    return res


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    train_ax, val_ax, val_wt2 = load_token_blocks(tok, seq_len=256)

    print("======================================================================================================")
    print(" 8GB FIXED-WALL-CLOCK (35s) A/B: STANDARD vs NAIVE LOOP vs ELR (+Input Injection +Pass Cond +MixDepth)")
    print("======================================================================================================")
    out = []
    out.append(run_variant("A: Baseline (No Loop, K=1)", "none", train_ax, val_ax, val_wt2, dev, wall_sec=35.0))
    out.append(run_variant("B: Naive Loop (Fixed K=2)", "naive", train_ax, val_ax, val_wt2, dev, wall_sec=35.0))
    out.append(run_variant("C: ELR+Inj+PassCond (MixK)", "elr", train_ax, val_ax, val_wt2, dev, wall_sec=35.0))

    rep_path = REPO_ROOT / "models" / "Hoshiakari-4B-Distill-v1" / "bench_elr_loop_reasoning_ab.json"
    rep_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report -> {rep_path}")


if __name__ == "__main__":
    main()
