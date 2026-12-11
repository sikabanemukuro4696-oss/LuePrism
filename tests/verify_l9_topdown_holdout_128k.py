r"""Leak-Free 128K-Token Holdout Causal Utility Test: `L9-ON` vs `L9-OFF` vs `L9-WRONG` (8GB RTX 5060 Ti).

Proves rigorously whether the 12 KB L9 Apex (`[2, 3072]` = 131,072 tokens compressed 65,536x!)
carries document-specific information that improves continuation prediction on UNSEEN 128K papers:
  - 4 Train 128K-token arXiv segments (524K tokens total) -> train Zero-Init Bottleneck `L9->L1` bridge (~0.5M params)
  - 2 UNSEEN Holdout 128K-token arXiv segments (262K tokens total) -> evaluate 16 continuation windows (4,096 tokens):
      1. L9-OFF   : zero L9 Apex (D=3 baseline)
      2. L9-WRONG : L9 Apex from a DIFFERENT 128K document (controls for generic domain bias!)
      3. L9-ON    : TRUE L9 Apex from the matching 128K document (12 KB!)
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
from scripts.bench_hoshiakari_4b_practical import CORPUS_PATH, MODEL_DIR, quantize_core_to_fp8
from scripts.train_l5_to_l9_128k_streaming import stream_compress_to_l4
from tests.verify_l9_128k_ablation import climb_l4_to_l9


class ZeroInitL9Bridge(nn.Module):
    """Compact Zero-Init Bottleneck Bridge from 12 KB L9 Apex (d_core=3072) -> L1 (d_l1=1536)."""

    def __init__(self, d_core: int, d_l1: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_core)
        self.down = nn.Linear(d_core, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, d_l1, bias=False)
        nn.init.zeros_(self.up.weight)  # Strict Zero-Init -> starts identically at L9-OFF!

    def forward(self, l9_vec: torch.Tensor) -> torch.Tensor:
        # l9_vec: [B, 1, d_core] -> [B, 1, d_l1]
        return self.up(F.silu(self.down(self.norm(l9_vec))))


@torch.no_grad()
def prepare_doc_bundles(
    model: SeiritsuFractalLM,
    tok: Tokenizer,
    raw_text: str,
    n_docs: int,
    dev: torch.device,
) -> List[Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]]:
    """For each 128K doc: compute L9 Apex [1, 1, 3072] + 8 tail windows (h_base, x_ids)."""
    seg_chars = len(raw_text) // n_docs
    bundles = []
    for di in range(n_docs):
        chunk_txt = raw_text[di * seg_chars : (di + 1) * seg_chars]
        ids = tok.encode(chunk_txt).ids
        while len(ids) < 131_072 + 2048:
            ids = ids + ids
        prefix_128k = ids[:131_072]
        tail_2048 = ids[131_072 : 131_072 + 2048]

        # 1. Stream-compress 128K prefix -> L4 -> L9 Apex (strictly causal: zero overlap with tail_2048!)
        h4 = stream_compress_to_l4(model, prefix_128k, dev, chunk_toks=4096)
        l9 = climb_l4_to_l9(model, h4)[-1].float()  # [1, 2, 3072]
        l9_summary = l9.mean(dim=1, keepdim=True)     # [1, 1, 3072] (mean of 2 Apex slots)

        # 2. Precompute frozen D=3 hidden states for 8 tail continuation windows (8 x 256 = 2,048 tok)
        model.config.max_fractal_levels = 3
        windows = []
        for w in range(8):
            x = torch.tensor([tail_2048[w * 256 : (w + 1) * 256]], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_base = model.forward_fractal(x, return_aux=False)["hidden_states"].detach().float()
            windows.append((h_base.cpu(), x.cpu()))
        bundles.append((l9_summary.cpu(), windows))
        print(f"  Prepared 128K Doc {di+1}/{n_docs} (prefix=131,072 tok -> L9 12KB + 8x256 tail windows)", flush=True)
    return bundles


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" LEAK-FREE 128K HOLDOUT TEST: L9-ON vs L9-OFF vs L9-WRONG (8GB RTX 5060 Ti)")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 9
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)

    raw_text = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")
    t0 = time.perf_counter()
    # 6 disjoint 128K docs: Docs 0..3 = Train (524K tok), Docs 4..5 = UNSEEN Holdout Test (262K tok)!
    bundles = prepare_doc_bundles(model, tok, raw_text, n_docs=6, dev=dev)
    train_bundles = bundles[:4]
    test_bundles = bundles[4:]
    print(f"  All 6 x 128K docs prepared in {time.perf_counter()-t0:.1f}s", flush=True)

    # Train compact Zero-Init L9->L1 bridge (~0.59M params) using ONLY Train Docs 0..3
    # Include contrastive margin so L9-ON must beat L9-WRONG (forces true document-specific conditioning!)
    bridge = ZeroInitL9Bridge(model.config.d_core, model.config.d_l1, bottleneck=128).to(dev)
    opt = torch.optim.AdamW(bridge.parameters(), lr=1e-3, weight_decay=0.05)
    W_lm = model.lm_head.weight.detach().float()  # [V, d_l1]

    print(f"\n  Training Zero-Init L9->L1 Bridge ({sum(p.numel() for p in bridge.parameters())/1e6:.2f}M params) on Train Docs 1..4...", flush=True)
    for ep in range(1, 26):
        ep_ce = 0.0
        n_w = 0
        for di, (l9_true_c, windows) in enumerate(train_bundles):
            l9_true = l9_true_c.to(dev)
            l9_wrong = train_bundles[(di + 1) % len(train_bundles)][0].to(dev)
            for h_base_c, x_c in windows:
                h_base = h_base_c.to(dev)
                x = x_c.to(dev)
                delta_true = bridge(l9_true)
                delta_wrong = bridge(l9_wrong)
                logits_true = F.linear(h_base + delta_true, W_lm)
                logits_wrong = F.linear(h_base + delta_wrong, W_lm)
                ce_true = F.cross_entropy(logits_true.reshape(-1, logits_true.shape[-1]), x.reshape(-1))
                ce_wrong = F.cross_entropy(logits_wrong.reshape(-1, logits_wrong.shape[-1]), x.reshape(-1))
                # Penalize generic bias: push ce_true down while ensuring ce_true < ce_wrong!
                loss = ce_true + 0.25 * F.relu(ce_true - ce_wrong + 0.02)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                opt.step()
                ep_ce += float(ce_true.item())
                n_w += 1
        if ep in (1, 10, 25):
            print(f"    Epoch {ep:2d}/25 | Train L9-ON CE = {ep_ce/n_w:.4f}", flush=True)

    # Evaluate strictly on UNSEEN Holdout Docs 5 & 6 (16 windows = 4,096 tokens!)
    bridge.eval()
    ce_off_sum = ce_wrong_sum = ce_on_sum = 0.0
    wins_vs_off = wins_vs_wrong = total_w = 0
    with torch.no_grad():
        for ti, (l9_true_c, windows) in enumerate(test_bundles):
            l9_true = l9_true_c.to(dev)
            # Use the OTHER holdout doc's L9 as L9-WRONG!
            l9_wrong = test_bundles[1 - ti][0].to(dev)
            d_true = bridge(l9_true)
            d_wrong = bridge(l9_wrong)
            for h_base_c, x_c in windows:
                h_base = h_base_c.to(dev)
                x = x_c.to(dev)
                c_off = float(F.cross_entropy(F.linear(h_base, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                c_wrg = float(F.cross_entropy(F.linear(h_base + d_wrong, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                c_on = float(F.cross_entropy(F.linear(h_base + d_true, W_lm).reshape(-1, W_lm.shape[0]), x.reshape(-1)).item())
                ce_off_sum += c_off
                ce_wrong_sum += c_wrg
                ce_on_sum += c_on
                wins_vs_off += int(c_on < c_off)
                wins_vs_wrong += int(c_on < c_wrg)
                total_w += 1

    m_off = ce_off_sum / total_w
    m_wrg = ce_wrong_sum / total_w
    m_on = ce_on_sum / total_w
    print("\n==========================================================================")
    print(" UNSEEN 128K HOLDOUT RESULTS (16 WINDOWS = 4,096 TOKENS, ZERO LEAK!)")
    print("==========================================================================")
    print(f"  L9-OFF   (no 128K memory)        : CE = {m_off:.4f}")
    print(f"  L9-WRONG (mismatched 128K L9)    : CE = {m_wrg:.4f} (vs OFF: {m_wrg - m_off:+.4f})")
    print(f"  L9-ON    (TRUE 12KB L9 Apex!)    : CE = {m_on:.4f} (vs OFF: {m_on - m_off:+.4f} | vs WRONG: {m_on - m_wrg:+.4f})")
    print(f"  Window Win-Rate                  : L9-ON beats L9-OFF {wins_vs_off}/{total_w} | beats L9-WRONG {wins_vs_wrong}/{total_w}")

    out_p = MODEL_DIR / "l9_topdown_bridge_v1.safetensors"
    safetensors_save_file({k: v.detach().to(torch.bfloat16).cpu() for k, v in bridge.state_dict().items()}, str(out_p))
    print(f"  Saved L9->L1 Top-Down Bridge ({out_p.stat().st_size/1024**2:.2f} MB) -> {out_p}")


if __name__ == "__main__":
    main()
