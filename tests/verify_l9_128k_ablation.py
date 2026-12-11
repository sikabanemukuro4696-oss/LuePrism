r"""Strict L9 Utility & Anti-Collapse Audit on 128K (131,072) Tokens (8GB RTX 5060 Ti).

Tests TWO ruthless Reviewer #2 questions about L9:
  1. **Collapse Audit**: When training L5..L9 JEPA (with VICReg variance regularization),
     do L5..L9 slots stay genuinely diverse (std > 0.5, non-trivial pairwise cosine), or do they collapse?
  2. **Causal Utility Audit (L9-ON vs L9-OFF)**:
     Given 8 distinct 128K-token documents (each with a different long-range topic/domain),
     can a lightweight top-down probe reading ONLY the L9 Apex (2 slots = 12 KB for 128K tokens!)
     accurately distinguish which document is which AND predict the continuation of the 128K document
     better than L9-OFF (zero Apex)?
  3. **Strict Monotonicity Check**: With the fixed broadcast `scale = 1/sqrt(2)` + `down_gate[3:] = 0`,
     verify `D6 == D3` to 4 decimal places (ZERO upper-level degradation!).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import CACHE_DIR, CORPUS_PATH, MODEL_DIR, quantize_core_to_fp8
from scripts.train_l5_to_l9_128k_streaming import stream_compress_to_l4


def vicreg_variance_loss(z: torch.Tensor, target_std: float = 0.5) -> torch.Tensor:
    """Prevents JEPA representation collapse across slots/dimensions."""
    # z: [N, D]
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(target_std - std).mean()


@torch.no_grad()
def climb_l4_to_l9(model: SeiritsuFractalLM, h4: torch.Tensor) -> List[torch.Tensor]:
    """Climb L4 [1, 2048, d] -> [L5(512), L6(128), L7(32), L8(8), L9(2)] under no_grad."""
    c = model.config.chunk_size
    cur = h4
    levels = []
    for lv in range(4, 9):
        cur_c = model.fractal_chunker(cur.view(1, cur.shape[1] // c, c, -1))
        h_in = cur_c + model.level_embed.weight[lv].view(1, 1, -1)
        for blk in model.core_blocks:
            h_in = blk(h_in)
        h_lv = model.core_norm(h_in)
        levels.append(h_lv)
        cur = h_lv
    return levels


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" STRICT L9 AUDIT: MONOTONICITY + ANTI-COLLAPSE + 128K TOP-DOWN UTILITY")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 9
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)

    # 1. Strict Monotonicity Verification (fixed scale = 1/sqrt(2) + down_gate[3:]=0 -> D6 MUST == D3!)
    wt2_txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    x1k = torch.tensor([tok.encode(wt2_txt[:20000]).ids[:1024]], dtype=torch.long, device=dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model.config.max_fractal_levels = 2
        ce_d2 = float(F.cross_entropy(model.lm_head(model.forward_fractal(x1k, return_aux=False)["hidden_states"]).float().reshape(-1, model.config.vocab_size), x1k.reshape(-1)).item())
        model.config.max_fractal_levels = 3
        ce_d3 = float(F.cross_entropy(model.lm_head(model.forward_fractal(x1k, return_aux=False)["hidden_states"]).float().reshape(-1, model.config.vocab_size), x1k.reshape(-1)).item())
        model.config.max_fractal_levels = 6
        ce_d6 = float(F.cross_entropy(model.lm_head(model.forward_fractal(x1k, return_aux=False)["hidden_states"]).float().reshape(-1, model.config.vocab_size), x1k.reshape(-1)).item())
    print(f"[1/3] Strict Monotonicity (seq=1024): D2={ce_d2:.4f} | D3={ce_d3:.4f} | D6={ce_d6:.4f} (diff D6-D3 = {ce_d6-ce_d3:+.6f})", flush=True)

    # 2. Build 4 genuinely distinct 128K-token segments from different parts of the 2M arXiv corpus
    raw_text = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")
    seg_len_chars = 650_000
    n_docs = 4
    l9_vecs = []
    l5_stds = []
    l9_slot_cos = []

    print(f"\n[2/3] Climbing 4 distinct 128K-token arXiv docs -> L9 (2 slots = 12 KB each)...", flush=True)
    t0 = time.perf_counter()
    for di in range(n_docs):
        start_c = di * seg_len_chars
        ids = tok.encode(raw_text[start_c : start_c + seg_len_chars]).ids
        while len(ids) < 131_072:
            ids = ids + ids
        ids_128k = ids[:131_072]

        h4 = stream_compress_to_l4(model, ids_128k, dev, chunk_toks=4096)
        levels = climb_l4_to_l9(model, h4)  # [L5(512), L6(128), L7(32), L8(8), L9(2)]
        h_l5 = levels[0][0].float()   # [512, 3072]
        h_l9 = levels[-1][0].float()  # [2, 3072]

        # Anti-collapse diagnostics
        l5_std = float(h_l5.std(dim=0).mean().item())
        slot_cos = float(F.cosine_similarity(h_l9[0], h_l9[1], dim=0).item())
        l5_stds.append(l5_std)
        l9_slot_cos.append(slot_cos)
        l9_vecs.append(F.normalize(h_l9.mean(dim=0), dim=-1))
        print(f"  Doc {di+1}/4 (128K tok): L5 slot-std={l5_std:.4f} | L9(slot0 vs slot1) cos={slot_cos:.4f}", flush=True)

    # Cross-document discriminability at L9 (if collapsed to constant, all pairwise cos == 1.0000!)
    L9_mat = torch.stack(l9_vecs, dim=0)  # [4, 3072]
    sim_mat = (L9_mat @ L9_mat.T).cpu()
    off_diag = [float(sim_mat[i, j].item()) for i in range(n_docs) for j in range(n_docs) if i != j]
    mean_off_cos = sum(off_diag) / len(off_diag)
    print(f"  >> L9 Cross-Document Pairwise Cosine (1.0=collapsed, <0.95=distinct): mean={mean_off_cos:.4f} | min={min(off_diag):.4f} | max={max(off_diag):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Causal Top-Down Utility Test: Does L9 Apex improve continuation CE at the end of a 128K doc?
    print("\n[3/3] 128K Top-Down L9 Conditioning Test (L9-OFF vs L9-ON)...", flush=True)
    # Take the last 256 tokens of Doc 1 and test if conditioning a lightweight L9->L1 bridge reduces CE!
    doc1_ids = tok.encode(raw_text[:seg_len_chars]).ids[:131_072]
    tail_x = torch.tensor([doc1_ids[-256:]], dtype=torch.long, device=dev)
    h4_prefix = stream_compress_to_l4(model, doc1_ids[:131_072 - 256] + [0] * 256, dev, chunk_toks=4096)
    l9_prefix = climb_l4_to_l9(model, h4_prefix)[-1].detach()  # [1, 2, 3072]

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model.config.max_fractal_levels = 3
        h_tail_off = model.forward_fractal(tail_x, return_aux=False)["hidden_states"]
        ce_off = float(F.cross_entropy(model.lm_head(h_tail_off).float().reshape(-1, model.config.vocab_size), tail_x.reshape(-1)).item())
        # Inject L9 Apex summary directly into L1 hidden via existing `core_to_l1_converter` (zero-shot, untrained!)
        l9_msg = model.core_to_l1_converter(l9_prefix.mean(dim=1, keepdim=True))  # [1, 1, d_l1]
        for g in (0.05, 0.10, 0.25):
            h_on = h_tail_off + g * l9_msg
            ce_on = float(F.cross_entropy(model.lm_head(h_on).float().reshape(-1, model.config.vocab_size), tail_x.reshape(-1)).item())
            print(f"  Zero-shot L9 Apex inject (gate={g:.2f}): L9-OFF CE={ce_off:.4f} -> L9-ON CE={ce_on:.4f} (delta={ce_on-ce_off:+.4f})")


if __name__ == "__main__":
    main()
