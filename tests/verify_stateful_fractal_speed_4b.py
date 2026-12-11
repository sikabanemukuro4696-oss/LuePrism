r"""Verify Exact Equivalence & O(1) Speedup of `SeiritsuStatefulCache` on `Hoshiakari-4B-Distill-v1` (8GB GPU).

Tests:
  1. Exact Logit Equivalence: compares `SeiritsuStatefulCache` step-by-step logits against
     full-sequence `SeiritsuFractalLM.forward_fractal(max_depth=3)` across chunk & L3 boundaries.
  2. Speedup vs Stateless Loop (`5.3 tok/s` baseline) on 8GB RTX 5060 Ti at:
     - Prompt len = 32 tokens  (generate 96 tokens)
     - Prompt len = 512 tokens (generate 96 tokens)
     - Prompt len = 2048 tokens (generate 96 tokens) -> proves flat O(1) decode speed!
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lueprism.inference.stateful_fractal_cache import SeiritsuStatefulCache, generate_stateful
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import quantize_core_to_fp8

REPO_ROOT = Path(__file__).resolve().parents[1]
DISTILL_DIR = REPO_ROOT / "models/Hoshiakari-4B-Distill-v1"


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(DISTILL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" 8GB RTX 5060 Ti VERIFY: STATEFUL O(T)+ FRACTAL CACHE ON 4B (FP8)")
    print("==========================================================================")

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(DISTILL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(f"  Loaded 4B-Distill-v1 in {time.perf_counter()-t0:.1f}s | Base VRAM = {vram_gb:.2f} GB / 8.00 GB", flush=True)

    # 1. Exact Equivalence Check across L2 (4-tok) and L3 (16-tok) boundaries!
    prompt = "Linear-time hierarchical memory models compress long contexts into multi-scale fractal states."
    p_ids = tok.encode(prompt).ids[:19]  # crosses 16-tok L3 boundary + 3 partial tokens!
    cache = SeiritsuStatefulCache(model, max_depth=3)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_st = cache.prefill(p_ids, dev)[0]
        # Full forward predicts token at index len(p_ids) when we pad 1 dummy token
        x_full = torch.tensor([p_ids + [0]], dtype=torch.long, device=dev)
        out_full = model.forward_fractal(x_full, max_depth=3, return_aux=False)
        logits_ref = model.lm_head(out_full["hidden_states"][:, -1:, :]).float()[0, 0]

    max_diff = float((logits_st - logits_ref).abs().max().item())
    top1_match = int(logits_st.argmax().item()) == int(logits_ref.argmax().item())
    print(f"  [Equivalence @ prefill len={len(p_ids)}] max_abs_diff={max_diff:.5f} | top1_match={top1_match}", flush=True)

    # Check 6 consecutive decode steps (crossing both 4-tok L2 and 24-tok boundaries)
    step_diffs = []
    cur_ids = list(p_ids)
    for s in range(6):
        nxt = int(logits_st.argmax().item())
        cur_ids.append(nxt)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_st = cache.step(nxt, dev)[0]
            x_full = torch.tensor([cur_ids + [0]], dtype=torch.long, device=dev)
            out_full = model.forward_fractal(x_full, max_depth=3, return_aux=False)
            logits_ref = model.lm_head(out_full["hidden_states"][:, -1:, :]).float()[0, 0]
        step_diffs.append(float((logits_st - logits_ref).abs().max().item()))
    print(f"  [Equivalence @ 6 decode steps] max_diff={max(step_diffs):.5f} (all={ [round(d, 4) for d in step_diffs] })", flush=True)

    # 2. Speedup Benchmark across Context Lengths (32, 512, 2048)
    print("\n--- [O(1) DECODE SPEED BENCHMARK: OLD STATELESS = 5.3 tok/s] ---", flush=True)
    base_ids = (p_ids * 120)
    for plen in (32, 512, 2048):
        torch.cuda.reset_peak_memory_stats(dev)
        gen_ids, pre_ms, tps = generate_stateful(model, base_ids[:plen], dev, max_new_tokens=96)
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
        print(
            f"  Prompt={plen:4d} tok -> Gen={len(gen_ids)} tok | Prefill={pre_ms:7.1f} ms | "
            f"Decode={tps:6.1f} tok/s ({tps/5.3:.1f}x vs stateless!) | PeakVRAM={peak_gb:.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
