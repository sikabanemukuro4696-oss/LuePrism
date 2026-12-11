"""Research #2 Benchmark: Triton Split-K INT4 Quantized 3-Level PHOTON RecGen (`B = 1, 4, 8, 16`).

Measures on local RTX 5060 Ti 8GB with real trained `Tomoshibi-1.5B-PHOTON-3Level-v1`:
  1. Model VRAM compression (BF16 ~3.00 GB -> INT4 ~1.3 GB)
  2. Logit cosine similarity vs BF16 baseline
  3. Real Triton Split-K INT4 RecGen throughput across B = 1, 4, 8, 16 (64 tok/seq)
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.backends.tomoshibi_batched_recgen import TomoshibiBatchedRecGenEngine, quantize_tomoshibi_int4
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def main() -> None:
    model_dir = os.path.join(ROOT, "models", "Tomoshibi-1.5B-PHOTON-3Level-v1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = Tomoshibi3LevelPHOTON.from_pretrained(model_dir, device=str(device), dtype=torch.bfloat16).eval()

    prompt = "日本の高度経済成長期に開業した東海道新幹線について、開業年と特徴を簡潔に説明してください。\n答え: "
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] < 128:
        ids = torch.cat([ids, ids[:, : 128 - ids.shape[1]]], dim=1)

    # 1) Measure BF16 baseline VRAM & reference logits
    bf16_vram = torch.cuda.memory_allocated() / (1024**3)
    with torch.inference_mode():
        ref_logits, _ = model.forward_train(ids[:, :64])
        ref_logits = ref_logits.detach().cpu().float()

    # 2) Quantize L2/L1/L0 + Bridges to Triton Split-K INT4 in-place!
    n_conv = quantize_tomoshibi_int4(model, group_size=64, quantize_lm_head=False)
    int4_vram = torch.cuda.memory_allocated() / (1024**3)

    with torch.inference_mode():
        q_logits, _ = model.forward_train(ids[:, :64])
        q_logits = q_logits.detach().cpu().float()
    cos = float(F.cosine_similarity(ref_logits.flatten(0, 1), q_logits.flatten(0, 1), dim=-1).mean().item())
    print(
        f"[INT4 Quant] converted={n_conv} Linear layers | VRAM: {bf16_vram:.2f} GB -> {int4_vram:.2f} GB "
        f"({(1 - int4_vram / bf16_vram) * 100:.1f}% reduction!) | logit_cosine={cos:.5f}",
        flush=True,
    )
    assert cos > 0.98, f"INT4 cosine too low: {cos}"

    # 3) Warmup Triton kernels & benchmark B = 1, 4, 8, 16
    eng = TomoshibiBatchedRecGenEngine(model)
    for bsz in (1, 4, 8, 16):
        _ = eng.generate_batched(ids, batch_size=bsz, max_new_tokens=16, temperature=0.8)  # JIT warmup
        torch.cuda.reset_peak_memory_stats()
        _, st = eng.generate_batched(ids, batch_size=bsz, max_new_tokens=64, temperature=0.8, top_p=0.95)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"  INT4 B={bsz:2d} | agg={st.agg_tps:7.1f} tok/s | per_seq={st.per_seq_tps:5.1f} tok/s | "
            f"total={st.total_generated_tokens:4d} tok in {st.elapsed_sec:.2f}s | peak_VRAM={peak_gb:.2f}GB",
            flush=True,
        )
    print("INT4_RECGEN_ALL_PASS", flush=True)


if __name__ == "__main__":
    main()
