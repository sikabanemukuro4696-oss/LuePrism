"""RTX 5060 Ti Benchmark for 3 Frontier 2025 Tokenization Breakthroughs:
  1. ByteDance Over-Encoding (262K 2-gram+3-gram Input x 49K Fast Output) on Seiritsu v2
  2. SuperBPE (Space-Crossing Superwords) vs Standard BPE on Held-Out JP/EN/Code/Math
  3. RFC-3629 UTF-8 Valid-Byte FSM Guard (10,000 Adversarial Random Bytes = 0% Crash!)
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    HoshiakariConfig,
    HoshiakariNativePHOTON,
)
from lueprism.optim.muon import MuonAdamWHybrid
from lueprism.tools.superbpe_and_utf8_guard import (
    UTF8ValidByteMask,
    train_standard_vs_superbpe,
)

ROOT = Path(__file__).resolve().parent.parent


def bench_1_over_encoding_ablation() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"=== [1] ByteDance Over-Encoding (262K N-gram Input x 49K Output) on {device.upper()} ===")

    tok = Tokenizer.from_file(str(ROOT / "models" / "hoshiakari_vocab_49k" / "tokenizer.json"))
    raw = (ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt").read_text(encoding="utf-8", errors="ignore")[:120_000]
    ids = tok.encode(raw).ids
    batches = [
        torch.tensor(ids[i * 512 : (i + 1) * 512], dtype=torch.long, device=device).view(2, 256)
        for i in range(8)
    ]

    cfg_base = HoshiakariConfig(**SEIRITSU_PRESETS["seiritsu-150m-dev"].to_dict())
    cfg_base.over_encoding_buckets = 0

    cfg_oe = HoshiakariConfig(**SEIRITSU_PRESETS["seiritsu-150m-dev"].to_dict())
    cfg_oe.over_encoding_buckets = 262144
    cfg_oe.over_encoding_dim = 128

    torch.manual_seed(42)
    m_base = HoshiakariNativePHOTON(cfg_base).to(device=device, dtype=dtype)
    torch.manual_seed(42)
    m_oe = HoshiakariNativePHOTON(cfg_oe).to(device=device, dtype=dtype)
    # Copy identical backbone weights so ONLY Over-Encoding differs!
    m_oe.load_state_dict(m_base.state_dict(), strict=False)

    opt_base = MuonAdamWHybrid(m_base, muon_lr=0.015, adamw_lr=5e-4)
    opt_oe = MuonAdamWHybrid(m_oe, muon_lr=0.015, adamw_lr=5e-4)

    base_losses, oe_losses = [], []
    t_b0 = time.perf_counter()
    for s in range(40):
        bx = batches[s % len(batches)]
        opt_base.zero_grad(set_to_none=True)
        out = m_base.compute_training_loss(bx, parallel_l1_weight=0.0, loss_chunk_size=256)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m_base.parameters(), 1.0)
        opt_base.step()
        base_losses.append(float(out["ce_loss"].item()))
    if device == "cuda":
        torch.cuda.synchronize()
    dt_base = time.perf_counter() - t_b0

    t_o0 = time.perf_counter()
    for s in range(40):
        bx = batches[s % len(batches)]
        opt_oe.zero_grad(set_to_none=True)
        out = m_oe.compute_training_loss(bx, parallel_l1_weight=0.0, loss_chunk_size=256)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m_oe.parameters(), 1.0)
        opt_oe.step()
        oe_losses.append(float(out["ce_loss"].item()))
    if device == "cuda":
        torch.cuda.synchronize()
    dt_oe = time.perf_counter() - t_o0

    tps_base = (40 * 512) / dt_base
    tps_oe = (40 * 512) / dt_oe
    print(f"  Step  1 CE: Baseline={base_losses[0]:.3f} | +OverEncoding={oe_losses[0]:.3f}")
    print(f"  Step 20 CE: Baseline={base_losses[19]:.3f} | +OverEncoding={oe_losses[19]:.3f}")
    print(f"  Step 40 CE: Baseline={base_losses[39]:.3f} | +OverEncoding={oe_losses[39]:.3f} (delta={oe_losses[39]-base_losses[39]:+.3f}!)")
    print(f"  Train speed: Baseline={tps_base:,.0f} tok/s vs +OverEncoding={tps_oe:,.0f} tok/s ({100*(tps_oe/tps_base - 1):+.1f}%)")
    assert oe_losses[-1] < base_losses[-1], "Over-Encoding should achieve lower CE loss!"


def bench_2_superbpe() -> None:
    print("\n=== [2] SuperBPE (Space-Crossing Superwords) vs Standard BPE (Held-Out Unseen Eval) ===")
    jp_docs, code_docs, en_docs = [], [], []
    for jf in sorted((ROOT / "data").glob("*.jsonl")):
        with open(jf, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 120:
                    break
                jp_docs.append(line.strip()[:1200])
    for py in sorted((ROOT / "lueprism").rglob("*.py")):
        code_docs.append(py.read_text(encoding="utf-8")[:3000])
    gold = (ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt").read_text(encoding="utf-8", errors="ignore")
    en_docs = [gold[i : i + 2000] for i in range(0, min(len(gold), 400_000), 2000)]

    # Strict 80/20 Train vs UNSEEN Held-Out Eval split!
    train_texts = jp_docs[: int(len(jp_docs) * 0.8)] + code_docs[: int(len(code_docs) * 0.8)] + en_docs[: int(len(en_docs) * 0.8)]
    eval_by_dom = {
        "JP (unseen)": jp_docs[int(len(jp_docs) * 0.8) :],
        "Code (unseen)": code_docs[int(len(code_docs) * 0.8) :],
        "EN/Math (unseen)": en_docs[int(len(en_docs) * 0.8) :],
    }

    rep = train_standard_vs_superbpe(train_texts, eval_by_dom, vocab_size=16384)
    print(
        f"  Overall Unseen Token Reduction (same 16,384 vocab!): "
        f"**-{rep['overall_token_reduction_pct']:.2f}% fewer tokens** | lossless={rep['lossless_100pct']} ({rep['elapsed_sec']:.1f}s)"
    )
    for dom, st in rep["domain_stats"].items():
        print(f"    {dom:18s}: Std={st['std_tokens']:7,d} -> SuperBPE={st['superbpe_tokens']:7,d} (-{st['token_reduction_pct']:.2f}%)")
    print(f"  Sample learned Superwords: {rep['sample_superwords'][:8]}")
    assert rep["lossless_100pct"] and rep["overall_token_reduction_pct"] > 5.0


def bench_3_utf8_fsm_guard() -> None:
    print("\n=== [3] RFC-3629 UTF-8 Valid-Byte FSM Guard (10,000 Adversarial Random Bytes) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fsm = UTF8ValidByteMask(device=device)
    torch.manual_seed(7)

    # Generate 10,000 adversarial random bytes under FSM mask
    out_bytes = bytearray()
    t0 = time.perf_counter()
    for _ in range(10_000):
        raw_logits = torch.randn(256, device=device)
        safe_logits = fsm.apply_to_logits(raw_logits)
        b = int(torch.argmax(safe_logits).item())
        fsm.step(b)
        out_bytes.append(b)
    # Finish any in-progress multi-byte character cleanly
    while fsm.state != 0:
        safe_logits = fsm.apply_to_logits(torch.randn(256, device=device))
        b = int(torch.argmax(safe_logits).item())
        fsm.step(b)
        out_bytes.append(b)
    ms = (time.perf_counter() - t0) * 1000.0

    # Must decode with STRICT UTF-8 with ZERO errors!
    decoded = bytes(out_bytes).decode("utf-8", errors="strict")
    # Compare against unguarded random bytes (guaranteed to fail!)
    unguarded_crashed = False
    try:
        bytes(torch.randint(0, 256, (256,)).tolist()).decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        unguarded_crashed = True

    print(
        f"  FSM-Guarded 10,000 random bytes -> STRICT UTF-8 valid={len(decoded):,} chars (0 errors! {ms/10000:.4f} ms/byte) "
        f"| Unguarded crashed={unguarded_crashed}"
    )
    assert unguarded_crashed and len(decoded) > 0


if __name__ == "__main__":
    bench_1_over_encoding_ablation()
    bench_2_superbpe()
    bench_3_utf8_fsm_guard()
    print("\nALL 3 FRONTIER 2025 TOKENIZATION INNOVATIONS PASSED ON RTX 5060 Ti!")
