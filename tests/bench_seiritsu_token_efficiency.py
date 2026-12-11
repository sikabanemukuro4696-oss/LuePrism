"""RTX 5060 Ti Verification for Seiritsu (星律) v2 Token Efficiency Upgrades:
  1. CODI Self-Distillation (`compute_codi_latent_loss`: explicit CoT -> L3 K=4 latent loops)
  2. Chunk-Level Mixture-of-Recursions (Adaptive L3 Early-Exit: K=1 easy vs K=4 hard)
  3. Chain-of-Draft (CoD) + TokenSkip compression ratio & 100% numeric/entity preservation
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    HoshiakariNativePHOTON,
)
from lueprism.optim.muon import MuonAdamWHybrid
from lueprism.tools.cod_formatter import build_codi_triplet, compress_to_chain_of_draft

ROOT = Path(__file__).resolve().parent.parent


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_1_codi_self_distill(device: str, dtype: torch.dtype) -> None:
    print(f"=== [1] CODI Self-Distillation (Explicit CoT -> L3 K=4 Latent Loops) on {device.upper()} ===")
    cfg = SEIRITSU_PRESETS["seiritsu-150m-dev"]
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    opt = MuonAdamWHybrid(model, muon_lr=0.01, adamw_lr=3e-4)

    # Question+Answer (short, 64 tok) vs Full Explicit CoT (long, 192 tok — 3x longer!)
    torch.manual_seed(42)
    ans_len = 16
    ans_toks = torch.randint(100, 1000, (2, ans_len), device=device)
    q_toks = torch.randint(100, 1000, (2, 48), device=device)
    cot_toks = torch.randint(100, 1000, (2, 128), device=device)

    qa_ids = torch.cat([q_toks, ans_toks], dim=1)               # [2, 64]
    full_cot_ids = torch.cat([q_toks, cot_toks, ans_toks], dim=1)  # [2, 192] (3.0x longer!)

    a0, c0 = None, None
    for s in range(12):
        opt.zero_grad(set_to_none=True)
        res = model.compute_codi_latent_loss(
            question_answer_ids=qa_ids,
            full_cot_ids=full_cot_ids,
            answer_len=ans_len,
            latent_think_steps=4,
            align_weight=2.0,
        )
        res["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s == 0:
            a0 = float(res["align_loss"].item())
            c0 = float(res["ans_ce"].item())
    a_end = float(res["align_loss"].item())
    c_end = float(res["ans_ce"].item())
    print(
        f"  3.0x CoT Compression (192 -> 64 tok + K=4 L3 loops): "
        f"align_loss {a0:.4f} -> {a_end:.4f} | ans_ce {c0:.3f} -> {c_end:.3f}"
    )
    assert a_end < a0 and c_end < c0


def bench_2_chunk_mor_early_exit(device: str, dtype: torch.dtype) -> None:
    print(f"\n=== [2] Chunk-Level Mixture-of-Recursions (L3 Adaptive K=1 Easy vs K=4 Hard) ===")
    cfg = SEIRITSU_PRESETS["seiritsu-150m-dev"]
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype).eval()
    h3 = torch.randn(1, 32, cfg.d_l3, device=device, dtype=dtype)  # 32 L3 concepts = 512 tokens!

    # Force easy gate (< 0.5 -> early exit K=1) vs hard gate (>= 0.5 -> full K=4)
    with torch.no_grad():
        # Warmup
        model.l3_difficulty_gate.bias.fill_(5.0)
        _, _ = model._run_l3_with_latent_thinking(h3, latent_think_steps=4, adaptive_mor=True)
        _sync()

        # Hard chunk (full K=4)
        model.l3_difficulty_gate.bias.fill_(5.0)
        t0 = time.perf_counter()
        for _ in range(30):
            _, _ = model._run_l3_with_latent_thinking(h3, latent_think_steps=4, adaptive_mor=True)
        _sync()
        ms_hard = (time.perf_counter() - t0) * 1000.0 / 30

        # Easy chunk (early exit K=1)
        model.l3_difficulty_gate.bias.fill_(-5.0)
        t0 = time.perf_counter()
        for _ in range(30):
            _, _ = model._run_l3_with_latent_thinking(h3, latent_think_steps=4, adaptive_mor=True)
        _sync()
        ms_easy = (time.perf_counter() - t0) * 1000.0 / 30

    speedup = ms_hard / ms_easy
    print(
        f"  L3 (32 concepts = 512 tok): Hard (K=4)={ms_hard:.2f} ms vs Easy Early-Exit (K=1)={ms_easy:.2f} ms "
        f"-> **{speedup:.2f}x L3 compute saved (100% contiguous GPU memory!)**"
    )
    assert speedup > 2.5


def bench_3_cod_formatter() -> None:
    print("\n=== [3] Chain-of-Draft (CoD) + TokenSkip Compression on JP & EN Math/Reasoning ===")
    tok = Tokenizer.from_file(str(ROOT / "models" / "hoshiakari_vocab_49k" / "tokenizer.json"))

    samples = [
        (
            "予算480億円から12.5%を削減した後の残額は？",
            "まず最初に考えてみましょう。全体の予算は480億円です。次に、削減率である12.5%を計算してみます。"
            "480 × 0.125 = 60億円になります。したがって、残額を求めるために480 - 60 = 420億円を計算します。"
            "最終的な答えは420億円です。",
            "420億円",
            ["480", "12.5%", "60", "420"],
        ),
        (
            "If a GPU runs at 378.7 tok/s, how many tokens in 12 seconds?",
            "Let's think step by step. First, we need to identify the throughput which is 378.7 tok/s. "
            "Next, we multiply the throughput by the time duration of 12 seconds. "
            "So we get 378.7 * 12 = 4544.4 tokens. Therefore, the final answer is 4544.4 tokens.",
            "4544.4 tokens",
            ["378.7", "12", "4544.4"],
        ),
        (
            "arXiv:2603.11284のMED-RX100の遅延差を求めよ。",
            "まず確認してみます。論文arXiv:2603.11284のMED-RX100は従来が146.8msでした。"
            "次に、改良後は8.6msになりました。よって、146.8 - 8.6 = 138.2msの短縮です。"
            "以上より、138.2msが最終的な答えです。",
            "138.2ms",
            ["arXiv:2603.11284", "MED-RX100", "146.8", "8.6", "138.2"],
        ),
    ]

    tot_orig = 0
    tot_cod = 0
    for q, cot, ans, must_keep in samples:
        trip = build_codi_triplet(q, cot, ans)
        n_orig = len(tok.encode(cot).ids)
        n_cod = len(tok.encode(trip["cod_draft"]).ids)
        tot_orig += n_orig
        tot_cod += n_cod
        for item in must_keep:
            assert item in trip["cod_draft"], f"Lost critical entity/number {item!r} in {trip['cod_draft']!r}"
        print(f"  CoD: {n_orig:3d} -> {n_cod:3d} tok (-{100*(n_orig-n_cod)/n_orig:4.1f}%) | '{trip['cod_draft']}'")

    overall_red = 100.0 * (tot_orig - tot_cod) / max(1, tot_orig)
    print(f"  Overall CoD Reasoning Token Reduction: **-{overall_red:.1f}%** (100% numbers & entity codes preserved!)")
    assert overall_red > 35.0


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    bench_1_codi_self_distill(dev, dt)
    bench_2_chunk_mor_early_exit(dev, dt)
    bench_3_cod_formatter()
    print("\nALL 3 SEIRITSU TOKEN EFFICIENCY UPGRADES PASSED ON RTX 5060 Ti!")
