"""Audit & Prune Qwen 151,936 Vocab -> JP+EN+Code+Math Compact Local Vocab (32K / 49K / 65K)."""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

from lueprism.tools.vocab_pruner import (
    analyze_tokenizer_composition,
    build_pruned_bpe_tokenizer,
)

ROOT = Path(__file__).resolve().parent.parent


def find_cached_qwen_tokenizer_json() -> str:
    # Prefer cached Qwen2.5 / Qwen3 BPE 151,936-vocab tokenizer.json
    candidates: List[Path] = []
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_cache.exists():
        candidates.extend(hf_cache.glob("models--Qwen--Qwen2.5-1.5B*/snapshots/*/tokenizer.json"))
        candidates.extend(hf_cache.glob("models--Qwen--Qwen2.5-*/snapshots/*/tokenizer.json"))
        candidates.extend(hf_cache.glob("models--Qwen--Qwen3-*/snapshots/*/tokenizer.json"))
    candidates.extend(ROOT.glob("models/*Tomoshibi*/tokenizer.json"))
    candidates.extend(ROOT.glob("models/**/tokenizer.json"))
    for p in candidates:
        if not p.exists() or p.stat().st_size < 1_000_000:
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("model", {}).get("type") == "BPE" and len(d["model"].get("vocab", {})) >= 150000:
                return str(p)
        except Exception:
            continue
    raise FileNotFoundError("Could not find cached Qwen2.5/Qwen3 BPE tokenizer.json locally.")


def load_real_multidomain_corpora() -> Dict[str, List[str]]:
    jp_texts: List[str] = []
    for jf in sorted((ROOT / "data").glob("*.jsonl")):
        try:
            with open(jf, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 400:
                        break
                    txt = line.strip()
                    if txt:
                        jp_texts.append(txt[:2000])
        except Exception:
            pass
    # Also include README & Japanese docs
    for md in list(ROOT.glob("*.md")) + list((ROOT / "docs").glob("*.md")):
        try:
            jp_texts.append(md.read_text(encoding="utf-8")[:6000])
        except Exception:
            pass

    code_texts: List[str] = []
    for py in sorted((ROOT / "lueprism").rglob("*.py")):
        try:
            code_texts.append(py.read_text(encoding="utf-8")[:6000])
        except Exception:
            pass

    en_texts: List[str] = []
    math_texts: List[str] = []
    gold_path = ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt"
    if gold_path.exists():
        raw = gold_path.read_text(encoding="utf-8", errors="ignore")
        chunks = [raw[i : i + 2500] for i in range(0, min(len(raw), 1_200_000), 2500)]
        for ch in chunks:
            if any(k in ch for k in ("Theorem", "Lemma", "\\frac", "\\sum", "Proof", "Eq.")):
                math_texts.append(ch)
            else:
                en_texts.append(ch)
    else:
        en_texts = ["Hierarchical autoregressive language modeling achieves high throughput."] * 20
        math_texts = ["Theorem 1.1: Let S_t = alpha_t S_{t-1} + beta_t (v_t - S_{t-1}^T k_t) k_t^T."] * 20

    print(
        f"[Corpora] JP={len(jp_texts)} docs | Code={len(code_texts)} files "
        f"| EN={len(en_texts)} chunks | Math/arXiv={len(math_texts)} chunks"
    )
    return {
        "jp": jp_texts[:400],
        "code": code_texts[:120],
        "en": en_texts[:160],
        "math": math_texts[:160],
    }


def bench_lm_head_gpu(vocab_sizes: List[int], d_list: List[int] = [768, 1536]) -> None:
    if not torch.cuda.is_available():
        return
    print("\n=== [3] Real RTX 5060 Ti `lm_head` Speed & VRAM (BF16, batch=1, seq=4 Parallel-L1) ===")
    for d in d_list:
        print(f"  --- hidden_dim = {d} ---")
        h = torch.randn(1, 4, d, device="cuda", dtype=torch.bfloat16)
        base_ms = None
        for v in vocab_sizes:
            w = torch.randn(v, d, device="cuda", dtype=torch.bfloat16)
            for _ in range(10):
                _ = F.linear(h, w)
            torch.cuda.synchronize()
            iters = 200
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(h, w)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            if base_ms is None:
                base_ms = ms
            vram_mb = (v * d * 2) / 1024**2
            print(
                f"    vocab={v:7,d} | weight={vram_mb:6.1f} MB (BF16) "
                f"| {ms:.3f} ms / 4-tok pass ({base_ms/ms:.2f}x faster)"
            )
            del w
        torch.cuda.empty_cache()


def main() -> None:
    tok_path = find_cached_qwen_tokenizer_json()
    print(f"[Tokenizer] Using cached Qwen tokenizer: {tok_path}")

    print("\n=== [1] Qwen 151,936 Vocabulary Script Audit ===")
    comp = analyze_tokenizer_composition(tok_path)
    total = comp["TOTAL_VOCAB_ENTRIES"]
    for k, v in sorted(comp.items(), key=lambda kv: -kv[1]):
        if k == "TOTAL_VOCAB_ENTRIES":
            continue
        print(f"  {k:20s}: {v:7,d} ({100.0 * v / total:5.1f}%)")
    print(f"  {'TOTAL':20s}: {total:7,d}")

    corpora = load_real_multidomain_corpora()

    print("\n=== [2] Vocabulary Pruning Sweep (32K / 49K / 65K) ===")
    targets = [65536, 49152, 32768]
    for target in targets:
        out_dir = str(ROOT / "models" / "hoshiakari_vocab_49k") if target == 49152 else None
        rep = build_pruned_bpe_tokenizer(
            tokenizer_json_path=tok_path,
            corpus_texts=corpora,
            target_vocab_size=target,
            out_dir=out_dir,
        )
        es = rep["eval_stats"]
        print(
            f"  Target {target:6,d} -> {rep['pruned_vocab_size']:6,d} (-{rep['reduction_pct']:4.1f}%) "
            f"| merges={rep['kept_merges']:6,d} | lossless={rep['roundtrip_100pct_lossless']} "
            f"| fertility: JP {es['jp']['fertility_delta_pct']:+5.2f}%, "
            f"Code {es['code']['fertility_delta_pct']:+5.2f}%, "
            f"EN {es['en']['fertility_delta_pct']:+5.2f}%, "
            f"Math {es['math']['fertility_delta_pct']:+5.2f}% "
            f"({rep['elapsed_sec']:.1f}s)"
        )
        if out_dir:
            print(f"    -> Saved pruned tokenizer + keep_ids remap to: {out_dir}")

    bench_lm_head_gpu([151936, 65536, 49152, 32768], d_list=[768, 1536])


if __name__ == "__main__":
    main()
