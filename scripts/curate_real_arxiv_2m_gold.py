"""Curate the 239 Real arXiv Academic Papers (2,000,020 Tokens) into a High-Purity GOLD Knowledge Core."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

from lueprism.core.knowledge_purity_curator import KnowledgePurityCurator


DATA_DIR = Path(r"data/real_arxiv_2m")


def main() -> None:
    raw_text = (DATA_DIR / "corpus_2m.txt").read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)

    curator = KnowledgePurityCurator(gold_keep_ratio=0.35, silver_keep_ratio=0.30, min_chars=80, dedup_threshold=0.72)
    gold_text, gs_text, report = curator.curate(raw_text)

    raw_toks = len(tok.encode(raw_text, add_special_tokens=False))
    gold_toks = len(tok.encode(gold_text, add_special_tokens=False))
    gs_toks = len(tok.encode(gs_text, add_special_tokens=False))

    report["tokens"] = {
        "raw": raw_toks,
        "gold": gold_toks,
        "gold_pct": round(gold_toks / max(1, raw_toks) * 100.0, 1),
        "gold_plus_silver": gs_toks,
        "gold_plus_silver_pct": round(gs_toks / max(1, raw_toks) * 100.0, 1),
    }
    report["ssd_mb_estimate_int8"] = {
        "raw_2m_mb": round(raw_toks * 520.0 / (1024 * 1024), 1),
        "gold_mb": round(gold_toks * 520.0 / (1024 * 1024), 1),
        "gold_duo_mb": round(gold_toks * 325.2 / (1024 * 1024), 1),
    }

    (DATA_DIR / "corpus_2m_GOLD.txt").write_text(gold_text, encoding="utf-8")
    (DATA_DIR / "curation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Real 2,000,020-Token arXiv Knowledge Purity Curation Report ===")
    print(f"  Curation Time:       {report['curate_ms']:.0f} ms ({report['raw_paragraphs']:,} raw paragraphs)")
    print(f"  Tokens:              Raw {raw_toks:,} -> GOLD {gold_toks:,} ({report['tokens']['gold_pct']}%) | GOLD+SILVER {gs_toks:,} ({report['tokens']['gold_plus_silver_pct']}%)")
    print(f"  SSD Size (INT8):     Raw {report['ssd_mb_estimate_int8']['raw_2m_mb']} MB -> GOLD {report['ssd_mb_estimate_int8']['gold_mb']} MB (w/ DuoAttention: {report['ssd_mb_estimate_int8']['gold_duo_mb']} MB!)")
    print(f"  Reasoning Density:   {report['reasoning_density_per_1k_chars']['raw']} -> {report['reasoning_density_per_1k_chars']['gold']} / 1K chars ({report['reasoning_density_per_1k_chars']['lift_x']}x LIFT!)")
    print(f"  Quant/Math Density:  {report['quant_density_per_1k_chars']['raw']} -> {report['quant_density_per_1k_chars']['gold']} / 1K chars ({report['quant_density_per_1k_chars']['lift_x']}x LIFT!)")
    print(f"  Pruned Breakdown:    {report['prune_breakdown']}")
    print("\n  [Top-3 GOLD Thinking-Fuel Paragraphs]")
    for i, s in enumerate(report["sample_gold_top3"], 1):
        print(f"    {i}. (purity={s['purity']}, reason={s['reasoning']}, quant={s['quant']}) {s['preview']}...")
    print("\n  [Sample Pruned Noise/Boilerplate]")
    for i, s in enumerate(report["sample_pruned"], 1):
        print(f"    {i}. ({s['reason']}) {s['preview']}...")


if __name__ == "__main__":
    main()
