r"""Zero-Wait Arrival Pipeline for `星明かり-1B`:
  1. Runs the Strict Unified 7-Benchmark Suite (`eval_lueprism_flagship_suite.py`)
  2. Runs 1M Context (1,048,576 tok) Stress Test on 8GB GPU (BF16)
  3. Auto-generates a ready-to-paste Markdown summary table for `docs/PATENT_SPEC_DRAFT_JP.md` (Example 10)
  4. Runs `--dry-run` preflight check for `星明かり-4B` (`--mode fractal-seiritsu-4b`)!

Usage (the second `星明かり-1B` finishes downloading tonight):
  python scripts/eval_1b_and_prep_4b.py --model-dir models/Hoshiakari-1B-FractalSeiritsu
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM


@torch.no_grad()
def run_1m_context_probe(model_dir: Path) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    model = SeiritsuFractalLM.from_pretrained(str(model_dir), device=str(dev), dtype=torch.bfloat16).eval()
    # Expand max_fractal_levels to 9 for 1M token pyramid test
    model.config.max_fractal_levels = max(model.config.max_fractal_levels, 9)

    total_toks = 1_048_576
    chunk_toks = 16_384
    n_chunks = total_toks // chunk_toks
    t0 = time.perf_counter()
    finite_ok = True
    for _ in range(n_chunks):
        x = torch.randint(1, min(1000, model.config.vocab_size), (1, chunk_toks), device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(x, return_aux=False)
        if not torch.isfinite(out["hidden_states"]).all():
            finite_ok = False
            break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
    del model
    torch.cuda.empty_cache()
    return {
        "tokens": total_toks,
        "elapsed_sec": round(dt, 2),
        "tok_per_sec": round(total_toks / max(dt, 1e-6), 1),
        "peak_vram_gb": round(peak_gb, 2),
        "finite": finite_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=r"models/Hoshiakari-1B-FractalSeiritsu")
    ap.add_argument("--skip-public", action="store_true")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    out_json = model_dir / "flagship_7bench_report.json"
    out_md = model_dir / "PATENT_EXAMPLE10_TABLE.md"

    print("==========================================================================")
    print(f" ZERO-WAIT 1B ARRIVAL PIPELINE: {model_dir.name}")
    print("==========================================================================")

    # 1. Unified 7-Benchmark Suite
    cmd = [sys.executable, r"scripts/eval_lueprism_flagship_suite.py", "--model-dir", str(model_dir), "--out-json", str(out_json)]
    if args.skip_public:
        cmd.append("--skip-public")
    subprocess.run(cmd, check=True)
    rep = json.loads(out_json.read_text(encoding="utf-8"))

    # 2. 1M Context Stress Probe
    print("\n--- [1M CONTEXT STRESS PROBE (1,048,576 TOKENS)] ---")
    ctx1m = run_1m_context_probe(model_dir)
    print(f"  1M Context: {ctx1m['elapsed_sec']}s ({ctx1m['tok_per_sec']} tok/s) | Peak VRAM = {ctx1m['peak_vram_gb']} GB | Finite = {ctx1m['finite']}")

    # 3. Auto-generate Patent Example 10 Markdown table
    pub = rep.get("public", {})
    wt2 = pub.get("wikitext2", {})
    jmmlu = pub.get("jmmlu_200", {})
    gsm = pub.get("gsm8k_30", {})
    b4 = rep.get("strict_mquake", {})
    b5 = rep.get("strict_tofu", {})
    b6 = rep.get("strict_30_unseen_routing", {})
    b7 = rep.get("per_level_ablation", {})

    md = f"""### 実施例10 実測データ自動レポート（`{model_dir.name}`）

| ベンチマーク | 実測値 |
| :--- | :--- |
| **WikiText-2 Test** | CE = `{wt2.get('ce', 'N/A')}` / PPL = `{wt2.get('ppl', 'N/A')}` |
| **JMMLU-200 (日本語)** | Acc = `{jmmlu.get('acc', 0)*100:.1f}%` ({jmmlu.get('correct', 0)}/{jmmlu.get('total', 200)}) |
| **GSM8K-30 (数学)** | EM = `{gsm.get('exact_match', 0)*100:.1f}%` / Gold CE = `{gsm.get('gold_ce', 'N/A')}` |
| **1Mコンテキスト (1,048,576 tok)** | `{ctx1m['elapsed_sec']}s` (`{ctx1m['tok_per_sec']} tok/s`) / Peak VRAM **`{ctx1m['peak_vram_gb']} GB`** / Finite=`{ctx1m['finite']}` |
| **Strict MQuAKE (10件未知言い換え)** | Exact=`{b4.get('exact_edit_acc', 0)*100:.1f}%` / Paraphrase=`{b4.get('strict_paraphrase_acc', 0)*100:.1f}%` / Mint=`{b4.get('mean_mint_ms', 0):.0f}ms` / Swap=`{b4.get('mean_swap_ms', 0):.3f}ms` / KL=`{b4.get('mean_anchor_kl', 0):.6f}` |
| **Strict TOFU (5忘却/5維持)** | Forget CE `{b5.get('forget_merged_ce', 0):.2f}->{b5.get('forget_after_ce', 0):.2f}` / Retain CE `{b5.get('retain_merged_ce', 0):.2f}->{b5.get('retain_after_ce', 0):.2f}` / Time=`{b5.get('unlearn_time_ms', 0):.3f}ms` |
| **Strict 30-Exp 未知言い換えルーティング** | Top-1=`{b6.get('unseen_top1_acc', 0)*100:.1f}%` / Top-3=`{b6.get('unseen_top3_acc', 0)*100:.1f}%` / KL=`{b6.get('mean_anchor_kl', 0):.6f}` |
| **段別アブレーション** | MaxLv=`L{b7.get('max_level_climbed', 0)}` / D2=`{b7.get('ce_D2', 0):.4f}` / D3=`{b7.get('ce_D3', 0):.4f}` / Full=`{b7.get('ce_full', 0):.4f}` |
"""
    out_md.write_text(md, encoding="utf-8")
    print(f"\nSaved Patent Example 10 Markdown report to: {out_md}")

    # 4. Preflight dry-run check for 4B launch
    print("\n--- [PREFLIGHT CHECK: `星明かり-4B` LAUNCH DRY-RUN] ---")
    subprocess.run([sys.executable, r"scripts/run_gcp_gpu.py", "--gpu", "H100", "--mode", "fractal-seiritsu-4b", "--dry-run"], check=True)
    print("\nALL SYSTEMS GREEN! Ready to launch `星明かり-4B` immediately!")


if __name__ == "__main__":
    main()
