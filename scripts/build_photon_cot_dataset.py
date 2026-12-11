#!/usr/bin/env python3
"""PHOTON-CoT Dataset & RLVR Verifiable Benchmark Builder (`Tsukiakari-PHOTON-CoT-Dataset-v1`).

Generates 100% programmatically verified, chunk-aligned (`~12-16 tokens/step`) Japanese training
and RLVR (GRPO) data tailored specifically for 3-Level 4x4=16 PHOTON models (`Tsukiakari` / `Hoshiakari`):
  1. `evidence_extract` (40%): Lossless fact/code/number extraction from `<evidence>` Zoom-In spans
     (with realistic distractor spans so the model learns to copy exact IDs/numbers without over-abstaining!)
  2. `paper_compare`    (25%): Multi-paper/method comparison & structured Japanese summarization with `<calc>` deltas
  3. `abstain`          (15%): Missing-evidence abstention ONLY when the queried fact is genuinely absent
  4. `tool_reasoning`   (20%): Multi-step arithmetic / bandwidth / VRAM / table reasoning verified by `FastToolSandbox`

Every `<calc>` / `<python>` tag is executed & verified live by `lueprism.core.fast_tool_sandbox.FastToolSandbox`.
License: CC BY-NC 4.0 (strictly non-commercial, clean synthetic + optional CC-licensed arXiv metadata).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.core.fast_tool_sandbox import FastToolSandbox

_DISTRACTORS = [
    "日本の四季折々の気候変化は、モンスーンの影響と複雑な山岳地形によって形成されている。",
    "定期バックアップ処理は毎日午前3時に実行され、整合性チェックのログが保存される。",
    "本研究では標準的な評価プロトコルに従い、乱数シードを固定して再現性を確保した。",
    "分散ストレージ環境における読み出しレイテンシは、ブロックサイズと並列度に強く依存する。",
    "学習率スケジュールには線形ウォームアップとコサイン減衰を組み合わせて採用した。",
    "日本語形態素解析を行わない文字バイグラム索引でも、固有名詞の候補絞り込みは高速に動作する。",
]

_PROJECTS = ["Tsukiakari", "Hoshiakari", "LuePrism", "SakuraNet", "KaguyaLM", "AozoraKV", "SuiseiMoE", "HikariRAG"]
_CODE_PREFIXES = ["PHOTON", "LUE", "TSUKI", "HOSHI", "NVME", "KV", "REC", "ARC", "SYS", "JP"]
_DOMAINS = ["東京〜新大阪", "東京〜仙台", "大阪〜博多", "札幌〜函館", "名古屋〜京都", "横浜〜静岡"]
_ARCHITECTURES = ["3階層PHOTON", "iRoPE-GQA", "L2-SSD仮想メモリ", "1-Graph-RecGen", "Sparse-MoE", "ZoomIn-Sidecar"]
_UNANSWERABLE_QS = [
    "火星の地下鉄道の初乗り運賃はいくらですか？",
    "第9次月面基地計画の総工費は何兆円ですか？",
    "2099年の冬季オリンピックの開催都市はどこですか？",
    "深海ケーブルZ-999の敷設完了日はいつですか？",
    "未記載のプロジェクトXの責任者名を教えてください。",
    "この文書に記載されている株主配当の利回りは何%ですか？",
]


def _make_evidence_extract(rng: random.Random, sb: FastToolSandbox, idx: int) -> Dict[str, object]:
    proj = rng.choice(_PROJECTS)
    code = f"{rng.choice(_CODE_PREFIXES)}-{rng.randint(1000, 9999)}"
    year = rng.randint(1960, 2026)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    metric_a = round(rng.uniform(45.0, 98.5), 2)
    metric_b = round(rng.uniform(10.0, 44.5), 2)
    vram_gb = round(rng.uniform(0.35, 7.5), 2)
    tps = round(rng.uniform(55.0, 680.0), 1)
    arxiv_id = f"arXiv:{rng.randint(23, 26)}{rng.randint(1, 12):02d}.{rng.randint(10000, 29999)}"

    variant = idx % 3
    d1, d2 = rng.sample(_DISTRACTORS, 2)
    if variant == 0:
        fact = f"【記録】プロジェクト {proj} の識別コードは {code} であり、検証日は {year}年{month}月{day}日 である。"
        spans = [d1, fact, d2]
        rng.shuffle(spans)
        fact_idx = spans.index(fact) + 1
        q = f"プロジェクト {proj} の識別コードと検証日を正確に答えてください。"
        plan = f"[1] 根拠[{fact_idx}]で{proj}の記録を特定\n[2] コード{code}と日付{year}年{month}月{day}日を抽出\n[3] 根拠どおり簡潔に回答"
        ans = f"プロジェクト {proj} の識別コードは {code}、検証日は {year}年{month}月{day}日 です。"
        targets = [code, f"{year}年{month}月{day}日"]
        verify_line = ""
    elif variant == 1:
        fact = f"論文 {arxiv_id} の {proj} は KV削減率 {metric_a}%、VRAM {vram_gb} GB で {tps} tok/s を達成した。"
        spans = [d1, fact, d2]
        rng.shuffle(spans)
        fact_idx = spans.index(fact) + 1
        q = f"論文 {arxiv_id} における {proj} の KV削減率・VRAM・生成速度を教えてください。"
        plan = f"[1] 根拠[{fact_idx}]から{arxiv_id}の実験値を抽出\n[2] KV削減{metric_a}%・VRAM {vram_gb}GB・{tps}tok/sを確認\n[3] そのまま正確に報告"
        ans = f"論文 {arxiv_id} では、{proj} は KV削減率 {metric_a}%、VRAM {vram_gb} GB、生成速度 {tps} tok/s を達成しています。"
        targets = [arxiv_id, f"{metric_a}%", f"{vram_gb} GB", f"{tps} tok/s"]
        verify_line = ""
    else:
        fact = f"{proj} の精度は {metric_a}% であり、従来手法の {metric_b}% を大きく上回った。"
        spans = [d1, fact, d2]
        rng.shuffle(spans)
        fact_idx = spans.index(fact) + 1
        expr = f"round({metric_a} - {metric_b}, 2)"
        calc = sb.run_calc(expr)
        assert calc.ok
        q = f"{proj} と従来手法の精度差は何ポイントですか？計算過程も示してください。"
        plan = f"[1] 根拠[{fact_idx}]から{metric_a}%と{metric_b}%を抽出\n[2] 差分を<calc>で検算\n[3] 差分ポイントを回答"
        verify_line = f"<verify><calc>{expr}</calc> -> {calc.output}</verify>\n"
        ans = f"{proj}（{metric_a}%）は従来手法（{metric_b}%）より {calc.output} ポイント高い精度です。"
        targets = [calc.output]

    ev_block = "<evidence>\n" + "\n".join(f"[{i+1}] {s}" for i, s in enumerate(spans)) + "\n</evidence>\n"
    prompt = f"{ev_block}質問: {q}\n"
    response = f"<plan>\n{plan}\n</plan>\n{verify_line}<answer>{ans}</answer>"
    return {
        "task_type": "evidence_extract",
        "prompt": prompt,
        "response": response,
        "evidence_spans": spans,
        "verifiable_target": targets,
        "should_abstain": False,
    }


def _make_paper_compare(rng: random.Random, sb: FastToolSandbox) -> Dict[str, object]:
    m1, m2 = rng.sample(_ARCHITECTURES, 2)
    a1, a2 = f"arXiv:{rng.randint(24, 26)}0{rng.randint(1, 9)}.{rng.randint(10000, 29999)}", f"arXiv:{rng.randint(24, 26)}1{rng.randint(0, 2)}.{rng.randint(10000, 29999)}"
    s1, s2 = round(rng.uniform(70.0, 96.0), 1), round(rng.uniform(60.0, 92.0), 1)
    kv1, kv2 = round(rng.uniform(0.4, 2.5), 2), round(rng.uniform(6.0, 28.0), 1)
    sp1 = f"論文A（{a1}）は {m1} を提案し、長文QA精度 {s1}%・1M文脈KV容量 {kv1} GB を記録した。"
    sp2 = f"論文B（{a2}）は {m2} を用い、長文QA精度 {s2}%・1M文脈KV容量 {kv2} GB であった。"
    d1 = rng.choice(_DISTRACTORS)
    spans = [sp1, sp2, d1]
    expr_acc = f"round({s1} - {s2}, 1)"
    expr_mem = f"round({kv2} / {kv1}, 2)"
    c_acc = sb.run_calc(expr_acc)
    c_mem = sb.run_calc(expr_mem)
    assert c_acc.ok and c_mem.ok
    better = m1 if s1 >= s2 else m2
    q = "論文Aと論文Bの精度差と、1M文脈KV容量の圧縮倍率を比較して要約してください。"
    plan = (
        f"[1] 論文A({a1}): {m1} 精度{s1}% / KV {kv1}GB\n"
        f"[2] 論文B({a2}): {m2} 精度{s2}% / KV {kv2}GB\n"
        f"[3] 精度差とKV圧縮倍率を<calc>で検算し要約"
    )
    verify = f"<verify><calc>{expr_acc}</calc> -> {c_acc.output} / <calc>{expr_mem}</calc> -> {c_mem.output}</verify>\n"
    ans = (
        f"論文A（{a1}, {m1}）と論文B（{a2}, {m2}）を比較すると、精度は {better} が優位で差は {c_acc.output} ポイント（{s1}% vs {s2}%）です。"
        f"また1M文脈のKV容量は {kv1} GB 対 {kv2} GB であり、論文Aの方が約 {c_mem.output} 倍コンパクトです。"
    )
    ev_block = "<evidence>\n" + "\n".join(f"[{i+1}] {s}" for i, s in enumerate(spans)) + "\n</evidence>\n"
    return {
        "task_type": "paper_compare",
        "prompt": f"{ev_block}質問: {q}\n",
        "response": f"<plan>\n{plan}\n</plan>\n{verify}<answer>{ans}</answer>",
        "evidence_spans": spans,
        "verifiable_target": [a1, a2, c_acc.output, c_mem.output],
        "should_abstain": False,
    }


def _make_abstain(rng: random.Random) -> Dict[str, object]:
    spans = rng.sample(_DISTRACTORS, 3)
    q = rng.choice(_UNANSWERABLE_QS)
    ev_block = "<evidence>\n" + "\n".join(f"[{i+1}] {s}" for i, s in enumerate(spans)) + "\n</evidence>\n"
    plan = "[1] 根拠[1]-[3]を全件照合\n[2] 質問に対応する数値・事実が存在しないことを確認\n[3] 推測せず記載なしと回答"
    ans = "提供された根拠内には該当する記載がありません。"
    return {
        "task_type": "abstain",
        "prompt": f"{ev_block}質問: {q}\n",
        "response": f"<plan>\n{plan}\n</plan>\n<answer>{ans}</answer>",
        "evidence_spans": spans,
        "verifiable_target": ["記載がありません"],
        "should_abstain": True,
    }


def _make_tool_reasoning(rng: random.Random, sb: FastToolSandbox, idx: int) -> Dict[str, object]:
    if idx % 2 == 0:
        b_per_tok = rng.choice([512, 536, 1024, 1080])
        m_toks = rng.choice([1, 2, 4, 8, 10])
        ssd_gbs = rng.choice([3.0, 5.0, 7.0, 12.0])
        expr_gb = f"round({b_per_tok} * {m_toks} * 1000000 / (1024**3), 3)"
        c_gb = sb.run_calc(expr_gb)
        expr_ms = f"round(({c_gb.output} / {ssd_gbs}) * 1000, 1)"
        c_ms = sb.run_calc(expr_ms)
        assert c_gb.ok and c_ms.ok
        q = f"1トークンあたり {b_per_tok} バイトの L2 KV を {m_toks}M（{m_toks}00万）トークン保存すると何 GB になり、{ssd_gbs} GB/s の NVMe から何 ms で読み込めますか？"
        plan = f"[1] 総容量を {b_per_tok}B × {m_toks}M で計算\n[2] 読込時間を {ssd_gbs}GB/s で割ってms換算\n[3] 結果を簡潔に回答"
        verify = f"<verify><calc>{expr_gb}</calc> -> {c_gb.output} / <calc>{expr_ms}</calc> -> {c_ms.output}</verify>\n"
        ans = f"総容量は約 {c_gb.output} GB であり、{ssd_gbs} GB/s の NVMe からの読み込み時間は約 {c_ms.output} ms です。"
        targets = [c_gb.output, c_ms.output]
    else:
        a, b, c = rng.randint(15, 95), rng.randint(12, 88), rng.randint(50, 500)
        expr = f"{a} * {b} - {c}"
        res = sb.run_calc(expr)
        assert res.ok
        q = f"{a} × {b} − {c} の計算結果を正確に求めてください。"
        plan = f"[1] 式 {expr} を<calc>で検算\n[2] 正確な整数値を回答"
        verify = f"<verify><calc>{expr}</calc> -> {res.output}</verify>\n"
        ans = f"{a} × {b} − {c} の計算結果は {res.output} です。"
        targets = [res.output]
    return {
        "task_type": "tool_reasoning",
        "prompt": f"質問: {q}\n",
        "response": f"<plan>\n{plan}\n</plan>\n{verify}<answer>{ans}</answer>",
        "evidence_spans": [],
        "verifiable_target": targets,
        "should_abstain": False,
    }


def fetch_arxiv_abstracts(max_results: int = 20) -> List[Dict[str, str]]:
    """Optionally fetch real public arXiv ML/LLM abstracts for authentic paper summarization samples."""
    url = f"http://export.arxiv.org/api/query?search_query=cat:cs.CL+AND+(transformer+OR+attention+OR+KV+cache)&start=0&max_results={max_results}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        xml_data = resp.read()
    root = ET.fromstring(xml_data)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("a:entry", ns):
        aid = entry.findtext("a:id", "", ns).split("/")[-1]
        title = re.sub(r"\s+", " ", entry.findtext("a:title", "", ns)).strip()
        summary = re.sub(r"\s+", " ", entry.findtext("a:summary", "", ns)).strip()
        if aid and title and summary:
            papers.append({"arxiv_id": f"arXiv:{aid}", "title": title, "summary": summary[:420]})
    return papers


def verify_sample(sample: Dict[str, object], sb: FastToolSandbox) -> None:
    resp = str(sample["response"])
    assert "<plan>" in resp and "</plan>" in resp, "Missing <plan> tags"
    assert "<answer>" in resp and "</answer>" in resp, "Missing <answer> tags"
    # Verify all <calc> tags match their declared -> output!
    for m in re.finditer(r"<calc>(.*?)</calc>\s*->\s*([^\s/<]+)", resp):
        r = sb.run_calc(m.group(1))
        assert r.ok and r.output == m.group(2), f"Calc mismatch: {m.group(1)} got {r.output} vs {m.group(2)}"
    ans = resp.split("<answer>", 1)[1].split("</answer>", 1)[0]
    for tgt in sample["verifiable_target"]:
        assert str(tgt) in ans, f"Target {tgt!r} missing from answer {ans!r}"


def main() -> None:
    p = argparse.ArgumentParser(description="Build verified Tsukiakari PHOTON-CoT SFT + RLVR datasets")
    p.add_argument("--sft-out", default=os.path.join(ROOT, "data", "tsukiakari_photon_cot_sft_v1.jsonl"))
    p.add_argument("--rlvr-out", default=os.path.join(ROOT, "data", "tsukiakari_rlvr_verifiable_v1.jsonl"))
    p.add_argument("--num-sft", type=int, default=2000)
    p.add_argument("--num-rlvr", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fetch-arxiv", type=int, default=0, help="Optional: fetch N live arXiv abstracts")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.sft_out), exist_ok=True)
    rng = random.Random(args.seed)

    arxiv_papers = []
    if args.fetch_arxiv > 0:
        try:
            arxiv_papers = fetch_arxiv_abstracts(args.fetch_arxiv)
            print(f"[arXiv] Fetched {len(arxiv_papers)} real abstracts.", flush=True)
        except Exception as exc:
            print(f"[arXiv] Skipped ({exc})", flush=True)

    def _build_split(n: int, prefix: str) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        with FastToolSandbox() as sb:
            for i in range(n):
                r = rng.random()
                if r < 0.40:
                    row = _make_evidence_extract(rng, sb, i)
                elif r < 0.65:
                    row = _make_paper_compare(rng, sb)
                elif r < 0.80:
                    row = _make_abstain(rng)
                else:
                    row = _make_tool_reasoning(rng, sb, i)
                row["id"] = f"{prefix}_{i:05d}"
                row["license"] = "CC-BY-NC-4.0"
                verify_sample(row, sb)
                rows.append(row)
        return rows

    sft_rows = _build_split(args.num_sft, "sft")
    rlvr_rows = _build_split(args.num_rlvr, "rlvr")

    with open(args.sft_out, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.rlvr_out, "w", encoding="utf-8") as f:
        for r in rlvr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = {}
    for r in sft_rows:
        counts[r["task_type"]] = counts.get(r["task_type"], 0) + 1
    print(f"BUILT SFT : {len(sft_rows):,} verified rows -> {args.sft_out} | mix={counts}")
    print(f"BUILT RLVR: {len(rlvr_rows):,} verified rows -> {args.rlvr_out}")
    print("PHOTON_COT_DATASET_READY")


if __name__ == "__main__":
    main()
