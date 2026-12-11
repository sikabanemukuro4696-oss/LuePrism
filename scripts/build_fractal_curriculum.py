"""Fractal-Native Curriculum Generator for Hoshiakari / SeiritsuFractalLM (フラクタル星律専用教材).

Generates `data/fractal_seiritsu_curriculum_v1.jsonl` (~1,500 structured samples) specifically
designed to awaken L4-L7 macro-reasoning, Predictive-Coding surprise filtering, and
Answer-to-Zero Reverse Verification + Scale-Targeted Rollback:
  A. Multi-Scale Coarse-to-Fine & Fine-to-Coarse Synthesis (from real arXiv GOLD & repo docs)
  B. Predictive-Coding Surprise / Multi-Needle Spec Reconciliation (80% boilerplate + 3-4 overrides)
  C. Answer-to-Zero Reverse Thinking & L5 Strategy Rollback (verifiable math & constraint puzzles)
  D. Epistemic Abstain / Retrieval Boundary Calibration (`should_abstain` / `requires_kb_port`)
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "fractal_seiritsu_curriculum_v1.jsonl"


def gen_multiscale_synthesis(rng: random.Random, n: int = 350) -> List[Dict]:
    """Category A: Coarse-to-Fine / Fine-to-Coarse from real arXiv GOLD & LuePrism Python modules."""
    samples: List[Dict] = []
    # 1. Real arXiv GOLD sections
    gold_path = ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt"
    blocks: List[str] = []
    if gold_path.exists():
        raw = gold_path.read_text(encoding="utf-8", errors="ignore")
        blocks = [raw[i : i + 1800].strip() for i in range(0, len(raw) - 1800, 1800)]
    rng.shuffle(blocks)

    for idx, blk in enumerate(blocks[: n // 2]):
        lines = [ln.strip() for ln in blk.splitlines() if len(ln.strip()) >= 20]
        if len(lines) < 3:
            continue
        overview = lines[0][:180]
        key_pts = " / ".join(ln[:90] for ln in lines[1:4])
        prompt = (
            "以下の技術文書を【全体要旨(L5) → 主要構成要素(L4) → 詳細根拠(L1-L3)】の階層構造で整理せよ。\n\n"
            f"{blk[:1200]}"
        )
        response = (
            f"【全体要旨 (L5)】\n{overview}\n\n"
            f"【主要構成要素 (L4)】\n{key_pts}\n\n"
            f"【詳細根拠 (L1-L3)】\n{lines[-1][:220]}"
        )
        samples.append(
            {
                "id": f"fractal_ms_arxiv_{idx:04d}",
                "task_type": "fractal_multiscale_synthesis",
                "prompt": prompt,
                "response": response,
                "should_abstain": False,
                "requires_kb_port": False,
                "evidence_spans": [overview[:80]],
            }
        )

    # 2. Real Python modules from LuePrism (module -> classes/defs -> code)
    py_files = sorted(ROOT.glob("lueprism/**/*.py"))
    rng.shuffle(py_files)
    idx_py = 0
    for pf in py_files:
        if len(samples) >= n:
            break
        src = pf.read_text(encoding="utf-8", errors="ignore")
        if len(src) < 400:
            continue
        defs = [ln.strip() for ln in src.splitlines() if ln.strip().startswith(("class ", "def "))][:8]
        if not defs:
            continue
        rel = pf.relative_to(ROOT).as_posix()
        prompt = (
            f"モジュール `{rel}` の全体設計(L5)と主要API(L4)を抽出し、先頭実装と整合させて説明せよ。\n\n"
            f"```python\n{src[:1200]}\n```"
        )
        response = (
            f"【全体設計 (L5)】\n`{rel}` は LuePrism の中核コンポーネントとして以下のクラス/関数群を提供する。\n\n"
            f"【主要API構造 (L4)】\n" + "\n".join(f"- `{d}`" for d in defs) + "\n\n"
            f"【局所実装要点 (L1-L3)】\n型アノテーションとモジュール境界を維持し、上位インターフェースと整合する。"
        )
        samples.append(
            {
                "id": f"fractal_ms_code_{idx_py:04d}",
                "task_type": "fractal_code_hierarchy",
                "prompt": prompt,
                "response": response,
                "should_abstain": False,
                "requires_kb_port": False,
                "evidence_spans": defs[:3],
            }
        )
        idx_py += 1
    return samples


def gen_predictive_coding_needles(rng: random.Random, n: int = 400) -> List[Dict]:
    """Category B: High-boilerplate logs + 3 scattered spec overrides -> reconcile final verifiable state."""
    samples: List[Dict] = []
    domains = ["推論ノード", "電力制御系", "通信ゲートウェイ", "分散ストレージ", "センサー統合クラスタ"]
    regions = ["東京-A", "大阪-B", "札幌-C", "福岡-D", "仙台-E"]
    boilerplate_lines = [
        "定期監視ログ: ハートビート正常、温度・電圧・パケットロス率はいずれも規定値内。",
        "定例監査記録: バックグラウンド同期ジョブ完了、異常イベントは検出されず。",
        "システム状態通知: メモリ断片化率は基準値未満、自動最適化は待機状態を維持。",
        "運用テレメトリ: 全ワーカーのレイテンシ分布は安定帯域に収束、警告なし。",
    ]

    for i in range(n):
        dom = rng.choice(domains)
        reg = rng.choice(regions)
        base_rate = rng.randint(10, 50)
        delta1 = rng.choice([-5, 5, 10, 15, -10])
        mult = rng.choice([2, 3])
        override_code = f"{rng.choice(['KAZE', 'HOSHI', 'TSUKI', 'SORA', 'KIRI'])}-{rng.randint(1000, 9999)}"
        final_val = (base_rate + delta1) * mult

        # Build 80% boilerplate + 3 scattered high-surprise specification changes
        chunks = [rng.choice(boilerplate_lines) for _ in range(18)]
        p1, p2, p3 = sorted(rng.sample(range(1, 17), 3))
        s1 = f"【初期仕様】{reg}拠点の{dom}における基準スループット係数は {base_rate} と定義する。"
        s2 = f"【緊急改定1】{reg}拠点の{dom}の係数に {delta1:+d} を加算補正し、認識コード {override_code} を付与する。"
        s3 = f"【最終通達】補正後の係数に対し、ピーク時倍率 {mult} 倍を乗じた値を最終設定値とする。"
        chunks[p1] = s1
        chunks[p2] = s2
        chunks[p3] = s3

        log_text = "\n".join(chunks)
        prompt = (
            f"以下の長文運用ログから定型通知を無視し、重要仕様変更のみを統合して"
            f"「最終設定値」と「認識コード」を正確に答えよ。\n\n{log_text}"
        )
        response = (
            f"【重要イベント抽出 (Predictive Surprise)】\n"
            f"1. 初期係数: {base_rate}\n"
            f"2. 改定補正: {base_rate} {delta1:+d} = {base_rate + delta1}（コード: {override_code}）\n"
            f"3. 最終倍率適用: {base_rate + delta1} × {mult} = {final_val}\n\n"
            f"【最終回答】\n最終設定値: {final_val}\n認識コード: {override_code}"
        )
        samples.append(
            {
                "id": f"fractal_pc_needle_{i:04d}",
                "task_type": "fractal_predictive_needle",
                "prompt": prompt,
                "response": response,
                "verifiable_target": f"{final_val}|{override_code}",
                "should_abstain": False,
                "requires_kb_port": False,
                "evidence_spans": [s1, s2, s3],
            }
        )
    return samples


def gen_reverse_thinking_rollback(rng: random.Random, n: int = 400) -> List[Dict]:
    """Category C: Answer-to-Zero Reverse Verification + L5 Strategy Rollback on verifiable math/constraints."""
    samples: List[Dict] = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            # Linear system with intentional naive wrong guess -> reverse check -> rollback -> exact solve
            x = rng.randint(4, 30)
            y = rng.randint(3, 25)
            s = x + y
            d = x - y
            wrong_x = s // 2
            wrong_y = s - wrong_x
            if wrong_x == x:
                wrong_x += 2
                wrong_y -= 2
            prompt = (
                f"問題: 2つの整数 x, y が x + y = {s}, x - y = {d} を満たす。x と y を求めよ。\n"
                f"仮回答A: x = {wrong_x}, y = {wrong_y}\n"
                f"指示: 仮回答Aをゼロから逆思考で検証し、矛盾があれば方針をロールバックして正解を導け。"
            )
            response = (
                f"【ゼロからの逆思考検証 (Answer-to-Zero Critic)】\n"
                f"仮回答A (x={wrong_x}, y={wrong_y}) を元条件に代入する。\n"
                f"- 和: {wrong_x} + {wrong_y} = {wrong_x + wrong_y}（条件 {s}）\n"
                f"- 差: {wrong_x} - {wrong_y} = {wrong_x - wrong_y} ≠ {d} → **前提矛盾を検出！**\n\n"
                f"【L5方針ロールバック＆再導出】\n"
                f"当て推量方針を破棄し、連立方程式の加減法へ切替：\n"
                f"2x = ({s}) + ({d}) = {s + d} → x = {x}\n"
                f"y = {s} - {x} = {y}\n"
                f"再検算: {x} + {y} = {s}, {x} - {y} = {d}（完全一致）。\n\n"
                f"【最終回答】x = {x}, y = {y}"
            )
            target = f"x={x},y={y}"
        elif kind == 1:
            # Compound rate / order-of-operations trap -> reverse check -> rollback
            price = rng.randint(2, 20) * 100
            disc = rng.choice([10, 20, 25])
            tax = 10
            exact = int(round(price * (100 - disc) / 100 * (100 + tax) / 100))
            wrong = int(round(price * (100 - disc + tax) / 100))
            prompt = (
                f"問題: 定価 {price} 円の商品を {disc}% 割引したあと、割引後価格に消費税 {tax}% を加算した支払額はいくらか？\n"
                f"仮回答A: {wrong} 円（{disc}%引いて{tax}%足すので正味 {disc - tax}%引きと計算）\n"
                f"指示: 仮回答Aをゼロから逆思考で検証し、誤りがあればロールバックして正解を求めよ。"
            )
            response = (
                f"【ゼロからの逆思考検証 (Answer-to-Zero Critic)】\n"
                f"税率 {tax}% は定価ではなく「割引後価格」に掛かるため、率の単純加減は不可。\n"
                f"割引後価格は {price} × {(100 - disc)/100:.2f} = {price * (100 - disc) // 100} 円。\n"
                f"これに {tax}% 課税すると {exact} 円 ≠ 仮回答A ({wrong} 円) → **矛盾を検出！**\n\n"
                f"【L5方針ロールバック＆再導出】\n"
                f"乗算連鎖方針へ切替: {price} × {(100 - disc)/100:.2f} × 1.10 = {exact} 円。\n\n"
                f"【最終回答】{exact} 円"
            )
            target = f"{exact}"
        else:
            # Modular / scheduling constraint -> reverse check -> rollback
            a = rng.choice([3, 4, 5, 6])
            b = rng.choice([5, 7, 8, 9])
            if a == b:
                b += 1
            import math
            lcm = (a * b) // math.gcd(a, b)
            wrong = a * b if math.gcd(a, b) > 1 else lcm + a
            prompt = (
                f"問題: 周期 {a} 分の信号Aと周期 {b} 分の信号Bが同時に発信された。次に両者が同時に発信されるのは何分後か？\n"
                f"仮回答A: {wrong} 分後\n"
                f"指示: 仮回答Aが最小の同時時刻かゼロから逆思考で検証し、必要ならロールバックせよ。"
            )
            response = (
                f"【ゼロからの逆思考検証 (Answer-to-Zero Critic)】\n"
                f"仮回答A ({wrong}分) は {a} と {b} の最小公倍数か確認する。\n"
                f"最大公約数 gcd({a}, {b}) = {math.gcd(a, b)} より、最小公倍数は {a}×{b}/{math.gcd(a, b)} = {lcm} 分。\n"
                f"{lcm} < {wrong} のため仮回答Aは最小条件に違反 → **矛盾を検出！**\n\n"
                f"【L5方針ロールバック＆再導出】\n"
                f"最小公倍数方針へ切替: lcm({a}, {b}) = {lcm} 分後。\n\n"
                f"【最終回答】{lcm} 分後"
            )
            target = f"{lcm}"

        samples.append(
            {
                "id": f"fractal_rev_rb_{i:04d}",
                "task_type": "fractal_reverse_rollback",
                "prompt": prompt,
                "response": response,
                "verifiable_target": target,
                "should_abstain": False,
                "requires_kb_port": False,
            }
        )
    return samples


def gen_epistemic_boundary(rng: random.Random, n: int = 300) -> List[Dict]:
    """Category D: Epistemic Abstain / <retrieve> gate calibration for `uncertainty_head`."""
    samples: List[Dict] = []
    topics = [
        ("社内独自プロトコル V9.4 のポート番号", "提供文書に記載がないため断定できない。外部知識ベース（<retrieve>）の参照が必要。"),
        ("未公開プロジェクト『アーク』の2027年予算上限", "コンテキスト内に数値根拠が存在しない。推測で答えず棄権し、最新仕様書の検索を要求する。"),
        ("特定顧客ID #88214 の最新契約更新日", "個人情報および最新データベース記録はモデル内部に保持していないため、<retrieve> 経由で照会が必要。"),
        ("非公開ハードウェア試作機 X-7 の実測消費電力", "検証データ未提供のため回答を保留し、測定ログの取得を求める。"),
    ]
    for i in range(n):
        t_q, t_a = rng.choice(topics)
        tag = f"REQ-{rng.randint(100, 999)}"
        prompt = f"質問 ({tag}): {t_q} を正確な数値で答えよ（根拠が無い場合は推測せず棄権せよ）。"
        response = f"【知識境界判定】<retrieve> 根拠未確認のため棄権します。理由: {t_a}"
        samples.append(
            {
                "id": f"fractal_epi_abstain_{i:04d}",
                "task_type": "fractal_epistemic_abstain",
                "prompt": prompt,
                "response": response,
                "should_abstain": True,
                "requires_kb_port": True,
            }
        )
    return samples


def main() -> None:
    rng = random.Random(20261208)
    all_samples = (
        gen_multiscale_synthesis(rng, n=350)
        + gen_predictive_coding_needles(rng, n=400)
        + gen_reverse_thinking_rollback(rng, n=400)
        + gen_epistemic_boundary(rng, n=300)
    )
    rng.shuffle(all_samples)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in all_samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    size_mb = OUT_PATH.stat().st_size / 1024**2
    print(f"Generated {len(all_samples):,} Fractal-Native curriculum samples -> {OUT_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
