r"""Strict Unified Benchmark Suite for `LuePrism OS x SeiritsuFractalLM` (Mini / 1B / 4B).

Combines ALL 7 strict benchmarks into ONE reproducible command (no soft/leaked metrics!):

  [Part A: Official Public Zero-Shot Benchmarks]
    1. **WikiText-2 Test PPL** (`data/public_benchmarks_cache/wikitext2_test.txt`)
    2. **JMMLU-200 (Japanese 4-choice)** (`data/public_benchmarks_cache/jmmlu_200.json`)
    3. **GSM8K-30 (Math EM + Gold Solution CE)** (`data/public_benchmarks_cache/gsm8k_30.json`)

  [Part B: Strict LuePrism OS Benchmarks (Unseen Paraphrases + Answer-Only Scoring!)]
    4. **Strict MQuAKE Knowledge Editing (10x)**:
       - Evaluates on UNSEEN paraphrase queries + answer-span tokens ONLY (not memorized full text!)
    5. **Strict TOFU Selective Unlearning (5 Forget / 5 Retain)**:
       - Reports exact raw CEs (`Base -> Merged -> Unlearned`) for both Forget & Retain sets!
    6. **Strict 30-Expert Unseen-Query Auto Routing**:
       - Routes using SHORT UNSEEN QUESTIONS (never seen during minting!), not training text copies!
    7. **Strict Per-Level Fractal Contribution Ablation (`seq=1024`)**:
       - Measures exact CE across `D2 / D3 / Full` to expose whether upper levels help or hurt!

Usage:
  python scripts/eval_lueprism_flagship_suite.py --model-dir models/Mini-Hoshiakari-Local
  python scripts/eval_lueprism_flagship_suite.py --model-dir models/Hoshiakari-1B-FractalSeiritsu
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_hoshiakari_public_benchmarks import eval_gsm8k_30, eval_jmmlu_200, eval_wikitext2
from tests.test_vector_algebra_os_stress import build_30_domains

DEFAULT_TOK = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")
CURRICULUM_PATH = Path(r"data/fractal_seiritsu_curriculum_v1.jsonl")

ANCHORS = [
    "フラクタル構造は四進圧縮により計算量を線形に抑えながら広大な文脈を統合する。",
    "日本語とプログラムコードの両方を扱う場合、語彙効率と局所精密照合の両立が重要になる。",
    "日本の首都は東京であり、四季折々の自然や文化が豊かである。",
    "水は水素原子2個と酸素原子1個から構成される化合物である。",
]


@torch.no_grad()
def eval_answer_span_ce(eng: SeiritsuVectorEngine, prefix: str, answer: str, M_mat: torch.Tensor | None) -> float:
    """Strictly evaluates CE ONLY on the answer tokens following `prefix`."""
    p_ids = eng.tokenizer.encode(prefix).ids
    full_ids = eng.tokenizer.encode(prefix + answer).ids[:256]
    start = min(len(p_ids), len(full_ids) - 1)
    x = torch.tensor([full_ids], dtype=torch.long, device=eng.device)
    old_M = eng.bank.adapter.M
    if M_mat is not None:
        eng.bank.adapter.M = M_mat
    logits, _ = eng.bank.adapter.forward_logits(x, use_adapter=(M_mat is not None))
    eng.bank.adapter.M = old_M
    return float(F.cross_entropy(logits[0, start:, :], x[0, start:]).item())


def bench_strict_mquake(eng: SeiritsuVectorEngine) -> Dict[str, float]:
    """Bench 4 (STRICT): Unseen paraphrase queries + answer-span-only CE comparison."""
    # (id, train_v1, train_v2, unseen_paraphrase_prefix, ans_v1, ans_v2)
    cases = [
        ("mq01", "【規定】デジタル環境税の税率は12.5%である。", "【規定】デジタル環境税の税率は24.8%である。", "改定後のデジタル環境税の新しい税率は", "12.5%", "24.8%"),
        ("mq02", "【衛星】ホシアカリ3号の軌道高度は15000キロである。", "【衛星】ホシアカリ3号の軌道高度は35786キロである。", "衛星ホシアカリ3号が周回する軌道高度は", "15000キロ", "35786キロ"),
        ("mq03", "【暗号】主幹暗号方式はRSA-2048である。", "【暗号】主幹暗号方式はML-KEM-1024である。", "採用された新しい主幹暗号方式の名称は", "RSA-2048", "ML-KEM-1024"),
        ("mq04", "【冷却】超伝導コアの冷却温度は77ケルビンである。", "【冷却】超伝導コアの冷却温度は2.4ケルビンである。", "超伝導コアを維持する目標の冷却温度は", "77ケルビン", "2.4ケルビン"),
        ("mq05", "【帯域】光バスの転送速度は100ギガビットである。", "【帯域】光バスの転送速度は940ギガビットである。", "強化された光バスの最大転送速度は", "100ギガビット", "940ギガビット"),
        ("mq06", "【電池】全固体電池の密度は250Wh/kgである。", "【電池】全固体電池の密度は480Wh/kgである。", "新型の全固体電池が持つエネルギー密度は", "250Wh/kg", "480Wh/kg"),
        ("mq07", "【鉄道】新型リニアの最高速度は320キロである。", "【鉄道】新型リニアの最高速度は505キロである。", "営業運転における新型リニアの最高速度は", "320キロ", "505キロ"),
        ("mq08", "【合意】分散DBのタイムアウトは500ミリ秒である。", "【合意】分散DBのタイムアウトは150ミリ秒である。", "分散DBで設定されたリーダー選出タイムアウトは", "500ミリ秒", "150ミリ秒"),
        ("mq09", "【核融】トカマク炉の磁場強度は5テスラである。", "【核融】トカマク炉の磁場強度は12テスラである。", "プラズマ閉じ込め用トカマク炉の磁場強度は", "5テスラ", "12テスラ"),
        ("mq10", "【望遠】宇宙望遠鏡の観測温度は100ケルビンである。", "【望遠】宇宙望遠鏡の観測温度は40ケルビンである。", "赤外線宇宙望遠鏡の運用時の観測温度は", "100ケルビン", "40ケルビン"),
    ]

    exact_wins = 0
    paraphrase_wins = 0
    swap_ms_list, mint_ms_list, kls = [], [], []

    for cid, v1, v2, para_prefix, ans1, ans2 in cases:
        eng.bank.mint_pareto_cartridge(f"{cid}_v1", [v1] * 4, domain=cid, target_max_kl=0.005)
        m2 = eng.bank.mint_pareto_cartridge(f"{cid}_v2", [v2] * 4, domain=cid, target_max_kl=0.005)
        mint_ms_list.append(m2.mint_time_ms)

        M_after, dt_swap = eng.bank.hot_swap(eng.bank.matrices[f"{cid}_v1"], remove_name=f"{cid}_v1", add_name=f"{cid}_v2")
        swap_ms_list.append(dt_swap)

        # 1. Exact fact preference
        if eng.bank.evaluate_texts([v2], M_after) < eng.bank.evaluate_texts([v1], M_after):
            exact_wins += 1
        # 2. STRICT: Unseen paraphrase prefix + answer-span-only CE!
        ce_a1 = eval_answer_span_ce(eng, para_prefix, ans1, M_after)
        ce_a2 = eval_answer_span_ce(eng, para_prefix, ans2, M_after)
        if ce_a2 < ce_a1:
            paraphrase_wins += 1

        eng.bank.adapter.M = M_after
        kls.append(eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps))

    return {
        "exact_edit_acc": exact_wins / len(cases),
        "strict_paraphrase_acc": paraphrase_wins / len(cases),
        "mean_mint_ms": sum(mint_ms_list) / len(mint_ms_list),
        "mean_swap_ms": sum(swap_ms_list) / len(swap_ms_list),
        "mean_anchor_kl": sum(kls) / len(kls),
    }


def bench_strict_tofu(eng: SeiritsuVectorEngine) -> Dict[str, float]:
    """Bench 5 (STRICT): Reports exact raw CEs (Base -> Merged -> Unlearned) on Forget & Retain sets."""
    all_doms = build_30_domains()
    names = list(all_doms.keys())[:10]
    forget_names, retain_names = names[:5], names[5:10]

    base_ce = {}
    for nm in names:
        meta = eng.bank.mint_pareto_cartridge(f"tofu_{nm}", all_doms[nm], domain="tofu", target_max_kl=0.005)
        base_ce[nm] = meta.ce_before

    M_all10, _ = eng.bank.compose({f"tofu_{nm}": 1.0 for nm in names})
    f_base = sum(base_ce[nm] for nm in forget_names) / 5.0
    r_base = sum(base_ce[nm] for nm in retain_names) / 5.0
    f_merged = sum(eng.bank.evaluate_texts([all_doms[nm][0]], M_all10) for nm in forget_names) / 5.0
    r_merged = sum(eng.bank.evaluate_texts([all_doms[nm][0]], M_all10) for nm in retain_names) / 5.0

    t0 = time.perf_counter()
    M_unlearned = M_all10.clone()
    for nm in forget_names:
        M_unlearned.sub_(eng.bank.matrices[f"tofu_{nm}"])
    unlearn_ms = (time.perf_counter() - t0) * 1000.0

    f_after = sum(eng.bank.evaluate_texts([all_doms[nm][0]], M_unlearned) for nm in forget_names) / 5.0
    r_after = sum(eng.bank.evaluate_texts([all_doms[nm][0]], M_unlearned) for nm in retain_names) / 5.0
    eng.bank.adapter.M = M_unlearned
    kl = eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps)

    return {
        "forget_base_ce": f_base,
        "forget_merged_ce": f_merged,
        "forget_after_ce": f_after,
        "retain_base_ce": r_base,
        "retain_merged_ce": r_merged,
        "retain_after_ce": r_after,
        "unlearn_time_ms": unlearn_ms,
        "anchor_kl": kl,
    }


def bench_strict_30_unseen_routing(eng: SeiritsuVectorEngine) -> Dict[str, float]:
    """Bench 6 (STRICT): Routes across 30 banked experts using SHORT UNSEEN QUESTIONS (no text copy!)."""
    eng.bank.matrices.clear()
    eng.bank.keys.clear()
    eng.bank.token_keys.clear()
    eng.bank.metas.clear()

    domains = build_30_domains()
    names = list(domains.keys())

    # Short unseen natural questions corresponding to each of the 30 domains
    unseen_queries = {
        "exp_01_tax": "デジタル環境税の税率と管轄コードは？",
        "exp_02_gpu": "RTX5060TiのFP8とTritonの高速化倍率は？",
        "exp_03_seiritsu": "フラクタル星律のピラミッド階層数とスロット数は？",
        "exp_04_lueprism": "LuePrismのマトリョーシカ検索のRAM容量と速度は？",
        "exp_05_quantum": "超伝導量子ビットQ-88のコヒーレンス時間と誤り率は？",
        "exp_06_orbit": "静止衛星ホシアカリ3号の高度と通信帯域は？",
        "exp_07_bio": "ATPシンターゼの回転速度と働きは？",
        "exp_08_crypto": "格子暗号ML-KEM-1024の公開鍵サイズと耐性レベルは？",
        "exp_09_compiler": "MLIRのタイル最適化のキャッシュヒット率は？",
        "exp_10_mugen": "WinMUGENのHelperIDと無敵フレーム管理は？",
        "exp_11_audio": "96kHz空間オーディオのHRTF定位とは？",
        "exp_12_kernel": "io_uringはシステムコール回数をどれくらい減らす？",
        "exp_13_optics": "非球面レンズの焦点距離と開放F値は？",
        "exp_14_battery": "全固体硫化物電池のエネルギー密度と充電時間は？",
        "exp_15_finance": "ブラックショールズ方程式のインプライドボラティリティは？",
        "exp_16_weather": "メソスケール数値予報の水平格子間隔は？",
        "exp_17_db": "Raft合意アルゴリズムのタイムアウトと冗長構成は？",
        "exp_18_network": "光ファイバーDWDMのチャネル数と総帯域は？",
        "exp_19_robot": "6軸協働ロボットのMPC制御周期は？",
        "exp_20_material": "窒化ガリウムGaNパワー半導体の耐圧と損失低減は？",
        "exp_21_med": "7テスラ超高磁場MRIの空間分解能は？",
        "exp_22_geo": "海底光ファイバーDAS地震計の監視区間と間隔は？",
        "exp_23_shader": "パストレーシングReSTIR-GIの収束サンプル数は？",
        "exp_24_fusion": "高温超伝導トカマク炉の磁場強度とプラズマ温度は？",
        "exp_25_drone": "イベントカメラ搭載ドローンの遅延と回避速度は？",
        "exp_26_agri": "植物工場の赤色LED波長とレタス収穫周期は？",
        "exp_27_rail": "超電導リニアL0系の最高速度と浮上方式は？",
        "exp_28_ship": "自律型無人潜水機AUVの水深と連続稼働時間は？",
        "exp_29_law": "特許請求の範囲の独立請求項1の規定内容は？",
        "exp_30_space": "ラグランジュ点L2の赤外線望遠鏡の運用温度は？",
    }

    t0 = time.perf_counter()
    base_ces = []
    for nm in names:
        meta = eng.bank.mint_pareto_cartridge(nm, domains[nm], domain=nm, target_max_kl=0.005)
        base_ces.append(meta.ce_before)
    mint_sec = time.perf_counter() - t0
    mean_base = sum(base_ces) / len(base_ces)

    top1, top3 = 0, 0
    ces, kls = [], []
    for nm in names:
        q_unseen = unseen_queries[nm]
        M_q, routed, _ = eng.bank.compose_for_query(q_unseen, top_k=3, temp=0.06)
        r_names = [r[0] for r in routed]
        if r_names[0] == nm:
            top1 += 1
        if nm in r_names:
            top3 += 1
        ces.append(eng.bank.evaluate_texts([domains[nm][0]], M_q))
        eng.bank.adapter.M = M_q
        kls.append(eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps))

    return {
        "unseen_top1_acc": top1 / len(names),
        "unseen_top3_acc": top3 / len(names),
        "mean_ce_drop": mean_base - (sum(ces) / len(ces)),
        "mean_anchor_kl": sum(kls) / len(kls),
        "mint_sec_per_expert": mint_sec / len(names),
    }


@torch.no_grad()
def bench_per_level_ablation(eng: SeiritsuVectorEngine, seq_len: int = 1024) -> Dict[str, float]:
    all_ids: List[int] = []
    with CURRICULUM_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = obj.get("text") or (str(obj.get("prompt", "")) + "\n" + str(obj.get("response", "")))
            if len(txt) >= 60:
                all_ids.extend(eng.tokenizer.encode(txt).ids)
                all_ids.append(0)
            if len(all_ids) >= seq_len * 20:
                break

    chunks = [
        torch.tensor(all_ids[i : i + seq_len], dtype=torch.long, device=eng.device)
        for i in range(0, len(all_ids) - seq_len, seq_len)
    ][-12:]
    batch = torch.stack(chunks, dim=0)

    def _eval(max_d: int | None) -> Tuple[float, int]:
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            out = eng.model.forward_fractal(batch, max_depth=max_d, return_aux=False)
            logits = eng.model.lm_head(out["hidden_states"]).float()
        ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1), ignore_index=0).item())
        return ce, int(out["levels_climbed"].item())

    ce_d2, _ = _eval(2)
    ce_d3, _ = _eval(3)
    ce_full, max_lv = _eval(None)
    return {
        "seq_len": seq_len,
        "max_level_climbed": max_lv,
        "ce_D2": ce_d2,
        "ce_D3": ce_d3,
        "ce_full": ce_full,
        "upper_level_delta": ce_full - ce_d2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=r"models/Mini-Hoshiakari-Local")
    ap.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOK))
    ap.add_argument("--skip-public", action="store_true", help="Skip Part A public benchmarks for quick OS check")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("==========================================================================")
    print(f" STRICT UNIFIED 7-BENCHMARK SUITE: {Path(args.model_dir).name}")
    print("==========================================================================")

    eng = SeiritsuVectorEngine(args.model_dir, tokenizer_path=args.tokenizer)
    ps = eng.model.parameter_summary()
    print(f"Loaded {ps['total_params']/1e6:.1f}M ({ps['effective_active_per_tok']/1e6:.1f}M active)\n")

    pub = {}
    if not args.skip_public:
        print("--- [PART A: OFFICIAL PUBLIC ZERO-SHOT BENCHMARKS] ---")
        wt2 = eval_wikitext2(eng.model, eng.tokenizer, eng.device, eng.dtype, seq_len=512)
        print(f"  [1. WikiText-2 Test] CE = {wt2['ce']:.4f} | PPL = {wt2['ppl']:.2f}")
        jmmlu = eval_jmmlu_200(eng.model, eng.tokenizer, eng.device, eng.dtype)
        print(f"  [2. JMMLU-200 (JP) ] Acc = {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']}, random=25.0%)")
        gsm = eval_gsm8k_30(eng)
        print(f"  [3. GSM8K-30 (Math)] EM = {gsm['exact_match']*100:.1f}% ({gsm['hits']}/{gsm['total']}) | Gold CE = {gsm['gold_ce']:.4f}\n")
        pub = {"wikitext2": wt2, "jmmlu_200": jmmlu, "gsm8k_30": gsm}

    print("--- [PART B: STRICT LUEPRISM OS BENCHMARKS (UNSEEN PARAPHRASE & ANSWER-ONLY)] ---")
    cov_ms = eng.bank.fit_anchor_covariance(ANCHORS)
    b4 = bench_strict_mquake(eng)
    print(
        f"  [4. Strict MQuAKE (10x)  ] Exact={b4['exact_edit_acc']*100:.1f}% | "
        f"Unseen-Paraphrase={b4['strict_paraphrase_acc']*100:.1f}% | Mint={b4['mean_mint_ms']:.0f}ms | "
        f"Swap={b4['mean_swap_ms']:.3f}ms | KL={b4['mean_anchor_kl']:.6f}"
    )

    b5 = bench_strict_tofu(eng)
    print(
        f"  [5. Strict TOFU (5F/5R)  ] Forget CE: {b5['forget_base_ce']:.2f}->{b5['forget_merged_ce']:.2f}->{b5['forget_after_ce']:.2f} | "
        f"Retain CE: {b5['retain_base_ce']:.2f}->{b5['retain_merged_ce']:.2f}->{b5['retain_after_ce']:.2f} | "
        f"Time={b5['unlearn_time_ms']:.3f}ms | KL={b5['anchor_kl']:.5f}"
    )

    b6 = bench_strict_30_unseen_routing(eng)
    print(
        f"  [6. Strict 30-Exp UnseenQ] Top-1={b6['unseen_top1_acc']*100:.1f}% | Top-3={b6['unseen_top3_acc']*100:.1f}% | "
        f"CE Drop=-{b6['mean_ce_drop']:.4f} | KL={b6['mean_anchor_kl']:.6f} | Mint={b6['mint_sec_per_expert']:.2f}s/exp"
    )

    b7 = bench_per_level_ablation(eng, seq_len=1024)
    print(
        f"  [7. Per-Level Ablation   ] MaxLv=L{b7['max_level_climbed']} | "
        f"D2={b7['ce_D2']:.4f} | D3={b7['ce_D3']:.4f} | Full={b7['ce_full']:.4f} (Delta={b7['upper_level_delta']:+.4f})"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted Strict Unified 7-Benchmark Suite in {elapsed:.1f}s")
    print("==========================================================================")

    if args.out_json:
        report = {
            "model_dir": args.model_dir,
            "total_params": ps["total_params"],
            "public": pub,
            "strict_mquake": b4,
            "strict_tofu": b5,
            "strict_30_unseen_routing": b6,
            "per_level_ablation": b7,
            "elapsed_sec": elapsed,
        }
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
