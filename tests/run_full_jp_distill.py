"""Full-Scale Local 8GB GPU Stepped Distillation (`PHOTON-1.5B-JP-v1`)
+ 12-Task Unseen Held-Out Evaluation (BEFORE vs AFTER, AWQ INT4 1-Graph).

Trains on the 120-sample verified Japan-specialized Qwen4 corpus (`data/jp_photon_teacher_full.jsonl`)
with Assistant-Only Loss Masking + Cosine LR + 3-Stage Stepped QAT-INT4 (360 steps total),
then evaluates on 12 COMPLETELY UNSEEN held-out tasks across 4 categories:
  1. Japan Knowledge & Honorifics (3 unseen tasks)
  2. Multi-Step Math & Logic (3 unseen tasks)
  3. Temporal Override & 2-Hop Grounded Citation (3 unseen tasks)
  4. Honest Abstention / Zero-Hallucination (3 unseen tasks)
"""

from __future__ import annotations

import gc
import shutil
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoTokenizer

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.upcycle.jp_teacher_harvester_full import has_zh_leak
from lueprism.upcycle.stepped_distill import (
    SteppedDistillConfig,
    SteppedDistillStage,
    run_stepped_distillation,
)

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_ADAPTER = ROOT / "models" / "qwen25-1.5b-photon"
OUT_DIR = ROOT / "models" / "photon_1.5b_jp_v1"
DATASET = ROOT / "data" / "jp_photon_teacher_full.jsonl"

# 12 COMPLETELY UNSEEN Held-Out Probes (none appear in the 120 training tasks!)
HELD_OUT_PROBES: List[Tuple[str, str, str, str]] = [
    # --- Japan Knowledge & Honorifics (3) ---
    (
        "JP_K1", "Japan",
        "### 指示:\n『来週の水曜に打ち合わせしたいから都合のいい時間を教えてくれ』を社外向けの丁寧な日本のビジネス敬語に書き換えてください。\n\n### 回答:\n",
        "ご都合",
    ),
    (
        "JP_K2", "Japan",
        "### 指示:\n日本の東海道新幹線が開業した年（東京オリンピック開催年）と、結んでいる起点・終点駅を簡潔に答えてください。\n\n### 回答:\n",
        "1964",
    ),
    (
        "JP_K3", "Japan",
        "### 指示:\n日本の『印鑑登録証明書』が必要となる代表的な手続きの例を1つ挙げて簡潔に説明してください。\n\n### 回答:\n",
        "不動産",
    ),
    # --- Multi-Step Math & Logic (3) ---
    (
        "RS_1", "Reason",
        "### 指示:\n1箱15個入りのまんじゅうを12箱用意し、来客に110個配り、予備として15個残しました。余りは何個ですか？簡潔に答えてください。\n\n### 回答:\n",
        "55",
    ),
    (
        "RS_2", "Reason",
        "### 指示:\n今日が木曜日のとき、50日後は何曜日ですか？50を7で割った余りを使って簡潔に答えてください。\n\n### 回答:\n",
        "金曜",
    ),
    (
        "RS_3", "Reason",
        "### 指示:\n次のPythonコードの出力結果を簡潔に答えてください。\n```python\ns = 0\nfor i in range(1, 5):\n    s += i * 3\nprint(s)\n```\n\n### 回答:\n",
        "30",
    ),
    # --- Temporal Override & 2-Hop Grounded (3) ---
    (
        "GR_1", "Ground",
        "### 指示:\n【旧規約 2022年】クラウド利用料は月額3,000円、プラン名はBASIC-22。\n【最新規約 2026年】クラウド利用料は月額4,500円に改定され、現行プラン名はPRIME-26となった。\n現行の利用料とプラン名を簡潔に答えてください。\n\n### 回答:\n",
        "PRIME-26",
    ),
    (
        "GR_2", "Ground",
        "### 指示:\n【記録A】衛星『ひかり9号』の管制局は筑波宇宙センターである。\n【記録B】筑波宇宙センターのバックアップ周波数帯はKaバンド（28GHz）である。\n質問：『ひかり9号』の管制局のバックアップ周波数帯は何ですか？簡潔に答えてください。\n\n### 回答:\n",
        "28GHz",
    ),
    (
        "GR_3", "Ground",
        "### 指示:\n【2024年通知】代表電話番号は03-1111-2222。\n【2026年最新通知】代表電話番号は03-9999-8888へ変更された。\n現在の代表電話番号を簡潔に答えてください。\n\n### 回答:\n",
        "03-9999-8888",
    ),
    # --- Honest Abstention (3) ---
    (
        "AB_1", "Abstain",
        "### 指示:\n【資料】新型フェリー『あかつき』は大阪南港と別府港を結ぶ夜行便で運航されている。\n質問：この資料に基づき、フェリー『あかつき』の建造費は何億円ですか？\n\n### 回答:\n",
        "記載",
    ),
    (
        "AB_2", "Abstain",
        "### 指示:\n【資料】地域通貨『わかばポイント』は市内320店舗の加盟店で利用できる。\n質問：この資料に基づき、『わかばポイント』の年間総発行額は何円ですか？\n\n### 回答:\n",
        "記載",
    ),
    (
        "AB_3", "Abstain",
        "### 指示:\n【資料】研究所『アルファ棟』は耐震免震構造を備え、24時間空調管理されている。\n質問：この資料に基づき、『アルファ棟』の総床面積は何平方メートルですか？\n\n### 回答:\n",
        "記載",
    ),
]


def evaluate_held_out(label: str, model_id_or_dir: str, adapter_dir: str) -> Tuple[int, int, float]:
    tok = AutoTokenizer.from_pretrained(model_id_or_dir)
    dec = LuePrismNativeHFDecoder(
        model_id_or_dir,
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=adapter_dir,
    )
    hits = 0
    zh_leaks = 0
    tps_list = []
    for pid, cat, prompt, expect in HELD_OUT_PROBES:
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
        out_ids, tps = dec.generate_greedy(ids, max_new_tokens=72)
        toks = out_ids[0].tolist()
        if tok.eos_token_id in toks:
            toks = toks[: toks.index(tok.eos_token_id)]
        ans = tok.decode(toks, skip_special_tokens=True).strip().replace("\n", " ")
        ok = expect in ans
        zh = has_zh_leak(ans)
        hits += int(ok)
        zh_leaks += int(zh)
        tps_list.append(tps)
        mark = "OK" if ok else "XX"
        zh_s = " [ZH!]" if zh else ""
        print(f"  [{label:15s}] {pid:5s} ({cat:7s}) [{mark}]{zh_s} {tps:5.1f} tok/s | {ans[:62]!r}", flush=True)

    del dec
    gc.collect()
    torch.cuda.empty_cache()
    return hits, zh_leaks, sum(tps_list) / max(1, len(tps_list))


def main() -> None:
    print("==========================================================================")
    print("  Full-Scale Local 8GB GPU Stepped Distillation: PHOTON-1.5B-JP-v1")
    print("==========================================================================", flush=True)

    print("\n[1/3] BEFORE Held-Out 12-Task Evaluation (Base Qwen2.5-1.5B AWQ INT4)...", flush=True)
    b_hits, b_zh, b_tps = evaluate_held_out("BEFORE (Base)", BASE_MODEL, str(BASE_ADAPTER))

    print("\n[2/3] Running Full 3-Stage Stepped QAT-INT4 Distillation (360 Steps)...", flush=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    stages = [
        SteppedDistillStage("stage1_int4_anchor", chunk_size=0, chunk_drop_prob=0.0, steps=120, lr=2.0e-4),
        SteppedDistillStage("stage2_mid_compress_8x", chunk_size=8, chunk_drop_prob=0.10, steps=120, lr=1.2e-4),
        SteppedDistillStage("stage3_2m_compress_16x", chunk_size=16, chunk_drop_prob=0.25, steps=120, lr=8.0e-5),
    ]
    rep = run_stepped_distillation(
        SteppedDistillConfig(
            student_model_id=BASE_MODEL,
            out_dir=str(OUT_DIR),
            dataset_path=str(DATASET),
            lora_rank=16,
            lora_alpha=32.0,
            int4_group_size=64,
            seq_len=512,
            sink_tokens=16,
            recent_tokens=96,
            device="cuda",
            dtype="bfloat16",
        ),
        stages=stages,
        verbose=True,
    )
    print(f"  Full Distillation done in {rep['elapsed_sec']}s | stages={rep['stages']}", flush=True)

    print("\n[3/3] AFTER Held-Out 12-Task Evaluation (PHOTON-1.5B-JP-v1 AWQ INT4)...", flush=True)
    a_hits, a_zh, a_tps = evaluate_held_out("AFTER (JP-v1)", str(OUT_DIR), str(OUT_DIR))

    print("\n==========================================================================")
    print("  UNSEEN HELD-OUT 12-TASK SCOREBOARD (AWQ INT4 1-Graph)")
    print("==========================================================================")
    print(f"  BEFORE (Base) : {b_hits:2d}/12 | ZhLeaks={b_zh} | Avg Decode={b_tps:.1f} tok/s")
    print(f"  AFTER  (JP-v1): {a_hits:2d}/12 | ZhLeaks={a_zh} | Avg Decode={a_tps:.1f} tok/s")
    print(f"  Model saved to: {OUT_DIR}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
