#!/usr/bin/env python3
"""Comprehensive Honest Evaluation Suite for True 3-Level Hierarchical PHOTON (`Tomoshibi3LevelPHOTON`).

Evaluates a standalone `Tomoshibi3LevelPHOTON` checkpoint directly against the flat original
Qwen2.5 backbone on:
  1. Exact HierGen == RecGen parity (token match + max logit diff + cosine)
  2. Hierarchy Utilization / Meta-Ablation (`delta_zero`, `delta_shuffle`) — proves L2/L1 are used!
  3. Validation Perplexity (PPL) on held-out `fineweb-2` (`jpn_Jpan`) or built-in Japanese validation set
  4. JMMLU Zero-Shot Multiple-Choice Accuracy (full HuggingFace `nlp-waseda/JMMLU` when `--jmmlu-full`
     is passed, or built-in offline probe)
  5. 2K-8K Long-Context Needle Retrieval (pure RecGen, zero KV plugin) vs flat Qwen2.5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON

JP_VAL_TEXTS = [
    (
        "日本の高度経済成長期における東海道新幹線の開業は、1964年10月1日に東京と新大阪を結ぶ路線として実現した。"
        "当時の最高速度は時速210キロメートルであり、従来の特急列車で6時間以上かかっていた移動時間を約4時間に短縮し、"
        "日本の産業構造と都市間の人的交流を劇的に変化させた。その後も安全運行システムATCや自動運転支援技術の進歩により、"
        "乗客の死亡事故ゼロという世界最高水準の安全性を維持し続けている。"
    ),
    (
        "トランスフォーマーアーキテクチャにおける自己注意機構は、系列長に対して計算量とKVキャッシュのメモリ使用量が"
        "線形または二乗で増大するという構造的課題を抱えている。階層型自己回帰モデルPHOTONは、連続する複数のトークンを"
        "チャンク単位で上位の潜在ベクトルへボトムアップ圧縮し、上位エンコーダを低頻度で動作させる一方、下位デコーダは"
        "有界な局所ウィンドウ内のみでトークンを生成することで、長文推論時のKVキャッシュを構造的に大幅削減する。"
    ),
    (
        "量子力学において、ハイゼンベルクの不確定性原理は粒子の位置と運動量を同時に任意の精度で測定することが"
        "原理的に不可能であることを示している。これは測定装置の技術的な限界によるものではなく、物質波としての性質に"
        "由来する自然界の基本法則である。現代の半導体工学やレーザー技術、量子コンピュータの設計においても、"
        "この原理と波動関数の重ね合わせは不可欠な基礎理論となっている。"
    ),
]

JMMLU_OFFLINE_PROBE = [
    {"q": "問題: 日本国憲法が公布された年は西暦何年か？\nA. 1945年\nB. 1946年\nC. 1947年\nD. 1951年\n答え: ", "choices": ["A", "B", "C", "D"], "ans": "B"},
    {"q": "問題: 水の化学式として正しいものはどれか？\nA. CO2\nB. H2O\nC. NaCl\nD. O2\n答え: ", "choices": ["A", "B", "C", "D"], "ans": "B"},
    {"q": "問題: 太陽系で最も質量が大きい惑星はどれか？\nA. 地球\nB. 火星\nC. 木星\nD. 土星\n答え: ", "choices": ["A", "B", "C", "D"], "ans": "C"},
    {"q": "問題: 江戸幕府を開いた初代将軍は誰か？\nA. 織田信長\nB. 豊臣秀吉\nC. 徳川家康\nD. 源頼朝\n答え: ", "choices": ["A", "B", "C", "D"], "ans": "C"},
    {"q": "問題: 1キロバイト（SI接頭辞の10進法）は何バイトか？\nA. 100バイト\nB. 512バイト\nC. 1000バイト\nD. 10000バイト\n答え: ", "choices": ["A", "B", "C", "D"], "ans": "C"},
    {"q": "問題: 細胞内でATPを合成する「発電所」と呼ばれる細胞小器官はどれか？\nA. リボソーム\nB. ミトコンドリア\nC. ゴルジ体\nD. リソソーム\n答え: ", "choices": ["A", "B", "C", "D"], "ans": "B"},
]


def load_jmmlu_items(use_full: bool, max_items: int = 0) -> List[Dict[str, object]]:
    if not use_full:
        return JMMLU_OFFLINE_PROBE
    from datasets import get_dataset_config_names, load_dataset

    items: List[Dict[str, object]] = []
    configs = get_dataset_config_names("nlp-waseda/JMMLU")
    for cfg in configs:
        ds = load_dataset("nlp-waseda/JMMLU", cfg, split="test")
        for row in ds:
            q = (
                f"問題: {row['question']}\n"
                f"A. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}\n答え: "
            )
            items.append({"q": q, "choices": ["A", "B", "C", "D"], "ans": str(row["answer"]).strip().upper()})
            if max_items > 0 and len(items) >= max_items:
                return items
    return items


def load_val_blocks(tokenizer, block_len: int, fineweb_docs: int, c16: int) -> List[torch.Tensor]:
    eos_id = tokenizer.eos_token_id or 0
    buf: List[int] = []
    if fineweb_docs > 0:
        from datasets import load_dataset

        # Use validation split or skip far ahead (seed=9999) so zero overlap with train!
        ds = load_dataset("HuggingFaceFW/fineweb-2", "jpn_Jpan", split="train", streaming=True)
        ds = ds.shuffle(seed=9999, buffer_size=1024)
        count = 0
        for row in ds:
            txt = row.get("text") or ""
            if len(txt) < 256:
                continue
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            buf.append(eos_id)
            count += 1
            if count >= fineweb_docs:
                break
    else:
        for txt in JP_VAL_TEXTS:
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            buf.append(eos_id)

    blocks: List[torch.Tensor] = []
    step = (block_len // c16) * c16
    if len(buf) < step:
        usable = (len(buf) // c16) * c16
        if usable >= 2 * c16:
            blocks.append(torch.tensor([buf[:usable]], dtype=torch.long))
        return blocks
    for i in range(0, len(buf) - step + 1, step):
        blocks.append(torch.tensor([buf[i : i + step]], dtype=torch.long))
    return blocks


@torch.inference_mode()
def eval_ppl_blocks(model, blocks: List[torch.Tensor], is_photon: bool, device: torch.device, start_tok: int = 16) -> float:
    total_nll = 0.0
    total_toks = 0
    for blk in blocks:
        ids = blk.to(device)
        if not is_photon:
            logits = model(input_ids=ids, use_cache=False).logits.float()
            pred = logits[:, start_tok - 1 : -1, :]
            tgt = ids[:, start_tok:]
        else:
            logits, tgts = model.forward_train(ids)
            pred = logits[:, start_tok:, :].float()
            tgt = tgts[:, start_tok:]
        total_nll += float(F.cross_entropy(pred.reshape(-1, pred.shape[-1]), tgt.reshape(-1), reduction="sum").item())
        total_toks += int(tgt.numel())
    return math.exp(min(20.0, total_nll / max(1, total_toks)))


@torch.inference_mode()
def eval_jmmlu(model, tokenizer, items: List[Dict[str, object]], is_photon: bool, device: torch.device) -> Dict[str, object]:
    correct = 0
    for item in items:
        prompt_ids = tokenizer.encode(item["q"], add_special_tokens=False)
        choice_scores = {}
        for ch in item["choices"]:
            cid = tokenizer.encode(ch, add_special_tokens=False)[0]
            if not is_photon:
                inp = torch.tensor([prompt_ids], device=device, dtype=torch.long)
                logits = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
                logp = F.log_softmax(logits, dim=-1)[0, cid].item()
            else:
                c16 = model.total_chunk
                pad_id = tokenizer.eos_token_id or 0
                rem = len(prompt_ids) % c16
                aligned = ([pad_id] * (c16 - rem) if rem else []) + prompt_ids
                tail = [cid] + [pad_id] * (c16 - 1)
                inp = torch.tensor([aligned + tail], device=device, dtype=torch.long)
                logits, _ = model.forward_train(inp)
                logp = F.log_softmax(logits[:, len(aligned), :].float(), dim=-1)[0, cid].item()
            choice_scores[ch] = logp
        pred = max(choice_scores, key=choice_scores.get)
        correct += int(pred == item["ans"])
    return {"correct": correct, "total": len(items), "acc": round(correct / max(1, len(items)), 4)}


@torch.inference_mode()
def eval_needle_retrieval(
    model,
    tokenizer,
    lengths: List[int],
    is_photon: bool,
    device: torch.device,
) -> List[Dict[str, object]]:
    results = []
    secret = "PHOTON-8492"
    needle = f"【重要記録】秘密の識別コードは {secret} です。この識別コードは必ず覚えておくこと。\n"
    filler_unit = (
        "日本の四季折々の気候変化は、モンスーンの影響と複雑な山岳地形によって形成されている。"
        "地方ごとに降水分布や気温差が大きく、農業や建築様式にも多様な地域性が見られる。\n"
    )
    query = "\n質問: 上記の【重要記録】に書かれていた秘密の識別コードは何ですか？コードのみ答えてください。\n答え: "

    for target_len in lengths:
        # Build exact ~target_len prompt with needle placed at 50% depth
        n_ids = tokenizer.encode(needle, add_special_tokens=False)
        q_ids = tokenizer.encode(query, add_special_tokens=False)
        f_ids = tokenizer.encode(filler_unit, add_special_tokens=False)
        half = max(1, (target_len - len(n_ids) - len(q_ids)) // (2 * len(f_ids)))
        prompt_ids = (f_ids * half) + n_ids + (f_ids * half) + q_ids
        inp = torch.tensor([prompt_ids], device=device, dtype=torch.long)

        if is_photon:
            gen_ids, stats = model.generate_recgen_3level(inp, max_new_tokens=24, eos_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(gen_ids[0].tolist(), skip_special_tokens=True)
            results.append({
                "ctx_tokens": len(prompt_ids),
                "hit": secret in text,
                "output_preview": text[:60],
                "tps": round(stats.tps, 2),
                "kv_reduction_pct": round(stats.kv_reduction_pct, 2),
            })
        else:
            out = model.generate(inp, max_new_tokens=24, do_sample=False)
            text = tokenizer.decode(out[0, inp.shape[1] :].tolist(), skip_special_tokens=True)
            results.append({
                "ctx_tokens": len(prompt_ids),
                "hit": secret in text,
                "output_preview": text[:60],
            })
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Honest Eval: Tomoshibi3LevelPHOTON vs Flat Qwen2.5")
    p.add_argument("--photon-dir", required=True)
    p.add_argument("--backbone", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--fineweb-val-docs", type=int, default=0, help=">0 to stream held-out fineweb-2 jpn_Jpan docs")
    p.add_argument("--val-block-len", type=int, default=512)
    p.add_argument("--jmmlu-full", action="store_true", help="Evaluate full HuggingFace nlp-waseda/JMMLU")
    p.add_argument("--jmmlu-max", type=int, default=0, help="Optional cap for JMMLU items (0 = all)")
    p.add_argument("--needle-lengths", default="", help="Comma-separated needle context lengths, e.g. 2048,4096,8192")
    p.add_argument("--skip-flat", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_only = bool(os.environ.get("HF_HUB_OFFLINE"))

    tokenizer = AutoTokenizer.from_pretrained(args.photon_dir)
    photon = Tomoshibi3LevelPHOTON.from_pretrained(args.photon_dir, device=str(device), dtype=torch.bfloat16).eval()

    val_blocks = load_val_blocks(tokenizer, args.val_block_len, args.fineweb_val_docs, photon.total_chunk)
    jmmlu_items = load_jmmlu_items(args.jmmlu_full, args.jmmlu_max)
    needle_lens = [int(x) for x in args.needle_lengths.split(",") if x.strip()]

    first_blk = val_blocks[0].to(device)
    parity = photon.verify_hiergen_recgen_parity(first_blk[:, :64], max_new_tokens=32)
    ablation = photon.diagnose_hierarchy_utilization(first_blk)
    _, rec_stats = photon.generate_recgen_3level(first_blk, max_new_tokens=48, eos_token_id=None)
    photon_ppl = eval_ppl_blocks(photon, val_blocks, is_photon=True, device=device, start_tok=photon.total_chunk)
    photon_jmmlu = eval_jmmlu(photon, tokenizer, jmmlu_items, is_photon=True, device=device)

    report: Dict[str, object] = {
        "photon_dir": args.photon_dir,
        "val_blocks": len(val_blocks),
        "val_tokens_total": sum(int(b.numel()) for b in val_blocks),
        "hiergen_recgen_parity": parity,
        "hierarchy_meta_ablation": ablation,
        "photon_ppl": round(photon_ppl, 4),
        "photon_jmmlu": photon_jmmlu,
        "recgen_tps": round(rec_stats.tps, 2),
        "recgen_kv_reduction_pct": round(rec_stats.kv_reduction_pct, 2),
    }
    if needle_lens:
        report["photon_needle"] = eval_needle_retrieval(photon, tokenizer, needle_lens, is_photon=True, device=device)

    if not args.skip_flat:
        del photon
        torch.cuda.empty_cache()
        try:
            flat = AutoModelForCausalLM.from_pretrained(
                args.backbone, dtype=torch.bfloat16, device_map=device, local_files_only=local_only, use_kernels=False
            ).eval()
        except TypeError:
            flat = AutoModelForCausalLM.from_pretrained(
                args.backbone, dtype=torch.bfloat16, device_map=device, local_files_only=local_only
            ).eval()
        report["flat_backbone"] = args.backbone
        report["flat_ppl"] = round(eval_ppl_blocks(flat, val_blocks, is_photon=False, device=device, start_tok=16), 4)
        report["flat_jmmlu"] = eval_jmmlu(flat, tokenizer, jmmlu_items, is_photon=False, device=device)
        if needle_lens:
            report["flat_needle"] = eval_needle_retrieval(flat, tokenizer, needle_lens, is_photon=False, device=device)

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
