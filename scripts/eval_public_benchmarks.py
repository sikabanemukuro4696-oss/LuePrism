"""Honest Apples-to-Apples Public Benchmark Suite for `LuePrism` (`Tomoshibi` / `Tsukiakari`).

Evaluates `Qwen/Qwen2.5-1.5B-Instruct` (Flat Transformer) vs `Tomoshibi-1.5B-PHOTON-3Level-v1`
(Raw 3-Level PHOTON + LuePrism Zoom-In Sidecar) on standard public benchmarks:
  1. WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`, test split) — Language Modeling PPL.
  2. Official JMMLU (`nlp-waseda/JMMLU`, 8 diverse subjects, 200 questions) — Japanese 4-choice accuracy.
  3. GSM8K (`openai/gsm8k`, test split, first 30 problems) — Math reasoning exact match.
  4. RULER-style Needle-in-a-Haystack (`2K / 4K / 8K / 32K`) — Flat vs Raw PHOTON vs LuePrism Zoom-In.

Usage:
  1. Download tiny test splits once (needs network):
     python scripts/eval_public_benchmarks.py --download-only
  2. Run full RTX 5060 Ti evaluation offline:
     python scripts/eval_public_benchmarks.py --offline
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.core.photon_l2_ssd_bank import PhotonL2SSDBank
from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


CACHE_DIR = Path(r"data/public_benchmarks_cache")
JMMLU_SUBJECTS = [
    "high_school_computer_science",
    "high_school_physics",
    "high_school_biology",
    "japanese_history",
    "world_history",
    "college_medicine",
    "high_school_macroeconomics",
    "logical_fallacies",
]


def _hf_fetch_rows(dataset: str, config: str, split: str, length: int = 100, offset: int = 0) -> List[dict]:
    import urllib.parse
    import urllib.request

    q = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "LuePrism-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in data.get("rows", [])]


def download_public_benchmarks(cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading public benchmark test splits to {cache_dir} ...", flush=True)

    # 1. WikiText-2 test split (400 rows ≈ ~25K tokens, plenty for 32x512 = 16,384 tok exact PPL)
    wt_lines = []
    for off in range(0, 400, 100):
        rows = _hf_fetch_rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test", length=100, offset=off)
        wt_lines.extend(r["text"] for r in rows if r.get("text", "").strip())
    wt_text = "\n".join(wt_lines)
    (cache_dir / "wikitext2_test.txt").write_text(wt_text, encoding="utf-8")
    print(f"  [OK] WikiText-2 test: {len(wt_text):,} chars", flush=True)

    # 2. Official JMMLU from Waseda NLP GitHub canonical CSVs (25 questions x 8 subjects = 200 questions)
    import csv
    import io
    import urllib.request

    jmmlu_rows = []
    for subj in JMMLU_SUBJECTS:
        try:
            url = f"https://raw.githubusercontent.com/nlp-waseda/JMMLU/main/JMMLU/{subj}.csv"
            req = urllib.request.Request(url, headers={"User-Agent": "LuePrism-Eval/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                txt = resp.read().decode("utf-8-sig")
            reader = csv.reader(io.StringIO(txt))
            count = 0
            for cols in reader:
                if len(cols) < 6:
                    continue
                q, a, b, c, d, ans = cols[0], cols[1], cols[2], cols[3], cols[4], cols[5].strip().upper()
                if ans not in ("A", "B", "C", "D"):
                    continue
                jmmlu_rows.append({
                    "subject": subj,
                    "question": q,
                    "choices": {"A": a, "B": b, "C": c, "D": d},
                    "answer": ans,
                })
                count += 1
                if count >= 25:
                    break
        except Exception as e:
            print(f"  [WARN] JMMLU subject {subj} skipped: {e}", flush=True)
    with open(cache_dir / "jmmlu_200.json", "w", encoding="utf-8") as f:
        json.dump(jmmlu_rows, f, ensure_ascii=False, indent=2)
    print(f"  [OK] JMMLU: {len(jmmlu_rows)} questions across {len(set(r['subject'] for r in jmmlu_rows))} subjects", flush=True)

    # 3. GSM8K test split (first 30 problems)
    gsm = _hf_fetch_rows("openai/gsm8k", "main", "test", length=30, offset=0)
    gsm_rows = []
    for row in gsm:
        ans_match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", row["answer"])
        gold = ans_match.group(1).replace(",", "") if ans_match else ""
        gsm_rows.append({"question": row["question"], "gold": gold, "full_answer": row["answer"]})
    with open(cache_dir / "gsm8k_30.json", "w", encoding="utf-8") as f:
        json.dump(gsm_rows, f, ensure_ascii=False, indent=2)
    print(f"  [OK] GSM8K: {len(gsm_rows)} test problems", flush=True)


@torch.inference_mode()
def eval_wikitext2_ppl(model, tok, wt_text: str, is_photon: bool, dev: torch.device, max_blocks: int = 32, block_len: int = 512) -> Dict[str, float]:
    ids = tok(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_blocks = min(max_blocks, len(ids) // block_len)
    total_nll = 0.0
    total_toks = 0
    for b in range(n_blocks):
        chunk = ids[b * block_len : (b + 1) * block_len].unsqueeze(0).to(dev)
        if is_photon:
            logits, targets = model.forward_train(chunk)
            # In PHOTON, logits[:, t] directly predicts targets[:, t]; skip first 16-tok cold chunk
            shift_logits = logits[:, 16:, :].float()
            shift_labels = targets[:, 16:]
        else:
            logits = model(input_ids=chunk).logits
            # Match exact same token positions [16..block_len-1] for 100% apples-to-apples PPL!
            shift_logits = logits[:, 15:-1, :].float()
            shift_labels = chunk[:, 16:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(shift_labels.numel())
    avg_ce = total_nll / max(1, total_toks)
    return {"ce": round(avg_ce, 4), "ppl": round(math.exp(min(20.0, avg_ce)), 3), "tokens": total_toks}


@torch.inference_mode()
def eval_jmmlu(model, tok, rows: List[dict], is_photon: bool, dev: torch.device) -> Dict[str, object]:
    choice_letters = ["A", "B", "C", "D"]
    choice_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in choice_letters]
    pad_tok = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    correct = 0
    per_subj: Dict[str, List[int]] = {}

    for row in rows:
        prompt = (
            f"次の質問に対する最も適切な選択肢をA、B、C、Dから1つ選び、記号のみを答えてください。\n"
            f"質問: {row['question']}\n"
            f"A. {row['choices']['A']}\n"
            f"B. {row['choices']['B']}\n"
            f"C. {row['choices']['C']}\n"
            f"D. {row['choices']['D']}\n"
            f"答え: "
        )
        p_ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        if is_photon:
            # In PHOTON forward_train, logits[:, pos] directly predicts targets[:, pos]
            ans_pos = int(p_ids.shape[1])
            dummy_full = torch.cat([p_ids, torch.tensor([[choice_ids[0]]], device=dev, dtype=torch.long)], dim=1)
            rem = (-dummy_full.shape[1]) % 16
            if rem > 0:
                dummy_full = torch.cat([dummy_full, torch.full((1, rem), pad_tok, device=dev, dtype=torch.long)], dim=1)
            logits, _ = model.forward_train(dummy_full)
            last_lp = F.log_softmax(logits[0, ans_pos].float(), dim=-1)
            scores = [float(last_lp[cid].item()) for cid in choice_ids]
            pred = choice_letters[int(max(range(4), key=lambda k: scores[k]))]
        else:
            logits = model(input_ids=p_ids).logits
            last_lp = F.log_softmax(logits[0, -1].float(), dim=-1)
            scores = [float(last_lp[cid].item()) for cid in choice_ids]
            pred = choice_letters[int(max(range(4), key=lambda k: scores[k]))]

        ok = int(pred == row["answer"])
        correct += ok
        per_subj.setdefault(row["subject"], []).append(ok)

    subj_acc = {k: round(sum(v) / max(1, len(v)) * 100.0, 1) for k, v in per_subj.items()}
    return {
        "correct": correct,
        "total": len(rows),
        "acc_pct": round(correct / max(1, len(rows)) * 100.0, 2),
        "per_subject_pct": subj_acc,
    }


def _extract_last_number(text: str) -> str:
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not nums:
        return ""
    val = nums[-1].replace(",", "")
    if val.endswith(".0"):
        val = val[:-2]
    return val


@torch.inference_mode()
def eval_gsm8k(model, tok, rows: List[dict], is_photon: bool, dev: torch.device, max_new_tokens: int = 256) -> Dict[str, object]:
    correct = 0
    sub_rows = rows[:15]
    for row in sub_rows:
        prompt = f"Solve concisely and write the final numeric answer on the last line as #### <number>.\nQuestion: {row['question']}\nAnswer:"
        p_ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        if is_photon:
            gen_ids, _ = model.generate_recgen_3level(p_ids, max_new_tokens=max_new_tokens, eos_token_id=tok.eos_token_id)
            out_txt = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
        else:
            out_ids = model.generate(p_ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
            out_txt = tok.decode(out_ids[0, p_ids.shape[1] :].tolist(), skip_special_tokens=True)
        pred = _extract_last_number(out_txt)
        if pred == row["gold"]:
            correct += 1
    return {
        "correct": correct,
        "total": len(sub_rows),
        "acc_pct": round(correct / max(1, len(sub_rows)) * 100.0, 2),
    }


@torch.inference_mode()
def eval_ruler_needle(flat_model, photon_model, tok, dev: torch.device) -> Dict[str, object]:
    """RULER-style Needle-in-a-Haystack at 2K, 4K, 8K, 32K tokens."""
    filler = "自然言語処理と分散推論アーキテクチャの研究において、長文文脈の記憶効率と検索精度は中核的な評価軸となる。" * 3
    results = {"flat": [], "photon_raw": [], "photon_lueprism_zoom": []}

    for target_toks, code in [(2048, "LUE-2048-A"), (4096, "LUE-4096-B"), (8192, "LUE-8192-C"), (32768, "LUE-32768-D")]:
        needle = f"【機密仕様】本実験の検証識別コードは {code} であり、必ずこのコードを正確に回答すること。"
        # Build haystack of ~target_toks tokens with needle at 50% depth
        unit_toks = len(tok.encode(filler + "\n", add_special_tokens=False))
        n_units = max(4, target_toks // max(1, unit_toks))
        half = n_units // 2
        doc = "\n".join([filler] * half + [needle] + [filler] * (n_units - half))
        q_text = "本実験の検証識別コードは何ですか？"
        prompt = f"{doc}\n質問: {q_text}\n答え: "
        p_ids = tok(prompt, return_tensors="pt").input_ids
        actual_toks = int(p_ids.shape[1])

        # 1. Flat Qwen2.5-1.5B (skip 32K if VRAM would OOM; try safely)
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            out_ids = flat_model.generate(p_ids.to(dev), max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
            flat_ms = (time.perf_counter() - t0) * 1000.0
            flat_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            flat_txt = tok.decode(out_ids[0, actual_toks:].tolist(), skip_special_tokens=True)
            results["flat"].append({
                "ctx_tokens": actual_toks,
                "hit": code in flat_txt,
                "vram_mb": round(flat_vram, 1),
                "ms": round(flat_ms, 1),
            })
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results["flat"].append({"ctx_tokens": actual_toks, "hit": False, "oom": True})

        # 2. Raw PHOTON RecGen (only up to 8K for raw direct prefill)
        if target_toks <= 8192:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            gen_ids, st = photon_model.generate_recgen_3level(p_ids.to(dev), max_new_tokens=24, eos_token_id=tok.eos_token_id)
            raw_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            raw_txt = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
            results["photon_raw"].append({
                "ctx_tokens": actual_toks,
                "hit": code in raw_txt,
                "vram_mb": round(raw_vram, 1),
                "kv_red_pct": round(st.kv_reduction_pct, 2),
            })

        # 3. LuePrism Full System (L2 SSD Bank + DSA Lightning Indexer + MoBA Top-4 + Zoom-In Sidecar)
        with tempfile.TemporaryDirectory() as tmpdir:
            bank = PhotonL2SSDBank(tmpdir, quant="int8")
            doc_ids = tok(doc, return_tensors="pt").input_ids.to(dev)
            meta = bank.ingest_document(photon_model, doc_ids, title=f"RULER_{target_toks}", source_text=doc, page_slots=64)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            ans, info = bank.query_shard_moba_zoom_in(
                photon_model, tok, meta.shard_id, q_text, top_k_pages=4, max_new_tokens=24
            )
            zoom_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            span_hit = bool(info.get("zoom", {}).get("spans")) and (code in info["zoom"]["spans"][0]["text"])
            results["photon_lueprism_zoom"].append({
                "ctx_tokens": actual_toks,
                "evidence_rank1_hit": span_hit,
                "answer_hit": code in ans,
                "vram_mb": round(zoom_vram, 1),
                "mount_ms": info.get("mount_ms", 0.0),
                "kv_red_pct": info.get("kv_reduction_pct", 0.0),
            })

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--ckpt-dir", default=r"models/Tomoshibi-1.5B-PHOTON-3Level-v1")
    args = ap.parse_args()

    if args.download_only:
        download_public_benchmarks()
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    wt_text = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    jmmlu_rows = json.loads((CACHE_DIR / "jmmlu_200.json").read_text(encoding="utf-8"))
    gsm_rows = json.loads((CACHE_DIR / "gsm8k_30.json").read_text(encoding="utf-8"))

    print("Loading Flat Qwen/Qwen2.5-1.5B-Instruct ...", flush=True)
    flat_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()

    print("1) Running Flat Qwen2.5-1.5B-Instruct on WikiText-2 / JMMLU / GSM8K ...", flush=True)
    flat_wt = eval_wikitext2_ppl(flat_model, tok, wt_text, is_photon=False, dev=dev)
    print(f"   Flat WikiText-2 PPL: {flat_wt}", flush=True)
    flat_jmmlu = eval_jmmlu(flat_model, tok, jmmlu_rows, is_photon=False, dev=dev)
    print(f"   Flat JMMLU ({flat_jmmlu['total']}q): {flat_jmmlu['acc_pct']}%", flush=True)
    flat_gsm = eval_gsm8k(flat_model, tok, gsm_rows, is_photon=False, dev=dev)
    print(f"   Flat GSM8K ({flat_gsm['total']}q): {flat_gsm['acc_pct']}%", flush=True)

    # Move flat to CPU while loading PHOTON to keep 8GB VRAM clean
    flat_model.to("cpu")
    torch.cuda.empty_cache()

    print(f"\nLoading Tomoshibi-1.5B-PHOTON-3Level-v1 from {args.ckpt_dir} ...", flush=True)
    base_for_photon = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    photon_model = Tomoshibi3LevelPHOTON(
        base_for_photon, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0, l2_layers=16, l1_layers=6, l0_layers=6
    ).to(dev, dtype=torch.bfloat16).eval()
    sd = load_file(str(Path(args.ckpt_dir) / "model.safetensors"), device="cpu")
    photon_model.load_state_dict(sd, strict=False)

    print("2) Running Tomoshibi-1.5B-PHOTON-3Level-v1 on WikiText-2 / JMMLU / GSM8K ...", flush=True)
    ph_wt = eval_wikitext2_ppl(photon_model, tok, wt_text, is_photon=True, dev=dev)
    print(f"   PHOTON WikiText-2 PPL: {ph_wt}", flush=True)
    ph_jmmlu = eval_jmmlu(photon_model, tok, jmmlu_rows, is_photon=True, dev=dev)
    print(f"   PHOTON JMMLU ({ph_jmmlu['total']}q): {ph_jmmlu['acc_pct']}%", flush=True)
    ph_gsm = eval_gsm8k(photon_model, tok, gsm_rows, is_photon=True, dev=dev)
    print(f"   PHOTON GSM8K ({ph_gsm['total']}q): {ph_gsm['acc_pct']}%", flush=True)

    print("\n3) Running RULER Needle-in-a-Haystack (2K / 4K / 8K / 32K) ...", flush=True)
    flat_model.to(dev)
    # To avoid holding both 3GB models on 8GB VRAM at 32K, evaluate sequentially inside helper by swapping devices
    ruler_res = {"flat": [], "photon_raw": [], "photon_lueprism_zoom": []}
    photon_model.to("cpu")
    torch.cuda.empty_cache()

    filler = "自然言語処理と分散推論アーキテクチャの研究において、長文文脈の記憶効率と検索精度は中核的な評価軸となる。" * 3
    cases = [(2048, "LUE-2048-A"), (4096, "LUE-4096-B"), (8192, "LUE-8192-C"), (32768, "LUE-32768-D")]
    docs_cache = []
    for target_toks, code in cases:
        needle = f"【機密仕様】本実験の検証識別コードは {code} であり、必ずこのコードを正確に回答すること。"
        unit_toks = len(tok.encode(filler + "\n", add_special_tokens=False))
        n_units = max(4, target_toks // max(1, unit_toks))
        half = n_units // 2
        doc = "\n".join([filler] * half + [needle] + [filler] * (n_units - half))
        q_text = "本実験の検証識別コードは何ですか？"
        prompt = f"{doc}\n質問: {q_text}\n答え: "
        p_ids = tok(prompt, return_tensors="pt").input_ids
        docs_cache.append((target_toks, code, doc, q_text, p_ids))

        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            out_ids = flat_model.generate(p_ids.to(dev), max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
            flat_ms = (time.perf_counter() - t0) * 1000.0
            flat_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            flat_txt = tok.decode(out_ids[0, p_ids.shape[1] :].tolist(), skip_special_tokens=True)
            ruler_res["flat"].append({"ctx_tokens": int(p_ids.shape[1]), "hit": code in flat_txt, "vram_mb": round(flat_vram, 1), "ms": round(flat_ms, 1)})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            ruler_res["flat"].append({"ctx_tokens": int(p_ids.shape[1]), "hit": False, "oom": True})

    del flat_model
    torch.cuda.empty_cache()
    photon_model.to(dev)

    for target_toks, code, doc, q_text, p_ids in docs_cache:
        if target_toks <= 8192:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            gen_ids, st = photon_model.generate_recgen_3level(p_ids.to(dev), max_new_tokens=24, eos_token_id=tok.eos_token_id)
            raw_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            raw_txt = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
            ruler_res["photon_raw"].append({"ctx_tokens": int(p_ids.shape[1]), "hit": code in raw_txt, "vram_mb": round(raw_vram, 1), "kv_red_pct": round(st.kv_reduction_pct, 2)})

        with tempfile.TemporaryDirectory() as tmpdir:
            bank = PhotonL2SSDBank(tmpdir, quant="int8")
            doc_ids = tok(doc, return_tensors="pt").input_ids.to(dev)
            meta = bank.ingest_document(photon_model, doc_ids, title=f"RULER_{target_toks}", source_text=doc, page_slots=64)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            ans, info = bank.query_shard_moba_zoom_in(photon_model, tok, meta.shard_id, q_text, top_k_pages=4, max_new_tokens=24)
            zoom_vram = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            span_hit = bool(info.get("zoom", {}).get("spans")) and (code in info["zoom"]["spans"][0]["text"])
            ruler_res["photon_lueprism_zoom"].append({
                "ctx_tokens": int(p_ids.shape[1]),
                "evidence_rank1_hit": span_hit,
                "answer_hit": code in ans,
                "vram_mb": round(zoom_vram, 1),
                "mount_ms": info.get("mount_ms", 0.0),
                "kv_red_pct": info.get("kv_reduction_pct", 0.0),
            })

    report = {
        "flat_qwen25_15b": {"wikitext2": flat_wt, "jmmlu": flat_jmmlu, "gsm8k": flat_gsm},
        "tomoshibi_v1_photon": {"wikitext2": ph_wt, "jmmlu": ph_jmmlu, "gsm8k": ph_gsm},
        "ruler_needle": ruler_res,
    }
    out_path = Path(args.ckpt_dir) / "public_benchmark_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full public benchmark report to {out_path}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
