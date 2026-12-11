"""Live Combat Benchmark: Does PHOTON Quantization + Parallel Selection + Context Compression
Preserve (or Beat!) BF16 Intelligence?

Compares 4 modes on `unsloth/Llama-3.2-3B-Instruct` (using the freshly streamed PHOTON adapter):
  [A] BF16 Baseline      (Greedy, Unquantized Reference)
  [B] Naive INT4 (RTN)   (Greedy, Symmetric group=128 — shows raw quantization brain damage)
  [C] PHOTON AWQ INT4    (Greedy, Asymmetric group=64 + baked AWQ scales)
  [D] PHOTON Full Stack  (AWQ INT4 + Zero-Copy Parallel B=8 Self-Consistency Majority Vote)

Suite (12 Reasoning Tasks + 4 Long-Context 16K Multi-Hop Tasks = 16 Total):
  1. Multi-Step Arithmetic (GSM8K-style, 4 tasks)
  2. Logical Deduction & Ordering (4 tasks)
  3. Python Code Execution Tracing (4 tasks)
  4. 16K-Token Long-Context Multi-Hop Needle Extraction (4 tasks, 6-Tier PHOTON KV)
"""

from __future__ import annotations
from pathlib import Path

import gc
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.core.parallel_think import parallel_think_best_of_n

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = str(Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


@dataclass
class Task:
    cat: str
    qid: str
    prompt: str
    expected: str
    kind: str = "number"  # "number" | "word"


REASONING_TASKS: List[Task] = [
    # --- 1. Multi-Step Arithmetic (GSM8K-style) ---
    Task(
        "Math",
        "M1",
        "A bakery makes 18 trays of croissants. Each tray holds 14 croissants. They sell 175 croissants in the morning and throw away 12 damaged ones. How many croissants are left? Solve step by step and end with `FINAL: <number>`.",
        "65",
        "number",
    ),
    Task(
        "Math",
        "M2",
        "Kenji buys 7 notebooks at 240 yen each and 4 pens at 135 yen each. He pays with a 5000 yen bill. How much change does he receive? Solve step by step and end with `FINAL: <number>`.",
        "2780",
        "number",
    ),
    Task(
        "Math",
        "M3",
        "A server processes 45 requests per second for 12 seconds, then slows down to 30 requests per second for 15 seconds. How many total requests did it process? Solve step by step and end with `FINAL: <number>`.",
        "990",
        "number",
    ),
    Task(
        "Math",
        "M4",
        "A tank has 320 liters of water. Pipe A pours in 18 liters per minute while Pipe B drains 11 liters per minute. After 20 minutes, how many liters of water are in the tank? Solve step by step and end with `FINAL: <number>`.",
        "460",
        "number",
    ),
    # --- 2. Logical Deduction & Ordering ---
    Task(
        "Logic",
        "L1",
        "Four runners finished a race: Alice, Bob, Carol, and Dave. Alice finished ahead of Bob. Dave finished behind Bob. Carol finished ahead of Alice. Who finished THIRD? Reason briefly and end with `FINAL: <name>`.",
        "bob",
        "word",
    ),
    Task(
        "Logic",
        "L2",
        "Every photon in Box X is blue. Some particles in Box Y are photons from Box X. No blue particle is heavy. Can a heavy particle be a photon from Box X? Answer YES or NO. Reason briefly and end with `FINAL: <YES or NO>`.",
        "no",
        "word",
    ),
    Task(
        "Logic",
        "L3",
        "Five boxes are stacked from bottom (1) to top (5): Red, Blue, Green, Yellow, White. Red is directly below Green. Yellow is at the very top (5). Blue is directly above White. Green is at position 4. Which box is at position 2? Reason step by step and end with `FINAL: <color>`.",
        "blue",
        "word",
    ),
    Task(
        "Logic",
        "L4",
        "If today is Wednesday, what day of the week will it be 100 days from today? Compute 100 mod 7 step by step and end with `FINAL: <weekday>`.",
        "friday",
        "word",
    ),
    # --- 3. Python Code Execution Tracing ---
    Task(
        "Code",
        "C1",
        "What does this Python code print?\n```python\nx = 3\nfor i in range(1, 6):\n    if i % 2 == 0:\n        x += i * 2\n    else:\n        x += i\nprint(x)\n```\nTrace each iteration and end with `FINAL: <number>`.",
        "24",
        "number",
    ),
    Task(
        "Code",
        "C2",
        "What does this Python code print?\n```python\narr = [2, 5, 1, 8, 3]\ns = 0\nfor i in range(len(arr)):\n    if arr[i] > 2:\n        s += arr[i] * i\nprint(s)\n```\nTrace each index carefully and end with `FINAL: <number>`.",
        "41",
        "number",
    ),
    Task(
        "Code",
        "C3",
        "What does this Python code print?\n```python\nd = {'a': 4, 'b': 7, 'c': 2}\nfor k in ['a', 'b', 'c', 'a']:\n    d[k] = d[k] * 2 - 1\nprint(d['a'] + d['b'] + d['c'])\n```\nTrace step by step and end with `FINAL: <number>`.",
        "29",
        "number",
    ),
    Task(
        "Code",
        "C4",
        "What does this Python code print?\n```python\ndef f(n):\n    if n <= 1:\n        return 1\n    return f(n - 1) + 2 * f(n - 2)\nprint(f(5))\n```\nCompute f(2), f(3), f(4), f(5) step by step and end with `FINAL: <number>`.",
        "21",
        "number",
    ),
]


def format_chat(tokenizer, user_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": "You are a precise reasoning assistant. Always end your response with `FINAL: <answer>`."},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_answer(text: str, kind: str) -> str:
    # Prefer explicit `FINAL: ...` marker
    m = re.findall(r"FINAL\s*[:：]\s*([^\n\r`*.]+)", text, flags=re.IGNORECASE)
    cand = m[-1].strip() if m else text.strip().splitlines()[-1] if text.strip() else ""
    if kind == "number":
        nums = re.findall(r"-?\d+(?:\.\d+)?", cand.replace(",", ""))
        if not nums:
            nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return nums[-1] if nums else ""
    # word
    words = re.findall(r"[A-Za-z]+", cand)
    return words[0].lower() if words else ""


def check_answer(pred: str, expected: str, kind: str) -> bool:
    if not pred:
        return False
    if kind == "number":
        try:
            return abs(float(pred) - float(expected)) < 1e-4
        except ValueError:
            return False
    return pred.lower() == expected.lower()


def select_majority_vote(texts: List[str], scores: List[float], kind: str) -> Tuple[str, str, Dict[str, int]]:
    """Self-Consistency majority vote over parallel branches, tie-broken by log-prob score."""
    votes: Counter[str] = Counter()
    best_score_for: Dict[str, float] = {}
    best_text_for: Dict[str, str] = {}
    for txt, sc in zip(texts, scores):
        ans = extract_answer(txt, kind)
        if not ans:
            continue
        votes[ans] += 1
        if ans not in best_score_for or sc > best_score_for[ans]:
            best_score_for[ans] = sc
            best_text_for[ans] = txt
    if not votes:
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        return extract_answer(texts[best_i], kind), texts[best_i], {}
    # Rank by (vote_count, best_logprob_score)
    winner = max(votes.keys(), key=lambda a: (votes[a], best_score_for[a]))
    return winner, best_text_for[winner], dict(votes)


def run_reasoning_mode(
    mode_name: str,
    quant: str,
    tokenizer,
    parallel_b: int = 1,
    adapter_dir: Optional[str] = None,
) -> Dict[str, object]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=1024,
        quant=quant,
        device="cuda",
        use_cuda_graph=(parallel_b == 1),
        adapter_dir=adapter_dir,
    )
    load_sec = time.perf_counter() - t_load
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)

    results: List[Tuple[str, str, bool, str, str]] = []
    total_toks = 0
    total_sec = 0.0
    cat_hits: Dict[str, int] = {"Math": 0, "Logic": 0, "Code": 0}
    cat_tot: Dict[str, int] = {"Math": 0, "Logic": 0, "Code": 0}

    for task in REASONING_TASKS:
        prompt_str = format_chat(tokenizer, task.prompt)
        ids = tokenizer(prompt_str, return_tensors="pt").input_ids.to("cuda")
        cat_tot[task.cat] += 1

        if parallel_b == 1:
            gen_ids_2d, step_tps = dec.generate_greedy(ids, max_new_tokens=280)
            toks = gen_ids_2d[0].tolist()
            if tokenizer.eos_token_id in toks:
                toks = toks[: toks.index(tokenizer.eos_token_id)]
            text = tokenizer.decode(toks, skip_special_tokens=True)
            pred = extract_answer(text, task.kind)
            total_toks += 279
            total_sec += 279.0 / max(1e-6, step_tps)
            vote_info = ""
        else:
            res = parallel_think_best_of_n(
                dec,
                tokenizer,
                ids,
                cache=None,
                num_branches=parallel_b,
                max_new_tokens=280,
                temperature=0.65,
                top_p=0.9,
            )
            pred, text, votes = select_majority_vote(res.all_texts, res.all_scores, task.kind)
            total_toks += res.total_tokens_generated
            total_sec += res.elapsed_sec
            vote_info = f" votes={votes}"

        ok = check_answer(pred, task.expected, task.kind)
        if ok:
            cat_hits[task.cat] += 1
        results.append((task.qid, task.cat, ok, pred, task.expected))
        mark = "OK" if ok else "XX"
        print(
            f"  [{mode_name:18s}] {task.qid} ({task.cat:5s}) [{mark}] pred={pred!r:10s} exp={task.expected!r:8s}{vote_info}",
            flush=True,
        )

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    tps = total_toks / max(1e-6, total_sec)
    del dec
    gc.collect()
    torch.cuda.empty_cache()

    hits = sum(1 for r in results if r[2])
    return {
        "mode": mode_name,
        "hits": hits,
        "total": len(results),
        "cat_hits": cat_hits,
        "cat_tot": cat_tot,
        "vram_gb": vram_gb,
        "peak_vram_gb": peak_vram,
        "tps": tps,
        "load_sec": load_sec,
    }


def run_long_context_photon_test(tokenizer) -> Dict[str, object]:
    """16K-token multi-hop extraction under PHOTON AWQ INT4 + 6-Tier PHOTON KV."""
    print("\n==========================================================================")
    print("[Long-Context 16K] PHOTON AWQ INT4 + 6-Tier PHOTON KV (4 Multi-Hop Targets)")
    print("==========================================================================")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=2048,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=ADAPTER_DIR,
    )
    adapter = PhotonKVAdapter.from_pretrained(ADAPTER_DIR, device="cuda")

    filler = (
        "Quarterly infrastructure telemetry report: cluster nodes maintained nominal thermal envelopes, "
        "storage replication latency remained below threshold across regions, and scheduled audits passed.\n"
    )
    block = filler * 45
    doc = (
        "=== ARCHIVE START ===\n"
        + block
        + "[KEY FACT 1] Project HELIOS vault code is `HELIOS-8421` and its director is Dr. Sato.\n"
        + block * 2
        + "[KEY FACT 2] The backup reactor output for Project HELIOS is 375 megawatts.\n"
        + block * 2
        + "[KEY FACT 3] Dr. Sato reassigned the secondary cipher key to `PRISM-9047`.\n"
        + block * 2
        + "[KEY FACT 4] The emergency override PIN is 6194.\n"
        + block
    )
    doc_ids = tokenizer(doc, return_tensors="pt").input_ids.to("cuda")
    ctx_len = int(doc_ids.shape[1])

    queries = [
        ("LC1", "What is the vault code for Project HELIOS? Answer concisely.", "HELIOS-8421"),
        ("LC2", "What is the backup reactor output in megawatts for Project HELIOS? Answer concisely.", "375"),
        ("LC3", "What secondary cipher key did Dr. Sato assign? Answer concisely.", "PRISM-9047"),
        ("LC4", "What is the emergency override PIN? Answer concisely.", "6194"),
    ]

    hits = 0
    tps_list = []
    kv_mb = 0.0
    for qid, q_text, expected in queries:
        full_prompt = doc + f"\n\nQuestion: {q_text}\nAnswer:"
        ids = tokenizer(full_prompt, return_tensors="pt").input_ids.to("cuda")
        cache = LuePrismPluginCache(
            chunk_size=16,
            sink_tokens=16,
            recent_tokens=128,
            restored_top_k_chunks=12,
            photon_adapter=adapter,
            int8_signatures=True,
        )
        out_ids, pre_sec, tps = dec.generate_long_photon(
            ids,
            cache=cache,
            max_new_tokens=24,
            eos_token_id=tokenizer.eos_token_id,
        )
        ans = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        ok = expected.lower() in ans.lower()
        hits += int(ok)
        tps_list.append(tps)
        kv_mb = cache.gpu_memory_bytes() / (1024 ** 2)
        mark = "OK" if ok else "XX"
        print(f"  [PHOTON 16K] {qid} [{mark}] ctx={ids.shape[1]:,} tok | dec={tps:5.1f} tok/s | KV={kv_mb:.1f} MB | out={ans[:60]!r}")

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del dec, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "ctx_len": ctx_len,
        "hits": hits,
        "total": len(queries),
        "avg_tps": sum(tps_list) / max(1, len(tps_list)),
        "kv_mb": kv_mb,
        "peak_vram_gb": peak_vram,
    }


def main() -> None:
    print("==========================================================================")
    print("  LuePrism Live Intelligence Combat: BF16 vs Naive INT4 vs PHOTON Quant")
    print(f"  Model: {MODEL_ID} (3.1 GB BF16 — fits 8GB VRAM with zero WDDM swap!)")
    print("==========================================================================")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    summaries = []
    summaries.append(run_reasoning_mode("A: BF16 Greedy", "bf16", tok, parallel_b=1))
    summaries.append(run_reasoning_mode("B: Naive INT4 RTN", "int4_rtn", tok, parallel_b=1))
    summaries.append(run_reasoning_mode("C: PHOTON AWQ INT4", "int4_awq", tok, parallel_b=1, adapter_dir=ADAPTER_DIR))
    summaries.append(
        run_reasoning_mode("D: PHOTON+Par B=8", "int4_awq", tok, parallel_b=8, adapter_dir=ADAPTER_DIR)
    )

    lc = run_long_context_photon_test(tok)

    print("\n==========================================================================")
    print("  FINAL SCOREBOARD (Reasoning 12 Tasks: Math 4 + Logic 4 + Code 4)")
    print("==========================================================================")
    print(f"{'Mode':20s} | {'Total':7s} | {'Math':5s} | {'Logic':5s} | {'Code':5s} | {'PeakVRAM':8s} | {'Speed':12s}")
    print("-" * 78)
    for s in summaries:
        ch = s["cat_hits"]
        ct = s["cat_tot"]
        print(
            f"{s['mode']:20s} | {s['hits']:2d}/{s['total']:2d}   | "
            f"{ch['Math']}/{ct['Math']}   | {ch['Logic']}/{ct['Logic']}   | {ch['Code']}/{ct['Code']}   | "
            f"{s['peak_vram_gb']:6.2f}GB | {s['tps']:7.1f} tok/s"
        )
    print("-" * 78)
    print(
        f"Long-Context (~{lc['ctx_len']:,} tok) PHOTON AWQ INT4 + 6-Tier KV: "
        f"{lc['hits']}/{lc['total']} | Avg Decode: {lc['avg_tps']:.1f} tok/s | "
        f"GPU KV: {lc['kv_mb']:.1f} MB | Peak VRAM: {lc['peak_vram_gb']:.2f} GB"
    )


if __name__ == "__main__":
    main()
