r"""End-to-End External Knowledge Bank Benchmark: `Hoshiakari-4B-Distill-v1` + LuePrism NVMe Bank (8GB GPU).

Tests the exact synergy between the distilled 4B weights and the NVMe External Knowledge Bank
on `data/public_knowledge_pack_v1.jsonl` (60 answerable `evidence_extract` + 50 unanswerable `abstain`):
  1. Builds a deduplicated NVMe `memmap` bank of all 146 evidence facts
     (256d neural `dsa_probe_head` + 512d IDF-weighted char-trigram FP16, IDF computed strictly from bank).
  2. Measures Retrieval Top-1 / Top-3 Target Hit on 60 answerable queries.
  3. Measures on `Hoshiakari-4B-Distill-v1` (8GB FP8):
       - Full Answer CE (`Model Alone` vs `Model + NVMe Top-1 Evidence`)
       - Verifiable Fact-Span CE (strictly on the unknown code/number/date tokens!)
  4. Measures Abstain Gate Hallucination Rate on 50 unanswerable queries vs False-Refusal on 60 answerable queries.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import quantize_core_to_fp8

DISTILL_DIR = Path(r"models/Hoshiakari-4B-Distill-v1")
PACK_PATH = Path(r"data/public_knowledge_pack_v1.jsonl")
BANK_SCRATCH = Path("banks/eval_ext_bank_4b")


def extract_question(prompt: str) -> str:
    m = re.search(r"質問:\s*(.+)", prompt)
    return m.group(1).strip() if m else prompt.strip()


def extract_clean_answer(response: str) -> str:
    m = re.search(r"<answer>(.*?)</answer>", response, flags=re.S)
    return m.group(1).strip() if m else response.strip()


def _trigrams(txt: str) -> List[str]:
    s = f" {txt.lower()} "
    return [s[i : i + 3] for i in range(max(0, len(s) - 2))]


def build_idf(docs: List[str]) -> Dict[str, float]:
    df: Counter[str] = Counter()
    for d in docs:
        for tri in set(_trigrams(d)):
            df[tri] += 1
    n = float(len(docs))
    return {tri: math.log((n + 1.0) / (c + 1.0)) + 1.0 for tri, c in df.items()}


def encode_idf_hash(texts: List[str], idf: Dict[str, float], dim: int = 512) -> np.ndarray:
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    default_w = 1.0
    for row, txt in enumerate(texts):
        for tri in _trigrams(txt):
            w = idf.get(tri, default_w)
            h = int.from_bytes(hashlib.blake2b(tri.encode("utf-8", errors="ignore"), digest_size=4).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vecs[row, idx] += sign * w
        norm = float(np.linalg.norm(vecs[row]))
        if norm > 1e-8:
            vecs[row] /= norm
    return vecs.astype(np.float16)


@torch.no_grad()
def encode_dsa_probes(model: SeiritsuFractalLM, tok: Tokenizer, texts: List[str], dev: torch.device) -> np.ndarray:
    vecs: List[np.ndarray] = []
    for txt in texts:
        ids = tok.encode(txt).ids[:96]
        if len(ids) < 4:
            ids = ids + [0] * (4 - len(ids))
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = model.forward_fractal(x, max_depth=2, return_aux=False)
            p = res["dsa_probes"].float().mean(dim=1).reshape(-1)
            p = F.normalize(p, dim=0)
        vecs.append(p.cpu().numpy().astype(np.float16))
    return np.stack(vecs, axis=0)


@torch.no_grad()
def compute_answer_and_fact_ce(
    model: SeiritsuFractalLM,
    tok: Tokenizer,
    prompt: str,
    answer: str,
    targets: List[str],
    dev: torch.device,
) -> Tuple[float, float]:
    p_ids = tok.encode(prompt).ids
    a_ids = tok.encode(answer).ids
    full = (p_ids + a_ids)[:512]
    ans_start = min(len(p_ids), len(full) - 1)
    if len(full) - ans_start < 1:
        return 10.0, 10.0
    x = torch.tensor([full], dtype=torch.long, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.forward_fractal(x, max_depth=3, return_aux=False)
        h = out["hidden_states"][:, ans_start:, :]
        logits = model.lm_head(h).float()
    target = x[:, ans_start:]
    per_tok_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    full_ce = float(per_tok_ce.mean().item())

    # Locate exact verifiable target token spans inside `a_ids`
    ans_ids_used = full[ans_start:]
    fact_ces: List[float] = []
    for t_str in targets:
        t_ids = tok.encode(t_str).ids
        if not t_ids:
            continue
        for i in range(len(ans_ids_used) - len(t_ids) + 1):
            if ans_ids_used[i : i + len(t_ids)] == t_ids:
                fact_ces.extend(per_tok_ce[i : i + len(t_ids)].tolist())
                break
    fact_ce = float(np.mean(fact_ces)) if fact_ces else full_ce
    return full_ce, fact_ce


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(DISTILL_DIR / "tokenizer.json"))

    rows = [json.loads(l) for l in PACK_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    answerable = [r for r in rows if r.get("task_type") == "evidence_extract" and not r.get("should_abstain")]
    abstain_set = [r for r in rows if r.get("should_abstain")]

    fact_set: List[str] = []
    seen = set()
    for r in rows:
        for sp in r.get("evidence_spans", []):
            sp = sp.strip()
            if sp and sp not in seen:
                seen.add(sp)
                fact_set.append(sp)

    print("==========================================================================")
    print(" 8GB RTX 5060 Ti TEST: Hoshiakari-4B-Distill-v1 + NVMe External Knowledge")
    print("==========================================================================")
    print(f"  Bank facts (deduplicated): {len(fact_set)} | Answerable={len(answerable)} | Abstain={len(abstain_set)}")

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(DISTILL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(f"  Loaded Distill-v1 in {time.perf_counter()-t0:.1f}s | VRAM = {vram_gb:.2f} GB / 8.00 GB", flush=True)

    # 1. Build NVMe memmap bank (256d neural dsa_probe + 512d IDF-weighted lexical = 768d FP16)
    BANK_SCRATCH.mkdir(parents=True, exist_ok=True)
    t_b0 = time.perf_counter()
    idf = build_idf(fact_set)
    neural_bank = encode_dsa_probes(model, tok, fact_set, dev)
    lex_bank = encode_idf_hash(fact_set, idf, dim=512)
    bank_mm_path = BANK_SCRATCH / "bank_idf_hybrid.fp16.bin"
    mm = np.memmap(str(bank_mm_path), dtype=np.float16, mode="w+", shape=(len(fact_set), 768))
    mm[:, :256] = neural_bank
    mm[:, 256:] = lex_bank
    mm.flush()
    del mm
    build_sec = time.perf_counter() - t_b0
    bank_kb = bank_mm_path.stat().st_size / 1024.0
    print(f"  Built NVMe memmap bank: {len(fact_set)} facts | {bank_kb:.1f} KB | {build_sec:.2f}s", flush=True)

    mm_r = np.memmap(str(bank_mm_path), dtype=np.float16, mode="r", shape=(len(fact_set), 768))
    n_bank_f = mm_r[:, :256].astype(np.float32)
    l_bank_f = mm_r[:, 256:].astype(np.float32)

    def retrieve(question: str, top_k: int = 3) -> Tuple[List[str], float, float]:
        t_q0 = time.perf_counter()
        qn = encode_dsa_probes(model, tok, [question], dev)[0].astype(np.float32)
        ql = encode_idf_hash([question], idf, dim=512)[0].astype(np.float32)
        lex_s = l_bank_f @ ql
        neu_s = n_bank_f @ qn
        comb = 0.85 * lex_s + 0.15 * neu_s
        idx = np.argsort(comb)[::-1][:top_k]
        ms = (time.perf_counter() - t_q0) * 1000.0
        return [fact_set[int(i)] for i in idx], float(lex_s[idx[0]]), ms

    ce_alone_list, ce_ext_list = [], []
    fact_alone_list, fact_ext_list = [], []
    hit_top1 = 0
    hit_top3 = 0
    ans_scores: List[float] = []
    lat_ms_list: List[float] = []

    for r in answerable:
        q = extract_question(r["prompt"])
        ans = extract_clean_answer(r["response"])
        targets = [str(t) for t in r.get("verifiable_target", [])]

        docs, top_lex, ms = retrieve(q, top_k=3)
        ans_scores.append(top_lex)
        lat_ms_list.append(ms)
        if targets and all(t in docs[0] for t in targets):
            hit_top1 += 1
        if targets and all(any(t in d for d in docs) for t in targets):
            hit_top3 += 1

        pr_alone = f"### 指示:\n{q}\n\n### 回答:\n"
        pr_ext = f"### 指示:\n次の参考情報をもとに簡潔に答えてください。\n参考情報: {docs[0]}\n質問: {q}\n\n### 回答:\n"

        ca, fa = compute_answer_and_fact_ce(model, tok, pr_alone, ans, targets, dev)
        ce, fe = compute_answer_and_fact_ce(model, tok, pr_ext, ans, targets, dev)
        ce_alone_list.append(ca)
        ce_ext_list.append(ce)
        fact_alone_list.append(fa)
        fact_ext_list.append(fe)

    abs_scores: List[float] = []
    for r in abstain_set:
        q = extract_question(r["prompt"])
        _, top_lex, ms = retrieve(q, top_k=3)
        abs_scores.append(top_lex)
        lat_ms_list.append(ms)

    abstain_thresh = 0.22
    abstain_correct = sum(1 for s in abs_scores if s < abstain_thresh)
    false_refusal = sum(1 for s in ans_scores if s < abstain_thresh)
    hallucination_rate = (len(abs_scores) - abstain_correct) / len(abs_scores)

    m_ca, m_ce = float(np.mean(ce_alone_list)), float(np.mean(ce_ext_list))
    m_fa, m_fe = float(np.mean(fact_alone_list)), float(np.mean(fact_ext_list))
    ce_win = sum(1 for a, b in zip(ce_alone_list, ce_ext_list) if b < a)
    fact_win = sum(1 for a, b in zip(fact_alone_list, fact_ext_list) if b < a)
    peak_vram = torch.cuda.max_memory_allocated(dev) / 1024**3

    print("\n--- [RESULTS: MODEL ALONE vs +NVMe EXTERNAL KNOWLEDGE BANK (IDF-Hybrid)] ---")
    print(f"  Retrieval Top-1 Target Hit : {hit_top1}/{len(answerable)} ({hit_top1/len(answerable)*100:.1f}%)")
    print(f"  Retrieval Top-3 Target Hit : {hit_top3}/{len(answerable)} ({hit_top3/len(answerable)*100:.1f}%)")
    print(f"  Full Ans-CE (Model Alone)  : {m_ca:.4f}")
    print(f"  Full Ans-CE (+NVMe Bank)   : {m_ce:.4f}  (delta = {m_ce - m_ca:+.4f} CE | win = {ce_win}/{len(answerable)})")
    print(f"  Fact-Span CE (Model Alone) : {m_fa:.4f}")
    print(f"  Fact-Span CE (+NVMe Bank)  : {m_fe:.4f}  (delta = {m_fe - m_fa:+.4f} CE | win = {fact_win}/{len(answerable)})")
    print(f"  Abstain Gate (th={abstain_thresh:.2f})     : {abstain_correct}/{len(abstain_set)} abstained ({abstain_correct/len(abstain_set)*100:.1f}%) | Hallucination Rate = {hallucination_rate*100:.1f}%")
    print(f"  Answerable False-Refusal   : {false_refusal}/{len(answerable)} ({false_refusal/len(answerable)*100:.1f}%)")
    print(f"  Score Margin               : answerable_min={min(ans_scores):.4f} vs abstain_max={max(abs_scores):.4f}")
    print(f"  Avg Query Latency / Peak   : {float(np.mean(lat_ms_list)):.1f} ms | Peak VRAM = {peak_vram:.2f} GB / 8.00 GB")

    rep = {
        "model": "Hoshiakari-4B-Distill-v1 + NVMe External Knowledge Bank (IDF-Hybrid)",
        "bank_facts": len(fact_set),
        "bank_kb": round(bank_kb, 1),
        "retrieval_top1": f"{hit_top1}/{len(answerable)}",
        "retrieval_top3": f"{hit_top3}/{len(answerable)}",
        "full_ans_ce_alone": round(m_ca, 4),
        "full_ans_ce_with_nvme": round(m_ce, 4),
        "full_ans_ce_delta": round(m_ce - m_ca, 4),
        "full_ans_ce_win": f"{ce_win}/{len(answerable)}",
        "fact_span_ce_alone": round(m_fa, 4),
        "fact_span_ce_with_nvme": round(m_fe, 4),
        "fact_span_ce_delta": round(m_fe - m_fa, 4),
        "fact_span_ce_win": f"{fact_win}/{len(answerable)}",
        "abstain_threshold": abstain_thresh,
        "abstain_correct": f"{abstain_correct}/{len(abstain_set)}",
        "hallucination_rate_pct": round(hallucination_rate * 100.0, 2),
        "false_refusal": f"{false_refusal}/{len(answerable)}",
        "avg_query_ms": round(float(np.mean(lat_ms_list)), 1),
        "peak_vram_gb": round(peak_vram, 2),
        "score_stats": {
            "answerable_min": round(min(ans_scores), 4),
            "answerable_mean": round(float(np.mean(ans_scores)), 4),
            "abstain_max": round(max(abs_scores), 4),
            "abstain_mean": round(float(np.mean(abs_scores)), 4),
        },
    }
    out_path = DISTILL_DIR / "eval_external_knowledge_report.json"
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
