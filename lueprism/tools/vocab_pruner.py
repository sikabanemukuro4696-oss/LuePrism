"""BPE-Safe Vocabulary Pruner for Local AI (Tsukiakari / Hoshiakari / Qwen2.5 & Qwen3).

Prunes Qwen's 151,936-token vocabulary down to a compact, Tensor-Core-aligned
JP + EN + Code + Math vocabulary (e.g., 49,152 or 65,536 tokens) while preserving:
  1. 100% of all 256 single-byte BPE base tokens -> 100.00% lossless UTF-8 roundtrip!
  2. 100% of all special/chat/control tokens (`<|im_start|>`, `<|im_end|>`, etc.)
  3. 100% of BPE merge closure (if a merged token `A+B` is kept, both `A` and `B` are
     recursively kept so the BPE tokenizer graph remains strictly valid!)
  4. Exact `keep_ids` (`new_id -> old_id`) mapping so:
       - Existing `Qwen2.5` / `月明かり` weights slice directly: `embed[keep_ids]`, `lm_head[keep_ids]`
       - `Qwen3-14B` teacher logits map directly for Top-K Sparse KD into `星明かり`!
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from tokenizers import Tokenizer


# Byte-level BPE unicode-to-byte inverse table (GPT-2 / Qwen standard)
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))


_BYTE_TO_UNI = _bytes_to_unicode()
_UNI_TO_BYTE = {v: k for k, v in _BYTE_TO_UNI.items()}


def decode_bpe_token_bytes(tok_str: str) -> Optional[bytes]:
    """Decode a GPT-2/Qwen byte-level BPE token string into raw UTF-8 bytes."""
    try:
        return bytes(_UNI_TO_BYTE[ch] for ch in tok_str)
    except KeyError:
        return None


def classify_token_script(tok_str: str) -> str:
    """Classify a BPE token into JP / ASCII_CODE / EN / CJK_ONLY / OTHER_SCRIPT / BYTE_FRAGMENT."""
    raw = decode_bpe_token_bytes(tok_str)
    if raw is None:
        return "SPECIAL"
    if len(raw) == 1:
        return "BASE_BYTE"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "BYTE_FRAGMENT"

    has_kana = any(("\u3040" <= c <= "\u30ff") or ("\u31f0" <= c <= "\u31ff") or ("\uff65" <= c <= "\uff9f") for c in text)
    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in text)
    has_jp_punct = any(("\u3000" <= c <= "\u303f") or ("\uff01" <= c <= "\uff60") for c in text)
    all_ascii = all(ord(c) < 128 for c in text)

    if has_kana or has_jp_punct:
        return "JP_KANA_OR_PUNCT"
    if all_ascii:
        if any(c in "{}[]()=+-*/<>:;.,_#@$%&|^~`\\\"'!\n\t" for c in text) or any(c.isdigit() for c in text):
            return "ASCII_CODE_MATH"
        return "ASCII_EN"
    if has_cjk:
        return "CJK_HANZI"
    # Cyrillic, Arabic, Thai, Korean, Devanagari, Greek, Emoji, etc.
    if any("\u0370" <= c <= "\u03ff" for c in text):
        return "GREEK_MATH"
    return "OTHER_SCRIPT"


def analyze_tokenizer_composition(tokenizer_json_path: str) -> Dict[str, int]:
    """Audit how Qwen's 151,936 tokens break down by script/language."""
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    vocab: Dict[str, int] = data["model"]["vocab"]
    counts = Counter()
    for tok_str in vocab:
        counts[classify_token_script(tok_str)] += 1
    counts["ADDED_SPECIAL"] = len(data.get("added_tokens", []))
    counts["TOTAL_VOCAB_ENTRIES"] = len(vocab) + len(data.get("added_tokens", []))
    return dict(counts)


def build_pruned_bpe_tokenizer(
    tokenizer_json_path: str,
    corpus_texts: Dict[str, List[str]],
    target_vocab_size: int = 49152,
    out_dir: Optional[str] = None,
) -> Dict:
    """Prune a byte-level BPE `tokenizer.json` to `target_vocab_size` with 100% BPE merge closure.

    Args:
        tokenizer_json_path: Path to original `tokenizer.json` (e.g. Qwen2.5 / Qwen3).
        corpus_texts: Dict mapping domain name (`jp`, `en`, `code`, `math`) -> list of text strings.
        target_vocab_size: Desired final vocabulary size (Tensor-Core friendly multiple of 256).
        out_dir: If given, writes pruned `tokenizer.json` and `vocab_remap.json`.
    """
    t0 = time.perf_counter()
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    orig_vocab: Dict[str, int] = raw_data["model"]["vocab"]
    id_to_tok: Dict[int, str] = {v: k for k, v in orig_vocab.items()}
    orig_merges_raw = raw_data["model"]["merges"]
    added_tokens = raw_data.get("added_tokens", [])

    # Normalize merges to (a, b) pairs (handles both "a b" strings and ["a", "b"] lists)
    orig_merges: List[Tuple[str, str]] = []
    merged_to_parents: Dict[str, Tuple[str, str]] = {}
    for m in orig_merges_raw:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        orig_merges.append((a, b))
        merged = a + b
        if merged not in merged_to_parents:
            merged_to_parents[merged] = (a, b)

    # 1. Count real token frequencies across all user domains using the original tokenizer
    orig_tok = Tokenizer.from_file(tokenizer_json_path)
    domain_freq: Dict[str, Counter] = {}
    weighted_scores: Counter = Counter()

    # Balanced weights so JP, EN, Code, and Math all stay razor-sharp
    domain_weights = {"jp": 4.0, "code": 3.0, "math": 2.5, "en": 1.5}
    for dom, texts in corpus_texts.items():
        c = Counter()
        w = domain_weights.get(dom, 1.0)
        for txt in texts:
            enc = orig_tok.encode(txt)
            c.update(enc.ids)
        domain_freq[dom] = c
        total_dom = max(1, sum(c.values()))
        # Normalized frequency score + log bonus so every domain contributes fairly
        for tid, cnt in c.items():
            weighted_scores[tid] += w * (1e6 * cnt / total_dom) + w * (1.0 + cnt) ** 0.35

    # 2. Mandatory protected tokens (100% lossless UTF-8 + special tokens + core ASCII/Kana)
    protected: Set[str] = set()
    for tok_str, tid in orig_vocab.items():
        cls = classify_token_script(tok_str)
        if cls == "BASE_BYTE":
            protected.add(tok_str)
        elif cls == "JP_KANA_OR_PUNCT" and len(tok_str) <= 6:
            # Keep compact Hiragana/Katakana/JP punctuation unconditionally
            protected.add(tok_str)
        elif cls == "ASCII_CODE_MATH" and len(tok_str) <= 3:
            # Keep short operators, digits, brackets, indentation unconditionally
            protected.add(tok_str)

    # Add small intrinsic prior for JP/ASCII/Greek-Math so unseen common words aren't dropped
    # while strongly deprioritizing non-JP/EN scripts (Arabic/Thai/Cyrillic/rare Chinese-only)
    for tok_str, tid in orig_vocab.items():
        cls = classify_token_script(tok_str)
        if cls == "JP_KANA_OR_PUNCT":
            weighted_scores[tid] += 15.0
        elif cls == "ASCII_CODE_MATH":
            weighted_scores[tid] += 12.0
        elif cls == "ASCII_EN":
            # Earlier BPE IDs in Qwen are higher-frequency general English subwords
            weighted_scores[tid] += max(0.0, 10.0 * (1.0 - tid / 151936.0))
        elif cls == "GREEK_MATH":
            weighted_scores[tid] += 6.0
        elif cls == "CJK_HANZI":
            # Keep CJK characters that appear in JP corpus or are compact 1-char Kanji
            raw = decode_bpe_token_bytes(tok_str)
            if raw and len(raw) == 3 and tid in domain_freq.get("jp", {}):
                weighted_scores[tid] += 20.0
            elif raw and len(raw) == 3:
                weighted_scores[tid] += 2.0  # single Kanji moderate prior; multi-char CN idioms get 0!

    # 3. Closure helper: adding `tok` also adds its BPE merge ancestors (a, b)
    def _closure(tok: str, kept: Set[str]) -> List[str]:
        needed: List[str] = []
        stack = [tok]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in kept or cur in seen:
                continue
            seen.add(cur)
            needed.append(cur)
            if cur in merged_to_parents:
                a, b = merged_to_parents[cur]
                if a not in kept:
                    stack.append(a)
                if b not in kept:
                    stack.append(b)
        return needed

    n_added = len(added_tokens)
    budget_base = max(512, target_vocab_size - n_added)

    kept_set: Set[str] = set()
    # First add all protected tokens with closure
    for tok in sorted(protected, key=lambda t: orig_vocab[t]):
        for req in _closure(tok, kept_set):
            kept_set.add(req)

    # Greedily add highest-scoring tokens (with BPE merge closure) until budget is reached
    ranked_ids = sorted(orig_vocab.values(), key=lambda tid: (-weighted_scores.get(tid, 0.0), tid))
    for tid in ranked_ids:
        if len(kept_set) >= budget_base:
            break
        tok = id_to_tok[tid]
        if tok in kept_set:
            continue
        reqs = _closure(tok, kept_set)
        if len(kept_set) + len(reqs) <= budget_base:
            kept_set.update(reqs)

    # 4. Build contiguous new vocab preserving original relative order + exact valid merges
    kept_sorted_old_ids = sorted(orig_vocab[t] for t in kept_set)
    new_vocab: Dict[str, int] = {}
    keep_ids: List[int] = []  # new_id -> old_id
    for new_id, old_id in enumerate(kept_sorted_old_ids):
        tok = id_to_tok[old_id]
        new_vocab[tok] = new_id
        keep_ids.append(old_id)

    # Remap added special tokens contiguously right after base vocab
    new_added = []
    for item in added_tokens:
        new_item = dict(item)
        old_id = item["id"]
        new_id = len(keep_ids)
        new_item["id"] = new_id
        keep_ids.append(old_id)
        new_added.append(new_item)

    # Keep ONLY merges where a, b, and a+b are all in `new_vocab` (exact BPE validity!)
    new_merges = []
    use_list_format = isinstance(orig_merges_raw[0], list) if orig_merges_raw else False
    for a, b in orig_merges:
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append([a, b] if use_list_format else f"{a} {b}")

    pruned_data = dict(raw_data)
    pruned_data["model"] = dict(raw_data["model"])
    pruned_data["model"]["vocab"] = new_vocab
    pruned_data["model"]["merges"] = new_merges
    pruned_data["added_tokens"] = new_added

    pruned_json_str = json.dumps(pruned_data, ensure_ascii=False)
    pruned_tok = Tokenizer.from_str(pruned_json_str)

    # 5. Evaluate fertility (tokens/original_tokens) & 100% lossless roundtrip across all domains!
    eval_stats: Dict[str, Dict[str, float]] = {}
    roundtrip_ok = True
    for dom, texts in corpus_texts.items():
        sample = texts[:50]
        orig_n = 0
        pruned_n = 0
        for txt in sample:
            o_ids = orig_tok.encode(txt).ids
            p_ids = pruned_tok.encode(txt).ids
            orig_n += len(o_ids)
            pruned_n += len(p_ids)
            if pruned_tok.decode(p_ids) != orig_tok.decode(o_ids):
                roundtrip_ok = False
        eval_stats[dom] = {
            "orig_tokens": orig_n,
            "pruned_tokens": pruned_n,
            "fertility_delta_pct": 100.0 * (pruned_n - orig_n) / max(1, orig_n),
        }

    # Verify arbitrary multilingual UTF-8 fallback (even pruned scripts stay 100% lossless via bytes!)
    edge_text = "星明かり 2Mコンテキスト 🚀 ∑αβγ Привет مرحبا 한국어"
    assert pruned_tok.decode(pruned_tok.encode(edge_text).ids) == edge_text, "UTF-8 byte fallback broken!"

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
            f.write(pruned_json_str)
        with open(os.path.join(out_dir, "vocab_remap.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "orig_vocab_size": len(orig_vocab) + len(added_tokens),
                    "pruned_vocab_size": len(keep_ids),
                    "reduction_pct": 100.0 * (1.0 - len(keep_ids) / (len(orig_vocab) + len(added_tokens))),
                    "keep_ids": keep_ids,
                    "eval_stats": eval_stats,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    return {
        "orig_vocab_size": len(orig_vocab) + len(added_tokens),
        "pruned_vocab_size": len(keep_ids),
        "reduction_pct": 100.0 * (1.0 - len(keep_ids) / (len(orig_vocab) + len(added_tokens))),
        "kept_merges": len(new_merges),
        "roundtrip_100pct_lossless": roundtrip_ok,
        "eval_stats": eval_stats,
        "elapsed_sec": time.perf_counter() - t0,
    }
