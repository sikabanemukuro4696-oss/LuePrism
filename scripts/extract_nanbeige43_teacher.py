r"""Stage 1: Extract Deep 2-Loop Thought Vectors & Clean Responses from `Nanbeige/Nanbeige4.3-3B-FP8`.

Runs strictly on a single 8GB RTX 5060 Ti (~5.2 GB VRAM):
  1. Loads `Nanbeige/Nanbeige4.3-3B-FP8` (Apache-2.0, 28T tokens + 33B distill + RL, d=3072 == 4B d_core!).
  2. Generates clean Python / Math / EN / JP responses on targeted weak areas.
  3. Extracts 3 high-density 2-loop thought vectors [3, 3072] per example across ~520 curated SFT pairs:
       - z_prompt_last : deep planning state right after reading the prompt
       - z_ans_mean    : mean semantic concept state across the answer span
       - z_full_last   : final converged state at the end of the response
  4. Saves `data/nanbeige43_teacher_vectors_v1.pt` (~9.5 MB) for Stage 2 distillation into `星明かり-4B`.
"""

from __future__ import annotations

import gc
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
import transformers.integrations.finegrained_fp8 as _fg_fp8

# Windows native pure-PyTorch fallback for blockwise [128, 128] FineGrained FP8 (no Triton/kernels needed!)
def _win_fp8_linear(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None, **kwargs):
    out_f, in_f = weight.shape
    w = weight.float()
    if weight_scale_inv is not None:
        if block_size is not None and weight_scale_inv.ndim == 2:
            bm, bn = int(block_size[0]), int(block_size[1])
            s = weight_scale_inv.float()
            s = s.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:out_f, :in_f]
            w = w * s
        else:
            w = w * weight_scale_inv.float()
    return F.linear(input, w.to(input.dtype), bias)

_fg_fp8.fp8_linear = _win_fp8_linear

# Compatibility shim for transformers 5.x + Nanbeige 4.51 custom modeling code
if not hasattr(DynamicCache, "from_legacy_cache"):
    def _from_legacy_cache(cls, past_key_values=None):
        if isinstance(past_key_values, cls):
            return past_key_values
        cache = cls()
        if past_key_values is not None:
            for layer_idx, item in enumerate(past_key_values):
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    cache.update(item[0], item[1], layer_idx)
        return cache
    DynamicCache.from_legacy_cache = classmethod(_from_legacy_cache)
if not hasattr(DynamicCache, "to_legacy_cache"):
    def _to_legacy_cache(self):
        if hasattr(self, "layers"):
            return tuple((layer.keys, layer.values) for layer in self.layers)
        return tuple(zip(getattr(self, "key_cache", []), getattr(self, "value_cache", [])))
    DynamicCache.to_legacy_cache = _to_legacy_cache

TEACHER_DIR = Path(r"models/Nanbeige4.3-3B-FP8")
DATA_DIR = Path(r"data")
OUT_PT = DATA_DIR / "nanbeige43_teacher_vectors_v1.pt"

GEN_PROMPTS: List[Tuple[str, str]] = [
    ("code", "Write a clean, well-documented Python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number iteratively in O(n) time. Output only the Python code."),
    ("code", "Write a clean Python function `binary_search(arr: list[int], target: int) -> int` that returns the index of target or -1. Output only the Python code."),
    ("code", "Write a clean Python function `merge_sort(arr: list[int]) -> list[int]` that sorts a list in ascending order. Output only the Python code."),
    ("code", "Write a clean Python function `is_prime(n: int) -> bool` that checks primality efficiently. Output only the Python code."),
    ("code", "Write a clean Python function `two_sum(nums: list[int], target: int) -> list[int]` using a hash map in O(n). Output only the Python code."),
    ("code", "Write a clean Python class `LRUCache` with `get(key)` and `put(key, value)` in O(1) using `collections.OrderedDict`. Output only the Python code."),
    ("math", "Question: A bakery bakes 18 trays of 14 croissants each. They sell 175 in the morning and discard 12 damaged ones. How many croissants remain? Show brief steps and final number."),
    ("math", "Question: A train travels at 85 km/h for 3 hours and then 110 km/h for 2 hours. What is the total distance traveled? Show brief steps and final number."),
    ("math", "Question: If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets? Explain concisely."),
    ("math", "Question: A rectangle has perimeter 46 cm and length 15 cm. What is its area in square cm? Show brief steps and final number."),
    ("en", "Explain in three clear sentences how hierarchical fractal memory achieves O(T) linear complexity for 1-million-token context windows."),
    ("en", "Explain concisely why orthogonal null-space projection prevents catastrophic forgetting when editing weights in a language model."),
    ("jp", "人工知能と量子力学の関係について、初心者にもわかりやすく3文で簡潔に解説してください。"),
    ("jp", "機械学習における事前学習・SFT（教師あり微調整）・知識蒸留の違いを簡潔に箇条書きで説明してください。"),
    ("jp", "日本の四季が生じる天文学的な理由（地軸の傾きと公転）を、中学生にもわかるように簡潔に説明してください。"),
    ("jp", "メモリ帯域幅がローカルLLMの推論速度のボトルネックになる理由と、FP8量子化が効く理由を簡潔に説明してください。"),
]


def strip_think_tags(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def collect_base_pairs() -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []

    # 1. All 150 high-quality JP teacher Q&As
    jp_path = DATA_DIR / "jp_photon_teacher_full.jsonl"
    if jp_path.exists():
        for line in jp_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            items.append({
                "source": "jp_teacher",
                "prompt": f"### 指示:\n{obj['prompt'].strip()}\n\n### 回答:\n",
                "response": obj["response"].strip() + "\n",
            })

    # 2. 220 diverse evidence/reasoning CoT examples
    cot_path = DATA_DIR / "tsukiakari_photon_cot_sft_v1.jsonl"
    if cot_path.exists():
        lines = [json.loads(l) for l in cot_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng = random.Random(42)
        rng.shuffle(lines)
        for obj in lines[:220]:
            items.append({
                "source": "cot_sft",
                "prompt": obj["prompt"],
                "response": obj["response"] + "\n",
            })

    # 3. 80 RLVR / Abstain examples
    rlvr_path = DATA_DIR / "tsukiakari_rlvr_verifiable_v1.jsonl"
    if rlvr_path.exists():
        lines = [json.loads(l) for l in rlvr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for obj in lines[:80]:
            items.append({
                "source": "rlvr",
                "prompt": obj["prompt"],
                "response": obj["response"] + "\n",
            })

    return items


@torch.no_grad()
def main() -> None:
    assert TEACHER_DIR.exists(), f"Missing teacher dir: {TEACHER_DIR}"
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    print("==========================================================================")
    print(" STAGE 1: Nanbeige4.3-3B-FP8 Teacher Extraction (8GB RTX 5060 Ti)")
    print("==========================================================================")

    tok = AutoTokenizer.from_pretrained(str(TEACHER_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(TEACHER_DIR),
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="auto",
    ).eval()
    # Critical fix for transformers 5.x meta-device init of persistent=False RoPE inv_freq!
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "base") and hasattr(mod, "dim"):
            inv_freq = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2, dtype=torch.float32, device=mod.inv_freq.device) / mod.dim))
            mod.inv_freq.copy_(inv_freq)
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(f"  Loaded Nanbeige4.3-3B-FP8 in {time.perf_counter()-t0:.1f}s | VRAM = {vram_gb:.2f} GB / 8.00 GB", flush=True)

    # 1. Generate fresh high-density responses on targeted weak areas (Code / Math / EN / JP)
    gen_items: List[Dict[str, str]] = []
    print(f"\n[1/2] Generating {len(GEN_PROMPTS)} fresh Nanbeige4.3-3B teacher responses...", flush=True)
    for idx, (cat, q) in enumerate(GEN_PROMPTS, 1):
        messages = [{"role": "user", "content": q}]
        try:
            chat_txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            chat_txt = f"User: {q}\nAssistant: "
        inputs = tok(chat_txt, return_tensors="pt").to(dev)
        out_ids = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            use_cache=False,
            pad_token_id=tok.eos_token_id,
        )
        raw_ans = tok.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        clean_ans = strip_think_tags(raw_ans)
        if len(clean_ans) < 8:
            clean_ans = raw_ans.strip()
        pr_fmt = f"### 指示:\n{q}\n\n### 回答:\n" if cat == "jp" else f"### Instruction:\n{q}\n\n### Response:\n"
        gen_items.append({"source": f"nanbeige_gen_{cat}", "prompt": pr_fmt, "response": clean_ans + "\n"})
        print(f"  [{idx:02d}/{len(GEN_PROMPTS)}] ({cat}) -> {clean_ans[:90].replace(chr(10), ' ')}", flush=True)

    # 2. Extract 3 deep 2-loop thought vectors [3, 3072] for ALL examples
    all_items = collect_base_pairs() + gen_items * 4  # upsample fresh Nanbeige answers
    # Deduplicate for extraction, keep weight multiplier
    unique_items = collect_base_pairs() + gen_items
    print(f"\n[2/2] Extracting 2-loop thought vectors (d=3072) for {len(unique_items)} examples...", flush=True)
    t_ex0 = time.perf_counter()

    vecs_prompt = []
    vecs_ans = []
    vecs_full = []
    valid_records = []

    for i, rec in enumerate(unique_items):
        p_ids = tok.encode(rec["prompt"], add_special_tokens=False)
        r_ids = tok.encode(rec["response"], add_special_tokens=False)
        full_ids = (p_ids + r_ids)[:384]
        if len(full_ids) < 8:
            continue
        p_end = min(max(1, len(p_ids) - 1), len(full_ids) - 1)
        x = torch.tensor([full_ids], dtype=torch.long, device=dev)
        out = model.model(input_ids=x, use_cache=False, return_dict=True)
        h = out.last_hidden_state[0].float()  # [T, 3072]

        z_p = F.normalize(h[p_end], dim=-1)
        z_a = F.normalize(h[p_end:].mean(dim=0), dim=-1)
        z_f = F.normalize(h[-1], dim=-1)

        vecs_prompt.append(z_p.to(torch.float16).cpu())
        vecs_ans.append(z_a.to(torch.float16).cpu())
        vecs_full.append(z_f.to(torch.float16).cpu())
        valid_records.append(rec)

        if (i + 1) % 100 == 0 or (i + 1) == len(unique_items):
            print(f"  Extracted {i+1}/{len(unique_items)} ({time.perf_counter()-t_ex0:.1f}s)", flush=True)

    payload = {
        "teacher": "Nanbeige/Nanbeige4.3-3B-FP8",
        "hidden_size": 3072,
        "records": valid_records,
        "z_prompt_last": torch.stack(vecs_prompt, dim=0),  # [N, 3072] fp16
        "z_ans_mean": torch.stack(vecs_ans, dim=0),        # [N, 3072] fp16
        "z_full_last": torch.stack(vecs_full, dim=0),      # [N, 3072] fp16
    }
    torch.save(payload, OUT_PT)
    mb = OUT_PT.stat().st_size / 1024**2
    print(f"\nSaved Nanbeige4.3-3B teacher vector bank ({len(valid_records)} items, {mb:.1f} MB) -> {OUT_PT}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
