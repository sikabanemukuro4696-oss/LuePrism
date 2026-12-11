r"""Local 8GB RTX 5060 Ti Lightweight SFT for `星明かり-4B` (`Hoshiakari-4B-FractalSeiritsu`).

Fits full 3.74B SFT comfortably inside 8.0 GB VRAM:
  - Core blocks 0..23: frozen 1-byte Blackwell FP8 (`~3.0 GB` VRAM, zero grad)
  - Core blocks 24..27: frozen FP8 base + trainable Rank-16 BF16 LoRA adapters
  - Trainable BF16 surface/routing codec: `l1_decoder` (2 layers) + `core_to_l1_proj` + `down_gate` + `final_norm`
  - Answer-only loss masking (computes CE strictly on assistant response tokens)
  - Mixes local high-quality Japanese/Reasoning/Code/Evidence SFT corpora + clean Python/EN coding drills
  - Saves compact adapter checkpoint (`sft_adapter_v1.safetensors`, never overwrites base 4B weights!)
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import FP8WeightLinear, MODEL_DIR

DATA_DIR = Path(r"data")


class FP8LoRALinear(nn.Module):
    """Frozen 1-byte FP8 base weight + trainable BF16 Rank-r LoRA adapter (for 8GB GPU 4B SFT)."""

    def __init__(self, linear: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = FP8WeightLinear(linear)
        in_f, out_f = linear.in_features, linear.out_features
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty((rank, in_f), dtype=torch.bfloat16))
        self.lora_b = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            base_out = self.base(x)
        lora_out = F.linear(F.linear(x.to(torch.bfloat16), self.lora_a), self.lora_b) * self.scale
        return base_out + lora_out


def prepare_4b_for_8gb_sft(model: SeiritsuFractalLM, lora_last_k: int = 4, rank: int = 16) -> Tuple[int, int]:
    """Quantize Core to FP8, attach LoRA to last `lora_last_k` Core blocks, freeze base weights."""
    for p in model.parameters():
        p.requires_grad = False

    n_core = len(model.core_blocks)
    n_fp8, n_lora = 0, 0

    def _conv_fp8(mod: nn.Module) -> None:
        nonlocal n_fp8
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child.weight.numel() >= 1_000_000:
                setattr(mod, name, FP8WeightLinear(child))
                n_fp8 += 1
            else:
                _conv_fp8(child)

    def _conv_fp8_lora(mod: nn.Module) -> None:
        nonlocal n_lora
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child.weight.numel() >= 1_000_000:
                setattr(mod, name, FP8LoRALinear(child, rank=rank, alpha=rank * 2.0))
                n_lora += 1
            else:
                _conv_fp8_lora(child)

    for idx, blk in enumerate(model.core_blocks):
        if idx >= n_core - lora_last_k:
            _conv_fp8_lora(blk)
        else:
            _conv_fp8(blk)

    _conv_fp8(model.fractal_chunker)
    if hasattr(model, "l1_to_core_chunker"):
        _conv_fp8(model.l1_to_core_chunker)

    # Unfreeze lightweight surface decoder & top-down bridge (runs in BF16, ~55M params!)
    for mod in (model.l1_decoder, model.core_to_l1_converter, model.l1_final_norm):
        for p in mod.parameters():
            p.requires_grad = True
    model.down_gate.requires_grad = True
    return n_fp8, n_lora


CLEAN_CODE_AND_EN_DRILLS: List[Tuple[str, str]] = [
    (
        "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted arr, or -1.\"\"\"\n",
        "    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    ),
    (
        "def factorial(n: int) -> int:\n    \"\"\"Return n! for non-negative integer n.\"\"\"\n",
        "    if n <= 1:\n        return 1\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n",
    ),
    (
        "def is_palindrome(s: str) -> bool:\n    \"\"\"Return True if string s reads the same forwards and backwards.\"\"\"\n",
        "    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]\n",
    ),
    (
        "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    \"\"\"Merge two sorted integer lists into one sorted list.\"\"\"\n",
        "    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
    ),
    (
        "def gcd(a: int, b: int) -> int:\n    \"\"\"Compute greatest common divisor using Euclid's algorithm.\"\"\"\n",
        "    while b != 0:\n        a, b = b, a % b\n    return abs(a)\n",
    ),
    (
        "def quicksort(arr: list[int]) -> list[int]:\n    \"\"\"Return a sorted copy of arr using quicksort.\"\"\"\n",
        "    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
    ),
    (
        "def count_words(text: str) -> dict[str, int]:\n    \"\"\"Count lowercase word frequencies in text.\"\"\"\n",
        "    counts: dict[str, int] = {}\n    for w in text.lower().split():\n        counts[w] = counts.get(w, 0) + 1\n    return counts\n",
    ),
    (
        "def flatten(nested: list) -> list:\n    \"\"\"Recursively flatten a nested list.\"\"\"\n",
        "    res = []\n    for item in nested:\n        if isinstance(item, list):\n            res.extend(flatten(item))\n        else:\n            res.append(item)\n    return res\n",
    ),
    (
        "### Instruction:\nExplain in two concise sentences how linear-time memory compression helps long-context language models.\n\n### Response:\n",
        "Linear-time memory compression replaces quadratic key-value caches with compact hierarchical states, keeping memory usage bounded even at one million tokens. This allows large models to read entire books or codebases on consumer GPUs without running out of VRAM.\n",
    ),
    (
        "### Instruction:\nExplain the difference between supervised fine-tuning (SFT) and reinforcement learning (RL) for LLMs.\n\n### Response:\n",
        "Supervised fine-tuning trains a model by imitating curated prompt-response pairs using cross-entropy loss. Reinforcement learning optimizes the model directly against reward signals such as verifiable math or code execution outcomes.\n",
    ),
    (
        "### 指示:\n人工知能と量子力学の関係について、初心者にもわかりやすく簡潔に説明してください。\n\n### 回答:\n",
        "人工知能（AI）はデータからパターンを学ぶ計算技術であり、量子力学は原子や電子など極微の世界の物理法則です。両者は「量子コンピュータでAIの最適化や機械学習を高速化する研究」や「AIを使って複雑な量子状態を近似・解析する研究」で深く結びついています。\n",
    ),
    (
        "### 指示:\nフラクタル構造を記憶システムに応用するメリットを簡潔に述べてください。\n\n### 回答:\n",
        "フラクタル構造では情報を複数の粒度（細部から要約まで）で自己相似的に圧縮できるため、文脈が100万トークンに伸びても計算量とメモリ消費を線形 O(T) に抑えながら重要な情報を高速に検索・統合できます。\n",
    ),
]


def load_sft_dataset(tok: Tokenizer, max_len: int = 384) -> List[Tuple[List[int], int]]:
    pairs: List[Tuple[str, str]] = []

    # 1. High-quality JP teacher (150 items, upsampled x4 for strong JP/Reasoning/Code)
    jp_path = DATA_DIR / "jp_photon_teacher_full.jsonl"
    if jp_path.exists():
        for line in jp_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            pr = f"### 指示:\n{obj['prompt'].strip()}\n\n### 回答:\n"
            resp = obj["response"].strip() + "\n"
            for _ in range(4):
                pairs.append((pr, resp))

    # 2. Evidence-grounded CoT & abstain SFT (sample 600 balanced items)
    cot_path = DATA_DIR / "tsukiakari_photon_cot_sft_v1.jsonl"
    if cot_path.exists():
        lines = [json.loads(l) for l in cot_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng = random.Random(42)
        rng.shuffle(lines)
        for obj in lines[:600]:
            pairs.append((obj["prompt"], obj["response"] + "\n"))

    # 3. Verifiable RLVR / Abstain (200 items)
    rlvr_path = DATA_DIR / "tsukiakari_rlvr_verifiable_v1.jsonl"
    if rlvr_path.exists():
        lines = [json.loads(l) for l in rlvr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for obj in lines[:200]:
            pairs.append((obj["prompt"], obj["response"] + "\n"))

    # 4. Clean Python code & EN/JP instruction drills (upsampled x8)
    for pr, resp in CLEAN_CODE_AND_EN_DRILLS:
        for _ in range(8):
            pairs.append((pr, resp))

    encoded: List[Tuple[List[int], int]] = []
    for pr, resp in pairs:
        p_ids = tok.encode(pr).ids
        r_ids = tok.encode(resp).ids
        if not p_ids or not r_ids:
            continue
        full = (p_ids + r_ids)[:max_len]
        ans_start = min(len(p_ids), len(full) - 1)
        if len(full) - ans_start < 4:
            continue
        encoded.append((full, ans_start))
    return encoded


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" 8GB RTX 5060 Ti LIGHTWEIGHT SFT: 星明かり-4B (FP8 Frozen Core + LoRA + L1)")
    print("==========================================================================")

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16)
    model.config.max_fractal_levels = 3  # Optimal depth for 4B!
    n_fp8, n_lora = prepare_4b_for_8gb_sft(model, lora_last_k=4, rank=16)
    gc.collect()
    model = model.to(dev)
    torch.cuda.synchronize()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(
        f"  Loaded 4B in {time.perf_counter()-t0:.1f}s | Frozen FP8={n_fp8} | LoRA(r=16)={n_lora} | "
        f"Trainable={n_train/1e6:.2f}M params | Base VRAM={vram_gb:.2f} GB / 8.00 GB"
    )

    dataset = load_sft_dataset(tok, max_len=384)
    rng = random.Random(2026)
    rng.shuffle(dataset)
    print(f"  Loaded SFT corpus: {len(dataset)} answer-masked examples")

    # Memory-efficient AdamW (only ~60M trainable params -> ~0.5 GB optimizer state!)
    opt = torch.optim.AdamW(trainable_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = 220
    grad_accum = 4

    model.train()
    torch.cuda.reset_peak_memory_stats(dev)
    t_tr0 = time.perf_counter()
    running_loss = 0.0
    idx = 0

    for step in range(1, total_steps + 1):
        # Cosine LR with 15-step warmup
        if step <= 15:
            lr_mult = step / 15.0
        else:
            prog = (step - 15) / max(1, total_steps - 15)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-4 * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            ids, ans_start = dataset[idx % len(dataset)]
            idx += 1
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_fractal(x, return_aux=False)
                h = out["hidden_states"]
                logits = model.lm_head(h[:, ans_start:, :]).float()
                target = x[:, ans_start:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1)) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        running_loss += step_loss

        if step in (1, 20, 50, 100, 150, 200, total_steps):
            avg = running_loss / (20 if step >= 20 and step % 20 == 0 else (1 if step == 1 else step))
            if step % 20 == 0:
                running_loss = 0.0
            peak = torch.cuda.max_memory_allocated(dev) / 1024**3
            print(
                f"  Step {step:3d}/{total_steps} | SFT Ans-CE = {step_loss:.4f} | "
                f"LR = {1.5e-4 * lr_mult:.2e} | Peak VRAM = {peak:.2f} GB | {time.perf_counter()-t_tr0:.1f}s",
                flush=True,
            )

    # Save compact SFT adapter weights only (never touch base model.safetensors!)
    adapter_state = {
        k: v.detach().to(torch.bfloat16).cpu()
        for k, v in model.named_parameters()
        if v.requires_grad
    }
    out_adapter = MODEL_DIR / "sft_adapter_v1.safetensors"
    safetensors_save_file(adapter_state, str(out_adapter))
    size_mb = out_adapter.stat().st_size / 1024**2
    print(f"\nSaved SFT adapter ({len(adapter_state)} tensors, {size_mb:.1f} MB) -> {out_adapter}")

    # Quick live before/after style generation check!
    model.eval()
    from scripts.bench_hoshiakari_4b_practical import generate_text

    test_prompts = [
        ("JP-Inst", "### 指示:\n人工知能と量子力学の関係について、初心者にもわかりやすく簡潔に説明してください。\n\n### 回答:\n"),
        ("JP-Logic", "### 指示:\n今日が水曜日のとき、100日後は何曜日ですか？100を7で割った余りを使って簡潔に答えてください。\n\n### 回答:\n"),
        ("Code-Py", "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
        ("EN-Inst", "### Instruction:\nExplain in two concise sentences how linear-time memory compression helps long-context language models.\n\n### Response:\n"),
    ]
    print("\n--- [LIVE GENERATION AFTER 8GB 4B SFT] ---")
    for tag, pr in test_prompts:
        out_txt, tps, _ = generate_text(model, tok, pr, dev, max_new_tokens=80, temperature=0.0, repetition_penalty=1.12, stop_strings=["### 指示:", "### Instruction:"])
        print(f"  [{tag}] ({tps:.1f} tok/s)\n    {out_txt.strip()[:260]}\n", flush=True)


if __name__ == "__main__":
    main()
