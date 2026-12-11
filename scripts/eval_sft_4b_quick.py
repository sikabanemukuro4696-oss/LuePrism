r"""Quick Quantitative Before/After Benchmark for `星明かり-4B + sft_adapter_v1.safetensors`."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import CACHE_DIR, MODEL_DIR, eval_jmmlu_200, eval_wikitext2
from scripts.sft_hoshiakari_4b_8gb import prepare_4b_for_8gb_sft


@torch.no_grad()
def eval_gsm8k_gold_ce(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device) -> float:
    items = json.loads((CACHE_DIR / "gsm8k_30.json").read_text(encoding="utf-8"))
    ce_sum, tok_sum = 0.0, 0
    for item in items:
        prompt = f"Question: {item['question']}\nAnswer: "
        full_ids = tok.encode(prompt + item["full_answer"]).ids[:256]
        p_len = min(len(tok.encode(prompt).ids), len(full_ids) - 1)
        x = torch.tensor([full_ids], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"]
            logits = model.lm_head(h).float()
        ce_sum += float(F.cross_entropy(logits[0, p_len:, :], x[0, p_len:], reduction="sum").item())
        tok_sum += max(1, len(full_ids) - p_len)
    return round(ce_sum / max(1, tok_sum), 4)


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    prepare_4b_for_8gb_sft(model, lora_last_k=4, rank=16)

    # Load SFT adapter weights
    adapter_path = MODEL_DIR / "sft_adapter_v1.safetensors"
    sd = safetensors_load_file(str(adapter_path))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    gc.collect()
    model = model.to(dev).eval()
    print(f"Loaded SFT adapter ({len(sd)} tensors, unexpected={len(unexpected)}) on 8GB GPU.")

    wt2 = eval_wikitext2(model, tok, dev)
    jmmlu = eval_jmmlu_200(model, tok, dev)
    gsm_ce = eval_gsm8k_gold_ce(model, tok, dev)

    print("==========================================================================")
    print(" 星明かり-4B SFT BEFORE vs AFTER (8GB RTX 5060 Ti, D=3)")
    print("==========================================================================")
    print(f"  WikiText-2 Test : Base CE 4.6534 (PPL 104.94) -> SFT CE {wt2['ce']} (PPL {wt2['ppl']})")
    print(f"  JMMLU-200 (JP)  : Base 29.0% (58/200)         -> SFT {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']})")
    print(f"  GSM8K-30 GoldCE : Base 3.8654                 -> SFT {gsm_ce}")


if __name__ == "__main__":
    main()
