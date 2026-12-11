r"""Gen-3 Prototype 2: Silent Latent CoT in L2 Core (`K=2, 3` Recurrent Thinking Loops, ZERO Extra Params!).

Tests whether letting `SeiritsuFractalLM` run `K=2` or `K=3` silent latent refinement loops
inside the L2 concept core (with a tiny learned residual step-gate, ZERO extra transformer layers!)
improves Val CE on unseen Japanese+Code+Math validation chunks!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def patch_latent_cot(model: SeiritsuFractalLM, think_loops: int) -> None:
    """Patches `_run_core_at_level` on L2 (lv=1) to perform `think_loops` silent latent CoT passes!"""
    orig_fn = model._run_core_at_level
    model.cot_gate = nn.Parameter(torch.full((think_loops,), 0.15, device=next(model.parameters()).device, dtype=next(model.parameters()).dtype))

    def _run_with_cot(x: torch.Tensor, lv: int) -> torch.Tensor:
        h = orig_fn(x, lv)
        if lv == 1 and think_loops > 1:
            for k in range(1, think_loops):
                delta = orig_fn(h, lv) - h
                h = h + torch.tanh(model.cot_gate[k]) * delta
        return h

    model._run_core_at_level = _run_with_cot  # type: ignore[method-assign]


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=2400)
    all_ids = []
    for d in docs:
        all_ids.extend(tok.encode(d).ids)
        all_ids.append(0)
    seq_len = 256
    chunks = [all_ids[i : i + seq_len] for i in range(0, len(all_ids) - seq_len, seq_len)]
    val_chunks = torch.tensor(chunks[-64:], dtype=torch.long, device=dev)
    tr_chunks = torch.tensor(chunks[:-64], dtype=torch.long)

    print("==========================================================================")
    print(" GEN-3 PROTOTYPE 2: SILENT LATENT CoT IN L2 CORE (ZERO EXTRA LAYERS)")
    print("==========================================================================")

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, return_aux=False)["hidden_states"]).float()
            tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    for K in (1, 2, 3):
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        if K > 1:
            patch_latent_cot(m, think_loops=K)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)
        m.train()
        steps, bs = 200, 8
        n_tr = tr_chunks.shape[0]
        t0 = time.perf_counter()
        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 160) / 40.0)) if step > 160 else 1.0)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc
            start = (step * bs) % (n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, return_aux=False)["hidden_states"])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ce = eval_val(m)
        print(f"  L2 Silent Latent CoT (K={K}) | Val CE = {ce:.4f} (PPL {math.exp(min(20, ce)):7.2f}) | {steps*bs*seq_len/dt:7.0f} tok/s | {dt:4.1f}s")


if __name__ == "__main__":
    main()
