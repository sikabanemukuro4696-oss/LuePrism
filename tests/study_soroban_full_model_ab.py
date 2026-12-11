r"""Full-Model End-to-End A/B: Standard 49K Dense `lm_head` vs `SorobanAdaptiveHead` on SeiritsuFractalLM!

Fair apples-to-apples exact NLL / PPL comparison (since SorobanAdaptiveHead defines an exact
normalized probability distribution over all 49,152 tokens: log P(y) = log P(head/tail) + log P(hi) + log P(lo|hi)):
  0. Baseline: Standard Dense 49,152-vocab `lm_head`
  1. SorobanAdaptiveHead (head=4096 direct + Soroban 177x256 tail, frequency-ordered)

Measures: Real end-to-end tok/s, Peak VRAM (GB), lm_head params, and exact Unseen Val NLL / PPL!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.models.soroban_head import SorobanAdaptiveHead
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d).ids)
        ids.append(0)
    seq_len = 256
    chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    all_chunks = torch.tensor(chunks, dtype=torch.long)
    val_chunks = all_chunks[-64:].to(dev)
    tr_chunks = all_chunks[:-64]

    # Frequency order from training corpus ONLY (zero val leak!)
    V = cfg.vocab_size
    counts = torch.bincount(tr_chunks.reshape(-1).clamp(0, V - 1), minlength=V)
    freq_order = torch.argsort(counts, descending=True)

    print("==========================================================================")
    print(" FULL-MODEL E2E A/B: Dense 49K lm_head vs SorobanAdaptiveHead (52M, 150s)")
    print("==========================================================================")

    def run_exp(label: str, use_soroban: bool) -> tuple:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        soroban = None
        if use_soroban:
            # Replace lm_head with SorobanAdaptiveHead (disable dense lm_head params!)
            m.lm_head.weight.requires_grad_(False)
            soroban = SorobanAdaptiveHead(cfg.d_l1, V, head_vocab=4096, cluster_size=256, freq_order=freq_order).to(device=dev, dtype=dtype)
            head_params = sum(p.numel() for p in soroban.parameters())
            train_params = [p for p in m.parameters() if p.requires_grad] + list(soroban.parameters())
        else:
            head_params = m.lm_head.weight.numel()
            train_params = list(m.parameters())

        @torch.no_grad()
        def eval_val() -> float:
            m.eval()
            tot, cnt = 0.0, 0
            for i in range(0, val_chunks.shape[0], 16):
                b = val_chunks[i : i + 16]
                with torch.amp.autocast("cuda", dtype=dtype):
                    h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                    if soroban is not None:
                        n_v = int((b[:, 1:] != 0).sum().item())
                        loss_v = soroban.forward_loss(h[:, :-1, :], b[:, 1:], ignore_index=0)
                        tot += float(loss_v.item()) * n_v
                        cnt += n_v
                    else:
                        lg = m.lm_head(h).float()
                        tot += float(F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
                        cnt += int((b[:, 1:] != 0).sum().item())
            m.train()
            return tot / max(1, cnt)

        opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.02)
        steps, bs = 150, 8
        n_tr = tr_chunks.shape[0]
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val50 = 0.0

        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / 30.0)) if step > 120 else 1.0)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc
            start = (step * bs) % max(1, n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                if soroban is not None:
                    loss = soroban.forward_loss(h[:, :-1, :], b[:, 1:], ignore_index=0)
                else:
                    lg = m.lm_head(h).float()
                    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            if step == 49:
                val50 = eval_val()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        val150 = eval_val()
        ppl150 = math.exp(min(20.0, val150))
        print(
            f"{label:28s} | Val50={val50:6.4f} | Val150={val150:6.4f} (PPL={ppl150:5.2f}) "
            f"| {dt:5.1f}s ({tps:7,.0f} tok/s) | VRAM={peak_gb:.2f}GB | HeadParams={head_params/1e6:.2f}M",
            flush=True,
        )
        return (label, val50, val150, ppl150, dt, tps, peak_gb, head_params)

    r0 = run_exp("0. Dense 49K lm_head", False)
    r1 = run_exp("1. SorobanAdaptiveHead", True)
    print("\n--- E2E DELTA vs DENSE 49K ---")
    print(
        f"  dVal150={r1[2]-r0[2]:+.4f} (PPL {r1[3]:.2f} vs {r0[3]:.2f}) | Speed={r0[4]/r1[4]:.2f}x "
        f"| dVRAM={r1[6]-r0[6]:+.2f}GB | HeadParams={r0[7]/r1[7]:.1f}x smaller"
    )


if __name__ == "__main__":
    main()
