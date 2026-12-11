r"""Strict Single-Epoch A/B Test: Muon (Newton-Schulz Orthogonalized) vs AdamW on Fractal Seiritsu (52M).

Tests whether Muon (orthogonalizing 2D hidden weight updates via 5-step Newton-Schulz in BF16,
while keeping AdamW for 1D/embed/lm_head) improves Val CE / data efficiency on `SeiritsuFractalLM`
for `星明かり-4B` Stage A pretraining!

Compares on identical single-epoch streaming Japanese+Code data (ZERO overfit), 240 steps, seq=256, bs=8:
  1. AdamW (lr=1.5e-3, current cloud baseline)
  2. Muon+AdamW (muon_lr=0.02, adam_lr=1.5e-3)
  3. Muon+AdamW (muon_lr=0.01, adam_lr=1.5e-3)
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
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Fast BF16 Newton-Schulz quintic iteration computing approximate orthogonal polar factor of 2D G."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    # Match RMS scaling of AdamW (~0.2 * sqrt(max(m, n)))
    scale = max(1.0, X.shape[0] / X.shape[1]) ** 0.5
    return (X * scale).to(G.dtype)


class HybridMuonAdamW:
    """Muon for 2D hidden matrices + AdamW for embeddings, lm_head, and 1D params."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adam_lr: float = 1.5e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.02,
        ns_steps: int = 5,
    ) -> None:
        muon_params, adam_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        self.muon_params = muon_params
        self.muon_lr = muon_lr
        self.base_muon_lr = muon_lr
        self.base_adam_lr = adam_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.bufs = [torch.zeros_like(p) for p in muon_params]
        self.adam = torch.optim.AdamW(adam_params, lr=adam_lr, weight_decay=weight_decay)

    def set_lr_scale(self, scale: float) -> None:
        self.muon_lr = self.base_muon_lr * scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_adam_lr * scale

    def zero_grad(self) -> None:
        for p in self.muon_params:
            p.grad = None
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self) -> None:
        for p, buf in zip(self.muon_params, self.bufs):
            g = p.grad
            if g is None:
                continue
            buf.mul_(self.momentum).add_(g)
            # Nesterov momentum
            g_nes = g + self.momentum * buf
            upd = zeropower_via_newtonschulz5(g_nes, steps=self.ns_steps)
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.muon_lr * self.weight_decay)
            p.add_(upd, alpha=-self.muon_lr)
        self.adam.step()


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    steps = 220
    bs = 8
    print("==========================================================================")
    print(f" STRICT SINGLE-EPOCH A/B: Muon vs AdamW on SeiritsuFractalLM 52M ({len(tr_chunks)} tr chunks)")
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

    def run(name: str, use_muon: bool, muon_lr: float = 0.02) -> None:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        m.train()
        if use_muon:
            opt = HybridMuonAdamW(m, muon_lr=muon_lr, adam_lr=1.5e-3, weight_decay=0.02)
        else:
            adam = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)

        t0 = time.perf_counter()
        n_tr = tr_chunks.shape[0]
        for step in range(steps):
            # Warmup 15 steps + cosine cooldown last 20%
            if step < 15:
                sc = (step + 1) / 15.0
            elif step > int(steps * 0.8):
                p = (step - steps * 0.8) / (steps * 0.2)
                sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))
            else:
                sc = 1.0

            if use_muon:
                opt.set_lr_scale(sc)
                opt.zero_grad()
            else:
                for pg in adam.param_groups:
                    pg["lr"] = 1.5e-3 * sc
                adam.zero_grad(set_to_none=True)

            start = (step * bs) % (n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = m.forward_fractal(b, return_aux=False)
                logits = m.lm_head(out["hidden_states"])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            if use_muon:
                opt.step()
            else:
                adam.step()

        dt = time.perf_counter() - t0
        val_ce = eval_val(m)
        toks = steps * bs * seq_len
        print(f"  {name:30s} | Val CE = {val_ce:.4f} (PPL {math.exp(min(20, val_ce)):6.2f}) | {toks/dt:7.0f} tok/s | {dt:5.1f}s")

    run("1. AdamW (lr=1.5e-3 baseline)", False)
    run("2. Muon+AdamW (muon_lr=0.02)", True, muon_lr=0.02)
    run("3. Muon+AdamW (muon_lr=0.01)", True, muon_lr=0.01)


if __name__ == "__main__":
    main()
