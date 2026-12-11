r"""Pre-4B Training Turbo A/B Check on RTX 5060 Ti (Blackwell cc=12.0):

Tests 2 extra Stage A training speedups ON TOP OF `Depth-Climbing (D=2) x Triton Compile`:
  1. Baseline: `Depth-Climbing (D=2) x Compile` at `seq=1024, bs=4` (4,096 tok/step)
  2. Turbo A (`Seq-Curriculum`): `seq=512, bs=8` (same 4,096 tok/step, half sequential length!)
  3. Turbo B (`FP8 Linear Core`): Native Blackwell/H100 `torch._scaled_mm` FP8 on heavy 2D core linears!

Measures: Real training throughput (`tok/s`), Peak VRAM, and held-out Val CE after identical token budget!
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


class FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None):
        ctx.save_for_backward(x, w, bias)
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        sx = (x2.abs().max() / 448.0).clamp(min=1e-12).float()
        sw = (w.abs().max() / 448.0).clamp(min=1e-12).float()
        y = torch._scaled_mm(
            (x2 / sx).to(torch.float8_e4m3fn),
            (w / sw).to(torch.float8_e4m3fn).T,
            scale_a=sx,
            scale_b=sw,
            out_dtype=x.dtype,
        )
        y = y.reshape(*orig_shape[:-1], w.shape[0])
        if bias is not None:
            y = y + bias
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w, bias = ctx.saved_tensors
        go2 = grad_out.reshape(-1, grad_out.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        grad_x = (go2 @ w).reshape_as(x)
        grad_w = go2.T @ x2
        grad_b = go2.sum(dim=0) if bias is not None else None
        return grad_x, grad_w, grad_b


class FP8LinearWrapper(nn.Module):
    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim >= 2 and (x.numel() // x.shape[-1]) % 16 == 0 and self.weight.shape[0] % 16 == 0 and self.weight.shape[1] % 16 == 0:
            return FP8LinearFn.apply(x, self.weight, self.bias)
        return F.linear(x, self.weight, self.bias)


def wrap_fp8_core(model: nn.Module) -> int:
    cnt = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and "lm_head" not in full_name and "embed" not in full_name:
                if child.weight.shape[0] >= 256 and child.weight.shape[1] >= 256:
                    setattr(mod, child_name, FP8LinearWrapper(child))
                    cnt += 1
    return cnt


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

    val_chunks = torch.tensor([all_ids[i : i + 1024] for i in range(len(all_ids) - 1024 * 16, len(all_ids) - 1024, 1024)], dtype=torch.long, device=dev)
    tr_ids = all_ids[: len(all_ids) - 1024 * 18]

    print("==========================================================================")
    print(" PRE-4B TRAINING TURBO A/B: Seq-Curriculum & Native FP8 Core (D=2, 4096 tok/step)")
    print("==========================================================================")

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 4):
            b = val_chunks[i : i + 4]
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, max_depth=2, return_aux=False)["hidden_states"]).float()
            tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    def run_case(label: str, seq_len: int, bs: int, use_fp8: bool) -> None:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        if use_fp8:
            wrap_fp8_core(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)
        m.train()
        chunks = torch.tensor([tr_ids[i : i + seq_len] for i in range(0, len(tr_ids) - seq_len, seq_len)], dtype=torch.long)
        n_tr = chunks.shape[0]
        steps = 60

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        # 3 warmup steps
        for step in range(3):
            b = chunks[step * bs : (step + 1) * bs].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, max_depth=2, return_aux=False)["hidden_states"])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for step in range(steps):
            start = ((step + 3) * bs) % (n_tr - bs)
            b = chunks[start : start + bs].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, max_depth=2, return_aux=False)["hidden_states"])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b.reshape(-1), ignore_index=0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ce = eval_val(m)
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
        tps = (steps * bs * seq_len) / dt
        print(f"  {label:34s} | {tps:7.0f} tok/s | Val CE={ce:.4f} | PeakVRAM={peak_gb:.2f}GB | {dt:4.1f}s")

    run_case("1. Baseline (seq=1024, bs=4, BF16)", 1024, 4, False)
    run_case("2. Turbo A (seq= 512, bs=8, BF16)", 512, 8, False)
    run_case("3. Turbo B (seq=1024, bs=4, FP8 )", 1024, 4, True)


if __name__ == "__main__":
    main()
