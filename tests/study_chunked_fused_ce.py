r"""Test 1: Chunked Fused Linear Cross-Entropy (Liger-style, Pure PyTorch, ZERO extra deps!).

Avoids materializing the giant `[B*T, 49152]` FP32 logits tensor in VRAM during training!
Tests on `Mini-Hoshiakari` (52M, vocab=49,152) at `bs=8, seq=1024` (`8,192` tokens/step):
  - Exact numerical equivalence (Loss diff & Grad norm diff)
  - Peak VRAM reduction (GB)
  - Step throughput (tok/s)
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = 0,
) -> torch.Tensor:
    """Memory-efficient exact Linear + CrossEntropy via checkpointed token chunks."""
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    n_valid = (flat_t != ignore_index).sum().clamp(min=1).float()

    def _chunk_loss(h_c: torch.Tensor, w: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h_c, w).float()
        return F.cross_entropy(logits, t_c, ignore_index=ignore_index, reduction="sum")

    tot_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for start in range(0, flat_h.shape[0], chunk_size):
        h_c = flat_h[start : start + chunk_size]
        t_c = flat_t[start : start + chunk_size]
        tot_loss = tot_loss + checkpoint(_chunk_loss, h_c, weight, t_c, use_reentrant=False)
    return tot_loss / n_valid


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    model = SeiritsuFractalLM.from_pretrained(str(MINI_DIR), device=str(dev), dtype=dtype).train()

    bs, seq = 8, 1024
    torch.manual_seed(42)
    x = torch.randint(1, 40000, (bs, seq), device=dev)

    print("==========================================================================")
    print(f" TEST 1: CHUNKED FUSED LINEAR CROSS-ENTROPY (bs={bs}, seq={seq}, V=49,152)")
    print("==========================================================================")

    # 1. Exactness check
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=dtype):
        h1 = model.forward_fractal(x, return_aux=False)["hidden_states"]
        loss_std = F.cross_entropy(model.lm_head(h1).float().reshape(-1, 49152), x.reshape(-1), ignore_index=0)
    loss_std.backward()
    g_std = model.lm_head.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=dtype):
        h2 = model.forward_fractal(x, return_aux=False)["hidden_states"]
        loss_chk = chunked_linear_cross_entropy(h2, model.lm_head.weight, x, chunk_size=1024, ignore_index=0)
    loss_chk.backward()
    g_chk = model.lm_head.weight.grad.detach().clone()

    print(f"  Loss Diff     : {abs(loss_std.item() - loss_chk.item()):.3e} (std={loss_std.item():.4f}, chk={loss_chk.item():.4f})")
    print(f"  Max Grad Diff : {(g_std - g_chk).abs().max().item():.3e}\n")
    del h1, h2, loss_std, loss_chk, g_std, g_chk
    model.zero_grad(set_to_none=True)

    # 2. VRAM & Speed Benchmark
    for mode in ("Standard Full Logits", "Chunked Fused CE (1024)"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        # Warmup
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]
                if mode.startswith("Standard"):
                    loss = F.cross_entropy(model.lm_head(h).float().reshape(-1, 49152), x.reshape(-1), ignore_index=0)
                else:
                    loss = chunked_linear_cross_entropy(h, model.lm_head.weight, x, chunk_size=1024, ignore_index=0)
            loss.backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)

        t0 = time.perf_counter()
        n_iters = 8
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]
                if mode.startswith("Standard"):
                    loss = F.cross_entropy(model.lm_head(h).float().reshape(-1, 49152), x.reshape(-1), ignore_index=0)
                else:
                    loss = chunked_linear_cross_entropy(h, model.lm_head.weight, x, chunk_size=1024, ignore_index=0)
            loss.backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
        tps = (n_iters * bs * seq) / dt
        print(f"  {mode:26s} | Peak VRAM = {peak_gb:5.2f} GB | {tps:8.0f} tok/s | {dt/n_iters*1000:6.1f} ms/step")


if __name__ == "__main__":
    main()
