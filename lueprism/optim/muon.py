"""Muon + AdamW Hybrid Optimizer for From-Scratch Seiritsu (星律) / Hoshiakari Training.

Applies Muon (MomentUm Orthogonalized by Newton-Schulz, Keller Jordan / Kimi K2) to all
2D hidden weight matrices (attention/DeltaNet/MLP/chunker projections), while applying
fused AdamW to embeddings, lm_head, 1D norms, and biases.

Empirically reaches the same pretraining loss in 1.5x-2.0x fewer tokens than pure AdamW.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration computing `U @ V^T` (orthogonalized update).

    Runs in BF16 on CUDA for maximum Tensor Core throughput with zero SVD overhead.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    # Ensure spectral norm <= 1
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    # Aspect-ratio scaling (Moonlight / Kimi K2 rule: sqrt(max(1, rows/cols)))
    scale = math.sqrt(max(1.0, float(G.size(0)) / float(G.size(1))))
    return (X * scale).to(G.dtype)


class MuonAdamWHybrid(Optimizer):
    """Unified Muon (2D hidden matrices) + AdamW (embeddings/norms/biases) optimizer."""

    def __init__(
        self,
        model: torch.nn.Module,
        muon_lr: float = 0.02,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        muon_params: List[torch.nn.Parameter] = []
        adamw_decay_params: List[torch.nn.Parameter] = []
        adamw_nodecay_params: List[torch.nn.Parameter] = []

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()
            is_embed_or_head = ("embed" in lname) or ("lm_head" in lname) or ("uncertainty" in lname)
            if p.ndim == 2 and (not is_embed_or_head) and min(p.shape) >= 16:
                muon_params.append(p)
            elif p.ndim >= 2:
                adamw_decay_params.append(p)
            else:
                adamw_nodecay_params.append(p)

        param_groups = []
        if muon_params:
            param_groups.append({
                "params": muon_params,
                "lr": muon_lr,
                "weight_decay": weight_decay,
                "use_muon": True,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
            })
        if adamw_decay_params:
            param_groups.append({
                "params": adamw_decay_params,
                "lr": adamw_lr,
                "weight_decay": weight_decay,
                "use_muon": False,
                "betas": betas,
                "eps": eps,
            })
        if adamw_nodecay_params:
            param_groups.append({
                "params": adamw_nodecay_params,
                "lr": adamw_lr,
                "weight_decay": 0.0,
                "use_muon": False,
                "betas": betas,
                "eps": eps,
            })

        super().__init__(param_groups, defaults={})
        self.muon_param_count = sum(p.numel() for p in muon_params)
        self.adamw_param_count = sum(p.numel() for p in adamw_decay_params + adamw_nodecay_params)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]

            if group["use_muon"]:
                mom = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    u = g.add(buf, alpha=mom) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    m_hat = m / (1.0 - beta1**t)
                    v_hat = v / (1.0 - beta2**t)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((m_hat / (v_hat.sqrt() + eps)).to(p.dtype), alpha=-lr)

        return loss
