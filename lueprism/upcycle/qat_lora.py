"""AWQ-Aware Asymmetric INT4 QAT-LoRA (Straight-Through Estimator) for PHOTON-Upcycle.

Unlike naive post-training quantization (PTQ), `QATLoRALinear` trains low-rank adapters
*through* exact Asymmetric group=64 INT4 fake quantization (matching `INT4GroupLinear`
in `lueprism/core/quantize.py`), so the merged weights land directly on INT4-optimal
lattice points with near-zero intelligence loss!
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_int4_asym_ste(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Asymmetric 16-level group-wise INT4 fake quantization with Straight-Through Estimator."""
    out_f, in_f = w.shape
    gs = group_size if (in_f % group_size == 0) else in_f
    wg = w.view(out_f, -1, gs)
    with torch.no_grad():
        w_min = wg.amin(dim=-1, keepdim=True)
        w_max = wg.amax(dim=-1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / 15.0
        q = ((wg - w_min) / scale).round().clamp(0.0, 15.0)
        w_deq = (q * scale + w_min).view(out_f, in_f)
    # Straight-Through Estimator: forward uses exact INT4-dequantized weight, backward passes gradients through!
    return w + (w_deq - w).detach()


class QATLoRALinear(nn.Module):
    """Wraps an `nn.Linear` with LoRA + optional AWQ-scaled Asymmetric INT4 STE fake quantization."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        group_size: int = 64,
        enable_qat: bool = True,
        act_scale: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.scaling = alpha / max(1, rank)
        self.group_size = group_size
        self.enable_qat = enable_qat

        # Keep base weight frozen
        self.register_buffer("weight", base_linear.weight.detach().clone())
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().clone())
        else:
            self.bias = None

        if act_scale is not None:
            s_ch = act_scale.detach().float().to(self.weight.device).clamp(min=1e-4)
            s_ch = (s_ch / s_ch.mean().clamp(min=1e-6)).pow(0.5).clamp(0.25, 4.0)
            self.register_buffer("awq_s", s_ch.to(self.weight.dtype))
            self.register_buffer("awq_inv_s", (1.0 / s_ch).to(self.weight.dtype))
        else:
            self.awq_s = None
            self.awq_inv_s = None

        # Trainable FP32/BF16 LoRA adapters
        dev = self.weight.device
        dtype = self.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((rank, self.in_features), device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def effective_weight(self) -> torch.Tensor:
        w = self.weight + (self.lora_b @ self.lora_a) * self.scaling
        if self.enable_qat:
            if self.awq_s is not None:
                w_scaled = w * self.awq_s.view(1, -1)
                w_q = fake_quant_int4_asym_ste(w_scaled, group_size=self.group_size)
                return w_q * self.awq_inv_s.view(1, -1)
            return fake_quant_int4_asym_ste(w, group_size=self.group_size)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.effective_weight()
        return F.linear(x, w, self.bias)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        merged.weight.copy_(self.weight + (self.lora_b @ self.lora_a) * self.scaling)
        if self.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.bias)
        return merged


def inject_qat_lora(
    model: nn.Module,
    target_names: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    rank: int = 16,
    alpha: float = 32.0,
    group_size: int = 64,
    enable_qat: bool = True,
    awq_scales: Optional[dict] = None,
) -> Tuple[int, int]:
    """Replace target `nn.Linear` modules in-place with `QATLoRALinear`.

    Returns `(num_wrapped_modules, total_trainable_params)`.
    """
    target_set = set(target_names)
    # Freeze everything first
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped = 0
    for full_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                # Match baked AWQ scale key if provided (e.g., `L0.qkv`, `L0.o`, `L0.gu`, `L0.down`)
                act_s = None
                if awq_scales:
                    parts = full_name.split(".")
                    li = next((p for p in parts if p.isdigit()), None)
                    if li is not None:
                        key_map = {
                            "q_proj": "qkv",
                            "k_proj": "qkv",
                            "v_proj": "qkv",
                            "o_proj": "o",
                            "gate_proj": "gu",
                            "up_proj": "gu",
                            "down_proj": "down",
                        }
                        act_s = awq_scales.get(f"L{li}.{key_map.get(child_name, '')}")
                qmod = QATLoRALinear(
                    child,
                    rank=rank,
                    alpha=alpha,
                    group_size=group_size,
                    enable_qat=enable_qat,
                    act_scale=act_s,
                )
                setattr(module, child_name, qmod)
                wrapped += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable


def merge_and_unload_qat_lora(model: nn.Module) -> int:
    """Merge all `QATLoRALinear` adapters back into plain `nn.Linear` layers."""
    merged_count = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, QATLoRALinear):
                setattr(module, child_name, child.to_merged_linear())
                merged_count += 1
    return merged_count
