"""Chimera-PHOTON Full Architectural Surgery (`chimera_surgery.py`).

Transforms a standard Dense GQA Transformer (e.g., Qwen2.5-1.5B / 7B) into a completely
reconstructed PHOTON-Native architecture before quantization & 6-Tier KV deployment:
  1. **Surgical SVD Low-Rank MLA (`mla_surgery.py`)**: Compresses `(K, V)` into shared `c_KV` (2x-4x).
  2. **Surgical Dense-to-Sparse-MoE (`SurgicalMoEMLP`)**: Splits each dense SwiGLU MLP into
     `num_experts` (e.g., 8) specialized experts with centroid-initialized router and `top_k` (e.g., 2)
     activation — cutting active MLP compute & weight reads by **75%**!
  3. **Surgical QK-Norm Injection (`QKNormHook`)**: Injects learnable RMSNorm stabilization on
     Q & K projections across all layers to prevent Attention logit explosion at 2M-10M contexts!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lueprism.upcycle.mla_surgery import MLASurgeryReport, apply_mla_kv_surgery


@dataclass
class ChimeraSurgeryReport:
    mla_report: Optional[MLASurgeryReport]
    moe_layers_converted: int
    num_experts: int
    top_k: int
    orig_mlp_inter_dim: int
    active_mlp_inter_dim: int
    mlp_active_reduction_pct: float
    qk_norm_layers_injected: int

    def summary(self) -> str:
        lines = ["=== Chimera-PHOTON Full Architectural Surgery Report ==="]
        if self.mla_report is not None:
            lines.append(f"  [1] {self.mla_report.summary()}")
        lines.append(
            f"  [2] Dense->MoE Surgery : {self.moe_layers_converted} layers | "
            f"{self.num_experts} Experts (Top-{self.top_k}) | Active MLP dim {self.orig_mlp_inter_dim} -> "
            f"{self.active_mlp_inter_dim} (-{self.mlp_active_reduction_pct:.1f}% active MLP!)"
        )
        lines.append(
            f"  [3] QK-Norm Injection  : {self.qk_norm_layers_injected} layers stabilized for 2M-10M RoPE!"
        )
        return "\n".join(lines)


class SurgicalMoEMLP(nn.Module):
    """Drop-in Sparse MoE replacement surgically partitioned from a pretrained Dense SwiGLU MLP."""

    def __init__(
        self,
        dense_mlp: nn.Module,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        w_gate = dense_mlp.gate_proj.weight.detach()  # [I, D]
        w_up = dense_mlp.up_proj.weight.detach()      # [I, D]
        w_down = dense_mlp.down_proj.weight.detach()  # [D, I]
        inter_dim, hidden_dim = w_gate.shape
        dev, dtype = w_gate.device, w_gate.dtype

        assert inter_dim % num_experts == 0, f"inter_dim ({inter_dim}) must be divisible by num_experts ({num_experts})"
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.expert_dim = inter_dim // num_experts

        # Sort neurons by gate L2 norm so each expert gets a coherent magnitude band
        norms = w_gate.float().norm(dim=-1)
        order = torch.argsort(norms, descending=True)
        wg_ord = w_gate.index_select(0, order).view(num_experts, self.expert_dim, hidden_dim)
        wu_ord = w_up.index_select(0, order).view(num_experts, self.expert_dim, hidden_dim)
        wd_ord = w_down.index_select(1, order).view(hidden_dim, num_experts, self.expert_dim).permute(1, 0, 2)

        # Store packed expert tensors: [E, expert_dim, D] and [E, D, expert_dim]
        self.w_gate = nn.Parameter(wg_ord.contiguous())
        self.w_up = nn.Parameter(wu_ord.contiguous())
        self.w_down = nn.Parameter(wd_ord.contiguous())

        # Centroid-initialized router: each expert's routing vector = normalized mean of its gate rows!
        centroids = F.normalize(wg_ord.float().mean(dim=1), dim=-1).to(dtype=dtype, device=dev)
        self.router = nn.Linear(hidden_dim, num_experts, bias=False, device=dev, dtype=dtype)
        with torch.no_grad():
            self.router.weight.copy_(centroids)

        # Energy-preserving scale factor since only top_k / num_experts fire
        self.output_scale = nn.Parameter(torch.tensor(float(num_experts) / float(top_k), device=dev, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D]
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_dim)  # [T, D]
        router_logits = self.router(x_flat).float()  # [T, E]
        top_vals, top_idx = torch.topk(router_logits, k=self.top_k, dim=-1)  # [T, K]
        top_w = F.softmax(top_vals, dim=-1).to(x.dtype)  # [T, K]

        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            mask = (top_idx == e)  # [T, K]
            if not mask.any():
                continue
            tok_idx, k_pos = torch.where(mask)
            xe = x_flat.index_select(0, tok_idx)  # [Te, D]
            g = F.linear(xe, self.w_gate[e])
            u = F.linear(xe, self.w_up[e])
            ye = F.linear(F.silu(g) * u, self.w_down[e])
            w_e = top_w[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, (ye * w_e).to(out.dtype))

        return (out * self.output_scale).view(orig_shape)


class RMSNormProjWrapper(nn.Module):
    """Wraps a `q_proj` or `k_proj` with per-head RMSNorm (QK-Norm) stabilized for 2M-10M contexts."""

    def __init__(self, base_proj: nn.Module, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.base_proj = base_proj
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps
        # Infer device/dtype from base_proj parameters
        p0 = next(base_proj.parameters())
        # Initialize scale near typical post-proj RMS (~1.0) so logits stay well-scaled at step 0
        self.norm_weight = nn.Parameter(torch.ones((head_dim,), device=p0.device, dtype=p0.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_proj(x)
        bsz, seq, _ = y.shape
        yh = y.view(bsz, seq, self.num_heads, self.head_dim)
        yn = F.rms_norm(yh, (self.head_dim,), self.norm_weight, self.eps)
        return yn.view(bsz, seq, self.num_heads * self.head_dim)


def apply_dense_to_moe_surgery(
    model: nn.Module,
    num_experts: int = 8,
    top_k: int = 2,
) -> tuple[int, int, int]:
    """Convert every layer's Dense SwiGLU MLP into a `SurgicalMoEMLP`."""
    converted = 0
    orig_inter = 0
    active_inter = 0
    for lyr in model.model.layers:
        mlp = getattr(lyr, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate_proj"):
            continue
        orig_inter = mlp.gate_proj.out_features
        moe = SurgicalMoEMLP(mlp, num_experts=num_experts, top_k=top_k)
        lyr.mlp = moe
        active_inter = moe.expert_dim * top_k
        converted += 1
    return converted, orig_inter, active_inter


def apply_qk_norm_surgery(model: nn.Module) -> int:
    """Inject learnable per-head QK-Norm wrappers on `q_proj` and `k_proj` across all layers."""
    cfg = model.config
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

    injected = 0
    for lyr in model.model.layers:
        attn = getattr(lyr, "self_attn", None)
        if attn is None or not hasattr(attn, "q_proj") or not hasattr(attn, "k_proj"):
            continue
        attn.q_proj = RMSNormProjWrapper(attn.q_proj, n_heads, head_dim, eps=eps)
        attn.k_proj = RMSNormProjWrapper(attn.k_proj, n_kv_heads, head_dim, eps=eps)
        injected += 1
    return injected


def apply_chimera_full_surgery(
    model: nn.Module,
    enable_mla: bool = True,
    mla_compression_ratio: float = 2.0,
    enable_moe: bool = True,
    num_experts: int = 8,
    top_k: int = 2,
    enable_qk_norm: bool = True,
) -> ChimeraSurgeryReport:
    """Apply ALL 3 structural surgeries (SVD MLA + Dense->MoE + QK-Norm) in one call!"""
    mla_rep = apply_mla_kv_surgery(model, compression_ratio=mla_compression_ratio) if enable_mla else None
    moe_cnt, orig_i, act_i = (
        apply_dense_to_moe_surgery(model, num_experts=num_experts, top_k=top_k)
        if enable_moe
        else (0, 0, 0)
    )
    qk_cnt = apply_qk_norm_surgery(model) if enable_qk_norm else 0
    red_pct = (1.0 - act_i / max(1, orig_i)) * 100.0 if orig_i > 0 else 0.0
    return ChimeraSurgeryReport(
        mla_report=mla_rep,
        moe_layers_converted=moe_cnt,
        num_experts=num_experts,
        top_k=top_k,
        orig_mlp_inter_dim=orig_i,
        active_mlp_inter_dim=act_i,
        mlp_active_reduction_pct=red_pct,
        qk_norm_layers_injected=qk_cnt,
    )
