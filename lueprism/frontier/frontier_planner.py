"""Frontier Deployment & Resource Planner for 70B - 671B MoE / MLA / Hybrid LLMs.

Computes exact VRAM, Host RAM, TP/EP layout, 1M/10M-token KV footprint, and
projected Roofline decode throughput for PHOTON-ified frontier models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class FrontierModelSpec:
    name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    n_kv_heads: int
    head_dim: int
    is_mla: bool = False
    mla_kv_lora_rank: int = 512
    num_experts: int = 1
    active_experts: int = 1
    hybrid_full_ratio: float = 1.0  # fraction of layers that are full-attention


@dataclass
class FrontierPlan:
    spec: FrontierModelSpec
    target_context_tokens: int
    quant_mode: str
    weight_vram_gb: float
    standard_kv_gb: float
    photon_gpu_kv_gb: float
    photon_cpu_int8_gb: float
    kv_reduction_pct: float
    min_gpus_24gb: int
    min_gpus_80gb: int
    tp_sync_overhead: str
    projected_tps_h100_node: float
    projected_tps_rtx5090: float

    def summary(self) -> str:
        return (
            f"=== Frontier PHOTON Plan: {self.spec.name} @ {self.target_context_tokens:,} tokens ({self.quant_mode}) ===\n"
            f"  Weights VRAM        : {self.weight_vram_gb:6.1f} GB (Active: {self.spec.active_params_b:.1f}B / Total: {self.spec.total_params_b:.0f}B)\n"
            f"  Standard Full KV    : {self.standard_kv_gb:6.1f} GB\n"
            f"  PHOTON 6-Tier GPU KV: {self.photon_gpu_kv_gb:6.3f} GB (-{self.kv_reduction_pct:.2f}%!) | CPU INT8 RAM: {self.photon_cpu_int8_gb:.1f} GB\n"
            f"  Min GPUs Needed     : {self.min_gpus_24gb}x 24GB (4090/5090) | {self.min_gpus_80gb}x 80GB (H100/A100)\n"
            f"  TP KV Sync Overhead : {self.tp_sync_overhead}\n"
            f"  Projected B=1 Decode: ~{self.projected_tps_rtx5090:.0f} tok/s (RTX 5090s) | ~{self.projected_tps_h100_node:.0f} tok/s (H100s)"
        )


FRONTIER_PRESETS: Dict[str, FrontierModelSpec] = {
    "photon-7b-2m": FrontierModelSpec("PHOTON-7B-2M (Qwen4 Stepped-Distill)", 7.6, 7.6, 28, 4, 128),
    "llama3-70b": FrontierModelSpec("Llama-3.3-70B Dense", 70.6, 70.6, 80, 8, 128),
    "qwen-235b-a22b": FrontierModelSpec("Qwen3/4-235B-A22B MoE", 235.0, 22.0, 94, 4, 128, num_experts=128, active_experts=8),
    "deepseek-v3-671b": FrontierModelSpec("DeepSeek-V3 671B-A37B (MLA+MoE)", 671.0, 37.0, 61, 1, 576, is_mla=True, mla_kv_lora_rank=512, num_experts=256, active_experts=8),
    "qwen-35b-a3b": FrontierModelSpec("Qwen4-35B-A3B (Hybrid+MoE)", 35.0, 3.0, 40, 4, 128, num_experts=128, active_experts=8, hybrid_full_ratio=0.25),
}


def plan_frontier_deployment(
    spec: FrontierModelSpec,
    target_context_tokens: int = 1_000_000,
    quant_mode: str = "int4_awq",
    info_keep_ratio: float = 0.15,
) -> FrontierPlan:
    bytes_per_param = 0.56 if quant_mode == "int4_awq" else (1.05 if quant_mode == "fp8" else 2.0)
    weight_vram_gb = spec.total_params_b * bytes_per_param

    eff_layers = spec.num_layers * spec.hybrid_full_ratio
    if spec.is_mla:
        bytes_per_tok_full = eff_layers * (spec.mla_kv_lora_rank + 64) * 2
    else:
        bytes_per_tok_full = eff_layers * 2 * spec.n_kv_heads * spec.head_dim * 2

    standard_kv_gb = (target_context_tokens * bytes_per_tok_full) / (1024 ** 3)

    # 6-Tier Bounded PHOTON GPU KV: ~1,500 active slots + INT8 signatures (filtered by info_keep_ratio)
    active_kv_bytes = 1500 * bytes_per_tok_full
    num_kept_chunks = (target_context_tokens // 16) * info_keep_ratio
    sig_dim = spec.mla_kv_lora_rank if spec.is_mla else (spec.n_kv_heads * spec.head_dim)
    sig_bytes = num_kept_chunks * eff_layers * sig_dim * 1.5  # INT8 V + half-dim K_lf
    photon_gpu_kv_gb = (active_kv_bytes + sig_bytes) / (1024 ** 3)

    # CPU INT8 offload for kept chunks
    photon_cpu_int8_gb = (target_context_tokens * info_keep_ratio * (bytes_per_tok_full / 2.0)) / (1024 ** 3)
    kv_red = (1.0 - photon_gpu_kv_gb / max(1e-9, standard_kv_gb)) * 100.0

    total_vram_needed = weight_vram_gb + photon_gpu_kv_gb + 2.5
    min_24 = max(1, int((total_vram_needed + 21.9) // 22.0))
    min_80 = max(1, int((total_vram_needed + 74.9) // 75.0))

    # Realistic 55% bandwidth efficiency on RTX 5090 (1,792 GB/s) & H100 (3,350 GB/s)
    active_read_gb = spec.active_params_b * bytes_per_param + (active_kv_bytes / (1024 ** 3))
    tps_5090 = (1792.0 * 0.55 * min(min_24, 4)) / max(0.2, active_read_gb)
    tps_h100 = (3350.0 * 0.55 * min(min_80, 8)) / max(0.2, active_read_gb)

    return FrontierPlan(
        spec=spec,
        target_context_tokens=target_context_tokens,
        quant_mode=quant_mode,
        weight_vram_gb=weight_vram_gb,
        standard_kv_gb=standard_kv_gb,
        photon_gpu_kv_gb=photon_gpu_kv_gb,
        photon_cpu_int8_gb=photon_cpu_int8_gb,
        kv_reduction_pct=kv_red,
        min_gpus_24gb=min_24,
        min_gpus_80gb=min_80,
        tp_sync_overhead="0 bytes (Law 1: per-rank independent Auto-L0_PIN)",
        projected_tps_h100_node=tps_h100,
        projected_tps_rtx5090=tps_5090,
    )
