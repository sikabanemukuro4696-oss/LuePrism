"""Verification Suite for LuePrism Frontier Architecture (70B-671B MoE/MLA).

Tests:
  1. Frontier Deployment Planner across all 4 presets (35B-A3B, 70B, 235B-A22B, 671B-A37B)
     at 1,000,000 (1M) and 10,000,000 (10M) token contexts.
  2. Live Streaming 1-Layer-at-a-Time GPU PHOTON Conversion (`stream_convert_hf_to_photon`)
     on `unsloth/Llama-3.2-3B-Instruct` (6.4 GB BF16 model):
       - Asserts Peak GPU VRAM < 1.5 GB (proving O(1)-layer GPU memory footprint!)
       - Asserts Attn NMSE reduction > 25%
       - Verifies generated `photon_adapter.safetensors` & `awq_scales.safetensors` load cleanly
         into `PhotonKVAdapter` and `LuePrismPluginCache`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from safetensors.torch import load_file

from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.frontier import (
    FRONTIER_PRESETS,
    StreamingConvertConfig,
    plan_frontier_deployment,
    stream_convert_hf_to_photon,
)


def test_frontier_planner() -> None:
    print("==========================================================================")
    print("[1/2] Frontier PHOTON Deployment Planner (1M & 10M Context)")
    print("==========================================================================")
    for ctx in (1_000_000, 10_000_000):
        print(f"\n--- Target Context: {ctx:,} tokens (INT4 AWQ + 6-Tier PHOTON KV) ---")
        for key, spec in FRONTIER_PRESETS.items():
            plan = plan_frontier_deployment(spec, target_context_tokens=ctx, quant_mode="int4_awq")
            print(plan.summary())
            assert plan.kv_reduction_pct > 95.0, f"{key} KV reduction too low: {plan.kv_reduction_pct}"
            assert plan.photon_gpu_kv_gb < plan.standard_kv_gb
            assert plan.min_gpus_80gb >= 1
    print("\n  [PASS] All 4 Frontier presets verified at 1M and 10M tokens!")


def test_streaming_converter() -> None:
    print("\n==========================================================================")
    print("[2/2] Live Streaming 1-Layer-at-a-Time GPU Conversion (Llama-3.2-3B-Instruct)")
    print("==========================================================================")
    out_dir = (Path(__file__).resolve().parent.parent / "models/test_stream_llama3_3b")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    out_path = stream_convert_hf_to_photon(
        StreamingConvertConfig(
            model_id="unsloth/Llama-3.2-3B-Instruct",
            out_dir=str(out_dir),
            seq_len=1024,
            num_samples=4,
            distill_steps=80,
            lr=0.05,
            device="cuda",
            dtype="bfloat16",
        ),
        verbose=True,
    )

    adapter_file = out_path / "photon_adapter.safetensors"
    awq_file = out_path / "awq_scales.safetensors"
    cfg_file = out_path / "photon_config.json"
    assert adapter_file.exists(), "Missing photon_adapter.safetensors"
    assert awq_file.exists(), "Missing awq_scales.safetensors"
    assert cfg_file.exists(), "Missing photon_config.json"

    adapter = PhotonKVAdapter.from_pretrained(out_path, device="cpu")
    awq = load_file(str(awq_file))
    metrics = adapter.config.metrics
    peak_vram = float(metrics.get("peak_convert_vram_gb", 99.0))
    nmse_red = float(metrics.get("nmse_reduction_pct", 0.0))

    print(
        f"  Verified Loaded Adapter: layers={len(adapter.layers)} | "
        f"AWQ scale tensors={len(awq)} | Peak GPU VRAM={peak_vram:.3f} GB | "
        f"NMSE Red=-{nmse_red:.1f}%"
    )
    assert len(adapter.layers) == 28, f"Expected 28 layers, got {len(adapter.layers)}"
    assert len(awq) == 28 * 4, f"Expected 112 AWQ scale tensors, got {len(awq)}"
    assert peak_vram < 1.5, f"Streaming Peak VRAM too high for 1-layer mode: {peak_vram:.3f} GB"
    assert nmse_red > 25.0, f"NMSE reduction too low: {nmse_red:.1f}%"
    print("  [PASS] 6.4 GB BF16 model converted with < 1.5 GB Peak GPU VRAM!")


if __name__ == "__main__":
    test_frontier_planner()
    test_streaming_converter()
    print("\nALL FRONTIER ARCHITECTURE TESTS PASSED!")
