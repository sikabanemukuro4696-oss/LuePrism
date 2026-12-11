"""Verification & RTX 5060 Ti Benchmark for Hoshiakari (星明かり) Native PHOTON."""

from __future__ import annotations

import tempfile
import time

import torch

from lueprism.models.hoshiakari_native_photon import (
    HOSHIAKARI_PRESETS,
    HoshiakariConfig,
    HoshiakariNativePHOTON,
)


def test_preset_specs() -> None:
    print("=== [1] Hoshiakari Preset Architecture & Compression Audit ===")
    for name, cfg in HOSHIAKARI_PRESETS.items():
        with torch.device("meta"):
            m = HoshiakariNativePHOTON(cfg)
        bd = m.parameter_breakdown()
        kv = m.kv_compression_ratio()
        print(
            f"  {name:20s} | total={bd['total_params']/1e6:7.1f}M "
            f"| L2+L3(non-emb)={bd['l2_l3_share_of_non_embed_pct']:5.1f}% "
            f"| eff_active/tok={bd['effective_active_params_per_token']/1e6:6.1f}M "
            f"| INT4={bd['int4_mb']:6.0f}MB | 1.58b={bd['ternary_158bit_mb']:5.0f}MB "
            f"| KV={kv['native_kv_compression_x']:5.1f}x (-{kv['native_kv_reduction_pct']:.1f}%)"
        )
        assert bd["l2_l3_share_of_non_embed_pct"] > 75.0, f"{name} should concentrate >75% non-embed weights in L2+L3"
        assert kv["native_kv_compression_x"] >= 16.0, f"{name} should achieve >=16x native KV compression"


def test_gpu_train_kd_and_recgen() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"\n=== [2] Live {device.upper()} Train (Chunked CE + Top-64 KD + Aux Recon) & RecGen ===")

    # Compact vocab for fast local test while keeping exact 150m-dev L1/L2/L3 geometry
    cfg = HoshiakariConfig(
        vocab_size=4096,
        d_l1=384,
        d_l2=768,
        d_l3=1024,
        n_l1_enc=2,
        n_l1_dec=2,
        n_l2_layers=8,
        n_l3_layers=4,
        l1_heads=6,
        l1_kv_heads=2,
        l2_heads=12,
        l2_kv_heads=4,
        l3_heads=16,
        l3_kv_heads=4,
        default_latent_think_steps=2,
    )
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    torch.manual_seed(42)
    # Structured repeatable pattern so L2/L3 meta-context genuinely helps next-chunk prediction
    pattern = torch.randint(10, 200, (1, 32), device=device)
    x = pattern.repeat(2, 8)  # [B=2, T=256]

    # Synthetic Top-64 teacher logits
    t_idx = torch.randint(0, cfg.vocab_size, (2, 256, 64), device=device)
    t_idx[:, :, 0] = x  # put ground truth in top-1
    t_logits = torch.randn(2, 256, 64, device=device, dtype=dtype)
    t_logits[:, :, 0] = 6.0

    losses = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for step in range(12):
        opt.zero_grad(set_to_none=True)
        res = model.compute_training_loss(
            x,
            teacher_topk_logits=t_logits,
            teacher_topk_indices=t_idx,
            kd_weight=0.5,
            rec_weight=0.2,
            loss_chunk_size=128,
        )
        res["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(res["loss"].item()))

    elapsed = time.perf_counter() - t0
    peak_mb = (torch.cuda.max_memory_allocated() / 1024**2) if device == "cuda" else 0.0
    delta_shuf = model.compute_meta_shuffle_delta(x)
    print(
        f"  12 steps: loss {losses[0]:.3f} -> {losses[-1]:.3f} "
        f"| dsa_probes={tuple(res['dsa_probes'].shape)} "
        f"| uncertainty={tuple(res['uncertainty_logits'].shape)} "
        f"| meta_delta_shuffle={delta_shuf:+.4f} "
        f"| peak_vram={peak_mb:.1f} MB | {elapsed:.2f}s"
    )
    assert losses[-1] < losses[0] * 0.75, "Loss must drop significantly over 12 steps"
    assert tuple(res["dsa_probes"].shape) == (2, 64, 4, 64)
    assert tuple(res["uncertainty_logits"].shape) == (2, 64, 1)

    # Test Native Latent Thinking Steps (K=1 vs K=4)
    with torch.no_grad():
        h_k1 = model.forward_hier(x[:1], latent_think_steps=1, return_aux=False)["hidden_states"]
        h_k4 = model.forward_hier(x[:1], latent_think_steps=4, return_aux=False)["hidden_states"]
        think_diff = (h_k4 - h_k1).abs().mean().item()
    print(f"  Latent Thinking (K=1 vs K=4): mean_abs_diff={think_diff:.5f} (adaptive L3 compute active)")
    assert think_diff > 1e-4

    # Test True RecGen Autoregressive Generation
    prompt = x[:1, :128]
    gen_ids, stats = model.generate_recgen(prompt, max_new_tokens=32, latent_think_steps=2)
    print(
        f"  RecGen: prompt={stats['prompt_tokens']} gen={stats['generated_tokens']} "
        f"| L2_steps={stats['l2_steps_executed']} (expect 8) "
        f"| L3_steps={stats['l3_steps_executed']} (expect 2) "
        f"| L2_NoPE_KV={stats['l2_global_kv_slots_total']} L3_NoPE_KV={stats['l3_global_kv_slots_total']} "
        f"| {stats['tps']:.1f} tok/s"
    )
    assert gen_ids.shape == (1, 32)
    assert stats["l2_steps_executed"] == 8
    assert stats["l3_steps_executed"] == 2

    # Save / Load roundtrip
    with tempfile.TemporaryDirectory() as td:
        model.save_pretrained(td)
        loaded = HoshiakariNativePHOTON.from_pretrained(td, device=device, dtype=dtype)
        with torch.no_grad():
            y1 = model.forward_hier(prompt, return_aux=False)["hidden_states"]
            y2 = loaded.forward_hier(prompt, return_aux=False)["hidden_states"]
            diff = (y1 - y2).abs().max().item()
        print(f"  Save/Load safetensors roundtrip: max_diff={diff:.2e}")
        assert diff < 1e-4


def test_ternary_158bit_qat() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"\n=== [3] Native 1.58-bit Ternary QAT (`BitLinear` STE) on {device.upper()} ===")
    cfg = HoshiakariConfig(
        vocab_size=2048,
        d_l1=256,
        d_l2=512,
        d_l3=768,
        n_l1_enc=1,
        n_l1_dec=1,
        n_l2_layers=4,
        n_l3_layers=4,
        l1_heads=4,
        l1_kv_heads=2,
        l2_heads=8,
        l2_kv_heads=2,
        l3_heads=12,
        l3_kv_heads=3,
        use_ternary_qat=True,
    )
    model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(1, 500, (2, 64), device=device)
    l0 = None
    for step in range(6):
        opt.zero_grad(set_to_none=True)
        res = model.compute_training_loss(x, loss_chunk_size=64)
        res["loss"].backward()
        opt.step()
        if step == 0:
            l0 = float(res["loss"].item())
    l_end = float(res["loss"].item())
    print(f"  1.58-bit Ternary QAT 6 steps: loss {l0:.3f} -> {l_end:.3f} (zero NaN, STE grad OK)")
    assert torch.isfinite(res["loss"]) and l_end < l0


if __name__ == "__main__":
    test_preset_specs()
    test_gpu_train_kd_and_recgen()
    test_ternary_158bit_qat()
    print("\nALL HOSHIAKARI NATIVE PHOTON TESTS PASSED!")
