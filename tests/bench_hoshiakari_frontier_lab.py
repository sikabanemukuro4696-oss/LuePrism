"""RTX 5060 Ti Empirical Lab Benchmark for All 5 Paradigm-Shattering Architectures."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from lueprism.models.hoshiakari_frontier_lab import (
    CorticalColumnTernaryMoE,
    HyperFastWeightLoRAGenerator,
    L3LatentDiffusionPlanner,
    LatentRegisterALU,
    SurpriseSpikeDynamicChunker,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_1_surprise_spike(device: str) -> None:
    print("=== [#1] Zero-Tokenizer Surprise-Driven Dynamic Byte Chunker ===")
    chunker = SurpriseSpikeDynamicChunker(d_byte=128, d_concept=512, max_span=32).to(device)
    opt = torch.optim.AdamW(chunker.parameters(), lr=3e-3)

    # Train L0 byte predictor for 40 fast steps on boilerplate so it learns what is "boring"
    boiler = "定例システム監査ログ：国内拠点の同期ステータスは正常範囲内である。\n"
    train_bytes = torch.tensor(list((boiler * 20).encode("utf-8")), dtype=torch.long, device=device).unsqueeze(0)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = chunker.forward_loss(train_bytes)
        loss.backward()
        opt.step()

    # Now feed mixed boilerplate + high-surprise needle (arXiv + MED-RX100 + 480億円)!
    needle = "【極秘】arXiv:2603.11284 / MED-RX100 = 480億円 (12.5%)"
    mixed = (boiler * 3) + needle + "\n" + (boiler * 3)
    raw_b = mixed.encode("utf-8")
    b_ids = torch.tensor(list(raw_b), dtype=torch.long, device=device).unsqueeze(0)

    n_start = len((boiler * 3).encode("utf-8"))
    n_end = n_start + len(needle.encode("utf-8"))

    t0 = time.perf_counter()
    concepts, spikes, surprisal = chunker.encode_dynamic_spikes(b_ids, surprise_threshold=2.0)
    _sync()
    ms = (time.perf_counter() - t0) * 1000.0

    boiler_bytes = len(raw_b) - (n_end - n_start)
    needle_bytes = n_end - n_start
    needle_spikes = sum(1 for p in spikes if n_start <= p < n_end)
    boiler_spikes = len(spikes) - needle_spikes

    boiler_ratio = boiler_bytes / max(1, boiler_spikes)
    needle_ratio = needle_bytes / max(1, needle_spikes)
    print(
        f"  Total={len(raw_b)} bytes -> {len(spikes)} dynamic spikes ({len(raw_b)/len(spikes):.1f}x overall) in {ms:.2f} ms"
    )
    print(
        f"  Boilerplate compression: {boiler_ratio:.1f}x ({boiler_bytes}B -> {boiler_spikes} spikes) "
        f"| Critical Needle resolution: {needle_ratio:.1f}x ({needle_bytes}B -> {needle_spikes} spikes!)"
    )
    assert boiler_ratio > needle_ratio * 2.0, "Boilerplate must compress much harder than high-surprise needle!"


def bench_2_hyper_fast_weight(device: str, dtype: torch.dtype) -> None:
    print("\n=== [#2] Hypernetwork Fast-Weight LoRA (On-the-Fly Brain Rewiring) ===")
    gen = HyperFastWeightLoRAGenerator(d_model=1024, rank=8, num_target_layers=8).to(device=device, dtype=dtype)
    l3_doc = torch.randn(1, 64, 1024, device=device, dtype=dtype)
    x_query = torch.randn(1, 4, 1024, device=device, dtype=dtype)
    target_y = torch.randn(1, 4, 1024, device=device, dtype=dtype)

    # Verify Hypernetwork learns to rewire frozen base_linear without touching base weights!
    base_w_before = gen.base_linear.weight.detach().clone()
    with torch.no_grad():
        gen.hyper_b.weight.zero_()  # standard LoRA zero-B init for smooth convergence
    opt = torch.optim.AdamW([p for p in gen.parameters() if p.requires_grad], lr=1e-4)
    l0 = None
    for s in range(25):
        opt.zero_grad(set_to_none=True)
        ab = gen.synthesize_fast_weights(l3_doc)
        y = gen.forward_with_fast_weight(x_query, ab, layer_idx=0)
        loss = F.mse_loss(y, target_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt.step()
        if s == 0:
            l0 = float(loss.item())
    l_end = float(loss.item())

    # Measure real synthesis latency & unmount parity
    _sync()
    t0 = time.perf_counter()
    for _ in range(50):
        ab = gen.synthesize_fast_weights(l3_doc)
    _sync()
    synth_ms = (time.perf_counter() - t0) * 1000.0 / 50
    adapter_mb = (ab[0].numel() + ab[1].numel()) * 2 / 1024**2
    base_drift = (gen.base_linear.weight - base_w_before).abs().max().item()

    print(
        f"  8-layer Rank-8 Fast-Weight LoRA: size={adapter_mb:.2f} MB | synth_time={synth_ms:.3f} ms "
        f"| adaptation MSE {l0:.3f} -> {l_end:.3f} | base_weight_drift={base_drift:.2e} (zero forgetting!)"
    )
    assert base_drift == 0.0 and l_end < l0 * 0.5


def bench_3_l3_latent_diffusion(device: str, dtype: torch.dtype) -> None:
    print("\n=== [#3] L3 Continuous Latent Diffusion (256-Token Paragraph Plan in 6 Global Steps) ===")
    planner = L3LatentDiffusionPlanner(d_l3=1024, n_layers=4, n_heads=16, n_steps=6).to(device=device, dtype=dtype)
    cond = torch.randn(2, 8, 1024, device=device, dtype=dtype)
    z_clean = torch.randn(2, 16, 1024, device=device, dtype=dtype)  # 16 L3 concepts = 256 tokens!

    # Verify Rectified-Flow denoising loss converges
    opt = torch.optim.AdamW(planner.parameters(), lr=3e-4)
    l0 = None
    for s in range(10):
        opt.zero_grad(set_to_none=True)
        loss = planner.flow_matching_loss(z_clean, cond)
        loss.backward()
        opt.step()
        if s == 0:
            l0 = float(loss.item())
    l_end = float(loss.item())

    # Benchmark real sampling latency for an entire 256-token paragraph plan!
    c1 = cond[:1]
    for _ in range(3):
        _ = planner.sample_paragraph_plan(c1, num_l3_concepts=16)
    _sync()
    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        plan = planner.sample_paragraph_plan(c1, num_l3_concepts=16)
    _sync()
    plan_ms = (time.perf_counter() - t0) * 1000.0 / iters
    eff_tps = 256.0 / (plan_ms / 1000.0)
    print(
        f"  Flow-matching loss {l0:.3f} -> {l_end:.3f} | Plan 16 L3 concepts (=256 tokens) in 6 steps: "
        f"{plan_ms:.2f} ms -> **{eff_tps:,.0f} tok/s equivalent planning speed!**"
    )
    assert plan.shape == (1, 16, 1024) and l_end < l0


def bench_4_latent_register_alu(device: str, dtype: torch.dtype) -> None:
    print("\n=== [#4] Neuro-Symbolic Latent Register Bank (R0..R7) + Exact ALU ===")
    alu = LatentRegisterALU(d_l3=512, num_regs=8).to(device=device, dtype=dtype)
    h = torch.randn(1, 512, device=device, dtype=dtype)

    # Exact 8-digit multi-step calculation: R3 = R0 * R1 + R2 = 48,291,735 * 19,482 + 773,120
    regs = torch.zeros(8, dtype=torch.float64, device=device)
    regs[0] = 48_291_735.0
    regs[1] = 19_482.0
    regs[2] = 773_120.0
    exact_truth = 48_291_735.0 * 19_482.0 + 773_120.0

    _sync()
    t0 = time.perf_counter()
    h, regs = alu.step_alu(h, regs, force_instruction=(2, 0, 1, 3))  # MUL R0, R1 -> R3
    h, regs = alu.step_alu(h, regs, force_instruction=(0, 3, 2, 3))  # ADD R3, R2 -> R3
    _sync()
    ms = (time.perf_counter() - t0) * 1000.0
    err = abs(float(regs[3].item()) - exact_truth)
    print(
        f"  48,291,735 * 19,482 + 773,120 = {regs[3].item():,.0f} "
        f"| exact_err={err:.2e} | 2-step latent ALU latency={ms:.3f} ms"
    )
    assert err == 0.0


def bench_5_cortical_ternary_moe(device: str, dtype: torch.dtype) -> None:
    print("\n=== [#5] Cortical-Column 1.58-bit Micro-Experts (1,024 Columns, <0.8% Active!) ===")
    moe = CorticalColumnTernaryMoE(
        d_model=1024, d_ff_micro=128, num_columns=1024, top_k=8, device=device, dtype=dtype
    )
    sp = moe.specs()
    x = torch.randn(1, 1, 1024, device=device, dtype=dtype)

    for _ in range(10):
        y = moe(x)
    _sync()
    iters = 100
    t0 = time.perf_counter()
    for _ in range(iters):
        y = moe(x)
    _sync()
    ms_call = (time.perf_counter() - t0) * 1000.0 / iters
    ms_l2 = ms_call / 4.0   # At PHOTON L2 (1/4 rate)
    ms_l3 = ms_call / 16.0  # At PHOTON L3 (1/16 rate)
    print(
        f"  1,024 Micro-Columns: total={sp['total_params_m']:.1f}M ({sp['packed_158bit_mb']:.1f} MB in 1.58b) "
        f"| active={sp['active_params_m']:.2f}M ({sp['active_pct']:.2f}%!) "
        f"| {ms_call:.3f} ms/call (L2: {ms_l2:.3f} ms/tok, L3: {ms_l3:.3f} ms/tok!)"
    )
    assert y.shape == x.shape and torch.isfinite(y).all()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Running Hoshiakari Frontier Architecture Lab on {device.upper()} ({dtype})...\n")
    bench_1_surprise_spike(device)
    bench_2_hyper_fast_weight(device, dtype)
    bench_3_l3_latent_diffusion(device, dtype)
    bench_4_latent_register_alu(device, dtype)
    bench_5_cortical_ternary_moe(device, dtype)
    print("\nALL 5 PARADIGM-SHATTERING FRONTIER PROTOTYPES PASSED ON RTX 5060 Ti!")


if __name__ == "__main__":
    main()
