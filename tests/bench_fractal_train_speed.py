"""Raw Training Throughput (tok/s) Profiler & Speedup Benchmark for SeiritsuFractalLM on RTX 5060 Ti.

1. Profiles exact millisecond breakdown of a single `fractal-seiritsu-150m` training step
   (L1 Enc, Fractal Core, L1 Dec, lm_head+Loss, Parallel-4 L1, Backward, Optimizer).
2. Benchmarks 5 concrete raw-speed optimizations head-to-head (exact tok/s & Peak VRAM):
   - S0_Baseline         : Current `SeiritsuFractalLM` (`loss_chunk=2048`, `par_l1=every step`, `ns=5`, `delta_chunk=64`)
   - S1_NoChunkLoop_CE   : Vectorized single-shot `lm_head + CE` (eliminates Python chunk loop)
   - S2_ParL1_Throttle   : Run `Parallel-4 L1` 1-in-4 steps (cuts 2nd L1 dec + 49K lm_head by 75%!)
   - S3_DeltaChunk128    : `deltanet_chunk_size=128` + `Muon ns_steps=3`
   - S4_All_Speedups     : S1 + S2 + S3 combined!
"""

from __future__ import annotations

import time
from typing import Dict

import torch
import torch.nn.functional as F

from lueprism.models.seiritsu_fractal_lm import FRACTAL_SEIRITSU_PRESETS, SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


def profile_breakdown(device: torch.device) -> None:
    print("\n=== 1. Exact Step-Time Breakdown (fractal-seiritsu-150m, B=4, T=1024 = 4,096 tok/step) ===")
    cfg = SeiritsuFractalConfig(**FRACTAL_SEIRITSU_PRESETS["fractal-seiritsu-150m"].to_dict())
    m = SeiritsuFractalLM(cfg).to(device, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.02, adamw_lr=4e-4, weight_decay=0.01)
    x = torch.randint(0, cfg.vocab_size, (4, 1024), device=device)

    # Warmup
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        m.compute_training_loss(x, kd_weight=0.0)["loss"].backward()
        opt.step()
    torch.cuda.synchronize()

    ev = lambda: torch.cuda.Event(enable_timing=True)
    e0, e1, e2, e3, e4 = ev(), ev(), ev(), ev(), ev()

    opt.zero_grad(set_to_none=True)
    e0.record()
    out_f = m.forward_fractal(x, return_aux=True)
    e1.record()

    # Main lm_head + CE + Z-Loss
    h = out_f["hidden_states"]
    logits = m.lm_head(h).float()
    ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), x.reshape(-1))
    # Parallel-4 L1 lm_head + CE
    p_logits = m.lm_head(out_f["parallel_l1_hidden"]).float()
    par_ce = F.cross_entropy(p_logits.reshape(-1, cfg.vocab_size), x.reshape(-1))
    loss = ce + 0.25 * par_ce + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]
    e2.record()

    loss.backward()
    e3.record()

    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    e4.record()
    torch.cuda.synchronize()

    t_fwd = e0.elapsed_time(e1)
    t_head = e1.elapsed_time(e2)
    t_bwd = e2.elapsed_time(e3)
    t_opt = e3.elapsed_time(e4)
    tot = t_fwd + t_head + t_bwd + t_opt
    print(
        f"  Forward(fractal): {t_fwd:6.1f} ms ({100*t_fwd/tot:4.1f}%)\n"
        f"  lm_head + loss  : {t_head:6.1f} ms ({100*t_head/tot:4.1f}%)\n"
        f"  Backward        : {t_bwd:6.1f} ms ({100*t_bwd/tot:4.1f}%)\n"
        f"  Muon+AdamW step : {t_opt:6.1f} ms ({100*t_opt/tot:4.1f}%)\n"
        f"  TOTAL           : {tot:6.1f} ms ({4096.0 / (tot/1000.0):,.0f} tok/s)"
    )
    del m, opt
    torch.cuda.empty_cache()


def bench_variant(
    name: str,
    device: torch.device,
    deltanet_chunk: int = 64,
    ns_steps: int = 5,
    single_shot_ce: bool = False,
    par_l1_every: int = 1,
    n_steps: int = 12,
) -> Dict[str, float]:
    cfg = SeiritsuFractalConfig(**FRACTAL_SEIRITSU_PRESETS["fractal-seiritsu-150m"].to_dict())
    cfg.deltanet_chunk_size = deltanet_chunk
    m = SeiritsuFractalLM(cfg).to(device, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.02, adamw_lr=4e-4, weight_decay=0.01, ns_steps=ns_steps)
    bsz, seq_len = 4, 1024
    toks_per_step = bsz * seq_len
    x = torch.randint(0, cfg.vocab_size, (bsz, seq_len), device=device)

    def _run_step(step_i: int) -> None:
        do_par = (step_i % par_l1_every) == 0
        m.config.enable_parallel_l1 = do_par
        opt.zero_grad(set_to_none=True)
        if not single_shot_ce:
            out = m.compute_training_loss(
                x, kd_weight=0.0, parallel_l1_weight=(0.25 if do_par else 0.0), loss_chunk_size=2048
            )
            loss = out["loss"]
        else:
            out_f = m.forward_fractal(x, return_aux=True)
            logits = m.lm_head(out_f["hidden_states"]).float()
            ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), x.reshape(-1))
            z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
            loss = ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]
            if do_par and "parallel_l1_hidden" in out_f:
                p_logits = m.lm_head(out_f["parallel_l1_hidden"]).float()
                par_ce = F.cross_entropy(p_logits.reshape(-1, cfg.vocab_size), x.reshape(-1))
                loss = loss + 0.25 * par_ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    # Warmup
    for i in range(3):
        _run_step(i)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_steps):
        _run_step(i)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps = (n_steps * toks_per_step) / dt
    ms = (dt * 1000.0) / n_steps
    vram_gb = torch.cuda.max_memory_allocated() / 1024**3
    del m, opt
    torch.cuda.empty_cache()
    return {"name": name, "tps": tps, "ms": ms, "vram_gb": vram_gb}


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"=== SeiritsuFractalLM Raw Training Speed Benchmark on {torch.cuda.get_device_name(0)} ===")
    profile_breakdown(dev)

    print("\n=== 2. Head-to-Head Throughput Speedups (B=4, T=1024 = 4,096 tok/step) ===")
    r0 = bench_variant("S0_Baseline", dev, deltanet_chunk=64, ns_steps=5, single_shot_ce=False, par_l1_every=1)
    r1 = bench_variant("S1_NoChunkLoop_CE", dev, deltanet_chunk=64, ns_steps=5, single_shot_ce=True, par_l1_every=1)
    r2 = bench_variant("S2_ParL1_1in4", dev, deltanet_chunk=64, ns_steps=5, single_shot_ce=False, par_l1_every=4)
    r3 = bench_variant("S3_Delta128_NS3", dev, deltanet_chunk=128, ns_steps=3, single_shot_ce=False, par_l1_every=1)
    r4 = bench_variant("S4_S2+S3_Chunked", dev, deltanet_chunk=128, ns_steps=3, single_shot_ce=False, par_l1_every=4)

    for r in (r0, r1, r2, r3, r4):
        sp = r["tps"] / r0["tps"]
        print(
            f"  [{r['name']:18s}] {r['tps']:8,.0f} tok/s ({sp:4.2f}x) | {r['ms']:6.1f} ms/step | VRAM={r['vram_gb']:.2f} GB"
        )


if __name__ == "__main__":
    main()
