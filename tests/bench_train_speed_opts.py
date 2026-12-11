"""RTX 5060 Ti Training Speedup Benchmark for 3-Level PHOTON:
Compares Baseline Full-152K-Vocab KD vs Top-64 Sparse KD vs Top-64 + Interleaved KD (`kd_every=2`).
"""

from __future__ import annotations

import time
import torch
from transformers import AutoModelForCausalLM

from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


def bench_mode(student, teacher, ids, kd_topk: int, kd_every: int, steps: int = 8) -> dict:
    dev = ids.device
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-4, fused=True)
    # Warmup 2 steps
    for s in range(2):
        opt.zero_grad(set_to_none=True)
        run_kd = (s % kd_every) == 0
        t_logits = None
        if run_kd:
            with torch.no_grad():
                t_logits = teacher(input_ids=ids, use_cache=False).logits
        out = student.compute_loss(
            ids, teacher_logits=t_logits, ce_weight=0.5, kd_weight=1.0 if run_kd else 0.0,
            rec_weight=0.2, div_weight=0.3, kd_topk=kd_topk, reverse_kd_alpha=0.3
        )
        out["loss"].backward()
        opt.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    last_kd = 0.0
    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        run_kd = (s % kd_every) == 0
        t_logits = None
        if run_kd:
            with torch.no_grad():
                t_logits = teacher(input_ids=ids, use_cache=False).logits
        out = student.compute_loss(
            ids, teacher_logits=t_logits, ce_weight=0.5, kd_weight=1.0 if run_kd else 0.0,
            rec_weight=0.2, div_weight=0.3, kd_topk=kd_topk, reverse_kd_alpha=0.3
        )
        assert torch.isfinite(out["loss"]), "Non-finite loss!"
        if run_kd:
            last_kd = float(out["kd_loss"].item())
        out["loss"].backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps = (steps * ids.numel()) / max(1e-6, dt)
    vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
    return {"tps": round(tps, 1), "ms_per_step": round(dt / steps * 1000.0, 1), "vram_gb": round(vram_gb, 2), "kd_loss": round(last_kd, 4)}


def main() -> None:
    dev = torch.device("cuda")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    student = Tomoshibi3LevelPHOTON(base, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0).to(dev, dtype=torch.bfloat16)
    student.enable_gradient_checkpointing(True)
    # Train bridges only in 8GB local bench so both 1.5B student + 1.5B frozen teacher fit comfortably in 8GB!
    student.freeze_backbone()

    teacher = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    ids = torch.randint(100, 10000, (1, 1024), device=dev, dtype=torch.long)

    print("=== Training Speedup Benchmark on RTX 5060 Ti (B=1, T=1024, 1.5B Student + 1.5B Teacher) ===")
    r_full = bench_mode(student, teacher, ids, kd_topk=0, kd_every=1)
    print(f"  [1] Baseline Full 152K-Vocab KD:       {r_full['tps']:7.1f} tok/s | {r_full['ms_per_step']:6.1f} ms/step | VRAM={r_full['vram_gb']:.2f} GB | kd={r_full['kd_loss']}")
    r_top64 = bench_mode(student, teacher, ids, kd_topk=64, kd_every=1)
    print(f"  [2] Top-64 Sparse KD:                  {r_top64['tps']:7.1f} tok/s | {r_top64['ms_per_step']:6.1f} ms/step | VRAM={r_top64['vram_gb']:.2f} GB | kd={r_top64['kd_loss']} | Speedup={r_top64['tps']/r_full['tps']:.2f}x")
    r_inter = bench_mode(student, teacher, ids, kd_topk=64, kd_every=2)
    print(f"  [3] Top-64 + Interleaved KD (every 2): {r_inter['tps']:7.1f} tok/s | {r_inter['ms_per_step']:6.1f} ms/step | VRAM={r_inter['vram_gb']:.2f} GB | kd={r_inter['kd_loss']} | Speedup={r_inter['tps']/r_full['tps']:.2f}x")
    assert r_top64["tps"] > r_full["tps"] * 1.15, "Top-64 Sparse KD should be significantly faster than full 152K vocab KD!"
    assert r_inter["tps"] > r_top64["tps"], "Interleaved KD should be faster than every-step KD!"
    print("ALL TRAINING SPEEDUP BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()
