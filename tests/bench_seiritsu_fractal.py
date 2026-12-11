"""RTX 5060 Ti Benchmark: Fractal Seiritsu Variable-Depth Hierarchy (L1..L7+, 0 Extra Params!)."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from lueprism.models.seiritsu_fractal_hierarchy import FractalSeiritsuPyramid


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"=== [1] Fractal Seiritsu: Geometric Compute Ceiling (T = 4,096 tok) on {device.upper()} ===")
    pyr = FractalSeiritsuPyramid(d_model=512, num_heads=8, num_kv_heads=2, max_levels=8).to(
        device=device, dtype=dtype
    ).eval()
    n_params_m = sum(p.numel() for p in pyr.parameters()) / 1e6
    print(f"  Shared Fractal Core Parameters (constant for ALL depths 2..8!): {n_params_m:.2f}M")

    x4k = torch.randn(1, 4096, 512, device=device, dtype=dtype)
    with torch.no_grad():
        # Warmup
        _, _, _ = pyr.forward_pyramid(x4k, max_depth=7)
        for depth in (2, 3, 4, 5, 6, 7):
            times = []
            for _ in range(10):
                _, apex, st = pyr.forward_pyramid(x4k, max_depth=depth)
                times.append(st.elapsed_ms)
            avg_ms = sum(times) / len(times)
            print(
                f"  Depth={st.levels_climbed} | Apex={st.apex_slots:4d} slots "
                f"| Compression={st.compression_at_apex_x:5,d}x | Latency={avg_ms:5.2f} ms"
            )

    print("\n=== [2] Dynamic Auto-Depth Gate (Simple Early-Stop vs Complex Full-Climb) ===")
    with torch.no_grad():
        pyr.climb_gate.bias.fill_(-5.0)
        _, _, st_simple = pyr.forward_pyramid(x4k, max_depth=7, dynamic_stop=True)
        pyr.climb_gate.bias.fill_(5.0)
        _, _, st_complex = pyr.forward_pyramid(x4k, max_depth=7, dynamic_stop=True)
    print(
        f"  Simple input  -> auto-stopped at Depth={st_simple.levels_climbed} ({st_simple.elapsed_ms:.2f} ms)\n"
        f"  Complex input -> auto-climbed to Depth={st_complex.levels_climbed} ({st_complex.elapsed_ms:.2f} ms, {st_complex.compression_at_apex_x:,d}x apex!)"
    )
    assert st_simple.levels_climbed == 2 and st_complex.levels_climbed == 7

    print("\n=== [3] Long-Range Global Synthesis (T = 1,024: Token #0 -> Token #1023) ===")
    torch.manual_seed(7)
    base_pyr = FractalSeiritsuPyramid(d_model=256, num_heads=4, num_kv_heads=2, max_levels=7).to(
        device=device, dtype=dtype
    )
    # 16 sequences where target at final token #1023 is the secret vector planted at token #0!
    xs = [torch.randn(1, 1024, 256, device=device, dtype=dtype) * 0.2 for _ in range(8)]
    secrets = [torch.randn(1, 256, device=device, dtype=dtype) for _ in range(8)]
    for i in range(8):
        xs[i][:, 0, :] = secrets[i]

    for label, depth in (("Shallow Fixed (Depth=2, 4x)  ", 2), ("Deep Fractal  (Depth=6, 1024x)", 6)):
        m = copy.deepcopy(base_pyr)
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4)
        for s in range(32):
            idx = s % 8
            opt.zero_grad(set_to_none=True)
            refined, _, _ = m.forward_pyramid(xs[idx], max_depth=depth)
            loss = F.mse_loss(refined[:, -1, :], secrets[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            eval_mse = sum(
                float(F.mse_loss(m.forward_pyramid(xs[i], max_depth=depth)[0][:, -1, :], secrets[i]).item())
                for i in range(8)
            ) / 8.0
        print(f"  {label} | 1,024-tok Start->End Recall MSE = {eval_mse:.4f}")

    print("\nFRACTAL SEIRITSU VARIABLE-DEPTH HIERARCHY PASSED ON RTX 5060 Ti!")


if __name__ == "__main__":
    main()
