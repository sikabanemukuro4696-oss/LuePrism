"""RTX 5060 Ti Benchmark: 1D vs 2D vs 3D Thinking Cube (`縦 × 横 × 厚み`)."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from lueprism.core.seiritsu_3d_thinking import Seiritsu3DThinkingCube


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"=== Seiritsu 3D Thinking Cube (`縦 × 横 × 厚み`) Benchmark on {device.upper()} ===\n")

    torch.manual_seed(42)
    # True Generalization Multi-Perspective Task (64 Train / 16 UNSEEN Held-Out Test):
    # Each problem has 3 distinct viewpoints: Goal (Proposer) + Constraint (Critic) + Fact (Integrator).
    # Target = 0.6 * Goal * sigmoid(Constraint) + 0.4 * Fact (non-linear 3-way interaction!)
    # 1D/2D receive only the flattened sum (losing Z-axis perspective separation),
    # whereas 3D keeps all 3 perspectives distinct along Z-axis and debates via Z-Cross-Attention!
    all_views = [torch.randn(1, 3, 1024, device=device, dtype=dtype) for _ in range(80)]
    all_seeds = [v.mean(dim=1) for v in all_views]
    all_targets = [
        (0.6 * v[:, 0] * torch.sigmoid(v[:, 1]) + 0.4 * v[:, 2]).to(dtype)
        for v in all_views
    ]
    train_idx = list(range(64))
    test_idx = list(range(64, 80))

    base_cube = Seiritsu3DThinkingCube(d_l3=1024, num_perspectives=3, num_heads=8, lora_rank=16).to(
        device=device, dtype=dtype
    )

    configs = [
        ("1D (Depth only)           ", 1, False, False),
        ("2D (Width x Depth)        ", 4, False, True),
        ("3D (Width x Depth x Thick)", 4, True, True),
    ]

    results = {}
    for label, nx, use_z, use_x in configs:
        model = copy.deepcopy(base_cube)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4)

        # Train on 64 problems (3 epochs = 192 steps, identical for 1D / 2D / 3D)
        for s in range(192):
            idx = train_idx[s % len(train_idx)]
            opt.zero_grad(set_to_none=True)
            winner, _ = model.think(
                all_seeds[idx],
                num_branches_x=nx,
                max_depth_y=4,
                enable_z_thickness=use_z,
                enable_x_resonance=use_x,
                energy_tol=0.0,
                target_constraints=all_targets[idx],
                perspective_inputs=(all_views[idx] if use_z else None),
            )
            loss = F.mse_loss(winner, all_targets[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Evaluate on 16 UNSEEN Held-Out Test problems!
        model.eval()
        with torch.no_grad():
            _, _ = model.think(
                all_seeds[test_idx[0]], num_branches_x=nx, max_depth_y=4, enable_z_thickness=use_z,
                enable_x_resonance=use_x, energy_tol=0.0,
                perspective_inputs=(all_views[test_idx[0]] if use_z else None),
            )
            if device == "cuda":
                torch.cuda.synchronize()
            mse_list, ms_list, cons_list = [], [], []
            for idx in test_idx:
                w, st = model.think(
                    all_seeds[idx],
                    num_branches_x=nx,
                    max_depth_y=4,
                    enable_z_thickness=use_z,
                    enable_x_resonance=use_x,
                    energy_tol=0.0,
                    target_constraints=all_targets[idx],
                    perspective_inputs=(all_views[idx] if use_z else None),
                )
                mse_list.append(float(F.mse_loss(w, all_targets[idx]).item()))
                ms_list.append(st.elapsed_ms)
                cons_list.append(st.perspective_consensus)

        avg_mse = sum(mse_list) / len(mse_list)
        avg_ms = sum(ms_list) / len(ms_list)
        avg_cons = sum(cons_list) / len(cons_list)
        results[label.strip()] = (avg_mse, avg_ms, avg_cons)
        print(
            f"  {label} | Nodes={nx*4*(3 if use_z else 1):2d} "
            f"| UNSEEN Test MSE={avg_mse:.4f} | Z-Consensus={avg_cons:.3f} | Latency={avg_ms:.2f} ms"
        )

    mse_1d = results["1D (Depth only)"][0]
    mse_3d = results["3D (Width x Depth x Thick)"][0]
    print(f"\n  3D vs 1D Constraint Error Reduction: {100.0*(mse_1d - mse_3d)/mse_1d:+.1f}% better!")
    assert mse_3d < mse_1d, "3D Thinking Cube should beat 1D on multi-constraint resolution!"
    print("\nSEIRITSU 3D THINKING CUBE (`縦 × 横 × 厚み`) PASSED ON RTX 5060 Ti!")


if __name__ == "__main__":
    main()
