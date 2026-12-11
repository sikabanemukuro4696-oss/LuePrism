"""Seiritsu 3D Thinking Cube (`縦 × 横 × 厚み` — Width x Depth x Perspective-Thickness).

Breaks the flat 1D/2D limitation of standard LLMs by representing latent L3 reasoning as
a 3-dimensional tensor `[X: Branches (Width), Z: Perspectives (Thickness), D]` evolving
iteratively along `Y: Equilibrium Depth` until contradiction energy `E(z)` converges:

  - **X-axis (横 / Width)**: Multiple parallel hypothesis branches (`DeepConf` pruning).
  - **Y-axis (縦 / Depth)**: Energy-Based Equilibrium loop (`E(z)` minimization — stops
    early on easy tasks, thinks deeper automatically on contradictory/hard tasks!).
  - **Z-axis (厚み / Thickness)**: 3 stacked cognitive perspective layers per branch:
      - `z=0` **Proposer** (creative synthesis / hypothesis generation)
      - `z=1` **Critic** (adversarial falsification / flaw & contradiction detection)
      - `z=2` **Integrator** (grounded constraint satisfaction & consensus)
    Perspectives interact via **Z-axis Cross-Attention (Internal Society-of-Mind Debate)**
    on EVERY depth step, collapsing blind spots that 1D & 2D reasoning miss!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Thinking3DStats:
    mode: str
    branches_x: int
    perspectives_z: int
    depth_steps_executed: int
    initial_energy: float
    final_energy: float
    perspective_consensus: float  # cosine similarity across Z-axis perspectives in [-1, 1]
    elapsed_ms: float


class PerspectiveAdapter(nn.Module):
    """Lightweight Rank-r perspective LoRA (`Proposer` / `Critic` / `Integrator`) along Z-axis."""

    def __init__(self, dim: int, rank: int = 16) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.down.weight, std=0.02)
            nn.init.normal_(self.up.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(F.silu(self.down(self.norm(x))))


class Seiritsu3DThinkingCube(nn.Module):
    """3D Latent Reasoning Engine operating on `[X_branches, Z_perspectives, D]` in L3 space."""

    PERSPECTIVE_NAMES = ("Proposer", "Critic", "Integrator")

    def __init__(
        self,
        d_l3: int = 1024,
        num_perspectives: int = 3,
        num_heads: int = 8,
        lora_rank: int = 16,
    ) -> None:
        super().__init__()
        self.d_l3 = d_l3
        self.num_perspectives = num_perspectives

        # Z-axis perspective embeddings & dedicated cognitive adapters (Proposer / Critic / Integrator)
        self.z_embed = nn.Parameter(torch.randn(1, num_perspectives, d_l3) * 0.05)
        self.z_adapters = nn.ModuleList([PerspectiveAdapter(d_l3, rank=lora_rank) for _ in range(num_perspectives)])

        # Z-axis Internal Debate Attention + Cortical Inhibitory Critic Gate (Proposer * sigmoid(Critic)!)
        self.z_norm = nn.RMSNorm(d_l3)
        self.z_attn = nn.MultiheadAttention(d_l3, num_heads, batch_first=True)
        self.z_gate = nn.Parameter(torch.full((d_l3,), 0.15))
        self.critic_inhibit = nn.Linear(d_l3, d_l3, bias=True)
        self.z_readout_weights = nn.Parameter(torch.tensor([0.5, 0.1, 0.4]))

        # X-axis Cross-Branch Resonance (surviving hypothesis branches share breakthroughs!)
        self.x_norm = nn.RMSNorm(d_l3)
        self.x_attn = nn.MultiheadAttention(d_l3, num_heads, batch_first=True)
        self.x_gate = nn.Parameter(torch.full((d_l3,), 0.15))

        # Shared Y-axis Equilibrium Transition FFN (refines state toward lower energy)
        self.y_norm = nn.RMSNorm(d_l3)
        self.y_ffn = nn.Sequential(
            nn.Linear(d_l3, d_l3 * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_l3 * 2, d_l3, bias=False),
        )
        self.y_gate = nn.Parameter(torch.full((d_l3,), 0.35))

        # Contradiction / Constraint Energy Head `E(z) >= 0`
        self.energy_head = nn.Sequential(
            nn.RMSNorm(d_l3),
            nn.Linear(d_l3, d_l3 // 4),
            nn.SiLU(),
            nn.Linear(d_l3 // 4, 1),
        )

    def compute_energy(self, cube: torch.Tensor, target_constraints: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Computes per-branch total contradiction energy `E(z)` [X]:
          1. Learned energy scalar `softplus(E_theta(z))`
          2. Z-axis Perspective Disagreement (variance across Proposer / Critic / Integrator)
          3. Optional external constraint violation MSE (for verifiable constraint-satisfaction!)
        """
        # cube: [X, Z, D]
        mean_z = cube.mean(dim=1, keepdim=True)  # [X, 1, D]
        z_disagreement = (cube - mean_z).pow(2).mean(dim=(1, 2))  # [X]
        learned_e = F.softplus(self.energy_head(mean_z.squeeze(1))).squeeze(-1) * 0.25  # [X]
        total_e = z_disagreement + learned_e
        if target_constraints is not None:
            # target_constraints: [1, D] representing satisfied multi-constraint solution
            cons_err = (mean_z.squeeze(1) - target_constraints).pow(2).mean(dim=-1)
            total_e = total_e + cons_err
        return total_e

    def perspective_consensus(self, cube: torch.Tensor) -> float:
        """Average pairwise cosine similarity across Z-axis perspectives (1.0 = full consensus)."""
        if cube.shape[1] <= 1:
            return 1.0
        normed = F.normalize(cube.float(), p=2, dim=-1)  # [X, Z, D]
        sim = torch.bmm(normed, normed.transpose(1, 2))  # [X, Z, Z]
        z = cube.shape[1]
        off_diag = (sim.sum(dim=(1, 2)) - z) / (z * (z - 1))
        return float(off_diag.mean().item())

    def think(
        self,
        seed_state: torch.Tensor,
        num_branches_x: int = 4,
        max_depth_y: int = 8,
        enable_z_thickness: bool = True,
        enable_x_resonance: bool = True,
        energy_tol: float = 0.08,
        target_constraints: Optional[torch.Tensor] = None,
        perspective_inputs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Thinking3DStats]:
        """Executes 1D, 2D, or full 3D Thinking (`X width x Y depth x Z thickness`).

        Args:
          seed_state: `[1, D]` initial L3 concept vector.
          perspective_inputs: Optional `[1, Z, D]` distinct views for Proposer / Critic / Integrator!
        """
        t0 = time.perf_counter()
        dev = seed_state.device
        dt = seed_state.dtype
        z_dim = self.num_perspectives if enable_z_thickness else 1

        # Initialize 3D Cube: [X, Z, D]
        if enable_z_thickness and perspective_inputs is not None:
            cube = perspective_inputs.expand(num_branches_x, z_dim, self.d_l3).clone() + self.z_embed.to(dt)
        else:
            cube = seed_state.unsqueeze(1).expand(num_branches_x, z_dim, self.d_l3).clone()
            if enable_z_thickness:
                cube = cube + self.z_embed.to(dt)
        if num_branches_x > 1:
            # Deterministic small branch exploration spread (zero noise variance across eval calls!)
            spread = torch.linspace(-0.02, 0.02, num_branches_x, device=dev, dtype=dt).view(num_branches_x, 1, 1)
            cube = cube + spread

        e_init = float(self.compute_energy(cube, target_constraints).min().item())
        steps_done = 0

        for step in range(max_depth_y):
            steps_done += 1

            # 1. Z-Axis (Thickness): Distinct cognitive perspective transforms + Cortical Inhibitory Gate + Debate!
            if enable_z_thickness:
                z_slices = [self.z_adapters[zi](cube[:, zi : zi + 1, :]) for zi in range(z_dim)]
                # Cortical Inhibitory Gating: Critic (z=1) selectively gates Proposer (z=0) without signal collapse!
                if z_dim >= 2:
                    inhibit_mask = torch.sigmoid(z_slices[1] + 0.1 * self.critic_inhibit(z_slices[1]))
                    z_slices[0] = 0.65 * z_slices[0] + 0.35 * (z_slices[0] * (2.0 * inhibit_mask))
                cube = torch.cat(z_slices, dim=1)  # [X, Z, D]
                z_in = self.z_norm(cube)
                z_debated, _ = self.z_attn(z_in, z_in, z_in, need_weights=False)
                cube = cube + self.z_gate.view(1, 1, -1) * z_debated
            else:
                cube = self.z_adapters[0](cube)

            # 2. X-Axis (Width): Cross-Branch Resonance across parallel hypotheses
            if enable_x_resonance and num_branches_x > 1:
                b_summary = cube.mean(dim=1, keepdim=False).unsqueeze(0)  # [1, X, D]
                x_in = self.x_norm(b_summary)
                x_shared, _ = self.x_attn(x_in, x_in, x_in, need_weights=False)
                cube = cube + self.x_gate.view(1, 1, -1) * x_shared.squeeze(0).unsqueeze(1)

            # 3. Y-Axis (Depth): Equilibrium refinement step toward lower contradiction energy
            delta_y = self.y_ffn(self.y_norm(cube))
            cube = cube + self.y_gate.view(1, 1, -1) * delta_y

            # Equilibrium early-exit check: stop when best branch energy reaches equilibrium!
            cur_energies = self.compute_energy(cube, target_constraints)
            if float(cur_energies.min().item()) < energy_tol:
                break

        final_energies = self.compute_energy(cube, target_constraints)
        best_branch = int(final_energies.argmin().item())
        if enable_z_thickness and z_dim == self.num_perspectives:
            zw = F.softmax(self.z_readout_weights.to(dt), dim=0).view(z_dim, 1)
            winner = (cube[best_branch] * zw).sum(dim=0, keepdim=True)  # [1, D] weighted Z-synthesis!
        else:
            winner = cube[best_branch].mean(dim=0, keepdim=True)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mode_name = (
            "3D (Width x Depth x Thickness)"
            if (num_branches_x > 1 and enable_z_thickness)
            else ("2D (Width x Depth)" if num_branches_x > 1 else "1D (Depth only)")
        )
        return winner, Thinking3DStats(
            mode=mode_name,
            branches_x=num_branches_x,
            perspectives_z=z_dim,
            depth_steps_executed=steps_done,
            initial_energy=e_init,
            final_energy=float(final_energies[best_branch].item()),
            perspective_consensus=self.perspective_consensus(cube[best_branch : best_branch + 1]),
            elapsed_ms=elapsed_ms,
        )
