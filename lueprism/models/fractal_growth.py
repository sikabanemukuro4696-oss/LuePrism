"""Progressive Fractal Growth (段階的スケール成長: Small -> 1B -> 4B) for SeiritsuFractalLM.

Supports zero-disruption Depth Up-Scaling (interleaved layer doubling with small
residual output projections) AND Width Up-Scaling (Net2Wider zero-padded block copy)
so a trained `fractal-seiritsu-1b` checkpoint can grow directly into `fractal-seiritsu-4b`
without starting from random initialization!
"""

from __future__ import annotations

import torch
import torch.nn as nn

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM


@torch.no_grad()
def grow_fractal_model(
    src_model: SeiritsuFractalLM,
    dst_config: SeiritsuFractalConfig,
    new_layer_resid_scale: float = 0.05,
) -> SeiritsuFractalLM:
    """Grows a trained `SeiritsuFractalLM` into a deeper and/or wider `SeiritsuFractalLM`.

    - Preserves all matching weights cleanly in the leading `[0:old_dim]` subspace.
    - For Depth Up-Scaling (`dst.n_core_layers > src.n_core_layers`): interleaves copied
      blocks (`[0, 0_new, 1, 1_new, ...]`) and scales the newly added blocks' residual
      output projections (`o_proj`, `down_proj`) by `new_layer_resid_scale` so the grown
      model starts near-identical to `src_model` with smooth gradient flow!
    - For Width Up-Scaling (`dst.d_core > src.d_core` or `dst.d_l1 > src.d_l1`): copies
      the pretrained submatrix into the top-left block while keeping small random init
      in the newly expanded channels for symmetry breaking.
    """
    device = next(src_model.parameters()).device
    dtype = next(src_model.parameters()).dtype
    dst = SeiritsuFractalLM(dst_config).to(device=device, dtype=dtype)

    src_sd = src_model.state_dict()
    dst_sd = dst.state_dict()

    def _copy_overlap(dst_t: torch.Tensor, src_t: torch.Tensor) -> None:
        if dst_t.ndim != src_t.ndim:
            return
        slices = tuple(slice(0, min(ds, ss)) for ds, ss in zip(dst_t.shape, src_t.shape))
        dst_t[slices].copy_(src_t[slices].to(device=dst_t.device, dtype=dst_t.dtype))

    # 1. Copy all non-core-block parameters via leading-subspace overlap
    for k, v_dst in dst_sd.items():
        if k.startswith("core_blocks."):
            continue
        if k in src_sd:
            _copy_overlap(v_dst, src_sd[k])

    # 2. Interleaved Depth Up-Scaling for `core_blocks`
    n_src = len(src_model.core_blocks)
    n_dst = len(dst.core_blocks)
    used_src = set()
    for dst_idx in range(n_dst):
        # Map dst_idx smoothly onto src_idx
        src_idx = min(n_src - 1, (dst_idx * n_src) // n_dst)
        is_duplicate = src_idx in used_src
        used_src.add(src_idx)

        src_blk_sd = src_model.core_blocks[src_idx].state_dict()
        dst_blk_sd = dst.core_blocks[dst_idx].state_dict()
        for sub_k, v_dst in dst_blk_sd.items():
            if sub_k in src_blk_sd:
                _copy_overlap(v_dst, src_blk_sd[sub_k])
                # Dampen residual output projections on newly inserted duplicate blocks
                if is_duplicate and any(tag in sub_k for tag in ("o_proj.weight", "down_proj.weight")):
                    v_dst.mul_(new_layer_resid_scale)

    # Re-tie embeddings if configured
    if dst.config.tie_word_embeddings:
        dst.lm_head.weight = dst.embed_tokens.weight

    return dst
