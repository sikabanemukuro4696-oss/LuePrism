"""Adaptive Latent-Loop / Recurrent-Depth Engine (`LoopedDepthRunner`).

Brings Recurrent-Depth / Looped Transformer execution to LuePrism:
  - Runs a designated middle layer range `[loop_start, loop_end)` for `R = 1` pass on
    confident tokens (maximum speed), and dynamically loops `R = 2..max_loops` times in
    latent space with residual damping (`alpha`) whenever output entropy exceeds a threshold!
  - Works natively on `LuePrismNativeHFDecoder` (BF16 / FP8 / AWQ INT4) and supports
    parallel batching so looped reasoning stays compute-bound on RTX 5060 Ti.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.backends.adaptive_verify import compute_uncertainty
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder, _compute_inv_freq, _rope_chunk


@dataclass
class LoopedDepthStats:
    total_tokens: int
    total_loops_executed: int
    deep_loop_tokens: int
    elapsed_sec: float

    @property
    def avg_loops_per_token(self) -> float:
        return self.total_loops_executed / max(1, self.total_tokens)

    @property
    def tps(self) -> float:
        return self.total_tokens / max(1e-6, self.elapsed_sec)


@torch.inference_mode()
def generate_adaptive_looped(
    decoder: LuePrismNativeHFDecoder,
    input_ids: torch.Tensor,  # (1, S)
    max_new_tokens: int = 64,
    loop_start: Optional[int] = None,
    loop_end: Optional[int] = None,
    max_loops: int = 3,
    entropy_threshold: float = 0.85,
    damping: float = 0.35,
    eos_token_id: Optional[int] = None,
) -> Tuple[torch.Tensor, LoopedDepthStats]:
    """Decode with Entropy-Triggered Adaptive Recurrent Depth in latent space."""
    dev = decoder.device_obj
    n_l = decoder.n_layers
    l_s = loop_start if loop_start is not None else n_l // 3
    l_e = loop_end if loop_end is not None else (2 * n_l) // 3
    seq = input_ids.shape[1]
    assert seq + max_new_tokens <= decoder.max_seq_len

    inv_freq = _compute_inv_freq(
        decoder.head_dim,
        decoder.base_theta,
        dev,
        rope_params=getattr(decoder, "rope_params", None),
    )
    cos_p, sin_p = _rope_chunk(0, seq, inv_freq, torch.bfloat16)

    # Standard Prefill
    x = decoder.embed(input_ids)
    for i, layer in enumerate(decoder.layers):
        x = layer.forward_prefill(x, decoder.k_cache[i], decoder.v_cache[i], cos_p, sin_p, start_pos=0)
    h = F.rms_norm(x[:, -1:, :], (x.shape[-1],), decoder.final_norm_w, decoder.eps)
    first_tok = decoder.lm_head(h).argmax(dim=-1)

    decoder.attn_mask.zero_()
    decoder.attn_mask[..., :seq] = True
    cur_tok = first_tok
    out_ids = [int(first_tok.item())]
    total_loops = 1
    deep_tokens = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(max_new_tokens - 1):
        pos = seq + step
        decoder.pos_tensor.fill_(pos)
        decoder.rope_tensor.fill_(pos)
        decoder.attn_mask.index_fill_(3, decoder.pos_tensor, True)

        # Ensure static RoPE table has `pos`
        if pos >= decoder.cos.shape[0]:
            break

        # 1) Prologue layers [0 .. l_s)
        x = decoder.embed(cur_tok)
        for i in range(0, l_s):
            x = decoder.layers[i].forward_decode_static(
                x, decoder.k_cache[i], decoder.v_cache[i], decoder.cos, decoder.sin,
                decoder.pos_tensor, decoder.rope_tensor, decoder.attn_mask,
            )

        # 2) Recurrent Core [l_s .. l_e): Pass 1
        x_core_in = x
        x_mid = x
        for i in range(l_s, l_e):
            x_mid = decoder.layers[i].forward_decode_static(
                x_mid, decoder.k_cache[i], decoder.v_cache[i], decoder.cos, decoder.sin,
                decoder.pos_tensor, decoder.rope_tensor, decoder.attn_mask,
            )
        loops_used = 1

        # 3) Epilogue layers [l_e .. n_l)
        x_out = x_mid
        for i in range(l_e, n_l):
            x_out = decoder.layers[i].forward_decode_static(
                x_out, decoder.k_cache[i], decoder.v_cache[i], decoder.cos, decoder.sin,
                decoder.pos_tensor, decoder.rope_tensor, decoder.attn_mask,
            )
        logits = decoder.lm_head(F.rms_norm(x_out, (x_out.shape[-1],), decoder.final_norm_w, decoder.eps))[:, -1, :]

        # 4) Entropy-Triggered Adaptive Latent Looping!
        ent, _ = compute_uncertainty(logits)
        if ent > entropy_threshold and max_loops > 1:
            deep_tokens += 1
            for _ in range(max_loops - 1):
                # Residual damped re-entry into core block [l_s .. l_e)
                x_loop = (1.0 - damping) * x_core_in + damping * x_mid
                for i in range(l_s, l_e):
                    x_loop = decoder.layers[i].forward_decode_static(
                        x_loop, decoder.k_cache[i], decoder.v_cache[i], decoder.cos, decoder.sin,
                        decoder.pos_tensor, decoder.rope_tensor, decoder.attn_mask,
                    )
                x_mid = x_loop
                loops_used += 1
                x_out = x_mid
                for i in range(l_e, n_l):
                    x_out = decoder.layers[i].forward_decode_static(
                        x_out, decoder.k_cache[i], decoder.v_cache[i], decoder.cos, decoder.sin,
                        decoder.pos_tensor, decoder.rope_tensor, decoder.attn_mask,
                    )
                logits = decoder.lm_head(F.rms_norm(x_out, (x_out.shape[-1],), decoder.final_norm_w, decoder.eps))[:, -1, :]
                ent_now, _ = compute_uncertainty(logits)
                if ent_now <= entropy_threshold:
                    break

        total_loops += loops_used
        nxt = logits.argmax(dim=-1, keepdim=True)
        tid = int(nxt.item())
        out_ids.append(tid)
        if eos_token_id is not None and tid == eos_token_id:
            break
        cur_tok = nxt

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return torch.tensor([out_ids], device=dev, dtype=torch.long), LoopedDepthStats(
        total_tokens=len(out_ids),
        total_loops_executed=total_loops,
        deep_loop_tokens=deep_tokens,
        elapsed_sec=dt,
    )


# ==============================================================================
# Hierarchical Per-Stage Loop Control (H0 Encode / H1 Retrieval / H2 Reasoning / H3 Output)
# ==============================================================================


@dataclass
class HierarchyStageConfig:
    """Independent loop control policy for one cognitive hierarchy stage of Transformer layers."""

    name: str
    layer_start: int
    layer_end: int
    min_loops: int = 1
    max_loops: int = 1
    delta_threshold: float = 0.20  # relative latent state change ||h_t - h_{t-1}|| / ||h_{t-1}||
    damping: float = 0.35          # residual blend factor on re-entry (keeps pretrained weights stable)


@dataclass
class HierarchicalLoopStats:
    total_tokens: int
    elapsed_sec: float
    stage_loops: Dict[str, int] = field(default_factory=dict)
    stage_early_exits: Dict[str, int] = field(default_factory=dict)

    @property
    def tps(self) -> float:
        return self.total_tokens / max(1e-6, self.elapsed_sec)

    def avg_loops_by_stage(self) -> Dict[str, float]:
        denom = max(1, self.total_tokens - 1)
        return {k: round(v / denom, 2) for k, v in self.stage_loops.items()}

    def summary(self) -> str:
        avgs = " | ".join(f"{k}={v:.2f}x" for k, v in self.avg_loops_by_stage().items())
        return f"tokens={self.total_tokens} | {self.tps:.1f} tok/s | avg_loops: {avgs}"


def build_hierarchy_stages(num_layers: int, profile: str = "balanced") -> List[HierarchyStageConfig]:
    """Partition `num_layers` into 4 cognitive hierarchies with per-stage loop policies.

    Profiles:
      - `fast`          : [1, 1, 1, 1] (zero extra loops, max speed)
      - `balanced`      : H0(1), H1_retrieval(1..2), H2_reasoning(1..3), H3_output(1)
      - `deep_reason`   : H0(1), H1_retrieval(1..2), H2_reasoning(2..4), H3_output(1..2)
      - `retrieval_deep`: H0(1), H1_retrieval(2..4), H2_reasoning(1..2), H3_output(1)
    """
    b1 = max(1, num_layers // 7)               # ~L0..L3  for 28L (Encode)
    b2 = max(b1 + 1, (num_layers * 3) // 7)    # ~L4..L11 for 28L (Retrieval / Memory)
    b3 = max(b2 + 1, (num_layers * 6) // 7)    # ~L12..L23 for 28L (Reasoning Core)

    presets = {
        "fast":           [(1, 1, 1.0), (1, 1, 1.0),  (1, 1, 1.0),  (1, 1, 1.0)],
        "balanced":       [(1, 1, 1.0), (1, 2, 0.30), (1, 3, 0.22), (1, 1, 1.0)],
        "deep_reason":    [(1, 1, 1.0), (1, 2, 0.28), (2, 4, 0.16), (1, 2, 0.25)],
        "retrieval_deep": [(1, 1, 1.0), (2, 4, 0.18), (1, 2, 0.25), (1, 1, 1.0)],
    }
    if profile not in presets:
        raise ValueError(f"Unknown hierarchy profile '{profile}'. Available: {list(presets.keys())}")

    p = presets[profile]
    return [
        HierarchyStageConfig("H0_encode",    0,  b1,         min_loops=p[0][0], max_loops=p[0][1], delta_threshold=p[0][2], damping=0.30),
        HierarchyStageConfig("H1_retrieval", b1, b2,         min_loops=p[1][0], max_loops=p[1][1], delta_threshold=p[1][2], damping=0.35),
        HierarchyStageConfig("H2_reasoning", b2, b3,         min_loops=p[2][0], max_loops=p[2][1], delta_threshold=p[2][2], damping=0.35),
        HierarchyStageConfig("H3_output",    b3, num_layers, min_loops=p[3][0], max_loops=p[3][1], delta_threshold=p[3][2], damping=0.25),
    ]


@torch.inference_mode()
def generate_hierarchical_looped(
    decoder: LuePrismNativeHFDecoder,
    input_ids: torch.Tensor,  # (1, S)
    stages: Optional[List[HierarchyStageConfig]] = None,
    profile: str = "balanced",
    max_new_tokens: int = 64,
    eos_token_id: Optional[int] = None,
) -> Tuple[torch.Tensor, HierarchicalLoopStats]:
    """Decode with independent per-hierarchy latent loop control & convergence early-exit."""
    dev = decoder.device_obj
    stage_list = stages if stages is not None else build_hierarchy_stages(decoder.n_layers, profile=profile)
    seq = input_ids.shape[1]
    assert seq + max_new_tokens <= decoder.max_seq_len

    inv_freq = _compute_inv_freq(
        decoder.head_dim,
        decoder.base_theta,
        dev,
        rope_params=getattr(decoder, "rope_params", None),
    )
    cos_p, sin_p = _rope_chunk(0, seq, inv_freq, torch.bfloat16)

    # Standard Prefill
    x = decoder.embed(input_ids)
    for i, layer in enumerate(decoder.layers):
        x = layer.forward_prefill(x, decoder.k_cache[i], decoder.v_cache[i], cos_p, sin_p, start_pos=0)
    h = F.rms_norm(x[:, -1:, :], (x.shape[-1],), decoder.final_norm_w, decoder.eps)
    first_tok = decoder.lm_head(h).argmax(dim=-1)

    decoder.attn_mask.zero_()
    decoder.attn_mask[..., :seq] = True
    cur_tok = first_tok
    out_ids = [int(first_tok.item())]
    stage_loops = {st.name: 0 for st in stage_list}
    stage_exits = {st.name: 0 for st in stage_list}

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(max_new_tokens - 1):
        pos = seq + step
        if pos >= decoder.cos.shape[0]:
            break
        decoder.pos_tensor.fill_(pos)
        decoder.rope_tensor.fill_(pos)
        decoder.attn_mask.index_fill_(3, decoder.pos_tensor, True)

        x = decoder.embed(cur_tok)
        for st in stage_list:
            x_stage_in = x
            x_prev = x
            loops_run = 0
            # Save Pass-0 KV slot so Pass r>=1 never corrupts committed KV (Pass-Isolated Virtual KV!)
            saved_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
            for r in range(st.max_loops):
                x_in = x_stage_in if r == 0 else ((1.0 - st.damping) * x_stage_in + st.damping * x_prev)
                h_cur = x_in
                for i in range(st.layer_start, st.layer_end):
                    h_cur = decoder.layers[i].forward_decode_static(
                        h_cur,
                        decoder.k_cache[i],
                        decoder.v_cache[i],
                        decoder.cos,
                        decoder.sin,
                        decoder.pos_tensor,
                        decoder.rope_tensor,
                        decoder.attn_mask,
                    )
                if r == 0 and st.max_loops > 1:
                    saved_kv = [
                        (
                            decoder.k_cache[i, :, :, pos : pos + 1, :].clone(),
                            decoder.v_cache[i, :, :, pos : pos + 1, :].clone(),
                        )
                        for i in range(st.layer_start, st.layer_end)
                    ]
                loops_run += 1
                if r + 1 >= st.min_loops and r + 1 < st.max_loops:
                    rel_delta = (
                        (h_cur.float() - x_prev.float()).norm()
                        / x_prev.float().norm().clamp(min=1e-6)
                    ).item()
                    x_prev = h_cur
                    if rel_delta <= st.delta_threshold:
                        stage_exits[st.name] += 1
                        break
                else:
                    x_prev = h_cur
            # Restore pristine Pass-0 KV slot after multi-pass latent refinement
            if saved_kv is not None and loops_run > 1:
                for offset, i in enumerate(range(st.layer_start, st.layer_end)):
                    decoder.k_cache[i, :, :, pos : pos + 1, :].copy_(saved_kv[offset][0])
                    decoder.v_cache[i, :, :, pos : pos + 1, :].copy_(saved_kv[offset][1])
            x = x_prev
            stage_loops[st.name] += loops_run

        logits = decoder.lm_head(F.rms_norm(x, (x.shape[-1],), decoder.final_norm_w, decoder.eps))[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        tid = int(nxt.item())
        out_ids.append(tid)
        if eos_token_id is not None and tid == eos_token_id:
            break
        cur_tok = nxt

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return torch.tensor([out_ids], device=dev, dtype=torch.long), HierarchicalLoopStats(
        total_tokens=len(out_ids),
        elapsed_sec=dt,
        stage_loops=stage_loops,
        stage_early_exits=stage_exits,
    )
