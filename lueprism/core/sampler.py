"""Fast GPU Sampler (Temperature, Top-K, Top-P, Repetition Penalty) for LuePrism."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn.functional as F


@dataclass
class SamplingParams:
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.15


def sample_logits_gpu(
    logits: torch.Tensor,
    params: SamplingParams,
    seen_token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample token IDs from `logits: (B, C, V)` on GPU.

    When `params.temperature <= 0`, falls back to zero-overhead greedy `argmax`.
    """
    if params.temperature <= 0.0:
        return logits.argmax(dim=-1)

    bsz, chunk_len, vocab = logits.shape
    flat = logits.float().reshape(bsz * chunk_len, vocab)

    # Apply repetition penalty over previously generated tokens
    if seen_token_ids is not None and params.repetition_penalty != 1.0 and seen_token_ids.numel() > 0:
        pen = float(params.repetition_penalty)
        for b in range(bsz):
            uniq = torch.unique(seen_token_ids[b])
            row_slice = flat[b * chunk_len : (b + 1) * chunk_len]
            vals = row_slice[:, uniq]
            vals = torch.where(vals > 0, vals / pen, vals * pen)
            row_slice[:, uniq] = vals

    flat = flat / float(params.temperature)

    # Top-K filtering
    if 0 < params.top_k < vocab:
        top_vals, _ = torch.topk(flat, k=params.top_k, dim=-1)
        min_val = top_vals[:, -1:].expand_as(flat)
        flat = torch.where(flat < min_val, torch.full_like(flat, -float("inf")), flat)

    # Top-P (nucleus) filtering
    if 0.0 < params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(flat, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove_mask = cum_probs > params.top_p
        # Keep at least the top-1 token
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, -float("inf"))
        flat = torch.full_like(flat, -float("inf")).scatter_(1, sorted_idx, sorted_logits)

    probs = F.softmax(flat, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return sampled.view(bsz, chunk_len)
