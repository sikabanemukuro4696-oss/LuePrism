"""Reform #3: Native PHOTON 16-Token Parallel Speculative Decoding Engine.

Uses a fast Draft engine (e.g. Native PHOTON `ja-250m` generating 16 tokens in ~3.4 ms)
to propose K draft tokens in parallel, then verifies all K tokens in ONE Target forward pass
using exact Leviathan et al. (2023) rejection sampling (mathematically lossless!).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SpeculativeStats:
    total_tokens: int
    draft_steps: int
    target_verify_calls: int
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    elapsed_sec: float

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_draft_tokens / max(1, self.proposed_draft_tokens)

    @property
    def tokens_per_target_call(self) -> float:
        return self.total_tokens / max(1, self.target_verify_calls)

    @property
    def throughput_tps(self) -> float:
        return self.total_tokens / max(1e-6, self.elapsed_sec)


def verify_draft_tokens(
    draft_tokens: torch.Tensor,          # (B, K)
    target_logits: torch.Tensor,         # (B, K + 1, V)
    draft_probs: Optional[torch.Tensor] = None,  # (B, K, V) or None for greedy
    temperature: float = 0.0,
) -> Tuple[torch.Tensor, int]:
    """Exact lossless speculative verification for batch size B=1.

    Returns `(accepted_and_bonus_tokens [1, n_emit], n_accepted_from_draft)`.
    In greedy mode (`temperature <= 0`), output is bit-for-bit identical to Target argmax.
    """
    assert draft_tokens.shape[0] == 1, "Currently supports B=1 verification"
    k = draft_tokens.shape[1]

    if temperature <= 0.0 or draft_probs is None:
        target_greedy = target_logits[0].argmax(dim=-1)  # (K + 1,)
        d_toks = draft_tokens[0]  # (K,)
        mismatch = (target_greedy[:k] != d_toks).nonzero(as_tuple=False)
        if mismatch.numel() == 0:
            # All K draft tokens accepted + 1 bonus token from position K!
            out = torch.cat([d_toks, target_greedy[k : k + 1]], dim=0).unsqueeze(0)
            return out, k
        first_rej = int(mismatch[0].item())
        # Accept d_toks[:first_rej] + corrected target token at first_rej
        out = torch.cat([d_toks[:first_rej], target_greedy[first_rej : first_rej + 1]], dim=0).unsqueeze(0)
        return out, first_rej

    # Stochastic lossless rejection sampling (Leviathan et al. 2023)
    p = F.softmax(target_logits[0].float() / temperature, dim=-1)  # (K + 1, V)
    q = draft_probs[0].float()  # (K, V)
    d_toks = draft_tokens[0]

    accepted = []
    for i in range(k):
        tok_id = int(d_toks[i].item())
        p_i = float(p[i, tok_id].item())
        q_i = max(1e-9, float(q[i, tok_id].item()))
        accept_prob = min(1.0, p_i / q_i)
        if float(torch.rand(1, device=p.device).item()) < accept_prob:
            accepted.append(tok_id)
        else:
            # Residual distribution norm(max(0, p_i - q_i))
            diff = (p[i] - q[i]).clamp(min=0.0)
            diff_sum = diff.sum()
            if diff_sum > 1e-8:
                bonus = int(torch.multinomial(diff / diff_sum, 1).item())
            else:
                bonus = int(torch.multinomial(p[i], 1).item())
            accepted.append(bonus)
            return torch.tensor([accepted], device=draft_tokens.device, dtype=torch.long), i

    # All K accepted -> sample bonus from p[K]
    bonus = int(torch.multinomial(p[k], 1).item())
    accepted.append(bonus)
    return torch.tensor([accepted], device=draft_tokens.device, dtype=torch.long), k


@torch.inference_mode()
def speculative_generate_hf(
    draft_fn: Callable[[torch.Tensor, int], torch.Tensor],
    target_model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    gamma: int = 16,
    temperature: float = 0.0,
    eos_token_id: Optional[int] = None,
) -> Tuple[torch.Tensor, SpeculativeStats]:
    """Run lossless speculative decoding with any Draft function (e.g. PHOTON 16-tok) + HF Target."""
    from transformers import DynamicCache

    device = input_ids.device
    seq = input_ids.clone()
    target_cache = DynamicCache()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Initial target prefill
    out = target_model(input_ids=seq, past_key_values=target_cache, use_cache=True)
    last_target_logits = out.logits[:, -1:, :]  # (1, 1, V)

    generated: list[int] = []
    draft_steps = 0
    verify_calls = 0
    accepted_total = 0
    proposed_total = 0

    while len(generated) < max_new_tokens:
        rem = max_new_tokens - len(generated)
        k = min(gamma, rem)
        # 1) Draft proposes K tokens in one burst (e.g. PHOTON 16-token macro-step!)
        draft_toks = draft_fn(seq, k).to(device)  # (1, k)
        draft_steps += 1
        proposed_total += k

        # 2) Target verifies all K tokens in ONE single parallel forward pass!
        prev_cache_len = target_cache.get_seq_length()
        v_out = target_model(input_ids=draft_toks, past_key_values=target_cache, use_cache=True)
        verify_calls += 1

        # Target logits aligned to predict draft_toks[0..k-1] + bonus at position k:
        # pos 0 comes from `last_target_logits`, pos 1..k come from `v_out.logits[:, :k]`
        combined_logits = torch.cat([last_target_logits, v_out.logits], dim=1)  # (1, k + 1, V)

        emitted, n_acc = verify_draft_tokens(draft_toks, combined_logits, temperature=temperature)
        accepted_total += n_acc

        # Trim rejected draft tokens from Target KV cache (transformers 5.x uses negative delta)
        n_reject = k - n_acc
        if n_reject > 0:
            target_cache.crop(-n_reject)

        emitted_list = emitted[0].tolist()
        for tid in emitted_list:
            generated.append(tid)
            if len(generated) >= max_new_tokens or (eos_token_id is not None and tid == eos_token_id):
                break

        if len(generated) >= max_new_tokens or (eos_token_id is not None and generated[-1] == eos_token_id):
            break

        # Feed the bonus/corrected token (emitted[:, -1:]) to advance target cache & get next logits
        bonus_tok = emitted[:, -1:]
        seq = torch.cat([seq, emitted], dim=1)
        b_out = target_model(input_ids=bonus_tok, past_key_values=target_cache, use_cache=True)
        last_target_logits = b_out.logits[:, -1:, :]

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    stats = SpeculativeStats(
        total_tokens=len(generated),
        draft_steps=draft_steps,
        target_verify_calls=verify_calls,
        accepted_draft_tokens=accepted_total,
        proposed_draft_tokens=proposed_total,
        elapsed_sec=dt,
    )
    return torch.tensor([generated], device=device, dtype=torch.long), stats
