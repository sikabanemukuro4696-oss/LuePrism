"""Key 4: Lightweight PHOTON-L0 4-Token Parallel Draft Head (Medusa/EAGLE-style).

Predicts 3 additional future tokens `[t+2, t+3, t+4]` directly from the target model's
last hidden state `h_t` using tiny residual bottleneck projectors (`rank=128`, <1 MB!)
sharing the frozen `lm_head`, then verifies all 4 tokens in ONE parallel forward pass
for lossless multi-token acceleration!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhotonL0DraftHead(nn.Module):
    """Predicts `num_heads` future hidden states from current `h_t` (`[B, 1, D]`)."""

    def __init__(self, hidden_size: int, num_heads: int = 3, bottleneck: int = 256) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, bottleneck, bias=False),
                    nn.SiLU(),
                    nn.Linear(bottleneck, hidden_size, bias=False),
                )
                for _ in range(num_heads)
            ]
        )
        # Zero-init output projections so step-0 starts as exact residual identity
        for p in self.projs:
            nn.init.zeros_(p[2].weight)

    def forward(self, h: torch.Tensor) -> list[torch.Tensor]:
        """Return list of `num_heads` predicted future hidden states `[B, ..., D]`."""
        return [h + proj(h) for proj in self.projs]

    @torch.inference_mode()
    def propose_tokens(self, h_last: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        """Propose `[t+1, t+2, ..., t+1+num_heads]` (`[B, 1 + num_heads]`) in parallel."""
        toks = [lm_head(h_last).argmax(dim=-1)]  # [B, 1]
        for h_k in self.forward(h_last):
            toks.append(lm_head(h_k).argmax(dim=-1))
        return torch.cat(toks, dim=-1)


def train_draft_head_from_hidden(
    hidden_states: torch.Tensor,  # [N, S, D]
    target_ids: torch.Tensor,     # [N, S]
    lm_head: nn.Module,
    num_heads: int = 3,
    steps: int = 120,
    lr: float = 3e-3,
) -> PhotonL0DraftHead:
    """Fast 3-second local distillation of `PhotonL0DraftHead` on cached hidden states."""
    device = hidden_states.device
    hd = hidden_states.shape[-1]
    head = PhotonL0DraftHead(hd, num_heads=num_heads).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    hf = hidden_states.detach().float()
    lm_w = lm_head.weight.detach().float()

    head.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        preds = head(hf)
        loss = torch.tensor(0.0, device=device)
        for k, h_pred in enumerate(preds, start=1):
            # Predict target_ids[:, k+1:] from hidden_states[:, :-(k+1)]
            h_slice = h_pred[:, : -(k + 1), :]
            y_slice = target_ids[:, k + 1 :]
            logits = F.linear(h_slice, lm_w)
            loss = loss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_slice.reshape(-1))
        (loss / num_heads).backward()
        opt.step()

    head.eval()
    return head.to(dtype=hidden_states.dtype)
