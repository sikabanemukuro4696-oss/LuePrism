"""FractalRCLoRA — Zero-Backprop Online Adaptation with Anchor KL Rollback for SeiritsuFractalLM.

Inspired by Summer110622/RCLoRA (Reservoir Computing + Block RLS + Anchor KL Gate),
upgraded natively for `SeiritsuFractalLM` (`星明かり`):
  1. **Zero Backpropagation**: Treats the frozen `SeiritsuFractalLM` pyramid as a
     pretrained semantic reservoir and computes closed-form damped Ridge / Block-RLS
     updates in `d_l1` hidden space (`h' = h + h @ M`, `M: [d_l1, d_l1]` = only 1-4 MB!).
  2. **Works With Tied Embeddings**: Because `M` adapts the pre-`lm_head` hidden manifold
     (or folds into `l1_final_norm` / optional adapter), `embed_tokens == lm_head` stays untouched!
  3. **Anchor KL Safety Gate**: Evaluates mean token KL divergence on anchor sentences
     after every update and automatically scales/rolls back `M` if `kl > max_kl`,
     guaranteeing bounded forgetting!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM


@dataclass
class FractalRCLoRAConfig:
    ridge_lambda: float = 10.0       # Tikhonov damping for closed-form (H^T H + lambda I)^-1
    step_eta: float = 1.0            # Update scale on analytical gradient step
    n_passes: int = 3                # Iterative closed-form passes (still 100% zero-backprop!)
    max_kl: float = 0.25             # Anchor KL safety ceiling (auto-scales/rolls back if exceeded)
    max_seq_len: int = 256


class FractalRCLoRAAdapter:
    """Zero-backprop closed-form hidden-space adapter (`h' = h + h @ M`) for `SeiritsuFractalLM`."""

    def __init__(
        self,
        model: SeiritsuFractalLM,
        tokenizer: Tokenizer,
        config: Optional[FractalRCLoRAConfig] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or FractalRCLoRAConfig()
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        d_l1 = model.config.d_l1
        self.M = torch.zeros(d_l1, d_l1, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _encode_batch(self, texts: List[str]) -> List[torch.Tensor]:
        seqs = []
        for t in texts:
            ids = self.tokenizer.encode(t).ids[: self.config.max_seq_len]
            if len(ids) >= 8:
                seqs.append(torch.tensor([ids], dtype=torch.long, device=self.device))
        return seqs

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor, use_adapter: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(logits [1, T, V], base_hidden [1, T, d_l1])` with zero autograd graph."""
        out = self.model.forward_fractal(input_ids, return_aux=False)
        h = out["hidden_states"]  # [1, T, d_l1]
        if use_adapter:
            h_eff = (h.float() + h.float() @ self.M).to(h.dtype)
        else:
            h_eff = h
        logits = self.model.lm_head(h_eff).float()
        return logits, h.float()

    @torch.no_grad()
    def evaluate_ce(self, texts: List[str], use_adapter: bool = True) -> float:
        self.model.eval()
        seqs = self._encode_batch(texts)
        tot_loss = 0.0
        tot_tok = 0
        for x in seqs:
            logits, _ = self.forward_logits(x, use_adapter=use_adapter)
            tot_loss += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1), reduction="sum").item())
            tot_tok += x.numel()
        return tot_loss / max(1, tot_tok)

    @torch.no_grad()
    def measure_anchor_kl(self, anchor_seqs: List[torch.Tensor], base_logps: List[torch.Tensor]) -> float:
        if not anchor_seqs:
            return 0.0
        kl_sum = 0.0
        tok_sum = 0
        for x, base_lp in zip(anchor_seqs, base_logps):
            logits, _ = self.forward_logits(x, use_adapter=True)
            adapt_lp = F.log_softmax(logits, dim=-1)
            # KL(base || adapted)
            kl = (base_lp.exp() * (base_lp - adapt_lp)).sum(dim=-1).sum().item()
            kl_sum += float(kl)
            tok_sum += x.numel()
        return kl_sum / max(1, tok_sum)

    @torch.no_grad()
    def fit(self, train_texts: List[str], anchor_texts: Optional[List[str]] = None) -> Dict[str, float]:
        """Adapts `self.M` in closed-form Ridge / Block-RLS with ZERO backpropagation!"""
        self.model.eval()
        t0 = time.perf_counter()
        train_seqs = self._encode_batch(train_texts)
        anchor_seqs = self._encode_batch(anchor_texts or [])
        base_anchor_lps = [F.log_softmax(self.forward_logits(x, use_adapter=False)[0], dim=-1) for x in anchor_seqs]

        ce_before = self.evaluate_ce(train_texts, use_adapter=True)
        d = self.model.config.d_l1
        w_lm = self.model.lm_head.weight.float()  # [V, d_l1]
        eye = torch.eye(d, device=self.device, dtype=torch.float32)

        # Precompute frozen reservoir hidden states ONCE (zero repeated backbone passes!)
        cached_h = []
        for x in train_seqs:
            out = self.model.forward_fractal(x, return_aux=False)
            cached_h.append((x.reshape(-1), out["hidden_states"].reshape(-1, d).float()))

        rollbacks = 0
        for _ in range(self.config.n_passes):
            prev_M = self.M.clone()
            hth = torch.zeros(d, d, device=self.device, dtype=torch.float32)
            htg = torch.zeros(d, d, device=self.device, dtype=torch.float32)
            n_tot = 0

            for y_flat, h_flat in cached_h:
                h_cur = h_flat + h_flat @ self.M
                logits = h_cur @ w_lm.T  # [T, V]
                probs = F.softmax(logits, dim=-1)
                # Exact analytical cross-entropy gradient w.r.t. logits: (probs - one_hot(y))
                probs[torch.arange(y_flat.numel(), device=self.device), y_flat] -= 1.0
                # Analytical gradient in d_l1 hidden space (ZERO autograd!)
                g_h = probs @ w_lm  # [T, d_l1]
                hth.add_(h_flat.T @ h_flat)
                htg.add_(h_flat.T @ g_h)
                n_tot += y_flat.numel()

            # Closed-form damped Ridge step: (H^T H / N + lambda I) dM = -eta * (H^T G / N)
            scale = 1.0 / max(1, n_tot)
            A_mat = hth * scale + self.config.ridge_lambda * eye
            B_mat = -self.config.step_eta * (htg * scale)
            dM = torch.linalg.solve(A_mat, B_mat)

            # Anchor KL Safety Gate: bisect step if KL exceeds max_kl!
            alpha = 1.0
            accepted = False
            for _try in range(6):
                self.M = prev_M + alpha * dM
                kl = self.measure_anchor_kl(anchor_seqs, base_anchor_lps)
                if kl <= self.config.max_kl:
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                self.M = prev_M
                rollbacks += 1
                break

        torch.cuda.synchronize() if self.device.type == "cuda" else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ce_after = self.evaluate_ce(train_texts, use_adapter=True)
        final_kl = self.measure_anchor_kl(anchor_seqs, base_anchor_lps)
        return {
            "time_ms": dt_ms,
            "ce_before": ce_before,
            "ce_after": ce_after,
            "ce_drop": ce_before - ce_after,
            "anchor_kl": final_kl,
            "rollbacks": float(rollbacks),
            "adapter_mb": self.M.numel() * 4.0 / 1024**2,
        }
