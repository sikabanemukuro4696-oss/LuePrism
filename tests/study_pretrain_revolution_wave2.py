r"""Pretraining Revolution Wave 2 (Rev-5..Rev-8) Strict A/B Benchmark on RTX 5060 Ti.

Apples-to-apples single-epoch comparison on `SeiritsuFractalLM` (52M, 150 steps, seq=256, bs=8, wider corpus):
  0. Baseline (BF16 standard)
  5. Rev-5: 1-Pass Dynamic Self-Surprise Token Gating (zero extra forward; focuses backward on top-50% high-loss tokens)
  6. Rev-6: Learned Dynamic Cross-Scale Residual Gate on L1<-Upper fusion (<0.1% params, zero-init)
  7. Rev-7: Gemma-2 Logit Soft-Capping (30*tanh(z/30)) + Z-Loss enabling 1.5x higher LR
  8. Rev-8: Fractal-Aligned 4-Token Block MTP (t+1, t+2, t+3, t+4 synced with r=4 chunk + L2 JEPA)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


class DynamicGateHook:
    """Rev-6: Zero-init channel-wise dynamic residual gate applied to final hidden states before lm_head."""

    def __init__(self, d_l1: int, dev: torch.device, dtype: torch.dtype) -> None:
        self.gate = nn.Linear(d_l1, d_l1, bias=True, device=dev, dtype=dtype)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        return h * (1.0 + 0.5 * torch.tanh(self.gate(h)))


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)
    all_ids = []
    for d in docs:
        all_ids.extend(tok.encode(d).ids)
        all_ids.append(0)
    seq_len = 256
    chunks = [all_ids[i : i + seq_len] for i in range(0, len(all_ids) - seq_len, seq_len)]
    val_chunks = torch.tensor(chunks[-64:], dtype=torch.long, device=dev)
    tr_chunks = torch.tensor(chunks[:-64], dtype=torch.long)
    print(f"[Data] train_chunks={tr_chunks.shape[0]:,} ({tr_chunks.shape[0]*seq_len/1e6:.2f}M tok), val_chunks={val_chunks.shape[0]}", flush=True)

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM, gate_obj: DynamicGateHook | None = None, softcap: float = 0.0) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                if gate_obj is not None:
                    h = gate_obj.apply(h)
                logits = m.lm_head(h).float()
                if softcap > 0.0:
                    logits = softcap * torch.tanh(logits / softcap)
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" PRETRAINING REVOLUTION WAVE 2 (REV-5..REV-8) STRICT A/B (RTX 5060 Ti)")
    print("==========================================================================")

    results = []

    def run_exp(label: str, mode: str) -> None:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        extra_params = []
        gate_obj = None
        mtp_heads = None
        softcap = 30.0 if mode == "rev7_softcap_highlr" else 0.0
        base_lr = 2.25e-3 if mode == "rev7_softcap_highlr" else 1.5e-3

        if mode == "rev6_dynamic_gate":
            gate_obj = DynamicGateHook(cfg.d_l1, dev, dtype)
            extra_params = list(gate_obj.gate.parameters())
        elif mode == "rev8_mtp4":
            # 3 lightweight shared projections for t+2, t+3, t+4 (aligned with r=4 fractal chunk!)
            mtp_heads = nn.ModuleList([nn.Linear(cfg.d_l1, cfg.d_l1, bias=False, device=dev, dtype=dtype) for _ in range(3)])
            for hd in mtp_heads:
                nn.init.eye_(hd.weight)
            extra_params = list(mtp_heads.parameters())

        opt = torch.optim.AdamW(list(m.parameters()) + extra_params, lr=base_lr, weight_decay=0.02)
        steps, bs = 150, 8
        n_tr = tr_chunks.shape[0]
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val50 = 0.0

        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / 30.0)) if step > 120 else 1.0)
            for pg in opt.param_groups:
                pg["lr"] = base_lr * sc
            start = (step * bs) % max(1, n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=dtype):
                if mode == "rev5_1pass_surprise":
                    h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                    lg = m.lm_head(h).float()
                    per_tok = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="none")
                    valid_mask = (b[:, 1:].reshape(-1) != 0)
                    v_losses = per_tok[valid_mask]
                    k_top = max(1, int(v_losses.numel() * 0.55))
                    # 1-pass dynamic top-55% hardest token focus (0 extra forward!)
                    loss = torch.topk(v_losses, k=k_top).values.mean()
                elif mode == "rev6_dynamic_gate":
                    h = gate_obj.apply(m.forward_fractal(b, return_aux=False)["hidden_states"])
                    lg = m.lm_head(h).float()
                    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)
                elif mode == "rev7_softcap_highlr":
                    h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                    lg_raw = m.lm_head(h).float()
                    lg = softcap * torch.tanh(lg_raw / softcap)
                    ce = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)
                    # Tiny PaLM-style Z-loss stabilizes 1.5x higher LR
                    z_loss = 1e-4 * (torch.logsumexp(lg[:, :-1, :], dim=-1) ** 2).mean()
                    loss = ce + z_loss
                elif mode == "rev8_mtp4":
                    out = m.forward_fractal(b, return_aux=True)
                    h = out["hidden_states"]
                    lg1 = m.lm_head(h).float()
                    loss_t1 = F.cross_entropy(lg1[:, :-1, :].reshape(-1, lg1.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)
                    # r=4 chunk-aligned multi-token block prediction: t+2, t+3, t+4
                    w_mtp = (0.30, 0.20, 0.10)
                    loss_mtp = torch.tensor(0.0, device=dev)
                    for idx_h, (hd, w_k) in enumerate(zip(mtp_heads, w_mtp), start=2):
                        hk = hd(h[:, :-idx_h, :])
                        lgk = m.lm_head(hk).float()
                        loss_mtp = loss_mtp + w_k * F.cross_entropy(lgk.reshape(-1, lgk.shape[-1]), b[:, idx_h:].reshape(-1), ignore_index=0)
                    loss_jepa2 = torch.tensor(0.0, device=dev)
                    l2 = out.get("l2_states")
                    if l2 is not None and l2.shape[1] > 3:
                        p1 = F.normalize(l2[:, :-1, :].float(), dim=-1)
                        t1 = F.normalize(l2[:, 1:, :].detach().float(), dim=-1)
                        p2 = F.normalize(l2[:, :-2, :].float(), dim=-1)
                        t2 = F.normalize(l2[:, 2:, :].detach().float(), dim=-1)
                        loss_jepa2 = (1.0 - (p1 * t1).sum(dim=-1).mean()) + 0.5 * (1.0 - (p2 * t2).sum(dim=-1).mean())
                    loss = loss_t1 + loss_mtp + 0.15 * loss_jepa2
                else:
                    h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                    lg = m.lm_head(h).float()
                    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + extra_params, 1.0)
            opt.step()

            if step == 49:
                val50 = eval_val(m, gate_obj, softcap)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        val150 = eval_val(m, gate_obj, softcap)
        ppl150 = math.exp(min(20.0, val150))
        results.append((label, val50, val150, ppl150, tps))
        print(
            f"{label:30s} | Val50={val50:6.4f} | Val150={val150:6.4f} (PPL={ppl150:7.1f}) | {tps:7,.0f} tok/s",
            flush=True,
        )

    run_exp("0. Baseline (BF16)", "baseline")
    run_exp("5. Rev-5 1-Pass Surprise", "rev5_1pass_surprise")
    run_exp("6. Rev-6 Dynamic Gate", "rev6_dynamic_gate")
    run_exp("7. Rev-7 SoftCap+1.5xLR", "rev7_softcap_highlr")
    run_exp("8. Rev-8 Fractal MTP-4", "rev8_mtp4")

    base_v50 = results[0][1]
    base_v150 = results[0][2]
    base_tps = results[0][4]
    print("\n--- SUMMARY DELTA vs BASELINE ---")
    for label, v50, v150, ppl, tps in results[1:]:
        print(f"  {label:30s} | dVal50={v50 - base_v50:+.4f} | dVal150={v150 - base_v150:+.4f} | Speed={tps / base_tps:.2f}x")


if __name__ == "__main__":
    main()
