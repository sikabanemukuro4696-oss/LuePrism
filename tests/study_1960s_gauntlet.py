r"""1960s Legendary Papers Gauntlet (1960-1969) + 40-Year All-Star Fusion (RTX 5060 Ti 8GB)!

Part A — Pretraining A/B (52M SeiritsuFractalLM, 120 steps, exact causal shift, seed 42):
  0. Baseline (MuonAdamWHybrid)
  1. [1965 Cooley-Tukey]  Strictly Causal FFT Global Sequence Mixer (O(T log T) zero-padded rFFT conv)
  2. [1965 L. A. Zadeh]   Fuzzy Membership T-Norm / T-Conorm Adaptive Residual Gate
  3. [40-Year All-Star]   27Black + 29Bloch + 48Shannon + 59Kalman + 65FFT + 65Zadeh!

Part B — Real Hoshiakari-1B 1.58-bit Ternary Memory Protection:
  4. [1962 R. G. Gallager] LDPC Sparse Parity-Check Belief Propagation vs Unprotected Ternary under 15% bit flips!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_1950s_gauntlet import AllStar1920to1959

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")
MODEL_1B_DIR = Path(r"models/Hoshiakari-1B-FractalSeiritsu")


class CausalFFTGlobalMixer(nn.Module):
    """1965 Cooley-Tukey Strictly Causal O(T log T) Global Sequence Mixer via zero-padded rFFT."""

    def __init__(self, d: int, max_len: int = 512) -> None:
        super().__init__()
        self.log_decay = nn.Parameter(torch.linspace(-4.0, -0.5, d))  # multi-scale causal decay rates
        self.mix = nn.Parameter(torch.zeros(1, 1, d))  # zero-init safe residual
        self.register_buffer("t_grid", torch.arange(max_len, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        n_fft = 2 * T  # zero-pad to 2T -> strictly causal linear convolution (ZERO future leakage!)
        decay = torch.exp(-F.softplus(self.log_decay).unsqueeze(0) * self.t_grid[:T].unsqueeze(1))  # [T, D]
        # Zero out lag=0 so mixer contributes pure past context h_{<t}
        kernel = decay.clone()
        kernel[0] = 0.0
        kernel = kernel / kernel.sum(dim=0, keepdim=True).clamp_min(1e-5)

        H_f = torch.fft.rfft(h.float(), n=n_fft, dim=1)  # [B, T+1, D]
        K_f = torch.fft.rfft(kernel.float(), n=n_fft, dim=0).unsqueeze(0)  # [1, T+1, D]
        y = torch.fft.irfft(H_f * K_f, n=n_fft, dim=1)[:, :T, :].to(h.dtype)
        return h + self.mix * y


class ZadehFuzzyGate(nn.Module):
    """1965 Lotfi Zadeh Fuzzy Set T-Norm / T-Conorm Gate."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.mu_a = nn.Parameter(torch.zeros(1, 1, d))
        self.mu_b = nn.Parameter(torch.zeros(1, 1, d))
        self.alpha = nn.Parameter(torch.zeros(1, 1, d))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Two fuzzy memberships: magnitude activation (A) and positive polarity (B)
        m_a = torch.sigmoid(h.float().abs() + self.mu_a.float())
        m_b = torch.sigmoid(h.float() + self.mu_b.float())
        # Algebraic Product T-norm (AND) vs Probabilistic Sum T-conorm (OR)
        t_norm = m_a * m_b
        t_conorm = m_a + m_b - t_norm
        fuzzy_mod = (t_conorm - t_norm).to(h.dtype)  # fuzzy boundary emphasis
        return h * (1.0 + self.alpha * (fuzzy_mod - 0.5))


class AllStar1920to1965(nn.Module):
    """40-Year Free-Lunch Fusion: 27Black + 29Bloch + 48Shannon + 59Kalman + 65FFT + 65Zadeh!"""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.core_30y = AllStar1920to1959(d)
        self.fft = CausalFFTGlobalMixer(d)
        self.fuzzy = ZadehFuzzyGate(d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fuzzy(self.fft(self.core_30y(h)))


def run_pretrain_ab(
    name: str,
    cfg: SeiritsuFractalConfig,
    tr_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    hook_cls: type[nn.Module] | None = None,
) -> dict:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    hook = hook_cls(cfg.d_l1).to(device=dev, dtype=dtype) if hook_cls is not None else None
    opt = MuonAdamWHybrid(m, muon_lr=0.02, adamw_lr=1.5e-3, weight_decay=0.02, ns_steps=3)
    if hook is not None:
        opt.param_groups[-1]["params"].extend(list(hook.parameters()))

    @torch.no_grad()
    def eval_val() -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                if hook is not None:
                    h = hook(h)
                lg = m.lm_head(h).float()
            tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b.reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    steps, bs = 120, 8
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vh = {}
    for step in range(steps):
        sc = (step + 1) / 12.0 if step < 12 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 90) / 30.0)) if step >= 90 else 1.0)
        for pg in opt.param_groups:
            pg["lr"] = (0.02 if pg.get("use_muon", False) else 1.5e-3) * sc
        start = (step * bs) % max(1, tr_chunks.shape[0] - bs)
        b = tr_chunks[start : start + bs].to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = m.forward_fractal(b, return_aux=False)["hidden_states"]
            if hook is not None:
                h = hook(h)
            lg = m.lm_head(h).float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b.reshape(-1), ignore_index=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if (step + 1) in (60, 120):
            vh[step + 1] = eval_val()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  {name:44s} | S60={vh[60]:6.4f} | S120={vh[120]:6.4f} (PPL={math.exp(vh[120]):5.2f}) | {dt:5.1f}s", flush=True)
    return {"name": name, "s60": vh[60], "s120": vh[120], "sec": dt}


def run_gallager_ldpc_1b_test(dev: torch.device) -> None:
    print("\n========================================================================================")
    print(" PART B: 1962 R. G. GALLAGER LDPC SPARSE PARITY MEMORY PROTECTION (REAL 1B, 15% BIT-FLIPS)")
    print("========================================================================================")
    st = load_file(str(MODEL_1B_DIR / "model.safetensors"), device=str(dev))
    emb = F.normalize(st["embed_tokens.weight"].float()[:2000], dim=-1)  # 2000 real 1B concepts
    N, D = emb.shape
    # Ternarize to {-1, +1} sign bits (1-bit extreme compression)
    bits_clean = torch.where(emb >= 0, 1.0, -1.0)  # [2000, D]

    # Build Gallager sparse parity-check matrix H (degree-3 sparse XOR parity checks over 50% overhead)
    torch.manual_seed(1962)
    M_parity = D // 2
    idx_a = torch.randint(0, D, (M_parity,), device=dev)
    idx_b = torch.randint(0, D, (M_parity,), device=dev)
    idx_c = torch.randint(0, D, (M_parity,), device=dev)
    # Clean parity syndrome: p_m = bit[a] * bit[b] * bit[c] in {-1, +1}
    par_clean = bits_clean[:, idx_a] * bits_clean[:, idx_b] * bits_clean[:, idx_c]

    # Corrupt 15% of data bits randomly (sign flip!)
    flip_mask = (torch.rand_like(bits_clean) < 0.15)
    bits_noisy = torch.where(flip_mask, -bits_clean, bits_clean)

    # Unprotected Top-1 retrieval accuracy out of 2,000 real 1B concepts
    raw_hits = int(((bits_noisy @ bits_clean.T).argmax(dim=-1) == torch.arange(N, device=dev)).sum().item())
    raw_ber = float((bits_noisy != bits_clean).float().mean().item()) * 100.0

    # Gallager Bit-Flipping / Majority-Vote LDPC Decoding (3 fast parallel iterations!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    bits_rec = bits_noisy.clone()
    for _ in range(3):
        syn = bits_rec[:, idx_a] * bits_rec[:, idx_b] * bits_rec[:, idx_c] * par_clean  # -1 means parity violated!
        viol = (syn < 0).float()  # [N, M_parity]
        # Accumulate violation votes per variable node
        votes = torch.zeros_like(bits_rec)
        votes.scatter_add_(1, idx_a.expand(N, -1), viol)
        votes.scatter_add_(1, idx_b.expand(N, -1), viol)
        votes.scatter_add_(1, idx_c.expand(N, -1), viol)
        deg = torch.zeros(D, device=dev)
        deg.scatter_add_(0, idx_a, torch.ones(M_parity, device=dev))
        deg.scatter_add_(0, idx_b, torch.ones(M_parity, device=dev))
        deg.scatter_add_(0, idx_c, torch.ones(M_parity, device=dev))
        # Flip bits where majority of connected parity checks fail
        do_flip = votes > (0.55 * deg.unsqueeze(0).clamp_min(1.0))
        bits_rec = torch.where(do_flip, -bits_rec, bits_rec)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    rec_hits = int(((bits_rec @ bits_clean.T).argmax(dim=-1) == torch.arange(N, device=dev)).sum().item())
    rec_ber = float((bits_rec != bits_clean).float().mean().item()) * 100.0
    print(
        f"  [1962 Gallager LDPC on 2,000 1B Concepts] Bit-Error Rate: {raw_ber:.2f}% -> {rec_ber:.2f}% "
        f"| Top-1 Recall: {raw_hits}/2000 ({raw_hits/20:.1f}%) -> {rec_hits}/2000 ({rec_hits/20:.1f}%) in {dt_ms:.2f} ms"
    )


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d).ids)
        ids.append(0)
    seq_len = 256
    chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    all_chunks = torch.tensor(chunks, dtype=torch.long)
    val_chunks = all_chunks[-64:].to(dev)
    tr_chunks = all_chunks[:-64]

    print("========================================================================================")
    print(" PART A: 1960s LEGENDARY PAPERS + 40-YEAR ALL-STAR FUSION (52M, 120s, RTX 5060 Ti)")
    print("========================================================================================")
    r0 = run_pretrain_ab("0. Baseline (Muon Standard)", cfg, tr_chunks, val_chunks, dev, dtype)
    r1 = run_pretrain_ab("1. [1965 Cooley-Tukey] Causal FFT Mixer", cfg, tr_chunks, val_chunks, dev, dtype, CausalFFTGlobalMixer)
    r2 = run_pretrain_ab("2. [1965 Zadeh] Fuzzy T-Norm Gate", cfg, tr_chunks, val_chunks, dev, dtype, ZadehFuzzyGate)
    r3 = run_pretrain_ab("3. [40-Year All-Star: 1927..1965 Fusion]", cfg, tr_chunks, val_chunks, dev, dtype, AllStar1920to1965)

    print("----------------------------------------------------------------------------------------")
    for r in (r1, r2, r3):
        d_ce = r["s120"] - r0["s120"]
        spd = r0["sec"] / r["sec"]
        tag = "WIN!" if d_ce < -0.005 else ("NEUTRAL" if abs(d_ce) <= 0.005 else "LOSS")
        print(f"  vs Base -> {r['name']:44s} | dCE={d_ce:+.4f} | speed={spd:.2f}x | {tag}")

    run_gallager_ldpc_1b_test(dev)


if __name__ == "__main__":
    main()
