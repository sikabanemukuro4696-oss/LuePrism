r"""1950s Legendary Papers Gauntlet (1950-1959) + 1920s-1950s All-Star Fusion (RTX 5060 Ti 8GB)!

Part A — Pretraining A/B (52M SeiritsuFractalLM, 120 steps, exact causal shift, seed 42):
  0. Baseline (MuonAdamWHybrid)
  1. [1952 Hestenes-Stiefel]  Conjugate Gradient Adaptive Beta (Polak-Ribiere adaptive momentum)
  2. [1959 R. E. Kalman]      Kalman-Gain State Fusion (K_t = P_t / (P_t + R_t) Bayesian residual)
  3. [1927 Black + 1929 Bloch + 1948 Shannon + 1959 Kalman] 30-Year All-Star Free-Lunch Fusion!

Part B — 1952 David Huffman 3-Tier Variable-Length Soroban Head Benchmark (49,152 vocab):
  4. [1952 D. Huffman]        3-Tier Huffman-Soroban (Tier1=256 ultra-hot -> Tier2=4096 -> Tier3=Tail)
                              vs 2-Tier Soroban (4096 -> Tail) on real Japanese+English token distribution!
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
from lueprism.models.soroban_head import SorobanAdaptiveHead
from lueprism.optim.muon import MuonAdamWHybrid
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_1920s_physics_gauntlet import BlackNegativeFeedback, BlochCrystalPhase
from tests.study_1940s_gauntlet import ShannonEntropyGate

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


class KalmanResidualFusion(nn.Module):
    """1959/1960 Rudolf Kalman Optimal State Estimator:
    Computes causal prediction h_pred = EMA(h_{<t}) and blends with current observation h_t
    via optimal Kalman gain K_t = P_t / (P_t + R) based on local innovation variance!
    """

    def __init__(self, d: int) -> None:
        super().__init__()
        self.log_R = nn.Parameter(torch.full((1, 1, d), -1.0))  # observation noise variance R
        self.mix = nn.Parameter(torch.zeros(1, 1, d))  # zero-init safe residual blend

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Causal 1-step prediction: previous token state h_{t-1}
        h_pred = torch.zeros_like(h)
        h_pred[:, 1:, :] = h[:, :-1, :]
        # Local innovation variance P_t = (h_t - h_{t-1})^2
        P = (h.float() - h_pred.float()).pow(2)
        R = F.softplus(self.log_R).float()
        K = (P / (P + R + 1e-6)).to(h.dtype)  # Kalman gain in (0, 1)
        h_kalman = (1.0 - K) * h_pred + K * h
        return h + self.mix * (h_kalman - h)


class AllStar1920to1959(nn.Module):
    """30-Year Free-Lunch Fusion: 1929 Bloch -> 1948 Shannon -> 1959 Kalman -> 1927 Black!"""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.bloch = BlochCrystalPhase(d)
        self.shannon = ShannonEntropyGate(d)
        self.kalman = KalmanResidualFusion(d)
        self.black = BlackNegativeFeedback(d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.black(self.kalman(self.shannon(self.bloch(h))))


class Huffman3TierSorobanHead(nn.Module):
    """1952 David Huffman 3-Tier Variable-Length Soroban Head:
      - Tier 1 (Top-256 ultra-frequent tokens, ~45-55% of all tokens!): tiny [D -> 257] matmul!
      - Tier 2 (Next 3,840 frequent tokens, ~30% of tokens): [D -> 3841] matmul!
      - Tier 3 (Long tail 45,056 tokens, ~15-20% of tokens): Soroban Go-dama x Ichi-dama!
    """

    def __init__(self, d_model: int, vocab_size: int, freq_order: torch.Tensor, t1: int = 256, t2: int = 3840, csz: int = 256) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.t1 = t1
        self.t2 = t2
        self.t12 = t1 + t2
        self.csz = csz
        self.n_clusters = max(1, math.ceil((vocab_size - self.t12) / csz))

        inv = torch.empty_like(freq_order)
        inv[freq_order] = torch.arange(vocab_size, dtype=torch.long)
        self.register_buffer("orig_to_sorted", inv)

        self.proj_t1 = nn.Linear(d_model, t1 + 1, bias=False)
        self.proj_t2 = nn.Linear(d_model, t2 + 1, bias=False)
        self.tail_hi = nn.Linear(d_model, self.n_clusters, bias=False)
        self.tail_mod = nn.Embedding(self.n_clusters, d_model)
        self.tail_lo = nn.Linear(d_model, csz, bias=False)

    def forward_loss(self, h: torch.Tensor, targets: torch.Tensor, ignore_index: int = 0) -> torch.Tensor:
        h_f = h.reshape(-1, self.d_model)
        t_f = targets.reshape(-1)
        valid = t_f != ignore_index
        h_v = h_f[valid]
        t_s = self.orig_to_sorted.index_select(0, t_f[valid].clamp(0, self.vocab_size - 1))

        # Tier 1: [N, 257]
        go_t2 = t_s >= self.t1
        y1 = torch.where(go_t2, torch.full_like(t_s, self.t1), t_s)
        loss = F.cross_entropy(self.proj_t1(h_v).float(), y1, reduction="sum")

        # Tier 2: only ~45-55% of tokens enter here!
        if go_t2.any():
            idx2 = go_t2.nonzero(as_tuple=False).squeeze(-1)
            h2 = h_v.index_select(0, idx2)
            ts2 = t_s.index_select(0, idx2)
            go_t3 = ts2 >= self.t12
            y2 = torch.where(go_t3, torch.full_like(ts2, self.t2), ts2 - self.t1)
            loss = loss + F.cross_entropy(self.proj_t2(h2).float(), y2, reduction="sum")

            # Tier 3: only ~15-20% of tokens enter here!
            if go_t3.any():
                idx3 = go_t3.nonzero(as_tuple=False).squeeze(-1)
                h3 = h2.index_select(0, idx3)
                t_rel = ts2.index_select(0, idx3) - self.t12
                t_hi = t_rel // self.csz
                t_lo = t_rel % self.csz
                loss = loss + F.cross_entropy(self.tail_hi(h3).float(), t_hi, reduction="sum")
                loss = loss + F.cross_entropy(self.tail_lo(h3 + self.tail_mod(t_hi)).float(), t_lo, reduction="sum")

        return loss / float(h_v.shape[0])


def run_pretrain_ab(
    name: str,
    cfg: SeiritsuFractalConfig,
    tr_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    hook_cls: type[nn.Module] | None = None,
    use_cg_beta: bool = False,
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

    # Track previous global gradient direction for 1952 Polak-Ribiere CG adaptive momentum beta_t
    prev_g_norm_sq = 1.0
    prev_sample_g = None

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

        if use_cg_beta:
            # 1952 Hestenes-Stiefel / Polak-Ribiere CG adaptive beta from representative core grad
            g_ref = m.l1_encoder[0].mlp.gate_proj.weight.grad
            if g_ref is not None:
                g_f = g_ref.float().reshape(-1)
                g_sq = float((g_f @ g_f).item()) + 1e-8
                if prev_sample_g is not None:
                    pr_num = float((g_f @ (g_f - prev_sample_g)).item())
                    beta_cg = max(0.75, min(0.97, 0.85 + 0.15 * max(-0.5, min(0.8, pr_num / prev_g_norm_sq))))
                    for pg in opt.param_groups:
                        if pg.get("use_muon", False):
                            pg["momentum"] = beta_cg
                prev_sample_g = g_f.clone()
                prev_g_norm_sq = g_sq

        opt.step()
        if (step + 1) in (60, 120):
            vh[step + 1] = eval_val()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  {name:44s} | S60={vh[60]:6.4f} | S120={vh[120]:6.4f} (PPL={math.exp(vh[120]):5.2f}) | {dt:5.1f}s", flush=True)
    return {"name": name, "s60": vh[60], "s120": vh[120], "sec": dt}


def run_huffman_head_bench(tr_chunks: torch.Tensor, vocab_size: int, dev: torch.device) -> None:
    print("\n========================================================================================")
    print(" PART B: 1952 DAVID HUFFMAN 3-TIER SOROBAN HEAD vs 2-TIER SOROBAN (49K VOCAB, D=1024)")
    print("========================================================================================")
    counts = torch.bincount(tr_chunks.reshape(-1), minlength=vocab_size)
    freq_order = torch.argsort(counts, descending=True)
    # Coverage stats
    sorted_counts = counts[freq_order].float()
    tot = sorted_counts.sum().item()
    cov256 = sorted_counts[:256].sum().item() / tot * 100.0
    cov4096 = sorted_counts[:4096].sum().item() / tot * 100.0
    print(f"  Real Corpus Zipf Coverage: Top-256 = {cov256:.1f}% | Top-4096 = {cov4096:.1f}%")

    D = 1024
    B, T = 16, 256  # 4,096 tokens/step
    h_in = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_in = tr_chunks[:B].to(dev)

    head_2t = SorobanAdaptiveHead(D, vocab_size, head_vocab=4096, cluster_size=256, freq_order=freq_order, use_barron_fix=False).to(dev, torch.bfloat16)
    head_3t = Huffman3TierSorobanHead(D, vocab_size, freq_order=freq_order, t1=256, t2=3840, csz=256).to(dev, torch.bfloat16)

    for label, mod in [("2-Tier Soroban (4K + Tail)", head_2t), ("3-Tier Huffman-Soroban (256 + 3.8K + Tail)", head_3t)]:
        # Warmup
        for _ in range(5):
            mod.zero_grad(set_to_none=True)
            h_in.grad = None
            mod.forward_loss(h_in, y_in).backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(30):
            mod.zero_grad(set_to_none=True)
            h_in.grad = None
            mod.forward_loss(h_in, y_in).backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"  {label:44s} | Fwd+Bwd = {ms:5.2f} ms/step | Peak VRAM = {vram_mb:6.1f} MB")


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
    print(" PART A: 1950s LEGENDARY PAPERS + 1920s-1950s ALL-STAR FUSION (52M, 120s, RTX 5060 Ti)")
    print("========================================================================================")
    r0 = run_pretrain_ab("0. Baseline (Muon Standard)", cfg, tr_chunks, val_chunks, dev, dtype)
    r1 = run_pretrain_ab("1. [1952 Hestenes-Stiefel] CG Beta_t", cfg, tr_chunks, val_chunks, dev, dtype, use_cg_beta=True)
    r2 = run_pretrain_ab("2. [1959 Kalman] Optimal State Fusion", cfg, tr_chunks, val_chunks, dev, dtype, KalmanResidualFusion)
    r3 = run_pretrain_ab("3. [27Black+29Bloch+48Shannon+59Kalman]", cfg, tr_chunks, val_chunks, dev, dtype, AllStar1920to1959)

    print("----------------------------------------------------------------------------------------")
    for r in (r1, r2, r3):
        d_ce = r["s120"] - r0["s120"]
        spd = r0["sec"] / r["sec"]
        tag = "WIN!" if d_ce < -0.005 else ("NEUTRAL" if abs(d_ce) <= 0.005 else "LOSS")
        print(f"  vs Base -> {r['name']:44s} | dCE={d_ce:+.4f} | speed={spd:.2f}x | {tag}")

    run_huffman_head_bench(tr_chunks, cfg.vocab_size, dev)


if __name__ == "__main__":
    main()
