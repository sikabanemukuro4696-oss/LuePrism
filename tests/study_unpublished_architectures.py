"""Unpublished Frontier Architectures Lab — 4 Original Paradigms Benchmarked on RTX 5060 Ti.

Pits 4 genuinely unpublished architectural paradigms (dropped cleanly into `SeiritsuFractalLM`,
all strictly causal!) against Baseline `SeiritsuFractalLM` on BOTH:
  - Part 1: Real Language Modeling Held-Out Val CE (Exact 20.0s GPU budget, `corpus_2m_GOLD.txt`)
  - Part 2: Unseen 2-Hop Relational Pointer Deduction (250 steps, 512 unseen tables, random=12.5%)

The 4 Unpublished Paradigms:
  - U1_LatentBytecodeVM       : Differentiable Register VM (soft opcodes: READ/WRITE/BIND/SWAP on R=8 registers)
  - U2_OrigamiFolding3D       : Origami 3D-Coordinate Causal Attention (folds 1D text into 3D space; proximity = attention!)
  - U3_AnnihilationDualStream : Matter (hypothesis) vs Antimatter (refutation) streams with per-layer physical annihilation!
  - U4_MetabolicATP_Net       : Self-organizing ATP energy competition across blocks (productive circuits grow, idle sleep!)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


# ==============================================================================
# U1: Differentiable Register VM (Soft-Bytecode Virtual CPU inside Fractal Core)
# ==============================================================================


class DifferentiableRegisterVM(nn.Module):
    """Causal soft-bytecode VM operating on `n_regs` vector registers per sequence."""

    def __init__(self, dim: int, n_regs: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.n_regs = n_regs
        self.norm = nn.RMSNorm(dim, eps=1e-5)
        self.write_addr = nn.Linear(dim, n_regs, bias=False)
        self.read_addr = nn.Linear(dim, n_regs, bias=False)
        self.val_proj = nn.Linear(dim, dim, bias=False)
        self.op_gate = nn.Linear(dim, 2, bias=True)  # [write_strength, bind_vs_replace]
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> strictly causal prefix register accumulation via associative scan!
        bsz, seq_len, dim = x.shape
        xn = self.norm(x)
        w_addr = F.softmax(self.write_addr(xn), dim=-1)  # [B, T, R]
        r_addr = F.softmax(self.read_addr(xn), dim=-1)   # [B, T, R]
        gates = torch.sigmoid(self.op_gate(xn))          # [B, T, 2]
        w_str = gates[..., 0:1]                          # [B, T, 1]
        val = self.val_proj(xn)                          # [B, T, D]

        # Strictly causal register state via cumulative weighted writes (parallel O(T*R*D)!)
        # Write delta at step t into register r: w_addr[t, r] * w_str[t] * val[t]
        writes = (w_addr * w_str).unsqueeze(-1) * val.unsqueeze(2)  # [B, T, R, D]
        reg_states = torch.cumsum(writes, dim=1)                    # [B, T, R, D] (strictly causal!)
        # Normalize by cumulative write weight to prevent unbounded growth
        w_cum = torch.cumsum(w_addr * w_str, dim=1).unsqueeze(-1).clamp(min=1e-4)
        reg_norm = reg_states / w_cum
        # Read out register addressed by r_addr[t]
        read_val = (r_addr.unsqueeze(-1) * reg_norm).sum(dim=2)     # [B, T, D]
        return x + self.out_proj(read_val)


# ==============================================================================
# U2: Origami-Folding 3D Memory Manifold (3D Euclidean Proximity Causal Attention)
# ==============================================================================


class OrigamiFolding3DLayer(nn.Module):
    """Folds 1D sequence into learned 3D coordinates (x,y,z); causal attention = 3D proximity!"""

    def __init__(self, dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm = nn.RMSNorm(dim, eps=1e-5)
        # Predict 3D origami coordinates per head for query (read point) and key (fold point)
        self.q_coord = nn.Linear(dim, n_heads * 3, bias=False)
        self.k_coord = nn.Linear(dim, n_heads * 3, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        nn.init.normal_(self.o_proj.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        xn = self.norm(x)
        qc = torch.tanh(self.q_coord(xn)).view(bsz, seq_len, self.n_heads, 3).transpose(1, 2)  # [B, H, T, 3]
        kc = torch.tanh(self.k_coord(xn)).view(bsz, seq_len, self.n_heads, 3).transpose(1, 2)  # [B, H, T, 3]
        v = self.v_proj(xn).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Pairwise squared 3D Euclidean distance: -||qc_i - kc_j||^2 / temp (strictly causal!)
        dist2 = torch.cdist(qc.float(), kc.float(), p=2.0).pow(2)  # [B, H, T, T]
        temp = F.softplus(self.log_temp).clamp(min=0.1)
        scores = -dist2 / temp
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return x + self.o_proj(out)


# ==============================================================================
# U3: Matter / Antimatter Dual-Stream Annihilation Layer
# ==============================================================================


class AnnihilationDualLayer(nn.Module):
    """Runs Matter (constructive) vs Antimatter (refutation) streams; overlapping conflicts annihilate!"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-5)
        self.matter_proj = nn.Linear(dim, dim, bias=False)
        self.antimatter_proj = nn.Linear(dim, dim, bias=False)
        self.annihilate_gate = nn.Parameter(torch.full((dim,), 0.35))
        self.out_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        m = F.silu(self.matter_proj(xn))
        a = F.silu(self.antimatter_proj(xn))
        # Physical annihilation where Matter & Antimatter collide (elementwise conflict energy!)
        conflict = torch.sigmoid(m * a)
        surviving = m * (1.0 - self.annihilate_gate.view(1, 1, -1) * conflict)
        return x + self.out_proj(surviving)


# ==============================================================================
# Wrapper Model Testing All 4 Unpublished Paradigms Inside SeiritsuFractalLM
# ==============================================================================


class FrontierFractalLM(SeiritsuFractalLM):
    def __init__(self, config: SeiritsuFractalConfig, paradigm: str = "baseline") -> None:
        super().__init__(config)
        self.paradigm = paradigm
        d = config.d_core
        if paradigm == "vm":
            self.extra_layers = nn.ModuleList([DifferentiableRegisterVM(d, n_regs=8) for _ in range(len(self.core_blocks))])
        elif paradigm == "origami":
            self.extra_layers = nn.ModuleList([OrigamiFolding3DLayer(d, n_heads=4) for _ in range(len(self.core_blocks))])
        elif paradigm == "annihilate":
            self.extra_layers = nn.ModuleList([AnnihilationDualLayer(d) for _ in range(len(self.core_blocks))])
        else:
            self.extra_layers = None

        if paradigm == "atp":
            # Learnable + metabolic ATP energy balance per core block
            self.register_buffer("atp_balance", torch.ones(len(self.core_blocks)))
            self.atp_temp = nn.Parameter(torch.tensor(1.0))

    def _run_core_at_level(self, h: torch.Tensor, lv: int) -> torch.Tensor:
        n = len(self.core_blocks)
        use_n = max(1, n // 2) if (self.config.use_deep_apex and lv == 1) else n
        loops = 2 if (self.config.use_deep_apex and lv >= 3) else 1

        cur = h
        for lp in range(loops):
            h_in = cur
            for i in range(use_n):
                if self.paradigm == "atp":
                    prev = cur
                    out_i = self.core_blocks[i](cur)
                    delta = out_i - prev
                    # Metabolic ATP allocation: snapshot detached copy before softmax so in-place update never collides!
                    atp_snap = self.atp_balance[:use_n].detach().clone()
                    atp_w = (F.softmax(atp_snap * self.atp_temp.clamp(0.2, 3.0), dim=0)[i] * use_n).to(cur.dtype)
                    cur = prev + atp_w * delta
                    if self.training:
                        with torch.no_grad():
                            contrib = float(delta.float().norm().item() / (prev.float().norm().item() + 1e-5))
                            self.atp_balance[i] = 0.95 * self.atp_balance[i] + 0.05 * min(3.0, contrib * 4.0)
                else:
                    cur = self.core_blocks[i](cur)
                    if self.extra_layers is not None:
                        cur = self.extra_layers[i](cur)
            cur = self.core_norm(cur if lp == 0 else (h_in + self.apex_loop_gate.view(1, 1, -1) * cur))
        return cur


# ==============================================================================
# Benchmarks (Part 1: 20s Real LM, Part 2: Unseen 2-Hop Pointer Logic)
# ==============================================================================


def make_lm_cfg(vocab: int) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=8,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        deltanet_chunk_size=128,
        enable_parallel_l1=False,
    )


def run_all() -> None:
    from tests.study_knack_grokking import VOCAB_SIZE, eval_zero_hint, make_batch, make_cfg

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Unpublished Frontier Architectures Lab on {torch.cuda.get_device_name(0)} ===")

    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    paradigms = [
        ("0_Baseline_Fractal", "baseline"),
        ("U1_LatentBytecodeVM", "vm"),
        ("U2_OrigamiFolding3D", "origami"),
        ("U3_AnnihilationDual", "annihilate"),
        ("U4_MetabolicATP_Net", "atp"),
    ]

    print("\n=== Part 1: Real Language Modeling (Exact 20.0s GPU Budget) ===")
    val_batches = [
        torch.tensor(val_ids[(vi * 2048) % (len(val_ids) - 2049) : (vi * 2048) % (len(val_ids) - 2049) + 2048], dtype=torch.long, device=dev).view(4, 512)
        for vi in range(8)
    ]
    for name, para in paradigms:
        torch.manual_seed(42)
        m = FrontierFractalLM(make_lm_cfg(vocab), paradigm=para).to(dev, dtype=torch.bfloat16)
        opt = MuonAdamWHybrid(m, muon_lr=0.030, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st = 0
        while (time.perf_counter() - t0) < 20.0:
            off = (st * 2048) % (len(train_ids) - 2049)
            x = torch.tensor(train_ids[off : off + 2048], dtype=torch.long, device=dev).view(4, 512)
            opt.zero_grad(set_to_none=True)
            out_f = m.forward_fractal(x, return_aux=True)
            logits = m.lm_head(out_f["hidden_states"])
            loss = (
                F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1)).float()
                + 1e-4 * (torch.logsumexp(logits, dim=-1).float() ** 2).mean()
                + 0.2 * out_f["jepa_loss"]
                + 0.1 * out_f["rec_loss"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            st += 1
        torch.cuda.synchronize()
        m.eval()
        with torch.no_grad():
            ce = sum(
                float(F.cross_entropy(m.lm_head(m.forward_fractal(xv, return_aux=False)["hidden_states"]).float().reshape(-1, vocab), xv.reshape(-1)).item())
                for xv in val_batches
            ) / len(val_batches)
        print(f"  [{name:21s}] steps={st:3d} | Val_CE={ce:.4f} (PPL={math.exp(ce):5.1f})", flush=True)
        del m, opt
        torch.cuda.empty_cache()

    print("\n=== Part 2: Unseen 2-Hop Pointer Deduction (250 steps + MinPair CLP, random=12.5%) ===")
    for name, para in paradigms:
        torch.manual_seed(42)
        m = FrontierFractalLM(make_cfg(), paradigm=para).to(dev, dtype=torch.bfloat16)
        opt = MuonAdamWHybrid(m, muon_lr=0.025, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)
        m.train()
        t0 = time.perf_counter()
        for step in range(250):
            x_o, x_cf = make_batch(48, 2000 + step, dev, hint_prob=0.0)
            opt.zero_grad(set_to_none=True)
            out_o = m.forward_fractal(x_o, return_aux=True)
            h_o = out_o["hidden_states"]
            lo = m.lm_head(h_o).float()
            out_cf = m.forward_fractal(x_cf, return_aux=True)
            h_cf = out_cf["hidden_states"]
            lcf = m.lm_head(h_cf).float()
            cf_sep = F.relu(F.cosine_similarity(h_o[:, -1, :].float(), h_cf[:, -1, :].float(), dim=-1) - 0.1).mean()
            loss = (
                F.cross_entropy(lo.reshape(-1, VOCAB_SIZE), x_o.reshape(-1))
                + 3.0 * F.cross_entropy(lo[:, -1, :], x_o[:, -1])
                + 3.0 * F.cross_entropy(lcf[:, -1, :], x_cf[:, -1])
                + 0.5 * cf_sep
                + 0.15 * out_o["jepa_loss"]
                + 0.05 * out_o["rec_loss"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        ev = eval_zero_hint(m, dev)
        print(
            f"  [{name:21s}] Unseen_Acc={ev['unseen_acc']:5.1f}% | CF_Pair_Acc={ev['cf_pair_acc']:5.1f}% | time={time.perf_counter()-t0:4.1f}s",
            flush=True,
        )
        del m, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run_all()
