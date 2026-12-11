r"""Pure Vector Distillation of Dense lm_head -> SorobanAdaptiveHead on Hoshiakari-4B-Distill-v1.

Tests whether a dense 49,152-vocab `lm_head` can be converted to a 10x smaller
Bi-Quinary `SorobanAdaptiveHead` PURELY via frozen-backbone hidden-vector distillation
(zero backbone backprop, ~30-60s on 8GB RTX 5060 Ti), evaluated leak-free on WikiText-2 Test.

Compares:
  0. Dense 49K Baseline (exact reference)
  1. Soroban-Linear (4096 head + 176x256, exact soroban_head.py)
  2. Soroban-FiLM   (4096 head + 176x256, non-linear Go-dama FiLM modulation)
  3. Soroban-FiLM   (8192 head + 160x256, high-coverage exact head + FiLM)

Also benchmarks 15B-scale (d=4096, V=49152, N=4096 tokens) Fwd+Bwd speed & VRAM.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import quantize_core_to_fp8

REPO_ROOT = Path(__file__).resolve().parents[1]
DISTILL_DIR = REPO_ROOT / "models" / "Hoshiakari-4B-Distill-v1"
CACHE_DIR = REPO_ROOT / "data" / "public_benchmarks_cache"
CURRICULUM_PATH = REPO_ROOT / "data" / "fractal_seiritsu_curriculum_v1.jsonl"
ARXIV_DIR = REPO_ROOT / "data" / "real_arxiv_2m"


class SorobanDistillableHead(nn.Module):
    """Soroban Bi-Quinary Head supporting both Linear and FiLM Go-dama modulation."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        head_vocab: int,
        cluster_size: int,
        sorted_to_orig: torch.Tensor,
        mode: str = "film",
        rank: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.head_vocab = int(head_vocab)
        self.tail_vocab = self.vocab_size - self.head_vocab
        self.cluster_size = int(cluster_size)
        self.n_clusters = math.ceil(self.tail_vocab / self.cluster_size)
        self.mode = mode
        self.rank = int(rank)

        order = sorted_to_orig.long().clone().cpu()
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(self.vocab_size, dtype=torch.long)
        self.register_buffer("sorted_to_orig", order)
        self.register_buffer("orig_to_sorted", inv_order)

        # Exact Top-K head weights (frozen exact copy of W_dense) + 1 trainable TAIL router
        self.head_exact = nn.Linear(d_model, head_vocab, bias=False)
        self.tail_router = nn.Linear(d_model, 1, bias=True)

        # Go-dama (cluster router)
        self.tail_hi = nn.Linear(d_model, self.n_clusters, bias=True)

        # Ichi-dama (cluster-conditioned leaf)
        if mode == "linear":
            self.tail_cluster_shift = nn.Embedding(self.n_clusters, d_model)
            self.tail_cluster_scale = None
            nn.init.normal_(self.tail_cluster_shift.weight, std=0.02)
            self.tail_lo = nn.Linear(d_model, self.cluster_size, bias=True)
        elif mode == "film":
            self.tail_cluster_shift = nn.Embedding(self.n_clusters, d_model)
            self.tail_cluster_scale = nn.Embedding(self.n_clusters, d_model)
            nn.init.zeros_(self.tail_cluster_scale.weight)
            nn.init.normal_(self.tail_cluster_shift.weight, std=0.02)
            self.tail_lo = nn.Linear(d_model, self.cluster_size, bias=True)
        else:
            # Per-cluster low-rank SVD Ichi-dama: W_c ≈ U_c @ V_c
            self.tail_V = nn.Parameter(torch.empty(self.n_clusters, self.rank, d_model))
            self.tail_U = nn.Parameter(torch.empty(self.n_clusters, self.cluster_size, self.rank))
            self.tail_b = nn.Parameter(torch.zeros(self.n_clusters, self.cluster_size))
            nn.init.normal_(self.tail_V, std=0.02)
            nn.init.normal_(self.tail_U, std=0.02)

    def init_from_dense(self, W_dense: torch.Tensor) -> None:
        """Exact copy for Top-K head + centroid init for Go-dama (+ exact SVD init for lowrank)."""
        with torch.no_grad():
            head_ids = self.sorted_to_orig[: self.head_vocab]
            self.head_exact.weight.copy_(W_dense.index_select(0, head_ids))
            self.head_exact.weight.requires_grad_(False)

            tail_ids = self.sorted_to_orig[self.head_vocab :]
            W_tail = W_dense.index_select(0, tail_ids)
            pad = self.n_clusters * self.cluster_size - W_tail.shape[0]
            if pad > 0:
                W_tail = torch.cat([W_tail, torch.zeros(pad, self.d_model, device=W_tail.device, dtype=W_tail.dtype)], dim=0)
            W_c = W_tail.view(self.n_clusters, self.cluster_size, self.d_model)
            centroids = W_c.mean(dim=1)
            self.tail_hi.weight.copy_(centroids)
            self.tail_hi.bias.zero_()
            self.tail_router.weight.copy_(centroids.mean(dim=0, keepdim=True))
            self.tail_router.bias.fill_(math.log(max(1, self.tail_vocab)))

            if self.mode == "svd":
                # Exact per-cluster truncated SVD of centered intra-cluster weights
                W_centered = (W_c - centroids.unsqueeze(1)).float()
                U, S, Vh = torch.linalg.svd(W_centered, full_matrices=False)
                r = min(self.rank, S.shape[-1])
                sqrt_s = S[:, :r].clamp_min(0).sqrt()
                self.tail_U.zero_()
                self.tail_V.zero_()
                self.tail_U[:, :, :r].copy_(U[:, :, :r] * sqrt_s.unsqueeze(1))
                self.tail_V[:, :r, :].copy_(Vh[:, :r, :] * sqrt_s.unsqueeze(-1))

    def compute_lo_logits(self, h: torch.Tensor, c_idx: torch.Tensor) -> torch.Tensor:
        if self.mode == "linear":
            mod = h + self.tail_cluster_shift(c_idx)
            return self.tail_lo(mod)
        if self.mode == "film":
            scale = 1.0 + self.tail_cluster_scale(c_idx)
            shift = self.tail_cluster_shift(c_idx)
            mod = F.silu(h * scale + shift)
            return self.tail_lo(mod)
        # svd: [N, d] @ [N, d, r] -> [N, r] @ [N, r, C] -> [N, C]
        V_sel = self.tail_V.index_select(0, c_idx)  # [N, r, d]
        U_sel = self.tail_U.index_select(0, c_idx)  # [N, C, r]
        b_sel = self.tail_b.index_select(0, c_idx)  # [N, C]
        z_r = torch.bmm(V_sel, h.unsqueeze(-1))     # [N, r, 1]
        return torch.bmm(U_sel, z_r).squeeze(-1) + b_sel

    def nll_loss(self, h: torch.Tensor, targets: torch.Tensor) -> Tuple[float, int, float, float]:
        """Exact NLL over full vocabulary; also returns head-only and tail-only CE."""
        h_f = h.float()
        t_sort = self.orig_to_sorted.index_select(0, targets.clamp(0, self.vocab_size - 1))
        is_tail = t_sort >= self.head_vocab
        t_head = torch.where(is_tail, torch.full_like(t_sort, self.head_vocab), t_sort)

        lg_h = torch.cat([self.head_exact(h_f), self.tail_router(h_f)], dim=-1)
        logp_head = F.log_softmax(lg_h, dim=-1)
        nll = -logp_head[torch.arange(h_f.shape[0], device=h_f.device), t_head]

        head_ce = nll[~is_tail].mean().item() if (~is_tail).any() else 0.0

        tail_ce = 0.0
        if is_tail.any():
            idx = is_tail.nonzero(as_tuple=False).squeeze(-1)
            h_t = h_f.index_select(0, idx)
            t_rel = t_sort.index_select(0, idx) - self.head_vocab
            t_hi = t_rel // self.cluster_size
            t_lo = t_rel % self.cluster_size

            logp_hi = F.log_softmax(self.tail_hi(h_t), dim=-1)
            nll_hi = -logp_hi[torch.arange(h_t.shape[0], device=h_f.device), t_hi]

            logp_lo = F.log_softmax(self.compute_lo_logits(h_t, t_hi), dim=-1)
            nll_lo = -logp_lo[torch.arange(h_t.shape[0], device=h_f.device), t_lo]

            nll[idx] = nll[idx] + nll_hi + nll_lo
            tail_ce = nll[idx].mean().item()

        return nll.sum().item(), h_f.shape[0], head_ce, tail_ce

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def build_semantic_soroban_order(
    W_dense: torch.Tensor,
    freq_counts: torch.Tensor,
    head_vocab: int,
    cluster_size: int,
    kmeans_iters: int = 12,
) -> torch.Tensor:
    """Top `head_vocab` by calibration frequency + balanced spherical K-means on tail W_dense."""
    V = W_dense.shape[0]
    dev = W_dense.device
    freq_order = torch.argsort(freq_counts, descending=True)
    head_ids = freq_order[:head_vocab]
    tail_ids = freq_order[head_vocab:]

    n_tail = tail_ids.numel()
    n_clusters = math.ceil(n_tail / cluster_size)
    W_tail = F.normalize(W_dense.index_select(0, tail_ids).float(), dim=-1)

    # Fast GPU spherical K-means
    gen = torch.Generator(device=dev).manual_seed(42)
    perm = torch.randperm(n_tail, generator=gen, device=dev)[:n_clusters]
    centers = W_tail.index_select(0, perm).clone()
    for _ in range(kmeans_iters):
        sims = W_tail @ centers.T  # [n_tail, n_clusters]
        assign = sims.argmax(dim=-1)
        new_c = torch.zeros_like(centers)
        new_c.index_add_(0, assign, W_tail)
        norms = new_c.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        centers = new_c / norms

    # Sort tail tokens by (assigned cluster, similarity within cluster) -> pack into balanced clusters of size `cluster_size`
    sims = W_tail @ centers.T
    best_sim, assign = sims.max(dim=-1)
    sort_key = assign.float() * 10.0 - best_sim
    packed_idx = torch.argsort(sort_key)
    tail_sorted = tail_ids.index_select(0, packed_idx)

    return torch.cat([head_ids, tail_sorted], dim=0)


def collect_calibration_texts(max_chars: int = 220_000) -> List[str]:
    texts: List[str] = []
    tot = 0
    if CURRICULUM_PATH.exists():
        with CURRICULUM_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    t = obj.get("text") or obj.get("content") or ""
                    if len(t) > 60:
                        texts.append(t)
                        tot += len(t)
                        if tot >= max_chars // 2:
                            break
                except Exception:
                    continue
    if ARXIV_DIR.exists():
        for p in sorted(ARXIV_DIR.glob("*.txt"))[:8]:
            t = p.read_text(encoding="utf-8", errors="ignore")
            texts.append(t[:30_000])
            tot += min(len(t), 30_000)
            if tot >= max_chars:
                break
    return texts


@torch.no_grad()
def extract_hidden_states(
    model: SeiritsuFractalLM,
    tok: Tokenizer,
    texts: List[str],
    dev: torch.device,
    seq_len: int = 512,
    max_chunks: int = 48,
) -> Tuple[torch.Tensor, torch.Tensor]:
    all_ids: List[int] = []
    for t in texts:
        all_ids.extend(tok.encode(t).ids)
    n_chunks = min(max_chunks, len(all_ids) // seq_len)
    hs: List[torch.Tensor] = []
    tgts: List[torch.Tensor] = []
    for i in range(0, n_chunks, 2):
        b = min(2, n_chunks - i)
        batch_ids = [all_ids[(i + k) * seq_len : (i + k + 1) * seq_len] for k in range(b)]
        x = torch.tensor(batch_ids, dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"]
        # forward_fractal already shifts internally: h[:, t] predicts x[:, t]
        hs.append(h.reshape(-1, h.shape[-1]).to(torch.bfloat16).cpu())
        tgts.append(x.reshape(-1).cpu())
    return torch.cat(hs, dim=0), torch.cat(tgts, dim=0)


def distill_soroban_head(
    soroban: SorobanDistillableHead,
    W_dense: torch.Tensor,
    h_cal: torch.Tensor,
    dev: torch.device,
    steps: int = 600,
    batch_size: int = 256,
    lr: float = 3e-3,
    top_k_clusters: int = 4,
) -> float:
    """Exact Chain-Rule KL Vector Distillation from frozen W_dense + cached hidden vectors h_cal."""
    t0 = time.perf_counter()
    soroban = soroban.to(dev).float()
    W_f = W_dense.to(dev).float()
    N = h_cal.shape[0]
    head_vocab = soroban.head_vocab
    n_clusters = soroban.n_clusters
    c_size = soroban.cluster_size
    tail_vocab = soroban.tail_vocab
    pad = n_clusters * c_size - tail_vocab

    head_ids = soroban.sorted_to_orig[:head_vocab]
    tail_ids = soroban.sorted_to_orig[head_vocab:]
    W_head = W_f.index_select(0, head_ids)
    W_tail = W_f.index_select(0, tail_ids)

    trainable = [p for p in soroban.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,))
        h = h_cal.index_select(0, idx).to(dev, dtype=torch.float32)

        with torch.no_grad():
            z_head = F.linear(h, W_head)                     # [B, head_vocab]
            z_tail = F.linear(h, W_tail)                     # [B, tail_vocab]
            if pad > 0:
                z_tail_pad = torch.cat([z_tail, torch.full((batch_size, pad), -1e9, device=dev)], dim=-1)
            else:
                z_tail_pad = z_tail
            z_tail_c = z_tail_pad.view(batch_size, n_clusters, c_size)
            lse_c = torch.logsumexp(z_tail_c, dim=-1)        # [B, n_clusters]
            lse_tail = torch.logsumexp(lse_c, dim=-1, keepdim=True)  # [B, 1]

            # Exact teacher distributions
            z_top_t = torch.cat([z_head, lse_tail], dim=-1)
            p_top_t = F.softmax(z_top_t, dim=-1)
            p_tail_mass = p_top_t[:, -1]                     # [B]
            p_hi_t = F.softmax(lse_c, dim=-1)                # [B, n_clusters]

            # Top-K active clusters per token for exact leaf KL
            topk_p, topk_c = torch.topk(p_hi_t, k=min(top_k_clusters, n_clusters), dim=-1)  # [B, K]

        # Student predictions
        z_tail_router = soroban.tail_router(h)               # [B, 1]
        logp_top_s = F.log_softmax(torch.cat([z_head, z_tail_router], dim=-1), dim=-1)
        loss_head = -(p_top_t * logp_top_s).sum(dim=-1).mean()

        logp_hi_s = F.log_softmax(soroban.tail_hi(h), dim=-1)
        loss_hi = (p_tail_mass * (-(p_hi_t * logp_hi_s).sum(dim=-1))).mean()

        # Leaf KL over top-K clusters (weighted by teacher cluster prob)
        B, K = topk_c.shape
        h_rep = h.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
        c_flat = topk_c.reshape(B * K)
        lg_lo_s = soroban.compute_lo_logits(h_rep, c_flat)
        logp_lo_s = F.log_softmax(lg_lo_s, dim=-1)

        with torch.no_grad():
            z_lo_t = z_tail_c[torch.arange(B, device=dev).unsqueeze(1), topk_c].reshape(B * K, c_size)
            p_lo_t = F.softmax(z_lo_t, dim=-1)

        kl_lo = -(p_lo_t * logp_lo_s).sum(dim=-1).view(B, K)
        # Weight by p_tail_mass * topk_p (exact chain-rule KL contribution)
        loss_lo = (p_tail_mass.unsqueeze(1) * topk_p * kl_lo).sum(dim=-1).mean()

        # Also lightly match router scalar directly to lse_tail for fast convergence
        loss_router_mse = 0.1 * F.mse_loss(z_tail_router, lse_tail)

        loss = loss_head + loss_hi + loss_lo + loss_router_mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    return time.perf_counter() - t0


def bench_15b_scale_head(dev: torch.device) -> Dict[str, Dict[str, float]]:
    """Benchmark 15B-scale lm_head (d=4096, V=49152, N=4096 tokens) Fwd+Bwd speed & Peak VRAM."""
    d, V, N = 4096, 49152, 4096
    res: Dict[str, Dict[str, float]] = {}

    for label, kind in [("Dense_49K_15B", "dense"), ("Soroban_FiLM_4K_15B", "film"), ("Soroban_SVD16_4K_15B", "svd")]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        h = torch.randn(N, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
        # Zipf-like targets (80% in top 4096)
        is_head = torch.rand(N, device=dev) < 0.80
        t = torch.where(is_head, torch.randint(0, 4096, (N,), device=dev), torch.randint(4096, V, (N,), device=dev))

        if kind == "dense":
            mod = nn.Linear(d, V, bias=False).to(dev, dtype=torch.bfloat16)
            def _step():
                loss = F.cross_entropy(mod(h), t)
                loss.backward()
                mod.zero_grad(set_to_none=True)
                h.grad = None
        else:
            order = torch.arange(V)
            mod = SorobanDistillableHead(d, V, 4096, 256, order, mode=kind, rank=16).to(dev, dtype=torch.bfloat16)
            def _step():
                t_sort = mod.orig_to_sorted.index_select(0, t)
                is_t = t_sort >= mod.head_vocab
                t_h = torch.where(is_t, torch.full_like(t_sort, mod.head_vocab), t_sort)
                lg_h = torch.cat([mod.head_exact(h), mod.tail_router(h)], dim=-1)
                loss = F.cross_entropy(lg_h, t_h, reduction="sum")
                if is_t.any():
                    idx = is_t.nonzero(as_tuple=False).squeeze(-1)
                    ht = h.index_select(0, idx)
                    tr = t_sort.index_select(0, idx) - mod.head_vocab
                    thi = tr // mod.cluster_size
                    tlo = tr % mod.cluster_size
                    loss = loss + F.cross_entropy(mod.tail_hi(ht), thi, reduction="sum")
                    loss = loss + F.cross_entropy(mod.compute_lo_logits(ht, thi), tlo, reduction="sum")
                (loss / N).backward()
                mod.zero_grad(set_to_none=True)
                h.grad = None

        # Warmup
        for _ in range(3):
            _step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        iters = 15
        for _ in range(iters):
            _step()
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
        params_m = sum(p.numel() for p in mod.parameters()) / 1e6
        res[label] = {
            "fwd_bwd_ms": round(dt_ms, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "params_m": round(params_m, 2),
        }
        del mod, h, t
    return res


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(DISTILL_DIR / "tokenizer.json"))

    print("====================================================================================")
    print(" PURE VECTOR DISTILLATION: Dense 49K lm_head -> SorobanAdaptiveHead (4B-Distill-v1)")
    print("====================================================================================")

    # 1. Load 4B-Distill-v1 and extract hidden states (leak-free calibration + WikiText-2 Test)
    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(DISTILL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    model.down_gate.data[3:].zero_()
    W_dense = model.lm_head.weight.detach().float().clone()
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    print(f"  Loaded 4B-Distill-v1 in {time.perf_counter()-t0:.1f}s | W_dense={tuple(W_dense.shape)} ({W_dense.numel()/1e6:.2f}M params)", flush=True)

    cal_texts = collect_calibration_texts()
    h_cal, t_cal = extract_hidden_states(model, tok, cal_texts, dev, seq_len=512, max_chunks=56)
    wt2_txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    h_test, t_test = extract_hidden_states(model, tok, [wt2_txt], dev, seq_len=512, max_chunks=9999)
    print(f"  Extracted h_cal={tuple(h_cal.shape)} (leak-free) | h_test={tuple(h_test.shape)} (WikiText-2 Test)", flush=True)

    # Unload 4B backbone completely — pure vector distillation needs ZERO backbone!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Calibration token frequency (strictly from t_cal, ZERO test leakage)
    V = W_dense.shape[0]
    freq = torch.bincount(t_cal.clamp(0, V - 1), minlength=V).to(dev)

    # Evaluate exact Dense 49K Baseline on h_test
    W_dev = W_dense.to(dev)
    tot_nll, tot_n = 0.0, 0
    with torch.no_grad():
        for i in range(0, h_test.shape[0], 512):
            hb = h_test[i : i + 512].to(dev, dtype=torch.float32)
            tb = t_test[i : i + 512].to(dev)
            lg = F.linear(hb, W_dev)
            tot_nll += F.cross_entropy(lg, tb, reduction="sum").item()
            tot_n += tb.numel()
    dense_ce = tot_nll / tot_n
    dense_ppl = math.exp(dense_ce)
    print(f"\n  [0: Dense 49K Baseline ] Params={W_dense.numel()/1e6:5.2f}M | WT2 CE={dense_ce:.4f} (PPL={dense_ppl:.2f})", flush=True)

    results = [
        {
            "name": "0: Dense 49K Baseline",
            "params_m": round(W_dense.numel() / 1e6, 2),
            "compression": 1.0,
            "distill_sec": 0.0,
            "wt2_ce": round(dense_ce, 4),
            "wt2_ppl": round(dense_ppl, 2),
            "delta_ce": 0.0,
        }
    ]

    configs = [
        ("1: Soroban-Linear (4K+176x256)",    4096, 256, "linear", 16, 600),
        ("2: Soroban-FiLM   (4K+176x256)",    4096, 256, "film",   16, 600),
        ("3: Soroban-SVD-16 (4K+176x256)",    4096, 256, "svd",    16, 600),
        ("4: Soroban-SVD-32 (8K+160x256)",    8192, 256, "svd",    32, 600),
    ]

    for name, head_v, c_size, mode, rank, steps in configs:
        order = build_semantic_soroban_order(W_dev, freq, head_v, c_size)
        soroban = SorobanDistillableHead(W_dense.shape[1], V, head_v, c_size, order.cpu(), mode=mode, rank=rank).to(dev)
        soroban.init_from_dense(W_dev)

        # Coverage on WikiText-2 Test
        t_sort_test = soroban.orig_to_sorted.cpu().index_select(0, t_test.clamp(0, V - 1))
        head_cov = (t_sort_test < head_v).float().mean().item() * 100.0

        distill_sec = distill_soroban_head(soroban, W_dev, h_cal, dev, steps=steps, batch_size=256, lr=3e-3, top_k_clusters=4)

        # Evaluate on WikiText-2 Test
        soroban.eval()
        s_nll, s_n = 0.0, 0
        with torch.no_grad():
            for i in range(0, h_test.shape[0], 512):
                hb = h_test[i : i + 512].to(dev, dtype=torch.float32)
                tb = t_test[i : i + 512].to(dev)
                nll_b, nb, _, _ = soroban.nll_loss(hb, tb)
                s_nll += nll_b
                s_n += nb
        ce = s_nll / s_n
        ppl = math.exp(ce)
        pm = soroban.param_count() / 1e6
        comp = W_dense.numel() / soroban.param_count()
        print(
            f"  [{name:30s}] Params={pm:5.2f}M ({comp:4.1f}x smaller) | HeadCov={head_cov:4.1f}% | "
            f"Distill={distill_sec:4.1f}s | WT2 CE={ce:.4f} (PPL={ppl:.2f}, dCE={ce-dense_ce:+.4f})",
            flush=True,
        )
        results.append(
            {
                "name": name,
                "params_m": round(pm, 2),
                "compression": round(comp, 2),
                "head_coverage_pct": round(head_cov, 1),
                "distill_sec": round(distill_sec, 1),
                "wt2_ce": round(ce, 4),
                "wt2_ppl": round(ppl, 2),
                "delta_ce": round(ce - dense_ce, 4),
            }
        )
        del soroban
        torch.cuda.empty_cache()

    print("\n--- [15B-SCALE (d=4096, V=49152, N=4096 tok) TRAINING lm_head SPEED & VRAM] ---", flush=True)
    speed_15b = bench_15b_scale_head(dev)
    for k, v in speed_15b.items():
        print(f"  [{k:22s}] Fwd+Bwd={v['fwd_bwd_ms']:6.2f} ms | PeakVRAM={v['peak_vram_mb']:6.1f} MB | Params={v['params_m']:6.2f}M", flush=True)
    speedup = speed_15b["Dense_49K_15B"]["fwd_bwd_ms"] / max(speed_15b["Soroban_SVD16_4K_15B"]["fwd_bwd_ms"], 1e-6)
    vram_x = speed_15b["Dense_49K_15B"]["peak_vram_mb"] / max(speed_15b["Soroban_SVD16_4K_15B"]["peak_vram_mb"], 1e-6)
    print(f"  => Soroban-SVD16 at 15B scale: {speedup:.1f}x faster lm_head Fwd+Bwd | {vram_x:.1f}x lower Peak VRAM!", flush=True)

    out_path = DISTILL_DIR / "bench_soroban_vector_distill_4b.json"
    out_path.write_text(json.dumps({"wikitext2_distill": results, "scale_15b_head": speed_15b}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()
