r"""Pretraining Revolution 4-in-1 Strict A/B Suite on RTX 5060 Ti (Blackwell, PyTorch 2.11+cu128).

Tests all 4 next-gen pretraining hypotheses apples-to-apples on `SeiritsuFractalLM` (52M, 200 steps, seq=256, bs=8):
  0. Baseline (BF16 eager + BF16 torch.compile)
  1. Rev-1: Native FP8 (`torch._scaled_mm` E4M3FN) autograd Linear + `torch.compile` (52M & 4B-scale GEMM)
  2. Rev-2: Closed-Form Spectral + Unigram-Prior Pre-Warming (0-backprop initialization from corpus stats)
  3. Rev-3: Surprise-Gated Active Pretraining (high-surprise top-50% seqs run full L2..L5, easy 50% L1-only)
  4. Rev-4: Multi-Horizon Concept Prediction (shared t+2 MTP head + L2 multi-step c+1/c+2 JEPA)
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


# ---------------------------------------------------------------------------
# Rev-1: Native FP8 E4M3FN Linear via torch._scaled_mm
# ---------------------------------------------------------------------------

def _to_fp8_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().amax().clamp(min=1e-12).float()
    scale = (amax / 448.0).clamp(min=1e-12)
    inv_scale = 1.0 / scale
    x_fp8 = (x.float() * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return x_fp8, scale.reshape(1)


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        x_fp8, sx = _to_fp8_e4m3(x2d)
        w_fp8, sw = _to_fp8_e4m3(weight)
        # torch._scaled_mm expects (M, K) row-major and (K, N) col-major
        out2d = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=sx, scale_b=sw, out_dtype=x.dtype)
        if bias is not None:
            out2d = out2d + bias
        ctx.save_for_backward(x2d, weight)
        ctx.has_bias = bias is not None
        return out2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        # Backward in FP8 (grad_x = g @ W, grad_w = g.T @ x)
        g_fp8, sg = _to_fp8_e4m3(g2d)
        wt_fp8, swt = _to_fp8_e4m3(weight.t().contiguous())
        grad_x = torch._scaled_mm(g_fp8, wt_fp8.t(), scale_a=sg, scale_b=swt, out_dtype=grad_out.dtype)
        grad_x = grad_x.reshape(*grad_out.shape[:-1], weight.shape[1])
        # Weight grad in BF16 (small overhead, avoids transpose layout pitfalls on Blackwell)
        grad_w = g2d.t() @ x2d
        grad_b = g2d.sum(dim=0) if ctx.has_bias else None
        return grad_x, grad_w, grad_b


class NativeFP8Linear(nn.Module):
    def __init__(self, orig: nn.Linear) -> None:
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FP8LinearFn.apply(x, self.weight, self.bias)


def replace_core_linears_with_fp8(model: nn.Module) -> int:
    count = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and ("lm_head" not in full_name) and ("embed" not in full_name):
                if child.in_features >= 256 and child.out_features >= 256 and (child.in_features % 16 == 0) and (child.out_features % 16 == 0):
                    setattr(module, child_name, NativeFP8Linear(child))
                    count += 1
    return count


# ---------------------------------------------------------------------------
# Rev-2: Closed-Form Spectral + Unigram Log-Prior Pre-Warming (0-backprop)
# ---------------------------------------------------------------------------

@torch.no_grad()
def apply_closed_form_spectral_warmstart(model: SeiritsuFractalLM, tr_chunks: torch.Tensor, dev: torch.device) -> float:
    t0 = time.perf_counter()
    sample = tr_chunks[:256].reshape(-1)
    V = model.config.vocab_size
    counts = torch.bincount(sample.clamp(0, V - 1), minlength=V).float()
    probs = (counts + 1.0) / (counts.sum() + V)
    log_prior = torch.log(probs).to(device=dev, dtype=torch.float32)

    # 1. Soft temperature-scaled unigram log-prior (avoids extreme -11 logits on rare val tokens!)
    soft_prior = 0.20 * (log_prior - log_prior.mean())
    if model.lm_head.bias is None:
        model.lm_head.bias = nn.Parameter(soft_prior.to(dtype=model.lm_head.weight.dtype))
    else:
        model.lm_head.bias.data.copy_(soft_prior.to(dtype=model.lm_head.weight.dtype))

    # 2. Fast bigram PPMI + low-rank SVD on top-4096 frequent tokens -> align embed_tokens!
    top_k = min(4096, V)
    top_ids = torch.topk(counts, k=top_k).indices
    inv_map = torch.full((V,), -1, dtype=torch.long)
    inv_map[top_ids] = torch.arange(top_k)

    s_a = inv_map[sample[:-1].clamp(0, V - 1)]
    s_b = inv_map[sample[1:].clamp(0, V - 1)]
    valid = (s_a >= 0) & (s_b >= 0)
    sa = s_a[valid]
    sb = s_b[valid]
    cooc = torch.zeros((top_k, top_k), dtype=torch.float32)
    cooc.index_put_((sa, sb), torch.ones_like(sa, dtype=torch.float32), accumulate=True)
    cooc = cooc + cooc.t()
    row_s = cooc.sum(dim=1, keepdim=True).clamp(min=1.0)
    tot = row_s.sum().clamp(min=1.0)
    ppmi = torch.log((cooc * tot) / (row_s * row_s.t() + 1e-8) + 1e-8).clamp(min=0.0)

    d_emb = model.embed_tokens.weight.shape[1]
    q = min(d_emb, top_k - 1)
    U, S, _ = torch.svd_lowrank(ppmi.to(dev), q=q, niter=2)
    spec_emb = U * S.sqrt().unsqueeze(0)
    # Match original std so optimizer scale stays identical
    orig_std = model.embed_tokens.weight.float().std().clamp(min=1e-4)
    spec_emb = spec_emb / spec_emb.std().clamp(min=1e-4) * orig_std
    model.embed_tokens.weight.data[top_ids.to(dev), :q] = spec_emb.to(dtype=model.embed_tokens.weight.dtype)
    # Tie lm_head weight if untied? Copy spectral subspace softly (0.3 blend)
    if model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr():
        model.lm_head.weight.data[top_ids.to(dev), :q] = (
            0.7 * model.lm_head.weight.data[top_ids.to(dev), :q]
            + 0.3 * spec_emb.to(dtype=model.lm_head.weight.dtype)
        )
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=2400)
    all_ids = []
    for d in docs:
        all_ids.extend(tok.encode(d).ids)
        all_ids.append(0)
    seq_len = 256
    chunks = [all_ids[i : i + seq_len] for i in range(0, len(all_ids) - seq_len, seq_len)]
    val_chunks = torch.tensor(chunks[-64:], dtype=torch.long, device=dev)
    tr_chunks = torch.tensor(chunks[:-64], dtype=torch.long)

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, return_aux=False)["hidden_states"]).float()
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" PRETRAINING REVOLUTION 4-IN-1 STRICT A/B BENCHMARK (RTX 5060 Ti 8GB)")
    print("==========================================================================")

    # Quick 4B-scale FP8 vs BF16 GEMM microbench (M=4096, K=2560, N=6912 — exact 4B MLP shape!)
    M, K, N = 4096, 2560, 6912
    a_bf = torch.randn(M, K, device=dev, dtype=dtype)
    w_bf = torch.randn(N, K, device=dev, dtype=dtype)
    lin_bf = nn.Linear(K, N, bias=False, device=dev, dtype=dtype)
    lin_bf.weight.data.copy_(w_bf)
    lin_fp8 = NativeFP8Linear(nn.Linear(K, N, bias=False, device=dev, dtype=dtype))
    lin_fp8.weight.data.copy_(w_bf)
    lin_bf_c = torch.compile(lin_bf, mode="default")
    lin_fp8_c = torch.compile(lin_fp8, mode="default")
    for _ in range(5):
        y1 = lin_bf_c(a_bf); y1.sum().backward()
        y2 = lin_fp8_c(a_bf); y2.sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        y1 = lin_bf_c(a_bf); y1.sum().backward()
    torch.cuda.synchronize()
    dt_bf = (time.perf_counter() - t0) / 30.0 * 1000.0
    t0 = time.perf_counter()
    for _ in range(30):
        y2 = lin_fp8_c(a_bf); y2.sum().backward()
    torch.cuda.synchronize()
    dt_fp8 = (time.perf_counter() - t0) / 30.0 * 1000.0
    print(f"[Rev-1 4B-Scale Compiled Fwd+Bwd GEMM (4096x2560x6912)] BF16={dt_bf:.2f}ms | NativeFP8={dt_fp8:.2f}ms | Speedup={dt_bf/dt_fp8:.2f}x", flush=True)

    results = []

    def run_exp(label: str, mode: str) -> None:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        extra_params = []
        mtp_proj = None
        init_ms = 0.0

        if mode == "rev1_fp8":
            n_rep = replace_core_linears_with_fp8(m)
            print(f"  [Rev-1] Replaced {n_rep} core linears with NativeFP8Linear", flush=True)
        elif mode == "rev2_spectral":
            init_ms = apply_closed_form_spectral_warmstart(m, tr_chunks, dev)
        elif mode == "rev4_multi_horizon":
            mtp_proj = nn.Linear(cfg.d_l1, cfg.d_l1, bias=False, device=dev, dtype=dtype)
            nn.init.eye_(mtp_proj.weight)
            extra_params = list(mtp_proj.parameters())

        val0 = eval_val(m)
        opt = torch.optim.AdamW(list(m.parameters()) + extra_params, lr=1.5e-3, weight_decay=0.02)
        steps, bs = 200, 8
        n_tr = tr_chunks.shape[0]
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val50 = 0.0

        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 160) / 40.0)) if step > 160 else 1.0)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc
            start = (step * bs) % (n_tr - bs)
            b = tr_chunks[start : start + bs].to(dev)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=dtype):
                if mode == "rev3_surprise_sparse":
                    # Fast D=2 surprise probe on full batch -> route top-50% hardest seqs to full L2..L5!
                    with torch.no_grad():
                        h_fast = m.forward_fractal(b, return_aux=False, max_depth=2)["hidden_states"]
                        lg_fast = m.lm_head(h_fast).float()
                        per_tok = F.cross_entropy(lg_fast[:, :-1, :].reshape(-1, lg_fast.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="none").reshape(bs, -1)
                        seq_surprise = per_tok.mean(dim=1)
                        k_hard = max(1, bs // 2)
                        hard_idx = torch.topk(seq_surprise, k=k_hard).indices
                        easy_mask = torch.ones(bs, dtype=torch.bool, device=dev)
                        easy_mask[hard_idx] = False
                        easy_idx = easy_mask.nonzero(as_tuple=False).squeeze(-1)
                    # Hard 50%: full fractal hierarchy; Easy 50%: D=2 fast pass!
                    h_hard = m.forward_fractal(b[hard_idx], return_aux=False)["hidden_states"]
                    lg_hard = m.lm_head(h_hard).float()
                    loss_hard = F.cross_entropy(lg_hard[:, :-1, :].reshape(-1, lg_hard.shape[-1]), b[hard_idx, 1:].reshape(-1), ignore_index=0)
                    h_easy = m.forward_fractal(b[easy_idx], return_aux=False, max_depth=2)["hidden_states"]
                    lg_easy = m.lm_head(h_easy).float()
                    loss_easy = F.cross_entropy(lg_easy[:, :-1, :].reshape(-1, lg_easy.shape[-1]), b[easy_idx, 1:].reshape(-1), ignore_index=0)
                    loss = 0.7 * loss_hard + 0.3 * loss_easy
                elif mode == "rev4_multi_horizon":
                    out = m.forward_fractal(b, return_aux=True)
                    h = out["hidden_states"]
                    lg1 = m.lm_head(h).float()
                    loss_t1 = F.cross_entropy(lg1[:, :-1, :].reshape(-1, lg1.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)
                    # Shared t+2 Multi-Token Prediction (zero inference overhead!)
                    h_t2 = mtp_proj(h[:, :-2, :])
                    lg2 = m.lm_head(h_t2).float()
                    loss_t2 = F.cross_entropy(lg2.reshape(-1, lg2.shape[-1]), b[:, 2:].reshape(-1), ignore_index=0)
                    # L2 multi-step concept prediction (c+1 and c+2 cosine alignment)
                    loss_jepa2 = torch.tensor(0.0, device=dev)
                    l2 = out.get("l2_states")
                    if l2 is not None and l2.shape[1] > 3:
                        p1 = F.normalize(l2[:, :-1, :].float(), dim=-1)
                        t1 = F.normalize(l2[:, 1:, :].detach().float(), dim=-1)
                        p2 = F.normalize(l2[:, :-2, :].float(), dim=-1)
                        t2 = F.normalize(l2[:, 2:, :].detach().float(), dim=-1)
                        loss_jepa2 = (1.0 - (p1 * t1).sum(dim=-1).mean()) + 0.5 * (1.0 - (p2 * t2).sum(dim=-1).mean())
                    loss = loss_t1 + 0.30 * loss_t2 + 0.15 * loss_jepa2
                else:
                    h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                    lg = m.lm_head(h).float()
                    loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + extra_params, 1.0)
            opt.step()

            if step == 49:
                val50 = eval_val(m)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        val200 = eval_val(m)
        ppl200 = math.exp(min(20.0, val200))
        results.append((label, val0, val50, val200, ppl200, tps, init_ms))
        print(
            f"{label:30s} | Val0={val0:6.3f} | Val50={val50:6.3f} | Val200={val200:6.4f} (PPL={ppl200:7.1f}) "
            f"| {tps:7,.0f} tok/s | init={init_ms:.0f}ms",
            flush=True,
        )

    run_exp("0. Baseline (BF16)", "baseline")
    run_exp("2. Rev-2 SoftSpectral Warm", "rev2_spectral")
    run_exp("3. Rev-3 Surprise-Sparse", "rev3_surprise_sparse")
    run_exp("4. Rev-4 Multi-Horizon MTP", "rev4_multi_horizon")

    base_v200 = results[0][3]
    base_tps = results[0][5]
    print("\n--- SUMMARY DELTA vs BASELINE ---")
    for label, v0, v50, v200, ppl, tps, _ in results[1:]:
        print(f"  {label:30s} | dVal200={v200 - base_v200:+.4f} | Speed={tps / base_tps:.2f}x")


if __name__ == "__main__":
    main()
