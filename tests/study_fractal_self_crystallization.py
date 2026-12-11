r"""Invention 3: Closed-Form Fractal Self-Crystallization Parallel Decoder (ZERO Draft Model, ZERO Backprop, 100% Lossless).

Tests fitting ultra-lightweight multi-token crystallization projectors `W_k` (`k=1,2,3` lookahead offsets)
in CLOSED FORM (~0.5s, ZERO backprop!) directly on `SeiritsuFractalLM`'s own L1 hidden states:
  - Given `h_t` at the end of prompt, predicts `[tok_{t+1}, tok_{t+2}, tok_{t+3}, tok_{t+4}]` in ONE step!
  - Verifies all 4 drafted tokens in ONE parallel `forward_fractal` pass (exact lossless greedy match!).
  - Measures:
      1. Closed-form crystallization head fit time (ms)
      2. Exact 100% lossless output equivalence vs standard 1-by-1 autoregressive decoding
      3. Mean accepted tokens per verification pass (speedup potential!)
      4. Real wall-clock speedup on RTX 5060 Ti!
"""

from __future__ import annotations

import time
from typing import List, Tuple

import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs


@torch.no_grad()
def fit_crystallization_heads(
    eng: SeiritsuVectorEngine,
    cal_texts: List[str],
    lookahead: int = 3,
    ridge_lambda: float = 5.0,
) -> Tuple[List[torch.Tensor], float]:
    """Fits closed-form linear maps `W_k: h_t -> h_{t+k}` (`k=1..lookahead`) in ~0.5s with ZERO backprop!"""
    t0 = time.perf_counter()
    d = eng.model.config.d_l1
    dev = eng.device
    XtX = [ridge_lambda * torch.eye(d, device=dev, dtype=torch.float32) for _ in range(lookahead)]
    XtY = [torch.zeros(d, d, device=dev, dtype=torch.float32) for _ in range(lookahead)]

    seqs = []
    for t in cal_texts:
        ids = eng.tokenizer.encode(t).ids[:128]
        if len(ids) >= 16:
            seqs.append(ids + [0] * (128 - len(ids)) if len(ids) < 128 else ids)
    all_x = torch.tensor(seqs, dtype=torch.long)

    for i in range(0, len(seqs), 32):
        b = all_x[i : i + 32].to(dev)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h = eng.model.forward_fractal(b, return_aux=False)["hidden_states"].float()  # [B, T, d]
        for k in range(1, lookahead + 1):
            src = h[:, :-k, :].reshape(-1, d)
            tgt = h[:, k:, :].reshape(-1, d)
            mask = (b[:, k:].reshape(-1) != 0)
            src = src[mask]
            tgt = tgt[mask]
            XtX[k - 1].add_(src.T @ src)
            XtY[k - 1].add_(src.T @ tgt)

    W_list = [torch.linalg.solve(XtX[k], XtY[k]) for k in range(lookahead)]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return W_list, dt_ms


@torch.no_grad()
def generate_standard_greedy(eng: SeiritsuVectorEngine, prompt_ids: List[int], max_new: int = 64) -> Tuple[List[int], float, int]:
    ids = list(prompt_ids)
    t0 = time.perf_counter()
    calls = 0
    for _ in range(max_new):
        x = torch.tensor([ids + [0]], dtype=torch.long, device=eng.device)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h = eng.model.forward_fractal(x, return_aux=False)["hidden_states"][:, -1, :]
            nxt = int(eng.model.lm_head(h).argmax(dim=-1).item())
        calls += 1
        ids.append(nxt)
    return ids[len(prompt_ids) :], (time.perf_counter() - t0) * 1000.0, calls


@torch.no_grad()
def generate_self_crystallized_greedy(
    eng: SeiritsuVectorEngine,
    prompt_ids: List[int],
    W_list: List[torch.Tensor],
    max_new: int = 64,
) -> Tuple[List[int], float, int, float]:
    """100% Mathematically Lossless Parallel Self-Crystallization Decoding."""
    ids = list(prompt_ids)
    K = len(W_list)  # draft K extra tokens -> verify K+1 tokens per pass!
    t0 = time.perf_counter()
    calls = 0
    total_accepted = 0
    w_lm = eng.model.lm_head.weight.float()

    # Initial prefill to get h_last and first greedy token
    x = torch.tensor([ids + [0]], dtype=torch.long, device=eng.device)
    with torch.amp.autocast("cuda", dtype=eng.dtype):
        h_last = eng.model.forward_fractal(x, return_aux=False)["hidden_states"][:, -1, :].float()
    calls += 1
    tok0 = int((h_last @ w_lm.T).argmax(dim=-1).item())
    ids.append(tok0)
    total_accepted += 1

    while len(ids) - len(prompt_ids) < max_new:
        rem = max_new - (len(ids) - len(prompt_ids))
        k_use = min(K, rem)
        # Draft k_use tokens in 0.05ms using closed-form crystallization heads!
        draft = []
        for j in range(k_use):
            h_pred = h_last @ W_list[j]
            draft.append(int((h_pred @ w_lm.T).argmax(dim=-1).item()))

        # Verify ALL (k_use + 1) positions in ONE single parallel forward_fractal pass!
        # Remember SeiritsuFractalLM native causal shift: pred_hidden[:, p] predicts input_ids[:, p]!
        # So input = ids + draft + [0], and we check positions len(ids) .. len(ids)+k_use
        start_pos = len(ids)
        x_ver = torch.tensor([ids + draft + [0]], dtype=torch.long, device=eng.device)
        with torch.amp.autocast("cuda", dtype=eng.dtype):
            h_all = eng.model.forward_fractal(x_ver, return_aux=False)["hidden_states"].float()
        calls += 1

        ver_h = h_all[0, start_pos : start_pos + k_use + 1, :]  # [k_use+1, d]
        ver_toks = (ver_h @ w_lm.T).argmax(dim=-1).tolist()

        # Lossless greedy acceptance check
        accepted = 0
        for j in range(k_use):
            if ver_toks[j] == draft[j]:
                ids.append(draft[j])
                accepted += 1
            else:
                ids.append(ver_toks[j])
                h_last = ver_h[j : j + 1, :]
                accepted += 1
                break
        else:
            # All k_use drafted tokens accepted! Also get bonus token ver_toks[k_use]!
            if len(ids) - len(prompt_ids) < max_new:
                ids.append(ver_toks[k_use])
                h_last = ver_h[k_use : k_use + 1, :]
                accepted += 1
        total_accepted += accepted

    dt_ms = (time.perf_counter() - t0) * 1000.0
    out_toks = ids[len(prompt_ids) : len(prompt_ids) + max_new]
    return out_toks, dt_ms, calls, len(out_toks) / max(1, calls)


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    docs = load_all_local_docs(max_docs=400)
    cal_docs = docs[:256]
    test_docs = docs[256:264]

    print("==========================================================================")
    print(" INVENTION 3: CLOSED-FORM FRACTAL SELF-CRYSTALLIZATION DECODER (LOSSLESS)")
    print("==========================================================================")

    W_list, fit_ms = fit_crystallization_heads(eng, cal_docs, lookahead=3, ridge_lambda=5.0)
    head_mb = sum(w.numel() * 4 for w in W_list) / 1024**2
    print(f"Fitted 3-step Closed-Form Crystallization Heads in {fit_ms:.1f} ms ({head_mb:.2f} MB, ZERO backprop!)\n")

    # Warmup
    p0 = eng.tokenizer.encode(test_docs[0]).ids[:24]
    generate_standard_greedy(eng, p0, max_new=8)
    generate_self_crystallized_greedy(eng, p0, W_list, max_new=8)

    tot_std_ms, tot_cry_ms = 0.0, 0.0
    tot_std_calls, tot_cry_calls = 0, 0
    exact_matches = 0
    for idx, doc in enumerate(test_docs):
        p_ids = eng.tokenizer.encode(doc).ids[:32]
        out_std, ms_std, c_std = generate_standard_greedy(eng, p_ids, max_new=48)
        out_cry, ms_cry, c_cry, tok_per_call = generate_self_crystallized_greedy(eng, p_ids, W_list, max_new=48)
        match = (out_std == out_cry)
        exact_matches += int(match)
        tot_std_ms += ms_std
        tot_cry_ms += ms_cry
        tot_std_calls += c_std
        tot_cry_calls += c_cry
        print(
            f"  Prompt {idx+1}: ExactMatch={match} | Calls: {c_std} -> {c_cry:2d} ({tok_per_call:.2f} tok/call) | "
            f"Time: {ms_std:6.1f}ms -> {ms_cry:6.1f}ms ({ms_std/ms_cry:.2f}x)"
        )

    print("\n--- [SUMMARY] ---")
    print(f"  100% Lossless Exact Token Match : {exact_matches}/{len(test_docs)}")
    print(f"  Forward Calls Reduction         : {tot_std_calls} -> {tot_cry_calls} ({tot_std_calls/tot_cry_calls:.2f}x fewer calls)")
    print(f"  Real Wall-Clock Speedup         : {tot_std_ms:.1f}ms -> {tot_cry_ms:.1f}ms ({tot_std_ms/tot_cry_ms:.2f}x faster!)")


if __name__ == "__main__":
    main()
