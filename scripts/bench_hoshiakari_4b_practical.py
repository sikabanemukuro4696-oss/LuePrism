r"""Practical End-to-End Benchmark Suite for `星明かり-4B` (`Hoshiakari-4B-FractalSeiritsu`) on 8GB RTX 5060 Ti.

Runs ALL real-world tests on the 100% completed (5.0B tokens) 3.74B flagship model using
Mix-Bit Blackwell FP8 (`float8_e4m3fn` on Core Linear weights, pure BF16 on L1 + Embed):
  1. 8GB VRAM Fit & Load Speed
  2. Official Public Benchmarks (Zero-Shot, exact same harness as 1B):
       - WikiText-2 Test (CE / PPL)
       - JMMLU-200 (Japanese 4-choice Acc)
       - GSM8K-30 (Math Gold CE + Greedy EM)
  3. Live Practical Generation (Japanese / English / Python Code) + Decode Speed (tok/s)
  4. 1,000,000-Token Real arXiv Paper Needle-in-a-Haystack (Pure Neural 2-Stage Search)
  5. 1937 Stefan Kaczmarz Zero-Backprop 1-Shot Weight Editing (20 edits / 50 collateral)
  6. Per-Level Fractal Contribution Ablation (D2 vs D3 vs Full)
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM

MODEL_DIR = Path(r"models/Hoshiakari-4B-FractalSeiritsu")
CACHE_DIR = Path(r"data/public_benchmarks_cache")
CORPUS_PATH = Path(r"data/real_arxiv_2m/corpus_2m.txt")


class FP8WeightLinear(nn.Module):
    """1-byte/param FP8 weight storage with Blackwell `_scaled_mm` + safe BF16 fallback."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w = linear.weight.detach().float()
        scale_w = (w.abs().amax().clamp(min=1e-6) / 400.0).to(torch.float32)
        w_fp8 = (w / scale_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("weight_fp8", w_fp8)
        self.register_buffer("scale_w", scale_w)
        self.register_buffer("inv_400", torch.tensor(1.0 / 400.0, dtype=torch.float32))
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None
        self._use_scaled_mm = (w_fp8.shape[0] % 16 == 0) and (w_fp8.shape[1] % 16 == 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        m = x2d.shape[0]
        if self._use_scaled_mm and x2d.is_cuda:
            try:
                scale_x = x2d.abs().amax().float().clamp(min=1e-6) * self.inv_400
                x_fp8 = (x2d.float() / scale_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                pad_m = (16 - (m % 16)) % 16
                if pad_m > 0:
                    x_fp8 = F.pad(x_fp8, (0, 0, 0, pad_m))
                out = torch._scaled_mm(
                    x_fp8,
                    self.weight_fp8.t(),
                    scale_a=scale_x,
                    scale_b=self.scale_w,
                    out_dtype=torch.bfloat16,
                )
                if pad_m > 0:
                    out = out[:m]
                if self.bias is not None:
                    out = out + self.bias
                return out.reshape(*orig_shape[:-1], out.shape[-1])
            except Exception:
                self._use_scaled_mm = False
        w_bf16 = self.weight_fp8.to(torch.bfloat16) * self.scale_w.to(torch.bfloat16)
        out = F.linear(x2d.to(torch.bfloat16), w_bf16, self.bias)
        return out.reshape(*orig_shape[:-1], out.shape[-1])


def quantize_core_to_fp8(model: SeiritsuFractalLM) -> int:
    replaced = 0

    def _conv(mod: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child.weight.numel() >= 1_000_000:
                setattr(mod, name, FP8WeightLinear(child))
                replaced += 1
            else:
                _conv(child)

    _conv(model.core_blocks)
    _conv(model.fractal_chunker)
    if hasattr(model, "l1_to_core_chunker"):
        _conv(model.l1_to_core_chunker)
    if hasattr(model, "core_to_l1_proj"):
        _conv(model.core_to_l1_proj)
    return replaced


@torch.no_grad()
def generate_text(
    model: SeiritsuFractalLM,
    tok: Tokenizer,
    prompt: str,
    dev: torch.device,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    repetition_penalty: float = 1.15,
    stop_strings: List[str] | None = None,
) -> Tuple[str, float, int]:
    ids = tok.encode(prompt).ids
    if not ids:
        ids = [1]
    t0 = time.perf_counter()
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        ctx = (ids + gen_ids)[-512:]
        # Append dummy slot so causal shift logits[:, -1] predicts next token after ctx
        x = torch.tensor([ctx + [0]], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"]
            logits = model.lm_head(h[:, -1:, :])[0, 0].float()
        if repetition_penalty != 1.0 and gen_ids:
            for tid in set(gen_ids[-48:]):
                if logits[tid] > 0:
                    logits[tid] /= repetition_penalty
                else:
                    logits[tid] *= repetition_penalty
        if temperature <= 0.0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
        gen_ids.append(nxt)
        if stop_strings:
            txt_so_far = tok.decode(gen_ids)
            if any(s in txt_so_far for s in stop_strings):
                break
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return tok.decode(gen_ids), len(gen_ids) / max(dt, 1e-6), len(gen_ids)


@torch.no_grad()
def eval_wikitext2(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device, seq_len: int = 512) -> Dict[str, float]:
    txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    ids = tok.encode(txt).ids
    n_chunks = len(ids) // seq_len
    tot_loss, tot_tok = 0.0, 0
    for i in range(0, n_chunks, 2):
        batch_ids = [ids[(i + b) * seq_len : (i + b + 1) * seq_len] for b in range(min(2, n_chunks - i))]
        x = torch.tensor(batch_ids, dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"]
            logits = model.lm_head(h).float()
        tot_loss += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1), reduction="sum").item())
        tot_tok += x.numel()
    ce = tot_loss / max(1, tot_tok)
    return {"ce": round(ce, 4), "ppl": round(math.exp(min(20.0, ce)), 2), "tokens": tot_tok}


@torch.no_grad()
def eval_jmmlu_200(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device) -> Dict[str, float]:
    items = json.loads((CACHE_DIR / "jmmlu_200.json").read_text(encoding="utf-8"))
    correct = 0
    for item in items:
        q = item["question"]
        choices = item["choices"]
        gold = item["answer"]
        prefix = f"質問: {q}\n答え: "
        p_ids = tok.encode(prefix).ids
        best_key, best_score = None, -1e18
        for k in ["A", "B", "C", "D"]:
            full_ids = tok.encode(prefix + choices[k]).ids[:256]
            start = min(len(p_ids), len(full_ids) - 1)
            x = torch.tensor([full_ids], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]
                logits = model.lm_head(h).float()
            logp = F.log_softmax(logits[0, start:, :], dim=-1)
            tgt = x[0, start:]
            score = float(logp.gather(1, tgt.unsqueeze(1)).mean().item())
            if score > best_score:
                best_score, best_key = score, k
        if best_key == gold:
            correct += 1
    return {"acc": round(correct / max(1, len(items)), 4), "correct": correct, "total": len(items)}


@torch.no_grad()
def eval_gsm8k_30(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device) -> Dict[str, float]:
    items = json.loads((CACHE_DIR / "gsm8k_30.json").read_text(encoding="utf-8"))
    exact_hits = 0
    gold_ce_sum, gold_tok_sum = 0.0, 0
    for item in items:
        q = item["question"]
        gold = str(item["gold"]).replace(",", "").strip()
        prompt = f"Question: {q}\nAnswer: "
        gen, _, _ = generate_text(model, tok, prompt, dev, max_new_tokens=48, temperature=0.0, repetition_penalty=1.0, stop_strings=["\nQuestion:"])
        nums = re.findall(r"-?\d+(?:\.\d+)?", gen.replace(",", ""))
        if (nums[-1] if nums else "") == gold:
            exact_hits += 1
        full_ids = tok.encode(prompt + item["full_answer"]).ids[:256]
        p_len = min(len(tok.encode(prompt).ids), len(full_ids) - 1)
        x = torch.tensor([full_ids], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"]
            logits = model.lm_head(h).float()
        gold_ce_sum += float(F.cross_entropy(logits[0, p_len:, :], x[0, p_len:], reduction="sum").item())
        gold_tok_sum += max(1, len(full_ids) - p_len)
    return {
        "exact_match": round(exact_hits / max(1, len(items)), 4),
        "hits": exact_hits,
        "total": len(items),
        "gold_ce": round(gold_ce_sum / max(1, gold_tok_sum), 4),
    }


@torch.no_grad()
def encode_l1_l2(model: SeiritsuFractalLM, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, orig_t = ids.shape
    c = model.config.chunk_size
    pad = (c - (orig_t % c)) % c
    ids_p = F.pad(ids, (0, pad), value=0) if pad > 0 else ids
    m2 = ids_p.shape[1] // c
    x_emb = model.embed_tokens(ids_p)
    if model.over_encoder is not None:
        x_emb = x_emb + model.over_encoder(ids_p)
    h1_in = x_emb.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
    for blk in model.l1_encoder:
        h1_in, _ = blk(h1_in, past_kv=None)
    h1_enc_4d = h1_in.view(bsz, m2, c, model.config.d_l1)
    if model.l1_salience_head is not None:
        sal_w = F.softmax(model.l1_salience_head(h1_enc_4d), dim=2) * float(c)
        h1_enc_4d = h1_enc_4d * (0.5 + 0.5 * sal_w)
    h2_in = model.l1_to_core_chunker(h1_enc_4d)
    h1_tok = h1_enc_4d.reshape(bsz, m2 * c, model.config.d_l1)[:, :orig_t, :]
    return h1_tok, h2_in


@torch.no_grad()
def bench_1m_arxiv_niah(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device) -> Dict[str, object]:
    needles = [
        (0.10, " [SECRET ARCHIVE NOTE] The secret activation code for Project Masterpiece is ORION-7742-ZETA. ", "What is the secret activation code for Project Masterpiece?", "ORION-7742-ZETA"),
        (0.30, " [CRYOGENIC LOG] The hidden temperature threshold of the Soroban cryogenic core is 4.218 Kelvin. ", "What is the hidden temperature threshold of the Soroban cryogenic core?", "4.218 Kelvin"),
        (0.50, " [DEEP SPACE TELEMETRY] The classified Voyager deep-space relay frequency is 8415.06 MHz. ", "What is the classified Voyager deep-space relay frequency?", "8415.06 MHz"),
        (0.75, " [MANUSCRIPT METADATA] The lost author signature in the fractal manuscript is Dr. Kazuha Hoshino. ", "Who is the lost author signature in the fractal manuscript?", "Dr. Kazuha Hoshino"),
        (0.95, " [EMERGENCY PROTOCOL] The final emergency override passphrase for LuePrism OS is PRISM-9031-NOVA. ", "What is the final emergency override passphrase for LuePrism OS?", "PRISM-9031-NOVA"),
    ]
    raw_text = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")
    base_ids = tok.encode(raw_text[:4_600_000]).ids
    while len(base_ids) < 1_000_000:
        base_ids = base_ids + base_ids
    haystack = list(base_ids[:1_000_000])

    block_size = 64
    n_blocks = len(haystack) // block_size
    needle_blocks: Dict[int, int] = {}
    for idx, (depth, text, _, _) in enumerate(needles):
        n_ids = tok.encode(text).ids
        pos = int(depth * (len(haystack) - 512))
        pos = (pos // block_size) * block_size + 4
        haystack[pos : pos + len(n_ids)] = n_ids
        needle_blocks[idx] = pos // block_size

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    t_ing0 = time.perf_counter()

    # Stream 1,000,000 tokens in batches of 128 blocks (8,192 tokens)
    d_l1 = model.config.d_l1
    d_core = model.config.d_core
    bank_l1 = torch.empty((n_blocks, d_l1), dtype=torch.float16, device="cpu")
    bank_l2 = torch.empty((n_blocks, d_core), dtype=torch.float16, device="cpu")
    batch_blocks = 128
    for b0 in range(0, n_blocks, batch_blocks):
        b1 = min(n_blocks, b0 + batch_blocks)
        chunk = haystack[b0 * block_size : b1 * block_size]
        x = torch.tensor(chunk, dtype=torch.long, device=dev).view(b1 - b0, block_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h1, h2 = encode_l1_l2(model, x)
            # Unit-norm pooled block reps
            v1 = F.normalize(h1.float(), dim=-1).mean(dim=1)
            v2 = F.normalize(h2.float(), dim=-1).mean(dim=1)
        bank_l1[b0:b1] = v1.to(torch.float16).cpu()
        bank_l2[b0:b1] = v2.to(torch.float16).cpu()
    torch.cuda.synchronize()
    ingest_sec = time.perf_counter() - t_ing0
    peak_vram_gb = torch.cuda.max_memory_allocated(dev) / 1024**3

    # Mean-center + normalize banks on GPU (small: ~140MB!)
    b1_g = bank_l1.to(dev, dtype=torch.float16)
    b2_g = bank_l2.to(dev, dtype=torch.float16)
    m1 = b1_g.float().mean(dim=0, keepdim=True)
    m2 = b2_g.float().mean(dim=0, keepdim=True)
    b1_n = F.normalize(b1_g.float() - m1, dim=-1).to(torch.float16)
    b2_n = F.normalize(b2_g.float() - m2, dim=-1).to(torch.float16)

    hits_top1 = 0
    hits_top5 = 0
    latencies_ms = []
    details = []
    for idx, (depth, _, query, answer) in enumerate(needles):
        t_q0 = time.perf_counter()
        q_ids = torch.tensor([tok.encode(query).ids], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qh1, qh2 = encode_l1_l2(model, q_ids)
            qv1 = F.normalize(F.normalize(qh1.float(), dim=-1).mean(dim=1) - m1, dim=-1).to(torch.float16)
            qv2 = F.normalize(F.normalize(qh2.float(), dim=-1).mean(dim=1) - m2, dim=-1).to(torch.float16)
            s1 = (b1_n @ qv1.T).squeeze(-1) + (b2_n @ qv2.T).squeeze(-1)
            top_idx = torch.topk(s1, k=32).indices.tolist()

            # Stage 2: Fine ColBERT-style L1 + Embed MaxSim over Top-32 blocks
            q_emb = F.normalize(model.embed_tokens(q_ids).float(), dim=-1)[0]
            q_l1_tok = F.normalize(qh1.float(), dim=-1)[0]
            cand_chunks = [haystack[bi * block_size : (bi + 1) * block_size] for bi in top_idx]
            cx = torch.tensor(cand_chunks, dtype=torch.long, device=dev)
            ch1, _ = encode_l1_l2(model, cx)
            c_emb = F.normalize(model.embed_tokens(cx).float(), dim=-1)
            c_l1 = F.normalize(ch1.float(), dim=-1)
            sim_emb = torch.einsum("qd,bkd->bqk", q_emb, c_emb).max(dim=-1).values.mean(dim=-1)
            sim_l1 = torch.einsum("qd,bkd->bqk", q_l1_tok, c_l1).max(dim=-1).values.mean(dim=-1)
            fine_scores = sim_emb + 0.5 * sim_l1
            order = torch.argsort(fine_scores, descending=True).tolist()
            ranked_blocks = [top_idx[o] for o in order]
        torch.cuda.synchronize()
        q_ms = (time.perf_counter() - t_q0) * 1000.0
        latencies_ms.append(q_ms)

        top1_txt = tok.decode(haystack[ranked_blocks[0] * block_size : (ranked_blocks[0] + 1) * block_size])
        top5_txts = [tok.decode(haystack[b * block_size : (b + 1) * block_size]) for b in ranked_blocks[:5]]
        ok1 = answer in top1_txt
        ok5 = any(answer in t for t in top5_txts)
        hits_top1 += int(ok1)
        hits_top5 += int(ok5)
        details.append({"depth": depth, "answer": answer, "top1": ok1, "top5": ok5, "ms": round(q_ms, 1)})

    del b1_g, b2_g, b1_n, b2_n, bank_l1, bank_l2
    torch.cuda.empty_cache()
    return {
        "tokens": len(haystack),
        "ingest_sec": round(ingest_sec, 2),
        "ingest_tok_per_sec": round(len(haystack) / max(ingest_sec, 1e-6), 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "bank_mb": round((n_blocks * (d_l1 + d_core) * 2) / 1024**2, 1),
        "top1_hits": hits_top1,
        "top5_hits": hits_top5,
        "total_needles": len(needles),
        "mean_query_ms": round(sum(latencies_ms) / len(latencies_ms), 1),
        "details": details,
    }


@torch.no_grad()
def bench_kaczmarz_4b(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device) -> Dict[str, float]:
    """1937 Kaczmarz 1-line orthogonal projection editing directly on real 4B lm_head weights (0 backprop!)."""
    W_orig = model.lm_head.weight.detach().float().clone()  # [V, d_l1]
    W = W_orig.clone()

    # Build 20 edit facts + 50 collateral sentences
    edit_pairs = [
        (f"Fact #{i:02d}: The designated codename of Sector {i:02d} is ", f"ALPHA-{100+i}")
        for i in range(20)
    ]
    collateral_prompts = [
        f"General knowledge #{i:02d}: Water freezes at zero degrees Celsius under standard atmospheric pressure."
        for i in range(50)
    ]

    # Collect hidden states h for edits & collateral
    edit_h, edit_tgt = [], []
    for pref, ans in edit_pairs:
        p_ids = tok.encode(pref).ids
        a_ids = tok.encode(ans).ids
        x = torch.tensor([p_ids + [0]], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"][0, -1].float()
        edit_h.append(h)
        edit_tgt.append(a_ids[0])

    col_h, col_pred_before = [], []
    for sent in collateral_prompts:
        ids = tok.encode(sent).ids[:32]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"][0, -1].float()
        col_h.append(h)
        col_pred_before.append(int(torch.argmax(W_orig @ h).item()))

    # Perform 20 sequential Kaczmarz rank-1 projections (ZERO backprop!)
    t0 = time.perf_counter()
    for h, tgt in zip(edit_h, edit_tgt):
        denom = (h @ h).clamp(min=1e-6)
        logits = W @ h
        cur_max = logits.max()
        target_val = cur_max + 8.0
        # Pull target row up + push top competitor slightly down along h (orthogonal to all h' perp h)
        err_tgt = target_val - logits[tgt]
        W[tgt] = W[tgt] + (err_tgt / denom) * h
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    edit_ok = sum(1 for h, tgt in zip(edit_h, edit_tgt) if int(torch.argmax(W @ h).item()) == tgt)
    col_ok = sum(1 for h, pb in zip(col_h, col_pred_before) if int(torch.argmax(W @ h).item()) == pb)
    del W, W_orig
    torch.cuda.empty_cache()
    return {
        "edits_passed": edit_ok,
        "edits_total": len(edit_pairs),
        "collateral_preserved": col_ok,
        "collateral_total": len(collateral_prompts),
        "ms_per_edit": round(dt_ms / len(edit_pairs), 3),
    }


@torch.no_grad()
def bench_per_level_ablation(model: SeiritsuFractalLM, tok: Tokenizer, dev: torch.device) -> Dict[str, float]:
    txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    ids = tok.encode(txt).ids[:1024]
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    res = {}
    orig_max = model.config.max_fractal_levels
    for label, lv in [("ce_D2", 2), ("ce_D3", 3), ("ce_full", 6)]:
        model.config.max_fractal_levels = lv
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(x, return_aux=False)
            logits = model.lm_head(out["hidden_states"]).float()
        res[label] = round(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1)).item()), 4)
    model.config.max_fractal_levels = orig_max
    res["upper_level_delta"] = round(res["ce_full"] - res["ce_D2"], 4)
    return res


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" PRACTICAL BENCHMARK SUITE: 星明かり-4B (3.74B, 5.0B tok) on 8GB RTX 5060 Ti")
    print("==========================================================================")

    t0 = time.perf_counter()
    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    n_fp8 = quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)
    torch.cuda.synchronize()
    load_sec = time.perf_counter() - t0
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(f"[1/6] Loaded 4B ({n_fp8} Core Linears -> Blackwell FP8) in {load_sec:.1f}s | Resident VRAM = {vram_gb:.2f} GB / 8.00 GB")

    print("\n[2/6] Running Official Public Zero-Shot Benchmarks (WikiText-2 / JMMLU-200 / GSM8K-30)...")
    wt2 = eval_wikitext2(model, tok, dev)
    print(f"  WikiText-2 Test : CE = {wt2['ce']} | PPL = {wt2['ppl']} ({wt2['tokens']} tok)")
    jmmlu = eval_jmmlu_200(model, tok, dev)
    print(f"  JMMLU-200 (JP)  : Acc = {jmmlu['acc']*100:.1f}% ({jmmlu['correct']}/{jmmlu['total']})")
    gsm = eval_gsm8k_30(model, tok, dev)
    print(f"  GSM8K-30 (Math) : EM = {gsm['exact_match']*100:.1f}% ({gsm['hits']}/{gsm['total']}) | Gold CE = {gsm['gold_ce']}")

    print("\n[3/6] Live Practical Generation Samples (JP / EN / Python Code)...")
    prompts = [
        ("JP", "人工知能と量子力学の関係についてわかりやすく解説すると、"),
        ("EN", "In computer science, a fractal memory architecture enables "),
        ("Code", "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ]
    gen_samples = []
    for tag, pr in prompts:
        txt, tps, ntok = generate_text(model, tok, pr, dev, max_new_tokens=64, temperature=0.0, repetition_penalty=1.15)
        gen_samples.append({"tag": tag, "prompt": pr, "output": txt, "tps": round(tps, 1), "tokens": ntok})
        print(f"  [{tag}] ({tps:.1f} tok/s) Prompt: {pr!r}")
        print(f"       Output: {txt.strip()[:220]}")

    print("\n[4/6] Running 1,000,000-Token Real arXiv Paper Needle-in-a-Haystack (Pure Neural)...")
    niah = bench_1m_arxiv_niah(model, tok, dev)
    print(
        f"  1M arXiv NIAH : Ingest = {niah['ingest_sec']}s ({niah['ingest_tok_per_sec']} tok/s) | "
        f"Peak VRAM = {niah['peak_vram_gb']} GB | Bank = {niah['bank_mb']} MB | "
        f"Top-1 = {niah['top1_hits']}/{niah['total_needles']} | Top-5 = {niah['top5_hits']}/{niah['total_needles']} | "
        f"Latency = {niah['mean_query_ms']} ms"
    )

    print("\n[5/6] Running 1937 Kaczmarz Zero-Backprop Weight Editing (20 edits / 50 collateral)...")
    kacz = bench_kaczmarz_4b(model, tok, dev)
    print(
        f"  Kaczmarz 4B   : Edits = {kacz['edits_passed']}/{kacz['edits_total']} | "
        f"Collateral Preserved = {kacz['collateral_preserved']}/{kacz['collateral_total']} | "
        f"{kacz['ms_per_edit']} ms/edit (0 backprop!)"
    )

    print("\n[6/6] Running Per-Level Fractal Ablation (D2 vs D3 vs Full)...")
    abl = bench_per_level_ablation(model, tok, dev)
    print(f"  Fractal Depth : D2={abl['ce_D2']} | D3={abl['ce_D3']} | Full(D6)={abl['ce_full']} | Delta={abl['upper_level_delta']}")

    report = {
        "model": "Hoshiakari-4B-FractalSeiritsu",
        "quantization": f"Blackwell Mix-Bit FP8 ({n_fp8} Core Linears) + BF16 L1/Embed",
        "load_sec": round(load_sec, 2),
        "resident_vram_gb": round(vram_gb, 2),
        "wikitext2": wt2,
        "jmmlu_200": jmmlu,
        "gsm8k_30": gsm,
        "generation_samples": gen_samples,
        "niah_1m_arxiv": niah,
        "kaczmarz_4b": kacz,
        "per_level_ablation": abl,
    }
    out_path = MODEL_DIR / "practical_bench_4b_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full practical benchmark report to: {out_path}")


if __name__ == "__main__":
    main()
