"""Prototype Test v2: Direct Fractal Core-Entry Context Vector Algebra (Zero L1 Text Re-Read!)
on `SeiritsuFractalLM` (RTX 5060 Ti).

Fixes v1 (which naively added a vector at the output `l1_meta` after DeltaNet/NoPE had already run).
Instead, v2 injects pre-compressed L2 (1/4 len) or L3 (1/16 len!) fractal core vectors DIRECTLY
as prefix tokens into `core_blocks` (DeltaNet + Bounded-Window NoPE) — skipping 100% of L1 token
re-encoding while allowing full interaction inside the fractal pyramid!

Compares on 48 held-out JP+EN+Code validation documents `[Doc A (32) | Doc B (32) | Target (64)]`:
  0. No-Context Baseline         : Target only (64 tok)
  1. Full-Text Re-Read (RAG)     : Full `[Doc A + Doc B + Target]` (128 tok, 2.0x L1+Core)
  2. Wrong Compressed Prefix     : Unrelated document's L2 vectors injected (Sanity Check!)
  3. L2 Prefix `[C_A, C_B]`      : ZERO L1 text re-read! Direct pre-compressed L2 core prefix
  4. L3 Super-Compressed (1/16!) : ZERO L1 text re-read! Only 4 L3 vectors replace 64 tokens!
  5. ALGEBRA `0.5*(C_A + C_B)`   : ZERO L1 text re-read + 2x shorter! Linear addition of A & B!
  6. ALGEBRA `C_A` only (No B)   : Removes B from `[C_A, C_B]` to verify selective retention!
"""

from __future__ import annotations

import math
import time
from typing import List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from tests.study_frontier_novelties import (
    TOKENIZER_PATH,
    load_real_batches,
    make_mini_config,
    set_seed,
    train_model,
)


@torch.no_grad()
def compress_doc_to_core_vectors(
    model: SeiritsuFractalLM,
    doc_ids: torch.Tensor,
    dtype: torch.dtype,
    level: str = "L2",
) -> torch.Tensor:
    """Pre-compresses a document ONCE into L2 (1/4 length) or L3 (1/16 length!) core vectors."""
    bsz, orig_t = doc_ids.shape
    c = model.config.chunk_size
    pad = (c - (orig_t % c)) % c
    ids = F.pad(doc_ids, (0, pad), value=0) if pad > 0 else doc_ids
    m2 = ids.shape[1] // c

    with torch.amp.autocast("cuda", dtype=dtype):
        x_emb = model.embed_tokens(ids)
        if model.over_encoder is not None:
            x_emb = x_emb + model.over_encoder(ids)
        h1_in = x_emb.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in model.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h2 = model.l1_to_core_chunker(h1_in.view(bsz, m2, c, model.config.d_l1))  # [B, T/4, d_core]
        if level == "L2":
            return h2
        # Further 4x compression to L3 (1/16 of original token length!)
        p = (c - (h2.shape[1] % c)) % c
        h2p = F.pad(h2, (0, 0, 0, p)) if p > 0 else h2
        h3 = model.fractal_chunker(h2p.view(bsz, h2p.shape[1] // c, c, model.config.d_core))  # [B, T/16, d_core]
        return h3


@torch.no_grad()
def decode_target_with_core_prefix(
    model: SeiritsuFractalLM,
    target_ids: torch.Tensor,
    core_prefix: torch.Tensor | None,
    dtype: torch.dtype,
) -> float:
    """Runs L1 ONLY on `target_ids`, then prepends `core_prefix` directly into the Fractal Core!"""
    bsz, orig_t = target_ids.shape
    c = model.config.chunk_size
    pad = (c - (orig_t % c)) % c
    ids = F.pad(target_ids, (0, pad), value=0) if pad > 0 else target_ids
    t_pad = ids.shape[1]
    m2_tgt = t_pad // c

    with torch.amp.autocast("cuda", dtype=dtype):
        # 1. L1 encoding ONLY for target (0 context tokens read by L1!)
        x_emb = model.embed_tokens(ids)
        if model.over_encoder is not None:
            x_emb = x_emb + model.over_encoder(ids)
        h1_in = x_emb.view(bsz * m2_tgt, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in model.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h2_tgt = model.l1_to_core_chunker(h1_in.view(bsz, m2_tgt, c, model.config.d_l1))  # [B, m2_tgt, d_core]

        # 2. Prepend compressed core prefix directly into Fractal Core (DeltaNet + NoPE!)
        if core_prefix is not None:
            p_len = core_prefix.shape[1]
            h2_full = torch.cat([core_prefix.to(h2_tgt.dtype), h2_tgt], dim=1)
        else:
            p_len = 0
            h2_full = h2_tgt
        m2_full = h2_full.shape[1]

        # 3. Full Fractal Climb on [core_prefix, h2_tgt]
        fractal_levels: List[torch.Tensor] = []
        cur = h2_full
        for lv in range(1, model.config.max_fractal_levels):
            h_lv = cur + model.level_embed.weight[lv].view(1, 1, model.config.d_core)
            h_lv = model._run_core_at_level(h_lv, lv)
            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == model.config.max_fractal_levels - 1:
                break
            h_up_src = model._apply_predictive_coding(h_lv, lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = model.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, model.config.d_core))

        # 4. Law 3 Broadcast -> slice ONLY the target region `[p_len : p_len + m2_tgt]`!
        n_lv = len(fractal_levels)
        l1_meta_full = torch.zeros(bsz, m2_full, model.config.d_l1, device=ids.device, dtype=x_emb.dtype)
        scale = 1.0 / math.sqrt(float(max(1, n_lv)))
        for idx, h_lv in enumerate(fractal_levels):
            lv_num = idx + 1
            msg = model.core_to_l1_converter(h_lv)
            bos = model.level_bos[lv_num].expand(bsz, 1, model.config.d_l1)
            msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
            msg_expanded = msg_shifted.repeat_interleave(c ** idx, dim=1)[:, :m2_full, :]
            l1_meta_full = l1_meta_full + (model.down_gate[lv_num].view(1, 1, -1) * scale) * msg_expanded

        l1_meta_tgt = l1_meta_full[:, p_len : p_len + m2_tgt, :]

        # 5. L1 Decoder ONLY for target!
        dec_in = torch.cat([l1_meta_tgt.unsqueeze(2), x_emb.view(bsz, m2_tgt, c, model.config.d_l1)], dim=2)
        dec_in = dec_in.view(bsz * m2_tgt, c + 1, model.config.d_l1) + model.l1_chunk_pos[:, 0, : c + 1, :]
        for blk in model.l1_decoder:
            dec_in, _ = blk(dec_in, past_kv=None)
        h_out = model.l1_final_norm(
            dec_in.view(bsz, m2_tgt, c + 1, model.config.d_l1)[:, :, :c, :].reshape(bsz, t_pad, model.config.d_l1)
        )[:, :orig_t, :]
        # NOTE: SeiritsuFractalLM's `pred_hidden[:, t]` ALREADY predicts `target_ids[:, t]` (strictly causal!)
        logits = model.lm_head(h_out).float()
        return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1)).item())


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" FRACTAL CORE-ENTRY VECTOR ALGEBRA v2 (ZERO L1 RE-READ!) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_real_batches(tok, seq_len=128, n_train=600, n_val=48, device=dev)
    cfg = make_mini_config(tok.get_vocab_size())

    set_seed(42)
    model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    # Train with SeiritsuFractalLM's TRUE native objective (no double-shift! `pred_hidden[:, t]` -> `batch[:, t]`)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)
    model.train()
    t_tr0 = time.perf_counter()
    for step in range(220):
        idx = [(step * 8 + b) % len(train_chunks) for b in range(8)]
        batch = torch.stack([train_chunks[i] for i in idx], dim=0)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model.forward_fractal(batch, return_aux=True)
            logits = model.lm_head(out["hidden_states"])
            loss = (
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1))
                + 0.2 * out["jepa_loss"]
                + 0.1 * out["rec_loss"]
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    sec = time.perf_counter() - t_tr0
    tps = (220 * 8 * 128) / max(1e-6, sec)
    print(f"Trained mini SeiritsuFractalLM (TRUE native causal shift!) for 220 steps in {sec:.1f}s ({tps:,.0f} tok/s)\n")

    model.eval()
    val_batch = torch.stack(val_chunks, dim=0)  # [48, 128]
    doc_a = val_batch[:, :32]
    doc_b = val_batch[:, 32:64]
    doc_ab = val_batch[:, :64]
    target = val_batch[:, 64:]

    # Pre-compress once!
    c_a_l2 = compress_doc_to_core_vectors(model, doc_a, dtype, level="L2")     # [48, 8, 384]
    c_b_l2 = compress_doc_to_core_vectors(model, doc_b, dtype, level="L2")     # [48, 8, 384]
    c_ab_l2 = torch.cat([c_a_l2, c_b_l2], dim=1)                               # [48, 16, 384]
    c_ab_l3 = compress_doc_to_core_vectors(model, doc_ab, dtype, level="L3")   # [48, 4, 384] (1/16 len!)
    c_wrong_l2 = torch.roll(c_ab_l2, shifts=7, dims=0)

    # Vector Algebra: direct addition (half length!)
    t0 = time.perf_counter()
    c_add_l2 = 0.5 * (c_a_l2 + c_b_l2)  # [48, 8, 384]
    alg_ms = (time.perf_counter() - t0) * 1000.0

    # 0. No-Context
    ce_none = decode_target_with_core_prefix(model, target, None, dtype)

    # 1. Full-Text Re-Read (Traditional RAG)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        h_full = model.forward_fractal(val_batch, return_aux=False)["hidden_states"]
        logits_full = model.lm_head(h_full[:, 64:, :]).float()
        ce_full = float(F.cross_entropy(logits_full.reshape(-1, logits_full.shape[-1]), target.reshape(-1)).item())

    ce_wrong = decode_target_with_core_prefix(model, target, c_wrong_l2, dtype)
    ce_l2_ab = decode_target_with_core_prefix(model, target, c_ab_l2, dtype)
    ce_l3_ab = decode_target_with_core_prefix(model, target, c_ab_l3, dtype)
    ce_l2_add = decode_target_with_core_prefix(model, target, c_add_l2, dtype)
    ce_l2_a_only = decode_target_with_core_prefix(model, target, c_a_l2, dtype)
    ce_l2_b_only = decode_target_with_core_prefix(model, target, c_b_l2, dtype)

    gap_full = ce_none - ce_full
    def pct(ce_val: float) -> float:
        return 100.0 * (ce_none - ce_val) / max(1e-6, gap_full)

    print(f"Vector Algebra Add Time (48 docs) = {alg_ms:.3f} ms | L3 Super-Vector = 4 slots (1/16 of 64 tokens!)\n")
    print(f"[0. No-Context (Target only)           ] CE = {ce_none:.4f} (+0.0000 |   0.0% of Full-RAG)")
    print(f"[1. Full-Text Re-Read (RAG, 128 tok)   ] CE = {ce_full:.4f} ({ce_full - ce_none:+.4f} | 100.0% Reference)")
    print(f"[2. Wrong Doc Prefix (Sanity Check)    ] CE = {ce_wrong:.4f} ({ce_wrong - ce_none:+.4f} | {pct(ce_wrong):5.1f}%)")
    print(f"[3. ZERO L1 Re-Read: L2 [C_A, C_B]     ] CE = {ce_l2_ab:.4f} ({ce_l2_ab - ce_none:+.4f} | {pct(ce_l2_ab):5.1f}% of Full-RAG!)")
    print(f"[4. ZERO L1 Re-Read: L3 (1/16 len!)    ] CE = {ce_l3_ab:.4f} ({ce_l3_ab - ce_none:+.4f} | {pct(ce_l3_ab):5.1f}% of Full-RAG!)")
    print(f"[5. ALGEBRA: 0.5*(C_A + C_B) (1/8 len) ] CE = {ce_l2_add:.4f} ({ce_l2_add - ce_none:+.4f} | {pct(ce_l2_add):5.1f}% of Full-RAG!)")
    print(f"[6. Only C_A (Removed B)               ] CE = {ce_l2_a_only:.4f} ({ce_l2_a_only - ce_none:+.4f} | {pct(ce_l2_a_only):5.1f}%)")
    print(f"[7. Only C_B (Recent half)             ] CE = {ce_l2_b_only:.4f} ({ce_l2_b_only - ce_none:+.4f} | {pct(ce_l2_b_only):5.1f}%)")
    print("==========================================================================")


if __name__ == "__main__":
    main()
