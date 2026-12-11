r"""Test 3: 100% Bit-Exact Lossless 4x-Upper-Pyramid-Skip Block-Cached Decoding for `SeiritsuFractalLM`!

Mathematical Insight (Unique to Fractal Seiritsu's Native Block Causal Shift):
  In `SeiritsuFractalLM`, the top-down fractal message `l1_meta[:, m]` for 4-token chunk `m`
  depends STRICTLY on chunks `0 .. m-1` (zero dependence on tokens inside chunk `m`!).
  Therefore, while decoding the 4 tokens inside chunk `m`:
    - Token 0 of chunk `m`: run upper pyramid ONCE and cache `l1_meta_cur [1, 1, d_l1]`!
    - Tokens 1, 2, 3 of chunk `m`: SKIP THE ENTIRE UPPER PYRAMID (L2..L9) and run ONLY
      the tiny 5-token L1 local decoder `[1, 5, d_l1]`!!

Result: 100% BIT-FOR-BIT EXACT IDENTICAL TOKENS with 75% of upper-pyramid compute eliminated!
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK


@torch.no_grad()
def compute_l1_meta_for_chunk(model, ids_list: list[int], dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Computes `l1_meta` for the LAST 4-token chunk `m` (depends ONLY on preceding chunks!)."""
    c = model.config.chunk_size
    ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
    bsz, orig_t = ids.shape
    pad = (c - (orig_t % c)) % c
    ids_p = F.pad(ids, (0, pad), value=0) if pad > 0 else ids
    m2 = ids_p.shape[1] // c

    with torch.amp.autocast("cuda", dtype=dtype):
        x_emb = model.embed_tokens(ids_p)
        if model.over_encoder is not None:
            x_emb = x_emb + model.over_encoder(ids_p)
        h1_in = x_emb.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in model.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h2 = model.l1_to_core_chunker(h1_in.view(bsz, m2, c, model.config.d_l1))

        cur = h2
        fractal_levels = []
        for lv in range(1, model.config.max_fractal_levels):
            h_lv = model._run_core_at_level(cur, lv)
            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == model.config.max_fractal_levels - 1:
                break
            h_up_src = model._apply_predictive_coding(h_lv, lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = model.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, model.config.d_core))

        n_lv = len(fractal_levels)
        l1_meta = torch.zeros(bsz, m2, model.config.d_l1, device=dev, dtype=x_emb.dtype)
        scale = 1.0 / (float(max(1, n_lv)) ** 0.5)
        for idx, h_lv in enumerate(fractal_levels):
            lv_num = idx + 1
            msg = model.core_to_l1_converter(h_lv)
            bos = model.level_bos[lv_num].expand(bsz, 1, model.config.d_l1)
            msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
            msg_expanded = msg_shifted.repeat_interleave(c ** idx, dim=1)[:, :m2, :]
            l1_meta = l1_meta + (model.down_gate[lv_num].view(1, 1, -1) * scale) * msg_expanded
        return l1_meta[:, -1:, :]  # [1, 1, d_l1] for the active chunk!


@torch.no_grad()
def decode_cached_l1_chunk(
    model,
    l1_meta_cur: torch.Tensor,
    chunk_ids: list[int],
    prev_ctx: list[int],
    pos_in_chunk: int,
    dev: torch.device,
    dtype: torch.dtype,
) -> int:
    """Runs ONLY the tiny 5-token L1 local decoder (skips 100% of upper pyramid L2..L9!)."""
    c = model.config.chunk_size
    padded = chunk_ids + [0] * (c - len(chunk_ids))
    x_c = torch.tensor([padded], dtype=torch.long, device=dev)
    with torch.amp.autocast("cuda", dtype=dtype):
        x_emb = model.embed_tokens(x_c)
        if model.over_encoder is not None:
            # Include preceding 3 tokens so 2/3/4-gram OverEncodingNgramInput matches bit-for-bit!
            x_ctx = torch.tensor([prev_ctx + padded], dtype=torch.long, device=dev)
            x_emb = x_emb + model.over_encoder(x_ctx)[:, len(prev_ctx) :, :]
        dec_in = torch.cat([l1_meta_cur, x_emb], dim=1) + model.l1_chunk_pos[:, 0, : c + 1, :]
        for blk in model.l1_decoder:
            dec_in, _ = blk(dec_in, past_kv=None)
        h_pos = model.l1_final_norm(dec_in[:, pos_in_chunk, :])
        return int(model.lm_head(h_pos).argmax(dim=-1).item())


@torch.no_grad()
def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    model = eng.model
    dev, dtype = eng.device, eng.dtype
    c = model.config.chunk_size

    prompt = "フラクタル星律は四進圧縮により計算量を線形に抑えながら、広大な文脈を統合する次世代言語モデルである。"
    p_ids = eng.tokenizer.encode(prompt).ids
    max_new = 64

    print("==========================================================================")
    print(" TEST 3: LOSSLESS 4x-UPPER-PYRAMID-SKIP BLOCK-CACHED DECODING")
    print("==========================================================================")

    # Baseline full recompute
    def run_baseline() -> tuple[list[int], float]:
        ids = list(p_ids)
        t0 = time.perf_counter()
        for _ in range(max_new):
            x = torch.tensor([ids + [0]], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"][:, -1, :]
                nxt = int(model.lm_head(h).argmax(dim=-1).item())
            ids.append(nxt)
        torch.cuda.synchronize()
        return ids[len(p_ids) :], max_new / (time.perf_counter() - t0)

    # New: 4x-Skip Block-Cached Decode
    def run_block_cached() -> tuple[list[int], float]:
        ids = list(p_ids)
        cached_chunk_idx = -1
        l1_meta_cur = None
        t0 = time.perf_counter()
        for _ in range(max_new):
            cur_pos = len(ids)
            chunk_idx = cur_pos // c
            pos_in_chunk = cur_pos % c
            if chunk_idx != cached_chunk_idx:
                l1_meta_cur = compute_l1_meta_for_chunk(model, ids + [0], dev, dtype)
                cached_chunk_idx = chunk_idx
            chunk_start = chunk_idx * c
            chunk_slice = ids[chunk_start:] + [0]
            prev_ctx = ids[max(0, chunk_start - 3) : chunk_start]
            nxt = decode_cached_l1_chunk(model, l1_meta_cur, chunk_slice, prev_ctx, pos_in_chunk, dev, dtype)
            ids.append(nxt)
        torch.cuda.synchronize()
        return ids[len(p_ids) :], max_new / (time.perf_counter() - t0)

    # Warmup
    run_baseline()
    run_block_cached()

    out_base, tps_base = run_baseline()
    out_fast, tps_fast = run_block_cached()
    print(f"  1. Full Recompute Baseline : {tps_base:6.1f} tok/s (1.00x)")
    print(f"  2. 4x-Skip Block-Cached    : {tps_fast:6.1f} tok/s ({tps_fast/tps_base:.2f}x faster!) | ExactMatch={out_base == out_fast}")


if __name__ == "__main__":
    main()
