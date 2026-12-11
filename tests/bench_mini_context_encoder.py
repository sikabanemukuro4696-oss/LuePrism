"""Controlled Head-to-Head Verification:
`ContextChunker` (Linear 4*D->D) vs `MiniContextEncoderChunker` (Bidirectional Attention + Salience Pooling).

Tests on RTX 5060 Ti:
  1. Parameter count & raw 65,536-token chunking speed (`D=1536`, `C=4`).
  2. Exact FP32 `HierGen == RecGen` parity (`32/32` exact token match, `cos=1.0`).
  3. Controlled 80-step bridge training on real `Qwen2.5-1.5B-Instruct` + `tsukiakari_photon_cot_sft_v1.jsonl`:
     compares Val CE/PPL, `meta_delta_shuffle`, `rec_loss`, and learned salience entropy!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from lueprism.models.tomoshibi_hierarchical import (
    ContextChunker,
    MiniContextEncoderChunker,
    Tomoshibi3LevelPHOTON,
)


def test_speed_and_params() -> None:
    print("=== Test 1: Parameter Count & Raw 65,536-Token Chunking Speed (D=1536, C=4) ===")
    dev = torch.device("cuda")
    lin = ContextChunker(1536, chunk_size=4, dtype=torch.bfloat16, device=dev).eval()
    enc = MiniContextEncoderChunker(1536, chunk_size=4, enc_dim=512, num_heads=8, dtype=torch.bfloat16, device=dev).eval()

    p_lin = sum(p.numel() for p in lin.parameters())
    p_enc = sum(p.numel() for p in enc.parameters())
    x = torch.randn(1, 16384, 4, 1536, device=dev, dtype=torch.bfloat16)  # 65,536 tokens!

    with torch.inference_mode():
        # Warmup
        _ = lin(x)
        _ = enc(x)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(10):
            _ = lin(x)
        torch.cuda.synchronize()
        lin_ms = (time.perf_counter() - t0) * 100.0

        t0 = time.perf_counter()
        for _ in range(10):
            _ = enc(x)
        torch.cuda.synchronize()
        enc_ms = (time.perf_counter() - t0) * 100.0

    print(f"  LinearChunker:             {p_lin/1e6:5.2f}M params | 64K tokens in {lin_ms:6.2f} ms")
    print(f"  MiniContextEncoderChunker: {p_enc/1e6:5.2f}M params ({p_enc/p_lin*100:.1f}% of Linear!) | 64K tokens in {enc_ms:6.2f} ms")
    assert p_enc < p_lin, "Bottleneck d_enc=512 ContextEncoder should have FEWER params than 4*D->D Linear!"
    print("PASS: Test 1\n")


def test_fp32_parity() -> None:
    print("=== Test 2: Exact FP32 HierGen == RecGen Parity with MiniContextEncoderChunker ===")
    dev = torch.device("cuda")
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    cfg.num_hidden_layers = 10
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    base = AutoModelForCausalLM.from_config(cfg).to(dev, dtype=torch.float32)
    m = Tomoshibi3LevelPHOTON(
        base, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0, l2_layers=6, l1_layers=2, l0_layers=2, chunker_type="context_encoder"
    ).eval()
    ids = torch.randint(10, 500, (1, 64), device=dev)
    parity = m.verify_hiergen_recgen_parity(ids, max_new_tokens=32)
    print(f"  FP32 Parity: {parity}")
    assert parity["exact_token_match"] and parity["max_abs_logit_diff"] < 1e-4
    print("PASS: Test 2\n")


def _run_controlled_train(chunker_type: str, train_batches: list, val_batches: list, steps: int = 80) -> dict:
    dev = torch.device("cuda")
    torch.manual_seed(42)
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16, local_files_only=True)
    model = Tomoshibi3LevelPHOTON(
        base, c1=4, c2=4, r2=4, r1=4, p1=0, p0=0, chunker_type=chunker_type
    ).to(dev, dtype=torch.bfloat16)
    model.calibrate_bridge_scales(val_batches[0])
    model.freeze_backbone()
    model.enable_gradient_checkpointing(False)

    opt = torch.optim.AdamW(model.bridge_parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    model.train()
    t0 = time.perf_counter()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = train_batches[step % len(train_batches)]
        out = model.compute_loss(batch, ce_weight=1.0, kd_weight=0.0, rec_weight=0.2, div_weight=0.3)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.bridge_parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    model.eval()
    if chunker_type == "context_encoder":
        model.chunker_1.record_salience = True
    val_ces, d_zeros, d_shufs, recs = [], [], [], []
    sal_std = 0.0
    with torch.inference_mode():
        for vb in val_batches:
            diag = model.diagnose_hierarchy_utilization(vb)
            val_ces.append(diag["ce_normal"])
            d_zeros.append(diag["delta_zero"])
            d_shufs.append(diag["delta_shuffle"])
            o = model.compute_loss(vb, ce_weight=1.0, kd_weight=0.0, rec_weight=0.2, div_weight=0.3)
            recs.append(float(o["rec_loss"].item()))
            if chunker_type == "context_encoder" and model.chunker_1.last_salience is not None:
                sal_std = float(model.chunker_1.last_salience.float().std().item())

    avg_ce = sum(val_ces) / len(val_ces)
    res = {
        "chunker_type": chunker_type,
        "bridge_params_M": round(sum(p.numel() for p in model.bridge_parameters()) / 1e6, 2),
        "val_ce": round(avg_ce, 4),
        "val_ppl": round(math.exp(min(20.0, avg_ce)), 2),
        "meta_delta_zero": round(sum(d_zeros) / len(d_zeros), 4),
        "meta_delta_shuffle": round(sum(d_shufs) / len(d_shufs), 4),
        "rec_loss": round(sum(recs) / len(recs), 4),
        "train_sec": round(dt, 2),
        "salience_std": round(sal_std, 4),
    }
    del model, base, opt
    torch.cuda.empty_cache()
    return res


def test_controlled_head_to_head() -> None:
    print("=== Test 3: Controlled 80-Step Head-to-Head Bridge Training (Real Qwen2.5-1.5B + PHOTON-CoT Data) ===")
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    data_path = Path(r"data/tsukiakari_photon_cot_sft_v1.jsonl")
    texts = []
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 160:
                break
            row = json.loads(line)
            texts.append(row.get("prompt", "") + row.get("response", ""))

    all_ids = tok("\n\n".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
    seq_len = 512
    n_chunks = min(40, len(all_ids) // seq_len)
    batches = [all_ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0).to(dev) for i in range(n_chunks)]
    val_batches = batches[:4]
    train_batches = batches[4:]

    r_lin = _run_controlled_train("linear", train_batches, val_batches, steps=80)
    r_enc = _run_controlled_train("context_encoder", train_batches, val_batches, steps=80)
    print(f"  [LinearChunker]             {r_lin}")
    print(f"  [MiniContextEncoderChunker] {r_enc}")
    print(
        f"\n  Delta (ContextEncoder vs Linear): "
        f"val_ce={r_enc['val_ce'] - r_lin['val_ce']:+.4f} "
        f"| val_ppl={r_enc['val_ppl'] - r_lin['val_ppl']:+.2f} "
        f"| delta_shuffle={r_enc['meta_delta_shuffle'] - r_lin['meta_delta_shuffle']:+.4f} "
        f"| rec_loss={r_enc['rec_loss'] - r_lin['rec_loss']:+.4f} "
        f"| params={r_enc['bridge_params_M'] - r_lin['bridge_params_M']:+.2f}M"
    )
    print("PASS: Test 3\n")


if __name__ == "__main__":
    test_speed_and_params()
    test_fp32_parity()
    test_controlled_head_to_head()
    print("ALL MINI CONTEXT ENCODER VERIFICATION TESTS PASSED!")
