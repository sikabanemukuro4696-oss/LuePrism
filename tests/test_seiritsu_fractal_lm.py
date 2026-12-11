"""Comprehensive GPU Verification Suite for SeiritsuFractalLM (フラクタル星律・本番統合モデル).

Verifies on RTX 5060 Ti (8GB VRAM):
  1. Exact 0.00e+00 Causality Proof across Depth=5+ fractal pyramid (L1 hidden + Parallel-4 L1)
  2. Param / Amortized Active Param / Max Receptive Field audit for 150m / 1b / 4b presets
  3. Live 5-Signal Training (RHO-1 CE + Top-64 KD + Parallel-4 L1 + JEPA-Fractal + Rec)
     with MuonAdamWHybrid on `corpus_2m_GOLD.txt` + full gradient flow check
  4. Safetensors `save_pretrained` / `from_pretrained` bit-exact parity
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time

import torch
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import (
    FRACTAL_SEIRITSU_PRESETS,
    SeiritsuFractalConfig,
    SeiritsuFractalLM,
)
from lueprism.optim.muon import MuonAdamWHybrid


def test_presets_audit() -> None:
    print("\n=== 1. Preset Audit (150m / 1b / 4b on meta device) ===")
    for name, cfg in FRACTAL_SEIRITSU_PRESETS.items():
        with torch.device("meta"):
            m = SeiritsuFractalLM(cfg)
        bd = m.parameter_summary()
        rf = int(bd["max_receptive_field_tokens"])
        print(
            f"  [{name:22s}] total={bd['total_params']/1e6:7.1f}M "
            f"| core={bd['fractal_core_params']/1e6:7.1f}M "
            f"| active/tok={bd['effective_active_per_tok']/1e6:6.1f}M "
            f"| INT4~{bd['int4_mb']:6.0f}MB | FP8~{bd['fp8_mb']/1024:4.2f}GB | max_RF={rf:,} tok"
        )
        assert rf >= 1_048_576, f"Expected >= 1M RF, got {rf}"


def test_exact_causality(device: torch.device) -> None:
    print("\n=== 2. Exact 0.00e+00 Causality Proof (T=2048, Depth=5) ===")
    cfg = SeiritsuFractalConfig(
        vocab_size=4096,
        over_encoding_buckets=8192,
        over_encoding_dim=32,
        d_l1=128,
        d_core=192,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=4,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
    )
    model = SeiritsuFractalLM(cfg).to(device=device, dtype=torch.float32).eval()
    torch.manual_seed(1234)
    x1 = torch.randint(0, cfg.vocab_size, (1, 2048), device=device)
    x2 = x1.clone()
    x2[:, 1024:] = torch.randint(0, cfg.vocab_size, (1, 1024), device=device)

    with torch.no_grad():
        o1 = model.forward_fractal(x1, return_aux=True)
        o2 = model.forward_fractal(x2, return_aux=True)

    diff_h = float((o1["hidden_states"][:, :1024] - o2["hidden_states"][:, :1024]).abs().max().item())
    diff_par = float((o1["parallel_l1_hidden"][:, :1024] - o2["parallel_l1_hidden"][:, :1024]).abs().max().item())
    diff_fut = float((o1["hidden_states"][:, 1024:] - o2["hidden_states"][:, 1024:]).abs().max().item())
    print(
        f"  levels_climbed={o1['levels_climbed']} | prefix_hidden_diff={diff_h:.2e} "
        f"| prefix_par_l1_diff={diff_par:.2e} | suffix_diff={diff_fut:.2e}"
    )
    assert o1["levels_climbed"] >= 5, f"Expected >=5 levels at T=2048, got {o1['levels_climbed']}"
    assert diff_h == 0.0, f"CAUSALITY LEAK in hidden_states: {diff_h}"
    assert diff_par == 0.0, f"CAUSALITY LEAK in parallel_l1_hidden: {diff_par}"
    assert diff_fut > 1e-3, "Future tokens had no effect!"


def test_live_5signal_training_and_safetensors(device: torch.device) -> None:
    print("\n=== 3. Live 5-Signal Training (fractal-seiritsu-150m on RTX 5060 Ti) ===")
    vocab_path = r"models/hoshiakari_vocab_49k/tokenizer.json"
    corpus_path = r"data/real_arxiv_2m/corpus_2m_GOLD.txt"
    tok = Tokenizer.from_file(vocab_path)
    with open(corpus_path, "r", encoding="utf-8", errors="ignore") as f:
        sample_txt = f.read(160_000)
    ids = tok.encode(sample_txt).ids
    seq_len = 512
    batch_size = 2
    assert len(ids) >= seq_len * batch_size * 4

    cfg = SeiritsuFractalConfig(**FRACTAL_SEIRITSU_PRESETS["fractal-seiritsu-150m"].to_dict())
    cfg.vocab_size = tok.get_vocab_size()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = SeiritsuFractalLM(cfg).to(device=device, dtype=dtype)
    opt = MuonAdamWHybrid(model, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    losses = []
    t0 = time.perf_counter()
    for step in range(12):
        offset = (step * batch_size * seq_len) % (len(ids) - batch_size * seq_len - 1)
        x = torch.tensor(
            ids[offset : offset + batch_size * seq_len], dtype=torch.long, device=device
        ).view(batch_size, seq_len)

        # Synthetic Top-64 teacher targets anchored to ground truth to test KD path end-to-end
        t_idx = torch.randint(0, cfg.vocab_size, (batch_size, seq_len, 64), device=device)
        t_idx[:, :, 0] = x
        t_logits = torch.zeros((batch_size, seq_len, 64), device=device, dtype=dtype)
        t_logits[:, :, 0] = 6.0

        opt.zero_grad(set_to_none=True)
        out = model.compute_training_loss(
            input_ids=x,
            teacher_topk_logits=t_logits,
            teacher_topk_indices=t_idx,
            kd_weight=0.5,
            jepa_weight=0.2,
            rec_weight=0.1,
            parallel_l1_weight=0.25,
            rho1_keep_ratio=0.65,
        )
        out["loss"].backward()
        if step == 0:
            # Verify gradient flow to key fractal components
            for check_name in [
                "embed_tokens.weight",
                "over_encoder.proj.weight",
                "fractal_chunker.proj.weight",
                "down_gate",
                "jepa_predictor.1.weight",
            ]:
                p = dict(model.named_parameters())[check_name]
                assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {check_name}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(out["loss"].item()))
        if step in (0, 5, 11):
            print(
                f"  step {step+1:2d}/12 | D={out['levels_climbed']} | loss={out['loss'].item():.4f} "
                f"(ce={out['ce_loss'].item():.4f} kd={out['kd_loss'].item():.4f} "
                f"jepa={out['jepa_loss'].item():.4f} par={out['par_l1_loss'].item():.4f} rec={out['rec_loss'].item():.4f})"
            )

    dt = time.perf_counter() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
    print(f"  12 steps done in {dt:.2f}s | loss: {losses[0]:.4f} -> {losses[-1]:.4f} | Peak VRAM: {peak_gb:.2f} GB")
    assert losses[-1] < losses[0], f"Expected loss to decrease: {losses[0]} -> {losses[-1]}"

    # 4. Safetensors save/load exact parity
    print("\n=== 4. Safetensors Save/Load Bit-Exact Parity ===")
    tmp_dir = tempfile.mkdtemp(prefix="fractal_lm_test_")
    try:
        model.eval()
        model.save_pretrained(tmp_dir)
        loaded = SeiritsuFractalLM.from_pretrained(tmp_dir, device=str(device), dtype=dtype).eval()
        probe = torch.tensor(ids[:seq_len], dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            h1 = model.forward_fractal(probe)["hidden_states"]
            h2 = loaded.forward_fractal(probe)["hidden_states"]
        diff = float((h1 - h2).abs().max().item())
        print(f"  save_pretrained -> from_pretrained max_diff = {diff:.2e}")
        assert diff == 0.0, f"Save/load mismatch: {diff}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SeiritsuFractalLM Verification on {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    test_presets_audit()
    test_exact_causality(dev)
    test_live_5signal_training_and_safetensors(dev)
    print("\nALL SEIRITSU FRACTAL LM TESTS PASSED!")
