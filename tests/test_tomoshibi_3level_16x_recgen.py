"""Live Verification of Full 3-Level (4x4 = 16 Tokens -> 1 Latent) Hierarchical PHOTON
(`Tomoshibi3LevelPHOTON`, arXiv:2512.20687):
  - Chunker 1 (C1=4) + Chunker 2 (C2=4) => 16 tokens compressed into 1 L2 latent vector!
  - L2 Upper Context Encoder (16 layers, 1/16 sequence rate!)
  - L1 Mid Top-Down Decoder  (6 layers, O(1) bounded 4-slot window!)
  - L0 Base Token Decoder    (6 layers, O(1) bounded 4-slot window!)
  - 3-Level RecGen: advances L2 ONLY ONCE per 16 generated tokens!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON
from lueprism.upcycle.qat_lora import inject_qat_lora

ROOT = Path(__file__).resolve().parent.parent
BASE_TOMOSHIBI = ROOT / "models" / "Tomoshibi-1.5B-PHOTON-v1"
DATASET = ROOT / "data" / "photon_native_train_v5.jsonl"


def main() -> None:
    print("==========================================================================")
    print("  Tomoshibi 3-Level Hierarchical PHOTON (4x4 = 16 Tokens -> 1 Latent!)")
    print("==========================================================================", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BASE_TOMOSHIBI))
    hf = AutoModelForCausalLM.from_pretrained(str(BASE_TOMOSHIBI), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")

    model = Tomoshibi3LevelPHOTON(hf, c1=4, c2=4)
    print(f"  Chunker Hierarchy: C1={model.c1} x C2={model.c2} = {model.total_chunk} tokens -> 1 L2 latent vector")
    print(f"  Layer Split      : L2={len(model.l2_layers)}L (1/16 rate) | L1={len(model.l1_layers)}L (O(1) 4-slot) | L0={len(model.l0_layers)}L (O(1) 4-slot)", flush=True)

    inject_qat_lora(model, rank=16, alpha=32.0, group_size=64, enable_qat=True)
    for m in (model.chunker_1, model.chunker_2, model.conv_2to1, model.conv_1to0):
        for p in m.parameters():
            p.requires_grad_(True)
    model.bos_l2.requires_grad_(True)

    rows = [json.loads(ln)["text"] for ln in DATASET.read_text(encoding="utf-8").splitlines() if ln.strip()][:64]
    seqs = [tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids for t in rows]
    seqs = [s for s in seqs if s.shape[1] >= 32]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=4e-5)

    model.train()
    t0 = time.perf_counter()
    init_l = final_l = 0.0
    for step in range(80):
        ids = seqs[step % len(seqs)].to("cuda")
        opt.zero_grad(set_to_none=True)
        logits, targets = model.forward_train(ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        lv = float(loss.item())
        if step == 0:
            init_l = lv
        final_l = lv
        if step in (0, 39, 79):
            print(f"  [3-Level 16x PHOTON Train {step + 1:2d}/80] loss={lv:.4f}", flush=True)

    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  Training loss: {init_l:.4f} -> {final_l:.4f} in {dt:.1f}s | Peak VRAM: {peak_gb:.2f} GB", flush=True)
    assert final_l < init_l * 0.70

    # Live 3-Level RecGen Test on a longer prompt (256+ tokens -> L2 uses ONLY 16 slots!)
    model.eval()
    filler = "定例監視ログ：国内データセンター各ノードの温度と通信遅延は正常範囲内で推移している。\n" * 6
    prompt = filler + "### 指示:\n【最新規定 2026年】適用率は12.5%、コードはREV26-2017。現行の適用率とコードは？\n\n### 回答:\n"
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
    out_ids, stats = model.generate_recgen_3level(ids, max_new_tokens=48, eos_token_id=tok.eos_token_id)
    text = tok.decode(out_ids[0], skip_special_tokens=True).strip().replace("\n", " ")

    print(
        f"\n  [3-Level RecGen] prompt={stats.prompt_tokens} tok -> L2 KV={stats.l1_kv_slots} slots (1/16!) | "
        f"L1+L0 KV={stats.l0_kv_slots} slots (O(1)!) | L2 steps={stats.l1_steps_executed} for {stats.generated_tokens} tok"
    )
    print(f"  [3-Level RecGen] Structural KV Reduction: -{stats.kv_reduction_pct:.1f}%!! | Speed: {stats.tps:.1f} tok/s")
    print(f"  [3-Level Output] {text!r}", flush=True)
    assert stats.kv_reduction_pct > 90.0, f"Expected >90% structural KV reduction, got {stats.kv_reduction_pct:.1f}%"
    print("\nALL 3-LEVEL (4x4=16) HIERARCHICAL PHOTON RecGen TESTS PASSED!")


if __name__ == "__main__":
    main()
