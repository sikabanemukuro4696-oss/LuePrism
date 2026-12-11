"""Verification Tests for HippoRAG 2 (PPR) + A-MEM + LoRA Soups (CAT) on RTX 5060 Ti."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from lueprism.core.seiritsu_domain_wisdom import (
    HippoAMemKnowledgeGraph,
    LoRASoupDomainBlender,
)


def test_1_hipporag2_ppr_and_amem() -> None:
    print("=== [1] HippoRAG 2 (PPR 3-Hop Associative Discovery) + A-MEM Self-Evolution ===")
    kg = HippoAMemKnowledgeGraph()

    # 3-Hop hidden chain (Note 2 has ZERO lexical overlap with the query about Project-AURORA!)
    n0 = kg.add_note_and_evolve(
        "AURORA Spec",
        "Project-AURORA relies exclusively on catalyst CAT-77X.",
        tags={"aurora"},
    )
    n1 = kg.add_note_and_evolve(
        "Catalyst Hardware",
        "Catalyst CAT-77X operates inside CryoChamber-9B.",
        tags={"cryo_hardware"},
    )
    n2 = kg.add_note_and_evolve(
        "Maintenance Manual",
        "CryoChamber-9B thermal ceiling is 4.18K and replacement fee is 850万円.",
        tags={"maintenance_limit"},
    )

    # Add 30 unrelated distractor domain notes
    for i in range(30):
        kg.add_note_and_evolve(
            f"Routine Report {i}",
            f"Quarterly audit log for facility FAC-{100+i}: nominal voltage and standard cooling.",
            tags={"audit"},
        )

    # Check A-MEM self-evolution: Note 0 should have evolved with `cryo_hardware` when Note 1 arrived!
    assert "cryo_hardware" in kg.notes[n0].evolved_tags and kg.notes[n0].evolution_count >= 1
    print(f"  A-MEM Self-Evolution: Note 0 evolved_tags={sorted(kg.notes[n0].evolved_tags)} (evolutions={kg.notes[n0].evolution_count})")

    # Run HippoRAG 2 PPR query that shares ZERO words with Note 2 ("Maintenance Manual")!
    query = "Project-AURORA bottleneck?"
    t0 = time.perf_counter()
    hits = kg.ppr_multihop_retrieve(query, top_k=3)
    ms = (time.perf_counter() - t0) * 1000.0

    hit_ids = [nid for nid, _, _ in hits]
    print(f"  HippoRAG 2 PPR ({ms:.2f} ms) top-3 for '{query}':")
    for rank, (nid, score, note) in enumerate(hits, 1):
        print(f"    #{rank} [note={nid}, ppr={score:.4f}] {note.title}: {note.content}")
    assert n2 in hit_ids, f"3-Hop hidden target Note {n2} must be discovered in Top-3! Got {hit_ids}"


def test_2_lora_soups_cat_gpu() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"\n=== [2] LoRA Soups (CAT) Dynamic Multi-Domain Specialist Blender on {device.upper()} ===")

    blender = LoRASoupDomainBlender(d_in=1024, d_out=1024, rank=8, device=device, dtype=dtype)
    domains = ["medical", "math", "python_code", "legal", "quantum", "finance", "jp_history", "cuda_kernels"]
    for d in domains:
        blender.register_specialist(d)

    base_before = blender.base_linear.weight.detach().clone()
    weights = {"medical": 0.5, "math": 0.3, "python_code": 0.2}
    x = torch.randn(1, 4, 1024, device=device, dtype=dtype)

    # Warmup + measure real GPU blend latency
    for _ in range(5):
        soup = blender.compose_cat_soup(weights)
    if device == "cuda":
        torch.cuda.synchronize()

    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        soup = blender.compose_cat_soup(weights)
    if device == "cuda":
        torch.cuda.synchronize()
    blend_ms = (time.perf_counter() - t0) * 1000.0 / iters

    # Exact mathematical parity: CAT soup forward == base + sum_i w_i * specialist_i(x)!
    y_soup = blender.forward_with_soup(x, soup)
    y_ref = blender.base_linear(x)
    for dom, w in weights.items():
        A_i, B_i = blender.specialists[dom]
        y_ref = y_ref + w * F.linear(F.linear(x, A_i), B_i) * (1.0 / blender.rank)

    max_diff = (y_soup.float() - y_ref.float()).abs().max().item()
    base_drift = (blender.base_linear.weight - base_before).abs().max().item()
    soup_kb = (soup[0].numel() + soup[1].numel()) * 2 / 1024.0
    print(
        f"  3-Domain CAT Soup (medical+math+python): size={soup_kb:.1f} KB | blend_time={blend_ms:.4f} ms "
        f"| exact_parity_diff={max_diff:.2e} | base_drift={base_drift:.2e}"
    )
    assert max_diff < 1e-2 and base_drift == 0.0


if __name__ == "__main__":
    test_1_hipporag2_ppr_and_amem()
    test_2_lora_soups_cat_gpu()
    print("\nALL SEIRITSU DOMAIN WISDOM (HippoRAG 2 + A-MEM + LoRA Soups) TESTS PASSED!")
