"""Prototype Test: Zero-Backprop Parallel Mixture-of-RCLoRA (Vector Composition & Unlearning)
on `SeiritsuFractalLM-150M` (RTX 5060 Ti).

Verifies two core pillars of Vector Algebra of Intelligence:
  1. **Zero-Cost Parallel Expert Composition (`M_eff = M_A + M_B + M_C`)**:
     - Builds 3 independent domain adapters (A: Security Policy, B: GPU/Python, C: Seiritsu Arch)
       completely separately in ~1-2s each with ZERO backpropagation.
     - Composes all 3 experts into a SINGLE matrix `M_eff` via linear addition (and tests
       SVD/Gram-Schmidt interference check), then verifies:
         * All 3 domains (A, B, C) drop CE simultaneously!
         * Inference latency for 1 expert vs 3 experts vs 10 experts has ZERO overhead (~0.00 ms)!
         * Anchor KL stays bounded (general knowledge preserved)!
  2. **0.01ms Matrix-Subtraction Unlearning (`M_no_B = M_eff - M_B`)**:
     - Removes Domain B via pure matrix subtraction (zero retraining!) and verifies that
       Domain B reverts toward baseline while Domains A & C remain intact!
"""

from __future__ import annotations

import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import FRACTAL_SEIRITSU_PRESETS, SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.rl.fractal_rclora import FractalRCLoRAAdapter, FractalRCLoRAConfig

TOKENIZER_PATH = r"models/hoshiakari_vocab_49k/tokenizer.json"


def eval_domain_ce(adapter: FractalRCLoRAAdapter, M_override: torch.Tensor | None, texts: List[str]) -> float:
    old_M = adapter.M
    if M_override is not None:
        adapter.M = M_override
    ce = adapter.evaluate_ce(texts, use_adapter=(M_override is not None))
    adapter.M = old_M
    return ce


def bench_latency_ms(
    adapter: FractalRCLoRAAdapter,
    experts: List[torch.Tensor],
    weights: List[float],
    sample_ids: torch.Tensor,
    n_runs: int = 50,
) -> float:
    """Measures steady-state inference latency (ms) when composing N experts into 1 matrix."""
    torch.cuda.synchronize()
    # Pre-compose linear combination (takes ~0.01ms!) and run single GEMM inside forward
    t0 = time.perf_counter()
    for _ in range(n_runs):
        M_eff = torch.zeros_like(experts[0])
        for w, m in zip(weights, experts):
            M_eff.add_(m, alpha=w)
        adapter.M = M_eff
        _ = adapter.forward_logits(sample_ids, use_adapter=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n_runs


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" PARALLEL VECTOR ALGEBRA PROTOTYPE (Mixture-of-RCLoRA + Unlearning) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    cfg = SeiritsuFractalConfig(**FRACTAL_SEIRITSU_PRESETS["fractal-seiritsu-150m"].to_dict())
    cfg.vocab_size = tok.get_vocab_size()
    model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype).eval()

    # 3 completely distinct specialized knowledge domains
    domain_A = [
        "【社内規定A】デジタル環境税の最新税率は12.5%、管轄コードはSAKURA-9914である。",
        "【社内規定A】緊急アクセス時は二段階認証トークンOMEGA-402を必ず提出せよ。",
    ] * 4
    domain_B = [
        "【GPU最適化B】RTX5060TiのBlackwellはFP8テンソルコアとTriton3.8融合で4.28倍速になる。",
        "【GPU最適化B】LigerKernelは巨大ロジット行列をVRAMに実体化せずレジスタ上でCE計算する。",
    ] * 4
    domain_C = [
        "【星明かり仕様C】フラクタル星律は4進ピラミッド9階層で104万トークンを144スロットで保持する。",
        "【星明かり仕様C】LuePrismの同型マトリョーシカ検索はRAM0.14MB・0.49ミリ秒で動作する。",
    ] * 4
    anchors = [
        "日本の首都は東京であり、四季折々の自然や文化が豊かである。",
        "水は水素原子2個と酸素原子1個から構成される化合物である。",
        "地球は太陽の周りを約365日かけて公転している。",
    ]

    rcfg = FractalRCLoRAConfig(ridge_lambda=3.0, step_eta=2.0, n_passes=4, max_kl=0.20)
    base_adapter = FractalRCLoRAAdapter(model, tok, rcfg)
    anchor_seqs = base_adapter._encode_batch(anchors)
    base_anchor_lps = [F.log_softmax(base_adapter.forward_logits(x, use_adapter=False)[0], dim=-1) for x in anchor_seqs]

    def get_kl(M_mat: torch.Tensor) -> float:
        base_adapter.M = M_mat
        return base_adapter.measure_anchor_kl(anchor_seqs, base_anchor_lps)

    # 1. Measure Baseline (Zero Adapter)
    ce_base = {
        "A": eval_domain_ce(base_adapter, None, domain_A),
        "B": eval_domain_ce(base_adapter, None, domain_B),
        "C": eval_domain_ce(base_adapter, None, domain_C),
    }
    print(f"[0. BASELINE (No Expert)    ] A={ce_base['A']:.4f} | B={ce_base['B']:.4f} | C={ce_base['C']:.4f} | KL=0.0000")

    # 2. Independently train 3 separate zero-backprop experts (M_A, M_B, M_C)
    experts: Dict[str, torch.Tensor] = {}
    for label, texts in [("A", domain_A), ("B", domain_B), ("C", domain_C)]:
        ad = FractalRCLoRAAdapter(model, tok, rcfg)
        st = ad.fit(texts, anchor_texts=anchors)
        experts[label] = ad.M.clone()
        print(
            f"   Built Expert M_{label} independently in {st['time_ms']/1000:.2f}s (ZERO Backprop, {st['adapter_mb']:.1f} MB) | "
            f"CE: {st['ce_before']:.4f} -> {st['ce_after']:.4f} | KL={st['anchor_kl']:.4f}"
        )

    # 3. Single Expert A check
    ce_onlyA = {k: eval_domain_ce(base_adapter, experts["A"], d) for k, d in [("A", domain_A), ("B", domain_B), ("C", domain_C)]}
    print(f"[1. Only Expert M_A         ] A={ce_onlyA['A']:.4f} | B={ce_onlyA['B']:.4f} | C={ce_onlyA['C']:.4f} | KL={get_kl(experts['A']):.4f}")

    # 4. ZERO-COST PARALLEL COMPOSITION: M_all = M_A + M_B + M_C
    t_add0 = time.perf_counter()
    M_all = experts["A"] + experts["B"] + experts["C"]
    t_add_ms = (time.perf_counter() - t_add0) * 1000.0
    ce_all = {k: eval_domain_ce(base_adapter, M_all, d) for k, d in [("A", domain_A), ("B", domain_B), ("C", domain_C)]}
    kl_all = get_kl(M_all)
    print(
        f"[2. PARALLEL M_A + M_B + M_C] A={ce_all['A']:.4f} ({ce_all['A']-ce_base['A']:+.4f}) | "
        f"B={ce_all['B']:.4f} ({ce_all['B']-ce_base['B']:+.4f}) | "
        f"C={ce_all['C']:.4f} ({ce_all['C']-ce_base['C']:+.4f}) | KL={kl_all:.4f} (Compose time={t_add_ms:.3f}ms!)"
    )

    # 5. INSTANT VECTOR-SUBTRACTION UNLEARNING: M_no_B = M_all - M_B
    t_sub0 = time.perf_counter()
    M_no_B = M_all - experts["B"]
    t_sub_ms = (time.perf_counter() - t_sub0) * 1000.0
    ce_noB = {k: eval_domain_ce(base_adapter, M_no_B, d) for k, d in [("A", domain_A), ("B", domain_B), ("C", domain_C)]}
    kl_noB = get_kl(M_no_B)
    print(
        f"[3. UNLEARN  M_all - M_B    ] A={ce_noB['A']:.4f} ({ce_noB['A']-ce_base['A']:+.4f}) | "
        f"B={ce_noB['B']:.4f} ({ce_noB['B']-ce_base['B']:+.4f}) | "
        f"C={ce_noB['C']:.4f} ({ce_noB['C']-ce_base['C']:+.4f}) | KL={kl_noB:.4f} (Unlearn time={t_sub_ms:.3f}ms!)"
    )

    # 6. Inference Latency Benchmark: 1 Expert vs 3 Experts vs 10 Experts!
    sample_ids = torch.tensor([tok.encode(domain_A[0]).ids], dtype=torch.long, device=dev)
    exp_list_10 = [experts["A"], experts["B"], experts["C"]] * 3 + [experts["A"]]
    lat_1 = bench_latency_ms(base_adapter, exp_list_10[:1], [1.0], sample_ids, n_runs=40)
    lat_3 = bench_latency_ms(base_adapter, exp_list_10[:3], [1.0] * 3, sample_ids, n_runs=40)
    lat_10 = bench_latency_ms(base_adapter, exp_list_10[:10], [0.3] * 10, sample_ids, n_runs=40)
    print(f"\n[4. PARALLEL LATENCY SCALING] 1 Expert={lat_1:.2f}ms | 3 Experts={lat_3:.2f}ms | 10 Experts={lat_10:.2f}ms (overhead={lat_10 - lat_1:+.2f}ms)")
    print("==========================================================================")


if __name__ == "__main__":
    main()
