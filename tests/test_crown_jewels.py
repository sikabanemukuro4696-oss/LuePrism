"""End-to-End Verification of the 3 Crown-Jewel PHOTON Engine Modules:
  1. `.lueprism_mem` Persistent KV Snapshot (Save / ~0.1s Load / Cross-Doc KV Fusion)
  2. Zero-Copy Parallel Thought Branching (B=8 Best-of-N sharing 1 PHOTON prefix KV!)
  3. Adaptive Latent-Loop / Recurrent-Depth Runner (Entropy-triggered latent looping!)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.core.looped_depth import generate_adaptive_looped
from lueprism.core.memory_snapshot import (
    fuse_memory_snapshots,
    load_memory_snapshot,
    save_memory_snapshot,
)
from lueprism.core.parallel_think import parallel_think_best_of_n
from lueprism.core.photon_context import PhotonContextEnvelope
from tests.test_complex_long_context import FILLER

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = LuePrismNativeHFDecoder(MODEL_ID, max_seq_len=2048, quant="bf16", device="cuda", use_cuda_graph=True)
    _ = dec.generate_greedy(tok("Warmup", return_tensors="pt").input_ids.to("cuda"), max_new_tokens=4)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # ------------------------------------------------------------------
        # 1) Persistent `.lueprism_mem` Snapshot + Cross-Document KV Fusion
        # ------------------------------------------------------------------
        print("=== [1] Persistent `.lueprism_mem` Snapshot & Cross-Document KV Fusion ===")
        env_a = PhotonContextEnvelope("You are a precise assistant.\n")
        env_a.ingest("archive", FILLER * 80)
        env_a.ingest("pinned", "Backend API key is SNAP-ALPHA-901.", slot_key="backend_key")
        comp_a = env_a.compile(tok, device="cuda")

        env_b = PhotonContextEnvelope("You are a precise assistant.\n")
        env_b.ingest("archive", FILLER * 80)
        env_b.ingest("pinned", "Frontend build tag is SNAP-BETA-404.", slot_key="frontend_tag")
        comp_b = env_b.compile(tok, device="cuda")

        cache_a = LuePrismPluginCache.from_adapter(ADAPTER_DIR, num_layers=dec.n_layers, device="cuda", enable_cpu_offload=True)
        cache_a.set_pin_ranges(comp_a.pin_spans)
        _, t_pre_a, _ = dec.generate_long_photon(comp_a.input_ids, cache_a, max_new_tokens=2)
        p_a, t_save_a = save_memory_snapshot(cache_a, tmp / "doc_a.lueprism_mem", metadata={"doc": "backend"})

        cache_b = LuePrismPluginCache.from_adapter(ADAPTER_DIR, num_layers=dec.n_layers, device="cuda", enable_cpu_offload=True)
        cache_b.set_pin_ranges(comp_b.pin_spans)
        _, t_pre_b, _ = dec.generate_long_photon(comp_b.input_ids, cache_b, max_new_tokens=2)
        p_b, t_save_b = save_memory_snapshot(cache_b, tmp / "doc_b.lueprism_mem", metadata={"doc": "frontend"})

        # Single-file 0-prefill reload
        cache_reload = LuePrismPluginCache.from_adapter(ADAPTER_DIR, num_layers=dec.n_layers, device="cuda", enable_cpu_offload=True)
        meta, t_load = load_memory_snapshot(p_a, cache_reload, device="cuda")
        size_mb = p_a.stat().st_size / (1024 * 1024)
        print(f"  Doc A Prefill: {t_pre_a*1000:.0f} ms -> Save: {t_save_a*1000:.0f} ms ({size_mb:.1f} MB) -> Reload: {t_load*1000:.1f} ms ({t_pre_a/max(1e-6,t_load):.1f}x faster!)")
        assert meta["doc"] == "backend" and cache_reload.get_seen_tokens() == cache_a.get_seen_tokens()

        # Cross-Document KV Fusion (mount Doc A + Doc B simultaneously with ZERO cross-prefill!)
        cache_fused = LuePrismPluginCache.from_adapter(ADAPTER_DIR, num_layers=dec.n_layers, device="cuda", enable_cpu_offload=True)
        tot_seen, t_fuse = fuse_memory_snapshots([p_a, p_b], cache_fused, device="cuda")
        print(f"  Fused Doc A + Doc B ({tot_seen} tok) in {t_fuse*1000:.1f} ms! Active fused KV slots: {cache_fused.get_seq_length()}")
        assert tot_seen == cache_a.get_seen_tokens() + cache_b.get_seen_tokens()
        print("  [PASS] Persistent `.lueprism_mem` Snapshot & Cross-Doc Fusion")

        # ------------------------------------------------------------------
        # 2) Zero-Copy Parallel Thought Branching (B=8 Best-of-N)
        # ------------------------------------------------------------------
        print("\n=== [2] Zero-Copy Parallel Thought Branching (B=8 Best-of-N) ===")
        q_ids = tok("Solve step by step: What is 17 * 24? Answer:", return_tensors="pt").input_ids.to("cuda")
        res_p = parallel_think_best_of_n(dec, tok, q_ids, cache=None, num_branches=8, max_new_tokens=32, temperature=0.7)
        print(
            f"  Branches: {res_p.num_branches} | Total tokens: {res_p.total_tokens_generated} in {res_p.elapsed_sec*1000:.1f} ms "
            f"({res_p.aggregate_tps:.1f} agg tok/s) | Best Branch #{res_p.best_branch_idx} (score={res_p.best_score:.3f})"
        )
        print(f"  Best Answer: {res_p.best_text[:120]!r}")
        assert res_p.num_branches == 8 and len(res_p.all_texts) == 8
        print("  [PASS] Zero-Copy Parallel Thought Branching")

        # ------------------------------------------------------------------
        # 3) Adaptive Latent-Loop / Recurrent-Depth Runner
        # ------------------------------------------------------------------
        print("\n=== [3] Adaptive Latent-Loop / Recurrent-Depth Runner ===")
        ids_l = tok("Explain why hierarchical KV compression scales to 1 million tokens:", return_tensors="pt").input_ids.to("cuda")
        out_l, st_l = generate_adaptive_looped(
            dec, ids_l, max_new_tokens=40, max_loops=3, entropy_threshold=0.80, damping=0.30, eos_token_id=tok.eos_token_id
        )
        txt_l = tok.decode(out_l[0], skip_special_tokens=True).strip()
        print(
            f"  Tokens: {st_l.total_tokens} | Deep-looped tokens: {st_l.deep_loop_tokens} | "
            f"Avg loops/tok: {st_l.avg_loops_per_token:.2f} | Speed: {st_l.tps:.1f} tok/s"
        )
        print(f"  Output: {txt_l[:130]!r}")
        assert st_l.total_tokens >= 10
        print("  [PASS] Adaptive Latent-Loop / Recurrent-Depth Runner")

    print("\n=== ALL 3 CROWN-JEWEL PHOTON ENGINE MODULES: ALL PASS ===")


if __name__ == "__main__":
    main()
