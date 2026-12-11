"""2M-Token (131,072 Leaves) Benchmark: Fractal Matryoshka O(log_4 N) vs Flat O(N) Vector Search."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from lueprism.core.fractal_matryoshka_index import FractalMatryoshkaIndex


def build_realistic_2m_hierarchical_corpus(n_docs: int = 128, pages_per_doc: int = 1024, dim: int = 256) -> torch.Tensor:
    """Generates 131,072 Matryoshka-ordered leaf vectors (~2,097,152 tokens):
      - Dims   0..64  : Coarse Document / Book topic (read by L7/L6/L5 Apex!)
      - Dims  64..128 : Mid-level Chapter / Section semantics (read by L4/L3!)
      - Dims 128..256 : Fine-grained Page / Equation / Entity detail (read by L2!)
    """
    torch.manual_seed(42)
    # Matryoshka-structured semantic bands (exactly what MRL + JEPA-Fractal learns!)
    doc_band = F.normalize(torch.randn(n_docs, 1, 1, 64), p=2, dim=-1).expand(n_docs, 8, pages_per_doc // 8, 64)
    chap_band = F.normalize(torch.randn(n_docs, 8, 1, 64), p=2, dim=-1).expand(n_docs, 8, pages_per_doc // 8, 64)
    page_band = F.normalize(torch.randn(n_docs, 8, pages_per_doc // 8, 128), p=2, dim=-1)

    # Slight cross-band natural jitter
    leaves = torch.cat([doc_band * 0.65, chap_band * 0.55, page_band * 0.55], dim=-1)
    leaves = leaves + 0.03 * torch.randn_like(leaves)
    leaves = F.normalize(leaves, p=2, dim=-1)
    return leaves.reshape(n_docs * pages_per_doc, dim)


def main() -> None:
    print("=== Fractal Matryoshka Index: FULL 2M-Token (131,072 Leaves) Benchmark ===")
    leaves = build_realistic_2m_hierarchical_corpus(n_docs=128, pages_per_doc=1024, dim=256)

    for dev_name in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        print(f"\n--- Device: {dev_name.upper()} ---")
        idx = FractalMatryoshkaIndex(branch_factor=4, level_dims=(256, 128, 128, 64, 64, 64), device=dev_name)
        t_b0 = time.perf_counter()
        st = idx.build_from_leaves(leaves)
        build_ms = (time.perf_counter() - t_b0) * 1000.0
        if dev_name == "cpu":
            print(
                f"  Built 2M Fractal Index: {st.num_leaves:,d} leaves (~{st.approx_tokens:,d} tok) "
                f"| {st.num_levels} levels {st.level_shapes} | Total INT8 size = {st.total_index_mb:.2f} MB ({build_ms:.0f} ms)"
            )

        # Evaluate 50 realistic queries (noisy versions of 50 random target pages across the 2M corpus!)
        torch.manual_seed(99)
        target_ids = torch.randint(0, st.num_leaves, (50,)).tolist()
        queries = [
            F.normalize(leaves[tid] + 0.25 * F.normalize(torch.randn(256), p=2, dim=-1), p=2, dim=-1)
            for tid in target_ids
        ]

        # Warmup
        _ = idx.search_flat_exact(queries[0], top_k=5)
        _ = idx.search_zoom_in(queries[0], beam_width=16, top_k=5)
        if dev_name == "cuda":
            torch.cuda.synchronize()

        # 1. Flat O(N) Brute-Force Search
        t0 = time.perf_counter()
        flat_hits = 0
        flat_dots = 0
        for q, tid in zip(queries, target_ids):
            res_ids, _, d = idx.search_flat_exact(q, top_k=5)
            flat_dots = d
            if res_ids[0] == tid:
                flat_hits += 1
        if dev_name == "cuda":
            torch.cuda.synchronize()
        flat_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)

        # 2. Fractal Matryoshka O(log_4 N) Top-Down Zoom-In Search
        t0 = time.perf_counter()
        frac_r1 = 0
        frac_r5 = 0
        frac_dots = 0
        for q, tid in zip(queries, target_ids):
            res_ids, _, d = idx.search_zoom_in(q, beam_width=16, top_k=5)
            frac_dots = d
            if res_ids[0] == tid:
                frac_r1 += 1
            if tid in res_ids:
                frac_r5 += 1
        if dev_name == "cuda":
            torch.cuda.synchronize()
        frac_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)

        # 3. Instant Global Overview (L7 Apex only!)
        t0 = time.perf_counter()
        for q in queries:
            _ = idx.search_global_overview(q, top_k=8)
        if dev_name == "cuda":
            torch.cuda.synchronize()
        ov_ms = (time.perf_counter() - t0) * 1000.0 / len(queries)

        print(
            f"  Flat O(N) Exact     : {flat_ms:6.3f} ms/q | {flat_dots:7,d} dots/q | Rank-1={flat_hits}/50 ({100*flat_hits/50:.0f}%)"
        )
        print(
            f"  Fractal O(log4 N)   : {frac_ms:6.3f} ms/q | {frac_dots:7,d} dots/q ({flat_dots/frac_dots:5.1f}x fewer!) "
            f"| Rank-1={frac_r1}/50 ({100*frac_r1/50:.0f}%) | Top-5={frac_r5}/50 ({100*frac_r5/50:.0f}%) "
            f"-> **{flat_ms/frac_ms:.2f}x faster!**"
        )
        print(f"  Global Overview (L7): {ov_ms:6.3f} ms/q (reads 128 Apex roots for whole-2M synthesis!)")
        assert frac_r1 >= 48, f"Expected >=96% Rank-1 recall on 2M Fractal Zoom-In, got {frac_r1}/50"

    print("\nFRACTAL MATRYOSHKA 2M-TOKEN INDEX PASSED!")


if __name__ == "__main__":
    main()
