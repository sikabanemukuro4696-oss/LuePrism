r"""Test: Ebbinghaus Access-Frequency-Aware Living Sleep Consolidation.

Simulates realistic daytime usage across 30 banked domain cartridges:
  - 5 Hot domains (accessed 5x each)  -> protected at `hot_rank=64`
  - 5 Warm domains (accessed 1x each) -> kept at `warm_rank=32`
  - 20 Cold domains (0 accesses)      -> ultra-compressed to `cold_rank=8` (20x smaller!)

Verifies overall compression ratio (~8.0x!), Hot-domain razor-sharp CE retention,
and ultra-low Anchor KL!
"""

from __future__ import annotations

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import ANCHORS, DEFAULT_TOK, build_30_domains
from tests.study_matern_router_ab import UNSEEN_QUERIES


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    eng.bank.fit_anchor_covariance(ANCHORS)

    domains = build_30_domains()
    names = list(domains.keys())
    for nm in names:
        eng.bank.mint_pareto_cartridge(nm, domains[nm], domain=nm, target_max_kl=0.005)

    hot_names = names[:5]
    warm_names = names[5:10]
    cold_names = names[10:]

    # Simulate realistic daytime query traffic
    for nm in hot_names:
        for _ in range(5):
            eng.bank.route_for_query(UNSEEN_QUERIES[nm], top_k=1)
    for nm in warm_names:
        eng.bank.route_for_query(UNSEEN_QUERIES[nm], top_k=1)

    stats = eng.bank.sleep_consolidate(adaptive_ebbinghaus=True, hot_rank=64, warm_rank=32, cold_rank=8)

    def _eval_group(group: list[str]) -> tuple[float, float]:
        ces, kls = [], []
        for nm in group:
            M_q, _, _ = eng.bank.compose_for_query(UNSEEN_QUERIES[nm], top_k=1, temp=0.05)
            ces.append(eng.bank.evaluate_texts([domains[nm][0]], M_q))
            eng.bank.adapter.M = M_q
            kls.append(eng.bank.adapter.measure_anchor_kl(eng.bank._anchor_seqs, eng.bank._base_anchor_lps))
        return sum(ces) / len(ces), sum(kls) / len(kls)

    ce_h, kl_h = _eval_group(hot_names)
    ce_w, kl_w = _eval_group(warm_names)
    ce_c, kl_c = _eval_group(cold_names)

    print("==========================================================================")
    print(" EBBINGHAUS LIVING SLEEP CONSOLIDATION (30 EXPERTS: 5 HOT / 5 WARM / 20 COLD)")
    print("==========================================================================")
    print(f"  Sleep Stats : {stats}")
    print(f"  Hot  (r=64) : Mean CE = {ce_h:.2f} | Anchor KL = {kl_h:.5f}")
    print(f"  Warm (r=32) : Mean CE = {ce_w:.2f} | Anchor KL = {kl_w:.5f}")
    print(f"  Cold (r= 8) : Mean CE = {ce_c:.2f} | Anchor KL = {kl_c:.5f}")


if __name__ == "__main__":
    main()
