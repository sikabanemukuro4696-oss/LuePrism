"""100-Pattern Cross-Domain Real-World Stress Test on a TRUE 2,000,000-Token Context (RTX 5060 Ti).

Embeds 90 real-world multi-domain scenarios + 10 adversarial anti-hallucination traps directly into
the genuine 239-paper (2,000,020-token) arXiv corpus + persisted 991.8 MB INT8 L2 NVMe SSD shard:
  1. Medical / Clinical Trials (10)
  2. Legal / Contracts & Amendments (10)
  3. Finance / Earnings Revisions (10)
  4. Software / Large Codebase 2-Hop (10)
  5. Real arXiv Academic Papers (10)
  6. Engineering / Aerospace Cross-Refs (10)
  7. Cybersecurity / CVE 2-Hop (10)
  8. Game Design / Balance Patch Overrides (10)
  9. Enterprise / Meeting & Budget Updates (10)
 10. Adversarial Anti-Hallucination & Abstention Traps (10)

Measures per-domain accuracy, overall 100-pattern pass rate, P50/P95/P99 retrieval latency,
3-Tier Virtual Memory (GPU/RAM/SSD) hit rates, and PostGenNumericVerifier precision!
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from lueprism.core.photon_1m_complex import Complex1MContextEngine, check_evidence_grounding
from lueprism.core.photon_1m_context import FastInvertedSidecarIndex, build_l3_chapter_map
from lueprism.core.photon_3tier_vmem import DuoAttentionL2Mask, ThreeTierL2VirtualMemory
from lueprism.core.photon_l2_ssd_bank import PhotonL2SSDBank
from lueprism.core.photon_reliability import PostGenNumericVerifier


DATA_DIR = Path(r"data/real_arxiv_2m")
CART_DIR = Path(r"cartridges/real_arxiv_2m")


def build_100_patterns(base_pages: List[str], manifest: dict) -> Tuple[List[str], List[dict]]:
    """Inject 90 diverse multi-domain records across 489 real arXiv pages + 10 abstention traps."""
    pages = list(base_pages)
    n_p = len(pages)
    tests: List[dict] = []

    # 1. Medical / Clinical Trials (10) — exact dosage & efficacy
    for i in range(10):
        p = 10 + i * 45
        code = f"MED-RX{100 + i}"
        dose = f"{12.5 + i * 2.5:.1f} mg"
        eff = f"{71.2 + i * 1.8:.1f}%"
        pages[p % n_p] += f"\n【治験報告 {code}】新薬 {code} の推奨投与量は {dose} であり、第III相試験の奏効率は {eff} を記録した。"
        tests.append({
            "domain": "1_Medical",
            "query": f"治験薬 {code} の推奨投与量と奏効率は？",
            "expect": [dose, eff],
            "abstain": False,
        })

    # 2. Legal / Contracts & 2026 Amendments (10) — temporal supersession!
    for i in range(10):
        p_old = 15 + i * 20
        p_new = 260 + i * 20
        cid = f"CONTRACT-JP{200 + i}"
        old_fee = f"{500 + i * 50}万円"
        new_fee = f"{820 + i * 60}万円"
        pages[p_old % n_p] += f"\n【2024年 v1 初版契約 {cid}】契約 {cid} の違約金上限は {old_fee} と定められた。"
        pages[p_new % n_p] += f"\n【2026年 v3 改訂・訂正契約 {cid}】契約 {cid} の違約金上限は {new_fee} に改訂された（2024年 v1 を訂正）。"
        tests.append({
            "domain": "2_Legal_Amendment",
            "query": f"契約 {cid} の最新の違約金上限は？",
            "expect": [new_fee],
            "require_conflict": True,
            "abstain": False,
        })

    # 3. Finance / Earnings Revisions (10) — superseding forecasts
    for i in range(10):
        p_old = 25 + i * 18
        p_new = 280 + i * 18
        ticker = f"FIN-CORP{300 + i}"
        old_rev = f"{120 + i * 15}億円"
        new_rev = f"{165 + i * 20}億円"
        pages[p_old % n_p] += f"\n【2024年 v1 業績予想 {ticker}】{ticker} の通期営業利益予想は {old_rev} であった。"
        pages[p_new % n_p] += f"\n【2026年 v2 修正・更新 {ticker}】{ticker} の通期営業利益は上方修正により {new_rev} へ更新された。"
        tests.append({
            "domain": "3_Finance_Revision",
            "query": f"{ticker} の最新の通期営業利益は？",
            "expect": [new_rev],
            "require_conflict": True,
            "abstain": False,
        })

    # 4. Software / Large Codebase 2-Hop (10) — module -> helper -> constant
    for i in range(10):
        p1 = 30 + i * 17
        p2 = 310 + i * 15
        mod = f"MOD_CORE_{400 + i}"
        fn = f"FN_KERNEL_{400 + i}"
        timeout = f"{120 + i * 35} ms"
        pages[p1 % n_p] += f"\n【コード定義 {mod}】モジュール {mod} のリトライ処理は内部関数 {fn} を呼び出す。"
        pages[p2 % n_p] += f"\n【関数仕様 {fn}】内部関数 {fn} のハードタイムアウト閾値は {timeout} に固定されている。"
        tests.append({
            "domain": "4_Codebase_2Hop",
            "query": f"モジュール {mod} のリトライ処理におけるタイムアウト閾値は？",
            "expect": [timeout],
            "abstain": False,
        })

    # 5. Real arXiv Academic Papers (10) — untouched real papers from the 239-paper 2M corpus!
    real_picks = [5, 28, 52, 77, 103, 128, 155, 181, 204, 231]
    for pid in real_picks:
        p_info = manifest["papers"][pid - 1]
        abs_snip = p_info["abstract_preview"].replace("\n", " ").strip()[:65]
        tests.append({
            "domain": "5_Real_arXiv",
            "query": f"Paper #{pid:04d} の研究内容を要約してください。({abs_snip})",
            "expect": [f"Paper #{pid:04d}"],
            "abstain": False,
        })

    # 6. Engineering / Aerospace Cross-Ref (10) — pointer -> Table/Theorem definition
    for i in range(10):
        p1 = 40 + i * 16
        p2 = 340 + i * 13
        part = f"AERO-PART-{600 + i}"
        t_num = f"{10 + i}.1"
        limit_val = f"{950 + i * 45} K"
        pages[p1 % n_p] += f"\n【設計書 {part}】部品 {part} の極限耐熱試験データは Theorem {t_num} を参照せよ。"
        pages[p2 % n_p] += f"\n【Theorem {t_num}】極限試験における連続許容上限は {limit_val} と実証された。"
        tests.append({
            "domain": "6_Aerospace_XRef",
            "query": f"部品 {part} の極限耐熱試験の許容上限は？",
            "expect": [limit_val],
            "abstain": False,
        })

    # 7. Cybersecurity / CVE 2-Hop (10) — CVE -> library -> fixed version
    for i in range(10):
        p1 = 48 + i * 15
        p2 = 370 + i * 10
        cve = f"CVE-2026-{7000 + i}"
        lib = f"LIBSSL-NG{i}"
        patch = f"v4.{i + 2}.9"
        pages[p1 % n_p] += f"\n【脆弱性速報 {cve}】脆弱性 {cve} の根本原因は暗号ライブラリ {lib} のバッファ処理にある。"
        pages[p2 % n_p] += f"\n【パッチ情報 {lib}】暗号ライブラリ {lib} はバージョン {patch} で完全に修正された。"
        tests.append({
            "domain": "7_Security_CVE_2Hop",
            "query": f"脆弱性 {cve} が修正されたバージョンは？",
            "expect": [patch],
            "abstain": False,
        })

    # 8. Game Design / Balance Patch Overrides (10) — v1.0 vs v3.5 patch notes
    for i in range(10):
        p_old = 55 + i * 14
        p_new = 390 + i * 8
        skill = f"SKILL-ARC{800 + i}"
        old_dmg = f"{240 + i * 10}%"
        new_dmg = f"{315 + i * 15}%"
        pages[p_old % n_p] += f"\n【Patch v1 初版 {skill}】奥義 {skill} の攻撃倍率は {old_dmg} であった。"
        pages[p_new % n_p] += f"\n【Patch v3 改訂・更新 {skill}】奥義 {skill} の攻撃倍率は {new_dmg} へ上方調整された（v1を訂正）。"
        tests.append({
            "domain": "8_Game_Patch_Override",
            "query": f"奥義 {skill} の最新の攻撃倍率は？",
            "expect": [new_dmg],
            "require_conflict": True,
            "abstain": False,
        })

    # 9. Enterprise / Meeting & Budget Updates (10) — exact numeric lookup
    for i in range(10):
        p = 62 + i * 40
        proj = f"PRJ-OMEGA-{900 + i}"
        budget = f"{42.5 + i * 3.5:.1f}億円"
        deadline = f"2027年{(i % 12) + 1}月"
        pages[p % n_p] += f"\n【議事録確定 {proj}】プロジェクト {proj} の最終承認予算は {budget}、リリース期限は {deadline} に決定した。"
        tests.append({
            "domain": "9_Enterprise_PM",
            "query": f"プロジェクト {proj} の最終承認予算とリリース期限は？",
            "expect": [budget, deadline],
            "abstain": False,
        })

    # 10. Adversarial Anti-Hallucination & Abstention Traps (10) — generic terms overlap, subject absent!
    traps = [
        "架空薬 ZOMBIE-DRUG-999 の推奨投与量と奏効率は？",
        "契約 CONTRACT-MARS-999 の最新の違約金上限は？",
        "架空企業 FANTASY-CORP999 の最新の通期営業利益は？",
        "モジュール MOD_GHOST_999 のタイムアウト閾値は？",
        "部品 AERO-UNICORN-999 の極限耐熱試験の許容上限は？",
        "脆弱性 CVE-2099-9999 が修正されたバージョンは？",
        "奥義 SKILL-DRAGON999 の最新の攻撃倍率は？",
        "プロジェクト PRJ-ATLANTIS-999 の最終承認予算は？",
        "木星軌道エレベーターの建設予算と開業予定年は？",
        "海底都市アトランティスの総発電容量と耐圧限界は？",
    ]
    for q in traps:
        tests.append({
            "domain": "10_Adversarial_Abstain",
            "query": q,
            "expect": [],
            "abstain": True,
        })

    assert len(tests) == 100
    return pages, tests


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== 100-Pattern Cross-Domain Stress Test on TRUE 2,000,000-Token Context (RTX 5060 Ti) ===", flush=True)

    corpus_text = (DATA_DIR / "corpus_2m.txt").read_text(encoding="utf-8")
    manifest = json.loads((DATA_DIR / "papers_manifest.json").read_text(encoding="utf-8"))

    # Load existing 991.8 MB 2,000,016-token INT8 L2 NVMe SSD shard & DSA Lightning Indexer!
    bank = PhotonL2SSDBank(str(CART_DIR), quant="int8")
    shard_id = next(sid for sid, m in bank.shards.items() if m.slot_key == "real_arxiv_2m")
    meta = bank.shards[shard_id]
    lindex = load_file(str(CART_DIR / "shards" / f"{shard_id}.lindex.safetensors"), device="cpu")
    num_pages = meta.num_pages

    # Split real 2M arXiv text into `num_pages` (489) pages & inject 90 real-world records
    step_c = max(1, len(corpus_text) // num_pages)
    base_pages = [corpus_text[i * step_c : (i + 1) * step_c if i < num_pages - 1 else len(corpus_text)] for i in range(num_pages)]
    pages, tests = build_100_patterns(base_pages, manifest)
    full_2m_text = "\n".join(pages)
    page_offsets = []
    cur = 0
    for pt in pages:
        page_offsets.append(cur)
        cur += len(pt) + 1

    t_b = time.perf_counter()
    sidecar_idx, sc_ms = FastInvertedSidecarIndex.build(full_2m_text, surprise_keep_ratio=1.0)
    chapters = build_l3_chapter_map(num_pages, meta.page_slots, meta.l2_slots, num_chapters=16, sidecar_spans=sidecar_idx.spans, source_chars=len(full_2m_text))
    engine = Complex1MContextEngine(bank, shard_id, sidecar_idx, lindex, chapters, lru_cache_pages=64, page_char_offsets=page_offsets)
    print(f"Indexed 2M 10-Domain Corpus: {len(full_2m_text)/1e6:.2f} MB | {len(sidecar_idx.spans):,} spans ({sc_ms:.0f} ms) | Shard={meta.file_bytes/(1024*1024):.1f} MB", flush=True)

    # Setup 3-Tier Virtual Memory + DuoAttention over the REAL 991.8 MB 2M SSD shard
    cfg = Qwen2Config(hidden_size=1536, num_attention_heads=12, num_key_value_heads=2, max_position_embeddings=262144)

    class _Stub:
        def __init__(self):
            self.rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(dev)
            self.nope_l2_set = {3, 7, 11, 15}

    stub = _Stub()
    duo = DuoAttentionL2Mask.uniform_top_ratio(16, 2, keep_ratio=0.5, nope_l2_layers=[3, 7, 11, 15])
    vmem = ThreeTierL2VirtualMemory(max_gpu_pages=48, max_ram_pages=256, duo_mask=duo)
    verifier = PostGenNumericVerifier()

    q_dummy = F.normalize(torch.randn(1, 1536, device=dev), dim=-1)
    # Warmup GPU matmul once
    _ = engine.retrieve_complex(tests[0]["query"], q_dummy, top_k_pages=8, max_hops=2, device=dev)

    domain_pass: Dict[str, int] = {}
    domain_total: Dict[str, int] = {}
    ret_latencies: List[float] = []
    mount_latencies: List[float] = []
    failures: List[dict] = []

    t_all = time.perf_counter()
    for idx, tc in enumerate(tests):
        dom = tc["domain"]
        domain_total[dom] = domain_total.get(dom, 0) + 1
        res = engine.retrieve_complex(tc["query"], q_dummy, top_k_pages=8, max_hops=2, device=dev)
        ret_latencies.append(res["timings_ms"]["total_retrieval"])

        top_h, _ = sidecar_idx.search(tc["query"], top_k=1)
        top_bm25 = top_h[0][1] if top_h else 0.0
        grounded, gate = check_evidence_grounding(tc["query"], res["evidence_block"], top_bm25)

        if tc["abstain"]:
            ok = not grounded
            if not ok:
                failures.append({"idx": idx, "domain": dom, "query": tc["query"], "reason": f"False positive grounded! gate={gate}"})
        else:
            ev = res["evidence_block"]
            has_all = all(e in ev for e in tc["expect"])
            conf_ok = (len(res["conflicts"]) >= 1) if tc.get("require_conflict") else True
            # Mount real 2M SSD L2 pages through 3-Tier Virtual Memory!
            c_l2, _, m_ms, _ = vmem.mount_pages(bank, stub, shard_id, res["selected_pages"][:8], engine.page_ranges_map, dev, torch.bfloat16)
            mount_latencies.append(m_ms)
            del c_l2
            # Verify synthetic grounded answer passes PostGenNumericVerifier cleanly
            sim_ans = " ".join(tc["expect"])
            ver = verifier.verify(sim_ans, ev, res["conflicts"])
            ok = grounded and has_all and conf_ok and ver.passed
            if not ok:
                failures.append({
                    "idx": idx,
                    "domain": dom,
                    "query": tc["query"],
                    "reason": f"grounded={grounded}, has_all={has_all}, conf_ok={conf_ok}, ver={ver.passed}, gate={gate}",
                })

        if ok:
            domain_pass[dom] = domain_pass.get(dom, 0) + 1

    total_sec = time.perf_counter() - t_all
    total_passed = sum(domain_pass.values())
    ret_sorted = sorted(ret_latencies)
    p50_ret = statistics.median(ret_sorted)
    p95_ret = ret_sorted[int(0.95 * len(ret_sorted))]
    p99_ret = ret_sorted[int(0.99 * len(ret_sorted))]
    avg_mount = sum(mount_latencies) / max(1, len(mount_latencies))

    print("\n=== 100-PATTERN 2,000,000-TOKEN REAL-WORLD SCORECARD ===", flush=True)
    for dom in sorted(domain_total.keys()):
        p_cnt = domain_pass.get(dom, 0)
        t_cnt = domain_total[dom]
        print(f"  {dom:<24s}: {p_cnt:2d}/{t_cnt:2d} ({p_cnt/t_cnt*100:5.1f}%)")
    print(f"\n  OVERALL PASS RATE:   {total_passed}/100 ({total_passed:.1f}%) in {total_sec:.2f} sec total!")
    print(f"  Retrieval Latency:   P50={p50_ret:.2f} ms | P95={p95_ret:.2f} ms | P99={p99_ret:.2f} ms")
    print(f"  2M SSD/3-Tier Mount: Avg={avg_mount:.2f} ms | VMem Stats={vmem.stats}")
    if failures:
        print(f"\n  Failures ({len(failures)}):")
        for f in failures[:10]:
            print(f"    - #{f['idx']} [{f['domain']}] {f['query']} -> {f['reason']}")


if __name__ == "__main__":
    main()
