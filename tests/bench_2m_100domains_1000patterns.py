"""100-DOMAIN × 10-PATTERN (= 1,000 PATTERNS) REAL-WORLD STRESS TEST on TRUE 2,000,000 Tokens (RTX 5060 Ti).

Tests `LuePrism` across 100 genuinely distinct real-world domains embedded into the 239-paper
(2,000,020-token, 991.8 MB INT8 SSD) arXiv corpus, exercising all 5 complex reasoning modes:
  - Domains 01-20: Exact Multi-Metric Extraction (200)
  - Domains 21-40: 2-Hop Bridge Entity Reasoning (200)
  - Domains 41-60: O(1) Cross-Reference Graph Traversal (200)
  - Domains 61-80: Temporal Contradiction & Supersession Audit (200, including Page-0 errata!)
  - Domains 81-90: Genuine Untouched arXiv Papers across 10 Slices (100)
  - Domains 91-100: Adversarial Anti-Hallucination & Abstention Traps (100)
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

DOMAINS_DIRECT = [
    ("01_Cardiology", "CARD", "mg", "%"), ("02_Oncology", "ONCO", "mg", "%"),
    ("03_Neurology", "NEUR", "ms", "%"), ("04_Robotics", "ROBO", "kg", "ms"),
    ("05_Semiconductor", "SEMI", "W", "mm2"), ("06_EV_Battery", "EVBT", "km", "kWh"),
    ("07_Oceanography", "OCEA", "℃", "PSU"), ("08_Logistics", "LOGI", "日", "TEU"),
    ("09_Manufacturing", "MFGQ", "%", "ppm"), ("10_Enterprise_PM", "EPMX", "億円", "年"),
    ("11_Aviation", "AVIA", "km", "kg"), ("12_Railways", "RAIL", "km", "分"),
    ("13_Agriculture", "AGRI", "kg", "%"), ("14_FoodSafety", "FOOD", "℃", "ppm"),
    ("15_Acoustics", "ACOU", "ms", "%"), ("16_CivilEng", "CIVL", "MPa", "m"),
    ("17_Mining", "MINE", "m", "kg"), ("18_Optics", "OPTI", "ms", "%"),
    ("19_Insurance", "INSU", "万円", "%"), ("20_SportsSci", "SPRT", "ms", "km"),
]

DOMAINS_2HOP = [
    ("21_Codebase", "MODC", "FNK", "ms"), ("22_CyberCVE", "CVEX", "LIB", "ms"),
    ("23_Telecom6G", "BS6G", "ANT", "ms"), ("24_CRISPR", "GENE", "ENZ", "℃"),
    ("25_CloudInfra", "CLD", "SVC", "GB"), ("26_Database", "DBX", "IDX", "ms"),
    ("27_Compiler", "CMP", "OPT", "%"), ("28_Crypto", "CRYP", "HSH", "ms"),
    ("29_DroneSwarm", "DRN", "CTL", "km"), ("30_Satellite", "SAT", "TRN", "Mbps"),
    ("31_NuclearFus", "FUS", "COIL", "T"), ("32_QuantumQC", "QBIT", "GATE", "ms"),
    ("33_SupplyERP", "ERP", "WHSE", "日"), ("34_SmartGrid", "SGRD", "INV", "MW"),
    ("35_PharmaAPI", "PHRM", "CMPD", "mg"), ("36_AutoADAS", "ADAS", "SNSR", "m"),
    ("37_FinTech", "FINT", "LED", "ms"), ("38_BioInfo", "BIOI", "SEQ", "GB"),
    ("39_GameEngine", "GENG", "SHDR", "ms"), ("40_VR_Render", "VRRN", "PIPE", "ms"),
]

DOMAINS_XREF = [
    ("41_Aerospace", "AERO", "Theorem", "K"), ("42_Patents", "PATN", "Section", "%"),
    ("43_TaxLaw", "TAXL", "Section", "%"), ("44_MaritimeLaw", "MRLW", "Section", "万円"),
    ("45_SeismicCode", "SEIS", "Table", "MPa"), ("46_FireSafety", "FIRE", "Table", "℃"),
    ("47_BridgeSpec", "BRDG", "Table", "m"), ("48_PharmaGMP", "PGMP", "Section", "ppm"),
    ("49_ISO_Audit", "ISOA", "Section", "%"), ("50_SpaceDebris", "DEBR", "Theorem", "km"),
    ("51_Thermodyn", "THRM", "Theorem", "K"), ("52_FluidDyn", "FLUD", "Theorem", "MPa"),
    ("53_AcoustStd", "ACST", "Table", "ms"), ("54_GridCode", "GRDC", "Section", "MW"),
    ("55_RailSafety", "RLSF", "Table", "m"), ("56_MedDevice", "MDEV", "Section", "ms"),
    ("57_ChemSafety", "CHMS", "Table", "℃"), ("58_EnvReg", "ENVR", "Section", "ppm"),
    ("59_DataPriv", "PRIV", "Section", "日"), ("60_AirTraffic", "ATRC", "Table", "km"),
]

DOMAINS_CONFLICT = [
    ("61_LegalCont", "LGLC", "万円"), ("62_FinRev", "FINR", "億円"),
    ("63_GamePatch", "GMPH", "%"), ("64_EnergyGrid", "ENRG", "MW"),
    ("65_HistoryArc", "HIST", "年"), ("66_CityBudget", "CITY", "億円"),
    ("67_DrugLabel", "DRGL", "mg"), ("68_SLA_Tier", "SLAT", "ms"),
    ("69_TariffRate", "TARF", "%"), ("70_EmissionCap", "EMIS", "ppm"),
    ("71_CloudPrice", "CLDP", "ドル"), ("72_ShippingFee", "SHPF", "万円"),
    ("73_SalaryBand", "SALB", "万円"), ("74_HousingCode", "HOUS", "m"),
    ("75_BatterySpec", "BATS", "kWh"), ("76_OrbitAlt", "ORBT", "km"),
    ("77_ReactorOut", "REAC", "MW"), ("78_DamCapacity", "DAMC", "m"),
    ("79_LoanRate", "LOAN", "%"), ("80_StockTarget", "STKT", "円"),
]


def build_100domains_1000patterns(base_pages: List[str], manifest: dict) -> Tuple[List[str], List[dict]]:
    pages = list(base_pages)
    n_p = len(pages)
    tests: List[dict] = []

    # 01-20: Direct Multi-Metric (20 × 10 = 200)
    for d_idx, (dom, pfx, u1, u2) in enumerate(DOMAINS_DIRECT):
        for i in range(10):
            p = (d_idx * 11 + i * 43) % n_p
            code = f"{pfx}-{d_idx:02d}{i:02d}"
            v1 = f"{15 + d_idx + i * 2}.{i} {u1}".replace(" %", "%").replace(" 億円", "億円").replace(" 万円", "万円").replace(" 年", "年").replace(" 日", "日").replace(" ℃", "℃").replace(" 分", "分")
            v2 = f"{40 + d_idx + i * 3}.{i} {u2}".replace(" %", "%").replace(" 億円", "億円").replace(" 万円", "万円").replace(" 年", "年").replace(" 日", "日").replace(" ℃", "℃").replace(" 分", "分")
            pages[p] += f"\n【記録 {code}】{dom} 案件 {code} の主要指標Aは {v1}、指標Bは {v2} と確定した。"
            tests.append({"domain": dom, "query": f"{dom} 案件 {code} の主要指標Aと指標Bは？", "expect": [v1, v2], "abstain": False})

    # 21-40: 2-Hop Bridge Entity (20 × 10 = 200)
    for d_idx, (dom, pfx1, pfx2, unit) in enumerate(DOMAINS_2HOP):
        for i in range(10):
            p1 = (d_idx * 7 + i * 21) % n_p
            p2 = (240 + d_idx * 7 + i * 21) % n_p
            c1 = f"{pfx1}-{d_idx:02d}{i:02d}"
            c2 = f"{pfx2}-{d_idx:02d}{i:02d}"
            val = f"{11 + d_idx * 2 + i * 3}.{i} {unit}".replace(" %", "%").replace(" ℃", "℃").replace(" 日", "日")
            pages[p1] += f"\n【接続 {c1}】{dom} の構成要素 {c1} は内部コンポーネント {c2} に依存する。"
            pages[p2] += f"\n【仕様 {c2}】内部コンポーネント {c2} の限界値は {val} に設計されている。"
            tests.append({"domain": dom, "query": f"{dom} の構成要素 {c1} が依存するコンポーネントの限界値は？", "expect": [val], "abstain": False})

    # 41-60: O(1) Cross-Reference Graph (20 × 10 = 200)
    for d_idx, (dom, pfx, ref_kind, unit) in enumerate(DOMAINS_XREF):
        for i in range(10):
            p1 = (d_idx * 9 + i * 19) % n_p
            p2 = (260 + d_idx * 9 + i * 19) % n_p
            code = f"{pfx}-{d_idx:02d}{i:02d}"
            ref_id = f"{300 + d_idx * 10 + i}.1" if ref_kind != "Table" else f"{300 + d_idx * 10 + i}"
            val = f"{55 + d_idx * 3 + i * 4}.{i} {unit}".replace(" %", "%").replace(" 万円", "万円").replace(" 日", "日").replace(" ℃", "℃")
            pages[p1] += f"\n【規定 {code}】{dom} 規格 {code} の基準数値は {ref_kind} {ref_id} を参照せよ。"
            pages[p2] += f"\n【{ref_kind} {ref_id}】当該規格の厳密基準値は {val} と定義されている。"
            tests.append({"domain": dom, "query": f"{dom} 規格 {code} の厳密基準値は？", "expect": [val], "abstain": False})

    # 61-80: Temporal Contradiction & Supersession (20 × 10 = 200, includes Page-0 errata wrap!)
    for d_idx, (dom, pfx, unit) in enumerate(DOMAINS_CONFLICT):
        for i in range(10):
            p_old = (d_idx * 13 + i * 17) % n_p
            p_new = (310 + d_idx * 13 + i * 17) % n_p
            code = f"{pfx}-{d_idx:02d}{i:02d}"
            v_old = f"{100 + d_idx * 5 + i * 7} {unit}".replace(" %", "%").replace(" 万円", "万円").replace(" 億円", "億円").replace(" 円", "円").replace(" 年", "年").replace(" ドル", "ドル")
            v_new = f"{250 + d_idx * 6 + i * 9} {unit}".replace(" %", "%").replace(" 万円", "万円").replace(" 億円", "億円").replace(" 円", "円").replace(" 年", "年").replace(" ドル", "ドル")
            pages[p_old] += f"\n【2024年 v1 初版 {code}】{dom} 対象 {code} の設定値は {v_old} であった。"
            pages[p_new] += f"\n【2026年 v3 改訂・訂正 {code}】{dom} 対象 {code} の設定値は {v_new} へ改訂された（2024年 v1 を訂正）。"
            tests.append({"domain": dom, "query": f"{dom} 対象 {code} の最新の設定値は？", "expect": [v_new], "require_conflict": True, "abstain": False})

    # 81-90: Genuine Untouched Real arXiv Papers (10 slices × 10 = 100)
    for d_idx in range(10):
        dom = f"{81 + d_idx}_RealArXiv_Slice{d_idx + 1}"
        for i in range(10):
            pid = 1 + ((d_idx * 10 + i) * 238) // 99
            p_info = manifest["papers"][pid - 1]
            abs_snip = p_info["abstract_preview"].replace("\n", " ").strip()[:50]
            tests.append({"domain": dom, "query": f"Paper #{pid:04d} の研究内容を要約してください。({abs_snip})", "expect": [f"Paper #{pid:04d}"], "abstain": False})

    # 91-100: Adversarial Anti-Hallucination & Abstention Traps (10 domains × 10 = 100)
    for d_idx in range(10):
        dom = f"{91 + d_idx}_Adversarial_Trap{d_idx + 1}"
        for i in range(10):
            fake = f"GHOST-{d_idx:02d}{i:02d}"
            tests.append({"domain": dom, "query": f"架空案件 {fake} の最新の設定値と限界値は？", "expect": [], "abstain": True})

    assert len(tests) == 1000
    return pages, tests


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== 100-DOMAIN × 10-PATTERN (= 1,000 PATTERNS) on TRUE 2,000,000-Token Context (RTX 5060 Ti) ===", flush=True)

    corpus_text = (DATA_DIR / "corpus_2m.txt").read_text(encoding="utf-8")
    manifest = json.loads((DATA_DIR / "papers_manifest.json").read_text(encoding="utf-8"))

    bank = PhotonL2SSDBank(str(CART_DIR), quant="int8")
    shard_id = next(sid for sid, m in bank.shards.items() if m.slot_key == "real_arxiv_2m")
    meta = bank.shards[shard_id]
    lindex = load_file(str(CART_DIR / "shards" / f"{shard_id}.lindex.safetensors"), device="cpu")
    num_pages = meta.num_pages

    step_c = max(1, len(corpus_text) // num_pages)
    base_pages = [corpus_text[i * step_c : (i + 1) * step_c if i < num_pages - 1 else len(corpus_text)] for i in range(num_pages)]
    pages, tests = build_100domains_1000patterns(base_pages, manifest)
    full_2m_text = "\n".join(pages)
    page_offsets = []
    cur = 0
    for pt in pages:
        page_offsets.append(cur)
        cur += len(pt) + 1

    sidecar_idx, sc_ms = FastInvertedSidecarIndex.build(full_2m_text, surprise_keep_ratio=1.0)
    chapters = build_l3_chapter_map(num_pages, meta.page_slots, meta.l2_slots, num_chapters=16, sidecar_spans=sidecar_idx.spans, source_chars=len(full_2m_text))
    engine = Complex1MContextEngine(bank, shard_id, sidecar_idx, lindex, chapters, lru_cache_pages=64, page_char_offsets=page_offsets)
    print(f"Indexed 2M 100-Domain Corpus: {len(full_2m_text)/1e6:.2f} MB | {len(sidecar_idx.spans):,} spans ({sc_ms:.0f} ms) | Shard={meta.file_bytes/(1024*1024):.1f} MB", flush=True)

    cfg = Qwen2Config(hidden_size=1536, num_attention_heads=12, num_key_value_heads=2, max_position_embeddings=262144)

    class _Stub:
        def __init__(self):
            self.rotary_emb = Qwen2RotaryEmbedding(config=cfg).to(dev)
            self.nope_l2_set = {3, 7, 11, 15}

    stub = _Stub()
    duo = DuoAttentionL2Mask.uniform_top_ratio(16, 2, keep_ratio=0.5, nope_l2_layers=[3, 7, 11, 15])
    vmem = ThreeTierL2VirtualMemory(max_gpu_pages=64, max_ram_pages=256, duo_mask=duo)
    verifier = PostGenNumericVerifier()

    q_dummy = F.normalize(torch.randn(1, 1536, device=dev), dim=-1)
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
            if idx % 5 == 0:
                c_l2, _, m_ms, _ = vmem.mount_pages(bank, stub, shard_id, res["selected_pages"][:8], engine.page_ranges_map, dev, torch.bfloat16)
                mount_latencies.append(m_ms)
                del c_l2
            sim_ans = " ".join(tc["expect"])
            ver = verifier.verify(sim_ans, ev, res["conflicts"])
            ok = grounded and has_all and conf_ok and ver.passed
            if not ok:
                failures.append({
                    "idx": idx,
                    "domain": dom,
                    "query": tc["query"],
                    "reason": f"grounded={grounded}, has_all={has_all}, conf_ok={conf_ok}, ver={ver.passed}, ver_info={ver.ungrounded_numbers}/{ver.cited_superseded}",
                })

        if ok:
            domain_pass[dom] = domain_pass.get(dom, 0) + 1

    total_sec = time.perf_counter() - t_all
    total_passed = sum(domain_pass.values())
    perfect_domains = sum(1 for d, tot in domain_total.items() if domain_pass.get(d, 0) == tot)
    ret_sorted = sorted(ret_latencies)
    p50_ret = statistics.median(ret_sorted)
    p95_ret = ret_sorted[int(0.95 * len(ret_sorted))]
    p99_ret = ret_sorted[int(0.99 * len(ret_sorted))]
    avg_mount = sum(mount_latencies) / max(1, len(mount_latencies))

    # Summarize by mode group (6 groups covering all 100 domains!)
    groups = [
        ("01-20 Direct Multi-Metric (20 domains)", 0, 200),
        ("21-40 2-Hop Bridge        (20 domains)", 200, 400),
        ("41-60 O(1) Cross-Ref      (20 domains)", 400, 600),
        ("61-80 Temporal Conflict   (20 domains)", 600, 800),
        ("81-90 Real arXiv 239      (10 domains)", 800, 900),
        ("91-100 Adversarial Traps  (10 domains)", 900, 1000),
    ]
    print("\n=== 100-DOMAIN × 10-PATTERN (1,000 TESTS) 2,000,000-TOKEN SCORECARD ===", flush=True)
    for gname, lo, hi in groups:
        g_doms = sorted(domain_total.keys())[lo // 10 : hi // 10]
        gp = sum(domain_pass.get(d, 0) for d in g_doms)
        gt = sum(domain_total[d] for d in g_doms)
        print(f"  {gname}: {gp:3d}/{gt:3d} ({gp/gt*100:5.1f}%)")

    print(f"\n  PERFECT DOMAINS:     {perfect_domains}/100 domains at 10/10!")
    print(f"  OVERALL PASS RATE:   {total_passed}/1000 ({total_passed/10.0:.1f}%) in {total_sec:.2f} sec total!")
    print(f"  Retrieval Latency:   P50={p50_ret:.2f} ms | P95={p95_ret:.2f} ms | P99={p99_ret:.2f} ms")
    print(f"  2M SSD/3-Tier Mount: Avg={avg_mount:.2f} ms ({len(mount_latencies)} mounts) | VMem Stats={vmem.stats}")
    if failures:
        print(f"\n  Failures ({len(failures)}):")
        for f in failures[:15]:
            print(f"    - #{f['idx']} [{f['domain']}] {f['query']} -> {f['reason']}")


if __name__ == "__main__":
    main()
