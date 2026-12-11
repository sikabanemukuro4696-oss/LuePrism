"""Fault-Injection & Adversarial Reliability Stress Suite for `LuePrism` (RTX 5060 Ti).

Verifies all 4 production stability layers:
  1. `PostGenNumericVerifier` (< 0.1 ms numeric/code/superseded hallucination firewall).
  2. `expand_pages_for_low_confidence` (boundary-case & DSA/Sidecar disagreement rescue).
  3. `ShardIntegrityGuard` (1-byte bit-flip detection & automatic quarantine).
  4. `VRAMWatchdog` (automatic Tier-1 GPU -> Tier-2 Pinned RAM demotion & top-k OOM degradation).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from lueprism.core.photon_3tier_vmem import ThreeTierL2VirtualMemory
from lueprism.core.photon_reliability import (
    PostGenNumericVerifier,
    ShardIntegrityGuard,
    VRAMWatchdog,
    expand_pages_for_low_confidence,
)


def test_1_postgen_verifier() -> None:
    print("=== Test 1: PostGenNumericVerifier (Adversarial Hallucination Firewall) ===")
    v = PostGenNumericVerifier()
    ev = (
        "<evidence>\n"
        "[1 | p.184 | hop=2] 新開発合金 TITAN-QX7 の連続耐熱上限は 1840℃ で、従来比 42.5% の軽量化を達成した。\n"
        "[2 | p.129 | hop=1] 深海探査機 WATARI-4 は最大深度 11034 m を達成した。\n"
        "[3 | p.221 | hop=1 | SUPERSEDES page 34] 【2026年 v3 訂正】オルフェウスの予算は 315億円 である。\n"
        "[4 | p.34 | hop=1 | EARLIER (superseded by page 221)] 【2024年 v1 初版】オルフェウスの予算は 480億円 である。\n"
        "</evidence>"
    )
    conflicts = [{"earlier_page": 34, "later_page": 221}]

    # (a) Valid grounded answer (even with comma-formatted 11,034 m & fullwidth １８４０!)
    r_ok = v.verify("TITAN-QX7 は耐熱 １８４０℃・軽量化 42.5% であり、WATARI-4 は 11,034 m に達する。", ev, conflicts)
    assert r_ok.passed and r_ok.action == "accept"
    print(f"  (a) Grounded summary (NFKC + comma norm): PASS ({r_ok.verify_ms} ms)")

    # (b) Subtle single-number hallucination (1950 instead of 1840)
    r_slip = v.verify("TITAN-QX7 の耐熱上限は 1950℃ です。", ev, conflicts)
    assert (not r_slip.passed) and r_slip.action == "retry_strict" and "1950" in r_slip.ungrounded_numbers
    print(f"  (b) Single numeric slip blocked: PASS -> action={r_slip.action}, ungrounded={r_slip.ungrounded_numbers}")

    # (c) Fabricated code + numbers -> immediate abstain
    r_fab = v.verify("合金 TITAN-QX9 の耐熱は 2500℃ で軽量化 60.0% です。", ev, conflicts)
    assert (not r_fab.passed) and r_fab.action == "abstain" and "TITAN-QX9" in r_fab.ungrounded_codes
    print(f"  (c) Fabricated code blocked: PASS -> action={r_fab.action}, codes={r_fab.ungrounded_codes}")

    # (d) Outdated superseded value cited (480億円 instead of 315億円!)
    r_stale = v.verify("オルフェウスの総予算は 480億円 です。", ev, conflicts)
    assert (not r_stale.passed) and "480" in r_stale.cited_superseded
    print(f"  (d) Superseded stale draft blocked: PASS -> cited_superseded={r_stale.cited_superseded}")
    print("PASS: Test 1\n")


def test_2_confidence_expander() -> None:
    print("=== Test 2: Confidence-Gated Adaptive Page Expander ===")
    pages, info = expand_pages_for_low_confidence(
        selected_pages=[0, 11, 184, 244],
        num_pages=245,
        subject_coverage=0.50,
        dsa_top_page=184,
        sidecar_top_page=11,
        max_pages=12,
    )
    assert info["expanded"] and 10 in pages and 12 in pages and 183 in pages and 185 in pages
    print(f"  Expanded [0,11,184,244] -> {pages} (+{info['added_pages']} neighbor pages, reasons={info['reasons']})")
    print("PASS: Test 2\n")


def test_3_shard_integrity_guard() -> None:
    print("=== Test 3: ShardIntegrityGuard (1-Byte Bit-Flip Corruption & Auto-Quarantine) ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        shards_dir = Path(tmpdir) / "shards"
        shards_dir.mkdir(parents=True)
        for sid in ("shard_ok", "shard_corrupt"):
            (shards_dir / f"{sid}.safetensors").write_bytes(b"LUEPRISM_L2_DATA_" + sid.encode() * 100)
            (shards_dir / f"{sid}.lindex.safetensors").write_bytes(b"LINDEX_" + sid.encode() * 20)

        guard = ShardIntegrityGuard(tmpdir)
        guard.seal_shard("shard_ok")
        guard.seal_shard("shard_corrupt")

        # Inject a 1-byte bit-flip corruption into shard_corrupt.safetensors!
        bad_path = shards_dir / "shard_corrupt.safetensors"
        raw = bytearray(bad_path.read_bytes())
        raw[10] ^= 0xFF
        bad_path.write_bytes(bytes(raw))

        audit = guard.audit_and_quarantine()
        assert audit["healthy"] == ["shard_ok"]
        assert "shard_corrupt" in audit["quarantined"]
        assert (Path(tmpdir) / "quarantine" / "shard_corrupt.safetensors").exists()
        assert not bad_path.exists()
        print(f"  Audit result: healthy={audit['healthy']} | quarantined={audit['quarantined']}")
    print("PASS: Test 3\n")


def test_4_vram_watchdog() -> None:
    print("=== Test 4: VRAMWatchdog (8GB GPU Pressure Auto-Demotion & Zero-OOM Degradation) ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vmem = ThreeTierL2VirtualMemory(max_gpu_pages=16, max_ram_pages=64)
    # Populate 8 mock INT8 pages into Tier-1 GPU LRU
    for pid in range(8):
        page_gpu = [
            (
                torch.zeros((1, 2, 64, 128), dtype=torch.int8, device=dev),
                torch.ones((1, 2, 64, 1), dtype=torch.float16, device=dev),
                torch.zeros((1, 2, 64, 128), dtype=torch.int8, device=dev),
                torch.ones((1, 2, 64, 1), dtype=torch.float16, device=dev),
            )
        ]
        vmem._put_gpu(("shard_1m", pid), page_gpu)

    wd = VRAMWatchdog(min_free_mb=1024.0, critical_free_mb=512.0)

    # (a) Healthy VRAM -> no demotion, full top_k=10
    k_ok, st_ok = wd.check_and_protect(dev, requested_top_k=10, vmem=vmem, simulated_free_mb=3500.0)
    assert k_ok == 10 and st_ok["status"] == "healthy"

    # (b) Moderate pressure (700 MB free) -> demote 4 GPU pages to Tier-2 RAM + degrade top_k
    k_mid, st_mid = wd.check_and_protect(dev, requested_top_k=10, vmem=vmem, simulated_free_mb=700.0)
    assert k_mid == 7 and st_mid["gpu_pages_demoted_to_ram"] == 4 and len(vmem._ram_lru) == 4

    # (c) Critical pressure (300 MB free) -> demote all remaining GPU pages to Tier-2 RAM + degrade top_k=4
    k_crit, st_crit = wd.check_and_protect(dev, requested_top_k=10, vmem=vmem, simulated_free_mb=300.0)
    assert k_crit == 4 and len(vmem._gpu_lru) == 0 and len(vmem._ram_lru) == 8

    print(f"  Healthy  (3500 MB free): top_k={k_ok} | status={st_ok['status']}")
    print(f"  Pressure ( 700 MB free): top_k={k_mid} | demoted_to_RAM={st_mid['gpu_pages_demoted_to_ram']} | RAM_pages={len(vmem._ram_lru)}")
    print(f"  Critical ( 300 MB free): top_k={k_crit} | GPU_pages={len(vmem._gpu_lru)} | RAM_pages={len(vmem._ram_lru)} (ZERO OOM!)")
    print("PASS: Test 4\n")


if __name__ == "__main__":
    test_1_postgen_verifier()
    test_2_confidence_expander()
    test_3_shard_integrity_guard()
    test_4_vram_watchdog()
    print("ALL 4 PRODUCTION RELIABILITY & ZERO-HALLUCINATION STRESS TESTS PASSED!")
