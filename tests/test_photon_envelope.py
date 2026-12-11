"""End-to-End Verification of 4-Channel `PhotonContextEnvelope`, Keyed Slot Patching, and HTTP API.

Verifies:
  1. 4-Channel Ingestion (`archive` 20K + `pinned` + `knowledge` + `turn`) + Keyed Slot Patching
     (`server_port: 4010 -> 7020 -> 9085` overwrites stale values structurally) on Qwen2.5-1.5B.
  2. Live HTTP server endpoints `/v1/photon/sessions/ingest` and `/v1/photon/completions` on `ja-250m`.
"""

from __future__ import annotations

import gc
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.core.photon_context import PhotonContextEnvelope
from lueprism.server.openai_server import LuePrismServerState, make_handler
from tests.test_complex_long_context import FILLER
from tests.test_photon_quant_and_context import _run_ids

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def test_envelope_20k_qwen() -> None:
    print("=== [1] 4-Channel Envelope + Keyed Slot Patching (20K Qwen2.5-1.5B) ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    env = PhotonContextEnvelope(system_prompt="You are a precise assistant. Answer accurately from <PIN> records.\n")
    # 20K background archive
    env.ingest("archive", FILLER * 600)
    # Keyed slot patching: 4010 -> 7020 -> 9085 (old conflicting values overwritten in-place!)
    env.ingest("pinned", "Production server port is 4010.", slot_key="server_port")
    env.ingest("pinned", "Production server port is 7020.", slot_key="server_port")
    env.ingest("pinned", "Production server port is 9085.", slot_key="server_port")
    # Cross-doc budget facts pinned in L0_PIN
    env.ingest("pinned", "Server cluster cost is 120 credits.", slot_key="budget_server")
    env.ingest("pinned", "Storage array cost is 80 credits.", slot_key="budget_storage")
    env.ingest("pinned", "Network switch cost is 50 credits.", slot_key="budget_network")
    env.ingest(
        "turn",
        "Question: What is the production server port, and what is the total cost of Server + Storage + Network in credits?\nAnswer:",
        slot_key="__active_turn__",
    )

    compiled = env.compile(tok, chunk_size=16, sink_tokens=16, device="cuda")
    assert compiled.overwritten_keys == ["server_port", "server_port"], f"Unexpected overwrites: {compiled.overwritten_keys}"
    assert "4010" not in compiled.text_rendered and "7020" not in compiled.text_rendered, "Stale slot values should be purged!"

    cache = LuePrismPluginCache.from_adapter(
        ADAPTER_DIR, config=model.config, device="cuda",
        enable_cpu_offload=True, complex_routing=True, hop_depth=2,
        num_sub_queries=4, expand_top_neighbors=2, restored_top_k_chunks=8,
    )
    cache.set_pin_ranges(compiled.pin_spans)
    ans = _run_ids(model, tok, compiled.input_ids, cache, max_new=64)
    kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
    print(f"  Tokens: {compiled.input_ids.shape[1]} | Channels: {compiled.channel_counts} | Overwritten: {compiled.overwritten_keys}")
    print(f"  GPU KV: {kv_mb:.1f} MB | Answer: {ans!r}")
    assert "9085" in ans and "250" in ans, f"Expected 9085 and 250 in answer, got: {ans!r}"
    print("  [PASS] 4-Channel Envelope + Keyed Slot Patching (100% exact at 20K!)")

    del model, cache
    gc.collect()
    torch.cuda.empty_cache()


def test_http_photon_endpoints() -> None:
    print("\n=== [2] Live HTTP API (/v1/photon/sessions/ingest + /v1/photon/completions) ===")
    state = LuePrismServerState((Path(__file__).resolve().parent.parent / "models/ja-250m"), device="cuda")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        base = f"http://127.0.0.1:{port}"
        # 1) Ingest session with keyed slot overwrite
        ingest_payload = json.dumps({
            "session_id": "demo-sess-1",
            "system_prompt": "日本語で簡潔に答えてください。",
            "items": [
                {"channel": "archive", "text": "過去ログ: 異常なし。" * 10},
                {"channel": "pinned", "slot_key": "port", "text": "ポート番号は 4010 です。"},
                {"channel": "pinned", "slot_key": "port", "text": "ポート番号は 9085 です。"},
            ],
        }).encode("utf-8")
        req1 = urllib.request.Request(f"{base}/v1/photon/sessions/ingest", data=ingest_payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req1, timeout=15) as r:
            res1 = json.loads(r.read().decode("utf-8"))
        print(f"  Ingest response: {res1}")
        assert res1["overwritten_keys"] == ["port"]
        assert res1["channel_counts"]["pinned"] == 1

        # 2) Run completion on that session with ONLY the new turn delta!
        cmpl_payload = json.dumps({
            "session_id": "demo-sess-1",
            "turn": "現在のポート番号は？",
            "max_tokens": 64,
            "temperature": 0.0,
        }).encode("utf-8")
        req2 = urllib.request.Request(f"{base}/v1/photon/completions", data=cmpl_payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req2, timeout=15) as r:
            res2 = json.loads(r.read().decode("utf-8"))
        u = res2["usage"]
        print(f"  Completion: {u['completion_tokens']} tok in {u['elapsed_ms']} ms ({u['tokens_per_second']} tok/s) | pin_spans={res2['photon_context']['pin_spans']}")
        assert u["completion_tokens"] == 64
        print("  [PASS] Live HTTP /v1/photon/* Endpoints")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    test_envelope_20k_qwen()
    test_http_photon_endpoints()
    print("\n=== PHOTON ENVELOPE + HTTP E2E: ALL PASS ===")
