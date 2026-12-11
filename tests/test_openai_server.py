"""Live HTTP integration test for LuePrism OpenAI-compatible API server."""

from __future__ import annotations
from pathlib import Path

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from lueprism.server.openai_server import LuePrismServerState, make_handler


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    state = LuePrismServerState(str(Path(__file__).resolve().parent.parent / "models/ja-250m"), device="cuda")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        health = _get(f"{base}/health")
        print("[GET /health]", health)
        assert health["status"] == "ok"

        models = _get(f"{base}/v1/models")
        print("[GET /v1/models]", models["data"][0]["id"])
        assert len(models["data"]) == 1

        # 1) Sampled Japanese chat completion (Temperature 0.8 + Top-p 0.9 + RepPenalty 1.15)
        chat_sampled = _post(
            f"{base}/v1/chat/completions",
            {
                "model": models["data"][0]["id"],
                "messages": [
                    {"role": "user", "content": "日本の温泉街は山間に位置し、古くから多くの人々に親しまれてきた。"}
                ],
                "max_tokens": 64,
                "temperature": 0.8,
                "top_p": 0.9,
                "top_k": 50,
                "repetition_penalty": 1.15,
            },
        )
        print("\n[POST /v1/chat/completions (Sampled T=0.8)]")
        print("  Usage :", chat_sampled["usage"])
        print("  Output:", chat_sampled["choices"][0]["message"]["content"])
        assert chat_sampled["usage"]["completion_tokens"] == 64

        # 2) Ultra-fast Greedy 1-Graph completion (temperature=0.0)
        chat_greedy = _post(
            f"{base}/v1/completions",
            {
                "model": models["data"][0]["id"],
                "prompt": "日本の温泉街は山間に位置し、古くから多くの人々に親しまれてきた。",
                "max_tokens": 128,
                "temperature": 0.0,
            },
        )
        print("\n[POST /v1/completions (Greedy 1-Graph T=0.0)]")
        print("  Usage :", chat_greedy["usage"])
        assert chat_greedy["usage"]["completion_tokens"] == 128

        print("\n=== LuePrism OpenAI API Server Integration Test: ALL PASS ===")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
