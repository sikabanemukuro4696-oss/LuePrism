r"""Zero-dependency OpenAI-Compatible Inference Server for LuePrism.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions
  POST /v1/completions

Usage:
  python -m lueprism.server.openai_server --model-dir models/ja-250m --port 8000
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
import torch
from tokenizers import Tokenizer

from lueprism.core.photon_context import PhotonContextEnvelope, PhotonSessionStore
from lueprism.core.sampler import SamplingParams
from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine


class LuePrismServerState:
    def __init__(self, model_dir: str | Path, device: str = "cuda") -> None:
        self.model_dir = Path(model_dir)
        self.model_name = f"lueprism/{self.model_dir.name}"
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.lock = threading.Lock()
        self.sessions = PhotonSessionStore()

        t0 = time.perf_counter()
        self.ckpt = load_photon_jp_checkpoint(self.model_dir, device=self.device)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.engine = PhotonJPRecGenEngine(
            self.ckpt, batch_size=1, max_l2_len=128, device=self.device, use_cuda_graph=True
        )
        # Warmup CUDA graph on startup
        dummy = torch.randint(10, 1000, (1, 32), device=self.device)
        _ = self.engine.generate(dummy, max_new_tokens=16)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.load_time_s = time.perf_counter() - t0

    def generate_text(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.15,
    ) -> Dict[str, Any]:
        ids = self.tokenizer.encode(prompt).ids
        if not ids:
            ids = [1]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )

        with self.lock:
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = self.engine.generate(inp, max_new_tokens=max_tokens, sampling=params)[0].tolist()
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t0, 1e-6)

        text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        return {
            "text": text,
            "prompt_tokens": len(ids),
            "completion_tokens": len(out_ids),
            "total_tokens": len(ids) + len(out_ids),
            "elapsed_ms": round(elapsed * 1000.0, 2),
            "tokens_per_second": round(len(out_ids) / elapsed, 1),
        }


def make_handler(state: LuePrismServerState):
    class LuePrismHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass  # quiet access logs

        def do_GET(self) -> None:
            if self.path == "/health":
                gpu = torch.cuda.get_device_name(0) if state.device.startswith("cuda") else "CPU"
                kv_mb = (
                    (state.engine.c_kv_buf.numel() + state.engine.k_rope_buf.numel())
                    * state.engine.c_kv_buf.element_size()
                    / (1024 * 1024)
                )
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "LuePrism",
                        "model": state.model_name,
                        "device": gpu,
                        "mla_kv_mb": round(kv_mb, 3),
                        "load_time_s": round(state.load_time_s, 2),
                    },
                )
                return

            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model_name,
                                "object": "model",
                                "owned_by": "lueprism",
                            }
                        ],
                    },
                )
                return

            if self.path == "/v1/photon/sessions/ingest":
                sid = str(req.get("session_id") or f"sess-{uuid.uuid4().hex[:8]}")
                sys_p = str(req.get("system_prompt", ""))
                items = req.get("items", [])
                env = state.sessions.get_or_create(sid, system_prompt=sys_p)
                try:
                    env.ingest_batch(items)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                compiled = env.compile(state.tokenizer, device="cpu")
                self._send_json(
                    200,
                    {
                        "session_id": sid,
                        "channel_counts": compiled.channel_counts,
                        "pin_spans": compiled.pin_spans,
                        "overwritten_keys": compiled.overwritten_keys,
                        "total_tokens": int(compiled.input_ids.shape[1]),
                    },
                )
                return

            if self.path == "/v1/photon/completions":
                sid = req.get("session_id")
                if sid:
                    env = state.sessions.get_or_create(str(sid), system_prompt=str(req.get("system_prompt", "")))
                else:
                    env = PhotonContextEnvelope(system_prompt=str(req.get("system_prompt", "")))
                if req.get("items"):
                    try:
                        env.ingest_batch(req["items"])
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                if req.get("turn"):
                    env.ingest("turn", str(req["turn"]), slot_key="__active_turn__")
                compiled = env.compile(state.tokenizer, device="cpu")
                res = state.generate_text(
                    compiled.text_rendered,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                )
                self._send_json(
                    200,
                    {
                        "id": f"phcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "photon_completion",
                        "session_id": sid,
                        "model": state.model_name,
                        "choices": [{"index": 0, "text": res["text"], "finish_reason": "length"}],
                        "photon_context": {
                            "channel_counts": compiled.channel_counts,
                            "pin_spans": compiled.pin_spans,
                            "overwritten_keys": compiled.overwritten_keys,
                        },
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                            "elapsed_ms": res["elapsed_ms"],
                            "tokens_per_second": res["tokens_per_second"],
                        },
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            max_tokens = int(req.get("max_tokens", 128))
            temperature = float(req.get("temperature", 0.8))
            top_p = float(req.get("top_p", 0.9))
            top_k = int(req.get("top_k", 50))
            rep_pen = float(req.get("repetition_penalty", 1.15))

            if self.path == "/v1/chat/completions":
                messages: List[Dict[str, str]] = req.get("messages", [])
                prompt = "\n".join(m.get("content", "") for m in messages if m.get("content"))
                stream = bool(req.get("stream", False))
                res = state.generate_text(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                )
                req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunk_payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": res["text"]}, "finish_reason": None}],
                    }
                    done_payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk_payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": state.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["text"]},
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                            "elapsed_ms": res["elapsed_ms"],
                            "tokens_per_second": res["tokens_per_second"],
                        },
                    },
                )
                return

            if self.path == "/v1/completions":
                prompt = str(req.get("prompt", ""))
                res = state.generate_text(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                )
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": state.model_name,
                        "choices": [{"index": 0, "text": res["text"], "finish_reason": "length"}],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                            "elapsed_ms": res["elapsed_ms"],
                            "tokens_per_second": res["tokens_per_second"],
                        },
                    },
                )
                return

            if self.path == "/v1/photon/sessions/ingest":
                sid = str(req.get("session_id") or f"sess-{uuid.uuid4().hex[:8]}")
                sys_p = str(req.get("system_prompt", ""))
                items = req.get("items", [])
                env = state.sessions.get_or_create(sid, system_prompt=sys_p)
                try:
                    env.ingest_batch(items)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                compiled = env.compile(state.tokenizer, device="cpu")
                self._send_json(
                    200,
                    {
                        "session_id": sid,
                        "channel_counts": compiled.channel_counts,
                        "pin_spans": compiled.pin_spans,
                        "overwritten_keys": compiled.overwritten_keys,
                        "total_tokens": int(compiled.input_ids.shape[1]),
                    },
                )
                return

            if self.path == "/v1/photon/completions":
                sid = req.get("session_id")
                if sid:
                    env = state.sessions.get_or_create(str(sid), system_prompt=str(req.get("system_prompt", "")))
                else:
                    env = PhotonContextEnvelope(system_prompt=str(req.get("system_prompt", "")))
                if req.get("items"):
                    try:
                        env.ingest_batch(req["items"])
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)})
                        return
                if req.get("turn"):
                    env.ingest("turn", str(req["turn"]), slot_key="__active_turn__")
                compiled = env.compile(state.tokenizer, device="cpu")
                res = state.generate_text(
                    compiled.text_rendered,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                )
                self._send_json(
                    200,
                    {
                        "id": f"phcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "photon_completion",
                        "session_id": sid,
                        "model": state.model_name,
                        "choices": [{"index": 0, "text": res["text"], "finish_reason": "length"}],
                        "photon_context": {
                            "channel_counts": compiled.channel_counts,
                            "pin_spans": compiled.pin_spans,
                            "overwritten_keys": compiled.overwritten_keys,
                        },
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["total_tokens"],
                            "elapsed_ms": res["elapsed_ms"],
                            "tokens_per_second": res["tokens_per_second"],
                        },
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    return LuePrismHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="LuePrism OpenAI-Compatible API Server")
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent.parent.parent / "models" / "ja-250m"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    print(f"[LuePrism Server] Loading {args.model_dir} on {args.device}...")
    state = LuePrismServerState(args.model_dir, device=args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[LuePrism Server] Ready at http://{args.host}:{args.port} (model={state.model_name})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
