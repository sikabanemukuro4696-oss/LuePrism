r"""LuePrism OS Local Server (OpenAI-Compatible + Semantic Vector ALU API) & Interactive CLI.

Works seamlessly with `Mini-Hoshiakari`, `星明かり-1B`, and `星明かり-4B` on an 8GB GPU!

HTTP Endpoints (`--host 127.0.0.1 --port 8088`):
  - `GET  /health`                 : Server & model status
  - `GET  /v1/models`              : OpenAI-compatible model listing
  - `POST /v1/chat/completions`    : OpenAI-compatible generation with Auto Top-K Vector Routing!
  - `POST /v1/vector/mint`         : ~290ms zero-backprop Dual Pareto cartridge minting (`KL < 0.005`)
  - `POST /v1/vector/swap`         : ~0.06ms instant unlearning / version hot-swap
  - `GET  /v1/vector/bank`         : List all active/inactive cartridges in the bank
  - `POST /v1/vector/sleep`        : Closed-form Sleep Consolidation (5x compression + 3.2x lower KL!)
  - `POST /v1/vector/save`         : Persist cartridge bank to disk (`.safetensors`)

Interactive CLI Mode (`--cli`):
  - Commands: `/mint <name> <fact>`, `/swap <old> <new> <fact>`, `/sleep [rank]`, `/bank`, `/save <dir>`, `/quit`

Usage:
  python scripts/serve_lueprism_os.py --model-dir models/Hoshiakari-1B-FractalSeiritsu --port 8088
  python scripts/serve_lueprism_os.py --model-dir models/Hoshiakari-1B-FractalSeiritsu --cli
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from lueprism.inference.seiritsu_vector_engine import DEFAULT_TOKENIZER_PATH, SeiritsuVectorEngine

DEFAULT_ANCHORS = [
    "フラクタル構造は四進圧縮により計算量を線形に抑えながら広大な文脈を統合する。",
    "日本語とプログラムコードの両方を扱う場合、語彙効率と局所精密照合の両立が重要になる。",
    "日本の首都は東京であり、四季折々の自然や文化が豊かである。",
    "水は水素原子2個と酸素原子1個から構成される化合物である。",
]


class LuePrismServerState:
    def __init__(self, model_dir: str, tokenizer_path: str, bank_dir: str | None = None) -> None:
        self.model_id = Path(model_dir).name
        self.lock = threading.Lock()
        self.engine = SeiritsuVectorEngine(model_dir, tokenizer_path=tokenizer_path)
        self.engine.bank.fit_anchor_covariance(DEFAULT_ANCHORS)
        if bank_dir and Path(bank_dir).exists():
            n = self.engine.bank.load_bank(bank_dir)
            print(f"[LuePrism OS] Loaded {n} persisted cartridges from {bank_dir}", flush=True)


def make_handler(state: LuePrismServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                ps = state.engine.model.parameter_summary()
                self._send_json(200, {
                    "status": "ok",
                    "model": state.model_id,
                    "total_params": ps["total_params"],
                    "active_cartridges": sum(1 for m in state.engine.bank.metas.values() if m.active),
                })
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": state.model_id, "object": "model", "owned_by": "lueprism"}],
                })
            elif self.path == "/v1/vector/bank":
                with state.lock:
                    items = [m.__dict__ for m in state.engine.bank.metas.values()]
                self._send_json(200, {"count": len(items), "cartridges": items})
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                data = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            if self.path == "/v1/chat/completions":
                msgs: List[Dict[str, str]] = data.get("messages", [])
                prompt = data.get("prompt")
                if not prompt:
                    prompt = "\n".join(m.get("content", "") for m in msgs if m.get("content"))
                max_tok = int(data.get("max_tokens", 48))
                temp = float(data.get("temperature", 0.0))
                top_k = int(data.get("route_top_k", 2))
                stops = data.get("stop")
                if isinstance(stops, str):
                    stops = [stops]

                t0 = time.perf_counter()
                with state.lock:
                    text, routed = state.engine.generate(
                        prompt,
                        max_new_tokens=max_tok,
                        temperature=temp,
                        auto_route_top_k=top_k,
                        stop_strings=stops,
                    )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(200, {
                    "id": f"chatcmpl-lueprism-{int(time.time())}",
                    "object": "chat.completion",
                    "model": state.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "lueprism": {
                        "routed_cartridges": [{"name": n, "weight": round(w, 3)} for n, w in routed],
                        "latency_ms": round(dt_ms, 2),
                    },
                })

            elif self.path == "/v1/vector/mint":
                name = str(data.get("name", f"mem_{int(time.time())}"))
                texts = data.get("texts")
                if isinstance(texts, str):
                    texts = [texts] * 5
                elif not texts and data.get("text"):
                    texts = [str(data["text"])] * 5
                target_kl = float(data.get("target_max_kl", 0.005))
                domain = str(data.get("domain", "custom"))
                with state.lock:
                    meta = state.engine.bank.mint_pareto_cartridge(
                        name=name, train_texts=texts, domain=domain, target_max_kl=target_kl
                    )
                self._send_json(200, {"status": "minted", "cartridge": meta.__dict__})

            elif self.path == "/v1/vector/auto_learn":
                name = str(data.get("name", f"auto_{int(time.time())}"))
                fact = str(data.get("text", ""))
                sim_th = float(data.get("sim_threshold", 0.72))
                beta = float(data.get("dpo_beta", 3.0))
                target_kl = float(data.get("target_max_kl", 0.005))
                with state.lock:
                    meta, superseded = state.engine.bank.auto_learn_fact(
                        name=name, fact_text=fact, sim_threshold=sim_th, dpo_beta=beta, target_max_kl=target_kl
                    )
                self._send_json(200, {"status": "auto_learned", "superseded": superseded, "cartridge": meta.__dict__})

            elif self.path == "/v1/vector/dpo":
                name = str(data.get("name", f"dpo_{int(time.time())}"))
                chosen = str(data.get("chosen", ""))
                rejected = str(data.get("rejected", ""))
                beta = float(data.get("beta", 3.0))
                target_kl = float(data.get("target_max_kl", 0.005))
                with state.lock:
                    meta = state.engine.bank.mint_dpo_cartridge(
                        name=name, chosen_text=chosen, rejected_text=rejected, beta=beta, target_max_kl=target_kl
                    )
                self._send_json(200, {"status": "minted_dpo", "cartridge": meta.__dict__})

            elif self.path == "/v1/vector/swap":
                old_name = str(data.get("remove_name", ""))
                new_name = data.get("add_name")
                new_text = data.get("new_text")
                t0 = time.perf_counter()
                with state.lock:
                    if old_name in state.engine.bank.metas:
                        state.engine.bank.metas[old_name].active = False
                    minted = None
                    if new_name and new_text:
                        meta = state.engine.bank.mint_pareto_cartridge(
                            name=str(new_name),
                            train_texts=[str(new_text)] * 5,
                            domain=str(data.get("domain", "updated")),
                            target_max_kl=float(data.get("target_max_kl", 0.005)),
                        )
                        minted = meta.__dict__
                    elif new_name and str(new_name) in state.engine.bank.metas:
                        state.engine.bank.metas[str(new_name)].active = True
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(200, {"status": "swapped", "removed": old_name, "added": new_name, "minted": minted, "elapsed_ms": round(dt_ms, 2)})

            elif self.path == "/v1/vector/sleep":
                rank = int(data.get("svd_rank", 32))
                prune = bool(data.get("prune_inactive", True))
                with state.lock:
                    stats = state.engine.bank.sleep_consolidate(svd_rank=rank, prune_inactive=prune)
                self._send_json(200, {"status": "consolidated", **stats})

            elif self.path == "/v1/vector/save":
                out_dir = str(data.get("save_dir", r"cartridges/live_vector_bank"))
                with state.lock:
                    info = state.engine.bank.save_bank(out_dir)
                self._send_json(200, {"status": "saved", "save_dir": out_dir, **info})

            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    return Handler


def run_cli(state: LuePrismServerState) -> None:
    print(f"\n=== LuePrism OS Interactive CLI ({state.model_id}) ===")
    print("Commands: /mint <name> <fact> | /swap <old> <new> <fact> | /bank | /save <dir> | /quit\n")
    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line == "/quit":
            break
        if line.startswith("/mint "):
            parts = line.split(" ", 2)
            if len(parts) == 3:
                m = state.engine.bank.mint_pareto_cartridge(parts[1], [parts[2]] * 5, target_max_kl=0.005)
                print(f"[Minted `{m.name}` in {m.mint_time_ms:.0f}ms | CE {m.ce_before:.2f}->{m.ce_after:.2f} | KL={m.anchor_kl:.6f}]")
        elif line.startswith("/swap "):
            parts = line.split(" ", 3)
            if len(parts) == 4:
                if parts[1] in state.engine.bank.metas:
                    state.engine.bank.metas[parts[1]].active = False
                m = state.engine.bank.mint_pareto_cartridge(parts[2], [parts[3]] * 5, target_max_kl=0.005)
                print(f"[Swapped `{parts[1]}` -> `{m.name}` in {m.mint_time_ms:.0f}ms | KL={m.anchor_kl:.6f}]")
        elif line.startswith("/sleep"):
            parts = line.split()
            rk = int(parts[1]) if len(parts) > 1 else 32
            st = state.engine.bank.sleep_consolidate(svd_rank=rk, prune_inactive=True)
            print(f"[Sleep Consolidated {st['consolidated_count']} experts (pruned {st['pruned_count']}) | {st['compression_ratio']}x compression in {st['sleep_time_ms']:.1f}ms]")
        elif line == "/bank":
            for n, m in state.engine.bank.metas.items():
                print(f"  - {n:16s} active={m.active} CE={m.ce_before:.2f}->{m.ce_after:.2f} KL={m.anchor_kl:.6f}")
        elif line.startswith("/save "):
            info = state.engine.bank.save_bank(line.split(" ", 1)[1].strip())
            print(f"[Saved {info['n_cartridges']} cartridges ({info['disk_mb']:.2f} MB)]")
        else:
            out, routed = state.engine.generate(line, max_new_tokens=48, auto_route_top_k=2, stop_strings=["。"])
            r_str = ", ".join(f"{n}:{w:.2f}" for n, w in routed) if routed else "base"
            print(f"Hoshiakari [{r_str}]> {out.strip()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=r"models/Mini-Hoshiakari-Local")
    ap.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER_PATH))
    ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--cli", action="store_true", help="Launch interactive terminal CLI instead of HTTP server")
    args = ap.parse_args()

    state = LuePrismServerState(args.model_dir, args.tokenizer, bank_dir=args.bank_dir)
    if args.cli:
        run_cli(state)
    else:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
        print(f"[LuePrism OS] Serving `{state.model_id}` on http://{args.host}:{args.port} (OpenAI + Vector ALU API)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
