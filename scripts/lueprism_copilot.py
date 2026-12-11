"""LuePrism 1M-Token Memory Co-Processor CLI for ANY Local AI (Ollama Qwen4 / Bonsai / OpenAI / Local HF).

Examples:
  1. Ingest a folder of papers, notes, or source code into a SHA-256-sealed Knowledge Cartridge:
     python scripts/lueprism_copilot.py ingest --name lueprism_docs --dir .

  2. Query with local Ollama (Qwen4 / Bonsai / rtx-coder / rtx-deepseek):
     python scripts/lueprism_copilot.py query --name lueprism_docs --backend ollama --model qwen4 --question "LuePrismの1M KV容量は？"

  3. Query with OpenAI-compatible server:
     python scripts/lueprism_copilot.py query --name lueprism_docs --backend openai --model tsukiakari-1.5b-photon --question "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lueprism.core.local_ai_coprocessor import (
    LuePrismMemoryCoprocessor,
    OllamaBackend,
    OpenAICompatBackend,
)


DEFAULT_ROOT = str(Path(r"cartridges"))


def main() -> None:
    p = argparse.ArgumentParser(description="LuePrism 1M-Token Memory Co-Processor CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a directory or text file into a Knowledge Cartridge")
    p_ing.add_argument("--name", required=True, help="Cartridge name")
    p_ing.add_argument("--dir", default=None, help="Directory to recursively ingest")
    p_ing.add_argument("--file", default=None, help="Single text/markdown file to ingest")
    p_ing.add_argument("--root", default=DEFAULT_ROOT)
    p_ing.add_argument("--keep-ratio", type=float, default=0.85, help="Titans Surprise Gate keep ratio")

    p_q = sub.add_parser("query", help="Query a cartridge with a local AI backend + zero-hallucination verifier")
    p_q.add_argument("--name", required=True, help="Cartridge name")
    p_q.add_argument("--question", required=True, help="User question")
    p_q.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    p_q.add_argument("--model", default="rtx-coder", help="Local AI model name")
    p_q.add_argument("--url", default=None, help="Override API URL")
    p_q.add_argument("--root", default=DEFAULT_ROOT)

    args = p.parse_args()
    cp = LuePrismMemoryCoprocessor(args.root)

    if args.cmd == "ingest":
        if args.dir:
            info = cp.ingest_directory(args.name, args.dir, surprise_keep_ratio=args.keep_ratio)
        elif args.file:
            txt = Path(args.file).read_text(encoding="utf-8", errors="ignore")
            info = cp.ingest_text(args.name, txt, surprise_keep_ratio=args.keep_ratio)
        else:
            raise SystemExit("Specify --dir or --file")
        print(json.dumps(info.__dict__, ensure_ascii=False, indent=2))
        return

    if args.backend == "ollama":
        be = OllamaBackend(model=args.model, host=args.url or "http://127.0.0.1:11434")
    else:
        be = OpenAICompatBackend(model=args.model, base_url=args.url or "http://127.0.0.1:8080/v1")

    res = cp.query(args.name, args.question, backend=be)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
