"""Unified CLI entry point for LuePrism (`python -m lueprism ...`).

Subcommands:
  serve    Start OpenAI-compatible API server
  convert  Fast-convert any Hugging Face LLM into a PHOTON-calibrated adapter sidecar
  upcycle  Create a new PHOTON-Native, INT4-QAT-optimized model from a pretrained base
  plan     Compute VRAM/KV/GPU deployment plan for frontier-class (35B-671B) PHOTON models
  inspect  Inspect a `.photon` v1 container or `photon-jp` checkpoint directory
  bench    Run the local 100x performance regression gate
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="lueprism", description="LuePrism PHOTON Inference Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible API server")
    p_serve.add_argument("--model-dir", default=str(ROOT / "models" / "ja-250m"))
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--device", default="cuda")

    p_conv = sub.add_parser("convert", help="Fast-convert a Hugging Face LLM into a PHOTON KV adapter")
    p_conv.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    p_conv.add_argument("--out", required=True, help="Output directory for photon_adapter.safetensors + photon_config.json")
    p_conv.add_argument("--chunk-size", type=int, default=16)
    p_conv.add_argument("--seq-len", type=int, default=1024)
    p_conv.add_argument("--samples", type=int, default=4)
    p_conv.add_argument("--steps", type=int, default=160)
    p_conv.add_argument("--lr", type=float, default=0.05)
    p_conv.add_argument("--base-top-k", type=int, default=8)
    p_conv.add_argument("--calib-file", default=None)
    p_conv.add_argument("--device", default="cuda")
    p_conv.add_argument("--dtype", default="bfloat16")
    p_conv.add_argument(
        "--streaming",
        action="store_true",
        help="Use 1-layer-at-a-time GPU streaming conversion (for 7B-671B frontier models)",
    )

    p_plan = sub.add_parser("plan", help="Plan VRAM/KV/GPU deployment for frontier PHOTON models")
    p_plan.add_argument(
        "--preset",
        default="all",
        help="Preset name: all, qwen-35b-a3b, llama3-70b, qwen-235b-a22b, deepseek-v3-671b",
    )
    p_plan.add_argument("--context", type=int, default=1_000_000, help="Target context length in tokens")
    p_plan.add_argument("--quant", default="int4_awq", choices=["int4_awq", "fp8", "bf16"])
    p_plan.add_argument("--keep-ratio", type=float, default=0.15, help="Information-density keep ratio")

    p_upc = sub.add_parser("upcycle", help="Create a new PHOTON-Native INT4-QAT model via Compression-Aware Distillation")
    p_upc.add_argument("--model", required=True, help="Base Hugging Face model ID or local path")
    p_upc.add_argument("--out", required=True, help="Output directory for the new PHOTON-Upcycled model")
    p_upc.add_argument("--init-adapter", default=None, help="Optional existing adapter dir with awq_scales.safetensors")
    p_upc.add_argument("--rank", type=int, default=16, help="QAT-LoRA rank")
    p_upc.add_argument("--steps", type=int, default=40, help="Compression-Aware + QAT distillation steps")
    p_upc.add_argument("--seq-len", type=int, default=512)
    p_upc.add_argument("--lr", type=float, default=2e-4)
    p_upc.add_argument("--calib-file", default=None)
    p_upc.add_argument("--device", default="cuda")

    p_insp = sub.add_parser("inspect", help="Inspect a `.photon` file or `photon-jp` checkpoint dir")
    p_insp.add_argument("path", help="Path to `.photon` file or checkpoint directory")

    sub.add_parser("bench", help="Run local 100x performance regression gate")

    args = parser.parse_args()

    if args.cmd == "serve":
        sys.argv = [
            "lueprism.server.openai_server",
            "--model-dir", args.model_dir,
            "--host", args.host,
            "--port", str(args.port),
            "--device", args.device,
        ]
        from lueprism.server.openai_server import main as serve_main

        serve_main()
    elif args.cmd == "convert":
        if args.streaming:
            from lueprism.frontier.streaming_converter import StreamingConvertConfig, stream_convert_hf_to_photon

            stream_convert_hf_to_photon(
                StreamingConvertConfig(
                    model_id=args.model,
                    out_dir=args.out,
                    chunk_size=args.chunk_size,
                    seq_len=args.seq_len,
                    num_samples=args.samples,
                    distill_steps=args.steps,
                    lr=args.lr,
                    base_top_k=args.base_top_k,
                    calib_file=args.calib_file,
                    device=args.device,
                    dtype=args.dtype,
                )
            )
        else:
            from lueprism.converter.photon_converter import ConvertConfig, convert_hf_to_photon_adapter

            convert_hf_to_photon_adapter(
                ConvertConfig(
                    model_id=args.model,
                    out_dir=args.out,
                    chunk_size=args.chunk_size,
                    seq_len=args.seq_len,
                    num_samples=args.samples,
                    distill_steps=args.steps,
                    lr=args.lr,
                    base_top_k=args.base_top_k,
                    calib_file=args.calib_file,
                    device=args.device,
                    dtype=args.dtype,
                )
            )
    elif args.cmd == "plan":
        from lueprism.frontier.frontier_planner import FRONTIER_PRESETS, plan_frontier_deployment

        names = list(FRONTIER_PRESETS.keys()) if args.preset == "all" else [args.preset]
        for name in names:
            if name not in FRONTIER_PRESETS:
                raise SystemExit(f"Unknown preset '{name}'. Available: {list(FRONTIER_PRESETS.keys())}")
            plan = plan_frontier_deployment(
                FRONTIER_PRESETS[name],
                target_context_tokens=args.context,
                quant_mode=args.quant,
                info_keep_ratio=args.keep_ratio,
            )
            print(plan.summary())
            print()
    elif args.cmd == "upcycle":
        from lueprism.upcycle.photon_upcycler import UpcycleConfig, upcycle_to_photon_model

        upcycle_to_photon_model(
            UpcycleConfig(
                base_model_id=args.model,
                out_dir=args.out,
                init_adapter_dir=args.init_adapter,
                lora_rank=args.rank,
                steps=args.steps,
                seq_len=args.seq_len,
                lr=args.lr,
                calib_file=args.calib_file,
                device=args.device,
            )
        )
    elif args.cmd == "inspect":
        p = Path(args.path)
        if p.is_file() and p.suffix == ".photon":
            from lueprism.loaders.photon_container import inspect_photon_container

            print(inspect_photon_container(p).summary())
        else:
            from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint

            print(load_photon_jp_checkpoint(p, device="cpu", load_weights=False).summary())
    elif args.cmd == "bench":
        res = subprocess.run([sys.executable, str(ROOT / "tests" / "verify_100x_gate.py")])
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()
