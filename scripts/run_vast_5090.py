"""Safe Automated Vast.ai RTX 5090 Runner for LuePrism (with guaranteed auto-destroy).

Workflow:
  1. Searches cheapest reliable RTX 5090 (<= max_price $/hr, high reliability & bandwidth).
  2. Spins up PyTorch/CUDA container with SSH.
  3. Uploads latest `LuePrism` payload, runs selected benchmark mode (Triton enabled!),
     and streams full logs back to local terminal.
  4. ALWAYS destroys the instance in `finally:` so you never get overcharged.

Setup (one-time):
  1. vastai set api-key <YOUR_VAST_API_KEY>
  2. Add your SSH public key in Vast.ai Account -> SSH Keys (or `vastai create ssh-key`).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_vast(args: list[str], capture: bool = True) -> subprocess.CompletedProcess:
    vast_bin = shutil.which("vastai")
    if not vast_bin:
        raise RuntimeError("`vastai` CLI not found in PATH. Run `uv tool install vastai`.")
    return subprocess.run(
        [vast_bin] + args,
        capture_output=capture,
        text=True,
    )


def search_best_offer(gpu_name: str, max_price: float) -> dict:
    query = (
        f"gpu_name={gpu_name} num_gpus=1 rentable=true rented=false "
        f"reliability>0.97 inet_down>300 dph<={max_price} disk_space>=35"
    )
    res = _run_vast(["search", "offers", query, "--order", "dph", "--raw"])
    if res.returncode != 0:
        raise RuntimeError(f"vastai search failed:\n{res.stderr}\n{res.stdout}")
    offers = json.loads(res.stdout)
    if not offers:
        raise RuntimeError(f"No {gpu_name} offers found under ${max_price}/hr.")
    return offers[0]


def build_remote_script(mode: str) -> str:
    skip_dirs = {"models", "external_refs", "__pycache__", ".git", "notebooks"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for dp, _, fns in os.walk(ROOT):
            parts = set(Path(dp).relative_to(ROOT).parts)
            if parts & skip_dirs:
                continue
            for fn in fns:
                if fn.endswith(".pyc"):
                    continue
                full = Path(dp) / fn
                zf.write(full, full.relative_to(ROOT).as_posix())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    if mode == "native-triton":
        body = """
subprocess.run([sys.executable, "/workspace/LuePrism/tests/test_native_1graph.py"], check=True, env=env)
subprocess.run([sys.executable, "/workspace/LuePrism/benchmarks/run_benchmarks.py", "--device", "cuda"], check=True, env=env)
"""
    elif mode == "ja-250m":
        body = """
subprocess.run([sys.executable, "/workspace/LuePrism/tests/test_native_1graph.py"], check=True, env=env)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "safetensors", "tokenizers"], check=True)
code = r'''
import time, torch
from huggingface_hub import snapshot_download
from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine

model_dir = "/workspace/ja-250m"
snapshot_download("ChiTako/unofficial-photon-repro-ja-250m-v4", local_dir=model_dir)
ckpt = load_photon_jp_checkpoint(model_dir, device="cuda")
print(ckpt.summary())

for bsz in [1, 4, 16, 32, 64, 128]:
    prompt = torch.randint(10, 50000, (bsz, 1024), device="cuda")
    eng = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=128, device="cuda", use_cuda_graph=True)
    _ = eng.generate(prompt, max_new_tokens=32)
    c_l2, c_l1 = eng.prefill(prompt)
    eng._carry_l2.copy_(c_l2); eng._carry_l1.copy_(c_l1); eng._out_cursor.zero_()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(8):
        eng._graph.replay()
    torch.cuda.synchronize()
    t_dec = time.perf_counter() - t0
    tps = (bsz * 128) / t_dec
    print(f"[RTX 5090 ja-250m] B={bsz:<3d} | Decode: {tps:10.1f} tok/s ({tps/225.95:6.1f}x vs 225.95) | {t_dec*1000:5.1f} ms")
    del eng; torch.cuda.empty_cache()
'''
subprocess.run([sys.executable, "-c", code], check=True, env=env)
"""
    elif mode == "upcycle-7b-jp-2m":
        body = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "safetensors", "accelerate", "huggingface_hub", "tokenizers"], check=True)
code = r'''
import time, torch
from lueprism.upcycle.stepped_distill import SteppedDistillConfig, run_stepped_distillation
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.converter.adapter import PhotonKVAdapter
from transformers import AutoTokenizer

out_dir = "/workspace/photon_7b_jp_2m"
rep = run_stepped_distillation(
    SteppedDistillConfig(
        student_model_id="Qwen/Qwen2.5-7B-Instruct",
        out_dir=out_dir,
        dataset_path="/workspace/LuePrism/data/jp_photon_teacher_v1.jsonl",
        lora_rank=16,
        seq_len=1024,
        device="cuda",
        dtype="bfloat16",
    ),
    verbose=True,
)
print("=== Stepped Distillation Report ===", rep, flush=True)

tok = AutoTokenizer.from_pretrained(out_dir)
dec = LuePrismNativeHFDecoder(out_dir, max_seq_len=2048, quant="int4_awq", device="cuda", use_cuda_graph=True, adapter_dir=out_dir)
ad = PhotonKVAdapter.from_pretrained(out_dir, device="cuda")
cache = LuePrismPluginCache(num_layers=dec.n_layers, chunk_size=16, sink_tokens=16, recent_window=128, restored_top_k_chunks=12, info_keep_ratio=0.15, adapter=ad)
filler = "定例システム監査ログ：国内拠点の同期ステータスおよび温度指標は正常範囲内である。\\n" * 600
doc = filler + "【2026年極秘規定】特別デジタル環境税の最新税率は12.5%、管轄コードはSAKURA-9914である。\\n" + filler + "\\n質問：特別デジタル環境税の最新税率と管轄コードは？\\n回答："
ids = tok(doc, return_tensors="pt").input_ids.to("cuda")
out_ids, pre_s, tps = dec.generate_long_photon(ids, cache=cache, max_new_tokens=32, eos_token_id=tok.eos_token_id)
ans = tok.decode(out_ids[0], skip_special_tokens=True).strip()
print(f"[RTX 5090 PHOTON-7B-JP-2M] ctx={ids.shape[1]:,} tok | prefill={pre_s:.1f}s | dec={tps:.1f} tok/s | GPU KV={cache.gpu_memory_bytes()/1024**2:.1f} MB | out={ans!r}", flush=True)
'''
subprocess.run([sys.executable, "-c", code], check=True, env=env)
"""
    else:  # ja-8b
        body = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "safetensors", "tokenizers"], check=True)
code = r'''
import time, torch
from huggingface_hub import snapshot_download
from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine

model_dir = "/workspace/ja-8b-a1b"
snapshot_download("ChiTako/unofficial-photon-repro-ja-8b-a1b-v3", local_dir=model_dir)
ckpt = load_photon_jp_checkpoint(model_dir, device="cuda")
print(ckpt.summary())

for bsz in [1, 4, 16, 32]:
    prompt = torch.randint(10, 50000, (bsz, 1024), device="cuda")
    eng = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=256, device="cuda", use_cuda_graph=True)
    _ = eng.generate(prompt, max_new_tokens=32)
    c_l2, c_l1 = eng.prefill(prompt)
    eng._carry_l2.copy_(c_l2); eng._carry_l1.copy_(c_l1); eng._out_cursor.zero_()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(8):
        eng._graph.replay()
    torch.cuda.synchronize()
    t_dec = time.perf_counter() - t0
    tps = (bsz * 128) / t_dec
    kv_mb = (eng.c_kv_buf.numel() + eng.k_rope_buf.numel()) * eng.c_kv_buf.element_size() / (1024**2)
    print(f"[RTX 5090 ja-8b-a1b] B={bsz:<2d} | Decode: {tps:9.1f} tok/s ({t_dec*1000:5.1f} ms) | MLA KV: {kv_mb:.2f} MB")
    del eng; torch.cuda.empty_cache()
'''
subprocess.run([sys.executable, "-c", code], check=True, env=env)
"""

    return f'''import base64, io, os, subprocess, sys, zipfile, torch
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    if cap[0] >= 12 and "cu128" not in (torch.__version__ or "") and "cu130" not in (torch.__version__ or ""):
        print(f"Upgrading PyTorch for Blackwell sm_{{cap[0]}}{{cap[1]}}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torch", "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
        os.execv(sys.executable, [sys.executable] + sys.argv)

print("=== Vast.ai Remote GPU Environment ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, flush=True)
try:
    import triton
    print("Triton:", triton.__version__, flush=True)
except Exception:
    print("Triton: not preinstalled", flush=True)

DEST = "/workspace/LuePrism"
os.makedirs(DEST, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{b64}")), "r") as zf:
    zf.extractall(DEST)
env = os.environ.copy()
env["PYTHONPATH"] = DEST
{body}
print("=== Vast.ai Run Complete ===", flush=True)
'''


def wait_for_ssh(instance_id: int, timeout_s: int = 300) -> tuple[str, int]:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        res = _run_vast(["show", "instance", str(instance_id), "--raw"])
        if res.returncode == 0:
            info = json.loads(res.stdout)
            if isinstance(info, list):
                info = info[0]
            status = info.get("actual_status")
            host = info.get("ssh_host")
            port = info.get("ssh_port")
            if status == "running" and host and port:
                # Verify SSH responds
                chk = subprocess.run(
                    [
                        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=5",
                        "-p", str(port), f"root@{host}", "echo READY",
                    ],
                    capture_output=True, text=True,
                )
                if chk.returncode == 0 and "READY" in chk.stdout:
                    return str(host), int(port)
        time.sleep(5)
    raise TimeoutError(f"Instance {instance_id} did not become SSH-ready within {timeout_s}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe auto-destroy Vast.ai RTX 5090 benchmark runner")
    parser.add_argument("--gpu", default="RTX_5090", help="Vast.ai gpu_name (e.g. RTX_5090, H100_SXM, A100_SXM4)")
    parser.add_argument("--mode", default="upcycle-7b-jp-2m", choices=["native-triton", "ja-250m", "ja-8b", "upcycle-7b-jp-2m"])
    parser.add_argument("--max-price", type=float, default=0.75, help="Max $/hr guard")
    parser.add_argument("--download-dir", default=str(ROOT / "models" / "photon_7b_jp_2m"), help="Local dir to save upcycled artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Only search cheapest offer without renting")
    args = parser.parse_args()

    offer = search_best_offer(args.gpu, args.max_price)
    offer_id = offer["id"]
    dph = offer.get("dph_total", offer.get("dph_base", 0.0))
    print(f"[Vast.ai] Best offer: id={offer_id} | GPU={offer.get('gpu_name')} | ${dph:.3f}/hr | DL={offer.get('inet_down',0):.0f} Mbps")
    if args.dry_run:
        return

    instance_id = None
    tmp_script = None
    try:
        res = _run_vast([
            "create", "instance", str(offer_id),
            "--image", "vastai/pytorch",
            "--disk", "70",
            "--ssh", "--direct",
            "--raw",
        ])
        if res.returncode != 0:
            raise RuntimeError(f"create instance failed:\n{res.stderr}\n{res.stdout}")
        created = json.loads(res.stdout)
        instance_id = int(created["new_contract"])
        print(f"[Vast.ai] Created instance {instance_id}. Waiting for SSH ready...")

        host, port = wait_for_ssh(instance_id)
        print(f"[Vast.ai] SSH ready at root@{host}:{port}. Uploading LuePrism payload...")

        script_src = build_remote_script(args.mode)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script_src)
            tmp_script = tf.name

        subprocess.run(
            ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(port), tmp_script, f"root@{host}:/workspace/run_lueprism.py"],
            check=True,
        )
        print(f"[Vast.ai] Executing mode={args.mode} on {args.gpu}...", flush=True)
        subprocess.run(
            [
                "ssh", "-o", "StrictHostKeyChecking=no", "-p", str(port), f"root@{host}",
                "if [ -x /venv/main/bin/python ]; then /venv/main/bin/python /workspace/run_lueprism.py; else python3 /workspace/run_lueprism.py; fi",
            ],
            check=True,
        )
        if args.mode == "upcycle-7b-jp-2m":
            dl_dir = Path(args.download_dir)
            dl_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Vast.ai] Downloading PHOTON adapter + AWQ scales + report to {dl_dir}...", flush=True)
            for fname in ("photon_adapter.safetensors", "awq_scales.safetensors", "photon_config.json", "stepped_distill_report.json"):
                subprocess.run(
                    ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(port), f"root@{host}:/workspace/photon_7b_jp_2m/{fname}", str(dl_dir / fname)],
                    check=False,
                )
    finally:
        if tmp_script and os.path.exists(tmp_script):
            os.remove(tmp_script)
        if instance_id is not None:
            print(f"[Vast.ai] Auto-destroying instance {instance_id} to stop billing...", flush=True)
            vast_bin = shutil.which("vastai")
            d_res = subprocess.run(
                [vast_bin, "destroy", "instance", str(instance_id)],
                input="y\n",
                capture_output=True,
                text=True,
            )
            print(f"[Vast.ai] Destroy output: {d_res.stdout.strip()} {d_res.stderr.strip()}", flush=True)


if __name__ == "__main__":
    main()
