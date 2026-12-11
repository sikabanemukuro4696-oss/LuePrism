"""Safe Auto-Delete Google Cloud (GCP) Spot GPU Runner for LuePrism.

Uses your Google AI Ultra monthly $100 GCP credit to spin up dedicated
Spot L4 (24GB, ~$0.30/hr) or Spot A100 (40GB, ~$1.10/hr) VMs without
Colab 503 capacity limits — and ALWAYS deletes the VM in `finally:`.

One-time setup:
  1. Claim monthly $100 credit in Google AI Studio (left menu) / Google Developer Program.
  2. Link the credit to your GCP project billing account.
  3. Install Google Cloud CLI (`gcloud`), then run:
       gcloud auth login
       gcloud config set project <YOUR_PROJECT_ID>
       gcloud services enable compute.googleapis.com
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GPU_PRESETS = {
    "L4": {
        "machine_type": "g2-standard-4",
        "accelerator": "type=nvidia-l4,count=1",
        "zone": "us-central1-a",
    },
    "A100": {
        "machine_type": "a2-highgpu-1g",
        "accelerator": "type=nvidia-tesla-a100,count=1",
        "zone": "us-central1-a",
    },
    "A100_80GB": {
        "machine_type": "a2-ultragpu-1g",
        "accelerator": None,  # Built into a2-ultragpu-1g (1x A100 80GB)
        "zone": "us-central1-a",
    },
    "H100": {
        "machine_type": "a3-highgpu-1g",
        "accelerator": None,  # Built into a3-highgpu-1g (1x H100 80GB)
        "zone": "us-central1-a",
    },
}


def _find_gcloud() -> str:
    candidates = [
        shutil.which("gcloud"),
        shutil.which("gcloud.cmd"),
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin" / "gcloud.cmd"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("`gcloud` CLI not found. Install Google Cloud SDK first.")


def _gcloud(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    bin_path = _find_gcloud()
    return subprocess.run([bin_path] + args, check=check)


def build_payload(mode: str) -> str:
    skip_top_dirs = {
        "models",
        "external_refs",
        ".git",
        "notebooks",
        ".venv",
        "cartridges",
        "runs",
        ".pytest_cache",
    }
    skip_subpaths = {
        ("data", "real_arxiv_2m"),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for dp, _, fns in os.walk(ROOT):
            rel_parts = Path(dp).relative_to(ROOT).parts
            if rel_parts and (rel_parts[0] in skip_top_dirs or "__pycache__" in rel_parts):
                continue
            if len(rel_parts) >= 2 and (rel_parts[0], rel_parts[1]) in skip_subpaths:
                continue
            for fn in fns:
                if fn.endswith((".pyc", ".safetensors", ".bin", ".pt", ".pth")):
                    continue
                full = Path(dp) / fn
                if full.stat().st_size > 20 * 1024 * 1024:
                    continue
                zf.write(full, full.relative_to(ROOT).as_posix())
        # Include compact pruned 49K vocab + keep_ids remap for Seiritsu / Fractal Seiritsu modes
        vocab_49k = ROOT / "models" / "hoshiakari_vocab_49k"
        if (mode.startswith("seiritsu") or mode.startswith("fractal-seiritsu")) and vocab_49k.exists():
            for fn in ("tokenizer.json", "vocab_remap.json"):
                fp = vocab_49k / fn
                if fp.exists():
                    zf.write(fp, fp.relative_to(ROOT).as_posix())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    if mode == "native-triton":
        body = """
subprocess.run([sys.executable, "/tmp/LuePrism/tests/test_native_1graph.py"], check=True, env=env)
subprocess.run([sys.executable, "/tmp/LuePrism/benchmarks/run_benchmarks.py", "--device", "cuda"], check=True, env=env)
"""
    elif mode == "upcycle-7b-jp-2m":
        body = """
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "huggingface_hub", "tokenizers"], check=True)
code = r'''
import time, torch
from pathlib import Path
from lueprism.upcycle.stepped_distill import SteppedDistillConfig, run_stepped_distillation
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.converter.adapter import PhotonKVAdapter
from transformers import AutoTokenizer

out_dir = "/tmp/photon_7b_jp_2m"
rep = run_stepped_distillation(
    SteppedDistillConfig(
        student_model_id="Qwen/Qwen2.5-7B-Instruct",
        out_dir=out_dir,
        dataset_path="/tmp/LuePrism/data/jp_photon_teacher_v1.jsonl",
        lora_rank=16,
        seq_len=1024,
        device="cuda",
        dtype="bfloat16",
    ),
    verbose=True,
)
print("=== Stepped Distillation Report ===", rep, flush=True)

# Verify 2M-token (or 256K quick cloud gate) 6-Tier PHOTON KV + AWQ INT4 on the upcycled 7B!
tok = AutoTokenizer.from_pretrained(out_dir)
dec = LuePrismNativeHFDecoder(out_dir, max_seq_len=2048, quant="int4_awq", device="cuda", use_cuda_graph=True, adapter_dir=out_dir)
ad = PhotonKVAdapter.from_pretrained(out_dir, device="cuda")
cache = LuePrismPluginCache(num_layers=dec.n_layers, chunk_size=16, sink_tokens=16, recent_window=128, restored_top_k_chunks=12, info_keep_ratio=0.15, adapter=ad)
filler = "定例システム監査ログ：国内拠点の同期ステータスおよび温度指標は正常範囲内である。\\n" * 600
doc = filler + "【2026年極秘規定】特別デジタル環境税の最新税率は12.5%、管轄コードはSAKURA-9914である。\\n" + filler + "\\n質問：特別デジタル環境税の最新税率と管轄コードは？\\n回答："
ids = tok(doc, return_tensors="pt").input_ids.to("cuda")
out_ids, pre_s, tps = dec.generate_long_photon(ids, cache=cache, max_new_tokens=32, eos_token_id=tok.eos_token_id)
ans = tok.decode(out_ids[0], skip_special_tokens=True).strip()
print(f"[PHOTON-7B-JP-2M Cloud Verify] ctx={ids.shape[1]:,} tok | prefill={pre_s:.1f}s | dec={tps:.1f} tok/s | GPU KV={cache.gpu_memory_bytes()/1024**2:.1f} MB | out={ans!r}", flush=True)
'''
subprocess.run([sys.executable, "-c", code], check=True, env=env)
"""
    elif mode == "photon-3level-pilot50m":
        body = """
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "python3-dev"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "datasets", "huggingface_hub", "tokenizers"], check=True)
out_dir = "/tmp/tomoshibi_3level_pilot50m_v2"
env["LUEPRISM_GCS_SYNC"] = "gs://lueprism-photon-ckpts/pilot50m_v2"
subprocess.run([
    sys.executable, "/tmp/LuePrism/scripts/train_tomoshibi_3level_cloud.py",
    "--pilot-50m",
    "--backbone", "Qwen/Qwen2.5-1.5B",
    "--output-dir", out_dir,
    "--use-hf-stream", "--hf-dataset", "HuggingFaceFW/fineweb-2", "--hf-config", "jpn_Jpan",
    "--use-teacher-kd", "--kd-weight", "0.5", "--rec-weight", "0.2",
    "--seq-len", "2048", "--micro-batch", "4", "--grad-accum", "16",
    "--no-grad-ckpt", "--log-every", "10", "--eval-every", "50", "--save-every", "150",
], check=True, env=env)
subprocess.run(["gcloud", "storage", "rsync", "-r", out_dir, "gs://lueprism-photon-ckpts/pilot50m_v2/final"], check=False)
eval_out = subprocess.run([
    sys.executable, "/tmp/LuePrism/tests/eval_tomoshibi_photon_native.py",
    "--photon-dir", out_dir,
    "--backbone", "Qwen/Qwen2.5-1.5B",
    "--fineweb-val-docs", "16",
    "--needle-lengths", "2048,4096",
], check=True, env=env, capture_output=True, text=True)
print(eval_out.stdout, flush=True)
with open(os.path.join(out_dir, "eval_report.json"), "w", encoding="utf-8") as f:
    f.write(eval_out.stdout)
subprocess.run(["gcloud", "storage", "cp", os.path.join(out_dir, "eval_report.json"), "gs://lueprism-photon-ckpts/pilot50m_v2/eval_report.json"], check=False)
"""
    elif mode == "photon-3level-scale":
        body = """
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "python3-dev"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "datasets", "huggingface_hub", "tokenizers"], check=True)
out_dir = "/tmp/tomoshibi_3level_scale_v2"
resume_dir = "/tmp/resume_ckpt"
os.makedirs(resume_dir, exist_ok=True)
# Prefer resuming from scale_v2/latest_ckpt if preempted; otherwise warm-start from pilot50m_v2/final!
r1 = subprocess.run(["gcloud", "storage", "rsync", "-r", "gs://lueprism-photon-ckpts/scale_v2/latest_ckpt", resume_dir], check=False)
if not os.path.exists(os.path.join(resume_dir, "model.safetensors")):
    subprocess.run(["gcloud", "storage", "rsync", "-x", ".*_done/.*|latest_ckpt/.*", "-r", "gs://lueprism-photon-ckpts/pilot50m_v2/final", resume_dir], check=True)
env["LUEPRISM_GCS_SYNC"] = "gs://lueprism-photon-ckpts/scale_v2"
cmd = [
    sys.executable, "/tmp/LuePrism/scripts/train_tomoshibi_3level_cloud.py",
    "--backbone", "Qwen/Qwen2.5-1.5B",
    "--resume-from", resume_dir,
    "--output-dir", out_dir,
    "--use-hf-stream", "--hf-dataset", "HuggingFaceFW/fineweb-2", "--hf-config", "jpn_Jpan",
    "--use-teacher-kd", "--kd-weight", "0.5", "--rec-weight", "0.2",
    "--stage1-tokens", "0",
    "--stage2-tokens", "500000000",
    "--stage3-tokens", "80000000",
    "--stage4-sft-jsonl", "/tmp/LuePrism/data/photon_native_train_v5.jsonl",
    "--stage4-tokens", "4000000",
    "--seq-len", "2048", "--stage3-seq-len", "8192",
    "--micro-batch", "4", "--grad-accum", "16",
    "--no-grad-ckpt", "--log-every", "20", "--eval-every", "100", "--save-every", "250",
]
subprocess.run(cmd, check=True, env=env)
subprocess.run(["gcloud", "storage", "rsync", "-r", out_dir, "gs://lueprism-photon-ckpts/scale_v2/final"], check=False)
eval_out = subprocess.run([
    sys.executable, "/tmp/LuePrism/tests/eval_tomoshibi_photon_native.py",
    "--photon-dir", out_dir,
    "--backbone", "Qwen/Qwen2.5-1.5B",
    "--fineweb-val-docs", "24",
    "--jmmlu-full", "--jmmlu-max", "200",
    "--needle-lengths", "2048,4096,8192",
], check=True, env=env, capture_output=True, text=True)
print(eval_out.stdout, flush=True)
with open(os.path.join(out_dir, "eval_report.json"), "w", encoding="utf-8") as f:
    f.write(eval_out.stdout)
subprocess.run(["gcloud", "storage", "cp", os.path.join(out_dir, "eval_report.json"), "gs://lueprism-photon-ckpts/scale_v2/eval_report.json"], check=False)
"""
    elif mode == "photon-3level-stageA":
        body = """
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "python3-dev"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "datasets", "huggingface_hub", "tokenizers"], check=True)
out_dir = "/tmp/tomoshibi_3level_stageA_7b"
resume_dir = "/tmp/resume_ckpt"
os.makedirs(resume_dir, exist_ok=True)
# Prefer resuming from stageA_7b_kd/latest_ckpt if Spot preempted; else warm-start clean pre-SFT weights from scale_v2/stage3_longctx_done!
subprocess.run(["gcloud", "storage", "rsync", "-r", "gs://lueprism-photon-ckpts/stageA_7b_kd/latest_ckpt", resume_dir], check=False)
if not os.path.exists(os.path.join(resume_dir, "model.safetensors")):
    # Copy ONLY model + tokenizer weights (exclude training_state.pt so Stage A starts fresh 7B KD cosine LR!)
    subprocess.run(["gcloud", "storage", "rsync", "-x", "training_state\\.pt$", "-r", "gs://lueprism-photon-ckpts/scale_v2/stage3_longctx_done", resume_dir], check=True)
env["LUEPRISM_GCS_SYNC"] = "gs://lueprism-photon-ckpts/stageA_7b_kd"
env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
cmd = [
    sys.executable, "/tmp/LuePrism/scripts/train_tomoshibi_3level_cloud.py",
    "--backbone", "Qwen/Qwen2.5-1.5B",
    "--teacher-model", "Qwen/Qwen3-14B",
    "--resume-from", resume_dir,
    "--output-dir", out_dir,
    "--use-hf-stream", "--use-multidomain-mix",
    "--use-teacher-kd", "--ce-weight", "0.5", "--kd-weight", "1.0", "--rec-weight", "0.2", "--div-weight", "0.3",
    "--unroll-soft-weight", "0.0", "--loss-chunk-size", "2048",
    "--kd-topk", "64", "--kd-every", "3", "--compile-model", "--async-prefetch",
    "--stage1-tokens", "0",
    "--stage2-tokens", "600000000",
    "--stage3-tokens", "60000000",
    "--stage2-lr", "1.2e-4",
    "--seq-len", "2048", "--stage3-seq-len", "8192",
    "--micro-batch", "4", "--grad-accum", "16",
    "--no-grad-ckpt", "--log-every", "20", "--eval-every", "200", "--save-every", "200",
]
subprocess.run(cmd, check=True, env=env)
subprocess.run(["gcloud", "storage", "rsync", "-r", out_dir, "gs://lueprism-photon-ckpts/stageA_7b_kd/final"], check=False)
eval_out = subprocess.run([
    sys.executable, "/tmp/LuePrism/tests/eval_tomoshibi_photon_native.py",
    "--photon-dir", out_dir,
    "--backbone", "Qwen/Qwen2.5-1.5B",
    "--fineweb-val-docs", "24",
    "--needle-lengths", "2048,4096,8192",
], check=True, env=env, capture_output=True, text=True)
print(eval_out.stdout, flush=True)
with open(os.path.join(out_dir, "eval_report.json"), "w", encoding="utf-8") as f:
    f.write(eval_out.stdout)
subprocess.run(["gcloud", "storage", "cp", os.path.join(out_dir, "eval_report.json"), "gs://lueprism-photon-ckpts/stageA_7b_kd/eval_report.json"], check=False)
"""
    elif mode == "seiritsu-1b-pilot":
        body = """
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "python3-dev"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "datasets", "huggingface_hub", "tokenizers"], check=True)
out_dir = "/tmp/hoshiakari_seiritsu_1b_pilot"
resume_dir = "/tmp/resume_seiritsu_1b"
gcs_root = "gs://lueprism-photon-ckpts/seiritsu_1b_pilot"
env["LUEPRISM_GCS_SYNC"] = gcs_root
os.makedirs(resume_dir, exist_ok=True)
dl = subprocess.run(["gcloud", "storage", "cp", "-r", f"{gcs_root}/latest_ckpt/*", resume_dir], check=False)
cmd = [
    sys.executable, "/tmp/LuePrism/scripts/train_seiritsu_cloud.py",
    "--preset", "seiritsu-1b",
    "--vocab-dir", "/tmp/LuePrism/models/hoshiakari_vocab_49k",
    "--output-dir", out_dir,
    "--use-hf-stream",
    "--teacher-model", "Qwen/Qwen3-14B",
    "--kd-weight", "0.7", "--kd-topk", "64", "--kd-every", "3", "--rec-weight", "0.2",
    "--compile-teacher",
    "--total-tokens", "2000000000",
    "--seq-len", "2048", "--micro-batch", "4", "--grad-accum", "16",
    "--latent-think-steps", "1",
    "--muon-lr", "0.015", "--adamw-lr", "3e-4",
    "--log-every", "20", "--save-every", "200",
]
if dl.returncode == 0 and os.path.exists(os.path.join(resume_dir, "model.safetensors")):
    cmd.extend(["--resume-from", resume_dir])
subprocess.run(cmd, check=True, env=env)
subprocess.run(["gcloud", "storage", "rsync", "-r", os.path.join(out_dir, "final"), f"{gcs_root}/final"], check=False)
"""
    elif mode == "fractal-seiritsu-1b":
        body = """
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "python3-dev"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "datasets", "huggingface_hub", "tokenizers"], check=True)
out_dir = "/tmp/hoshiakari_fractal_seiritsu_1b"
resume_dir = "/tmp/resume_fractal_seiritsu_1b"
gcs_root = "gs://lueprism-photon-ckpts/fractal_seiritsu_1b"
env["LUEPRISM_GCS_SYNC"] = gcs_root
env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.makedirs(resume_dir, exist_ok=True)
dl = subprocess.run(["gcloud", "storage", "rsync", "-r", f"{gcs_root}/latest_ckpt", resume_dir], check=False)
cmd = [
    sys.executable, "/tmp/LuePrism/scripts/train_fractal_seiritsu_cloud.py",
    "--preset", "fractal-seiritsu-1b",
    "--vocab-dir", "/tmp/LuePrism/models/hoshiakari_vocab_49k",
    "--output-dir", out_dir,
    "--use-hf-stream",
    "--min-doc-chars", "1200",
    "--tsukiakari-data-dir", "/tmp/LuePrism/data",
    "--tsukiakari-mix-ratio", "0.18",
    "--teacher-model", "Qwen/Qwen3-14B",
    "--kd-weight", "0.7", "--kd-end-weight", "0.05", "--kd-topk", "64", "--kd-every", "3",
    "--jepa-weight", "0.2", "--jepa-end-weight", "0.5", "--rec-weight", "0.1",
    "--parallel-l1-weight", "0.25", "--parallel-l1-every", "4",
    "--epistemic-weight", "0.1",
    "--rho1-keep-ratio", "0.65",
    "--compile-model", "--compile-teacher",
    "--total-tokens", "2000000000",
    "--seq-len", "2048", "--micro-batch", "12", "--grad-accum", "5",
    "--muon-lr", "0.025", "--adamw-lr", "5e-4", "--embed-lr", "1.5e-3",
    "--log-every", "20", "--save-every", "200",
]
if dl.returncode == 0 and os.path.exists(os.path.join(resume_dir, "model.safetensors")):
    cmd.extend(["--resume-from", resume_dir])
subprocess.run(cmd, check=True, env=env)
subprocess.run(["gcloud", "storage", "rsync", "-r", os.path.join(out_dir, "final"), f"{gcs_root}/final"], check=False)
subprocess.run(["gcloud", "storage", "cp", os.path.join(out_dir, "train_summary.json"), f"{gcs_root}/train_summary.json"], check=False)
"""
    elif mode == "fractal-seiritsu-4b":
        body = """
subprocess.run(["sudo", "apt-get", "update", "-qq"], check=True)
subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "python3-dev"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "transformers", "safetensors", "accelerate", "datasets", "huggingface_hub", "tokenizers"], check=True)
out_dir = "/tmp/hoshiakari_fractal_seiritsu_4b"
resume_dir = "/tmp/resume_fractal_seiritsu_4b"
grow_dir = "/tmp/grow_from_1b"
gcs_root = "gs://lueprism-photon-ckpts/fractal_seiritsu_4b"
gcs_1b_final = "gs://lueprism-photon-ckpts/fractal_seiritsu_1b/final"
gcs_1b_latest = "gs://lueprism-photon-ckpts/fractal_seiritsu_1b/latest_ckpt"
env["LUEPRISM_GCS_SYNC"] = gcs_root
env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.makedirs(resume_dir, exist_ok=True)
os.makedirs(grow_dir, exist_ok=True)
dl = subprocess.run(["gcloud", "storage", "rsync", "-r", f"{gcs_root}/latest_ckpt", resume_dir], check=False)
has_resume = (dl.returncode == 0 and os.path.exists(os.path.join(resume_dir, "model.safetensors")))
has_grow = False
if not has_resume:
    gdl = subprocess.run(["gcloud", "storage", "rsync", "-r", gcs_1b_final, grow_dir], check=False)
    if not (gdl.returncode == 0 and os.path.exists(os.path.join(grow_dir, "model.safetensors"))):
        gdl = subprocess.run(["gcloud", "storage", "rsync", "-r", gcs_1b_latest, grow_dir], check=False)
    has_grow = (gdl.returncode == 0 and os.path.exists(os.path.join(grow_dir, "model.safetensors")))
cmd = [
    sys.executable, "/tmp/LuePrism/scripts/train_fractal_seiritsu_cloud.py",
    "--preset", "fractal-seiritsu-4b",
    "--vocab-dir", "/tmp/LuePrism/models/hoshiakari_vocab_49k",
    "--output-dir", out_dir,
    "--use-hf-stream",
    "--min-doc-chars", "1200",
    "--tsukiakari-data-dir", "/tmp/LuePrism/data",
    "--tsukiakari-mix-ratio", "0.18",
    "--kd-weight", "0.0",
    "--jepa-weight", "0.25", "--jepa-end-weight", "0.50", "--rec-weight", "0.10",
    "--parallel-l1-weight", "0.25", "--parallel-l1-every", "4",
    "--epistemic-weight", "0.10",
    "--rho1-keep-ratio", "0.65",
    "--depth-climb",
    "--salience-chunker",
    "--aux-every", "4",
    "--compile-model",
    "--total-tokens", "5000000000",
    "--seq-len", "2048", "--micro-batch", "16", "--grad-accum", "4",
    "--muon-lr", "0.015", "--adamw-lr", "3e-4", "--embed-lr", "8e-4",
    "--log-every", "20", "--save-every", "200",
]
if has_resume:
    cmd.extend(["--resume-from", resume_dir])
elif has_grow:
    cmd.extend(["--grow-from", grow_dir])
subprocess.run(cmd, check=True, env=env)
subprocess.run(["gcloud", "storage", "rsync", "-r", os.path.join(out_dir, "final"), f"{gcs_root}/final"], check=False)
subprocess.run(["gcloud", "storage", "cp", os.path.join(out_dir, "train_summary.json"), f"{gcs_root}/train_summary.json"], check=False)
"""
    else:  # ja-8b
        body = """
subprocess.run([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", "-U", "huggingface_hub", "safetensors", "tokenizers"], check=True)
code = r'''
import time, torch
from huggingface_hub import snapshot_download
from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine

model_dir = "/tmp/ja-8b-a1b"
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
    dt = time.perf_counter() - t0
    print(f"[GCP ja-8b-a1b] B={bsz:<2d} | Decode: {(bsz*128)/dt:9.1f} tok/s ({dt*1000:5.1f} ms)")
    del eng; torch.cuda.empty_cache()
'''
subprocess.run([sys.executable, "-c", code], check=True, env=env)
"""

    return f'''import base64, io, os, subprocess, sys, zipfile, torch
print("=== GCP Spot GPU Environment ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, flush=True)
DEST = "/tmp/LuePrism"
os.makedirs(DEST, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{b64}")), "r") as zf:
    zf.extractall(DEST)
env = os.environ.copy()
env["PYTHONPATH"] = DEST
env["PYTHONUNBUFFERED"] = "1"
{body}
print("=== GCP Run Complete ===", flush=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe auto-delete GCP Spot GPU runner for LuePrism")
    parser.add_argument("--gpu", default="H100", choices=["L4", "A100", "A100_80GB", "H100"])
    parser.add_argument(
        "--mode",
        default="photon-3level-pilot50m",
        choices=[
            "native-triton",
            "ja-8b",
            "upcycle-7b-jp-2m",
            "photon-3level-pilot50m",
            "photon-3level-scale",
            "photon-3level-stageA",
            "seiritsu-1b-pilot",
            "fractal-seiritsu-1b",
            "fractal-seiritsu-4b",
        ],
    )
    parser.add_argument("--zone", default=None, help="Override GCP zone (default: us-central1-a)")
    parser.add_argument(
        "--download-dir",
        default=str(ROOT / "models" / "Tomoshibi-1.5B-PHOTON-3Level-pilot50m"),
        help="Local dir to save artifacts",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print gcloud create command without launching")
    args = parser.parse_args()

    preset = GPU_PRESETS[args.gpu]
    zone = args.zone or preset["zone"]
    vm_name = f"lueprism-{args.gpu.lower().replace('_', '-')}-{uuid.uuid4().hex[:6]}"

    create_args = [
        "compute", "instances", "create", vm_name,
        f"--zone={zone}",
        f"--machine-type={preset['machine_type']}",
        "--provisioning-model=SPOT",
        "--instance-termination-action=DELETE",
        "--maintenance-policy=TERMINATE",
        "--image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580",
        "--image-project=deeplearning-platform-release",
        "--boot-disk-size=200GB",
        "--scopes=https://www.googleapis.com/auth/cloud-platform",
        "--metadata=install-nvidia-driver=True",
    ]
    if preset["accelerator"]:
        create_args.append(f"--accelerator={preset['accelerator']}")

    if args.dry_run:
        print("[DRY-RUN] gcloud " + " ".join(create_args))
        return

    tmp_path = None
    created = False
    try:
        print(f"[GCP] Creating Spot {args.gpu} VM `{vm_name}` in {zone}...", flush=True)
        _gcloud(create_args, check=True)
        created = True

        # Wait for SSH ready
        gcloud_bin = _find_gcloud()
        for _ in range(36):
            chk = subprocess.run(
                [gcloud_bin, "compute", "ssh", vm_name, f"--zone={zone}", "--command=echo READY"],
                capture_output=True, text=True,
            )
            if chk.returncode == 0 and "READY" in chk.stdout:
                break
            time.sleep(5)

        payload = build_payload(args.mode)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(payload)
            tmp_path = tf.name

        print(f"[GCP] Uploading LuePrism payload and running mode={args.mode}...", flush=True)
        for scp_try in range(3):
            res = _gcloud(["compute", "scp", tmp_path, f"{vm_name}:/tmp/run_lueprism.py", f"--zone={zone}"], check=False)
            if res.returncode == 0:
                break
            if scp_try == 2:
                raise subprocess.CalledProcessError(res.returncode, res.args)
            print(f"[GCP] SCP attempt {scp_try + 1} failed, retrying in 10s...", flush=True)
            time.sleep(10)
        _gcloud(["compute", "ssh", vm_name, f"--zone={zone}", "--command=python3 /tmp/run_lueprism.py"], check=True)
        if args.mode == "upcycle-7b-jp-2m":
            dl_dir = Path(args.download_dir)
            dl_dir.mkdir(parents=True, exist_ok=True)
            print(f"[GCP] Downloading PHOTON adapter + AWQ scales + report to {dl_dir}...", flush=True)
            for fname in ("photon_adapter.safetensors", "awq_scales.safetensors", "photon_config.json", "stepped_distill_report.json"):
                _gcloud(["compute", "scp", f"{vm_name}:/tmp/photon_7b_jp_2m/{fname}", str(dl_dir / fname), f"--zone={zone}"], check=False)
        elif args.mode in ("photon-3level-pilot50m", "photon-3level-scale", "photon-3level-stageA"):
            dl_dir = Path(args.download_dir)
            dl_dir.mkdir(parents=True, exist_ok=True)
            remote_map = {
                "photon-3level-pilot50m": "/tmp/tomoshibi_3level_pilot50m_v2",
                "photon-3level-scale": "/tmp/tomoshibi_3level_scale_v2",
                "photon-3level-stageA": "/tmp/tomoshibi_3level_stageA_7b",
            }
            remote_dir = remote_map[args.mode]
            # Only copy tiny JSON reports over SSH; full model.safetensors is already synced to GCS (download after VM delete!)
            for fname in ("train_summary.json", "eval_report.json", "photon_config.json"):
                _gcloud(["compute", "scp", f"{vm_name}:{remote_dir}/{fname}", str(dl_dir / fname), f"--zone={zone}"], check=False)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        if created:
            print(f"[GCP] Auto-deleting VM `{vm_name}` to protect your $100 credit...", flush=True)
            _gcloud(["compute", "instances", "delete", vm_name, f"--zone={zone}", "--quiet"], check=False)


if __name__ == "__main__":
    main()
