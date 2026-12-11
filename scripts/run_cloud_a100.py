"""Automated Cloud GPU (Colab A100 / L4) Test Runner for LuePrism.

Packages the latest local `LuePrism` source into a self-contained single Python
payload and executes it remotely on Google Colab via `google-colab-cli` (`colab run`),
streaming logs back locally and auto-releasing the GPU VM on completion.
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
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_embedded_payload(mode: str) -> str:
    """Create a self-contained Python script that unpacks LuePrism and runs tests on Colab GPU."""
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
        run_block = """
for script in [
    [sys.executable, "/content/LuePrism/tests/test_native_1graph.py"],
    [sys.executable, "/content/LuePrism/benchmarks/run_benchmarks.py", "--device", "cuda"],
]:
    r = subprocess.run(script, env=env, capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.stderr:
        print(r.stderr, flush=True)
    r.check_returncode()
"""
    elif mode == "trackA-hf":
        run_block = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "safetensors"], check=True)
r = subprocess.run([sys.executable, "/content/LuePrism/tests/test_trackA_hf_local.py"], env=env, capture_output=True, text=True)
print(r.stdout, flush=True)
if r.stderr:
    print(r.stderr, flush=True)
r.check_returncode()
"""
    elif mode == "trackA-llama8b":
        run_block = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "safetensors"], check=True)
code = r'''
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from lueprism.backends.hf_plugin_cache import LuePrismPluginCache

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
print(f"Loading {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()

filler = "これは長文コンテキスト処理の耐久テスト用のダミー文章です。自然言語処理と階層的メモリ管理は次世代推論の鍵となります。" * 10
needle = "\\n【重要機密】プロジェクトLuePrismの起動パスワードは「PRISM-7749-APEX」です。絶対に忘れないでください。\\n"
chunks = [filler] * 40
long_doc = "\\n".join(chunks[:20]) + needle + "\\n".join(chunks[20:])
question = "\\n質問：上記の文書に記載されていたプロジェクトLuePrismの起動パスワードは何ですか？正確に答えてください。\\n回答："

input_ids = tokenizer(long_doc + question, return_tensors="pt").input_ids.cuda()
ctx_len = input_ids.shape[1]
print(f"Total prompt length: {ctx_len:,} tokens")

def _dyn_bytes(cache):
    total = 0
    if hasattr(cache, "layers"):
        for l in cache.layers:
            if getattr(l, "keys", None) is not None:
                total += l.keys.numel() * l.keys.element_size()
            if getattr(l, "values", None) is not None:
                total += l.values.numel() * l.values.element_size()
    return total

for use_lp in [False, True]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cache = (
        LuePrismPluginCache(
            num_layers=model.config.num_hidden_layers,
            sink_tokens=16, chunk_size=16, recent_window=256,
            restored_top_k_chunks=12, route_every_n_steps=4,
        )
        if use_lp else DynamicCache()
    )
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, ctx_len, 2048):
            end = min(start + 2048, ctx_len)
            pos = torch.arange(start, end, device="cuda", dtype=torch.long)
            out = model(input_ids=input_ids[:, start:end], past_key_values=cache, cache_position=pos, use_cache=True)
        torch.cuda.synchronize()
        t_pre = time.perf_counter() - t0

        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen_ids = [next_tok.item()]
        cur_pos = ctx_len
        t1 = time.perf_counter()
        for _ in range(39):
            pos = torch.tensor([cur_pos], device="cuda", dtype=torch.long)
            out = model(input_ids=next_tok, past_key_values=cache, cache_position=pos, use_cache=True)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen_ids.append(next_tok.item())
            cur_pos += 1
            if next_tok.item() == tokenizer.eos_token_id:
                break
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t1

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    kv_mb = (cache.gpu_kv_bytes() if use_lp else _dyn_bytes(cache)) / (1024**2)
    ans = tokenizer.decode(gen_ids, skip_special_tokens=True)
    label = "LuePrism Plugin (1/16 KV)" if use_lp else "Standard HF DynamicCache "
    print(f"\\n=== {label} ===")
    print(f"Prefill: {t_pre:.2f}s | Decode: {len(gen_ids)/t_dec:.1f} tok/s | GPU KV: {kv_mb:.1f} MB | Peak VRAM: {peak_gb:.2f} GB")
    print(f"Answer : {ans}")
'''
r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
print(r.stdout, flush=True)
if r.stderr:
    print(r.stderr, flush=True)
r.check_returncode()
"""
    elif mode == "ja-8b":
        run_block = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "safetensors", "tokenizers"], check=True)
code = r'''
import time, torch
from huggingface_hub import snapshot_download
from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine

model_dir = "/content/ja-8b-a1b"
print("Downloading ChiTako/unofficial-photon-repro-ja-8b-a1b-v3...")
snapshot_download("ChiTako/unofficial-photon-repro-ja-8b-a1b-v3", local_dir=model_dir)
ckpt = load_photon_jp_checkpoint(model_dir, device="cuda")
print(ckpt.summary())

for bsz in [1, 4, 16]:
    prompt = torch.randint(10, 50000, (bsz, 1024), device="cuda")
    eng = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=256, device="cuda", use_cuda_graph=True)
    _ = eng.generate(prompt, max_new_tokens=32)
    c_l2, c_l1 = eng.prefill(prompt)
    eng._carry_l2.copy_(c_l2)
    eng._carry_l1.copy_(c_l1)
    eng._out_cursor.zero_()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(8):
        eng._graph.replay()
    torch.cuda.synchronize()
    t_dec = time.perf_counter() - t0
    tps = (bsz * 128) / t_dec
    kv_mb = (eng.c_kv_buf.numel() + eng.k_rope_buf.numel()) * eng.c_kv_buf.element_size() / (1024**2)
    print(f"[ja-8b-a1b] B={bsz:<2d} | Decode-Only: {tps:9.1f} tok/s ({t_dec*1000:5.1f} ms) | MLA KV: {kv_mb:.2f} MB")
    del eng
    torch.cuda.empty_cache()
'''
r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
print(r.stdout, flush=True)
if r.stderr:
    print(r.stderr, flush=True)
r.check_returncode()
"""
    else:  # full
        run_block = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "safetensors"], check=True)
for script in [
    [sys.executable, "/content/LuePrism/tests/test_native_1graph.py"],
    [sys.executable, "/content/LuePrism/tests/test_trackA_hf_local.py"],
    [sys.executable, "/content/LuePrism/benchmarks/run_benchmarks.py", "--device", "cuda"],
]:
    r = subprocess.run(script, env=env, capture_output=True, text=True)
    print(r.stdout, flush=True)
    if r.stderr:
        print(r.stderr, flush=True)
    r.check_returncode()
"""

    return f'''import base64, io, os, subprocess, sys, zipfile
import torch

print("=== Colab Cloud GPU Environment ===")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)

try:
    import triton
    print("Triton:", triton.__version__)
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "triton"], check=True)
    import triton
    print("Triton installed:", triton.__version__)

LUEPRISM_B64 = "{b64}"
DEST = "/content/LuePrism"
os.makedirs(DEST, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(LUEPRISM_B64)), "r") as zf:
    zf.extractall(DEST)

env = os.environ.copy()
env["PYTHONPATH"] = DEST
{run_block}
print("=== LuePrism Cloud GPU Run Complete ===")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LuePrism tests automatically on Colab Cloud GPU")
    parser.add_argument("--gpu", default="auto", choices=["auto", "A100", "H100", "L4", "T4", "G4"], help="Colab GPU type ('auto' tries A100 -> H100 -> L4)")
    parser.add_argument("--mode", default="native-triton", choices=["native-triton", "trackA-hf", "trackA-llama8b", "ja-8b", "full"])
    parser.add_argument("--high-mem", action="store_true", help="Request high-RAM runtime")
    args = parser.parse_args()

    colab_bin = shutil.which("colab")
    if not colab_bin:
        print("[ERROR] `colab` CLI not found in PATH. Install via `uv tool install google-colab-cli`.")
        sys.exit(1)

    payload = build_embedded_payload(args.mode)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(payload)
        tmp_path = tf.name

    try:
        gpu_candidates = ["A100", "H100", "L4"] if args.gpu == "auto" else [args.gpu]
        last_rc = 1
        for gpu in gpu_candidates:
            cmd = [colab_bin, "--public-api", "run", "--gpu", gpu, "--timeout", "0"]
            if args.high_mem and gpu not in ("L4",):
                cmd.append("--high-mem")
            cmd.append(tmp_path)
            print(f"[LuePrism Cloud] Trying GPU={gpu}: {' '.join(cmd)}", flush=True)
            res = subprocess.run(cmd)
            last_rc = res.returncode
            if last_rc == 0:
                sys.exit(0)
            print(f"[LuePrism Cloud] GPU={gpu} exited with {last_rc}, trying next fallback...", flush=True)
        sys.exit(last_rc)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
