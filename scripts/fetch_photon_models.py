"""Fetch public PHOTON models and reference repositories into `LuePrism/models/`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPOS_DIR = ROOT_DIR / "external_refs"

HF_MODELS = {
    "ja-250m": {
        "repo_id": "ChiTako/unofficial-photon-repro-ja-250m-v4",
        "desc": "Native PHOTON JP 250M MoE reproduction (fits RTX 5060 Ti 8GB)",
    },
    "ja-8b-a1b": {
        "repo_id": "ChiTako/unofficial-photon-repro-ja-8b-a1b-v3",
        "desc": "Native PHOTON JP/EN 8.1B-A1B MoE reproduction (best on Colab A100)",
    },
    "qwen4-35b-photon": {
        "repo_id": "SegmentfaultAI/Qwen4-35B-A3B-PHOTON-UD-Q4_K_M",
        "desc": "Qwen4 35B-A3B PHOTON integrated GGUF (large, Colab A100 recommended)",
    },
}

GIT_REPOS = {
    "photon-plugin": "https://github.com/kmizu/photon-plugin.git",
    "photon-experiment": "https://github.com/Chiytako/photon-experiment.git",
    "photon-mlx": "https://github.com/Kewton/photon-mlx.git",
}


def download_hf_model(key: str) -> None:
    info = HF_MODELS[key]
    repo_id = info["repo_id"]
    dest = MODELS_DIR / key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[HF] Downloading {repo_id} -> {dest}")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_dir=str(dest))
        print(f"[OK] Saved to {dest}")
    except ImportError:
        print("huggingface_hub not installed. Fallback to `git clone`...")
        url = f"https://huggingface.co/{repo_id}"
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def clone_repos() -> None:
    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in GIT_REPOS.items():
        dest = REPOS_DIR / name
        if dest.exists():
            print(f"[SKIP] {dest} already exists")
            continue
        print(f"[GIT] Cloning {url} -> {dest}")
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch PHOTON models & reference repos for LuePrism")
    parser.add_argument("--list", action="store_true", help="List available targets")
    parser.add_argument(
        "--target",
        choices=list(HF_MODELS.keys()) + ["repos", "all-small"],
        help="Target model or repo group to fetch",
    )
    args = parser.parse_args()

    if args.list or not args.target:
        print("=== Hugging Face Models ===")
        for k, v in HF_MODELS.items():
            print(f"  {k:<18s} | {v['repo_id']} — {v['desc']}")
        print("\n=== Reference GitHub Repos (--target repos) ===")
        for k, u in GIT_REPOS.items():
            print(f"  {k:<18s} | {u}")
        return

    if args.target == "repos":
        clone_repos()
    elif args.target == "all-small":
        clone_repos()
        download_hf_model("ja-250m")
    else:
        download_hf_model(args.target)


if __name__ == "__main__":
    main()
