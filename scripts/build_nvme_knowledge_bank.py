r"""Build & Query a Compact NVMe External Knowledge Bank for LuePrism (`星明かり`).

Converts any local folder of documents (`.txt`, `.md`, `.py`, `.jsonl`) into an
NVMe memory-mapped (`memmap`) external vector bank:
  - With a `SeiritsuFractalLM` checkpoint (`--model-dir`):
      Streams chunks through L1 + L2 + `dsa_probe_head` on an 8GB GPU (Mix-Bit FP8)
      to produce 256-dim FP16 vectors (~512 bytes per 64-token block = 7.63 MB / 1M tokens).
  - Without a checkpoint (`--hash-fallback`):
      Uses a deterministic 256-dim signed char-trigram projection on CPU so anyone
      can test the NVMe memmap build/query pipeline immediately with zero weights.

Examples:
  # 1) Build an NVMe bank from the included 200-item public knowledge pack (with 4B model):
  python scripts/build_nvme_knowledge_bank.py build \
      --input data/public_knowledge_pack_v1.jsonl \
      --out-dir banks/public_pack_nvme \
      --model-dir models/Hoshiakari-4B-Distill-v1

  # 2) Query the NVMe bank (zero full-RAM load via np.memmap):
  python scripts/build_nvme_knowledge_bank.py query \
      --bank-dir banks/public_pack_nvme \
      --model-dir models/Hoshiakari-4B-Distill-v1 \
      --text "プロジェクト SakuraNet の識別コード" --top-k 3

  # 3) Instant CPU-only smoke test (no checkpoint required):
  python scripts/build_nvme_knowledge_bank.py build \
      --input data/public_knowledge_pack_v1.jsonl \
      --out-dir banks/demo_hash_nvme --hash-fallback
  python scripts/build_nvme_knowledge_bank.py query \
      --bank-dir banks/demo_hash_nvme --hash-fallback \
      --text "SakuraNet" --top-k 3
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np

SUPPORTED_EXTS = {".txt", ".md", ".py", ".jsonl", ".json", ".rst", ".csv"}


def iter_documents(input_path: Path) -> Iterator[Tuple[str, str]]:
    """Yield `(source_label, text)` pairs from a file or directory."""
    files = [input_path] if input_path.is_file() else sorted(
        p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    for fp in files:
        rel = fp.name if input_path.is_file() else str(fp.relative_to(input_path))
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if fp.suffix.lower() == ".jsonl":
            for i, line in enumerate(raw.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    parts = [
                        str(obj.get(k, "")).strip()
                        for k in ("prompt", "text", "content", "response", "answer")
                        if obj.get(k)
                    ]
                    txt = "\n".join(parts) if parts else line
                except Exception:
                    txt = line
                if txt.strip():
                    yield f"{rel}#L{i+1}", txt
        else:
            if raw.strip():
                yield rel, raw


def chunk_text(text: str, chunk_chars: int = 320, overlap_chars: int = 48) -> List[str]:
    """Split text into compact overlapping character chunks (~64-96 tokens each)."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    out: List[str] = []
    step = max(32, chunk_chars - overlap_chars)
    for start in range(0, len(text), step):
        seg = text[start : start + chunk_chars].strip()
        if seg:
            out.append(seg)
        if start + chunk_chars >= len(text):
            break
    return out


def encode_hash_256(texts: List[str], dim: int = 256) -> np.ndarray:
    """Deterministic CPU-only 256-dim signed char-trigram projection (L2-normalized FP16)."""
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for row, txt in enumerate(texts):
        s = f" {txt.lower()} "
        if len(s) < 3:
            continue
        for i in range(len(s) - 2):
            tri = s[i : i + 3].encode("utf-8", errors="ignore")
            h = int.from_bytes(hashlib.blake2b(tri, digest_size=4).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vecs[row, idx] += sign
        norm = float(np.linalg.norm(vecs[row]))
        if norm > 1e-8:
            vecs[row] /= norm
    return vecs.astype(np.float16)


class FractalProbeEncoder:
    """Encodes text chunks into 256-dim FP16 vectors via `SeiritsuFractalLM` `dsa_probe_head`."""

    def __init__(self, model_dir: Path, device: str = "cuda") -> None:
        import torch
        from tokenizers import Tokenizer

        from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
        from scripts.bench_hoshiakari_4b_practical import quantize_core_to_fp8

        self.torch = torch
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        model = SeiritsuFractalLM.from_pretrained(str(model_dir), device="cpu", dtype=torch.bfloat16).eval()
        model.config.max_fractal_levels = 2  # L1 + L2 is sufficient for `dsa_probe_head`
        if hasattr(model, "down_gate") and model.down_gate.shape[0] > 3:
            model.down_gate.data[3:].zero_()
        if self.dev.type == "cuda":
            quantize_core_to_fp8(model)
        gc.collect()
        self.model = model.to(self.dev)

    def encode(self, texts: List[str], max_tokens: int = 96) -> np.ndarray:
        torch = self.torch
        out_vecs: List[np.ndarray] = []
        with torch.no_grad():
            for txt in texts:
                ids = self.tok.encode(txt).ids[:max_tokens]
                if len(ids) < 4:
                    ids = ids + [0] * (4 - len(ids))
                x = torch.tensor([ids], dtype=torch.long, device=self.dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.dev.type == "cuda")):
                    res = self.model.forward_fractal(x, max_depth=2, return_aux=False)
                    # dsa_probes: [1, M2, n_probes, probe_dim] -> mean over M2 -> flatten to 256-dim
                    probes = res["dsa_probes"].float().mean(dim=1).reshape(-1)
                    vec = torch.nn.functional.normalize(probes, dim=0)
                out_vecs.append(vec.cpu().numpy().astype(np.float16))
        return np.stack(out_vecs, axis=0)


def cmd_build(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks: List[Tuple[str, str]] = []
    for src, txt in iter_documents(in_path):
        for seg in chunk_text(txt, chunk_chars=args.chunk_chars, overlap_chars=args.overlap_chars):
            chunks.append((src, seg))
            if args.max_chunks and len(chunks) >= args.max_chunks:
                break
        if args.max_chunks and len(chunks) >= args.max_chunks:
            break

    if not chunks:
        raise SystemExit(f"No readable text chunks found under: {in_path}")

    encoder = None if args.hash_fallback else FractalProbeEncoder(Path(args.model_dir), device=args.device)
    mode = "hash_256_cpu" if args.hash_fallback else "fractal_dsa_probe_256"

    # Encode in streaming batches so peak RAM stays tiny even for millions of chunks
    vec_path = out_dir / "vectors.fp16.bin"
    meta_path = out_dir / "meta.jsonl"
    dim = 256
    n_total = len(chunks)
    mm = np.memmap(str(vec_path), dtype=np.float16, mode="w+", shape=(n_total, dim))

    bsz = args.batch_size
    with meta_path.open("w", encoding="utf-8") as mf:
        for start in range(0, n_total, bsz):
            batch = chunks[start : start + bsz]
            texts = [seg for _, seg in batch]
            vecs = encode_hash_256(texts, dim=dim) if encoder is None else encoder.encode(texts)
            if vecs.shape[1] != dim:
                raise RuntimeError(f"Expected dim={dim}, got {vecs.shape[1]}")
            mm[start : start + len(batch)] = vecs
            for idx, (src, seg) in enumerate(batch):
                mf.write(json.dumps({"id": start + idx, "source": src, "text": seg}, ensure_ascii=False) + "\n")
    mm.flush()
    del mm

    elapsed = time.perf_counter() - t0
    vec_mb = vec_path.stat().st_size / (1024 * 1024)
    manifest = {
        "format": "lueprism_nvme_bank_v1",
        "encoder": mode,
        "num_chunks": n_total,
        "dim": dim,
        "dtype": "float16",
        "vector_file": "vectors.fp16.bin",
        "meta_file": "meta.jsonl",
        "vector_bytes": vec_path.stat().st_size,
        "built_sec": round(elapsed, 2),
        "source_input": str(in_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[NVMe Bank Built] chunks={n_total} | dim={dim} FP16 | vectors={vec_mb:.2f} MB "
        f"| mode={mode} | elapsed={elapsed:.2f}s -> {out_dir}"
    )


def cmd_query(args: argparse.Namespace) -> None:
    bank_dir = Path(args.bank_dir)
    manifest = json.loads((bank_dir / "manifest.json").read_text(encoding="utf-8"))
    n_total = int(manifest["num_chunks"])
    dim = int(manifest["dim"])

    t0 = time.perf_counter()
    if args.hash_fallback or manifest["encoder"] == "hash_256_cpu":
        q = encode_hash_256([args.text], dim=dim)[0].astype(np.float32)
    else:
        if not args.model_dir:
            raise SystemExit("--model-dir is required to query a `fractal_dsa_probe_256` bank.")
        enc = FractalProbeEncoder(Path(args.model_dir), device=args.device)
        q = enc.encode([args.text])[0].astype(np.float32)

    mm = np.memmap(str(bank_dir / manifest["vector_file"]), dtype=np.float16, mode="r", shape=(n_total, dim))
    t_scan0 = time.perf_counter()
    # Chunked dot-product over memmap keeps RAM flat even at 100M+ tokens
    scores = np.empty(n_total, dtype=np.float32)
    block = 65536
    for s in range(0, n_total, block):
        e = min(n_total, s + block)
        scores[s:e] = mm[s:e].astype(np.float32) @ q
    top_k = min(args.top_k, n_total)
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    scan_ms = (time.perf_counter() - t_scan0) * 1000.0

    wanted = set(int(i) for i in top_idx)
    meta_map = {}
    with (bank_dir / manifest["meta_file"]).open("r", encoding="utf-8") as mf:
        for i, line in enumerate(mf):
            if i in wanted:
                meta_map[i] = json.loads(line)
                if len(meta_map) == len(wanted):
                    break

    print(f"[NVMe Bank Query] bank={bank_dir} ({n_total} chunks) | scan={scan_ms:.2f} ms | total={(time.perf_counter()-t0)*1000:.1f} ms")
    for rank, idx in enumerate(top_idx, 1):
        item = meta_map[int(idx)]
        snippet = item["text"].replace("\n", " ")[:180]
        print(f"  #{rank} cos={scores[idx]:.4f} | [{item['source']}] {snippet}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & query a compact NVMe memmap knowledge bank for LuePrism.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build", help="Build an NVMe vector bank from files or a folder.")
    p_b.add_argument("--input", required=True, help="File or directory of .txt/.md/.py/.jsonl files.")
    p_b.add_argument("--out-dir", required=True, help="Output directory for NVMe memmap bank.")
    p_b.add_argument("--model-dir", default="", help="Path to SeiritsuFractalLM checkpoint.")
    p_b.add_argument("--hash-fallback", action="store_true", help="CPU-only 256-dim hash mode (no model weights).")
    p_b.add_argument("--device", default="cuda")
    p_b.add_argument("--chunk-chars", type=int, default=320)
    p_b.add_argument("--overlap-chars", type=int, default=48)
    p_b.add_argument("--batch-size", type=int, default=64)
    p_b.add_argument("--max-chunks", type=int, default=0)

    p_q = sub.add_parser("query", help="Query an existing NVMe vector bank via np.memmap.")
    p_q.add_argument("--bank-dir", required=True)
    p_q.add_argument("--text", required=True)
    p_q.add_argument("--model-dir", default="")
    p_q.add_argument("--hash-fallback", action="store_true")
    p_q.add_argument("--device", default="cuda")
    p_q.add_argument("--top-k", type=int, default=3)

    args = ap.parse_args()
    if args.cmd == "build":
        if not args.hash_fallback and not args.model_dir:
            raise SystemExit("Provide either --model-dir <checkpoint> or --hash-fallback.")
        cmd_build(args)
    else:
        cmd_query(args)


if __name__ == "__main__":
    main()
