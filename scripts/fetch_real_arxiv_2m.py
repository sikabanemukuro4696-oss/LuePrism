"""Fetch a Genuine 2,000,000-Token Real Academic Paper Corpus (`ccdv/arxiv-summarization` via HF API).

Downloads real full-text arXiv papers (no synthetic filler!) until the exact Qwen2.5 tokenizer
count exceeds 2,000,000 tokens, and saves:
  - `data/real_arxiv_2m/corpus_2m.txt`
  - `data/real_arxiv_2m/papers_manifest.json`
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer


OUT_DIR = Path(r"data/real_arxiv_2m")
TARGET_TOKENS = 2_000_000


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int = 50) -> list:
    q = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "LuePrism-2M-Arxiv/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in data.get("rows", [])]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)

    papers_meta = []
    corpus_parts = []
    total_tokens = 0
    total_chars = 0
    offset = 0
    t0 = time.perf_counter()

    print(f"Fetching real full-text arXiv papers until >= {TARGET_TOKENS:,} exact Qwen tokens...", flush=True)
    while total_tokens < TARGET_TOKENS:
        rows = fetch_rows("ccdv/arxiv-summarization", "section", "test", offset=offset, length=50)
        if not rows:
            break
        for r in rows:
            article = str(r.get("article", "")).strip()
            abstract = str(r.get("abstract", "")).strip()
            if len(article) < 1000:
                continue
            pid = len(papers_meta) + 1
            header = f"【Paper #{pid:04d}】\nAbstract: {abstract[:400]}\n\n"
            entry = header + article + "\n\n"
            n_toks = len(tok.encode(entry, add_special_tokens=False))
            papers_meta.append({
                "paper_id": pid,
                "char_start": total_chars,
                "char_end": total_chars + len(entry),
                "tokens": n_toks,
                "abstract_preview": abstract[:240],
            })
            corpus_parts.append(entry)
            total_tokens += n_toks
            total_chars += len(entry)
            if total_tokens >= TARGET_TOKENS:
                break
        offset += len(rows)
        print(f"  Fetched {len(papers_meta):3d} real papers | {total_tokens:,} tokens | {total_chars/1e6:.2f} MB text ({time.perf_counter()-t0:.1f}s)", flush=True)

    corpus_path = OUT_DIR / "corpus_2m.txt"
    corpus_path.write_text("".join(corpus_parts), encoding="utf-8")
    manifest_path = OUT_DIR / "papers_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "ccdv/arxiv-summarization (test split, real arXiv papers)",
                "num_papers": len(papers_meta),
                "total_tokens": total_tokens,
                "total_chars": total_chars,
                "papers": papers_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDONE! Saved {len(papers_meta)} real arXiv papers ({total_tokens:,} exact tokens, {corpus_path.stat().st_size/(1024*1024):.2f} MB) -> {corpus_path}", flush=True)


if __name__ == "__main__":
    main()
