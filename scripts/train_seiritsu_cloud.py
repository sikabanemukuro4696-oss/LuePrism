"""Cloud & Local Training Script for Seiritsu (星律) v2 / Hoshiakari (星明かり).

Incorporates 100% of every verified lesson from Tsukiakari + Seiritsu v2:
  - 49,152 Pruned JP+EN+Code+Math Vocab (`models/hoshiakari_vocab_49k`) with 1-to-1
    `keep_ids` remapping for direct Top-64 Sparse Logit KD from `Qwen3-14B` / `Qwen4`!
  - 27.5x faster Chunkwise WY Parallel Gated DeltaNet + NoPE Global GQA (21.6x KV compression)
  - `MuonAdamWHybrid` optimizer (Newton-Schulz orthogonalized 2D weights + AdamW embeddings/norms)
  - WSD learning rate schedule (Warmup -> Stable -> Cosine Decay)
  - Deadlock-free pure-CPU Async Prefetch (zero background CUDA calls!) + 180s safety timeout
  - Automatic GCS checkpoint sync (`LUEPRISM_GCS_SYNC`) + seamless `--resume-from`
  - Optional native 1.58-bit Ternary QAT (`--use-ternary-qat`) from Step 0
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from lueprism.models.hoshiakari_native_photon import (
    SEIRITSU_PRESETS,
    HoshiakariConfig,
    HoshiakariNativePHOTON,
)
from lueprism.optim.muon import MuonAdamWHybrid


# ==============================================================================
# 1. Pure-CPU Packed Document Stream (Local GOLD Corpus or HF Multi-Domain)
# ==============================================================================


class SeiritsuPackedStream:
    """Packs tokenized documents into exact `[micro_batch, seq_len]` blocks on CPU."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        local_corpus: Optional[str] = None,
        use_hf_stream: bool = False,
        eos_id: int = 0,
        skip_docs: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.eos_id = eos_id
        self.docs_consumed = 0
        self.token_buf: List[int] = []
        self._doc_iter = self._make_iter(local_corpus, use_hf_stream)
        if skip_docs > 0:
            print(f"[SeiritsuStream] Fast-forwarding {skip_docs:,} previously consumed docs...", flush=True)
            for _ in range(skip_docs):
                try:
                    next(self._doc_iter)
                    self.docs_consumed += 1
                except StopIteration:
                    break

    def _make_iter(self, local_corpus: Optional[str], use_hf_stream: bool) -> Iterator[str]:
        if use_hf_stream:
            from datasets import load_dataset

            streams = [
                ("jp", iter(load_dataset("HuggingFaceFW/fineweb-2", "jpn_Jpan", split="train", streaming=True)), 0.45),
                ("en", iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)), 0.35),
                ("code", iter(load_dataset("bigcode/starcoderdata", data_dir="python", split="train", streaming=True)), 0.20),
            ]
            names = [s[0] for s in streams]
            iters = {s[0]: s[1] for s in streams}
            weights = [s[2] for s in streams]
            rng = random.Random(42)
            while True:
                dom = rng.choices(names, weights=weights, k=1)[0]
                try:
                    row = next(iters[dom])
                except StopIteration:
                    continue
                txt = row.get("text") or row.get("content") or ""
                if len(txt) >= 64:
                    yield txt
        else:
            assert local_corpus and os.path.exists(local_corpus), f"Local corpus not found: {local_corpus}"
            p = Path(local_corpus)
            docs: List[str] = []
            if p.suffix == ".jsonl":
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        obj = json.loads(line)
                        txt = obj.get("text") or obj.get("content") or str(obj)
                        if len(txt) >= 32:
                            docs.append(txt)
            else:
                raw = p.read_text(encoding="utf-8", errors="ignore")
                docs = [raw[i : i + 4096] for i in range(0, len(raw), 4096) if len(raw[i : i + 4096]) >= 64]
            if not docs:
                raise ValueError(f"No usable text found in {local_corpus}")
            for txt in itertools.cycle(docs):
                yield txt

    def next_block(self, seq_len: int) -> torch.Tensor:
        while len(self.token_buf) < seq_len:
            text = next(self._doc_iter)
            self.docs_consumed += 1
            ids = self.tokenizer.encode(text).ids
            self.token_buf.extend(ids)
            self.token_buf.append(self.eos_id)
        block = torch.tensor(self.token_buf[:seq_len], dtype=torch.long)
        self.token_buf = self.token_buf[seq_len:]
        return block

    def next_batch_cpu(self, micro_batch: int, seq_len: int) -> torch.Tensor:
        return torch.stack([self.next_block(seq_len) for _ in range(micro_batch)], dim=0)


# ==============================================================================
# 2. WSD Learning Rate Schedule & Checkpoint Helpers
# ==============================================================================


def compute_wsd_scale(step: int, total_steps: int, warmup_ratio: float = 0.05, decay_ratio: float = 0.15) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, int(total_steps * decay_ratio))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    prog = min(1.0, max(0.0, float(step - decay_start) / float(max(1, total_steps - decay_start))))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def save_seiritsu_checkpoint(
    ckpt_dir: str,
    model: HoshiakariNativePHOTON,
    optimizer: MuonAdamWHybrid,
    step: int,
    tokens_seen: int,
    docs_consumed: int,
    vocab_dir: Optional[str] = None,
) -> None:
    model.save_pretrained(ckpt_dir)
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "docs_consumed": docs_consumed,
            "optimizer": optimizer.state_dict(),
        },
        os.path.join(ckpt_dir, "training_state.pt"),
    )
    if vocab_dir and os.path.isdir(vocab_dir):
        import shutil

        for fn in ("tokenizer.json", "vocab_remap.json"):
            src = os.path.join(vocab_dir, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ckpt_dir, fn))

    gcs_sync = os.environ.get("LUEPRISM_GCS_SYNC")
    if gcs_sync:
        dest = gcs_sync.rstrip("/") + "/" + os.path.basename(ckpt_dir)
        subprocess.run(["gcloud", "storage", "rsync", "-r", ckpt_dir, dest], check=False)


# ==============================================================================
# 3. Main Seiritsu v2 Training Loop
# ==============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Seiritsu (星律) v2 / Hoshiakari From Scratch with Muon + Top-64 KD")
    ap.add_argument("--preset", choices=list(SEIRITSU_PRESETS.keys()), default="seiritsu-1b")
    ap.add_argument("--vocab-dir", type=str, required=True, help="Directory with pruned tokenizer.json & vocab_remap.json")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--resume-from", type=str, default=None)
    ap.add_argument("--local-corpus", type=str, default=None)
    ap.add_argument("--use-hf-stream", action="store_true")

    # Training scale & batching
    ap.add_argument("--total-tokens", type=int, default=10_000_000_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--latent-think-steps", type=int, default=1)
    ap.add_argument("--use-ternary-qat", action="store_true")

    # Muon + AdamW Hybrid hyperparameters
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--adamw-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)

    # Direct Pruned-Vocab Teacher Top-K Sparse KD (via keep_ids!)
    ap.add_argument("--teacher-model", type=str, default=None, help="e.g. Qwen/Qwen3-14B")
    ap.add_argument("--kd-weight", type=float, default=0.7)
    ap.add_argument("--kd-topk", type=int, default=64)
    ap.add_argument("--kd-every", type=int, default=3)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--rec-weight", type=float, default=0.2)
    ap.add_argument("--rho1-keep-ratio", type=float, default=0.65, help="RHO-1 selective token keep ratio (1.0=all)")
    ap.add_argument("--loss-chunk-size", type=int, default=2048)
    ap.add_argument("--compile-teacher", action="store_true")

    # Logging & Checkpointing
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 1. Load Pruned 49K Tokenizer + `keep_ids` remap
    tok_path = os.path.join(args.vocab_dir, "tokenizer.json")
    remap_path = os.path.join(args.vocab_dir, "vocab_remap.json")
    tokenizer = Tokenizer.from_file(tok_path)
    keep_ids_t: Optional[torch.Tensor] = None
    if os.path.exists(remap_path):
        with open(remap_path, "r", encoding="utf-8") as f:
            remap = json.load(f)
        keep_ids_t = torch.tensor(remap["keep_ids"], dtype=torch.long, device=device)
        pruned_vocab = int(remap["pruned_vocab_size"])
    else:
        pruned_vocab = tokenizer.get_vocab_size()

    # 2. Build or Resume Seiritsu v2 Model
    resume_state = None
    if args.resume_from and os.path.exists(os.path.join(args.resume_from, "model.safetensors")):
        print(f"[Seiritsu] Resuming from {args.resume_from}...", flush=True)
        model = HoshiakariNativePHOTON.from_pretrained(args.resume_from, device=str(device), dtype=dtype)
        st_path = os.path.join(args.resume_from, "training_state.pt")
        if os.path.exists(st_path):
            resume_state = torch.load(st_path, map_location="cpu", weights_only=False)
    else:
        cfg = HoshiakariConfig(**SEIRITSU_PRESETS[args.preset].to_dict())
        cfg.vocab_size = pruned_vocab
        cfg.default_latent_think_steps = args.latent_think_steps
        cfg.use_ternary_qat = args.use_ternary_qat
        model = HoshiakariNativePHOTON(cfg).to(device=device, dtype=dtype)

    bd = model.parameter_breakdown()
    kv = model.kv_compression_ratio()
    print(
        f"=== Seiritsu (星律) v2 [{args.preset}] | total={bd['total_params']/1e6:.1f}M "
        f"| L2+L3={bd['l2_l3_share_of_non_embed_pct']:.1f}% | active/tok={bd['effective_active_params_per_token']/1e6:.1f}M "
        f"| vocab={model.config.vocab_size:,} | KV={kv['native_kv_compression_x']:.1f}x | ternary={args.use_ternary_qat} ===",
        flush=True,
    )

    # 3. Muon + AdamW Hybrid Optimizer
    optimizer = MuonAdamWHybrid(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
    )
    start_step = 0
    tokens_seen = 0
    docs_consumed = 0
    if resume_state is not None:
        start_step = int(resume_state["step"])
        tokens_seen = int(resume_state["tokens_seen"])
        docs_consumed = int(resume_state.get("docs_consumed", 0))
        optimizer.load_state_dict(resume_state["optimizer"])
        print(f"[Resume] Restored step={start_step}, tokens={tokens_seen:,}, docs={docs_consumed:,}", flush=True)

    # 4. Optional Frozen Teacher (Qwen3-14B / Qwen4) via `keep_ids` Direct Pruned-Vocab KD!
    teacher: Optional[nn.Module] = None
    if args.teacher_model and args.kd_weight > 0.0:
        from transformers import AutoModelForCausalLM

        assert keep_ids_t is not None, "vocab_remap.json with keep_ids required for teacher KD!"
        print(f"[Teacher] Loading frozen {args.teacher_model} for 49K keep_ids Top-{args.kd_topk} KD...", flush=True)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model, dtype=dtype, device_map=device, use_kernels=False
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if args.compile_teacher and device.type == "cuda":
            teacher = torch.compile(teacher, mode="default")

    # 5. Pure-CPU Deadlock-Free Async Prefetcher
    stream = SeiritsuPackedStream(
        tokenizer=tokenizer,
        local_corpus=args.local_corpus,
        use_hf_stream=args.use_hf_stream,
        skip_docs=docs_consumed,
    )
    prefetch_q: queue.Queue = queue.Queue(maxsize=8)
    prefetch_stop = threading.Event()

    def _worker() -> None:
        while not prefetch_stop.is_set():
            try:
                batch_cpu = stream.next_batch_cpu(args.micro_batch, args.seq_len)
                while not prefetch_stop.is_set():
                    try:
                        prefetch_q.put(batch_cpu, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            except Exception as exc:
                prefetch_q.put(exc)
                return

    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = max(1, math.ceil(args.total_tokens / tokens_per_step))
    os.makedirs(args.output_dir, exist_ok=True)

    model.train()
    t0 = time.perf_counter()
    base_tokens = tokens_seen

    try:
        for step in range(start_step, total_steps):
            lr_scale = compute_wsd_scale(step, total_steps)
            for pg in optimizer.param_groups:
                base = args.muon_lr if pg["use_muon"] else args.adamw_lr
                pg["lr"] = base * lr_scale

            optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_ce = 0.0
            acc_kd = 0.0
            acc_rec = 0.0

            do_kd = (teacher is not None) and ((step % max(1, args.kd_every)) == 0)

            for _ in range(args.grad_accum):
                item = prefetch_q.get(timeout=180)
                if isinstance(item, Exception):
                    raise item
                input_ids = item.to(device, non_blocking=True)

                t_top_logits = None
                t_top_idx = None
                if do_kd:
                    with torch.no_grad():
                        # Map pruned 49K IDs -> original Qwen IDs, run teacher, slice back to 49K!
                        orig_ids = keep_ids_t[input_ids]
                        t_full = teacher(input_ids=orig_ids, use_cache=False).logits
                        t_pruned = t_full.index_select(-1, keep_ids_t)
                        del t_full
                        t_top_logits, t_top_idx = torch.topk(t_pruned, k=args.kd_topk, dim=-1)
                        del t_pruned

                out = model.compute_training_loss(
                    input_ids=input_ids,
                    teacher_topk_logits=t_top_logits,
                    teacher_topk_indices=t_top_idx,
                    kd_weight=(args.kd_weight if do_kd else 0.0),
                    kd_temp=args.kd_temp,
                    rec_weight=args.rec_weight,
                    rho1_keep_ratio=args.rho1_keep_ratio,
                    loss_chunk_size=args.loss_chunk_size,
                    latent_think_steps=args.latent_think_steps,
                )
                (out["loss"] / args.grad_accum).backward()
                acc_loss += float(out["loss"].item()) / args.grad_accum
                acc_ce += float(out["ce_loss"].item()) / args.grad_accum
                acc_kd += float(out["kd_loss"].item()) / args.grad_accum
                acc_rec += float(out["rec_loss"].item()) / args.grad_accum

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()
            tokens_seen += tokens_per_step

            if ((step + 1) % args.log_every == 0) or (step == start_step) or (step + 1 == total_steps):
                dt = max(1e-6, time.perf_counter() - t0)
                tps = (tokens_seen - base_tokens) / dt
                vram_gb = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
                print(
                    f"[Seiritsu {step+1:5d}/{total_steps}] tok={tokens_seen/1e6:7.3f}M "
                    f"| loss={acc_loss:.4f} (ce={acc_ce:.4f} kd={acc_kd:.4f} rec={acc_rec:.4f}) "
                    f"| gn={gn:.2f} | lr_sc={lr_scale:.3f} | {tps:,.0f} tok/s | vram={vram_gb:.2f}GB",
                    flush=True,
                )

            if ((step + 1) % args.save_every == 0) or (step + 1 == total_steps):
                ckpt_dir = os.path.join(args.output_dir, "latest_ckpt")
                save_seiritsu_checkpoint(
                    ckpt_dir, model, optimizer, step + 1, tokens_seen, stream.docs_consumed, args.vocab_dir
                )
    finally:
        prefetch_stop.set()
        th.join(timeout=2.0)

    final_dir = os.path.join(args.output_dir, "final")
    save_seiritsu_checkpoint(
        final_dir, model, optimizer, total_steps, tokens_seen, stream.docs_consumed, args.vocab_dir
    )
    print(f"=== Seiritsu v2 Training Complete! Saved to {final_dir} ===", flush=True)


if __name__ == "__main__":
    main()
