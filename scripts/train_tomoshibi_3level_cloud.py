#!/usr/bin/env python3
"""Production 3-Stage (+ Optional Stage 4 SFT) Continual Pretraining & Distillation for `Tomoshibi3LevelPHOTON`.

Implements full arXiv:2512.20687 upcycling from `Qwen/Qwen2.5-1.5B` (Base) into a true 3-level
4x4=16 hierarchical PHOTON model with:
  - Empirical RMS scale calibration of Chunker/Converter norms before Stage 1
  - Exact per-token chunked Teacher KL Distillation (`[-1, V]` mean, <0.6 GB loss VRAM)
  - Hierarchical Recursive Consistency Loss (`rec_l1`, `rec_l2`)
  - Continuous stateful data stream across Stage 1 -> Stage 2 -> Stage 3 (zero token overlap!)
  - Full resumable checkpointing (`model.safetensors` + `training_state.pt` w/ optimizer + doc offset)
  - Periodic Validation PPL + Meta-Ablation (`delta_zero`, `delta_shuffle`) hierarchy diagnostics
  - Optional Stage 4 Japanese Instruction SFT (`--stage4-sft-jsonl`) after Web continual pretraining

Usage:
  # Local 8GB smoke test (verifies calibration + KD + resume + meta-ablation + save/reload):
  python scripts/train_tomoshibi_3level_cloud.py --local-smoke

  # Safe 50M-token cloud pilot (check CE + meta_delta_zero/shuffle before full 2.3B run):
  python scripts/train_tomoshibi_3level_cloud.py --pilot-50m \
      --backbone Qwen/Qwen2.5-1.5B --use-hf-stream --use-teacher-kd

  # Full 2.3B-token cloud run (resumable on spot instances with --resume-from):
  python scripts/train_tomoshibi_3level_cloud.py \
      --backbone Qwen/Qwen2.5-1.5B \
      --output-dir ./checkpoints/Tomoshibi-1.5B-PHOTON-3Level-v1 \
      --use-hf-stream --use-teacher-kd \
      --stage1-tokens 100000000 --stage2-tokens 2000000000 --stage3-tokens 200000000 \
      --seq-len 2048 --stage3-seq-len 8192 --micro-batch 4 --grad-accum 16 --save-every 500
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from typing import Dict, Iterator, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON


class StatefulPackedStream:
    """Continuous stateful token packer that tracks `docs_consumed` across stages & resumes."""

    def __init__(
        self,
        tokenizer,
        use_hf_stream: bool,
        local_jsonl: str,
        hf_dataset: str,
        hf_config: Optional[str],
        skip_docs: int = 0,
        shuffle_buffer: int = 2048,
        seed: int = 42,
        use_multidomain_mix: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        self.docs_consumed = 0
        self.token_buf: List[int] = []
        self._doc_iter = self._make_doc_iter(
            use_hf_stream, local_jsonl, hf_dataset, hf_config, shuffle_buffer, seed, use_multidomain_mix
        )
        if skip_docs > 0:
            print(f"[Stream] Fast-forwarding {skip_docs:,} previously consumed documents...", flush=True)
            for _ in range(skip_docs):
                next(self._doc_iter)
                self.docs_consumed += 1

    @staticmethod
    def _make_single_hf_iter(hf_dataset: str, hf_config: Optional[str], shuffle_buffer: int, seed: int) -> Iterator[str]:
        from datasets import load_dataset

        epoch = 0
        while True:
            ds = load_dataset(hf_dataset, hf_config, split="train", streaming=True)
            if shuffle_buffer > 1:
                ds = ds.shuffle(seed=seed + epoch, buffer_size=shuffle_buffer)
            for row in ds:
                text = row.get("text") or row.get("content") or ""
                if len(text) >= 64:
                    yield text
            epoch += 1

    @classmethod
    def _make_doc_iter(
        cls,
        use_hf_stream: bool,
        local_jsonl: str,
        hf_dataset: str,
        hf_config: Optional[str],
        shuffle_buffer: int,
        seed: int,
        use_multidomain_mix: bool = False,
    ) -> Iterator[str]:
        if use_hf_stream and use_multidomain_mix:
            # Deterministic 50% FineWeb-2 JA + 25% Wikipedia JA + 25% FineWeb-Edu (STEM/academic/code)
            it_fw = cls._make_single_hf_iter("HuggingFaceFW/fineweb-2", "jpn_Jpan", shuffle_buffer, seed)
            it_wiki = cls._make_single_hf_iter("wikimedia/wikipedia", "20231101.ja", min(shuffle_buffer, 1024), seed + 17)
            it_edu = cls._make_single_hf_iter("HuggingFaceFW/fineweb-edu", "sample-10BT", shuffle_buffer, seed + 31)
            iters = [it_fw, it_wiki, it_edu]
            pattern = (0, 1, 0, 2)
            idx = 0
            while True:
                src = pattern[idx % 4]
                idx += 1
                try:
                    yield next(iters[src])
                except Exception:
                    yield next(it_fw)
        elif use_hf_stream:
            yield from cls._make_single_hf_iter(hf_dataset, hf_config, shuffle_buffer, seed)
        else:
            texts: List[str] = []
            with open(local_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "text" in obj:
                        texts.append(obj["text"])
                    elif "prompt" in obj and "response" in obj:
                        texts.append(f"{obj['prompt']}\n{obj['response']}")
                    elif "messages" in obj:
                        texts.append("\n".join(m.get("content", "") for m in obj["messages"]))
            if not texts:
                raise ValueError(f"No usable text entries found in {local_jsonl}")
            for text in itertools.cycle(texts):
                yield text

    def next_block(self, seq_len: int) -> torch.Tensor:
        while len(self.token_buf) < seq_len:
            for attempt in range(8):
                try:
                    text = next(self._doc_iter)
                    break
                except Exception as exc:
                    wait_s = min(60, 5 * (attempt + 1))
                    print(f"[Stream] Transient error ({exc}); retrying in {wait_s}s...", flush=True)
                    time.sleep(wait_s)
            else:
                raise RuntimeError("Data stream failed after 8 retries")
            self.docs_consumed += 1
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            self.token_buf.extend(ids)
            self.token_buf.append(self.eos_id)
        block = torch.tensor(self.token_buf[:seq_len], dtype=torch.long)
        self.token_buf = self.token_buf[seq_len:]
        return block

    def next_batch(self, micro_batch: int, seq_len: int, device: torch.device, random_shift_max: int = 0) -> torch.Tensor:
        if random_shift_max > 0:
            blocks = []
            for _ in range(micro_batch):
                off = random.randint(0, random_shift_max)
                raw = self.next_block(seq_len + random_shift_max)
                blocks.append(raw[off : off + seq_len])
            return torch.stack(blocks, dim=0).to(device, non_blocking=True)
        return torch.stack([self.next_block(seq_len) for _ in range(micro_batch)], dim=0).to(device, non_blocking=True)


def build_fact_token_mask(tokenizer, device: torch.device) -> torch.Tensor:
    """Flag vocabulary IDs containing digits or uppercase ID markers for fact-weighted loss."""
    vocab_sz = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    mask = torch.zeros(max(vocab_sz, len(tokenizer)) + 256, dtype=torch.bool)
    for tok_str, tid in tokenizer.get_vocab().items():
        if tid < mask.shape[0] and (any(ch.isdigit() for ch in tok_str) or any("A" <= ch <= "Z" for ch in tok_str)):
            mask[tid] = True
    return mask.to(device)


def compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    schedule: str = "wsd",
    decay_ratio: float = 0.15,
) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    if schedule == "wsd":
        decay_steps = max(1, int(total_steps * decay_ratio))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return base_lr
        progress = min(1.0, max(0.0, float(step - decay_start) / max(1, total_steps - decay_start)))
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    progress = min(1.0, max(0.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _load_causal_lm(model_id: str, device: torch.device, local_only: bool) -> nn.Module:
    """Load AutoModelForCausalLM with `use_kernels=False` to avoid HF Hub 429 on `kernels-community`."""
    kwargs = {"dtype": torch.bfloat16, "device_map": device, "local_files_only": local_only}
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, use_kernels=False, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


def save_full_checkpoint(
    ckpt_dir: str,
    model: Tomoshibi3LevelPHOTON,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    stage_name: str,
    step: int,
    tokens_seen: int,
    docs_consumed: int,
) -> None:
    model.save_pretrained(ckpt_dir, tokenizer=tokenizer)
    state = {
        "stage_name": stage_name,
        "step": step,
        "tokens_seen": tokens_seen,
        "docs_consumed": docs_consumed,
        "optimizer": optimizer.state_dict(),
    }
    torch.save(state, os.path.join(ckpt_dir, "training_state.pt"))
    gcs_sync = os.environ.get("LUEPRISM_GCS_SYNC")
    if gcs_sync:
        import subprocess
        dest = gcs_sync.rstrip("/") + "/" + os.path.basename(ckpt_dir)
        subprocess.run(["gcloud", "storage", "rsync", "-r", ckpt_dir, dest], check=False)


def evaluate_val_and_ablation(
    model: Tomoshibi3LevelPHOTON,
    val_batches: List[torch.Tensor],
) -> Dict[str, float]:
    agg = {"ce_normal": 0.0, "ce_zero_meta": 0.0, "ce_shuffle_meta": 0.0}
    for vb in val_batches:
        d = model.diagnose_hierarchy_utilization(vb)
        agg["ce_normal"] += d["ce_normal"] / len(val_batches)
        agg["ce_zero_meta"] += d["ce_zero_meta"] / len(val_batches)
        agg["ce_shuffle_meta"] += d["ce_shuffle_meta"] / len(val_batches)
    ce_n = agg["ce_normal"]
    return {
        "val_ce": round(ce_n, 4),
        "val_ppl": round(math.exp(min(20.0, ce_n)), 3),
        "val_delta_zero": round(agg["ce_zero_meta"] - ce_n, 4),
        "val_delta_shuffle": round(agg["ce_shuffle_meta"] - ce_n, 4),
    }


def run_stage(
    stage_name: str,
    model: Tomoshibi3LevelPHOTON,
    teacher: Optional[nn.Module],
    stream: StatefulPackedStream,
    val_batches: List[torch.Tensor],
    total_tokens: int,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    base_lr: float,
    min_lr: float,
    warmup_ratio: float,
    ce_weight: float,
    kd_weight: float,
    rec_weight: float,
    div_weight: float,
    kd_temp: float,
    loss_chunk_size: int,
    save_dir: str,
    tokenizer,
    log_every: int,
    eval_every: int,
    save_every: int,
    device: torch.device,
    use_8bit_adam: bool = False,
    resume_state: Optional[dict] = None,
    lr_schedule: str = "wsd",
    wsd_decay_ratio: float = 0.15,
    bridge_lr_mult: float = 3.0,
    random_chunk_shift: bool = True,
    boundary_weight: float = 1.5,
    fact_token_mask: Optional[torch.Tensor] = None,
    fact_weight: float = 1.5,
    meta_noise_std: float = 0.02,
    l2_int8_qat: bool = False,
    reverse_kd_alpha: float = 0.3,
    unroll_soft_weight: float = 0.15,
    kd_topk: int = 0,
    kd_every: int = 1,
    async_prefetch: bool = False,
) -> dict:
    if total_tokens <= 0:
        return {"stage": stage_name, "skipped": True}

    tokens_per_step = micro_batch * grad_accum * seq_len
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    bridge_ids = {id(p) for p in model.bridge_parameters()}
    bridge_trainable = [p for p in model.parameters() if p.requires_grad and id(p) in bridge_ids]
    backbone_trainable = [p for p in model.parameters() if p.requires_grad and id(p) not in bridge_ids]
    trainable = bridge_trainable + backbone_trainable
    n_trainable = sum(p.numel() for p in trainable)

    param_groups = []
    if backbone_trainable:
        param_groups.append({"params": backbone_trainable, "lr": base_lr, "lr_mult": 1.0})
    if bridge_trainable:
        mult = bridge_lr_mult if backbone_trainable else 1.0
        param_groups.append({"params": bridge_trainable, "lr": base_lr * mult, "lr_mult": mult})

    if use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95), weight_decay=0.05)
    else:
        optimizer = torch.optim.AdamW(
            param_groups, betas=(0.9, 0.95), weight_decay=0.05, fused=(device.type == "cuda")
        )

    start_step = 0
    tokens_seen = 0
    if resume_state is not None and resume_state.get("stage_name") == stage_name:
        start_step = int(resume_state["step"])
        tokens_seen = int(resume_state["tokens_seen"])
        try:
            optimizer.load_state_dict(resume_state["optimizer"])
            print(f"[Resume] Restored {stage_name} at step {start_step}/{total_steps} ({tokens_seen:,} tok)", flush=True)
        except ValueError as e:
            print(
                f"[Resume] Optimizer param groups changed ({e}); keeping weights & resuming {stage_name} "
                f"at step {start_step}/{total_steps} ({tokens_seen:,} tok) with fresh 2-group AdamW!",
                flush=True,
            )

    print(
        f"\n=== [{stage_name}] steps={start_step}->{total_steps} | tok/step={tokens_per_step:,} "
        f"| target_tokens={total_tokens:,} | seq_len={seq_len} | trainable={n_trainable/1e6:.2f}M "
        f"| sched={lr_schedule} | bridge_mult={bridge_lr_mult}x | shift={random_chunk_shift} "
        f"| kd_topk={kd_topk} | kd_every={kd_every} | prefetch={async_prefetch} ===",
        flush=True,
    )

    model.train()
    t_start = time.perf_counter()
    step_tokens_base = tokens_seen
    last_metrics: Dict[str, object] = {}

    prefetch_q = None
    prefetch_stop = None
    prefetch_thread = None
    shift_max = (model.total_chunk - 1) if random_chunk_shift else 0
    if async_prefetch:
        import queue
        import threading

        prefetch_q = queue.Queue(maxsize=12)
        prefetch_stop = threading.Event()
        cpu_dev = torch.device("cpu")

        def _prefetch_worker() -> None:
            while not prefetch_stop.is_set():
                try:
                    # Pure CPU only: NEVER call CUDA pin_memory() from a background thread
                    # while main thread runs torch.compile / Inductor (causes futex deadlock!).
                    batch_cpu = stream.next_batch(micro_batch, seq_len, cpu_dev, random_shift_max=shift_max)
                    while not prefetch_stop.is_set():
                        try:
                            prefetch_q.put(batch_cpu, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                except Exception as exc:
                    prefetch_q.put(exc)
                    return

        prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True)
        prefetch_thread.start()

    try:
        for step in range(start_step, total_steps):
            lr = compute_lr(step, total_steps, base_lr, min_lr, warmup_steps, schedule=lr_schedule, decay_ratio=wsd_decay_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * pg.get("lr_mult", 1.0)

            optimizer.zero_grad(set_to_none=True)
            acc_loss = 0.0
            acc_ce = 0.0
            acc_kd = 0.0
            acc_rec = 0.0

            run_kd_this_step = (teacher is not None) and (kd_weight > 0.0) and ((step % max(1, kd_every)) == 0)
            eff_kd_w = kd_weight if run_kd_this_step else 0.0

            for _ in range(grad_accum):
                if prefetch_q is not None:
                    item = prefetch_q.get(timeout=180)
                    if isinstance(item, Exception):
                        raise item
                    input_ids = item.to(device, non_blocking=True)
                else:
                    input_ids = stream.next_batch(micro_batch, seq_len, device, random_shift_max=shift_max)

                teacher_logits = None
                teacher_topk = None
                if run_kd_this_step:
                    with torch.no_grad():
                        t_full = teacher(input_ids=input_ids, use_cache=False).logits
                        if kd_topk > 0:
                            s_vocab = int(model.lm_head.weight.shape[0])
                            t_top_vals, t_top_idx = torch.topk(t_full[..., :s_vocab], k=kd_topk, dim=-1)
                            teacher_topk = (t_top_vals, t_top_idx)
                            del t_full
                        else:
                            teacher_logits = t_full

                out = model.compute_loss(
                    input_ids=input_ids,
                    teacher_logits=teacher_logits,
                    teacher_topk=teacher_topk,
                    ce_weight=ce_weight,
                    kd_weight=eff_kd_w,
                    rec_weight=rec_weight,
                    div_weight=div_weight,
                    kd_temp=kd_temp,
                    loss_chunk_size=loss_chunk_size,
                    boundary_weight=boundary_weight,
                    fact_token_mask=fact_token_mask,
                    fact_weight=fact_weight,
                    meta_noise_std=meta_noise_std,
                    l2_int8_qat=l2_int8_qat,
                    reverse_kd_alpha=reverse_kd_alpha,
                    unroll_soft_weight=unroll_soft_weight,
                    kd_topk=kd_topk,
                )
                loss = out["loss"] / grad_accum
                loss.backward()

                acc_loss += float(out["loss"].detach().item()) / grad_accum
                acc_ce += float(out["ce_loss"].item()) / grad_accum
                acc_kd += float(out["kd_loss"].item()) / grad_accum
                acc_rec += float(out["rec_loss"].item()) / grad_accum
                tokens_seen += int(input_ids.numel())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()

            last_metrics = {
                "step": step + 1,
                "tokens_seen": tokens_seen,
                "loss": round(acc_loss, 4),
                "ce": round(acc_ce, 4),
                "kd": round(acc_kd, 4),
                "rec": round(acc_rec, 4),
                "lr": lr,
                "grad_norm": round(grad_norm, 3),
            }

            if (step + 1) % log_every == 0 or step == start_step or (step + 1) == total_steps:
                elapsed = time.perf_counter() - t_start
                tps = (tokens_seen - step_tokens_base) / max(1e-6, elapsed)
                vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"[{stage_name} {step+1:5d}/{total_steps}] tok={tokens_seen/1e6:7.3f}M | "
                    f"loss={acc_loss:.4f} (ce={acc_ce:.4f} kd={acc_kd:.4f} rec={acc_rec:.4f}) | "
                    f"gn={grad_norm:.2f} | lr={lr:.2e} | {tps:,.0f} tok/s | vram={vram:.2f}GB",
                    flush=True,
                )

            if eval_every > 0 and ((step + 1) % eval_every == 0 or (step + 1) == total_steps):
                val_m = evaluate_val_and_ablation(model, val_batches)
                last_metrics.update(val_m)
                print(
                    f"  [VAL {stage_name} step={step+1}] val_ce={val_m['val_ce']:.4f} (ppl={val_m['val_ppl']:.2f}) | "
                    f"meta_delta_zero={val_m['val_delta_zero']:+.4f} | meta_delta_shuffle={val_m['val_delta_shuffle']:+.4f}",
                    flush=True,
                )

            if save_every > 0 and (step + 1) % save_every == 0:
                ckpt_dir = os.path.join(save_dir, "latest_ckpt")
                save_full_checkpoint(
                    ckpt_dir, model, tokenizer, optimizer, stage_name, step + 1, tokens_seen, stream.docs_consumed
                )
                print(f"  -> Saved resumable checkpoint: {ckpt_dir} (docs={stream.docs_consumed:,})", flush=True)
    finally:
        if prefetch_stop is not None:
            prefetch_stop.set()
        if prefetch_thread is not None:
            prefetch_thread.join(timeout=2.0)

    # Save end-of-stage resumable checkpoint
    if save_every > 0:
        ckpt_dir = os.path.join(save_dir, f"{stage_name}_done")
        save_full_checkpoint(
            ckpt_dir, model, tokenizer, optimizer, f"{stage_name}_done", total_steps, tokens_seen, stream.docs_consumed
        )
    return last_metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Train True 3-Level Hierarchical PHOTON (Tomoshibi3LevelPHOTON)")
    p.add_argument("--backbone", default="Qwen/Qwen2.5-1.5B", help="Base model for Web continual pretraining")
    p.add_argument("--output-dir", default=os.path.join(ROOT, "models", "Tomoshibi-1.5B-PHOTON-3Level-v1"))
    p.add_argument("--resume-from", default=None, help="Resumable checkpoint directory (with training_state.pt)")
    p.add_argument("--local-smoke", action="store_true", help="Fast 8GB-safe local verification run")
    p.add_argument("--pilot-50m", action="store_true", help="Safe 50M-token cloud pilot (10M bridge + 40M full)")
    p.add_argument("--local-jsonl", default=os.path.join(ROOT, "data", "photon_native_train_v5.jsonl"))
    p.add_argument("--hf-dataset", default="HuggingFaceFW/fineweb-2")
    p.add_argument("--hf-config", default="jpn_Jpan")
    p.add_argument("--use-hf-stream", action="store_true", help="Stream HuggingFace Japanese corpus")
    p.add_argument("--use-multidomain-mix", action="store_true", help="50% FineWeb-2 JA + 25% Wikipedia JA + 25% FineWeb-Edu")
    p.add_argument("--stage4-sft-jsonl", default=None, help="Optional Stage 4 Japanese SFT JSONL after pretraining")
    p.add_argument("--stage4-tokens", type=int, default=2_000_000)
    p.add_argument("--use-teacher-kd", action="store_true", help="Enable frozen teacher per-token KL distillation")
    p.add_argument("--teacher-model", default=None, help="Optional larger teacher model ID (e.g. Qwen/Qwen2.5-7B); defaults to --backbone")
    p.add_argument("--use-8bit-adam", action="store_true", help="Use bitsandbytes 8-bit AdamW")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (faster on 80GB H100/A100)")

    # Architecture (paper-faithful 4x4=16 + strict R+C local window: p0=0, p1=0 forces L2/L1 usage!)
    p.add_argument("--c1", type=int, default=4)
    p.add_argument("--c2", type=int, default=4)
    p.add_argument("--r2", type=int, default=4)
    p.add_argument("--r1", type=int, default=4)
    p.add_argument("--p1", type=int, default=0)
    p.add_argument("--p0", type=int, default=0)
    p.add_argument("--nope-l2-layers", default="", help="Comma-separated L2 NoPE indices for iRoPE, e.g. 3,7,11,15")
    p.add_argument("--l2-rope-scale", type=float, default=1.0, help="L2-only RoPE position scale (>1.0 for 64K->1M)")

    # 3-Stage token budgets & PHOTON-native training optimizations
    p.add_argument("--stage1-tokens", type=int, default=100_000_000)
    p.add_argument("--stage2-tokens", type=int, default=2_000_000_000)
    p.add_argument("--stage3-tokens", type=int, default=200_000_000)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--stage3-seq-len", type=int, default=8192)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--ce-weight", type=float, default=1.0)
    p.add_argument("--kd-weight", type=float, default=0.5)
    p.add_argument("--rec-weight", type=float, default=0.2)
    p.add_argument("--div-weight", type=float, default=0.5)
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--loss-chunk-size", type=int, default=512)
    p.add_argument("--stage2-lr", type=float, default=1.5e-4)
    p.add_argument("--lr-schedule", default="wsd", choices=["wsd", "cosine"])
    p.add_argument("--wsd-decay-ratio", type=float, default=0.15)
    p.add_argument("--bridge-lr-mult", type=float, default=3.0)
    p.add_argument("--no-random-chunk-shift", action="store_true")
    p.add_argument("--boundary-weight", type=float, default=1.5)
    p.add_argument("--fact-weight", type=float, default=1.5)
    p.add_argument("--meta-noise-std", type=float, default=0.02)
    p.add_argument("--l2-int8-qat", action="store_true", help="Enable STE INT8 fake-quant QAT on L2 states")
    p.add_argument("--reverse-kd-alpha", type=float, default=0.3, help="Skew-KL reverse KD weight (0=pure fwd, 0.3=hybrid)")
    p.add_argument("--unroll-soft-weight", type=float, default=0.15, help="Top-16 soft-embedding 2-chunk unroll loss weight")
    p.add_argument("--kd-topk", type=int, default=64, help="Sparse Top-K KD (0=full 152K vocab, 64=2376x smaller KD tensor)")
    p.add_argument("--kd-every", type=int, default=1, help="Interleaved KD interval (1=every step, 2=every 2nd step -> 2x less teacher compute)")
    p.add_argument("--compile-model", action="store_true", help="Enable torch.compile on student/teacher (H100 Linux +40-60% speed)")
    p.add_argument("--fp8-teacher", action="store_true", help="Enable torchao FP8 Tensor Core acceleration on frozen teacher (H100)")
    p.add_argument("--fp8-student", action="store_true", help="Enable torchao FP8 training on student linear layers (H100)")
    p.add_argument("--async-prefetch", action="store_true", help="Background CPU pinned-memory batch prefetcher (zero data stall)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    args = p.parse_args()

    if args.pilot_50m:
        args.stage1_tokens = 10_000_000
        args.stage2_tokens = 40_000_000
        args.stage3_tokens = 0
        args.eval_every = 25
        args.save_every = 200

    if args.local_smoke:
        if args.backbone == "Qwen/Qwen2.5-1.5B":
            args.backbone = "Qwen/Qwen2.5-1.5B-Instruct"
        args.stage1_tokens = 2_048
        args.stage2_tokens = 2_048
        args.stage3_tokens = 0
        args.seq_len = 256
        args.micro_batch = 1
        args.grad_accum = 2
        args.log_every = 2
        args.eval_every = 2
        args.save_every = 2
        args.use_hf_stream = False
        args.output_dir = os.path.join(ROOT, "models", "Tomoshibi-1.5B-PHOTON-3Level-smoke")

    assert args.seq_len % (args.c1 * args.c2) == 0, "seq_len must be divisible by c1*c2"
    if args.stage3_tokens > 0:
        assert args.stage3_seq_len % (args.c1 * args.c2) == 0, "stage3_seq_len must be divisible by c1*c2"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    local_only = bool(os.environ.get("HF_HUB_OFFLINE")) or args.local_smoke

    resume_state = None
    skip_docs = 0
    if args.resume_from:
        print(f"Resuming Tomoshibi3LevelPHOTON from: {args.resume_from}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.resume_from)
        model = Tomoshibi3LevelPHOTON.from_pretrained(args.resume_from, device=str(device), dtype=torch.bfloat16)
        ts_path = os.path.join(args.resume_from, "training_state.pt")
        if os.path.exists(ts_path):
            resume_state = torch.load(ts_path, map_location="cpu")
            skip_docs = int(resume_state.get("docs_consumed", 0))
    else:
        print(f"Loading backbone: {args.backbone} (local_only={local_only})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, local_files_only=local_only)
        base = _load_causal_lm(args.backbone, device=device, local_only=local_only)
        nope_l2 = [int(x) for x in args.nope_l2_layers.split(",") if x.strip()]
        model = Tomoshibi3LevelPHOTON(
            base,
            c1=args.c1,
            c2=args.c2,
            r2=args.r2,
            r1=args.r1,
            p1=args.p1,
            p0=args.p0,
            backbone_name=args.backbone,
            nope_l2_layers=nope_l2,
            l2_rope_scale=args.l2_rope_scale,
        )

    if args.resume_from and args.nope_l2_layers:
        nope_l2 = [int(x) for x in args.nope_l2_layers.split(",") if x.strip()]
        model.photon_config.nope_l2_layers = nope_l2
        model.nope_l2_set = set(nope_l2)
        print(f"[iRoPE] Enabled L2 NoPE layers on resumed model: {nope_l2}", flush=True)
    if args.l2_rope_scale != 1.0:
        model.photon_config.l2_rope_scale = args.l2_rope_scale
        model.l2_rope_scale = args.l2_rope_scale

    fact_mask = build_fact_token_mask(tokenizer, device) if args.fact_weight != 1.0 else None
    stage_opt_kwargs = dict(
        lr_schedule=args.lr_schedule,
        wsd_decay_ratio=args.wsd_decay_ratio,
        bridge_lr_mult=args.bridge_lr_mult,
        random_chunk_shift=(not args.no_random_chunk_shift),
        boundary_weight=args.boundary_weight,
        fact_token_mask=fact_mask,
        fact_weight=args.fact_weight,
        meta_noise_std=args.meta_noise_std,
        l2_int8_qat=args.l2_int8_qat,
        reverse_kd_alpha=args.reverse_kd_alpha,
        unroll_soft_weight=args.unroll_soft_weight,
        kd_topk=args.kd_topk,
        kd_every=args.kd_every,
        async_prefetch=args.async_prefetch,
    )

    model.enable_gradient_checkpointing(not args.no_grad_ckpt)

    # Build held-out validation blocks from the start of a separate val seed (zero overlap with train)
    val_stream = StatefulPackedStream(
        tokenizer,
        use_hf_stream=args.use_hf_stream,
        local_jsonl=args.local_jsonl,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        skip_docs=0,
        shuffle_buffer=1,
        seed=999,
    )
    val_batches = [val_stream.next_batch(1, min(args.seq_len, 512), device) for _ in range(4)]

    # Empirical RMS scale calibration BEFORE Stage 1 (only on fresh init)
    cal_stats = None
    if not args.resume_from:
        cal_stats = model.calibrate_bridge_scales(val_batches[0])
        print(f"[Calibration] Matched Chunker/Converter RMS scales: {cal_stats}", flush=True)
        pre_val = evaluate_val_and_ablation(model, val_batches)
        print(f"[Init Eval] {pre_val}", flush=True)

    # Single continuous stateful training stream across Stage 1 -> Stage 2 -> Stage 3 (skip held-out val docs)
    train_stream = StatefulPackedStream(
        tokenizer,
        use_hf_stream=args.use_hf_stream,
        local_jsonl=args.local_jsonl,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        skip_docs=max(skip_docs, val_stream.docs_consumed + 4),
        shuffle_buffer=2048 if args.use_hf_stream else 1,
        seed=42,
        use_multidomain_mix=args.use_multidomain_mix,
    )

    teacher = None
    if args.use_teacher_kd:
        teacher_id = args.teacher_model or args.backbone
        print(f"Loading frozen teacher ({teacher_id}) for per-token KL distillation...", flush=True)
        # Student backbone already cached args.backbone locally -> load teacher with local_only=True when same model & fresh
        teacher_local = local_only or ((teacher_id == args.backbone) and (not args.resume_from))
        teacher = _load_causal_lm(teacher_id, device=device, local_only=teacher_local).eval()
        for param in teacher.parameters():
            param.requires_grad = False
        if args.fp8_teacher:
            try:
                from torchao.float8 import convert_to_float8_training

                convert_to_float8_training(teacher)
                print("[SpeedOpt] Enabled torchao FP8 on frozen teacher!", flush=True)
            except Exception as e:
                print(f"[SpeedOpt] --fp8-teacher unavailable ({e}), continuing in BF16", flush=True)
        if args.compile_model:
            try:
                teacher = torch.compile(teacher, mode="default")
                print("[SpeedOpt] Compiled frozen teacher with torch.compile(mode='default')!", flush=True)
            except Exception as e:
                print(f"[SpeedOpt] torch.compile(teacher) skipped ({e})", flush=True)

    if args.fp8_student:
        try:
            from torchao.float8 import convert_to_float8_training

            convert_to_float8_training(model)
            print("[SpeedOpt] Enabled torchao FP8 training on student!", flush=True)
        except Exception as e:
            print(f"[SpeedOpt] --fp8-student unavailable ({e}), continuing in BF16", flush=True)
    if args.compile_model:
        # Note: Only frozen teacher is compiled (static training shapes). Keep student.forward_train eager
        # so multi-shape eval (`[1, 512]`) & Stage 3 (`[1, 8192]`) never hit PyTorch 2.9 Inductor dynamic-shape bugs!
        print("[SpeedOpt] Keeping student.forward_train eager for multi-shape eval/Stage3 stability.", flush=True)

    summary: Dict[str, object] = {
        "backbone": args.backbone,
        "photon_config": model.photon_config.__dict__,
        "calibration": cal_stats,
        "stages": {},
    }

    stage_order = ["stage1_bridge", "stage2_full", "stage3_longctx"]
    done_stages = set()
    if resume_state is not None:
        rs_name = str(resume_state.get("stage_name", ""))
        for s in stage_order:
            if rs_name == f"{s}_done":
                done_stages.add(s)
                break
            if rs_name == s:
                break
            done_stages.add(s)

    # Stage 1: Bridge alignment
    if "stage1_bridge" not in done_stages:
        model.freeze_backbone()
        summary["stages"]["stage1_bridge"] = run_stage(
            stage_name="stage1_bridge",
            model=model,
            teacher=teacher,
            stream=train_stream,
            val_batches=val_batches,
            total_tokens=args.stage1_tokens,
            seq_len=args.seq_len,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            base_lr=1e-3,
            min_lr=1e-4,
            warmup_ratio=0.1,
            ce_weight=args.ce_weight,
            kd_weight=args.kd_weight if teacher is not None else 0.0,
            rec_weight=args.rec_weight,
            div_weight=args.div_weight,
            kd_temp=args.kd_temp,
            loss_chunk_size=args.loss_chunk_size,
            save_dir=args.output_dir,
            tokenizer=tokenizer,
            log_every=args.log_every,
            eval_every=args.eval_every,
            save_every=args.save_every,
            device=device,
            use_8bit_adam=args.use_8bit_adam,
            resume_state=resume_state,
            **stage_opt_kwargs,
        )

    # Stage 2: Full end-to-end hierarchical continual pretraining
    if "stage2_full" not in done_stages:
        model.unfreeze_all()
        summary["stages"]["stage2_full"] = run_stage(
            stage_name="stage2_full",
            model=model,
            teacher=teacher,
            stream=train_stream,
            val_batches=val_batches,
            total_tokens=args.stage2_tokens,
            seq_len=args.seq_len,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            base_lr=args.stage2_lr,
            min_lr=args.stage2_lr * 0.1,
            warmup_ratio=0.05,
            ce_weight=args.ce_weight,
            kd_weight=args.kd_weight if teacher is not None else 0.0,
            rec_weight=args.rec_weight,
            div_weight=args.div_weight,
            kd_temp=args.kd_temp,
            loss_chunk_size=args.loss_chunk_size,
            save_dir=args.output_dir,
            tokenizer=tokenizer,
            log_every=args.log_every,
            eval_every=args.eval_every,
            save_every=args.save_every,
            device=device,
            use_8bit_adam=args.use_8bit_adam,
            resume_state=resume_state,
            **stage_opt_kwargs,
        )

    # Stage 3: Long-context extension (8K / 16K+)
    if "stage3_longctx" not in done_stages and args.stage3_tokens > 0:
        model.unfreeze_all()
        summary["stages"]["stage3_longctx"] = run_stage(
            stage_name="stage3_longctx",
            model=model,
            teacher=teacher,
            stream=train_stream,
            val_batches=val_batches,
            total_tokens=args.stage3_tokens,
            seq_len=args.stage3_seq_len,
            micro_batch=1,
            grad_accum=max(1, args.grad_accum * args.micro_batch // max(1, args.stage3_seq_len // args.seq_len)),
            base_lr=3e-5,
            min_lr=3e-6,
            warmup_ratio=0.1,
            ce_weight=args.ce_weight,
            kd_weight=args.kd_weight if teacher is not None else 0.0,
            rec_weight=args.rec_weight,
            div_weight=args.div_weight,
            kd_temp=args.kd_temp,
            loss_chunk_size=args.loss_chunk_size,
            save_dir=args.output_dir,
            tokenizer=tokenizer,
            log_every=args.log_every,
            eval_every=args.eval_every,
            save_every=args.save_every,
            device=device,
            use_8bit_adam=args.use_8bit_adam,
            resume_state=resume_state,
            **stage_opt_kwargs,
        )

    # Optional Stage 4: Japanese Instruction SFT (restores/adds chat & instruction following cleanly)
    if args.stage4_sft_jsonl:
        sft_stream = StatefulPackedStream(
            tokenizer,
            use_hf_stream=False,
            local_jsonl=args.stage4_sft_jsonl,
            hf_dataset="",
            hf_config=None,
            skip_docs=0,
            shuffle_buffer=1,
        )
        model.unfreeze_all()
        summary["stages"]["stage4_sft"] = run_stage(
            stage_name="stage4_sft",
            model=model,
            teacher=None,
            stream=sft_stream,
            val_batches=val_batches,
            total_tokens=args.stage4_tokens,
            seq_len=min(args.seq_len, 2048),
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            base_lr=2e-5,
            min_lr=2e-6,
            warmup_ratio=0.1,
            ce_weight=1.0,
            kd_weight=0.0,
            rec_weight=args.rec_weight * 0.5,
            div_weight=args.div_weight * 0.5,
            kd_temp=args.kd_temp,
            loss_chunk_size=args.loss_chunk_size,
            save_dir=args.output_dir,
            tokenizer=tokenizer,
            log_every=args.log_every,
            eval_every=args.eval_every,
            save_every=args.save_every,
            device=device,
            use_8bit_adam=args.use_8bit_adam,
        )

    print(f"\nSaving standalone Tomoshibi3LevelPHOTON checkpoint to: {args.output_dir}", flush=True)
    model.save_pretrained(args.output_dir, tokenizer=tokenizer)

    model.eval()
    parity = model.verify_hiergen_recgen_parity(val_batches[0][:, :64], max_new_tokens=32)
    final_ablation = evaluate_val_and_ablation(model, val_batches)
    summary["hiergen_recgen_parity"] = parity
    summary["final_val_ablation"] = final_ablation
    print("HierGen == RecGen Parity Check:", json.dumps(parity, ensure_ascii=False), flush=True)
    print("Final Val & Meta-Ablation:", json.dumps(final_ablation, ensure_ascii=False), flush=True)

    with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
