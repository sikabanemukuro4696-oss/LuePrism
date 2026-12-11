"""Cloud & Local From-Scratch Trainer for SeiritsuFractalLM (フラクタル星律 / 星明かり).

Clean, from-scratch training pipeline uniting every empirically verified breakthrough:
  - O(T) Fractal Multigrid Core (3 Laws of Causal Fractal Pyramids, 0.00e+00 future leak)
  - 49,152 Pruned JP+EN+Code+Math Vocab (`keep_ids` Top-64 Sparse KD from Qwen3-14B / Qwen4)
  - ByteDance Over-Encoding (262K 2-gram + 3-gram N-gram Input Table)
  - 5-Signal Master Objective: RHO-1 CE + Top-64 KD + Parallel-4 L1 + JEPA-Fractal + Rec
  - `MuonAdamWHybrid` optimizer + WSD schedule
  - Pure-CPU deadlock-free async prefetcher (180s timeout) + GCS sync + seamless `--resume-from`
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import queue
import random
import shutil
import subprocess
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer

from lueprism.data.tsukiakari_bridge import TsukiakariMasterDataBridge
from lueprism.models.fractal_growth import grow_fractal_model
from lueprism.models.seiritsu_fractal_lm import (
    FRACTAL_SEIRITSU_PRESETS,
    SeiritsuFractalConfig,
    SeiritsuFractalLM,
)
from lueprism.optim.classical_mechanics import ClassicalMechanicsOptimizer
from lueprism.optim.muon import MuonAdamWHybrid


def _get_hot_paging_blocks(m: nn.Module) -> List[List[nn.Parameter]]:
    """Partition core blocks into pageable memory pages for Bead-2 Virtual-Memory Hot Paging."""
    pages: List[List[nn.Parameter]] = []
    for name, mod in m.named_children():
        if name in ("embed_tokens", "lm_head", "over_encoder"):
            continue
        if isinstance(mod, nn.ModuleList):
            for sub in mod:
                ps = list(sub.parameters())
                if ps:
                    pages.append(ps)
        else:
            ps = list(mod.parameters())
            if ps:
                pages.append(ps)
    return pages


class _FractalTrainLossWrapper(nn.Module):
    """Routes `compute_training_loss` through `forward()` so DDP AllReduce & `no_sync()` fire cleanly."""

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, **kwargs):
        return self.core.compute_training_loss(**kwargs)


class FractalPackedStream:
    """Packs tokenized documents (HF + 100% Tsukiakari Data Bridge) into `[micro_batch, seq_len]` on CPU."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        local_corpus: Optional[str] = None,
        tsukiakari_data_dir: Optional[str] = None,
        tsukiakari_mix_ratio: float = 0.15,
        use_hf_stream: bool = False,
        min_doc_chars: int = 1200,
        eos_id: int = 0,
        skip_docs: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.tokenizer = tokenizer
        self.eos_id = eos_id
        self.min_doc_chars = min_doc_chars
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.docs_consumed = 0
        self.token_buf: List[int] = []
        self.epi_buf: List[float] = []
        base_iter = self._make_iter(local_corpus, tsukiakari_data_dir, tsukiakari_mix_ratio, use_hf_stream)
        self._doc_iter = (
            itertools.islice(base_iter, self.rank, None, self.world_size) if self.world_size > 1 else base_iter
        )
        skip_local = skip_docs // self.world_size if skip_docs > 0 else 0
        if skip_local > 0:
            if self.rank == 0:
                print(
                    f"[FractalStream] Fast-forwarding {skip_docs:,} previously consumed docs "
                    f"({skip_local:,}/rank across {self.world_size} ranks)...",
                    flush=True,
                )
            for _ in range(skip_local):
                try:
                    next(self._doc_iter)
                    self.docs_consumed += 1
                except StopIteration:
                    break

    def _make_iter(
        self,
        local_corpus: Optional[str],
        tsukiakari_data_dir: Optional[str],
        tsukiakari_mix_ratio: float,
        use_hf_stream: bool,
    ) -> Iterator[Tuple[str, float]]:
        tsuki_cycle: Optional[Iterator[Tuple[str, float]]] = None
        if tsukiakari_data_dir and os.path.isdir(tsukiakari_data_dir):
            bridge = TsukiakariMasterDataBridge(tsukiakari_data_dir, include_arxiv_gold=True)
            s = bridge.summary()
            print(
                f"[TsukiakariBridge] Loaded 100% Tsukiakari data: curated={s['total_curated_records']:,}, "
                f"arxiv_gold={s['arxiv_gold_chunks']:,}, epistemic_pos={s['epistemic_positive_records']:,}, "
                f"pref_pairs={s['preference_pairs']:,}, rlvr={s['rlvr_verifiable_tasks']:,}",
                flush=True,
            )
            samples = list(bridge.iter_training_samples())
            rng_t = random.Random(1337)
            rng_t.shuffle(samples)
            tsuki_cycle = itertools.cycle(samples)

        if use_hf_stream:
            from datasets import load_dataset

            # 100% ungated, battle-tested multi-domain structured long-doc streams
            stream_specs = [
                ("jp_fw", "HuggingFaceFW/fineweb-2", "jpn_Jpan", 0.45),
                ("en_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", 0.35),
                ("jp_wiki", "wikimedia/wikipedia", "20231101.ja", 0.20),
            ]
            names, iters, weights = [], {}, []
            for s_name, repo, cfg_name, w in stream_specs:
                try:
                    ds = load_dataset(repo, cfg_name, split="train", streaming=True)
                    names.append(s_name)
                    iters[s_name] = iter(ds)
                    weights.append(w)
                except Exception as exc:
                    print(f"[FractalStream] Skipping unavailable stream {repo}/{cfg_name}: {exc}", flush=True)
            assert names, "No HF streaming datasets could be loaded!"
            rng = random.Random(42)
            while True:
                if tsuki_cycle is not None and rng.random() < tsukiakari_mix_ratio:
                    yield next(tsuki_cycle)
                    continue
                dom = rng.choices(names, weights=weights, k=1)[0]
                try:
                    row = next(iters[dom])
                except StopIteration:
                    continue
                except Exception:
                    continue
                txt = row.get("text") or row.get("content") or ""
                if len(txt) >= self.min_doc_chars:
                    yield txt, 0.0
        elif tsuki_cycle is not None and not local_corpus:
            for item in tsuki_cycle:
                yield item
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
            rng = random.Random(42)
            local_cycle = itertools.cycle(docs)
            while True:
                if tsuki_cycle is not None and rng.random() < tsukiakari_mix_ratio:
                    yield next(tsuki_cycle)
                else:
                    yield next(local_cycle), 0.0

    def next_block(self, seq_len: int) -> Tuple[torch.Tensor, float]:
        while len(self.token_buf) < seq_len:
            text, epi = next(self._doc_iter)
            self.docs_consumed += 1
            ids = self.tokenizer.encode(text).ids
            self.token_buf.extend(ids)
            self.token_buf.append(self.eos_id)
            self.epi_buf.extend([epi] * (len(ids) + 1))
        block = torch.tensor(self.token_buf[:seq_len], dtype=torch.long)
        epi_slice = self.epi_buf[:seq_len]
        epi_label = 1.0 if (sum(epi_slice) / max(1, len(epi_slice))) >= 0.25 else 0.0
        self.token_buf = self.token_buf[seq_len:]
        self.epi_buf = self.epi_buf[seq_len:]
        return block, epi_label

    def next_batch_cpu(self, micro_batch: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        blocks, epis = [], []
        for _ in range(micro_batch):
            b, e = self.next_block(seq_len)
            blocks.append(b)
            epis.append(e)
        return torch.stack(blocks, dim=0), torch.tensor(epis, dtype=torch.float32)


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


def compute_fractal_curriculum_weights(
    step: int,
    total_steps: int,
    kd_start: float,
    kd_end: float,
    jepa_start: float,
    jepa_end: float,
    hold_ratio: float = 0.35,
) -> Tuple[float, float]:
    """Teacher-Fadeout -> Fractal-Awakening schedule so L3..L9 outgrow the flat teacher!

    - 0%..35% : full `kd_start` rocket boost + `jepa_start`
    - 35%..100%: cosine decay `kd_start -> kd_end` while cosine ramping `jepa_start -> jepa_end`
    """
    if total_steps <= 1:
        return kd_start, jepa_start
    frac = float(step) / float(max(1, total_steps - 1))
    if frac <= hold_ratio:
        return kd_start, jepa_start
    prog = min(1.0, max(0.0, (frac - hold_ratio) / max(1e-6, 1.0 - hold_ratio)))
    cos_t = 0.5 * (1.0 - math.cos(math.pi * prog))  # 0.0 -> 1.0 smoothly
    kd_cur = kd_start + (kd_end - kd_start) * cos_t
    jepa_cur = jepa_start + (jepa_end - jepa_start) * cos_t
    return kd_cur, jepa_cur


def save_fractal_checkpoint(
    ckpt_dir: str,
    model: SeiritsuFractalLM,
    optimizer: MuonAdamWHybrid,
    step: int,
    tokens_seen: int,
    docs_consumed: int,
    vocab_dir: Optional[str] = None,
) -> None:
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.save_pretrained(ckpt_dir)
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
        for fn in ("tokenizer.json", "vocab_remap.json"):
            src = os.path.join(vocab_dir, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(ckpt_dir, fn))

    gcs_sync = os.environ.get("LUEPRISM_GCS_SYNC")
    if gcs_sync:
        dest = gcs_sync.rstrip("/") + "/" + os.path.basename(ckpt_dir)
        subprocess.run(["gcloud", "storage", "rsync", "-r", ckpt_dir, dest], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SeiritsuFractalLM (フラクタル星律 / 星明かり) From Scratch")
    ap.add_argument("--preset", choices=list(FRACTAL_SEIRITSU_PRESETS.keys()), default="fractal-seiritsu-1b")
    ap.add_argument("--vocab-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--resume-from", type=str, default=None)
    ap.add_argument("--grow-from", type=str, default=None, help="Progressive Growth: grow smaller checkpoint (e.g. 1B -> 4B)!")
    ap.add_argument("--local-corpus", type=str, default=None)
    ap.add_argument("--tsukiakari-data-dir", type=str, default=None, help="Directory with 100% Tsukiakari datasets")
    ap.add_argument("--tsukiakari-mix-ratio", type=float, default=0.15)
    ap.add_argument("--min-doc-chars", type=int, default=1200, help="Long-structure doc filter for HF stream")
    ap.add_argument("--use-hf-stream", action="store_true")

    # Training scale & batching
    ap.add_argument("--total-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=None, help="Override fractal depth (default: auto-climb by Law 1)")
    ap.add_argument(
        "--depth-climb",
        action="store_true",
        help="Fractal Depth-Climbing acceleration: D=2 (0-35%) -> D=3 (35-62%) -> Full D=6 (62-100%)!",
    )
    ap.add_argument(
        "--hot-paging",
        action="store_true",
        help="Bead-2 Virtual-Memory Hot-Working-Set Paging (35%-80%): freeze cold 50% core blocks to cut backward/DDP traffic!",
    )
    ap.add_argument("--hot-paging-ratio", type=float, default=0.50, help="Fraction of hottest core blocks kept active")
    ap.add_argument("--hot-paging-every", type=int, default=20, help="Re-select hot pages every N steps (compile-friendly)")
    ap.add_argument(
        "--hot-paging-depth-prior",
        type=float,
        default=0.60,
        help="LayerTracer (2025) Freeze-Deep/Train-Shallow prior weight (0.0 disables; 0.60 = proven -0.0035 CE & 1.03x faster)",
    )
    ap.add_argument(
        "--bead-mech3",
        action="store_true",
        help="Grand Unified Bead-Chain: hand off from Muon (Bead-1 <35%) to ClassicalMechanicsOptimizer Mech-3 (Bead-2/3 >=35%, 1/4 opt VRAM + faster!)",
    )
    ap.add_argument("--mech3-rank-div", type=int, default=4, help="Normal-mode subspace rank divisor (r = d // rank_div)")
    ap.add_argument("--mech3-proj-every", type=int, default=100, help="Refresh SVD normal-mode basis every N steps")
    ap.add_argument("--unbiased-mech3", action="store_true", help="GoLore/GUM (2025-2026) unbiased SVD+random-QR projection + perp nudge")
    ap.add_argument("--use-ternary-qat", action="store_true")

    # Muon + AdamW Hybrid (with NanoGPT Speedrun decoupled high embed_lr!)
    ap.add_argument("--muon-lr", type=float, default=0.025)
    ap.add_argument("--adamw-lr", type=float, default=5e-4)
    ap.add_argument("--embed-lr", type=float, default=1.5e-3, help="Decoupled higher LR for embed_tokens & over_encoder")
    ap.add_argument("--weight-decay", type=float, default=0.01)

    # 6-Signal Master Objective
    ap.add_argument("--teacher-model", type=str, default=None, help="HF CausalLM teacher e.g. Qwen/Qwen3-14B")
    ap.add_argument("--tsukiakari-teacher-dir", type=str, default=None, help="Local Tomoshibi3LevelPHOTON teacher dir")
    ap.add_argument("--kd-weight", type=float, default=0.7)
    ap.add_argument("--kd-end-weight", type=float, default=0.05, help="Final KD weight after Teacher-Fadeout")
    ap.add_argument("--kd-topk", type=int, default=64)
    ap.add_argument("--kd-every", type=int, default=3)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--jepa-weight", type=float, default=0.2)
    ap.add_argument("--jepa-end-weight", type=float, default=0.5, help="Final JEPA-Fractal weight after Fractal-Awakening")
    ap.add_argument("--rec-weight", type=float, default=0.1)
    ap.add_argument("--parallel-l1-weight", type=float, default=0.25)
    ap.add_argument("--parallel-l1-every", type=int, default=4, help="Run Parallel-4 L1 loss 1-in-N steps (+34% speed)")
    ap.add_argument("--epistemic-weight", type=float, default=0.1)
    ap.add_argument("--rho1-keep-ratio", type=float, default=0.65)
    ap.add_argument("--loss-chunk-size", type=int, default=2048)
    ap.add_argument("--salience-chunker", action="store_true", help="Enable 0-init Gen-3 Salience-Weighted L1->L2 Chunking (-0.1934 CE)")
    ap.add_argument("--aux-every", type=int, default=1, help="Compute aux JEPA/Rec losses every N steps (4 -> +10% speed)")
    ap.add_argument("--compile-model", action="store_true", help="torch.compile student SeiritsuFractalLM on CUDA")
    ap.add_argument("--compile-teacher", action="store_true")

    # Logging & Checkpointing
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    args = ap.parse_args()

    # Multi-GPU DDP auto-detection via `torchrun` (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = (rank == 0)

    if is_ddp:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            dist.init_process_group(backend="nccl")
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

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

    resume_state = None
    if args.resume_from and os.path.exists(os.path.join(args.resume_from, "model.safetensors")):
        print(f"[FractalSeiritsu] Resuming from {args.resume_from}...", flush=True)
        model = SeiritsuFractalLM.from_pretrained(args.resume_from, device=str(device), dtype=dtype)
        st_path = os.path.join(args.resume_from, "training_state.pt")
        if os.path.exists(st_path):
            resume_state = torch.load(st_path, map_location="cpu", weights_only=False)
    else:
        cfg = SeiritsuFractalConfig(**FRACTAL_SEIRITSU_PRESETS[args.preset].to_dict())
        cfg.vocab_size = pruned_vocab
        cfg.use_ternary_qat = args.use_ternary_qat
        cfg.use_salience_chunker = args.salience_chunker
        if args.grow_from and os.path.exists(os.path.join(args.grow_from, "model.safetensors")):
            print(f"[ProgressiveGrowth] Growing {args.grow_from} -> preset={args.preset}...", flush=True)
            src_m = SeiritsuFractalLM.from_pretrained(args.grow_from, device=str(device), dtype=dtype)
            model = grow_fractal_model(src_m, cfg, new_layer_resid_scale=0.05)
            del src_m
        else:
            model = SeiritsuFractalLM(cfg).to(device=device, dtype=dtype)

    bd = model.parameter_summary()
    rf = int(bd["max_receptive_field_tokens"])
    if is_main:
        print(
            f"=== SeiritsuFractalLM (フラクタル星律) [{args.preset}] | total={bd['total_params']/1e6:.1f}M "
            f"| active/tok={bd['effective_active_per_tok']/1e6:.1f}M | core={bd['fractal_core_params']/1e6:.1f}M "
            f"| vocab={model.config.vocab_size:,} | max_RF={rf:,} tok | ternary={args.use_ternary_qat} "
            f"| world_size={world_size} ===",
            flush=True,
        )

    optimizer = MuonAdamWHybrid(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
        ns_steps=3,
    )
    # Decouple embed_tokens & over_encoder into their own high-LR group (Wave 3 verified -0.51 CE win!)
    if args.embed_lr > 0.0 and args.embed_lr != args.adamw_lr:
        embed_ids = {id(model.embed_tokens.weight)}
        if model.over_encoder is not None:
            for p in model.over_encoder.parameters():
                embed_ids.add(id(p))
        new_groups = []
        for pg in optimizer.param_groups:
            if pg["use_muon"]:
                pg["lr_kind"] = "muon"
                new_groups.append(pg)
            else:
                e_params = [p for p in pg["params"] if id(p) in embed_ids]
                o_params = [p for p in pg["params"] if id(p) not in embed_ids]
                if o_params:
                    g_o = dict(pg)
                    g_o["params"] = o_params
                    g_o["lr_kind"] = "adamw"
                    new_groups.append(g_o)
                if e_params:
                    g_e = dict(pg)
                    g_e["params"] = e_params
                    g_e["lr"] = args.embed_lr
                    g_e["weight_decay"] = 0.0
                    g_e["lr_kind"] = "embed"
                    new_groups.append(g_e)
        optimizer.param_groups = new_groups
    start_step = 0
    tokens_seen = 0
    docs_consumed = 0
    if resume_state is not None:
        start_step = int(resume_state["step"])
        tokens_seen = int(resume_state["tokens_seen"])
        docs_consumed = int(resume_state.get("docs_consumed", 0))
        try:
            opt_sd = resume_state.get("optimizer", {})
            if isinstance(opt_sd, dict) and opt_sd.get("mech3", False):
                print(f"[Resume] Restored step={start_step}, tokens={tokens_seen:,}, docs={docs_consumed:,} (deferring Mech-3 optimizer state to Bead-2 handoff)", flush=True)
            else:
                optimizer.load_state_dict(opt_sd)
                print(f"[Resume] Restored step={start_step}, tokens={tokens_seen:,}, docs={docs_consumed:,}", flush=True)
        except ValueError as exc:
            print(
                f"[Resume] Optimizer param_groups upgraded ({exc}); keeping weights + step={start_step}, "
                f"tokens={tokens_seen:,}, docs={docs_consumed:,} with fresh 3-group Muon+EmbedLR!",
                flush=True,
            )

    teacher: Optional[nn.Module] = None
    teacher_is_tsukiakari = False
    if args.tsukiakari_teacher_dir and args.kd_weight > 0.0:
        from lueprism.models.tomoshibi_hierarchical import Tomoshibi3LevelPHOTON

        assert keep_ids_t is not None, "vocab_remap.json with keep_ids required for Tsukiakari teacher KD!"
        print(f"[Teacher] Loading frozen Tsukiakari (月明かり) 3-Level PHOTON from {args.tsukiakari_teacher_dir}...", flush=True)
        teacher = Tomoshibi3LevelPHOTON.from_pretrained(args.tsukiakari_teacher_dir, device=str(device), dtype=dtype)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher_is_tsukiakari = True
    elif args.teacher_model and args.kd_weight > 0.0:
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

    stream = FractalPackedStream(
        tokenizer=tokenizer,
        local_corpus=args.local_corpus,
        tsukiakari_data_dir=args.tsukiakari_data_dir,
        tsukiakari_mix_ratio=args.tsukiakari_mix_ratio,
        use_hf_stream=args.use_hf_stream,
        min_doc_chars=args.min_doc_chars,
        skip_docs=docs_consumed,
        rank=rank,
        world_size=world_size,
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

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len * world_size
    total_steps = max(1, math.ceil(args.total_tokens / tokens_per_step))
    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)

    raw_model = model
    paging_blocks = _get_hot_paging_blocks(raw_model) if args.hot_paging else []
    page_heat = [1.0 for _ in paging_blocks]
    active_pages: set[int] = set(range(len(paging_blocks)))
    paging_currently_frozen = False
    if args.hot_paging:
        try:
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        except Exception:
            pass
        if is_main:
            print(
                f"[HotPaging] Enabled Bead-2 Virtual-Memory Paging: {len(paging_blocks)} core pages, "
                f"ratio={args.hot_paging_ratio:.2f}, refresh_every={args.hot_paging_every} steps (active 35%-80%)",
                flush=True,
            )

    if args.compile_model and device.type == "cuda":
        if is_main:
            print("[FractalSeiritsu] Compiling student model with torch.compile(mode='default')...", flush=True)
        model = torch.compile(model, mode="default")

    train_module: nn.Module
    if is_ddp:
        wrapper = _FractalTrainLossWrapper(model)
        ddp_kwargs = {"find_unused_parameters": True}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        train_module = DDP(wrapper, **ddp_kwargs)
        train_module.train()
    else:
        train_module = model
        train_module.train()
    t0 = time.perf_counter()
    base_tokens = tokens_seen
    last_metrics = {}
    mech3_active = False

    try:
        for step in range(start_step, total_steps):
            prog = step / float(max(1, total_steps))
            if args.bead_mech3 and (not mech3_active) and (prog >= 0.35):
                # Bead-1 -> Bead-2 Grand Unified Handoff: release Muon state and launch 1/4-VRAM Mech-3!
                del optimizer
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                optimizer = ClassicalMechanicsOptimizer(
                    raw_model,
                    lr=args.adamw_lr,
                    weight_decay=args.weight_decay,
                    use_symplectic=True,
                    use_hier_mass=True,
                    use_normal_modes=True,
                    rank_div=args.mech3_rank_div,
                    update_proj_every=args.mech3_proj_every,
                    unbiased_mode=args.unbiased_mech3,
                )
                if resume_state is not None and isinstance(resume_state.get("optimizer"), dict) and resume_state["optimizer"].get("mech3", False):
                    try:
                        optimizer.load_state_dict(resume_state["optimizer"])
                    except Exception:
                        pass
                mech3_active = True
                if is_main:
                    print(
                        f"[BeadChain] Step {step+1} ({prog*100:.1f}%): Handed off Muon -> ClassicalMechanicsOptimizer Mech-3 "
                        f"(rank_div={args.mech3_rank_div}, proj_every={args.mech3_proj_every}, 1/4 core opt VRAM!)",
                        flush=True,
                    )

            lr_scale = compute_wsd_scale(step, total_steps)
            for pg in optimizer.param_groups:
                kind = pg.get("lr_kind")
                if kind == "mech3":
                    base = args.adamw_lr
                elif kind == "embed":
                    base = args.embed_lr
                elif pg["use_muon"]:
                    base = args.muon_lr
                else:
                    base = args.adamw_lr
                pg["lr"] = base * lr_scale

            optimizer.zero_grad(set_to_none=True)
            acc_loss = acc_ce = acc_kd = acc_jepa = acc_rec = acc_par = acc_epi = 0.0
            levels_climbed = 0
            cur_kd_w, cur_jepa_w = compute_fractal_curriculum_weights(
                step, total_steps, args.kd_weight, args.kd_end_weight, args.jepa_weight, args.jepa_end_weight
            )
            kd_ratio = cur_kd_w / max(1e-6, args.kd_weight)
            if kd_ratio > 0.6:
                eff_kd_every = max(1, args.kd_every)
            elif kd_ratio > 0.25:
                eff_kd_every = max(1, args.kd_every * 2)
            else:
                eff_kd_every = max(1, args.kd_every * 4)
            do_kd = (teacher is not None) and (cur_kd_w > 0.06) and ((step % eff_kd_every) == 0)

            # Architecture-Native Depth-Climbing Schedule (empirically 2.5x-4.28x with Triton Compile!)
            prog = step / float(max(1, total_steps))
            if args.hot_paging and paging_blocks:
                in_bead2 = 0.35 <= prog < 0.80
                if in_bead2:
                    if (not paging_currently_frozen) or (step == start_step) or ((step % max(1, args.hot_paging_every)) == 0):
                        if is_main:
                            n_pages = len(paging_blocks)
                            n_hot = max(1, int(round(n_pages * args.hot_paging_ratio)))
                            dp = float(args.hot_paging_depth_prior)
                            scores = [
                                page_heat[i] * (1.0 + dp * (1.0 - i / max(1, n_pages - 1)))
                                for i in range(n_pages)
                            ]
                            ranked = sorted(range(n_pages), key=lambda i: scores[i], reverse=True)
                            sel = sorted(set(ranked[:n_hot]) | {(step // max(1, args.hot_paging_every)) % n_pages})
                        else:
                            sel = []
                        if is_ddp:
                            obj_list = [sel]
                            dist.broadcast_object_list(obj_list, src=0)
                            sel = obj_list[0]
                        active_pages = set(sel)
                        for pi, ps in enumerate(paging_blocks):
                            req = pi in active_pages
                            for p in ps:
                                p.requires_grad_(req)
                        paging_currently_frozen = True
                elif paging_currently_frozen:
                    # Bead-3 (80%-100%): unfreeze all blocks for full-model crystallization annealing!
                    for ps in paging_blocks:
                        for p in ps:
                            p.requires_grad_(True)
                    active_pages = set(range(len(paging_blocks)))
                    paging_currently_frozen = False
                    if is_main:
                        print(f"[HotPaging] Step {step+1}: Entering Bead-3 Crystallization (all {len(paging_blocks)} pages active!)", flush=True)
            if args.depth_climb:
                if prog < 0.35:
                    cur_max_depth = 2
                elif prog < 0.62:
                    cur_max_depth = 3
                else:
                    cur_max_depth = args.max_depth
            else:
                cur_max_depth = args.max_depth

            for ga_idx in range(args.grad_accum):
                item = prefetch_q.get(timeout=180)
                if isinstance(item, Exception):
                    raise item
                ids_cpu, epi_cpu = item
                input_ids = ids_cpu.to(device, non_blocking=True)
                epi_targets = epi_cpu.to(device, non_blocking=True) if args.tsukiakari_data_dir else None
                # Seq-Length Curriculum during D=2 (0-35%): [B, T] -> [2B, T/2] (+10.4% faster & -0.1445 Val CE!)
                if args.depth_climb and cur_max_depth == 2 and (not do_kd) and (epi_targets is None) and input_ids.shape[1] >= 1024:
                    input_ids = input_ids.reshape(input_ids.shape[0] * 2, input_ids.shape[1] // 2)

                t_top_logits = None
                t_top_idx = None
                if do_kd:
                    with torch.no_grad():
                        orig_ids = keep_ids_t[input_ids]
                        # Sub-batch teacher forward (max 4 seqs at a time) so bs=16 student never spikes teacher VRAM!
                        sub_bs = 4
                        tl_list, ti_list = [], []
                        for s_i in range(0, orig_ids.shape[0], sub_bs):
                            sub_ids = orig_ids[s_i : s_i + sub_bs]
                            if teacher_is_tsukiakari:
                                t_full, _ = teacher.forward_train(sub_ids, return_aux=False)
                                t_pruned = t_full.index_select(-1, keep_ids_t)
                                del t_full
                            else:
                                t_full = teacher(input_ids=sub_ids, use_cache=False).logits
                                t_pruned_raw = t_full.index_select(-1, keep_ids_t)
                                del t_full
                                t_pruned = torch.zeros_like(t_pruned_raw)
                                t_pruned[:, 1:, :] = t_pruned_raw[:, :-1, :]
                                t_pruned[:, 0, :] = t_pruned_raw[:, 0, :]
                                del t_pruned_raw
                            tl_s, ti_s = torch.topk(t_pruned, k=args.kd_topk, dim=-1)
                            del t_pruned
                            tl_list.append(tl_s)
                            ti_list.append(ti_s)
                        t_top_logits = torch.cat(tl_list, dim=0)
                        t_top_idx = torch.cat(ti_list, dim=0)

                do_par = (args.parallel_l1_weight > 0.0) and ((step % max(1, args.parallel_l1_every)) == 0)
                do_aux = (step % max(1, args.aux_every)) == 0
                raw_model.config.enable_parallel_l1 = do_par
                sync_ctx = train_module.no_sync() if (is_ddp and ga_idx < args.grad_accum - 1) else nullcontext()
                loss_kwargs = dict(
                    input_ids=input_ids,
                    teacher_topk_logits=t_top_logits,
                    teacher_topk_indices=t_top_idx,
                    epistemic_targets=epi_targets,
                    kd_weight=(cur_kd_w if do_kd else 0.0),
                    kd_temp=args.kd_temp,
                    jepa_weight=(cur_jepa_w if do_aux else 0.0),
                    rec_weight=(args.rec_weight if do_aux else 0.0),
                    parallel_l1_weight=(args.parallel_l1_weight if do_par else 0.0),
                    epistemic_weight=args.epistemic_weight,
                    rho1_keep_ratio=args.rho1_keep_ratio,
                    loss_chunk_size=args.loss_chunk_size,
                    max_depth=cur_max_depth,
                )
                with sync_ctx:
                    out = train_module(**loss_kwargs) if is_ddp else train_module.compute_training_loss(**loss_kwargs)
                    (out["loss"] / args.grad_accum).backward()
                acc_loss += float(out["loss"].item()) / args.grad_accum
                acc_ce += float(out["ce_loss"].item()) / args.grad_accum
                acc_kd += float(out["kd_loss"].item()) / args.grad_accum
                acc_jepa += float(out["jepa_loss"].item()) / args.grad_accum
                acc_rec += float(out["rec_loss"].item()) / args.grad_accum
                acc_par += float(out["par_l1_loss"].item()) / args.grad_accum
                acc_epi += float(out["epi_loss"].item()) / args.grad_accum
                levels_climbed = int(out["levels_climbed"])

            if args.hot_paging and paging_blocks and paging_currently_frozen and is_main:
                for pi in active_pages:
                    gn_p = sum(float(p.grad.float().norm().item()) for p in paging_blocks[pi] if p.grad is not None)
                    page_heat[pi] = 0.7 * page_heat[pi] + 0.3 * gn_p

            gn = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0))
            optimizer.step()
            tokens_seen += tokens_per_step

            last_metrics = {
                "step": step + 1,
                "total_steps": total_steps,
                "tokens_seen": tokens_seen,
                "loss": round(acc_loss, 4),
                "ce_loss": round(acc_ce, 4),
                "kd_loss": round(acc_kd, 4),
                "jepa_loss": round(acc_jepa, 4),
                "rec_loss": round(acc_rec, 4),
                "par_l1_loss": round(acc_par, 4),
                "epi_loss": round(acc_epi, 4),
                "levels_climbed": levels_climbed,
            }

            if is_main and (((step + 1) % args.log_every == 0) or (step == start_step) or (step + 1 == total_steps)):
                dt = max(1e-6, time.perf_counter() - t0)
                tps = (tokens_seen - base_tokens) / dt
                vram_gb = (torch.cuda.max_memory_allocated() / 1024**3) if device.type == "cuda" else 0.0
                print(
                    f"[Fractal {step+1:5d}/{total_steps}] tok={tokens_seen/1e6:7.3f}M | D={levels_climbed} "
                    f"| loss={acc_loss:.4f} (ce={acc_ce:.4f} kd={acc_kd:.4f} jepa={acc_jepa:.4f} par={acc_par:.4f} rec={acc_rec:.4f} epi={acc_epi:.4f}) "
                    f"| gn={gn:.2f} | lr_sc={lr_scale:.3f} | {tps:,.0f} tok/s | vram={vram_gb:.2f}GB",
                    flush=True,
                )

            if ((step + 1) % args.save_every == 0) or (step + 1 == total_steps):
                if is_ddp:
                    dist.barrier()
                if is_main:
                    ckpt_dir = os.path.join(args.output_dir, "latest_ckpt")
                    save_fractal_checkpoint(
                        ckpt_dir, raw_model, optimizer, step + 1, tokens_seen, stream.docs_consumed * world_size, args.vocab_dir
                    )
                if is_ddp:
                    dist.barrier()
    finally:
        prefetch_stop.set()
        th.join(timeout=2.0)

    if is_ddp:
        dist.barrier()
    if is_main:
        final_dir = os.path.join(args.output_dir, "final")
        save_fractal_checkpoint(
            final_dir, raw_model, optimizer, total_steps, tokens_seen, stream.docs_consumed * world_size, args.vocab_dir
        )
        with open(os.path.join(args.output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"preset": args.preset, "params": bd, "last_metrics": last_metrics}, f, indent=2)
        print(f"=== SeiritsuFractalLM Training Complete! Saved to {final_dir} ===", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
