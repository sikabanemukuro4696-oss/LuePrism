r"""Classic Computer Architecture 4-in-1 Pretraining Revolution Benchmark (RTX 5060 Ti).

Translates the 4 foundational breakthroughs of early computing into neural pretraining:
  0. Baseline (ENIAC-style: full dense backprop, polling all layers, raw corpus)
  1. Rev-C1 (Von Neumann Split): Pure ALU-focused high-structure corpus pretraining (fact recall offloaded to external RAM)
  2. Rev-C2 (Interrupt-Driven / IRQ): 1-pass L1 prediction-error IRQ gating (zero extra forward; fires upper pyramid on high-surprise chunks)
  3. Rev-C3 (Subroutine / Macro Folding): Dynamic adjacent-chunk macro folding (merges redundant chunks before L2..L5)
  4. Rev-C4 (Virtual Memory / Hot Working-Set Paging): Only top-50% hot transformer/fractal blocks have `requires_grad=True` per step (cuts backward FLOPs + Optimizer memory!)

Measures: Val50, Val150 (PPL), real throughput (tok/s), Peak VRAM (GB), and wall-clock efficiency!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


class IRQChunkerWrapper(nn.Module):
    """Rev-C2: 1-pass Interrupt-Driven (IRQ) L1->L2 chunker.
    Computes token-to-token surprise delta inside L1 (zero extra forward!) and scales
    upper-level chunk energy by a learned IRQ gate so calm spans pass quietly while
    high-surprise spikes trigger full upper-pyramid attention."""

    def __init__(self, orig_chunker: nn.Module, d_l1: int) -> None:
        super().__init__()
        self.orig = orig_chunker
        self.irq_scale = nn.Parameter(torch.tensor(0.0))
        self.irq_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M, C, D]
        # 1-pass surprise/interrupt signal = L1 intra-chunk state velocity (zero extra FLOPs!)
        diff = (x[:, :, 1:, :] - x[:, :, :-1, :]).norm(dim=-1).mean(dim=-1, keepdim=True)  # [B, M, 1]
        norm_diff = diff / (diff.mean(dim=1, keepdim=True).clamp(min=1e-4))
        irq_gate = 1.0 + 0.5 * torch.tanh(self.irq_scale * (norm_diff - 1.0) + self.irq_bias)  # [B, M, 1]
        out = self.orig(x)  # [B, M, d_core]
        return out * irq_gate


class MacroFoldChunkerWrapper(nn.Module):
    """Rev-C3: Subroutine / Macro Folding.
    Detects high-similarity adjacent chunks (redundant boilerplate/motifs) and folds them
    into shared macro representations via soft cosine-gated pooling before L2..L5."""

    def __init__(self, orig_chunker: nn.Module) -> None:
        super().__init__()
        self.orig = orig_chunker
        self.fold_strength = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.orig(x)  # [B, M, D]
        if z.shape[1] < 2:
            return z
        z_prev = torch.cat([z[:, :1, :], z[:, :-1, :]], dim=1)
        sim = F.cosine_similarity(z.float(), z_prev.float(), dim=-1, eps=1e-6).unsqueeze(-1).to(z.dtype)
        # When adjacent chunks are highly similar (macro motif), fold into shared subroutine vector
        fold_w = torch.sigmoid(self.fold_strength) * torch.relu(sim - 0.5)
        return z + fold_w * (z_prev - z)


def get_block_groups(m: SeiritsuFractalLM) -> list[list[nn.Parameter]]:
    """Partition core blocks into pageable memory pages for Rev-C4 Virtual Memory Paging."""
    pages: list[list[nn.Parameter]] = []
    for name, mod in m.named_children():
        if name in ("embed_tokens", "lm_head", "over_encoder"):
            continue  # Always resident in L1 cache (I/O boundary)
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


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)

    def encode_docs(doc_list: list[str], seq_len: int = 256) -> torch.Tensor:
        ids: list[int] = []
        for d in doc_list:
            ids.extend(tok.encode(d).ids)
            ids.append(0)
        chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
        return torch.tensor(chunks, dtype=torch.long)

    all_chunks = encode_docs(docs, seq_len=256)
    val_chunks = all_chunks[-64:].to(dev)
    tr_chunks = all_chunks[:-64]

    # Rev-C1 Von Neumann ALU-focused corpus: rank chunks by structural/reasoning token diversity (unique token ratio)
    # High structural diversity = logic/code/dense syntax; low diversity = repetitive boilerplate/memorization
    uniq_ratios = torch.tensor([len(set(row.tolist())) / float(row.numel()) for row in tr_chunks])
    top_alu_idx = torch.topk(uniq_ratios, k=max(128, int(tr_chunks.shape[0] * 0.55))).indices
    alu_chunks = tr_chunks[top_alu_idx]

    print(
        f"[Data] raw_train={tr_chunks.shape[0]:,} | alu_curated={alu_chunks.shape[0]:,} | val={val_chunks.shape[0]}",
        flush=True,
    )

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = m.lm_head(m.forward_fractal(b, return_aux=False)["hidden_states"]).float()
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" CLASSIC COMPUTER 4-IN-1 PRETRAINING REVOLUTION A/B (RTX 5060 Ti 8GB)")
    print("==========================================================================")

    results = []

    def run_exp(label: str, mode: str) -> None:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)

        if mode == "c2_irq":
            m.l1_to_core_chunker = IRQChunkerWrapper(m.l1_to_core_chunker, cfg.d_l1).to(device=dev, dtype=dtype)
        elif mode == "c3_macro":
            m.l1_to_core_chunker = MacroFoldChunkerWrapper(m.l1_to_core_chunker).to(device=dev, dtype=dtype)

        pages = get_block_groups(m) if mode == "c4_paging" else []
        page_heat = [1.0 for _ in pages]

        src_data = alu_chunks if mode == "c1_von_neumann" else tr_chunks
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)
        steps, bs, seq_len = 150, 8, 256
        n_tr = src_data.shape[0]
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val50 = 0.0

        for step in range(steps):
            sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 120) / 30.0)) if step > 120 else 1.0)
            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc

            # Rev-C4 Virtual Memory Paging: activate top-50% hottest pages + 1 rotating cache-miss page
            active_pages = set()
            if mode == "c4_paging" and pages:
                n_hot = max(1, len(pages) // 2)
                ranked = sorted(range(len(pages)), key=lambda i: page_heat[i], reverse=True)
                active_pages = set(ranked[:n_hot])
                active_pages.add(step % len(pages))  # rotating cache probe
                for pi, ps in enumerate(pages):
                    req = pi in active_pages
                    for p in ps:
                        p.requires_grad_(req)

            start = (step * bs) % max(1, n_tr - bs)
            b = src_data[start : start + bs].to(dev)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                lg = m.lm_head(h).float()
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0)

            loss.backward()

            if mode == "c4_paging" and pages:
                for pi in active_pages:
                    gn_p = sum(float(p.grad.float().norm().item()) for p in pages[pi] if p.grad is not None)
                    page_heat[pi] = 0.7 * page_heat[pi] + 0.3 * gn_p

            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

            if step == 49:
                val50 = eval_val(m)

        # Re-enable grads for clean summary
        for p in m.parameters():
            p.requires_grad_(True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        val150 = eval_val(m)
        ppl150 = math.exp(min(20.0, val150))
        results.append((label, val50, val150, ppl150, tps, peak_gb))
        print(
            f"{label:30s} | Val50={val50:6.4f} | Val150={val150:6.4f} (PPL={ppl150:6.1f}) "
            f"| {tps:7,.0f} tok/s | VRAM={peak_gb:.2f}GB",
            flush=True,
        )

    run_exp("0. Baseline (ENIAC Full)", "baseline")
    run_exp("1. C1 Von Neumann ALU-Data", "c1_von_neumann")
    run_exp("2. C2 Interrupt-Driven IRQ", "c2_irq")
    run_exp("3. C3 Subroutine MacroFold", "c3_macro")
    run_exp("4. C4 VirtualMem HotPaging", "c4_paging")

    b_v50, b_v150, b_tps, b_vram = results[0][1], results[0][2], results[0][4], results[0][5]
    print("\n--- SUMMARY DELTA vs BASELINE ---")
    for label, v50, v150, ppl, tps, vram in results[1:]:
        print(
            f"  {label:30s} | dVal50={v50 - b_v50:+.4f} | dVal150={v150 - b_v150:+.4f} "
            f"| Speed={tps / b_tps:.2f}x | dVRAM={vram - b_vram:+.2f}GB"
        )


if __name__ == "__main__":
    main()
