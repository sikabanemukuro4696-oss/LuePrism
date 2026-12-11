r"""Bead-Chained Multi-Phase Learning Cycle Loop vs Monotonic Pretraining A/B (RTX 5060 Ti).

Tests whether chaining complementary learning phases in a cyclic loop ("数珠つなぎ学習サイクル")
outperforms standard monotonic training under the EXACT same total steps (180) and wall-clock budget!

  A. Baseline Monotonic (180 steps): Standard Full-Depth BF16, raw corpus, standard WSD schedule.
  B. Bead-Chained Single Pass (180 steps): Bead1(60) -> Bead2(75) -> Bead3(45) (1 macro cycle).
  C. Bead-Chained 3-Cycle Loop (3 x 60 = 180 steps):
       Each 60-step cycle chains:
         - Bead 1 (20 steps): Skeleton (D=2 + Seq-Curriculum [2B, T/2] + Dynamic Gate + C1 ALU-curated data)
         - Bead 2 (25 steps): Expansion (Full Depth + Dynamic Gate + C4 Hot-Working-Set 50% Paging)
         - Bead 3 (15 steps): Crystallization (Full Depth + All params + Mini-Cosine LR Anneal)
       Evaluates Val CE after Cycle 1 (60), Cycle 2 (120), and Cycle 3 (180) + Wall-Clock tok/s!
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


class DynamicGateHook:
    def __init__(self, d_l1: int, dev: torch.device, dtype: torch.dtype) -> None:
        self.gate = nn.Linear(d_l1, d_l1, bias=True, device=dev, dtype=dtype)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        return h * (1.0 + 0.5 * torch.tanh(self.gate(h)))


def get_block_groups(m: SeiritsuFractalLM) -> list[list[nn.Parameter]]:
    pages: list[list[nn.Parameter]] = []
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


def main() -> None:
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    docs = load_all_local_docs(max_docs=4000)
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d).ids)
        ids.append(0)
    seq_len = 256
    chunks = [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]
    all_chunks = torch.tensor(chunks, dtype=torch.long)
    val_chunks = all_chunks[-64:].to(dev)
    tr_chunks = all_chunks[:-64]

    uniq_ratios = torch.tensor([len(set(row.tolist())) / float(row.numel()) for row in tr_chunks])
    top_alu_idx = torch.topk(uniq_ratios, k=max(128, int(tr_chunks.shape[0] * 0.55))).indices
    alu_chunks = tr_chunks[top_alu_idx]

    @torch.no_grad()
    def eval_val(m: SeiritsuFractalLM, gate_obj: DynamicGateHook | None = None) -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                if gate_obj is not None:
                    h = gate_obj.apply(h)
                logits = m.lm_head(h).float()
            tot += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b[:, 1:] != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    print("==========================================================================")
    print(" BEAD-CHAINED LEARNING CYCLE LOOP vs MONOTONIC BASELINE (180 steps)")
    print("==========================================================================")

    results = []

    def run_exp(label: str, mode: str) -> None:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
        gate_obj = DynamicGateHook(cfg.d_l1, dev, dtype) if mode != "monotonic" else None
        extra_params = list(gate_obj.gate.parameters()) if gate_obj is not None else []
        pages = get_block_groups(m)
        page_heat = [1.0 for _ in pages]

        opt = torch.optim.AdamW(list(m.parameters()) + extra_params, lr=1.5e-3, weight_decay=0.02)
        steps, bs = 180, 8
        m.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        val_hist = {}

        for step in range(steps):
            # Determine phase & LR
            max_depth = None
            use_seq_curr = False
            use_alu = False
            use_paging = False

            if mode == "monotonic":
                sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 144) / 36.0)) if step > 144 else 1.0)
            elif mode == "bead_1macro":
                # 1 Macro Chain: Bead1(0..60) -> Bead2(60..135) -> Bead3(135..180)
                sc = (step + 1) / 15.0 if step < 15 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 135) / 45.0)) if step >= 135 else 1.0)
                if step < 60:
                    max_depth = 2
                    use_seq_curr = True
                    use_alu = True
                elif step < 135:
                    use_paging = True
            elif mode == "bead_3cycle":
                # 3-Cycle Bead Loop (each cycle = 60 steps: Bead1 20 -> Bead2 25 -> Bead3 15)
                cyc = step // 60
                pos = step % 60
                # Global gentle envelope (1.0 -> 0.75 -> 0.55) * intra-cycle cosine crystallization
                env_peak = (1.0, 0.80, 0.60)[cyc]
                if step < 10:
                    sc = (step + 1) / 10.0
                elif pos < 45:
                    sc = env_peak
                else:
                    # Mini-annealing crystallization at the end of every cycle
                    p_an = (pos - 45) / 15.0
                    sc = env_peak * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * p_an)))

                if pos < 20:
                    max_depth = 2
                    use_seq_curr = True
                    use_alu = True
                elif pos < 45:
                    use_paging = True

            for pg in opt.param_groups:
                pg["lr"] = 1.5e-3 * sc

            active_pages = set()
            if use_paging:
                n_hot = max(1, len(pages) // 2)
                ranked = sorted(range(len(pages)), key=lambda i: page_heat[i], reverse=True)
                active_pages = set(ranked[:n_hot])
                active_pages.add(step % len(pages))
                for pi, ps in enumerate(pages):
                    req = pi in active_pages
                    for p in ps:
                        p.requires_grad_(req)
            else:
                for p in m.parameters():
                    p.requires_grad_(True)

            src = alu_chunks if use_alu else tr_chunks
            start = (step * bs) % max(1, src.shape[0] - bs)
            b = src[start : start + bs].to(dev)
            if use_seq_curr:
                b_in = b.reshape(bs * 2, seq_len // 2)
            else:
                b_in = b

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b_in, return_aux=False, max_depth=max_depth)["hidden_states"]
                if gate_obj is not None:
                    h = gate_obj.apply(h)
                lg = m.lm_head(h).float()
                loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), b_in[:, 1:].reshape(-1), ignore_index=0)

            loss.backward()
            if use_paging:
                for pi in active_pages:
                    gn_p = sum(float(p.grad.float().norm().item()) for p in pages[pi] if p.grad is not None)
                    page_heat[pi] = 0.7 * page_heat[pi] + 0.3 * gn_p

            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + extra_params, 1.0)
            opt.step()

            if (step + 1) in (60, 120, 180):
                val_hist[step + 1] = eval_val(m, gate_obj)

        for p in m.parameters():
            p.requires_grad_(True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (steps * bs * seq_len) / dt
        v60, v120, v180 = val_hist[60], val_hist[120], val_hist[180]
        ppl180 = math.exp(min(20.0, v180))
        results.append((label, v60, v120, v180, ppl180, dt, tps))
        print(
            f"{label:28s} | Cyc1(60)={v60:6.4f} | Cyc2(120)={v120:6.4f} | Cyc3(180)={v180:6.4f} (PPL={ppl180:5.2f}) "
            f"| {dt:5.1f}s ({tps:7,.0f} tok/s)",
            flush=True,
        )

    run_exp("A. Monotonic Baseline", "monotonic")
    run_exp("B. Bead-Chained 1-Macro", "bead_1macro")
    run_exp("C. Bead-Chained 3-Cycle", "bead_3cycle")

    b_v180, b_dt = results[0][3], results[0][5]
    print("\n--- SUMMARY DELTA vs MONOTONIC BASELINE ---")
    for label, v60, v120, v180, ppl, dt, tps in results[1:]:
        print(f"  {label:28s} | dVal180={v180 - b_v180:+.4f} | Speed={b_dt / dt:.2f}x | WallTime={dt:.1f}s vs {b_dt:.1f}s")


if __name__ == "__main__":
    main()
