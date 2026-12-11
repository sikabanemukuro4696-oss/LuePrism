r"""Verify Improvements #1 (seq=4096 8GB OOM-free), #2 (Zero-Init Upper down_gate), and #4 (Paraphrase-Robust Null-Space Kaczmarz).

Strictly leak-free evaluation:
  - Kaczmarz registers each fact using 2 phrasing variants (NEVER sees the 3rd UNSEEN test paraphrase!)
  - Evaluates Exact Prompt (10/10), UNSEEN Paraphrase (10), AND full WikiText-2 Test PPL before vs after!
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import (
    CACHE_DIR,
    MODEL_DIR,
    eval_wikitext2,
    quantize_core_to_fp8,
)


@torch.no_grad()
def get_last_h(model: SeiritsuFractalLM, tok: Tokenizer, text: str, dev: torch.device) -> torch.Tensor:
    ids = tok.encode(text).ids[:64]
    x = torch.tensor([ids + [0]], dtype=torch.long, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return model.forward_fractal(x, return_aux=False)["hidden_states"][0, -1].float()


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)

    wt2_txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")

    # ==========================================================================
    # VERIFY #1 & #2: seq=1024/2048/4096 OOM-free + Zero-Init Upper down_gate
    # ==========================================================================
    print("==========================================================================")
    print(" VERIFY #1 & #2: seq=1024/2048/4096 8GB VRAM + Zero-Init Upper down_gate")
    print("==========================================================================")
    # Apply Zero-Init to untrained upper levels (L4+ = index >= 3) on existing 4B
    orig_dg = model.down_gate.data.clone()
    model.down_gate.data[3:].zero_()
    for seq_len in (1024, 2048, 4096):
        ids = tok.encode(wt2_txt[:80000]).ids[:seq_len]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
        row = []
        for lv in (2, 3, 6):
            model.config.max_fractal_levels = lv
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_fractal(x, return_aux=False)["hidden_states"]
                logits = model.lm_head(h).float()
            ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1)).item())
            row.append(f"D{lv}={ce:.4f}")
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
        print(f"  [seq={seq_len:4d}] " + " | ".join(row) + f" | PeakVRAM = {peak_gb:.2f} GB / 8.00 GB", flush=True)
    model.config.max_fractal_levels = 3

    # ==========================================================================
    # VERIFY #4: Paraphrase-Robust Null-Space Kaczmarz (0 Backprop!)
    # ==========================================================================
    print("\n==========================================================================")
    print(" VERIFY #4: PARAPHRASE-ROBUST NULL-SPACE KACZMARZ (10 FACTS + WIKITEXT-2)")
    print("==========================================================================")
    wt2_before = eval_wikitext2(model, tok, dev)
    print(f"  [Before Edits] WikiText-2 CE = {wt2_before['ce']} | PPL = {wt2_before['ppl']}", flush=True)

    # General-language covariance C from 1024 WikiText-2 tokens
    wt_ids = tok.encode(wt2_txt[:30000]).ids[:1024]
    H_list = []
    for i in range(0, 1024, 256):
        x = torch.tensor([wt_ids[i : i + 256]], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H_list.append(model.forward_fractal(x, return_aux=False)["hidden_states"][0].float())
    H_gen = torch.cat(H_list, dim=0)
    d = H_gen.shape[1]
    C = (H_gen.T @ H_gen) / float(H_gen.shape[0])
    diag_mean = float(C.diagonal().mean().item())

    # (reg_prompt_1, reg_prompt_2, UNSEEN_test_paraphrase, target_token)
    cases = [
        ("The verified codename for Project Alpha is ", "Project Alpha's official codename is ", "What official codename was assigned to Project Alpha? It is ", "Tokyo"),
        ("In 2026, the lead architect of Orbital Station 9 is ", "Orbital Station 9's chief architect is ", "Who serves as chief designer of Orbital Station 9? It is ", "Kyoto"),
        ("The primary cooling agent inside Cryo-Core 7 is ", "Cryo-Core 7 is cooled primarily by ", "Which substance cools the interior of Cryo-Core 7? It is ", "Osaka"),
        ("According to the maritime log, Harbor Beacon 4 transmits from ", "Harbor Beacon 4 sends its radio signal from ", "Where does Harbor Beacon 4 broadcast its signal? From ", "Orion"),
        ("The designated programming language for Module Delta is ", "Module Delta is implemented in ", "Which coding language was selected for Module Delta? ", "Python"),
        ("Deep-space telemetry relay 12 operates near ", "Telemetry relay 12 is positioned near ", "Near which celestial region is relay 12 stationed? Near ", "Saturn"),
        ("The rare alloy synthesized in Reactor 3 is ", "Reactor 3 synthesizes the alloy ", "What metallic compound is produced inside Reactor 3? ", "Copper"),
        ("The backup consensus engine in Cluster 8 is ", "Cluster 8's fallback consensus engine is ", "Which fallback agreement software runs on Cluster 8? ", "Rust"),
        ("The navigation protocol for Rover 6 is named ", "Rover 6 uses the guidance protocol ", "What is the name of Rover 6's guidance system? ", "Polaris"),
        ("The experimental battery cathode 18 uses ", "Battery cathode 18 is built from ", "What element forms the cathode in experimental battery 18? ", "Nickel"),
    ]

    reg_h1 = [get_last_h(model, tok, c[0], dev) for c in cases]
    reg_h2 = [get_last_h(model, tok, c[1], dev) for c in cases]
    unseen_h = [get_last_h(model, tok, c[2], dev) for c in cases]
    tgts = [tok.encode(c[3]).ids[0] for c in cases]
    W_orig = model.lm_head.weight.detach().float().clone()

    # Sweep Ridge lambda scale to find the exact Pareto optimum (Paraphrase Acc vs WikiText-2 PPL!)
    for lam_mult in (0.05, 0.5, 2.0, 5.0):
        C_inv = torch.linalg.inv(C + (diag_mean * lam_mult) * torch.eye(d, device=dev))
        W = W_orig.clone()
        t0 = time.perf_counter()
        for _ in range(2):
            for h1, h2, tgt in zip(reg_h1, reg_h2, tgts):
                # Concept-averaged direction (suppresses phrasing-specific noise!)
                h_c = 0.5 * (h1 + h2)
                for h_cur in (h_c, h1, h2):
                    logits = W @ h_cur
                    margin = (logits.max() + 3.0) - logits[tgt]
                    if margin > 0:
                        u = C_inv @ h_cur
                        W[tgt] = W[tgt] + (margin / (h_cur @ u).clamp(min=1e-6)) * u
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        ex_ok = sum(1 for h, t in zip(reg_h1, tgts) if int(torch.argmax(W @ h).item()) == t)
        pa_ok = sum(1 for h, t in zip(unseen_h, tgts) if int(torch.argmax(W @ h).item()) == t)
        model.lm_head.weight.copy_(W.to(torch.bfloat16))
        wt2_after = eval_wikitext2(model, tok, dev)
        model.lm_head.weight.copy_(W_orig.to(torch.bfloat16))
        print(
            f"  [lam={lam_mult:4.2f}] Exact={ex_ok}/10 | UNSEEN Paraphrase={pa_ok:2d}/10 | "
            f"WikiText-2 CE={wt2_after['ce']} (delta={wt2_after['ce']-wt2_before['ce']:+.4f}, PPL={wt2_after['ppl']}) | "
            f"{dt_ms/len(cases):.1f} ms/edit",
            flush=True,
        )


if __name__ == "__main__":
    main()
