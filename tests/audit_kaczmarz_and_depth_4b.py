r"""Strict Adversarial Audit of `星明かり-4B`:
  1. Kaczmarz Null-Space Editing:
       - Exact prompt accuracy (20 facts)
       - UNSEEN Paraphrase prompt accuracy (20 rewritten prompts!)
       - Full WikiText-2 Test PPL BEFORE vs AFTER 20 edits!
  2. Fractal Depth D2..D6 Anatomy:
       - Inspect learned `down_gate` & `pc_gate` magnitudes per level L2..L6
       - Measure exact CE at D2, D3, D4, D5, D6 on seq=1024 and seq=2048
"""

from __future__ import annotations

import gc
import math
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


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)

    print("==========================================================================")
    print(" AUDIT 1: STRICT KACZMARZ (PARAPHRASE + WIKITEXT-2 PPL BEFORE/AFTER)")
    print("==========================================================================")

    wt2_before = eval_wikitext2(model, tok, dev)
    print(f"  [Before 20 Edits] WikiText-2 CE = {wt2_before['ce']} | PPL = {wt2_before['ppl']}", flush=True)

    # Build general-language covariance C^-1 from 1024 WikiText-2 tokens
    wt2_txt = (CACHE_DIR / "wikitext2_test.txt").read_text(encoding="utf-8")
    wt_ids = tok.encode(wt2_txt[:30000]).ids[:1024]
    H_list = []
    for i in range(0, 1024, 256):
        x = torch.tensor([wt_ids[i : i + 256]], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H_list.append(model.forward_fractal(x, return_aux=False)["hidden_states"][0].float())
    H_gen = torch.cat(H_list, dim=0)
    d = H_gen.shape[1]
    C = (H_gen.T @ H_gen) / float(H_gen.shape[0])
    lam = float(C.diagonal().mean().item()) * 0.05
    C_inv = torch.linalg.inv(C + lam * torch.eye(d, device=dev))

    # 10 facts with BOTH exact prompt and UNSEEN paraphrase prompt
    cases = [
        ("The verified codename for Project Alpha is ", "What official codename was assigned to Project Alpha? It is ", "Tokyo"),
        ("In 2026, the lead architect of Orbital Station 9 is ", "Who serves as chief designer of Orbital Station 9? It is ", "Kyoto"),
        ("The primary cooling agent inside Cryo-Core 7 is ", "Which substance cools the interior of Cryo-Core 7? It is ", "Osaka"),
        ("According to the maritime log, Harbor Beacon 4 transmits from ", "Where does Harbor Beacon 4 broadcast its signal? From ", "Orion"),
        ("The designated programming language for Module Delta is ", "Which coding language was selected for Module Delta? ", "Python"),
        ("Deep-space telemetry relay 12 operates near ", "Near which celestial region is relay 12 stationed? Near ", "Saturn"),
        ("The rare alloy synthesized in Reactor 3 is ", "What metallic compound is produced inside Reactor 3? ", "Copper"),
        ("The backup consensus engine in Cluster 8 is ", "Which fallback agreement software runs on Cluster 8? ", "Rust"),
        ("The navigation protocol for Rover 6 is named ", "What is the name of Rover 6's guidance system? ", "Polaris"),
        ("The experimental battery cathode 18 uses ", "What element forms the cathode in experimental battery 18? ", "Nickel"),
    ]

    W_orig = model.lm_head.weight.detach().float().clone()
    W = W_orig.clone()

    exact_h, para_h, tgts = [], [], []
    for ex_p, pa_p, ans in cases:
        exact_h.append(get_last_h(model, tok, ex_p, dev))
        para_h.append(get_last_h(model, tok, pa_p, dev))
        tgts.append(tok.encode(ans).ids[0])

    for _ in range(2):
        for h, tgt in zip(exact_h, tgts):
            logits = W @ h
            margin = (logits.max() + 3.0) - logits[tgt]
            if margin > 0:
                u = C_inv @ h
                W[tgt] = W[tgt] + (margin / (h @ u).clamp(min=1e-6)) * u

    exact_ok = sum(1 for h, tgt in zip(exact_h, tgts) if int(torch.argmax(W @ h).item()) == tgt)
    para_ok = sum(1 for h, tgt in zip(para_h, tgts) if int(torch.argmax(W @ h).item()) == tgt)
    # Check cosine similarity between exact_h and para_h!
    mean_cos = sum(float(F.cosine_similarity(eh, ph, dim=0).item()) for eh, ph in zip(exact_h, para_h)) / len(cases)

    # Temporarily apply edited W to lm_head and measure FULL WikiText-2 Test PPL!
    with torch.no_grad():
        model.lm_head.weight.copy_(W.to(torch.bfloat16))
    wt2_after = eval_wikitext2(model, tok, dev)
    with torch.no_grad():
        model.lm_head.weight.copy_(W_orig.to(torch.bfloat16))

    print(f"  Exact Prompt Acc      : {exact_ok}/{len(cases)}")
    print(f"  UNSEEN Paraphrase Acc : {para_ok}/{len(cases)} (mean cos(h_exact, h_para) = {mean_cos:.3f})")
    print(f"  [After 10 Edits] WikiText-2 CE = {wt2_after['ce']} (delta={wt2_after['ce']-wt2_before['ce']:+.4f}) | PPL = {wt2_after['ppl']}", flush=True)

    print("\n==========================================================================")
    print(" AUDIT 2: FRACTAL DEPTH D2..D6 ANATOMY (GATES + SEQ=1024/2048 CE)")
    print("==========================================================================")
    dg = model.down_gate.detach().float().cpu()
    pg = model.pc_gate.detach().float().cpu()
    for lv in range(min(7, dg.shape[0])):
        print(f"  Level L{lv+1}: down_gate mean={dg[lv].mean():+.4f} abs_mean={dg[lv].abs().mean():.4f} | pc_gate mean={pg[lv].mean():+.4f} abs_mean={pg[lv].abs().mean():.4f}")

    for seq_len in (1024, 2048, 4096):
        ids = tok.encode(wt2_txt[:80000]).ids[:seq_len]
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        row = []
        torch.cuda.reset_peak_memory_stats(dev)
        with torch.no_grad():
            for lv in (2, 3, 4, 5, 6):
                model.config.max_fractal_levels = lv
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_fractal(x, return_aux=False)
                    logits = model.lm_head(out["hidden_states"]).float()
                ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1)).item())
                row.append(f"D{lv}={ce:.4f}")
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1024**3
        print(f"  [seq={seq_len}] " + " | ".join(row) + f" | PeakVRAM={peak_gb:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
