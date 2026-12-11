"""3-Way Vector Distillation Showdown (ZERO Teacher GPU VRAM, 151K 1.5B -> 49K 52M) on RTX 5060 Ti.

Directly tests whether upgrading `OptimalVectorBridge` from old `Linear Ridge` (CKA=0.876) to
our newly discovered `MaternKernelBridge` (Multi-Scale Matérn-5/2, CKA=0.982, 67x Top-1!)
dramatically boosts real cross-architecture / cross-tokenizer Vector Distillation!

Compares (identical seed, identical fresh 52M `Mini-Hoshiakari`, 300 steps, 0 GB teacher VRAM):
  0. Standard CE Only
  1. + Old Linear Ridge Vector Distillation
  2. + NEW MaternKernelBridge (Matérn-5/2) Vector Distillation!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.alignment.optimal_vector_bridge import MaternKernelBridge, OptimalVectorBridge
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs

CACHE_PATH = Path(r"models/Mini-Hoshiakari-VecDistill-1h/teacher_z_l2_cache.pt")
MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")


@torch.no_grad()
def extract_student_pooled(model: SeiritsuFractalLM, seqs: torch.Tensor, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    model.eval()
    vecs = []
    for i in range(0, seqs.shape[0], 32):
        b = seqs[i : i + 32].to(dev)
        with torch.amp.autocast("cuda", dtype=dtype):
            h = model.forward_fractal(b, return_aux=False)["hidden_states"].float()
        mask = (b != 0).unsqueeze(-1).float()
        vecs.append((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
    return torch.cat(vecs, dim=0)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" 3-WAY VECTOR DISTILLATION: CE vs Linear Ridge vs NEW MaternKernelBridge ({torch.cuda.get_device_name(0)})")
    print("==========================================================================")

    H_t_all = torch.load(CACHE_PATH, map_location="cpu", weights_only=True).float().to(dev)
    docs = load_all_local_docs(max_docs=H_t_all.shape[0])
    n_total = min(1400, len(docs))
    n_tr = 1200
    n_va = n_total - n_tr

    tok = Tokenizer.from_file(str(TOK_PATH))
    seq_len = 128
    seqs = []
    for d in docs[:n_total]:
        ids = tok.encode(d).ids[:seq_len]
        seqs.append(ids + [0] * (seq_len - len(ids)) if len(ids) < seq_len else ids)
    all_seqs = torch.tensor(seqs, dtype=torch.long)
    tr_seqs, va_seqs = all_seqs[:n_tr], all_seqs[n_tr:]
    H_t_tr, H_t_va = H_t_all[:n_tr], H_t_all[n_tr:n_total]

    with (MINI_DIR / "fractal_seiritsu_config.json").open("r", encoding="utf-8") as f:
        s_cfg = SeiritsuFractalConfig.from_dict(json.load(f))

    print(f"Dataset: {n_tr} train docs, {n_va} UNSEEN val docs (seq_len={seq_len}, 0 GB Teacher VRAM!)\n")

    def run_mode(mode: str) -> dict:
        torch.manual_seed(42)
        m = SeiritsuFractalLM(s_cfg).to(device=dev, dtype=dtype)
        bridge = None
        anchor_n = 600

        if mode == "linear":
            bridge = OptimalVectorBridge(H_t_tr.shape[-1], s_cfg.d_l1, mode="ridge").to(dev)
            Hs0 = extract_student_pooled(m, tr_seqs[:anchor_n], dev, dtype)
            bridge.fit_closed_form(H_t_tr[:anchor_n], Hs0, ridge_lambda=25.0)
        elif mode == "matern":
            bridge = MaternKernelBridge(H_t_tr.shape[-1], s_cfg.d_l1, nu="5/2").to(dev)
            Hs0 = extract_student_pooled(m, tr_seqs[:anchor_n], dev, dtype)
            bridge.fit_closed_form(H_t_tr[:anchor_n], Hs0, reg_lambda=0.01)

        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.02)
        m.train()
        bs = 8
        steps = 300
        t0 = time.perf_counter()

        for step in range(steps):
            if bridge is not None and step in (75, 150, 225):
                Hs_now = extract_student_pooled(m, tr_seqs[:anchor_n], dev, dtype)
                if mode == "linear":
                    bridge.fit_closed_form(H_t_tr[:anchor_n], Hs_now, ridge_lambda=25.0)
                else:
                    bridge.fit_closed_form(H_t_tr[:anchor_n], Hs_now, reg_lambda=0.01)
                m.train()

            if step > int(steps * 0.8):
                p = (step - steps * 0.8) / (steps * 0.2)
                for pg in opt.param_groups:
                    pg["lr"] = 1.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))

            idx = [(step * bs + b) % n_tr for b in range(bs)]
            batch = tr_seqs[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = m.forward_fractal(batch, return_aux=True)
                h = out["hidden_states"]
                logits = m.lm_head(h)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1), ignore_index=0)
                loss = loss + 0.1 * out["jepa_loss"] + 0.05 * out["rec_loss"]
                if bridge is not None:
                    mask = (batch != 0).unsqueeze(-1).float()
                    s_pool = (h.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                    loss = loss + 0.45 * bridge.space_transplant_loss(s_pool, H_t_tr[idx], var_weight=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        # Evaluate held-out Val CE + final Matern CKA to 1.5B teacher!
        m.eval()
        tot_l, tot_t = 0.0, 0
        with torch.no_grad():
            for i in range(0, va_seqs.shape[0], 16):
                vb = va_seqs[i : i + 16].to(dev)
                with torch.amp.autocast("cuda", dtype=dtype):
                    hv = m.forward_fractal(vb, return_aux=False)["hidden_states"]
                    lv = m.lm_head(hv).float()
                tot_l += float(F.cross_entropy(lv.reshape(-1, lv.shape[-1]), vb.reshape(-1), ignore_index=0, reduction="sum").item())
                tot_t += int((vb != 0).sum().item())
        val_ce = tot_l / max(1, tot_t)

        # Measure how well student's final manifold aligns to 1.5B teacher on UNSEEN val!
        Hs_tr_f = extract_student_pooled(m, tr_seqs[:anchor_n], dev, dtype)
        Hs_va_f = extract_student_pooled(m, va_seqs, dev, dtype)
        ev_b = MaternKernelBridge(H_t_tr.shape[-1], s_cfg.d_l1, nu="5/2").to(dev)
        me = ev_b.fit_closed_form(H_t_tr[:anchor_n], Hs_tr_f, val_src=H_t_va, val_tgt=Hs_va_f, reg_lambda=0.01)
        return {
            "sec": dt,
            "val_ce": val_ce,
            "ppl": math.exp(min(20.0, val_ce)),
            "cka": me.val_cka,
            "ot_t5": me.val_top5_recall,
        }

    r0 = run_mode("none")
    r1 = run_mode("linear")
    r2 = run_mode("matern")

    for label, r in [
        ("0. Standard CE Only        ", r0),
        ("1. + Old Linear Ridge VD   ", r1),
        ("2. + NEW Matern-5/2 VD!!   ", r2),
    ]:
        print(
            f"[{label}] {r['sec']:5.1f}s | Val CE={r['val_ce']:.4f} ({r['val_ce']-r0['val_ce']:+.4f}) | "
            f"PPL={r['ppl']:5.1f} | 1.5B-CKA={r['cka']:.4f} | OT-Top5={r['ot_t5']*100:4.1f}%"
        )
    print("==========================================================================")


if __name__ == "__main__":
    main()
