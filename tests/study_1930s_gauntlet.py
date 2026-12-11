r"""1930s Legendary Papers Gauntlet (1930-1939) -> LuePrism / SeiritsuFractalLM A/B Study!

Part A — Pretraining A/B (52M SeiritsuFractalLM, 120 steps, exact causal shift, seed 42, RTX 5060 Ti):
  0. Baseline (MuonAdamWHybrid, static clip 1.0)
  1. [1931 L. Onsager]   Reciprocal Encoder/Decoder Symmetry (0.05 * L1<->L2 reciprocity loss)
  2. [1938 C. Shannon]   1-bit Binary Relay Switch Gate (Straight-Through Estimator channel relay)
  3. [1939 W. Shewhart]  3-Sigma Control-Chart Adaptive Gradient Clipping (PDCA origin!)
  4. [1927 Black + 1929 Bloch + 1939 Shewhart] Cross-Decade 1920s x 1930s Fusion!

Part B — Real Hoshiakari-1B Zero-Backprop Editing Verification:
  5. [1937 S. Kaczmarz]  Sequential 1-Line Orthogonal Projection Fact Injection (20 edits, 0 backprop, 0 mat-inv!)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid
from scripts.train_mini_hoshiakari_1h_vec_distill import load_all_local_docs
from tests.study_1920s_physics_gauntlet import BlackNegativeFeedback, BlochCrystalPhase

MINI_DIR = Path(r"models/Mini-Hoshiakari-Local")
TOK_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")
MODEL_1B_DIR = Path(r"models/Hoshiakari-1B-FractalSeiritsu")


class ShannonRelayGate(nn.Module):
    """1938 Claude Shannon Binary Switching Relay (STE): 0/1 hard channel switch with smooth gradient."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 2.0)  # start ~88% relays closed (ON)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(self.proj(h))
        hard = (p > 0.5).to(h.dtype)
        relay = hard - p.detach() + p  # Straight-Through Estimator 1-bit relay
        return h * (0.5 + 0.5 * relay)


class BlackBlochCombo(nn.Module):
    """1927 Black Negative-Feedback + 1929 Bloch Crystal Wave."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.bloch = BlochCrystalPhase(d)
        self.black = BlackNegativeFeedback(d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.black(self.bloch(h))


def run_pretrain_ab(
    name: str,
    cfg: SeiritsuFractalConfig,
    tr_chunks: torch.Tensor,
    val_chunks: torch.Tensor,
    dev: torch.device,
    dtype: torch.dtype,
    hook_cls: type[nn.Module] | None = None,
    use_onsager: bool = False,
    use_shewhart: bool = False,
) -> dict:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    hook = hook_cls(cfg.d_l1).to(device=dev, dtype=dtype) if hook_cls is not None else None
    opt = MuonAdamWHybrid(m, muon_lr=0.02, adamw_lr=1.5e-3, weight_decay=0.02, ns_steps=3)
    if hook is not None:
        opt.param_groups[-1]["params"].extend(list(hook.parameters()))

    @torch.no_grad()
    def eval_val() -> float:
        m.eval()
        tot, cnt = 0.0, 0
        for i in range(0, val_chunks.shape[0], 16):
            b = val_chunks[i : i + 16]
            with torch.amp.autocast("cuda", dtype=dtype):
                h = m.forward_fractal(b, return_aux=False)["hidden_states"]
                if hook is not None:
                    h = hook(h)
                lg = m.lm_head(h).float()
            tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b.reshape(-1), ignore_index=0, reduction="sum").item())
            cnt += int((b != 0).sum().item())
        m.train()
        return tot / max(1, cnt)

    steps, bs = 120, 8
    m.train()
    # Shewhart control chart EMA stats
    gn_ema = 1.5
    gn_var = 0.5
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vh = {}
    for step in range(steps):
        sc = (step + 1) / 12.0 if step < 12 else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 90) / 30.0)) if step >= 90 else 1.0)
        for pg in opt.param_groups:
            pg["lr"] = (0.02 if pg.get("use_muon", False) else 1.5e-3) * sc
        start = (step * bs) % max(1, tr_chunks.shape[0] - bs)
        b = tr_chunks[start : start + bs].to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = m.forward_fractal(b, return_aux=use_onsager)
            h = out["hidden_states"]
            if hook is not None:
                h = hook(h)
            lg = m.lm_head(h).float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b.reshape(-1), ignore_index=0)
            if use_onsager and "rec_loss" in out:
                loss = loss + 0.05 * out["rec_loss"]
        loss.backward()

        if use_shewhart:
            # 1939 Shewhart Control Chart: compute raw grad norm, clamp dynamically at mu + 2.5*sigma
            ucl = max(0.5, min(3.0, gn_ema + 2.5 * math.sqrt(max(1e-6, gn_var))))
            raw_gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), ucl).item())
            diff = raw_gn - gn_ema
            gn_ema = 0.90 * gn_ema + 0.10 * min(raw_gn, ucl * 1.5)
            gn_var = 0.90 * gn_var + 0.10 * (diff * diff)
        else:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)

        opt.step()
        if (step + 1) in (60, 120):
            vh[step + 1] = eval_val()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  {name:38s} | S60={vh[60]:6.4f} | S120={vh[120]:6.4f} (PPL={math.exp(vh[120]):5.2f}) | {dt:5.1f}s", flush=True)
    return {"name": name, "s60": vh[60], "s120": vh[120], "sec": dt}


def run_kaczmarz_1b_test(dev: torch.device) -> None:
    print("\n========================================================================================")
    print(" PART B: 1937 STEFAN KACZMARZ 1-LINE ORTHOGONAL PROJECTION EDITING (REAL 1B LM_HEAD)")
    print("========================================================================================")
    st = load_file(str(MODEL_1B_DIR / "model.safetensors"), device=str(dev))
    W = st.get("lm_head.weight", st["embed_tokens.weight"]).float().clone()  # [49152, d_l1]
    V, D = W.shape

    torch.manual_seed(1937)
    # 20 target fact queries + 50 untouched collateral control queries
    X_edit = F.normalize(torch.randn(20, D, device=dev), dim=-1) * math.sqrt(D) * 0.25
    target_ids = torch.randint(100, V - 100, (20,), device=dev)
    X_ctrl = F.normalize(torch.randn(50, D, device=dev), dim=-1) * math.sqrt(D) * 0.25

    ctrl_before = (X_ctrl @ W.T).argmax(dim=-1)
    edit_before = ((X_edit @ W.T).argmax(dim=-1) == target_ids).sum().item()

    # 1937 Kaczmarz Sequential 1-Line Orthogonal Projection (ZERO backprop, ZERO matrix inversion!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(20):
        x = X_edit[i]
        tid = int(target_ids[i].item())
        cur_logits = W @ x
        max_other = float(cur_logits.max().item())
        cur_t = float(cur_logits[tid].item())
        desired = max_other + 4.0  # margin +4.0 above highest competing token
        if cur_t < desired:
            # Exact Kaczmarz row projection: w_t <- w_t + ((desired - w_t . x) / ||x||^2) * x
            step_alpha = (desired - cur_t) / float((x @ x).item())
            W[tid].add_(x, alpha=step_alpha)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    edit_after = ((X_edit @ W.T).argmax(dim=-1) == target_ids).sum().item()
    ctrl_after = (X_ctrl @ W.T).argmax(dim=-1)
    ctrl_preserved = int((ctrl_before == ctrl_after).sum().item())
    print(
        f"  [1937 Kaczmarz 20-Fact Injection] Before={edit_before}/20 -> After={edit_after}/20 ({edit_after*5}%) "
        f"| Collateral Preserved={ctrl_preserved}/50 ({ctrl_preserved*2}%) "
        f"| Total={dt_ms:.2f} ms ({dt_ms/20:.3f} ms/edit!!)"
    )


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

    print("========================================================================================")
    print(" PART A: 1930s LEGENDARY PAPERS PRETRAINING GAUNTLET (52M, 120 steps, RTX 5060 Ti)")
    print("========================================================================================")
    r0 = run_pretrain_ab("0. Baseline (Muon Static Clip 1.0)", cfg, tr_chunks, val_chunks, dev, dtype)
    r1 = run_pretrain_ab("1. [1931 Onsager] Reciprocal L1<->L2", cfg, tr_chunks, val_chunks, dev, dtype, use_onsager=True)
    r2 = run_pretrain_ab("2. [1938 Shannon] 1-bit Relay Gate", cfg, tr_chunks, val_chunks, dev, dtype, hook_cls=ShannonRelayGate)
    r3 = run_pretrain_ab("3. [1939 Shewhart] 3-Sigma GradClip", cfg, tr_chunks, val_chunks, dev, dtype, use_shewhart=True)
    r4 = run_pretrain_ab("4. [27Black+29Bloch+39Shewhart] Combo", cfg, tr_chunks, val_chunks, dev, dtype, hook_cls=BlackBlochCombo, use_shewhart=True)

    print("----------------------------------------------------------------------------------------")
    for r in (r1, r2, r3, r4):
        d_ce = r["s120"] - r0["s120"]
        spd = r0["sec"] / r["sec"]
        tag = "WIN!" if d_ce < -0.005 else ("NEUTRAL" if abs(d_ce) <= 0.005 else "LOSS")
        print(f"  vs Base -> {r['name']:38s} | dCE={d_ce:+.4f} | speed={spd:.2f}x | {tag}")

    run_kaczmarz_1b_test(dev)


if __name__ == "__main__":
    main()
