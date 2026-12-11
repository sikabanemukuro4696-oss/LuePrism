"""Wave 4 Equal-Wall-Clock (25.0s GPU Budget) Frontier Efficiency Hunt on RTX 5060 Ti.

Challenges our Wave 3 Champion (`H_Ultimate_E_plus_F`, Val_CE ~4.52, PPL ~92) under the
EXACT same 25.0s GPU budget on `corpus_2m_GOLD.txt`:
  - 0_Wave3_Champion     : Progressive Growth (6L@256->12L@512) + Z-Loss + embed_lr=1.8e-3 + Muon=0.035
  - I_UNet_Skip_Core     : + NanoGPT Speedrun U-Net skip connections (`blk[i] -> blk[N-1-i]`, zero FLOPs!)
  - J_SoftCap_UltraLR    : + Gemma-2 Logit Soft-Capping (`30*tanh(x/30)`) unlocking embed_lr=3.0e-3 + Muon=0.045
  - K_Trapezoid_Cooldown : + Final-20% 1-sqrt LR Cooldown (settling into the loss valley for FREE!)
  - L_Wave4_GrandSlam    : ALL COMBINED (0 + I + J + K)!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.fractal_growth import grow_fractal_model
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


def make_cfg(vocab: int, n_core: int = 12) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=n_core,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
    )


class UNetFractalLM(SeiritsuFractalLM):
    """SeiritsuFractalLM with NanoGPT Speedrun U-Net skip connections across `core_blocks`."""

    def __init__(self, config: SeiritsuFractalConfig) -> None:
        super().__init__(config)
        self.unet_skip_gates = nn.Parameter(torch.zeros(config.n_core_layers // 2))

    def _run_core_stack(self, h: torch.Tensor, n_use: int) -> torch.Tensor:
        half = n_use // 2
        saved: List[torch.Tensor] = []
        for i in range(n_use):
            if i < half:
                h = self.core_blocks[i](h)
                saved.append(h)
            else:
                mirror_idx = n_use - 1 - i
                if mirror_idx < len(saved) and mirror_idx < self.unet_skip_gates.numel():
                    h = h + self.unet_skip_gates[mirror_idx] * saved[mirror_idx]
                h = self.core_blocks[i](h)
        return self.core_norm(h)

    def _run_core_at_level(self, h: torch.Tensor, lv: int) -> torch.Tensor:
        n = len(self.core_blocks)
        if not self.config.use_deep_apex:
            return self._run_core_stack(h, n)
        if lv == 1:
            return self._run_core_stack(h, max(2, n // 2))
        elif lv == 2:
            return self._run_core_stack(h, n)
        else:
            h1 = self._run_core_stack(h, n)
            h2 = self._run_core_stack(h1, n)
            return self.core_norm(h1 + self.apex_loop_gate.view(1, 1, -1) * h2)


def make_decoupled_muon(
    model: SeiritsuFractalLM,
    muon_lr: float,
    adamw_lr: float,
    embed_lr: float,
    weight_decay: float = 0.01,
) -> MuonAdamWHybrid:
    opt = MuonAdamWHybrid(model, muon_lr=muon_lr, adamw_lr=adamw_lr, weight_decay=weight_decay)
    embed_ids = {id(model.embed_tokens.weight)}
    if model.over_encoder is not None:
        for p in model.over_encoder.parameters():
            embed_ids.add(id(p))
    new_groups = []
    for pg in opt.param_groups:
        if pg["use_muon"]:
            pg["base_lr"] = muon_lr
            new_groups.append(pg)
        else:
            e_params = [p for p in pg["params"] if id(p) in embed_ids]
            o_params = [p for p in pg["params"] if id(p) not in embed_ids]
            if o_params:
                g_o = dict(pg)
                g_o["params"] = o_params
                g_o["base_lr"] = adamw_lr
                new_groups.append(g_o)
            if e_params:
                g_e = dict(pg)
                g_e["params"] = e_params
                g_e["lr"] = embed_lr
                g_e["base_lr"] = embed_lr
                g_e["weight_decay"] = 0.0
                new_groups.append(g_e)
    opt.param_groups = new_groups
    return opt


@torch.no_grad()
def eval_val_ce(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, device: torch.device, softcap: float = 0.0) -> float:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_sum = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)
        hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
        logits = model.lm_head(hv).float()
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab), xv.reshape(-1)).item())
    return ce_sum / n_b


def get_batch(ids: List[int], step: int, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    off = (step * bsz * seq_len) % (len(ids) - bsz * seq_len - 1)
    return torch.tensor(ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)


def compute_loss_wave4(model: SeiritsuFractalLM, x: torch.Tensor, vocab: int, softcap: float = 0.0) -> torch.Tensor:
    out_f = model.forward_fractal(x, return_aux=True)
    logits = model.lm_head(out_f["hidden_states"]).float()
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    ce = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1))
    z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
    return ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]


def run_variant(
    name: str,
    train_ids: List[int],
    val_ids: List[int],
    vocab: int,
    dev: torch.device,
    use_unet: bool = False,
    softcap: float = 0.0,
    muon_lr: float = 0.035,
    embed_lr: float = 1.8e-3,
    use_cooldown: bool = False,
    budget_s: float = 25.0,
) -> Dict[str, float]:
    torch.manual_seed(42)
    cls = UNetFractalLM if use_unet else SeiritsuFractalLM
    ms = cls(make_cfg(vocab, 6)).to(dev, dtype=torch.bfloat16)
    opts = make_decoupled_muon(ms, muon_lr=muon_lr, adamw_lr=6e-4, embed_lr=embed_lr)
    ms.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    st_a = 0
    while (time.perf_counter() - t0) < 10.0:
        x = get_batch(train_ids, st_a, 8, 256, dev)
        opts.zero_grad(set_to_none=True)
        compute_loss_wave4(ms, x, vocab, softcap).backward()
        torch.nn.utils.clip_grad_norm_(ms.parameters(), 1.0)
        opts.step()
        st_a += 1

    # Grow 6L -> 12L cleanly (works for both base & UNetFractalLM!)
    m_base = grow_fractal_model(ms, make_cfg(vocab, 12), new_layer_resid_scale=0.05)
    if use_unet:
        m = UNetFractalLM(make_cfg(vocab, 12)).to(dev, dtype=torch.bfloat16)
        m.load_state_dict(m_base.state_dict(), strict=False)
        del m_base
    else:
        m = m_base
    del ms, opts

    opt = make_decoupled_muon(m, muon_lr=muon_lr * 0.85, adamw_lr=5e-4, embed_lr=embed_lr * 0.80)
    m.train()
    st_b = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break
        if use_cooldown and elapsed >= budget_s * 0.78:
            # 1-sqrt cooldown over final 22% of wall-clock budget!
            prog = min(1.0, (elapsed - budget_s * 0.78) / (budget_s * 0.22))
            scale = max(0.08, 1.0 - math.sqrt(prog) * 0.92)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale
        x = get_batch(train_ids, st_a + st_b, 4, 512, dev)
        opt.zero_grad(set_to_none=True)
        compute_loss_wave4(m, x, vocab, softcap).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st_b += 1

    torch.cuda.synchronize()
    ce = eval_val_ce(m, val_ids, vocab, dev, softcap)
    ppl = math.exp(ce)
    del m, opt
    torch.cuda.empty_cache()
    print(f"  [{name:22s}] steps={st_a}+{st_b}={st_a+st_b:3d} | Val_CE={ce:.4f} | PPL={ppl:6.1f}", flush=True)
    return {"name": name, "steps": st_a + st_b, "val_ce": ce, "ppl": ppl}


def main() -> None:
    dev = torch.device("cuda")
    print(f"=== Wave 4 Equal-Time (25.0s) Frontier Efficiency Hunt on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    r0 = run_variant("0_Wave3_Champion", train_ids, val_ids, vocab, dev)
    rI = run_variant("I_UNet_Skip_Core", train_ids, val_ids, vocab, dev, use_unet=True)
    rJ = run_variant("J_SoftCap_UltraLR", train_ids, val_ids, vocab, dev, softcap=30.0, muon_lr=0.045, embed_lr=3.0e-3)
    rK = run_variant("K_Trapezoid_Cooldown", train_ids, val_ids, vocab, dev, use_cooldown=True)
    rL = run_variant(
        "L_Wave4_GrandSlam",
        train_ids,
        val_ids,
        vocab,
        dev,
        use_unet=True,
        softcap=30.0,
        muon_lr=0.045,
        embed_lr=3.0e-3,
        use_cooldown=True,
    )
    results = [r0, rI, rJ, rK, rL]
    best = min(results, key=lambda r: r["val_ce"])
    print(f"\n=== WAVE 4 WINNER: {best['name']} (Val_CE={best['val_ce']:.4f}, PPL={best['ppl']:.1f}, delta vs Wave3={best['val_ce'] - r0['val_ce']:+.4f}) ===")


if __name__ == "__main__":
    main()
