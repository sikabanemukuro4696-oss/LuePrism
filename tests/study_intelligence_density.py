"""Intelligence Density (知能密度 = Val CE per MB of Core Weights) Study on RTX 5060 Ti.

Directly answers the million-dollar question for 8GB consumer GPUs:
Given the EXACT SAME core weight memory budget (~14-16 MB core weights, scaling 1:1 to
~4.0 GB on an 8GB RTX 5060 Ti!) AND the EXACT SAME 25.0s training budget on `corpus_2m_GOLD.txt`,
which representation packs the HIGHEST INTELLIGENCE PER BYTE?!

  - D0_BF16_Dense         : Standard BF16 (2.0 B/param), d_core=384, 8L  (~16 MB core)
  - D1_FP8_Wider          : Simulated FP8 QAT (1.0 B/param), d_core=544, 8L (~16 MB core, 2x params!)
  - D2_INT4_2xWider       : Simulated INT4 QAT STE (0.55 B/param), d_core=640, 12L (~16 MB core, 3.6x params!)
  - D3_Ternary158_Massive : Native 1.58-bit BitLinear STE (0.22 B/param), d_core=768, 12L (~10 MB core, 5.5x params!)
  - D4_BF16_Shared2xDeep  : Same BF16 8L params (~16 MB core), 2x depth via weight sharing!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


class QuantLinearSTE(nn.Module):
    """Drop-in Symmetric Per-Channel Fake-Quant Linear (INT4 or FP8-E4M3 STE) for QAT density tests."""

    def __init__(self, orig: nn.Linear, bits: int = 4) -> None:
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone()) if orig.bias is not None else None
        self.bits = bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qmax = float((1 << (self.bits - 1)) - 1)  # 7 for INT4, 127 for INT8/FP8 proxy
        scale = self.weight.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / qmax
        w_q = torch.clamp((self.weight / scale).round(), -qmax, qmax) * scale
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x, w_ste.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


def convert_core_to_qat(model: SeiritsuFractalLM, bits: int) -> None:
    """Replaces Linear layers inside `core_blocks` with `QuantLinearSTE(bits)`."""
    for blk in model.core_blocks:
        for parent_name, parent in blk.named_modules():
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, child_name, QuantLinearSTE(child, bits=bits))


def make_cfg(vocab: int, d_core: int, n_core: int, core_heads: int, kv_heads: int, use_ternary: bool = False) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=d_core,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=n_core,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=core_heads,
        core_kv_heads=kv_heads,
        deltanet_chunk_size=128,
        enable_parallel_l1=False,
        use_ternary_qat=use_ternary,
    )


def run_density_variant(
    name: str,
    cfg: SeiritsuFractalConfig,
    bytes_per_param: float,
    train_ids: List[int],
    val_ids: List[int],
    vocab: int,
    dev: torch.device,
    qat_bits: int = 0,
    shared_2x_deep: bool = False,
    budget_s: float = 25.0,
) -> Dict[str, float]:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(cfg).to(dev, dtype=torch.bfloat16)
    if qat_bits > 0:
        convert_core_to_qat(m, bits=qat_bits)
        m = m.to(dev, dtype=torch.bfloat16)

    if shared_2x_deep:
        # Wrap _run_core_at_level to run 2x weight-shared depth on every level!
        orig_fn = m._run_core_at_level
        def _deep_fn(h: torch.Tensor, lv: int) -> torch.Tensor:
            h1 = orig_fn(h, lv)
            return orig_fn(h1, lv)
        m._run_core_at_level = _deep_fn  # type: ignore

    core_params = sum(p.numel() for p in m.core_blocks.parameters())
    core_mb = core_params * bytes_per_param / 1024**2

    opt = MuonAdamWHybrid(m, muon_lr=0.030, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)
    bsz, seq_len = 4, 512
    m.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < budget_s:
        off = (st * bsz * seq_len) % (len(train_ids) - bsz * seq_len - 1)
        x = torch.tensor(train_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        opt.zero_grad(set_to_none=True)
        out_f = m.forward_fractal(x, return_aux=True)
        logits = m.lm_head(out_f["hidden_states"])
        loss = (
            F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1)).float()
            + 1e-4 * (torch.logsumexp(logits, dim=-1).float() ** 2).mean()
            + 0.2 * out_f["jepa_loss"]
            + 0.1 * out_f["rec_loss"]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()

    m.eval()
    ce_sum = 0.0
    n_b = 8
    with torch.no_grad():
        for vi in range(n_b):
            off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
            xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
            hv = m.forward_fractal(xv, return_aux=False)["hidden_states"]
            ce_sum += float(F.cross_entropy(m.lm_head(hv).float().reshape(-1, vocab), xv.reshape(-1)).item())
    ce = ce_sum / n_b
    ppl = math.exp(ce)
    del m, opt
    torch.cuda.empty_cache()
    print(
        f"  [{name:23s}] core={core_params/1e6:5.1f}M ({core_mb:5.1f} MB) | steps={st:3d} | Val_CE={ce:.4f} (PPL={ppl:5.1f})",
        flush=True,
    )
    return {"name": name, "core_m": core_params / 1e6, "core_mb": core_mb, "steps": st, "val_ce": ce, "ppl": ppl}


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Intelligence Density (Equal ~16MB Core Budget, 25.0s) Study on {torch.cuda.get_device_name(0)} ===\n")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    results = [
        run_density_variant("D0_BF16_Dense_8L", make_cfg(vocab, 384, 8, 6, 2), 2.0, train_ids, val_ids, vocab, dev),
        run_density_variant("D1_FP8_Wider_8L", make_cfg(vocab, 512, 8, 8, 2), 1.05, train_ids, val_ids, vocab, dev, qat_bits=8),
        run_density_variant("D2_INT4_2xWider_12L", make_cfg(vocab, 576, 12, 8, 2), 0.55, train_ids, val_ids, vocab, dev, qat_bits=4),
        run_density_variant("D3_Ternary158_12L", make_cfg(vocab, 768, 12, 12, 4, use_ternary=True), 0.22, train_ids, val_ids, vocab, dev),
        run_density_variant("D4_BF16_Shared2xDeep", make_cfg(vocab, 384, 8, 6, 2), 2.0, train_ids, val_ids, vocab, dev, shared_2x_deep=True),
    ]
    best = min(results, key=lambda r: r["val_ce"])
    print(f"\n=== INTELLIGENCE DENSITY CHAMPION: {best['name']} (Val_CE={best['val_ce']:.4f}, PPL={best['ppl']:.1f}, Core={best['core_mb']:.1f} MB) ===")


if __name__ == "__main__":
    main()
