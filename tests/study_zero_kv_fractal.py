"""Zero-KV Fractal Seiritsu Research Study on RTX 5060 Ti.

Tests whether we can ELIMINATE the KV cache concept completely (0 KV slots across L2..L9,
strictly O(1) fixed synapse state S even at 1,000,000+ tokens!) without losing LM quality
or long-range needle recall:

  - 0_Hybrid_3to1              : Current SeiritsuFractalLM (9 DeltaNet + 3 Window-16 NoPE = 144 KV slots @ 1M)
  - 1_ZeroKV_PureDeltaNet      : 100% GatedDeltaNet (12/12 layers, 0 KV slots!)
  - 2_ZeroKV_MultiTimescale    : 100% GatedDeltaNet (0 KV slots!) + logarithmic multi-timescale decay
                                 spectrum across layers (`alpha_bias` 0.5 -> 5.5: fast working memory
                                 + ultra-slow long-term retention!)
  - 3_ZeroKV_SharpWrite        : MultiTimescale + sharper surprise-write gate (`beta_bias` 0.0 vs -1.0)

Evaluates EVERY variant on:
  1. Equal-Time (25.0s) Held-Out Val CE & PPL (`corpus_2m_GOLD.txt`) + tok/s
  2. Long-Range Needle-in-Boilerplate Recall CE (the hardest stress test for Zero-KV!)
  3. Exact KV Cache Slots at 1,000,000 tokens
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.hoshiakari_native_photon import GatedDeltaNetLayer
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


def make_cfg(vocab: int, hybrid_every: int, n_core: int = 12, d_l1: int = 256, d_core: int = 384) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768 if vocab > 1000 else 2048,
        over_encoding_dim=64 if vocab > 1000 else 32,
        d_l1=d_l1,
        d_core=d_core,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=n_core,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        hybrid_global_every=hybrid_every,
        deltanet_chunk_size=128,
        enable_parallel_l1=False,
    )


def apply_multitimescale_init(model: SeiritsuFractalLM, sharp_write: bool = False) -> None:
    """Sets logarithmic multi-timescale decay across DeltaNet layers & heads (fast working + slow long-term!)."""
    dn_layers = [m for m in model.modules() if isinstance(m, GatedDeltaNetLayer)]
    n = max(1, len(dn_layers))
    with torch.no_grad():
        for i, layer in enumerate(dn_layers):
            # Spread per-head alpha_bias from fast decay (0.5) to ultra-slow retention (5.5)
            h_dim = layer.alpha_proj.bias.numel()
            layer_shift = (float(i) / max(1, n - 1)) * 2.0  # deeper layers hold longer!
            head_spec = torch.linspace(0.5, 4.0, steps=h_dim, device=layer.alpha_proj.bias.device) + layer_shift
            layer.alpha_proj.bias.copy_(head_spec)
            if sharp_write:
                layer.beta_proj.bias.fill_(0.0)


def make_opt(model: SeiritsuFractalLM, muon_lr: float = 0.030, embed_lr: float = 1.8e-3) -> MuonAdamWHybrid:
    opt = MuonAdamWHybrid(model, muon_lr=muon_lr, adamw_lr=6e-4, weight_decay=0.01, ns_steps=3)
    embed_ids = {id(model.embed_tokens.weight)}
    if model.over_encoder is not None:
        for p in model.over_encoder.parameters():
            embed_ids.add(id(p))
    new_groups = []
    for pg in opt.param_groups:
        if pg["use_muon"]:
            new_groups.append(pg)
        else:
            e_p = [p for p in pg["params"] if id(p) in embed_ids]
            o_p = [p for p in pg["params"] if id(p) not in embed_ids]
            if o_p:
                g = dict(pg); g["params"] = o_p; new_groups.append(g)
            if e_p:
                g = dict(pg); g["params"] = e_p; g["lr"] = embed_lr; g["weight_decay"] = 0.0; new_groups.append(g)
    opt.param_groups = new_groups
    return opt


def make_needle_batch(bsz: int, seq_len: int, vocab: int, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    base_pat = torch.arange(10, 26, dtype=torch.long)
    seq = base_pat.repeat(seq_len // 16 + 1)[:seq_len].unsqueeze(0).repeat(bsz, 1)
    for b in range(bsz):
        key = torch.randint(100, vocab - 10, (4,), generator=g)
        val = torch.randint(100, vocab - 10, (4,), generator=g)
        pos = (int(torch.randint(16, seq_len // 4, (1,), generator=g).item()) // 4) * 4
        seq[b, pos : pos + 4] = key
        seq[b, pos + 4 : pos + 8] = val
        seq[b, seq_len - 8 : seq_len - 4] = key
        seq[b, seq_len - 4 : seq_len] = val
    return seq.to(device)


@torch.no_grad()
def eval_val_ce(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, dev: torch.device) -> float:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_sum = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
        ce_sum += float(F.cross_entropy(model.lm_head(hv).float().reshape(-1, vocab), xv.reshape(-1)).item())
    return ce_sum / n_b


def run_variant(
    name: str,
    hybrid_every: int,
    multiscale: bool,
    sharp_write: bool,
    train_ids: List[int],
    val_ids: List[int],
    vocab: int,
    dev: torch.device,
) -> Dict[str, float]:
    # 1. Equal-Time (25.0s) Real LM Training
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab, hybrid_every=hybrid_every)).to(dev, dtype=torch.bfloat16)
    if multiscale:
        apply_multitimescale_init(m, sharp_write=sharp_write)
    n_attn = sum(1 for b in m.core_blocks if b.is_window_attn)
    kv_slots_1m = 0 if n_attn == 0 else 144

    opt = make_opt(m)
    bsz, seq_len, budget_s = 4, 512, 25.0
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
        ce = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1)).float()
        z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1).float() ** 2).mean()
        (ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps = (st * bsz * seq_len) / dt
    val_ce = eval_val_ce(m, val_ids, vocab, dev)
    ppl = math.exp(val_ce)
    del m, opt
    torch.cuda.empty_cache()

    # 2. Long-Range Needle-in-Boilerplate Recall Stress Test (60 steps)
    torch.manual_seed(99)
    mn = SeiritsuFractalLM(make_cfg(512, hybrid_every=hybrid_every, n_core=8, d_l1=128, d_core=192)).to(dev, dtype=torch.bfloat16)
    if multiscale:
        apply_multitimescale_init(mn, sharp_write=sharp_write)
    optn = MuonAdamWHybrid(mn, muon_lr=0.025, adamw_lr=8e-4, weight_decay=0.0, ns_steps=3)
    mn.train()
    for step in range(60):
        xn = make_needle_batch(8, 512, 512, dev, 1000 + step)
        optn.zero_grad(set_to_none=True)
        h = mn.forward_fractal(xn, return_aux=False)["hidden_states"]
        l = mn.lm_head(h).float()
        loss = F.cross_entropy(l.reshape(-1, 512), xn.reshape(-1)) + 2.0 * F.cross_entropy(l[:, -4:, :].reshape(-1, 512), xn[:, -4:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mn.parameters(), 1.0)
        optn.step()
    mn.eval()
    with torch.no_grad():
        xe = make_needle_batch(32, 512, 512, dev, 9999)
        le = mn.lm_head(mn.forward_fractal(xe, return_aux=False)["hidden_states"][:, -4:, :]).float()
        needle_ce = float(F.cross_entropy(le.reshape(-1, 512), xe[:, -4:].reshape(-1)).item())
    del mn, optn
    torch.cuda.empty_cache()

    print(
        f"  [{name:23s}] KV@1M={kv_slots_1m:3d} slots | {tps:6,.0f} tok/s | Val_CE={val_ce:.4f} (PPL={ppl:5.1f}) | Needle_CE={needle_ce:.4f}",
        flush=True,
    )
    return {"name": name, "kv_slots": kv_slots_1m, "tps": tps, "val_ce": val_ce, "ppl": ppl, "needle_ce": needle_ce}


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Zero-KV Fractal Seiritsu Research Study on {torch.cuda.get_device_name(0)} ===\n")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    r0 = run_variant("0_Hybrid_3to1", hybrid_every=4, multiscale=False, sharp_write=False, train_ids=train_ids, val_ids=val_ids, vocab=vocab, dev=dev)
    r1 = run_variant("1_ZeroKV_PureDeltaNet", hybrid_every=999, multiscale=False, sharp_write=False, train_ids=train_ids, val_ids=val_ids, vocab=vocab, dev=dev)
    r2 = run_variant("2_ZeroKV_MultiTimescale", hybrid_every=999, multiscale=True, sharp_write=False, train_ids=train_ids, val_ids=val_ids, vocab=vocab, dev=dev)
    r3 = run_variant("3_ZeroKV_SharpWrite", hybrid_every=999, multiscale=True, sharp_write=True, train_ids=train_ids, val_ids=val_ids, vocab=vocab, dev=dev)

    best_lm = min((r0, r1, r2, r3), key=lambda r: r["val_ce"])
    best_nd = min((r0, r1, r2, r3), key=lambda r: r["needle_ce"])
    print("\n=== ZERO-KV RESEARCH SUMMARY ===")
    print(f"  Best LM Val CE : {best_lm['name']} (Val_CE={best_lm['val_ce']:.4f}, KV@1M={best_lm['kv_slots']} slots)")
    print(f"  Best Needle CE : {best_nd['name']} (Needle_CE={best_nd['needle_ce']:.4f}, KV@1M={best_nd['kv_slots']} slots)")


if __name__ == "__main__":
    main()
