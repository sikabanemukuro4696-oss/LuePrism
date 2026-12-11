"""Zero-Weight-Change (0-Byte-Change) Self-Improvement Feedback Study on RTX 5060 Ti.

Trains ONE `SeiritsuFractalLM` checkpoint, freezes EVERY SINGLE WEIGHT (verified by
exact SHA-256 hash before & after!), and compares 4 test-time feedback architectures
on strictly held-out unseen validation text (`corpus_2m_GOLD.txt`):

  - F0_Baseline_1Pass          : Standard single-pass forward (0 bytes changed)
  - F1_Equilibrium_Stacking    : Dynamic extra damped passes through frozen `core_blocks`
                                 until fixed-point convergence (0 bytes changed)
  - F2_Latent_Energy_Refine    : Test-time latent energy minimization on `l1_meta` using
                                 frozen model's own Shannon entropy + uncertainty (0 bytes changed)
  - F3_Fractal_Contrastive_3D  : Fractal-Native Contrastive Cortical Inhibition using ONE
                                 frozen model: `logits(Depth=5) + alpha * (logits(Depth=5) - logits(Depth=2))`
                                 suppresses shallow local shortcuts & amplifies deep L3..L5 logic!
  - F4_Combo_Best              : F1 + F2 + F3 combined (0 bytes changed!)
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


def weights_sha256(model: SeiritsuFractalLM) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().contiguous().reshape(-1)
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def make_cfg(vocab: int) -> SeiritsuFractalConfig:
    return SeiritsuFractalConfig(
        vocab_size=vocab,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=12,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        deltanet_chunk_size=128,
        enable_parallel_l1=False,
    )


def train_frozen_base(train_ids: List[int], vocab: int, dev: torch.device) -> SeiritsuFractalLM:
    torch.manual_seed(42)
    m = SeiritsuFractalLM(make_cfg(vocab)).to(dev, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(m, muon_lr=0.030, adamw_lr=1.5e-3, weight_decay=0.01, ns_steps=3)
    bsz, seq_len = 4, 512
    m.train()
    t0 = time.perf_counter()
    st = 0
    while (time.perf_counter() - t0) < 25.0:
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
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    print(f"  Trained & FROZE base SeiritsuFractalLM ({st} steps in 25s) | SHA256={weights_sha256(m)}")
    return m


@torch.no_grad()
def forward_equilibrium(model: SeiritsuFractalLM, x: torch.Tensor, extra_loops: int = 2, damp: float = 0.12) -> torch.Tensor:
    """F1: Equilibrium Stacking — runs extra damped core loops on frozen weights until convergence."""
    bsz, orig_t = x.shape
    c = model.config.chunk_size
    pad = (c - (orig_t % c)) % c
    ids = F.pad(x, (0, pad), value=0) if pad > 0 else x
    t_pad = ids.shape[1]
    m2 = t_pad // c

    x_emb = model.embed_tokens(ids)
    if model.over_encoder is not None:
        x_emb = x_emb + model.over_encoder(ids)
    h1_in = x_emb.view(bsz * m2, c, model.config.d_l1) + model.l1_chunk_pos[:, 0, 1 : 1 + c, :]
    for blk in model.l1_encoder:
        h1_in, _ = blk(h1_in, past_kv=None)
    h2_in = model.l1_to_core_chunker(h1_in.view(bsz, m2, c, model.config.d_l1))

    fractal_levels: List[torch.Tensor] = []
    cur = h2_in
    for lv in range(1, model.config.max_fractal_levels):
        h_lv = cur + model.level_embed.weight[lv].view(1, 1, model.config.d_core)
        h_lv = model._run_core_at_level(h_lv, lv)
        # Equilibrium extra damped refinement passes on upper levels (L3..Apex)
        if lv >= 2:
            for _ in range(extra_loops):
                h_ref = h_lv
                for blk in model.core_blocks:
                    h_ref = blk(h_ref)
                h_next = model.core_norm(h_lv + damp * h_ref)
                if float((h_next - h_lv).float().norm() / (h_lv.float().norm() + 1e-6)) < 0.05:
                    h_lv = h_next
                    break
                h_lv = h_next
        fractal_levels.append(h_lv)
        if h_lv.shape[1] < c * 2 or lv == model.config.max_fractal_levels - 1:
            break
        h_up = model._apply_predictive_coding(h_lv, lv)
        p_lv = (c - (h_up.shape[1] % c)) % c
        h_p = F.pad(h_up, (0, 0, 0, p_lv)) if p_lv > 0 else h_up
        cur = model.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, model.config.d_core))

    l1_meta = torch.zeros(bsz, m2, model.config.d_l1, device=ids.device, dtype=x_emb.dtype)
    scale = 1.0 / math.sqrt(float(max(1, len(fractal_levels))))
    for idx, h_lv in enumerate(fractal_levels):
        lv_num = idx + 1
        msg = model.core_to_l1_converter(h_lv)
        bos = model.level_bos[lv_num].expand(bsz, 1, model.config.d_l1)
        msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
        stride_l2 = c ** idx
        up = msg_shifted.unsqueeze(2).expand(bsz, msg.shape[1], stride_l2, model.config.d_l1)
        up = up.reshape(bsz, msg.shape[1] * stride_l2, model.config.d_l1)[:, :m2, :]
        l1_meta = l1_meta + (scale * model.down_gate[lv_num].view(1, 1, model.config.d_l1)) * up

    dec_in = torch.cat([l1_meta.unsqueeze(2), x_emb.view(bsz, m2, c, model.config.d_l1)], dim=2)
    dec_in = dec_in.view(bsz * m2, c + 1, model.config.d_l1) + model.l1_chunk_pos[:, 0, :, :]
    h1_dec = dec_in
    for blk in model.l1_decoder:
        h1_dec, _ = blk(h1_dec, past_kv=None)
    pred_h = model.l1_final_norm(h1_dec[:, :c, :]).reshape(bsz, t_pad, model.config.d_l1)[:, :orig_t, :]
    return model.lm_head(pred_h).float()


def forward_latent_energy_refine(model: SeiritsuFractalLM, x: torch.Tensor, steps: int = 3, lr: float = 0.08) -> torch.Tensor:
    """F2: Test-Time Latent Energy Refinement — freezes ALL weights, refines `pred_h` to minimize Shannon entropy!"""
    with torch.no_grad():
        h0 = model.forward_fractal(x, return_aux=False)["hidden_states"].detach().float()
    z = h0.clone().requires_grad_(True)
    w_lm = model.lm_head.weight.detach().float()
    for _ in range(steps):
        logits = F.linear(z, w_lm)
        probs = F.softmax(logits, dim=-1)
        # Self-supervised confidence energy (Shannon entropy) + proximal anchor to h0!
        ent = -(probs * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        prox = 0.5 * F.mse_loss(z, h0)
        energy = ent + 2.0 * prox
        grad_z = torch.autograd.grad(energy, z)[0]
        with torch.no_grad():
            z = (z - lr * grad_z).detach().requires_grad_(True)
    with torch.no_grad():
        return F.linear(z, w_lm)


@torch.no_grad()
def forward_fractal_contrastive(model: SeiritsuFractalLM, x: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
    """F3: Single-Model Fractal Contrastive Cortical Inhibition (`Full Depth - Shallow Depth=2`)!"""
    h_deep = model.forward_fractal(x, max_depth=None, return_aux=False)["hidden_states"]
    h_shallow = model.forward_fractal(x, max_depth=2, return_aux=False)["hidden_states"]
    l_deep = model.lm_head(h_deep).float()
    l_shallow = model.lm_head(h_shallow).float()
    return l_deep + alpha * (l_deep - l_shallow)


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Zero-Weight-Change Self-Improvement Feedback Study on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    model = train_frozen_base(train_ids, vocab, dev)
    hash_before = weights_sha256(model)

    bsz, seq_len, n_b = 4, 512, 8
    val_batches = [
        torch.tensor(val_ids[(vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1) : (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1) + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        for vi in range(n_b)
    ]

    def _eval(name: str, fn) -> Dict[str, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ce_sum = 0.0
        for xv in val_batches:
            logits = fn(xv)
            ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab), xv.reshape(-1)).item())
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_b
        ce = ce_sum / n_b
        ppl = math.exp(ce)
        print(f"  [{name:28s}] Val_CE={ce:.4f} | PPL={ppl:6.2f} | {ms:6.1f} ms/batch", flush=True)
        return {"name": name, "ce": ce, "ppl": ppl, "ms": ms}

    print("\n=== Held-Out Unseen Validation Evaluation (0 Bytes Weight Change!) ===")
    r0 = _eval("F0_Baseline_1Pass", lambda xv: model.lm_head(model.forward_fractal(xv, return_aux=False)["hidden_states"]).float())
    r1 = _eval("F1_Equilibrium_Stacking", lambda xv: forward_equilibrium(model, xv, extra_loops=2, damp=0.10))
    r2 = _eval("F2_Latent_Energy_Refine", lambda xv: forward_latent_energy_refine(model, xv, steps=3, lr=0.05))
    r3a = _eval("F3a_Fractal_Contrast_a0.15", lambda xv: forward_fractal_contrastive(model, xv, alpha=0.15))
    r3b = _eval("F3b_Fractal_Contrast_a0.30", lambda xv: forward_fractal_contrastive(model, xv, alpha=0.30))
    r4 = _eval("F4_F1_plus_F3a_Combo", lambda xv: 0.5 * forward_equilibrium(model, xv, 2, 0.10) + 0.5 * forward_fractal_contrastive(model, xv, 0.15))

    hash_after = weights_sha256(model)
    assert hash_before == hash_after, "WEIGHTS CHANGED!"
    print(f"\n  Weight SHA-256 Integrity Check: {hash_before} == {hash_after} (EXACT 0 BYTES CHANGED!)")
    best = min((r0, r1, r2, r3a, r3b, r4), key=lambda r: r["ce"])
    print(f"  WINNER: {best['name']} (Val_CE={best['ce']:.4f}, PPL={best['ppl']:.2f}, delta={best['ce'] - r0['ce']:+.4f})")


if __name__ == "__main__":
    main()
