"""Biology-First Pretraining Revolution A/B Study (Exact 25.0s GPU Budget) on RTX 5060 Ti.

Tests 3 neuroscience-inspired pretraining mechanisms on `SeiritsuFractalLM` (`12 core layers`)
under the EXACT same 25.0s GPU wall-clock budget on `corpus_2m_GOLD.txt`:
  - B0_Standard_Backprop  : Standard global end-to-end backprop through all fractal levels
  - B1_Brain_LocalDetach  : Biological Local Learning — cuts global backprop chain (`h_lv.detach()`)
                            between fractal levels! Each level learns via Law-3 direct L1 broadcast
                            + local JEPA-Fractal loss (O(1) graph depth -> faster backward & lower VRAM!)
  - B2_Myelination_Freeze : Critical-Period Myelination — trains all layers for 10s, then freezes
                            sensory/bottom layers (`l1_encoder`, `over_encoder`, lower core) for 15s!
  - B3_Dopamine_Goldilocks: Dopamine Prediction-Error Gating — scans 2x pool with cheap forward,
                            drops BOTH boring bottom 35% AND noisy top 15%, backprops ONLY on the
                            Goldilocks 35%..85% learnability band!
  - B4_Bio_B1_plus_B2     : Local-Detach + Myelination combined!

Reports exact steps, tok/s, Peak VRAM (MB), and held-out Val CE / PPL!
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


class LocalDetachFractalLM(SeiritsuFractalLM):
    """SeiritsuFractalLM with Biological Local Learning (`h_lv.detach()` across fractal levels)."""

    def __init__(self, config: SeiritsuFractalConfig, detach_between_levels: bool = False) -> None:
        super().__init__(config)
        self.detach_between_levels = detach_between_levels

    def forward_fractal(
        self,
        input_ids: torch.Tensor,
        max_depth: Optional[int] = None,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if not self.detach_between_levels:
            return super().forward_fractal(input_ids, max_depth=max_depth, return_aux=return_aux)

        bsz, orig_t = input_ids.shape
        c = self.config.chunk_size
        limit = min(max_depth, self.config.max_fractal_levels) if max_depth is not None else self.config.max_fractal_levels
        pad = (c - (orig_t % c)) % c
        ids = F.pad(input_ids, (0, pad), value=0) if pad > 0 else input_ids
        t_pad = ids.shape[1]
        m2 = t_pad // c

        x_emb = self.embed_tokens(ids)
        if self.over_encoder is not None:
            x_emb = x_emb + self.over_encoder(ids)

        h1_in = x_emb.view(bsz * m2, c, self.config.d_l1) + self.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in self.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h1_enc_4d = h1_in.view(bsz, m2, c, self.config.d_l1)

        # Biological Local Detach: cut global backprop chain across fractal levels!
        h2_in = self.l1_to_core_chunker(h1_enc_4d)
        fractal_levels: List[torch.Tensor] = []
        cur = h2_in
        for lv in range(1, limit):
            h_lv = cur + self.level_embed.weight[lv].view(1, 1, self.config.d_core)
            h_lv = self._run_core_at_level(h_lv, lv)
            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == limit - 1:
                break
            # DETACH here: lv+1 climbs from detached h_lv (O(1) backward depth per level!)
            h_up_src = self._apply_predictive_coding(h_lv.detach(), lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = self.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, self.config.d_core))

        n_active_lv = len(fractal_levels)
        l1_meta = torch.zeros(bsz, m2, self.config.d_l1, device=ids.device, dtype=x_emb.dtype)
        scale = 1.0 / math.sqrt(float(max(1, n_active_lv)))
        for idx, h_lv in enumerate(fractal_levels):
            lv_num = idx + 1
            msg = self.core_to_l1_converter(h_lv)
            bos = self.level_bos[lv_num].expand(bsz, 1, self.config.d_l1)
            msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
            stride_l2 = c ** idx
            up = msg_shifted.unsqueeze(2).expand(bsz, msg.shape[1], stride_l2, self.config.d_l1)
            up = up.reshape(bsz, msg.shape[1] * stride_l2, self.config.d_l1)[:, :m2, :]
            l1_meta = l1_meta + (scale * self.down_gate[lv_num].view(1, 1, self.config.d_l1)) * up

        dec_in = torch.cat([l1_meta.unsqueeze(2), x_emb.view(bsz, m2, c, self.config.d_l1)], dim=2)
        dec_in = dec_in.view(bsz * m2, c + 1, self.config.d_l1) + self.l1_chunk_pos[:, 0, :, :]
        h1_dec = dec_in
        for blk in self.l1_decoder:
            h1_dec, _ = blk(h1_dec, past_kv=None)
        pred_hidden = self.l1_final_norm(h1_dec[:, :c, :]).reshape(bsz, t_pad, self.config.d_l1)[:, :orig_t, :]

        out: Dict[str, torch.Tensor] = {
            "hidden_states": pred_hidden,
            "levels_climbed": torch.tensor(n_active_lv + 1, device=ids.device),
        }
        if return_aux:
            rec_l1 = self.l2_to_l1_recon(h2_in).view(bsz, m2, c, self.config.d_l1)
            out["rec_loss"] = 1.0 - F.cosine_similarity(rec_l1.float(), h1_enc_4d.detach().float(), dim=-1).mean()
            jepa_terms = []
            for h_lv in fractal_levels:
                if h_lv.shape[1] < 2:
                    continue
                pred_next = self.jepa_predictor(h_lv[:, :-1, :])
                target_next = h_lv[:, 1:, :].detach()
                cos_l = 1.0 - F.cosine_similarity(pred_next.float(), target_next.float(), dim=-1).mean()
                std = torch.sqrt(h_lv.float().var(dim=-1, unbiased=False) + 1e-4).mean()
                jepa_terms.append(cos_l + 0.5 * F.relu(0.5 - std))
            out["jepa_loss"] = (
                torch.stack(jepa_terms).mean()
                if jepa_terms
                else torch.zeros((), device=ids.device, dtype=torch.float32)
            )
        return out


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


def make_opt(model: SeiritsuFractalLM) -> MuonAdamWHybrid:
    opt = MuonAdamWHybrid(model, muon_lr=0.035, adamw_lr=6e-4, weight_decay=0.01, ns_steps=3)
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
                g = dict(pg); g["params"] = e_p; g["lr"] = 2.0e-3; g["weight_decay"] = 0.0; new_groups.append(g)
    opt.param_groups = new_groups
    return opt


@torch.no_grad()
def eval_val_ce(model: SeiritsuFractalLM, val_ids: List[int], vocab: int, dev: torch.device) -> float:
    model.eval()
    bsz, seq_len, n_b = 4, 512, 8
    ce_sum = 0.0
    for vi in range(n_b):
        off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
        xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)
        hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
        logits = model.lm_head(hv).float()
        ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab), xv.reshape(-1)).item())
    return ce_sum / n_b


def get_batch(ids: List[int], step: int, bsz: int, seq_len: int, dev: torch.device) -> torch.Tensor:
    off = (step * bsz * seq_len) % (len(ids) - bsz * seq_len - 1)
    return torch.tensor(ids[off : off + bsz * seq_len], dtype=torch.long, device=dev).view(bsz, seq_len)


def run_bio_variant(
    name: str,
    train_ids: List[int],
    val_ids: List[int],
    vocab: int,
    dev: torch.device,
    local_detach: bool = False,
    myelinate: bool = False,
    goldilocks: bool = False,
    budget_s: float = 25.0,
) -> Dict[str, float]:
    torch.manual_seed(42)
    m = LocalDetachFractalLM(make_cfg(vocab), detach_between_levels=local_detach).to(dev, dtype=torch.bfloat16)
    opt = make_opt(m)
    bsz, seq_len = 4, 512
    myelinated = False

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    st = 0
    m.train()

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_s:
            break

        if myelinate and (not myelinated) and elapsed >= 10.0:
            # Critical-Period Myelination: freeze sensory/lower layers after 10s!
            for mod in (m.l1_encoder, m.over_encoder, m.l1_to_core_chunker):
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(False)
            for blk in m.core_blocks[:4]:
                for p in blk.parameters():
                    p.requires_grad_(False)
            myelinated = True

        if goldilocks:
            # Scan 2x pool cheaply -> keep Goldilocks 35%..85% surprise band (drop boring & garbage!)
            x_pool = get_batch(train_ids, st * 2, bsz * 2, seq_len, dev)
            with torch.no_grad():
                h_fast = m.forward_fractal(x_pool, max_depth=2, return_aux=False)["hidden_states"]
                l_sub = m.lm_head(h_fast[:, ::4, :])
                y_sub = x_pool[:, ::4]
                sc = F.cross_entropy(l_sub.reshape(-1, vocab), y_sub.reshape(-1), reduction="none").float().view(bsz * 2, -1).mean(dim=1)
                order = torch.argsort(sc)  # ascending: [0..2]=boring, [3..6]=Goldilocks!, [7]=noisy outlier
                pick = order[3:7]
            x = x_pool[pick]
        else:
            x = get_batch(train_ids, st, bsz, seq_len, dev)

        opt.zero_grad(set_to_none=True)
        out_f = m.forward_fractal(x, return_aux=True)
        logits = m.lm_head(out_f["hidden_states"])
        ce = F.cross_entropy(logits.reshape(-1, vocab), x.reshape(-1)).float()
        z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1).float() ** 2).mean()
        loss = ce + z_loss + 0.2 * out_f["jepa_loss"] + 0.1 * out_f["rec_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        st += 1

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps = (st * bsz * seq_len) / dt
    vram_mb = torch.cuda.max_memory_allocated() / 1024**2
    ce_val = eval_val_ce(m, val_ids, vocab, dev)
    ppl = math.exp(ce_val)
    del m, opt
    torch.cuda.empty_cache()
    print(
        f"  [{name:23s}] steps={st:3d} | {tps:7,.0f} tok/s | Val_CE={ce_val:.4f} | PPL={ppl:6.1f} | VRAM={vram_mb:5.0f} MB",
        flush=True,
    )
    return {"name": name, "steps": st, "tps": tps, "val_ce": ce_val, "ppl": ppl, "vram_mb": vram_mb}


def main() -> None:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Biology-First Pretraining Revolution Study (25.0s) on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(650_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    r0 = run_bio_variant("B0_Standard_Backprop", train_ids, val_ids, vocab, dev)
    r1 = run_bio_variant("B1_Brain_LocalDetach", train_ids, val_ids, vocab, dev, local_detach=True)
    r2 = run_bio_variant("B2_Myelination_Freeze", train_ids, val_ids, vocab, dev, myelinate=True)
    r3 = run_bio_variant("B3_Dopamine_Goldilocks", train_ids, val_ids, vocab, dev, goldilocks=True)
    r4 = run_bio_variant("B4_Bio_B1_plus_B2", train_ids, val_ids, vocab, dev, local_detach=True, myelinate=True)

    best = min((r0, r1, r2, r3, r4), key=lambda r: r["val_ce"])
    fastest = max((r0, r1, r2, r3, r4), key=lambda r: r["tps"])
    print("\n=== BIOLOGY PRETRAINING SUMMARY ===")
    print(f"  Best Val CE : {best['name']} (Val_CE={best['val_ce']:.4f}, PPL={best['ppl']:.1f}, delta={best['val_ce'] - r0['val_ce']:+.4f})")
    print(f"  Fastest     : {fastest['name']} ({fastest['tps']:,.0f} tok/s = {fastest['tps']/r0['tps']:.2f}x)")


if __name__ == "__main__":
    main()
