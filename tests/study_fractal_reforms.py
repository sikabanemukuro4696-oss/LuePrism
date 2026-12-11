"""Controlled 5-Way Ablation Study of Next-Gen Fractal Seiritsu Structural Reforms on RTX 5060 Ti.

Tests 3 strictly causal structural reforms individually and combined against Baseline `SeiritsuFractalLM`:
  - Baseline: Standard V-Cycle Fractal Seiritsu (uniform depth across L2..Apex)
  - Reform 1 (Predictive-Coding Fractal): Bottom-up transmits causal prediction error (`actual - expected`)
    from `jepa_predictor` so boilerplate cancels out and upper levels focus 100% on novel facts/needles.
  - Reform 2 (Deep-Apex Routing): L2 runs fast shallow half-stack; L3 runs full stack; L4..Apex runs
    2x deep reasoning passes (faster wall-clock + 2x deeper high-level reasoning!).
  - Reform 3 (Causal W-Cycle Resonance): Upper levels (L3..Apex) perform one strictly causal top-down
    refinement bounce before broadcasting to L1.
  - Combined (1 + 2 + 3): All three reforms together.

Evaluates every variant on:
  1. Exact 0.00e+00 Causality Proof (`T=1024`, prefix diff must be strictly 0.0)
  2. Real Language Modeling Held-Out Val CE (`corpus_2m_GOLD.txt`)
  3. High-Boilerplate Long-Range Needle Recall Loss (measures surprise-routing & long-range memory)
  4. Training Speed (ms/step) & Peak VRAM (MB)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM
from lueprism.optim.muon import MuonAdamWHybrid


class ReformableSeiritsuFractalLM(SeiritsuFractalLM):
    """Subclass of SeiritsuFractalLM with toggleable Reforms 1, 2, 3 for strict apples-to-apples A/B testing."""

    def __init__(
        self,
        config: SeiritsuFractalConfig,
        use_predictive_coding: bool = False,
        use_deep_apex: bool = False,
        use_w_cycle: bool = False,
    ) -> None:
        super().__init__(config)
        self.use_predictive_coding = use_predictive_coding
        self.use_deep_apex = use_deep_apex
        self.use_w_cycle = use_w_cycle

        c = self.config
        self.pc_gate = nn.Parameter(torch.full((c.max_fractal_levels, c.d_core), 0.25))
        self.pc_bos = nn.Parameter(torch.zeros(c.max_fractal_levels, 1, 1, c.d_core))
        self.apex_loop_gate = nn.Parameter(torch.full((c.d_core,), 0.35))
        self.w_cycle_gate = nn.Parameter(torch.full((c.d_core,), 0.25))
        self.w_cycle_bos = nn.Parameter(torch.zeros(1, 1, c.d_core))

    def _run_core_at_level(self, h: torch.Tensor, lv: int) -> torch.Tensor:
        if not self.use_deep_apex:
            for blk in self.core_blocks:
                h = blk(h)
            return self.core_norm(h)

        n = len(self.core_blocks)
        half = max(1, n // 2)
        if lv == 1:
            # L2 (highest frequency): fast shallow half-stack
            for blk in self.core_blocks[:half]:
                h = blk(h)
            return self.core_norm(h)
        elif lv == 2:
            # L3: full stack
            for blk in self.core_blocks:
                h = blk(h)
            return self.core_norm(h)
        else:
            # L4..Apex (<2% of FLOPs): 2x deep reasoning passes!
            for blk in self.core_blocks:
                h = blk(h)
            h1 = self.core_norm(h)
            h2 = h1
            for blk in self.core_blocks:
                h2 = blk(h2)
            return self.core_norm(h1 + self.apex_loop_gate.view(1, 1, -1) * h2)

    def _apply_predictive_coding(self, h_lv: torch.Tensor, lv: int) -> torch.Tensor:
        """Strictly causal predictive-coding surprise amplification before coarsening to lv+1."""
        if not self.use_predictive_coding or h_lv.shape[1] < 2:
            return h_lv
        bsz = h_lv.shape[0]
        # Predict slot t strictly from slot t-1 (zero future leak!)
        pred_next = self.jepa_predictor(h_lv[:, :-1, :])
        expected = torch.cat([self.pc_bos[lv].expand(bsz, 1, -1), pred_next], dim=1)
        surprise = h_lv - expected.detach()
        return h_lv + self.pc_gate[lv].view(1, 1, -1) * surprise

    def forward_fractal(
        self,
        input_ids: torch.Tensor,
        max_depth: Optional[int] = None,
        return_aux: bool = True,
    ) -> Dict[str, torch.Tensor]:
        bsz, orig_t = input_ids.shape
        c = self.config.chunk_size
        limit = min(max_depth, self.config.max_fractal_levels) if max_depth is not None else self.config.max_fractal_levels

        pad = (c - (orig_t % c)) % c
        ids = F.pad(input_ids, (0, pad), value=0) if pad > 0 else input_ids
        t_pad = ids.shape[1]
        m2 = t_pad // c

        # 1. Embed + Over-Encoding
        x_emb = self.embed_tokens(ids)
        if self.over_encoder is not None:
            x_emb = x_emb + self.over_encoder(ids)

        # 2. L1 Bottom-Up
        h1_in = x_emb.view(bsz * m2, c, self.config.d_l1) + self.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in self.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h1_enc_4d = h1_in.view(bsz, m2, c, self.config.d_l1)

        # 3. Bottom-Up Fractal Climb (with Reform 1 & Reform 2)
        h2_in = self.l1_to_core_chunker(h1_enc_4d)
        fractal_levels: List[torch.Tensor] = []

        cur = h2_in
        for lv in range(1, limit):
            h_lv = cur + self.level_embed.weight[lv].view(1, 1, self.config.d_core)
            h_lv = self._run_core_at_level(h_lv, lv)
            fractal_levels.append(h_lv)

            if h_lv.shape[1] < c * 2 or lv == limit - 1:
                break
            h_up_src = self._apply_predictive_coding(h_lv, lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = self.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, self.config.d_core))

        # Reform 3: Strictly Causal W-Cycle Resonance on Upper Levels (L3..Apex)
        if self.use_w_cycle and len(fractal_levels) >= 3:
            # Broadcast strictly past L4..Apex context down into L3, refine L3, and re-climb!
            h_l3 = fractal_levels[1]  # [B, M3, d_core]
            m3 = h_l3.shape[1]
            top_ctx = torch.zeros_like(h_l3)
            n_upper = len(fractal_levels) - 2
            w_scale = 1.0 / math.sqrt(float(max(1, n_upper)))
            for u_idx in range(2, len(fractal_levels)):
                h_u = fractal_levels[u_idx]
                bos_u = self.w_cycle_bos.expand(bsz, 1, self.config.d_core)
                shifted_u = torch.cat([bos_u, h_u[:, :-1, :]], dim=1)
                stride_l3 = c ** (u_idx - 1)
                up_u = shifted_u.unsqueeze(2).expand(bsz, h_u.shape[1], stride_l3, self.config.d_core)
                up_u = up_u.reshape(bsz, h_u.shape[1] * stride_l3, self.config.d_core)[:, :m3, :]
                top_ctx = top_ctx + w_scale * up_u

            h_l3_ref = h_l3 + self.w_cycle_gate.view(1, 1, -1) * top_ctx
            h_l3_ref = self._run_core_at_level(h_l3_ref, 2)
            fractal_levels[1] = h_l3_ref

            # Re-climb L4..Apex from refined L3
            cur_w = h_l3_ref
            for u_idx in range(2, len(fractal_levels)):
                lv_num = u_idx + 1
                h_src = self._apply_predictive_coding(cur_w, lv_num - 1)
                p_w = (c - (h_src.shape[1] % c)) % c
                h_pw = F.pad(h_src, (0, 0, 0, p_w)) if p_w > 0 else h_src
                nxt = self.fractal_chunker(h_pw.view(bsz, h_pw.shape[1] // c, c, self.config.d_core))
                nxt = nxt + self.level_embed.weight[lv_num].view(1, 1, self.config.d_core)
                cur_w = self._run_core_at_level(nxt, lv_num)
                fractal_levels[u_idx] = cur_w

        n_active_lv = len(fractal_levels)

        # 4. Law 3: Direct Multi-Scale Causal Broadcast -> L1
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

        # 5. L1 Causal Decoder
        dec_in = torch.cat([l1_meta.unsqueeze(2), x_emb.view(bsz, m2, c, self.config.d_l1)], dim=2)
        dec_in = dec_in.view(bsz * m2, c + 1, self.config.d_l1) + self.l1_chunk_pos[:, 0, :, :]
        h1_dec = dec_in
        for blk in self.l1_decoder:
            h1_dec, _ = blk(h1_dec, past_kv=None)
        pred_hidden = self.l1_final_norm(h1_dec[:, :c, :]).reshape(bsz, t_pad, self.config.d_l1)[:, :orig_t, :]

        h2_out = fractal_levels[0]
        dsa_probes = self.dsa_probe_head(h2_out).view(
            bsz, m2, self.config.dsa_num_probes, self.config.dsa_probe_dim
        )
        uncertainty_logits = self.uncertainty_head(h2_out)

        out: Dict[str, torch.Tensor] = {
            "hidden_states": pred_hidden,
            "dsa_probes": dsa_probes,
            "uncertainty_logits": uncertainty_logits,
            "levels_climbed": torch.tensor(n_active_lv + 1, device=ids.device),
        }
        if return_aux:
            rec_l1 = self.l2_to_l1_recon(h2_in).view(bsz, m2, c, self.config.d_l1)
            out["rec_loss"] = F.mse_loss(rec_l1, h1_enc_4d.detach())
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
            if self.config.enable_parallel_l1:
                q_slots = self.l1_parallel_queries.expand(bsz * m2, -1, -1)
                par_in = torch.cat(
                    [l1_meta.reshape(bsz * m2, 1, self.config.d_l1), q_slots], dim=1
                ) + self.l1_chunk_pos[:, 0, :, :]
                h1_par = par_in
                for blk in self.l1_decoder:
                    h1_par, _ = blk(h1_par, past_kv=None)
                out["parallel_l1_hidden"] = self.l1_final_norm(h1_par[:, 1:, :]).reshape(
                    bsz, t_pad, self.config.d_l1
                )[:, :orig_t, :]
        return out


def make_needle_batch(bsz: int, seq_len: int, vocab: int, device: torch.device, seed: int) -> torch.Tensor:
    """High-boilerplate (90%) + rare 4-token needle planted near start and recalled at end."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Repeating low-entropy boilerplate pattern (tokens 10..25)
    base_pat = torch.arange(10, 26, dtype=torch.long)
    seq = base_pat.repeat(seq_len // 16 + 1)[:seq_len].unsqueeze(0).repeat(bsz, 1)
    for b in range(bsz):
        # Plant unique 4-token key + 4-token value needle in first quarter
        key = torch.randint(100, vocab - 10, (4,), generator=g)
        val = torch.randint(100, vocab - 10, (4,), generator=g)
        pos = int(torch.randint(16, seq_len // 4, (1,), generator=g).item())
        pos = (pos // 4) * 4
        seq[b, pos : pos + 4] = key
        seq[b, pos + 4 : pos + 8] = val
        # Query at the very end: key -> model must recall val!
        seq[b, seq_len - 8 : seq_len - 4] = key
        seq[b, seq_len - 4 : seq_len] = val
    return seq.to(device)


def run_variant(
    name: str,
    use_pc: bool,
    use_apex: bool,
    use_w: bool,
    train_ids: List[int],
    val_ids: List[int],
    vocab_size: int,
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(42)
    cfg = SeiritsuFractalConfig(
        vocab_size=vocab_size,
        over_encoding_buckets=32768,
        over_encoding_dim=64,
        d_l1=256,
        d_core=384,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=8,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
    )
    # 1. Exact 0.00e+00 Causality Check (FP32)
    m_chk = ReformableSeiritsuFractalLM(cfg, use_pc, use_apex, use_w).to(device=device, dtype=torch.float32).eval()
    x1 = torch.randint(0, vocab_size, (1, 1024), device=device)
    x2 = x1.clone()
    x2[:, 512:] = torch.randint(0, vocab_size, (1, 512), device=device)
    with torch.no_grad():
        o1 = m_chk.forward_fractal(x1, return_aux=False)
        o2 = m_chk.forward_fractal(x2, return_aux=False)
    leak = float((o1["hidden_states"][:, :512] - o2["hidden_states"][:, :512]).abs().max().item())
    del m_chk
    assert leak == 0.0, f"[{name}] CAUSALITY LEAK DETECTED: {leak}"

    # 2. Controlled LM Training (60 steps on corpus_2m_GOLD)
    torch.manual_seed(42)
    model = ReformableSeiritsuFractalLM(cfg, use_pc, use_apex, use_w).to(device=device, dtype=torch.bfloat16)
    opt = MuonAdamWHybrid(model, muon_lr=0.015, adamw_lr=3e-4, weight_decay=0.01)

    seq_len = 512
    bsz = 4
    steps = 60
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        off = (step * bsz * seq_len) % (len(train_ids) - bsz * seq_len - 1)
        x = torch.tensor(train_ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)
        opt.zero_grad(set_to_none=True)
        out = model.compute_training_loss(
            x, kd_weight=0.0, jepa_weight=0.2, rec_weight=0.1, parallel_l1_weight=0.2, rho1_keep_ratio=1.0
        )
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / steps
    vram_mb = torch.cuda.max_memory_allocated() / 1024**2

    # Evaluate Held-Out Val CE (8 batches)
    model.eval()
    val_ce_sum = 0.0
    val_n = 8
    with torch.no_grad():
        for vi in range(val_n):
            off = (vi * bsz * seq_len) % (len(val_ids) - bsz * seq_len - 1)
            xv = torch.tensor(val_ids[off : off + bsz * seq_len], dtype=torch.long, device=device).view(bsz, seq_len)
            hv = model.forward_fractal(xv, return_aux=False)["hidden_states"]
            logits = model.lm_head(hv).float()
            val_ce_sum += float(F.cross_entropy(logits.reshape(-1, vocab_size), xv.reshape(-1)).item())
    val_ce = val_ce_sum / val_n

    # 3. Boilerplate Long-Range Needle Recall Benchmark (60 steps -> eval recall CE on last 4 needle value tokens!)
    torch.manual_seed(99)
    cfg_n = SeiritsuFractalConfig(
        vocab_size=512,
        over_encoding_buckets=4096,
        over_encoding_dim=32,
        d_l1=128,
        d_core=192,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=8,
        l1_heads=4,
        l1_kv_heads=2,
        core_heads=6,
        core_kv_heads=2,
        enable_parallel_l1=False,
    )
    m_n = ReformableSeiritsuFractalLM(cfg_n, use_pc, use_apex, use_w).to(device=device, dtype=torch.bfloat16)
    opt_n = MuonAdamWHybrid(m_n, muon_lr=0.02, adamw_lr=5e-4, weight_decay=0.0)
    m_n.train()
    for step in range(60):
        xn = make_needle_batch(bsz=8, seq_len=512, vocab=512, device=device, seed=1000 + step)
        opt_n.zero_grad(set_to_none=True)
        h = m_n.forward_fractal(xn, return_aux=False)["hidden_states"]
        # Weight the recalled 4 needle tokens at the end heavily + full sequence CE
        logits = m_n.lm_head(h).float()
        full_ce = F.cross_entropy(logits.reshape(-1, 512), xn.reshape(-1))
        needle_ce = F.cross_entropy(logits[:, -4:, :].reshape(-1, 512), xn[:, -4:].reshape(-1))
        (full_ce + 2.0 * needle_ce).backward()
        torch.nn.utils.clip_grad_norm_(m_n.parameters(), 1.0)
        opt_n.step()

    m_n.eval()
    with torch.no_grad():
        x_eval = make_needle_batch(bsz=32, seq_len=512, vocab=512, device=device, seed=9999)
        h_eval = m_n.forward_fractal(x_eval, return_aux=False)["hidden_states"]
        l_eval = m_n.lm_head(h_eval[:, -4:, :]).float()
        needle_val_ce = float(F.cross_entropy(l_eval.reshape(-1, 512), x_eval[:, -4:].reshape(-1)).item())

    del model, opt, m_n, opt_n
    torch.cuda.empty_cache()

    res = {
        "name": name,
        "leak": leak,
        "val_ce": val_ce,
        "needle_ce": needle_val_ce,
        "ms_step": ms_per_step,
        "vram_mb": vram_mb,
    }
    print(
        f"  [{name:24s}] leak={leak:.1e} | Val_CE={val_ce:.4f} | Needle_CE={needle_val_ce:.4f} "
        f"| {ms_per_step:6.1f} ms/step | VRAM={vram_mb:6.0f} MB",
        flush=True,
    )
    return res


def main() -> None:
    dev = torch.device("cuda")
    print(f"=== 5-Way Fractal Seiritsu Structural Reform Study on {torch.cuda.get_device_name(0)} ===")
    tok = Tokenizer.from_file(r"models/hoshiakari_vocab_49k/tokenizer.json")
    with open(r"data/real_arxiv_2m/corpus_2m_GOLD.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read(600_000)
    ids = tok.encode(raw).ids
    split = int(len(ids) * 0.85)
    train_ids, val_ids = ids[:split], ids[split:]
    vocab = tok.get_vocab_size()

    variants = [
        ("0_Baseline_Fractal", False, False, False),
        ("1_PredictiveCoding", True, False, False),
        ("2_DeepApex_Routing", False, True, False),
        ("3_Causal_W_Cycle", False, False, True),
        ("4_ALL_Reforms_1+2+3", True, True, True),
    ]
    results = [run_variant(n, p, a, w, train_ids, val_ids, vocab, dev) for n, p, a, w in variants]
    best_lm = min(results, key=lambda r: r["val_ce"])
    best_nd = min(results, key=lambda r: r["needle_ce"])
    best_spd = min(results, key=lambda r: r["ms_step"])
    print("\n=== SUMMARY ===")
    print(f"  Best Val CE   : {best_lm['name']} ({best_lm['val_ce']:.4f})")
    print(f"  Best Needle CE: {best_nd['name']} ({best_nd['needle_ce']:.4f})")
    print(f"  Fastest Step  : {best_spd['name']} ({best_spd['ms_step']:.1f} ms/step)")


if __name__ == "__main__":
    main()
