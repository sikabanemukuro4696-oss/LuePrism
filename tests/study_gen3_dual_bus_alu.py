r"""Gen-3 Prototype 3: 2-Story L1 x L2 Dual-Bus Vector ALU (Concept-Level + Token-Level Closed-Form Steering).

Tests whether adding a closed-form L2 Concept Bus (`l1_meta' = l1_meta + l1_meta @ M_l2`)
BEFORE the L1 local decoder — in addition to the L1 exit bus (`h_l1' = h_l1 + h_l1 @ M_l1`) —
improves generalization on UNSEEN paraphrased facts & unseen code API rules!

Compares on `Mini-Hoshiakari-Local`:
  1. L1 Bus Only (current OS v2)
  2. L2 Concept Bus Only (injects into `l1_meta` feeding the L1 decoder!)
  3. L1 + L2 Dual-Bus Vector ALU!
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import ANCHORS, DEFAULT_TOK


@torch.no_grad()
def forward_with_l2_bus(eng: SeiritsuVectorEngine, ids: torch.Tensor, M_l2: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs `SeiritsuFractalLM` with optional L2 Concept Bus `M_l2` applied to `l1_meta`, returning `(l1_meta, hidden_states)`."""
    m = eng.model
    c = m.config.chunk_size
    bsz, orig_t = ids.shape
    pad = (c - (orig_t % c)) % c
    ids_p = F.pad(ids, (0, pad), value=0) if pad > 0 else ids
    m2 = ids_p.shape[1] // c

    with torch.amp.autocast("cuda", dtype=eng.dtype):
        x_emb = m.embed_tokens(ids_p)
        if m.over_encoder is not None:
            x_emb = x_emb + m.over_encoder(ids_p)
        h1_in = x_emb.view(bsz * m2, c, m.config.d_l1) + m.l1_chunk_pos[:, 0, 1 : 1 + c, :]
        for blk in m.l1_encoder:
            h1_in, _ = blk(h1_in, past_kv=None)
        h2 = m.l1_to_core_chunker(h1_in.view(bsz, m2, c, m.config.d_l1))

        cur = h2
        fractal_levels = []
        for lv in range(1, m.config.max_fractal_levels):
            h_lv = m._run_core_at_level(cur, lv)
            fractal_levels.append(h_lv)
            if h_lv.shape[1] < c * 2 or lv == m.config.max_fractal_levels - 1:
                break
            h_up_src = m._apply_predictive_coding(h_lv, lv)
            p_lv = (c - (h_up_src.shape[1] % c)) % c
            h_p = F.pad(h_up_src, (0, 0, 0, p_lv)) if p_lv > 0 else h_up_src
            cur = m.fractal_chunker(h_p.view(bsz, h_p.shape[1] // c, c, m.config.d_core))

        n_lv = len(fractal_levels)
        l1_meta = torch.zeros(bsz, m2, m.config.d_l1, device=ids.device, dtype=x_emb.dtype)
        scale = 1.0 / (float(max(1, n_lv)) ** 0.5)
        for idx, h_lv in enumerate(fractal_levels):
            lv_num = idx + 1
            msg = m.core_to_l1_converter(h_lv)
            bos = m.level_bos[lv_num].expand(bsz, 1, m.config.d_l1)
            msg_shifted = torch.cat([bos, msg[:, :-1, :]], dim=1)
            msg_expanded = msg_shifted.repeat_interleave(c ** idx, dim=1)[:, :m2, :]
            l1_meta = l1_meta + (m.down_gate[lv_num].view(1, 1, -1) * scale) * msg_expanded

        l1_meta_raw = l1_meta.float()
        if M_l2 is not None:
            l1_meta = (l1_meta_raw + l1_meta_raw @ M_l2).to(x_emb.dtype)

        dec_in = torch.cat([l1_meta.unsqueeze(2), x_emb.view(bsz, m2, c, m.config.d_l1)], dim=2)
        dec_in = dec_in.view(bsz * m2, c + 1, m.config.d_l1) + m.l1_chunk_pos[:, 0, : c + 1, :]
        for blk in m.l1_decoder:
            dec_in, _ = blk(dec_in, past_kv=None)
        hidden = m.l1_final_norm(
            dec_in.view(bsz, m2, c + 1, m.config.d_l1)[:, :, :c, :].reshape(bsz, ids_p.shape[1], m.config.d_l1)
        )[:, :orig_t, :].float()
        return l1_meta_raw, hidden


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    eng.bank.fit_anchor_covariance(ANCHORS)
    d = eng.model.config.d_l1
    dev = eng.device

    # Build L2 anchor covariance C_l2
    C_l2 = torch.zeros(d, d, device=dev, dtype=torch.float32)
    for a in ANCHORS:
        x = torch.tensor([eng.tokenizer.encode(a).ids[:128]], device=dev)
        lm, _ = forward_with_l2_bus(eng, x, None)
        lm_f = lm.reshape(-1, d)
        C_l2.add_(lm_f.T @ lm_f)

    train_texts = [
        "人工衛星ゼフィールの軌道高度は42164キロメートルである。",
        "静止衛星ゼフィールの高度は42164キロメートルである。",
        "人工衛星ゼフィールは高度42164キロメートルを周回する。",
    ]
    unseen_eval = [
        "ゼフィールの軌道高度は42164キロメートルである。",
        "人工衛星ゼフィールの周回高度は42164キロメートルである。",
    ]

    print("==========================================================================")
    print(" GEN-3 PROTOTYPE 3: L1 vs L2 vs L1+L2 DUAL-BUS VECTOR ALU (UNSEEN PARAPHRASE)")
    print("==========================================================================")

    # Baseline CE on unseen paraphrase
    @torch.no_grad()
    def eval_pair(txts: list[str], M_l2: torch.Tensor | None, M_l1: torch.Tensor | None) -> float:
        tot, cnt = 0.0, 0
        w_lm = eng.model.lm_head.weight.float()
        for t in txts:
            x = torch.tensor([eng.tokenizer.encode(t).ids], device=dev)
            _, h = forward_with_l2_bus(eng, x, M_l2)
            if M_l1 is not None:
                h = h + h @ M_l1
            logits = h @ w_lm.T
            tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x.reshape(-1), reduction="sum").item())
            cnt += x.numel()
        return tot / max(1, cnt)

    ce_base = eval_pair(unseen_eval, None, None)
    print(f"  0. Base Model (No ALU)      | Unseen Paraphrase CE = {ce_base:.3f}")

    # 1. L1 Bus Only (Dual Pareto)
    m_l1 = eng.bank.mint_pareto_cartridge("l1_only", train_texts * 3, target_max_kl=0.005)
    M_l1 = eng.bank.matrices["l1_only"]
    ce_l1 = eval_pair(unseen_eval, None, M_l1)
    print(f"  1. L1 Bus Only (OS v2)      | Unseen Paraphrase CE = {ce_l1:.3f} (Drop {ce_l1-ce_base:+.3f}) | KL={m_l1.anchor_kl:.5f}")

    # 2. L2 Concept Bus Only (closed-form Dual Pareto in `l1_meta` space using chunk-mean grad_h!)
    t0 = time.perf_counter()
    w_lm = eng.model.lm_head.weight.float()
    eye = torch.eye(d, device=dev, dtype=torch.float32)
    M_l2 = torch.zeros(d, d, device=dev, dtype=torch.float32)
    c = eng.model.config.chunk_size
    for _ in range(3):
        A = 5.0 * eye + 6.0 * C_l2
        B = torch.zeros(d, d, device=dev, dtype=torch.float32)
        for txt in train_texts * 3:
            x = torch.tensor([eng.tokenizer.encode(txt).ids], device=dev)
            lm, h = forward_with_l2_bus(eng, x, M_l2)
            probs = F.softmax(h @ w_lm.T, dim=-1)
            oh = F.one_hot(x, num_classes=w_lm.shape[0]).float()
            grad_h = (oh - probs) @ w_lm  # [1, T, d]
            # Pool token gradient back to each 4-token chunk's l1_meta slot!
            pad = (c - (x.shape[1] % c)) % c
            if pad > 0:
                grad_h = F.pad(grad_h, (0, 0, 0, pad))
            grad_chunk = grad_h.view(1, -1, c, d).mean(dim=2).reshape(-1, d)  # [m2, d]
            lm_f = lm.reshape(-1, d)
            A.add_(lm_f.T @ lm_f)
            B.add_(lm_f.T @ (1.5 * grad_chunk))
        M_l2 = M_l2 + torch.linalg.solve(A, B)
    l2_ms = (time.perf_counter() - t0) * 1000.0
    ce_l2 = eval_pair(unseen_eval, M_l2, None)
    ce_dual = eval_pair(unseen_eval, M_l2, M_l1)

    # Measure Anchor KL of L2 & Dual
    @torch.no_grad()
    def anchor_kl(M2, M1) -> float:
        w_lm_f = eng.model.lm_head.weight.float()
        kls = []
        for a in ANCHORS:
            x = torch.tensor([eng.tokenizer.encode(a).ids[:128]], device=dev)
            _, h0 = forward_with_l2_bus(eng, x, None)
            _, h1 = forward_with_l2_bus(eng, x, M2)
            if M1 is not None:
                h1 = h1 + h1 @ M1
            lp0 = F.log_softmax(h0 @ w_lm_f.T, dim=-1)
            lp1 = F.log_softmax(h1 @ w_lm_f.T, dim=-1)
            kls.append(float((lp0.exp() * (lp0 - lp1)).sum(dim=-1).mean().item()))
        return sum(kls) / len(kls)

    print(f"  2. L2 Concept Bus Only      | Unseen Paraphrase CE = {ce_l2:.3f} (Drop {ce_l2-ce_base:+.3f}) | KL={anchor_kl(M_l2, None):.5f} | {l2_ms:.0f}ms")
    print(f"  3. L1 + L2 Dual-Bus ALU     | Unseen Paraphrase CE = {ce_dual:.3f} (Drop {ce_dual-ce_base:+.3f}) | KL={anchor_kl(M_l2, M_l1):.5f}")


if __name__ == "__main__":
    main()
