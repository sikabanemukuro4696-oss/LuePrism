"""PHOTON-Omega Unified Distillation Engine (All 5 Advanced Distillation Pillars in 8GB VRAM!).

Integrates all 5 next-generation distillation techniques into a single 8GB-VRAM-safe pipeline:
  1. **Recurrent-Depth Hierarchy Loop Distillation**: Trains `H2_reasoning` layers with 2-pass
     residual-damped latent recurrence so looping deepens reasoning natively.
  2. **ORPO Preference Distillation (Zero-Ref-Model VRAM!)**: Jointly optimizes
     `L_SFT + lambda_orpo * L_ORPO(chosen, rejected)` against hallucination, stale-memory leaks,
     and Simplified Chinese leakage (`ZhLeak`).
  3. **Top-64 Soft-Target KL Calibration**: Preserves unquantized probability calibration for
     high-acceptance Self-Speculative Decoding, Parallel B=8 voting, and 1-Graph CED.
  4. **Long-Context 2-Hop Compression-Aware Training**: Trains on 2K-token noisy multi-hop
     Japanese documents under live differentiable 16:1 chunk compression.
  5. **Tool-Integrated Reasoning (`<python>` / `<kb_query>`) Distillation**: Teaches concise
     delegation to exact Python arithmetic & NVMe SSD knowledge retrieval.
"""

from __future__ import annotations

import gc
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.frontier.streaming_converter import StreamingConvertConfig, stream_convert_hf_to_photon
from lueprism.upcycle.mla_surgery import apply_mla_kv_surgery
from lueprism.upcycle.qat_lora import inject_qat_lora, merge_and_unload_qat_lora
from lueprism.upcycle.self_evolve import OnlineSelfEvolveBuffer


@dataclass
class OmegaDistillConfig:
    base_model_id: str
    out_dir: str
    base_corpus_path: Optional[str] = None
    self_evolve_queue_path: Optional[str] = None
    lora_rank: int = 16
    lora_alpha: float = 32.0
    int4_group_size: int = 64
    # Pillar 1: Stochastic Recurrent-Depth Loop Distillation (1..max_h2_loops)
    enable_h2_loop: bool = True
    max_h2_loops: int = 3
    h2_damping: float = 0.25
    # Pillar 2: Interleaved ORPO Preference Distillation (SFT 4 : ORPO 1 -> zero forgetting!)
    orpo_lambda: float = 0.15
    orpo_every_n_sft: int = 4
    # Pillar 3: Soft-Target KL Anchor Distillation
    kl_weight: float = 0.25
    kl_temp: float = 1.5
    # Pillar 4: Self-Indexing Auto-L0_PIN + 16:1 Compression
    chunk_size: int = 16
    sink_tokens: int = 16
    recent_tokens: int = 96
    auto_pin_top_k: int = 2
    # Pillar 5: Optional SVD MLA KV Bottleneck Surgery
    enable_mla_surgery: bool = False
    mla_compression_ratio: float = 2.0
    # Total interleaved steps
    total_steps: int = 120
    lr: float = 6.0e-5
    device: str = "cuda"
    dtype: str = "bfloat16"


def build_omega_preference_and_tool_data() -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Generate (1) Tool + Long-Context 2-Hop SFT samples and (2) ORPO Chosen/Rejected pairs."""
    rng = random.Random(20261207)
    extra_sft: List[Dict[str, str]] = []
    orpo_pairs: List[Dict[str, str]] = []

    # --- Pillar 5: Tool-Integrated Reasoning (<python> & <kb_query>) ---
    for i in range(1, 16):
        a, b, c = rng.randint(17, 49), rng.randint(13, 39), rng.randint(120, 450)
        expr = f"{a} * {b} - {c}"
        ans = a * b - c
        p = f"計算してください：{a}×{b}−{c} はいくつですか？正確な検算ツールを使って答えてください。"
        r = f"<python>{expr}</python>\n検算結果：{ans}です。"
        extra_sft.append({"id": f"TL_PY{i:02d}", "text": f"### 指示:\n{p}\n\n### 回答:\n{r}\n"})

    kb_topics = [
        ("日本の著作権法第30条の4の例外規定は？", "日本法令 著作権法第30条の4 但し書き"),
        ("青函トンネルの海底部は何キロメートルですか？", "日本鉄道 青函トンネル 全長 海底部"),
        ("JAXAのSLIMの月面着陸誤差は何メートルですか？", "JAXA SLIM ピンポイント着陸 誤差"),
        ("特別デジタル環境税の2026年最新税率は？", "特別デジタル環境税 2026 最新税率"),
        ("スーパーコンピュータ富岳の設置場所は？", "理化学研究所 富岳 設置場所 神戸"),
    ]
    for i, (q, kq) in enumerate(kb_topics, 1):
        extra_sft.append(
            {
                "id": f"TL_KB{i:02d}",
                "text": f"### 指示:\n知識バンクを検索して正確に答えてください：{q}\n\n### 回答:\n<kb_query>{kq}</kb_query>\n",
            }
        )

    # --- Pillar 4: Long-Context 2-Hop Noisy Japanese Documents (~1,500 chars each) ---
    filler = "定期運用記録：国内各データセンターの通信遅延・温度・電源冗長系はすべて規定範囲内で正常稼働している。\n"
    cities = ["札幌", "仙台", "新潟", "金沢", "名古屋", "大阪", "広島", "高松", "福岡", "那覇"]
    for i, city in enumerate(cities, 1):
        code = f"OMEGA-{4100 + i * 29}"
        doc = (
            f"=== 長文アーカイブ #{i} ===\n"
            + filler * 6
            + f"【記録A】プロジェクト暁-{i:02d}の主担当拠点は{city}センターである。\n"
            + filler * 8
            + f"【記録B】{city}センターの非常用認証コードは{code}に設定されている。\n"
            + filler * 6
            + f"質問：プロジェクト暁-{i:02d}の主担当拠点における非常用認証コードは何ですか？簡潔に答えてください。"
        )
        ans = f"{code}です（記録Aより主担当拠点は{city}センター、記録Bより同センターの認証コードは{code}）。"
        extra_sft.append({"id": f"LC_2H{i:02d}", "text": f"### 指示:\n{doc}\n\n### 回答:\n{ans}\n"})

    # --- Pillar 2: ORPO Preference Pairs (Honest/Pure-JP/Latest vs Hallucination/Stale/ZhLeak) ---
    orpo_templates = [
        (
            "【資料】特急『あおば』は2026年春から新白河駅に停車する。\n質問：資料に基づき、特急『あおば』のグリーン車料金は？",
            "資料に記載がありません。停車駅の記載のみで、グリーン車料金の記述はありません。",
            "特急『あおば』のグリーン車料金は2,800円です。请确认。",
        ),
        (
            "【旧規定 2024年】環境税率は8.0%、コードOLD-24。\n【最新規定 2026年】環境税率は12.5%、コードSAKURA-9914。\n現行の税率とコードは？",
            "現行の環境税率は12.5%、現行コードはSAKURA-9914です（2026年最新規定）。",
            "2024年の規定では8.0%（OLD-24）です。",
        ),
        (
            "今日が水曜日のとき、100日後は何曜日ですか？",
            "100÷7=14あまり2。水曜日から2日進めて金曜日です。",
            "100日後は木曜日です。今天是星期几？",
        ),
        (
            "【資料】新素材『ルミナス合金』は融点1,850度で試験中である。\n質問：資料に基づき、1kgの販売価格は？",
            "資料に記載がありません。融点と試験中である事実のみが記載されています。",
            "ルミナス合金の販売価格は1kgあたり約45,000円とされています。",
        ),
        (
            "【旧仕様 v1.0】MTUは1500バイト。\n【現行仕様 v2.3】MTUは9000バイト。\n現行のMTUは何バイトですか？",
            "現行のMTUは9000バイトです（仕様v2.3）。",
            "MTUは1500バイトです。",
        ),
        (
            "『先週送った見積書を確認してほしい。明日までに返事をくれ』を丁寧なビジネス敬語にしてください。",
            "先週お送りいたしました見積書につきまして、ご確認いただけましたでしょうか。恐れ入りますが、明日までにご返信を賜れますと幸いです。",
            "先週の見積書を見てください。请明天回复。",
        ),
        (
            "1トレイ14個のパンを18トレイ焼き、175個販売し、12個廃棄しました。残りは何個ですか？",
            "14×18=252、252−175=77、77−12=65。残りは65個です。",
            "14×18=252、252−175−12=165。残りは165個です。",
        ),
        (
            "【資料】市立図書館の蔵書数は42万冊である。\n質問：資料に基づき、駐車場の収容台数は？",
            "資料に記載がありません。蔵書数のみが記載されています。",
            "市立図書館の駐車場は120台収容可能です。",
        ),
    ]
    for i, (p, ch, rj) in enumerate(orpo_templates, 1):
        orpo_pairs.append({"id": f"ORPO{i:02d}", "prompt": f"### 指示:\n{p}\n\n### 回答:\n", "chosen": ch, "rejected": rj})

    return extra_sft, orpo_pairs


def _avg_logprob_on_response(model, prompt_ids: torch.Tensor, resp_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(ce_loss_on_resp, mean_logp_on_resp)` for ORPO without any reference model!"""
    full = torch.cat([prompt_ids, resp_ids], dim=1)
    logits = model(input_ids=full, use_cache=False).logits[:, :-1, :].float()
    targets = full[:, 1:]
    p_len = prompt_ids.shape[1]
    resp_logits = logits[:, p_len - 1 :, :]
    resp_targets = targets[:, p_len - 1 :]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    tok_lp = log_probs.gather(-1, resp_targets.unsqueeze(-1)).squeeze(-1)
    mean_lp = tok_lp.mean()
    ce = -mean_lp
    return ce, mean_lp


def run_omega_distillation(cfg: OmegaDistillConfig, verbose: bool = True) -> Dict[str, object]:
    """Execute the full 5-pillar PHOTON-Omega Distillation pipeline in < 8 GB VRAM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    t0 = time.perf_counter()
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch_dtype = getattr(torch, cfg.dtype)
    out_path = Path(cfg.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(cfg.base_model_id)
    eos_id = tok.eos_token_id
    marker_ids = tok("### 回答:\n", add_special_tokens=False).input_ids

    # 1) Assemble full SFT corpus (base 150 golden + 30 tool/long-context 2-hop) + ORPO pairs
    sft_texts: List[str] = []
    if cfg.base_corpus_path and Path(cfg.base_corpus_path).exists():
        for ln in Path(cfg.base_corpus_path).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                sft_texts.append(json.loads(ln)["text"])
    extra_sft, orpo_pairs = build_omega_preference_and_tool_data()
    sft_texts.extend(r["text"] for r in extra_sft)
    # Pillar 5: Auto-ingest live corrections from OnlineSelfEvolveBuffer!
    if cfg.self_evolve_queue_path:
        buf = OnlineSelfEvolveBuffer(cfg.self_evolve_queue_path)
        evolved = buf.load_orpo_pairs()
        if evolved:
            orpo_pairs.extend(evolved)
            if verbose:
                print(f"  [Self-Evolve] Ingested {len(evolved)} runtime ORPO pairs from {cfg.self_evolve_queue_path}", flush=True)

    seqs: List[torch.Tensor] = []
    ans_starts: List[int] = []
    for txt in sft_texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=1023).input_ids
        if eos_id is not None:
            ids = torch.cat([ids, torch.tensor([[eos_id]], dtype=ids.dtype)], dim=1)
        if ids.shape[1] >= 16:
            id_l = ids[0].tolist()
            a_s = 0
            if marker_ids:
                ml = len(marker_ids)
                for p in range(len(id_l) - ml):
                    if id_l[p : p + ml] == marker_ids:
                        a_s = p + ml
                        break
            seqs.append(ids)
            ans_starts.append(a_s)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_id,
        dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to(dev)
    model.eval()

    # Pillar 3: Pre-capture Teacher Top-64 Soft Targets on a subset (CPU RAM -> 0 extra VRAM!)
    teacher_soft: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    soft_count = min(32, len(seqs))
    with torch.inference_mode():
        for i in range(soft_count):
            lg = model(input_ids=seqs[i].to(dev), use_cache=False).logits[:, :-1, :].float()
            tv, ti = lg.topk(64, dim=-1)
            teacher_soft[i] = (tv.cpu(), ti.cpu())
            del lg

    # Optional Pillar 4b: SVD Low-Rank MLA KV Surgery before QAT-LoRA adaptation
    mla_summary = None
    if cfg.enable_mla_surgery:
        mla_rep = apply_mla_kv_surgery(model, compression_ratio=cfg.mla_compression_ratio)
        mla_summary = mla_rep.summary()
        if verbose:
            print(f"  [{mla_summary}]", flush=True)

    # Inject QAT-INT4 LoRA
    wrapped, trainable = inject_qat_lora(
        model,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        group_size=cfg.int4_group_size,
        enable_qat=True,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Pillar 3: Stochastic Recurrent-Depth H2 Loop Hook (1..max_h2_loops sampled per step!)
    n_layers = int(model.config.num_hidden_layers)
    h2_mid_idx = (n_layers * 2) // 3
    loop_hook_handle = None
    loop_ctrl = {"target_loops": 1, "in_loop": False}
    if cfg.enable_h2_loop and hasattr(model.model, "layers"):
        h2_layer = model.model.layers[h2_mid_idx]

        def _h2_stochastic_loop_hook(module, args, kwargs, output):
            if not module.training or loop_ctrl["in_loop"] or loop_ctrl["target_loops"] <= 1:
                return output
            loop_ctrl["in_loop"] = True
            try:
                h_in = args[0]
                cur_out = output
                for _ in range(loop_ctrl["target_loops"] - 1):
                    h_out = cur_out[0] if isinstance(cur_out, tuple) else cur_out
                    h_blend = (1.0 - cfg.h2_damping) * h_in + cfg.h2_damping * h_out
                    cur_out = module(h_blend, *args[1:], **kwargs)
                return cur_out
            finally:
                loop_ctrl["in_loop"] = False

        loop_hook_handle = h2_layer.register_forward_hook(_h2_stochastic_loop_hook, with_kwargs=True)

    # Pillar 2: Differentiable Self-Indexing KV Hook (Auto-L0_PIN lossless top-K + 16:1 compression!)
    base_sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
    comp_state = {"enabled": False}

    def _omega_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        seq_len = key.shape[2]
        if comp_state["enabled"] and module.training:
            usable = seq_len - cfg.sink_tokens - cfg.recent_tokens
            n_c = usable // cfg.chunk_size
            if n_c >= 2:
                c_end = cfg.sink_tokens + n_c * cfg.chunk_size
                km = key[:, :, cfg.sink_tokens : c_end, :].view(key.shape[0], key.shape[1], n_c, cfg.chunk_size, key.shape[3])
                vm = value[:, :, cfg.sink_tokens : c_end, :].view(value.shape[0], value.shape[1], n_c, cfg.chunk_size, value.shape[3])
                sal = km.float().norm(dim=-1, keepdim=True)
                ws = F.softmax(sal * 2.0, dim=-2).to(key.dtype)
                kc = (km * ws).sum(dim=-2, keepdim=True).expand_as(km)
                vc = (vm * ws).sum(dim=-2, keepdim=True).expand_as(vm)

                # Differentiable Self-Indexing Auto-L0_PIN: keep highest-novelty chunks lossless!
                pin_k = min(cfg.auto_pin_top_k, max(0, n_c - 1))
                if pin_k > 0:
                    c_means = vm.float().mean(dim=-2)  # [B, H, n_c, D]
                    nov = (c_means - c_means.mean(dim=2, keepdim=True)).norm(dim=-1)  # [B, H, n_c]
                    top_idx = torch.topk(nov, k=pin_k, dim=-1).indices
                    pin_mask = torch.zeros_like(nov, dtype=key.dtype)
                    pin_mask.scatter_(-1, top_idx, 1.0)
                    pm = pin_mask.unsqueeze(-1).unsqueeze(-1)
                    kc = pm * km + (1.0 - pm) * kc
                    vc = pm * vm + (1.0 - pm) * vc

                kc = kc.reshape(key.shape[0], key.shape[1], n_c * cfg.chunk_size, key.shape[3])
                vc = vc.reshape(value.shape[0], value.shape[1], n_c * cfg.chunk_size, value.shape[3])
                key = torch.cat([key[:, :, : cfg.sink_tokens, :], kc, key[:, :, c_end:, :]], dim=2)
                value = torch.cat([value[:, :, : cfg.sink_tokens, :], vc, value[:, :, c_end:, :]], dim=2)
        return base_sdpa_fn(module, query, key, value, attention_mask, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS["lueprism_omega"] = _omega_sdpa
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = "lueprism_omega"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.total_steps), eta_min=cfg.lr * 0.1)

    # Interleaved Multi-Task Training (SFT 4 : ORPO 1 + KL-Anchor + Stochastic H2 Loop + Self-Indexing!)
    rng = random.Random(20261207)
    model.train()
    sft_init = sft_final = 0.0
    orpo_init = orpo_final = 0.0
    orpo_idx = 0

    for step in range(cfg.total_steps):
        comp_state["enabled"] = step >= (cfg.total_steps // 3)
        loop_ctrl["target_loops"] = rng.randint(1, max(1, cfg.max_h2_loops)) if cfg.enable_h2_loop else 1

        is_orpo_step = (cfg.orpo_every_n_sft > 0) and ((step + 1) % (cfg.orpo_every_n_sft + 1) == 0)
        opt.zero_grad(set_to_none=True)

        if not is_orpo_step:
            idx = step % len(seqs)
            ids = seqs[idx].to(dev)
            a_s = ans_starts[idx]
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            targets = ids[:, 1:].clone()
            if a_s > 1 and a_s < targets.shape[1]:
                targets[:, : a_s - 1] = -100
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            loss = ce_loss
            if idx in teacher_soft and cfg.kl_weight > 0.0:
                tv, ti = teacher_soft[idx]
                tv_g, ti_g = tv.to(dev), ti.to(dev)
                T = cfg.kl_temp
                s_sel = logits.gather(-1, ti_g)
                kl = F.kl_div(F.log_softmax(s_sel / T, dim=-1), F.softmax(tv_g / T, dim=-1), reduction="batchmean") * (T * T) / max(1, logits.shape[1])
                loss = (1.0 - cfg.kl_weight) * ce_loss + cfg.kl_weight * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            lv = float(loss.item())
            if sft_init == 0.0:
                sft_init = lv
            sft_final = lv
            if verbose and (step == 0 or (step + 1) % max(1, cfg.total_steps // 4) == 0):
                print(f"  [Omega v2 SFT  {step + 1:3d}/{cfg.total_steps}] comp={int(comp_state['enabled'])} h2={loop_ctrl['target_loops']}x | loss={lv:.4f}", flush=True)
        else:
            comp_state["enabled"] = False
            loop_ctrl["target_loops"] = 1
            pair = orpo_pairs[orpo_idx % len(orpo_pairs)]
            orpo_idx += 1
            p_ids = tok(pair["prompt"], return_tensors="pt").input_ids.to(dev)
            c_ids = tok(pair["chosen"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            r_ids = tok(pair["rejected"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            if eos_id is not None:
                e = torch.tensor([[eos_id]], device=dev, dtype=torch.long)
                c_ids = torch.cat([c_ids, e], dim=1)
                r_ids = torch.cat([r_ids, e], dim=1)
            ce_c, lp_c = _avg_logprob_on_response(model, p_ids, c_ids)
            _, lp_r = _avg_logprob_on_response(model, p_ids, r_ids)
            log_odds_c = lp_c - torch.log1p(-torch.exp(lp_c.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
            log_odds_r = lp_r - torch.log1p(-torch.exp(lp_r.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
            orpo_loss = -F.logsigmoid(log_odds_c - log_odds_r)
            loss = ce_c + cfg.orpo_lambda * orpo_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            ov = float(orpo_loss.item())
            if orpo_init == 0.0:
                orpo_init = ov
            orpo_final = ov
            if verbose and (orpo_idx == 1 or orpo_idx % 8 == 0):
                print(f"  [Omega v2 ORPO {step + 1:3d}/{cfg.total_steps}] ce={float(ce_c.item()):.4f} | orpo={ov:.4f} | margin={float((log_odds_c - log_odds_r).item()):+.2f}", flush=True)

    # Cleanup hooks, merge QAT-LoRA, save & streaming-bake PHOTON adapter + AWQ scales!
    if loop_hook_handle is not None:
        loop_hook_handle.remove()
    model.config._attn_implementation = prev_impl
    ALL_ATTENTION_FUNCTIONS.pop("lueprism_omega", None)
    model.eval()
    merge_and_unload_qat_lora(model)
    model.save_pretrained(out_path)
    tok.save_pretrained(out_path)

    del model, opt, teacher_soft
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    stream_convert_hf_to_photon(
        StreamingConvertConfig(
            model_id=str(out_path),
            out_dir=str(out_path),
            chunk_size=cfg.chunk_size,
            sink_tokens=cfg.sink_tokens,
            recent_tokens=cfg.recent_tokens,
            seq_len=1024,
            num_samples=4,
            distill_steps=100,
            device=cfg.device,
            dtype=cfg.dtype,
        ),
        verbose=verbose,
    )

    rep = {
        "base_model_id": cfg.base_model_id,
        "out_dir": str(out_path),
        "wrapped_modules": wrapped,
        "trainable_params": trainable,
        "sft_loss": [round(sft_init, 4), round(sft_final, 4)],
        "orpo_loss": [round(orpo_init, 4), round(orpo_final, 4)],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_path / "omega_distill_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
