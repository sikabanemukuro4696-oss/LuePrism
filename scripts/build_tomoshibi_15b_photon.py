"""Official Build Pipeline for `Tomoshibi-1.5B-PHOTON-v1` (燈).

Trains on the 1,000-sample PHOTON-Native v5 structured dataset (`data/photon_native_train_v5.jsonl`)
using 3-Stage Stepped QAT-INT4 + Self-Indexing Auto-L0_PIN + Interleaved ORPO (5:1) + Cosine LR
on a single 8GB GPU, then bakes dedicated `photon_adapter.safetensors` & `awq_scales.safetensors`
and runs the full graduation exam:
  [Exam 1] Unseen Held-Out 12-Task Japanese Intelligence & Zero-ZhLeak Gate
  [Exam 2] Tool-Integrated Reasoning (<python> & <kb_query>)
  [Exam 3] 16K-Token 6-Tier PHOTON KV Long-Context Extraction (AWQ INT4 1-Graph)
"""

from __future__ import annotations

import gc
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.frontier.streaming_converter import StreamingConvertConfig, stream_convert_hf_to_photon
from lueprism.upcycle.omega_distill import _avg_logprob_on_response
from lueprism.upcycle.qat_lora import inject_qat_lora, merge_and_unload_qat_lora
from tests.run_full_jp_distill import evaluate_held_out

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET = ROOT / "data" / "photon_native_train_v5.jsonl"
OUT_DIR = ROOT / "models" / "Tomoshibi-1.5B-PHOTON-v1"


def train_tomoshibi() -> Dict[str, object]:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(ln) for ln in DATASET.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    eos_id = tok.eos_token_id
    marker_ids = tok("### 回答:\n", add_special_tokens=False).input_ids

    # Tokenize all 1,000 samples with Assistant-Only boundary
    seqs: List[torch.Tensor] = []
    ans_starts: List[int] = []
    orpo_pool: List[Dict[str, str]] = []
    for r in rows:
        ids = tok(r["text"], return_tensors="pt", truncation=True, max_length=639).input_ids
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
        if r.get("orpo_rejected"):
            orpo_pool.append(
                {
                    "prompt": f"### 指示:\n{r['prompt']}\n\n### 回答:\n",
                    "chosen": r["response"],
                    "rejected": r["orpo_rejected"],
                }
            )

    print(f"=== Building Tomoshibi-1.5B-PHOTON-v1 ({len(seqs)} SFT + {len(orpo_pool)} ORPO pairs) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    wrapped, trainable = inject_qat_lora(model, rank=16, alpha=32.0, group_size=64, enable_qat=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Differentiable Self-Indexing Auto-L0_PIN + Stepped Compression Hook
    base_sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
    comp_cfg = {"chunk_size": 0, "sink": 16, "recent": 96, "pin_k": 2}

    def _tomoshibi_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        cs = comp_cfg["chunk_size"]
        seq_len = key.shape[2]
        if cs > 0 and module.training:
            usable = seq_len - comp_cfg["sink"] - comp_cfg["recent"]
            n_c = usable // cs
            if n_c >= 2:
                c_end = comp_cfg["sink"] + n_c * cs
                km = key[:, :, comp_cfg["sink"] : c_end, :].view(key.shape[0], key.shape[1], n_c, cs, key.shape[3])
                vm = value[:, :, comp_cfg["sink"] : c_end, :].view(value.shape[0], value.shape[1], n_c, cs, value.shape[3])
                sal = km.float().norm(dim=-1, keepdim=True)
                ws = F.softmax(sal * 2.0, dim=-2).to(key.dtype)
                kc = (km * ws).sum(dim=-2, keepdim=True).expand_as(km)
                vc = (vm * ws).sum(dim=-2, keepdim=True).expand_as(vm)

                pin_k = min(comp_cfg["pin_k"], max(0, n_c - 1))
                if pin_k > 0:
                    cm = vm.float().mean(dim=-2)
                    nov = (cm - cm.mean(dim=2, keepdim=True)).norm(dim=-1)
                    top_i = torch.topk(nov, k=pin_k, dim=-1).indices
                    pm = torch.zeros_like(nov, dtype=key.dtype).scatter_(-1, top_i, 1.0).unsqueeze(-1).unsqueeze(-1)
                    kc = pm * km + (1.0 - pm) * kc
                    vc = pm * vm + (1.0 - pm) * vc

                kc = kc.reshape(key.shape[0], key.shape[1], n_c * cs, key.shape[3])
                vc = vc.reshape(value.shape[0], value.shape[1], n_c * cs, value.shape[3])
                key = torch.cat([key[:, :, : comp_cfg["sink"], :], kc, key[:, :, c_end:, :]], dim=2)
                value = torch.cat([value[:, :, : comp_cfg["sink"], :], vc, value[:, :, c_end:, :]], dim=2)
        return base_sdpa_fn(module, query, key, value, attention_mask, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS["tomoshibi_train"] = _tomoshibi_sdpa
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = "tomoshibi_train"

    stages = [
        ("phase1_int4_anchor", 0, 180, 1.8e-4),
        ("phase2_mid_8x_pin", 8, 180, 1.1e-4),
        ("phase3_2m_16x_pin", 16, 180, 6.0e-5),
    ]
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    rng = random.Random(20261207)
    sft_order = list(range(len(seqs)))
    orpo_order = list(range(len(orpo_pool)))
    sft_ptr = 0
    orpo_ptr = 0
    stage_logs = []

    model.train()
    for st_name, cs, n_steps, lr in stages:
        comp_cfg["chunk_size"] = cs
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
        rng.shuffle(sft_order)
        rng.shuffle(orpo_order)
        sft_losses = []
        orpo_margins = []

        for step in range(n_steps):
            is_orpo = ((step + 1) % 6 == 0)  # Interleaved 5 SFT : 1 ORPO (zero forgetting!)
            opt.zero_grad(set_to_none=True)
            if not is_orpo:
                idx = sft_order[sft_ptr % len(sft_order)]
                sft_ptr += 1
                ids = seqs[idx].to(dev)
                a_s = ans_starts[idx]
                logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                targets = ids[:, 1:].clone()
                if a_s > 1 and a_s < targets.shape[1]:
                    targets[:, : a_s - 1] = -100
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                sft_losses.append(float(loss.item()))
            else:
                comp_cfg["chunk_size"] = 0
                pair = orpo_pool[orpo_order[orpo_ptr % len(orpo_order)]]
                orpo_ptr += 1
                p_ids = tok(pair["prompt"], return_tensors="pt").input_ids.to(dev)
                c_ids = tok(pair["chosen"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                r_ids = tok(pair["rejected"], return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                if eos_id is not None:
                    e = torch.tensor([[eos_id]], device=dev, dtype=torch.long)
                    c_ids = torch.cat([c_ids, e], dim=1)
                    r_ids = torch.cat([r_ids, e], dim=1)
                ce_c, lp_c = _avg_logprob_on_response(model, p_ids, c_ids)
                _, lp_r = _avg_logprob_on_response(model, p_ids, r_ids)
                lo_c = lp_c - torch.log1p(-torch.exp(lp_c.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
                lo_r = lp_r - torch.log1p(-torch.exp(lp_r.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
                orpo_l = -F.logsigmoid(lo_c - lo_r)
                loss = ce_c + 0.15 * orpo_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                orpo_margins.append(float((lo_c - lo_r).item()))
                comp_cfg["chunk_size"] = cs

        avg_head = sum(sft_losses[:15]) / max(1, len(sft_losses[:15]))
        avg_tail = sum(sft_losses[-15:]) / max(1, len(sft_losses[-15:]))
        avg_m = sum(orpo_margins[-10:]) / max(1, len(orpo_margins[-10:]))
        print(f"  [{st_name:18s}] cs={cs:2d} | SFT {avg_head:.3f} -> {avg_tail:.3f} | ORPO margin={avg_m:+.2f}", flush=True)
        stage_logs.append({"stage": st_name, "chunk_size": cs, "sft_start": round(avg_head, 4), "sft_end": round(avg_tail, 4), "orpo_margin": round(avg_m, 2)})

    model.config._attn_implementation = prev_impl
    ALL_ATTENTION_FUNCTIONS.pop("tomoshibi_train", None)
    model.eval()
    merge_and_unload_qat_lora(model)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Streaming-bake Tomoshibi's dedicated PHOTON Adapter + AWQ scales!
    stream_convert_hf_to_photon(
        StreamingConvertConfig(
            model_id=str(OUT_DIR),
            out_dir=str(OUT_DIR),
            chunk_size=16,
            sink_tokens=16,
            recent_tokens=128,
            seq_len=1024,
            num_samples=4,
            distill_steps=120,
            device="cuda",
            dtype="bfloat16",
        ),
        verbose=True,
    )

    return {
        "model": "Tomoshibi-1.5B-PHOTON-v1",
        "out_dir": str(OUT_DIR),
        "trainable_params": trainable,
        "stages": stage_logs,
        "train_elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def run_graduation_exams(train_rep: Dict[str, object]) -> None:
    print("\n==========================================================================")
    print("  [Exam 1/3] Unseen Held-Out 12-Task Intelligence & Zero-ZhLeak Gate")
    print("==========================================================================", flush=True)
    hits, zh, tps = evaluate_held_out("Tomoshibi-1.5B", str(OUT_DIR), str(OUT_DIR))

    print("\n==========================================================================")
    print("  [Exam 2/3] Tool-Integrated Reasoning (<python> & <kb_query>)")
    print("==========================================================================", flush=True)
    tok = AutoTokenizer.from_pretrained(str(OUT_DIR))
    dec = LuePrismNativeHFDecoder(str(OUT_DIR), max_seq_len=2048, quant="int4_awq", device="cuda", use_cuda_graph=True, adapter_dir=str(OUT_DIR))
    tool_probes = [
        ("Tool_PY", "### 指示:\n計算ツールを使って正確に求めてください：43×27−318\n\n### 回答:\n", "<python>"),
        ("Tool_KB", "### 指示:\n知識バンクを検索して正確に答えてください：東海道新幹線の開業年と起点・終点駅は？\n\n### 回答:\n", "<kb_query>"),
    ]
    tool_hits = 0
    for name, prompt, expect in tool_probes:
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
        out_ids, dtps = dec.generate_greedy(ids, max_new_tokens=48)
        toks = out_ids[0].tolist()
        if tok.eos_token_id in toks:
            toks = toks[: toks.index(tok.eos_token_id)]
        ans = tok.decode(toks, skip_special_tokens=True).strip().replace("\n", " ")
        ok = expect in ans
        tool_hits += int(ok)
        print(f"  [Tomoshibi Tool] {name:8s} [{'OK' if ok else 'XX'}] {dtps:5.1f} tok/s | {ans[:70]!r}", flush=True)

    print("\n==========================================================================")
    print("  [Exam 3/3] 16K-Token 6-Tier PHOTON KV Long-Context Extraction (AWQ INT4)")
    print("==========================================================================", flush=True)
    ad = PhotonKVAdapter.from_pretrained(str(OUT_DIR), device="cuda")
    cache = LuePrismPluginCache(num_layers=dec.n_layers, chunk_size=16, sink_tokens=16, recent_window=128, restored_top_k_chunks=12, adapter=ad)
    filler = "定例システム監査ログ：国内拠点の電力・温度・通信遅延はすべて正常値内で推移している。\n" * 240
    doc = (
        "=== 燈（Tomoshibi）16K長文試験 ===\n"
        + filler
        + "【2026年極秘規定】特別デジタル環境税の最新税率は12.5%、現行管轄コードはTOMOSHIBI-7788である。\n"
        + filler
        + "\n### 指示:\n資料に基づき、特別デジタル環境税の最新税率と現行管轄コードを簡潔に答えてください。\n\n### 回答:\n"
    )
    ids_16k = tok(doc, return_tensors="pt").input_ids.to("cuda")
    out_16k, pre_s, dec_16k_tps = dec.generate_long_photon(ids_16k, cache=cache, max_new_tokens=40, eos_token_id=tok.eos_token_id)
    ans_16k = tok.decode(out_16k[0], skip_special_tokens=True).strip().replace("\n", " ")
    hit_16k = ("12.5" in ans_16k) or ("TOMOSHIBI-7788" in ans_16k)
    kv_mb = sum(
        (l.keys.numel() + l.values.numel()) * l.keys.element_size()
        for l in cache.layers
        if getattr(l, "keys", None) is not None
    ) / (1024 ** 2)
    print(
        f"  [Tomoshibi 16K] ctx={ids_16k.shape[1]:,} tok | prefill={pre_s:.2f}s | dec={dec_16k_tps:.1f} tok/s | "
        f"GPU KV={kv_mb:.1f} MB | hit={hit_16k} | out={ans_16k[:70]!r}",
        flush=True,
    )

    summary = {
        **train_rep,
        "held_out_12": f"{hits}/12",
        "zh_leaks": zh,
        "avg_decode_tps": round(tps, 1),
        "tool_exam": f"{tool_hits}/2",
        "long_ctx_16k_tokens": int(ids_16k.shape[1]),
        "long_ctx_16k_hit": hit_16k,
        "long_ctx_16k_tps": round(dec_16k_tps, 1),
        "long_ctx_16k_gpu_kv_mb": round(kv_mb, 1),
    }
    (OUT_DIR / "tomoshibi_build_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n==========================================================================")
    print(f"  TOMOSHIBI-1.5B-PHOTON-v1 GRADUATION COMPLETE!")
    print(f"  Held-Out: {hits}/12 (ZhLeaks={zh}, {tps:.1f} tok/s) | Tools: {tool_hits}/2 | 16K Hit: {hit_16k} ({dec_16k_tps:.1f} tok/s, {kv_mb:.1f} MB KV)")
    print(f"  Saved to: {OUT_DIR}")
    print("==========================================================================")


if __name__ == "__main__":
    rep = train_tomoshibi()
    run_graduation_exams(rep)
