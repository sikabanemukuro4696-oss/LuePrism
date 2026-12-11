"""3-Stage Frozen-Backbone Fast PHOTON Converter (`lueprism convert`).

Converts any Hugging Face CausalLM (Qwen / Llama / Gemma / Mistral) into a
PHOTON-calibrated adapter sidecar (<1 MB) in ~20-60 seconds on a single 8GB GPU:
  Stage 1: Single-pass frozen-LLM forward using a custom SDPA capture hook
           (`ALL_ATTENTION_FUNCTIONS["lueprism_calib"]`) to extract post-RoPE
           `(K_sink, V_sink, K_chunks, V_chunks, Q_probe, V_probe)` per layer.
  Stage 2: Unload the base LLM to free 100% VRAM, then distill each layer's
           `PhotonLayerAdapter` against exact full-KV attention output + true
           chunk attention mass (Value Routing alignment).
  Stage 3: Compute per-layer sensitivity & adaptive Top-K budget, and save
           `photon_adapter.safetensors` + `photon_config.json`.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lueprism.converter.adapter import (
    PhotonAdapterConfig,
    PhotonKVAdapter,
    PhotonLayerAdapter,
)


DEFAULT_CALIB_TEXTS: List[str] = [
    (
        "The PHOTON architecture introduces hierarchical autoregressive modeling that compresses "
        "token sequences into multi-resolution latent representations. "
    ) * 18
    + "\n[AUDIT RECORD]: Primary reactor code ALPHA-4092 stabilized at 14.8 MPa.\n"
    + (
        "Routine telemetry confirmed nominal coolant flow and grid frequency stability across all "
        "four regional substations during the overnight maintenance window. "
    ) * 24
    + "\nQuestion: What is the primary reactor code and pressure in the audit record?\nAnswer: ALPHA-4092, 14.8 MPa.",
    (
        "大規模言語モデルの長文脈推論では、KVキャッシュのメモリ容量と帯域幅が最大のボトルネックとなる。"
    ) * 18
    + "\n【重要記録】観測コード KAGAMI-8821：第3観測所の気温は氷点下12.4度であった。\n"
    + (
        "階層的圧縮とValue Routingを組み合わせることで、過去の文脈を1/16から1/64へ圧縮しつつ、"
        "重要なチャンクだけを復元して高精度な検索と高速生成を両立できる。"
    ) * 20
    + "\n質問：重要記録の観測コードと第3観測所の気温は？\n回答：KAGAMI-8821、氷点下12.4度。",
    (
        "def binary_search_interval(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    ) * 8
    + "\n# RELEASE_TOKEN = ZETA-9914-CORE (chunk_size=16, dtype=bf16)\n"
    + (
        "def merge_sorted(a, b):\n"
        "    i = j = 0\n"
        "    out = []\n"
        "    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n"
        "            out.append(a[i]); i += 1\n"
        "        else:\n"
        "            out.append(b[j]); j += 1\n"
        "    return out + a[i:] + b[j:]\n"
    ) * 8
    + "\n# Question: What is RELEASE_TOKEN?\n# Answer: ZETA-9914-CORE",
    (
        "In distributed systems, consensus protocols such as Raft and Paxos guarantee linearizable "
        "state transitions across replicated state machines under partial network partitions. "
    ) * 18
    + "\n[INCIDENT TICKET NOVA-31415]: Failover completed in 420 milliseconds with zero lost commits.\n"
    + (
        "Leader election timeouts, append-entries heartbeats, and log compaction snapshots work "
        "together so slow followers catch up without exhausting disk or network I/O budgets. "
    ) * 22
    + "\nQuestion: Which incident ticket recorded a 420 millisecond failover?\nAnswer: NOVA-31415.",
]


@dataclass
class ConvertConfig:
    model_id: str
    out_dir: str
    chunk_size: int = 16
    sink_tokens: int = 16
    recent_tokens: int = 128
    probe_tokens: int = 64
    seq_len: int = 1024
    num_samples: int = 4
    distill_steps: int = 160
    lr: float = 0.05
    base_top_k: int = 8
    optimize_routing: bool = False
    calib_file: Optional[str] = None
    device: str = "cuda"
    dtype: str = "bfloat16"


def _load_calib_texts(calib_file: Optional[str], num_samples: int) -> List[str]:
    if calib_file is not None:
        raw = Path(calib_file).read_text(encoding="utf-8")
        blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
        if blocks:
            out: List[str] = []
            while len(out) < num_samples:
                out.extend(blocks)
            return out[:num_samples]
    out = []
    while len(out) < num_samples:
        out.extend(DEFAULT_CALIB_TEXTS)
    return out[:num_samples]


def _compute_teacher_and_baseline(
    q_probe: torch.Tensor,   # [S_n, H_q, P, D]
    k_sink: torch.Tensor,    # [S_n, H_kv, S_sink, D]
    v_sink: torch.Tensor,    # [S_n, H_kv, S_sink, D]
    k_chunks: torch.Tensor,  # [S_n, H_kv, N_c, C, D]
    v_chunks: torch.Tensor,  # [S_n, H_kv, N_c, C, D]
    k_recent: torch.Tensor,  # [S_n, H_kv, S_rec, D]
    v_recent: torch.Tensor,  # [S_n, H_kv, S_rec, D]
    v_probe: torch.Tensor,   # [S_n, H_kv, P, D]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, float]:
    """Compute exact full-KV teacher output, within-chunk token salience, chunk mass, and baseline metrics."""
    sn, h_q, p_len, hd = q_probe.shape
    _, h_kv, n_c, c_sz, _ = k_chunks.shape
    g_rep = h_q // h_kv
    scale = hd ** -0.5

    # Reshape Q to [S_n, H_kv, G, P, D]
    q_g = q_probe.float().view(sn, h_kv, g_rep, p_len, hd)
    k_flat = k_chunks.float().view(sn, h_kv, n_c * c_sz, hd)
    v_flat = v_chunks.float().view(sn, h_kv, n_c * c_sz, hd)
    ks_f = k_sink.float()
    vs_f = v_sink.float()
    kr_f = k_recent.float()
    vr_f = v_recent.float()

    k_full = torch.cat([ks_f, k_flat, kr_f], dim=2).unsqueeze(2)
    v_full = torch.cat([vs_f, v_flat, vr_f], dim=2).unsqueeze(2)

    scores_full = torch.matmul(q_g, k_full.transpose(-1, -2)) * scale
    attn_full = F.softmax(scores_full, dim=-1)
    y_teacher = torch.matmul(attn_full, v_full)  # [S_n, H_kv, G, P, D]

    # True within-chunk token salience & per-chunk mass (excluding sink & recent)
    s_sink = ks_f.shape[2]
    s_mid = n_c * c_sz
    attn_mid = attn_full[..., s_sink : s_sink + s_mid].view(sn, h_kv, g_rep, p_len, n_c, c_sz)
    token_mass = attn_mid.mean(dim=(2, 3))  # [S_n, H_kv, N_c, C]
    token_salience_dist = token_mass / token_mass.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    chunk_mass = token_mass.sum(dim=-1)  # [S_n, H_kv, N_c]
    # Reform #2: Per-KV-head long-range retrieval mass (how strongly each head attends to far-past)
    head_ret_raw = chunk_mass.sum(dim=-1).mean(dim=0)  # [H_kv]
    head_ret_weights = (head_ret_raw / head_ret_raw.mean().clamp(min=1e-6)).clamp(0.25, 3.0)
    chunk_mass_norm = chunk_mass / chunk_mass.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    # Naive baseline (paired center slot + uncalibrated centered Value Routing)
    mid = c_sz // 2
    k_base = k_chunks[:, :, :, mid, :].float()
    v_base = v_chunks[:, :, :, mid, :].float()
    k_b_cat = torch.cat([ks_f, k_base, kr_f], dim=2).unsqueeze(2)
    v_b_cat = torch.cat([vs_f, v_base, vr_f], dim=2).unsqueeze(2)
    scores_b = torch.matmul(q_g, k_b_cat.transpose(-1, -2)) * scale
    y_base = torch.matmul(F.softmax(scores_b, dim=-1), v_b_cat)

    y_var = y_teacher.var().clamp(min=1e-6)
    base_nmse = float((F.mse_loss(y_base, y_teacher) / y_var).item())
    base_cos = float(F.cosine_similarity(y_base, y_teacher, dim=-1).mean().item())

    # Baseline routing Top-8 mass capture
    v_mean = v_chunks.float().mean(dim=3)
    v_sig = F.normalize(v_mean - v_mean.mean(dim=-1, keepdim=True), p=2, dim=-1, eps=1e-6)
    qv = v_probe.float().mean(dim=2)
    q_sig = F.normalize(qv - qv.mean(dim=-1, keepdim=True), p=2, dim=-1, eps=1e-6)
    r_scores = (q_sig.unsqueeze(2) * v_sig).sum(dim=-1)  # [S_n, H_kv, N_c]
    top_k = min(8, n_c)
    top_idx = torch.topk(r_scores, k=top_k, dim=-1).indices
    captured = torch.gather(chunk_mass_norm, -1, top_idx).sum(dim=-1)
    oracle = torch.topk(chunk_mass_norm, k=top_k, dim=-1).values.sum(dim=-1).clamp(min=1e-8)
    base_recall = float((captured / oracle).mean().item())

    return y_teacher, token_salience_dist, chunk_mass_norm, head_ret_weights, base_nmse, base_cos, base_recall


def _distill_single_layer(
    layer_adapter: PhotonLayerAdapter,
    q_probe: torch.Tensor,
    k_sink: torch.Tensor,
    v_sink: torch.Tensor,
    k_chunks: torch.Tensor,
    v_chunks: torch.Tensor,
    k_recent: torch.Tensor,
    v_recent: torch.Tensor,
    v_probe: torch.Tensor,
    steps: int = 160,
    lr: float = 0.05,
    optimize_routing: bool = False,
) -> Dict[str, float]:
    """Distill one layer's `PhotonLayerAdapter` on GPU in ~0.3-0.6s."""
    sn, h_q, p_len, hd = q_probe.shape
    _, h_kv, n_c, c_sz, _ = k_chunks.shape
    g_rep = h_q // h_kv
    scale = hd ** -0.5

    with torch.no_grad():
        y_teacher, token_salience_dist, chunk_mass_norm, head_ret_weights, base_nmse, base_cos, base_recall = (
            _compute_teacher_and_baseline(
                q_probe, k_sink, v_sink, k_chunks, v_chunks, k_recent, v_recent, v_probe
            )
        )
        layer_adapter.head_retrieval_weights.copy_(head_ret_weights.to(layer_adapter.head_retrieval_weights.device))
        q_g = q_probe.float().view(sn, h_kv, g_rep, p_len, hd)
        ks_f = k_sink.float()
        vs_f = v_sink.float()
        kr_f = k_recent.float()
        vr_f = v_recent.float()
        kf = k_chunks.float()
        vf = v_chunks.float()
        qv_mean = v_probe.float().mean(dim=2)  # [S_n, H_kv, D]
        y_var = y_teacher.var().clamp(min=1e-6)

    layer_adapter.train()
    layer_adapter.route_log_w.requires_grad_(optimize_routing)
    params = [p for p in layer_adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)

        # 1) Direct within-chunk token salience supervision (smooth, exact gradient)
        sw = layer_adapter.score_w.float().view(1, h_kv, 1, 1, hd)
        svw = layer_adapter.score_v_w.float().view(1, h_kv, 1, 1, hd)
        pb = layer_adapter.pos_bias.float().view(1, h_kv, 1, c_sz)
        sel_logits = ((kf * sw).sum(dim=-1) + (vf * svw).sum(dim=-1)) * scale + pb
        loss_salience = F.kl_div(
            F.log_softmax(sel_logits, dim=-1),
            token_salience_dist,
            reduction="batchmean",
        )

        # 2) Straight-Through Top-1 attention distillation under exact [sink, comp, recent] layout
        k_comp, v_comp, sig = layer_adapter.compress_and_signature(k_chunks, v_chunks, hard=False)
        k_cat = torch.cat([ks_f, k_comp.float(), kr_f], dim=2).unsqueeze(2)
        v_cat = torch.cat([vs_f, v_comp.float(), vr_f], dim=2).unsqueeze(2)
        scores_s = torch.matmul(q_g, k_cat.transpose(-1, -2)) * scale
        y_student = torch.matmul(F.softmax(scores_s, dim=-1), v_cat)

        loss_nmse = F.mse_loss(y_student, y_teacher) / y_var
        loss_cos = 1.0 - F.cosine_similarity(y_student, y_teacher, dim=-1).mean()

        loss = loss_salience + 0.5 * loss_nmse + 0.25 * loss_cos
        if optimize_routing:
            q_sig = layer_adapter.encode_query_value(qv_mean)
            route_logits = (q_sig.unsqueeze(2) * sig.float()).sum(dim=-1) * 8.0
            loss_route = F.kl_div(
                F.log_softmax(route_logits, dim=-1),
                chunk_mass_norm,
                reduction="batchmean",
            )
            loss = loss + 0.35 * loss_route + 0.25 * layer_adapter.route_log_w.pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()

    layer_adapter.eval()
    with torch.no_grad():
        k_comp, v_comp, sig = layer_adapter.compress_and_signature(k_chunks, v_chunks, hard=True)
        k_cat = torch.cat([ks_f, k_comp.float(), kr_f], dim=2).unsqueeze(2)
        v_cat = torch.cat([vs_f, v_comp.float(), vr_f], dim=2).unsqueeze(2)
        scores_s = torch.matmul(q_g, k_cat.transpose(-1, -2)) * scale
        y_student = torch.matmul(F.softmax(scores_s, dim=-1), v_cat)

        opt_nmse = float((F.mse_loss(y_student, y_teacher) / y_var).item())
        opt_cos = float(F.cosine_similarity(y_student, y_teacher, dim=-1).mean().item())

        q_sig = layer_adapter.encode_query_value(qv_mean)
        r_scores = (q_sig.unsqueeze(2) * sig.float()).sum(dim=-1)
        top_k = min(8, n_c)
        top_idx = torch.topk(r_scores, k=top_k, dim=-1).indices
        captured = torch.gather(chunk_mass_norm, -1, top_idx).sum(dim=-1)
        oracle = torch.topk(chunk_mass_norm, k=top_k, dim=-1).values.sum(dim=-1).clamp(min=1e-8)
        opt_recall = float((captured / oracle).mean().item())

    return {
        "base_nmse": base_nmse,
        "opt_nmse": opt_nmse,
        "base_cos": base_cos,
        "opt_cos": opt_cos,
        "base_recall": base_recall,
        "opt_recall": opt_recall,
    }


def convert_hf_to_photon_adapter(cfg: ConvertConfig, verbose: bool = True) -> Path:
    """Run the 3-stage fast PHOTON conversion pipeline on any HF CausalLM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    t_total = time.perf_counter()
    torch_dtype = getattr(torch, cfg.dtype)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    if verbose:
        print(f"=== LuePrism Fast PHOTON Converter (`lueprism convert`) ===")
        print(f"Model      : {cfg.model_id}")
        print(f"Output     : {cfg.out_dir}")
        print(f"Config     : chunk={cfg.chunk_size}, seq={cfg.seq_len}, samples={cfg.num_samples}, steps={cfg.distill_steps}")

    # ------------------------------------------------------------------
    # Stage 1: Single-Pass Frozen-LLM Q/K/V Calibration Extraction
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    mcfg = model.config
    num_layers = int(mcfg.num_hidden_layers)
    n_kv_heads = int(getattr(mcfg, "num_key_value_heads", mcfg.num_attention_heads))
    head_dim = int(getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads))
    layer_types = getattr(mcfg, "layer_types", None)
    if layer_types:
        full_layer_indices = [i for i, t in enumerate(layer_types) if t != "sliding_attention"]
    else:
        full_layer_indices = list(range(num_layers))
    full_layer_set = set(full_layer_indices)

    captured: Dict[int, Dict[str, List[torch.Tensor]]] = {
        idx: {
            "q_probe": [],
            "k_sink": [],
            "v_sink": [],
            "k_chunks": [],
            "v_chunks": [],
            "k_recent": [],
            "v_recent": [],
            "v_probe": [],
        }
        for idx in full_layer_indices
    }

    base_sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _calib_sdpa_wrapper(module, query, key, value, attention_mask, *args, **kwargs):
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx is not None and layer_idx in full_layer_set:
            seq_len = key.shape[2]
            usable = seq_len - cfg.sink_tokens - cfg.recent_tokens - cfg.probe_tokens
            n_chunks = usable // cfg.chunk_size
            if n_chunks >= 4:
                c_end = cfg.sink_tokens + n_chunks * cfg.chunk_size
                rec_start = seq_len - cfg.probe_tokens - cfg.recent_tokens
                rec_end = seq_len - cfg.probe_tokens
                bucket = captured[layer_idx]
                bucket["k_sink"].append(key[:, :, : cfg.sink_tokens, :].detach().to("cpu", dtype=torch.float16))
                bucket["v_sink"].append(value[:, :, : cfg.sink_tokens, :].detach().to("cpu", dtype=torch.float16))
                bucket["k_chunks"].append(
                    key[:, :, cfg.sink_tokens : c_end, :]
                    .detach()
                    .view(key.shape[0], key.shape[1], n_chunks, cfg.chunk_size, key.shape[3])
                    .to("cpu", dtype=torch.float16)
                )
                bucket["v_chunks"].append(
                    value[:, :, cfg.sink_tokens : c_end, :]
                    .detach()
                    .view(value.shape[0], value.shape[1], n_chunks, cfg.chunk_size, value.shape[3])
                    .to("cpu", dtype=torch.float16)
                )
                bucket["k_recent"].append(key[:, :, rec_start:rec_end, :].detach().to("cpu", dtype=torch.float16))
                bucket["v_recent"].append(value[:, :, rec_start:rec_end, :].detach().to("cpu", dtype=torch.float16))
                bucket["q_probe"].append(query[:, :, -cfg.probe_tokens :, :].detach().to("cpu", dtype=torch.float16))
                bucket["v_probe"].append(value[:, :, -cfg.probe_tokens :, :].detach().to("cpu", dtype=torch.float16))
        return base_sdpa_fn(module, query, key, value, attention_mask, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS["lueprism_calib"] = _calib_sdpa_wrapper
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = "lueprism_calib"

    # Simultaneously capture per-channel AWQ activation peaks during Stage 1 (zero extra forward pass!)
    awq_scales: Dict[str, torch.Tensor] = {}
    awq_hooks = []
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        for li in range(num_layers):
            lyr = model.model.layers[li]
            def _make_awq_hook(key: str):
                def _h(_m, inp):
                    x = inp[0].detach().float().abs().amax(dim=(0, 1)).cpu()
                    prev = awq_scales.get(key)
                    awq_scales[key] = x if prev is None else torch.maximum(prev, x)
                return _h
            if hasattr(lyr, "self_attn"):
                if hasattr(lyr.self_attn, "q_proj"):
                    awq_hooks.append(lyr.self_attn.q_proj.register_forward_pre_hook(_make_awq_hook(f"L{li}.qkv")))
                if hasattr(lyr.self_attn, "o_proj"):
                    awq_hooks.append(lyr.self_attn.o_proj.register_forward_pre_hook(_make_awq_hook(f"L{li}.o")))
            if hasattr(lyr, "mlp"):
                if hasattr(lyr.mlp, "gate_proj"):
                    awq_hooks.append(lyr.mlp.gate_proj.register_forward_pre_hook(_make_awq_hook(f"L{li}.gu")))
                if hasattr(lyr.mlp, "down_proj"):
                    awq_hooks.append(lyr.mlp.down_proj.register_forward_pre_hook(_make_awq_hook(f"L{li}.down")))

    texts = _load_calib_texts(cfg.calib_file, cfg.num_samples)
    with torch.inference_mode():
        for s_idx, txt in enumerate(texts):
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=cfg.seq_len).input_ids.to(device)
            if ids.shape[1] < cfg.sink_tokens + cfg.probe_tokens + cfg.chunk_size * 4:
                # Pad by repeating tokens if a short custom text was provided
                rep = (cfg.seq_len // max(1, ids.shape[1])) + 1
                ids = ids.repeat(1, rep)[:, : cfg.seq_len]
            _ = model(input_ids=ids, use_cache=False)

    for h in awq_hooks:
        h.remove()
    model.config._attn_implementation = prev_impl
    ALL_ATTENTION_FUNCTIONS.pop("lueprism_calib", None)

    # Unload base LLM immediately to free 100% of VRAM for Stage 2!
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t_stage1 = time.perf_counter() - t1
    if verbose:
        print(f"[Stage 1] Extracted post-RoPE Q/K/V for {len(full_layer_indices)} layers in {t_stage1:.2f}s (base LLM unloaded)")

    # ------------------------------------------------------------------
    # Stage 2: Layer-Local Attention & Routing Distillation
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    adapter_cfg = PhotonAdapterConfig(
        model_id=cfg.model_id,
        num_layers=num_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        chunk_size=cfg.chunk_size,
        layer_indices=full_layer_indices,
    )
    adapter = PhotonKVAdapter(adapter_cfg).to(device)

    layer_metrics: Dict[int, Dict[str, float]] = {}
    for idx in full_layer_indices:
        bucket = captured[idx]
        if not bucket["k_chunks"]:
            continue
        # Trim all samples to min common n_chunks
        min_nc = min(t.shape[2] for t in bucket["k_chunks"])
        q_probe = torch.cat(bucket["q_probe"], dim=0).to(device)
        k_sink = torch.cat(bucket["k_sink"], dim=0).to(device)
        v_sink = torch.cat(bucket["v_sink"], dim=0).to(device)
        k_chunks = torch.cat([t[:, :, :min_nc, :, :] for t in bucket["k_chunks"]], dim=0).to(device)
        v_chunks = torch.cat([t[:, :, :min_nc, :, :] for t in bucket["v_chunks"]], dim=0).to(device)
        k_recent = torch.cat(bucket["k_recent"], dim=0).to(device)
        v_recent = torch.cat(bucket["v_recent"], dim=0).to(device)
        v_probe = torch.cat(bucket["v_probe"], dim=0).to(device)

        layer_mod = adapter.get_layer(idx)
        assert layer_mod is not None
        m = _distill_single_layer(
            layer_mod,
            q_probe=q_probe,
            k_sink=k_sink,
            v_sink=v_sink,
            k_chunks=k_chunks,
            v_chunks=v_chunks,
            k_recent=k_recent,
            v_recent=v_recent,
            v_probe=v_probe,
            steps=cfg.distill_steps,
            lr=cfg.lr,
            optimize_routing=cfg.optimize_routing,
        )
        layer_metrics[idx] = m
        del q_probe, k_sink, v_sink, k_chunks, v_chunks, k_recent, v_recent, v_probe
        bucket.clear()

    t_stage2 = time.perf_counter() - t2

    # ------------------------------------------------------------------
    # Stage 3: Adaptive Per-Layer Top-K Allocation & Save Sidecar
    # ------------------------------------------------------------------
    base_nmse_avg = sum(m["base_nmse"] for m in layer_metrics.values()) / max(1, len(layer_metrics))
    opt_nmse_avg = sum(m["opt_nmse"] for m in layer_metrics.values()) / max(1, len(layer_metrics))
    base_cos_avg = sum(m["base_cos"] for m in layer_metrics.values()) / max(1, len(layer_metrics))
    opt_cos_avg = sum(m["opt_cos"] for m in layer_metrics.values()) / max(1, len(layer_metrics))
    base_rec_avg = sum(m["base_recall"] for m in layer_metrics.values()) / max(1, len(layer_metrics))
    opt_rec_avg = sum(m["opt_recall"] for m in layer_metrics.values()) / max(1, len(layer_metrics))

    # Allocate higher Top-K to high-sensitivity (retrieval) layers, lower Top-K to easy layers
    per_layer_top_k: Dict[int, int] = {}
    if layer_metrics:
        sorted_by_err = sorted(layer_metrics.items(), key=lambda kv: kv[1]["opt_nmse"])
        n_m = len(sorted_by_err)
        for rank, (idx, _) in enumerate(sorted_by_err):
            frac = rank / max(1, n_m - 1)
            if frac >= 0.75:
                per_layer_top_k[idx] = cfg.base_top_k + 4
            else:
                per_layer_top_k[idx] = cfg.base_top_k

    nmse_reduction_pct = (1.0 - opt_nmse_avg / max(1e-8, base_nmse_avg)) * 100.0
    adapter.config.per_layer_top_k = per_layer_top_k
    adapter.config.metrics = {
        "base_nmse": round(base_nmse_avg, 6),
        "opt_nmse": round(opt_nmse_avg, 6),
        "nmse_reduction_pct": round(nmse_reduction_pct, 2),
        "base_attn_cosine": round(base_cos_avg, 5),
        "opt_attn_cosine": round(opt_cos_avg, 5),
        "base_top8_mass_recall": round(base_rec_avg, 5),
        "opt_top8_mass_recall": round(opt_rec_avg, 5),
        "convert_time_sec": round(time.perf_counter() - t_total, 2),
    }

    out_path = adapter.save_pretrained(cfg.out_dir)
    if awq_scales:
        from safetensors.torch import save_file

        save_file({k: v.to(torch.float16).contiguous() for k, v in awq_scales.items()}, str(out_path / "awq_scales.safetensors"))
    size_kb = (out_path / "photon_adapter.safetensors").stat().st_size / 1024.0
    t_all = time.perf_counter() - t_total

    if verbose:
        awq_kb = ((out_path / "awq_scales.safetensors").stat().st_size / 1024.0) if awq_scales else 0.0
        print(f"[Stage 2] Distilled {len(layer_metrics)} layers in {t_stage2:.2f}s")
        print(f"[Stage 3] Saved adapter to {out_path} ({size_kb:.1f} KB adapter + {awq_kb:.1f} KB AWQ scales)")
        print(f"  Attn NMSE        : {base_nmse_avg:.4f} -> {opt_nmse_avg:.4f} (-{nmse_reduction_pct:.1f}%)")
        print(f"  Attn Cosine Sim  : {base_cos_avg:.4f} -> {opt_cos_avg:.4f}")
        print(f"  Top-8 Mass Recall: {base_rec_avg*100:.1f}% -> {opt_rec_avg*100:.1f}%")
        print(f"  Total Time       : {t_all:.2f}s")

    return out_path
