"""Persistent 6-Tier PHOTON KV Memory Snapshots (`.lueprism_mem` v2 safetensors+INT8) & Cross-Document Fusion.

Saves and restores a full `LuePrismPluginCache` (Sink + L0_PIN + L4 + L3 + L2 +
Signatures + Pinned INT8 CPU raw chunks) to/from NVMe SSD using zero-pickle `safetensors`
with symmetric INT8 compression (~2x-4x smaller & faster mmap reload than pickle!),
while staying 100% backward-compatible with legacy v1 pickle `.lueprism_mem` files.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file

from lueprism.backends.hf_plugin_cache import LuePrismCacheLayer, LuePrismPluginCache

_GPU_ATTRS = (
    "k_sink", "v_sink",
    "k_pinned", "v_pinned",
    "k_l4", "v_l4",
    "k_l3", "v_l3",
    "k_comp", "v_comp",
    "k_recent", "v_recent",
    "signatures", "k_lf_signatures",
)
# Keep sink & L0_PIN lossless BF16; compress bulk tiers & signatures to INT8 (2x smaller on SSD!)
_LOSSLESS_ATTRS = {"k_sink", "v_sink", "k_pinned", "v_pinned"}


def _quant_int8(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    tf = t.detach().float()
    scale = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = (tf / scale).round().clamp(-127, 127).to(torch.int8)
    return q.cpu().contiguous(), scale.to(torch.float16).cpu().contiguous()


def _dequant_int8(q: torch.Tensor, scale: torch.Tensor, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (q.to(device=device, dtype=torch.float16) * scale.to(device=device, dtype=torch.float16)).to(dtype)


def save_memory_snapshot(
    cache: LuePrismPluginCache,
    path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
    compact_int8: bool = True,
) -> Tuple[Path, float]:
    """Serialize all 6-tier GPU KV + INT8 CPU chunks into a compact `.lueprism_mem` (safetensors v2)."""
    t0 = time.perf_counter()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: Dict[str, torch.Tensor] = {}
    layer_meta: List[Dict[str, Any]] = []

    for idx, layer in enumerate(cache.layers):
        if not isinstance(layer, LuePrismCacheLayer) or not layer.is_initialized:
            layer_meta.append({"index": idx, "type": "other"})
            continue
        layer._ensure_signatures()
        present: List[str] = []
        q_attrs: List[str] = []

        for attr in _GPU_ATTRS:
            val = getattr(layer, attr, None)
            if val is None or val.numel() == 0:
                continue
            present.append(attr)
            if compact_int8 and attr not in _LOSSLESS_ATTRS:
                q, s = _quant_int8(val)
                tensors[f"L{idx}.{attr}.q"] = q
                tensors[f"L{idx}.{attr}.s"] = s
                q_attrs.append(attr)
            else:
                tensors[f"L{idx}.{attr}"] = val.detach().cpu().contiguous()

        has_cpu = False
        has_cpu_scale = False
        if layer.cpu_k_list:
            has_cpu = True
            tensors[f"L{idx}.cpu_kq"] = torch.stack([p[0] for p in layer.cpu_k_list], dim=2).contiguous()
            tensors[f"L{idx}.cpu_vq"] = torch.stack([p[0] for p in layer.cpu_v_list], dim=2).contiguous()
            if layer.cpu_k_list[0][1] is not None:
                has_cpu_scale = True
                tensors[f"L{idx}.cpu_ks"] = torch.stack([p[1] for p in layer.cpu_k_list], dim=2).contiguous()
                tensors[f"L{idx}.cpu_vs"] = torch.stack([p[1] for p in layer.cpu_v_list], dim=2).contiguous()

        layer_meta.append(
            {
                "index": idx,
                "type": "lueprism",
                "seen_tokens": int(layer.seen_tokens),
                "present": present,
                "q_attrs": q_attrs,
                "has_cpu": has_cpu,
                "has_cpu_scale": has_cpu_scale,
            }
        )

    header = {
        "format": "lueprism_mem_v2_st",
        "num_layers": len(cache.layers),
        "seen_tokens": cache.get_seen_tokens(),
        "metadata": metadata or {},
        "layers": layer_meta,
    }
    if not tensors:
        tensors["_empty"] = torch.zeros(1, dtype=torch.int8)
    save_file(tensors, str(out_path), metadata={"header": json.dumps(header, ensure_ascii=False)})
    return out_path, time.perf_counter() - t0


def _read_snapshot_v2_or_v1(path: str | Path) -> Tuple[Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
    """Read either v2 safetensors or legacy v1 torch pickle snapshot."""
    from safetensors import safe_open

    p_str = str(path)
    try:
        with safe_open(p_str, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "header" in meta:
                header = json.loads(meta["header"])
                tensors = {k: f.get_tensor(k) for k in f.keys()}
                return header, tensors
    except Exception:
        pass
    # Fallback to legacy v1 pickle
    payload = torch.load(p_str, map_location="cpu", weights_only=False)
    return payload, None


def _extract_attr(
    ld: Dict[str, Any],
    tensors: Optional[Dict[str, torch.Tensor]],
    idx: int,
    attr: str,
    dev: torch.device,
) -> Optional[torch.Tensor]:
    if tensors is None:
        t = ld.get(attr)
        return t.to(dev) if t is not None else None
    if attr not in ld.get("present", []):
        return None
    if attr in ld.get("q_attrs", []):
        return _dequant_int8(tensors[f"L{idx}.{attr}.q"], tensors[f"L{idx}.{attr}.s"], device=dev)
    return tensors[f"L{idx}.{attr}"].to(dev)


def load_memory_snapshot(
    path: str | Path,
    cache: LuePrismPluginCache,
    device: str | torch.device = "cuda",
) -> Tuple[Dict[str, Any], float]:
    """Load a `.lueprism_mem` (v2 safetensors or v1) snapshot directly into `cache` (0 ms prefill!)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    header, tensors = _read_snapshot_v2_or_v1(path)

    for ld in header["layers"]:
        idx = ld["index"]
        if ld["type"] != "lueprism" or idx >= len(cache.layers):
            continue
        layer = cache.layers[idx]
        if not isinstance(layer, LuePrismCacheLayer):
            continue
        layer.reset()
        layer.seen_tokens = int(ld["seen_tokens"])
        for attr in _GPU_ATTRS:
            t = _extract_attr(ld, tensors, idx, attr, dev)
            if t is not None:
                setattr(layer, attr, t)
        if layer.signatures is not None:
            layer._sig_chunks = [layer.signatures]
        if layer.k_lf_signatures is not None:
            layer._k_lf_chunks = [layer.k_lf_signatures]

        if tensors is None:
            if ld.get("cpu_kq") is not None:
                kq, ks, vq, vs = ld["cpu_kq"], ld["cpu_ks"], ld["cpu_vq"], ld["cpu_vs"]
                for ci in range(kq.shape[2]):
                    layer.cpu_k_list.append((kq[:, :, ci, :, :], ks[:, :, ci, :, :] if ks is not None else None))
                    layer.cpu_v_list.append((vq[:, :, ci, :, :], vs[:, :, ci, :, :] if vs is not None else None))
        elif ld.get("has_cpu"):
            kq = tensors[f"L{idx}.cpu_kq"]
            vq = tensors[f"L{idx}.cpu_vq"]
            ks = tensors.get(f"L{idx}.cpu_ks") if ld.get("has_cpu_scale") else None
            vs = tensors.get(f"L{idx}.cpu_vs") if ld.get("has_cpu_scale") else None
            for ci in range(kq.shape[2]):
                layer.cpu_k_list.append((kq[:, :, ci, :, :], ks[:, :, ci, :, :] if ks is not None else None))
                layer.cpu_v_list.append((vq[:, :, ci, :, :], vs[:, :, ci, :, :] if vs is not None else None))

        if layer.k_sink is not None:
            layer.dtype = layer.k_sink.dtype
            layer.device = dev
            layer.is_initialized = True
        layer._rebuild_active_view()

    return header.get("metadata", {}), time.perf_counter() - t0


def fuse_memory_snapshots(
    paths: List[str | Path],
    cache: LuePrismPluginCache,
    device: str | torch.device = "cuda",
) -> Tuple[int, float]:
    """Mount & fuse multiple pre-computed `.lueprism_mem` document snapshots into ONE session!"""
    t0 = time.perf_counter()
    dev = torch.device(device)
    loaded = [_read_snapshot_v2_or_v1(p) for p in paths]
    total_seen = sum(int(h["seen_tokens"]) for h, _ in loaded)

    def _cat_opt(tlist: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
        valid = [t for t in tlist if t is not None and t.shape[2] > 0]
        return torch.cat(valid, dim=2) if valid else None

    for idx, layer in enumerate(cache.layers):
        if not isinstance(layer, LuePrismCacheLayer):
            continue
        layer.reset()
        items = [
            (h["layers"][idx], tens)
            for h, tens in loaded
            if idx < len(h["layers"]) and h["layers"][idx]["type"] == "lueprism"
        ]
        if not items:
            continue

        ld0, t0_dict = items[0]
        ld_last, t_last_dict = items[-1]
        layer.k_sink = _extract_attr(ld0, t0_dict, idx, "k_sink", dev)
        layer.v_sink = _extract_attr(ld0, t0_dict, idx, "v_sink", dev)

        for attr in ("k_pinned", "v_pinned", "k_l4", "v_l4", "k_l3", "v_l3", "k_comp", "v_comp", "signatures", "k_lf_signatures"):
            setattr(layer, attr, _cat_opt([_extract_attr(ld, tens, idx, attr, dev) for ld, tens in items]))

        layer.k_recent = _extract_attr(ld_last, t_last_dict, idx, "k_recent", dev)
        layer.v_recent = _extract_attr(ld_last, t_last_dict, idx, "v_recent", dev)
        if layer.signatures is not None:
            layer._sig_chunks = [layer.signatures]
        if layer.k_lf_signatures is not None:
            layer._k_lf_chunks = [layer.k_lf_signatures]

        for ld, tens in items:
            if tens is None:
                if ld.get("cpu_kq") is not None:
                    kq, ks, vq, vs = ld["cpu_kq"], ld["cpu_ks"], ld["cpu_vq"], ld["cpu_vs"]
                    for ci in range(kq.shape[2]):
                        layer.cpu_k_list.append((kq[:, :, ci, :, :], ks[:, :, ci, :, :] if ks is not None else None))
                        layer.cpu_v_list.append((vq[:, :, ci, :, :], vs[:, :, ci, :, :] if vs is not None else None))
            elif ld.get("has_cpu"):
                kq = tens[f"L{idx}.cpu_kq"]
                vq = tens[f"L{idx}.cpu_vq"]
                ks = tens.get(f"L{idx}.cpu_ks") if ld.get("has_cpu_scale") else None
                vs = tens.get(f"L{idx}.cpu_vs") if ld.get("has_cpu_scale") else None
                for ci in range(kq.shape[2]):
                    layer.cpu_k_list.append((kq[:, :, ci, :, :], ks[:, :, ci, :, :] if ks is not None else None))
                    layer.cpu_v_list.append((vq[:, :, ci, :, :], vs[:, :, ci, :, :] if vs is not None else None))

        layer.seen_tokens = total_seen
        if layer.k_sink is not None:
            layer.dtype = layer.k_sink.dtype
            layer.device = dev
            layer.is_initialized = True
        layer._rebuild_active_view()

    return total_seen, time.perf_counter() - t0
