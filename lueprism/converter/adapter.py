"""Lightweight learned PHOTON KV-Compression & Value-Routing Adapter.

A `PhotonKVAdapter` attaches to `LuePrismPluginCache` with <1 MB total footprint
and near-zero runtime latency, replacing naive fixed-slot chunk pooling with:
  1. Per-layer, per-KV-head learned importance weighting over each C-token chunk
     (trained to match exact full-KV attention outputs using real post-RoPE queries).
  2. Per-layer learned feature gating for RoPE-free centered Value Routing
     (trained to rank chunks by true attention mass for Top-K restoration).
  3. Per-layer calibrated sensitivity & recommended Top-K budget.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class PhotonAdapterConfig:
    model_id: str
    num_layers: int
    n_kv_heads: int
    head_dim: int
    chunk_size: int = 16
    layer_indices: Optional[List[int]] = None
    per_layer_top_k: Optional[Dict[int, int]] = None
    metrics: Optional[Dict[str, float]] = None

    def to_dict(self) -> dict:
        return {
            "format": "lueprism_photon_adapter_v1",
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "chunk_size": self.chunk_size,
            "layer_indices": self.layer_indices or list(range(self.num_layers)),
            "per_layer_top_k": {str(k): int(v) for k, v in (self.per_layer_top_k or {}).items()},
            "metrics": self.metrics or {},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PhotonAdapterConfig":
        raw_topk = data.get("per_layer_top_k") or {}
        return cls(
            model_id=str(data["model_id"]),
            num_layers=int(data["num_layers"]),
            n_kv_heads=int(data["n_kv_heads"]),
            head_dim=int(data["head_dim"]),
            chunk_size=int(data.get("chunk_size", 16)),
            layer_indices=[int(x) for x in data.get("layer_indices", list(range(int(data["num_layers"]))))],
            per_layer_top_k={int(k): int(v) for k, v in raw_topk.items()},
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
        )


class PhotonLayerAdapter(nn.Module):
    """Per-layer lightweight PHOTON chunk selector + routing weighter.

    Uses Straight-Through Top-1 paired `(K, V)` selection so compressed keys
    ALWAYS remain authentic post-RoPE tokens (zero phase corruption, zero norm
    mismatch against `k_recent`), while learning *which* token in each C-token
    chunk carries the highest attention salience + optimizing Value Routing.

    Parameters per layer:
      - score_w      : [n_kv_heads, head_dim]   (key-content salience scorer)
      - score_v_w    : [n_kv_heads, head_dim]   (value-content salience scorer)
      - pos_bias     : [n_kv_heads, chunk_size] (positional prior inside chunk)
      - route_w      : [n_kv_heads, head_dim]   (feature weights for Value Routing)
    """

    def __init__(self, n_kv_heads: int, head_dim: int, chunk_size: int = 16) -> None:
        super().__init__()
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size

        self.score_w = nn.Parameter(torch.zeros(n_kv_heads, head_dim))
        self.score_v_w = nn.Parameter(torch.zeros(n_kv_heads, head_dim))
        # Initialize pos_bias with a slight peak at chunk center (exact midpoint baseline at step 0)
        init_pos = torch.zeros(n_kv_heads, chunk_size)
        init_pos[:, chunk_size // 2] = 0.25
        self.pos_bias = nn.Parameter(init_pos)
        # Parameterize route_w around 0.0 -> exp(route_log_w) = 1.0 at init
        self.route_log_w = nn.Parameter(torch.zeros(n_kv_heads, head_dim))
        # Reform #2: Per-KV-head long-range retrieval specialization weights (calibrated during convert)
        self.register_buffer("head_retrieval_weights", torch.ones(n_kv_heads, dtype=torch.float32))

    def compress_and_signature(
        self,
        k_chunks: torch.Tensor,
        v_chunks: torch.Tensor,
        hard: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compress `[B, H_kv, N_c, C, D]` -> `(k_comp, v_comp, signature)` of `[B, H_kv, N_c, D]`."""
        in_dtype = k_chunks.dtype
        kf = k_chunks.float()
        vf = v_chunks.float()

        # Salience logits per token inside each chunk: [B, H_kv, N_c, C]
        sw = self.score_w.float().view(1, self.n_kv_heads, 1, 1, self.head_dim)
        svw = self.score_v_w.float().view(1, self.n_kv_heads, 1, 1, self.head_dim)
        pb = self.pos_bias.float().view(1, self.n_kv_heads, 1, self.chunk_size)

        scale = self.head_dim ** -0.5
        logits = ((kf * sw).sum(dim=-1) + (vf * svw).sum(dim=-1)) * scale + pb

        use_hard = (not self.training) if hard is None else hard
        if use_hard:
            # Fast zero-RoPE-distortion paired gather at inference
            best_idx = logits.argmax(dim=-1)  # [B, H_kv, N_c]
            gather_idx = best_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, self.head_dim)
            k_comp = torch.gather(k_chunks, dim=3, index=gather_idx).squeeze(3)
            v_comp = torch.gather(v_chunks, dim=3, index=gather_idx).squeeze(3)
        else:
            # Straight-Through Estimator during distillation: forward is exact Top-1 RoPE token,
            # backward flows smoothly through softmax(logits).
            w_soft = F.softmax(logits * 2.0, dim=-1)
            best_idx = logits.argmax(dim=-1)
            w_hard = F.one_hot(best_idx, num_classes=self.chunk_size).to(w_soft.dtype)
            w_st = w_hard - w_soft.detach() + w_soft
            w_exp = w_st.unsqueeze(-1)
            k_comp = (kf * w_exp).sum(dim=3).to(in_dtype)
            v_comp = (vf * w_exp).sum(dim=3).to(in_dtype)

        # Raw (optionally gated) Value-mean signature for Cross-Chunk Centered Value Routing
        rw = torch.exp(self.route_log_w.float().clamp(-0.35, 0.35)).view(1, self.n_kv_heads, 1, self.head_dim)
        sig = (vf.mean(dim=3) * rw).to(in_dtype)

        return k_comp, v_comp, sig

    def encode_query_value(self, q_val: torch.Tensor) -> torch.Tensor:
        """Apply matching learned feature gating to query Value `[B, H_kv, D]`."""
        rw = torch.exp(self.route_log_w.float().clamp(-0.35, 0.35)).view(1, self.n_kv_heads, self.head_dim)
        return q_val.float() * rw


class PhotonKVAdapter(nn.Module):
    """Collection of per-layer `PhotonLayerAdapter` modules with safetensors I/O."""

    def __init__(self, config: PhotonAdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.layer_indices = list(config.layer_indices or range(config.num_layers))
        self.layers = nn.ModuleDict(
            {
                str(idx): PhotonLayerAdapter(
                    n_kv_heads=config.n_kv_heads,
                    head_dim=config.head_dim,
                    chunk_size=config.chunk_size,
                )
                for idx in self.layer_indices
            }
        )

    def get_layer(self, layer_idx: int) -> Optional[PhotonLayerAdapter]:
        key = str(layer_idx)
        return self.layers[key] if key in self.layers else None  # type: ignore[return-value]

    def recommended_top_k(self, layer_idx: int, default_top_k: int) -> int:
        if self.config.per_layer_top_k and layer_idx in self.config.per_layer_top_k:
            return int(self.config.per_layer_top_k[layer_idx])
        return default_top_k

    def save_pretrained(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "photon_config.json"
        w_path = out / "photon_adapter.safetensors"

        cfg_path.write_text(json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        tensors = {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, str(w_path))
        return out

    @classmethod
    def from_pretrained(cls, adapter_dir: str | Path, device: str | torch.device = "cuda") -> "PhotonKVAdapter":
        root = Path(adapter_dir)
        cfg_path = root / "photon_config.json"
        w_path = root / "photon_adapter.safetensors"
        if not cfg_path.exists() or not w_path.exists():
            raise FileNotFoundError(f"Missing photon_config.json or photon_adapter.safetensors in {root}")
        cfg = PhotonAdapterConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        adapter = cls(cfg)
        state = load_file(str(w_path), device="cpu")
        adapter.load_state_dict(state, strict=False)
        adapter.to(device=device)
        adapter.eval()
        return adapter

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
