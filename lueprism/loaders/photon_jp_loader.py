"""Loader & Spec Inspector for `photon-jp` checkpoints (e.g., ChiTako/unofficial-photon-repro-ja-*).

Loads `model_config.json`, `model.safetensors`, and `tokenizer.json` directly
into structured level specs ready for LuePrism's multi-level Native backend.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import torch
from safetensors import safe_open


@dataclass
class PhotonJPLevelSpec:
    level_idx: int
    chunk_size: int
    converter_width: int
    converter_kernel: int
    encoder_kind: str  # "gqa" or "mla"
    encoder_layers: int
    encoder_moe: bool
    decoder_kind: str
    decoder_layers: int
    decoder_moe: bool


@dataclass
class PhotonJPCheckpoint:
    model_dir: Path
    vocab_size: int
    d_token: int
    max_seq_len: int
    total_compression: int
    levels: List[PhotonJPLevelSpec]
    raw_config: Dict[str, Any]
    weights: Dict[str, torch.Tensor]

    def summary(self) -> str:
        lines = [
            f"=== LuePrism Loaded PhotonJP Checkpoint: {self.model_dir.name} ===",
            f"Vocab: {self.vocab_size:,} | d_token: {self.d_token} | max_seq_len: {self.max_seq_len}",
            f"Hierarchy: L={len(self.levels)} | Total top-level compression: 1/{self.total_compression}",
            f"Loaded tensors: {len(self.weights)} ({sum(t.numel() for t in self.weights.values()) / 1e6:.1f}M params)",
        ]
        for lv in self.levels:
            lines.append(
                f"  Level {lv.level_idx}: chunk={lv.chunk_size} | "
                f"Enc({lv.encoder_kind.upper()}, {lv.encoder_layers}L, MoE={lv.encoder_moe}) | "
                f"Dec({lv.decoder_kind.upper()}, {lv.decoder_layers}L, MoE={lv.decoder_moe})"
            )
        return "\n".join(lines)


def load_photon_jp_checkpoint(
    model_dir: str | Path,
    device: str = "cpu",
    load_weights: bool = True,
) -> PhotonJPCheckpoint:
    """Load a `photon-jp` safetensors checkpoint directory."""
    root = Path(model_dir)
    cfg_path = root / "model_config.json"
    st_path = root / "model.safetensors"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing model_config.json in {root}")
    if not st_path.exists():
        raise FileNotFoundError(f"Missing model.safetensors in {root}")

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    levels: List[PhotonJPLevelSpec] = []
    total_comp = 1
    for i, lv in enumerate(raw_cfg["levels"]):
        c = int(lv["chunk_size"])
        total_comp *= c
        enc = lv["encoder"]
        dec = lv["decoder"]
        levels.append(
            PhotonJPLevelSpec(
                level_idx=i,
                chunk_size=c,
                converter_width=int(lv["converter_width"]),
                converter_kernel=int(lv["converter_kernel"]),
                encoder_kind=str(enc["attention"]["kind"]),
                encoder_layers=int(enc["n_layers"]),
                encoder_moe=bool(enc["moe"]["enabled"]),
                decoder_kind=str(dec["attention"]["kind"]),
                decoder_layers=int(dec["n_layers"]),
                decoder_moe=bool(dec["moe"]["enabled"]),
            )
        )

    weights: Dict[str, torch.Tensor] = {}
    if load_weights:
        with safe_open(str(st_path), framework="pt", device=device) as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k)

    return PhotonJPCheckpoint(
        model_dir=root,
        vocab_size=int(raw_cfg["vocab_size"]),
        d_token=int(raw_cfg["d_token"]),
        max_seq_len=int(raw_cfg["max_seq_len"]),
        total_compression=total_comp,
        levels=levels,
        raw_config=raw_cfg,
        weights=weights,
    )
