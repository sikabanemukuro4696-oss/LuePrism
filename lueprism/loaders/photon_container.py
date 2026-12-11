"""Parser & Extractor for `.photon` v1 container files (PHOTON Rebuilt / Shino Engine format).

Spec (`PHOTON-FORMAT.md`):
  [0..8]       : b"PHOTON1\\n"
  [8..16]      : little-endian uint64 metadata length N
  [16..16+N]   : UTF-8 JSON metadata (entries: base.gguf, hierarchy.gguf + runtime manifest)
  [aligned 4K] : Data region containing byte-exact `base.gguf` and `hierarchy.gguf`
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

MAGIC = b"PHOTON1\n"
ALIGN = 4096


@dataclass
class PhotonContainerEntry:
    name: str
    offset: int
    size: int
    sha256: str


@dataclass
class PhotonContainerInfo:
    path: Path
    data_start: int
    metadata: Dict[str, Any]
    entries: List[PhotonContainerEntry]

    def summary(self) -> str:
        lines = [
            f"=== LuePrism `.photon` v1 Container: {self.path.name} ===",
            f"Format: {self.metadata.get('format')} v{self.metadata.get('version')} | Data offset: {self.data_start}",
        ]
        for e in self.entries:
            lines.append(f"  - {e.name}: {e.size / (1024**2):.2f} MB (offset={e.offset}, sha256={e.sha256[:12]}...)")
        return "\n".join(lines)


def inspect_photon_container(path: str | Path) -> PhotonContainerInfo:
    """Read header and JSON metadata from a `.photon` v1 file without copying payloads."""
    p = Path(path)
    with p.open("rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid .photon magic: {magic!r} (expected {MAGIC!r})")
        (meta_len,) = struct.unpack("<Q", f.read(8))
        if not (1 <= meta_len <= 131072):
            raise ValueError(f"Invalid metadata length: {meta_len}")
        meta = json.loads(f.read(meta_len).decode("utf-8"))

    raw_end = 16 + meta_len
    data_start = ((raw_end + ALIGN - 1) // ALIGN) * ALIGN
    entries = [
        PhotonContainerEntry(
            name=e["name"],
            offset=int(e["offset"]),
            size=int(e["size"]),
            sha256=str(e["sha256"]),
        )
        for e in meta.get("entries", [])
    ]
    return PhotonContainerInfo(path=p, data_start=data_start, metadata=meta, entries=entries)


def extract_photon_container(
    path: str | Path, out_dir: str | Path, verify_sha256: bool = True
) -> Dict[str, Path]:
    """Extract `base.gguf` and `hierarchy.gguf` from a `.photon` container."""
    info = inspect_photon_container(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    extracted: Dict[str, Path] = {}

    with info.path.open("rb") as src:
        for entry in info.entries:
            dst_path = out / entry.name
            src.seek(info.data_start + entry.offset)
            h = hashlib.sha256() if verify_sha256 else None
            remaining = entry.size
            with dst_path.open("wb") as dst:
                while remaining > 0:
                    chunk = src.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF while reading {entry.name}")
                    dst.write(chunk)
                    if h is not None:
                        h.update(chunk)
                    remaining -= len(chunk)
            if h is not None and h.hexdigest() != entry.sha256:
                raise ValueError(f"SHA-256 mismatch for {entry.name}")
            extracted[entry.name] = dst_path

    return extracted
