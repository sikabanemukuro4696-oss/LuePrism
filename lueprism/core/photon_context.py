"""PHOTON-Native Context Architecture (`PhotonContextBuilder`).

Organizes prompts specifically to exploit PHOTON's 16-token hierarchical KV layout,
Radix-Tree prefix sharing, L0_PIN lossless memory, and Multi-Query / 2-Hop Value Routing:
  1. Static-Prefix / Dynamic-Suffix Split: Byte-identical static prefix at front for
     100% Radix-Tree hit, volatile query/reasoning at tail in uncompressed `recent_window`.
  2. 16-Token Chunk-Aligned High-Contrast Framing: Wraps critical records in `<FACT>`
     delimiters aligned to `chunk_size=16` boundaries so no identifier splits across chunks.
  3. Zero-LLM-Cost Pointer-Only Table of Contents (`<CONTEXT_INDEX>`): Extracts structural
     headers (not answers) in <1 ms on CPU and places them before the question to guide
     Multi-Query + 2-Hop Routing directly to the exact chunks.
  4. L0_PIN Span Export: Returns exact `(start_tok, end_tok)` spans for `cache.set_pin_ranges()`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch


_HEADER_RE = re.compile(r"\[([A-Za-z0-9 _\-/#:.]{2,48})\]")


def extract_pointer_toc(segments: List[Tuple[str, bool]], max_entries: int = 16) -> str:
    """Extract a compact Pointer-Only Table of Contents (headers only, no values/answers)."""
    headers: List[str] = []
    seen: set[str] = set()
    for text, is_crit in segments:
        if not is_crit:
            continue
        m = _HEADER_RE.search(text)
        if m:
            hdr = m.group(1).strip()
        else:
            hdr = text.strip().split(":")[0][:32]
        if hdr and hdr not in seen:
            seen.add(hdr)
            headers.append(hdr)
            if len(headers) >= max_entries:
                break
    if not headers:
        return ""
    return "<CONTEXT_INDEX> Sections present: " + " | ".join(headers) + " </CONTEXT_INDEX>\n"


@dataclass
class PackedPhotonContext:
    input_ids: torch.Tensor
    prefix_token_count: int
    aligned_record_spans: List[Tuple[int, int]]  # (start_tok, end_tok) of each aligned fact/doc


class PhotonContextBuilder:
    """Packs system prompt + background corpus + critical records + query for PHOTON."""

    def __init__(self, tokenizer, chunk_size: int = 16, sink_tokens: int = 16) -> None:
        self.tok = tokenizer
        self.chunk_size = chunk_size
        self.sink_tokens = sink_tokens
        nl_ids = self.tok.encode("\n", add_special_tokens=False)
        self.pad_id = nl_ids[0] if nl_ids else (self.tok.eos_token_id or 0)

    def _encode(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def _pad_to_boundary(self, ids: List[int]) -> List[int]:
        rem = len(ids) % self.chunk_size
        if rem != 0:
            ids.extend([self.pad_id] * (self.chunk_size - rem))
        return ids

    def build(
        self,
        system_prompt: str,
        segments: List[Tuple[str, bool]],  # list of (text, is_critical_record)
        question: str,
        high_contrast_framing: bool = True,
        pointer_toc: bool = True,
        entity_anchor_cue: bool = True,
        device: str | torch.device = "cuda",
    ) -> PackedPhotonContext:
        """Build a 16-token chunk-aligned token sequence optimized for PHOTON routing & L0_PIN."""
        ids: List[int] = []
        if system_prompt:
            ids.extend(self._encode(system_prompt))
        while len(ids) < self.sink_tokens:
            ids.append(self.pad_id)
        self._pad_to_boundary(ids)

        spans: List[Tuple[int, int]] = []
        fact_idx = 0
        for text, is_critical in segments:
            if is_critical:
                fact_idx += 1
                self._pad_to_boundary(ids)
                s0 = len(ids)
                framed = f"<FACT id=\"{fact_idx}\"> {text.strip()} </FACT>" if high_contrast_framing else text
                ids.extend(self._encode(framed))
                self._pad_to_boundary(ids)
                spans.append((s0, len(ids)))
            else:
                ids.extend(self._encode(text))

        # Align end of static prefix to 16-token boundary for 100% Radix-Tree reuse
        self._pad_to_boundary(ids)
        prefix_len = len(ids)

        # Dynamic suffix (lands inside uncompressed `recent_window=256`)
        suffix_parts: List[str] = []
        if pointer_toc:
            toc = extract_pointer_toc(segments)
            if toc:
                suffix_parts.append(toc)
        q_str = question
        if entity_anchor_cue and "Answer:" in q_str:
            q_str = q_str.replace(
                "Answer:",
                "Verify exact spelling from the matching <FACT> records and answer concisely.\nAnswer:",
            )
        suffix_parts.append(q_str)
        ids.extend(self._encode("".join(suffix_parts)))

        t_ids = torch.tensor([ids], dtype=torch.long, device=device)
        return PackedPhotonContext(
            input_ids=t_ids,
            prefix_token_count=prefix_len,
            aligned_record_spans=spans,
        )


# ---------------------------------------------------------------------------
# 4-Channel Tiered Context Envelope & Session Delta / Keyed Slot Patching
# ---------------------------------------------------------------------------

VALID_CHANNELS = ("pinned", "knowledge", "archive", "turn")


@dataclass
class ContextItem:
    """One typed context unit sent over the PHOTON-native ingestion protocol."""

    channel: str  # "pinned" (L0_PIN) | "knowledge" (L2_RADIX) | "archive" (L3_COLD) | "turn" (RECENT)
    text: str
    slot_key: Optional[str] = None  # If set, new writes with same slot_key overwrite in-place!
    anchors: Tuple[str, ...] = ()


@dataclass
class CompiledEnvelope:
    """Compiled 4-channel envelope ready for `LuePrismPluginCache` or Native PHOTON."""

    input_ids: torch.Tensor
    text_rendered: str
    pin_spans: List[Tuple[int, int]]
    prefix_token_count: int
    channel_counts: dict[str, int]
    overwritten_keys: List[str]


class PhotonContextEnvelope:
    """4-Channel Tiered Context Ingestion container with Keyed Slot Patching.

    Channels:
      - `pinned`    -> L0_PIN (100% lossless GPU, never evicted/compressed)
      - `knowledge` -> L2_RADIX (16t chunk-aligned, Radix-Tree shared prefix)
      - `archive`   -> L3_COLD (background corpus, aggressively compressed 1/16 -> 1/64)
      - `turn`      -> RECENT (uncompressed active query/reasoning window)

    When `slot_key` is specified (e.g. `slot_key="server_port"`), subsequent ingestions
    with the same `slot_key` overwrite the old slot in-place, eliminating stale temporal
    conflicts structurally!
    """

    def __init__(self, system_prompt: str = "") -> None:
        self.system_prompt = system_prompt
        self._items: List[ContextItem] = []
        self._key_index: dict[str, int] = {}
        self.overwritten_keys: List[str] = []

    def ingest(
        self,
        channel: str,
        text: str,
        slot_key: Optional[str] = None,
        anchors: Optional[List[str]] = None,
    ) -> None:
        ch = channel.strip().lower()
        if ch not in VALID_CHANNELS:
            raise ValueError(f"Unknown channel {channel!r}; expected one of {VALID_CHANNELS}")
        item = ContextItem(channel=ch, text=text, slot_key=slot_key, anchors=tuple(anchors or ()))
        if slot_key is not None and slot_key in self._key_index:
            idx = self._key_index[slot_key]
            self._items[idx] = item
            self.overwritten_keys.append(slot_key)
        else:
            if slot_key is not None:
                self._key_index[slot_key] = len(self._items)
            self._items.append(item)

    def ingest_batch(self, items: List[dict]) -> None:
        for it in items:
            self.ingest(
                channel=str(it.get("channel", "knowledge")),
                text=str(it.get("text", "")),
                slot_key=it.get("slot_key"),
                anchors=it.get("anchors"),
            )

    def compile(
        self,
        tokenizer,
        chunk_size: int = 16,
        sink_tokens: int = 16,
        device: str | torch.device = "cuda",
    ) -> CompiledEnvelope:
        """Compile all 4 channels into a single 16t-aligned token sequence + exact `L0_PIN` spans.

        Layout (maximizing Radix-Tree hit & L0_PIN fidelity):
          [Sink / System] -> [Archive (L3_COLD)] -> [Knowledge (L2_RADIX, 16t aligned)]
          -> [Pinned (L0_PIN, 16t aligned + lossless spans)] -> [Turn (RECENT)]
        """
        def _enc(s: str) -> List[int]:
            try:
                out = tokenizer.encode(s, add_special_tokens=False)
            except TypeError:
                out = tokenizer.encode(s)
            return list(out.ids) if hasattr(out, "ids") else list(out)

        nl_ids = _enc("\n")
        pad_id = nl_ids[0] if nl_ids else (getattr(tokenizer, "eos_token_id", None) or 0)

        def _pad(buf: List[int]) -> None:
            rem = len(buf) % chunk_size
            if rem != 0:
                buf.extend([pad_id] * (chunk_size - rem))

        by_ch: dict[str, List[ContextItem]] = {c: [] for c in VALID_CHANNELS}
        for it in self._items:
            by_ch[it.channel].append(it)

        ids: List[int] = []
        rendered_parts: List[str] = []

        # 0) System prompt (Sink)
        if self.system_prompt:
            ids.extend(_enc(self.system_prompt))
            rendered_parts.append(self.system_prompt)
        while len(ids) < sink_tokens:
            ids.append(pad_id)
        _pad(ids)

        # 1) Archive (L3_COLD background corpus — first so it folds cleanly into L3)
        for it in by_ch["archive"]:
            ids.extend(_enc(it.text + "\n"))
            rendered_parts.append(it.text)
        _pad(ids)

        # 2) Knowledge (L2_RADIX — 16t aligned per document/record)
        for it in by_ch["knowledge"]:
            _pad(ids)
            hdr = f"[{it.slot_key}] " if it.slot_key else ""
            txt = f"{hdr}{it.text.strip()}\n"
            ids.extend(_enc(txt))
            rendered_parts.append(txt)
            _pad(ids)

        # 3) Pinned (L0_PIN — 16t aligned + exact lossless GPU pin spans!)
        pin_spans: List[Tuple[int, int]] = []
        for idx_p, it in enumerate(by_ch["pinned"], start=1):
            _pad(ids)
            s0 = len(ids)
            tag = f' key="{it.slot_key}"' if it.slot_key else f' id="{idx_p}"'
            framed = f"<PIN{tag}> {it.text.strip()} </PIN>\n"
            ids.extend(_enc(framed))
            _pad(ids)
            pin_spans.append((s0, len(ids)))
            rendered_parts.append(framed)

        _pad(ids)
        prefix_len = len(ids)

        # 4) Turn (RECENT uncompressed query + optional anchor hints)
        anchor_list: List[str] = []
        for it in self._items:
            anchor_list.extend(it.anchors)
        if anchor_list:
            hint = "<ANCHORS> " + " | ".join(dict.fromkeys(anchor_list)) + " </ANCHORS>\n"
            ids.extend(_enc(hint))
            rendered_parts.append(hint)

        for it in by_ch["turn"]:
            ids.extend(_enc(it.text))
            rendered_parts.append(it.text)

        return CompiledEnvelope(
            input_ids=torch.tensor([ids], dtype=torch.long, device=device),
            text_rendered="\n".join(rendered_parts),
            pin_spans=pin_spans,
            prefix_token_count=prefix_len,
            channel_counts={c: len(v) for c, v in by_ch.items()},
            overwritten_keys=list(self.overwritten_keys),
        )


class PhotonSessionStore:
    """In-memory multi-session store for incremental 4-channel delta & key-patch ingestion."""

    def __init__(self) -> None:
        self._sessions: dict[str, PhotonContextEnvelope] = {}

    def get_or_create(self, session_id: str, system_prompt: str = "") -> PhotonContextEnvelope:
        env = self._sessions.get(session_id)
        if env is None:
            env = PhotonContextEnvelope(system_prompt=system_prompt)
            self._sessions[session_id] = env
        elif system_prompt and not env.system_prompt:
            env.system_prompt = system_prompt
        return env

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> List[str]:
        return list(self._sessions.keys())
