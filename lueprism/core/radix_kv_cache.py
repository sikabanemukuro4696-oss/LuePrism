"""Reform #4: Hierarchical Radix-Tree Shared-Prefix KV Cache.

Shares compressed L=2 GPU KV (`1/16`), low-frequency Key signatures, and pinned
INT8 CPU raw chunks across multi-turn conversations and parallel agent requests
keyed by content-addressed 16-token chunk hashes.

Enables ~0 ms prefill for shared system prompts, codebases, and RAG documents!
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from lueprism.backends.hf_plugin_cache import LuePrismCacheLayer, LuePrismPluginCache


@dataclass
class RadixChunkNode:
    chunk_hash: bytes
    chunk_tokens: Tuple[int, ...]
    # Per full-attention layer index -> (k_comp, v_comp, sig, k_lf_sig, cpu_k_pair, cpu_v_pair)
    layer_payload: Dict[
        int,
        Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]],
            Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]],
        ],
    ]
    children: Dict[bytes, "RadixChunkNode"] = field(default_factory=dict)
    last_access: float = field(default_factory=time.monotonic)


class HierarchicalRadixKVCache:
    """Content-addressed 16-token chunk Radix Tree for `LuePrismPluginCache`."""

    def __init__(self, chunk_size: int = 16, sink_tokens: int = 16, max_nodes: int = 4096) -> None:
        self.chunk_size = chunk_size
        self.sink_tokens = sink_tokens
        self.max_nodes = max_nodes
        # Sink cache keyed by hash of first `sink_tokens`
        self._sink_store: Dict[bytes, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
        # Root children keyed by first chunk hash after sink
        self._roots: Dict[bytes, RadixChunkNode] = {}
        self._node_count = 0

    @staticmethod
    def _hash_tokens(parent_hash: bytes, toks: Tuple[int, ...]) -> bytes:
        h = hashlib.blake2b(parent_hash, digest_size=16)
        h.update(bytes(str(toks), "ascii"))
        return h.digest()

    def match_prefix(
        self, token_ids: List[int]
    ) -> Tuple[int, Optional[bytes], List[RadixChunkNode]]:
        """Return `(matched_token_count, sink_hash, matched_chunk_nodes)` in O(L/C)."""
        if len(token_ids) < self.sink_tokens:
            return 0, None, []
        sink_tup = tuple(token_ids[: self.sink_tokens])
        sink_h = self._hash_tokens(b"SINK", sink_tup)
        if sink_h not in self._sink_store:
            return 0, None, []

        matched_nodes: List[RadixChunkNode] = []
        pos = self.sink_tokens
        cur_map = self._roots
        parent_h = sink_h
        now = time.monotonic()

        while pos + self.chunk_size <= len(token_ids):
            c_tup = tuple(token_ids[pos : pos + self.chunk_size])
            c_h = self._hash_tokens(parent_h, c_tup)
            node = cur_map.get(c_h)
            if node is None:
                break
            node.last_access = now
            matched_nodes.append(node)
            cur_map = node.children
            parent_h = c_h
            pos += self.chunk_size

        return pos, sink_h, matched_nodes

    def insert_from_cache(self, token_ids: List[int], cache: LuePrismPluginCache) -> int:
        """Persist sink + all compressed L=2 chunks from `cache` into the Radix Tree."""
        if len(token_ids) < self.sink_tokens:
            return 0
        sink_tup = tuple(token_ids[: self.sink_tokens])
        sink_h = self._hash_tokens(b"SINK", sink_tup)

        full_layers = [
            (idx, layer)
            for idx, layer in enumerate(cache.layers)
            if isinstance(layer, LuePrismCacheLayer) and layer.is_initialized
        ]
        if not full_layers:
            return 0

        # Store sink tensors
        if sink_h not in self._sink_store:
            sink_dict: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for idx, layer in full_layers:
                if layer.k_sink is not None and layer.v_sink is not None:
                    sink_dict[idx] = (layer.k_sink.detach().clone(), layer.v_sink.detach().clone())
            self._sink_store[sink_h] = sink_dict

        # Determine how many uncompressed-in-L2 chunks are available (skip if L3 folded)
        first_layer = full_layers[0][1]
        if first_layer.k_comp is None or first_layer.k_l3 is not None:
            return self.sink_tokens
        num_chunks = int(first_layer.k_comp.shape[2])

        cur_map = self._roots
        parent_h = sink_h
        pos = self.sink_tokens
        inserted = 0

        for ci in range(num_chunks):
            if pos + self.chunk_size > len(token_ids):
                break
            c_tup = tuple(token_ids[pos : pos + self.chunk_size])
            c_h = self._hash_tokens(parent_h, c_tup)
            node = cur_map.get(c_h)
            if node is None and self._node_count < self.max_nodes:
                payload = {}
                for idx, layer in full_layers:
                    assert layer.k_comp is not None and layer.v_comp is not None and layer.signatures is not None
                    kc = layer.k_comp[:, :, ci : ci + 1, :].detach().clone()
                    vc = layer.v_comp[:, :, ci : ci + 1, :].detach().clone()
                    sg = layer.signatures[:, :, ci : ci + 1, :].detach().clone()
                    klf = (
                        layer.k_lf_signatures[:, :, ci : ci + 1, :].detach().clone()
                        if layer.k_lf_signatures is not None
                        else None
                    )
                    ck = layer.cpu_k_list[ci] if ci < len(layer.cpu_k_list) else None
                    cv = layer.cpu_v_list[ci] if ci < len(layer.cpu_v_list) else None
                    payload[idx] = (kc, vc, sg, klf, ck, cv)
                node = RadixChunkNode(chunk_hash=c_h, chunk_tokens=c_tup, layer_payload=payload)
                cur_map[c_h] = node
                self._node_count += 1
                inserted += 1
            if node is None:
                break
            cur_map = node.children
            parent_h = c_h
            pos += self.chunk_size

        return pos

    def hydrate_cache(
        self,
        cache: LuePrismPluginCache,
        sink_hash: bytes,
        nodes: List[RadixChunkNode],
        device: str | torch.device = "cuda",
    ) -> int:
        """Hydrate a fresh `LuePrismPluginCache` from matched Radix Tree nodes (0 ms prefill!)."""
        sink_dict = self._sink_store.get(sink_hash)
        if sink_dict is None:
            return 0
        dev = torch.device(device)
        matched_tokens = self.sink_tokens + len(nodes) * self.chunk_size

        for idx, layer in enumerate(cache.layers):
            if not isinstance(layer, LuePrismCacheLayer) or idx not in sink_dict:
                continue
            ks, vs = sink_dict[idx]
            layer.k_sink = ks.to(dev)
            layer.v_sink = vs.to(dev)
            layer.dtype = layer.k_sink.dtype
            layer.device = dev
            layer.is_initialized = True
            layer.seen_tokens = matched_tokens

            if nodes:
                kcs, vcs, sgs, klfs = [], [], [], []
                for nd in nodes:
                    kc, vc, sg, klf, ck, cv = nd.layer_payload[idx]
                    kcs.append(kc.to(dev))
                    vcs.append(vc.to(dev))
                    sgs.append(sg.to(dev))
                    if klf is not None:
                        klfs.append(klf.to(dev))
                    if ck is not None and cv is not None:
                        layer.cpu_k_list.append(ck)
                        layer.cpu_v_list.append(cv)
                layer.k_comp = torch.cat(kcs, dim=2)
                layer.v_comp = torch.cat(vcs, dim=2)
                layer.signatures = torch.cat(sgs, dim=2)
                layer.k_lf_signatures = torch.cat(klfs, dim=2) if klfs else None
            layer._rebuild_active_view()

        return matched_tokens
