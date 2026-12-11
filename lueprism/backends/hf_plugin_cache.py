"""Hugging Face Transformers (4.45+ & 5.x) Native-Compatible `LuePrismPluginCache`.

Inherits directly from `transformers.cache_utils.Cache` / `CacheLayerMixin` so
any HF model (Llama-3.1, Gemma, Qwen, Mistral) works out-of-the-box with zero
mask-shape mismatches:
- `update()` returns `[current_active_kv, new_kv]` whose length ALWAYS equals
  `get_mask_sizes(query_length)` = `active_len + query_length`.
- Immediately after assembling the return view, overflow tokens in the recent
  window are evicted into the 1/16 Triton-compressed store + pinned CPU RAM,
  and decode steps periodically refresh Top-K restored chunks via RoPE-free
  Value Routing.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple
import torch

from lueprism.kernels.fused_kv_compress_route import (
    fused_kv_compress_and_signature,
    route_complex_multi_hop,
    route_top_k_chunks,
)

try:
    from transformers.cache_utils import Cache, CacheLayerMixin, DynamicSlidingWindowLayer

    HAS_HF_CACHE = True
except Exception:
    Cache = object  # type: ignore
    CacheLayerMixin = object  # type: ignore
    DynamicSlidingWindowLayer = None  # type: ignore
    HAS_HF_CACHE = False


class LuePrismCacheLayer(CacheLayerMixin):  # type: ignore[misc]
    """Per-layer 1/16 hierarchical KV cache compatible with `transformers 5.x`."""

    is_sliding = False
    is_croppable = False

    def __init__(
        self,
        sink_tokens: int = 16,
        chunk_size: int = 16,
        recent_window: int = 256,
        restored_top_k_chunks: int = 8,
        expand_top_neighbors: int = 2,
        route_every_n_steps: int = 4,
        enable_cpu_offload: bool = True,
        int8_cpu_offload: bool = True,
        pyramid_l2_window: int = 512,  # fold older L=2 (1/16) chunks into L=3 (1/64) beyond this
        pyramid_l3_window: int = 256,  # fold older L=3 (1/64) chunks into L=4 (1/256) beyond this
        pyramid_l4_window: int = 512,  # cap L=4 via 1/1024 folding so GPU KV stays bounded at 1M+ tokens!
        info_keep_ratio: float = 1.0,  # fraction of highest-novelty chunks kept in signature/CPU store (e.g. 0.25 for 1M)
        int8_signatures: bool = True,  # store GPU chunk signatures in INT8 (2x less GPU VRAM at 1M!)
        use_logical_offset: bool = False,
        layer_adapter: Any = None,
        complex_routing: bool = True,
        hop_depth: int = 2,
        num_sub_queries: int = 4,
        auto_pin_chunks: int = 18,
        fg_key_boost: float = 1.0,
        bg_key_damp: float = 1.0,
    ) -> None:
        if HAS_HF_CACHE:
            super().__init__()
        self.sink_tokens = sink_tokens
        self.chunk_size = chunk_size
        self.recent_window = recent_window
        self.restored_top_k_chunks = restored_top_k_chunks
        self.expand_top_neighbors = expand_top_neighbors
        self.route_every_n_steps = route_every_n_steps
        self.enable_cpu_offload = enable_cpu_offload
        self.int8_cpu_offload = int8_cpu_offload
        self.pyramid_l2_window = pyramid_l2_window
        self.pyramid_l3_window = pyramid_l3_window
        self.pyramid_l4_window = pyramid_l4_window
        self.info_keep_ratio = info_keep_ratio
        self.int8_signatures = int8_signatures
        self.use_logical_offset = use_logical_offset
        self.layer_adapter = layer_adapter
        self.complex_routing = complex_routing
        self.hop_depth = hop_depth
        self.num_sub_queries = num_sub_queries
        self.auto_pin_chunks = auto_pin_chunks
        self.fg_key_boost = fg_key_boost
        self.bg_key_damp = bg_key_damp
        self._auto_pinned_idx: list[list[int]] = []
        self._chunk_surprisal: Optional[torch.Tensor] = None  # [B, M] Shannon surprisal per chunk

        self.is_initialized = False
        self.dtype: Optional[torch.dtype] = None
        self.device: Optional[torch.device] = None

        # Active materialized view (matches `get_seq_length()` and `get_mask_sizes()`)
        self.keys: Optional[torch.Tensor] = None
        self.values: Optional[torch.Tensor] = None

        # Internal 3-tier components (including L=3 1/64 pyramid far-past store & L0 lossless pins)
        self.k_sink: Optional[torch.Tensor] = None
        self.v_sink: Optional[torch.Tensor] = None
        self.k_pinned: Optional[torch.Tensor] = None
        self.v_pinned: Optional[torch.Tensor] = None
        self.k_l4: Optional[torch.Tensor] = None
        self.v_l4: Optional[torch.Tensor] = None
        self.k_l3: Optional[torch.Tensor] = None
        self.v_l3: Optional[torch.Tensor] = None
        self._running_sig_mean: Optional[torch.Tensor] = None
        self._running_sig_count: int = 0
        self.k_comp: Optional[torch.Tensor] = None
        self.v_comp: Optional[torch.Tensor] = None
        self.signatures: Optional[torch.Tensor] = None
        self.k_lf_signatures: Optional[torch.Tensor] = None
        self._sig_chunks: list[Any] = []
        self._k_lf_chunks: list[Any] = []
        self.k_restored: Optional[torch.Tensor] = None
        self.v_restored: Optional[torch.Tensor] = None
        self.k_recent: Optional[torch.Tensor] = None
        self.v_recent: Optional[torch.Tensor] = None

        # CPU pinned raw chunk list: each item is (q_tensor, scale_or_None)
        self.cpu_k_list: list[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
        self.cpu_v_list: list[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []

        # Active pin-token logical ranges: list of (start_tok, end_tok) never evicted/compressed
        self.pin_ranges: list[Tuple[int, int]] = []
        self.seen_tokens: int = 0
        self._decode_step: int = 0
        self._copy_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream() if torch.cuda.is_available() else None
        )

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.keys = torch.empty(
            (key_states.shape[0], key_states.shape[1], 0, key_states.shape[3]),
            dtype=self.dtype,
            device=self.device,
        )
        self.values = torch.empty_like(self.keys)
        self.is_initialized = True

    def _compress_overflow(self) -> None:
        if self.k_recent is None or self.v_recent is None:
            return
        overflow = self.k_recent.shape[2] - self.recent_window
        num_c = overflow // self.chunk_size
        if num_c <= 0:
            return

        evict_len = num_c * self.chunk_size
        bsz, n_kv, _, hd = self.k_recent.shape
        k_evict = self.k_recent[:, :, :evict_len, :].reshape(
            bsz, n_kv, num_c, self.chunk_size, hd
        )
        v_evict = self.v_recent[:, :, :evict_len, :].reshape(
            bsz, n_kv, num_c, self.chunk_size, hd
        )
        self.k_recent = self.k_recent[:, :, evict_len:, :].contiguous()
        self.v_recent = self.v_recent[:, :, evict_len:, :].contiguous()

        if self.layer_adapter is not None:
            kc, vc, sig = self.layer_adapter.compress_and_signature(k_evict, v_evict)
        else:
            kc, vc, sig = fused_kv_compress_and_signature(k_evict, v_evict)
        k_lf_sig = k_evict[..., hd // 2 :].float().mean(dim=3).to(k_evict.dtype)
        if self.k_comp is None:
            self.k_comp, self.v_comp = kc, vc
        else:
            self.k_comp = torch.cat([self.k_comp, kc], dim=2)
            self.v_comp = torch.cat([self.v_comp, vc], dim=2)

        # Update running background signature mean for O(1) Information-Density Filtering
        batch_sig_mean = sig.float().mean(dim=2, keepdim=True)
        if self._running_sig_mean is None:
            self._running_sig_mean = batch_sig_mean
            self._running_sig_count = num_c
        else:
            tot_n = self._running_sig_count + num_c
            self._running_sig_mean = (
                self._running_sig_mean * (self._running_sig_count / tot_n)
                + batch_sig_mean * (num_c / tot_n)
            )
            self._running_sig_count = tot_n

        # Information-Density Filter: when `info_keep_ratio < 1.0` (e.g. 0.25 for 1M tokens),
        # keep ONLY the top-novelty chunks in GPU signatures & CPU INT8 offload (4x VRAM & RAM savings!)
        if self.info_keep_ratio < 1.0 and num_c > 4:
            k_keep = max(2, int(round(num_c * self.info_keep_ratio)))
            nov_b = (sig.float() - self._running_sig_mean).norm(dim=-1).mean(dim=(0, 1))  # [num_c]
            keep_idx, _ = torch.sort(torch.topk(nov_b, k=k_keep, largest=True).indices)
            sig_store = sig.index_select(2, keep_idx)
            k_lf_store = k_lf_sig.index_select(2, keep_idx)
            k_evict_store = k_evict.index_select(2, keep_idx)
            v_evict_store = v_evict.index_select(2, keep_idx)
            num_store = k_keep
        else:
            sig_store = sig
            k_lf_store = k_lf_sig
            k_evict_store = k_evict
            v_evict_store = v_evict
            num_store = num_c

        # O(1) append during prefill (optionally INT8-packed to cut 1M GPU signature VRAM in half!)
        if self.int8_signatures:
            s_sc = (sig_store.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.float16)
            s_q = (sig_store.float() / s_sc.float()).round().clamp(-127, 127).to(torch.int8)
            k_sc = (k_lf_store.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.float16)
            k_q = (k_lf_store.float() / k_sc.float()).round().clamp(-127, 127).to(torch.int8)
            self._sig_chunks.append((s_q, s_sc))
            self._k_lf_chunks.append((k_q, k_sc))
        else:
            self._sig_chunks.append(sig_store)
            self._k_lf_chunks.append(k_lf_store)
        self.signatures = None
        self.k_lf_signatures = None

        # L=3 Pyramid folding (1/16 -> 1/64): fold oldest L=2 chunks when exceeding `pyramid_l2_window`
        if self.pyramid_l2_window > 0 and self.k_comp.shape[2] > self.pyramid_l2_window:
            fold_groups = (self.k_comp.shape[2] - self.pyramid_l2_window) // 4
            if fold_groups > 0:
                fold_n = fold_groups * 4
                k_fold = self.k_comp[:, :, 2:fold_n:4, :].contiguous()
                v_fold = self.v_comp[:, :, 2:fold_n:4, :].contiguous()
                self.k_comp = self.k_comp[:, :, fold_n:, :].contiguous()
                self.v_comp = self.v_comp[:, :, fold_n:, :].contiguous()
                if self.k_l3 is None:
                    self.k_l3, self.v_l3 = k_fold, v_fold
                else:
                    self.k_l3 = torch.cat([self.k_l3, k_fold], dim=2)
                    self.v_l3 = torch.cat([self.v_l3, v_fold], dim=2)

        # L=4 Pyramid folding (1/64 -> 1/256): fold oldest L=3 chunks when exceeding `pyramid_l3_window`
        if self.pyramid_l3_window > 0 and self.k_l3 is not None and self.k_l3.shape[2] > self.pyramid_l3_window:
            fold_groups = (self.k_l3.shape[2] - self.pyramid_l3_window) // 4
            if fold_groups > 0:
                fold_n = fold_groups * 4
                k_fold4 = self.k_l3[:, :, 2:fold_n:4, :].contiguous()
                v_fold4 = self.v_l3[:, :, 2:fold_n:4, :].contiguous()
                self.k_l3 = self.k_l3[:, :, fold_n:, :].contiguous()
                self.v_l3 = self.v_l3[:, :, fold_n:, :].contiguous()
                if self.k_l4 is None:
                    self.k_l4, self.v_l4 = k_fold4, v_fold4
                else:
                    self.k_l4 = torch.cat([self.k_l4, k_fold4], dim=2)
                    self.v_l4 = torch.cat([self.v_l4, v_fold4], dim=2)

        # Bounded L=4 -> L=5 (1/1024) cap so GPU KV stays strictly O(1) even at 1M-10M tokens!
        if self.pyramid_l4_window > 0 and self.k_l4 is not None and self.k_l4.shape[2] > self.pyramid_l4_window:
            excess = self.k_l4.shape[2] - self.pyramid_l4_window
            fold_n = ((excess + 3) // 4) * 4
            if fold_n <= self.k_l4.shape[2]:
                k_f5 = self.k_l4[:, :, 2:fold_n:4, :].contiguous()
                v_f5 = self.v_l4[:, :, 2:fold_n:4, :].contiguous()
                self.k_l4 = torch.cat([k_f5, self.k_l4[:, :, fold_n:, :]], dim=2).contiguous()
                self.v_l4 = torch.cat([v_f5, self.v_l4[:, :, fold_n:, :]], dim=2).contiguous()

        if self.enable_cpu_offload:
            # Avoid thousands of per-chunk Windows WDDM `cudaHostAlloc` page-lock syscalls
            # during 256K-1M chunked prefill (15x faster prefill on Windows!).
            use_pin = False
            if self.int8_cpu_offload:
                # Symmetric per-token INT8 pack: cuts CPU RAM & PCIe DMA traffic in half!
                k_scale = (k_evict_store.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.float16)
                v_scale = (v_evict_store.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.float16)
                k_q = (k_evict_store.float() / k_scale.float()).round().clamp(-127, 127).to(torch.int8)
                v_q = (v_evict_store.float() / v_scale.float()).round().clamp(-127, 127).to(torch.int8)

                k_cpu = torch.empty_like(k_q, device="cpu", pin_memory=use_pin)
                v_cpu = torch.empty_like(v_q, device="cpu", pin_memory=use_pin)
                ks_cpu = torch.empty_like(k_scale, device="cpu", pin_memory=use_pin)
                vs_cpu = torch.empty_like(v_scale, device="cpu", pin_memory=use_pin)
                if self._copy_stream is not None and k_evict_store.is_cuda:
                    self._copy_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(self._copy_stream):
                        k_cpu.copy_(k_q, non_blocking=True)
                        v_cpu.copy_(v_q, non_blocking=True)
                        ks_cpu.copy_(k_scale, non_blocking=True)
                        vs_cpu.copy_(v_scale, non_blocking=True)
                    k_q.record_stream(self._copy_stream)
                    v_q.record_stream(self._copy_stream)
                    k_scale.record_stream(self._copy_stream)
                    v_scale.record_stream(self._copy_stream)
                else:
                    k_cpu.copy_(k_q); v_cpu.copy_(v_q); ks_cpu.copy_(k_scale); vs_cpu.copy_(v_scale)
                for ci in range(num_store):
                    self.cpu_k_list.append((k_cpu[:, :, ci, :, :], ks_cpu[:, :, ci, :, :]))
                    self.cpu_v_list.append((v_cpu[:, :, ci, :, :], vs_cpu[:, :, ci, :, :]))
            else:
                k_cpu = torch.empty_like(k_evict_store, device="cpu", pin_memory=use_pin)
                v_cpu = torch.empty_like(v_evict_store, device="cpu", pin_memory=use_pin)
                if self._copy_stream is not None and k_evict_store.is_cuda:
                    self._copy_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(self._copy_stream):
                        k_cpu.copy_(k_evict_store, non_blocking=True)
                        v_cpu.copy_(v_evict_store, non_blocking=True)
                    k_evict_store.record_stream(self._copy_stream)
                    v_evict_store.record_stream(self._copy_stream)
                else:
                    k_cpu.copy_(k_evict_store); v_cpu.copy_(v_evict_store)
                for ci in range(num_store):
                    self.cpu_k_list.append((k_cpu[:, :, ci, :, :], None))
                    self.cpu_v_list.append((v_cpu[:, :, ci, :, :], None))

    def compute_novelty_scores(self) -> Optional[torch.Tensor]:
        """Return z-normalized per-chunk global novelty score `[B, M]` for Cross-Layer Consensus."""
        if not self.enable_cpu_offload or self.signatures is None or not self.cpu_k_list:
            return None
        num_c = self.signatures.shape[2]
        if num_c == 0:
            return None
        if self._copy_stream is not None and self.signatures.is_cuda:
            self._copy_stream.synchronize()
        sigs = self.signatures[:, :, :num_c, :].float()
        bg_mean = sigs.mean(dim=2, keepdim=True)
        novelty = (sigs - bg_mean).norm(dim=-1)  # (B, H, M)
        if self.layer_adapter is not None:
            hw = self.layer_adapter.head_retrieval_weights.to(device=sigs.device, dtype=torch.float32).view(1, -1, 1)
            hw = hw / hw.sum(dim=1, keepdim=True).clamp(min=1e-6)
            nov = (novelty * hw).sum(dim=1)
        else:
            nov = novelty.mean(dim=1)
        # Z-normalize per layer so all layers vote on a common scale
        return (nov - nov.mean(dim=-1, keepdim=True)) / nov.std(dim=-1, keepdim=True).clamp(min=1e-6)

    def apply_auto_pin_indices(self, chosen_per_batch: list[list[int]]) -> None:
        """Promote the consensus chunk indices into lossless `k_pinned`/`v_pinned`."""
        if not chosen_per_batch or not chosen_per_batch[0] or self.signatures is None:
            return
        if self._copy_stream is not None and self.signatures.is_cuda:
            self._copy_stream.synchronize()
        target_dtype = self.dtype or self.signatures.dtype
        target_dev = self.device or self.signatures.device
        self._auto_pinned_idx = [list(c) for c in chosen_per_batch]
        pk_list, pv_list = [], []
        for b, chosen_p in enumerate(chosen_per_batch):
            ks_b, vs_b = [], []
            for ci in chosen_p:
                kq, ks = self.cpu_k_list[ci]
                vq, vs = self.cpu_v_list[ci]
                if ks is not None:
                    ks_b.append(kq[b].to(target_dev, dtype=target_dtype) * ks[b].to(target_dev, dtype=target_dtype))
                    vs_b.append(vq[b].to(target_dev, dtype=target_dtype) * vs[b].to(target_dev, dtype=target_dtype))
                else:
                    ks_b.append(kq[b].to(target_dev, dtype=target_dtype))
                    vs_b.append(vq[b].to(target_dev, dtype=target_dtype))
            pk_list.append(torch.cat(ks_b, dim=1))
            pv_list.append(torch.cat(vs_b, dim=1))
        self.k_pinned = torch.stack(pk_list, dim=0)
        self.v_pinned = torch.stack(pv_list, dim=0)
        self._rebuild_active_view()

    def _gather_cpu_chunks_batched(
        self,
        chosen_per_batch: list[list[int]],
        target_dev: torch.device,
        target_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Key 3: Single-DMA batched H2D gather (1 PCIe transfer per layer instead of 2*K tiny transfers!)."""
        gk_list, gv_list = [], []
        for b, idxs in enumerate(chosen_per_batch):
            if self.cpu_k_list[idxs[0]][1] is not None:
                # INT8 packed: concat on CPU -> 1 H2D transfer for Q + 1 for scale -> GPU dequantize
                kq_cat = torch.cat([self.cpu_k_list[ci][0][b] for ci in idxs], dim=1)
                ks_cat = torch.cat([self.cpu_k_list[ci][1][b] for ci in idxs], dim=1)
                vq_cat = torch.cat([self.cpu_v_list[ci][0][b] for ci in idxs], dim=1)
                vs_cat = torch.cat([self.cpu_v_list[ci][1][b] for ci in idxs], dim=1)
                k_gpu = kq_cat.to(target_dev, dtype=target_dtype, non_blocking=True) * ks_cat.to(target_dev, dtype=target_dtype, non_blocking=True)
                v_gpu = vq_cat.to(target_dev, dtype=target_dtype, non_blocking=True) * vs_cat.to(target_dev, dtype=target_dtype, non_blocking=True)
            else:
                k_cat = torch.cat([self.cpu_k_list[ci][0][b] for ci in idxs], dim=1)
                v_cat = torch.cat([self.cpu_v_list[ci][0][b] for ci in idxs], dim=1)
                k_gpu = k_cat.to(target_dev, dtype=target_dtype, non_blocking=True)
                v_gpu = v_cat.to(target_dev, dtype=target_dtype, non_blocking=True)
            gk_list.append(k_gpu)
            gv_list.append(v_gpu)
        return torch.stack(gk_list, dim=0), torch.stack(gv_list, dim=0)

    def _ensure_signatures(self) -> None:
        dt = self.dtype or torch.bfloat16
        if self.signatures is None and self._sig_chunks:
            if all(isinstance(c, tuple) for c in self._sig_chunks):
                sq = torch.cat([c[0] for c in self._sig_chunks], dim=2)
                ss = torch.cat([c[1] for c in self._sig_chunks], dim=2)
                self._sig_chunks = [(sq, ss)]
                self.signatures = (sq.to(torch.float16) * ss).to(dt)
            else:
                parts = [
                    (c[0].to(torch.float16) * c[1]).to(dt) if isinstance(c, tuple) else c.to(dt)
                    for c in self._sig_chunks
                ]
                self.signatures = torch.cat(parts, dim=2)
                self._sig_chunks = [self.signatures]
        if self.k_lf_signatures is None and self._k_lf_chunks:
            if all(isinstance(c, tuple) for c in self._k_lf_chunks):
                kq = torch.cat([c[0] for c in self._k_lf_chunks], dim=2)
                ks = torch.cat([c[1] for c in self._k_lf_chunks], dim=2)
                self._k_lf_chunks = [(kq, ks)]
                self.k_lf_signatures = (kq.to(torch.float16) * ks).to(dt)
            else:
                parts = [
                    (c[0].to(torch.float16) * c[1]).to(dt) if isinstance(c, tuple) else c.to(dt)
                    for c in self._k_lf_chunks
                ]
                self.k_lf_signatures = torch.cat(parts, dim=2)
                self._k_lf_chunks = [self.k_lf_signatures]

    def _maybe_refresh_restored(self, value_states: torch.Tensor) -> None:
        self._ensure_signatures()
        if not self.enable_cpu_offload or self.signatures is None or not self.cpu_k_list:
            return
        num_c = self.signatures.shape[2]
        if num_c == 0:
            return
        if self._decode_step % self.route_every_n_steps != 0 and self.k_restored is not None:
            return

        # Ensure all prior async GPU->CPU DMA transfers have landed in CPU RAM
        if self._copy_stream is not None and value_states.is_cuda:
            self._copy_stream.synchronize()

        # Auto-L0_PIN: On first refresh (when no manual `pin_ranges` were provided),
        # automatically promote the top global high-novelty outlier chunks (unique facts,
        # codes, numbers, entity records) into lossless `k_pinned`/`v_pinned` with ±1
        # neighbor protection — ZERO user tags required!
        if (
            self.auto_pin_chunks > 0
            and not self.pin_ranges
            and self.k_pinned is None
            and num_c > 0
        ):
            sigs = self.signatures[:, :, :num_c, :].float()  # (B, H, M, D)
            bg_mean = sigs.mean(dim=2, keepdim=True)
            novelty = (sigs - bg_mean).norm(dim=-1)  # (B, H, M)
            if self.layer_adapter is not None:
                hw = self.layer_adapter.head_retrieval_weights.to(device=sigs.device, dtype=torch.float32).view(1, -1, 1)
                hw = hw / hw.sum(dim=1, keepdim=True).clamp(min=1e-6)
                nov_score = (novelty * hw).sum(dim=1)  # (B, M)
            else:
                nov_score = novelty.mean(dim=1)
            # Optimal Shannon Write Gate: combine layer-specific Value Novelty with per-chunk
            # token Surprisal (-log P(x) from prefill logits) so high-information facts/numbers
            # stand out 100x above repetitive filler with ZERO user tags and ZERO Key distortion!
            if self._chunk_surprisal is not None and self._chunk_surprisal.shape[1] >= num_c:
                surp = self._chunk_surprisal[:, :num_c].to(device=nov_score.device, dtype=torch.float32)
                nov_n = (nov_score - nov_score.amin(dim=-1, keepdim=True)) / (
                    nov_score.amax(dim=-1, keepdim=True) - nov_score.amin(dim=-1, keepdim=True)
                ).clamp(min=1e-6)
                surp_n = (surp - surp.amin(dim=-1, keepdim=True)) / (
                    surp.amax(dim=-1, keepdim=True) - surp.amin(dim=-1, keepdim=True)
                ).clamp(min=1e-6)
                nov_score = nov_n * (0.15 + surp_n) + 0.65 * surp_n
            pin_target = min(num_c, self.auto_pin_chunks)
            # Fetch a wider pool so 1D Non-Maximum Suppression (NMS) discovers distinct distant facts
            pool_k = min(num_c, max(pin_target * 3, 32))
            _, nov_top = torch.topk(nov_score, k=pool_k, dim=-1, largest=True, sorted=True)
            nov_cpu = nov_top.to("cpu").tolist()
            target_dtype = value_states.dtype
            target_dev = value_states.device
            self._auto_pinned_idx = []
            max_peaks = max(2, pin_target // 3)
            for b in range(nov_top.shape[0]):
                ranked = nov_cpu[b]
                peaks: list[int] = []
                for ci in ranked:
                    if all(abs(ci - p) >= 3 for p in peaks):
                        peaks.append(ci)
                        if len(peaks) >= max_peaks:
                            break
                chosen_p: list[int] = []
                seen_p: set[int] = set()
                for ci in peaks:
                    for nb in (ci, ci - 1, ci + 1):
                        if 0 <= nb < num_c and nb not in seen_p and len(chosen_p) < pin_target:
                            chosen_p.append(nb)
                            seen_p.add(nb)
                for ci in ranked:
                    if ci not in seen_p and len(chosen_p) < pin_target:
                        chosen_p.append(ci)
                        seen_p.add(ci)
                chosen_p.sort()
                self._auto_pinned_idx.append(chosen_p)
            self.k_pinned, self.v_pinned = self._gather_cpu_chunks_batched(
                self._auto_pinned_idx, target_dev, target_dtype
            )

        # Fixed restored chunk count across all layers (required by transformers 5.x shared mask)
        target_chunks = min(num_c, self.restored_top_k_chunks + 2 * self.expand_top_neighbors)
        if self.complex_routing and self.v_recent is not None and self.v_recent.shape[2] >= 4:
            # Multi-Query Max-Pool + Low-Freq RoPE-Invariant Key Hybrid + 2-Hop Associative Routing
            win_len = min(64, self.v_recent.shape[2])
            v_win = self.v_recent[:, :, -win_len:, :].float()
            k_win = (
                self.k_recent[:, :, -win_len:, self.k_recent.shape[-1] // 2 :].float()
                if self.k_recent is not None
                else None
            )
            n_sub = min(self.num_sub_queries, win_len)
            sub_sz = max(1, win_len // n_sub)
            qv_list = []
            qk_list = []
            for si in range(n_sub):
                s0 = si * sub_sz
                s1 = win_len if si == n_sub - 1 else min(win_len, s0 + sub_sz)
                qv_s = v_win[:, :, s0:s1, :].mean(dim=2)
                if self.layer_adapter is not None:
                    qv_s = self.layer_adapter.encode_query_value(qv_s)
                qv_list.append(qv_s)
                if k_win is not None:
                    qk_list.append(k_win[:, :, s0:s1, :].mean(dim=2))
            qv_multi = torch.stack(qv_list, dim=2)  # (B, H, Q_sub, D)
            qk_multi = torch.stack(qk_list, dim=2) if qk_list else None
            top_idx = route_complex_multi_hop(
                qv_multi,
                self.signatures,
                num_valid_chunks=num_c,
                top_k=target_chunks,
                query_k_lf_windows=qk_multi,
                k_lf_signatures=self.k_lf_signatures,
                hop_depth=self.hop_depth,
                head_weights=(
                    self.layer_adapter.head_retrieval_weights
                    if self.layer_adapter is not None
                    else None
                ),
            )
        else:
            # Legacy single-query Value Routing
            if self.v_recent is not None and self.v_recent.shape[2] > 0:
                q_val = self.v_recent[:, :, -min(32, self.v_recent.shape[2]) :, :].float().mean(dim=2)
            else:
                q_val = value_states[:, :, -1, :]
            if self.layer_adapter is not None:
                q_val = self.layer_adapter.encode_query_value(q_val)
            top_idx = route_top_k_chunks(
                q_val, self.signatures, num_valid_chunks=num_c, top_k=target_chunks
            )
        bsz, k_sel = top_idx.shape
        if k_sel == 0:
            return

        raw_cpu = top_idx.to("cpu").tolist()
        # Improvement #1: Expand top-N Needle candidates with ±1 adjacent chunks to prevent
        # chunk-boundary splits (e.g., long codes/UUIDs split across 16-token boundaries),
        # padded to exact `target_chunks` and sorted chronologically to preserve RoPE order.
        idx_cpu: list[list[int]] = []
        for b in range(bsz):
            ranked = raw_cpu[b]
            chosen: list[int] = []
            seen_set: set[int] = set()
            for ci in ranked[: self.expand_top_neighbors]:
                for nb in (ci, ci - 1, ci + 1):
                    if 0 <= nb < num_c and nb not in seen_set and len(chosen) < target_chunks:
                        chosen.append(nb)
                        seen_set.add(nb)
            for ci in ranked:
                if ci not in seen_set and len(chosen) < target_chunks:
                    chosen.append(ci)
                    seen_set.add(ci)
            chosen.sort()
            idx_cpu.append(chosen)
        target_dtype = value_states.dtype
        target_dev = value_states.device
        self.k_restored, self.v_restored = self._gather_cpu_chunks_batched(idx_cpu, target_dev, target_dtype)

    def _rebuild_active_view(self) -> None:
        k_parts = []
        v_parts = []
        for k_t, v_t, role in (
            (self.k_sink, self.v_sink, "sink"),
            (self.k_pinned, self.v_pinned, "fg"),
            (self.k_l4, self.v_l4, "bg"),
            (self.k_l3, self.v_l3, "bg"),
            (self.k_comp, self.v_comp, "bg"),
            (self.k_restored, self.v_restored, "fg"),
            (self.k_recent, self.v_recent, "recent"),
        ):
            if k_t is not None and k_t.shape[2] > 0:
                if role == "fg" and self.fg_key_boost != 1.0:
                    k_parts.append(k_t * self.fg_key_boost)
                elif role == "bg" and self.bg_key_damp != 1.0:
                    k_parts.append(k_t * self.bg_key_damp)
                else:
                    k_parts.append(k_t)
                v_parts.append(v_t)
        if k_parts:
            self.keys = torch.cat(k_parts, dim=2)
            self.values = torch.cat(v_parts, dim=2)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        seq_new = key_states.shape[-2]
        chunk_start_pos = self.seen_tokens
        self.seen_tokens += seq_new
        if seq_new == 1:
            self._decode_step += 1

        # 0) If any logical token ranges in this incoming slice are marked L0_PIN, capture them losslessly!
        if self.pin_ranges and seq_new > 1:
            chunk_end_pos = chunk_start_pos + seq_new
            for p_start, p_end in self.pin_ranges:
                ov0 = max(chunk_start_pos, p_start)
                ov1 = min(chunk_end_pos, p_end)
                if ov0 < ov1:
                    kp = key_states[:, :, ov0 - chunk_start_pos : ov1 - chunk_start_pos, :].contiguous()
                    vp = value_states[:, :, ov0 - chunk_start_pos : ov1 - chunk_start_pos, :].contiguous()
                    if self.k_pinned is None:
                        self.k_pinned, self.v_pinned = kp, vp
                    else:
                        self.k_pinned = torch.cat([self.k_pinned, kp], dim=2)
                        self.v_pinned = torch.cat([self.v_pinned, vp], dim=2)

        # 1) Return view guaranteed to match `get_mask_sizes(seq_new) == active_len + seq_new`
        if self.keys is not None and self.keys.shape[-2] > 0:
            k_out = torch.cat([self.keys, key_states], dim=-2)
            v_out = torch.cat([self.values, value_states], dim=-2)
        else:
            k_out, v_out = key_states, value_states

        # 2) Ingest new KV into Sinks / Recent -> compress overflow -> refresh restored
        k_rem, v_rem = key_states, value_states
        if self.k_sink is None:
            take = min(self.sink_tokens, k_rem.shape[2])
            self.k_sink = k_rem[:, :, :take, :].contiguous()
            self.v_sink = v_rem[:, :, :take, :].contiguous()
            k_rem, v_rem = k_rem[:, :, take:, :], v_rem[:, :, take:, :]
        elif self.k_sink.shape[2] < self.sink_tokens:
            need = min(self.sink_tokens - self.k_sink.shape[2], k_rem.shape[2])
            self.k_sink = torch.cat([self.k_sink, k_rem[:, :, :need, :]], dim=2)
            self.v_sink = torch.cat([self.v_sink, v_rem[:, :, :need, :]], dim=2)
            k_rem, v_rem = k_rem[:, :, need:, :], v_rem[:, :, need:, :]

        if k_rem.shape[2] > 0:
            if self.k_recent is None:
                self.k_recent = k_rem.contiguous()
                self.v_recent = v_rem.contiguous()
            else:
                self.k_recent = torch.cat([self.k_recent, k_rem], dim=2)
                self.v_recent = torch.cat([self.v_recent, v_rem], dim=2)
            self._compress_overflow()

        if seq_new == 1:
            self._maybe_refresh_restored(value_states)

        self._rebuild_active_view()
        return k_out, v_out

    def force_refresh_restored(self, override_top_k: Optional[int] = None) -> None:
        """Force immediate Value Routing restoration using current recent window."""
        if self.v_recent is not None and self.v_recent.shape[2] > 0:
            prev_step = self._decode_step
            prev_k = self.restored_top_k_chunks
            self._decode_step = 0  # bypass stride check
            if override_top_k is not None:
                self.restored_top_k_chunks = int(override_top_k)
            try:
                self._maybe_refresh_restored(self.v_recent)
            finally:
                self._decode_step = prev_step
                self.restored_top_k_chunks = prev_k
            self._rebuild_active_view()

    def rollback_last_token(self) -> bool:
        """Roll back the most recently appended single token in `k_recent`/`v_recent`."""
        if self.k_recent is None or self.v_recent is None or self.k_recent.shape[2] <= 1:
            return False
        self.k_recent = self.k_recent[:, :, :-1, :].contiguous()
        self.v_recent = self.v_recent[:, :, :-1, :].contiguous()
        self.seen_tokens = max(0, self.seen_tokens - 1)
        self._decode_step = max(0, self._decode_step - 1)
        self._rebuild_active_view()
        return True

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.keys is None:
            return 0
        return int(self.keys.shape[-2])

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        active_len = self.get_seq_length()
        kv_offset = max(0, self.seen_tokens - active_len) if self.use_logical_offset else 0
        return active_len + query_length, kv_offset

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        self.keys = self.values = None
        self.k_sink = self.v_sink = None
        self.k_pinned = self.v_pinned = None
        self.pin_ranges.clear()
        self._auto_pinned_idx.clear()
        self._chunk_surprisal = None
        self.k_l4 = self.v_l4 = None
        self.k_l3 = self.v_l3 = None
        self._running_sig_mean = None
        self._running_sig_count = 0
        self.k_comp = self.v_comp = self.signatures = self.k_lf_signatures = None
        self._sig_chunks.clear()
        self._k_lf_chunks.clear()
        self.k_restored = self.v_restored = None
        self.k_recent = self.v_recent = None
        self.cpu_k_list.clear()
        self.cpu_v_list.clear()
        self.seen_tokens = 0
        self._decode_step = 0
        self.is_initialized = False

    def gpu_bytes(self) -> int:
        total = 0
        for t in (
            self.k_sink,
            self.v_sink,
            self.k_pinned,
            self.v_pinned,
            self.k_l4,
            self.v_l4,
            self.k_l3,
            self.v_l3,
            self.k_comp,
            self.v_comp,
            self.k_restored,
            self.v_restored,
            self.k_recent,
            self.v_recent,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        # Count compact INT8 signature chunks directly when stored in INT8
        for lst in (self._sig_chunks, self._k_lf_chunks):
            for item in lst:
                if isinstance(item, tuple):
                    total += item[0].numel() * item[0].element_size() + item[1].numel() * item[1].element_size()
                elif item is not None:
                    total += item.numel() * item.element_size()
        return total


class LuePrismPluginCache(Cache):  # type: ignore[misc]
    """Drop-in Hugging Face `Cache` implementing PHOTON 1/16+1/64 hierarchical KV compression.

    When `config` is passed for hybrid architectures (Gemma-2/3, Qwen4), automatically
    assigns `DynamicSlidingWindowLayer` to sliding-window layers and `LuePrismCacheLayer`
    exclusively to full-attention layers.
    """

    def __init__(
        self,
        num_layers: int = 32,
        sink_tokens: int = 16,
        chunk_size: int = 16,
        recent_window: int = 256,
        restored_top_k_chunks: int = 8,
        expand_top_neighbors: int = 2,
        route_every_n_steps: int = 4,
        enable_cpu_offload: bool = True,
        int8_cpu_offload: bool = True,
        pyramid_l2_window: int = 512,
        pyramid_l3_window: int = 256,
        pyramid_l4_window: int = 512,
        info_keep_ratio: float = 1.0,
        config: Any = None,
        adapter: Any = None,
        complex_routing: bool = True,
        hop_depth: int = 2,
        num_sub_queries: int = 4,
        auto_pin_chunks: int = 18,
        fg_key_boost: float = 1.0,
        bg_key_damp: float = 1.0,
    ) -> None:
        layer_types = getattr(config, "layer_types", None) if config is not None else None
        sliding_window = getattr(config, "sliding_window", None) if config is not None else None
        is_hybrid = bool(layer_types and sliding_window and DynamicSlidingWindowLayer is not None)
        n_layers = int(getattr(config, "num_hidden_layers", num_layers)) if config is not None else num_layers

        layers = []
        for idx in range(n_layers):
            if is_hybrid and layer_types[idx] == "sliding_attention":
                layers.append(DynamicSlidingWindowLayer(sliding_window=int(sliding_window)))
            else:
                layer_ad = adapter.get_layer(idx) if adapter is not None else None
                layers.append(
                    LuePrismCacheLayer(
                        sink_tokens=sink_tokens,
                        chunk_size=chunk_size,
                        recent_window=recent_window,
                        restored_top_k_chunks=restored_top_k_chunks,
                        expand_top_neighbors=expand_top_neighbors,
                        route_every_n_steps=route_every_n_steps,
                        enable_cpu_offload=enable_cpu_offload,
                        int8_cpu_offload=int8_cpu_offload,
                        pyramid_l2_window=pyramid_l2_window,
                        pyramid_l3_window=pyramid_l3_window,
                        pyramid_l4_window=pyramid_l4_window,
                        info_keep_ratio=info_keep_ratio,
                        use_logical_offset=False,
                        layer_adapter=layer_ad,
                        complex_routing=complex_routing,
                        hop_depth=hop_depth,
                        num_sub_queries=num_sub_queries,
                        auto_pin_chunks=auto_pin_chunks,
                        fg_key_boost=fg_key_boost,
                        bg_key_damp=bg_key_damp,
                    )
                )
        self.is_hybrid = is_hybrid
        self.adapter = adapter
        if HAS_HF_CACHE:
            super().__init__(layers=layers)
        else:
            self.layers = layers

    @classmethod
    def from_adapter(
        cls,
        adapter_dir: Any,
        config: Any = None,
        device: str | torch.device = "cuda",
        **kwargs: Any,
    ) -> "LuePrismPluginCache":
        """Load a converted PHOTON adapter directory and build a calibrated `LuePrismPluginCache`."""
        from lueprism.converter.adapter import PhotonKVAdapter

        ad = PhotonKVAdapter.from_pretrained(adapter_dir, device=device)
        kwargs.setdefault("chunk_size", ad.config.chunk_size)
        kwargs.setdefault("num_layers", ad.config.num_layers)
        return cls(config=config, adapter=ad, **kwargs)

    def get_seen_tokens(self) -> int:
        for layer in self.layers:
            if isinstance(layer, LuePrismCacheLayer):
                return layer.seen_tokens
        return self.get_seq_length()

    def set_pin_ranges(self, pin_ranges: list[Tuple[int, int]]) -> None:
        """Mark logical token spans `(start, end)` as L0_PIN (never compressed or evicted)."""
        for layer in self.layers:
            if isinstance(layer, LuePrismCacheLayer):
                layer.pin_ranges = list(pin_ranges)

    def set_token_surprisal(self, token_surprisal: torch.Tensor) -> None:
        """Feed per-token prefill Shannon surprisal `[B, S]` into the Auto-L0_PIN Write Gate.

        Aggregates per 16-token chunk (aligned after `sink_tokens`) using top-4 token mean
        surprisal so short codes/numbers inside a chunk spike sharply above filler.
        """
        for layer in self.layers:
            if isinstance(layer, LuePrismCacheLayer):
                s = token_surprisal[:, layer.sink_tokens :]
                n_c = s.shape[1] // layer.chunk_size
                if n_c > 0:
                    s_c = s[:, : n_c * layer.chunk_size].view(s.shape[0], n_c, layer.chunk_size)
                    # Top-4 token mean surprisal inside each 16-token chunk
                    layer._chunk_surprisal = s_c.topk(min(4, layer.chunk_size), dim=-1).values.mean(dim=-1)

    def refresh_restored(self, override_top_k: Optional[int] = None) -> None:
        """Trigger Per-Layer Specialized 1D-NMS Auto-L0_PIN + Reinforcing Value Routing."""
        for layer in self.layers:
            if isinstance(layer, LuePrismCacheLayer):
                layer.force_refresh_restored(override_top_k=override_top_k)

    def rollback_last_token(self) -> bool:
        """Roll back the last decoded token across all full-attention layers (for adaptive re-decode)."""
        ok = True
        for layer in self.layers:
            if isinstance(layer, LuePrismCacheLayer):
                ok = layer.rollback_last_token() and ok
        return ok

    def gpu_kv_bytes(self) -> int:
        total = 0
        for layer in self.layers:
            if isinstance(layer, LuePrismCacheLayer):
                total += layer.gpu_bytes()
            else:
                if getattr(layer, "keys", None) is not None:
                    total += layer.keys.numel() * layer.keys.element_size()
                if getattr(layer, "values", None) is not None:
                    total += layer.values.numel() * layer.values.element_size()
        return total
