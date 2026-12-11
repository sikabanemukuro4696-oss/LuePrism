"""Zero-allocation Static Hierarchical KV Caches for Native & Plugin PHOTON.

Eliminates `torch.cat` memory copies and enables CUDA Graph capture by
pre-allocating fixed-shape GPU buffers with in-place slot updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch


@dataclass
class NativeKVConfig:
    batch_size: int
    num_top_layers: int
    num_bottom_layers: int
    num_kv_heads: int
    head_dim: int
    max_top_len: int
    chunk_size: int
    dtype: torch.dtype = torch.bfloat16
    device: str = "cuda"


class NativeHierarchicalKVCache:
    """Static KV cache for Native PHOTON (arXiv:2512.20687).

    - Top-level latent stream: persistent static KV buffer of length `max_top_len`.
    - Bottom-level local decoder: fixed scratchpad of length `chunk_size` (reset per chunk).
    """

    def __init__(self, cfg: NativeKVConfig) -> None:
        self.cfg = cfg
        shape_top = (
            cfg.num_top_layers,
            cfg.batch_size,
            cfg.num_kv_heads,
            cfg.max_top_len,
            cfg.head_dim,
        )
        shape_bot = (
            cfg.num_bottom_layers,
            cfg.batch_size,
            cfg.num_kv_heads,
            cfg.chunk_size,
            cfg.head_dim,
        )
        self.top_k = torch.zeros(shape_top, dtype=cfg.dtype, device=cfg.device)
        self.top_v = torch.zeros(shape_top, dtype=cfg.dtype, device=cfg.device)
        self.bot_k = torch.zeros(shape_bot, dtype=cfg.dtype, device=cfg.device)
        self.bot_v = torch.zeros(shape_bot, dtype=cfg.dtype, device=cfg.device)
        # GPU scalar cursor so CUDA Graph can read/update without host sync
        self.top_pos = torch.zeros(1, dtype=torch.long, device=cfg.device)
        self.bot_pos = torch.zeros(1, dtype=torch.long, device=cfg.device)

    def reset(self) -> None:
        self.top_pos.zero_()
        self.bot_pos.zero_()

    def reset_bottom(self) -> None:
        self.bot_pos.zero_()

    def update_top(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """In-place write into top-level KV buffer at `pos_idx` (CUDA Graph safe)."""
        seq = k_new.shape[2]
        self.top_k[layer_idx, :, :, pos_idx : pos_idx + seq, :].copy_(k_new)
        self.top_v[layer_idx, :, :, pos_idx : pos_idx + seq, :].copy_(v_new)
        return self.top_k[layer_idx], self.top_v[layer_idx]

    def update_bottom(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """In-place write into bounded bottom-level scratchpad KV."""
        seq = k_new.shape[2]
        self.bot_k[layer_idx, :, :, pos_idx : pos_idx + seq, :].copy_(k_new)
        self.bot_v[layer_idx, :, :, pos_idx : pos_idx + seq, :].copy_(v_new)
        return self.bot_k[layer_idx], self.bot_v[layer_idx]

    def memory_bytes(self) -> int:
        return (
            self.top_k.numel()
            + self.top_v.numel()
            + self.bot_k.numel()
            + self.bot_v.numel()
        ) * self.top_k.element_size()


@dataclass
class PluginKVConfig:
    batch_size: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    sink_tokens: int = 16
    chunk_size: int = 16
    max_compressed_chunks: int = 2048  # covers 32,768 raw tokens at 1/16
    recent_window: int = 256
    restored_top_k_chunks: int = 8  # dynamically restored raw chunks on GPU
    dtype: torch.dtype = torch.bfloat16
    device: str = "cuda"
    enable_cpu_offload: bool = True


class PluginHierarchicalKVCache:
    """Static layout KV cache for Plugin PHOTON (frozen HF model + 1/16 compression).

    Contiguous GPU buffer layout per layer along the sequence axis:
      [0 : sink_tokens]                         -> Attention Sinks (raw)
      [sink : sink + max_compressed_chunks]     -> 1/16 Compressed Chunk Keys/Values
      [... : ... + restored_top_k * chunk_size] -> Dynamically Restored Raw Chunks
      [... : total_active_slots]                -> Recent Sliding Window (raw)

    Raw evicted chunks can be asynchronously offloaded to pinned CPU RAM and
    pulled back into the restored slots via a dedicated copy stream.
    """

    def __init__(self, cfg: PluginKVConfig) -> None:
        self.cfg = cfg
        self.sink_offset = 0
        self.comp_offset = cfg.sink_tokens
        self.restored_offset = self.comp_offset + cfg.max_compressed_chunks
        self.restored_len = cfg.restored_top_k_chunks * cfg.chunk_size
        self.recent_offset = self.restored_offset + self.restored_len
        self.total_slots = self.recent_offset + cfg.recent_window

        shape = (
            cfg.num_layers,
            cfg.batch_size,
            cfg.num_kv_heads,
            self.total_slots,
            cfg.head_dim,
        )
        self.k_buf = torch.zeros(shape, dtype=cfg.dtype, device=cfg.device)
        self.v_buf = torch.zeros(shape, dtype=cfg.dtype, device=cfg.device)

        # RoPE-free routing signatures per compressed chunk: (L, B, H, M, D)
        sig_shape = (
            cfg.num_layers,
            cfg.batch_size,
            cfg.num_kv_heads,
            cfg.max_compressed_chunks,
            cfg.head_dim,
        )
        self.chunk_signatures = torch.zeros(sig_shape, dtype=cfg.dtype, device=cfg.device)
        self.valid_mask = torch.zeros(
            (cfg.batch_size, self.total_slots), dtype=torch.bool, device=cfg.device
        )

        # Pinned CPU offload store for raw chunks (non-blocking DMA)
        self.cpu_k_store: Optional[torch.Tensor] = None
        self.cpu_v_store: Optional[torch.Tensor] = None
        self.copy_stream: Optional[torch.cuda.Stream] = None
        if cfg.enable_cpu_offload:
            use_pin = cfg.device.startswith("cuda") and torch.cuda.is_available()
            offload_shape = (
                cfg.num_layers,
                cfg.batch_size,
                cfg.num_kv_heads,
                cfg.max_compressed_chunks,
                cfg.chunk_size,
                cfg.head_dim,
            )
            self.cpu_k_store = torch.empty(
                offload_shape, dtype=cfg.dtype, device="cpu", pin_memory=use_pin
            )
            self.cpu_v_store = torch.empty(
                offload_shape, dtype=cfg.dtype, device="cpu", pin_memory=use_pin
            )
            if use_pin:
                self.copy_stream = torch.cuda.Stream(device=cfg.device)

        self.num_sinks = 0
        self.num_compressed = 0
        self.recent_write_ptr = 0
        self.recent_count = 0

    def reset(self) -> None:
        self.valid_mask.zero_()
        self.num_sinks = 0
        self.num_compressed = 0
        self.recent_write_ptr = 0
        self.recent_count = 0

    def write_sink(
        self, layer_idx: int, k_sink: torch.Tensor, v_sink: torch.Tensor
    ) -> None:
        n = min(k_sink.shape[2], self.cfg.sink_tokens)
        self.k_buf[layer_idx, :, :, :n, :].copy_(k_sink[:, :, :n, :])
        self.v_buf[layer_idx, :, :, :n, :].copy_(v_sink[:, :, :n, :])
        if layer_idx == 0:
            self.num_sinks = n
            self.valid_mask[:, :n] = True

    def write_compressed_chunks(
        self,
        layer_idx: int,
        k_comp: torch.Tensor,
        v_comp: torch.Tensor,
        sig: torch.Tensor,
        start_chunk: int,
        raw_k_chunks: Optional[torch.Tensor] = None,
        raw_v_chunks: Optional[torch.Tensor] = None,
    ) -> None:
        """Store compressed chunk KV on GPU and asynchronously offload raw chunks to CPU."""
        num_c = k_comp.shape[2]
        dst0 = self.comp_offset + start_chunk
        dst1 = dst0 + num_c
        self.k_buf[layer_idx, :, :, dst0:dst1, :].copy_(k_comp)
        self.v_buf[layer_idx, :, :, dst0:dst1, :].copy_(v_comp)
        self.chunk_signatures[layer_idx, :, :, start_chunk : start_chunk + num_c, :].copy_(sig)
        if layer_idx == 0:
            self.num_compressed = max(self.num_compressed, start_chunk + num_c)
            self.valid_mask[:, dst0:dst1] = True

        if (
            self.cfg.enable_cpu_offload
            and raw_k_chunks is not None
            and raw_v_chunks is not None
            and self.cpu_k_store is not None
            and self.cpu_v_store is not None
        ):
            if self.copy_stream is not None:
                with torch.cuda.stream(self.copy_stream):
                    self.cpu_k_store[layer_idx, :, :, start_chunk : start_chunk + num_c].copy_(
                        raw_k_chunks, non_blocking=True
                    )
                    self.cpu_v_store[layer_idx, :, :, start_chunk : start_chunk + num_c].copy_(
                        raw_v_chunks, non_blocking=True
                    )
            else:
                self.cpu_k_store[layer_idx, :, :, start_chunk : start_chunk + num_c].copy_(
                    raw_k_chunks
                )
                self.cpu_v_store[layer_idx, :, :, start_chunk : start_chunk + num_c].copy_(
                    raw_v_chunks
                )

    def restore_top_chunks_async(
        self, layer_idx: int, top_indices: torch.Tensor
    ) -> None:
        """Pull top-k relevant raw chunks from pinned CPU RAM into GPU restored slots.

        `top_indices`: shape (B, K) int64 chunk indices in `[0, num_compressed)`.
        """
        if self.cpu_k_store is None or self.cpu_v_store is None:
            return
        bsz, k_chunks = top_indices.shape
        k_chunks = min(k_chunks, self.cfg.restored_top_k_chunks)
        idx_cpu = top_indices[:, :k_chunks].to("cpu", non_blocking=False)

        # Gather on CPU pinned memory then async DMA into GPU restored slots
        for b in range(bsz):
            c_idx = idx_cpu[b]
            gathered_k = self.cpu_k_store[layer_idx, b, :, c_idx].reshape(
                self.cfg.num_kv_heads, k_chunks * self.cfg.chunk_size, self.cfg.head_dim
            )
            gathered_v = self.cpu_v_store[layer_idx, b, :, c_idx].reshape(
                self.cfg.num_kv_heads, k_chunks * self.cfg.chunk_size, self.cfg.head_dim
            )
            dst0 = self.restored_offset
            dst1 = dst0 + k_chunks * self.cfg.chunk_size
            if self.copy_stream is not None:
                with torch.cuda.stream(self.copy_stream):
                    self.k_buf[layer_idx, b, :, dst0:dst1, :].copy_(
                        gathered_k, non_blocking=True
                    )
                    self.v_buf[layer_idx, b, :, dst0:dst1, :].copy_(
                        gathered_v, non_blocking=True
                    )
            else:
                self.k_buf[layer_idx, b, :, dst0:dst1, :].copy_(gathered_k)
                self.v_buf[layer_idx, b, :, dst0:dst1, :].copy_(gathered_v)

        if layer_idx == 0:
            dst0 = self.restored_offset
            dst1 = dst0 + k_chunks * self.cfg.chunk_size
            self.valid_mask[:, dst0:dst1] = True

    def sync_offload_stream(self) -> None:
        if self.copy_stream is not None:
            torch.cuda.current_stream().wait_stream(self.copy_stream)

    def append_recent_token(
        self, layer_idx: int, k_tok: torch.Tensor, v_tok: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ring-buffer write for the newest decoded token (CUDA Graph safe)."""
        slot = self.recent_offset + self.recent_write_ptr
        self.k_buf[layer_idx, :, :, slot : slot + 1, :].copy_(k_tok)
        self.v_buf[layer_idx, :, :, slot : slot + 1, :].copy_(v_tok)
        if layer_idx == 0:
            self.valid_mask[:, slot] = True
            self.recent_write_ptr = (self.recent_write_ptr + 1) % self.cfg.recent_window
            self.recent_count = min(self.recent_count + 1, self.cfg.recent_window)
        return self.k_buf[layer_idx], self.v_buf[layer_idx]

    def gpu_memory_bytes(self) -> int:
        return (
            self.k_buf.numel()
            + self.v_buf.numel()
            + self.chunk_signatures.numel()
        ) * self.k_buf.element_size()
