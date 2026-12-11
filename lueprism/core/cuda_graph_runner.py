"""CUDA Graph capture and replay wrapper for zero-overhead PHOTON decode steps."""

from __future__ import annotations

from typing import Callable, Dict, Tuple
import torch


class CUDAGraphRunner:
    """Captures a fixed-shape decode callable into a CUDA Graph.

    Eliminates Python dispatch and CUDA kernel launch overhead across
    PHOTON's multi-level hierarchy (Top AR step + Context Converter + Bottom decode).
    """

    def __init__(self, fn: Callable[..., torch.Tensor], warmup_iters: int = 3) -> None:
        self.fn = fn
        self.warmup_iters = warmup_iters
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_inputs: Tuple[torch.Tensor, ...] = ()
        self._static_output: torch.Tensor | None = None
        self._captured_shapes: Tuple[Tuple[int, ...], ...] = ()

    def capture(self, *sample_inputs: torch.Tensor) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA Graph capture requires a CUDA device.")

        self._static_inputs = tuple(x.clone() for x in sample_inputs)
        self._captured_shapes = tuple(tuple(x.shape) for x in sample_inputs)

        # Warmup on a dedicated stream as required by PyTorch CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmup_iters):
                _ = self.fn(*self._static_inputs)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._static_output = self.fn(*self._static_inputs)
        torch.cuda.synchronize()

    def replay(self, *inputs: torch.Tensor) -> torch.Tensor:
        if self._graph is None or self._static_output is None:
            raise RuntimeError("Call capture() before replay().")
        for dst, src in zip(self._static_inputs, inputs):
            dst.copy_(src)
        self._graph.replay()
        return self._static_output

    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor:
        if self._graph is None:
            if torch.cuda.is_available() and all(x.is_cuda for x in inputs):
                self.capture(*inputs)
                return self.replay(*inputs)
            return self.fn(*inputs)
        return self.replay(*inputs)


class BucketedGraphPool:
    """Manages CUDA Graphs keyed by batch size for variable-batch serving."""

    def __init__(self, fn_factory: Callable[[int], Callable[..., torch.Tensor]]) -> None:
        self.fn_factory = fn_factory
        self._runners: Dict[int, CUDAGraphRunner] = {}

    def get_or_capture(self, batch_size: int, *sample_inputs: torch.Tensor) -> CUDAGraphRunner:
        if batch_size not in self._runners:
            runner = CUDAGraphRunner(self.fn_factory(batch_size))
            runner.capture(*sample_inputs)
            self._runners[batch_size] = runner
        return self._runners[batch_size]
