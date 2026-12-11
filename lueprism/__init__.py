"""LuePrism — Unified High-Performance Inference Engine for PHOTON.

Supports both:
1. Native PHOTON architecture (arXiv:2512.20687: Bottom-up Encoder, Top-level AR,
   Top-down Context Converter, HierGen & RecGen).
2. Plugin PHOTON architecture (Frozen HF Transformer + 1/16 Hierarchical KV
   Compression, RoPE-free Value Routing, and Async Pinned-Memory Offloading).
"""

__version__ = "0.1.0"
