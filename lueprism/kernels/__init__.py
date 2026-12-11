"""Triton fused kernels for PHOTON (with automatic PyTorch fallback)."""

import os

if os.environ.get("LUEPRISM_DISABLE_TRITON", "").strip().lower() in ("1", "true", "yes"):
    triton = None
    tl = None
    HAS_TRITON = False
else:
    try:
        import triton
        import triton.language as tl

        HAS_TRITON = True
    except Exception:
        triton = None
        tl = None
        HAS_TRITON = False
