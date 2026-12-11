"""Verification & RTX 5060 Ti Speed Benchmark for Hoshiakari-Bridge PHOTON Translator."""

from __future__ import annotations

import torch

from lueprism.models.hoshiakari_translator import (
    EntitySafePreprocessor,
    HoshiakariTranslateConfig,
    HoshiakariTranslator,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print("=== [1] Zero-Corruption Entity / Code / Number Protector ===")
    sample = (
        "Das Papier arXiv:2603.11284 zeigt, dass MED-RX100 bei 480億円 und 12.5% "
        "mit `x = y * 2` und ```python\ndef f(a): return a + 1\n``` funktioniert."
    )
    masked, mapping = EntitySafePreprocessor.protect(sample)
    restored = EntitySafePreprocessor.restore(masked, mapping)
    print(f"  Protected {len(mapping)} entities -> exact bit-for-bit restore: {restored == sample}")
    assert restored == sample and len(mapping) >= 5

    print(f"\n=== [2] Hoshiakari-Bridge PHOTON Translator on {device.upper()} ===")
    cfg = HoshiakariTranslateConfig()
    model = HoshiakariTranslator(cfg).to(device=device, dtype=dtype)
    ps = model.parameter_summary()
    print(
        f"  Total={ps['total_params_m']:.1f}M params "
        f"(core={ps['core_compute_m']:.1f}M, src_emb={ps['src_embed_m']:.1f}M, tgt_emb={ps['tgt_embed_m']:.1f}M) "
        f"| BF16={ps['bf16_mb']:.0f}MB | INT4={ps['int4_mb']:.0f}MB | 1.58-bit={ps['ternary_158bit_mb']:.0f}MB"
    )

    src_ids = torch.randint(0, cfg.src_vocab_size, (1, 1024), device=device)

    # Direct L2 Latent Bridge check (Zero-Copy into Hoshiakari-1B L2!)
    with torch.no_grad():
        l2_bridge = model.encode_to_hoshiakari_l2(src_ids)
    print(f"  Direct L2 Latent Bridge: src={tuple(src_ids.shape)} -> Hoshiakari L2={tuple(l2_bridge.shape)}")
    assert tuple(l2_bridge.shape) == (1, 256, cfg.d_hoshiakari_l2)

    # Warmup + Real RTX 5060 Ti Parallel-4 Translation Benchmark (1,024 src -> 128 tgt tokens)
    for _ in range(3):
        _, _ = model.translate_parallel4(src_ids, target_lang_id=1, max_new_chunks=32)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    out_ids, stats = model.translate_parallel4(src_ids, target_lang_id=1, max_new_chunks=32)
    peak_mb = (torch.cuda.max_memory_allocated() / 1024**2) if device == "cuda" else 0.0
    print(
        f"  Translate (1,024 src -> {stats['gen_tokens']} tgt tok): "
        f"Encode={stats['encode_ms']:.2f} ms (L2={stats['enc_l2_slots']} slots, 4x compressed) "
        f"| Decode={stats['decode_ms']:.2f} ms -> **{stats['decode_tps']:.1f} tok/s** "
        f"| Peak VRAM={peak_mb:.1f} MB"
    )
    assert out_ids.shape == (1, 128)
    print("\nALL HOSHIAKARI-BRIDGE PHOTON TRANSLATOR TESTS PASSED!")


if __name__ == "__main__":
    main()
