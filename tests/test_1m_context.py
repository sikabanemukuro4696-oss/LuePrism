"""HISTORIC GAUNTLET: 256K -> 512K -> 1,000,000 (1M) Tokens on a Single 8GB RTX 5060 Ti!

Uses:
  - 6-Tier Bounded PHOTON KV (`Sink + L0_PIN + L4 (1/256->1/1024) + L3 (1/64) + L2 (1/16) + Restored + Recent`)
  - Information-Density Filter (`info_keep_ratio=0.15`) cutting 1M GPU signatures & CPU INT8 RAM by 6.7x!
  - Zero-VRAM On-the-Fly Dynamic-NTK RoPE inside `LuePrismNativeHFDecoder`
  - 1-Graph Static CUDA Decode even at 1,000,000 tokens!
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.core.photon_context import PhotonContextEnvelope

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def build_target_len_ids(tok, target_tokens: int, device: str = "cuda"):
    """Fast O(1) token-level construction of a 256K/512K/1M 4-Channel PHOTON context."""
    filler_txt = (
        "Telemetry archive entry: regional distributed nodes across zones 1 through 8 reported "
        "stable thermal envelopes, nominal packet throughput, and balanced storage replication. \n"
    )
    filler_ids = tok.encode(filler_txt, add_special_tokens=False)
    sys_ids = tok.encode("You are a precise assistant. Answer verbatim from <PIN> records.\n", add_special_tokens=False)
    while len(sys_ids) < 16:
        sys_ids.append(filler_ids[-1])
    if len(sys_ids) % 16 != 0:
        sys_ids.extend([filler_ids[-1]] * (16 - len(sys_ids) % 16))

    pin1 = tok.encode('<PIN key="vault_key"> The secret 1M vault key is MILLION-7749-APEX. </PIN>\n', add_special_tokens=False)
    pin2 = tok.encode('<PIN key="server_port"> The active server port is 9085. </PIN>\n', add_special_tokens=False)
    for p in (pin1, pin2):
        if len(p) % 16 != 0:
            p.extend([filler_ids[-1]] * (16 - len(p) % 16))

    q_ids = tok.encode(
        "\nQuestion: What is the exact secret 1M vault key and the active server port?\nAnswer:",
        add_special_tokens=False,
    )

    # Put 50% filler before needles, 50% filler after needles (true middle-of-1M retrieval!)
    body_budget = target_tokens - len(sys_ids) - len(pin1) - len(pin2) - len(q_ids)
    half_budget = (body_budget // 2 // 16) * 16
    rep = (half_budget // len(filler_ids)) + 1
    half_filler = (filler_ids * rep)[:half_budget]

    # Assemble: [sys] + [half_filler] + [pin1] + [pin2] + [half_filler] + [q]
    p1_start = len(sys_ids) + len(half_filler)
    p1_end = p1_start + len(pin1)
    p2_start = p1_end
    p2_end = p2_start + len(pin2)

    all_ids = sys_ids + half_filler + pin1 + pin2 + half_filler + q_ids
    return torch.tensor([all_ids], dtype=torch.long, device=device), [(p1_start, p1_end), (p2_start, p2_end)]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    print(f"=== LuePrism 1,000,000 (1M) Token Gauntlet on {torch.cuda.get_device_name(0)} ===")
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=2048,
        quant="bf16",
        device="cuda",
        use_cuda_graph=True,
    )
    # Warmup graph capture
    _ = dec.generate_greedy(tok("Warmup", return_tensors="pt").input_ids.to("cuda"), max_new_tokens=8)

    for target_len in [262_144, 524_288, 1_000_000]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        ids, pin_spans = build_target_len_ids(tok, target_len, device="cuda")
        actual_len = ids.shape[1]
        full_kv_gb = (actual_len * 28 * 2 * 2 * 128 * 2) / (1024 ** 3)

        cache = LuePrismPluginCache.from_adapter(
            ADAPTER_DIR,
            num_layers=dec.n_layers,
            device="cuda",
            enable_cpu_offload=True,
            int8_cpu_offload=True,
            pyramid_l2_window=256,
            pyramid_l3_window=256,
            pyramid_l4_window=384,
            info_keep_ratio=0.15,
            complex_routing=True,
            hop_depth=2,
            num_sub_queries=4,
            expand_top_neighbors=2,
            restored_top_k_chunks=8,
        )
        cache.set_pin_ranges(pin_spans)

        out_ids, t_pre, dec_tps = dec.generate_long_photon(
            ids, cache, max_new_tokens=48, prefill_chunk=2048, eos_token_id=tok.eos_token_id
        )
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        gpu_kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
        active_slots = cache.get_seq_length()
        ans = tok.decode(out_ids[0], skip_special_tokens=True).strip()
        hit = ("MILLION-7749-APEX" in ans) and ("9085" in ans)
        kv_red = (1.0 - (gpu_kv_mb / 1024.0) / full_kv_gb) * 100.0

        print(
            f"\n[{actual_len:>9,d} tok] Hit={hit} | Prefill={t_pre:5.1f}s ({actual_len/t_pre:7.0f} tok/s) | "
            f"1-Graph Dec={dec_tps:5.1f} tok/s\n"
            f"  Active Graph Slots: {active_slots:4d} | GPU KV: {gpu_kv_mb:6.1f} MB vs Full {full_kv_gb:5.2f} GB (-{kv_red:.2f}%!) | Peak VRAM: {vram_gb:.2f} GB\n"
            f"  Answer: {ans!r}",
            flush=True,
        )
        assert hit, f"Failed recall at {actual_len:,} tokens! Got: {ans!r}"

        del cache, ids, out_ids
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== 256K -> 512K -> 1,000,000 (1M) TOKEN GAUNTLET ON 8GB GPU: ALL PASS!! ===")


if __name__ == "__main__":
    main()
