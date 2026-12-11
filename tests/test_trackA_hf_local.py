"""Autonomous local end-to-end test for Track A (`LuePrismPluginCache` + real HF LlamaForCausalLM).

Tests the exact same `transformers 5.x` Chunked Prefill + Decode loop used in
the Colab A100 notebook, catching any `Cache` / `cache_position` / mask errors
locally before touching Colab.
"""

from __future__ import annotations

import time
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache


def _dynamic_cache_bytes(cache: DynamicCache) -> int:
    total = 0
    for layer in cache.layers:
        if getattr(layer, "keys", None) is not None:
            total += layer.keys.numel() * layer.keys.element_size()
        if getattr(layer, "values", None) is not None:
            total += layer.values.numel() * layer.values.element_size()
    return total


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Autonomous Local Track A HF Verification ({device}) ===")

    # Real Hugging Face LlamaForCausalLM (Llama-3.1 architecture, compact size for local GPU)
    cfg = LlamaConfig(
        vocab_size=8192,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=32768,
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()

    ctx_len = 8192
    prefill_chunk = 1024
    max_new_tokens = 24
    input_ids = torch.randint(10, cfg.vocab_size, (1, ctx_len), device=device)

    for use_lueprism in [False, True]:
        torch.cuda.empty_cache()
        if use_lueprism:
            cache = LuePrismPluginCache(
                num_layers=cfg.num_hidden_layers,
                sink_tokens=16,
                chunk_size=16,
                recent_window=256,
                restored_top_k_chunks=8,
                route_every_n_steps=4,
            )
        else:
            cache = DynamicCache()

        t0 = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, ctx_len, prefill_chunk):
                end = min(start + prefill_chunk, ctx_len)
                pos = torch.arange(start, end, device=device, dtype=torch.long)
                out = model(
                    input_ids=input_ids[:, start:end],
                    past_key_values=cache,
                    cache_position=pos,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            t_pre = time.perf_counter() - t0

            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen_ids = [next_tok.item()]
            cur_pos = ctx_len
            t1 = time.perf_counter()
            for _ in range(max_new_tokens - 1):
                pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
                out = model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    cache_position=pos,
                    use_cache=True,
                )
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(next_tok.item())
                cur_pos += 1
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t1

        kv_mb = (
            cache.gpu_kv_bytes() / (1024**2)
            if use_lueprism
            else _dynamic_cache_bytes(cache) / (1024**2)
        )
        label = "LuePrismPluginCache (1/16)" if use_lueprism else "Standard HF DynamicCache  "
        print(
            f"  {label} | Ctx={ctx_len} | Prefill: {t_pre*1000:6.1f} ms | "
            f"Dec: {len(gen_ids)/t_dec:6.1f} tok/s | GPU KV: {kv_mb:6.2f} MB | Generated: {len(gen_ids)} toks"
        )
        if use_lueprism:
            assert len(gen_ids) == max_new_tokens
            assert kv_mb < raw_kv_mb * 0.25, f"Expected >75% KV reduction, got {kv_mb} vs {raw_kv_mb}"
        else:
            raw_kv_mb = kv_mb

    print("=== Track A Autonomous HF Verification: PASS ===")


if __name__ == "__main__":
    main()
