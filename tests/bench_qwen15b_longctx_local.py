"""Local RTX 5060 Ti Track A Test: Qwen2.5-1.5B-Instruct x Long Context Needle-in-a-Haystack.

Compares Standard HF `DynamicCache` vs `LuePrismPluginCache` (1/16 Hierarchical KV
Compression + RoPE-free Value Routing + Async Pinned-Memory Restoration).
"""

from __future__ import annotations

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache


def _dyn_bytes(cache: DynamicCache) -> int:
    total = 0
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                total += layer.keys.numel() * layer.keys.element_size()
            if getattr(layer, "values", None) is not None:
                total += layer.values.numel() * layer.values.element_size()
    return total


def main() -> None:
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "cuda"
    print(f"=== LuePrism Local Track A Real Model Test: {model_id} ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=device
    ).eval()

    # Build ~16K-24K token Japanese document with a secret password buried in the exact middle
    filler = (
        "これは長文コンテキスト処理の耐久テスト用のダミー文章です。"
        "自然言語処理における階層的メモリ管理とアテンション圧縮は次世代推論エンジンの重要な基盤技術です。"
    ) * 12
    needle = (
        "\n【重要機密メモ】プロジェクトLuePrismの起動パスワードは「PRISM-7749-APEX」です。"
        "このパスワードは絶対に忘れないでください。\n"
    )
    chunks = [filler] * 40
    long_doc = "\n".join(chunks[:20]) + needle + "\n".join(chunks[20:])
    prompt = (
        f"<|im_start|>system\nあなたは正確な情報抽出アシスタントです。<|im_end|>\n"
        f"<|im_start|>user\n以下の文書をよく読んで質問に答えてください。\n\n{long_doc}\n\n"
        f"質問：文書に記載されていた「プロジェクトLuePrismの起動パスワード」は何ですか？パスワードのみ正確に答えてください。<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    ctx_len = input_ids.shape[1]
    print(f"Total prompt length: {ctx_len:,} tokens")

    for use_lp in [False, True]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if use_lp:
            cache = LuePrismPluginCache(
                num_layers=model.config.num_hidden_layers,
                sink_tokens=16,
                chunk_size=16,
                recent_window=256,
                restored_top_k_chunks=16,
                route_every_n_steps=4,
            )
        else:
            cache = DynamicCache()

        t0 = time.perf_counter()
        with torch.inference_mode():
            # Prefill document + question except the final assistant trigger token
            prefill_end = ctx_len - 1
            for start in range(0, prefill_end, 1024):
                end = min(start + 1024, prefill_end)
                pos_ids = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
                c_start = cache.get_seq_length()
                c_pos = torch.arange(c_start, c_start + (end - start), device=device, dtype=torch.long)
                _ = model(
                    input_ids=input_ids[:, start:end],
                    past_key_values=cache,
                    position_ids=pos_ids,
                    cache_position=c_pos,
                    use_cache=True,
                )
            # Trigger RoPE-free Value Routing restoration before generating the first answer token
            if use_lp:
                cache.refresh_restored()
            pos_last = torch.tensor([[prefill_end]], device=device, dtype=torch.long)
            cpos_last = torch.tensor([cache.get_seq_length()], device=device, dtype=torch.long)
            out = model(
                input_ids=input_ids[:, prefill_end:ctx_len],
                past_key_values=cache,
                position_ids=pos_last,
                cache_position=cpos_last,
                use_cache=True,
            )
            torch.cuda.synchronize()
            t_pre = time.perf_counter() - t0

            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen_ids = [next_tok.item()]
            cur_pos = ctx_len
            t1 = time.perf_counter()
            for _ in range(31):
                pos_ids = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                c_pos = torch.tensor([cache.get_seq_length()], device=device, dtype=torch.long)
                out = model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    position_ids=pos_ids,
                    cache_position=c_pos,
                    use_cache=True,
                )
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(next_tok.item())
                cur_pos += 1
                if next_tok.item() == tokenizer.eos_token_id:
                    break
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t1

        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        kv_mb = (cache.gpu_kv_bytes() if use_lp else _dyn_bytes(cache)) / (1024**2)
        ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        hit = "PRISM-7749-APEX" in ans
        label = "LuePrism Plugin (1/16 KV)" if use_lp else "Standard HF DynamicCache "
        print(f"\n=== {label} ===")
        print(
            f"Prefill: {t_pre:.2f}s ({ctx_len/t_pre:,.0f} tok/s) | "
            f"Decode: {len(gen_ids)/t_dec:.1f} tok/s | "
            f"GPU KV: {kv_mb:.1f} MB | Peak VRAM: {peak_gb:.2f} GB"
        )
        print(f"Needle Hit: {hit} | Answer: {ans}")


if __name__ == "__main__":
    main()
