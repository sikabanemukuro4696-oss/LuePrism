"""Local 8GB RTX 5060 Ti Test: Llama-3.2-3B-Instruct (6.4GB BF16) x 32K & 64K Long Context.

With only ~1.6 GB VRAM headroom after loading the 6.4 GB BF16 weights,
Standard HF `DynamicCache` hits 8GB VRAM wall at 32K, while `LuePrismPluginCache`
compresses KV 1/16 and retrieves the hidden password via RoPE-free Value Routing.
"""

from __future__ import annotations

import gc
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


def run_trial(model, tokenizer, input_ids: torch.Tensor, use_lp: bool, max_prefill_sec: float = 40.0) -> None:
    device = input_ids.device
    ctx_len = input_ids.shape[1]
    label = "LuePrism Plugin (1/16 KV)" if use_lp else "Standard HF DynamicCache "

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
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
            prefill_end = ctx_len - 1
            for start in range(0, prefill_end, 512):
                if (time.perf_counter() - t0) > max_prefill_sec:
                    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    print(
                        f"  [{label}] *** ABORTED: Prefill > {max_prefill_sec:.0f}s "
                        f"(8GB VRAM thrashing at {start:,}/{ctx_len:,} tok, Peak {peak_gb:.2f} GB) ***",
                        flush=True,
                    )
                    del cache
                    return
                end = min(start + 512, prefill_end)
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
        print(
            f"  [{label}] Prefill: {t_pre:5.2f}s ({ctx_len/t_pre:7,.0f} tok/s) | "
            f"Dec: {len(gen_ids)/t_dec:5.1f} tok/s | GPU KV: {kv_mb:6.1f} MB | "
            f"Peak VRAM: {peak_gb:.2f} GB | Needle Hit: {hit}",
            flush=True,
        )
        print(f"    Answer: {ans}", flush=True)
        del cache
    except torch.OutOfMemoryError:
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"  [{label}] *** CUDA OUT OF MEMORY (Peak VRAM hit {peak_gb:.2f} GB) ***", flush=True)
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    model_id = "unsloth/Llama-3.2-3B-Instruct"
    device = "cuda"
    print(f"=== LuePrism 32K & 64K Challenge: {model_id} ({torch.cuda.get_device_name(0)}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=device
    ).eval()

    filler = (
        "これは長文コンテキスト処理の耐久テスト用のダミー文章です。"
        "自然言語処理における階層的メモリ管理とアテンション圧縮は次世代推論エンジンの重要な基盤技術です。"
    ) * 12
    needle = (
        "\n【重要機密メモ】プロジェクトLuePrismの起動パスワードは「PRISM-7749-APEX」です。"
        "このパスワードは絶対に忘れないでください。\n"
    )

    for target_name, n_chunks in [("32K", 44), ("64K", 88)]:
        half = n_chunks // 2
        chunks = [filler] * n_chunks
        long_doc = "\n".join(chunks[:half]) + needle + "\n".join(chunks[half:])
        messages = [
            {"role": "system", "content": "あなたは正確な情報抽出アシスタントです。"},
            {
                "role": "user",
                "content": (
                    f"以下の文書をよく読んで質問に答えてください。\n\n{long_doc}\n\n"
                    "質問：文書に記載されていた「プロジェクトLuePrismの起動パスワード」は何ですか？パスワードのみ正確に答えてください。"
                ),
            },
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        print(f"\n--- Target {target_name} (Actual length: {input_ids.shape[1]:,} tokens) ---", flush=True)
        run_trial(model, tokenizer, input_ids, use_lp=True, max_prefill_sec=90.0)
        run_trial(model, tokenizer, input_ids, use_lp=False, max_prefill_sec=35.0)


if __name__ == "__main__":
    main()
