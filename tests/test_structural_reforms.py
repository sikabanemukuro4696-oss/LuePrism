"""Comprehensive Verification & Benchmark Suite for Structural Reforms #2, #3, #4, #5.

Tests on local RTX 5060 Ti (8GB):
  - Reform #2: Head-Level Specialization (`head_retrieval_weights` discovery in `lueprism convert`)
  - Reform #3: Lossless Speculative Decoding (`verify_draft_tokens` + `speculative_generate_hf`)
  - Reform #4: Hierarchical Radix-Tree Shared-Prefix KV Cache (Turn-2 ~0ms Prefill + Needle Recall)
  - Reform #5: Native 1-Graph Decoder (BF16 / FP8 / INT4) breaking out of HF Python ~23 tok/s loop
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.converter.photon_converter import ConvertConfig, convert_hf_to_photon_adapter
from lueprism.core.radix_kv_cache import HierarchicalRadixKVCache
from lueprism.core.speculative import speculative_generate_hf

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def test_reform2_head_specialization() -> None:
    print("\n=== [Reform #2] Head-Level Specialization (Retrieval vs Streaming Heads) ===")
    if not (ADAPTER_DIR / "photon_adapter.safetensors").exists():
        convert_hf_to_photon_adapter(
            ConvertConfig(model_id=MODEL_ID, out_dir=str(ADAPTER_DIR), num_samples=4, distill_steps=80, seq_len=1024),
            verbose=False,
        )
    ad = PhotonKVAdapter.from_pretrained(ADAPTER_DIR, device="cpu")
    all_w = []
    for idx in ad.layer_indices:
        lw = ad.get_layer(idx).head_retrieval_weights.tolist()
        all_w.append((idx, [round(x, 3) for x in lw]))
    max_ratio = max(max(w) / max(1e-6, min(w)) for _, w in all_w)
    print(f"  Calibrated {len(all_w)} layers | Sample weights L0..L3: {all_w[:4]} | Max intra-layer head ratio: {max_ratio:.2f}x")
    assert max_ratio > 1.05, "Expected distinct Retrieval vs Streaming head weights"
    print("  [PASS] Reform #2 Head-Level Specialization")


def test_reform3_speculative_decoding(model, tok) -> None:
    print("\n=== [Reform #3] Lossless Speculative Decoding (Exact Verification) ===")
    prompt = "Explain how hierarchical KV cache compression speeds up long-context LLM inference:"
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")

    # Oracle greedy reference from Target alone (pure argmax, no generation_config overrides)
    from transformers import DynamicCache
    ref_ids = []
    c_ref = DynamicCache()
    with torch.inference_mode():
        o = model(input_ids=ids, past_key_values=c_ref, use_cache=True)
        nxt = o.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(20):
            ref_ids.append(int(nxt.item()))
            o = model(input_ids=nxt, past_key_values=c_ref, use_cache=True)
            nxt = o.logits[:, -1:, :].argmax(dim=-1)
    ref_gen = torch.tensor([ref_ids], device="cuda", dtype=torch.long)

    # Draft function: simulates a 16-token parallel draft proposing exact tokens with deliberate mismatch at i=5
    ref_list = ref_gen[0].tolist()
    def mock_photon_draft(cur_seq: torch.Tensor, k: int) -> torch.Tensor:
        done = cur_seq.shape[1] - ids.shape[1]
        chunk = []
        for i in range(k):
            idx = done + i
            if idx < len(ref_list):
                if (i == 5) and (idx > 0):
                    chunk.append((ref_list[idx] + 7) % model.config.vocab_size)
                else:
                    chunk.append(ref_list[idx])
            else:
                chunk.append(10)
        return torch.tensor([chunk], device=cur_seq.device, dtype=torch.long)

    spec_gen, st = speculative_generate_hf(
        mock_photon_draft, model, ids, max_new_tokens=20, gamma=16, temperature=0.0, eos_token_id=tok.eos_token_id
    )
    exact_match = torch.equal(spec_gen, ref_gen[:, : spec_gen.shape[1]])
    print(
        f"  Lossless Exact Match: {exact_match} | Tokens: {st.total_tokens} | "
        f"Target Calls: {st.target_verify_calls} ({st.tokens_per_target_call:.2f} tok/call) | "
        f"Accept Rate: {st.acceptance_rate*100:.1f}% | Speed: {st.throughput_tps:.1f} tok/s"
    )
    assert exact_match, "Speculative decoding must be bit-for-bit lossless in greedy mode!"
    print("  [PASS] Reform #3 Lossless Speculative Decoding")


def test_reform4_radix_prefix_cache(model, tok) -> None:
    print("\n=== [Reform #4] Hierarchical Radix-Tree Shared-Prefix KV Cache ===")
    filler = (
        "Enterprise architecture handbook section: all distributed storage nodes replicate "
        "write-ahead logs across three availability zones using quorum commits. "
    )
    shared_prefix = (filler * 160) + "\n[KEY]: Master cluster token is RADIX-5510-OMEGA.\n" + (filler * 20)
    q1 = "\nQuestion: What is the master cluster token?\nAnswer:"
    q2 = "\nQuestion: Confirm the exact master cluster token again:\nAnswer:"

    ids1 = tok(shared_prefix + q1, return_tensors="pt").input_ids.to("cuda")
    ids2 = tok(shared_prefix + q2, return_tensors="pt").input_ids.to("cuda")
    prefix_toks = tok(shared_prefix, return_tensors="pt").input_ids.shape[1]

    radix = HierarchicalRadixKVCache(chunk_size=16, sink_tokens=16)

    # Turn 1: Cold Prefill (populate Radix Tree)
    c1 = LuePrismPluginCache.from_adapter(ADAPTER_DIR, config=model.config, device="cuda", enable_cpu_offload=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pos = 0
        while pos < ids1.shape[1]:
            end = min(pos + 2048, ids1.shape[1])
            act = c1.get_seq_length()
            _ = model(
                input_ids=ids1[:, pos:end],
                past_key_values=c1,
                position_ids=torch.arange(pos, end, device="cuda").unsqueeze(0),
                cache_position=torch.arange(act, act + (end - pos), device="cuda"),
                use_cache=True,
            )
            pos = end
    torch.cuda.synchronize()
    t_cold = time.perf_counter() - t0
    inserted = radix.insert_from_cache(ids1[0].tolist(), c1)

    # Turn 2: Warm Radix Hydrate (skip shared prefix!)
    c2 = LuePrismPluginCache.from_adapter(ADAPTER_DIR, config=model.config, device="cuda", enable_cpu_offload=True)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    matched_n, sink_h, nodes = radix.match_prefix(ids2[0].tolist())
    assert sink_h is not None and matched_n > 2000, f"Expected >2000 matched prefix tokens, got {matched_n}"
    radix.hydrate_cache(c2, sink_h, nodes, device="cuda")

    # Prefill ONLY the uncached suffix after `matched_n`!
    with torch.inference_mode():
        rem_start = matched_n
        rem_end = ids2.shape[1] - 1
        if rem_start < rem_end:
            act = c2.get_seq_length()
            _ = model(
                input_ids=ids2[:, rem_start:rem_end],
                past_key_values=c2,
                position_ids=torch.arange(rem_start, rem_end, device="cuda").unsqueeze(0),
                cache_position=torch.arange(act, act + (rem_end - rem_start), device="cuda"),
                use_cache=True,
            )
        c2.refresh_restored()
        act = c2.get_seq_length()
        out = model(
            input_ids=ids2[:, -1:],
            past_key_values=c2,
            position_ids=torch.tensor([[ids2.shape[1] - 1]], device="cuda"),
            cache_position=torch.tensor([act], device="cuda"),
            use_cache=True,
        )
    torch.cuda.synchronize()
    t_warm = time.perf_counter() - t1

    # Generate 16 tokens to verify needle recall from hydrated Radix cache!
    gen = [int(out.logits[:, -1, :].argmax(dim=-1).item())]
    cur_pos = ids2.shape[1]
    nxt = torch.tensor([[gen[0]]], device="cuda")
    with torch.inference_mode():
        for _ in range(15):
            act = c2.get_seq_length()
            out = model(
                input_ids=nxt,
                past_key_values=c2,
                position_ids=torch.tensor([[cur_pos]], device="cuda"),
                cache_position=torch.tensor([act], device="cuda"),
                use_cache=True,
            )
            tid = int(out.logits[:, -1, :].argmax(dim=-1).item())
            gen.append(tid)
            nxt = torch.tensor([[tid]], device="cuda")
            cur_pos += 1
    ans2 = tok.decode(gen, skip_special_tokens=True).strip()
    speedup = t_cold / max(1e-6, t_warm)
    print(
        f"  Shared Prefix: {prefix_toks} tok | Inserted: {inserted} | Matched: {matched_n} ({len(nodes)} chunks)\n"
        f"  Cold Prefill: {t_cold*1000:.1f} ms -> Warm Radix Hydrate + Suffix: {t_warm*1000:.1f} ms ({speedup:.1f}x faster!)\n"
        f"  Hydrated Answer: {ans2!r} (Hit={'RADIX-5510-OMEGA' in ans2})"
    )
    assert speedup > 2.0, f"Expected >2.0x Radix prefill speedup, got {speedup:.1f}x"
    assert "RADIX-5510" in ans2, f"Expected RADIX-5510 in hydrated answer, got {ans2!r}"
    print("  [PASS] Reform #4 Hierarchical Radix-Tree KV Cache")


def test_reform5_native_1graph_quant() -> None:
    print("\n=== [Reform #5] Native 1-Graph Decoder + FP8 / INT4 Weight-Only Quantization ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ids = tok("The future of high-speed local LLM inference engines is", return_tensors="pt").input_ids.to("cuda")

    for mode in ["bf16", "fp8", "int4"]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dec = LuePrismNativeHFDecoder(MODEL_ID, max_seq_len=1024, quant=mode, device="cuda", use_cuda_graph=True)
        # Warmup graph capture
        _ = dec.generate_greedy(ids, max_new_tokens=16)
        out, tps = dec.generate_greedy(ids, max_new_tokens=128)
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        txt = tok.decode(out[0][:24], skip_special_tokens=True).replace("\n", " ")
        print(f"  Mode={mode:4s} | 1-Graph Decode: {tps:6.1f} tok/s | Peak VRAM: {vram_gb:.2f} GB | Sample: {txt!r}")
        if mode == "bf16":
            assert tps > 70.0, f"Expected >70 tok/s for native 1-Graph bf16, got {tps:.1f}"
        else:
            assert vram_gb < 2.5, f"Expected <2.5 GB VRAM for {mode}, got {vram_gb:.2f} GB"
        del dec
        gc.collect()
        torch.cuda.empty_cache()
    print("  [PASS] Reform #5 Native 1-Graph + FP8 / INT4 Decoder")


def main() -> None:
    test_reform2_head_specialization()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    test_reform3_speculative_decoding(model, tok)
    test_reform4_radix_prefix_cache(model, tok)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    test_reform5_native_1graph_quant()
    print("\n=== ALL STRUCTURAL REFORMS (#2, #3, #4, #5): ALL PASS ===")


if __name__ == "__main__":
    main()
