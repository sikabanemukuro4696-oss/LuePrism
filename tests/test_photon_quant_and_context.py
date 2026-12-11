"""Joint Benchmark:
  Part A: PHOTON-Protected Quantization (BF16 vs Naive RTN INT4 vs AWQ Asym INT4 vs PHOTON-Mixed FP8/INT4)
  Part B: PHOTON-Native 16-Token Chunk-Aligned Context Engineering on 17K Complex Long-Context Suite
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.core.photon_context import PhotonContextBuilder
from tests.test_complex_long_context import FILLER

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def part_a_quantization_intelligence() -> None:
    print("=========================================================================")
    print("PART A: PHOTON-Protected Quantization Intelligence Benchmark (Qwen2.5-1.5B)")
    print("=========================================================================")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    eval_text = (
        "In quantum error correction, surface codes encode logical qubits across a two-dimensional "
        "lattice of physical qubits using local stabilizer measurements. When syndrome extraction "
        "detects bit-flip or phase-flip errors, minimum-weight perfect matching decoders infer the "
        "most probable recovery operator in real time. Lowering physical gate error rates below the "
        "fault-tolerance threshold exponentially suppresses logical failure rates as code distance grows. "
        "Similarly, in large language model quantization, preserving high-salience activation channels "
        "and retrieval-critical layers prevents catastrophic perplexity spikes at 4-bit precision. "
    ) * 4
    eval_ids = tok(eval_text, return_tensors="pt", truncation=True, max_length=512).input_ids.to("cuda")
    gen_ids = tok("The future of high-speed local LLM inference engines is", return_tensors="pt").input_ids.to("cuda")

    modes = [
        ("BF16 (Oracle)", "bf16"),
        ("Naive RTN Sym INT4 (g=128)", "int4_rtn"),
        ("AWQ Asym INT4 (g=64)", "int4_awq"),
        ("PHOTON-Mixed (FP8 Ret + AWQ INT4)", "photon_mixed"),
    ]
    ppls = {}
    for label, mode in modes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dec = LuePrismNativeHFDecoder(
            MODEL_ID,
            max_seq_len=1024,
            quant=mode,
            device="cuda",
            use_cuda_graph=False,
            adapter_dir=str(ADAPTER_DIR),
        )
        ppl = dec.eval_ppl(eval_ids)
        out, _ = dec.generate_greedy(gen_ids, max_new_tokens=28)
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        sample = tok.decode(out[0][:24], skip_special_tokens=True).replace("\n", " ")
        ppls[mode] = ppl
        print(f"  {label:35s} | PPL={ppl:6.3f} | VRAM={vram_gb:.2f} GB | {sample!r}")
        del dec
        gc.collect()
        torch.cuda.empty_cache()

    rtn_gap = ppls["int4_rtn"] - ppls["bf16"]
    mix_gap = ppls["photon_mixed"] - ppls["bf16"]
    awq_gap = ppls["int4_awq"] - ppls["bf16"]
    print(f"\n  [Summary] PPL Degradation vs BF16:")
    print(f"    Naive RTN INT4 : +{rtn_gap:.3f}")
    print(f"    AWQ Asym INT4  : +{awq_gap:.3f} ({(1 - awq_gap/max(1e-6, rtn_gap))*100:.1f}% less degradation)")
    print(f"    PHOTON-Mixed   : +{mix_gap:.3f} ({(1 - mix_gap/max(1e-6, rtn_gap))*100:.1f}% less degradation)")
    assert ppls["photon_mixed"] < ppls["int4_rtn"], "PHOTON-Mixed must beat Naive RTN INT4 PPL!"
    assert ppls["int4_awq"] < ppls["int4_rtn"], "AWQ Asym INT4 must beat Naive RTN INT4 PPL!"
    print("  [PASS] Part A: PHOTON-Protected Quantization")


def _run_ids(model, tok, ids: torch.Tensor, cache: LuePrismPluginCache, max_new: int = 64) -> str:
    device = ids.device
    seq_len = ids.shape[1]
    with torch.inference_mode():
        pos = 0
        prefill_end = seq_len - 1
        while pos < prefill_end:
            end = min(pos + 2048, prefill_end)
            act = cache.get_seq_length()
            _ = model(
                input_ids=ids[:, pos:end],
                past_key_values=cache,
                position_ids=torch.arange(pos, end, device=device).unsqueeze(0),
                cache_position=torch.arange(act, act + (end - pos), device=device),
                use_cache=True,
            )
            pos = end
        cache.refresh_restored()
        act = cache.get_seq_length()
        out = model(
            input_ids=ids[:, -1:],
            past_key_values=cache,
            position_ids=torch.tensor([[seq_len - 1]], device=device),
            cache_position=torch.tensor([act], device=device),
            use_cache=True,
        )
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(nxt.item())]
        cur_pos = seq_len
        for _ in range(max_new - 1):
            if int(nxt.item()) == tok.eos_token_id:
                break
            act = cache.get_seq_length()
            out = model(
                input_ids=nxt,
                past_key_values=cache,
                position_ids=torch.tensor([[cur_pos]], device=device),
                cache_position=torch.tensor([act], device=device),
                use_cache=True,
            )
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(int(nxt.item()))
            cur_pos += 1
    return tok.decode(gen, skip_special_tokens=True).strip()


def part_b_photon_context_engineering() -> None:
    print("\n=========================================================================")
    print("PART B: PHOTON-Native 16t-Aligned Context Engineering (17K Complex Suite)")
    print("=========================================================================")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    builder = PhotonContextBuilder(tok, chunk_size=16, sink_tokens=16)

    sys_p = "You are a precise analytical assistant. Copy codes and identifiers verbatim from the records.\n"
    suite = [
        (
            "Task 1: 3-Needle Multi-Entity (17K)",
            [
                (FILLER * 100, False),
                ("[RECORD 1]: Project Alpha verification code is ALPHA-301.", True),
                (FILLER * 150, False),
                ("[RECORD 2]: Project Beta verification code is BETA-604.", True),
                (FILLER * 150, False),
                ("[RECORD 3]: Project Gamma verification code is GAMMA-908.", True),
                (FILLER * 100, False),
            ],
            "Question: List ALL THREE verification codes for Project Alpha, Project Beta, and Project Gamma.\nAnswer:",
            ["ALPHA-301", "BETA-604", "GAMMA-908"],
        ),
        (
            "Task 2: Multi-Hop Tracing (17K)",
            [
                (FILLER * 80, False),
                ("[ASSIGNMENT LOG]: Codename FALCON is assigned to Lead Engineer Sato.", True),
                (FILLER * 160, False),
                ("[FACILITY LOG]: Lead Engineer Sato manages Facility DELTA-7.", True),
                (FILLER * 160, False),
                ("[SECURITY LOG]: Facility DELTA-7 emergency key is KRONOS-8842.", True),
                (FILLER * 100, False),
            ],
            "Question: Step-by-step, who is assigned to Codename FALCON, which facility do they manage, and what is that facility's emergency key?\nAnswer:",
            ["Sato", "DELTA-7", "KRONOS-8842"],
        ),
        (
            "Task 3: Temporal Override (17K)",
            [
                (FILLER * 100, False),
                ("[CONFIG v1]: Initial production server port was set to 4010.", True),
                (FILLER * 170, False),
                ("[CONFIG v2]: Update 1 changed the production server port to 7020.", True),
                (FILLER * 140, False),
                ("[CONFIG v3 - FINAL]: Final Update changed the production server port to 9085.", True),
                (FILLER * 90, False),
            ],
            "Question: Looking at all configuration updates above, what is the FINAL updated production server port number?\nAnswer:",
            ["9085"],
        ),
    ]

    tot_hits, tot_max = 0, 0
    for name, segs, q, targets in suite:
        packed = builder.build(sys_p, segs, q, entity_anchor_cue=True, device="cuda")
        cache = LuePrismPluginCache.from_adapter(
            ADAPTER_DIR, config=model.config, device="cuda",
            enable_cpu_offload=True, complex_routing=True, hop_depth=2,
            num_sub_queries=4, expand_top_neighbors=2, restored_top_k_chunks=8,
        )
        ans = _run_ids(model, tok, packed.input_ids, cache, max_new=64)
        hits = sum(1 for t in targets if t in ans)
        tot_hits += hits
        tot_max += len(targets)
        print(f"  [{name}] {hits}/{len(targets)} | seq={packed.input_ids.shape[1]} | aligned_spans={packed.aligned_record_spans} | KV={cache.gpu_kv_bytes()/(1024*1024):.1f} MB")
        print(f"    Ans: {ans[:150]!r}")

    print(f"\n  [Summary] PHOTON-Native Context 17K Score: {tot_hits} / {tot_max} ({tot_hits/tot_max*100:.1f}%)")
    assert tot_hits >= 6, f"Expected >= 6/7, got {tot_hits}/{tot_max}"
    print("  [PASS] Part B: PHOTON-Native Context Engineering")


if __name__ == "__main__":
    part_a_quantization_intelligence()
    part_b_photon_context_engineering()
    print("\n=== JOINT QUANTIZATION + CONTEXT VERIFICATION: ALL PASS ===")
