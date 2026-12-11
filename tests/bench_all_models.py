"""Unified Snapshot Benchmark Across ALL 5 Local Models on Latest LuePrism Engine.

Models tested on RTX 5060 Ti (8GB):
  1. Native PHOTON `ja-250m` (B=1 Greedy, B=1 Top-k/Top-p, B=16, B=64)
  2. Native PHOTON `ja-250m-v3-900m` (B=1 Greedy, B=16, B=64)
  3. `Qwen/Qwen2.5-1.5B-Instruct` (1-Graph BF16, 1-Graph Split-K AWQ INT4, 20K 6-Tier PHOTON KV)
  4. `unsloth/Llama-3.2-3B-Instruct` (1-Graph Split-K AWQ INT4, 20K 6-Tier PHOTON KV)
  5. `unsloth/gemma-2-2b-it` (Hybrid 6-Tier PHOTON Adapter 4K PPL & KV reduction)
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine
from lueprism.core.photon_context import PhotonContextEnvelope
from lueprism.core.sampler import SamplingParams
from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from tests.test_complex_long_context import FILLER
from tests.test_multimodel_convert import HELDOUT_TEXT, _eval_4k_ppl

BASELINE_TPS = 225.95


def bench_native_photon(name: str, model_dir: Path) -> None:
    print(f"\n=== [Native PHOTON] {name} ===", flush=True)
    ckpt = load_photon_jp_checkpoint(model_dir, device="cuda")
    for bsz in [1, 16, 64]:
        prompt = torch.randint(10, 50000, (bsz, 1024), device="cuda")
        eng = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=128, device="cuda", use_cuda_graph=True)
        _ = eng.generate(prompt, max_new_tokens=32)
        c_l2, c_l1 = eng.prefill(prompt)
        eng._carry_l2.copy_(c_l2)
        eng._carry_l1.copy_(c_l1)
        eng._out_cursor.zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            eng._graph.replay()
        torch.cuda.synchronize()
        tps = (bsz * 128) / (time.perf_counter() - t0)
        print(f"  B={bsz:2d} Greedy        : {tps:9.1f} tok/s ({tps/BASELINE_TPS:5.1f}x vs 225.95)", flush=True)
        if bsz == 1:
            cfg = SamplingParams(temperature=0.8, top_k=50, top_p=0.9, repetition_penalty=1.0)
            _ = eng.generate(prompt, max_new_tokens=64, sampling=cfg)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            _ = eng.generate(prompt, max_new_tokens=256, sampling=cfg)
            torch.cuda.synchronize()
            tps_s = 256 / (time.perf_counter() - t1)
            print(f"  B= 1 Top-k50/p0.9  : {tps_s:9.1f} tok/s ({tps_s/BASELINE_TPS:5.1f}x vs 225.95)", flush=True)
        del eng
    del ckpt
    gc.collect()
    torch.cuda.empty_cache()


def bench_hf_native_1graph(model_id: str, adapter_dir: Path, run_bf16: bool = True) -> None:
    print(f"\n=== [Track A Native 1-Graph + 6-Tier PHOTON] {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    short_ids = tok("The future of high-speed local LLM inference engines is", return_tensors="pt").input_ids.to("cuda")

    if run_bf16:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        dec_bf = LuePrismNativeHFDecoder(model_id, max_seq_len=1024, quant="bf16", device="cuda", use_cuda_graph=True)
        _ = dec_bf.generate_greedy(short_ids, max_new_tokens=8)
        torch.cuda.reset_peak_memory_stats()
        _, tps_bf = dec_bf.generate_greedy(short_ids, max_new_tokens=128)
        vram_bf = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  Short 1-Graph BF16     : {tps_bf:6.1f} tok/s | Peak VRAM: {vram_bf:.2f} GB", flush=True)
        del dec_bf; gc.collect(); torch.cuda.empty_cache()

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    dec = LuePrismNativeHFDecoder(
        model_id, max_seq_len=2048, quant="int4_awq", device="cuda", use_cuda_graph=True, adapter_dir=str(adapter_dir)
    )
    _ = dec.generate_greedy(short_ids, max_new_tokens=8)
    torch.cuda.reset_peak_memory_stats()
    out_s, tps_i4 = dec.generate_greedy(short_ids, max_new_tokens=128)
    vram_i4 = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  Short 1-Graph AWQ INT4 : {tps_i4:6.1f} tok/s | Peak VRAM: {vram_i4:.2f} GB", flush=True)

    # 20K Long-Context 6-Tier PHOTON KV inside 1-Graph AWQ INT4!
    env = PhotonContextEnvelope("You are a precise assistant. Answer accurately from <PIN> records.\n")
    env.ingest("archive", FILLER * 600)
    env.ingest("pinned", "Production server port is 4010.", slot_key="server_port")
    env.ingest("pinned", "Production server port is 9085.", slot_key="server_port")
    env.ingest("pinned", "The secret vault key is PRISM-7749-APEX.", slot_key="vault")
    env.ingest("turn", "Question: What is the production server port and the secret vault key?\nAnswer:", slot_key="__active_turn__")
    comp = env.compile(tok, device="cuda")

    cache = LuePrismPluginCache.from_adapter(
        adapter_dir, num_layers=dec.n_layers, device="cuda",
        enable_cpu_offload=True, complex_routing=True, hop_depth=2,
        num_sub_queries=4, expand_top_neighbors=2, restored_top_k_chunks=8,
    )
    cache.set_pin_ranges(comp.pin_spans)
    torch.cuda.reset_peak_memory_stats()
    out_l, t_pre, tps_20k = dec.generate_long_photon(comp.input_ids, cache, max_new_tokens=48, eos_token_id=tok.eos_token_id)
    vram_20k = torch.cuda.max_memory_allocated() / (1024 ** 3)
    kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
    ans = tok.decode(out_l[0], skip_special_tokens=True).strip()
    hit = ("9085" in ans) and ("PRISM-7749-APEX" in ans)
    print(
        f"  20K 1-Graph AWQ INT4   : {tps_20k:6.1f} tok/s | Prefill: {t_pre:.2f}s ({comp.input_ids.shape[1]/t_pre:.0f} tok/s) "
        f"| GPU KV: {kv_mb:.1f} MB | Peak VRAM: {vram_20k:.2f} GB | Hit={hit}",
        flush=True,
    )
    print(f"    Ans: {ans[:120]!r}", flush=True)
    del dec, cache, comp
    gc.collect()
    torch.cuda.empty_cache()


def bench_gemma_hybrid() -> None:
    model_id = "unsloth/gemma-2-2b-it"
    adapter_dir = (Path(__file__).resolve().parent.parent / "models/gemma2-2b-photon")
    print(f"\n=== [Track A Hybrid] {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    ids = tok(HELDOUT_TEXT, return_tensors="pt", truncation=True, max_length=4096).input_ids.to("cuda")
    ppl_o, tps_o, kv_o = _eval_4k_ppl(m, ids, DynamicCache())
    c_a = LuePrismPluginCache.from_adapter(adapter_dir, config=m.config, device="cuda", enable_cpu_offload=False)
    ppl_a, tps_a, kv_a = _eval_4k_ppl(m, ids, c_a)
    print(
        f"  4K Held-Out PPL        : Oracle={ppl_o:.3f} (KV {kv_o:.1f} MB) -> Converted={ppl_a:.3f} "
        f"(KV {kv_a:.1f} MB, -{(1-kv_a/kv_o)*100:.1f}%) | Dec={tps_a:.1f} tok/s",
        flush=True,
    )
    del m, c_a, ids
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    print(f"=== LuePrism ALL-5-MODEL UNIFIED SNAPSHOT BENCHMARK ({torch.cuda.get_device_name(0)}) ===", flush=True)
    bench_native_photon("ja-250m", (Path(__file__).resolve().parent.parent / "models/ja-250m"))
    bench_native_photon("ja-250m-v3-900m", (Path(__file__).resolve().parent.parent / "models/ja-250m-v3-900m"))
    bench_hf_native_1graph("Qwen/Qwen2.5-1.5B-Instruct", (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon"), run_bf16=True)
    bench_hf_native_1graph("unsloth/Llama-3.2-3B-Instruct", (Path(__file__).resolve().parent.parent / "models/llama32-3b-photon"), run_bf16=False)
    bench_gemma_hybrid()
    print("\n=== ALL 5 LOCAL MODELS BENCHMARK: COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
