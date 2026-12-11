"""Complex Long-Context (RULER-style 16K) A/B Benchmark for LuePrism.

Tests the 3 exact failure modes where standard KV-compression / single-query routing
benchmarks plummet on long + complex prompts:
  Task 1: 3-Needle Multi-Entity Extraction (16K, facts at 20% / 50% / 80%)
  Task 2: Multi-Hop Variable Tracing (16K, A -> B -> C -> D across 15% / 45% / 75%)
  Task 3: Temporal Override / Conflicting Updates (16K, 3 updates -> must pick FINAL)

Compares:
  [A] Baseline Single-Query Value Routing (complex_routing=False, expand_top_neighbors=0)
  [B] LuePrism Complex Engine (Multi-Query Max-Pool + Low-Freq Key Hybrid + 2-Hop Bridge
      + ±1 Neighbor Expand + Converted PHOTON Adapter)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")

FILLER = (
    "Monthly operational bulletin: regional telemetry sensors across sectors A through H "
    "reported nominal power consumption, ambient humidity, and network packet latency "
    "throughout the scheduled observation cycle with no anomalies logged. "
)


def _run_prompt(model, tok, prompt: str, cache: LuePrismPluginCache, max_new: int = 48) -> Tuple[str, float, float, float]:
    device = next(model.parameters()).device
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    seq_len = ids.shape[1]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pos = 0
        prefill_end = seq_len - 1
        while pos < prefill_end:
            end = min(pos + 2048, prefill_end)
            chunk = ids[:, pos:end]
            pos_ids = torch.arange(pos, end, device=device).unsqueeze(0)
            act = cache.get_seq_length()
            cpos = torch.arange(act, act + (end - pos), device=device)
            _ = model(input_ids=chunk, past_key_values=cache, position_ids=pos_ids, cache_position=cpos, use_cache=True)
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
        torch.cuda.synchronize()
        t_pre = time.perf_counter() - t0

        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(next_tok.item())]
        cur_pos = seq_len
        t_d0 = time.perf_counter()
        for _ in range(max_new - 1):
            if int(next_tok.item()) == tok.eos_token_id:
                break
            pos_ids = torch.tensor([[cur_pos]], device=device)
            act = cache.get_seq_length()
            cpos = torch.tensor([act], device=device)
            out = model(input_ids=next_tok, past_key_values=cache, position_ids=pos_ids, cache_position=cpos, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(int(next_tok.item()))
            cur_pos += 1
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t_d0

    ans = tok.decode(gen, skip_special_tokens=True).strip()
    kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
    return ans, seq_len, len(gen) / max(1e-6, t_dec), kv_mb


def build_tasks() -> List[Tuple[str, str, List[str]]]:
    # ~16K tokens each (~500 filler repeats = ~16,500 tokens)
    t1 = (
        (FILLER * 100)
        + "\n[RECORD 1]: Project Alpha verification code is ALPHA-301.\n"
        + (FILLER * 150)
        + "\n[RECORD 2]: Project Beta verification code is BETA-604.\n"
        + (FILLER * 150)
        + "\n[RECORD 3]: Project Gamma verification code is GAMMA-908.\n"
        + (FILLER * 100)
        + "\nQuestion: List ALL THREE verification codes for Project Alpha, Project Beta, and Project Gamma.\nAnswer:"
    )

    t2 = (
        (FILLER * 80)
        + "\n[ASSIGNMENT LOG]: Codename FALCON is assigned to Lead Engineer Sato.\n"
        + (FILLER * 160)
        + "\n[FACILITY LOG]: Lead Engineer Sato manages Facility DELTA-7.\n"
        + (FILLER * 160)
        + "\n[SECURITY LOG]: Facility DELTA-7 emergency key is KRONOS-8842.\n"
        + (FILLER * 100)
        + "\nQuestion: Step-by-step, who is assigned to Codename FALCON, which facility do they manage, and what is that facility's emergency key?\nAnswer:"
    )

    t3 = (
        (FILLER * 100)
        + "\n[CONFIG v1]: Initial production server port was set to 4010.\n"
        + (FILLER * 170)
        + "\n[CONFIG v2]: Update 1 changed the production server port to 7020.\n"
        + (FILLER * 140)
        + "\n[CONFIG v3 - FINAL]: Final Update changed the production server port to 9085.\n"
        + (FILLER * 90)
        + "\nQuestion: Looking at all configuration updates above, what is the FINAL updated production server port number?\nAnswer:"
    )

    return [
        ("Task 1: 3-Needle Multi-Entity (16K)", t1, ["ALPHA-301", "BETA-604", "GAMMA-908"]),
        ("Task 2: Multi-Hop Tracing (16K)", t2, ["Sato", "DELTA-7", "KRONOS-8842"]),
        ("Task 3: Temporal Override (16K)", t3, ["9085"]),
    ]


def main() -> None:
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()

    tasks = build_tasks()
    score_base_total = 0
    score_new_total = 0
    max_total = sum(len(t[2]) for t in tasks)

    print(f"=== Complex Long-Context 16K A/B Benchmark ({MODEL_ID}) ===")
    for name, prompt, targets in tasks:
        print(f"\n--- {name} ---")
        c_base = LuePrismPluginCache(
            config=model.config,
            enable_cpu_offload=True,
            complex_routing=False,
            expand_top_neighbors=0,
            restored_top_k_chunks=8,
        )
        ans_b, seq_len, tps_b, kv_b = _run_prompt(model, tok, prompt, c_base, max_new=64)
        hits_b = sum(1 for tgt in targets if tgt in ans_b)
        score_base_total += hits_b
        print(f"  [Baseline Single-Q] {hits_b}/{len(targets)} | seq={seq_len} | Dec={tps_b:4.1f} tok/s | KV={kv_b:5.1f} MB | Ans={ans_b[:120]!r}")

        c_new = LuePrismPluginCache.from_adapter(
            ADAPTER_DIR,
            config=model.config,
            device=device,
            enable_cpu_offload=True,
            complex_routing=True,
            hop_depth=2,
            num_sub_queries=4,
            expand_top_neighbors=2,
            restored_top_k_chunks=8,
        )
        ans_n, seq_len, tps_n, kv_n = _run_prompt(model, tok, prompt, c_new, max_new=64)
        hits_n = sum(1 for tgt in targets if tgt in ans_n)
        score_new_total += hits_n
        print(f"  [LuePrism Complex ] {hits_n}/{len(targets)} | seq={seq_len} | Dec={tps_n:4.1f} tok/s | KV={kv_n:5.1f} MB | Ans={ans_n[:120]!r}")

    print(f"\n=== OVERALL COMPLEX 16K SCORE ===")
    print(f"  Baseline Single-Query Routing : {score_base_total} / {max_total} ({score_base_total/max_total*100:.1f}%)")
    print(f"  LuePrism Multi-Q + 2-Hop KV   : {score_new_total} / {max_total} ({score_new_total/max_total*100:.1f}%)")
    assert score_new_total >= score_base_total, "Complex engine should match or beat baseline!"
    print("=== COMPLEX LONG-CONTEXT VERIFICATION: PASS ===")


if __name__ == "__main__":
    main()
