"""Multi-Model Verification for `lueprism convert` across Qwen, Llama, and Gemma (Hybrid).

Converts `unsloth/Llama-3.2-3B-Instruct` and `unsloth/gemma-2-2b-it` (reusing
already-converted `Qwen/Qwen2.5-1.5B-Instruct` if present) and runs an apples-to-apples
Held-Out 4K PPL A/B benchmark:
  1. Standard DynamicCache (Oracle)
  2. LuePrism Heuristic (1/16, no-CPU)
  3. LuePrism Converted Adapter (1/16, no-CPU)
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.converter.photon_converter import ConvertConfig, convert_hf_to_photon_adapter

MODELS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")),
    ("unsloth/Llama-3.2-3B-Instruct", (Path(__file__).resolve().parent.parent / "models/llama32-3b-photon")),
    ("unsloth/gemma-2-2b-it", (Path(__file__).resolve().parent.parent / "models/gemma2-2b-photon")),
]

HELDOUT_TEXT = (
    "Astronomers studying exoplanet atmospheres use transmission spectroscopy during planetary "
    "transits to detect molecular absorption bands of water vapor, methane, carbon dioxide, "
    "and sodium. Space telescopes operating in the mid-infrared achieve unprecedented signal-to-noise "
    "ratios by suppressing thermal background noise with multi-layer cryogenic sunshields. "
    "When combined with Bayesian retrieval pipelines, these spectra constrain cloud deck altitude, "
    "metallicity, and carbon-to-oxygen ratios across hot Jupiters and sub-Neptunes alike. "
) * 65


def _eval_4k_ppl(model, ids: torch.Tensor, cache, eval_tail: int = 128) -> tuple[float, float, float]:
    device = ids.device
    prefix_len = ids.shape[1] - eval_tail
    is_lue = isinstance(cache, LuePrismPluginCache)
    use_explicit_cpos = is_lue and (not cache.is_hybrid)

    with torch.inference_mode():
        pos = 0
        while pos < prefix_len:
            end = min(pos + 1024, prefix_len)
            chunk = ids[:, pos:end]
            pos_ids = torch.arange(pos, end, device=device).unsqueeze(0)
            if use_explicit_cpos:
                act = cache.get_seq_length()
                cpos = torch.arange(act, act + (end - pos), device=device)
                out = model(input_ids=chunk, past_key_values=cache, position_ids=pos_ids, cache_position=cpos, use_cache=True)
            else:
                out = model(input_ids=chunk, past_key_values=cache, position_ids=pos_ids, use_cache=True)
            pos = end

        total_nll = 0.0
        next_logits = out.logits[:, -1, :]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(eval_tail):
            target = ids[:, prefix_len + step]
            total_nll += float(F.cross_entropy(next_logits.float(), target).item())
            if step + 1 < eval_tail:
                cur_pos = prefix_len + step
                pos_ids = torch.tensor([[cur_pos]], device=device)
                if use_explicit_cpos:
                    act = cache.get_seq_length()
                    cpos = torch.tensor([act], device=device)
                    out = model(
                        input_ids=target.unsqueeze(1),
                        past_key_values=cache,
                        position_ids=pos_ids,
                        cache_position=cpos,
                        use_cache=True,
                    )
                else:
                    out = model(
                        input_ids=target.unsqueeze(1),
                        past_key_values=cache,
                        position_ids=pos_ids,
                        use_cache=True,
                    )
                next_logits = out.logits[:, -1, :]
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t0

    ppl = math.exp(total_nll / eval_tail)
    if is_lue:
        kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
    else:
        kv_mb = (
            sum(
                (l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size())
                for l in cache.layers
                if getattr(l, "keys", None) is not None
            )
            / (1024 * 1024)
        )
    return ppl, eval_tail / t_dec, kv_mb


def main() -> None:
    results = []
    for model_id, out_dir in MODELS:
        print(f"\n============================================================")
        print(f"MODEL: {model_id}")
        print(f"============================================================")
        if not (out_dir / "photon_adapter.safetensors").exists():
            convert_hf_to_photon_adapter(
                ConvertConfig(
                    model_id=model_id,
                    out_dir=str(out_dir),
                    chunk_size=16,
                    seq_len=1024,
                    num_samples=4,
                    distill_steps=160,
                    device="cuda",
                    dtype="bfloat16",
                ),
                verbose=True,
            )
        else:
            print(f"[Reuse existing adapter] {out_dir}")

        size_kb = (out_dir / "photon_adapter.safetensors").stat().st_size / 1024.0
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
        model.eval()

        ids = tok(HELDOUT_TEXT, return_tensors="pt", truncation=True, max_length=4096).input_ids.to("cuda")
        ppl_o, tps_o, kv_o = _eval_4k_ppl(model, ids, DynamicCache())
        c_h = LuePrismPluginCache(config=model.config, enable_cpu_offload=False)
        ppl_h, tps_h, kv_h = _eval_4k_ppl(model, ids, c_h)
        c_a = LuePrismPluginCache.from_adapter(out_dir, config=model.config, device="cuda", enable_cpu_offload=False)
        ppl_a, tps_a, kv_a = _eval_4k_ppl(model, ids, c_a)

        gap_h = max(1e-6, ppl_h - ppl_o)
        gap_a = max(0.0, ppl_a - ppl_o)
        gap_red = (1.0 - gap_a / gap_h) * 100.0
        kv_red = (1.0 - kv_a / max(1e-6, kv_o)) * 100.0

        print(f"  [1] Oracle DynamicCache   : PPL={ppl_o:6.3f} | Dec={tps_o:5.1f} tok/s | KV={kv_o:6.1f} MB")
        print(f"  [2] Heuristic (1/16)      : PPL={ppl_h:6.3f} | Dec={tps_h:5.1f} tok/s | KV={kv_h:6.1f} MB")
        print(f"  [3] Converted Adapter     : PPL={ppl_a:6.3f} | Dec={tps_a:5.1f} tok/s | KV={kv_a:6.1f} MB (-{kv_red:.1f}% KV, -{gap_red:.1f}% PPL gap, {size_kb:.1f} KB)")

        results.append((model_id, size_kb, ppl_o, ppl_h, ppl_a, gap_red, kv_o, kv_a, kv_red, tps_a))

        del model, c_h, c_a, ids
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== MULTI-MODEL PHOTON CONVERTER SUMMARY (Held-Out 4K) ===")
    for r in results:
        print(
            f"  {r[0]:32s} | Size={r[1]:5.1f} KB | PPL: {r[2]:.3f} (Oracle) / {r[3]:.3f} (Heur) -> {r[4]:.3f} (Conv, -{r[5]:.1f}% gap) | KV: {r[6]:.1f}->{r[7]:.1f} MB (-{r[8]:.1f}%)"
        )
        assert r[4] <= r[3] + 0.02, f"Adapter PPL degraded on {r[0]}: {r[4]} vs {r[3]}"
    print("=== MULTI-MODEL VERIFICATION: ALL PASS ===")


if __name__ == "__main__":
    main()
