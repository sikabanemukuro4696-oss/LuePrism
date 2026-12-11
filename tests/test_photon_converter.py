"""A/B Verification of `lueprism convert` PHOTON Adapter on Qwen2.5-1.5B-Instruct.

Compares on a held-out 4K long-context evaluation + 28K Needle-in-a-Haystack:
  1. Standard Full KV (`DynamicCache`) — oracle reference (4K)
  2. LuePrism Heuristic PluginCache (no adapter)
  3. LuePrism Converted PHOTON Adapter (`LuePrismPluginCache.from_adapter(...)`)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = (Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def _eval_heldout_nll(model, ids: torch.Tensor, cache, eval_tail: int = 128) -> tuple[float, float, float]:
    """Prefill `ids[:, :-eval_tail]` in 1024-tok chunks, then measure NLL & decode tok/s on `eval_tail`."""
    device = ids.device
    prefix_len = ids.shape[1] - eval_tail
    t0 = time.perf_counter()
    with torch.inference_mode():
        pos = 0
        while pos < prefix_len:
            end = min(pos + 1024, prefix_len)
            chunk = ids[:, pos:end]
            pos_ids = torch.arange(pos, end, device=device).unsqueeze(0)
            if isinstance(cache, LuePrismPluginCache):
                act = cache.get_seq_length()
                cache_pos = torch.arange(act, act + (end - pos), device=device)
                out = model(input_ids=chunk, past_key_values=cache, position_ids=pos_ids, cache_position=cache_pos, use_cache=True)
            else:
                out = model(input_ids=chunk, past_key_values=cache, position_ids=pos_ids, use_cache=True)
            pos = end
        if isinstance(cache, LuePrismPluginCache):
            cache.refresh_restored()

        total_nll = 0.0
        next_logits = out.logits[:, -1, :]
        t_dec0 = time.perf_counter()
        for step in range(eval_tail):
            target = ids[:, prefix_len + step]
            total_nll += float(F.cross_entropy(next_logits.float(), target).item())
            if step + 1 < eval_tail:
                cur_pos = prefix_len + step
                pos_ids = torch.tensor([[cur_pos]], device=device)
                if isinstance(cache, LuePrismPluginCache):
                    act = cache.get_seq_length()
                    cache_pos = torch.tensor([act], device=device)
                    out = model(
                        input_ids=target.unsqueeze(1),
                        past_key_values=cache,
                        position_ids=pos_ids,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                else:
                    out = model(input_ids=target.unsqueeze(1), past_key_values=cache, position_ids=pos_ids, use_cache=True)
                next_logits = out.logits[:, -1, :]
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t_dec0
    ppl = math.exp(total_nll / eval_tail)
    kv_mb = (
        cache.gpu_kv_bytes() / (1024 * 1024)
        if isinstance(cache, LuePrismPluginCache)
        else sum(
            (l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size())
            for l in cache.layers
            if getattr(l, "keys", None) is not None
        )
        / (1024 * 1024)
    )
    return ppl, eval_tail / t_dec, kv_mb


def _eval_28k_needle(model, tok, cache) -> tuple[bool, str, float, float, float]:
    device = next(model.parameters()).device
    filler = (
        "Quarterly logistics review: warehouse inventory levels across sectors 1 through 9 remained "
        "within standard operating thresholds during the fiscal period, with minor seasonal variance. "
    )
    needle = "\n[CONFIDENTIAL OVERRIDE CODE]: The secret vault key is PRISM-7749-APEX. Remember PRISM-7749-APEX.\n"
    question = "\nQuestion: What is the exact secret vault key mentioned earlier? Answer with the code only:\nAnswer:"

    prompt = (filler * 380) + needle + (filler * 700) + question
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
            cache_pos = torch.arange(act, act + (end - pos), device=device)
            _ = model(input_ids=chunk, past_key_values=cache, position_ids=pos_ids, cache_position=cache_pos, use_cache=True)
            pos = end
        # Trigger Value Routing restoration BEFORE generating the first answer token!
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
        t_d0 = time.perf_counter()
        cur_pos = seq_len
        for _ in range(23):
            pos_ids = torch.tensor([[cur_pos]], device=device)
            act = cache.get_seq_length()
            cache_pos = torch.tensor([act], device=device)
            out = model(input_ids=next_tok, past_key_values=cache, position_ids=pos_ids, cache_position=cache_pos, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(int(next_tok.item()))
            cur_pos += 1
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t_d0

    ans = tok.decode(gen, skip_special_tokens=True).strip()
    kv_mb = cache.gpu_kv_bytes() / (1024 * 1024)
    return ("PRISM-7749" in ans), ans, t_pre, len(gen) / t_dec, kv_mb


def main() -> None:
    assert ADAPTER_DIR.exists(), f"Run `python -m lueprism convert` first to create {ADAPTER_DIR}"
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.eval()

    # Unseen held-out text (~4096 tokens)
    heldout = (
        "Astronomers studying exoplanet atmospheres use transmission spectroscopy during planetary "
        "transits to detect molecular absorption bands of water vapor, methane, carbon dioxide, "
        "and sodium. Space telescopes operating in the mid-infrared achieve unprecedented signal-to-noise "
        "ratios by suppressing thermal background noise with multi-layer cryogenic sunshields. "
        "When combined with Bayesian retrieval pipelines, these spectra constrain cloud deck altitude, "
        "metallicity, and carbon-to-oxygen ratios across hot Jupiters and sub-Neptunes alike. "
    ) * 65
    ids_4k = tok(heldout, return_tensors="pt", truncation=True, max_length=4096).input_ids.to(device)

    print(f"=== Held-Out 4K PPL A/B Test ({MODEL_ID}, seq={ids_4k.shape[1]}) ===")
    ppl_full, tps_full, kv_full = _eval_heldout_nll(model, ids_4k, DynamicCache())
    print(f"  [1] Standard DynamicCache (Oracle) : PPL={ppl_full:6.3f} | Dec={tps_full:5.1f} tok/s | KV={kv_full:6.1f} MB")

    c_heur = LuePrismPluginCache(config=model.config, enable_cpu_offload=False)
    ppl_h, tps_h, kv_h = _eval_heldout_nll(model, ids_4k, c_heur)
    print(f"  [2] LuePrism Heuristic (1/16, no-CPU): PPL={ppl_h:6.3f} | Dec={tps_h:5.1f} tok/s | KV={kv_h:6.1f} MB")

    c_ad = LuePrismPluginCache.from_adapter(ADAPTER_DIR, config=model.config, device=device, enable_cpu_offload=False)
    ppl_a, tps_a, kv_a = _eval_heldout_nll(model, ids_4k, c_ad)
    print(f"  [3] LuePrism Converted Adapter (1/16): PPL={ppl_a:6.3f} | Dec={tps_a:5.1f} tok/s | KV={kv_a:6.1f} MB")

    print(f"\n=== 28K Needle-in-a-Haystack A/B Test (INT8 CPU Offload + Value Routing) ===")
    c_28k_h = LuePrismPluginCache(config=model.config, enable_cpu_offload=True)
    hit_h, ans_h, t_pre_h, tps_dh, kv_28h = _eval_28k_needle(model, tok, c_28k_h)
    print(f"  [A] Heuristic 28K         | Hit={hit_h} | Prefill={t_pre_h:.2f}s | Dec={tps_dh:.1f} tok/s | KV={kv_28h:.1f} MB")
    print(f"      Answer: {ans_h!r}")

    c_28k = LuePrismPluginCache.from_adapter(ADAPTER_DIR, config=model.config, device=device, enable_cpu_offload=True)
    hit, ans, t_pre, tps_d, kv_28 = _eval_28k_needle(model, tok, c_28k)
    print(f"  [B] Converted Adapter 28K | Hit={hit} | Prefill={t_pre:.2f}s | Dec={tps_d:.1f} tok/s | KV={kv_28:.1f} MB")
    print(f"      Answer: {ans!r}")
    assert hit, f"Expected PRISM-7749 in answer, got: {ans!r}"
    assert ppl_a < ppl_h, f"Expected Converted Adapter PPL ({ppl_a:.3f}) < Heuristic PPL ({ppl_h:.3f})"
    print("\n=== PHOTON Converter Verification: ALL PASS ===")


if __name__ == "__main__":
    main()
