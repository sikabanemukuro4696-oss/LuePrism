"""Real-model benchmark & Japanese generation test on `ChiTako/unofficial-photon-repro-ja-250m-v4`.

Compares LuePrism's Full 1-Graph L=2 RecGen engine against the published baseline
in `genbench.json` (RecGen: 225.95 tok/s, HierGen: 170.94 tok/s, KV: 0.20 KiB/tok).
"""

from __future__ import annotations

import time
from pathlib import Path
import torch

from lueprism.loaders.photon_jp_loader import load_photon_jp_checkpoint
from lueprism.backends.photon_jp_engine import PhotonJPRecGenEngine


def main() -> None:
    model_dir = (Path(__file__).resolve().parent.parent / "models/ja-250m")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading real checkpoint from {model_dir} onto {device}...")
    ckpt = load_photon_jp_checkpoint(model_dir, device=device)
    print(ckpt.summary())

    # 1. Real Japanese generation smoke test (if tokenizers is available)
    tok = None
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    except Exception as e:
        print(f"[Info] tokenizers not available for text decode ({e}); will benchmark with token IDs.")

    eng_b1 = PhotonJPRecGenEngine(ckpt, batch_size=1, max_l2_len=128, device=device, use_cuda_graph=True)

    if tok is not None:
        prompt_text = "日本の温泉街は山間に位置し、古くから多くの人々に親しまれてきた。"
        ids = tok.encode(prompt_text).ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids = eng_b1.generate(inp, max_new_tokens=64)[0].tolist()
        print("\n=== Sample Japanese Generation (ja-250m via LuePrism RecGen) ===")
        print(f"Prompt : {prompt_text}")
        print(f"Output : {tok.decode(out_ids)}")

    # 2. Speed benchmark matching `genbench.json` protocol (prompt=1024, new_tokens=128)
    print("\n=== LuePrism Real ja-250m RecGen Benchmark (prompt=1024, new_tokens=128) ===")
    print("Reference baseline (genbench.json on GB10): HierGen = 170.9 tok/s | RecGen = 225.95 tok/s")

    for bsz in [1, 4, 16, 32, 64]:
        prompt = torch.randint(10, 50000, (bsz, 1024), device=device)

        if bsz <= 16:
            eng_eager = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=128, device=device, use_cuda_graph=False)
            _ = eng_eager.generate(prompt, max_new_tokens=32)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = eng_eager.generate(prompt, max_new_tokens=128)
            torch.cuda.synchronize()
            t_eager = time.perf_counter() - t0
            tps_eager_str = f"{(bsz * 128) / t_eager:8.1f} tok/s"
            del eng_eager
            torch.cuda.empty_cache()
        else:
            tps_eager_str = "   (skipped)  "

        eng_graph = PhotonJPRecGenEngine(ckpt, batch_size=bsz, max_l2_len=128, device=device, use_cuda_graph=True)
        _ = eng_graph.generate(prompt, max_new_tokens=32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = eng_graph.generate(prompt, max_new_tokens=128)
        torch.cuda.synchronize()
        t_graph = time.perf_counter() - t0
        tps_graph = (bsz * 128) / t_graph

        # Decode-only timing (excluding prefill)
        c_l2, c_l1 = eng_graph.prefill(prompt)
        eng_graph._carry_l2.copy_(c_l2)
        eng_graph._carry_l1.copy_(c_l1)
        eng_graph._out_cursor.zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):  # 8 * 16 = 128 tokens
            eng_graph._graph.replay()
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t0
        tps_dec = (bsz * 128) / t_dec

        kv_bytes = (eng_graph.c_kv_buf.numel() + eng_graph.k_rope_buf.numel()) * eng_graph.c_kv_buf.element_size()
        mult = tps_dec / 225.95
        print(
            f"B={bsz:<2d} | NoGraph: {tps_eager_str} | "
            f"LuePrism 1-Graph (E2E): {tps_graph:8.1f} tok/s ({t_graph*1000:5.1f} ms) | "
            f"Decode-Only: {tps_dec:9.1f} tok/s ({t_dec*1000:5.1f} ms, {mult:5.1f}x vs baseline) | "
            f"MLA KV: {kv_bytes/(1024*1024):.2f} MB"
        )
        del eng_graph
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
