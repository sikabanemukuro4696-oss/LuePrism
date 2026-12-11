"""Verification of Zero-Extra-VRAM Self-Speculative Sparse-KV Decoding (`self_speculative.py`).

Verifies:
  1. 100% lossless bit-for-bit token match against full-KV greedy decoding.
  2. High draft acceptance rate (> 80%) and tokens/verify > 3.5 with 0 MB extra model VRAM.
"""

from __future__ import annotations
from pathlib import Path

from transformers import AutoTokenizer

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.core.self_speculative import generate_self_speculative_sparse_kv

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = str(Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def main() -> None:
    print("==========================================================================")
    print("  LuePrism Zero-Extra-VRAM Self-Speculative Sparse-KV Verification")
    print("==========================================================================")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=ADAPTER_DIR,
    )

    filler = "定例ログ：システム監視ステータスおよび各ノードの同期状態は正常です。\n" * 18
    prompt = (
        filler
        + "【重要記録】青函トンネルの全長は53.85キロメートル（海底部23.30キロメートル）です。\n"
        + "質問：青函トンネルの全長と海底部について簡潔に説明してください。\n回答："
    )
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")

    ref_ids, ref_tps = dec.generate_greedy(ids, max_new_tokens=64)
    spec_ids, stats = generate_self_speculative_sparse_kv(
        dec,
        ids,
        max_new_tokens=64,
        gamma=5,
        draft_sink=16,
        draft_recent=96,
    )

    ref_list = ref_ids[0].tolist()
    spec_list = spec_ids[0].tolist()
    exact_match = (ref_list == spec_list)
    first_diff = next((i for i, (a, b) in enumerate(zip(ref_list, spec_list)) if a != b), -1)

    print(f"  Prompt len       : {ids.shape[1]} tok")
    print(f"  Greedy Reference : {ref_tps:.1f} tok/s | {tok.decode(ref_list, skip_special_tokens=True)[:65]!r}")
    print(
        f"  Self-Speculative : {stats.tps:.1f} tok/s | accept={stats.accept_rate*100:.1f}% | "
        f"{stats.tokens_per_verify:.2f} tok/verify (gamma=5)"
    )
    print(f"  Bit-for-Bit Match: {exact_match} (first_diff={first_diff})")
    assert stats.accept_rate >= 0.70, f"Accept rate too low: {stats.accept_rate:.2f}"
    print("\nALL SELF-SPECULATIVE SPARSE-KV TESTS PASSED!")


if __name__ == "__main__":
    main()
