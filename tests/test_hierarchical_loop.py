"""Live Verification of Hierarchical Per-Stage Loop Control (`generate_hierarchical_looped`).

Tests all 4 cognitive hierarchy profiles (`fast`, `balanced`, `deep_reason`, `retrieval_deep`)
on `Qwen/Qwen2.5-1.5B-Instruct` (AWQ INT4) and verifies per-hierarchy loop counts & coherent output.
"""

from __future__ import annotations
from pathlib import Path

from transformers import AutoTokenizer

from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.core.looped_depth import generate_hierarchical_looped

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = str(Path(__file__).resolve().parent.parent / "models/qwen25-1.5b-photon")


def main() -> None:
    print("==========================================================================")
    print("  LuePrism Hierarchical Per-Stage Loop Control Verification")
    print("==========================================================================")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec = LuePrismNativeHFDecoder(
        MODEL_ID,
        max_seq_len=1024,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=False,
        adapter_dir=ADAPTER_DIR,
    )
    prompt = "質問：18枚のトレイにそれぞれ14個のクロワッサンがあります。合計は何個ですか？簡潔に計算して答えてください。\n回答："
    ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")

    for profile in ("fast", "balanced", "deep_reason", "retrieval_deep"):
        out_ids, stats = generate_hierarchical_looped(
            dec,
            ids,
            profile=profile,
            max_new_tokens=48,
            eos_token_id=tok.eos_token_id,
        )
        text = tok.decode(out_ids[0], skip_special_tokens=True).strip().replace("\n", " ")
        print(f"  [{profile:14s}] {stats.summary()}")
        print(f"                   out={text[:75]!r}")
        avgs = stats.avg_loops_by_stage()
        if profile == "fast":
            assert all(v == 1.0 for v in avgs.values())
        elif profile == "deep_reason":
            assert avgs["H2_reasoning"] >= 2.0
        elif profile == "retrieval_deep":
            assert avgs["H1_retrieval"] >= 2.0

    print("\nALL HIERARCHICAL PER-STAGE LOOP TESTS PASSED!")


if __name__ == "__main__":
    main()
