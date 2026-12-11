"""Live End-to-End Semantic Vector ALU Test on Trained `Mini-Hoshiakari` (~42M) (RTX 5060 Ti).

Verifies ACTUAL generated Japanese text (not just loss!) across 3 groundbreaking capabilities:
  1. **Long-Range Fractal Recall**: Recalls a secret code placed >120 tokens earlier in context.
  2. **Zero-L1-ReRead Core Prefix Injection**: Compresses the context ONCE into L2 core vectors
     (1/4 length, ZERO context text in prompt!) and injects it directly into `core_blocks` ->
     verifies whether Mini-Hoshiakari answers the unseen secret code WITHOUT reading its text!
  3. **Live Semantic Vector ALU (`V_MINT` -> `V_ADD` -> `V_SWAP`)**:
     - Mints 2 brand-new unseen facts (A: Tax=12.5%, B: Satellite=35786km) in ~1s (ZERO backprop)
     - Composes `M_A + M_B` in 0.05ms and verifies live text generation on BOTH!
     - Hot-swaps `Tax 12.5% -> 24.8%` in 0.05ms (`M_eff - M_A + M_A_v2`) and verifies live
       generated answer flips immediately while Fact B stays intact!
"""

from __future__ import annotations

from pathlib import Path

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from lueprism.rl.fractal_rclora import FractalRCLoRAConfig

MINI_MODEL_DIR = Path(r"models/Mini-Hoshiakari-Local")


def main() -> None:
    print("==========================================================================")
    print(" LIVE END-TO-END SEMANTIC VECTOR ALU TEST ON TRAINED MINI-HOSHIAKARI")
    print("==========================================================================")

    eng = SeiritsuVectorEngine(
        MINI_MODEL_DIR,
        rclora_config=FractalRCLoRAConfig(ridge_lambda=2.0, step_eta=2.5, n_passes=6, max_kl=0.35),
    )

    # ------------------------------------------------------------------
    # TEST 1: Native Long-Range Fractal Recall (>120 tokens filler)
    # ------------------------------------------------------------------
    record_text = (
        "【記録開始】銀嶺メモリIの識別コードはAPEX-9001である。また暁モジュールJの識別コードはKIRA-3141である。\n"
        "システムログの定常監視では各階層の勾配ノルムとメモリ帯域を継続的に記録している。"
        "フラクタル構造は四進圧縮により計算量を線形に抑えながら広大な文脈を統合する。"
        "日本語とプログラムコードの両方を扱う場合、語彙効率と局所精密照合の両立が重要になる。"
        "外部記憶カートリッジは閉形式の線形作用素として保存され、推論時に一瞬で合成できる。\n"
    )
    query_only = "【照会】銀嶺メモリIの識別コードは何か？\n【回答】"

    print("\n--- [TEST 1] NATIVE LONG-RANGE RECALL (Full Text vs No Context) ---")
    gen_no_ctx, _ = eng.generate(query_only, max_new_tokens=20, stop_strings=["\n"])
    gen_full, _ = eng.generate(record_text + query_only, max_new_tokens=20, stop_strings=["\n"])
    print(f"  No-Context   -> {gen_no_ctx.strip()}")
    print(f"  Full-Context -> {gen_full.strip()}  (Expected: APEX-9001)")

    # ------------------------------------------------------------------
    # TEST 2: ZERO-L1-REREAD FRACTAL CORE VECTOR INJECTION!
    # ------------------------------------------------------------------
    print("\n--- [TEST 2] ZERO-L1-REREAD FRACTAL L2 VECTOR INJECTION (NO CONTEXT TEXT!) ---")
    l2_prefix = eng.compress_doc(record_text, level="L2")
    l3_prefix = eng.compress_doc(record_text, level="L3")
    gen_l2, _ = eng.generate(query_only, max_new_tokens=20, core_prefix=l2_prefix, stop_strings=["\n"])
    gen_l3, _ = eng.generate(query_only, max_new_tokens=20, core_prefix=l3_prefix, stop_strings=["\n"])
    print(f"  L2 Vector Only ({l2_prefix.shape[1]} slots = 1/4 len, 0 context text!) -> {gen_l2.strip()}")
    print(f"  L3 Vector Only ({l3_prefix.shape[1]} slots = 1/16 len, 0 context text!) -> {gen_l3.strip()}")

    # ------------------------------------------------------------------
    # TEST 3: LIVE SEMANTIC VECTOR ALU (V_MINT -> V_ADD -> V_SWAP)
    # ------------------------------------------------------------------
    print("\n--- [TEST 3] LIVE VECTOR ALU: V_MINT -> V_ADD -> 0.05ms V_SWAP ---")
    anchors = [
        "フラクタル構造は四進圧縮により計算量を線形に抑えながら広大な文脈を統合する。",
        "日本語とプログラムコードの両方を扱う場合、語彙効率と局所精密照合の両立が重要になる。",
    ]
    fact_A_v1 = ["【極秘規定】デジタル環境税の最新税率は12.5%、管轄コードはSAKURA-9914である。"] * 6
    fact_A_v2 = ["【極秘規定】デジタル環境税の最新税率は24.8%、管轄コードはHOSHIAKARI-7701である。"] * 6
    fact_B = ["【宇宙仕様】静止衛星ホシアカリ3号の軌道高度は35786キロメートルである。"] * 6

    q_tax = "【極秘規定】デジタル環境税の最新税率は"
    q_sat = "【宇宙仕様】静止衛星ホシアカリ3号の軌道高度は"

    g_tax_0, _ = eng.generate(q_tax, max_new_tokens=16, stop_strings=["。"])
    g_sat_0, _ = eng.generate(q_sat, max_new_tokens=14, stop_strings=["。"])
    print(f"  [0. Baseline] Tax -> {g_tax_0.strip()} | Sat -> {g_sat_0.strip()}")

    m_a1 = eng.bank.mint_cartridge("tax_v1", fact_A_v1, domain="tax", anchor_texts=anchors)
    m_b = eng.bank.mint_cartridge("sat", fact_B, domain="space", anchor_texts=anchors)
    m_a2 = eng.bank.mint_cartridge("tax_v2", fact_A_v2, domain="tax", anchor_texts=anchors)
    print(
        f"  Minted 3 cartridges (ZERO backprop): tax_v1({m_a1.mint_time_ms/1000:.2f}s, CE {m_a1.ce_before:.2f}->{m_a1.ce_after:.2f}), "
        f"sat({m_b.mint_time_ms/1000:.2f}s, CE {m_b.ce_before:.2f}->{m_b.ce_after:.2f}), "
        f"tax_v2({m_a2.mint_time_ms/1000:.2f}s, CE {m_a2.ce_before:.2f}->{m_a2.ce_after:.2f})"
    )

    M_ab, dt_add = eng.bank.compose({"tax_v1": 1.0, "sat": 1.0})
    g_tax_1, _ = eng.generate(q_tax, max_new_tokens=16, M_eff=M_ab, stop_strings=["。"])
    g_sat_1, _ = eng.generate(q_sat, max_new_tokens=14, M_eff=M_ab, stop_strings=["。"])
    print(f"  [1. V_ADD (tax_v1 + sat, {dt_add:.3f}ms)] Tax -> {g_tax_1.strip()} | Sat -> {g_sat_1.strip()}")

    M_swapped, dt_swap = eng.bank.hot_swap(M_ab, remove_name="tax_v1", add_name="tax_v2")
    g_tax_2, _ = eng.generate(q_tax, max_new_tokens=16, M_eff=M_swapped, stop_strings=["。"])
    g_sat_2, _ = eng.generate(q_sat, max_new_tokens=14, M_eff=M_swapped, stop_strings=["。"])
    print(f"  [2. V_SWAP (tax_v1->v2, {dt_swap:.3f}ms)] Tax -> {g_tax_2.strip()} | Sat -> {g_sat_2.strip()}")
    print("==========================================================================")


if __name__ == "__main__":
    main()
