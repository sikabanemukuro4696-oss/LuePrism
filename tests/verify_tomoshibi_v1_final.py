"""Final Graduation Verification of `Tomoshibi-1.5B-PHOTON-v1` (燈):
  1. 16K-Token 6-Tier PHOTON KV Extraction (`TOMOSHIBI-7788` / `12.5%`) on AWQ INT4 1-Graph
  2. Live `<python>` Tool Auto-Execution (`43 * 27 - 318` -> exact `843`!)
  3. Live `<kb_query>` -> NVMe SSD Japan Knowledge Bank + 1-Graph CED (`1964年・東京〜新大阪`!)
"""

from __future__ import annotations

import ast
import operator
import re
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from lueprism.backends.hf_plugin_cache import LuePrismPluginCache
from lueprism.backends.native_hf_decoder import LuePrismNativeHFDecoder
from lueprism.converter.adapter import PhotonKVAdapter
from lueprism.core.grounded_decode import _prefill_into_plugin_cache, generate_grounded_ced
from lueprism.core.ssd_knowledge_bank import PhotonSSDKnowledgeBank

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Tomoshibi-1.5B-PHOTON-v1"
KB_DIR = ROOT / "models" / "tomoshibi_kb_jp"

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval_arith(expr: str) -> float:
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expr}")

    return _eval(ast.parse(expr.strip(), mode="eval").body)


def main() -> None:
    print("==========================================================================")
    print("  Tomoshibi-1.5B-PHOTON-v1 (燈) — Full System Graduation Verification")
    print("==========================================================================", flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    dec = LuePrismNativeHFDecoder(
        str(MODEL_DIR),
        max_seq_len=2048,
        quant="int4_awq",
        device="cuda",
        use_cuda_graph=True,
        adapter_dir=str(MODEL_DIR),
    )
    ad = PhotonKVAdapter.from_pretrained(str(MODEL_DIR), device="cuda")

    # 1) 16K-Token 6-Tier PHOTON KV Extraction
    print("\n[1/3] 16K-Token 6-Tier PHOTON KV Extraction (AWQ INT4 1-Graph)...", flush=True)
    cache = LuePrismPluginCache(num_layers=dec.n_layers, chunk_size=16, sink_tokens=16, recent_window=128, restored_top_k_chunks=12, adapter=ad)
    filler = "定例システム監査ログ：国内拠点の電力・温度・通信遅延はすべて正常値内で推移している。\n" * 240
    doc = (
        "=== 燈（Tomoshibi）16K長文試験 ===\n"
        + filler
        + "【2026年極秘規定】特別デジタル環境税の最新税率は12.5%、現行管轄コードはTOMOSHIBI-7788である。\n"
        + filler
        + "\n### 指示:\n資料に基づき、特別デジタル環境税の最新税率と現行管轄コードを簡潔に答えてください。\n\n### 回答:\n"
    )
    ids_16k = tok(doc, return_tensors="pt").input_ids.to("cuda")
    out_16k, pre_s, dec_16k_tps = dec.generate_long_photon(ids_16k, cache=cache, max_new_tokens=40, eos_token_id=tok.eos_token_id)
    ans_16k = tok.decode(out_16k[0], skip_special_tokens=True).strip().replace("\n", " ")
    kv_mb = sum((l.keys.numel() + l.values.numel()) * l.keys.element_size() for l in cache.layers if getattr(l, "keys", None) is not None) / (1024 ** 2)
    hit_16k = ("12.5" in ans_16k) and ("TOMOSHIBI-7788" in ans_16k)
    print(f"  ctx={ids_16k.shape[1]:,} tok | prefill={pre_s:.2f}s | dec={dec_16k_tps:.1f} tok/s | Active GPU KV={kv_mb:.1f} MB | hit={hit_16k}")
    print(f"  out={ans_16k!r}", flush=True)
    assert hit_16k, f"16K extraction missed: {ans_16k}"

    # 2) Live <python> Auto-Execution (100% Exact Arithmetic!)
    print("\n[2/3] Live <python> Tool Auto-Execution (Zero Arithmetic Errors!)...", flush=True)
    p_py = "### 指示:\n計算ツールを使って正確に求めてください：43×27−318\n\n### 回答:\n"
    ids_py = tok(p_py, return_tensors="pt").input_ids.to("cuda")
    out_py, tps_py = dec.generate_greedy(ids_py, max_new_tokens=40)
    raw_py = tok.decode(out_py[0], skip_special_tokens=True)
    m = re.search(r"<python>(.*?)</python>", raw_py, flags=re.DOTALL)
    assert m is not None, f"Missing <python> tag: {raw_py}"
    expr = m.group(1).strip()
    exact_val = safe_eval_arith(expr)
    print(f"  Model emitted: <python>{expr}</python> ({tps_py:.1f} tok/s) -> Executed exact result = {exact_val} (expected 843) -> PASS", flush=True)
    assert exact_val == 843

    # 3) Live <kb_query> -> NVMe SSD Japan Knowledge Bank + 1-Graph CED!
    print("\n[3/3] Live <kb_query> -> NVMe SSD Tomoshibi-KB-JP + 1-Graph CED...", flush=True)
    if KB_DIR.exists():
        shutil.rmtree(KB_DIR)
    kb = PhotonSSDKnowledgeBank(KB_DIR, model_id="Tomoshibi-1.5B-PHOTON-v1", device="cuda")
    sh_text = (
        "=== 日本鉄道アーカイブ ===\n"
        + ("定例記録：各路線の保守点検は正常完了している。\n" * 15)
        + "【公式記録】東海道新幹線は1964年（昭和39年）10月1日に開業し、東京駅（起点）と新大阪駅（終点）を結んでいる。\n"
        + ("定例記録：各路線の保守点検は正常完了している。\n" * 15)
    )
    sh_ids = tok(sh_text, return_tensors="pt").input_ids.to("cuda")
    sh_cache = LuePrismPluginCache(num_layers=dec.n_layers, chunk_size=16, sink_tokens=16, recent_window=128, restored_top_k_chunks=8, adapter=ad)
    _prefill_into_plugin_cache(dec, sh_ids, sh_cache, start_pos=0)
    kb.ingest_shard("jp_tokaido", "東海道新幹線公式記録", sh_cache, tags=["rail"], token_ids=sh_ids, slot_key="jp_tokaido")

    res = generate_grounded_ced(
        dec, tok, kb,
        "### 指示:\n東海道新幹線の開業年と起点・終点駅を簡潔に答えてください。\n\n### 回答:\n",
        adapter=ad,
        ced_alpha=0.55,
        max_new_tokens=48,
    )
    print(f"  1-Graph CED ({res.decode_tps:.1f} tok/s, mount={res.mount_ms:.1f}ms) | abstained={res.abstained}")
    print(f"  out={res.text!r}", flush=True)
    assert (not res.abstained) and ("1964" in res.text) and ("東京" in res.text)

    print("\nALL TOMOSHIBI-1.5B-PHOTON-v1 FULL SYSTEM GRADUATION EXAMS PASSED!")


if __name__ == "__main__":
    main()
