# LuePrism — PHOTON 専用推論エンジン＆再変換 設計計画書

## 1. ビジョンと目標
**`LuePrism`** は、階層型自己回帰 LLM アーキテクチャ **PHOTON（arXiv:2512.20687）** の理論性能（KV トラフィック $1/R^2$、TPM 最大 $10^3$ 倍）を現実の GPU で引き出すための **専用高速推論エンジン＆再変換プラットフォーム** です。

### コア目標（KPI）
1. **100 倍以上の高速化維持（Performance Gate）**: 素の PyTorch 再現実装比で **100 倍以上** のスループットを全マイルストーンで自動保証（ローカル RTX 5060 Ti で `ja-250m` **210.4x / 47,531 tok/s** 達成済み）。
2. **両系統の統一サポート（Native × Plugin）**:
   * **Native PHOTON**: L=1〜L=2 階層、HierGen / RecGen、MLA + Fine-Grained MoE の超高速実行
   * **Plugin PHOTON**: 既存凍結 LLM（Llama-3.1 / Gemma / Qwen）への 1/16 階層 KV 圧縮＋RoPE-free Value Routing＋非同期 CPU 復元
3. **自律 CI / クラウド GPU 自動検証**: ローカル RTX 5060 Ti での高速回帰テスト ＋ `google-colab-cli` による Colab A100 / H100 の完全自動ベンチマーク。

---

## 2. システムアーキテクチャ

```mermaid
flowchart TD
    User["Client / Agent / CLI"] --> API["Frontend: OpenAI API & Python SDK"]
    API --> Sched["Scheduler: Continuous Batching & Macro-Step Dispatcher"]
    Sched --> Native["Native PHOTON Backend (L=1/L=2 RecGen & HierGen)"]
    Sched --> Plugin["Plugin PHOTON Backend (HF transformers 5.x Cache)"]

    Native --> Core["Unified Core: 3-Tier Hierarchical KV + CUDA Graph Pool"]
    Plugin --> Core

    Core --> K1["Kernel 1: paged_kv_write (GPU Cursor)"]
    Core --> K2["Kernel 2: fused_kv_compress_route (1/16 + Value Sig)"]
    Core --> K3["Kernel 3: fused_context_converter (RMSNorm Fusion)"]
    Core --> K4["Kernel 4: hierarchical_flash_decode (Early-Exit GQA)"]
    Core --> MoE["Hybrid MoE: Gather-BMM (Small B) / Zero-Copy 2-GEMM (Large B)"]

    K1 & K2 & K3 & K4 & MoE --> HW["Local RTX 5060 Ti (8GB) / Colab A100 & H100 (3,455 CU)"]
```

### 3-Tier 階層型 KV メモリ設計
* **Tier 1（GPU HBM 永続）**: Native 最上位 Latent KV（MLA 160 次元 / 16 トークン = **0.20 KiB/tok**）、または Plugin Attention Sinks ＋ 1/16 圧縮 KV ＋ Value Routing シグネチャ
* **Tier 2（GPU HBM スクラッチ）**: Native 下位 Bounded KV（ウィンドウ幅 7 使い回し）、または Plugin Recent Sliding Window ＋ Top-K 復元スロット
* **Tier 3（CPU Pinned RAM）**: Plugin 生 KV チャンク倉庫（専用 CUDA Stream による Layer-Pipelined 非同期 DMA 転送）

---

## 3. 現在の達成状況（Phase 1 完了実績）

| 検証項目 | 環境 | 実測結果 | ステータス |
| :--- | :--- | :--- | :--- |
| **実モデル `ja-250m` L=2 RecGen (`B=16`)** | RTX 5060 Ti (8GB) | **26,437.5 tok/s（117.0x vs 225.95）** | PASS |
| **実モデル `ja-250m` L=2 RecGen (`B=64`)** | RTX 5060 Ti (8GB) | **47,531.6 tok/s（210.4x / KV 25MB）** | PASS |
| **汎用 Native Full 1-Graph (`B=1`)** | RTX 5060 Ti (8GB) | **5.55x（FP32 厳密数値一致 True）** | PASS |
| **Track A HF `LlamaForCausalLM` (`Ctx=8192`)** | RTX 5060 Ti (8GB) | **Prefill 1.74x / GPU KV -86.0%（4.5MB）** | PASS |
| **クラウド GPU 自動化 (`google-colab-cli`)** | Colab A100 / H100 | **残高 3,455 CU 確認・自動ランナー開通** | PASS |

---

## 4. 開発ロードマップ（Phase 2〜Phase 4）

### Phase 2：実モデル完全実用化 ＆ A100 / H100 爆速実証（最優先）
* [ ] **Colab A100 / H100 Triton 実測**: Kernel 4（実長打ち切り FlashDecoding）有効時の `B=32〜128` スループット計測
* [ ] **8B 実モデル対応 (`ja-8b-a1b`)**: `ChiTako/unofficial-photon-repro-ja-8b-a1b-v3` を A100 上で `LuePrism` ロード＆100 倍超え達成
* [ ] **Track A 長文品質実証**: `Llama-3.1-8B-Instruct` × 32K〜64K Needle-in-a-Haystack で回答精度維持＋KV 85〜90% 削減を実証
* [ ] **Layer-Pipelined 先読み DMA**: レイヤー `L` 計算中に `L+1` の復元チャンクを非同期転送し、Plugin デコード速度を圧縮のみモードと同等まで引き上げ
* [ ] **サンプリング実装**: Temperature / Top-p / Top-k / Repetition Penalty の GPU 側高速実装

### Phase 3：PHOTON 再変換 Co-Design（Colab A100 活用）
* [ ] **Plugin アダプタ自動キャリブレーション**: 既存 LLM（Llama-3.1 / Gemma / Qwen）の重み凍結のまま、A100 で 1/16 圧縮＆ルーティング用 FP32 アダプタ（`.safetensors`）を短時間学習するパイプライン構築
* [ ] **Native PHOTON 再変換実験**: 小型モデル（1B〜3B）に Chunker + ContextConverter を接続し、A100 バックグラウンド実行（最大 24h）で RecGen 蒸留・継続学習を検証

### Phase 4：プロダクト化・大規模サービング・OSS 公開
* [ ] **Continuous Batching スケジューラ**: 異なるコンテキスト長のリクエストを混在させた動的バッチ実行（GPU `block_table` ベース）
* [ ] **FP8 / INT8 量子化対応**: RTX 5060 Ti（Blackwell）/ H100 / A100 向け重み量子化で帯域効率をさらに 2 倍へ
* [ ] **OpenAI 互換 API サーバ**: `/v1/chat/completions`（SSE ストリーミング対応）で既存エージェント・IDE から直接接続
* [ ] **OSS 公開＆ベンチマークレポート**: GitHub 公開、再現可能なベンチマークスクリプトと技術記事（Zenn / X）公開

---

## 5. 品質・性能保証ルール
* コード変更後は必ずローカルで以下 2 本をパスさせる：
  1. `tests/verify_100x_gate.py`（100 倍性能維持＋数値一致ゲート）
  2. `tests/test_trackA_hf_local.py`（`transformers 5.x` 実モデル互換テスト）
* Triton カーネル変更・大バッチ変更時は `scripts/run_cloud_a100.py --gpu A100` でクラウド実測を自動検証する。
