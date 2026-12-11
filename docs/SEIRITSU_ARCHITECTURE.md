# 星律（Seiritsu）アーキテクチャ仕様書

**LuePrism エコシステム公式命名体系**
- **推論エンジン / ニューラル記憶OS**: **`LuePrism`（ルェプリズム）**
- **次世代独自アーキテクチャ**: **`星律（Seiritsu）`**
- **アップサイクル・モデル群**: **`月明かり（Tsukiakari）`**
- **フルスクラッチ・モデル群（`星律` 採用）**: **`星明かり（Hoshiakari）`**
- **多言語外殻ブリッジ**: **`星明かり-Bridge`**

---

## 1. コンセプト
**`星律（Seiritsu）`** は、家庭用PC（**8GB GPU ＋ 32GB System RAM ＋ NVMe SSD**）の3階層物理メモリと、ニューラルネットの階層的思考（**L1 / L2 / L3 ＋ 永続知識**）を1対1で完全同期させる、ポストTransformer世代の完全独自アーキテクチャです。

## 2. コア構成（RTX 5060 Ti 8GB 実測済み）
| 階層 | 物理配置 | 技術要素 | 実測効果 |
| :--- | :--- | :--- | :--- |
| **L0 / L1（外殻・反射神経）** | GPU VRAM | **49K 剪定語彙**（日英コード数学特化・100%可逆）＋ **`Parallel-4 L1`** ＋ 任意で **予測符号化スパイク圧縮** | `lm_head` **3.05×** 高速化、Parallel-4 L1 **4.17×** 高速化（`2,359 tok/s`）、定型文 **28.6×** 圧縮 ⇔ 重要ID **1.1×** 高解像度維持 |
| **L2（中枢・概念＆記憶）** | GPU VRAM | **3:1 Gated DeltaNet (75%) ＋ NoPE Global GQA (25%)** ＋ **DSA Lightning Indexer ヘッド** | ネイティブ KV 圧縮 **21.3×〜22.3× (-95.5%)**、2M-SSD ページマウント時の **RoPE 再計算 0.00ms** |
| **L3（深層推論脳）** | VRAM または **32GB System RAM** | **1/16頻度実行** ＋ **`L3-RAM-MoE`** ＋ **潜在思考ループ** ＋ **L3 連続潜在拡散プランナー** ＋ **0.69ms HyperLoRA** ＋ **厳密レジスタALU** ＋ **1.58-bit 皮質カラム MoE (0.78% active)** | RAM常駐 680M/層が **`0.645 ms/tok`**（通常比16倍）、256トークン段落一括設計 **`17.5 ms`**、8桁演算誤差 **`0.00e+00`** |
| **多言語外殻** | GPU VRAM (94MB INT4) | **`星明かり-Bridge`**（双方向4倍圧縮L2 ＋ Direct L2 潜在ブリッジ ＋ 数値/コード非破壊プロテクタ） | 1,024 tok 外国語エンコード **`6.52 ms`**、翻訳デコード **`898.5 tok/s`** |
| **永続知識OS** | NVMe SSD | **`LuePrism` `GOLD_CORE` カートリッジ**（SHA-256保護 ＋ NoPE 直接マウント ＋ `PostGenNumericVerifier`） | **200万トークン（239論文）** を `991.8 MB` SSD / `51.6 MB` VRAM で **100分野1,000問 100.0%** 正答 |

## 3. 主要実装ファイル
- 本体モデル: `lueprism/models/hoshiakari_native_photon.py`
- ローカル極限最適化（L3-RAM-MoE / Parallel-4 L1）: `lueprism/models/hoshiakari_local_opts.py`
- 多言語外殻ブリッジ: `lueprism/models/hoshiakari_translator.py`
- 5大構造破壊プロトタイプ・ラボ: `lueprism/models/hoshiakari_frontier_lab.py`
- BPE閉包 49K 語彙剪定器: `lueprism/tools/vocab_pruner.py`
