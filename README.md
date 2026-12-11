# LuePrism (`lueprism`)

**v0.5.0** · Python 3.10+ / PyTorch · [Non-Commercial Dual License (No Patent License)](LICENSE)

`LuePrism` は、**コンシューマ GPU（8GB VRAM）1枚での推論・微調整・長文外部検索**を目標に個人開発している、階層型線形時間言語モデル **`Fractal Seiritsu`（フラクタル星律 / `SeiritsuFractalLM`）** および周辺ランタイムの実験リポジトリです。

> **本リポジトリの立ち位置（重要）**:
> - 本プロジェクトは個人予算でスクラッチ学習（最大 `5.0B` トークン）を行った**アーキテクチャおよびランタイムの実験プロトタイプ**です。数兆〜数十兆トークンで事前学習された公開モデル（Qwen / Gemma / Nanbeige 等）と汎用言語性能・数学・コード生成力で競う段階にはありません（例: WikiText-2 PPL 92.45、JMMLU 29.5%）。
> - **学習済み重み（`Hoshiakari-1B / 4B / Distill-v1`）は現時点で未公開**です。本リポジトリにはアーキテクチャ定義・学習／蒸留／評価スクリプト・検証用小規模データのみを収録しています（`--hash-fallback` による NVMe 外部知識バンクや小型プロキシの単体検証は重みなしで実行可能です）。
> - 非商用ライセンス（ソース公開 / Source-Available）であり、OSI 定義のオープンソース（OSS）ではありません。

---

## 1. アーキテクチャ概要 (`SeiritsuFractalLM`)

- **階層チャンク処理**: 4トークン単位の局所エンコーダ/デコーダ（`L1`）と、共有コア（`Core`）を組み合わせた構成。
- **3:1 ハイブリッド準線形コア (`O(T)+`)**: Chunkwise Gated DeltaNet（3層）＋ Bounded-Window NoPE Attention（`W=16`, 1層）の繰り返し構造により、固定ウィンドウ幅 `W`・階層係数を含む準線形 `O(T)+`（`O(T·W)`）の設計特性を維持（現行 4B はステートフルキャッシュ未実装の検証プロトタイプ）。
- **入力効率化**: 日本語・英語・コード向けに絞った `49,152` 語彙＋N-gram Over-Encoding 入力テーブル。
- **8GB GPU 向け Mix-Bit FP8 実行**: `L1`・埋め込み層を BF16 に保ちつつ、大規模 `Core` Linear 層を 1-byte FP8（`float8_e4m3fn`）で保持することで、`3.74B` モデルを 8GB VRAM 内で推論・軽量 SFT 可能にしています。

---

## 2. 実測ベンチマーク（ローカル 8GB RTX 5060 Ti）

### A. 事前学習済みプロトタイプ比較（`Hoshiakari-1B` vs `Hoshiakari-4B`）

| 項目 | `Hoshiakari-1B` (1.01B, BF16) | `Hoshiakari-4B` Base (`D=3`, FP8) | `Hoshiakari-4B` + 8GB SFT (`112.9 MB`) | **`Hoshiakari-4B-Distill-v1` (H100 60K 蒸留)** |
| :--- | :---: | :---: | :---: | :---: |
| 学習内容 | ~2.0B tok 事前学習 | **5.0B tok** 事前学習 | 5.0B + 1,496件 8GB SFT | **5.0B + 60,000件 (27.55M tok) 異語彙ベクトル蒸留** |
| 常駐 VRAM (8GB GPU) | ~2.1 GB | **3.85 GB** | 3.85 GB (学習 Peak 4.54 GB) | **3.85 GB** (蒸留コスト `$5.65` / 140分) |
| **WikiText-2 Test (CE / PPL)** | `4.867` / `130.0` | `4.597` / `99.15` | `4.687` / `108.6` | **`4.527` / `92.45`** (`-6.70 PPL`) |
| **JMMLU-200 (日本語4択)** | `27.5%` (55/200) | `29.0%` (58/200) | **`30.5%`** (61/200) | `29.5%` (59/200) |
| **GSM8K-30 (EM / Gold CE)** | `0.0%` / `4.072` | `0.0%` / `3.865` | `0.0%` / `3.966` | `0.0%` / **`3.570`** (`-0.296 CE`) |

> **注記**: H100 60,000件の異語彙・異アーキテクチャ概念ベクトル蒸留（`Nanbeige/Nanbeige4.3-3B-FP8` 166K語彙 → `星明かり-4B` 49K語彙, `d=3072`）では潜在空間アライメントが `CKA 0.2071 → 0.0065`・`VecCos 0.9816 → 0.2589` まで収束し、破滅的忘却ゼロで 3 指標すべてが改善しました。一方でベース事前学習が `5.0B` トークンのため、自由生成での算数・コード正答（GSM8K EM 等）はまだ実用域に届いていません。

### B. 1,000,000 トークン実 arXiv 論文・外部ニューラル検索テスト

`data/real_arxiv_2m/corpus_2m.txt`（100万トークン）に5箇所（10%/30%/50%/75%/95%深度）のシークレット文を埋め込み、モデル自身の `L1`/`L2` 特徴量を用いた 2段階ニューラル検索（粗検索＋Top-32 ブロックのトークン MaxSim）を 8GB GPU で実行した結果です。

| モデル | 1M 読込時間 / 速度 | Peak VRAM | 外部インデックス容量 | Top-1 検索精度 | 平均検索時間 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Hoshiakari-1B` | `2.02 s` (`496K tok/s`) | `2.87 GB` | `167.8 MB` | `5/5` | `35.8 ms` |
| `Hoshiakari-4B` (FP8) | `4.71 s` (`212K tok/s`) | `4.25 GB` | `137.3 MB` | `4/5` | `32.2 ms` |

> **重要な注記（比較対象について）**: 上記の `137.3 MB` / `167.8 MB` は**外部検索用のブロック特徴量インデックス**であり、Transformer の生成用全層 KV キャッシュと直接等価なものではありません。また、本テストは該当ブロックの検索精度（Retrieval）のみを計測しており、検索後のマルチホップ推論や BM25 / ColBERT 等の専用検索器との直接比較は未実施です。

### C. 無逆伝播・共分散 Null-Space 射影による出力層編集（実験段階）

WikiText-2＋日本語の 1,143 トークン隠れ状態から構築した共分散行列 $C^{-1}$ を用い、出力層 `lm_head` の重みを逆伝播なしで更新する実験（[tests/verify_nullspace_kaczmarz_4b.py](tests/verify_nullspace_kaczmarz_4b.py)）：

| 手法（`Hoshiakari-4B` 実重み） | 同一プロンプト編集 (20件) | 未知一般文の 1-token 維持 (50件) | 処理時間 |
| :--- | :---: | :---: | :---: |
| 素のランク1更新 (Kaczmarz) | `4/20` | `0/50` | — |
| **共分散 Null-Space 射影 ($C^{-1} h$)** | **`20/20`** | **`50/50`** | `55.7 ms/件` |

> **注記**: 本実験は出力層 `lm_head` における 1 トークン argmax での検証です。後続検証（`tests/verify_improvements_1_2_4.py` / `tests/audit_kaczmarz_and_depth_4b.py`）では、単文編集後の WikiText-2 Test PPL 維持（`+0.0071 CE`）および 2 表現平均キーによる未知言い換え汎化 `8/10 (80%)` を確認しています。

### D. NVMe 外部知識バンク（実験的プロトタイプ）

任意のローカル文書フォルダを `np.memmap` ベースの外部知識バンクへ変換・検索する実験用ツール（[scripts/build_nvme_knowledge_bank.py](scripts/build_nvme_knowledge_bank.py)）および検証用小規模パック（[data/public_knowledge_pack_v1.jsonl](data/public_knowledge_pack_v1.jsonl), 200件 / `253 KB`）を同梱しています。

- **`Hoshiakari-4B-Distill-v1` + IDF ハイブリッド NVMe バンク実測**（[scripts/eval_external_knowledge_4b.py](scripts/eval_external_knowledge_4b.py), 8GB GPU Peak `3.88 GB`, 平均 `68.8 ms/query`）:
  - **棄権ゲート分離**: 回答可能 60 問の最小スコア `0.4385` vs 回答不能 50 問の最大スコア `0.2727`（マージン `+0.1658`）。閾値 `0.35` で **棄権 `50/50 (100%)`・ハルシネーション `0.0%`・誤拒否 `0/60`**。
  - **外部知識注入時の `Ans-CE`**: 正解根拠ヒット時は `36/60` でモデル単体より改善。
- **プロトタイプとしての注意**: 本外部知識バンクおよび同梱パックは**動作検証用の実験プロトタイプ**です。同名エンティティの異なる記録が混在する状態ではグローバル検索 Top-1 が衝突する（実測 `29/60`）ため、実運用では重複・矛盾レコードの剪定と、次期 15B 世代での学習済み `dsa_probe_head` 統合が必要です。

---

## 3. 既知の限界（Known Limitations）

1. **学習トークン数とデータ品質の不足**: `5.0B` トークンの事前学習では汎用知識・算術・コーディング能力が不足しており（GSM8K EM `0%`）、自由生成時に Web コーパス由来のノイズや合成カリキュラムタグが混入します。事前学習データの徹底的なフィルタリングと、数千〜数万件規模のクリーンな SFT/蒸留が必要です。
2. **4B における上位フラクタル階層（D4〜D6）の未学習と単調性修正**: 4B の学習後半をスループット優先で `max_fractal_levels = 3` に固定したため、修正前の素のチェックポイントでは未学習の `D4〜D6` ゲートとブロードキャスト希釈により `D6 (4.518)` で悪化していました。現行コード（`lueprism/models/seiritsu_fractal_lm.py`）では **Zero-Init 上位ゲート（`down_gate[3:] = 0`）＋固定ブロードキャスト係数** に修正し、`D2 (4.485) → D3 (4.452) → D6 (4.452, diff +0.000000)` の厳密単調性を確認済みです（ただし `D4〜D6` 自体の表現力獲得には上位学習が必要であり、現行 4B の実質有効深さは `D=3` です）。
3. **素の逐次デコード速度**: 現行の `SeiritsuFractalLM` 評価スクリプトは状態キャッシュなしのフル再計算ループのため `5〜6 tok/s` 程度です。ステートフルな DeltaNet 状態保持および CUDA Graph 化が今後の実装課題です。
4. **外部知識バンク・実験モジュール群のプロトタイプ段階**: NVMe 外部知識バンク（`scripts/build_nvme_knowledge_bank.py` / `data/public_knowledge_pack_v1.jsonl`）は動作検証用のプロトタイプであり、大規模運用時の自動重複排除・矛盾解決・学習済み `dsa_probe_head` との完全統合は今後の課題です。また、`tests/study_*` や `lueprism/models/chimera_allstar.py`、`universal_sensory_hub.py` に含まれる各種最適化・マルチモーダル・物理制御の実験コードも予備検証段階です。

---

## 4. 主なモジュール構成（本筋と実験サンドボックスの区別）

- **本筋（現行 4B 実測で使用しているコア実装）**:
  - `lueprism/models/seiritsu_fractal_lm.py` — `SeiritsuFractalLM`（3:1 DeltaNet + Bounded-Window 階層モデル本体）
  - `lueprism/optim/classical_mechanics.py` — 省メモリ最適化器（実験実装）
  - `scripts/train_fractal_seiritsu_cloud.py` — クラウド事前学習スクリプト
  - `scripts/h100_nanbeige_vector_distill_4b.py` — `Nanbeige4.3-3B-FP8` からの 2段階概念ベクトル蒸留
  - `scripts/sft_hoshiakari_4b_8gb.py` — 8GB GPU 向け FP8 凍結＋LoRA＋L1 軽量 SFT
  - `scripts/bench_hoshiakari_4b_practical.py` & `scripts/eval_distilled_4b_v1.py` — 8GB GPU 向け 4B 実測ベンチマーク一式
  - `scripts/build_nvme_knowledge_bank.py` & `scripts/eval_external_knowledge_4b.py` — NVMe 外部知識バンク構築・棄権ゲート検証（プロトタイプ）
  - `tests/verify_nullspace_kaczmarz_4b.py` & `tests/verify_improvements_1_2_4.py` — 共分散 Null-Space 射影編集・単調性検証
- **実験サンドボックス / レガシー（現行 4B 本筋では未使用・予備検証用）**:
  - `lueprism/models/soroban_head.py`, `chimera_allstar.py`, `universal_sensory_hub.py` — 次期構想・予備実験モジュール
  - `lueprism/backends/`, `lueprism/converter/`, `lueprism/kernels/`, `lueprism/upcycle/` — 初期 PHOTON 変換・実験ランタイム群

---

## 5. クイックスタート

```bash
pip install -r requirements.txt
pip install -e .

# 1) 重み不要ですぐ動かせる NVMe 外部知識バンク（プロトタイプ）の構築・検索
python scripts/build_nvme_knowledge_bank.py build --input data/public_knowledge_pack_v1.jsonl --out-dir banks/demo --hash-fallback
python scripts/build_nvme_knowledge_bank.py query --bank-dir banks/demo --hash-fallback --text "SakuraNet 識別コード" --top-k 3

# 2) 4B 実測ベンチマーク / 8GB SFT（独自に学習したチェックポイントを models/ に配置した場合）
python scripts/bench_hoshiakari_4b_practical.py
python scripts/sft_hoshiakari_4b_8gb.py
```

---

## 6. 参考研究（Selected References）

本リポジトリの設計および実験は以下の公開研究から着想・参照を得ています：
- **PHOTON** (`arXiv:2512.20687`) — 階層型自己回帰・コンテキスト圧縮
- **Gated DeltaNet** (`Yang et al., 2024/2025`) — 線形時間状態空間・Delta ルール
- **Over-Encoding / N-gram Input** (`ByteDance, 2025`) — N-gram 埋め込みによる小型モデル補強
- **MEMIT / AlphaEdit** (`Meng et al., 2023` / `Fang et al., 2024`) — 共分散前処理・Null-Space 射影による知識編集
- **Nanbeige4.3-3B** (`Nanbeige LLM Lab, 2026`, Apache-2.0) — Looped Transformer 教師モデルとして Stage 1/2 蒸留実験に使用

---

## 7. ライセンス

本リポジトリは [LuePrism Strictly Non-Commercial Dual License 1.0](LICENSE) の下で提供されています。

- **許可される利用**: 個人利用・学術研究・教育・非商用評価のみ。
- **禁止される利用**: コード・学習済み重み・アダプタ・派生物の一切の商用利用（商用 SaaS、有料 API、企業の社内業務利用等）。
- **特許権について**: 本ライセンスは、いかなる特許権または特許出願（2026年12月10日以降の出願を含む）の実施許諾も含みません。なお、本特許出願は公開されている先行論文の基礎的な理論や一般的手法を対象とするものではなく、複合的な階層学習・推論エンジンにおける固有のシステム構成・実装範囲に限定し、先行研究の領域に抵触しないよう配慮して出願しています。商用利用・特許実施許諾については別途お問い合わせください。
