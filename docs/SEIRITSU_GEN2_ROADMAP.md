# LuePrism × フラクタル星律 マスターロードマップ（Gen-1 → Gen-2）

> **目的**: 8GB GPU（RTX 5060 Ti）＋ 32GB RAM ＋ NVMe SSD の個人PC上で、フロンティアクラスの推論密度・104万トークン超長文・`0.29秒` 逆伝播ゼロ自己進化を両立する次世代パーソナル知能OSの完成。

---

## 第1段：Gen-1（今週・最短3日ルート — GCP無料クレジット内・自腹$0）

### Phase 1.1：`星明かり-1B`（現在 H100 で 2.0B tok 学習中・60%超）
- **構成**: `1,010.9M`（Active `320M`、INT4 `530MB` / FP8 `1.0GB` / BF16 `2.0GB`）
- **到着直後の検証（30分）**:
  1. 公開3大ベンチマーク（`scripts/eval_hoshiakari_public_benchmarks.py`: WikiText-2 / JMMLU-200 / GSM8K-30）
  2. 1Mコンテキスト実測＋**段ごとの寄与アブレーション（L6以下 vs L7〜L9）**
  3. `SeiritsuVectorEngine` ＋ `VectorAlgebraCartridgeBank`（`mint_pareto_cartridge`: `290ms / KL < 0.0001`・`0.06ms V_SWAP`）のライブ実戦デモ

### Phase 1.2：`星明かり-4B` 原型（最短3日・`--mode fractal-seiritsu-4b`）
- **起動コマンド**: `python scripts/run_gcp_gpu.py --gpu H100 --mode fractal-seiritsu-4b`
- **高速化スタック**: `1B → 4B` 自動無痛成長（`--grow-from`）＋ **`--depth-climb`（D2→D3→D6）× `--compile-model`**（ローカル実証 `4.28×`）＋ 先生VRAM `0GB` → 5.0B tok を約2〜2.5日（約$80〜$95クレジット）で完走
- **Stage B 仕上げ**:
  - `MinPair CLP` ＋ `U4 Metabolic ATP` ＋ `SeiritsuSelfEvolve`（3層検証RLVR）
  - **Immune-25% ノイズ免疫仕上げ**（極悪50%ノイズ劣化 `-18%` 実証済み）
  - **超長文仕上げ（`seq=65K〜262K` 数百ステップ）**で L7〜L8 に実勾配を通す

### Phase 1.3：`LuePrism OS` 実戦アプリ統合（稼働開始済み）
- OpenAI互換ローカルHTTPサーバー＆対話CLI（`scripts/serve_lueprism_os.py`: `/v1/chat/completions`, `/v1/vector/mint`, `/v1/vector/swap`, `/v1/vector/bank`, `/v1/vector/save` — `Mini-Hoshiakari` 実機で `254ms / KL=0.0005` ライブ完全一致生成＆即時差し替え実証済み）
- `uncertainty_head` 発火時の **`0.49ms` 可逆ズームイン自動割り込み**（65,536分の1圧縮マップ × 可逆1ページ復元）
- **主戦場ベンチマーク3冠取得**: `MQuAKE / TOFU`（知識改定＆忘却）・`LongMemEval`（長期記憶）・`RULER 1M @ 8GB GPU`（統一7ベンチ `scripts/eval_lueprism_flagship_suite.py`）
- → 実測レポートを武器に **研究者グラント（TRC等）／スタートアップクレジット（Founders Hub / Google for Startups / 未踏アドバンスト）** 獲得へ

---

## 第2段：LuePrism OS v2（推論・記憶・空間変換OSの超強化 — Gen-1/Gen-2共通）

モデル本体の世代交代と独立して、OS側だけで知能密度・記憶容量・速度を劇的に押し上げる4大武器：

| # | LuePrism OS v2 武器 | 実測根拠・狙い |
| :--- | :--- | :--- |
| **OS-1** | **Matérn-OT 異モデル空間ブリッジ ＋ 世代交代ハイブリッド移行** (`MaternKernelBridge`) | 同一分布の異語彙・異次元間（151K語彙 1.5B → 49K語彙 52M）では **`19〜36ms`・`CKA=0.982〜0.995`・`OT Top-1=47.2%`** を実証。一方、極端な短文パディング等の分布外（OOD）への生キー直接移植は `Top-1=3.3%` まで劣化することも実測判明（`study_cross_model_cartridge_teleport.py`）。よって **空間蒸留・同一分布検索は `MaternKernelBridge`、`1B→4B` 世代移行時のカートリッジ再装着は原典ミニ要約からの `0.33秒/個` 再鋳造** と役割を明確分離し、100%無劣化の永続記憶OSを実現。 |
| **OS-2** | **Matérn-5/2 Token MaxSim ルーター（本統合＆実証済み）** | `VectorAlgebraCartridgeBank` へ本統合完了。公式統一7ベンチの30エキスパート未知言い換えルーティングが **`Top-1: 60.0% → 100.0%`・`Top-3: 70.0% → 100.0%`** へ跳ね上がり、誤ルーティング消滅により Anchor KL も **`0.0036 → 0.001155`（3.1×改善）**・CE改善 `-10.20` を達成！ |
| **OS-3** | **フラクタル L2〜L4 潜在プロトコル（10×〜64× 超圧縮バス）** | フラクタル星律モデル同士や外部知識ベースとのやり取りをテキスト（生バイト）ではなく **L2（4×）〜L4（64×）概念ベクトル列** のまま直結。普段は超圧縮スキャンで10倍速思考し、精密照合が必要な1ページだけ `0.49ms` 可逆ズームインで原典復元。 |
| **OS-4** | **夜間オート・コンパクション（Sleep Consolidation）** | アイドル時に Dual Pareto `C_anchor` 保護下で、日中に増えたカートリッジ群を自動クラスター統合・直交化・旧版パージ（`V_SWAP`）・頻出知識のL2概念層昇格を実行。長期運用でもメモリ肥大ゼロ・劣化ゼロを維持。 |

---

## 第3段：Gen-2（`フラクタル星律 v2` — 8B〜32B @ 8GB GPU 次世代完全体）

Gen-1の検証で得られた全ブレイクスルーをゼロから一体設計する次世代アーキテクチャ：

| # | Gen-2 コア技術 | 実測根拠・狙い |
| :--- | :--- | :--- |
| **1** | **連続フーリエ・スケール標準内蔵** (`ContinuousScaleGenerator`) | `study_continuous_scale_extrapolation.py` で学習内 `-0.0350 CE`・16倍長外挿 `-0.0375 CE`・未見段劣化 **`-58%`** 実証。未学習段（L7〜L10）を構造的に消滅させ、16Mトークンへ滑らか外挿。 |
| **2** | **異種ビット幅・極限知能密度**（コア `1.58-bit Ternary` × L1/ALU `FP8`） | 序盤BF16で爆速学習 → 後半クールダウンでコアを1.58-bit化（Late-Stage Ternary Annealing）。**8Bが `1.6GB`、32Bすら `6.4GB`** で8GB GPUに丸ごと常駐。 |
| **3** | **脳内ネイティブ Dual-Bus ベクトルALU** | L1出口だけでなく **L2概念層にも専用ベクトルALUバス** を標準内蔵。`mint_pareto_cartridge`（`254ms / KL=0.0005`）と `0.06ms V_SWAP` を事前学習段階から前提とした脳構造へ。 |
| **4** | **フラクタル結晶化デコーダ**（非同期・島状並列生成） | L2〜L9の連続潜在背骨から確信度の高い骨格（4〜16トークン）を一気に確定 → 2ステップで隙間を並列補完。1文字ずつ生成の壁を破壊（推論 **3〜5×**）。 |
| **5** | **着せ替えL1 1Mマルチモーダル脳** | 思考コア（L2〜L9）を凍結し、L1入口だけ画像・音声・操作ログへ着せ替え可能に。100万フレーム級の動画・音声・コード・テキストを単一の `LuePrism` 記憶空間で統合。 |
| **6** | **2段階 Matérn マルチティーチャー空間移植** (`MaternKernelBridge`) | A/B検証で `Matérn-5/2` は `Linear Ridge` に **`-0.0683 Val CE` で圧勝**する一方、Step 0（ランダム初期化）からの強荷重蒸留は生CEを阻害することを確認。**Stage A（0〜80%）は純粋CE＋`Depth-Climbing（4.28×）` で基礎脳を最速形成 → Stage B（80〜100%）のWarm-Start後に `w=0.05〜0.10` で Qwen4 / DeepSeek / Gemma の `z_l2` 教師空間を同時移植**＋`Immune-25%`仕上げ。 |

---

## 第4段：Gen-3 フロンティア実証済み武器（RTX 5060 Ti 検証済み）

Gen-2（連続フーリエ・スケール × 1.58-bit Ternary コア × 4xスキップ推論）のさらに先へ突き抜ける2つの新ブレイクスルーをローカル52M単一エポックA/Bで実証済み：

| # | Gen-3 新技術 | 実測結果（200 step 単一エポック厳格A/B） |
| :--- | :--- | :--- |
| **G3-1** | **Salience-Weighted Surprise Chunking** (`study_gen3_adaptive_chunking.py`) | わずか **320パラメータ** の重要度ゲーティングを L1→L2 圧縮前に挟むだけで、**Val CE `-0.1934`（PPL `-17.6%`）かつ速度劣化ゼロ（`9,769 → 10,355 tok/s`）** の圧倒的タダ勝ちを実証！ |
| **G3-2** | **L2 Silent Latent CoT (`K=3`)** (`study_gen3_latent_cot.py`) | 追加レイヤー **0層**（スカラーゲート3個のみ）で L2 概念コアを3回サイレント潜在思考ループさせるだけで、**Val CE `-0.1851`（PPL `-16.9%`）** を達成！推論時は `uncertainty_head` 発火の難問時だけ `K=3` に切り替える適応思考へ発展可能。 |

---

## 検証済み「不採用」リスト（二度と繰り返さない）
- `Causal W-Cycle`（速度-43%・CE悪化）
- `MoD`（フラクタル星律の `O(T)` コアでは `0.83×` と逆効果 → 縦間引き `Depth-Climbing` を採用）
- 事前学習序盤からのノイズ混入（Stage Aは100%クリーン、ノイズ免疫はStage Bのみ）
- 事前学習序盤（Step 0）からの強荷重ベクトル蒸留（`w=0.45` は生CE阻害 → Warm-Start 後の Stage B 軽荷重 `w=0.05〜0.10` のみ）
- 事後 `P_null @ M` 射影でのライブ生成（ターゲット出力が弱まる → 分母共分散罰則の **Dual Pareto `C_anchor`** を採用）
- 分数べき Minkowski カーネル (`p=0.65`) / SpecLam（純粋 `Matérn-5/2 / 3/2` + 定数 `lam` に敗北）
- 事前学習序盤からの1.58-bit QAT / Logit自己蒸留 / 逆伝播カット（序盤はBF16フル逆伝播、誕生後は逆伝播0%）
