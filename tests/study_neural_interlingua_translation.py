r"""Neural Interlingua (Artificial-Language Common Vector Space) Verification on Real Hoshiakari-1B!

Tests whether projecting Japanese, English, and Code/Math into a shared L2 Neural Interlingua
via closed-form `MaternKernelBridge` (zero backprop, <50ms) dramatically boosts:
  1. Unseen JP <-> EN cross-lingual semantic alignment (ValCos, Retrieval Top-1 / Top-5)
  2. Zero-shot JP -> Code/Logic retrieval via Interlingua WITHOUT ever training direct JP-Code pairs!
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.alignment.optimal_vector_bridge import MaternKernelBridge
from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM

MODEL_1B = Path(r"models/Hoshiakari-1B-FractalSeiritsu")

# 36 clean parallel triplets: (Japanese, English, Code/Logic Formal Representation)
TRIPLETS = [
    ("東京は日本の首都である。", "Tokyo is the capital of Japan.", "capital_of('Japan') == 'Tokyo'"),
    ("水は摂氏百度で沸騰する。", "Water boils at one hundred degrees Celsius.", "boiling_point('H2O', unit='C') == 100"),
    ("地球は太陽の周りを公転している。", "The Earth orbits around the Sun.", "orbit(body='Earth', center='Sun')"),
    ("光速は毎秒約三十万キロメートルである。", "The speed of light is about 300,000 kilometers per second.", "SPEED_OF_LIGHT_KMS = 299792.458"),
    ("三角形の内角の和は百八十度である。", "The sum of interior angles of a triangle is 180 degrees.", "sum(triangle.angles) == 180"),
    ("リストの要素を昇順に並び替える。", "Sort the elements of the list in ascending order.", "sorted_list = sorted(items)"),
    ("配列の合計値を計算して返す。", "Compute and return the sum of the array.", "return sum(arr)"),
    ("ファイルを開いて全行を読み込む。", "Open the file and read all lines.", "lines = open(path).readlines()"),
    ("文字列を小文字に変換する。", "Convert the string to lowercase.", "s_lower = text.lower()"),
    ("辞書から指定したキーの値を取得する。", "Retrieve the value for a given key from the dictionary.", "val = mapping.get(key)"),
    ("空のスタックに新しい要素を追加する。", "Push a new element onto an empty stack.", "stack.append(item)"),
    ("二つの整数の最大公約数を求める。", "Find the greatest common divisor of two integers.", "g = math.gcd(a, b)"),
    ("素数かどうかを判定する関数を定義する。", "Define a function to check whether a number is prime.", "def is_prime(n): return n > 1 and all(n % i for i in range(2, int(n**0.5)+1))"),
    ("ネットワーク接続がタイムアウトしたため再試行する。", "Retry because the network connection timed out.", "except TimeoutError: retry()"),
    ("行列の積を計算し転置を返す。", "Compute the matrix product and return its transpose.", "return (A @ B).T"),
    ("データベースのテーブルから重複行を削除する。", "Delete duplicate rows from the database table.", "SELECT DISTINCT * FROM records;"),
    ("現在時刻を標準形式で出力する。", "Print the current timestamp in standard format.", "print(datetime.now().isoformat())"),
    ("ベクトルの長さを一に正規化する。", "Normalize the vector to unit length.", "v_norm = v / np.linalg.norm(v)"),
    ("条件が真の間ループを継続する。", "Continue the loop while the condition is true.", "while condition: step()"),
    ("エラーが発生したら例外を捕捉してログに記録する。", "Catch the exception and log it if an error occurs.", "try: run()\nexcept Exception as e: log.error(e)"),
    ("人工衛星の軌道高度は三万五千キロメートルである。", "The satellite orbital altitude is 35,000 kilometers.", "satellite.altitude_km = 35000"),
    ("気温が零度を下回ると水が凍る。", "Water freezes when temperature drops below zero degrees.", "if temp_c < 0: state = 'ice'"),
    ("植物は光合成によって酸素を生成する。", "Plants produce oxygen through photosynthesis.", "photosynthesis(co2, h2o, light) -> o2"),
    ("重力加速度は約九点八メートル毎秒毎秒である。", "Gravitational acceleration is about 9.8 meters per second squared.", "G_ACCEL = 9.80665"),
    ("パスワードを安全にハッシュ化して保存する。", "Hash the password securely before storing it.", "digest = hashlib.sha256(pw.encode()).hexdigest()"),
    ("画像サイズを幅二百五十六ピクセルに縮小する。", "Resize the image to 256 pixels wide.", "img = img.resize((256, 256))"),
    ("JSON形式の文字列をオブジェクトへ解析する。", "Parse the JSON string into an object.", "obj = json.loads(raw_json)"),
    ("並列スレッドを用いて処理を高速化する。", "Speed up processing using parallel threads.", "ThreadPoolExecutor().map(fn, tasks)"),
    ("メモリ使用量が上限を超えたらキャッシュを解放する。", "Clear the cache when memory usage exceeds the limit.", "if mem_mb > MAX_MB: cache.clear()"),
    ("勾配のノルムを最大値一に制限する。", "Clip the gradient norm to a maximum value of one.", "torch.nn.utils.clip_grad_norm_(params, 1.0)"),
    ("確率分布のエントロピーを計算する。", "Calculate the entropy of the probability distribution.", "H = -(p * torch.log(p + 1e-9)).sum()"),
    ("二つのベクトル間のコサイン類似度を求める。", "Compute the cosine similarity between two vectors.", "sim = F.cosine_similarity(u, v, dim=-1)"),
    ("データセットを訓練用と検証用に分割する。", "Split the dataset into training and validation sets.", "train, val = data[:-k], data[-k:]"),
    ("最小値を達成するインデックスを返す。", "Return the index that achieves the minimum value.", "idx = int(np.argmin(scores))"),
    ("再帰関数を用いて階乗を計算する。", "Calculate factorial using a recursive function.", "def fact(n): return 1 if n <= 1 else n * fact(n - 1)"),
    ("バイナリ探索でソート済み配列から値を探す。", "Search for a value in a sorted array using binary search.", "pos = bisect.bisect_left(arr, target)"),
]


@torch.no_grad()
def encode_l2(model: SeiritsuFractalLM, tok: Tokenizer, texts: list[str], dev: torch.device) -> torch.Tensor:
    vecs = []
    for t in texts:
        ids = tok.encode(t).ids
        if len(ids) < 8:
            ids = ids + [0] * (8 - len(ids))
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_fractal(x, return_aux=True)
            h = out["hidden_states"][0].float().mean(dim=0)
        vecs.append(F.normalize(h, dim=-1))
    return torch.stack(vecs, dim=0)


def eval_retrieval(q: torch.Tensor, k: torch.Tensor) -> tuple[float, float, float]:
    qn = F.normalize(q.float(), dim=-1)
    kn = F.normalize(k.float(), dim=-1)
    sim = qn @ kn.t()
    n = sim.shape[0]
    cos_diag = float(sim.diag().mean().item())
    top1 = float((sim.argmax(dim=-1) == torch.arange(n, device=sim.device)).float().mean().item()) * 100.0
    top5_idx = sim.topk(min(5, n), dim=-1).indices
    top5 = float((top5_idx == torch.arange(n, device=sim.device).unsqueeze(-1)).any(dim=-1).float().mean().item()) * 100.0
    return cos_diag, top1, top5


def main() -> None:
    dev = torch.device("cuda")
    print("==========================================================================")
    print(" NEURAL INTERLINGUA (ARTIFICIAL-LANGUAGE VECTOR SPACE) ON HOSHIAKARI-1B")
    print("==========================================================================")
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(MODEL_1B / "tokenizer.json"))
    model = SeiritsuFractalLM.from_pretrained(str(MODEL_1B), device="cuda", dtype=torch.bfloat16)
    model.eval()
    print(f"[Loaded Hoshiakari-1B] {time.perf_counter() - t0:.2f}s", flush=True)

    jp_texts = [x[0] for x in TRIPLETS]
    en_texts = [x[1] for x in TRIPLETS]
    cd_texts = [x[2] for x in TRIPLETS]

    X_jp = encode_l2(model, tok, jp_texts, dev)
    X_en = encode_l2(model, tok, en_texts, dev)
    X_cd = encode_l2(model, tok, cd_texts, dev)

    # Split: 24 calibration / 12 completely unseen validation triplets!
    n_cal = 24
    jp_tr, jp_va = X_jp[:n_cal], X_jp[n_cal:]
    en_tr, en_va = X_en[:n_cal], X_en[n_cal:]
    cd_tr, cd_va = X_cd[:n_cal], X_cd[n_cal:]

    # 1. Raw space (no Interlingua)
    c_raw_je, t1_raw_je, t5_raw_je = eval_retrieval(jp_va, en_va)
    c_raw_jc, t1_raw_jc, t5_raw_jc = eval_retrieval(jp_va, cd_va)
    print(f"[1. Raw L1/L2 Space (No Bridge)]     JP->EN: Cos={c_raw_je:.4f} Top1={t1_raw_je:5.1f}% Top5={t5_raw_je:5.1f}% | JP->Code: Cos={c_raw_jc:.4f} Top1={t1_raw_jc:5.1f}% Top5={t5_raw_jc:5.1f}%")

    # 2. Linear Ridge direct JP->EN
    t0 = time.perf_counter()
    mu_x = jp_tr.mean(0, keepdim=True)
    mu_y = en_tr.mean(0, keepdim=True)
    Xc, Yc = jp_tr - mu_x, en_tr - mu_y
    W_lin = torch.linalg.solve(Xc.t() @ Xc + 0.5 * torch.eye(Xc.shape[1], device=dev), Xc.t() @ Yc)
    jp_va_lin = (jp_va - mu_x) @ W_lin + mu_y
    dt_lin = (time.perf_counter() - t0) * 1000.0
    c_lin, t1_lin, t5_lin = eval_retrieval(jp_va_lin, en_va)
    print(f"[2. Linear Ridge Direct ({dt_lin:4.1f}ms)]    JP->EN: Cos={c_lin:.4f} Top1={t1_lin:5.1f}% Top5={t5_lin:5.1f}%")

    # 3. Neural Interlingua (Shared Artificial Vector Space Z_IL = normalized(EN) anchor; JP->IL and Code->IL trained independently!)
    # Notice: JP and Code NEVER see each other during calibration -> true 2N Zero-Shot Interlingua translation!
    t0 = time.perf_counter()
    Z_il_tr = en_tr  # Interlingua pivot space (can be any canonical latent anchor)
    d = jp_tr.shape[1]
    br_jp_to_il = MaternKernelBridge(d, d).to(dev)
    br_jp_to_il.fit_closed_form(jp_tr, Z_il_tr)
    br_cd_to_il = MaternKernelBridge(d, d).to(dev)
    br_cd_to_il.fit_closed_form(cd_tr, Z_il_tr)
    dt_il = (time.perf_counter() - t0) * 1000.0

    jp_va_il = br_jp_to_il.transform_to_target(jp_va)
    cd_va_il = br_cd_to_il.transform_to_target(cd_va)

    c_il_je, t1_il_je, t5_il_je = eval_retrieval(jp_va_il, en_va)
    c_il_jc, t1_il_jc, t5_il_jc = eval_retrieval(jp_va_il, cd_va_il)
    print(f"[3. Neural Interlingua ({dt_il:4.1f}ms)]     JP->EN: Cos={c_il_je:.4f} Top1={t1_il_je:5.1f}% Top5={t5_il_je:5.1f}% | ZERO-SHOT JP->Code: Cos={c_il_jc:.4f} Top1={t1_il_jc:5.1f}% Top5={t5_il_jc:5.1f}%")


if __name__ == "__main__":
    main()
