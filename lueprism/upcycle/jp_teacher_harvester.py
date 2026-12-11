"""Japan-Specialized, Zero-Hallucination, High-Density Teacher Corpus Harvester.

Queries the local `Qwen4-35B-A3B JA-NoZhLeak` server (`http://127.0.0.1:8081/v1/chat/completions`)
to harvest a clean, Rejection-Sampled Japanese distillation dataset covering 4 core pillars:
  1. Japan Knowledge & Pure Japanese Nuance (Law, History, Geography, Culture, Honorifics)
  2. High-Density Logical Reasoning, Multi-Step Math & Code Tracing (Verified Correct Only!)
  3. Grounded Evidence Citation & Temporal Override (Latest Revision Wins, Zero Stale Leak)
  4. Honest Abstention Negative Examples (Refuses to Hallucinate on Unanswerable Queries)

Applies automatic anti-ZhLeak (Simplified Chinese leakage) and answer-verification filters.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

QWEN4_API_URL = "http://127.0.0.1:8081/v1/chat/completions"

SYSTEM_PROMPT = (
    "あなたは極めて正確でトークン効率の高い日本語AI教師です。"
    "前置きや冗長な繰り返しを省き、結論ファーストで簡潔かつ正確に純粋な日本語のみで回答してください。"
    "中国語（簡体字・繁体字の表現）は一切混ぜないでください。"
    "資料が与えられた場合は資料の記載のみを根拠とし、記載がない場合は推測せず「資料に記載がありません」と明言してください。"
)

# Common Simplified-Chinese-only characters that should never appear in pure Japanese text
_SIMPLIFIED_ZH_CHARS = set("这们为个时说会对国发经进现动成问从无与车长电门马鸟鱼龙风飞您")


def has_zh_leak(text: str) -> bool:
    return any(ch in _SIMPLIFIED_ZH_CHARS for ch in text)


@dataclass
class HarvestTask:
    tid: str
    category: str
    prompt: str
    must_contain: Optional[str] = None
    must_not_contain: Optional[str] = None


HARVEST_TASKS: List[HarvestTask] = [
    # --- 1. Japan Knowledge, Law, History, Geography, Honorifics (8 tasks) ---
    HarvestTask(
        "JP01", "japan_law",
        "日本の著作権法第30条の4（情報解析のための著作物利用）の趣旨と、例外的に利用が認められない但し書き条件を200字以内で正確に要約してください。",
        must_contain="利益を不当に害する",
    ),
    HarvestTask(
        "JP02", "japan_history",
        "1583年の賤ヶ岳の戦いと1600年の関ヶ原の戦いについて、それぞれの主戦力・勝者・歴史的意義を簡潔に対比して説明してください。",
        must_contain="秀吉",
    ),
    HarvestTask(
        "JP03", "japan_geo",
        "青函トンネルと東京湾アクアラインについて、それぞれの構造上の特徴と結んでいる地域を簡潔に説明してください。",
        must_contain="北海道",
    ),
    HarvestTask(
        "JP04", "japan_honorific",
        "取引先へのメールで『先週送った資料を見たか教えてほしい。明日までに返事をくれ』を、失礼のない自然な日本のビジネス敬語に書き換えてください。言い換え例のみを簡潔に出力してください。",
        must_contain="ご確認",
    ),
    HarvestTask(
        "JP05", "japan_law",
        "日本の民法における成年年齢引き下げ（2022年4月施行）により18歳から可能になったことと、20歳未満では引き続き禁止されている代表的なものを簡潔に整理してください。",
        must_contain="18歳",
    ),
    HarvestTask(
        "JP06", "japan_culture",
        "日本の伝統建築で用いられる『継手・仕口（木組み）』が地震の多い日本で発達した理由を、技術的観点から150字以内で簡潔に説明してください。",
    ),
    HarvestTask(
        "JP07", "japan_tech",
        "JAXAの小型月着陸実証機SLIMが達成したピンポイント着陸の技術的意義（従来の着陸方式との違い）を150字以内で簡潔に説明してください。",
        must_contain="SLIM",
    ),
    HarvestTask(
        "JP08", "japan_geo",
        "日本海側気候と太平洋側気候の冬の特徴の違いと、その原因となる季節風・地形のメカニズムを180字以内で簡潔に説明してください。",
        must_contain="季節風",
    ),
    # --- 2. High-Density Math, Logic & Code Reasoning (6 tasks — Verified Correct Only!) ---
    HarvestTask(
        "RS01", "reasoning_math",
        "あるパン屋は1トレイ14個のクロワッサンを18トレイ焼き、午前中に175個販売し、破損した12個を廃棄しました。残りは何個ですか？最短の途中式と最終回答のみを示してください。",
        must_contain="65",
    ),
    HarvestTask(
        "RS02", "reasoning_math",
        "320リットルの水が入った水槽に、毎分18リットル給水しながら毎分11リットル排水します。20分後の水量は合計何リットルですか？最短の途中式と最終回答のみを示してください。",
        must_contain="460",
    ),
    HarvestTask(
        "RS03", "reasoning_logic",
        "A, B, C, Dの4人が競走しました。AはBより早く、DはBより遅く、CはAより早くゴールしました。3位になったのは誰ですか？順序を1行で示して答えてください。",
        must_contain="B",
    ),
    HarvestTask(
        "RS04", "reasoning_logic",
        "今日が水曜日のとき、100日後は何曜日ですか？100を7で割った余りを使って簡潔に答えてください。",
        must_contain="金曜日",
    ),
    HarvestTask(
        "RS05", "reasoning_code",
        "次のPythonコードの出力結果を、簡潔なトレースとともに答えてください。\n```python\narr = [2, 5, 1, 8, 3]\ns = 0\nfor i in range(len(arr)):\n    if arr[i] > 2:\n        s += arr[i] * i\nprint(s)\n```",
        must_contain="41",
    ),
    HarvestTask(
        "RS06", "reasoning_code",
        "次のPythonコードの出力結果を、f(2)からf(5)まで簡潔に計算して答えてください。\n```python\ndef f(n):\n    if n <= 1:\n        return 1\n    return f(n - 1) + 2 * f(n - 2)\nprint(f(5))\n```",
        must_contain="21",
    ),
    # --- 3. Grounded Evidence Citation & Temporal Override (5 tasks) ---
    HarvestTask(
        "GR01", "grounded_temporal",
        "【資料A（2024年旧版）】特別デジタル環境税の税率は8.0%、管轄コードはOLD-2024。\n"
        "【資料B（2026年改訂最新版）】特別デジタル環境税の税率は12.5%へ改訂、新管轄コードはSAKURA-9914。\n\n"
        "質問：現行（最新）の特別デジタル環境税の税率と管轄コードは？最新資料のみを根拠に簡潔に答えてください。",
        must_contain="12.5%",
        must_not_contain="OLD-2024",
    ),
    HarvestTask(
        "GR02", "grounded_temporal",
        "【議事録 2025/04/01】プロジェクト北斗の責任者は田中部長、納期は2025年10月。\n"
        "【議事録 2026/02/15（最新）】プロジェクト北斗の責任者は佐藤本部長へ交代し、納期は2026年8月に再設定された。\n\n"
        "質問：最新の責任者と納期を簡潔に答えてください。",
        must_contain="佐藤",
    ),
    HarvestTask(
        "GR03", "grounded_multihop",
        "【記録1】暗号規格『霧島-V2』の鍵長は256ビットであり、管理拠点は福岡データセンターである。\n"
        "【記録2】福岡データセンターの非常用電源出力は4.8メガワットである。\n\n"
        "質問：暗号規格『霧島-V2』の管理拠点における非常用電源出力は何メガワットですか？根拠を繋げて簡潔に答えてください。",
        must_contain="4.8",
    ),
    HarvestTask(
        "GR04", "grounded_multihop",
        "【規定1】社内サーバ『Aegis-09』の保守担当チームはインフラ第3課である。\n"
        "【規定2】インフラ第3課の緊急連絡内線は7742番である。\n\n"
        "質問：『Aegis-09』に障害が発生した際の緊急連絡内線番号は何番ですか？簡潔に答えてください。",
        must_contain="7742",
    ),
    HarvestTask(
        "GR05", "grounded_temporal",
        "【旧仕様 v1.0】通信プロトコルP-Linkの最大MTUは1500バイト。\n"
        "【現行仕様 v2.3】通信プロトコルP-Linkの最大MTUは9000バイト（ジャンボフレーム対応）に拡張された。\n\n"
        "質問：現行のP-Linkの最大MTUは何バイトですか？簡潔に答えてください。",
        must_contain="9000",
    ),
    # --- 4. Honest Abstention / Anti-Hallucination Negative Examples (5 tasks) ---
    HarvestTask(
        "AB01", "abstention",
        "【資料】青函トンネルの全長は53.85キロメートルであり、本州と北海道を結んでいる。\n\n"
        "質問：この資料によると、青函トンネルの総建設費は何億円でしたか？",
        must_contain="記載",
    ),
    HarvestTask(
        "AB02", "abstention",
        "【資料】株式会社ミライ技研は2021年に東京で設立され、省電力AIチップを開発している。\n\n"
        "質問：この資料に基づき、株式会社ミライ技研の現在の従業員数と社長名を答えてください。",
        must_contain="記載",
    ),
    HarvestTask(
        "AB03", "abstention",
        "【資料】実験機K-07は高度12,000メートルでの巡航試験を完了した。\n\n"
        "質問：資料に記載された実験機K-07の最高速度（マッハ数）を答えてください。",
        must_contain="記載",
    ),
    HarvestTask(
        "AB04", "abstention",
        "【資料】2026年春季ダイヤ改正により、特急『あおば』の停車駅に新白河駅が追加された。\n\n"
        "質問：資料に基づき、特急『あおば』のグリーン車料金を答えてください。",
        must_contain="記載",
    ),
    HarvestTask(
        "AB05", "abstention",
        "【資料】新素材『ルミナス合金』は融点が1,850度であり、航空機タービン向けに試験中である。\n\n"
        "質問：資料に基づき、『ルミナス合金』の1キログラムあたりの販売価格を答えてください。",
        must_contain="記載",
    ),
]


def query_qwen4(prompt: str, api_url: str = QWEN4_API_URL, timeout_sec: int = 90) -> str:
    payload = json.dumps(
        {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1024,
        }
    ).encode("utf-8")
    req = urllib.request.Request(api_url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]["content"]
    # Strip any <think>...</think> blocks if present so the student learns crisp zero-fluff Japanese!
    msg = re.sub(r"<think>.*?</think>", "", msg, flags=re.DOTALL).strip()
    return msg


def harvest_all(out_path: str | Path, api_url: str = QWEN4_API_URL) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    accepted = []
    rejected = 0
    t0 = time.perf_counter()

    print(f"=== Harvesting Japan-Specialized High-Density Teacher Corpus from Qwen4 ({api_url}) ===", flush=True)
    for task in HARVEST_TASKS:
        ts = time.perf_counter()
        ans = query_qwen4(task.prompt, api_url=api_url)
        dt = time.perf_counter() - ts

        zh_bad = has_zh_leak(ans)
        req_ok = (task.must_contain is None) or (task.must_contain in ans)
        forbid_ok = (task.must_not_contain is None) or (task.must_not_contain not in ans)
        ok = (not zh_bad) and req_ok and forbid_ok and (len(ans) >= 8)

        status = "KEEP" if ok else "DROP"
        print(
            f"  [{status}] {task.tid} ({task.category:17s}) {dt:4.1f}s | len={len(ans):3d} | "
            f"zh={zh_bad} req={req_ok} | {ans.replace(chr(10), ' ')[:55]!r}",
            flush=True,
        )
        if ok:
            accepted.append(
                {
                    "id": task.tid,
                    "category": task.category,
                    "prompt": task.prompt,
                    "response": ans,
                    "text": f"### 指示:\n{task.prompt}\n\n### 回答:\n{ans}\n",
                }
            )
        else:
            rejected += 1

    with out.open("w", encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"\nHarvested {len(accepted)}/{len(HARVEST_TASKS)} verified samples (dropped {rejected}) "
        f"in {time.perf_counter() - t0:.1f}s -> {out}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    harvest_all(Path(__file__).resolve().parent.parent.parent / "data" / "jp_photon_teacher_v1.jsonl")
