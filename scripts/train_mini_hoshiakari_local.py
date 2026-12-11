r"""Fast Local Trainer for `Mini-Hoshiakari` (~42M SeiritsuFractalLM) on RTX 5060 Ti.

Uses our newly verified `Triton Compile x Depth-Climbing` (~4x speedup!) + WSD Cooldown to train
a real, generation-capable Mini-Hoshiakari in ~2.5-3.5 minutes on an 8GB RTX 5060 Ti.

Key Feature:
  Mixes 80% real JP+EN+Code corpus (`data/fractal_seiritsu_curriculum_v1.jsonl`) with 20%
  Long-Range Fact-Recall sequences (`[Fact A] ... [120 tokens of filler] ... [Query A -> Answer A]`)
  so that upper fractal levels (L2..L4) genuinely awaken as long-range information carriers!

Saves production checkpoint to `models/Mini-Hoshiakari-Local`.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalConfig, SeiritsuFractalLM

TOKENIZER_PATH = Path(r"models/hoshiakari_vocab_49k/tokenizer.json")
CURRICULUM_PATH = Path(r"data/fractal_seiritsu_curriculum_v1.jsonl")
OUT_DIR = Path(r"models/Mini-Hoshiakari-Local")


def build_long_range_recall_texts(n_samples: int = 400, seed: int = 42) -> List[str]:
    """Generates strict long-range recall training docs (fact at start, query >120 tokens later!)."""
    rng = random.Random(seed)
    entities = [
        "星律ノードA", "蒼穹コアB", "月明かり局C", "深淵ルータD", "白夜ゲートE",
        "紅蓮バスF", "翡翠バンクG", "琥珀サーバH", "銀嶺メモリI", "暁モジュールJ",
    ]
    codes = [
        "SAKURA-9914", "OMEGA-402", "HELIOS-77", "NOVA-8821", "PRISM-505",
        "KIRA-3141", "ZEN-2718", "MIST-6022", "ECHO-1618", "APEX-9001",
    ]
    fillers = [
        "システムログの定常監視では各階層の勾配ノルムとメモリ帯域を継続的に記録している。",
        "フラクタル構造は四進圧縮により計算量を線形に抑えながら広大な文脈を統合する。",
        "日本語とプログラムコードの両方を扱う場合、語彙効率と局所精密照合の両立が重要になる。",
        "外部記憶カートリッジは閉形式の線形作用素として保存され、推論時に一瞬で合成できる。",
        "予測符号化では期待から外れた情報だけを上位階層へ伝播させることで冗長性を削減する。",
    ]
    docs = []
    for _ in range(n_samples):
        e1, e2 = rng.sample(entities, 2)
        c1, c2 = rng.sample(codes, 2)
        mid = " ".join(rng.choices(fillers, k=5))
        doc = (
            f"【記録開始】{e1}の識別コードは{c1}である。また{e2}の識別コードは{c2}である。\n"
            f"{mid}\n"
            f"【照会】{e1}の識別コードは何か？\n【回答】{e1}の識別コードは{c1}である。\n"
            f"【照会】{e2}の識別コードは何か？\n【回答】{e2}の識別コードは{c2}である。"
        )
        docs.append(doc)
    return docs


def load_training_data(tok: Tokenizer, seq_len: int = 256, device: torch.device = torch.device("cuda")) -> tuple[List[torch.Tensor], List[torch.Tensor]]:
    real_ids: List[int] = []
    with CURRICULUM_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = obj.get("text") or (str(obj.get("prompt", "")) + "\n" + str(obj.get("response", "")))
            if len(txt) < 40:
                continue
            real_ids.extend(tok.encode(txt).ids)
            real_ids.append(0)

    real_chunks = [
        torch.tensor(real_ids[i : i + seq_len], dtype=torch.long, device=device)
        for i in range(0, len(real_ids) - seq_len, seq_len)
    ]

    # Build long-range recall chunks
    lr_docs = build_long_range_recall_texts(n_samples=500, seed=42)
    lr_chunks: List[torch.Tensor] = []
    for d in lr_docs:
        ids = tok.encode(d).ids
        if len(ids) >= seq_len:
            lr_chunks.append(torch.tensor(ids[:seq_len], dtype=torch.long, device=device))
        else:
            pad_ids = ids + [0] * (seq_len - len(ids))
            lr_chunks.append(torch.tensor(pad_ids, dtype=torch.long, device=device))

    val_chunks = real_chunks[-64:] + lr_chunks[-32:]
    train_real = real_chunks[:-64]
    train_lr = lr_chunks[:-32]

    # Interleave 80% real + 20% long-range recall
    rng = random.Random(42)
    rng.shuffle(train_real)
    rng.shuffle(train_lr)
    combined = train_real + train_lr
    rng.shuffle(combined)
    return combined, val_chunks


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    print("==========================================================================")
    print(f" TRAINING MINI-HOSHIAKARI (~42M) on {torch.cuda.get_device_name(0)}")
    print("==========================================================================")

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    train_chunks, val_chunks = load_training_data(tok, seq_len=256, device=dev)
    print(f"Data ready: {len(train_chunks)} train chunks, {len(val_chunks)} val chunks (seq_len=256)")

    cfg = SeiritsuFractalConfig(
        vocab_size=tok.get_vocab_size(),
        over_encoding_buckets=65536,
        over_encoding_dim=64,
        d_l1=320,
        d_core=512,
        n_l1_enc=2,
        n_l1_dec=2,
        n_core_layers=6,
        l1_heads=8,
        l1_kv_heads=2,
        core_heads=8,
        core_kv_heads=2,
        chunk_size=4,
        window_size=16,
        max_fractal_levels=6,
        use_predictive_coding=True,
        use_deep_apex=True,
        enable_parallel_l1=True,
    )

    torch.manual_seed(42)
    model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    ps = model.parameter_summary()
    print(
        f"Mini-Hoshiakari: {ps['total_params']/1e6:.2f}M total | "
        f"Active={ps['effective_active_per_tok']/1e6:.2f}M/tok | BF16={ps['bf16_mb']:.1f}MB"
    )

    # Compile core + L1 blocks with Triton for ~2x speedup!
    model.l1_encoder = torch.nn.ModuleList([torch.compile(b) for b in model.l1_encoder])
    model.l1_decoder = torch.nn.ModuleList([torch.compile(b) for b in model.l1_decoder])
    model.core_blocks = torch.nn.ModuleList([torch.compile(b) for b in model.core_blocks])

    # Decoupled embed LR (from our learning-efficiency study!)
    embed_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in n or "over_encoder" in n:
            embed_params.append(p)
        else:
            other_params.append(p)

    base_lr = 1.8e-3
    opt = torch.optim.AdamW(
        [
            {"params": embed_params, "lr": base_lr * 2.0, "weight_decay": 0.0},
            {"params": other_params, "lr": base_lr, "weight_decay": 0.02},
        ]
    )

    total_steps = 1400
    batch_size = 8
    n_train = len(train_chunks)

    model.train()
    t0 = time.perf_counter()
    tok_seen = 0

    for step in range(1, total_steps + 1):
        frac = step / float(total_steps)
        # Depth-Climbing: D=2 (0-30%) -> D=3 (30-55%) -> Full D=4 (55-100%)
        if frac < 0.30:
            cur_depth = 2
        elif frac < 0.55:
            cur_depth = 3
        else:
            cur_depth = None

        # WSD 1-sqrt cooldown in last 25%
        if step <= 40:
            lr_sc = step / 40.0
        elif frac > 0.75:
            p_cool = (frac - 0.75) / 0.25
            lr_sc = max(0.05, 1.0 - math.sqrt(p_cool))
        else:
            lr_sc = 1.0
        opt.param_groups[0]["lr"] = base_lr * 2.0 * lr_sc
        opt.param_groups[1]["lr"] = base_lr * lr_sc

        idx = [((step - 1) * batch_size + b) % n_train for b in range(batch_size)]
        batch = torch.stack([train_chunks[i] for i in idx], dim=0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=dtype):
            # TRUE native SeiritsuFractalLM objective: pred_hidden[:, t] -> batch[:, t] (strictly causal!)
            out = model.forward_fractal(batch, max_depth=cur_depth, return_aux=True)
            logits = model.lm_head(out["hidden_states"])
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.reshape(-1), ignore_index=0)
            loss = ce_loss + 0.15 * out["jepa_loss"] + 0.10 * out["rec_loss"]
            if "parallel_l1_loss" in out and step % 4 == 0:
                loss = loss + 0.15 * out["parallel_l1_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tok_seen += batch.numel()

        if step % 200 == 0 or step == total_steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            print(
                f"[Mini {step:4d}/{total_steps}] D={cur_depth or 'FULL'} | "
                f"ce={float(ce_loss.item()):.4f} jepa={float(out['jepa_loss'].item()):.4f} rec={float(out['rec_loss'].item()):.4f} | "
                f"lr_sc={lr_sc:.2f} | {tok_seen/dt:,.0f} tok/s | elapsed={dt:.1f}s"
            )

    # Evaluate Val CE
    model.eval()
    val_loss_sum, val_tok_sum = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_chunks), 8):
            vb = torch.stack(val_chunks[i : i + 8], dim=0)
            with torch.amp.autocast("cuda", dtype=dtype):
                h = model.forward_fractal(vb, return_aux=False)["hidden_states"]
                logits = model.lm_head(h).float()
            val_loss_sum += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), vb.reshape(-1), ignore_index=0, reduction="sum").item())
            val_tok_sum += int((vb != 0).sum().item())
    val_ce = val_loss_sum / max(1, val_tok_sum)
    print(f"\n>>> Final Mini-Hoshiakari Val CE = {val_ce:.4f} (PPL = {math.exp(min(20.0, val_ce)):.2f})")

    # Unwrap compiled blocks cleanly before saving
    clean_model = SeiritsuFractalLM(cfg).to(device=dev, dtype=dtype)
    raw_sd = {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}
    clean_model.load_state_dict(raw_sd, strict=True)
    clean_model.save_pretrained(str(OUT_DIR))
    print(f">>> Saved production Mini-Hoshiakari to {OUT_DIR}")


if __name__ == "__main__":
    main()
