r"""Test 3: Inference Speedup Benchmark for `SeiritsuFractalLM` (Eager vs Triton `torch.compile`).

Measures real autoregressive generation throughput (`tok/s`) for 64-token generation on RTX 5060 Ti:
  1. Eager BF16 (current `SeiritsuVectorEngine`)
  2. `torch.compile(model, dynamic=True)` BF16 (zero code change, works for any length!)
  3. Static-bucketed `torch.compile` (pad to next multiple of 32 -> avoids recompiles!)
"""

from __future__ import annotations

import time

import torch

from lueprism.inference.seiritsu_vector_engine import SeiritsuVectorEngine
from scripts.eval_lueprism_flagship_suite import DEFAULT_TOK


@torch.no_grad()
def bench_gen(model, prompt_ids: list[int], dev: torch.device, max_new: int = 64, bucket: int | None = None) -> tuple[list[int], float]:
    ids = list(prompt_ids)
    t0 = time.perf_counter()
    for _ in range(max_new):
        seq = ids + [0]
        cur_pos = len(ids)
        if bucket is not None:
            pad_len = ((len(seq) + bucket - 1) // bucket) * bucket
            seq = seq + [0] * (pad_len - len(seq))
        x = torch.tensor([seq], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_fractal(x, return_aux=False)["hidden_states"][:, cur_pos, :]
            nxt = int(model.lm_head(h).argmax(dim=-1).item())
        ids.append(nxt)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return ids[len(prompt_ids) :], max_new / dt


def main() -> None:
    eng = SeiritsuVectorEngine(r"models/Mini-Hoshiakari-Local", tokenizer_path=str(DEFAULT_TOK))
    prompt = "フラクタル星律は四進圧縮により計算量を線形に抑えながら"
    p_ids = eng.tokenizer.encode(prompt).ids

    print("==========================================================================")
    print(" TEST 3: INFERENCE SPEEDUP (Eager vs Dynamic Compile vs Bucketed Compile)")
    print("==========================================================================")

    # Warmup & Eager
    bench_gen(eng.model, p_ids, eng.device, max_new=8)
    out_eager, tps_eager = bench_gen(eng.model, p_ids, eng.device, max_new=64)
    print(f"  1. Eager BF16 (Baseline)        : {tps_eager:6.1f} tok/s (1.00x)")

    # Bucketed compile (pad to 128 -> single compiled graph!)
    @torch.no_grad()
    def fwd_step(x: torch.Tensor) -> torch.Tensor:
        return eng.model.forward_fractal(x, return_aux=False)["hidden_states"]

    fwd_compiled = torch.compile(fwd_step, mode="default")

    @torch.no_grad()
    def bench_compiled(bucket: int = 128) -> tuple[list[int], float]:
        ids = list(p_ids)
        # Warmup compile for bucket=128
        x0 = torch.zeros((1, bucket), dtype=torch.long, device=eng.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = fwd_compiled(x0)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(64):
            seq = ids + [0]
            cur_pos = len(ids)
            pad_len = ((len(seq) + bucket - 1) // bucket) * bucket
            x = torch.tensor([seq + [0] * (pad_len - len(seq))], dtype=torch.long, device=eng.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = fwd_compiled(x)[:, cur_pos, :]
                nxt = int(eng.model.lm_head(h).argmax(dim=-1).item())
            ids.append(nxt)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return ids[len(p_ids) :], 64 / dt

    out_comp, tps_comp = bench_compiled(bucket=128)
    print(f"  2. Bucketed Triton Compile (128): {tps_comp:6.1f} tok/s ({tps_comp/tps_eager:.2f}x) | ExactMatch={out_eager == out_comp}")


if __name__ == "__main__":
    main()
