"""Stepped Compression-Aware Distillation (足踏み蒸留) for Qwen4 -> PHOTON-7B-2M.

Implements a 3-stage curriculum ("stepping stones") that transfers reasoning & long-context
intelligence from a frontier teacher (e.g., PHOTON-quantized Qwen4-35B-A3B via local Ollama
or Hugging Face) into a 7B Student optimized for 2,000,000-token 6-Tier PHOTON KV + INT4:

  Stage 1 (Knowledge Anchor):     QAT-INT4 LoRA, compression=OFF (stabilizes INT4 lattice)
  Stage 2 (Mid-Compression Step): QAT-INT4 LoRA, chunk_size=8  (8:1 differentiable compression)
  Stage 3 (2M-Ready Hard Step):   QAT-INT4 LoRA, chunk_size=16 (16:1 + stochastic chunk drop)
  Stage 4 (Export & Bake):        Merge LoRA + Streaming-bake `photon_adapter.safetensors`
                                  + `awq_scales.safetensors` for 2M-token 1-Graph Native decode!
"""

from __future__ import annotations

import gc
import json
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from lueprism.frontier.streaming_converter import StreamingConvertConfig, stream_convert_hf_to_photon
from lueprism.upcycle.qat_lora import inject_qat_lora, merge_and_unload_qat_lora


@dataclass
class SteppedDistillStage:
    name: str
    chunk_size: int          # 0 = full attention, 8 = 8:1, 16 = 16:1
    chunk_drop_prob: float   # stochastic chunk dropout simulating 2M info_keep_ratio filtering
    steps: int
    lr: float


@dataclass
class SteppedDistillConfig:
    student_model_id: str
    out_dir: str
    teacher_ollama_model: Optional[str] = "qwen4-35b-ja-nozhleak"
    ollama_url: str = "http://localhost:11434/api/generate"
    dataset_path: Optional[str] = None
    lora_rank: int = 16
    lora_alpha: float = 32.0
    int4_group_size: int = 64
    seq_len: int = 1024
    sink_tokens: int = 16
    recent_tokens: int = 128
    device: str = "cuda"
    dtype: str = "bfloat16"


DEFAULT_STEPPED_STAGES: List[SteppedDistillStage] = [
    SteppedDistillStage("stage1_int4_anchor", chunk_size=0, chunk_drop_prob=0.0, steps=20, lr=2.5e-4),
    SteppedDistillStage("stage2_mid_compress_8x", chunk_size=8, chunk_drop_prob=0.10, steps=20, lr=1.5e-4),
    SteppedDistillStage("stage3_2m_compress_16x", chunk_size=16, chunk_drop_prob=0.25, steps=25, lr=1.0e-4),
]


def harvest_qwen4_teacher_corpus(
    prompts: List[str],
    out_jsonl: Path,
    ollama_model: str = "qwen4-35b-ja-nozhleak",
    ollama_url: str = "http://localhost:11434/api/generate",
    timeout_sec: int = 120,
) -> Path:
    """Harvest high-intelligence reasoning & long-context traces from local Qwen4 Teacher."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for i, p in enumerate(prompts):
        payload = json.dumps(
            {
                "model": ollama_model,
                "prompt": p,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 512},
            }
        ).encode("utf-8")
        req = urllib.request.Request(ollama_url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = f"### Instruction:\n{p}\n\n### Reasoning & Answer:\n{data.get('response', '').strip()}\n"
        records.append({"id": i, "prompt": p, "text": text})
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_jsonl


def run_stepped_distillation(
    cfg: SteppedDistillConfig,
    stages: Optional[List[SteppedDistillStage]] = None,
    corpus_texts: Optional[List[str]] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Execute 3-stage Stepped Compression-Aware QAT-LoRA Distillation -> 2M-ready PHOTON model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    t0 = time.perf_counter()
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch_dtype = getattr(torch, cfg.dtype)
    plan = stages or DEFAULT_STEPPED_STAGES
    out_path = Path(cfg.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if corpus_texts is None:
        if cfg.dataset_path and Path(cfg.dataset_path).exists():
            corpus_texts = [
                json.loads(line)["text"]
                for line in Path(cfg.dataset_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            from lueprism.converter.photon_converter import _load_calib_texts

            corpus_texts = _load_calib_texts(None, 8)

    tok = AutoTokenizer.from_pretrained(cfg.student_model_id)
    eos_id = tok.eos_token_id
    seqs: List[torch.Tensor] = []
    for txt in corpus_texts:
        # Append explicit EOS so the upcycled model stops cleanly without repeating prompts!
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=cfg.seq_len - 1).input_ids
        if eos_id is not None:
            eos_t = torch.tensor([[eos_id]], dtype=ids.dtype)
            ids = torch.cat([ids, eos_t], dim=1)
        if ids.shape[1] >= 16:
            seqs.append(ids)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.student_model_id,
        dtype=torch_dtype,
        attn_implementation="sdpa",
    ).to(dev)

    wrapped, trainable = inject_qat_lora(
        model,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        group_size=cfg.int4_group_size,
        enable_qat=True,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Dynamic stage controller for the differentiable PHOTON compression hook
    stage_state = {"chunk_size": 0, "drop_prob": 0.0}
    base_sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def _stepped_photon_sdpa(module, query, key, value, attention_mask, *args, **kwargs):
        cs = int(stage_state["chunk_size"])
        dp = float(stage_state["drop_prob"])
        seq_len = key.shape[2]
        if cs > 0 and module.training:
            usable = seq_len - cfg.sink_tokens - cfg.recent_tokens
            n_chunks = usable // cs
            if n_chunks >= 2:
                c_end = cfg.sink_tokens + n_chunks * cs
                k_mid = key[:, :, cfg.sink_tokens : c_end, :].view(
                    key.shape[0], key.shape[1], n_chunks, cs, key.shape[3]
                )
                v_mid = value[:, :, cfg.sink_tokens : c_end, :].view(
                    value.shape[0], value.shape[1], n_chunks, cs, value.shape[3]
                )
                sal = k_mid.float().norm(dim=-1, keepdim=True)
                w_sal = F.softmax(sal * 2.0, dim=-2).to(key.dtype)
                k_comp = (k_mid * w_sal).sum(dim=-2, keepdim=True).expand_as(k_mid)
                v_comp = (v_mid * w_sal).sum(dim=-2, keepdim=True).expand_as(v_mid)
                if dp > 0.0:
                    # Stochastic chunk thinning teaches resilience to 2M info_keep_ratio filtering!
                    keep = (torch.rand((1, 1, n_chunks, 1, 1), device=key.device) > dp).to(key.dtype)
                    v_comp = v_comp * keep
                k_comp = k_comp.reshape(key.shape[0], key.shape[1], n_chunks * cs, key.shape[3])
                v_comp = v_comp.reshape(value.shape[0], value.shape[1], n_chunks * cs, value.shape[3])
                key = torch.cat([key[:, :, : cfg.sink_tokens, :], k_comp, key[:, :, c_end:, :]], dim=2)
                value = torch.cat([value[:, :, : cfg.sink_tokens, :], v_comp, value[:, :, c_end:, :]], dim=2)
        return base_sdpa_fn(module, query, key, value, attention_mask, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS["lueprism_stepped_distill"] = _stepped_photon_sdpa
    prev_impl = model.config._attn_implementation
    model.config._attn_implementation = "lueprism_stepped_distill"

    stage_logs: List[Dict[str, object]] = []
    model.train()
    for st in plan:
        stage_state["chunk_size"] = st.chunk_size
        stage_state["drop_prob"] = st.chunk_drop_prob
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=st.lr, weight_decay=0.01)
        init_l = final_l = 0.0
        for step in range(st.steps):
            ids = seqs[step % len(seqs)].to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            # When middle context is compressed (cs > 0), only compute loss on the recent/answer
            # tokens that attend *over* the compressed memory (prevents middle-token loss spike!).
            if st.chunk_size > 0 and ids.shape[1] > cfg.sink_tokens + cfg.recent_tokens + st.chunk_size * 2:
                usable = ids.shape[1] - cfg.sink_tokens - cfg.recent_tokens
                c_end = cfg.sink_tokens + (usable // st.chunk_size) * st.chunk_size
                logits = logits[:, c_end - 1 :, :]
                targets = targets[:, c_end - 1 :]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            lv = float(loss.item())
            if step == 0:
                init_l = lv
            final_l = lv
        stage_logs.append(
            {
                "stage": st.name,
                "chunk_size": st.chunk_size,
                "drop_prob": st.chunk_drop_prob,
                "init_loss": round(init_l, 4),
                "final_loss": round(final_l, 4),
            }
        )
        if verbose:
            print(f"  [{st.name:24s}] chunk={st.chunk_size:2d} drop={st.chunk_drop_prob:.2f} | loss {init_l:.4f} -> {final_l:.4f}", flush=True)

    model.config._attn_implementation = prev_impl
    ALL_ATTENTION_FUNCTIONS.pop("lueprism_stepped_distill", None)
    model.eval()
    merge_and_unload_qat_lora(model)
    model.save_pretrained(out_path)
    tok.save_pretrained(out_path)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Streaming-bake 2M-ready PHOTON adapter + AWQ scales (uses < 1.5 GB VRAM even for 7B!)
    stream_convert_hf_to_photon(
        StreamingConvertConfig(
            model_id=str(out_path),
            out_dir=str(out_path),
            chunk_size=16,
            sink_tokens=cfg.sink_tokens,
            recent_tokens=cfg.recent_tokens,
            seq_len=max(cfg.seq_len, 1024),
            num_samples=4,
            distill_steps=100,
            device=cfg.device,
            dtype=cfg.dtype,
        ),
        verbose=verbose,
    )

    report = {
        "student_model_id": cfg.student_model_id,
        "out_dir": str(out_path),
        "wrapped_modules": wrapped,
        "trainable_params": trainable,
        "stages": stage_logs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_path / "stepped_distill_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
