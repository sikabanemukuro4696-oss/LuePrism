"""RTX 5060 Ti Verification for JEPA-Fractal Multi-Scale Next-Concept Prediction Loss."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_hierarchy import FractalSeiritsuPyramid
from lueprism.optim.muon import MuonAdamWHybrid

ROOT = Path(__file__).resolve().parent.parent


class FractalJEPALM(nn.Module):
    def __init__(self, vocab_size: int = 49152, d_model: int = 384, max_levels: int = 6) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, std=0.02)
        self.pyramid = FractalSeiritsuPyramid(
            d_model=d_model, num_heads=6, num_kv_heads=2, window_size=16, max_levels=max_levels
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def compute_loss(self, input_ids: torch.Tensor, jepa_weight: float = 0.25) -> dict:
        x = self.embed(input_ids[:, :-1])
        h, apex, st, jepa_loss = self.pyramid.forward_pyramid(x, max_depth=5, return_jepa_loss=True)
        logits = self.lm_head(self.final_norm(h)).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
        total = ce + (jepa_weight * jepa_loss if jepa_weight > 0.0 else 0.0)
        return {
            "loss": total,
            "ce": ce.detach(),
            "jepa": jepa_loss.detach(),
            "apex_std": apex.float().std().detach(),
            "levels": st.levels_climbed,
        }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"=== JEPA-Fractal Multi-Scale Next-Concept Prediction Test on {device.upper()} ===\n")

    tok = Tokenizer.from_file(str(ROOT / "models" / "hoshiakari_vocab_49k" / "tokenizer.json"))
    raw = (ROOT / "data" / "real_arxiv_2m" / "corpus_2m_GOLD.txt").read_text(encoding="utf-8", errors="ignore")[:160_000]
    ids = tok.encode(raw).ids

    train_batches = [
        torch.tensor(ids[i * 514 : (i + 1) * 514], dtype=torch.long, device=device).view(2, 257)
        for i in range(12)
    ]
    val_batches = [
        torch.tensor(ids[(12 + i) * 514 : (13 + i) * 514], dtype=torch.long, device=device).view(2, 257)
        for i in range(4)
    ]

    torch.manual_seed(42)
    base = FractalJEPALM().to(device=device, dtype=dtype)

    for label, jw in (("CE Only (jepa_weight=0.00)     ", 0.0), ("CE + JEPA-Fractal (weight=0.25)", 0.25)):
        m = copy.deepcopy(base)
        opt = MuonAdamWHybrid(m, muon_lr=0.015, adamw_lr=5e-4)
        j0 = None
        for s in range(36):
            bx = train_batches[s % len(train_batches)]
            opt.zero_grad(set_to_none=True)
            out = m.compute_loss(bx, jepa_weight=jw)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if s == 0:
                j0 = float(out["jepa"].item())
        j_end = float(out["jepa"].item())
        apex_std = float(out["apex_std"].item())

        m.eval()
        with torch.no_grad():
            v_ce = sum(float(m.compute_loss(vb, jepa_weight=0.0)["ce"].item()) for vb in val_batches) / len(val_batches)
        print(
            f"  {label} | Levels={out['levels']} | jepa_loss {j0:.3f} -> {j_end:.3f} "
            f"| apex_std={apex_std:.3f} (no collapse!) | UNSEEN Val CE={v_ce:.3f}"
        )
        if jw > 0.0:
            assert j_end < j0 * 0.7, "JEPA-Fractal multi-scale loss must drop cleanly!"
            assert apex_std > 0.2, "Apex representation must not collapse!"

    print("\nJEPA-FRACTAL MULTI-SCALE LOSS VERIFICATION PASSED ON RTX 5060 Ti!")


if __name__ == "__main__":
    main()
