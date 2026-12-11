r"""Improvement #3: Train `dsa_probe_head` via Contrastive InfoNCE + Cross-Lingual Alignment, then Re-Match BM25 on 1M arXiv!

Strictly leak-free:
  - Training pairs use ONLY general-domain EN paraphrase + JP<->EN pairs & `jp_photon_teacher_full.jsonl`
    (ZERO overlap with any of the 6 Suite B test needles: lunar, helium, antenna, manuscript, reactor, jellyfish!)
  - Encodes blocks through `星明かり-4B`'s REAL L2 Fractal Core (14 core_blocks, d_core=3072) -> `dsa_probe_head` (256-dim).
  - Compact 1M neural bank: 15,625 blocks x 256 x FP16 = ONLY **7.6 MB**!
"""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file
from tokenizers import Tokenizer

from lueprism.models.seiritsu_fractal_lm import SeiritsuFractalLM
from scripts.bench_hoshiakari_4b_practical import CORPUS_PATH, MODEL_DIR, encode_l1_l2, quantize_core_to_fp8
from tests.bench_1m_bm25_vs_fractal import FastBM25, SUITE_A_LITERAL, SUITE_B_SEMANTIC_XINGUAL

DATA_DIR = Path(r"data")

# Strictly disjoint general-domain paraphrase & JP<->EN contrastive pairs (NO overlap with Suite B!)
DISJOINT_CONTRASTIVE_PAIRS: List[Tuple[str, str]] = [
    ("How fast does the bullet train travel between cities?", "The high-speed railway reaches 320 kilometers per hour on express routes."),
    ("東京から大阪までの新幹線の所要時間はどれくらいですか？", "The express rail service connects Tokyo and Osaka in roughly two and a half hours."),
    ("What causes earthquakes along tectonic plate boundaries?", "Sudden slip along underground geological faults releases accumulated seismic energy."),
    ("地震が発生する地質学的なメカニズムは何ですか？", "Tectonic plates grind past each other until stored crustal stress fractures suddenly."),
    ("Which vitamin is abundant in fresh citrus fruits?", "Oranges, lemons, and grapefruits contain high concentrations of ascorbic acid."),
    ("柑橘類の果物に多く含まれる栄養素は何ですか？", "Fresh citrus produce supplies rich amounts of vitamin C for immune health."),
    ("How do solar panels generate electricity from sunlight?", "Photovoltaic silicon cells convert incoming photons directly into electric current."),
    ("太陽光発電パネルはどのように電気を作りますか？", "Semiconductor wafers absorb solar radiation and release electrons to form DC power."),
    ("Why do migratory birds fly south before winter?", "Seasonal flocks relocate to warmer climates where food remains plentiful."),
    ("渡り鳥が冬前に暖かい地域へ移動する理由は？", "Avian species migrate toward equatorial zones to avoid freezing temperatures and scarcity."),
    ("What is the function of hemoglobin in human blood?", "Iron-rich proteins inside red blood cells transport oxygen from lungs to tissues."),
    ("赤血球に含まれるヘモグロビンの役割は何ですか？", "The metalloprotein binds inhaled oxygen molecules and delivers them throughout the body."),
    ("How does a refrigerator keep food cold inside?", "A closed-loop compressor evaporates refrigerant liquid to absorb interior heat."),
    ("冷蔵庫が庫内を冷やす仕組みを教えてください。", "Heat is pumped outward by compressing and expanding a volatile cooling fluid."),
    ("What makes violins produce resonant musical notes?", "Drawing a rosined horsehair bow across tensioned strings vibrates the hollow wooden body."),
    ("バイオリンが音色を響かせる物理的仕組みは？", "Friction from the bow excites string oscillations amplified by the carved spruce soundboard."),
    ("How do suspension bridges support heavy traffic?", "Tall steel towers and parabolic main cables carry the roadway load into anchorages."),
    ("吊り橋が重い車両を支える構造的特徴は？", "Vertical suspender ropes transfer deck weight upward to massive tensioned steel cables."),
    ("Why does bread dough rise before baking in an oven?", "Yeast fungi ferment sugars and release carbon dioxide gas bubbles trapped in gluten."),
    ("パン生地が発酵して膨らむ理由は何ですか？", "Microscopic yeast cells metabolize flour starch into CO2 pockets inside the elastic dough."),
    ("What is the main role of a computer CPU cache?", "Small ultra-fast SRAM banks store frequently accessed instructions near processor cores."),
    ("コンピュータのCPUキャッシュメモリの役割は？", "High-speed on-chip memory reduces latency by avoiding slow trips to main DRAM."),
    ("How do coral reefs protect tropical coastlines?", "Calcified marine structures dissipate incoming storm waves and reduce beach erosion."),
    ("サンゴ礁が熱帯の海岸線を守る仕組みは？", "Dense underwater limestone formations absorb wave energy before surges reach shore."),
    ("Why do autumn leaves change from green to red?", "Shorter days break down chlorophyll pigment, revealing yellow carotenoids and anthocyanins."),
    ("秋に木々の葉が赤や黄色に紅葉する理由は？", "Reduced sunlight halts green pigment synthesis, unmasking warm autumnal hues."),
    ("How does encryption protect messages over the internet?", "Mathematical ciphers scramble plaintext using secret keys so eavesdroppers cannot read it."),
    ("インターネット通信の暗号化はどのように安全を守りますか？", "Cryptographic algorithms transform readable packets into ciphertext verifiable only by keyholders."),
    ("What triggers volcanic eruptions beneath mountains?", "Buoyant molten magma rises through crustal fissures driven by dissolved gas pressure."),
    ("火山の噴火を引き起こす地下の現象は何ですか？", "Pressurized liquid rock ascends from magma chambers and bursts through surface vents."),
    ("How do vaccines train the human immune system?", "Harmless antigens teach white blood cells to recognize and neutralize future pathogens."),
    ("ワクチンが免疫系に記憶させる仕組みは？", "Inactivated viral fragments stimulate antibody production without causing severe illness."),
    ("Why are fiber-optic cables faster than copper wires?", "Laser pulses travel through glass strands with minimal attenuation and huge bandwidth."),
    ("光ファイバーが銅線より高速通信できる理由は？", "Guided light beams carry multiplexed data across glass cores at near-light speed."),
    ("How do bees communicate flower locations to their hive?", "Foragers perform a rhythmic waggle dance indicating direction and distance to nectar."),
    ("ミツバチが仲間に花の位置を伝える方法は？", "Worker insects trace figure-eight patterns on the comb encoding solar angle and flight range."),
    ("What causes rainbows to appear after rain showers?", "Suspended water droplets refract and internally reflect sunlight into spectral bands."),
    ("雨上がりに空に虹が現れる光学的な理由は？", "Falling raindrops disperse white solar rays into distinct wavelengths of visible color."),
    ("How does GPS calculate a smartphone's position?", "Receivers measure nanosecond timing delays from multiple orbiting navigation satellites."),
    ("GPSがスマートフォンの現在地を特定する仕組みは？", "Trilaterating radio timestamps broadcast by atomic clocks in orbit pinpoints coordinates."),
]


@torch.no_grad()
def encode_core_l2(model: SeiritsuFractalLM, ids: torch.Tensor) -> torch.Tensor:
    """Encode [B, T] through L1 + fast L2 Core (14 core_blocks) -> pooled [B, d_core] float32."""
    _, h2 = encode_l1_l2(model, ids)  # [B, M2, d_core]
    h_lv = h2 + model.level_embed.weight[1].view(1, 1, model.config.d_core)
    h_lv = model._run_core_at_level(h_lv, lv=1)  # Fast 14-layer L2 Core!
    return F.normalize(h_lv.float(), dim=-1).mean(dim=1)  # [B, d_core]


def main() -> None:
    dev = torch.device("cuda")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))

    print("==========================================================================")
    print(" IMPROVEMENT #3: Contrastive InfoNCE `dsa_probe_head` vs BM25 (1M arXiv)")
    print("==========================================================================")

    model = SeiritsuFractalLM.from_pretrained(str(MODEL_DIR), device="cpu", dtype=torch.bfloat16).eval()
    model.config.max_fractal_levels = 3
    quantize_core_to_fp8(model)
    gc.collect()
    model = model.to(dev)

    # 1. Build leak-free contrastive training pairs (general domain + jp_photon_teacher_full)
    pairs: List[Tuple[str, str]] = list(DISJOINT_CONTRASTIVE_PAIRS) * 3
    jp_path = DATA_DIR / "jp_photon_teacher_full.jsonl"
    if jp_path.exists():
        for line in jp_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            pairs.append((obj["prompt"][:160], obj["response"][:200]))

    # Also add Nanbeige4.3-3B teacher vectors for cross-lingual geometric alignment!
    teacher_pt = DATA_DIR / "nanbeige43_teacher_vectors_v1.pt"
    t_bank = torch.load(teacher_pt, map_location="cpu", weights_only=False) if teacher_pt.exists() else None

    print(f"[1/3] Pre-computing 4B L2-Core (14 layers) embeddings for {len(pairs)} leak-free pairs...", flush=True)
    t0 = time.perf_counter()
    q_vecs, d_vecs = [], []
    with torch.no_grad():
        for q_txt, d_txt in pairs:
            q_ids = torch.tensor([tok.encode(q_txt).ids[:64]], dtype=torch.long, device=dev)
            d_ids = torch.tensor([tok.encode(d_txt).ids[:64]], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vecs.append(encode_core_l2(model, q_ids)[0])
                d_vecs.append(encode_core_l2(model, d_ids)[0])
    Q_all = torch.stack(q_vecs, dim=0)  # [N, 3072]
    D_all = torch.stack(d_vecs, dim=0)  # [N, 3072]

    # Optional: align 4B L2-Core -> Nanbeige 3072-dim multilingual geometry on teacher_bank
    S_align, T_align = None, None
    if t_bank is not None:
        s_list, t_list = [], []
        with torch.no_grad():
            for i, rec in enumerate(t_bank["records"][:200]):
                ids = torch.tensor([tok.encode(rec["prompt"] + rec["response"]).ids[:96]], dtype=torch.long, device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_list.append(encode_core_l2(model, ids)[0])
                t_list.append(t_bank["z_ans_mean"][i].float().to(dev))
        S_align = torch.stack(s_list, dim=0)
        T_align = torch.stack(t_list, dim=0)
    print(f"  Pre-computed in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Train lightweight 2-layer Residual DSA Probe Head (3072 -> 512 -> 256, ~1.7M params) in ~5s!
    probe = nn.Sequential(
        nn.LayerNorm(model.config.d_core),
        nn.Linear(model.config.d_core, 512),
        nn.GELU(),
        nn.Linear(512, 256, bias=False),
    ).to(dev)
    t_proj = nn.Linear(3072, 256, bias=False).to(dev)  # maps Nanbeige 3072 -> shared 256 probe space

    opt = torch.optim.AdamW(list(probe.parameters()) + list(t_proj.parameters()), lr=2e-3, weight_decay=0.01)
    N = Q_all.shape[0]
    bs = 64
    for step in range(1, 251):
        perm = torch.randperm(N, device=dev)[:bs]
        zq = F.normalize(probe(Q_all[perm]), dim=-1)
        zd = F.normalize(probe(D_all[perm]), dim=-1)
        logits = (zq @ zd.T) / 0.07
        labels = torch.arange(bs, device=dev)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

        if S_align is not None:
            ap = torch.randperm(S_align.shape[0], device=dev)[:bs]
            zs = F.normalize(probe(S_align[ap]), dim=-1)
            zt = F.normalize(t_proj(T_align[ap]), dim=-1)
            al = (zs @ zt.T) / 0.10
            loss = loss + 0.5 * F.cross_entropy(al, torch.arange(bs, device=dev))

        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 100, 250):
            print(f"  [InfoNCE Probe] Step {step:3d}/250 | Loss = {loss.item():.4f}", flush=True)

    probe.eval()
    safetensors_save_file({k: v.detach().cpu() for k, v in probe.state_dict().items()}, str(MODEL_DIR / "dsa_probe_infonce_v1.safetensors"))

    # 3. Re-run 1M arXiv Head-to-Head vs BM25 (exact same haystack & needles!)
    print("\n[2/3] Ingesting 1,000,000 arXiv tokens through 4B L2-Core -> 256-dim DSA Probe...", flush=True)
    raw_text = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")
    base_ids = tok.encode(raw_text[:4_600_000]).ids
    while len(base_ids) < 1_000_000:
        base_ids = base_ids + base_ids
    haystack = list(base_ids[:1_000_000])
    block_size = 64
    n_blocks = len(haystack) // block_size

    all_needles = [(d, txt) for d, txt, _, _ in SUITE_A_LITERAL] + [(d, txt) for d, txt, _, _, _ in SUITE_B_SEMANTIC_XINGUAL]
    for depth, txt in all_needles:
        n_ids = tok.encode(txt).ids
        pos = int(depth * (len(haystack) - 512))
        pos = (pos // block_size) * block_size + 4
        haystack[pos : pos + len(n_ids)] = n_ids

    block_texts = [tok.decode(haystack[b * block_size : (b + 1) * block_size]) for b in range(n_blocks)]
    bm25 = FastBM25(block_texts)

    t_ing0 = time.perf_counter()
    bank_256 = torch.empty((n_blocks, 256), dtype=torch.float16, device=dev)
    with torch.no_grad():
        for b0 in range(0, n_blocks, 64):
            b1 = min(n_blocks, b0 + 64)
            x = torch.tensor(haystack[b0 * block_size : b1 * block_size], dtype=torch.long, device=dev).view(b1 - b0, block_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                c_vec = encode_core_l2(model, x)
            p_vec = F.normalize(probe(c_vec), dim=-1)
            bank_256[b0:b1] = p_vec.to(torch.float16)
    torch.cuda.synchronize()
    ing_s = time.perf_counter() - t_ing0
    bank_mb = (n_blocks * 256 * 2) / 1024**2
    print(f"  1M Ingest = {ing_s:.1f}s | 1M Neural Bank = {bank_mb:.2f} MB (256-dim FP16!)", flush=True)

    print("\n[3/3] Head-to-Head: BM25 vs Trained DSA-Probe-4B vs Hybrid")
    for sname, items in [("Suite A: Literal (5)", SUITE_A_LITERAL), ("Suite B: Zero-Overlap & JP->EN (6)", SUITE_B_SEMANTIC_XINGUAL)]:
        bm_t1 = bm_t5 = pr_t1 = pr_t5 = hy_t1 = hy_t5 = 0
        print(f"\n--- [{sname}] ---")
        for row in items:
            q, ans = row[2], row[3]
            tag = row[4] if len(row) > 4 else "Literal"

            bm_sc = bm25.search_scores(q)
            bm_top32 = [d for d, _ in sorted(bm_sc.items(), key=lambda kv: kv[1], reverse=True)[:32]]
            bm_top5 = bm_top32[:5]

            with torch.no_grad():
                q_ids = torch.tensor([tok.encode(q).ids], dtype=torch.long, device=dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    qc = encode_core_l2(model, q_ids)
                qp = F.normalize(probe(qc), dim=-1).to(torch.float16)
                sims = (bank_256 @ qp.T).squeeze(-1)
                pr_top32 = torch.topk(sims, k=32).indices.tolist()
            pr_top5 = pr_top32[:5]

            rrf = {}
            for r, d in enumerate(bm_top32):
                rrf[d] = rrf.get(d, 0.0) + 1.0 / (20.0 + r)
            for r, d in enumerate(pr_top32):
                rrf[d] = rrf.get(d, 0.0) + 1.0 / (20.0 + r)
            hy_top5 = [d for d, _ in sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:5]]

            b1 = bool(bm_top5) and (ans in block_texts[bm_top5[0]])
            b5 = any(ans in block_texts[d] for d in bm_top5)
            p1 = ans in block_texts[pr_top5[0]]
            p5 = any(ans in block_texts[d] for d in pr_top5)
            h1 = bool(hy_top5) and (ans in block_texts[hy_top5[0]])
            h5 = any(ans in block_texts[d] for d in hy_top5)

            bm_t1 += int(b1); bm_t5 += int(b5)
            pr_t1 += int(p1); pr_t5 += int(p5)
            hy_t1 += int(h1); hy_t5 += int(h5)
            print(f"  [{tag:19s}] ans={ans:16s} | BM25: T1={int(b1)} T5={int(b5)} | DSA-4B: T1={int(p1)} T5={int(p5)} | Hybrid: T1={int(h1)} T5={int(h5)}")

        n = len(items)
        print(f"  >> SUMMARY ({sname}): BM25 T1={bm_t1}/{n} T5={bm_t5}/{n} | DSA-4B T1={pr_t1}/{n} T5={pr_t5}/{n} | Hybrid T1={hy_t1}/{n} T5={hy_t5}/{n}")


if __name__ == "__main__":
    main()
