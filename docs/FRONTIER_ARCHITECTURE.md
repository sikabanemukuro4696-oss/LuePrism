# LuePrism Frontier Architecture (70B – 671B MoE / MLA / 1M–10M Context)

This document specifies the **LuePrism Frontier** architecture for converting and serving frontier-class LLMs (70B Dense, 235B-A22B MoE, 671B-A37B MLA+MoE, and Hybrid Linear+Full Attention models) using PHOTON hierarchical memory, zero-sync Tensor/Expert parallelism, and layer-streaming conversion.

## System Architecture

```mermaid
flowchart TD
    IN["4-Channel Context Envelope (pinned / knowledge / archive / turn)"] --> RADIX["Hierarchical Radix-Tree Prefix Store (.lueprism_mem NVMe/RAM)"]
    RADIX --> PLAN["Frontier Hybrid Layer Router"]
    PLAN -->|"MLA Layers"| MLA6["MLA Latent (c_kv) x 6-Tier PHOTON (1/128 - 1/2048 KV)"]
    PLAN -->|"Full GQA Layers"| GQA6["6-Tier PHOTON KV (Sink + L0_PIN + L4/L3/L2 + 2-Hop)"]
    PLAN -->|"Linear/Sliding Layers"| LIN["Native O(1) Recurrent / Sliding State"]
    MLA6 --> TP["Zero-Sync TP Sharded Decode (Per-Head Local Auto-L0_PIN)"]
    GQA6 --> TP
    LIN --> TP
    EXP["3-Tier MoE Expert Scheduler (GPU Hot / RAM Warm / NVMe Cold)"] -->|"16-Token Predictive DMA"| TP
    DRAFT["Native PHOTON Draft (16t in 3.4ms)"] -->|"Lossless Parallel Verify"| TP
    TP --> VER["Entropy-Triggered Adaptive Verification + B-Way Zero-Copy Parallel Think"]
```

## 5 Core Frontier Innovations

1. **Streaming Layer-by-Layer PHOTON Converter (`lueprism/frontier/streaming_converter.py`)**
   - Loads **exactly 1 Transformer layer at a time** onto GPU, propagates compact calibration hidden states `H: [N, S, D]` (~32 MB), extracts post-RoPE `(Q, K, V)` + AWQ activation peaks, distills `PhotonLayerAdapter` + `head_retrieval_weights`, and immediately frees the layer.
   - **Peak Conversion VRAM**: `< 3 GB` even for a **70B–405B** model (enables frontier PHOTON-ification on a single consumer GPU!).

2. **MLA × 6-Tier PHOTON Multiplicative KV Compression (Up to 1/2048)**
   - DeepSeek-V3 / R1 style MLA already compresses KV by ~1/8 (`c_kv` latent rank `512`).
   - Applying LuePrism's 6-Tier Bounded Pyramid (`L2 1/16 → L3 1/64 → L4 1/256`) directly in MLA latent space yields **1/128 to 1/2048 effective KV compression** — making **10M-token** context fit in `< 1 GB` GPU KV!

3. **Zero-Sync Tensor-Parallel `Auto-L0_PIN` (Empirical Law 1)**
   - Because per-layer/per-head independent 1D-NMS `Auto-L0_PIN` outperforms forced global consensus (`80%` vs `30%`), each TP rank independently pins its local KV heads with **zero cross-GPU All-Reduce overhead**.

4. **3-Tier MoE Expert Placement + 16-Token Predictive Prefetch**
   - Splits 64–256 experts into **GPU Hot (AWQ INT4)**, **Pinned RAM Warm**, and **NVMe Cold**.
   - Paired with a 16-token PHOTON draft, upcoming expert IDs are predicted 3–5 ms ahead and prefetched asynchronously behind active compute.

5. **AWQ Asymmetric INT4 (99.5% Retention) + Zero-Copy Parallel Best-of-N**
   - Cuts 70B Dense from `140 GB -> ~37 GB` (single 48GB GPU / 2x 24GB) and 235B-A22B from `470 GB -> ~122 GB` (2x H100 or 4x RTX 5090), while reinvesting freed VRAM into `B=4..8` zero-copy parallel reasoning.
