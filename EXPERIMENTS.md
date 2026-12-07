# Qwen4-35B-A3B Metal 4 Autoresearch Lab Log (`EXPERIMENTS.md`)

Running chronological + track-organized log of all experiments for optimizing **Qwen4-35B-A3B** on **Apple M5 Max (40-core Metal 4 GPU, 128 GB, 534.6 GB/s DRAM peak, 47.4/57.0 TFLOPS NAX)**.

Live visual dashboard artifact: `qwen4_dashboard.html` (auto-generated via `python3 scripts/update_dashboard.py`).

---

## Promotion Gate (Immutable Day-0 Contract)
Every promoted candidate must satisfy:
1. **31-task multi-reasoning core accuracy (`28` scored tasks across `off`/`low`/`high`):** `>= 26/28 (92.9%)` and `<= 1` degenerate (target `0/31`).
2. **6-task multimodal vision suite (`640×480` to `1280×720` + warm Turn-2):** `6/6 (100%)` with zero text regression.
3. **Cold prefill & warm prefix cache (`1.2K` to `50K`):** `6/6` needle retrieval, targeting `> 4,000 tok/s` Metal 4 NAX cold prefill and `< 15 ms` warm Turn-2 TTFT.
4. **Public benchmark sanity check (on major milestones):** GSM8K-50, HumanEval-50 (`pass@1`), MMLU-Pro-50.

---

## Track 0: Baselines & Roofline Profiling (Complete)

### Active Bytes / Token Audit (`UD-Q4_K_XL`, Shard 1 = `24.71 GB` + Shard 2 Engram = `11.52 GB`)
| Subsystem | Precision in `UD-Q4_K_XL` | Active MB / Tok (`B=1`) | Share | Optimization Opportunity |
| :--- | :--- | ---: | ---: | :--- |
| **Gated DeltaNet Dense (30L)** | `Q8_0` | **1,077.7 MB** | **34.7%** | Surgical 128B `Q4A` → `~570 MB` (`-508 MB/tok`) |
| **LM Head (`248,320 × 2048`)** | `Q6_K` | **417.2 MB** | **13.4%** | Two-Stage SLC Vocab Shortlist → `~26 MB` (`-391 MB/tok`!) |
| **Hyper-Connections (40L)** | `Q8_0` | **366.4 MB** | **11.8%** | Surgical `Q4A` + fused HC mix/combine → `~194 MB` (`-172 MB/tok`) |
| **Qwen Sparse Attn Dense (10L)** | `Q8_0` / `BF16` | **315.9 MB** | **10.2%** | Surgical `Q4A` + fused 5-proj QKVIdx → `~167 MB` (`-149 MB/tok`) |
| **MoE Routed Active (8/256, 40L)** | `Q4_K` / `Q5_K` / `Q6_K` | **668.5 MB** | **21.5%** | 128B interleaved `Q4A` (`~530 MB`) / non-looped 3-bit `HAD64-Q2U` (`~355 MB`) |
| **MoE Shared Expert (40L)** | `Q8_0` | **134.0 MB** | **4.3%** | Fused into MoE dispatch as expert #256 (`Q4A` → `~71 MB`) |
| **Norms / Routers / PLE Proj (L1)** | `F32` / `BF16` | **126.0 MB** | **4.1%** | Fused epilogues + RAM-resident `mmap` PLE table |
| **TOTAL TARGET (`B=1`)** | Mixed | **3,105.7 MB** | **100%** | **`172.1 tok/s` raw `B=1` ceiling → `~343–420 tok/s` `B=1` after surgical `Q4A` + Shortlist LM!** |
| **MTP 1-Layer Drafter (`blk.40`)** | `Q5_K` | **57.5 MB** (+ `417 MB` LM!) | — | **`~32 MB` `Q4A` + `24 MB` SLC Draft LM = `56 MB` inside M5 Max SLC → `~0.15 ms/draft`!** |

### `EXP-000` — `llama.cpp b13043` Base (`UD-Q4_K_XL`, no MTP)
- **Decode:** `81.8 tok/s` mean (`84.3` peak), `6/6` canary (`41.38s`).
- **Achieved DRAM BW:** `254 GB/s` (**47.5%** of M5 Max's `534.6 GB/s` peak) — losing >50% of hardware speed to dispatch overhead and unfused ops.
- **10× Moonshot Target:** **`818 tok/s`**!

### `EXP-001` — `llama.cpp b13043` + MTP Depth 2 (`UD-Q4_K_XL` + `mmproj-F16.gguf`)
- **31-Task Multi-Reasoning (`results/base_llama_mtp_31.json`):** **`26/28 (92.9%)`**, **`0/31` degenerates**, **`107.76 tok/s`** mean (`125.1` peak, `1.32×` over base), **`168.55s`** wall time (`6/6` Math, `5/5` Logic, `4/4` IFEval, `4/4` Long-Ctx, `3/3` Agentic, `4/6` Coding, `7/8` `high`).
- **6-Task Multimodal Vision (`results/base_llama_mtp_vis6.json`):** **`6/6 (100%)`**, cold TTFT `431 ms` (`640×480`), `988–1,152 ms` (`1024px`), `1,223 ms` (`1280×720`), warm Turn-2 `164.5 ms`.
- **6-Task Cold Prefill & Warm Prefix KV (`results/base_llama_mtp_mm_pf.json`):** **`6/6 (100%)`** needle retrieval, `1,599.5 tok/s` (`1.2K`, `739 ms`), `1,446.4 tok/s` (`4.5K`), `1,378.3 tok/s` (`16.9K`), `1,405.8 tok/s` (`50.2K`, `35.7s`), warm Turn-2 `91.3 ms` (`1.2K`) / `94.9 ms` (`50.2K`).
- **Key Bottleneck Diagnosed:** MTP has an extraordinary **~87.5% acceptance rate**, yet only yields `1.32×` in `llama.cpp` because every draft step re-reads the entire `417 MB` `Q6_K` LM head and every verify slot runs full Top-8 across 256 experts!

---

## Track A: Standalone Metal 4 Engine Bring-Up (In Progress)
Goal: Build `engine/qwen4_metal4.mm` + `engine/qwen4_kernels.metal` with **100% numerical parity vs. `llama.cpp`** on `B=1`, zero external dependencies, single fused GPU command buffer, and per-stage Metal GPU profiler (`--profile`).
