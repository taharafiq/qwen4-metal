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

## Track A: Standalone Metal 4 Engine Bring-Up (Complete)
Built a zero-dependency standalone Metal 4.0 inference engine (`engine/gguf.hpp`, `engine/repack.hpp`, `engine/qwen4_kernels.metal`, `engine/qwen4_metal4.mm`, `scripts/metal4_server.py`, `scripts/gguf_tokenizer.py`) implementing Qwen4-35B-A3B's complete architecture from scratch:
- Multi-shard GGUF v3 zero-copy `mmap` loader (`Shard 1` + `Shard 2` `11.52 GB` Engram table kept RAM-only with `< 2 us` CPU `IQ4_NL` n-gram hash gather — zero GPU wired RAM wasted!).
- 4-stream **Hyper-Connections** (`hc_rms_norm`, fused `hc_down_inject`, stream-interleaved `hc_up_mix`, fused output `hc_combine`).
- **Layer-1 PLE Engram** (exact bigram+trigram XOR-mul-mod hash, EOS reset window, signed-sqrt gate, dilated causal conv1d `k=4, dil=3, hist=9`).
- **30× Gated DeltaNet** (merged `wqkv_z + ssm_beta_alpha`, fused `conv1d+SiLU+true-L2`, 1-pass register-resident column-major FP32 SSM with `hk = hv % 16`, fused RMSNorm + `sigmoid(Z)`).
- **10× Qwen Sparse Attention** (merged 5-way `Q/gate/K/V/idx_q/idx_k`, IMRoPE `[11,11,10]`, pooled indexer top-512 + FlashAttention + `sigmoid(gate)`).
- **40× 256-Expert Top-8 MoE + Shared Expert** (1-SIMDgroup register-only router, fused 9-expert Gate+Up+SiLU, 2-row SIMD tail-packed 0-TG-memory Down+HC combine).

### `EXP-002` — Standalone Metal 4 `Q8A` (`B=1`, Lossless `Q8_0` Repack) — **KEPT**
- **Parity:** **3/3 character-for-character exact greedy token parity** with `llama.cpp` across math, science, and list prompts.
- **Speed:** `81.89 tok/s` out of the box at full 8-bit (`104.2 tok/s` warm) — already matching `llama.cpp` `UD-Q4_K_XL` while running 8-bit weights!

---

## Track B: Surgical Quantization & Roofline Saturation (Complete)

### `EXP-003` — Symmetric 15-Level `Q4A` Backbone + `Q8A` LM Head — **DISCARDED**
- **31-Task Quality Gate (`results/exp003_q4a_lm8_31.json`):** `23/28 (82.1%)`, `1` degenerate (`code_grid_k` 4096-tok loop), `114.61 tok/s` mean (`141.57 tok/s` peak).
- **Root Cause Diagnosed:** Two separate bugs caught immediately by our Day-0 gate: (1) `<tool_call>` special token stripped from regex on `agent_tool_call`, and (2) symmetric 15-level `amax/7.0f` quantization distorted the logit gap (`-1.58` vs `-0.70`) and caused thinking verbosity/looping on `code_grid_k` & `logic_race`. Also caught and eliminated shared-memory WAR races in `moe_router_topk8` & `ple_gate_conv_add` → **6/6 bit-for-bit identical logits**.

### `EXP-004` — Affine `Q4_1` (`half2(scale, min)`, `gs=32`) Backbone + `Q8A` LM Head — **KEPT (PROMOTED)**
- **Hypothesis:** Replacing 15-level symmetric `Q4A` with 16-level **Affine `Q4_1`** (`w = q * scale + min`, `q ∈ [0..15]`) halves quantization MSE while removing `- 8.0f` subtraction, paired with zero-TG-memory `moe_down_reduce_hc`, 1-SIMDgroup register-only `moe_router_topk8`, and 4-dim/SIMD `hc_up_mix`.
- **31-Task Quality Gate (`results/exp004_q4_1_lm8_31.json`):** **`28/28 (100.0%)` core accuracy**, **`31/31 (100.0%)` total**, **`0/31` degenerates**! **BEATS `llama.cpp` `UD-Q4_K_XL` (`26/28`)** by passing BOTH `code_lru` and `code_expr_high` (`6/6` Coding, `6/6` Math, `5/5` Logic, `4/4` IFEval, `4/4` Long-Ctx, `3/3` Agentic, `3/3` Effort-Probes, `8/8` `high`)!
- **Zero-Overhead GPU Bandwidth Audit (M5 Max `534.6 GB/s` peak):**
  - `DeltaNet qkvz+ba`: **`520.1 GB/s` (97.3% peak)** (`0.912 ms`)
  - `MoE gate+up (40×)`: **`498.5 GB/s` (93.2% peak)** (`0.947 ms`)
  - `QSA proj+out (10×)`: **`475.8 GB/s` (89.0% peak)** (`0.375 ms`)
  - `MoE down+hc (40×)`: **`426.5 GB/s` (79.8% peak)** (`0.553 ms`, up from `60%`)
  - `LM head (248K Q8A)`: **`578.8 GB/s` (108.3% peak)** (`0.933 ms`)
  - **CLI Peak `B=1`:** **`143.15 tok/s` (`6.99 ms/tok`)**, serial prefill **`162.5 tok/s`**, server mean `103.24 tok/s` (`114–120` warm after lazy MoE page-faulting).

---

## Track C: SLC Vocab Shortlist LM Head + GPU-Resident MTP + Batch-`B` Speculative Verification (In Progress)
Goal: Smash through the `B=1` DRAM ceiling (`143 tok/s`) toward **`500–850+ tok/s`**:
1. **C1 (`EXP-005`):** Two-Stage SLC-resident Vocab Shortlist LM Head (`540 MB → 15–20 MB` SVD shortlist + exact `Q8A` verify on Top-512 → **`0.933 ms → ~0.07 ms`**!).
2. **C2 (`EXP-006`):** GPU-resident 1-layer MTP (`blk.40` @ Affine `Q4_1` = `38 MB` + `16 MB` SLC Draft LM = `~54 MB` in SLC → **`~0.14 ms/draft`**) + Batch-`B` (`B = 1..8`) fused parallel verification engine amortizing `1,250 MB` of dense weights across the batch + GPU expert deduplication + exact multi-step DeltaNet SSM rollback!
3. **C3 (`EXP-007`):** `SafeHighK` + `Optimal-K` speculative scheduler ablation (`8/8` exact vs `8/4` vs `8/2` + always-on Shared Expert) strictly gated on `>= 26/28`!
