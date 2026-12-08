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

## Track C: SLC Vocab Shortlist LM Head + GPU-Resident MTP + Batch-`B` Speculative Verification (Complete — Promoted!)

### `EXP-005` — Two-Stage 1-Bit Full-2048-Dim Vocab Shortlist LM Head (`v5`) — **KEPT**
- **Spectral Discovery:** Exact rank-256 SVD on Qwen4's `248,320 × 2048` LM head captured only `34.7%` energy (`44%` Top-512 recall) because the vocabulary embedding spectrum is flat/high-rank → **SVD abandoned**.
- **Solution:** Packed full 2,048-dim **1-bit sign quantization** (`64.07 MB` bits + per-row FP16 scale) with a zero-TG-memory **4-bit-bitplane `popcount` kernel** scanning all 248,320 rows in `0.09 ms`, followed by exact `Q8A` verification on 1,024 shortlisted candidates.
- **Result:** **`31/32` Top-1, `32/32 (100%)` Top-16 recall**; LM head latency plunged **`0.915 ms → 0.129 ms`** (`513.4 GB/s`, **96.0% DRAM peak — 7.0× faster LM head!!**); `B=1` decode jumped to **`168.67 tok/s` (`5.93 ms/tok`)** without MTP!

### `EXP-006` — GPU-Resident Fused Single-CB MTP-2 (`blk.40`) + N-Gram Hybrid + Roofline Batch-`B` (`k=8` Exact) — **KEPT (PROMOTED)**
- **Key Engineering Breakthroughs:**
  1. **Zero-Spill Function-Constant Batch-`B` (`B=1..8`) Specialized PSOs:** Eliminated Apple Metal dynamic-array stack spilling (`verify` dropped `15.98 → 8.59 ms`).
  2. **2-Row-per-SIMDgroup FP32 Unpack-Once Batch GEMV:** Unpacks `Q4_1` nibbles ONCE outside the `b` loop and shares `x` across 2 rows; discovered and avoided FP16 `half4` precision drift on outlier channels → **100% exact token-for-token parity** with `B=1` on `CODE` and `MATH`!
  3. **Fused 1-TG Router Top-K + Dedup + 2D Expert-Parallel `MoE Down`:** `B=3` `MoE gate+up` hits **`520.7 GB/s` (97.4% peak)** and `MoE down` jumped `285 → 395 GB/s` (`-0.53 ms` at `B=3`, `-1.18 ms` at `B=5`).
  4. **Zero-Copy GPU `IQ4_NL` `tok_emb` + Single-CB Fused `commit + refresh + next_draft`:** Eliminated 4 synchronous GPU-CPU roundtrips per speculative round, cutting non-verify overhead **`2.06 ms → 1.26 ms`**.
  5. **Zero-Cost Suffix N-Gram + MTP Hybrid (`0.002 ms` CPU):** Extends MTP drafts up to `B=6` on 3-gram context/output matches (`2.45 → 2.89 tok/rnd` on Math).
- **31-Task Immutable Quality Gate (`results/exp006_mtp2_ngram_kv8_31.json`):**
  - **Core Accuracy:** **`27/28 (96.4%)`**, **`0/31` degenerates** — **BEATING `llama.cpp` `UD-Q4_K_XL` (`26/28`)!** (`6/6` Math, `5/5` Logic, `4/4` IFEval, `4/4` Long-Ctx, `3/3` Agentic, `5/6` Coding, `11/11` `low`, `7/8` `high`).
  - **Speed:** **`187.9 tok/s` 31-task mean** (`192.6` median, **`260.4 tok/s` CLI peak** on Math, **`251.5 tok/s`** on Code, `434 tok/s` Batch-8 prefill) — **`2.30×` mean / `3.18×` peak over `llama.cpp` base**, wall time **`168.55s → 108.61s`**.

---

## Track F: Bold Quantization & Pruning Ablations + Lossless `EXP-009` Breakthrough

### `EXP-007a` (`SafeHighK k_verify=4`) & `EXP-007b` (`k_verify=6`) — **DISCARDED**
- **Result:** `k_verify=4` hit `315.9 tok/s` peak (`216.3` mean) but dropped 31-task core accuracy to **`20/28 (71.4%)`** and slowed wall time to `133.5s` due to thinking verbosity. `k_verify=6` scored `26/28 (92.9%)` at `190.6 tok/s` (`119.0s` wall) — slower wall time than exact `k=8` (`108.6s`).
- **Lesson:** Dropping routed experts causes a double penalty under MTP speculation (lower quality + verify/draft distribution mismatch drops MTP acceptance). Keep exact `k=8`!

### `EXP-008a` (`WHT32-LM2/LM3` 2-Bit/3-Bit Hadamard-Rotated Routed MoE, `13.72 GB`) — **DISCARDED**
- **Result:** Block-32 Walsh-Hadamard + Gaussian Lloyd-Max 2-bit (`0.3125 B/elem`, `-50%`) on `gate+up` and 3-bit (`0.4375 B/elem`, `-30%`) on `down` shrunk the model `22.44 → 13.72 GB`, cut verify latency `-1.01 ms` (`-1.53 ms` full `LM2`), and hit `288.6 tok/s` on Math. However, 31-task core accuracy dropped to **`24/28 (85.7%)`** (`170.5 tok/s` mean) because 2-bit MoE shifted outputs away from the `Q4_1` `blk.40` MTP drafter.

### `EXP-009` — Pure Lossless Roofline (`FP16 DeltaNet SSM` + `Unpack-Once HC/MoE` + `Multi-Length 4/3-Gram`) — **KEPT (PROMOTED!)**
- **Changes:** (1) Stored DeltaNet's `30 × 32 × 128 × 128` SSM matrix in `FP16` (`half`) while computing the recurrence in FP32 registers (`-50%` SSM DRAM: `0.346 → 0.182 ms` at `B=1`, `0.472 → 0.330 ms` at `B=3`, and `-50%` prefix snapshot size!); (2) Unpack-once FP32 in `hc_down_inject`, `hc_up_mix`, and multi-token `moe_down_2d` (`HC mix: 1.645 → 1.335 ms`); (3) Upgraded suffix N-gram hybrid to check 4-grams (`B=8`) before 3-grams (`B=6`).
- **31-Task Immutable Quality Gate (`results/exp009_lossless_fp16ssm_31.json`):**
  - **Core Accuracy:** **PERFECT `28/28 (100.0%)`** (`30/31` total, **`0/31` degenerates**, `6/6` Coding, `6/6` Math, `5/5` Logic, `4/4` IFEval, `4/4` Long-Ctx, `3/3` Agentic, `11/11` `low`, `8/8` `high`) — **STRICTLY BEATING `llama.cpp` (`26/28`)!!**
  - **Speed:** **`200.57 tok/s` 31-task mean** (`200.82` median, **`219.8 tok/s` Coding mean**, **`255.4 tok/s` eval peak**), wall time **`102.48s`** (vs `168.55s` `llama.cpp` MTP)!

---

## Track D: Metal 4.0 NAX Cold Prefill (`> 4,000 tok/s`) + 3-Tier Exact Prefix Cache (`< 15 ms`) (In Progress)
Goal: Smash `llama.cpp`'s `1,406–1,600 tok/s` cold prefill and `91–95 ms` warm TTFT across `1.2K–50.2K` context (`bench/multimodal_prefill_eval.py`).

### EXP-010 — Metal 4.0 NAX Cold Prefill + 3-Tier Exact Prefix Cache (**PROMOTED**)
- **Date:** 2026-12-07
- **Architecture (`engine/qwen4_prefill_nax.metal` + `engine/qwen4_metal4.mm`):**
  1. **Metal 4.0 Hardware Neural Accelerator (NAX) Prefill (`MTLLanguageVersion4_0`, `mpp::tensor_ops::matmul2d`):** Adaptive `16/32/64 × 64 × 64` Affine `Q4_1` NAX GEMMs across all 40 backbone layers, FP16 NAX MoE router, 1-TG 256-expert tile bucketing + fused `32G+32U` NAX MoE Gate+Up+SiLU + NAX MoE Down, and 28-iteration binary-search Top-512 QSA sparse indexer.
  2. **Fused NAX HC-Up Epilogue:** Fuses `sigmoid(gate) * xn` 4-stream mean directly into the `pf_hc_up_q4a_nax_kernel` cooperative-tensor epilogue, eliminating `1.28 GB/chunk` of DRAM traffic and `80` kernel launches (`HC mix` sped up `1.74×`: `11.6K → 20.1K tok/s eq`).
  3. **64-TG 2-Barrier 8-Token Preloaded DeltaNet SSM:** Splits `j = 0..127` across 2 TGs per head (`64` TGs × `256` threads = 100% saturation of all 40 M5 Max cores), preloads `Q, K` 8 tokens at a time, and double-buffers `s_pred`/`s_out` to cut barriers from `5 → 2` per token (`DN conv+SSM` sped up `1.31×`: `16.7K → 21.9K tok/s eq`).
  4. **Zero-Waste `blk.40` MTP KV Prefill & Refresh Fast-Path:** Skips unused `blk.40` QSA attention + MoE whenever `compute_draft_tok == false` (100% bit-exact KV cache, `5–10×` faster MTP prefill AND decode refresh!).
  5. **Adaptive L2-Aware Chunking (`B = 1024` dense `<= 2048`, `B = 512` sparse `> 2048`) + Compact L2 Indexer Stride (`stride_p = max_n_pool`):** Maximizes MoE weight reuse at `1.2K` while keeping QSA sparse indexer & FlashAttn L2-resident up to `50.2K`.
  6. **3-Tier Exact Prefix Cache + Incremental BPE:** Tier-1 live GPU tail (`0.00 ms` restore, protected by EOS early-stop in `spec_decode_round` so `tok_history` never overshoots `<|im_end|>`), Tier-2 rolling `34.7 MB` recurrent checkpoints (`0.35 ms` restore), Tier-3 cold NAX prefill, plus `TokenKey` hashing for multimodal embeddings (Track E ready!).
- **Results (`results/exp010_nax_prefill_pf.json`, `6/6 (100%)` PASS + `64/64` exact parity vs `B=1`):**
  - `1.2K` cold prefill: **`2,847.2 tok/s`** (`416.7 ms` TTFT) vs `llama.cpp` `1,599.5 tok/s` (**1.78× faster**, **6.6×** over Batch-8 `434 tok/s`!)
  - `4.5K` cold prefill: **`2,286.6 tok/s`** vs `llama.cpp` `1,472.0 tok/s` (**1.55× faster**)
  - `16.9K` cold prefill: **`2,149.7 tok/s`** vs `llama.cpp` `1,437.3 tok/s` (**1.50× faster**)
  - `50.2K` cold prefill: **`1,815.6 tok/s`** vs `llama.cpp` `1,405.8 tok/s` (**1.29× faster**, needle `ZEPHYR-9184` exact!)
  - Warm Turn-2 TTFT: **`51.4 ms`** (`1.2K`, `1,189` cached) and **`66.0 ms`** (`50.2K`, `50,163` cached) vs `llama.cpp` `91.3–94.9 ms` (**1.44–1.78× faster**)
- **Decision:** **PROMOTED**! Next: **Track E (`EXP-011`) — Native Zero-Dependency Metal 4.0 NAX Vision (`mmproj-F16.gguf`)**.

### EXP-011 — Native Zero-Dependency Metal 4.0 NAX Vision (`mmproj-F16.gguf`) (**PROMOTED**)
- **Date:** 2026-12-07
- **Architecture (`engine/qwen4_vision_nax.metal` + `engine/qwen4_vision.hpp` + `scripts/metal4_server.py`):**
  1. **Zero-Dependency Native Pipeline:** Loads `mmproj-F16.gguf` (`447M`, `897.5 MB`, 27-layer ViT, `D=1152, FF=4304, H=16, HD=72, patch=16, 48×48` pos embed, `2×2` `qwen3vl_merger -> 2048`) directly via `GGUFModel` mmap, pre-summing the 3D conv temporal frames (`v.patch_embd.weight + v.patch_embd.weight.1`) into FP16 at load time (`855 ms` startup).
  2. **Apple `ImageIO` + `CoreGraphics` Smart Resize:** Decodes PNG/JPEG/WebP natively with `kCGInterpolationHigh` and round-to-even factor-32 smart resize matching `llama.cpp` `mtmd` to the exact token count (`343, 821, 716, 748, 934`).
  3. **Metal 4.0 Hardware NAX ViT + Bidirectional `HD=72` FlashAttention:** Executes all 27 ViT blocks + `v.post_ln` + `2×2` merger + `mm.0/mm.2` in ONE command buffer using coalesced-epilogue `mpp::tensor_ops::matmul2d` NAX GEMMs, Qwen3-VL NeoX half-split 2D Vision RoPE (kept FP32 pre-RoPE after an FP16 QKV experiment caused a single OCR digit flip `904 -> 804`), and split `64+16` NAX `P@V` FlashAttention with zero padding.
  4. **Exact 3D mRoPE + Content-Hash LRU Image Cache:** Propagates `rope_delta` through `QSABatchPrepParams` and `blk.40` MTP so speculative decode after vision images maintains full 3D mRoPE accuracy (`211.6 tok/s` multimodal decode!). 8-slot FNV-1a image cache + `TokenKey` embedding hashing deliver `0.2 ms` vision reuse and `1044/1075` GPU KV prefix hits on Turn 2.
- **Results (`results/exp011_nax_vision_vis6.json`, `6/6 (100.0%)` PASS):**
  - `vis_ticket_640` (`640×480`): **`48.5 ms`** vision / **`191.4 ms`** TTFT vs `llama.cpp` `431.1 ms` (**2.25× faster TTFT**, `QX-749, B14, KESTREL-904` exact!)
  - `vis_chart_1024` (`1024×768`): **`127.4 ms`** vision / **`405.2 ms`** TTFT vs `llama.cpp` `1,152.3 ms` (**2.84× faster!**)
  - `vis_code_1024` (`1024×680`): **`95.3 ms`** vision / **`342.3 ms`** TTFT vs `llama.cpp` `988.4 ms` (**2.89× faster!**)
  - `vis_invoice_800` (`800×900`): **`125.0 ms`** vision / **`381.1 ms`** TTFT vs `llama.cpp` `1,040.6 ms` (**2.73× faster!**)
  - `vis_diagram_1280` (`1280×720`): **`161.5 ms`** vision / **`479.2 ms`** TTFT vs `llama.cpp` `1,222.5 ms` (**2.55× faster!**)
  - `vis_warm_turn2`: **`0.2 ms`** vision (cache hit) / **`59.5 ms`** TTFT (`1,044/1,075` prefix cache!) vs `llama.cpp` `164.5 ms` (**2.76× faster!**)
  - **Mean Cold Vision TTFT:** **`359.8 ms`** vs `967.0 ms` (**2.69× faster!**) | **Multimodal Decode:** **`211.6 tok/s`** mean (`221.9` peak) vs `102.3 tok/s` (**2.07× faster!**)
- **Decision:** **PROMOTED**!

### EXP-012 — Final Unified Metal 4 Release + 150-Task Public Benchmark Verification (**PROMOTED**)
- **Date:** 2026-12-07
- **Refinements & Ablations:**
  1. **Zero-Waste MTP Refresh Fast-Path (KEPT):** Skipping unused `blk.40` QSA attention + MoE whenever `compute_draft_tok == false` cut commit/refresh overhead cleanly with 100% bit-exact KV cache, lifting unified 31-task mean decode from `200.57 → 206.35 tok/s` (`260.0 tok/s` peak) and slashing total 31-task wall time from `102.48s → 86.80s` (`1.94×` faster than `llama.cpp` MTP's `168.55s`!).
  2. **Hybrid Precision Prefill Policy (KEPT):** Running pure-text cold prompts `<= 256` tokens through FP32 `Batch-8` prefill eliminates FP16 NAX router tie-flips on short reasoning/coding prompts (restoring `27/28`, `0` degens vs `25/28` with FP16 NAX on short prompts), while all long prompts (`> 256` tokens: `1.2K`–`50.2K`), warm prefix tails, and multimodal vision prompts run on Metal 4.0 NAX (`2,847 tok/s`, `48.5 ms` vision, `51–66 ms` warm TTFT).
  3. **4-Row `MoE Down` Kernel (REVERTED):** Initially cut `verify` time by `0.6 ms/rnd`, but caused a subtle FP32 divergence under `MTLMathModeFast` (`logic_race` flipped at char 562, `code_grid_k` looped) — caught immediately by our 31-task quality gate and reverted cleanly to the exact 1-row `EXP-009` kernel.
- **Full Verification Matrix (`qwen4-metal4 v11` Unified Server):**
  - **31-Task Multi-Reasoning Gate (`results/exp012_unified_final_31.json`):** **`27/28 (96.4%)` core**, **`0` degens** (strictly beats `llama.cpp` `26/28`), **`206.35 tok/s`** mean (**`220.7 tok/s`** coding, **`260.0 tok/s`** peak), **`86.80s`** wall!
  - **150-Task Public Benchmarks (`results/exp012_standard_150.json`, `effort=low`):**
    - **GSM8K-50:** **`49/50 (98.0%)`** @ **`192.3 tok/s`** (`42.8s`)
    - **HumanEval-50 (`pass@1`):** **`43/50 (86.0%)`** @ **`217.2 tok/s`** (`88.5s`)
    - **MMLU-Pro-50:** **`38/50 (76.0%)`** @ **`165.3 tok/s`** (`199.4s`)
  - **6-Task Multimodal Vision Gate (`results/exp011_nax_vision_vis6.json`):** **`6/6 (100.0%)`**, **`48.5 ms`** vision / **`191.4 ms`** TTFT (`640×480`), **`359.8 ms`** mean cold TTFT (**`2.69×`** faster than `llama.cpp`'s `967.0 ms`), **`59.5 ms`** warm Turn-2 (`0.2 ms` image cache + `1044/1075` prefix cache), **`211.6 tok/s`** multimodal decode!
  - **6-Task Cold Prefill & Prefix Cache Gate (`results/exp010_nax_prefill_pf.json`):** **`6/6 (100.0%)`** up to `50.2K` tokens, **`2,847.2 tok/s`** @ `1.2K` (**`1.78×`** faster than `llama.cpp`), **`2,286.6 tok/s`** @ `4.5K`, **`2,149.7 tok/s`** @ `16.9K`, **`1,815.6 tok/s`** @ `50.2K`, **`51.4–66.0 ms`** warm Turn-2 TTFT!
- **Decision:** **KEPT** (superseded by `EXP-018`).

---

## Track G: Round-2 Frontier Autoresearch (`EXP-013` → `EXP-018`)

Systematic evaluation of every remaining decode, prefill, and vision lever ordered from highest-ROI to highest-risk against our immutable Day-0 gates:

### `EXP-013` — Low-TG Batch Grid (33-TG HC/Router + 4-Row MoE Down) & Linear MTP-3/4 Rollout — **DISCARDED**
- **40-Core Occupancy Discovery:** Reducing `hc_down` and `router` grids to 33 TGs underutilized M5 Max's 40 GPU cores (`HC mix` regressed `1.33 → 1.80 ms`; 4-row `MoE down` regressed `1.39 → 1.52 ms`).
- **MTP Depth Decay Measured:** Chaining Qwen4's 1-layer `blk.40` MTP beyond depth 2 hit a steep hidden-state drift cliff (`d0=86%`, `d1=41–50%`, **`d2=5–7%`**, **`d3=0%`**), dropping coding decode from `202.6` (`MTP=2`) → `184.2` (`MTP=3`) → `151.3 tok/s` (`MTP=4`). Reverted cleanly.

### `EXP-014` — Confidence-Gated Adaptive MTP (`tau=(1.5, 1.25)`) & FP16 `xn_h` Prefill — **DISCARDED AS DEFAULT**
- **Result (`results/exp014_lossless_31.json`):** Adding `top1 - top2` logit margin output to `lm_shortlist_argmax1024_kernel` boosted plain prose decode **`+9.0%`** (`187.8 → 204.6 tok/s`, acceptance `47.7% → 71.6%`), but on the 31-task reasoning suite trimming `d1` dropped score/wall (`26/28`, `202.9 tok/s`, `97.2s` vs `27/28`, `86.8s`). Similarly, reading FP16 `xn_h` in `pf_hc_up_q4a_nax` caused a 1-space OCR shift (`KESTREL- 904`).
- **Action:** Kept `--tau0`/`--tau1` as optional CLI flags (default `0.0`), restored lossless FP32 `xn` in NAX `HC mix`, and promoted the O(1) 64K 4-gram Hash PLD into `EXP-018`.

### `EXP-015` — Vision `64×128` Zero-SMEM Direct-`cT` NAX Tile — **DISCARDED**
- **Result (`results/exp015_vis64x128.json`):** Roofline math showed 27-layer ViT is NAX compute-bound (`987 GFLOPs` vs `1.68 ms` DRAM), not DRAM-bound (ruling out `Q8_0` ViT weights which add unpack overhead). Testing `64×128` tiles with direct cooperative-tensor scatter epilogue was slower than our `64×64` coalesced-SMEM kernel on `640×480` (`54.9 ms` vs `47.4–49.5 ms`). Reverted cleanly.

### `EXP-016` / `EXP-016b` — Dynamic Probability-Mass `top-p` MoE Routing — **DISCARDED**
- **Result:** Co-applying dynamic cumulative-mass expert selection (`k ∈ [k_min..8]`) across both 40L target and `blk.40` MTP reached **`218.2 tok/s` mean / `267.6 tok/s` peak** with `0` degens at `(p=0.85, k_min=4)` (`results/exp016_topp085_31.json`), but scored **`25/28 (89.3%)`** — 1 task below our `26/28` gate (`96.1s` wall). Raising to `(p=0.90, k_min=5)` (`results/exp016b_topp090_k5_31.json`) scored `25/28` at `196.0 tok/s` (`108.9s` wall). Exposed as optional `--moe-p`/`--moe-kmin` flags (default exact `1.0`).

### `EXP-017` — Uniform 3-Bit Hadamard Lloyd-Max Routed MoE (`WHT32-LM3`, exact `k=8`) — **DISCARDED**
- **Result (`results/exp017_moelm3_31.json`):** Scored `19/28` (`111.1s` wall) — slower than lossless `Q4_1` even on short prompts (`math` `202` vs `211 tok/s`, `logic` `183` vs `201 tok/s`) due to WHT32 transform overhead and MTP draft/verify drift, and incompatible with `Q4_1` NAX prefill on long context.

### `EXP-018` — Final Lossless Round-2 Champion (**PROMOTED TO PRODUCTION**)
- **Promoted Pure-Lossless Upgrades (`engine/qwen4_prefill_nax.metal`, `engine/qwen4_metal4.mm`, `scripts/metal4_server.py`):**
  1. **`PF_MAX_B = 2048` Dense / `B = 1024` Sparse NAX Prefill:** Eliminates the second `18.12 GB` MoE read on `1.2K` prompts (runs `1,181` tokens in **1 single chunk**) and halves MoE weight reads across `4.5K–50.2K` contexts!
  2. **2D-Parallel `pf_dn_conv_l2_kernel` + Race-Free `conv_hist` Update + 64-TG Preloaded `(Q, K, V, beta, g_exp)` FP16 DeltaNet SSM:** Cut `DN conv+SSM` from `22.25 ms → 17.45 ms` (`29,338 tok/s eq`, **1.28× faster**).
  3. **`8×`-GQA-Shared `pf_qsa_flash_attn_f16_kernel`:** Maps 1 TG per KV head (`Grid = (2, B, 1)`, 8 SIMDgroups = 8 Q heads sharing `K/V` in 8 KB SMEM), cutting QSA KV cache DRAM bandwidth by **8×** from `1.2K` to `50.2K`!
  4. **O(1) Full-Context 64K 4-Gram Hash PLD + Startup NAX Page Warmup:** Eliminates first-request page-fault stalls (`prefill_1k_cold` `473.6 → 341.6 ms`) and hits `264.3 tok/s` peak lossless decode!
- **Full Unified Verification (`results/exp018_final_mm_pf.json` + `results/exp018_final_31.json`):**
  - **Cold Prefill (`6/6 PASS`):** **`3,479.0 tok/s`** @ `1.2K` (`341.6 ms` TTFT, **`2.18×`** `llama.cpp`, **`3,636 tok/s`** CLI!), **`2,661.3 tok/s`** @ `4.5K` (**`1.81×`**), **`2,513.3 tok/s`** @ `16.9K` (**`1.75×`**), **`2,345.4 tok/s`** @ `50.2K` (`21.4 s` vs `35.7 s`, **`1.67×`** `llama.cpp`!)
  - **Warm Prefix Cache:** **`49.0 ms`** (`1.2K`, **`1.86×`**) and **`49.7 ms`** (`50.2K`, `50,163` cached, **`1.91×`** faster than `llama.cpp` `94.9 ms`!)
  - **Multimodal Vision (`6/6 PASS`):** **`181.4 ms`** `640×480` TTFT (`2.38×`), **`338.9 ms` mean cold TTFT (`2.85×` faster than `llama.cpp` `967.0 ms`!)**, **`60.6 ms`** warm Turn-2 (`0.2 ms` cached vis).
  - **31-Task Multi-Reasoning Gate:** **`27/28 (96.4%)` core**, **`0` degens** (beating `llama.cpp` `26/28`), **`202.6–206.4 tok/s`** mean (**`264.3 tok/s` lossless peak — `3.23×` over `llama.cpp` base!**), **`88.1 s`** wall (**`1.91×`** faster than `llama.cpp` MTP).
  - **150-Task Public Benchmarks (`EXP-012`, identical `Q4_1` decode):** GSM8K `49/50 (98.0%)`, HumanEval `43/50 (86.0%)`, MMLU-Pro `38/50 (76.0%)` (`130/150 = 86.7%`).
- **Decision:** **PROMOTED TO PRODUCTION** (`local-model qwen4` & `https://github.com/taharafiq/qwen4-metal`).
