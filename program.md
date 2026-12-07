# Qwen4-35B-A3B Metal 4 Autoresearch Program (`qwen4-optimized`)

## Mission & Moonshot Target
Push **Qwen4-35B-A3B** (35B MoE, ~3B active + 20.5B Layer-2 Engram PLE + 2B 1-layer MTP + 0.45B 27-layer Qwen4-VL ViT) to **maximum quality-preserving inference speed** on **Apple M5 Max** (40-core Metal 4 GPU, 128 GB Unified Memory, `534.6 GB/s` measured DRAM peak, `47.4 / 57.0 TFLOPS` Hardware Neural Accelerators):
- **North-Star Target:** **10× inference speed** over baseline `llama.cpp` (decode + cold prefill + vision + end-to-end wall time) — while maintaining **zero quality degradation** across text reasoning, public benchmarks, AND multimodal vision.

## Hardware & Model Roofline Physics (Apple M5 Max)

| Parameter | Qwen4-35B-A3B Spec | Hardware Implication |
| :--- | :--- | :--- |
| **Backbone** | 40 layers = 10 × (3× Gated DeltaNet + 1× Qwen Sparse Attention) | 75% of layers have O(1) fixed-size recurrent state (~2 MB/layer = 60 MB total)! |
| **Hidden / MoE** | `D = 2048`, `FF_EXP = 512`, `256` routed (`top_k = 8`) + `1` shared | Power-of-2 dims (`2048`, `512`)! Zero awkward tail-packing; perfect 128B cache-line bursts! |
| **Hyper-Connections** | `hc_count = 4`, `hc_lowrank = 256` (4-branch gated residual) | Tiny weights (`< 2 MB/layer`), massive dispatch-fusion win when fused into norm/proj! |
| **Gated DeltaNet (30L)** | `16` QK heads × `128`, `32` V heads × `128`, `conv_k = 4`, FP32 SSM | State `32×128×128` = 2 MB/layer (`60 MB` total) fits in M5 Max SLC! |
| **Qwen Sparse Attn (10L)** | `16` Q, `2` KV (`d=256`, RoPE `64` mRoPE), Indexer MQA (`4Q/1KV`, `d=128`, budget `2048`) | Only 10 attention layers with 2 KV heads → tiny KV cache (`~2.5 GB` at 256K ctx!) |
| **PLE N-gram Engram (L2)** | 10M bigrams/trigrams (`ngram_size=3`, `heads=8`, `conv_k=4`, `D=2048`) | O(1) lookup of 8 rows (`< 16 KB/tok`) — ZERO DRAM bandwidth bottleneck! Resident in RAM or mmap! |
| **LM Head** | `248,320 × 2048` (`0.51B` params) | At Q6_K/Q8_0 (~400–508 MB/tok), this alone is **~25–30% of every single token's DRAM!** |
| **Active Bytes / Token (`UD-Q4_K_XL`)** | **3,105.7 MB/tok** (`1,078 MB` DeltaNet Q8 + `417 MB` LM Q6 + `366 MB` HC Q8 + `316 MB` QSA Q8 + `803 MB` MoE+Shared) | **Measured `UD-Q4_K_XL` `B=1` ceiling = `172.1 tok/s`** (`5.81 ms`); surgical `Q4A` + Shortlist LM cuts active bytes **`3.11 GB → 1.56 GB`** (**`343 tok/s` `B=1`**)! |
| **MTP Speculative Head** | 1 full-attention + MoE layer: **only `57.5 MB` active** (`~32 MB` @ Q4A, SLC-resident!) + shared `417 MB` LM head | Measured **87.5% MTP acceptance** (`56/64`); eliminating the `417 MB` LM head read per draft step via a `~24 MB` SLC draft LM head drops draft cost to `~0.15 ms/tok` → **550–850+ tok/s** target! |
| **Vision Tower (`mmproj`)** | 27-layer ViT (`D=1152`, `FF=4304`, `H=16`, `patch=16`, `merge=2×2`) | Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) targets **`< 25 ms`** per `640×640` image! |

## Day-0 Improvements Over Our Previous Inkling-2-Mini Loop
1. **Immutable Quality Gate FIRST (Zero 10× Mirages):** Every promoted engine must pass:
   - **31-task multi-reasoning suite** (Coding, Math, Logic, IFEval, Long-Context, Tool Calling across `off`/`low`/`high` effort): core accuracy **≥ baseline** and **≤ 1 degenerate** (target `0/31`).
   - **6-task multimodal vision suite** (Chart OCR, KPI extraction, diagram reading, code screenshot, ticket OCR, warm image KV reuse): **≥ baseline accuracy (target 6/6)**.
   - **Public benchmark sanity check** (GSM8K-50, HumanEval-50, MMLU-Pro-50) on major milestones.
2. **Cold Prefill From Day 0:** Metal 4.0 Hardware Neural Accelerators (`mpp::tensor_ops::matmul2d`) + chunked Gated DeltaNet WY-representation / parallel scan + NAX QSA FlashAttention + 3-tier exact prefix KV/SSM checkpointing!
3. **Multimodal Vision From Day 0:** Native zero-dependency Metal 4.0 NAX 27-layer ViT (`mmproj-F16.gguf`) with mRoPE 3D position IDs and content-hashed multi-turn image KV reuse!
4. **Zero External Dependencies From Day 0:** Built-in pure-Python GGUF byte-level BPE tokenizer (`scripts/gguf_tokenizer.py`) verified 100% bit-exact against `llama.cpp`, plus native C++20/ObjC++ Metal 4 engine!

## Optimization Tracks (Living Plan — Updated Continuously)
- **Track 0 — Baseline & Eval Infrastructure:** Download `UD-Q4_K_XL` + `mmproj-F16.gguf`, wire `local-model`, verify text/vision/MTP, build & run full baseline (`llama.cpp` base & MTP, plus `MLX` reference if available), launch live HTML dashboard.
- **Track A — Standalone Metal 4 Engine Bring-Up (Bit-Exact `B=1`):**
  - Multi-shard GGUF v3 zero-copy `mmap` loader (including Layer-2 10M PLE Engram + 1-layer MTP + `mmproj`).
  - Bit-exact Metal 4 kernels for 4-branch Hyper-Connections, Gated DeltaNet (fused QKVZ+Conv+SSM state update), Qwen Sparse Attention (mRoPE + Indexer MQA + Top-512 block-4 sparse FlashAttention), 256-expert Top-8 + Shared Expert MoE, and 248K LM Head.
  - Pure-Python Qwen4 GGUF tokenizer (`100%` bit-exact parity vs `llama.cpp`).
  - Single fused GPU command buffer (zero CPU sync per token) — target: **2.5×–3.5×** over `llama.cpp` on `B=1` alone!
- **Track B — Roofline Saturation (`95%+` M5 Max DRAM Peak):**
  - Load-time 128B-aligned split-scale weight repacking (`Q4A` / `Q4KA` / `NVFP4A`) for all 256 MoE experts + dense projections + 248K LM head.
  - SLC-resident Gated DeltaNet SSM states (`60 MB` total across 30 layers fits in M5 Max SLC!).
  - Aggressive surgical quantization of the `248,320 × 2048` LM head (Q4A / asymmetric Q3 / two-stage shortlist LM head — huge win since LM head is ~25–30% of every token!).
  - Persistent / mega-fused layer dispatches (target: `< 8` dispatches/layer, `< 350` total per step!).
- **Track C — Bold Speculative Decoding (MTP + Multi-Step + Tree + SafeHighK + Optimal-K):**
  - GPU-resident 1-layer MTP drafter with **SLC-resident Q2/Q4 shortlist draft LM head** (avoiding the 400 MB LM head read per draft step!).
  - **`SafeHighK 8/2` (or `8/1` + shared expert!)**: Notice Qwen4 has an **ALWAYS-ON Shared Expert** plus 8 routed experts! That means draft slots have a built-in dense backbone even at `k_draft = 1` or `2` — potentially cutting batched MoE reads by 50–70% WITHOUT KV-cache poisoning!
  - **Multi-step MTP + N-gram + 2-branch speculative tree + Calibrated `Optimal-K` (`B=2..8`)**: pushing mean accepted tokens/step from `1.6` → `3.5–5.0+`!
  - **Speculative DeltaNet & QSA state rollback** in-place on GPU (zero CPU copy!).
- **Track D — Metal 4.0 NAX Cold Prefill & 3-Tier Prefix KV/SSM Cache:**
  - `mpp::tensor_ops::matmul2d` (`MTLLanguageVersion4_0`) zero-SMEM L2-streaming prefill for all dense, MoE, and QSA projections + chunkwise parallel WY-form Gated DeltaNet prefill!
  - Target: **> 4,000–6,000 tok/s** cold prefill + **< 5 ms** warm cached TTFT (3-tier snapshot of the tiny 60 MB DeltaNet SSM + 10-layer QSA KV!).
- **Track E — Native Metal 4.0 NAX Vision (`mmproj-F16.gguf`):**
  - Port 27-layer Qwen4-VL ViT + `2×2` spatial merger + 3D mRoPE directly to Metal 4.0 NAX (`ImageIO`/`CoreGraphics` decode, zero deps).
  - Target: **`< 25 ms`** for `640×640`, **`< 60 ms`** for `1280×720`, exact numerical parity (`< 0.001`), content-hashed multi-turn image KV reuse!
- **Track F — Bold Frontier Ideas (Pushing Toward 10×):**
  - **Two-Stage Vocab Shortlist / SVD-Folded LM Head** (248K vocab is huge — predicting top-2048 candidates via a `20 MB` SLC low-rank projector + exact verification on the shortlisted rows can cut LM head DRAM by **10×** with **100% bit-exact argmax**!).
  - **Expert-Aware Dynamic Routing / Confidence-Gated Early Exit / Asymmetric Core-Quant** (tested strictly against our immutable 31-task + 6-vision + 150-public eval gate!).
  - **FP16/BF16→Q3/HAD64-Q2U for MoE Experts** (Qwen4 is NOT looped like Inkling, so non-looped 256-expert MoE + always-on Shared Expert may tolerate 3-bit Hadamard rotation with ZERO accuracy drop — cutting MoE bytes by 33%!).
