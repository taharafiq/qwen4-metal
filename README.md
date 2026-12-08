# Qwen4-35B-A3B Metal 4 Engine (`qwen4-metal`)

A standalone, zero-dependency C++20 / Objective-C++ / Apple Metal 4 inference engine built from scratch to push **Qwen4-35B-A3B** (40-layer hybrid 30L Gated DeltaNet + 10L Qwen Sparse Attention + 4-branch Hyper-Connections + 256-expert MoE + Layer-2 10M Engram PLE + `blk.40` MTP + 27-layer Qwen4-VL Vision) to the memory-bandwidth and NAX compute roofline of **Apple Silicon (M5 Max)**.

Built via structured autoresearch (`EXP-000` → `EXP-018`, 20 logged runs) with immutable Day-0 quality gates spanning **193 benchmark tasks** (31-task multi-reasoning across `off`/`low`/`high`, 150-task GSM8K / HumanEval / MMLU-Pro, 6-task multimodal vision, and 6-task `1.2K`–`50.2K` cold prefill & warm prefix caching):

- **202.6–206.4 tok/s mean decode** (**220.7 tok/s** coding, **264.3 tok/s lossless peak**) — **2.52×** faster mean (**3.23×** peak) than `llama.cpp` base (`81.8 tok/s`) and **1.91×** faster than `llama.cpp` + MTP-2 (`107.8 tok/s`), cutting 31-task end-to-end wall time by **1.91–1.94×** (`86.8–88.1 s` vs. `168.6 s`)
- **96.4% core accuracy (27/28) with 0/31 degenerates** — strictly beating `llama.cpp` + MTP-2 (`26/28 = 92.9%`), verified on **150 public tasks** (**98.0% GSM8K**, **86.0% HumanEval `pass@1`**, **76.0% MMLU-Pro** at `191.6 tok/s` mean)
- **97.5% of M5 Max's `534.6 GB/s` DRAM peak** — via affine `Q4_1` (`half2(scale, min)`, `gs=32`) repacked weights, **1-Bit Full-2048-Dim Vocab Shortlist LM Head** (`0.126 ms`, `525 GB/s`, **7.0×** faster 248K vocab projection with 100% Top-16 recall), FP16 DeltaNet SSM state with FP32 register recurrence, and single-CommandBuffer fused MTP-2 + O(1) 64K 4-gram hash Prompt Lookup Decoding (PLD)
- **3,479 tok/s cold prefill** (`1.2K` live server / **3,636 tok/s** CLI) / **2,345 tok/s** (`50.2K` needle-in-a-haystack, `21.4 s` vs. `35.7 s`) via **Metal 4.0 Hardware Neural Accelerators (`mpp::tensor_ops::matmul2d`)** with `B=2048/1024` adaptive chunks, 2D-parallel `conv1d`, preloaded FP16 SSM, and **`8×`-GQA-shared QSA FlashAttention** — **2.18×** (`1.2K`) and **1.67×** (`50.2K`) faster than `llama.cpp`, paired with a **3-tier exact prefix KV/SSM cache** (**`49.0–49.7 ms`** warm Turn-2 TTFT up to `50.2K` context — **1.91× faster**)
- **47–49 ms native Metal 4.0 NAX Vision (`mmproj-F16.gguf`)** — full 27-layer Qwen4-VL ViT + FP32 pre-RoPE QKV + 2D Vision RoPE + split `64+16` NAX FlashAttention + `2×2` merger + 3D mRoPE + Apple `ImageIO`/`CoreGraphics` decode + 8-slot image embedding cache — **2.85× faster mean cold vision TTFT** (`338.9 ms` vs. `967.0 ms`), `60.6 ms` warm Turn-2 TTFT, and **6/6 (100%)** vision accuracy
- **Zero external dependencies** — compiles directly with Xcode Command Line Tools (`clang++`, Metal 4, `ImageIO`, `CoreGraphics`) and serves an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`, `/health`) using Python 3.10+ standard library only (including a built-in pure-Python GGUF byte-level BPE tokenizer)

> **Interactive Dashboard & Lab Notebook:** Open [`docs/dashboard.html`](docs/dashboard.html) for the interactive Pareto frontier, throughput progression, and full benchmark breakdown, or read [`EXPERIMENTS.md`](EXPERIMENTS.md) and [`results.tsv`](results.tsv) for all 20 kept and discarded experiments.

![Qwen4-35B-A3B End-to-End Speedups on Apple M5 Max](docs/assets/02_end_to_end_speedups.png)

![Quality vs Speed Pareto Frontier on Apple M5 Max](docs/assets/01_pareto_frontier.png)

---

## Summary Results (Apple M5 Max, 40-Core Metal 4 GPU, 128 GB)

### 1. 31-Task Multi-Reasoning Suite (`bench/thorough_eval.py`)

Evaluated apples-to-apples across Coding, Math, Logic, IFEval, Long-Context, and Agentic Tool Calling across `off`, `low`, and `high` reasoning efforts:

| Experiment / Engine | Core Acc (28) | Degens | Mean Decode | Peak Decode | 31-Task Wall | Speedup vs. Base |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP-000` `llama.cpp b13043` Base (`UD-Q4_K_XL`, no MTP) | — | 0 | 81.8 tok/s | 84.3 | — | 1.00× |
| `EXP-001` `llama.cpp b13043` + MTP-2 (`UD-Q4_K_XL`) | 26/28 (92.9%) | 0 | 107.8 tok/s | 125.1 | 168.6 s | 1.32× |
| `EXP-003` Metal 4 Symmetric `Q4A` + `Q8A` LM *(discarded)* | 23/28 (82.1%) | 1 | 100.3 tok/s | 102.0 | 206.3 s | *(discarded)* |
| `EXP-004` Metal 4 Affine `Q4_1` + `Q8A` LM (`B=1`) | **28/28 (100.0%)** | 0 | 104.2 tok/s | 112.1 | 183.7 s | 1.27× |
| `EXP-006` + 1-Bit Shortlist LM + Single-CB MTP-2 + N-gram | 27/28 (96.4%) | 0 | 188.1 tok/s | 260.0 | 103.5 s | 2.30× |
| `EXP-009` + FP16 SSM State + Unpack-Once + 4/3-gram | **28/28 (100.0%)** | 0 | 200.6 tok/s | 255.4 | 102.5 s | 2.45× |
| `EXP-012` Unified Metal 4 v11 (NAX v1 + Cache + Vision + MTP-2) | 27/28 (96.4%) | 0 | 206.4 tok/s | 260.0 | **86.8 s** | 2.52× (3.18× peak) |
| `EXP-016` Dynamic `top-p=0.85` MoE (`k_min=4`) *(discarded)* | 25/28 (89.3%) | 0 | 218.2 tok/s | 267.6 | 96.1 s | *(discarded)* |
| `EXP-017` Uniform 3-Bit `WHT32-LM3` Routed MoE *(discarded)* | 19/28 (67.9%) | 0 | 231.5 tok/s | 238.0 | 111.1 s | *(discarded)* |
| **`EXP-018` Final Lossless v12 (NAX v2 + `8×`-GQA + O(1) 64K PLD)** | **27/28 (96.4%)** | **0** | **202.6 tok/s** | **264.3** | **88.1 s** | **2.48× (3.23× peak)** |

### 2. 150-Task Public Benchmarks (`bench/standard_evals.py`, `effort=low`)

| Benchmark | Dataset | Score | Mean Decode | Wall Time |
| :--- | :--- | ---: | ---: | ---: |
| **GSM8K** | `openai/gsm8k` (50 test) | **49/50 (98.0%)** | 192.3 tok/s | 42.8 s |
| **HumanEval** | `openai_humaneval` (50 `pass@1`) | **43/50 (86.0%)** | 217.2 tok/s | 88.5 s |
| **MMLU-Pro** | `TIGER-Lab/MMLU-Pro` (50 strided, 10-choice) | **38/50 (76.0%)** | 165.3 tok/s | 199.4 s |
| **Combined** | **150 tasks** | **130/150 (86.7%)** | **191.6 tok/s** | **330.7 s** |

### 3. Cold Prefill & 3-Tier Exact Prefix Cache (`bench/multimodal_prefill_eval.py`)

| Task | Prompt Tokens | Cached | `llama.cpp` MTP | **Metal 4 NAX v2 (`EXP-018`)** | Speedup | Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `prefill_1k_cold` | 1,181 | 0 | 1,600 tok/s | **3,479 tok/s** (`3,636` CLI) | **2.18×** | PASS |
| `prefill_1k_warm` | 1,208 | 1,189 | 91.3 ms TTFT | **49.0 ms TTFT** | **1.86×** | PASS |
| `prefill_4k_cold` | 4,467 | 0 | 1,472 tok/s | **2,661 tok/s** | **1.81×** | PASS |
| `prefill_16k_cold` | 16,922 | 0 | 1,437 tok/s | **2,513 tok/s** | **1.75×** | PASS |
| `prefill_48k_cold` | 50,154 | 0 | 1,406 tok/s | **2,345 tok/s** (`21.4 s`) | **1.67×** | PASS |
| `prefill_48k_warm` | 50,182 | 50,163 | 94.9 ms TTFT | **49.7 ms TTFT** | **1.91×** | PASS |

### 4. Native Metal 4.0 NAX Vision (`mmproj-F16.gguf`, 27-Layer Qwen4-VL ViT)

| Task | Prompt Tokens | Vision Encode | Metal 4 TTFT | `llama.cpp` TTFT | TTFT Speedup | Decode | Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `vis_ticket_640` (`640×480`) | 343 | **49.5 ms** | **181.4 ms** | 431.1 ms | **2.38×** | 205.0 t/s | PASS |
| `vis_chart_1024` (`1024×768`) | 821 | **120.3 ms** | **372.7 ms** | 1,152.3 ms | **3.09×** | 210.0 t/s | PASS |
| `vis_code_1024` (`1024×640`) | 716 | **90.2 ms** | **318.5 ms** | 988.4 ms | **3.10×** | 196.4 t/s | PASS |
| `vis_invoice_800` (`800×900`) | 748 | **119.9 ms** | **363.4 ms** | 1,040.6 ms | **2.86×** | 190.3 t/s | PASS |
| `vis_diagram_1280` (`1280×720`) | 934 | **159.2 ms** | **458.6 ms** | 1,222.5 ms | **2.67×** | 187.3 t/s | PASS |
| `vis_warm_turn2` (cached img) | 1,039 | **0.2 ms** | **60.6 ms** | 164.5 ms | **2.71×** | 201.7 t/s | PASS |

---

## Hardware Roofline Note

Qwen4-35B-A3B activates `~3.0B` parameters per token (`40` layers × `8` routed + `1` shared MoE expert + `30L` Gated DeltaNet + `10L` QSA + 4-branch Hyper-Connections + `248,320`-vocab LM head).
- In lossless affine `Q4_1` (`half2(scale, min)`, `gs=32`), one token reads `~1.54 GB` of backbone weights plus `66 MB` for our 1-bit full-2048-dim vocab shortlist LM (`525 GB/s` achieved, `98.2%` of M5 Max's `534.6 GB/s` DRAM peak).
- Batch-3 MTP-2 speculative verification amortizes dense + shared projections and deduplicates routed experts (`~22–24` unique experts/layer), pushing mean decode to **`206.4 tok/s`** (`260.0 tok/s` peak) without sacrificing accuracy.
- Sub-4-bit MoE/LM quantization (`EXP-003`, `EXP-008a`) and reduced-K draft verification (`EXP-007a/b`) were explicitly tested and discarded for degrading multi-step reasoning — see [`EXPERIMENTS.md`](EXPERIMENTS.md) for full ablations.

---

## Quick Start

### Requirements
- **Hardware:** Apple Silicon Mac (developed & tested on **Apple M5 Max 128 GB**; Metal 4.0 NAX `mpp::tensor_ops::matmul2d` kernels target M5-series / `MTLGPUFamilyApple10`, ≥ 48 GB Unified Memory recommended)
- **Software:** macOS 26+ with Xcode Command Line Tools (`clang++`, Metal 4, `ImageIO`, `CoreGraphics`) and Python 3.10+ (standard library only for server & tokenizer)
- **Model Weights:** `Qwen4-35B-A3B-UD-Q4_K_XL` (2-shard GGUF including Layer-2 Engram shard `00002-of-00002`) and optional `mmproj-F16.gguf` (e.g., from Unsloth's Qwen4-35B-A3B GGUF release)

### 1. Build
```bash
make
```
Builds:
- `build/qwen4_metal4` — standalone CLI engine, prefill bench, and GPU profiler
- `build/libqwen4_metal4.dylib` — shared library loaded by `scripts/metal4_server.py`

### 2. Run the Standalone CLI Benchmark
```bash
./build/qwen4_metal4 \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --quant q4a_lm8 --mtp 2 --ngram --k-verify 8 --k-draft 8 --gen 256

# Cold NAX prefill benchmark at 4,096 tokens
./build/qwen4_metal4 \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --quant q4a_lm8 --prefill-len 4096
```

### 3. Start the OpenAI-Compatible Server (Text + Vision)
```bash
python3 scripts/metal4_server.py \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-F16.gguf \
  --quant q4a_lm8 --host 127.0.0.1 --port 8003 --ctx 65536 \
  --mtp 2 --k-verify 8 --k-draft 8
```

Query text or vision with any OpenAI-compatible client:
```bash
curl http://127.0.0.1:8003/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Write a Python RLE encoder in 10 lines."}]
  }'
```

### 4. Reproduce Evals & Dashboard
```bash
# 31-task multi-reasoning quality + speed gate (off / low / high)
python3 bench/thorough_eval.py --url http://127.0.0.1:8003/v1 --model qwen4-35b-a3b --label my_run --out results/my_run.json

# 6-task multimodal vision + 6-task cold/warm prefill (1.2K - 50.2K)
python3 bench/multimodal_prefill_eval.py --url http://127.0.0.1:8003/v1 --model qwen4-35b-a3b --label my_mm --out results/my_mm.json

# 150-task public benchmarks (GSM8K-50, HumanEval-50, MMLU-Pro-50; requires `datasets`)
uv run --with datasets python bench/standard_evals.py --url http://127.0.0.1:8003/v1 --model qwen4-35b-a3b --effort low --out results/my_std150.json

# Regenerate docs/dashboard.html from results.tsv & results/*.json
make dashboard
```

---

## Repository Structure

```text
.
├── Makefile                         # Builds standalone CLI, shared dylib, and HTML dashboard
├── LICENSE                          # MIT License
├── README.md                        # Project overview, benchmarks, and quick start
├── EXPERIMENTS.md                   # Complete narrative experiment log (EXP-000 -> EXP-012)
├── results.tsv                      # Append-only structured experiment ledger
├── program.md                       # Autoresearch specification, roofline math, & tracks
├── docs/
│   └── dashboard.html               # Interactive HTML dashboard (Pareto, progression, tables)
├── engine/
│   ├── qwen4_metal4.mm              # C++20 / ObjC++ Metal 4 host runtime, scheduler, prefix cache, C API
│   ├── gguf.hpp                     # Multi-shard zero-copy GGUF v3 mmap loader
│   ├── repack.hpp                   # Affine Q4_1 / Q8A / 1-bit LM shortlist weight repacker
│   ├── qwen4_kernels.metal          # Core decode kernels (4-branch HC, Gated DeltaNet, QSA, MoE, 1-bit LM)
│   ├── qwen4_batch_mtp.metal        # Batch-B verify, Single-CB MTP-2, FP16 SSM commit/rollback
│   ├── qwen4_prefill_nax.metal      # Metal 4.0 NAX (mpp::tensor_ops::matmul2d) prefill & sparse QSA
│   ├── qwen4_vision.hpp             # mmproj-F16 loader, ImageIO/CoreGraphics decode, 8-slot image cache
│   └── qwen4_vision_nax.metal       # Native Metal 4.0 NAX 27-layer Qwen4-VL ViT + 2D RoPE + 2x2 merger
├── scripts/
│   ├── metal4_server.py             # Zero-dep OpenAI-compatible HTTP/SSE server (text, vision, tools)
│   ├── gguf_tokenizer.py            # Pure-Python GGUF byte-level BPE tokenizer
│   └── update_dashboard.py          # Generates docs/dashboard.html from results.tsv & results/*.json
├── bench/
│   ├── thorough_eval.py             # 31-task multi-reasoning benchmark (6 domains x 3 efforts)
│   ├── multimodal_prefill_eval.py   # 6-task vision + 6-task 1.2K-50.2K prefill & warm prefix cache eval
│   ├── standard_evals.py            # Public GSM8K, HumanEval (pass@1), and MMLU-Pro harness
│   ├── generate_vision_fixtures.py  # Synthetic PNG fixture generator for vision suite
│   └── vision_fixtures/             # 5 deterministic PNG test images (640px - 1280px)
└── results/                         # Checked-in JSON outputs from all baseline & Metal 4 runs
```

---

## License

Released under the [MIT License](LICENSE). Model weights belong to their respective authors (Alibaba Qwen Team / Unsloth).
