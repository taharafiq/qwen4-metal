# Qwen4-35B-A3B Metal 4 Autoresearch Lab Log (`EXPERIMENTS.md`)

Running chronological + track-organized log of all experiments for optimizing **Qwen4-35B-A3B** on **Apple M5 Max (40-core Metal 4 GPU, 128 GB, 534.6 GB/s DRAM peak)**.

Live visual dashboard artifact: `qwen4_dashboard.html` (auto-generated via `python3 scripts/update_dashboard.py`).

---

## Promotion Gate (Immutable Day-0 Contract)
Every promoted candidate must satisfy:
1. **31-task multi-reasoning core accuracy (`28` scored tasks across `off`/`low`/`high`):** `>=` baseline `llama.cpp` accuracy and `<= 1` degenerate (target `0/31`).
2. **6-task multimodal vision suite:** `>=` baseline vision accuracy (target `6/6`) with zero text regression.
3. **Cold prefill & warm prefix cache:** Measured at `1.1K`, `4.3K`, `16K`, `48K` tokens.
4. **Public benchmark sanity check (on major milestones):** GSM8K-50, HumanEval-50 (`pass@1`), MMLU-Pro-50.

---

## Track 0: Setup & Baselines
*(Pending download completion of `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` + `mmproj-F16.gguf` and `llama.cpp b13043` verification.)*
