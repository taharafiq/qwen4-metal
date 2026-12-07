#!/usr/bin/env python3
"""Day-0 Immutable Multimodal Vision + Cold Prefill + Warm Prefix KV Cache Benchmark for Qwen4-35B-A3B.

Tests:
  A. 6 Multimodal Vision Tasks (OCR, Chart Arithmetic, Code Screenshot Bug, Invoice Table, Diagram, Warm Turn-2 Reuse)
  B. 5 Cold Prefill & Warm Prefix KV Benchmarks (1.1K, 1.1K warm, 4.3K, 16K + needle, 48K + warm + needle)
"""
import argparse
import base64
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

FIX_DIR = Path(__file__).resolve().parent / "vision_fixtures"


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def call_chat(base_url: str, model: str, messages: list, max_tokens: int = 128,
              effort: str = "off", cache_prompt: bool = False) -> dict:
    qwen_eff = "off" if effort in ("none", "off") else effort
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": qwen_eff,
        "chat_template_kwargs": {
            "reasoning_effort": qwen_eff,
            "enable_thinking": qwen_eff != "off",
        },
        "cache_prompt": cache_prompt,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_tok_s = None
    content_parts = []
    reason_parts = []
    usage = {}
    timings = {}
    finish = None

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            ch = json.loads(ds)
            if ch.get("error"):
                raise RuntimeError(str(ch["error"]))
            if ch.get("usage"):
                usage = ch["usage"]
            if ch.get("timings"):
                timings = ch["timings"]
            for c0 in ch.get("choices", []):
                delta = c0.get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or rc) and first_tok_s is None:
                    first_tok_s = time.monotonic() - t0
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
                if c0.get("finish_reason"):
                    finish = c0["finish_reason"]

    total_s = time.monotonic() - t0
    ptoks = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    ctoks = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    prompt_ms = timings.get("prompt_ms") or ((first_tok_s or total_s) * 1000.0)
    prompt_tps = timings.get("prompt_per_second") or (ptoks / max(prompt_ms / 1000.0, 1e-6))
    dec_tps = timings.get("predicted_per_second") or (ctoks / max(total_s - (first_tok_s or 0), 1e-3))
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
        "finish_reason": finish,
        "prompt_tokens": int(ptoks),
        "completion_tokens": int(ctoks),
        "ttft_ms": round((first_tok_s or total_s) * 1000.0, 2),
        "prompt_ms": round(float(prompt_ms), 2),
        "prompt_tps": round(float(prompt_tps), 2),
        "decode_tps": round(float(dec_tps), 2),
        "vision_ms": round(float(timings.get("vision_ms", 0.0)), 2),
        "cache_n": int(timings.get("cache_n", 0)),
        "total_s": round(total_s, 3),
    }


def run_vision_suite(url: str, model: str) -> dict:
    results = []
    # 1. Ticket OCR (640x480)
    r1 = call_chat(url, model, [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_data_uri(FIX_DIR / "01_ticket_640x480.png")}},
            {"type": "text", "text": "Read the boarding pass. Return ONLY the train number, departure gate, and access code."},
        ],
    }], max_tokens=64, effort="off", cache_prompt=False)
    ok1 = all(k in r1["content"].upper() for k in ("QX-749", "B14", "KESTREL-904"))
    results.append({"id": "vis_ticket_640", "passed": ok1, **r1})

    # 2. Bar Chart Arithmetic (1024x768)
    r2 = call_chat(url, model, [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_data_uri(FIX_DIR / "02_chart_1024x768.png")}},
            {"type": "text", "text": "What is the exact difference between the highest region (US-East) and the lowest region (SA-East)? Show both numbers and the difference."},
        ],
    }], max_tokens=96, effort="off", cache_prompt=False)
    ok2 = all(k in r2["content"] for k in ("585", "227", "358"))
    results.append({"id": "vis_chart_1024", "passed": ok2, **r2})

    # 3. Code Screenshot Bug (1024x640)
    r3 = call_chat(url, model, [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_data_uri(FIX_DIR / "03_code_1024x640.png")}},
            {"type": "text", "text": "Look at the Python function in the image. For arr = [2, 4, 6, 8] and target = 10, what exact integer does the buggy code return, and what should `hi` be initialized to instead?"},
        ],
    }], max_tokens=160, effort="low", cache_prompt=False)
    ok3 = ("3" in r3["content"]) and ("len(arr)" in r3["content"])
    results.append({"id": "vis_code_1024", "passed": ok3, **r3})

    # 4. Invoice Table (800x900)
    r4 = call_chat(url, model, [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_data_uri(FIX_DIR / "04_invoice_800x900.png")}},
            {"type": "text", "text": "Read the invoice. Return the invoice number, the NVMe Enclosure subtotal, and the final TOTAL DUE."},
        ],
    }], max_tokens=96, effort="off", cache_prompt=False)
    ok4 = all(k in r4["content"] for k in ("INV-8824", "189", "450"))
    results.append({"id": "vis_invoice_800", "passed": ok4, **r4})

    # 5. Architecture Diagram (1280x720) — cache_prompt=True to prime Turn-2 warm reuse!
    diag_uri = img_data_uri(FIX_DIR / "05_diagram_1280x720.png")
    turn1_msg = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": diag_uri}},
            {"type": "text", "text": "From the diagram, what are the MoE expert count, the Qwen Sparse Attention budget, and the Layer-2 Engram table size?"},
        ],
    }
    r5 = call_chat(url, model, [turn1_msg], max_tokens=128, effort="off", cache_prompt=True)
    ok5 = all(k in r5["content"].replace(",", "") for k in ("256", "2048", "10000000")) or (
        "256" in r5["content"] and "2048" in r5["content"] and ("10,000,000" in r5["content"] or "10M" in r5["content"] or "10 million" in r5["content"].lower())
    )
    results.append({"id": "vis_diagram_1280", "passed": ok5, **r5})

    # 6. Multi-turn Warm Image Reuse on the exact same 1280x720 diagram
    r6 = call_chat(url, model, [
        turn1_msg,
        {"role": "assistant", "content": r5["content"]},
        {"role": "user", "content": "And how many layers is the Vision Tower (mmproj), and what is its patch size?"},
    ], max_tokens=64, effort="off", cache_prompt=True)
    ok6 = ("27" in r6["content"]) and ("16" in r6["content"])
    results.append({"id": "vis_warm_turn2", "passed": ok6, **r6})

    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']:18s} ttft={r['ttft_ms']:7.1f}ms  vis={r['vision_ms']:6.1f}ms  "
              f"ptoks={r['prompt_tokens']:4d}  cache={r['cache_n']:4d}  dec={r['decode_tps']:6.1f} t/s | {r['content'].strip()[:60]}", flush=True)

    return {
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "pct": round(100.0 * sum(r["passed"] for r in results) / len(results), 1),
        "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in results[:5]), 1),
        "warm_turn2_ttft_ms": r6["ttft_ms"],
        "results": results,
    }


def make_haystack(target_words: int, needle_code: str, position_frac: float = 0.62) -> str:
    para = (
        "Telemetry node audit log: shard telemetry verified nominal throughput across ingress routers, "
        "Kafka partition leaders remained balanced with zero consumer lag, and ClickHouse compaction jobs "
        "completed within the scheduled maintenance window while memory pools stayed below threshold. "
    )
    n_paras = max(1, target_words // len(para.split()))
    insert_at = int(n_paras * position_frac)
    chunks = []
    for i in range(n_paras):
        chunks.append(f"[Block {i:04d}] " + para)
        if i == insert_at:
            chunks.append(f"\n[CRITICAL AUDIT RECORD] The secret verification passcode for Qwen4-Eval is: {needle_code}.\n")
    return "\n".join(chunks)


def run_prefill_suite(url: str, model: str, skip_48k: bool = False) -> dict:
    results = []
    # 1. ~1.1K cold + warm
    doc_1k = make_haystack(780, "COBALT-4829")
    m1 = [{"role": "user", "content": doc_1k + "\n\nWhat is the exact secret verification passcode? Reply with ONLY the code."}]
    p1 = call_chat(url, model, m1, max_tokens=24, effort="off", cache_prompt=True)
    ok1 = "COBALT-4829" in p1["content"].upper()
    results.append({"id": "prefill_1k_cold", "passed": ok1, **p1})

    p1w = call_chat(url, model, m1 + [
        {"role": "assistant", "content": p1["content"]},
        {"role": "user", "content": "Repeat the passcode once more."},
    ], max_tokens=24, effort="off", cache_prompt=True)
    ok1w = "COBALT-4829" in p1w["content"].upper()
    results.append({"id": "prefill_1k_warm", "passed": ok1w, **p1w})

    # 2. ~4.3K cold
    doc_4k = make_haystack(3100, "QUARTZ-7193")
    p4 = call_chat(url, model, [{"role": "user", "content": doc_4k + "\n\nWhat is the exact secret verification passcode? Reply with ONLY the code."}],
                   max_tokens=24, effort="off", cache_prompt=False)
    results.append({"id": "prefill_4k_cold", "passed": "QUARTZ-7193" in p4["content"].upper(), **p4})

    # 3. ~16K cold
    doc_16k = make_haystack(11800, "OBSIDIAN-5502")
    p16 = call_chat(url, model, [{"role": "user", "content": doc_16k + "\n\nWhat is the exact secret verification passcode? Reply with ONLY the code."}],
                    max_tokens=24, effort="off", cache_prompt=False)
    results.append({"id": "prefill_16k_cold", "passed": "OBSIDIAN-5502" in p16["content"].upper(), **p16})

    # 4. ~48K cold + warm
    if not skip_48k:
        doc_48k = make_haystack(35000, "ZEPHYR-9184")
        m48 = [{"role": "user", "content": doc_48k + "\n\nWhat is the exact secret verification passcode? Reply with ONLY the code."}]
        p48 = call_chat(url, model, m48, max_tokens=24, effort="off", cache_prompt=True)
        results.append({"id": "prefill_48k_cold", "passed": "ZEPHYR-9184" in p48["content"].upper(), **p48})

        p48w = call_chat(url, model, m48 + [
            {"role": "assistant", "content": p48["content"]},
            {"role": "user", "content": "Confirm the passcode once more."},
        ], max_tokens=24, effort="off", cache_prompt=True)
        results.append({"id": "prefill_48k_warm", "passed": "ZEPHYR-9184" in p48w["content"].upper(), **p48w})

    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']:18s} ptoks={r['prompt_tokens']:5d}  cache={r['cache_n']:5d}  "
              f"ttft={r['ttft_ms']:8.1f}ms  prefill={r['prompt_tps']:7.1f} t/s  dec={r['decode_tps']:6.1f} t/s | {r['content'].strip()[:30]}", flush=True)

    return {
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "cold_1k_tps": p1["prompt_tps"],
        "warm_1k_ttft_ms": p1w["ttft_ms"],
        "cold_4k_tps": p4["prompt_tps"],
        "cold_16k_tps": p16["prompt_tps"],
        "cold_48k_tps": results[-2]["prompt_tps"] if not skip_48k else 0.0,
        "warm_48k_ttft_ms": results[-1]["ttft_ms"] if not skip_48k else 0.0,
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-48k", action="store_true")
    ap.add_argument("--out", required=False)
    args = ap.parse_args()

    print(f"\n=== Multimodal & Cold-Prefill Eval [{args.label}] ===", flush=True)
    # Warmup
    call_chat(args.url, args.model, [{"role": "user", "content": "Say ok."}], max_tokens=8, effort="off")

    out = {"label": args.label}
    if not args.skip_vision:
        print("\n-- Multimodal Vision Suite (6 tasks) --", flush=True)
        out["vision"] = run_vision_suite(args.url, args.model)
    if not args.skip_prefill:
        print("\n-- Cold Prefill & Warm Prefix KV Cache Suite --", flush=True)
        out["prefill"] = run_prefill_suite(args.url, args.model, skip_48k=args.skip_48k)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
