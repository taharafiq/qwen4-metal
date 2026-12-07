#!/usr/bin/env python3
"""Industry-standard benchmark suite for Inkling-2-Mini apples-to-apples sanity check.

Evaluates 3 canonical public benchmarks via an OpenAI-compatible /v1/chat/completions API:
  1. GSM8K (openai/gsm8k, test split) — exact numeric match
  2. HumanEval (openai/openai_humaneval, test split) — isolated Python subprocess unit tests (pass@1)
  3. MMLU-Pro (TIGER-Lab/MMLU-Pro, test split) — 10-choice (A-J) exact answer match

Run with:
  uv run --with datasets python3 bench/standard_evals.py --url http://127.0.0.1:8002/v1 --label m4_v156
"""
import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset


def call_chat(base_url: str, model: str, messages: list[dict], max_tokens: int, effort: str) -> dict:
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
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_tok_s = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    usage: dict = {}
    timings: dict = {}
    finish = None

    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices", []):
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or rc) and first_tok_s is None:
                    first_tok_s = time.monotonic() - t0
                if c:
                    content_parts.append(c)
                if rc:
                    reason_parts.append(rc)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]

    total_s = time.monotonic() - t0
    comp_toks = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    dec_tps = timings.get("predicted_per_second") or (comp_toks / max(total_s - (first_tok_s or 0), 1e-3))
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
        "finish_reason": finish,
        "completion_tokens": comp_toks,
        "total_s": round(total_s, 3),
        "decode_tps": round(float(dec_tps), 2),
    }


def extract_gsm8k_gold(answer_str: str) -> float:
    m = re.search(r"####\s*([^\n]+)", answer_str)
    s = (m.group(1) if m else answer_str.strip()).replace(",", "").replace("$", "").strip()
    return float(s)


def extract_gsm8k_pred(text: str) -> float | None:
    patterns = [
        r"FINAL_ANSWER\s*:\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)",
        r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)",
    ]
    for pat in patterns:
        ms = re.findall(pat, text, flags=re.I)
        if ms:
            try:
                return float(ms[-1].replace(",", ""))
            except ValueError:
                pass
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            return None
    return None


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    code = max(blocks, key=len) if blocks else text
    code = code.strip("\n")
    # If model wrote full function definition, run it alongside prompt imports; else treat as body completion
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.M):
        # Include any imports/helpers from prompt before the entry_point def
        idx = prompt.find(f"def {entry_point}")
        header = prompt[:idx] if idx > 0 else ""
        return header + "\n" + code
    # Indented body completion
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        code = "\n".join("    " + ln if ln.strip() else "" for ln in lines)
    return prompt + "\n" + code


def run_humaneval_test(full_code: str, test_code: str, entry_point: str) -> tuple[bool, str]:
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        p = Path(f.name)
    try:
        proc = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=6)
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (" | ".join(err[-2:]) if err else f"rc={proc.returncode}")[:180]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        p.unlink(missing_ok=True)


def extract_choice_letter(text: str, valid_letters: str) -> str | None:
    patterns = [
        r"FINAL_ANSWER\s*:\s*\(?([A-J])\)?",
        r"(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*\(?([A-J])\)?",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
    ]
    for pat in patterns:
        ms = re.findall(pat, text, flags=re.I)
        if ms:
            ch = ms[-1].upper()
            if ch in valid_letters:
                return ch
    # Fallback: last standalone capital letter on final line
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        ms = re.findall(r"\b([A-J])\b", lines[-1])
        if ms and ms[-1] in valid_letters:
            return ms[-1]
    return None


def eval_gsm8k(args) -> dict:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = min(args.gsm8k, len(ds))
    passed = 0
    rows = []
    t_start = time.monotonic()
    for i in range(n):
        item = ds[i]
        gold = extract_gsm8k_gold(item["answer"])
        msgs = [
            {"role": "system", "content": "Solve the math problem concisely. End your response with a single line: FINAL_ANSWER: <number>"},
            {"role": "user", "content": item["question"]},
        ]
        res = call_chat(args.url, args.model, msgs, max_tokens=args.max_tokens, effort=args.effort)
        pred = extract_gsm8k_pred(res["content"])
        ok = pred is not None and math.isclose(pred, gold, rel_tol=1e-6, abs_tol=1e-6)
        passed += int(ok)
        rows.append({
            "idx": i, "passed": ok, "gold": gold, "pred": pred,
            "tokens": res["completion_tokens"], "tps": res["decode_tps"], "s": res["total_s"],
            "finish": res["finish_reason"],
        })
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  [GSM8K] {i+1:3d}/{n}  acc={passed}/{i+1} ({100*passed/(i+1):5.1f}%)  last_tps={res['decode_tps']:6.1f}", flush=True)
    wall = round(time.monotonic() - t_start, 2)
    return {
        "benchmark": "GSM8K",
        "n": n,
        "passed": passed,
        "pct": round(100.0 * passed / max(n, 1), 2),
        "mean_tps": round(statistics.mean(r["tps"] for r in rows), 2) if rows else 0.0,
        "wall_s": wall,
        "rows": rows,
    }


def eval_humaneval(args) -> dict:
    ds = load_dataset("openai/openai_humaneval", split="test")
    n = min(args.humaneval, len(ds))
    passed = 0
    rows = []
    t_start = time.monotonic()
    for i in range(n):
        item = ds[i]
        msgs = [
            {"role": "system", "content": "Complete the given Python function cleanly. Return only the complete Python code in a single ```python``` code block with no extra explanation."},
            {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{item['prompt']}```"},
        ]
        res = call_chat(args.url, args.model, msgs, max_tokens=args.max_tokens, effort=args.effort)
        full_code = extract_python_code(res["content"], item["prompt"], item["entry_point"])
        ok, detail = run_humaneval_test(full_code, item["test"], item["entry_point"])
        passed += int(ok)
        rows.append({
            "task_id": item["task_id"], "passed": ok, "detail": detail,
            "tokens": res["completion_tokens"], "tps": res["decode_tps"], "s": res["total_s"],
            "finish": res["finish_reason"],
        })
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"  [HumanEval] {i+1:3d}/{n}  pass@1={passed}/{i+1} ({100*passed/(i+1):5.1f}%)  last_tps={res['decode_tps']:6.1f}", flush=True)
    wall = round(time.monotonic() - t_start, 2)
    return {
        "benchmark": "HumanEval",
        "n": n,
        "passed": passed,
        "pct": round(100.0 * passed / max(n, 1), 2),
        "mean_tps": round(statistics.mean(r["tps"] for r in rows), 2) if rows else 0.0,
        "wall_s": wall,
        "rows": rows,
    }


def eval_mmlu_pro(args) -> dict:
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    # Deterministic evenly-strided sample across all subjects in test split
    n = min(args.mmlu_pro, len(ds))
    step = len(ds) / n
    indices = [int(i * step) for i in range(n)]
    passed = 0
    rows = []
    t_start = time.monotonic()
    letters = "ABCDEFGHIJ"
    for k, idx in enumerate(indices):
        item = ds[idx]
        opts = item["options"]
        valid = letters[:len(opts)]
        opt_lines = "\n".join(f"({letters[j]}) {opt}" for j, opt in enumerate(opts))
        gold = item["answer"].strip().upper()
        msgs = [
            {"role": "system", "content": f"Answer the multiple-choice question concisely. End your response with a single line: FINAL_ANSWER: <letter from A-{valid[-1]}>"},
            {"role": "user", "content": f"Question:\n{item['question']}\n\nOptions:\n{opt_lines}"},
        ]
        res = call_chat(args.url, args.model, msgs, max_tokens=args.max_tokens, effort=args.effort)
        pred = extract_choice_letter(res["content"], valid)
        ok = pred == gold
        passed += int(ok)
        rows.append({
            "idx": idx, "category": item.get("category", ""), "passed": ok, "gold": gold, "pred": pred,
            "tokens": res["completion_tokens"], "tps": res["decode_tps"], "s": res["total_s"],
            "finish": res["finish_reason"],
        })
        if (k + 1) % 10 == 0 or k + 1 == n:
            print(f"  [MMLU-Pro] {k+1:3d}/{n}  acc={passed}/{k+1} ({100*passed/(k+1):5.1f}%)  last_tps={res['decode_tps']:6.1f}", flush=True)
    wall = round(time.monotonic() - t_start, 2)
    return {
        "benchmark": "MMLU-Pro",
        "n": n,
        "passed": passed,
        "pct": round(100.0 * passed / max(n, 1), 2),
        "mean_tps": round(statistics.mean(r["tps"] for r in rows), 2) if rows else 0.0,
        "wall_s": wall,
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gsm8k", type=int, default=100)
    ap.add_argument("--humaneval", type=int, default=164)
    ap.add_argument("--mmlu-pro", type=int, default=100)
    ap.add_argument("--out", required=False)
    args = ap.parse_args()

    # Quick warmup
    call_chat(args.url, args.model, [{"role": "user", "content": "Hi"}], max_tokens=8, effort="none")
    print(f"=== Industry-Standard Evals [{args.label}] (effort={args.effort}) ===", flush=True)

    summary = {"label": args.label, "effort": args.effort, "benchmarks": {}}
    if args.gsm8k > 0:
        summary["benchmarks"]["gsm8k"] = eval_gsm8k(args)
    if args.humaneval > 0:
        summary["benchmarks"]["humaneval"] = eval_humaneval(args)
    if args.mmlu_pro > 0:
        summary["benchmarks"]["mmlu_pro"] = eval_mmlu_pro(args)

    print(f"\n--- SUMMARY [{args.label}] ---")
    for k, b in summary["benchmarks"].items():
        print(f"  {b['benchmark']:10s}: {b['passed']:3d}/{b['n']:3d} ({b['pct']:5.1f}%) | mean_tps={b['mean_tps']:6.1f} | wall={b['wall_s']:6.1f}s")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
