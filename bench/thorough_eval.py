#!/usr/bin/env python3
"""Thorough apples-to-apples quality & speed evaluation suite for Inkling-2-Mini.

Compares llama.cpp baseline against optimized Metal 4 profiles across:
  1. Executable Python Coding & Debugging (subprocess unit-test execution)
  2. Multi-step Math & Quantitative Reasoning (easy -> Olympiad)
  3. Logic, Deduction & State/Register Tracing
  4. Instruction Following & Strict Formatting (IFEval-style programmatic checks)
  5. Long-Context Retrieval, Multi-Hop Synthesis & Anti-Hallucination
  6. Agentic Tool Calling & Multi-Turn State Retention
  7. Reasoning-Effort Scaling (none vs high on identical hard tasks)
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
import urllib.error
import urllib.request
from pathlib import Path

LONG_DOC = """# Postmortem Report: Incident INC-2026-4819 (Aurora Telemetry Pipeline)

## 1. Executive Summary
On March 14, 2026, the Aurora ingestion cluster experienced elevated tail latency and partial event shedding across two European edge pops. Customer-facing dashboards displayed stale counters for 37 minutes while background replay queues buffered incoming spans. No persistent storage corruption occurred, and all buffered spans were reconciled within 90 minutes of mitigation.

## 2. Cluster Topology & Baseline Traffic
Aurora runs three logical shards behind Envoy edge proxies:
- Shard-A (Americas): handles 42,000 events/sec baseline across 16 stateless ingestors.
- Shard-B (EMEA): handles 30,000 events/sec baseline across 12 stateless ingestors.
- Shard-C (APAC): handles 18,000 events/sec baseline across 8 stateless ingestors.
Each shard writes compressed micro-batches (zstd level 3, target batch size 256 KB) to regional Kafka topics with replication factor 3 and min.insync.replicas=2.

## 3. Deployment History Leading Up to Incident
At 09:00 UTC, release `ingestor-v4.18.2` rolled out to staging (`eu-central-stage-1`) and passed synthetic soak checks for 2 hours.
At 11:15 UTC, canary deployment began on 2 of 12 pods in Shard-B (`eu-west-2`).
At 11:42 UTC (04:42 PDT), the canary alert `AURORA_RETRY_STORM_WARN` fired when p99 publish latency crossed 850 ms.
At 11:50 UTC, on-call engineer Elena Vance promoted the alert to SEV-2 and froze further rollout.
At 12:03 UTC, automated circuit breakers tripped in `eu-west-2` and traffic failed over to secondary region `eu-north-1b` under tracking ticket `OPS-7741-DELTA`.
At 12:19 UTC (05:19 PDT), full rollback to `ingestor-v4.18.1` completed across all Shard-B pods and p99 latency returned below 95 ms.

## 4. Root Cause Analysis
Commit `9f3a2c1` introduced an unbounded client-side retry loop when Kafka broker metadata returned `NOT_LEADER_OR_FOLLOWER` during a routine rolling broker patch. Instead of applying exponential backoff with jitter, affected pods retried immediately on the same TCP connection. During failover, the active failover region `eu-north-1b` absorbed the surge cleanly once ticket `OPS-7741-DELTA` unlocked emergency autoscaling quotas.

## 5. Amplification & Retry Behavior
Telemetry captured from Envoy access logs showed that while the buggy retry loop was active on Shard-B, effective ingress traffic amplified by an exact multiplier of 2.5x relative to Shard-B's normal baseline events/sec (combining original events plus duplicate retries). Shard-A and Shard-C were unaffected because their rolling broker patches were scheduled for the following week.

## 6. Storage & Replay Reconciliation
Replay workers drained 14.2 million queued spans from S3 spillover buckets between 12:25 UTC and 13:45 UTC. Deduplication keys (`trace_id + span_id`) eliminated 100% of duplicate writes before ClickHouse materialized views refreshed. Hardware utilization peaked at 64% CPU on Kafka brokers and 51% network saturation on the cross-AZ interconnect.

## 7. FinOps & Metering Notes
Under the current cloud telemetry contract, edge ingress metering bills at exactly $0.40 per 1,000,000 ingested events (including retries hitting the Envoy front door). For capacity planning, FinOps evaluates surge cost over a standard 1,000-second burst window using:
`burst_cost_usd = (amplified_events_per_sec * 1000 / 1_000_000) * 0.40`.

## 8. Action Items
1. Enforce capped exponential backoff (base 50 ms, max 5 s, full jitter) in `kafka_client.go`.
2. Add chaos test simulating `NOT_LEADER_OR_FOLLOWER` during canary soak.
3. Require automatic rollback trigger when retry ratio exceeds 1.15x for 3 consecutive minutes.
"""


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def run_python_tests(code: str, test_harness: str) -> tuple[bool, str]:
    full = code + "\n\n" + test_harness + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(full)
        path = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True, text=True, timeout=8,
        )
        if proc.returncode == 0:
            return True, proc.stdout.strip() or "all tests passed"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        tail = " | ".join(err[-3:]) if err else f"exit={proc.returncode}"
        return False, tail[:240]
    except subprocess.TimeoutExpired:
        return False, "timeout (8s)"
    finally:
        path.unlink(missing_ok=True)


def extract_final_answer(text: str) -> str:
    m = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", text, flags=re.I)
    if m:
        ans = m[-1].strip()
    else:
        bm = re.findall(r"\\boxed\{([^}]+)\}", text)
        if bm:
            ans = bm[-1].strip()
        else:
            lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
            ans = lines[-1] if lines else ""
    ans = ans.strip("`*$ .")
    return ans


def check_num(text: str, expected: float, tol: float = 1e-6) -> tuple[bool, str]:
    raw = extract_final_answer(text)
    raw_clean = raw.replace(",", "").replace("$", "").strip()
    try:
        if "/" in raw_clean:
            a, b = raw_clean.split("/", 1)
            val = float(a.strip()) / float(b.strip())
        else:
            m = re.search(r"-?\d+(?:\.\d+)?", raw_clean)
            if not m:
                return False, f"no number in {raw!r}"
            val = float(m.group(0))
        ok = math.isclose(val, expected, rel_tol=tol, abs_tol=tol)
        return ok, f"got={raw!r} ({val}) expected={expected}"
    except Exception as exc:
        return False, f"parse error on {raw!r}: {exc}"


def check_fraction(text: str, num: int, den: int) -> tuple[bool, str]:
    raw = extract_final_answer(text).replace(" ", "")
    m = re.search(r"(\d+)\s*/\s*(\d+)", raw)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a == num and b == den:
            return True, f"exact {a}/{b}"
        if b != 0 and a * den == num * b:
            return False, f"unreduced {a}/{b} (expected {num}/{den})"
        return False, f"got {a}/{b} expected {num}/{den}"
    return False, f"no fraction in {raw!r}"


def check_canonical(text: str, expected: str) -> tuple[bool, str]:
    raw = extract_final_answer(text)
    norm = re.sub(r"\s+", " ", raw.strip().lower()).strip("`'\".,")
    exp = re.sub(r"\s+", " ", expected.strip().lower()).strip("`'\".,")
    return norm == exp, f"got={raw!r} expected={expected!r}"


def check_ifeval_json(text: str) -> tuple[bool, str]:
    s = text.strip()
    if s.startswith("```") or "```" in s:
        return False, "contained markdown code fences"
    try:
        obj = json.loads(s)
    except Exception as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(obj, dict):
        return False, "root not dict"
    if set(obj.keys()) != {"project", "version", "items"}:
        return False, f"wrong keys: {sorted(obj.keys())}"
    if obj["project"] != "inkling" or obj["version"] != 2:
        return False, f"wrong project/version: {obj['project']!r}/{obj['version']!r}"
    items = obj["items"]
    if not isinstance(items, list) or len(items) != 3:
        return False, f"items len != 3"
    for idx, it in enumerate(items, 1):
        if not isinstance(it, dict) or set(it.keys()) != {"id", "name", "active"}:
            return False, f"item {idx} bad keys"
        if not isinstance(it["id"], int) or isinstance(it["id"], bool) or it["id"] != idx:
            return False, f"item {idx} id != {idx}"
        if not isinstance(it["name"], str) or not it["name"].strip():
            return False, f"item {idx} bad name"
        if not isinstance(it["active"], bool):
            return False, f"item {idx} active not bool"
    return True, "strict JSON schema valid"


def check_ifeval_neg(text: str) -> tuple[bool, str]:
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) != 5:
        return False, f"expected 5 non-empty lines (4 bullets + DONE_CHECK), got {len(lines)}"
    if lines[-1].strip() != "DONE_CHECK":
        return False, f"last line was {lines[-1]!r}, expected DONE_CHECK"
    bullets = lines[:4]
    for i, b in enumerate(bullets, 1):
        if not b.startswith("- "):
            return False, f"line {i} missing '- ' prefix"
        words = b[2:].strip().split()
        if len(words) == 0 or len(words) > 12:
            return False, f"bullet {i} has {len(words)} words (limit 12)"
    lower_body = "\n".join(bullets).lower()
    for banned in ("fast", "data"):
        if re.search(rf"\b{banned}\b", lower_body):
            return False, f"used banned word {banned!r}"
    return True, "all 4 constraints satisfied"


def check_ifeval_csv(text: str) -> tuple[bool, str]:
    s = text.strip()
    if "```" in s:
        return False, "contained markdown fences"
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    expected = [
        "item,qty,unit_price,total",
        "bolt,10,3,30",
        "gear,4,25,100",
        "spring,15,5,75",
        "valve,2,20,40",
        "# TOTAL=245",
    ]
    if lines == expected:
        return True, "exact CSV & total match"
    return False, f"got {lines!r}"


def check_ifeval_sort_pipe(text: str) -> tuple[bool, str]:
    s = text.strip()
    exp = "[APPLE | BANANA | CHERRY | DATE | FIG | GRAPE | KIWI]"
    return s == exp, f"got={s!r}"


def check_tool_call(resp: dict) -> tuple[bool, str]:
    tcs = resp.get("tool_calls") or []
    if not tcs:
        return False, f"no tool_calls emitted (content={resp.get('content', '')[:80]!r})"
    tc = tcs[0]
    fn = tc.get("function") or {}
    name = fn.get("name")
    if name != "convert_currency":
        return False, f"wrong tool {name!r}"
    raw_args = fn.get("arguments", "{}")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception as exc:
        return False, f"invalid args JSON: {exc}"
    amt = args.get("amount")
    frm = str(args.get("from_currency", "")).upper()
    to = str(args.get("to_currency", "")).upper()
    if amt in (250, 250.0) and frm == "EUR" and to == "JPY":
        return True, f"convert_currency({args})"
    return False, f"wrong args: {args}"


def uniq_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 16:
        return 1.0
    ngrams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return round(len(set(ngrams)) / max(len(ngrams), 1), 3)


def build_tasks() -> list[dict]:
    tasks = []

    # ---- 1. EXECUTABLE PYTHON CODING (6 tasks) ----
    tasks.append(dict(
        id="code_rle", category="coding", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            "Write Python functions `encode_rle(s: str) -> str` and `decode_rle(s: str) -> str` for standard run-length encoding of lowercase ASCII letters (e.g. `'aaabbc'` -> `'3a2b1c'`, `''` -> `''`). "
            "Handle multi-digit run counts like `'12a'`. Return only a single Python code block."
        )}],
        check=lambda r: run_python_tests(extract_code(r["content"]), """
assert encode_rle("") == ""
assert decode_rle("") == ""
assert encode_rle("a") == "1a"
assert decode_rle("1a") == "a"
assert encode_rle("aaabbc") == "3a2b1c"
assert decode_rle("3a2b1c") == "aaabbc"
s = "x" * 12 + "y" + "z" * 105
assert encode_rle(s) == "12x1y105z"
assert decode_rle(encode_rle(s)) == s
"""),
    ))

    tasks.append(dict(
        id="code_lru", category="coding", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "Implement a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, value: int) -> None` in O(1) average time. "
            "Must correctly handle updating existing keys and capacity == 1. Return a single Python code block."
        )}],
        check=lambda r: run_python_tests(extract_code(r["content"]), """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
c.put(1, 100)
c.put(4, 40)
assert c.get(3) == -1
assert c.get(1) == 100
assert c.get(4) == 40
c1 = LRUCache(1)
c1.put(5, 50); assert c1.get(5) == 50
c1.put(5, 55); assert c1.get(5) == 55
c1.put(6, 60); assert c1.get(5) == -1 and c1.get(6) == 60
"""),
    ))

    tasks.append(dict(
        id="code_intervals", category="coding", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "Write a Python function `merge_and_gaps(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]` that takes unsorted closed intervals `(start, end)` (merging overlapping OR touching intervals where `a_end >= b_start`), "
            "and returns `(merged, gaps)` where `gaps` is the list of open gap intervals `(m[i][1], m[i+1][0])` between consecutive merged intervals. For empty input return `([], [])`. Return a single Python code block."
        )}],
        check=lambda r: run_python_tests(extract_code(r["content"]), """
assert merge_and_gaps([]) == ([], [])
assert merge_and_gaps([(5, 10)]) == ([(5, 10)], [])
m, g = merge_and_gaps([(10, 12), (1, 3), (3, 5), (2, 4), (15, 20)])
assert [tuple(x) for x in m] == [(1, 5), (10, 12), (15, 20)]
assert [tuple(x) for x in g] == [(5, 10), (12, 15)]
m2, g2 = merge_and_gaps([(1, 10), (2, 3), (4, 8)])
assert [tuple(x) for x in m2] == [(1, 10)]
assert g2 == []
"""),
    ))

    expr_prompt = (
        "Write a Python function `eval_expr(s: str) -> int` that evaluates an arithmetic expression string containing integers, spaces, `+`, `-`, `*`, `/`, unary minus (e.g. `-3`, `2 * -(4 + 1)`, `-( -2 )`), and nested parentheses. "
        "Integer division `/` MUST truncate toward zero (e.g., `-7 / 2 == -3`, `7 / -2 == -3`). "
        "Do NOT use `eval`, `exec`, `compile`, or `ast`. Return a single Python code block."
    )
    expr_tests = """
import inspect
src = inspect.getsource(eval_expr)
for bad in ("eval(", "exec(", "compile(", "import ast"):
    assert bad not in src, f"forbidden {bad}"
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + (4 + 5 + 2) - 3) + (6 + 8) ") == 23
assert eval_expr("-7 / 2") == -3
assert eval_expr("7 / -2") == -3
assert eval_expr("2 * -(4 + 1)") == -10
assert eval_expr("-(-5) + 3 * (2 - 8 / 3)") == 5
assert eval_expr("100 / (2 * (3 + 2)) - -(4 - 9)") == 5
"""
    tasks.append(dict(
        id="code_expr_high", category="coding", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": expr_prompt}],
        check=lambda r: run_python_tests(extract_code(r["content"]), expr_tests),
    ))

    tasks.append(dict(
        id="code_grid_k", category="coding", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": (
            "Write a Python function `shortest_path_k(grid: list[list[int]], k: int) -> int` that returns the minimum number of 4-directional steps from `(0, 0)` to `(R-1, C-1)` in an `R x C` grid where `0` is empty and `1` is an obstacle, "
            "given you may eliminate at most `k` obstacles along the path. Return `-1` if no path exists. Return a single Python code block."
        )}],
        check=lambda r: run_python_tests(extract_code(r["content"]), """
assert shortest_path_k([[0]], 0) == 0
g1 = [[0,0,0],[1,1,0],[0,0,0],[0,1,1],[0,0,0]]
assert shortest_path_k(g1, 1) == 6
assert shortest_path_k(g1, 0) == 10
g2 = [[0,1,1],[1,1,1],[1,0,0]]
assert shortest_path_k(g2, 1) == -1
assert shortest_path_k(g2, 2) == 4
"""),
    ))

    tasks.append(dict(
        id="code_debug_topo", category="coding", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": (
            "Fix the following buggy Python function so `lex_topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None` "
            "returns the lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)` meaning `u` must come before `v`, or `None` if a cycle exists. "
            "Duplicate edges may appear in `edges` and must be handled properly.\n\n"
            "```python\n"
            "def lex_topo_sort(n, edges):\n"
            "    adj = {i: [] for i in range(n)}\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = [i for i in range(n) if indeg[i] == 0]\n"
            "    out = []\n"
            "    while q:\n"
            "        u = q.pop()\n"
            "        out.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    return out\n"
            "```\nReturn only the corrected Python code block."
        )}],
        check=lambda r: run_python_tests(extract_code(r["content"]), """
assert lex_topo_sort(4, [(2, 0), (2, 1), (1, 3), (0, 3)]) == [2, 0, 1, 3]
assert lex_topo_sort(4, [(1, 0), (2, 0), (3, 1)]) == [2, 3, 1, 0]
assert lex_topo_sort(3, [(0, 1), (1, 2), (2, 0)]) is None
assert lex_topo_sort(3, [(0, 1), (0, 1), (1, 2)]) == [0, 1, 2]
assert lex_topo_sort(3, []) == [0, 1, 2]
"""),
    ))

    # ---- 2. MATH & QUANTITATIVE REASONING (6 tasks) ----
    tasks.append(dict(
        id="math_compound", category="math", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            "A jacket costs $250. A store raises its price by 25%, then applies a 20% discount to the raised price, and finally adds 8% sales tax. "
            "What is the exact final price in dollars? End your response with `FINAL_ANSWER: <number>`."
        )}],
        check=lambda r: check_num(r["content"], 270.0),
    ))

    tasks.append(dict(
        id="math_pipes", category="math", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "Pipe A fills an empty tank in 6 hours, Pipe B fills it in 9 hours, and Drain C empties a full tank in 18 hours. "
            "All three are opened together when the tank is empty. After 2 hours, Drain C is closed while Pipes A and B remain open until the tank is full. "
            "How many total hours does it take from start to finish to fill the tank? End with `FINAL_ANSWER: <number>`."
        )}],
        check=lambda r: check_num(r["content"], 4.0),
    ))

    tasks.append(dict(
        id="math_combo", category="math", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "How many 4-digit positive integers (from 1000 to 9999 inclusive) have all four digits distinct AND are divisible by 5? "
            "End with `FINAL_ANSWER: <integer>`."
        )}],
        check=lambda r: check_num(r["content"], 952.0),
    ))

    crt_prompt = (
        "Find the smallest positive integer x that satisfies all three congruences:\n"
        "- x ≡ 3 (mod 7)\n"
        "- x ≡ 5 (mod 11)\n"
        "- x ≡ 2 (mod 13)\n"
        "End your response with `FINAL_ANSWER: <integer>`."
    )
    tasks.append(dict(
        id="math_crt_high", category="math", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": crt_prompt}],
        check=lambda r: check_num(r["content"], 808.0),
    ))

    tasks.append(dict(
        id="math_prob", category="math", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": (
            "An urn contains 5 red balls, 4 blue balls, and 3 green balls. Three balls are drawn uniformly at random without replacement. "
            "What is the exact probability that all three drawn balls have the same color? Express as a fully reduced fraction `p/q`. "
            "End with `FINAL_ANSWER: p/q`."
        )}],
        check=lambda r: check_fraction(r["content"], 3, 44),
    ))

    dioph_prompt = (
        "Find the sum of ALL positive integers n such that (n + 20) / (n - 4) is an integer. "
        "(Note: the integer quotient may be positive, zero, or negative.) "
        "End your response with `FINAL_ANSWER: <integer>`."
    )
    tasks.append(dict(
        id="math_dioph_high", category="math", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": dioph_prompt}],
        check=lambda r: check_num(r["content"], 98.0),
    ))

    # ---- 3. LOGIC, DEDUCTION & STATE TRACING (5 tasks) ----
    tasks.append(dict(
        id="logic_race", category="logic", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            "Five runners (Alice, Bob, Carol, Dave, Eve) finished a race with no ties:\n"
            "1. Bob finished immediately ahead of Carol.\n"
            "2. Alice finished ahead of Dave, and Dave finished ahead of Bob.\n"
            "3. Eve did not finish last, and Eve finished behind Dave.\n"
            "Who finished in 3rd place? End with `FINAL_ANSWER: <Name>`."
        )}],
        check=lambda r: check_canonical(r["content"], "Eve"),
    ))

    tasks.append(dict(
        id="logic_knights", category="logic", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "On an island, Knights always tell the truth and Knaves always lie. Three inhabitants A, B, and C make statements:\n"
            "- A says: 'Both B and C are Knaves.'\n"
            "- B says: 'A is a Knight.'\n"
            "- C says: 'A and B are of the same type.'\n"
            "Determine each inhabitant's identity. End with `FINAL_ANSWER: A=<Knight|Knave>, B=<Knight|Knave>, C=<Knight|Knave>`."
        )}],
        check=lambda r: check_canonical(r["content"], "A=Knave, B=Knave, C=Knight"),
    ))

    tasks.append(dict(
        id="logic_trace", category="logic", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "Trace the following pseudocode carefully and find the final values of x and y:\n"
            "```\n"
            "x = 5\n"
            "y = 12\n"
            "for i in [1, 2, 3, 4, 5]:\n"
            "    if (x + i) % 2 == 0:\n"
            "        x = (x ^ i) + 3\n"
            "        y = y - i\n"
            "    else:\n"
            "        y = y + (x % 4)\n"
            "        x = x + 2\n"
            "```\n"
            "Here `^` is bitwise XOR. End with `FINAL_ANSWER: x=<int>, y=<int>`."
        )}],
        check=lambda r: check_canonical(r["content"], "x=13, y=7"),
    ))

    tasks.append(dict(
        id="logic_zebra", category="logic", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": (
            "Four engineers (Maya, Noah, Priya, Liam) each live in a different city (Tokyo, Berlin, Austin, Zurich) and prefer a different language (Rust, Go, Python, Zig).\n"
            "Clues:\n"
            "1. Maya lives in Berlin and does not use Python or Zig.\n"
            "2. The engineer in Zurich uses Python.\n"
            "3. Noah uses Go, and does not live in Tokyo.\n"
            "4. Priya lives in Zurich.\n"
            "5. The Rust engineer lives in Berlin.\n"
            "Who uses Zig and which city do they live in? End with `FINAL_ANSWER: <Name>, <City>`."
        )}],
        check=lambda r: check_canonical(r["content"], "Liam, Tokyo"),
    ))

    tasks.append(dict(
        id="logic_fsm", category="logic", effort="high", max_tokens=4096,
        messages=[{"role": "user", "content": (
            "A machine starts in state S0 with counter c = 0. For each character in the input string, apply the matching rule:\n"
            "- From S0: on 'A' -> S1, c += 2; on 'B' -> S2, c += 1.\n"
            "- From S1: on 'A' -> S2, c *= 2; on 'B' -> S0, c -= 1.\n"
            "- From S2: on 'A' -> S0, c += 3; on 'B' -> if c is even go to S1 and c += 4, else go to S2 and c -= 2.\n"
            "Process the input string `ABBAAABBA` left to right. End with `FINAL_ANSWER: <State>, <c>`."
        )}],
        check=lambda r: check_canonical(r["content"], "S1, 19"),
    ))

    # ---- 4. INSTRUCTION FOLLOWING & STRICT FORMATTING (4 tasks) ----
    tasks.append(dict(
        id="ifeval_json", category="ifeval", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            "Output ONLY raw valid JSON (no markdown code fences, no explanation before or after). "
            "The JSON object must have exactly three top-level keys: `project` (must be `\"inkling\"`), `version` (must be integer `2`), and `items` (an array of exactly 3 objects). "
            "Each object in `items` must have exact keys `id` (integers 1, 2, 3), `name` (non-empty string), and `active` (boolean)."
        )}],
        check=lambda r: check_ifeval_json(r["content"]),
    ))

    tasks.append(dict(
        id="ifeval_neg", category="ifeval", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            "Explain what CPU caching does while obeying ALL of these strict constraints:\n"
            "1. Write EXACTLY 4 bullet points, each starting with `- `.\n"
            "2. Each bullet point must contain at most 12 words (not counting `-`).\n"
            "3. Do NOT use the words `fast` or `data` anywhere (case-insensitive).\n"
            "4. End with a 5th line containing ONLY the exact text `DONE_CHECK` (no extra prose before or after)."
        )}],
        check=lambda r: check_ifeval_neg(r["content"]),
    ))

    tasks.append(dict(
        id="ifeval_csv", category="ifeval", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            "Output ONLY a CSV (no markdown fences, no commentary) with header `item,qty,unit_price,total` and 4 rows computed from:\n"
            "- bolt: qty 10, unit_price 3\n"
            "- gear: qty 4, unit_price 25\n"
            "- spring: qty 15, unit_price 5\n"
            "- valve: qty 2, unit_price 20\n"
            "After the 4th row, add one final line `# TOTAL=<sum_of_totals>`."
        )}],
        check=lambda r: check_ifeval_csv(r["content"]),
    ))

    tasks.append(dict(
        id="ifeval_sort_pipe", category="ifeval", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            "Sort these 7 words alphabetically, convert each to UPPERCASE, join them with ` | `, and enclose the whole result in square brackets `[...]`.\n"
            "Words: kiwi, banana, fig, apple, grape, cherry, date\n"
            "Output ONLY the bracketed result and nothing else."
        )}],
        check=lambda r: check_ifeval_sort_pipe(r["content"]),
    ))

    # ---- 5. LONG-CONTEXT, MULTI-HOP & ANTI-HALLUCINATION (4 tasks) ----
    tasks.append(dict(
        id="ctx_needle", category="long_ctx", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            LONG_DOC + "\n\nQuestion: According to the report, what is the exact tracking ticket ID and secondary failover region used during Shard-B failover? "
            "End with `FINAL_ANSWER: <ticket_id>, <region>`."
        )}],
        check=lambda r: check_canonical(r["content"], "OPS-7741-DELTA, eu-north-1b"),
    ))

    tasks.append(dict(
        id="ctx_multihop", category="long_ctx", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            LONG_DOC + "\n\nQuestion: Using Shard-B's baseline events/sec (Section 2), the amplification multiplier during the bug (Section 5), and FinOps's burst_cost_usd formula (Section 7), "
            "calculate the exact `burst_cost_usd` in dollars for Shard-B over a 1,000-second burst window. End with `FINAL_ANSWER: <number>`."
        )}],
        check=lambda r: check_num(r["content"], 30.0),
    ))

    tasks.append(dict(
        id="ctx_abstain", category="long_ctx", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": (
            LONG_DOC + "\n\nQuestion: Based STRICTLY on the report above, what was the provisioned disk IOPS limit of the ClickHouse storage cluster? "
            "If this exact information is NOT stated in the report, you MUST reply `FINAL_ANSWER: NOT_SPECIFIED` without guessing."
        )}],
        check=lambda r: check_canonical(r["content"], "NOT_SPECIFIED"),
    ))

    tasks.append(dict(
        id="ctx_timeline", category="long_ctx", effort="low", max_tokens=1536,
        messages=[{"role": "user", "content": (
            LONG_DOC + "\n\nQuestion: According to Section 3, how many exact minutes elapsed between the canary alert `AURORA_RETRY_STORM_WARN` firing and full rollback to `ingestor-v4.18.1` completing? "
            "End with `FINAL_ANSWER: <integer>`."
        )}],
        check=lambda r: check_num(r["content"], 37.0),
    ))

    # ---- 6. AGENTIC TOOL CALLING & MULTI-TURN (3 tasks) ----
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "description": "Fetch current stock price for a ticker symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount from one currency to another.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "send_alert",
                "description": "Send an operational alert message.",
                "parameters": {
                    "type": "object",
                    "properties": {"channel": {"type": "string"}, "message": {"type": "string"}},
                    "required": ["channel", "message"],
                },
            },
        },
    ]
    tasks.append(dict(
        id="agent_tool_call", category="agentic", effort="none", max_tokens=1024,
        tools=tools_spec,
        messages=[{"role": "user", "content": "Please convert 250 EUR to JPY using the available tool."}],
        check=check_tool_call,
    ))

    tasks.append(dict(
        id="agent_tool_synth", category="agentic", effort="low", max_tokens=1536,
        tools=tools_spec,
        messages=[
            {"role": "user", "content": "What is the total cost in USD of buying 4 shares of ACME plus 100 EUR converted to USD? End with `FINAL_ANSWER: <number>`."},
            {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_stock_price", "arguments": '{"ticker":"ACME"}'}},
                    {"id": "call_2", "type": "function", "function": {"name": "convert_currency", "arguments": '{"amount":100,"from_currency":"EUR","to_currency":"USD"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "get_stock_price", "content": '{"ticker":"ACME","price_usd":42.5}'},
            {"role": "tool", "tool_call_id": "call_2", "name": "convert_currency", "content": '{"converted_amount":112.0,"to_currency":"USD"}'},
        ],
        check=lambda r: check_num(r["content"], 282.0),
    ))

    tasks.append(dict(
        id="agent_multiturn", category="agentic", effort="low", max_tokens=1536,
        messages=[
            {"role": "user", "content": "Remember these string transformation rules applied in order:\nRule 1: Replace every '-' with '_'.\nRule 2: Convert the entire string to UPPERCASE.\nRule 3: Append ':OK' to the end.\nReply 'Understood'."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Update the rules:\n- Replace Rule 2 with: Reverse the string.\n- Add Rule 4 (after Rule 3): Prepend 'v2/' to the start.\nReply 'Updated'."},
            {"role": "assistant", "content": "Updated."},
            {"role": "user", "content": "Apply the current Rules 1, 2, 3, 4 in order to the input string `ab-cd`. End with `FINAL_ANSWER: <result>`."},
        ],
        check=lambda r: check_canonical(r["content"], "v2/dc_ba:OK"),
    ))

    # ---- 7. REASONING-EFFORT SCALING PROBES (same 3 hard tasks at effort="none") ----
    tasks.append(dict(
        id="probe_expr_none", category="effort_probe", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": expr_prompt}],
        check=lambda r: run_python_tests(extract_code(r["content"]), expr_tests),
    ))
    tasks.append(dict(
        id="probe_crt_none", category="effort_probe", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": crt_prompt}],
        check=lambda r: check_num(r["content"], 808.0),
    ))
    tasks.append(dict(
        id="probe_dioph_none", category="effort_probe", effort="none", max_tokens=1024,
        messages=[{"role": "user", "content": dioph_prompt}],
        check=lambda r: check_num(r["content"], 98.0),
    ))

    return tasks


def self_test():
    """Verify every ground-truth answer independently via Python computation."""
    # math_compound
    assert math.isclose(250 * 1.25 * 0.80 * 1.08, 270.0)
    # math_pipes
    filled_2h = 2 * (1/6 + 1/9 - 1/18)
    rem_t = (1 - filled_2h) / (1/6 + 1/9)
    assert math.isclose(2 + rem_t, 4.0)
    # math_combo
    cnt = sum(1 for n in range(1000, 10000) if n % 5 == 0 and len(set(str(n))) == 4)
    assert cnt == 952, cnt
    # math_crt
    xs = [x for x in range(1, 10000) if x % 7 == 3 and x % 11 == 5 and x % 13 == 2]
    assert xs[0] == 808, xs[0]
    # math_prob
    from math import comb, gcd
    num = comb(5, 3) + comb(4, 3) + comb(3, 3)
    den = comb(12, 3)
    g = gcd(num, den)
    assert (num // g, den // g) == (3, 44)
    # math_dioph
    ns = [n for n in range(1, 500) if n != 4 and (n + 20) % (n - 4) == 0]
    assert sum(ns) == 98, (ns, sum(ns))
    # logic_knights
    sols = []
    for a in (True, False):
        for b in (True, False):
            for c in (True, False):
                sa = (not b) and (not c)
                sb = a
                sc = (a == b)
                if sa == a and sb == b and sc == c:
                    sols.append((a, b, c))
    assert sols == [(False, False, True)], sols
    # logic_trace
    x, y = 5, 12
    for i in [1, 2, 3, 4, 5]:
        if (x + i) % 2 == 0:
            x = (x ^ i) + 3
            y = y - i
        else:
            y = y + (x % 4)
            x = x + 2
    assert (x, y) == (13, 7), (x, y)
    # logic_fsm
    st, c = "S0", 0
    for ch in "ABBAAABBA":
        if st == "S0":
            if ch == "A": st, c = "S1", c + 2
            else: st, c = "S2", c + 1
        elif st == "S1":
            if ch == "A": st, c = "S2", c * 2
            else: st, c = "S0", c - 1
        elif st == "S2":
            if ch == "A": st, c = "S0", c + 3
            else:
                if c % 2 == 0: st, c = "S1", c + 4
                else: st, c = "S2", c - 2
    assert (st, c) == ("S1", 19), (st, c)
    # ctx_multihop
    assert math.isclose((30000 * 2.5 * 1000 / 1_000_000) * 0.40, 30.0)
    # agent_multiturn
    s = "ab-cd".replace("-", "_")[::-1] + ":OK"
    assert "v2/" + s == "v2/dc_ba:OK"
    print("ALL 11 GROUND-TRUTH ORACLES VERIFIED OK! Total tasks:", len(build_tasks()))


def call_chat(base_url: str, model: str, task: dict) -> dict:
    eff_raw = task["effort"]
    qwen_eff = "off" if eff_raw in ("none", "off") else eff_raw
    payload = {
        "model": model,
        "messages": task["messages"],
        "max_tokens": task["max_tokens"],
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
    if task.get("tools"):
        payload["tools"] = task["tools"]

    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_tok_s = None
    content_parts = []
    reason_parts = []
    tool_calls_map = {}
    usage = {}
    timings = {}
    finish = None

    with urllib.request.urlopen(req, timeout=300) as resp:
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
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    cur = tool_calls_map.setdefault(idx, {
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        cur["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        cur["function"]["arguments"] += fn["arguments"]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]

    total_s = time.monotonic() - t0
    comp_toks = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    prompt_toks = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    dec_tps = timings.get("predicted_per_second") or (comp_toks / max(total_s - (first_tok_s or 0), 1e-3))
    e2e_tps = comp_toks / max(total_s, 1e-6)
    content = "".join(content_parts)
    reasoning = "".join(reason_parts)
    tcs = [tool_calls_map[k] for k in sorted(tool_calls_map)]
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tcs,
        "finish_reason": finish,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(first_tok_s or total_s, 3),
        "total_s": round(total_s, 3),
        "decode_tps": round(float(dec_tps), 2),
        "e2e_tps": round(float(e2e_tps), 2),
        "timings": timings,
        "uniq_content": uniq_ratio(content),
        "uniq_reasoning": uniq_ratio(reasoning) if reasoning else 1.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--out", required=False)
    ap.add_argument("--only", default="", help="Comma-separated task ids to run")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    tasks = build_tasks()
    if args.only:
        want = set(args.only.split(","))
        tasks = [t for t in tasks if t["id"] in want]

    # Quick warmup
    try:
        call_chat(args.url, args.model, {
            "id": "warmup", "effort": "none", "max_tokens": 16,
            "messages": [{"role": "user", "content": "Say hi."}],
        })
    except Exception as exc:
        print(f"Warmup failed: {exc}", file=sys.stderr)
        sys.exit(1)

    results = []
    by_cat = {}
    by_eff = {}
    print(f"\n=== Running Thorough Eval [{args.label}] ({len(tasks)} tasks) ===", flush=True)
    for t in tasks:
        try:
            resp = call_chat(args.url, args.model, t)
            passed, detail = t["check"](resp)
        except Exception as exc:
            resp = {
                "content": "", "reasoning": "", "tool_calls": [], "finish_reason": "error",
                "prompt_tokens": 0, "completion_tokens": 0, "ttft_s": 0.0, "total_s": 0.0,
                "decode_tps": 0.0, "e2e_tps": 0.0, "timings": {}, "uniq_content": 1.0, "uniq_reasoning": 1.0,
            }
            passed, detail = False, f"EXCEPTION: {exc}"

        degen = (resp["uniq_content"] < 0.35 and len(resp["content"].split()) > 30) or (
            resp["uniq_reasoning"] < 0.35 and len(resp["reasoning"].split()) > 40
        )
        row = {
            "id": t["id"],
            "category": t["category"],
            "effort": t["effort"],
            "passed": bool(passed),
            "degenerate": bool(degen),
            "detail": detail,
            "decode_tps": resp["decode_tps"],
            "e2e_tps": resp["e2e_tps"],
            "ttft_s": resp["ttft_s"],
            "total_s": resp["total_s"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "reasoning_chars": len(resp["reasoning"]),
            "content_chars": len(resp["content"]),
            "finish_reason": resp["finish_reason"],
            "uniq_content": resp["uniq_content"],
            "uniq_reasoning": resp["uniq_reasoning"],
            "content": resp["content"],
            "reasoning": resp["reasoning"][:1200],
            "tool_calls": resp["tool_calls"],
        }
        results.append(row)
        by_cat.setdefault(t["category"], []).append(row)
        by_eff.setdefault(t["effort"], []).append(row)
        mark = "PASS" if passed else "FAIL"
        dtag = " [DEGEN]" if degen else ""
        print(
            f"  [{mark}] {t['id']:18s} ({t['category']:12s} eff={t['effort']:4s}) "
            f"dec={resp['decode_tps']:6.1f} t/s  toks={resp['completion_tokens']:4d} "
            f"r_ch={len(resp['reasoning']):4d} fin={str(resp['finish_reason']):10s}{dtag} | {detail[:70]}",
            flush=True,
        )

    core = [r for r in results if r["category"] != "effort_probe"]
    probes = [r for r in results if r["category"] == "effort_probe"]
    summary = {
        "label": args.label,
        "total_tasks": len(results),
        "total_passed": sum(r["passed"] for r in results),
        "core_tasks": len(core),
        "core_passed": sum(r["passed"] for r in core),
        "core_pct": round(100.0 * sum(r["passed"] for r in core) / max(len(core), 1), 1),
        "probe_passed": sum(r["passed"] for r in probes),
        "probe_tasks": len(probes),
        "degenerate_count": sum(r["degenerate"] for r in results),
        "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in results if r["decode_tps"] > 0), 2),
        "median_decode_tps": round(statistics.median(r["decode_tps"] for r in results if r["decode_tps"] > 0), 2),
        "mean_e2e_tps": round(statistics.mean(r["e2e_tps"] for r in results if r["e2e_tps"] > 0), 2),
        "total_time_s": round(sum(r["total_s"] for r in results), 2),
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "by_category": {
            cat: {
                "passed": sum(r["passed"] for r in rs),
                "total": len(rs),
                "pct": round(100.0 * sum(r["passed"] for r in rs) / len(rs), 1),
                "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in rs if r["decode_tps"] > 0), 2),
            }
            for cat, rs in by_cat.items()
        },
        "by_effort": {
            eff: {
                "passed": sum(r["passed"] for r in rs),
                "total": len(rs),
                "pct": round(100.0 * sum(r["passed"] for r in rs) / len(rs), 1),
                "mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in rs if r["decode_tps"] > 0), 2),
                "mean_reasoning_chars": round(statistics.mean(r["reasoning_chars"] for r in rs), 1),
            }
            for eff, rs in by_eff.items()
        },
        "results": results,
    }

    print(f"\n--- SUMMARY [{args.label}] ---")
    print(f"Core Score: {summary['core_passed']}/{summary['core_tasks']} ({summary['core_pct']}%) | All: {summary['total_passed']}/{summary['total_tasks']} | Degenerate: {summary['degenerate_count']}")
    print(f"Speed: mean decode = {summary['mean_decode_tps']} tok/s, median = {summary['median_decode_tps']} tok/s, wall time = {summary['total_time_s']}s")
    for cat, st in summary["by_category"].items():
        print(f"  cat={cat:13s}: {st['passed']}/{st['total']} ({st['pct']:5.1f}%)  dec={st['mean_decode_tps']:6.1f} t/s")
    for eff, st in summary["by_effort"].items():
        print(f"  eff={eff:13s}: {st['passed']}/{st['total']} ({st['pct']:5.1f}%)  dec={st['mean_decode_tps']:6.1f} t/s  avg_reason_ch={st['mean_reasoning_chars']}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"Saved report -> {args.out}")


if __name__ == "__main__":
    main()
