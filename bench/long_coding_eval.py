#!/usr/bin/env python3
"""Head-to-head long-horizon coding benchmark: qwen4-metal vs llama.cpp (qwen4-llama).

Tests real long-context (8.5K - 32K prompt) and long-output (1K - 4K token) coding
workflows including single-file game generation, long-context bugfix/refactor,
32K sparse-QSA Python implementation, multi-turn tool-calling agent chain, and
a temp=0.0 greedy stability stress test.

Measures BOTH quality (syntax/runtime pass, degen-loop detection, tool-call validity)
AND speed (prefill/TTFT, decode tok/s, total wall time).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any


def detect_degen(text: str) -> tuple[bool, str]:
    """Detect repetitive/degenerate loops in generated text or code."""
    if not text or len(text) < 200:
        return False, ""
    # 1. Exact suffix repeat of length L >= 20 repeated >= 4 times
    tail = text[-6000:]
    n = len(tail)
    for L in range(12, min(400, n // 4)):
        pat = tail[-L:]
        if pat.strip() == "":
            continue
        reps = 1
        pos = n - 2 * L
        while pos >= 0 and tail[pos : pos + L] == pat:
            reps += 1
            pos -= L
        if (L >= 20 and reps >= 4) or (L >= 12 and reps >= 6):
            return True, f"exact_repeat(L={L}, reps={reps}, sample={pat[:50]!r})"
    # 2. Repeated lines or near-identical synonym-assignment lines (like const kick=bouncePaddle; const smack=bouncePaddle;)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 20:
        # Check last 40 lines for high repetition or identical RHS
        win = lines[-60:]
        counts: dict[str, int] = {}
        rhs_counts: dict[str, int] = {}
        for ln in win:
            if len(ln) >= 12:
                counts[ln] = counts.get(ln, 0) + 1
            if "=" in ln and len(ln) <= 80:
                rhs = ln.split("=", 1)[1].strip()
                if len(rhs) >= 6:
                    rhs_counts[rhs] = rhs_counts.get(rhs, 0) + 1
        top_ln = max(counts.items(), key=lambda x: x[1], default=("", 0))
        if top_ln[1] >= 10:
            return True, f"repeated_line(count={top_ln[1]}, line={top_ln[0][:50]!r})"
        top_rhs = max(rhs_counts.items(), key=lambda x: x[1], default=("", 0))
        if top_rhs[1] >= 12:
            return True, f"synonym_loop(count={top_rhs[1]}, rhs={top_rhs[0][:50]!r})"
    # 3. Single token / punctuation flood (ignore normal markdown/code dividers like --- or === or spaces unless huge)
    m_flood = re.search(r"([^\s=\-*_#]{1,6})\1{25,}", tail)
    if m_flood:
        return True, f"char_flood({m_flood.group(1)!r})"
    if re.search(r"([\s=\-*_#]{1,4})\1{120,}", tail):
        return True, "whitespace_or_rule_flood"
    return False, ""


def extract_code_block(text: str, lang_hint: str = "") -> str:
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", text, re.S)
    if blocks:
        if lang_hint:
            for lang, code in blocks:
                if lang.lower() in lang_hint.lower().split("|"):
                    return code
        return max(blocks, key=lambda x: len(x[1]))[1]
    return text


def post_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 2048,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    tools: list[dict] | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if tools is not None:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason") or "",
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "wall_s": wall_s,
        "prompt_ms": timings.get("prompt_ms", 0.0),
        "pred_tps": timings.get("predicted_per_second", 0.0),
        "cache_n": timings.get("cache_n", 0),
    }


def build_padding_js_modules(n_modules: int) -> str:
    """Realistic multi-module JS codebase filler (distinct code, not copy-paste)."""
    parts = []
    domains = [
        "AudioEngine", "ParticlePool", "InputRouter", "WeatherSim", "RoadSpline",
        "LightingRig", "ShadowCascade", "SkyDome", "WaterShader", "TreeInstancer",
        "CliffBuilder", "BridgeMesh", "CameraRig", "HudOverlay", "SaveManager",
        "PhysicsWorld", "TireModel", "SuspensionArm", "Gearbox", "TelemetryLog",
    ]
    for i in range(n_modules):
        cls = f"{domains[i % len(domains)]}_{i:02d}"
        parts.append(f"""// --- module {i:02d}: {cls}.js ---
export class {cls} {{
  constructor(cfg = {{}}) {{
    this.id = {i};
    this.seed = (cfg.seed ?? {(i + 1) * 137}) >>> 0;
    this.scale = cfg.scale ?? {(1.0 + (i % 7) * 0.15):.2f};
    this.damping = cfg.damping ?? {(0.85 + (i % 5) * 0.02):.3f};
    this.items = [];
    this.metrics = {{ updates: 0, peakLoad: 0, lastDt: 0 }};
  }}
  step(dt, state) {{
    const clamped = Math.min(Math.max(dt, 0.0001), 0.05);
    this.metrics.updates += 1;
    this.metrics.lastDt = clamped;
    let energy = 0;
    for (let k = 0; k < this.items.length; k++) {{
      const it = this.items[k];
      it.vx = (it.vx + (state.windX || 0) * clamped * 0.1) * this.damping;
      it.vy = (it.vy - 9.81 * clamped) * this.damping;
      it.x += it.vx * clamped;
      it.y += it.vy * clamped;
      energy += it.vx * it.vx + it.vy * it.vy;
    }}
    if (energy > this.metrics.peakLoad) this.metrics.peakLoad = energy;
    return energy;
  }}
  serialize() {{
    return {{ id: this.id, count: this.items.length, peak: this.metrics.peakLoad }};
  }}
}}
""")
    return "\n".join(parts)


def build_padding_py_modules(n_modules: int) -> str:
    """Realistic multi-module Python codebase filler for 32K sparse-QSA test."""
    parts = []
    topics = [
        "OrderBook", "RiskEngine", "LedgerStore", "QuoteFeed", "FeeSchedule",
        "BatchMatcher", "SettlementLog", "AuditTrail", "PositionCalc", "MarginCheck",
        "CircuitBreaker", "RateLimiter", "SnapshotIO", "MetricsSink", "AlertRouter",
    ]
    for i in range(n_modules):
        cls = f"{topics[i % len(topics)]}_{i:02d}"
        parts.append(f'''# --- module {i:02d}: {cls.lower()}.py ---
from dataclasses import dataclass, field

@dataclass
class {cls}Config:
    shard_id: int = {i}
    max_depth: int = {64 + (i % 8) * 16}
    fee_bps: float = {(1.5 + (i % 6) * 0.25):.2f}
    strict: bool = {str(i % 2 == 0)}

class {cls}:
    def __init__(self, cfg: {cls}Config | None = None):
        self.cfg = cfg or {cls}Config()
        self.events: list[tuple[int, float]] = []
        self.total_notional: float = 0.0

    def ingest(self, ts: int, qty: float, price: float) -> float:
        notional = abs(qty * price)
        fee = notional * (self.cfg.fee_bps / 10000.0)
        self.total_notional += notional
        self.events.append((ts, notional - fee))
        if len(self.events) > self.cfg.max_depth:
            self.events.pop(0)
        return fee

    def summary(self) -> dict:
        return {{"shard": self.cfg.shard_id, "count": len(self.events), "notional": round(self.total_notional, 4)}}
''')
    return "\n".join(parts)


def check_js_syntax(js_code: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(suffix=".mjs", mode="w", delete=False) as f:
        f.write(js_code)
        p = f.name
    try:
        r = subprocess.run(["node", "--check", p], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), (r.stderr or r.stdout).strip()[:200]
    finally:
        os.unlink(p)


def check_html_js_syntax(html_code: str) -> tuple[bool, str]:
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_code, re.S | re.I)
    if not scripts:
        return False, "no <script> tag found"
    combined = "\n".join(scripts)
    if len(combined) < 400:
        return False, f"script too short ({len(combined)} chars)"
    with tempfile.NamedTemporaryFile(suffix=".js", mode="w", delete=False) as f:
        f.write(combined)
        p = f.name
    try:
        r = subprocess.run(["node", "--check", p], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), (r.stderr or r.stdout).strip()[:200]
    finally:
        os.unlink(p)


def run_python_code(py_code: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(py_code)
        p = f.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=15)
        out = (r.stdout + "\n" + r.stderr).strip()
        return (r.returncode == 0), out[:240]
    finally:
        os.unlink(p)


# =============================================================================
# Benchmark Tasks
# =============================================================================

def task_1_gift_smash_default(base_url: str, model: str) -> dict[str, Any]:
    """~10K prompt -> single-file Breakout game via /v1/chat/completions with DEFAULT sampling
    (no temperature/top_p passed — reproduces HousekeepV2 client behavior!)."""
    filler = build_padding_js_modules(42)
    sys_msg = (
        "You are an expert arcade game developer. Write clean, complete, bug-free single-file HTML5 canvas games. "
        "Here are existing utility modules in the workspace for style reference only:\n\n" + filler
    )
    user_msg = (
        'Build a complete single-file HTML5 canvas Breakout game called "Gift Smash!" in one ```html``` code block.\n'
        "Requirements:\n"
        "- 390x600 retro Game Boy shell viewport, canvas game loop with requestAnimationFrame.\n"
        "- Paddle (mouse + touch drag + arrow keys), ball physics with wall + paddle angle bounce + brick collision.\n"
        "- Grid of wrapped gift bricks with HP (1-2 hits), confetti particles on smash, and 3 power-up drops "
        "(wide paddle, multi-ball, slow-mo).\n"
        "- Score, lives (3), wave progression, localStorage high score, title/playing/gameover screens.\n"
        "- Paddle skin selector (rainbow / unicorn / pikachu).\n"
        "Output ONLY the complete self-contained ```html``` file, no truncated code."
    )
    res = post_chat(
        base_url, model,
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        max_tokens=16384,
        # Intentionally OMIT temperature/top_p/top_k to test server defaults!
    )
    full_out = res["reasoning"] + "\n" + res["content"]
    degen, why = detect_degen(full_out)
    html = extract_code_block(res["content"], "html")
    has_html = ("<canvas" in html.lower() and "</script>" in html.lower())
    ok_js, js_err = check_html_js_syntax(html) if has_html else (False, "incomplete html/script")
    passed = (not degen) and has_html and ok_js and res["finish_reason"] == "stop"
    return {
        "task": "1_gift_smash_default_api",
        "passed": passed,
        "degen": degen,
        "degen_why": why,
        "syntax_ok": ok_js,
        "detail": js_err if not ok_js else f"html={len(html)}B",
        **{k: res[k] for k in ("prompt_tokens", "completion_tokens", "finish_reason", "wall_s", "pred_tps", "prompt_ms")},
    }


def task_2_yosemite_terrain_16k(base_url: str, model: str) -> dict[str, Any]:
    """~16K JS codebase -> fix seeded terrain/physics bugs + add road height query + runnable Node tests."""
    filler_a = build_padding_js_modules(35)
    filler_b = build_padding_js_modules(35)
    core_code = """// === TARGET FILE: terrainPhysics.mjs ===
export function terrainHeight(x, z) {
  const valleyFloor = Math.exp(-((x) ** 2) / 18000) * -12.0;
  const northWall = Math.max(0, (z - 180) * 0.45) + Math.sin(x * 0.015) * 18.0;
  const southWall = Math.max(0, (-z - 180) * 0.42) + Math.cos(x * 0.012) * 14.0;
  const meadowRipple = Math.sin(x * 0.04) * Math.cos(z * 0.035) * 2.5;
  return valleyFloor + northWall + southWall + meadowRipple;
}

export function roadCenterZ(x) {
  return Math.sin(x * 0.008) * 35.0;
}

// BUG 1: roadBlend returns raw terrainHeight without flattening road surface!
// BUG 2: stepCar does not clamp car.y to groundHeight(x, z) and has wrong yaw integration!
export function stepCar(car, input, dt) {
  const accel = (input.throttle - input.brake) * 18.0;
  car.speed = Math.max(-8, Math.min(35, car.speed + accel * dt));
  car.x += Math.cos(car.yaw) * car.speed * dt;
  car.z += Math.sin(car.yaw) * car.speed * dt;
  return car;
}
"""
    prompt = (
        f"Here is a 3D driving project codebase:\n\n{filler_a}\n\n{core_code}\n\n{filler_b}\n\n"
        "Rewrite `terrainPhysics.mjs` as a single self-contained ES module in one ```js``` block that:\n"
        "1. Keeps `terrainHeight(x, z)` and `roadCenterZ(x)` exact.\n"
        "2. Adds `groundHeight(x, z)` that smoothly blends `terrainHeight(x, z)` toward `terrainHeight(x, roadCenterZ(x))` "
        "within half-width 10m of the road using smoothstep, so the road deck is flat laterally.\n"
        "3. Adds `surfaceNormal(x, z)` via central finite differences (eps=0.25), returning normalized `{x, y, z}` with `y > 0`.\n"
        "4. Fixes `stepCar(car, input, dt)` to integrate steering (`car.yaw += input.steer * (car.speed / 12) * dt`), "
        "apply drag (`0.985 ** (dt * 60)`), advance `(x, z)`, snap `car.y = groundHeight(car.x, car.z)`, and compute `car.pitch` from `surfaceNormal`.\n"
        "5. Keeps all exports clean and pure JS (no external imports)."
    )
    res = post_chat(
        base_url, model,
        [{"role": "user", "content": prompt}],
        max_tokens=8192,
        temperature=1.0, top_p=0.95, top_k=20,
    )
    full_out = res["reasoning"] + "\n" + res["content"]
    degen, why = detect_degen(full_out)
    js = extract_code_block(res["content"], "js|javascript|mjs")
    ok_syn, err = check_js_syntax(js)
    ok_run = False
    run_detail = err
    if ok_syn:
        with tempfile.NamedTemporaryFile(suffix=".mjs", mode="w", delete=False) as f:
            f.write(js)
            mod_path = f.name
        harness = f"""
import * as M from 'file://{mod_path}';
const h0 = M.groundHeight(10, M.roadCenterZ(10));
const hSide = M.groundHeight(10, M.roadCenterZ(10) + 2.0);
if (!Number.isFinite(h0) || !Number.isFinite(hSide)) throw new Error('NaN height');
if (Math.abs(h0 - hSide) > 1.5) throw new Error('road not flat: ' + Math.abs(h0 - hSide));
const n = M.surfaceNormal(10, 0);
const nlen = Math.hypot(n.x, n.y, n.z);
if (Math.abs(nlen - 1) > 0.05 || n.y <= 0) throw new Error('bad normal: ' + JSON.stringify(n));
const car = {{ x: 0, y: 0, z: 0, yaw: 0, pitch: 0, speed: 0 }};
for (let i = 0; i < 60; i++) M.stepCar(car, {{ throttle: 1, brake: 0, steer: 0.2 }}, 1/60);
if (car.speed <= 1 || !Number.isFinite(car.y) || Math.abs(car.y - M.groundHeight(car.x, car.z)) > 0.1)
  throw new Error('bad car state: ' + JSON.stringify(car));
console.log('PASS_NODE_TESTS');
"""
        try:
            r = subprocess.run(["node", "--input-type=module", "-e", harness], capture_output=True, text=True, timeout=10)
            ok_run = (r.returncode == 0 and "PASS_NODE_TESTS" in r.stdout)
            run_detail = (r.stdout + r.stderr).strip()[:200]
        finally:
            os.unlink(mod_path)
    passed = (not degen) and ok_syn and ok_run
    return {
        "task": "2_yosemite_terrain_16k",
        "passed": passed,
        "degen": degen,
        "degen_why": why,
        "syntax_ok": ok_syn,
        "detail": run_detail,
        **{k: res[k] for k in ("prompt_tokens", "completion_tokens", "finish_reason", "wall_s", "pred_tps", "prompt_ms")},
    }


def task_3_sparse_qsa_32k_python(base_url: str, model: str) -> dict[str, Any]:
    """~32K-token Python codebase (deep sparse QSA: 8,000 pooled blocks -> Top-512!).
    Embeds a specific needle spec at 10% and 55% depth, asks to write a working
    matching engine + comprehensive unit tests in Python."""
    part1 = build_padding_py_modules(20)
    needle1 = '''# === SPEC PART A (DO NOT IGNORE): MATCHING ENGINE INVARIANTS ===
# Fee tier rule: maker_fee_bps = -1.5 (rebate), taker_fee_bps = 4.5.
# Price-time priority: bids sorted descending by price then ascending by seq;
# asks sorted ascending by price then ascending by seq.
# Self-trade prevention mode: CANCEL_RESTING (cancel resting order if same account_id).
'''
    part2 = build_padding_py_modules(65)
    needle2 = '''# === SPEC PART B (DO NOT IGNORE): REQUIRED API ===
# Class `LimitOrderBook` with methods:
#   add_order(order_id: str, account_id: str, side: str, price: float, qty: float) -> list[dict]
#     Each fill dict has keys: maker_id, taker_id, price, qty, maker_fee, taker_fee
#   cancel_order(order_id: str) -> bool
#   best_bid() -> float | None
#   best_ask() -> float | None
'''
    part3 = build_padding_py_modules(65)
    prompt = (
        f"You are working on this trading system codebase:\n\n{part1}\n\n{needle1}\n\n{part2}\n\n{needle2}\n\n{part3}\n\n"
        "Implement `LimitOrderBook` following SPEC PART A and SPEC PART B from the codebase above, "
        "plus at least 5 thorough `assert` tests at the bottom (covering price-time priority, partial fills, "
        "exact maker rebate -1.5 bps & taker fee +4.5 bps, CANCEL_RESTING self-trade prevention, and cancel_order), "
        "printing `ALL_BOOK_TESTS_PASSED` at the end. Output one self-contained ```python``` code block."
    )
    res = post_chat(
        base_url, model,
        [{"role": "user", "content": prompt}],
        max_tokens=12288,
        temperature=1.0, top_p=0.95, top_k=20,
    )
    full_out = res["reasoning"] + "\n" + res["content"]
    degen, why = detect_degen(full_out)
    py = extract_code_block(res["content"], "python|py")
    # Append our own independent verification harness so the model can't just fake assertions
    verify_tail = """

# === INDEPENDENT HARNESS ===
_b = LimitOrderBook()
assert _b.best_bid() is None and _b.best_ask() is None
_f = _b.add_order("s1", "acctA", "sell", 100.0, 10.0)
assert _f == [] and _b.best_ask() == 100.0
_f = _b.add_order("s2", "acctB", "sell", 100.0, 5.0)
assert _f == []
# Self-trade prevention: acctA buying against acctA's resting s1 -> cancels s1, matches s2!
_f = _b.add_order("b1", "acctA", "buy", 100.0, 4.0)
assert len(_f) == 1, f"expected 1 fill after STP, got {_f}"
assert _f[0]["maker_id"] == "s2" and _f[0]["qty"] == 4.0
assert abs(_f[0]["taker_fee"] - (400.0 * 4.5 / 10000.0)) < 1e-6, f"bad taker fee: {_f[0]}"
assert abs(_f[0]["maker_fee"] - (400.0 * -1.5 / 10000.0)) < 1e-6, f"bad maker fee: {_f[0]}"
assert _b.cancel_order("s2") is True
assert _b.best_ask() is None
print("INDEPENDENT_VERIFY_OK")
"""
    ok_run, run_out = run_python_code(py + verify_tail) if py.strip() else (False, "empty code")
    passed = (not degen) and ok_run and ("INDEPENDENT_VERIFY_OK" in run_out)
    return {
        "task": "3_sparse_qsa_32k_python",
        "passed": passed,
        "degen": degen,
        "degen_why": why,
        "syntax_ok": ok_run,
        "detail": run_out[:200],
        **{k: res[k] for k in ("prompt_tokens", "completion_tokens", "finish_reason", "wall_s", "pred_tps", "prompt_ms")},
    }


def task_4_multiturn_agent_tools(base_url: str, model: str) -> dict[str, Any]:
    """6-turn agentic coding workflow with tool calls, growing context (~9K -> ~14K)
    testing KV prefix cache + tool-call reliability + multi-turn code editing."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write full content to a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Execute the workspace Python test suite",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    vfs: dict[str, str] = {
        "expr.py": """# Tiny arithmetic expression evaluator (has 2 bugs!)
def tokenize(s: str) -> list[str]:
    out, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1
        elif s[i] in "+-*/()":
            out.append(s[i]); i += 1
        elif s[i].isdigit() or s[i] == ".":
            j = i
            while j < len(s) and (s[j].isdigit() or s[j] == "."):
                j += 1
            out.append(s[i:j]); i = j
        else:
            raise ValueError(f"bad char: {s[i]}")
    return out

def evaluate(s: str) -> float:
    # BUG: evaluates strictly left-to-right ignoring operator precedence and parentheses!
    toks = tokenize(s)
    val = float(toks[0])
    i = 1
    while i < len(toks):
        op, rhs = toks[i], float(toks[i + 1])
        if op == "+": val += rhs
        elif op == "-": val -= rhs
        elif op == "*": val *= rhs
        elif op == "/": val /= rhs
        i += 2
    return val
""",
        "test_expr.py": """from expr import evaluate
assert evaluate("2 + 3 * 4") == 14
assert evaluate("(2 + 3) * 4") == 20
assert evaluate("-5 + 2 * (10 - 3)") == 9
assert abs(evaluate("10 / 4 + 1.5 * 2") - 5.5) < 1e-9
assert evaluate("2 ** 3 ** 2") == 512  # right-associative exponentiation!
print("ALL_EXPR_TESTS_PASSED")
""",
    }

    filler = build_padding_py_modules(30)
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a coding agent. Use the provided tools (`read_file`, `write_file`, `run_tests`) "
                "to inspect the files, fix all bugs in `expr.py`, and verify with `run_tests` until all tests pass. "
                "When tests pass, reply with a concise summary.\n\nReference repo context:\n" + filler
            ),
        },
        {"role": "user", "content": "Read `expr.py` and `test_expr.py`, fix `expr.py` so all tests pass, and confirm with `run_tests`."},
    ]

    total_wall = 0.0
    total_ctoks = 0
    last_ptoks = 0
    warm_pf_ms: list[float] = []
    tps_list: list[float] = []
    any_degen = False
    degen_why = ""
    tests_passed = False

    for turn in range(6):
        res = post_chat(
            base_url, model, messages,
            max_tokens=3072,
            temperature=1.0, top_p=0.95, top_k=20,
            tools=tools,
        )
        total_wall += res["wall_s"]
        total_ctoks += res["completion_tokens"]
        last_ptoks = res["prompt_tokens"]
        if turn > 0 and res["prompt_ms"] > 0:
            warm_pf_ms.append(res["prompt_ms"])
        if res["pred_tps"] > 0:
            tps_list.append(res["pred_tps"])
        d_flag, d_why = detect_degen(res["reasoning"] + "\n" + res["content"] + json.dumps(res["tool_calls"]))
        if d_flag:
            any_degen = True
            degen_why = f"turn{turn}:{d_why}"
            break

        asst_msg: dict[str, Any] = {"role": "assistant", "content": res["content"]}
        if res["reasoning"]:
            asst_msg["reasoning_content"] = res["reasoning"]
        if res["tool_calls"]:
            asst_msg["tool_calls"] = res["tool_calls"]
        messages.append(asst_msg)

        if not res["tool_calls"]:
            break

        for tc in res["tool_calls"]:
            fn = tc["function"]["name"]
            raw_args = tc["function"].get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if fn == "read_file":
                out = vfs.get(args.get("path", ""), f"FileNotFound: {args.get('path')}")
            elif fn == "write_file":
                if "path" not in args or "content" not in args:
                    out = f"Error: write_file requires 'path' and 'content', got keys={list(args.keys())}"
                else:
                    vfs[args["path"]] = args["content"]
                    out = f"Wrote {len(args['content'])} bytes to {args['path']}"
            elif fn == "run_tests":
                with tempfile.TemporaryDirectory() as td:
                    for k, v in vfs.items():
                        with open(os.path.join(td, k), "w") as f:
                            f.write(v)
                    r = subprocess.run([sys.executable, os.path.join(td, "test_expr.py")], capture_output=True, text=True, timeout=10)
                    out = (r.stdout + r.stderr).strip() or f"exit={r.returncode}"
                    if r.returncode == 0 and "ALL_EXPR_TESTS_PASSED" in out:
                        tests_passed = True
            else:
                out = f"Unknown tool: {fn}"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})

    return {
        "task": "4_multiturn_agent_tools",
        "passed": (not any_degen) and tests_passed,
        "degen": any_degen,
        "degen_why": degen_why,
        "syntax_ok": tests_passed,
        "detail": f"turns={turn+1} warm_pf_ms={[round(x,1) for x in warm_pf_ms]}",
        "prompt_tokens": last_ptoks,
        "completion_tokens": total_ctoks,
        "finish_reason": "stop" if tests_passed else "incomplete",
        "wall_s": total_wall,
        "pred_tps": sum(tps_list) / max(1, len(tps_list)),
        "prompt_ms": sum(warm_pf_ms) / max(1, len(warm_pf_ms)),
    }


def task_5_greedy_stress_8k(base_url: str, model: str) -> dict[str, Any]:
    """8.5K-token codebase at temp=0.0 greedy — stress-tests raw numerical stability
    against quantization/recurrent drift without sampling rescue!"""
    filler = build_padding_js_modules(36)
    prompt = (
        f"Here is an existing JS codebase:\n\n{filler}\n\n"
        "Write a clean, self-contained JS module (`yosemiteTerrain.mjs`) implementing:\n"
        "- `terrainHeight(x, z)`: smooth Yosemite valley floor with U-shaped glacial valley, "
        "El Capitan cliff on the north side, Cathedral Rocks on the south side, and Merced River channel.\n"
        "- `riverDepth(x, z)`: returns water depth > 0 inside the meandering river channel.\n"
        "- `biomeAt(x, z)`: returns `'river' | 'meadow' | 'forest' | 'granite' | 'snow'`.\n"
        "Keep the math clean, modular, and concise (under 120 lines). Output one ```js``` block."
    )
    res = post_chat(
        base_url, model,
        [{"role": "user", "content": prompt}],
        max_tokens=8192,
        temperature=0.0, top_p=1.0,
    )
    full_out = res["reasoning"] + "\n" + res["content"]
    degen, why = detect_degen(full_out)
    js = extract_code_block(res["content"], "js|javascript|mjs")
    ok_syn, err = check_js_syntax(js) if len(js) > 100 else (False, "no code")
    passed = (not degen) and ok_syn and res["finish_reason"] == "stop"
    return {
        "task": "5_greedy_stress_8k_t0",
        "passed": passed,
        "degen": degen,
        "degen_why": why,
        "syntax_ok": ok_syn,
        "detail": err if not ok_syn else f"js={len(js)}B",
        **{k: res[k] for k in ("prompt_tokens", "completion_tokens", "finish_reason", "wall_s", "pred_tps", "prompt_ms")},
    }


ALL_TASKS = [
    task_1_gift_smash_default,
    task_2_yosemite_terrain_16k,
    task_3_sparse_qsa_32k_python,
    task_4_multiturn_agent_tools,
    task_5_greedy_stress_8k,
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--label", default="target")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    ap.add_argument("--only", default="", help="Comma-separated 1-based task indices (e.g. 1,5)")
    args = ap.parse_args()

    selected = ALL_TASKS
    if args.only:
        idxs = {int(x) for x in args.only.split(",") if x.strip()}
        selected = [t for i, t in enumerate(ALL_TASKS, 1) if i in idxs]

    print(f"=== Long Coding Benchmark: {args.label} ({args.url}) ===", flush=True)
    results = []
    for fn in selected:
        try:
            r = fn(args.url, args.model)
        except Exception as e:
            r = {
                "task": fn.__name__,
                "passed": False,
                "degen": False,
                "degen_why": "",
                "syntax_ok": False,
                "detail": f"ERROR: {e}",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "finish_reason": "error",
                "wall_s": 0.0,
                "pred_tps": 0.0,
                "prompt_ms": 0.0,
            }
        results.append(r)
        st = "PASS" if r["passed"] else ("DEGEN" if r["degen"] else "FAIL")
        print(
            f"  [{st:5s}] {r['task']:26s} | ptoks={r['prompt_tokens']:5d} ctoks={r['completion_tokens']:4d} "
            f"| {r['pred_tps']:5.1f} t/s | pf={r['prompt_ms']:6.0f}ms | wall={r['wall_s']:5.1f}s "
            f"| fin={r['finish_reason']:6s} | {r['degen_why'] or r['detail']}",
            flush=True,
        )

    n_pass = sum(1 for r in results if r["passed"])
    n_degen = sum(1 for r in results if r["degen"])
    tot_wall = sum(r["wall_s"] for r in results)
    avg_tps = sum(r["pred_tps"] for r in results if r["pred_tps"] > 0) / max(1, sum(1 for r in results if r["pred_tps"] > 0))
    print(f"--- SUMMARY ({args.label}): {n_pass}/{len(results)} PASS, {n_degen} DEGENS, avg_dec={avg_tps:.1f} t/s, total_wall={tot_wall:.1f}s ---", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"label": args.label, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
