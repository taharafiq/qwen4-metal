#!/usr/bin/env python3
"""Generate an always-up-to-date interactive HTML dashboard artifact for Qwen4-35B-A3B optimization.

Reads directly from results.tsv and results/*.json in ~/Projects/qwen4-optimized/
and writes both docs/dashboard.html and the Antigravity artifact HTML.
"""
import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = Path("/Users/taha/.gemini/antigravity/brain/15d4a654-315e-4927-9fde-3a575af8798c/qwen4_dashboard.html")
LOCAL_OUT = ROOT / "docs/dashboard.html"


def load_tsv():
    p = ROOT / "results.tsv"
    if not p.exists():
        return []
    rows = []
    with p.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            if not r.get("exp_id"):
                continue
            for k in ("decode_tps", "peak_tps", "cold_prefill_tps", "warm_ttft_ms", "vision_ms", "wall_s"):
                try:
                    r[k] = float(r.get(k) or 0)
                except ValueError:
                    r[k] = 0.0
            try:
                r["degens"] = int(r.get("degens") or 0)
            except ValueError:
                r["degens"] = 0
            rows.append(r)
    return rows


def parse_acc_pct(s: str) -> float:
    if not s or "/" not in s:
        return 0.0
    try:
        a, b = s.split("/", 1)
        return 100.0 * float(a.strip()) / max(float(b.split()[0].strip()), 1.0)
    except Exception:
        return 0.0


def load_eval_jsons():
    out = {}
    for p in sorted((ROOT / "results").glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text())
        except Exception:
            pass
    return out


def build_html(rows, evals):
    now = datetime.now().strftime("%Y-%m-%d %H:%M %Z")
    baseline = next((r for r in rows if r.get("status") == "baseline"), None)
    promoted = [r for r in rows if r.get("status") == "promoted"]
    best = promoted[-1] if promoted else baseline

    base_dec = baseline["decode_tps"] if baseline and baseline["decode_tps"] > 0 else 0.0
    best_dec = best["decode_tps"] if best else 0.0
    speedup = (best_dec / base_dec) if base_dec > 0 else 0.0
    target_10x = base_dec * 10.0 if base_dec > 0 else 900.0
    best_prefill = max((r["cold_prefill_tps"] for r in rows), default=0.0)
    best_vis = min((r["vision_ms"] for r in rows if r["vision_ms"] > 0), default=0.0)
    best_core = best["core_acc"] if best and best.get("core_acc") else "pending"
    best_vacc = best["vision_acc"] if best and best.get("vision_acc") else "pending"

    tracks = [
        ("Track 0", "Baseline & Day-0 Eval Suite", "31-task text + 6-task vision + 1K–48K cold prefill + llama.cpp b13043 baseline", "active" if not baseline else "done"),
        ("Track A", "Standalone Metal 4 Engine (Bit-Exact B=1)", "Multi-shard GGUF mmap, 4-branch HC, Gated DeltaNet, QSA + Indexer, 256-expert MoE + Shared, L2 Engram, pure-Python tokenizer", "pending"),
        ("Track B", "M5 Max Roofline Saturation (95%+ DRAM)", "128B-aligned split-scale weights, SLC-resident 60MB DeltaNet states, fused <8 dispatches/layer, 248K LM head optimization", "pending"),
        ("Track C", "Bold Speculative Decoding (MTP + Tree + Optimal-K)", "GPU-resident 1-layer MTP + SLC shortlist draft head + SafeHighK 8/2 (or 8/1 + Shared) + 2-branch tree + GPU SSM rollback", "pending"),
        ("Track D", "Metal 4.0 NAX Cold Prefill & 3-Tier KV/SSM Cache", "mpp::tensor_ops::matmul2d prefill + chunkwise WY DeltaNet + NAX QSA FlashAttention + 60MB SSM/KV prefix snapshots", "pending"),
        ("Track E", "Native Metal 4.0 NAX Vision (mmproj)", "27-layer Qwen4-VL ViT + 2x2 merge + 3D mRoPE + ImageIO decode + multi-turn warm image KV cache (<25 ms target)", "pending"),
        ("Track F", "10× Frontier Experiments", "Two-stage 248K vocab shortlist LM head (10x LM DRAM cut), non-looped 3-bit HAD64-Q2U MoE, multi-step MTP", "pending"),
    ]
    # Auto-detect track status from rows
    seen_tracks = {r.get("track") for r in rows}
    updated_tracks = []
    for tid, title, desc, st in tracks:
        tcode = tid.split()[1]
        if any(r.get("track") == tcode and r.get("status") in ("promoted", "baseline") for r in rows):
            st = "done" if tcode == "0" else "active"
        elif tcode in seen_tracks:
            st = "active"
        updated_tracks.append((tid, title, desc, st))

    data_json = json.dumps({
        "updated": now,
        "rows": rows,
        "evals": {k: {
            "label": v.get("label", k),
            "core_passed": v.get("core_passed"),
            "core_tasks": v.get("core_tasks"),
            "core_pct": v.get("core_pct"),
            "mean_decode_tps": v.get("mean_decode_tps"),
            "total_time_s": v.get("total_time_s"),
            "degenerate_count": v.get("degenerate_count"),
            "by_category": v.get("by_category"),
            "by_effort": v.get("by_effort"),
            "vision": v.get("vision"),
            "prefill": v.get("prefill"),
        } for k, v in evals.items()},
        "baseline_decode": base_dec,
        "target_10x": target_10x,
    })

    track_html = ""
    for tid, title, desc, st in updated_tracks:
        badge_cls = "b-done" if st == "done" else ("b-act" if st == "active" else "b-pend")
        badge_lbl = "COMPLETE" if st == "done" else ("IN PROGRESS" if st == "active" else "PLANNED")
        track_html += f"""
        <div class="track-card">
          <div class="track-top"><span class="t-id">{tid}</span><span class="badge {badge_cls}">{badge_lbl}</span></div>
          <div class="t-title">{title}</div>
          <div class="t-desc">{desc}</div>
        </div>"""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen4-35B-A3B Metal 4 Autoresearch Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #121826; --card2: #182032; --border: #263148;
    --ink: #e8edf7; --ink2: #9aa7c0; --muted: #64748b;
    --blue: #58a6ff; --green: #3fb950; --amber: #f0b429; --red: #f85149; --purple: #a371f7;
    --mono: ui-monospace, 'SF Mono', Menlo, monospace;
    --sans: -apple-system, BlinkMacSystemFont, 'Inter', system-ui, sans-serif;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--ink); font-family: var(--sans); padding: 24px; line-height: 1.45; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 22px; flex-wrap: wrap; }}
  h1 {{ font-size: 24px; font-weight: 800; letter-spacing: -0.02em; }}
  .sub {{ color: var(--ink2); font-size: 13.5px; margin-top: 4px; }}
  .meta {{ font-family: var(--mono); font-size: 11.5px; color: var(--muted); text-align: right; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .kpi-k {{ font-family: var(--mono); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink2); }}
  .kpi-v {{ font-size: 24px; font-weight: 800; margin-top: 4px; letter-spacing: -0.02em; }}
  .kpi-v.ok {{ color: var(--green); }} .kpi-v.blue {{ color: var(--blue); }} .kpi-v.purple {{ color: var(--purple); }}
  .kpi-s {{ font-family: var(--mono); font-size: 11px; color: var(--muted); margin-top: 3px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}
  @media (max-width: 960px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
  .panel h2 {{ font-size: 15px; font-weight: 700; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }}
  .panel h2 span {{ font-family: var(--mono); font-size: 11px; color: var(--muted); font-weight: 500; }}
  .tracks {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
  .track-card {{ background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .track-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .t-id {{ font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--blue); }}
  .t-title {{ font-size: 13.5px; font-weight: 700; margin-bottom: 4px; }}
  .t-desc {{ font-size: 12px; color: var(--ink2); }}
  .badge {{ font-family: var(--mono); font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
  .b-done {{ background: rgba(63,185,80,.16); color: var(--green); }}
  .b-act {{ background: rgba(88,166,255,.16); color: var(--blue); }}
  .b-pend {{ background: rgba(148,163,184,.14); color: var(--ink2); }}
  .b-disc {{ background: rgba(248,81,73,.16); color: var(--red); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ font-family: var(--mono); font-size: 10.5px; text-transform: uppercase; color: var(--ink2); background: var(--card2); }}
  td.num, th.num {{ text-align: right; font-family: var(--mono); }}
  tr:hover td {{ background: rgba(88,166,255,.05); }}
  .empty {{ padding: 28px; text-align: center; color: var(--muted); font-family: var(--mono); font-size: 12.5px; }}
  .roof-bar {{ height: 14px; background: var(--card2); border-radius: 8px; overflow: hidden; margin: 8px 0; border: 1px solid var(--border); }}
  .roof-fill {{ height: 100%; background: linear-gradient(90deg, var(--blue), var(--green)); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Qwen4-35B-A3B · Metal 4 Autoresearch Dashboard</h1>
      <div class="sub">Apple M5 Max (40-Core Metal 4 GPU · 128 GB · 534.6 GB/s DRAM · 57 TFLOPS NAX) · 10× Speed Moonshot</div>
    </div>
    <div class="meta">
      <div>Repo: ~/Projects/qwen4-optimized</div>
      <div>Updated: {now}</div>
      <div>Logged Experiments: {len(rows)}</div>
    </div>
  </header>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-k">Best Decode (Promoted)</div>
      <div class="kpi-v ok">{best_dec:.1f} tok/s</div>
      <div class="kpi-s">{speedup:.2f}× vs baseline ({base_dec:.1f} t/s) · 10× goal: {target_10x:.0f} t/s</div>
    </div>
    <div class="kpi">
      <div class="kpi-k">Cold Prefill (1.1K)</div>
      <div class="kpi-v blue">{best_prefill:,.0f} tok/s</div>
      <div class="kpi-s">Target: &gt;4,000 tok/s Metal 4 NAX</div>
    </div>
    <div class="kpi">
      <div class="kpi-k">Vision Encode (640px)</div>
      <div class="kpi-v purple">{best_vis:.1f} ms</div>
      <div class="kpi-s">27-layer Qwen4-VL ViT · Target: &lt;25 ms</div>
    </div>
    <div class="kpi">
      <div class="kpi-k">31-Task Core Quality</div>
      <div class="kpi-v ok">{best_core}</div>
      <div class="kpi-s">Gate: ≥ baseline · 0 degenerates</div>
    </div>
    <div class="kpi">
      <div class="kpi-k">Multimodal Vision Gate</div>
      <div class="kpi-v ok">{best_vacc}</div>
      <div class="kpi-s">6-task OCR / Chart / Code / Diagram / Warm KV</div>
    </div>
  </div>

  <div class="grid2">
    <div class="panel">
      <h2>Quality vs. Speed Pareto Frontier <span>31-Task Multi-Reasoning Suite</span></h2>
      <svg id="paretoSvg" viewBox="0 0 580 280" width="100%"></svg>
    </div>
    <div class="panel">
      <h2>Throughput Progression Across Experiments <span>Decode tok/s vs. 10× Target</span></h2>
      <svg id="progSvg" viewBox="0 0 580 280" width="100%"></svg>
    </div>
  </div>

  <div class="panel">
    <h2>Qwen4-35B-A3B Hardware Roofline &amp; Architecture Budget <span>Apple M5 Max · 534.6 GB/s Measured DRAM</span></h2>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;font-size:12.5px;color:var(--ink2);">
      <div>
        <strong style="color:var(--ink)">Active Weights / Token (~3.0B active)</strong>
        <div style="margin-top:4px;font-family:var(--mono);font-size:11.5px;">
          • 40L × (8 routed + 1 shared) MoE (D=2048, FF=512): ~640 MB @ Q4<br>
          • 30L Gated DeltaNet + 10L QSA + 4-branch HC: ~360 MB @ Q4<br>
          • 248,320×2048 LM Head: ~400 MB @ Q6/Q8 (~286 MB @ Q4, &lt;30 MB shortlist!)<br>
          • Layer-2 10M Engram PLE: O(1) lookup (&lt;16 KB/tok)
        </div>
      </div>
      <div>
        <strong style="color:var(--ink)">Physical Speed-of-Light Ceilings</strong>
        <div style="margin-top:4px;font-family:var(--mono);font-size:11.5px;">
          • B=1 Q4 exact ceiling: <span style="color:var(--blue)">~345–465 tok/s</span> (1.15–1.55 GB/tok)<br>
          • B=1 + Shortlist LM Head: <span style="color:var(--blue)">~450–520 tok/s</span><br>
          • + MTP Speculative + SafeHighK + Optimal-K: <span style="color:var(--green)">550–900+ tok/s</span><br>
          • DeltaNet SSM state: 60 MB total (fits inside M5 Max SLC!)
        </div>
      </div>
    </div>
  </div>

  <div class="panel">
    <h2>Living Optimization Plan (Tracks 0 → F) <span>Updated continuously via Autoresearch</span></h2>
    <div class="tracks">{track_html}</div>
  </div>

  <div class="panel">
    <h2>Experiment Ledger (results.tsv) <span>All kept, baseline, and discarded runs</span></h2>
    <div style="overflow-x:auto;">
      <table id="expTable">
        <thead>
          <tr>
            <th>Exp</th><th>Track</th><th>Engine / Config</th>
            <th class="num">Decode t/s</th><th class="num">Peak t/s</th>
            <th class="num">Prefill t/s</th><th class="num">Warm TTFT</th>
            <th class="num">Vision ms</th><th>Core Acc</th><th>Vision</th>
            <th class="num">Degens</th><th class="num">Wall s</th><th>Status</th><th>Notes</th>
          </tr>
        </thead>
        <tbody id="expBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};

function parseAcc(s) {{
  if (!s || !s.includes('/')) return null;
  const [a, b] = s.split('/');
  const num = parseFloat(a), den = parseFloat(b);
  return den > 0 ? (100 * num / den) : null;
}}

(function renderTable() {{
  const tb = document.getElementById('expBody');
  if (!DATA.rows.length) {{
    tb.innerHTML = '<tr><td colspan="14" class="empty">Waiting for Track 0 baseline run (Qwen4-35B-A3B UD-Q4_K_XL downloading)...</td></tr>';
    return;
  }}
  tb.innerHTML = DATA.rows.slice().reverse().map(r => {{
    const cls = r.status === 'promoted' ? 'b-done' : (r.status === 'baseline' ? 'b-act' : (r.status === 'discarded' ? 'b-disc' : 'b-pend'));
    return `<tr>
      <td style="font-family:var(--mono);font-weight:700">${{r.exp_id}}</td>
      <td style="font-family:var(--mono)">${{r.track}}</td>
      <td><strong>${{r.engine}}</strong><div style="font-size:11px;color:var(--ink2)">${{r.config}}</div></td>
      <td class="num" style="font-weight:700;color:var(--green)">${{r.decode_tps ? r.decode_tps.toFixed(1) : '—'}}</td>
      <td class="num">${{r.peak_tps ? r.peak_tps.toFixed(1) : '—'}}</td>
      <td class="num">${{r.cold_prefill_tps ? r.cold_prefill_tps.toFixed(0) : '—'}}</td>
      <td class="num">${{r.warm_ttft_ms ? r.warm_ttft_ms.toFixed(1)+'ms' : '—'}}</td>
      <td class="num">${{r.vision_ms ? r.vision_ms.toFixed(1)+'ms' : '—'}}</td>
      <td style="font-family:var(--mono)">${{r.core_acc || '—'}}</td>
      <td style="font-family:var(--mono)">${{r.vision_acc || '—'}}</td>
      <td class="num">${{r.degens}}</td>
      <td class="num">${{r.wall_s ? r.wall_s.toFixed(1)+'s' : '—'}}</td>
      <td><span class="badge ${{cls}}">${{(r.status||'').toUpperCase()}}</span></td>
      <td style="color:var(--ink2);max-width:280px">${{r.notes || ''}}</td>
    </tr>`;
  }}).join('');
}})();

(function renderCharts() {{
  const pSvg = document.getElementById('paretoSvg');
  const gSvg = document.getElementById('progSvg');
  if (!DATA.rows.length) {{
    const msg = '<text x="290" y="145" text-anchor="middle" fill="#64748b" font-family="ui-monospace,monospace" font-size="12">Baseline measurements pending download...</text>';
    pSvg.innerHTML = msg; gSvg.innerHTML = msg;
    return;
  }}
  const maxX = Math.max(DATA.target_10x || 500, ...DATA.rows.map(r => r.decode_tps * 1.15), 200);
  const px = t => 50 + (t / maxX) * 505;
  const py = a => 235 - (a / 105) * 205;

  let pHtml = `<rect x="50" y="30" width="505" height="205" fill="#0f1522" stroke="#263148"/>`;
  for (const a of [0, 25, 50, 75, 100]) {{
    pHtml += `<line x1="50" y1="${{py(a)}}" x2="555" y2="${{py(a)}}" stroke="#1e293b"/>` +
             `<text x="44" y="${{py(a)+4}}" text-anchor="end" fill="#64748b" font-size="10" font-family="monospace">${{a}}%</text>`;
  }}
  const pts = DATA.rows.filter(r => r.decode_tps > 0 && parseAcc(r.core_acc) !== null);
  for (const r of pts) {{
    const x = px(r.decode_tps), y = py(parseAcc(r.core_acc));
    const col = r.status === 'promoted' ? '#3fb950' : (r.status === 'baseline' ? '#58a6ff' : '#f85149');
    pHtml += `<circle cx="${{x}}" cy="${{y}}" r="${{r.status==='promoted'?6:4.5}}" fill="${{col}}" stroke="#0b0f17" stroke-width="1.5"/>` +
             `<text x="${{x+8}}" y="${{y+3}}" fill="#e8edf7" font-size="10" font-family="monospace">${{r.exp_id}} (${{r.decode_tps.toFixed(0)}})</text>`;
  }}
  pHtml += `<text x="302" y="264" text-anchor="middle" fill="#9aa7c0" font-size="11">Mean Decode Throughput (tok/s)</text>`;
  pSvg.innerHTML = pHtml;

  // Progression line chart
  let gHtml = `<rect x="50" y="30" width="505" height="205" fill="#0f1522" stroke="#263148"/>`;
  const maxY = Math.max(...DATA.rows.map(r => r.decode_tps * 1.2), DATA.baseline_decode * 2.5 || 200);
  const gy = v => 235 - (v / maxY) * 205;
  const gx = i => 65 + (DATA.rows.length <= 1 ? 0 : (i / (DATA.rows.length - 1)) * 475);
  const linePts = DATA.rows.map((r, i) => `${{gx(i)}},${{gy(r.decode_tps)}}`).join(' ');
  if (DATA.rows.length > 1) {{
    gHtml += `<polyline points="${{linePts}}" fill="none" stroke="#58a6ff" stroke-width="2.2"/>`;
  }}
  DATA.rows.forEach((r, i) => {{
    const x = gx(i), y = gy(r.decode_tps);
    const col = r.status === 'promoted' ? '#3fb950' : (r.status === 'baseline' ? '#58a6ff' : '#f85149');
    gHtml += `<circle cx="${{x}}" cy="${{y}}" r="5" fill="${{col}}"/>` +
             `<text x="${{x}}" y="${{y-9}}" text-anchor="middle" fill="#e8edf7" font-size="10" font-family="monospace">${{r.decode_tps.toFixed(0)}}</text>` +
             `<text x="${{x}}" y="250" text-anchor="middle" fill="#64748b" font-size="9.5" font-family="monospace">${{r.exp_id}}</text>`;
  }});
  gSvg.innerHTML = gHtml;
}})();
</script>
</body>
</html>"""


def main():
    rows = load_tsv()
    evals = load_eval_jsons()
    html = build_html(rows, evals)
    LOCAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_OUT.write_text(html)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(html)
    print(f"Updated dashboard ({len(rows)} experiments) -> {ARTIFACT}")


if __name__ == "__main__":
    main()
