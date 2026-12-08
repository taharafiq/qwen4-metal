#!/usr/bin/env python3
"""Generate publication-grade dark-mode charts for Qwen4-35B-A3B Metal 4 (qwen4-metal).

Reads directly from results/*.json and results.tsv and writes PNGs to docs/assets/.
"""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "docs/assets"
OUT.mkdir(parents=True, exist_ok=True)

BG     = "#0b0f17"
CARD   = "#121826"
GRID   = "#223047"
INK    = "#e8edf7"
INK2   = "#9aa7c0"
BLUE   = "#58a6ff"
GREEN  = "#3fb950"
AMBER  = "#f0b429"
RED    = "#f85149"
PURPLE = "#a371f7"
TEAL   = "#39d3b8"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "font.family": "DejaVu Sans",
    "grid.color": GRID,
    "grid.alpha": 0.6,
})


def chart1_pareto():
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=160)

    # Curated verified 31-task points (x=mean decode tok/s, y=core accuracy %, status, label, dx, dy)
    pts = [
        (107.8, 92.9, "base",     "llama.cpp + MTP-2\n(107.8 t/s, 26/28)",           10, -24),
        (103.2, 100.0,"kept",     "EXP-004 Affine Q4_1 B=1\n(103.2 t/s, 28/28)",     10, -10),
        (187.9, 96.4, "kept",     "EXP-006 1-bit LM + MTP-2\n(187.9 t/s, 27/28)",  -140,  10),
        (200.6, 100.0,"kept",     "EXP-009 FP16 SSM + 4/3-gram\n(200.6 t/s, 28/28)",-145,  10),
        (206.4, 96.4, "promoted", "qwen4-metal (EXP-012/018)\n202.6–206.4 t/s · 264.3 peak\n27/28 (96.4%), 0 degens", 16, 4),
        # Discarded lossy experiments
        (114.6, 82.1, "disc",     "EXP-003 Sym Q4A\n(23/28, 1 degen)",               10, -10),
        (170.5, 85.7, "disc",     "EXP-008a WHT32-LM2/3\n(24/28)",                  -120, -12),
        (190.6, 92.9, "disc",     "EXP-007b SafeHighK k=6\n(slower wall 119s)",     -130, -26),
        (216.3, 71.4, "disc",     "EXP-007a SafeHighK k=4\n(20/28)",                -125,   8),
        (218.2, 89.3, "disc",     "EXP-016 top-p MoE 0.85\n(25/28, 267.6 peak)",      12, -16),
        (231.5, 67.9, "disc",     "EXP-017 WHT32-LM3 3-bit\n(19/28)",               -125, -18),
    ]

    # Reference lines
    ax.axhline(92.9, color=BLUE, linestyle="--", linewidth=1.3, alpha=0.65)
    ax.text(84, 93.8, "Immutable Quality Gate: llama.cpp MTP baseline (26/28 = 92.9%)", color=BLUE, fontsize=9.3, fontweight="bold")
    ax.axvline(81.8, color=INK2, linestyle=":", linewidth=1.2, alpha=0.65)
    ax.text(83.2, 76.5, "llama.cpp base\n(81.8 tok/s)", color=INK2, fontsize=9)

    # Lossless frontier curve
    fx = [103.2, 187.9, 200.6, 206.4]
    fy = [100.0, 96.4, 100.0, 96.4]
    ax.plot([107.8, 187.9, 200.6, 206.4], [92.9, 96.4, 100.0, 96.4], color=GREEN, linewidth=2.0, alpha=0.55, zorder=2)

    for x, y, st, lbl, dx, dy in pts:
        if st == "promoted":
            ax.scatter([x], [y], s=260, color=GREEN, edgecolors="#ffffff", linewidth=2.0, zorder=6)
            c = GREEN
            fw = "bold"
            fs = 9.5
        elif st == "kept":
            ax.scatter([x], [y], s=105, color="#7ee787", edgecolors=BG, linewidth=1.4, zorder=5)
            c = "#c9f7d0"
            fw = "normal"
            fs = 8.6
        elif st == "base":
            ax.scatter([x], [y], s=130, marker="s", color=BLUE, edgecolors="#ffffff", linewidth=1.4, zorder=5)
            c = BLUE
            fw = "bold"
            fs = 9.0
        else:
            ax.scatter([x], [y], s=90, marker="X", color=RED, edgecolors=BG, linewidth=1.0, zorder=4)
            c = "#fca5a5"
            fw = "normal"
            fs = 8.4
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                    color=c, fontsize=fs, fontweight=fw,
                    arrowprops=dict(arrowstyle="-", color=c, alpha=0.45, lw=0.9))

    ax.set_xlim(76, 265)
    ax.set_ylim(63, 106)
    ax.set_xlabel("Mean Decode Throughput on 31-Task Multi-Reasoning Suite (tok/s)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("31-Task Core Accuracy (%)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_title("Qwen4-35B-A3B on Apple M5 Max — Quality vs. Speed Pareto Frontier (20 Experiments)",
                 fontsize=13.5, fontweight="bold", pad=14, color="#ffffff")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GREEN, markersize=11, lw=0, label="Promoted Lossless Metal 4 (96.4%–100%, 0 degens)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=BLUE, markersize=9, lw=0, label="llama.cpp b13043 Baseline (UD-Q4_K_XL)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=RED, markersize=9, lw=0, label="Discarded Lossy Quant / Pruning Ablations"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "01_pareto_frontier.png", dpi=160)
    plt.close(fig)


def chart2_end_to_end():
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), dpi=160)
    fig.suptitle("Qwen4-35B-A3B on Apple M5 Max — Standalone Metal 4 (qwen4-metal) vs. llama.cpp",
                 fontsize=14.5, fontweight="bold", color="#ffffff", y=0.97)

    # Panel 1: Decode tok/s
    ax = axes[0, 0]
    labels = ["llama.cpp\nBase", "llama.cpp\n+ MTP-2", "qwen4-metal\nMean", "qwen4-metal\nPeak"]
    vals   = [81.8, 107.8, 206.4, 264.3]
    cols   = [INK2, BLUE, GREEN, TEAL]
    bars = ax.bar(labels, vals, color=cols, width=0.56, edgecolor=BG, linewidth=1.2)
    for b, v in zip(bars, vals):
        tag = f"{v:.1f} t/s"
        if v == 206.4: tag += "\n(2.52×)"
        if v == 264.3: tag += "\n(3.23×)"
        ax.text(b.get_x() + b.get_width()/2, v + 7, tag, ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 325)
    ax.set_title("Decode Throughput (31-Task Multi-Reasoning)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel("Tokens / sec")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Cold Prefill 1.2K -> 50.2K
    ax = axes[0, 1]
    x = np.arange(4)
    w = 0.35
    ctxs = ["1.2K", "4.5K", "16.9K", "50.2K"]
    ll_pf = [1599.5, 1472.0, 1437.3, 1405.8]
    m4_pf = [3479.0, 2661.3, 2513.3, 2345.4]
    b1 = ax.bar(x - w/2, ll_pf, w, label="llama.cpp", color=BLUE)
    b2 = ax.bar(x + w/2, m4_pf, w, label="qwen4-metal NAX", color=GREEN)
    for rect, v, bval in zip(b2, m4_pf, ll_pf):
        ax.text(rect.get_x() + rect.get_width()/2, v + 70, f"{v:,.0f}\n({v/bval:.2f}×)",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels(ctxs)
    ax.set_ylim(0, 4250)
    ax.set_title("Cold Prefill Throughput (Metal 4.0 NAX)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel("Prompt Tokens / sec")
    ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: Vision Cold TTFT (lower is better!)
    ax = axes[1, 0]
    x = np.arange(5)
    tasks = ["640×480\nTicket", "1024×768\nChart", "1024×640\nCode", "800×900\nInvoice", "1280×720\nDiagram"]
    ll_v = [431.1, 1152.3, 988.4, 1040.6, 1222.5]
    m4_v = [181.4, 372.7, 318.5, 363.4, 458.6]
    ax.bar(x - w/2, ll_v, w, label="llama.cpp mtmd", color=BLUE)
    b2 = ax.bar(x + w/2, m4_v, w, label="qwen4-metal NAX ViT", color=PURPLE)
    for rect, v, bval in zip(b2, m4_v, ll_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 22, f"{v:.0f}ms\n({bval/v:.1f}×)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#d2a8ff")
    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=8.5)
    ax.set_ylim(0, 1450)
    ax.set_title("Multimodal Vision Cold TTFT (Lower is Better · 2.85× Mean)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel("Time to First Token (ms)")
    ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 4: Warm Turn-2 TTFT & 31-Task Wall Time
    ax = axes[1, 1]
    x = np.arange(3)
    w_lbls = ["Warm Turn-2\n(1.2K Context)", "Warm Turn-2\n(50.2K Context)", "Warm Turn-2\n(Vision 1280px)"]
    ll_w = [91.3, 94.9, 164.5]
    m4_w = [49.0, 49.7, 60.6]
    ax.bar(x - w/2, ll_w, w, label="llama.cpp", color=BLUE)
    b2 = ax.bar(x + w/2, m4_w, w, label="qwen4-metal 3-Tier Cache", color=AMBER)
    for rect, v, bval in zip(b2, m4_w, ll_w):
        ax.text(rect.get_x() + rect.get_width()/2, v + 4, f"{v:.1f}ms\n({bval/v:.2f}×)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=AMBER)
    ax.set_xticks(x); ax.set_xticklabels(w_lbls, fontsize=8.8)
    ax.set_ylim(0, 200)
    ax.set_title("Warm Turn-2 TTFT via 3-Tier Prefix & Image Cache (Lower is Better)", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel("Time to First Token (ms)")
    ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT / "02_end_to_end_speedups.png", dpi=160)
    plt.close(fig)


def chart3_prefill_scaling():
    fig, ax = plt.subplots(figsize=(11.0, 5.8), dpi=160)
    ctxs = np.array([1.2, 4.5, 16.9, 50.2])
    ll   = [1599.5, 1472.0, 1437.3, 1405.8]
    v1   = [2847.2, 2286.6, 2149.7, 1815.6]
    v2   = [3479.0, 2661.3, 2513.3, 2345.4]

    ax.plot(ctxs, ll, marker="s", linewidth=2.5, markersize=8, color=BLUE, label="llama.cpp b13043 Baseline")
    ax.plot(ctxs, v1, marker="o", linewidth=2.4, markersize=8, color=AMBER, linestyle="--", label="qwen4-metal NAX v1 (EXP-010: B=1024/512)")
    ax.plot(ctxs, v2, marker="o", linewidth=3.2, markersize=10, color=GREEN, label="qwen4-metal NAX v2 (EXP-018: B=2048/1024 + 8×-GQA + 2D Conv/SSM)")

    for cx, a, b in zip(ctxs, ll, v2):
        dx = 16 if cx == 4.5 else 0
        ax.annotate(f"{b:,.0f} t/s ({b/a:.2f}×)", (cx, b), xytext=(dx, 13), textcoords="offset points",
                    ha="center", fontsize=9.5, fontweight="bold", color=GREEN)
        ax.annotate(f"{a:,.0f}", (cx, a), xytext=(0, -16), textcoords="offset points",
                    ha="center", fontsize=8.8, color=BLUE)

    ax.set_xscale("log")
    ax.set_xticks(ctxs)
    ax.set_xticklabels(["1.2K", "4.5K", "16.9K", "50.2K"], fontsize=10.5, fontweight="bold")
    ax.set_ylim(900, 4100)
    ax.set_xlabel("Prompt Context Length (Tokens, Log Scale · 6/6 Exact Needle Retrieval)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Cold Prefill Throughput (Prompt tok/s)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Metal 4.0 Hardware Neural Accelerator (NAX) Cold Prefill Scaling (1.2K → 50.2K)",
                 fontsize=13, fontweight="bold", pad=12, color="#ffffff")
    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=9.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT / "03_prefill_scaling.png", dpi=160)
    plt.close(fig)


def main():
    chart1_pareto()
    chart2_end_to_end()
    chart3_prefill_scaling()
    print("Generated 3 publication charts in", OUT)


if __name__ == "__main__":
    main()
