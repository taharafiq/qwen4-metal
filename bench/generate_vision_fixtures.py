#!/usr/bin/env python3
"""Generate deterministic, crisp PNG test fixtures for Qwen4 multimodal vision evaluation."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "vision_fixtures"
OUT.mkdir(parents=True, exist_ok=True)


def get_font(size: int, mono: bool = False):
    candidates = (
        ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf"]
        if mono
        else ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_ticket():
    im = Image.new("RGB", (640, 480), "#f8fafc")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([32, 32, 608, 448], radius=18, fill="#ffffff", outline="#0f172a", width=3)
    d.rectangle([32, 32, 608, 112], fill="#0f172a")
    d.text((58, 56), "PACIFIC EXPRESS BOARDING PASS", fill="#ffffff", font=get_font(26))
    d.text((58, 145), "PASSENGER: ELENA VANCE", fill="#334155", font=get_font(22))
    d.text((58, 195), "TRAIN NUMBER:", fill="#64748b", font=get_font(18))
    d.text((240, 190), "QX-749", fill="#0969da", font=get_font(30, mono=True))
    d.text((58, 255), "DEPARTURE GATE:", fill="#64748b", font=get_font(18))
    d.text((240, 250), "B14", fill="#1a7f37", font=get_font(30, mono=True))
    d.text((58, 315), "ACCESS CODE:", fill="#64748b", font=get_font(18))
    d.text((240, 310), "KESTREL-904", fill="#b91c1c", font=get_font(30, mono=True))
    d.text((58, 385), "SEAT: 12A  |  CAR: 04  |  DEPARTS 08:45 PST", fill="#475569", font=get_font(18, mono=True))
    im.save(OUT / "01_ticket_640x480.png")


def make_bar_chart():
    im = Image.new("RGB", (1024, 768), "#ffffff")
    d = ImageDraw.Draw(im)
    d.text((64, 36), "Q4 Cluster Throughput by Region (Requests / Sec)", fill="#0f172a", font=get_font(32))
    d.text((64, 80), "Measured peak sustained load across five production clusters", fill="#475569", font=get_font(20))
    bars = [
        ("US-West", 412, "#0969da"),
        ("US-East", 585, "#2563eb"),
        ("EU-Central", 340, "#7c3aed"),
        ("AP-Tokyo", 498, "#059669"),
        ("SA-East", 227, "#d97706"),
    ]
    x0, y0, x1, y1 = 100, 160, 960, 640
    d.line([(x0, y1), (x1, y1)], fill="#334155", width=3)
    d.line([(x0, y0), (x0, y1)], fill="#334155", width=3)
    for tick in (0, 200, 400, 600):
        yy = y1 - int(tick / 650 * (y1 - y0))
        d.line([(x0, yy), (x1, yy)], fill="#e2e8f0", width=1)
        d.text((40, yy - 10), str(tick), fill="#64748b", font=get_font(18, mono=True))
    bw = 110
    gap = 56
    for i, (label, val, col) in enumerate(bars):
        bx = x0 + 48 + i * (bw + gap)
        bh = int(val / 650 * (y1 - y0))
        d.rectangle([bx, y1 - bh, bx + bw, y1], fill=col)
        d.text((bx + 26, y1 - bh - 34), str(val), fill="#0f172a", font=get_font(24, mono=True))
        d.text((bx + 8, y1 + 18), label, fill="#1e293b", font=get_font(20))
    im.save(OUT / "02_chart_1024x768.png")


def make_code_screenshot():
    im = Image.new("RGB", (1024, 640), "#0f172a")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 1024, 54], fill="#1e293b")
    d.text((28, 14), "binary_search.py — Bug Audit", fill="#e2e8f0", font=get_font(22, mono=True))
    lines = [
        " 1  def first_ge(arr: list[int], target: int) -> int:",
        " 2      lo, hi = 0, len(arr) - 1",
        " 3      while lo < hi:",
        " 4          mid = (lo + hi) // 2",
        " 5          if arr[mid] < target:",
        " 6              lo = mid + 1",
        " 7          else:",
        " 8              hi = mid",
        " 9      return lo",
        "",
        "11  # Example call:",
        "12  # arr = [2, 4, 6, 8], target = 10",
        "13  # Expected return value when target > all elements: 4 (len(arr))",
        "14  # Actual return value of the buggy code above: ???",
    ]
    f = get_font(22, mono=True)
    y = 84
    for ln in lines:
        col = "#94a3b8" if "#" in ln else "#f8fafc"
        if "hi = 0" in ln or "len(arr) - 1" in ln:
            col = "#fbbf24"
        d.text((32, y), ln, fill=col, font=f)
        y += 36
    im.save(OUT / "03_code_1024x640.png")


def make_invoice():
    im = Image.new("RGB", (800, 900), "#ffffff")
    d = ImageDraw.Draw(im)
    d.text((48, 40), "ORBITAL HARDWARE LABS — INVOICE #INV-8824", fill="#0f172a", font=get_font(28))
    d.line([(48, 92), (752, 92)], fill="#0f172a", width=2)
    rows = [
        ("Item", "Qty", "Unit Price", "Subtotal"),
        ("M5 Thermal Pad Kit", "3", "$24.00", "$72.00"),
        ("Thunderbolt 5 Cable 2m", "2", "$65.00", "$130.00"),
        ("NVMe Enclosure 80Gbps", "1", "$189.00", "$189.00"),
        ("USB-C Power Meter", "4", "$18.50", "$74.00"),
    ]
    xs = [52, 420, 510, 650]
    y = 124
    for r_i, row in enumerate(rows):
        font = get_font(22, mono=(r_i > 0))
        col = "#0f172a" if r_i == 0 else "#1e293b"
        for c_i, cell in enumerate(row):
            d.text((xs[c_i], y), cell, fill=col, font=font)
        if r_i == 0:
            d.line([(48, y + 36), (752, y + 36)], fill="#94a3b8", width=2)
            y += 56
        else:
            y += 64
    d.line([(48, y + 12), (752, y + 12)], fill="#0f172a", width=2)
    d.text((420, y + 36), "SHIPPING:", fill="#475569", font=get_font(22))
    d.text((650, y + 36), "$15.00", fill="#0f172a", font=get_font(22, mono=True))
    d.text((420, y + 84), "DISCOUNT:", fill="#475569", font=get_font(22))
    d.text((640, y + 84), "-$30.00", fill="#1a7f37", font=get_font(22, mono=True))
    d.text((420, y + 140), "TOTAL DUE:", fill="#0f172a", font=get_font(26))
    d.text((636, y + 138), "$450.00", fill="#0969da", font=get_font(28, mono=True))
    d.text((52, 760), "Payment Terms: NET-30  |  Routing Ref: AX-4410", fill="#64748b", font=get_font(18, mono=True))
    im.save(OUT / "04_invoice_800x900.png")


def make_diagram():
    im = Image.new("RGB", (1280, 720), "#ffffff")
    d = ImageDraw.Draw(im)
    d.text((56, 36), "Qwen4-35B-A3B Hybrid Block Topology (Repeated 10x = 40 Layers)", fill="#0f172a", font=get_font(32))
    d.text((56, 82), "3:1 Gated DeltaNet to Qwen Sparse Attention ratio + Layer-2 Engram PLE + 1-Layer MTP", fill="#475569", font=get_font(20))
    boxes = [
        (60, 180, 290, 390, "#eef5fd", "#0969da", "Layer 1-3", "Gated DeltaNet", "16 QK / 32 V", "State: 2 MB/L"),
        (350, 180, 580, 390, "#f5f3ff", "#7c3aed", "Layer 4", "Qwen Sparse Attn", "16 Q / 2 KV", "Budget: 2048"),
        (640, 180, 910, 390, "#ecfdf5", "#059669", "Every Layer", "256-Expert MoE", "Top-8 + 1 Shared", "FF_EXP = 512"),
        (970, 180, 1220, 390, "#fff7ed", "#d97706", "Output / Draft", "248K LM + MTP", "1-Layer MTP Head", "D = 2048"),
    ]
    for x0, y0, x1, y1, bg, fg, k, t, s1, s2 in boxes:
        d.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=bg, outline=fg, width=3)
        d.text((x0 + 20, y0 + 22), k, fill=fg, font=get_font(18, mono=True))
        d.text((x0 + 20, y0 + 58), t, fill="#0f172a", font=get_font(24))
        d.text((x0 + 20, y0 + 114), s1, fill="#334155", font=get_font(20, mono=True))
        d.text((x0 + 20, y0 + 150), s2, fill="#334155", font=get_font(20, mono=True))
    for ax in (294, 584, 914):
        d.line([(ax, 285), (ax + 50, 285)], fill="#334155", width=4)
        d.polygon([(ax + 52, 285), (ax + 38, 275), (ax + 38, 295)], fill="#334155")
    d.rounded_rectangle([60, 455, 1220, 620], radius=16, fill="#f8fafc", outline="#94a3b8", width=2)
    d.text((92, 480), "AUXILIARY SUBSYSTEMS", fill="#475569", font=get_font(18, mono=True))
    d.text((92, 518), "• Layer-2 Engram PLE: 10,000,000 n-gram table (8 heads, O(1) lookup)", fill="#0f172a", font=get_font(22))
    d.text((92, 560), "• Vision Tower (mmproj): 27-layer ViT (D=1152, patch=16, 2x2 merge → D=2048)", fill="#0f172a", font=get_font(22))
    im.save(OUT / "05_diagram_1280x720.png")


if __name__ == "__main__":
    make_ticket()
    make_bar_chart()
    make_code_screenshot()
    make_invoice()
    make_diagram()
    for p in sorted(OUT.glob("*.png")):
        im = Image.open(p)
        print(f"Generated {p.name}: {im.width}x{im.height} ({p.stat().st_size:,} bytes)")
