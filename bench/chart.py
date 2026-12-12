#!/usr/bin/env python3
"""Render bench/results.csv (arm,round,real,user,sys) to light/dark SVG bar charts.

Two small multiples on separate axes (never a dual axis): wall-clock seconds and
CPU seconds (user + sys). Each bar is the median over the interleaved rounds;
shorter is faster. Stdlib only:
    python3 bench/chart.py bench/results.csv bench/ "<subtitle>"
"""
import csv
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ARMS = [  # (csv arm, label, is_rust)
    ("pytorch_demo", "PyTorch demo (upstream, 2 threads)", False),
    ("rust_demo", "pixel-omni-rs demo, NEON (default)", True),
    ("rust_accel_demo", "pixel-omni-rs demo + Accelerate GEMM", True),
]
THEMES = {
    # Python blue (#3776AB) for PyTorch, Rust orange (#F74C00) for the port.
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6",
                  rust="#F74C00", rust_edge=None, torch="#3776AB"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#333333",
                 rust="#F74C00", rust_edge=None, torch="#3776AB"),
}


def medians(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}
    for arm, _, _ in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue  # e.g. no Accelerate arm off macOS
        out[arm] = (statistics.median(float(r["real"]) for r in rs),
                    statistics.median(float(r["user"]) + float(r["sys"]) for r in rs), len(rs))
    if "pytorch_demo" not in out:
        raise SystemExit("results need the pytorch baseline rows")
    return out


def bar(x, y, w, h, fill, r=4, edge=None):
    # square at the baseline (left), 4px rounded data end (right)
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"'
            + (f' stroke="{edge}" stroke-width="1.5"' if edge else "") + "/>")


def render(m, theme, subtitle):
    t = THEMES[theme]
    arms = [a for a in ARMS if a[0] in m]
    W, label_w, panel_w, gap = 940, 250, 230, 40
    bar_h, row_h, top = 20, 34, 92
    H = top + row_h * len(arms) + 46
    base = m["pytorch_demo"]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         f'aria-label="pixel-omni-rs vs PyTorch: median demo-training wall-clock and CPU seconds per arm">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         f'<text x="20" y="30" font-size="17" font-weight="600" fill="{t["ink"]}">PixelOmni demo: 400-step training run (273,859 params, seed 42)</text>',
         f'<text x="20" y="52" font-size="12.5" fill="{t["ink2"]}">{escape(subtitle)}</text>']
    for pi, (title, idx) in enumerate((("Wall-clock seconds", 0), ("CPU seconds (user + sys)", 1))):
        x0 = 20 + label_w + pi * (panel_w + gap + 60)
        vmax = max(v[idx] for v in m.values()) * 1.12
        o.append(f'<text x="{x0}" y="{top - 16}" font-size="12.5" font-weight="600" fill="{t["ink"]}">{title} · shorter is faster</text>')
        for tick in range(0, int(vmax) + 1, 10 if vmax > 25 else 5):
            gx = x0 + panel_w * tick / vmax
            o.append(f'<line x1="{gx:.1f}" y1="{top - 6}" x2="{gx:.1f}" y2="{top + row_h * len(arms) - 8}" stroke="{t["grid"]}" stroke-width="1"/>')
            o.append(f'<text x="{gx:.1f}" y="{top + row_h * len(arms) + 8}" font-size="11" fill="{t["ink2"]}" text-anchor="middle">{tick}</text>')
        for ai, (arm, label, rust) in enumerate(arms):
            y = top + ai * row_h
            v = m[arm][idx]
            # py rows carry wall-only training_seconds (user/sys 0) — bar ~0
            w = (panel_w * v / vmax) if (v or idx == 0) else 0.0
            speed = base[idx] / v if v else 0.0
            note = "baseline" if arm == "pytorch_demo" else f"{speed:.2f}× vs PyTorch"
            if pi == 0:
                o.append(f'<text x="{x0 - 12}" y="{y + bar_h / 2 + 4.5}" font-size="12.5" fill="{t["ink"]}" text-anchor="end">{escape(label)}</text>')
            o.append(f'<g><title>{escape(label)}: {v:.2f} s median ({note}, n={m[arm][2]})</title>'
                     + bar(x0, y, w, bar_h, t["rust"] if rust else t["torch"],
                           edge=t["rust_edge"] if rust else None) + "</g>")
            val = f"{v:.1f}s"
            o.append(f'<text x="{x0 + w + 6:.1f}" y="{y + bar_h / 2 + 4.5}" font-size="12" fill="{t["ink"]}">{val}</text>')
            if arm != "pytorch_demo" and speed:
                rx = x0 + w + 6 + len(val) * 7.2 + 8
                o.append(f'<text x="{rx:.1f}" y="{y + bar_h / 2 + 4.5}" font-size="11.5" fill="{t["ink2"]}">{speed:.2f}×</text>')
    o.append(f'<text x="20" y="{H - 12}" font-size="11" fill="{t["ink2"]}">Median of interleaved runs. × = PyTorch time ÷ arm time (above 1 = faster). Raw rows: bench/results.csv</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    src, outdir, subtitle = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    m = medians(src)
    for theme in THEMES:
        (outdir / f"chart-{theme}.svg").write_text(render(m, theme, subtitle), encoding="utf-8")
    for arm, _, _ in [a for a in ARMS if a[0] in m]:
        print(f"{arm:22s} wall {m[arm][0]:6.2f}  cpu {m[arm][1]:6.2f}  n={m[arm][2]}")
