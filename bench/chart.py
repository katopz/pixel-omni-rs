"""Render a demo CSV (arm,round,loop_s,real,user,sys — e.g. bench/h2h/bmo-20261213/demo_loop.csv) to SVG bar charts.

The compared quantity is the TRAINING-LOOP seconds of the 400-step demo on both
sides: upstream's omni_demo.py reports only its own `training_seconds` (the loop,
excluding interpreter start + evals), so the port's `training_seconds` line is the
like-for-like figure. The port's whole-process wall time (`real`) is shown as a
note — it is strictly larger, so quoting it is conservative.

Usage:
    python3 bench/chart.py bench/h2h/bmo-20261213/demo_loop.csv bench/ "<subtitle>"          # README pair
    python3 bench/chart.py bench/h2h/bmo-20261213/demo_loop.csv bench/ "<subtitle>" --card   # 1600x900 social card
"""
import csv
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ARMS = [  # (csv arm, label, is_rust)
    ("pytorch_demo", "PyTorch CPU (upstream script)", False),
    ("rust_demo", "pixel-omni-rs · NEON (default)", True),
    ("rust_accel_demo", "pixel-omni-rs · Accelerate GEMM", True),
]
THEMES = {
    # Python blue (#3776AB) for PyTorch, Rust orange (#F74C00) for the port.
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6",
                  rust="#F74C00", torch="#3776AB"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#333333",
                 rust="#F74C00", torch="#3776AB"),
}
FONT = "-apple-system, Segoe UI, Helvetica, Arial, sans-serif"


def medians(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = {}
    for arm, _, _ in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue  # e.g. no Accelerate arm off macOS
        real = [float(r["real"]) for r in rs if r.get("real")]
        # older CSVs (arm,round,real,user,sys) carry no loop column: fall back to real
        key = "loop_s" if "loop_s" in rs[0] else "real"
        out[arm] = (statistics.median(float(r[key]) for r in rs),
                    statistics.median(real) if real else None, len(rs))
    if "pytorch_demo" not in out:
        raise SystemExit("results need the pytorch baseline rows")
    return out


def bar(x, y, w, h, fill, r=4):
    # square at the baseline (left), rounded data end (right)
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def render(m, theme, subtitle, card=False):
    t = THEMES[theme]
    arms = [a for a in ARMS if a[0] in m]
    base = m["pytorch_demo"][0]
    best = min(m[a][0] for a, _, rust in arms if rust)
    # geometry: README strip vs 16:9 card (everything scales by s)
    if card:
        W, H, s = 1600, 900, 2.0
        label_w, top, row_h, bar_h = 600, 330, 150, 96
    else:
        W, s = 940, 1.0
        label_w, top, row_h, bar_h = 250, 96, 40, 24
        H = top + row_h * len(arms) + 50
    x0 = 40 * s / (2 if card else 1) + label_w
    panel_w = W - x0 - (260 if card else 150)
    vmax = base * 1.05
    title = (f"Same model, {base / best:.1f}× faster than PyTorch" if card
             else "PixelOmni demo: 400-step training loop (seed 42)")
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-label="pixel-omni-rs vs PyTorch: median 400-step demo '
         f'training-loop seconds per arm">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>']
    if card:
        o += [f'<text x="80" y="130" font-size="64" font-weight="700" fill="{t["ink"]}">{escape(title)}</text>',
              f'<text x="80" y="190" font-size="30" fill="{t["ink2"]}">PixelOmni, ported to Rust (zero dependencies) · '
              f'400-step training run · lower is faster</text>',
              f'<text x="80" y="236" font-size="24" fill="{t["ink2"]}">{escape(subtitle)}</text>']
    else:
        o += [f'<text x="20" y="30" font-size="17" font-weight="600" fill="{t["ink"]}">{escape(title)}</text>',
              f'<text x="20" y="52" font-size="12.5" fill="{t["ink2"]}">{escape(subtitle)}</text>',
              f'<text x="{x0}" y="{top - 14}" font-size="12.5" font-weight="600" fill="{t["ink"]}">'
              f'Training-loop seconds (median) · shorter is faster</text>']
    fs_label, fs_val, fs_x = (34, 40, 30) if card else (12.5, 12.5, 11.5)
    for ai, (arm, label, rust) in enumerate(arms):
        y = top + ai * row_h
        v, real, n = m[arm]
        w = panel_w * v / vmax
        lx = x0 - (24 if card else 12)
        o.append(f'<text x="{lx}" y="{y + bar_h / 2 + fs_label * 0.36}" font-size="{fs_label}" '
                 f'fill="{t["ink"]}" text-anchor="end">{escape(label)}</text>')
        tip = f"{label}: {v:.2f} s training loop (median, n={n})"
        if real is not None:
            tip += f"; whole process {real:.2f} s"
        o.append(f'<g><title>{escape(tip)}</title>{bar(x0, y, w, bar_h, t["rust"] if rust else t["torch"], 8 if card else 4)}</g>')
        val = f"{v:.2f}s"
        vx = x0 + w + (16 if card else 6)
        o.append(f'<text x="{vx:.1f}" y="{y + bar_h / 2 + fs_val * 0.36}" font-size="{fs_val}" '
                 f'font-weight="600" fill="{t["ink"]}">{val}</text>')
        if rust:
            o.append(f'<text x="{vx + len(val) * fs_val * 0.6 + (18 if card else 8):.1f}" '
                     f'y="{y + bar_h / 2 + fs_x * 0.36}" font-size="{fs_x}" font-weight="700" '
                     f'fill="{t["rust"]}">{base / v:.1f}×</text>')
    foot = ("github.com/katopz/pixel-omni-rs · PyTorch: upstream examples/omni_demo.py, unmodified · "
            "both sides time the training loop only" if card else
            "× = PyTorch loop time ÷ arm loop time. Both sides time the training loop only "
            "(upstream's own training_seconds). Raw rows: bench/h2h/bmo-20261213/")
    o.append(f'<text x="{80 if card else 20}" y="{H - (50 if card else 14)}" font-size="{22 if card else 11}" '
             f'fill="{t["ink2"]}">{escape(foot)}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    src, outdir, subtitle = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    card = "--card" in sys.argv[4:]
    m = medians(src)
    for theme in THEMES:
        name = f"card-{theme}.svg" if card else f"chart-{theme}.svg"
        (outdir / name).write_text(render(m, theme, subtitle, card), encoding="utf-8")
    for arm, _, _ in [a for a in ARMS if a[0] in m]:
        loop, real, n = m[arm]
        print(f"{arm:18s} loop {loop:6.3f}  real {real if real is not None else '-':>6}  n={n}")
