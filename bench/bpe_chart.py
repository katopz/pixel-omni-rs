#!/usr/bin/env python3
"""Render bench/bpe_results.csv (corpus,lane,pixel_Bps,bpe_Bps,speedup) to
light/dark SVG dumbbell charts: per lane, the BPE-baseline dot and the
pixel-omni-rs dot on ONE log-scale throughput axis, so the gap between the two
dots IS the speedup (labelled at the right). Stdlib only:
    python3 bench/bpe_chart.py bench/bpe_results.csv bench/ "<subtitle>"
"""
import csv
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

# Rust orange (#F74C00) for pixel-omni-rs; the baseline takes the reference
# palette's violet (validated against both surfaces with the orange: CVD ΔE
# 31 light / 28 dark). Blue stays reserved for Python/PyTorch.
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", pixel="#F74C00", bpe="#6a4ce2"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", pixel="#F74C00", bpe="#9887ef"),
}
UNITS = [(1e9, "GB/s"), (1e6, "MB/s"), (1e3, "KB/s"), (1, "B/s")]


def human(v):
    for scale, unit in UNITS:
        if v >= scale:
            x = v / scale
            return f"{x:.3g} {unit}"
    return f"{v:.3g} B/s"


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    groups = []
    for r in rows:
        if not groups or groups[-1][0] != r["corpus"]:
            groups.append((r["corpus"], []))
        groups[-1][1].append((r["lane"], float(r["pixel_Bps"]), float(r["bpe_Bps"]), r["speedup"]))
    return groups


def render(groups, theme, subtitle):
    t = THEMES[theme]
    W, label_w, right_w = 940, 210, 70
    top, row_h, group_gap = 112, 30, 18
    n_rows = sum(len(g[1]) for g in groups)
    H = top + n_rows * row_h + (len(groups) - 1) * group_gap + 78
    x0, x1 = label_w, W - right_w
    lo = 10 ** math.floor(math.log10(min(min(b for _, _, b, _ in g[1]) for g in groups)))
    hi = 10 ** math.ceil(math.log10(max(max(p for _, p, _, _ in g[1]) for g in groups)))
    lx = lambda v: x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         f'aria-label="pixel-omni-rs vs its byte-level BPE baseline: throughput per lane and corpus, log scale">',
         f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
         f'<text x="20" y="32" font-size="18" font-weight="600" fill="{t["ink"]}">'
         f'Throughput per lane: pixel packing vs a byte-level BPE baseline</text>',
         f'<text x="20" y="54" font-size="13" fill="{t["ink2"]}">{escape(subtitle)}</text>']
    # legend (two series): dot + name, text in ink tokens
    lgx = 20
    for key, name in (("pixel", "pixel-omni-rs"), ("bpe", "BPE baseline (this repo's Rust byte-level BPE)")):
        o.append(f'<circle cx="{lgx + 6}" cy="78" r="6" fill="{t[key]}"/>')
        o.append(f'<text x="{lgx + 18}" y="82.5" font-size="13" fill="{t["ink"]}">{escape(name)}</text>')
        lgx += 18 + 7.2 * len(name) + 28
    # decade grid + axis labels (recessive)
    plot_top, plot_bot = top - 14, H - 72
    d = lo
    while d <= hi * 1.0001:
        x = lx(d)
        o.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bot}" stroke="{t["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{plot_bot + 18}" font-size="12" text-anchor="middle" fill="{t["ink2"]}">{human(d)}</text>')
        d *= 10
    o.append(f'<line x1="{x0}" y1="{plot_bot}" x2="{x1}" y2="{plot_bot}" stroke="{t["axis"]}" stroke-width="1"/>')
    o.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{plot_bot + 38}" font-size="12" text-anchor="middle" '
             f'fill="{t["ink2"]}">bytes per second (log scale; the gap between the dots is the speedup)</text>')
    o.append(f'<text x="{W - 20}" y="{plot_top - 4}" font-size="12" text-anchor="end" fill="{t["ink2"]}">speedup</text>')
    # the caveat travels with the figure
    o.append(f'<text x="20" y="{H - 14}" font-size="12" fill="{t["ink2"]}">Baseline = this repo\'s dependency-free byte-level BPE, '
             f'not Hugging Face tokenizers: the ratios are not comparable to upstream\'s published numbers.</text>')
    y = top
    for corpus, lanes in groups:
        o.append(f'<text x="20" y="{y + 4}" font-size="13" font-weight="600" fill="{t["ink"]}">{escape(corpus)}</text>')
        for lane, px, bpe, sp in lanes:
            cy = y + 4 - 4.5
            o.append(f'<text x="{label_w - 16}" y="{y + 4}" font-size="13" text-anchor="end" fill="{t["ink2"]}">{escape(lane)}</text>')
            xa, xb = lx(bpe), lx(px)
            o.append(f'<line x1="{xa:.1f}" y1="{cy:.1f}" x2="{xb:.1f}" y2="{cy:.1f}" stroke="{t["ink2"]}" stroke-width="2" stroke-opacity="0.55"/>')
            for xv, key, val, who in ((xa, "bpe", bpe, "BPE baseline"), (xb, "pixel", px, "pixel-omni-rs")):
                o.append(f'<g><title>{escape(f"{corpus} · {lane} · {who}: {human(val)}")}</title>'
                         f'<circle cx="{xv:.1f}" cy="{cy:.1f}" r="6" fill="{t[key]}" stroke="{t["bg"]}" stroke-width="2"/></g>')
            o.append(f'<text x="{W - 20}" y="{y + 4}" font-size="13" font-weight="600" text-anchor="end" fill="{t["ink"]}">{escape(sp)}×</text>')
            y += row_h
        y += group_gap
    o.append("</svg>")
    return "\n".join(o)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    groups = load(sys.argv[1])
    out = Path(sys.argv[2])
    for theme in THEMES:
        (out / f"bpe-{theme}.svg").write_text(render(groups, theme, sys.argv[3]), encoding="utf-8")
        print(f"wrote {out / f'bpe-{theme}.svg'}")


if __name__ == "__main__":
    main()
