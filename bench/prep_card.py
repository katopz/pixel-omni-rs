"""Input-preparation card: pixel packing vs a BPE tokenizer, from one head-to-head run.

Reads the raw run directory written by the head-to-head (upstream's
benchmarks/throughput.py JSONs `py_*.json` + this port's `port_*.log`) and renders:

  <dir>/prep.csv                 corpus,arm,bytes_per_s (medians across runs)
  <out>/prep-{light,dark}.svg    README chart
  <out>/prep-card-{light,dark}.svg  1600x900 social card (convert to PNG with rsvg-convert)

Arms (all on the same box, same corpora, same 2-thread posture):
  rust_pixel   this port's `pack` lane (UTF-8 bytes -> RGB triples, Rust)
  py_pixel     upstream PixelOmni's `pack` lane (the same packing, Python/PyTorch)
  rust_bpe     this port's byte-level BPE `pack` lane (Rust, dependency-free)
  hf_bpe       upstream's BPE baseline `pack` lane: Hugging Face `tokenizers`
               encode, called from Python (per-call binding overhead included)

Usage: python3 bench/prep_card.py bench/h2h/bmo-20261213 bench "<subtitle>"
"""
import glob
import json
import math
import re
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

CORPORA = [("python", "Python code"), ("ja_en", "Japanese+English")]
ARMS = [  # key, label, colour key
    ("rust_pixel", "pixel-omni-rs packing (Rust)", "rust"),
    ("py_pixel", "PixelOmni packing (upstream, Python)", "torch"),
    ("rust_bpe", "byte-level BPE encode (this repo, Rust)", "bpe2"),
    ("hf_bpe", "Hugging Face tokenizers encode (via Python)", "bpe"),
]
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e6e6e6",
                  rust="#F74C00", torch="#3776AB", bpe="#6a4ce2", bpe2="#a99cf0"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#333333",
                 rust="#F74C00", torch="#3776AB", bpe="#9887ef", bpe2="#5e54a0"),
}
FONT = "-apple-system, Segoe UI, Helvetica, Arial, sans-serif"


def collect(run_dir):
    run = Path(run_dir)
    vals = {(c, a): [] for c, _ in CORPORA for a, _, _ in ARMS}
    steps = {}
    for f in sorted(glob.glob(str(run / "py_*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        for c, _ in CORPORA:
            case = d["cases"][c]
            vals[(c, "py_pixel")].append(case["pack"]["pixel"]["bytes_per_s"])
            vals[(c, "hf_bpe")].append(case["pack"]["bpe"]["bytes_per_s"])
            steps[c] = case["source_steps"]
    for f in sorted(glob.glob(str(run / "port_*.log"))):
        block = -1
        for line in open(f, encoding="utf-8"):
            m = re.match(r"^pack\s+pixel\s+(\d+) B/s\s+bpe\s+(\d+) B/s", line)
            if m:
                block += 1
                c = CORPORA[block][0]
                vals[(c, "rust_pixel")].append(float(m.group(1)))
                vals[(c, "rust_bpe")].append(float(m.group(2)))
    med = {}
    for k, v in vals.items():
        if not v:
            raise SystemExit(f"no samples for {k} in {run_dir}")
        med[k] = statistics.median(v)
    n = min(len(v) for v in vals.values())
    return med, steps, n


def human(bps):
    for unit, scale in (("GB/s", 1e9), ("MB/s", 1e6), ("KB/s", 1e3)):
        if bps >= scale:
            return f"{bps / scale:.3g} {unit}"
    return f"{bps:.0f} B/s"


def bar(x, y, w, h, fill, r=4):
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>')


def render(med, steps, n, theme, subtitle, card):
    t = THEMES[theme]
    s = 2.0 if card else 1.0
    W = 1600 if card else 940
    label_w = 560 if card else 300
    x0 = (80 if card else 20) + label_w
    panel_w = W - x0 - (300 if card else 170)
    bar_h, row_h, grp_gap = (34, 46, 40) if card else (16, 22, 22)
    top = 290 if card else 92
    H = 900 if card else top + len(CORPORA) * (len(ARMS) * row_h + grp_gap) + 40
    lo, hi = 1e6, 1e11  # log axis 1 MB/s .. 100 GB/s
    sx = lambda v: panel_w * (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    hf = {c: med[(c, "hf_bpe")] for c, _ in CORPORA}
    best = [med[(c, "rust_pixel")] / hf[c] for c, _ in CORPORA]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-label="Input preparation throughput: pixel packing vs BPE '
         f'tokenizers, log scale">', f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>']
    fewer = [steps[c][1] / steps[c][0] for c, _ in CORPORA]
    shorter = f"{min(fewer):.1f}–{max(fewer):.1f}× fewer sequence positions"
    if card:
        o += [f'<text x="80" y="120" font-size="60" font-weight="700" fill="{t["ink"]}">No tokenizer: input prep '
              f'{round(min(best), -1):,.0f}–{round(max(best), -1):,.0f}× faster</text>',
              f'<text x="80" y="176" font-size="28" fill="{t["ink2"]}">than Hugging Face tokenizers · and '
              f'{shorter} for the same 6 KB of text</text>',
              f'<text x="80" y="220" font-size="22" fill="{t["ink2"]}">{escape(subtitle)}</text>']
    else:
        o += [f'<text x="20" y="30" font-size="17" font-weight="600" fill="{t["ink"]}">Input preparation: '
              f'pixel packing vs BPE tokenizers (bytes/s, log scale)</text>',
              f'<text x="20" y="52" font-size="12.5" fill="{t["ink2"]}">{escape(subtitle)}</text>']
    # grid
    y_end = top + len(CORPORA) * (len(ARMS) * row_h + grp_gap) - grp_gap
    for e in range(6, 12):
        gx = x0 + sx(10 ** e)
        lab = {6: "1 MB/s", 7: "10 MB/s", 8: "100 MB/s", 9: "1 GB/s", 10: "10 GB/s", 11: "100 GB/s"}[e]
        o.append(f'<line x1="{gx:.1f}" y1="{top - 10 * s}" x2="{gx:.1f}" y2="{y_end:.1f}" stroke="{t["grid"]}"/>')
        o.append(f'<text x="{gx:.1f}" y="{y_end + 18 * s:.1f}" font-size="{11 * s}" fill="{t["ink2"]}" '
                 f'text-anchor="middle">{lab}</text>')
    y = top
    fs = 12.5 * s if not card else 24
    for c, cname in CORPORA:
        o.append(f'<text x="{80 if card else 20}" y="{y + bar_h * 0.75:.1f}" font-size="{fs}" font-weight="700" '
                 f'fill="{t["ink"]}">{cname}</text>')
        for a, label, col in ARMS:
            v = med[(c, a)]
            w = max(sx(v), 2)
            o.append(f'<text x="{x0 - 14 * s / (2 if card else 1):.1f}" y="{y + bar_h * 0.72:.1f}" '
                     f'font-size="{(11.5 if not card else 21)}" fill="{t["ink"]}" text-anchor="end">'
                     f'{escape(label)}</text>')
            o.append(f'<g><title>{escape(cname)} · {escape(label)}: {human(v)} (median of {n} runs)</title>'
                     + bar(x0, y, w, bar_h, t[col], 6 if card else 3) + "</g>")
            ratio = v / hf[c]
            note = human(v) + ("" if a == "hf_bpe" else f"  {ratio:,.0f}×")
            o.append(f'<text x="{x0 + w + 8 * s / (2 if card else 1):.1f}" y="{y + bar_h * 0.72:.1f}" '
                     f'font-size="{(11.5 if not card else 21)}" font-weight="600" '
                     f'fill="{t["rust"] if a == "rust_pixel" else t["ink"]}">{note}</text>')
            y += row_h
        y += grp_gap
    foot = ("× = arm ÷ Hugging Face tokenizers. Packing is a byte→RGB transform, not a learned "
            "tokenizer; the HF arm includes Python call overhead (6 KB batches). Raw: bench/h2h/")
    if card:
        for i, line in enumerate(("github.com/katopz/pixel-omni-rs · × = arm ÷ Hugging Face tokenizers · "
                                  "same box, same corpora",
                                  "Packing is a byte→RGB transform, not a learned tokenizer; the HF arm "
                                  "includes Python call overhead (6 KB batches)")):
            o.append(f'<text x="80" y="{H - 74 + 32 * i}" font-size="20" fill="{t["ink2"]}">{escape(line)}</text>')
    else:
        o.append(f'<text x="20" y="{H - 12}" font-size="10.5" fill="{t["ink2"]}">{escape(foot)}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    run_dir, outdir, subtitle = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    med, steps, n = collect(run_dir)
    with open(Path(run_dir) / "prep.csv", "w", encoding="utf-8") as f:
        f.write("corpus,arm,bytes_per_s\n")
        for c, _ in CORPORA:
            for a, _, _ in ARMS:
                f.write(f"{c},{a},{med[(c, a)]:.0f}\n")
    for theme in THEMES:
        (outdir / f"prep-{theme}.svg").write_text(render(med, steps, n, theme, subtitle, False), encoding="utf-8")
        (outdir / f"prep-card-{theme}.svg").write_text(render(med, steps, n, theme, subtitle, True), encoding="utf-8")
    for c, _ in CORPORA:
        hf = med[(c, "hf_bpe")]
        print(c, "  ".join(f"{a} {human(med[(c, a)])} ({med[(c, a)] / hf:,.1f}x)" for a, _, _ in ARMS),
              "steps pixel/bpe", steps[c])
