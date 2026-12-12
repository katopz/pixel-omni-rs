#!/usr/bin/env python3
"""Medians across process-level runs of bench/run.sh -> markdown table.

Rust lanes come from target/release/pixel-omni bench stdout ("pack pixel N B/s");
PyTorch lanes from the unmodified upstream benchmarks/throughput.py JSON output
(cached_score matches the port's score lane — both run forward+loss on
precomputed tensors; py "train" additionally includes the conversion step).
"""
import json
import re
import statistics
import sys
from pathlib import Path

LANES = [("pack", "pack"), ("score", "cached_score"), ("train", "train")]
CORPORA = {"python": "Python code", "ja_en": "Japanese+English"}


def rust_lane(path: Path, lane: str) -> dict:
    """corpus -> list of B/s across the runs inside one log."""
    out = {}
    corpus = None
    pat = re.compile(r"^(pack|score|train)\s+pixel\s+([0-9]+) B/s")
    for line in path.read_text(encoding="utf8").splitlines():
        m = re.match(r"── (\w+) \(", line)
        if m:
            corpus = m.group(1)
        lm = pat.match(line)
        if lm and corpus:
            if lm.group(1) == lane:
                out.setdefault(corpus, []).append(int(lm.group(2)))
    return out


def py_lane(path: Path, lane: str) -> dict:
    r = json.loads(path.read_text(encoding="utf8"))
    out = {}
    for corpus, case in r["cases"].items():
        if lane in case:
            out[corpus] = case[lane]["pixel"]["bytes_per_s"]
    return out


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".raw/head2head")
    arms: dict[str, dict] = {}
    for log in sorted(out.glob("port_*.log")):
        for lane, _ in LANES:
            for corpus, vals in rust_lane(log, lane).items():
                arms.setdefault(("portable", lane, corpus), []).extend(vals)
    acc = {}
    for log in sorted(out.glob("accel_*.log")):
        for lane, _ in LANES:
            for corpus, vals in rust_lane(log, lane).items():
                acc.setdefault((lane, corpus), []).extend(vals)
    for js in sorted(out.glob("py_*.json")):
        for lane, _ in LANES:
            for corpus, val in py_lane(js, lane).items():
                arms.setdefault(("pytorch", lane, corpus), []).append(val)

    def fmt(v: float) -> str:
        if v >= 1e9:
            return f"{v/1e9:.2f} GB/s"
        if v >= 1e6:
            return f"{v/1e6:.2f} MB/s"
        return f"{v/1e3:.0f} KB/s"

    print("| corpus | lane | rust portable | rust + accelerate | PyTorch CPU | accel/py | portable/py |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for corpus, label in CORPORA.items():
        for lane, _ in LANES:
            p = arms.get(("portable", lane, corpus), [])
            t = arms.get(("pytorch", lane, corpus), [])
            a = acc.get((lane, corpus), [])
            if not p or not t:
                continue
            pm, tm = statistics.median(p), statistics.median(t)
            am = statistics.median(a) if a else float("nan")
            print(f"| {label} | {lane} | {fmt(pm)} | {fmt(am)} | {fmt(tm)} "
                  f"| {am/tm:.2f}x | {pm/tm:.2f}x |")
    n_py = len(list(out.glob("py_*.json")))
    n_port = len(list(out.glob("port_*.log")))
    n_acc = len(list(out.glob("accel_*.log")))
    print(f"\n({n_port} portable / {n_acc} accelerate / {n_py} pytorch runs, "
          f"medians across runs; each run is upstream's paired-round methodology)")


if __name__ == "__main__":
    main()
