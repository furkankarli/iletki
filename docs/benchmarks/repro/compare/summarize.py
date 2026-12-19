#!/usr/bin/env python3
"""Summarizes a comparison run directory (raw.csv, validation.json, manifest.json) as Markdown.

Per scenario and library:
  * TTFP: time to first pixel (file read -> parse -> scene build -> first frame on screen),
    median over runs.
  * Latency: synchronized frame time (submit/redraw until the GPU finished). p50 is the median
    of the per-run medians; p95/p99 pool every frame of every run.
  * Throughput: average frame time with frames pipelined (2 in flight for wgpu; driver queue
    depth for OpenGL), median over runs.
  * "x iletki" columns are competitor / iletki: values above 1 mean iletki is faster.

Rows whose screenshot failed visual validation are marked and get no ratio.

Usage: summarize.py <run_dir>   (writes <run_dir>/summary.md and prints it)
"""

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def pct(values, p):
    s = sorted(values)
    if not s:
        return float("nan")
    return s[min(len(s) - 1, int((len(s) - 1) * p / 100))]


def fmt(v, digits=3):
    return "-" if math.isnan(v) else f"{v:.{digits}f}"


def main():
    run_dir = Path(sys.argv[1])
    manifest = json.loads((run_dir / "manifest.json").read_text())
    validation = {}
    vpath = run_dir / "validation.json"
    if vpath.exists():
        for r in json.loads(vpath.read_text()):
            validation[(r["scenario"], r["library"])] = r

    frames = defaultdict(lambda: defaultdict(list))  # (sc, lib) -> run -> [ms]
    ttfp = defaultdict(list)
    tput = defaultdict(list)
    with open(run_dir / "raw.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        key = (row["scenario"], row["library"])
        ms = float(row["ms"])
        if row["phase"] == "frame":
            frames[key][row["run"]].append(ms)
        elif row["phase"] == "ttfp":
            ttfp[key].append(ms)
        elif row["phase"] == "throughput":
            tput[key].append(ms)

    stats = {}
    for key in set(frames) | set(ttfp):
        runs = frames.get(key, {})
        pooled = [v for r in runs.values() for v in r]
        stats[key] = {
            "ttfp": st.median(ttfp[key]) if ttfp.get(key) else float("nan"),
            "p50": st.median(st.median(r) for r in runs.values())
            if runs
            else float("nan"),
            "p95": pct(pooled, 95),
            "p99": pct(pooled, 99),
            "tput": st.median(tput[key]) if tput.get(key) else float("nan"),
            "runs": len(runs),
        }

    env = manifest["environment"]
    out = [
        f"# Viewport comparison - {env['gpu_match']}",
        "",
        (
            f"- Date: {env['date']}  |  revision `{env['revision']}`  |  "
            f"profile `{manifest['profile']}` ({manifest['runs']} runs x {manifest['frames']} "
            f"frames, {manifest['warmup']} warm-up)"
        ),
        f"- CPU: {env['cpu']}  |  governor {env['governor']}  |  power profile {env['power_profile']}",
        "",
    ]
    for lib, renderer in sorted(manifest.get("renderers", {}).items()):
        out.append(f"- {lib}: {renderer}")
    for lib, why in sorted(manifest.get("skipped_libraries", {}).items()):
        out.append(f"- {lib}: **skipped** - {why.splitlines()[0]}")
    if manifest.get("failures"):
        out.append(f"- Failed jobs: {len(manifest['failures'])} (see manifest.json)")
    out.append("")

    for sc in manifest["scenarios"]:
        libs = sorted(
            {lib for (s, lib) in stats if s == sc}, key=lambda l: (l != "iletki", l)
        )
        if not libs:
            continue
        ref = stats.get((sc, "iletki"))
        out += [
            f"## {sc}",
            "",
            (
                "| Library | Image | TTFP ms | Latency p50 | p95 | p99 | Throughput ms/frame "
                "| Latency x iletki | Throughput x iletki | TTFP x iletki |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lib in libs:
            s = stats[(sc, lib)]
            v = validation.get((sc, lib))
            ok = v is not None and v.get("ok")
            image = "ok" if ok else ("**invalid**" if v else "missing")
            if v and "iou_vs_reference" in v:
                image += f" (IoU {v['iou_vs_reference']:.2f})"
            ratios = ["-", "-", "-"]
            if ref and lib != "iletki" and ok:
                ratios = [
                    fmt(s["p50"] / ref["p50"], 2),
                    fmt(s["tput"] / ref["tput"], 2),
                    fmt(s["ttfp"] / ref["ttfp"], 2),
                ]
            out.append(
                f"| {lib} | {image} | {fmt(s['ttfp'], 1)} | {fmt(s['p50'])} | "
                f"{fmt(s['p95'])} | {fmt(s['p99'])} | {fmt(s['tput'])} | "
                + " | ".join(ratios)
                + " |"
            )
        out.append("")
    text = "\n".join(out)
    (run_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
