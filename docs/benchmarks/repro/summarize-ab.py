#!/usr/bin/env python3
"""Summarize an `assembly-ab.sh` output directory as Markdown tables.

Usage: python3 docs/benchmarks/repro/summarize-ab.py <out-dir> [--workloads orbit,first-frame]

For every adapter, workload and frame type the tables give the median over runs of each run's
p50, p95 and p99 wall time, the largest frame of any run, the median CPU (encode) p50, and the
spread of the per-run p50 values. A head/base change is marked `clear` only when both sides have
at least three runs and every head run's p50 lies outside the range of the base runs' p50, so
run-to-run noise cannot produce it.

Per run, telemetry gives the GPU temperature peak, mean power and mean shader clock, and the CPU
temperature peak; `memory.csv` gives the GPU allocator peak and the process peak RSS. Profile
runs (`MODE=profile`) add the median of every GPU pass and CPU scope from `profile.csv`. Standard
library only.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def percentile(values, p):
    """Nearest-rank percentile, matching the benchmarks' own reports."""
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    return ordered[(len(ordered) - 1) * p // 100]


def parse_run_dir(path):
    """`<variant>-<adapter>-<workload>-run<n>` -> (variant, adapter, workload, n)."""
    variant, adapter, rest = path.name.split("-", 2)
    workload, _, run = rest.rpartition("-run")
    return variant, adapter, workload, int(run)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value, digits=2):
    return "—" if value is None or value != value else f"{value:.{digits}f}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    frame_types = ["orbit", "edit-frame", "click", "marquee", "hover",
                   "marquee-preview-static", "marquee-preview-moving"]
    once_types = ["first-frame", "streaming-complete", "first-frame-profiled",
                  "streaming-complete-profiled", "scene-insert", "feature-edges"]
    if "--workloads" in sys.argv:
        frame_types = sys.argv[sys.argv.index("--workloads") + 1].split(",")

    # (adapter, workload, frame type, variant) -> list of per-run dicts
    per_run = defaultdict(list)
    once = defaultdict(list)
    telemetry = defaultdict(list)
    memory = defaultdict(list)
    passes = defaultdict(list)
    failures = []
    for run_dir in sorted(p for p in out.iterdir() if p.is_dir() and "-run" in p.name):
        try:
            variant, adapter, workload, _ = parse_run_dir(run_dir)
        except ValueError:
            continue
        status = (run_dir / "exit.txt").read_text().strip() if (run_dir / "exit.txt").exists() else "?"
        if status != "0":
            failures.append(f"{run_dir.name}: exit {status}")
            continue
        samples = defaultdict(lambda: ([], []))
        for row in read_csv(run_dir / "frames.csv"):
            kind = row["workload"]
            wall, cpu = number(row["wall_ms"]), number(row["cpu_ms"])
            if kind in once_types and wall is not None:
                once[(adapter, workload, kind, variant)].append(wall)
            if wall is not None:
                samples[kind][0].append(wall)
                samples[kind][1].append(cpu or 0.0)
        for kind, (walls, cpus) in samples.items():
            if kind in frame_types and walls:
                per_run[(adapter, workload, kind, variant)].append({
                    "p50": percentile(walls, 50), "p95": percentile(walls, 95),
                    "p99": percentile(walls, 99), "max": max(walls),
                    "cpu50": percentile(cpus, 50), "n": len(walls),
                })
        tel = read_csv(run_dir / "telemetry.csv")
        if tel:
            def column(name):
                return [v for v in (number(r.get(name)) for r in tel) if v is not None]
            telemetry[(adapter, workload, variant)].append({
                "gpu_temp_max": max(column("gpu_temp_c"), default=None),
                "gpu_power_mean": statistics.fmean(column("gpu_power_w")) if column("gpu_power_w") else None,
                "sclk_mean": statistics.fmean(column("gpu_sclk_mhz")) if column("gpu_sclk_mhz") else None,
                "cpu_temp_max": max(column("cpu_temp_c"), default=None),
            })
        mem = read_csv(run_dir / "memory.csv")
        if mem:
            def peak(name):
                values = [v for v in (number(r.get(name)) for r in mem) if v is not None]
                return max(values) / 2**20 if values else None
            memory[(adapter, workload, variant)].append({
                "gpu_alloc": peak("gpu_allocated_bytes"), "rss_peak": peak("rss_peak_bytes"),
            })
        for row in read_csv(run_dir / "profile.csv"):
            if row["kind"] in ("gpu", "cpu"):
                value = number(row["value"])
                if value is not None:
                    passes[(adapter, workload, row["workload"], row["kind"], row["label"], variant)].append(value / 1e6)

    print(f"# A/B summary: `{out}`\n")
    manifest = out / "manifest.txt"
    if manifest.exists():
        print("```text\n" + manifest.read_text().strip() + "\n```\n")
    if failures:
        print("Failed runs (left out): " + "; ".join(failures) + "\n")

    keys = sorted({k[:3] for k in per_run})
    if keys:
        print("## Frame times (ms; median over runs of each run's percentile)\n")
        print("| Adapter | Workload | Frames | Variant | Runs | p50 | p95 | p99 | max | CPU p50 | p50 run range | Δ p50 | Δ p95 | Clear |")
        print("|---|---|---|---|--:|--:|--:|--:|--:|--:|---|--:|--:|---|")
    for adapter, workload, kind in keys:
        base = per_run.get((adapter, workload, kind, "base"), [])
        # Base before head; other variant names (single-revision runs) in name order.
        variants = sorted({k[3] for k in per_run if k[:3] == (adapter, workload, kind)},
                          key=lambda v: ({"base": 0, "head": 1}.get(v, 2), v))
        for variant in variants:
            runs = per_run[(adapter, workload, kind, variant)]
            if not runs:
                continue
            med = {k: statistics.median(r[k] for r in runs) for k in ("p50", "p95", "p99", "cpu50")}
            worst = max(r["max"] for r in runs)
            lo, hi = min(r["p50"] for r in runs), max(r["p50"] for r in runs)
            delta50 = delta95 = clear = ""
            if variant == "head" and base:
                b50 = statistics.median(r["p50"] for r in base)
                b95 = statistics.median(r["p95"] for r in base)
                delta50 = f"{(med['p50'] / b50 - 1) * 100:+.1f}%"
                delta95 = f"{(med['p95'] / b95 - 1) * 100:+.1f}%"
                blo, bhi = min(r["p50"] for r in base), max(r["p50"] for r in base)
                if min(len(runs), len(base)) < 3:
                    clear = "too few runs"
                else:
                    clear = "yes" if hi < blo or lo > bhi else "no (within noise)"
            print(f"| {adapter} | {workload} | {kind} | {variant} | {len(runs)} | {fmt(med['p50'])} | "
                  f"{fmt(med['p95'])} | {fmt(med['p99'])} | {fmt(worst)} | {fmt(med['cpu50'], 3)} | "
                  f"{fmt(lo)}–{fmt(hi)} | {delta50} | {delta95} | {clear} |")

    if once:
        print("\n## Load and one-off timings (ms; median over runs, range)\n")
        print("| Adapter | Workload | Timing | Variant | Runs | Median | Range |")
        print("|---|---|---|---|--:|--:|---|")
        for (adapter, workload, kind, variant), values in sorted(once.items()):
            print(f"| {adapter} | {workload} | {kind} | {variant} | {len(values)} | "
                  f"{fmt(statistics.median(values))} | {fmt(min(values))}–{fmt(max(values))} |")

    if telemetry or memory:
        print("\n## Resources and conditions (median over runs)\n")
        print("| Adapter | Workload | Variant | GPU temp max °C | GPU power W | Shader clock MHz | CPU temp max °C | GPU alloc peak MiB | RSS peak MiB |")
        print("|---|---|---|--:|--:|--:|--:|--:|--:|")
        for key in sorted(set(telemetry) | set(memory)):
            def med(rows, name):
                values = [r[name] for r in rows if r[name] is not None]
                return statistics.median(values) if values else None
            tel, mem = telemetry.get(key, []), memory.get(key, [])
            print(f"| {key[0]} | {key[1]} | {key[2]} | {fmt(med(tel, 'gpu_temp_max'), 0)} | "
                  f"{fmt(med(tel, 'gpu_power_mean'), 1)} | {fmt(med(tel, 'sclk_mean'), 0)} | "
                  f"{fmt(med(tel, 'cpu_temp_max'), 0)} | {fmt(med(mem, 'gpu_alloc'), 1)} | "
                  f"{fmt(med(mem, 'rss_peak'), 1)} |")

    if passes:
        print("\n## Profile captures (ms; median of all captured frames)\n")
        print("| Adapter | Workload | Captured | Kind | Label | Variant | Frames | Median | p95 |")
        print("|---|---|---|---|---|---|--:|--:|--:|")
        rows = sorted(passes.items(), key=lambda kv: (kv[0][:4], -statistics.median(kv[1])))
        for (adapter, workload, captured, kind, label, variant), values in rows:
            if statistics.median(values) < 0.01:
                continue
            print(f"| {adapter} | {workload} | {captured} | {kind} | {label} | {variant} | "
                  f"{len(values)} | {fmt(statistics.median(values), 3)} | "
                  f"{fmt(percentile(values, 95), 3)} |")


if __name__ == "__main__":
    main()
