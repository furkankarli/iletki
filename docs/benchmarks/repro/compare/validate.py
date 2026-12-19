#!/usr/bin/env python3
"""Visual validation of comparison screenshots.

Each library renders the same camera pose (``screenshot_frame``). Shading models differ between
libraries, so the check compares *coverage*: the mask of pixels that differ from the background.

A screenshot fails when:
  * it is uniform (nothing rendered, or the wrong buffer was read back), or
  * its coverage mask overlaps the reference (iletki) mask with IoU below the threshold, or
    the covered-pixel fraction differs by more than ``--max-coverage-delta`` percentage points.

A library row is only reported when its screenshot passes.

Usage: validate.py <shots_dir> [--reference iletki] [--json out.json] [--montage out.png]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BG_TOLERANCE = 24  # max channel distance that still counts as background


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def coverage_mask(img, bg):
    return np.abs(img - np.array(bg, dtype=np.int16)).max(axis=2) > BG_TOLERANCE


def check(shots_dir, reference, bg, min_iou, max_cov_delta):
    shots = {}
    for p in sorted(Path(shots_dir).iterdir()):
        m = re.match(
            r"(?P<lib>[a-z0-9-]+)__(?P<scenario>[A-Za-z0-9_]+)__run\d+\.(png|ppm)$",
            p.name,
        )
        if m:
            shots.setdefault(m["scenario"], {}).setdefault(m["lib"], p)
    results = []
    for scenario, libs in sorted(shots.items()):
        ref_mask = None
        if reference in libs:
            ref_mask = coverage_mask(load(libs[reference]), bg)
        for lib, path in sorted(libs.items()):
            img = load(path)
            uniform = bool((img.max(axis=(0, 1)) - img.min(axis=(0, 1))).max() == 0)
            mask = coverage_mask(img, bg)
            cov = float(mask.mean() * 100.0)
            res = {
                "scenario": scenario,
                "library": lib,
                "file": str(path),
                "uniform": uniform,
                "coverage_pct": round(cov, 3),
            }
            ok = not uniform and cov > 0.01
            if ref_mask is not None and lib != reference:
                inter = np.logical_and(mask, ref_mask).sum()
                union = np.logical_or(mask, ref_mask).sum()
                iou = float(inter / union) if union else 1.0
                delta = cov - float(ref_mask.mean() * 100.0)
                res["iou_vs_reference"] = round(iou, 4)
                res["coverage_delta_pp"] = round(delta, 3)
                ok = ok and iou >= min_iou and abs(delta) <= max_cov_delta
            elif ref_mask is None and lib != reference:
                res["note"] = "no reference screenshot"
            res["ok"] = bool(ok)
            results.append(res)
    return results, shots


def montage(shots, out, width=640):
    rows = []
    for scenario, libs in sorted(shots.items()):
        tiles = []
        for lib in sorted(libs):
            im = Image.open(libs[lib]).convert("RGB")
            im = im.resize((width, round(im.height * width / im.width)))
            tiles.append(im)
        rows.append(tiles)
    if not rows:
        return
    cols = max(len(r) for r in rows)
    h = rows[0][0].height
    canvas = Image.new("RGB", (cols * width, len(rows) * h))
    for y, r in enumerate(rows):
        for x, im in enumerate(r):
            canvas.paste(im, (x * width, y * h))
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("shots_dir")
    ap.add_argument("--reference", default="iletki")
    ap.add_argument("--background", default="18,20,26")
    ap.add_argument("--min-iou", type=float, default=0.80)
    ap.add_argument("--max-coverage-delta", type=float, default=10.0)
    ap.add_argument("--json")
    ap.add_argument("--montage")
    args = ap.parse_args()
    bg = tuple(int(x) for x in args.background.split(","))
    results, shots = check(
        args.shots_dir, args.reference, bg, args.min_iou, args.max_coverage_delta
    )
    for r in results:
        extra = ""
        if "iou_vs_reference" in r:
            extra = (
                f" iou={r['iou_vs_reference']:.3f} dcov={r['coverage_delta_pp']:+.2f}pp"
            )
        print(
            f"{'OK  ' if r['ok'] else 'FAIL'} {r['scenario']:<18} {r['library']:<10} "
            f"cov={r['coverage_pct']:6.2f}%{extra}{' UNIFORM' if r['uniform'] else ''}"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    if args.montage:
        montage(shots, args.montage)
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
