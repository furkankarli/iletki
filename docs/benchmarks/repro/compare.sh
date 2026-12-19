#!/usr/bin/env bash
# Cross-library viewport comparison (iletki vs VTK, Open CASCADE, ...): one command, reproducible.
#
# Usage: docs/benchmarks/repro/compare.sh --gpu "<renderer substring>" [options]
#   --gpu "RTX 4050" | "Radeon" | ...   required; every adapter must report a matching renderer
#   --libs iletki,vtk,occt              libraries to run (missing ones are skipped with a reason)
#   --suite all | 2d,3d,points          workload suites (docs/benchmarks/repro/compare/workloads.json)
#   --only 3d_boxgrid_1m,...            scenario ids
#   --profile full | quick              full: 120 warm-up + 1000 frames x 5 runs; quick: smoke test
#
# Output: out/compare/<time>-<gpu>/ with summary.md, raw.csv, manifest.json, shots/, logs/.
# Requirements and details: docs/benchmarks/repro/compare/README.md
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
exec python3 docs/benchmarks/repro/compare/run.py "$@"
