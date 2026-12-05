#!/usr/bin/env bash
# Balanced A/B runs of `assembly_bench`: two revisions built with the same features, then run in
# alternating order (A B, B A, ...) on each adapter, with telemetry sampled off the bench CPUs.
#
# Usage: docs/benchmarks/repro/assembly-ab.sh <base-rev> [head-rev]
#   base-rev, head-rev: anything `git rev-parse` accepts; `head-rev` defaults to the working tree
#   as it is now (`WORKTREE`), uncommitted changes included.
#
# Environment:
#   RUNS=5                         rounds; the A/B order flips every round
#   ADAPTERS="radeon nvidia"       radeon | nvidia | lavapipe
#   WORKLOADS="hospital-split hospital-cad synthetic-20k"
#   MODE=timing                    timing | profile (`ILETKI_PROFILE=1`; keep apart from timing)
#   PIN_CPUS=2-7                   benchmark CPUs; telemetry runs on TELEMETRY_CPUS=0-1
#   FEATURES=full,profiling,threaded
#   ILETKI_BENCH_FIXTURES=out/hospital-viewport-benchmark
#   WORK_DIR=out/bench/ab-work     git worktrees and target directories of the revisions
#   OUT_DIR=out/bench/ab-<time>-<base>-<head>
#   COOLDOWN=5                     seconds of idle time before every run
#   EXTRA_ENV="..."                more `NAME=value` pairs passed to every run
#
# Workloads:
#   hospital-split       Hospital, 1920x1080, `edges-section` (rotating section plane)
#   hospital-cad         Hospital, 1920x1080, `ILETKI_ASSEMBLY_PRESET=cad`
#   hospital-wide        Hospital, 1920x1080, faces only
#   synthetic-20k        20,000-part synthetic grid, wide view
#
# A revision whose `assembly_bench` does not know a workload's switches is not run for that
# workload, instead of silently measuring something else. Summarize with `summarize-ab.py`.
set -euo pipefail

base=${1:?usage: assembly-ab.sh <base-rev> [head-rev]}
head=${2:-WORKTREE}
root=$(git rev-parse --show-toplevel)
cd "$root"
runs=${RUNS:-5}
read -ra adapters <<<"${ADAPTERS:-radeon nvidia}"
read -ra workloads <<<"${WORKLOADS:-hospital-split hospital-cad synthetic-20k}"
mode=${MODE:-timing}
pin=${PIN_CPUS:-2-7}
tel_cpus=${TELEMETRY_CPUS:-0-1}
features=${FEATURES:-full,profiling,threaded}
fixtures=$(realpath "${ILETKI_BENCH_FIXTURES:-out/hospital-viewport-benchmark}")
work=$(realpath -m "${WORK_DIR:-out/bench/ab-work}")
cooldown=${COOLDOWN:-5}
read -ra extra <<<"${EXTRA_ENV:-}"

short() {
    if [[ "$1" == WORKTREE ]]; then
        local dirty
        dirty=$(git status --porcelain --untracked-files=no | grep -q . && echo "-dirty" || true)
        echo "$(git rev-parse --short HEAD)$dirty"
    else
        git rev-parse --short "$1^{commit}"
    fi
}
base_name=$(short "$base")
head_name=$(short "$head")
out=$(realpath -m "${OUT_DIR:-out/bench/ab-$(date +%Y%m%d-%H%M%S)-$base_name-$head_name}")
mkdir -p "$out" "$work"

# Builds one revision in its own worktree and target directory; prints the binary path.
build() {
    local rev=$1 name=$2 src target
    if [[ "$rev" == WORKTREE ]]; then
        src=$root
    else
        src=$work/src-$name
        [[ -d "$src" ]] || git worktree add --detach "$src" "$rev" >&2
    fi
    target=$work/target-$name
    (cd "$src" && CARGO_TARGET_DIR=$target cargo build --release --locked -p iletki \
        --features "$features" --example assembly_bench >&2)
    echo "$target/release/examples/assembly_bench"
}
base_bin=$(build "$base" "$base_name")
head_bin=$(build "$head" "$head_name")

icd=/usr/share/vulkan/icd.d
adapter_env() {
    case "$1" in
        radeon) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/radeon_icd.x86_64.json" ;;
        nvidia) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/nvidia_icd.x86_64.json" ;;
        lavapipe) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/lvp_icd.x86_64.json" ;;
        *) echo "unknown adapter: $1" >&2; exit 1 ;;
    esac
}

hospital=$fixtures/hospital-opaque.iltmesh
workload_env() {
    case "$1" in
        hospital-split) echo "ILETKI_ASSEMBLY_MESH=$hospital ILETKI_ASSEMBLY_SIZE=1920x1080 ILETKI_ASSEMBLY_STYLE=edges-section" ;;
        hospital-cad) echo "ILETKI_ASSEMBLY_MESH=$hospital ILETKI_ASSEMBLY_SIZE=1920x1080 ILETKI_ASSEMBLY_PRESET=cad" ;;
        hospital-wide) echo "ILETKI_ASSEMBLY_MESH=$hospital ILETKI_ASSEMBLY_SIZE=1920x1080" ;;
        synthetic-20k) echo "ILETKI_ASSEMBLY_CASE=20000/wide" ;;
        *) echo "unknown workload: $1" >&2; exit 1 ;;
    esac
}

# The switch a binary must contain to run a workload as described.
supports() {
    case "$2" in
        hospital-cad) grep -aq ILETKI_ASSEMBLY_PRESET "$1" ;;
        *) true ;;
    esac
}

profile_env=""
[[ "$mode" == profile ]] && profile_env="ILETKI_PROFILE=1"

{
    echo "date: $(date -Iseconds)"
    echo "mode: $mode"
    echo "base: $base_name ($(git rev-parse "${base/WORKTREE/HEAD}^{commit}"))"
    echo "head: $head_name ($([[ "$head" == WORKTREE ]] && echo "working tree of $(git rev-parse HEAD)" || git rev-parse "$head^{commit}"))"
    echo "features: $features"
    echo "runs: $runs  adapters: ${adapters[*]}  workloads: ${workloads[*]}"
    echo "pin: $pin  telemetry: $tel_cpus  cooldown: ${cooldown}s  extra: ${extra[*]:-none}"
    echo "rustc: $(rustc -V)"
    echo "kernel: $(uname -sr)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
    echo "power profile: $(powerprofilesctl get 2>/dev/null || echo n/a)"
    for supply in /sys/class/power_supply/*/online; do
        [[ -f "$supply" ]] && echo "ac $(basename "$(dirname "$supply")"): $(cat "$supply")"
    done
    if command -v rpm >/dev/null; then
        echo "packages: $(rpm -q vulkan-loader mesa-vulkan-drivers 2>/dev/null | tr '\n' ' ')"
    fi
    if command -v nvidia-smi >/dev/null; then
        echo "nvidia: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
    fi
    [[ -f "$hospital" ]] && sha256sum "$hospital" | sed 's/^/fixture: /'
} | tee "$out/manifest.txt"

telemetry=$root/docs/benchmarks/repro/telemetry.sh
run_one() {
    local variant=$1 bin=$2 adapter=$3 workload=$4 run=$5
    local dir=$out/$variant-$adapter-$workload-run$run
    if ! supports "$bin" "$workload"; then
        echo "== skip $variant $adapter $workload: this revision lacks the workload's switches"
        return
    fi
    rm -rf "$dir"
    mkdir -p "$dir"
    sleep "$cooldown"
    echo "== $(date +%T) run $run/$runs $variant $adapter $workload"
    TELEMETRY_CPU_LIST=$pin taskset -c "$tel_cpus" "$telemetry" "$adapter" "$dir/telemetry.csv" 1 &
    local sampler=$!
    local status=0
    # shellcheck disable=SC2046
    env $(adapter_env "$adapter") $(workload_env "$workload") $profile_env "${extra[@]}" \
        ILETKI_ASSEMBLY_MEMORY=1 taskset -c "$pin" "$bin" "$dir" "$variant" "$run" \
        >"$dir/log.txt" 2>&1 || status=$?
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    echo "$status" >"$dir/exit.txt"
    [[ "$status" == 0 ]] || echo "   exit $status (see $dir/log.txt)"
}

for ((run = 1; run <= runs; run++)); do
    if ((run % 2 == 1)); then
        order=("base $base_bin" "head $head_bin")
    else
        order=("head $head_bin" "base $base_bin")
    fi
    for adapter in "${adapters[@]}"; do
        for workload in "${workloads[@]}"; do
            for entry in "${order[@]}"; do
                # shellcheck disable=SC2086
                run_one ${entry% *} "${entry#* }" "$adapter" "$workload" "$run"
            done
        done
    done
done
echo "results: $out"
echo "summary: python3 docs/benchmarks/repro/summarize-ab.py $out"
