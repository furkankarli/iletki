#!/usr/bin/env bash
# Pinned, repeated runs of the `extreme_bench` example with a reproducibility manifest.
#
# Usage: docs/benchmarks/repro/extreme-bench.sh <suite> [adapter ...]
#   suite:    scale3d | ultra3d | instancing | cad2d | lidar | pbr | all | cpu_io | bvh17k | bvh17k-serial
#   adapters: radeon | nvidia | lavapipe | gl   (default: radeon nvidia; ignored by CPU suites)
#
# Environment:
#   RUNS=2                       repetitions; adapter order alternates every run
#   PIN_CPUS=2-7                 taskset CPU list
#   FEATURES=full,profiling,threaded
#   ILETKI_BENCH_FIXTURES=out/hospital-viewport-benchmark
#   OUT_DIR=out/bench/<time>-<rev>
#
# The manifest records revision, toolchain, OS, CPU, Vulkan loader and driver versions, and the
# SHA-256 of every fixture, so a report can name exactly what it measured.
set -euo pipefail

suite=${1:?usage: extreme-bench.sh <suite> [adapter ...]}
shift
adapters=("$@")
[[ ${#adapters[@]} -eq 0 ]] && adapters=(radeon nvidia)
case "$suite" in
    cpu_io | bvh17k | bvh17k-serial) adapters=(cpu) ;;
esac

root=$(git rev-parse --show-toplevel)
cd "$root"
runs=${RUNS:-2}
pin=${PIN_CPUS:-2-7}
features=${FEATURES:-full,profiling,threaded}
fixtures=${ILETKI_BENCH_FIXTURES:-out/hospital-viewport-benchmark}
rev=$(git rev-parse --short HEAD)
dirty=$(git status --porcelain --untracked-files=no | grep -q . && echo "-dirty" || true)
out=${OUT_DIR:-out/bench/$(date +%Y%m%d-%H%M%S)-$rev$dirty}
mkdir -p "$out"

bin=$(cargo build --release --locked -p iletki --features "$features" --example extreme_bench \
    --message-format=json 2>/dev/null |
    grep -o '"executable":"[^"]*extreme_bench[^"]*"' | tail -1 | cut -d'"' -f4)
[[ -x "$bin" ]] || { echo "extreme_bench build failed" >&2; exit 1; }

icd=/usr/share/vulkan/icd.d
adapter_env() {
    case "$1" in
        radeon) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/radeon_icd.x86_64.json" ;;
        nvidia) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/nvidia_icd.x86_64.json" ;;
        lavapipe) echo "WGPU_BACKEND=vulkan VK_ICD_FILENAMES=$icd/lvp_icd.x86_64.json" ;;
        gl) echo "WGPU_BACKEND=gl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json" ;;
        cpu) echo "" ;;
        *) echo "unknown adapter: $1" >&2; exit 1 ;;
    esac
}

{
    echo "date: $(date -Iseconds)"
    echo "suite: $suite"
    echo "revision: $(git rev-parse HEAD)$dirty"
    echo "features: $features"
    echo "runs: $runs  pin: $pin  adapters: ${adapters[*]}"
    echo "rustc: $(rustc -V)"
    echo "kernel: $(uname -sr)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
    if command -v rpm >/dev/null; then
        echo "packages: $(rpm -q vulkan-loader mesa-vulkan-drivers mesa-dri-drivers 2>/dev/null | tr '\n' ' ')"
    fi
    if command -v nvidia-smi >/dev/null; then
        echo "nvidia: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null)"
    fi
    echo "fixtures ($fixtures):"
    for f in "$fixtures"/hospital.glb "$fixtures"/hospital-opaque.iltmesh; do
        if [[ -f "$f" ]]; then sha256sum "$f" | sed 's/^/  /'; else echo "  missing $f"; fi
    done
} | tee "$out/manifest.txt"

for ((run = 1; run <= runs; run++)); do
    order=("${adapters[@]}")
    if ((run % 2 == 0)); then
        order=()
        for ((i = ${#adapters[@]} - 1; i >= 0; i--)); do order+=("${adapters[i]}"); done
    fi
    for adapter in "${order[@]}"; do
        log="$out/$adapter-$suite-run$run.txt"
        echo "== run $run/$runs adapter=$adapter -> $log"
        # shellcheck disable=SC2046
        env $(adapter_env "$adapter") ILETKI_BENCH_FIXTURES="$fixtures" \
            taskset -c "$pin" "$bin" "$suite" 2>&1 | tee "$log"
    done
done
echo "results: $out"
