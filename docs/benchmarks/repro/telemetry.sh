#!/usr/bin/env bash
# Samples GPU and CPU telemetry once per interval until it is stopped (SIGTERM or SIGINT).
#
# Usage: docs/benchmarks/repro/telemetry.sh <radeon|nvidia|cpu> <out.csv> [interval-seconds]
#
# Columns: time_s, gpu_temp_c, gpu_power_w, gpu_sclk_mhz, gpu_mclk_mhz, gpu_busy_pct,
# gpu_vram_mb, cpu_temp_c, cpu_mhz. A value the machine does not expose is left empty.
#
# Only the GPU under test is read: polling the other one can wake it and change the shared power
# and thermal budget of a laptop. Run it off the benchmark CPUs (`taskset -c 0-1 telemetry.sh ...`);
# `assembly-ab.sh` does. Sources: amdgpu hwmon and sysfs (`freq1_input`, `power1_average` or
# `power1_input`, `gpu_busy_percent`, `mem_info_vram_used`), `nvidia-smi`, and the `k10temp` or
# `coretemp` hwmon with `scaling_cur_freq` of the CPUs in `TELEMETRY_CPU_LIST` (default 2-7).
set -euo pipefail

gpu=${1:?usage: telemetry.sh <radeon|nvidia|cpu> <out.csv> [interval-seconds]}
out=${2:?usage: telemetry.sh <radeon|nvidia|cpu> <out.csv> [interval-seconds]}
interval=${3:-1}
cpu_list=${TELEMETRY_CPU_LIST:-2-7}

hwmon_named() {
    local h
    for h in /sys/class/hwmon/hwmon*; do
        [[ "$(cat "$h/name" 2>/dev/null)" == "$1" ]] && { echo "$h"; return; }
    done
}

amd_dev=""
for card in /sys/class/drm/card[0-9]*; do
    [[ -f "$card/device/vendor" && "$(cat "$card/device/vendor")" == 0x1002 ]] || continue
    amd_dev="$card/device"
    break
done
amd_hwmon=""
if [[ -n "$amd_dev" ]]; then
    for h in "$amd_dev"/hwmon/hwmon*; do [[ -d "$h" ]] && amd_hwmon=$h; done
fi
cpu_hwmon=$(hwmon_named k10temp)
[[ -z "$cpu_hwmon" ]] && cpu_hwmon=$(hwmon_named coretemp)

cpus=()
IFS=, read -ra ranges <<<"$cpu_list"
for range in "${ranges[@]}"; do
    if [[ "$range" == *-* ]]; then
        for ((c = ${range%-*}; c <= ${range#*-}; c++)); do cpus+=("$c"); done
    else
        cpus+=("$range")
    fi
done

read_or_empty() { cat "$1" 2>/dev/null || true; }

# Integer division of a sysfs reading, or empty when it is missing.
scaled() {
    local raw
    raw=$(read_or_empty "$1")
    [[ -n "$raw" ]] && echo $((raw / $2)) || true
}

cpu_sample() {
    local temp="" sum=0 n=0 c f
    [[ -n "$cpu_hwmon" ]] && temp=$(scaled "$cpu_hwmon/temp1_input" 1000)
    for c in "${cpus[@]}"; do
        f=$(read_or_empty "/sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq")
        [[ -n "$f" ]] && { sum=$((sum + f)); n=$((n + 1)); }
    done
    local mhz=""
    ((n > 0)) && mhz=$((sum / n / 1000))
    echo "$temp,$mhz"
}

gpu_sample() {
    case "$gpu" in
        radeon)
            local temp="" power="" sclk="" busy="" vram=""
            if [[ -n "$amd_hwmon" ]]; then
                temp=$(scaled "$amd_hwmon/temp1_input" 1000)
                power=$(read_or_empty "$amd_hwmon/power1_average")
                [[ -z "$power" ]] && power=$(read_or_empty "$amd_hwmon/power1_input")
                [[ -n "$power" ]] && power=$(awk -v p="$power" 'BEGIN { printf "%.2f", p / 1e6 }')
                sclk=$(scaled "$amd_hwmon/freq1_input" 1000000)
            fi
            if [[ -n "$amd_dev" ]]; then
                busy=$(read_or_empty "$amd_dev/gpu_busy_percent")
                vram=$(scaled "$amd_dev/mem_info_vram_used" 1048576)
            fi
            echo "$temp,$power,$sclk,,$busy,$vram"
            ;;
        nvidia)
            nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used \
                --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo ",,,,,"
            ;;
        *) echo ",,,,," ;;
    esac
}

running=1
trap 'running=0' TERM INT
echo "time_s,gpu_temp_c,gpu_power_w,gpu_sclk_mhz,gpu_mclk_mhz,gpu_busy_pct,gpu_vram_mb,cpu_temp_c,cpu_mhz" >"$out"
start=$(date +%s.%N)
while ((running)); do
    now=$(date +%s.%N)
    echo "$(awk -v a="$now" -v b="$start" 'BEGIN { printf "%.2f", a - b }'),$(gpu_sample),$(cpu_sample)" >>"$out"
    sleep "$interval" &
    wait $! || true
done
