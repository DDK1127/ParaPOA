#!/usr/bin/env bash
# Compare preserved serial and prefix-scan binaries on exactly the same input.
# Run from the repository root, e.g.:
#   bash tools/bench_prefix.sh build-wsl-3060/bin/poa_gpu_serial \
#     build-wsl-3060/bin/poa_gpu data/bench/few-windows.windows.txt 1 5 \
#     results/prefix-scan-3060-few-k1.csv
set -euo pipefail

if (( $# != 6 )); then
    echo "usage: $0 SERIAL SCAN WINDOWS K REPEATS OUT.csv" >&2
    exit 2
fi
serial=$1
scan=$2
windows=$3
group_size=$4
repeats=$5
output=$6
if [[ ! $group_size =~ ^[1-9][0-9]*$ || ! $repeats =~ ^[1-9][0-9]*$ ]]; then
    echo "K and REPEATS must be positive integers" >&2
    exit 2
fi
workdir=$(mktemp -d)
trap 'rm -rf -- "$workdir"' EXIT
mkdir -p -- "$(dirname -- "$output")"

printf 'repeat,impl,k,total_s,kernel_s\n' > "$output"
run_one() {
    local impl=$1 binary=$2 repeat=$3
    if ! "$binary" -k "$group_size" -o "$workdir/$impl.fa" "$windows" \
        2> "$workdir/$impl.log"; then
        cat -- "$workdir/$impl.log" >&2
        return 1
    fi
    if (( repeat > 0 )); then
        awk -v repeat="$repeat" -v impl="$impl" -v k="$group_size" \
            '$1 == "kernel" { kernel = $2 }
             $1 == "total" { total = $2 }
             END { printf "%d,%s,%d,%s,%s\n", repeat, impl, k, total, kernel }' \
            "$workdir/$impl.log" | tee -a "$output"
    fi
}

# Warm up both binaries. Alternate order to reduce clock/temperature bias.
run_one serial "$serial" 0
run_one scan "$scan" 0
cmp -- "$workdir/serial.fa" "$workdir/scan.fa"
for (( repeat = 1; repeat <= repeats; ++repeat )); do
    if (( repeat % 2 )); then
        run_one serial "$serial" "$repeat"
        run_one scan "$scan" "$repeat"
    else
        run_one scan "$scan" "$repeat"
        run_one serial "$serial" "$repeat"
    fi
    cmp -- "$workdir/serial.fa" "$workdir/scan.fa"
done
