#!/usr/bin/env bash
# Paired int32/automatic int16 measurements, including DP allocation and batching.
set -euo pipefail
if (( $# != 5 )); then
    echo "usage: $0 GPU_BINARY WINDOWS K REPEATS OUT.csv" >&2
    exit 2
fi
binary=$1
windows=$2
group_size=$3
repeats=$4
output=$5
if [[ ! $group_size =~ ^[1-9][0-9]*$ || ! $repeats =~ ^[1-9][0-9]*$ ]]; then
    echo "K and REPEATS must be positive integers" >&2
    exit 2
fi
workdir=$(mktemp -d)
trap 'rm -rf -- "$workdir"' EXIT
mkdir -p -- "$(dirname -- "$output")"
printf 'repeat,mode,k,total_s,kernel_s,peak_dp_bytes,batches,tasks16,tasks32\n' > "$output"

run_one() {
    local mode=$1 repeat=$2
    if ! "$binary" --score-bits "$mode" -k "$group_size" -o "$workdir/$mode.fa" "$windows" \
        2> "$workdir/$mode.log"; then
        cat -- "$workdir/$mode.log" >&2
        exit 1
    fi
    if (( repeat > 0 )); then
        awk -v repeat="$repeat" -v mode="$mode" -v k="$group_size" \
            '$1 == "kernel" { kernel = $2 }
             $1 == "total" { total = $2 }
             $1 == "align" { batches = $(NF - 1) }
             $1 == "scores" { compact = $2; wide = $5; peak = $10 }
             END { printf "%d,%s,%d,%s,%s,%s,%s,%s,%s\n", repeat, mode, k,
                          total, kernel, peak, batches, compact, wide }' \
            "$workdir/$mode.log" | tee -a "$output"
    fi
}
run_one 32 0
run_one auto 0
cmp -- "$workdir/32.fa" "$workdir/auto.fa"
for (( repeat = 1; repeat <= repeats; ++repeat )); do
    if (( repeat % 2 )); then
        run_one 32 "$repeat"
        run_one auto "$repeat"
    else
        run_one auto "$repeat"
        run_one 32 "$repeat"
    fi
    cmp -- "$workdir/32.fa" "$workdir/auto.fa"
done
