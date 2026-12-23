#!/usr/bin/env bash
# Paired static-grid / work-queue measurements, with identical FASTA output.
set -euo pipefail
if (( $# < 5 || $# > 6 )); then
    echo "usage: $0 GPU_BINARY WINDOWS K REPEATS OUT.csv [auto|queue]" >&2
    exit 2
fi
binary=$1
windows=$2
group_size=$3
repeats=$4
output=$5
candidate=${6:-auto}
if [[ ! $group_size =~ ^[1-9][0-9]*$ || ! $repeats =~ ^[1-9][0-9]*$ ||
      ( $candidate != auto && $candidate != queue ) ]]; then
    echo "positive K/REPEATS and scheduler auto or queue are required" >&2
    exit 2
fi
workdir=$(mktemp -d)
trap 'rm -rf -- "$workdir"' EXIT
mkdir -p -- "$(dirname -- "$output")"
printf 'repeat,scheduler,k,total_s,kernel_s,peak_dp_bytes,batches,queued_tasks,queue_batches,max_workers\n' > "$output"
run_one() {
    local scheduler=$1 repeat=$2
    if ! "$binary" --scheduler "$scheduler" -k "$group_size" \
        -o "$workdir/$scheduler.fa" "$windows" 2> "$workdir/$scheduler.log"; then
        cat -- "$workdir/$scheduler.log" >&2
        exit 1
    fi
    if (( repeat > 0 )); then
        awk -v repeat="$repeat" -v scheduler="$scheduler" -v k="$group_size" \
            '$1 == "kernel" { kernel = $2 }
             $1 == "total" { total = $2 }
             $1 == "align" { batches = $(NF - 1) }
             $1 == "scores" { peak = $10 }
             $1 == "scheduler" { queued = $3; qbatches = $7; workers = $11 }
             END { printf "%d,%s,%d,%s,%s,%s,%s,%s,%s,%s\n", repeat, scheduler, k,
                          total, kernel, peak, batches, queued, qbatches, workers }' \
            "$workdir/$scheduler.log" | tee -a "$output"
    fi
}
run_one static 0
run_one "$candidate" 0
cmp -- "$workdir/static.fa" "$workdir/$candidate.fa"
for (( repeat = 1; repeat <= repeats; ++repeat )); do
    if (( repeat % 2 )); then
        run_one static "$repeat"
        run_one "$candidate" "$repeat"
    else
        run_one "$candidate" "$repeat"
        run_one static "$repeat"
    fi
    cmp -- "$workdir/static.fa" "$workdir/$candidate.fa"
done
