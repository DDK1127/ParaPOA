#!/usr/bin/env bash
# Run paired score-storage benchmarks on the complete standard matrix.
set -euo pipefail
if (( $# != 4 )); then
    echo "usage: $0 GPU_BINARY DATA_DIR REPEATS OUT.csv" >&2
    exit 2
fi
binary=$1
data_dir=$2
repeats=$3
output=$4
bash "$(dirname -- "$0")/prepare_bench.sh" "$data_dir"
workdir=$(mktemp -d)
trap 'rm -rf -- "$workdir"' EXIT
mkdir -p -- "$(dirname -- "$output")"
printf 'dataset,repeat,mode,k,total_s,kernel_s,peak_dp_bytes,batches,tasks16,tasks32\n' > "$output"
for dataset in many-windows few-windows varied-reads; do
    for k in 1 2 4 8; do
        echo "benchmark $dataset k=$k"
        bash "$(dirname -- "$0")/bench_scores.sh" "$binary" \
            "$data_dir/bench/$dataset.windows.txt" "$k" "$repeats" "$workdir/case.csv"
        awk -v dataset="$dataset" 'NR > 1 { print dataset "," $0 }' "$workdir/case.csv" >> "$output"
    done
done
