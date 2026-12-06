#!/usr/bin/env bash
# Validate every fixed, quick and full benchmark at all standard k values.
# CPU references can be reused for GPU-only changes; input hashes are checked.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo "usage: $0 BUILD CPU_REFERENCE_DIR OUT.csv [--reuse-cpu]" >&2
    exit 2
fi
build=$1
references=$2
output=$3
gpu_options=()
if [[ -n ${PARAPOA_GPU_SCHEDULER:-} ]]; then
    gpu_options+=(--scheduler "$PARAPOA_GPU_SCHEDULER")
fi
reuse=${4:-}
if [[ -n $reuse && $reuse != --reuse-cpu ]]; then
    echo "unknown option: $reuse" >&2
    exit 2
fi
bash "$(dirname -- "$0")/prepare_bench.sh" "${PARAPOA_DATA_DIR:-data}"
workdir=$(mktemp -d)
trap 'rm -rf -- "$workdir"' EXIT
mkdir -p -- "$references" "$(dirname -- "$output")"
printf 'dataset,k,windows,reads,identity,cpu_gpu_identical\n' > "$output"
inputs=(tests/data/basic.windows.txt tests/data/varied.windows.txt
        data/bench-quick/many-windows.windows.txt data/bench-quick/few-windows.windows.txt
        data/bench/many-windows.windows.txt data/bench/few-windows.windows.txt
        data/bench/varied-reads.windows.txt)

for input in "${inputs[@]}"; do
    dataset=${input%.windows.txt}
    if [[ $input == data/* ]]; then
        input="${PARAPOA_DATA_DIR:-data}/${input#data/}"
    fi
    windows=$(awk '$1 == "W" { n++ } END { print n }' "$input")
    reads=$(awk '$1 == "W" { n += $3 } END { print n }' "$input")
    for k in 1 2 4 8; do
        reference="$references/$dataset.k$k.fa"
        mkdir -p -- "$(dirname -- "$reference")"
        if [[ $reuse == --reuse-cpu ]]; then
            test -f "$reference"
            expected_hash=$(awk '{ print $1 }' "$reference.input.sha256")
            actual_hash=$(sha256sum -- "$input" | awk '{ print $1 }')
            test "$expected_hash" = "$actual_hash"
        else
            if ! "$build/bin/poa_seq" --check -k "$k" -o "$reference" "$input" \
                2> "$workdir/cpu.log"; then
                cat -- "$workdir/cpu.log" >&2
                exit 1
            fi
            sha256sum -- "$input" > "$reference.input.sha256"
        fi
        if ! "$build/bin/poa_gpu" "${gpu_options[@]}" --check -k "$k" -o "$workdir/gpu.fa" "$input" \
            2> "$workdir/gpu.log"; then
            cat -- "$workdir/gpu.log" >&2
            exit 1
        fi
        cmp -- "$reference" "$workdir/gpu.fa"
        "$build/bin/poa_eval" "$workdir/gpu.fa" "${input%.windows.txt}.truth.fa" > "$workdir/eval.log"
        awk -v expected="$windows" \
            '$1 == "compared" { if ($2 != expected || $4 != 0) exit 1 }' "$workdir/eval.log"
        identity=$(awk '$1 == "identity" { print $2 }' "$workdir/eval.log")
        printf '%s,%s,%s,%s,%s,yes\n' "$dataset" "$k" "$windows" "$reads" "$identity" \
            | tee -a "$output"
    done
done
