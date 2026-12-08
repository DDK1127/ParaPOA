#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 3 )); then
    echo "usage: $0 WORK_DIR [REPEATS=3] [OUTPUT_DIR=WORK_DIR/results]" >&2
    exit 2
fi
study=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(realpath -m -- "$1")
repeats=${2:-3}
output=${3:-$work/results}
bash "$study/prepare.sh" "$work"
for prefix in 0 1; do
    ctest --test-dir "$work/build-p$prefix" --output-on-failure
done
bash "$study/measure.sh" "$work" "$repeats" "$output"
