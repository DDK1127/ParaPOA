#!/usr/bin/env bash
# Regenerate all ignored benchmark inputs from versioned simulation settings.
set -euo pipefail
if (( $# > 1 )); then
    echo "usage: $0 [DATA_DIR]" >&2
    exit 2
fi
data_dir=${1:-data}
python=${PYTHON:-python3}
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
if ! command -v "$python" > /dev/null; then
    echo "Python 3 is required; set PYTHON to its executable path" >&2
    exit 1
fi
prepare() {
    local relative=$1
    shift
    local prefix="$data_dir/$relative"
    if [[ -s $prefix.windows.txt && -s $prefix.truth.fa ]]; then
        return
    fi
    echo "generating $relative"
    "$python" "$script_dir/simulate.py" -o "$prefix" "$@"
}
prepare bench/many-windows --windows 2000 --reads 30 --seed 21
prepare bench/few-windows --windows 50 --reads 200 --seed 22
prepare bench/varied-reads --windows 1000 --reads 5 --reads-max 120 --seed 23
prepare bench-quick/many-windows --windows 200 --reads 30 --seed 21
prepare bench-quick/few-windows --windows 10 --reads 100 --seed 22
