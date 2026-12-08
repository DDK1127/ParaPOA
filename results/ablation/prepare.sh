#!/usr/bin/env bash
# Build benchmark-only copies; never patch the production source directory.
set -euo pipefail
export LC_ALL=C
if (( $# != 1 )); then echo "usage: $0 WORK_DIR" >&2; exit 2; fi
study=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$study/../.." && pwd)
work=$(realpath -m -- "$1")
case "$work/" in "$repo/"*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac
base=${ABLATION_BASE_REVISION:-ea4c9bb2c2e989fb57ba507ab8a3b455db20459f}
base=$(git -C "$repo" rev-parse "$base^{commit}")
archs=${ABLATION_ARCHS:-auto}
dp=${ABLATION_DP_MIB:-6144}
staging=${ABLATION_STAGING_MIB:-2048}
for value in "$dp" "$staging"; do
    if [[ ! $value =~ ^[1-9][0-9]*$ ]]; then echo "Memory limits must be positive MiB" >&2; exit 2; fi
done
patch_hash=$(sha256sum -- "$study/benchmark-only.patch" | awk '{print $1}')
settings="$base $patch_hash $archs $dp $staging"
mkdir -p -- "$work"
if [[ -e $work/source ]]; then
    if [[ ! -f $work/settings.txt || $(cat -- "$work/settings.txt") != "$settings" ]]; then
        echo "WORK_DIR contains a different source/configuration; use a new directory" >&2
        exit 2
    fi
else
    mkdir -- "$work/source"
    git -C "$repo" archive --format=tar "$base" | tar -x -C "$work/source"
    git -C "$work/source" apply "$study/benchmark-only.patch"
    printf '%s\n' "$settings" > "$work/settings.txt"
fi
for prefix in 0 1; do
    flags="-DPARAPOA_ABLATION_PREFIX_SCAN=$prefix -DPARAPOA_ABLATION_DP_MIB=$dp -DPARAPOA_ABLATION_STAGING_MIB=$staging"
    cmake -S "$work/source" -B "$work/build-p$prefix" -DCMAKE_BUILD_TYPE=Release \
        "-DPARAPOA_CUDA_ARCHS=$archs" "-DCMAKE_CUDA_FLAGS=$flags"
    cmake --build "$work/build-p$prefix" -j "${ABLATION_BUILD_JOBS:-4}"
    test -x "$work/build-p$prefix/bin/poa_gpu"
done
