#!/usr/bin/env bash
# Mixed-level factorial: k in {1,2,4,8} x scan x compact scores x queue.
set -euo pipefail
export LC_ALL=C
if (( $# != 3 )); then echo "usage: $0 WORK_DIR REPEATS OUTPUT_DIR" >&2; exit 2; fi
work=$(realpath -- "$1") repeats=$2
output=$(realpath -m -- "$3")
if [[ ! $repeats =~ ^[1-9][0-9]*$ ]]; then echo "REPEATS must be positive" >&2; exit 2; fi
study=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$study/../.." && pwd)
read -r base patch_hash archs dp staging < "$work/settings.txt"
data=${ABLATION_DATA_DIR:-$work/data}
cpu="$work/build-p1/bin/poa_seq"
evaluator="$work/build-p1/bin/poa_eval"
cpu_hash=$(sha256sum -- "$cpu" | awk '{print $1}')
declare -A binary_hash
for prefix in 0 1; do
    test -x "$work/build-p$prefix/bin/poa_gpu"
    binary_hash[$prefix]=$(sha256sum -- "$work/build-p$prefix/bin/poa_gpu" | awk '{print $1}')
done
bash "$work/source/tools/prepare_bench.sh" "$data"
read -ra cases <<< "${ABLATION_CASES:-tests/data/basic tests/data/varied bench-quick/many-windows bench-quick/few-windows bench/many-windows bench/few-windows bench/varied-reads}"
read -ra ks <<< "${ABLATION_KS:-1 2 4 8}"
if [[ ${ks[0]} != 1 ]]; then echo "ABLATION_KS must start with 1 (the snapshot baseline)" >&2; exit 2; fi
for k in "${ks[@]}"; do
    case $k in 1|2|4|8) ;; *) echo "Supported k values: 1 2 4 8" >&2; exit 2 ;; esac
done
variants=(none P I Q PI PQ IQ PIQ PIQ-auto)
configs=()
for variant in "${variants[@]}"; do
    for k in "${ks[@]}"; do configs+=("$k:$variant"); done
done
mkdir -p -- "$output" "$work/cpu-reference"
if [[ -e $output/measurements.csv ]]; then echo "Use a fresh OUTPUT_DIR" >&2; exit 2; fi
tmp=$(mktemp -d)
cleanup() {
    code=$?
    if (( code == 0 )); then rm -rf -- "$tmp"; else echo "Failure logs retained in $tmp" >&2; fi
}
trap cleanup EXIT
printf 'dataset,k,variant,repeat,position,prefix_scan,score_mode,scheduler,total_s,kernel_s,pack_s,h2d_s,d2h_s,unpack_s,fuse_s,toposort_s,consensus_s,peak_dp_bytes,batches,queued_tasks,queue_batches,max_workers,int16_tasks,int32_tasks,input_sha256,output_sha256,binary_sha256\n' > "$output/measurements.csv"
printf 'dataset,k,windows,reads,truth_identity,truth_delta_pp,same_k1_windows,same_k1_pct,identity_to_k1,avg_nodes_per_window,duplicate_nodes,duplicate_nodes_pct,input_sha256,output_sha256\n' > "$output/accuracy.csv"
printf 'dataset,k,variant,windows,reads,truth_identity,truth_delta_pp,same_k1_pct,cpu_gpu_identical,graph_stats_equal,input_sha256,output_sha256\n' > "$output/validation.csv"
{
    date -u '+started_utc=%Y-%m-%dT%H:%M:%SZ'
    printf 'production_base=%s\nbenchmark_patch_sha256=%s\n' "$base" "$patch_hash"
    printf 'prefix0_binary_sha256=%s\nprefix1_binary_sha256=%s\ncpu_binary_sha256=%s\n' "${binary_hash[0]}" "${binary_hash[1]}" "$cpu_hash"
    printf 'archs=%s\ndp_cap_mib=%s\nstaging_cap_mib=%s\nrepeats=%s\n' "$archs" "$dp" "$staging" "$repeats"
    printf 'datasets=%s\nk_levels=%s\n' "${cases[*]}" "${ks[*]}"
    printf 'ordering=rotate and reverse all k/variant configurations within each dataset and repeat\n'
    uname -a
    awk '/^model name[[:space:]]*:/ { sub(/^[^:]*:[[:space:]]*/, ""); print "cpu_model=" $0; exit }' /proc/cpuinfo
    grep -h -E '^set\(CMAKE_(CXX|CUDA)_COMPILER_(ID|VERSION) ' "$work/build-p1"/CMakeFiles/*/CMake*Compiler.cmake || true
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu,clocks.sm --format=csv
    fi
} > "$output/environment.txt"

declare -A reference truth delta same_k1 nodes duplicates output_hash
prepare_reference() {
    local k=$1
    local file="$work/cpu-reference/$dataset.k$k.fa"
    mkdir -p -- "$(dirname -- "$file")"
    if [[ ! -s $file || ! -s $file.stats || ! -f $file.input.sha256 || ! -f $file.cpu.sha256 ]] ||
        [[ $(cat -- "$file.input.sha256") != "$input_hash" || $(cat -- "$file.cpu.sha256") != "$cpu_hash" ]]; then
        if ! "$cpu" --check -k "$k" -o "$file" "$input" 2> "$file.stats"; then cat -- "$file.stats" >&2; exit 1; fi
        printf '%s\n' "$input_hash" > "$file.input.sha256"
        printf '%s\n' "$cpu_hash" > "$file.cpu.sha256"
    fi
    reference[$k]=$file
    "$evaluator" "$file" "${input%.windows.txt}.truth.fa" > "$tmp/truth.log"
    awk -v n="$windows" '$1 == "compared" { seen=1; if ($2!=n || $4!=0) exit 1 }
        END { if (!seen) exit 1 }' "$tmp/truth.log"
    truth[$k]=$(awk '$1=="identity" {print $2}' "$tmp/truth.log")
    delta[$k]=$(awk -v now="${truth[$k]}" -v baseline="${truth[1]}" 'BEGIN {printf "%.6f",100*(now-baseline)}')
    local exact identity_to_k1 same_pct dup_pct
    if (( k == 1 )); then exact=$windows; identity_to_k1=1.00000; else
        "$evaluator" "$file" "${reference[1]}" > "$tmp/k1.log"
        exact=$(awk '$1=="compared" {print $6}' "$tmp/k1.log")
        identity_to_k1=$(awk '$1=="identity" {print $2}' "$tmp/k1.log")
    fi
    same_pct=$(awk -v exact="$exact" -v n="$windows" 'BEGIN {printf "%.6f",100*exact/n}')
    same_k1[$k]=$same_pct
    nodes[$k]=$(awk '$1=="graph" {print $2}' "$file.stats")
    duplicates[$k]=$(awk '$1=="graph" {print $4}' "$file.stats")
    dup_pct=$(awk '$1=="graph" {gsub(/[()%]/,"",$7); print $7}' "$file.stats")
    output_hash[$k]=$(sha256sum -- "$file" | awk '{print $1}')
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$dataset" "$k" "$windows" "$reads" \
        "${truth[$k]}" "${delta[$k]}" "$exact" "$same_pct" "$identity_to_k1" "${nodes[$k]}" \
        "${duplicates[$k]}" "$dup_pct" "$input_hash" "${output_hash[$k]}" >> "$output/accuracy.csv"
}

configure_variant() {
    prefix=0 score=32 scheduler=static
    case $1 in
        none) ;; P) prefix=1 ;; I) score=auto ;; Q) scheduler=queue ;;
        PI) prefix=1 score=auto ;; PQ) prefix=1 scheduler=queue ;; IQ) score=auto scheduler=queue ;;
        PIQ) prefix=1 score=auto scheduler=queue ;; PIQ-auto) prefix=1 score=auto scheduler=auto ;;
        *) echo "Unknown variant: $1" >&2; exit 2 ;;
    esac
}

run_one() {
    local k=$1 variant=$2 repeat=$3 position=$4 checked=$5
    configure_variant "$variant"
    local extra=()
    if [[ $checked == yes ]]; then extra+=(--check); fi
    local binary="$work/build-p$prefix/bin/poa_gpu"
    if ! "$binary" --score-bits "$score" --scheduler "$scheduler" "${extra[@]}" \
        -k "$k" -o "$tmp/gpu.fa" "$input" 2> "$tmp/gpu.log"; then
        cat -- "$tmp/gpu.log" >&2; exit 1
    fi
    cmp -- "${reference[$k]}" "$tmp/gpu.fa"
    if ! awk -v p="$prefix" -v dp="$dp" -v stage="$staging" -v score="$score" \
        -v schedule="$scheduler" -v reads="$reads" -v nodes="${nodes[$k]}" -v dup="${duplicates[$k]}" '
        $1=="ablation" {saw=1; actualp=$2; actualdp=$3; actualstage=$4}
        $1=="scores" {n16=$2; n32=$5}
        $1=="scheduler" {actual=$2; sub(/;$/,"",actual); queued=$3}
        $1=="graph" {actualnodes=$2; actualdup=$4}
        END {
            if (!saw || actualp!=p || actualdp!=dp || actualstage!=stage || actual!=schedule ||
                n16+n32!=reads || (score=="32" && n16!=0) || actualnodes!=nodes || actualdup!=dup ||
                (schedule=="static" && queued!=0) || (schedule=="queue" && queued!=reads)) exit 1
        }' "$tmp/gpu.log"; then
        echo "Feature/graph-stat check failed: $dataset k=$k $variant" >&2
        cat -- "$tmp/gpu.log" >&2; exit 1
    fi
    if (( repeat == 0 )); then
        printf '%s,%s,%s,%s,%s,%s,%s,%s,yes,yes,%s,%s\n' "$dataset" "$k" "$variant" "$windows" "$reads" \
            "${truth[$k]}" "${delta[$k]}" "${same_k1[$k]}" "$input_hash" "${output_hash[$k]}" >> "$output/validation.csv"
    else
        awk -v dataset="$dataset" -v k="$k" -v variant="$variant" -v repeat="$repeat" -v position="$position" \
            -v p="$prefix" -v score="$score" -v scheduler="$scheduler" -v input="$input_hash" \
            -v output="${output_hash[$k]}" -v binary="${binary_hash[$prefix]}" '
            $1=="total" {total=$2} $1=="kernel" {kernel=$2}
            $1=="pack" {pack=$2} $1=="h2d" {h2d=$2} $1=="d2h" {d2h=$2} $1=="unpack" {unpack=$2}
            $1=="fuse" {fuse=$2} $1=="toposort" {topo=$2} $1=="consensus" {consensus=$2}
            $1=="align" {batches=$(NF-1)} $1=="scores" {peak=$10; n16=$2; n32=$5}
            $1=="scheduler" {queued=$3; qbatches=$7; workers=$11}
            END {
                if (total=="" || kernel=="" || peak=="") exit 1
                printf "%s,%d,%s,%d,%d,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
                    dataset,k,variant,repeat,position,p,score,scheduler,total,kernel,pack,h2d,d2h,unpack,
                    fuse,topo,consensus,peak,batches,queued,qbatches,workers,n16,n32,input,output,binary
            }' "$tmp/gpu.log" >> "$output/measurements.csv"
    fi
}

dataset_number=0
for dataset in "${cases[@]}"; do
    case $dataset in
        tests/*) input="$work/source/$dataset.windows.txt" ;;
        bench/*|bench-quick/*) input="$data/$dataset.windows.txt" ;;
        *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
    esac
    input_hash=$(sha256sum -- "$input" | awk '{print $1}')
    windows=$(awk '$1=="W" {n++} END {print n}' "$input")
    reads=$(awk '$1=="W" {n+=$3} END {print n}' "$input")
    printf '%s CPU references: %s\n' "$(date -u '+%H:%M:%S')" "$dataset"
    for k in "${ks[@]}"; do prepare_reference "$k"; done
    printf '%s validate/warm-up: %s (%s configurations)\n' "$(date -u '+%H:%M:%S')" "$dataset" "${#configs[@]}"
    for config in "${configs[@]}"; do run_one "${config%%:*}" "${config#*:}" 0 0 yes; done
    if [[ $dataset == bench/* ]]; then
        for (( repeat=1; repeat<=repeats; ++repeat )); do
            for (( position=0; position<${#configs[@]}; ++position )); do
                index=$(( (position+11*repeat+5*dataset_number)%${#configs[@]} ))
                if (( repeat%2==0 )); then index=$(( ${#configs[@]}-1-index )); fi
                config=${configs[index]}
                run_one "${config%%:*}" "${config#*:}" "$repeat" "$position" no
            done
            printf '%s measured %s round=%s/%s (%s configurations)\n' "$(date -u '+%H:%M:%S')" "$dataset" "$repeat" "$repeats" "${#configs[@]}"
        done
    fi
    dataset_number=$((dataset_number+1))
done
awk -v out="$output" -f "$study/analyze.awk" "$output/accuracy.csv" "$output/measurements.csv"
{
    date -u '+finished_utc=%Y-%m-%dT%H:%M:%SZ'
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi --query-gpu=name,memory.free,temperature.gpu,clocks.sm --format=csv
    fi
} >> "$output/environment.txt"
echo "complete: $output"
