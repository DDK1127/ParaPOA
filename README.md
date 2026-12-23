# ParaPOA

Final project for Parallel Programming (NYCU, Fall 2026).

## Problem

Long-read sequencers (Oxford Nanopore, PacBio) produce reads with 5–15% errors. To recover the true sequence of a region, all reads covering it are aligned and a consensus is taken by voting. Partial Order Alignment (POA) does this by building a graph: each read is aligned to the graph with dynamic programming and then fused into it, and the consensus is the heaviest path.

The DP alignment takes over 90% of the run time. Existing tools parallelize it across windows (Racon, cudapoa) or inside a single alignment (SIMD in spoa and abPOA), but within a window the reads are still added one at a time, because each read is aligned to the graph left by the previous one.

Since POA only ever adds nodes and edges, an alignment against an older version of the graph is still a valid path in the newer one. ParaPOA uses this to align k reads of a window at the same time against the same graph snapshot, then fuses them one by one. The question we study is how much speedup this gives on a GPU and how much consensus accuracy it costs as k grows.

- Input: windows, each with a backbone sequence and the reads covering it
- Output: one consensus sequence per window

See [docs/background.md](docs/background.md) (in Chinese) for an introduction to POA, [docs/observations.md](docs/observations.md) for what the experiments show, and [proposal/](proposal) for the full design.

## Build

Requirements: a C++17 compiler, CMake 3.18+, and Python 3. The GPU code also needs the CUDA Toolkit (11.5+) and an NVIDIA GPU.

macOS / Linux:

```bash
make          # cmake -S . -B build && cmake --build build
make test
```

Windows:

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Binaries are written to `build/bin/`.

On the lab server, point CMake to CUDA 12.4 first (the default `nvcc` there is 11.5):

```bash
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc
```

### Fresh checkout on Linux / WSL

All source files and the fixed correctness datasets are tracked in Git.
Generated inputs, build directories and CPU reference caches are recreated
locally. From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
./build/bin/gpu_check
```

The CUDA build should list seven tests with OpenMP, including `gpu_align`, `golden_gpu`
and `golden_gpu_resident`. If CMake reports `No CUDA compiler found`, it builds CPU tools
and four tests. Standard `/usr/local/cuda/bin/nvcc` installations are found
automatically; for another installation, set `CUDACXX` before configuring or
pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`. Use `-DPARAPOA_CUDA=OFF` for an
explicit CPU-only build. GPU execution requires a compatible NVIDIA driver;
WSL uses the Windows host's NVIDIA driver.

## GPU

Final results are measured on an RTX A6000. You are welcome to run on your own GPU as well and compare how the results differ.

Run `build/bin/gpu_check` to check that your GPU works. If it reports `no kernel image is available`, rebuild for your GPU, e.g. `cmake -S . -B build -DPARAPOA_CUDA_ARCHS=89`.

## Usage

```bash
# simulate 100 windows with 30 reads each
python3 tools/simulate.py -o data/small --windows 100 --reads 30

# standard POA (k = 1)
./build/bin/poa_seq -o data/small.k1.fa data/small.windows.txt
./build/bin/poa_eval data/small.k1.fa data/small.truth.fa

# the same on 24 CPU threads (one window per thread; needs OpenMP, same output)
./build/bin/poa_seq -t 24 -o data/small.k1.t24.fa data/small.windows.txt

# snapshot-parallel POA: align 4 reads against the same graph, then fuse
./build/bin/poa_seq -k 4 -o data/small.k4.fa data/small.windows.txt
./build/bin/poa_eval data/small.k4.fa data/small.truth.fa   # accuracy vs. truth
./build/bin/poa_eval data/small.k4.fa data/small.k1.fa      # difference from k = 1

# same on the GPU (output is identical to poa_seq with the same -k)
./build/bin/poa_gpu -k 4 -o data/small.gpu.k4.fa data/small.windows.txt

# force 32-bit scores for a comparison; default auto uses safe 16-bit tables
./build/bin/poa_gpu --score-bits 32 -k 4 -o data/small.gpu32.k4.fa data/small.windows.txt

# compare alignment scheduling; outputs match for the same input and k
./build/bin/poa_gpu --scheduler static -k 4 -o data/small.static.fa data/small.windows.txt
./build/bin/poa_gpu --scheduler queue -k 4 -o data/small.queue.fa data/small.windows.txt
```

Both programs print the time spent in each stage to stderr. `--check` validates every fused path and graph.

GPU scheduling defaults to `--scheduler auto`. Large task sets can use
persistent blocks with four independent warp workers per block. Workers
take largest-first alignment jobs from an atomic queue and reuse private
DP slots. Auto requires at least two waves of the occupancy ceiling and
rejects a pool estimate larger than the tasks' combined DP tables; smaller
or unsuitable task sets use the static grid. `--scheduler queue` forces the
queue, and `--queue-workers N` caps the number of warp workers. Limits are
queried from the selected GPU. CPU fusion still runs in the original read
order after each snapshot group; the queue schedules ready alignments.

### CPU-side parallelism and the GPU-resident variant

`poa_gpu` keeps fusion, sorting and consensus on the CPU. These CMake options
(all `OFF` by default, OpenMP required) parallelize that work across windows:
`PARAPOA_PARALLEL_WINDOWS`, `PARAPOA_WINDOWS_DYNAMIC`, `PARAPOA_PARALLEL_INIT`,
`PARAPOA_PARALLEL_PACKING`, `PARAPOA_PARALLEL_CONSENSUS` and
`PARAPOA_PARALLEL_UNPACKING`. `PARAPOA_PROFILE_STAGES` adds detailed timings.

`poa_gpu_resident` is a separate program that keeps the whole window loop on
the GPU. It has its own kernels, configured at build time with
`PARAPOA_PARALLEL_SCAN`, `PARAPOA_GPU_CSR_SNAPSHOT`, `PARAPOA_DP_INT16` and
`PARAPOA_ALIGN_THREADS`; it does not accept `--score-bits`, `--scheduler` or
`--queue-workers`.

`PARAPOA_PARALLEL_SCAN` does not affect `poa_gpu`, which always uses the warp
prefix scan. The RTX 3090 `poa_gpu` measurements in `results/` predate the
warp scan, 16-bit scores and work queue. To reproduce them, including
`tools/bench_scan_experiment.py`, check out commit `0982d10`.

Benchmark (CPU vs. GPU with k = 1, 2, 4, 8 on three simulated datasets):

```bash
python3 tools/bench.py --device 0 --out build/bench-local.csv
python3 tools/bench.py --quick --out build/bench-quick-local.csv
```

The Python benchmark generates its own inputs. To run the complete paired
16/32-bit comparison and all 28 strict dataset/k checks on Linux / WSL:

```bash
bash tools/bench_scores_all.sh build/bin/poa_gpu data 3 build/scores-local.csv
bash tools/validate_gpu.sh build build/cpu-reference build/validation-local.csv
```

Both shell commands generate missing full/quick datasets automatically using
`tools/prepare_bench.sh`. You can also run `bash tools/prepare_bench.sh data`
to prepare inputs without running a benchmark. They use Python's standard
library; no Python packages or preserved binaries are needed for the current
16/32-bit comparison. The first strict validation run computes fresh CPU
references. Use `--reuse-cpu` only for later GPU-only changes with the same
inputs. See [results](results/README.md) for rebuilding the historical serial
baseline when reproducing the Prefix Scan comparison.

To compare static scheduling with Auto and explicitly validate the queue:

```bash
bash tools/bench_queue_all.sh build/bin/poa_gpu data 3 build/queue-local.csv
PARAPOA_GPU_SCHEDULER=queue bash tools/validate_gpu.sh build build/cpu-reference build/queue-validation.csv
```

The full queue benchmark accepts an optional final `queue` argument to
compare forced queue scheduling instead of Auto. `tools/bench_queue.sh`
accepts a single dataset/k. Queue timing and memory effects depend on the
workload; [results](results/README.md#gpu-alignment-work-queue) include all
12 standard configurations and record when Auto kept the static path.

Input format:

```
W <window_id> <num_reads>
<backbone>
<read 1>
...
<read num_reads>
```

Outputs and the truth file are FASTA with names `w<window_id>`.

## TODO

Core:

- [x] Sequential CPU POA: graph, DP alignment, fusion, consensus
- [x] Datasets and correctness tests: deletions, multi-branch graphs, fixed inputs with expected outputs
- [x] Basic GPU POA (k = 1), matching the CPU output window by window
- [x] Snapshot-parallel POA on the GPU (k = 2)
- [x] Graph consistency and accuracy: DAG checks, duplicate node counts, consensus accuracy
- [x] Benchmark and analysis: CPU sequential vs. GPU k = 1, 2, 4, 8 (see [results](results/README.md))
- [x] Realistic datasets (Badread on a bacterial genome; see [accuracy](results/badread/README.md))
- [x] Final comparison of all variants on one machine (see [final results](results/final/README.md))
- [ ] Real ONT reads
- [ ] Comparison with spoa, abPOA and cudapoa

Optional, in order of priority:

- [x] Snapshot k = 4, 8
- [x] OpenMP CPU baseline (`poa_seq -t N`, one window per thread)
- [x] GPU alignment work queue (persistent warp workers, largest-first jobs and reusable DP slots)
- [x] Parallel prefix scan for the row dependency in the DP (warp shuffles; see [measurements](results/README.md#warp-prefix-scan-on-rtx-3060wsl))
- [x] 16-bit DP scores (packed storage, int32 arithmetic and automatic overflow fallback)
- [ ] Adaptive group size
- [ ] Adaptive banding
- [ ] Duplicate node merging
- [ ] DAG-level parallelism
- [x] GPU-resident window loop (fusion, topological sort and consensus)
