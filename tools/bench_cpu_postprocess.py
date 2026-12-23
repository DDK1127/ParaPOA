#!/usr/bin/env python3
"""Build and compare three independent CPU post-processing optimizations."""

import argparse
import hashlib
import os
import statistics
import subprocess
import time

import bench
from bench_window_scaling_profile import DETAILS
from bench_window_sweep import parse_run, write_csv


ROOT = bench.ROOT
SOURCE = os.path.join(ROOT, "data/bench/many-windows.windows.txt")
OUTDIR = os.path.join(ROOT, "data/cpu_postprocess")
RESULTS = os.path.join(ROOT, "results")
VARIANTS = {
    "baseline": (),
    "packing": ("PACKING",),
    "consensus": ("CONSENSUS",),
    "unpacking": ("UNPACKING",),
    "all": ("PACKING", "CONSENSUS", "UNPACKING"),
}
OLD_FLAGS = ("SCAN", "WINDOWS", "INIT")


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def old_cache(name):
    path = os.path.join(ROOT, "build_scan_windows_dynamic_init/CMakeCache.txt")
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.startswith(name + ":"):
                return line.partition("=")[2].strip()
    raise ValueError(f"missing {name} in {path}")


def build_dir(variant, profile):
    return os.path.join(ROOT, "build_cpu_opt_" + variant + ("_profile" if profile else ""))


def verify_build(variant, profile):
    path = os.path.join(build_dir(variant, profile), "CMakeCache.txt")
    with open(path, encoding="utf-8") as stream:
        cache = {line.split(":", 1)[0]: line.partition("=")[2].strip()
                 for line in stream if ":" in line and "=" in line and not line.startswith("//")}
    expected = {f"PARAPOA_PARALLEL_{name}": "ON" for name in OLD_FLAGS}
    expected.update({"PARAPOA_WINDOWS_DYNAMIC": "ON", "PARAPOA_CUDA_ARCHS": "86",
                     "PARAPOA_PROFILE_STAGES": "ON" if profile else "OFF",
                     "CMAKE_BUILD_TYPE": "Release"})
    for name in ("PACKING", "CONSENSUS", "UNPACKING"):
        expected[f"PARAPOA_PARALLEL_{name}"] = "ON" if name in VARIANTS[variant] else "OFF"
    for name in ("CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_HOST_COMPILER"):
        expected[name] = old_cache(name)
    for name, value in expected.items():
        if cache.get(name) != value:
            raise ValueError(f"{path}: expected {name}={value}, got {cache.get(name)}")


def build(profile):
    compilers = {
        "CMAKE_CXX_COMPILER": old_cache("CMAKE_CXX_COMPILER"),
        "CMAKE_CUDA_COMPILER": old_cache("CMAKE_CUDA_COMPILER"),
        "CMAKE_CUDA_HOST_COMPILER": old_cache("CMAKE_CUDA_HOST_COMPILER"),
    }
    for variant, enabled in VARIANTS.items():
        flags = {f"PARAPOA_PARALLEL_{name}": "ON" for name in OLD_FLAGS}
        flags.update({"PARAPOA_WINDOWS_DYNAMIC": "ON", "PARAPOA_CUDA_ARCHS": "86",
                      "PARAPOA_PROFILE_STAGES": "ON" if profile else "OFF",
                      "CMAKE_BUILD_TYPE": "Release", **compilers})
        for name in ("PACKING", "CONSENSUS", "UNPACKING"):
            flags[f"PARAPOA_PARALLEL_{name}"] = "ON" if name in enabled else "OFF"
        cmd = ["cmake", "-S", ROOT, "-B", build_dir(variant, profile)]
        cmd += [f"-D{name}={value}" for name, value in flags.items()]
        print("configure", variant, "profile" if profile else "formal", flush=True)
        subprocess.run(cmd, check=True)
        subprocess.run(["cmake", "--build", build_dir(variant, profile), "-j", "8"],
                       check=True)


def run(variant, profile, output):
    verify_build(variant, profile)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY="PASSIVE")
    binary = os.path.join(build_dir(variant, profile), "bin/poa_gpu")
    cmd = ["taskset", "-c", "0-7", binary, "-d", "0", "-k", "8",
           "-o", output, SOURCE]
    start = time.perf_counter()
    process = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    wall = time.perf_counter() - start
    values = parse_run(process.stderr)
    values["initgraph_s"] = bench.seconds(process.stderr, "initgraph")
    if (values["reads_total"] != 60000 or values["tasks"] != 60000
            or values["steps"] != 4 or values["initgraph_s"] != values["initgraph_s"]):
        raise ValueError(f"unexpected workload: {process.stderr}")
    details = {}
    if profile:
        details = {f"{name}_s": bench.seconds(process.stderr, name)
                   for name in DETAILS if name != "initgraph"}
        if any(value != value for value in details.values()):
            raise ValueError(f"missing profile detail: {process.stderr}")
    return {"variant": variant, "profile_stages": "ON" if profile else "OFF",
            "windows": 2000, "reads_per_window": 30, "window_bp": 500,
            "k": 8, "cpu_threads": 8, "cpus": "0-7", "gpu": 0,
            "omp_dynamic": "FALSE", "omp_places": "cores",
            "omp_proc_bind": "close", "omp_wait_policy": "PASSIVE",
            "input_sha256": sha(SOURCE), "output_sha256": sha(output),
            "process_wall_s": wall, **values, **details}


def benchmark(repeats):
    path = os.path.join(RESULTS, "bench_3090_cpu_postprocess_runs.csv")
    rows = []
    expected_hash = None
    for variant in VARIANTS:
        if variant == "baseline":
            continue
        for warm in ("baseline", variant):
            result = run(warm, False, os.path.join(OUTDIR, "result.fa"))
            if expected_hash is None:
                expected_hash = result["output_sha256"]
            if result["output_sha256"] != expected_hash:
                raise RuntimeError(f"warm-up FASTA mismatch: {variant}")
        deltas = []
        for repeat in range(1, repeats + 1):
            order = ("baseline", variant) if repeat % 2 else (variant, "baseline")
            pair = {}
            for run_order, name in enumerate(order, 1):
                row = {"comparison": variant, "repeat": repeat, "run_order": run_order,
                       **run(name, False, os.path.join(OUTDIR, "result.fa"))}
                rows.append(row)
                pair[name] = row
                write_csv(path, rows)
            if any(row["output_sha256"] != expected_hash for row in pair.values()):
                raise RuntimeError(f"FASTA mismatch: {variant} repeat={repeat}")
            deltas.append(pair["baseline"]["total_s"] / pair[variant]["total_s"])
            print(f"{variant} {repeat}/{repeats}: baseline={pair['baseline']['total_s']:.3f}s "
                  f"{variant}={pair[variant]['total_s']:.3f}s", flush=True)
        print(f"{variant}: paired median speedup={statistics.median(deltas):.3f}x", flush=True)
    print(path)


def profile(repeats):
    path = os.path.join(RESULTS, "bench_3090_cpu_postprocess_diagnostic_runs.csv")
    rows = []
    expected_hash = None
    for variant in VARIANTS:
        warm = run(variant, True, os.path.join(OUTDIR, "result.fa"))
        if expected_hash is None:
            expected_hash = warm["output_sha256"]
        if warm["output_sha256"] != expected_hash:
            raise RuntimeError(f"profile warm-up FASTA mismatch: {variant}")
        for repeat in range(1, repeats + 1):
            row = {"repeat": repeat,
                   **run(variant, True, os.path.join(OUTDIR, "result.fa"))}
            if row["output_sha256"] != expected_hash:
                raise RuntimeError(f"profile FASTA mismatch: {variant} repeat={repeat}")
            rows.append(row)
            write_csv(path, rows)
            print(f"diagnostic {variant} {repeat}/{repeats}: pack={row['pack_s']:.3f}s "
                  f"unpack={row['unpack_s']:.3f}s consensus={row['consensus_s']:.3f}s",
                  flush=True)
    print(path)


def test():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    for variant in VARIANTS:
        print("ctest", variant, flush=True)
        subprocess.run(["ctest", "--test-dir", build_dir(variant, False),
                        "--output-on-failure", "-j", "4"], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("build", "build-profile", "test", "bench", "profile"),
                        required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if not os.path.isfile(SOURCE):
        parser.error(f"missing input: {SOURCE}")
    os.makedirs(OUTDIR, exist_ok=True)
    if args.phase == "build":
        build(False)
    elif args.phase == "build-profile":
        build(True)
    elif args.phase == "test":
        test()
    elif args.phase == "bench":
        benchmark(args.repeats)
    else:
        profile(args.repeats)


if __name__ == "__main__":
    main()
