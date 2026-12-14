#!/usr/bin/env python3
"""Verify and pair GPU-resident POA with the seven-optimization Hybrid build."""

import argparse
import csv
import hashlib
import os
import re
import statistics
import subprocess
import time
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build_cpu_opt_gpu_resident" / "bin"
INPUT = ROOT / "data/bench/many-windows.windows.txt"
OUTPUT = ROOT / "data/gpu_resident_experiment"
RESULTS = ROOT / "results"
STAGES = {
    "hybrid": ("pack", "h2d", "kernel", "d2h", "unpack", "fuse", "toposort", "consensus", "total"),
    "resident": ("initgpu", "packgpu", "kernel", "fusegpu", "topogpu", "consgpu",
                 "statsgpu", "outpack", "h2d", "d2h", "schedule", "stateexp", "total"),
}


def verify_build():
    cache = (BUILD.parent / "CMakeCache.txt").read_text()
    expected = {"CMAKE_BUILD_TYPE": "Release", "PARAPOA_CUDA_ARCHS": "86",
                "PARAPOA_PROFILE_STAGES": "OFF", "PARAPOA_PARALLEL_SCAN": "ON",
                "PARAPOA_PARALLEL_WINDOWS": "ON", "PARAPOA_WINDOWS_DYNAMIC": "ON",
                "PARAPOA_PARALLEL_INIT": "ON", "PARAPOA_PARALLEL_PACKING": "ON",
                "PARAPOA_PARALLEL_CONSENSUS": "ON", "PARAPOA_PARALLEL_UNPACKING": "ON"}
    for name, value in expected.items():
        if not re.search(r"^" + name + r":[^=]*=" + value + r"$", cache, re.M):
            raise ValueError(f"build requires {name}={value}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def field(stderr, name):
    match = re.search(r"^\s*" + re.escape(name) + r"\s+([0-9.]+) s", stderr, re.M)
    if not match:
        raise ValueError(f"missing {name}:\n{stderr}")
    return float(match.group(1))


def run(variant, k, check, output):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8",
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY="PASSIVE")
    binary = BUILD / ("poa_gpu" if variant == "hybrid" else "poa_gpu_resident")
    cmd = ["taskset", "-c", "0-7", str(binary), "-d", "0", "-k", str(k)]
    if check:
        cmd.append("--check")
    cmd.extend(["-o", str(output), str(INPUT)])
    start = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, check=True)
    wall = time.perf_counter() - start
    header = re.search(r"^windows (\d+)\s+reads (\d+)\s+k (\d+)\s+steps (\d+)", proc.stderr, re.M)
    graph = re.search(r"graph\s+([0-9.]+) nodes/window, (\d+) duplicate nodes", proc.stderr)
    if not header or not graph or int(header.group(1)) != 2000 or int(header.group(2)) != 60000:
        raise ValueError(proc.stderr)
    row = {"variant": variant, "k": k, "check": check, "input_sha256": sha(INPUT),
           "output_sha256": sha(output), "windows": 2000, "reads": 60000,
           "steps": int(header.group(4)), "process_wall_s": wall,
           "nodes_per_window": float(graph.group(1)), "duplicate_nodes": int(graph.group(2))}
    for name in STAGES[variant]:
        row[name + "_s"] = field(proc.stderr, name)
    batch = re.search(r"(\d+) tasks in (\d+) batches", proc.stderr) if variant == "hybrid" else re.search(r"tasks (\d+) batches (\d+)", proc.stderr)
    if not batch:
        raise ValueError(proc.stderr)
    row.update(tasks=int(batch.group(1)), batches=int(batch.group(2)))
    if variant == "resident":
        for direction in ("h2d", "d2h"):
            match = re.search(r"^" + direction + r"\s+[0-9.]+ s\s+(\d+) bytes", proc.stderr, re.M)
            row[direction + "_bytes"] = int(match.group(1))
        row["peak_vram_mib"] = float(re.search(r"^vram_peak_mib\s+([0-9.]+)", proc.stderr, re.M).group(1))
    return row


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify():
    rows = []
    for k in (1, 2, 4, 8):
        pair = {}
        for variant in ("hybrid", "resident"):
            row = run(variant, k, True, OUTPUT / f"{variant}_check_k{k}.fa")
            pair[variant] = row
            rows.append(row)
            write_csv(RESULTS / "bench_3090_gpu_resident_correctness.csv", rows)
        assert pair["hybrid"]["output_sha256"] == pair["resident"]["output_sha256"], f"FASTA mismatch at k={k}"
        assert pair["hybrid"]["duplicate_nodes"] == pair["resident"]["duplicate_nodes"], f"graph stats mismatch at k={k}"
        print(f"k={k}: SHA-256 {pair['resident']['output_sha256']}", flush=True)


def benchmark(repeats):
    expected = next(row for row in csv.DictReader((RESULTS / "bench_3090_gpu_resident_correctness.csv").open())
                    if row["variant"] == "resident" and int(row["k"]) == 8)["output_sha256"]
    rows = []
    for variant in ("hybrid", "resident"):
        row = run(variant, 8, False, OUTPUT / f"{variant}_warm.fa")
        assert row["output_sha256"] == expected
    for repeat in range(1, repeats + 1):
        pair = {}
        for run_order, variant in enumerate(("hybrid", "resident") if repeat % 2 else ("resident", "hybrid"), 1):
            row = run(variant, 8, False, OUTPUT / f"{variant}_r{repeat}.fa")
            assert row["output_sha256"] == expected
            row.update(repeat=repeat, run_order=run_order, cpu_threads=8, cpus="0-7",
                       gpu=0, omp_wait_policy="PASSIVE", omp_dynamic="FALSE",
                       omp_places="cores", omp_proc_bind="close", profile_stages="OFF")
            pair[variant] = row
            rows.append(row)
            write_csv(RESULTS / "bench_3090_gpu_resident_runs.csv", rows)
        print(f"pair {repeat}: hybrid={pair['hybrid']['total_s']:.3f}s "
              f"resident={pair['resident']['total_s']:.3f}s "
              f"speedup={pair['hybrid']['total_s']/pair['resident']['total_s']:.2f}x", flush=True)
    by = {name: [r for r in rows if r["variant"] == name] for name in ("hybrid", "resident")}
    pairs = [(next(r for r in by["hybrid"] if r["repeat"] == i),
              next(r for r in by["resident"] if r["repeat"] == i)) for i in range(1, repeats + 1)]
    summary = [{"variant": name,
                **{key: statistics.median(r[key] for r in by[name]) for key in by[name][0]
                   if key.endswith("_s") and isinstance(by[name][0][key], (int, float))}}
               for name in by]
    summary.append({"variant": "paired", "speedup_median": statistics.median(a["total_s"] / b["total_s"] for a, b in pairs),
                    "reads_per_second_hybrid": statistics.median(60000 / a["total_s"] for a, _ in pairs),
                    "reads_per_second_resident": statistics.median(60000 / b["total_s"] for _, b in pairs)})
    write_csv(RESULTS / "bench_3090_gpu_resident_summary.csv", summary)


def plot():
    rows = list(csv.DictReader((RESULTS / "bench_3090_gpu_resident_runs.csv").open()))
    pairs = sorted({int(r["repeat"]) for r in rows})
    stage_names = ["Packing", "H2D", "Alignment", "D2H", "Unpacking", "Init/Fusion",
                   "Topo sort", "Consensus + graph stats"]
    keys = {"hybrid": ["pack_s", "h2d_s", "kernel_s", "d2h_s", "unpack_s", "fuse_s", "toposort_s", "consensus_s"],
            "resident": ["packgpu_s", "h2d_s", "kernel_s", "d2h_s", None, "fusegpu_s", "topogpu_s", None]}
    colors = {"hybrid": "#365c91", "resident": "#dd7d2a"}
    vals = {}
    for name in colors:
        subset = [r for r in rows if r["variant"] == name]
        vals[name] = []
        for key in keys[name]:
            if key is None and name == "resident" and len(vals[name]) == 7:
                vals[name].append(statistics.median(float(r["consgpu_s"]) + float(r["statsgpu_s"]) for r in subset))
            else:
                vals[name].append(statistics.median(float(r[key]) for r in subset) if key else 0)
    scale = 660 / max(max(v) for v in vals.values())
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="690" viewBox="0 0 1100 690">',
             '<rect width="1100" height="690" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#17212c} .title{font-size:22px;font-weight:bold}.label{font-size:15px}.small{font-size:13px}</style>',
             '<text class="title" x="35" y="38">RTX 3090: Hybrid vs GPU-resident POA</text>',
             '<text class="label" x="35" y="73">2000 windows · k=8 · 8 CPU threads · five interleaved pairs</text>',
             '<text class="label" x="35" y="111">Total runtime by pair (seconds)</text>']
    max_total = max(float(r["total_s"]) for r in rows) * 1.1
    for idx, pair in enumerate(pairs):
        x = 48 + idx * 190
        parts.append(f'<text class="small" x="{x+55}" y="264">Pair {pair}</text>')
        for j, name in enumerate(colors):
            v = float(next(r["total_s"] for r in rows if r["variant"] == name and int(r["repeat"]) == pair))
            h = v / max_total * 125
            xx = x + j * 60
            parts.append(f'<rect x="{xx}" y="{251-h:.1f}" width="48" height="{h:.1f}" fill="{colors[name]}"/>')
            parts.append(f'<text class="small" x="{xx}" y="{239-h:.1f}">{v:.3f}</text>')
    parts += ['<line x1="35" y1="251" x2="1020" y2="251" stroke="#555"/>',
              '<text class="label" x="35" y="309">Median stage time (seconds)</text>']
    for i, label in enumerate(stage_names):
        y = 337 + i * 41
        parts.append(f'<text class="small" x="35" y="{y+16}">{escape(label)}</text>')
        for j, name in enumerate(colors):
            v = vals[name][i]
            parts.append(f'<rect x="266" y="{y+j*17}" width="{v*scale:.1f}" height="15" fill="{colors[name]}"/>')
            parts.append(f'<text class="small" x="{272+v*scale:.1f}" y="{y+j*17+13}">{v:.3f}</text>')
    parts += ['<rect x="800" y="63" width="15" height="15" fill="#365c91"/><text class="small" x="821" y="76">Hybrid</text>',
              '<rect x="900" y="63" width="15" height="15" fill="#dd7d2a"/><text class="small" x="921" y="76">GPU-resident</text>', '</svg>']
    (RESULTS / "bench_3090_gpu_resident.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    verify_build()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    verify()
    benchmark(args.repeats)
    plot()
