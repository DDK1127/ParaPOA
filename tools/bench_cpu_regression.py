#!/usr/bin/env python3
"""Controlled 2k-window CPU regression study; no algorithm changes."""

import argparse
import csv
import hashlib
import os
import random
import re
import statistics
import subprocess
import time

import bench
from bench_window_sweep import parse_run, write_csv


ROOT = bench.ROOT
SOURCE = os.path.join(ROOT, "data/bench/many-windows.windows.txt")
OUTDIR = os.path.join(ROOT, "data/cpu_regression")
VARIANTS = {
    "original": "build",
    "scan": "build_scan",
    "scan_windows": "build_scan_windows",
    "scan_windows_dynamic": "build_scan_windows_dynamic",
    "scan_windows_init": "build_scan_windows_init",
    "windows_dynamic_init": "build_windows_dynamic_init",
    "final": "build_scan_windows_dynamic_init",
}
STAGES = ("pack_s", "consensus_s", "total_s", "fuse_s", "toposort_s",
          "kernel_s", "unpack_s", "initgraph_s")


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cores(placement, threads):
    if placement == "socket0":
        return list(range(threads))
    # Equal physical cores from both sockets; one thread cannot span sockets.
    left = (threads + 1) // 2
    right = threads // 2
    return list(range(left)) + list(range(8, 8 + right))


def run(variant, placement, policy, threads, device, output, diagnostic=False):
    cpus = cores(placement, threads)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND="close",
               OMP_WAIT_POLICY=policy)
    binary = os.path.join(ROOT, VARIANTS[variant], "bin/poa_gpu")
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), binary, "-d", "0",
           "-k", "8", "-o", output, SOURCE]
    started = time.perf_counter()
    if diagnostic:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=env)
        samples = []
        while proc.poll() is None:
            samples.append(sample(proc.pid, cpus))
            time.sleep(0.1)
        _, stderr = proc.communicate()
        if proc.returncode:
            raise RuntimeError(f"{cmd}: {stderr}")
    else:
        result = subprocess.run(cmd, capture_output=True, text=True, env=env,
                                check=True)
        stderr = result.stderr
        samples = []
    wall = time.perf_counter() - started
    values = parse_run(stderr)
    values["initgraph_s"] = bench.seconds(stderr, "initgraph")
    if values["initgraph_s"] != values["initgraph_s"]:
        raise ValueError(f"missing initgraph: {stderr}")
    row = {"variant": variant, "placement": placement, "policy": policy,
           "threads": threads, "cpus": ",".join(map(str, cpus)),
           "output_sha256": sha(output), "process_wall_s": wall, **values}
    if diagnostic:
        nonempty = [item for item in samples if item["anon_pages"]]
        peak = max(nonempty, key=lambda item: item["anon_pages"],
                   default={"anon_n0": 0, "anon_n1": 0})
        row.update({"samples": len(samples),
                    "anon_n0_pages_max": peak["anon_n0"],
                    "anon_n1_pages_max": peak["anon_n1"],
                    "freq_mhz_median": statistics.median(
                        s["freq_mhz"] for s in samples if s["freq_mhz"])
                    if any(s["freq_mhz"] for s in samples) else None,
                    "migrations_max": max((s["migrations"] for s in samples), default=0)})
    return row


def sample(pid, cpus):
    n0 = n1 = 0
    try:
        with open(f"/proc/{pid}/numa_maps", encoding="utf-8") as stream:
            for line in stream:
                if " anon=" not in line:
                    continue
                n0 += sum(int(x) for x in re.findall(r"\bN0=(\d+)", line))
                n1 += sum(int(x) for x in re.findall(r"\bN1=(\d+)", line))
    except (FileNotFoundError, PermissionError):
        pass
    freqs = []
    for cpu in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq") as f:
                freqs.append(int(f.read()) / 1000)
        except (FileNotFoundError, PermissionError):
            pass
    migrations = 0
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{tid}/sched") as f:
                match = re.search(r"^se\.nr_migrations\s*:\s*(\d+)", f.read(), re.M)
            if match:
                migrations += int(match.group(1))
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        pass
    return {"anon_n0": n0, "anon_n1": n1, "anon_pages": n0 + n1,
            "freq_mhz": statistics.mean(freqs) if freqs else 0,
            "migrations": migrations}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("matrix", "ab", "placement", "policy",
                                        "diagnostic"), required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("repeats must be positive")
    os.makedirs(OUTDIR, exist_ok=True)
    if not os.path.isfile(SOURCE):
        ap.error(f"missing input: {SOURCE}")
    for name, build in VARIANTS.items():
        if not os.path.isfile(os.path.join(ROOT, build, "bin/poa_gpu")):
            ap.error(f"missing {name} build")
    source_sha = sha(SOURCE)
    path = os.path.join(ROOT, "results", f"bench_3090_cpu_regression_{args.phase}_runs.csv")
    rows = []
    if args.phase == "matrix":
        conditions = [(p, q, t) for p in ("socket0", "cross_socket")
                      for q in ("ACTIVE", "PASSIVE") for t in (1, 2, 4, 8)]
        random.Random(21).shuffle(conditions)
        for position, (placement, policy, threads) in enumerate(conditions, 1):
            for variant in ("original", "final"):
                run(variant, placement, policy, threads, args.device,
                    os.path.join(OUTDIR, "warm.fa"))
            for repeat in range(1, args.repeats + 1):
                pair = {}
                order = ("original", "final") if repeat % 2 else ("final", "original")
                for run_order, variant in enumerate(order, 1):
                    row = {"phase": "matrix", "condition_order": position,
                           "repeat": repeat, "run_order": run_order,
                           "input_sha256": source_sha,
                           **run(variant, placement, policy, threads, args.device,
                                 os.path.join(OUTDIR, "result.fa"))}
                    rows.append(row)
                    pair[variant] = row
                    write_csv(path, rows)
                if pair["original"]["output_sha256"] != pair["final"]["output_sha256"]:
                    raise RuntimeError(f"FASTA mismatch: {placement} {policy} {threads} r{repeat}")
            print(f"matrix {position}/{len(conditions)} {placement} {policy} {threads}t "
                  f"orig/final pack {statistics.median(r['pack_s'] for r in rows if r['condition_order']==position and r['variant']=='original'):.3f}/"
                  f"{statistics.median(r['pack_s'] for r in rows if r['condition_order']==position and r['variant']=='final'):.3f}s", flush=True)
    elif args.phase == "ab":
        for policy in ("ACTIVE", "PASSIVE"):
            variants = list(VARIANTS)
            for variant in variants:
                run(variant, "socket0", policy, 8, args.device,
                    os.path.join(OUTDIR, "warm.fa"))
            for repeat in range(1, args.repeats + 1):
                order = variants[:]
                random.Random(21 + repeat).shuffle(order)
                hashes = set()
                for run_order, variant in enumerate(order, 1):
                    row = {"phase": "ab", "condition_order": 0, "repeat": repeat,
                           "run_order": run_order, "input_sha256": source_sha,
                           **run(variant, "socket0", policy, 8, args.device,
                                 os.path.join(OUTDIR, "result.fa"))}
                    rows.append(row)
                    hashes.add(row["output_sha256"])
                    write_csv(path, rows)
                if len(hashes) != 1:
                    raise RuntimeError(f"FASTA mismatch: {policy} r{repeat}")
                print(f"ab {policy} {repeat}/{args.repeats} FASTA identical", flush=True)
    elif args.phase in ("placement", "policy"):
        groups = (("ACTIVE", "PASSIVE") if args.phase == "placement"
                  else ("socket0", "cross_socket"))
        for group in groups:
            choices = (("socket0", "cross_socket") if args.phase == "placement"
                       else ("ACTIVE", "PASSIVE"))
            for choice in choices:
                placement = choice if args.phase == "placement" else group
                policy = group if args.phase == "placement" else choice
                run("final", placement, policy, 8, args.device,
                    os.path.join(OUTDIR, "warm.fa"))
            for repeat in range(1, args.repeats + 1):
                order = choices if repeat % 2 else tuple(reversed(choices))
                hashes = set()
                for run_order, choice in enumerate(order, 1):
                    placement = choice if args.phase == "placement" else group
                    policy = group if args.phase == "placement" else choice
                    row = {"phase": args.phase, "condition_order": 0,
                           "repeat": repeat, "run_order": run_order,
                           "input_sha256": source_sha,
                           **run("final", placement, policy, 8, args.device,
                                 os.path.join(OUTDIR, "result.fa"))}
                    rows.append(row)
                    hashes.add(row["output_sha256"])
                    write_csv(path, rows)
                if len(hashes) != 1:
                    raise RuntimeError(f"FASTA mismatch: {args.phase} {group} r{repeat}")
                print(f"{args.phase} {group} {repeat}/{args.repeats} FASTA identical",
                      flush=True)
    else:
        for placement in ("socket0", "cross_socket"):
            for policy in ("ACTIVE", "PASSIVE"):
                for variant in ("original", "final"):
                    row = {"phase": "diagnostic", "condition_order": 0, "repeat": 1,
                           "run_order": 1, "input_sha256": source_sha,
                           **run(variant, placement, policy, 8, args.device,
                                 os.path.join(OUTDIR, "result.fa"), diagnostic=True)}
                    rows.append(row)
                    write_csv(path, rows)
                    print(f"diagnostic {variant} {placement} {policy}: anon N0/N1="
                          f"{row['anon_n0_pages_max']}/{row['anon_n1_pages_max']} pages, "
                          f"freq={row['freq_mhz_median']:.0f} MHz", flush=True)
    print(path)


if __name__ == "__main__":
    main()
