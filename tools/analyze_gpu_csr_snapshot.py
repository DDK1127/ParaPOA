#!/usr/bin/env python3
"""Summarize the same-session GPU CSR paired runs and Nsight diagnostics."""

import csv
import statistics
from html import escape

from bench_gpu_resident import RESULTS, write_csv

VARIANTS = ("linked", "csr")
METRICS = {
    "dram_bandwidth_GBps": "dram__bytes.sum.per_second",
    "dram_read_GB": "dram__bytes_read.sum",
    "dram_write_GB": "dram__bytes_write.sum",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l1_global_load_hit_pct": "l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "long_scoreboard_per_issue": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "barrier_per_issue": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
}


def read(name):
    return list(csv.DictReader((RESULTS / name).open()))


def summarize_ncu():
    batches = read("gpu_csr_batch_partitions.csv")
    selected = [b for b in batches if b["repeat"] == "1" and b["variant"] == "linked" and b["batch"] == "6"][0]
    cells = int(selected["dp_cells"])
    rows = []
    for variant in VARIANTS:
        raw = read(f"gpu_csr_ncu_{variant}_raw.csv")[1]
        tasks = int(raw["Grid Size"].lstrip("(").split(",", 1)[0])
        assert tasks == int(selected["tasks"])
        row = {"variant": variant, "snapshot_step": 3, "alignment_launch": 6,
               "tasks": tasks, "dp_cells": cells, "block_threads": 128,
               "ncu_replay_passes": 32}
        row.update({name: float(raw[key]) for name, key in METRICS.items()})
        row["dram_read_bytes_per_cell"] = row["dram_read_GB"] * 1e9 / cells
        row["dram_total_bytes_per_cell"] = (row["dram_read_GB"] + row["dram_write_GB"]) * 1e9 / cells
        rows.append(row)
    write_csv(RESULTS / "gpu_csr_ncu_summary.csv", rows)


def summarize_nsys():
    result = []
    for variant in VARIANTS:
        rows = read(f"gpu_csr_nsys_{variant}_trace.csv")
        align = [r for r in rows if "AlignKernel" in r["Name"]]
        csr = [r for r in rows if "Csr" in r["Name"]]
        assert len(align) == 11
        if variant == "csr":
            assert len(csr) == 12
        result.append({"variant": variant, "align_launches": len(align),
                       "alignment_gpu_ms": sum(int(r["Duration (ns)"]) for r in align) / 1e6,
                       "csr_launches": len(csr),
                       "csr_gpu_ms": sum(int(r["Duration (ns)"]) for r in csr) / 1e6,
                       "csr_sizing_gpu_ms": sum(int(r["Duration (ns)"]) for r in csr if "CsrSize" in r["Name"]) / 1e6,
                       "csr_prefix_gpu_ms": sum(int(r["Duration (ns)"]) for r in csr if "CsrPrefix" in r["Name"]) / 1e6,
                       "csr_fill_gpu_ms": sum(int(r["Duration (ns)"]) for r in csr if "CsrFill" in r["Name"]) / 1e6})
    write_csv(RESULTS / "gpu_csr_nsys_summary.csv", result)


def plot():
    rows = read("gpu_csr_paired_runs.csv")
    pairs = [(next(r for r in rows if r["variant"] == "linked" and int(r["repeat"]) == i),
              next(r for r in rows if r["variant"] == "csr" and int(r["repeat"]) == i))
             for i in range(1, 6)]
    colors = {"linked": "#395a8b", "csr": "#d47731", "build": "#f5bd70"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="650" viewBox="0 0 1100 650">',
             '<rect width="1100" height="650" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#1d2733}.title{font-size:23px;font-weight:bold}.label{font-size:16px}.small{font-size:13px}</style>',
             '<text class="title" x="42" y="42">GPU-side CSR snapshot: five paired runs</text>',
             '<text class="label" x="42" y="74">RTX 3090 · 2000 windows · k=8 · 128 threads · identical 11 batches</text>',
             '<rect x="640" y="45" width="16" height="16" fill="#395a8b"/><text class="small" x="663" y="58">Linked alignment</text>',
             '<rect x="785" y="45" width="16" height="16" fill="#d47731"/><text class="small" x="808" y="58">CSR alignment</text>',
             '<rect x="917" y="45" width="16" height="16" fill="#f5bd70"/><text class="small" x="940" y="58">CSR construction</text>']
    panels = (("Alignment + CSR construction (ms)", 112, 190, 400, "kernel_s"),
              ("Total runtime (ms)", 360, 190, 570, "total_s"))
    for title, top, height, limit, key in panels:
        baseline = top + height
        parts += [f'<text class="label" x="42" y="{top-10}">{escape(title)}</text>',
                  f'<line x1="52" y1="{baseline}" x2="1060" y2="{baseline}" stroke="#66717f"/>']
        for i, (linked, csr) in enumerate(pairs):
            x = 95 + i * 195
            linked_ms = float(linked[key]) * 1000
            csr_ms = float(csr[key]) * 1000
            build_ms = float(csr["csr_s"]) * 1000 if key == "kernel_s" else 0
            for dx, value, color in ((0, linked_ms, colors["linked"]),
                                     (65, csr_ms, colors["csr"])):
                h = value / limit * height
                parts.append(f'<rect x="{x+dx}" y="{baseline-h:.2f}" width="48" height="{h:.2f}" fill="{color}"/>')
            if build_ms:
                h, bh = csr_ms / limit * height, build_ms / limit * height
                parts.append(f'<rect x="{x+65}" y="{baseline-h-bh:.2f}" width="48" height="{bh:.2f}" fill="{colors["build"]}"/>')
            parts += [f'<text class="small" x="{x-3}" y="{baseline-linked_ms/limit*height-7:.2f}">{linked_ms:.1f}</text>',
                      f'<text class="small" x="{x+60}" y="{baseline-(csr_ms+build_ms)/limit*height-7:.2f}">{csr_ms+build_ms:.1f}</text>',
                      f'<text class="small" x="{x+28}" y="{baseline+19}">Pair {i+1}</text>']
    parts += ['<text class="small" x="42" y="630">Bars use individual run values; CSR construction is included in the upper orange total.</text>', '</svg>']
    (RESULTS / "gpu_csr_paired_plot.svg").write_text("\n".join(parts) + "\n")


def sanity():
    rows = read("gpu_csr_paired_runs.csv")
    assert len(rows) == 10
    assert len({r["output_sha256"] for r in rows}) == 1
    assert len({r["input_sha256"] for r in rows}) == 1
    assert all(int(r["dp_cells"]) == 25436188654 for r in rows)
    assert all(int(r["batch_count"]) == 11 for r in rows)
    batch = read("gpu_csr_batch_partitions.csv")
    for i in range(1, 6):
        groups = [[{k: v for k, v in b.items() if k not in ("repeat", "variant")}
                   for b in batch if b["repeat"] == str(i) and b["variant"] == variant]
                  for variant in VARIANTS]
        assert groups[0] == groups[1]


if __name__ == "__main__":
    sanity()
    summarize_ncu()
    summarize_nsys()
    plot()
