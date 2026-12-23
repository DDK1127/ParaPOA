#!/usr/bin/env python3
"""Summarize block-size paired timing and matched Nsight Compute launches."""

import csv
import statistics

from bench_gpu_resident import RESULTS, write_csv

SIZES = (32, 64, 128, 256, 512)
METRICS = {
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "barrier_per_issue": "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "long_scoreboard_per_issue": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "registers_per_thread": "launch__registers_per_thread",
    "register_limit_blocks_per_sm": "launch__occupancy_limit_registers",
}


def rows(name):
    return list(csv.DictReader((RESULTS / name).open()))


def gigabytes(value, unit):
    scale = {"Gbyte": 1.0, "Mbyte": 1e-3, "Kbyte": 1e-6, "byte": 1e-9}
    if unit not in scale:
        raise ValueError(f"unexpected NCU unit: {unit}")
    return float(value) * scale[unit]


def summarize_ncu():
    batches = rows("gpu_block_tuning_batches.csv")
    selected = next(b for b in batches if b["candidate"] == "32" and
                    b["repeat"] == "1" and b["block_threads"] == "128" and b["batch"] == "6")
    cells = int(selected["dp_cells"])
    out = []
    for size in SIZES:
        units, raw = rows(f"gpu_block_tuning_ncu_{size}_raw.csv")
        extra_units, extra = rows(f"gpu_block_tuning_ncu_{size}_extra_raw.csv")
        assert int(raw["Block Size"].lstrip("(").split(",", 1)[0]) == size
        assert int(raw["Grid Size"].lstrip("(").split(",", 1)[0]) == int(selected["tasks"])
        assert int(extra["Grid Size"].lstrip("(").split(",", 1)[0]) == int(selected["tasks"])
        result = {"block_threads": size, "snapshot_step": 3, "alignment_launch": 6,
                  "tasks": int(selected["tasks"]), "dp_cells": cells,
                  "ncu_main_replay_passes": 3}
        result.update({key: float(raw[metric]) for key, metric in METRICS.items()})
        result["dram_read_GB"] = gigabytes(raw["dram__bytes_read.sum"], units["dram__bytes_read.sum"])
        result["dram_write_GB"] = gigabytes(raw["dram__bytes_write.sum"], units["dram__bytes_write.sum"])
        result["dram_read_bytes_per_cell"] = result["dram_read_GB"] * 1e9 / cells
        result["dram_total_bytes_per_cell"] = (result["dram_read_GB"] + result["dram_write_GB"]) * 1e9 / cells
        result["warp_instructions"] = int(float(extra["smsp__inst_executed.sum"]))
        result["thread_instructions"] = int(float(extra["smsp__sass_thread_inst_executed.sum"]))
        result["warp_instructions_per_cell"] = result["warp_instructions"] / cells
        max_blocks = int(float(raw["device__attribute_max_blocks_per_multiprocessor"]))
        max_warps = int(float(raw["device__attribute_max_warps_per_multiprocessor"]))
        blocks_per_sm = min(max_blocks, int(result["register_limit_blocks_per_sm"]),
                            int(float(raw["launch__occupancy_limit_warps"])))
        result["theoretical_occupancy_pct"] = 100 * blocks_per_sm * (size // 32) / max_warps
        out.append(result)
    write_csv(RESULTS / "gpu_block_tuning_ncu_summary.csv", out)


def sanity():
    run_rows = rows("gpu_block_tuning_paired_runs.csv")
    assert len(run_rows) == 40
    assert len({r["output_sha256"] for r in run_rows}) == 1
    assert len({r["input_sha256"] for r in run_rows}) == 1
    assert all(int(r["dp_cells"]) == 25436188654 and int(r["batch_count"]) == 11 for r in run_rows)
    batches = rows("gpu_block_tuning_batches.csv")
    assert len(batches) == 440
    reference = None
    for candidate in (32, 64, 256, 512):
        for repeat in range(1, 6):
            group = [[{key: value for key, value in b.items()
                       if key not in ("candidate", "repeat", "block_threads")}
                      for b in batches if int(b["candidate"]) == candidate and
                      int(b["repeat"]) == repeat and int(b["block_threads"]) == size]
                     for size in (128, candidate)]
            assert group[0] == group[1]
            if reference is None:
                reference = group[0]
            else:
                assert group[0] == reference


def plot():
    run_rows = rows("gpu_block_tuning_paired_runs.csv")
    by_size = {size: [r for r in run_rows if int(r["block_threads"]) == size]
               for size in SIZES}
    colors = {32: "#7d9fc5", 64: "#4c80b7", 128: "#e48b37",
              256: "#4c80b7", 512: "#7d9fc5"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="720" viewBox="0 0 1100 720">',
             '<rect width="1100" height="720" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#253341}.title{font-size:23px;font-weight:bold}.label{font-size:17px}.small{font-size:13px}</style>',
             '<text class="title" x="42" y="43">GPU CSR alignment: block size tuning</text>',
             '<text class="label" x="42" y="74">RTX 3090 · 2000 windows · k=8 · 11 identical batches · five paired runs per candidate</text>']
    for title, field, top, max_ms in (("Alignment time (ms)", "alignment_s", 135, 600),
                                      ("Total runtime (ms)", "total_s", 405, 800)):
        bottom, height = top + 195, 195
        parts += [f'<text class="label" x="42" y="{top-17}">{title}</text>',
                  f'<line x1="55" y1="{bottom}" x2="1045" y2="{bottom}" stroke="#596979"/>']
        for i, size in enumerate(SIZES):
            values = [float(r[field]) * 1000 for r in by_size[size]]
            med, lo, hi = statistics.median(values), min(values), max(values)
            x = 106 + i * 191
            h = med / max_ms * height
            ylo, yhi = bottom - lo / max_ms * height, bottom - hi / max_ms * height
            parts += [f'<rect x="{x}" y="{bottom-h:.2f}" width="90" height="{h:.2f}" fill="{colors[size]}"/>',
                      f'<line x1="{x+45}" y1="{yhi:.2f}" x2="{x+45}" y2="{ylo:.2f}" stroke="#253341" stroke-width="2"/>',
                      f'<line x1="{x+35}" y1="{yhi:.2f}" x2="{x+55}" y2="{yhi:.2f}" stroke="#253341" stroke-width="2"/>',
                      f'<line x1="{x+35}" y1="{ylo:.2f}" x2="{x+55}" y2="{ylo:.2f}" stroke="#253341" stroke-width="2"/>',
                      f'<text class="small" x="{x+20}" y="{bottom-h-9:.2f}">{med:.1f}</text>',
                      f'<text class="label" x="{x+26}" y="{bottom+25}">{size}</text>']
    parts += ['<text class="small" x="42" y="695">Bars: median; whiskers: min–max. The 128-thread bar pools the four matched baseline groups (20 runs).</text>',
              '</svg>']
    (RESULTS / "gpu_block_tuning_plot.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    sanity()
    summarize_ncu()
    plot()
