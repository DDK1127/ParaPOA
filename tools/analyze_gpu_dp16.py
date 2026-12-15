#!/usr/bin/env python3
"""Summarize selected NCU launches and plot paired DP storage results."""
import csv
from html import escape

from bench_gpu_resident import RESULTS, write_csv


def rows(name):
    return list(csv.DictReader((RESULTS / name).open()))


def bytes_value(value, unit):
    return float(value) * {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}[unit]


def ncu():
    batch = rows("gpu_dp16_batches.csv")
    summary = []
    for regime, bits, launch in (("cells", 32, 6), ("cells", 16, 6), ("bytes", 16, 4)):
        selected = next(b for b in batch if b["regime"] == regime and b["bits"] == str(bits)
                        and b["repeat"] == "1" and b["batch"] == str(launch))
        units, raw = rows(f"gpu_dp16_ncu_{regime}_{bits}_raw.csv")
        tasks = int(raw["Grid Size"].lstrip("(").split(",", 1)[0])
        assert tasks == int(selected["tasks"])
        cells = int(selected["dp_cells"])
        read = bytes_value(raw["dram__bytes_read.sum"], units["dram__bytes_read.sum"])
        write = bytes_value(raw["dram__bytes_write.sum"], units["dram__bytes_write.sum"])
        summary.append(dict(regime=regime, bits=bits, alignment_launch=launch,
                            snapshot_step=selected["step"], tasks=tasks, dp_cells=cells,
                            dram_read_gb=read / 1e9, dram_write_gb=write / 1e9,
                            dram_bytes_per_cell=(read + write) / cells,
                            l1_hit_pct=float(raw["l1tex__t_sector_hit_rate.pct"]),
                            l2_hit_pct=float(raw["lts__t_sector_hit_rate.pct"]),
                            long_scoreboard_per_issue=float(raw["smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"]),
                            eligible_warps_per_scheduler=float(raw["smsp__warps_eligible.avg.per_cycle_active"])))
    # The int32 fixed-bytes run is exactly the fixed-cells configuration:
    # 2.7e9 int32 cells = 10.8e9 bytes, with identical partitions.
    summary.append(dict(summary[0], regime="bytes", reused_from="cells_32"))
    write_csv(RESULTS / "gpu_dp16_ncu_summary.csv", summary)


def plot():
    data = rows("gpu_dp16_summary.csv")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="650" viewBox="0 0 1060 650">',
             '<rect width="1060" height="650" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#23313f}.title{font-size:22px;font-weight:bold}.label{font-size:15px}.small{font-size:12px}</style>',
             '<text x="40" y="42" class="title">Resident DP storage: paired RTX 3090 benchmark</text>',
             '<text x="40" y="70" class="label">2000 windows · k=8 · 128 threads · five interleaved pairs</text>']
    colors = {32: "#376b9c", 16: "#e68a30"}
    for regime, y in (("cells", 125), ("bytes", 365)):
        subset = {int(r["bits"]): r for r in data if r["regime"] == regime and r["bits"] != "paired"}
        label = "Fixed DP cells / identical 11 batches" if regime == "cells" else "Fixed DP bytes / 11 vs 7 batches"
        parts.append(f'<text x="40" y="{y}" class="label">{escape(label)}</text>')
        for metric, offset, scale, unit in (("alignment_s_median", 36, 700, "alignment"),
                                           ("total_s_median", 116, 700, "total")):
            for bits, dy in ((32, 0), (16, 30)):
                value = float(subset[bits][metric])
                yy = y + offset + dy
                parts.append(f'<rect x="280" y="{yy}" width="{value*scale:.1f}" height="22" fill="{colors[bits]}"/>')
                parts.append(f'<text x="{290+value*scale:.1f}" y="{yy+17}" class="small">{value*1000:.1f} ms</text>')
                parts.append(f'<text x="40" y="{yy+17}" class="small">{unit} · int{bits}</text>')
        parts.append(f'<text x="40" y="{y+205}" class="small">Peak VRAM: int32 {float(subset[32]["peak_vram_mib_median"])/1024:.2f} GiB; int16 {float(subset[16]["peak_vram_mib_median"])/1024:.2f} GiB</text>')
    parts.append('</svg>')
    (RESULTS / "gpu_dp16_paired_plot.svg").write_text("\n".join(parts))


if __name__ == "__main__":
    ncu()
    plot()
