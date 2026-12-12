#!/usr/bin/env python
"""Convert the Google Borg ClusterData2019 export (tools/borg2019_export.sql) into one job table per day.

Usage:  python tools/prepare_borg.py path/to/bq-results.csv data/borg2019

The export has one row per task instance (cell a, 5% sample of collections, trace days 1-7) with columns
day, submit_s (seconds from the start of that trace day), duration_s (from SCHEDULE to the first terminal event),
cpus, memory (normalised to the largest machine of the cell), sclass (scheduling class 0-3).

Borg publishes CPU and memory only in normalised units.  We scale them so that the largest machine has
CPU_SCALE cores and MEM_SCALE GB (assumption; the trace does not publish the real sizes).
Output: <out>/day<d>.csv.gz with columns submit_s, duration_s, cpu, mem, sclass.
"""
import os, sys
import pandas as pd

CPU_SCALE = 64.0      # cores of the largest machine (assumption)
MEM_SCALE = 256.0     # GB of the largest machine (assumption)


def main(src, out):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(src)
    n0 = len(df)
    df = df[(df.duration_s > 0) & (df.cpus > 0)].copy()
    df["cpu"] = df.cpus * CPU_SCALE
    df["mem"] = df.memory.fillna(0) * MEM_SCALE
    print(f"rows {n0}, kept {len(df)}")
    for d, g in df.groupby("day"):
        g = g.sort_values("submit_s")[["submit_s", "duration_s", "cpu", "mem", "sclass"]]
        g.to_csv(os.path.join(out, f"day{int(d)}.csv.gz"), index=False, float_format="%.5g")
        work = (g.cpu * g.duration_s.clip(upper=6 * 3600)).sum() / 86400.0
        print(f"day {int(d)}: jobs {len(g)}, mean busy cores (durations capped at 6 h) {work:.0f}, "
              f"median dur {g.duration_s.median():.0f}s, median cpu {g.cpu.median():.2f}, "
              f"classes {g.sclass.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
