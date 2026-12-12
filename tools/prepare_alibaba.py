#!/usr/bin/env python
"""Convert Alibaba cluster-trace-v2018 `batch_task.csv` into one job table per day for the simulator.

Usage:  python tools/prepare_alibaba.py path/to/batch_task.csv data/alibaba2018

Input columns (no header): task_name, instance_num, job_name, task_type, status, start_time, end_time,
plan_cpu, plan_mem.  Times are seconds from the start of the trace; plan_cpu is in units of 1/100 core per
instance; plan_mem is normalised to [0, 100] of a machine's memory.

Conversion:
  * keep tasks with status Terminated, 0 < start_time < end_time and plan_cpu > 0;
  * a task's requested cores are plan_cpu/100 * instance_num; tasks larger than MAX_CORES are split into
    equal chunks of at most MAX_CORES cores so that every job fits on one site (total work is unchanged);
  * memory per instance = plan_mem/100 * MACHINE_MEM_GB (the trace does not publish the machine memory size;
    we assume 384 GB, i.e. 4 GB per core of a 96-core machine);
  * the task's start_time is used as its arrival time (batch_task has no separate submit time);
  * a uniform random 10% of the resulting jobs is kept (fixed seed).  One trace day still holds about 4x the work
    the simulated system runs at load 0.8, and the simulator thins it further to the target load; the sample only
    makes the files small and fast to load.
Output: <out>/day<d>.csv.gz with columns submit_s (seconds from the start of that day), duration_s, cpu, mem.
"""
import os, sys
import numpy as np
import pandas as pd

MAX_CORES = 64.0
MACHINE_MEM_GB = 384.0
SAMPLE = 0.10
COLS = ["task_name", "instance_num", "job_name", "task_type", "status", "start_time", "end_time", "plan_cpu", "plan_mem"]


def main(src, out):
    os.makedirs(out, exist_ok=True)
    parts = {}
    rng = np.random.default_rng(2018)
    n_in = n_keep = 0
    for ch in pd.read_csv(src, header=None, names=COLS, usecols=["instance_num", "status", "start_time", "end_time",
                                                                  "plan_cpu", "plan_mem"], chunksize=1_000_000):
        n_in += len(ch)
        ch = ch[(ch.status == "Terminated") & (ch.start_time > 0) & (ch.end_time > ch.start_time) & (ch.plan_cpu > 0)]
        ch = ch.dropna(subset=["instance_num", "plan_cpu"])
        n_keep += len(ch)
        cores = ch.plan_cpu.values / 100.0 * ch.instance_num.values
        mem = np.nan_to_num(ch.plan_mem.values, nan=0.0) / 100.0 * MACHINE_MEM_GB * ch.instance_num.values
        k = np.maximum(1, np.ceil(cores / MAX_CORES)).astype(int)        # number of chunks per task
        rep = np.repeat(np.arange(len(ch)), k)
        df = pd.DataFrame({"start": ch.start_time.values[rep], "duration_s": (ch.end_time - ch.start_time).values[rep],
                           "cpu": (cores / k)[rep], "mem": (mem / k)[rep]})
        df = df[rng.random(len(df)) < SAMPLE]
        day = (df.start // 86400).astype(int)
        for d, g in df.groupby(day):
            g = g.assign(submit_s=g.start - d * 86400)[["submit_s", "duration_s", "cpu", "mem"]]
            parts.setdefault(d, []).append(g)
    print(f"tasks read {n_in}, kept {n_keep}")
    for d, gs in sorted(parts.items()):
        g = pd.concat(gs).sort_values("submit_s")
        g.to_csv(os.path.join(out, f"day{d}.csv.gz"), index=False, float_format="%.4g")
        work = (g.cpu * g.duration_s).sum() / 86400.0
        print(f"day {d}: jobs {len(g)}, mean busy cores {work:.0f}, median dur {g.duration_s.median():.0f}s, "
              f"median cpu {g.cpu.median():.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
