#!/usr/bin/env python
"""Fit idle_frac, w_per_core_max and r_th from M100 ExaData node telemetry and print an `env:` YAML block.

Usage:
  python tools/calibrate_m100.py data.parquet --util cpu_util --power node_power_w --temp core_temp_c [--amb inlet_temp_c] [--cores 32]

!! Column names differ between the dataset's tables -- inspect the files first (DOI 10.5281/zenodo.7541722) and pass YOUR names.
   Convert to a per-node table (one row per node and timestamp) before running; utilisation must be in [0,1]."""
import argparse, os, sys, yaml
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdsched.traces import calibrate_power_thermal

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--util", required=True); ap.add_argument("--power", required=True)
ap.add_argument("--temp", required=True); ap.add_argument("--amb"); ap.add_argument("--cores", type=float)
ap.add_argument("--sample", type=int, default=2_000_000)
a = ap.parse_args()
df = pd.read_parquet(a.path) if a.path.endswith(("parquet", "pq")) else pd.read_csv(a.path)
df = df.dropna(subset=[a.util, a.power, a.temp]).sample(min(len(df), a.sample), random_state=0)
r = calibrate_power_thermal(df, a.util, a.power, a.temp, a.amb, a.cores)
print("# fit quality: R2(power)=%.3f R2(thermal)=%.3f" % (r["r2_power"], r["r2_thermal"]))
keep = {k: round(v, 4) for k, v in r.items() if k in ("idle_frac", "r_th", "w_per_core_max")}
print(yaml.safe_dump({"env": keep}, default_flow_style=False))
