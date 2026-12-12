#!/usr/bin/env python
"""Calibrate the power and thermal constants of the simulator from M100 ExaData IPMI telemetry.

Usage:  python tools/calibrate_m100_ipmi.py <extracted year_month=YY-MM folder>

Uses one month of the `ipmi_pub` plugin of M100 ExaData (Zenodo 10.5281/zenodo.7588815): CPU package power of
both sockets (p0_power, p1_power, W), core temperatures (p0/p1_core0 and core5, deg C) and node inlet air
temperature (ambient, deg C), sampled every 20 s on about 980 nodes (2 x IBM POWER9, 16 cores / 64 hardware
threads per socket).  The month has no CPU-utilisation metric, so the power model is fitted from the power
distribution itself:
  * idle_frac      = median over nodes of P5(cpu power) / P99(cpu power)
  * w_per_core_max = median over nodes of P99(cpu power) / 128 hardware threads   (W per vCPU at full load)
  * thermal rise   : least-squares fit  (T_core - T_inlet) = a + R_node * P_cpu  on 1-minute node means;
                     the simulator's site resistance is set so that the rise at full load is the same:
                     r_th = (a + R_node * P_cpu,max) / P_site,max
Prints the fitted values and an `env:` block for configs/default.yaml.
"""
import glob, os, sys
import numpy as np
import pandas as pd

THREADS = 128            # 2 sockets x 16 cores x 4 SMT threads
SITE_VCPU = 512          # vCPU per simulated site (EnvConfig.cpu_per_node)


def metric(root, name):
    fs = glob.glob(os.path.join(root, "**", f"metric={name}", "*.parquet"), recursive=True)
    d = pd.concat([pd.read_parquet(f) for f in fs])
    d["t"] = d.timestamp.dt.floor("1min")
    return d.groupby(["node", "t"]).value.mean().rename(name)


def main(root):
    p = (metric(root, "p0_power") + metric(root, "p1_power")).rename("p_cpu").dropna()
    temps = [metric(root, m) for m in ("p0_core0_temp", "p0_core5_temp", "p1_core0_temp", "p1_core5_temp")]
    tcore = pd.concat(temps, axis=1).mean(axis=1).rename("t_core")
    amb = metric(root, "ambient")
    df = pd.concat([p, tcore, amb], axis=1).dropna()
    df = df[(df.p_cpu > 0) & (df.t_core > 0) & (df.ambient > 0)]
    print(f"node-minutes {len(df)}, nodes {df.index.get_level_values(0).nunique()}")
    q = p.groupby(level=0).quantile([0.05, 0.99]).unstack()
    q = q[q[0.99] > 0]
    idle_frac = float((q[0.05] / q[0.99]).median())
    pmax = float(q[0.99].median())
    w_thread = pmax / THREADS
    dT = df.t_core - df.ambient
    A = np.c_[np.ones(len(df)), df.p_cpu.values / 1000.0]
    (a, r_node), *_ = np.linalg.lstsq(A, dT.values, rcond=None)
    pred = A @ np.array([a, r_node])
    r2 = 1 - ((dT.values - pred) ** 2).sum() / ((dT.values - dT.values.mean()) ** 2).sum()
    rise_full = a + r_node * pmax / 1000.0
    p_site_max_kw = SITE_VCPU * w_thread / 1000.0
    r_site = rise_full / p_site_max_kw
    print(f"cpu power: P5 median {q[0.05].median():.0f} W, P99 median {pmax:.0f} W -> idle_frac {idle_frac:.3f}, "
          f"w_per_vcpu {w_thread:.2f} W")
    print(f"thermal fit: dT = {a:.1f} + {r_node:.1f} * P_kW  (R2 {r2:.3f}); rise at full load {rise_full:.1f} C; "
          f"inlet median {df.ambient.median():.1f} C")
    print(f"site: P_max {p_site_max_kw:.2f} kW -> r_th {r_site:.2f} C/kW")
    print("env:", {"idle_frac": round(idle_frac, 3), "w_per_core_max": round(w_thread, 2), "r_th": round(r_site, 2)})


if __name__ == "__main__":
    main(sys.argv[1])
