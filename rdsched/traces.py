"""Workload generation and trace adapters.

A *job table* is a dict of equally-long numpy arrays:

    arrival   int    arrival tick
    cpu       float  vCPU demand
    mem       float  GB memory demand (also the live-migration state size)
    dur       float  service time in ticks at full speed
    origin    int    node where the request enters the system
    data_node int    node holding the job's input data (task locality)
    data_gb   float  input data volume (GB) that must be moved if executed elsewhere
    sla       float  max allowed response time (ticks)  [deadline = arrival + sla]
    lat_max   float  max allowed origin->execution-node path latency (ms); inf = unconstrained

Three sources are supported:
  * synthetic_jobs()         : fully self-contained, used for smoke tests and controlled experiments
  * Google Borg 2019 adapter : borg2019_jobs()          (you must export the BigQuery tables yourself)
  * generic adapter          : generic_trace_jobs()     (use for Alibaba GPU v2026 or any CSV/parquet trace;
                                                         YOU must supply the column mapping -- see README)
plus calibrate_power_thermal() to fit P / T parameters from M100 ExaData-style node telemetry.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

JOB_KEYS = ["arrival", "cpu", "mem", "dur", "origin", "data_node", "data_gb", "sla", "lat_max"]


def _sla_classes(rng, k, p=(0.3, 0.5, 0.2), factors=(2.0, 4.0, 10.0)):
    cls = rng.choice(len(p), size=k, p=p)
    f = np.asarray(factors)[cls]
    lat = np.where(cls == 0, rng.uniform(25, 80, k), np.inf)       # class 0 = latency-sensitive
    return cls, f, lat


def _assign_data_nodes(rng, origin, topo, p_local=0.6, radius=2):
    data = origin.copy()
    far = rng.random(len(origin)) > p_local
    for k in np.nonzero(far)[0]:
        cand = np.nonzero((topo.hops[origin[k]] <= radius) & (topo.hops[origin[k]] > 0))[0]
        if len(cand):
            data[k] = rng.choice(cand)
    return data


def synthetic_jobs(topo, env, horizon: int, tick_s: float, load: float = 0.7, seed: int = 0,
                   zipf: float = 0.8, median_dur_ticks: float = 12.0, p_local: float = 0.6,
                   follow_the_sun: float = 0.6) -> dict:
    """Poisson arrivals with diurnal, spatially skewed (hot-spot) origins; heavy-tailed sizes."""
    rng = np.random.default_rng(seed)
    n = topo.n
    # per-job size distributions
    def sample_sizes(k):
        cpu = np.clip(np.round(rng.lognormal(np.log(4), 0.9, k)), 1, 64)
        dur = np.clip(rng.lognormal(np.log(median_dur_ticks), 1.0, k), 1, 360)
        return cpu, dur
    c, d = sample_sizes(20000)
    mean_work = float(np.mean(c * d))                                   # core-ticks per job
    rate = load * float(env.cap_cpu.sum()) / mean_work                   # jobs per tick (mean)
    # origin weights: Zipf hot-spots x follow-the-sun modulation
    base_w = (np.arange(1, n + 1) ** -zipf); rng.shuffle(base_w)
    phase = 2 * np.pi * topo.coords[:, 0]
    hours = np.arange(horizon) * tick_s / 3600.0
    arrivals, origins = [], []
    for t in range(horizon):
        lam_t = rate * (1 + 0.3 * np.sin(2 * np.pi * hours[t] / 24))
        k = rng.poisson(max(lam_t, 0))
        if k == 0:
            continue
        w = base_w * (1 + follow_the_sun * np.sin(2 * np.pi * hours[t] / 24 - phase))
        w = np.clip(w, 1e-6, None); w /= w.sum()
        arrivals.append(np.full(k, t)); origins.append(rng.choice(n, size=k, p=w))
    arrival = np.concatenate(arrivals).astype(np.int64)
    origin = np.concatenate(origins).astype(np.int64)
    K = len(arrival)
    cpu, dur = sample_sizes(K)
    mem = cpu * rng.uniform(2, 6, K)
    data_gb = np.clip(rng.lognormal(np.log(50), 1.3, K), 0.1, 1000)
    _, fac, lat_max = _sla_classes(rng, K)
    jobs = dict(arrival=arrival, cpu=cpu, mem=mem, dur=dur, origin=origin,
                data_node=_assign_data_nodes(rng, origin, topo, p_local), data_gb=data_gb,
                sla=fac * dur + 2.0, lat_max=lat_max)
    return sort_jobs(jobs)


def sort_jobs(jobs: dict) -> dict:
    o = np.argsort(jobs["arrival"], kind="stable")
    return {k: np.asarray(jobs[k])[o] for k in JOB_KEYS}


def match_load(jobs: dict, total_cpu: float, horizon: int, load: float, rng) -> dict:
    """Thin (or scale up the cpu of) a trace so that mean offered CPU load equals `load`."""
    work = float(np.sum(jobs["cpu"] * jobs["dur"]))
    cur = work / (total_cpu * horizon)
    if cur > load:
        keep = rng.random(len(jobs["cpu"])) < load / cur
        jobs = {k: v[keep] for k, v in jobs.items()}
    elif cur < load:
        s = load / cur
        jobs = dict(jobs); jobs["cpu"] = np.clip(jobs["cpu"] * s, 1, None); jobs["mem"] = jobs["mem"] * s
    return jobs


# ------------------------------------------------------------------- Google Borg 2019
def borg2019_pairs(instance_events: pd.DataFrame, cols: dict | None = None) -> pd.DataFrame:
    """Turn a (sample of the) Borg 2019 `instance_events` table into one row per instance with
    submit time, duration and resource request.

    >>> VERIFY the schema of your export.  Default names follow the public BigQuery schema, with the nested
    >>> resource_request RECORD flattened to `resource_request.cpus` / `resource_request.memory` (change below if
    >>> your export differs).  Times are microseconds since trace start.
    """
    c = dict(time="time", type="type", cid="collection_id", idx="instance_index",
             cpu="resource_request.cpus", mem="resource_request.memory",
             prio="priority", sclass="scheduling_class")
    c.update(cols or {})
    df = instance_events
    sub = df[df[c["type"]].astype(str).str.upper() == "SUBMIT"]
    term = df[df[c["type"]].astype(str).str.upper().isin(["FINISH", "FAIL", "KILL", "LOST", "EVICT"])]
    key = [c["cid"], c["idx"]]
    sub = sub.sort_values(c["time"]).groupby(key).first().reset_index()
    term = term.sort_values(c["time"]).groupby(key).first().reset_index()
    m = sub.merge(term[key + [c["time"]]], on=key, suffixes=("_sub", "_end"))
    out = pd.DataFrame({
        "submit_s": m[c["time"] + "_sub"] / 1e6, "duration_s": (m[c["time"] + "_end"] - m[c["time"] + "_sub"]) / 1e6,
        "cpu": m[c["cpu"]], "mem": m[c["mem"]],
        "sclass": m[c["sclass"]] if c["sclass"] in m else 1,
    })
    return out[out.duration_s > 0].reset_index(drop=True)


def generic_trace_jobs(df: pd.DataFrame, topo, env, horizon: int, tick_s: float, load: float, seed: int = 0,
                       cpu_scale: float = 256.0, mem_scale: float = 1024.0, origin_col: str | None = None,
                       sclass_col: str | None = None, data_gb_col: str | None = None) -> dict:
    """Map a trace table with columns  submit_s, duration_s, cpu, mem  (+ optional origin / class / data volume)
    onto a job table.

    cpu, mem are multiplied by cpu_scale / mem_scale (Borg values are normalised to the largest machine; for the
    Alibaba GPU trace supply GPU-count or CPU request and set the scale accordingly).  Missing fields (origin,
    locality, data volume, SLA class) are synthesised with the same generators as the synthetic workload.
    """
    rng = np.random.default_rng(seed)
    df = df[(df.duration_s > 0) & (df.submit_s >= 0)].copy()
    df = df[df.submit_s < horizon * tick_s]
    K = len(df)
    n = topo.n
    arrival = (df.submit_s.values / tick_s).astype(np.int64)
    dur = np.clip(df.duration_s.values / tick_s, 1, 360)
    cpu = np.clip(np.round(df.cpu.values * cpu_scale), 1, None)
    mem = np.clip(df.mem.values * mem_scale, 0.5, None)
    if origin_col and origin_col in df:
        origin = (pd.util.hash_array(df[origin_col].astype(str).values) % n).astype(np.int64)
    else:
        w = np.arange(1, n + 1) ** -0.8; rng.shuffle(w); w /= w.sum()
        origin = rng.choice(n, size=K, p=w)
    data_gb = (df[data_gb_col].values if data_gb_col and data_gb_col in df
               else np.clip(rng.lognormal(np.log(50), 1.3, K), 0.1, 1000))
    cls, fac, lat_max = _sla_classes(rng, K)
    if sclass_col and sclass_col in df:                                 # e.g. Borg scheduling_class 0..3
        sc = df[sclass_col].values
        fac = np.where(sc >= 2, 2.0, np.where(sc == 1, 4.0, 10.0))
        lat_max = np.where(sc >= 2, rng.uniform(25, 80, K), np.inf)
    jobs = dict(arrival=arrival, cpu=cpu, mem=mem, dur=dur, origin=origin,
                data_node=_assign_data_nodes(rng, origin, topo), data_gb=data_gb, sla=fac * dur + 2.0,
                lat_max=lat_max)
    jobs = sort_jobs(jobs)
    return sort_jobs(match_load(jobs, float(env.cap_cpu.sum()), horizon, load, rng))


def load_trace_table(path: str, colmap: dict, **read_kw) -> pd.DataFrame:
    """Read CSV/parquet and rename columns to {submit_s, duration_s, cpu, mem, ...}.
    colmap maps *your* column names -> standard names, e.g. {'start_time':'submit_s', 'runtime':'duration_s', ...}.
    If your trace stores start/end timestamps instead of a duration, add a derived column before calling."""
    df = pd.read_parquet(path, **read_kw) if path.endswith((".parquet", ".pq")) else pd.read_csv(path, **read_kw)
    df = df.rename(columns=colmap)
    missing = {"submit_s", "duration_s", "cpu", "mem"} - set(df.columns)
    if missing:
        raise KeyError(f"trace table lacks standard columns {missing}; fix `colmap`")
    df["submit_s"] = df["submit_s"] - df["submit_s"].min()
    return df


# --------------------------------------------------------------------- M100 calibration
def calibrate_power_thermal(df: pd.DataFrame, util_col: str, power_col: str, temp_col: str,
                            amb_col: str | None = None, cores_per_node: float | None = None) -> dict:
    """Least-squares fit of  P = p_idle + (p_max - p_idle) * u   and   T - T_amb = R_th * P  from node-level
    telemetry (e.g. Marconi100 / M100 ExaData: per-node power, CPU utilisation, inlet/core temperature).

    Returns a dict you can paste into EnvConfig:  idle_frac, w_per_core_max (if cores given), r_th, plus R^2 values.
    Column names are *yours* -- check the dataset documentation (DOI 10.5281/zenodo.7541722)."""
    u = df[util_col].astype(float).clip(0, 1).values
    P = df[power_col].astype(float).values / 1000.0                       # assume W -> kW (adjust if needed)
    A = np.c_[np.ones_like(u), u]
    (p_idle, slope), *_ = np.linalg.lstsq(A, P, rcond=None)
    p_max = p_idle + slope
    r2_p = 1 - np.sum((P - A @ [p_idle, slope]) ** 2) / np.sum((P - P.mean()) ** 2)
    T = df[temp_col].astype(float).values
    T_amb = df[amb_col].astype(float).values if amb_col else np.full_like(T, np.nanpercentile(T, 1))
    B = np.c_[np.ones_like(P), P]
    (c0, r_th), *_ = np.linalg.lstsq(B, T - T_amb, rcond=None)
    r2_t = 1 - np.sum((T - T_amb - B @ [c0, r_th]) ** 2) / np.sum((T - T_amb - (T - T_amb).mean()) ** 2)
    out = dict(idle_frac=float(p_idle / p_max), r_th=float(r_th), p_idle_kw=float(p_idle), p_max_kw=float(p_max),
               r2_power=float(r2_p), r2_thermal=float(r2_t))
    if cores_per_node:
        out["w_per_core_max"] = float(p_max * 1000.0 / cores_per_node)
    return out
