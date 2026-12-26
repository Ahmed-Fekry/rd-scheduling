"""Scenario construction and single-run helpers shared by all experiments."""
from __future__ import annotations
import sys, os, json, copy
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdsched.graph import make_topology
from rdsched.environment import Environment, EnvConfig, load_carbon_csv
from rdsched.traces import synthetic_jobs, generic_trace_jobs, load_trace_table, borg2019_pairs
from rdsched.simulator import CloudSim, SimConfig
from rdsched.schedulers import build_scheduler, MARLLite


@dataclass
class Scenario:
    n_nodes: int = 32
    topology: str = "geo_knn"          # ring | grid | geo_knn | scale_free | small_world
    horizon: int = 720                 # ticks
    tick_s: float = 60.0
    load: float = 0.7                  # mean offered CPU load
    trace: str = "synthetic"           # synthetic | borg2019 | generic
    trace_path: str = ""               # for borg2019 / generic (CSV or parquet)
    trace_colmap: dict = field(default_factory=dict)
    trace_kwargs: dict = field(default_factory=dict)   # forwarded to generic_trace_jobs (cpu_scale, origin_col, ...)
    trace_day0: int = 1                # if trace_path contains "{day}": seed s reads day trace_day0 + s mod trace_n_days
    trace_n_days: int = 7
    carbon_csv: str = ""               # optional real carbon-intensity file (see environment.load_carbon_csv)
    carbon_regions: list = field(default_factory=list)  # zones to use; tiled over the nodes if shorter than n_nodes
    carbon_day0: str = ""              # first simulated day for seed 0 (default: start of the file)
    carbon_day_step: int = 0           # seed s starts carbon_day0 + s * carbon_day_step days (different real days per seed)
    carbon_shuffle: bool = True        # seed-dependent assignment of zones to nodes
    env: dict = field(default_factory=dict)            # EnvConfig overrides (e.g. fitted from M100)
    sim: dict = field(default_factory=dict)            # SimConfig overrides (obs_noise, ...)
    zipf: float = 0.8
    p_local: float = 0.6
    data_scale: float = 1.0            # multiplies every job's input-data volume (real traces have none: it is generated)


def build_world(sc: Scenario, seed: int):
    topo = make_topology(sc.topology, sc.n_nodes, seed=seed)
    ecfg = EnvConfig(**sc.env)
    carbon = None
    if sc.carbon_csv:
        zones = list(sc.carbon_regions)
        node_zones = [zones[i % len(zones)] for i in range(topo.n)]          # each zone hosts about n/len(zones) sites
        if sc.carbon_shuffle:
            node_zones = list(np.random.default_rng(seed + 777).permutation(node_zones))
        start = None
        if sc.carbon_day0:
            start = pd.Timestamp(sc.carbon_day0) + pd.Timedelta(days=sc.carbon_day_step * seed)
        path = sc.carbon_csv if os.path.isabs(sc.carbon_csv) else os.path.join(os.path.dirname(__file__), "..", sc.carbon_csv)
        if start is not None:            # MARL training seeds (1000+) would fall after the end of the file: wrap them back into it
            day0, last = pd.Timestamp(sc.carbon_day0), pd.to_datetime(pd.read_csv(path, usecols=["datetime"]).datetime).max()
            span = (last - day0).days - int(np.ceil(sc.horizon * sc.tick_s / 86400.0))
            if (start - day0).days > span:
                start = day0 + pd.Timedelta(days=(start - day0).days % max(span, 1))
        carbon = load_carbon_csv(path, node_zones, sc.tick_s, sc.horizon, start=start)
    env = Environment(topo.n, sc.horizon, sc.tick_s, topo.coords, ecfg, seed=seed, carbon=carbon)
    if sc.trace == "synthetic":
        jobs = synthetic_jobs(topo, env, sc.horizon, sc.tick_s, sc.load, seed, sc.zipf, p_local=sc.p_local)
    else:
        if sc.trace == "borg2019":
            raw = (pd.read_parquet(sc.trace_path) if sc.trace_path.endswith(("parquet", "pq")) else pd.read_csv(sc.trace_path))
            df = borg2019_pairs(raw, sc.trace_colmap or None)
            kw = dict(sclass_col="sclass"); kw.update(sc.trace_kwargs)
        else:
            path = sc.trace_path
            if "{day}" in path:
                path = path.format(day=sc.trace_day0 + seed % sc.trace_n_days)
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(__file__), "..", path)
            df = load_trace_table(path, sc.trace_colmap)
            kw = dict(sc.trace_kwargs)
        jobs = generic_trace_jobs(df, topo, env, sc.horizon, sc.tick_s, sc.load, seed, **kw)
    if sc.data_scale != 1.0:
        jobs["data_gb"] = jobs["data_gb"] * sc.data_scale
    return topo, env, jobs


def run_one(sc: Scenario, sched_name: str, seed: int, sched_kwargs: dict | None = None,
            world=None, keep_sim: bool = False, marl_train_episodes: int = 3):
    sched_kwargs = dict(sched_kwargs or {})
    topo, env, jobs = world if world is not None else build_world(sc, seed)
    scfg = SimConfig(tick_s=sc.tick_s, horizon=sc.horizon, **sc.sim)
    if sched_name == "MARL-lite":                       # train on independent seeds, evaluate frozen
        learner = build_scheduler("MARL-lite", learn=True, seed=seed, **sched_kwargs)
        for ep in range(marl_train_episodes):
            # +1000, +1002, +1003: 1001 = 0 mod 7 would train on the same trace day that is evaluated
            tp, ev, jb = build_world(sc, seed + 1000 + ep + (ep > 0))
            CloudSim(tp, ev, jb, SimConfig(tick_s=sc.tick_s, horizon=sc.horizon, log_series=False, **sc.sim),
                     seed + ep).run(learner)
        sched = build_scheduler("MARL-lite", learn=False, w=learner.w, seed=seed, **sched_kwargs)
    else:
        sched = build_scheduler(sched_name, **sched_kwargs)
    sim = CloudSim(topo, env, jobs, scfg, seed)
    m = sim.run(sched)
    m.update(scheduler=sched.name if sched_name not in ("RD",) else sched_kwargs.get("name", "RD"), seed=seed,
             n_nodes=sc.n_nodes, topology=sc.topology, load=sc.load, trace=sc.trace)
    return (m, sim, sched) if keep_sim else m


def append_rows(path: str, rows: list[dict]):
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
