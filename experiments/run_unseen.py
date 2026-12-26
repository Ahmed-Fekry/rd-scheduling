#!/usr/bin/env python
"""Check on conditions that were not used while the migration problem was diagnosed: seeds 10-19 (other networks and
generated inputs) and other days of 2021.  Results used in the paper: results_real/unseen_days.jsonl
(variant RD_nomig = RD without migration, the evaluated method; RD = first version, with migration).

    python experiments/run_unseen.py [jobs]"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real as R
from common import Scenario, build_world
from rdsched.schedulers import build_scheduler
from rdsched.simulator import CloudSim, SimConfig

OUT = os.path.join(R.OUT, "unseen_days_rerun.jsonl")
CFG = yaml.safe_load(open(os.path.join(R.ROOT, "configs", "default.yaml")))


def scenario(w, seed):
    c = CFG["realcarbon"]
    off = 34 * (seed - 10) if seed < 1000 else (37 * (seed - 1000) + 5) % 330       # training days stay inside 2021
    day = pd.Timestamp("2021-02-01") + pd.Timedelta(days=off)
    return Scenario(**{**CFG["scenario"], **dict(carbon_csv=c["carbon_csv"], carbon_regions=c["zones"],
                    carbon_day0=str(day.date()), carbon_day_step=0, env=c["env"]), **c["workloads"][w]})


def one(a):
    w, v, seed = a; sc = scenario(w, seed); world = build_world(sc, seed); t = time.time()
    cfg = lambda **k: SimConfig(tick_s=sc.tick_s, horizon=sc.horizon, **k)
    if v == "MARL-lite":
        L = build_scheduler(v, learn=True, seed=seed)
        for ep in range(3):
            CloudSim(*build_world(scenario(w, seed + 1000 + ep), seed + 1000 + ep), cfg(log_series=False), seed + ep).run(L)
        s = build_scheduler(v, learn=False, w=L.w, seed=seed)
    else:
        s = build_scheduler("RD", migration=(v == "RD")) if v.startswith("RD") else build_scheduler(v)
    m = CloudSim(*world, cfg(), seed).run(s)
    return dict(w=w, v=v, seed=seed, new=True, **{k: float(x) for k, x in m.items()}, sec=time.time() - t)


if __name__ == "__main__":
    T = [(w, v, s) for s in range(10, 20) for w in ("borg2019", "alibaba2018", "synthetic") for v in ("RD_nomig", "RD", "DiffLB", "CarbonGreedy")]
    T += [("alibaba2018", "MARL-lite", s) for s in range(10, 20)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
        for f in as_completed([ex.submit(one, x) for x in T]):
            with open(OUT, "a") as g:
                g.write(json.dumps(f.result()) + "\n")
