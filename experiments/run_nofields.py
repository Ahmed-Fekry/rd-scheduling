#!/usr/bin/env python
"""What do the reaction-diffusion fields add?  Same decision layer (locality, transfer cost, thermal/SLA filters, hop cap,
no migration), but the attractiveness A comes from the current local inputs instead of the evolved fields:
  headroom   A = 1 - utilisation
  headroom/S A = (1 - utilisation) / S          (S = 3.6, the scale used by RD)
  inputs/S   A = (s - sigma) / S                (headroom minus the measured stress, no memory, no diffusion)
RD is repeated in the same process environment.  Results: results_real/nofields.jsonl (resumable)."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real as R
from common import Scenario, build_world
from rdsched.simulator import CloudSim, SimConfig
from rdsched.schedulers.rd_scheduler import RDScheduler

OUT = os.path.join(R.OUT, "nofields.jsonl")


class NoFields(RDScheduler):
    def __init__(self, kind, **kw):
        super().__init__(migration=False, **kw); self.kind = kind

    def _ensure(self, sim, t):
        if self._last_t == t:
            return
        super()._ensure(sim, t)                                    # measures the inputs and counts the same messages
        S = self.params.scale
        self.A = {"headroom": 1 - sim.util(), "headroom/S": (1 - sim.util()) / S,
                  "inputs/S": (sim.headroom() - self.sigma) / S}[self.kind]
        self.buf[-1] = (self.A.copy(), sim.free_cpu.copy(), sim.free_mem.copy())


def one(a):
    sc, w, kind, seed = a
    sc = Scenario(**sc); topo, env, jobs = build_world(sc, seed); t = time.time()
    s = RDScheduler(migration=False) if kind == "RD" else NoFields(kind)
    m = CloudSim(topo, env, jobs, SimConfig(tick_s=sc.tick_s, horizon=sc.horizon, **sc.sim), seed).run(s)
    return dict(m, exp="nofields", workload=w, variant=kind, seed=seed, wall_s=time.time() - t)


if __name__ == "__main__":
    cfg = yaml.safe_load(open(os.path.join(R.ROOT, "configs", "default.yaml")))
    sc = {t[4]["workload"]: t[0] for t in R.build_tasks(cfg) if t[4]["exp"] == "main"}
    done = set()
    if os.path.exists(OUT):
        done = {(r["workload"], r["variant"], r["seed"]) for r in map(json.loads, open(OUT))}
    T = [(sc[w], w, k, s) for s in cfg["seeds"] for w in R.REAL for k in ("RD", "headroom", "headroom/S", "inputs/S") if (w, k, s) not in done]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
        for f in as_completed([ex.submit(one, x) for x in T]):
            with open(OUT, "a") as g:
                g.write(json.dumps(f.result(), default=R.plain) + "\n")
