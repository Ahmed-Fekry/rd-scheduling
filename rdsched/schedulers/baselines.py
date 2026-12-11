"""Heuristic baselines.  All use the same feasibility filter (capacity, latency bound, deadline);
the thermal filter is applied only if thermal_aware=True."""
from __future__ import annotations
import numpy as np
from .base import Scheduler


class _Central(Scheduler):
    def schedule(self, sim, t):
        if not sim.pending:
            return
        allN = np.arange(sim.N)
        placed = 0
        for j in self.by_deadline(sim):
            ok = sim.feasible(j, allN, t, thermal=self.thermal_aware, sla=self.sla_aware)
            if not ok.any():
                continue
            c = allN[ok]
            if sim.place(j, int(self.choose(sim, j, c, t)), t):
                placed += 1
        self.central_msgs(sim, placed)

    def choose(self, sim, j, cand, t):
        raise NotImplementedError


class LocalOnly(Scheduler):
    """No migration: run at the origin node if it fits, otherwise wait."""
    name = "Local"

    def schedule(self, sim, t):
        for j in self.by_deadline(sim):
            o = int(sim.J["origin"][j])
            if sim.feasible(j, [o], t, thermal=self.thermal_aware, sla=self.sla_aware)[0]:
                sim.place(j, o, t)


class RoundRobin(_Central):
    name = "RoundRobin"

    def reset(self, sim):
        super().reset(sim); self.ptr = 0

    def choose(self, sim, j, cand, t):
        nxt = cand[cand >= self.ptr]
        pick = int(nxt[0] if len(nxt) else cand[0])
        self.ptr = (pick + 1) % sim.N
        return pick


class LeastLoaded(_Central):
    name = "LeastLoaded"

    def choose(self, sim, j, cand, t):
        return cand[np.argmin(sim.util()[cand])]


class CarbonGreedy(_Central):
    """Globally lowest (observed) carbon intensity among feasible nodes; ties by load."""
    name = "CarbonGreedy"

    def choose(self, sim, j, cand, t):
        ci = sim.carbon_obs(t)[cand]
        return cand[np.lexsort((sim.util()[cand], np.round(ci, 1)))[0]]
