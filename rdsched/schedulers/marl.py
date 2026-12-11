"""MARL-lite baseline: parameter-shared, decentralised-execution linear Q-learning (gamma = 0).

Each origin node acts as an agent that scores {itself} U neighbours with Q(s,a) = w . phi(s,a) from *local*
observations and picks epsilon-greedily.  Training (learn=True) uses the immediate negative cost as reward.
This is intentionally a light-weight learned baseline.  For a stronger comparison replace it with MAPPO/QMIX by
implementing the same Scheduler interface (reset / schedule / migrate) -- see README.
"""
from __future__ import annotations
import numpy as np
from .base import Scheduler

D_FEAT = 9


class MARLLite(Scheduler):
    name = "MARL-lite"

    def __init__(self, eps: float = 0.1, lr: float = 0.02, learn: bool = False, seed: int = 0,
                 thermal_aware: bool = False, sla_aware: bool = True, w: np.ndarray | None = None,
                 a_c: float = 1.0, a_l: float = 0.5, a_t: float = 1.0, a_b: float = 0.5):
        super().__init__(thermal_aware=thermal_aware, sla_aware=sla_aware)
        self.eps, self.lr, self.learn = eps, lr, learn
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(D_FEAT) if w is None else w.copy()
        self.a = (a_c, a_l, a_t, a_b)

    def reset(self, sim):
        super().reset(sim)
        self._E2 = float(sum(len(x) for x in sim.topo.nbrs)); self._dmax = sim.topo.max_degree

    def _phi(self, sim, j, c, t):
        J, env, tp = sim.J, sim.env, sim.topo
        o = J["origin"][j]
        tt = sim.transfer_ticks_f(j, c)
        u_after = (sim.res_cpu[c] + J["cpu"][j]) / env.cap_cpu[c]
        return np.c_[np.ones(len(c)), sim.headroom()[c], u_after, sim.carbon_obs(t)[c] / env.cfg.ci_ref,
                     np.clip(sim.temp_hat(t)[c], 0, 1.5), tp.lat_path[o, c] / 50.0, tt / max(J["dur"][j], 1.0),
                     np.exp(-tp.lat_path[J["data_node"][j], c] / 20.0), (c == o).astype(float)]

    def _cost(self, phi):
        a_c, a_l, a_t, a_b = self.a
        return a_c * phi[:, 3] + a_l * (phi[:, 5] + phi[:, 6]) + a_t * np.maximum(phi[:, 4] - 0.9, 0) * 5 + a_b * phi[:, 2] ** 2

    def schedule(self, sim, t):
        if not sim.pending:
            self.add_msgs(self._E2, self._dmax); return
        J, topo = sim.J, sim.topo
        for j in self.by_deadline(sim):
            o = int(J["origin"][j])
            cand = np.r_[o, topo.nbrs[o]]
            ok = sim.feasible(j, cand, t, thermal=self.thermal_aware, sla=self.sla_aware)
            if not ok.any():
                continue
            c = cand[ok]
            phi = self._phi(sim, j, c, t)
            q = phi @ self.w
            a = self.rng.integers(len(c)) if (self.learn and self.rng.random() < self.eps) else int(np.argmax(q))
            if sim.place(j, int(c[a]), t) and self.learn:
                r = -self._cost(phi[a:a + 1])[0]
                self.w += self.lr * (r - q[a]) * phi[a]
        self.add_msgs(self._E2, self._dmax)
