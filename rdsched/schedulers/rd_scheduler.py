"""Proposed method: graph reaction-diffusion scheduler (and the diffusion-only load-balancing ablation).

Pipeline (per tick)
  1. measure local inputs (headroom s_i, locality l_i, stress sigma_i)         -- exogenous, measured
  2. advance activator/inhibitor fields u, v one RD step (neighbour exchange)  -- reaction-diffusion dynamics
  3. attractiveness A_i = (u_i - lam * v_i) / u_bound
  4. migration of running jobs along attractiveness gradients (if benefit > cost)
  5. dispatch of pending jobs to eligible, constraint-satisfying destinations in the origin's h-hop neighbourhood
"""
from __future__ import annotations
from collections import deque
import numpy as np
from .base import Scheduler
from ..rd_model import RDModel, RDParams


class RDScheduler(Scheduler):
    name = "RD"

    def __init__(self, params: RDParams | None = None, mode: str = "rd",
                 hops: int = 1, escalate_ticks: int = 3, h_max: int = 3,
                 gamma_loc: float = 0.25, loc_scale_ms: float = 20.0, eta_cost: float = 0.5,
                 theta_disp: float = 0.02, herd: float = 1.0,
                 migration: bool = True, theta_mig: float = 0.08, eta_mig: float = 0.5,
                 mig_util_trigger: float = 0.75, stress_trigger: float = 0.8, mig_frac: float = 0.15,
                 min_rem: float = 3.0, comm_delay: int = 0, q_ref: float = 10.0, loc_sat: float = 0.05,
                 thermal_aware: bool = True, sla_aware: bool = True,
                 use_inhib: bool = True, use_diffusion: bool = True, use_self: bool = True,
                 use_locality: bool = True, name: str | None = None):
        super().__init__(thermal_aware=thermal_aware, sla_aware=sla_aware)
        self.params = params or RDParams()
        self.mode = mode                                   # 'rd' | 'lb'  (diffusion load balancing, no fields)
        self.hops, self.escalate_ticks, self.h_max = hops, escalate_ticks, max(h_max, hops)
        self.gamma_loc, self.loc_scale_ms, self.eta_cost = gamma_loc, loc_scale_ms, eta_cost
        self.theta_disp, self.herd = theta_disp, herd
        self.migration, self.theta_mig, self.eta_mig = migration, theta_mig, eta_mig
        self.mig_util_trigger, self.stress_trigger, self.mig_frac = mig_util_trigger, stress_trigger, mig_frac
        self.min_rem, self.comm_delay, self.q_ref, self.loc_sat = min_rem, comm_delay, q_ref, loc_sat
        self.use_inhib, self.use_diffusion, self.use_self = use_inhib, use_diffusion, use_self
        self.use_locality = use_locality
        if name:
            self.name = name

    # ---------------------------------------------------------------- setup
    def reset(self, sim):
        super().reset(sim)
        self.model = RDModel(sim.topo.L, self.params)
        self.model.check()
        self.A = np.zeros(sim.N); self.sigma = np.zeros(sim.N)
        self.buf = deque(maxlen=self.comm_delay + 1)
        self._cand_cache = {}
        self._last_t = -1
        self._first = True
        E2 = float(sum(len(x) for x in sim.topo.nbrs))
        self._state_msgs = (E2 * self.params.substeps, sim.topo.max_degree * self.params.substeps)

    def snapshot(self):
        return dict(A=self.A.copy(), u=self.model.u.copy(), v=self.model.v.copy(), sigma=self.sigma.copy())

    # ---------------------------------------------------------------- fields
    def _ensure(self, sim, t):
        if self._last_t == t:
            return
        self._last_t = t
        J, env, p = sim.J, sim.env, self.params
        if self.mode == "lb":                               # classic diffusion load balancing: attract to idle nodes
            self.A = 1.0 - sim.util()
            self.sigma = np.zeros(sim.N)
        else:
            s = sim.headroom()
            pend = np.array(sim.pending, dtype=np.int64)
            dem = (np.bincount(J["data_node"][pend], weights=J["cpu"][pend], minlength=sim.N)
                   if len(pend) else np.zeros(sim.N))
            loc = np.tanh(dem / (self.loc_sat * env.cap_cpu)) if self.use_locality else np.zeros(sim.N)
            ci = np.clip(sim.carbon_obs(t) / env.cfg.ci_ref, 0, 1.5)
            th = np.clip(sim.temp_hat(t), 0, 1.5)
            q = np.clip(sim.xfer_load / self.q_ref, 0, 1.0)
            self.sigma = p.w_c * ci + p.w_T * th + p.w_N * q                  # measured stress (external input)
            kw = dict(use_diffusion=self.use_diffusion, use_inhib=self.use_inhib, use_self=self.use_self)
            if self._first:
                self.model.warm_start(s, loc, self.sigma, **kw); self._first = False
            self.model.step(s, loc, self.sigma, **kw)
            self.A = self.model.attractiveness(self.use_inhib)
        self.buf.append((self.A.copy(), sim.free_cpu.copy(), sim.free_mem.copy()))
        self.add_msgs(*self._state_msgs)

    def _obs(self):
        A, fc, fm = self.buf[0]                              # oldest entry = comm_delay ticks stale
        return A.copy(), (fc, fm)

    def _cands(self, sim, o, H):
        key = (o, H)
        if key not in self._cand_cache:
            self._cand_cache[key] = np.nonzero(sim.topo.hops[o] <= H)[0]
        return self._cand_cache[key]

    # ---------------------------------------------------------------- dispatch
    def schedule(self, sim, t):
        """Dispatch.  With stale neighbour information (comm_delay > 0) a node keeps a local copy of its
        neighbours' free capacity, subtracts the jobs it sends, always uses its own current capacity, and when a
        destination rejects a job (admission control) it tries the next-best candidate (max 3 tries).  With
        comm_delay = 0 the behaviour is exactly the original one."""
        self._ensure(sim, t)
        if not sim.pending:
            return
        J, topo = sim.J, sim.topo
        A, free = self._obs()
        cap = sim.env.cap_cpu
        stale = self.comm_delay > 0
        if stale:
            fc, fm = free[0].copy(), free[1].copy()      # this node's local, possibly stale view of neighbours' free capacity
        extra = {}
        for j in self.by_deadline(sim):
            o = int(J["origin"][j])
            wait = t - J["arrival"][j]
            H = min(self.hops + int(wait // self.escalate_ticks), self.h_max)
            cand = self._cands(sim, o, H)
            if H > self.hops:
                extra[o] = max(extra.get(o, 0), max(0, len(cand) - 1 - len(topo.nbrs[o])))
            if stale:                                     # a node always knows its own current capacity
                fc[o], fm[o] = sim.free_cpu[o], sim.free_mem[o]
            ok = sim.feasible(j, cand, t, thermal=self.thermal_aware, sla=self.sla_aware, free=(fc, fm) if stale else None)
            if not ok.any():
                continue
            c = cand[ok]
            tt = sim.transfer_ticks_f(j, c)
            score = A[c] - self.eta_cost * tt / max(J["dur"][j], 1.0)
            if self.use_locality and self.mode == "rd":
                score = score + self.gamma_loc * np.exp(-topo.lat_path[J["data_node"][j], c] / self.loc_scale_ms)
            order = list(np.argsort(-score))
            if o in c:
                io = int(np.nonzero(c == o)[0][0])
                if score[order[0]] - score[io] <= self.theta_disp:
                    order.remove(io); order.insert(0, io)
            for b in order[: (3 if stale else 1)]:        # with stale views: if the target rejects, try the next best (max 3 tries)
                best = int(c[b])
                if sim.place(j, best, t):
                    A[best] -= self.herd * J["cpu"][j] / cap[best]
                    if stale:
                        fc[best] -= J["cpu"][j]; fm[best] -= J["mem"][j]
                    break
                elif stale:
                    fc[best], fm[best] = 0.0, 0.0             # rejected: treat as full for the rest of this tick
        if extra:
            self.add_msgs(sum(extra.values()), self._state_msgs[1] + max(extra.values()))

    # ---------------------------------------------------------------- migration
    def migrate(self, sim, t):
        self._ensure(sim, t)
        if not self.migration or not sim.running:
            return
        J, topo = sim.J, sim.topo
        util = sim.util()
        norm_sigma = self.sigma / max(self.params.w_c + self.params.w_T + self.params.w_N, 1e-9)
        trig = (util > self.mig_util_trigger) | ((norm_sigma > self.stress_trigger) if self.mode == "rd" else False)
        nodes = np.nonzero(trig)[0]
        if len(nodes) == 0:
            return
        A, _ = self._obs()
        rj = np.array(sim.running, dtype=np.int64)
        rj = rj[(sim.ready_at[rj] <= t) & (sim.rem[rj] >= self.min_rem) & np.isin(sim.node[rj], nodes)]
        if len(rj) == 0:
            return
        order = np.argsort(sim.node[rj], kind="stable"); rj = rj[order]
        bounds = np.flatnonzero(np.diff(sim.node[rj])) + 1
        groups = np.split(rj, bounds)
        cap = sim.env.cap_cpu
        nmig = 0
        for g in sorted(groups, key=lambda g: A[sim.node[g[0]]]):       # most unattractive nodes first
            i = int(sim.node[g[0]])
            nb = topo.nbrs[i]
            if len(nb) == 0:
                continue
            k = max(1, int(self.mig_frac * len(g)))
            pri = sim.rem[g] / (1.0 + J["mem"][g])                      # long remaining work, small state
            for j in g[np.argsort(-pri)[:k]]:
                mt = sim.mig_ticks_f(j, i, nb)
                ok = (sim.free_cpu[nb] >= J["cpu"][j]) & (sim.free_mem[nb] >= J["mem"][j])
                if self.sla_aware:
                    ok &= topo.lat_path[J["origin"][j], nb] <= J["lat_max"][j]
                    ok &= (t - J["arrival"][j]) + np.floor(mt) + 1 + sim.rem[j] <= J["sla"][j]
                if self.thermal_aware:
                    ok &= sim.thermal_ok(nb, J["cpu"][j], t)
                if not ok.any():
                    continue
                net = (A[nb] - A[i]) - self.eta_mig * mt / max(sim.rem[j], 1.0)
                net = np.where(ok, net, -np.inf)
                b = int(np.argmax(net))
                if net[b] > self.theta_mig and sim.migrate(j, int(nb[b]), t):
                    A[nb[b]] -= self.herd * J["cpu"][j] / cap[nb[b]]
                    A[i] += self.herd * J["cpu"][j] / cap[i]
                    nmig += 1
        if nmig:
            self.add_msgs(nmig, 1)
