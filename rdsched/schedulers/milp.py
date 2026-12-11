"""Centralised batch MILP baseline (full global information).

For the pending set P (earliest-deadline first, jobs with at least one feasible node, batches of max_jobs):
    min  sum_{j,i} c_ji x_ji  -  M * sum_{j,i} x_ji        (M > max c_ji: placing always beats waiting)
    s.t. sum_i x_ji <= 1                               (each job placed at most once)
         sum_j cpu_j x_ji <= free_cpu_i  (thermally limited if thermal_aware)
         sum_j mem_j x_ji <= free_mem_i
         x_ji = 0 for pairs violating latency / deadline / single-job thermal constraints
    c_ji = a_c * w_j * (CI_i/CI_ref) * PUE_i + a_l * transfer_j,i / dur_j + a_t * That_i + a_b * util_i
Solved with scipy.optimize.milp (HiGHS); falls back to a greedy rounding if no solution is returned in time.
"""
from __future__ import annotations
import os, contextlib
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from .base import Scheduler


@contextlib.contextmanager
def _quiet():
    try:
        fd = os.dup(1); null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 1)
    except OSError:
        yield; return
    try:
        yield
    finally:
        os.dup2(fd, 1); os.close(fd); os.close(null)


class MILPScheduler(Scheduler):
    name = "MILP"

    def __init__(self, window: int = 1, max_jobs: int = 100, time_limit: float = 1.0, mip_rel_gap: float = 0.02,
                 a_c: float = 1.0, a_l: float = 0.3, a_t: float = 0.3, a_b: float = 0.2, big_m: float = 10.0,
                 thermal_aware: bool = True, sla_aware: bool = True, topk: int | None = None, max_batches: int = 5):
        super().__init__(thermal_aware=thermal_aware, sla_aware=sla_aware)
        self.window, self.max_jobs, self.time_limit, self.gap = window, max_jobs, time_limit, mip_rel_gap
        self.a_c, self.a_l, self.a_t, self.a_b, self.big_m, self.topk = a_c, a_l, a_t, a_b, big_m, topk
        self.max_batches = max_batches
        self.n_timeouts = 0; self.n_solves = 0

    def schedule(self, sim, t):
        """Batch assignment of the pending queue.

        Fixes over the first version (which collapsed under backlog in 24 h runs):
          * jobs that no node can serve any more (deadline already unreachable) are skipped before the
            batch is formed, so they no longer occupy the max_jobs places and starve placeable jobs;
          * the pending queue is solved in successive batches of max_jobs (EDF order), up to max_batches
            per tick, instead of a single batch;
          * the placement reward big_m is raised above the largest cost of the batch, so placing a job on any
            feasible node is always better than leaving it waiting (very large jobs were never placed before).
        """
        if t % self.window or not sim.pending:
            return
        N = sim.N
        allN = np.arange(N)
        queue = [j for j in self.by_deadline(sim)
                 if sim.feasible(j, allN, t, thermal=self.thermal_aware, sla=self.sla_aware).any()]
        placed = 0
        for b in range(self.max_batches):
            batch = [j for j in queue[b * self.max_jobs:(b + 1) * self.max_jobs] if sim.status[j] == 1]
            if not batch:
                break
            placed += self._solve(sim, t, batch)
        self.central_msgs(sim, placed)

    def _solve(self, sim, t, jobs):
        J, env, N = sim.J, sim.env, sim.N
        allN = np.arange(N)
        ref_work = max(float(np.median(J["cpu"] * J["dur"])), 1.0)
        ci = sim.carbon_obs(t) / env.cfg.ci_ref * env.pue(min(t, env.horizon - 1))
        th = np.clip(sim.temp_hat(t), 0, 1.5); ut = sim.util()
        rows, cols, cost = [], [], []
        for a, j in enumerate(jobs):
            ok = sim.feasible(j, allN, t, thermal=self.thermal_aware, sla=self.sla_aware)
            c = allN[ok]
            if len(c) == 0:
                continue
            tt = sim.transfer_ticks_f(j, c)
            cj = (self.a_c * (J["cpu"][j] * J["dur"][j] / ref_work) * ci[c] + self.a_l * tt / max(J["dur"][j], 1.0)
                  + self.a_t * th[c] + self.a_b * ut[c])
            if self.topk and len(c) > self.topk:
                keep = np.argsort(cj)[: self.topk]; c, cj = c[keep], cj[keep]
            rows += [a] * len(c); cols += c.tolist(); cost += cj.tolist()
        if not rows:
            return 0
        rows, cols, cost = np.array(rows), np.array(cols), np.array(cost)
        m, K = len(rows), len(jobs)
        jj = np.array(jobs)
        free_cpu = sim.free_cpu.copy()
        if self.thermal_aware:
            safe = env.max_safe_util(min(t, env.horizon - 1)) * env.cap_cpu - sim.res_cpu
            free_cpu = np.minimum(free_cpu, safe)
        A = sp.vstack([
            sp.coo_matrix((np.ones(m), (rows, np.arange(m))), shape=(K, m)),
            sp.coo_matrix((J["cpu"][jj][rows], (cols, np.arange(m))), shape=(N, m)),
            sp.coo_matrix((J["mem"][jj][rows], (cols, np.arange(m))), shape=(N, m)),
        ]).tocsr()
        ub = np.r_[np.ones(K), np.maximum(free_cpu, 0), sim.free_mem]
        big_m = max(self.big_m, float(cost.max()) + 1.0)          # any feasible placement beats leaving the job waiting
        self.n_solves += 1
        with _quiet():                                       # HiGHS prints to the C-level stdout
            res = milp(c=cost - big_m, constraints=LinearConstraint(A, -np.inf, ub), integrality=np.ones(m),
                       bounds=Bounds(0, 1), options=dict(time_limit=self.time_limit, mip_rel_gap=self.gap, disp=False))
        if res.x is not None:
            sel = np.nonzero(res.x > 0.5)[0]
        else:                                               # greedy fallback
            self.n_timeouts += 1
            sel = np.argsort(cost)
        done_jobs, placed = set(), 0
        for e in sel:
            a, i = int(rows[e]), int(cols[e])
            if a in done_jobs:
                continue
            if sim.place(jobs[a], i, t):
                done_jobs.add(a); placed += 1
        return placed
