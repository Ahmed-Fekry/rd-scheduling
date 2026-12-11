"""Discrete-time simulator of a geo-distributed cloud (nodes = datacenters / racks / servers).

Per tick t (tick_s seconds):
  1. jobs with arrival == t become *pending* at their origin node
  2. scheduler.migrate(sim, t)   -> may move running jobs (live migration, job paused while state is copied)
  3. scheduler.schedule(sim, t)  -> places pending jobs via sim.place(j, node)
  4. physics: progress, completions, power, energy, carbon, thermal update, metrics

Resources (CPU, MEM) are *reserved* from the moment a job is placed (including data-transfer time).
"""
from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np


@dataclass
class SimConfig:
    tick_s: float = 60.0
    horizon: int = 1440
    max_wait_factor: float = 3.0        # pending job is dropped (SLA violation) after max_wait_factor * sla ticks
    mig_kwh_per_gb: float = 2e-4        # network+host energy per migrated / transferred GB (calibrate / sweep!)
    cooldown_frac: float = 0.2          # jobs arriving in the last fraction of the horizon are excluded from job metrics
    thermal_margin: float = 2.0         # degC safety margin used by thermal-aware feasibility
    obs_noise: float = 0.0              # relative Gaussian noise on carbon *observations* seen by schedulers
    log_series: bool = True


class CloudSim:
    def __init__(self, topo, env, jobs: dict, cfg: SimConfig | None = None, seed: int = 0):
        self.topo, self.env, self.cfg = topo, env, cfg or SimConfig()
        self.rng = np.random.default_rng(seed + 777)
        self.N = topo.n
        self.J = {k: np.asarray(v) for k, v in jobs.items()}
        K = len(self.J["arrival"])
        self.K = K
        # job state
        self.status = np.zeros(K, np.int8)        # 0 future, 1 pending, 2 placed, 3 done, 4 dropped
        self.node = -np.ones(K, np.int64)
        self.rem = self.J["dur"].astype(float).copy()
        self.ready_at = np.zeros(K)               # tick when job may start/resume progressing
        self.finish = np.full(K, np.nan)
        self.start = np.full(K, np.nan)
        self.n_mig = np.zeros(K, np.int32)
        # node state
        self.res_cpu = np.zeros(self.N); self.res_mem = np.zeros(self.N)
        self.act_cpu = np.zeros(self.N)
        self.T = env.t0.copy()
        self.xfer_load = np.zeros(self.N)         # number of in-flight transfers touching node
        self.pending: list[int] = []
        self.running: list[int] = []
        self._next = 0
        self.t = 0
        # accounting
        self.energy_kwh = 0.0; self.carbon_kg = 0.0; self.carbon_dyn_kg = 0.0; self.carbon_xfer_kg = 0.0
        self.mig_gb = 0.0; self.mig_count = 0; self.rejected = 0
        self.therm_viol_nodeticks = 0; self.max_T = 0.0
        self.sched_time = 0.0; self.msgs_total = 0.0; self.msgs_max_sum = 0.0; self.msgs_max_peak = 0.0
        self.series = {k: [] for k in ["util_mean", "util_std", "T_max", "carbon_rate", "pending", "running"]}
        self.snap_every = max(1, self.cfg.horizon // 24)
        self.snaps = []     # per-node snapshots (util, attractiveness...) for figures
        self._obs_cache = {}

    # ----------------------------------------------------------- observations
    @property
    def free_cpu(self): return self.env.cap_cpu - self.res_cpu
    @property
    def free_mem(self): return self.env.cap_mem - self.res_mem
    def util(self): return self.res_cpu / self.env.cap_cpu
    def headroom(self): return np.clip(np.minimum(self.free_cpu / self.env.cap_cpu, self.free_mem / self.env.cap_mem), 0, 1)

    def carbon_obs(self, t=None):
        t = self.t if t is None else t
        c = self.env.carbon[min(t, self.cfg.horizon - 1)]
        if self.cfg.obs_noise > 0:
            if t not in self._obs_cache:
                self._obs_cache = {t: 1 + self.cfg.obs_noise * self.rng.standard_normal(self.N)}
            c = c * self._obs_cache[t]
        return c

    def temp_hat(self, t=None):
        """thermal utilisation: (T - T_amb) / (T_crit - T_amb)."""
        t = self.t if t is None else t
        amb = self.env.ambient[min(t, self.cfg.horizon - 1)]
        return (self.T - amb) / np.maximum(self.env.t_crit - amb, 1.0)

    # ----------------------------------------------------------- helpers
    def transfer_ticks_f(self, j, cand):
        """continuous transfer time in ticks to run job j on `cand` (input data + dispatch latency)."""
        J, tp = self.J, self.topo
        cand = np.atleast_1d(cand)
        d_data = (tp.lat_path[J["data_node"][j], cand] / 1000.0 + J["data_gb"][j] * tp.inv_bw_path[J["data_node"][j], cand])
        d_orig = tp.lat_path[J["origin"][j], cand] / 1000.0
        return np.maximum(d_data, d_orig) / self.cfg.tick_s

    def mig_ticks_f(self, j, src, cand):
        tp = self.topo
        cand = np.atleast_1d(cand)
        return (tp.lat_path[src, cand] / 1000.0 + self.J["mem"][j] * tp.inv_bw_path[src, cand]) / self.cfg.tick_s

    def thermal_ok(self, cand, cpu, t):
        env = self.env
        cand = np.atleast_1d(cand)
        u_new = (self.res_cpu[cand] + cpu) / env.cap_cpu[cand]
        T_ss = env.ambient[t, cand] + env.r_th[cand] * (env.p_idle[cand] + (env.p_max[cand] - env.p_idle[cand]) * u_new)
        return T_ss <= env.t_crit[cand] - self.cfg.thermal_margin

    def feasible(self, j, cand, t, thermal=False, sla=True, free=None):
        """Boolean mask over candidate nodes: CPU/MEM capacity, latency bound, (SLA deadline), (thermal)."""
        J = self.J
        cand = np.atleast_1d(cand)
        fc, fm = free if free is not None else (self.free_cpu, self.free_mem)
        ok = (fc[cand] >= J["cpu"][j]) & (fm[cand] >= J["mem"][j])
        if sla:
            ok &= self.topo.lat_path[J["origin"][j], cand] <= J["lat_max"][j]
            wait = t - J["arrival"][j]
            ok &= wait + np.floor(self.transfer_ticks_f(j, cand)) + J["dur"][j] <= J["sla"][j]
        if thermal:
            ok &= self.thermal_ok(cand, J["cpu"][j], min(t, self.cfg.horizon - 1))
        return ok

    # ----------------------------------------------------------- actions
    def place(self, j, node, t=None) -> bool:
        t = self.t if t is None else t
        J = self.J
        if self.status[j] != 1:
            return False
        if self.free_cpu[node] < J["cpu"][j] or self.free_mem[node] < J["mem"][j]:
            self.rejected += 1
            return False
        tt = float(self.transfer_ticks_f(j, node)[0])          # 0 when origin == data node == node
        self.res_cpu[node] += J["cpu"][j]; self.res_mem[node] += J["mem"][j]
        self.status[j] = 2; self.node[j] = node
        self.ready_at[j] = t + np.floor(tt)
        self.start[j] = self.ready_at[j]
        if tt > 0 and J["data_node"][j] != node:
            gb = J["data_gb"][j]; self.mig_gb += gb
            self._add_energy_transfer(gb, node, t)
        self.running.append(j)       # pending list is cleaned lazily after scheduling (status != 1)
        return True

    def migrate(self, j, dst, t=None) -> bool:
        t = self.t if t is None else t
        J = self.J
        if self.status[j] != 2 or self.ready_at[j] > t:
            return False
        src = self.node[j]
        if dst == src or self.free_cpu[dst] < J["cpu"][j] or self.free_mem[dst] < J["mem"][j]:
            return False
        tt = float(self.mig_ticks_f(j, src, dst)[0])
        self.res_cpu[src] -= J["cpu"][j]; self.res_mem[src] -= J["mem"][j]
        self.res_cpu[dst] += J["cpu"][j]; self.res_mem[dst] += J["mem"][j]
        self.node[j] = dst
        self.ready_at[j] = t + np.floor(tt) + 1          # paused during state copy
        self.n_mig[j] += 1; self.mig_count += 1; self.mig_gb += J["mem"][j]
        self._add_energy_transfer(J["mem"][j], dst, t)
        return True

    def _add_energy_transfer(self, gb, node, t):
        e = gb * self.cfg.mig_kwh_per_gb
        self.energy_kwh += e
        c = e * self.env.carbon[min(t, self.cfg.horizon - 1), node] / 1000.0
        self.carbon_kg += c; self.carbon_dyn_kg += c; self.carbon_xfer_kg += c

    # ----------------------------------------------------------- main loop
    def run(self, scheduler):
        cfg, env, J = self.cfg, self.env, self.J
        scheduler.reset(self)
        for t in range(cfg.horizon):
            self.t = t
            # 1. arrivals
            while self._next < self.K and J["arrival"][self._next] <= t:
                self.status[self._next] = 1; self.pending.append(self._next); self._next += 1
            # drop hopeless jobs
            if self.pending:
                pa = np.array(self.pending)
                late = (t - J["arrival"][pa]) > cfg.max_wait_factor * J["sla"][pa]
                for j in pa[late]:
                    self.status[j] = 4; self.finish[j] = t
                self.pending = [j for j in self.pending if self.status[j] == 1]
            # in-flight transfer load (congestion signal)
            self.xfer_load[:] = 0
            if self.running:
                rj = np.array(self.running)
                inflight = rj[self.ready_at[rj] > t]
                np.add.at(self.xfer_load, self.node[inflight], 1.0)
                np.add.at(self.xfer_load, J["data_node"][inflight], 1.0)
            # 2-3. scheduling
            t0 = time.perf_counter()
            scheduler.msgs_this_tick = (0.0, 0.0)
            scheduler.migrate(self, t)
            scheduler.schedule(self, t)
            self.sched_time += time.perf_counter() - t0
            mt, mm = scheduler.msgs_this_tick
            self.msgs_total += mt; self.msgs_max_sum += mm; self.msgs_max_peak = max(self.msgs_max_peak, mm)
            self.pending = [j for j in self.pending if self.status[j] == 1]
            # 4. physics
            self._physics(t)
            if cfg.log_series and t % self.snap_every == 0:
                self.snaps.append(dict(t=t, util=self.util().copy(), T=self.T.copy(),
                                       carbon=env.carbon[t].copy(), **scheduler.snapshot()))
        self._finish_unfinished()
        return self.metrics()

    def _physics(self, t):
        env, J, cfg = self.env, self.J, self.cfg
        act = np.zeros(self.N)
        if self.running:
            rj = np.array(self.running)
            go = rj[self.ready_at[rj] <= t]
            if len(go):
                np.add.at(act, self.node[go], J["cpu"][go])
                speed = np.where(self.T[self.node[go]] > env.t_crit[self.node[go]], env.cfg.throttle, 1.0)
                self.rem[go] -= speed
                done = go[self.rem[go] <= 1e-9]
                for j in done:
                    self.status[j] = 3; self.finish[j] = t + 1
                    self.res_cpu[self.node[j]] -= J["cpu"][j]; self.res_mem[self.node[j]] -= J["mem"][j]
                if len(done):
                    ds = set(done.tolist()); self.running = [j for j in self.running if j not in ds]
        self.act_cpu = act
        u = act / env.cap_cpu
        P = env.power_kw(u) * env.pue(t)                                  # kW incl. facility overhead
        e = P * cfg.tick_s / 3600.0                                        # kWh per node
        ci = env.carbon[t]
        self.energy_kwh += float(e.sum())
        self.carbon_kg += float((e * ci).sum() / 1000.0)
        e_dyn = (env.power_kw(u) - env.p_idle) * env.pue(t) * cfg.tick_s / 3600.0
        self.carbon_dyn_kg += float((e_dyn * ci).sum() / 1000.0)
        # thermal RC update
        alpha = min(1.0, cfg.tick_s / env.cfg.tau_th_s)
        self.T += alpha * (env.ambient[t] + env.r_th * env.power_kw(u) - self.T)
        viol = self.T > env.t_crit
        self.therm_viol_nodeticks += int(viol.sum()); self.max_T = max(self.max_T, float(self.T.max()))
        if cfg.log_series:
            ur = self.util()
            self.series["util_mean"].append(float(ur.mean())); self.series["util_std"].append(float(ur.std()))
            self.series["T_max"].append(float(self.T.max())); self.series["carbon_rate"].append(float((e * ci).sum() / 1000.0))
            self.series["pending"].append(len(self.pending)); self.series["running"].append(len(self.running))

    def _finish_unfinished(self):
        for j in range(self.K):
            if self.status[j] in (0, 1, 2) and self.J["arrival"][j] < self.cfg.horizon:
                self.finish[j] = np.nan

    # ----------------------------------------------------------- metrics
    def metrics(self) -> dict:
        J = self.J
        in_win = J["arrival"] < (1.0 - self.cfg.cooldown_frac) * self.cfg.horizon
        arrived = (self.status > 0) & in_win
        done = (self.status == 3) & in_win
        resp = self.finish - J["arrival"]
        viol = np.zeros(self.K, bool)
        viol[done] = resp[done] > J["sla"][done]
        viol |= (self.status == 4) & in_win
        # jobs still pending/running at the horizon end that already missed their deadline also violate
        open_ = arrived & ~done & (self.status != 4)
        viol[open_] = (self.cfg.horizon - J["arrival"][open_]) > J["sla"][open_]
        nA = max(int(arrived.sum()), 1)
        r = resp[done]
        slow = r / J["dur"][done]
        util_std = np.array(self.series["util_std"]) if self.series["util_std"] else np.array([0.0])
        um = np.array(self.series["util_mean"]) if self.series["util_mean"] else np.array([1.0])
        K_ticks = self.cfg.horizon
        core_h = float(np.sum(J["cpu"][done] * J["dur"][done])) * self.cfg.tick_s / 3600.0
        return dict(
            n_jobs=int(nA), completed_frac=float(done.sum() / nA), sla_violation=float(viol[arrived].mean()),
            resp_mean=float(np.mean(r)) if len(r) else np.nan, resp_p95=float(np.percentile(r, 95)) if len(r) else np.nan,
            slowdown_mean=float(np.mean(slow)) if len(slow) else np.nan,
            carbon_kg=self.carbon_kg, carbon_dyn_kg=self.carbon_dyn_kg, carbon_xfer_kg=self.carbon_xfer_kg,
            energy_kwh=self.energy_kwh, carbon_g_per_core_h=1000.0 * self.carbon_kg / max(core_h, 1e-9),
            carbon_g_per_kwh=1000.0 * self.carbon_kg / max(self.energy_kwh, 1e-9),
            therm_viol_frac=self.therm_viol_nodeticks / (self.N * K_ticks), max_temp=self.max_T,
            util_std_mean=float(util_std.mean()), util_cv=float(np.mean(util_std / np.maximum(um, 1e-9))),
            migrations_per_job=self.mig_count / nA, mig_gb=self.mig_gb, rejected=self.rejected,
            sched_ms_per_tick=1000 * self.sched_time / K_ticks,
            sched_us_per_job=1e6 * self.sched_time / nA,
            msgs_per_node_tick=self.msgs_total / (self.N * K_ticks),
            msgs_max_entity_tick=self.msgs_max_sum / K_ticks, msgs_peak_entity=self.msgs_max_peak,
        )
