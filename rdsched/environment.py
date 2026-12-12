"""Node hardware, power, thermal and carbon-intensity models.

Power      P_i = p_idle_i + (p_max_i - p_idle_i) * u_i                (kW, u = active CPU utilisation)
Facility   PUE_i(t) = pue0 + k_pue * max(0, T_amb_i(t) - 18)
Thermal    dT_i/dt = (T_amb_i + R_th_i * P_i - T_i) / tau_th          (first-order RC model)
Throttle   if T_i > T_crit  ->  jobs on node progress at `throttle` speed
Carbon     emissions_i(t) = PUE * P_i * dt * CI_i(t) / 1000           (kg CO2, CI in gCO2/kWh)

All constants are *defaults* and should be calibrated (see traces.calibrate_power_thermal for M100 ExaData).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class EnvConfig:
    cpu_per_node: float = 512.0           # vCPU per node (datacenter / rack aggregate)
    mem_per_node: float = 2048.0          # GB
    hetero: float = 0.3                   # relative capacity heterogeneity
    w_per_core_max: float = 10.0          # W per vCPU at full load
    idle_frac: float = 0.4
    r_th: float = 11.0                    # degC / kW
    tau_th_s: float = 600.0               # thermal time constant (s)
    t_crit: float = 85.0                  # degC
    throttle: float = 0.7                 # speed when T > t_crit
    pue0: float = 1.1
    k_pue: float = 0.02
    ci_ref: float = 700.0                 # gCO2/kWh used to normalise carbon stress
    carbon_amp: float = 0.35              # relative diurnal swing
    carbon_noise: float = 0.05
    amb_base: tuple = (12.0, 30.0)
    amb_amp: float = 6.0


class Environment:
    def __init__(self, n: int, horizon: int, tick_s: float, coords: np.ndarray,
                 cfg: EnvConfig | None = None, seed: int = 0,
                 carbon: np.ndarray | None = None, ambient: np.ndarray | None = None):
        self.cfg = cfg = cfg or EnvConfig()
        rng = np.random.default_rng(seed + 12345)
        self.n, self.horizon, self.tick_s = n, horizon, tick_s
        sc = 1.0 + cfg.hetero * rng.uniform(-1, 1, n)
        self.cap_cpu = np.round(cfg.cpu_per_node * sc)
        self.cap_mem = np.round(cfg.mem_per_node * sc)
        self.p_max = self.cap_cpu * cfg.w_per_core_max / 1000.0           # kW
        self.p_idle = cfg.idle_frac * self.p_max
        self.r_th = cfg.r_th * rng.uniform(0.9, 1.1, n)
        self.t_crit = np.full(n, cfg.t_crit)
        hours = np.arange(horizon) * tick_s / 3600.0
        phase = 2 * np.pi * coords[:, 0]                                    # "time-zone" phase
        # ambient temperature (degC)
        if ambient is None:
            base = rng.uniform(*cfg.amb_base, n)
            self.ambient = base[None] + cfg.amb_amp * np.sin(2 * np.pi * hours[:, None] / 24 - phase[None] - 1.5)
        else:
            self.ambient = ambient
        # carbon intensity (gCO2/kWh): regional base * (1 + diurnal) + AR(1) noise
        if carbon is None:
            cb = rng.uniform(80, 650, n)
            amp = cfg.carbon_amp * rng.uniform(0.5, 1.0, n)
            ci = cb[None] * (1 + amp[None] * np.sin(2 * np.pi * hours[:, None] / 24 + phase[None]))
            eps = np.zeros((horizon, n)); z = np.zeros(n)
            for t in range(horizon):
                z = 0.98 * z + np.sqrt(1 - 0.98 ** 2) * rng.standard_normal(n)
                eps[t] = z
            self.carbon = np.clip(ci * (1 + cfg.carbon_noise * eps), 20, None)
        else:
            self.carbon = carbon
        self.t0 = self.ambient[0] + self.r_th * self.p_idle                # initial temperature

    # ----------------------------------------------------------- helpers
    def pue(self, t):
        return self.cfg.pue0 + self.cfg.k_pue * np.maximum(0.0, self.ambient[t] - 18.0)

    def power_kw(self, u_active):
        return self.p_idle + (self.p_max - self.p_idle) * np.clip(u_active, 0, 1)

    def steady_temp(self, t, u):
        return self.ambient[t] + self.r_th * self.power_kw(u)

    def max_safe_util(self, t, margin: float = 2.0):
        """Largest utilisation that keeps the steady-state temperature below T_crit - margin."""
        u = (self.t_crit - margin - self.ambient[t] - self.r_th * self.p_idle) / (
            self.r_th * (self.p_max - self.p_idle))
        return np.clip(u, 0.0, 1.0)


def load_carbon_csv(path: str, regions: list[str], tick_s: float, horizon: int,
                    time_col="datetime", region_col="zone", value_col="carbon_intensity", start=None) -> np.ndarray:
    """Load a long-format carbon-intensity CSV (e.g. exported from Electricity Maps / WattTime / grid operators)
    and resample to (horizon, len(regions)) at `tick_s` resolution.  Column names are configurable.
    `start` (anything pd.Timestamp accepts) selects where the simulated horizon begins; default: first timestamp."""
    df = pd.read_csv(path, parse_dates=[time_col])
    out = np.zeros((horizon, len(regions)))
    t0 = pd.Timestamp(start) if start is not None else df[time_col].min()
    for k, r in enumerate(regions):
        s = df[df[region_col] == r].set_index(time_col)[value_col].sort_index()
        secs = (s.index - t0).total_seconds().values
        grid = np.arange(horizon) * tick_s
        out[:, k] = np.interp(grid, secs, s.values)
    return out
