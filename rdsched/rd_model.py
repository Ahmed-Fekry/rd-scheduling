"""Graph reaction-diffusion (activator-inhibitor) dynamics.

Fields (one scalar per node i):
    u_i  workload activator   (placement attractiveness)
    v_i  carbon-thermal inhibitor

Exogenous, *measured* inputs (NOT part of the evolving state):
    s_i      compute headroom in [0,1]           = min(free CPU frac, free MEM frac)
    l_i      task-locality signal in [0,1]       = squashed resident-data demand
    sigma_i  environmental stress >= 0           = w_c * CI_i/CI_ref + w_T * That_i + w_N * q_i
             (carbon intensity, thermal utilisation, network congestion)

Dynamics (L = D - W is the weighted graph Laplacian):
    du/dt = -Du * L u + rho_u * s * h(u) / (1 + v) + eta_u * l - delta_u * u ,   h(u) = u^2 / (1 + kappa u^2)
    dv/dt = -Dv * L v + rho_v * u + sigma - delta_v * v

Explicit Euler with step dt.  Non-negativity is preserved if dt * (D_max * d_max + delta_max) <= 1.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp


@dataclass
class RDParams:
    Du: float = 0.05
    Dv: float = 0.60
    rho_u: float = 1.6
    kappa: float = 1.0
    eta_u: float = 0.20
    delta_u: float = 0.50
    rho_v: float = 0.50
    delta_v: float = 0.50
    w_c: float = 0.40       # carbon weight in sigma
    w_T: float = 0.40       # thermal weight in sigma
    w_N: float = 0.20       # congestion weight in sigma
    dt: float = 0.5         # RD time units per scheduler tick
    substeps: int = 1       # RD updates per scheduler tick (= neighbour message rounds)
    lam: float = 1.0        # attractiveness A = (u - lam * v) / scale
    a_scale: float | None = None   # normalisation of A; default = analytical bound u_bound

    @classmethod
    def turing(cls, **kw):
        """Preset inside the Turing-unstable region of the homogeneous steady state (checked by turing_report)."""
        d = dict(Du=0.05, Dv=4.0, rho_u=8.0, kappa=0.25, eta_u=0.05, delta_u=1.0, rho_v=1.0, delta_v=0.5,
                 dt=0.15, a_scale=2.0)
        d.update(kw)
        return cls(**d)

    @property
    def scale(self) -> float:
        return self.a_scale if self.a_scale else self.u_bound

    @property
    def u_bound(self) -> float:
        """Upper bound of u in the invariant region (s<=1, l<=1)."""
        return (self.rho_u / self.kappa + self.eta_u) / self.delta_u

    def v_bound(self, sigma_max: float = 1.5) -> float:
        return (self.rho_v * self.u_bound + sigma_max) / self.delta_v


class RDModel:
    def __init__(self, L: sp.csr_matrix, params: RDParams):
        self.L = L
        self.p = params
        self.n = L.shape[0]
        self.d_max = float(L.diagonal().max())
        self.u = np.zeros(self.n)
        self.v = np.zeros(self.n)

    # ------------------------------------------------------------------
    def stable_dt(self) -> float:
        """Largest dt that keeps the explicit scheme non-negative (Prop. 2 in the paper)."""
        p = self.p
        return 1.0 / (max(p.Du, p.Dv) * self.d_max + max(p.delta_u, p.delta_v))

    def check(self):
        if self.p.dt > self.stable_dt() + 1e-12:
            raise ValueError(f"dt={self.p.dt} exceeds stable bound {self.stable_dt():.3f}")

    def reaction(self, u, v, s, loc, sigma, use_inhib=True, use_self=True):
        p = self.p
        h = u * u / (1.0 + p.kappa * u * u) if use_self else u / (1.0 + p.kappa * u)
        f = p.rho_u * s * h / ((1.0 + v) if use_inhib else 1.0) + p.eta_u * loc - p.delta_u * u
        g = p.rho_v * u + sigma - p.delta_v * v
        return f, g

    def step(self, s, loc, sigma, use_diffusion=True, use_inhib=True, use_self=True):
        """One scheduler tick of RD dynamics (p.substeps Euler steps).  Returns (u, v)."""
        p = self.p
        for _ in range(p.substeps):
            f, g = self.reaction(self.u, self.v, s, loc, sigma, use_inhib, use_self)
            du = f - (p.Du * (self.L @ self.u) if use_diffusion else 0.0)
            dv = g - (p.Dv * (self.L @ self.v) if use_diffusion else 0.0)
            self.u = np.maximum(self.u + p.dt * du, 0.0)
            self.v = np.maximum(self.v + p.dt * dv, 0.0)
        return self.u, self.v

    def attractiveness(self, use_inhib=True):
        p = self.p
        return (self.u - (p.lam * self.v if use_inhib else 0.0)) / p.scale

    def warm_start(self, s, loc, sigma, iters=50, **kw):
        for _ in range(iters):
            self.step(s, loc, sigma, **kw)


# =============================================================== Turing analysis
def fixed_points(p: RDParams, s: float, loc: float, sigma: float, grid: int = 20001):
    """Homogeneous steady states (u*, v*) with all nodes sharing (s, loc, sigma)."""
    ub = p.u_bound * 1.2 + 1.0
    u = np.linspace(0.0, ub, grid)
    v = (p.rho_v * u + sigma) / p.delta_v
    h = u * u / (1 + p.kappa * u * u)
    f = p.rho_u * s * h / (1 + v) + p.eta_u * loc - p.delta_u * u
    idx = np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) <= 0)[0]
    out = []
    for i in idx:                                   # linear interpolation of the root
        a, b = f[i], f[i + 1]
        uu = u[i] if a == b else u[i] - a * (u[i + 1] - u[i]) / (b - a)
        out.append((uu, (p.rho_v * uu + sigma) / p.delta_v))
    return out


def jacobian(p: RDParams, u, v, s):
    hp = 2 * u / (1 + p.kappa * u * u) ** 2
    h = u * u / (1 + p.kappa * u * u)
    fu = p.rho_u * s * hp / (1 + v) - p.delta_u
    fv = -p.rho_u * s * h / (1 + v) ** 2
    return np.array([[fu, fv], [p.rho_v, -p.delta_v]])


def dispersion(p: RDParams, J: np.ndarray, lam: np.ndarray):
    """max Re eigenvalue of (J - Lambda * diag(Du, Dv)) for each Laplacian eigenvalue Lambda."""
    D = np.diag([p.Du, p.Dv])
    return np.array([np.max(np.linalg.eigvals(J - l * D).real) for l in lam])


def turing_report(p: RDParams, L_eigs: np.ndarray, s=0.6, loc=0.3, sigma=0.4):
    """Linear-stability report on a graph.  For each homogeneous fixed point returns:
        stable_without_diffusion, turing_unstable (some graph eigenvalue destabilises it),
        the unstable band of Lambda and the dispersion curve."""
    rep = []
    for (u, v) in fixed_points(p, s, loc, sigma):
        J = jacobian(p, u, v, s)
        tr, det = np.trace(J), np.linalg.det(J)
        stable0 = (tr < 0) and (det > 0)
        b = p.Dv * J[0, 0] + p.Du * J[1, 1]
        disc = b * b - 4 * p.Du * p.Dv * det
        band = None
        if stable0 and b > 0 and disc > 0:
            r = np.sqrt(disc)
            band = ((b - r) / (2 * p.Du * p.Dv), (b + r) / (2 * p.Du * p.Dv))
        disp = dispersion(p, J, L_eigs)
        rep.append(dict(u=u, v=v, J=J, stable_without_diffusion=bool(stable0), band=band,
                        turing_unstable=bool(stable0 and np.any(disp[L_eigs > 1e-9] > 1e-9)),
                        max_growth=float(disp[L_eigs > 1e-9].max()) if np.any(L_eigs > 1e-9) else 0.0,
                        dispersion=disp))
    return rep
