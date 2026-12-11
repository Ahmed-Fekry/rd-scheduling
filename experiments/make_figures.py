#!/usr/bin/env python
"""Create paper/figures/*.pdf from results/*.csv|pkl.  Figures whose inputs are missing are skipped."""
from __future__ import annotations
import os, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False,
                     # match the paper's Times body text
                     "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"],
                     "mathtext.fontset": "stix", "legend.fontsize": 8, "legend.frameon": False,
                     "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})
NAMES = {"MARL-lite": "MARL-lite", "LeastLoaded": "LeastLoaded", "CarbonGreedy": "CarbonGreedy"}


def top_legend(fig, ax, ncol=8, y=1.02):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, y), handletextpad=0.4, columnspacing=1.2)
STYLE = {"RD": dict(c="C3", m="o"), "MILP": dict(c="C0", m="s"), "LeastLoaded": dict(c="C2", m="^"),
         "CarbonGreedy": dict(c="C1", m="v"), "MARL-lite": dict(c="C4", m="D"), "DiffLB": dict(c="C5", m="P"),
         "Local": dict(c="0.5", m="x"), "RoundRobin": dict(c="C8", m="*")}


def _csv(n):
    p = os.path.join(RES, n + ".csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig); print("wrote", name)


def fig_pareto():
    df = _csv("main")
    if df is None:
        return
    d = df[np.isclose(df.load, 0.8)] if np.isclose(df.load, 0.8).any() else df[df.load == df.groupby("load").seed.nunique().idxmax()]
    g = d.groupby("scheduler")[["carbon_g_per_core_h", "sla_violation", "therm_viol_frac"]].agg(["mean", "std"])
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    for s in g.index:
        st = STYLE.get(s, dict(c="k", m="o"))
        for k, (yc, yl) in enumerate([("sla_violation", "SLA violations (%)"), ("therm_viol_frac", "Thermal violations (% of node-ticks)")]):
            ax[k].errorbar(g.loc[s, ("carbon_g_per_core_h", "mean")], 100 * g.loc[s, (yc, "mean")],
                           xerr=g.loc[s, ("carbon_g_per_core_h", "std")], yerr=100 * g.loc[s, (yc, "std")],
                           fmt=st["m"], color=st["c"], label=s, capsize=2)
            ax[k].set_xlabel("Carbon (g/core-h)"); ax[k].set_ylabel(yl)
    fig.tight_layout(); top_legend(fig, ax[0])
    save(fig, "fig_pareto.pdf")


def fig_convergence():
    p = os.path.join(RES, "series.pkl")
    if not os.path.exists(p):
        return
    d = pickle.load(open(p, "rb"))["series"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for s, ser in d.items():
        st = STYLE.get(s, dict(c="k", m="o"))
        ax[0].plot(ser["util_std"], color=st["c"], label=s, lw=1)
        ax[1].plot(np.cumsum(ser["carbon_rate"]), color=st["c"], lw=1)
        ax[2].plot(ser["T_max"], color=st["c"], lw=1)
    ax[0].set_ylabel("Std. of node utilization"); ax[1].set_ylabel("Cumulative carbon (kg)"); ax[2].set_ylabel("Peak temperature ($^\\circ$C)")
    for a in ax: a.set_xlabel("Tick (1 min)")
    fig.tight_layout(); top_legend(fig, ax[0])
    save(fig, "fig_convergence.pdf")


def fig_scal():
    s = _csv("scal")
    if s is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
    for m, g in s.groupby("scheduler"):
        st = STYLE.get(m, dict(c="k", m="o"))
        a = g.groupby("n_nodes")[["sched_ms_per_tick", "msgs_max_entity_tick"]].mean()
        ax[0].loglog(a.index, a.sched_ms_per_tick, marker=st["m"], color=st["c"], label=m)
        ax[1].loglog(a.index, a.msgs_max_entity_tick, marker=st["m"], color=st["c"])
    ax[0].set_xlabel("Nodes $N$"); ax[0].set_ylabel("Scheduling time (ms/tick)")
    ax[1].set_xlabel("Nodes $N$"); ax[1].set_ylabel("Messages at busiest entity per tick")
    fig.tight_layout(); top_legend(fig, ax[0], ncol=5)
    save(fig, "fig_scalability.pdf")


def fig_sens():
    s = _csv("sens")
    if s is None:
        return
    params = list(dict.fromkeys(s.param))
    names = {"rd.Du": r"$D_u$", "rd.Dv": r"$D_v$", "rd.rho_u": r"$\rho_u$", "rd.w_c": r"$\omega_c$",
             "rd.substeps": "Substeps", "theta_mig": r"$\theta_{\rm mig}$", "hops": "Initial hops $h$"}
    ncol = int(np.ceil(len(params) / 2))
    fig, axes = plt.subplots(2, ncol, figsize=(7.2, 3.8))
    cmax = 1.05 * max(s.groupby(["param", "value"]).carbon_g_per_core_h.mean())
    cmin = 0.95 * min(s.groupby(["param", "value"]).carbon_g_per_core_h.mean())
    smax = 1.3 * 100 * s.groupby(["param", "value"]).sla_violation.mean().max()
    for k, (ax, p) in enumerate(zip(axes.ravel(), params)):
        g = s[s.param == p].groupby("value")[["sla_violation", "carbon_g_per_core_h"]].agg(["mean", "std"])
        x = np.arange(len(g)); 
        ax.plot(x, g[("carbon_g_per_core_h", "mean")], marker="o", color="C3")
        ax.set_ylim(cmin, cmax); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in g.index], fontsize=7)
        ax.set_xlabel(names.get(p, p), fontsize=8); ax.tick_params(axis="y", labelsize=7, colors="C3")
        ax2 = ax.twinx(); ax2.grid(False)
        ax2.plot(x, 100 * g[("sla_violation", "mean")], marker="s", ls="--", color="C0")
        ax2.set_ylim(0, smax); ax2.tick_params(axis="y", labelsize=7, colors="C0")
        if k % ncol == 0:
            ax.set_ylabel("Carbon (g/core-h)", color="C3", fontsize=8)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        if k % ncol == ncol - 1 or k == len(params) - 1:
            ax2.set_ylabel("SLA violations (%)", color="C0", fontsize=8)
        else:
            ax2.tick_params(axis="y", right=False, labelright=False)
            ax2.spines["right"].set_visible(False)
    for ax in axes.ravel()[len(params):]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig_sensitivity.pdf")


def fig_turing():
    p = os.path.join(RES, "turing.pkl")
    if not os.path.exists(p):
        return
    d = pickle.load(open(p, "rb"))
    lam = d["lam"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    for a, name in zip(ax, ["default", "turing"]):
        for r in d[name]:
            if r["stable0"]:
                a.plot(lam[lam > 1e-9], r["dispersion"][lam > 1e-9], "o-", ms=2, lw=0.8, label=f"s={r['s']}")
        a.axhline(0, color="k", lw=0.6); a.set_xlabel("Laplacian eigenvalue $\\Lambda_k$")
        a.set_title({"default": "Default parameters", "turing": "Turing preset"}[name], fontsize=9)
    ax[0].set_ylabel("Growth rate max Re $\\mu(\\Lambda_k)$"); ax[0].legend(loc="lower left", ncol=3, title="input level $s$", fontsize=7, title_fontsize=7)
    save(fig, "fig_turing_dispersion.pdf")


def fig_snapshots():
    p = os.path.join(RES, "series.pkl")
    if not os.path.exists(p):
        return
    d = pickle.load(open(p, "rb"))
    if "snaps" not in d or not d["snaps"]:
        return
    snaps, xy, E = d["snaps"], d["coords"], d["edges"]
    idx = np.linspace(0, len(snaps) - 1, 4).astype(int)
    fields = [("carbon", "Carbon intensity"), ("u", "Activator $u$"), ("v", "Inhibitor $v$"), ("util", "Utilization")]
    fig, axes = plt.subplots(len(fields), len(idx), figsize=(6.2, 5.6))
    for r, (k, lab) in enumerate(fields):
        vals = np.concatenate([snaps[i][k] for i in idx]); vmin, vmax = vals.min(), vals.max()
        for c, i in enumerate(idx):
            a = axes[r, c]
            for e in E:
                a.plot(xy[e, 0], xy[e, 1], color="0.8", lw=0.4, zorder=1)
            sc = a.scatter(xy[:, 0], xy[:, 1], c=snaps[i][k], s=16, cmap="viridis", vmin=vmin, vmax=vmax, zorder=2)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if r == 0: a.set_title(f"$t$ = {snaps[i]['t']} min", fontsize=9)
            if c == 0: a.set_ylabel(lab, fontsize=9)
        fig.colorbar(sc, ax=axes[r].tolist(), fraction=0.02, pad=0.01)
    fig.savefig(os.path.join(OUT, "fig_snapshots.pdf"), bbox_inches="tight"); plt.close(fig); print("wrote fig_snapshots.pdf")


def fig_load():
    r = _csv("robust")
    if r is None:
        return
    g = r[r.param == "load"]
    if g.empty:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    for m, gg in g.groupby("scheduler"):
        st = STYLE.get(m, dict(c="k", m="o")); a = gg.groupby("value")[["sla_violation", "carbon_g_per_core_h"]].mean()
        ax[0].plot(a.index, 100 * a.sla_violation, marker=st["m"], color=st["c"], label=m)
        ax[1].plot(a.index, a.carbon_g_per_core_h, marker=st["m"], color=st["c"])
    ax[0].set_xlabel("Offered load"); ax[0].set_ylabel("SLA violations (%)"); ax[1].set_xlabel("Offered load"); ax[1].set_ylabel("Carbon (g/core-h)")
    ax[0].legend(fontsize=6)
    save(fig, "fig_load.pdf")


if __name__ == "__main__":
    for f in (fig_pareto, fig_convergence, fig_scal, fig_sens, fig_turing, fig_snapshots, fig_load):
        try:
            f()
        except Exception as e:   # keep going; a missing result should not block the others
            print("skip", f.__name__, "->", repr(e))
