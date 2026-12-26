#!/usr/bin/env python
"""Tables and figures of the paper from results_real/ (written by run_real.py and run_nofields.py)."""
import json, os, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import make_figures as F          # shared style; also provides the Turing dispersion figure

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, TAB, FIG = (os.path.join(ROOT, *p) for p in (("results_real",), ("paper", "tables"), ("paper", "figures")))
S = ["Local", "RoundRobin", "LeastLoaded", "CarbonGreedy", "DiffLB", "MARL-lite", "MILP", "RD"]
W = ["alibaba2018", "borg2019"]
WN = {"alibaba2018": "Alibaba 2018", "borg2019": "Google Borg 2019", "synthetic": "Generated jobs"}
C, V, P95, TH, MSG, MS = "carbon_g_per_core_h", "sla_violation", "resp_p95", "therm_viol_frac", "msgs_max_entity_tick", "sched_ms_per_tick"
SCALE = {V: 100, TH: 100}
D = pd.read_csv(os.path.join(RES, "all.csv"))
D["transfer"] = D[C] * D.carbon_xfer_kg / D.carbon_kg
D["compute"] = D[C] - D.transfer
MAIN = D[D.exp == "main"]


def col(df, c):
    return df.set_index("seed").sort_index()[c] * SCALE.get(c, 1)


def cell(x, ref, c, dec, best=False, std=True):
    a = col(x, c); s = f"{a.mean():.{dec}f}"
    if std:
        s += f"$\\pm${a.std(ddof=1):.{dec}f}"
    if ref is not None:
        r = col(ref, c).reindex(a.index)
        if len(a) > 5 and not np.allclose(a, r) and wilcoxon(a, r).pvalue < 0.05:
            s += "$^\\dagger$"
    return f"\\textbf{{{s}}}" if best else s


def best(frames, c, dec, skip=("Local",)):
    m = {k: round(col(x, c).mean(), dec) for k, x in frames.items() if k not in skip}
    lo = min(m.values()); w = [k for k in m if m[k] == lo]
    return w[0] if len(w) == 1 else None


def table(name, caption, spec, head, body, wide=True, sep=4):
    e = "table*" if wide else "table"; width = "\\textwidth" if wide else "\\columnwidth"
    t = (f"\\begin{{{e}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:{name}}}\n\\footnotesize\n\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
         f"\\resizebox{{\\ifdim\\width>{width} {width}\\else\\width\\fi}}{{!}}{{%\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n"
         + "\n".join(body) + f"\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{{e}}}\n")
    open(os.path.join(TAB, f"tab_{name}.tex"), "w").write(t); print("tab", name)


def pick(d, w, v):
    return d[(d.workload == w) & (d.variant == v)]


def tab_main():
    cols = [(w, c, k) for w in W for c, k in ((C, 2), (V, 2), (P95, 1), (TH, 2), (MSG, 0))] + [("synthetic", C, 2), ("synthetic", V, 2)]
    fr = {w: {s: pick(MAIN, w, s) for s in S} for w in WN}
    b = [best(fr[w], c, k) if c not in (TH, MSG) else None for w, c, k in cols]
    body = [" & ".join([s] + [cell(fr[w][s], None if s == "RD" else fr[w]["RD"], c, k, b[i] == s, std=c in (C, V)) for i, (w, c, k) in enumerate(cols)]) + " \\\\" for s in S]
    h1 = " & \\multicolumn{5}{c}{Alibaba 2018} & \\multicolumn{5}{c}{Google Borg 2019} & \\multicolumn{2}{c}{Generated jobs} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\\cmidrule(lr){12-13}\n"
    h2 = "Method & " + " & ".join((["Carbon", "SLA viol.", "P95", "Therm.", "Msgs"] * 2) + ["Carbon", "SLA viol."]) + " \\\\\n"
    h3 = " & " + " & ".join((["(g/core-h)", "(\\%)", "(ticks)", "(\\%)", "/tick"] * 2) + ["(g/core-h)", "(\\%)"]) + " \\\\"
    table("main", "Main comparison at offered load 0.8 with real grid carbon intensity: 32 sites, 24\\,h, mean$\\pm$std over 10 runs (10 different days of 2021, networks and seeds). $\\dagger$: differs from RD (paired Wilcoxon, $p<0.05$). Msgs: messages per tick at the busiest entity. Bold: best method, not counting Local, which leaves 8--15\\% of jobs unfinished.",
          "l" + "c" * 12, h1 + h2 + h3, body, sep=3)


def tab_fair():
    f = D[D.exp == "fair"]; body = []
    fr = {w: {s: (pick(MAIN, w, s) if s in ("RD", "MILP") else pick(f, w, s)) for s in S} for w in W}
    b = {(w, c): best(fr[w], c, 2) for w in W for c in (C, V)}
    for s in S:
        body.append(" & ".join([s] + [cell(fr[w][s], None if s == "RD" else fr[w]["RD"], c, 2, b[w, c] == s, std=False) for w in W for c in (C, V)]) + " \\\\")
    table("fair", "Fairness run: the thermal filter is given to every method (load 0.8, 10 runs). No method exceeds the temperature limit. Notation as in Table~\\ref{tab:main}.",
          "lcccc", " & \\multicolumn{2}{c}{Alibaba 2018} & \\multicolumn{2}{c}{Borg 2019} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nMethod & Carbon & SLA (\\%) & Carbon & SLA (\\%) \\\\", body, wide=False)


def tab_load():
    L = D[D.exp == "load"].assign(value=lambda x: x.value.astype(float)); body = []
    lo = (0.6, 0.8, 0.9, 1.0)
    g = lambda w, l, s: pick(MAIN, w, s) if l == 0.8 else pick(L[L.value == l], w, s)
    for s in S:
        r = [s]
        for w in W:
            for l in lo:
                x = g(w, l, s)
                r.append("--" if not len(x) else cell(x, None if s == "RD" else g(w, l, "RD"), C, 2, s == "RD", std=False) + f"/{col(x, V).mean():.2f}")
        body.append(" & ".join(r) + " \\\\")
    table("load", "Carbon (g/core-h) / SLA violations (\\%) as the offered load grows (10 runs). $\\dagger$: carbon differs from RD ($p<0.05$). RD has the lowest mean carbon in every column. At load 1.0 only the methods shown were run.",
          "l" + "c" * 8, " & \\multicolumn{4}{c}{Alibaba 2018} & \\multicolumn{4}{c}{Google Borg 2019} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nMethod & " + " & ".join([f"load {l}" for l in lo] * 2) + " \\\\", body)


AB = [("RD (evaluated version)", None), ("w/o inhibitor", 0), ("w/o carbon signal ($\\omega_c=0$)", "w/o carbon signal"), ("w/o diffusion", 0), ("w/o self-enhancement", 0),
      ("Turing preset", 0), ("w/o locality", 0), ("w/o transfer cost", 0), ("w/o SLA filter", 0), ("w/o thermal filter", 0)]
MIG = [("with migration ($\\theta_{\\rm mig}=0.08$)", "RD + migration"), ("with migration ($\\theta_{\\rm mig}=0.16$)", "RD + migration, theta_mig=0.16")]
NOF = [("no fields: $A=(s-\\sigma)/S$", "inputs/S"), ("no fields: $A=(1-\\rho)/S$", "headroom/S"), ("no fields: $A=1-\\rho$", "headroom")]


def nofields():
    p = os.path.join(RES, "nofields.jsonl")
    return pd.DataFrame(map(json.loads, open(p))) if os.path.exists(p) else None


def tab_ablation():
    A = D[D.exp == "ablation"]; N = nofields(); body = []

    def row(lab, get, ref):
        r = [lab]
        for w in W:
            x, y = get(w), ref(w)
            rel = 100 * (x[C].mean() / y[C].mean() - 1)
            r += [cell(x, None if x is y else y, C, 2, std=False), "--" if x is y else f"{rel:+.1f}".replace("-", "$-$"), cell(x, None if x is y else y, V, 2, std=False), f"{col(x, TH).mean():.2f}"]
        body.append(" & ".join(r) + " \\\\")
    rd = {w: pick(MAIN, w, "RD") for w in W}
    for lab, v in AB:
        row(lab, (lambda w: rd[w]) if v is None else (lambda w, v=v, lab=lab: pick(A, w, v or lab)), lambda w: rd[w])
    if N is not None:
        body.append("\\midrule")
        nr = {w: pick(N, w, "RD") for w in W}
        for lab, v in NOF:
            row(lab, lambda w, v=v: pick(N, w, v), lambda w: nr[w])
    body.append("\\midrule")
    for lab, v in MIG:
        row(lab, lambda w, v=v: pick(A, w, v), lambda w: rd[w])
    table("ablation", "Ablation at load 0.8 (10 runs). $\\Delta$: change of carbon relative to RD. $\\dagger$: differs from RD ($p<0.05$). Middle block: the same decision layer with the evolved fields replaced by the current local inputs. Bottom block: live migration, which the first version of the method used (Sec.~\\ref{sec:journey}).",
          "l" + "cccc" * 2, " & \\multicolumn{4}{c}{Alibaba 2018} & \\multicolumn{4}{c}{Google Borg 2019} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\nVariant & Carbon & $\\Delta$ (\\%) & SLA (\\%) & Therm.\\ (\\%) & Carbon & $\\Delta$ (\\%) & SLA (\\%) & Therm.\\ (\\%) \\\\", body)


def tab_data():
    X = D[D.exp == "datasize"].assign(value=lambda x: x.value.astype(float)); body = []
    vs = (0.0, 0.1, 0.3, 1.0, 3.0); ss = ("CarbonGreedy", "DiffLB", "MARL-lite", "RD")
    g = lambda w, v, s: pick(MAIN, w, s) if v == 1 else pick(X[X.value == v], w, s)
    for w in W:
        body.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{WN[w]}}}}} \\\\")
        for s in ss:
            body.append(" & ".join([s] + [cell(g(w, v, s), None if s == "RD" else g(w, v, "RD"), C, 2, best({k: g(w, v, k) for k in ss}, C, 2) == s, std=False) for v in vs]) + " \\\\")
    table("datasize", "Carbon (g/core-h) when the input-data volume of every job is multiplied by a factor (load 0.8, 10 runs; factor 1: median 50\\,GB). Bold: lowest. $\\dagger$: differs from RD ($p<0.05$).",
          "lccccc", "Method & $\\times 0$ & $\\times 0.1$ & $\\times 0.3$ & $\\times 1$ & $\\times 3$ \\\\", body, wide=False)


def tab_energy():
    """No scheduler reads the transfer energy, so the schedules do not depend on it and the transfer share of the carbon scales with it."""
    vs = ((2e-4, "$2\\times10^{-4}$"), (5e-4, "$5\\times10^{-4}$"), (1e-3, "$10^{-3}$"), (2e-3, "$2\\times10^{-3}$"), (7.5e-3, "$7.5\\times10^{-3}$")); body = []
    fr = {v: MAIN.assign(**{C: MAIN["compute"] + MAIN["transfer"] * v / 2e-4}) for v, _ in vs}
    for w in W:
        body.append(f"\\multicolumn{{{len(vs) + 1}}}{{l}}{{\\emph{{{WN[w]}}}}} \\\\")
        for s in S:
            body.append(" & ".join([s] + [cell(pick(fr[v], w, s), None if s == "RD" else pick(fr[v], w, "RD"), C, 2, best({k: pick(fr[v], w, k) for k in S}, C, 2, skip=()) == s, std=False) for v, _ in vs]) + " \\\\")
    table("energy", "Carbon (g/core-h) for other values of the transfer energy (kWh/GB), computed from the runs of Table~\\ref{tab:main} (load 0.8, 10 runs). Bold: lowest. $\\dagger$: differs from RD ($p<0.05$).",
          "l" + "c" * len(vs), "Method & " + " & ".join(n for _, n in vs) + " \\\\", body, wide=False)


def tab_scal():
    X = D[D.exp == "scal"].assign(value=lambda x: x.value.astype(int)); body = []; ns = (16, 64, 256, 1024)
    for s in ("LeastLoaded", "CarbonGreedy", "MARL-lite", "MILP", "RD"):
        r = [s]
        for n in ns:
            x = X[(X.value == n) & (X.variant == s)]
            r.append("--" if not len(x) else f"{x[MS].mean():.0f}/{x[MSG].mean():.0f}/{x[C].mean():.2f}/{100 * x[V].mean():.2f}")
        body.append(" & ".join(r) + " \\\\")
    x = X[X.variant == "RD"].groupby("value")[MS].mean()
    body.append("RD, time per site & " + " & ".join(f"{x[n] / n:.2f}\\,ms" for n in ns) + " \\\\")
    table("scal", "Scalability: decision time (ms/tick, whole system) / messages per tick at the busiest entity / carbon (g/core-h) / SLA violations (\\%). Generated jobs, real carbon intensity, horizon 4\\,h, 5 runs. MILP was not run above $N=64$.",
          "lcccc", "Method & " + " & ".join(f"$N={n}$" for n in ns) + " \\\\", body)


def tab_radius():
    X = D[D.exp == "radius"].assign(value=lambda x: x.value.astype(int)); body = []
    for h in (1, 2, 3, 4, 6, 8, 99, -1):
        x = X[X.value == h]
        body.append(f"{'LeastLoaded' if h < 0 else 'RD, unbounded' if h == 99 else f'RD, $h_{{{chr(92)}max}}={h}$'} & {100 * x[V].mean():.2f} & {x[C].mean():.2f} & {x[MSG].mean():.0f} \\\\")
    table("radius", "Search-radius cap $h_{\\max}$ for waiting jobs ($N=256$, generated jobs, real carbon intensity, horizon 4\\,h, 3 runs).", "lccc", "Setting & SLA viol.\\ (\\%) & Carbon (g/core-h) & Max msgs/tick \\\\", body, wide=False)


def tab_topology():
    X = D[D.exp == "topo"]; body = []
    for t, n in (("ring", "Ring"), ("grid", "Grid"), ("geo_knn", "Geo-kNN"), ("small_world", "Small-world"), ("scale_free", "Scale-free")):
        for i, s in enumerate(("LeastLoaded", "DiffLB", "RD")):
            x, r = X[(X.value == t) & (X.variant == s)], X[(X.value == t) & (X.variant == "RD")]
            body.append(" & ".join([n if i == 0 else "", s, cell(x, None if s == "RD" else r, C, 2, s == "RD", std=False), cell(x, None if s == "RD" else r, V, 2, s == "RD", std=False), f"{x[MSG].mean():.0f}"]) + " \\\\")
    table("topology", "Effect of the network shape ($N=64$, Alibaba jobs, load 0.8, 10 runs). $\\dagger$: differs from RD ($p<0.05$).", "llccc", "Network & Method & Carbon & SLA (\\%) & Msgs \\\\", body, wide=False)


def tab_robust():
    X = D[D.exp == "robust"]; body = []
    for p, vs, lab in (("comm_delay", ("1", "2", "5"), "RD, neighbor data {} tick(s) old"), ("obs_noise", ("0.1", "0.3", "0.5"), "RD, carbon noise {}"), ("cg", ("0.1", "0.3", "0.5"), "CarbonGreedy, carbon noise {}")):
        if p == "comm_delay":
            body.append("RD, no delay, no noise & " + " & ".join(f"{col(pick(MAIN, w, 'RD'), c).mean():.2f}" for w in W for c in (C, V)) + " \\\\")
        if p == "cg":
            body.append("\\midrule\nCarbonGreedy, no noise & " + " & ".join(f"{col(pick(MAIN, w, 'CarbonGreedy'), c).mean():.2f}" for w in W for c in (C, V)) + " \\\\")
        for v in vs:
            q = X[(X.param == ("obs_noise" if p == "cg" else p)) & (X.value.astype(str) == v) & (X.variant == ("CarbonGreedy" if p == "cg" else "RD"))]
            body.append(lab.format(v) + " & " + " & ".join(f"{col(q[q.workload == w], c).mean():.2f}" for w in W for c in (C, V)) + " \\\\")
    table("robust", "Robustness to old neighbor data and to relative noise on the observed carbon intensity (load 0.8, 10 runs).", "lcccc",
          " & \\multicolumn{2}{c}{Alibaba 2018} & \\multicolumn{2}{c}{Borg 2019} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nSetting & Carbon & SLA (\\%) & Carbon & SLA (\\%) \\\\", body, wide=False)


# ------------------------------------------------------------------ figures
def fsave(fig, n):
    fig.savefig(os.path.join(FIG, n + ".pdf"), bbox_inches="tight"); plt.close(fig); print("fig", n)


def fig_breakdown():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    o = ["RoundRobin", "LeastLoaded", "MILP", "DiffLB", "CarbonGreedy", "MARL-lite", "Local", "RD"]
    for a, w in zip(ax, W + ["synthetic"]):
        g = MAIN[MAIN.workload == w].groupby("variant")[["compute", "transfer"]].mean().loc[o]; y = np.arange(len(o))
        a.barh(y, g["compute"], color="#4C78A8", label="Running the jobs"); a.barh(y, g["transfer"], left=g["compute"], color="#F2A65A", label="Moving input data")
        for i, t in enumerate(g.sum(axis=1)):
            a.text(t + .06, i, f"{t:.2f}", va="center", fontsize=7, fontweight="bold" if o[i] == "RD" else None)
        a.set_yticks(y); a.set_yticklabels(o); a.set_title(WN[w], fontsize=9); a.set_xlabel("Carbon (g/core-h)"); a.grid(axis="y", visible=False); a.set_xlim(0, 6.4)
    fig.tight_layout(); F.top_legend(fig, ax[0], ncol=2); fsave(fig, "fig_breakdown")


def series():
    return pickle.load(open(os.path.join(RES, "series.pkl"), "rb"))


def fig_convergence():
    R = [r for r in series() if r[0] == "alibaba2018"]; fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    sm = lambda x: pd.Series(x).rolling(30, min_periods=1).mean()
    for _, s, q, *_ in R:
        c = F.STYLE[s]["c"]; ax[0].plot(sm(q["util_std"]), color=c, label=s, lw=1); ax[1].plot(np.cumsum(q["carbon_rate"]), color=c, lw=1); ax[2].plot(sm(q["T_max"]), color=c, lw=1)
    ax[2].axhline(85, color="k", lw=.7, ls=":")
    ax[0].set_ylabel("Std. of site utilization"); ax[1].set_ylabel("Cumulative carbon,\njobs and cooling (kg)"); ax[2].set_ylabel("Hottest site ($^\\circ$C)")
    for a in ax: a.set_xlabel("Tick (1 min)")
    fig.tight_layout(); F.top_legend(fig, ax[0]); fsave(fig, "fig_convergence")


def fig_snapshots():
    _, _, _, snaps, (xy, Wm) = [r for r in series() if r[0] == "alibaba2018" and r[1] == "RD"][0]
    E = np.array(Wm.nonzero()).T; E = E[E[:, 0] < E[:, 1]]; idx = np.linspace(0, len(snaps) - 1, 4).astype(int)
    fig, axes = plt.subplots(4, 4, figsize=(6.2, 5.6))
    for r, (k, lab) in enumerate((("carbon", "Carbon intensity"), ("u", "Activator $u$"), ("v", "Inhibitor $v$"), ("util", "Utilization"))):
        v = np.concatenate([snaps[i][k] for i in idx])
        for c, i in enumerate(idx):
            a = axes[r, c]
            for e in E: a.plot(xy[e, 0], xy[e, 1], color="0.8", lw=.4, zorder=1)
            m = a.scatter(xy[:, 0], xy[:, 1], c=snaps[i][k], s=16, cmap="viridis", vmin=v.min(), vmax=v.max(), zorder=2)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if r == 0: a.set_title(f"$t$ = {snaps[i]['t']} min", fontsize=9)
            if c == 0: a.set_ylabel(lab, fontsize=9)
        fig.colorbar(m, ax=axes[r].tolist(), fraction=.02, pad=.01)
    fsave(fig, "fig_snapshots")


def fig_sens():
    X = D[D.exp == "sens"].assign(value=lambda x: x.value.astype(float)); df = {"rd.Du": .05, "rd.Dv": .6, "rd.rho_u": 1.6, "rd.w_c": .4, "rd.substeps": 1, "hops": 1}
    nm = {"rd.Du": "$D_u$", "rd.Dv": "$D_v$", "rd.rho_u": r"$\rho_u$", "rd.w_c": r"$\omega_c$", "rd.substeps": "Substeps", "hops": "Initial hops $h$"}
    fig, ax = plt.subplots(1, 6, figsize=(7.2, 1.9), sharey=True)
    for a, p in zip(ax, df):
        for w, c, m in ((W[0], "C3", "o"), (W[1], "C0", "s")):
            base = MAIN[(MAIN.workload == w) & (MAIN.variant == "RD") & (MAIN.seed < 5)][C].mean()
            g = X[(X.workload == w) & (X.param == p)].groupby("value")[C].mean(); g[df[p]] = base; g = 100 * (g.sort_index() / base - 1)
            a.plot(range(len(g)), g.values, marker=m, ms=4, color=c, label=WN[w], lw=1); j = list(g.index).index(df[p])
        a.axvline(j, color="0.6", lw=.8, ls=":"); a.set_xticks(range(len(g))); a.set_xticklabels([f"{v:g}" for v in g.index], fontsize=7); a.set_xlabel(nm[p])
    ax[0].set_ylabel("Change in carbon (%)"); fig.tight_layout(); F.top_legend(fig, ax[0], ncol=2); fsave(fig, "fig_sensitivity")


def fig_scal():
    X = D[D.exp == "scal"].assign(value=lambda x: x.value.astype(int)); fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    for m, g in X.groupby("variant"):
        a = g.groupby("value")[[MS, MSG]].mean(); st = F.STYLE[m]
        ax[0].loglog(a.index, a[MS], marker=st["m"], color=st["c"], label=m); ax[1].loglog(a.index, a[MSG], marker=st["m"], color=st["c"])
    a = X[X.variant == "RD"].groupby("value")[MS].mean(); ax[0].loglog(a.index, a / a.index, marker="o", mfc="w", ls="--", color="C3", label="RD, per site")
    for q in ax: q.set_xlabel("Number of sites $N$"); q.set_xticks([16, 64, 256, 1024]); q.set_xticklabels([16, 64, 256, 1024]); q.minorticks_off()
    ax[0].set_ylabel("Decision time (ms/tick)"); ax[1].set_ylabel("Messages per tick,\nbusiest entity"); fig.tight_layout(); F.top_legend(fig, ax[0], ncol=6); fsave(fig, "fig_scalability")


if __name__ == "__main__":
    for f in (tab_main, tab_fair, tab_load, tab_ablation, tab_data, tab_energy, tab_scal, tab_radius, tab_topology, tab_robust, fig_breakdown, fig_snapshots, fig_sens, fig_scal):
        f()
