#!/usr/bin/env python
"""Turn results/*.csv into LaTeX tables in paper/tables/*.tex  (mean ± std over seeds, best value in bold,
† = RD differs significantly from that row, paired Wilcoxon signed-rank over seeds, p<0.05).

    python experiments/make_tables.py                 # build tables from whatever result files exist
    python experiments/make_tables.py --placeholders  # write '--' placeholder tables (paper compiles before results)
"""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "tables")

# metric key -> (header, scale, decimals, lower_is_better)
M = dict(
    sla_violation=("SLA viol. (\\%)", 100, 2, True),
    resp_p95=("P95 resp. (ticks)", 1, 1, True),
    carbon_g_per_core_h=("Carbon (g/core-h)", 1, 2, True),
    therm_viol_frac=("Therm. viol. (\\%)", 100, 2, True),
    util_cv=("Load CV", 1, 3, True),
    migrations_per_job=("Migr./job", 1, 3, True),
    msgs_max_entity_tick=("Max msgs/tick", 1, 1, True),
    sched_ms_per_tick=("Decision time (ms/tick)", 1, 2, True),
    carbon_kg=("Carbon (kg)", 1, 1, True),
    energy_kwh=("Energy (kWh)", 1, 1, True),
)
MAIN_COLS = ["sla_violation", "resp_p95", "carbon_g_per_core_h", "therm_viol_frac", "util_cv", "migrations_per_job",
             "msgs_max_entity_tick"]
SCHEDS = ["Local", "RoundRobin", "LeastLoaded", "CarbonGreedy", "DiffLB", "MARL-lite", "MILP", "RD"]
ABL = ["RD (full)", "w/o inhibitor", "w/o diffusion", "w/o self-enhancement", "w/o locality", "w/o migration",
       "w/o SLA filter", "w/o thermal filter", "w/o cost-aware moves", "Turing preset"]
HEADLINE = 0.8   # headline load of the main comparison (scenario.load in configs/default.yaml)
TOPOS = ["ring", "grid", "geo_knn", "small_world", "scale_free"]


def _ms(x, scale, dec):
    x = np.asarray(x, float) * scale
    return x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0


def _sig(df, col, a, b, key="seed"):
    """paired Wilcoxon between schedulers a and b on `col`, paired by seed."""
    try:
        from scipy.stats import wilcoxon
        pa = df[df.scheduler == a].set_index(key)[col]; pb = df[df.scheduler == b].set_index(key)[col]
        idx = pa.index.intersection(pb.index)
        if len(idx) < 6 or np.allclose(pa[idx].values, pb[idx].values):
            return False
        return wilcoxon(pa[idx].values, pb[idx].values).pvalue < 0.05
    except Exception:
        return False


def fmt_table(df, rows, cols, row_col="scheduler", ref="RD", caption="", label="", placeholder=False,
              first_header="Method", mark_sig=True, bold_best=True, extra_groupby=None):
    head = " & ".join([first_header] + [M[c][0] for c in cols]) + " \\\\"
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\footnotesize", "\\setlength{\\tabcolsep}{5pt}",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule", head, "\\midrule"]
    stats = {}
    if not placeholder:
        for r in rows:
            sub = df[df[row_col] == r]
            for c in cols:
                if len(sub) and c in sub:
                    stats[(r, c)] = _ms(sub[c].values, M[c][1], M[c][2])
    best = {}
    for c in cols:
        # "Local" never moves work, so its zero messages / migrations are not a meaningful best
        vals = {r: stats[(r, c)][0] for r in rows if (r, c) in stats and np.isfinite(stats[(r, c)][0]) and r != "Local"}
        if vals:
            b = (min if M[c][3] else max)(vals, key=vals.get)
            shown = {r: round(v, M[c][2]) for r, v in vals.items()}
            if sum(v == shown[b] for v in shown.values()) == 1:   # bold only a unique winner
                best[c] = b
    for r in rows:
        cells = []
        for c in cols:
            if placeholder or (r, c) not in stats:
                cells.append("--")
                continue
            mu, sd = stats[(r, c)]
            s = f"{mu:.{M[c][2]}f}$\\pm${sd:.{M[c][2]}f}"
            if mark_sig and ref in rows and r != ref and _sig(df.rename(columns={row_col: "scheduler"}), c, r, ref):
                s += "$^\\dagger$"
            if bold_best and best.get(c) == r:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        name = r.replace("_", "\\_").replace("&", "\\&")
        lines.append(" & ".join([name] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    if "\\resizebox" not in text:   # two-column layout: shrink any table that is wider than its column
        width = "\\textwidth" if text.startswith("\\begin{table*}") else "\\columnwidth"
        text = text.replace("\\begin{tabular}", "\\resizebox{\\ifdim\\width>%s %s\\else\\width\\fi}{!}{%%\n\\begin{tabular}" % (width, width), 1)
        text = text.replace("\\end{tabular}", "\\end{tabular}}", 1)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text)
    print("wrote", name)


def load(name):
    p = os.path.join(RES, name + ".csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def main(placeholders=False):
    df = None if placeholders else load("main")
    ph = df is None
    # ---- Table: main comparison (headline load = the most common load in the file)
    if not ph:
        headline = HEADLINE if np.isclose(df.load, HEADLINE).any() else df.groupby("load").seed.nunique().idxmax()
        d = df[np.isclose(df.load, headline)]
    else:
        d = None
    write("tab_main.tex", fmt_table(d, SCHEDS, MAIN_COLS, placeholder=ph,
          caption="Main comparison at load 0.8 (mean$\\pm$std over 10 seeds; best in bold; "
                  "$\\dagger$: significantly different from RD, paired Wilcoxon, $p<0.05$).",
          label="tab:main"))
    # ---- Table: ablation
    a = None if placeholders else load("ablation")
    write("tab_ablation.tex", fmt_table(a, ABL, ["sla_violation", "resp_p95", "carbon_g_per_core_h", "therm_viol_frac",
                                                 "util_cv", "migrations_per_job"], placeholder=a is None,
          ref="RD (full)", first_header="RD variant",
          caption="Ablation of the proposed scheduler.", label="tab:ablation"))
    # ---- Table: topology
    t = None if placeholders else load("topo")
    write("tab_topology.tex", topo_table(t))
    # ---- Table: scalability
    s = None if placeholders else load("scal")
    write("tab_scal.tex", scal_table(s))
    # ---- Table: robustness
    r = None if placeholders else load("robust")
    write("tab_robust.tex", robust_table(r))
    # ---- Table: load sweep (main file with several loads)
    write("tab_load.tex", load_table(None if placeholders else df))
    # ---- Table: fairness run (thermal filter for every baseline); MILP already had it, taken from main
    f = None if placeholders else load("fair")
    if f is not None and df is not None:
        f = pd.concat([f, df[(df.scheduler == "MILP") & np.isclose(df.load, HEADLINE)]], ignore_index=True)
    write("tab_fair.tex", fmt_table(f, SCHEDS, ["sla_violation", "resp_p95", "carbon_g_per_core_h", "therm_viol_frac",
                                               "util_cv", "msgs_max_entity_tick"], placeholder=f is None,
          caption="Fairness run: the thermal-feasibility filter is given to every baseline (load 0.8; MILP and RD already "
                  "use it, so their rows equal Table~\\ref{tab:main}).", label="tab:fair"))
    # ---- Table: search-radius trade-off
    write("tab_radius.tex", radius_table(None if placeholders else load("radius")))


def topo_table(t):
    cols = ["sla_violation", "carbon_g_per_core_h", "util_cv", "msgs_max_entity_tick"]
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Effect of network topology ($N=64$ nodes, 10 seeds).}", "\\label{tab:topology}", "\\footnotesize",
             "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "Topology & Method & " + " & ".join(M[c][0] for c in cols) + " \\\\", "\\midrule"]
    for tp in TOPOS:
        for s_ in ["LeastLoaded", "DiffLB", "RD"]:
            cells = []
            for c in cols:
                if t is None:
                    cells.append("--"); continue
                x = t[(t.topology == tp) & (t.scheduler == s_)][c].values
                cells.append("--" if len(x) == 0 else "{:.{d}f}$\\pm${:.{d}f}".format(*_ms(x, M[c][1], 0), d=M[c][2]))
            tname = {"ring": "Ring", "grid": "Grid", "geo_knn": "Geo-kNN", "small_world": "Small-world", "scale_free": "Scale-free"}.get(tp, tp)
            lines.append(f"{tname if s_ == 'LeastLoaded' else ''} & {s_} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    return "\n".join(lines + ["\\end{tabular}", "\\end{table*}"]) + "\n"


def scal_table(s):
    Ns = [16, 64, 256, 1024]
    sch = ["LeastLoaded", "CarbonGreedy", "MARL-lite", "MILP", "RD"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Scalability: scheduling wall-clock per tick (ms) / messages per tick at the busiest entity, vs.\\ number of nodes $N$ (horizon 4\\,h, 5 seeds). The simulator executes the decisions of all $N$ RD nodes sequentially, so the per-node row is the time one node spends. MILP is not run above $N=64$.}",
             "\\label{tab:scal}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{l" + "c" * len(Ns) + "}", "\\toprule", "Method & " + " & ".join(f"$N={n}$" for n in Ns) + " \\\\",
             "\\midrule"]
    for m in sch:
        cells = []
        for n in Ns:
            if s is None:
                cells.append("--/--"); continue
            x = s[(s.scheduler == m) & (s.n_nodes == n)]
            cells.append("n/a" if len(x) == 0 else f"{x.sched_ms_per_tick.mean():.1f}/{x.msgs_max_entity_tick.mean():.0f}")
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
        if m == "RD" and s is not None:    # the simulator runs all N nodes' decisions one after another: per node it is 1/N
            per = [s[(s.scheduler == m) & (s.n_nodes == n)].sched_ms_per_tick.mean() / n for n in Ns]
            lines.append("RD, per node & " + " & ".join(f"{v:.2f}/--" for v in per) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n"


def robust_table(r):
    cols = ["sla_violation", "carbon_g_per_core_h", "therm_viol_frac"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Robustness of RD to stale neighbor information (delay in ticks) and to relative noise on the observed carbon intensity (load 0.8, 10 seeds).}",
             "\\label{tab:robust}", "\\footnotesize", "\\begin{tabular}{llccc}", "\\toprule",
             "Perturbation & Value & SLA viol. (\\%) & Carbon (g/core-h) & Therm. (\\%) \\\\", "\\midrule"]
    grid = [("Delay (ticks)", "comm_delay", [0, 1, 2, 5], "RD"), ("Carbon noise", "obs_noise", [0.0, 0.1, 0.3, 0.5], "RD")]
    for label, key, vals, sched in grid:
        for v in vals:
            cells = []
            for c in cols:
                if r is None:
                    cells.append("--"); continue
                x = r[(r.param == key) & (np.isclose(r.value.astype(float), v)) & (r.scheduler.str.startswith("RD"))][c].values
                cells.append("--" if len(x) == 0 else "{:.{d}f}$\\pm${:.{d}f}".format(*_ms(x, M[c][1], 0), d=M[c][2]))
            lines.append(f"{label if v == vals[0] else ''} & {v:g} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    return "\n".join(lines + ["\\end{tabular}", "\\end{table}"]) + "\n"


def radius_table(r):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Search-radius cap $h_{\\max}$ for waiting jobs ($N=256$, horizon 4\\,h, 3 seeds): SLA violations vs.\\ "
             "messages at the busiest entity. LeastLoaded (centralized) for reference.}", "\\label{tab:radius}", "\\footnotesize",
             "\\begin{tabular}{lccc}", "\\toprule", "Setting & SLA viol. (\\%) & Carbon (g/core-h) & Max msgs/tick \\\\", "\\midrule"]
    rows = [(f"RD, $h_{{\\max}}={h}$" if h < 99 else "RD, unbounded", f"RD[h_max={h}]") for h in (1, 2, 3, 4, 6, 8, 99)]
    rows.append(("LeastLoaded", "LeastLoaded"))
    for label, key in rows:
        if r is None:
            lines.append(f"{label} & -- & -- & -- \\\\"); continue
        x = r[r.scheduler == key]
        lines.append(f"{label} & {100 * x.sla_violation.mean():.2f} & {x.carbon_g_per_core_h.mean():.2f} & {x.msgs_max_entity_tick.mean():.0f} \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n"


def load_table(df):
    loads = [0.6, 0.8, 0.9]
    sch = ["Local", "LeastLoaded", "CarbonGreedy", "DiffLB", "MARL-lite", "MILP", "RD"]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{SLA violations (\\%) / carbon (g/core-h) under increasing offered load.}", "\\label{tab:load}",
             "\\footnotesize", "\\begin{tabular}{l" + "c" * len(loads) + "}", "\\toprule",
             "Method & " + " & ".join(f"load {l}" for l in loads) + " \\\\", "\\midrule"]
    for m in sch:
        cells = []
        for l in loads:
            if df is None:
                cells.append("--/--"); continue
            x = df[(df.scheduler == m) & np.isclose(df.load, l)]
            cells.append("--/--" if len(x) == 0 else f"{100 * x.sla_violation.mean():.2f}/{x.carbon_g_per_core_h.mean():.2f}")
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--placeholders", action="store_true")
    a = ap.parse_args()
    main(a.placeholders)
