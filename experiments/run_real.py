#!/usr/bin/env python
"""All experiments of the paper on real data, in one resumable run (start it with run_real.bat).

Carbon intensity: 13 real grid zones, 2021.  Power/thermal constants: fitted from M100.  Jobs: Alibaba 2018 and Google
Borg 2019; the size experiments (scalability, search radius) use generated jobs because the traces are too small for
hundreds of sites.  The method is RD without live migration; RD with migration is part of the ablation.

Every finished run is saved at once in results_real/partial.jsonl; starting again continues.  results_real/all.csv is
written when everything is done.  Main-comparison runs of 25 Dec 2026 (results/realcarbon_partial.jsonl) are reused for
the methods whose code did not change (everything except RD and MARL-lite).
"""
import argparse, json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Scenario, run_one, append_rows

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "results_real")
REAL = ["alibaba2018", "borg2019"]
THERMAL_BUILTIN = ("MILP", "RD")
ABLATION = {
    "RD + migration": dict(migration=True),
    "RD + migration, theta_mig=0.16": dict(migration=True, theta_mig=0.16),
    "w/o inhibitor": dict(use_inhib=False),
    "w/o carbon signal": dict(rd=dict(w_c=0.0)),
    "w/o diffusion": dict(use_diffusion=False),
    "w/o self-enhancement": dict(use_self=False),
    "w/o locality": dict(use_locality=False),
    "w/o SLA filter": dict(sla_aware=False),
    "w/o thermal filter": dict(thermal_aware=False),
    "w/o transfer cost": dict(eta_cost=0.0, theta_disp=0.0),
    "Turing preset": dict(rd=dict(preset="turing")),
}
SENS = {"rd.Du": [0.01, 0.1, 0.2], "rd.Dv": [0.1, 0.3, 1.0], "rd.rho_u": [0.8, 3.2], "rd.w_c": [0.2, 0.8],
        "rd.substeps": [2, 4], "hops": [2, 3]}                      # the default values are the main runs


def plain(o):
    return o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))


def key(t):
    return json.dumps(t, sort_keys=True, default=plain)


def read_jsonl(path):
    d = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line); d[r["key"]] = r["row"]
                except (ValueError, KeyError, TypeError):           # line cut off by a power loss
                    continue
    return d


def build_tasks(cfg):
    """List of (scenario, scheduler, seed, kwargs, tags), most important experiments first."""
    c = cfg["realcarbon"]
    base = dict(cfg["scenario"], carbon_csv=c["carbon_csv"], carbon_regions=c["zones"], carbon_day0=c["day0"],
                carbon_day_step=c["day_step"], env=c["env"])
    W = {w: dict(base, **x) for w, x in c["workloads"].items()}
    seeds, half, S = cfg["seeds"], cfg["seeds"][:5], cfg["schedulers"]
    T = []

    def add(exp, w, sched, sds, over=None, kw=None, variant="", param="", value=""):
        for s in sds:
            T.append((dict(W[w], **(over or {})), sched, s, kw or {},
                      dict(exp=exp, workload=w, variant=variant or sched, param=param, value=value)))
    for w in W:                                                     # 1. main comparison + fairness
        for s in S:
            add("main", w, s, seeds)
        for s in S:
            if s not in THERMAL_BUILTIN:
                add("fair", w, s, seeds, kw={"thermal_all": True})
    for w in REAL:                                                  # 2. migration before/after and ablation
        for name, kw in ABLATION.items():
            add("ablation", w, "RD", seeds, kw=kw, variant=name)
    for x in (0.0, 0.1, 0.3, 3.0):                                  # 3. input-data volume (generated, so it is swept)
        for w in REAL:
            for s in ("CarbonGreedy", "DiffLB", "MARL-lite", "RD"):
                add("datasize", w, s, seeds, over=dict(data_scale=x), param="data_scale", value=x)
    for ld in (0.6, 0.9, 1.0):                                      # 4. offered load
        for w in REAL:
            for s in (S if ld < 1.0 else ("LeastLoaded", "CarbonGreedy", "RD")):
                add("load", w, s, seeds, over=dict(load=ld), param="load", value=ld)
    for w in REAL:                                                  # 5. robustness
        for d in (1, 2, 5):
            add("robust", w, "RD", seeds, kw=dict(comm_delay=d), param="comm_delay", value=d)
        for nz in (0.1, 0.3, 0.5):
            for s in ("CarbonGreedy", "RD"):
                add("robust", w, s, seeds, over=dict(sim={"obs_noise": nz}), param="obs_noise", value=nz)
    for w in REAL:                                                  # 6. parameter sensitivity
        for p, vals in SENS.items():
            for v in vals:
                add("sens", w, "RD", half, kw={"rd": {p[3:]: v}} if p.startswith("rd.") else {p: v}, param=p, value=v)
    for tp in cfg["topo"]["topologies"]:                            # 7. network shape
        for s in cfg["topo"]["schedulers"]:
            add("topo", "alibaba2018", s, seeds, over=dict(topology=tp, n_nodes=cfg["topo"]["n_nodes"]), param="topology", value=tp)
    r = cfg["radius"]                                               # 8. search radius
    ov = dict(n_nodes=r["n_nodes"], horizon=r["horizon"])
    for hm in r["h_max"]:
        add("radius", "synthetic", "RD", seeds[:r["n_seeds"]], over=ov, kw=dict(h_max=hm), param="h_max", value=hm)
    add("radius", "synthetic", "LeastLoaded", seeds[:r["n_seeds"]], over=ov, param="h_max", value=-1)
    q = cfg["scal"]                                                 # 9. scalability
    for n in q["nodes"]:
        for s in q["schedulers"]:
            if s != "MILP" or n <= q["milp_max_nodes"]:
                add("scal", "synthetic", s, half, over=dict(n_nodes=n, horizon=q["horizon"]), param="n_nodes", value=n)
    return T


def old_key(t):
    """Key that this run had in results/realcarbon_partial.jsonl, or None if it cannot be reused."""
    sc, s, seed, kw, tag = t
    if tag["exp"] in ("main", "fair") and s not in ("RD", "MARL-lite"):
        return key((sc, s, seed, kw, {"exp": {"main": "realcarbon", "fair": "realcarbon_fair"}[tag["exp"]], "workload": tag["workload"]}))
    if tag["variant"] == "RD + migration":                          # this was the default RD of that run
        return key((sc, "RD", seed, {}, {"exp": "realcarbon", "workload": tag["workload"]}))


def work(t):
    sc, s, seed, kw, tag = t
    t0 = time.time()
    m = run_one(Scenario(**sc), s, seed, kw)
    return dict(m, **tag, wall_s=time.time() - t0)


def series(a):
    """Seed-0 time series and network snapshots for the figures."""
    sc, s, w = a
    m, sim, _ = run_one(Scenario(**sc), s, 0, keep_sim=True)
    snaps = sim.snaps if s == "RD" else None
    return w, s, dict(sim.series), snaps, (sim.topo.coords, sim.topo.W) if s == "RD" else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="10-tick runs, 1 seed, separate output folder")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
    out = OUT + "_test" if a.test else OUT
    os.makedirs(out, exist_ok=True)
    tasks = build_tasks(cfg)
    if a.test:
        tasks = [(dict(t[0], horizon=10, n_nodes=min(t[0]["n_nodes"], 64)),) + tuple(t[1:]) for t in tasks if t[2] == 0]
    if os.name == "nt":                                             # keep Windows awake while this runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    part = os.path.join(out, "partial.jsonl")
    done, old = read_jsonl(part), read_jsonl(os.path.join(ROOT, "results", "realcarbon_partial.jsonl"))
    keys = [key(t) for t in tasks]
    assert len(set(keys)) == len(keys), "duplicate runs"
    failed, t0 = 0, time.time()
    with open(part, "a", encoding="utf-8") as f, ProcessPoolExecutor(a.jobs) as ex:
        def save(k, row):
            line = json.dumps({"key": k, "row": row}, default=plain)
            f.write(line + "\n"); f.flush(); os.fsync(f.fileno()); done[k] = json.loads(line)["row"]
        f.write("\n")
        reused = 0
        for k, t in zip(keys, tasks):
            o = old_key(t)
            if k not in done and o in old:
                row = {x: y for x, y in old[o].items() if x not in ("exp", "workload")}
                save(k, dict(row, **t[4])); reused += 1
        todo = [i for i, k in enumerate(keys) if k not in done]
        n0 = len(tasks) - len(todo)
        print(f"[real] {n0}/{len(tasks)} already done ({reused} taken from the 25 Dec run), {len(todo)} to run", flush=True)
        fu = {ex.submit(work, tasks[i]): i for i in todo}
        for n, x in enumerate(as_completed(fu), 1):
            t = tasks[fu[x]]; tag = f"{t[4]['exp']} {t[4]['workload']} {t[4]['variant']} {t[4]['param']}={t[4]['value']} seed={t[2]}"
            try:
                save(keys[fu[x]], x.result())
            except Exception as e:
                failed += 1; print(f"[real] FAILED {tag}: {e!r}", flush=True); continue
            print(f"[real] {n0 + n}/{len(tasks)} {tag}  ({(time.time() - t0) / 3600:.1f} h)", flush=True)
        if failed:
            sys.exit(f"[real] {failed} runs failed; finished runs are saved, start again to retry the rest")
        pk = os.path.join(out, "series.pkl")
        if not os.path.exists(pk):
            print("[real] time series for the figures", flush=True)
            js = [(t[0], t[1], t[4]["workload"]) for t in tasks if t[4]["exp"] == "main" and t[2] == 0 and t[4]["workload"] in REAL]
            res = list(ex.map(series, js))
            with open(pk + ".tmp", "wb") as g:
                pickle.dump(res, g)
            os.replace(pk + ".tmp", pk)
    csv = os.path.join(out, "all.csv")
    if os.path.exists(csv):
        os.replace(csv, csv + ".old")
    append_rows(csv, [done[k] for k in keys])
    print("[real] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
