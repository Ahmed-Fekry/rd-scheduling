#!/usr/bin/env python
"""Run the experiments of the paper.  Results are appended to results/<exp>.csv (delete a file to redo it).

    python experiments/run_experiment.py main     --config configs/default.yaml --jobs 4
    python experiments/run_experiment.py all      --quick
    python experiments/run_experiment.py scal | topo | ablation | sens | robust | turing | main
"""
from __future__ import annotations
import argparse, os, sys, copy, json, pickle, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from common import Scenario, run_one, append_rows, build_world
from rdsched.rd_model import RDParams, RDModel, turing_report
from rdsched.schedulers import ALL

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def _task(args):
    sc_dict, sched, seed, kw, extra = args
    t0 = time.time()
    m = run_one(Scenario(**sc_dict), sched, seed, kw)
    m.update(extra); m["wall_s"] = time.time() - t0
    return m


def _run_all(tasks, jobs, out):
    rows = []
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            for k, m in enumerate(ex.map(_task, tasks)):
                rows.append(m); print(f"[{out}] {k + 1}/{len(tasks)} {m['scheduler']} seed={m['seed']}", flush=True)
    else:
        for k, t in enumerate(tasks):
            rows.append(_task(t)); print(f"[{out}] {k + 1}/{len(tasks)} {rows[-1]['scheduler']} seed={rows[-1]['seed']}", flush=True)
    append_rows(os.path.join(RES, out + ".csv"), rows)


def _run_all_resumable(tasks, jobs, out):
    """Like _run_all, but every finished run is written to results/<out>_partial.jsonl at once.  Starting the same
    experiment again skips the runs already there.  results/<out>.csv is written only when all runs are done, in the
    same order as _run_all.  Runs are matched on their full settings, so a changed config is never mixed in."""
    plain = lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))
    key = lambda t: json.dumps(t, sort_keys=True, default=plain)
    part = os.path.join(RES, out + "_partial.jsonl")
    os.makedirs(RES, exist_ok=True)
    done = {}
    if os.path.exists(part):
        with open(part, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line); done[r["key"]] = r["row"]
                except (ValueError, KeyError, TypeError):      # line cut off by a power loss: run it again
                    continue
    keys = [key(t) for t in tasks]
    todo = [i for i, k in enumerate(keys) if k not in done]
    n0, failed = len(tasks) - len(todo), 0
    print(f"[{out}] {n0}/{len(tasks)} already done, {len(todo)} to run", flush=True)
    with open(part, "a", encoding="utf-8") as f, ProcessPoolExecutor(jobs) as ex:
        f.write("\n")                                          # never continue a cut-off line
        futs = {ex.submit(_task, tasks[i]): i for i in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]; tag = f"{tasks[i][1]} seed={tasks[i][2]} {tasks[i][4]}"
            try:
                row = fut.result()
            except Exception as e:
                failed += 1; print(f"[{out}] FAILED {tag}: {e!r}", flush=True); continue
            line = json.dumps({"key": keys[i], "row": row}, default=plain)
            f.write(line + "\n"); f.flush(); os.fsync(f.fileno())
            done[keys[i]] = json.loads(line)["row"]
            print(f"[{out}] {n0 + n}/{len(tasks)} {tag}", flush=True)
    if failed:
        sys.exit(f"[{out}] {failed} runs failed; finished runs are saved, start again to retry the rest")
    append_rows(os.path.join(RES, out + ".csv"), [done[k] for k in keys])


def _sc(cfg, **over):
    d = dict(cfg["scenario"]); d.update(over); return d


# ------------------------------------------------------------------------------ experiments
def exp_main(cfg, jobs):
    tasks = []
    for load in sorted(set([cfg["scenario"]["load"]] + cfg.get("main", {}).get("loads", []))):
        for s in cfg["schedulers"]:
            for seed in cfg["seeds"]:
                tasks.append((_sc(cfg, load=load), s, seed, {}, {"exp": "main"}))
    _run_all(tasks, jobs, "main")
    if not cfg.get("main", {}).get("series", True):
        return
    # time series / snapshots of seed 0 for convergence + pattern figures
    series, snaps = {}, {}
    for s in cfg["schedulers"]:
        if s == "MILP" and cfg["scenario"]["n_nodes"] > 64:
            continue
        m, sim, sched = run_one(Scenario(**_sc(cfg)), s, cfg["seeds"][0], keep_sim=True)
        series[s] = {k: np.array(v) for k, v in sim.series.items()}
        if s == "RD":
            snaps = dict(snaps=sim.snaps, coords=sim.topo.coords, edges=sim.topo.edges)
    with open(os.path.join(RES, "series.pkl"), "wb") as f:
        pickle.dump(dict(series=series, **snaps), f)


def exp_fair(cfg, jobs):
    """Fairness run: the main comparison at the headline load, with the thermal filter given to every baseline.
    RD and MILP already use it, so only RD is repeated here (as the reference for the significance test);
    MILP's numbers are the same as in main.csv."""
    tasks = []
    for s in [x for x in cfg["schedulers"] if x != "MILP"]:
        for seed in cfg["seeds"]:
            kw = {} if s == "RD" else {"thermal_all": True}
            tasks.append((_sc(cfg), s, seed, kw, {"exp": "fair"}))
    _run_all(tasks, jobs, "fair")


def exp_scal(cfg, jobs):
    c = cfg["scal"]; tasks = []
    for topo in c["topologies"]:
        for n in c["nodes"]:
            for s in c["schedulers"]:
                if s == "MILP" and n > c["milp_max_nodes"]:
                    continue
                for seed in cfg["seeds"][:max(3, len(cfg["seeds"]) // 2)]:
                    tasks.append((_sc(cfg, n_nodes=n, topology=topo, horizon=c["horizon"]), s, seed, {}, {"exp": "scal"}))
    _run_all(tasks, jobs, "scal")


def exp_topo(cfg, jobs):
    c = cfg["topo"]; tasks = []
    for topo in c["topologies"]:
        for s in c["schedulers"]:
            for seed in cfg["seeds"]:
                tasks.append((_sc(cfg, n_nodes=c["n_nodes"], topology=topo), s, seed, {}, {"exp": "topo"}))
    _run_all(tasks, jobs, "topo")


def exp_ablation(cfg, jobs):
    tasks = []
    for name, kw in cfg["ablation"].items():
        for seed in cfg["seeds"]:
            tasks.append((_sc(cfg), "RD", seed, dict(copy.deepcopy(kw), name=name), {"exp": "ablation"}))
    _run_all(tasks, jobs, "ablation")


def exp_sens(cfg, jobs):
    tasks = []
    for key, vals in cfg["sens"].items():
        for v in vals:
            kw = {"rd": {key[3:]: v}} if key.startswith("rd.") else {key: v}
            for seed in cfg["seeds"][:max(3, len(cfg["seeds"]) // 2)]:
                tasks.append((_sc(cfg), "RD", seed, dict(kw, name=f"RD[{key}={v}]"), {"exp": "sens", "param": key, "value": v}))
    _run_all(tasks, jobs, "sens")


def exp_robust(cfg, jobs):
    c = cfg["robust"]; tasks = []
    for d in c["comm_delay"]:
        for seed in cfg["seeds"]:
            tasks.append((_sc(cfg), "RD", seed, dict(comm_delay=d, name=f"RD[delay={d}]"), {"exp": "robust", "param": "comm_delay", "value": d}))
    for nz in c["obs_noise"]:
        for s in c.get("noise_schedulers", ["CarbonGreedy", "MILP", "RD"]):
            for seed in cfg["seeds"]:
                if s == "MILP" and cfg["scenario"]["n_nodes"] > 64:
                    continue
                tasks.append((_sc(cfg, sim={"obs_noise": nz}), s, seed, {}, {"exp": "robust", "param": "obs_noise", "value": nz}))
    for ld in c["loads"]:
        for s in ["LeastLoaded", "CarbonGreedy", "RD"]:
            for seed in cfg["seeds"]:
                tasks.append((_sc(cfg, load=ld), s, seed, {}, {"exp": "robust", "param": "load", "value": ld}))
    _run_all(tasks, jobs, "robust")


def exp_turing(cfg, jobs):
    """Linear-stability (graph Turing) analysis for default and Turing-preset parameters."""
    topo = build_world(Scenario(**_sc(cfg)), 0)[0]
    lam = topo.laplacian_spectrum()
    out = dict(lam=lam)
    for name, p in [("default", RDParams()), ("turing", RDParams.turing())]:
        out[name] = []
        for s in (0.3, 0.45, 0.6, 0.75, 0.9):
            for r in turing_report(p, lam, s=s, loc=0.3, sigma=0.4):
                out[name].append(dict(s=s, u=r["u"], v=r["v"], stable0=r["stable_without_diffusion"],
                                      turing=r["turing_unstable"], band=r["band"], growth=r["max_growth"],
                                      dispersion=r["dispersion"]))
        out[name + "_stable_dt"] = RDModel(topo.L, p).stable_dt()
    with open(os.path.join(RES, "turing.pkl"), "wb") as f:
        pickle.dump(out, f)
    for name in ("default", "turing"):
        print(name, "Turing-unstable homogeneous states:", sum(r["turing"] for r in out[name]), "/", len(out[name]))


def exp_radius(cfg, jobs):
    """Search-radius trade-off: SLA vs. per-node messages as the escalation cap h_max grows."""
    c = cfg["radius"]; tasks = []
    for seed in cfg["seeds"][:c.get("n_seeds", 3)]:
        sc = _sc(cfg, n_nodes=c["n_nodes"], horizon=c["horizon"])
        for hm in c["h_max"]:
            tasks.append((sc, "RD", seed, dict(h_max=hm, name=f"RD[h_max={hm}]"), {"exp": "radius", "param": "h_max", "value": hm}))
        tasks.append((sc, "LeastLoaded", seed, {}, {"exp": "radius", "param": "h_max", "value": -1}))
    _run_all(tasks, jobs, "radius")


def exp_realcarbon(cfg, jobs):
    """Main comparison at the headline load with real hourly carbon intensity (13 grid zones, 2021) instead of the
    synthetic profiles; each seed uses a different real day.  Repeated for every workload listed under
    realcarbon.workloads (synthetic jobs and real traces), with the fairness variant (thermal filter for every
    baseline) on the same inputs.  Workloads whose files are missing are skipped with a message."""
    c = cfg["realcarbon"]
    base = dict(carbon_csv=c["carbon_csv"], carbon_regions=c["zones"], carbon_day0=c["day0"],
                carbon_day_step=c["day_step"])
    if c.get("env"):
        base["env"] = c["env"]
    tasks = []
    for wname, w in c.get("workloads", {"synthetic": {}}).items():
        w = dict(w)
        probe = w.get("trace_path", "")
        if probe:
            p = probe.format(day=w.get("trace_day0", 1)) if "{day}" in probe else probe
            if not os.path.exists(os.path.join(os.path.dirname(__file__), "..", p)):
                print(f"[realcarbon] skipping workload {wname}: {p} not found", flush=True)
                continue
        sc = _sc(cfg, **base, **w)
        for s in cfg["schedulers"]:
            for seed in cfg["seeds"]:
                tasks.append((sc, s, seed, {}, {"exp": "realcarbon", "workload": wname}))
        for s in [x for x in cfg["schedulers"] if x not in ("MILP", "RD")]:
            for seed in cfg["seeds"]:
                tasks.append((sc, s, seed, {"thermal_all": True}, {"exp": "realcarbon_fair", "workload": wname}))
    _run_all_resumable(tasks, jobs, "realcarbon")


EXPS = dict(realcarbon=exp_realcarbon, radius=exp_radius, fair=exp_fair, main=exp_main, scal=exp_scal, topo=exp_topo, ablation=exp_ablation, sens=exp_sens,
            robust=exp_robust, turing=exp_turing)


def quick(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["seeds"] = [0, 1]; cfg["scenario"].update(n_nodes=16, horizon=240)
    cfg["scal"].update(nodes=[16, 32], horizon=120, milp_max_nodes=16)
    cfg["topo"].update(n_nodes=16); cfg["main"]["loads"] = []
    cfg["sens"] = {k: v[:2] for k, v in list(cfg["sens"].items())[:3]}
    cfg["robust"].update(comm_delay=[0, 2], obs_noise=[0.0, 0.3], loads=[0.8])
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS) + ["all"])
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml"))
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--quick", action="store_true", help="tiny smoke configuration (minutes)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.quick:
        cfg = quick(cfg)
    os.makedirs(RES, exist_ok=True)
    for e in (list(EXPS) if a.exp == "all" else [a.exp]):
        print("=== experiment", e); EXPS[e](cfg, a.jobs)
