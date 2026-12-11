# Graph-Based Reaction–Diffusion Scheduling

Code for the paper *Graph-Based Reaction–Diffusion Scheduling for Decentralized, Carbon-Aware and SLA-Constrained Workload Orchestration in Geo-Distributed Cloud Datacenters* (A. Fikry, K. K. Elfeky, M. M. Ali, M. M. Elsayed, E-JUST).

Each datacenter site holds two fields, a workload activator and a carbon–thermal inhibitor, which diffuse over the graph Laplacian of the network. A decision layer turns the fields into job placements and migrations under CPU, memory, thermal, latency and deadline constraints. The repository contains the simulator, the proposed scheduler, seven baselines, every experiment in the paper, and the raw results behind its tables and figures.

## Layout

```
rdsched/        the library
  graph.py        topologies, edge weights, Laplacian
  rd_model.py     activator/inhibitor dynamics and the graph Turing analysis
  environment.py  power, thermal and carbon-intensity models
  traces.py       synthetic workload generator, plus loaders for Borg 2019 and generic job traces
  simulator.py    discrete-time simulator (1 tick = 60 s)
  schedulers/     RD (proposed), Local, RoundRobin, LeastLoaded, CarbonGreedy, DiffLB, MARL-lite, MILP
experiments/    run_experiment.py (all experiments), make_tables.py, make_figures.py, common.py
configs/        default.yaml, every setting used in the paper
results/        raw results of the paper runs (CSV and pickle)
paper/          LaTeX source, generated tables and figures
tools/          M100 power/thermal calibration script, Borg 2019 export query
tests/          pytest checks
```

## Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt
pytest -q tests
```

## Rebuild the tables and figures from the included results

This takes a few seconds and needs no simulation.

```bash
python experiments/make_tables.py     # writes paper/tables/*.tex
python experiments/make_figures.py    # writes paper/figures/*.pdf
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Rerun the experiments

Results are appended to `results/*.csv`, so move the `results` folder away before a fresh run.

```bash
python experiments/run_experiment.py all --quick              # small smoke run, a few minutes
python experiments/run_experiment.py main --jobs 8            # one experiment
python experiments/run_experiment.py all --jobs 8             # everything
```

The experiment names are `turing`, `main`, `fair`, `ablation`, `sens`, `radius`, `robust`, `topo` and `scal`. On Windows, `run_paper.bat` runs the tests and all experiments in the order used for the paper, then rebuilds the tables and figures. The full set takes many hours on an 8-core laptop; most of the time goes to the MILP baseline.

## Notes

- All workload, carbon-intensity and ambient-temperature inputs in the paper are synthetic, generated from the seed. Power and thermal constants are defaults, not calibrated values. The trace loaders and `tools/calibrate_m100.py` are included but were not used for the paper results.
- Seeds 0 to 9 control topology, environment, workload and the MARL initialisation.
- "Busiest entity" messages are the maximum, over all nodes and the controller, of messages handled per tick. A centralized scheduler's controller receives one state report per node.
- MILP is solved with SciPy/HiGHS: 1 s time limit and 2% gap per solve, batches of up to 100 jobs, at most 5 batches per tick.
