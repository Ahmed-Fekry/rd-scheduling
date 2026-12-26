# Graph-Based Reaction–Diffusion Scheduling

Code for the paper *Graph-Based Reaction–Diffusion Scheduling for Decentralized, Carbon-Aware and SLA-Constrained Workload Orchestration in Geo-Distributed Cloud Datacenters* (A. Fikry, K. K. Elfeky, M. M. Ali, M. M. AL-sayed, E-JUST).

Each datacenter site holds two fields, a workload activator and a carbon–thermal inhibitor, which diffuse over the graph Laplacian of the network. A decision layer turns the fields into job placements under CPU, memory, thermal, latency and deadline constraints. The repository contains the simulator, the proposed scheduler, seven baselines, every experiment in the paper, and the raw results behind its tables and figures.

## Layout

```
rdsched/        the library
  graph.py        topologies, edge weights, Laplacian
  rd_model.py     activator/inhibitor dynamics and the graph Turing analysis
  environment.py  power, thermal and carbon-intensity models
  traces.py       synthetic workload generator, plus loaders for Borg 2019 and generic job traces
  simulator.py    discrete-time simulator (1 tick = 60 s)
  schedulers/     RD (proposed), Local, RoundRobin, LeastLoaded, CarbonGreedy, DiffLB, MARL-lite, MILP
experiments/    run_real.py, run_nofields.py, run_unseen.py, make_real.py (the paper);
                run_experiment.py, make_tables.py, make_figures.py (first version); common.py
configs/        default.yaml, every setting used in the paper
results_real/   raw results of the paper
results/        raw results of the first version (with live migration): generated inputs,
                and realcarbon.* for its first run on real inputs
data/           prepared carbon-intensity and job-trace inputs, see data/README.md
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

## Tables and figures of the paper

This takes a few seconds and needs no simulation.

```bash
python experiments/make_real.py       # writes paper/tables/*.tex and paper/figures/*.pdf from results_real/
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Rerun the experiments of the paper

```bash
python experiments/run_real.py --jobs 8      # all experiments, about 12 h on an 8-core laptop (or run_real.bat)
python experiments/run_nofields.py 4         # same decision layer without the reaction-diffusion fields
python experiments/run_unseen.py 4           # other days and networks, with and without migration
```

## First version

`run_experiment.py` with `make_tables.py` and `make_figures.py` belongs to the first version of the study, on generated inputs and with live migration. Its results are in `results/`. `make_tables.py` and `make_figures.py` overwrite the files in `paper/`, so run `make_real.py` afterwards to get the paper's tables and figures back.

## Notes

- Carbon intensity (CarbonCast, 13 grid zones, 2021), job traces (Alibaba 2018, Google Borg 2019) and power and thermal constants (M100 telemetry) come from real data. Job origins, input-data sizes and locations, and the network are generated from the seed.
- RD runs without live migration by default; `migration=True` switches it on.
- Known issue: with an initial neighborhood of more than one hop, the extra neighbor states are not counted as messages.
- Seeds 0 to 9 control topology, environment, workload and the MARL initialisation.
- "Busiest entity" messages are the maximum, over all nodes and the controller, of messages handled per tick. A centralized scheduler's controller receives one state report per node.
- MILP is solved with SciPy/HiGHS: 1 s time limit and 2% gap per solve, batches of up to 100 jobs, at most 5 batches per tick.
