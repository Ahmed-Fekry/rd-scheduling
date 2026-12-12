# Real carbon-intensity data

`carbon_intensity_2021_hourly.csv` holds hourly life-cycle carbon intensity (gCO2eq/kWh) for 13 grid zones for the
year 2021, in long format (`datetime` in UTC, `zone`, `carbon_intensity`).

Zones: AUS_QLD (Queensland, Australia), BPAT (Bonneville, US Northwest), CISO (California ISO), DE (Germany),
ERCO (ERCOT, Texas), ES (Spain), FPL (Florida Power & Light), ISNE (ISO New England), NL (Netherlands),
NYISO (New York ISO), PJM (PJM, US Mid-Atlantic), PL (Poland), SE (Sweden).

Source: the `data/<zone>/<zone>_lifecycle_emissions.csv` files of the CarbonCast repository
(https://github.com/carbonfirst/CarbonCast, Apache License 2.0), which compute carbon intensity from the hourly
generation mix published by EIA (US), ENTSO-E (Europe) and AEMO (Australia). We kept the `carbon_intensity` column for
2021 and converted the timestamps to one format. Reference: D. Maji, P. Shenoy and R. K. Sitaraman, "CarbonCast:
Multi-day forecasting of grid carbon intensity", ACM BuildSys 2022.

Used by `python experiments/run_experiment.py realcarbon` (settings in the `realcarbon` block of
`configs/default.yaml`).

# Real job traces

`alibaba2018/day<d>.csv.gz` (d = 0..8): jobs from the Alibaba cluster-trace-v2018 `batch_task` table
(https://github.com/alibaba/clusterdata, about 4,000 machines over 8 days), converted with
`tools/prepare_alibaba.py`: terminated tasks only, requested cores = plan_cpu/100 x instance_num split into chunks
of at most 64 cores, memory scaled assuming 384 GB machines, a 10% uniform sample. Columns: submit_s (seconds from
the start of that day), duration_s, cpu, mem. The experiments use days 1-7.

`borg2019/day<d>.csv.gz` (d = 1..7): task instances from Google ClusterData2019, cell a, 5% sample of collections,
exported with `tools/borg2019_export.sql` in BigQuery and converted with `tools/prepare_borg.py`. CPU and memory are
published in normalised units; we scale them to a 64-core / 256 GB largest machine (assumption), and the simulator
then scales job sizes so that the offered load matches the target. Columns: submit_s, duration_s, cpu, mem, sclass.

# Power and thermal calibration

The `env` block of `realcarbon` in `configs/default.yaml` was fitted with `tools/calibrate_m100_ipmi.py` on the
April 2020 IPMI telemetry of M100 ExaData (https://doi.org/10.5281/zenodo.7588815, file 20-04.tar, 879 nodes,
1.5 million node-minutes): idle fraction 0.191, 2.28 W per hardware thread at full load, and a temperature rise
of 11.2 + 98.1 x P[kW] deg C over inlet air (R2 = 0.91), mapped to a site resistance of 34.16 deg C/kW.
The raw tarball (211 MB) is not stored in this repository.
