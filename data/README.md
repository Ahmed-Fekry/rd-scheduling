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
