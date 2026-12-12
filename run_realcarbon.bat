@echo off
REM ============================================================================
REM  Main comparison (and fairness run) on REAL data: hourly carbon intensity of
REM  13 grid zones (2021), power/thermal constants fitted from M100 ExaData, and
REM  three workloads: synthetic, Alibaba 2018 and Google Borg 2019 jobs.
REM  Writes results\realcarbon.csv, then rebuilds the tables and figures.
REM  Expect about 6-10 hours.
REM  Keep the laptop plugged in and stop it from sleeping.  Do not close this window.
REM ============================================================================
cd /d "%~dp0"
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
if not exist logs mkdir logs
if exist results\realcarbon.csv (
  echo results\realcarbon.csv already exists. Results are APPENDED, so old and new runs would mix.
  echo Move that file somewhere else first, then run this again.
  pause
  exit /b 1
)
echo === realcarbon (started %DATE% %TIME%)
"%PY%" experiments\run_experiment.py realcarbon --jobs 8 > logs\realcarbon.log 2>&1
if errorlevel 1 ( echo realcarbon FAILED - see logs\realcarbon.log & pause & exit /b 1 )
echo === building tables and figures
"%PY%" experiments\make_tables.py > logs\tables.log 2>&1
"%PY%" experiments\make_figures.py > logs\figures.log 2>&1
echo ALL DONE %DATE% %TIME%
pause
