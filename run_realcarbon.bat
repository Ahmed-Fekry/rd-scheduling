@echo off
REM ============================================================================
REM  Main comparison (and fairness run) with REAL hourly carbon intensity
REM  (13 grid zones, 2021, see data\README.md).  Writes results\realcarbon.csv,
REM  then rebuilds the tables and figures.  Expect a few hours.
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
