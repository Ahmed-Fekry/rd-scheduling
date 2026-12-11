@echo off
REM ============================================================================
REM  Runs every experiment of the paper with the full settings (configs\default.yaml),
REM  then builds the LaTeX tables and the figures.  Expect several hours.
REM  Keep the laptop plugged in and stop it from sleeping.  Do not close this window.
REM ============================================================================
cd /d "%~dp0"
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
if not exist logs mkdir logs
if exist results\main.csv (
  echo results\main.csv already exists. Results are APPENDED, so old and new runs would mix.
  echo Move the results folder somewhere else first, then run this again.
  pause
  exit /b 1
)

echo === checking Python packages
"%PY%" -c "import numpy, scipy, pandas, networkx, matplotlib, yaml, pytest" || "%PY%" -m pip install numpy scipy pandas networkx matplotlib pyyaml pytest
if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )

echo === running tests
"%PY%" -m pytest -q tests -p no:cacheprovider > logs\tests.log 2>&1
if errorlevel 1 ( echo Tests FAILED - see logs\tests.log & pause & exit /b 1 )
echo tests passed

for %%E in (turing main fair ablation sens radius robust topo scal) do (
  echo === %%E
  "%PY%" experiments\run_experiment.py %%E --jobs 8 > logs\%%E.log 2>&1
  if errorlevel 1 ( echo %%E FAILED - see logs\%%E.log ) else ( echo %%E done )
)

echo === building tables and figures
"%PY%" experiments\make_tables.py > logs\tables.log 2>&1
"%PY%" experiments\make_figures.py > logs\figures.log 2>&1
echo ALL DONE %DATE% %TIME%
pause
