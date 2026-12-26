@echo off
REM ============================================================================
REM  ALL experiments of the paper on real data, with RD without migration.
REM  Results go to results_real\  (the old results\ and paper\ are not touched).
REM  Expect about 10-15 hours. Every finished run is saved at once: if it stops,
REM  run this file again and it continues. Keep the laptop plugged in and open.
REM ============================================================================
cd /d "%~dp0"
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
if not exist logs mkdir logs
if exist results_real\all.csv (
  echo Already finished: results_real\all.csv exists.
  pause
  exit /b 0
)
echo === started %DATE% %TIME%   progress is in logs\real.log
"%PY%" experiments\run_real.py --jobs 8 >> logs\real.log 2>&1
if errorlevel 1 ( echo STOPPED - run this file again to continue. Details: logs\real.log & pause & exit /b 1 )
echo ALL DONE %DATE% %TIME%
pause
