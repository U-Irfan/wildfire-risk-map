@echo off
REM ======================================================================
REM  Job B: Earth Engine pulls (resumable).  Double-click, or run
REM      run_extra.bat --patches      to add the stage 4 patch pull.
REM  Put next to this file: samples_all.csv, samples_xover.csv,
REM  samples_mapmonth.csv and any new_samples_*.csv you were given.
REM  Everything printed is also written to run_extra_log.txt.
REM  If it stops for any reason, just run it again: it carries on.
REM ======================================================================
setlocal
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PATCHES=
set PFLAG=
if /i "%~1"=="--patches" set PATCHES=1
if /i "%~1"=="--patches" set PFLAG=--patches

set PY=python
where python >nul 2>nul
if errorlevel 1 set PY=py -3

%PY% -c "import ee, numpy" >nul 2>nul
if errorlevel 1 (
  echo Installing earthengine-api and numpy ...
  %PY% -m pip install earthengine-api numpy
)

echo.
echo ===== Stage 1: check (about 1-3 minutes) =====
%PY% -u pull_extra.py check %PFLAG%
if errorlevel 1 (
  echo.
  echo CHECK FAILED - nothing was started. See the messages above.
  echo If it mentions authenticate, run:  earthengine authenticate
  echo then double-click run_extra.bat again.
  pause
  exit /b 1
)

if not defined PATCHES goto stage2
echo.
echo The patch pull (stage 4) estimate is printed above (TOTAL line and
echo the "patch" lines). It runs after stages 2 and 3.
choice /C YN /T 600 /D N /M "Run the patch pull too"
if errorlevel 2 set PATCHES=

:stage2
echo.
echo ===== Stage 2: history60 + clim for samples_all / xover / mapmonth =====
%PY% -u pull_extra.py stage2
set RC2=%ERRORLEVEL%

echo.
echo ===== Stage 3: history60 + static + clim for new_samples_*.csv =====
%PY% -u pull_extra.py stage3
set RC3=%ERRORLEVEL%

set RC4=skipped
if not defined PATCHES goto done
echo.
echo ===== Stage 4: 15x15 km patches for new_samples_*.csv =====
%PY% -u pull_extra.py stage4 --yes
set RC4=%ERRORLEVEL%

:done
echo.
echo ======================================================================
echo  Finished. Exit codes: stage2=%RC2% stage3=%RC3% stage4=%RC4%
echo  (0 = complete, 1 = some samples still missing - run again,
echo   2 = stopped by errors - run again later, 3 = not allowed by guard)
echo  Upload every extra_stage*.zip file and run_extra_log.txt
echo ======================================================================
pause
