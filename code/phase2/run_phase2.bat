@echo off
REM ======================================================================
REM  Phase 2 (contiguous US).  Double-click to run.  Safe to stop (close the
REM  window) and start again: every step skips work already done.
REM  Big data goes to D:\wildfire_data ; logs go to the logs\ folder here.
REM ======================================================================
setlocal
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set ROOT=D:\wildfire_data
if not "%WILDFIRE_ROOT%"=="" set ROOT=%WILDFIRE_ROOT%
if not exist "%ROOT%" mkdir "%ROOT%"
if not exist "%~dp0logs" mkdir "%~dp0logs"
set UV_CACHE_DIR=%ROOT%\uvcache
set UV_PYTHON_INSTALL_DIR=%ROOT%\uvpython
set ENVPY=%ROOT%\env\Scripts\python.exe

set PY=python
where python >nul 2>nul
if errorlevel 1 set PY=py -3

if exist "%ROOT%\env\SETUP_OK" goto run

echo ===== One-time setup: Python 3.12 environment on D: (10-20 min, ~5 GB) =====
%PY% -m pip install --upgrade uv >> "%~dp0logs\setup.log" 2>&1
%PY% -m uv venv "%ROOT%\env" --python 3.12 >> "%~dp0logs\setup.log" 2>&1
%PY% -m uv pip install --python "%ENVPY%" -r requirements.txt >> "%~dp0logs\setup.log" 2>&1
if errorlevel 1 goto setupfail
REM GPU build of PyTorch for the RTX 2070 SUPER: try CUDA 12.6, then 12.8, then 13.0
for %%C in (cu126 cu128 cu130) do (
  "%ENVPY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
  if errorlevel 1 %PY% -m uv pip install --python "%ENVPY%" --reinstall-package torch torch --index-url https://download.pytorch.org/whl/%%C >> "%~dp0logs\setup.log" 2>&1
)
"%ENVPY%" -c "import torch" >nul 2>nul
if errorlevel 1 %PY% -m uv pip install --python "%ENVPY%" torch >> "%~dp0logs\setup.log" 2>&1
"%ENVPY%" -c "import numpy, pandas, xarray, netCDF4, lightgbm, geopandas, torch; print('imports ok, cuda', torch.cuda.is_available())" >> "%~dp0logs\setup.log" 2>&1
if errorlevel 1 goto setupfail
echo ok> "%ROOT%\env\SETUP_OK"
echo Setup done.

:run
"%ENVPY%" -u phase2.py run --root "%ROOT%"
echo.
echo Finished for now. Leave this window open or close it - it is safe either way.
pause
exit /b 0

:setupfail
echo.
echo SETUP FAILED - see logs\setup.log . Double-click again to retry.
pause
exit /b 1
