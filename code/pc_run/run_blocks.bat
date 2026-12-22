@echo off
REM ======================================================================
REM  Job A: export WUI blocks, FOD fires and the 5 km WUI map grid
REM  (local only, no Earth Engine).  Double-click to run.
REM  Put next to this file:
REM    - the unzipped CONUS_WUI_block_1990-2020_change_v4.gdb folder
REM      (or a folder holding the per-state .gdb folders)
REM    - FPA_FOD_20221014.sqlite (it may also sit in a Data\ subfolder)
REM  Output: blocks_outputs.zip  (upload it together with blocks_export_log.txt)
REM ======================================================================
setlocal
cd /d "%~dp0"
set PYTHONUNBUFFERED=1

set PY=python
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo Python was not found. Install Python or add it to PATH.
    pause
    exit /b 1
  )
  set PY=py -3
)

%PY% -c "import geopandas, pyogrio" >nul 2>nul
if errorlevel 1 (
  echo Installing geopandas and pyogrio ...
  %PY% -m pip install geopandas pyogrio
)

echo.
echo ===== Step 1: list layers and fields =====
%PY% -u export_blocks.py --inspect
if errorlevel 1 (
  echo.
  echo The field check FAILED. Read the messages above / blocks_export_log.txt.
  echo Upload blocks_export_log.txt so the field names can be fixed.
  pause
  exit /b 1
)

echo.
echo ===== Step 2: full export (about 15-60 minutes) =====
%PY% -u export_blocks.py
if errorlevel 1 (
  echo.
  echo The export FAILED. Upload blocks_export_log.txt.
  pause
  exit /b 1
)

echo.
echo ALL DONE. Upload blocks_outputs.zip
pause
