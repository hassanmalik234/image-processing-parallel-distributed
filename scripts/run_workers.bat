@echo off
REM Launch N persistent distributed TCP worker nodes on Windows.
REM Usage: scripts\run_workers.bat [NUM_WORKERS] [COORDINATOR_HOST] [PORT]
setlocal enabledelayedexpansion

set NUM_WORKERS=%1
if "%NUM_WORKERS%"=="" set NUM_WORKERS=4
set HOST=%2
if "%HOST%"=="" set HOST=127.0.0.1
set PORT=%3
if "%PORT%"=="" set PORT=9000

set PYTHON_EXE=python
if exist ".venv\Scripts\python.exe" set PYTHON_EXE=.venv\Scripts\python.exe

echo Starting %NUM_WORKERS% persistent TCP workers pointing to %HOST%:%PORT% ...
for /L %%i in (1,1,%NUM_WORKERS%) do (
    start "Worker-%%i" /B %PYTHON_EXE% -m src.distributed.worker --host %HOST% --port %PORT% --worker-id worker-%%i --persistent
)
echo All %NUM_WORKERS% workers started in background.
echo Start coordinator with:
echo   %PYTHON_EXE% main.py --mode distributed --external-workers --host 0.0.0.0 --port %PORT% --filter sobel_edges --verify
