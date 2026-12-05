@echo off
REM Run tests, sample CLI executions across all modes, and full benchmark on Windows.
setlocal
set PYTHON_EXE=python
if exist ".venv\Scripts\python.exe" set PYTHON_EXE=.venv\Scripts\python.exe

echo [1/4] Generating synthetic sample images...
%PYTHON_EXE% main.py --mode generate-samples || exit /b 1

echo [2/4] Running pytest test suite...
%PYTHON_EXE% -m pytest -v || exit /b 1

echo [3/4] Running sample CLI commands across modes...
%PYTHON_EXE% main.py --mode sequential --filter sobel_edges --input data\sample_images\synthetic_1080p.png || exit /b 1
%PYTHON_EXE% main.py --mode parallel --filter sobel_edges --workers 4 --input data\sample_images\synthetic_1080p.png --verify || exit /b 1
%PYTHON_EXE% main.py --mode threaded --filter sobel_edges --workers 4 --input data\sample_images\synthetic_1080p.png --verify || exit /b 1
%PYTHON_EXE% main.py --mode distributed --filter sobel_edges --workers 4 --input data\sample_images\synthetic_1080p.png --verify || exit /b 1

echo [4/4] Running full benchmark suite...
%PYTHON_EXE% main.py --mode benchmark || exit /b 1
echo Done! Results saved in results\
