#!/usr/bin/env bash
# Run tests, sample CLI executions across all modes, and full benchmark on Linux / macOS.
set -euo pipefail

PYTHON_EXE="python3"
if [[ -x ".venv/bin/python" ]]; then
  PYTHON_EXE=".venv/bin/python"
fi

echo "[1/4] Generating synthetic sample images..."
"${PYTHON_EXE}" main.py --mode generate-samples

echo "[2/4] Running pytest test suite..."
"${PYTHON_EXE}" -m pytest -v

echo "[3/4] Running sample CLI commands across modes..."
"${PYTHON_EXE}" main.py --mode sequential --filter sobel_edges --input data/sample_images/synthetic_1080p.png
"${PYTHON_EXE}" main.py --mode parallel --filter sobel_edges --workers 4 --input data/sample_images/synthetic_1080p.png --verify
"${PYTHON_EXE}" main.py --mode threaded --filter sobel_edges --workers 4 --input data/sample_images/synthetic_1080p.png --verify
"${PYTHON_EXE}" main.py --mode distributed --filter sobel_edges --workers 4 --input data/sample_images/synthetic_1080p.png --verify

echo "[4/4] Running full benchmark suite..."
"${PYTHON_EXE}" main.py --mode benchmark
echo "Done! Results saved in results/"
