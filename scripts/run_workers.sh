#!/usr/bin/env bash
# Launch N persistent distributed TCP worker nodes on Linux / macOS.
# Usage: ./scripts/run_workers.sh [NUM_WORKERS] [COORDINATOR_HOST] [PORT]
set -euo pipefail

NUM_WORKERS="${1:-4}"
HOST="${2:-127.0.0.1}"
PORT="${3:-9000}"

PYTHON_EXE="python3"
if [[ -x ".venv/bin/python" ]]; then
  PYTHON_EXE=".venv/bin/python"
fi

echo "Starting ${NUM_WORKERS} persistent TCP workers pointing to ${HOST}:${PORT} ..."
PIDS=()
for i in $(seq 1 "${NUM_WORKERS}"); do
  "${PYTHON_EXE}" -m src.distributed.worker \
    --host "${HOST}" \
    --port "${PORT}" \
    --worker-id "worker-${i}" \
    --persistent &
  PIDS+=("$!")
done

trap 'echo "Stopping workers..."; kill "${PIDS[@]}" 2>/dev/null || true' INT TERM EXIT
echo "Workers running (PIDs: ${PIDS[*]}). Press Ctrl+C to stop."
wait
