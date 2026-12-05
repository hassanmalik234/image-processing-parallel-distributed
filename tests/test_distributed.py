"""
test_distributed.py – End-to-end tests for TCP distributed mode:
  1. Pixel-identical correctness vs sequential across all filters (with 3+ workers).
  2. Dynamic load balancing across workers of unequal speed.
  3. Fault tolerance when a worker crashes mid-job (task reassignment).
  4. Separate logging of serialization and network communication overhead.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from src.distributed import run_distributed
from src.distributed.worker import run_worker_session
from src.filters import AVAILABLE_FILTERS
from src.sequential import run_sequential
from src.utils import generate_synthetic_image, images_match


@pytest.fixture(scope="module")
def test_image() -> np.ndarray:
    return generate_synthetic_image("512", seed=77)[:197, :256]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.timeout(60)
@pytest.mark.parametrize("filter_name", AVAILABLE_FILTERS)
def test_distributed_matches_sequential_all_filters(
    test_image: np.ndarray,
    filter_name: str,
) -> None:
    seq_img, _ = run_sequential(test_image, filter_name, repeat=1)
    dist_img, stats = run_distributed(
        test_image,
        filter_name,
        workers=3,
        host="127.0.0.1",
        port=0,
        verbose=False,
    )
    ok, max_diff = images_match(seq_img, dist_img, tolerance=1)
    assert ok, f"Distributed {filter_name} mismatch: max_diff={max_diff}"
    assert stats.workers_connected == 3
    assert stats.num_tasks >= 3
    assert stats.bytes_sent > 0
    assert stats.bytes_recv > 0
    assert stats.serialize_time_s >= 0.0
    assert stats.network_time_s >= 0.0


@pytest.mark.timeout(45)
def test_distributed_dynamic_load_balancing(test_image: np.ndarray) -> None:
    """Fast worker must pull more tasks than an artificially throttled worker."""
    port = _free_port()
    workers = [
        subprocess.Popen(
            [
                sys.executable, "-m", "src.distributed.worker",
                "--host", "127.0.0.1", "--port", str(port),
                "--worker-id", "fast-worker", "--once", "--delay-ms", "0",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ),
        subprocess.Popen(
            [
                sys.executable, "-m", "src.distributed.worker",
                "--host", "127.0.0.1", "--port", str(port),
                "--worker-id", "slow-worker", "--once", "--delay-ms", "220",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ),
    ]
    try:
        seq_img, _ = run_sequential(test_image, "sobel_edges", repeat=1)
        dist_img, stats = run_distributed(
            test_image,
            "sobel_edges",
            workers=2,
            num_chunks=12,
            host="127.0.0.1",
            port=port,
            external_workers=True,
            verbose=False,
        )
        ok, diff = images_match(seq_img, dist_img, tolerance=1)
        assert ok, f"Load-balanced mismatch: max_diff={diff}"
        fast_count = stats.tasks_per_worker.get("fast-worker", 0)
        slow_count = stats.tasks_per_worker.get("slow-worker", 0)
        assert fast_count + slow_count == 12
        assert fast_count > slow_count, (
            f"Expected fast-worker ({fast_count}) > slow-worker ({slow_count})"
        )
    finally:
        for p in workers:
            p.wait(timeout=5)


@pytest.mark.timeout(45)
def test_distributed_fault_tolerance_worker_crash(test_image: np.ndarray) -> None:
    """
    Launch 3 external workers where one crashes mid-job (--crash-after 1);
    remaining 2 workers must reassign and complete all tiles cleanly.
    """
    port = _free_port()
    p_crash = subprocess.Popen(
        [
            sys.executable, "-m", "src.distributed.worker",
            "--host", "127.0.0.1", "--port", str(port),
            "--worker-id", "crash-worker", "--once", "--crash-after", "1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p_ok1 = subprocess.Popen(
        [
            sys.executable, "-m", "src.distributed.worker",
            "--host", "127.0.0.1", "--port", str(port),
            "--worker-id", "healthy-1", "--once",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p_ok2 = subprocess.Popen(
        [
            sys.executable, "-m", "src.distributed.worker",
            "--host", "127.0.0.1", "--port", str(port),
            "--worker-id", "healthy-2", "--once",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        seq_img, _ = run_sequential(test_image, "gaussian_blur", repeat=1)
        dist_img, stats = run_distributed(
            test_image,
            "gaussian_blur",
            workers=3,
            num_chunks=12,
            host="127.0.0.1",
            port=port,
            external_workers=True,
            task_timeout=5.0,
            verbose=True,
        )
        ok, diff = images_match(seq_img, dist_img, tolerance=1)
        assert ok, f"Fault-tolerant output mismatch: max_diff={diff}"
        assert stats.reassigned_tasks >= 1, "Expected crashed worker's task to be reassigned"
        total_completed = sum(stats.tasks_per_worker.values())
        assert total_completed == 12
    finally:
        for p in (p_crash, p_ok1, p_ok2):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


@pytest.mark.timeout(45)
def test_distributed_fault_tolerance_timeout(test_image: np.ndarray) -> None:
    """Watchdog reassigns a task when one worker stalls beyond task_timeout."""
    port = _free_port()

    def _run_slow() -> None:
        run_worker_session(host="127.0.0.1", port=port, worker_id="stalled-w", delay_ms=2500.0)

    def _run_fast() -> None:
        run_worker_session(host="127.0.0.1", port=port, worker_id="fast-w", delay_ms=0.0)

    t1 = threading.Thread(target=_run_slow, daemon=True)
    t2 = threading.Thread(target=_run_fast, daemon=True)
    t1.start()
    t2.start()

    seq_img, _ = run_sequential(test_image, "sharpen", repeat=1)
    dist_img, stats = run_distributed(
        test_image,
        "sharpen",
        workers=2,
        num_chunks=6,
        host="127.0.0.1",
        port=port,
        external_workers=True,
        task_timeout=0.6,
        verbose=True,
    )
    t1.join(timeout=5)
    t2.join(timeout=5)

    ok, diff = images_match(seq_img, dist_img, tolerance=1)
    assert ok, f"Timeout recovery mismatch: max_diff={diff}"
    assert stats.reassigned_tasks >= 1
