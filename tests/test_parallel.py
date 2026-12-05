"""
test_parallel.py – Correctness tests comparing parallel (ProcessPool & ThreadPool)
outputs against the sequential baseline across all filters and odd/even worker counts.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.filters import AVAILABLE_FILTERS
from src.parallel import run_parallel, run_threaded
from src.sequential import run_sequential
from src.utils import generate_synthetic_image, images_match


@pytest.fixture(scope="module")
def test_image() -> np.ndarray:
    # Odd height (185) tests non-divisible horizontal strip splitting + halos
    return generate_synthetic_image("512", seed=99)[:185, :240]


@pytest.mark.parametrize("filter_name", AVAILABLE_FILTERS)
def test_process_parallel_matches_sequential(test_image: np.ndarray, filter_name: str) -> None:
    seq_img, _ = run_sequential(test_image, filter_name, repeat=1)
    par_img, elapsed = run_parallel(
        test_image,
        filter_name,
        workers=3,
        backend="process",
        repeat=1,
        warmup_pool=False,
    )
    assert elapsed > 0
    ok, max_diff = images_match(seq_img, par_img, tolerance=1)
    assert ok, f"{filter_name} parallel mismatch: max_diff={max_diff}"


@pytest.mark.parametrize("filter_name", AVAILABLE_FILTERS)
def test_threaded_matches_sequential(test_image: np.ndarray, filter_name: str) -> None:
    seq_img, _ = run_sequential(test_image, filter_name, repeat=1)
    thr_img, elapsed = run_threaded(test_image, filter_name, workers=4, repeat=1)
    assert elapsed > 0
    ok, max_diff = images_match(seq_img, thr_img, tolerance=1)
    assert ok, f"{filter_name} threaded mismatch: max_diff={max_diff}"


def test_pipeline_with_histogram_equalization_in_parallel(test_image: np.ndarray) -> None:
    steps = ["gaussian_blur", "histogram_equalization", "sharpen"]
    seq_img, _ = run_sequential(test_image, "pipeline", repeat=1, steps=steps)
    par_img, _ = run_parallel(
        test_image,
        "pipeline",
        workers=4,
        backend="process",
        repeat=1,
        steps=steps,
    )
    ok, max_diff = images_match(seq_img, par_img, tolerance=1)
    assert ok, f"global pipeline mismatch: max_diff={max_diff}"
