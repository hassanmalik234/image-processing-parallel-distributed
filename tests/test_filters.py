"""
test_filters.py – Unit tests for pure NumPy image filters and utilities.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.filters import (
    AVAILABLE_FILTERS,
    apply_filter,
    brightness_contrast,
    gaussian_blur,
    get_filter_halo,
    grayscale,
    histogram_equalization,
    pipeline,
    sharpen,
    sobel_edges,
)
from src.utils import amdahl_speedup, generate_synthetic_image, images_match


@pytest.fixture
def sample_rgb() -> np.ndarray:
    return generate_synthetic_image("512", seed=123)[:128, :160]


def test_grayscale_shape_and_idempotence(sample_rgb: np.ndarray) -> None:
    gray = grayscale(sample_rgb)
    assert gray.shape == sample_rgb.shape[:2]
    assert gray.dtype == np.uint8
    # Running grayscale on an already 2-D image returns an identical copy
    gray2 = grayscale(gray)
    ok, diff = images_match(gray, gray2, tolerance=0)
    assert ok and diff == 0


def test_gaussian_blur_reduces_high_frequency_variance() -> None:
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    blurred = gaussian_blur(noisy, size=7, sigma=1.5)
    assert blurred.shape == noisy.shape
    assert blurred.dtype == np.uint8
    assert float(blurred.std()) < float(noisy.std())


def test_sobel_edges_detects_step_edge() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, 32:] = 255
    edges = sobel_edges(img)
    assert edges.shape == (64, 64)
    assert edges.dtype == np.uint8
    # Strong response right at the vertical edge, zero far away
    assert edges[32, 31] > 100
    assert edges[32, 32] > 100
    assert edges[32, 5] == 0
    assert edges[32, 58] == 0


def test_sharpen_and_brightness_contrast(sample_rgb: np.ndarray) -> None:
    sharp = sharpen(sample_rgb)
    assert sharp.shape == sample_rgb.shape
    assert sharp.dtype == np.uint8

    bright = brightness_contrast(sample_rgb, alpha=1.2, beta=25)
    assert bright.shape == sample_rgb.shape
    assert float(bright.mean()) > float(sample_rgb.mean())


def test_histogram_equalization_uniform_image_safe() -> None:
    flat = np.full((64, 64, 3), 120, dtype=np.uint8)
    eq = histogram_equalization(flat)
    assert eq.shape == flat.shape
    assert np.array_equal(eq, flat)


def test_pipeline_and_halo_accumulation(sample_rgb: np.ndarray) -> None:
    out = pipeline(sample_rgb)
    assert out.shape == sample_rgb.shape[:2]  # sobel_edges outputs 2-D
    assert out.dtype == np.uint8
    # Default pipeline halo: gaussian(3) + sobel(1) + sharpen(1) + bc(0) = 5
    assert get_filter_halo("pipeline") == 5


@pytest.mark.parametrize("filter_name", AVAILABLE_FILTERS)
def test_all_filters_dispatch(sample_rgb: np.ndarray, filter_name: str) -> None:
    out = apply_filter(sample_rgb, filter_name)
    assert out.dtype == np.uint8
    assert out.shape[:2] == sample_rgb.shape[:2]


def test_amdahl_speedup_limits() -> None:
    assert amdahl_speedup(0.9, 1) == pytest.approx(1.0)
    assert amdahl_speedup(0.9, 4) == pytest.approx(1.0 / (0.1 + 0.9 / 4))
    assert amdahl_speedup(1.0, 8) == pytest.approx(8.0)
