"""
utils.py – Shared utilities: image I/O, synthetic image generation,
high-resolution timing, CSV benchmark logging, correctness verification,
and Amdahl's Law calculations.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

try:
    import cv2  # type: ignore
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False

try:
    from PIL import Image  # type: ignore
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "sample_images"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
OUTPUT_DIR = RESULTS_DIR / "output_images"
CSV_PATH = RESULTS_DIR / "benchmark_results.csv"


def ensure_dirs() -> None:
    """Create all project data/results directories if they do not exist."""
    for d in (DATA_DIR, RESULTS_DIR, CHARTS_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def load_image(path: str | Path) -> np.ndarray:
    """
    Load an image from disk as a contiguous uint8 RGB NumPy array.
    Uses OpenCV when available (BGR -> RGB), falling back to Pillow.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if _CV2_AVAILABLE:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"OpenCV could not decode image: {path}")
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if _PIL_AVAILABLE:
        return np.ascontiguousarray(np.array(Image.open(path).convert("RGB")))
    raise RuntimeError("Neither OpenCV nor Pillow is installed.")


def save_image(img: np.ndarray, path: str | Path) -> None:
    """Save a 2-D (grayscale) or 3-D (RGB) uint8 NumPy array to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _CV2_AVAILABLE:
        if img.ndim == 3:
            out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            out = img
        ok = cv2.imwrite(str(path), out)
        if not ok:
            raise RuntimeError(f"OpenCV failed to write image: {path}")
    elif _PIL_AVAILABLE:
        if img.ndim == 2:
            Image.fromarray(img, mode="L").save(path)
        else:
            Image.fromarray(img, mode="RGB").save(path)
    else:
        raise RuntimeError("Neither OpenCV nor Pillow is installed.")


# ---------------------------------------------------------------------------
# Synthetic sample image generation
# ---------------------------------------------------------------------------

IMAGE_SIZES: dict[str, tuple[int, int]] = {
    "512": (512, 512),
    "1080p": (1080, 1920),
    "4K": (2160, 3840),
    "8K": (4320, 7680),
}


def generate_synthetic_image(size_label: str = "512", seed: int = 42) -> np.ndarray:
    """
    Create a reproducible synthetic test image containing smooth gradients,
    geometric shapes (rectangles + circle + diagonal bands), and controlled noise
    so that blur, Sobel edge detection, sharpen, and histogram equalization
    all exhibit rich, measurable visual features.
    """
    if size_label not in IMAGE_SIZES:
        raise ValueError(
            f"Unknown size_label {size_label!r}. Choose from {list(IMAGE_SIZES)}"
        )
    h, w = IMAGE_SIZES[size_label]
    rng = np.random.default_rng(seed)

    # Smooth multi-channel gradients
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    r = (xx * 180.0 + 35.0).astype(np.uint8)
    g = (yy * 180.0 + 35.0).astype(np.uint8)
    b = ((np.sin(xx * np.pi * 4.0) * 0.5 + 0.5) * 180.0 + 35.0).astype(np.uint8)
    img = np.stack([r, g, b], axis=2)

    # Controlled texture noise
    noise = rng.integers(0, 28, size=(h, w, 3), dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Sharp rectangles for strong horizontal/vertical edges
    for _ in range(6):
        x1 = int(rng.integers(0, max(1, w // 2)))
        y1 = int(rng.integers(0, max(1, h // 2)))
        x2 = min(x1 + int(rng.integers(max(2, w // 8), max(3, w // 4))), w - 1)
        y2 = min(y1 + int(rng.integers(max(2, h // 8), max(3, h // 4))), h - 1)
        color = rng.integers(40, 235, size=3, dtype=np.uint8)
        img[y1:y2, x1:x2] = color

    # Centered circle + diagonal ring for curved/diagonal Sobel edges
    cy, cx = h // 2, w // 2
    radius = min(h, w) // 5
    dist2 = (np.arange(h)[:, None] - cy) ** 2 + (np.arange(w)[None, :] - cx) ** 2
    ring = (dist2 <= radius ** 2) & (dist2 >= (radius - max(4, min(h, w) // 40)) ** 2)
    img[ring] = np.array([245, 220, 60], dtype=np.uint8)

    return np.ascontiguousarray(img)


def ensure_sample_images(labels: Iterable[str] | None = None) -> dict[str, Path]:
    """
    Ensure synthetic sample PNGs exist in `data/sample_images/`.
    Generates any missing images on demand and returns `{size_label: Path}`.
    """
    ensure_dirs()
    target_labels = list(labels) if labels is not None else list(IMAGE_SIZES.keys())
    paths: dict[str, Path] = {}
    for label in target_labels:
        p = DATA_DIR / f"synthetic_{label}.png"
        if not p.exists():
            img = generate_synthetic_image(label)
            save_image(img, p)
        paths[label] = p
    return paths


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

class Timer:
    """Context-manager timer using `time.perf_counter()`."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed = time.perf_counter() - self._start
        if self.name:
            print(f"[timer] {self.name}: {self.elapsed:.4f}s")


def time_function(
    fn: Callable[..., Any],
    *args: Any,
    repeat: int = 3,
    warmup: int = 0,
    **kwargs: Any,
) -> tuple[Any, float]:
    """
    Execute `fn(*args, **kwargs)` `repeat` times (after optional `warmup` runs)
    and return `(last_result, mean_elapsed_seconds)`.
    """
    for _ in range(warmup):
        fn(*args, **kwargs)
    times: list[float] = []
    result: Any = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return result, float(np.mean(times))


# ---------------------------------------------------------------------------
# CSV benchmark logging
# ---------------------------------------------------------------------------

CSV_HEADER: list[str] = [
    "size_label",
    "width",
    "height",
    "filter_name",
    "mode",
    "backend",
    "workers",
    "mean_time_s",
    "std_time_s",
    "speedup",
    "efficiency",
    "serialize_overhead_s",
    "network_overhead_s",
    "comm_overhead_s",
    "bytes_transferred",
    "notes",
]


def write_csv_rows(rows: list[dict[str, Any]], path: Path = CSV_PATH) -> None:
    """Write a complete list of benchmark rows to CSV (overwrites old file)."""
    ensure_dirs()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_HEADER})


def append_csv_row(row: dict[str, Any], path: Path = CSV_PATH) -> None:
    """Append one row to the benchmark CSV, writing header if needed."""
    ensure_dirs()
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_HEADER})


# ---------------------------------------------------------------------------
# Correctness comparison
# ---------------------------------------------------------------------------

def images_match(
    a: np.ndarray,
    b: np.ndarray,
    tolerance: int = 1,
) -> tuple[bool, int]:
    """
    Verify two uint8 images match within `tolerance` absolute intensity levels.

    Returns `(matches, max_abs_diff)`.
    """
    if a.shape != b.shape:
        return False, 999999
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    max_diff = int(diff.max()) if diff.size > 0 else 0
    return max_diff <= tolerance, max_diff


# ---------------------------------------------------------------------------
# Amdahl's Law & Karp-Flatt metrics
# ---------------------------------------------------------------------------

def amdahl_speedup(parallel_fraction: float, n_workers: int) -> float:
    """
    Theoretical Amdahl's Law speedup:
        S(N) = 1 / ((1 - p) + p / N)
    where p is the parallelizable fraction in [0, 1].
    """
    if n_workers <= 0:
        return 0.0
    serial_fraction = 1.0 - parallel_fraction
    return 1.0 / (serial_fraction + parallel_fraction / float(n_workers))


def karp_flatt_serial_fraction(speedup: float, n_workers: int) -> float | None:
    """
    Estimate the experimentally observed serial fraction `e` (Karp-Flatt metric):
        e = (1 / S(N) - 1 / N) / (1 - 1 / N)
    Returns None for N <= 1 or invalid speedup <= 0.
    """
    if n_workers <= 1 or speedup <= 0.0:
        return None
    inv_s = 1.0 / speedup
    inv_n = 1.0 / float(n_workers)
    return (inv_s - inv_n) / (1.0 - inv_n)


def fit_amdahl_serial_fraction(
    workers: list[int],
    speedups: list[float],
) -> float:
    """
    Fit the least-squares serial fraction `s` in [0, 1] across observed
    `(workers, speedups)` points where `workers >= 1`.
    """
    pairs = [(n, sp) for n, sp in zip(workers, speedups) if n > 1 and sp > 0]
    if not pairs:
        return 0.0
    best_s = 0.0
    best_err = math.inf
    # Fine grid search in [0.0, 1.0] with step 0.001 (fast and exact enough)
    for step in range(1001):
        s = step / 1000.0
        p = 1.0 - s
        err = sum((sp - amdahl_speedup(p, n)) ** 2 for n, sp in pairs)
        if err < best_err:
            best_err = err
            best_s = s
    return best_s
