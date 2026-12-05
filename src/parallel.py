"""
parallel.py – Single-machine parallel image processing using strips with halos.

Supports two execution backends so we can directly compare true multi-core
parallelism against Python's Global Interpreter Lock (GIL):
1. `backend="process"` (`ProcessPoolExecutor`): bypasses the GIL across OS
   processes; communicates via IPC/pickling of horizontal strips + halo rows.
2. `backend="thread"` (`ThreadPoolExecutor`): shares process memory (zero
   pickling overhead), but Python bytecode execution and loop control contend
   on the GIL.

Design Notes
------------
- Horizontal Strip Tiling + Halo Rows:
  Splitting an H x W image into `K` contiguous horizontal strips gives each
  worker a cache-friendly contiguous slice `img[y0:y1]`. For convolution filters
  with radius `h`, we extract `img[max(0, y0 - h) : min(H, y1 + h)]` so inner
  pixels have their exact neighbors, and crop away `pad_top` / `pad_bottom`
  after filtering.
- Global Filters (`histogram_equalization` or a pipeline containing it):
  Executed via a 2-pass MapReduce over the same worker pool:
    Pass 1: each worker computes its strip's 256-bin histogram.
    Reduce: coordinator sums histograms and builds the global LUT.
    Pass 2: each worker applies the global LUT to its strip.
  This guarantees 100% pixel-identical output to sequential mode!
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .filters import (
    AVAILABLE_FILTERS,
    DEFAULT_PIPELINE_STEPS,
    apply_filter,
    apply_lut,
    compute_histogram,
    get_filter_halo,
    is_global_filter,
    lut_from_histogram,
)


# ---------------------------------------------------------------------------
# Strip splitting & reassembly helpers (shared with distributed mode)
# ---------------------------------------------------------------------------

@dataclass
class StripTask:
    """A horizontal strip extracted from an image, including halo overlap."""
    task_id: int
    y_start: int
    y_end: int
    pad_top: int
    pad_bottom: int
    strip: np.ndarray


def split_image_strips(
    img: np.ndarray,
    num_strips: int,
    halo: int = 0,
) -> list[StripTask]:
    """
    Partition `img` into up to `num_strips` horizontal strips with `halo`
    overlap rows on top and bottom.

    If the image is shorter than `(2 * halo + 2) * num_strips`, strip count
    is clamped so that boundary reflection inside `_convolve2d` behaves
    identically to the full-image sequential execution.
    """
    h = img.shape[0]
    if h == 0:
        raise ValueError("Cannot split an empty image.")

    # Ensure every strip has enough height for safe 'reflect' padding.
    min_strip_rows = max(1, halo + 1)
    effective_strips = max(1, min(num_strips, h // min_strip_rows))

    tasks: list[StripTask] = []
    base = h // effective_strips
    rem = h % effective_strips

    y = 0
    for idx in range(effective_strips):
        rows = base + (1 if idx < rem else 0)
        y_start = y
        y_end = y + rows
        y = y_end

        ext_start = max(0, y_start - halo)
        ext_end = min(h, y_end + halo)
        pad_top = y_start - ext_start
        pad_bottom = ext_end - y_end

        # Copy strip so IPC pickling / socket sending handles a clean buffer
        strip = np.ascontiguousarray(img[ext_start:ext_end])
        tasks.append(
            StripTask(
                task_id=idx,
                y_start=y_start,
                y_end=y_end,
                pad_top=pad_top,
                pad_bottom=pad_bottom,
                strip=strip,
            )
        )
    return tasks


def crop_halo(
    processed_strip: np.ndarray,
    pad_top: int,
    pad_bottom: int,
) -> np.ndarray:
    """Remove top and bottom halo rows after filtering a strip."""
    end = processed_strip.shape[0] - pad_bottom if pad_bottom > 0 else processed_strip.shape[0]
    return processed_strip[pad_top:end]


def reassemble_strips(tiles: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Sort processed strips by `task_id` and vertically concatenate them."""
    tiles_sorted = sorted(tiles, key=lambda item: item[0])
    return np.concatenate([t[1] for t in tiles_sorted], axis=0)


# ---------------------------------------------------------------------------
# Top-level worker functions (must be picklable for Windows 'spawn')
# ---------------------------------------------------------------------------

def _worker_apply_local(
    args: tuple[int, int, int, np.ndarray, str, dict[str, Any]],
) -> tuple[int, np.ndarray]:
    task_id, pad_top, pad_bottom, strip, filter_name, filter_kwargs = args
    out = apply_filter(strip, filter_name, **filter_kwargs)
    return task_id, crop_halo(out, pad_top, pad_bottom)


def _worker_histogram(strip: np.ndarray) -> np.ndarray:
    return compute_histogram(strip)


def _worker_apply_lut(
    args: tuple[int, np.ndarray, np.ndarray],
) -> tuple[int, np.ndarray]:
    task_id, strip, lut = args
    return task_id, apply_lut(strip, lut)


def _warmup_noop(_: int) -> int:
    return 1


# ---------------------------------------------------------------------------
# Execution helpers
# ---------------------------------------------------------------------------

def _execute_local_pool(
    pool: ProcessPoolExecutor | ThreadPoolExecutor,
    img: np.ndarray,
    filter_name: str,
    num_chunks: int,
    filter_kwargs: dict[str, Any],
) -> np.ndarray:
    halo = get_filter_halo(filter_name, **filter_kwargs)
    tasks = split_image_strips(img, num_chunks, halo=halo)
    payloads = [
        (t.task_id, t.pad_top, t.pad_bottom, t.strip, filter_name, filter_kwargs)
        for t in tasks
    ]
    results = list(pool.map(_worker_apply_local, payloads))
    return reassemble_strips(results)


def _execute_histeq_pool(
    pool: ProcessPoolExecutor | ThreadPoolExecutor,
    img: np.ndarray,
    num_chunks: int,
) -> np.ndarray:
    tasks = split_image_strips(img, num_chunks, halo=0)
    partial_hists = list(pool.map(_worker_histogram, [t.strip for t in tasks]))
    global_hist = np.sum(partial_hists, axis=0)
    total_pixels = int(img.shape[0] * img.shape[1])
    lut = lut_from_histogram(global_hist, total_pixels)
    results = list(pool.map(_worker_apply_lut, [(t.task_id, t.strip, lut) for t in tasks]))
    return reassemble_strips(results)


def _execute_pool_once(
    pool: ProcessPoolExecutor | ThreadPoolExecutor,
    img: np.ndarray,
    filter_name: str,
    num_chunks: int,
    filter_kwargs: dict[str, Any],
) -> np.ndarray:
    if not is_global_filter(filter_name, **filter_kwargs):
        return _execute_local_pool(pool, img, filter_name, num_chunks, filter_kwargs)

    if filter_name == "histogram_equalization":
        return _execute_histeq_pool(pool, img, num_chunks)

    # Pipeline containing histogram_equalization: run stage-by-stage with barrier sync
    steps = filter_kwargs.get("steps") or DEFAULT_PIPELINE_STEPS
    cur = img
    for step in steps:
        if step == "histogram_equalization":
            cur = _execute_histeq_pool(pool, cur, num_chunks)
        else:
            cur = _execute_local_pool(pool, cur, step, num_chunks, {})
    return cur


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_parallel(
    img: np.ndarray,
    filter_name: str,
    workers: int = 4,
    backend: str = "process",
    repeat: int = 3,
    num_chunks: int | None = None,
    warmup_pool: bool = True,
    **filter_kwargs: Any,
) -> tuple[np.ndarray, float]:
    """
    Apply `filter_name` to `img` in parallel on a single machine.

    Parameters
    ----------
    img : np.ndarray
        Input uint8 image.
    filter_name : str
        Filter name from `AVAILABLE_FILTERS`.
    workers : int, default 4
        Number of worker processes or threads (`1..os.cpu_count()`).
    backend : {'process', 'thread'}, default 'process'
        'process' uses `ProcessPoolExecutor` (bypasses GIL);
        'thread' uses `ThreadPoolExecutor` (subject to Python GIL).
    repeat : int, default 3
        Number of timed repetitions to average.
    num_chunks : int, optional
        Number of horizontal strips. Defaults to `workers`.
    warmup_pool : bool, default True
        When True (and backend='process'), spawns worker processes before
        starting the timer so Windows `spawn` startup latency does not mask
        compute scaling across multiple repeats. Set False for cold-start timing.

    Returns
    -------
    (processed_image, mean_elapsed_seconds)
    """
    if filter_name not in AVAILABLE_FILTERS:
        raise ValueError(
            f"Unknown filter: {filter_name!r}. Choose from {AVAILABLE_FILTERS}"
        )
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if backend not in ("process", "thread"):
        raise ValueError("backend must be 'process' or 'thread'")

    chunks = num_chunks if num_chunks is not None else workers
    pool_cls = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor

    times: list[float] = []
    result: np.ndarray | None = None

    with pool_cls(max_workers=workers) as pool:
        if warmup_pool and backend == "process":
            # Force all worker processes to spawn & import numpy before timing
            list(pool.map(_warmup_noop, range(workers)))

        for _ in range(repeat):
            t0 = time.perf_counter()
            result = _execute_pool_once(pool, img, filter_name, chunks, filter_kwargs)
            times.append(time.perf_counter() - t0)

    assert result is not None
    return result, float(np.mean(times))


def run_threaded(
    img: np.ndarray,
    filter_name: str,
    workers: int = 4,
    repeat: int = 3,
    num_chunks: int | None = None,
    **filter_kwargs: Any,
) -> tuple[np.ndarray, float]:
    """Convenience wrapper for `run_parallel(..., backend='thread')`."""
    return run_parallel(
        img=img,
        filter_name=filter_name,
        workers=workers,
        backend="thread",
        repeat=repeat,
        num_chunks=num_chunks,
        warmup_pool=False,
        **filter_kwargs,
    )


def get_max_workers() -> int:
    """Return available logical CPU count (minimum 1)."""
    return os.cpu_count() or 1
