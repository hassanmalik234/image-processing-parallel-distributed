"""
benchmark.py – Comprehensive benchmarking, Amdahl's Law analysis, and chart plotting.

Experiments
-----------
1. Scaling Benchmark (across image sizes: 512, 1080p, 4K, 8K and worker counts
   [1, 2, 4, ... up to CPU count]) using `gaussian_blur` (custom 7x7 conv):
   - Sequential baseline
   - Parallel (ProcessPoolExecutor)
   - Threaded (ThreadPoolExecutor - GIL comparison)
   - Distributed (TCP Coordinator + N worker processes)
2. Filter Comparison Benchmark (at 1080p, 4 workers) across all 7 filters:
   - grayscale, gaussian_blur, sobel_edges, sharpen,
     histogram_equalization, brightness_contrast, pipeline

Outputs
-------
- `results/benchmark_results.csv`
- `results/benchmark_summary.json` (hardware info + Amdahl's Law parameters)
- `results/charts/*.png` (6 publication-quality Matplotlib figures)
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for CLI & Streamlit
import matplotlib.pyplot as plt
import numpy as np

from .distributed import DistributedStats, run_distributed
from .filters import AVAILABLE_FILTERS, apply_filter
from .parallel import get_max_workers, run_parallel
from .sequential import run_sequential
from .utils import (
    CHARTS_DIR,
    CSV_PATH,
    IMAGE_SIZES,
    OUTPUT_DIR,
    RESULTS_DIR,
    amdahl_speedup,
    ensure_dirs,
    ensure_sample_images,
    fit_amdahl_serial_fraction,
    karp_flatt_serial_fraction,
    load_image,
    save_image,
    write_csv_rows,
)

SUMMARY_JSON_PATH = RESULTS_DIR / "benchmark_summary.json"


def get_worker_schedule(max_workers: int | None = None) -> list[int]:
    """Build standard powers-of-two worker list up to available CPU count."""
    cpus = max_workers or get_max_workers()
    schedule = [w for w in (1, 2, 4, 8, 16) if w <= cpus]
    if cpus not in schedule:
        schedule.append(cpus)
    return sorted(set(schedule))


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cpus": os.cpu_count() or 1,
    }
    try:
        import psutil  # type: ignore
        info["physical_cores"] = psutil.cpu_count(logical=False) or info["logical_cpus"]
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except ImportError:
        info["physical_cores"] = info["logical_cpus"]
        info["ram_gb"] = None
    return info


def _time_sequential_runs(
    img: np.ndarray,
    filter_name: str,
    repeat: int,
) -> tuple[np.ndarray, float, float]:
    times: list[float] = []
    out: np.ndarray | None = None
    for _ in range(repeat):
        out, t = run_sequential(img, filter_name, repeat=1)
        times.append(t)
    assert out is not None
    return out, float(np.mean(times)), float(np.std(times))


def _time_parallel_runs(
    img: np.ndarray,
    filter_name: str,
    workers: int,
    backend: str,
    repeat: int,
) -> tuple[np.ndarray, float, float]:
    # Run with warm pool across `repeat` iterations so we capture true parallel compute/IPC
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    from .parallel import _execute_pool_once, _warmup_noop

    pool_cls = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
    times: list[float] = []
    out: np.ndarray | None = None
    with pool_cls(max_workers=workers) as pool:
        if backend == "process":
            list(pool.map(_warmup_noop, range(workers)))
        for _ in range(repeat):
            t0 = time.perf_counter()
            out = _execute_pool_once(pool, img, filter_name, workers, {})
            times.append(time.perf_counter() - t0)
    assert out is not None
    return out, float(np.mean(times)), float(np.std(times))


def _time_distributed_runs(
    img: np.ndarray,
    filter_name: str,
    workers: int,
    repeat: int,
) -> tuple[np.ndarray, float, float, DistributedStats]:
    times: list[float] = []
    stats_list: list[DistributedStats] = []
    out: np.ndarray | None = None
    for _ in range(repeat):
        out, st = run_distributed(
            img=img,
            filter_name=filter_name,
            workers=workers,
            host="127.0.0.1",
            port=0,
            repeat=1,
            verbose=False,
        )
        times.append(st.total_time_s)
        stats_list.append(st)

    assert out is not None
    mean_t = float(np.mean(times))
    std_t = float(np.std(times))
    agg = stats_list[-1]
    agg.total_time_s = mean_t
    agg.serialize_time_s = float(np.mean([s.serialize_time_s for s in stats_list]))
    agg.network_time_s = float(np.mean([s.network_time_s for s in stats_list]))
    agg.comm_overhead_s = float(np.mean([s.comm_overhead_s for s in stats_list]))
    return out, mean_t, std_t, agg


def run_full_benchmark(
    sizes: list[str] | None = None,
    worker_counts: list[int] | None = None,
    repeat: int = 3,
    primary_filter: str = "gaussian_blur",
    include_filter_sweep: bool = True,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """
    Execute the complete benchmark matrix, save CSV + JSON, and plot all charts.

    Parameters
    ----------
    sizes : list[str], optional
        Image size labels (default ['512', '1080p', '4K', '8K']).
    worker_counts : list[int], optional
        Worker counts (default powers of 2 up to CPU count).
    repeat : int, default 3
        Repetitions per configuration (8K uses `max(2, repeat - 1)` when repeat >= 3
        to keep total runtime brisk while remaining multi-run averaged).
    primary_filter : str, default 'gaussian_blur'
        Compute-heavy filter used for the full size x worker scaling matrix.
    include_filter_sweep : bool, default True
        Whether to also benchmark all 7 filters on 1080p (4 workers).
    progress_callback : callable, optional
        `callback(status_message, fraction_0_to_1)` for live UI progress updates.
    """
    ensure_dirs()
    target_sizes = sizes or list(IMAGE_SIZES.keys())
    target_workers = worker_counts or get_worker_schedule()
    sample_paths = ensure_sample_images(target_sizes)

    rows: list[dict[str, Any]] = []
    total_steps = len(target_sizes) * (1 + len(target_workers) * 3) + (
        len(AVAILABLE_FILTERS) if include_filter_sweep else 0
    )
    done_steps = 0

    def _notify(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg, min(1.0, done_steps / max(1, total_steps)))
        else:
            print(f"[benchmark] ({done_steps}/{total_steps}) {msg}")

    # ------------------------------------------------------------------
    # Experiment 1: Scaling across sizes & worker counts
    # ------------------------------------------------------------------
    amdahl_results: dict[str, dict[str, Any]] = {}

    for size_label in target_sizes:
        img = load_image(sample_paths[size_label])
        h, w = img.shape[:2]
        reps = max(2, repeat - 1) if (size_label == "8K" and repeat >= 3) else repeat

        # Sequential baseline
        done_steps += 1
        _notify(f"Sequential | {size_label} ({w}x{h}) | {primary_filter}")
        seq_out, t_seq, std_seq = _time_sequential_runs(img, primary_filter, reps)
        rows.append({
            "size_label": size_label,
            "width": w,
            "height": h,
            "filter_name": primary_filter,
            "mode": "sequential",
            "backend": "single",
            "workers": 1,
            "mean_time_s": round(t_seq, 6),
            "std_time_s": round(std_seq, 6),
            "speedup": 1.0,
            "efficiency": 1.0,
            "serialize_overhead_s": 0.0,
            "network_overhead_s": 0.0,
            "comm_overhead_s": 0.0,
            "bytes_transferred": 0,
            "notes": f"baseline ({reps} runs)",
        })
        if size_label == "1080p":
            save_image(seq_out, OUTPUT_DIR / f"sample_{size_label}_{primary_filter}.png")

        proc_workers: list[int] = []
        proc_speedups: list[float] = []
        dist_workers: list[int] = []
        dist_speedups: list[float] = []

        for p in target_workers:
            # 1) Parallel (Multiprocessing)
            done_steps += 1
            _notify(f"Parallel (process, p={p}) | {size_label} | {primary_filter}")
            _, t_par, std_par = _time_parallel_runs(img, primary_filter, p, "process", reps)
            sp_par = t_seq / t_par if t_par > 0 else 0.0
            eff_par = sp_par / p
            proc_workers.append(p)
            proc_speedups.append(sp_par)
            rows.append({
                "size_label": size_label,
                "width": w,
                "height": h,
                "filter_name": primary_filter,
                "mode": "parallel",
                "backend": "process",
                "workers": p,
                "mean_time_s": round(t_par, 6),
                "std_time_s": round(std_par, 6),
                "speedup": round(sp_par, 4),
                "efficiency": round(eff_par, 4),
                "serialize_overhead_s": 0.0,
                "network_overhead_s": 0.0,
                "comm_overhead_s": 0.0,
                "bytes_transferred": 0,
                "notes": f"ProcessPoolExecutor ({reps} runs)",
            })

            # 2) Threaded (GIL demo)
            done_steps += 1
            _notify(f"Threaded (GIL, p={p}) | {size_label} | {primary_filter}")
            _, t_thr, std_thr = _time_parallel_runs(img, primary_filter, p, "thread", reps)
            sp_thr = t_seq / t_thr if t_thr > 0 else 0.0
            eff_thr = sp_thr / p
            rows.append({
                "size_label": size_label,
                "width": w,
                "height": h,
                "filter_name": primary_filter,
                "mode": "threaded",
                "backend": "thread",
                "workers": p,
                "mean_time_s": round(t_thr, 6),
                "std_time_s": round(std_thr, 6),
                "speedup": round(sp_thr, 4),
                "efficiency": round(eff_thr, 4),
                "serialize_overhead_s": 0.0,
                "network_overhead_s": 0.0,
                "comm_overhead_s": 0.0,
                "bytes_transferred": 0,
                "notes": f"ThreadPoolExecutor ({reps} runs)",
            })

            # 3) Distributed (TCP)
            done_steps += 1
            _notify(f"Distributed (TCP, p={p}) | {size_label} | {primary_filter}")
            _, t_dist, std_dist, d_stats = _time_distributed_runs(
                img, primary_filter, p, reps
            )
            sp_dist = t_seq / t_dist if t_dist > 0 else 0.0
            eff_dist = sp_dist / p
            dist_workers.append(p)
            dist_speedups.append(sp_dist)
            rows.append({
                "size_label": size_label,
                "width": w,
                "height": h,
                "filter_name": primary_filter,
                "mode": "distributed",
                "backend": "tcp",
                "workers": p,
                "mean_time_s": round(t_dist, 6),
                "std_time_s": round(std_dist, 6),
                "speedup": round(sp_dist, 4),
                "efficiency": round(eff_dist, 4),
                "serialize_overhead_s": round(d_stats.serialize_time_s, 6),
                "network_overhead_s": round(d_stats.network_time_s, 6),
                "comm_overhead_s": round(d_stats.comm_overhead_s, 6),
                "bytes_transferred": d_stats.bytes_sent + d_stats.bytes_recv,
                "notes": f"compute={d_stats.compute_time_s:.3f}s; tasks={d_stats.num_tasks}",
            })

        # Fit Amdahl's Law serial fraction for this image size
        s_proc = fit_amdahl_serial_fraction(proc_workers, proc_speedups)
        s_dist = fit_amdahl_serial_fraction(dist_workers, dist_speedups)
        amdahl_results[size_label] = {
            "parallel_serial_fraction": round(s_proc, 4),
            "parallel_fraction": round(1.0 - s_proc, 4),
            "max_theoretical_speedup_proc": round(1.0 / s_proc, 2) if s_proc > 0 else None,
            "distributed_serial_fraction": round(s_dist, 4),
            "karp_flatt_proc": {
                str(n): round(kf, 4)
                for n, sp in zip(proc_workers, proc_speedups)
                if (kf := karp_flatt_serial_fraction(sp, n)) is not None
            },
            "measured_proc_speedup": {str(n): round(sp, 3) for n, sp in zip(proc_workers, proc_speedups)},
            "predicted_proc_speedup": {
                str(n): round(amdahl_speedup(1.0 - s_proc, n), 3) for n in proc_workers
            },
        }

    # ------------------------------------------------------------------
    # Experiment 2: All filters comparison on 1080p (4 workers)
    # ------------------------------------------------------------------
    if include_filter_sweep:
        sweep_size = "1080p" if "1080p" in sample_paths else target_sizes[0]
        img_sweep = load_image(sample_paths[sweep_size])
        h_s, w_s = img_sweep.shape[:2]
        sweep_workers = min(4, max(target_workers))

        for fname in AVAILABLE_FILTERS:
            done_steps += 1
            _notify(f"Filter sweep ({sweep_size}, p={sweep_workers}) | {fname}")

            seq_f_out, t_f_seq, std_f_seq = _time_sequential_runs(img_sweep, fname, repeat)
            save_image(seq_f_out, OUTPUT_DIR / f"filter_{sweep_size}_{fname}.png")

            rows.append({
                "size_label": sweep_size,
                "width": w_s,
                "height": h_s,
                "filter_name": fname,
                "mode": "sequential",
                "backend": "single",
                "workers": 1,
                "mean_time_s": round(t_f_seq, 6),
                "std_time_s": round(std_f_seq, 6),
                "speedup": 1.0,
                "efficiency": 1.0,
                "serialize_overhead_s": 0.0,
                "network_overhead_s": 0.0,
                "comm_overhead_s": 0.0,
                "bytes_transferred": 0,
                "notes": "filter_sweep",
            })

            _, t_f_par, std_f_par = _time_parallel_runs(
                img_sweep, fname, sweep_workers, "process", repeat
            )
            sp_fp = t_f_seq / t_f_par if t_f_par > 0 else 0.0
            rows.append({
                "size_label": sweep_size,
                "width": w_s,
                "height": h_s,
                "filter_name": fname,
                "mode": "parallel",
                "backend": "process",
                "workers": sweep_workers,
                "mean_time_s": round(t_f_par, 6),
                "std_time_s": round(std_f_par, 6),
                "speedup": round(sp_fp, 4),
                "efficiency": round(sp_fp / sweep_workers, 4),
                "serialize_overhead_s": 0.0,
                "network_overhead_s": 0.0,
                "comm_overhead_s": 0.0,
                "bytes_transferred": 0,
                "notes": "filter_sweep",
            })

            _, t_f_thr, std_f_thr = _time_parallel_runs(
                img_sweep, fname, sweep_workers, "thread", repeat
            )
            sp_ft = t_f_seq / t_f_thr if t_f_thr > 0 else 0.0
            rows.append({
                "size_label": sweep_size,
                "width": w_s,
                "height": h_s,
                "filter_name": fname,
                "mode": "threaded",
                "backend": "thread",
                "workers": sweep_workers,
                "mean_time_s": round(t_f_thr, 6),
                "std_time_s": round(std_f_thr, 6),
                "speedup": round(sp_ft, 4),
                "efficiency": round(sp_ft / sweep_workers, 4),
                "serialize_overhead_s": 0.0,
                "network_overhead_s": 0.0,
                "comm_overhead_s": 0.0,
                "bytes_transferred": 0,
                "notes": "filter_sweep",
            })

            _, t_f_dist, std_f_dist, fd_stats = _time_distributed_runs(
                img_sweep, fname, sweep_workers, repeat
            )
            sp_fd = t_f_seq / t_f_dist if t_f_dist > 0 else 0.0
            rows.append({
                "size_label": sweep_size,
                "width": w_s,
                "height": h_s,
                "filter_name": fname,
                "mode": "distributed",
                "backend": "tcp",
                "workers": sweep_workers,
                "mean_time_s": round(t_f_dist, 6),
                "std_time_s": round(std_f_dist, 6),
                "speedup": round(sp_fd, 4),
                "efficiency": round(sp_fd / sweep_workers, 4),
                "serialize_overhead_s": round(fd_stats.serialize_time_s, 6),
                "network_overhead_s": round(fd_stats.network_time_s, 6),
                "comm_overhead_s": round(fd_stats.comm_overhead_s, 6),
                "bytes_transferred": fd_stats.bytes_sent + fd_stats.bytes_recv,
                "notes": "filter_sweep",
            })

    write_csv_rows(rows, CSV_PATH)
    chart_paths = generate_all_charts(rows, amdahl_results, primary_filter=primary_filter)

    summary = {
        "hardware": _hardware_info(),
        "primary_filter": primary_filter,
        "sizes": target_sizes,
        "worker_counts": target_workers,
        "amdahl": amdahl_results,
        "charts": {k: str(v) for k, v in chart_paths.items()},
        "csv_path": str(CSV_PATH),
    }
    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if progress_callback is not None:
        progress_callback("Benchmark complete! Charts and CSV saved.", 1.0)
    else:
        print(f"[benchmark] Saved CSV -> {CSV_PATH}")
        print(f"[benchmark] Saved summary -> {SUMMARY_JSON_PATH}")
        for name, cpath in chart_paths.items():
            print(f"[benchmark] Chart '{name}' -> {cpath}")

    return {"rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# Matplotlib Chart Generation
# ---------------------------------------------------------------------------

def _filter_rows(
    rows: list[dict[str, Any]],
    *,
    filter_name: str | None = None,
    size_label: str | None = None,
    mode: str | None = None,
    notes_exclude: str | None = None,
    notes_only: str | None = None,
) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if filter_name is not None and r["filter_name"] != filter_name:
            continue
        if size_label is not None and r["size_label"] != size_label:
            continue
        if mode is not None and r["mode"] != mode:
            continue
        if notes_exclude is not None and r.get("notes") == notes_exclude:
            continue
        if notes_only is not None and r.get("notes") != notes_only:
            continue
        out.append(r)
    return out


def generate_all_charts(
    rows: list[dict[str, Any]],
    amdahl_results: dict[str, Any],
    primary_filter: str = "gaussian_blur",
) -> dict[str, Path]:
    """Generate all benchmark analysis figures into `results/charts/`."""
    ensure_dirs()
    plt.rcParams.update({
        "figure.dpi": 140,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    scaling_rows = _filter_rows(
        rows, filter_name=primary_filter, notes_exclude="filter_sweep"
    )
    sizes = list(dict.fromkeys(r["size_label"] for r in scaling_rows))
    if not sizes:
        return {}

    charts: dict[str, Path] = {}

    # 1. Execution Time vs Workers (grid over image sizes)
    n_sizes = len(sizes)
    cols = 2 if n_sizes > 1 else 1
    rows_grid = (n_sizes + 1) // 2
    fig, axes = plt.subplots(rows_grid, cols, figsize=(12, 4.4 * rows_grid), squeeze=False)
    mode_styles = {
        "parallel": ("ProcessPool (Parallel)", "#1f77b4", "o-"),
        "threaded": ("ThreadPool (GIL Demo)", "#ff7f0e", "s--"),
        "distributed": ("Distributed (TCP)", "#2ca02c", "^-"),
    }

    for idx, sz in enumerate(sizes):
        ax = axes[idx // cols][idx % cols]
        seq = _filter_rows(scaling_rows, size_label=sz, mode="sequential")
        if seq:
            t_seq = float(seq[0]["mean_time_s"])
            ax.axhline(t_seq, color="#d62728", linestyle=":", linewidth=2.0, label=f"Sequential ({t_seq:.3f}s)")

        for m, (label, color, fmt) in mode_styles.items():
            pts = sorted(_filter_rows(scaling_rows, size_label=sz, mode=m), key=lambda r: int(r["workers"]))
            if pts:
                xs = [int(r["workers"]) for r in pts]
                ys = [float(r["mean_time_s"]) for r in pts]
                ax.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=6, label=label)

        ax.set_title(f"{sz} ({scaling_rows[0]['filter_name']})")
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Mean Execution Time (s)")
        ax.legend(fontsize=8)

    for empty_idx in range(n_sizes, rows_grid * cols):
        axes[empty_idx // cols][empty_idx % cols].axis("off")

    fig.suptitle("Execution Time vs. Worker Count Across Image Resolutions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = CHARTS_DIR / "time_vs_workers.png"
    fig.savefig(p1)
    plt.close(fig)
    charts["time_vs_workers"] = p1

    # 2. Speedup vs Workers (with Ideal Line + Amdahl's Law)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    size_colors = {"512": "#9467bd", "1080p": "#1f77b4", "4K": "#ff7f0e", "8K": "#2ca02c"}

    for ax_idx, (mode_key, mode_title) in enumerate(
        [("parallel", "Parallel (ProcessPoolExecutor)"), ("distributed", "Distributed (TCP Coordinator-Worker)")]
    ):
        ax = axes[ax_idx]
        max_w = max(int(r["workers"]) for r in scaling_rows)
        ideal_x = np.linspace(1, max_w, 50)
        ax.plot(ideal_x, ideal_x, "k--", linewidth=1.8, label="Ideal Linear (S = p)")

        for sz in sizes:
            pts = sorted(_filter_rows(scaling_rows, size_label=sz, mode=mode_key), key=lambda r: int(r["workers"]))
            if pts:
                xs = [int(r["workers"]) for r in pts]
                ys = [float(r["speedup"]) for r in pts]
                ax.plot(xs, ys, "o-", color=size_colors.get(sz, None), linewidth=2.0, markersize=6, label=f"{sz}")

        ax.set_title(mode_title)
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Speedup (T_seq / T_p)")
        ax.legend(fontsize=9)

    fig.suptitle(f"Speedup Scaling vs. Ideal Linear ({primary_filter})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = CHARTS_DIR / "speedup_vs_workers.png"
    fig.savefig(p2)
    plt.close(fig)
    charts["speedup_vs_workers"] = p2

    # 3. Efficiency vs Workers
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax_idx, (mode_key, mode_title) in enumerate(
        [("parallel", "Parallel (ProcessPoolExecutor)"), ("distributed", "Distributed (TCP)")]
    ):
        ax = axes[ax_idx]
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.5, label="Ideal Efficiency (1.0)")
        for sz in sizes:
            pts = sorted(_filter_rows(scaling_rows, size_label=sz, mode=mode_key), key=lambda r: int(r["workers"]))
            if pts:
                xs = [int(r["workers"]) for r in pts]
                ys = [float(r["efficiency"]) for r in pts]
                ax.plot(xs, ys, "s-", color=size_colors.get(sz, None), linewidth=2.0, markersize=6, label=f"{sz}")
        ax.set_title(mode_title)
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Efficiency (Speedup / p)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=9)

    fig.suptitle(f"Parallel Efficiency vs. Worker Count ({primary_filter})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p3 = CHARTS_DIR / "efficiency_vs_workers.png"
    fig.savefig(p3)
    plt.close(fig)
    charts["efficiency_vs_workers"] = p3

    # 4. Sequential vs Parallel vs Threaded vs Distributed Bars
    best_w = min(4, max(int(r["workers"]) for r in scaling_rows))
    sweep_rows = _filter_rows(rows, notes_only="filter_sweep")
    has_sweep = bool(sweep_rows)
    fig, axes = plt.subplots(1, 2 if has_sweep else 1, figsize=(14 if has_sweep else 8, 5.2))
    if not has_sweep:
        axes = [axes]

    # Left panel: Across image sizes at p = best_w
    ax0 = axes[0]
    x = np.arange(len(sizes))
    width = 0.2
    modes_bar = [
        ("sequential", 1, "Sequential", "#d62728"),
        ("parallel", best_w, f"Parallel (p={best_w})", "#1f77b4"),
        ("threaded", best_w, f"Threaded GIL (p={best_w})", "#ff7f0e"),
        ("distributed", best_w, f"Distributed TCP (p={best_w})", "#2ca02c"),
    ]
    for i, (m, w_req, lbl, clr) in enumerate(modes_bar):
        vals = []
        for sz in sizes:
            match = [r for r in scaling_rows if r["size_label"] == sz and r["mode"] == m and int(r["workers"]) == w_req]
            vals.append(float(match[0]["mean_time_s"]) if match else 0.0)
        ax0.bar(x + (i - 1.5) * width, vals, width, label=lbl, color=clr)
    ax0.set_xticks(x)
    ax0.set_xticklabels(sizes)
    ax0.set_ylabel("Execution Time (s, log scale)")
    ax0.set_yscale("log")
    ax0.set_title(f"By Image Resolution ({primary_filter})")
    ax0.legend(fontsize=8)

    # Right panel: Across all 7 filters at 1080p
    if has_sweep:
        ax1 = axes[1]
        filters_present = list(dict.fromkeys(r["filter_name"] for r in sweep_rows))
        xf = np.arange(len(filters_present))
        sweep_w = max(int(r["workers"]) for r in sweep_rows)
        modes_sweep = [
            ("sequential", 1, "Sequential", "#d62728"),
            ("parallel", sweep_w, f"Parallel (p={sweep_w})", "#1f77b4"),
            ("threaded", sweep_w, f"Threaded (p={sweep_w})", "#ff7f0e"),
            ("distributed", sweep_w, f"Distributed (p={sweep_w})", "#2ca02c"),
        ]
        for i, (m, w_req, lbl, clr) in enumerate(modes_sweep):
            vals = []
            for fn in filters_present:
                match = [r for r in sweep_rows if r["filter_name"] == fn and r["mode"] == m and int(r["workers"]) == w_req]
                vals.append(float(match[0]["mean_time_s"]) if match else 0.0)
            ax1.bar(xf + (i - 1.5) * width, vals, width, label=lbl, color=clr)
        ax1.set_xticks(xf)
        ax1.set_xticklabels(filters_present, rotation=25, ha="right", fontsize=8)
        ax1.set_ylabel("Execution Time (s, log scale)")
        ax1.set_yscale("log")
        ax1.set_title(f"By Filter Operation (1080p, p={sweep_w})")
        ax1.legend(fontsize=8)

    fig.suptitle("Sequential vs. Parallel vs. Threaded vs. Distributed Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p4 = CHARTS_DIR / "mode_comparison_bars.png"
    fig.savefig(p4)
    plt.close(fig)
    charts["mode_comparison_bars"] = p4

    # 5. Distributed Communication & Serialization Overhead Breakdown
    fig, ax = plt.subplots(figsize=(9, 5))
    dist_best = []
    for sz in sizes:
        match = [r for r in scaling_rows if r["size_label"] == sz and r["mode"] == "distributed" and int(r["workers"]) == best_w]
        if match:
            dist_best.append(match[0])

    if dist_best:
        labels_d = [r["size_label"] for r in dist_best]
        ser_vals = np.array([float(r["serialize_overhead_s"]) for r in dist_best])
        net_vals = np.array([float(r["network_overhead_s"]) for r in dist_best])
        tot_vals = np.array([float(r["mean_time_s"]) for r in dist_best])
        comp_vals = np.maximum(0.0, tot_vals - ser_vals - net_vals)

        xd = np.arange(len(labels_d))
        ax.bar(xd, comp_vals, label="Worker Compute + Split/Reassemble", color="#2ca02c")
        ax.bar(xd, ser_vals, bottom=comp_vals, label="Pickle Serialization Overhead", color="#ff7f0e")
        ax.bar(xd, net_vals, bottom=comp_vals + ser_vals, label="TCP Network & Queue Overhead", color="#d62728")
        ax.set_xticks(xd)
        ax.set_xticklabels(labels_d)
        ax.set_ylabel("Time (s)")
        ax.set_title(f"Distributed TCP Time Breakdown (p={best_w}, {primary_filter})")
        ax.legend()

    fig.tight_layout()
    p5 = CHARTS_DIR / "distributed_overhead_breakdown.png"
    fig.savefig(p5)
    plt.close(fig)
    charts["distributed_overhead_breakdown"] = p5

    # 6. Amdahl's Law Fit vs Measured Speedup
    large_sizes = [sz for sz in ("4K", "8K") if sz in amdahl_results] or sizes[-1:]
    fig, axes = plt.subplots(1, len(large_sizes), figsize=(6.5 * len(large_sizes), 5), squeeze=False)
    for idx, sz in enumerate(large_sizes):
        ax = axes[0][idx]
        info = amdahl_results[sz]
        s_fit = float(info["parallel_serial_fraction"])
        p_fit = 1.0 - s_fit
        pts = sorted(_filter_rows(scaling_rows, size_label=sz, mode="parallel"), key=lambda r: int(r["workers"]))
        xs = [int(r["workers"]) for r in pts]
        ys = [float(r["speedup"]) for r in pts]

        max_w = max(xs) if xs else 8
        dense_x = np.linspace(1, max_w, 60)
        amdahl_y = [amdahl_speedup(p_fit, int(round(w)) if w == int(w) else w) for w in dense_x]  # type: ignore[arg-type]
        # Compute smoothly for continuous dense_x
        amdahl_y = [1.0 / (s_fit + p_fit / w) for w in dense_x]

        ax.plot(dense_x, dense_x, "k--", linewidth=1.5, label="Ideal Linear")
        ax.plot(dense_x, amdahl_y, "-", color="#1f77b4", linewidth=2.2, label=f"Amdahl Fit (s={s_fit:.3f}, p={p_fit:.3f})")
        ax.plot(xs, ys, "ro", markersize=8, label="Measured Parallel Speedup")
        ax.set_title(f"Amdahl's Law Analysis ({sz}, {primary_filter})")
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Speedup")
        ax.legend(fontsize=8)

    fig.tight_layout()
    p6 = CHARTS_DIR / "amdahl_analysis.png"
    fig.savefig(p6)
    plt.close(fig)
    charts["amdahl_analysis"] = p6

    return charts
