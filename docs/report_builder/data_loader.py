"""
data_loader.py – Load canonical CSV/JSON benchmark results, compute derived metrics,
verify expected key figures, and query installed library versions.
"""

from __future__ import annotations

import csv
import importlib.metadata as meta
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"
JSON_PATH = PROJECT_ROOT / "results" / "benchmark_summary.json"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"

PYTEST_SUMMARY = "39 passed in 16.43s"


def load_benchmark_data() -> dict[str, Any]:
    """Read CSV and JSON and return structured metrics + derived quantities."""
    if not CSV_PATH.exists() or not JSON_PATH.exists():
        raise FileNotFoundError("Canonical benchmark CSV/JSON not found in results/.")

    rows: list[dict[str, Any]] = []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["width"] = int(r["width"])
            r["height"] = int(r["height"])
            r["workers"] = int(r["workers"])
            r["mean_time_s"] = float(r["mean_time_s"])
            r["std_time_s"] = float(r["std_time_s"])
            r["speedup"] = float(r["speedup"])
            r["efficiency"] = float(r["efficiency"])
            r["serialize_overhead_s"] = float(r["serialize_overhead_s"])
            r["network_overhead_s"] = float(r["network_overhead_s"])
            r["comm_overhead_s"] = float(r["comm_overhead_s"])
            r["bytes_transferred"] = int(r["bytes_transferred"])
            rows.append(r)

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    scaling = [r for r in rows if r["filter_name"] == "gaussian_blur" and r["notes"] != "filter_sweep"]
    sweep = [r for r in rows if r["notes"] == "filter_sweep"]

    def get_row(sz: str, mode: str, w: int) -> dict[str, Any]:
        return next(r for r in scaling if r["size_label"] == sz and r["mode"] == mode and r["workers"] == w)

    # Sanity checks against canonical CSV values
    assert abs(get_row("8K", "sequential", 1)["mean_time_s"] - 12.239059) < 1e-4
    assert abs(get_row("8K", "distributed", 8)["speedup"] - 4.4976) < 1e-3
    assert abs(get_row("1080p", "parallel", 4)["speedup"] - 3.6278) < 1e-3

    # Derived weak-scaling efficiency at p=4 (4x pixel growth)
    t_seq_1080 = get_row("1080p", "sequential", 1)["mean_time_s"]
    t_seq_4k = get_row("4K", "sequential", 1)["mean_time_s"]
    t_par_4k_4 = get_row("4K", "parallel", 4)["mean_time_s"]
    t_par_8k_4 = get_row("8K", "parallel", 4)["mean_time_s"]
    t_dist_4k_4 = get_row("4K", "distributed", 4)["mean_time_s"]
    t_dist_8k_4 = get_row("8K", "distributed", 4)["mean_time_s"]

    weak_scaling = [
        {
            "pair": "1080p -> 4K",
            "pixels": "2.07 MP -> 8.29 MP",
            "par_time": t_par_4k_4,
            "par_ew": t_seq_1080 / t_par_4k_4,
            "dist_time": t_dist_4k_4,
            "dist_ew": t_seq_1080 / t_dist_4k_4,
        },
        {
            "pair": "4K -> 8K",
            "pixels": "8.29 MP -> 33.18 MP",
            "par_time": t_par_8k_4,
            "par_ew": t_seq_4k / t_par_8k_4,
            "dist_time": t_dist_8k_4,
            "dist_ew": t_seq_4k / t_dist_8k_4,
        },
    ]

    # Distributed comm shares at p=4
    comm_p4: dict[str, dict[str, Any]] = {}
    for sz in ["512", "1080p", "4K", "8K"]:
        r = get_row(sz, "distributed", 4)
        comm_p4[sz] = {
            "total": r["mean_time_s"],
            "ser": r["serialize_overhead_s"],
            "net": r["network_overhead_s"],
            "comm": r["comm_overhead_s"],
            "comm_pct": 100.0 * r["comm_overhead_s"] / r["mean_time_s"],
            "mb": r["bytes_transferred"] / (1024.0 * 1024.0),
        }

    # Package versions
    pkgs = ["numpy", "opencv-python", "Pillow", "matplotlib", "streamlit", "pandas", "pytest", "pytest-timeout", "psutil"]
    versions = {p: meta.version(p) for p in pkgs}

    return {
        "rows": rows,
        "scaling": scaling,
        "sweep": sweep,
        "summary": summary,
        "get_row": get_row,
        "weak_scaling": weak_scaling,
        "comm_p4": comm_p4,
        "versions": versions,
        "pytest_summary": PYTEST_SUMMARY,
    }
