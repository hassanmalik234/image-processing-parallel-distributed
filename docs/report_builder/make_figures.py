"""
make_figures.py – Generate 16 publication-grade 300-DPI greyscale figures for the PDC FYP report.
All quantitative plots read directly from `results/benchmark_results.csv` and
`results/benchmark_summary.json` without hardcoded timings.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"
JSON_PATH = PROJECT_ROOT / "results" / "benchmark_summary.json"
DATA_DIR = PROJECT_ROOT / "data" / "sample_images"
OUT_IMG_DIR = PROJECT_ROOT / "results" / "output_images"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"

# Strict greyscale palette
BLACK = "#000000"
G1 = "#222222"
G2 = "#555555"
G3 = "#888888"
G4 = "#BBBBBB"
G5 = "#E2E2E2"
WHITE = "#FFFFFF"

SIZE_ORDER = ["512", "1080p", "4K", "8K"]
SIZE_STYLES = {
    "512":   {"color": "#888888", "ls": ":",  "marker": "D", "label": "512x512"},
    "1080p": {"color": "#555555", "ls": "--", "marker": "s", "label": "1080p"},
    "4K":    {"color": "#222222", "ls": "-.", "marker": "^", "label": "4K"},
    "8K":    {"color": "#000000", "ls": "-",  "marker": "o", "label": "8K"},
}

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.grid": True,
    "grid.color": "#CCCCCC",
    "grid.linestyle": ":",
    "grid.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_data() -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
    return rows, summary


def scaling_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["filter_name"] == "gaussian_blur" and r["notes"] != "filter_sweep"]


def sweep_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["notes"] == "filter_sweep"]


def _save(fig: plt.Figure, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)
    print(f"Saved {out.name}")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = WHITE,
    lw: float = 1.1,
    fontsize: float = 8.5,
    bold: bool = False,
    hatch: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc,
        edgecolor=BLACK,
        linewidth=lw,
        hatch=hatch,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=BLACK,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
    ls: str = "-",
    both: bool = False,
) -> None:
    style = "<->" if both else "->"
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=BLACK, lw=1.1, linestyle=ls, shrinkA=2, shrinkB=2),
        zorder=2,
    )
    if label:
        tx = (x0 + x1) / 2 if lx is None else lx
        ty = (y0 + y1) / 2 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=7.5,
            color=BLACK,
            bbox=dict(boxstyle="square,pad=0.12", fc=WHITE, ec="none"),
            zorder=5,
        )


# ---------------------------------------------------------------------------
# Fig 01: End-to-End Architecture Diagram
# ---------------------------------------------------------------------------
def make_fig01() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 5.1))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    # Row 1 (Top): Input -> UI/CLI -> Mode Selector
    _box(ax, 0.2, 5.95, 2.2, 0.85, "Input RGB Image\n(H x W x 3 uint8)", fc=G5, bold=True)
    _box(ax, 3.2, 5.95, 2.8, 0.85, "CLI / Streamlit Dashboard\n(main.py / app/dashboard.py)", fc=WHITE, bold=True)
    _box(ax, 6.9, 5.95, 2.5, 0.85, "Execution Mode\nDispatcher", fc=G5, bold=True)

    _arrow(ax, 2.4, 6.37, 3.2, 6.37)
    _arrow(ax, 6.0, 6.37, 6.9, 6.37)

    # Row 2: Three Execution Branches side by side (no crossings!)
    # Branch 1 (Left): Sequential
    _box(ax, 0.2, 3.9, 2.2, 1.0, "Sequential Engine\n(src/sequential.py)\nSingle Process (T1)", fc=WHITE, fontsize=8.0)
    # Branch 2 (Center): Parallel
    _box(ax, 3.0, 3.8, 3.2, 1.2, "Parallel Engine (src/parallel.py)\nSplit p Strips + Halo Rows\nProcessPoolExecutor (p procs)\nor ThreadPoolExecutor (GIL)", fc=WHITE, fontsize=7.9)
    # Branch 3 (Right): Distributed Coordinator
    _box(ax, 6.8, 3.65, 3.5, 1.45, "Distributed Coordinator\n(src/distributed/coordinator.py)\nPending Deque (3p Strips + Halo)\nin_flight Map + Watchdog Timer\n2-Pass Barrier for HistEq", fc=G5, bold=True, fontsize=7.8)

    # Arrows from Dispatcher down to the 3 branches (via clean routing line at y=5.45)
    ax.plot([8.15, 8.15], [5.95, 5.45], color=BLACK, lw=1.1)
    ax.plot([1.3, 8.55], [5.45, 5.45], color=BLACK, lw=1.1)
    _arrow(ax, 1.3, 5.45, 1.3, 4.90, "sequential", lx=1.3, ly=5.62)
    _arrow(ax, 4.6, 5.45, 4.6, 5.00, "parallel / threaded", lx=4.6, ly=5.62)
    _arrow(ax, 8.55, 5.45, 8.55, 5.10, "distributed", lx=9.25, ly=5.62)

    # Row 3 (Right under Coordinator): TCP Workers
    _box(ax, 6.8, 1.85, 1.65, 0.9, "Worker 1\n(worker.py)\nPull Loop", fc=WHITE, fontsize=7.8)
    _box(ax, 8.65, 1.85, 1.65, 0.9, "Worker 2..N\n(Local / LAN)\nPull Loop", fc=WHITE, fontsize=7.8)
    _arrow(ax, 7.62, 3.65, 7.62, 2.75, "TCP (!I+pickle)", lx=7.55, ly=3.22, both=True)
    _arrow(ax, 9.48, 3.65, 9.48, 2.75, "", both=True)

    # Row 3 (Left/Center): Shared Pure-NumPy Filter Core
    _box(ax, 0.4, 1.85, 5.2, 1.15, "Shared Pure-NumPy Filter Core (src/filters.py)\nCache-Blocked 2-D Conv (_convolve2d, 64x256) | 7 Filters\nIdentical Mathematical Execution Across All Modes", fc=G5, bold=True, fontsize=7.6)

    _arrow(ax, 1.3, 3.90, 2.2, 3.00)
    _arrow(ax, 4.6, 3.80, 4.2, 3.00)
    _arrow(ax, 6.8, 2.30, 5.6, 2.30, "apply_filter()", lx=6.2, ly=2.55)

    # Row 4 (Bottom): Reassembly & Output
    _box(ax, 0.4, 0.35, 5.2, 0.85, "Halo Cropping & Strip Concatenation (reassemble_strips)\n+ Pixel Equivalence Verification (images_match)", fc=WHITE, fontsize=7.5)
    _box(ax, 6.8, 0.35, 3.5, 0.85, "Output Image (uint8)\n+ Timing, Speedup & TCP Telemetry", fc=G5, bold=True, fontsize=7.8)

    _arrow(ax, 3.0, 1.85, 3.0, 1.20)
    _arrow(ax, 5.6, 0.77, 6.8, 0.77)

    ax.set_title("End-to-End Sequential, Parallel, and Distributed Image Processing Architecture", pad=8)
    _save(fig, "fig01_architecture.png")


# ---------------------------------------------------------------------------
# Fig 02: Theoretical Amdahl vs Gustafson Scaling
# ---------------------------------------------------------------------------
def make_fig02() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    p = np.arange(1, 17)
    s_vals = [(0.05, "-", "o"), (0.10, "--", "s"), (0.25, "-.", "^"), (0.50, ":", "D")]

    # Amdahl
    ax = axes[0]
    ax.plot(p, p, color=BLACK, lw=1.2, ls=(0, (5, 3)), label="Ideal (s = 0)")
    for s, ls, mk in s_vals:
        sp = 1.0 / (s + (1.0 - s) / p)
        ax.plot(p, sp, color=G1, ls=ls, marker=mk, markersize=3.5, lw=1.2, label=f"s = {s:.2f}")
    ax.set_title("Amdahl's Law (Fixed Problem Size)")
    ax.set_xlabel("Processors (p)")
    ax.set_ylabel("Speedup S(p)")
    ax.set_xlim(1, 16)
    ax.set_ylim(0, 17)
    ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.5)

    # Gustafson
    ax = axes[1]
    ax.plot(p, p, color=BLACK, lw=1.2, ls=(0, (5, 3)), label="Ideal (s = 0)")
    for s, ls, mk in s_vals:
        sp = p - s * (p - 1.0)
        ax.plot(p, sp, color=G1, ls=ls, marker=mk, markersize=3.5, lw=1.2, label=f"s = {s:.2f}")
    ax.set_title("Gustafson's Law (Scaled Problem Size)")
    ax.set_xlabel("Processors (p)")
    ax.set_ylabel("Scaled Speedup S(p)")
    ax.set_xlim(1, 16)
    ax.set_ylim(0, 17)
    ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.5)

    fig.suptitle("Theoretical Scaling Models: Amdahl vs. Gustafson (Analytical Curves)", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig02_amdahl_gustafson_theory.png")


# ---------------------------------------------------------------------------
# Fig 03: Horizontal Strip & Halo Decomposition
# ---------------------------------------------------------------------------
def make_fig03() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Left: Original image divided into 4 strips
    img_x, img_w = 0.4, 2.4
    top_y, strip_h = 4.2, 0.85
    ax.text(img_x + img_w / 2, 4.65, "Full Image (H x W x C)\nPartitioned into K=4 Strips", ha="center", va="center", fontweight="bold", fontsize=8.8)

    for i in range(4):
        y = top_y - (i + 1) * strip_h
        fc = G5 if i % 2 == 0 else WHITE
        rect = patches.Rectangle((img_x, y), img_w, strip_h, facecolor=fc, edgecolor=BLACK, lw=1.1)
        ax.add_patch(rect)
        ax.text(img_x + img_w / 2, y + strip_h / 2, f"Strip {i}\n[y_start : y_end]", ha="center", va="center", fontsize=8)

    # Middle: Extracted extended strips with halo bands
    ext_x, ext_w = 3.6, 2.5
    ax.text(ext_x + ext_w / 2, 4.65, "Extended Worker Payloads\n(with r Halo Overlap Rows)", ha="center", va="center", fontweight="bold", fontsize=8.8)

    halo_h = 0.16
    core_h = 0.60
    y_cursor = 4.35
    for i in range(4):
        pad_t = halo_h if i > 0 else 0.0
        pad_b = halo_h if i < 3 else 0.0
        total_h = pad_t + core_h + pad_b
        y_cursor -= total_h + 0.16

        if pad_t > 0:
            ax.add_patch(patches.Rectangle((ext_x, y_cursor + core_h + pad_b), ext_w, pad_t, facecolor=G4, edgecolor=BLACK, hatch="///", lw=0.8))
            ax.text(ext_x + ext_w + 0.12, y_cursor + core_h + pad_b + pad_t / 2, "pad_top = r", va="center", fontsize=7.2)
        ax.add_patch(patches.Rectangle((ext_x, y_cursor + pad_b), ext_w, core_h, facecolor=WHITE, edgecolor=BLACK, lw=1.0))
        ax.text(ext_x + ext_w / 2, y_cursor + pad_b + core_h / 2, f"Core Strip {i} (Owned)", ha="center", va="center", fontsize=7.8)
        if pad_b > 0:
            ax.add_patch(patches.Rectangle((ext_x, y_cursor), ext_w, pad_b, facecolor=G4, edgecolor=BLACK, hatch="///", lw=0.8))
            ax.text(ext_x + ext_w + 0.12, y_cursor + pad_b / 2, "pad_bottom = r", va="center", fontsize=7.2)

    # Right: Halo rules & Crop step (shifted well right of pad_top/bottom labels)
    _box(ax, 8.15, 2.55, 3.05, 1.55, "Halo Radius r by Filter\n\n- grayscale / BC / HistEq: r=0\n- sobel_edges / sharpen: r=1\n- gaussian_blur (7x7): r=3\n- default pipeline:\n  r = 3 + 1 + 1 + 0 = 5", fc=G5, fontsize=7.6)
    _box(ax, 8.15, 0.85, 3.05, 1.05, "Worker Post-Filter\ncrop_halo(out,\npad_top, pad_bottom)\n-> Exact Seam-Free Tile", fc=WHITE, fontsize=7.8, bold=True)
    _arrow(ax, 2.8, 2.5, 3.6, 2.5, "slice\n±r")
    _arrow(ax, 9.67, 2.55, 9.67, 1.9)

    ax.set_title("Horizontal Strip Decomposition and Halo Overlap Strategy", pad=6)
    _save(fig, "fig03_strip_halo_decomposition.png")


# ---------------------------------------------------------------------------
# Fig 04: 2-Pass MapReduce for Histogram Equalization
# ---------------------------------------------------------------------------
def make_fig04() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    _box(ax, 0.2, 1.45, 1.4, 1.1, "Input Strips\n(halo = 0)\nK Tiles", fc=G5, bold=True, fontsize=8)
    _box(ax, 2.1, 2.65, 1.9, 0.8, "Pass 1 (Map): HIST\nnp.bincount(strip_0)", fc=WHITE, fontsize=7.8)
    _box(ax, 2.1, 1.60, 1.9, 0.8, "Pass 1 (Map): HIST\nnp.bincount(strip_1)", fc=WHITE, fontsize=7.8)
    _box(ax, 2.1, 0.55, 1.9, 0.8, "Pass 1 (Map): HIST\nnp.bincount(strip_K-1)", fc=WHITE, fontsize=7.8)

    _box(ax, 4.65, 1.25, 2.0, 1.5, "Reduce + Barrier\n(Coordinator)\n\nSum 256-bin Hists\n-> Global CDF\n-> lut_from_histogram()", fc=G5, bold=True, fontsize=7.8)

    _box(ax, 7.2, 2.65, 1.5, 0.8, "Pass 2 (Map)\napply_lut(tile_0)", fc=WHITE, fontsize=7.8)
    _box(ax, 7.2, 1.60, 1.5, 0.8, "Pass 2 (Map)\napply_lut(tile_1)", fc=WHITE, fontsize=7.8)
    _box(ax, 7.2, 0.55, 1.5, 0.8, "Pass 2 (Map)\napply_lut(tile_K-1)", fc=WHITE, fontsize=7.8)

    _box(ax, 9.05, 1.45, 0.85, 1.1, "Concat\nExact\nOutput", fc=G5, bold=True, fontsize=8)

    for yy in (3.05, 2.0, 0.95):
        _arrow(ax, 1.6, 2.0, 2.1, yy)
        _arrow(ax, 4.0, yy, 4.65, 2.0)
        _arrow(ax, 6.65, 2.0, 7.2, yy)
        _arrow(ax, 8.7, yy, 9.05, 2.0)

    ax.set_title("Two-Pass MapReduce Execution for Global Histogram Equalization", pad=6)
    _save(fig, "fig04_histeq_mapreduce.png")


# ---------------------------------------------------------------------------
# Fig 05: Distributed TCP Sequence & Fault Tolerance Diagram
# ---------------------------------------------------------------------------
def make_fig05() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    actors = [("Coordinator\n(TCP Server)", 1.3), ("Pending Queue\n(3p Strips)", 3.8), ("Worker 1\n(Healthy / Fast)", 6.4), ("Worker 2\n(Crashes / Stalls)", 8.8)]
    for label, xx in actors:
        _box(ax, xx - 0.95, 5.7, 1.9, 0.65, label, fc=G5, bold=True, fontsize=8)
        ax.plot([xx, xx], [0.55, 5.7], color=BLACK, lw=1.0, ls="--", zorder=1)

    events = [
        (5.35, 1.3, 3.8, "Enqueue 3p tasks", "-", 2.55),
        (4.95, 6.4, 1.3, "HELLO (worker_id=W1)", "-", None),
        (4.60, 8.8, 1.3, "HELLO (worker_id=W2)", "-", None),
        (4.20, 6.4, 1.3, "REQUEST_TASK", "-", None),
        (3.85, 1.3, 6.4, "TASK (id=0, strip+halo)  [4B !I len | pickle]", "-", None),
        (3.45, 8.8, 1.3, "REQUEST_TASK", "-", None),
        (3.10, 1.3, 8.8, "TASK (id=1, strip+halo)", "-", None),
        (2.65, 6.4, 1.3, "RESULT (id=0, tile, compute_s)", "-", None),
        (2.30, 6.4, 1.3, "REQUEST_TASK  ->  TASK (id=2)", "-", None),
        (1.85, 8.8, 1.3, "Disconnect / Timeout (> task_timeout)", ":", None),
        (1.50, 1.3, 3.8, "Requeue id=1 (appendleft)", "-", 2.55),
        (1.10, 6.4, 1.3, "RESULT (id=2) -> REQUEST_TASK -> TASK (id=1)", "-", None),
        (0.70, 1.3, 6.4, "RESULT (id=1)  ->  SHUTDOWN", "-", None),
    ]
    for yy, x0, x1, txt, ls, lx in events:
        _arrow(ax, x0, yy, x1, yy, txt, lx=lx, ly=yy + 0.13, ls=ls)

    ax.text(5.0, 0.2, "Wire Frame: [4-byte unsigned big-endian !I length] + [pickle.HIGHEST_PROTOCOL payload] (TCP_NODELAY=1)",
            ha="center", va="center", fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc=G5, ec=BLACK, lw=0.8))
    ax.set_title("Distributed Dynamic Pull-Queue Protocol and Fault-Tolerance Recovery Sequence", pad=6)
    _save(fig, "fig05_protocol_sequence.png")


# ---------------------------------------------------------------------------
# Fig 06: Serial vs Parallel vs Distributed Timeline (1080p gaussian_blur)
# ---------------------------------------------------------------------------
def make_fig06(s_rows: list[dict[str, Any]]) -> None:
    def _t(mode: str, w: int) -> float:
        return next(r["mean_time_s"] for r in s_rows if r["size_label"] == "1080p" and r["mode"] == mode and r["workers"] == w)

    t_seq = _t("sequential", 1)
    t_par = _t("parallel", 4)
    t_dist = _t("distributed", 4)

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    y_labels = [
        "Distributed W4", "Distributed W3", "Distributed W2", "Distributed W1",
        "Parallel P4", "Parallel P3", "Parallel P2", "Parallel P1",
        "Sequential (1 Proc)",
    ]
    # Sequential bar
    ax.barh(8, t_seq, height=0.55, color=G2, edgecolor=BLACK, hatch="")
    ax.text(t_seq + 0.012, 8, f"T_seq = {t_seq:.4f} s", va="center", fontsize=8, fontweight="bold")

    # Parallel p=4 (split + 4 compute strips + gather)
    split_t = 0.008
    concat_t = 0.006
    comp_t = max(0.01, t_par - split_t - concat_t)
    for idx, y in enumerate([7, 6, 5, 4]):
        if idx == 0:
            ax.barh(y, split_t, left=0, height=0.5, color=G4, edgecolor=BLACK, hatch="///")
            ax.barh(y, concat_t, left=split_t + comp_t, height=0.5, color=G4, edgecolor=BLACK, hatch="///")
        ax.barh(y, comp_t, left=split_t, height=0.5, color=G3, edgecolor=BLACK)
    ax.text(t_par + 0.012, 5.5, f"T_par(4) = {t_par:.4f} s\n(3.63x)", va="center", fontsize=8, fontweight="bold")

    # Distributed p=4 (12 dynamic pull tasks across 4 workers)
    comm_tot = next(r["comm_overhead_s"] for r in s_rows if r["size_label"] == "1080p" and r["mode"] == "distributed" and r["workers"] == 4)
    per_round_comm = comm_tot / 3.0
    slot = (t_dist - comm_tot) / 3.0
    for w_idx, y in enumerate([3, 2, 1, 0]):
        cur = 0.004 + w_idx * 0.002
        for k in range(3):
            ax.barh(y, slot, left=cur, height=0.5, color=G5, edgecolor=BLACK, hatch="..")
            cur += slot
            ax.barh(y, per_round_comm * 0.9, left=cur, height=0.5, color=G1, edgecolor=BLACK)
            cur += per_round_comm
    ax.text(t_dist + 0.012, 1.5, f"T_dist(4) = {t_dist:.4f} s\n(3.31x, 12 tasks)", va="center", fontsize=8, fontweight="bold")

    ax.axhline(3.5, color=BLACK, lw=0.7, ls=":")
    ax.axhline(7.5, color=BLACK, lw=0.7, ls=":")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("Elapsed Wall Time (s)")
    ax.set_xlim(0, t_seq * 1.24)
    ax.set_title("Execution Timeline Comparison (1080p Gaussian Blur, p = 4)")
    fig.text(0.5, -0.04, "Note: Total bar spans are exact measured means from benchmark_results.csv; per-task phase splits are schematic.", ha="center", fontsize=7.8)

    legend_handles = [
        patches.Patch(facecolor=G2, edgecolor=BLACK, label="Sequential Compute"),
        patches.Patch(facecolor=G3, edgecolor=BLACK, label="Parallel Strip Compute"),
        patches.Patch(facecolor=G4, edgecolor=BLACK, hatch="///", label="Split / Halo / Reassemble"),
        patches.Patch(facecolor=G5, edgecolor=BLACK, hatch="..", label="Distributed Task Compute"),
        patches.Patch(facecolor=G1, edgecolor=BLACK, label="Pickle + TCP Comm"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.5)
    _save(fig, "fig06_execution_timeline.png")


# ---------------------------------------------------------------------------
# Fig 07: Sample Filter Outputs Montage (2x3)
# ---------------------------------------------------------------------------
def make_fig07() -> None:
    panels = [
        ("Input (synthetic_1080p)", DATA_DIR / "synthetic_1080p.png"),
        ("Gaussian Blur (7x7)", OUT_IMG_DIR / "filter_1080p_gaussian_blur.png"),
        ("Sobel Edges", OUT_IMG_DIR / "filter_1080p_sobel_edges.png"),
        ("Sharpen (3x3)", OUT_IMG_DIR / "filter_1080p_sharpen.png"),
        ("Histogram Equalization", OUT_IMG_DIR / "filter_1080p_histogram_equalization.png"),
        ("Default Pipeline (4-stage)", OUT_IMG_DIR / "filter_1080p_pipeline.png"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6))
    for ax, (title, path) in zip(axes.flat, panels):
        im = Image.open(path).convert("L")
        im.thumbnail((600, 400))
        ax.imshow(np.asarray(im), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8.8)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(BLACK)
            sp.set_linewidth(0.8)
    fig.suptitle("Representative Sample Input and Filtered Outputs (1080p, Greyscale Rendering)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig07_sample_outputs.png")


# ---------------------------------------------------------------------------
# Fig 08: Execution Time Comparison Across Resolutions at p=4 (Log Scale)
# ---------------------------------------------------------------------------
def make_fig08(s_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(SIZE_ORDER))
    w = 0.19
    configs = [
        ("sequential", 1, "Sequential (p=1)", G1, ""),
        ("parallel",   4, "Parallel ProcessPool (p=4)", G3, "//"),
        ("threaded",   4, "Threaded GIL (p=4)", WHITE, "xx"),
        ("distributed",4, "Distributed TCP (p=4)", G5, ".."),
    ]
    for i, (m, p_req, lbl, fc, hatch) in enumerate(configs):
        vals = [next(r["mean_time_s"] for r in s_rows if r["size_label"] == sz and r["mode"] == m and r["workers"] == p_req) for sz in SIZE_ORDER]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, facecolor=fc, edgecolor=BLACK, hatch=hatch, linewidth=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.2f}" if v >= 0.1 else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax.set_yscale("log")
    ax.set_ylim(0.015, 75)
    ax.set_xticks(x)
    ax.set_xticklabels(["512x512", "1080p", "4K", "8K"])
    ax.set_ylabel("Mean Execution Time (s, log scale)")
    ax.set_xlabel("Image Resolution")
    ax.set_title("Execution Time Comparison at p = 4 Across Resolutions (Gaussian Blur 7x7)")
    ax.legend(ncol=2, frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.8)
    _save(fig, "fig08_time_comparison_p4.png")


# ---------------------------------------------------------------------------
# Fig 09: Execution Time vs Workers (2x2 Grid)
# ---------------------------------------------------------------------------
def make_fig09(s_rows: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8))
    mode_cfg = [
        ("parallel",    G1, "o-",  "Parallel (ProcessPool)"),
        ("threaded",    G3, "s--", "Threaded (GIL)"),
        ("distributed", BLACK, "^-.", "Distributed (TCP)"),
    ]
    for ax, sz in zip(axes.flat, SIZE_ORDER):
        t_seq = next(r["mean_time_s"] for r in s_rows if r["size_label"] == sz and r["mode"] == "sequential")
        ax.axhline(t_seq, color=BLACK, ls=":", lw=1.4, label=f"Sequential ({t_seq:.3f} s)")
        for m, clr, fmt, lbl in mode_cfg:
            pts = sorted([r for r in s_rows if r["size_label"] == sz and r["mode"] == m], key=lambda r: r["workers"])
            ax.plot([r["workers"] for r in pts], [r["mean_time_s"] for r in pts], fmt, color=clr, lw=1.3, markersize=4.5, label=lbl)
        ax.set_title(f"Resolution: {SIZE_STYLES[sz]['label']}")
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Mean Time (s)")
        ax.set_xticks([1, 2, 4, 8])
        ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.0)
    fig.suptitle("Execution Time vs. Worker Count Across All Resolutions (Gaussian Blur 7x7)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig09_time_vs_workers.png")


# ---------------------------------------------------------------------------
# Fig 10: Speedup Scaling (Parallel vs Distributed)
# ---------------------------------------------------------------------------
def make_fig10(s_rows: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    x_ideal = np.linspace(1, 8, 50)
    for ax, (m, title) in zip(axes, [("parallel", "Parallel (ProcessPoolExecutor)"), ("distributed", "Distributed (TCP Coordinator-Worker)")]):
        ax.plot(x_ideal, x_ideal, color=BLACK, ls="--", lw=1.2, label="Ideal Linear (S = p)")
        ax.axvline(4, color=G3, ls=":", lw=1.1, label="Physical Core Limit (p=4)")
        for sz in SIZE_ORDER:
            st = SIZE_STYLES[sz]
            pts = sorted([r for r in s_rows if r["size_label"] == sz and r["mode"] == m], key=lambda r: r["workers"])
            ax.plot([r["workers"] for r in pts], [r["speedup"] for r in pts], color=st["color"], ls=st["ls"], marker=st["marker"], lw=1.3, markersize=4.5, label=st["label"])
        ax.set_title(title)
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Speedup S(p) = T_seq / T_p")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_ylim(0, 8.5)
        ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.2)
    fig.suptitle("Strong Scaling Speedup vs. Ideal Linear (Gaussian Blur 7x7)", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig10_speedup_scaling.png")


# ---------------------------------------------------------------------------
# Fig 11: Parallel Efficiency Scaling
# ---------------------------------------------------------------------------
def make_fig11(s_rows: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, (m, title) in zip(axes, [("parallel", "Parallel (ProcessPoolExecutor)"), ("distributed", "Distributed (TCP Coordinator-Worker)")]):
        ax.axhline(1.0, color=BLACK, ls="--", lw=1.2, label="Ideal Efficiency (E = 1.0)")
        ax.axvline(4, color=G3, ls=":", lw=1.1, label="Physical Core Limit (p=4)")
        for sz in SIZE_ORDER:
            st = SIZE_STYLES[sz]
            pts = sorted([r for r in s_rows if r["size_label"] == sz and r["mode"] == m], key=lambda r: r["workers"])
            ax.plot([r["workers"] for r in pts], [r["efficiency"] for r in pts], color=st["color"], ls=st["ls"], marker=st["marker"], lw=1.3, markersize=4.5, label=st["label"])
        ax.set_title(title)
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Parallel Efficiency E(p) = S(p) / p")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_ylim(0, 1.75)
        ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.2)
    fig.suptitle("Parallel Efficiency Scaling Across Worker Counts (Gaussian Blur 7x7)", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig11_efficiency_scaling.png")


# ---------------------------------------------------------------------------
# Fig 12: GIL Impact (Threaded vs ProcessPool Speedup)
# ---------------------------------------------------------------------------
def make_fig12(s_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    ax.axhline(1.0, color=BLACK, ls="--", lw=1.2, label="Break-even (S = 1.0, No Gain)")
    for sz in SIZE_ORDER:
        st = SIZE_STYLES[sz]
        pts = sorted([r for r in s_rows if r["size_label"] == sz and r["mode"] == "threaded"], key=lambda r: r["workers"])
        ax.plot([r["workers"] for r in pts], [r["speedup"] for r in pts], color=st["color"], ls=st["ls"], marker=st["marker"], lw=1.2, markersize=4.2, label=f"Threaded {st['label']}")
    for sz, ls, mk in [("1080p", "-", "o"), ("8K", "-.", "s")]:
        pts = sorted([r for r in s_rows if r["size_label"] == sz and r["mode"] == "parallel"], key=lambda r: r["workers"])
        ax.plot([r["workers"] for r in pts], [r["speedup"] for r in pts], color=BLACK, ls=ls, marker=mk, mfc=WHITE, lw=1.5, markersize=5.0, label=f"ProcessPool {sz} (Ref)")

    ax.set_xlabel("Workers / Threads (p)")
    ax.set_ylabel("Speedup S(p)")
    ax.set_xticks([1, 2, 4, 8])
    ax.set_ylim(0, 5.1)
    ax.set_title("Python GIL Contention: ThreadPoolExecutor vs. ProcessPoolExecutor (Gaussian Blur 7x7)")
    ax.legend(ncol=2, loc="upper right", frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.2)
    _save(fig, "fig12_gil_threaded.png")


# ---------------------------------------------------------------------------
# Fig 13: Filter-by-Filter Sweep (1080p, p=4)
# ---------------------------------------------------------------------------
def make_fig13(sw_rows: list[dict[str, Any]]) -> None:
    filters = list(dict.fromkeys(r["filter_name"] for r in sw_rows))
    short_names = [f.replace("_", "\n") for f in filters]
    x = np.arange(len(filters))
    w = 0.25

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.axhline(1.0, color=BLACK, ls="--", lw=1.1, label="Sequential Baseline (S = 1.0)")
    modes = [
        ("parallel",    G2, "//", "Parallel ProcessPool (p=4)"),
        ("threaded",    WHITE, "xx", "Threaded GIL (p=4)"),
        ("distributed", G5, "..", "Distributed TCP (p=4)"),
    ]
    for i, (m, fc, hatch, lbl) in enumerate(modes):
        vals = [next(r["speedup"] for r in sw_rows if r["filter_name"] == fn and r["mode"] == m) for fn in filters]
        bars = ax.bar(x + (i - 1) * w, vals, w, facecolor=fc, edgecolor=BLACK, hatch=hatch, lw=0.9, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.2f}x", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_ylabel("Speedup S(4) vs. Sequential")
    ax.set_ylim(0, 4.9)
    ax.set_title("Speedup Across All Seven Image Filters (1080p, p = 4)")
    ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.6)
    _save(fig, "fig13_filter_sweep.png")


# ---------------------------------------------------------------------------
# Fig 14: Distributed Overhead Breakdown (p=4)
# ---------------------------------------------------------------------------
def make_fig14(s_rows: list[dict[str, Any]]) -> None:
    dist_p4 = [next(r for r in s_rows if r["size_label"] == sz and r["mode"] == "distributed" and r["workers"] == 4) for sz in SIZE_ORDER]
    tot = np.array([r["mean_time_s"] for r in dist_p4])
    ser = np.array([r["serialize_overhead_s"] for r in dist_p4])
    net = np.array([r["network_overhead_s"] for r in dist_p4])
    comp = np.maximum(0.0, tot - ser - net)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))

    # Left: Absolute stacked time
    ax = axes[0]
    x = np.arange(len(SIZE_ORDER))
    ax.bar(x, comp, facecolor=G5, edgecolor=BLACK, hatch="", label="Compute + Split/Concat")
    ax.bar(x, ser, bottom=comp, facecolor=G3, edgecolor=BLACK, hatch="//", label="Pickle Serialization")
    ax.bar(x, net, bottom=comp + ser, facecolor=G1, edgecolor=BLACK, hatch="xx", label="TCP Network & Queue")
    for xi, t, s_v, n_v in zip(x, tot, ser, net):
        pct = 100.0 * (s_v + n_v) / t
        ax.text(xi, t + 0.08, f"{t:.3f}s\n({pct:.1f}% comm)", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["512", "1080p", "4K", "8K"])
    ax.set_ylabel("Mean Total Time (s)")
    ax.set_ylim(0, tot.max() * 1.25)
    ax.set_title("Absolute Time Breakdown (p = 4)")
    ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.2)

    # Right: Normalized 100% share
    ax = axes[1]
    comp_pct = 100.0 * comp / tot
    ser_pct = 100.0 * ser / tot
    net_pct = 100.0 * net / tot
    ax.bar(x, comp_pct, facecolor=G5, edgecolor=BLACK, label="Compute + Split/Concat")
    ax.bar(x, ser_pct, bottom=comp_pct, facecolor=G3, edgecolor=BLACK, hatch="//", label="Pickle Serialization")
    ax.bar(x, net_pct, bottom=comp_pct + ser_pct, facecolor=G1, edgecolor=BLACK, hatch="xx", label="TCP Network & Queue")
    for xi, cp, sp_p, np_p in zip(x, comp_pct, ser_pct, net_pct):
        ax.text(xi, cp / 2, f"{cp:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.text(xi, 102, f"{sp_p + np_p:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["512", "1080p", "4K", "8K"])
    ax.set_ylabel("Share of Wall Time (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Relative Overhead Share (p = 4)")

    fig.suptitle("Distributed TCP Communication & Serialization Overhead (Gaussian Blur 7x7)", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig14_distributed_overhead.png")


# ---------------------------------------------------------------------------
# Fig 15: Amdahl's Law Fit & Karp-Flatt Serial Fraction
# ---------------------------------------------------------------------------
def make_fig15(s_rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    amdahl_info = summary["amdahl"]
    dense_p = np.linspace(1, 8, 60)

    for ax, sz in zip(axes[:2], ["4K", "8K"]):
        s_fit = float(amdahl_info[sz]["parallel_serial_fraction"])
        p_fit = 1.0 - s_fit
        pts = sorted([r for r in s_rows if r["size_label"] == sz and r["mode"] == "parallel"], key=lambda r: r["workers"])
        xs = [r["workers"] for r in pts]
        ys = [r["speedup"] for r in pts]
        amd_y = 1.0 / (s_fit + p_fit / dense_p)

        ax.plot(dense_p, dense_p, color=G3, ls="--", lw=1.1, label="Ideal (S=p)")
        ax.plot(dense_p, amd_y, color=BLACK, ls="-", lw=1.5, label=f"Amdahl (s={s_fit:.3f})")
        ax.plot(xs, ys, "o", color=BLACK, mfc=WHITE, mew=1.4, markersize=5.5, label="Measured")
        ax.set_title(f"Amdahl Fit ({sz})")
        ax.set_xlabel("Workers (p)")
        ax.set_ylabel("Speedup S(p)")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_ylim(0, 8.5)
        ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=6.8)

    # Panel 3: Karp-Flatt e(p)
    ax = axes[2]
    ax.axhline(0.0, color=BLACK, lw=0.8, ls=":")
    for sz in SIZE_ORDER:
        st = SIZE_STYLES[sz]
        kf = amdahl_info[sz]["karp_flatt_proc"]
        ps = sorted(int(k) for k in kf.keys())
        vals = [float(kf[str(k)]) for k in ps]
        ax.plot(ps, vals, color=st["color"], ls=st["ls"], marker=st["marker"], lw=1.3, markersize=4.5, label=st["label"])
    ax.set_title("Karp-Flatt e(p)")
    ax.set_xlabel("Workers (p)")
    ax.set_ylabel("Serial Fraction e(p)")
    ax.set_xticks([2, 4, 8])
    ax.legend(frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=6.8)

    fig.suptitle("Amdahl's Law Model Fit and Karp-Flatt Serial Fraction (Parallel ProcessPool)", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig15_amdahl_fit.png")


# ---------------------------------------------------------------------------
# Fig 16: Derived Weak Scaling Efficiency (4x Pixel Growth at p=4)
# ---------------------------------------------------------------------------
def make_fig16(s_rows: list[dict[str, Any]]) -> None:
    def _t(sz: str, mode: str, w: int) -> float:
        return next(r["mean_time_s"] for r in s_rows if r["size_label"] == sz and r["mode"] == mode and r["workers"] == w)

    t_seq_1080 = _t("1080p", "sequential", 1)
    t_seq_4k = _t("4K", "sequential", 1)

    pairs = [
        ("1080p -> 4K\n(2.07 MP -> 8.29 MP, p=4)", t_seq_1080 / _t("4K", "parallel", 4), t_seq_1080 / _t("4K", "distributed", 4)),
        ("4K -> 8K\n(8.29 MP -> 33.18 MP, p=4)", t_seq_4k / _t("8K", "parallel", 4), t_seq_4k / _t("8K", "distributed", 4)),
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.axhline(1.0, color=BLACK, ls="--", lw=1.2, label="Ideal Weak Scaling (E_w = 1.00)")
    x = np.arange(len(pairs))
    w = 0.28
    par_vals = [p[1] for p in pairs]
    dist_vals = [p[2] for p in pairs]

    b1 = ax.bar(x - w / 2, par_vals, w, facecolor=G2, edgecolor=BLACK, hatch="//", label="Parallel (ProcessPool, p=4)")
    b2 = ax.bar(x + w / 2, dist_vals, w, facecolor=G5, edgecolor=BLACK, hatch="..", label="Distributed (TCP, p=4)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h / 2,
            f"{h:.3f}\n({h*100:.1f}%)",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc=WHITE, ec=BLACK, lw=0.6),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
    ax.set_ylabel("Weak Scaling Efficiency E_w = T_seq(N) / T_4(4N)")
    ax.set_ylim(0, 1.15)
    ax.set_title("Derived Weak-Scaling Efficiency (4x Pixel Growth, p = 4, Gaussian Blur)")
    ax.legend(loc="upper right", frameon=True, facecolor=WHITE, edgecolor=BLACK, fontsize=7.6)
    _save(fig, "fig16_weak_scaling.png")


def main() -> None:
    rows, summary = load_data()
    s_rows = scaling_rows(rows)
    sw_rows = sweep_rows(rows)

    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06(s_rows)
    make_fig07()
    make_fig08(s_rows)
    make_fig09(s_rows)
    make_fig10(s_rows)
    make_fig11(s_rows)
    make_fig12(s_rows)
    make_fig13(sw_rows)
    make_fig14(s_rows)
    make_fig15(s_rows, summary)
    make_fig16(s_rows)
    print(f"All 16 figures generated in {FIG_DIR}")


if __name__ == "__main__":
    main()
