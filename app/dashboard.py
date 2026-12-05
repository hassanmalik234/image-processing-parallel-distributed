"""
dashboard.py – Interactive Streamlit dashboard for comparing Sequential,
Parallel (ProcessPool vs ThreadPool GIL), and Distributed (TCP) image processing.

Run with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Ensure project root is importable when launched via `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmark import SUMMARY_JSON_PATH, run_full_benchmark
from src.distributed import run_distributed
from src.filters import AVAILABLE_FILTERS
from src.parallel import get_max_workers, run_parallel
from src.sequential import run_sequential
from src.utils import (
    CHARTS_DIR,
    CSV_PATH,
    ensure_sample_images,
    images_match,
    load_image,
)

st.set_page_config(
    page_title="Parallel & Distributed Image Processing",
    layout="wide",
)

st.title("Image Processing: Sequential vs. Parallel vs. Distributed")
st.caption(
    "Compare baseline sequential execution, multi-core multiprocessing, "
    "GIL-limited threading, and TCP coordinator-worker distributed execution."
)


def _load_sample_or_upload() -> tuple[np.ndarray, str]:
    samples = ensure_sample_images(["512", "1080p", "4K"])
    with st.sidebar:
        st.header("1. Input Image")
        source = st.radio("Source", ["Sample image", "Upload image"], horizontal=True)
        if source == "Upload image":
            uploaded = st.file_uploader("Upload PNG / JPG", type=["png", "jpg", "jpeg", "bmp"])
            if uploaded is not None:
                pil_img = Image.open(uploaded).convert("RGB")
                return np.ascontiguousarray(np.array(pil_img)), uploaded.name

        sample_choice = st.selectbox("Sample resolution", ["512", "1080p", "4K"], index=1)
        return load_image(samples[sample_choice]), f"synthetic_{sample_choice}.png"


img, img_label = _load_sample_or_upload()

with st.sidebar:
    st.header("2. Operation & Execution Mode")
    selected_filter = st.selectbox("Filter operation", AVAILABLE_FILTERS, index=2)

    filter_kwargs: dict = {}
    if selected_filter == "gaussian_blur":
        ksize = st.select_slider("Kernel size", options=[3, 5, 7, 9, 11], value=7)
        sigma = st.slider("Sigma", min_value=0.5, max_value=4.0, value=1.5, step=0.25)
        filter_kwargs = {"size": ksize, "sigma": sigma}
    elif selected_filter == "brightness_contrast":
        alpha = st.slider("Contrast (alpha)", 0.5, 2.5, 1.2, 0.1)
        beta = st.slider("Brightness (beta)", -80.0, 80.0, 20.0, 5.0)
        filter_kwargs = {"alpha": alpha, "beta": beta}

    mode_choice = st.selectbox(
        "Execution mode",
        [
            "Compare All Modes (Side-by-Side)",
            "Sequential",
            "Parallel (ProcessPool)",
            "Threaded (GIL Demo)",
            "Distributed (TCP)",
        ],
    )
    max_cpus = get_max_workers()
    workers = st.slider("Workers (p)", min_value=1, max_value=max_cpus, value=min(4, max_cpus))
    run_clicked = st.button("Run Filter", type="primary", use_container_width=True)

tab_live, tab_bench = st.tabs(["Interactive Runner", "Benchmark & Amdahl Analysis"])

with tab_live:
    st.subheader(f"Input: `{img_label}` — `{img.shape[1]}x{img.shape[0]}` px")

    if run_clicked:
        with st.spinner("Running image processing..."):
            seq_out, t_seq = run_sequential(img, selected_filter, repeat=1, **filter_kwargs)

            results_table: list[dict] = []
            display_out = seq_out
            dist_stats = None

            if mode_choice in ("Sequential", "Compare All Modes (Side-by-Side)"):
                results_table.append({
                    "Mode": "Sequential",
                    "Workers": 1,
                    "Time (s)": round(t_seq, 4),
                    "Speedup": "1.00x",
                    "Efficiency": "100.0%",
                    "Pixel Match": "Baseline (diff=0)",
                })

            if mode_choice in ("Parallel (ProcessPool)", "Compare All Modes (Side-by-Side)"):
                par_out, t_par = run_parallel(
                    img, selected_filter, workers=workers, backend="process", repeat=1, **filter_kwargs
                )
                ok, diff = images_match(seq_out, par_out)
                sp = t_seq / t_par if t_par > 0 else 0.0
                results_table.append({
                    "Mode": "Parallel (ProcessPool)",
                    "Workers": workers,
                    "Time (s)": round(t_par, 4),
                    "Speedup": f"{sp:.2f}x",
                    "Efficiency": f"{(sp / workers) * 100:.1f}%",
                    "Pixel Match": f"{'PASS' if ok else 'FAIL'} (max_diff={diff})",
                })
                display_out = par_out

            if mode_choice in ("Threaded (GIL Demo)", "Compare All Modes (Side-by-Side)"):
                thr_out, t_thr = run_parallel(
                    img, selected_filter, workers=workers, backend="thread", repeat=1, **filter_kwargs
                )
                ok, diff = images_match(seq_out, thr_out)
                sp = t_seq / t_thr if t_thr > 0 else 0.0
                results_table.append({
                    "Mode": "Threaded (GIL Demo)",
                    "Workers": workers,
                    "Time (s)": round(t_thr, 4),
                    "Speedup": f"{sp:.2f}x",
                    "Efficiency": f"{(sp / workers) * 100:.1f}%",
                    "Pixel Match": f"{'PASS' if ok else 'FAIL'} (max_diff={diff})",
                })
                if mode_choice == "Threaded (GIL Demo)":
                    display_out = thr_out

            if mode_choice in ("Distributed (TCP)", "Compare All Modes (Side-by-Side)"):
                dist_out, dist_stats = run_distributed(
                    img, selected_filter, workers=workers, host="127.0.0.1", port=0, verbose=False, **filter_kwargs
                )
                ok, diff = images_match(seq_out, dist_out)
                sp = t_seq / dist_stats.total_time_s if dist_stats.total_time_s > 0 else 0.0
                results_table.append({
                    "Mode": "Distributed (TCP)",
                    "Workers": dist_stats.workers_connected,
                    "Time (s)": round(dist_stats.total_time_s, 4),
                    "Speedup": f"{sp:.2f}x",
                    "Efficiency": f"{(sp / max(1, dist_stats.workers_connected)) * 100:.1f}%",
                    "Pixel Match": f"{'PASS' if ok else 'FAIL'} (max_diff={diff})",
                })
                if mode_choice == "Distributed (TCP)":
                    display_out = dist_out

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="Original Image", use_container_width=True)
        with col2:
            st.image(
                display_out,
                caption=f"Processed ({selected_filter} — {mode_choice})",
                use_container_width=True,
            )

        st.markdown("### Live Timing & Speedup")
        st.dataframe(pd.DataFrame(results_table), use_container_width=True, hide_index=True)

        if dist_stats is not None:
            st.markdown("### Distributed TCP Telemetry")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Compute Share", f"{dist_stats.compute_time_s:.3f}s")
            m2.metric("Serialize Overhead", f"{dist_stats.serialize_time_s:.3f}s")
            m3.metric("Network & Queue", f"{dist_stats.network_time_s:.3f}s")
            m4.metric(
                "Data Transferred",
                f"{(dist_stats.bytes_sent + dist_stats.bytes_recv) / (1024 * 1024):.2f} MB",
            )
            st.write("Dynamic task queue distribution per worker:", dist_stats.tasks_per_worker)
    else:
        st.image(img, caption="Preview of Selected Input Image", width=480)
        st.info("Choose a filter and mode on the left sidebar, then click **Run Filter**.")

with tab_bench:
    st.subheader("Benchmark Suite & Charts")
    bcol1, bcol2 = st.columns([1, 1])
    with bcol1:
        run_full_btn = st.button("Run Full Benchmark (512, 1080p, 4K, 8K)", type="primary")
    with bcol2:
        run_quick_btn = st.button("Run Quick Benchmark (512, 1080p, 4K)")

    if run_full_btn or run_quick_btn:
        prog_bar = st.progress(0.0)
        status_box = st.empty()

        def _cb(msg: str, frac: float) -> None:
            prog_bar.progress(frac)
            status_box.text(msg)

        if run_quick_btn:
            run_full_benchmark(
                sizes=["512", "1080p", "4K"],
                repeat=2,
                progress_callback=_cb,
            )
        else:
            run_full_benchmark(repeat=3, progress_callback=_cb)
        st.success("Benchmark finished and charts updated!")

    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        st.markdown("### Measured Benchmark Data (`results/benchmark_results.csv`)")
        st.dataframe(df, use_container_width=True, hide_index=True)

    if SUMMARY_JSON_PATH.exists():
        with open(SUMMARY_JSON_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
        st.markdown("### Amdahl's Law Fitted Serial Fraction (`s`)")
        amdahl_rows = []
        for sz, vals in summary.get("amdahl", {}).items():
            amdahl_rows.append({
                "Image Size": sz,
                "Fitted Serial Fraction (s)": vals["parallel_serial_fraction"],
                "Parallel Fraction (1 - s)": vals["parallel_fraction"],
                "Theoretical Max Speedup (1/s)": vals["max_theoretical_speedup_proc"],
                "Measured Speedups (Parallel)": str(vals["measured_proc_speedup"]),
            })
        if amdahl_rows:
            st.dataframe(pd.DataFrame(amdahl_rows), use_container_width=True, hide_index=True)

    chart_files = [
        ("Time vs. Workers", CHARTS_DIR / "time_vs_workers.png"),
        ("Speedup vs. Workers (Ideal vs Measured)", CHARTS_DIR / "speedup_vs_workers.png"),
        ("Efficiency vs. Workers", CHARTS_DIR / "efficiency_vs_workers.png"),
        ("Mode & Filter Comparison", CHARTS_DIR / "mode_comparison_bars.png"),
        ("Distributed Overhead Breakdown", CHARTS_DIR / "distributed_overhead_breakdown.png"),
        ("Amdahl's Law Analysis", CHARTS_DIR / "amdahl_analysis.png"),
    ]
    existing_charts = [(title, p) for title, p in chart_files if p.exists()]
    if existing_charts:
        st.markdown("### Generated Performance Charts")
        for i in range(0, len(existing_charts), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(existing_charts):
                    title, path = existing_charts[i + j]
                    with cols[j]:
                        st.image(str(path), caption=title, use_container_width=True)
    else:
        st.info("No benchmark charts found yet. Click a benchmark button above to generate them.")
