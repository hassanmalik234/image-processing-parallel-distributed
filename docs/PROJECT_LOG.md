# PDC Project – Running Log

## Session 1 (2026-12-06) — Phase 1: Project Inspection & Architecture Review

### Files Inspected
- Entrypoints & UI: `main.py`, `app/dashboard.py`
- Core engine: `src/filters.py`, `src/sequential.py`, `src/parallel.py`, `src/utils.py`, `src/benchmark.py`
- Distributed package: `src/distributed/__init__.py`, `src/distributed/protocol.py`, `src/distributed/coordinator.py`, `src/distributed/worker.py`
- Tests & scripts: `tests/test_filters.py`, `tests/test_parallel.py`, `tests/test_distributed.py`, `scripts/run_all.bat`, `scripts/run_all.sh`, `scripts/run_workers.bat`, `scripts/run_workers.sh`
- Results & docs: `results/benchmark_results.csv`, `results/benchmark_summary.json`, `README.md`, `docs/architecture.md`, `docs/report.md`, `HOW_TO_RUN.txt`, `requirements.txt`, `.gitignore`

### Architecture Summary
- **Workload:** 7 image-processing operations (`grayscale`, `gaussian_blur`, `sobel_edges`, `sharpen`, `histogram_equalization`, `brightness_contrast`, `pipeline`) implemented in pure NumPy (`float32`), anchored by cache-blocked 2-D spatial convolution (`_convolve2d`, `64x256` blocks).
- **Domain Decomposition:** Horizontal strip splitting (`split_image_strips`) with halo overlap rows (`r = 3` for `7x7` Gaussian blur, `r = 1` for Sobel/Sharpen, `r = 5` accumulated for default `pipeline`, `r = 0` for pointwise ops).
- **Global Operations:** `histogram_equalization` uses an exact 2-pass MapReduce (`HIST` partial 256-bin histograms -> global CDF/LUT at coordinator -> `LUT` mapping).
- **Execution Modes:**
  1. **Sequential (`src/sequential.py`)**: Single-process baseline (`T_seq`).
  2. **Parallel (`src/parallel.py`)**: `ProcessPoolExecutor` (bypasses GIL, static `p` strips) vs. `ThreadPoolExecutor` (demonstrates CPython GIL contention on fine-grained convolution loops).
  3. **Distributed (`src/distributed/`)**: TCP coordinator-worker cluster with 4-byte `!I` length-prefixed `pickle` framing (`TCP_NODELAY`), dynamic work-stealing pull queue (`3p` strips, `REQUEST_TASK`), `threading.Lock` + `Condition` synchronization, phase barriers, and watchdog/disconnect fault tolerance (`pending.appendleft`, `(phase_id, task_id)` deduplication).

### Canonical Benchmark Highlights (`results/benchmark_results.csv` & `results/benchmark_summary.json`)
Hardware: Intel Core i5-8265U (4 physical cores / 8 logical threads, 1.60 GHz base), 7.81 GB RAM, Windows 10 (`10.0.19045`), Python `3.12.16`, NumPy `2.5.5`. Primary filter: `gaussian_blur` (`7x7`).

| Size | Sequential | Parallel (`p=4`) | Threaded (`p=4`) | Distributed (`p=4`) | Best Measured |
|---|---|---|---|---|---|
| 512x512 | 0.0543 s | 0.0290 s (1.88x) | 0.0881 s (0.62x) | 0.0409 s (1.33x) | Parallel p=4 (1.88x) |
| 1080p | 0.7715 s | 0.2127 s (3.63x, E=0.907) | 1.6838 s (0.46x) | 0.2331 s (3.31x) | Parallel p=4 (3.63x) |
| 4K | 2.7616 s | 0.8979 s (3.08x) | 5.7300 s (0.48x) | 0.8090 s (3.41x) | Distributed p=8 (0.7183 s, 3.84x) |
| 8K | 12.2391 s | 3.7861 s (3.23x) | 21.8042 s (0.56x) | 3.5288 s (3.47x) | Distributed p=8 (2.7212 s, 4.50x) |

### Discrepancy Found
- `README.md` and `docs/report.md` contain benchmark tables and Amdahl fits from earlier runs (e.g., 1080p sequential `0.5992 s`, Amdahl `s ~ 0.37-0.50`) that differ from the latest `results/benchmark_results.csv` and `results/benchmark_summary.json` (generated at 07:01).
- **Decision:** Treat `results/benchmark_results.csv` and `results/benchmark_summary.json` as the sole canonical data source for the Word report.

---

## Session 1 (2026-12-06) — Phase 2: FYP-Style Word Report Generation

### Approved Configuration
- Running header: `Image Processing Using Sequential, Parallel and Distributed Computing`
- Figures: 300 DPI strict greyscale with hatches, markers, and line styles
- Data source: Existing `results/benchmark_results.csv` and `results/benchmark_summary.json` (no benchmark re-run)
- Legacy docs: Keep existing `README.md` / `docs/report.md` tables untouched, adding a Documentation section and canonical-CSV note in `README.md`

### Files Created & Updated
- `docs/PDC_Project_Report.docx` — Complete FYP-style Word report (**39 pages**, blank Page 1, TOC/LOF/LOT, 20 tables, 16 figures, 6 chapters, 24 IEEE references)
- `docs/figures/fig01_architecture.png` through `fig16_weak_scaling.png` — 16 greyscale 300-DPI figures plotted from `results/benchmark_results.csv` and `results/benchmark_summary.json`
- `docs/report_builder/requirements-docs.txt` — Report generation dependencies (`python-docx`, `pywin32`, `pymupdf`)
- `docs/report_builder/make_figures.py` — 300-DPI greyscale figure generator
- `docs/report_builder/data_loader.py` — Canonical CSV/JSON loader and derived metrics
- `docs/report_builder/docx_helpers.py` — Strict A4 B&W formatting & OOXML sanitizer
- `docs/report_builder/build_report.py` — Document content & structure generator
- `docs/report_builder/update_fields.py` — Microsoft Word COM TOC/LOF/LOT updater & PDF preview exporter
- `docs/report_builder/verify_report.py` — Programmatic OOXML verification & PyMuPDF visual page renderer
- `.gitignore` — Added `~$*.docx` exclusion
- `README.md` — Added `## Documentation` section and canonical CSV note

### Verification Results
- `pytest -q`: **39 passed in 16.43s**
- `verify_report.py`: **All 9 checks PASS** (A4 & margins, blank Page 1, running header & `Page X of Y` footer, strict `#000000` colors / zero shading / zero heading borders, justified body & bullet paragraphs, 20 Table Grid tables & 16 SEQ Figure captions, populated TOC/LOF/LOT fields, Calibri 11pt 1.15 spacing, canonical numbers verified)
- Word COM field update & PDF preview (`scratch/report_preview.pdf`): **39 pages**, visually inspected across Page 1, TOC, LOF, LOT, Abstract, Chapter 3 diagram, Chapter 5 tables/charts, and References.
