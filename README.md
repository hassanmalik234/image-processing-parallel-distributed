# Image Processing Using Sequential, Parallel, and Distributed Computing: A Performance Comparison

A complete, cross-platform Python university project comparing **Sequential**, **Single-Machine Parallel** (`ProcessPoolExecutor` vs. `ThreadPoolExecutor` GIL demonstration), and **Distributed TCP Coordinator–Worker** image processing across image resolutions from `512×512` up to `8K` (`7680×4320`).

---

## Key Features

- **Shared Pure-NumPy Filter Engine (`src/filters.py`)**
  All three execution modes execute identical math:
  1. `grayscale` — ITU-R BT.601 luminance conversion
  2. `gaussian_blur` — custom 2-D cache-blocked spatial convolution (`7×7`, no `cv2` blur shortcuts)
  3. `sobel_edges` — Sobel X/Y gradient magnitude with fixed theoretical scaling (zero tile seams)
  4. `sharpen` — `3×3` Laplacian-boost sharpening convolution
  5. `histogram_equalization` & `brightness_contrast` — exact 2-pass MapReduce global CDF equalization + affine linear contrast/brightness
  6. `pipeline` — multi-stage chained filters with automatic receptive-field halo accumulation
- **Three Execution Architectures**
  - **Sequential (`src/sequential.py`)**: Single-process baseline (`T_seq`).
  - **Parallel (`src/parallel.py`)**: Horizontal strip splitting with halo/overlap rows, `ProcessPoolExecutor` (bypasses GIL) and `ThreadPoolExecutor` (demonstrates GIL contention).
  - **Distributed (`src/distributed/`)**: TCP socket coordinator with binary length-prefixed framing (`pickle`), **dynamic work-stealing pull queue**, **fault tolerance** (crash & timeout reassignment), and separate logging of **serialization** vs. **network** overhead.
- **Pixel-Identical Correctness**: Automated `pytest` suite (`39 tests`) verifying pixel equivalence, dynamic load balancing, worker crash recovery, and timeout reassignment.
- **Benchmarking & Interactive Dashboard**: Automated CSV + JSON metrics, Amdahl's Law / Karp-Flatt analysis, 6 Matplotlib plots, CLI (`main.py`), and Streamlit web dashboard (`app/dashboard.py`).

---

## Project Structure

```text
project/
├── README.md
├── requirements.txt
├── main.py                              # Unified CLI entrypoint
├── src/
│   ├── __init__.py
│   ├── filters.py                       # 6 core NumPy operations + halo helpers
│   ├── sequential.py                    # Single-process baseline
│   ├── parallel.py                      # Strip/halo tiling + ProcessPool & ThreadPool
│   ├── benchmark.py                     # Full benchmark, Amdahl analysis & Matplotlib charts
│   ├── utils.py                         # I/O, synthetic generator, timer, CSV, Amdahl math
│   └── distributed/
│       ├── __init__.py
│       ├── protocol.py                  # Length-prefixed binary TCP framing + timing stats
│       ├── coordinator.py               # Dynamic pull queue, watchdog & fault tolerance
│       └── worker.py                    # Standalone/LAN TCP worker node
├── app/
│   └── dashboard.py                     # Interactive Streamlit UI
├── tests/
│   ├── test_filters.py
│   ├── test_parallel.py
│   └── test_distributed.py
├── data/sample_images/                  # Synthetic 512, 1080p, 4K, 8K PNG images
├── results/
│   ├── benchmark_results.csv
│   ├── benchmark_summary.json
│   ├── charts/                          # Generated Matplotlib PNG plots
│   └── output_images/                   # Sample filtered outputs
├── docs/
│   ├── architecture.md                  # Architecture & Mermaid diagrams
│   └── report.md                        # Full university report + 10 viva Q&As
└── scripts/
    ├── run_workers.bat / run_workers.sh # Start N persistent TCP workers
    └── run_all.bat / run_all.sh         # Run tests + CLI + full benchmark
```

---

## Setup (Windows, Linux, macOS)

Requires **Python 3.10+**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic sample images (512, 1080p, 4K, 8K)
python main.py --mode generate-samples
```

---

## Usage

### 1. Run Automated Tests
```bash
pytest -v
```

### 2. Command-Line Interface (`main.py`)
```bash
# Sequential baseline
python main.py --mode sequential --filter sobel_edges --input data/sample_images/synthetic_1080p.png

# Parallel (multiprocessing) with correctness check against sequential
python main.py --mode parallel --filter sobel_edges --workers 4 --input data/sample_images/synthetic_1080p.png --verify

# Parallel (threading - demonstrates Python GIL bottleneck)
python main.py --mode threaded --filter gaussian_blur --workers 4 --input data/sample_images/synthetic_1080p.png --verify

# Distributed (auto-spawns 4 local TCP worker processes)
python main.py --mode distributed --filter pipeline --workers 4 --input data/sample_images/synthetic_4K.png --verify

# Run full benchmark suite (generates CSV, JSON, and 6 charts)
python main.py --mode benchmark
```

### 3. Interactive Streamlit Dashboard
```bash
streamlit run app/dashboard.py
```
From the dashboard you can:
- Pick a synthetic sample (`512`, `1080p`, `4K`) or upload any PNG/JPG image.
- Select any of the 7 filter operations and adjust parameters (e.g., Gaussian kernel size & sigma).
- Run a single mode or **Compare All Modes (Side-by-Side)** with live timing, speedup, pixel-equivalence check, and distributed TCP telemetry.
- Click **Run Full Benchmark** or view existing benchmark tables, Amdahl's Law parameters, and charts.

---

## Running Distributed Mode Across Multiple Machines (LAN)

The coordinator listens on TCP so worker machines on the same Wi-Fi/Ethernet LAN can connect by IP and port.

1. **Find the Coordinator machine's LAN IP** (Machine A):
   - Windows: `ipconfig` (look for IPv4 Address, e.g. `192.168.1.10`)
   - Linux/macOS: `ip addr` or `ifconfig`

2. **Ensure TCP port `9000` is allowed** through Machine A's firewall for private/LAN traffic.

3. **Start Workers on Worker Machines (Machine B, Machine C, ...)** (or multiple terminals locally):
   ```bash
   # On each worker machine (replace 192.168.1.10 with Machine A's IP):
   python main.py --mode worker --host 192.168.1.10 --port 9000 --persistent
   ```
   Or launch `N` persistent local workers in one command:
   ```bat
   scripts\run_workers.bat 4 127.0.0.1 9000
   ```
   ```bash
   ./scripts/run_workers.sh 4 127.0.0.1 9000
   ```

4. **Start the Coordinator on Machine A**:
   ```bash
   python main.py --mode distributed --external-workers --host 0.0.0.0 --port 9000 --workers 4 --filter pipeline --input data/sample_images/synthetic_4K.png --verify
   ```
   Workers pull tiles dynamically from the coordinator's queue, and if any worker machine disconnects mid-job, its in-flight tile is automatically reassigned to healthy workers.

---

## Measured Benchmark Highlights

> **Note:** The summary table below reflects an earlier benchmark run. The canonical latest dataset used in the FYP Word report is [`results/benchmark_results.csv`](results/benchmark_results.csv) and [`results/benchmark_summary.json`](results/benchmark_summary.json).

Measured on an Intel Core i5-8265U (4 physical cores / 8 logical threads, 7.81 GB RAM, Windows 10, Python 3.12.16) running `gaussian_blur` (`7×7` kernel):

| Resolution | Sequential | Parallel (`p=4`) | Threaded GIL (`p=4`) | Distributed TCP (`p=4`) |
|---|---|---|---|---|
| `512×512` | `0.0566s` | `0.0256s` (`2.21x`) | `0.0786s` (`0.72x`) | `0.0377s` (`1.50x`) |
| `1080p` | `0.5992s` | `0.2838s` (`2.11x`) | `0.7089s` (`0.85x`) | `0.2729s` (`2.20x`) |
| `4K` | `1.8693s` | `1.1035s` (`1.69x`) | `2.4660s` (`0.76x`) | `1.0653s` (`1.75x`) |
| `8K` | `8.7588s` | `4.6804s` (`1.87x`) | `13.6777s` (`0.64x`) | `4.4056s` (`1.99x`) |

### Generated Charts
![Execution Time vs Workers](results/charts/time_vs_workers.png)
![Speedup vs Workers](results/charts/speedup_vs_workers.png)
![Mode Comparison](results/charts/mode_comparison_bars.png)
![Distributed Overhead Breakdown](results/charts/distributed_overhead_breakdown.png)

Full analysis, Amdahl's Law modeling, and **10 viva questions & answers** are documented in [`docs/report.md`](docs/report.md) and [`docs/architecture.md`](docs/architecture.md).

---

## Documentation

- **FYP-Style Word Report:** [`docs/PDC_Project_Report.docx`](docs/PDC_Project_Report.docx) (39 pages, blank Page 1, auto-updated TOC/LOF/LOT, strict B&W formatting, 16 embedded 300-DPI greyscale figures, 20 tables, IEEE references)
- **Running Project Log:** [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md)
- **Report Builder & Figure Scripts:** [`docs/report_builder/`](docs/report_builder/)

To regenerate the figures, rebuild the Word document, and update TOC/LOF/LOT fields via Microsoft Word COM:

```powershell
.venv\Scripts\python.exe docs\report_builder\make_figures.py
.venv\Scripts\python.exe docs\report_builder\build_report.py
.venv\Scripts\python.exe docs\report_builder\update_fields.py
.venv\Scripts\python.exe docs\report_builder\verify_report.py
```
