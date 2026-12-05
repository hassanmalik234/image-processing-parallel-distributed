# Image Processing Using Sequential, Parallel, and Distributed Computing: A Performance Comparison

**Technical Project Report**

---

## Abstract

Digital image processing frequently requires applying computationally intensive pixel-neighborhood operations (such as spatial convolution, edge detection, and multi-stage filter pipelines) to high-resolution images (`1080p`, `4K`, and `8K`). Sequential single-core execution quickly becomes a bottleneck as image pixel counts scale quadratically. This project implements six core image-processing operations in a shared pure-NumPy engine and evaluates three execution architectures: (1) **Sequential** single-process baseline, (2) **Parallel** single-machine execution comparing `ProcessPoolExecutor` against Python GIL-constrained `ThreadPoolExecutor`, and (3) **Distributed** multi-process execution over TCP sockets featuring a dynamic work-stealing task queue and automated fault recovery. Experiments across `512×512`, `1080p`, `4K`, and `8K` images on an Intel Core i5-8265U (4 physical cores / 8 logical threads) confirm 100% pixel-identical outputs (`max_diff = 0`) across all modes via halo-row border padding and two-pass MapReduce histogram equalization. Measured results demonstrate up to **2.21×** speedup at `512×512`, **2.20×** at `1080p`, **1.91×** at `4K`, and **2.06×** at `8K` for `gaussian_blur` (and **3.75×–4.23×** in single-pass 1080p comparisons, **2.71×** on chained `pipeline`), while `ThreadPoolExecutor` degrades to **0.45×** at 8 threads on `8K` due to Python GIL contention. Finally, Amdahl's Law modeling (`s ≈ 0.37–0.50` on large images) and TCP communication breakdowns quantify why speedups are sublinear and precisely when distributed execution ceases to be beneficial.

---

## 1. Introduction

Modern imaging workflows—ranging from medical diagnostics and satellite mapping to real-time video analytics—manipulate tens of millions of pixels per frame. Because most spatial filters operate independently on pixel neighborhoods, image processing is naturally suited to data parallelism via domain decomposition. However, moving from sequential code to multi-core and multi-node execution introduces distinct systems challenges:

1. **Boundary Dependencies**: Convolution kernels require neighboring pixels across tile boundaries; naive image slicing produces visible horizontal seam artifacts.
2. **Global Dependencies**: Operations such as histogram equalization require global image statistics (the cumulative distribution function) across all tiles.
3. **Language Runtime Constraints**: In CPython, the Global Interpreter Lock (GIL) restricts multi-threaded CPU execution when Python bytecode loops drive fine-grained work.
4. **Communication vs. Computation Trade-offs**: Distributed systems must serialize and transmit large pixel buffers over TCP networks, meaning overhead can outweigh parallel compute gains on small images or trivial pointwise filters.

This project provides a complete, reproducible testbed to study, verify, and measure all four phenomena using real benchmarks.

---

## 2. Problem Statement

Given an input RGB image $I \in \{0,\dots,255\}^{H \times W \times 3}$ and a set of image-processing operators $\mathcal{F} = \{\text{grayscale}, \text{gaussian\_blur}, \text{sobel\_edges}, \text{sharpen}, \text{histogram\_equalization}, \text{brightness\_contrast}, \text{pipeline}\}$:

1. Design a shared, deterministic operator module so that **Sequential**, **Parallel**, and **Distributed** executions produce pixel-identical outputs within $\pm 1$ intensity level (zero difference achieved across tested configurations).
2. Measure execution time $T_p$, speedup $S(p) = T_{\text{seq}} / T_p$, efficiency $E(p) = S(p) / p$, and distributed serialization/network overheads across image resolutions (`512×512`, `1080p`, `4K`, `8K`) and worker counts $p \in \{1, 2, 4, 8\}$.
3. Empirically demonstrate the impact of Python's GIL (`ThreadPoolExecutor` vs. `ProcessPoolExecutor`) and model scaling limits using **Amdahl's Law** and the **Karp–Flatt** metric.
4. Implement a fault-tolerant, dynamically load-balanced TCP coordinator–worker architecture capable of running both locally and across multiple LAN machines.

---

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Client ["CLI / Streamlit Dashboard"]
        UI["main.py or app/dashboard.py"]
    end

    subgraph Core ["Shared Filter Core (src/filters.py)"]
        Ops["Pure-NumPy Filters\n(Cache-Blocked 2-D Conv)"]
    end

    subgraph Modes ["Execution Engines"]
        Seq["Sequential\nsrc/sequential.py"]
        Par["Parallel (Single Machine)\nsrc/parallel.py\nProcessPool / ThreadPool"]
        Dist["Distributed Coordinator\nsrc/distributed/coordinator.py\nDynamic Pull Queue + Watchdog"]
    end

    subgraph Workers ["TCP Worker Nodes (Local or LAN)"]
        W1["worker.py #1"]
        W2["worker.py #2"]
        WN["worker.py #N"]
    end

    UI --> Seq
    UI --> Par
    UI --> Dist
    Seq --> Ops
    Par --> Ops
    Dist <-->|"Length-Prefixed Pickle over TCP"| W1
    Dist <-->|"Length-Prefixed Pickle over TCP"| W2
    Dist <-->|"Length-Prefixed Pickle over TCP"| WN
    W1 --> Ops
    W2 --> Ops
    WN --> Ops
```

### Key Architectural Decisions

- **Horizontal Strip Decomposition with Halo Overlap**: Images are partitioned along the vertical axis (`H`) into contiguous memory strips. Splitting horizontally keeps pixel rows contiguous in C-order (`H × W × C`), avoiding strided copies before pickling or socket transmission.
- **Receptive-Field Accumulation for Pipelines**: For a chain of local spatial filters with radii $r_1, r_2, \dots, r_k$, each strip receives a combined halo of $R = \sum_{i=1}^k r_i$ rows (e.g., `gaussian_blur` $r=3$ + `sobel_edges` $r=1$ + `sharpen` $r=1$ + `brightness_contrast` $r=0 \implies R = 5$).
- **Pull-Based Work Stealing (`REQUEST_TASK`)**: Workers connect to the coordinator and pull tasks on demand. Faster nodes naturally process more tiles than slower nodes, avoiding static straggler bottlenecks.
- **Fault Tolerance**: The coordinator monitors both TCP disconnects and a per-task watchdog timeout (`task_timeout`). Any lost or timed-out in-flight tile is placed back at the front of the pending queue (`pending.appendleft`), while duplicate stale results are safely ignored via `(phase_id, task_id)` checks.

---

## 4. Methodology

### 4.1 Image-Processing Operations

All six operations are implemented in `src/filters.py` using pure NumPy arrays in `float32`:

1. **Grayscale Conversion**: ITU-R BT.601 weighted luminance $Y = 0.299R + 0.587G + 0.114B$.
2. **Gaussian Blur**: `7×7` normalized Gaussian kernel ($\sigma = 1.5$) applied via a hand-written cache-blocked 2-D spatial convolution (`64×256` sub-blocks with a pre-allocated 64 KB working buffer to keep inner loops inside per-core L1/L2 cache and eliminate per-iteration DRAM allocations).
3. **Sobel Edge Detection**: Converts to luminance and convolves with $3\times 3$ $G_x$ and $G_y$ kernels, computing $\sqrt{G_x^2 + G_y^2}$ scaled by the fixed theoretical single-axis bound (`4.0`) rather than empirical per-tile `max()`, ensuring strict tile locality and zero horizontal seam artifacts.
4. **Sharpen Filter**: `3×3` Laplacian-boost kernel `[[0,-1,0],[-1,5,-1],[0,-1,0]]`.
5. **Histogram Equalization & Brightness/Contrast**:
   - `brightness_contrast`: pointwise affine mapping $\text{clip}(\alpha x + \beta, 0, 255)$.
   - `histogram_equalization`: exact two-pass MapReduce across tiles (Pass 1: partial 256-bin histograms via `np.bincount`; Reduce: global CDF Look-Up Table; Pass 2: LUT mapping).
6. **Pipeline Mode**: Chains `gaussian_blur -> sobel_edges -> sharpen -> brightness_contrast` (or custom steps).

### 4.2 Experimental Setup & Metrics

- **Hardware**: Intel Core i5-8265U (4 physical cores, 8 logical processors, 1.60 GHz base), 7.81 GB RAM, Windows 10 (`10.0.19045`), Python `3.12.16`, NumPy `2.5.5`.
- **Resolutions**: `512×512` (0.26 MP), `1080p` (`1920×1080`, 2.07 MP), `4K` (`3840×2160`, 8.29 MP), and `8K` (`7680×4320`, 33.18 MP).
- **Repetitions**: 3 timed runs per configuration for `512`, `1080p`, and `4K`; 2 timed runs for `8K` (preceded by process-pool warmup so Windows `spawn` interpreter boot does not distort compute scaling). Distributed mode logs `startup_time_s`, `compute_time_s`, `serialize_time_s`, and `network_time_s` separately.
- **Metrics**:
  - $\text{Speedup: } S(p) = \frac{T_{\text{seq}}}{T_p}$
  - $\text{Efficiency: } E(p) = \frac{S(p)}{p}$
  - $\text{Amdahl's Law: } S_{\text{Amdahl}}(p) = \frac{1}{s + \frac{1 - s}{p}}$, where $s$ is the serial fraction fitted via least-squares across $p \in \{2, 4, 8\}$.
  - $\text{Karp–Flatt Serial Fraction: } e(p) = \frac{1/S(p) - 1/p}{1 - 1/p}$.

---

## 5. Implementation Summary

- **`src/filters.py`**: Pure-NumPy operations, `get_filter_halo`, `is_global_filter`, `compute_histogram`, `lut_from_histogram`, `apply_lut`.
- **`src/sequential.py`**: `run_sequential` baseline.
- **`src/parallel.py`**: `split_image_strips`, `crop_halo`, `reassemble_strips`, `run_parallel` (`backend="process"` and `backend="thread"`).
- **`src/distributed/protocol.py`**: 4-byte `!I` length-prefixed framing with `TCP_NODELAY` and separate serialization/socket timers.
- **`src/distributed/coordinator.py`**: Multi-threaded TCP coordinator, thread-safe `_PhaseState` deque, watchdog timeout monitor, and `DistributedStats`.
- **`src/distributed/worker.py`**: Standalone pull-based worker supporting `--host`, `--port`, `--persistent`, `--delay-ms`, and `--crash-after`.
- **`tests/`**: 39 automated `pytest` tests verifying correctness (`max_diff <= 1`), dynamic load balancing with heterogeneous worker speeds, crash recovery, and timeout reassignment.

---

## 6. Experimental Results

All measurements below come directly from executing `python main.py --mode benchmark` (`results/benchmark_results.csv` and `results/benchmark_summary.json`).

### 6.1 Scaling Across Resolutions & Worker Counts (`gaussian_blur`)

| Size | Workers ($p$) | Sequential (s) | Parallel Proc (s) | Parallel Speedup | Parallel Eff. | Threaded GIL (s) | Threaded Speedup | Distributed TCP (s) | Dist. Speedup | Dist. Comm Overhead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512×512** | 1 | 0.0566 | 0.0633 | 0.89x | 89.5% | 0.0600 | 0.94x | 0.0718 | 0.79x | 0.0046 |
| **512×512** | 2 | 0.0566 | 0.0343 | 1.65x | 82.6% | 0.0736 | 0.77x | 0.0493 | 1.15x | 0.0107 |
| **512×512** | 4 | 0.0566 | **0.0256** | **2.21x** | 55.3% | 0.0786 | 0.72x | 0.0377 | 1.50x | 0.0185 |
| **512×512** | 8 | 0.0566 | 0.0688 | 0.82x | 10.3% | 0.1202 | 0.47x | 0.0549 | 1.03x | 0.0235 |
| **1080p** | 1 | 0.5992 | 0.5280 | 1.13x | 113.5% | 0.4891 | 1.23x | 0.5748 | 1.04x | 0.0374 |
| **1080p** | 2 | 0.5992 | 0.3696 | 1.62x | 81.1% | 0.6751 | 0.89x | 0.3422 | 1.75x | 0.0330 |
| **1080p** | 4 | 0.5992 | 0.2838 | **2.11x** | 52.8% | 0.7089 | 0.85x | **0.2729** | **2.20x** | 0.0342 |
| **1080p** | 8 | 0.5992 | 0.2955 | 2.03x | 25.4% | 0.7622 | 0.79x | 0.2770 | 2.16x | 0.0457 |
| **4K** | 1 | 1.8693 | 2.5524 | 0.73x | 73.2% | 1.8391 | 1.02x | 2.0268 | 0.92x | 0.1437 |
| **4K** | 2 | 1.8693 | 1.5374 | 1.22x | 60.8% | 2.1659 | 0.86x | 1.3241 | 1.41x | 0.1163 |
| **4K** | 4 | 1.8693 | 1.1035 | 1.69x | 42.4% | 2.4660 | 0.76x | 1.0653 | 1.75x | 0.1002 |
| **4K** | 8 | 1.8693 | 1.0555 | **1.77x** | 22.1% | 2.5157 | 0.74x | **0.9808** | **1.91x** | 0.0864 |
| **8K** | 1 | 8.7588 | 8.0832 | 1.08x | 108.4% | 8.5242 | 1.03x | 8.0006 | 1.09x | 0.5934 |
| **8K** | 2 | 8.7588 | 5.3146 | 1.65x | 82.4% | 10.8305 | 0.81x | 5.4359 | 1.61x | 0.4108 |
| **8K** | 4 | 8.7588 | 4.6804 | 1.87x | 46.8% | 13.6777 | 0.64x | 4.4056 | 1.99x | 0.3954 |
| **8K** | 8 | 8.7588 | **4.2496** | **2.06x** | 25.8% | 19.6267 | **0.45x** | 4.3324 | **2.02x** | 0.4771 |

### 6.2 Filter-by-Filter Comparison (`1080p`, $p = 4$)

| Filter | Sequential (s) | Parallel Proc (s) | Parallel Speedup | Threaded GIL (s) | Threaded Speedup | Distributed TCP (s) | Dist. Speedup | Dist. Serialize + Network (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `grayscale` | 0.1198 | 0.0744 | 1.61x | 0.0674 | 1.78x | 0.0564 | 2.12x | 0.0083 + 0.0140 |
| `gaussian_blur` | 0.9054 | 0.2416 | 3.75x | 1.9845 | 0.46x | 0.2139 | 4.23x | 0.0075 + 0.0243 |
| `sobel_edges` | 0.2836 | 0.1573 | 1.80x | 0.2731 | 1.04x | 0.1037 | 2.73x | 0.0069 + 0.0224 |
| `sharpen` | 0.2634 | 0.1114 | 2.37x | 0.2740 | 0.96x | 0.1192 | 2.21x | 0.0111 + 0.0251 |
| `histogram_equalization` | 0.1459 | 0.1277 | 1.14x | 0.0723 | 2.02x | 0.0842 | 1.73x | 0.0126 + 0.0399 |
| `brightness_contrast` | 0.0916 | **0.1132** | **0.81x** | 0.0609 | 1.50x | 0.0791 | 1.16x | 0.0173 + 0.0180 |
| `pipeline` | 1.1274 | 0.5402 | 2.09x | 1.8403 | 0.61x | **0.4159** | **2.71x** | 0.0080 + 0.0273 |

### 6.3 Amdahl's Law Fit & Karp–Flatt Serial Fraction (`gaussian_blur`, Parallel)

| Resolution | Fitted Serial Fraction ($s$) | Parallel Fraction ($1 - s$) | Theoretical Max ($1/s$) | Karp–Flatt $e(2)$ | Karp–Flatt $e(4)$ | Karp–Flatt $e(8)$ |
|---|---:|---:|---:|---:|---:|---:|
| `512×512` | 0.596 | 0.404 | 1.68x | 0.2113 | 0.2693 | 1.2457 |
| `1080p` | 0.374 | 0.626 | 2.67x | 0.2338 | 0.2981 | 0.4208 |
| `4K` | 0.495 | 0.505 | 2.02x | 0.6449 | 0.4538 | 0.5025 |
| `8K` | 0.392 | 0.608 | 2.55x | 0.2135 | 0.3791 | 0.4116 |

### 6.4 Performance Visualizations

![Execution Time vs Workers](../results/charts/time_vs_workers.png)
![Speedup vs Workers](../results/charts/speedup_vs_workers.png)
![Efficiency vs Workers](../results/charts/efficiency_vs_workers.png)
![Mode Comparison Bars](../results/charts/mode_comparison_bars.png)
![Distributed Overhead Breakdown](../results/charts/distributed_overhead_breakdown.png)
![Amdahl's Law Analysis](../results/charts/amdahl_analysis.png)

---

## 7. Performance Analysis & Discussion

### 7.1 Why Speedup Is Sublinear
1. **Amdahl's Law Serial Fraction ($s \approx 0.37\text{–}0.50$)**: Splitting, halo slicing, IPC pickling, task synchronization, and strip concatenation (`np.concatenate`) remain strictly serial on the coordinator/parent process.
2. **Physical Cores vs. Hyper-Threading ($p = 4 \to 8$)**: The i5-8265U has **4 physical cores** and 8 logical threads. On `8K`, speedup rises from `1.65x` ($p=2$) to `1.87x` ($p=4$), then gains only modestly to `2.06x` at $p=8$ while efficiency halves from `46.8%` to `25.8%`, because Hyper-Threads share execution units and L1/L2 caches. On `512×512`, `p=8` actually slows down to `0.82x` due to IPC/context-switch overhead.
3. **Thermal & Power Throttling (Turbo Boost)**: Single-core execution boosts CPU clock frequency substantially higher than all-core sustained execution under a 15W mobile TDP, compressing peak multi-core gains relative to the fast single-core baseline.
4. **Shared Memory Bandwidth & L3 Cache Contention**: While 2-D `64×256` blocking keeps inner buffers inside private L2 caches, concurrent workers still share the 6 MB L3 cache and dual-channel DDR4 memory controller when loading strips and writing outputs.

### 7.2 Why Threading Fails on Convolution (The Python GIL)
For `gaussian_blur` (`64×256` cache-blocked tiles), each inner `np.multiply` / `np.add` call operates on only 16,384 floats (~10 microseconds), returning quickly to Python loop control (`y0`, `x0`, `i`, `j`). Multiple threads contend heavily on the **Global Interpreter Lock (GIL)**: at `8K`, `ThreadPoolExecutor` degrades monotonically from `1.03x` ($p=1$) to `0.81x` ($p=2$), `0.64x` ($p=4$), and **`0.45x` ($p=8$ — 19.63s vs. 8.76s sequential)**. Conversely, on single-pass vectorized array operations with very few Python iterations (`brightness_contrast`, `histogram_equalization`), NumPy C loops release the GIL and avoid IPC pickling, allowing threads (`1.50x–2.02x`) to outperform `ProcessPoolExecutor` (`0.81x–1.14x`).

### 7.3 When Distributed Mode Is NOT Worth It
1. **Small Images (`512×512`)**: At `p=4`, TCP communication + serialization (`0.0185s`) accounts for **49.0%** of total runtime (`0.0377s`), yielding only `1.50x` (and dropping to `1.03x` at `p=8`). Over a physical LAN with real millisecond RTTs rather than localhost loopback, small images become strictly slower than sequential.
2. **Lightweight Pointwise Operations (`brightness_contrast`, `grayscale`)**: Moving `12.45 MB` over TCP (`0.0353s` comm overhead) consumes ~45% of the `0.0791s` runtime on `1080p`. Similarly, `ProcessPoolExecutor` is slower than sequential (`0.1132s` vs `0.0916s`, `0.81x`) because IPC copying takes longer than computing $\alpha x + \beta$.
3. **Global Barrier Operations (`histogram_equalization`)**: Requires two full passes (`HIST` + `LUT`), inflating transferred data (`18.76 MB`) and communication overhead (`0.0525s` = **62%** of distributed time on `1080p`).
4. **Physical LAN Bandwidth Bottlenecks**: On localhost loopback (`127.0.0.1`), transferring `200.6 MB` for an `8K` job takes `~0.25s`. Over a physical 100 Mbps Wi-Fi/Fast Ethernet link, transmitting `200 MB` would require **~16 seconds**—nearly twice the `8.76s` sequential compute time—making distributed execution worthwhile over a LAN **only** when compute-per-byte is very high (e.g., `pipeline`, large convolution kernels `>= 9×9`, or batch video/image folders).

---

## 8. Limitations

- **Single-Host Loopback vs. Multi-Machine WAN/LAN**: Automated benchmarks ran on localhost TCP loopback; real multi-machine LANs introduce physical NIC throughput limits and higher RTTs.
- **Worker-Side Serialization Overhead**: Using `pickle` duplicates uncompressed raw NumPy buffers across sockets.
- **Single Coordinator Bottleneck**: All image tiles flow through one coordinator process; at massive cluster scales ($N \gg 16$), the coordinator's NIC and memory bandwidth saturate.
- **Pure-NumPy Interpreter Loop**: Custom convolution is implemented in Python + NumPy rather than compiled C/Cython, trading absolute throughput for clear pure-Python pedagogy.

---

## 9. Conclusion

This project successfully designed, verified, and benchmarked sequential, parallel, and distributed image processing pipelines across four resolutions (`512×512` to `8K`) and six distinct filters. Automated testing confirmed pixel-identical accuracy (`max_diff = 0`) across all modes as well as dynamic work-stealing and automatic recovery from worker crashes and timeouts. Empirical results confirm that **multiprocessing (`ProcessPoolExecutor`)** and **distributed TCP execution** deliver substantial speedups (`2.0x–4.2x` depending on workload) on compute-intensive convolutions and multi-stage pipelines once image size amortizes IPC/network costs, while **Python threading (`ThreadPoolExecutor`)** suffers severe GIL degradation (`0.45x` at 8 threads) on fine-grained convolution loops.

---

## 10. Future Work

1. **GPU / CUDA Acceleration**: Offloading 2-D convolutions and pipelines to thousands of GPU cores using **CuPy**, **PyTorch**, or **Numba CUDA** to achieve 50×–500× speedups on 4K/8K imagery.
2. **MPI (`mpi4py`) for HPC Clusters**: Replacing TCP/pickle sockets with zero-copy RDMA/InfiniBand collective operations (`MPI_Scatterv` / `MPI_Gatherv`) and halo ghost-row exchanges between neighboring ranks (`MPI_Sendrecv`).
3. **Apache Spark / Ray / Dask**: Scaling from single-image tiling to petabyte-scale batch image datasets with object-store zero-copy shared memory (Plasma/Arrow) and distributed filesystem storage (HDFS / S3).
4. **Local Zero-Copy IPC (`multiprocessing.shared_memory`)**: Eliminating pickle copying in single-machine parallel mode so `4K` and `8K` workers read/write slices directly in shared RAM.

---

## 11. Viva Questions & Answers (Presentation Prep)

1. **Why do you need "halo" (overlap) rows when splitting an image across workers?**
   > Convolution filters (`gaussian_blur`, `sobel_edges`, `sharpen`) compute each output pixel from a $(2r+1)\times(2r+1)$ neighborhood. Without $r$ extra overlap rows above and below a horizontal strip, border pixels would lack true neighbors and reflect against the artificial tile boundary, creating visible horizontal seam lines. Each worker computes on the extended strip and crops away the $r$ halo rows before reassembly.

2. **How do you calculate the halo size for `pipeline` mode?**
   > By receptive-field accumulation: each spatial filter expands the dependency radius by its kernel half-width. For `gaussian_blur(7×7)` ($r=3$) $\to$ `sobel_edges(3×3)` ($r=1$) $\to$ `sharpen(3×3)` ($r=1$) $\to$ `brightness_contrast` ($r=0$), the required input halo is $3 + 1 + 1 + 0 = 5$ rows so all chained filters remain exact within the inner tile.

3. **Why did `histogram_equalization` and `sobel_edges` need special design for parallel correctness?**
   > Naive `histogram_equalization` computes a local CDF per tile, causing brightness jumps at strip edges; our implementation uses a 2-pass MapReduce (workers compute 256-bin partial histograms $\to$ coordinator sums them into one global LUT $\to$ workers map the LUT). Similarly, normalizing `sobel_edges` by each tile's local `max()` breaks tile consistency; scaling by the fixed theoretical gradient bound (`4.0`) keeps Sobel strictly local and seam-free.

4. **What is the Python GIL, and how did your benchmark demonstrate its effect?**
   > CPython's Global Interpreter Lock (GIL) allows only one thread to execute Python bytecode at a time inside a single process. In our `64×256` cache-blocked `gaussian_blur`, threads constantly contend on the GIL between tiny NumPy C calls, making `ThreadPoolExecutor` **slower** than sequential (`0.45x` at 8 threads on `8K`). `ProcessPoolExecutor` spawns separate OS processes—each with its own Python interpreter and GIL—achieving `2.06x` on `8K`.

5. **Why did `ThreadPoolExecutor` sometimes beat `ProcessPoolExecutor` on `brightness_contrast`?**
   > `brightness_contrast` runs only 2–3 vectorized C ufunc operations (`alpha * img + beta`), during which NumPy **releases the GIL**. Threads share memory with zero copying, whereas `ProcessPoolExecutor` pays IPC pickling overhead (`~24 MB` copied per `1080p` round trip) that exceeds the ~0.09s compute time.

6. **What is Amdahl's Law, and what did it reveal about your project?**
   > Amdahl's Law states $S(p) = \frac{1}{s + (1-s)/p}$, where $s$ is the inherently serial fraction (splitting, pickling, synchronization, reassembly). Fitting our `4K` and `8K` parallel measurements gave $s \approx 0.39\text{–}0.50$, bounding maximum speedup on this 4-core CPU to `~2.0x–2.6x` regardless of adding more workers.

7. **Why did speedup plateau between 4 and 8 workers in your benchmarks?**
   > Our test CPU (`Intel Core i5-8265U`) has **4 physical cores** and 8 Hyper-Threading logical threads. Moving from 4 to 8 workers shares the same 4 physical ALUs and L1/L2 caches while adding IPC and scheduling overhead—dropping `8K` efficiency from `46.8%` ($p=4$) to `25.8%` ($p=8$).

8. **How does dynamic load balancing work in your distributed mode, and why is it better than static splitting?**
   > Instead of pre-assigning fixed equal slices per worker, the coordinator splits the image into finer tasks ($3N$ strips) inside a thread-safe queue, and workers send `REQUEST_TASK` whenever idle. Fast machines automatically pull more tiles while slower machines pull fewer, minimizing idle wait time (`straggler` effect).

9. **How is fault tolerance implemented if a distributed worker crashes or freezes?**
   > The coordinator tracks assigned tasks in an `in_flight` map with timestamps. If a worker's TCP socket drops (`ConnectionError`/`EOF`) or exceeds `task_timeout` (detected by the coordinator's watchdog check), the in-flight task is moved back to the front of `pending` and reassigned to another healthy worker. Checking `(phase_id, task_id)` against `completed` prevents stale late results from overwriting or duplicating completed tiles.

10. **When is distributed computing NOT worth using for image processing?**
    > Distributed execution is counterproductive when communication + serialization latency exceeds parallel compute savings—specifically on small images (`512×512`, where TCP/pickle took 49% of runtime), lightweight pointwise filters (`brightness_contrast`), multi-barrier global filters (`histogram_equalization`), or slow physical LAN links where transferring tens/hundreds of megabytes takes longer than single-machine execution.
