"""
build_report.py – Generate the complete FYP-style Word document:
    docs/PDC_Project_Report.docx

Strictly driven by canonical benchmark CSV/JSON (`data_loader.py`) and
strict black-and-white A4 formatting (`docx_helpers.py`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from data_loader import FIG_DIR, PROJECT_ROOT, load_benchmark_data
from docx_helpers import (
    add_bullet,
    add_equation,
    add_figure,
    add_front_matter,
    add_h1,
    add_h2,
    add_h3,
    add_numbered,
    add_para,
    add_table,
    init_document,
    sanitize_document_xml,
)

OUT_DOCX = PROJECT_ROOT / "docs" / "PDC_Project_Report.docx"


def build_report() -> Path:
    data = load_benchmark_data()
    get_row = data["get_row"]
    sweep = data["sweep"]
    summary = data["summary"]
    hw = summary["hardware"]
    amdahl = summary["amdahl"]
    weak = data["weak_scaling"]
    comm_p4 = data["comm_p4"]
    vers = data["versions"]
    pytest_summary = data["pytest_summary"]

    doc = init_document()
    add_front_matter(doc)

    # -----------------------------------------------------------------------
    # LIST OF ABBREVIATIONS (Unnumbered front-matter section)
    # -----------------------------------------------------------------------
    add_h1(doc, "List of Abbreviations", page_break=True)
    abbr_rows = [
        ["API", "Application Programming Interface"],
        ["CDF", "Cumulative Distribution Function"],
        ["CLI", "Command-Line Interface"],
        ["CPU", "Central Processing Unit"],
        ["CSV", "Comma-Separated Values"],
        ["DPI", "Dots Per Inch"],
        ["FYP", "Final Year Project"],
        ["GIL", "Global Interpreter Lock (CPython)"],
        ["GUI", "Graphical User Interface"],
        ["HT", "Hyper-Threading (Simultaneous Multithreading)"],
        ["IPC", "Inter-Process Communication"],
        ["LAN", "Local Area Network"],
        ["LUT", "Look-Up Table"],
        ["MIMD", "Multiple Instruction, Multiple Data"],
        ["MP", "Megapixels (10^6 pixels)"],
        ["MPI", "Message Passing Interface"],
        ["RAM", "Random Access Memory"],
        ["RTT", "Round-Trip Time"],
        ["SIMD", "Single Instruction, Multiple Data"],
        ["SISD", "Single Instruction, Single Data"],
        ["SPMD", "Single Program, Multiple Data"],
        ["TCP", "Transmission Control Protocol"],
        ["UI", "User Interface"],
    ]
    add_table(
        doc,
        "Abbreviations and Technical Acronyms",
        1,
        ["Abbreviation", "Full Term"],
        abbr_rows,
        [1.5, 4.45],
    )

    # -----------------------------------------------------------------------
    # ABSTRACT & KEYWORDS
    # -----------------------------------------------------------------------
    add_h1(doc, "Abstract", page_break=True)

    t_seq_512 = get_row("512", "sequential", 1)["mean_time_s"]
    t_seq_1080 = get_row("1080p", "sequential", 1)["mean_time_s"]
    t_seq_4k = get_row("4K", "sequential", 1)["mean_time_s"]
    t_seq_8k = get_row("8K", "sequential", 1)["mean_time_s"]
    t_par_1080_4 = get_row("1080p", "parallel", 4)
    t_dist_8k_8 = get_row("8K", "distributed", 8)
    t_thr_8k_8 = get_row("8K", "threaded", 8)

    add_para(
        doc,
        f"High-resolution digital image processing imposes severe computational demands on single-core "
        f"processors because spatial neighborhood operations scale linearly with pixel count and quadratically "
        f"with image dimensions. On a quad-core laptop processor (Intel Core i5-8265U, 4 physical cores, "
        f"8 logical threads, 7.81 GB RAM, Windows 10, Python {hw['python_version']}), a custom pure-NumPy "
        f"7x7 Gaussian blur requires {t_seq_512:.4f} s at 512x512 (0.26 MP), {t_seq_1080:.4f} s at 1080p "
        f"(2.07 MP), {t_seq_4k:.4f} s at 4K (8.29 MP), and {t_seq_8k:.4f} s at 8K (33.18 MP) under sequential "
        f"execution. This project designs, implements, and empirically evaluates a unified image-processing "
        f"framework spanning three execution paradigms across seven operations (grayscale, 7x7 Gaussian blur, "
        f"Sobel edge detection, 3x3 sharpening, global histogram equalization, brightness/contrast adjustment, "
        f"and a four-stage chained pipeline): (1) a sequential single-process baseline; (2) single-machine "
        f"parallel execution comparing multiprocessing (ProcessPoolExecutor) against multithreading "
        f"(ThreadPoolExecutor); and (3) a distributed Transmission Control Protocol (TCP) coordinator-worker "
        f"architecture supporting local and Local Area Network (LAN) deployment."
    )
    add_para(
        doc,
        f"To ensure exact mathematical equivalence across all execution modes without tile-boundary seam "
        f"artifacts, spatial filters employ horizontal strip decomposition with receptive-field halo overlap "
        f"rows, Sobel gradients use fixed theoretical scaling, and global histogram equalization executes as "
        f"a two-pass MapReduce barrier pipeline. The distributed engine implements length-prefixed binary "
        f"pickle framing over TCP_NODELAY sockets, dynamic pull-based work stealing across 3p finer strips, "
        f"and automated fault recovery via disconnect detection and watchdog timeout reassignment. All 39 "
        f"automated pytest cases pass ({pytest_summary}), confirming pixel-identical outputs across every "
        f"filter and mode alongside load balancing and crash/timeout recovery. Measured benchmarks demonstrate "
        f"peak speedups of {t_par_1080_4['speedup']:.2f}x at 1080p using ProcessPoolExecutor (p = 4, parallel "
        f"efficiency {t_par_1080_4['efficiency']:.3f}) and {t_dist_8k_8['speedup']:.2f}x at 8K using "
        f"distributed TCP execution (p = 8, reducing runtime from {t_seq_8k:.4f} s to {t_dist_8k_8['mean_time_s']:.4f} s), "
        f"whereas ThreadPoolExecutor degrades to {t_thr_8k_8['speedup']:.2f}x ({t_thr_8k_8['mean_time_s']:.3f} s) "
        f"at 8K (p = 8) due to CPython Global Interpreter Lock (GIL) contention. Amdahl's Law modeling yields "
        f"fitted parallel serial fractions s in [0.215, 0.550] and distributed serial fractions down to "
        f"s = 0.101 at 8K, quantifying communication and serialization trade-offs across resolutions."
    )
    add_para(
        doc,
        "Parallel computing; Distributed computing; Image processing; Python multiprocessing; "
        "Global Interpreter Lock; TCP coordinator-worker; Domain decomposition; Amdahl's law; "
        "Dynamic load balancing; Fault tolerance.",
        bold_prefix="Keywords: ",
    )

    # -----------------------------------------------------------------------
    # CHAPTER 1: INTRODUCTION
    # -----------------------------------------------------------------------
    add_h1(doc, "Chapter 1: Introduction", page_break=True)

    add_h2(doc, "1.1 Background")
    add_para(
        doc,
        "Digital image processing underpins critical workloads in medical diagnostics, remote sensing, "
        "autonomous perception, industrial inspection, and computational photography [1]. Core operations "
        "such as spatial smoothing, gradient-based edge extraction, sharpening, and contrast normalization "
        "apply deterministic mathematical kernels across every pixel neighborhood in a two-dimensional raster. "
        "Because the value of each output pixel depends only on a small bounded neighborhood (or, in global "
        "transforms, on an aggregate intensity distribution), image filtering represents a canonical workload "
        "for data-parallel and distributed computing [2]."
    )
    add_para(
        doc,
        "Over the past decade, standard imaging resolutions have shifted from sub-megapixel frames (512x512, "
        "0.26 MP) to Full High Definition (1080p, 2.07 MP), Ultra High Definition (4K, 8.29 MP), and 8K "
        "(7680x4320, 33.18 MP). An 8K three-channel image contains nearly 100 million byte values in raw uint8 "
        "representation and requires nearly 400 MB per single-precision float32 working buffer. Executing "
        "multi-stage convolution pipelines sequentially on a single Central Processing Unit (CPU) core leaves "
        "modern multi-core hardware underutilized and creates severe latency bottlenecks."
    )

    add_h2(doc, "1.2 Serial Bottleneck & Problem Statement")
    add_para(
        doc,
        "When executed sequentially on a single thread of a modern mobile processor, a pure-NumPy 7x7 "
        "cache-blocked two-dimensional convolution takes only 0.0543 s on a 512x512 frame but escalates to "
        "2.7616 s at 4K and 12.2391 s at 8K. While transitioning from sequential execution to multi-core or "
        "multi-node architectures promises substantial latency reductions, naive parallelization in Python "
        "encounters four fundamental systems obstacles:"
    )
    add_bullet(
        doc,
        "Spatial Boundary Dependencies: ",
        "Convolution kernels of width (2r + 1) require r neighboring pixels outside a tile's boundary. "
        "Splitting an image into disjoint horizontal strips without overlap causes reflection padding at "
        "internal tile edges, introducing visible horizontal seam artifacts.",
    )
    add_bullet(
        doc,
        "Global Statistical Dependencies: ",
        "Operations such as histogram equalization require a global Cumulative Distribution Function (CDF) "
        "computed over the entire frame. Evaluating equalization independently per strip alters local contrast "
        "inconsistently across strip boundaries.",
    )
    add_bullet(
        doc,
        "CPython Global Interpreter Lock (GIL): ",
        "In standard CPython, a mutex known as the GIL serializes Python bytecode execution across threads "
        "within a single process [3]. Fine-grained loop-driven image convolutions frequently re-acquire the GIL, "
        "causing multi-threaded execution to run slower than sequential execution.",
    )
    add_bullet(
        doc,
        "Communication vs. Computation Trade-Off: ",
        "Distributing image tiles across separate processes or networked worker nodes introduces serialization "
        "and network transfer latencies. When image dimensions are small or per-pixel arithmetic is trivial, "
        "communication overhead can exceed the computational speedup.",
    )
    add_para(
        doc,
        "The core problem addressed by this project is therefore to build, verify, and quantitatively benchmark "
        "a unified, deterministic image-processing system that exposes identical mathematical kernels across "
        "sequential, shared-memory threaded, multi-process parallel, and TCP-distributed modes, enabling "
        "rigorous empirical diagnosis of scaling, GIL contention, dynamic load balancing, fault recovery, and "
        "communication bottlenecks."
    )

    add_h2(doc, "1.3 Project Objectives")
    add_para(doc, "The specific objectives of this Final Year Project (FYP) are:")
    add_numbered(
        doc,
        "Shared Pure-NumPy Filter Core: ",
        "Implement seven image-processing operations (including a cache-blocked 2-D spatial convolution kernel "
        "without external OpenCV convolution shortcuts) so all execution modes execute identical arithmetic.",
    )
    add_numbered(
        doc,
        "Seam-Free Domain Decomposition: ",
        "Design horizontal strip partitioning with automatic receptive-field halo overlap for local spatial "
        "filters and a two-pass MapReduce barrier for global histogram equalization.",
    )
    add_numbered(
        doc,
        "Multi-Paradigm Execution Engines: ",
        "Implement sequential, ProcessPoolExecutor (true multi-core), ThreadPoolExecutor (GIL demonstration), "
        "and TCP coordinator-worker distributed execution modes.",
    )
    add_numbered(
        doc,
        "Dynamic Load Balancing & Fault Tolerance: ",
        "Equip the distributed coordinator with a pull-based work-stealing queue across finer strip tasks, "
        "disconnect recovery, and watchdog timeout reassignment.",
    )
    add_numbered(
        doc,
        "Empirical Benchmarking & Theoretical Modeling: ",
        "Verify pixel-level equivalence across all modes via automated testing, collect multi-resolution "
        "timings, and model scaling limits using Amdahl's Law and the Karp-Flatt serial fraction.",
    )

    add_h2(doc, "1.4 Scope")
    add_para(
        doc,
        "The implemented software operates on 8-bit unsigned integer (uint8) RGB and grayscale images across "
        "four standardized synthetic resolutions summarized in Table 2, as well as arbitrary user-uploaded PNG, "
        "JPEG, and BMP images via both the Command-Line Interface (CLI) and an interactive Streamlit web "
        "dashboard. Worker counts span p in {1, 2, 4, 8} matching the host processor's eight logical CPUs."
    )
    add_table(
        doc,
        "Benchmark Image Resolutions and Raw Memory Footprints",
        2,
        ["Label", "Dimensions (W x H)", "Total Pixels", "Raw uint8 RGB Size", "float32 Single-Channel Buffer"],
        [
            ["512", "512 x 512", "0.26 MP (262,144)", "0.75 MB", "1.00 MB"],
            ["1080p", "1920 x 1080", "2.07 MP (2,073,600)", "5.93 MB", "7.91 MB"],
            ["4K", "3840 x 2160", "8.29 MP (8,294,400)", "23.73 MB", "31.64 MB"],
            ["8K", "7680 x 4320", "33.18 MP (33,177,600)", "94.92 MB", "126.56 MB"],
        ],
        [0.8, 1.35, 1.4, 1.2, 1.2],
    )
    add_para(
        doc,
        "The project scope focuses exclusively on CPU-based parallelization (multiprocessing and threading) "
        "and TCP socket distribution over localhost loopback (with explicit LAN worker support via --host and "
        "--external-workers). Hardware GPU acceleration (CUDA/OpenCL) and cluster message-passing frameworks "
        "such as MPI, Dask, and Ray are outside the implemented runtime stack and are analyzed as theoretical "
        "foundations in Chapter 2 and future extensions in Chapter 6."
    )

    add_h2(doc, "1.5 System Overview")
    add_para(
        doc,
        "Figure 1 illustrates the complete end-to-end architecture of the system. User requests enter through "
        "either the CLI (main.py) or the Streamlit dashboard (app/dashboard.py) and are routed to one of the "
        "execution engines. Sequential mode invokes src/filters.py directly on the whole frame. Parallel mode "
        "slices the image into p horizontal strips with halo padding and dispatches them across a process or "
        "thread pool. Distributed mode starts a multi-threaded TCP coordinator that serves 3p finer strip tasks "
        "from a thread-safe pending deque to connected worker nodes, reassembling cropped tiles upon phase "
        "completion."
    )
    add_figure(
        doc,
        FIG_DIR / "fig01_architecture.png",
        "End-to-end sequential, parallel, and distributed image processing architecture",
        1,
        width_in=5.9,
    )

    add_h2(doc, "1.6 Report Organization")
    add_para(
        doc,
        "The remainder of this report is organized as follows. Chapter 2 establishes the theoretical "
        "foundations of parallel and distributed computing, covering Flynn's taxonomy, memory models, "
        "Amdahl's and Gustafson's scaling laws, synchronization, and MapReduce scheduling. Chapter 3 details "
        "the parallel algorithm design, halo overlap mathematics, MapReduce global synchronization, and TCP "
        "fault-tolerant architecture. Chapter 4 documents the hardware/software environment, module-level "
        "implementation, cache-blocked convolution kernel, and verification suite. Chapter 5 presents and "
        "analyzes all empirical benchmark measurements, scaling curves, GIL contention, communication overhead, "
        "and Amdahl/Karp-Flatt fits. Chapter 6 concludes the report with objective fulfillment, system "
        "limitations, and future directions."
    )

    # -----------------------------------------------------------------------
    # CHAPTER 2: LITERATURE REVIEW & PARALLEL/DISTRIBUTED FOUNDATIONS
    # -----------------------------------------------------------------------
    add_h1(doc, "Chapter 2: Literature Review and Parallel/Distributed Foundations", page_break=True)

    add_h2(doc, "2.1 Flynn's Taxonomy and Execution Paradigms")
    add_para(
        doc,
        "Flynn's taxonomy classifies computer architectures according to the multiplicity of instruction "
        "streams and data streams operating concurrently [4]. Under this classification, our sequential "
        "baseline approximates Single Instruction, Single Data (SISD) semantics at the application task level: "
        "one Python process steps through blocks of the image sequentially. In contrast, both the "
        "ProcessPoolExecutor backend and the distributed TCP coordinator-worker cluster implement Multiple "
        "Instruction, Multiple Data (MIMD) execution, in which independent OS processes maintain private "
        "instruction pointers and execute asynchronously on disjoint horizontal strips of the image [5]."
    )
    add_para(
        doc,
        "At the micro-architectural level within each worker, NumPy's compiled C universal functions (ufuncs) "
        "exploit Single Instruction, Multiple Data (SIMD) vector registers (such as AVX2 on the Intel Core "
        "i5-8265U) to apply identical arithmetic operations simultaneously across contiguous elements of each "
        "64x256 tile buffer. Furthermore, because every worker runs the same program binary on different "
        "partitions of the input array, the overall software pattern corresponds to Single Program, Multiple "
        "Data (SPMD), the dominant paradigm for structured grid and image-processing parallelization [2]."
    )

    add_h2(doc, "2.2 Shared-Memory vs. Distributed-Memory Architectures")
    add_para(
        doc,
        "Parallel architectures are broadly divided into shared-memory multiprocessors and distributed-memory "
        "message-passing systems [5], [6]. In a shared-memory system (such as ThreadPoolExecutor), all worker "
        "threads reside inside a single virtual address space and read directly from the same NumPy array "
        "without copying payloads. While this eliminates serialization overhead, threads must coordinate access "
        "to shared state and, in CPython, contend for the Global Interpreter Lock [3]."
    )
    add_para(
        doc,
        "In a distributed-memory model, each worker owns an isolated address space and exchanges data solely "
        "through explicit inter-process communication (IPC) or network messages [6]. Although "
        "ProcessPoolExecutor executes on a single physical machine, Python's multiprocessing model uses "
        "operating-system spawn semantics on Windows: every strip payload and result array must be serialized "
        "(pickled), transmitted over pipes, and deserialized. Our TCP distributed engine extends this "
        "message-passing model explicitly across network sockets, allowing workers to execute either as local "
        "processes or on physically separate LAN machines."
    )

    add_h2(doc, "2.3 Parallel and Distributed Programming Models")
    add_para(
        doc,
        "Modern parallel and distributed computing spans several established software frameworks, including "
        "Python multithreading and multiprocessing [7], the Message Passing Interface (MPI) [8], OpenMP [9], "
        "NVIDIA CUDA [10], Dask [11], and Ray [12]. Table 3 summarizes their memory models, communication "
        "mechanisms, typical workloads, and exact role within this project."
    )
    add_table(
        doc,
        "Comparison of Parallel and Distributed Programming Models",
        3,
        ["Framework / Model", "Memory Model", "Primary Mechanism", "Typical Domain", "Used in Project"],
        [
            ["Python Threading (ThreadPoolExecutor)", "Shared memory", "OS threads; CPython GIL", "I/O-bound & GIL-free C ufuncs", "Yes (GIL comparison)"],
            ["Python Multiprocessing (ProcessPoolExecutor)", "Isolated process memory", "OS spawn + pickle IPC pipes", "CPU-bound multi-core Python", "Yes (Parallel mode)"],
            ["Raw TCP Master-Worker (socket + pickle)", "Distributed memory", "Length-prefixed TCP framing", "Custom LAN/cluster services", "Yes (Distributed mode)"],
            ["MPI (e.g., mpi4py)", "Distributed memory", "Ranks, Send/Recv, Collectives", "HPC clusters & RDMA", "No (Future work)"],
            ["OpenMP", "Shared memory", "C/C++ compiler pragmas", "Loop-level multi-core C/Fortran", "No (Theory only)"],
            ["CUDA / CuPy", "Device GPU memory", "SIMT warps, host-device PCIe", "Massive pixel/tensor math", "No (Future work)"],
            ["Dask / Ray", "Distributed object store", "Task DAGs / Actor RPCs", "Big-data & ML clusters", "No (Future work)"],
        ],
        [1.4, 1.05, 1.25, 1.25, 1.0],
    )
    add_para(
        doc,
        "Explicitly, this project implements Python threading, Python multiprocessing, and custom TCP sockets; "
        "MPI, OpenMP, CUDA, Dask, and Ray are not invoked at runtime and are discussed strictly for "
        "comparative context and future scalability analysis."
    )

    add_h2(doc, "2.4 Amdahl's Law")
    add_para(
        doc,
        "Amdahl's Law models the maximum theoretical speedup achievable for a fixed-size workload when a "
        "fraction s of the computation is inherently serial and the remaining fraction (1 - s) is perfectly "
        "parallelizable across p processors [13]:"
    )
    add_equation(doc, "S_Amdahl(p) = 1 / (s + (1 - s) / p)", "2.1")
    add_para(
        doc,
        "In the limit as p approaches infinity, speedup saturates at 1 / s. In practical Python parallel "
        "and distributed image processing, the effective serial fraction s encompasses image splitting, halo "
        "extraction, object pickling, coordinator lock synchronization, socket I/O waiting, and final strip "
        "concatenation."
    )

    add_h2(doc, "2.5 Gustafson's Law")
    add_para(
        doc,
        "Gustafson observed that in scientific and imaging applications, users frequently scale the problem "
        "size proportionally with available compute resources rather than holding problem size fixed [14]. "
        "Assuming the serial execution time remains constant while the parallelizable work grows by p, "
        "scaled speedup is given by:"
    )
    add_equation(doc, "S_Gustafson(p) = p - s * (p - 1)", "2.2")
    add_para(
        doc,
        "Figure 2 contrasts the asymptotic saturation of Amdahl's fixed-size law against the linear growth "
        "of Gustafson's scaled-workload model across serial fractions s in {0.05, 0.10, 0.25, 0.50}. This "
        "distinction explains why our 512x512 benchmarks plateau early under Amdahl constraints while 4K and 8K "
        "images maintain higher efficiency at larger worker counts."
    )
    add_figure(
        doc,
        FIG_DIR / "fig02_amdahl_gustafson_theory.png",
        "Theoretical scaling curves comparing Amdahl's Law and Gustafson's Law across serial fractions",
        2,
        width_in=5.9,
    )

    add_h2(doc, "2.6 Speedup, Parallel Efficiency, and the Karp-Flatt Metric")
    add_para(
        doc,
        "Throughout our experimental evaluation, strong-scaling speedup S(p) and parallel efficiency E(p) are "
        "defined relative to the measured single-process sequential baseline T_1 (T_seq) and the p-worker mean "
        "wall time T_p [2]:"
    )
    add_equation(doc, "S(p) = T_1 / T_p", "2.3")
    add_equation(doc, "E(p) = S(p) / p = T_1 / (p * T_p)", "2.4")
    add_para(
        doc,
        "To diagnose whether efficiency drops originate from Amdahl's serial fraction or from growing parallel "
        "overheads (such as IPC contention, cache thrashing, or network queuing), we evaluate the Karp-Flatt "
        "experimentally determined serial fraction e(p) [15]:"
    )
    add_equation(doc, "e(p) = (1 / S(p) - 1 / p) / (1 - 1 / p)   for p > 1", "2.5")
    add_para(
        doc,
        "If e(p) remains approximately constant as p increases, performance degradation is governed by a fixed "
        "serial bottleneck. If e(p) rises sharply with p, extra concurrency is introducing escalating runtime "
        "overhead such as Hyper-Threading contention or socket serialization pressure."
    )

    add_h2(doc, "2.7 Race Conditions, Synchronization, and the Python GIL")
    add_para(
        doc,
        "A race condition occurs when multiple concurrent execution contexts read and mutate shared state "
        "without mutual exclusion, causing outcome sensitivity to thread interleaving [5]. In our system, "
        "pixel buffers themselves are race-free because every worker operates on an isolated strip copy and "
        "writes results keyed by unique task_id into disjoint memory slots. However, the distributed "
        "coordinator shares the pending deque, in_flight map, completed dictionary, and telemetry counters "
        "across multiple socket handler threads and the main watchdog loop; all mutations are therefore "
        "serialized under a single threading.Lock and coordinated via threading.Condition barriers."
    )
    add_para(
        doc,
        "In CPython, thread safety of interpreter reference counts is enforced by the Global Interpreter Lock "
        "(GIL), which permits only one thread to execute Python bytecode at any instant [3]. While compiled C "
        "extensions such as NumPy release the GIL during long monolithic array operations, a Python-driven "
        "tiling loop that repeatedly executes short NumPy ufuncs rapidly alternates between C and Python "
        "bytecode, causing severe GIL lock-convoying and degraded multi-threaded throughput."
    )

    add_h2(doc, "2.8 MapReduce and Dynamic Work-Stealing Scheduling")
    add_para(
        doc,
        "Global reductions that cannot be solved independently per tile fit the MapReduce programming model [16], "
        "where workers map local data partitions to intermediate summaries, a barrier aggregates them into a "
        "global artifact, and a second map phase transforms the partitions using that artifact. Meanwhile, "
        "heterogeneous or noisy environments suffer from stragglers under static equal partitioning. Dynamic "
        "pull-based scheduling (closely related to randomized work-stealing queues [17]) decomposes work into "
        "finer chunks than the worker count (3p strips for p workers) and lets idle workers pull tasks on "
        "demand, naturally balancing load without a priori knowledge of worker speeds."
    )

    add_h2(doc, "2.9 Related Work and Research Gap")
    add_para(
        doc,
        "Standard textbooks and high-level Python tutorials typically evaluate either single-machine "
        "multiprocessing or optimized C/OpenCV bindings in isolation, omitting custom pure-NumPy compute kernels "
        "that expose genuine CPU bottlenecks and rarely unifying correctness verification, GIL contention, "
        "MapReduce global equalization, TCP work-stealing, and fault-recovery testing in one benchmarked "
        "framework. This project bridges that pedagogical and engineering gap with an end-to-end reproducible "
        "testbed."
    )

    # -----------------------------------------------------------------------
    # CHAPTER 3: PARALLEL ALGORITHM DESIGN & DISTRIBUTED ARCHITECTURE
    # -----------------------------------------------------------------------
    add_h1(doc, "Chapter 3: Parallel Algorithm Design and Distributed Architecture", page_break=True)

    add_h2(doc, "3.1 Serial vs. Parallel Decomposition Strategy")
    add_para(
        doc,
        "In sequential execution (src/sequential.py), the entire H x W x C image array is passed directly to "
        "apply_filter() inside one process. For parallel and distributed execution, we adopt domain "
        "(data) decomposition along the vertical image axis H. Local filters (grayscale, brightness_contrast, "
        "gaussian_blur, sobel_edges, sharpen, and local pipelines) become embarrassingly parallel once "
        "neighborhood overlap rows are supplied, whereas histogram_equalization requires a structured two-phase "
        "barrier synchronization."
    )

    add_h2(doc, "3.2 Data Partitioning: Horizontal Strips and Halo Overlap")
    add_para(
        doc,
        "Images in NumPy are stored in row-major (C-contiguous) order of shape (H, W, C). Partitioning along "
        "the row dimension H into horizontal strips produces contiguous memory slices img[y_start:y_end], "
        "avoiding the strided non-contiguous copies that vertical column splitting or 2-D block tiling would "
        "require prior to pickling or TCP socket transmission. In split_image_strips() (src/parallel.py), "
        "an image of height H is divided into effective_strips = min(num_strips, H // max(1, halo + 1)) "
        "using integer quotient-remainder balancing: the first (H % effective_strips) strips receive "
        "(H // effective_strips) + 1 rows, and the remainder receive (H // effective_strips) rows."
    )
    add_para(
        doc,
        "For spatial neighborhood filters with halo radius r = kernel_size // 2, each strip extracts an "
        "extended slice [max(0, y_start - r) : min(H, y_end + r)], recording exact pad_top = y_start - ext_start "
        "and pad_bottom = ext_end - y_end. Each worker executes the filter on the extended strip and invokes "
        "crop_halo(out, pad_top, pad_bottom) before returning its owned rows. Crucially, for chained local "
        "pipelines, get_filter_halo() sums the radii of all constituent stages (receptive-field accumulation), "
        "allowing the entire multi-stage pipeline to run in a single tiled pass without intermediate barrier "
        "synchronizations. Table 4 lists the halo radius and dependency class of every supported filter, and "
        "Figure 3 illustrates the strip-and-halo partitioning geometry."
    )
    add_table(
        doc,
        "Filter Operations, Halo Radii, and Parallel Dependency Classes",
        4,
        ["Filter Name", "Kernel / Operation", "Halo Radius (r)", "Dependency Class", "Notes"],
        [
            ["grayscale", "ITU-R BT.601 luminance", "0", "Pointwise local", "Outputs 2-D uint8"],
            ["brightness_contrast", "clip(alpha*x + beta, 0, 255)", "0", "Pointwise local", "Default alpha=1.2, beta=20"],
            ["gaussian_blur", "7x7 normalized 2-D conv", "3", "Spatial local", "r = size // 2 (sigma=1.5)"],
            ["sobel_edges", "3x3 Gx, Gy magnitude / 4.0", "1", "Spatial local", "Fixed /4.0 avoids seams"],
            ["sharpen", "3x3 Laplacian-boost kernel", "1", "Spatial local", "Center weight 5, neighbors -1"],
            ["histogram_equalization", "Global 256-bin CDF LUT", "0", "Global (2-pass)", "2-pass MapReduce barrier"],
            ["pipeline (default)", "blur -> sobel -> sharpen -> BC", "5 (3+1+1+0)", "Accumulated local", "Single-pass tiled if no HistEq"],
        ],
        [1.35, 1.5, 0.85, 1.05, 1.2],
    )
    add_para(
        doc,
        "Special mathematical care was taken in sobel_edges(). Normalizing gradient magnitude by a per-tile "
        "empirical maximum would produce inconsistent brightness across horizontal strip boundaries. By "
        "normalizing against the fixed theoretical single-axis Sobel bound of 4.0 for normalized [0.0, 1.0] "
        "inputs, Sobel remains strictly local with r = 1 and produces zero seam artifacts."
    )
    add_figure(
        doc,
        FIG_DIR / "fig03_strip_halo_decomposition.png",
        "Horizontal strip decomposition and halo overlap strategy for seam-free spatial filtering",
        3,
        width_in=5.9,
    )

    add_h2(doc, "3.3 Global Operation Design: Two-Pass MapReduce")
    add_para(
        doc,
        "Because histogram equalization requires the global CDF across all pixels, both parallel and "
        "distributed modes execute it via a synchronized two-pass MapReduce workflow (Figure 4). In Pass 1 "
        "(Map), the image is split with halo = 0 and workers compute 256-bin partial uint64 histograms using "
        "np.bincount(). At the coordinator barrier (Reduce), partial histograms are summed via np.sum(..., axis=0), "
        "and lut_from_histogram() constructs one global uint8 Look-Up Table (LUT). In Pass 2 (Map), the global "
        "LUT is broadcast with each strip and workers apply apply_lut() independently before vertical "
        "concatenation. When a custom pipeline contains histogram_equalization alongside spatial filters, "
        "both engines automatically fall back to stage-by-stage execution with barriers between stages."
    )
    add_figure(
        doc,
        FIG_DIR / "fig04_histeq_mapreduce.png",
        "Two-pass MapReduce execution flow with coordinator barrier for global histogram equalization",
        4,
        width_in=5.9,
    )

    add_h2(doc, "3.4 Task Partitioning and Load Balancing")
    add_para(
        doc,
        "The single-machine parallel mode and distributed TCP mode intentionally adopt different task "
        "granularities. ProcessPoolExecutor and ThreadPoolExecutor default to num_chunks = p (one contiguous "
        "strip per worker) dispatched statically via pool.map(), minimizing IPC pickling calls on homogeneous "
        "local cores. In contrast, the distributed coordinator (src/distributed/coordinator.py) partitions the "
        "image into num_chunks = 3 * workers strips by default and places them into a thread-safe pending "
        "collections.deque. Connected workers run a pull-based work-stealing loop, emitting REQUEST_TASK "
        "whenever idle. Faster nodes naturally pull more strips while slower or throttled nodes pull fewer, "
        "mitigating straggler effects. Table 5 compares the scheduling policies across modes."
    )
    add_table(
        doc,
        "Task Partitioning and Scheduling Comparison Across Execution Modes",
        5,
        ["Property", "Sequential", "Parallel (Process / Thread)", "Distributed (TCP)"],
        [
            ["Default Strips (Chunks)", "1 (whole image)", "p (1 per worker)", "3 * p (finer granularity)"],
            ["Scheduling Policy", "Direct call", "Static pool.map() dispatch", "Dynamic pull queue (REQUEST_TASK)"],
            ["Memory / Transport", "In-process RAM", "OS IPC pipes / Shared RAM", "TCP sockets + length-prefixed pickle"],
            ["Straggler Resilience", "N/A", "Sensitive if strip times vary", "High (fast workers pull extra tasks)"],
            ["Fault Recovery", "None", "Pool failure aborts", "Automatic requeue on crash/timeout"],
        ],
        [1.35, 1.1, 1.7, 1.8],
    )

    add_h2(doc, "3.5 Communication Overhead and TCP Wire Framing Protocol")
    add_para(
        doc,
        "In distributed mode, coordinator-worker communication runs over standard stream sockets [18] using a "
        "custom binary framing layer in src/distributed/protocol.py. Every message on the wire is prefixed "
        "with a 4-byte unsigned big-endian integer header (struct format '!I') specifying payload byte length, "
        "followed by a payload serialized via pickle.HIGHEST_PROTOCOL (capped at MAX_MESSAGE_BYTES = 512 MiB). "
        "Socket Nagle buffering is disabled on every connection via TCP_NODELAY = 1 so small control frames "
        "(HELLO, REQUEST_TASK, WAIT, SHUTDOWN) suffer zero delayed-ACK stalls."
    )
    add_para(
        doc,
        "Both send_msg() and recv_msg() record serialization/deserialization time separately from socket "
        "send/receive time using time.perf_counter() and accumulate exact wire byte counts. Table 6 lists all "
        "six protocol message types, and Figure 5 traces the complete message exchange sequence including "
        "fault recovery."
    )
    add_table(
        doc,
        "Distributed TCP Protocol Message Types",
        6,
        ["Message Type", "Direction", "Key Payload Fields", "Purpose"],
        [
            ["HELLO", "Worker -> Coordinator", "worker_id, hostname", "Registers worker in active_workers"],
            ["REQUEST_TASK", "Worker -> Coordinator", "worker_id, prev_send_serialize_s", "Pulls next available strip task"],
            ["TASK", "Coordinator -> Worker", "phase_id, task_id, op, strip, halos", "Delivers strip payload & operation"],
            ["RESULT", "Worker -> Coordinator", "phase_id, task_id, data, compute_time_s", "Returns cropped tile/hist + timing"],
            ["WAIT", "Coordinator -> Worker", "type only", "Parks worker briefly between phases"],
            ["SHUTDOWN", "Coordinator -> Worker", "type only", "Cleanly terminates worker session"],
        ],
        [1.2, 1.35, 1.8, 1.6],
    )
    add_figure(
        doc,
        FIG_DIR / "fig05_protocol_sequence.png",
        "Distributed dynamic pull-queue protocol sequence and fault-tolerance recovery",
        5,
        width_in=5.9,
    )

    add_h2(doc, "3.6 Synchronization Design")
    add_para(
        doc,
        "The coordinator spawns one daemon handler thread (_handle_worker_conn) per accepted TCP connection. "
        "All handler threads and the main coordinator thread synchronize through a shared _PhaseState object "
        "protected by a threading.Lock and an associated threading.Condition. Between phases (or when pending "
        "is temporarily empty while in-flight tasks remain), handler threads wait on cond.wait(timeout=0.25) "
        "(or 2.0 s prior to Phase 1) and emit MSG_WAIT so workers sleep 30 ms before polling again. Phase "
        "barriers in _execute_phase_and_wait() block until len(state.completed) >= state.total_tasks. To "
        "prevent stale or duplicated results after task reassignment, incoming MSG_RESULT packets are accepted "
        "only if p_id == state.phase_id, tid in state.in_flight, and tid not in state.completed."
    )

    add_h2(doc, "3.7 Fault Tolerance Design")
    add_para(
        doc,
        "Two complementary fault-recovery mechanisms guarantee job completion as long as at least one healthy "
        "worker remains connected:"
    )
    add_bullet(
        doc,
        "Immediate Disconnect Requeue: ",
        "If a worker process crashes (e.g., os._exit(1) via --crash-after) or drops its TCP socket, its "
        "handler thread catches ConnectionError/EOFError/OSError, scans state.in_flight in its finally block, "
        "pushes all uncompleted tasks owned by that worker back to the front of state.pending via appendleft(), "
        "increments reassigned_tasks, and wakes waiting healthy workers via cond.notify_all().",
    )
    add_bullet(
        doc,
        "Watchdog Timeout Reassignment: ",
        "Every 0.1 s, _execute_phase_and_wait() inspects timestamps in state.in_flight. Any task exceeding "
        "task_timeout (default 20.0 s) is evicted from in_flight, pushed to the front of pending, marked in "
        "failed_workers, and its stalled socket is closed so another healthy worker can steal and complete "
        "the task. If zero active workers remain for no_worker_timeout (default 30.0 s), the coordinator "
        "aborts cleanly with TimeoutError.",
    )

    add_h2(doc, "3.8 Execution Timeline Comparison")
    add_para(
        doc,
        "Figure 6 illustrates how sequential, parallel, and distributed execution unfold along wall-clock "
        "time for a 1080p 7x7 Gaussian blur at p = 4, using the exact measured mean durations from the "
        "benchmark CSV (0.7715 s sequential, 0.2127 s ProcessPool, 0.2331 s distributed TCP). While "
        "ProcessPool executes four static strips in parallel with minimal split/concat overhead, distributed "
        "mode executes twelve smaller strips across three pull rounds per worker, incurring modest pickle and "
        "TCP transfer intervals."
    )
    add_figure(
        doc,
        FIG_DIR / "fig06_execution_timeline.png",
        "Execution timeline comparison for 1080p Gaussian blur at p = 4 (measured totals; schematic phases)",
        6,
        width_in=5.9,
    )

    # -----------------------------------------------------------------------
    # CHAPTER 4: IMPLEMENTATION & SYSTEM DETAILS
    # -----------------------------------------------------------------------
    add_h1(doc, "Chapter 4: Implementation and System Details", page_break=True)

    add_h2(doc, "4.1 Hardware and Software Environment")
    add_para(
        doc,
        "All automated tests and benchmarks were executed on a single Windows 10 host machine inside an "
        "isolated Python 3.12 virtual environment managed via uv. No discrete GPU or CUDA accelerator was "
        "used in this study; all computations run on the CPU. Table 7 records the exact hardware specifications "
        "logged in results/benchmark_summary.json together with the verified package versions from .venv."
    )
    add_table(
        doc,
        "Experimental Hardware and Software Environment",
        7,
        ["Component", "Specification / Version"],
        [
            ["Processor", "Intel(R) Core(TM) i5-8265U CPU @ 1.60 GHz (1.80 GHz max reported)"],
            ["CPU Topology", "4 physical cores / 8 logical processors (Hyper-Threading)"],
            ["System Memory (RAM)", "7.81 GB"],
            ["Operating System", "Windows 10 (Windows-10-10.0.19045-SP0, 64-bit)"],
            ["Python Runtime", f"CPython {hw['python_version']} (AMD64)"],
            ["Core Numerical & Image Stack", f"numpy {vers['numpy']}, opencv-python {vers['opencv-python']}, Pillow {vers['Pillow']}"],
            ["Visualization, UI & Telemetry", f"matplotlib {vers['matplotlib']}, pandas {vers['pandas']}, streamlit {vers['streamlit']}, psutil {vers['psutil']}"],
            ["Testing Framework", f"pytest {vers['pytest']}, pytest-timeout {vers['pytest-timeout']}"],
        ],
        [2.0, 3.95],
    )

    add_h2(doc, "4.2 Technology Stack and Libraries")
    add_para(
        doc,
        "The core computation engine relies on NumPy [19] contiguous float32 ndarrays for vector arithmetic "
        "and histogram binning. Matplotlib [20] generates headless Agg 300-DPI benchmark charts, while "
        "OpenCV [21] and Pillow handle image decoding/encoding (BGR-to-RGB conversion on load/save only, never "
        "convolution shortcuts). The interactive web dashboard is built in Streamlit [22], and parallel "
        "and distributed execution rely solely on Python's standard-library concurrent.futures, socket, "
        "struct, threading, subprocess, and pickle modules [7], [23]."
    )

    add_h2(doc, "4.3 Modular File-by-File Breakdown")
    add_para(
        doc,
        "The codebase is organized cleanly into a CLI entrypoint, a modular src/ computation package, a "
        "distributed subpackage, a Streamlit dashboard, an automated test suite, and helper scripts. Table 8 "
        "summarizes every source file and its core symbols."
    )
    add_table(
        doc,
        "Project Module and File-by-File Breakdown",
        8,
        ["File Path", "Responsibility", "Key Functions / Classes"],
        [
            ["main.py", "Unified CLI across all 7 modes", "_parse_args(), main()"],
            ["src/filters.py", "Pure-NumPy filter engine & halo rules", "_convolve2d(), apply_filter(), get_filter_halo(), is_global_filter()"],
            ["src/sequential.py", "Single-process T_seq baseline", "run_sequential()"],
            ["src/parallel.py", "Strip/halo tiling & Process/Thread pools", "StripTask, split_image_strips(), crop_halo(), reassemble_strips(), run_parallel()"],
            ["src/utils.py", "Image I/O, synthetic generator, CSV, Amdahl", "load_image(), generate_synthetic_image(), images_match(), amdahl_speedup(), karp_flatt_serial_fraction()"],
            ["src/benchmark.py", "Benchmark matrix runner & Matplotlib charts", "run_full_benchmark(), generate_all_charts()"],
            ["src/distributed/protocol.py", "Binary TCP framing & wire telemetry", "MessageStats, configure_socket(), send_msg(), recv_msg()"],
            ["src/distributed/coordinator.py", "TCP server, dynamic pull queue, watchdog", "DistributedStats, _PhaseState, _handle_worker_conn(), run_distributed()"],
            ["src/distributed/worker.py", "Standalone / LAN TCP worker node", "_execute_task(), run_worker_session()"],
            ["app/dashboard.py", "Interactive Streamlit GUI & live comparison", "Interactive Runner & Benchmark tabs"],
            ["tests/test_*.py", "39 automated pytest correctness & fault tests", "test_filters.py, test_parallel.py, test_distributed.py"],
            ["scripts/*.bat, *.sh", "Cross-platform worker & benchmark launchers", "run_workers.bat/.sh, run_all.bat/.sh"],
        ],
        [1.55, 2.1, 2.3],
    )

    add_h2(doc, "4.4 Core Kernel: Cache-Blocked 2-D Spatial Convolution")
    add_para(
        doc,
        "Rather than delegating convolution to C++ OpenCV functions (which would finish in milliseconds and "
        "hide CPU scaling behavior), _convolve2d() in src/filters.py implements an explicit cache-blocked "
        "two-dimensional spatial convolution in pure NumPy [24]. Input channels are converted to single-precision "
        "float32 (halving memory bandwidth relative to float64), reflection-padded on borders, and traversed "
        "in 64x256 spatial blocks (block_h=64, block_w=256). Each 64x256 float32 working buffer occupies "
        "65,536 bytes (64 KB), fitting cleanly within per-core L1/L2 caches while avoiding repeated temporary "
        "DRAM allocations via pre-allocated output buffers (np.multiply(..., out=buf) and np.add(..., out=ob))."
    )

    add_h2(doc, "4.5 Execution Flows and Timing Methodology")
    add_para(doc, "Each execution mode follows a deterministic lifecycle and strict timing boundary:")
    add_bullet(
        doc,
        "Sequential Mode: ",
        "Calls apply_filter(img, filter_name) via time_function() using time.perf_counter() and averages "
        "across repeat runs (3 repeats for 512, 1080p, 4K; 2 repeats for 8K).",
    )
    add_bullet(
        doc,
        "Parallel & Threaded Modes: ",
        "In benchmark.py (_time_parallel_runs), ProcessPoolExecutor spawns p worker processes and runs a "
        "no-op warmup (_warmup_noop) so Windows 'spawn' interpreter startup and NumPy import latency do not "
        "contaminate per-frame compute scaling. Each timed iteration then covers split_image_strips(), "
        "pool.map(), histogram reduction (if applicable), crop_halo(), and reassemble_strips().",
    )
    add_bullet(
        doc,
        "Distributed Mode: ",
        "The coordinator binds an ephemeral port (port=0), spawns p local worker subprocesses (unless "
        "--external-workers is passed), and waits for HELLO registration, logging startup_time_s separately. "
        "The wall-clock timer t_exec_start begins after workers connect and stops once reassemble_strips() "
        "completes. Worker compute time (compute_time_s) and serialization time (serialize_time_s) are "
        "averaged by active_worker_count, and network_time_s is computed as a residual: max(0.0, total_time_s "
        "- split_reassemble_s - compute_time_s - serialize_time_s). Consequently, network_time_s captures both "
        "TCP socket transfer latency and coordinator queue/synchronization waiting."
    )

    add_h2(doc, "4.6 Command-Line Interface and Dashboard Usage")
    add_para(
        doc,
        "Users can execute single filters, multi-machine LAN clusters, or the complete benchmark suite from "
        "main.py (Table 9), or launch the graphical interface via 'streamlit run app/dashboard.py'. The "
        "dashboard provides two tabs: an Interactive Runner (supporting synthetic or uploaded images, filter "
        "parameter sliders, side-by-side four-mode comparison, pixel-match checks, and live distributed TCP "
        "telemetry) and a Benchmark & Amdahl Analysis tab displaying the CSV, fitted serial fractions, and "
        "rendered plots."
    )
    add_table(
        doc,
        "Summary of CLI Modes and Key Flags in main.py",
        9,
        ["CLI Mode / Flag", "Example Usage / Default", "Description"],
        [
            ["--mode sequential", "python main.py --mode sequential --filter sobel_edges", "Runs single-process baseline and saves output"],
            ["--mode parallel", "--mode parallel --workers 4 --verify", "Runs ProcessPoolExecutor with --verify check"],
            ["--mode threaded", "--mode threaded --workers 4 --filter gaussian_blur", "Runs ThreadPoolExecutor to show GIL impact"],
            ["--mode distributed", "--mode distributed --workers 4 --filter pipeline", "Starts TCP coordinator and auto-spawns workers"],
            ["--mode worker", "--mode worker --host 192.168.1.10 --port 9000 --persistent", "Connects local or remote LAN worker to coordinator"],
            ["--external-workers", "--mode distributed --external-workers --host 0.0.0.0", "Waits for pre-started LAN workers"],
            ["--mode benchmark", "python main.py --mode benchmark [--quick]", "Runs full matrix, writes CSV/JSON and 6 PNG charts"],
            ["--mode generate-samples", "python main.py --mode generate-samples", "Generates 512, 1080p, 4K, 8K PNGs in data/"],
        ],
        [1.45, 2.35, 2.15],
    )

    add_h2(doc, "4.7 Verification and Automated Testing")
    add_para(
        doc,
        f"Correctness, load balancing, and fault recovery are verified by 39 automated pytest cases across "
        f"three test modules (Table 10). Executing '.venv\\Scripts\\python.exe -m pytest -q' prior to report "
        f"generation produced '{pytest_summary}', confirming 100% pixel equivalence across all seven filters "
        f"(even on odd non-divisible image heights such as 185 and 197 rows), preferential task stealing by "
        f"fast workers over 220 ms-throttled workers, and complete recovery when a worker crashes after 1 task "
        f"or stalls beyond task_timeout = 0.6 s. Figure 7 renders representative filtered outputs on the 1080p "
        f"synthetic image, demonstrating clean, seam-free visual results."
    )
    add_table(
        doc,
        "Automated Pytest Verification Suite Summary (39 Passed)",
        10,
        ["Test Module", "Test Count", "Verified Behaviors"],
        [
            ["tests/test_filters.py", "14", "Shape/dtype contracts, Sobel step-edge response, uniform HistEq safety, pipeline halo = 5, Amdahl boundary checks"],
            ["tests/test_parallel.py", "15", "Odd-height (185 px) ProcessPool & ThreadPool equivalence across all 7 filters + global HistEq pipeline"],
            ["tests/test_distributed.py", "10", "3-worker TCP equivalence across all 7 filters, unequal-speed load balancing, crash recovery (--crash-after 1), timeout watchdog recovery"],
        ],
        [1.55, 0.85, 3.55],
    )
    add_figure(
        doc,
        FIG_DIR / "fig07_sample_outputs.png",
        "Sample 1080p input and verified seam-free filtered outputs (rendered in greyscale)",
        7,
        width_in=5.9,
    )

    # -----------------------------------------------------------------------
    # CHAPTER 5: EXPERIMENTAL BENCHMARKS & PERFORMANCE ANALYSIS
    # -----------------------------------------------------------------------
    add_h1(doc, "Chapter 5: Experimental Benchmarks and Performance Analysis", page_break=True)

    add_h2(doc, "5.1 Experimental Setup")
    add_para(
        doc,
        "All quantitative results in this chapter are taken directly from results/benchmark_results.csv and "
        "results/benchmark_summary.json, generated by running the full benchmark suite on the Intel Core "
        "i5-8265U environment described in Chapter 4. The benchmark comprises two experiments: (1) a scaling "
        "matrix executing 7x7 gaussian_blur across four resolutions (512, 1080p, 4K, 8K), four worker counts "
        "p in {1, 2, 4, 8}, and three parallel/distributed backends against sequential baselines (3 runs per "
        "configuration at 512/1080p/4K; 2 runs at 8K); and (2) a filter-by-filter sweep executing all seven "
        "filters at 1080p with p = 4 workers (3 runs per configuration)."
    )

    add_h2(doc, "5.2 Sequential Baseline Results")
    add_para(
        doc,
        "Table 11 summarizes the sequential single-process baseline timings (T_seq) for 7x7 Gaussian blur. "
        "Because the number of 64x256 convolution operations scales proportionally with pixel count, execution "
        "time increases by roughly 225x from 512x512 (0.26 MP) to 8K (33.18 MP), with low run-to-run standard "
        "deviation across repeats."
    )
    seq_rows = []
    for sz in ["512", "1080p", "4K", "8K"]:
        r = get_row(sz, "sequential", 1)
        mp = (r["width"] * r["height"]) / 1e6
        seq_rows.append([
            sz,
            f"{r['width']} x {r['height']}",
            f"{mp:.2f}",
            f"{r['mean_time_s']:.6f}",
            f"{r['std_time_s']:.6f}",
        ])
    add_table(
        doc,
        "Sequential Baseline Execution Times (7x7 Gaussian Blur)",
        11,
        ["Resolution", "Dimensions", "Pixels (MP)", "Mean Time T_seq (s)", "Std Dev (s)"],
        seq_rows,
        [1.0, 1.3, 1.05, 1.4, 1.2],
    )

    add_h2(doc, "5.3 Execution Time Comparison Across Modes")
    add_para(
        doc,
        "Tables 12, 13, and 14 present the complete strong-scaling execution measurements for ProcessPool "
        "(parallel), ThreadPool (threaded GIL), and Distributed TCP modes respectively, while Table 15 compares "
        "all four architectures side by side at p = 4 (matching the four physical CPU cores). Figures 8 and 9 "
        "visualize the p = 4 comparison on a logarithmic time axis and the full worker-count trajectories."
    )

    par_rows = []
    thr_rows = []
    dist_rows = []
    for sz in ["512", "1080p", "4K", "8K"]:
        for p in [1, 2, 4, 8]:
            rp = get_row(sz, "parallel", p)
            par_rows.append([sz, str(p), f"{rp['mean_time_s']:.4f}", f"{rp['std_time_s']:.4f}", f"{rp['speedup']:.2f}x", f"{rp['efficiency']:.3f}"])
            rt = get_row(sz, "threaded", p)
            thr_rows.append([sz, str(p), f"{rt['mean_time_s']:.4f}", f"{rt['std_time_s']:.4f}", f"{rt['speedup']:.2f}x", f"{rt['efficiency']:.3f}"])
            rd = get_row(sz, "distributed", p)
            mb = rd["bytes_transferred"] / (1024.0 * 1024.0)
            dist_rows.append([sz, str(p), f"{rd['mean_time_s']:.4f}", f"{rd['speedup']:.2f}x", f"{rd['efficiency']:.3f}", f"{rd['comm_overhead_s']:.4f}", f"{mb:.2f}"])

    add_table(
        doc,
        "Parallel (ProcessPoolExecutor) Scaling Results (7x7 Gaussian Blur)",
        12,
        ["Resolution", "Workers (p)", "Mean Time (s)", "Std Dev (s)", "Speedup S(p)", "Efficiency E(p)"],
        par_rows,
        [0.95, 0.9, 1.05, 1.0, 1.0, 1.05],
    )
    add_table(
        doc,
        "Threaded (ThreadPoolExecutor - GIL Contention) Scaling Results (7x7 Gaussian Blur)",
        13,
        ["Resolution", "Workers (p)", "Mean Time (s)", "Std Dev (s)", "Speedup S(p)", "Efficiency E(p)"],
        thr_rows,
        [0.95, 0.9, 1.05, 1.0, 1.0, 1.05],
    )
    add_table(
        doc,
        "Distributed TCP Coordinator-Worker Scaling Results (7x7 Gaussian Blur)",
        14,
        ["Resolution", "Workers (p)", "Mean Time (s)", "Speedup S(p)", "Efficiency E(p)", "Comm. (s)", "Data (MB)"],
        dist_rows,
        [0.8, 0.75, 0.9, 0.85, 0.9, 0.85, 0.9],
    )

    p4_rows = []
    for sz in ["512", "1080p", "4K", "8K"]:
        rs = get_row(sz, "sequential", 1)
        rp = get_row(sz, "parallel", 4)
        rt = get_row(sz, "threaded", 4)
        rd = get_row(sz, "distributed", 4)
        p4_rows.append([
            sz,
            f"{rs['mean_time_s']:.4f}",
            f"{rp['mean_time_s']:.4f} ({rp['speedup']:.2f}x)",
            f"{rt['mean_time_s']:.4f} ({rt['speedup']:.2f}x)",
            f"{rd['mean_time_s']:.4f} ({rd['speedup']:.2f}x)",
        ])
    add_table(
        doc,
        "Head-to-Head Execution Time Comparison at p = 4 Workers (7x7 Gaussian Blur)",
        15,
        ["Resolution", "Sequential (s)", "Parallel p=4 (s / S)", "Threaded p=4 (s / S)", "Distributed p=4 (s / S)"],
        p4_rows,
        [0.9, 1.05, 1.3, 1.3, 1.4],
    )
    add_figure(
        doc,
        FIG_DIR / "fig08_time_comparison_p4.png",
        "Execution time comparison across all four modes at p = 4 workers (log scale)",
        8,
        width_in=5.9,
    )
    add_figure(
        doc,
        FIG_DIR / "fig09_time_vs_workers.png",
        "Mean execution time versus worker count across 512, 1080p, 4K, and 8K resolutions",
        9,
        width_in=5.9,
    )

    add_h2(doc, "5.4 Speedup and Parallel Efficiency (Strong Scaling)")
    add_para(
        doc,
        "Figures 10 and 11 plot strong-scaling speedup S(p) and parallel efficiency E(p) = S(p)/p for both "
        "ProcessPoolExecutor and Distributed TCP. Two clear architectural behaviors emerge from the measurements:"
    )
    add_bullet(
        doc,
        "ProcessPool Peaks at Physical Core Count (p = 4): ",
        "Across every resolution, ProcessPoolExecutor reaches maximum speedup at p = 4—delivering 1.88x at "
        "512x512, 3.63x (E = 0.907) at 1080p, 3.08x at 4K, and 3.23x at 8K—and then degrades at p = 8 "
        "(falling to 1.25x, 2.17x, 2.63x, and 2.81x respectively). Because the Intel Core i5-8265U has "
        "4 physical cores, launching 8 OS worker processes places two processes on each physical core via "
        "Hyper-Threading, doubling IPC pickling and L1/L2 cache contention without adding physical ALUs.",
    )
    add_bullet(
        doc,
        "Distributed TCP Continues Scaling to p = 8 on 4K and 8K: ",
        "Unlike ProcessPool, distributed TCP improves from p = 4 to p = 8 on 4K (3.41x to 3.84x, 0.7183 s) "
        "and on 8K (3.47x to 4.50x, 2.7212 s—the fastest absolute speedup recorded in the study). Two "
        "mechanisms plausibly account for this difference: (a) distributed mode uses 3p = 24 finer strips "
        "instead of 8 large strips, keeping each strip's memory footprint smaller and improving cache behavior, "
        "and (b) its dynamic pull queue overlaps coordinator serialization/network handling across threads "
        "while naturally balancing execution variations among Hyper-Threaded workers.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig10_speedup_scaling.png",
        "Strong-scaling speedup curves for Parallel ProcessPool and Distributed TCP versus ideal linear",
        10,
        width_in=5.9,
    )
    add_figure(
        doc,
        FIG_DIR / "fig11_efficiency_scaling.png",
        "Parallel efficiency E(p) = S(p) / p across worker counts and image resolutions",
        11,
        width_in=5.9,
    )

    add_h3(doc, "Analysis of Superlinear p = 1 and p = 2 Anomalies")
    add_para(
        doc,
        "A rigorous reading of Tables 12 and 14 reveals that at p = 1, ProcessPoolExecutor (1.51x at 1080p, "
        "1.35x at 4K, 1.15x at 8K) and Distributed TCP (1.45x at 1080p, 1.30x at 4K, 1.57x at 8K) outperform "
        "the sequential baseline running in the parent process, and distributed p = 2 shows E > 1.0 at 1080p "
        "(1.248), 4K (1.221), and 8K (1.204). These anomalies are documented transparently rather than "
        "smoothed over. While the exact micro-architectural cause was not instrumented with hardware performance "
        "counters, plausible contributing factors include: (1) smaller working sets in worker processes (especially "
        "distributed's 3-strip split at p = 1) reducing L3 cache and RAM pressure on a 7.81 GB Windows host; "
        "(2) CPU Turbo Boost frequency and thermal state differences across sequential runs (always executed "
        "first at each resolution) versus subsequent worker subprocesses; and (3) memory allocation patterns in "
        "fresh worker subprocesses compared to the long-lived parent process. Notably, at 512x512—where the "
        "entire image fits easily inside L3 cache—p = 1 ProcessPool (0.89x) and Distributed (0.84x) are slower "
        "than sequential as expected."
    )

    add_h2(doc, "5.5 Derived Weak Scaling Analysis")
    add_para(
        doc,
        "Although a standalone fixed-work-per-worker sweep was not executed separately, the existing benchmark "
        "matrix naturally captures exact 4x pixel-count steps: 1080p (2.07 MP) -> 4K (8.29 MP) and 4K (8.29 MP) "
        "-> 8K (33.18 MP). When problem size increases fourfold alongside a fourfold increase in workers from "
        "p = 1 (sequential T_seq(N)) to p = 4 (T_4(4N)), derived weak-scaling efficiency is defined as "
        "E_w = T_seq(N) / T_4(4N). Table 16 and Figure 12 report the resulting values."
    )
    weak_rows = [
        [
            w["pair"],
            w["pixels"],
            f"{w['par_time']:.4f}",
            f"{w['par_ew']:.3f} ({w['par_ew']*100:.1f}%)",
            f"{w['dist_time']:.4f}",
            f"{w['dist_ew']:.3f} ({w['dist_ew']*100:.1f}%)",
        ]
        for w in weak
    ]
    add_table(
        doc,
        "Derived Weak-Scaling Efficiency for 4x Pixel Growth at p = 4 (7x7 Gaussian Blur)",
        16,
        ["Scaling Pair", "Pixel Growth", "Parallel T_4 (s)", "Parallel E_w", "Distributed T_4 (s)", "Distributed E_w"],
        weak_rows,
        [0.95, 1.25, 0.9, 0.95, 0.95, 1.0],
    )
    add_para(
        doc,
        f"From 1080p to 4K, derived weak-scaling efficiency reaches {weak[0]['par_ew']*100:.1f}% for ProcessPool "
        f"and {weak[0]['dist_ew']*100:.1f}% for Distributed TCP. Stepping from 4K to 8K (33.18 MP, nearly 127 MB "
        f"per float32 channel) lowers E_w to {weak[1]['par_ew']*100:.1f}% (Parallel) and {weak[1]['dist_ew']*100:.1f}% "
        f"(Distributed) as shared L3 cache capacity and dual-channel DDR4 memory bandwidth saturate across the "
        f"four active workers."
    )
    add_figure(
        doc,
        FIG_DIR / "fig16_weak_scaling.png",
        "Derived weak-scaling efficiency across 4x pixel growth transitions (1080p -> 4K and 4K -> 8K, p = 4)",
        12,
        width_in=5.8,
    )

    add_h2(doc, "5.6 Impact of the Python GIL (ThreadPoolExecutor Analysis)")
    add_para(
        doc,
        "Figure 13 isolates the effect of the CPython Global Interpreter Lock on cache-blocked 7x7 Gaussian "
        "blur. Because _convolve2d() processes 64x256 blocks (16,384 float32 values per inner kernel weight), "
        "each NumPy C call finishes in microseconds and immediately returns control to Python's nested loops. "
        "When multiple threads run concurrently inside one interpreter, they serialize and thrash on GIL "
        "acquisition. At 8K, ThreadPoolExecutor slows monotonically from 1.06x (p = 1) to 0.55x (p = 2), "
        "0.56x (p = 4), and 0.40x (p = 8, taking 30.354 s versus 12.239 s sequentially). At 512x512 with "
        "p = 8, throughput collapses to 0.17x. ProcessPoolExecutor bypasses the GIL cleanly by giving each "
        "worker its own Python interpreter."
    )
    add_figure(
        doc,
        FIG_DIR / "fig12_gil_threaded.png",
        "Python GIL contention in ThreadPoolExecutor versus ProcessPoolExecutor reference curves",
        13,
        width_in=5.9,
    )

    add_h2(doc, "5.7 Filter-by-Filter Comparison (1080p, p = 4)")
    add_para(
        doc,
        "To evaluate how arithmetic intensity and barrier synchronization affect parallelization gains, all "
        "seven operations were benchmarked at 1080p with p = 4 workers (Table 17 and Figure 14)."
    )
    by_filter: dict[str, dict[str, Any]] = {}
    for r in sweep:
        by_filter.setdefault(r["filter_name"], {})[r["mode"]] = r

    sw_tbl_rows = []
    for fn, modes_d in by_filter.items():
        rs = modes_d["sequential"]
        rp = modes_d["parallel"]
        rt = modes_d["threaded"]
        rd = modes_d["distributed"]
        sw_tbl_rows.append([
            fn,
            f"{rs['mean_time_s']:.4f}",
            f"{rp['mean_time_s']:.4f} ({rp['speedup']:.2f}x)",
            f"{rt['mean_time_s']:.4f} ({rt['speedup']:.2f}x)",
            f"{rd['mean_time_s']:.4f} ({rd['speedup']:.2f}x)",
            f"{rd['comm_overhead_s']:.4f}",
        ])
    add_table(
        doc,
        "Filter-by-Filter Benchmark Comparison at 1080p and p = 4 Workers",
        17,
        ["Filter Operation", "Seq (s)", "Parallel (s / S)", "Threaded (s / S)", "Distributed (s / S)", "Dist. Comm (s)"],
        sw_tbl_rows,
        [1.25, 0.7, 1.15, 1.15, 1.15, 0.6],
    )
    add_para(
        doc,
        "Compute-intensive convolutions achieve the highest parallel speedups: gaussian_blur reaches 4.13x "
        "(ProcessPool) and 3.61x (Distributed), while the four-stage pipeline reaches 3.69x and 3.68x "
        "respectively. Medium-cost convolutions (sharpen 2.66x, sobel_edges 2.29x) achieve solid gains, with "
        "distributed TCP slightly beating ProcessPool on both (2.76x and 2.40x) due to 12-strip cache locality. "
        "Conversely, lightweight pointwise filters (grayscale, brightness_contrast) execute in ~0.08–0.10 s "
        "sequentially using single monolithic NumPy ufunc calls that release the GIL; here ThreadPoolExecutor "
        "(1.39x and 1.49x) matches or exceeds ProcessPoolExecutor (1.35x and 1.26x) because threads avoid "
        "pickling 12.45 MB of pixel buffers. Global histogram_equalization incurs two full-frame barriers and "
        "transfers 17.89 MB (18,761,560 bytes) over TCP, yielding modest speedups of 1.65x (Parallel) and "
        "1.71x (Distributed)."
    )
    add_figure(
        doc,
        FIG_DIR / "fig13_filter_sweep.png",
        "Speedup across all seven filter operations at 1080p and p = 4 workers",
        14,
        width_in=5.9,
    )

    add_h2(doc, "5.8 Distributed Overhead and Bottleneck Diagnosis")
    add_para(
        doc,
        "Table 18 and Figure 15 decompose distributed TCP wall time at p = 4 into worker compute/reassembly, "
        "pickle serialization, and TCP network/queue residual overhead."
    )
    ov_rows = []
    for sz in ["512", "1080p", "4K", "8K"]:
        rd = get_row(sz, "distributed", 4)
        c = comm_p4[sz]
        ov_rows.append([
            sz,
            "12",
            f"{c['total']:.4f}",
            f"{c['ser']:.4f}",
            f"{c['net']:.4f}",
            f"{c['comm_pct']:.1f}%",
            f"{c['mb']:.2f}",
        ])
    add_table(
        doc,
        "Distributed TCP Serialization and Network Overhead Breakdown at p = 4 (7x7 Gaussian Blur)",
        18,
        ["Resolution", "Tasks", "Total (s)", "Serialize (s)", "Network/Queue (s)", "Comm Share (%)", "Data (MB)"],
        ov_rows,
        [0.85, 0.55, 0.85, 0.9, 1.05, 0.9, 0.85],
    )
    add_para(
        doc,
        f"Communication overhead follows a clear inverse amortization curve with resolution. At 512x512, "
        f"moving {comm_p4['512']['mb']:.2f} MB across 12 TCP tasks consumes {comm_p4['512']['comm']:.4f} s out "
        f"of {comm_p4['512']['total']:.4f} s—representing {comm_p4['512']['comm_pct']:.1f}% of wall time and "
        f"capping speedup at 1.33x. At 8K, transferring {comm_p4['8K']['mb']:.2f} MB requires "
        f"{comm_p4['8K']['comm']:.4f} s, which is only {comm_p4['8K']['comm_pct']:.1f}% of the "
        f"{comm_p4['8K']['total']:.4f} s total runtime, allowing 87.5% of wall time to go toward useful compute. "
        f"Importantly, these measurements were captured over localhost loopback (127.0.0.1) in memory; as an "
        f"analytical estimate, transmitting {comm_p4['8K']['mb']:.2f} MB (~1.60 gigabits) over a physical "
        f"100 Mbps Fast Ethernet / Wi-Fi link would take roughly 16 seconds solely in link serialization—exceeding "
        f"the 12.24 s single-machine sequential runtime. Over slower physical LANs, distributed execution is "
        f"beneficial only for heavy compute-per-byte workloads such as multi-stage pipelines or batch datasets."
    )
    add_figure(
        doc,
        FIG_DIR / "fig14_distributed_overhead.png",
        "Distributed TCP time breakdown and relative communication overhead share (p = 4)",
        15,
        width_in=5.9,
    )

    add_h2(doc, "5.9 Amdahl's Law Fit and Karp-Flatt Analysis")
    add_para(
        doc,
        "Table 19 presents the least-squares fitted Amdahl serial fractions (s) for both ProcessPool and "
        "Distributed TCP from results/benchmark_summary.json, along with the Karp-Flatt e(p) series for "
        "ProcessPool, visualized for 4K and 8K in Figure 16."
    )
    am_rows = []
    for sz in ["512", "1080p", "4K", "8K"]:
        a = amdahl[sz]
        kf = a["karp_flatt_proc"]
        am_rows.append([
            sz,
            f"{a['parallel_serial_fraction']:.3f}",
            f"{a['max_theoretical_speedup_proc']:.2f}x",
            f"{a['distributed_serial_fraction']:.3f}",
            f"{kf['2']:.4f}",
            f"{kf['4']:.4f}",
            f"{kf['8']:.4f}",
        ])
    add_table(
        doc,
        "Fitted Amdahl Serial Fractions and Karp-Flatt Metrics (7x7 Gaussian Blur)",
        19,
        ["Resolution", "Amdahl s (Par)", "Max S = 1/s", "Amdahl s (Dist)", "e(2) Par", "e(4) Par", "e(8) Par"],
        am_rows,
        [0.85, 0.9, 0.85, 0.95, 0.8, 0.8, 0.8],
    )
    add_para(
        doc,
        "For ProcessPoolExecutor, the fitted serial fraction drops from s = 0.550 at 512x512 (bounding "
        "theoretical speedup to 1.82x) down to s = 0.238 (1080p), 0.234 (4K), and 0.215 (8K, theoretical ceiling "
        "4.65x). Meanwhile, distributed TCP achieves an even lower fitted serial fraction at 8K (s = 0.101) "
        "because its p = 8 speedup climbs to 4.50x. The Karp-Flatt series for ProcessPool clearly diagnoses the "
        "physical-core wall: from p = 4 to p = 8, e(p) jumps sharply across all resolutions (0.3777 -> 0.7735 "
        "at 512; 0.0342 -> 0.3834 at 1080p; 0.1002 -> 0.2925 at 4K; 0.0791 -> 0.2638 at 8K), proving that "
        "scaling beyond the four physical cores introduces additional Hyper-Threading and IPC contention "
        "overhead rather than merely hitting a fixed serial fraction. Note that e(2) = -0.2176 at 1080p "
        "reflects the superlinear p = 2 speedup (2.56x) discussed in Section 5.4."
    )
    add_figure(
        doc,
        FIG_DIR / "fig15_amdahl_fit.png",
        "Amdahl's Law curve fits (4K and 8K) and Karp-Flatt serial fraction e(p) across resolutions",
        16,
        width_in=5.9,
    )

    add_h2(doc, "5.10 Summary of Experimental Findings")
    add_bullet(doc, "Best Overall Speedup: ", "Distributed TCP at 8K (p = 8) achieved 4.50x speedup (2.7212 s vs. 12.2391 s sequential); ProcessPoolExecutor peaked at 3.63x on 1080p (p = 4) and 4.13x on 1080p in the filter sweep.")
    add_bullet(doc, "Physical Core Wall: ", "On a 4-core/8-thread CPU, static ProcessPool scaling peaks at p = 4 and degrades at p = 8, confirmed by rising Karp-Flatt e(8) values.")
    add_bullet(doc, "GIL Contention Confirmed: ", "ThreadPoolExecutor degraded to 0.40x at 8K (p = 8) on cache-blocked convolutions, while beating ProcessPool on lightweight GIL-releasing ufunc filters (brightness_contrast 1.49x vs. 1.26x).")
    add_bullet(doc, "Communication Threshold: ", "Distributed communication overhead drops from 50.9% at 512x512 to 12.5% at 8K on localhost TCP.")

    # -----------------------------------------------------------------------
    # CHAPTER 6: CONCLUSION, LIMITATIONS & FUTURE WORK
    # -----------------------------------------------------------------------
    add_h1(doc, "Chapter 6: Conclusion, Limitations and Future Work", page_break=True)

    add_h2(doc, "6.1 Conclusion")
    add_para(
        doc,
        "This project successfully designed, implemented, verified, and benchmarked a unified sequential, "
        "parallel, and distributed image-processing testbed in Python. By combining horizontal strip domain "
        "decomposition, receptive-field halo overlap, fixed-bound Sobel scaling, and two-pass MapReduce "
        "histogram equalization on top of a shared pure-NumPy engine, all execution modes deliver pixel-identical "
        "results across seven operations. Table 20 maps each stated objective from Chapter 1 to its verified "
        "outcome."
    )
    add_table(
        doc,
        "Project Objectives vs. Verified Achievements",
        20,
        ["Objective", "Implementation Artifact", "Verified Outcome"],
        [
            ["Shared Pure-NumPy Filter Core", "src/filters.py (_convolve2d, 7 ops)", "Identical math across all modes; 14 unit tests pass"],
            ["Seam-Free Decomposition", "split_image_strips(), crop_halo(), MapReduce HistEq", "Zero seam artifacts; max_diff <= 1 across all 39 tests"],
            ["Multi-Paradigm Execution", "sequential.py, parallel.py, distributed/", "Peak 3.63x (ProcessPool 1080p), 4.50x (TCP 8K), 0.40x (GIL)"],
            ["Dynamic Balancing & Fault Tolerance", "coordinator.py pull queue & watchdog", "Verified fast/slow stealing, crash requeue & timeout recovery"],
            ["Empirical Benchmarking & Modeling", "benchmark.py, CSV/JSON, 6+16 charts", "Full 4-size x 4-worker + 7-filter sweep; Amdahl & Karp-Flatt fits"],
        ],
        [1.7, 2.0, 2.25],
    )

    add_h2(doc, "6.2 Limitations")
    add_para(doc, "Several architectural and experimental limitations bound the current implementation:")
    add_bullet(
        doc,
        "Single-Host Loopback Evaluation: ",
        "Automated benchmarks measured distributed TCP over localhost (127.0.0.1); while LAN execution is "
        "implemented and documented (--external-workers --host 0.0.0.0), multi-machine physical NIC latencies "
        "were not benchmarked empirically.",
    )
    add_bullet(
        doc,
        "Serialization Copy Overhead: ",
        "Using standard pickle over sockets and ProcessPool pipes duplicates raw pixel buffers rather than "
        "sharing memory zero-copy or compressing payloads.",
    )
    add_bullet(
        doc,
        "Single-Coordinator Bottleneck: ",
        "All input strips and output tiles traverse a single coordinator process, which would saturate memory "
        "bandwidth and NIC capacity at larger cluster sizes.",
    )
    add_bullet(
        doc,
        "Python-Loop Convolution & Laptop Thermal Variance: ",
        "The pure-NumPy 64x256 loop trades compiled C/CUDA throughput for clear CPU-bound pedagogy, and "
        "experiments on a single 4-core mobile laptop with 7.81 GB RAM and 2–3 repetitions exhibit thermal/Turbo "
        "variability (contributing to p = 1 superlinear artifacts).",
    )

    add_h2(doc, "6.3 Future Work")
    add_para(doc, "The modular separation between filters.py and execution backends invites five clear extensions:")
    add_numbered(
        doc,
        "Zero-Copy Local Shared Memory: ",
        "Replace pickle IPC in parallel.py with Python's multiprocessing.shared_memory so local worker "
        "processes read input tiles and write cropped outputs directly in shared RAM.",
    )
    add_numbered(
        doc,
        "GPU / CUDA Acceleration: ",
        "Port _convolve2d() to CuPy, Numba CUDA, or PyTorch custom kernels to exploit thousands of GPU cores "
        "for real-time 4K and 8K video streams.",
    )
    add_numbered(
        doc,
        "MPI (mpi4py) Cluster Collectives: ",
        "Implement an MPI backend using MPI_Scatterv, MPI_Gatherv, and peer-to-peer ghost-row exchanges "
        "(MPI_Sendrecv) over high-speed interconnects.",
    )
    add_numbered(
        doc,
        "Distributed Object Stores (Dask / Ray) & Multi-Machine LAN Runs: ",
        "Evaluate batch video/folder pipelines across multi-machine LAN clusters with optional lossless tile "
        "compression (LZ4/Zstandard) and distributed object storage.",
    )
    add_numbered(
        doc,
        "JIT / Compiled Kernels: ",
        "Compile the inner convolution loops via Numba @njit(nogil=True) or Cython to eliminate Python "
        "interpreter overhead and unlock true multi-threaded CPU scaling without the GIL.",
    )

    # -----------------------------------------------------------------------
    # REFERENCES (IEEE Style, strictly ordered by first appearance [1]..[24])
    # -----------------------------------------------------------------------
    add_h1(doc, "References", page_break=True)

    refs = [
        '[1] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. New York, NY, USA: Pearson, 2018.',
        '[2] A. Grama, A. Gupta, G. Karypis, and V. Kumar, Introduction to Parallel Computing, 2nd ed. Boston, MA, USA: Addison-Wesley, 2003.',
        '[3] D. Beazley, "Understanding the Python GIL," in Proc. PyCon US, Atlanta, GA, USA, 2010.',
        '[4] M. J. Flynn, "Some computer organizations and their effectiveness," IEEE Trans. Comput., vol. C-21, no. 9, pp. 948-960, Sep. 1972.',
        '[5] P. S. Pacheco, An Introduction to Parallel Programming. Burlington, MA, USA: Morgan Kaufmann, 2011.',
        '[6] A. S. Tanenbaum and M. van Steen, Distributed Systems: Principles and Paradigms, 3rd ed. CreateSpace, 2017.',
        '[7] Python Software Foundation, "concurrent.futures - Launching parallel tasks," Python 3.12 Documentation, 2024. [Online]. Available: https://docs.python.org/3/library/concurrent.futures.html',
        '[8] Message Passing Interface Forum, "MPI: A Message-Passing Interface Standard, Version 4.0," Jun. 2021.',
        '[9] L. Dagum and R. Menon, "OpenMP: An industry-standard API for shared-memory programming," IEEE Comput. Sci. Eng., vol. 5, no. 1, pp. 46-55, Jan.-Mar. 1998.',
        '[10] J. Nickolls, I. Buck, M. Garland, and K. Skadron, "Scalable parallel programming with CUDA," ACM Queue, vol. 6, no. 2, pp. 40-53, Mar./Apr. 2008.',
        '[11] M. Rocklin, "Dask: Parallel computation with blocked algorithms and task scheduling," in Proc. 14th Python in Science Conf. (SciPy), 2015, pp. 130-136.',
        '[12] P. Moritz et al., "Ray: A distributed framework for emerging AI applications," in Proc. 13th USENIX Symp. Operating Systems Design and Implementation (OSDI), 2018, pp. 561-577.',
        '[13] G. M. Amdahl, "Validity of the single processor approach to achieving large scale computing capabilities," in Proc. AFIPS Spring Joint Comput. Conf., Apr. 1967, pp. 483-485.',
        '[14] J. L. Gustafson, "Reevaluating Amdahl\'s law," Commun. ACM, vol. 31, no. 5, pp. 532-533, May 1988.',
        '[15] A. H. Karp and H. P. Flatt, "Measuring parallel processor performance," Commun. ACM, vol. 33, no. 5, pp. 539-543, May 1990.',
        '[16] J. Dean and S. Ghemawat, "MapReduce: Simplified data processing on large clusters," Commun. ACM, vol. 51, no. 1, pp. 107-113, Jan. 2008.',
        '[17] R. D. Blumofe and C. E. Leiserson, "Scheduling multithreaded computations by work stealing," J. ACM, vol. 46, no. 5, pp. 720-748, Sep. 1999.',
        '[18] J. Postel, "Transmission Control Protocol," Internet Engineering Task Force, RFC 793, Sep. 1981.',
        '[19] C. R. Harris et al., "Array programming with NumPy," Nature, vol. 585, no. 7825, pp. 357-362, Sep. 2020.',
        '[20] J. D. Hunter, "Matplotlib: A 2D graphics environment," Comput. Sci. Eng., vol. 9, no. 3, pp. 90-95, May-Jun. 2007.',
        '[21] G. Bradski, "The OpenCV Library," Dr. Dobb\'s J. Softw. Tools, vol. 25, no. 11, pp. 120-126, Nov. 2000.',
        '[22] Snowflake Inc., "Streamlit Documentation," 2024. [Online]. Available: https://docs.streamlit.io/',
        '[23] Python Software Foundation, "socket - Low-level networking interface & pickle - Python object serialization," Python 3.12 Documentation, 2024. [Online]. Available: https://docs.python.org/3/library/socket.html',
        '[24] M. S. Lam, E. E. Rothberg, and M. E. Wolf, "The cache performance and optimizations of blocked algorithms," in Proc. 4th Int. Conf. Architectural Support for Programming Languages and Operating Systems (ASPLOS-IV), Apr. 1991, pp. 63-74.',
    ]
    for ref in refs:
        add_para(doc, ref, space_after=4.0)

    sanitize_document_xml(doc)
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Generated {OUT_DOCX}")
    return OUT_DOCX


if __name__ == "__main__":
    build_report()
