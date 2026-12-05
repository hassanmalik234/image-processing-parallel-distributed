"""
main.py – Unified CLI entrypoint for Sequential, Parallel, Threaded,
Distributed (Coordinator or Worker), Sample Generation, and Benchmarking.

Examples
--------
1. Sequential run:
    python main.py --mode sequential --filter sobel_edges --input data/sample_images/synthetic_1080p.png

2. Parallel run (multiprocessing):
    python main.py --mode parallel --filter sobel_edges --workers 4 --input img.jpg

3. Threaded run (GIL comparison):
    python main.py --mode threaded --filter gaussian_blur --workers 4 --input img.jpg

4. Distributed run (auto-spawns 4 local TCP worker processes):
    python main.py --mode distributed --filter pipeline --workers 4 --input img.jpg

5. Distributed across LAN machines:
    # Machine B / C (workers):
    python main.py --mode worker --host 192.168.1.10 --port 9000 --persistent
    # Machine A (coordinator):
    python main.py --mode distributed --external-workers --host 0.0.0.0 --port 9000 --filter sobel_edges --input img.jpg

6. Run full benchmark & generate CSV + charts:
    python main.py --mode benchmark
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark import run_full_benchmark
from src.distributed import run_distributed
from src.distributed.worker import run_worker_session
from src.filters import AVAILABLE_FILTERS
from src.parallel import get_max_workers, run_parallel
from src.sequential import run_sequential
from src.utils import (
    OUTPUT_DIR,
    ensure_dirs,
    ensure_sample_images,
    images_match,
    load_image,
    save_image,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Image Processing: Sequential vs Parallel vs Distributed CLI"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "sequential",
            "parallel",
            "threaded",
            "distributed",
            "worker",
            "benchmark",
            "generate-samples",
        ],
        help="Execution mode",
    )
    parser.add_argument(
        "--filter",
        default="sobel_edges",
        choices=AVAILABLE_FILTERS,
        help="Image processing filter to apply",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, get_max_workers()),
        help="Number of worker processes/threads",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input image (defaults to synthetic 1080p sample if omitted)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save processed output image",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of timed repetitions to average",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Coordinator host/IP for distributed or worker mode",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9000,
        help="Coordinator TCP port (use 0 for auto-assigned local port)",
    )
    parser.add_argument(
        "--external-workers",
        action="store_true",
        help="Wait for pre-started local/LAN workers instead of auto-spawning",
    )
    parser.add_argument(
        "--persistent",
        action="store_true",
        help="(Worker mode) Stay running across multiple coordinator jobs",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare parallel/distributed result against sequential baseline",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="(Benchmark mode) Run fast subset (512, 1080p, 4K, repeat=2)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ensure_dirs()

    if args.mode == "generate-samples":
        paths = ensure_sample_images()
        for label, p in paths.items():
            print(f"[samples] {label}: {p}")
        return

    if args.mode == "benchmark":
        if args.quick:
            run_full_benchmark(
                sizes=["512", "1080p", "4K"],
                repeat=2,
                include_filter_sweep=True,
            )
        else:
            run_full_benchmark(repeat=max(3, args.repeat))
        return

    if args.mode == "worker":
        import os
        import socket
        import time

        wid = f"{socket.gethostname()}-{os.getpid()}"
        if args.persistent:
            print(f"[worker {wid}] Listening/connecting to {args.host}:{args.port} (persistent)...")
            while True:
                try:
                    done = run_worker_session(
                        host=args.host,
                        port=args.port,
                        worker_id=wid,
                        connect_timeout=30.0,
                    )
                    if done > 0:
                        print(f"[worker {wid}] Completed {done} tasks; waiting for next job.")
                    time.sleep(0.2)
                except TimeoutError:
                    time.sleep(0.3)
                except KeyboardInterrupt:
                    print(f"[worker {wid}] Stopped.")
                    break
        else:
            done = run_worker_session(host=args.host, port=args.port, worker_id=wid)
            print(f"[worker {wid}] Completed {done} tasks.")
        return

    # Image processing modes: sequential, parallel, threaded, distributed
    if args.input:
        input_path = Path(args.input)
    else:
        samples = ensure_sample_images(["1080p"])
        input_path = samples["1080p"]
        print(f"[cli] No --input specified; using sample {input_path}")

    img = load_image(input_path)
    out_path = Path(args.output) if args.output else (
        OUTPUT_DIR / f"{input_path.stem}_{args.filter}_{args.mode}.png"
    )

    if args.mode == "sequential":
        out_img, elapsed = run_sequential(img, args.filter, repeat=args.repeat)
        save_image(out_img, out_path)
        print(
            f"[sequential] filter={args.filter} shape={img.shape} "
            f"time={elapsed:.4f}s -> {out_path}"
        )
        return

    if args.mode in ("parallel", "threaded"):
        backend = "process" if args.mode == "parallel" else "thread"
        out_img, elapsed = run_parallel(
            img,
            args.filter,
            workers=args.workers,
            backend=backend,
            repeat=args.repeat,
        )
        save_image(out_img, out_path)
        msg = (
            f"[{args.mode}] filter={args.filter} workers={args.workers} "
            f"shape={img.shape} time={elapsed:.4f}s -> {out_path}"
        )
        if args.verify:
            seq_img, t_seq = run_sequential(img, args.filter, repeat=1)
            ok, diff = images_match(seq_img, out_img, tolerance=1)
            msg += f" | speedup={t_seq / elapsed:.2f}x | match={ok} (max_diff={diff})"
        print(msg)
        return

    if args.mode == "distributed":
        out_img, stats = run_distributed(
            img,
            args.filter,
            workers=args.workers,
            host=args.host,
            port=args.port,
            external_workers=args.external_workers,
            repeat=args.repeat,
        )
        save_image(out_img, out_path)
        print(
            f"[distributed] filter={args.filter} workers_connected={stats.workers_connected} "
            f"tasks={stats.num_tasks} total_time={stats.total_time_s:.4f}s "
            f"(startup={stats.startup_time_s:.4f}s, compute={stats.compute_time_s:.4f}s, "
            f"serialize={stats.serialize_time_s:.4f}s, network={stats.network_time_s:.4f}s, "
            f"bytes={stats.bytes_sent + stats.bytes_recv:,}) -> {out_path}"
        )
        print(f"[distributed] Dynamic task distribution: {stats.tasks_per_worker}")
        if stats.reassigned_tasks:
            print(f"[distributed] Reassigned tasks (fault tolerance): {stats.reassigned_tasks}")
        if args.verify:
            seq_img, t_seq = run_sequential(img, args.filter, repeat=1)
            ok, diff = images_match(seq_img, out_img, tolerance=1)
            print(
                f"[distributed] Verification vs sequential: match={ok} "
                f"(max_diff={diff}), speedup={t_seq / stats.total_time_s:.2f}x"
            )


if __name__ == "__main__":
    main()
