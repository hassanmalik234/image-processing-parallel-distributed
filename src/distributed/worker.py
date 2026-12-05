"""
worker.py – Distributed TCP worker node.

Can run either:
1. Locally on localhost (automatically spawned by the coordinator, or via
   `scripts/run_workers.bat` / `scripts/run_workers.sh`).
2. Across multiple machines on a LAN:
       python -m src.distributed.worker --host <COORDINATOR_IP> --port 9000 --persistent

Workers follow a pull-based (work-stealing) loop:
  connect -> HELLO -> [REQUEST_TASK -> execute -> RESULT]* -> SHUTDOWN
"""

from __future__ import annotations

import argparse
import os
import socket
import time
import uuid
from typing import Any

import numpy as np

from ..filters import apply_filter, apply_lut, compute_histogram
from ..parallel import crop_halo
from .protocol import (
    MSG_HELLO,
    MSG_REQUEST_TASK,
    MSG_RESULT,
    MSG_SHUTDOWN,
    MSG_TASK,
    MSG_WAIT,
    configure_socket,
    recv_msg,
    send_msg,
)


def _execute_task(task: dict[str, Any], delay_s: float = 0.0) -> Any:
    """Execute one distributed tile task and return its processed output."""
    if delay_s > 0.0:
        time.sleep(delay_s)

    op = task["op"]
    strip: np.ndarray = task["strip"]

    if op == "FILTER":
        out = apply_filter(strip, task["filter_name"], **task["filter_kwargs"])
        return crop_halo(out, task["pad_top"], task["pad_bottom"])

    if op == "HIST":
        return compute_histogram(strip)

    if op == "LUT":
        return apply_lut(strip, task["lut"])

    raise ValueError(f"Unknown distributed task operation: {op!r}")


def run_worker_session(
    host: str,
    port: int,
    worker_id: str | None = None,
    connect_timeout: float = 15.0,
    delay_ms: float = 0.0,
    crash_after_tasks: int = 0,
) -> int:
    """
    Connect to a running coordinator, pull and process tasks until SHUTDOWN.

    Returns the number of completed tasks in this session.
    """
    wid = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    deadline = time.perf_counter() + connect_timeout
    sock: socket.socket | None = None

    while True:
        try:
            sock = socket.create_connection((host, port), timeout=10.0)
            configure_socket(sock)
            sock.settimeout(60.0)
            break
        except OSError:
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    f"Worker {wid} could not connect to {host}:{port} "
                    f"within {connect_timeout}s."
                )
            time.sleep(0.1)

    assert sock is not None
    tasks_done = 0
    delay_s = max(0.0, delay_ms / 1000.0)
    prev_send_ser_s = 0.0

    try:
        send_msg(
            sock,
            {
                "type": MSG_HELLO,
                "worker_id": wid,
                "hostname": socket.gethostname(),
            },
        )

        while True:
            send_msg(
                sock,
                {
                    "type": MSG_REQUEST_TASK,
                    "worker_id": wid,
                    "prev_send_serialize_s": prev_send_ser_s,
                },
            )
            prev_send_ser_s = 0.0

            msg, recv_stats = recv_msg(sock)
            msg_type = msg.get("type")

            if msg_type == MSG_SHUTDOWN:
                break

            if msg_type == MSG_WAIT:
                time.sleep(0.03)
                continue

            if msg_type != MSG_TASK:
                raise ValueError(f"Unexpected message type from coordinator: {msg_type!r}")

            if crash_after_tasks > 0 and tasks_done >= crash_after_tasks:
                # Intentional immediate exit to test fault tolerance
                os._exit(1)

            t_comp0 = time.perf_counter()
            result_data = _execute_task(msg, delay_s=delay_s)
            compute_s = time.perf_counter() - t_comp0

            result_payload = {
                "type": MSG_RESULT,
                "phase_id": msg["phase_id"],
                "task_id": msg["task_id"],
                "worker_id": wid,
                "data": result_data,
                "compute_time_s": compute_s,
                "worker_deserialize_s": recv_stats.serialize_s,
            }
            send_stats = send_msg(sock, result_payload)
            prev_send_ser_s = send_stats.serialize_s
            tasks_done += 1

    except (ConnectionError, EOFError, OSError):
        pass
    finally:
        try:
            sock.close()
        except OSError:
            pass

    return tasks_done


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Distributed Image Processing TCP Worker Node"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Coordinator IP/hostname")
    parser.add_argument("--port", type=int, default=9000, help="Coordinator TCP port")
    parser.add_argument("--worker-id", default=None, help="Optional custom worker ID")
    parser.add_argument(
        "--persistent",
        action="store_true",
        help="Keep reconnecting after each job finishes (recommended for LAN workers)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one coordinator session and exit (default behavior)",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=30.0,
        help="Seconds to retry connecting to coordinator before giving up",
    )
    parser.add_argument(
        "--delay-ms",
        type=float,
        default=0.0,
        help="Artificial per-task delay in ms (to test dynamic load balancing)",
    )
    parser.add_argument(
        "--crash-after",
        type=int,
        default=0,
        help="Simulate crash after N tasks (for fault-tolerance testing)",
    )
    args = parser.parse_args()

    wid = args.worker_id or f"{socket.gethostname()}-{os.getpid()}"
    if args.persistent and not args.once:
        print(f"[worker {wid}] Persistent mode: waiting for jobs at {args.host}:{args.port} ...")
        while True:
            try:
                done = run_worker_session(
                    host=args.host,
                    port=args.port,
                    worker_id=wid,
                    connect_timeout=args.connect_timeout,
                    delay_ms=args.delay_ms,
                    crash_after_tasks=args.crash_after,
                )
                if done > 0:
                    print(f"[worker {wid}] Finished session ({done} tasks). Waiting for next job...")
                time.sleep(0.2)
            except TimeoutError:
                time.sleep(0.3)
            except KeyboardInterrupt:
                print(f"[worker {wid}] Interrupted, shutting down.")
                break
    else:
        done = run_worker_session(
            host=args.host,
            port=args.port,
            worker_id=wid,
            connect_timeout=args.connect_timeout,
            delay_ms=args.delay_ms,
            crash_after_tasks=args.crash_after,
        )
        print(f"[worker {wid}] Completed {done} task(s).")


if __name__ == "__main__":
    main()
