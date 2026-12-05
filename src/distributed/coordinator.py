"""
coordinator.py – Distributed TCP coordinator with dynamic task queue and fault tolerance.

Architecture
------------
- Coordinator binds a TCP server socket on `(host, port)`.
- Workers connect from localhost or remote LAN machines (`worker.py`).
- An image is partitioned into `num_chunks` horizontal strips (with halo rows
  for convolution filters) and placed in a thread-safe `pending` deque.
- Dynamic Load Balancing (Pull Queue):
  Every connected worker requests a task when idle (`REQUEST_TASK`). Fast
  workers naturally pull more tasks while slower workers pull fewer.
- Fault Tolerance:
  If a worker disconnects mid-task OR exceeds `task_timeout` seconds (monitored
  by a background watchdog thread), its in-flight task is immediately returned
  to the front of `pending` and reassigned to the next healthy worker.
- Overhead Instrumentation:
  Tracks total wall time (on live workers), local worker startup time (when
  auto-spawned), worker compute time, pickle serialization time, socket network
  transfer time, bytes transferred, tasks per worker, and reassignments.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..filters import (
    AVAILABLE_FILTERS,
    DEFAULT_PIPELINE_STEPS,
    get_filter_halo,
    is_global_filter,
    lut_from_histogram,
)
from ..parallel import StripTask, reassemble_strips, split_image_strips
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


@dataclass
class DistributedStats:
    """Detailed timing, communication, and fault-tolerance metrics for a job."""
    total_time_s: float
    startup_time_s: float
    split_reassemble_s: float
    compute_time_s: float
    serialize_time_s: float
    network_time_s: float
    comm_overhead_s: float
    bytes_sent: int
    bytes_recv: int
    num_tasks: int
    workers_connected: int
    tasks_per_worker: dict[str, int] = field(default_factory=dict)
    reassigned_tasks: int = 0
    failed_workers: list[str] = field(default_factory=list)
    port_used: int = 0


class _PhaseState:
    """Thread-safe coordinator state shared across worker handler threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

        self.phase_id: int = 0
        self.total_tasks: int = 0
        self.pending: deque[dict[str, Any]] = deque()
        self.in_flight: dict[int, tuple[str, float, dict[str, Any]]] = {}
        self.completed: dict[int, Any] = {}

        self.active_workers: dict[str, socket.socket] = {}
        self.connected_workers: set[str] = set()
        self.tasks_per_worker: Counter[str] = Counter()
        self.reassigned_tasks: int = 0
        self.failed_workers: list[str] = []

        self.all_done: bool = False
        self.aborted: bool = False

        # Instrumentation accumulators
        self.bytes_sent: int = 0
        self.bytes_recv: int = 0
        self.coord_serialize_s: float = 0.0
        self.coord_send_net_s: float = 0.0
        self.worker_compute_times: list[float] = []
        self.worker_serialize_times: list[float] = []

    def load_phase(self, phase_id: int, tasks: list[dict[str, Any]]) -> None:
        with self.lock:
            self.phase_id = phase_id
            self.total_tasks = len(tasks)
            self.pending = deque(tasks)
            self.in_flight.clear()
            self.completed.clear()
            self.cond.notify_all()


def _build_local_tasks(
    img: np.ndarray,
    filter_name: str,
    num_chunks: int,
    phase_id: int,
    filter_kwargs: dict[str, Any],
) -> list[dict[str, Any]]:
    halo = get_filter_halo(filter_name, **filter_kwargs)
    strips: list[StripTask] = split_image_strips(img, num_chunks, halo=halo)
    return [
        {
            "type": MSG_TASK,
            "phase_id": phase_id,
            "task_id": st.task_id,
            "op": "FILTER",
            "strip": st.strip,
            "pad_top": st.pad_top,
            "pad_bottom": st.pad_bottom,
            "filter_name": filter_name,
            "filter_kwargs": filter_kwargs,
        }
        for st in strips
    ]


def _build_hist_tasks(
    img: np.ndarray,
    num_chunks: int,
    phase_id: int,
) -> list[dict[str, Any]]:
    strips = split_image_strips(img, num_chunks, halo=0)
    return [
        {
            "type": MSG_TASK,
            "phase_id": phase_id,
            "task_id": st.task_id,
            "op": "HIST",
            "strip": st.strip,
        }
        for st in strips
    ]


def _build_lut_tasks(
    img: np.ndarray,
    lut: np.ndarray,
    num_chunks: int,
    phase_id: int,
) -> list[dict[str, Any]]:
    strips = split_image_strips(img, num_chunks, halo=0)
    return [
        {
            "type": MSG_TASK,
            "phase_id": phase_id,
            "task_id": st.task_id,
            "op": "LUT",
            "strip": st.strip,
            "lut": lut,
        }
        for st in strips
    ]


def _handle_worker_conn(
    conn: socket.socket,
    state: _PhaseState,
    task_timeout: float,
) -> None:
    """Serve one connected worker until SHUTDOWN or connection error."""
    configure_socket(conn)
    conn.settimeout(max(task_timeout + 5.0, 15.0))
    worker_id = "unknown"

    try:
        hello, hello_stats = recv_msg(conn)
        if hello.get("type") != MSG_HELLO:
            return
        worker_id = str(hello.get("worker_id", "worker"))

        with state.lock:
            state.bytes_recv += hello_stats.bytes_count
            state.coord_serialize_s += hello_stats.serialize_s
            state.active_workers[worker_id] = conn
            state.connected_workers.add(worker_id)
            state.tasks_per_worker.setdefault(worker_id, 0)
            state.cond.notify_all()

        while True:
            req, req_stats = recv_msg(conn)
            with state.lock:
                state.bytes_recv += req_stats.bytes_count
                state.coord_serialize_s += req_stats.serialize_s
                prev_out_ser = float(req.get("prev_send_serialize_s", 0.0))
                if prev_out_ser > 0.0:
                    state.worker_serialize_times.append(prev_out_ser)

            req_type = req.get("type")

            if req_type == MSG_REQUEST_TASK:
                task_to_send: dict[str, Any] | None = None
                send_shutdown = False
                send_wait = False

                with state.lock:
                    if not state.all_done and not state.aborted and not state.pending:
                        # Before phase 1 loads (during worker startup), stay parked until notify_all;
                        # once running, wake periodically to keep TCP alive via WAIT.
                        wait_s = 2.0 if state.phase_id == 0 else 0.25
                        state.cond.wait(timeout=wait_s)

                    if state.all_done or state.aborted:
                        send_shutdown = True
                    elif state.pending:
                        task_to_send = state.pending.popleft()
                        tid = task_to_send["task_id"]
                        state.in_flight[tid] = (worker_id, time.perf_counter(), task_to_send)
                    else:
                        send_wait = True

                if send_shutdown:
                    s_stats = send_msg(conn, {"type": MSG_SHUTDOWN})
                    with state.lock:
                        state.bytes_sent += s_stats.bytes_count
                        state.coord_serialize_s += s_stats.serialize_s
                        state.coord_send_net_s += s_stats.network_s
                    break

                if send_wait:
                    w_stats = send_msg(conn, {"type": MSG_WAIT})
                    with state.lock:
                        state.bytes_sent += w_stats.bytes_count
                        state.coord_serialize_s += w_stats.serialize_s
                        state.coord_send_net_s += w_stats.network_s
                    continue

                if task_to_send is not None:
                    t_stats = send_msg(conn, task_to_send)
                    with state.lock:
                        state.bytes_sent += t_stats.bytes_count
                        state.coord_serialize_s += t_stats.serialize_s
                        state.coord_send_net_s += t_stats.network_s

            elif req_type == MSG_RESULT:
                tid = int(req["task_id"])
                p_id = int(req["phase_id"])
                with state.lock:
                    if (
                        p_id == state.phase_id
                        and tid in state.in_flight
                        and tid not in state.completed
                    ):
                        state.in_flight.pop(tid, None)
                        state.completed[tid] = req["data"]
                        state.tasks_per_worker[worker_id] += 1
                        state.worker_compute_times.append(float(req.get("compute_time_s", 0.0)))
                        state.worker_serialize_times.append(float(req.get("worker_deserialize_s", 0.0)))
                        state.cond.notify_all()
            else:
                break

    except (ConnectionError, EOFError, TimeoutError, OSError, ValueError):
        pass
    finally:
        with state.lock:
            state.active_workers.pop(worker_id, None)
            to_requeue: list[int] = []
            for tid, (wid, _, task_obj) in list(state.in_flight.items()):
                if wid == worker_id and tid not in state.completed:
                    to_requeue.append(tid)
                    state.in_flight.pop(tid)
                    state.pending.appendleft(task_obj)
                    state.reassigned_tasks += 1
            if to_requeue:
                state.failed_workers.append(worker_id)
                print(
                    f"[coordinator] Fault tolerance: worker '{worker_id}' lost; "
                    f"reassigned task(s) {to_requeue}"
                )
                state.cond.notify_all()
        try:
            conn.close()
        except OSError:
            pass


def _wait_for_spawned_workers(
    state: _PhaseState,
    expected: int,
    timeout: float = 15.0,
) -> float:
    """Wait until auto-spawned local workers register via HELLO."""
    t0 = time.perf_counter()
    deadline = t0 + timeout
    with state.lock:
        while len(state.active_workers) < expected:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            state.cond.wait(timeout=min(0.1, remaining))
    return time.perf_counter() - t0


def _execute_phase_and_wait(
    state: _PhaseState,
    phase_id: int,
    tasks: list[dict[str, Any]],
    task_timeout: float,
    no_worker_timeout: float,
    verbose: bool = True,
) -> dict[int, Any]:
    """Load `tasks` into `state` and block until all tasks finish (with watchdog)."""
    state.load_phase(phase_id, tasks)
    last_had_worker = time.perf_counter()

    while True:
        with state.lock:
            if len(state.completed) >= state.total_tasks:
                return dict(state.completed)

            now = time.perf_counter()
            if state.active_workers:
                last_had_worker = now
            elif now - last_had_worker > no_worker_timeout:
                state.aborted = True
                state.cond.notify_all()
                raise TimeoutError(
                    f"No distributed workers available for {no_worker_timeout:.1f}s "
                    f"({len(state.completed)}/{state.total_tasks} tasks finished)."
                )

            timed_out: list[tuple[int, str, dict[str, Any]]] = []
            for tid, (wid, assigned_t, task_obj) in list(state.in_flight.items()):
                if now - assigned_t > task_timeout:
                    timed_out.append((tid, wid, task_obj))

            for tid, wid, task_obj in timed_out:
                state.in_flight.pop(tid, None)
                state.pending.appendleft(task_obj)
                state.reassigned_tasks += 1
                state.failed_workers.append(f"{wid}(timeout)")
                sock_to_close = state.active_workers.pop(wid, None)
                if sock_to_close is not None:
                    try:
                        sock_to_close.close()
                    except OSError:
                        pass
                if verbose:
                    print(
                        f"[coordinator] Watchdog: task {tid} on '{wid}' timed out "
                        f"after {task_timeout:.1f}s -> reassigned"
                    )
            if timed_out:
                state.cond.notify_all()

            state.cond.wait(timeout=0.1)


def run_distributed(
    img: np.ndarray,
    filter_name: str,
    workers: int = 4,
    host: str = "127.0.0.1",
    port: int = 0,
    num_chunks: int | None = None,
    external_workers: bool = False,
    task_timeout: float = 20.0,
    no_worker_timeout: float = 30.0,
    repeat: int = 1,
    verbose: bool = True,
    **filter_kwargs: Any,
) -> tuple[np.ndarray, DistributedStats]:
    """
    Execute `filter_name` on `img` using the TCP Coordinator-Worker cluster.

    Parameters
    ----------
    img : np.ndarray
        Input uint8 image.
    filter_name : str
        Filter name from `AVAILABLE_FILTERS`.
    workers : int, default 4
        Number of local worker processes to spawn when `external_workers=False`,
        and used to compute default queue granularity (`workers * 3`).
    host : str, default '127.0.0.1'
        Address for coordinator TCP socket to bind ('0.0.0.0' for LAN).
    port : int, default 0
        TCP port to listen on (`0` picks an ephemeral free port automatically).
    num_chunks : int, optional
        Number of horizontal strips in the dynamic queue (default `workers * 3`).
    external_workers : bool, default False
        If True, coordinator waits for pre-launched LAN/local workers to connect
        instead of spawning local worker subprocesses.
    task_timeout : float, default 20.0
        Seconds before an unresponsive in-flight task is reassigned.
    no_worker_timeout : float, default 30.0
        Seconds to wait with zero connected workers before aborting.
    repeat : int, default 1
        Number of runs to average.

    Returns
    -------
    (processed_image, DistributedStats)
    """
    if filter_name not in AVAILABLE_FILTERS:
        raise ValueError(
            f"Unknown filter: {filter_name!r}. Choose from {AVAILABLE_FILTERS}"
        )
    if workers < 1 and not external_workers:
        raise ValueError("workers must be >= 1")

    chunks = num_chunks if num_chunks is not None else max(1, workers * 3)

    all_stats: list[DistributedStats] = []
    last_result: np.ndarray | None = None

    for _ in range(repeat):
        result, stats = _run_distributed_once(
            img=img,
            filter_name=filter_name,
            workers=workers,
            host=host,
            port=port,
            num_chunks=chunks,
            external_workers=external_workers,
            task_timeout=task_timeout,
            no_worker_timeout=no_worker_timeout,
            verbose=verbose,
            filter_kwargs=filter_kwargs,
        )
        last_result = result
        all_stats.append(stats)

    assert last_result is not None
    final_stats = all_stats[-1]
    if repeat > 1:
        final_stats.total_time_s = float(np.mean([s.total_time_s for s in all_stats]))
        final_stats.startup_time_s = float(np.mean([s.startup_time_s for s in all_stats]))
        final_stats.split_reassemble_s = float(np.mean([s.split_reassemble_s for s in all_stats]))
        final_stats.compute_time_s = float(np.mean([s.compute_time_s for s in all_stats]))
        final_stats.serialize_time_s = float(np.mean([s.serialize_time_s for s in all_stats]))
        final_stats.network_time_s = float(np.mean([s.network_time_s for s in all_stats]))
        final_stats.comm_overhead_s = float(np.mean([s.comm_overhead_s for s in all_stats]))
    return last_result, final_stats


def _run_distributed_once(
    img: np.ndarray,
    filter_name: str,
    workers: int,
    host: str,
    port: int,
    num_chunks: int,
    external_workers: bool,
    task_timeout: float,
    no_worker_timeout: float,
    verbose: bool,
    filter_kwargs: dict[str, Any],
) -> tuple[np.ndarray, DistributedStats]:
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((host, port))
    server_sock.listen(max(16, workers * 2))
    server_sock.settimeout(0.2)
    bound_port = int(server_sock.getsockname()[1])

    state = _PhaseState()
    handler_threads: list[threading.Thread] = []
    stop_accept = threading.Event()

    def _accept_loop() -> None:
        while not stop_accept.is_set():
            try:
                conn, _ = server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=_handle_worker_conn,
                args=(conn, state, task_timeout),
                daemon=True,
            )
            t.start()
            handler_threads.append(t)

    accept_thread = threading.Thread(target=_accept_loop, daemon=True)
    accept_thread.start()

    spawned_procs: list[subprocess.Popen[bytes]] = []
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    startup_time_s = 0.0

    try:
        if not external_workers:
            worker_cmd = [
                sys.executable,
                "-m",
                "src.distributed.worker",
                "--host",
                connect_host,
                "--port",
                str(bound_port),
                "--once",
            ]
            for i in range(workers):
                proc = subprocess.Popen(
                    worker_cmd + ["--worker-id", f"local-w{i+1}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                spawned_procs.append(proc)
            startup_time_s = _wait_for_spawned_workers(
                state, expected=workers, timeout=min(15.0, no_worker_timeout)
            )
        elif verbose:
            print(
                f"[coordinator] Listening on {host}:{bound_port} for external workers..."
            )

        t_exec_start = time.perf_counter()
        split_reassemble_s = 0.0
        total_tasks_executed = 0

        def _run_local_step(
            cur_img: np.ndarray,
            step_name: str,
            phase_id: int,
            kw: dict[str, Any],
        ) -> np.ndarray:
            nonlocal split_reassemble_s, total_tasks_executed
            t0 = time.perf_counter()
            tasks = _build_local_tasks(cur_img, step_name, num_chunks, phase_id, kw)
            split_reassemble_s += time.perf_counter() - t0
            total_tasks_executed += len(tasks)

            completed = _execute_phase_and_wait(
                state, phase_id, tasks, task_timeout, no_worker_timeout, verbose=verbose
            )
            t1 = time.perf_counter()
            out = reassemble_strips(list(completed.items()))
            split_reassemble_s += time.perf_counter() - t1
            return out

        def _run_histeq_step(cur_img: np.ndarray, base_phase: int) -> tuple[np.ndarray, int]:
            nonlocal split_reassemble_s, total_tasks_executed
            t0 = time.perf_counter()
            hist_tasks = _build_hist_tasks(cur_img, num_chunks, base_phase)
            split_reassemble_s += time.perf_counter() - t0
            total_tasks_executed += len(hist_tasks)

            h_completed = _execute_phase_and_wait(
                state, base_phase, hist_tasks, task_timeout, no_worker_timeout, verbose=verbose
            )
            t1 = time.perf_counter()
            global_hist = np.sum(list(h_completed.values()), axis=0)
            lut = lut_from_histogram(global_hist, int(cur_img.shape[0] * cur_img.shape[1]))
            lut_tasks = _build_lut_tasks(cur_img, lut, num_chunks, base_phase + 1)
            split_reassemble_s += time.perf_counter() - t1
            total_tasks_executed += len(lut_tasks)

            l_completed = _execute_phase_and_wait(
                state, base_phase + 1, lut_tasks, task_timeout, no_worker_timeout, verbose=verbose
            )
            t2 = time.perf_counter()
            out = reassemble_strips(list(l_completed.items()))
            split_reassemble_s += time.perf_counter() - t2
            return out, base_phase + 2

        if not is_global_filter(filter_name, **filter_kwargs):
            result_img = _run_local_step(img, filter_name, phase_id=1, kw=filter_kwargs)
        elif filter_name == "histogram_equalization":
            result_img, _ = _run_histeq_step(img, base_phase=1)
        else:
            steps = filter_kwargs.get("steps") or DEFAULT_PIPELINE_STEPS
            cur = img
            next_phase = 1
            for step in steps:
                if step == "histogram_equalization":
                    cur, next_phase = _run_histeq_step(cur, base_phase=next_phase)
                else:
                    cur = _run_local_step(cur, step, phase_id=next_phase, kw={})
                    next_phase += 1
            result_img = cur

        total_time_s = time.perf_counter() - t_exec_start

    finally:
        with state.lock:
            state.all_done = True
            state.cond.notify_all()
        stop_accept.set()

        for t in handler_threads:
            t.join(timeout=2.0)
        accept_thread.join(timeout=1.0)

        try:
            server_sock.close()
        except OSError:
            pass

        for proc in spawned_procs:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

    active_worker_count = max(
        1,
        sum(1 for cnt in state.tasks_per_worker.values() if cnt > 0),
    )

    compute_time_s = (
        float(sum(state.worker_compute_times)) / active_worker_count
        if state.worker_compute_times
        else 0.0
    )
    worker_ser_share = (
        float(sum(state.worker_serialize_times)) / active_worker_count
        if state.worker_serialize_times
        else 0.0
    )
    serialize_time_s = state.coord_serialize_s + worker_ser_share
    network_time_s = max(
        0.0,
        total_time_s - split_reassemble_s - compute_time_s - serialize_time_s,
    )
    comm_overhead_s = serialize_time_s + network_time_s

    stats = DistributedStats(
        total_time_s=total_time_s,
        startup_time_s=startup_time_s,
        split_reassemble_s=split_reassemble_s,
        compute_time_s=compute_time_s,
        serialize_time_s=serialize_time_s,
        network_time_s=network_time_s,
        comm_overhead_s=comm_overhead_s,
        bytes_sent=state.bytes_sent,
        bytes_recv=state.bytes_recv,
        num_tasks=total_tasks_executed,
        workers_connected=len(state.connected_workers),
        tasks_per_worker=dict(state.tasks_per_worker),
        reassigned_tasks=state.reassigned_tasks,
        failed_workers=list(state.failed_workers),
        port_used=bound_port,
    )
    return result_img, stats
