# System Architecture & Distributed Protocol Specification

## 1. High-Level Execution Modes

```mermaid
flowchart TB
    Input["Input Image (H x W x C uint8)"] --> ModeSelect{"Execution Mode"}

    ModeSelect -->|Sequential| Seq["Single Process\nsrc/sequential.py"]
    Seq --> Filters1["src/filters.py\n(Full Image)"]
    Filters1 --> Out["Output Image"]

    ModeSelect -->|Parallel| SplitP["Horizontal Strip Splitter + Halo Rows\nsrc/parallel.py"]
    SplitP --> PoolType{"Pool Backend"}
    PoolType -->|ProcessPoolExecutor| ProcW["N Worker Processes\n(Bypasses Python GIL)"]
    PoolType -->|ThreadPoolExecutor| ThrW["N Worker Threads\n(Shared Memory, GIL Contention)"]
    ProcW --> ReassembleP["Crop Halos & Concatenate"]
    ThrW --> ReassembleP
    ReassembleP --> Out

    ModeSelect -->|Distributed| Coord["TCP Coordinator\nsrc/distributed/coordinator.py"]
    Coord --> Queue["Thread-Safe Dynamic Task Queue\n(3N Strips + Halo Rows)"]
    Queue <-->|TCP Length-Prefixed Pickle| W1["Worker Node 1\n(Local / LAN IP)"]
    Queue <-->|TCP Length-Prefixed Pickle| W2["Worker Node 2\n(Local / LAN IP)"]
    Queue <-->|TCP Length-Prefixed Pickle| WN["Worker Node N\n(Local / LAN IP)"]
    Coord --> Watchdog["Timeout Watchdog &\nDisconnect Reassignment"]
    Coord --> ReassembleD["Crop Halos & Reassemble"]
    ReassembleD --> Out
```

---

## 2. Distributed Dynamic Load Balancing & Fault Tolerance Sequence

```mermaid
sequenceDiagram
    participant C as Coordinator (TCP Server)
    participant Q as Pending Task Queue
    participant W1 as Worker 1 (Fast)
    participant W2 as Worker 2 (Crashes)

    C->>Q: Enqueue M horizontal strips + halo rows
    W1->>C: HELLO (worker_id=W1)
    W2->>C: HELLO (worker_id=W2)

    W1->>C: REQUEST_TASK
    C->>Q: Pop Task 0
    C-->>W1: TASK (id=0, strip+halo)

    W2->>C: REQUEST_TASK
    C->>Q: Pop Task 1
    C-->>W2: TASK (id=1, strip+halo)

    W1->>C: RESULT (id=0, processed tile, compute_s)
    W1->>C: REQUEST_TASK
    C->>Q: Pop Task 2
    C-->>W1: TASK (id=2)

    Note over W2: Worker 2 crashes or exceeds task_timeout
    C->>Q: Re-enqueue Task 1 (in_flight -> pending.appendleft)
    Note over C: reassigned_tasks += 1

    W1->>C: RESULT (id=2)
    W1->>C: REQUEST_TASK
    C->>Q: Pop Task 1 (reassigned!)
    C-->>W1: TASK (id=1)
    W1->>C: RESULT (id=1)

    C-->>W1: SHUTDOWN
```

---

## 3. TCP Wire Framing Protocol (`src/distributed/protocol.py`)

Every packet on the TCP stream is framed as:

```text
+-----------------------------------+------------------------------------------+
| 4 bytes: uint32 big-endian (!I)   | N bytes: pickle.dumps(msg, HIGHEST)      |
| Payload byte length N             | Dictionary payload (type, strip, metrics)|
+-----------------------------------+------------------------------------------+
```

- `TCP_NODELAY` is enabled on all connected sockets to eliminate Nagle latency on small control messages (`HELLO`, `REQUEST_TASK`, `WAIT`, `SHUTDOWN`).
- `send_msg` and `recv_msg` isolate **pickle serialization time** from **socket transfer time** and log exact byte counts.

---

## 4. Halo Overlap & Global Synchronization

- **Local Filters** (`grayscale`, `brightness_contrast`, `sharpen`, `sobel_edges`, `gaussian_blur`, local `pipeline`):
  For strip rows `[y_start : y_end]` with halo radius `r`, the coordinator slices `[max(0, y_start - r) : min(H, y_end + r)]`. For a chained local pipeline, total halo equals $\sum_i r_i$ (e.g., `gaussian_blur(3) + sobel_edges(1) + sharpen(1) + brightness_contrast(0) = 5` rows).
- **Global Filters** (`histogram_equalization`):
  Uses an exact 2-phase barrier MapReduce:
  1. Phase 1 (`HIST`): workers return 256-bin histograms for their strips; coordinator reduces into a global histogram and builds one global Look-Up Table (LUT).
  2. Phase 2 (`LUT`): workers apply the global LUT to their strips and return the equalized tiles.
