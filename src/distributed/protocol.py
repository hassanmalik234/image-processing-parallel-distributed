"""
protocol.py – Length-prefixed binary framing over TCP sockets using pickle.

Every message on the wire consists of:
    [4-byte unsigned big-endian payload length][pickled payload bytes]

Both `send_msg` and `recv_msg` measure serialization (pickle) time,
socket transfer time, and byte counts separately so the coordinator can
report communication and serialization overheads accurately.
"""

from __future__ import annotations

import pickle
import socket
import struct
import time
from dataclasses import dataclass
from typing import Any

HEADER_FORMAT = "!I"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MAX_MESSAGE_BYTES = 512 * 1024 * 1024  # 512 MiB safety cap per message


# Message types
MSG_HELLO = "HELLO"
MSG_REQUEST_TASK = "REQUEST_TASK"
MSG_TASK = "TASK"
MSG_RESULT = "RESULT"
MSG_WAIT = "WAIT"
MSG_SHUTDOWN = "SHUTDOWN"


@dataclass
class MessageStats:
    """Instrumentation metrics captured for a single wire message."""
    bytes_count: int
    serialize_s: float
    network_s: float


def configure_socket(sock: socket.socket) -> None:
    """Disable Nagle's algorithm so small control messages suffer zero delay."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _recv_exact(sock: socket.socket, num_bytes: int) -> bytes:
    """Read exactly `num_bytes` from a TCP stream or raise ConnectionError."""
    chunks: list[bytes] = []
    remaining = num_bytes
    while remaining > 0:
        chunk = sock.recv(min(remaining, 1024 * 1024))
        if not chunk:
            raise ConnectionError("Peer closed TCP connection unexpectedly.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def send_msg(sock: socket.socket, obj: Any) -> MessageStats:
    """
    Serialize `obj` with pickle and transmit a length-prefixed frame over `sock`.
    Returns `MessageStats` separating serialization time from socket send time.
    """
    t_ser0 = time.perf_counter()
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    ser_s = time.perf_counter() - t_ser0

    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError(
            f"Serialized message ({len(payload)} bytes) exceeds MAX_MESSAGE_BYTES."
        )

    header = struct.pack(HEADER_FORMAT, len(payload))
    t_net0 = time.perf_counter()
    sock.sendall(header)
    sock.sendall(payload)
    net_s = time.perf_counter() - t_net0

    return MessageStats(
        bytes_count=HEADER_SIZE + len(payload),
        serialize_s=ser_s,
        network_s=net_s,
    )


def recv_msg(sock: socket.socket) -> tuple[Any, MessageStats]:
    """
    Receive one length-prefixed message from `sock` and unpickle it.
    Returns `(message_obj, MessageStats)`.
    """
    t_net0 = time.perf_counter()
    header = _recv_exact(sock, HEADER_SIZE)
    (payload_len,) = struct.unpack(HEADER_FORMAT, header)
    if payload_len > MAX_MESSAGE_BYTES:
        raise ValueError(f"Corrupt or oversized frame header: {payload_len} bytes.")
    payload = _recv_exact(sock, payload_len)
    net_s = time.perf_counter() - t_net0

    t_deser0 = time.perf_counter()
    obj = pickle.loads(payload)
    deser_s = time.perf_counter() - t_deser0

    return obj, MessageStats(
        bytes_count=HEADER_SIZE + payload_len,
        serialize_s=deser_s,
        network_s=net_s,
    )
