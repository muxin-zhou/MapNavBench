"""Wire format between ``SimClient`` (any Python >= 3.10, any numpy) and the simulator server (the Isaac env, Python 3.11,
numpy 1.26). No pickle: a message is an 8-byte big-endian length (``LENGTH``), a UTF-8 JSON header ``{"body": ...,
"blobs": [[dtype, shape, nbytes], ...]}``, then the raw bytes of every numpy array the header refers to (``{"__nd__":
i}`` placeholders with dtype and shape): ``blob_bytes(header)`` of them. A relay that only needs the message boundaries
(``mapnav_eval.remote``) reads them with ``LENGTH`` and ``blob_bytes`` and writes a header with ``header_bytes``."""
from __future__ import annotations

import contextlib
import json
import socket
import struct
from typing import Any, List

import numpy as np

LENGTH = struct.Struct(">Q")         # the length of the JSON header that follows it
ALLOWED_DTYPES = frozenset({"uint8", "uint16", "uint32", "int32", "int64", "float16", "float32", "float64", "bool"})


def _pack(obj: Any, blobs: List[np.ndarray]) -> Any:
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        if a.dtype.name not in ALLOWED_DTYPES:
            raise TypeError(f"dtype {a.dtype} not allowed on the wire")
        blobs.append(a)
        return {"__nd__": len(blobs) - 1, "dtype": a.dtype.name, "shape": list(a.shape)}
    if isinstance(obj, dict):
        return {str(k): _pack(v, blobs) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_pack(v, blobs) for v in obj]
    if isinstance(obj, (np.floating,)):
        return _pack(float(obj), blobs)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return {"__float__": repr(obj)}
    return obj


def _unpack(obj: Any, arrays: List[np.ndarray]) -> Any:
    if isinstance(obj, dict):
        if "__nd__" in obj:
            return arrays[obj["__nd__"]]
        if "__float__" in obj and len(obj) == 1:
            return float(obj["__float__"])
        return {k: _unpack(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack(v, arrays) for v in obj]
    return obj


def header_bytes(header: dict) -> bytes:
    """A message's JSON header with its length in front: everything of the message but its blobs."""
    hb = json.dumps(header, allow_nan=False).encode()
    return LENGTH.pack(len(hb)) + hb


def blob_bytes(header: dict) -> int:
    """How many bytes of blobs follow ``header``."""
    return sum(int(nbytes) for _dtype, _shape, nbytes in header.get("blobs") or [])


def encode(obj: Any) -> bytes:
    blobs: List[np.ndarray] = []
    head = _pack(obj, blobs)
    header = {"body": head, "blobs": [[b.dtype.name, list(b.shape), b.nbytes] for b in blobs]}
    return b"".join([header_bytes(header)] + [b.tobytes() for b in blobs])


_COUNTERS: List[dict] = []           # open ``counted()`` contexts


@contextlib.contextmanager
def counted():
    """Count the bytes this process sends and receives over simulator sockets while the context is open:
    ``{"sent": n, "received": n}`` (the remote probe's per-call byte counts)."""
    seen = {"sent": 0, "received": 0}
    _COUNTERS.append(seen)
    try:
        yield seen
    finally:
        _COUNTERS.remove(seen)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    for seen in _COUNTERS:
        seen["received"] += n
    return bytes(buf)


def send(sock: socket.socket, obj: Any) -> None:
    data = encode(obj)
    sock.sendall(data)
    for seen in _COUNTERS:
        seen["sent"] += len(data)


def recv(sock: socket.socket) -> Any:
    (n,) = LENGTH.unpack(_recv_exact(sock, LENGTH.size))
    head = json.loads(_recv_exact(sock, n).decode())
    arrays = []
    for dtype, shape, nbytes in head["blobs"]:
        if dtype not in ALLOWED_DTYPES:
            raise TypeError(f"dtype {dtype} not allowed on the wire")
        arrays.append(np.frombuffer(_recv_exact(sock, int(nbytes)), dtype=np.dtype(dtype)).reshape(shape).copy())
    return _unpack(head["body"], arrays)
