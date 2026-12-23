"""The link between the shim (``remote.shim``, on this machine) and the site host (``remote.host``, next to the
simulator server on the site): one byte stream, the host's stdin and stdout (through ``ssh`` and ``srun`` on a Slurm
site). Every connection a client opens to the shim's socket is a channel on it; the launch spec, the job's identity,
the server's console output, the heartbeat and the exit status travel on channel 0.

A frame is a 10-byte big-endian header (magic, kind, channel, payload length) followed by the payload.

The exit statuses a remote launch adds to the server's own, and the digests the host checks the site's inputs with,
are here too. Standard library and the harness only (``sim.client``, ``sim.gpu``, ``provenance``), so it runs in a
site's Isaac Python and in the runner's.
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import os
import signal
import struct
import sys

from ..provenance import file_sha256, tree_sha256
from ..sim.launch import EXIT_SERVER_REFUSED
from ..sim.gpu import EXIT_BUSY

VERSION = 1                   # the host refuses a spec of another version
MAGIC = 0xA7
HEADER = struct.Struct(">BBII")
MAX_DATA = 1 << 20            # DATA and LOG payloads are cut into frames of at most 1 MiB
MAX_FRAME = 32 << 20          # a larger length means a corrupt stream, never an allocation

SPEC, OPEN, DATA, CLOSE, PING, PONG, LOG, READY, EXIT, SHUTDOWN, INFO = range(1, 12)
KIND_NAMES = {SPEC: "SPEC", OPEN: "OPEN", DATA: "DATA", CLOSE: "CLOSE", PING: "PING", PONG: "PONG", LOG: "LOG",
              READY: "READY", EXIT: "EXIT", SHUTDOWN: "SHUTDOWN", INFO: "INFO"}

# The shim pings every HEARTBEAT_S; the host ends the server after a site's heartbeat_timeout_s of silence. Both values
# are the original design's (the original remote-sim design, f45af49: 10 s and 90 s), with which login1's heartbeat round trip had
# a median of 7-8 ms and the lab's 1-2 ms (README.md, "Measured on the real sites").
HEARTBEAT_S = 10.0
DEFAULT_HEARTBEAT_TIMEOUT_S = 90.0

PACKAGE = __name__.split(".")[0]     # this harness's package, the one spelling of its name in remote/: a rename of it
                                     # renames the modules the shim, the host and the plan name (and their log lines)

EXIT_REFUSED = EXIT_SERVER_REFUSED   # 78: the shim, the host or the server refused the launch (class C, SimRefused)
EXIT_NO_CAPACITY = EXIT_BUSY         # 75: the site's GPU cap or GPU lock is taken: nothing was started, try later
EXIT_LINK_LOST = 255                 # the link ended without the server's exit status

CODE_SUFFIXES = (".py", ".json")     # what a code folder's digest covers (the harness's src holds only these)
DIGEST_KINDS = ("file", "tree", "code", "exists")


try:                                 # loaded here, never in a forked child (no import or dlopen after fork)
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:
    _LIBC = None
PR_SET_PDEATHSIG = 1


def die_with_parent() -> None:
    """preexec of a child process: SIGTERM when the process that started it dies, even by SIGKILL (Linux
    PR_SET_PDEATHSIG; elsewhere a no-op). The shim's link process, the host's server and a local server
    (``sim.launch.launch_server``) use it."""
    if _LIBC is not None:
        _LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


class LinkError(RuntimeError):
    """The link carried something that is not a frame: the stream is corrupt."""


def frame(kind: int, payload: bytes = b"", channel: int = 0) -> bytes:
    return HEADER.pack(MAGIC, kind, channel, len(payload)) + payload


def json_bytes(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


async def read_frame(reader: asyncio.StreamReader, show_bytes: bool = True):
    """(kind, channel, payload), or None at a clean end of the stream. ``show_bytes``: a LinkError quotes the bytes that
    are not a frame (the shim's side: what a site prints, a login banner); the host passes False, since the shim's
    stream carries the clients' requests and with them the tokens."""
    try:
        head = await reader.readexactly(HEADER.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise LinkError(f"the link ended inside a frame header ({len(exc.partial)} bytes)") from None
    magic, kind, channel, n = HEADER.unpack(head)
    if magic != MAGIC or kind not in KIND_NAMES or n > MAX_FRAME:
        raise LinkError(f"not a frame: {head!r} (magic {magic:#04x}, kind {kind}, length {n})" if show_bytes else
                        f"not a frame ({len(head)} bytes; magic {magic:#04x}, kind {kind}, length {n})")
    try:
        payload = await reader.readexactly(n) if n else b""
    except asyncio.IncompleteReadError:
        raise LinkError("the link ended inside a frame") from None
    return kind, channel, payload


class Sender:
    """Writes frames to one stream; the frames of concurrent tasks never interleave. ``sent``: the bytes written."""

    def __init__(self, writer: asyncio.StreamWriter):
        self.writer = writer
        self.lock = asyncio.Lock()
        self.closed = False
        self.sent = 0

    async def send(self, kind: int, payload: bytes = b"", channel: int = 0) -> None:
        """Send one frame; a DATA or LOG payload (a byte stream) is cut into frames of at most MAX_DATA."""
        if self.closed:
            return
        step = MAX_DATA if kind in (DATA, LOG) else MAX_FRAME
        if len(payload) > step and kind not in (DATA, LOG):
            raise ValueError(f"{KIND_NAMES[kind]} payload of {len(payload)} bytes is too large for one frame")
        async with self.lock:
            try:
                for i in range(0, max(len(payload), 1), step):
                    data = frame(kind, payload[i:i + step], channel)
                    self.writer.write(data)
                    await self.writer.drain()
                    self.sent += len(data)
            except (ConnectionError, OSError, RuntimeError):
                self.closed = True               # the other end is gone; the transport's exit says how

    async def send_json(self, kind: int, obj, channel: int = 0) -> None:
        await self.send(kind, json_bytes(obj), channel)


async def stdio_streams(write_fd: int):
    """asyncio streams over this process's stdin (the link in) and ``write_fd`` (the link out)."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=MAX_FRAME + HEADER.size)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer)
    transport, protocol = await loop.connect_write_pipe(asyncio.streams.FlowControlMixin,
                                                        os.fdopen(write_fd, "wb", buffering=0))
    return reader, asyncio.StreamWriter(transport, protocol, None, loop)


def digest(path: str, kind: str) -> str:
    """What the host compares a site's input with: "file" its sha256 (``provenance.file_sha256``), "tree" every file
    under the folder, "code" its ``CODE_SUFFIXES`` files (``provenance.tree_sha256``); "exists" names a folder only
    its existence is checked for (no digest)."""
    if kind == "file":
        return file_sha256(path)
    if kind == "tree":
        return tree_sha256(path)
    if kind == "code":
        return tree_sha256(path, CODE_SUFFIXES)
    if kind == "exists":
        return ""
    raise ValueError(f"digest kind {kind!r} is not one of {DIGEST_KINDS}")
