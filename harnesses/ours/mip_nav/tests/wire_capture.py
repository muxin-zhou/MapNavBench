"""What the Claude CLI sends its endpoint, byte for byte, on a free trip: a recording relay between the CLI and MIP's scripted endpoint.

MIP's cc seat points the CLI at the scripted endpoint through the CLI's own environment table (``ANTHROPIC_BASE_URL`` in
``ClaudeAgentOptions.env``, ``mip/harnesses/claude_sdk.py``, ``mip/core/api/fake_wire.py``), which the SDK merges over every other
environment, so nothing outside MIP's code can move that URL before the CLI starts. The seat's ``harness.cli_path`` can name the CLI
binary, and that is the one seam: ``Relay.cli`` writes a two-line launcher that keeps the endpoint's URL for the relay and starts the
pinned CLI (the bundled binary ``trip.seat_clients`` names, by ``exec``: the same process image, the same arguments) with
``ANTHROPIC_BASE_URL`` pointed at the relay. The relay copies every byte both ways unchanged (a TCP relay, no HTTP library between) and
keeps what the CLI sent, split into its requests: each request's head and its body exactly as they arrived (``Request.raw``,
``Request.body``). Nothing is parsed into an object and written back out, so no field can be added, dropped or reordered on the way.

Why not the CLI's own ``OTEL_LOG_RAW_API_BODIES=file:<dir>``: it works under MIP's quiet environment (no telemetry switch needed), but
what it writes is the CLI's request object before it is sent, re-serialised and redacted (thinking text replaced, its ``betas`` list in
the body where the wire carries it in a header): not the bytes the endpoint receives. tests/test_wire.py shows both.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shlex
import socket
import threading

UPSTREAM_FILE = "upstream"      # the endpoint's URL, as the launcher found it in ANTHROPIC_BASE_URL
# How long the relay's accept waits before it looks at ``close`` again: a close from another thread does not wake a blocking accept on
# Linux, so without it every relay closed would leave its accept thread behind for good.
ACCEPT_TIMEOUT_S = 0.2


@dataclass
class Request:
    """One request as the relay received it: ``raw`` every byte of it, head and body; ``head`` the request line and headers;
    ``body`` the body's bytes (de-chunked when the CLI sent it in chunks, which ``chunked`` says, its trailer lines in ``trailers``)."""
    raw: bytes
    head: bytes
    body: bytes
    chunked: bool = False
    trailers: bytes = b""

    @property
    def line(self) -> str:
        return self.head.split(b"\r\n", 1)[0].decode("latin-1")

    @property
    def path(self) -> str:
        return self.line.split(" ")[1]

    def header(self, name: str) -> str | None:
        for row in self.head.split(b"\r\n")[1:]:
            key, _, value = row.partition(b":")
            if key.strip().lower() == name.lower().encode():
                return value.strip().decode("latin-1")
        return None

    def json(self):
        return json.loads(self.body)


class _Splitter:
    """The byte stream of one connection, client to endpoint, cut into its requests (HTTP/1.1: a head, then a body of Content-Length
    bytes or in chunks)."""

    def __init__(self, keep):
        self.buf, self.keep = b"", keep

    def feed(self, data: bytes) -> None:
        self.buf += data
        while self._one():
            pass

    def _one(self) -> bool:
        end = self.buf.find(b"\r\n\r\n")
        if end < 0:
            return False
        head = self.buf[:end]
        probe = Request(b"", head, b"")
        start = end + 4
        if (probe.header("transfer-encoding") or "").lower() == "chunked":
            body, at = b"", start
            while True:
                eol = self.buf.find(b"\r\n", at)
                if eol < 0:
                    return False
                size = int(self.buf[at:eol].split(b";")[0], 16)
                if len(self.buf) < eol + 2 + size + 2:
                    return False
                body += self.buf[eol + 2:eol + 2 + size]
                at = eol + 2 + size + 2
                if size == 0:           # the last chunk, then its trailers (header lines, kept), then an empty line
                    if self.buf[eol + 2:eol + 4] == b"\r\n":
                        stop, trailers = eol + 4, b""
                    else:
                        close = self.buf.find(b"\r\n\r\n", eol + 2)
                        if close < 0:
                            return False
                        stop, trailers = close + 4, self.buf[eol + 2:close]
                    chunked = True
                    break
            raw = self.buf[:stop]
        else:
            size = int(probe.header("content-length") or 0)
            if len(self.buf) < start + size:
                return False
            body, chunked, stop, trailers = self.buf[start:start + size], False, start + size, b""
            raw = self.buf[:stop]
        self.keep(Request(raw, head, body, chunked, trailers))
        self.buf = self.buf[stop:]
        return True


@dataclass
class Relay:
    """A loopback relay on a port of its own: each connection goes on to the endpoint ``upstream`` names (else the URL in
    ``folder/upstream``, which the launcher writes), every byte unchanged both ways; ``requests`` holds what the CLI sent, in order, and
    each is also written to ``folder/NNNN.http`` as it arrived. ``replies``: byte strings put for others of the same length in what the
    endpoint sends back (a stand-in model's usage, for a test of the usage record: tests/test_usage_source.py); the CLI's requests are
    never touched."""
    folder: Path
    upstream: tuple[str, int] | None = None
    replies: dict = field(default_factory=dict)
    requests: list = field(default_factory=list)
    errors: list = field(default_factory=list)      # what the relay could not split (the bytes were still handed on)
    overload: int = 0                               # how many requests to the model to answer with a 529 (overloaded) first
    refused: list = field(default_factory=list)     # the requests so answered
    fault: str = "529"                              # how they are answered: "529", "429" (rate limited), "drop" (no answer)

    def __post_init__(self):
        if any(len(old) != len(new) for old, new in self.replies.items()):
            raise ValueError("a reply's bytes are put for others of the same length only: the endpoint's framing stays valid")
        self.folder = Path(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._server = socket.create_server(("127.0.0.1", 0))
        self._server.settimeout(ACCEPT_TIMEOUT_S)      # a connection it accepts is in blocking mode (socket.accept, no default timeout)
        self.port = self._server.getsockname()[1]
        self._stopped = False
        self._acceptor = threading.Thread(target=self._accept, daemon=True)
        self._acceptor.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def cli(self, binary: str) -> Path:
        """The launcher the seat is handed as its CLI (``Seat(executable=...)``, MIP's ``harness.cli_path``): it keeps the endpoint's
        URL the SDK set and starts ``binary`` by exec with that URL pointed here. A run with no endpoint URL (MIP's ``--version`` probe)
        writes nothing."""
        launcher = self.folder / "claude"
        launcher.write_text("#!/bin/sh\n"
                            f'[ -n "$ANTHROPIC_BASE_URL" ] && printf %s "$ANTHROPIC_BASE_URL" > {shlex.quote(str(self.folder / UPSTREAM_FILE))}\n'
                            f'ANTHROPIC_BASE_URL={shlex.quote(self.url)} exec {shlex.quote(str(binary))} "$@"\n')
        launcher.chmod(0o755)
        return launcher

    def _target(self) -> tuple[str, int]:
        if self.upstream is not None:
            return self.upstream
        url = (self.folder / UPSTREAM_FILE).read_text().strip()
        host, _, port = url.split("://", 1)[1].split("/", 1)[0].rpartition(":")
        return host, int(port)

    def _keep(self, request: Request) -> None:
        with self._lock:
            self.requests.append(request)
            (self.folder / f"{len(self.requests):04d}.http").write_bytes(request.raw)

    def _accept(self) -> None:
        """Each connection to its own thread, until ``close``: the accept waits ``ACCEPT_TIMEOUT_S`` at most, then the flag is read."""
        while not self._stopped:
            try:
                client, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _overloaded(self, client: socket.socket) -> bytes | None:
        """With ``overload`` left: read one whole request; a POST /v1/messages is answered here as ``fault`` says (Anthropic's 529,
        overloaded, by default; a 429; or no answer), kept in ``refused``, and the connection closed (None returned); any other request's
        bytes are returned to be handed on."""
        found: list = []
        splitter = _Splitter(found.append)
        data = b""
        while not found:
            chunk = client.recv(65536)
            if not chunk:
                return data
            data += chunk
            splitter.feed(chunk)
        if not (found[0].line.startswith("POST ") and found[0].path.split("?")[0] == "/v1/messages"):
            return data
        with self._lock:
            self.overload -= 1
            self.refused.append(found[0])
        if self.fault == "drop":            # the connection closed with no answer: a network fault
            client.close()
            return None
        status, kind, said, extra = {"529": (b"529 Overloaded", b"overloaded_error", b"Overloaded", b""),
                                     "429": (b"429 Too Many Requests", b"rate_limit_error", b"Rate limited", b"Retry-After: 1\r\n")}[self.fault]
        body = b'{"type":"error","error":{"type":"%s","message":"%s"}}' % (kind, said)
        client.sendall(b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\n" + extra
                       + b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
        client.close()
        return None

    def _serve(self, client: socket.socket) -> None:
        first = b""
        if self.overload > 0:
            first = self._overloaded(client)
            if first is None:
                return
        try:
            upstream = socket.create_connection(self._target())
        except OSError:
            client.close()
            return
        splitter = _Splitter(self._keep)
        if first:
            splitter.feed(first)
            upstream.sendall(first)

        def pump(source, sink, seen=None, change=None):
            held = b""
            try:
                while data := source.recv(65536):
                    if seen is not None:
                        try:
                            seen(data)
                        except Exception as exc:    # noqa: BLE001 - what could not be split is said, the bytes still go on
                            self.errors.append(f"{type(exc).__name__}: {exc}")
                            seen = None
                    if change is not None:
                        data, held = change(held + data)
                    sink.sendall(data)
                if held:
                    sink.sendall(held)
            except OSError:
                pass
            finally:
                for sock in (source, sink):
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        back = threading.Thread(target=pump, args=(upstream, client, None, self._reply if self.replies else None), daemon=True)
        back.start()
        pump(client, upstream, splitter.feed)
        back.join(timeout=30)
        client.close()
        upstream.close()

    def _reply(self, data: bytes) -> tuple[bytes, bytes]:
        """``data`` with ``replies`` put in, and the tail held back that may be the start of one cut across two reads."""
        for old, new in self.replies.items():
            data = data.replace(old, new)
        keep = max((n for old in self.replies for n in range(1, len(old)) if data.endswith(old[:n])), default=0)
        return (data[:-keep], data[-keep:]) if keep else (data, b"")

    def messages(self) -> list:
        """The requests to the model: POST /v1/messages (the query string kept out), in the order sent."""
        return [r for r in self.requests if r.line.startswith("POST ") and r.path.split("?")[0] == "/v1/messages"]

    def close(self) -> None:
        self._stopped = True
        self._server.close()
