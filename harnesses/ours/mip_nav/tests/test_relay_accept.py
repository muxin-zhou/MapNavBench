"""The test relay (``wire_capture.Relay``) leaves no accept thread behind after ``close`` (T10): a close from another
thread does not wake a blocking accept on Linux, and a stalled suite run once held 55 such threads. Its accept waits
``ACCEPT_TIMEOUT_S`` at most and then reads the close flag; a connection it accepted has no timeout. Every wait here
has a deadline: a regression fails in bounded time, never hangs the suite."""
import socket
import threading
import time

import wire_capture
from wire_capture import Relay

DEADLINE_S = 6.0


def _upstream(delay_s: float):
    """A loopback endpoint that reads one request line's worth and answers after ``delay_s``."""
    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(DEADLINE_S)

    def answer():
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(DEADLINE_S)
            conn.recv(65536)
            time.sleep(delay_s)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")

    threading.Thread(target=answer, daemon=True).start()
    return listener


def test_the_relay_s_accept_thread_ends_after_close(tmp_path):
    """After ``close`` the relay's accept thread ends within its accept timeout. Control: a relay serves a request
    before its close, and its accept thread was alive until then."""
    upstream = _upstream(0.0)
    relay = Relay(tmp_path / "relay", upstream=upstream.getsockname()[:2])
    try:
        with socket.create_connection(("127.0.0.1", relay.port), timeout=DEADLINE_S) as client:
            client.sendall(b"GET /x HTTP/1.1\r\nHost: h\r\n\r\n")
            got = b""
            while chunk := client.recv(65536):
                got += chunk
            assert got.endswith(b"\r\n\r\nok")
        assert relay._acceptor.is_alive()
    finally:
        relay.close()
        upstream.close()
    relay._acceptor.join(wire_capture.ACCEPT_TIMEOUT_S + DEADLINE_S)
    assert not relay._acceptor.is_alive(), "the relay's accept thread is still in its accept after close()"
    assert [r.line for r in relay.requests] == ["GET /x HTTP/1.1"]


def test_a_connection_the_relay_accepted_waits_past_the_accept_timeout(tmp_path):
    """The relay's accept timeout does not reach a connection it accepted: an answer that comes later than it is still
    relayed whole (a model's reply takes far longer)."""
    delay = wire_capture.ACCEPT_TIMEOUT_S * 3
    upstream = _upstream(delay)
    relay = Relay(tmp_path / "relay", upstream=upstream.getsockname()[:2])
    try:
        time.sleep(wire_capture.ACCEPT_TIMEOUT_S * 2)       # past an accept that timed out: the loop goes on accepting
        with socket.create_connection(("127.0.0.1", relay.port), timeout=DEADLINE_S + delay) as client:
            client.sendall(b"GET /y HTTP/1.1\r\nHost: h\r\n\r\n")
            got = b""
            while chunk := client.recv(65536):
                got += chunk
        assert got == b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
    finally:
        relay.close()
        upstream.close()
