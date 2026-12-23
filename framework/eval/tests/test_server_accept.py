"""The simulator server's accept cannot stop its loop (T10). The selector reports the listening socket readable; when
the connection it reported is gone at the accept (a client that reset, another reader), a blocking accept would wait
for the next client to connect, and no request of a client already connected would be answered until then. The
listening socket is non-blocking: such an accept is "nothing there", and the loop goes on.

The lost connection is made on the real server (``serve``, its own socket and selector): the selector the server makes
takes the pending connection away once, between its select and the server's accept. ``serve`` runs on a daemon thread
(its SIGTERM handler is the main thread's business, so ``signal.signal`` is a no-op here) and every wait has a
deadline: a regression fails in bounded time, never hangs the suite."""
import selectors
import signal
import socket
import threading
import time

from mapnav_eval.sim import rpc
from mapnav_eval.sim.server import serve

TOKEN = "eval-token-" + "a" * 20
DEADLINE_S = 5.0


class _Sim:
    """What the loop needs of a simulator for one verb: ``sim_time``."""
    def sim_time(self):
        return 1.5


class _Stealing(selectors.EpollSelector if hasattr(selectors, "EpollSelector") else selectors.DefaultSelector):
    """The server's selector, which once ``armed`` takes the pending connection off the listening socket after its
    select reported it, so the server's accept finds nothing there."""
    armed = threading.Event()
    taken = threading.Event()

    def select(self, timeout=None):
        events = super().select(timeout)
        if _Stealing.armed.is_set():
            for key, _ in events:
                if key.data is None:
                    _Stealing.armed.clear()
                    conn, _ = key.fileobj.accept()
                    conn.close()
                    _Stealing.taken.set()
        return events


def _client(path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(DEADLINE_S)        # an answer that does not come is a failure within the deadline
    sock.connect(path)
    return sock


def _ask(sock, method="sim_time", **extra):
    rpc.send(sock, {"method": method, "args": {}, **extra})
    return rpc.recv(sock)


def test_a_connection_gone_at_the_accept_does_not_stop_the_server(tmp_path, monkeypatch):
    """A client connected before the lost connection is answered after it, a client split across two writes is read
    whole on a connection the server accepted (``rpc.recv`` on a blocking socket), the next client is served, and the
    shutdown ends the loop. Control: the same client is answered before the lost connection."""
    monkeypatch.setattr(signal, "signal", lambda *_args: None)
    monkeypatch.setattr(selectors, "DefaultSelector", _Stealing)
    _Stealing.armed.clear()
    _Stealing.taken.clear()
    path, ready = str(tmp_path / "s.sock"), tmp_path / "ready.json"
    ended = threading.Event()
    failed = []

    def run():
        try:
            serve(_Sim(), path, TOKEN, ready_file=str(ready))
        except BaseException as exc:  # noqa: BLE001 - shown by the assertion below
            failed.append(exc)
        finally:
            ended.set()

    threading.Thread(target=run, daemon=True).start()
    until = time.monotonic() + DEADLINE_S
    while not ready.exists() and time.monotonic() < until:
        time.sleep(0.02)
    assert ready.exists(), failed
    first = _client(path)
    try:
        assert _ask(first) == {"ok": True, "result": 1.5}                      # control: served before the loss
        _Stealing.armed.set()
        doomed = _client(path)
        assert _Stealing.taken.wait(DEADLINE_S), "the selector never reported the doomed connection"
        doomed.close()
        try:
            answer = _ask(first)
        except socket.timeout:
            answer = "no answer within the deadline: the loop is held in the accept"
        assert answer == {"ok": True, "result": 1.5}
        split = _client(path)                                                  # a message in two writes, read whole
        data = rpc.encode({"method": "sim_time", "args": {}})
        split.sendall(data[:5])
        time.sleep(0.3)
        split.sendall(data[5:])
        assert rpc.recv(split) == {"ok": True, "result": 1.5}
        split.close()
        nxt = _client(path)
        assert _ask(nxt) == {"ok": True, "result": 1.5}                        # the next client
        assert _ask(nxt, "shutdown", eval_token=TOKEN) == {"ok": True, "result": "bye"}
        nxt.close()
        assert ended.wait(DEADLINE_S), "the server did not end after its shutdown"
        assert not failed, failed
    finally:
        first.close()
        if not ended.is_set():          # a held loop: a client unblocks its accept, then it is shut down (best effort)
            try:
                rescue = _client(path)
                _ask(rescue, "shutdown", eval_token=TOKEN)
                rescue.close()
            except OSError:
                pass
            ended.wait(DEADLINE_S)
