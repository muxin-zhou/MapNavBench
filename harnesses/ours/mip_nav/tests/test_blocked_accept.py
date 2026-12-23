"""The trip's endpoint server (``trip.endpoint_server``) sees its shutdown whatever its accept finds (T10).

It is served by ``serve_forever``, which polls the listening socket and then accepts on it. When the connection the
poll reported is gone at the accept, a blocking accept waits for a client that may never come, and the trip's
``server.shutdown()`` at the runner's end does not return: the trip holds until a SIGINT (the runner's watchdog or wall
limit) ends it `interrupted`, its own ending lost. The lost connection is
made on the server the trip makes: its ``get_request`` takes the pending connection away once, between the poll and
the accept. The serving and every shutdown run on daemon threads, and every wait has a deadline: a regression fails in
bounded time, never hangs the suite."""
import json
import socket
import threading
import time
import urllib.request

from mip_nav import trip
from mip_nav.trip import ACCEPT_TIMEOUT_S, endpoint_server

DEADLINE_S = 6.0


class _Env:
    """An env with a verb that takes as long as it is told (a verb of the trip runs for minutes inside its handler); ``order``
    records when each call of it starts and ends, ``started`` is set when the first one starts."""
    def __init__(self):
        self.order, self.started = [], threading.Event()

    def info(self):
        return {"name": "test"}

    def slow(self, seconds=0.0, label=""):
        self.order.append(("start", label))
        self.started.set()
        time.sleep(seconds)
        self.order.append(("end", label))
        return {"slept": seconds, "label": label}


class _Served:
    """``server`` served on a daemon thread as the trip serves it, its ``get_request`` able to take the pending
    connection away once (``lose``); ``accepted`` the timeout of each connection the server accepted."""

    def __init__(self, server):
        self.server, self.accepted = server, []
        self.armed, self.taken, self.returned = threading.Event(), threading.Event(), threading.Event()
        self.stopped = threading.Event()
        get_request = server.get_request

        def stealing():
            if self.armed.is_set():
                self.armed.clear()
                conn, _ = server.socket.accept()     # the pending connection goes away
                conn.close()
                self.taken.set()
                try:
                    return get_request()             # the poll said readable; nothing is there now
                finally:
                    self.returned.set()
            conn, address = get_request()
            self.accepted.append(conn.gettimeout())
            return conn, address

        server.get_request = stealing
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        try:
            self.server.serve_forever(poll_interval=0.2)     # as MipNavTrip serves it
        finally:
            self.stopped.set()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def lose(self):
        """A connection the poll reports, gone at the accept."""
        self.armed.set()
        doomed = socket.create_connection(self.server.server_address)
        assert self.taken.wait(DEADLINE_S), "the server never polled the doomed connection"
        doomed.close()

    def shutdown(self) -> bool:
        """``shutdown()`` on a daemon thread: whether it returned within the deadline."""
        done = threading.Event()
        threading.Thread(target=lambda: (self.server.shutdown(), done.set()), daemon=True).start()
        return done.wait(DEADLINE_S)

    def close(self):
        """However the test went: a held accept is given a client, the loop is stopped, the socket closed."""
        if not self.stopped.is_set():
            try:
                socket.create_connection(self.server.server_address, timeout=1).close()
            except OSError:
                pass
            self.shutdown()
        self.server.server_close()


def health(url):
    return json.loads(urllib.request.urlopen(f"{url}/health", timeout=DEADLINE_S).read())


def test_the_trip_s_server_sees_its_shutdown_after_a_connection_gone_at_the_accept():
    """The kept experiment's shape on the trip's own server: a connection lost between the poll and the accept, then the
    shutdown returns. Control: a request before the loss is answered."""
    served = _Served(endpoint_server(_Env()))
    try:
        assert health(served.url) == {"ok": True, "name": "test"}
        served.lose()
        assert served.shutdown(), f"shutdown() did not return within {DEADLINE_S} s: the serving thread is held in an accept"
        assert served.stopped.wait(DEADLINE_S)
    finally:
        served.close()


def test_the_trip_s_server_answers_after_a_connection_gone_at_the_accept():
    """The accept that found nothing returns within the listening socket's timeout, and the next request is answered."""
    served = _Served(endpoint_server(_Env()))
    try:
        assert health(served.url) == {"ok": True, "name": "test"}
        served.lose()
        assert served.returned.wait(ACCEPT_TIMEOUT_S + DEADLINE_S), "the accept that found nothing never returned"
        assert health(served.url) == {"ok": True, "name": "test"}
        assert served.shutdown()
    finally:
        served.close()


def _post(sock, path, body: bytes, pause_s: float = 0.0) -> dict:
    """A POST on ``sock`` by hand: its head, ``pause_s`` of nothing, then its body; the answer read to its end (the server
    answers HTTP/1.0 and closes) and its JSON returned."""
    sock.sendall(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                 % (path.encode(), len(body)))
    time.sleep(pause_s)
    sock.sendall(body)
    got = b""
    while chunk := sock.recv(65536):
        got += chunk
    head, _, answer = got.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 200"), got[:300]
    return json.loads(answer)


def test_a_connection_the_trip_s_server_accepted_has_no_timeout_and_a_long_verb_answers():
    """The listening socket's timeout does not reach a connection. Client a sends its body later than the listening
    timeout, and its verb takes 5 times that timeout; client b connects while a's verb runs. Both are answered, in order
    (a's verb ends before b's starts: one request at a time), and both accepted connections are in blocking mode. Every
    wait has a deadline."""
    assert trip.ACCEPT_TIMEOUT_S == ACCEPT_TIMEOUT_S and ACCEPT_TIMEOUT_S > 0
    env = _Env()
    server = endpoint_server(env)
    assert server.socket.gettimeout() == ACCEPT_TIMEOUT_S
    served = _Served(server)
    long_s = ACCEPT_TIMEOUT_S * 5
    answers, during = {}, {}

    def client(label, seconds, pause_s=0.0):
        try:
            with socket.create_connection(server.server_address, timeout=DEADLINE_S + long_s) as sock:
                during[label] = list(env.order)          # what had happened when this client was connected
                answers[label] = _post(sock, "/slow", json.dumps({"seconds": seconds, "label": label}).encode(), pause_s)
        except Exception as exc:  # noqa: BLE001 - shown by the assertion below
            answers[label] = f"{type(exc).__name__}: {exc}"

    try:
        first = threading.Thread(target=client, args=("a", long_s, ACCEPT_TIMEOUT_S * 1.5), daemon=True)
        first.start()
        assert env.started.wait(DEADLINE_S + ACCEPT_TIMEOUT_S * 1.5), f"a's verb never started: {answers}"
        second = threading.Thread(target=client, args=("b", 0.0), daemon=True)
        second.start()
        first.join(DEADLINE_S + long_s)
        second.join(DEADLINE_S + long_s)
        assert answers == {"a": {"slept": long_s, "label": "a"}, "b": {"slept": 0.0, "label": "b"}}
        assert during["b"] == [("start", "a")]            # b connected while a's verb ran
        assert env.order == [("start", "a"), ("end", "a"), ("start", "b"), ("end", "b")]
        assert served.accepted == [None, None]
        assert served.shutdown()
    finally:
        served.close()
