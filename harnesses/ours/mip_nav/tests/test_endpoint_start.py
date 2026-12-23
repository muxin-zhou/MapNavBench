"""Two runs on one machine at once (fw-13): MIP's endpoint start is claimed one run at a time (``trip.EndpointStart``), from the start of
MIP's runner until its endpoint listens, in the space the ports live in (whatever a run's TMPDIR); and MIP's scripted endpoint keeps its
requests in the folder a run names (AC_FAKE_DUMP), never in the folder every checkout's MIP logs to."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import urllib.request
import uuid

import pytest
import yaml

from mip_nav import trip
from mip_nav.trip import (ENDPOINT_START_NAME, FREE_CELLS, MIP_CODE, SCRIPTED_ENDPOINT_PORTS, SESSION_VERBS, EndpointStart, endpoint_server,
                          endpoint_ports, mip_python)

from standin import needs_mip


def a_name() -> str:
    """A claim of this test's own (the machine's claim, ENDPOINT_START_NAME, belongs to the real runs going on)."""
    return f"{ENDPOINT_START_NAME}.test-{uuid.uuid4().hex[:8]}"


def free(name: str) -> bool:
    """Whether another holder could take the claim ``name`` now."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
        try:
            other.bind("\0" + name)
        except OSError:
            return False
        return True


def a_free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Clock:
    """The time a claim runs on: ``sleep`` moves it on, and calls ``on_sleep`` first."""

    def __init__(self, on_sleep=lambda: None):
        self.now, self.slept, self.on_sleep = 0.0, 0, on_sleep

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.on_sleep()
        self.slept += 1
        self.now += seconds


def test_the_claim_excludes_another_until_it_is_released_and_a_release_is_once():
    name = a_name()
    claim = EndpointStart([a_free_port()], name=name, watch=False)
    assert claim.held and not free(name)
    claim.release()
    assert not claim.held and free(name)
    claim.release()                                    # a second release (the runner's end after the endpoint listened) is nothing
    assert free(name)


def test_a_claim_in_a_process_with_another_tmpdir_excludes_this_one(tmp_path):
    """The claim's domain is the network namespace's, where the ports are, not the temporary folder's: a process whose TMPDIR is a folder of
    its own (the kill test's trips, a run under another TMPDIR) computes the same claim and excludes this process from it."""
    suffix = f".test-{uuid.uuid4().hex[:8]}"
    code = ("import sys; from mip_nav.trip import ENDPOINT_START_NAME, EndpointStart; "
            f"claim = EndpointStart([{a_free_port()}], name=ENDPOINT_START_NAME + {suffix!r}, watch=False); "
            "print(ENDPOINT_START_NAME, claim.held, flush=True); sys.stdin.read()")
    other = tmp_path / "other_tmp"
    other.mkdir()
    holder = subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "TMPDIR": str(other), "PYTHONPATH": os.pathsep.join(sys.path)})
    try:
        assert holder.stdout.readline().split() == [ENDPOINT_START_NAME, "True"]
        assert not free(ENDPOINT_START_NAME + suffix)
    finally:
        holder.stdin.close()
        holder.wait(timeout=60)
    assert free(ENDPOINT_START_NAME + suffix)          # its holder ended: the kernel freed it


def test_a_run_that_starts_no_endpoint_claims_nothing():
    claim = EndpointStart(range(0), name=a_name())
    assert not claim.held and not claim.check()


def test_the_claim_is_released_when_a_port_free_at_the_claim_listens_and_not_before():
    """The run's endpoint listening ends the claim: a connection accepted on a port the probe found free. A port that was taken already
    (another process's listener) does not (the control)."""
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = a_free_port()
        name = a_name()
        claim = EndpointStart([busy.getsockname()[1], port], name=name, watch=False)
        assert claim.check() and not free(name)          # the busy port listens, but it was not free at the claim
        with socket.socket() as endpoint:
            endpoint.bind(("127.0.0.1", port))
            assert claim.check()                         # bound, not yet listening (MIP's probe can still take it)
            endpoint.listen()
            assert not claim.check() and free(name)


def test_the_watch_releases_the_claim_once_the_endpoint_listens():
    """The claim's own watch (a thread in a run), on the claim's clock: it looks, sleeps, looks again, and ends with the claim."""
    port, endpoint = a_free_port(), socket.socket()

    def the_endpoint_comes_up():
        endpoint.bind(("127.0.0.1", port))
        endpoint.listen()
    clock = Clock(on_sleep=the_endpoint_comes_up)
    try:
        claim = EndpointStart([port], name=a_name(), clock=clock, sleep=clock.sleep, watch=False)
        claim._watch()
        assert not claim.held and clock.slept == 1
    finally:
        endpoint.close()


def test_a_claim_whose_endpoint_never_listens_ends_after_its_wait():
    """A runner that hangs before its endpoint is up holds the other runs' starts for its wait at most."""
    clock = Clock()
    claim = EndpointStart([a_free_port()], name=a_name(), wait_s=180.0, clock=clock, sleep=clock.sleep, watch=False)
    clock.now = 179.9
    assert claim.check()
    clock.now = 180.0
    assert not claim.check()


def test_the_holder_waits_for_a_free_port_of_the_pool_and_no_longer_than_its_wait():
    """A pool whose every port the probe finds taken (here bound by the test) holds the claim's holder back until its wait is over, and the
    claim is then released at its first look (its wait is spent); a pool with a free port does not hold it (the control)."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        clock = Clock()
        claim = EndpointStart([taken.getsockname()[1]], name=a_name(), wait_s=30.0, clock=clock, sleep=clock.sleep, watch=False)
        assert clock.now >= 30.0 and claim.held and not claim.check()
    clock = Clock()
    claim = EndpointStart([a_free_port()], name=a_name(), wait_s=30.0, clock=clock, sleep=clock.sleep, watch=False)
    assert clock.slept == 0 and claim.check()
    claim.release()


def test_the_pool_is_mip_s_scripted_endpoint_s():
    """``SCRIPTED_ENDPOINT_PORTS`` is ``FakeWireGateway.PORT_POOL`` in MIP's code, read from its source."""
    source = (MIP_CODE / "mip" / "core" / "api" / "fake_wire.py").read_text()
    [(low, high)] = re.findall(r"^    PORT_POOL = tuple\(range\((\d+), (\d+)\)\)$", source, re.M)
    assert range(int(low), int(high)) == SCRIPTED_ENDPOINT_PORTS


def test_only_a_free_cell_starts_an_endpoint_of_mip_s():
    """Every map2world cell of MIP's, through its defaults: ``api: fake`` (the scripted endpoint) exactly for the cells named ``FREE_CELLS``,
    ``api: native`` for the rest, which starts no gateway of MIP's (api_gateway null); so a run claims the scripted endpoint's pool or
    nothing."""
    experiments = MIP_CODE / "mip" / "configs" / "experiments"

    def api(cell):
        defaults = yaml.safe_load((experiments / f"{cell}.yaml").read_text()).get("defaults") or ()
        chosen = None
        for entry in defaults:
            if isinstance(entry, str) and entry != "_self_":
                chosen = api(entry)
            elif isinstance(entry, dict) and ({"api", "override api"} & set(entry)):
                chosen = entry.get("override api", entry.get("api"))
        return chosen
    found = {cell: api(cell) for cell in trip.cells()}
    assert found == {cell: "fake" if cell.startswith(FREE_CELLS) else "native" for cell in trip.cells()}
    assert yaml.safe_load((MIP_CODE / "mip" / "configs" / "api" / "native.yaml").read_text())["api_gateway"] is None
    assert {cell: endpoint_ports(cell) for cell in found} == {
        cell: SCRIPTED_ENDPOINT_PORTS if kind == "fake" else range(0) for cell, kind in found.items()}


def test_the_machine_s_claim_is_this_user_s_and_no_folder_s():
    assert ENDPOINT_START_NAME == f"mapnav-mip-endpoint-start.{os.getuid()}"
    assert trip.ENDPOINT_START_WAIT_S >= 120.0          # MIP's own longest endpoint start (LoopbackService.START_TIMEOUT)


class _Env:
    def __init__(self):
        self.posted = []

    def __getattr__(self, verb):
        if verb.startswith("_"):
            raise AttributeError(verb)
        return lambda **kwargs: self.posted.append(verb) or {"ok": True}


@pytest.mark.parametrize("verb, releases", [*((v, True) for v in SESSION_VERBS), ("configure", False), ("place", False), ("told", False),
                                            ("look", False)])
def test_only_a_verb_a_session_s_answer_posts_releases_the_claim(verb, releases):
    """A fallback to the endpoint's listening: MIP's runner posts configure and place before any session, and told before the endpoint has
    answered: those keep the claim; a called, replied or settled post means the endpoint answered, and releases it."""
    env, answered = _Env(), []
    server = endpoint_server(env, lambda: answered.append(True))     # the server the trip makes (its listening socket has a timeout)
    serving = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    serving.start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/{verb}", data=b"{}", method="POST",
                                         headers={"Content-Length": "2"})
        assert json.loads(urllib.request.urlopen(request, timeout=10).read()) == {"ok": True}
    finally:
        server.shutdown()
        server.server_close()
    assert env.posted == [verb] and bool(answered) is releases


@pytest.mark.parametrize("cell, claims", [("map2world_free_walk", True), ("map2world_minimal", False)])
def test_a_trip_holds_the_claim_while_mip_s_runner_starts_and_releases_it_when_the_runner_ends(tmp_path, monkeypatch, cell, claims):
    """The trip's own wiring: the claim (here one of the test's own) is held when MIP's runner is started, for a cell that starts MIP's
    scripted endpoint, and released by the runner's end (a stand-in runner that ends at once and starts nothing); a cell that starts no
    endpoint claims nothing (the control)."""
    needs_mip()
    from mapnav_toolkit.blocked_check import GO_AROUND, RuleBlockedCheck
    from mapnav_toolkit.controller import PointController, WalkLimits
    from mapnav_toolkit.testing.fake_world import FakeAdapter
    name, made, seen = a_name(), [], {}

    class OwnClaim(EndpointStart):
        def __init__(self, ports, **kwargs):
            super().__init__(ports, name=name, **kwargs)
            made.append(self)

    class StandInRunner(trip.MipNavTrip):
        def _runner(self, url, rig):
            seen["held"] = not free(name)
            return subprocess.Popen([sys.executable, "-c", "pass"])

    monkeypatch.setattr(trip, "EndpointStart", OwnClaim)
    result = StandInRunner(request="Go.", seat=trip.Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), cell=cell,
                           executor=PointController(FakeAdapter(()), RuleBlockedCheck(GO_AROUND), WalkLimits()), trip_dir=tmp_path / "trip",
                           map_path=None, arrival_m=3.0).run()
    assert result["termination"] == "gateway_error"         # the stand-in runner wrote no summary: the trip says so
    assert len(made) == 1 and seen == {"held": claims}
    assert not made[0].held and free(name)


PROBE = """
import json, sys, urllib.request
from mip.core.api.fake_wire import FakeWireGateway
from mip.core.api.service import MASTER_KEY
gateway = FakeWireGateway("dump_probe")
gateway.start()
try:
    body = {"model": "m", "stream": False, "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]}
    request = urllib.request.Request(gateway.base_url + "/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + MASTER_KEY, "Content-Type": "application/json"})
    print(urllib.request.urlopen(request, timeout=30).status)
finally:
    gateway.stop()
"""


def test_the_scripted_endpoint_keeps_its_requests_in_the_folder_a_run_names(tmp_path):
    """The request dump test_codex_seat.py reads, on the Codex wire (/v1/responses), in MIP's interpreter: AC_FAKE_DUMP names the file, and
    nothing goes to MIP's log folder under the port's name (where another run's requests would mix with this one's)."""
    needs_mip()
    dumps = tmp_path / "wire"
    dumps.mkdir()
    env = {k: v for k, v in trip.os.environ.items() if k not in trip.KEPT_OUT and k != "AC_FAKE_DEBUG"}
    env["AC_FAKE_DUMP"] = str(dumps / "codex.json")
    claim = EndpointStart(SCRIPTED_ENDPOINT_PORTS)
    try:
        done = subprocess.run([mip_python(), "-B", "-c", PROBE], cwd=MIP_CODE, env=env, capture_output=True, text=True, timeout=180)
    finally:
        claim.release()
    assert done.returncode == 0 and done.stdout.split() == ["200"], done.stderr[-2000:]
    kept = sorted(p.name for p in dumps.iterdir())
    assert kept == ["codex.req1.json"]
    assert json.loads((dumps / "codex.req1.json").read_text())["input"][0]["content"][0]["text"] == "hi"
