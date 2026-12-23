"""The evaluation package's suite: its fixtures (its shared helpers are ``eval_support``).

The tests import THIS checkout's ``framework/eval/src`` first (the venv may hold an editable install of another checkout's
harness), unless ``PYTHONPATH`` names a directory holding a ``mapnav_eval`` package: then that copy is the one
under test (e.g. a mutated copy in a scratch directory). The header of every run names the copy it tests.
"""
import os
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if not any((Path(p) / "mapnav_eval" / "__init__.py").is_file()
           for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p):
    sys.path.insert(0, str(_SRC))

import mapnav_eval  # noqa: E402
from mapnav_eval.sim import BackendSim  # noqa: E402
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld  # noqa: E402

from eval_support import small_config  # noqa: E402  (the suite's shared helpers)

def pytest_report_header(config):
    return f"mapnav_eval {mapnav_eval.__version__}: {Path(mapnav_eval.__file__).resolve().parent}"


@pytest.fixture(autouse=True)
def no_server_outlives_its_test(monkeypatch):
    """Every simulator server a test starts (``launch_server``, ``EpisodeServers``) is stopped by that test. A server
    still running when the test ends (it started although the test expected a refusal, or an assertion failed before
    the test stopped it) is stopped here, and the test errors."""
    from mapnav_eval.sim import launch
    started, post_init = [], launch.ServerHandle.__post_init__

    def track(handle):
        post_init(handle)
        started.append(handle)
    monkeypatch.setattr(launch.ServerHandle, "__post_init__", track)
    yield
    running = [h for h in started if h.proc.poll() is None]
    for h in running:
        h.stop(30)
    if running:
        pytest.fail(f"{len(running)} simulator server(s) outlived the test (pids {[h.proc.pid for h in running]}); "
                    "stopped at teardown: a test stops every server it starts")


@pytest.fixture(autouse=True)
def no_remote_process_outlives_its_test(request):
    """The remote tests start shims, hosts and servers through the loopback path (or stand-ins for them): whatever the
    code under test did (a regression, a mutant that breaks the host's end of the server), nothing they started runs
    on after the test. What is still running at teardown, after a short grace, is killed (``testing.reap``: every
    process naming the test's folder, with its descendants) and the test errors; the test's own assertions about how
    a server ended run first."""
    if not request.path.stem.startswith("test_remote"):
        yield
        return
    folder = str(request.getfixturevalue("tmp_path"))
    yield
    from mapnav_eval.testing import reap
    killed = reap(folder)
    if killed:
        pytest.fail(f"{len(killed)} process(es) of this test still ran at its end and were killed: {killed}")


@pytest.fixture
def make_sim(tmp_path):
    def _make(boxes=(), noise=False, runs=True, backend_kw=None, step_height=0.2, rig=None, **ex):
        be = KinematicBackend(KinematicWorld([Box(*b) for b in boxes], step_height), **(backend_kw or {}))
        sim = BackendSim(be, small_config(noise=noise, rig=rig, **ex),
                         runs_root=tmp_path / "runs" if runs else None)
        return sim, be
    return _make


@pytest.fixture
def make_follower_sim(tmp_path):
    """make_follower_sim(cls=FollowerSim | BackendSim, follower=FollowerConfig | None, boxes=..., ...): like
    ``make_sim``, but odometry noise ON by default (the parity tests compare noisy runs: the noise draw must match
    too), a FollowerSim by default, and a run folder of its own per simulator."""
    from mapnav_eval.sim.followers.sim import FollowerSim
    count = {"n": 0}

    def _make(cls=FollowerSim, follower=None, boxes=(), noise=True, backend_kw=None, step_height=0.2, runs=True,
              run_config=None, **ex):
        count["n"] += 1
        be = KinematicBackend(KinematicWorld([Box(*b) for b in boxes], step_height), **(backend_kw or {}))
        kw = {} if cls is BackendSim else {"follower": follower}
        root = tmp_path / f"sim{count['n']}"
        sim = cls(be, small_config(noise=noise, **ex), runs_root=root / "runs" if runs else None,
                  run_config=run_config, **kw)
        return sim, be
    return _make


@pytest.fixture
def isaac_stand_in(tmp_path, monkeypatch):
    """The server options of an Isaac server that runs no Isaac Sim: the plug-in ``isaac_stand_in`` (on PYTHONPATH,
    which a launched server inherits) registers ``test_isaac_stand_in``, an ``isaac`` body whose backend is the CPU
    kinematic stand-in, so the Isaac paths (the GPU lock above all) run on the CPU (``mapnav_eval.testing``)."""
    from mapnav_eval.testing import ISAAC_STAND_IN_BODY, ISAAC_STAND_IN_MODULE, write_isaac_stand_in
    monkeypatch.setenv("PYTHONPATH", str(write_isaac_stand_in(tmp_path / "plugins")))
    return ["--plugin", ISAAC_STAND_IN_MODULE, "--body", ISAAC_STAND_IN_BODY]


@pytest.fixture
def isaac_modules(monkeypatch, tmp_path):
    """Stand-ins for Isaac Sim's modules (``isaac_support.Stand``), so an Isaac backend's real code runs on the CPU."""
    from isaac_support import Stand
    return Stand(monkeypatch, tmp_path)
