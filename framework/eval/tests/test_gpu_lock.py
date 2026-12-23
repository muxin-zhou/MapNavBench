"""The GPU lock (``mapnav_eval.sim.gpu``), always on a lock file of each test's own (``MAPNAV_GPU_LOCK``): never the
machine's shared lock file.

A "server" here is a child Python running ``gpu.server_lock`` (what the simulator server does before any backend
starts) and then waiting for its stdin to close. The end-to-end cases run the real server with an Isaac-backend body
whose backend is the CPU kinematic stand-in (a test plug-in), so the lock rules of an Isaac server are exercised
without Isaac Sim.
"""
import json
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from mapnav_eval.sim import Pose2D, gpu
from mapnav_eval.sim.client import SimRefused
from mapnav_eval.sim.launch import EVAL_SRC, launch_server

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, sys
from mapnav_eval.sim import gpu
try:
    print(json.dumps(gpu.server_lock(sys.argv[1], info={"what": "test server"})), flush=True)
except gpu.GpuBusy as exc:
    print(json.dumps({"refused": str(exc)}), flush=True)
    sys.exit(78)
sys.stdin.read()
"""


@pytest.fixture
def lock(tmp_path, monkeypatch):
    p = tmp_path / "gpu.lock"
    monkeypatch.setenv(gpu.LOCK_ENV, str(p))
    monkeypatch.delenv(gpu.LOCK_FD_ENV, raising=False)
    assert gpu.lock_path() == p != gpu.default_lock()
    return p


def server(backend, *, env=None, wrapper=(), pass_fds=(), timeout_s=60.0):
    # -B: the child imports mapnav_eval from the checkout and must write no bytecode there, whatever the caller's
    # environment (it left cpython-310 __pycache__ in mapnav_eval/ and sim/ when PYTHONDONTWRITEBYTECODE was unset)
    p = subprocess.Popen([*wrapper, sys.executable, "-B", "-c", CHILD, backend], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env or dict(os.environ), pass_fds=pass_fds)
    if not select.select([p.stdout], [], [], timeout_s)[0]:      # a server stuck waiting for the lock fails the test
        p.kill()
        p.wait(timeout=30)
        pytest.fail(f"the server did not report within {timeout_s:g} s")
    line = p.stdout.readline()
    return p, (json.loads(line) if line else None)


def stop(p):
    if p.stdin and not p.stdin.closed:
        p.stdin.close()
    return p.wait(timeout=30)


def held(path) -> bool:
    fd = gpu.try_lock(path)
    if fd is None:
        return True
    os.close(fd)
    return False


def quiet(_):
    pass


def test_a_fresh_descriptor_cannot_take_a_held_lock(lock):
    """The instrument first: while one open file description holds the lock, another cannot take it."""
    fd = gpu.try_lock(lock)
    assert fd is not None and held(lock)
    os.close(fd)
    assert not held(lock)


def test_status_and_describe_keep_their_shape(lock):
    """``./mapnav gpu`` prints ``status``: the same keys as before the lock moved into the harness."""
    assert gpu.status(lock) == {"lock": str(lock), "free": True} and gpu.describe(lock) == "free"
    with gpu.Hold(lock, {"run_id": "r1", "design": "d1", "what": "episode"}, log=quiet):
        s = gpu.status(lock)
        assert set(s) == {"lock", "free", "holder", "processes"} and s["free"] is False
        assert s["holder"]["run_id"] == "r1" and s["holder"]["role"] == "harness"
        assert [p["pid"] for p in s["processes"] if p["role"] == "holders"] == [os.getpid()]
        assert gpu.describe(lock).startswith('held by {"role": "harness", "run_id": "r1", "design": "d1"')


def test_the_stand_in_server_writes_no_bytecode(lock, tmp_path):
    """The stand-in server child writes no bytecode even when the environment allows it: with
    PYTHONDONTWRITEBYTECODE unset and PYTHONPYCACHEPREFIX pointed under tmp_path (so a write lands there, never in the
    checkout), nothing is written."""
    prefix = tmp_path / "pycache"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    env.update(PYTHONPYCACHEPREFIX=str(prefix), PYTHONPATH=os.pathsep.join(
        [str(EVAL_SRC), *filter(None, [os.environ.get("PYTHONPATH")])]))
    p, r = server("kinematic", env=env)
    assert r == {"gpu": "not used (kinematic backend)"} and stop(p) == 0
    assert not prefix.exists() or not list(prefix.rglob("*.pyc"))


def test_a_kinematic_server_never_takes_the_lock(lock):
    fd = gpu.try_lock(lock)                       # held elsewhere: a CPU server must not wait for it, nor refuse
    try:
        p, r = server("kinematic")                # one waiting for it would never report (``server`` fails the test)
        assert r == {"gpu": "not used (kinematic backend)"}
        assert stop(p) == 0
    finally:
        os.close(fd)


def test_an_inherited_lock_lasts_as_long_as_the_server(lock):
    with gpu.Hold(lock, {"what": "test launcher"}, log=quiet) as h:
        p, r = server("isaac", env={**os.environ, **h.env()}, pass_fds=(h.fd,))
        assert r["gpu"] == "holds the lock through an inherited descriptor" and r["named_by_launcher"] is True
        h.add_server(p.pid)
        assert json.loads(gpu.record_path(lock).read_text())["server_pids"] == [p.pid]
    assert held(lock)                             # the launcher let go; the server holds the same lock
    assert gpu.status(lock)["holder"]["server_pids"] == [p.pid]
    assert stop(p) == 0
    assert not held(lock)                         # the kernel released it with the server


def test_a_descriptor_passed_without_the_environment_is_recognised(lock):
    """The runner's launch today: ``pass_fds=(hold.fd,)`` and no ``gpu_lock``, so no MAPNAV_GPU_LOCK_FD."""
    with gpu.Hold(lock, {"what": "test launcher"}, log=quiet) as h:
        p, r = server("isaac", pass_fds=(h.fd,))
        assert r["gpu"] == "holds the lock through an inherited descriptor" and r["named_by_launcher"] is False
    assert held(lock)
    assert stop(p) == 0 and not held(lock)


def test_an_inherited_descriptor_that_does_not_hold_the_lock_does_not_count(lock):
    """A launcher that opened the lock file without locking it, while another job holds the lock: refused."""
    fd = os.open(str(lock), os.O_RDWR | os.O_CREAT, 0o666)
    try:
        with gpu.Hold(lock, {"run_id": "other_job"}, log=quiet):
            p, r = server("isaac", pass_fds=(fd,))
            assert stop(p) == 78 and "other_job" in r["refused"]
    finally:
        os.close(fd)


@pytest.mark.skipif(shutil.which("flock") is None, reason="no flock(1) on this machine")
def test_an_old_flock_wrapper_is_recognised_by_its_descriptor(lock):
    p, r = server("isaac", wrapper=("flock", str(lock)))
    assert r["gpu"] == "holds the lock through an inherited descriptor" and held(lock)
    assert stop(p) == 0
    assert not held(lock)
    p, r = server("isaac", wrapper=("flock", "-o", str(lock)))     # -o: the child gets no descriptor: refused
    assert stop(p) == 78 and "refused" in r


def test_a_parent_holding_the_lock_does_not_cover_its_child(lock):
    """The parent (this test process) holds the lock for something else, as a runner holding it for one server
    would while it wrongly starts a second one without its descriptor: the child is refused."""
    with gpu.Hold(lock, {"run_id": "parent_job"}, log=quiet):
        p, r = server("isaac")
        assert stop(p) == 78 and "parent_job" in r["refused"]


def test_an_isaac_server_takes_a_free_lock_itself(lock):
    p, r = server("isaac")                         # no hold, no wrapper: the lock is free, so the server takes it
    assert r == {"gpu": "took the lock itself", "lock": str(lock)} and held(lock)
    rec = json.loads(gpu.record_path(lock).read_text())
    assert rec["pid"] == p.pid and rec["role"] == "simulator server (took the lock itself)"
    with pytest.raises(gpu.GpuBusy, match=f'"pid": {p.pid}'):
        with gpu.Hold(lock, {"what": "test launcher"}, log=quiet):
            pass
    assert stop(p) == 0 and not held(lock)


def test_a_busy_isaac_server_is_refused_naming_the_holder_and_never_waits(lock):
    with gpu.Hold(lock, {"run_id": "holder_run", "what": "another job"}, log=quiet):
        p, r = server("isaac")                    # held for the whole test: a waiting server never reports
        assert stop(p) == 78
        assert "holder_run" in r["refused"] and str(lock) in r["refused"] and "never waits" in r["refused"]


def test_a_hold_waits_before_anything_starts_and_names_the_holder(lock):
    p, r = server("isaac")
    assert r["gpu"] == "took the lock itself"
    lines = []
    with pytest.raises(gpu.GpuBusy, match=f'"pid": {p.pid}'):
        with gpu.Hold(lock, {"what": "test launcher"}, wait_s=0.6, poll_s=0.1, report_every_s=0.2, log=lines.append):
            pass
    assert lines and f'"pid": {p.pid}' in lines[0]
    got, waiting = {}, threading.Event()

    def waiter():
        with gpu.Hold(lock, {"what": "waiter"}, wait_s=None, poll_s=0.05, log=lambda _: waiting.set()) as h:
            got["waited_s"] = h.waited_s
    t = threading.Thread(target=waiter)
    t.start()
    assert waiting.wait(timeout=60)               # it found the lock held and says so
    seen = time.monotonic()
    time.sleep(0.5)
    assert "waited_s" not in got                  # still waiting while the server lives
    stopping = time.monotonic()
    stop(p)
    t.join(timeout=15)
    assert not t.is_alive() and got["waited_s"] >= stopping - seen   # it waited from before seen until after stopping


# -- the real server ------------------------------------------------------------------------------------------------
@pytest.fixture
def stand_in(tmp_path, lock, isaac_stand_in):
    return ["--backend", "isaac", *isaac_stand_in, "--runs-root", str(tmp_path / "runs"), "--no-save-frames"]


def stopped(handle):
    """A server that started although the test expected it to be refused: stopped at once, so the failing test leaves
    nothing running."""
    handle.stop()
    return handle


def test_the_server_holds_the_callers_lock_for_its_life(tmp_path, lock, stand_in):
    with gpu.Hold(lock, {"run_id": "r1", "what": "test episode"}, log=quiet) as hold:
        h = launch_server(stand_in, python=sys.executable, gpu_lock=hold, log_path=str(tmp_path / "srv.log"),
                          ready_timeout_s=120)
        recorded = hold.record["server_pids"]
    try:
        assert recorded == [h.proc.pid]                              # the launcher recorded the server
        assert held(lock)                                            # the caller let go; the server still holds it
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="locked")
        assert "gpu" not in c.info()                                 # the lock's holder: the evaluation side's
        g = h.eval_info()["gpu"]
        assert g["gpu"] == "holds the lock through an inherited descriptor" and g["named_by_launcher"] is True
        c.close()
    finally:
        assert h.stop() == 0
    assert not held(lock)


def test_the_server_refuses_when_another_process_holds_the_lock(tmp_path, lock, stand_in):
    with gpu.Hold(lock, {"run_id": "busy_run", "what": "another job"}, log=quiet):
        # refused (exit status 78 before it was ready): a server left waiting for the lock would end as SimCrashed
        with pytest.raises(SimRefused):
            stopped(launch_server(stand_in, python=sys.executable, log_path=str(tmp_path / "busy.log"),
                                  ready_timeout_s=120))
    log = (tmp_path / "busy.log").read_text()
    assert "refused: the GPU lock" in log and "busy_run" in log
    h = launch_server(stand_in, python=sys.executable, log_path=str(tmp_path / "free.log"), ready_timeout_s=120)
    try:                                                             # free: the server takes the lock itself
        assert held(lock) and h.eval_info()["gpu"]["gpu"] == "took the lock itself"
    finally:
        assert h.stop() == 0
    assert not held(lock)


def test_a_server_whose_caller_is_killed_ends_and_frees_the_lock(tmp_path, lock, stand_in):
    """The caller of launch_server killed (SIGKILL) while its local server serves: the server gets SIGTERM
    (PR_SET_PDEATHSIG) and ends, so the GPU lock it inherited is free again. Before, it served on, holding the lock,
    and every later run on this machine was busy (75)."""
    code = ("import os, sys; from mapnav_eval.sim import gpu; from mapnav_eval.sim.launch import launch_server\n"
            f"hold = gpu.Hold({str(lock)!r}, {{'what': 'a caller killed'}}, log=lambda _: None).__enter__()\n"
            f"h = launch_server({stand_in!r}, python=sys.executable, gpu_lock=hold, "
            f"log_path={str(tmp_path / 'srv.log')!r}, ready_timeout_s=120)\n"
            "print(h.proc.pid, flush=True)\nos.kill(os.getpid(), 9)\n")
    path = os.pathsep.join([EVAL_SRC, os.environ.get("PYTHONPATH", "")])     # this tree's harness, then the plug-in
    caller = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=180,
                            env={**os.environ, "PYTHONPATH": path})
    assert caller.returncode == -9, caller.stderr[-2000:]
    server = int(caller.stdout.split()[0])
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and os.path.exists(f"/proc/{server}"):
            time.sleep(0.2)
        assert not os.path.exists(f"/proc/{server}"), "the server outlived its killed caller"
        assert not held(lock)
    finally:
        if os.path.exists(f"/proc/{server}"):
            os.kill(server, 9)                         # never leave it running


@pytest.mark.parametrize("entry", [["-m", "mapnav_eval.sim.isaac.trial", "--plan", "smoke"],
                                   [str(ROOT / "scripts" / "capture_lag_check.py")]], ids=["trial", "capture_lag_check"])
def test_an_isaac_tool_refuses_a_held_lock_before_isaac_starts(tmp_path, lock, entry):
    """In its own process (a descriptor of this one would count as inherited), while this one holds the lock."""
    out = tmp_path / "out"
    with gpu.Hold(lock, {"run_id": "other_job"}, log=quiet):
        r = subprocess.run([sys.executable, "-B", *entry, "--manifest", str(tmp_path / "manifest.json"), "--out",
                            str(out)], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                           capture_output=True, text=True, timeout=120)
    assert r.returncode == gpu.EXIT_BUSY and r.stderr.startswith("refused: ") and "other_job" in r.stderr, r.stderr
    assert "Traceback" not in r.stderr and not out.exists()


def test_a_lock_this_user_cannot_write_is_refused_naming_the_owner_and_the_fix(tmp_path):
    """Another user's lock in sticky /tmp (or a file without write permission) is ``GPU_LOCK_NOT_WRITABLE``, a GpuBusy
    that says whose it is and to set ``gpu_lock`` to a shared writable path, never a PermissionError traceback; an
    existing writable lock is opened without O_CREAT (protected_regular)."""
    import os
    from mapnav_eval.sim import gpu as G
    path = tmp_path / "gpu.lock"
    path.write_text("")
    os.chmod(path, 0o444)
    if os.access(path, os.W_OK):
        pytest.skip("this user can write any file (root)")
    with pytest.raises(G.GpuLockNotWritable, match=r"^GPU_LOCK_NOT_WRITABLE: the GPU lock .* belongs to .*; fix: set "
                                                   r"gpu_lock in the machine profile \(MAPNAV_GPU_LOCK\)"):
        G.try_lock(path)
    assert issubclass(G.GpuLockNotWritable, G.GpuBusy)
    os.chmod(path, 0o644)
    fd = G.try_lock(path)
    assert fd is not None
    os.close(fd)
