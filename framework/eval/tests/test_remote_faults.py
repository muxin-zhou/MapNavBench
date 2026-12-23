"""How a remote launch ends, on the loopback site with the kinematic backend: the harness's stop (in the end-to-end
tests), SIGTERM to the shim (a stop timeout), SIGKILL to the shim (the site ends the server through the link's death),
the server killed on the site (``SimCrashed`` with its exit status), and the host driven directly: the heartbeat's
silence and the link's loss end the server, a stale socket and ready file are removed before it starts, Slurm's
SIGTERM reaches the server, and a spec of another version is refused."""
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import pytest

from mapnav_eval.remote import link
from mapnav_eval.remote.plan import Plan
from mapnav_eval.remote.site import load
from mapnav_eval.sim import SimCrashed, SimRefused, launch_server
from mapnav_eval.sim.launch import EVAL_SRC, EXIT_SUFFIX, READY_SUFFIX

from remote_support import REPO, kinematic_args, site_dict, wait_gone, write_fakes, write_site

TOKEN = "eval-token-" + "f" * 20


def launch(work, site, **kw):
    return launch_server(kinematic_args(work, small=True), site=str(site), log_path=str(work / "server.log"),
                         ready_timeout_s=60, **kw)


def ready_of(handle) -> dict:
    return json.loads(Path(handle.socket_path + READY_SUFFIX).read_text())


def site_left(ready) -> list:
    sock = ready["remote"]["socket"]
    return [p for p in (sock, sock + READY_SUFFIX) if os.path.lexists(p)]


def test_sigterm_to_the_shim_ends_the_server_on_the_site(tmp_path):
    handle = launch(tmp_path / "w", write_site(tmp_path))
    ready = ready_of(handle)
    c = handle.client()
    c.reset("initial", seed=1, run_id="t")
    c.odometry()
    handle.proc.terminate()
    assert handle.proc.wait(timeout=60) == 0                     # the eval-token shutdown: the server's own exit 0
    assert wait_gone(ready["remote"]["server_pid"], 10) and wait_gone(ready["site_job"]["pid"], 10)
    assert site_left(ready) == [] and not os.path.lexists(handle.socket_path)
    log = (tmp_path / "w" / "server.log").read_text()
    assert "SIGTERM: asking the site to end the server" in log and "ending the server: the shim asked (SIGTERM)" in log
    assert (tmp_path / "w" / "runs" / "t" / "run.json").is_file()  # the final copy-back still ran
    assert handle.stop(30) == 0 and handle.copy_back == {"complete": True, "detail": "complete"}


def test_sigkill_to_the_shim_ends_the_server_and_its_job_folder(tmp_path):
    """The shim's link process dies with it (PR_SET_PDEATHSIG): the host ends the server, removes the server's
    socket and ready file and the job's folder. Only the shim's own socket and ready file stay (nothing can clean
    up after SIGKILL) until ``ServerHandle.stop`` removes them."""
    scratch = tmp_path / "scratch"
    handle = launch(tmp_path / "w", write_site(tmp_path, job_scratch=str(scratch / "job-{job}")))
    ready = ready_of(handle)
    host, server = ready["site_job"]["pid"], ready["remote"]["server_pid"]
    assert (scratch / f"job-pid{host}").is_dir()
    handle.client().reset("initial", seed=1, run_id="k")
    os.kill(handle.proc.pid, signal.SIGKILL)
    assert handle.proc.wait(timeout=10) == -signal.SIGKILL
    assert wait_gone(server, 20) and wait_gone(host, 20)
    assert site_left(ready) == [] and not scratch.exists()       # the job folder and its emptied parent
    assert os.path.lexists(handle.socket_path)
    handle.stop(10)
    assert not os.path.lexists(handle.socket_path) and not os.path.lexists(handle.socket_path + READY_SUFFIX)


def test_a_server_killed_on_the_site_is_a_crash_with_its_exit_status(tmp_path):
    handle = launch(tmp_path / "w", write_site(tmp_path))
    ready = ready_of(handle)
    c = handle.client()
    c.reset("initial", seed=1, run_id="crash")
    c.odometry()
    os.kill(ready["remote"]["server_pid"], signal.SIGKILL)
    with pytest.raises(SimCrashed) as info:
        c.odometry()
    assert (info.value.exit_status, info.value.phase, info.value.failure_class) == (128 + 9, "episode", "D")
    assert handle.proc.wait(timeout=60) == 137 and handle.crashes and handle.crashes[0]["exit_status"] == 137
    assert site_left(ready) == []                                 # the host removed what the killed server left
    sim_log = (tmp_path / "w" / "runs" / "crash" / "sim_log.jsonl").read_text()
    assert '"op": "sim_crashed"' in sim_log and '"op": "reset"' in sim_log   # the client's line and the site's run
    assert "done: server exit 137" in (tmp_path / "w" / "server.log").read_text()
    handle.stop(10)


def test_the_link_process_dies_with_the_shim(tmp_path):
    """``link.die_with_parent`` (the link process's and the server's preexec): when the process that started it dies,
    even by SIGKILL, the link process gets SIGTERM, so a site sees its link close."""
    code = ("import subprocess, sys, time; from mapnav_eval.remote.link import die_with_parent; "
            "p = subprocess.Popen(['sleep', '120'], preexec_fn=die_with_parent); print(p.pid, flush=True); "
            "time.sleep(120)")
    parent = subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONPATH": EVAL_SRC})
    child = int(parent.stdout.readline())
    try:
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=10)
        assert wait_gone(child, 10)
    finally:
        if not wait_gone(child, 0.1):
            os.kill(child, signal.SIGKILL)


# ----- the host, driven directly through its link -------------------------------------------------------------------
class Driver:
    """The shim's side of a host's link, by hand: the host's stdin and stdout as pipes."""

    def __init__(self, tmp_path, **spec_changes):
        work = tmp_path / "w"
        site = load(site_dict(tmp_path))
        args = kinematic_args(work, small=True)
        py = ["-u", "-m", "mapnav_eval.sim.server", "--socket", str(work / "s.sock"), "--ready-file",
              str(work / "s.sock.ready"), *args]
        self.plan = Plan(site, py, {"PYTHONPATH": EVAL_SRC, "MAPNAV_EVAL_TOKEN": TOKEN})
        self.spec = {**self.plan.spec(), **spec_changes}
        for d in self.spec["dirs"]:
            os.makedirs(d, exist_ok=True)
        for p in self.plan.stage:                               # the shim's copies, made here by hand
            dest = Path(f"{self.plan.launch_dir}/inputs{p}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(Path(p).read_bytes())
        self.err = open(tmp_path / "host.err", "w")
        self.proc = subprocess.Popen(self.plan.host_argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err)
        self.frames = []

    def send(self, kind, payload=b""):
        self.proc.stdin.write(link.frame(kind, payload))
        self.proc.stdin.flush()

    def start(self):
        self.send(link.SPEC, link.json_bytes(self.spec))
        return self

    def read(self, timeout_s: float = 60.0):
        if not select.select([self.proc.stdout], [], [], timeout_s)[0]:
            raise AssertionError(f"no frame from the host in {timeout_s:g} s: {self.log()}")
        head = self.proc.stdout.read(link.HEADER.size)
        if len(head) < link.HEADER.size:
            return None
        _magic, kind, _cid, n = link.HEADER.unpack(head)
        payload = self.proc.stdout.read(n) if n else b""
        self.frames.append((kind, payload))
        return kind, payload

    def until(self, kind):
        while (fr := self.read()) is not None:
            if fr[0] == kind:
                return json.loads(fr[1])
        raise AssertionError(f"the link ended before {link.KIND_NAMES[kind]}: {self.log()}")

    def log(self) -> str:
        return b"".join(p for k, p in self.frames if k == link.LOG).decode(errors="replace")

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.err.close()


@pytest.fixture
def driver(tmp_path):
    made = []

    def make(**spec_changes):
        d = Driver(tmp_path, **spec_changes)
        made.append(d)
        return d
    yield make
    for d in made:
        d.close()


def test_the_heartbeats_silence_ends_the_server(driver):
    d = driver(heartbeat_timeout_s=2.0)
    t0 = time.monotonic()
    ready = d.start().until(link.READY)                         # the spec is the last frame the host gets
    end = d.until(link.EXIT)                                     # no PING was sent: the host ends the server
    assert 2.0 <= time.monotonic() - t0 < 20.0
    assert end["code"] == 0 and end["stopping"] == "no frame from the shim for 2 s"
    assert d.proc.wait(timeout=10) == 0 and wait_gone(ready["server_pid"], 10)


def test_pings_keep_the_server_and_the_links_loss_ends_it(driver):
    d = driver(heartbeat_timeout_s=2.0).start()
    ready = d.until(link.READY)
    for _ in range(4):                                           # 3 s of pings: alive past the timeout
        d.send(link.PING, b"1.0")
        time.sleep(0.75)
    assert d.proc.poll() is None and os.path.exists(d.spec["socket"])
    d.proc.stdin.close()                                         # the link closes
    end = d.until(link.EXIT)
    assert end["code"] == 0 and end["stopping"] == "the link closed"
    assert d.proc.wait(timeout=10) == 0 and wait_gone(ready["server_pid"], 10)
    assert not os.path.lexists(d.spec["socket"]) and not os.path.lexists(d.spec["ready_file"])
    assert sum(1 for k, _ in d.frames if k == link.PONG) == 4


def test_a_stale_socket_and_ready_file_are_removed_before_the_server_starts(driver):
    d = driver()
    Path(d.spec["socket"]).write_text("stale")
    Path(d.spec["ready_file"]).write_text(json.dumps({"socket": d.spec["socket"], "pid": 1}))
    ready = d.start().until(link.READY)
    assert ready["server_pid"] not in (None, 1)                  # the new server's own ready file, not the stale one
    d.send(link.SHUTDOWN, b"test")
    assert d.until(link.EXIT)["code"] == 0


def test_slurms_sigterm_reaches_the_server(driver):
    d = driver().start()
    ready = d.until(link.READY)
    d.proc.send_signal(signal.SIGTERM)                           # Slurm's time limit or a cancel
    end = d.until(link.EXIT)
    assert end["code"] == 128 + signal.SIGTERM and end["stopping"] == "SIGTERM"
    assert d.proc.wait(timeout=10) == 128 + signal.SIGTERM and wait_gone(ready["server_pid"], 10)


def test_a_server_that_ignores_slurms_sigterm_is_killed(driver):
    """A server hung in native code (here: it ignores SIGTERM): after the host's SIGTERM (Slurm's time limit, a
    cancel, the shim's death) the server gets SIGKILL ``TERM_WAIT_S`` later; nothing waits for it for ever."""
    from mapnav_eval.remote.host import TERM_WAIT_S
    d = driver()
    hung = ("import json, os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "json.dump({'pid': os.getpid()}, open(sys.argv[1], 'w')); time.sleep(300)")
    d.spec["argv"] = [sys.executable, "-c", hung, d.spec["ready_file"]]
    ready = d.start().until(link.READY)
    t0 = time.monotonic()
    d.proc.send_signal(signal.SIGTERM)
    end = d.until(link.EXIT)
    assert end["code"] == 128 + signal.SIGKILL and end["stopping"] == "SIGTERM"
    assert TERM_WAIT_S <= time.monotonic() - t0 < TERM_WAIT_S + 15
    assert f"no exit {TERM_WAIT_S:g} s after SIGTERM (SIGTERM): SIGKILL" in d.log()
    assert d.proc.wait(timeout=10) == 128 + signal.SIGKILL and wait_gone(ready["server_pid"], 10)


def test_exit_is_sent_before_the_servers_last_output_is_drained(driver):
    """A server that exits while a child of its own still holds its stdout (a crash reporter): EXIT goes out at once,
    not after the output drain (up to OUTPUT_DRAIN_S), so the harness knows the server is gone before its method can
    end on SimCrashed."""
    d = driver()
    exits = ("import json, os, sys, time; json.dump({'pid': os.getpid()}, open(sys.argv[1], 'w')); time.sleep(1.0)\n"
             "if os.fork() == 0:\n    time.sleep(20)\n    os._exit(0)\nos._exit(3)\n")
    d.spec["argv"] = [sys.executable, "-c", exits, d.spec["ready_file"]]
    d.start().until(link.READY)
    t0 = time.monotonic()
    end = d.until(link.EXIT)
    assert end["code"] == 3 and time.monotonic() - t0 < 6.0, time.monotonic() - t0


def test_the_host_never_logs_the_bytes_of_a_corrupt_link(driver):
    """What the shim sends carries the clients' requests and their tokens: a corrupt stream ends the server, and the
    host's log names it without quoting its bytes."""
    d = driver().start()
    d.until(link.READY)
    d.proc.stdin.write(TOKEN.encode())                           # not a frame: the first 10 bytes are "eval-token"
    d.proc.stdin.flush()
    end = d.until(link.EXIT)
    assert end["stopping"].startswith("corrupt link: not a frame (10 bytes;") and "eval-token" not in d.log()


def test_a_spec_it_cannot_read_is_refused(driver):
    d = driver()
    d.send(link.SPEC, b"{not json")
    end = d.until(link.EXIT)
    assert end == {"code": 78, "reason": "spec"} and d.proc.wait(timeout=10) == 78
    assert "refused: the launch spec is not readable" in d.log()


def test_a_server_it_cannot_start_is_refused(driver, tmp_path):
    missing = str(tmp_path / "no_such_python")
    d = driver()
    d.spec["argv"] = [missing, *d.spec["argv"][1:]]
    end = d.start().until(link.EXIT)
    assert end == {"code": 78, "reason": "server start"} and d.proc.wait(timeout=10) == 78
    assert f"refused: the server cannot start on this site (FileNotFoundError: No such file or directory: {missing})" \
        in d.log()


def test_a_spec_of_another_version_is_refused(driver):
    d = driver(version=link.VERSION + 1).start()
    end = d.until(link.EXIT)
    assert end == {"code": 78, "reason": "link version"} and d.proc.wait(timeout=10) == 78
    assert "refused: spec version 2, this host speaks 1" in d.log()


# ----- the server's end, as the harness sees it ---------------------------------------------------------------------
def test_the_harness_knows_a_dead_server_while_the_shim_still_copies_back(tmp_path, monkeypatch):
    """A server killed on the site: the method's client (no probe, as the adapter makes it) sees SimCrashed at once;
    the handle knows the exit status at once too (``ServerHandle.poll``: the shim's record), while the shim itself
    lives on through the host's cleanup and its final copy-back (here a slow one, 3 s per rsync), so the runner
    calls the episode a simulator failure, never the method's. Both times are measured."""
    from mapnav_eval.sim.client import SimClient
    from mapnav_eval.sim.launch import EXIT_SUFFIX
    from remote_support import slow_rsync
    monkeypatch.setenv("PATH", f"{slow_rsync(tmp_path / 'bin', 3)}{os.pathsep}{os.environ['PATH']}")
    handle = launch(tmp_path / "w", write_site(tmp_path))
    ready = ready_of(handle)
    c = SimClient(handle.socket_path)
    c.reset("initial", seed=1, run_id="crash")
    c.odometry()
    assert handle.poll() is None
    os.kill(ready["remote"]["server_pid"], signal.SIGKILL)
    with pytest.raises(SimCrashed):
        c.odometry()
    t0 = time.monotonic()
    while handle.poll() is None and time.monotonic() - t0 < 30:
        time.sleep(0.005)
    known_s = time.monotonic() - t0
    assert handle.poll() == 137 and handle.proc.poll() is None, (known_s, handle.proc.poll())
    assert json.loads(Path(handle.socket_path + EXIT_SUFFIX).read_text())["status"] == 137
    assert handle.proc.wait(timeout=120) == 137
    lived_s = time.monotonic() - t0
    print(f"server exit known {known_s:.3f} s after SimCrashed; the shim lived {lived_s:.2f} s")
    assert known_s < 2.0 and lived_s > 2.5, (known_s, lived_s)
    assert handle.stop(10) == 137 and not os.path.lexists(handle.socket_path + EXIT_SUFFIX)


def test_the_servers_exit_is_known_while_a_lingering_host_keeps_the_link_open(tmp_path):
    """The shim records the server's exit status when the site's EXIT frame arrives, not when the link ends: here the
    site keeps the link open 15 s after its host has exited, and the handle knows the status within seconds."""
    from remote_support import lingering_python
    handle = launch(tmp_path / "w", write_site(tmp_path, python=str(lingering_python(tmp_path / "bin", 15))))
    ready = ready_of(handle)
    c = handle.client()
    c.reset("initial", seed=1, run_id="linger")
    c.odometry()
    t0 = time.monotonic()
    os.kill(ready["remote"]["server_pid"], signal.SIGKILL)
    with pytest.raises(SimCrashed) as info:
        c.odometry()
    crashed_s = time.monotonic() - t0                            # the client waits for the status (CRASH_WAIT_S)
    while handle.poll() is None and time.monotonic() - t0 < 30:
        time.sleep(0.01)
    known_s = time.monotonic() - t0
    assert info.value.exit_status == handle.poll() == 137 and handle.proc.poll() is None, (known_s, handle.proc.poll())
    assert crashed_s < 5.0 and known_s < 5.0, (crashed_s, known_s)
    assert handle.proc.wait(timeout=60) == 137
    assert handle.stop(10) == 137


def test_a_probe_less_clients_crash_line_reaches_this_machines_run_folder(tmp_path):
    """The run folder here exists as soon as reset's reply names it (before any copy-back), so a client without the
    handle's probe that called reset writes its crash line there, and the copy-back keeps it. (The method's client
    never calls reset, so it has no run folder and writes no crash line, here as for a local server; the runner's
    own client, which resets, does.)"""
    from mapnav_eval.sim.client import SimClient
    handle = launch(tmp_path / "w", write_site(tmp_path))
    ready = ready_of(handle)
    c = SimClient(handle.socket_path)
    c.reset("initial", seed=1, run_id="early")
    assert c.run_dir == str(tmp_path / "w" / "runs" / "early") and os.path.isdir(c.run_dir)
    os.kill(ready["remote"]["server_pid"], signal.SIGKILL)
    with pytest.raises(SimCrashed):
        c.odometry()
    handle.proc.wait(timeout=60)
    sim_log = (tmp_path / "w" / "runs" / "early" / "sim_log.jsonl").read_text()
    assert '"op": "sim_crashed"' in sim_log and '"op": "reset"' in sim_log
    handle.stop(10)


def test_a_server_whose_host_dies_dies_with_it(tmp_path):
    """A site without Slurm: the host killed by SIGKILL leaves no server running (PR_SET_PDEATHSIG)."""
    handle = launch(tmp_path / "w", write_site(tmp_path))
    ready = ready_of(handle)
    os.kill(ready["site_job"]["pid"], signal.SIGKILL)
    assert wait_gone(ready["remote"]["server_pid"], 20)
    assert handle.proc.wait(timeout=60) == link.EXIT_LINK_LOST
    handle.stop(10)


def test_the_shim_ends_the_server_when_its_caller_dies(tmp_path):
    """The caller of launch_server dies without stopping its server: the shim notices and ends the server, so no
    remote GPU stays held by a dead driver's heartbeat."""
    site = write_site(tmp_path)
    work = tmp_path / "w"
    args = kinematic_args(work, small=True)
    code = ("import json, os, sys; from mapnav_eval.sim import launch_server; "
            f"h = launch_server({args!r}, site={str(site)!r}, log_path={str(work / 'server.log')!r}, "
            "ready_timeout_s=60); print(h.proc.pid, h.socket_path, flush=True); os._exit(0)")
    caller = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120,
                            env={**os.environ, "PYTHONPATH": EVAL_SRC})
    shim_pid, sock = caller.stdout.split()
    ready = json.loads(Path(sock + READY_SUFFIX).read_text()) if os.path.exists(sock + READY_SUFFIX) else None
    assert wait_gone(int(shim_pid), 60), (work / "server.log").read_text()[-2000:]
    log = (work / "server.log").read_text()
    assert "the process that launched this server is gone" in log and "done: server exit 0" in log
    assert not os.path.lexists(sock + EXIT_SUFFIX)                 # the shim's record: its reader is gone
    if ready is not None:
        assert wait_gone(ready["remote"]["server_pid"], 10)


# ----- what the link may carry --------------------------------------------------------------------------------------
def test_a_login_banner_on_the_link_ends_the_launch_at_once(tmp_path):
    """A site whose login prints on stdout before the host starts: the shim ends the link and exits 255 within
    seconds (not after the ready timeout), and the banner is in the log."""
    from remote_support import banner_python
    site = write_site(tmp_path, python=str(banner_python(tmp_path / "bin")))
    t0 = time.monotonic()
    with pytest.raises(SimCrashed) as info:
        launch_server(kinematic_args(tmp_path / "w", small=True), site=str(site),
                      log_path=str(tmp_path / "w" / "server.log"), ready_timeout_s=120)
    assert info.value.exit_status == link.EXIT_LINK_LOST and info.value.phase == "startup"
    assert time.monotonic() - t0 < 40
    log = (tmp_path / "w" / "server.log").read_text()
    assert "corrupt link: not a frame: b'Welcome to'" in log and "final copy-back" in log


@pytest.mark.parametrize("kind, payload, words", [
    (link.INFO, "{bad", "INFO frame: JSONDecodeError"),
    (link.READY, "[1]", "READY frame: ValueError: payload b'[1]' is not a JSON object"),
    (link.EXIT, '{"code": "x"}', "EXIT frame: ValueError: exit code 'x' is not a number"),
])
def test_a_frame_the_shim_cannot_read_ends_the_link_never_the_shim(tmp_path, monkeypatch, kind, payload, words):
    from remote_support import fake_host
    monkeypatch.setenv("FAKE_KIND", str(kind))
    monkeypatch.setenv("FAKE_PAYLOAD", payload)
    site = write_site(tmp_path, python=str(fake_host(tmp_path / "bin")))
    with pytest.raises(SimCrashed) as info:
        launch_server(kinematic_args(tmp_path / "w", small=True), site=str(site),
                      log_path=str(tmp_path / "w" / "server.log"), ready_timeout_s=120)
    log = (tmp_path / "w" / "server.log").read_text()
    assert info.value.exit_status == link.EXIT_LINK_LOST, log[-2000:]
    assert f"corrupt link: {words}" in log and "final copy-back" in log and "Traceback" not in log


def test_a_socket_the_shim_cannot_serve_ends_the_link_never_the_shim(tmp_path):
    site = write_site(tmp_path)
    with pytest.raises(SimCrashed) as info:
        launch_server(kinematic_args(tmp_path / "w", small=True), site=str(site), ready_timeout_s=120,
                      log_path=str(tmp_path / "w" / "server.log"), socket_path=str(tmp_path / "no_dir" / "s.sock"))
    log = (tmp_path / "w" / "server.log").read_text()
    assert info.value.exit_status == link.EXIT_LINK_LOST and "corrupt link: READY frame:" in log, log[-2000:]
    assert "Traceback" not in log


# ----- the site's configuration, refused -----------------------------------------------------------------------------
def test_a_sites_copy_it_cannot_read_is_a_refusal(tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    (there / "frame.json").mkdir(parents=True)                       # the site's "copy" of a file is a folder
    (here / "frame.json").write_text("{}")
    site = write_site(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                        {"local": str(here), "remote": str(there), "mode": "verify"}])
    with pytest.raises(SimRefused) as info:
        launch_server(kinematic_args(tmp_path / "w", small=True) + ["--area-frame", str(here / "frame.json")],
                      site=str(site), log_path=str(tmp_path / "w" / "server.log"), ready_timeout_s=60)
    log = (tmp_path / "w" / "server.log").read_text()
    assert info.value.exit_status == 78 and f"{there / 'frame.json'}: not a file on this site" in log
    assert "Traceback" not in log


def test_a_gpu_lock_folder_the_site_lacks_is_a_refusal(tmp_path, monkeypatch, isaac_stand_in):
    fakes = write_fakes(tmp_path / "fakes")
    monkeypatch.setenv("PATH", f"{fakes}{os.pathsep}{os.environ['PATH']}")
    plugins = os.environ["PYTHONPATH"]
    site = write_site(tmp_path, gpu_lock=str(tmp_path / "no_such_folder" / "gpu.lock"),
                      mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                              {"local": plugins, "remote": plugins, "mode": "verify"}])
    args = kinematic_args(tmp_path / "w", small=True)
    args[args.index("--backend") + 1] = "isaac"
    with pytest.raises(SimRefused) as info:
        launch_server(args + isaac_stand_in, site=str(site), log_path=str(tmp_path / "w" / "server.log"),
                      ready_timeout_s=60)
    log = (tmp_path / "w" / "server.log").read_text()
    assert info.value.exit_status == 78 and "refused: the site's gpu_lock" in log and "Traceback" not in log


# ----- the stop path -------------------------------------------------------------------------------------------------
def test_a_signal_stops_the_final_copy_back(tmp_path, monkeypatch):
    """SIGTERM to a shim in its final copy-back (a stop that timed out) ends the copy-back at once."""
    from remote_support import slow_rsync
    slow = slow_rsync(tmp_path / "bin", 0)
    monkeypatch.setenv("PATH", f"{slow}{os.pathsep}{os.environ['PATH']}")
    handle = launch(tmp_path / "w", write_site(tmp_path))            # the inputs copied at full speed
    ready = ready_of(handle)
    (slow / "sleep_s").write_text("30\n")                            # every copy-back from here on: 30 s
    handle.client().reset("initial", seed=1, run_id="s")
    started = len(list(slow.glob("rsync_env.*")))                    # each rsync writes one as it starts
    os.kill(ready["remote"]["server_pid"], signal.SIGKILL)           # the server ends: the final copy-back starts
    t0 = time.monotonic()
    while len(list(slow.glob("rsync_env.*"))) == started and time.monotonic() - t0 < 30:
        time.sleep(0.01)                                             # until its rsync runs (not a fixed sleep)
    assert handle.poll() == 137 and handle.proc.poll() is None       # in its final copy-back
    handle.proc.terminate()
    assert handle.proc.wait(timeout=10) == 137 and time.monotonic() - t0 < 15
    log = (tmp_path / "w" / "server.log").read_text()
    assert "SIGTERM: stopping the final copy-back" in log and "final copy-back INCOMPLETE (stopped by SIGTERM)" in log
    handle.stop(10)
    assert handle.copy_back == {"complete": False, "detail": "INCOMPLETE (stopped by SIGTERM)"}   # for the report


def test_a_signalled_shim_ends_within_its_callers_grace(tmp_path, monkeypatch):
    """SIGTERM to a shim that serves (its caller's stop timed out): the link's end and the final copy-back share the
    caller's grace before SIGKILL (``STOP_TERM_WAIT_S``), so a slow copy-back is cut short instead of being killed with
    the shim, and the shim exits with the server's status in time."""
    from mapnav_eval.sim.launch import STOP_TERM_WAIT_S
    from remote_support import slow_rsync
    slow = slow_rsync(tmp_path / "bin", 0)
    monkeypatch.setenv("PATH", f"{slow}{os.pathsep}{os.environ['PATH']}")
    handle = launch(tmp_path / "w", write_site(tmp_path))
    handle.client().reset("initial", seed=1, run_id="g")
    (slow / "sleep_s").write_text("20\n")                            # each folder's copy-back: 20 s from here on
    t0 = time.monotonic()
    handle.proc.terminate()
    assert handle.proc.wait(timeout=STOP_TERM_WAIT_S) == 0, (tmp_path / "w" / "server.log").read_text()[-2000:]
    assert time.monotonic() - t0 < STOP_TERM_WAIT_S
    assert "final copy-back INCOMPLETE" in (tmp_path / "w" / "server.log").read_text()
    handle.stop(10)


def test_a_copy_back_never_outlives_the_shim(tmp_path, monkeypatch):
    """SIGKILL to a shim in its final copy-back: its rsync dies with it (PR_SET_PDEATHSIG), so nothing writes into the
    run's folders after the shim is gone."""
    from remote_support import slow_rsync
    slow = slow_rsync(tmp_path / "bin", 0)
    monkeypatch.setenv("PATH", f"{slow}{os.pathsep}{os.environ['PATH']}")
    handle = launch(tmp_path / "w", write_site(tmp_path))
    ready = ready_of(handle)
    (slow / "sleep_s").write_text("30\n")
    handle.client().reset("initial", seed=1, run_id="o")
    seen = set(slow.glob("rsync_env.*"))
    os.kill(ready["remote"]["server_pid"], signal.SIGKILL)           # the server ends: the final copy-back starts
    t0 = time.monotonic()
    while not set(slow.glob("rsync_env.*")) - seen and time.monotonic() - t0 < 30:
        time.sleep(0.05)
    rsyncs = [int(p.name.split(".")[1]) for p in set(slow.glob("rsync_env.*")) - seen]
    assert rsyncs and handle.proc.poll() is None
    os.kill(handle.proc.pid, signal.SIGKILL)
    handle.proc.wait(timeout=10)
    assert all(wait_gone(pid, 10) for pid in rsyncs)
    handle.stop(10)


def test_the_final_copy_back_has_one_budget_for_every_folder(tmp_path, monkeypatch):
    import asyncio
    from mapnav_eval.remote import shim
    from remote_support import slow_rsync
    monkeypatch.setenv("PATH", f"{slow_rsync(tmp_path / 'bin', 5)}{os.pathsep}{os.environ['PATH']}")
    site = load(site_dict(tmp_path))
    plan = Plan(site, ["-u", "-m", "mapnav_eval.sim.server", "--socket", str(tmp_path / "s.sock"), "--ready-file",
                       str(tmp_path / "s.sock.ready"), "--runs-root", str(tmp_path / "runs"), "--eval-dir",
                       str(tmp_path / "eval")], {"PYTHONPATH": EVAL_SRC, "MAPNAV_EVAL_TOKEN": TOKEN})
    for _, remote in plan.outputs.values():
        os.makedirs(remote, exist_ok=True)
    s = shim.Shim(site, plan, None, [])
    t0 = time.monotonic()
    assert asyncio.run(s.sync("final", 2.0)) is False
    assert time.monotonic() - t0 < 4.0                               # 2 s for both folders, not 2 s each


def test_stop_kills_a_server_that_outlives_sigterm(tmp_path, monkeypatch):
    from mapnav_eval.sim import launch as launch_mod
    monkeypatch.setattr(launch_mod, "STOP_TERM_WAIT_S", 0.5)
    proc = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, "
                                                  "signal.SIG_IGN); print('up', flush=True); time.sleep(60)"],
                            stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()
    handle = launch_mod.ServerHandle(proc, str(tmp_path / "none.sock"), "t")
    assert handle.stop(timeout_s=0.5) == -signal.SIGKILL               # no TimeoutExpired out of stop


def test_a_hung_server_on_a_site_is_ended_through_its_shim_not_killed(tmp_path):
    """``ServerHandle.end_hung`` (the runner's hung truth dump): a local server is killed; a site's shim gets SIGTERM,
    so it asks the site to end the server and still copies the folders back."""
    from mapnav_eval.sim import launch as launch_mod
    for exit_file, expected in ((None, -signal.SIGKILL), (str(tmp_path / "s.sock.exit"), -signal.SIGTERM)):
        proc = subprocess.Popen([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"],
                                stdout=subprocess.PIPE, text=True)
        proc.stdout.readline()
        handle = launch_mod.ServerHandle(proc, str(tmp_path / "none.sock"), "t", exit_file=exit_file)
        handle.end_hung()
        assert proc.wait(timeout=10) == expected


def test_stop_does_not_wait_for_a_shutdown_reply_that_never_comes(tmp_path, monkeypatch):
    """A hung server that still accepts connections: the shutdown call's reply is bounded (``SHUTDOWN_REPLY_S``), so
    stop goes on to SIGTERM instead of blocking for ever (a local run as well as a site's)."""
    from mapnav_eval.sim import launch as launch_mod
    from remote_support import deadline
    import shutil
    import tempfile
    monkeypatch.setattr(launch_mod, "SHUTDOWN_REPLY_S", 0.5)
    short = tempfile.mkdtemp(prefix="mapnav-hung-", dir="/tmp")    # an AF_UNIX path must stay short
    sock = Path(short) / "s.sock"
    proc = subprocess.Popen([sys.executable, "-c", "import socket, sys, time; s = socket.socket(socket.AF_UNIX); "
                             "s.bind(sys.argv[1]); s.listen(); print('up', flush=True); c, _ = s.accept(); "
                             "time.sleep(60)", str(sock)], stdout=subprocess.PIPE, text=True)
    proc.stdout.readline()
    handle = launch_mod.ServerHandle(proc, str(sock), "t")
    t0 = time.monotonic()
    with deadline(30, "stop of a server that never answers shutdown"):
        assert handle.stop(timeout_s=0.5) == -signal.SIGTERM
    assert time.monotonic() - t0 < 10.0                         # the reply's bound, then SIGTERM after 0.5 s
    shutil.rmtree(short, ignore_errors=True)


# ----- the silence of the site ---------------------------------------------------------------------------------------
def test_the_shim_ends_a_link_the_site_stopped_answering(tmp_path):
    import asyncio
    from mapnav_eval.remote import shim
    site = load(site_dict(tmp_path, heartbeat_timeout_s=30))
    plan = Plan(site, ["-u", "-m", "mapnav_eval.sim.server", "--socket", str(tmp_path / "s.sock"), "--ready-file",
                       str(tmp_path / "s.sock.ready")], {"PYTHONPATH": EVAL_SRC, "MAPNAV_EVAL_TOKEN": TOKEN})

    async def go():
        s = shim.Shim(site, plan, None, [])
        s.proc = await asyncio.create_subprocess_exec("sleep", "60", stdout=asyncio.subprocess.DEVNULL)
        s.t_running = time.monotonic() - 40
        s.last_rx = time.monotonic() - 31                           # nothing from the site for 31 s
        await asyncio.wait_for(s.watch(), 10)
        return await asyncio.wait_for(s.proc.wait(), 10)
    assert asyncio.run(go()) == -signal.SIGTERM


# ----- a long call through the relay ---------------------------------------------------------------------------------
SLOW_STEP_PLUGIN = '''"""A test plug-in: the kinematic body with a physics step that takes wall time, like Isaac's."""
import json, time
from pathlib import Path
from mapnav_eval.sim.bodies import BodySpec, register
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld


class Slow(KinematicBackend):
    BACKEND_NAME = "test_slow_step"

    def step(self):
        time.sleep(0.004)
        super().step()


def build(r):
    spec = json.loads(Path(r.kinematic_world).read_text())
    return Slow(KinematicWorld([Box(**b) for b in spec.get("boxes", [])]))


register(BodySpec(name="test_slow_step", description="a slow kinematic step", backend_names={"kinematic":
                  "test_slow_step"}, build=build))
'''


def test_a_long_call_costs_the_relay_no_more_than_a_short_one(tmp_path, monkeypatch):
    """The relay has no polling in a call's path: a walk whose steps take wall time (about 1 s) takes as long
    through the loopback site as direct, give or take a few milliseconds of relaying (the Isaac walk's +0.29 s on
    the GPU, measured under CPU load with n=3, is not the relay's)."""
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "slow_step_plugin.py").write_text(SLOW_STEP_PLUGIN)
    monkeypatch.setenv("PYTHONPATH", str(plugins))
    site = write_site(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                        {"local": str(plugins), "remote": str(plugins), "mode": "verify"}])
    extra = ["--plugin", "slow_step_plugin", "--body", "test_slow_step"]

    def walks(work, **kw):
        h = launch_server(kinematic_args(work, small=True) + extra, log_path=str(work / "server.log"),
                          ready_timeout_s=60, **kw)
        try:
            c = h.client()
            c.reset("initial", seed=1, run_id="w")
            out = []
            for _ in range(5):                    # the median of 5: two walks slowed by this machine's load are out
                t0 = time.monotonic()
                c.walk(1.0)
                out.append(time.monotonic() - t0)
                c.turn(180.0)
            c.close()
            return sorted(out)[2]
        finally:
            h.stop(30)
    direct, through = walks(tmp_path / "d", python=sys.executable), walks(tmp_path / "s", site=str(site))
    print(f"walk median: direct {direct:.3f} s, through the loopback site {through:.3f} s")
    assert direct > 0.3 and through - direct < 0.15, (direct, through)


def test_what_a_test_leaves_running_is_reaped(tmp_path):
    """The teardown reaper of the remote tests (``mapnav_eval.testing.reap``): a process that names the test's
    folder, its descendants and the process group of its own are killed and waited for; nothing else is touched."""
    from mapnav_eval.testing import left_running, reap
    marker = tmp_path / "left"
    leader = subprocess.Popen(["sh", "-c", f"sleep 120 & sleep 120; : {marker}"], start_new_session=True)
    other = subprocess.Popen(["sleep", "120"])
    try:
        deadline = time.monotonic() + 10
        while len(left_running(str(marker))) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        found = left_running(str(marker))
        assert leader.pid in found and len(found) == 3 and other.pid not in found
        killed = reap(str(marker), grace_s=0.2)
        assert len(killed) == 3 and leader.wait(timeout=10) == -signal.SIGKILL
        assert left_running(str(marker)) == [] and other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_a_host_whose_shim_died_is_reaped_through_its_server(tmp_path):
    """A host whose shim died names no test folder (its command line holds the site's copy); the server under it
    does, so the reaper finds the host as that server's ancestor running ``plan.HOST_MODULE`` (review finding 18)."""
    from mapnav_eval.remote.plan import HOST_MODULE
    from mapnav_eval.testing import left_running, reap
    marker = tmp_path / "server"
    host = subprocess.Popen(["sh", "-c", f'sh -c "$SERVER" & sleep 120; : {HOST_MODULE}'], start_new_session=True,
                            env={**os.environ, "SERVER": f"sleep 120; : {marker}"})   # only the server names it
    try:
        deadline = time.monotonic() + 10
        while len(left_running(str(marker))) < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert host.pid in left_running(str(marker))
        assert len(reap(str(marker), grace_s=0.2)) == 4 and host.wait(timeout=10) == -signal.SIGKILL
    finally:
        if host.poll() is None:
            os.killpg(host.pid, signal.SIGKILL)
