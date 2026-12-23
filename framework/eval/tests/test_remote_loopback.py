"""A server on a remote site, end to end on this machine: ``launch_server(site=...)`` -> the shim -> the host -> a real
``mapnav_eval.sim.server`` (the CPU kinematic backend, or the Isaac stand-in plug-in for the GPU lock), driven by
the harness's client through a scripted episode. Through the loopback site the episode gives exactly what a direct
server gives, and the run and eval files come back; the tokens appear on no command line and in no log; the host
holds the site's GPU lock for a GPU server; a differing input and a server's refusal are refusals (78), a held lock
is no capacity (75). The ssh and srun of a Slurm site are stand-ins (shell scripts: no network, no Slurm)."""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
import sys

import pytest

from mapnav_eval.sim import SimCrashed, SimRefused, gpu, launch_server
from mapnav_eval.sim.client import SimClient
from mapnav_eval.sim.launch import READY_SUFFIX

from mapnav_eval.remote.probe import comparable, scripted_episode as play

from remote_support import REPO, _executable, calls, kinematic_args, run_files, wait_gone, write_fakes, write_site


def launch(args, work, **kw):
    return launch_server(args, log_path=str(work / "server.log"), ready_timeout_s=120, **kw)


def ready_of(handle) -> dict:
    return json.loads(Path(handle.socket_path + READY_SUFFIX).read_text())


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


def test_a_scripted_episode_through_the_loopback_site_equals_a_direct_one(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)     # the server's code is this harness alone: one folder checked
    direct_dir, loop_dir = tmp_path / "direct", tmp_path / "loop"
    direct = launch(kinematic_args(direct_dir), direct_dir, python=sys.executable)
    got_direct = play(direct, direct_dir / "out")
    site = write_site(tmp_path)
    caches = set((REPO / "framework" / "eval" / "src").rglob("__pycache__"))
    args = kinematic_args(loop_dir)
    (loop_dir / "eval").mkdir()
    (loop_dir / "eval" / "keep.txt").write_text("this machine's")                 # nothing here is deleted
    (loop_dir / "eval" / "server_0001.log").write_text("this machine's")          # nor the harness's own logs
    handle = launch(args, loop_dir, site=str(site))
    ready = ready_of(handle)
    (tmp_path / "launch" / ready["launch_id"] / "eval_dir" / "server_0001.log").write_text("the site's")
    procs = {"shim": handle.proc.pid, "host": ready["site_job"]["pid"], "server": ready["remote"]["server_pid"]}
    assert all(cmdline(p) for p in procs.values()) and handle.eval_token not in "".join(map(cmdline, procs.values()))
    got = play(handle, loop_dir / "out")
    assert got["exit_status"] == got_direct["exit_status"] == 0 and got["crashes"] == []
    assert comparable(got) == comparable(got_direct)
    assert got["run_dir"] == str(loop_dir / "runs" / "smoke")             # reset's run_dir: this machine's folder
    assert run_files(loop_dir / "runs") == run_files(direct_dir / "runs")  # the run files came back, the same
    assert (loop_dir / "eval" / "keep.txt").read_text() == (loop_dir / "eval" / "server_0001.log").read_text() == \
        "this machine's"
    (loop_dir / "eval" / "keep.txt").unlink()
    (loop_dir / "eval" / "server_0001.log").unlink()
    assert run_files(loop_dir / "eval") == run_files(direct_dir / "eval") and (loop_dir / "eval/smoke").is_dir()
    assert set(run_files(loop_dir / "runs")) >= {"smoke/run.json", "smoke/odom.jsonl", "smoke/sim_log.jsonl"}
    remote_socket = ready["remote"]["socket"]
    assert not any(os.path.lexists(p) for p in (handle.socket_path, handle.socket_path + READY_SUFFIX,
                                                remote_socket, remote_socket + READY_SUFFIX))
    log = (loop_dir / "server.log").read_text()
    assert handle.eval_token not in log and "<secret>" in log
    assert '"inputs_checked": 1, "mismatches": []' in log and "final copy-back complete" in log
    assert "done: server exit 0" in log and f"copied 2 input(s) to {json.loads(site.read_text())['name']}" in log
    launch_dir = next((tmp_path / "launch").iterdir())
    assert (launch_dir / "runs_root/smoke/run.json").is_file()            # the site keeps its own copy
    assert all(wait_gone(p, 10) for p in procs.values())
    assert set((REPO / "framework" / "eval" / "src").rglob("__pycache__")) <= caches       # the host wrote no bytecode


def test_the_site_holds_its_gpu_lock_for_a_gpu_server(tmp_path, monkeypatch, isaac_stand_in):
    """The Isaac stand-in (an ``isaac`` body on the CPU) needs the GPU lock: the host takes the site's lock and hands
    it to the server, which holds it through the inherited descriptor; a lock of the job's own is removed after it.
    A lock another process holds stops the launch before the server starts: exit status 75 (no capacity)."""
    fakes = write_fakes(tmp_path / "fakes")
    monkeypatch.setenv("PATH", f"{fakes}{os.pathsep}{os.environ['PATH']}")      # nvidia-smi: the stand-in
    plugins = os.environ["PYTHONPATH"]
    monkeypatch.setenv("PYTHONPATH", plugins)
    mirror = [{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
              {"local": plugins, "remote": plugins, "mode": "verify"}]
    lock_template = str(tmp_path / "locks" / "gpu_{job}.lock")
    (tmp_path / "locks").mkdir()
    site = write_site(tmp_path, mirror=mirror, gpu_lock=lock_template)
    args = kinematic_args(tmp_path / "w", small=True)
    args[args.index("--backend") + 1] = "isaac"
    handle = launch(args + isaac_stand_in, tmp_path, site=str(site))
    try:
        ready = ready_of(handle)
        lock = Path(lock_template.replace("{job}", f"pid{ready['site_job']['pid']}"))
        held = gpu.status(lock)
        assert not held["free"] and held["holder"]["role"] == "mapnav remote site host"
        assert held["holder"]["server_pids"] == [ready["remote"]["server_pid"]]
        c = handle.client()
        c.reset("initial", seed=1, run_id="g")
        assert handle.eval_info()["gpu"]["gpu"] == "holds the lock through an inherited descriptor"
        assert ready["site_job"]["gpus"] == ["Stand-in GPU, 000.00, 48000 MiB, 1 MiB"]
        c.close()
    finally:
        assert handle.stop(60) == 0
    assert list((tmp_path / "locks").iterdir()) == []                      # the job's own lock, removed
    shared = tmp_path / "shared.lock"
    site2 = write_site(tmp_path, "site2.json", mirror=mirror, gpu_lock=str(shared))
    with gpu.Hold(shared, {"what": "another job"}):
        with pytest.raises(SimCrashed) as info:
            launch(args + isaac_stand_in, tmp_path / "w", site=str(site2))
    assert info.value.exit_status == 75 and info.value.phase == "startup"
    log = (tmp_path / "w" / "server.log").read_text()
    assert "no capacity: the GPU lock" in log and "server pid" not in log.split("no capacity")[-1]
    assert gpu.status(shared)["free"]


def test_a_site_whose_copy_differs_refuses_the_launch(tmp_path):
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    (here / "frame.json").write_text(json.dumps({"frame": 1}))                 # a repository-like input: checked
    (there / "frame.json").write_text(json.dumps({"frame": 1, "changed": True}))
    site = write_site(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                        {"local": str(here), "remote": str(there), "mode": "verify"}])
    args = kinematic_args(tmp_path / "w") + ["--area-frame", str(here / "frame.json")]
    with pytest.raises(SimRefused) as info:
        launch(args, tmp_path / "w", site=str(site))
    assert info.value.exit_status == 78
    log = (tmp_path / "w" / "server.log").read_text()
    assert f"refused: the site's inputs differ from the shim machine's: {there / 'frame.json'} (file)" in log
    assert "server pid" not in log


def test_a_refusal_of_the_server_or_the_shim_reaches_the_client_as_a_refusal(tmp_path):
    site = write_site(tmp_path)
    with pytest.raises(SimRefused) as info:                                  # the server on the site refuses it
        launch(kinematic_args(tmp_path / "a") + ["--follower", "no_such_follower"], tmp_path / "a", site=str(site))
    assert info.value.exit_status == 78
    assert "refused: follower" in (tmp_path / "a" / "server.log").read_text()
    with pytest.raises(SimRefused):                                          # the shim refuses it before the site
        launch(kinematic_args(tmp_path / "b") + ["--start-table", str(tmp_path / "absent.json")], tmp_path / "b",
               site=str(site))
    assert "refused: --start-table" in (tmp_path / "b" / "server.log").read_text()
    with pytest.raises(SimRefused, match="pass no gpu_lock or pass_fds with site="):
        launch_server(kinematic_args(tmp_path / "c"), site=str(site), pass_fds=(0,))


@pytest.mark.parametrize("wrong", ["python", "harness_copy", "launch_root", "cap_lock", "input"])
def test_a_wrongly_configured_site_is_a_refusal_not_a_crash(tmp_path, wrong):
    """What a site's configuration gets wrong ends the launch as a refusal (78, SimRefused) with its reason in the
    log, never as the simulator's crash: a site python that cannot run, no copy of this harness on the site (both
    checked on the login node, before any job), a launch folder that cannot be made there, a gpu_cap lock this machine
    cannot open, an input of this machine it cannot read (before them: 127, 1 and 255, SimCrashed)."""
    a_file = tmp_path / "a_file"
    a_file.write_text("")
    work = tmp_path / "w"
    args = kinematic_args(work)
    fakes = write_fakes(tmp_path / "fakes")
    kw, words = {
        "python": ({"python": str(tmp_path / "no_python")}, f"the site's python {tmp_path / 'no_python'} is not"),
        "harness_copy": ({"mirror": [{"local": str(REPO), "remote": str(tmp_path / "empty"), "mode": "verify"}]},
                         "the site has no copy of this harness"),
        "launch_root": ({"launch_root": str(a_file / "launch")}, "the launch's folders cannot be made"),
        "cap_lock": ({"transport": "ssh+srun", "fakes": fakes,
                      "gpu_cap": {"user": "someone", "max_gpus": 2, "lock": str(a_file / "cap.lock")}},
                     "the site's gpu_cap lock"),
        "input": ({}, "--start-table"),
    }[wrong]
    if wrong == "input":
        (work / "start.json").chmod(0)
    with pytest.raises(SimRefused) as info:
        launch(args, work, site=str(write_site(tmp_path, **kw)))
    assert info.value.exit_status == 78
    log = (work / "server.log").read_text()
    assert "refused: " in log and words in log, log
    assert not any(c.startswith("srun ") for c in calls(fakes))             # no job was asked for


def test_a_harness_copy_the_host_cannot_import_is_a_refusal():
    """The node's half of the copy's check: the host's command exits 78 when its copy of the harness cannot be
    imported (the login node may see another file system than the job's node)."""
    from mapnav_eval.remote.plan import host_command
    r = subprocess.run([sys.executable] + host_command(sys.executable, "/nonexistent/harness/src")[1:],
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 78 and r.stdout == ""
    assert "refused: the site copy of the harness (/nonexistent/harness/src) cannot be imported" in r.stderr


def test_a_launch_through_ssh_and_srun(tmp_path, monkeypatch):
    """A Slurm site through the stand-ins: the link runs ``ssh <host> 'exec srun ... <host command>'``, the inputs go
    and the run comes back by rsync over that ssh, the job has its id (4242), its own folder (removed after it, and a
    folder of an ended job swept first) and its cache in that folder; the episode is a direct one's."""
    fakes = write_fakes(tmp_path / "fakes")
    monkeypatch.setenv("FAKE_SQUEUE_JOBS", "4242 4300")
    scratch = tmp_path / "scratch"
    (scratch / "remote_sim-4100").mkdir(parents=True)                      # an ended job's folder
    (scratch / "remote_sim-4300").mkdir()                                  # a running job's folder: kept
    site = write_site(tmp_path, transport="ssh+srun", fakes=fakes, job_scratch=str(scratch / "remote_sim-{job}"),
                      server_env={"XDG_CACHE_HOME": str(scratch / "remote_sim-{job}" / "xdg")})
    direct_dir, loop_dir = tmp_path / "direct", tmp_path / "slurm"
    got_direct = play(launch(kinematic_args(direct_dir, small=True), direct_dir, python=sys.executable),
                      direct_dir / "out")
    handle = launch(kinematic_args(loop_dir, small=True), loop_dir, site=str(site))
    ready = ready_of(handle)
    assert ready["site_job"]["slurm_job_id"] == "4242" and ready["site_job"]["slurm_node"] == "fake-node"
    env = Path(f"/proc/{ready['remote']['server_pid']}/environ").read_bytes().split(b"\0")
    assert f"XDG_CACHE_HOME={scratch}/remote_sim-4242/xdg".encode() in env
    assert sorted(p.name for p in scratch.iterdir()) == ["remote_sim-4242", "remote_sim-4300"]
    got = play(handle, loop_dir / "out")
    assert comparable(got) == comparable(got_direct) and got["exit_status"] == 0
    assert run_files(loop_dir / "runs") == run_files(direct_dir / "runs")
    assert sorted(p.name for p in scratch.iterdir()) == ["remote_sim-4300"]   # this job's folder, removed
    made = calls(fakes)
    srun = [c for c in made if c.startswith("srun ")]
    assert len(srun) == 1 and "--job-name=mapnav-sim-" in srun[0] and "--partition=test" in srun[0]
    assert "--ntasks=1 --unbuffered" in srun[0] and "-I -B -u -c import os, sys" in srun[0]
    assert any(c.startswith("ssh -T -e none -o BatchMode=yes site.invalid exec srun") for c in made)
    assert any("rsync --server" in c for c in made)                         # inputs and copy-back over the ssh
    assert all("site.invalid" in c for c in made if c.startswith("ssh "))
    from mapnav_eval.remote.shim import LOGIN_NODE_COMMANDS                 # the lab's rule: nothing else there
    login = [c.split(" site.invalid ", 1)[1] for c in made if c.startswith("ssh ")]
    assert all(x.startswith(LOGIN_NODE_COMMANDS) for x in login), login


@pytest.mark.parametrize("ending, status", [("srun_busy", 75), ("srun_other", 255), ("python_127", 255),
                                            ("python_78", 78)])
def test_a_link_that_ends_before_the_server_exits_as_documented(tmp_path, monkeypatch, ending, status):
    """The shim's status is its documentation's, never the link's own: srun finding no room within its --immediate is
    no capacity (75, nothing ran), the host's command refusing the site's copy is 78 (plan.host_command), any other
    end of the link without the server's status is 255 (before: srun's 1, a shell's 127 passed through)."""
    fakes = write_fakes(tmp_path / "fakes")
    kw = {"transport": "ssh+srun", "fakes": fakes}
    if ending.startswith("srun_"):
        monkeypatch.setenv("FAKE_SRUN_FAILS", ending[len("srun_"):])
    else:
        code = 78 if status == 78 else 127
        kw["python"] = str(_executable(tmp_path / "bin" / "python", f"#!/bin/sh\nexit {code}\n"))
    work = tmp_path / "w"
    sock_dir = tempfile.mkdtemp(dir="/tmp")                                # short: an AF_UNIX path's limit
    sock = os.path.join(sock_dir, "s.sock")
    try:
        with pytest.raises(SimRefused if status == 78 else SimCrashed) as info:
            launch(kinematic_args(work), work, site=str(write_site(tmp_path, **kw)), socket_path=sock)
        assert os.listdir(sock_dir) == []                  # no exit record of a launch that never became a handle
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    assert info.value.exit_status == status and getattr(info.value, "phase", "startup") == "startup"
    log = (work / "server.log").read_text()
    if ending == "srun_busy":
        assert "Requested nodes are busy" in log and "srun found no resources within its --immediate" in log
    elif status == 255:
        assert "the link ended without the server's exit status" in log


def test_a_busy_cap_ends_as_no_capacity_within_the_callers_ready_timeout(tmp_path):
    """Another launch holds the site's cap lock: the wait for it ends within the caller's ready timeout, less what the
    start needs (shim.START_RESERVE_S), as no capacity (75, SimCrashed at start-up: the runner's SIM_BUSY). Before, it
    waited CAP_LOCK_WAIT_S (600 s), longer than the runner's 300 s, so a busy cap was a start-up timeout."""
    import fcntl
    from mapnav_eval.remote import shim
    from remote_support import deadline
    assert (shim.cap_wait(None), shim.cap_wait(300), shim.cap_wait(900), shim.cap_wait(100)) == (600, 150, 600, 0)
    fakes = write_fakes(tmp_path / "fakes")
    cap_lock = tmp_path / "cap.lock"
    site = write_site(tmp_path, transport="ssh+srun", fakes=fakes,
                      gpu_cap={"user": "someone", "max_gpus": 2, "lock": str(cap_lock)})
    held = os.open(cap_lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)                                      # another launch, counting
    work = tmp_path / "w"
    try:
        with deadline(60, "a launch waiting on a held cap lock"), pytest.raises(SimCrashed) as info:
            launch_server(kinematic_args(work), site=str(site), log_path=str(work / "server.log"),
                          ready_timeout_s=shim.START_RESERVE_S + 2)
    finally:
        os.close(held)
    assert (info.value.exit_status, info.value.phase) == (75, "startup")
    assert f"no capacity: another launch held {cap_lock} for 2 s" in (work / "server.log").read_text()
    assert not any(c.startswith("srun ") for c in calls(fakes))


def test_a_stages_start_allowance_is_kept_for_the_start_through_a_site(tmp_path):
    """A stage whose manifest allows its server a longer start (``start_allowance``, a GRScenes home's 600 s): the
    caller's ready timeout through a site holds the cap wait every stage gets and then that start
    (``shim.site_ready_timeout``), and the shim keeps the allowance of it for the start, so a busy cap still ends as no
    capacity within it and the start is never cut to START_RESERVE_S. Without an allowance nothing changes."""
    import fcntl
    from mapnav_eval.remote import shim
    from remote_support import deadline
    assert shim.site_ready_timeout(300) == 300 and shim.site_ready_timeout(300, 100.0) == 300
    assert shim.site_ready_timeout(300, 600.0) == 750
    assert (shim.cap_wait(750, 600.0), shim.cap_wait(300, 600.0), shim.cap_wait(300, 100.0)) == (150, 0, 150)
    assert shim.command("s.json", 750, 600.0)[-5:] == ["--ready-timeout", "750", "--start-allowance", "600", "--"]
    assert "--start-allowance" not in shim.command("s.json", 300)
    fakes = write_fakes(tmp_path / "fakes")
    cap_lock = tmp_path / "cap.lock"
    site = write_site(tmp_path, transport="ssh+srun", fakes=fakes,
                      gpu_cap={"user": "someone", "max_gpus": 2, "lock": str(cap_lock)})
    held = os.open(cap_lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX)                                      # another launch, counting
    work = tmp_path / "w"
    try:                                  # without the allowance the shim would wait 452 s of the 602 for the cap
        with deadline(60, "a launch waiting on a held cap lock"), pytest.raises(SimCrashed) as info:
            launch_server(kinematic_args(work), site=str(site), log_path=str(work / "server.log"),
                          ready_timeout_s=602.0, start_allowance_s=600.0)
    finally:
        os.close(held)
    assert (info.value.exit_status, info.value.phase) == (75, "startup")
    assert f"no capacity: another launch held {cap_lock} for 2 s" in (work / "server.log").read_text()


def test_a_run_folder_inside_a_mirrored_checkout_is_copied_not_checked(tmp_path):
    """The runner's default experiments folder lies in the checkout; on a real site the checkout's mirror is another
    folder, which has no copy of the files written for this run. They are copied into the launch, and the episode
    runs (before the port's fix the host refused them: missing on this site)."""
    checkout, site_copy = tmp_path / "checkout", tmp_path / "site_checkout"
    site_copy.mkdir()
    run = checkout / "experiments" / "runs" / "d" / "r1"
    site = write_site(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                        {"local": str(checkout), "remote": str(site_copy), "mode": "verify"}])
    args = kinematic_args(run / "evaluation", small=True)
    handle = launch(args, run, site=str(site))
    got = play(handle, run / "out")
    assert got["exit_status"] == 0 and got["crashes"] == []
    assert (run / "evaluation" / "runs" / "smoke" / "run.json").is_file()
    assert not any(site_copy.iterdir())                                  # nothing was looked for in the mirror


def test_a_comparison_runs_eval_folder_inside_its_run_folder_is_refused_on_a_site_as_here(tmp_path):
    from eval_support import CAPS, area_frame_file
    from mapnav_eval.run_config import RunConfig
    frame, rule = area_frame_file(tmp_path)
    rc = tmp_path / "rc.json"
    rc.write_text(json.dumps(RunConfig(**CAPS, method="m", purpose="comparison", area_rule_sha256=rule).to_dict()))
    site = write_site(tmp_path)
    for where, kw in (("here", {"python": sys.executable}), ("site", {"site": str(site)})):
        work = tmp_path / where
        args = kinematic_args(work)                                      # the shared rig: a comparison run's
        args[args.index("--eval-dir") + 1] = str(work / "runs" / "eval")
        with pytest.raises(SimRefused) as info:
            launch(args + ["--area-frame", frame, "--run-config", str(rc)], work, **kw)
        assert info.value.exit_status == 78, where
        assert "refused: --eval-dir lies inside --runs-root" in (work / "server.log").read_text(), where


def test_the_run_configs_caps_reach_a_server_on_a_site_as_here(tmp_path):
    """The run config file (``--run-config``, a run file the site gets a copy of) carries the benchmark caps: the server
    on the site validates them and records them in run.json (the walk cap withheld from the method), as a server here
    does."""
    from mapnav_eval.run_config import EPISODE_CAP_NAMES, WITHHELD, RunConfig
    caps = {"max_walk_m": 40.0, "max_sim_time_s": 900.0, "max_wall_s": 1200.0, "max_model_calls": 7,
            "max_cost_usd": 0.5}
    rc = tmp_path / "rc.json"
    from mapnav_eval.testing import small_rig_document          # kinematic_args(small=True)'s rig
    rc.write_text(json.dumps(RunConfig(method="m", purpose="diagnostic", rig=small_rig_document(), **caps).to_dict()))
    site = write_site(tmp_path)
    runs = {}
    for where, kw in (("here", {"python": sys.executable}), ("site", {"site": str(site)})):
        work = tmp_path / where
        handle = launch(kinematic_args(work, small=True) + ["--run-config", str(rc)], work, **kw)
        assert play(handle, work / "out")["exit_status"] == 0, where
        runs[where] = json.loads((work / "runs" / "smoke" / "run.json").read_text())["run_config"]
    assert runs["site"] == runs["here"]
    assert {k: runs["site"][k] for k in EPISODE_CAP_NAMES} == {**caps, "max_walk_m": WITHHELD,
                                                               "max_sim_time_s": WITHHELD}   # the simulator's (T20)


def test_no_process_of_the_launch_but_the_server_gets_the_tokens(tmp_path, monkeypatch):
    from remote_support import slow_rsync
    bin_ = slow_rsync(tmp_path / "bin", 0)                               # an rsync that writes its environment down
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    handle = launch(kinematic_args(tmp_path / "w", small=True), tmp_path / "w", site=str(write_site(tmp_path)),
                    enable_oracle=True)
    ready = ready_of(handle)
    host_env = Path(f"/proc/{ready['site_job']['pid']}/environ").read_bytes()
    server_env = Path(f"/proc/{ready['remote']['server_pid']}/environ").read_bytes()
    assert handle.eval_token.encode() not in host_env and handle.oracle_token.encode() not in host_env
    assert handle.eval_token.encode() in server_env                     # the server's own, from the spec
    assert handle.stop(30) == 0
    envs = [p.read_text() for p in bin_.glob("rsync_env.*")]
    assert len(envs) >= 2 and not any(handle.eval_token in e or handle.oracle_token in e for e in envs)


def test_a_client_that_stops_reading_does_not_stop_the_link(tmp_path):
    """A client that asked for 25 MB of views and reads none of it: the shim keeps reading the link (its replies
    wait in that client's own queue), so another client is served and the heartbeat goes on."""
    import socket
    from mapnav_eval.sim import rpc
    from remote_support import deadline
    with deadline(120, "a client that stops reading"):                 # a stopped link would hang, not fail
        handle = launch(kinematic_args(tmp_path / "w"), tmp_path / "w", site=str(write_site(tmp_path)))
        try:
            c = handle.client()
            c.reset("initial", seed=1, run_id="stall")
            stalled = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            stalled.connect(handle.socket_path)
            rpc.send(stalled, {"method": "capture_views", "args": {"with_depth": True}})     # never read
            time.sleep(2.0)
            other = SimClient(handle.socket_path, rpc_timeout_s=20)
            assert other.odometry() is not None and other.sim_time() >= 0.0
            other.close()
            stalled.close()
            c.close()
        finally:
            assert handle.stop(60) == 0
