"""The link's pieces (``mapnav_eval.remote.link`` and the shim's helpers): frames and their refusals, a payload cut
into frames, the rpc stream parsed as far as message boundaries (headers rewritten, blobs untouched, whatever the
chunking), the site's GPU cap counted under a lock (through the ssh stand-in: no network), and the crash lines a copy
back keeps."""
import asyncio
import json
import os
from pathlib import Path
import posixpath
import random
import subprocess

import numpy as np
import pytest

from mapnav_eval.remote import link, shim
from mapnav_eval.remote.plan import Plan
from mapnav_eval.remote.site import load
from mapnav_eval.sim import rpc
from mapnav_eval.sim.launch import EVAL_SRC

from remote_support import calls, site_dict, slow_rsync, write_fakes


def _reader(data: bytes) -> asyncio.StreamReader:
    r = asyncio.StreamReader()
    r.feed_data(data)
    r.feed_eof()
    return r


def test_frames_and_their_refusals():
    async def go():
        data = link.frame(link.DATA, b"abc", 7) + link.frame(link.PING)
        r = _reader(data)
        assert await link.read_frame(r) == (link.DATA, 7, b"abc")
        assert await link.read_frame(r) == (link.PING, 0, b"")
        assert await link.read_frame(r) is None                                  # a clean end
        for bad, words in ((b"\x00" * 10, "magic 0x00"), (b"Welcome to the cluster", "not a frame: b'Welcome to'"),
                           (link.HEADER.pack(link.MAGIC, 99, 0, 0), "kind 99"),
                           (link.HEADER.pack(link.MAGIC, link.DATA, 0, link.MAX_FRAME + 1), "length"),
                           (link.frame(link.DATA, b"abc")[:5], "inside a frame header"),
                           (link.frame(link.DATA, b"abcdef")[:-2], "inside a frame")):
            with pytest.raises(link.LinkError, match=words):
                await link.read_frame(_reader(bad))
        with pytest.raises(link.LinkError) as info:                              # the host's side: no bytes quoted
            await link.read_frame(_reader(b"eval-token-0123456789"), show_bytes=False)
        assert "eval-token" not in str(info.value) and "not a frame (10 bytes; magic 0x65" in str(info.value)
    asyncio.run(go())


def test_a_stream_payload_is_cut_into_frames_of_at_most_max_data():
    class Writer:
        def __init__(self):
            self.out = bytearray()

        def write(self, b):
            self.out += b

        async def drain(self):
            pass

    async def go():
        w = Writer()
        s = link.Sender(w)
        payload = os.urandom(2 * link.MAX_DATA + 5)
        await s.send(link.DATA, payload, 3)
        r = _reader(bytes(w.out))
        got = []
        while (fr := await link.read_frame(r)) is not None:
            got.append(fr)
        assert [len(p) for _, _, p in got] == [link.MAX_DATA, link.MAX_DATA, 5]
        assert b"".join(p for _, _, p in got) == payload and {c for _, c, _ in got} == {3}
        assert s.sent == len(w.out)
        with pytest.raises(ValueError, match="too large for one frame"):
            await s.send(link.INFO, b"x" * (link.MAX_FRAME + 1))
    asyncio.run(go())


def test_the_rpc_stream_is_parsed_as_far_as_message_boundaries():
    """Headers are seen (and one may be replaced), blob bytes pass untouched, whatever the chunking of the stream."""
    msgs = [rpc.encode({"method": "reset", "args": {}}),
            rpc.encode({"ok": True, "result": {"run_id": "r", "run_dir": "/site/runs/r"}}),
            rpc.encode({"ok": True, "result": {"img": np.arange(300000, dtype=np.uint8), "d": np.ones(7, np.float32)}}),
            rpc.encode({"ok": True, "result": None})]
    stream = b"".join(msgs)
    rng = random.Random(0)
    for trial in range(20):
        seen = []

        def on_header(head):
            seen.append(head["body"])
            if (head["body"].get("result") or {}).get("run_dir"):
                return {**head, "body": {**head["body"], "result": {**head["body"]["result"], "run_dir": "/here/r"}}}
            return None
        s = shim.RpcStream(on_header, "t")
        out, i = bytearray(), 0
        while i < len(stream):
            k = 1 if trial == 0 else rng.randint(1, 70000)
            out += s.feed(stream[i:i + k])
            i += k
        assert len(seen) == 4 and not s.broken
        moved = rpc.encode({"ok": True, "result": {"run_id": "r", "run_dir": "/here/r"}})
        expected = msgs[0] + moved + msgs[2] + msgs[3]
        assert bytes(out) == expected, trial


def test_a_stream_it_cannot_parse_passes_unchanged():
    s = shim.RpcStream(lambda h: None, "t")
    junk = rpc.LENGTH.pack(5) + b"notjs" + b"tail"
    assert s.feed(junk) == junk and s.broken
    assert s.feed(b"more") == b"more"


def test_the_gpus_of_a_users_jobs():
    lines = ["1385|RUNNING|gres/gpu:rtx_6000_ada:1|1", "1386|PENDING|gpu:2|1", "7|RUNNING|N/A|1",
             "8|RUNNING|gres:gpu|3", "9|RUNNING|cpu=2,gres/gpu=1|2"]
    assert shim.gpus_in(lines) == 1 + 2 + 0 + 3 + 2


@pytest.mark.parametrize("line", ["bad line", "12|RUNNING|gres/gpu:1", "|RUNNING|gres/gpu:1|1",
                                  "12|RUNNING|gres/gpu:1|?", "12|RUNNING|gres/gpu:1|1|extra"])
def test_a_line_the_count_cannot_read_makes_it_uncertain(line):
    with pytest.raises(ValueError, match="squeue line"):
        shim.gpus_in(["11|RUNNING|gres/gpu:1|1", line])


def _cap_site(work, fakes, used_lines, **cap):
    lines = work / "squeue.txt"
    lines.write_text("".join(x + "\n" for x in used_lines))
    data = site_dict(work, transport="ssh+srun", fakes=fakes,
                     gpu_cap={"user": "someone", "max_gpus": cap.get("max_gpus", 2), "lock": str(work / "cap.lock")})
    if cap.get("per_job", 1) == 0:                                 # a CPU job: srun asks for no GPU
        data["srun"] = [x for x in data["srun"] if not x.startswith("--gres")]
    return load(data), lines


def _plan(site, work):
    return Plan(site, ["-u", "-m", "mapnav_eval.sim.server", "--socket", str(work / "s.sock"), "--ready-file",
                       str(work / "s.sock.ready"), "--runs-root", str(work / "runs")],
                {"PYTHONPATH": EVAL_SRC, "MAPNAV_EVAL_TOKEN": "t"})


def test_the_gpu_cap_is_counted_under_a_lock_through_the_login_node(tmp_path, monkeypatch):
    fakes = write_fakes(tmp_path / "fakes")
    site, lines = _cap_site(tmp_path, fakes, ["11|RUNNING|gres/gpu:1|1"])
    monkeypatch.setenv("FAKE_SQUEUE_LINES", str(lines))
    plan = _plan(site, tmp_path)
    lock = shim.prepare(site, plan)              # 1 held + 1 asked <= 2: allowed, the lock kept until the job runs
    try:
        assert lock is not None
        with pytest.raises(shim.NoCapacity, match="another launch held"):
            shim.take_cap_lock(str(tmp_path / "cap.lock"), wait_s=0.0)
    finally:
        os.close(lock)
    assert os.path.isdir(plan.launch_dir + "/runs_root") and os.path.isdir(plan.launch_dir + "/inputs")
    login = [c for c in calls(fakes) if c.startswith("ssh") and "squeue" in c][-1]
    assert "site.invalid" in login and login.endswith("site.invalid squeue -u someone -h -o '%i|%T|%b|%D'")
    lines.write_text("11|RUNNING|gres/gpu:1|1\n12|PENDING|gres/gpu:1|1\n")
    with pytest.raises(shim.NoCapacity, match="2 GPU\\(s\\) of someone's cap of 2 are held or pending"):
        shim.prepare(site, _plan(site, tmp_path))
    os.close(shim.take_cap_lock(str(tmp_path / "cap.lock"), wait_s=0.0))       # released after the refusal
    lines.write_text("11|RUNNING|gres/gpu:1|1\nsqueue: warning: something\n")     # a line it cannot read
    with pytest.raises(shim.NoCapacity, match="the GPU count is uncertain .*squeue: warning"):
        shim.prepare(site, _plan(site, tmp_path))
    os.close(shim.take_cap_lock(str(tmp_path / "cap.lock"), wait_s=0.0))       # released after the refusal
    monkeypatch.setenv("FAKE_SQUEUE_FAIL", "1")
    with pytest.raises(shim.NoCapacity, match="the GPU count is unknown, so no job is asked for"):
        shim.prepare(site, _plan(site, tmp_path))
    cpu, _ = _cap_site(tmp_path, fakes, [], per_job=0)               # a CPU job is not counted
    assert shim.prepare(cpu, _plan(cpu, tmp_path)) is None


def test_the_preflight_lists_what_a_sites_settings_get_wrong(tmp_path):
    """shim.preflight, the runner's check before a run exists: every file test of a launch's login-node checks that
    fails, each in one line; a login banner on stdout is none of them; a harness under no verify mirror is one."""
    from remote_support import REPO, _executable
    fakes = write_fakes(tmp_path / "fakes")
    a_file = tmp_path / "a_file"
    a_file.write_text("")
    assert shim.preflight(load(site_dict(tmp_path))) == []
    banner = _executable(tmp_path / "bin" / "ssh", f'#!/bin/sh\necho "Welcome to the cluster"\nexec {fakes / "ssh"} "$@"\n')
    assert shim.preflight(load({**site_dict(tmp_path, transport="ssh", fakes=fakes), "ssh": str(banner)})) == []
    wrong = shim.preflight(load(site_dict(tmp_path, python=str(tmp_path / "no_python"),
                                          launch_root=str(a_file / "launch"))))
    assert wrong == [f"the site's python {tmp_path / 'no_python'} is not executable",
                     f"the launch's folders cannot be made under {a_file / 'launch'}"]
    empty = tmp_path / "empty"
    no_copy = shim.preflight(load(site_dict(tmp_path, mirror=[{"local": str(REPO), "remote": str(empty),
                                                               "mode": "verify"}])))
    assert len(no_copy) == 1 and no_copy[0].startswith("the site has no copy of this harness")
    elsewhere = shim.preflight(load(site_dict(tmp_path, mirror=[{"local": str(tmp_path), "remote": str(tmp_path),
                                                                 "mode": "verify"}])))
    assert len(elsewhere) == 1 and "is under no verify mirror of site loopback-test" in elsewhere[0]


def test_the_shim_exits_75_without_capacity_and_78_on_a_refused_launch(tmp_path, monkeypatch, capsys):
    fakes = write_fakes(tmp_path / "fakes")
    site_file = tmp_path / "site.json"
    full = tmp_path / "full.txt"
    full.write_text("1|RUNNING|gres/gpu:2|1\n")
    site_file.write_text(json.dumps(site_dict(tmp_path, transport="ssh+srun", fakes=fakes, gpu_cap={
        "user": "someone", "max_gpus": 2, "lock": str(tmp_path / "cap.lock")})))
    monkeypatch.setenv("FAKE_SQUEUE_LINES", str(full))
    monkeypatch.setenv("PYTHONPATH", EVAL_SRC)
    args = ["--site", str(site_file), "--", "-u", "-m", "mapnav_eval.sim.server", "--socket",
            str(tmp_path / "s.sock"), "--ready-file", str(tmp_path / "s.sock.ready")]
    assert shim.main(args) == link.EXIT_NO_CAPACITY == 75
    assert "no capacity: 2 GPU(s) of someone's cap of 2" in capsys.readouterr().out
    assert shim.main(["--site", str(tmp_path / "absent.json"), "--"] + args[2:]) == link.EXIT_REFUSED == 78
    assert "refused: site file" in capsys.readouterr().out
    with pytest.raises(SystemExit) as info:                      # its own argument errors are refused configurations
        shim.main(["--sight", "x"])
    assert info.value.code == 78


def test_a_copy_back_keeps_the_clients_crash_lines(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    log = run / "sim_log.jsonl"
    crash = json.dumps({"op": "sim_crashed", "failure_class": "D"}) + "\n"
    log.write_text('{"op": "reset"}\n' + crash)
    kept = shim.crash_lines(str(tmp_path / "runs"))
    assert kept == {str(log): [crash]}
    log.write_text('{"op": "reset"}\n{"op": "walk"}\n')            # the site's copy came back over it
    shim.restore_crash_lines(kept)
    assert log.read_text() == '{"op": "reset"}\n{"op": "walk"}\n' + crash
    shim.restore_crash_lines(kept)
    assert log.read_text().count("sim_crashed") == 1             # kept once


def test_a_crash_line_written_while_a_copy_back_runs_survives_it(tmp_path, monkeypatch):
    """The client may write its crash line while a copy-back runs: after the shim read the run folder's crash lines,
    before rsync renames the site's sim_log.jsonl over this one. The line is in the file rsync replaced, which the
    copy-back keeps aside (``shim.REPLACED_SUFFIX``) and reads after it; the aside folder is then gone."""
    import threading
    import time
    monkeypatch.setenv("PATH", f"{slow_rsync(tmp_path / 'bin', 2)}{os.pathsep}{os.environ['PATH']}")
    site = load(site_dict(tmp_path))
    plan = _plan(site, tmp_path)
    local, remote = plan.outputs["runs_root"]
    os.makedirs(f"{remote}/r")
    Path(remote, "r", "sim_log.jsonl").write_text('{"op": "reset"}\n{"op": "walk"}\n')
    Path(local, "r").mkdir(parents=True)
    Path(local, "r", "sim_log.jsonl").write_text('{"op": "reset"}\n')
    crash = json.dumps({"op": "sim_crashed", "failure_class": "D"}) + "\n"

    def client():                                 # during rsync's 2 s wait, after the shim read the folder
        time.sleep(1.0)
        with open(Path(local, "r", "sim_log.jsonl"), "a") as f:
            f.write(crash)
    writer = threading.Thread(target=client)
    writer.start()
    assert asyncio.run(shim.Shim(site, plan, None, []).sync("periodic", 30))
    writer.join()
    assert Path(local, "r", "sim_log.jsonl").read_text() == '{"op": "reset"}\n{"op": "walk"}\n' + crash
    assert not os.path.lexists(local + shim.REPLACED_SUFFIX)


def test_a_copy_back_cut_short_leaves_no_partial_file_in_the_run_folder(tmp_path, monkeypatch):
    """A copy-back killed mid-file (its budget spent; the same for a signal): rsync's partial file is in the copy-back's
    temporary folder beside the run folder (``shim.TEMP_SUFFIX``), which goes after it, never ``.<name>.XXXXXX`` in
    the run folder."""
    import shutil
    from remote_support import _executable
    real = shutil.which("rsync")
    _executable(tmp_path / "bin" / "rsync", f'#!/bin/sh\nexec {real} --bwlimit=100 "$@"\n')    # 100 kB/s: slow
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    site = load(site_dict(tmp_path))
    plan = _plan(site, tmp_path)
    local, remote = plan.outputs["runs_root"]
    os.makedirs(f"{remote}/r")
    Path(remote, "r", "big.bin").write_bytes(os.urandom(2 << 20))       # 2 MB: about 20 s at that rate
    assert not asyncio.run(shim.Shim(site, plan, None, []).sync("periodic", 2))
    left = [str(p.relative_to(local)) for p in Path(local).rglob("*") if p.is_file()]
    assert left == [], left
    assert not os.path.lexists(local + shim.TEMP_SUFFIX)


def test_the_copy_back_brings_no_link_device_or_special_file_of_the_site(tmp_path):
    """A site's run folder may hold a link to a file of this machine, or a FIFO: neither comes back, so nothing the
    copy-back or the client appends lands outside the run folder, and no reader blocks."""
    import asyncio
    site = load(site_dict(tmp_path))
    plan = _plan(site, tmp_path)
    remote = plan.outputs["runs_root"][1]
    victim = tmp_path / "victim.txt"
    victim.write_text("this machine's file\n")
    (tmp_path / "runs" / "r").mkdir(parents=True)
    (tmp_path / "runs" / "r" / "sim_log.jsonl").write_text('{"op": "reset"}\n{"op": "sim_crashed"}\n')
    os.makedirs(f"{remote}/r")
    os.symlink(victim, f"{remote}/r/sim_log.jsonl")
    os.symlink("/etc", f"{remote}/r/etc_link")
    os.mkfifo(f"{remote}/r/fifo")
    Path(remote, "r", "odom.jsonl").write_text("{}\n")
    assert asyncio.run(shim.Shim(site, plan, None, []).sync("final", 30))
    local = tmp_path / "runs" / "r"
    assert not os.path.islink(local / "sim_log.jsonl") and not os.path.lexists(local / "etc_link")
    assert not os.path.lexists(local / "fifo") and (local / "odom.jsonl").read_text() == "{}\n"
    assert victim.read_text() == "this machine's file\n"


def test_a_crash_line_is_never_read_or_appended_through_a_link(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("this machine's file\n")
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "sim_log.jsonl").symlink_to(victim)
    assert shim.crash_lines(str(tmp_path / "runs")) == {}
    shim.restore_crash_lines({str(run / "sim_log.jsonl"): ['{"op": "sim_crashed"}\n']})
    assert victim.read_text() == "this machine's file\n"


def test_the_clients_crash_line_never_goes_through_a_link(tmp_path):
    from mapnav_eval.sim.client import SimClient, SimCrashed
    victim = tmp_path / "victim.txt"
    victim.write_text("this machine's file\n")
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "sim_log.jsonl").symlink_to(victim)
    c = SimClient.__new__(SimClient)
    c.run_id, c.run_dir = "r", str(run)
    c._log_lost(SimCrashed("lost", 137))
    assert victim.read_text() == "this machine's file\n"
    (run / "sim_log.jsonl").unlink()
    c._log_lost(SimCrashed("lost", 137))
    assert '"op": "sim_crashed"' in (run / "sim_log.jsonl").read_text()


def test_a_command_that_fails_on_the_site_is_one_line(tmp_path, capsys):
    with pytest.raises(RuntimeError) as info:
        shim._run(["sh", "-c", "echo first >&2; echo 'the last line' >&2; exit 3"], 10, "the site's login node")
    assert str(info.value) == "the site's login node failed (exit 3): the last line"
    out = capsys.readouterr().out
    assert "the site's login node: first" in out and "the site's login node: the last line" in out


def test_a_sites_copy_it_cannot_read_is_named_not_raised(tmp_path):
    from mapnav_eval.remote.host import mismatched_inputs
    locked = tmp_path / "locked.json"
    locked.write_text("{}")
    locked.chmod(0)
    folder = tmp_path / "folder.json"
    folder.mkdir()
    try:
        got = mismatched_inputs([{"path": str(locked), "kind": "file", "sha256": "x"},
                                 {"path": str(folder), "kind": "file", "sha256": "x"},
                                 {"path": str(locked), "kind": "tree", "sha256": "x"}])
    finally:
        locked.chmod(0o644)
    assert got == [f"{locked}: unreadable on this site (PermissionError: Permission denied)",
                   f"{folder}: not a file on this site", f"{locked}: not a folder on this site"]


def test_asking_the_site_to_stop_after_the_link_process_ended_raises_nothing(monkeypatch):
    """The shim's SHUTDOWN when the link's process is already gone but its exit not yet read: closing the link finds
    no process, and the request ends quietly (an exception here would be one that nothing retrieves)."""
    from types import SimpleNamespace

    class GoneProcess:
        returncode = None

        async def wait(self):
            await asyncio.sleep(3600)

        def terminate(self):
            raise ProcessLookupError

    class QuietSender:
        async def send(self, kind, payload=b"", channel=0):
            pass
    monkeypatch.setattr(shim, "STOP_WAIT_S", 0.05)
    s = shim.Shim(None, SimpleNamespace(local_socket=None), None, [])
    s.proc, s.tx = GoneProcess(), QuietSender()
    asyncio.run(s.stop_remote("test"))


def test_a_caller_that_dies_while_the_launch_is_prepared_starts_no_job(tmp_path, monkeypatch):
    """The caller is taken before ``prepare`` (its cap wait, the login node and the inputs' copy can take minutes): a
    caller gone by then starts no job, which heartbeats would otherwise keep alive until its time limit."""
    from remote_support import kinematic_args, write_site
    parents = iter([4242] + [1] * 20)                    # the caller, then init once the caller has died
    monkeypatch.setattr(shim.os, "getppid", lambda: next(parents))
    monkeypatch.setattr(shim, "prepare", lambda site, plan, cap_wait_s: None)
    started = []

    async def run(self):
        started.append(self.parent)
        return 0
    monkeypatch.setattr(shim.Shim, "run", run)
    work = tmp_path / "w"
    argv = ["--site", str(write_site(tmp_path)), "--", "-u", "-m", "mapnav_eval.sim.server", "--socket",
            str(work / "s.sock"), "--ready-file", str(work / "s.sock.ready"), *kinematic_args(work, small=True)]
    assert shim.main(argv) == link.EXIT_LINK_LOST and started == []


def test_the_exit_record_is_never_written_through_a_link(tmp_path):
    """The shim's records in /tmp (the exit status, the ready file) are written as new files: a link planted at their
    temporary name is removed, not followed."""
    from types import SimpleNamespace
    victim = tmp_path / "victim"
    victim.write_text("keep")
    sock = tmp_path / "s.sock"
    os.symlink(victim, str(sock) + ".exit.tmp")
    s = shim.Shim(SimpleNamespace(name="t"), SimpleNamespace(local_socket=str(sock), launch_id="L"), None, [])
    s.record_exit(137)
    assert victim.read_text() == "keep" and json.loads(Path(str(sock) + ".exit").read_text())["status"] == 137
    assert oct(os.stat(str(sock) + ".exit").st_mode & 0o777) == "0o600"


def test_a_slurm_sites_login_node_runs_only_srun_squeue_scancel_and_file_transfers(tmp_path, monkeypatch, capsys):
    """The lab's rule (nothing on its login nodes but srun, squeue, scancel and file transfers; the coordinator of the
    clean round, 18 Dec 2026): an ssh+srun site's preflight, cap count, launch folders and link send its login node
    nothing else; the file tests run in the job's own step and refuse there (78), as the host's own refusal."""
    from remote_support import FAKE_HOST, REPO, _executable
    fakes = write_fakes(tmp_path / "fakes")
    kw = {"transport": "ssh+srun", "fakes": fakes}
    assert shim.preflight(load(site_dict(tmp_path, **kw))) == []
    assert (tmp_path / "launch").is_dir()                         # made by a file transfer
    a_file = tmp_path / "a_file"
    a_file.write_text("")
    no_exec = tmp_path / "no_exec_python"
    no_exec.write_text("")
    assert shim.preflight(load(site_dict(tmp_path, python=str(tmp_path / "no_python"),
                                         launch_root=str(a_file / "launch"), **kw))) == [
        f"the site's python {tmp_path / 'no_python'} is not executable",
        f"the launch's folders cannot be made under {a_file / 'launch'}"]
    assert shim.preflight(load(site_dict(tmp_path, python=str(no_exec), **kw))) == [
        f"the site's python {no_exec} is not executable"]
    linked = _executable(tmp_path / "bin" / "python3", f"#!/bin/sh\nexec {os.sys.executable} \"$@\"\n")
    os.symlink(linked, tmp_path / "bin" / "python")               # a link: its target's mode
    assert shim.preflight(load(site_dict(tmp_path, python=str(tmp_path / "bin" / "python"), **kw))) == []
    empty = tmp_path / "empty"
    empty.mkdir()
    no_copy = shim.preflight(load(site_dict(tmp_path, mirror=[{"local": str(REPO), "remote": str(empty),
                                                               "mode": "verify"}], **kw)))
    assert len(no_copy) == 1 and no_copy[0].startswith("the site has no copy of this harness")
    lines = tmp_path / "squeue.txt"
    lines.write_text("11|RUNNING|gres/gpu:1|1\n")
    monkeypatch.setenv("FAKE_SQUEUE_LINES", str(lines))
    site = load(site_dict(tmp_path, gpu_cap={"user": "someone", "max_gpus": 2, "lock": str(tmp_path / "cap.lock")},
                          **kw))
    plan = _plan(site, tmp_path)
    os.close(shim.prepare(site, plan))
    assert all(os.path.isdir(d) for d in shim.launch_dirs(plan))  # made by a file transfer
    link_cmd = site.link_command(plan.host_argv, "mapnav-sim-x", {}, checks=shim.job_checks(site, plan))
    login = [c.split(f" {FAKE_HOST} ", 1)[1] for c in calls(fakes) if c.startswith("ssh ")] + [link_cmd[-1]]
    assert len(login) > 4 and all(x.startswith(shim.LOGIN_NODE_COMMANDS) for x in login), login
    assert any(x.startswith("squeue -u someone") for x in login) and link_cmd[-1].startswith("exec srun ")
    assert "test -x" in link_cmd[-1].split(" --unbuffered ", 1)[1]            # inside the job's step
    site_file = tmp_path / "site.json"                             # the job's own check refuses: 78, said why
    site_file.write_text(json.dumps(site_dict(tmp_path, python=str(tmp_path / "no_python"), **kw)))
    monkeypatch.setenv("PYTHONPATH", EVAL_SRC)
    capsys.readouterr()
    assert shim.main(["--site", str(site_file), "--", "-u", "-m", "mapnav_eval.sim.server", "--socket",
                      str(tmp_path / "s.sock"), "--ready-file", str(tmp_path / "s.sock.ready")]) == 78
    assert f"refused: the site's python {tmp_path / 'no_python'} is not executable" in capsys.readouterr().out
    login = [c.split(f" {FAKE_HOST} ", 1)[1] for c in calls(fakes) if c.startswith("ssh ")]
    assert all(x.startswith(shim.LOGIN_NODE_COMMANDS) for x in login), login


@pytest.mark.parametrize("listing, refused", [
    ("{mode}         16,696 2026/11/02 01:19:00 {name}\n", False),        # the control: rsync's listing, whole
    ("{mode}         16,696 2026/11/02 01:19:00 {name}\r\n", True),      # a line ending in "\r"
    ("{mode}         16,696 2026/11/02 01:1", True),                      # a torn line
    ("", True)],                                                           # an empty listing
    ids=["whole", "line ending in CR", "torn line", "empty listing"])
def test_an_ssh_srun_preflight_reads_rsyncs_listing_split_at_newline_alone_and_fails_closed(tmp_path, monkeypatch,
                                                                                           listing, refused):
    """transfer_preflight reads rsync's listing of the site's python and of its copy of this harness's host split at
    "\n" and nowhere else (MAINTAINING 3.18; rsync ends each line so and shows a "\r" in a name as \\#015): a line
    ending in "\r", a torn line and an empty listing each refuse both, as a missing file; the same listing whole
    passes. The listing is handed to it as rsync's stdout, as subprocess gives it."""
    site = load(site_dict(tmp_path, transport="ssh+srun", fakes=write_fakes(tmp_path / "fakes")))
    remote = site.remote_path(EVAL_SRC)[0]
    real = subprocess.run

    def run(cmd, *args, **kwargs):
        if "--list-only" not in cmd:                                       # the launch root's transfer, as it is
            return real(cmd, *args, **kwargs)
        text = listing.format(mode="-rwxr-xr-x", name=posixpath.basename(cmd[-1]))
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    monkeypatch.setattr(shim.subprocess, "run", run)
    assert shim.transfer_preflight(site, remote) == ([f"the site's python {site.python} is not executable",
                                                      f"the site has no copy of this harness ({remote}/{shim.HOST_FILE})"]
                                                     if refused else [])
