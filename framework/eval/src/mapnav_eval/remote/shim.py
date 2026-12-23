"""The shim: on this machine, the simulator server's stand-in when the server runs on a remote site.

    launch_server(args, site=FILE)
      -> <this Python> -m mapnav_eval.remote.shim --site FILE -- -u -m mapnav_eval.sim.server --socket S ...
           the link: [ssh <login> [srun ...]] <site python> -I -B -u -c <host>     (one byte stream, ``link``)
             -> the host on the site (``remote.host``) -> python -m mapnav_eval.sim.server there

What it does:
- It moves the server's command line and environment to the site (``plan.Plan``), checks the site's GPU cap, makes
  the launch's folders on the site and copies there the inputs the site has no copy of (``prepare``).
- It starts the host over the link and sends it the spec (the tokens travel only there).
- Once the server there is ready, it serves the socket S here and writes the ready file. To
  ``mapnav_eval.sim.client`` this process IS the server: it lives as long as the server and exits with its status.
- It copies the server's run and eval folders back here (every ``SYNC_S``, and once more before it exits, within
  ``FINAL_SYNC_TIMEOUT_S`` for all of them); nothing here is deleted, the harness's own server logs are never
  overwritten, no link, device or special file of the site is copied, and a crash line the client wrote into a run's
  sim_log.jsonl survives the copy.
- The one reply it changes is ``reset``'s ``run_dir``, moved to this machine's run folder (``Plan.run_dir_reply``),
  which it makes at once so the client can write its crash line there.
- As soon as the site reports the server's exit it records the status (``sim.launch.EXIT_SUFFIX``) and stops serving
  the socket, so the harness knows the server is gone while this process still copies its folders back.
- It pings the host every ``link.HEARTBEAT_S``; the host ends the server when the link closes or stays silent, and
  when this process dies its link process gets SIGTERM (PR_SET_PDEATHSIG), so the site sees the link close. It ends
  the link itself when the site stays silent for the site's ``heartbeat_timeout_s`` once the job runs, when the link
  carries something that is not a frame, and when its own caller (the process that launched it) is gone.
- No process it starts (ssh, srun, rsync, bash, a local host) gets the tokens in its environment.

Exit status: the server's; 78 when the shim, the host or the server refuses the launch (``SimRefused``, class C); 75
when the site's GPU cap or GPU lock is taken, or srun found no resources within its ``--immediate`` (nothing started);
255 when the link ended without the server's status (whatever the link's own status: ssh's, srun's).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import fcntl
import json
import os
import posixpath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from ..sim import rpc
from ..sim.tokens import environ_with_tokens
from ..sim.client import CRASH_OP
from ..sim.launch import EVAL_SRC, EXIT_SUFFIX, SERVER_LOG_GLOB, STOP_TERM_WAIT_S
from . import link
from .link import (CLOSE, DATA, EXIT, EXIT_LINK_LOST, EXIT_NO_CAPACITY, EXIT_REFUSED, INFO, LOG, OPEN, PING, PONG,
                   READY, SHUTDOWN, SPEC)
from .plan import HOST_FILE, SERVER_MODULE, Plan, Refused, child_environment
from .site import Site, SiteError, gpu_count, load as load_site

MODULE = f"{link.PACKAGE}.remote.shim"
# The original design's timings (the original remote-sim design), kept: copy-back every minute and at most 90 s for
# the last one, all folders together (ServerHandle.stop waits 180 s for the shim), 2 min for the login node's answer,
# 5 min to copy inputs, 25 s from SHUTDOWN to closing the link, 10 min for another launch of this machine to finish
# counting the cap.
SYNC_S = 60.0
FINAL_SYNC_TIMEOUT_S = 90.0
PREPARE_TIMEOUT_S = 120.0
PREFLIGHT_MARK = "mapnav preflight: "   # the preflight's own lines on the login node's stdout (a login banner is not one)
STAGE_TIMEOUT_S = 300.0
STOP_WAIT_S = 25.0
# srun's line when its --immediate passes with no allocation (exit 1), on Slurm 25.05.6 and 26.05.2 (measured on the
# real sites: remote/README.md, "Measured on the real sites")
SRUN_BUSY = "srun: error: Unable to allocate resources: Requested nodes are busy"
CAP_LOCK_WAIT_S = 600.0           # the longest wait for the cap lock (another launch holds it until its job runs)
# What a launch keeps of its caller's ready timeout for the start once it has the cap lock: the slowest start through
# a site measured, 125.6 s (login1, a cold texture cache; README.md, "Measured on the real sites"), and a margin, or the
# longer start a stage's manifest allows (its start allowance, the caller's ``start_allowance_s``: ``start_reserve``).
# With the runner's 300 s the cap wait is 150 s, for a stage with an allowance too (``site_ready_timeout``): a busy cap
# ends as no capacity (75), never as a start-up timeout.
START_RESERVE_S = 150.0
WATCH_S = 1.0                     # how often it looks for its caller's death and for the site's silence
# A signal (the caller's stop timing out) leaves the shim the caller's grace before SIGKILL, STOP_TERM_WAIT_S: the
# link's end and the final copy-back share it, less this margin for the shim's own exit.
SIGNAL_MARGIN_S = 3.0
MAX_RPC_HEADER = 64 << 20         # an rpc header longer than this means a stream the shim cannot parse
LINK_BYTES = "link bytes sent {sent}, received {received}"     # the shim's count, in its last log line
LINK_READ_LIMIT = 4 * link.MAX_DATA
# rsync -a copies a site's symbolic links, devices and special files as they are: a link could make this machine
# write outside the run folder (the crash line, the client), a FIFO could block a reader. None of them is copied back.
REPLACED_SUFFIX = ".copy-back-replaced"   # beside the run folder: the files a copy-back replaced there, read and removed
TEMP_SUFFIX = ".copy-back-tmp"            # beside each output folder: rsync's partial files, removed after each copy-back
COPY_BACK_SAFETY = ("--no-links", "--no-devices", "--no-specials")


SIGNAL_NAMES = ("SIGTERM", "SIGINT", "SIGHUP")    # what on_signal is called with for a signal (run() sets the handlers)


def say(text: str) -> None:
    sys.stdout.write(f"[{MODULE} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {text}\n")
    sys.stdout.flush()


def one_line(text: str, limit: int = 300) -> str:
    """The last non-empty line of a command's output (a refusal is one line; the whole output goes to the log)."""
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return (lines[-1] if lines else "no output")[-limit:]


def link_bytes(log_text: str) -> Optional[Dict[str, int]]:
    """The bytes over the link (``{sent, received}``) from a server log the shim wrote (``LINK_BYTES``); None in a
    log without it (a server on this machine)."""
    m = re.search(re.escape(LINK_BYTES).replace(r"\{sent\}", r"(\d+)").replace(r"\{received\}", r"(\d+)"),
                  log_text)
    return {"sent": int(m.group(1)), "received": int(m.group(2))} if m else None


def command(site_file, ready_timeout_s: Optional[float] = None,
            start_allowance_s: Optional[float] = None) -> List[str]:
    """How ``launch_server`` starts the shim for a site file: the caller's Python, this harness (``launch_server``
    puts it first on PYTHONPATH and runs the shim in its folder), the caller's ready timeout and the stage's start
    allowance (``cap_wait``); the server's Python arguments follow."""
    timeout = [] if ready_timeout_s is None else ["--ready-timeout", f"{ready_timeout_s:g}"]
    allowance = [] if start_allowance_s is None else ["--start-allowance", f"{start_allowance_s:g}"]
    return [sys.executable, "-m", MODULE, "--site", str(site_file), *timeout, *allowance, "--"]


def start_reserve(start_allowance_s: Optional[float] = None) -> float:
    """What a launch keeps of its caller's ready timeout for the start: START_RESERVE_S, or the longer start the
    stage's manifest allows its server (``start_allowance_s``)."""
    return max(START_RESERVE_S, start_allowance_s or 0.0)


def site_ready_timeout(ready_timeout_s: float, start_allowance_s: Optional[float] = None) -> float:
    """A caller's ready timeout through a site for a stage that allows its server ``start_allowance_s`` to become
    ready: the cap wait that ``ready_timeout_s`` leaves every stage (less START_RESERVE_S), then the stage's start
    (``start_reserve``). Without an allowance it is ``ready_timeout_s``."""
    return ready_timeout_s - START_RESERVE_S + start_reserve(start_allowance_s)


def cap_wait(ready_timeout_s: Optional[float], start_allowance_s: Optional[float] = None) -> float:
    """How long a launch waits for the cap lock: within its caller's ready timeout, less what the start that follows
    needs (``start_reserve``), at most CAP_LOCK_WAIT_S."""
    if ready_timeout_s is None:
        return CAP_LOCK_WAIT_S
    return max(0.0, min(CAP_LOCK_WAIT_S, ready_timeout_s - start_reserve(start_allowance_s)))


class NoCapacity(Exception):
    """The site's GPU cap would be exceeded, or the count cannot be read: exit status 75, nothing submitted."""


# ----- before the job: the cap, the folders, the copies -------------------------------------------------------------


def gpus_in(squeue_lines: List[str]) -> int:
    """GPUs held or asked for by the jobs of ``squeue -o '%i|%T|%b|%D'``: the GPUs of each job's gres per node, times
    its nodes (a gres naming a GPU without a count is one; "N/A", no gres, is none). A line it cannot read makes the
    count uncertain: ValueError. squeue's ``%b`` shows the GPUs asked for per node (``--gres``, ``--gpus-per-node``);
    a job that asks for them per job or per task (``--gpus``, ``--gpus-per-task``) is not seen, which is why a site's
    own request may not ask that way (``site.load``)."""
    total = 0
    for line in squeue_lines:
        parts = line.strip().split("|")
        if len(parts) != 4 or not parts[0].strip():
            raise ValueError(f"squeue line {line.strip()!r} is not 'job|state|gres|nodes'")
        per_node = gpu_count(parts[2])                # the one rule for a gres list (site.gpu_count)
        try:
            nodes = int(parts[3])
        except ValueError:
            raise ValueError(f"squeue line {line.strip()!r}: nodes {parts[3]!r} is not a number") from None
        total += per_node * max(nodes, 1)
    return total


def take_cap_lock(path: str, wait_s: float = CAP_LOCK_WAIT_S) -> int:
    """An exclusive lock on this machine: one launch at a time counts the site's GPUs and asks for its job."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise Refused(f"the site's gpu_cap lock {path} cannot be opened on this machine: {exc}") from None
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() > deadline:
                os.close(fd)
                raise NoCapacity(f"another launch held {path} for {wait_s:g} s")
            time.sleep(1.0)


class CommandFailed(RuntimeError):
    """A command of the launch exited non-zero (``returncode``; ``output``: its last words)."""

    def __init__(self, what: str, returncode: int, output: str):
        super().__init__(f"{what} failed (exit {returncode}): {one_line(output)}")
        self.returncode, self.output = returncode, output


def _run(cmd: List[str], timeout: float, what: str) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=child_environment(os.environ))
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{what} timed out after {timeout:g} s") from None
    if r.returncode != 0:
        output = (r.stderr or r.stdout or "").strip()
        for line in output.splitlines()[-40:]:
            say(f"  {what}: {line}")
        raise CommandFailed(what, r.returncode, output)
    return r.stdout


def login_checks(site: Site, host_src: str, dirs: List[str]) -> List[Tuple[str, str]]:
    """The site's configuration as its login node sees it, by file tests only (no compute): (the test, what is wrong
    when it fails). The site's python runs, its copy of this harness (``host_src``) is there, ``dirs`` can be made."""
    host = host_src + "/" + HOST_FILE
    return [(f"test -x {shlex.quote(site.python)}", f"the site's python {site.python} is not executable"),
            (f"test -f {shlex.quote(host)}", f"the site has no copy of this harness ({host})"),
            ("mkdir -p " + " ".join(shlex.quote(d) for d in dirs) + " && test -w " + shlex.quote(dirs[0]),
             f"the launch's folders cannot be made under {site.launch_root}")]


def launch_dirs(plan: Plan) -> List[str]:
    """The launch's folders on the site: its inputs' and its outputs' (all under ``plan.launch_dir``)."""
    return [plan.launch_dir + "/inputs"] + [r for _, r in plan.outputs.values()]


def site_checks(site: Site, plan: Plan) -> str:
    """The login node's part of a launch that is the site's configuration (``login_checks``), each exiting
    ``EXIT_REFUSED`` (ssh's own failures are 255); the host checks the copies' bytes once it runs. Transport ssh+srun:
    none (``job_checks``)."""
    return " && ".join(f"{{ {test} || {{ echo {shlex.quote(why)} >&2; exit {EXIT_REFUSED}; }}; }}"
                       for test, why in login_checks(site, plan.host_src, launch_dirs(plan)))


# On a Slurm site (ssh+srun) the login node runs nothing but srun, squeue, scancel and file transfers (the lab's rule:
# "wrap every command in srun ... or an sbatch script"): the file tests run inside the job's step (``job_checks``), the
# launch's folders are made by a file transfer (``make_folders``), and the preflight is file transfers alone
# (``transfer_preflight``). LOGIN_NODE_COMMANDS: what a command line the shim sends to its login node may start with.
LOGIN_NODE_COMMANDS = ("exec srun ", "squeue ", "scancel ", "rsync --server ")
# rsync's options that make folders without touching an existing folder's mode, times, owner or group
NO_ATTRIBUTES = ("--no-perms", "--omit-dir-times", "--no-owner", "--no-group")


def job_checks(site: Site, plan: Plan) -> str:
    """ssh+srun: ``login_checks`` inside the job's step, on its compute node (``Site.link_command``): each refuses with
    ``EXIT_REFUSED`` and its reason on stderr (the link's stdout carries frames only), as the host's own refusal."""
    return " && ".join(f"{{ {test} || {{ echo {shlex.quote('refused: ' + why)} >&2; exit {EXIT_REFUSED}; }}; }}"
                       for test, why in login_checks(site, plan.host_src, launch_dirs(plan)))


def make_folders(site: Site, plan: Plan) -> None:
    """ssh+srun: the launch's folders made on the site by a file transfer: an empty tree of them, copied into the
    launch root as the launch's own new folder (an existing folder's attributes are never changed)."""
    dirs = launch_dirs(plan)
    if any(not (d + "/").startswith(plan.launch_dir + "/") for d in dirs):
        raise Refused(f"a launch folder is not under {plan.launch_dir}: " + ", ".join(dirs))
    with tempfile.TemporaryDirectory(prefix="launch_tree.") as tree:
        top = os.path.join(tree, os.path.basename(plan.launch_dir))
        for d in dirs:
            os.makedirs(os.path.join(top, d[len(plan.launch_dir) + 1:]), exist_ok=True)
        _run(site.rsync(*NO_ATTRIBUTES, top, site.at(site.launch_root + "/")), PREPARE_TIMEOUT_S,
             "making the launch's folders on the site (a file transfer)")


def transfer_preflight(site: Site, host_src: str) -> List[str]:
    """ssh+srun: ``preflight``'s checks by file transfers alone: the launch root made if missing (an empty folder
    copied in its place), then rsync's listing (``-L``: a link as its target) of the site's python and its copy of
    this harness's host: the python listed with a mode that executes, the host listed."""
    out, folders, root = [], [], site.launch_root.rstrip("/") or "/"
    with tempfile.TemporaryDirectory(prefix="launch_root.") as tree:
        top = os.path.join(tree, posixpath.basename(root) or "launch")
        os.mkdir(top)
        try:
            r = subprocess.run(site.rsync(*NO_ATTRIBUTES, top, site.at(posixpath.dirname(root) + "/")),
                               capture_output=True, text=True, timeout=PREPARE_TIMEOUT_S, stdin=subprocess.DEVNULL,
                               env=child_environment(os.environ))
        except (subprocess.TimeoutExpired, OSError) as exc:
            return [f"site {site.name}: its login node (a file transfer): {exc}"]
        if r.returncode == 255:
            return [f"site {site.name}: its login node: exit 255: {one_line(r.stderr or r.stdout)}"]
        if r.returncode != 0:
            folders.append(f"the launch's folders cannot be made under {site.launch_root}")
    host = host_src + "/" + HOST_FILE
    for path, executes, why in ((site.python, True, f"the site's python {site.python} is not executable"),
                                (host, False, f"the site has no copy of this harness ({host})")):
        try:                                    # one source each: rsync takes a second as the destination
            r = subprocess.run(site.rsync("-L", "--list-only", site.at(path)), capture_output=True, text=True,
                               timeout=PREPARE_TIMEOUT_S, stdin=subprocess.DEVNULL, env=child_environment(os.environ))
        except (subprocess.TimeoutExpired, OSError) as exc:
            return [f"site {site.name}: its login node (a file transfer): {exc}"]
        if r.returncode == 255:
            return [f"site {site.name}: its login node: exit 255: {one_line(r.stderr or r.stdout)}"]
        # rsync ends each line of its listing with "\n" alone, and shows a "\r" or "\n" in a name as \#015 or \#012
        modes = [x.split(None, 4) for x in r.stdout.split("\n")]
        mode = next((m[0] for m in modes if len(m) == 5 and m[4] == posixpath.basename(path)), "")
        if not (mode.startswith("-") and (not executes or "x" in mode[1:])):
            out.append(why)
    return out + folders                        # login_checks' order: the python, the copy, the folders


def preflight(site: Site) -> List[str]:
    """What a site's configuration gets wrong, before a run exists: this harness under a ``verify`` mirror, then the
    launch's file tests on the login node (``login_checks``, all of them; ``launch_root`` made if missing; on a Slurm
    site by file transfers alone: ``transfer_preflight``). The runner refuses a run on any of them (exit 2) before its
    folder is made; nothing is started. A login node that does not answer is one too."""
    remote, mode = site.remote_path(EVAL_SRC)
    if remote is None or mode != "verify":
        return [f"this harness ({EVAL_SRC}) is under no verify mirror of site {site.name}"]
    if site.transport == "ssh+srun":
        return transfer_preflight(site, remote)
    script = "; ".join(f"{{ {test} || echo {shlex.quote(PREFLIGHT_MARK + why)}; }} 2>/dev/null"
                       for test, why in login_checks(site, remote, [site.launch_root]))
    try:
        r = subprocess.run(site.shell(script), capture_output=True, text=True, timeout=PREPARE_TIMEOUT_S,
                           stdin=subprocess.DEVNULL, env=child_environment(os.environ))
    except subprocess.TimeoutExpired:
        return [f"site {site.name}: its login node did not answer within {PREPARE_TIMEOUT_S:g} s"]
    except OSError as exc:
        return [f"site {site.name}: its login node: {exc}"]
    if r.returncode != 0:
        return [f"site {site.name}: its login node: exit {r.returncode}: {one_line(r.stderr or r.stdout)}"]
    return [x[len(PREFLIGHT_MARK):] for x in r.stdout.splitlines() if x.startswith(PREFLIGHT_MARK)]


def prepare(site: Site, plan: Plan, cap_wait_s: float = CAP_LOCK_WAIT_S) -> Optional[int]:
    """Make the launch's folders on the site, check its GPU cap, copy the inputs it has no copy of. Returns the cap
    lock (released once the job runs) or None. On a Slurm site (ssh+srun) its login node runs squeue alone (the cap);
    the folders are made by a file transfer after it (``make_folders``) and the file tests run in the job."""
    slurm = site.transport == "ssh+srun"
    script = "" if slurm else site_checks(site, plan)
    cap, lock = site.gpu_cap, None
    if cap and site.gpus_per_job:
        lock = take_cap_lock(cap["lock"], cap_wait_s)
        count = f"squeue -u {shlex.quote(cap['user'])} -h -o '%i|%T|%b|%D'"
        script = f"{script} && {count}" if script else count
    try:
        out = _run(site.shell(script), PREPARE_TIMEOUT_S, "the site's login node") if script else ""
        if slurm:
            make_folders(site, plan)
    except (RuntimeError, OSError) as exc:
        if lock is not None:
            os.close(lock)
        if isinstance(exc, CommandFailed) and exc.returncode == EXIT_REFUSED:
            raise Refused(f"on the site's login node: {one_line(exc.output)}") from None
        if lock is not None:
            raise NoCapacity(f"{exc}; the GPU count is unknown, so no job is asked for") from None
        raise
    if lock is not None:
        lines = [x for x in out.splitlines() if x.strip()]
        try:
            used = gpus_in(lines)
        except ValueError as exc:
            os.close(lock)
            raise NoCapacity(f"the GPU count is uncertain ({exc}), so no job is asked for") from None
        say(f"{site.name}: {used} GPU(s) held or pending by {cap['user']} in {len(lines)} job(s); "
            f"cap {cap['max_gpus']}")
        if used + site.gpus_per_job > cap["max_gpus"]:
            os.close(lock)
            raise NoCapacity(f"{used} GPU(s) of {cap['user']}'s cap of {cap['max_gpus']} are held or pending")
    if plan.stage:
        with tempfile.NamedTemporaryFile("w", suffix=".list", delete=False) as f:
            f.write("".join(p.lstrip("/") + "\n" for p in plan.stage))
        try:
            _run(site.rsync("-r", "-L", f"--files-from={f.name}", "/", site.at(plan.launch_dir + "/inputs/")),
                 STAGE_TIMEOUT_S, "copying the inputs to the site")
        except RuntimeError:
            if lock is not None:
                os.close(lock)
            raise
        finally:
            os.unlink(f.name)
        say(f"copied {len(plan.stage)} input(s) to {site.name}: " + ", ".join(plan.stage))
    return lock


def write_new(path: str, text: str) -> None:
    """Write ``text`` to ``path`` as a new file of this user only, never through a link (a stale or planted entry in
    /tmp is removed, not followed), then the caller renames it into place."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def _crash_line(line: str) -> bool:
    return json.dumps(CRASH_OP) in line


def crash_lines(runs_root: str) -> Dict[str, List[str]]:
    """{sim_log.jsonl path: its crash lines (``sim.client.CRASH_OP``)} under this machine's run folder: lines the client
    writes here when it loses the server, which the site's copy of the file does not have. A link is never read."""
    out = {}
    for dirpath, _, files in os.walk(runs_root):
        if "sim_log.jsonl" in files:
            path = os.path.join(dirpath, "sim_log.jsonl")
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd) as f:
                    lines = [x for x in f if _crash_line(x)]
            except OSError:
                continue
            if lines:
                out[path] = lines
    return out


def replaced_crash_lines(local: str) -> Dict[str, List[str]]:
    """The crash lines of the files a copy-back of ``local`` replaced (kept aside in ``local + REPLACED_SUFFIX``),
    keyed by their path in ``local``; the folder is removed. A line the client wrote while rsync ran went into the file
    rsync then renamed its copy over: it is in that replaced file."""
    aside = local + REPLACED_SUFFIX
    if not os.path.isdir(aside) or os.path.islink(aside):
        return {}
    out = {local + path[len(aside):]: lines for path, lines in crash_lines(aside).items()}
    shutil.rmtree(aside, ignore_errors=True)
    return out


def restore_crash_lines(kept: Dict[str, List[str]]) -> None:
    """Append the kept crash lines the copy-back replaced, in place: never through a link."""
    for path, lines in kept.items():
        try:
            fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            with os.fdopen(fd, "r+") as f:
                have = set(f)
                missing = [x for x in lines if x not in have]
                if missing:
                    f.writelines(x if x.endswith("\n") else x + "\n" for x in missing)
        except OSError as exc:
            say(f"could not keep the client's crash line in {path}: {exc}")


# ----- the rpc stream, parsed as far as message boundaries ----------------------------------------------------------
class RpcStream:
    """One direction of the harness's rpc stream on one channel (``sim.rpc``: ``LENGTH``, the JSON header, then
    ``blob_bytes(header)`` bytes of blobs). ``on_header`` sees every header and may return a replacement (written with
    ``rpc.header_bytes``); blob bytes pass untouched. A stream it cannot parse passes on unchanged."""

    def __init__(self, on_header, label: str):
        self.on_header, self.label = on_header, label
        self.held = bytearray()          # bytes taken but not yet passed on: a length, a partial header
        self.need = rpc.LENGTH.size
        self.header_len: Optional[int] = None
        self.passthru = 0
        self.broken = False

    def feed(self, data: bytes) -> bytes:
        if self.broken:
            return data
        out, i = bytearray(), 0
        try:
            while i < len(data):
                if self.passthru:
                    k = min(self.passthru, len(data) - i)
                    out += data[i:i + k]
                    i += k
                    self.passthru -= k
                    continue
                k = min(self.need, len(data) - i)
                self.held += data[i:i + k]
                i += k
                self.need -= k
                if self.need:
                    break
                if self.header_len is None:
                    (self.header_len,) = rpc.LENGTH.unpack(self.held)
                    if not 0 < self.header_len <= MAX_RPC_HEADER:
                        raise ValueError(f"header length {self.header_len}")
                    self.need = self.header_len
                    continue
                head = json.loads(bytes(self.held[rpc.LENGTH.size:]))
                new = self.on_header(head)
                out += self.held if new is None else rpc.header_bytes(new)
                self.passthru = rpc.blob_bytes(head)
                self.held, self.need, self.header_len = bytearray(), rpc.LENGTH.size, None
        except Exception as exc:  # noqa: BLE001 - never break the stream: stop parsing it
            self.broken = True
            say(f"rpc parsing stopped on channel {self.label} ({type(exc).__name__}: {exc}); bytes pass unchanged")
            out += self.held + data[i:]
            self.held = bytearray()
        return bytes(out)


class Channel:
    """One client connection to the simulator, carried on the link. Replies go out through a queue of their own, so a
    client that stops reading never stops the link (nor, with it, the heartbeat)."""

    def __init__(self, cid: int, writer: asyncio.StreamWriter, reset_reply):
        self.cid, self.writer, self.reset_reply = cid, writer, reset_reply
        self.methods = collections.deque()
        self.requests = RpcStream(self.on_request, f"{cid} requests")
        self.replies = RpcStream(self.on_reply, f"{cid} replies")
        self.queue: asyncio.Queue = asyncio.Queue()
        self.task = asyncio.ensure_future(self.write_out())

    def on_request(self, head: dict):
        self.methods.append((head.get("body") or {}).get("method"))
        return None

    def on_reply(self, head: dict):
        method = self.methods.popleft() if self.methods else None
        if method != "reset":
            return None
        new = self.reset_reply(head)
        if new is not None:
            moved = new["body"]["result"]["run_dir"]
            if moved:
                try:                                    # the client's crash line needs it before the first copy-back
                    os.makedirs(moved, exist_ok=True)
                except OSError as exc:
                    say(f"reset: could not make the run folder {moved}: {exc}")
                say(f"reset: run_dir {head['body']['result']['run_dir']} is {moved} here")
            else:
                say(f"reset: run_dir {head['body']['result']['run_dir']!r} is not in the launch's run folder: the "
                    "client gets none")
        return new

    def deliver(self, data: bytes) -> None:
        self.queue.put_nowait(self.replies.feed(data))

    async def write_out(self) -> None:
        broken = False
        while True:
            data = await self.queue.get()
            if data is None:
                break
            if broken:
                continue
            try:
                self.writer.write(data)
                await self.writer.drain()
            except (ConnectionError, OSError):
                broken = True                           # the client left; its CLOSE follows
        try:
            self.writer.close()
        except (ConnectionError, OSError):
            pass

    def close(self) -> None:
        """Close once every reply already received has been written."""
        self.queue.put_nowait(None)


# ----- the link -----------------------------------------------------------------------------------------------------
class Shim:
    def __init__(self, site: Site, plan: Plan, cap_lock: Optional[int], link_cmd: List[str],
                 parent: Optional[int] = None):
        self.site, self.plan, self.cap_lock, self.link_cmd = site, plan, cap_lock, link_cmd
        self.proc = None
        self.tx: Optional[link.Sender] = None
        self.server = None
        self.channels: Dict[int, Channel] = {}
        self.next_cid = 1
        self.exit: Optional[dict] = None
        self.job: dict = {}
        self.inputs_check: dict = {}       # the host's check of the site's copies: count and mismatches (INFO)
        self.rtts: List[float] = []
        self.t_running: Optional[float] = None
        self.last_rx = time.monotonic()
        self.stopping: Optional[str] = None
        self.received = 0
        self.sync_lock = asyncio.Lock()
        self.final: Optional[asyncio.Future] = None
        self.parent = os.getppid() if parent is None else parent     # the caller, as it was before prepare()
        self.signal_deadline: Optional[float] = None   # once signalled: when the caller's SIGKILL may come
        self.srun_busy = False                         # the link's stderr had SRUN_BUSY
        self.exit_file = (plan.local_socket + EXIT_SUFFIX) if plan.local_socket else None

    def release_cap_lock(self) -> None:
        if self.cap_lock is not None:
            os.close(self.cap_lock)
            self.cap_lock = None

    def record_exit(self, code: int) -> None:
        """The server's exit status, for the harness (``sim.client.exit_record``), as soon as it is known."""
        if not self.exit_file or os.path.exists(self.exit_file):
            return
        tmp = self.exit_file + ".tmp"
        try:
            write_new(tmp, json.dumps({"status": int(code), "site": self.site.name, "launch_id": self.plan.launch_id}))
            os.replace(tmp, self.exit_file)
        except OSError as exc:
            say(f"could not record the server's exit status in {self.exit_file}: {exc}")

    def record_copy_back(self, how: str) -> None:
        """How the final copy-back went, added to the exit record (``sim.client.exit_info``), so the run's report says
        when the folders here are partial ("complete", "INCOMPLETE", "INCOMPLETE (stopped by ...)")."""
        if not self.exit_file:
            return
        try:
            with open(self.exit_file) as f:
                record = json.load(f)
            record["copy_back"] = {"complete": how == "complete", "detail": how}
            write_new(self.exit_file + ".tmp", json.dumps(record))
            os.replace(self.exit_file + ".tmp", self.exit_file)
        except (OSError, ValueError) as exc:
            say(f"could not record the final copy-back in {self.exit_file}: {exc}")

    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        for name in SIGNAL_NAMES:
            loop.add_signal_handler(getattr(signal, name), self.on_signal, name)
        say("link: " + shlex.join(self.link_cmd))
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.link_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                preexec_fn=link.die_with_parent, limit=LINK_READ_LIMIT, env=child_environment(os.environ))
        except OSError as exc:
            self.release_cap_lock()
            say(f"the link did not start: {type(exc).__name__}: {exc}")
            self.record_exit(EXIT_LINK_LOST)
            return EXIT_LINK_LOST
        self.tx = link.Sender(self.proc.stdin)
        await self.tx.send_json(SPEC, self.plan.spec())
        side = [asyncio.ensure_future(t) for t in (self.heartbeat(), self.periodic_sync(), self.watch())]
        errors = asyncio.ensure_future(self.pump_stderr())
        problem = await self.rx_loop()
        if problem is not None:
            say(f"corrupt link: {problem}; ending it (what it still carries follows)")
            await self.end_link(drain=True)
        link_rc = await self.proc.wait()
        for t in side:
            t.cancel()
        await errors                                # at its end already: the link's wait returns once its pipes close
        self.release_cap_lock()
        await self.close_local()
        rtt = (f"heartbeat round trip median {sorted(self.rtts)[len(self.rtts) // 2] * 1e3:.0f} ms, max "
               f"{max(self.rtts) * 1e3:.0f} ms over {len(self.rtts)}") if self.rtts else "no heartbeat answered"
        if self.exit is not None:
            code = int(self.exit["code"])
        elif problem is None and link_rc == EXIT_REFUSED:
            code = EXIT_REFUSED                     # the host's command refused the site's copy (plan.host_command)
        elif self.srun_busy and not self.job:
            say(f"srun found no resources within its --immediate: no capacity ({EXIT_NO_CAPACITY}), no job ran")
            code = EXIT_NO_CAPACITY
        else:
            code = EXIT_LINK_LOST
        self.record_exit(code)
        self.final = asyncio.ensure_future(self.sync("final", self.final_budget()))
        try:
            synced = await self.final
            how = "complete" if synced else "INCOMPLETE"
        except asyncio.CancelledError:
            how = f"INCOMPLETE (stopped by {self.stopping})"
        self.record_copy_back(how)
        if self.exit_file and os.getppid() != self.parent:   # its one reader, the caller, is gone: nobody removes it
            try:
                os.unlink(self.exit_file)
            except FileNotFoundError:
                pass
        moved = LINK_BYTES.format(sent=self.tx.sent, received=self.received)
        if self.exit is not None:
            say(f"done: server exit {code}; link exit {link_rc}; {rtt}; {moved}; final copy-back {how}")
        else:
            say(f"the link ended without the server's exit status (link exit {link_rc}); {rtt}; {moved}; final "
                f"copy-back {how}")
        return code

    async def pump_stderr(self) -> None:
        """The link's stderr (ssh's, srun's, the host's before its log goes over the link) into the log, as it comes;
        srun's SRUN_BUSY is noted."""
        while True:
            try:
                line = await self.proc.stderr.readline()
            except ValueError:                      # a line longer than the stream's limit: in pieces
                line = await self.proc.stderr.read(LINK_READ_LIMIT)
            if not line:
                return
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
            if SRUN_BUSY.encode() in line:
                self.srun_busy = True

    async def rx_loop(self) -> Optional[str]:
        """Frames until the link's clean end (None), or what was wrong with it: something that is not a frame, a frame
        it cannot read, a socket it cannot serve."""
        while True:
            try:
                fr = await link.read_frame(self.proc.stdout)
            except link.LinkError as exc:
                return str(exc)
            if fr is None:
                return None
            kind, cid, payload = fr
            self.last_rx = time.monotonic()
            self.received += link.HEADER.size + len(payload)
            try:
                await self.on_frame(kind, cid, payload)
            except Exception as exc:  # noqa: BLE001 - a malformed frame ends the link, never the shim
                return f"{link.KIND_NAMES[kind]} frame: {type(exc).__name__}: {exc}"

    @staticmethod
    def _object(payload: bytes) -> dict:
        obj = json.loads(payload)
        if not isinstance(obj, dict):
            raise ValueError(f"payload {payload[:80]!r} is not a JSON object")
        return obj

    async def on_frame(self, kind: int, cid: int, payload: bytes) -> None:
        if kind == DATA:
            ch = self.channels.get(cid)
            if ch is not None:
                ch.deliver(payload)
        elif kind == CLOSE:
            ch = self.channels.pop(cid, None)
            if ch is not None:
                ch.close()
        elif kind == LOG:
            sys.stdout.buffer.write(payload)
            sys.stdout.flush()
        elif kind == INFO:
            info = self._object(payload)
            say(f"site {self.site.name}: " + json.dumps(info, sort_keys=True))
            if "inputs_checked" in info:
                self.inputs_check = {"count": info.get("inputs_checked"), "mismatches": info.get("mismatches") or []}
            if "job" in info:
                self.job = info["job"] if isinstance(info["job"], dict) else {"job": info["job"]}
                self.t_running = time.monotonic()
                self.release_cap_lock()             # the job runs: the next launch may count it
                if isinstance(self.job.get("wall"), (int, float)):
                    say(f"the site's clock is {self.job['wall'] - time.time():+.1f} s from this machine's "
                        "(its log times differ by that much)")
        elif kind == READY:
            await self.serve_locally(self._object(payload))
        elif kind == PONG:
            try:
                sent = float(payload.decode())
            except ValueError:
                sent = None
            if sent is not None and self.t_running is not None and sent >= self.t_running:
                self.rtts.append(time.monotonic() - sent)   # a ping sent before the job ran waited for Slurm
        elif kind == EXIT:
            exit_info = self._object(payload)
            if isinstance(exit_info.get("code"), bool) or not isinstance(exit_info.get("code"), int):
                raise ValueError(f"exit code {exit_info.get('code')!r} is not a number")
            self.exit = exit_info
            say("server exit on the site: " + json.dumps(self.exit, sort_keys=True))
            self.record_exit(exit_info["code"])
            await self.close_local()                # the server is gone: its socket goes, as a local server's does

    async def end_link(self, drain: bool) -> None:
        """End the link from this side (the site then ends the server); the link's process is killed if it does not
        end. ``drain`` (nothing else reads the link any more): what the link still carries goes to the log as text (a
        login banner, a traceback)."""
        if self.proc.returncode is None:
            try:
                self.proc.terminate()
            except ProcessLookupError:
                pass

        async def to_log():
            while drain:
                chunk = await self.proc.stdout.read(1 << 16)
                if not chunk:
                    return
                sys.stdout.write(chunk.decode(errors="replace"))
                sys.stdout.flush()
        try:
            await asyncio.wait_for(asyncio.gather(to_log(), asyncio.shield(self.proc.wait())), STOP_WAIT_S)
        except asyncio.TimeoutError:
            say(f"the link's process did not end {STOP_WAIT_S:g} s after SIGTERM: SIGKILL")
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass

    async def serve_locally(self, ready: dict) -> None:
        path = self.plan.local_socket
        if os.path.lexists(path):
            os.unlink(path)
        self.server = await asyncio.start_unix_server(self.client_connected, path=path)
        os.chmod(path, 0o600)
        tmp = self.plan.local_ready + ".tmp"
        # the code the site's server runs: each code folder's digest (link.digest "code") that the host found its copy
        # to hold before it started the server, so the run's report can show which code ran on the site
        verified = {**self.inputs_check, "code": {v["path"]: v["sha256"] for v in self.plan.verify
                                                  if v.get("kind") == "code"}}
        write_new(tmp, json.dumps({"socket": path, "pid": os.getpid(), "site": self.site.name,
                                   "launch_id": self.plan.launch_id, "site_job": self.job,
                                   "inputs_verified": verified, "remote": ready}))
        os.replace(tmp, self.plan.local_ready)
        say(f"ready: {path} serves the server on {self.site.name} "
            f"(job {self.job.get('slurm_job_id')}, node {self.job.get('slurm_node') or self.job.get('host')})")

    async def client_connected(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        cid, self.next_cid = self.next_cid, self.next_cid + 1
        ch = self.channels[cid] = Channel(cid, writer, self.plan.run_dir_reply)
        await self.tx.send(OPEN, b"", cid)
        try:
            while True:
                data = await reader.read(link.MAX_DATA)
                if not data:
                    break
                await self.tx.send(DATA, ch.requests.feed(data), cid)
        except (ConnectionError, OSError):
            pass
        if self.channels.pop(cid, None) is not None:    # the client closed it: the site closes its side
            await self.tx.send(CLOSE, b"", cid)
        ch.close()

    async def heartbeat(self) -> None:
        while True:
            await self.tx.send(PING, repr(time.monotonic()).encode())
            await asyncio.sleep(link.HEARTBEAT_S)

    async def watch(self) -> None:
        """The caller's death and the site's silence: either ends the server."""
        while True:
            await asyncio.sleep(WATCH_S)
            if self.stopping is None and os.getppid() != self.parent:
                say("the process that launched this server is gone")
                self.on_signal("the caller's death")
            silent = time.monotonic() - self.last_rx
            if self.t_running is not None and self.exit is None and silent > self.site.heartbeat_timeout_s:
                say(f"no frame from the site for {silent:.0f} s (heartbeat_timeout_s "
                    f"{self.site.heartbeat_timeout_s:g}): ending the link")
                await self.end_link(drain=False)
                return

    async def periodic_sync(self) -> None:
        while True:
            await asyncio.sleep(SYNC_S)
            await self.sync("periodic", SYNC_S)

    def copy_back_command(self, key: str, local: str, remote: str) -> List[str]:
        """rsync of one output folder: no site link, device or special file; the harness's own server logs here, at the
        top of this folder and of every output folder inside it, never copied over."""
        excludes = [f"--exclude=/{SERVER_LOG_GLOB}"]
        for other, (_, other_remote) in self.plan.outputs.items():
            if other != key and other_remote.startswith(remote + "/"):
                excludes.append(f"--exclude=/{other_remote[len(remote) + 1:]}/{SERVER_LOG_GLOB}")
        aside = ["--backup", f"--backup-dir={local}{REPLACED_SUFFIX}"] if key == "runs_root" else []
        return self.site.rsync(*COPY_BACK_SAFETY, *aside, f"--temp-dir={local}{TEMP_SUFFIX}", *excludes,
                               self.site.at(remote + "/"), local + "/")

    async def sync(self, why: str, budget: float) -> bool:
        """Copy the site's run and eval folders back here, all of them within ``budget`` seconds. Nothing here is
        deleted; the harness's own server logs are never copied over; a crash line (``sim.client.CRASH_OP``) the client
        wrote here survives. No rule depends on file times: a site's clock may differ from this machine's by minutes."""
        ok = True
        deadline = time.monotonic() + budget
        async with self.sync_lock:
            for key, (local, remote) in self.plan.outputs.items():
                left = deadline - time.monotonic()
                if left <= 0:
                    say(f"{why} copy-back of {key}: no time left ({budget:g} s for all the folders)")
                    ok = False
                    continue
                os.makedirs(local, exist_ok=True)
                os.makedirs(local + TEMP_SUFFIX, exist_ok=True)     # rsync's partial files, never in the run folder
                kept = crash_lines(local) if key == "runs_root" else {}
                p = await asyncio.create_subprocess_exec(*self.copy_back_command(key, local, remote),
                                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                         env=child_environment(os.environ), start_new_session=True,
                                                         preexec_fn=link.die_with_parent)   # never outlives the shim
                try:
                    out, _ = await asyncio.wait_for(p.communicate(), left)
                except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
                    try:                                 # rsync and its children (its ssh): the pipes close with them
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(p.communicate(), 2.0)
                    except (asyncio.TimeoutError, ValueError, OSError):
                        await p.wait()
                    self.after_copy_back(key, local, kept)
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    say(f"{why} copy-back of {key} timed out ({budget:g} s for all the folders)")
                    ok = False
                    continue
                if p.returncode != 0:
                    text = out.decode(errors="replace")
                    for line in text.strip().splitlines()[-20:]:
                        say(f"  rsync: {line}")
                    say(f"{why} copy-back of {key} failed (rsync {p.returncode}): {one_line(text)}")
                    ok = False
                self.after_copy_back(key, local, kept)
        return ok

    @staticmethod
    def after_copy_back(key: str, local: str, kept: Dict[str, List[str]]) -> None:
        """After a copy-back of ``local``, done or cut short: rsync's partial files go (they are beside the folder,
        ``TEMP_SUFFIX``, so a killed rsync never leaves one in it); the crash lines read before it and those of the
        files it replaced (a line written while it ran) are appended where the site's copy lacks them."""
        shutil.rmtree(local + TEMP_SUFFIX, ignore_errors=True)
        if key != "runs_root":
            return
        for path, lines in replaced_crash_lines(local).items():
            kept.setdefault(path, []).extend(x for x in lines if x not in kept.get(path, []))
        restore_crash_lines(kept)

    def on_signal(self, name: str) -> None:
        if self.final is not None:                       # the final copy-back: a signal ends it now
            if not self.final.done():
                self.stopping = self.stopping or name
                say(f"{name}: stopping the final copy-back")
                self.final.cancel()
            return
        if self.stopping is None:
            self.stopping = name
            if name in SIGNAL_NAMES:
                self.signal_deadline = time.monotonic() + STOP_TERM_WAIT_S - SIGNAL_MARGIN_S
            say(f"{name}: asking the site to end the server")
            asyncio.ensure_future(self.stop_remote(name))

    def left(self) -> Optional[float]:
        """Seconds until the caller's SIGKILL may come, once a signal asked this process to end; else None."""
        return None if self.signal_deadline is None else max(0.0, self.signal_deadline - time.monotonic())

    def link_wait(self) -> float:
        """How long the link may take to end after SHUTDOWN: STOP_WAIT_S, or after a signal half the time left, so the
        final copy-back keeps the other half."""
        left = self.left()
        return STOP_WAIT_S if left is None else min(STOP_WAIT_S, left / 2)

    def final_budget(self) -> float:
        """The final copy-back's budget: FINAL_SYNC_TIMEOUT_S, or after a signal what is left of the caller's grace."""
        left = self.left()
        return FINAL_SYNC_TIMEOUT_S if left is None else min(FINAL_SYNC_TIMEOUT_S, max(1.0, left))

    async def stop_remote(self, why: str) -> None:
        if self.tx is None or self.proc is None:
            return
        await self.tx.send(SHUTDOWN, why.encode())
        wait = self.link_wait()
        try:
            await asyncio.wait_for(asyncio.shield(self.proc.wait()), wait)
        except asyncio.TimeoutError:
            say(f"the link is still open {wait:g} s after {why}: closing it (the site then ends the server)")
            if self.proc.returncode is None:
                try:
                    self.proc.terminate()
                except ProcessLookupError:              # it ended meanwhile; run() reads its exit
                    pass

    async def close_local(self) -> None:
        if self.server is not None:
            self.server.close()
            self.server = None
        for ch in list(self.channels.values()):
            ch.close()
        self.channels.clear()
        for f in (self.plan.local_socket, self.plan.local_ready):
            if f and os.path.lexists(f):
                try:
                    os.unlink(f)
                except OSError:
                    pass


def main(argv=None) -> int:
    from ..sim.server import configuration_parser
    ap = configuration_parser()(prog=f"python -m {MODULE}", description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True, help=f"a site file ({link.PACKAGE}.remote.site)")
    ap.add_argument("--ready-timeout", type=float, metavar="S",
                    help="the caller's ready timeout: the cap lock's wait stays within it (shim.cap_wait)")
    ap.add_argument("--start-allowance", type=float, metavar="S",
                    help="the start the stage's manifest allows its server: kept of the ready timeout for the start")
    ap.add_argument("python_args", nargs=argparse.REMAINDER, help=f"-- -u -m {SERVER_MODULE} ARGS...")
    a = ap.parse_args(argv)
    py_args = a.python_args[1:] if a.python_args[:1] == ["--"] else a.python_args
    parent = os.getppid()           # before prepare(): its cap wait, login and staging can outlast the caller
    lock = None
    try:
        site = load_site(a.site)
        plan = Plan(site, py_args, environ_with_tokens(os.environ))    # the tokens' pipe, read once (sim.tokens)
        link_cmd = site.link_command(plan.host_argv, f"mapnav-sim-{plan.launch_id[-6:]}", os.environ,
                                     checks=job_checks(site, plan) if site.transport == "ssh+srun" else "")
        say(f"launch {plan.launch_id} on {site.name} ({site.transport}): "
            + json.dumps(plan.redacted(), sort_keys=True))
        for note in plan.notes:
            say(note)
        lock = prepare(site, plan, cap_wait(a.ready_timeout, a.start_allowance))
    except (Refused, SiteError) as exc:
        say(f"refused: {exc}")
        return EXIT_REFUSED
    except NoCapacity as exc:
        say(f"no capacity: {exc}")
        return EXIT_NO_CAPACITY
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        say(f"the launch failed before the job: {type(exc).__name__}: {exc}")
        return EXIT_LINK_LOST
    if os.getppid() != parent:
        if lock is not None:
            os.close(lock)
        say("the process that launched this server is gone: no job is started")
        return EXIT_LINK_LOST
    return asyncio.run(Shim(site, plan, lock, link_cmd, parent=parent).run())


if __name__ == "__main__":
    sys.exit(main())
