"""Shared pieces of the remote-site tests: a loopback site on this machine, stand-ins for ssh, srun, squeue and
nvidia-smi (shell scripts in a temporary folder: no network, no Slurm, no GPU), site pythons that misbehave (a login
banner, a host that lingers), a deadline for a test that could hang, and the normalizer of run folders that compares a
run through the link with a direct one (the scripted episode itself is ``mapnav_eval.remote.probe``, which the
tools play too)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import stat
import sys
import time
from pathlib import Path

from mapnav_eval.jsonl import jsonl_lines
from mapnav_eval.remote.site import SCHEMA
from mapnav_eval.testing import small_rig_document

REPO = Path(__file__).resolve().parents[3]
EVAL_SRC = REPO / "framework" / "eval" / "src"
FAKE_HOST = "site.invalid"            # RFC 2606: never resolves; the ssh stand-in refuses any other host

FAKE_SSH = r"""#!/bin/sh
# A stand-in for ssh (the remote-site tests): runs the command on this machine, never a network connection.
echo "ssh $*" >> "$(dirname "$0")/calls.log"
while [ $# -gt 0 ]; do
  case "$1" in
    -e|-o|-i|-p|-l|-F|-J) shift 2;;
    -*) shift;;
    *) break;;
  esac
done
host="$1"; shift
[ "$host" = "%(host)s" ] || { echo "ssh stand-in: unexpected host $host" >&2; exit 255; }
PATH="$(dirname "$0"):$PATH" exec /bin/sh -c "$*"
""".replace("%(host)s", FAKE_HOST)

FAKE_SRUN = r"""#!/bin/sh
# A stand-in for srun: drops its options and runs the task as job $FAKE_SLURM_JOB on node fake-node.
# $FAKE_SRUN_FAILS: busy (its --immediate passed with no allocation) or other (an error of its own), exit 1.
echo "srun $*" >> "$(dirname "$0")/calls.log"
case "$FAKE_SRUN_FAILS" in    # srun's own failures, as the real sites print them
  busy) echo "srun: job 4242 queued and waiting for resources" >&2    # its reason arrives after its exit here: the
        { sleep 0.5; echo "srun: error: Unable to allocate resources: Requested nodes are busy" >&2; } &    # shim
        exit 1;;                                                         # reads the stream to its end
  other) echo "srun: error: Invalid partition name specified" >&2; exit 1;;
esac
while [ $# -gt 0 ]; do case "$1" in --*) shift;; *) break;; esac; done
SLURM_JOB_ID="${FAKE_SLURM_JOB:-4242}" SLURMD_NODENAME=fake-node SLURM_STEP_ID=0 exec "$@"
"""

FAKE_SQUEUE = r"""#!/bin/sh
# A stand-in for squeue: the cap count's lines from $FAKE_SQUEUE_LINES (a file), else the job ids $FAKE_SQUEUE_JOBS.
echo "squeue $*" >> "$(dirname "$0")/calls.log"
case "$*" in
  *"|"*) [ -n "$FAKE_SQUEUE_FAIL" ] && { echo "squeue: slurm_load_jobs error" >&2; exit 1; }
         [ -n "$FAKE_SQUEUE_LINES" ] && cat "$FAKE_SQUEUE_LINES"; exit 0;;
  *) for j in $FAKE_SQUEUE_JOBS; do echo "$j"; done;;
esac
"""

FAKE_NVIDIA_SMI = r"""#!/bin/sh
echo "Stand-in GPU, 000.00, 48000 MiB, 1 MiB"
"""


def _executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def slow_rsync(folder: Path, sleep_s: float) -> Path:
    """An rsync for the copy-back tests in ``folder`` (put it first on PATH): it writes its environment to
    ``folder/rsync_env.<pid>``, waits the seconds in ``folder/sleep_s`` (``sleep_s`` at first: a slow site; a test
    may change it), then runs this machine's rsync."""
    import shutil
    real = shutil.which("rsync")
    _executable(folder / "rsync", '#!/bin/sh\nd="$(dirname "$0")"\nenv > "$d/rsync_env.$$"\n'
                                  f'sleep "$(cat "$d/sleep_s")"\nexec {real} "$@"\n')
    (folder / "sleep_s").write_text(f"{sleep_s}\n")
    return folder


def banner_python(folder: Path) -> Path:
    """A site python whose login prints a line on stdout before the host starts (a .bashrc echo, a motd)."""
    return _executable(folder / "banner_python",
                       f'#!/bin/sh\necho "Welcome to the cluster"\nexec {sys.executable} "$@"\n')


def lingering_python(folder: Path, linger_s: float) -> Path:
    """A site python whose host keeps the link open ``linger_s`` seconds after it exits (a job step that ends late, a
    login shell that lingers); the server it starts runs as usual."""
    return _executable(folder / "lingering_python",
                       f'#!/bin/sh\ncase " $* " in *" -c "*) {sys.executable} "$@"; rc=$?; sleep {linger_s}; exit $rc;; '
                       f'esac\nexec {sys.executable} "$@"\n')


class DeadlineExpired(BaseException):
    """Raised by ``deadline``: a BaseException, so no ``except Exception`` of the code under test can swallow it."""


@contextlib.contextmanager
def deadline(seconds: float, what: str):
    """Fail the test, instead of hanging, when its body takes longer than ``seconds`` (SIGALRM interrupts a blocked
    call of the main thread)."""
    def expired(signum, frame):
        raise DeadlineExpired(f"{what}: not done within {seconds:g} s")
    old = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


STAND_IN_HOST = r"""#!%(python)s -I
# A stand-in host: reads the launch spec, answers with one frame of $FAKE_KIND carrying $FAKE_PAYLOAD, then waits.
import os, struct, sys, time
H = struct.Struct(">BBII")
n = H.unpack(sys.stdin.buffer.read(10))[3]
sys.stdin.buffer.read(n)
payload = os.environ["FAKE_PAYLOAD"].encode()
sys.stdout.buffer.write(H.pack(0xA7, int(os.environ["FAKE_KIND"]), 0, len(payload)) + payload)
sys.stdout.buffer.flush()
time.sleep(60)
"""


def fake_host(folder: Path) -> Path:
    """A site python that is a stand-in host sending one frame of its environment's choice (``STAND_IN_HOST``)."""
    return _executable(folder / "fake_host_python", STAND_IN_HOST % {"python": sys.executable})


def write_fakes(folder: Path) -> Path:
    """The stand-in executables in ``folder``; returns it (put it first on PATH, or name its ssh in a site)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (("ssh", FAKE_SSH), ("srun", FAKE_SRUN), ("squeue", FAKE_SQUEUE),
                       ("nvidia-smi", FAKE_NVIDIA_SMI)):
        p = folder / name
        p.write_text(text)
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return folder


def calls(fakes: Path) -> list:
    log = fakes / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def site_dict(work: Path, *, transport: str = "local", mirror=None, fakes: Path = None, **extra) -> dict:
    """A site on this machine: this repository mirrored onto itself (``verify``), launches under ``work/launch``, a
    GPU lock of its own under ``work``. An ssh transport runs through the stand-in ssh of ``fakes``."""
    site = {"schema": SCHEMA, "name": "loopback-test", "transport": transport, "python": sys.executable,
            "mirror": mirror or [{"local": str(REPO), "remote": str(REPO), "mode": "verify"}],
            "launch_root": str(work / "launch"), "gpu_lock": str(work / "site_gpu.lock")}
    if transport != "local":
        site.update(ssh_host=FAKE_HOST, ssh=str(fakes / "ssh"), ssh_options=["-o", "BatchMode=yes"])
    if transport == "ssh+srun":
        site.update(srun=["--partition=test", "--gres=gpu:1", "--time=00:10:00", "--immediate=60"])  # one GPU
    site.update(extra)
    return site


def write_site(work: Path, name: str = "site.json", **kw) -> Path:
    path = work / name
    path.write_text(json.dumps(site_dict(work, **kw)))
    return path


def kinematic_args(work: Path, small: bool = False) -> list:
    """A kinematic server's arguments: a start table, a world with one box, the run and eval folders under ``work``;
    ``small``: the default rig's cameras at 64 x 36 (``mapnav_eval.testing.small_rig_document``; else the default rig's
    1280 x 720)."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "start.json").write_text(json.dumps({"initial": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "z": None}}))
    (work / "world.json").write_text(json.dumps({"boxes": [{"xmin": 5, "xmax": 6, "ymin": -3, "ymax": 3,
                                                            "zmin": 0, "zmax": 2}]}))
    args = ["--backend", "kinematic", "--kinematic-world", str(work / "world.json"),
            "--start-table", str(work / "start.json"), "--runs-root", str(work / "runs"),
            "--eval-dir", str(work / "eval")]
    if small:
        (work / "cfg.json").write_text(json.dumps({
            "rig": small_rig_document()}))
        args += ["--config", str(work / "cfg.json")]
    return args


def run_files(root: Path) -> dict:
    """The files under a run or eval folder: JSON lines and JSON with wall-clock stamps and the server's pid
    dropped, other files as their sha256."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if p.suffix == ".jsonl":
            out[rel] = [{k: v for k, v in json.loads(x).items() if k != "wall"}
                        for x in jsonl_lines(p.read_text()) if x.strip()]
        elif p.suffix == ".json":
            d = json.loads(p.read_text())
            if isinstance(d, dict):
                d.pop("wall_start", None)
                (d.get("session") or {}).pop("server_pid", None)
            out[rel] = d
        else:
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def wait_gone(pid: int, timeout_s: float = 30.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:                                         # a zombie child of this process counts as gone
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            pass
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().split(") ")[-1].startswith("Z"):
                    return True
        except OSError:
            return True
        time.sleep(0.1)
    return False
