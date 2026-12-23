"""The GPU lock: one simulator server on the GPU at a time.

- ``Hold``: the lock, taken by a caller BEFORE it starts a simulator server, so waiting in the queue never counts as
  start-up (the launcher records a server not ready in time as a crash). It refuses at once when the lock is held
  (``wait_s`` 0: ``GpuBusy``, naming the holder) or waits for it, saying who holds it. ``launch_server(gpu_lock=hold)``
  hands the locked descriptor to the server it starts, so the server holds the very same lock for its whole life, also
  when the caller dies first.
- ``server_lock`` (the simulator server, before any backend starts): a kinematic server never takes the lock. An Isaac
  server must hold it: through a descriptor it inherited that holds the lock (a ``Hold``; a launch under
  ``flock <lock> ...``, which passes its descriptor on), or by taking it itself when it is free. When another process
  holds it the server is refused (``GpuBusy``; the server exits with EXIT_SERVER_REFUSED, class C), naming the holder:
  it never waits inside the launcher's ready clock. A parent holding the lock does not count: it may hold it for
  another server (and ``flock -o``, which closes its descriptor for the child, is refused).
- ``status`` / ``describe``: whether the lock is free and who holds it. Every holder writes a record next to the lock
  (``<lock>.holder.json``).

The lock file: ``$MAPNAV_GPU_LOCK`` (``Hold.env()`` sets it for the server it starts, so a machine profile's lock file
reaches the server), else ``GPU_LOCK``.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Mapping, Optional

GPU_LOCK = "/tmp/mapnav_gpu.lock"
LOCK_ENV = "MAPNAV_GPU_LOCK"             # the lock file a server checks (Hold.env)
LOCK_FD_ENV = "MAPNAV_GPU_LOCK_FD"       # the descriptor number the server inherited from its Hold (Hold.env)
EXIT_BUSY = 75                           # a caller refused because the lock is held (sysexits EX_TEMPFAIL: try later)

_HELD: List[int] = []                    # a server's own lock descriptor, open for the process's life


class GpuBusy(RuntimeError):
    """The lock was not free within the allowed wait; nothing was started."""


def default_lock() -> Path:
    return Path(GPU_LOCK)


def lock_path(environ: Optional[Mapping[str, str]] = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env[LOCK_ENV]) if env.get(LOCK_ENV) else default_lock()


def record_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".holder.json")


class GpuLockNotWritable(GpuBusy):
    """The lock file cannot be opened for writing by this user (another user's file in sticky /tmp, or not
    group-writable): ``GPU_LOCK_NOT_WRITABLE``, naming its owner and the fix. A ``GpuBusy``, so every caller refuses
    before anything starts."""


def _open_lock(path: Path) -> int:
    """The lock file opened read-write: without O_CREAT when it exists (Linux's protected_regular refuses O_CREAT on
    another user's file in a sticky folder such as /tmp, even a writable one), created otherwise."""
    try:
        try:
            return os.open(str(path), os.O_RDWR)
        except FileNotFoundError:
            return os.open(str(path), os.O_RDWR | os.O_CREAT, 0o666)
    except PermissionError as exc:
        try:
            import pwd
            owner = pwd.getpwuid(os.stat(path).st_uid).pw_name
        except (OSError, KeyError):
            owner = "another user"
        raise GpuLockNotWritable(
            f"GPU_LOCK_NOT_WRITABLE: the GPU lock {path} belongs to {owner} and this user cannot write it "
            f"({exc.strerror}); fix: set gpu_lock in the machine profile ({LOCK_ENV}) to a lock every user of this "
            "GPU can write, such as a group-writable /var/lock/mapnav/gpu.lock outside sticky /tmp") from None


def try_lock(path: Path) -> Optional[int]:
    """A descriptor holding the lock exclusively, or None when another open file description holds it;
    ``GpuLockNotWritable`` when this user cannot open it."""
    fd = _open_lock(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def _proc_locks(path: Path) -> Dict[str, List[int]]:
    """The pids that placed a flock on ``path``'s inode, and those waiting for one (/proc/locks)."""
    out: Dict[str, List[int]] = {"holders": [], "waiters": []}
    try:
        st = os.stat(path)
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return out
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    for line in lines:
        f = line.split()
        waiting = len(f) > 1 and f[1] == "->"
        f = [f[0]] + f[2:] if waiting else f
        if len(f) >= 6 and f[1] == "FLOCK" and f[5] == want:
            with contextlib.suppress(ValueError):
                out["waiters" if waiting else "holders"].append(int(f[4]))
    return out


def _alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def _cmdline(pid: int) -> Optional[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return raw.replace(b"\0", b" ").decode(errors="replace").strip()[:200] or None


def status(path: Path) -> dict:
    """Whether the lock is free; if held, the holder's record (when it is live) and the processes involved."""
    path = Path(path)
    fd = try_lock(path)
    if fd is not None:
        os.close(fd)
        return {"lock": str(path), "free": True}
    record = None
    with contextlib.suppress(OSError, ValueError):
        record = json.loads(record_path(path).read_text())
    if record is not None and not any(_alive(p) for p in [record.get("pid", -1), *record.get("server_pids", [])]):
        record = None                                   # left by an earlier holder that died
    locks = _proc_locks(path)
    return {"lock": str(path), "free": False, "holder": record,
            "processes": [{"pid": p, "role": role, "cmd": _cmdline(p)}
                          for role in ("holders", "waiters") for p in locks[role] if _alive(p)]}


def describe(path: Path) -> str:
    s = status(path)
    if s["free"]:
        return "free"
    if s.get("holder"):
        keys = ("role", "run_id", "design", "what", "pid", "server_pids", "since_utc")
        return "held by " + json.dumps({k: s["holder"][k] for k in keys if s["holder"].get(k) not in (None, [])})
    procs = [f"{p['pid']} ({p['cmd']})" for p in s["processes"] if p["role"] == "holders"]
    return "held by " + (", ".join(procs) or "an unknown process") + " (no holder record)"


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_record(path: Path, record: dict) -> None:
    rp = record_path(path)
    tmp = rp.with_name(f"{rp.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, sort_keys=True) + "\n")
    os.replace(tmp, rp)


class Hold:
    """The GPU lock for one job. ``wait_s`` 0: refuse at once when it is held; None: wait as long as it takes.
    ``role`` names the holder in its record."""
    role = "harness"

    def __init__(self, path: Path, info: Dict, *, wait_s: Optional[float] = 0.0, poll_s: float = 1.0,
                 report_every_s: float = 60.0, log: Callable[[str], None] = print):
        self.path, self.info, self.wait_s, self.poll_s = Path(path), dict(info), wait_s, poll_s
        self.report_every_s, self.log = report_every_s, log
        self.fd: Optional[int] = None
        self.waited_s = 0.0
        self.record: Dict = {}

    def __enter__(self) -> "Hold":
        t0, last = time.monotonic(), None
        while (fd := try_lock(self.path)) is None:
            now = time.monotonic()
            if self.wait_s is not None and now - t0 >= self.wait_s:
                raise GpuBusy(f"the GPU lock {self.path} is {describe(self.path)}")
            if last is None or now - last >= self.report_every_s:
                self.log(f"waiting for the GPU lock {self.path}: {describe(self.path)}")
                last = now
            time.sleep(self.poll_s)
        self.fd, self.waited_s = fd, time.monotonic() - t0
        self.record = {**self.info, "role": self.role, "pid": os.getpid(), "since_utc": _utc(),
                       "waited_s": round(self.waited_s, 1), "server_pids": []}
        _write_record(self.path, self.record)
        return self

    def env(self) -> Dict[str, str]:
        """What a server started under this hold needs to find it: the lock file and the inherited descriptor."""
        if self.fd is None:
            raise RuntimeError("the GPU lock is not held (enter the Hold first)")
        return {LOCK_ENV: str(self.path), LOCK_FD_ENV: str(self.fd)}

    def add_server(self, pid: int) -> None:
        self.record["server_pids"].append(pid)
        _write_record(self.path, self.record)

    def __exit__(self, *exc) -> None:
        if not any(_alive(pid) for pid in self.record.get("server_pids", [])):   # else the server still holds it
            with contextlib.suppress(OSError, ValueError):
                if json.loads(record_path(self.path).read_text()).get("pid") == os.getpid():
                    record_path(self.path).unlink()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


# ------------------------------------------------------------------------------------------------- the server side
def _inherited(path: Path) -> List[int]:
    """This process's descriptors open on the lock file (its inode), lowest first."""
    try:
        ref = os.stat(path)
        names = os.listdir("/proc/self/fd")
    except OSError:
        return []
    out = []
    for name in names:
        with contextlib.suppress(ValueError, OSError):
            fd = int(name)
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) == (ref.st_dev, ref.st_ino):
                out.append(fd)
    return sorted(out)


def _holds(fd: int) -> bool:
    """Whether ``fd``'s open file description holds the lock (asked while another one may hold it: flock on the holder's
    own description succeeds at once, on any other it fails)."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def uses_gpu(backend: str) -> bool:
    """Whether a simulator server with ``backend`` runs on the GPU, and so holds the lock: every backend but the CPU
    kinematic one (``server_lock``; the remote site host holds a site's lock by the same rule)."""
    return backend != "kinematic"


def server_lock(backend: str, *, info: Optional[Dict] = None, environ: Optional[Mapping[str, str]] = None) -> dict:
    """Make sure a simulator server with ``backend`` may use the GPU, before any backend starts; returns how (the
    server logs it and reports it in ``info``). Raises ``GpuBusy`` (naming the holder) when another process holds the
    lock: the server refuses its configuration, it never waits."""
    if not uses_gpu(backend):
        return {"gpu": "not used (kinematic backend)"}
    env = os.environ if environ is None else environ
    path = lock_path(env)
    fd = try_lock(path)
    if fd is not None:                                  # free: the server takes it itself, for its whole life
        _HELD.append(fd)
        _write_record(path, {**(info or {}), "role": "simulator server (took the lock itself)", "pid": os.getpid(),
                             "since_utc": _utc(), "waited_s": 0.0, "server_pids": [os.getpid()]})
        return {"gpu": "took the lock itself", "lock": str(path)}
    for fd in _inherited(path):
        if _holds(fd):
            return {"gpu": "holds the lock through an inherited descriptor", "lock": str(path), "fd": fd,
                    "named_by_launcher": env.get(LOCK_FD_ENV) == str(fd)}
    raise GpuBusy(f"the GPU lock {path} is {describe(path)}; an Isaac server runs only while it holds the lock (start "
                  "it under a Hold, launch_server(gpu_lock=hold)), it never waits for it")


__all__ = ["EXIT_BUSY", "GPU_LOCK", "LOCK_ENV", "LOCK_FD_ENV", "GpuBusy", "GpuLockNotWritable", "Hold", "default_lock", "describe",
           "lock_path", "record_path", "server_lock", "status", "try_lock", "uses_gpu"]
