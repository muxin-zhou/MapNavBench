"""The evaluation side's half of the simulator's process seam: ``launch_server(...)`` starts a server process (an Isaac
server under the caller's GPU ``Hold``, ``sim.gpu``; or, with ``site``, on a remote site through ``mapnav_eval.remote``)
and returns a ``ServerHandle`` holding the socket path and the EVAL token (and the ORACLE token if an oracle channel is
enabled for the run); ``EpisodeServers`` gives a fresh server per episode. Give ``handle.client()`` (or
``method_view(handle.client())``) to the method; keep ``handle`` on the eval side.

This module is evaluator, not eval client (``mapnav_eval.layers``): it holds the tokens, the GPU lock and the remote
site's launch, so a method's side never imports it; the client it hands out is ``sim.client.SimClient``.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Mapping, Optional, Sequence

from . import tokens, wire
from .client import CRASH_WAIT_S, Connection, ServerProbe, SimClient, SimCrashed, SimRefused, exit_info, log_line
from .gpu import LOCK_FD_ENV, Hold

from ..paths import ISAAC_PYTHON, SRC          # MAPNAV_ISAAC_PYTHON (None: not set)
EVAL_SRC = str(SRC)
EXIT_SERVER_REFUSED = 78     # the server's exit status when it refuses its configuration (sysexits EX_CONFIG)
READY_SUFFIX = ".ready"      # the ready file: the socket's path with this suffix, written once the server listens
SERVER_LOG = "server_{:04d}.log"     # EpisodeServers' log of its n-th server, in its eval-side log folder
SERVER_LOG_GLOB = "server_*.log"
EXIT_SUFFIX = ".exit"        # a remote site's shim records the server's exit status here (the socket's path + suffix)
STOP_TERM_WAIT_S = 30.0      # ServerHandle.stop: from SIGTERM to SIGKILL
SHUTDOWN_REPLY_S = 30.0      # ServerHandle.stop: the shutdown call's reply (a bound: a live server answers at once)


@dataclass
class ServerHandle:
    """Eval-side handle of a simulator server. Holds the tokens: never give it to a method. ``crashes``: the crashes
    its clients (and its eval and oracle calls) saw."""
    proc: subprocess.Popen
    socket_path: str
    eval_token: str
    oracle_token: str = ""
    log_path: Optional[str] = None
    crash_wait_s: float = CRASH_WAIT_S
    exit_file: Optional[str] = None       # a server on a remote site: where its shim records the server's exit status
    copy_back: Optional[dict] = None      # a site's: how the shim's final copy-back went, read by ``stop`` (None: not
                                          # recorded, e.g. a shim that was killed)

    def __post_init__(self):
        self._probe = ServerProbe(self.proc, self.log_path, self.crash_wait_s, self.exit_file)

    def poll(self) -> Optional[int]:
        """The server's exit status once it has exited, else None (never waits): the process's, or for a server on a
        remote site the status its shim recorded as soon as the site reported it (the shim itself lives on for its
        final copy-back, so ``proc.poll()`` would still say None)."""
        return self._probe.status_now()

    @property
    def crashes(self) -> List[dict]:
        return list(self._probe.crashes)

    def client(self) -> SimClient:
        return SimClient(self.socket_path, probe=self._probe)

    def wait_status(self) -> Optional[int]:
        """The exit status, waiting at most ``crash_wait_s`` for it (a site's shim records it once the site reports
        it, which can come after a client saw the connection close); None if the server still runs."""
        return self._probe.exit_status()

    def end_hung(self) -> None:
        """End a server that no longer answers: a local one is killed; a remote site's shim gets SIGTERM, so it asks
        the site to end the server and still copies the run's folders back (SIGKILL would lose what the server wrote
        since the last copy-back)."""
        if self.exit_file is None:
            self.proc.kill()
        else:
            self.proc.terminate()

    def _eval_call(self, method: str, **args):
        c = Connection(self.socket_path, 10.0, probe=self._probe)
        try:
            return c.call(method, {"eval_token": self.eval_token}, **args)
        finally:
            c.close()

    def eval_info(self) -> dict:
        """The server's full description of itself (``eval_info``, through the eval token): the full backend
        description, the loaded identity, the spawn pre-check, the plug-ins, the GPU lock. A method's ``info`` gets
        the public part only (``sim.public.info``)."""
        return self._eval_call("eval_info")

    def oracle_read_channels(self, channels: Sequence[str]) -> list:
        """The rig's oracle channels (segmentation, instance ids) for a labelled oracle row, through the oracle
        token; the server logs every read."""
        return [wire.payload_in(d) for d in self._oracle_call("oracle_read_channels", channels=list(channels))]

    def _oracle_call(self, method: str, **args):
        c = Connection(self.socket_path, 10.0, probe=self._probe)
        try:
            return c.call(method, {"oracle_token": self.oracle_token}, **args)
        finally:
            c.close()

    def stop(self, timeout_s: float = 180.0) -> int:
        """Shut the server down (the shutdown call, its reply within ``SHUTDOWN_REPLY_S``; SIGTERM after ``timeout_s``)
        and return its exit status. The socket and the ready file are removed once it has exited: the server removes
        them itself, but a killed one cannot. A process that outlives SIGTERM by ``STOP_TERM_WAIT_S`` is killed."""
        if self.poll() is None:                        # a server already gone is not stopped (nor a new crash)
            try:
                c = Connection(self.socket_path, 10.0)
                c.sock.settimeout(SHUTDOWN_REPLY_S)    # a hung server that still accepts never blocks the stop
                try:
                    c.call("shutdown", {"eval_token": self.eval_token})
                finally:
                    c.close()
            except Exception:
                pass
        try:
            status = self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                status = self.proc.wait(timeout=STOP_TERM_WAIT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                status = self.proc.wait()
        if self.exit_file:
            self.copy_back = (exit_info(self.exit_file) or {}).get("copy_back")
        for path in (self.socket_path, self.socket_path + READY_SUFFIX) + ((self.exit_file,) if self.exit_file else ()):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
        return status


def launch_server(args: Sequence[str], *, python: Optional[str] = ISAAC_PYTHON, gpu_lock: Optional[Hold] = None,
                  log_path: Optional[str] = None, ready_timeout_s: float = 900.0, socket_path: Optional[str] = None,
                  enable_oracle: bool = False, crash_wait_s: float = CRASH_WAIT_S,
                  pass_fds: Sequence[int] = (), env: Optional[Mapping[str, str]] = None,
                  site: Optional[str] = None, start_allowance_s: Optional[float] = None) -> ServerHandle:
    """Start ``python -m mapnav_eval.sim.server --socket ... <args>`` and block until it listens (Isaac start + stage
    load take one to a few minutes). ``enable_oracle`` only when the run config names an oracle channel. A server that
    exits before it is ready, or is not ready in time, raises ``SimCrashed`` (phase "startup", class D); one that
    refuses its configuration (exit status ``EXIT_SERVER_REFUSED``) raises ``SimRefused`` (class C).

    ``gpu_lock``: the caller's GPU lock (``sim.gpu.Hold``, entered BEFORE this call, so waiting in the queue is never
    start-up). The server inherits its locked descriptor and holds the lock for its whole life; the hold records the
    server's pid. Without one, an Isaac server takes the lock itself when it is free and refuses (``SimRefused``,
    naming the holder) when another process holds it; a kinematic server never takes it. ``pass_fds``: other
    descriptors the server inherits. ``env``: variables the server gets on top of this process's environment (the
    runner's machine paths: MAPNAV_REPO, MAPNAV_GO2_USD, ...), never written into this process's own; the server also
    gets this harness first on PYTHONPATH and PYTHONDONTWRITEBYTECODE=1 (it writes no bytecode into the checkout).
    ``python`` defaults to MAPNAV_ISAAC_PYTHON; without it a server is refused (the runner sets it from the machine
    profile). A server here ends with this process, even one killed: it gets SIGTERM when its caller dies (Linux
    PR_SET_PDEATHSIG, ``remote.link.die_with_parent``), so it never holds the GPU lock for a dead run. The signal
    follows the calling THREAD, so only a call from the main thread asks for it (a worker thread's end would stop the
    server); a server hung in native code still ignores the SIGTERM.

    ``site``: a site file (``mapnav_eval.remote.site``): the server runs on that site, started through the remote
    shim (``mapnav_eval.remote.shim``, in this process's Python), which serves the socket and writes the ready file
    here, lives as long as the server and exits with its status; ``python`` is not used (the site names its own). The
    site holds its own GPU lock, so ``gpu_lock`` and ``pass_fds`` are refused with a site. ``start_allowance_s``: the
    longer start the stage's manifest allows its server (its ``start_allowance``), which the shim keeps of
    ``ready_timeout_s`` for the start (``shim.cap_wait``); the caller's ``ready_timeout_s`` already holds it
    (``shim.site_ready_timeout``). Not used on this machine."""
    if site is not None:
        if gpu_lock is not None or pass_fds:
            raise SimRefused("a server on a remote site holds that site's GPU lock (its site file's gpu_lock): pass no "
                             "gpu_lock or pass_fds with site=", EXIT_SERVER_REFUSED, log_path)
    elif not python:
        raise SimRefused("no Python for the simulator server: set MAPNAV_ISAAC_PYTHON (the runner sets it from its "
                         "machine profile's isaac_python) or pass python=", EXIT_SERVER_REFUSED, log_path)
    sock = socket_path or f"/tmp/mapnav_sim_{os.getuid()}_{secrets.token_hex(4)}.sock"
    ready = sock + READY_SUFFIX
    exit_file = sock + EXIT_SUFFIX if site is not None else None
    for stale in (ready, exit_file):
        if stale and os.path.lexists(stale):
            os.unlink(stale)
    token = secrets.token_hex(16)
    oracle = secrets.token_hex(16) if enable_oracle else ""
    env = {**os.environ, **(env or {})}
    for name in (tokens.EVAL_ENV, tokens.ORACLE_ENV, tokens.TOKEN_FD_ENV):   # the tokens go through a pipe only
        env.pop(name, None)
    env["PYTHONPATH"] = EVAL_SRC + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # the server writes no bytecode into the checkout (a caller's `python -B` does not reach its children)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")      # params.USER_DECISIONS["omniverse_eula"]
    token_fd = tokens.token_pipe(token, oracle)        # never the environment or the command line (tokens)
    env[tokens.TOKEN_FD_ENV] = str(token_fd)
    fds = tuple(pass_fds) + (token_fd,)
    env.pop(LOCK_FD_ENV, None)
    if gpu_lock is not None:
        env.update(gpu_lock.env())                     # the lock file and the descriptor the server inherits
        fds += (gpu_lock.fd,)
    server = ["-u", "-m", "mapnav_eval.sim.server", "--socket", sock, "--ready-file", ready] + list(args)
    if site is not None:
        from ..remote.shim import command as shim_command
        cmd = shim_command(site, ready_timeout_s, start_allowance_s) + server
    else:
        cmd = [python] + server
    out = open(log_path, "a") if log_path else subprocess.DEVNULL
    # cwd = the harness source dir: `python -m` puts the cwd first on sys.path, so never a shared dir such as /tmp
    preexec = None
    if site is None and threading.current_thread() is threading.main_thread():
        from ..remote.link import die_with_parent        # here: remote.link imports this module
        preexec = die_with_parent
    try:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=EVAL_SRC, pass_fds=fds, preexec_fn=preexec)
    finally:
        os.close(token_fd)                             # the server holds its own copy; read once, then closed
    if gpu_lock is not None:
        gpu_lock.add_server(proc.pid)
    try:
        _wait_ready(proc, ready, ready_timeout_s, crash_wait_s, log_path)
    except BaseException:
        if exit_file:                                  # a launch that never became a handle: its shim's record goes
            try:                                       # too (nothing else would remove it from /tmp)
                os.unlink(exit_file)
            except FileNotFoundError:
                pass
        raise
    return ServerHandle(proc, sock, token, oracle, log_path, crash_wait_s, exit_file)


def _wait_ready(proc: subprocess.Popen, ready: str, ready_timeout_s: float, crash_wait_s: float,
                log_path: Optional[str]) -> None:
    """Until the ready file appears; a server that exits first, or is not ready in time, raises."""
    t0 = time.time()
    while not os.path.exists(ready):
        if proc.poll() is not None:
            rc = proc.returncode
            if rc == EXIT_SERVER_REFUSED:
                raise SimRefused(f"simulator server refused its configuration (exit status {rc}) before it was ready "
                                 f"(log: {log_path})", rc, log_path)
            exc = SimCrashed(f"simulator server exited with {rc} before it was ready (log: {log_path})", rc, log_path,
                             phase="startup")
            log_line(log_path, f"SimCrashed (class D): {exc.msg}")
            raise exc
        if time.time() - t0 > ready_timeout_s:
            proc.terminate()
            try:
                rc = proc.wait(timeout=max(0.0, crash_wait_s))
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=30)
            exc = SimCrashed(f"simulator server not ready in time ({ready_timeout_s:g} s; terminated, exit status {rc}; "
                             f"log: {log_path})", rc, log_path, phase="startup")
            log_line(log_path, f"SimCrashed (class D): {exc.msg}")
            raise exc
        time.sleep(0.5)


class EpisodeServers:
    """A FRESH simulator process per episode (owner decision Q13): ``episode()`` launches a server and stops it when the
    episode ends; the server refuses a second reset.

    The run config is written next to the server log and passed with ``--run-config``, so the server validates it (a
    comparison run refuses one without the out-of-area rule) and records it whole in the full run record (eval side)
    and in every run.json with its walk cap and evaluation fields withheld (``RunConfig.method_visible``).

    ``log_dir`` is the harness's EVAL-side folder of the run: the server logs (they echo the server's command line,
    eval-side paths included), the run config and, through ``--eval-dir``, the eval-only run files
    (``executor.jsonl``) go there, never into the method-visible run folder (``--runs-root``: run.json, sim_log.jsonl,
    odom.jsonl, frames/, method/). A comparison run refuses a ``log_dir`` inside ``--runs-root``. The episode caps
    travel in the run config.

        servers = EpisodeServers(run_config, ["--backend", "isaac", "--area-manifest", m, "--start-table", s,
                                              "--runs-root", r], log_dir=...)
        for ep in episodes:
            with servers.episode() as h:          # ServerHandle (eval side); give method_view(h.client()) to the method
                ...
    """

    def __init__(self, run_config, server_args: Sequence[str], log_dir: str, **launch_kw):
        import json as _json
        self.run_config = run_config
        self.args = list(server_args)
        if run_config.purpose == "comparison" and "--runs-root" in self.args:
            rr = Path(self.args[self.args.index("--runs-root") + 1]).resolve()
            ld = Path(log_dir).resolve()
            if ld == rr or rr in ld.parents:
                raise ValueError("refused: the harness's eval-side log folder (server log, executor.jsonl) lies inside "
                                 "--runs-root, the run folder the method side may read: give an eval-side log_dir")
        if run_config.purpose == "comparison":                # out of area is ON in every comparison run
            if "--area-frame" not in self.args:
                raise ValueError("refused: a comparison run enforces the out-of-area rule: pass the eval-side "
                                 "--area-frame to the simulator")
            from ..provenance import AreaFrameError, area_rule_identity
            frame = self.args[self.args.index("--area-frame") + 1]
            try:
                rule = area_rule_identity(frame)["area_rule_sha256"]    # it parses the frame file first
            except AreaFrameError as e:
                raise ValueError(f"refused: --area-frame: {e}") from e
            if rule != run_config.area_rule_sha256:
                raise ValueError("refused: --area-frame is not the run config's out-of-area rule (area_rule_sha256)")
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.rc_path = self.log_dir / f"run_config_{secrets.token_hex(4)}.json"
        self.rc_path.write_text(_json.dumps(run_config.to_dict(), indent=1))
        if "--eval-dir" not in self.args:                     # executor.jsonl to the eval side
            self.args += ["--eval-dir", str(self.log_dir)]
        self.kw = launch_kw
        self.launches = 0

    def _launch(self) -> ServerHandle:
        self.launches += 1
        return launch_server(self.args + ["--run-config", str(self.rc_path)],
                             log_path=str(self.log_dir / SERVER_LOG.format(self.launches)), **self.kw)

    def episode(self):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            h = self._launch()
            try:
                yield h
            finally:
                h.stop()
        return _cm()
