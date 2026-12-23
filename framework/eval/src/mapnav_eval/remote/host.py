"""The host: on the site, next to the simulator server (in the Slurm job of a Slurm site), the far end of the link.

    [ssh ... [srun ...]] <site python> -I -B -u -c <keep stdout, point it at stderr; import this harness; main()>
                                                       stdin and the kept stdout: the link to the shim

1. It reads the launch spec (the server's argv, environment, socket and ready file) from the link and checks that
   every input the spec names holds the bytes this machine's copy holds (sha256). A mismatch, or a copy it cannot
   read, refuses the launch with exit status 78, a configuration error; so does a spec it cannot read, a GPU lock or
   a job folder it cannot make, or a server it cannot start.
2. For a GPU server it takes the site's GPU lock (``sim.gpu.Hold``) and hands it to the server, which holds it for its
   whole life; a lock another process holds refuses the launch with exit status 75.
3. It starts the server, sends its console output back as LOG frames, and READY once the server's ready file exists.
4. Each channel the shim opens becomes one connection to the server's Unix socket.
5. EXIT carries the server's exit status (128 + N after signal N) as soon as the server has exited and its socket,
   ready file and lock are released; the host then passes on the server's last console output (at most
   ``OUTPUT_DRAIN_S``: a child of the server may hold its stdout), removes the job's folder and exits with that status.

The shim's heartbeat keeps the server alive. When the link closes or stays silent for ``heartbeat_timeout_s``, or
the host gets SIGTERM (Slurm's time limit, a cancel, the shim's death through ssh), the host ends the server itself:
the eval-token ``shutdown`` call, then SIGTERM, then SIGKILL. A lost driver therefore never leaves a job holding a GPU.
Once the server has exited the host removes its socket and ready file (a server killed by a signal cannot), the job's
own lock file and the job's scratch folder. The server gets SIGTERM if the host itself dies (PR_SET_PDEATHSIG): on
a site without Slurm, whose job steps would otherwise end it, no server outlives its host.

Its stdout is the link: anything else this process prints goes to stderr (``plan.host_command`` points stdout at
stderr before the host's own imports; Python's start-up runs before that).
"""
from __future__ import annotations

import asyncio
import json
import os
import pwd
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from ..sim import rpc
from ..sim.gpu import GpuBusy, Hold, record_path
from . import link
from .link import (CLOSE, DATA, EXIT, EXIT_NO_CAPACITY, EXIT_REFUSED, INFO, LOG, OPEN, PING, PONG, READY, SHUTDOWN,
                   SPEC)
from .site import DEFAULT_SHUTDOWN_GRACE_S, JOB

MODULE = f"{link.PACKAGE}.remote.host"   # its log lines' name (plan.HOST_MODULE)

POLL_S = 0.2
HEARTBEAT_CHECK_S = 1.0
RPC_SHUTDOWN_TIMEOUT_S = 15.0
TERM_WAIT_S = 30.0                     # SIGTERM -> SIGKILL (the original design's, f45af49)
NO_SOCKET_GRACE_S = 5.0                # the shutdown call was impossible (no socket yet): a short wait, then SIGTERM
OUTPUT_DRAIN_S = 30.0
# The site's own environment reaches the server without these: the spec sets the harness's variables, the code path
# and the Python variables it means the server to have (every other PYTHON* of the site could change what runs)
DROPPED_ENV_PREFIXES = ("MAPNAV_", "PYTHON")
DROPPED_ENV = ("VIRTUAL_ENV",)


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def job_id() -> str:
    """This job's id: the Slurm job, or ``pid<pid>`` off Slurm (``{job}`` in a site's paths)."""
    return os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"


def fill(text: str) -> str:
    return text.replace(JOB, job_id())


def job_identity(query_gpus: bool) -> dict:
    env = os.environ
    out = {"host": socket.gethostname(), "pid": os.getpid(), "python": sys.version.split()[0], "wall": time.time(),
           "slurm_job_id": env.get("SLURM_JOB_ID"), "slurm_step_id": env.get("SLURM_STEP_ID"),
           "slurm_node": env.get("SLURMD_NODENAME"), "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES")}
    if not query_gpus:
        out["gpus"] = "not asked (a CPU server)"
        return out
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        out["gpus"] = [x.strip() for x in r.stdout.splitlines() if x.strip()] or r.stderr.strip()[:200]
    except (OSError, subprocess.SubprocessError) as exc:
        out["gpus"] = f"nvidia-smi failed: {type(exc).__name__}"
    return out


def server_environment(base, spec_env: Dict[str, str], lock_env: Dict[str, str]) -> Dict[str, str]:
    """The server's environment: the site's own, without the harness's variables and the Python start-up ones, then
    the spec's (``{job}`` filled) and the GPU lock's."""
    env = {k: v for k, v in base.items() if k not in DROPPED_ENV and not k.startswith(DROPPED_ENV_PREFIXES)}
    env.update({k: fill(v) for k, v in spec_env.items()})
    env.update(lock_env)
    return env


def mismatched_inputs(verify: List[dict]) -> List[str]:
    bad = []
    for item in verify:
        path, kind, want = item["path"], item["kind"], item["sha256"]
        if not os.path.exists(path):
            bad.append(f"{path}: missing on this site")
            continue
        if kind == "exists":
            continue
        if kind == "file" and not os.path.isfile(path) or kind in ("tree", "code") and not os.path.isdir(path):
            bad.append(f"{path}: not a {'file' if kind == 'file' else 'folder'} on this site")
            continue
        try:
            got = link.digest(path, kind)
        except OSError as exc:
            bad.append(f"{path}: unreadable on this site ({type(exc).__name__}: {exc.strerror or exc})")
            continue
        if got != want:
            bad.append(f"{path} ({kind}): sha256 {got[:16]} here, {want[:16]} on the shim's machine")
    return bad


def site_files(record: List[dict]) -> Dict[str, str]:
    """sha256 of the site's own inputs (its manifest): different from the shim machine's by design, recorded."""
    out = {}
    for item in record:
        try:
            out[item["path"]] = link.digest(item["path"], item["kind"])
        except OSError as exc:
            out[item["path"]] = f"unreadable: {exc}"
    return out


class SiteHold(Hold):
    """The site's GPU lock, held by the host for its server."""
    role = "mapnav remote site host"


class _ServerProtocol(asyncio.subprocess.SubprocessStreamProtocol):
    """asyncio's stream protocol, plus ``exited``: a future set when the server process has exited. Since Python 3.12
    ``Process.wait()`` returns only once the process's pipes have closed too, and a child of the server (a crash
    reporter) may hold its stdout long after the server is gone; the host must know at the exit itself."""

    def __init__(self, limit: int, loop) -> None:
        super().__init__(limit=limit, loop=loop)
        self.exited: asyncio.Future = loop.create_future()

    def process_exited(self) -> None:
        code = self._transport.get_returncode()         # before the base class closes the transport (pipes already shut)
        super().process_exited()
        if not self.exited.done():
            self.exited.set_result(code)


class Host:
    def __init__(self, reader, writer):
        self.reader = reader
        self.tx = link.Sender(writer)
        self.spec: dict = {}
        self.proc = None
        self.exited: Optional[asyncio.Future] = None    # the server's exit status, at its exit (_ServerProtocol)
        self.channels: Dict[int, asyncio.StreamWriter] = {}
        self.last_rx = time.monotonic()
        self.stopping: Optional[str] = None
        self.tasks: List[asyncio.Future] = []
        self.scratch: Optional[str] = None
        self.hold: Optional[SiteHold] = None
        self.kill_after: Optional[asyncio.Future] = None

    async def log(self, text: str) -> None:
        await self.tx.send(LOG, f"[{MODULE} {stamp()}] {text}\n".encode())

    async def refuse(self, code: int, reason: str, message: str) -> int:
        await self.log(message)
        await self.tx.send_json(EXIT, {"code": code, "reason": reason})
        return code

    # ----- the job's own folder ---------------------------------------------------------------------------------
    def make_scratch(self, template: str) -> List[str]:
        """The site's job_scratch, made new for this job and removed once the server has exited, so no cache stays
        on a shared node. First the folders of that pattern whose job no longer runs (killed before its own cleanup)
        are removed; returns their names."""
        parent, base = os.path.split(template)
        os.makedirs(parent, exist_ok=True)
        swept = sweep_scratch(parent, base)
        path = fill(template)
        try:
            os.makedirs(path)
            self.scratch = path
        except FileExistsError:
            pass                                             # not made by this job: used, left alone
        return swept

    async def remove_scratch(self) -> None:
        if self.scratch:
            path, self.scratch = self.scratch, None
            await asyncio.get_running_loop().run_in_executor(None, remove_tree, path)
            await self.log(f"removed the job folder {path}")

    def remove_server_files(self) -> None:
        """The server's socket and ready file: stale ones before it starts, and its own once it has exited."""
        for f in (self.spec["socket"], self.spec["ready_file"]):
            try:
                os.unlink(f)
            except FileNotFoundError:
                pass

    def release_lock(self) -> Optional[str]:
        """Let go of the site's GPU lock; a lock of the job's own (``{job}``) is removed with its holder record."""
        if self.hold is None:
            return None
        hold, self.hold = self.hold, None
        hold.__exit__(None, None, None)
        if JOB in (self.spec.get("gpu_lock") or ""):
            for p in (hold.path, record_path(hold.path)):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
        return str(hold.path)

    # ----- the server -------------------------------------------------------------------------------------------
    async def start_server(self) -> None:
        sp = self.spec
        for d in sp.get("dirs", []):
            d = fill(d)
            if not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
        self.remove_server_files()
        lock_env, fds = {}, ()
        if self.hold is not None:
            lock_env, fds = self.hold.env(), (self.hold.fd,)
        loop = asyncio.get_running_loop()
        transport, protocol = await loop.subprocess_exec(
            lambda: _ServerProtocol(limit=1 << 16, loop=loop),
            *sp["argv"], env=server_environment(os.environ, sp["env"], lock_env), cwd=sp["cwd"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=fds, preexec_fn=link.die_with_parent)   # no orphan on a site without Slurm
        self.proc = asyncio.subprocess.Process(transport, protocol, loop)
        self.exited = protocol.exited
        if self.hold is not None:
            self.hold.add_server(self.proc.pid)

    async def pump_output(self) -> None:
        while True:
            chunk = await self.proc.stdout.read(1 << 16)
            if not chunk:
                return
            await self.tx.send(LOG, chunk)

    async def watch_ready(self) -> None:
        ready = self.spec["ready_file"]
        while self.proc.returncode is None:
            if os.path.exists(ready):
                try:
                    with open(ready) as f:
                        info = json.loads(f.read() or "null")
                except (OSError, ValueError):
                    info = None                          # still being written
                if isinstance(info, dict):
                    await self.tx.send_json(READY, {"socket": self.spec["socket"], "server_pid": info.get("pid"),
                                                    "wall": time.time()})
                    return
            await asyncio.sleep(POLL_S)

    async def heartbeat_watch(self) -> None:
        limit = float(self.spec.get("heartbeat_timeout_s", link.DEFAULT_HEARTBEAT_TIMEOUT_S))
        while self.proc.returncode is None and self.stopping is None:
            await asyncio.sleep(HEARTBEAT_CHECK_S)
            if time.monotonic() - self.last_rx > limit:
                self.stop(f"no frame from the shim for {limit:g} s")
                return

    async def rx_loop(self) -> None:
        while True:
            try:
                fr = await link.read_frame(self.reader, show_bytes=False)
            except link.LinkError as exc:
                self.stop(f"corrupt link: {exc}")
                return
            if fr is None:
                self.stop("the link closed")
                return
            self.last_rx = time.monotonic()
            kind, cid, payload = fr
            if kind == OPEN:
                await self.open_channel(cid)
            elif kind == DATA:
                w = self.channels.get(cid)
                if w is not None:
                    try:
                        w.write(payload)
                        await w.drain()
                    except (ConnectionError, OSError):
                        await self.close_channel(cid, notify=True)
            elif kind == CLOSE:
                await self.close_channel(cid, notify=False)
            elif kind == PING:
                await self.tx.send(PONG, payload)
            elif kind == SHUTDOWN:
                self.stop("the shim asked (" + payload.decode(errors="replace")[:200] + ")")

    async def open_channel(self, cid: int) -> None:
        try:
            r, w = await asyncio.open_unix_connection(self.spec["socket"], limit=link.MAX_DATA * 4)
        except (ConnectionError, OSError) as exc:
            await self.log(f"channel {cid}: cannot reach the server socket ({type(exc).__name__}: {exc})")
            await self.tx.send(CLOSE, b"", cid)
            return
        self.channels[cid] = w
        self.tasks.append(asyncio.ensure_future(self.pump_channel(cid, r)))

    async def pump_channel(self, cid: int, r: asyncio.StreamReader) -> None:
        try:
            while True:
                data = await r.read(link.MAX_DATA)
                if not data:
                    break
                await self.tx.send(DATA, data, cid)
        except (ConnectionError, OSError):
            pass
        if cid in self.channels:                         # the server closed it: tell the shim
            await self.close_channel(cid, notify=True)

    async def close_channel(self, cid: int, notify: bool) -> None:
        w = self.channels.pop(cid, None)
        if w is not None:
            try:
                w.close()
            except (ConnectionError, OSError):
                pass
        if notify:
            await self.tx.send(CLOSE, b"", cid)

    # ----- ending it --------------------------------------------------------------------------------------------
    def stop(self, reason: str) -> None:
        if self.stopping is not None:
            return
        self.stopping = reason
        if self.proc is not None and self.proc.returncode is None:
            self.tasks.append(asyncio.ensure_future(self.shutdown(reason)))

    async def shutdown(self, reason: str) -> None:
        await self.log(f"ending the server: {reason}")
        grace = float(self.spec.get("shutdown_grace_s", DEFAULT_SHUTDOWN_GRACE_S))
        try:
            await asyncio.wait_for(self.rpc_shutdown(), RPC_SHUTDOWN_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - logged; SIGTERM follows
            await self.log(f"the shutdown call failed ({type(exc).__name__}: {exc})")
            grace = NO_SOCKET_GRACE_S
        if await self.wait_exit(grace):
            return
        await self.log(f"no exit {grace:g} s after the shutdown call: SIGTERM")
        self.signal_server(signal.SIGTERM)
        if await self.wait_exit(TERM_WAIT_S):
            return
        await self.log(f"no exit {TERM_WAIT_S:g} s after SIGTERM: SIGKILL")
        self.signal_server(signal.SIGKILL)

    async def rpc_shutdown(self) -> None:
        token = self.spec["env"].get("MAPNAV_EVAL_TOKEN")
        if not token or not os.path.exists(self.spec["socket"]):
            raise RuntimeError("no eval token or no server socket yet")
        r, w = await asyncio.open_unix_connection(self.spec["socket"])
        try:
            w.write(rpc.header_bytes({"body": {"method": "shutdown", "args": {}, "eval_token": token}, "blobs": []}))
            await w.drain()
            (n,) = rpc.LENGTH.unpack(await r.readexactly(rpc.LENGTH.size))
            await r.readexactly(n)
        finally:
            w.close()

    async def wait_exit(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(asyncio.shield(self.exited), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def signal_server(self, sig) -> None:
        try:
            os.killpg(self.proc.pid, sig)               # its own session: the server and its children
        except ProcessLookupError:
            pass

    def on_signal(self, name: str) -> None:
        """Slurm's time limit or a cancel, or the shim's death: the server gets SIGTERM at once, and SIGKILL when it
        is still there ``TERM_WAIT_S`` later (a server hung in native code; on a site without Slurm nothing else ends
        it, and on this machine as its own site it would keep the GPU lock)."""
        if self.stopping is None:
            self.stopping = f"{name}"
        if self.proc is not None and self.proc.returncode is None:
            self.signal_server(signal.SIGTERM)
            if self.kill_after is None:
                self.kill_after = asyncio.ensure_future(self.kill_if_alive(name))
                self.tasks.append(self.kill_after)

    async def kill_if_alive(self, name: str) -> None:
        if not await self.wait_exit(TERM_WAIT_S):
            await self.log(f"no exit {TERM_WAIT_S:g} s after SIGTERM ({name}): SIGKILL")
            self.signal_server(signal.SIGKILL)

    # ----- the whole task ---------------------------------------------------------------------------------------
    async def run(self) -> int:
        try:
            fr = await link.read_frame(self.reader, show_bytes=False)
        except link.LinkError:
            fr = None
        if fr is None or fr[0] != SPEC:
            print(f"{MODULE}: the link did not start with a launch spec", file=sys.stderr,
                  flush=True)
            return EXIT_REFUSED
        try:
            spec = json.loads(fr[2])
            if not isinstance(spec, dict):
                raise ValueError("not a JSON object")
        except ValueError as exc:
            return await self.refuse(EXIT_REFUSED, "spec", f"refused: the launch spec is not readable ({exc})")
        self.spec = spec
        if self.spec.get("version") != link.VERSION:
            return await self.refuse(EXIT_REFUSED, "link version", f"refused: spec version "
                                     f"{self.spec.get('version')}, this host speaks {link.VERSION}")
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            loop.add_signal_handler(sig, self.on_signal, sig.name)
        rx = asyncio.ensure_future(self.rx_loop())
        try:
            return await self._serve(loop, rx)
        finally:
            if self.scratch:                             # an error on the way: removed all the same
                remove_tree(self.scratch)
            self.release_lock()
            for t in [rx] + self.tasks:
                t.cancel()

    async def _serve(self, loop, rx) -> int:
        ident = await loop.run_in_executor(None, job_identity, self.spec.get("gpu_lock") is not None)
        await self.tx.send_json(INFO, {"job": ident})
        t0 = time.monotonic()
        bad = await loop.run_in_executor(None, mismatched_inputs, self.spec.get("verify", []))
        recorded = await loop.run_in_executor(None, site_files, self.spec.get("record", []))
        await self.tx.send_json(INFO, {"inputs_checked": len(self.spec.get("verify", [])), "mismatches": bad,
                                       "site_files_sha256": recorded, "check_s": round(time.monotonic() - t0, 2)})
        if bad:
            return await self.refuse(EXIT_REFUSED, "inputs differ", "refused: the site's inputs differ from the shim "
                                     "machine's: " + "; ".join(bad))
        if self.stopping is not None:                    # the link ended before the server started
            await self.tx.send_json(EXIT, {"code": 0, "reason": f"not started: {self.stopping}"})
            return 0
        if self.spec.get("job_scratch"):
            try:
                swept = await loop.run_in_executor(None, self.make_scratch, self.spec["job_scratch"])
            except OSError as exc:
                return await self.refuse(EXIT_REFUSED, "job_scratch", f"refused: job_scratch: {exc}")
            await self.log(f"job folder {self.scratch or fill(self.spec['job_scratch']) + ' (there already: kept)'}"
                           + (f"; removed those of ended jobs: {', '.join(swept)}" if swept else ""))
        if self.spec.get("gpu_lock"):
            hold = SiteHold(Path(fill(self.spec["gpu_lock"])), {"what": f"simulator server of launch "
                                                                         f"{self.spec.get('launch_id')}"}, wait_s=0.0)
            try:
                hold.__enter__()
            except GpuBusy as exc:
                return await self.refuse(EXIT_NO_CAPACITY, "gpu lock", f"no capacity: {exc}")
            except OSError as exc:
                return await self.refuse(EXIT_REFUSED, "gpu lock", f"refused: the site's gpu_lock {hold.path}: "
                                         f"{type(exc).__name__}: {exc.strerror or exc}")
            self.hold = hold
            await self.log(f"holds the site's GPU lock {hold.path} for the server")
        try:
            await self.start_server()
        except OSError as exc:
            return await self.refuse(EXIT_REFUSED, "server start", f"refused: the server cannot start on this site "
                                     f"({type(exc).__name__}: {exc.strerror or exc}: {self.spec['argv'][0]})")
        await self.log(f"server pid {self.proc.pid} started on {socket.gethostname()} (job "
                       f"{os.environ.get('SLURM_JOB_ID')}): {' '.join(self.spec['argv'][1:4])}")
        if self.stopping is not None:                    # asked to stop while the server was being started
            self.tasks.append(asyncio.ensure_future(self.shutdown(self.stopping)))
        out = asyncio.ensure_future(self.pump_output())
        self.tasks += [asyncio.ensure_future(self.watch_ready()), asyncio.ensure_future(self.heartbeat_watch())]
        code = await self.exited                         # not proc.wait(): that also waits for its stdout to close
        code = code if code >= 0 else 128 - code         # killed by signal N: 128 + N, as a shell reports it
        for cid in list(self.channels):
            await self.close_channel(cid, notify=True)
        self.remove_server_files()
        released = self.release_lock()
        if released:
            await self.log(f"released the site's GPU lock {released}")
        # EXIT at once: the harness learns that the server is gone while its last console output (a child of the
        # server may still hold its stdout) and the job's folder are still being dealt with
        await self.tx.send_json(EXIT, {"code": code, "stopping": self.stopping, "wall": time.time()})
        try:
            await asyncio.wait_for(out, OUTPUT_DRAIN_S)  # the rest of its console output
        except asyncio.TimeoutError:
            pass
        await self.remove_scratch()                      # before this process ends: then Slurm ends the task
        return code


def sweep_scratch(parent: str, base: str) -> List[str]:
    """The folders ``parent/<base with {job} = N>`` of this user whose job N no longer runs (squeue, asked here; an
    answer that misses this very job is not trusted), removed; returns their names."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return []
    try:
        r = subprocess.run(["squeue", "-h", "-u", pwd.getpwuid(os.getuid()).pw_name, "-o", "%i"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    active = set(r.stdout.split())
    if r.returncode != 0 or job not in active:
        return []
    prefix, suffix = base.split(JOB)
    pattern = re.compile("^" + re.escape(prefix) + r"(\d+)" + re.escape(suffix) + "$")
    swept = []
    try:
        names = sorted(os.listdir(parent))
    except OSError:                                      # another job of ours just removed the empty parent
        return []
    for name in names:
        m = pattern.match(name)
        if not m or m.group(1) in active:
            continue
        path = os.path.join(parent, name)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
            shutil.rmtree(path, ignore_errors=True)
            swept.append(name)
    return swept


def remove_tree(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
    try:
        os.rmdir(os.path.dirname(path))                  # the per-user parent too, once nothing else is in it
    except OSError:
        pass


async def _main(link_out: int) -> int:
    reader, writer = await link.stdio_streams(link_out)
    try:
        return await Host(reader, writer).run()
    finally:
        try:
            writer.close()
        except Exception:  # noqa: BLE001 - exiting anyway
            pass


def main(link_out: Optional[int] = None) -> int:
    """The host's entry point (``plan.host_command``): the link on stdin and ``link_out``, the copy of stdout the
    command kept before it imported anything (stdout itself points at stderr, so nothing printed can corrupt the
    link). Without ``link_out`` it makes that copy here."""
    if link_out is None:
        link_out = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    return asyncio.run(_main(link_out))
