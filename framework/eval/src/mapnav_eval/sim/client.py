"""``SimClient``: the simulator API (``Sim`` and the extended calls) over the simulator server's socket, plus the
follower calls (``follow_path``, ``follower_info``). It is what a navigation method holds when the simulator runs in
another process (always the case for Isaac: Python 3.11 env, GPU lock). It has no truth accessor and no oracle
accessor. ``OracleClient`` is a labelled oracle row's method side of the evaluation side's relay
(``sim.oracle.OracleRelay``): it reads only what the run's enabled oracle channels give, each read logged there.

This module is in the eval client (``mapnav_eval.layers``): it imports only the API types, the wire and rpc
codecs and the episode-end types. The evaluation side starts a server with ``sim.launch.launch_server`` and keeps the
``ServerHandle`` (the tokens); the method gets ``handle.client()`` (or ``method_view(handle.client())``).

Errors:
- ``SimError``: an error REPLY from a live server (class C: e.g. an adapter's bad call);
- ``SimCrashed(SimError)``: the server crashed (class D): the connection lost during the episode (a ``ConnectionError``
  such as "peer closed the connection" from ``rpc``, a broken pipe, EOF), or at start-up the server exited, or was
  not ready in time. The client polls the server process for its exit status (a bounded wait, ``crash_wait_s``),
  writes the crash to the server log and to the run's ``sim_log.jsonl``, and raises ``SimCrashed(msg, exit_status,
  log_path)``; ``ServerHandle.crashes`` lists what its clients saw;
- ``SimRefused(SimError)``: the server REFUSED its configuration at start-up (its exit status
  ``sim.launch.EXIT_SERVER_REFUSED``,
  e.g. a comparison run without the out-of-area rule): a configuration error, class C, not a crash.
"""
from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

from . import rpc, wire
from ..episode_end import SpawnFailed
from .api import (DoorReport, EpisodeEnded, Extrinsics, FollowReport, Frame, Intrinsics, OdomPose, Pose2D, SegmentReport,
                  TurnReport, Views, WalkReport)

CRASH_OP = "sim_crashed"     # the op of the line a client writes into a run's sim_log.jsonl when it loses the server
CRASH_WAIT_S = 30.0          # bounded wait for a lost server's exit status
_LOST_ERRNOS = {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED, errno.ENOTCONN, errno.ESHUTDOWN}


class SimError(RuntimeError):
    """An error reply from a LIVE simulator server: class C (e.g. an adapter's bad call)."""


class SimCrashed(SimError):
    """The simulator server crashed (class D): the connection to it was lost during the episode
    (``phase`` "episode"; "connect" when a client could not reach it), or at start-up it exited, or was not ready in
    time (``phase`` "startup"). ``exit_status``: the server process's exit status (None when it was still running after
    the bounded wait, or when the client holds no process handle); ``log_path``: the server log; ``call``: the request
    in flight."""
    failure_class = "D"

    def __init__(self, msg: str = "", exit_status: Optional[int] = None, log_path: Optional[str] = None, *,
                 phase: str = "episode", call: Optional[str] = None, run_id: Optional[str] = None):
        self.msg = str(msg or "simulator server lost")
        self.exit_status = exit_status
        self.log_path = None if log_path is None else str(log_path)
        self.phase, self.call, self.run_id = phase, call, run_id
        super().__init__(self.msg)

    @property
    def problems(self) -> List[str]:
        out = [f"phase: {self.phase}"] + ([f"during: {self.call}"] if self.call else [])
        out.append("server exit status: " + (str(self.exit_status) if self.exit_status is not None else
                                             "unknown (still running after the bounded wait, or no process handle)"))
        return out + ([f"server log: {self.log_path}"] if self.log_path else [])

    def as_dict(self) -> dict:
        return {"msg": self.msg, "exit_status": self.exit_status, "log_path": self.log_path, "phase": self.phase,
                "call": self.call, "run_id": self.run_id, "failure_class": self.failure_class}

    def __reduce__(self):
        return (type(self), (self.msg, self.exit_status, self.log_path),
                {"phase": self.phase, "call": self.call, "run_id": self.run_id})


class SimRefused(SimError):
    """The simulator server REFUSED its configuration at start-up (exit status ``sim.launch.EXIT_SERVER_REFUSED``): a configuration
    error of the run (class C), not a crash."""

    def __init__(self, msg: str = "", exit_status: Optional[int] = None, log_path: Optional[str] = None):
        self.msg, self.exit_status, self.log_path = str(msg or "simulator server refused its configuration"), \
            exit_status, None if log_path is None else str(log_path)
        super().__init__(self.msg)

    def __reduce__(self):
        return (type(self), (self.msg, self.exit_status, self.log_path))


def exit_info(path: Optional[str]) -> Optional[dict]:
    """What a remote site's shim recorded in ``path`` (``EXIT_SUFFIX``): the server's exit ``status`` and, once its
    final copy-back has run, ``copy_back`` ({"complete": bool, "detail": ...}); None (no record yet, or no site)."""
    if not path:
        return None
    try:
        with open(path) as f:
            record = json.load(f)
        int(record["status"])
        return record
    except (OSError, ValueError, KeyError, TypeError):
        return None


def exit_record(path: Optional[str]) -> Optional[int]:
    """The server's exit status a remote site's shim recorded in ``path`` (``EXIT_SUFFIX``), or None (no record yet,
    or no site)."""
    record = exit_info(path)
    return None if record is None else int(record["status"])


def log_line(log_path: Optional[str], text: str) -> None:
    if not log_path:
        return
    try:
        with open(log_path, "a") as f:
            f.write(f"\n[mapnav_eval.sim.client {time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {text}\n")
    except OSError:
        pass


class ServerProbe:
    """What a client of an eval-side ``ServerHandle`` may know of the server PROCESS: whether and how it exited and
    where its log is (``SimCrashed``); never the tokens. ``crashes``: what the clients saw (eval side). A server on a
    remote site has exited once its shim recorded the status (``exit_file``), although the shim lives on for its final
    copy-back."""
    __slots__ = ("_proc", "log_path", "wait_s", "crashes", "exit_file")

    def __init__(self, proc: subprocess.Popen, log_path: Optional[str], wait_s: float = CRASH_WAIT_S,
                 exit_file: Optional[str] = None):
        self._proc, self.log_path, self.wait_s, self.crashes = proc, log_path, float(wait_s), []
        self.exit_file = exit_file

    def status_now(self) -> Optional[int]:
        """The server's exit status if it has exited, else None; never waits."""
        rc = self._proc.poll()
        return rc if rc is not None else exit_record(self.exit_file)

    def exited(self) -> bool:
        return self.status_now() is not None

    def exit_status(self) -> Optional[int]:
        """The exit status, waiting at most ``wait_s``; None if the server is still running."""
        deadline = time.monotonic() + max(0.0, self.wait_s)
        while True:
            rc = self.status_now()
            if rc is not None or time.monotonic() >= deadline:
                return rc
            try:
                return self._proc.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass

    def record(self, exc: "SimCrashed") -> None:
        self.crashes.append(exc.as_dict())
        log_line(self.log_path, f"SimCrashed (class D): {exc.msg}")


class Connection:
    def __init__(self, sock_path: str, connect_timeout_s: float = 30.0, probe: Optional[ServerProbe] = None,
                 on_lost=None):
        self.probe, self.on_lost = probe, on_lost
        t0 = time.time()
        while True:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                self.sock.connect(sock_path)
                break
            except (FileNotFoundError, ConnectionRefusedError) as e:
                self.sock.close()
                if probe is not None and (probe.exited() or time.time() - t0 > connect_timeout_s):
                    raise self._lost("connect", e) from e       # the server is gone: a crash
                if time.time() - t0 > connect_timeout_s:
                    raise
                time.sleep(0.2)

    def _lost(self, call: str, cause: BaseException) -> "SimCrashed":
        """The server is gone: poll its exit status (bounded), log it, and return the ``SimCrashed``."""
        status = None if self.probe is None else self.probe.exit_status()
        log_path = None if self.probe is None else self.probe.log_path
        what = "could not reach the simulator server" if call == "connect" else \
            f"connection to the simulator server lost during {call!r}"
        exc = SimCrashed(f"{what} ({type(cause).__name__}: {cause}); server exit status "
                         f"{status if status is not None else 'unknown'}" + (f" (log: {log_path})" if log_path else ""),
                         status, log_path, phase="connect" if call == "connect" else "episode", call=call)
        if self.on_lost is not None:
            self.on_lost(exc)
        if self.probe is not None:
            self.probe.record(exc)
        return exc

    def call(self, method: str, tokens: Optional[dict] = None, **args):
        req = {"method": method, "args": args}
        if tokens:
            req.update(tokens)
        try:
            rpc.send(self.sock, req)
            rep = rpc.recv(self.sock)
        except (ConnectionError, EOFError) as e:              # "peer closed the connection", broken pipe, reset
            raise self._lost(method, e) from e
        except OSError as e:
            if e.errno in _LOST_ERRNOS:
                raise self._lost(method, e) from e
            raise
        if not rep.get("ok"):
            if rep.get("episode_ended"):                      # the episode ended (owner decision Q6): the shared type
                raise EpisodeEnded.from_dict(rep["episode_ended"])
            if rep.get("spawn_failed"):                       # class-D infrastructure failure: the episode never ran
                raise SpawnFailed.from_dict(rep["spawn_failed"])
            raise SimError(rep.get("error", "unknown simulator error"))
        return rep["result"]

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class SimClient:
    """Implements ``mapnav_eval.sim.api.Sim`` and the extended calls (``EXTENDED_API``) over the socket. A lost
    connection raises ``SimCrashed`` (class D), logged to the server log and the run's ``sim_log.jsonl``;
    ``ServerHandle.client()`` gives the client the server's exit status (``probe``). ``rpc_timeout_s``: the longest
    wait for one reply (None: no limit); a reply that takes longer raises ``TimeoutError``."""

    def __init__(self, sock_path: str, connect_timeout_s: float = 30.0, probe: Optional[ServerProbe] = None,
                 rpc_timeout_s: Optional[float] = None):
        self.run_id: Optional[str] = None
        self.run_dir: Optional[str] = None
        self._c = Connection(sock_path, connect_timeout_s, probe=probe, on_lost=self._log_lost)
        if rpc_timeout_s is not None:
            self._c.sock.settimeout(rpc_timeout_s)

    def _log_lost(self, exc: SimCrashed) -> None:
        exc.run_id = self.run_id
        run_dir = self.run_dir
        if run_dir and os.path.isdir(run_dir) and not os.path.islink(run_dir):     # the run folder: no eval-side path
            try:                                                  # appended in place, never through a link
                fd = os.open(os.path.join(run_dir, "sim_log.jsonl"),
                             os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
                with os.fdopen(fd, "a") as f:
                    f.write(json.dumps({"op": CRASH_OP, "wall": round(time.time(), 3), "failure_class": "D",
                                        "phase": exc.phase, "call": exc.call, "exit_status": exc.exit_status,
                                        "run_id": exc.run_id}) + "\n")
            except OSError:
                pass

    def reset(self, start, seed: int, run_id: Optional[str] = None, run_meta: Optional[dict] = None) -> None:
        st = ({"x": start.x, "y": start.y, "yaw_deg": start.yaw_deg, "z": start.z} if isinstance(start, Pose2D)
              else str(start))
        r = self._c.call("reset", start=st, seed=int(seed), run_id=run_id, run_meta=run_meta)
        self.run_id, self.run_dir = r["run_id"], r["run_dir"]

    def capture_views(self, with_depth: bool = True) -> Views:
        """The views of one stop; ``with_depth=False`` for an RGB-only method (no depth crosses the socket: about
        15 MB per stop with the 4-camera rig)."""
        return wire.views_in(self._c.call("capture_views", with_depth=bool(with_depth)))

    def capture_frame(self, camera_id: Optional[str] = None, with_depth: bool = True) -> Frame:
        """One camera's frame (default: the rig's first camera)."""
        return wire.frame_in(self._c.call("capture_frame", camera_id=camera_id, with_depth=bool(with_depth)))

    def capture_frames(self, camera_ids: Sequence[str], with_depth: bool = True) -> List[Frame]:
        return [wire.frame_in(d) for d in self._c.call("capture_frames", camera_ids=list(camera_ids),
                                                        with_depth=bool(with_depth))]

    def read_channels(self, channels: Sequence[str]) -> list:
        """One ``Payload`` per named method channel of the rig (``sim.sensors``), in the order asked."""
        return [wire.payload_in(d) for d in self._c.call("read_channels", channels=list(channels))]

    def turn(self, delta_yaw_deg: float) -> TurnReport:
        return TurnReport.from_dict(self._c.call("turn", delta_yaw_deg=float(delta_yaw_deg)))

    def turn_to(self, yaw_odo_deg: float) -> TurnReport:
        return TurnReport.from_dict(self._c.call("turn_to", yaw_odo_deg=float(yaw_odo_deg)))

    def walk(self, distance_m: float) -> WalkReport:
        return WalkReport.from_dict(self._c.call("walk", distance_m=float(distance_m)))

    def open_door(self) -> DoorReport:
        """The door action (``sim.doors``, fw-27 (1)): whether the body's door policy opened a door, else why not."""
        return DoorReport.from_dict(self._c.call("open_door"))

    def follow_segments(self, segments: Sequence[Tuple[float, float]]) -> List[SegmentReport]:
        return wire.segments_in(self._c.call("follow_segments", segments=[[float(a), float(b)] for a, b in segments]))

    def follow_path(self, waypoints: Sequence[Sequence[float]], final_yaw_deg: Optional[float] = None) -> FollowReport:
        """Walk through ``waypoints`` [[x, y], ...] (odometry frame, metres) with the server's follower, then face
        ``final_yaw_deg`` (odometry yaw) when given (``sim.followers.sim.FollowerSim.follow_path``)."""
        return FollowReport.from_dict(self._c.call(
            "follow_path", waypoints=[[float(x), float(y)] for x, y in waypoints],
            final_yaw_deg=None if final_yaw_deg is None else float(final_yaw_deg)))

    def follower_info(self) -> dict:
        """The server's follower: its name, resolved constants, code identity and whether it is the default."""
        return self._c.call("follower_info")

    def odometry(self) -> OdomPose:
        return OdomPose.from_dict(self._c.call("odometry"))

    def odometry_stream(self, since_t: Optional[float] = None) -> List[OdomPose]:
        return [OdomPose.from_dict(d) for d in self._c.call("odometry_stream", since_t=since_t)]

    def camera_rig(self) -> Dict[str, Tuple[Intrinsics, Extrinsics]]:
        return {k: (Intrinsics.from_dict(v["intrinsics"]), Extrinsics.from_dict(v["extrinsics"]))
                for k, v in self._c.call("camera_rig").items()}

    def set_walk_capture(self, every_s: Optional[float], camera_ids: Sequence[str] = ()) -> None:
        """Frames every ``every_s`` simulated seconds during walks (default cameras: the rig's first); None: off."""
        self._c.call("set_walk_capture", every_s=every_s, camera_ids=list(camera_ids))

    def drain_walk_frames(self) -> List[Frame]:
        return [wire.frame_in(d) for d in self._c.call("drain_walk_frames")]

    def sim_time(self) -> float:
        return float(self._c.call("sim_time"))

    def run_log(self) -> List[dict]:
        return self._c.call("run_log")

    def info(self) -> dict:
        """The server's public description of itself (``sim.public.info``: the robot-side part; no stage, world rung,
        weather, light, loaded identity, spawn pre-check or plug-in). The full one is the evaluation side's
        (``ServerHandle.eval_info``)."""
        return self._c.call("info")

    def close(self) -> None:
        """Disconnect (the server keeps running; ``ServerHandle.stop()`` ends it)."""
        self._c.close()


class OracleReadRefused(RuntimeError):
    """The evaluation side's oracle relay refused a read (a channel the run did not enable, data its source does not
    hold, an unknown read): its message."""


class OracleClient:
    """A labelled oracle row's method side of the evaluation side's oracle relay (``sim.oracle.OracleRelay``) on its
    Unix socket (the method's ``--oracle-socket``): ``read(channel)`` is the channel's read (``start_pose``,
    ``heading``, ``route``, ``pose``, ``goal``, ``map``), labelled and logged there; a refused read raises
    ``OracleReadRefused``. It holds no token and reaches nothing but the relay."""

    def __init__(self, sock_path: str, connect_timeout_s: float = 30.0, rpc_timeout_s: float = 60.0):
        t0 = time.time()
        while True:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                self.sock.connect(str(sock_path))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                self.sock.close()
                if time.time() - t0 > connect_timeout_s:
                    raise
                time.sleep(0.2)
        self.sock.settimeout(rpc_timeout_s)

    def read(self, channel: str):
        rpc.send(self.sock, {"read": channel})
        reply = rpc.recv(self.sock)
        if not reply.get("ok"):
            raise OracleReadRefused(reply.get("error") or f"oracle read {channel!r} refused")
        return reply["value"]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
