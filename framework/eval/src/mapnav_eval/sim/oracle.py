"""The oracle channel: labelled, logged access to a piece of truth.

API: constructor ``OracleChannel(enabled, source, log)``, the ``OracleSource`` protocol, read records
``{"event": "oracle_read", "channel", "t", "value"}``, ``OracleError``, ``instances_created``; the channel ``route``
gives a route as text, for symmetric oracle rows.

- An object SEPARATE from the simulator, OFF by default. It is created only when the run config names a channel
  (``make_oracle`` returns None otherwise), so with no channel enabled it does not exist in the runner's process.
- ``start_pose()``: the start pose in MAP coordinates ``{"fx", "fy", "heading_map_deg"}``, readable at t = 0 only
  (setting K). ``heading()``: the true map-frame heading now ("heading given" oracle rows). ``route()``: a route
  description as text, supplied by the eval side.
- For labelled upper-bound rows only (oracle-pose rows of every harness): ``pose()`` = the true pose now in map
  coordinates ``{fx, fy, heading_map_deg}`` plus, when the source knows the topology, ``nearest_node`` (the topology
  node nearest the true position by the scorer's rule, Euclidean in the world, nodes placed with the same warp) and
  ``nearest_node_rule``; ``goal()`` = the goal in map coordinates (eval-side data); ``map()`` = an oracle map payload
  (eval-side data, e.g. a path or a dict). The eval side supplies these through the source it builds:
  ``mapnav_eval.score.EvalChannel(sim).oracle_source(warp=..., topology=...)`` converts with the eval-side warp
  (``mapnav_eval.score.warp_model``: similarity AND piecewise levels), or, given the level's drawing, to where the
  drawing draws the pose (``mapnav_eval.score.drawing``, clean round W1b: a pose so told names how in
  ``carried``, which the read's log keeps and the method is never given: ``LOGGED_ONLY``), and reads the true pose
  through the logged oracle read only.
- ``heading_map_deg`` is degrees CLOCKWISE from the map image's up direction (image -y), in [0, 360).
- Every read is logged (``reads()``, and ``log`` if given); the enabled channels go into the episode record's
  ``ids.oracle_channels``.
- A method in its own process reads the channel through ``OracleRelay`` (the evaluation side serves it on a Unix
  socket for the life of the method; ``sim.client.OracleClient`` is the method's side): every read still goes through
  the channel, so it is labelled, logged and limited to the enabled channels.
- A source given the scorer's goal distance (``SimOracleSource.with_goal_distance``) adds it to ``pose()``
  (``goal_distance_m``, ``goal_rule``): the distance of the true position to the goal by the scorer's own rule,
  computed on the evaluation side from the same true-pose read. A source given the scorer's headline arrival test
  (``SimOracleSource.with_goal_arrival``, ``mapnav_eval.score.goal_arrival``) adds ``goal_distance_m``,
  ``goal_arrived`` (bool), ``goal_side`` ("own", "far", or None) and ``goal_rule`` from that one call.

The truth comes from an ``OracleSource``. ``SimOracleSource`` reads the harness simulator (in-process ``BackendSim`` or a
``ServerHandle`` launched with ``enable_oracle=True``) and converts with a ``world_to_map(x, y, yaw_deg)`` function that
the EVAL side builds from the warp (it must return ``{"fx", "fy", "heading_map_deg"}``, heading clockwise from the top
of the map image).
"""
from __future__ import annotations

from typing import Callable, Optional, Protocol, Sequence, Tuple

from ..run_config import ORACLE_CHANNELS


class OracleError(RuntimeError):
    pass


# What a source's map pose may carry for the evaluation's log alone: how a level's drawing carried it (O102). The read's
# log keeps it; the value a read returns (to the method, through the relay) does not.
LOGGED_ONLY = ("carried",)


def _told(value: dict) -> dict:
    return {k: v for k, v in value.items() if k not in LOGGED_ONLY}


class OracleSource(Protocol):
    def start_pose_map(self) -> dict: ...      # {"fx", "fy", "heading_map_deg"} at t = 0
    def heading_map_deg(self) -> float: ...     # true heading now, clockwise from the top of the map image
    def time(self) -> float: ...


class OracleChannel:
    instances_created = 0                       # a leak test can check that U runs never create one

    def __init__(self, enabled: Sequence[str], source: OracleSource, log: Optional[Callable[[dict], None]] = None):
        enabled = tuple(dict.fromkeys(enabled))
        if not enabled:
            raise OracleError("an oracle channel object exists only when a channel is enabled by name")
        unknown = [c for c in enabled if c not in ORACLE_CHANNELS]
        if unknown:
            raise OracleError(f"unknown oracle channels {unknown}; known: {ORACLE_CHANNELS}")
        self._enabled = enabled
        self._source = source
        self._reads: list = []
        self._log = log
        OracleChannel.instances_created += 1

    @property
    def enabled(self) -> tuple:
        return self._enabled

    def _record(self, channel: str, value) -> None:
        rec = {"event": "oracle_read", "channel": channel, "t": round(self._source.time(), 4), "value": value}
        self._reads.append(rec)
        if self._log is not None:
            self._log(rec)

    def _need(self, channel: str) -> None:
        if channel not in self._enabled:
            raise OracleError(f"oracle channel {channel!r} is not enabled in this run")

    def start_pose(self) -> dict:
        """Setting K: the start pose in map coordinates, at t = 0 only."""
        self._need("start_pose")
        if self._source.time() > 1e-9:
            raise OracleError("start_pose is given at t = 0 only (before the first primitive)")
        v = dict(self._source.start_pose_map())
        self._record("start_pose", v)
        return _told(v)

    def heading(self) -> float:
        """The true map-frame heading now (degrees clockwise from the top of the map image)."""
        self._need("heading")
        v = float(self._source.heading_map_deg())
        self._record("heading", round(v, 3))
        return v

    def route(self) -> str:
        """The route as text, supplied by the eval side (oracle-route rows only)."""
        self._need("route")
        fn = getattr(self._source, "route_text", None)
        if fn is None:
            raise OracleError("this oracle source has no route text")
        v = str(fn())
        self._record("route", v)
        return v

    def pose(self) -> dict:
        """Oracle rows only: the true pose now in map coordinates {fx, fy, heading_map_deg} (and what the source adds:
        the nearest node, the goal distance); the log keeps how a level's drawing carried it (``LOGGED_ONLY``)."""
        self._need("pose")
        v = dict(self._source.pose_map())
        self._record("pose", v)
        return _told(v)

    def goal(self) -> dict:
        """Oracle rows only: the goal in map coordinates (eval-side data, e.g. {fx, fy} of its front node)."""
        self._need("goal")
        v = dict(self._source.goal_map())
        self._record("goal", v)
        return v

    def map(self):
        """Oracle rows only: an oracle map payload supplied by the eval side (logged by its sha256, not inline)."""
        self._need("map")
        v = self._source.map_payload()
        import hashlib
        import json as _json
        self._record("map", {"sha256": hashlib.sha256(_json.dumps(v, sort_keys=True, default=str).encode()).hexdigest(),
                             "type": type(v).__name__})
        return v

    def reads(self) -> list:
        return list(self._reads)


def norm_heading(h: float) -> float:
    """Map heading in [0, 360) (clockwise from image up)."""
    v = float(h) % 360.0
    return 0.0 if v >= 360.0 else v


NEAREST_NODE_RULE = "scorer: topology node nearest to the true position (world, Euclidean)"


def nearest_node(x: float, y: float, nodes_world: dict) -> Optional[str]:
    """The scorer's rule (``mapnav_eval.node_rule``): the topology node nearest to (x, y), Euclidean in the world,
    first in topology order on a tie. ``nodes_world``: {node_id: (x, y)} in topology order."""
    from ..node_rule import nearest_node as rule
    return rule(nodes_world, (float(x), float(y)))[0]


class SimOracleSource:
    """``OracleSource`` over a harness simulator. ``sim`` is a ``BackendSim`` (``_oracle_true_pose``), a
    ``ServerHandle`` launched with ``enable_oracle=True``, or the oracle-only access ``score.EvalChannel.oracle_source``
    builds (no eval token); ``world_to_map(x, y, yaw_deg) -> {"fx", "fy", "heading_map_deg"}`` is built by the eval side
    from the warp; ``route_text``, ``goal_map`` and ``map_payload`` are eval-side data for the oracle rows that need
    them; ``nodes_world`` ({node_id: (x, y)}, the topology placed with the same warp) adds ``nearest_node`` to
    ``pose()`` (never to ``start_pose()``: setting K gives the start pose only); ``start_pose_map`` ({"fx", "fy",
    "heading_map_deg"}): the start pose ``start_pose()`` tells, setting K's pinned one, so that a labelled row told its
    start is shown the very pose a run in K is (None: the true pose at t = 0 through ``world_to_map``)."""

    def __init__(self, sim, world_to_map: Callable[[float, float, float], dict], route_text: Optional[str] = None,
                 goal_map: Optional[dict] = None, map_payload=None, nodes_world: Optional[dict] = None,
                 info: Optional[dict] = None, start_pose_map: Optional[dict] = None):
        self._sim = sim
        self._w2m = world_to_map
        self._start = None if start_pose_map is None else {
            "fx": float(start_pose_map["fx"]), "fy": float(start_pose_map["fy"]),
            "heading_map_deg": norm_heading(float(start_pose_map["heading_map_deg"]))}
        self._route = route_text
        self._goal = goal_map
        self._map = map_payload
        self._nodes_world = dict(nodes_world) if nodes_world else None
        self._goal_distance: Optional[Callable[[float, float], float]] = None
        self._goal_arrival: Optional[Callable[[float, float], Tuple[float, Optional[str], bool]]] = None
        self._goal_rule: Optional[str] = None
        self.info = dict(info or {})

    def with_goal_distance(self, distance: Callable[[float, float], float], rule: str) -> "SimOracleSource":
        """``pose()`` adds ``goal_distance_m``, ``distance(x, y)`` of the true position in the world (the caller's:
        the scorer's own rule, evaluation side), and ``goal_rule`` (its words); returns this source."""
        self._goal_distance, self._goal_arrival, self._goal_rule = distance, None, str(rule)
        return self

    def with_goal_arrival(self, arrival: Callable[[float, float], Tuple[float, Optional[str], bool]],
                          rule: str) -> "SimOracleSource":
        """``pose()`` adds ``goal_distance_m``, ``goal_arrived`` (bool) and ``goal_side`` ("own", "far", or None) from
        ``arrival(x, y)`` (the scorer's own headline arrival test, ``mapnav_eval.score.goal_arrival``), plus
        ``goal_rule`` (its words); returns this source."""
        self._goal_arrival, self._goal_distance, self._goal_rule = arrival, None, str(rule)
        return self

    def _pose(self) -> dict:
        if hasattr(self._sim, "_oracle_true_pose"):
            return self._sim._oracle_true_pose()
        return self._sim._oracle_call("oracle_true_pose")

    def _map_pose(self, p: dict) -> dict:
        m = self._w2m(p["x"], p["y"], p["yaw_deg"])
        out = {"fx": float(m["fx"]), "fy": float(m["fy"]), "heading_map_deg": norm_heading(m["heading_map_deg"])}
        if "carried" in m:                 # a level's drawing names how it told the pose (score.drawing, W1b)
            out["carried"] = dict(m["carried"])
        return out

    def pose_map(self) -> dict:
        """The true pose now in map coordinates, plus the scorer's nearest topology node (ONE true-pose read)."""
        p = self._pose()
        out = self._map_pose(p)
        if self._nodes_world:
            out["nearest_node"] = nearest_node(p["x"], p["y"], self._nodes_world)
            out["nearest_node_rule"] = NEAREST_NODE_RULE
        if self._goal_arrival is not None:
            d_m, side, ok = self._goal_arrival(p["x"], p["y"])
            out["goal_distance_m"] = float(d_m)
            out["goal_arrived"] = bool(ok)
            out["goal_side"] = side
            out["goal_rule"] = self._goal_rule
        elif self._goal_distance is not None:
            out["goal_distance_m"] = float(self._goal_distance(p["x"], p["y"]))
            out["goal_rule"] = self._goal_rule
        if "doors_opened" in p:            # a world with doors (fw-27 (1)): the ids opened so far
            out["doors_opened"] = list(p["doors_opened"])
        return out

    def start_pose_map(self) -> dict:
        return dict(self._start) if self._start is not None else self._map_pose(self._pose())

    def heading_map_deg(self) -> float:
        p = self._pose()
        return norm_heading(self._w2m(p["x"], p["y"], p["yaw_deg"])["heading_map_deg"])

    def goal_map(self) -> dict:
        if self._goal is None:
            raise OracleError("no goal was given to this oracle source")
        return dict(self._goal)

    def map_payload(self):
        if self._map is None:
            raise OracleError("no oracle map was given to this oracle source")
        return self._map

    def time(self) -> float:
        if hasattr(self._sim, "sim_time"):                 # simulated time is not truth: no oracle read needed
            return float(self._sim.sim_time())
        return float(self._sim._oracle_call("sim_time"))

    def route_text(self) -> str:
        if self._route is None:
            raise OracleError("no route text was given to this oracle source")
        return self._route


def make_oracle(run_config, source: OracleSource, log: Optional[Callable[[dict], None]] = None) -> Optional[OracleChannel]:
    """None when the run config names no channel (the default): the runner then has no oracle object at all."""
    if not run_config.oracle_channels:
        return None
    return OracleChannel(run_config.oracle_channels, source, log)


# The reads a method may ask the relay for: the channel's read methods (each refused unless its channel is enabled).
RELAY_READS = ("start_pose", "heading", "route", "pose", "goal", "map")


class OracleRelay:
    """Serves an ``OracleChannel`` on a Unix socket to a method in its own process, for as long as it is entered
    (EVALUATION SIDE: the runner enters it around the method of a labelled oracle row). A request is
    ``{"read": <channel>}`` in ``sim.rpc``'s framing; the reply ``{"ok": true, "value": ...}``, or ``{"ok": false,
    "error": ...}`` for a read the channel refuses (a channel the run did not enable, a source without that data) or
    an unknown read. Every read goes through the channel, so it is labelled and logged as any other. The socket is
    the caller's path, made readable and writable by its owner only, and removed on exit; connections are served
    one thread each, and one read is answered at a time (``answer``): a channel's source is not made for two threads
    at once (the simulator's client; a level's drawing, which keeps the last place it was asked)."""

    def __init__(self, oracle: OracleChannel, socket_path: str):
        import threading
        self.oracle, self.socket_path = oracle, str(socket_path)
        self._one_read = threading.Lock()
        self._server = None
        self._stop = None
        self._threads: list = []

    def __enter__(self) -> "OracleRelay":
        import os
        import socket
        import threading
        if os.path.lexists(self.socket_path):
            raise OracleError(f"the oracle relay's socket {self.socket_path} already exists")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(self.socket_path)
        os.chmod(self.socket_path, 0o600)
        server.listen(4)
        server.settimeout(0.2)
        self._server, self._stop = server, threading.Event()
        self._threads = [threading.Thread(target=self._accept, daemon=True, name="oracle-relay")]
        self._threads[0].start()
        return self

    def _accept(self) -> None:
        import socket
        import threading
        while not self._stop.is_set():
            try:
                conn, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            worker = threading.Thread(target=self._serve, args=(conn,), daemon=True, name="oracle-relay-conn")
            self._threads.append(worker)
            worker.start()

    def answer(self, request) -> dict:
        """The reply to one request (see the class text). The channel is read under the relay's lock, so that two
        connections' reads never overlap in it."""
        read = request.get("read") if isinstance(request, dict) else None
        if read not in RELAY_READS:
            return {"ok": False, "error": f"unknown oracle read {read!r}; the reads: {list(RELAY_READS)}"}
        with self._one_read:
            try:
                return {"ok": True, "value": getattr(self.oracle, read)()}
            except OracleError as exc:
                return {"ok": False, "error": str(exc)}

    def _serve(self, conn) -> None:
        """One connection: wait for a request (polling the stop), read it whole, answer it."""
        import select
        from . import rpc
        conn.settimeout(30.0)                  # a request that started arriving is read whole
        with conn:
            while not self._stop.is_set():
                if not select.select([conn], [], [], 0.2)[0]:
                    continue
                try:
                    request = rpc.recv(conn)
                    rpc.send(conn, self.answer(request))
                except (EOFError, ConnectionError, OSError, ValueError):
                    return

    def __exit__(self, *exc) -> bool:
        import os
        self._stop.set()
        self._server.close()
        for thread in self._threads:
            thread.join(timeout=2.0)
        if os.path.lexists(self.socket_path):
            os.unlink(self.socket_path)
        return False
