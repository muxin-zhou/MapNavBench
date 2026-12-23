"""Simulator interface: the seam between a navigation method and a simulator.

``Sim`` holds the five core calls (reset, capture_views, turn, walk, odometry); the harness's simulators
(``BackendSim``, ``SimClient``) add the extended calls (``EXTENDED_API``: turn_to, follow_segments, frame capture, the
odometry stream, the camera rig, capture during walks, the sim time). A method receives a ``method_view`` with the core
calls minus ``reset`` (``METHOD_API``), or ``method_view(sim, EXTENDED_API)`` with the extended calls too; never
``reset`` or an eval call. ``FOLLOWER_API`` adds the follower calls (``follow_path``, ``follower_info``) of the
simulator server's ``FollowerSim`` (``sim.followers``) and ``SimClient``.

Conventions (every implementation follows them)
- Odometry frame: REP-103. Origin = the base pose at ``reset``; x forward, y left, z up. ``OdomPose.yaw`` is in
  RADIANS, counter-clockwise positive, wrapped to (-pi, pi]; ``OdomPose.yaw_deg`` is the same angle in degrees
  (a property).
- ``turn(delta_yaw_deg)``: counter-clockwise positive, i.e. a positive delta turns LEFT. (A model's bearing is
  clockwise positive, so a method turns by ``-bearing``.)
- Views: ``Frame.bearing_deg`` is CLOCKWISE from the heading at the start of the capture (0 = ahead, 90 = right,
  180 = behind, 270 = left), the convention the prompts use for bearings. Default mode "rig" (owner decision
  2026-10-13: one 4-camera rig for all designs): 4 cameras (configurable list, e.g. 12 at 30 deg) captured in ONE
  simulator step, no turning, each on the ring the head camera sweeps when turning in place (same viewpoints).
  Mode "turn" (real-robot fallback only): 4 views by turning in place clockwise in 90 degree steps, then back to the
  starting heading; the true directions carry real turn error.
- Camera optical frame: x right, y down, z forward (OpenCV). ``Extrinsics.T_base_cam`` maps camera coordinates
  to the base footprint frame (x forward, y left, z up, origin on the ground below the trunk origin).
- Pitch: every ``pitch_deg`` is + = looking / nose DOWN.
- Depth: metres along the optical axis (z-depth); ``inf`` where nothing is hit. Depth is for the executor's
  safety stop and for methods that use it: ``capture_views``, ``capture_frame`` and ``capture_frames`` with
  ``with_depth=False`` leave it out (``Frame.depth`` None), so an RGB-only method does not receive depth images it
  never reads (over the socket: about 15 MB per stop).
- Times: simulated seconds since ``reset``. The simulator does not advance while a model call runs.
- The true pose is never part of this interface. It exists only on an evaluation-side wrapper
  (``mapnav_eval.score.EvalChannel``), never on the object a method holds. Oracle inputs (labelled oracle rows)
  come only through ``mapnav_eval.sim.oracle.OracleChannel``, a separate object.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

def wrap_deg(a: float) -> float:
    """Wrap an angle in degrees to (-180, 180]."""
    a = math.fmod(a, 360.0)
    if a <= -180.0:
        a += 360.0
    elif a > 180.0:
        a -= 360.0
    return a


# ONE episode-end exception (``mapnav_eval.episode_end``). Owner decision Q6: a rescue does not end the episode, but
# the ``max_rescues``-th rescue (3, every harness, capture_views included) ends it: ``EpisodeEnded("rescue_limit", ...)``.
from ..episode_end import END_RESCUE_LIMIT, EpisodeEnded  # noqa: E402


def yaw_to_bearing(yaw_deg: float) -> float:
    """Counter-clockwise yaw change (API convention) -> clockwise bearing (prompt convention)."""
    return -float(yaw_deg)


@dataclass(frozen=True)
class OdomPose:
    """A pose of the noisy odometry stream (the robot's own state estimate), with its sim timestamp.
    ``yaw`` is in RADIANS, counter-clockwise positive (REP-103), wrapped to (-pi, pi]; ``yaw_deg`` is the same angle in
    degrees, wrapped to (-180, 180]."""
    t: float
    x: float
    y: float
    yaw: float
    z: Optional[float] = None            # optional (SimConfig.odom_height_attitude): height change since reset (m)
    roll_deg: Optional[float] = None     # optional: IMU roll
    pitch_deg: Optional[float] = None    # optional: IMU pitch, + = nose down

    @property
    def yaw_deg(self) -> float:
        return wrap_deg(math.degrees(self.yaw))

    @classmethod
    def from_deg(cls, t: float, x: float, y: float, yaw_deg: float) -> "OdomPose":
        return cls(t=t, x=x, y=y, yaw=math.radians(wrap_deg(yaw_deg)))

    def as_dict(self) -> dict:
        d = {"t": round(self.t, 4), "x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw, 6),
             "yaw_deg": round(self.yaw_deg, 3), "yaw_convention": "rad, CCW+ (REP-103)"}
        for k in ("z", "roll_deg", "pitch_deg"):                 # the optional fields only when present
            if getattr(self, k) is not None:
                d[k] = round(getattr(self, k), 4)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "OdomPose":           # accepts "yaw" (radians) or "yaw_deg" (degrees)
        ex = {k: (None if d.get(k) is None else float(d[k])) for k in ("z", "roll_deg", "pitch_deg")}
        if d.get("yaw") is not None:
            return cls(float(d["t"]), float(d["x"]), float(d["y"]), float(d["yaw"]), **ex)
        return dataclasses.replace(cls.from_deg(float(d["t"]), float(d["x"]), float(d["y"]), float(d["yaw_deg"])), **ex)


@dataclass(frozen=True)
class Pose2D:
    """A pose in a simulator's world frame. Used to place the robot (episode side); never returned to a method."""
    x: float
    y: float
    yaw_deg: float
    z: Optional[float] = None        # ground height at (x, y); the Isaac backend needs it (start tables carry it)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics of one camera (pixels; pixel centres at integer coordinates, so cx = (W - 1) / 2)."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width=width, height=height, fx=f, fy=f, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0)

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.width / 2.0) / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.height / 2.0) / self.fy))

    def K(self) -> list[list[float]]:
        return [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]

    def as_dict(self) -> dict:
        d = asdict(self)
        d["hfov_deg"] = round(self.hfov_deg, 4)
        d["vfov_deg"] = round(self.vfov_deg, 4)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(int(d["width"]), int(d["height"]), float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]))


@dataclass(frozen=True)
class Extrinsics:
    """Camera pose on the robot: ``T_base_cam`` (4x4, row-major) maps optical-frame points to the base footprint."""
    T_base_cam: tuple
    camera_height_m: float    # height of the optical centre above level ground (robot calibration)
    pitch_deg: float          # + = looking down
    yaw_offset_deg: float     # camera yaw relative to the base heading, counter-clockwise +

    @classmethod
    def from_mount(cls, forward_m: float, height_m: float, pitch_deg: float = 0.0,
                   yaw_offset_deg: float = 0.0, left_m: float = 0.0, roll_deg: float = 0.0) -> "Extrinsics":
        """A camera whose optical centre is at (``forward_m``, ``left_m``, ``height_m``) in the base footprint frame,
        turned by ``yaw_offset_deg`` (counter-clockwise +), then pitched down by ``pitch_deg``, then rolled by
        ``roll_deg`` about its optical axis (+ = the image's right side down). The position is NOT rotated by the yaw:
        a camera on a ring states its own position (``sim.rig``)."""
        th, ps = math.radians(pitch_deg), math.radians(yaw_offset_deg)
        r_level = np.array([[0.0, 0.0, 1.0],      # base x  <- optical z
                            [-1.0, 0.0, 0.0],     # base y  <- -optical x
                            [0.0, -1.0, 0.0]])    # base z  <- -optical y
        # pitch down about the camera's right axis (optical x): the optical axis (0, 0, 1) becomes (0, sin th, cos th)
        r_pitch = np.array([[1.0, 0.0, 0.0],
                            [0.0, math.cos(th), math.sin(th)],
                            [0.0, -math.sin(th), math.cos(th)]])
        r_yaw = np.array([[math.cos(ps), -math.sin(ps), 0.0],
                          [math.sin(ps), math.cos(ps), 0.0],
                          [0.0, 0.0, 1.0]])
        r = r_yaw @ r_level @ r_pitch
        if roll_deg:
            # roll about the optical axis: optical x (right) turns toward optical y (down) for roll > 0
            ro = math.radians(roll_deg)
            r = r @ np.array([[math.cos(ro), -math.sin(ro), 0.0],
                              [math.sin(ro), math.cos(ro), 0.0],
                              [0.0, 0.0, 1.0]])
        t = np.array([forward_m, left_m, height_m], dtype=float)
        T = np.eye(4)
        T[:3, :3] = r
        T[:3, 3] = t
        return cls(T_base_cam=tuple(tuple(round(float(v), 9) for v in row) for row in T),
                   camera_height_m=float(height_m), pitch_deg=float(pitch_deg),
                   yaw_offset_deg=float(yaw_offset_deg))

    def matrix(self) -> np.ndarray:
        return np.array(self.T_base_cam, dtype=float)

    def as_dict(self) -> dict:
        return {"T_base_cam": [list(r) for r in self.T_base_cam], "camera_height_m": self.camera_height_m,
                "pitch_deg": self.pitch_deg, "yaw_offset_deg": self.yaw_offset_deg,
                "frame": "base_footprint (x fwd, y left, z up); optical (x right, y down, z fwd)"}

    @classmethod
    def from_dict(cls, d: dict) -> "Extrinsics":
        return cls(T_base_cam=tuple(tuple(float(v) for v in r) for r in d["T_base_cam"]),
                   camera_height_m=float(d["camera_height_m"]), pitch_deg=float(d["pitch_deg"]),
                   yaw_offset_deg=float(d["yaw_offset_deg"]))


@dataclass
class Frame:
    """One camera frame: RGB as rendered, metric depth, calibration and the odometry pose at capture."""
    camera_id: str
    t: float
    bearing_deg: float               # nominal clockwise bearing relative to the capture's reference heading
    rgb: np.ndarray                  # H x W x 3, uint8
    depth: np.ndarray | None         # H x W, float32 metres (z-depth), inf = no return
    intrinsics: Intrinsics
    extrinsics: Extrinsics
    odom_pose: OdomPose
    index: int = 0                   # running frame number of the run (file name in the run log)
    attitude_rp_deg: Optional[tuple] = None   # (roll, pitch) of the base from the IMU at capture; pitch + = down

    def meta(self) -> dict:
        """Everything but the pixel arrays (safe to log)."""
        return {"camera_id": self.camera_id, "t": round(self.t, 4), "bearing_deg": self.bearing_deg,
                "intrinsics": self.intrinsics.as_dict(), "extrinsics": self.extrinsics.as_dict(),
                "T_base_cam": [list(r) for r in self.extrinsics.T_base_cam],          # always in the metadata
                "camera_height_m": self.extrinsics.camera_height_m,
                "odom_pose": self.odom_pose.as_dict(), "rgb_shape": list(self.rgb.shape) if self.rgb is not None else None,
                "index": self.index, "attitude_rp_deg": self.attitude_rp_deg}


@dataclass(frozen=True)
class Payload:
    """One channel's reading (``sim.sensors``, ``mapnav.rig/2``): the channel (``<sensor>.<channel>``), its sensor
    kind, dtype and shape, the frame it is in (its sensor's id: the mount on the trunk) and the simulated time, with
    the raw array (``data``). What ``read_channels`` answers, one a channel; a camera's rgb and depth also still come
    as a ``Frame`` (``capture_*``, the views' path, which carries calibration, odometry and bearing too)."""
    channel: str
    kind: str
    dtype: str
    shape: tuple
    frame_id: str
    t_sim: float
    data: np.ndarray

    def meta(self) -> dict:
        """Everything but the array (safe to log)."""
        return {"channel": self.channel, "kind": self.kind, "dtype": self.dtype, "shape": list(self.shape),
                "frame_id": self.frame_id, "t_sim": round(self.t_sim, 4)}


@dataclass
class Views:
    """The views of one stop: one frame per rig camera, or 4 by turning in place."""
    frames: list[Frame]
    odom_ref: OdomPose               # odometry pose when the capture started; bearings are relative to its yaw
    t_start: float
    t_end: float
    mode: str = "rig"                # "rig" (N cameras, one sim step: the default) or "turn" (real-robot fallback)
    rescues: int = 0                 # falls rescued while turning in place for the views (each one is counted)
    turns: list = field(default_factory=list)   # the TurnReports of a turn-mode capture (3 + 1 back)

    def rgb(self) -> list[np.ndarray]:
        return [f.rgb for f in self.frames]


@dataclass(frozen=True)
class TurnReport:
    commanded_deg: float             # counter-clockwise +
    odom_turn_deg: float             # achieved turn by odometry (after settling)
    ending: str                      # done | timeout | fell
    sim_time_s: float
    rescued: bool = False

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "TurnReport":
        return cls(float(d["commanded_deg"]), float(d["odom_turn_deg"]), d["ending"], float(d["sim_time_s"]),
                   bool(d.get("rescued", False)))


@dataclass(frozen=True)
class WalkReport:
    commanded_m: float
    odom_distance_m: float           # straight-line odometry displacement from the walk's start
    net_turn_deg: float              # change of odometry yaw over the walk (counter-clockwise +)
    ending: str                      # done | blocked | stuck | fell | timeout
    blocked_at_m: float | None       # odometry distance where the safety stop ended the walk
    rescued: bool
    sim_time_s: float

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "WalkReport":
        return cls(float(d["commanded_m"]), float(d["odom_distance_m"]), float(d["net_turn_deg"]), d["ending"],
                   None if d.get("blocked_at_m") is None else float(d["blocked_at_m"]), bool(d["rescued"]),
                   float(d["sim_time_s"]))

    def text(self) -> str:
        """The text-only walk report for a reasoning model: odometry distance, net turn (as a clockwise bearing change,
        the prompts' convention), how it ended. No depth numbers."""
        turn_b = yaw_to_bearing(self.net_turn_deg)
        side = "right" if turn_b > 0 else "left"
        how = {"done": "completed", "stuck": "stuck (no progress)", "fell": "fell and was reset",
               "timeout": "timed out"}.get(self.ending, self.ending)
        if self.ending == "blocked":
            how = f"blocked after {self.blocked_at_m:.1f} m"
        return (f"walked {self.odom_distance_m:.1f} m of {self.commanded_m:.1f} m (odometry); "
                f"net turn {abs(turn_b):.0f} deg {side}; ended: {how}.")


@dataclass(frozen=True)
class SegmentReport:
    turn: TurnReport
    walk: WalkReport | None

    def as_dict(self) -> dict:
        return {"turn": self.turn.as_dict(), "walk": None if self.walk is None else self.walk.as_dict()}


@dataclass(frozen=True)
class FollowReport:
    """The outcome of ``follow_path`` (lengths and poses by ODOMETRY; never the true pose)."""
    follower: str
    waypoints: int                    # waypoints requested
    waypoints_reached: int            # waypoints passed or reached by the follower (all of them when ending "done")
    commanded_path_m: float           # polyline length from the start pose through the waypoints
    odom_path_m: float                # path length walked, by odometry
    odom_distance_m: float            # straight-line displacement, by odometry
    final_error_m: float              # odometry distance from the last waypoint when it ended
    net_turn_deg: float               # change of odometry yaw (counter-clockwise +)
    ending: str                       # a walk's: done | blocked | stuck | fell | timeout
    blocked_at_m: Optional[float]     # odometry path length where the safety stop ended it
    rescued: bool
    sim_time_s: float
    segments: Optional[list] = None   # the harness follower: its turn/walk reports (SegmentReport.as_dict())
    pieces: Optional[int] = None      # another follower: the pieces the path was followed in (FollowerSpec.pieces)

    def as_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "FollowReport":
        f = dict(d)
        for k in ("commanded_path_m", "odom_path_m", "odom_distance_m", "final_error_m", "net_turn_deg",
                  "sim_time_s"):
            f[k] = float(f[k])
        f["blocked_at_m"] = None if f.get("blocked_at_m") is None else float(f["blocked_at_m"])
        return cls(**f)

    def text(self) -> str:
        """A text report for a reasoning model (odometry only, no depth numbers), in the walk report's words."""
        how = {"done": "completed", "stuck": "stuck (no progress)", "fell": "fell and was reset",
               "timeout": "timed out"}.get(self.ending, self.ending)
        if self.ending == "blocked":
            how = f"blocked after {self.blocked_at_m:.1f} m"
        turn = yaw_to_bearing(self.net_turn_deg)
        return (f"followed {self.waypoints_reached} of {self.waypoints} waypoint(s): walked {self.odom_path_m:.1f} m "
                f"of a {self.commanded_path_m:.1f} m path (odometry), {self.final_error_m:.1f} m from the last "
                f"waypoint; net turn {abs(turn):.0f} deg {'right' if turn > 0 else 'left'}; ended: {how}.")


@dataclass(frozen=True)
class DoorReport:
    """The report of ``open_door`` (fw-27 (1), ``sim.doors``). What the method reads of an ``open_door`` call: whether a door opened, the refusal reason if not, the sim time
    it took (0 for the placeholder). No door id, no coordinate."""
    opened: bool
    reason: Optional[str]
    sim_time_s: float

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DoorReport":
        return cls(bool(d["opened"]), d.get("reason"), float(d.get("sim_time_s", 0.0)))


@runtime_checkable
class Sim(Protocol):
    """The core calls. Implemented by the harness's ``BackendSim`` and ``SimClient``."""

    def reset(self, start: Any, seed: int) -> None: ...
    def capture_views(self) -> Views: ...
    def turn(self, delta_yaw_deg: float) -> TurnReport: ...
    def walk(self, distance_m: float) -> WalkReport: ...
    def odometry(self) -> OdomPose: ...


class MethodSim(Protocol):
    """What a navigation method receives: the core calls minus ``reset`` (placing the robot is the episode's job)."""

    def capture_views(self) -> Views: ...
    def turn(self, delta_yaw_deg: float) -> TurnReport: ...
    def walk(self, distance_m: float) -> WalkReport: ...
    def odometry(self) -> OdomPose: ...


METHOD_API = ("capture_views", "turn", "walk", "odometry")
EXTENDED_API = METHOD_API + ("turn_to", "follow_segments", "capture_frame", "capture_frames", "odometry_stream",
                             "camera_rig", "set_walk_capture", "drain_walk_frames", "sim_time")
FOLLOWER_CALLS = ("follow_path", "follower_info")
FOLLOWER_API = EXTENDED_API + FOLLOWER_CALLS
# The declared channels of a mapnav.rig/2 rig (``sim.sensors``): method-privileged channels by name, one Payload each.
# Kept apart from EXTENDED_API (whose views are pinned); ``method_view(sim, EXTENDED_API + SENSOR_CALLS)`` adds it.
SENSOR_CALLS = ("read_channels",)
# The door action (fw-27 (1), ``sim.doors``): ``open_door()`` runs the body's door policy and answers a ``DoorReport``
# (whether a door opened, else why not). Kept apart from EXTENDED_API (whose views are pinned);
# ``method_view(sim, EXTENDED_API + DOOR_CALLS)`` adds it.
DOOR_CALLS = ("open_door",)
VIEW_CALLS = FOLLOWER_API + SENSOR_CALLS + DOOR_CALLS        # every call a method view may hold


class _MethodView:
    """A proxy exposing only the named calls. It keeps no ATTRIBUTE that leads back to the simulator object (the calls
    are closures): it guards against accidents, not introspection (a closure's cells still reach the object; see
    ``method_view``)."""

    __slots__ = VIEW_CALLS + ("_kind",)

    def __repr__(self) -> str:
        return f"<method view of {self._kind}>"


def method_view(sim: Sim, api: Sequence[str] = METHOD_API) -> MethodSim:
    """Wrap a simulator for a navigation method (a method never receives the simulator object itself).
    ``api=EXTENDED_API`` gives it the extended calls too, ``api=FOLLOWER_API`` the follower calls as well, and
    ``+ SENSOR_CALLS`` the rig's method channels (never ``reset`` or any eval call); a simulator without ``follow_path`` cannot give the follower calls (ValueError).

    The isolation guards against ACCIDENTS, not introspection: the view exposes only the named calls, but in the same
    process a determined method could still reach the wrapped object through closures or the garbage collector. The
    process boundary (``SimClient``: no truth or oracle accessor, tokens on the eval side) and the leak tests are what
    keep truth out of a method; the view keeps a method from calling a wrong method by mistake."""
    view = _MethodView()

    def _bind(name: str) -> Callable:
        fn = getattr(sim, name)

        def call(*args, **kwargs):
            return fn(*args, **kwargs)

        call.__name__ = name
        call.__qualname__ = f"MethodSim.{name}"
        call.__doc__ = getattr(fn, "__doc__", None)
        return call

    for name in api:
        if name not in VIEW_CALLS:
            raise ValueError(f"{name!r} is not a method-facing call")
        if name in FOLLOWER_CALLS + DOOR_CALLS and not callable(getattr(sim, name, None)):
            raise ValueError(f"{name!r}: {type(sim).__name__} has no follower calls; the follower API needs the "
                             "simulator server's FollowerSim or a SimClient")
        object.__setattr__(view, name, _bind(name))
    object.__setattr__(view, "_kind", type(sim).__name__)
    return view  # type: ignore[return-value]


def corridor_min_depth(depth: np.ndarray, intr: Intrinsics, extr: Extrinsics, width_m: float,
                       z_min_m: float, z_max_m: float, attitude_rp_deg: Optional[tuple] = None,
                       pivot_height_m: float = 0.0) -> float:
    """Minimum depth (metres) of the points that fall in the safety corridor ahead of the robot: |y| <= width/2,
    z_min <= z <= z_max in the base footprint frame, x ahead of the camera. ``inf`` when the corridor is empty.
    Generic: it back-projects any metric depth image with its intrinsics and extrinsics.
    With ``attitude_rp_deg`` (IMU roll, pitch + = down) the points are first levelled about a pivot at
    ``pivot_height_m`` (the trunk), so a pitching body does not move the ground into or out of the corridor."""
    h, w = depth.shape
    if (h, w) != (intr.height, intr.width):
        raise ValueError(f"depth {depth.shape} does not match intrinsics {intr.width}x{intr.height}")
    u = (np.arange(w, dtype=np.float64) - intr.cx) / intr.fx
    v = (np.arange(h, dtype=np.float64) - intr.cy) / intr.fy
    uu, vv = np.meshgrid(u, v)
    z = depth.astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    if not ok.any():
        return math.inf
    pc = np.stack([uu[ok] * z[ok], vv[ok] * z[ok], z[ok]], axis=0)
    T = extr.matrix()
    pb = T[:3, :3] @ pc + T[:3, 3:4]
    cam = T[:3, 3:4].copy()
    if attitude_rp_deg is not None:
        roll, pitch_down = (math.radians(a) for a in attitude_rp_deg)
        # body -> level: pitch down by p is a rotation of +p about +y; roll r about +x
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch_down), math.sin(pitch_down)
        Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        Rl = Ry @ Rx
        piv = np.array([[0.0], [0.0], [pivot_height_m]])
        pb = Rl @ (pb - piv) + piv
        cam = Rl @ (cam - piv) + piv
    cam_x = cam[0, 0]
    sel = (np.abs(pb[1]) <= width_m / 2.0) & (pb[2] >= z_min_m) & (pb[2] <= z_max_m) & (pb[0] > cam_x)
    if not sel.any():
        return math.inf
    return float(z[ok][sel].min())


__all__ = [
    "EpisodeEnded", "END_RESCUE_LIMIT", "wrap_deg", "yaw_to_bearing", "OdomPose", "Pose2D", "Intrinsics", "Extrinsics",
    "Frame", "Payload", "SENSOR_CALLS", "DOOR_CALLS", "DoorReport", "Views", "TurnReport", "WalkReport", "SegmentReport", "FollowReport", "Sim", "MethodSim", "METHOD_API",
    "EXTENDED_API", "FOLLOWER_API", "FOLLOWER_CALLS", "method_view", "corridor_min_depth",
]
