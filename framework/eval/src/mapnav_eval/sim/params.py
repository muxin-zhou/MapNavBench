"""Executor, odometry-noise, camera and robot parameters: ONE setting for every harness.

The values were measured on the Go2 in Isaac Sim (area C, policy model_2298) and decided by the owner on 2026-10-13.
Every run logs them (``SimConfig.as_dict``). The method's cameras are a rig (``sim.rig``: data, chosen per run; the
default rig is today's four cameras), and the walk's stop reads the depth of its level forward camera (owner decision
O69: ``Rig.stop_camera``, ``stop_camera_problems``). Implementation details (gains, settle time) are logged too.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

from .. import paths as _paths


@dataclass(frozen=True)
class ExecutorParams:
    # Turn: yaw-rate command to the velocity policy, done when the odometry yaw error is <= tol; timeout.
    turn_max_rate_rad_s: float = 1.0
    turn_tol_deg: float = 3.0
    turn_stop_deg: float = 0.5            # the controller drives to |err| <= this (<= tol) before standing: the Go2
                                          # rotates back 1.5-3 deg once a turn stops, so aim at the target
    turn_timeout_s: float = 15.0
    turn_gain_per_s: float = 2.0          # P gain on the odometry yaw error (rad/s per rad)
    turn_min_rate_rad_s: float = 0.4      # smallest commanded rate while the error is above tolerance: the Go2
                                          # policy (model_2298) barely turns below ~0.2 rad/s (0.15 -> 0.05 true)
    turn_stall_s: float = 1.0             # no yaw progress for this long while commanding = a stall
    turn_stall_progress_deg: float = 1.0  # progress needed to reset the stall timer
    turn_stall_rest_s: float = 0.5        # on a stall, stand (zero command) this long, then retry ...
    turn_stall_rate_step: float = 0.1     # ... with the rate floor raised by this (reset after an overshoot)
    turn_recheck: bool = False            # owner decision Q11: done at <= 3 deg by odometry, reported after settling
                                          # (a re-check after settling limit-cycles on the Go2 until the timeout)
    # Walk: forward command with heading hold on odometry yaw, done at the odometry distance.
    walk_speed_m_s: float = 0.6
    walk_timeout_extra_s: float = 10.0    # timeout = 2 * l / v + extra
    walk_min_m: float = 0.15              # the shortest walk the executor accepts
    walk_max_m: float = 40.0
    heading_hold_gain_per_s: float = 1.5
    heading_hold_max_rate_rad_s: float = 0.5
    heading_target_max_dev_deg: float = 15.0  # a walk holds the last turn's target if within this, else its start yaw
    walk_slowdown_m: float = 0.0          # 0 = constant speed to the end; > 0 ramps the speed down
    # Safety stop (stop-only; owner decision O65: a walk stops, not the trip): depth corridor ahead, at a fixed rate,
    # in the depth of the rig's level forward camera (owner decision O69).
    safety_enabled: bool = True           # False only where a body requires it (the carrier bodies, whose
                                          # refused move is the stop) or in diagnostics
    safety_rate_hz: float = 10.0
    safety_corridor_width_m: float = 0.3   # owner decision O72: the width the point controller's look-ahead checked
                                           # with the 0.10 m box the point had then, 2 x (0.05 + 0.10) m
    safety_z_min_m: float = 0.24           # owner decision O72: the height of that box, its ground clearance
    safety_z_max_m: float = 0.43           # (0.2395 m) and top (0.4252 m), rounded, in place of the Go2's 0.20 and 0.5
    safety_stop_depth_m: float = 0.6
    safety_consecutive: int = 2
    safety_attitude_correction: bool = True   # level the points with the IMU roll/pitch (pivot = trunk)
    # Stuck and fell.
    stuck_window_s: float = 3.0
    stuck_min_progress_m: float = 0.1
    fell_height_frac: float = 0.6
    fell_tilt_deg: float = 45.0
    nominal_base_height_m: float = 0.31   # trunk above the ground (model_2298, measured 0.307 m median)
    # Settling after a primitive (the robot stands still before reporting).
    settle_s: float = 0.4
    rescue_snapshot_period_s: float = 1.0  # rescue restores the last stable pose at least this old
    rescue_stand_s: float = 1.0            # standing time after a rescue
    max_rescues: int = 3                   # owner decision Q6: the 3rd rescue of an episode ends it ("rescue_limit")

    def walk_timeout_s(self, distance_m: float) -> float:
        return 2.0 * distance_m / self.walk_speed_m_s + self.walk_timeout_extra_s

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OdometryNoise:
    """The DECLARED odometry noise model, drawn once per run from the run's own seed."""
    scale_sigma: float = 0.02                 # distance scale error ~ N(0, 2 %)
    yaw_rw_deg_per_sqrt_s: float = 0.5        # yaw random walk
    yaw_bias_sigma_deg_s: float = 0.05        # per-run yaw-rate bias ~ N(0, 0.05 deg/s)
    enabled: bool = True                      # False only where a body requires it (bodies: point, owner decision O76,
                                              # whose odometer then reads the true motion) or in diagnostics

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CameraConfig:
    """One camera on the robot, as the simulator builds it (``sim.rig``: rigs are data, the default rig holds today's
    four cameras). The mount is the optical centre relative to the TRUNK origin: ``forward_m`` + ahead, ``left_m`` +
    left, ``mount_up_m`` + up; ``yaw_offset_deg`` counter-clockwise +, ``pitch_deg`` + looking down, ``roll_deg`` + the
    image's right side down (yaw, then pitch, then roll). ``height_m`` is the calibration: the optical centre above
    level ground. Intrinsics: a centred pinhole of ``hfov_deg``, or the full pinhole ``fx, fy, cx, cy`` when given
    (``hfov_deg`` then follows from ``fx``)."""
    camera_id: str = "front"
    width: int = 1280
    height: int = 720
    hfov_deg: float = 90.0
    pitch_deg: float = 0.0                    # + = looking down
    forward_m: float = 0.345                  # ahead of the trunk origin (decision DB5, owner, 2026-10-13)
    mount_up_m: float = 0.0                   # above the trunk origin (DB5: level with it)
    height_m: float = 0.325                   # calibration: optical centre above level ground. Measured 0.326 m mean
                                              # while walking (Isaac, area C, model_2298), 0.322 m standing
    rgb: bool = True
    depth: bool = True
    near_clip_m: float = 0.02
    far_clip_m: float = 2000.0
    yaw_offset_deg: float = 0.0               # camera yaw on the robot, counter-clockwise +
    left_m: float = 0.0                       # left of the trunk origin
    roll_deg: float = 0.0                     # + = the image's right side down
    fx: Optional[float] = None                # full pinhole intrinsics (pixels); None: the centred pinhole of hfov_deg
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CameraConfig":
        return cls(**d)

    def render_key(self) -> tuple:
        """What the rendered camera depends on."""
        return (self.camera_id, self.width, self.height, self.hfov_deg, self.pitch_deg, self.forward_m, self.mount_up_m,
                self.height_m, self.yaw_offset_deg, self.rgb, self.depth, self.near_clip_m, self.far_clip_m,
                self.left_m, self.roll_deg, self.fx, self.fy, self.cx, self.cy)

    @property
    def vfov_deg(self) -> float:
        if self.fy is not None:
            return math.degrees(2.0 * math.atan((self.height / 2.0) / self.fy))
        return math.degrees(2.0 * math.atan(math.tan(math.radians(self.hfov_deg) / 2.0) * self.height / self.width))


def stop_camera_problems(config: "SimConfig") -> list:
    """Why the walk's stop cannot run on this setting (empty list: it can). It reads the depth of the rig's level
    forward camera (owner decision O69, ``Rig.stop_camera``), so a rig without one is refused, in every run, while the
    stop is on (``ExecutorParams.safety_enabled``)."""
    if not config.executor.safety_enabled or config.rig.stop_camera is not None:
        return []
    return [f"the rig {config.rig.name!r} has no level forward camera with depth (yaw 0, pitch 0, roll 0) for the "
            "walk's stop to read (owner decision O69)"]


GO2_LOCAL = _paths.GO2_USD      # owner decision Q14: a local copy (MANIFEST.tsv), from MAPNAV_GO2_USD (None: not set)


@dataclass(frozen=True)
class RobotConfig:
    """Locomotion stack (disclosed, not a method input): the Go2 policy and its contact settings."""
    policy_path: Optional[str] = _paths.GO2_POLICY  # MAPNAV_GO2_POLICY, else the repository's copy
    policy_sha256: str = "1c9007dc71e8d5e2f4050204eea2f8d62e996fc89195619d9697aa74dbf8bc2f"
    go2_usd: Optional[str] = GO2_LOCAL              # the local copy (owner decision Q14); None: not set
    go2_usd_sha256: str = "ba171c972b987d8c8fb7157ccad2ba9c0c1fed105755d2d8af46bef96cc11c6d"
    terrain_friction: Optional[float] = 1.0
    robot_friction: Optional[Tuple[float, float]] = (0.8, 0.6)
    physics_dt: float = 0.005
    decimation: int = 4

    def as_dict(self) -> dict:
        d = asdict(self)
        d["robot_friction"] = None if self.robot_friction is None else list(self.robot_friction)
        return d


# Owner decisions recorded in every run.json (Q11-Q14 "Accept all six", 2026-10-13; one hardware setting; the stop's
# corridor: O72, in place of Q9 and Q10).
USER_DECISIONS = {
    "O72_safety_z_min_m": 0.24, "O72_safety_z_max_m": 0.43, "O72_safety_corridor_width_m": 0.3,
    "safety_stop_depth_m": 0.6,
    "Q11_turn_done": "<= 3 deg by odometry, reported after settling",
    "Q12_method_camera": "1280x720, HFOV 90 deg, level, RGB-D on every camera of the default rig",
    "Q13_episode_isolation": "a fresh simulator PROCESS per episode for test runs; re-spawn allowed for dev runs",
    "Q14_go2_asset": "a local copy (MAPNAV_GO2_USD), sha256 pinned in RobotConfig; S3 fallback off",
    "Q6_max_rescues": 3,
    "camera_rig": "rigs are data (sim.rig; owner request 2026-10-22, superseding 'one 4-camera rig for all' of "
                  "2026-10-13): every method in one result table shares one rig, any declared rig; the rig's sha256 "
                  "joins the row identity; the default rig is today's 4 cameras; the walk's stop reads the depth of "
                  "the rig's level forward camera (owner decision O69)",
    "omniverse_eula": "NVIDIA's Omniverse License Agreement accepted by the owner on 2026-10-13: the harness sets "
                      "OMNI_KIT_ACCEPT_EULA=YES for Isaac Sim",
}


def params_hash(*objs) -> str:
    """sha256 of the canonical JSON of parameter objects (for the run log)."""
    blob = json.dumps([o.as_dict() if hasattr(o, "as_dict") else o for o in objs], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _default_rig():
    from .rig import default_rig
    return default_rig()


@dataclass(frozen=True)
class SimConfig:
    """The simulator's setting: the executor, the odometry noise and the cameras (``rig``: a ``sim.rig.Rig``, the
    default rig unless the run names another)."""
    executor: ExecutorParams = field(default_factory=ExecutorParams)
    odom_noise: OdometryNoise = field(default_factory=OdometryNoise)
    rig: "object" = field(default_factory=_default_rig)
    odom_log_hz: float = 10.0
    truth_log_hz: float = 10.0
    odom_height_attitude: bool = False     # optional: OdomPose.z / roll_deg / pitch_deg (off: they stay None)

    @property
    def cameras(self) -> list:
        """Every camera the backend builds: the rig's."""
        return list(self.rig.cameras)

    def as_dict(self) -> dict:
        return {"executor": self.executor.as_dict(), "odom_noise": self.odom_noise.as_dict(),
                "rig": self.rig.as_dict(), "odom_log_hz": self.odom_log_hz, "truth_log_hz": self.truth_log_hz,
                "odom_height_attitude": self.odom_height_attitude}

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        if "camera" in d:
            raise ValueError("a simulator config names its cameras as a rig ('rig': a mapnav.rig/1 document, "
                             "mapnav_eval.sim.rig), not 'camera'")
        from .rig import from_document
        return cls(executor=ExecutorParams(**d.get("executor", {})),
                   odom_noise=OdometryNoise(**d.get("odom_noise", {})),
                   rig=from_document(d["rig"], "sim config") if d.get("rig") else _default_rig(),
                   odom_log_hz=float(d.get("odom_log_hz", 10.0)), truth_log_hz=float(d.get("truth_log_hz", 10.0)),
                   odom_height_attitude=bool(d.get("odom_height_attitude", False)))
