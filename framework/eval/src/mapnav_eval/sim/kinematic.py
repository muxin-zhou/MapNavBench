"""A CPU kinematic backend (no Isaac, no GPU) for unit tests and dry runs of the harness and its consumers.

The robot is a unicycle with a first-order velocity response and optional actuation errors (yaw-rate gain, lateral
drift), in a world of axis-aligned boxes on a flat ground plane at z = 0. Depth images are ray-cast exactly; RGB is a
flat shading by surface (no realism intended). A fall can be injected at a given time to exercise the rescue path.
It is NOT a substitute for the Isaac backend in any reported result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backend import RawImage, TrueState
from .camera import extrinsics_from_config, intrinsics_from_config
from .params import CameraConfig


@dataclass
class Box:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float = 0.0
    zmax: float = 1.0


@dataclass
class Surface:
    """A single-sided horizontal surface (a paving plane, a deck): it faces up and has no underside, like a game-asset
    plane; a downward ray sees it, an upward ray only with both sides on (spawn tests: stacked surfaces)."""
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    z: float
    normal_z: float = 1.0


@dataclass
class KinematicWorld:
    boxes: List[Box] = field(default_factory=list)
    step_height_m: float = 0.2       # boxes lower than this do not block the body
    surfaces: List[Surface] = field(default_factory=list)
    ground_z: Optional[float] = 0.0  # the ground plane (None: no ground plane)


class KinematicBackend:
    BACKEND_NAME = "kinematic"                   # describe()["backend"]; the bodies registry names it (sim.bodies)
    control_dt = 0.02

    def __init__(self, world: Optional[KinematicWorld] = None, *, tau_s: float = 0.1, yaw_gain_err: float = 0.0,
                 lateral_drift: float = 0.0, speed_gain_err: float = 0.0, base_height_m: float = 0.31,
                 robot_radius_m: float = 0.3, fall_at_t: Optional[float] = None, yaw_drift_rad_s: float = 0.0,
                 yaw_deadzone_rad_s: float = 0.0, fall_times: Sequence[float] = ()):
        self.world = world or KinematicWorld()
        self.tau = tau_s
        self.yaw_gain_err, self.lateral_drift, self.speed_gain_err = yaw_gain_err, lateral_drift, speed_gain_err
        self.base_h = base_height_m
        self.radius = robot_radius_m
        self.fall_at_t = fall_at_t
        self.yaw_drift = yaw_drift_rad_s       # true heading wander while walking (rad/s at full speed)
        self.yaw_deadzone = yaw_deadzone_rad_s  # |wz| commands below this do not turn the robot (Go2-like)
        self.fall_times = sorted(float(t) for t in fall_times)   # several injected falls (rescue-limit tests)
        self.render_floor_z = 0.0              # the height the cameras stand over (the point's view raises it)
        self._cams: Dict[str, CameraConfig] = {}
        self._rays: Dict[tuple, np.ndarray] = {}     # each camera's ray directions in its own frame (``_camera_rays``)
        self._cmd = (0.0, 0.0, 0.0)
        self.reset(0.0, 0.0, 0.0)

    def describe(self) -> dict:
        return {"backend": self.BACKEND_NAME, "boxes": len(self.world.boxes), "surfaces": len(self.world.surfaces),
                "tau_s": self.tau,
                "yaw_gain_err": self.yaw_gain_err, "lateral_drift": self.lateral_drift,
                "speed_gain_err": self.speed_gain_err, "control_dt": self.control_dt}

    # ---------------------------------------------------------------- state
    def reset(self, x: float, y: float, yaw_rad: float, z_ground: Optional[float] = None) -> None:
        self.x, self.y, self.yaw = float(x), float(y), float(yaw_rad)
        self.z_ground = float(z_ground) if z_ground is not None else (self.world.ground_z or 0.0)
        self.v = np.zeros(3)                  # body vx, vy, wz
        self.t = 0.0
        self.fallen = False
        self._fall_done = False
        self._cmd = (0.0, 0.0, 0.0)

    def set_command(self, vx: float, vy: float, wz: float) -> None:
        self._cmd = (float(vx), float(vy), float(wz))

    def step(self) -> None:
        dt = self.control_dt
        if self.fall_at_t is not None and not self._fall_done and self.t >= self.fall_at_t:
            self.fallen, self._fall_done = True, True
        if self.fall_times and self.t >= self.fall_times[0]:
            self.fall_times.pop(0)
            self.fallen = True
        target = np.array(self._cmd, float)
        if abs(target[2]) < self.yaw_deadzone:
            target[2] = 0.0
        if self.fallen:
            target[:] = 0.0
        a = 1.0 - math.exp(-dt / self.tau)
        self.v += a * (target - self.v)
        vx = self.v[0] * (1.0 + self.speed_gain_err)
        vy = self.v[1] + self.lateral_drift * self.v[0]
        wz = self.v[2] * (1.0 + self.yaw_gain_err) + self.yaw_drift * min(1.0, abs(self.v[0]) / 0.6)
        yaw_mid = self.yaw + 0.5 * wz * dt
        nx = self.x + (math.cos(yaw_mid) * vx - math.sin(yaw_mid) * vy) * dt
        ny = self.y + (math.sin(yaw_mid) * vx + math.cos(yaw_mid) * vy) * dt
        if not self._collides(nx, ny):
            self.x, self.y = nx, ny
        self.yaw += wz * dt
        self.t += dt

    def _collides(self, x: float, y: float) -> bool:
        for b in self.world.boxes:
            if b.zmax < self.world.step_height_m:
                continue
            cx, cy = min(max(x, b.xmin), b.xmax), min(max(y, b.ymin), b.ymax)
            if math.hypot(x - cx, y - cy) < self.radius:
                return True
        return False

    def sim_time(self) -> float:
        return self.t

    def true_state(self) -> TrueState:
        roll = 90.0 if self.fallen else 0.0
        h = 0.1 if self.fallen else self.base_h
        return TrueState(t=self.t, x=self.x, y=self.y, z=self.z_ground + h, yaw=self.yaw, roll_deg=roll, pitch_deg=0.0,
                         base_height_m=h, camera_height_m=None if self.fallen else 0.321)

    def loaded_identity(self) -> dict:
        """The kinematic "stage" is the world spec (its sha256); no policy."""
        import hashlib
        import json as _json
        from dataclasses import asdict
        spec = _json.dumps({"boxes": [asdict(b) for b in self.world.boxes],
                            "surfaces": [asdict(sf) for sf in self.world.surfaces], "ground_z": self.world.ground_z},
                           sort_keys=True)
        return {"stage_sha256": hashlib.sha256(spec.encode()).hexdigest(), "policy_sha256": None,
                "computed_from": "the kinematic world spec"}

    # ---------------------------------------------------------------- spawn rays (sim.spawn)
    @staticmethod
    def _inside(o, x: float, y: float) -> bool:
        return o.xmin <= x <= o.xmax and o.ymin <= y <= o.ymax

    def rays_down(self, x: float, y: float) -> List[Tuple[float, float]]:
        """(z, normal_z) of the upward-facing surfaces under (x, y): box tops, single-sided surfaces, the ground."""
        hits = [(b.zmax, 1.0) for b in self.world.boxes if self._inside(b, x, y)]
        hits += [(sf.z, sf.normal_z) for sf in self.world.surfaces if self._inside(sf, x, y)]
        if self.world.ground_z is not None:
            hits.append((self.world.ground_z, 1.0))
        return hits

    def clearance_up(self, x: float, y: float, z: float) -> float:
        """Free space above (x, y, z) to the first static surface, both sides (0 inside a solid box)."""
        gaps = []
        for b in self.world.boxes:
            if self._inside(b, x, y):
                if b.zmin < z + 1e-6 < b.zmax:
                    return 0.0
                if b.zmin >= z + 1e-6:
                    gaps.append(b.zmin - z)
        gaps += [sf.z - z for sf in self.world.surfaces if self._inside(sf, x, y) and sf.z > z + 1e-6]
        return min(gaps) if gaps else math.inf

    def surface_below(self, x: float, y: float, z_from: float) -> Optional[float]:
        zs = [z for z, _ in self.rays_down(x, y) if z <= z_from]
        return max(zs) if zs else None

    def overlaps(self) -> List[str]:
        st = self.true_state()
        return [f"box[{i}]" for i, b in enumerate(self.world.boxes)
                if self._inside(b, st.x, st.y) and b.zmin < st.z < b.zmax]

    def snapshot(self) -> Dict:
        return {"x": self.x, "y": self.y, "yaw": self.yaw}

    def restore(self, snap: Dict) -> None:
        self.x, self.y, self.yaw = snap["x"], snap["y"], snap["yaw"]
        self.v[:] = 0.0
        self.fallen = False

    def exact_state(self) -> Dict:
        """The full dynamic state (pose, velocity, clock, command, fall state): ``load_exact_state`` puts it back, so
        a restored state plus one step matches the record (capability ``restores_velocities``; replay contract L1).
        Unlike ``snapshot``/``restore``, the rescue's pair, it keeps the velocity."""
        return {"x": self.x, "y": self.y, "yaw": self.yaw, "z_ground": self.z_ground, "v": [float(c) for c in self.v],
                "t": self.t, "fallen": self.fallen, "fall_done": self._fall_done, "cmd": list(self._cmd),
                "fall_times": list(self.fall_times)}

    def load_exact_state(self, state: Dict) -> None:
        self.x, self.y, self.yaw, self.z_ground = state["x"], state["y"], state["yaw"], state["z_ground"]
        self.v = np.array(state["v"], float)
        self.t, self.fallen, self._fall_done = state["t"], state["fallen"], state["fall_done"]
        self._cmd = tuple(state["cmd"])
        self.fall_times = list(state["fall_times"])

    # ---------------------------------------------------------------- cameras
    def configure_camera(self, cfg: CameraConfig) -> None:
        self._cams[cfg.camera_id] = cfg

    def calibration(self, camera_id: str):
        cfg = self._cams[camera_id]
        return intrinsics_from_config(cfg), extrinsics_from_config(cfg)

    def _camera_rays(self, cfg: CameraConfig, K) -> np.ndarray:
        """The (H*W, 3) ray directions in the camera's optical frame (z = 1), built once per camera and intrinsics:
        the render's per-call grid was a third of its time, and the safety check renders ten times a second."""
        key = (cfg.camera_id, cfg.height, cfg.width, K.fx, K.fy, K.cx, K.cy)
        rays = self._rays.get(key)
        if rays is None:
            vs, us = np.mgrid[0:cfg.height, 0:cfg.width]
            rays = np.stack([(us - K.cx) / K.fx, (vs - K.cy) / K.fy, np.ones_like(us, float)], -1).reshape(-1, 3)
            rays.setflags(write=False)
            self._rays = {k: v for k, v in self._rays.items() if k[0] != cfg.camera_id}
            self._rays[key] = rays
        return rays

    def render(self, camera_id: str, rgb: bool = True, depth: bool = True) -> RawImage:
        cfg = self._cams[camera_id]
        K, E = self.calibration(camera_id)
        Tbc = E.matrix()                                   # optical -> base footprint (origin on the ground)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        Rwb = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pw = np.array([self.x, self.y, self.render_floor_z])   # footprint: on the ground plane z = 0 unless raised
        Rwc = Rwb @ Tbc[:3, :3]
        ow = pw + Rwb @ Tbc[:3, 3]
        d_w = self._camera_rays(cfg, K) @ Rwc.T
        forward = Rwc[:, 2]                 # every ray goes forward along the optical axis (its z is 1)
        tbest = np.full(len(d_w), np.inf)
        sid = np.zeros(len(d_w), np.int32)
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(d_w[:, 2] < -1e-9, -ow[2] / d_w[:, 2], np.inf)
        upd = tg < tbest
        tbest[upd], sid[upd] = tg[upd], 1
        for i, b in enumerate(self.world.boxes):
            lo = np.array([b.xmin, b.ymin, b.zmin])
            hi = np.array([b.xmax, b.ymax, b.zmax])
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            if np.all((corners - ow) @ forward <= 0.0):
                continue                    # wholly behind the camera: no ray meets it at t > 0 (exact, not a guess)
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - ow) / d_w
                t2 = (hi - ow) / d_w
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0)
            upd = hit & (tmin < tbest)
            tbest[upd], sid[upd] = tmin[upd], 2 + i
        dep = tbest.reshape(cfg.height, cfg.width).astype(np.float32)
        img = None
        if rgb:
            pal = np.array([[135, 190, 235], [110, 110, 110]] + [[200 - 20 * (i % 6), 120, 60 + 25 * (i % 5)]
                                                                for i in range(len(self.world.boxes))], np.uint8)
            img = pal[sid].reshape(cfg.height, cfg.width, 3)
        return RawImage(rgb=img, depth=dep if depth else None, intrinsics=K, extrinsics=E)

    # ---------------------------------------------------------------- other sensors (sim.sensors)
    def read_sensor(self, sensor, channels: Sequence[str]) -> Dict[str, np.ndarray]:
        """A non-camera sensor's channels now. A ``lidar`` is a planar ray caster at its mount (on the trunk, which
        stands ``base_height_m`` above the ground): ``rays`` rays over ``hfov_deg`` centred on its axis,
        counter-clockwise, cast exactly against the boxes that span its height; ``ranges`` in metres (inf: no return
        in [min_range_m, max_range_m]) and ``points`` in its frame (x fwd, y left, z up; NaN without a return). The
        caster is planar: a mount with pitch or roll is refused (``SENSOR-MOUNT``), not cast level. Any other kind:
        none (``{}``)."""
        if sensor.kind != "lidar":
            return {}
        p, m = sensor.params, sensor.mount
        if m.get("pitch_deg", 0.0) or m.get("roll_deg", 0.0):
            from .capabilities import SimRefusal
            raise SimRefusal("SENSOR-MOUNT", f"lidar {sensor.id!r} is mounted with pitch {m.get('pitch_deg', 0.0)} and "
                                             f"roll {m.get('roll_deg', 0.0)} deg; the kinematic world casts level rays",
                             "mount it level (pitch_deg and roll_deg 0), or run the rig on a backend that tilts a lidar")
        yaw = self.yaw + math.radians(m.get("yaw_deg", 0.0))
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        ox = self.x + c * m.get("forward_m", 0.0) - s * m.get("left_m", 0.0)
        oy = self.y + s * m.get("forward_m", 0.0) + c * m.get("left_m", 0.0)
        z = self.z_ground + self.base_h + m.get("up_m", 0.0)
        n, fov = int(p["rays"]), math.radians(p["hfov_deg"])
        rel = (np.arange(n) - n / 2.0 + 0.5) * (fov / n)          # centred on the axis, counter-clockwise +
        dx, dy = np.cos(yaw + rel), np.sin(yaw + rel)
        best = np.full(n, np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            for b in self.world.boxes:
                if not b.zmin <= z <= b.zmax:
                    continue
                t1x, t2x = (b.xmin - ox) / dx, (b.xmax - ox) / dx
                t1y, t2y = (b.ymin - oy) / dy, (b.ymax - oy) / dy
                tmin = np.fmax(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
                tmax = np.fmin(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
                hit = (tmax >= tmin) & (tmin >= 0)
                best = np.where(hit & (tmin < best), tmin, best)
        best[(best < p["min_range_m"]) | (best > p["max_range_m"])] = np.inf
        out = {}
        if "ranges" in channels:
            out["ranges"] = best.astype(np.float32)
        if "points" in channels:
            r = np.where(np.isfinite(best), best, np.nan)
            out["points"] = np.stack([r * np.cos(rel), r * np.sin(rel), r * 0.0], -1).astype(np.float32)
        return out

    def close(self) -> None:
        pass
