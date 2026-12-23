"""Offline stand-in for the point carrier: a kinematic box world behind the real shared measured adapter.

``FakeSim`` is native-shaped (``mapnav_eval.sim`` API types: ``capture_views``, ``turn``, ``walk``,
``odometry``): a point robot on level ground among axis-aligned boxes, seen by a camera rig: the default rig at
reduced resolution (same mounts, bearings 0/90/180/270 and conventions), or any rig a test gives with analytically rendered RGB and optical-z depth
(``inf`` where nothing is hit). Walking stops at a safety distance before a box (ending ``blocked``), as the
executor's safety stop does. With ``FakeParams.ends_episode_at_m`` the simulator ends the episode once the robot has
walked that far, mid-walk, as the simulator does (``EpisodeEnded`` with ``FakeParams.end_reason``; every later call
raises again). ``FakeAdapter`` puts the unchanged shared ``DepthHarnessAdapter`` and
``CalibratedDepthProvider`` on top, so captures, actions and ``perception(observation_id)`` are the production
types and code. Detections come from a test-only semantic stand-in that reads the box world (truth), never from
the controller. Odometry is exact and starts at the origin. Test code only: needs ``mapnav_eval`` importable.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from ..controller import TappedAdapter
from ..perception import CalibratedDepthProvider, DepthHarnessAdapter, RobotGeometry, SemanticDepthProvider
from ..runtime import Ledger, fingerprint, wrap_deg
from ..semantics import CorridorGround, DetectedObject, FrameBinding, GroundComposition, LocalSemantics

# Illustrative robot geometry for offline tests (not a measured robot): a body band above 0.1 m up to 0.45 m.
FAKE_GEOMETRY = dict(footprint_radius_m=0.3, body_height_m=0.45, ground_clearance_m=0.1,
                     attitude_pivot_height_m=0.325)
SKY_RGB, GROUND_RGB = (135, 180, 235), (110, 110, 110)


@dataclass(frozen=True)
class Box:
    """An axis-aligned solid box standing on the ground (odometry frame, metres)."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height_m: float = 1.0
    category: str | None = None   # shared OBJECT_CATEGORIES name: the stand-in detector reports it
    visible: bool = True          # False: cameras see through it; only the walk's safety stop finds it


@dataclass(frozen=True)
class FakeParams:
    width_px: int = 96            # rig resolution (native intrinsics model at reduced size, HFOV 90)
    height_px: int = 54
    walk_speed_m_s: float = 0.6
    turn_rate_deg_s: float = 60.0
    robot_radius_m: float = 0.1   # collision radius of the point robot
    safety_stop_m: float = 0.3    # the walk stops this far before contact
    detection_range_m: float = 10.0
    ends_episode_at_m: float | None = None   # walked metres at which the simulator ends the episode (None: never)
    end_reason: str = "out_of_area"          # its end reason (mapnav_eval.episode_end: e.g. "out_of_area")


def _box_hits(origin, directions, lower, upper):
    """Slab-method ray parameter of the first hit of each ray with a box (inf for a miss)."""
    import numpy as np
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lower - origin) / directions
        t2 = (upper - origin) / directions
    near = np.nanmax(np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)), axis=-1)
    far = np.nanmin(np.where(np.isnan(t2), np.inf, np.maximum(t1, t2)), axis=-1)
    return np.where((far >= near) & (near > 0), near, np.inf)


class FakeSim:
    """Native-shaped kinematic world; ``pose`` is (x, y, yaw) and equals odometry."""

    def __init__(self, boxes: Sequence[Box] = (), *, params: FakeParams | None = None, rig=None):
        """``rig``: a camera rig (``mapnav_eval.sim.rig.Rig``, any number of cameras, each at its own resolution);
        None: the default rig at the reduced ``params`` resolution."""
        import dataclasses
        from mapnav_eval.sim.camera import extrinsics_from_config, intrinsics_from_config
        from mapnav_eval.sim.rig import default_rig
        self.boxes, self.params = tuple(boxes), params or FakeParams()
        self.x = self.y = self.yaw = self.t = 0.0
        cameras = rig.cameras if rig is not None else [
            dataclasses.replace(c, width=self.params.width_px, height=self.params.height_px)
            for c in default_rig().cameras]
        self.cameras = [(c, intrinsics_from_config(c), extrinsics_from_config(c)) for c in cameras]
        self.walks: list = []
        self.walked_m = 0.0
        self.end_reason: str | None = None

    def _api(self):
        from mapnav_eval.sim import api
        return api

    def _episode_on(self) -> None:
        """As the simulator: once it has ended the episode, every call raises EpisodeEnded again."""
        if self.end_reason is not None:
            raise self._api().EpisodeEnded(self.end_reason, 0, msg=f"the episode has ended ({self.end_reason})")

    def odometry(self):
        self._episode_on()
        return self._api().OdomPose(self.t, self.x, self.y, self.yaw)

    def render(self, intrinsics, extrinsics):
        """RGB and optical-z depth of one rig camera at the current pose."""
        import numpy as np
        rows, cols = np.indices((intrinsics.height, intrinsics.width))
        rays = np.stack(((cols - intrinsics.cx) / intrinsics.fx, (rows - intrinsics.cy) / intrinsics.fy,
                         np.ones(cols.shape)), axis=-1)
        transform = extrinsics.matrix()
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        world = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        origin = world @ transform[:3, 3] + np.array([self.x, self.y, 0.0])
        directions = rays @ (world @ transform[:3, :3]).T     # optical z = 1, so the ray parameter is the depth
        depth = np.full(cols.shape, np.inf)
        rgb = np.empty(cols.shape + (3,), dtype=np.uint8)
        rgb[...] = SKY_RGB
        with np.errstate(divide="ignore", invalid="ignore"):
            ground = np.where(directions[..., 2] < 0, -origin[2] / directions[..., 2], np.inf)
        hit = ground < depth
        depth[hit], rgb[hit] = ground[hit], GROUND_RGB
        for number, box in enumerate(self.boxes):
            if not box.visible:
                continue
            distance = _box_hits(origin, directions, np.array([box.x_min, box.y_min, 0.0]),
                                 np.array([box.x_max, box.y_max, box.height_m]))
            closer = distance < depth
            depth[closer] = distance[closer]
            rgb[closer] = (200, 60 + 40 * (number % 4), 40)
        return rgb, depth.astype(np.float32)

    def capture_views(self, *, with_depth: bool = True):
        from mapnav_eval.sim.rig import bearing_of
        self._episode_on()
        api = self._api()
        pose = self.odometry()
        frames = []
        for camera, intrinsics, extrinsics in self.cameras:
            rgb, depth = self.render(intrinsics, extrinsics)
            frames.append(api.Frame(camera.camera_id, self.t, bearing_of(camera), rgb,
                                    depth if with_depth else None, intrinsics, extrinsics, pose,
                                    attitude_rp_deg=(0.0, 0.0)))
        return api.Views(frames, pose, self.t, self.t)

    def turn(self, ccw_deg: float):
        self._episode_on()
        duration = abs(ccw_deg) / self.params.turn_rate_deg_s
        self.yaw = math.radians(wrap_deg(math.degrees(self.yaw) + ccw_deg))
        self.t += duration
        return self._api().TurnReport(float(ccw_deg), float(ccw_deg), "done", duration)

    def contact_m(self) -> float:
        """Distance along the heading to first contact of the robot radius with any solid box (inf if none)."""
        import numpy as np
        r = self.params.robot_radius_m
        origin = np.array([self.x, self.y])
        direction = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        best = math.inf
        for box in self.boxes:
            lower, upper = np.array([box.x_min - r, box.y_min - r]), np.array([box.x_max + r, box.y_max + r])
            if np.all(origin >= lower) and np.all(origin <= upper):
                return 0.0
            best = min(best, float(_box_hits(origin, direction, lower, upper)))
        return best

    def walk(self, distance_m: float):
        self._episode_on()
        allowed = max(0.0, self.contact_m() - self.params.safety_stop_m)
        moved = min(distance_m, allowed)
        end_at = self.params.ends_episode_at_m
        ends = end_at is not None and self.walked_m + moved >= end_at
        if ends:
            moved = max(0.0, end_at - self.walked_m)
        self.x += moved * math.cos(self.yaw)
        self.y += moved * math.sin(self.yaw)
        self.walked_m += moved
        duration = moved / self.params.walk_speed_m_s
        self.t += duration
        if ends:                         # mid-walk, as the simulator's out-of-area rule and episode caps end it
            self.end_reason = self.params.end_reason
            raise self._api().EpisodeEnded(self.end_reason, 0, {"t": round(self.t, 3)},
                                           msg=f"the episode ended ({self.end_reason})")
        ending = "done" if moved >= distance_m else "blocked"
        self.walks.append((distance_m, moved, ending))
        return self._api().WalkReport(float(distance_m), float(moved), 0.0, ending,
                                      None if ending == "done" else float(moved), False, duration)

    def close(self) -> None:
        pass


class FakeSemantics:
    """Test-only semantic stand-in: unknown ground everywhere, detections of categorized boxes from the box world."""

    provenance = {"fake": "box-world detections for offline tests"}

    def __init__(self, sim: FakeSim):
        self.sim = sim

    def fuse(self, analysis, rgb_frames, accounting, veto_labels=None) -> LocalSemantics:
        sim, rgb = self.sim, {frame.camera_id: frame for frame in rgb_frames}
        frames = tuple(FrameBinding(f.camera_id, f.t_s, rgb[f.camera_id].sha256, f.sha256) for f in analysis.frames)
        corridors = tuple(CorridorGround(c.bearing_deg, c.distance_m,
                                         GroundComposition(c.ground_sample_count, unknown=c.ground_sample_count))
                          for c in analysis.corridors)
        objects = []
        for box in sim.boxes:
            if box.category is None or not box.visible:
                continue
            dx = min(max(sim.x, box.x_min), box.x_max) - sim.x
            dy = min(max(sim.y, box.y_min), box.y_max) - sim.y
            distance = math.hypot(dx, dy)
            if distance > sim.params.detection_range_m:
                continue
            bearing = wrap_deg(math.degrees(sim.yaw - math.atan2(dy, dx)))
            view = min(frames, key=lambda f: abs(wrap_deg(rgb[f.camera_id].bearing_deg - bearing)))
            objects.append(DetectedObject(box.category, 0.9, view.camera_id, view.t_s, bearing, distance, None, 1))
        underfoot = analysis.underfoot.sample_count
        return LocalSemantics(analysis.observation_id, frames, corridors,
                              GroundComposition(underfoot, unknown=underfoot), tuple(objects),
                              fingerprint(self.provenance))


class FakeAdapter(TappedAdapter):
    """The shared measured adapter over a ``FakeSim`` box world, with the controller's depth tap."""

    def __init__(self, boxes: Sequence[Box] = (), *, ledger: Ledger | None = None,
                 params: FakeParams | None = None, semantics: bool = True, geometry: dict | None = None, rig=None):
        self.sim = FakeSim(boxes, params=params, rig=rig)
        self.ledger = ledger or Ledger()
        robot = RobotGeometry(**(geometry or FAKE_GEOMETRY))
        provider = CalibratedDepthProvider(robot, depth_no_return="nothing_hit")
        if semantics:
            provider = SemanticDepthProvider(provider, FakeSemantics(self.sim))
        super().__init__(DepthHarnessAdapter(self.sim, self.ledger, geometry=robot, provider=provider,
                                             own_client=True))

    def place(self, x: float, y: float, yaw_deg: float) -> None:
        """Test setup only: put the robot at a pose before the first capture."""
        self.sim.x, self.sim.y, self.sim.yaw = x, y, math.radians(yaw_deg)


__all__ = ["Box", "FakeParams", "FakeSim", "FakeSemantics", "FakeAdapter", "FAKE_GEOMETRY"]
