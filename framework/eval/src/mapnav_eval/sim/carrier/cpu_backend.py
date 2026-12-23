"""The point carrier on a CPU ``BoxWorld`` under the shared executor: offline tests and dry runs only.

Cameras and spawn rays come from the harness's CPU ``KinematicBackend`` over the same solids, a pitched one seen as its
axis-aligned bounds, on a flat ground; the cameras rise with the point, as Isaac's do. Never a substitute for the Isaac
carrier in a result.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .boxworld import BoxWorld
from .carrier import LABEL, Carrier, CarrierError, CarrierParams, Pose, describe_params
from .evallog import EvalLog


class CpuCarrierBackend:
    # describe()["backend"]: the name the body that builds it declares (``backend_name``, sim.bodies), else this one,
    # the capsule's (fw-26). Records pair by it, so every carrier body reports its own.
    BACKEND_NAME = "cpu_capsule"
    control_dt = 0.02

    def __init__(self, world: BoxWorld, params: CarrierParams, *, log_path: Optional[str] = None,
                 backend_name: Optional[str] = None):
        from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld
        if backend_name is not None:
            self.BACKEND_NAME = backend_name
        self.world, self.params = world, params
        self._world_sha256 = world.sha256()        # its identity as loaded: a door opened (sim.doors) changes the solids
        self._view = KinematicBackend(KinematicWorld([Box(*s.aabb()) for s in world.solids],
                                                     step_height_m=params.max_step_up_m,
                                                     ground_z=world.ground_z0 if world.ground_z0 is not None else 0.0))
        self.log = EvalLog(log_path)
        self.carrier = Carrier(params, world, sink=self.log.carrier_record)
        self.log.pose_of = lambda: self.carrier.pose
        self._cmd = (0.0, 0.0, 0.0)
        self._t = 0.0
        self._cams: Dict[str, object] = {}
        self.reset_info: dict = {}

    @classmethod
    def from_spec_file(cls, path: str, params: CarrierParams, *, log_path: Optional[str] = None,
                       backend_name: Optional[str] = None):
        return cls(BoxWorld.from_spec(json.loads(Path(path).read_text())), params, log_path=log_path,
                   backend_name=backend_name)

    # ------------------------------------------------------------------ description
    def describe(self) -> dict:
        return {"backend": self.BACKEND_NAME, "control_dt": self.control_dt, "world_sha256": self.world.sha256(),
                "locomotion": describe_params(self.params) | {"stats": dict(self.carrier.stats)}}

    def loaded_identity(self) -> dict:
        return {"stage_sha256": self._world_sha256, "policy_sha256": None,
                "computed_from": "the carrier's box-world spec", "locomotion": "idealized_carrier",
                "carrier_params_sha256": self.params.sha256(), "label": LABEL}

    # ------------------------------------------------------------------ state
    def reset(self, x: float, y: float, yaw_rad: float, z_ground: Optional[float] = None) -> None:
        zg = self.world.ground_z0 if z_ground is None else float(z_ground)
        if zg is None:
            raise ValueError("the box world has no ground plane: give z_ground")
        try:
            self.carrier.place(float(x), float(y), float(yaw_rad), float(zg))
        except CarrierError as exc:
            from mapnav_eval.episode_end import SpawnFailed
            raise SpawnFailed(f"point carrier: {exc.msg} (class-D infrastructure failure)",
                              {"carrier": exc.info}) from exc
        self._t, self._cmd = 0.0, (0.0, 0.0, 0.0)
        self.reset_info = {"z_ground": zg, "z_given": z_ground is not None}
        self._sync_view()

    def set_command(self, vx: float, vy: float, wz: float) -> None:
        self._cmd = (float(vx), float(vy), float(wz))

    def step(self) -> None:
        self.log.t = self._t + self.control_dt
        self.carrier.step(*self._cmd, self.control_dt)
        self._t += self.control_dt
        self._sync_view()

    def move_refusal(self) -> Optional[dict]:
        """Why the point's last step refused its move, None when it did not (the walk's stop, ``BackendSim._walk``)."""
        return self.carrier.refusal

    def sim_time(self) -> float:
        return self._t

    def true_state(self):
        from mapnav_eval.sim.backend import TrueState
        pose = self.carrier.pose
        base = self.carrier.base_position(pose)
        cam_h = None
        cam = next(iter(self._cams.values()), None)          # the rig's first camera (configured first)
        if cam is not None:
            eye = base + self.carrier.rotation(pose) @ np.array([cam.forward_m, cam.left_m, cam.mount_up_m])
            below = self.world.ray_down(float(eye[0]), float(eye[1]), float(eye[2]) + 0.3, 5.0)
            cam_h = None if below is None else float(eye[2] - below.z)
        # The point stands at its height, level: its base height and attitude are so by construction.
        return TrueState(t=self._t, x=pose.x, y=pose.y, z=float(base[2]), yaw=pose.yaw, roll_deg=0.0, pitch_deg=0.0,
                         base_height_m=self.params.base_height_m, camera_height_m=cam_h)

    def snapshot(self) -> Dict:
        return {"pose": self.carrier.pose.as_dict()}

    def restore(self, snap: Dict) -> None:
        self.carrier.restore(Pose(**snap["pose"]))
        self._sync_view()

    def _sync_view(self) -> None:
        pose, v = self.carrier.pose, self._view
        v.x, v.y, v.yaw = pose.x, pose.y, pose.yaw
        v.z_ground, v.base_h, v.render_floor_z = pose.h, self.params.base_height_m, pose.h

    # ------------------------------------------------------------------ cameras and spawn rays (the CPU view)
    def configure_camera(self, cfg) -> None:
        self._cams[cfg.camera_id] = cfg
        self._view.configure_camera(cfg)

    def calibration(self, camera_id: str):
        return self._view.calibration(camera_id)

    def render(self, camera_id: str, rgb: bool = True, depth: bool = True):
        self._sync_view()
        return self._view.render(camera_id, rgb=rgb, depth=depth)

    def rays_down(self, x: float, y: float):
        return self._view.rays_down(x, y)

    def clearance_up(self, x: float, y: float, z: float) -> float:
        return self._view.clearance_up(x, y, z)

    def surface_below(self, x: float, y: float, z_from: float):
        return self._view.surface_below(x, y, z_from)

    def overlaps(self):
        self._sync_view()
        return self._view.overlaps()

    def close(self) -> None:
        self.log.close()
