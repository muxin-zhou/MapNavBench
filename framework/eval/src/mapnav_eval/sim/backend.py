"""The low-level robot backend that the executor drives (internal to the harness; never handed to a method).

A backend advances the world one CONTROL period at a time (the locomotion policy rate, 50 Hz on the Go2) under a body
velocity command, renders its cameras on demand, and exposes the robot's TRUE state to the harness only (for the
odometry model, the fell detector, the IMU attitude and the eval-side truth log). Backends:
``isaac.backend.IsaacGo2Backend`` (Isaac Sim 5.1, the Go2 and its policy) and ``kinematic.KinematicBackend`` (CPU). A
backend whose body can refuse a move (the point carrier's) also has ``move_refusal()``: why its last step refused one,
else None, which is how the executor's walk stops at once (``backend_sim``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Tuple

import numpy as np

from .api import Extrinsics, Intrinsics
from .params import CameraConfig


@dataclass
class TrueState:
    """TRUE base state (world frame). Harness-internal: odometry model, fell detector, IMU attitude, eval truth log."""
    t: float
    x: float
    y: float
    z: float
    yaw: float                 # radians, counter-clockwise
    roll_deg: float
    pitch_deg: float           # + = nose down
    base_height_m: Optional[float]           # trunk origin above the ground under it (None if no ground found)
    camera_height_m: Optional[float] = None  # head camera above the ground under it (diagnostics, DB5)

    def xy_yaw(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.yaw)


@dataclass
class RawImage:
    rgb: Optional[np.ndarray]
    depth: Optional[np.ndarray]
    intrinsics: Intrinsics
    extrinsics: Extrinsics
    render_stamp: Optional[dict] = None     # EVAL SIDE: the camera pose the frame was rendered at (Isaac)
    extra: Optional[dict] = None            # {data type: array} of a camera's other channels (sim.sensors)


class RobotBackend(Protocol):
    control_dt: float

    def describe(self) -> dict: ...

    def reset(self, x: float, y: float, yaw_rad: float, z_ground: Optional[float] = None) -> None:
        """Fresh robot state at a world pose (standing, zero velocity), settled; the clock restarts at 0."""

    def set_command(self, vx: float, vy: float, wz: float) -> None: ...

    def step(self) -> None:
        """Advance one control period under the current command."""

    def sim_time(self) -> float: ...

    def true_state(self) -> TrueState: ...

    def configure_camera(self, cfg: CameraConfig) -> None:
        """(Re)create a named camera with this config."""

    def render(self, camera_id: str, rgb: bool = True, depth: bool = True) -> RawImage: ...

    def calibration(self, camera_id: str) -> Tuple[Intrinsics, Extrinsics]:
        """Intrinsics (from the simulator camera) and extrinsics (the mount) of a configured camera."""

    def snapshot(self) -> Dict:
        """Opaque state of the robot that ``restore`` can put back (rescue)."""

    def restore(self, snap: Dict) -> None: ...

    def close(self) -> None: ...
