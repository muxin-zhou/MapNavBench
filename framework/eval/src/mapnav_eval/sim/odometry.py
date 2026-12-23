"""Noisy odometry under the declared model.

The robot's state estimate is simulated from the TRUE planar motion of the base between control steps:
- per-run distance scale error s ~ N(0, scale_sigma): every translation increment is multiplied by (1 + s);
- yaw: a per-run yaw-rate bias b ~ N(0, yaw_bias_sigma) plus a random walk of yaw_rw per sqrt(second), added to every
  true yaw increment;
- the translation increment, measured in the robot's body frame, is rotated by the ODOMETRY yaw, so heading error turns
  into position drift, as in a real dead-reckoning estimator. Nothing is ever corrected: drift accumulates.

The per-run values (s, b) come from the run's seed alone (``np.random.SeedSequence(seed)``, first child), so designs
that run the same episode with the same seed get the same scale error and bias (a seed per episode shared across
designs). The random-walk increments come from the second child stream.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .api import OdomPose
from .params import OdometryNoise


def _wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class NoisyOdometry:
    def __init__(self, params: OdometryNoise, seed: int):
        self.params = params
        self.seed = int(seed)
        ss = np.random.SeedSequence(self.seed)
        run_ss, walk_ss = ss.spawn(2)
        run_rng = np.random.default_rng(run_ss)
        self._rng = np.random.default_rng(walk_ss)
        if params.enabled:
            self.scale_err = float(run_rng.normal(0.0, params.scale_sigma))
            self.yaw_bias_rad_s = math.radians(float(run_rng.normal(0.0, params.yaw_bias_sigma_deg_s)))
        else:
            self.scale_err, self.yaw_bias_rad_s = 0.0, 0.0
        self._rw = math.radians(params.yaw_rw_deg_per_sqrt_s) if params.enabled else 0.0
        self.x = self.y = 0.0
        self.yaw = 0.0              # unwrapped, radians
        self.t = 0.0
        self._prev: Optional[Tuple[float, float, float]] = None
        self._z0: Optional[float] = None    # optional height / attitude (SimConfig.odom_height_attitude)
        self._z: Optional[float] = None
        self._att: Optional[Tuple[float, float]] = None

    def set_height_attitude(self, z_true: float, roll_deg: float, pitch_deg: float) -> None:
        """Optional: height change since start with the per-run scale error (leg odometry), IMU roll/pitch."""
        if self._z0 is None:
            self._z0 = float(z_true)
        self._z = (1.0 + self.scale_err) * (float(z_true) - self._z0)
        self._att = (float(roll_deg), float(pitch_deg))

    # ------------------------------------------------------------------ lifecycle
    def start(self, true_xy_yaw: Tuple[float, float, float], t: float = 0.0) -> None:
        """Origin of the odometry frame = the true base pose at this call (x forward, y left)."""
        self.x = self.y = self.yaw = 0.0
        self.t = float(t)
        self._prev = (float(true_xy_yaw[0]), float(true_xy_yaw[1]), float(true_xy_yaw[2]))

    def update(self, true_xy_yaw: Tuple[float, float, float], t: float) -> OdomPose:
        """Integrate the true increment since the previous update (true yaw in radians, world frame)."""
        if self._prev is None:
            self.start(true_xy_yaw, t)
            return self.pose()
        px, py, pyaw = self._prev
        x, y, yaw = float(true_xy_yaw[0]), float(true_xy_yaw[1]), float(true_xy_yaw[2])
        dt = max(0.0, float(t) - self.t)
        dxw, dyw = x - px, y - py
        c, s = math.cos(pyaw), math.sin(pyaw)
        dxb, dyb = c * dxw + s * dyw, -s * dxw + c * dyw          # body-frame increment
        dyaw = _wrap_rad(yaw - pyaw)
        dyaw_o = dyaw + self.yaw_bias_rad_s * dt + (self._rw * math.sqrt(dt) * float(self._rng.standard_normal())
                                                    if dt > 0 and self._rw > 0 else 0.0)
        k = 1.0 + self.scale_err
        yaw_mid = self.yaw + 0.5 * dyaw_o
        co, so = math.cos(yaw_mid), math.sin(yaw_mid)
        self.x += k * (co * dxb - so * dyb)
        self.y += k * (so * dxb + co * dyb)
        self.yaw += dyaw_o
        self.t = float(t)
        self._prev = (x, y, yaw)
        return self.pose()

    def restore(self, state: dict, true_xy_yaw: Tuple[float, float, float], t: float) -> None:
        """Rescue: restore an earlier odometry state together with the robot's earlier true pose."""
        self.x, self.y, self.yaw = state["x"], state["y"], state["yaw_unwrapped_rad"]
        self.t = float(t)
        self._prev = (float(true_xy_yaw[0]), float(true_xy_yaw[1]), float(true_xy_yaw[2]))

    def state(self) -> dict:
        return {"x": self.x, "y": self.y, "yaw_unwrapped_rad": self.yaw}

    # ------------------------------------------------------------------ read
    def pose(self) -> OdomPose:
        o = OdomPose.from_deg(self.t, self.x, self.y, math.degrees(self.yaw))
        if self._att is None:
            return o
        return OdomPose(o.t, o.x, o.y, o.yaw, z=self._z, roll_deg=self._att[0], pitch_deg=self._att[1])

    @property
    def yaw_unwrapped_deg(self) -> float:
        return math.degrees(self.yaw)

    def declared(self) -> dict:
        """The per-run noise draw. It is EVAL-side information (it tells how wrong the odometry is): the harness logs it
        under data/truth/ only."""
        return {"seed": self.seed, "scale_err": self.scale_err,
                "yaw_bias_deg_s": math.degrees(self.yaw_bias_rad_s), "params": self.params.as_dict()}
