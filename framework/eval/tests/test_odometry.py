"""The noisy odometry stream (``mapnav_eval.sim.odometry``): a per-run scale error and yaw bias drawn from the
seed, a yaw random walk, and the optional height and attitude channels. CPU only."""
import dataclasses
import math

import numpy as np
import pytest

from eval_support import small_config
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.api import OdomPose
from mapnav_eval.sim.kinematic import KinematicBackend
from mapnav_eval.sim.odometry import NoisyOdometry
from mapnav_eval.sim.params import OdometryNoise


def _drive(odo, steps, v=0.6, w=0.0, dt=0.02, x0=10.0, y0=-5.0, yaw0=0.7):
    x, y, yaw, t = x0, y0, yaw0, 0.0
    odo.start((x, y, yaw), t)
    for _ in range(steps):
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w * dt
        t += dt
        odo.update((x, y, yaw), t)
    return (x, y, yaw)


def test_noise_off_equals_truth_in_start_frame():
    odo = NoisyOdometry(OdometryNoise(enabled=False), seed=1)
    _drive(odo, 500, v=0.6, w=0.1)
    # same path integrated in the start frame (x forward, y left)
    ref = NoisyOdometry(OdometryNoise(enabled=False), seed=99)
    _drive(ref, 500, v=0.6, w=0.1, x0=0.0, y0=0.0, yaw0=0.0)
    assert odo.pose().x == pytest.approx(ref.pose().x, abs=1e-6)
    assert odo.pose().y == pytest.approx(ref.pose().y, abs=1e-6)
    assert odo.pose().yaw_deg == pytest.approx(ref.pose().yaw_deg, abs=1e-6)


def test_per_run_draw_depends_on_seed_only():
    a, b, c = (NoisyOdometry(OdometryNoise(), s) for s in (5, 5, 6))
    assert (a.scale_err, a.yaw_bias_rad_s) == (b.scale_err, b.yaw_bias_rad_s)
    assert (a.scale_err, a.yaw_bias_rad_s) != (c.scale_err, c.yaw_bias_rad_s)
    _drive(a, 10)
    _drive(b, 1000)                              # how long a method runs does not change the per-run draw
    assert a.scale_err == b.scale_err


def test_scale_error_on_straight_line():
    p = OdometryNoise(yaw_rw_deg_per_sqrt_s=0.0, yaw_bias_sigma_deg_s=0.0)
    odo = NoisyOdometry(p, seed=3)
    _drive(odo, 1000, v=0.5)                     # 10 m true
    assert math.hypot(odo.pose().x, odo.pose().y) == pytest.approx(10.0 * (1 + odo.scale_err), rel=1e-6)


def test_yaw_drift_statistics():
    """Standing still for T s: yaw error ~ N(b T, (0.5 deg)^2 T) with b ~ N(0, 0.05 deg/s) per run."""
    T, dt = 50.0, 0.02
    errs = []
    for s in range(200):
        odo = NoisyOdometry(OdometryNoise(), seed=s)
        odo.start((0.0, 0.0, 0.0), 0.0)
        t = 0.0
        for _ in range(int(T / dt)):
            t += dt
            odo.update((0.0, 0.0, 0.0), t)
        errs.append(odo.yaw_unwrapped_deg)
    sd = float(np.std(errs))
    expect = math.sqrt(0.5 ** 2 * T + (0.05 * T) ** 2)          # random walk + bias spread
    assert 0.8 * expect < sd < 1.2 * expect


def test_odometry_height_attitude_optional(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    o = sim.odometry()
    assert o.z is None and set(o.as_dict()) == {"t", "x", "y", "yaw", "yaw_deg", "yaw_convention"}   # map-identical
    cfg = dataclasses.replace(small_config(), odom_height_attitude=True)
    sim2 = BackendSim(KinematicBackend(), cfg, runs_root=tmp_path)
    sim2.reset(Pose2D(0, 0, 0), seed=1)
    sim2.walk(1.0)
    o2 = sim2.odometry()
    assert o2.z == pytest.approx(0.0) and o2.roll_deg == 0.0 and o2.pitch_deg == 0.0
    assert OdomPose.from_dict(o2.as_dict()).roll_deg == 0.0
