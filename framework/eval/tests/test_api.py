import dataclasses
import math

import numpy as np
import pytest

from mapnav_eval.sim import api
from mapnav_eval.sim.api import Extrinsics, Intrinsics, corridor_min_depth, method_view, wrap_deg


def test_wrap_and_conventions():
    assert wrap_deg(190) == -170
    assert wrap_deg(-180) == 180
    assert wrap_deg(180) == 180
    assert api.yaw_to_bearing(-90) == 90


def test_data_type_fields_and_order():
    """The data types keep their field names and order (the map side's types of 2026-10-13); harness additions come
    after them with defaults."""
    f = lambda cls: [x.name for x in dataclasses.fields(cls)]
    assert f(api.OdomPose)[:4] == ["t", "x", "y", "yaw"]                 # yaw in RADIANS, yaw_deg a property
    assert f(api.Pose2D)[:3] == ["x", "y", "yaw_deg"]
    assert f(api.Intrinsics) == ["width", "height", "fx", "fy", "cx", "cy"]
    assert f(api.Extrinsics) == ["T_base_cam", "camera_height_m", "pitch_deg", "yaw_offset_deg"]
    assert f(api.Frame)[:8] == ["camera_id", "t", "bearing_deg", "rgb", "depth", "intrinsics", "extrinsics", "odom_pose"]
    assert f(api.Views)[:6] == ["frames", "odom_ref", "t_start", "t_end", "mode", "rescues"]
    assert f(api.TurnReport) == ["commanded_deg", "odom_turn_deg", "ending", "sim_time_s", "rescued"]
    assert f(api.WalkReport) == ["commanded_m", "odom_distance_m", "net_turn_deg", "ending", "blocked_at_m",
                                 "rescued", "sim_time_s"]
    assert api.METHOD_API == ("capture_views", "turn", "walk", "odometry")


def test_intrinsics_extrinsics():
    K = Intrinsics.from_hfov(1280, 720, 90.0)
    assert K.fx == pytest.approx(640.0) and K.cx == pytest.approx(639.5)
    assert K.hfov_deg == pytest.approx(90.0)
    E = Extrinsics.from_mount(0.345, 0.321)
    T = E.matrix()
    # optical axis (z) points along base +x, optical x (right) along base -y, optical y (down) along base -z
    np.testing.assert_allclose(T[:3, 2], [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(T[:3, 0], [0, -1, 0], atol=1e-9)
    np.testing.assert_allclose(T[:3, 3], [0.345, 0, 0.321])
    Ed = Extrinsics.from_mount(0.345, 0.321, pitch_deg=30.0)       # + = looking down
    z = Ed.matrix()[:3, 2]
    assert z[2] == pytest.approx(-math.sin(math.radians(30)))


def _wall_depth(K, E, dist_ahead):
    """Depth image of a vertical wall dist_ahead m in front of the camera (level camera)."""
    return np.full((K.height, K.width), dist_ahead, np.float32)


def test_corridor_min_depth_wall_and_ground():
    K = Intrinsics.from_hfov(96, 54, 90.0)
    E = Extrinsics.from_mount(0.345, 0.321)
    d = _wall_depth(K, E, 0.5)
    assert corridor_min_depth(d, K, E, 0.8, 0.15, 1.0) == pytest.approx(0.5)
    # flat ground only: every point is at z = 0 -> outside the 0.15-1.0 m band
    v = (np.arange(K.height) - K.cy) / K.fy
    ground = np.full((K.height, K.width), np.inf, np.float32)
    for r, vv in enumerate(v):
        if vv > 1e-6:
            ground[r, :] = 0.321 / vv           # z-depth of the ground plane for this row
    assert math.isinf(corridor_min_depth(ground, K, E, 0.8, 0.15, 1.0))


def _pitched_ground_depth(K, E, pitch_down_deg, pivot=0.31):
    """z-depth image of flat ground seen by the head camera when the body pitches nose-down about the trunk."""
    p = math.radians(pitch_down_deg)
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    T = E.matrix()
    piv = np.array([0, 0, pivot])
    c = Ry @ (T[:3, 3] - piv) + piv
    R = Ry @ T[:3, :3]
    vs, us = np.mgrid[0:K.height, 0:K.width]
    d = np.stack([(us - K.cx) / K.fx, (vs - K.cy) / K.fy, np.ones(us.shape)], -1) @ R.T
    with np.errstate(divide="ignore"):
        t = np.where(d[..., 2] < -1e-9, -c[2] / d[..., 2], np.inf)
    return t.astype(np.float32)


def test_corridor_attitude_correction():
    K = Intrinsics.from_hfov(96, 54, 90.0)
    E = Extrinsics.from_mount(0.345, 0.321)
    g = _pitched_ground_depth(K, E, 15.0)
    # without the IMU correction, flat ground seen nose-down looks like an obstacle in the band, within 0.6 m
    assert corridor_min_depth(g, K, E, 0.8, 0.15, 1.0) < 0.6
    # levelled with the IMU pitch (pivot = trunk), the ground stays out of the band
    assert math.isinf(corridor_min_depth(g, K, E, 0.8, 0.15, 1.0, attitude_rp_deg=(0.0, 15.0), pivot_height_m=0.31))


def test_method_view_hides_simulator():
    class S:
        secret = 1
        def capture_views(self): return "v"
        def turn(self, d): return d
        def walk(self, d): return d
        def odometry(self): return "o"
        def turn_to(self, y): return y
        def _eval_truth(self): return "truth"
    mv = method_view(S())
    assert mv.turn(5) == 5 and mv.odometry() == "o"
    for name in ("secret", "_eval_truth", "turn_to", "reset", "__dict__"):
        with pytest.raises(AttributeError):
            getattr(mv, name)
    mv2 = method_view(S(), api=("turn", "turn_to"))
    assert mv2.turn_to(3) == 3
    with pytest.raises(ValueError):
        method_view(S(), api=("_eval_truth",))


def test_the_extended_view_has_capture_frame_sim_time_camera_rig(tmp_path):
    from eval_support import small_config
    from mapnav_eval.sim import BackendSim, Pose2D
    from mapnav_eval.sim.kinematic import KinematicBackend
    assert api.EXTENDED_API[:4] == api.METHOD_API and "reset" not in api.EXTENDED_API
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    v = method_view(sim, api.EXTENDED_API)
    assert v.sim_time() == 0.0 and "front_b000" in v.camera_rig() and v.capture_frame("front_b000").rgb is not None
    for name in ("reset", "_eval_truth", "_oracle_true_pose"):
        with pytest.raises(AttributeError):
            getattr(v, name)


def test_walk_report_text_has_no_depth():
    r = api.WalkReport(5.0, 2.31, -12.0, "blocked", 2.2, False, 6.0)
    t = r.text()
    assert "blocked after 2.2 m" in t and "12 deg right" in t
    assert "depth" not in t


def test_odompose_units_and_dict_keys():
    o = api.OdomPose.from_deg(1.0, 2.0, 3.0, 190.0)
    assert o.yaw == pytest.approx(math.radians(-170.0)) and o.yaw_deg == pytest.approx(-170.0)
    d = o.as_dict()
    assert api.OdomPose.from_dict(d) == api.OdomPose(1.0, 2.0, 3.0, round(o.yaw, 6))
    old = {"t": 1.0, "x": 2.0, "y": 3.0, "yaw_deg": 90.0}                  # v0.1 key: degrees
    assert api.OdomPose.from_dict(old).yaw == pytest.approx(math.pi / 2)
