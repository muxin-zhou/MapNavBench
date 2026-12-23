"""Exact capture-segment parity, uncertainty, public axes, anchor reset and closed schemas."""
import ast
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from mip_nav.mip_code.mip.tools.map2world.localizers import vo_dead_reckoning as V
from mapnav_eval.sim.odometry import NoisyOdometry
from mapnav_eval.sim.params import OdometryNoise


def trace(seed=42):
    return {"seed": seed, "captures": [dict(zip(("t_s", "x_m", "y_m", "yaw_rad"), row)) for row in
            [(10., 4., 9., 1.2), (11., 5., 9., 1.2), (13., 5., 9., -2.9), (13., 5., 10., 3.0),
             (17., 3., 8., -3.1), (17., 3., 8., -3.1), (19., 4., 7., 2.2)]]}


@pytest.mark.parametrize("seed", [0, 1, 42, 2**32 - 1])
def test_exact_framework_parity_at_every_capture_including_wrap_and_zero_dt(seed):
    t = trace(seed)
    replay = V.Replay(t)
    reference = NoisyOdometry(OdometryNoise(), seed)
    assert replay.scale_err == reference.scale_err
    assert replay.yaw_bias_rad_s == reference.yaw_bias_rad_s
    for row, pose in zip(t["captures"], replay.poses):
        reference.update((row["x_m"], row["y_m"], row["yaw_rad"]), row["t_s"])
        assert (pose.x, pose.y, pose.yaw, pose.t) == (reference.x, reference.y, reference.yaw, reference.t)
    assert V.Noise().scale_sigma == reference.params.scale_sigma
    assert V.Noise().yaw_rw_deg_per_sqrt_s == reference.params.yaw_rw_deg_per_sqrt_s
    assert V.Noise().yaw_bias_sigma_deg_s == reference.params.yaw_bias_sigma_deg_s


def test_deterministic_replay_independent_of_query_schedule():
    full = trace()
    vo = V.DeadReckoning()
    for n in range(1, len(full["captures"]) + 1):
        partial = {**full, "captures": full["captures"][:n]}
        assert vo.vo(partial) == V.DeadReckoning().vo(partial)
    assert vo.vo(full) == vo.vo(full)
    assert vo.vo(trace(1)) != vo.vo(trace(2))


def straight():
    return {"seed": 7, "captures": [{"t_s": 0., "x_m": 20., "y_m": -5., "yaw_rad": math.pi / 2},
                                   {"t_s": 10., "x_m": 20., "y_m": 5., "yaw_rad": math.pi / 2}]}


@pytest.mark.parametrize("heading, expected", [(0, [100, 80]), (90, [120, 100]), (180, [100, 120]), (-90, [80, 100])])
def test_anchor_projection_from_forward_left_to_clockwise_picture(heading, expected):
    t = straight()
    vo = V.DeadReckoning(V.Noise(0, 0, 0))
    initial = {**t, "captures": t["captures"][:1]}
    assert vo.vo_anchor({"xy": [100, 100], "heading_deg": heading, "m_per_px": .5, "sd_px": 3}, initial) == {
        "anchored": True, "at_path_m": 0, "on_map": True}
    answer = vo.vo(t)
    assert answer["dx_m"] == 10 and answer["dy_m"] == 0
    assert answer["map"] == {"xy": expected, "heading_deg": heading % 360, "sd_px": 3}
    vo.vo_anchor({}, t)
    assert vo.vo(t) == {"since": "anchor", "dx_m": 0., "dy_m": 0., "dtheta_deg": 0, "path_m": 0.,
                        "sd_m": 0., "sd_deg": 0, "map": None}


def test_right_motion_and_clockwise_rotation_after_anchor_and_reset_keep_rng():
    t = {"seed": 9, "captures": [{"t_s": 0, "x_m": 0, "y_m": 0, "yaw_rad": 0},
                                  {"t_s": 1, "x_m": 0, "y_m": 0, "yaw_rad": -math.pi/2},
                                  {"t_s": 2, "x_m": 0, "y_m": -2, "yaw_rad": -math.pi/2}]}
    v = V.DeadReckoning(V.Noise(0,0,0))
    assert v.vo(t)["dy_m"] == 2 and v.vo(t)["dtheta_deg"] == 90
    v.vo_anchor({"xy":[20,30], "heading_deg":90, "m_per_px":1}, {**t, "captures":t["captures"][:2]})
    assert v.vo(t)["map"]["xy"] == [22,30]
    assert v.vo(t)["dx_m"] == 2 and v.vo(t)["dtheta_deg"] == 0
    noisy = V.DeadReckoning()
    prefix = {**t, "captures":t["captures"][:2]}
    noisy.vo_anchor({}, prefix)
    before = noisy.vo(t)
    noisy.vo_anchor({}, prefix)
    assert noisy.vo(t) == before  # re-anchoring does not reseed noise at that point


def test_nominal_uncertainty_since_anchor_uses_unrounded_path():
    t = straight()
    v = V.DeadReckoning()
    replay = V.Replay(t)
    path = replay.poses[-1].path
    sd_deg = math.sqrt(.5**2 * 10 + (.05 * 10)**2)
    sd_m = math.sqrt((.02 * path)**2 + (path * math.radians(sd_deg))**2 / 3)
    assert v.vo(t)["sd_deg"] == round(sd_deg)
    assert v.vo(t)["sd_m"] == round(sd_m, 1)
    v.vo_anchor({"xy":[0,0], "heading_deg":0, "m_per_px":.5, "sd_px":4}, {**t,"captures":t["captures"][:1]})
    assert v.vo(t)["map"]["sd_px"] == round(math.hypot(4,sd_m/.5),1)


@pytest.mark.parametrize("value", [{"xy":[1,2]}, {"xy":[1,2,3]}, {"m_per_px":0}, {"sd_px":-1},
                                    {"heading_deg":361}, {"xy":[True,2],"heading_deg":0,"m_per_px":1},
                                    {"truth":1}, {"m_per_px":float("nan")}, [], {"sd_px":False}])
def test_anchor_schema_rejects_invalid_values_without_changing_state(value):
    v = V.DeadReckoning()
    before = v.vo(trace())
    with pytest.raises(ValueError):
        v.vo_anchor(value, trace())
    assert v.vo(trace()) == before


@pytest.mark.parametrize("change", [lambda t:t.update(seed=True), lambda t:t.update(seed=-1),
    lambda t:t.update(captures=[]), lambda t:t.update(truth=42),
    lambda t:t["captures"][1].update(t_s=0), lambda t:t["captures"][0].update(x_m=float("inf")),
    lambda t:t["captures"][0].update(true_x=1), lambda t:t["captures"][0].pop("yaw_rad")])
def test_trace_schema_is_closed_finite_and_monotonic(change):
    t = trace()
    change(t)
    with pytest.raises(ValueError):
        V.DeadReckoning().vo(t)


def test_anchor_refuses_a_different_history():
    v = V.DeadReckoning()
    v.vo_anchor({}, trace())
    changed = trace()
    changed["captures"][0]["x_m"] += 1
    with pytest.raises(ValueError, match="history"):
        v.vo(changed)
    with pytest.raises(ValueError, match="history"):
        v.vo(trace(1))


def test_localizers_import_no_evaluator_or_runner_even_inside_functions():
    for path in Path(V.__file__).parent.glob("*.py"):
        imports = [n.module or "" for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.ImportFrom)]
        imports += [a.name for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.Import) for a in n.names]
        assert not any(n.startswith(("mapnav_eval", "mapnav_runner")) for n in imports)
    source = ast.parse(Path(V.__file__).read_text())
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("open", "eval", "exec", "__import__")
                   for n in ast.walk(source))
