"""The Nav2 Regulated Pure Pursuit port reproduces Nav2's ORIGINAL controller step for step.

``data/followers/nav2_rpp_golden.json.gz`` was recorded by ``data/followers/make_nav2_rpp_golden.py`` from Nav2's own
regulated_pure_pursuit_controller.cpp and path_handler.cpp (branch jazzy; commit and sha256 of every source in the file),
compiled unmodified against the stand-in ROS headers of ``data/followers/nav2_rpp_reference/``, and from Nav2's
SimpleGoalChecker::isGoalReached. Replaying the recorded inputs through the port must give the same command at every
step, the same branch (turning in place or not, the xy-tolerance latch) and the same number of plan poses left after
pruning. The commands agree to TOL: the reference takes yaw through tf2 quaternions and distances through glibc's
hypot, the port takes angles directly and CPython's math.hypot (its own implementation), so the last bits can differ.

The harness side: ``Nav2RPPFollower`` refuses a plan spacing Nav2 has no defined behaviour for, ``tracker_pieces``
splits only paths that return near their end, and the follower reaches paths in closed loop on the CPU kinematic body.
"""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from mapnav_eval.sim import Pose2D
from mapnav_eval.sim.followers import FollowerConfig, get
from mapnav_eval.sim.followers.nav2_rpp import (Nav2RPPFollower, RegulatedPurePursuitController, SimpleGoalChecker,
                                                circle_segment_intersection, first_after_integrated_distance,
                                                min_by, normalize_angle)
from mapnav_eval.sim.followers.pieces import tracker_pieces
from mapnav_eval.sim.params import ExecutorParams

from eval_support import follower

GOLDEN = json.loads(gzip.decompress((Path(__file__).parent / "data" / "followers" / "nav2_rpp_golden.json.gz")
                                    .read_bytes()))
NAV2_COMMIT = "58e4019eb149ed4387938d9cd13f38659b86f754"
TOL = 1e-9


def test_golden_is_from_the_pinned_source():
    assert GOLDEN["nav2_commit"] == NAV2_COMMIT and GOLDEN["nav2_branch"] == "jazzy"
    assert len(GOLDEN["source_sha256"]) == 8
    rows = [r for s in GOLDEN["scenarios"] for r in s["expected"]]
    assert len(rows) > 5000
    assert any(r[0] is None for r in rows)                          # Nav2 threw InvalidPath
    assert any(r[2] for r in rows) and not all(r[2] for r in rows)  # turning in place, and driving
    assert any(r[3] for r in rows)                                  # the xy-tolerance latch
    names = {s["name"].split("/")[0] for s in GOLDEN["scenarios"]}
    # "bench" is the group name the recording gave the follower's own settings (the golden file is kept byte-identical)
    assert {"bench", "nav2_defaults", "not_stateful", "fixed_curvature_lookahead"} <= names
    answers = [a for c in GOLDEN["goal_checker"] for a in c["expected"]]
    assert any(answers) and not all(answers)
    assert any(c["symmetric"] for c in GOLDEN["goal_checker"])


@pytest.mark.parametrize("scenario", GOLDEN["scenarios"], ids=lambda s: s["name"])
def test_controller_replays_the_original(scenario):
    params = dict(scenario["params"], costmap_extent_m=scenario["costmap_side_m"] / 2.0)
    c = RegulatedPurePursuitController(params, scenario["dt"])
    c.set_plan(np.array(scenario["plan"], float))
    for k, ((x, y, yaw, vx, wz), (lin, ang, rotating, reached_xy, plan_left)) in enumerate(
            zip(scenario["steps"], scenario["expected"])):
        got = c.compute_velocity_commands((x, y, yaw), (vx, wz), scenario["xy_tol"])
        where = f"step {k} of {len(scenario['steps'])}"
        assert len(c.path_handler.global_plan) == plan_left, where
        if lin is None:
            assert got is None, where
            continue
        assert got is not None, where
        assert got[0] == pytest.approx(lin, abs=TOL) and got[1] == pytest.approx(ang, abs=TOL), where
        assert (c.is_rotating_to_heading, c.has_reached_xy_tolerance) == (bool(rotating), bool(reached_xy)), where


@pytest.mark.parametrize("case", GOLDEN["goal_checker"], ids=lambda c: f"xy{c['xy_tol']:.3f}_s{int(c['stateful'])}"
                                                                       f"_m{int(c['symmetric'])}")
def test_goal_checker_replays_the_original(case):
    chk = SimpleGoalChecker(case["xy_tol"], case["yaw_tol"], case["stateful"], case["symmetric"])
    assert [chk.is_goal_reached(tuple(q), tuple(case["goal"])) for q in case["queries"]] == case["expected"]


def test_helpers_follow_nav2():
    assert normalize_angle(math.pi) == pytest.approx(math.pi)       # angles.h maps +pi to +pi, -pi to +pi
    assert normalize_angle(-math.pi) == pytest.approx(math.pi)
    assert normalize_angle(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert min_by([3.0, 1.0, 2.0, 1.0]) == 3                        # Nav2's min_by keeps the LAST minimum (<=)
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    assert first_after_integrated_distance(pts, 1.5) == 2           # the first pose past 1.5 m along the path
    assert first_after_integrated_distance(pts, 10.0) == len(pts)
    x, y = circle_segment_intersection((0.0, 0.0), (2.0, 0.0), 1.0)
    assert (x, y) == pytest.approx((1.0, 0.0))


def test_ties_follow_nav2_operators():
    """Exact ties never occur in the golden replay (continuous inputs; the reference also takes yaw through
    quaternions), so the comparison operators at the thresholds are pinned here against Nav2's source text:
    ``fabs(angle_to_path) > rotate_to_heading_min_angle``, ``dx * dx + dy * dy > xy_goal_tolerance_sq_``,
    ``fabs(dyaw) <= yaw_goal_tolerance_``. (``radius < min_radius`` needs no pin: the regulation is continuous there.)"""
    params = dict(GOLDEN["scenarios"][0]["params"], costmap_extent_m=1.5, rotate_to_heading_min_angle=0.0)
    c = RegulatedPurePursuitController(params, 0.02)
    assert c.should_rotate_to_path((1.0, 0.0)) == (False, 0.0)       # angle 0 is not > 0: drive, do not turn
    chk = SimpleGoalChecker(0.5, 0.0, stateful=False)
    assert chk.is_goal_reached((0.5, 0.0, 0.0), (0.0, 0.0, 0.0))    # 0.25 is not > 0.25, and |0| <= 0
    assert not chk.is_goal_reached((0.5000001, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_follower_refuses_a_plan_nav2_cannot_take():
    constants = get("nav2_rpp").resolve(ExecutorParams(), {})
    Nav2RPPFollower(constants, 0.02)
    with pytest.raises(ValueError, match="path_resolution_m"):
        Nav2RPPFollower(dict(constants, path_resolution_m=constants["max_robot_pose_search_dist"]), 0.02)
    with pytest.raises(ValueError, match="speed_feedback"):
        Nav2RPPFollower(dict(constants, speed_feedback="measured"), 0.02)


@pytest.mark.parametrize("pts,expect", [
    ([[3.0, 0.0]], [(0, 1)]),
    ([[3.0, 0.0], [3.0, 3.0]], [(0, 2)]),                                    # a corner: one piece
    ([[2.0, 1.0], [4.0, -1.0], [6.0, 1.0], [8.0, -1.0]], [(0, 4)]),           # a zigzag: one piece
    ([[3.0, 0.0], [0.0, 0.0]], [(0, 1), (1, 2)]),                            # a reversal
    ([[3.0, 0.0], [3.0, 3.0], [0.0, 3.0], [0.0, 0.0]], [(0, 3), (3, 4)]),     # a loop back to the start
], ids=["straight", "corner", "zigzag", "reversal", "loop"])
def test_tracker_pieces_split_only_returns(pts, expect):
    assert tracker_pieces((0.0, 0.0), np.array(pts), goal_tol=0.05, lookahead=0.6) == expect


def test_nav2_rpp_reaches_a_path(make_follower_sim):
    sim, be = make_follower_sim(follower=follower("nav2_rpp"), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[3.0, 0.0], [3.0, 3.0]])
    assert rep.ending == "done" and rep.pieces == 1 and rep.waypoints_reached == 2
    assert rep.final_error_m <= 0.05 + 0.01                         # xy_goal_tolerance, plus one control period
    assert math.hypot(be.x - 3.0, be.y - 3.0) <= 0.07                # noise off: the true pose agrees with odometry
    assert rep.odom_path_m >= rep.commanded_path_m - 0.3            # regulated pure pursuit cuts the corner a little


def test_nav2_rpp_reversal_and_final_heading(make_follower_sim):
    sim, _ = make_follower_sim(follower=follower("nav2_rpp"), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[3.0, 0.0], [0.0, 0.0]])
    assert rep.ending == "done" and rep.pieces == 2 and rep.final_error_m <= 0.06
    assert rep.odom_path_m >= 5.5                                    # it went out and came back
    rep = sim.follow_path([[2.0, 1.0]], final_yaw_deg=90.0)
    assert rep.ending == "done"
    assert abs(((sim.odometry().yaw_deg - 90.0) + 180.0) % 360.0 - 180.0) <= 3.0 + 0.5


@pytest.mark.parametrize("feedback,ending", [("commanded", "done"), ("odometry", "timeout")])
def test_nav2_rpp_turns_on_a_robot_with_a_turn_dead_zone(make_follower_sim, feedback, ending):
    """A body that does not turn below 0.15 rad/s (the Go2 policy: 0.1 -> 0.002, 0.2 -> 0.07 rad/s). Against the
    measured turn rate, Nav2's acceleration limit lets the turn in place start at 0.064 rad/s, inside the dead zone,
    so it never starts; against the last command (the default) it ramps up and the final heading is reached."""
    sim, _ = make_follower_sim(follower=follower("nav2_rpp", speed_feedback=feedback), noise=False,
                               backend_kw={"yaw_deadzone_rad_s": 0.15})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[2.0, 1.0]], final_yaw_deg=90.0)
    assert rep.ending == ending and rep.final_error_m <= 0.05 + 0.01      # the point is reached either way
    yaw_err = abs(((sim.odometry().yaw_deg - 90.0) + 180.0) % 360.0 - 180.0)
    assert yaw_err <= 3.0 + 0.5 if ending == "done" else yaw_err > 45.0   # odometry: the turn never started


def test_nav2_rpp_is_named_in_the_run_rules(make_follower_sim):
    sim, _ = make_follower_sim(follower=FollowerConfig(name="nav2_rpp", params={}))
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="rpp")
    rules = sim._eval_truth()["run_rules"]["follower"]
    assert rules["name"] == "nav2_rpp" and rules["constants"]["min_approach_linear_velocity"] == 0.25
    assert "mapnav_eval.sim.followers.nav2_rpp" in rules["code"]["sha256"]
