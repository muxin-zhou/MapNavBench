"""The built-in followers: ``harness`` (the default), ``navverse_waypoint`` and ``nav2_rpp``, each constant with its
source. Importing ``mapnav_eval.sim.followers`` registers them."""
from __future__ import annotations

import math
from typing import Any, Dict

from . import FollowerSpec, register
from .pieces import follow_pieces, tracker_pieces

_NV = "NavVerse navverse/sim.py _init_control_state, default-robot branch"
_RECORD = "the evaluation package's records/followers/go2_navverse_tuning_2026-10-18"
_GO2_TUNE = ("tuned on the Go2 in Isaac 2026-10-18 (flat stage, collision off; objective: every run done, smallest "
             f"worst corner miss, stopping error within term_dist; {_RECORD})")
_N2 = "Nav2 jazzy default (nav2_regulated_pure_pursuit_controller/src/parameter_handler.cpp)"
_EXECUTOR = "ExecutorParams (mapnav_eval.sim.params)"


def _build_navverse_waypoint(constants: Dict[str, Any], control_dt: float):
    from .navverse import WaypointFollower
    return WaypointFollower(**constants)                  # NavVerse's law has no time step


def _navverse_pieces(start_xy, pts, c: Dict[str, Any]):
    return follow_pieces(start_xy, pts, term_dist=float(c["term_dist"]), arrive_dist=float(c["arrive_dist"]),
                         lookahead=float(c["lookahead_distance"]))


def _navverse_unicycle(c: Dict[str, Any]) -> bool:
    """The profile commands no sideways motion (max_vel[1] == 0)."""
    return float(c["max_vel"][1]) == 0.0


def _navverse_turn_in_place(c: Dict[str, Any]) -> Dict[str, Any]:
    """NavVerse's law turns in place when its stopping distance is infinite: only its yaw law acts."""
    return dict(c, term_dist=math.inf)


def _build_nav2_rpp(constants: Dict[str, Any], control_dt: float):
    from .nav2_rpp import Nav2RPPFollower
    return Nav2RPPFollower(constants, control_dt)


def _nav2_pieces(start_xy, pts, c: Dict[str, Any]):
    lookahead = float(c["max_lookahead_dist"] if c["use_velocity_scaled_lookahead_dist"] else c["lookahead_dist"])
    return tracker_pieces(start_xy, pts, goal_tol=float(c["xy_goal_tolerance"]), lookahead=lookahead)


register(FollowerSpec(
    name="harness", kind="primitive",
    description="the harness executor: turn in place (done at <= turn_tol_deg by odometry), then a straight walk "
                "with heading hold ended at the odometry distance; stop-only safety layer",
    defaults={}, sources={}, origin="mapnav_eval.sim.backend_sim (the harness executor), unchanged",
    modules=("mapnav_eval.sim.backend_sim",)))

register(FollowerSpec(
    name="navverse_waypoint", kind="waypoint",
    description="NavVerse's WaypointFollower: P control on the body-frame error to a lookahead waypoint, turn "
                "in place first when more than 30 deg off (prefer_forward), ended within term_dist of the last "
                "waypoint; unicycle profile (no sideways command) under the shared executor's speed limits, with "
                "the lookahead and yaw gain tuned on the Go2 and the final-heading tolerance taken from the "
                "executor's turn rule (2026-10-18)",
    defaults={
        "max_vel": lambda e: (e.walk_speed_m_s, 0.0, e.turn_max_rate_rad_s),
        "min_vel": lambda e: (min(0.35, e.walk_speed_m_s), 0.0, e.turn_min_rate_rad_s),
        "kp": (5.0, 1.5, 8.0),
        "ki": (0.0, 0.0, 0.0),
        "kd": (0.0, 0.0, 0.0),
        "max_integral": (5.0, 5.0, 3.0),
        "arrive_dist": 0.1,
        "arrive_yaw": math.radians(15.0),
        "term_dist": 0.05,
        "term_yaw": lambda e: math.radians(e.turn_stop_deg),
        "lookahead_distance": 0.1,
        "prefer_forward": True,
        "lateral_deadband": 0.0,
        "lateral_turn_damping_yaw": 0.0,
    },
    sources={
        "max_vel": "shared executor: walk_speed_m_s, no sideways motion, turn_max_rate_rad_s (never faster than "
                   "the harness executor commands)",
        "min_vel": f"forward 0.35 m/s ({_NV}, capped at walk_speed_m_s); turn: executor turn_min_rate_rad_s "
                   f"(the Go2 policy barely turns below about 0.2 rad/s; {_EXECUTOR})",
        "kp": f"forward and sideways: {_NV}; yaw 8.0 ({_NV}: 5.0): {_GO2_TUNE}; at lookahead 0.1 m the worst "
              "stopping error on the 10 suite paths was 0.038 m against 0.051 m at 5.0, and 1.2 s less in all",
        "ki": "NavVerse WaypointFollower default", "kd": "NavVerse WaypointFollower default",
        "max_integral": "NavVerse WaypointFollower default",
        "arrive_dist": _NV, "arrive_yaw": _NV, "term_dist": _NV,
        "term_yaw": "shared executor: turn_stop_deg (the harness drives a turn to 0.5 deg, then stands: the Go2 "
                    f"rotates back 1.5-3 deg once a turn stops; {_EXECUTOR}). On the Go2 (2026-10-18), true final "
                    "heading 1.4-2.8 deg on 4 final-heading paths, noise off; 1.7-3.4 deg at 1.5 deg; 4.0 deg at the "
                    f"executor's 3 deg done-tolerance ({_RECORD})",
        "lookahead_distance": f"0.1 m ({_NV}: 0.5 m): {_GO2_TUNE}; swept 0 to 0.5 m: worst corner miss 0.06 m "
                              "at <= 0.1 m against 0.35 m at 0.5 m (0.5 m turns 0.5 m before a corner and walks "
                              "the diagonal); cost: it stops and turns at each corner, 3.5 % more time on the 10 "
                              "suite paths, 12.6 % on 6 shapes the search never ran (a dense zigzag: 45 %)",
        "prefer_forward": "NavVerse's turtlebot profile (its unicycle robot): turn in place when more than 30 deg "
                          "off; the Go2 runs as a unicycle here (no sideways command)",
        "lateral_deadband": "NavVerse WaypointFollower default",
        "lateral_turn_damping_yaw": "NavVerse WaypointFollower default",
    },
    build=_build_navverse_waypoint, pieces=_navverse_pieces, unicycle=_navverse_unicycle,
    turn_in_place=_navverse_turn_in_place,
    origin="NavVerse-Benchmark navverse/path_following.py @8b89bfe (Apache-2.0), ported in "
           "mapnav_eval.sim.followers.navverse",
    modules=(__name__, "mapnav_eval.sim.followers.navverse")))

register(FollowerSpec(
    name="nav2_rpp", kind="path",
    description="Nav2's Regulated Pure Pursuit (Macenski et al., Autonomous Robots 2023): steers on the circle "
                "through a point lookahead_dist ahead on the path; the speed is regulated down on sharp path "
                "curvature and on the approach to the goal; turns in place while the path is more than "
                "rotate_to_heading_min_angle off, and to a requested final heading; ended by Nav2's "
                "SimpleGoalChecker; unicycle (no sideways command) under the shared executor's speed limits",
    defaults={
        "desired_linear_vel": lambda e: e.walk_speed_m_s,
        "lookahead_dist": 0.6, "min_lookahead_dist": 0.3, "max_lookahead_dist": 0.9, "lookahead_time": 1.5,
        "use_velocity_scaled_lookahead_dist": False,
        "rotate_to_heading_angular_vel": lambda e: e.turn_max_rate_rad_s,
        "min_approach_linear_velocity": 0.25, "approach_velocity_scaling_dist": 0.6,
        "use_regulated_linear_velocity_scaling": True, "regulated_linear_scaling_min_radius": 0.9,
        "regulated_linear_scaling_min_speed": 0.25,
        "use_fixed_curvature_lookahead": False, "curvature_lookahead_dist": 0.6,
        "interpolate_curvature_after_goal": False,
        "use_rotate_to_heading": True, "rotate_to_heading_min_angle": 0.785, "max_angular_accel": 3.2,
        "stateful": True,
        "max_robot_pose_search_dist": 1.5, "costmap_extent_m": 1.5, "path_resolution_m": 0.05,
        "xy_goal_tolerance": 0.05,
        "yaw_goal_tolerance": lambda e: math.radians(e.turn_tol_deg),
        "goal_checker_stateful": True, "symmetric_yaw_tolerance": False,
        "speed_feedback": "commanded",
    },
    sources={
        "desired_linear_vel": f"shared executor: walk_speed_m_s ({_N2}: 0.5)",
        "rotate_to_heading_angular_vel": f"shared executor: turn_max_rate_rad_s ({_N2}: 1.8; the Go2 policy is "
                                         "trained on |wz| <= 1 rad/s)",
        "min_approach_linear_velocity": "set for this harness (2026-10-18): Nav2's regulation floor "
                                        "(regulated_linear_scaling_min_speed, 'to ensure process is still "
                                        f"achievable'), because the 0.05 m/s default ({_N2}) is inside the Go2 "
                                        "policy's dead zone: open-loop probe 2026-10-18, model_2298, commanded -> "
                                        "achieved forward speed 0.10 -> 0.001, 0.15 -> 0.077, 0.20 -> 0.163, "
                                        "0.25 -> 0.221 m/s; with 0.05 the Go2 stood still 0.13-0.17 m short of "
                                        "every goal",
        **{k: _N2 for k in ("lookahead_dist", "min_lookahead_dist", "max_lookahead_dist", "lookahead_time",
                            "use_velocity_scaled_lookahead_dist",
                            "approach_velocity_scaling_dist", "use_regulated_linear_velocity_scaling",
                            "regulated_linear_scaling_min_radius", "regulated_linear_scaling_min_speed",
                            "use_fixed_curvature_lookahead", "curvature_lookahead_dist",
                            "interpolate_curvature_after_goal", "use_rotate_to_heading",
                            "rotate_to_heading_min_angle", "max_angular_accel", "stateful")},
        "max_robot_pose_search_dist": f"{_N2}: half the local costmap's width (Nav2's default local costmap: "
                                      "3 m)",
        "costmap_extent_m": "Nav2 path_handler: the plan is cropped at half the local costmap's larger side "
                            "(3 m default)",
        "path_resolution_m": "Nav2's default costmap resolution: a global planner hands the controller a pose "
                             "per cell",
        "xy_goal_tolerance": "set for this harness (2026-10-18): the end tolerance of the NavVerse port (term_dist "
                             "0.05 m), so the waypoint followers end by one rule (Nav2 SimpleGoalChecker default: "
                             "0.25 m)",
        "yaw_goal_tolerance": "shared executor: turn_tol_deg (Nav2 SimpleGoalChecker default: 0.25 rad); no "
                              "final heading requested: any heading",
        "goal_checker_stateful": "Nav2 SimpleGoalChecker default",
        "symmetric_yaw_tolerance": "Nav2 SimpleGoalChecker default",
        "speed_feedback": "set for this harness (2026-10-18): the speed the controller limits its acceleration "
                          "against is the last command, as Nav2's velocity smoother does by default (feedback "
                          "OPEN_LOOP); with the odometry speed ('odometry') the turn in place (command <= measured "
                          "+ max_angular_accel * dt) never starts on a robot that does not move at small commands: "
                          "Go2 trace 2026-10-18, square_3m second piece, command 0.064 rad/s for 30 s with the "
                          "robot still",
    },
    build=_build_nav2_rpp, pieces=_nav2_pieces,
    origin="Nav2 (ros-navigation/navigation2) jazzy @58e4019e: nav2_regulated_pure_pursuit_controller and "
           "nav2_util geometry_utils (Apache-2.0), nav2_controller SimpleGoalChecker (BSD-3-Clause), ported in "
           "mapnav_eval.sim.followers.nav2_rpp",
    modules=(__name__, "mapnav_eval.sim.followers.nav2_rpp")))
