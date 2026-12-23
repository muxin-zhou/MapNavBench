# Derived from Nav2 (https://github.com/ros-navigation/navigation2), branch jazzy at 58e4019e.
# Under the Apache License, Version 2.0 (a copy is in framework/eval/licenses/Nav2-Apache-2.0.txt):
#   nav2_regulated_pure_pursuit_controller/src/regulated_pure_pursuit_controller.cpp
#     Copyright (c) 2020 Shrijit Singh; Copyright (c) 2020 Samsung Research America
#   nav2_regulated_pure_pursuit_controller/src/path_handler.cpp, include/.../regulation_functions.hpp,
#     src/parameter_handler.cpp (the defaults), Copyright (c) 2022 Samsung Research America
#   nav2_util/include/nav2_util/geometry_utils.hpp (min_by, first_after_integrated_distance, calculate_path_length),
#     Copyright (c) 2019 Intel Corporation
# Under the BSD 3-Clause License (its notice is in framework/eval/licenses/Nav2-simple_goal_checker-BSD-3-Clause.txt):
#   nav2_controller/plugins/simple_goal_checker.cpp (SimpleGoalChecker), Copyright (c) 2017, Locus Robotics
#
# MODIFIED by the MapNavBench authors (2026-10-18). Every branch of the ported functions, their constants and their
# order of evaluation are kept; framework/eval/tests/test_followers_nav2_rpp_port.py replays golden vectors recorded from
# the original C++ (regulated_pure_pursuit_controller.cpp and path_handler.cpp compiled unmodified against stand-in
# ROS headers, and SimpleGoalChecker::isGoalReached; tests/data/followers/make_nav2_rpp_golden.py). The changes:
#   - Python, no ROS: poses are (x, y, yaw) rows; the plan, the robot pose and the goal are in one frame (the odometry
#     frame), so the tf2 transforms reduce to a planar change of frame; no publishers, no parameter callbacks;
#   - not ported (each needs a costmap or a path with direction changes, which the harness gives no follower):
#     cost-regulated speed scaling (use_cost_regulated_linear_velocity_scaling), collision detection
#     (use_collision_detection), reversing (allow_reversing), cancel deceleration (use_cancel_deceleration);
#   - the plan is cropped at ``costmap_extent_m`` (Nav2: half the larger side of the local costmap);
#   - the controller server's loop, reduced to one control period: check the goal with the goal checker (the server
#     checks it after publishing a command computed at the same pose, and then publishes zero), else compute the
#     command; the speed handed to the controller is, by ``speed_feedback``, the last command ("commanded": the
#     OPEN_LOOP feedback Nav2's velocity smoother uses by default) or the odometry pose difference over the last
#     control period ("odometry"; Nav2's controller server hands it the smoothed odometry twist);
#   - an empty transformed plan returns ``None`` instead of throwing nav2_core::InvalidPath.
"""Nav2's Regulated Pure Pursuit controller (Macenski et al., Autonomous Robots 2023), ported for
``mapnav_eval``.

``RegulatedPurePursuitController`` and ``SimpleGoalChecker`` are the Nav2 classes; ``Nav2RPPFollower`` drives them the way
Nav2's controller server does, behind the follower interface (``update`` -> (vx, vy, wz), ``arrived_at_goal``,
``current_wp_idx``, ``last_event``). The plan handed to the controller is the agent's waypoint polyline from the start
pose, with a pose every ``path_resolution_m`` (a Nav2 global planner hands the controller a pose per costmap cell); each
pose faces along its segment and the last one faces the requested final heading (if any).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

NO_YAW_ABOVE = 10.0      # the bench's waypoint convention (NavVerse's): a yaw above 10 rad means "no heading requested"
SPEED_FEEDBACK = ("commanded", "odometry")
FREE_SPACE = 0           # nav2_costmap_2d: free cell (the cost at the robot pose when the bench gives no costmap)


def normalize_angle(a: float) -> float:
    """angles::normalize_angle: into (-pi, pi]."""
    result = math.fmod(a + math.pi, 2.0 * math.pi)
    if result <= 0.0:
        return result + math.pi
    return result - math.pi


def shortest_angular_distance(frm: float, to: float) -> float:
    """angles::shortest_angular_distance."""
    return normalize_angle(to - frm)


# ------------------------------------------------------------------------------------------ nav2_util::geometry_utils
def min_by(values) -> int:
    """Index of the minimum; on ties the LAST one (Nav2 compares with <=). Empty: returns len (the end)."""
    if len(values) == 0:
        return 0
    lowest, lowest_i = values[0], 0
    for i in range(1, len(values)):
        if values[i] <= lowest:
            lowest, lowest_i = values[i], i
    return lowest_i


def first_after_integrated_distance(xy: np.ndarray, distance: float) -> int:
    """First index after which the path length from index 0 exceeds ``distance``; len(xy) (the end) if never."""
    n = len(xy)
    if n == 0:
        return 0
    d = 0.0
    for i in range(n - 1):
        d += math.hypot(xy[i][0] - xy[i + 1][0], xy[i][1] - xy[i + 1][1])
        if d > distance:
            return i + 1
    return n


def calculate_path_length(xy: np.ndarray, start_index: int = 0) -> float:
    if start_index + 1 >= len(xy):
        return 0.0
    total = 0.0
    for i in range(start_index, len(xy) - 1):
        total += math.hypot(xy[i][0] - xy[i + 1][0], xy[i][1] - xy[i + 1][1])
    return total


# ------------------------------------------------------------------------------------------------- heuristics
def curvature_constraint(raw_linear_vel: float, curvature: float, min_radius: float) -> float:
    radius = abs(1.0 / curvature) if curvature != 0.0 else math.inf
    if radius < min_radius:
        return raw_linear_vel * (1.0 - (abs(radius - min_radius) / min_radius))
    return raw_linear_vel


def approach_velocity_scaling_factor(transformed_path: np.ndarray, approach_velocity_scaling_dist: float) -> float:
    remaining_distance = calculate_path_length(transformed_path)
    if remaining_distance < approach_velocity_scaling_dist:
        last = transformed_path[-1]
        return math.hypot(last[0], last[1]) / approach_velocity_scaling_dist
    return 1.0


def approach_velocity_constraint(constrained_linear_vel: float, path: np.ndarray, min_approach_velocity: float,
                                 approach_velocity_scaling_dist: float) -> float:
    velocity_scaling = approach_velocity_scaling_factor(path, approach_velocity_scaling_dist)
    approach_vel = constrained_linear_vel * velocity_scaling
    if approach_vel < min_approach_velocity:
        approach_vel = min_approach_velocity
    return min(constrained_linear_vel, approach_vel)


def calculate_curvature(px: float, py: float) -> float:
    carrot_dist2 = px * px + py * py
    if carrot_dist2 > 0.001:
        return 2.0 * py / carrot_dist2
    return 0.0


def circle_segment_intersection(p1: Tuple[float, float], p2: Tuple[float, float], r: float) -> Tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dr2 = dx * dx + dy * dy
    D = x1 * y2 - x2 * y1
    d1 = x1 * x1 + y1 * y1
    d2 = x2 * x2 + y2 * y2
    dd = d2 - d1
    sqrt_term = math.sqrt(r * r * dr2 - D * D)
    sgn = math.copysign(1.0, dd)
    return (D * dy + sgn * dx * sqrt_term) / dr2, (-D * dx + sgn * dy * sqrt_term) / dr2


# ------------------------------------------------------------------------------------------------ PathHandler
class PathHandler:
    """The global plan (rows x, y, yaw in the plan frame) and its pruning / change to the robot frame."""

    def __init__(self, costmap_extent_m: float):
        self.costmap_extent_m = float(costmap_extent_m)
        self.global_plan = np.zeros((0, 3))
        self.pruned = 0                                   # poses erased from the front so far (bench bookkeeping)

    def set_plan(self, plan: np.ndarray) -> None:
        self.global_plan = np.array(plan, dtype=float)
        self.pruned = 0

    def transform_global_plan(self, robot: Tuple[float, float, float], max_robot_pose_search_dist: float,
                              reject_unit_path: bool = False) -> Optional[np.ndarray]:
        plan = self.global_plan
        if len(plan) == 0:
            raise ValueError("Received plan with zero length")
        if reject_unit_path and len(plan) == 1:
            raise ValueError("Received plan with length of one")
        rx, ry, ryaw = robot
        upper = first_after_integrated_distance(plan[:, :2], max_robot_pose_search_dist)
        dists = [math.hypot(rx - p[0], ry - p[1]) for p in plan[:upper]]
        begin = min_by(dists) if upper > 0 else upper
        # at least 2 points on the transformed plan, and the global plan never pruned below 2 points
        if upper != 0 and len(plan) > 1 and begin == upper - 1:
            # Nav2: std::prev twice. With upper == 1 (the plan's first segment longer than max_robot_pose_search_dist)
            # that iterator is before the plan's start, which is undefined behaviour; the port clamps to the first
            # pose, and Nav2RPPFollower refuses a path resolution that could reach it.
            begin = max(upper - 2, 0)
        end = len(plan)
        for i in range(begin, len(plan)):
            if math.hypot(plan[i][0] - rx, plan[i][1] - ry) > self.costmap_extent_m:
                end = i
                break
        c, s = math.cos(ryaw), math.sin(ryaw)
        seg = plan[begin:end]
        dx, dy = seg[:, 0] - rx, seg[:, 1] - ry
        out = np.stack([c * dx + s * dy, -s * dx + c * dy, [normalize_angle(y - ryaw) for y in seg[:, 2]]], axis=1) \
            if len(seg) else np.zeros((0, 3))
        self.global_plan = plan[begin:]
        self.pruned += begin
        if len(out) == 0:
            return None                                   # Nav2: throws nav2_core::InvalidPath
        return out


# -------------------------------------------------------------------------------------------- the controller
class RegulatedPurePursuitController:
    def __init__(self, params: dict, control_duration: float):
        self.p = dict(params)
        if self.p.get("allow_reversing"):
            raise ValueError("allow_reversing is not ported")
        if not self.p["use_fixed_curvature_lookahead"] and self.p["interpolate_curvature_after_goal"]:
            self.p["interpolate_curvature_after_goal"] = False   # Nav2's parameter handler disables it (with a warning)
        self.control_duration = float(control_duration)
        self.path_handler = PathHandler(self.p["costmap_extent_m"])
        self.goal_dist_tol = 0.25                         # Nav2: reasonable default before first update
        self.has_reached_xy_tolerance = False
        self.is_rotating_to_heading = False
        self.last_carrot = None

    def set_plan(self, plan: np.ndarray) -> None:
        self.has_reached_xy_tolerance = False
        self.path_handler.set_plan(plan)

    def reset(self) -> None:
        self.has_reached_xy_tolerance = False

    def get_look_ahead_distance(self, speed_linear_x: float) -> float:
        lookahead_dist = self.p["lookahead_dist"]
        if self.p["use_velocity_scaled_lookahead_dist"]:
            lookahead_dist = abs(speed_linear_x) * self.p["lookahead_time"]
            lookahead_dist = min(max(lookahead_dist, self.p["min_lookahead_dist"]), self.p["max_lookahead_dist"])
        return lookahead_dist

    @staticmethod
    def get_look_ahead_point(lookahead_dist: float, plan: np.ndarray, interpolate_after_goal: bool = False
                             ) -> Tuple[float, float]:
        idx = next((i for i in range(len(plan)) if math.hypot(plan[i][0], plan[i][1]) >= lookahead_dist), None)
        if idx is None:
            if interpolate_after_goal and len(plan) >= 2:
                last, prev = plan[-1], plan[-2]
                end_path_orientation = math.atan2(last[1] - prev[1], last[0] - prev[0])
                projected = (last[0] + math.cos(end_path_orientation) * lookahead_dist,
                             last[1] + math.sin(end_path_orientation) * lookahead_dist)
                return circle_segment_intersection((last[0], last[1]), projected, lookahead_dist)
            idx = len(plan) - 1
        elif idx != 0:
            prev = plan[idx - 1]
            return circle_segment_intersection((prev[0], prev[1]), (plan[idx][0], plan[idx][1]), lookahead_dist)
        return float(plan[idx][0]), float(plan[idx][1])

    def should_rotate_to_path(self, carrot: Tuple[float, float]) -> Tuple[bool, float]:
        angle_to_path = math.atan2(carrot[1], carrot[0])
        return (self.p["use_rotate_to_heading"] and abs(angle_to_path) > self.p["rotate_to_heading_min_angle"],
                angle_to_path)

    def should_rotate_to_goal_heading(self, carrot: Tuple[float, float]) -> bool:
        if not self.p["use_rotate_to_heading"]:
            return False
        dist_to_goal = math.hypot(carrot[0], carrot[1])
        if self.p["stateful"]:
            if not self.has_reached_xy_tolerance and dist_to_goal < self.goal_dist_tol:
                self.has_reached_xy_tolerance = True
            return self.has_reached_xy_tolerance
        return dist_to_goal < self.goal_dist_tol

    def rotate_to_heading(self, angle_to_path: float, curr_angular_z: float) -> Tuple[float, float]:
        sign = 1.0 if angle_to_path > 0.0 else -1.0
        angular_vel = sign * self.p["rotate_to_heading_angular_vel"]
        dt = self.control_duration
        lo = curr_angular_z - self.p["max_angular_accel"] * dt
        hi = curr_angular_z + self.p["max_angular_accel"] * dt
        angular_vel = min(max(angular_vel, lo), hi)
        max_vel_to_stop = math.sqrt(2 * self.p["max_angular_accel"] * abs(angle_to_path))
        if abs(angular_vel) > max_vel_to_stop:
            angular_vel = sign * max_vel_to_stop
        return 0.0, angular_vel

    def apply_constraints(self, curvature: float, pose_cost: float, path: np.ndarray, linear_vel: float,
                          sign: float) -> float:
        curvature_vel, cost_vel = linear_vel, linear_vel
        if self.p["use_regulated_linear_velocity_scaling"]:
            curvature_vel = curvature_constraint(linear_vel, curvature, self.p["regulated_linear_scaling_min_radius"])
        # use_cost_regulated_linear_velocity_scaling: not ported (needs a costmap); FREE_SPACE leaves Nav2's term idle
        linear_vel = min(cost_vel, curvature_vel)
        linear_vel = max(linear_vel, self.p["regulated_linear_scaling_min_speed"])
        linear_vel = approach_velocity_constraint(linear_vel, path, self.p["min_approach_linear_velocity"],
                                                  self.p["approach_velocity_scaling_dist"])
        linear_vel = min(max(abs(linear_vel), 0.0), self.p["desired_linear_vel"])
        return sign * linear_vel

    def compute_velocity_commands(self, pose: Tuple[float, float, float], speed: Tuple[float, float],
                                  goal_xy_tolerance: Optional[float]) -> Optional[Tuple[float, float]]:
        """(linear x, angular z) for the robot ``pose`` (plan frame) and measured ``speed`` (linear x, angular z);
        ``None`` when the transformed plan is empty (Nav2 throws InvalidPath)."""
        if goal_xy_tolerance is not None:
            self.goal_dist_tol = goal_xy_tolerance
        plan = self.path_handler.transform_global_plan(pose, self.p["max_robot_pose_search_dist"],
                                                       self.p["interpolate_curvature_after_goal"])
        if plan is None:
            return None
        lookahead_dist = self.get_look_ahead_distance(speed[0])
        curv_lookahead_dist = self.p["curvature_lookahead_dist"]
        carrot = self.get_look_ahead_point(lookahead_dist, plan)
        rotate_to_path_carrot = carrot
        self.last_carrot = carrot
        lookahead_curvature = calculate_curvature(*carrot)
        regulation_curvature = lookahead_curvature
        if self.p["use_fixed_curvature_lookahead"]:
            curvature_lookahead = self.get_look_ahead_point(curv_lookahead_dist, plan,
                                                            self.p["interpolate_curvature_after_goal"])
            rotate_to_path_carrot = curvature_lookahead
            regulation_curvature = calculate_curvature(*curvature_lookahead)
        x_vel_sign = 1.0
        linear_vel = self.p["desired_linear_vel"]
        if self.should_rotate_to_goal_heading(carrot):
            self.is_rotating_to_heading = True
            angle_to_goal = float(plan[-1][2])
            linear_vel, angular_vel = self.rotate_to_heading(angle_to_goal, speed[1])
        else:
            rotate, angle_to_heading = self.should_rotate_to_path(rotate_to_path_carrot)
            if rotate:
                self.is_rotating_to_heading = True
                linear_vel, angular_vel = self.rotate_to_heading(angle_to_heading, speed[1])
            else:
                self.is_rotating_to_heading = False
                linear_vel = self.apply_constraints(regulation_curvature, FREE_SPACE, plan, linear_vel, x_vel_sign)
                angular_vel = linear_vel * regulation_curvature
        return linear_vel, angular_vel


class SimpleGoalChecker:
    def __init__(self, xy_goal_tolerance: float, yaw_goal_tolerance: float, stateful: bool = True,
                 symmetric_yaw_tolerance: bool = False):
        self.xy_goal_tolerance = float(xy_goal_tolerance)
        self.yaw_goal_tolerance = float(yaw_goal_tolerance)
        self.stateful = bool(stateful)
        self.symmetric_yaw_tolerance = bool(symmetric_yaw_tolerance)
        self.check_xy = True

    def reset(self) -> None:
        self.check_xy = True

    def is_goal_reached(self, query: Tuple[float, float, float], goal: Tuple[float, float, float]) -> bool:
        if self.check_xy:
            dx, dy = query[0] - goal[0], query[1] - goal[1]
            if dx * dx + dy * dy > self.xy_goal_tolerance * self.xy_goal_tolerance:
                return False
            if self.stateful:
                self.check_xy = False
        query_yaw, goal_yaw = query[2], goal[2]
        if self.symmetric_yaw_tolerance:                  # symmetric robots: the goal heading or the goal heading + 180 deg
            forward = abs(shortest_angular_distance(query_yaw, goal_yaw)) <= self.yaw_goal_tolerance
            backward = abs(shortest_angular_distance(query_yaw, normalize_angle(goal_yaw + math.pi))) \
                <= self.yaw_goal_tolerance
            return forward or backward
        dyaw = shortest_angular_distance(query_yaw, goal_yaw)
        return abs(dyaw) <= self.yaw_goal_tolerance


# ---------------------------------------------------------------------------------------- the bench adapter
def dense_plan(start_xy, waypoints: np.ndarray, resolution: float, final_yaw: Optional[float]) -> Tuple[np.ndarray, list]:
    """The polyline start -> waypoints with a pose at least every ``resolution`` metres (the vertices kept exactly);
    each pose faces along the segment it ends; the first faces the first segment; the last faces ``final_yaw`` when
    given. Returns the plan and the plan index of each waypoint."""
    pts = [np.asarray(start_xy, float)[:2]] + [np.asarray(w, float)[:2] for w in waypoints]
    rows, wp_index = [[pts[0][0], pts[0][1], 0.0]], []
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.hypot(*(b - a)))
        if L < 1e-9:
            wp_index.append(len(rows) - 1)
            continue
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        n = max(1, int(math.ceil(L / resolution - 1e-9)))
        for k in range(1, n + 1):
            q = a + (b - a) * (k / n)
            rows.append([q[0], q[1], yaw])
        wp_index.append(len(rows) - 1)
    plan = np.asarray(rows, float)
    if len(plan) > 1:
        plan[0, 2] = plan[1, 2]
    if final_yaw is not None:
        plan[-1, 2] = normalize_angle(final_yaw)
    return plan, wp_index


class Nav2RPPFollower:
    """Nav2's controller server around ``RegulatedPurePursuitController`` + ``SimpleGoalChecker``, one control period
    per ``update``. Targets: rows (x, y, yaw) in the odometry frame; a yaw above 10 rad = no final heading (then the
    goal checker accepts any heading)."""

    def __init__(self, constants: dict, control_dt: float):
        self.c = dict(constants)
        self.control_dt = float(control_dt)
        if not self.c["path_resolution_m"] < self.c["max_robot_pose_search_dist"]:
            raise ValueError("path_resolution_m must be below max_robot_pose_search_dist: with a plan segment longer "
                             "than the search distance Nav2's plan transform is undefined")
        if self.c["speed_feedback"] not in SPEED_FEEDBACK:
            raise ValueError(f"speed_feedback must be one of {SPEED_FEEDBACK}, not {self.c['speed_feedback']!r}")
        self.reset()

    def reset(self) -> None:
        self.controller = RegulatedPurePursuitController(self.c, self.control_dt)
        self.goal = None
        self.goal_checker = None
        self.wp_index = []
        self.prev_pose = None
        self.last_cmd = (0.0, 0.0)
        self.arrived_at_goal = False
        self.current_wp_idx = 0
        self.last_event = None
        self.failed = None

    def _start(self, base_xy, targets: np.ndarray) -> None:
        t = np.asarray(targets, float)
        yaw = float(t[-1, 2]) if t.shape[1] > 2 else math.inf
        final_yaw = yaw if (math.isfinite(yaw) and yaw <= NO_YAW_ABOVE) else None
        plan, self.wp_index = dense_plan(base_xy, t[:, :2], self.c["path_resolution_m"], final_yaw)
        self.controller.set_plan(plan)
        self.goal = (float(plan[-1, 0]), float(plan[-1, 1]), float(plan[-1, 2]))
        yaw_tol = self.c["yaw_goal_tolerance"] if final_yaw is not None else math.pi
        self.goal_checker = SimpleGoalChecker(self.c["xy_goal_tolerance"], yaw_tol, self.c["goal_checker_stateful"],
                                              self.c["symmetric_yaw_tolerance"])

    def update(self, base_xy, base_yaw, targets) -> Tuple[float, float, float]:
        self.last_event = None
        x, y, yaw = float(base_xy[0]), float(base_xy[1]), float(base_yaw)
        if self.goal is None:
            self._start((x, y), targets)
        if self.c["speed_feedback"] == "commanded":
            speed = self.last_cmd
        elif self.prev_pose is None:
            speed = (0.0, 0.0)
        else:
            px, py, pyaw = self.prev_pose
            c, s = math.cos(pyaw), math.sin(pyaw)
            speed = ((c * (x - px) + s * (y - py)) / self.control_dt,
                     normalize_angle(yaw - pyaw) / self.control_dt)
        self.prev_pose = (x, y, yaw)
        self.last_cmd = (0.0, 0.0)
        if self.goal_checker.is_goal_reached((x, y, yaw), self.goal):
            self.arrived_at_goal = True
            self.current_wp_idx = len(self.wp_index)
            self.last_event = "reached_goal"
            return 0.0, 0.0, 0.0
        cmd = self.controller.compute_velocity_commands((x, y, yaw), speed, self.goal_checker.xy_goal_tolerance)
        pruned = self.controller.path_handler.pruned
        self.current_wp_idx = sum(1 for i in self.wp_index if i < pruned)
        if cmd is None:
            self.failed = "invalid_path"
            return 0.0, 0.0, 0.0
        self.last_cmd = (float(cmd[0]), float(cmd[1]))
        return float(cmd[0]), 0.0, float(cmd[1])


__all__ = ["Nav2RPPFollower", "PathHandler", "RegulatedPurePursuitController", "SimpleGoalChecker", "dense_plan"]
