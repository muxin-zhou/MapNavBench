"""Record golden vectors for framework/eval/tests/test_followers_nav2_rpp_port.py from Nav2's ORIGINAL controller.

The reference is Nav2's own regulated_pure_pursuit_controller.cpp and path_handler.cpp (with the package's headers,
unmodified), compiled against the stand-in ROS headers of ``nav2_rpp_reference/`` (``build.sh``), plus Nav2's
SimpleGoalChecker::isGoalReached. Scenarios: robot pose sequences along many paths under several parameter sets,
produced in closed loop by the port driving a unicycle with a velocity lag and disturbances (so the poses stay near
the path the way a robot's would), plus off-path poses for the edge branches. The reference and the port then get
the same inputs; the file stores the inputs and the reference's outputs. Inputs are rounded (poses to 1e-7 m and 1e-9
rad, speeds to 1e-6, plans to 1e-9 m) before either side sees them, which keeps the file small and changes nothing
about the comparison. Plan segments stay shorter than max_robot_pose_search_dist: beyond it Nav2's plan transform
reads before the plan's start (undefined behaviour), so there is no reference to record.

    python make_nav2_rpp_golden.py NAV2_CHECKOUT OUT.json.gz        (NAV2_CHECKOUT: navigation2, branch jazzy)
"""
import gzip
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mapnav_eval.sim.followers.nav2_rpp import RegulatedPurePursuitController, dense_plan

HERE = Path(__file__).resolve().parent
SOURCES = ("nav2_regulated_pure_pursuit_controller/src/regulated_pure_pursuit_controller.cpp",
           "nav2_regulated_pure_pursuit_controller/src/path_handler.cpp",
           "nav2_regulated_pure_pursuit_controller/src/collision_checker.cpp",
           "nav2_regulated_pure_pursuit_controller/include/nav2_regulated_pure_pursuit_controller/regulation_functions.hpp",
           "nav2_regulated_pure_pursuit_controller/include/nav2_regulated_pure_pursuit_controller/path_handler.hpp",
           "nav2_regulated_pure_pursuit_controller/include/nav2_regulated_pure_pursuit_controller/"
           "regulated_pure_pursuit_controller.hpp",
           "nav2_util/include/nav2_util/geometry_utils.hpp",
           "nav2_controller/plugins/simple_goal_checker.cpp")

BASE = dict(desired_linear_vel=0.6, lookahead_dist=0.6, min_lookahead_dist=0.3, max_lookahead_dist=0.9,
            lookahead_time=1.5, use_velocity_scaled_lookahead_dist=False, rotate_to_heading_angular_vel=1.0,
            min_approach_linear_velocity=0.05, approach_velocity_scaling_dist=0.6,
            use_regulated_linear_velocity_scaling=True, regulated_linear_scaling_min_radius=0.9,
            regulated_linear_scaling_min_speed=0.25, use_fixed_curvature_lookahead=False,
            curvature_lookahead_dist=0.6, interpolate_curvature_after_goal=False, use_rotate_to_heading=True,
            rotate_to_heading_min_angle=0.785, max_angular_accel=3.2, stateful=True, max_robot_pose_search_dist=1.5)
PARAM_SETS = {
    "bench": (dict(BASE), 0.02, 3.0),
    "nav2_defaults": (dict(BASE, desired_linear_vel=0.5, rotate_to_heading_angular_vel=1.8), 0.05, 3.0),
    "velocity_scaled_lookahead": (dict(BASE, use_velocity_scaled_lookahead_dist=True), 0.05, 3.0),
    "fixed_curvature_lookahead": (dict(BASE, use_fixed_curvature_lookahead=True, curvature_lookahead_dist=0.4,
                                       interpolate_curvature_after_goal=True), 0.05, 3.0),
    "no_rotate_to_heading": (dict(BASE, use_rotate_to_heading=False), 0.05, 3.0),
    "not_stateful": (dict(BASE, stateful=False), 0.05, 3.0),
    "approach_and_regulation": (dict(BASE, use_regulated_linear_velocity_scaling=False,
                                     approach_velocity_scaling_dist=1.0, min_approach_linear_velocity=0.1,
                                     regulated_linear_scaling_min_speed=0.1), 0.05, 3.0),
    "small_costmap": (dict(BASE, max_robot_pose_search_dist=0.8), 0.05, 2.0),
}
VARIANTS = {"dense": 0.05, "coarse": 0.5}       # plan spacing (m); both below every max_robot_pose_search_dist


def arc(r, deg, step=10.0):
    n = int(round(deg / step))
    return [(r * math.sin(math.radians(step * k)), r * (1 - math.cos(math.radians(step * k)))) for k in range(1, n + 1)]


PATHS = {
    "straight": [(4.0, 0.0)],
    "left_L": [(2.0, 0.0), (2.0, 2.0)],
    "right_L_sharp": [(2.0, 0.0), (0.6, -1.4)],
    "zigzag": [(1.5, 0.8), (3.0, -0.8), (4.5, 0.8)],
    "arc": arc(2.0, 120.0),
    "square_loop": [(2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)],
    "out_and_back": [(2.0, 0.0), (0.0, 0.0)],
}


def ref_lines(params, dt, side, plan, steps, xy_tol):
    out = [f"C {side}", "P " + " ".join(f"{k} {float(v)!r}" for k, v in params.items())
           + " use_cost_regulated_linear_velocity_scaling 0 use_collision_detection 0 allow_reversing 0"
           " use_cancel_deceleration 0", f"D {dt!r}", f"N {len(plan)}"]
    out += [f"{x!r} {y!r} {yaw!r}" for x, y, yaw in plan]
    out += [f"S {r[0]!r} {r[1]!r} {r[2]!r} {r[3]!r} {r[4]!r} {xy_tol!r}" for r in steps]
    return out


def rnd(v, digits):
    return float(f"{v:.{digits}f}")


def closed_loop(params, dt, side, plan, start, rng, final_yaw=None, xy_tol=0.05, horizon_s=30.0, spin_s=2.0):
    """Poses and measured speeds of a unicycle (0.1 s velocity lag, multiplicative and additive disturbances) driven by
    the port; stops at the goal (on the plan's last segment, xy within xy_tol, and the final yaw within 3 deg when one
    is given and the controller rotates to it), after spin_s of uninterrupted turning in place (the lagged plant can
    circle the final heading), or after horizon_s."""
    p = dict(params, costmap_extent_m=side / 2.0)
    c = RegulatedPurePursuitController(p, dt)
    c.set_plan(plan)
    x, y, yaw = start
    v = w = 0.0
    steps = []
    gain_v, gain_w = 1.0 + rng.normal(0, 0.05), 1.0 + rng.normal(0, 0.05)
    wants_yaw = final_yaw is not None and params["use_rotate_to_heading"]
    spinning = 0
    for _ in range(int(round(horizon_s / dt))):
        x, y, yaw = rnd(x, 7), rnd(y, 7), rnd(yaw, 9)
        speed = (rnd(v + rng.normal(0, 0.01), 6), rnd(w + rng.normal(0, 0.02), 6))
        steps.append((x, y, yaw, speed[0], speed[1]))
        gx, gy, gyaw = plan[-1]
        if len(c.path_handler.global_plan) <= 3 and math.hypot(gx - x, gy - y) <= xy_tol and (not wants_yaw or abs(
                math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))) <= math.radians(3.0)):
            break
        cmd = c.compute_velocity_commands((x, y, yaw), speed, xy_tol)
        if cmd is None:
            break
        spinning = spinning + 1 if c.is_rotating_to_heading else 0
        if spinning * dt > spin_s:
            break
        a = 1.0 - math.exp(-dt / 0.1)
        v += a * (gain_v * cmd[0] - v)
        w += a * (gain_w * cmd[1] + rng.normal(0, 0.03) - w)
        x += v * math.cos(yaw) * dt + rng.normal(0, 0.002)
        y += v * math.sin(yaw) * dt + rng.normal(0, 0.002)
        yaw = math.atan2(math.sin(yaw + w * dt), math.cos(yaw + w * dt))
    return steps


def run_reference(binary, lines):
    """One row per S line: [linear x, angular z, rotating in place 0/1, xy-tolerance latch 0/1, plan poses left]
    (linear and angular None when Nav2 threw InvalidPath); a GOAL line gives the list of goal-checker answers."""
    r = subprocess.run([str(binary)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    rows = []
    for ln in r.stdout.splitlines():
        f = ln.split()
        if f[0] == "OK":
            rows.append([float(f[1]), float(f[2]), int(f[3]), int(f[4]), int(f[5])])
        elif f[0] == "INVALID":
            rows.append([None, None, 0, 0, int(f[1])])
        elif f[0] == "GOAL":
            rows.append([x == "1" for x in f[1:]])
    return rows


def main(nav2, out):
    nav2 = Path(nav2)
    rev = subprocess.run(["git", "-C", str(nav2), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "rpp_reference"
        subprocess.run([str(HERE / "nav2_rpp_reference" / "build.sh"), str(nav2), str(binary)], check=True)
        rng = np.random.default_rng(20261018)
        scenarios = []
        for pname, (params, dt, side) in PARAM_SETS.items():
            if pname == "bench":            # the bench's own settings: every path with and without a yaw, some coarse
                combos = [(n, "dense", fy) for n in PATHS for fy in (None, 1.2)] + [
                    ("left_L", "coarse", None), ("zigzag", "coarse", 1.2), ("arc", "coarse", None),
                    ("out_and_back", "coarse", 1.2)]
            else:
                combos = [("left_L", "dense", None), ("zigzag", "coarse", 1.2), ("out_and_back", "dense", -2.0)]
            for path_name, variant, final_yaw in combos:
                start = (rnd(rng.normal(0, 0.05), 7), rnd(rng.normal(0, 0.05), 7), rnd(rng.normal(0, 0.3), 9))
                plan, _ = dense_plan(start[:2], np.array(PATHS[path_name]), VARIANTS[variant], final_yaw)
                plan = [[rnd(v, 9) for v in row] for row in plan.tolist()]
                steps = closed_loop(params, dt, side, np.array(plan), start, rng, final_yaw=final_yaw)
                name = f"{pname}/{path_name}/{variant}/{'noyaw' if final_yaw is None else 'yaw'}"
                rows = run_reference(binary, ref_lines(params, dt, side, plan, steps, 0.05))
                scenarios.append({"name": name, "params": params, "dt": dt, "costmap_side_m": side, "xy_tol": 0.05,
                                  "plan": plan, "steps": [list(s) for s in steps], "expected": rows})
            # off-path poses: behind, beside, far (InvalidPath), facing away; three calls at one pose
            for k in range(6):
                plan, _ = dense_plan((0.0, 0.0), np.array(PATHS["left_L"]), 0.05, None if k % 2 else 0.7)
                plan = [[rnd(v, 9) for v in row] for row in plan.tolist()]
                pose = (rnd(rng.uniform(-1.0, 3.0), 7), rnd(rng.uniform(-1.0, 3.0), 7),
                        rnd(rng.uniform(-math.pi, math.pi), 9))
                steps = [(pose[0], pose[1], pose[2], rnd(rng.uniform(-0.6, 0.6), 6), rnd(rng.uniform(-1, 1), 6))
                         for _ in range(3)]                 # measured speeds of either sign (pushed, backing off)
                rows = run_reference(binary, ref_lines(params, dt, side, plan, steps, 0.05))
                scenarios.append({"name": f"{pname}/off_path_{k}", "params": params, "dt": dt,
                                  "costmap_side_m": side, "xy_tol": 0.05, "plan": plan,
                                  "steps": [list(s) for s in steps], "expected": rows})
            # on the path, facing along it, moving backwards (pushed back): the lookahead comes from |speed|
            for k in range(3):
                plan, _ = dense_plan((0.0, 0.0), np.array(PATHS["left_L"]), 0.05, None)
                plan = [[rnd(v, 9) for v in row] for row in plan.tolist()]
                i = int(rng.integers(5, 30))
                pose = (rnd(plan[i][0] + rng.normal(0, 0.05), 7), rnd(plan[i][1] + rng.normal(0, 0.05), 7),
                        rnd(plan[i][2] + rng.normal(0, 0.1), 9))
                steps = [(pose[0], pose[1], pose[2], rnd(rng.uniform(-0.6, -0.25), 6), rnd(rng.normal(0, 0.1), 6))
                         for _ in range(3)]
                rows = run_reference(binary, ref_lines(params, dt, side, plan, steps, 0.05))
                scenarios.append({"name": f"{pname}/backing_{k}", "params": params, "dt": dt,
                                  "costmap_side_m": side, "xy_tol": 0.05, "plan": plan,
                                  "steps": [list(s) for s in steps], "expected": rows})
        goal_cases = []
        for k in range(48):
            xy_tol, yaw_tol, stateful = rnd(rng.uniform(0.02, 0.3), 6), rnd(rng.uniform(0.02, 0.5), 6), bool(k % 3)
            symmetric = k % 4 == 3
            g = (rnd(rng.uniform(-1, 1), 7), rnd(rng.uniform(-1, 1), 7), rnd(rng.uniform(-math.pi, math.pi), 9))
            flip = math.pi if symmetric else 0.0           # half of a symmetric checker's queries face backwards
            qs = [(rnd(g[0] + rng.normal(0, 0.15), 7), rnd(g[1] + rng.normal(0, 0.15), 7),
                   rnd(g[2] + flip * (i % 2) + rng.normal(0, 0.4), 9)) for i in range(8)]
            lines = [f"G {xy_tol!r} {yaw_tol!r} {int(stateful)} {int(symmetric)} {len(qs)}"]
            lines += [f"{q[0]!r} {q[1]!r} {q[2]!r} {g[0]!r} {g[1]!r} {g[2]!r}" for q in qs]
            got = run_reference(binary, lines)[0]
            goal_cases.append({"xy_tol": xy_tol, "yaw_tol": yaw_tol, "stateful": stateful, "symmetric": symmetric,
                               "goal": list(g), "queries": [list(q) for q in qs], "expected": got})
    src = {rel: hashlib.sha256((nav2 / rel).read_bytes()).hexdigest() for rel in SOURCES}
    doc = {"nav2_commit": rev.strip(), "nav2_branch": "jazzy", "source_sha256": src, "scenarios": scenarios,
           "goal_checker": goal_cases}
    Path(out).write_bytes(gzip.compress(json.dumps(doc).encode(), mtime=0))
    n = sum(len(s["steps"]) for s in scenarios)
    print(f"{len(scenarios)} scenarios, {n} steps, {len(goal_cases)} goal-checker sequences -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
