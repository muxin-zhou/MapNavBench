"""Golden vectors from NavVerse's ORIGINAL followers (navverse/path_following.py at NavVerse-Benchmark 8b89bfe).

Run with the navverse env (torch + scipy):  python -I make_navverse_golden.py <NavVerse root> <out.json>

The file is loaded by path (importlib), so the navverse package __init__ (Isaac Sim imports) never runs. Each scenario
is a closed loop: the follower's command (the float32 tensor NavVerse returns, widened to float64) drives a planar
integrator at dt = 0.02 s; every step records the pose given to the follower, the yaw the follower itself derived from
the quaternion, the command and the follower's state after the update.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
src = root / "navverse" / "path_following.py"
spec = importlib.util.spec_from_file_location("nv_path_following", src)
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)
from scipy.spatial.transform import Rotation as R  # noqa: E402

DT = 0.02
DEG = math.pi / 180.0
PROFILES = {   # navverse/sim.py _init_control_state, per robot name (the three branches), verbatim values
    "navverse_default": dict(max_vel=[2.5, 0.6, 2.5], min_vel=[0.35, 0.15, 0.45], kp=[5.0, 1.5, 5.0], arrive_dist=0.1,
                             arrive_yaw=15 * DEG, term_dist=0.05, term_yaw=5 * DEG, lookahead_distance=0.5,
                             prefer_forward=False),
    "navverse_spot": dict(max_vel=[2.5, 1.5, 2.5], min_vel=[0.35, 0.30, 0.45], kp=[5.0, 4.0, 5.0], arrive_dist=0.25,
                          arrive_yaw=math.pi / 2, term_dist=0.45, term_yaw=math.pi / 2, lookahead_distance=0.8,
                          prefer_forward=True),
    "navverse_turtlebot": dict(max_vel=[0.8, 0.0, 2.0], min_vel=[0.3, 0.1, 0.3], kp=[2.0, 0.5, 1.5], arrive_dist=0.1,
                               arrive_yaw=15 * DEG, term_dist=0.05, term_yaw=5 * DEG, lookahead_distance=0.5,
                               prefer_forward=True),
}
INF_YAW = 100.0   # NavVerse's "no yaw" sentinel: any value > 10 (it also accepts inf; JSON cannot hold inf)


def quat_of(yaw):
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]       # scipy order x, y, z, w


def run_waypoint(name, params, start, waypoints, steps, holonomic=True):
    f = pf.WaypointFollower(device="cpu", **params)
    x, y, yaw = start
    rows = []
    for k in range(steps):
        q = quat_of(yaw)
        derived = float(R.from_quat(q).as_euler("ZYX")[0])
        with contextlib.redirect_stdout(io.StringIO()):
            cmd = f.update([x, y, 0.3], q, waypoints)
        c = [float(v) for v in cmd.reshape(-1).tolist()]
        rows.append({"k": k, "pose": [x, y, yaw], "yaw_derived": derived, "cmd": c,
                     "state": {"current_wp_idx": int(f.current_wp_idx), "arrived_at_goal": bool(f.arrived_at_goal),
                               "error_integral": [float(v) for v in f.error_integral],
                               "last_error": [float(v) for v in f.last_error]}})
        if f.arrived_at_goal:
            break
        vx, vy, wz = c
        if not holonomic:
            vy = 0.0
        x += (math.cos(yaw) * vx - math.sin(yaw) * vy) * DT
        y += (math.sin(yaw) * vx + math.cos(yaw) * vy) * DT
        yaw = math.atan2(math.sin(yaw + wz * DT), math.cos(yaw + wz * DT))
    return {"name": name, "kind": "waypoint", "params": params, "start": list(start), "waypoints": waypoints,
            "holonomic": holonomic, "dt": DT, "rows": rows}


def run_pose(name, params, steps):
    f = pf.KinematicPIDPoseFollower(**params)
    pose = np.array([0.0, 0.0, 0.0])
    rows = []
    for k in range(steps):
        t = k * DT
        ref = [1.5 * math.sin(0.4 * t), 0.8 * (1 - math.cos(0.3 * t)), 0.6 * math.sin(0.5 * t)]
        nxt = f.update(pose.tolist(), ref, DT)
        rows.append({"k": k, "pose": pose.tolist(), "ref": ref, "next": [float(v) for v in nxt],
                     "command": [float(v) for v in f.previous_command]})
        pose = np.asarray(nxt, float)
    return {"name": name, "kind": "pose", "params": params, "dt": DT, "rows": rows}


scen = []
path3 = [[2.0, 0.0, INF_YAW], [3.0, 1.5, INF_YAW], [3.0, 3.0, INF_YAW]]
for prof in PROFILES:
    scen.append(run_waypoint(f"{prof}/path3", PROFILES[prof], (0.0, 0.0, 0.0), path3, 1500))
behind = [[-2.0, 0.5, 1.0]]                                             # behind the robot, final yaw 1 rad
scen.append(run_waypoint("navverse_turtlebot/behind_final_yaw", PROFILES["navverse_turtlebot"], (0.0, 0.0, 0.0),
                         behind, 1500, holonomic=False))
scen.append(run_waypoint("navverse_default/behind_final_yaw", PROFILES["navverse_default"], (0.0, 0.0, 0.3), behind,
                         1500))
pid = dict(PROFILES["navverse_default"], ki=[0.1, 0.1, 0.1], kd=[3.0, 3.0, 1.0], max_integral=[0.5, 0.5, 0.3],
           lateral_deadband=0.05, lateral_turn_damping_yaw=20 * DEG)
scen.append(run_waypoint("pid_terms/path3", pid, (0.2, -0.3, -0.4), path3, 1500))
scen.append(run_waypoint("navverse_spot/at_goal", PROFILES["navverse_spot"], (1.0, 1.0, 0.0), [[1.1, 1.0, INF_YAW]],
                         10))
scen.append(run_waypoint("navverse_default/empty", PROFILES["navverse_default"], (0.0, 0.0, 0.0), [], 3))
scen.append(run_waypoint("navverse_default/straight_1m_unicycle", dict(PROFILES["navverse_default"],
                         prefer_forward=True), (0.0, 0.0, 0.0), [[1.0, 0.0, INF_YAW]], 800, holonomic=False))
scen.append(run_pose("pose_pid/default", {}, 400))
scen.append(run_pose("pose_pid/gains", dict(kp_pos=1.5, ki_pos=0.2, kd_pos=0.1, kp_yaw=2.0, ki_yaw=0.1, kd_yaw=0.05,
                                            max_linear_velocity=0.6, max_yaw_velocity=1.0), 400))

def one_step(name, params, pose_xy, yaw, waypoints):
    """A single update from a fresh follower: exact-boundary inputs (exactly representable floats, yaw 0 so the body
    frame equals the world frame bit for bit)."""
    f = pf.WaypointFollower(device="cpu", **params)
    q = quat_of(yaw)
    derived = float(R.from_quat(q).as_euler("ZYX")[0])
    with contextlib.redirect_stdout(io.StringIO()):
        cmd = f.update([pose_xy[0], pose_xy[1], 0.3], q, waypoints)
    return {"name": name, "kind": "waypoint", "params": params, "start": [pose_xy[0], pose_xy[1], yaw],
            "waypoints": waypoints, "holonomic": True, "dt": DT,
            "rows": [{"k": 0, "pose": [pose_xy[0], pose_xy[1], yaw], "yaw_derived": derived,
                      "cmd": [float(v) for v in cmd.reshape(-1).tolist()],
                      "state": {"current_wp_idx": int(f.current_wp_idx), "arrived_at_goal": bool(f.arrived_at_goal),
                                "error_integral": [float(v) for v in f.error_integral],
                                "last_error": [float(v) for v in f.last_error]}}]}


slow = dict(PROFILES["navverse_default"], kp=[1.0, 1.0, 1.0], arrive_dist=0.125, term_dist=0.0625,
            lateral_deadband=0.25, lookahead_distance=0.0)


def exact_angle(deg):
    """A float x with wrap_to_pi(x) == np.deg2rad(deg) bit for bit (so ang_err sits exactly on the gate)."""
    x = float(np.deg2rad(deg))
    for _ in range(64):
        if pf.wrap_to_pi(x) == float(np.deg2rad(deg)):
            return x
        x = float(np.nextafter(x, 1.0 if pf.wrap_to_pi(x) < np.deg2rad(deg) else -1.0))
    raise SystemExit("no exact angle")


A30 = exact_angle(30.0)
B = []
B.append(one_step("boundary/minvel_x_at_arrive_dist", slow, (0.0, 0.0), 0.0, [[0.125, 0.0, INF_YAW], [4.0, 0.0, INF_YAW]]))
B.append(one_step("boundary/minvel_y_at_arrive_dist", dict(slow, lateral_deadband=0.0), (0.0, 0.0), 0.0, [[0.25, 0.125, 0.0], [4.0, 0.0, INF_YAW]]))
B.append(one_step("boundary/lateral_at_deadband", slow, (0.0, 0.0), 0.0, [[2.0, 0.25, INF_YAW]]))
B.append(one_step("boundary/lookahead_exact", dict(slow, lookahead_distance=0.5), (0.0, 0.0), 0.0, [[0.5, 0.0, INF_YAW], [3.0, 0.0, INF_YAW]]))
B.append(one_step("boundary/dist_exactly_half_set_yaw", dict(slow, prefer_forward=True), (0.0, 0.0), 0.0, [[0.5, 0.0, 0.25]]))
B.append(one_step("boundary/term_dist_exact", slow, (0.0, 0.0), 0.0, [[0.0625, 0.0, INF_YAW]]))
B.append(one_step("boundary/ang_30deg_exact", dict(slow, prefer_forward=True), (0.0, 0.0), 0.0, [[0.25, 0.0, A30]]))
B.append(one_step("boundary/arrive_dist_exact_mid", dict(slow, arrive_yaw=0.5), (0.0, 0.0), 0.0, [[0.125, 0.0, INF_YAW], [3.0, 0.0, INF_YAW]]))
B.append(one_step("boundary/arrive_yaw_exact_mid", dict(slow, arrive_yaw=0.25, arrive_dist=0.5), (0.0, 0.0), 0.0, [[0.25, 0.0, 0.25], [3.0, 0.0, INF_YAW]]))
B.append(one_step("boundary/final_yaw_10_exact", slow, (0.0, 0.0), 0.0, [[0.03125, 0.0, 10.0]]))
B.append(one_step("boundary/term_yaw_exact", dict(slow, term_yaw=0.25), (0.0, 0.0), 0.0, [[0.03125, 0.0, 0.25]]))
B.append(one_step("boundary/minvel_yaw_at_arrive_yaw", dict(slow, arrive_yaw=0.25, kp=[1.0, 1.0, 0.25]), (0.0, 0.0), 0.0, [[0.25, 0.0, 0.25], [3.0, 0.0, INF_YAW]]))
B.append(one_step("boundary/dist_exactly_half_no_yaw_turned", slow, (0.0, 0.0), 0.25, [[0.5, 0.0, INF_YAW]]))
B.append(one_step("boundary/turn_damping_exact", dict(slow, lateral_turn_damping_yaw=0.25, prefer_forward=False, lateral_deadband=0.0), (0.0, 0.0), 0.0, [[0.25, 0.25, 0.25]]))
scen += B

doc = {"source": "NavVerse-Benchmark navverse/path_following.py", "source_sha256":
       hashlib.sha256(src.read_bytes()).hexdigest(), "torch": __import__("torch").__version__,
       "numpy": np.__version__, "scipy": __import__("scipy").__version__, "inf_yaw_sentinel": INF_YAW,
       "scenarios": scen}
out.write_text(json.dumps(doc))
print(json.dumps({"scenarios": len(scen), "rows": sum(len(s["rows"]) for s in scen),
                  "arrived": {s["name"]: (s["rows"][-1]["state"]["arrived_at_goal"] if s["kind"] == "waypoint"
                                          and s["rows"] else None) for s in scen},
                  "bytes": out.stat().st_size, "source_sha256": doc["source_sha256"][:16]}, indent=1))
