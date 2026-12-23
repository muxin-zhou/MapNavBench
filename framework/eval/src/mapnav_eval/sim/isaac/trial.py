"""GPU smoke test and executor measurement trial on area C (EVAL SIDE: it reads the true pose to measure errors).

Runs inside the Isaac Sim env, in one process (BackendSim on IsaacGo2Backend). ``./mapnav isaac-trial`` launches it
with this machine's paths and under the GPU lock:

    python -m mapnav_eval.sim.isaac.trial --plan smoke|rig|executor|turnresp --manifest <C>/transplant_manifest.json \
        --out <dir>
    python -m mapnav_eval.sim.isaac.trial --summarize <dir>/summary.json      (no Isaac: print the measurements)

- smoke: stand, one RGB-D frame, walk 3 m (heading hold, safety stop), one more frame (about 1 min);
- rig: the default 4-camera rig, the wide preset, a 12-camera rig and the turn-in-place fallback from one start, with
  the capture time per stop (about 1.5 min);
- executor: turns, walks, the safety stop at parked cars, the 15.3 cm kerb (about 4 min); the measurements behind
  ``ExecutorParams``;
- turnresp: the policy's yaw-rate response (about 1.5 min).

The starts are area C's (``C_FLAT_STARTS``, ``C_CURB_UP``: CARLA poses converted through the manifest frame,
p_isaac = M p_carla + t); the executor plan reads the parked cars from ``carla_ref/env_objects.json`` next to the
manifest.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

# Area C poses from the reference runner's test_paths.json / go2_tests.sh (CARLA x, y, yaw_deg, z_ground)
C_FLAT_STARTS = [(442.68, 500.898, 80.13, 123.034), (501.664, 445.898, 112.32, 119.237),
                 (385.336, 444.492, 113.68, 128.615), (560.883, 390.82, 263.78, 116.745)]
C_CURB_UP = (524.008, 529.57, 64.02, 116.493)          # curb 15.3 cm up at 4.2 m


def carla_to_isaac(frame_M, frame_t, x, y, yaw_deg, z):
    M, t = np.asarray(frame_M, float), np.asarray(frame_t, float)
    p = M @ np.array([x, y, z], float) + t
    d = M @ np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0.0])
    return float(p[0]), float(p[1]), math.degrees(math.atan2(d[1], d[0])), float(p[2])


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class Probe:
    """Eval-side geometric probes on the static world (PhysX rays, robot excluded)."""

    def __init__(self, backend):
        self.be = backend

    def clearance(self, x, y, zg, yaw_deg, heights=(0.2, 0.5, 0.8), lateral=(-0.3, 0.0, 0.3), maxd=20.0):
        """Smallest hit distance of horizontal rays from the robot's position (robot excluded)."""
        import carb
        from .backend import ROOT
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        best = maxd
        for h in heights:
            for l in lateral:
                ox, oy = x - s * l, y + c * l
                hits = []

                def cb(hit):
                    if not hit.collision.startswith(ROOT):
                        hits.append(float(hit.distance))
                    return True
                self.be._sq.raycast_all(carb.Float3(ox, oy, zg + h), carb.Float3(c, s, 0.0), maxd, cb)
                if hits:
                    best = min(best, min(hits))
        return best


def true_pose(sim):
    return sim._eval_true_pose()


def run(a):
    from ..backend_sim import BackendSim
    from ..params import SimConfig
    from ..api import Pose2D
    from .backend import IsaacGo2Backend
    import dataclasses

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man_path = Path(a.manifest)
    man = json.load(open(man_path))
    fr = man["frame"]
    cfg = SimConfig()
    if a.zmin is not None:
        cfg = dataclasses.replace(cfg, executor=dataclasses.replace(cfg.executor, safety_z_min_m=a.zmin))
    if a.turn_min_rate is not None:
        cfg = dataclasses.replace(cfg, executor=dataclasses.replace(cfg.executor, turn_min_rate_rad_s=a.turn_min_rate))
    if a.turn_gain is not None:
        cfg = dataclasses.replace(cfg, executor=dataclasses.replace(cfg.executor, turn_gain_per_s=a.turn_gain))
    t_wall0 = time.time()
    from .. import rig as rig_mod
    all_cams = cfg.cameras
    trial_rigs = {}
    if a.plan == "rig":                                   # every camera of every shipped rig exists before physics
        trial_rigs = {name: rig_mod.load(name) for name in rig_mod.shipped()}
        have = {c.camera_id for c in all_cams}
        for r in trial_rigs.values():
            all_cams += [c for c in r.cameras if c.camera_id not in have]
            have |= set(r.camera_ids)
    be = IsaacGo2Backend(area_manifest=str(man_path), cameras=all_cams)
    sim = BackendSim(be, cfg, runs_root=out / "runs", save_depth=True)
    probe = Probe(be)
    summary = {"plan": a.plan, "area": "C", "describe_at_start": be.describe(), "sim_config": cfg.as_dict(),
               "results": {}}
    print("SETUP", json.dumps({"app_start_s": be.app_start_s, "stage_setup_s": be.stage_setup_s,
                               "kit_build": be.kit_build}), flush=True)

    heights = {"walking": [], "standing": [], "base_walking": [], "base_standing": []}
    runs_truth = []

    def stash():
        tr = sim._eval_truth() if sim.run_id else None
        if not tr or not tr["trajectory"]:
            return
        runs_truth.append({"run_id": tr["run_id"], "rescues": tr["rescues"],
                           "rescue_events": [e for e in tr["events"] if e["event"] == "rescue"],
                           "odom_noise": tr["odom_noise"], "n_samples": len(tr["trajectory"])})
        traj = tr["trajectory"]
        for q0, q1 in zip(traj[:-1], traj[1:]):
            dt = q1["t"] - q0["t"]
            if dt <= 0 or q1["cam_h"] is None:
                continue
            v = math.hypot(q1["x"] - q0["x"], q1["y"] - q0["y"]) / dt
            if v > 0.3:
                heights["walking"].append(q1["cam_h"])
                heights["base_walking"].append(q1["base_h"])
            elif v < 0.05:
                heights["standing"].append(q1["cam_h"])
                heights["base_standing"].append(q1["base_h"])

    _reset = sim.reset

    def reset(*args, **kw):
        stash()
        print("RESET", kw.get("run_id"), flush=True)
        return _reset(*args, **kw)
    sim.reset = reset

    def start_pose(carla_xyyz, open_heading=False, want_obstacle=None):
        x, y, yaw, z = carla_to_isaac(fr["M"], fr["t"], *carla_xyyz)
        info = {"carla": list(carla_xyyz), "isaac": [x, y, yaw, z]}
        if open_heading or want_obstacle:
            scan = []
            for k in range(72):
                hd = yaw + 5.0 * k
                if want_obstacle:          # a BODY obstacle: hit at 0.25 m AND 0.35 m (the Go2 walks under overhangs and
                    lo_ = probe.clearance(x, y, z, hd, heights=(0.25,), lateral=(-0.15, 0.0, 0.15))   # climbs curbs)
                    hi_ = probe.clearance(x, y, z, hd, heights=(0.35,), lateral=(-0.15, 0.0, 0.15))
                    d = max(lo_, hi_) if abs(lo_ - hi_) < 0.3 else 20.0
                    scan.append((_wrap(hd), d))
                else:
                    scan.append((_wrap(hd), probe.clearance(x, y, z, hd)))
            info["clearance_scan"] = [[round(h, 1), round(d, 2)] for h, d in scan]
            if open_heading:
                hd, d = max(scan, key=lambda e: e[1])
                yaw = hd
                info["chosen"] = {"heading": hd, "clearance_m": d}
            else:
                lo, hi = want_obstacle
                cands = [(h, d) for h, d in scan if lo <= d <= hi]
                if cands:
                    hd, d = min(cands, key=lambda e: e[1])
                    yaw = hd
                    info["chosen"] = {"heading": hd, "clearance_m": d}
                else:
                    info["chosen"] = None
        return Pose2D(x, y, yaw, z), info

    def walk_metrics(p0, p1, rep):
        dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
        h0 = math.radians(p0["yaw_deg"])
        along = dx * math.cos(h0) + dy * math.sin(h0)
        cross = -dx * math.sin(h0) + dy * math.cos(h0)
        return {"report": rep.as_dict(), "text": rep.text(), "true_dist_m": round(math.hypot(dx, dy), 3),
                "true_along_m": round(along, 3), "true_cross_m": round(cross, 3),
                "true_dyaw_deg": round(_wrap(p1["yaw_deg"] - p0["yaw_deg"]), 2),
                "odom_minus_true_dist_m": round(rep.odom_distance_m - math.hypot(dx, dy), 3),
                "overshoot_true_m": round(along - rep.commanded_m, 3) if rep.ending == "done" else None}

    def turn_metrics(p0, p1, rep):
        true = _wrap(p1["yaw_deg"] - p0["yaw_deg"])
        if abs(rep.commanded_deg) > 170:
            true = true if math.copysign(1, true) == math.copysign(1, rep.commanded_deg) else true + math.copysign(360, rep.commanded_deg)
        return {"commanded": rep.commanded_deg, "odom": round(rep.odom_turn_deg, 2), "true": round(true, 2),
                "err_true_deg": round(true - rep.commanded_deg, 2), "err_odom_deg": round(rep.odom_turn_deg - rep.commanded_deg, 2),
                "odom_minus_true_deg": round(rep.odom_turn_deg - true, 2), "ending": rep.ending,
                "sim_time_s": round(rep.sim_time_s, 2), "true_drift_m": round(math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"]), 3)}

    R = summary["results"]
    if a.plan == "smoke":
        pose, info = start_pose(C_FLAT_STARTS[0], open_heading=True)
        sim.reset(pose, seed=a.seed, run_id="smoke")
        R["start"] = info
        f0 = sim.capture_frame()
        p0 = true_pose(sim)
        rep = sim.walk(a.walk_m)
        p1 = true_pose(sim)
        f1 = sim.capture_frame()
        R["walk"] = walk_metrics(p0, p1, rep)
        R["frames"] = [{"index": f.index, "rgb_shape": list(f.rgb.shape), "depth_shape": list(f.depth.shape),
                        "depth_finite_frac": round(float(np.isfinite(f.depth).mean()), 3),
                        "depth_median_m": round(float(np.median(f.depth[np.isfinite(f.depth)])), 2),
                        "K": f.intrinsics.as_dict(), "extrinsics": f.extrinsics.as_dict(),
                        "odom": f.odom_pose.as_dict()} for f in (f0, f1)]
    elif a.plan == "executor":
        # ---- 1. open flat ground: 4-view capture, turns, walks (skipped with --safety-only)
        if a.safety_only:
            a.turns, a.walks, a.turns_only = [], [], False
        pose, info = start_pose(C_FLAT_STARTS[a.flat_index], open_heading=True)
        R["start_flat"] = info
        sim.reset(pose, seed=a.seed, run_id="executor_flat")
        p = true_pose(sim)
        v = sim.capture_views() if not a.safety_only else None
        R["views"] = None
        if v is not None:
            R["views"] = {"t_s": round(v.t_end - v.t_start, 2), "mode": v.mode, "turns": [t.as_dict() for t in v.turns],
                          "frames_odom_yaw": [f.odom_pose.yaw_deg for f in v.frames]}
            p_end = true_pose(sim)
            R["views"]["true_net_dyaw_deg"] = round(_wrap(p_end["yaw_deg"] - p["yaw_deg"]), 2)
        turns = []
        for d in a.turns:
            p0 = true_pose(sim)
            rep = sim.turn(d)
            turns.append(turn_metrics(p0, true_pose(sim), rep))
        R["turns"] = turns
        if a.turns_only:
            ex = sim.run_dir / "executor.jsonl"
            R["stalls"] = [json.loads(l) for l in open(ex) if "turn_stall" in l] if ex.exists() else []
            a.walks, a.n_safety = [], 0
        # walks: face the open heading again (true), walk out and back
        p0 = true_pose(sim)
        sim.turn(_wrap(info["chosen"]["heading"] - p0["yaw_deg"]))
        walks = []
        for k, dist in enumerate(a.walks):
            p0 = true_pose(sim)
            rep = sim.walk(dist)
            walks.append(walk_metrics(p0, true_pose(sim), rep))
            if k < len(a.walks) - 1:
                sim.turn(180.0)
        R["walks"] = walks
        # ---- 2. safety stop: stand 4 m from a parked car (CARLA object list), face it, walk 6 m
        safety = []
        objs = json.load(open(man_path.parent / "carla_ref" / "env_objects.json"))["objects"]
        cars = [o for o in objs if o.get("type") == "Car"]
        tried = 0
        for sx, sy, _, _ in ([] if a.turns_only else C_FLAT_STARTS):
            near = sorted(cars, key=lambda o: math.hypot(o["bbox_centre"][0] - sx, o["bbox_centre"][1] - sy))[:3]
            for car in near:
                if len(safety) >= a.n_safety or tried >= 12:
                    break
                tried += 1
                cx, cy, cz = car["bbox_centre"]
                ex, ey, ez = car["bbox_extent"]
                dx, dy = sx - cx, sy - cy
                L = math.hypot(dx, dy)
                if L < 1e-3:
                    continue
                stand = 4.0 + max(ex, ey)                       # start this far from the car centre, toward the flat start
                px_c, py_c = cx + dx / L * stand, cy + dy / L * stand
                yaw_c = math.degrees(math.atan2(-dy, -dx))       # CARLA yaw facing the car
                X, Y, YAW, Z = carla_to_isaac(fr["M"], fr["t"], px_c, py_c, yaw_c, cz - ez)
                zg = be._ground_z(X, Y, Z + 1.5)
                if zg is None or abs(zg - Z) > 0.6:
                    continue
                lo_ = probe.clearance(X, Y, zg, YAW, heights=(0.25,), lateral=(-0.15, 0.0, 0.15))
                hi_ = probe.clearance(X, Y, zg, YAW, heights=(0.35,), lateral=(-0.15, 0.0, 0.15))
                if not (1.5 <= min(lo_, hi_) <= 5.0):
                    continue
                pose = Pose2D(X, Y, YAW, zg)
                sim.reset(pose, seed=a.seed + 1 + tried, run_id=f"executor_safety_car{tried}")
                p0 = true_pose(sim)
                rep = sim.walk(6.0)
                p1 = true_pose(sim)
                m = walk_metrics(p0, p1, rep)
                m["car"] = {"name": car["name"], "bbox_extent": car["bbox_extent"]}
                m["clearance_start_m"] = {"h0.25": round(lo_, 3), "h0.35": round(hi_, 3)}
                m["true_clearance_after_m"] = round(min(
                    probe.clearance(p1["x"], p1["y"], zg, p1["yaw_deg"], heights=(0.25,), lateral=(-0.15, 0.0, 0.15)),
                    probe.clearance(p1["x"], p1["y"], zg, p1["yaw_deg"], heights=(0.35,), lateral=(-0.15, 0.0, 0.15))), 3)
                m["eye_clearance_after_m"] = round(m["true_clearance_after_m"] - 0.345, 3)
                m["safety_log_tail"] = ([json.loads(l) for l in open(sim.run_dir / "executor.jsonl")][-6:]
                                        if (sim.run_dir / "executor.jsonl").exists() else [])
                safety.append(m)
        R["safety_cars"] = safety
        for idx in range(0 if (safety or a.turns_only) else len(C_FLAT_STARTS)):
            pose, info = start_pose(C_FLAT_STARTS[idx], want_obstacle=(2.5, 7.0))
            if info.get("chosen") is None:
                continue
            sim.reset(pose, seed=a.seed + 1 + idx, run_id=f"executor_safety_{idx}")
            p0 = true_pose(sim)
            rep = sim.walk(min(12.0, info["chosen"]["clearance_m"] + 4.0))
            p1 = true_pose(sim)
            m = walk_metrics(p0, p1, rep)
            m["start"] = info["chosen"]
            m["start_isaac"] = info["isaac"]
            m["true_clearance_after_m"] = round(probe.clearance(p1["x"], p1["y"], pose.z, p1["yaw_deg"],
                                                                heights=(0.25, 0.35), lateral=(-0.15, 0.0, 0.15)), 3)
            m["safety_log_tail"] = [json.loads(l) for l in open(sim.run_dir / "executor.jsonl")][-6:]
            m["eye_clearance_after_m"] = round(m["true_clearance_after_m"] - 0.345, 3)
            safety.append(m)
            if len(safety) >= a.n_safety:
                break
        R["safety"] = safety
        # ---- 3. curb (15.3 cm up at 4.2 m): blocked by the safety corridor or crossed?
        if not a.turns_only:
            pose, info = start_pose(C_CURB_UP)
            sim.reset(pose, seed=a.seed + 10, run_id="executor_curb_up")
            p0 = true_pose(sim)
            rep = sim.walk(6.0)
            m = walk_metrics(p0, true_pose(sim), rep)
            m["start"] = info
            R["curb_up"] = m
            if a.curb_zmin2:
                sim_b = BackendSim(be, dataclasses.replace(cfg, executor=dataclasses.replace(cfg.executor,
                                   safety_z_min_m=a.curb_zmin2)), runs_root=out / "runs", save_depth=True)
                sim_b.reset(pose, seed=a.seed + 10, run_id=f"executor_curb_up_zmin{a.curb_zmin2:.2f}")
                p0 = sim_b._eval_true_pose()
                rep = sim_b.walk(6.0)
                m2 = walk_metrics(p0, sim_b._eval_true_pose(), rep)
                m2["safety_z_min_m"] = a.curb_zmin2
                R["curb_up_zmin2"] = m2
    elif a.plan == "rig":
        # rigs as data (owner request 2026-10-22): every shipped rig (sim/rigs/) captured from the same start, each
        # in ONE step; per frame the render-time pose stamp (each camera prim's xformOp written before the render:
        # a frame rendered at a stale pose fails the capture) and each rig's calibrations against sim.rig's
        pose, info = start_pose(C_FLAT_STARTS[a.flat_index], open_heading=True)
        R["start"] = info
        rows = {}
        from ..camera import extrinsics_from_config, intrinsics_from_config
        for name, rig in trial_rigs.items():
            s2 = BackendSim(be, dataclasses.replace(cfg, rig=rig), runs_root=out / "runs", save_depth=True)
            s2.reset(pose, seed=a.seed, run_id=f"views_{name}")
            w0 = time.time()
            v = s2.capture_views()
            wall = time.time() - w0
            rows[name] = {"mode": v.mode, "n_frames": len(v.frames), "sim_time_s": round(v.t_end - v.t_start, 3),
                          "wall_s": round(wall, 3), "bearings": [f.bearing_deg for f in v.frames],
                          "same_t": len({f.t for f in v.frames}) == 1, "rgb_shape": list(v.frames[0].rgb.shape),
                          "depth_finite_frac": [round(float(np.isfinite(f.depth).mean()), 3) for f in v.frames],
                          "camera_ids": [f.camera_id for f in v.frames], "rig_sha256": rig.sha256,
                          "calibration_matches_rig": all(       # the USD read-back vs the rig file
                              np.allclose(f.intrinsics.K(), intrinsics_from_config(rig.camera(f.camera_id)).K(),
                                          atol=1e-3)
                              and np.allclose(f.extrinsics.matrix(),
                                              extrinsics_from_config(rig.camera(f.camera_id)).matrix(), atol=1e-6)
                              for f in v.frames),
                          "render_stamps_ok": [ev.get("render_stamp", {}).get("ok") for ev in s2._truth_events
                                               if ev.get("event") == "frame"][-len(v.frames):],
                          "frames": [f.index for f in v.frames], "run_dir": str(s2.run_dir), "rescues": v.rescues}
            print("VIEWS", name, json.dumps({k: rows[name][k] for k in ("mode", "n_frames", "sim_time_s", "wall_s")}),
                  flush=True)
            try:                                       # contact sheet (eval side, for the report)
                from PIL import Image as _I
                ims = [_I.fromarray(f.rgb).resize((320, int(320 * f.rgb.shape[0] / f.rgb.shape[1]))) for f in v.frames]
                cols = 4
                rws = (len(ims) + cols - 1) // cols
                sheet = _I.new("RGB", (cols * 320, rws * ims[0].size[1]))
                for k, im in enumerate(ims):
                    sheet.paste(im, ((k % cols) * 320, (k // cols) * ims[0].size[1]))
                sheet.save(out / f"sheet_{name}.jpg", quality=85)
            except Exception as e:                     # never fail the measurement on the picture
                rows[name]["sheet_error"] = str(e)
        R["views"] = rows
    elif a.plan == "turnresp":
        # eval-side characterisation of the locomotion policy's yaw-rate response (no executor logic)
        pose, info = start_pose(C_FLAT_STARTS[a.flat_index], open_heading=True)
        sim.reset(pose, seed=a.seed, run_id="turnresp")
        rows = []
        for wz in a.rates:
            p0 = true_pose(sim)
            n = int(round(a.hold_s / be.control_dt))
            yaws = []
            for k in range(n):
                sim._tick(0.0, 0.0, wz)
                if k >= n // 2:
                    tp = true_pose(sim)
                    yaws.append((tp["t"], tp["yaw_deg"]))
            # mean rate over the second half (unwrap)
            tt = np.array([q[0] for q in yaws]); yy = np.unwrap(np.radians([q[1] for q in yaws]))
            rate = float(np.polyfit(tt, yy, 1)[0]) if len(tt) > 2 else None
            p_cmd_end = true_pose(sim)
            for _ in range(int(round(1.5 / be.control_dt))):
                sim._tick(0.0, 0.0, 0.0)
            p_stop = true_pose(sim)
            rows.append({"wz_cmd": wz, "wz_true_rad_s": None if rate is None else round(rate, 4),
                         "ratio": None if rate is None or wz == 0 else round(rate / wz, 3),
                         "coast_after_zero_deg": round(_wrap(p_stop["yaw_deg"] - p_cmd_end["yaw_deg"]), 2),
                         "drift_m": round(math.hypot(p_stop["x"] - p0["x"], p_stop["y"] - p0["y"]), 3)})
            print("TURNRESP", json.dumps(rows[-1]), flush=True)
        R["turnresp"] = rows
    else:
        raise SystemExit(f"unknown plan {a.plan}")

    # truth-side diagnostics: camera height while walking / standing, rescues
    stash()
    def stats(v):
        v = [x for x in v if x is not None]
        return None if not v else {"n": len(v), "mean": round(float(np.mean(v)), 4), "median": round(float(np.median(v)), 4),
                                   "p05": round(float(np.percentile(v, 5)), 4), "p95": round(float(np.percentile(v, 95)), 4)}
    summary["camera_height_m"] = {k: stats(v) for k, v in heights.items()}
    summary["runs_truth"] = runs_truth
    summary["describe_at_end"] = be.describe()
    summary["wall_s"] = round(time.time() - t_wall0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY", json.dumps({k: summary[k] for k in ("plan", "wall_s")}), flush=True)
    sim.close()


def summarize(s: dict) -> str:
    """The executor measurements of a trial's summary.json, as text."""
    import statistics as st
    lines, R = [], s["results"]
    v = R.get("views")
    if v:
        lines.append(f"VIEWS t_s {v['t_s']} {[(t['ending'], round(t['odom_turn_deg'], 1), t['sim_time_s']) for t in v['turns']]}"
                     f" frames odom yaw {[round(y, 1) for y in v['frames_odom_yaw']]} true net {v['true_net_dyaw_deg']}")
    T = R.get("turns", [])
    lines += [f"  TURN {json.dumps(t)}" for t in T]
    if T:
        et, eo = [abs(t["err_true_deg"]) for t in T], [abs(t["err_odom_deg"]) for t in T]
        lines.append("  |err_true| mean %.2f median %.2f max %.2f ; |err_odom| mean %.2f max %.2f ; done %d/%d ; "
                     "time mean %.2f max %.2f" % (st.mean(et), st.median(et), max(et), st.mean(eo), max(eo),
                                                  sum(t["ending"] == "done" for t in T), len(T),
                                                  st.mean([t["sim_time_s"] for t in T]), max(t["sim_time_s"] for t in T)))
    for w in R.get("walks", []):
        lines.append(f"  WALK {w['report']['commanded_m']} {w['report']['ending']} " + json.dumps({k: w[k] for k in (
            "true_along_m", "true_cross_m", "true_dyaw_deg", "odom_minus_true_dist_m", "overshoot_true_m")})
            + f" odom {w['report']['odom_distance_m']} t {w['report']['sim_time_s']}")
    for w in R.get("safety_cars", []) + R.get("safety", []):
        lines.append(f"  SAFETY {json.dumps(w.get('car') or w.get('start'))} {json.dumps(w['report'])} " + json.dumps(
            {k: w.get(k) for k in ("clearance_start_m", "true_along_m", "true_clearance_after_m",
                                   "eye_clearance_after_m")})
            + f" {[(x['t'], x.get('min_depth_m'), x.get('hit')) for x in w.get('safety_log_tail', [])]}")
    for k in ("curb_up", "curb_up_zmin2"):
        if k in R:
            lines.append(f"  {k.upper()} {json.dumps(R[k]['report'])} true_along {R[k]['true_along_m']}")
    lines.append(f"CAMH {json.dumps(s.get('camera_height_m'))}")
    lines.append("RUNS " + json.dumps([{k: r[k] for k in ("run_id", "rescues", "n_samples")}
                                       for r in s.get("runs_truth", [])]))
    lines.append(f"TIMING {json.dumps(s['describe_at_end']['timing'])} wall {s['wall_s']}")
    return "\n".join(lines)


def main(argv=None):
    from ...exits import RefusingParser
    ap = RefusingParser(prog="python -m mapnav_eval.sim.isaac.trial")
    ap.add_argument("--summarize", metavar="SUMMARY_JSON", help="print a finished trial's measurements and exit")
    ap.add_argument("--plan", choices=("smoke", "executor", "turnresp", "rig"))
    ap.add_argument("--manifest", help="area C's transplant_manifest.json")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--walk-m", type=float, default=3.0)
    ap.add_argument("--flat-index", type=int, default=0)
    ap.add_argument("--turns", type=float, nargs="*", default=[90, -90, 45, -45, 180, -30, 30, -180])
    ap.add_argument("--walks", type=float, nargs="*", default=[5.0, 5.0, 1.0, 0.3])
    ap.add_argument("--n-safety", type=int, default=2)
    ap.add_argument("--zmin", type=float, default=None)
    ap.add_argument("--curb-zmin2", type=float, default=None, help="also walk the curb with this corridor floor")
    ap.add_argument("--turns-only", action="store_true", help="executor plan: the 4-view capture and the turns only")
    ap.add_argument("--safety-only", action="store_true", help="executor plan: the parked-car stops and the curb only")
    ap.add_argument("--rates", type=float, nargs="*", default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, -0.3])
    ap.add_argument("--hold-s", type=float, default=3.0)
    ap.add_argument("--turn-min-rate", type=float, default=None)
    ap.add_argument("--turn-gain", type=float, default=None)
    a = ap.parse_args(argv)
    if a.summarize:
        print(summarize(json.loads(Path(a.summarize).read_text())))
        return
    if not (a.plan and a.manifest and a.out):
        ap.error("a trial needs --plan, --manifest and --out")
    from .. import gpu
    try:                                  # before Isaac starts: held through the launcher's descriptor, or taken here
        gpu.server_lock("isaac", info={"what": f"isaac trial ({a.plan})"})
    except gpu.GpuBusy as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return gpu.EXIT_BUSY
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
