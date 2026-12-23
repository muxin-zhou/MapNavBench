"""Isaac capture-lag regression check (GPU, EVAL SIDE; no model call): every frame captured right after a motion must
be rendered at the NEW pose, never the view of the previous capture.

Runs inside the Isaac Sim env, in one process (BackendSim on IsaacGo2Backend), holding the GPU lock like a simulator
server (``sim.gpu.server_lock``: through its launcher's descriptor, a ``Hold``, or taken here; refused at once when
another process holds it). The gpu-marked test ``tests/test_gpu_capture.py`` runs it under a ``Hold``:

    $MAPNAV_ISAAC_PYTHON -u scripts/capture_lag_check.py --manifest <C>/transplant_manifest.json --out <dir>

At an open area-C start, through the harness's capture path (``render_many``) for the 4 rig cameras: capture A; turn 90
deg clockwise, capture B; turn 90 deg back, capture C; walk 1.5 m, capture D; then the method path (``capture_views``)
after another clockwise turn. For EVERY rig camera after each motion:
(a) the frame's render-time pose stamp (``RawImage.render_stamp``: the camera pose the delivered frame was rendered
    at) equals the placement from the robot's TRUE post-motion pose;
(b) the content moved: the frame differs from the previous capture, and after a clockwise turn the new view at
    bearing b matches the old view at b + 90 better than the old view at b (counter-clockwise: b - 90).
The depth the walk's stop reads (``Rig.stop_camera``) after the walk differs from before it. Writes
<out>/capture_lag.json (``ok``) and exits 1 on failure.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
MOVED_MIN = 1.0          # mean absolute RGB difference (0-255) of a frame that is NOT the previous capture


def mad_rgb(a, b) -> float:
    return round(float(np.abs(a[::2, ::2].astype(np.int16) - b[::2, ::2].astype(np.int16)).mean()), 2)


def mad_depth(a, b) -> float:
    a, b = np.clip(a, 0, 50), np.clip(b, 0, 50)
    m = np.isfinite(a) & np.isfinite(b)
    return round(float(np.abs(a[m] - b[m]).mean()), 3) if m.any() else float("nan")


def main(argv=None) -> int:
    from mapnav_eval.exits import RefusingParser
    ap = RefusingParser()
    ap.add_argument("--manifest", required=True, help="area C's transplant_manifest.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from mapnav_eval.sim import gpu
    try:                                  # before Isaac starts
        gpu.server_lock("isaac", info={"what": "capture-lag check"})
    except gpu.GpuBusy as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return gpu.EXIT_BUSY
    from mapnav_eval import __version__
    from mapnav_eval.sim.api import Pose2D
    from mapnav_eval.sim.backend_sim import BackendSim
    from mapnav_eval.sim.isaac.backend import IsaacGo2Backend
    from mapnav_eval.sim.isaac.trial import C_FLAT_STARTS, Probe, _wrap, carla_to_isaac
    from mapnav_eval.sim.params import SimConfig
    from mapnav_eval.sim.rig import bearing_of
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man_path = Path(a.manifest)
    fr = json.loads(man_path.read_text())["frame"]
    cfg = SimConfig()
    rig = list(cfg.rig.camera_ids)                                       # the default rig: front_b000 .. _b270
    bearing = {c.camera_id: int(round(bearing_of(c))) % 360 for c in cfg.rig.cameras}
    by_bearing = {b: c for c, b in bearing.items()}
    S = cfg.rig.stop_camera.camera_id                                    # the camera whose depth the walk's stop reads
    be = IsaacGo2Backend(area_manifest=str(man_path), cameras=cfg.cameras)
    sim = BackendSim(be, cfg, runs_root=out / "runs")
    probe = Probe(be)
    x, y, yaw, z = carla_to_isaac(fr["M"], fr["t"], *C_FLAT_STARTS[0])
    scan = [(_wrap(yaw + 5.0 * k), probe.clearance(x, y, z, yaw + 5.0 * k)) for k in range(72)]
    yaw = max(scan, key=lambda e: e[1])[0]
    sim.reset(Pose2D(x, y, yaw, z), seed=1, run_id="capture_lag")
    cams = rig
    rep = {"harness_version": __version__, "describe_render_sync": be.describe().get("render_sync"),
           "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": [], "ok": True}

    def capture():
        raws = be.render_many(cams)
        return {c: raws[c] for c in cams}

    def check(label, before, after, turn_sign):
        """(a) stamps, (b) moved (and rotated as the turn says) for every rig camera; the depth the stop reads."""
        res = {"label": label, "cameras": {}}
        for c in rig:
            st = after[c].render_stamp or {}
            r = {"stamp_ok": bool(st.get("ok")), "stamp": st, "vs_previous": mad_rgb(after[c].rgb, before[c].rgb)}
            r["moved"] = r["vs_previous"] >= MOVED_MIN
            ok = r["stamp_ok"] and r["moved"]
            if turn_sign:
                src = by_bearing[(bearing[c] + 90 * turn_sign) % 360]   # clockwise (+1): the old view at b + 90
                r["vs_old_turned_view"] = mad_rgb(after[c].rgb, before[src].rgb)
                r["rotated"] = r["vs_old_turned_view"] < r["vs_previous"]
                ok = ok and r["rotated"]
            r["ok"] = ok
            res["cameras"][c] = r
        sd = after[S].render_stamp or {}
        res["stop_depth"] = {"stamp_ok": bool(sd.get("ok")),
                             "vs_previous_m": mad_depth(after[S].depth, before[S].depth)}
        res["ok"] = all(r["ok"] for r in res["cameras"].values()) and res["stop_depth"]["stamp_ok"]
        rep["checks"].append(res)
        rep["ok"] = rep["ok"] and res["ok"]
        print(label, json.dumps({c: (r["stamp_ok"], r["vs_previous"], r.get("vs_old_turned_view"))
                                 for c, r in res["cameras"].items()}), flush=True)

    A = capture()
    rep["start_stamps_ok"] = all((A[c].render_stamp or {}).get("ok") for c in cams)
    t1 = sim.turn(-90.0)                                   # clockwise
    B = capture()
    check("turn_clockwise_90", A, B, +1)
    t2 = sim.turn(90.0)                                    # counter-clockwise, back
    C = capture()
    check("turn_counterclockwise_90", B, C, -1)
    w = sim.walk(1.5)
    D = capture()
    check("walk_1.5m", C, D, 0)
    rep["walk_stop_depth_moved"] = rep["checks"][-1]["stop_depth"]["vs_previous_m"] > 0.01
    rep["ok"] = rep["ok"] and rep["walk_stop_depth_moved"] and rep["start_stamps_ok"]
    rep["motions"] = {"turn_cw": t1.as_dict(), "turn_ccw": t2.as_dict(), "walk": w.as_dict()}
    n0 = len(sim._truth_events)                            # the method path: capture_views right after a turn
    t3 = sim.turn(-90.0)
    v = sim.capture_views()
    frames = [e for e in sim._truth_events[n0:] if e.get("event") == "frame"]
    rep["capture_views_after_turn"] = {"motion": t3.as_dict(), "frames": len(v.frames),
                                       "stamps_ok": [bool((e.get("render_stamp") or {}).get("ok")) for e in frames],
                                       "vs_D": {f.camera_id: mad_rgb(f.rgb, D[f.camera_id].rgb) for f in v.frames}}
    rep["ok"] = rep["ok"] and all(rep["capture_views_after_turn"]["stamps_ok"]) and \
        all(m >= MOVED_MIN for m in rep["capture_views_after_turn"]["vs_D"].values())
    rep["timing"] = be.timing
    (out / "capture_lag.json").write_text(json.dumps(rep, indent=1, default=str))
    print("CAPTURE_LAG_CHECK", "OK" if rep["ok"] else "FAILED", json.dumps(be.timing), flush=True)
    sim.close()
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
