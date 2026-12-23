"""The scripted episode of the remote checks: the simulator half of an episode on a launched server (direct, or on a
remote site), with no method and no model. Each call is timed and its bytes over the socket counted; arrays are kept
as digests, so two runs can be compared (``comparable``). The harness's remote tests,
``scripts/remote/smoke_episode.py`` and ``scripts/remote/perf_probe.py`` play it.

The calls, in order: reset, info, the eval channel's true pose and spawn, a capture of the 4 cameras with depth, the
camera rig, odometry, a 30-degree turn, a 1.5 m walk, an RGB-only capture, odometry, sim time, the true pose, the
truth dump; then the client closes and the server is stopped (``ServerHandle.stop``).
"""
from __future__ import annotations

import hashlib
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional

from ..jsonl import jsonl_lines
from ..sim import rpc

TURN_DEG = 30.0
WALK_M = 1.5


def digest(a) -> Optional[list]:
    return None if a is None else [list(a.shape), str(a.dtype), hashlib.sha256(a.tobytes()).hexdigest()]


def views_digest(v) -> dict:
    return {"mode": v.mode, "t": [v.t_start, v.t_end], "rescues": v.rescues,
            "frames": [[f.camera_id, f.bearing_deg, digest(f.rgb), digest(f.depth)] for f in v.frames]}


def save_views(path: Path, v) -> None:
    """A capture's arrays as one npz (``scripts/remote/compare_views.py`` compares two of them)."""
    import numpy as np
    arrays = {f"{f.camera_id}_rgb": f.rgb for f in v.frames}
    arrays.update({f"{f.camera_id}_depth": f.depth for f in v.frames if f.depth is not None})
    np.savez_compressed(path, **arrays)


def full_reset(client, channel, start, **kw) -> None:
    """``client.reset``; a spawn failure raised as the full one (``EvalChannel.spawn_failure``: its type and message
    from the truth), not the public one a tokenless reset gets (``sim.public.spawn_failed``)."""
    from ..episode_end import SpawnFailed
    try:
        client.reset(start, **kw)
    except SpawnFailed as told:
        raise channel.spawn_failure(told) from None


def scripted_episode(handle, out: Path, *, episode: Optional[dict] = None, seed: int = 7, run_id: str = "smoke",
                     start: str = "initial", save_arrays: bool = False, stop: bool = True) -> dict:
    """Play the script on ``handle`` (a ``ServerHandle``); the truth dump goes to ``out/trace``. Returns
    ``{"results": what the episode gave, "calls": [{call, s, sent, received}], "run_dir", "exit_status",
    "crashes"}``."""
    from ..score import EvalChannel
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    calls: List[dict] = []
    res: Dict = {}
    with rpc.counted() as seen:
        def timed(name, fn, *a, **k):
            before = dict(seen)
            t0 = time.monotonic()
            r = fn(*a, **k)
            calls.append({"call": name, "s": time.monotonic() - t0, "sent": seen["sent"] - before["sent"],
                          "received": seen["received"] - before["received"]})
            return r
        client = handle.client()
        channel = EvalChannel(handle)
        timed("reset", full_reset, client, channel, start, seed=seed, run_id=run_id)
        info = timed("eval_info", handle.eval_info)       # the full answer: the method's info is the public part
        res["info"] = {k: info.get(k) for k in ("harness_version", "backend", "config", "run_id", "oracle_enabled",
                                                "body", "follower", "plugins", "gpu", "loaded_identity")}
        res["true_pose_start"] = timed("eval_true_pose", channel.true_pose)
        res["spawn"] = (timed("eval_truth", channel.truth) or {}).get("spawn")
        views_0 = timed("capture_views_rgb_depth", client.capture_views, with_depth=True)
        res["views_rgb_depth"] = views_digest(views_0)
        res["rig"] = {k: [i.as_dict(), e.as_dict()] for k, (i, e) in timed("camera_rig", client.camera_rig).items()}
        res["odometry_start"] = timed("odometry", client.odometry).as_dict()
        res["turn"] = timed("turn", client.turn, TURN_DEG).as_dict()
        res["walk"] = timed("walk", client.walk, WALK_M).as_dict()
        views_1 = timed("capture_views_rgb", client.capture_views, with_depth=False)
        res["views_rgb"] = views_digest(views_1)
        res["odometry_end"] = timed("odometry", client.odometry).as_dict()
        res["sim_time"] = timed("sim_time", client.sim_time)
        res["true_pose_end"] = timed("eval_true_pose", channel.true_pose)
        paths = timed("dump_truth", channel.dump_truth, out / "trace", episode=episode or {"episode_id": run_id})
        res["truth"] = {p.name: p.read_text() for p in paths}
        if save_arrays:
            save_views(out / "views_0.npz", views_0)
            save_views(out / "views_1.npz", views_1)
        run_dir = client.run_dir
        client.close()
    exit_status = handle.stop(180) if stop else None
    return {"results": res, "calls": calls, "run_dir": run_dir, "exit_status": exit_status,
            "crashes": handle.crashes}


def comparable(played: dict) -> dict:
    """What a run through a site must give as a direct run on the same machine and backend does: every result, the
    exit status and the crashes; not the timing or the run folder (each names its own), nor the loaded identity's
    paths (a site's names its own copy of the stage)."""
    res = {k: v for k, v in played["results"].items() if k != "info"}
    info = {k: v for k, v in played["results"]["info"].items() if k != "loaded_identity"}
    return {"results": {**res, "info": info}, "exit_status": played["exit_status"], "crashes": played["crashes"]}


def call_table(calls: List[dict]) -> Dict[str, dict]:
    """Per call: how many, the median and largest time (s), and the median bytes received."""
    out: Dict[str, dict] = {}
    for name in dict.fromkeys(c["call"] for c in calls):
        rows = [c for c in calls if c["call"] == name]
        out[name] = {"n": len(rows), "median_s": round(statistics.median(r["s"] for r in rows), 4),
                     "max_s": round(max(r["s"] for r in rows), 4),
                     "received_bytes": int(statistics.median(r["received"] for r in rows))}
    return out


# ================================================================================================ the stage smoke
# ``scripts/remote/smoke_episode.py --fixture doors``: the fixture's script (``sim.smoke_stage``), each check a named row
# of ``smoke_summary.json``. A row's status is one of these four: ``passed`` and ``failed`` (measured and judged),
# ``not_run`` (it could not run: a step before it was lost, its reason in ``why``) and ``not_applicable`` (the backend
# cannot make it, by the fixed table ``NOT_ON_BACKEND``). Only ``passed`` counts as passed; ``smoke_verdict`` is 0 only
# when no row failed or did not run.
PASSED, FAILED, NOT_RUN, NOT_APPLICABLE = "passed", "failed", "not_run", "not_applicable"
CHECKS = ("stage_identity", "physics_scene_in_session_layer", "capsule_stands", "camera_views",
          "walk_stops_at_closed_door", "open_door_opens_the_doorway", "step_rule_low_climbed_high_refused",
          "truth_dump_door_event_and_trajectory", "server_exit_clean", "physics_settings_read_back",
          "round_colliders_listed", "no_hang_beside_cylinder_guard_not_a_reproduction")
# What the CPU world cannot make: it loads the box-world twin (no stage, so no stage identity, no physics scene, no
# carb setting, no USD prims to list) and has no PhysX (no hang to guard against).
NOT_ON_BACKEND = {"kinematic": {"stage_identity": "the CPU world loads the box-world twin, not a stage",
                                "physics_scene_in_session_layer": "the CPU world has no USD stage and no PhysX scene",
                                "physics_settings_read_back": "the CPU world has no carb settings",
                                "round_colliders_listed": "the CPU world has no USD stage to list",
                                "no_hang_beside_cylinder_guard_not_a_reproduction": "the CPU world has no PhysX"},
                  "isaac": {}}
POSE_TOL_M, YAW_TOL_DEG = 0.02, 1.0         # the true pose after reset against the start
HEIGHT_TOL_M = 0.005                         # the base's height over its floor across the steady steps
STEADY_STEPS, STEADY_STEP_M = 5, 0.2         # N short walks over flat floor
DOOR_STOP_TOL_M = 0.05                       # where the walk at the closed leaf stops, against the leaf's face
DOORWAY_DEPTH_GAIN_M = 1.0                   # the forward camera's depth in the doorway once the leaf is gone
STEP_TOL_M = 0.02                            # the floor height under the capsule on a platform
WINDOW = 0.1                                 # the doorway window: the forward frame's centre, +-10 % of each side
# Two rig cameras are distinct when at least this share of the pixels finite in both differs in depth by more than
# CAMERA_DEPTH_DIFF_M: a content distance, not a digest (Isaac's RGB is never bit-identical, so RGB digests of one
# view rendered twice differ: remote/README.md, "Measured on the real sites").
CAMERA_DISTINCT_SHARE, CAMERA_DEPTH_DIFF_M = 0.05, 0.05
# A server that did not become ready because launch's ready timeout ended it (``sim.launch._wait_ready``'s words):
# the capsule's only PhysX step is at load, so a hang there fails the hang guard by name.
READY_TIMEOUT_WORDS = "not ready in time"


def smoke_row(name, status, measured=None, expected=None, tolerance=None, why=None) -> dict:
    return {"name": name, "ok": True if status == PASSED else False if status == FAILED else None, "status": status,
            "measured": measured, "expected": expected, "tolerance": tolerance, "why": why}


def judged(name, ok: bool, measured, expected, tolerance=None) -> dict:
    return smoke_row(name, PASSED if ok else FAILED, measured, expected, tolerance)


def smoke_verdict(rows: List[dict]) -> dict:
    """{passed, failed, not_run, not_applicable: [names], ok}: ok only when every check is in the list, none failed and
    none did not run (a check that could not run is never passed)."""
    out = {s: [r["name"] for r in rows if r["status"] == s] for s in (PASSED, FAILED, NOT_RUN, NOT_APPLICABLE)}
    named = [r["name"] for r in rows]
    missing = [c for c in CHECKS if c not in named]
    out["missing"] = missing
    out["ok"] = not out[FAILED] and not out[NOT_RUN] and not missing and len(named) == len(set(named))
    return out


def _views_stats(v) -> dict:
    """Per frame: its digest and whether it holds an image (RGB not one flat colour), its finite depth's share and
    largest value; per pair of frames, the share of the pixels finite in both whose depths differ by more than
    ``CAMERA_DEPTH_DIFF_M`` (None when the two have no depth; 1.0 when their shapes differ)."""
    import numpy as np
    out = []
    pairs = []
    depths = [None if f.depth is None else np.asarray(f.depth, dtype=np.float64) for f in v.frames]
    for i in range(len(depths)):
        for j in range(i + 1, len(depths)):
            a, b = depths[i], depths[j]
            if a is None or b is None:
                share = None
            elif a.shape != b.shape:
                share = 1.0
            else:
                both = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
                share = 0.0 if not both.any() else round(float((np.abs(a - b)[both] > CAMERA_DEPTH_DIFF_M).mean()), 4)
            pairs.append({"a": v.frames[i].camera_id, "b": v.frames[j].camera_id, "depth_differs_share": share})
    for f in v.frames:
        rgb = np.asarray(f.rgb)
        d = None if f.depth is None else np.asarray(f.depth, dtype=np.float64)
        finite = None if d is None else d[np.isfinite(d) & (d > 0)]
        out.append({"camera_id": f.camera_id, "bearing_deg": f.bearing_deg, "rgb": digest(rgb),
                    "depth": digest(f.depth),
                    "rgb_flat": bool(rgb.size == 0 or rgb.min() == rgb.max()),
                    "depth_finite_share": None if d is None or d.size == 0 else round(float(finite.size / d.size), 4),
                    "depth_max_m": None if finite is None or finite.size == 0 else round(float(finite.max()), 3)})
    return {"frames": out, "pairs": pairs}


def _forward(v):
    """The level forward frame (bearing 0) of a capture, else the first."""
    return next((f for f in v.frames if abs(f.bearing_deg) < 1e-6), v.frames[0])


def _window_depth(frame) -> Optional[float]:
    """The median finite depth of the frame's centre window (the doorway, seen square from in front of it)."""
    import numpy as np
    d = np.asarray(frame.depth, dtype=np.float64)
    h, w = d.shape[:2]
    win = d[int(h * (0.5 - WINDOW)):int(h * (0.5 + WINDOW)) + 1, int(w * (0.5 - WINDOW)):int(w * (0.5 + WINDOW)) + 1]
    win = win[np.isfinite(win) & (win > 0)]
    return None if win.size == 0 else round(float(np.median(win)), 3)


def _ground(p: dict) -> float:
    """The floor height under the body: its base's z less its base height over the floor."""
    return float(p["z"]) - float(p.get("base_h") or 0.0)


def _body(info: dict) -> dict:
    """The body's radius and clearance as its backend describes them (a carrier's parameters), else the door
    module's defaults."""
    from ..sim.doors import DEFAULT_BODY_RADIUS_M
    params = (((info.get("backend") or {}).get("locomotion") or {}).get("params") or {})
    return {"radius_m": float(params.get("radius_m", DEFAULT_BODY_RADIUS_M)),
            "clearance_m": float(params.get("clearance_m", 0.0))}


def stage_smoke_play(handle, out: Path, fixture, *, budget_s: float = 900.0, seed: int = 7,
                     save_arrays: bool = False) -> dict:
    """Play the fixture's script on ``handle`` (a ``ServerHandle``; the server is left running: the caller stops it
    and judges its exit, ``stage_smoke_checks``). ``budget_s``: the process-level timeout: a server that has not
    answered every call by then is ended (``ServerHandle.end_hung``), so a hang fails by name instead of hanging the
    session. ``save_arrays``: the two captures' arrays as ``out/views_door_closed.npz`` (the start view: the
    closed leaf ahead) and ``out/views_door_open.npz`` (``save_views``). ``open_door`` is called through the client as
    a method calls it (the simulator API; what a model is offered, and in which words, is the agent core's
    ``mapnav_agent.tools``, not here). Returns
    {"state": what each step measured, "lost": why the script stopped early or None, "timer_fired", "wall_s"}."""
    import threading
    from ..score import EvalChannel
    from ..sim import smoke_stage as S
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state: Dict = {}
    fired = threading.Event()

    def end():
        fired.set()
        handle.end_hung()
    timer = threading.Timer(max(0.0, float(budget_s)), end)
    timer.daemon = True
    t0 = time.monotonic()
    timer.start()
    client = None
    lost = None
    try:
        client = handle.client()
        channel = EvalChannel(handle)
        full_reset(client, channel, "initial", seed=seed, run_id="smoke")
        state["info"] = handle.eval_info()                # the full answer (the stage, its physics, its colliders)
        state["pose_start"] = channel.true_pose()
        steady = []
        for _ in range(STEADY_STEPS):
            rep = client.walk(STEADY_STEP_M)
            steady.append({"walk": rep.as_dict(), "pose": channel.true_pose()})
        state["steady"] = steady
        closed = client.capture_views(with_depth=True)          # in room 1, the closed leaf ahead
        state["views_start"] = _views_stats(closed)
        state["pose_view_closed"] = channel.true_pose()
        state["walk_door"] = client.walk(3.0).as_dict()
        state["pose_door"] = channel.true_pose()
        state["door_report"] = client.open_door().as_dict()
        # back to where the closed view was taken (at the leaf the forward camera, ahead of the body, is past it)
        client.turn(180.0)
        client.walk(round(float(state["pose_door"]["x"]) - float(state["pose_view_closed"]["x"]), 3))
        client.turn(180.0)
        opened = client.capture_views(with_depth=True)
        state["pose_view_open"] = channel.true_pose()
        if save_arrays:
            for name, v in (("views_door_closed", closed), ("views_door_open", opened)):
                save_views(out / f"{name}.npz", v)
        fc, fo = _forward(closed), _forward(opened)
        state["doorway"] = {"camera_id": fc.camera_id, "depth_closed_m": _window_depth(fc),
                            "depth_open_m": _window_depth(fo), "rgb_closed": digest(fc.rgb), "rgb_open": digest(fo.rgb),
                            "pose_closed": {k: state["pose_view_closed"][k] for k in ("x", "y", "yaw_deg")},
                            "pose_open": {k: state["pose_view_open"][k] for k in ("x", "y", "yaw_deg")}}
        state["walk_room2"] = client.walk(2.4).as_dict()
        state["pose_room2"] = channel.true_pose()
        state["walk_low"] = client.walk(1.0).as_dict()
        state["pose_low"] = channel.true_pose()
        state["walk_high"] = client.walk(2.0).as_dict()
        state["pose_high"] = channel.true_pose()
        paths = channel.dump_truth(out / "trace", episode=fixture.episode)
        state["truth"] = {p.name: str(p) for p in paths}
        client.close()
        client = None
    except Exception as exc:  # noqa: BLE001 - every later check says it could not run, and why
        lost = f"{type(exc).__name__}: {exc}"[:2000]
    finally:
        timer.cancel()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
    if fired.is_set():
        lost = f"the server had not answered every call after the budget of {budget_s:g} s and was ended" + (
            f" ({lost})" if lost else "")
    return {"state": state, "lost": lost, "timer_fired": fired.is_set(), "wall_s": round(time.monotonic() - t0, 2),
            "budget_s": budget_s, "doors_declared": fixture.doors_declared, "fixture": S.FIXTURE}


def load_failed(exc, *, budget_s: float, wall_s: float) -> dict:
    """What ``stage_smoke_play`` returns when the server never became ready (``exc``, the launch's ``SimError``):
    nothing measured, so every check that needs the server is ``not_run`` with the reason; ``load_error["hung"]``
    when launch's ready timeout ended it (``READY_TIMEOUT_WORDS``), which fails the hang guard by name."""
    text = f"{type(exc).__name__}: {exc}"[:2000]
    return {"state": {}, "lost": f"the server did not become ready ({text})", "timer_fired": False, "wall_s": wall_s,
            "budget_s": budget_s, "load_error": {"error": text, "hung": READY_TIMEOUT_WORDS in str(exc),
                                                 "exit_status": getattr(exc, "exit_status", None),
                                                 "log_path": getattr(exc, "log_path", None)}}


def stage_smoke_checks(played: dict, fixture, *, backend: str, stage_sha256_before: str,
                       stage_sha256_after: Optional[str], exit_status: Optional[int], crashes: list) -> List[dict]:
    """The named checks (``CHECKS``) of a played script, judged; a check whose inputs a lost step left out is
    ``not_run`` with the reason; one the backend cannot make is ``not_applicable`` (``NOT_ON_BACKEND``)."""
    import json
    from ..sim import physics_scene, smoke_stage as S
    st, lost = played["state"], played["lost"]
    skip = NOT_ON_BACKEND.get(backend, {})
    info = st.get("info") or {}
    body = _body(info) if info else None
    leaf = S.SOLID[S.DOOR_ID].box
    rows = []

    def check(name, needs, judge):
        if name in skip:
            rows.append(smoke_row(name, NOT_APPLICABLE, why=skip[name]))
            return
        missing = [k for k in needs if k not in st]
        if missing:
            rows.append(smoke_row(name, NOT_RUN, why=f"no {', '.join(missing)}: {lost or 'not measured'}"))
            return
        try:
            rows.append(judge())
        except Exception as exc:  # noqa: BLE001 - a judge that cannot read what it needs could not run
            rows.append(smoke_row(name, NOT_RUN, why=f"{type(exc).__name__}: {exc}"))

    def identity():
        got = (info.get("loaded_identity") or {})
        measured = {"stage_sha256": got.get("stage_sha256"),
                    "used_layers_outside_closure": got.get("used_layers_outside_closure")}
        return judged("stage_identity", got.get("stage_sha256") == fixture.stage_sha256
                      and not got.get("used_layers_outside_closure"), measured,
                      {"stage_sha256": fixture.stage_sha256, "used_layers_outside_closure": []})
    check("stage_identity", ["info"], identity)

    def scene():
        rec = (info.get("backend") or {}).get("physics_scene") or {}
        measured = {"record": rec, "stage_sha256_before": stage_sha256_before,
                    "stage_sha256_after": stage_sha256_after}
        ok = (rec.get("source") == "session" and rec.get("path") == physics_scene.SESSION_PATH
              and stage_sha256_after is not None and stage_sha256_after == stage_sha256_before)
        return judged("physics_scene_in_session_layer", ok, measured,
                      {"source": "session", "path": physics_scene.SESSION_PATH,
                       "stage file sha256": "unchanged by the run"})
    check("physics_scene_in_session_layer", ["info"], scene)

    def stands():
        p0, start = st["pose_start"], fixture.episode["start"]
        heights = [round(_ground(s["pose"]) + 0.0, 4) for s in st["steady"]]
        base = [round(float(s["pose"]["z"]) - _ground(s["pose"]), 4) for s in st["steady"]]
        z_all = [float(p0["z"])] + [float(s["pose"]["z"]) for s in st["steady"]]
        dyaw = abs((float(p0["yaw_deg"]) - float(start["yaw_deg"]) + 180.0) % 360.0 - 180.0)
        dxy = math.hypot(float(p0["x"]) - start["x"], float(p0["y"]) - start["y"])
        measured = {"start_offset_m": round(dxy, 4), "start_yaw_off_deg": round(dyaw, 3),
                    "floor_under_start_m": round(_ground(p0), 4), "base_z_m": z_all, "floor_under_steps_m": heights,
                    "base_height_m": base, "walks": [s["walk"]["ending"] for s in st["steady"]]}
        ok = (dxy <= POSE_TOL_M and dyaw <= YAW_TOL_DEG and abs(_ground(p0)) <= HEIGHT_TOL_M
              and max(z_all) - min(z_all) <= HEIGHT_TOL_M and all(s["walk"]["ending"] == "done" for s in st["steady"]))
        return judged("capsule_stands", ok, measured,
                      {"start": {k: start[k] for k in ("x", "y", "yaw_deg")}, "floor_m": 0.0,
                       "base_z": f"steady over {STEADY_STEPS} walks of {STEADY_STEP_M} m"},
                      {"pose_m": POSE_TOL_M, "yaw_deg": YAW_TOL_DEG, "height_m": HEIGHT_TOL_M})
    check("capsule_stands", ["pose_start", "steady"], stands)

    def cameras():
        frames = st["views_start"]["frames"]
        digests = [json.dumps(f["rgb"]) for f in frames]
        limit = round(S.room_diagonal_m(), 3)
        shares = [p["depth_differs_share"] for p in st["views_start"]["pairs"]]
        ok = (len(frames) > 0 and not any(f["rgb_flat"] for f in frames) and len(set(digests)) == len(digests)
              and all(s is not None and s >= CAMERA_DISTINCT_SHARE for s in shares)
              and all(f["depth_max_m"] is not None and f["depth_max_m"] <= limit for f in frames))
        return judged("camera_views", ok, st["views_start"],
                      {"frames": "every rig camera: an image (not one flat colour), each unlike the others (RGB "
                                 "digest, and its depth by content: depth_differs_share), its finite depth no deeper "
                                 "than the rooms", "depth_max_m_at_most": limit, "depth_differs_share_at_least":
                       CAMERA_DISTINCT_SHARE}, {"depth_m": CAMERA_DEPTH_DIFF_M})
    check("camera_views", ["views_start"], cameras)

    def door_stop():
        expected_x = leaf[0] - body["radius_m"] - body["clearance_m"]
        x = float(st["pose_door"]["x"])
        ok = st["walk_door"]["ending"] == "blocked" and abs(x - expected_x) <= DOOR_STOP_TOL_M
        return judged("walk_stops_at_closed_door", ok, {"ending": st["walk_door"]["ending"], "x": round(x, 4)},
                      {"ending": "blocked", "x": round(expected_x, 4),
                       "rule": "the leaf's face less the body's radius and clearance"}, {"x_m": DOOR_STOP_TOL_M})
    check("walk_stops_at_closed_door", ["walk_door", "pose_door"], door_stop)

    def door_open():
        rep, dw, p = st["door_report"], st["doorway"], st["pose_room2"]
        closed, opened = dw["depth_closed_m"], dw["depth_open_m"]
        gained = None if closed is None or opened is None else round(opened - closed, 3)
        x0, x1, y0, y1 = S.ROOM_2
        in_room2 = x0 + body["radius_m"] <= float(p["x"]) <= x1 and y0 <= float(p["y"]) <= y1
        ok = (rep.get("opened") is True and gained is not None and gained >= DOORWAY_DEPTH_GAIN_M
              and dw["rgb_open"] != dw["rgb_closed"] and st["walk_room2"]["ending"] == "done" and in_room2)
        return judged("open_door_opens_the_doorway", ok,
                      {"report": rep, "doorway": dw, "doorway_depth_gain_m": gained,
                       "walk": st["walk_room2"]["ending"], "pose": {"x": p["x"], "y": p["y"]}},
                      {"report.opened": True, "doorway_depth_gain_m_at_least": DOORWAY_DEPTH_GAIN_M,
                       "forward view": "differs", "walk": "done", "room_2": list(S.ROOM_2)})
    check("open_door_opens_the_doorway", ["door_report", "doorway", "walk_room2", "pose_room2"], door_open)

    def steps():
        low, high = _ground(st["pose_low"]), _ground(st["pose_high"])
        hx = S.SOLID["/World/Room2/platform_high"].box[0]
        ok = (abs(low - S.LOW_STEP_M) <= STEP_TOL_M and st["walk_high"]["ending"] == "blocked"
              and abs(high - S.LOW_STEP_M) <= STEP_TOL_M and float(st["pose_high"]["x"]) < hx)
        return judged("step_rule_low_climbed_high_refused", ok,
                      {"floor_on_low_m": round(low, 4), "walk_high": st["walk_high"]["ending"],
                       "floor_at_high_m": round(high, 4), "x_at_high": st["pose_high"]["x"]},
                      {"floor_on_low_m": S.LOW_STEP_M, "walk_high": "blocked", "floor_at_high_m": S.LOW_STEP_M,
                       "x_at_high_below": hx}, {"height_m": STEP_TOL_M})
    check("step_rule_low_climbed_high_refused", ["pose_low", "walk_high", "pose_high"], steps)

    def truth():
        doc = json.loads(Path(st["truth"]["episode_truth.json"]).read_text())
        rows_ = jsonl_lines(Path(st["truth"]["trajectory.jsonl"]).read_text())
        opened = (doc.get("doors") or {}).get("opened") or []
        ok = (len(rows_) >= 2 and [e.get("door") for e in opened] == [S.DOOR_ID]
              and (doc.get("doors") or {}).get("doors_opened") == 1 and doc.get("episode", {}).get("episode_id")
              == S.EPISODE_ID)
        return judged("truth_dump_door_event_and_trajectory", ok,
                      {"trajectory_rows": len(rows_), "doors": doc.get("doors"),
                       "path_length_m": doc.get("path_length_m")},
                      {"trajectory_rows_at_least": 2, "opened": [S.DOOR_ID], "doors_opened": 1,
                       "episode_id": S.EPISODE_ID})
    check("truth_dump_door_event_and_trajectory", ["truth"], truth)

    st["_exit"] = {"exit_status": exit_status, "crashes": crashes}
    check("server_exit_clean", ["_exit"], lambda: judged(
        "server_exit_clean", exit_status == 0 and not crashes, {"exit_status": exit_status, "crashes": crashes},
        {"exit_status": 0, "crashes": []}))

    def settings():
        from ..sim.isaac.backend import PHYSICS_SETTINGS
        got = (info.get("backend") or {}).get("physics_settings")
        return judged("physics_settings_read_back", got == PHYSICS_SETTINGS, got, PHYSICS_SETTINGS)
    check("physics_settings_read_back", ["info"], settings)

    def round_listed():
        got = (info.get("backend") or {}).get("round_colliders")
        cyl = (got or {}).get("stage", {}).get("Cylinder", {})
        ok = isinstance(got, dict) and S.CYLINDER in (cyl.get("paths") or [])
        return judged("round_colliders_listed", ok, got,
                      {"stage.Cylinder.paths includes": S.CYLINDER,
                       "robot": "listed (the capsule body authors none: its probe is a mesh)"})
    check("round_colliders_listed", ["info"], round_listed)

    def guard():
        load = played.get("load_error")
        if load is not None and not load["hung"]:
            return smoke_row("no_hang_beside_cylinder_guard_not_a_reproduction", NOT_RUN, why=lost)
        ok = load is None and not played["timer_fired"] and lost is None
        return judged("no_hang_beside_cylinder_guard_not_a_reproduction", ok,
                      {"wall_s": played["wall_s"], "timer_fired": played["timer_fired"], "lost": lost,
                       "load_hung": None if load is None else load["hung"],
                       "cooked": ((info.get("backend") or {}).get("round_colliders") or {}).get("cooked")},
                      {"the server ready within launch's ready timeout (the load's PhysX step)": True,
                       "every call answered within the budget": True,
                       "note": "a guard against the PhysX cylinder hang, not a reproduction of it"},
                      {"budget_s": played["budget_s"]})
    check("no_hang_beside_cylinder_guard_not_a_reproduction", ["info"] if "load_error" not in played else [], guard)
    st.pop("_exit", None)
    order = {c: k for k, c in enumerate(CHECKS)}
    return sorted(rows, key=lambda r: order.get(r["name"], len(order)))
