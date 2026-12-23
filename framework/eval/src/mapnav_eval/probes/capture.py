"""Frames along the shortest route, with the true pose of each (hm_rd Stage 0's ``capture_frames``, generalised).

``capture_along`` drives a simulator along a route from truth, no method and no model: capture the rig's views,
then project the TRUE pose on the route (within ``Plan.project_window_m`` of the last arc length), turn in place
toward the route point ``Plan.lookahead_m`` ahead and walk ``Plan.step_m`` (less near the end); a blocked walk is
followed by sidesteps (``Plan.sidestep_offsets_deg``, each ``Plan.sidestep_m``). It stops at the route's end, after
``Plan.max_blocked_in_row`` steps blocked even after their sidesteps, or after ``max_steps``. ``sim``: anything with
the simulator client's ``turn`` (counter-clockwise degrees), ``walk``, ``capture_views`` and ``odometry``; ``truth``:
anything with ``true_pose()`` (the eval channel). Each frame row: ``index``, ``true_pose``, ``odometry``, ``s_m``,
``remaining_m`` and its ``views`` ({view_id, bearing_deg, image_path}); the views are PNG files under ``out``. The
true poses stay on the evaluation side: ``replay`` shows a tool a frame's views and the asked part of a question
(``replay.asked``), never the frame row.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .labels import bearing_cw


@dataclass(frozen=True)
class Plan:
    step_m: float = 4.0
    lookahead_m: float = 4.0
    project_window_m: float = 8.0
    end_tolerance_m: float = 1.0
    min_turn_deg: float = 2.0
    max_blocked_in_row: int = 3
    sidestep_offsets_deg: Tuple[float, ...] = (-45.0, 45.0, -90.0, 90.0)
    sidestep_m: float = 1.0

    def as_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def plan_step(route, pose: dict, s_hint: float, plan: Plan) -> dict:
    """The next truth-driven move from a true pose (``route``: a shapely LineString): its arc length, the
    counter-clockwise turn toward the route ahead, the walk and whether the route is done."""
    from shapely.geometry import Point
    from shapely.ops import substring
    lo, hi = max(0.0, s_hint - plan.project_window_m), min(route.length, s_hint + plan.project_window_m)
    part = substring(route, lo, hi)
    xy = (float(pose["x"]), float(pose["y"]))
    s = lo + float(part.project(Point(*xy))) if part.length > 0 else lo
    remaining = route.length - s
    ahead = route.interpolate(min(route.length, s + plan.lookahead_m))
    return {"s": s, "remaining_m": remaining, "done": remaining < plan.end_tolerance_m,
            "turn_ccw_deg": -bearing_cw(xy, float(pose["yaw_deg"]), (ahead.x, ahead.y)),
            "walk_m": min(plan.step_m, max(remaining, 0.0))}


def _save(views, folder: Path) -> List[dict]:
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame in views.frames:
        path = folder / f"{frame.camera_id}.png"
        Image.fromarray(frame.rgb).save(path)
        rows.append({"view_id": frame.camera_id, "bearing_deg": float(frame.bearing_deg), "image_path": str(path)})
    return rows


def capture_along(sim, truth, route, out: Path, *, plan: Plan = Plan(), max_steps: Optional[int] = None) -> dict:
    """Capture frames along ``route`` (module docstring) into ``out``: ``frames.jsonl`` and ``frames/<index>/``.
    Returns {"ended": route_end | blocked | max_steps, "frames", "plan"}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    budget = max_steps if max_steps is not None else int(math.ceil(route.length / plan.step_m) * 1.5 + 10)
    s_hint, blocked_in_row, ended, index = 0.0, 0, "max_steps", 0
    with (out / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(budget + 1):
            pose = truth.true_pose()
            move = plan_step(route, pose, s_hint, plan)
            s_hint = move["s"]
            views = sim.capture_views(with_depth=False)
            row = {"index": index, "true_pose": {k: pose[k] for k in ("x", "y", "yaw_deg")},
                   "odometry": sim.odometry().as_dict(), "s_m": round(move["s"], 3),
                   "remaining_m": round(move["remaining_m"], 3),
                   "views": _save(views, out / "frames" / f"{index:04d}")}
            handle.write(json.dumps(row) + "\n")
            if move["done"]:
                ended = "route_end"
                break
            if index == budget:
                break
            if abs(move["turn_ccw_deg"]) >= plan.min_turn_deg:
                sim.turn(move["turn_ccw_deg"])
            walk = sim.walk(move["walk_m"])
            still_blocked = walk.ending == "blocked"
            if still_blocked:
                current = 0.0
                for offset in plan.sidestep_offsets_deg:
                    sim.turn(offset - current)
                    current = offset
                    if sim.walk(plan.sidestep_m).ending != "blocked":
                        still_blocked = False
                        break
            blocked_in_row = blocked_in_row + 1 if still_blocked else 0
            if blocked_in_row >= plan.max_blocked_in_row:
                ended = "blocked"
                break
    return {"ended": ended, "frames": index + 1, "plan": plan.as_dict()}
