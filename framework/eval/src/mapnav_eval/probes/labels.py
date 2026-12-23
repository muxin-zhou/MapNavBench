"""Truth labels of captured frames for the perception probe (hm_rd Stage 0's ``label_frames``, generalised).

For a frame (a true pose and the robot's arc length along the route) and a route target (a world point, an optional
footprint, its kind and its arc length along the route), ``label`` gives:
- the distance and the bearing (clockwise, the method's convention: positive is on the RIGHT) to the target (the
  footprint's nearest point when it has one, else its point) and whether it is in each camera's horizontal field of
  view (geometry only: ``in_view``, ``footprint_in_view``);
- ``reach``, by kind: a ``destination`` within ``Rules.dest_reach_m`` of its footprint (the episode's headline zone);
  a ``decision`` within ``decision_reach_m`` of its point; a pass-by ``landmark`` abeam (|bearing| within
  ``abeam_deg`` of 90 degrees) and within ``abeam_radius_m``;
- ``seen``: the target within ``seen_range_m`` (A PROXY: occlusion is not modelled, README.md);
- ``passed``: the robot's arc length has reached the target's too-far mark (the next target's arc length, or its
  own plus ``passed_margin_m`` for the last);
- the truth of the two state questions (``search_state``: too_far / seen / not_seen; ``approach_state``: reached /
  approaching / lost) and of the steer (ahead / bear_left / bear_right, from the route ``steer_lookahead_m`` ahead in
  search, from the target in approach).
``schedule`` walks the frames in order with a current target: search until it was seen, approach after; the next
target after a frame where it was reached or passed.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import List, Mapping, Optional, Sequence, Tuple

from ..sim.api import wrap_deg

KINDS = ("destination", "decision", "landmark")
SEARCH_STATES = ("seen", "not_seen", "too_far")
APPROACH_STATES = ("approaching", "reached", "lost")
STEERS = ("ahead", "bear_left", "bear_right")


@dataclass(frozen=True)
class Rules:
    """The label constants (hm_rd Stage 0's, with the destination's reach the episode's headline zone)."""
    dest_reach_m: float = 3.0
    decision_reach_m: float = 5.0          # "the branch is beside you or just ahead"; node points carry warp error
    abeam_deg: float = 30.0
    abeam_radius_m: float = 15.0
    seen_range_m: float = 30.0             # the seen proxy's range
    passed_margin_m: float = 5.0
    steer_deg: float = 40.0                # "ahead" within +- steer_deg / 2
    steer_lookahead_m: float = 4.0
    project_window_m: float = 8.0          # a frame's arc length within this of the previous frame's (``arc_lengths``)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Target:
    """A route target: its id, kind (``KINDS``), world point, footprint (a shapely geometry or None) and arc length
    along the route (``s_too_far`` is filled by ``targets_along``); ``label`` and ``names`` are the level parse's
    words for its node (``named_target``), what a tool is told the target is (``describe``)."""
    node_id: str
    kind: str
    xy: Tuple[float, float]
    footprint: object = None
    s_node: float = 0.0
    s_too_far: float = 0.0
    label: str = ""
    names: Tuple[str, ...] = ()


def named_target(parse: Mapping, node_id: str, kind: str, xy: Sequence[float], footprint=None) -> Target:
    """A target named as the level's parse names its node (its ``label`` and ``names``; a parse in an hm3-map-1
    wrapper or raw). A node the parse does not hold is refused (KeyError, naming it)."""
    body = parse["topology"] if parse.get("schema_version") == "hm3-map-1" else parse
    node = next((n for n in body.get("nodes") or () if n.get("id") == node_id), None)
    if node is None:
        raise KeyError(f"node {node_id!r} is not a node of the parse")
    return Target(node_id, kind, (float(xy[0]), float(xy[1])), footprint, label=str(node.get("label") or ""),
                  names=tuple(str(n) for n in node.get("names") or ()))


def bearing_cw(observer: Sequence[float], yaw_deg: float, target: Sequence[float]) -> float:
    """The bearing of ``target`` from ``observer`` heading ``yaw_deg`` (world, CCW), clockwise positive."""
    heading = math.degrees(math.atan2(target[1] - observer[1], target[0] - observer[0]))
    return wrap_deg(-(heading - yaw_deg))


def in_view(bearing_cw_deg: float, view_bearing_cw_deg: float, hfov_deg: float) -> bool:
    return abs(wrap_deg(bearing_cw_deg - view_bearing_cw_deg)) <= hfov_deg / 2.0


def footprint_in_view(geom, observer: Sequence[float], yaw_deg: float, view_bearing_cw_deg: float,
                      hfov_deg: float) -> bool:
    """Whether any part of a footprint lies in a camera's horizontal field of view (geometry only); True when the
    observer stands inside it. The footprint's angular extent is the interval its vertices span."""
    from shapely.geometry import MultiPolygon, Point, Polygon
    from shapely.ops import nearest_points
    p = Point(float(observer[0]), float(observer[1]))
    if geom.contains(p):
        return True
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom] if isinstance(geom, Polygon) else []
    q = nearest_points(geom, p)[0]
    pts = [c for poly in polys for c in poly.exterior.coords] + [(q.x, q.y)]
    rel = [wrap_deg(bearing_cw(observer, yaw_deg, c) - view_bearing_cw_deg) for c in pts]
    if any(abs(b) <= hfov_deg / 2.0 for b in rel):
        return True
    unwrapped = [rel[0] + wrap_deg(b - rel[0]) for b in rel]
    return min(unwrapped) <= 0.0 <= max(unwrapped) and max(unwrapped) - min(unwrapped) < 180.0


def steer_label(bearing_cw_deg: Optional[float], steer_deg: float) -> Optional[str]:
    if bearing_cw_deg is None:
        return None
    if abs(bearing_cw_deg) <= steer_deg / 2.0:
        return "ahead"
    return "bear_right" if bearing_cw_deg > 0 else "bear_left"


def targets_along(targets: Sequence[Target], route, passed_margin_m: float) -> List[Target]:
    """The targets with their arc length on ``route`` (a shapely LineString) and their too-far marks."""
    from shapely.geometry import Point
    placed = [replace(t, s_node=float(route.project(Point(*t.xy)))) for t in targets]
    return [replace(t, s_too_far=max(t.s_node, placed[i + 1].s_node) if i + 1 < len(placed)
                    else t.s_node + passed_margin_m) for i, t in enumerate(placed)]


def label(pose: Mapping, s_robot: float, target: Target, route, views: Mapping[str, Tuple[float, float]],
          rules: Rules) -> dict:
    """The truth row of one (frame, target). ``views``: {view id: (bearing clockwise from the heading, horizontal
    field of view)} of the rig; ``route``: the shortest route as a shapely LineString."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    xy, yaw = (float(pose["x"]), float(pose["y"])), float(pose["yaw_deg"])
    d_node = math.hypot(target.xy[0] - xy[0], target.xy[1] - xy[1])
    b_node = bearing_cw(xy, yaw, target.xy)
    fp = target.footprint
    if fp is not None:
        q = nearest_points(fp, Point(*xy))[0]
        point, d_target = (q.x, q.y), float(fp.distance(Point(*xy)))
    else:
        point, d_target = target.xy, d_node
    b_target = bearing_cw(xy, yaw, point) if d_target > 1e-6 else 0.0
    if target.kind == "destination":
        reach = d_target <= rules.dest_reach_m
    elif target.kind == "decision":
        reach = d_node <= rules.decision_reach_m
    else:
        reach = abs(abs(b_target) - 90.0) <= rules.abeam_deg and d_target <= rules.abeam_radius_m
    seen = d_target <= rules.seen_range_m
    passed = s_robot >= target.s_too_far
    ahead = route.interpolate(min(route.length, s_robot + rules.steer_lookahead_m))
    b_route = bearing_cw(xy, yaw, (ahead.x, ahead.y))
    in_view_target = {v: (footprint_in_view(fp, xy, yaw, b, h) if fp is not None else in_view(b_node, b, h))
                      for v, (b, h) in views.items()}
    return {"node_id": target.node_id, "kind": target.kind, "label": target.label, "names": list(target.names),
            "has_footprint": fp is not None,
            "d_node_m": round(d_node, 3), "d_target_m": round(d_target, 3),
            "bearing_target_cw_deg": round(b_target, 2), "in_view": in_view_target, "reach": reach, "seen": seen,
            "passed": passed, "s_robot_m": round(s_robot, 2), "s_too_far_m": round(target.s_too_far, 2),
            "search_state": "too_far" if passed and not reach else ("seen" if seen or reach else "not_seen"),
            "approach_state": "reached" if reach else ("approaching" if seen else "lost"),
            "steer_route": steer_label(b_route, rules.steer_deg),
            "steer_target": steer_label(b_target, rules.steer_deg)}


def schedule(rows_by_frame: Sequence[Sequence[dict]]) -> List[Optional[Tuple[int, str]]]:
    """Per frame: (index of the current target, phase), or None after the last target is done."""
    out, k, seen_before = [], 0, False
    for rows in rows_by_frame:
        if k >= len(rows):
            out.append(None)
            continue
        out.append((k, "approach" if seen_before else "search"))
        if rows[k]["seen"]:
            seen_before = True
        if rows[k]["reach"] or rows[k]["passed"]:
            k, seen_before = k + 1, False
    return out


def arc_lengths(poses: Sequence[Mapping], route, window_m: float = 8.0) -> List[float]:
    """The robot's arc length along ``route`` at each pose, each projection kept within ``window_m`` of the previous
    one (so a route that folds back on itself is not skipped)."""
    from shapely.geometry import Point
    from shapely.ops import substring
    out, hint = [], 0.0
    for pose in poses:
        lo, hi = max(0.0, hint - window_m), min(route.length, hint + window_m)
        part = substring(route, lo, hi)
        s = lo + float(part.project(Point(float(pose["x"]), float(pose["y"])))) if part.length > 0 else lo
        out.append(s)
        hint = s
    return out


def label_frames(frames: Sequence[Mapping], targets: Sequence[Target], route, views, rules: Rules) -> List[dict]:
    """Every (frame, target) row of a capture, in order, with ``frame``, ``k``, ``current`` and ``phase``.
    ``frames``: rows with ``index`` and ``true_pose``."""
    placed = targets_along(targets, route, rules.passed_margin_m)
    s_of = arc_lengths([f["true_pose"] for f in frames], route, rules.project_window_m)
    by_frame = [[{"frame": f["index"], "k": k + 1, **label(f["true_pose"], s, t, route, views, rules)}
                 for k, t in enumerate(placed)] for f, s in zip(frames, s_of)]
    for rows, cur in zip(by_frame, schedule(by_frame)):
        for i, row in enumerate(rows):
            row["current"] = cur is not None and cur[0] == i
            row["phase"] = cur[1] if row["current"] else None
    return [row for rows in by_frame for row in rows]
