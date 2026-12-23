"""The checks of a MapLadder area's episode rows (``./mapnav area check``), each by another route than the generator's
(``episode_draw``) where one exists; evaluation side. ``run_all(rows, data, gt_dir)`` gives [(check, ok, detail)]
(``only``: just the checks it names). Where several G* edges join two nodes, scipy's Dijkstra is given the shortest
(``_matrix``), as every walk takes it.

- rows: the ids, levels and slots (6 episodes x 5 levels), every field the runner and the scorer read, and each
  episode the same at every level but its goal's label and its setting-K pose;
- frozen lengths: ``ref_length_m`` a positive number (R8; the walk cap of O31 is set from it, and the scorer would take
  0, a negative length or true), the walk cap computable, the length measured again along the reference polyline (the
  polyline cut by the zone polygon, by shapely), the polyline on G* but for its last step to the footprint (shapely),
  and the shortest way into the zone on G* the frozen length, neither shorter nor longer (G* sampled every 5 cm, the
  first sample in the zone refined by bisection; its node distances by scipy);
- the scorer's reads: its frozen reference, its front nodes on G* (``TruthSourceError``), the goal's eligibility and
  the area's success zones, by the scorer's own functions;
- the start rule (owner decision O26): the start's distance to the goal by the scorer's ``goal_distance`` (a room
  goal's walked on the family's zone, fw-27 (4));
- route lengths: scipy's Dijkstra on the edges' polyline arc lengths, and the runner's G* route polyline;
- bits: outdoors the walk line against each R* junction's footprint disc, the junctions, their degrees and their
  footprints read again from R* and the area spec (``_rstar_junctions``, not the rule's); indoors the places and their
  options counted again from the room graph's written ways (the room graph itself is ``route_bits.room_graph``'s);
- cells: the length class, the start class (scipy's Dijkstra for the 10 u walk), the edge margin of the walk and of
  the reference route (but for its step's end on the footprint) and the route's ``leaves_frame``, the start's hash and
  yaw, and the spread (6 starts of their own, 2 episodes per length class);
- setting-K poses: every start through every level's warp (the evaluation side's ``warp.py``), inside the map, the
  round trip back to the world, and the runner's own reader of the pose (``gate.k_start_pose_map``).

An indoor area that pins a free floor (owner decision O91, ``free_floor``) has its episodes' walks on it, so its
frozen lengths are not walks on G* (``_off_gstar`` and ``_other_ways`` skip them), its bits are read along those walks
again (``_free_places``), its starts are not its start nodes and its runner's G* route starts where the episode was
drawn; two more checks (``FREE_CHECKS``) take their place:

- starts on the free floor: every start in a start cell of the free floor, and the start rule
  (``free_floor.START_RULE``) again, the free floor's reach of the goal's zone by its parts (scipy's connected
  components) and the start rule's distance by the scorer's ``d_goal``; six starts at six points;
- frozen lengths on the free floor: every reference route on the free floor's cells inside the edge margin (each point
  every half cell, within the point's step of the last) from its start, and every frozen length between the straight
  line into the zone and the free floor's 8-neighbour walk (scipy's Dijkstra from the start).

These two build the free floor's graph from its file themselves (``_floor_graph``), not by the generator's.

An area whose draw is given trips by a record (``AreaData.given``: a closure record's trips, ``mapladder_closures``)
has their rows checked apart from its own six (``run_all``): the policy's checks take its six as before, and the given
trips' rows take ``check_given`` (one row per trip and level, each a row as ``check_rows`` wants it, carrying its
record's fields unchanged, the same at every level) and the checks that read one row at a time (``GIVEN_ROW_CHECKS``);
the spread of the cells and the free floor's start order are the six's (a given trip may start where another starts).

An episode whose start the owner shifted (owner decision O101, a slot fix's ``start_shift``) starts off its start
node, and its reference route and its walk start there with the straight step back to the node: the checks above
measure its frozen length on G* from the node and add that step (``_off_gstar``, ``_other_ways``), count its bits
along that step and the runner's G* route from the node (``_walk_line``), measure the route from where it was drawn,
and leave its start to one more check (``SHIFT_CHECKS``): every shifted start is its start node's point moved by
exactly the pinned shift, as its rows record, its reference route starts there with the step to its node, and no
other row is shifted.
"""
from __future__ import annotations

import collections
import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

LADDER_SAME = ("start", "ref_length_m", "ref_footprint_id", "ref_front_node", "reference_route", "odom_seed",
               "request", "request_source", "cell", "iworld", "start_rule", "ladder_episode", "slot", "area", "split",
               "free_floor", "start_shift", "walk_budget")
GOAL_SAME = ("destination_id", "members", "front_nodes", "front_nodes_world", "front_nodes_source", "labels",
             "reached_node", "nearest_member", "oracle_goal", "success_radius_m", "before", "zone_rule", "walls")
LENGTH_TOL_M = 0.01           # two measurements of one length agree within this
ON_GSTAR_M = 0.001            # a reference polyline's walk lies within this of G*'s edges


def _matrix(g: dict, length):
    """({G* node id: index}, G*'s sparse matrix of ``length(edge)`` in both directions), for scipy's Dijkstra: where
    several edges join two nodes, the shortest (scipy would add them up)."""
    from scipy.sparse import coo_matrix
    k = {n["id"]: i for i, n in enumerate(g["nodes"])}
    W: Dict[Tuple[int, int], float] = {}
    for e in g["edges"]:
        L = float(length(e))
        for a, b in ((k[e["u"]], k[e["v"]]), (k[e["v"]], k[e["u"]])):
            W[(a, b)] = min(L, W.get((a, b), math.inf))
    I, J = (list(x) for x in zip(*W)) if W else ([], [])
    return k, coo_matrix((list(W.values()), (I, J)), shape=(len(k), len(k))).tocsr()


def _members(row):
    from mapnav_eval.score import goal_members
    return goal_members({"goal": row["goal"]})


def _zone(row, radius):
    """(the union of the goal's zones, its walls: ``mapnav_eval.score.walls.Walls`` of the row's ``goal.walls``, the
    walls rule; None without them)."""
    from shapely.ops import unary_union
    from mapnav_eval.score import walls as score_walls
    return unary_union([m["geom"] for m in _members(row)]), score_walls.read(row.get("goal"))


def _first_arrived(pts, zone, radius: float, walls) -> Optional[float]:
    """The length along a polyline to its first point within ``radius`` of ``zone`` with no wall between it and the
    goal (``walls``), measured apart from the draw: its 1 cm samples, then bisection between the last sample outside
    and the first inside; None when no sample is in."""
    from shapely.geometry import Point

    def inside(p):
        return zone.distance(Point(p)) <= radius and walls.side(p[0], p[1], zone) != "far"
    s = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = math.dist(a, b)
        n = max(1, int(math.ceil(seg / 0.01)))
        for j in range(n + 1):
            if inside((a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n)):
                if j == 0:
                    return s
                lo, hi = (j - 1) / n, j / n
                for _ in range(30):
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if inside((a[0] + (b[0] - a[0]) * mid, a[1] + (b[1] - a[1]) * mid)) else (mid, hi)
                return s + seg * hi
        s += seg
    return None


def check_rows(rows: Sequence[dict], data) -> Tuple[bool, str]:
    from . import episode_draw as ed
    problems = []
    seen = collections.Counter((r.get("slot"), r.get("map_level")) for r in rows)
    want = {(s, L) for s in range(1, 7) for L in ed.LEVELS}
    if set(seen) != want or any(n != 1 for n in seen.values()):
        problems.append(f"not one row per episode (1-6) and level ({len(rows)} rows)")
    for r in rows:
        problems += _row_problems(r, data)
    problems += _same_problems(rows)
    return not problems, ("30 rows: 6 episodes x 5 levels, each episode the same at every level but its goal's label "
                          "and its setting-K pose" if not problems else "; ".join(problems[:6]))


def check_given(rows: Sequence[dict], data) -> Tuple[bool, str]:
    """The rows of the trips a record gives the draw (``AreaData.given``): one row per trip and level (the area's
    levels and the trip's own), each a row as ``check_rows`` wants it, carrying the trip's record fields (its ``row``
    block) unchanged, and the same at every level but its goal's label and its setting-K pose."""
    from . import episode_draw as ed
    given = getattr(data, "given", None) or {}
    trips = {t["slot"]: t for t in given.get("trips") or []}
    problems = []
    seen = collections.Counter((r.get("slot"), r.get("map_level")) for r in rows)
    want = {(s, L) for s, t in trips.items() for L in (*ed.LEVELS, *t.get("levels", ()))}
    if set(seen) != want or any(n != 1 for n in seen.values()):
        problems.append(f"not one row per given trip ({sorted(trips)}) and level ({len(rows)} rows)")
    for r in rows:
        problems += _row_problems(r, data)
        t = trips.get(r.get("slot"))
        if t is not None and any(r.get(k) != v for k, v in (t.get("row") or {}).items()):
            problems.append(f"{r['episode_id']}: it does not carry its trip's record fields "
                            f"({sorted((t.get('row') or {}))})")
    problems += _same_problems(rows)
    return not problems, (f"{len(rows)} rows: {len(trips)} trips given by {given.get('source')} x their levels, each "
                          "carrying its record's fields, the same at every level but its goal's label and its "
                          "setting-K pose" if not problems else "; ".join(problems[:6]))


def _row_problems(r: dict, data) -> List[str]:
    """What is wrong with one row by itself (``check_rows``, ``check_given``)."""
    from . import episode_draw as ed
    from .inputs import parse_episode_id
    problems = []
    try:
        area, level, split = parse_episode_id(r.get("episode_id", ""))
    except ValueError as exc:
        problems.append(str(exc))
        return problems
    if (area, split, level) != (data.area, data.split, r.get("map_level")) or r.get("area") != f"area_{data.area}" \
            or r.get("split") != data.split or r["episode_id"] != ed.episode_id(data.area, level, split, r.get("slot", 0)):
        problems.append(f"{r['episode_id']}: its id, area, split, level and slot disagree")
    pub = r.get("public") or {}
    if pub.get("episode_id") != r["episode_id"] or pub.get("map_level") != level or pub.get("area") != r.get("area") \
            or "request" not in pub or pub.get("request") != r.get("request") or not isinstance(pub.get("seed"), int) \
            or isinstance(pub.get("seed"), bool) or pub.get("seed") != r.get("odom_seed"):
        problems.append(f"{r['episode_id']}: its public block is not the row's")
    g = r.get("goal") or {}
    if g.get("front_nodes_source") != "gt_graph" or g.get("eligible") is not True or not g.get("front_nodes_world"):
        problems.append(f"{r['episode_id']}: the goal's front nodes are not from G*, or it is not eligible")
    if g.get("name") != (g.get("labels") or {}).get(level) or not g.get("name"):
        problems.append(f"{r['episode_id']}: the goal's name is not its label at {level}")
    k = (r.get("settings") or {}).get("K") or {}
    if k.get("oracle_channels") != ["start_pose"] or (r.get("settings") or {}).get("U") != {"oracle_channels": []}:
        problems.append(f"{r['episode_id']}: its settings are not U (no channel) and K (the start pose)")
    start = r.get("start") or {}
    if not all(isinstance(start.get(c), (int, float)) and not isinstance(start.get(c), bool)
               for c in ("x", "y", "yaw_deg")):
        problems.append(f"{r['episode_id']}: its start has no x, y and yaw")
    return problems


def _same_problems(rows: Sequence[dict]) -> List[str]:
    """Each episode's fields that must be the same at every level (``LADDER_SAME``, ``GOAL_SAME``) and are not."""
    problems = []
    by_slot = collections.defaultdict(list)
    for r in rows:
        by_slot[r.get("slot")].append(r)
    for slot, rs in sorted(by_slot.items(), key=lambda kv: str(kv[0])):
        for key in LADDER_SAME:
            if len({repr(r.get(key)) for r in rs}) > 1:
                problems.append(f"episode {slot}: {key} differs between its levels")
        for key in GOAL_SAME:
            if len({repr((r.get("goal") or {}).get(key)) for r in rs}) > 1:
                problems.append(f"episode {slot}: goal.{key} differs between its levels")
    return problems


def check_lengths(rows: Sequence[dict], data) -> Tuple[bool, str]:
    from shapely.geometry import LineString, Point
    from mapnav_eval.run_config import row_walk_cap
    from mapnav_eval.score import success_zones
    problems, good, caps = [], [], set()
    radius = success_zones(f"area_{data.area}")["headline_m"]
    for r in rows:
        L = r.get("ref_length_m")
        if isinstance(L, bool) or not isinstance(L, (int, float)) or not math.isfinite(L) or L <= 0:
            problems.append(f"{r['episode_id']}: ref_length_m {L!r} is not a positive number")
            continue
        try:
            caps.add(row_walk_cap(r)[0])           # its frozen L* and, recorded, its drawn route R
        except ValueError as exc:
            problems.append(f"{r['episode_id']}: {exc}")
            continue
        good.append(r)                                  # a frozen length the other checks can measure
        rr = r.get("reference_route") or {}
        if rr.get("length_m") != L or rr.get("success_radius_m") != radius:
            problems.append(f"{r['episode_id']}: reference_route.length_m or its radius is not the frozen one")
        zone, walls = _zone(r, radius)
        line = LineString(rr.get("polyline") or [[0, 0], [0, 0]])
        p0 = line.coords[0]
        if Point(p0).distance(zone) <= radius and (walls is None or walls.side(p0[0], p0[1], zone) != "far"):
            problems.append(f"{r['episode_id']}: the reference route starts inside the zone")
            continue
        if walls is not None:                           # the walls rule: its first place with no wall between
            if walls.radius != radius:
                problems.append(f"{r['episode_id']}: goal.walls holds the cells for {walls.radius} m, not {radius} m")
                continue
            first = _first_arrived(list(line.coords), zone, radius, walls)
            if first is None:
                problems.append(f"{r['episode_id']}: the reference route never comes where no wall stands between "
                                "it and the goal")
                continue
        else:
            cut = line.intersection(zone.buffer(radius, quad_segs=256))
            coords = [c for part in getattr(cut, "geoms", [cut]) for c in (part.coords if hasattr(part, "coords") else [])]
            if not coords:
                problems.append(f"{r['episode_id']}: the reference route never enters the zone")
                continue
            first = min(line.project(Point(c)) for c in coords)
        if abs(first - L) > LENGTH_TOL_M:
            problems.append(f"{r['episode_id']}: the zone polygon cuts the reference route at {first:.3f} m, not at "
                            f"its frozen {L} m")
    on_gstar = [r for r in good if not r.get("free_floor")]       # a free floor's walks: check_free_lengths (O91)
    problems += _off_gstar(on_gstar, data)
    problems += _other_ways(on_gstar, data, radius)
    caps = sorted(caps)
    walks = ("which walks on G*, and the shortest way into the zone on G* again" if len(on_gstar) == len(good) else
             "which walks the free floor (its walks: the free floor's checks, O91)")
    return not problems, (f"every ref_length_m a positive number, measured again along its route, {walks}; walk caps "
                          f"{caps[0]}-{caps[-1]} m" if not problems and caps else "; ".join(problems[:6]))


def _off_gstar(rows, data) -> List[str]:
    """Episodes whose reference polyline leaves G* before its last step (the straight step to the goal's footprint):
    every segment but the last within ``ON_GSTAR_M`` of a G* edge's polyline."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    near = unary_union([LineString(e["polyline"]) for e in data.gstar["edges"] if len(e.get("polyline") or []) >= 2]
                       ).buffer(ON_GSTAR_M)
    out = []
    for r in rows:
        if r["map_level"] != "L1":
            continue
        pl = [tuple(p) for p in r["reference_route"]["polyline"]]
        if r.get("start_shift"):                 # a shifted start (O101): its straight step to its start node first
            pl = pl[1:]
        walk = LineString(pl[:-1]) if len(pl) >= 3 else Point(pl[0])
        if walk.difference(near).length > 1e-6 or not near.contains(Point(pl[0])):
            out.append(f"{r['ladder_episode']}: its reference route leaves G* before its last step")
    return out


def _other_ways(rows, data, radius) -> List[str]:
    """Episodes whose frozen length is not the shortest way into the zone on G*: G* walked from the start (scipy's
    Dijkstra on the edges' lengths) to every edge's first point in the zone from either end (the edge sampled every
    5 cm, the first sample in the zone refined by bisection), and to every target node with the straight step from
    it."""
    import numpy as np
    from scipy.sparse.csgraph import dijkstra
    from shapely.geometry import LineString, Point
    g = data.gstar
    k, M = _matrix(g, lambda e: e["length_m"])
    pos = {n["id"]: (n["x"], n["y"]) for n in g["nodes"]}
    def first_sample(pts, zone):
        """The length along a polyline to its first point in the zone: its 5 cm samples, then bisection between the
        last one outside and the first inside; None when no sample is in the zone."""
        def inside(a, b, t):
            return zone.distance(Point(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)) <= radius
        s = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            seg = math.dist(a, b)
            n = max(1, int(math.ceil(seg / 0.05)))
            for j in range(n + 1):
                if inside(a, b, j / n):
                    if j == 0:
                        return s
                    lo, hi = (j - 1) / n, j / n
                    for _ in range(30):
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if inside(a, b, mid) else (mid, hi)
                    return s + seg * hi
            s += seg
        return None
    out = []
    for r in rows:
        if r["map_level"] != "L1":
            continue
        zone, _ = _zone(r, radius)
        D = dijkstra(M, directed=True, indices=k[r["start"]["node"]])
        best = math.inf
        for e in g["edges"]:
            pl = e.get("polyline") or [pos[e["u"]], pos[e["v"]]]
            if len(pl) < 2 or LineString(pl).distance(zone) > radius:     # no point of this edge in the zone
                continue
            if math.dist(pl[0], pos[e["u"]]) > math.dist(pl[-1], pos[e["u"]]):
                pl = pl[::-1]
            for src, pts in ((e["u"], pl), (e["v"], pl[::-1])):
                if np.isfinite(D[k[src]]):
                    s = first_sample(pts, zone)
                    if s is not None:
                        best = min(best, D[k[src]] + s)
        for t in r["goal"]["target_nodes"]:
            if np.isfinite(D[k[t]]):
                best = min(best, D[k[t]] + max(0.0, zone.distance(Point(pos[t])) - radius))
        if r.get("start_shift"):                 # a shifted start (O101): its straight step to its start node first
            best += math.dist((r["start"]["x"], r["start"]["y"]), pos[r["start"]["node"]])
        if not abs(best - r["ref_length_m"]) <= LENGTH_TOL_M:
            out.append(f"{r['ladder_episode']}: the shortest way into the zone on G* is {best:.3f} m, its frozen "
                       f"length {r['ref_length_m']} m")
    return out


def check_scorer_reads(rows: Sequence[dict], data, gt_dir) -> Tuple[bool, str]:
    from mapnav_eval.score import check_front_nodes, check_goal_eligible, frozen_reference, success_zones
    problems = []
    for r in rows:
        try:
            L, _, node, _ = frozen_reference(r, _members(r))
            if L != r["ref_length_m"] or node != r["ref_front_node"]:
                problems.append(f"{r['episode_id']}: the scorer reads another frozen reference")
            check_front_nodes(r, gt_dir)
            check_goal_eligible(r, gt_dir)
            if success_zones(r["area"])["headline_m"] != r["goal"]["success_radius_m"]:
                problems.append(f"{r['episode_id']}: goal.success_radius_m is not its area's headline zone")
        except ValueError as exc:            # the scorer's refusals (FrozenReferenceError, TruthSourceError, ...)
            problems.append(f"{r['episode_id']}: {type(exc).__name__}: {exc}")
    return not problems, ("the scorer takes every row's frozen reference, front nodes, goal and zones"
                          if not problems else "; ".join(problems[:6]))


def start_distance(r: dict, data) -> float:
    """A row's start distance from its goal as the scorer measures it (``score.goal_distance``): a room goal walked on
    the family's zone (``AreaData.distance``, fw-27 (4)), refused without one; every other goal from its footprint."""
    from mapnav_eval.score import goal_distance, is_room_goal
    x, y, z = r["start"]["x"], r["start"]["y"], r["start"].get("z")
    if is_room_goal(r["goal"]) and getattr(data, "distance", None) is not None:
        g = r["goal"]
        goal = {"id": g["destination_id"], "members": g["members"], "level_m": g.get("floor_level_m")}
        return float(data.distance(goal, x, y, z))
    return float(goal_distance(r)(x, y, z))


def check_start_rule(rows: Sequence[dict], data) -> Tuple[bool, str]:
    from mapnav_eval.score import success_zones
    from .episode import SETTLED_START_MAX_M
    more_than = success_zones(f"area_{data.area}")["outer_m"] + SETTLED_START_MAX_M
    problems, ds = [], []
    for r in rows:
        d = start_distance(r, data)
        ds.append(d)
        if not d > more_than:
            problems.append(f"{r['episode_id']}: its start lies {d:.3f} m from the goal's footprint, not more than "
                            f"{more_than} m")
        if abs(d - (r.get("start_rule") or {}).get("d_start_goal_footprint_m", math.inf)) > 0.002:
            problems.append(f"{r['episode_id']}: start_rule records another distance than the scorer's {d:.3f} m")
    return not problems, (f"every start more than {more_than} m from its goal's footprint (owner decision O26; the "
                          f"nearest {min(ds):.3f} m)" if not problems else "; ".join(problems[:6]))


def check_route_lengths(rows: Sequence[dict], data) -> Tuple[bool, str]:
    import numpy as np
    from scipy.sparse.csgraph import dijkstra
    from .truth import gstar_route_polyline
    g = data.gstar
    k, M = _matrix(g, lambda e: sum(math.dist(e["polyline"][i], e["polyline"][i + 1])
                                    for i in range(len(e["polyline"]) - 1)))
    worst, problems = 0.0, []
    for r in rows:
        rr = r["reference_route"]
        D = dijkstra(M, directed=True, indices=k[rr["start_node"]])
        best = min(D[k[t]] for t in r["goal"]["target_nodes"])
        # a start the free floor (O91) or the owner (O101) moved: its route from where it was drawn
        drawn = (r.get("free_floor") or r.get("start_shift") or {}).get("drawn_start")
        walked = gstar_route_polyline(r if not drawn else {**r, "start": {**r["start"], **drawn}}, g).length
        for got in (best, walked):
            worst = max(worst, abs(got - rr["gt_length_m"]))
        if not np.isfinite(best) or abs(best - rr["gt_length_m"]) > LENGTH_TOL_M \
                or abs(walked - rr["gt_length_m"]) > LENGTH_TOL_M:
            problems.append(f"{r['episode_id']}: its walk is {rr['gt_length_m']} m, scipy {best:.3f} m, the runner's "
                            f"G* route {walked:.3f} m")
    return not problems, (f"every walk's length again by scipy on the polylines and by the runner's G* route (worst "
                          f"{worst * 1000:.1f} mm)" if not problems else "; ".join(problems[:6]))


def check_bits(rows: Sequence[dict], data) -> Tuple[bool, str]:
    from .route_bits import bits_rule
    junctions = _rstar_junctions(data.spec, data.rstar) if data.scale == "outdoor" else None
    rule = None if data.scale == "outdoor" else bits_rule(data.scale, data.spec, data.gstar, data.rstar)
    problems = []
    for r in rows:
        if r["map_level"] != "L1":
            continue
        path = [r["reference_route"]["start_node"], *r["reference_route"]["gt_nodes"]]
        if r.get("free_floor"):                              # the walk on the free floor (O91)
            places, bits = _free_places(r, data, rule.rg["json"])
        elif data.scale == "outdoor":
            places = _outdoor_places(junctions, _walk_line(r, data.gstar))
            degree = {j: d for j, _, _, d in junctions}
            bits = sum(math.log2(degree[j] - 1) for j in places)
        else:
            places, bits = _indoor_places(rule.rg["json"], path)
        got = [p["place"] for p in r["iworld"]["decision_places"]]
        if round(bits, 3) != r["iworld"]["bits"] or places != got:
            problems.append(f"{r['ladder_episode']}: {places} {round(bits, 3)} bits, the row {got} {r['iworld']['bits']}")
    how = "the walk line against each R* junction's disc" if data.scale == "outdoor" else "the room graph's ways"
    if any(r.get("free_floor") for r in rows):
        how += " along each walk on the free floor, read again as G*'s nodes nearest it over the free floor"
    return not problems, (f"every episode's bits again by {how}" if not problems else "; ".join(problems[:6]))


def _walk_line(row: dict, gstar: dict):
    """The line an outdoor episode's bits are counted on: the runner's G* route from its start; from a shifted start
    (O101), its straight step to where it was drawn (its start node's point), then the G* route from there."""
    from .truth import Polyline, gstar_route_polyline
    drawn = (row.get("start_shift") or {}).get("drawn_start")
    if not drawn:
        return gstar_route_polyline(row, gstar)
    line = gstar_route_polyline({**row, "start": {**row["start"], **drawn}}, gstar)
    return Polyline([[row["start"]["x"], row["start"]["y"]], *line.pts.tolist()])


def _rstar_junctions(spec: dict, rstar: dict) -> List[Tuple[str, Tuple[float, float], float, int]]:
    """R*'s junctions of degree 3 or more, in R*'s node order, read from R* and the area spec again: [(id, position,
    footprint radius, degree)]. A node's degree counts every edge end at it (a loop's two); a junction's footprint is
    the widest of its roads (a road's width from the spec's roads by their R* chains, else the roads' median width),
    halved, plus the sidewalk band (``road_params.sidewalk_band_u`` u)."""
    ends = collections.Counter(n for e in rstar["edges"] for n in (e["u"], e["v"]))
    roads = spec.get("roads") or []
    widths = [r["width_m"] for r in roads if r.get("width_m")]
    median = statistics.median(widths) if widths else 0.0
    width: Dict[str, float] = {}
    for road in roads:
        for i in road.get("r_star_chain") or []:
            if 0 <= i < len(rstar["edges"]):
                width[rstar["edges"][i]["id"]] = road.get("width_m") or median
    u = float((spec.get("scale") or {}).get("unit_m") or 1.0)
    band = float((spec.get("road_params") or {}).get("sidewalk_band_u", 12.0)) * u
    out = []
    for n in rstar["nodes"]:
        if n["kind"] == "junction" and ends[n["id"]] >= 3:
            widest = max(width.get(e["id"], median) for e in rstar["edges"] if n["id"] in (e["u"], e["v"]))
            out.append((n["id"], (n["x"], n["y"]), widest / 2 + band, ends[n["id"]]))
    return out


def _outdoor_places(junctions, line_pl) -> List[str]:
    """The R* junctions (``_rstar_junctions``) whose footprint disc the walk line enters, in order (the line sampled
    every 5 cm; where discs overlap a point belongs to the junction it is deepest in), the goal's junction dropped
    when it holds the walk's end and is the last one entered."""
    import numpy as np
    if not junctions:
        return []
    ids = [j for j, _, _, _ in junctions]
    S = np.arange(0.0, line_pl.length + 1e-9, 0.05)
    P = np.c_[np.interp(S, line_pl.s, line_pl.pts[:, 0]), np.interp(S, line_pl.s, line_pl.pts[:, 1])]
    J = np.array([xy for _, xy, _, _ in junctions], float)
    R = np.array([foot for _, _, foot, _ in junctions], float)
    depth = np.hypot(P[:, None, 0] - J[None, :, 0], P[:, None, 1] - J[None, :, 1]) - R[None, :]
    depth[depth > 0] = np.inf                          # outside the disc
    k = np.argmin(depth, axis=1)                       # the first of the deepest, in R*'s node order
    inside = np.isfinite(depth[np.arange(len(P)), k])
    out: List[str] = []
    for j in (ids[i] for i, ok in zip(k, inside) if ok):
        if not out or out[-1] != j:
            out.append(j)
    end = line_pl.pts[-1]
    gj = [(float(np.hypot(*(end - np.asarray(xy, float)))) - foot, j) for j, xy, foot, _ in junctions
          if float(np.hypot(*(end - np.asarray(xy, float)))) <= foot]
    if gj and out and out[-1] == min(gj)[1]:
        out = out[:-1]
    return out


def _indoor_places(record: dict, path: Sequence[str]) -> Tuple[List[str], float]:
    """The places of the walk from the room graph's written record: each node's place from the places' member lists,
    each place's ways as the places its ways reach; the goal's own place not counted."""
    member = {}
    for p in record["nodes"]:
        for n in p["gstar_members"]:
            member[n] = p["id"]
    nb = collections.defaultdict(set)
    for w in record["edges"]:
        nb[w["u"]].add(w["v"])
        nb[w["v"]].add(w["u"])
    seq: List[str] = []
    for n in path:
        p = member.get(n)
        if p is not None and (not seq or seq[-1] != p):
            seq.append(p)
    goal_place = member.get(path[-1])
    counted = seq[:-1] if seq and seq[-1] == goal_place else seq
    return counted, sum(math.log2(max(len(nb[p]) - 1, 1)) for p in counted)


def check_cells(rows: Sequence[dict], data) -> Tuple[bool, str]:
    from scipy.sparse.csgraph import dijkstra
    from . import episode_draw as ed
    g, spec = data.gstar, data.spec
    k, M = _matrix(g, lambda e: e["length_m"])
    lo, hi = ed.LENGTH_CUTS_M[data.scale]
    u = float(spec["scale"]["unit_m"])
    fronts = [lm["front_node"] for lm in spec.get("landmarks") or [] if lm.get("top_k") and lm.get("front_node") in k]
    f = spec["frame"]
    x0, y0, side, m = float(f["x0"]), float(f["y0"]), float(f["extent_m"]), ed.EDGE_MARGIN_M[data.scale]
    problems = []
    for r in rows:
        if r["map_level"] != "L1":
            continue
        rr, L = r["reference_route"], r["reference_route"]["gt_length_m"]
        lc = "short" if L < lo else ("mid" if L <= hi else "long")
        D = dijkstra(M, directed=True, indices=k[rr["start_node"]])
        own = set(r["goal"]["front_nodes"]) if r["goal"]["goal_kind"] == "landmark" else set()
        sc = "landmark" if any(D[k[x]] <= ed.NEAR_LANDMARK_WALK_U * u + 1e-9 for x in fronts if x not in own) \
            else "general"
        if (lc, sc) != (r["cell"]["length_class"], r["cell"]["start_class"]) or lc != rr["route_class"]:
            problems.append(f"{r['ladder_episode']}: cell {lc}/{sc}, the row's {r['cell']['length_class']}/"
                            f"{r['cell']['start_class']}")
        walk = [tuple(p) for e_id in rr["gt_edges"] for p in next(e["polyline"] for e in g["edges"] if e["id"] == e_id)]
        if not all(x0 + m <= x <= x0 + side - m and y0 + m <= y <= y0 + side - m for x, y in walk):
            problems.append(f"{r['ladder_episode']}: its walk comes within {m} m of the area's edge")
        ref = [tuple(p) for p in rr["polyline"]]
        if not all(x0 + m <= x <= x0 + side - m and y0 + m <= y <= y0 + side - m for x, y in ref[:-1]):
            problems.append(f"{r['ladder_episode']}: its reference route comes within {m} m of the area's edge")
        if rr.get("leaves_frame") is not (not all(x0 <= x <= x0 + side and y0 <= y <= y0 + side for x, y in ref)):
            problems.append(f"{r['ladder_episode']}: reference_route.leaves_frame is not what its polyline does")
        s = r["start"]
        if s["hash"] != ed.start_hash(s["x"], s["y"], s["yaw_deg"]) or not 0 <= s["yaw_deg"] < 360:
            problems.append(f"{r['ladder_episode']}: its start's hash or yaw")
        node_xy = (round(g["nodes"][k[rr["start_node"]]]["x"], 3), round(g["nodes"][k[rr["start_node"]]]["y"], 3))
        if (s["x"], s["y"]) != node_xy and not r.get("free_floor") and not r.get("start_shift"):   # moved: their checks
            problems.append(f"{r['ladder_episode']}: its start is not its start node")
        if r["cell"]["fallback"] is not None and r["cell"]["requested"]["length_class"] != lc:
            problems.append(f"{r['ladder_episode']}: a fallback keeps its length class")
    l1 = [r for r in rows if r["map_level"] == "L1"]
    starts = [r["reference_route"]["start_node"] for r in l1]
    per_class = collections.Counter(r["cell"]["length_class"] for r in l1)
    if len(set(starts)) != len(l1) or any(per_class[c] != 2 for c in ed.LENGTH_CLASSES):
        problems.append(f"the spread: {len(set(starts))} distinct starts of {len(l1)}, per length class "
                        f"{dict(per_class)}")
    return not problems, ("every episode's cell, edge margin (its walk and its reference route), start hash and yaw "
                          "again; 6 starts of their own, 2 episodes per length class" if not problems
                          else "; ".join(problems[:6]))


def check_k_poses(rows: Sequence[dict], data) -> Tuple[bool, str]:
    import numpy as np
    from .gate import k_start_pose_map
    from . import episode_draw as ed
    problems, worst = [], 0.0
    for r in rows:
        w = data.warps[r["map_level"]]
        s = r["start"]
        xy = np.array([s["x"], s["y"]], float)
        fx, fy = w.world_to_frac(xy)
        back = np.asarray(w.frac_to_world(fx, fy), float)
        worst = max(worst, float(np.hypot(*(back - xy))))
        pose = r["settings"]["K"]["start_pose_map"]
        if not (0 <= fx <= 1 and 0 <= fy <= 1) or abs(pose["fx"] - fx) > 1e-6 or abs(pose["fy"] - fy) > 1e-6 \
                or pose != ed.k_start_pose(w, s["x"], s["y"], s["yaw_deg"]):
            problems.append(f"{r['episode_id']}: its setting-K pose is not its start through the level's warp")
        try:
            k_start_pose_map(r, {k: s[k] for k in ("x", "y", "yaw_deg")})
        except ValueError as exc:
            problems.append(f"{r['episode_id']}: {exc}")
    if worst > LENGTH_TOL_M:
        problems.append(f"a start's round trip through its warp misses by {worst:.4f} m")
    return not problems, (f"every start through every level's warp: inside the map, round trip within "
                          f"{worst * 1000:.2f} mm, read by the runner's setting-K reader" if not problems
                          else "; ".join(problems[:6]))


# ----- an indoor area's free floor (owner decision O91) ---------------------------------------------------------------
def _floor_problems(rows: Sequence[dict], data) -> List[str]:
    """Rows and a free floor that do not go together: rows placed on a free floor the manifest does not pin, or not
    placed on the pinned one."""
    placed = [r for r in rows if r.get("free_floor")]
    if data.floor is None:
        return ["rows lie on a free floor the area's manifest does not pin"] if placed else []
    out = []
    if len(placed) != len(rows):
        out.append(f"{len(rows) - len(placed)} rows are not placed on the area's free floor")
    if any(r["free_floor"].get("floor_sha256") != data.floor.sha256 for r in placed):
        out.append("rows were placed on another free floor than the pinned one")
    return out


def _zone_cells(floor, row, radius: float, rr, cc):
    """The cells (rows ``rr``, columns ``cc``) whose centres lie in the episode's headline zone (shapely's distance),
    with no wall between them and the goal where the row stores walls (``goal.walls``, the walls rule)."""
    import numpy as np
    import shapely
    zone, walls = _zone(row, radius)
    g = floor.grid
    x, y = g.x0 + (cc + 0.5) * g.cell_m, g.y0 + (rr + 0.5) * g.cell_m
    k = np.nonzero(shapely.distance(zone, shapely.points(x, y)) <= radius)[0]
    return k if walls is None else k[walls.sides(x[k], y[k], zone) == 1]


def _floor_graph(floor, margin: float):
    """(the free floor's cells whose centres lie at least ``margin`` inside the frame, their index grid, the matrix of
    their steps, their rows, their columns): ``_cell_graph`` over the floor's heights, not the generator's graph."""
    import numpy as np
    from .free_floor import NO_FLOOR
    g = floor.grid
    centre = (np.arange(g.n) + 0.5) * g.cell_m
    inside_x = (g.x0 + centre >= g.x0 + margin) & (g.x0 + centre <= g.x0 + g.side_m - margin)
    inside_y = (g.y0 + centre >= g.y0 + margin) & (g.y0 + centre <= g.y0 + g.side_m - margin)
    mask = (floor.floor_k != NO_FLOOR) & inside_y[:, None] & inside_x[None, :]
    return (mask, *_cell_graph(floor.floor_k, mask, floor.step_k, g.cell_m))


def _cell_graph(heights, mask, step_k: int, cell_m: float):
    """(the cells' index grid, the CSR matrix of 8-neighbour steps between ``mask``'s cells whose ``heights`` differ by
    no more than ``step_k``, weighted by their centres' distance, their rows, their columns)."""
    import numpy as np
    from scipy.sparse import coo_matrix
    rows, cols = np.nonzero(mask)
    idx = np.full(mask.shape, -1, np.int64)
    idx[rows, cols] = np.arange(len(rows))
    h = heights.astype(np.int64)
    I, J, V = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (-1, 1)):
        r2, c2 = rows + dr, cols + dc
        inside = (r2 >= 0) & (r2 < mask.shape[0]) & (c2 >= 0) & (c2 < mask.shape[1])
        a = np.nonzero(inside)[0]
        b = idx[r2[inside], c2[inside]]
        good = (b >= 0) & (np.abs(h[rows[a], cols[a]] - h[r2[inside], c2[inside]]) <= step_k)
        I += [a[good], b[good]]
        J += [b[good], a[good]]
        V += [np.full(2 * int(good.sum()), cell_m * math.hypot(dr, dc))]
    return idx, coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))),
                           shape=(len(rows), len(rows))).tocsr(), rows, cols


def _walk_source(floor, widx, wr, wc, row: dict, drawn, gstar: dict) -> int:
    """Where the start rule's walk sets out (``free_floor.START_RULE``; -1: nowhere): the drawn start's cell where the
    point walks it; else the nearest cell it walks within the body's radius and a cell of the drawn start (the
    floor's record's radius, its grid's cell); else the first such cell along the episode's walk on G* from its drawn
    start (the runner's ``gstar_route_polyline``), at its points every 5 cm, each segment's k / n of the way."""
    import numpy as np
    from . import episode_draw as ed
    from .free_floor import DIST_DECIMALS
    from .truth import gstar_route_polyline
    c = floor.cell_of(*drawn)
    if c is not None and widx[c[1], c[0]] >= 0:
        return int(widx[c[1], c[0]])
    g = floor.grid
    d = np.round(np.hypot(g.x0 + (wc + 0.5) * g.cell_m - drawn[0], g.y0 + (wr + 0.5) * g.cell_m - drawn[1]),
                 DIST_DECIMALS)
    near = np.nonzero(d <= float(floor.record["point"]["radius_m"]) + g.cell_m + 1e-9)[0]
    if len(near):
        return int(near[np.lexsort((wc[near], wr[near], d[near]))[0]])
    pl = gstar_route_polyline({**row, "start": {**row["start"], "x": drawn[0], "y": drawn[1]}}, gstar).pts.tolist()
    pts = [tuple(pl[0])]
    for a, b in zip(pl[:-1], pl[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / ed.REF_STEP_M)))
        pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    for p in pts:
        c = floor.cell_of(*p)
        if c is not None and widx[c[1], c[0]] >= 0:
            return int(widx[c[1], c[0]])
    return -1


def check_free_starts(rows: Sequence[dict], data) -> Tuple[bool, str]:
    import numpy as np
    from scipy.sparse.csgraph import connected_components, dijkstra
    from mapnav_eval.score import d_goal, success_zones
    from . import episode_draw as ed
    from .episode import SETTLED_START_MAX_M
    from .free_floor import DIST_DECIMALS, NO_FLOOR, START, stance_now
    problems = _floor_problems(rows, data)
    if problems:
        return False, "; ".join(problems[:6])
    floor = data.floor
    stance = floor.record.get("stance_rule")
    if stance != stance_now(floor.record["grid"]):
        problems.append("its start cells were made under another stance rule than this checkout's spawn and point "
                        f"give (made again on purpose: free_floor set to null, ./mapnav area floor {data.area} --pin)")
    zones = success_zones(f"area_{data.area}")
    radius, more_than = zones["headline_m"], zones["outer_m"] + SETTLED_START_MAX_M
    margin = ed.EDGE_MARGIN_M[data.scale]
    _, idx, M, rr, cc = _floor_graph(floor, margin)
    _, part = connected_components(M, directed=False)
    g = floor.grid
    xs, ys = g.x0 + (cc + 0.5) * g.cell_m, g.y0 + (rr + 0.5) * g.cell_m
    widx, W, wr, wc = _cell_graph(floor.walk_k, floor.walk_k != NO_FLOOR, floor.step_k, g.cell_m)
    pos = {n["id"]: (round(n["x"], 3), round(n["y"], 3)) for n in data.gstar["nodes"]}
    l1 = sorted((r for r in rows if r["map_level"] == "L1"), key=lambda r: r["slot"])
    moved, taken = [], set()
    for r in l1:
        s, ff, members = r["start"], r["free_floor"], _members(r)
        drawn = pos[r["reference_route"]["start_node"]]
        if (ff["drawn_start"]["x"], ff["drawn_start"]["y"]) != drawn:
            problems.append(f"{r['ladder_episode']}: its drawn start is not its start node")
        if floor.code_at(s["x"], s["y"]) != START:
            problems.append(f"{r['ladder_episode']}: its start is not in a start cell of the free floor")
        reach = set(part[_zone_cells(floor, r, radius, rr, cc)].tolist())       # the parts that reach the zone
        c = floor.cell_of(*drawn)
        t = -1 if c is None else int(idx[c[1], c[0]])
        want = None
        if t >= 0 and floor.start[c[1], c[0]] == START and part[t] in reach and d_goal(members, drawn) > more_than \
                and drawn not in taken:
            want = drawn
        else:                                           # the point's walk over what it walks, from where drawn
            w = _walk_source(floor, widx, wr, wc, r, drawn, data.gstar)
            D = dijkstra(W, directed=False, indices=w) if w >= 0 else np.full(len(wr), np.inf)
            at = widx[rr, cc]
            walk = np.round(np.where(at >= 0, D[np.maximum(at, 0)], np.inf), DIST_DECIMALS)
            for t in np.lexsort((cc, rr, walk)):
                if not np.isfinite(walk[t]):
                    break
                if floor.start[rr[t], cc[t]] == START and part[t] in reach:
                    x, y = round(float(xs[t]), 3), round(float(ys[t]), 3)
                    if (x, y) not in taken and d_goal(members, (x, y)) > more_than:
                        want = (x, y)
                        break
        if want != (s["x"], s["y"]):
            problems.append(f"{r['ladder_episode']}: the start rule (O91) gives another start than the row's")
        elif abs(math.dist(want, drawn) - ff["start_moved_m"]) > 0.0015:
            problems.append(f"{r['ladder_episode']}: start_moved_m is not how far its start moved")
        taken.add((s["x"], s["y"]))
        moved.append(ff["start_moved_m"])
    if len({(r["start"]["x"], r["start"]["y"]) for r in l1}) != len(l1):
        problems.append("two episodes start at one point")
    return not problems, (f"every start in a start cell of the free floor (the spawn rule chooses its floor there, and "
                          f"the point placed there passes the spawn's stance check: nothing within its reach lifts it "
                          f"more than {stance['lift_max_m']:.3f} m or meets its body, by this checkout's spawn and "
                          f"point); the start rule (O91) again by the free floor's parts: "
                          f"{sum(1 for v in moved if v > 0)} of {len(l1)} moved, the farthest "
                          f"{max(moved, default=0.0):.3f} m" if not problems else "; ".join(problems[:6]))


def check_free_lengths(rows: Sequence[dict], data) -> Tuple[bool, str]:
    import numpy as np
    from scipy.sparse.csgraph import dijkstra
    from mapnav_eval.score import d_goal, success_zones
    from . import episode_draw as ed
    problems = _floor_problems(rows, data)
    if problems:
        return False, "; ".join(problems[:6])
    floor = data.floor
    radius = success_zones(f"area_{data.area}")["headline_m"]
    margin = ed.EDGE_MARGIN_M[data.scale]
    mask, idx, M, rr, cc = _floor_graph(floor, margin)
    half = floor.grid.cell_m / 2.0
    longest = 0.0
    for r in rows:
        if r["map_level"] != "L1":
            continue
        s, pl = (r["start"]["x"], r["start"]["y"]), [tuple(p) for p in r["reference_route"]["polyline"]]
        if math.dist(pl[0], s) > 1e-4:
            problems.append(f"{r['ladder_episode']}: its reference route does not start at its start")
        k_last, off = None, False
        for a, b in zip(pl[:-1], pl[1:]):              # its points every half cell (the generator's: line_ok), each
            n = max(1, int(math.ceil(math.dist(a, b) / half)))       # on the walk's cells, within a step of the last
            for j in range(0 if k_last is None else 1, n + 1):
                c = floor.cell_of(a[0] + (b[0] - a[0]) * (j / n), a[1] + (b[1] - a[1]) * (j / n))
                k = None if c is None or not mask[c[1], c[0]] else int(floor.floor_k[c[1], c[0]])
                if k is None or (k_last is not None and abs(k - k_last) > floor.step_k):
                    off = True
                    break
                k_last = k
            if off:
                break
        if off:
            problems.append(f"{r['ladder_episode']}: its reference route leaves the free floor")
        c = floor.cell_of(*s)
        t = -1 if c is None else int(idx[c[1], c[0]])
        zone = _zone_cells(floor, r, radius, rr, cc)
        if t < 0 or not len(zone):
            problems.append(f"{r['ladder_episode']}: its start or its zone is off the free floor")
            continue
        D = dijkstra(M, directed=False, indices=t)
        walk = float(np.min(D[zone])) + math.dist(s, floor.centre(int(cc[t]), int(rr[t])))
        straight = d_goal(_members(r), s) - radius
        L = r["ref_length_m"]
        if not straight - LENGTH_TOL_M <= L <= walk + LENGTH_TOL_M:
            problems.append(f"{r['ladder_episode']}: its frozen length {L} m is not between the straight line into the "
                            f"zone ({straight:.3f} m) and the free floor's 8-neighbour walk ({walk:.3f} m)")
        longest = max(longest, L)
    return not problems, ("every reference route on the free floor (each point every half cell on its cells inside the "
                          "edge margin, within the point's step of the last), from its start; every frozen length "
                          "between the straight line into the zone and the free floor's 8-neighbour walk (scipy's "
                          f"Dijkstra from the start); the longest {longest:.3f} m" if not problems
                          else "; ".join(problems[:6]))


def _free_places(row: dict, data, record: dict) -> Tuple[List[str], float]:
    """The places of a walk on the free floor again (``free_floor.BITS_RULE``) and its bits: its points every 5 cm,
    each read as the G* node nearest it over the free floor (``_nearest_nodes``), the places and their ways from the
    room graph's written record."""
    from . import episode_draw as ed
    floor = data.floor
    near = _nearest_nodes(data)
    pl = [tuple(p) for p in row["reference_route"]["polyline"]]
    pts = [pl[0]]
    for a, b in zip(pl[:-1], pl[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / ed.REF_STEP_M)))
        pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    nodes: List[str] = []
    for p in pts:
        c = floor.cell_of(*p)
        k = -1 if c is None else int(near[c[1], c[0]])
        if k >= 0 and (not nodes or nodes[-1] != data.gstar["nodes"][k]["id"]):
            nodes.append(data.gstar["nodes"][k]["id"])
    member = {n: p["id"] for p in record["nodes"] for n in p["gstar_members"]}
    nb = collections.defaultdict(set)
    for w in record["edges"]:
        nb[w["u"]].add(w["v"])
        nb[w["v"]].add(w["u"])
    seq: List[str] = []
    for n in nodes:
        p = member.get(n)
        if p is not None and (not seq or seq[-1] != p):
            seq.append(p)
    if seq and seq[-1] == member.get(row["ref_front_node"]):
        seq = seq[:-1]
    if nodes != row["iworld"].get("walk_read_as"):
        seq = seq + ["(the row reads its walk as other G* nodes)"]
    return seq, sum(math.log2(max(len(nb[p]) - 1, 1)) for p in seq if p in nb)


_NEAR: Dict[tuple, object] = {}


def _nearest_nodes(data):
    """Each frame cell's G* node nearest it over the free floor (its index in G*, -1 off the free floor): each
    node from the cell whose centre is nearest it (a tie: the lower row, then column), scipy's Dijkstra from there one
    node at a time, its distance from the node added, to the micrometre; a tie: the first node in G*."""
    import numpy as np
    from scipy.sparse.csgraph import dijkstra
    from .free_floor import DIST_DECIMALS
    floor = data.floor
    key = (floor.sha256, tuple((n["id"], n["x"], n["y"]) for n in data.gstar["nodes"]))
    if key not in _NEAR:
        _, _, M, rr, cc = _floor_graph(floor, 0.0)
        g = floor.grid
        xs, ys = g.x0 + (cc + 0.5) * g.cell_m, g.y0 + (rr + 0.5) * g.cell_m
        best_d, best = np.full(len(rr), np.inf), np.full(len(rr), -1)
        for k, nd in enumerate(data.gstar["nodes"]):
            d0 = np.hypot(xs - nd["x"], ys - nd["y"])
            tie = np.nonzero(d0 == d0.min())[0]                    # the nearest; a tie: the lower row, then column
            t = int(tie[np.lexsort((cc[tie], rr[tie]))[0]])
            d = np.round(dijkstra(M, directed=False, indices=t) + d0[t], DIST_DECIMALS)
            better = d < best_d
            best_d[better], best[better] = d[better], k
        near = np.full(floor.floor_k.shape, -1)
        near[rr, cc] = best
        _NEAR.clear()
        _NEAR[key] = near
    return _NEAR[key]


# ----- the owner's start shifts (owner decision O101) -----------------------------------------------------------------
def check_start_shifts(rows: Sequence[dict], data) -> Tuple[bool, str]:
    """Every episode whose slot the area's pinned slot fixes shift (O101) starts at its start node's point (to the
    millimetre) moved by exactly the pinned offset, and its rows say so (where it was drawn, how far it moved, the
    decision); its reference route starts there and steps straight to its start node; no other row is shifted. The
    detail names slots and metres only (a test area's, O24)."""
    from . import episode_draw as ed
    fixes = ((getattr(data, "slot_fixes", None) or {}).get("fixes")) or []
    shifts = {f["slot"]: f for f in fixes if isinstance(f, dict) and f.get(ed.SLOT_FIX_SHIFT)}
    pos = {n["id"]: (n["x"], n["y"]) for n in data.gstar["nodes"]}
    problems, moved = [], {}
    for r in rows:
        f, block = shifts.get(r.get("slot")), r.get("start_shift")
        if f is None:
            if block is not None:
                problems.append(f"{r['episode_id']}: its start is shifted, and no pinned slot fix shifts it")
            continue
        if block is None:
            problems.append(f"{r['episode_id']}: its slot's pinned start shift is not applied")
            continue
        node, s, shift = r["start"]["node"], (r["start"]["x"], r["start"]["y"]), f[ed.SLOT_FIX_SHIFT]
        drawn = (round(pos[node][0], 3), round(pos[node][1], 3))
        if node != f["start"] or block.get("decision") != f["decision"]:
            problems.append(f"{r['episode_id']}: its start node or its decision is not its slot fix's")
        if block.get("drawn_start") != {"x": drawn[0], "y": drawn[1]}:
            problems.append(f"{r['episode_id']}: its drawn start is not its start node's point")
        if s != (round(drawn[0] + shift["dx_m"], 3), round(drawn[1] + shift["dy_m"], 3)):
            problems.append(f"{r['episode_id']}: its start is not its start node's point moved by the pinned shift")
        if not abs(math.dist(s, drawn) - block.get("start_moved_m", math.inf)) <= 0.0015:
            problems.append(f"{r['episode_id']}: start_moved_m is not how far its start moved")
        pl = r["reference_route"]["polyline"]
        if len(pl) < 2 or math.dist(pl[0], s) > 1e-4 or math.dist(pl[1], pos[node]) > 1e-4:
            problems.append(f"{r['episode_id']}: its reference route does not start at its start with the straight "
                            "step to its start node")
        moved[r["slot"]] = block.get("start_moved_m")
    return not problems, ("each shifted start (O101) its start node's point moved by its pinned shift, as its rows "
                          "record, its walk measured from there: " + ", ".join(
                              f"slot {s} {m:.3f} m" for s, m in sorted(moved.items())) + "; no other start shifted"
                          if not problems else "; ".join(problems[:6]))


CHECKS = (("rows", lambda rows, data, gt_dir: check_rows(rows, data)),
          ("frozen lengths", lambda rows, data, gt_dir: check_lengths(rows, data)),
          ("the scorer's reads", lambda rows, data, gt_dir: check_scorer_reads(rows, data, gt_dir)),
          ("start rule", lambda rows, data, gt_dir: check_start_rule(rows, data)),
          ("route lengths", lambda rows, data, gt_dir: check_route_lengths(rows, data)),
          ("bits", lambda rows, data, gt_dir: check_bits(rows, data)),
          ("cells", lambda rows, data, gt_dir: check_cells(rows, data)),
          ("setting-K poses", lambda rows, data, gt_dir: check_k_poses(rows, data)))
FREE_CHECKS = (("starts on the free floor", lambda rows, data, gt_dir: check_free_starts(rows, data)),
               ("frozen lengths on the free floor", lambda rows, data, gt_dir: check_free_lengths(rows, data)))
SHIFT_CHECKS = (("start shifts", lambda rows, data, gt_dir: check_start_shifts(rows, data)),)
GIVEN_CHECK = "given trips"
# the checks that read one row at a time, which the given trips' rows take too (the spread of the cells and the free
# floor's start order are the area's six's)
GIVEN_ROW_CHECKS = ("frozen lengths", "the scorer's reads", "start rule", "route lengths", "bits", "setting-K poses",
                    "frozen lengths on the free floor")


def run_all(rows: Sequence[dict], data, gt_dir, only: Sequence[str] = ()) -> List[Tuple[str, bool, str]]:
    """Every check above (``only``: just these): [(check, ok, detail)] (``gt_dir``: the area's G* folder, as the scorer
    is given it); an area that pins a free floor, or whose rows lie on one, also the free floor's (``FREE_CHECKS``,
    O91); an area whose pinned slot fixes shift a start, or whose rows hold a shifted start, also the start shifts'
    (``SHIFT_CHECKS``, O101). A check that raises is its own failure, and the rest still run."""
    out = []
    floor = getattr(data, "floor", None) is not None or any(r.get("free_floor") for r in rows)
    shifted = any(isinstance(f, dict) and f.get("start_shift")
                  for f in ((getattr(data, "slot_fixes", None) or {}).get("fixes") or [])) \
        or any(r.get("start_shift") for r in rows)
    given_slots = {t["slot"] for t in ((getattr(data, "given", None) or {}).get("trips") or [])}
    given = [r for r in rows if r.get("slot") in given_slots]
    rows = [r for r in rows if r.get("slot") not in given_slots]        # the area's own six
    checks = CHECKS + (FREE_CHECKS if floor else ()) + (SHIFT_CHECKS if shifted else ())
    runs = [(name, fn, rows) for name, fn in checks]
    if given_slots:
        runs.append((GIVEN_CHECK, lambda rows, data, gt_dir: check_given(rows, data), given))
        runs += [(f"{name} ({GIVEN_CHECK})", fn, given) for name, fn in checks if name in GIVEN_ROW_CHECKS]
    for name, fn, these in runs:
        if only and name not in only:
            continue
        try:
            ok, detail = fn(these, data, gt_dir)
        except Exception as exc:  # noqa: BLE001 - a check that raises is its own failure, and the rest still run
            ok, detail = False, f"the check raised {type(exc).__name__}: {exc}"
        out.append((name, ok, detail))
    return out


NO_REQUEST_FILE = ("no request file yet: each goal's sentence is drafted by a model, checked by code and a blind "
                   "second reader, and approved by the owner (owner decision O27)")


def requests_status(rows: Sequence[dict], data, names) -> Tuple[str, str]:
    """(PASS | FAIL | PENDING, detail) of the area's request sentences (owner decisions O27, O50), checked against the
    area's ``names`` (``area_requests.Names``)."""
    from . import area_requests
    from .areas import FAIL, PASS, PENDING, goal_ids
    by_goal: Dict[str, set] = collections.defaultdict(set)
    for r in rows:
        by_goal[r["goal"]["destination_id"]].add(r["public"]["request"])
    split = [g for g, s in by_goal.items() if len(s) > 1]
    if split:
        return FAIL, f"goals {split} have more than one request sentence"
    if data.requests is None:
        if any(None not in s for s in by_goal.values()):
            return FAIL, "rows hold sentences the manifest pins no request file for"
        return PENDING, NO_REQUEST_FILE
    problems = area_requests.check_file(data.requests, goal_ids(rows), names, data.area)
    if problems:
        return FAIL, "; ".join(problems[:6])
    for g, s in by_goal.items():
        want, _ = area_requests.request_of(data.requests, g)
        if s != {want}:
            return FAIL, f"goal {g}: its rows' sentence is not the request file's"
    held = data.requests.get("sentences") or {}
    waiting = sorted(g for g in by_goal if g not in held)          # a file may cover only some of the goals
    if not area_requests.approved(data.requests):
        return PENDING, (f"{len(by_goal) - len(waiting)} sentences pass the code check; they wait for the owner's "
                         f"approval (O27)" + (f"; goals {waiting} have none yet" if waiting else ""))
    if waiting:
        return PENDING, (f"{len(by_goal) - len(waiting)} sentences pass the code check, approved "
                         f"({data.requests['approved']['decision']}); goals {waiting} have none yet: their episodes "
                         "are refused at run time")
    return PASS, f"{len(by_goal)} sentences pass the code check, approved ({data.requests['approved']['decision']})"
