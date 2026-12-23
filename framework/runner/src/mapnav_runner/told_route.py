"""The told route of a labelled oracle row whose channels hold ``route`` (mip_nav's ``oracle-start-route``, owner decision
O105): the route the ideal navigator takes on the level's map, told as the
places of the level's shared reading in order. EVALUATION SIDE: it reads the episode row, the level's drawn graph
(truth) and the level's pinned parse (the shared reading, ``areas.level_files``), and gives the relay a text
(``oracle_rows.relay``: the ``route`` channel, ``mapnav_eval.sim.oracle.OracleChannel.route``).

- The route (``drawn_route``): the shortest route on the level's drawn graph, its edges weighed by their drawn
  polylines' lengths in map pixels, from the drawn node nearest the start as setting K is told it (``start``: the told
  pose of the row's start, ``gate.k_start_pose_map`` with the level's drawing, W1b; without it the row's pinned
  ``settings.K.start_pose_map``) to the nearest drawn node that holds one of the goal's target G* nodes
  (``goal.target_nodes``; a drawn node holds its ``gstar_node`` and its ``branch_set``). It is the map's own route of
  the offline tasks (Plan's "Map route" row: ``mapnav_tasks.baselines.shortest_drawn_nodes``, the same nearest-node
  rule, the same search and the same ties), so a route told here is the one Plan scores as the map's.
- Its points (``route_points``): every drawn node of the route, in order, none left out. Each is matched one to one
  to a node of the reading within ``TAU_FRAC`` of the map's long edge, the least total distance (the Hungarian match
  Read uses, ``mapnav_tasks.score.node_match``): a matched point is told as the reading's node, a point the reading
  holds no node at as its place on the map.
- The text (``place_text``): a reading node as ``<id> (<label>)`` (the ids the model reads in the topological map of
  its map), a place on the map as ``a point <x>% across and <y>% down the map`` (percent of the map's width from its
  left edge and of its height from its top edge, worded as setting K's start is: ``start_pose_words``), joined by
  "; " in route order. The words around the text are the harness's.

A told route is pinned: the owner approves each text (O27) and its sha256 is listed in ``APPROVED``
(``data/oracle_texts/told_routes.json``); a text that is not listed, or differs from its pin, is refused before the run
(``approved_problem``), so a model reads only words the owner approved.

A told route holds nothing its level's map does not draw (``level_problem``, the owner's check before batch A, 26 Nov
2026): checked from the level's own files apart from the way the route was worked out, when it is worked out
(``told_route_of``, before any run folder) and again by the relay as the run starts (``oracle_rows.relay``), so no
point or edge of the world graph, or of another level, is ever told."""
from __future__ import annotations

import hashlib
import heapq
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

TAU_FRAC = 0.02                 # Read's tau: 2% of the map picture's long edge (mapnav_tasks.score.TAU_FRAC)
SEPARATOR = "; "
RULE = ("the shortest route on the level's drawn graph (drawn polyline lengths) from the drawn node nearest the "
        "row's setting-K start to the nearest drawn node holding a goal target G* node; each drawn node matched one "
        "to one to a node of the level's shared reading within 2% of the map's long edge (Hungarian, least total "
        "distance); every drawn node told in order, a matched one as '<id> (<label>)', any other as 'a point <x>% "
        "across and <y>% down the map' (start_pose_words' percent), joined by '; '")


class ToldRouteError(ValueError):
    """The level cannot give a told route (no drawn graph or parse, no setting-K start, no route to the goal)."""


def _length(line) -> float:
    return float(sum(math.dist(line[i - 1], line[i]) for i in range(1, len(line))))


def _graph(drawn: Mapping) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, list]]:
    """(drawn node -> its map point, adjacency {node: [(edge, other, length)]}) in the file's order, both ends."""
    nodes = {n["id"]: (float(n["uv"][0]), float(n["uv"][1])) for n in drawn["nodes"]}
    adj: Dict[str, list] = {n: [] for n in nodes}
    for e in drawn["edges"]:
        length = _length([(float(x), float(y)) for x, y in e["polyline_px"]])
        adj[e["u"]].append((e["id"], e["v"], length))
        if e["v"] != e["u"]:
            adj[e["v"]].append((e["id"], e["u"], length))
    return nodes, adj


def _nearest(nodes: Mapping[str, Tuple[float, float]], xy: Tuple[float, float]) -> str:
    return min(nodes, key=lambda n: (math.dist(nodes[n], xy), n))


def goal_drawn_nodes(drawn: Mapping, target_nodes: Sequence[str]) -> List[str]:
    """The drawn nodes that hold one of the goal's target G* nodes (its ``gstar_node`` or its branch set), file order."""
    targets = set(target_nodes)
    return [n["id"] for n in drawn["nodes"]
            if targets & {n["gstar_node"], *(n.get("branch_set") or [])}]


def drawn_route(drawn: Mapping, start_xy: Tuple[float, float], goals: Sequence[str]) -> List[str]:
    """The drawn nodes of the shortest route from the drawn node nearest ``start_xy`` (map pixels) to its nearest goal
    node, in order (Dijkstra; a node's distance improves only by more than 1e-12, as Plan's search does)."""
    nodes, adj = _graph(drawn)
    if not nodes or not goals:
        raise ToldRouteError("the level's drawn graph has no node, or the goal holds no drawn node")
    source = _nearest(nodes, start_xy)
    dist, prev, heap, goal_set = {source: 0.0}, {}, [(0.0, source)], set(goals)
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist.get(a, math.inf):
            continue
        if a in goal_set:
            path = [a]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return path[::-1]
        for _eid, b, length in adj[a]:
            nd = d + length
            if nd < dist.get(b, math.inf) - 1e-12:
                dist[b], prev[b] = nd, a
                heapq.heappush(heap, (nd, b))
    raise ToldRouteError(f"no route on the drawn graph from {source} to the goal's drawn nodes {list(goals)}")


def node_match(drawn: Mapping, topology: Mapping, size: Tuple[float, float]) -> Dict[str, str]:
    """{drawn node: reading node}: one to one within ``TAU_FRAC`` of the long edge, the least total distance."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    width, height = float(size[0]), float(size[1])
    tau = TAU_FRAC * max(width, height)
    dn = [n["id"] for n in drawn["nodes"]]
    rn = [n["id"] for n in topology["nodes"]]
    if not dn or not rn:
        return {}
    a = np.asarray([n["uv"] for n in drawn["nodes"]], float).reshape(-1, 2)
    b = np.asarray([[float(n["fx"]) * width, float(n["fy"]) * height] for n in topology["nodes"]], float)
    D = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    rows, cols = linear_sum_assignment(np.where(D <= tau, D, tau * 10 + 1.0))
    return {dn[int(i)]: rn[int(j)] for i, j in zip(rows, cols) if D[i, j] <= tau}


def route_points(route: Sequence[str], match: Mapping[str, str], topology: Mapping, drawn: Mapping,
                 size: Tuple[float, float]) -> List[dict]:
    """Every drawn node of the route in order, each {drawn, fx, fy (its map fractions), id, label (the reading's node
    matched to it, both None when the reading holds no node there)}."""
    by_id = {n["id"]: n for n in topology["nodes"]}
    uv = {n["id"]: (float(n["uv"][0]), float(n["uv"][1])) for n in drawn["nodes"]}
    points = []
    for d in route:
        r = match.get(d)
        label = by_id[r].get("label") if r is not None else None
        points.append({"drawn": d, "fx": uv[d][0] / float(size[0]), "fy": uv[d][1] / float(size[1]), "id": r,
                       "label": label.strip() if isinstance(label, str) and label.strip() else None})
    return points


def percent_words(fraction: float) -> str:
    """A fraction of the map's width or height in percent, as setting K's start sentence words it (one decimal, no
    trailing zero, never "-0": mapnav_agent.prompt_text.start_pose_words). The runner keeps this copy because it takes
    no word helper of the agent core (MAINTAINING.md §2); test_told_route.py holds the two equal."""
    return f"{round(100 * float(fraction), 1) + 0.0:g}"


def point_words(point: Mapping) -> str:
    """One route point as the told text words it: the reading's node, else its place on the map."""
    if point.get("id") is not None:
        return f"{point['id']} ({point['label']})" if point.get("label") else str(point["id"])
    return f"a point {percent_words(point['fx'])}% across and {percent_words(point['fy'])}% down the map"


def place_text(points: Sequence[Mapping]) -> str:
    return SEPARATOR.join(point_words(p) for p in points)


def _start(row: Mapping, start: Optional[Mapping]) -> Optional[Mapping]:
    """The start a route is told from: ``start`` (the told start pose, {fx, fy, ...}), else the row's pinned one."""
    return start if start is not None else ((row.get("settings") or {}).get("K") or {}).get("start_pose_map")


def told_route(row: Mapping, drawn: Mapping, topology: Mapping, size: Tuple[float, float],
               start: Optional[Mapping] = None) -> dict:
    """The told route of an episode row on a level: {text, sha256, points, named, by_position, drawn_route, rule}."""
    k = _start(row, start)
    if not k:
        raise ToldRouteError(f"{row.get('episode_id')}: the row tells setting K no start pose on the map")
    start = (float(k["fx"]) * float(size[0]), float(k["fy"]) * float(size[1]))
    route = drawn_route(drawn, start, goal_drawn_nodes(drawn, row["goal"]["target_nodes"]))
    points = route_points(route, node_match(drawn, topology, size), topology, drawn, size)
    text = place_text(points)
    named = sum(1 for p in points if p["id"] is not None)
    return {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "points": points,
            "named": named, "by_position": len(points) - named, "drawn_route": list(route), "rule": RULE}


def told_route_of(row: Mapping, level_files: Mapping, start: Optional[Mapping] = None) -> dict:
    """``told_route`` from the level's files (``truth.level_files``: its drawn graph, its parse and its map's size),
    refused unless it is the level's own (``level_files_problem``)."""
    drawn, topology, size = _level(level_files)
    route = told_route(row, drawn, topology, size, start)
    problem = level_files_problem(route, row, level_files, start)
    if problem:
        raise ToldRouteError(problem)
    return route


def _level(level_files: Mapping) -> Tuple[dict, dict, Tuple[int, int]]:
    from PIL import Image
    if not level_files.get("drawn_graph") or not level_files.get("parse"):
        raise ToldRouteError("the level has no drawn graph or no parse, so no route can be told on it")
    drawn = json.loads(Path(level_files["drawn_graph"]).read_text())
    topology = json.loads(Path(level_files["parse"]).read_text())
    with Image.open(level_files["map"]) as image:
        size = image.size
    return drawn, topology, size


# The told route on its own level (the owner's check before batch A): nothing the level's map does not draw.
OFF_LEVEL = "TOLD-ROUTE-OFF-LEVEL"
POINT_TOL = 1e-9                # a point's map fractions against its drawn node's
LENGTH_TOL = 1e-9               # the route's drawn length against the level's shortest, relative


def _shortest(adj: Mapping[str, list], source: str, goals: Sequence[str]) -> float:
    dist, heap, goal_set = {source: 0.0}, [(0.0, source)], set(goals)
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist.get(a, math.inf):
            continue
        if a in goal_set:
            return d
        for _eid, b, length in adj[a]:
            if d + length < dist.get(b, math.inf) - 1e-12:
                dist[b] = d + length
                heapq.heappush(heap, (d + length, b))
    return math.inf


def level_problem(route: Mapping, row: Mapping, drawn: Mapping, topology: Mapping,
                  size: Tuple[float, float], start: Optional[Mapping] = None) -> Optional[str]:
    """Why a told route is not this level's own (None: it is), from this level's drawn graph, reading and map size
    alone, apart from the way ``told_route`` worked it out:
    1. its points are its drawn route's nodes in order, each a node of this level's drawn graph, told at that node's
       place on this level's map;
    2. each two consecutive points are joined by an edge of this level's drawn graph;
    3. it runs from the drawn node nearest setting K's start to a drawn node holding a goal target, along a route no
       longer than this level's shortest (the ideal navigator's route on this map, never the world's);
    4. a point told by a reading node is told by a node of this level's reading within ``TAU_FRAC`` of the long edge
       of its drawn node, with that node's label, no node twice;
    5. its text is its points' words and nothing else, and its sha256 is that text's."""
    def off(why: str) -> str:
        return f"{OFF_LEVEL}: {row.get('episode_id')}'s told route {why}"
    nodes, adj = _graph(drawn)
    width, height = float(size[0]), float(size[1])
    points, path = list(route.get("points") or []), list(route.get("drawn_route") or [])
    if not path or [p.get("drawn") for p in points] != path:
        return off("has no drawn route, or its points are not its drawn route's nodes in order")
    for p in points:                                                    # 1
        d = p["drawn"]
        if d not in nodes:
            return off(f"tells {d}, which is not a node of this level's drawn graph")
        if abs(float(p["fx"]) - nodes[d][0] / width) > POINT_TOL or abs(float(p["fy"]) - nodes[d][1] / height) > POINT_TOL:
            return off(f"tells {d} at ({p['fx']}, {p['fy']}), not at its place on this level's map")
    length = 0.0
    for a, b in zip(path, path[1:]):                                    # 2
        joins = [ln for _eid, other, ln in adj[a] if other == b]
        if not joins:
            return off(f"joins {a} and {b}, which no edge of this level's drawn graph joins")
        length += min(joins)
    k = _start(row, start) or {}
    if not k:
        return off("has no setting-K start to run from")
    source = _nearest(nodes, (float(k["fx"]) * width, float(k["fy"]) * height))
    goals = goal_drawn_nodes(drawn, (row.get("goal") or {}).get("target_nodes") or [])
    if path[0] != source or path[-1] not in goals:                      # 3
        return off(f"runs {path[0]} to {path[-1]}, not from the drawn node nearest setting K's start ({source}) to "
                   f"a drawn node holding a goal target ({goals})")
    shortest = _shortest(adj, source, goals)
    if length > shortest * (1.0 + LENGTH_TOL) + 1e-9:
        return off(f"is {length:.3f} px along this level's drawn lines, longer than its shortest route "
                   f"({shortest:.3f} px)")
    by_id = {n["id"]: n for n in topology.get("nodes") or []}
    tau = TAU_FRAC * max(width, height)
    told_ids = [p["id"] for p in points if p.get("id") is not None]
    if len(told_ids) != len(set(told_ids)):
        return off("tells one node of the reading twice")
    for p in points:                                                    # 4
        if p.get("id") is None:
            continue
        n = by_id.get(p["id"])
        if n is None:
            return off(f"tells {p['id']}, which is not a node of this level's reading")
        if math.dist((float(n["fx"]) * width, float(n["fy"]) * height), nodes[p["drawn"]]) > tau:
            return off(f"tells {p['id']} for {p['drawn']}, farther than {tau:g} px from it on this level's map")
        label = n.get("label")
        label = label.strip() if isinstance(label, str) and label.strip() else None
        if p.get("label") != label:
            return off(f"tells {p['id']} with the label {p.get('label')!r}, not this level's reading's {label!r}")
    text = place_text(points)                                           # 5
    if route.get("text") != text or route.get("sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
        return off("is not its points' words, or its sha256 is not its text's")
    return None


def level_files_problem(route: Mapping, row: Mapping, level_files: Mapping,
                        start: Optional[Mapping] = None) -> Optional[str]:
    """``level_problem`` on the level's files (``truth.level_files``, whose drawn graph and map are the level's pinned
    ones); and, when they name the parse's record, the reading is the one read from this level's map: the record's
    topology sha256 is the reading's and its map sha256 the level map's (a map parse cache entry names the map in its
    key, a prior's record at its top)."""
    drawn, topology, size = _level(level_files)
    record = level_files.get("parse_record")
    if record:
        rec = json.loads(Path(record).read_text())
        sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731
        if rec.get("topology_sha256") != sha(level_files["parse"]):
            return f"{OFF_LEVEL}: {row.get('episode_id')}'s reading is not the one its record ({record}) names"
        map_sha = (rec.get("key") or {}).get("map_image_sha256") or rec.get("map_image_sha256")
        if map_sha != sha(level_files["map"]):
            return f"{OFF_LEVEL}: {row.get('episode_id')}'s reading was not read from this level's map ({record})"
    return level_problem(route, row, drawn, topology, size, start)


# The owner's approved told routes (O27): {episode id: sha256 of the text}, with the approval record. Repository data.
def _approved_path() -> Path:
    from .paths import REPO
    return REPO / "data" / "oracle_texts" / "told_routes.json"


APPROVED = _approved_path()


def approved(path: Path = APPROVED) -> Dict[str, str]:
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text())
    return {str(k): str(v) for k, v in (doc.get("texts") or {}).items()}


def approved_problem(episode_id: str, route: Mapping, path: Path = APPROVED) -> Optional[str]:
    """Why this told route cannot be told (None: its text is the one the owner approved for the episode)."""
    pins = approved(path)
    if episode_id not in pins:
        return (f"TOLD-ROUTE-UNAPPROVED: {episode_id}'s told route has no approved text in {path.name} (O27: the "
                f"owner approves each text a model reads)")
    if pins[episode_id] != route["sha256"]:
        return (f"TOLD-ROUTE-CHANGED: {episode_id}'s told route is {route['sha256'][:12]}, the approved text is "
                f"{pins[episode_id][:12]}: its inputs or its rule changed since the owner's yes")
    return None
