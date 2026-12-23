"""This repository's truth, read on the evaluation side only: nothing here reaches a method (MAINTAINING.md §2).

An area's truth is ``data/truth/area_<A>/`` (area C), or, for a MapLadder area (owner decision O30, ``areas``), its folder
in this machine's area store: its episodes, its ground-truth walkway graph G* (``gt_graph/``) and per map level the
warp from map fractions to the world and the labels (the places' world footprints). Every function takes the area
(``inputs.area_of`` of an episode id) and, where it matters, the level; none assumes an area, and an area's split is
its own unless a caller names it (``area_split``). The runner's
inputs builder and start check and every harness's evaluation tools read truth and share route geometry through this
module. What is the scorer's (``mapnav_eval.score``: the warp loader, the placement of topology nodes, the true
position at a time, the legal ground classes, the band raster) is imported from the scorer, never copied.

World frame: the Isaac frame, metres, x and y horizontal, headings counter-clockwise from +x (a positive heading change
is a left turn; a positive CCW bearing is on the left).
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from mapnav_eval.jsonl import jsonl_lines

from .paths import area_dir

SPLIT = "dev"


# ----- where an area's files are --------------------------------------------------------------------------------------
def area_split(area: str) -> str:
    """An area's own split: an area family's manifest names it (owner decision O24; ``area_families``); area C's is
    ``SPLIT``."""
    from .area_families import family_of
    fam = family_of(area)
    return fam.area_split(area) if fam is not None else SPLIT


def files(area: str, split: Optional[str] = None) -> dict:
    """The evaluation-side files of an area that the harness and the runner read (never method inputs); ``split``
    None: the area's own. An area of a family: its family's (``area_families``; a BIM area refuses until it has
    episodes and G*)."""
    from .area_families import family_of
    fam = family_of(area)
    if fam is not None:
        return fam.truth_files(area, split)
    truth = area_dir("truth", area)
    return {"episodes": truth / "episodes" / (split or SPLIT) / "episodes.jsonl", "gt_directory": truth / "gt_graph",
            "area_frame": truth / "gt_graph" / "band_20m" / "band_20m_classes.json"}


def level_files(area: str, level: str, reader: str = "model") -> dict:
    """One map level's files: its map and its parse (``data/maps/``, ``data/areas/``: method data) and its warp and labels
    (truth); an area family's from its store (``area_families``: a MapLadder area's parse None until its map is
    parsed, ``areas.level_files``; a BIM area's plan, warp and places, ``bim_areas.level_files``). ``reader`` (W7,
    ``mapnav_toolkit.map_parse.READERS``): whose parse, the model's reading (every area's) or the drawn reader's text
    (a MapLadder area's alone, ``areas.pinned_parse``); ValueError for an area that has no text of that reader."""
    from .area_families import family_of
    from mapnav_toolkit.map_parse import DEFAULT_READER, reader_step
    reader_step(reader)
    fam = family_of(area)
    if reader != DEFAULT_READER:
        from .areas import is_mapladder
        if fam is None or not is_mapladder(area):
            raise ValueError(f"area {area} has no drawn text: the drawn reader's texts are a MapLadder area's "
                             "(./mapnav area drawn-text)")
        return fam.level_files(area, level, reader=reader)
    if fam is not None:
        return fam.level_files(area, level)
    prior = area_dir("areas", area) / level / "prior"
    truth = area_dir("truth", area) / level
    return {"map": area_dir("maps", area) / level / "map.png", "parse": prior / "topology.json",
            "parse_record": prior / "parse_record.json",
            "warp": truth / "warp.json", "labels": truth / "labels.json"}


# ----- episodes and G* ------------------------------------------------------------------------------------------------
def read_episodes(area: str, split: Optional[str] = None) -> List[dict]:
    """An area's episode rows in file order (fresh dicts), ``goal`` decoded when it is stored as JSON text. A malformed
    line raises: truth is pinned data, never read leniently."""
    rows = []
    for line in jsonl_lines(files(area, split)["episodes"].read_text()):
        if line.strip():
            row = json.loads(line)
            if isinstance(row.get("goal"), str):
                row["goal"] = json.loads(row["goal"])
            rows.append(row)
    return rows


def episode_rows(area: str, split: Optional[str] = None) -> List[dict]:
    """The rows a run may name: the area's pinned rows (``read_episodes``), then the rows its family derives from
    them (``area_families``' ``derived_rows``: a BIM floor's updated plans' rows, ``bim_updated``; none for any other
    area). A run's row, the inputs build and the lookup by id read these; every other reader reads the pinned rows
    alone."""
    from .area_families import family_of
    rows = read_episodes(area, split)
    fam = family_of(area)
    return rows + (fam.derived_rows(area, rows) if fam is not None else [])


def episodes(area: str, split: Optional[str] = None) -> Dict[str, dict]:
    """episode id -> row of an area, read once per process for each file (the rows are shared: read them, never change
    them)."""
    return _episodes(area, split or area_split(area), str(files(area, split)["episodes"]))


@lru_cache(maxsize=None)
def _episodes(area: str, split: str, path: str) -> Dict[str, dict]:    # one cache entry per file, however called
    return {row["episode_id"]: row for row in episode_rows(area, split)}


def episode(episode_id: str) -> dict:
    """The row of one episode, from its area's list (the area and split come from the id,
    ``inputs.parse_episode_id``); an id that is not in that list is refused."""
    from .inputs import parse_episode_id          # inputs imports this module
    area, _, split = parse_episode_id(episode_id)
    row = episodes(area, split).get(episode_id)
    if row is None:
        raise ValueError(f"episode {episode_id} is not in the {split} list of area {area}")
    return row


def gstar(area: str) -> dict:
    """The area's ground-truth walkway graph G* (``gt_graph/gt_graph.json``), read once per process for each file."""
    return _json_at(str(files(area)["gt_directory"] / "gt_graph.json"))


@lru_cache(maxsize=None)
def _json_at(path: str) -> dict:
    return json.loads(Path(path).read_text())


# ----- a level's parse, warp and labels -------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def parse(area: str, level: str) -> dict:
    """The level's parse as drawn (``data/areas/area_<A>/<L>/prior/topology.json``, no wrapper)."""
    return json.loads(level_files(area, level)["parse"].read_text())


def load_warp(path):
    """A warp file (a level's ``warp.json``, or the one a node table names) through the scorer's loader
    (``mapnav_eval.score.load_eval_warp``: ``mapnav_eval.score.warp_model``)."""
    from mapnav_eval.score import load_eval_warp
    return load_eval_warp(str(path))


@lru_cache(maxsize=None)
def warp(area: str, level: str):
    """The level's warp between map fractions and the world."""
    return load_warp(level_files(area, level)["warp"])


@lru_cache(maxsize=None)
def headline_radius(area: str) -> Optional[float]:
    """The area's headline success radius (its rows' success zones, ``mapnav_eval.score.success_zones``), None for an
    area without rows or zones."""
    from mapnav_eval.score import SuccessZonesError, success_zones
    rows = episode_rows(area)
    try:
        return float(success_zones(rows[0].get("area"))["headline_m"]) if rows else None
    except (SuccessZonesError, KeyError, TypeError):
        return None


@lru_cache(maxsize=None)
def drawing(area: str, level: str):
    """The level's drawing (``mapnav_eval.score.LevelDrawing``: its warp, drawn graph, labels and drawn marks, the
    area's landmarks and G*, r0 the area's headline radius; ``oracle_rows.level_drawing``), or None for a level
    without a drawn graph (area C's, a building floor's plan)."""
    lf = level_files(area, level)
    drawn = lf.get("drawn_graph")
    gfile = files(area)["gt_directory"] / "gt_graph.json"
    if not drawn or not Path(drawn).is_file() or not gfile.is_file():
        return None
    from .oracle_rows import level_drawing
    return level_drawing(lf, gfile, r0_m=headline_radius(area))


def frame(area: str, level: str):
    """The frame a level's places are told and read in (clean round W1b): its drawing where it has one
    (``drawing``: the warp's own numbers on a plain drawing, the sketch's sheet on L3 and L4), else its warp; both
    have ``frac_to_world``, ``world_to_frac``, ``world_to_map`` and ``map_size_px``."""
    d = drawing(area, level)
    return d if d is not None else warp(area, level)


def node_positions(topology: dict, level_warp) -> Dict[str, Tuple[float, float]]:
    """Topology (wrapper or raw parse) node id -> world (x, y): the level's warp applied to the node's map fractions,
    as the scorer places a topology (``mapnav_eval.score.nodes_world_from_eval_warp``)."""
    from mapnav_eval.score import nodes_world_from_eval_warp
    return {k: (x, y) for k, (x, y) in nodes_world_from_eval_warp(topology_body(topology), level_warp).items()}


@lru_cache(maxsize=None)
def node_world(area: str, level: str) -> Dict[str, Tuple[float, float]]:
    """The level's parse placed in the world (``node_positions``)."""
    return node_positions(parse(area, level), warp(area, level))


@lru_cache(maxsize=None)
def label_footprints(area: str, level: str) -> dict:
    """Normalized label text (= a topology place name) -> world footprint geometry, from the level's labels.json
    (labels with the same text are merged; ``label_geometry``)."""
    from shapely.ops import unary_union
    out: dict = {}
    for lab in json.loads(level_files(area, level)["labels"].read_text())["labels"]:
        g = label_geometry(lab)
        if g is not None:
            key = norm_name(lab["text"])
            out[key] = unary_union([out[key], g]) if key in out else g
    return out


def label_geometry(lab: dict):
    """A label's world footprint: GeoJSON (``world_footprint`` or ``footprint_world``, area C's labels) or a
    MapLadder label's rings in the world (``footprint_rings``: every ring of its place; else ``footprint``: one
    ring); None for a label without one (a label at a point)."""
    from shapely.geometry import Polygon, shape
    from shapely.ops import unary_union
    geom = lab.get("world_footprint") or lab.get("footprint_world")
    if geom:
        return shape(geom)
    rings = lab.get("footprint_rings") or ([lab["footprint"]] if lab.get("footprint") else [])
    polys = [Polygon(r) for r in rings if isinstance(r, list) and len(r) >= 3]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    return unary_union(polys) if polys else None


def node_footprint(area: str, level: str, topology: dict, node_id: str) -> Optional[Tuple[str, Any]]:
    """(place name, label footprint) of the first place of a topology (wrapper or raw parse) that lists the node and
    has a label footprint; None for a node of no labelled place (a junction, a waypoint, an exit)."""
    fps = label_footprints(area, level)
    for place in topology_body(topology)["places"]:
        if node_id in place["nodes"] and norm_name(place["name"]) in fps:
            return place["name"], fps[norm_name(place["name"])]
    return None


# ----- names, places, nodes -------------------------------------------------------------------------------------------
def topology_body(data: dict) -> dict:
    """The parse inside an hm3-map-1 wrapper, or the raw parse itself."""
    return data["topology"] if data.get("schema_version") == "hm3-map-1" else data


def norm_name(name: Any) -> str:
    """A place or label name as compared: case and repeated spaces ignored."""
    return " ".join(str(name).split()).casefold()


def goal_members(goal: dict) -> int:
    """How many members a goal has (a goal without members is one): a goal made one area by a goal zone rule
    (``episode_draw.zone_shape``) counts its pieces (``goal.before``), which a parse may draw as places of its name."""
    return len((goal.get("before") or goal).get("members") or [goal])


def goal_name_key(name: Any) -> str:
    """A goal's name and a reading's place name as the goal lookup (``goal_place``) compares them, the normalization
    question-answering benchmarks apply to an answer (owner decision O100): Unicode NFKC, case folded, every
    punctuation or symbol character (Unicode categories P and S) a space, whitespace collapsed; diacritics stay. Only
    the goal lookup reads it; ``norm_name`` keeps its rule for the other comparisons."""
    folded = unicodedata.normalize("NFKC", str(name)).casefold()
    spaced = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in folded)
    return " ".join(spaced.split())


def goal_place(body: dict, name: str, members: int = 1) -> dict:
    """The place of a parse named like an episode's goal (``goal_name_key``: past their typography): its one place so
    named, or, for a goal of several members (a group, whose members a parse may draw as places of its name), every
    place so named together (their nodes, in order). None, or more than one for a goal of one member, is refused."""
    match = [p for p in body["places"] if goal_name_key(p["name"]) == goal_name_key(name)]
    if not match or (len(match) > 1 and members < 2):
        raise ValueError(f"goal {name!r} is {'not a' if not match else 'more than one'} place of the topology")
    if len(match) == 1:
        return match[0]
    return {"name": match[0]["name"], "nodes": list(dict.fromkeys(n for p in match for n in p["nodes"]))}


def nearest_node(nodes_world: dict, x: float, y: float) -> Tuple[str, float]:
    """(node id, distance m) of the topology node nearest a world position, from a node table (``{"nodes": {id:
    {"x", "y"}}}``): the scorer's rule (``mapnav_eval.score.nearest_node``), a tie to the node listed first."""
    from mapnav_eval.score import nearest_node as scorer_rule
    return scorer_rule({n: (p["x"], p["y"]) for n, p in nodes_world["nodes"].items()}, (x, y))


# ----- footprints -----------------------------------------------------------------------------------------------------
def goal_footprints(goal: dict) -> list:
    """One polygon per goal member (its footprint: the exterior ring, then holes); a goal without members is one."""
    from shapely.geometry import Polygon
    out = []
    for m in goal.get("members") or [goal]:
        rings = m.get("footprint")
        if rings:
            out.append(Polygon(rings[0], rings[1:]))
    return out


def distance_to(geoms: Iterable, p: Sequence[float]) -> Optional[float]:
    """The distance from a point to the nearest of some geometries (None without any)."""
    from shapely.geometry import Point
    geoms = list(geoms)
    if not geoms:
        return None
    pt = Point(float(p[0]), float(p[1]))
    return float(min(g.distance(pt) for g in geoms))


def nearest_point(geom, p: Sequence[float]) -> Tuple[float, float]:
    """The point of a geometry nearest to p (p itself when inside)."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    q = nearest_points(geom, Point(float(p[0]), float(p[1])))[0]
    return float(q.x), float(q.y)


# ----- angles ---------------------------------------------------------------------------------------------------------
def wrap_deg(a: float) -> float:
    """An angle in (-180, 180]: the harness's (``mapnav_eval.sim.api.wrap_deg``)."""
    from mapnav_eval.sim.api import wrap_deg as harness_wrap_deg
    return harness_wrap_deg(a)


def heading_deg(dx: float, dy: float) -> float:
    """The world heading of a vector, CCW from +x."""
    return math.degrees(math.atan2(dy, dx))


def bearing_ccw(observer: Sequence[float], yaw_deg: float, target: Sequence[float]) -> float:
    """The bearing of a target from an observer, relative to its heading (deg, CCW+ = to the LEFT)."""
    return wrap_deg(heading_deg(target[0] - observer[0], target[1] - observer[1]) - yaw_deg)


# ----- routes ---------------------------------------------------------------------------------------------------------
class Polyline:
    """A 2-D route with arc length: projection, points at an arc length and headings over windows. Points are world
    metres; repeated points are dropped."""

    def __init__(self, points: Sequence[Sequence[float]]):
        import numpy as np
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9] if len(pts) else np.zeros(0, bool)
        self.pts = pts[keep]
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.r_[0.0, np.cumsum(seg)]

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def point_at(self, s: float):
        """The point at arc length s, clipped to [0, length]."""
        import numpy as np
        if len(self.pts) == 1:
            return self.pts[0].copy()
        s = min(max(s, 0.0), self.length)
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2))
        t = (s - self.s[i]) / (self.s[i + 1] - self.s[i])
        return self.pts[i] + t * (self.pts[i + 1] - self.pts[i])

    def project(self, p: Sequence[float]):
        """(distance, arc length of the nearest point, nearest point). Ties go to the earliest segment."""
        import numpy as np
        p = np.asarray(p, dtype=float)
        if len(self.pts) == 1:
            return float(np.linalg.norm(p - self.pts[0])), 0.0, self.pts[0].copy()
        a, b = self.pts[:-1], self.pts[1:]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.einsum("ij,ij->i", ab, ab), 0.0, 1.0)
        foot = a + t[:, None] * ab
        d = np.linalg.norm(foot - p, axis=1)
        i = int(np.argmin(d))
        return float(d[i]), float(self.s[i] + t[i] * (self.s[i + 1] - self.s[i])), foot[i]

    def project_near(self, p: Sequence[float], s_hint: float, window_m: float):
        """The projection restricted to arc lengths within ``window_m`` of ``s_hint`` (a walker does not jump to a
        later or earlier stretch of a route that folds back near itself); the full projection when the window holds
        no segment."""
        lo, hi = s_hint - window_m, s_hint + window_m
        idx = [i for i in range(len(self.pts) - 1) if self.s[i + 1] >= lo and self.s[i] <= hi]
        if not idx:
            return self.project(p)
        sub = Polyline([self.pts[idx[0]]] + [self.pts[i + 1] for i in idx])
        d, s, foot = sub.project(p)
        return d, float(self.s[idx[0]] + s), foot

    def chord_heading(self, s0: float, s1: float, min_len: float = 0.5) -> Optional[float]:
        """The heading of the chord from point_at(s0) to point_at(s1) (both clipped); None if it is shorter than
        min_len (a window that lies wholly past an end)."""
        import numpy as np
        d = self.point_at(s1) - self.point_at(s0)
        if float(np.hypot(*d)) < min_len:
            return None
        return heading_deg(float(d[0]), float(d[1]))

    def turn_at(self, s: float, window: float = 8.0) -> Optional[float]:
        """The signed heading change (deg, CCW+ = left) from the ``window`` metres before s to those after."""
        before = self.chord_heading(s - window, s)
        after = self.chord_heading(s, s + window)
        if before is None or after is None:
            return None
        return wrap_deg(after - before)

    def heading_at(self, s: float, window: float = 8.0) -> Optional[float]:
        """The travel heading at s: the chord over [s - window, s + window], clipped at the ends."""
        return self.chord_heading(s - window, s + window)


def polyline_length(points) -> float:
    """The length of a polyline given as points (0 for fewer than two)."""
    import numpy as np
    pts = np.asarray(points, float).reshape(-1, 2)
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def gstar_route_polyline(row: dict, graph: dict) -> Polyline:
    """An episode's G* route (``graph``: its area's ``gstar``) as one polyline: the start -> its foot on the attach
    edge (gt_edges[0]) -> along that edge to gt_nodes[0] -> gt_edges[1:] in order -> the last gt node (the goal
    member's front node). Unlike reference_route.polyline (area C's string-pulled over legal ground, which can cut
    across open ground and car parks; a MapLadder area's the ideal walk into the headline zone, which leaves G* for its
    last step and may stop short of the front node), this follows the walkways to the front node."""
    rr = row["reference_route"]
    edges = {e["id"]: e for e in graph["edges"]}
    nodes = {n["id"]: (n["x"], n["y"]) for n in graph["nodes"]}
    start = (row["start"]["x"], row["start"]["y"])
    gt_nodes, gt_edges = rr["gt_nodes"], rr["gt_edges"]

    def oriented(eid: str, to_node: str) -> list:
        e = edges[eid]
        pts = [list(p) for p in e["polyline"]]
        return pts if e["v"] == to_node else pts[::-1]

    attach = Polyline(oriented(gt_edges[0], gt_nodes[0]))
    _, s0, foot = attach.project(start)
    pts: list = [list(start), foot.tolist()]
    pts += [p.tolist() for p, s in zip(attach.pts, attach.s) if s > s0]
    for eid, b in zip(gt_edges[1:], gt_nodes[1:]):
        pts += oriented(eid, b)[1:]
    if not gt_edges[1:]:
        pts.append(list(nodes[gt_nodes[-1]]))
    return Polyline(pts)


# ----- the true pose at a time ----------------------------------------------------------------------------------------
def trajectory_array(rows):
    """Truth trajectory rows (``{"t", "x", "y", "yaw_deg"}``, a truth dump's trajectory.jsonl) as the scorer's
    trajectory array (rows t, x, y, yaw_deg), in time order."""
    import numpy as np
    rows = sorted(rows, key=lambda r: r["t"])
    return np.array([[r["t"], r["x"], r["y"], r.get("yaw_deg", 0.0)] for r in rows], float).reshape(-1, 4)


def pose_at(trajectory, t) -> Optional[Tuple[float, float]]:
    """The true position (x, y) at time t on a ``trajectory_array``: the scorer's rule
    (``mapnav_eval.score.pose_at``: linear interpolation between the samples around t, clamped to the
    trajectory's ends); None without a trajectory or a time."""
    from mapnav_eval.score import pose_at as scorer_pose_at
    if t is None or len(trajectory) == 0:
        return None
    x, y = scorer_pose_at(trajectory, float(t))
    return float(x), float(y)
