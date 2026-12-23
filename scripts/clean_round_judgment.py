#!/usr/bin/env python3
"""The clean round's final check and the judgment table made from it (docs/CLEAN_ROUND_TRIP_SET.md).

``measure`` judges every trip of an area on every level, L0 to L4, by the page's three rules and writes one table for
the area (``final_check_<AREA>.csv``). ``table`` turns the six areas' tables and the free walks into the judgment
table (``mapnav_runner.trip_set.JUDGMENT``), from which the trip set and the not-sound marks are derived, by rule and
never by hand. ``summary`` shows what a set of tables holds without writing a judgment. A table holds trip ids,
anonymous goal keys and numbers only: never a goal's name, a label's text, a node's id or a request.

This began as clean round W2's final check (``reports/W2/final_check.py`` and ``w2lib.py`` of the repair's folder),
moved into the repository so that a judgment names code its own commit holds. Everything is read through the
checkout's own loaders (``mapnav_runner.truth``, the machine profile's store) instead of file paths:

- the rows: the area's pinned test rows (``truth.read_episodes``);
- the text of a level: the drawn reader's pinned text (``truth.level_files(..., reader="drawn")``), held to the
  level's files by the sha256 of every input its entry records (``provenance.drawn_from.inputs``);
- the told position: the level's drawing as a run builds it (``truth.frame``: its ``told_px``, the place its pose
  tells the robot; a level without a drawing is refused);
- the arrival test: the scorer's own (``mapnav_eval.score.goal_arrival``: the distance to the goal's zone, the side
  of the row's walls, arrived or not), the one test the scorer, the reference walker and this check share.

The measures (the page says what each decides: on the exact maps, L0 and L1, a failure puts the trip out; on the
sketches, L2 to L4, it is a property of the row):

- The ground: the standable points of a grid (``GRID``: 0.5 m outdoors, 0.04 m indoors, on every level; the step
  is not larger than the rule's tolerance), each with its told place in picture px and its distance to the zone.
  Standable: indoors the area's free floor, outdoors any class of its comparison raster but 0. The zone is the union
  of the goal's members' footprints, as the scorer measures it.
  On a plain drawing (``told_ground``) the grid lies round the goal: within 12 m outdoors, 1.5 m indoors, of the
  goal's zone, its front nodes and the places the warp gives the mark and the text's end. One point of a plain map
  is one place, so this is complete; as a guard the grid is grown (its margin doubled, at most ``GROW_MAX`` times)
  while ground a measure uses lies at its edge; ``grid_margin_m`` says how far it went and ``grid_clipped`` whether
  it still touched the edge (a judgment refuses such a row).
  On a sketch (``whole_ground``) it is the whole area's standable ground, told once per level: a sketch can tell
  ground from anywhere in the area at one point of the map (a hub), also a few places far apart, which no window
  that grows by its edge finds.
- Rule 1 (``rule1_beyond_m``), on every level alike: of the ground told inside the goal's drawn mark (the level's
  marks file; for a goal it does not hold, a hub, the georef's drawn items), the farthest point from the zone, in
  metres beyond r. An icon on a plain level with no told ground inside: the mark's centre through the warp. Any
  other mark with none: the ground told within ``T_PX`` of the mark, or the nearest. It fails beyond r plus the
  tolerance (``TOLERANCE_M``: the measure is sampled).
- Rules 3 and 6 ask the arrival test where the text ends the route to the goal (the node of the goal's place,
  ``truth.goal_place``; of several nodes every one), and ``asked_at`` says where that is:
  - on a plain drawing (L0, L1; also L2 where its drawing is plain) the node has one place on the ground, the
    level's frame's (``frac_to_world``). "node": a point body can stand there, and the test is asked there. "nearest
    ground": it cannot (indoors the node of a piece of furniture lies inside its outline), and the test is asked of
    every standable grid point within one grid step of the least distance to it. Rule 3 fails when a point asked is
    farther from the zone than r, with no tolerance; rule 6 when one is behind a wall;
  - on a sketch ("told ground") one map point is the told place of much ground: the test is asked of the ground
    told within ``T_PX`` of the node (or the nearest). Rule 3 fails when its farthest point lies beyond r plus the
    tolerance; rule 6 when any of it is behind a wall.
  ``rule3_m`` and ``rule3_least_m`` are the farthest and the least distance of the points asked, ``rule3_n_pts``
  their number, ``rule3_arriving_share`` the share of them the scorer would take as arrived and ``rule3_far_share``
  the share behind a wall. Rule 3 also fails where the text joins no route from the trip's start to the goal's
  place (``joined``: the perfect reader's own rules, ``ideal_reader.reader``: the told start in a model's words,
  back on the map; its plan over the text's edges). Rule 6 is n/a outdoors (no walls).
- ``rule3_node_m`` and ``rule6_node`` (plain drawings): the node's own place, whether or not a body can stand
  there: its exact distance to the zone and its side.

    python scripts/clean_round_judgment.py measure OUT AREA [AREA ...]
    python scripts/clean_round_judgment.py summary OUT [--walks WALKS]
    python scripts/clean_round_judgment.py table OUT --walks WALKS --runs EXPERIMENTS --store FOLDER --write FILE
                                                 [--not-final]
    python scripts/clean_round_judgment.py table OUT --store FOLDER --write FILE --rules-alone

``table`` also writes the import record beside the judgment (``<FILE stem>_import_log.json``): every area's loaded
modules, the walks' file by sha256, the files that differ between the walks' commit and the tables', and what the
run folders say of every walk (``walks_held``): the walks marker by sha256, its experiments folder and the six
tables' sha256 among it. A judgment is final when no trip that passes the rules lacks a judged walk
(``trip_set.unjudged_walks``, the one meaning of "final"): the table command refuses to write one that is not,
unless ``--not-final`` is given; it then says so. ``summary`` writes nothing, and what it prints is no judgment: it
is never the source of a draw. ``table --rules-alone`` writes the judgment of the rules alone, the one the second
draw takes its marks from (``trip_set.py marks FILE --second-draw``): no walk, walks file, run folder or walks
marker is read, so it is written before the first walks command; it judges no walk, so it is not final, and it and
its import record say so.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPLIT = "test"
AREAS = ("BUDAPEST1", "T1", "D", "I13", "I24", "I36")
OUTDOOR = ("BUDAPEST1", "T1", "D")                  # the others are floors: a free floor, walls, r = 1 m
LEVELS = ("L0", "L1", "L2", "L3", "L4")
SHAPE_KINDS = ("landmark", "building", "lot", "area", "icon", "plaza_outline", "hub")
T_PX = 3.0                                          # "told at the node": within this many picture px of it
TOLERANCE_M = {True: 0.5, False: 0.05}              # beyond r: outdoors, indoors (the page)
GRID = {True: (0.5, 12.0), False: (0.04, 1.5)}      # the ground's grid, (step, margin) in metres: outdoors, indoors
GROW_MAX = 3                                        # the grid's margin is doubled at most this often
FLOOR_NONE = -32768                                 # a free floor's cell that is no floor
OURS = ("mapnav_eval", "mapnav_runner", "mapnav_toolkit", "mapnav_agent", "ideal_reader")
DECISION = ("the rule of docs/CLEAN_ROUND_TRIP_SET.md, decided by the lead of the repair under the owner's mandate "
            "of 18 Dec 2026")
FIELDS = ("trip", "goal", "level", "r", "rule1_beyond_m", "rule1", "rule3_m", "rule3", "node_err_px", "rule6",
          "verdict", "trip_verdict", "text", "joined", "start_on", "request_name_in_text", "rule3_least_m",
          "rule3_node_m", "rule6_node", "asked_at", "rule3_n_pts", "rule3_arriving_share", "rule3_far_share",
          "grid_margin_m", "grid_clipped")
# What may differ between the commit a free walk ran on and the tables' commit (``walks_record``): the rule and its
# one implementation are ``mapnav_runner.trip_set``'s (``decides_a_walk``, ``manifest_moved``, ``changed_between``,
# ``one_history``), which the walks' driver and the paid round's start gate ask too. The names below are that module's.
FULL_COMMIT_LEN = 40
WHOLE_CHUNK = 4000                                  # world points told at a time on a sketch (the sheet's matrices)
HEAD_KEYS = ("commit", "changed", "rows_sha256", "texts")


class Refused(SystemExit):
    """The check or the table is refused: the message says why."""

    def __init__(self, why: str):
        super().__init__(f"clean_round_judgment: {why}")


# ----- the store, through the checkout's loaders ----------------------------------------------------------------------
def _json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path) -> Optional[str]:
    """A file's sha256; None for no path or no file."""
    if path is None:
        return None
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


@lru_cache(maxsize=None)
def rows(area: str) -> Dict[Tuple[int, str], dict]:
    """{(slot, level): row} of the area's pinned test rows."""
    from mapnav_runner import truth
    out: Dict[Tuple[int, str], dict] = {}
    for r in truth.read_episodes(f"ml{area}", SPLIT):
        key = (int(r["slot"]), str(r["map_level"]))
        if key in out:
            raise Refused(f"{area}: two rows of slot {key[0]} on {key[1]}")
        out[key] = r
    return out


def slots(area: str) -> List[int]:
    return sorted({s for s, _ in rows(area)})


def goal_keys(area: str) -> Dict[str, str]:
    """{destination id: anonymous key}: the area and the goal's number in the order of its lowest slot (I13-G4 is
    I13's fourth goal), as ``trip_set.judgment_problems`` asks."""
    first: Dict[str, int] = {}
    for s in slots(area):
        first.setdefault(str(rows(area)[(s, "L0")]["goal"]["destination_id"]), s)
    return {g: f"{area}-G{k + 1}" for k, g in enumerate(sorted(first, key=first.get))}


@lru_cache(maxsize=None)
def truth_dir(area: str) -> Path:
    from mapnav_runner import truth
    return Path(truth.files(f"ml{area}", SPLIT)["gt_directory"]).parent


@lru_cache(maxsize=None)
def level_files(area: str, level: str) -> dict:
    """The level's files for the drawn reader, and its georef beside its warp."""
    from mapnav_runner import truth
    lf = dict(truth.level_files(f"ml{area}", level, reader="drawn"))
    lf["georef"] = Path(lf["warp"]).parent / "georef.json"
    return lf


@lru_cache(maxsize=None)
def drawing(area: str, level: str):
    """The level's drawing as a run builds it (``truth.frame``); a level without one is refused."""
    from mapnav_runner import truth
    d = truth.frame(f"ml{area}", level)
    if not hasattr(d, "told_px"):
        raise Refused(f"{area} {level}: its frame is no drawing (it has no told_px, the place its pose tells)")
    return d


@lru_cache(maxsize=None)
def warp(area: str, level: str):
    from mapnav_eval.score import load_eval_warp
    return load_eval_warp(level_files(area, level)["warp"])


def px_to_world_warp(area: str, level: str, uv) -> np.ndarray:
    """Picture px to the world through the level's warp (the inverse of a plain drawing's told position)."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    w, h = warp(area, level).map_size_px
    return np.asarray(warp(area, level).frac_to_world(uv / np.array([w, h], float)), float).reshape(-1, 2)


def told_px(area: str, level: str, xy) -> np.ndarray:
    """The told places (picture px, N x 2) of world points: the drawing's own ``told_px``."""
    return np.asarray(drawing(area, level).told_px(np.asarray(xy, float).reshape(-1, 2)), float).reshape(-1, 2)


@lru_cache(maxsize=None)
def _ground(area: str):
    t = truth_dir(area)
    floor = t / "free_floor" / "free_floor.json"
    if (area in OUTDOOR) == floor.is_file():
        raise Refused(f"{area}: an outdoor area has no free floor and a floor has one; the store says otherwise")
    if area in OUTDOOR:
        from mapnav_eval.score import gt_raster
        return gt_raster(t / "gt_graph")
    return np.load(t / "free_floor" / "floor_k.npy"), _json(floor)["grid"]


def standable(area: str, xy) -> np.ndarray:
    """Whether each world point is ground the point body may stand on: indoors the free floor, outdoors any class of
    the comparison raster but 0 (not walkable or not public)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    out = np.zeros(len(xy), bool)
    if area not in OUTDOOR:
        fk, g = _ground(area)
        i = np.floor((xy[:, 0] - g["x0"]) / g["cell_m"]).astype(int)
        j = np.floor((xy[:, 1] - g["y0"]) / g["cell_m"]).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < fk.shape[1]) & (j < fk.shape[0])
        out[ok] = fk[j[ok], i[ok]] != FLOOR_NONE
        return out
    cls, fr = _ground(area)
    rc = np.floor(fr.world_to_rc(xy) + 0.5).astype(int)
    ok = (rc[:, 0] >= 0) & (rc[:, 1] >= 0) & (rc[:, 0] < cls.shape[0]) & (rc[:, 1] < cls.shape[1])
    out[ok] = cls[rc[ok, 0], rc[ok, 1]] != 0
    return out


# ----- the goal as scored and as drawn --------------------------------------------------------------------------------
def goal_zone(goal: dict):
    """The union of the goal's members' footprints, as the scorer measures a goal (the least over its members)."""
    from mapnav_eval.score import goal_members
    from shapely.ops import unary_union
    return unary_union([m["geom"] for m in goal_members({"goal": goal})])


def front_points(goal: dict) -> List[np.ndarray]:
    """The goal's front nodes in the world: its members', else its own."""
    own = [np.array(v, float) for m in goal.get("members") or []
           for v in (m.get("front_nodes_world") or {}).values()]
    return own or [np.array(v, float) for v in (goal.get("front_nodes_world") or {}).values()]


@lru_cache(maxsize=None)
def _spec(area: str) -> dict:
    return _json(truth_dir(area) / "area.json")


def goal_ids(area: str, gid: str) -> set:
    lm = {lm["id"]: lm for lm in _spec(area)["landmarks"]}.get(gid) or {}
    return {gid, *(lm.get("members") or []), *(lm.get("objects") or [])}


def georef_mark(area: str, level: str, gid: str):
    """(the goal's drawn items as one shape in picture px, or None; their kinds) from the level's georef."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    path = level_files(area, level)["georef"]
    if not path.is_file():
        return None, set()
    w = _json(level_files(area, level)["warp"])
    k = w["map_size_px"][0] / w["master"]["map_size_px"][0]          # the georef's polygons are in master px
    ids, shapes, kinds = goal_ids(area, gid), [], set()
    for it in _json(path)["drawn_items"]:
        src = it.get("source")
        if ids & {s for s in (src if isinstance(src, list) else [src]) if isinstance(s, str)} \
                and it["kind"] in SHAPE_KINDS:
            kinds.add(it["kind"])
            polys = [Polygon(np.asarray(r, float) * k).buffer(0) for r in (it.get("page_polygon_px") or [])
                     if len(r) > 2]
            shape = unary_union(polys) if polys else None
            if shape is not None and not shape.is_empty:
                shapes.append(shape)
    return (unary_union(shapes) if shapes else None), kinds


def mark_of(area: str, level: str, gid: str):
    """(the goal's mark on the level in picture px, or None; its kinds): the level's marks file, and for a goal it
    does not hold (a hub) or a level without one, the georef's drawn items."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    path = level_files(area, level).get("marks")
    if not path or not Path(path).is_file():
        return georef_mark(area, level, gid)
    ids, polys, kinds = goal_ids(area, gid), [], set()
    for m in _json(path)["marks"]:
        if m["landmark"] in ids and m["item_kind"] in SHAPE_KINDS:
            o = m.get("outline_px")
            rings = [] if not o else (o if isinstance(o[0][0], list) else [o])
            polys += [Polygon(r).buffer(0) for r in rings if len(r) > 2]
            kinds.add(m["item_kind"])
    polys = [q for q in polys if not q.is_empty]
    if not polys:
        return georef_mark(area, level, gid)
    return unary_union(polys), kinds


# ----- the level's text -----------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def text_of(area: str, level: str) -> Optional[dict]:
    """The drawn reader's pinned text of the level (None: none pinned), held to the level's files: every input its
    entry records must be the store's file by sha256."""
    from mapnav_runner import truth
    lf = level_files(area, level)
    if lf.get("parse") is None:
        return None
    made = (((_json(lf["parse_record"]).get("provenance") or {}).get("drawn_from") or {}).get("inputs")) or {}
    if not made:
        raise Refused(f"{area} {level}: its pinned text's entry records no inputs (provenance.drawn_from.inputs)")
    unknown = sorted(set(made) - set(lf))
    if unknown:
        raise Refused(f"{area} {level}: its pinned text names inputs this check cannot hold to the store "
                      f"({', '.join(unknown)})")
    bad = sorted(k for k, sha in made.items() if _sha(lf[k]) != sha)
    if bad:
        raise Refused(f"{area} {level}: its pinned text was made from other files ({', '.join(bad)})")
    return truth.topology_body(_json(lf["parse"]))


def place_nodes(text: dict, goal: dict) -> Optional[List[str]]:
    """The node ids of the goal's place in a text (``truth.goal_place``), or None when the text holds no such place."""
    from mapnav_runner import truth
    try:
        return [str(k) for k in truth.goal_place(text, goal["name"], truth.goal_members(goal))["nodes"]]
    except ValueError:
        return None


def end_nodes(area: str, level: str, goal: dict) -> Optional[List[dict]]:
    """The nodes where the level's text ends the route to the goal, each {"px": (u, v), "frac": (fx, fy)}: None
    without a text, [] when the text holds no place of the goal."""
    text = text_of(area, level)
    if text is None:
        return None
    place = place_nodes(text, goal)
    if place is None:
        return []
    w, h = drawing(area, level).size
    nodes = {str(n["id"]): n for n in text["nodes"]}
    return [{"px": (nodes[k]["fx"] * w, nodes[k]["fy"] * h), "frac": (float(nodes[k]["fx"]), float(nodes[k]["fy"]))}
            for k in place if k in nodes]


def start_px(d, start: dict) -> Tuple[float, float]:
    """The trip's start on the map as the perfect reader reads it: the told pose in the words a model is given
    (``start_pose_words``: one decimal of percent), back in picture px."""
    from mapnav_agent.prompt_text import start_pose_words
    pose = d.pose(float(start["x"]), float(start["y"]), float(start.get("yaw_deg") or 0.0))
    words = start_pose_words({k: pose[k] for k in ("fx", "fy", "heading_map_deg")})
    w, h = d.size
    return float(words["fx"]) / 100.0 * w, float(words["fy"]) / 100.0 * h


def reference_reader():
    """The reference reader's module (``ideal_reader.reader``): the installed package, or, in an interpreter that
    does not hold it (a harness's own), the source of this checkout; the import record names the path either way."""
    try:
        from ideal_reader import reader
    except ModuleNotFoundError:
        sys.path.insert(0, str(REPO / "harnesses" / "reference" / "ideal_reader" / "src"))
        from ideal_reader import reader
    return reader


def route_joined(area: str, level: str, row: dict) -> dict:
    """Per trip and level: does the text join the trip's start to the goal's place, by the perfect reader's own rules
    (R2 places the start at the nearest point of the text's edges; R3 plans over them)? {"joined": "yes", "no",
    "no text" or "no place"; "start_on": "node", "edge" or "nowhere"} (never a node's id)."""
    R = reference_reader()
    text = text_of(area, level)
    if text is None:
        return {"joined": "no text", "start_on": ""}
    place = place_nodes(text, row["goal"])
    if place is None:
        return {"joined": "no place", "start_on": ""}
    d = drawing(area, level)
    p = start_px(d, row["start"])
    g = R.ReadingGraph(text, d.size)
    _, edge, node = g.locate(p)
    return {"joined": "yes" if g.plan(p, [str(n) for n in place]) is not None else "no",
            "start_on": "node" if node is not None else "edge" if edge is not None else "nowhere"}


def request_name_in_text(area: str, level: str, row: dict) -> str:
    """A row property for the paper, no rule: does the perfect reader's lookup by the request's words find the goal's
    place in the level's text ("yes", "no", "no text", "no place", "no request")? The request is never written."""
    R = reference_reader()
    text = text_of(area, level)
    if text is None:
        return "no text"
    place = place_nodes(text, row["goal"])
    if place is None:
        return "no place"
    request = (row.get("public") or {}).get("request")
    if not isinstance(request, str) or not request.strip():
        return "no request"
    nodes, _ = R.goal_nodes(text, request)
    return "yes" if nodes and {str(n) for n in nodes} <= {str(n) for n in place} else "no"


# ----- the three rules on one goal and level --------------------------------------------------------------------------
def grid_around(geom, margin: float, step: float) -> np.ndarray:
    x0, y0, x1, y1 = geom.bounds
    xs = np.arange(x0 - margin, x1 + margin + step / 2, step)
    ys = np.arange(y0 - margin, y1 + margin + step / 2, step)
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel()])


def told_ground(area: str, level: str, mark, zone, fronts, extra_px, margin: Optional[float] = None):
    """(the standable grid points round the goal, their told px, their distance to the zone, the grid's step, its
    bounds (x0, y0, x1, y1)). ``margin``: how far the grid reaches beyond the goal's things (None: ``GRID``'s)."""
    import shapely
    from shapely.geometry import Point
    from shapely.ops import unary_union
    outdoor = area in OUTDOOR
    pts = []
    if mark is not None:
        ring = np.asarray(mark.convex_hull.exterior.coords) if mark.geom_type != "Point" else np.asarray(mark.coords)
        pts += [Point(*p) for p in px_to_world_warp(area, level, ring)]
    if extra_px:
        pts += [Point(*p) for p in px_to_world_warp(area, level, np.asarray(extra_px, float))]
    step, base = GRID[outdoor]
    margin = base if margin is None else float(margin)
    things = unary_union([zone, *[Point(*f) for f in fronts], *pts])
    x0, y0, x1, y1 = things.bounds
    G = grid_around(things, margin, step)
    G = G[standable(area, G)]
    if not len(G):
        raise Refused(f"{area} {level}: no standable ground within {margin:g} m of a goal")
    return (G, told_px(area, level, G), np.asarray(shapely.distance(zone, shapely.points(G)), float), step,
            (x0 - margin, y0 - margin, x1 + margin, y1 + margin))


def ground_bounds(area: str) -> Tuple[float, float, float, float]:
    """(x0, y0, x1, y1), world metres: the extent of the ground ``standable`` knows (indoors the free floor's grid,
    outdoors the comparison raster's)."""
    if area not in OUTDOOR:
        fk, g = _ground(area)
        x0, y0, cell = float(g["x0"]), float(g["y0"]), float(g["cell_m"])
        return x0, y0, x0 + fk.shape[1] * cell, y0 + fk.shape[0] * cell
    cls, fr = _ground(area)
    h, w = cls.shape[:2]
    c = np.asarray(fr.px_to_world(np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]], float)), float)
    return float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())


@lru_cache(maxsize=None)
def whole_ground(area: str, level: str):
    """(every standable grid point of the area, its told px, the grid's step) on a level's drawing: what a sketch is
    read off. On a sketch the ground told at a map place can lie anywhere (a hub drawn as one point collapses a
    region, and the sheet moves a neighbourhood with its way), so no window round the goal is complete; the whole
    area is, and it is told once per level for all its trips."""
    outdoor = area in OUTDOOR
    step = GRID[outdoor][0]
    x0, y0, x1, y1 = ground_bounds(area)
    X, Y = np.meshgrid(np.arange(x0, x1 + step / 2, step), np.arange(y0, y1 + step / 2, step))
    G = np.column_stack([X.ravel(), Y.ravel()])
    G = G[standable(area, G)]
    if not len(G):
        raise Refused(f"{area}: no standable ground in its extent")
    uv = np.vstack([told_px(area, level, G[k:k + WHOLE_CHUNK]) for k in range(0, len(G), WHOLE_CHUNK)])
    return G, uv, step


def rule_result(far_m: float, r: float, outdoor: bool) -> str:
    """A sampled rule's result from its farthest distance: it fails beyond r plus the tolerance."""
    return "fail" if far_m > r + TOLERANCE_M[outdoor] else "ok"


def arrival_of(area: str, goal: dict):
    """The scorer's own arrival test for a goal of the area (``mapnav_eval.score.goal_arrival``):
    ``f(x, y) -> (distance_m, side, arrived)``. Its radius is the area's headline zone; a row whose own radius
    differs is refused (this check's r is the row's)."""
    from mapnav_eval.score import goal_arrival
    named = {str(r.get("area")) for r in rows(area).values()}       # the area as its rows name it to the scorer
    if len(named) != 1:
        raise Refused(f"{area}: its rows name {len(named)} areas")
    arrival = goal_arrival({"area": named.pop(), "goal": goal})
    if abs(arrival.headline_m - float(goal["success_radius_m"])) > 1e-9:
        raise Refused(f"{area}: a goal's radius ({goal['success_radius_m']} m) is not its area's headline zone "
                      f"({arrival.headline_m} m)")
    return arrival


def at_edge(points: np.ndarray, bounds, step: float) -> bool:
    """Whether any of the points lies within one grid step of the grid's bounds."""
    if not len(points):
        return False
    x0, y0, x1, y1 = bounds
    return bool(((points[:, 0] <= x0 + step) | (points[:, 0] >= x1 - step)
                 | (points[:, 1] <= y0 + step) | (points[:, 1] >= y1 - step)).any())


def mark_ground(mark, uv: np.ndarray) -> np.ndarray:
    """Which of the ground is told inside the mark; none inside: the ground told within ``T_PX`` of it, or the
    nearest (a mark drawn over the thing itself: the ground at its edge)."""
    import shapely
    from shapely import contains_xy
    inside = contains_xy(mark, uv[:, 0], uv[:, 1])
    if not inside.any():
        e = shapely.distance(mark, shapely.points(uv))
        inside = e <= max(T_PX, float(e.min()))
    return inside


def node_ground(uv: np.ndarray, q) -> Tuple[np.ndarray, float]:
    """(which of the ground is told at the map point ``q``: within ``T_PX`` of it, or the nearest; how far the
    nearest told ground is from it, in px)."""
    off = np.hypot(uv[:, 0] - q[0], uv[:, 1] - q[1])
    return (off <= T_PX if (off <= T_PX).any() else off == off.min()), float(off.min())


def nearest_ground(G: np.ndarray, xy, step: float) -> np.ndarray:
    """Which of the standable grid points are the ground nearest a place: within one grid step of the least
    distance to it."""
    off = np.hypot(G[:, 0] - xy[0], G[:, 1] - xy[1])
    return off <= off.min() + step


def judge(area: str, level: str, goal: dict) -> dict:
    """Rule 1's, rule 3's and rule 6's fields of one goal on one level (module text)."""
    from shapely import contains_xy
    from shapely.geometry import Point
    outdoor = area in OUTDOOR
    r, zone = float(goal["success_radius_m"]), goal_zone(goal)
    arrival = arrival_of(area, goal)                     # the scorer's own test, with the row's walls (indoors)
    walls = arrival.walls
    mark, kinds = mark_of(area, level, str(goal["destination_id"]))
    ends = end_nodes(area, level, goal)
    d = drawing(area, level)
    own = [tuple(float(c) for c in d.frac_to_world(*e["frac"])) for e in ends or []] if d.plain else []
    margin, grown, clipped, icon_alone = GRID[outdoor][1], 0, False, False
    while d.plain:       # one map point, one place: a grid round the goal's things, grown while ground a measure
        G, uv, dZ, step, bounds = told_ground(area, level, mark, zone, front_points(goal),    # uses lies at its edge
                                              [e["px"] for e in ends or []], margin)
        icon_alone = mark is not None and "icon" in kinds and not contains_xy(mark, uv[:, 0], uv[:, 1]).any()
        in_mark = None if mark is None or icon_alone else mark_ground(mark, uv)
        told = [node_ground(uv, e["px"]) for e in ends or []]
        asked = []                                       # per end: which ground the arrival test is asked of
        for k, e in enumerate(ends or []):
            if standable(area, np.asarray([own[k]], float))[0]:
                asked.append(None)                       # the node's own place
            else:
                asked.append(nearest_ground(G, own[k], step))
        used = np.zeros(len(G), bool)
        for m in [in_mark, *asked]:
            if m is not None:
                used |= m
        clipped = at_edge(G[used], bounds, step)
        if not clipped or grown == GROW_MAX:
            break
        margin, grown = margin * 2, grown + 1
    if not d.plain:                                      # a sketch: the whole area's ground, told once per level
        import shapely
        G, uv, step = whole_ground(area, level)
        dZ = np.asarray(shapely.distance(zone, shapely.points(G)), float)
        in_mark = None if mark is None else mark_ground(mark, uv)
        told = [node_ground(uv, e["px"]) for e in ends or []]
        asked = [t[0] for t in told]
        margin = None
    out = {"r": r, "text": "none" if ends is None else ("no place" if not ends else "ok"),
           "rule3_least_m": None, "rule3_node_m": None, "rule6_node": None, "asked_at": None, "rule3_n_pts": None,
           "rule3_arriving_share": None, "rule3_far_share": None, "grid_margin_m": margin,
           "grid_clipped": "yes" if clipped else None}
    if mark is None:
        out.update(rule1_beyond_m=None, rule1="no mark")
    else:
        if icon_alone:
            c = mark.centroid
            far = float(Point(*px_to_world_warp(area, level, [[c.x, c.y]])[0]).distance(zone))
        else:
            far = float(dZ[in_mark].max())
        out.update(rule1_beyond_m=round(max(0.0, far - r), 2), rule1=rule_result(far, r, outdoor))
    if ends is None:                                     # no text of this level: not judged
        out.update(rule3_m=None, rule3="no text", node_err_px=None, rule6="no text")
        return out
    if not ends:                                         # the text holds no place of the goal: no route ends there
        out.update(rule3_m=None, rule3="fail", node_err_px=None, rule6="n/a" if walls is None else "fail")
        return out
    points = np.vstack([np.asarray([own[k]], float) if m is None else G[m] for k, m in enumerate(asked)])
    verdicts = [arrival(float(x), float(y)) for x, y in points]
    dist = np.array([v[0] for v in verdicts], float)
    far_side = np.array([v[1] == "far" for v in verdicts], bool)
    took = np.array([v[2] for v in verdicts], bool)
    if d.plain:                                          # one map point, one place: the scorer's own test, no tolerance
        where = {("node" if m is None else "nearest ground") for m in asked}
        out["asked_at"] = where.pop() if len(where) == 1 else "node, nearest ground"
        rule3, digits = ("fail" if float(dist.max()) > r else "ok"), 4
        at_node = [arrival(x, y) for x, y in own]        # the node's own place, standable or not
        out["rule3_node_m"] = round(max(float(v[0]) for v in at_node), 4)
        if walls is not None:
            sides = [v[1] for v in at_node]
            out["rule6_node"] = "far" if "far" in sides else ("beyond r" if None in sides else "own")
    else:                                                # a sketch: the ground told at the node, sampled
        out["asked_at"] = "told ground"
        rule3, digits = rule_result(float(dist.max()), r, outdoor), 2
    out.update(rule3_m=round(float(dist.max()), digits), rule3=rule3,
               node_err_px=round(max(t[1] for t in told), 1),
               rule6="n/a" if walls is None else ("fail" if far_side.any() else "ok"),
               rule3_least_m=round(float(dist.min()), digits), rule3_n_pts=int(len(points)),
               rule3_arriving_share=round(float(took.mean()), 3), rule3_far_share=round(float(far_side.mean()), 3))
    return out


def trip_out(per_level: Sequence[dict]) -> bool:
    """Whether the rules put a trip out (``trip_set.OUT_LEVELS``): a rule failing on an exact map, L0 or L1."""
    from mapnav_runner import trip_set
    return any(p[rule] == "fail" for rule in trip_set.RULES for p in per_level
               if p["level"] in trip_set.OUT_LEVELS[rule])


# ----- what ran -------------------------------------------------------------------------------------------------------
def _git(*args: str) -> str:
    """git in the checkout, with ``--no-optional-locks``: ``git status`` (``head_of``) then never writes the index."""
    done = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), *args], capture_output=True, text=True)
    if done.returncode:
        raise Refused(f"git {' '.join(args[:2])} failed in {REPO} (a judgment names its commit: run it from a clone)")
    return done.stdout.strip()


def loaded_modules() -> Dict[str, str]:
    """{module: file} of every loaded module of ours; refused when one of them is not this checkout's."""
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and name.split(".")[0] in OURS:
            out[name] = str(Path(f).resolve())
    outside = sorted(n for n, f in out.items() if REPO not in Path(f).parents)
    if outside:
        raise Refused(f"modules of ours were loaded from outside {REPO}: {', '.join(outside[:5])}")
    return out


def texts_commit(areas: Sequence[str]) -> str:
    """The last commit that changed one of the pinned texts' entries (the texts the judgment read)."""
    dirs = set()
    for a in areas:
        for level in LEVELS:
            p = level_files(a, level).get("parse")
            if p is None:
                raise Refused(f"{a} {level}: no drawn text is pinned")
            p = Path(p).resolve()
            if REPO not in p.parents:
                raise Refused(f"{a} {level}: its pinned text is not a file of this checkout ({p})")
            dirs.add(str(p.parent.relative_to(REPO)))
    return _git("log", "-1", "--format=%H", "--", *sorted(dirs))


def head_of(area: str) -> dict:
    """What an area's table was made by and on (its first line, JSON): the commit, how many files differ from it
    (changed, or not tracked: this script too must be the commit's), the rows by ``trip_set.judged_rows_sha256``, the
    texts' commit, each level's text, marks file and drawing."""
    from mapnav_runner import trip_set
    from mapnav_runner import truth
    levels = {}
    for level in LEVELS:
        lf, d = level_files(area, level), drawing(area, level)
        bw = getattr(d, "built_with", None)
        built = dict((bw() if callable(bw) else bw) or {})
        marks = lf.get("marks")
        has = bool(marks) and Path(marks).is_file()
        if has and not (built.get("marks", 0) > 0 and built.get("pairs", 0) > 0):
            raise Refused(f"{area} {level} has a marks file, but its drawing holds {built.get('marks')} marks and "
                          f"{built.get('pairs')} pairs")
        levels[level] = {"text_sha256": _sha(lf["parse"]) if lf.get("parse") else None,
                         "marks_sha256": _sha(marks) if has else None,
                         "drawing": {k: built.get(k) for k in ("labels", "marks", "landmarks", "body", "r0_m",
                                                               "pairs", "ways_plain", "plain")}}
    return {"commit": _git("rev-parse", "HEAD"),
            "changed": sum(1 for ln in _git("status", "--porcelain").split("\n") if ln.strip()),   # also a file
                                                                                                # git does not track
            "rows_sha256": trip_set.judged_rows_sha256(Path(truth.files(f"ml{area}", SPLIT)["episodes"]).read_bytes()),
            "texts": texts_commit([area]), "levels": levels}


# ----- measure --------------------------------------------------------------------------------------------------------
def measure_area(area: str) -> List[dict]:
    """Every trip of the area on every level: the table's rows."""
    keys, done, out = goal_keys(area), {}, []
    for s in slots(area):
        trip, per = f"{area}-{s:04d}", []
        goals = {str(rows(area)[(s, level)]["goal"]["destination_id"]) for level in LEVELS}
        if len(goals) != 1:
            raise Refused(f"{trip}: its levels' rows name {len(goals)} goals")
        for level in LEVELS:
            row = rows(area)[(s, level)]
            key = (level, json.dumps(row["goal"], sort_keys=True))
            if key not in done:
                done[key] = judge(area, level, row["goal"])
            j = dict(done[key])
            joined = route_joined(area, level, row)             # per trip: it depends on the trip's start
            if joined["joined"] == "no":                        # no route from the start to the goal's place
                j["rule3"] = "fail"
            j.update(joined, request_name_in_text=request_name_in_text(area, level, row))
            bad = [k for k in ("rule1", "rule3", "rule6") if j[k] not in ("ok", "n/a", "no text")]
            per.append({"trip": trip, "goal": keys[goals.copy().pop()], "level": level, **j,
                        "verdict": "ok" if not bad else " ".join(bad)})
        verdict = "out" if trip_out(per) else "in"
        out += [{**p, "trip_verdict": verdict} for p in per]
    return out


def write_area(outdir: Path, area: str) -> Path:
    recs, head = measure_area(area), head_of(area)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"imports_{area}.json").write_text(json.dumps(loaded_modules(), indent=0, sort_keys=True) + "\n",
                                                 encoding="utf-8")
    path = outdir / f"final_check_{area}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write("# " + json.dumps(head, sort_keys=True) + "\n")
        w = csv.DictWriter(f, fieldnames=list(FIELDS))
        w.writeheader()
        w.writerows({k: ("" if r.get(k) is None else r[k]) for k in FIELDS} for r in recs)
    return path


# ----- the tables read again, and the judgment ------------------------------------------------------------------------
def read_area(outdir: Path, area: str) -> Tuple[dict, List[dict]]:
    path = Path(outdir) / f"final_check_{area}.csv"
    if not path.is_file():
        raise Refused(f"no table of {area} in {outdir}")
    data = path.read_bytes()
    first, _, rest = data.decode("utf-8").partition("\n")
    if not first.startswith("# "):
        raise Refused(f"{path}: its first line does not say what made it")
    return {**json.loads(first[2:]), "table_sha256": hashlib.sha256(data).hexdigest()}, \
        list(csv.DictReader(io.StringIO(rest, newline="")))


def read_walks(path: Optional[Path], text: Optional[str] = None) -> Dict[str, Tuple[str, str, str]]:
    """{trip: ("arrived" or "failed", the commit it ran on, the rows it ran on)} of a walks file (``text``: the
    file's text as the table command read it once, under the lock; None: the file is read here) (JSON lines:
    ``trip``, ``arrived``, ``within_cap``, ``status``, ``own_venv``, ``commit``, ``rows_sha256``). A walk counts only
    when it completed in its own interpreter, names the full id of the commit it ran on (``walks_record`` holds each
    such commit to the tables') and names its area's rows as it read them from the store at the walk
    (``trip_set.judged_rows_sha256`` of the rows file: ``assemble`` holds it to the tables' rows; a manifest's pin
    of the rows cannot do that, since it moves when the marks alone are drawn again). It arrived when the scorer's
    own arrival rule held at its end within the trip's walk cap. A trip with two walks is refused.

    A line the lead's ruling wrote (``ruled_failed``: the walks program's ``--failed``) is the one exception to
    "completed": it says "did not arrive" (``arrived`` false), names the lead's words (``why``) and the status its
    run's record gives; its ``within_cap`` may be null (the record does not say how far the walk went). Its verdict
    is "failed"; ``walks_held`` holds it to the folders and to the ruling in the tries file."""
    out: Dict[str, Tuple[str, str, str]] = {}
    if path is None:
        return out
    for n, line in enumerate((Path(path).read_text(encoding="utf-8") if text is None else text).split("\n"), 1):
        if not line.strip():
            continue
        try:
            w = json.loads(line)
        except ValueError:
            w = None
        if not isinstance(w, dict):
            raise Refused(f"{path} line {n} is no whole JSON line (a write that was cut?): a walks file with such a "
                          "line is not read")
        trip = str(w.get("trip"))
        if trip in out:
            raise Refused(f"{path} line {n}: a second walk of {trip}")
        ruled = w.get("ruled_failed", False)
        if not isinstance(ruled, bool):
            raise Refused(f"{path} line {n}: the walk of {trip} names ruled_failed that is not true or false")
        if ruled:
            if w.get("arrived") is not False or w.get("within_cap") not in (True, False, None) \
                    or not isinstance(w.get("why"), str) or not w["why"].strip() or w.get("own_venv") is not True:
                raise Refused(f"{path} line {n}: the walk of {trip} is ruled failed, and its line does not say \"did "
                              "not arrive\" with the lead's words (why)")
        elif w.get("own_venv") is not True or w.get("status") != "COMPLETED":
            raise Refused(f"{path} line {n}: the walk of {trip} did not complete in its own interpreter")
        commit = w.get("commit")
        if not (isinstance(commit, str) and len(commit) == FULL_COMMIT_LEN and set(commit) <= set("0123456789abcdef")):
            raise Refused(f"{path} line {n}: the walk of {trip} does not name the full id of the commit it ran on")
        rows_sha = w.get("rows_sha256")
        if not (isinstance(rows_sha, str) and re.fullmatch(r"[0-9a-f]{64}", rows_sha)):
            raise Refused(f"{path} line {n}: the walk of {trip} does not name the rows it ran on (rows_sha256: "
                          "trip_set.judged_rows_sha256 of its area's rows file in the store)")
        if not isinstance(w.get("arrived"), bool) or not (isinstance(w.get("within_cap"), bool) or ruled):
            raise Refused(f"{path} line {n}: the walk of {trip} does not say whether it arrived within its cap")
        out[trip] = ("arrived" if w["arrived"] and w["within_cap"] else "failed", commit, rows_sha)
    return out


def ruled_failed(path: Optional[Path]) -> Dict[str, str]:
    """{trip: the lead's words} of the walks file's lines that the lead's ruling wrote (``ruled_failed``: no verdict
    of a walk, the lead's ruling that it failed): the table and summary commands show these trips apart."""
    if path is None:
        return {}
    read_walks(path)                                   # the file as a whole is read first
    out = {}
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        w = json.loads(line) if line.strip() else {}
        if w.get("ruled_failed") is True:
            out[str(w.get("trip"))] = w["why"]
    return out


def assemble(tables: Dict[str, Tuple[dict, List[dict]]], walks: Dict[str, Tuple[str, str, str]], *, store: str,
             import_log: str, texts: Optional[str] = None, strict: bool = True) -> dict:
    """The judgment table (``trip_set.JUDGMENT_SCHEMA``) from the six areas' tables and the walks (``read_walks``:
    each with the commit it ran on, which the table names per trip and together, and with the rows it ran on, which
    must be the rows its area's table judges: a walk of rows drawn again since is no walk of these). Every result
    must be one the schema takes (a level with no mark of the goal or no text stops the judgment: the lead of the
    repair rules on it, the page). ``strict``: the tables must be of one commit with no tracked file changed and no
    grid cut off (the ``summary`` command shows a draft without it). Whether the judgment is final is another matter:
    no trip that passes the rules lacks a judged walk (``trip_set.unjudged_walks``).
    ``texts``: the commit that holds all the texts read (``newest``); None: the areas' tables must name one and the
    same."""
    from mapnav_runner import trip_set
    if sorted(tables) != sorted(AREAS):
        raise Refused(f"a judgment needs the tables of all six areas, not {sorted(tables)}")
    heads = {a: h for a, (h, _) in tables.items()}
    commits, named = {h["commit"] for h in heads.values()}, {h["texts"] for h in heads.values()}
    if texts is None:
        if strict and len(named) != 1:
            raise Refused(f"the areas' texts are of {len(named)} commits: name the commit that holds them all")
        texts = sorted(named)[0]
    if strict and (len(commits) != 1 or any(h["changed"] for h in heads.values())):
        raise Refused(f"the tables are of {len(commits)} commits, or of a checkout with tracked files changed")
    trips: Dict[str, dict] = {}
    for a in AREAS:
        for r in tables[a][1]:
            bad = [k for k in trip_set.RULES if r[k] not in trip_set.RESULTS[k]]
            if bad:
                raise Refused(f"{r['trip']} {r['level']}: {', '.join(f'{k} is {r[k]!r}' for k in bad)}: the judgment "
                              "takes no such result")
            if strict and r.get("grid_clipped"):
                raise Refused(f"{r['trip']} {r['level']}: its grid was still cut off at its largest: the measure is "
                              "not complete")
            walk = walks.get(r["trip"]) or (None, None, None)
            t = trips.setdefault(r["trip"], {"free_walk": walk[0], "walk_commit": walk[1], "goal": r["goal"],
                                             "levels": {}})
            t["levels"][r["level"]] = {k: r[k] for k in trip_set.RULES}
    unknown = sorted(set(walks) - set(trips))
    if unknown:
        raise Refused(f"walks of trips the tables do not hold: {', '.join(unknown[:6])}")
    other = sorted(t for t, (_, _, rows_sha) in walks.items() if rows_sha != heads[trip_set.area(t)]["rows_sha256"])
    if other:
        raise Refused(f"walks that ran on other rows than the tables judge: {', '.join(other[:6])}"
                      f"{f', and {len(other) - 6} more' if len(other) > 6 else ''} (the walk's rows_sha256 is not its "
                      "area's table's): rows drawn again since a walk put that walk out")
    doc = {"schema": trip_set.JUDGMENT_SCHEMA, "head": sorted(commits)[0],
           "walks_heads": sorted({c for _, c, _ in walks.values()}), "texts": texts, "store": store,
           "rows": {f"ml{a}": heads[a]["rows_sha256"] for a in AREAS},
           "tables": {f"ml{a}": heads[a]["table_sha256"] for a in AREAS}, "import_log": import_log,
           "decision": DECISION, "trips": {t: trips[t] for t in sorted(trips, key=lambda t: (trip_set.area(t),
                                                                                                trip_set.slot(t)))}}
    problems = trip_set.judgment_problems(doc)
    if problems:
        raise Refused("the judgment table is refused: " + "; ".join(problems))
    return doc


def newest(commits: Sequence[str]) -> str:
    """The one of ``commits`` that has all the others in its history; refused when there is none."""
    for c in sorted(set(commits)):
        if all(subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", o, c]).returncode == 0
               for o in set(commits)):
            return c
    raise Refused(f"no one of the commits {sorted(set(commits))} holds all the others")


def _trip_set():
    from mapnav_runner import trip_set
    return trip_set


def decides_a_walk(path: str) -> bool:
    """``trip_set.decides_a_walk``: whether a difference in the checkout's file ``path`` puts a free walk out."""
    return _trip_set().decides_a_walk(path)


def manifest_moved(path: str, a: str, b: str) -> List[str]:
    """``trip_set.manifest_moved`` in this checkout: the keys in which an area's manifest differs between two
    commits, but for its marks and its rows file's hash."""
    return _trip_set().manifest_moved(REPO, path, a, b)


def changed_between(c: str, head: str) -> Tuple[List[str], List[str]]:
    """``trip_set.changed_between`` in this checkout: (every file that differs between the two commits, those of
    them that may decide a walk)."""
    try:
        return _trip_set().changed_between(REPO, c, head)
    except ValueError as exc:
        raise Refused(str(exc))


def one_history(a: str, b: str) -> bool:
    """``trip_set.one_history`` in this checkout: whether one of the two commits is the other or in its history."""
    return _trip_set().one_history(REPO, a, b)


def walks_record(walks_file: Path, commits: Sequence[str], head: str, data: Optional[bytes] = None) -> dict:
    """What the import record keeps of the walks: their file by sha256 (of ``data``, the file's bytes as the table
    command read them once, under the lock; None: the file is read here), the tables' commit and, for every commit a
    walk ran on, the files that differ between it and the tables'. Refused: a walk's commit that is neither the
    tables', nor in its history, nor has it in its own (``one_history``: the second draw comes between the tables
    and the walks, so an official walk names a later commit than the tables; a commit of another branch is none of
    the three), and a difference in any file that may decide a walk (``decides_a_walk``: every file but the
    documents, the tests, the analysis and the clean round's own; a manifest in more than its rows' pin and its
    marks, ``manifest_moved``): such walks are not this code's."""
    changed_since = {}
    for c in sorted(set(commits)):
        if not one_history(c, head):
            raise Refused(f"a walk's commit {c[:12]} and the tables' commit {head[:12]} are not of one history: "
                          "neither holds the other")
        changed, own = changed_between(c, head)
        if own:
            raise Refused(f"files that may decide a walk differ between the walk's commit {c[:12]} and the tables': "
                          f"{', '.join(own[:12])}{f', and {len(own) - 12} more' if len(own) > 12 else ''}")
        changed_since[c] = changed
    return {"walks_sha256": _sha(walks_file) if data is None else hashlib.sha256(data).hexdigest(), "head": head,
            "changed_since": changed_since}


def _walks():
    """``scripts/clean_round_walks.py``, the program beside this one that makes the free walks, loaded once in a
    process: how it reads a run folder (``reading``) is the one reading of both programs."""
    path = Path(__file__).resolve().with_name("clean_round_walks.py")
    for module in list(sys.modules.values()):
        origin = getattr(module, "__file__", None)
        if origin and Path(origin).resolve() == path:
            return module
    name = "clean_round_judgment_beside_clean_round_walks"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def walks_held(walks_file: Optional[Path], experiments: Path, store, head: str, trips: Sequence[str],
               tables: Optional[Path] = None, text: Optional[str] = None,
               table_sha256: Optional[Dict[str, str]] = None) -> dict:
    """Every line of the walks file held to its run's record, and every trip of ``trips`` to its run folders
    (``<experiments>/runs/oracle_route/``), read as the program that makes the walks reads them
    (``clean_round_walks.readings``). ``head`` is the tables' commit. ``text`` and ``table_sha256``: the walks file's
    text and the six tables by sha256 ({"ml<AREA>": sha256}) as the table command read them once, under the
    experiments folder's lock (``main``), so that the judgment and its import record are made from one reading;
    None: they are read here. A walks file with two lines of one trip is refused (``clean_round_walks.lines_by_trip``,
    as ``compare`` reads a walks file).

    The walks are held to the walks marker beside the tables (``tables``/walks_marker.json, written by the first walks
    command): it must name these six tables by sha256 (``read_area``'s ``table_sha256``), ``experiments`` must be the
    experiments folder it names and ``store`` its store, its machine profile must be there with the sha256 it names,
    every line must name that experiments folder, and a run must be made as the walks program makes it with the
    marker's profile (its whole config, ``clean_round_walks.cell_problems``). A walks file without a marker beside the
    tables is refused. A copy of the tables in another folder carries no marker, or one of its own: the import record
    names the marker by sha256, with its experiments folder and the tables' sha256, and the frozen plan pins that
    sha256.

    The folders are read with the commit the marker names (the first walks command's): a run is the walks' code when
    its commit is that one, or of one history with it with no file that may decide a walk changed between them
    (``clean_round_walks.Code``), whatever this checkout's history holds. The marker's commit must be the tables'
    code that way, and so must every line's commit (``walks_record`` holds each line's commit to the tables' as
    well: no file that may decide a walk differs). This checkout plans the configs the runs are held to, so its own
    commit must pass the same gate against the tables' commit: the tables' commit, or a later one of its history with
    no such file changed. The configs are planned with the marks of the final draw lifted (``marks_lifted``): a walk
    of a trip the draw marked since is held to the config of its run as the walks program planned it; nothing is
    started. A line is taken only when

    - the folder it names is there and is a run of its trip by this code: a full comparison run of the walker on
      the trip's L0 row, in the base world, from the start the row names in the store now, with the walk cap the cap
      table gives the row, and its record is the one its run sealed (the runner's manifest);
    - that run completed as a sealed run with a verdict, and no run of the trip before it did (a trip is walked
      once: its first completed walk counts, arrived or not; first by the start the runs' own records give); a run
      the walker's own time limit (or the runner's) ended is no verdict: the lead rules on it;
    - it says what the record says: the commit, arrived or not, the cap, within the cap or not, the experiments
      folder, the method's own time and its limit;
    - it names every run folder of the trip before that one (``earlier``: an ending the lead ruled on, a try that
      ended for a technical cause, a try the simulator had no room for, a folder without a record), and names no
      folder that is not there;
    - it names as answered by the lead's ruling (``answered``) every folder before its walk whose ending waits for
      that ruling (a folder without a record among them), and no folder that is not before it;
    - every folder it names as answered is answered by a ruling of the lead for its trip in the tries file beside
      the walks file (``attempts.jsonl``: in the ``answers`` of a row of kind "again", the walks program's
      ``--again``, or "failed", its ``--failed``; ``clean_round_walks.answered``). The walks program writes that row
      before the line. A line that names no folder as answered needs no row.

    A line the lead's ruling wrote (``ruled_failed``, the walks program's ``--failed``) is taken only when the trip
    has no run with a verdict, the folder it names is the trip's last run folder and an ending the lead rules on, of
    this code with a sealed record, not ended by a time limit, and whose record does not say that the scorer counted
    an arrival (``clean_round_walks.arrival_counted``: the ruling for such a walk is ``--again``), at least two such
    endings of the trip lie up to it, it says "did not arrive" and what that record says, it names the folders before
    it and answers those that wait as any line does, and the tries file beside the walks file holds the lead's ruling
    (kind "failed") of that run with the same words.

    Refused as well: a trip of ``trips`` without a line whose completed walk is on disk (a line taken out of the
    file), and a line of a trip not in ``trips``. Run folders of a trip after its walk are counted and never read as
    a second walk. So these are refused here, whatever folder the walks file was written in: a line that does not say
    what its run's record says, a walk made again after a first one, a first walk dropped, a run made under other
    conditions, an edited record whose seal was not made again, a line that passes over an ending waiting for the
    lead with no ruling of the lead for it in the tries file, a ruled line without its ruling there or over a walk
    the scorer counted as arrived, and two lines of one trip. Not seen here: a record edited and sealed again (it
    reads as what it says now; the walks program's ``compare`` of the old walks file with one written again from the
    folders shows it), and a line and a tries row written by hand that are what the walks program would write from
    the folders (they then say what the folders say). The walks of an area must all name one scene (the world and
    the stage their records name). Returns what the import record keeps: the experiments folder, the marker and its
    sha256, the tables' sha256 it names, the commit the folders were read with and the one that planned the
    configs; for every walk its run, the sha256 of its record and how many other run folders of its trip lie before
    and after it; the trips the lead ruled failed; and every area's scene."""
    W = _walks()
    experiments = Path(experiments)
    if not (experiments / "runs").is_dir():
        raise Refused(f"--runs {experiments}: no folder of runs there (name the experiments folder of the machine "
                      "profile the walks were made with)")
    if not Path(store).is_dir():
        raise Refused(f"--store {store}: no such folder (name the sealed areas folder the walks read, as their "
                      "machine profile names it)")
    own = _git("rev-parse", "HEAD")
    if own != head and (subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", head, own]).returncode
                        or changed_between(head, own)[1]):
        raise Refused(f"this checkout's commit {own[:12]} is not the tables' commit {head[:12]}, nor a later one of "
                      "its history in which no file that may decide a walk differs: it cannot read their walks")
    try:
        lines = W.lines_by_trip(walks_file, text) if walks_file is not None else {}
        mark = W.read_marker(tables) if tables is not None else None
        where = Path(tables) / W.MARKER if tables is not None else "beside the tables"
        if mark is None:
            raise Refused(f"no walks marker {where}: the first walks command writes it, and the walks are held to the "
                          "one experiments folder it names")
        given = dict(table_sha256) if table_sha256 is not None else \
            {f"ml{a}": read_area(tables, a)[0]["table_sha256"] for a in AREAS}
        if mark["tables"] != given:
            odd = sorted(k for k in given if mark["tables"].get(k) != given[k])
            raise Refused(f"the walks marker {where} names other tables than these ({', '.join(odd)} differ by "
                          "sha256): its walks are walks of the tables it names")
        if os.path.realpath(experiments) != mark["experiments"]:
            raise Refused(f"--runs {experiments} is not the experiments folder the walks were made under "
                          f"({mark['experiments']}, the walks marker {where}): a trip is walked once, in that folder")
        if os.path.realpath(store) != mark["store"]:
            raise Refused(f"--store {store} is not the store the walks read ({mark['store']}, the walks marker "
                          f"{where})")
        profile = mark["profile"]
        if not Path(profile).is_file() or W.sha256_file(profile) != mark["profile_sha256"]:
            raise Refused(f"the machine profile the walks were made with ({profile}, the walks marker {where}) is not "
                          "there as it was: their runs cannot be held to what the walks program gave the runner")
        code = W.Code(mark["commit"])
        if not code.same(head):
            raise Refused(f"the walks marker's commit {mark['commit'][:12]} is not the tables' code (commit "
                          f"{head[:12]}): not of one history with it, or a file that may decide a walk differs")
        foreign = sorted(t for t, w in lines.items() if not code.same(w.get("commit")))
        if foreign:
            raise Refused(f"lines that name a commit that is not the walks marker's code ({', '.join(foreign[:6])}): "
                          "a walk is held to the code the marker names")
        rulings = [x for x in W.lines_of(Path(walks_file).with_name("attempts.jsonl"))
                   if x.get("kind") == "failed"] if walks_file is not None else []
        kept, problems, scenes, failed = {}, [], {}, {}
        with W.marks_lifted():
            for trip in trips:
                cell = W.walk_cell(trip, Path(store))
                mine = [r for r in W.readings(experiments, cell, code, profile) if r["kind"] != "other"]
                done, line = [r for r in mine if r["kind"] == "run"], lines.get(trip)
                if line is None:
                    if done:
                        problems.append(f"{trip}: its completed walk {done[0]['run']} is on disk and the walks file "
                                        "has no line of it")
                    continue
                named = [r for r in mine if r["run"] == line.get("run")]
                if not named:
                    problems.append(f"{trip}: the run its line names ({line.get('run')}) is no run folder of this trip "
                                    "by this code there")
                    continue
                r = named[0]
                ruled = line.get("ruled_failed") is True
                if ruled:
                    why = ruled_problem(W, trip, line, r, mine, rulings)
                    if why:
                        problems.append(f"{trip}: its line is ruled failed, but {why}")
                        continue
                elif r["kind"] != "run":
                    problems.append(f"{trip}: the run its line names ({r['run']}) is no completed sealed walk "
                                    f"({r['why']})")
                    continue
                elif done[0]["run"] != r["run"]:
                    problems.append(f"{trip}: its line names the run {r['run']}, but the trip's first completed walk "
                                    f"is {done[0]['run']}: a trip is walked once, and its first walk counts")
                    continue
                differs = [k for k, v in record_says(r["report"], mark["experiments"], ruled).items()
                           if line.get(k, _NONE) != v]
                if differs:
                    problems.append(f"{trip}: its line does not say what its run's record says ({', '.join(differs)})")
                    continue
                at = mine.index(r)
                before = sorted(x["run"] for x in mine[:at])
                told = sorted(str(e.get("run")) for e in line.get("earlier") or [] if isinstance(e, dict))
                if told != before:
                    odd = sorted(set(told) ^ set(before))
                    problems.append(f"{trip}: its line names {len(told)} run folders before its walk and {len(before)} "
                                    f"are there ({', '.join(odd[:4])}): a line names every earlier run of its trip")
                    continue
                waiting = {x["run"] for x in mine[:at] if x["kind"] in ("ruling", "open")}
                answered = {str(x) for x in line.get("answered") or []}
                if not waiting <= answered or not answered <= set(before):
                    odd = sorted((waiting - answered) | (answered - set(before)))
                    problems.append(f"{trip}: before its walk lie run folders whose ending waits for the lead's "
                                    "ruling, and its line does not name them as answered, or it names others "
                                    f"({', '.join(odd[:4])}): a walk counts only after the lead ruled on every such "
                                    "ending before it")
                    continue
                unruled = sorted(answered - W.answered(Path(walks_file).parent, trip))
                if unruled:                 # the walks program writes the lead's ruling in its tries file first
                    problems.append(f"{trip}: its line names as answered by the lead's ruling run folders that no "
                                    "ruling of the lead (kind again or failed) in the tries file beside the walks file "
                                    f"answers ({', '.join(unruled[:4])}): a walk counts after such an ending only when "
                                    "the lead's ruling on it is kept there")
                    continue
                kept[trip] = {"run": r["run"], "report_sha256": _sha(experiments / "runs" / W.WALKER / r["run"]
                                                                     / "report.json"),
                              "earlier": len(before), "later": len(mine) - len(before) - 1}
                if ruled:
                    failed[trip] = line["why"]
                    kept[trip]["ruled_failed"] = True
                scene = ((r["report"].get("row_identity") or {}).get("world_sha256"),
                         (r["report"].get("loaded_identity") or {}).get("stage_sha256"))
                scenes.setdefault(cell.episode.split("-")[0], {}).setdefault(scene, []).append(trip)
        for area, seen in sorted(scenes.items()):
            if len(seen) != 1 or None in next(iter(seen)):
                problems.append(f"{area}: its walks ran in {len(seen)} scenes, or name none (world and stage as the "
                                "records name them): the walks of an area are of one scene")
        other = sorted(t for t in set(lines) - set(trips))
        if other:
            problems.append(f"lines of trips that are not walked by the tables ({', '.join(other[:6])})")
    except Refused:
        raise
    except SystemExit as exc:               # the walks program's own refusal (a cut line, a row without a start)
        raise Refused(str(exc))
    if problems:
        more = f"; and {len(problems) - 8} more" if len(problems) > 8 else ""
        raise Refused("the walks file is not what the run folders say: " + "; ".join(problems[:8]) + more)
    return {"experiments": str(experiments), "marker": mark, "marker_sha256": _sha(Path(tables) / W.MARKER),
            "tables": dict(mark["tables"]), "read_with": mark["commit"], "planned_with": own, "walks": kept,
            "ruled_failed": failed,
            "scenes": {area: dict(zip(("world_sha256", "stage_sha256"), next(iter(seen))))
                       for area, seen in sorted(scenes.items())}}


_NONE = object()                            # a key a line does not hold


def record_says(report: dict, experiments: str, ruled: bool) -> dict:
    """What a walk's line must say, from its run's record: the commit, arrived or not, the cap, within it or not,
    the experiments folder, the status (a line the lead ruled failed: "did not arrive", the record's status, within
    the cap as far as the record says), and the method's own time against its own limit."""
    W = _walks()
    ev, caps = report.get("evaluation") or {}, (report.get("config") or {}).get("caps") or {}
    walked, cap = ev.get("path_length_m"), caps.get("max_walk_m")
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (walked, cap))
    says = {"commit": report["method_source"]["commit"], "walk_cap_m": cap, "experiments": experiments,
            "status": report.get("status"), "method_wall_s": W.method_wall(report),
            "method_max_wall_s": W.method_limit(report)}
    if ruled:
        return {**says, "arrived": False, "within_cap": walked <= cap if numbers else None}
    return {**says, "arrived": ev["success"], "within_cap": walked <= cap}


def ruled_problem(W, trip: str, line: dict, r: dict, mine: Sequence[dict], rulings: Sequence[dict]) -> Optional[str]:
    """Why a line the lead ruled failed (``ruled_failed``) is not taken, or None: see ``walks_held``."""
    done = [x for x in mine if x["kind"] == "run"]
    if done:
        return f"the trip has a run with a verdict ({done[0]['run']}): a walk with a verdict is never ruled failed"
    if r["kind"] != "ruling" or not r["own"]:
        return f"the run it names ({r['run']}) is no ending of this code with a sealed record the lead rules on"
    if W.time_limit(r["report"]):
        return f"the run it names ({r['run']}) ended at a time limit: the ruling for it is --again"
    if W.seal_problems(r["report"]):
        return f"the run it names ({r['run']}) is no sealed run"
    if W.arrival_counted(r["report"]):
        return (f"the record of the run it names ({r['run']}) counts an arrival ({W.record_facts(r['report'])}): "
                "a walk the scorer counted as arrived is never ruled \"did not arrive\"; the ruling for it is --again")
    at = mine.index(r)
    own = [x for x in mine[:at + 1] if x["kind"] == "ruling" and x["own"]]
    if len(own) < 2:
        return f"{len(own)} ending(s) of this code the lead rules on lie up to it: a walk is ruled failed after two"
    later = mine[at + 1:]               # any folder: the walks program rules on the trip's last folder alone
    if later:
        return (f"a later run folder of the trip lies after the run it names ({later[0]['run']}: {later[0]['kind']}): "
                "the ruling names the trip's last one")
    said = [x for x in rulings if x.get("name") == trip and x.get("run") == r["run"] and x.get("why") == line["why"]]
    if not said:
        return "the tries file beside the walks file holds no ruling of the lead for that run with those words"
    return None


def import_log(outdir: Path, walks: Optional[dict] = None) -> Tuple[bytes, str]:
    """(the judging run's import record, its sha256): every area's loaded modules, as ``measure`` wrote them, and
    under "walks" what ``walks_record`` says of the walks (None: a table without walks)."""
    body = {}
    for a in AREAS:
        p = Path(outdir) / f"imports_{a}.json"
        if not p.is_file():
            raise Refused(f"no import record of {a} in {outdir}")
        body[a] = _json(p)
    if walks is not None:
        body["walks"] = dict(walks)
    data = (json.dumps(body, indent=0, sort_keys=True) + "\n").encode("utf-8")
    return data, hashlib.sha256(data).hexdigest()


def summary(doc: dict, tables: Dict[str, Tuple[dict, List[dict]]]) -> List[str]:
    """What a judgment holds, in lines: the failures by rule, the trips out, the derived set."""
    from mapnav_runner import trip_set
    recs = [r for a in AREAS for r in tables[a][1]]
    out = [f"{len(recs)} rows of {len(doc['trips'])} trips; commit {doc['head'][:8]}, texts {doc['texts'][:8]}"]
    for rule in trip_set.RULES:
        fails = [f"{r['trip']} {r['level']}" for r in recs if r[rule] == "fail"]
        out.append(f"{rule} fails on {len(fails)} rows: {', '.join(fails)}")
    why = trip_set.trip_reasons(doc)
    put_out = [t for t, td in doc["trips"].items() if not trip_set.rules_verdict(td["levels"])[0]]
    out.append(f"trips the rules put out: {len(put_out)}: {', '.join(put_out)}")
    chosen = trip_set.derived_trip_set(doc)
    out.append(f"the derived set: {len(chosen)} trips over {len({doc['trips'][t]['goal'] for t in chosen})} goals: "
               f"{', '.join(chosen)}")
    out.append(f"walks not judged among the trips that pass the rules: {len(trip_set.unjudged_walks(doc))}")
    sound, strict = trip_set.mark_sound_cells(doc), set(trip_set.strict_trips(doc))
    out.append(f"the analysis' subsets over the derived set: the mark is sound on "
               f"{sum((t, L) in sound for t in chosen for L in LEVELS)} of {len(chosen) * len(LEVELS)} cells; the "
               f"strict subset holds {len([t for t in chosen if t in strict])} trips: "
               f"{', '.join(t for t in chosen if t in strict)}")
    asked = {}
    for r in recs:
        asked[r.get("asked_at") or "not asked"] = asked.get(r.get("asked_at") or "not asked", 0) + 1
    out.append("rules 3 and 6 were asked at: " + ", ".join(f"{k} {n}" for k, n in sorted(asked.items()))
               + f"; rows whose grid still touched its edge: {sum(1 for r in recs if r.get('grid_clipped'))}")
    out += [f"{t}\t{doc['trips'][t]['goal']}\t{why[t]}" for t in doc["trips"]]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The clean round's final check and its judgment table "
                                             "(docs/CLEAN_ROUND_TRIP_SET.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("out", type=Path)
    m.add_argument("areas", nargs="+", choices=AREAS)
    s = sub.add_parser("summary")
    s.add_argument("out", type=Path)
    s.add_argument("--walks", type=Path)
    t = sub.add_parser("table")
    t.add_argument("out", type=Path)
    t.add_argument("--walks", type=Path, help="the walks file (not with --rules-alone)")
    t.add_argument("--runs", type=Path,
                   help="the experiments folder the walks' runs were made under (the machine profile's): every line "
                        "of the walks file is held to its run's record (walks_held; not with --rules-alone)")
    t.add_argument("--store", required=True, metavar="FOLDER",
                   help="the sealed areas folder the walks read (the walks marker beside the tables names it)")
    t.add_argument("--write", type=Path, required=True)
    t.add_argument("--not-final", action="store_true",
                   help="write the judgment though trips that pass the rules have no judged walk yet: it is not final "
                        "(trip_set.unjudged_walks), and the command says so")
    t.add_argument("--rules-alone", action="store_true",
                   help="the judgment of the rules alone, before the first walks command: no walk, run folder or "
                        "walks marker is read, it is written as not final, and the second draw takes its marks "
                        "(trip_set.py marks FILE --second-draw)")
    a = ap.parse_args(argv)
    if hasattr(a, "rules_alone"):                      # the table command: its own flags alone have this one
        given = [flag for flag, v in (("--walks", a.walks), ("--runs", a.runs)) if v is not None]
        if a.rules_alone and given:
            ap.error(f"--rules-alone reads no walk: give no {' and no '.join(given)}")
        if not a.rules_alone and len(given) != 2:
            ap.error("the table command needs --walks WALKS and --runs EXPERIMENTS, or --rules-alone (the judgment of "
                     "the rules alone, before the first walks command)")
    if getattr(a, "store", None) is not None and not Path(a.store).is_dir():        # only the final command has one
        raise Refused(f"--store {a.store}: no such folder (name the sealed areas folder the walks read, as their "
                      "machine profile names it)")
    if a.cmd == "measure":
        for area in a.areas:
            print(write_area(a.out, area))
        return 0
    if a.cmd == "summary":                             # no judgment: no lock
        tables = {area: read_area(a.out, area) for area in AREAS}
        walks = read_walks(a.walks)
        print(SUMMARY_FIRST)
        doc = assemble(tables, walks, store="not a judgment: a summary", import_log="0" * 64, strict=False)
        ruled = ruled_failed(a.walks)
        if ruled:
            print(f"trips the lead ruled failed (no verdict of a walk): {', '.join(sorted(ruled))}")
        print("\n".join(summary(doc, tables)))
        return 0
    if a.rules_alone:                                  # no walk, walks file or run folder is read: no lock
        return write_rules_alone(a, {area: read_area(a.out, area) for area in AREAS})
    if not (Path(a.runs) / "runs").is_dir():
        raise Refused(f"--runs {a.runs}: no folder of runs there (name the experiments folder of the machine "
                      "profile the walks were made with)")
    lock = _walks().take_lock(a.runs)
    if lock is None:
        raise Refused(f"the walks program works under {a.runs} now (its lock {_walks().LOCK} is held): the table is "
                      "made when no walks command runs there; nothing is written")
    try:                            # the tables and the walks file are read under the lock, the walks file once
        return write_table(a, {area: read_area(a.out, area) for area in AREAS}, Path(a.walks).read_bytes())
    finally:
        lock.close()


SUMMARY_FIRST = ("this output is no judgment and is never the source of a draw: a judgment is written by the table "
                 "command alone, with every walk held to its run folders")


def write_table(a, tables: Dict[str, Tuple[dict, List[dict]]], data: bytes) -> int:
    """The table command under the experiments folder's lock (``main``): the walks held to their run folders, the
    judgment and its import record written. ``tables`` and ``data`` (the walks file's bytes) are what ``main`` read
    under the lock, each once: the judgment's verdicts, the walks file's sha256 in the import record and the lines
    ``walks_held`` holds to the run folders are all made from them, and so is the tables' check against the walks
    marker. Refused, with nothing written, while a trip that passes the rules has no judged walk
    (``trip_set.unjudged_walks``: the one meaning of a final judgment), unless ``--not-final``: the judgment is then
    written as it is, its import record says it is not final, and the command says so first."""
    trip_set = _trip_set()
    text = data.decode("utf-8")
    walks = read_walks(a.walks, text)
    heads = {h["commit"] for h, _ in tables.values()}
    if len(heads) != 1:
        raise Refused(f"the tables are of {len(heads)} commits")
    head, texts = heads.pop(), newest([h["texts"] for h, _ in tables.values()])
    record = walks_record(a.walks, [c for _, c, _ in walks.values()], head, data)
    due = trip_set.unjudged_walks(assemble(tables, {}, store=a.store, import_log="0" * 64, texts=texts))
    draft = assemble(tables, walks, store=a.store, import_log="0" * 64, texts=texts)
    unjudged = trip_set.unjudged_walks(draft)
    if unjudged and not a.not_final:
        raise Refused(f"{len(unjudged)} trips that pass the rules have no judged walk ({', '.join(unjudged[:6])}"
                      f"{f', and {len(unjudged) - 6} more' if len(unjudged) > 6 else ''}): the judgment is not final, "
                      "and nothing is written (give --not-final to write it as it is)")
    held = walks_held(a.walks, a.runs, a.store, head, due, tables=a.out, text=text,
                      table_sha256={f"ml{area}": h["table_sha256"] for area, (h, _) in tables.items()})
    record["records"] = held
    record["final"] = not unjudged
    record["unjudged_walks"] = unjudged
    log, sha = import_log(a.out, record)
    doc = assemble(tables, walks, store=a.store, import_log=sha, texts=texts)
    a.write.parent.mkdir(parents=True, exist_ok=True)
    if unjudged:
        print(f"NOT FINAL: {len(unjudged)} trips that pass the rules have no judged walk ({', '.join(unjudged)}): "
              "this judgment is not final, and the final draw does not take its marks from it")
    a.write.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    a.write.with_name(a.write.stem + "_import_log.json").write_bytes(log)
    if held["ruled_failed"]:
        print("trips the lead ruled failed (no verdict of a walk; did not arrive): "
              + "; ".join(f"{t}: {why}" for t, why in sorted(held["ruled_failed"].items())))
    print("\n".join(summary(doc, tables)[:8]))
    return 0


RULES_ALONE = ("no walk was read (no walks file, no run folder, no walks marker): the judgment of the rules alone, "
               "written before the first walks command; the second draw takes its marks (trip_set.py marks FILE "
               "--second-draw), the final draw never")


def write_rules_alone(a, tables: Dict[str, Tuple[dict, List[dict]]]) -> int:
    """``table --rules-alone``: the judgment of the rules alone, the one the second draw takes its marks from
    (``trip_set.py marks FILE --second-draw``: the marks the rules alone ask for, the ones the walks program asks
    the manifests for before the first walk, ``cell_problems``). No walk, walks file, run folder or walks marker is
    read, so it is written before the first walks command, and no lock is taken. It judges no walk: while a trip
    passes the rules it is not final, the command says so first, and its import record says so (``rules_alone``,
    ``final``, ``unjudged_walks``)."""
    trip_set = _trip_set()
    heads = {h["commit"] for h, _ in tables.values()}
    if len(heads) != 1:
        raise Refused(f"the tables are of {len(heads)} commits")
    head, texts = heads.pop(), newest([h["texts"] for h, _ in tables.values()])
    unjudged = trip_set.unjudged_walks(assemble(tables, {}, store=a.store, import_log="0" * 64, texts=texts))
    log, sha = import_log(a.out, {"rules_alone": RULES_ALONE, "head": head, "final": not unjudged,
                                  "unjudged_walks": unjudged})
    doc = assemble(tables, {}, store=a.store, import_log=sha, texts=texts)
    a.write.parent.mkdir(parents=True, exist_ok=True)
    print(f"RULES ALONE: no walk was read, and {len(unjudged)} trips that pass the rules wait for their walk: this "
          "judgment is not final; the second draw takes its marks (trip_set.py marks FILE --second-draw), the final "
          "draw never")
    a.write.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    a.write.with_name(a.write.stem + "_import_log.json").write_bytes(log)
    print("\n".join(summary(doc, tables)[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
