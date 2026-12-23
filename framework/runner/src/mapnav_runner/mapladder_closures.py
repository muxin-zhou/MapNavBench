"""A MapLadder area's closure trips (RQ3 on the Stage-1 areas, DECISIONS fw-62: the owner's "yes: move RQ3 to the
Stage-1 areas", 2026-11-23T08:25:21Z): trips that run in W0, the area as mapped (no world file), and in a closure world
W_c, W0 with one slab across a way for the whole trip (``mapnav.world/1``'s ``barriers``), each world's truth its own.

    ./mapnav area closures <A> --from FILE --pin   the record from a draft (FILE: its closures' chords and its trips): the
                                                   closure worlds' files, each closure's free floor into the area's
                                                   store, every trip's start, L* and walk cap in each world, the checks
    ./mapnav area closures <A>                     another machine: each closure's floor made again into its store, each
                                                   the pinned bytes; the record and its world files checked

THE CHORD AND THE SLAB. A closure is a chord across a way, wall to wall: its two end points (x, y), where it meets the
solid on either side, its span, the way's direction there (a unit vector along the way) and the way it closes (an
edge of M0's reading). Its slab (``slab_of``, ``SLAB_RULE``) is the chord carried ``INTO_SOLID_M`` into the solid at each
end, ``THICKNESS_M`` thick across the chord's line and ``HEIGHT_M`` tall from ``BASE_BELOW_M`` under the area's ground
level (its free floor's), so that no gap is left at its ends or under it. The silent map's patch (M_s, the decision of
23 Nov 09:40Z) is the same chord carried 0.15 m into each solid and widened along the way: the record's chord is the
one fact both read.

THE RECORD (``data/mapladder/closure_trips_<A>.json``, ``SCHEMA``; framework data, committed): ``design`` (the decision
and its rule in words), ``slab_rule``, ``ground`` (the ground level the slabs stand from), ``w0`` (the area's own free
floor by its pin: W0's truth), ``closures`` (each its id, its way, its chord, its slab, its world file by sha256 with
its world's identity, its free floor (``FLOOR_DIR/<id>`` in the area's store, pinned by its record's sha256: the area's
own floor's rule on the stage's colliders with the slab's triangles beside them, ``free_floor.make``), the ids of the
trips that use it and its checks) and ``trips`` (each its id, its slot over the area's own (the draw's given trips,
``episode_draw.given_rows``), its set (``pilot``: held out; ``test``: the frozen draw), its start node and goal, its
closure, its trip level as computed before any run (with ``level_source``) and ``worlds``: per world (``W0``, ``W_c``)
its identity, the trip's start as the draw places it, its L* (the walk on the world's free floor into the goal's
headline zone, ``free_floor.walk_length``: W0's is the row's frozen length) and the walk cap the cap table gives that
L* with the row's drawn route R (``run_config.row_walk_cap``)).

THE CHECKS (``closure_checks``: every one passes, or nothing is written): a closure holds (its slab cuts its way: on
W_c's walked part, within ``CUT_WINDOW_M`` plus half its span of the chord's middle, no walk joins the cells
``CUT_SIDE_M`` before and after the chord along the way, which W0's walked part joins) at the body's radius and at that
radius +- ``RADIUS_DELTA_M`` (floors made for the check, never pinned); each of its trips' goals is reachable in W_c at
the body's radius and at the larger one; each start is a start cell of W_c's floor too. The floors are made in
parallel (``--workers``): an area's floor takes minutes.

THE SILENT MAPS (M0^-, fw-64): a closure the draft marks ``silent`` gets a silent level of its own, ``L0s<k>`` (k its
place in the record): M0's picture with the chord's patch marked as not mapped (``mapladder_silent``: the patch rule
of M_s, the mark the coordinator's D3), written into the area's store, pinned in the manifest (``silent_levels``) and
named under ``parses`` (null until its reading, M0's pinned reading less the edges through the slab, is entered:
``mapnav_toolkit.map_parse.write_derived``); its trips' rows are drawn at it too (``given_trips``' ``levels``).

The rows. ``given_trips`` reads the record as the draw's given trips; the draw takes them only when the manifest pins
the record (``RECORD_KEY``: its episodes then pinned again with the closure rows). A run of a closure trip's row takes
its walk cap from its world's own L* (``walk_cap``), as every run does, never W0's in W_c. A run in a closure world has
its own L* in the plan (``truth_inputs``: the closure's floor, ``world_truth.plan``), so a comparison run is not refused
``WORLD_L_STAR_UNKNOWN`` for it. The plan also names the closure's geometry (``closure_geometry``: its chord as the
gate and the closed way on each side of it as a dead-end corridor), which the truth dump keeps in
``world_rung.closure`` and the scorer reads for the run's turnaround telemetry (``mapnav_eval.score.closure``).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mapnav_eval.run_config import WALK_CAP_WORLD_RULE      # a closure world's run's walk cap rule (fw-62)

from .paths import DATA, REPO

SCHEMA = "mapnav.mapladder_closures/1"
DRAFT_SCHEMA = "mapnav.mapladder_closures_draft/1"
RECORD_KEY = "closures"                 # the manifest's pin of the record (set when its episodes take the trips)
SETS = ("pilot", "test")
WORLDS_DIR = "closure_trips"            # data/mapladder/worlds/<A>/closure_trips/<id>.json
FLOOR_DIR = "truth/closure_floors"      # <store>/area_<A>/truth/closure_floors/<id>/: a closure world's free floor
INTO_SOLID_M = 0.30                     # the slab past each end of the chord, into the solid
THICKNESS_M = 0.20
HEIGHT_M = 2.50
BASE_BELOW_M = 0.05                     # its base under the ground level: no gap under it
RADIUS_DELTA_M = 0.10                   # the hold checks' radii: the body's +- this (DECISIONS: 0.05 and 0.25 m)
CUT_WINDOW_M = 5.0                      # the cut test's window round the chord's middle, beyond half its span
CUT_SIDE_M = 0.6                        # its two points, before and after the chord along the way
CLOSURE_GEOMETRY_SCHEMA = "mapnav.closure_geometry/1"      # = mapnav_eval.score.closure.SCHEMA
CORRIDOR_RULE = ("the closed way on each side of the chord, a dead end within the cut test's window: from a mouth "
                 "CUT_WINDOW_M plus half the span along the way's direction from the chord's middle to that middle, "
                 "as wide as the chord across the way's axis")
CUT_SNAP_M = 0.3                        # each to the nearest cell of the walked part within this
SLAB_RULE = (f"the chord across the way, wall to wall, carried {INTO_SOLID_M} m into the solid at each end; "
             f"{THICKNESS_M} m thick across its line, {HEIGHT_M} m tall from {BASE_BELOW_M} m under the area's ground "
             "level (mapnav_runner.mapladder_closures.slab_of)")
BARRIERS_RULE = ("RQ3 closure world (DECISIONS fw-62): one slab across a way M0's reading routes the trip by, standing "
                 "for the whole trip")
DRAFT_KEYS = ("schema", "area", "design", "closures", "trips")
DRAFT_CLOSURE_KEYS = ("id", "way", "chord")       # and, optional, ``silent``: true for a closure with a silent level
# (``L0s<k>``, k its place in the record), or that level's own name ``L0s<k>`` (a record pinned again keeps its closures'
# silent levels, maps and readings under their names when it drops a closure before them: ``draft_silent_level``)
DRAFT_TRIP_KEYS = ("slot", "set", "start", "goal", "closure", "level", "level_source")
# and, optional, ``extra_closures``: [closure id, ...], the other closures of the draft the same trip is run in (a twin
# trip: one trip, one row per level, each of its closure worlds its own L*, walk cap and checks, as W_c's)
RECORD_KEYS = ("schema", "area", "design", "slab_rule", "ground", "w0", "closures", "trips")


class ClosuresRefused(ValueError):
    """The area's closure record cannot be made or cannot serve (one line)."""


def record_path(area: str) -> Path:
    return DATA / "mapladder" / f"closure_trips_{area}.json"


def record_rel(area: str) -> str:
    return record_path(area).relative_to(REPO).as_posix()


def worlds_dir(area: str) -> Path:
    return DATA / "mapladder" / "worlds" / area / WORLDS_DIR


def floor_rel(cid: str) -> str:
    return f"{FLOOR_DIR}/{cid}"


def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_record(area: str) -> Optional[dict]:
    """The area's closure record, or None where it has none; ClosuresRefused where it does not read."""
    p = record_path(area)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text())
    except ValueError as exc:
        raise ClosuresRefused(f"{p} is not JSON: {exc}") from None
    problems = record_problems(doc, area)
    if problems:
        raise ClosuresRefused(f"{p}: " + "; ".join(problems))
    return doc


def record_problems(doc, area: str) -> List[str]:
    """What is wrong with a record's form (empty: nothing)."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"not a {SCHEMA} record"]
    if doc.get("area") != area:
        return [f"its area is {doc.get('area')!r}, not {area!r}"]
    missing = [k for k in RECORD_KEYS if k not in doc]
    if missing:
        return [f"it holds no {', '.join(missing)}"]
    out = []
    ids = [c.get("id") for c in doc["closures"] if isinstance(c, dict)]
    if len(set(ids)) != len(ids) or not ids:
        out.append("its closures are named once each")
    for k, t in enumerate(doc["trips"]):
        if not isinstance(t, dict) or t.get("closure") not in ids or t.get("set") not in SETS:
            out.append(f"trip {k + 1} names a closure of the record and a set of {list(SETS)}")
        elif not (t.get("worlds") or {}).get("W_c"):
            out.append(f"trip {t.get('id')} holds no W_c world")
        extra = t.get("extra_closures") if isinstance(t, dict) else None
        if extra is not None:
            if not isinstance(extra, dict) or not extra:
                out.append(f"trip {t.get('id')}: extra_closures must be a non-empty mapping of closure id to world")
            else:
                for cid, wc in sorted(extra.items()):
                    if cid not in ids or cid == t.get("closure"):
                        out.append(f"trip {t.get('id')}: extra closure {cid!r} is not another closure of the record")
                    elif not isinstance(wc, dict) or not wc.get("world_sha256") or wc.get("ref_length_m") is None:
                        out.append(f"trip {t.get('id')}: extra closure {cid!r} holds no world_sha256 or ref_length_m")
    slots = [t.get("slot") for t in doc["trips"] if isinstance(t, dict)]
    out += [f"slot {s} is given twice" for s in sorted({s for s in slots if slots.count(s) > 1}, key=str)]
    return out + spread_problems(doc)


def spread_problems(doc: dict) -> List[str]:
    """A record whose design declares ``start_spread_m`` (every trip its own start, the clean round's N02 record: the
    main study's spread, episode_draw.SPREAD_MIN_U x the area's unit): each two trips whose W0 starts (where the start
    rule placed them) lie closer than that, named; a record that declares none is not held to one."""
    design = doc.get("design") if isinstance(doc.get("design"), dict) else {}
    if "start_spread_m" not in design:
        return []
    spread = design["start_spread_m"]
    if isinstance(spread, bool) or not isinstance(spread, (int, float)) or not spread > 0:
        return [f"its design's start_spread_m must be a positive number, not {spread!r}"]
    starts = [(t.get("id"), ((t.get("worlds") or {}).get("W0") or {}).get("start")) for t in doc["trips"]
              if isinstance(t, dict)]
    out = [f"trip {a} holds no W0 start for the start spread" for a, p in starts if not p]
    have = [(a, p) for a, p in starts if p]
    for k, (a, p) in enumerate(have):
        for b, q in have[k + 1:]:
            d = math.dist(p, q)
            if d < spread:
                out.append(f"trips {a} and {b} start {d:.3f} m apart, under the record's start spread {spread} m")
    return out


# ----- the chord, the slab, the world ---------------------------------------------------------------------------------
def chord_of(given: dict) -> dict:
    """A closure's chord as the record keeps it: its two end points (x, y) wall to wall, its span, its middle and the
    way's direction (a unit vector along the way, as given; ClosuresRefused for one within 30 degrees of the chord or
    a chord shorter than 0.2 m)."""
    try:
        (ax, ay), (bx, by) = [(float(p[0]), float(p[1])) for p in given["ends"]]
        dx, dy = (float(v) for v in given["way_direction"])
    except (KeyError, TypeError, ValueError):
        raise ClosuresRefused(f"a chord is {{ends: [[x, y], [x, y]], way_direction: [dx, dy]}}, not {given!r}") from None
    span = math.hypot(bx - ax, by - ay)
    norm = math.hypot(dx, dy)
    if not all(math.isfinite(v) for v in (ax, ay, bx, by, dx, dy)) or span < 0.2 or norm == 0:
        raise ClosuresRefused(f"a chord of {span:.3f} m or a way direction of length 0: {given!r}")
    dx, dy = dx / norm, dy / norm
    cos = abs((bx - ax) * dx + (by - ay) * dy) / span
    if cos > math.cos(math.radians(30.0)):
        raise ClosuresRefused(f"the chord {given!r} runs within 30 degrees of its way: it does not cross it")
    return {"ends": [[round(ax, 4), round(ay, 4)], [round(bx, 4), round(by, 4)]], "span_m": round(span, 4),
            "middle": [round((ax + bx) / 2, 4), round((ay + by) / 2, 4)],
            "way_direction": [round(dx, 6), round(dy, 6)]}


def slab_of(cid: str, chord: dict, ground_z: float) -> dict:
    """The slab of a chord (``SLAB_RULE``) as a ``barriers`` block's slab: its id the closure's."""
    (ax, ay), (bx, by) = chord["ends"]
    span = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / span, (by - ay) / span
    z = round(float(ground_z) - BASE_BELOW_M, 4)
    return {"id": cid, "ends": [[round(ax - ux * INTO_SOLID_M, 4), round(ay - uy * INTO_SOLID_M, 4), z],
                                [round(bx + ux * INTO_SOLID_M, 4), round(by + uy * INTO_SOLID_M, 4), z]],
            "thickness_m": THICKNESS_M, "height_m": HEIGHT_M}


def world_doc(area: str, cid: str, slab: dict, level: int) -> dict:
    """A closure world (``mapnav.world/1``): W0 with the closure's slab, labelled ``W<level>`` (its trips' level)."""
    return {"schema": "mapnav.world/1", "rung": f"W{int(level)}",
            "summary": f"closure world {cid} of {area}: W0 with one slab across a way for the whole trip (DECISIONS "
                       "fw-62)",
            "layers": [], "events": [], "goal_may_be_unreachable": False,
            "barriers": {"rule": BARRIERS_RULE, "slabs": [slab]}}


def world_identity(raw: bytes) -> str:
    from mapnav_eval.sim import world as world_mod
    return world_mod.from_document(json.loads(raw)).sha256


def ground_z(floor) -> float:
    """The bottom of the floor's ground-level bin: the height the slabs stand from (an indoor area's free floor)."""
    return round(int(floor.record["ground_level"]["k"]) * float(floor.record["grid"]["dz_m"]), 4)


# ----- the floors -----------------------------------------------------------------------------------------------------
_SHARED: Dict[str, object] = {}         # the stage's triangles and the floor's inputs, in each worker


def _init_worker(folder: str) -> None:
    """A worker's inputs (``make_floors``): the stage's triangles and the floor's other inputs, from ``folder``."""
    import numpy as np
    _SHARED.clear()
    _SHARED.update(json.loads((Path(folder) / "inputs.json").read_text()))
    _SHARED["tri"] = np.load(Path(folder) / "triangles.npy", allow_pickle=False)


def check_point(radius_m: float):
    """The point's parameters with another radius, for a hold check's floor only (``free_floor.make``'s ``point``):
    the floor reads the point's sizes, so the carrier's own checks of a body it moves (three spheres covering it, its
    clearance under its radius) are not asked of it; its sha256 is that of its sizes."""
    import dataclasses
    import types
    from . import free_floor
    base, _ = free_floor.point_params()
    sizes = dict(dataclasses.asdict(base), radius_m=float(radius_m))
    sha = hashlib.sha256(json.dumps(sizes, sort_keys=True, default=str).encode()).hexdigest()
    return types.SimpleNamespace(**sizes, sha256=lambda: sha)


def _make_floor(job: Tuple[str, Optional[list], Optional[float]]):
    """A worker's floor: (job id, the slab triangles' list or None, the point's radius or None for its own) ->
    (job id, {file: bytes}, record, seconds)."""
    import numpy as np
    from . import free_floor
    jid, slab_tris, radius = job
    s = _SHARED
    tri = s["tri"] if slab_tris is None else np.concatenate([s["tri"], np.asarray(slab_tris, np.float32)])
    point = None if radius is None else check_point(radius)
    t0 = time.time()
    raw, record = free_floor.make(tri, s["frame"], s["gstar"], area=s["area"], stage=s["stage"],
                                  colliders=s["colliders"], gstar_sha256=s["gstar_sha256"], log=lambda *_: None,
                                  barriers=s["barriers"].get(jid), point=point)
    return jid, raw, record, time.time() - t0


def make_floors(jobs: Sequence[Tuple[str, Optional[list], Optional[float]]], shared: dict, workers: int,
                log=print) -> Dict[str, Tuple[dict, dict]]:
    """Every job's floor (``_make_floor``), ``workers`` at a time in fresh processes (spawned: a fork of a process with
    threads can hang), each given the inputs through a folder of files (1: here): {job id: (raw files, record)}."""
    import concurrent.futures
    import multiprocessing
    import numpy as np
    out = {}
    if workers <= 1 or len(jobs) <= 1:
        _SHARED.clear()
        _SHARED.update(shared)
        for job in jobs:
            jid, raw, rec, sec = _make_floor(job)
            out[jid] = (raw, rec)
            log(f"floor {jid}: {sec:.0f} s")
        return out
    with tempfile.TemporaryDirectory(prefix="mapnav-closure-floors-") as folder:
        np.save(Path(folder) / "triangles.npy", np.asarray(shared["tri"], np.float32), allow_pickle=False)
        (Path(folder) / "inputs.json").write_text(json.dumps({k: v for k, v in shared.items() if k != "tri"}))
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx,
                                                    initializer=_init_worker, initargs=(folder,)) as pool:
            for jid, raw, rec, sec in pool.map(_make_floor, jobs):
                out[jid] = (raw, rec)
                log(f"floor {jid}: {sec:.0f} s")
    return out


def floor_of(raw: dict):
    """A ``free_floor.FreeFloor`` of a floor's raw files."""
    import io
    import numpy as np
    from . import free_floor
    arrays = {k: np.load(io.BytesIO(raw[name]), allow_pickle=False) for k, name in free_floor.ARRAYS.items()}
    return free_floor.FreeFloor(json.loads(raw[free_floor.RECORD]), arrays["floor_k"], arrays["start"],
                                arrays["walk_k"], hashlib.sha256(raw[free_floor.RECORD]).hexdigest())


# ----- the checks -----------------------------------------------------------------------------------------------------
def _nearest(floor, mask, x: float, y: float, within: float):
    """(column, row) of the cell of ``mask`` nearest (x, y) within ``within`` m, or None."""
    import numpy as np
    g = floor.grid
    c = floor.cell_of(x, y)
    if c is None:
        return None
    k = int(math.ceil(within / g.cell_m)) + 1
    i0, j0 = c
    best = None
    for j in range(max(0, j0 - k), min(g.n, j0 + k + 1)):
        for i in range(max(0, i0 - k), min(g.n, i0 + k + 1)):
            if mask[j, i]:
                cx, cy = floor.centre(i, j)
                d = math.hypot(cx - x, cy - y)
                if d <= within and (best is None or d < best[0]):
                    best = (d, i, j)
    return None if best is None else (best[1], best[2])


def cut_test(floor, chord: dict) -> dict:
    """Whether the chord's way is cut on ``floor``'s walked part: within ``CUT_WINDOW_M`` plus half the span of the
    chord's middle, the cells ``CUT_SIDE_M`` before and after it along the way joined by no walk (``joined`` False), and
    the window's walk between them when they are."""
    import numpy as np
    from scipy.sparse.csgraph import dijkstra
    mask, idx, m, rows, cols = floor.walked_graph()
    g = floor.grid
    mx, my = chord["middle"]
    dx, dy = chord["way_direction"]
    sides = [(mx - dx * CUT_SIDE_M, my - dy * CUT_SIDE_M), (mx + dx * CUT_SIDE_M, my + dy * CUT_SIDE_M)]
    cells = [_nearest(floor, mask, x, y, CUT_SNAP_M) for x, y in sides]
    out = {"window_m": round(CUT_WINDOW_M + chord["span_m"] / 2, 3), "sides": [[round(v, 3) for v in p] for p in sides]}
    if None in cells:
        out.update(joined=None, why="a side has no cell of the walked part within "
                                    f"{CUT_SNAP_M} m (the way is not walked there)")
        return out
    xs, ys = g.x0 + (cols + 0.5) * g.cell_m, g.y0 + (rows + 0.5) * g.cell_m
    inside = np.nonzero(np.hypot(xs - mx, ys - my) <= out["window_m"])[0]
    sub = m[inside][:, inside]
    pos = {int(v): k for k, v in enumerate(inside)}
    a, b = (pos.get(int(idx[j, i])) for i, j in cells)
    if a is None or b is None:
        out.update(joined=None, why="a side lies outside the window")
        return out
    d = float(dijkstra(sub, directed=False, indices=a)[b])
    out.update(joined=bool(np.isfinite(d)), walk_m=round(d, 3) if np.isfinite(d) else None)
    return out


def goal_geometry(row: dict):
    """The union of the row's goal's footprints, as the draw measures its zone."""
    from shapely.ops import unary_union
    from mapnav_eval.score import goal_members
    return unary_union([mm["geom"] for mm in goal_members({"goal": row["goal"]})])


def trip_length(floor, row: dict, scale: str, start=None, snap_m: float = 0.0):
    """(L*, its polyline, the start it is measured from) of a row's trip on ``floor`` (``free_floor.walk_length``):
    from the row's start, or with ``snap_m`` from the nearest cell of the floor within it (a check's thicker body).
    Under the row's walls rule where its goal stores walls (``goal.walls``): the walk ends where no wall stands between
    it and the goal, as the row's own L* does (the open world's and a closure world's lengths by one rule)."""
    from . import episode_draw as ed, free_floor
    s = start or (float(row["start"]["x"]), float(row["start"]["y"]))
    if snap_m:
        mask = floor.walk_cells(ed.EDGE_MARGIN_M[scale])
        c = _nearest(floor, mask, s[0], s[1], snap_m)
        if c is None:
            return None, None, s
        s = floor.centre(*c)
    length, pts = free_floor.walk_length(floor, goal_geometry(row), ed.headline_m(scale), ed.EDGE_MARGIN_M[scale], s,
                                         region=(row.get("goal") or {}).get("walls"))
    return length, pts, s


# ----- what the draw and a run read -----------------------------------------------------------------------------------
def pinned_given(area: str, manifest: dict) -> Optional[dict]:
    """The draw's given trips of a MapLadder area (``areas.area_data``): its closure record's trips (``given_trips``)
    where its manifest pins the record (``RECORD_KEY``: {file, sha256, trips}), else None. ``areas.AreaRefused`` where
    the record there is not the one pinned (or holds another number of trips)."""
    pin = manifest.get(RECORD_KEY)
    if pin is None:
        return None
    from .areas import AreaRefused
    path = record_path(area)
    got = file_sha256(path) if path.is_file() else None
    if pin.get("file") != record_rel(area) or got != pin.get("sha256"):
        raise AreaRefused(f"the manifest of {area} pins the closure record {pin.get('file')} "
                          f"({str(pin.get('sha256'))[:12]}...), and {record_rel(area)} is "
                          f"{'missing' if got is None else got[:12] + '...'} (a record is pinned again on purpose: "
                          f"./mapnav area closures {area} --from DRAFT --pin, then ./mapnav area draw {area} --pin)")
    given = given_trips(area)
    if len(given["trips"]) != pin.get("trips"):
        raise AreaRefused(f"the closure record of {area} gives {len(given['trips'])} trips, its pin says "
                          f"{pin.get('trips')}")
    return given


def given_trips(area: str, record: Optional[dict] = None) -> Optional[dict]:
    """The record's trips as the draw's given trips (``episode_draw.GIVEN_SCHEMA``), or None where the area has no
    record: each trip's slot, start node and goal, beyond the area's own levels its closure's silent level where it
    has one (``mapladder_silent``), and its rows' ``closure`` block (the record, its set, its closure and its two
    worlds)."""
    from .episode_draw import GIVEN_SCHEMA
    record = record if record is not None else read_record(area)
    if record is None:
        return None
    by_id = {c["id"]: c for c in record["closures"]}
    trips = []
    for t in record["trips"]:
        c = by_id[t["closure"]]
        extra_ids = sorted(t.get("extra_closures") or ())
        extra_worlds = {cid: by_id[cid]["world"]["file"] for cid in extra_ids}
        worlds = {"W0": None, "W_c": c["world"]["file"], **extra_worlds}
        silent_levels = [by_id[cid]["silent"]["level"] for cid in (t["closure"], *extra_ids)
                         if by_id[cid].get("silent")]
        trips.append({"slot": t["slot"], "start": t["start"], "goal": t["goal"],
                      "levels": silent_levels,
                      "row": {"closure": {"record": record_rel(area), "trip": t["id"], "set": t["set"],
                                          "closure": c["id"], "level": t["level"],
                                          "worlds": worlds}}})
    return {"schema_version": GIVEN_SCHEMA, "area": area,
            "source": f"{record_rel(area)} ({file_sha256(record_path(area))[:12]})", "trips": trips}


def walk_cap(row: dict, world: Optional[dict]) -> Optional[Tuple[float, str]]:
    """(the walk cap, its rule) of a run of a closure trip's row (its ``closure`` naming this module's record) in
    ``world`` (the run's world axis: None or the base world in W0, else {file, rung, sha256}): in W0 the cap table's of
    the row's own frozen L*, in its closure world the cap table's of that world's own L* as the record pins it; None
    for a row of no closure trip. ClosuresRefused for a run in neither of its two worlds."""
    from mapnav_eval.run_config import row_walk_cap
    from mapnav_eval.sim.world import BASE_SHA256
    c = row.get("closure")
    if not c:
        return None
    area = str(row.get("area", "")).removeprefix("area_")
    record = read_record(area)
    trip = next((t for t in (record or {}).get("trips", []) if t["id"] == c.get("trip")), None)
    if trip is None:
        raise ClosuresRefused(f"{row.get('episode_id')}: its closure trip {c.get('trip')!r} is not in "
                              f"{record_rel(area)}")
    sha = (world or {}).get("sha256") or BASE_SHA256
    if sha == BASE_SHA256:                      # W0: the row's own cap (and its drawn route R, recorded)
        return row_walk_cap(row)
    level = row.get("map_level")
    blanks = next((k["id"] for k in record.get("closures", [])
                   if level and (k.get("silent") or {}).get("level") == level), None)
    if trip["worlds"]["W_c"]["world_sha256"] == sha:
        _silent_world(row, blanks, trip["closure"])
        return row_walk_cap(row, trip["worlds"]["W_c"]["ref_length_m"])
    for cid, wc in sorted((trip.get("extra_closures") or {}).items()):
        if wc.get("world_sha256") == sha:
            _silent_world(row, blanks, cid)
            return row_walk_cap(row, wc["ref_length_m"])
    allowed = ", ".join([trip["closure"], *sorted(trip.get("extra_closures") or ())])
    raise ClosuresRefused(f"{row.get('episode_id')} is a closure trip of W0 and {allowed}; the run's world "
                          f"{sha[:12]} ({(world or {}).get('rung')}) is neither")


def _silent_world(row: dict, blanks: Optional[str], world_closure: str) -> None:
    """A row at a silent level (M0^- of the closure ``blanks``) runs in W0 or in that closure's world only: a twin
    trip's M0^- of one closure is never run in its other closure's world (MAINTAINING 5.57)."""
    if blanks is not None and blanks != world_closure:
        raise ClosuresRefused(f"{row.get('episode_id')} is at {row.get('map_level')}, which blanks closure {blanks}: it "
                              f"runs in W0 or in {blanks}'s world, not in {world_closure}'s")


def closure_of_world(area: str, world_sha256: str) -> Optional[dict]:
    """The record's closure whose world has this identity, or None."""
    try:
        record = read_record(area)
    except ClosuresRefused:
        return None
    return next((c for c in (record or {}).get("closures", []) if c["world"]["world_sha256"] == world_sha256), None)


def truth_inputs(spec, machine) -> Optional[dict]:
    """What ``world_truth.plan`` needs for a run in a MapLadder area's closure world: its free floor (``floor``, read
    against the record's pin) and the area's own (``base_floor``) with the area's scale, and the closure's geometry
    (``closure``, ``closure_geometry``); None for any other run."""
    from mapnav_eval.sim import world as world_mod
    from . import areas, free_floor
    if spec.world is None or not str(spec.area).startswith("ml"):
        return None
    rung = world_mod.load(spec.world["file"])
    if rung.barriers is None:
        return None
    closure = closure_of_world(spec.area, rung.sha256)
    if closure is None or not closure.get("floor"):
        return None
    manifest = areas.read_manifest(spec.area)
    folder = areas.prepared_root(spec.area, machine)
    try:
        floor = free_floor.read(folder, {"sha256": closure["floor"]["sha256"]}, sub=closure["floor"]["folder"])
        base = free_floor.read(folder, manifest[areas.FREE_FLOOR_KEY])
    except free_floor.FloorRefused as exc:
        raise ClosuresRefused(f"closure world {closure['id']} of {spec.area}: {exc} (./mapnav area closures "
                              f"{spec.area})") from None
    from mapnav_eval.score import success_zones
    return {"floor": floor, "base_floor": base, "scale": success_zones(f"area_{spec.area}")["scale"],
            "closure": closure_geometry(closure)}


def closure_geometry(closure: dict) -> dict:
    """The closure geometry a run in ``closure``'s world is planned with (``world_truth.plan``'s ``closure``, into the
    truth dump's ``world_rung.closure``; ``mapnav_eval.score.closure`` reads it): the chord as the closed ``gates``
    and the closed way on each side of it as a ``corridor`` (``CORRIDOR_RULE``), from its mouth along the way's
    direction to the chord's middle, its half width the chord's span across the way's axis halved. Within the cut
    test's window the slab cuts the way (the record's checks), so each side is a dead end there."""
    chord = closure["chord"]
    (mx, my), (dx, dy) = (float(v) for v in chord["middle"]), (float(v) for v in chord["way_direction"])
    (ax, ay), (bx, by) = [(float(p[0]), float(p[1])) for p in chord["ends"]]
    reach = CUT_WINDOW_M + float(chord["span_m"]) / 2
    half = abs((bx - ax) * dy - (by - ay) * dx) / 2         # the chord across the way's axis (a unit vector), halved
    corridors = [{"id": f"{closure['id']}{side}",
                  "mouth": [round(mx + s * reach * dx, 3), round(my + s * reach * dy, 3)],
                  "gate": [round(mx, 4), round(my, 4)], "half_width_m": round(half, 3)}
                 for side, s in (("+", 1.0), ("-", -1.0))]
    return {"schema": CLOSURE_GEOMETRY_SCHEMA, "closure": closure["id"],
            "gates": [[[round(ax, 4), round(ay, 4)], [round(bx, 4), round(by, 4)]]], "corridors": corridors,
            "rule": CORRIDOR_RULE}


# ----- the command ----------------------------------------------------------------------------------------------------
def _inputs(area: str, machine):
    """(manifest, store folder, area spec, G*, the area's free floor) of an indoor MapLadder area, checked."""
    from . import areas, area_floor, free_floor
    manifest = areas.read_manifest(area)
    if not area_floor.is_indoor(manifest):
        raise ClosuresRefused(f"area {area} is outdoors: its closure worlds need an outdoor walking truth "
                              "(docs/KNOWN_GAPS.md)")
    folder = areas.prepared_root(area, machine)
    spec = json.loads(areas.checked_file(folder, "truth/area.json", manifest).read_text())
    gstar = json.loads(areas.checked_file(folder, area_floor.GSTAR, manifest).read_text())
    try:
        floor = free_floor.read(folder, manifest[areas.FREE_FLOOR_KEY])
    except free_floor.FloorRefused as exc:
        raise ClosuresRefused(f"the free floor of {area}: {exc}") from None
    return manifest, folder, spec, gstar, floor


def _draft_problems(draft, area: str) -> List[str]:
    if not isinstance(draft, dict) or draft.get("schema") != DRAFT_SCHEMA or draft.get("area") != area:
        return [f"not a {DRAFT_SCHEMA} draft of {area}"]
    out = [f"it holds no {k}" for k in DRAFT_KEYS if k not in draft]
    if out:
        return out
    ids = []
    for k, c in enumerate(draft["closures"]):
        if not isinstance(c, dict) or not set(DRAFT_CLOSURE_KEYS) <= set(c):
            out.append(f"closure {k + 1} holds {list(DRAFT_CLOSURE_KEYS)}")
            continue
        try:
            draft_silent_level(c.get("silent", False), k)
        except ValueError:
            out.append(f"closure {k + 1}'s silent is true, false or a silent level's name L0s<k> (mapladder_silent)")
        ids.append(c["id"])
    if len(set(ids)) != len(ids) or not ids:
        out.append("its closures are named once each, at least one")
    named = []
    for k, c in enumerate(draft["closures"]):
        try:
            named.append(draft_silent_level(c.get("silent", False), k) if isinstance(c, dict) else None)
        except ValueError:
            named.append(None)
    named = [n for n in named if n]
    if len(set(named)) != len(named):
        out.append("its closures' silent levels are named once each")
    for k, t in enumerate(draft["trips"]):
        if not isinstance(t, dict) or not set(DRAFT_TRIP_KEYS) <= set(t):
            out.append(f"trip {k + 1} holds {list(DRAFT_TRIP_KEYS)}")
        elif t["closure"] not in ids or t["set"] not in SETS:
            out.append(f"trip {k + 1} names a closure of the draft and a set of {list(SETS)}")
        elif "extra_closures" in t and not (
                isinstance(t["extra_closures"], list) and t["extra_closures"]
                and len(set(t["extra_closures"])) == len(t["extra_closures"])
                and all(c in ids and c != t["closure"] for c in t["extra_closures"])):
            out.append(f"trip {k + 1}'s extra_closures is a list of other closures of the draft, each once")
    if not draft["trips"]:
        out.append("it holds no trip")
    return out


def make(area: str, machine=None, *, source: Optional[Path] = None, pin: bool = False, workers: int = 6,
         log=print) -> dict:
    """``./mapnav area closures <A>`` for a MapLadder area (module docstring). With ``source`` and ``pin``: the record
    from the draft, its world files and its closures' floors (made, checked, written; refused when a record exists:
    re-pin on purpose by removing it and its world files); without: each pinned floor made again into this store,
    each the pinned bytes. Nothing is written before every check has passed. Returns what the command prints."""
    from . import areas
    machine = machine if machine is not None else areas.current_machine()
    if pin:
        if source is None:
            raise ClosuresRefused("--pin makes the record from a draft: give --from FILE")
        if read_record(area) is not None:
            raise ClosuresRefused(f"{area} pins a closure record already: re-pin on purpose by removing "
                                  f"{record_rel(area)} and its world files")
        return _pin(area, machine, json.loads(Path(source).read_text()), file_sha256(source), workers, log)
    record = read_record(area)
    if record is None:
        raise ClosuresRefused(f"{area} pins no closure record ({record_rel(area)})")
    return _again(area, machine, record, workers, log)


def _stage_triangles(area: str, manifest: dict, machine, spec: dict, folder: Path, log):
    from . import area_floor, free_floor
    stage, info = area_floor.stage_of(area, machine)
    box = free_floor.box_of(spec["frame"])
    with tempfile.TemporaryDirectory(prefix=f".{folder.name}.colliders-", dir=folder.parent) as work:
        tri, colliders = area_floor.read_colliders(area, manifest, machine, stage, box, Path(work), log)
    return tri, colliders, info


def _shared(area, manifest, spec, gstar, tri, colliders, info, barriers):
    from .area_floor import gstar_pin
    return {"tri": tri, "frame": spec["frame"], "gstar": gstar, "area": area, "stage": info, "colliders": colliders,
            "gstar_sha256": gstar_pin(manifest), "barriers": barriers}


def _pin(area: str, machine, draft: dict, draft_sha: str, workers: int, log) -> dict:
    import dataclasses
    from mapnav_eval.run_config import row_walk_cap
    from mapnav_eval.sim import world as world_mod
    from . import areas, episode_draw, free_floor
    problems = _draft_problems(draft, area)
    if problems:
        raise ClosuresRefused("the draft: " + "; ".join(problems))
    manifest, folder, spec, gstar, w0_floor = _inputs(area, machine)
    if manifest.get(RECORD_KEY) is not None:
        raise ClosuresRefused(f"the manifest of {area} pins a closure record already: re-pin on purpose (its "
                              f"{RECORD_KEY} and episodes set to null, {record_rel(area)} and its world files removed)")
    if manifest.get("episodes") is not None:
        raise ClosuresRefused(f"the manifest of {area} pins its episodes, which the record's trips change: set episodes "
                              f"to null on purpose first; ./mapnav area draw {area} --pin draws them again after this")
    if manifest.get(areas.SILENT_KEY) is not None:
        raise ClosuresRefused(f"the manifest of {area} pins silent levels already: re-pin on purpose ({areas.SILENT_KEY} "
                              "set to null and their parses taken out of parses)")
    z0 = ground_z(w0_floor)
    radius = float(w0_floor.record["point"]["radius_m"])
    radii = (round(radius - RADIUS_DELTA_M, 3), radius, round(radius + RADIUS_DELTA_M, 3))
    closures, worlds, levels = {}, {}, {}
    for t in draft["trips"]:
        for cid in (t["closure"], *t.get("extra_closures", ())):
            levels.setdefault(cid, set()).add(int(t["level"]))
    for c in draft["closures"]:
        if len(levels.get(c["id"], ())) != 1:
            raise ClosuresRefused(f"closure {c['id']}: its trips name {sorted(levels.get(c['id'], ()))} levels; a "
                                  "closure world is labelled by its trips' one level")
        chord = chord_of(c["chord"])
        slab = slab_of(c["id"], chord, z0)
        raw = json_bytes(world_doc(area, c["id"], slab, next(iter(levels[c["id"]]))))
        rung = world_mod.from_document(json.loads(raw))          # WORLD-SCHEMA: the slab's form
        closures[c["id"]] = {"id": c["id"], "way": c["way"], "chord": chord, "slab": slab, "rung": rung,
                             "silent": c.get("silent", False)}
        worlds[c["id"]] = raw
    t0 = time.time()
    tri, colliders, info = _stage_triangles(area, manifest, machine, spec, folder, log)
    log(f"{area}: {len(tri)} collider triangles ({time.time() - t0:.0f} s)")
    jobs, barriers = [], {}
    for cid, c in closures.items():
        for r in radii:
            jid = f"{cid}@{r:g}"
            barriers[jid] = {**c["rung"].barriers.record(), "world_sha256": c["rung"].sha256,
                             "base_floor_sha256": w0_floor.sha256}
            jobs.append((jid, c["rung"].barriers.triangles().tolist(), None if r == radius else r))
    jobs = list({j[0]: j for j in jobs}.values())
    made = make_floors(jobs, _shared(area, manifest, spec, gstar, tri, colliders, info, barriers), workers, log)
    del tri
    floors = {jid: floor_of(raw) for jid, (raw, _) in made.items()}
    floors[f"W0@{radius:g}"] = w0_floor
    # the trips' rows, as the draw gives them (its own row code, the free floor's starts and walks)
    data = areas.area_data(area, machine, manifest)
    slots = {t["slot"] for t in draft["trips"]}
    rec_trips = [{"id": f"{t['start']}-{_goal_key(data, t['goal'])}", **{k: t[k] for k in DRAFT_TRIP_KEYS},
                  **({"extra_closures": {cid: None for cid in t["extra_closures"]}} if t.get("extra_closures") else {})}
                 for t in sorted(draft["trips"], key=lambda t: t["slot"])]
    given = {"schema_version": episode_draw.GIVEN_SCHEMA, "area": area, "source": f"closure draft {draft_sha[:12]}",
             "trips": [{"slot": t["slot"], "start": t["start"], "goal": t["goal"], "levels": [], "row": {}}
                       for t in rec_trips]}
    try:
        rows, _ = episode_draw.draw(dataclasses.replace(data, given=given))
    except episode_draw.DrawRefused as exc:
        raise ClosuresRefused(f"the draw of the draft's trips: {exc}") from None
    by_slot = {r["slot"]: r for r in rows if r["slot"] in slots and r["map_level"] == "L1"}
    failed = []
    for t in rec_trips:
        row = by_slot[t["slot"]]
        c = closures[t["closure"]]
        s = (float(row["start"]["x"]), float(row["start"]["y"]))
        world, checks = closure_world_entry(floors[f"{c['id']}@{radius:g}"], floors[f"{c['id']}@{radii[2]:g}"],
                                            c["rung"].sha256, row, data.scale, s, radii[2])
        t["worlds"] = {
            "W0": {"world_sha256": world_mod.BASE_SHA256, "start": [s[0], s[1]], "ref_length_m": row["ref_length_m"],
                   "walk_cap_m": row_walk_cap(row)[0], "floor_sha256": w0_floor.sha256},
            "W_c": world}
        t["checks"] = checks
        bad = [k for k, v in t["checks"].items() if v is False]
        if bad:
            failed.append(f"trip {t['id']}: {', '.join(bad)}")
        for cid in list(t.get("extra_closures") or ()):        # a twin trip: each other closure world as W_c's
            world, checks = closure_world_entry(floors[f"{cid}@{radius:g}"], floors[f"{cid}@{radii[2]:g}"],
                                                closures[cid]["rung"].sha256, row, data.scale, s, radii[2])
            t["extra_closures"][cid] = {**world, "checks": checks}
            bad = [k for k, v in checks.items() if v is False]
            if bad:
                failed.append(f"trip {t['id']} in {cid}: {', '.join(bad)}")
        log(f"{area} trip {t['id']} ({t['set']}, {t['closure']}): L* W0 {row['ref_length_m']} m, W_c "
            f"{t['worlds']['W_c']['ref_length_m']} m, at {radii[2]:g} m {t['checks'][f'W_c_length_at_{radii[2]:g}_m']}")
    rec_closures = []
    for k, (cid, c) in enumerate(closures.items()):
        cuts = {f"{r:g}": cut_test(floors[f"{cid}@{r:g}"], c["chord"]) for r in radii}
        control = cut_test(w0_floor, c["chord"])
        holds = all(v.get("joined") is False for v in cuts.values()) and control.get("joined") is True
        if not holds:
            failed.append(f"closure {cid}: its slab does not cut its way at every radius ({json.dumps(cuts)}; W0: "
                          f"{json.dumps(control)})")
        raw = worlds[cid]
        p = worlds_dir(area) / f"{cid}.json"
        jid = f"{cid}@{radius:g}"
        rec_closures.append({
            "id": cid, "way": c["way"], "chord": c["chord"], "slab": c["slab"],
            **({"silent": {"level": draft_silent_level(c["silent"], k)}} if c["silent"] else {}),
            "world": {"file": p.relative_to(REPO).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
                      "world_sha256": c["rung"].sha256, "rung": c["rung"].rung},
            "floor": {"folder": floor_rel(cid), "sha256": floors[jid].sha256,
                      "rule": "O91's free floor of the stage's colliders with the slab's triangles beside them "
                              "(mapnav_runner.free_floor.make, barriers)"},
            "trips": [t["id"] for t in rec_trips if t["closure"] == cid or cid in (t.get("extra_closures") or ())],
            "checks": {"radii_m": list(radii), "cut": cuts, "w0_control": control, "holds": holds}})
        log(f"{area} closure {cid}: span {c['chord']['span_m']} m; cut at " +
            ", ".join(f"{r} m: {'yes' if v.get('joined') is False else 'NO'}" for r, v in cuts.items()) +
            f"; W0 joined: {control.get('joined')}")
    if failed:
        raise ClosuresRefused(f"{area}: the closures fail their checks: " + "; ".join(failed))
    record = {"schema": SCHEMA, "area": area, "design": draft["design"],
              "slab_rule": {"into_solid_m": INTO_SOLID_M, "thickness_m": THICKNESS_M, "height_m": HEIGHT_M,
                            "base_below_m": BASE_BELOW_M, "words": SLAB_RULE},
              "ground": {"z_m": z0, "from": "the area's free floor's ground level (its bin's bottom)"},
              "w0": {"world_sha256": world_mod.BASE_SHA256, "floor": dict(manifest[areas.FREE_FLOOR_KEY])},
              "closures": rec_closures, "trips": rec_trips,
              "made": {"draft_sha256": draft_sha, "checks": {"radius_delta_m": RADIUS_DELTA_M,
                                                            "cut_window_m": CUT_WINDOW_M, "cut_side_m": CUT_SIDE_M,
                                                            "cut_snap_m": CUT_SNAP_M}}}
    problems = record_problems(record, area)
    if problems:
        raise ClosuresRefused("the record made: " + "; ".join(problems))
    silent = silent_maps(area, manifest, folder, rec_closures)      # rendered before anything is written
    for cid in closures:
        p = worlds_dir(area) / f"{cid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(worlds[cid])
        raw, rec = made[f"{cid}@{radius:g}"]
        for name, b in raw.items():
            areas._write(folder, f"{floor_rel(cid)}/{name}", b, manifest["split"])
        areas._write(folder, f"{floor_rel(cid)}/{free_floor.MADE}", free_floor.made_record(rec, 0.0, colliders),
                     manifest["split"])
    for level, (png, _block) in silent.items():
        areas._write(folder, f"maps/{level}/map.png", png, manifest["split"])
    record_path(area).write_bytes(json_bytes(record))
    pinned = json.loads(areas.manifest_path(area).read_text())        # the manifest pins it: the draw takes its trips
    pinned[RECORD_KEY] = {"file": record_rel(area), "sha256": file_sha256(record_path(area)), "trips": len(rec_trips)}
    if silent:                                  # each silent level's pin, its parse null until its reading is entered
        pinned[areas.SILENT_KEY] = {level: block for level, (_png, block) in silent.items()}
        pinned["parses"] = {**pinned["parses"], **{level: None for level in silent}}
    areas.write_manifest(area, pinned)
    return {"area": area, "record": record_rel(area), "closures": len(rec_closures), "trips": len(rec_trips),
            "worlds": [c["world"]["file"] for c in rec_closures],
            "silent_levels": {level: block["files"] for level, (_png, block) in silent.items()},
            "next": (f"enter each silent level's reading (mapnav_toolkit.map_parse.write_derived) and name it under "
                     f"parses, then " if silent else "") +
                    f"./mapnav area draw {area} --pin (the episodes with the record's trips' rows)"}


def closure_world_entry(floor, floor_big, world_sha256: str, row: dict, scale: str, start, big_radius: float):
    """(a trip's entry for one closure world, its checks) as the record keeps them (``W_c``, and each of a twin trip's
    ``extra_closures``): the world's identity, the trip's start, its L* on that world's floor into the goal's zone
    (``trip_length``) and the walk cap of that L*, the floor's sha256 and the start's code there; the checks: the goal
    reachable, the start a start cell of that floor, the goal reachable at the larger radius (``big_radius``, its
    floor ``floor_big``, the start snapped within ``CUT_SNAP_M``) and the L* no shorter than W0's (the row's)."""
    from mapnav_eval.run_config import row_walk_cap
    from . import free_floor
    l_c, _, _ = trip_length(floor, row, scale, start)
    l_big, _, _ = trip_length(floor_big, row, scale, start, snap_m=CUT_SNAP_M)
    code = floor.code_at(*start)
    world = {"world_sha256": world_sha256, "start": [start[0], start[1]],
             "ref_length_m": None if l_c is None else round(l_c, 3),
             "walk_cap_m": None if l_c is None else row_walk_cap(row, round(l_c, 3))[0],
             "floor_sha256": floor.sha256, "start_code": code}
    checks = {"W_c_reachable": l_c is not None, "start_on_W_c_floor": code == free_floor.START,
              f"W_c_reachable_at_{big_radius:g}_m": l_big is not None,
              f"W_c_length_at_{big_radius:g}_m": None if l_big is None else round(l_big, 3),
              "W_c_longer": l_c is not None and l_c >= row["ref_length_m"] - 1e-6}
    return world, checks


def draft_silent_level(silent, k: int) -> Optional[str]:
    """A draft closure's silent level (``k`` its place, 0-based): None for false, ``silent_level_of(k)`` for true, the
    name itself for a silent level's name ``L0s<n>`` (1 <= n <= 999); ValueError for anything else."""
    from .bim_silent import level_of
    if silent is False:
        return None
    if silent is True:
        return silent_level_of(k)
    if isinstance(silent, str) and silent.startswith("L0s") and silent[3:].isdigit() and not silent[3:].startswith("0"):
        return level_of(int(silent[3:]))
    raise ValueError(f"a draft closure's silent is true, false or a silent level's name, not {silent!r}")


def silent_level_of(k: int) -> str:
    """The silent level of the record's k-th closure (0-based): ``L0s<k + 1>``."""
    from .bim_silent import level_of
    return level_of(k + 1)


def silent_maps(area: str, manifest: dict, folder: Path, closures: Sequence[dict]) -> Dict[str, Tuple[bytes, dict]]:
    """{level: (its map's PNG bytes, its pin block)} of every closure of ``closures`` (the record's) with a silent
    level: M0's picture and warp from the area's store, each checked against its pin, marked by ``mapladder_silent``."""
    from . import areas, mapladder_silent, truth
    out = {}
    for c in closures:
        if not c.get("silent"):
            continue
        level = c["silent"]["level"]
        m0 = areas.checked_file(folder, f"maps/{mapladder_silent.OF}/map.png", manifest).read_bytes()
        warp = truth.load_warp(areas.checked_file(folder, mapladder_silent.base_files()[0], manifest))
        try:
            png, rec = mapladder_silent.render(m0, warp, c["chord"])
        except mapladder_silent.SilentRefused as exc:
            raise ClosuresRefused(f"closure {c['id']}'s silent map: {exc}") from None
        keys = mapladder_silent.pin_keys(manifest, c["chord"])
        out[level] = (png, mapladder_silent.pin_block(level, png, rec, keys, c["id"]))
    return out


def _goal_key(data, goal_id: str) -> str:
    """The goal's key (its front node, or ``hub``) of a goal id of the area's pool."""
    from .episode_draw import Walks
    for g in Walks(data).goals:
        if g["id"] == goal_id:
            return g["key"]
    raise ClosuresRefused(f"goal {goal_id!r} is not a goal of {data.area}'s pool")


def _again(area: str, machine, record: dict, workers: int, log) -> dict:
    from . import areas, free_floor
    manifest, folder, spec, gstar, w0_floor = _inputs(area, machine)
    pinned_given(area, manifest)                    # a record the manifest pins must be the one there
    problems = []
    for c in record["closures"]:
        p = REPO / c["world"]["file"]
        if not p.is_file() or file_sha256(p) != c["world"]["sha256"]:
            problems.append(f"{c['world']['file']} is missing or not the pinned world file")
    if problems:
        raise ClosuresRefused(f"{area}'s closure record: " + "; ".join(problems))
    from mapnav_eval.sim import world as world_mod
    tri, colliders, info = _stage_triangles(area, manifest, machine, spec, folder, log)
    jobs, barriers = [], {}
    for c in record["closures"]:
        rung = world_mod.load(REPO / c["world"]["file"])
        barriers[c["id"]] = {**rung.barriers.record(), "world_sha256": rung.sha256,
                             "base_floor_sha256": w0_floor.sha256}
        jobs.append((c["id"], rung.barriers.triangles().tolist(), None))
    made = make_floors(jobs, _shared(area, manifest, spec, gstar, tri, colliders, info, barriers), workers, log)
    for c in record["closures"]:
        raw, _ = made[c["id"]]
        got = hashlib.sha256(raw[free_floor.RECORD]).hexdigest()
        if got != c["floor"]["sha256"]:
            problems.append(f"closure {c['id']}'s floor made here has sha256 {got[:12]}, the record pins "
                            f"{c['floor']['sha256'][:12]}")
    if problems:
        raise ClosuresRefused(f"{area}: " + "; ".join(problems))
    silent = silent_maps(area, manifest, folder, record["closures"])
    pinned_silent = manifest.get(areas.SILENT_KEY) or {}
    if sorted(silent) != sorted(pinned_silent):
        problems.append(f"the record's silent levels {sorted(silent)} are not the manifest's {sorted(pinned_silent)}")
    for level, (png, block) in silent.items():
        was = (pinned_silent.get(level) or {}).get("files") or {}
        if block["files"] != was:
            moved = mapladder_silent_moved(pinned_silent.get(level), block)
            problems.append(f"{level}'s map made here is not the pinned one" + (f" ({'; '.join(moved)})" if moved
                                                                                  else ""))
    if problems:
        raise ClosuresRefused(f"{area}: " + "; ".join(problems))
    for c in record["closures"]:
        raw, rec = made[c["id"]]
        for name, b in raw.items():
            areas._write(folder, f"{floor_rel(c['id'])}/{name}", b, manifest["split"])
        areas._write(folder, f"{floor_rel(c['id'])}/{free_floor.MADE}", free_floor.made_record(rec, 0.0, colliders),
                     manifest["split"])
    for level, (png, _block) in silent.items():
        areas._write(folder, f"maps/{level}/map.png", png, manifest["split"])
    log(f"{area}: {len(record['closures'])} closure floors and {len(silent)} silent maps made here, each the pinned "
        "bytes")
    return {"area": area, "closures": [c["id"] for c in record["closures"]], "store": str(folder / FLOOR_DIR),
            "silent_levels": sorted(silent)}


def mapladder_silent_moved(pinned: Optional[dict], block: dict) -> List[str]:
    """The keys of a silent level's bytes that moved since its pin (``mapladder_silent.moved_keys``)."""
    from .mapladder_silent import moved_keys
    return moved_keys(pinned or {}, block["pin_keys"])


__all__ = ["BARRIERS_RULE", "BASE_BELOW_M", "CUT_SIDE_M", "CUT_WINDOW_M", "ClosuresRefused", "DRAFT_SCHEMA", "FLOOR_DIR",
           "HEIGHT_M", "INTO_SOLID_M", "RADIUS_DELTA_M", "RECORD_KEY", "SCHEMA", "SETS", "SLAB_RULE", "THICKNESS_M",
           "WALK_CAP_WORLD_RULE", "check_point", "chord_of", "closure_of_world", "cut_test", "given_trips", "make",
           "pinned_given", "read_record", "record_path", "record_problems", "record_rel", "slab_of", "spread_problems",
           "trip_length", "truth_inputs", "walk_cap", "world_doc", "worlds_dir"]
