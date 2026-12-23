"""An indoor MapLadder area's free floor (owner decision O91): where the point body every run uses stands free and
walks, made from the colliders of the area's Isaac stage; and its episodes' starts, frozen lengths and bits on it.
Evaluation side: it reads truth.

Why: MapLadder's walkable rule gives every class its role table does not list the role of the nearest ground within
3 m (written for streets, where a pole hides the pavement under it), so indoors sofas, beds and tables became floor,
and G*, the starts and the frozen lengths ran through them. O91 takes an indoor area's ground truth from the scene
itself, by the scene audit's check that found the blocked starts.

The model (``make``; every size is the point's, ``mapnav_eval/sim/carrier/point-carrier.json``, or the spawn rule's,
``mapnav_eval.sim.spawn.SpawnParams``, but the cell, a resolution):

- the stage's collider triangles (``mapnav_eval.scenes.colliders``) in the area's box (``box_of``: the frame and the
  spawn rule's level radius and grid around it), sampled every half cell and binned into voxels of ``CELL_M`` x
  ``CELL_M`` x the point's ``sample_spacing_m``; a voxel's surface is walkable when a triangle in it lies within the
  point's slope limit from either side (the point's queries count a triangle from either side) and standable for the
  spawn rule when one faces up within the spawn rule's slope (the simulator's spawn ray sees front faces only);
- a NODE is the top voxel of a run with a walkable surface where the point's body fits: nothing in its own column up
  to the body's top (``height_m`` + ``clearance_m``), and nothing within its radius (``radius_m``) between the first
  height its step cannot climb (``max_step_up_m``) and its top: a lower solid within its radius is a step it climbs,
  as the carrier does (the scene audit's check);
- nodes of 8-neighbour cells join when their heights differ by no more than the point's step (the smaller of its step
  up and step down); the part so joined that holds the most of G*'s nodes (each by its cell's lowest node; a tie: the
  larger part, then the first) is what the point walks from where MapLadder drew its walks, furniture it climbs (O73)
  and all, and the height most of its nodes in the frame hold (a tie: the lower) is the area's GROUND LEVEL (an indoor
  area is one storey). A node is at ground level when it lies within the spawn rule's curb (``surface_match_m``: "the
  spawn surface or a curb off it") of it: a rug, a threshold, a shower tray are floor; a bed, a sofa, a table, a
  counter are not, as no start and no reference route belongs on furniture (O91);
- the FREE FLOOR is the part of the ground nodes, joined as above, that holds the most of G*'s nodes (each by its
  cell's lowest ground node): the floor the point walks from where MapLadder drew its walks. A cell holds at most one
  ground node (a column's nodes lie a body's height apart);
- a free-floor cell is a START when the spawn rule (``mapnav_eval.sim.spawn.plan``, the runner's own, on the voxels'
  columns: the highest standable surface that is neither an overhang nor a roof, its local level from its own height
  map, no legal mask, as for every MapLadder area) chooses its node at the cell's centre, and the point placed there
  passes the spawn's stance check (``stance_rule``: nothing within its reach lifts it more than the stance allows or
  meets its body); elsewhere the spawn rule would put a start on another surface (a table top over the floor), or the
  point would stand on what lies beside it (a low box, a bed's rail).

A closure world's free floor (RQ3: ``mapladder_closures``) is the same rule on the stage's colliders with the world's
barriers' triangles beside them (``make``'s ``barriers``: the block's record, kept in the floor's record as
``barriers``); a W0 floor's record has no such key, so its bytes are as before. A study may make a floor for another
radius of the point (``make``'s ``point``: the hold checks at the body's radius +- 0.10 m); such a floor is a check's,
never pinned.

Its files, in the area's store (``FOLDER``): ``floor_k.npy`` (int16, each frame cell's free-floor node height as
floor(z / dz), ``NO_FLOOR`` where none), ``start.npy`` (uint8, ``CODES``), ``walk_k.npy`` (int16, each frame cell's
lowest node of the part the point walks, furniture it climbs and all, ``NO_FLOOR`` where none: the start rule's walk)
and ``free_floor.json`` (the rule, the point's and the spawn rule's parameters, the grid, the stage's identity, the
truth it was made from (the frame, G*'s sha256: ``truth_problems``), the colliders read, the counts and each array's
sha256), which the area's manifest pins (``free_floor``); ``made.json`` beside them keeps what the bytes do not hold
(the times, the library versions). The same triangles always give the same bytes.

The episodes (``place_episodes``, from ``episode_draw.draw`` when the manifest pins a free floor): each keeps its drawn
goal, cell, seed and yaw and its walk on G* (``reference_route.gt_*``, which gives its length class); its start stays
where it was drawn when that point's cell is a start of the free floor that keeps the draw's rules, else it moves to
the nearest one that does by the point's walk (``START_RULE``: set out from the floor within the body's reach, or for
a start on furniture from where its walk on G* leaves it; never to another episode's start); its frozen length is the
shortest walk on the free floor into the goal's headline zone (``REF_DEFINITION``) and its bits the room graph's rule
along that walk (``BITS_RULE``). A goal whose zone the free floor does not reach is refused, never changed.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "mapnav.free_floor/1"
FOLDER = "truth/free_floor"
RECORD = "free_floor.json"
MADE = "made.json"
ARRAYS = {"floor_k": "floor_k.npy", "start": "start.npy", "walk_k": "walk_k.npy"}
CELL_M = 0.05             # a resolution: the draw samples a route every 5 cm (episode_draw.REF_STEP_M), a third of the
#                           point's radius
NO_FLOOR = -32768
NOT_FLOOR, START, SPAWN_ELSEWHERE, NO_STANCE = 0, 1, 2, 3
CODES = {NOT_FLOOR: "not on the free floor (a solid, a wall, a gap, a top the floor does not reach)",
         START: "on the free floor, the spawn rule chooses it, and the point placed there passes the spawn's stance "
                "check: a start here stands on the floor",
         SPAWN_ELSEWHERE: "on the free floor, but the spawn rule chooses another surface here (a top over it)",
         NO_STANCE: "on the free floor, and the spawn rule chooses it, but the point placed there would fail the "
                    "spawn's stance check: a solid within its reach lifts it beyond the stance's tolerance or meets "
                    "its body (stance_rule)"}
ZB = 1 << 20              # a voxel's key: its cell * ZB + its height index
CHUNK = 1_000_000         # triangles binned at a time
POINTS_PER_BATCH = 4_000_000
NODES_PER_BATCH = 8       # G* nodes' Dijkstras at a time (a row of 8-byte floats per free-floor cell each)
EPS = 1e-9
RULE = ("O91: an indoor area's free floor from the colliders of its Isaac stage: voxels of the triangles; a node where "
        "the point's body fits on a walkable surface (a lower solid within its radius is a step it climbs); at ground "
        "level when within the spawn rule's curb (surface_match_m) of the height most of the point's walked part holds "
        "(furniture tops are not floor); ground nodes joined within the point's step; the part holding the most of G*'s "
        "nodes, each by its cell's lowest node that faces up; a start where the spawn rule chooses that floor and the "
        "point placed there passes the spawn's stance check (mapnav_runner.free_floor)")
START_RULE = ("O91: a start stays where it was drawn when that point's cell is a start of the free floor from which "
              "the free floor reaches the goal's zone, more than the start rule's distance from the goal's footprint "
              "(O26) and inside the edge margin, and no earlier episode starts there; else it moves to the centre of "
              "the nearest such cell no earlier episode starts at, by the point's walk: over the part of the scene the "
              "point walks, furniture it climbs and all (each frame cell's lowest node of it, 8-neighbour steps within "
              "the point's step), from the drawn start's cell; where the body does not stand there, from the nearest "
              "cell of that part within the body's radius and a cell of it in a straight line (a start on the floor "
              "too close to something), else from the first cell of that part along the episode's walk on G* from "
              "its start (its points every 5 cm: a start on furniture leaves it the way MapLadder drew the walk, "
              "never to the nearest cell in a straight line, which can lie across a wall); a tie: the lower row, "
              "then the lower column")
REF_DEFINITION = ("O91: the ideal walk into the headline zone on the free floor: the shortest walk from the start over "
                  "the free floor's cells inside the edge margin (from the start to its cell's centre, then "
                  "8-neighbour steps within the point's step) to a cell whose centre lies in the headline zone of the "
                  "goal's footprint, shortened by line of sight over those cells; measured along it to its first point "
                  "in the zone")
BITS_RULE = ("O91: the room graph's rule (route_bits) along the walk on the free floor: the walk read as G* nodes, each "
             "of its points every 5 cm as the G* node nearest it over the free floor (8-neighbour steps; a node off the "
             "free floor from the free floor's cell nearest it; distances to the micrometre, a tie: the first node in "
             "G*); the places those nodes are members of (none on a way's chain), log2(ways - 1) per place passed, the "
             "goal's own place not counted")
DIST_DECIMALS = 6         # free-floor distances compared to the micrometre: a tie is a tie, not a rounding
STORED_DECIMALS = 4       # a reference polyline's points as its row stores them (episode_draw._r)


class FloorRefused(ValueError):
    """The free floor cannot be made, read or walked (one line)."""


# ----- the grid -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    """The frame's cells (``n`` x ``n`` of ``cell_m`` from its corner x0, y0) inside the box's (``pad`` more cells each
    side); heights in bins of ``dz_m`` (floor(z / dz_m))."""
    x0: float
    y0: float
    side_m: float
    cell_m: float
    dz_m: float
    pad: int

    @property
    def n(self) -> int:
        return int(math.ceil(self.side_m / self.cell_m - EPS))

    @property
    def nb(self) -> int:
        return self.n + 2 * self.pad

    @property
    def bx0(self) -> float:
        return self.x0 - self.pad * self.cell_m

    @property
    def by0(self) -> float:
        return self.y0 - self.pad * self.cell_m

    def box(self) -> Tuple[float, float, float, float]:
        return (self.bx0, self.by0, self.bx0 + self.nb * self.cell_m, self.by0 + self.nb * self.cell_m)

    def as_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "side_m": self.side_m, "cell_m": self.cell_m, "dz_m": self.dz_m,
                "n": self.n, "box_pad_cells": self.pad}


def point_params():
    """(the point body every run uses: its ``CarrierParams``, their sha256), from the carrier's default config."""
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    params = load_config(DEFAULT_CONFIG)["params"]
    return params, params.sha256()


def grid_of(frame: dict, point, spawn) -> Grid:
    """The grid of an area's frame: its box reaches the spawn rule's height map around every frame cell (the level
    radius and one cell of the height map's grid)."""
    return Grid(x0=float(frame["x0"]), y0=float(frame["y0"]), side_m=float(frame["extent_m"]), cell_m=CELL_M,
                dz_m=float(point.sample_spacing_m),
                pad=int(math.ceil((spawn.level_radius_m + spawn.grid_m) / CELL_M - EPS)))


def spawn_params():
    """The spawn rule's parameters as a run's spawn takes them (``mapnav_eval.sim.backend_sim``, ``_spawn``): the
    stance's nominal trunk height the executor's (``ExecutorParams.nominal_base_height_m``)."""
    from mapnav_eval.sim.params import ExecutorParams
    from mapnav_eval.sim.spawn import SpawnParams
    return SpawnParams(base_nominal_m=ExecutorParams().nominal_base_height_m)


def box_of(frame: dict) -> Tuple[float, float, float, float]:
    """The box the colliders are read in (x0, y0, x1, y1): the frame's grid's (``grid_of``)."""
    point, _ = point_params()
    return grid_of(frame, point, spawn_params()).box()


def body_rule(point, dz: float, cell: float) -> dict:
    """The node test in voxels: the body's top over its surface (``top_k``), the first height its step cannot climb
    (``up_k``), the cells within its radius (``offsets``) and its step between nodes (``step_k``)."""
    r = point.radius_m
    reach = int(math.floor(r / cell + EPS))
    return {"top_k": int(math.ceil((point.height_m + point.clearance_m) / dz - EPS)),
            "up_k": int(math.floor(point.max_step_up_m / dz + EPS)) + 1,
            "step_k": int(math.floor(min(point.max_step_up_m, point.max_step_down_m) / dz + EPS)),
            "offsets": [(dx, dy) for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1)
                        if (dx or dy) and math.hypot(dx, dy) * cell <= r + EPS]}


def stance_rule(point, spawn, dz: float, cell: float) -> dict:
    """The spawn's stance check in voxels, a start cell's test. The point placed at a cell's centre
    (``mapnav_eval.sim.carrier.carrier.Carrier.place``) lets its bottom sphere down onto the highest solid within its
    radius and stands its ``base_height_m`` over where that sphere rests; the stance (``mapnav_eval.sim.spawn.verify``)
    wants its trunk ``base_nominal_m`` +- ``base_tol_m`` over the ground under it. So a solid may lift it by at most
    ``lift_max_m`` = ``base_nominal_m`` + ``base_tol_m`` - ``base_height_m``. Resting on a solid at the horizontal
    distance rho, the sphere stands at that solid's top + sqrt(r^2 - rho^2) - r; a solid wholly above the body so
    lifted (its top sphere, ``height_m`` + ``clearance_m`` - r over where it stands) meets nothing. For each cell
    within the radius of the centre (by its nearest point: ``bands``, (dx, dy, lo, hi)), the bins over the ground
    node's from ``lo`` to ``hi`` hold such a solid, each bound taken the worse way within the bins (the ground at the
    bottom of its bin for a lift, at the top for the body's top; a solid's top at the top of its bin, its bottom at the
    bottom); no voxel may lie there. A cell's column holds what lies anywhere in it, so the ground under its centre may
    lie lower than its node where the node's run of voxels reaches down it (a solid's edge in the cell, its top the
    node): that run may reach at most ``below_max`` bins down (a lift within the stance from the run's foot to the
    node), and the bands' lower bounds count from the run's foot. The walk's node test (``body_rule``) is unchanged: the
    point still climbs what it may not start beside."""
    r = point.radius_m
    lift = spawn.base_nominal_m + spawn.base_tol_m - point.base_height_m
    if lift < 0.0 or point.base_height_m < spawn.base_nominal_m - spawn.base_tol_m:
        raise FloorRefused(f"the point's base height ({point.base_height_m} m) is outside the spawn's stance "
                           f"({spawn.base_nominal_m} +- {spawn.base_tol_m} m): no cell is a start")
    top = point.height_m + point.clearance_m - r          # the top sphere's centre over where the point stands
    reach = int(math.ceil(r / cell + 0.5))
    bands = []
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            rho = cell * math.hypot(max(abs(dx) - 0.5, 0.0), max(abs(dy) - 0.5, 0.0))
            if rho >= r - EPS:
                continue
            d = math.sqrt(r * r - rho * rho)
            lo = 1                                        # the lowest bin whose solid would lift it too far
            while (lo + 1) * dz + d - r <= lift - EPS:
                lo += 1
            hi = lo                                       # the highest bin whose solid would meet it so lifted
            while hi * dz < lift + top + d - EPS:
                hi += 1
            bands.append((dx, dy, lo, hi))
    below = 0                                             # how far a node's run may reach down its own column
    while (below + 2) * dz <= lift - EPS:
        below += 1
    return {"lift_max_m": round(lift, 9), "below_max": below, "bands": bands}


def stance_ok(keys, nodes, grid: Grid, stance: dict):
    """Whether the point placed on each node (keys sorted) passes the stance (``stance_rule``): its run reaching no
    more than ``below_max`` bins down its column, and no voxel in its bands (counted from the run's foot)."""
    import numpy as np
    nb = grid.nb
    cell, k = nodes // ZB, nodes % ZB
    cx, cy = cell % nb, cell // nb
    run, going = np.zeros(len(nodes), np.int64), np.ones(len(nodes), bool)
    for m in range(1, stance["below_max"] + 2):
        going &= _count(keys, cell, k - m, k - m) > 0
        run += going
    ok = run <= stance["below_max"]
    foot = k - run
    for dx, dy, lo, hi in stance["bands"]:
        tx, ty = cx + dx, cy + dy
        inside = (tx >= 0) & (tx < nb) & (ty >= 0) & (ty < nb)
        ok &= ~((_count(keys, np.where(inside, ty * nb + tx, 0), foot + lo, k + hi) > 0) & inside)
    return ok


def stance_record(stance: dict) -> dict:
    """The stance rule as the free floor's record keeps it (the area check compares it with this checkout's)."""
    return {"lift_max_m": stance["lift_max_m"], "below_max": stance["below_max"],
            "bands": [list(b) for b in stance["bands"]],
            "rule": "a start cell's: its node's run of voxels reaching at most below_max bins down its own column, "
                    "and no voxel in any band (dx, dy, lo, hi: the bins of the cell dx, dy cells off it, from lo over "
                    "the run's foot to hi over the node, where a solid would lift the point placed there more than "
                    "lift_max_m or meet its body so lifted; mapnav_runner.free_floor.stance_rule)"}


def stance_now(grid_record: dict) -> dict:
    """The stance rule of this checkout's point and spawn (``point_params``, ``spawn_params``) on a free floor's grid,
    as its record keeps it."""
    point, _ = point_params()
    return stance_record(stance_rule(point, spawn_params(), float(grid_record["dz_m"]), float(grid_record["cell_m"])))


# ----- the voxels -----------------------------------------------------------------------------------------------------
def _reduce(keys, flags):
    """The sorted unique keys and the OR of each one's flags."""
    import numpy as np
    if not len(keys):
        return keys, flags
    o = np.argsort(keys, kind="stable")
    keys, flags = keys[o], flags[o]
    starts = np.nonzero(np.r_[True, keys[1:] != keys[:-1]])[0]
    return keys[starts], np.bitwise_or.reduceat(flags, starts)


def voxelize(tri, grid: Grid, walk_nz: float, spawn_nz: float):
    """(the voxels' keys int64 sorted, their flags uint8, the height index of key height 0): every triangle with an
    area sampled every half cell (a smaller one at its centroid); flag bit 0 a surface the point walks (|normal z| >=
    ``walk_nz``), bit 1 one the spawn ray stands on (normal z >= ``spawn_nz``: it faces up)."""
    import numpy as np
    if len(tri) == 0:
        raise FloorRefused("the stage has no collider in the area's box")
    kmin = int(math.floor(float(np.min(tri[:, :, 2])) / grid.dz_m)) - 1
    nb, cell, dz, half = grid.nb, grid.cell_m, grid.dz_m, grid.cell_m / 2.0
    parts_k, parts_f = [], []
    for s in range(0, len(tri), CHUNK):
        t = np.asarray(tri[s:s + CHUNK], dtype=np.float64)
        ab, ac = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        n = np.stack([ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1], ab[:, 2] * ac[:, 0] - ab[:, 0] * ac[:, 2],
                      ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]], axis=1)
        size = np.sqrt(n[:, 0] * n[:, 0] + n[:, 1] * n[:, 1] + n[:, 2] * n[:, 2])
        has = size > 0
        t, n, size = t[has], n[has], size[has]
        nz = n[:, 2] / size
        flag = (np.abs(nz) >= walk_nz).astype(np.uint8) | ((nz >= spawn_nz).astype(np.uint8) << 1)
        edge = np.maximum.reduce([np.sqrt(((t[:, 1] - t[:, 0]) ** 2).sum(1)),
                                  np.sqrt(((t[:, 2] - t[:, 0]) ** 2).sum(1)),
                                  np.sqrt(((t[:, 2] - t[:, 1]) ** 2).sum(1))])
        m = np.where(edge < half, 0, np.ceil(edge / half)).astype(np.int64)
        keys_l, flags_l = [], []
        for mm in np.unique(m):
            idx = np.nonzero(m == mm)[0]
            if mm == 0:
                u = v = np.array([1.0 / 3.0])
            else:
                i, j = np.meshgrid(np.arange(mm + 1), np.arange(mm + 1), indexing="ij")
                sel = (i + j) <= mm
                u, v = i[sel] / mm, j[sel] / mm
            per = max(1, POINTS_PER_BATCH // len(u))
            for a in range(0, len(idx), per):
                tt = t[idx[a:a + per]]
                p = (tt[:, None, 0, :] + (tt[:, None, 1, :] - tt[:, None, 0, :]) * u[None, :, None]
                     + (tt[:, None, 2, :] - tt[:, None, 0, :]) * v[None, :, None]).reshape(-1, 3)
                ix = np.floor((p[:, 0] - grid.bx0) / cell).astype(np.int64)
                iy = np.floor((p[:, 1] - grid.by0) / cell).astype(np.int64)
                iz = np.floor(p[:, 2] / dz).astype(np.int64) - kmin
                ok = (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb) & (iz >= 0) & (iz < ZB)
                k, f = _reduce((iy[ok] * nb + ix[ok]) * ZB + iz[ok], np.repeat(flag[idx[a:a + per]], len(u))[ok])
                keys_l.append(k)
                flags_l.append(f)
        k, f = _reduce(np.concatenate(keys_l), np.concatenate(flags_l))
        parts_k.append(k)
        parts_f.append(f)
    keys, flags = _reduce(np.concatenate(parts_k), np.concatenate(parts_f))
    return keys, flags, kmin


def _count(keys, cells, lo, hi):
    """How many voxels each cell holds between the height indices lo and hi."""
    import numpy as np
    return np.maximum(np.searchsorted(keys, cells * ZB + hi, "right")
                      - np.searchsorted(keys, cells * ZB + np.maximum(lo, 0), "left"), 0)


def nodes_of(keys, flags, grid: Grid, rule: dict):
    """(the nodes' keys sorted, the node graph's edges i, j, whether each node faces up): the voxels the point stands
    on, joined within its step; a node faces up when a triangle in its voxel does (``voxelize``'s bit 1)."""
    import numpy as np
    nb = grid.nb
    top = np.ones(len(keys), bool)
    top[:-1] = keys[1:] != keys[:-1] + 1
    cand = np.nonzero(top & ((flags & 1) > 0))[0]
    cell, k = keys[cand] // ZB, keys[cand] % ZB
    free = _count(keys, cell, k + 1, k + rule["top_k"]) == 0
    cx, cy = cell % nb, cell // nb
    for dx, dy in rule["offsets"]:
        tx, ty = cx + dx, cy + dy
        inside = (tx >= 0) & (tx < nb) & (ty >= 0) & (ty < nb)
        hit = _count(keys, np.where(inside, ty * nb + tx, 0), k + rule["up_k"], k + rule["top_k"]) > 0
        free &= ~(hit & inside)
    node = keys[cand][free]
    up = (flags[cand][free] & 2) > 0
    s = rule["step_k"]
    ncell, nk = node // ZB, node % ZB
    nx, ny = ncell % nb, ncell // nb
    ei, ej = [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        tx, ty = nx + dx, ny + dy
        ok = (tx >= 0) & (tx < nb) & (ty >= 0) & (ty < nb)
        tcell = ty * nb + tx
        lo = np.searchsorted(node, tcell * ZB + np.maximum(nk - s, 0), "left")
        hi = np.searchsorted(node, tcell * ZB + nk + s, "right")
        for extra in range(2):        # a cell's nodes lie a body's height apart: at most two within a step
            j = lo + extra
            good = ok & (j < hi)
            ei.append(np.nonzero(good)[0])
            ej.append(j[good])
    return node, np.concatenate(ei), np.concatenate(ej), up


def main_part(node, ei, ej, grid: Grid, gstar: dict, ground, up):
    """(every node's part, the free floor's part, its votes): of the ground nodes (``ground``) joined by ``ei``, ``ej``,
    the part holding the most of G*'s nodes, each by its cell's lowest ground node that faces up (``up``: the spawn
    ray's side; a solid floor's underside is no floor of the point); a tie: the larger part, then the first."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nn = len(node)
    if not nn or not ground.any():
        raise FloorRefused("no voxel of the stage has room for the point's body at ground level")
    _, label = connected_components(coo_matrix((np.ones(len(ei), np.int8), (ei, ej)), shape=(nn, nn)).tocsr(),
                                    directed=False)
    votes = collections.Counter()
    for nd in gstar["nodes"]:
        ix = int(math.floor((nd["x"] - grid.bx0) / grid.cell_m))
        iy = int(math.floor((nd["y"] - grid.by0) / grid.cell_m))
        if not (0 <= ix < grid.nb and 0 <= iy < grid.nb):
            continue
        c = iy * grid.nb + ix
        for at in range(int(np.searchsorted(node, c * ZB)), int(np.searchsorted(node, (c + 1) * ZB))):
            if ground[at] and up[at]:
                votes[int(label[at])] += 1
                break
    if not votes:
        raise FloorRefused("no node of G* stands on a ground node of the point: no part of them is the floor")
    sizes = np.bincount(label)
    best = max(votes, key=lambda lab: (votes[lab], int(sizes[lab]), -lab))
    return label, int(best), votes


# ----- the spawn rule on the voxels -----------------------------------------------------------------------------------
class VoxelRays:
    """The spawn rule's two queries (``mapnav_eval.sim.spawn``) answered by the voxels' columns: ``rays_down`` gives the
    top of each run holding an up-facing standable surface, at its voxel's centre; ``clearance_up`` the free height
    from a surface to the next voxel above it (either side, as the simulator's upward ray)."""

    def __init__(self, keys, flags, grid: Grid, kmin: int):
        self.keys, self.flags, self.grid, self.kmin = keys, flags, grid, kmin

    def _column(self, x: float, y: float):
        import numpy as np
        g = self.grid
        ix, iy = int(math.floor((x - g.bx0) / g.cell_m)), int(math.floor((y - g.by0) / g.cell_m))
        if not (0 <= ix < g.nb and 0 <= iy < g.nb):
            return None, None
        c = iy * g.nb + ix
        lo, hi = np.searchsorted(self.keys, c * ZB), np.searchsorted(self.keys, c * ZB + ZB - 1, "right")
        return self.keys[lo:hi] % ZB, self.flags[lo:hi]

    def z_of(self, k: int) -> float:
        return (int(k) + self.kmin + 0.5) * self.grid.dz_m

    def rays_down(self, x: float, y: float) -> List[Tuple[float, float]]:
        ks, fs = self._column(x, y)
        if ks is None:
            return []
        return [(self.z_of(ks[i]), 1.0) for i in range(len(ks))
                if (i + 1 == len(ks) or ks[i + 1] != ks[i] + 1) and fs[i] & 2]

    def clearance_up(self, x: float, y: float, z: float, length: float = 20.0) -> float:
        import numpy as np
        ks, _ = self._column(x, y)
        if ks is None:
            return math.inf
        k = int(round(z / self.grid.dz_m - 0.5)) - self.kmin
        above = ks[np.searchsorted(ks, k, "right"):]
        if not len(above):
            return math.inf
        gap = (int(above[0]) - k) * self.grid.dz_m
        return gap if gap <= length else math.inf


def spawn_choices(cols, rows, rays: VoxelRays, grid: Grid, spawn):
    """The height bin of the surface the spawn rule chooses (``NO_FLOOR``: none) at the centre of each frame cell given
    by its column and row: its ``plan``, with its height map and no legal mask."""
    import numpy as np
    from mapnav_eval.sim import spawn as sp
    hm = sp.HeightMap(rays, spawn)
    chosen = np.full(len(cols), NO_FLOOR, np.int64)
    for t, (i, j) in enumerate(zip(cols.tolist(), rows.tolist())):
        z = sp.plan(rays, grid.x0 + (i + 0.5) * grid.cell_m, grid.y0 + (j + 0.5) * grid.cell_m, hm, spawn)["chosen_z"]
        if z is not None:
            chosen[t] = int(round(z / grid.dz_m - 0.5))
    return chosen


# ----- making the files -----------------------------------------------------------------------------------------------
def npy_bytes(array) -> bytes:
    """An array as an .npy file of format 1.0: its bytes depend on its dtype, shape and values only."""
    import numpy as np
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False)
    return buf.getvalue()


def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def truth_of(frame: dict, gstar_sha256: str) -> dict:
    """The truth a free floor is made from: the area's frame and its G* file's sha256."""
    return {"frame": {k: float(frame[k]) for k in ("x0", "y0", "extent_m")}, "gt_graph_sha256": gstar_sha256}


def truth_problems(record: dict, frame: dict, gstar_sha256: str) -> Optional[str]:
    """Why a free floor does not serve this truth (None: it does): made from another frame or another G*, as after
    the area's truth is pinned again."""
    made = record.get("truth")
    if made != truth_of(frame, gstar_sha256):
        return ("it was made from another frame or G* than the area's (" + (
            "a record without its truth" if made is None else f"G* {str(made.get('gt_graph_sha256'))[:12]}..., the "
            f"area's {gstar_sha256[:12]}...") + ")")
    return None


def make(tri, frame: dict, gstar: dict, *, area: str, stage: dict, colliders: dict, gstar_sha256: str,
         log=print, barriers: Optional[dict] = None, point=None) -> Tuple[Dict[str, bytes], dict]:
    """The free floor of an area from its stage's collider triangles in its box (``box_of``): ({file name: bytes}, its
    record). ``stage``: the stage's scene and identity (its prepared manifest's); ``colliders``: the reader's record;
    ``gstar_sha256``: the sha256 of the G* file ``gstar`` was read from (the record's ``truth``, with the frame: a free
    floor serves the truth it was made from only, ``truth_problems``). ``barriers``: the record of a world's barriers
    whose triangles ``tri`` holds beside the stage's (a closure world's floor, module docstring), kept as the record's
    ``barriers``; ``point``: the point's parameters in place of its own (a check's floor, never a pinned one)."""
    import time
    import numpy as np
    t0 = time.time()
    point, point_sha = point_params() if point is None else (point, point.sha256())
    spawn = spawn_params()
    grid = grid_of(frame, point, spawn)
    rule = body_rule(point, grid.dz_m, grid.cell_m)
    stance = stance_rule(point, spawn, grid.dz_m, grid.cell_m)
    keys, flags, kmin = voxelize(tri, grid, math.cos(math.radians(point.max_slope_deg)), spawn.normal_min_z)
    log(f"{area}: {len(tri)} triangles, {len(keys)} voxels ({time.time() - t0:.0f} s)")
    node, ei, ej, up = nodes_of(keys, flags, grid, rule)
    ncell, ks = node // ZB, node % ZB + kmin
    cx, cy = ncell % grid.nb - grid.pad, ncell // grid.nb - grid.pad
    inside = (cx >= 0) & (cx < grid.n) & (cy >= 0) & (cy < grid.n)
    every = np.ones(len(node), bool)
    label, main, _ = main_part(node, ei, ej, grid, gstar, every, up)      # the part the point walks, furniture and all
    walked = inside & (label == main)
    if walked.any() and (ks[walked].min() <= NO_FLOOR or ks[walked].max() > np.iinfo(np.int16).max):
        raise FloorRefused(f"{area}: the walked part's heights do not fit its file's int16 bins")
    wi = np.nonzero(walked)[0]                          # nodes are sorted by cell, then height: each cell's first
    wi = wi[np.r_[True, ncell[wi][1:] != ncell[wi][:-1]]] if len(wi) else wi
    walk_k = np.full((grid.n, grid.n), NO_FLOOR, np.int16)
    walk_k[cy[wi], cx[wi]] = ks[wi].astype(np.int16)
    bins, counts = np.unique(ks[walked], return_counts=True)
    level_k = int(bins[np.argmax(counts)])                                  # the floor's height (a tie: the lower)
    ground = inside & (np.abs(ks - level_k) * grid.dz_m <= spawn.surface_match_m + EPS)
    both = ground[ei] & ground[ej]
    label, main, votes = main_part(node, ei[both], ej[both], grid, gstar, ground, up)
    on = ground & (label == main)
    fcell = cy[on] * grid.n + cx[on]
    if len(np.unique(fcell)) != len(fcell):                 # ground nodes lie a body's height apart: one a cell
        raise FloorRefused(f"{area}: the free floor holds two ground nodes in one cell")
    if on.any() and (ks[on].min() <= NO_FLOOR or ks[on].max() > np.iinfo(np.int16).max):
        raise FloorRefused(f"{area}: the free floor's heights do not fit its file's int16 bins")
    floor_k = np.full((grid.n, grid.n), NO_FLOOR, np.int16)
    floor_k[cy[on], cx[on]] = ks[on].astype(np.int16)
    log(f"{area}: {len(node)} nodes, {int(ground.sum())} at ground level, the free floor {int(on.sum())} of them; "
        f"the spawn rule at each ({time.time() - t0:.0f} s)")
    chosen = spawn_choices(cx[on], cy[on], VoxelRays(keys, flags, grid, kmin), grid, spawn)
    stands = stance_ok(keys, node[on], grid, stance)
    codes = np.zeros((grid.n, grid.n), np.uint8)
    codes[cy[on], cx[on]] = np.where(chosen != ks[on], SPAWN_ELSEWHERE, np.where(stands, START, NO_STANCE))
    raw = {ARRAYS["floor_k"]: npy_bytes(floor_k), ARRAYS["start"]: npy_bytes(codes),
           ARRAYS["walk_k"]: npy_bytes(walk_k)}
    heights = ks[on]
    record = {
        "schema": SCHEMA, "area": f"area_{area}", "rule": RULE, "stage": stage,
        "truth": truth_of(frame, gstar_sha256),
        "colliders": {**{k: colliders.get(k) for k in ("colliders", "mesh_colliders", "merge_colliders", "planes",
                                                         "meshes", "left_handed", "mirrored", "no_shape", "paint",
                                                         "triangles", "meters_per_unit")},
                      "box": [round(v, 6) for v in grid.box()],
                      "paths_sha256": hashlib.sha256("\n".join(colliders.get("paths") or []).encode()).hexdigest(),
                      "reader": "mapnav_eval.scenes.colliders"},
        "point": {**{k: getattr(point, k) for k in ("radius_m", "height_m", "base_height_m", "clearance_m",
                                                    "max_step_up_m", "max_step_down_m", "max_slope_deg",
                                                    "sample_spacing_m")},
                  "params_sha256": point_sha},
        "body_rule": {**{k: v for k, v in rule.items() if k != "offsets"}, "offsets": len(rule["offsets"])},
        "stance_rule": stance_record(stance),
        "spawn": spawn.as_dict(), "grid": grid.as_dict(),
        "ground_level": {"k": level_k, "z_m": round((level_k + 0.5) * grid.dz_m, 4),
                         "within_m": spawn.surface_match_m,
                         "rule": "the height most of the point's walked part holds in the frame; a node within the "
                                 "spawn rule's curb (surface_match_m) of it is at ground level"},
        "counts": {"triangles": int(len(tri)), "voxels": int(len(keys)), "nodes": int(len(node)),
                   "nodes_in_the_frame": int(inside.sum()), "walked_part_nodes_in_the_frame": int(walked.sum()),
                   "walked_part_cells": int((walk_k != NO_FLOOR).sum()),
                   "nodes_at_ground_level": int(ground.sum()),
                   "nodes_over_ground_level_in_the_frame": int((inside & ~ground).sum()),
                   "ground_parts": int(len(np.unique(label[ground]))), "free_floor_cells": int(on.sum()),
                   "free_floor_area_m2": round(float(on.sum()) * grid.cell_m ** 2, 4),
                   "start_cells": int((codes == START).sum()),
                   "spawn_elsewhere_cells": int((codes == SPAWN_ELSEWHERE).sum()),
                   "no_stance_cells": int((codes == NO_STANCE).sum()),
                   "height_k": ([int(heights.min()), int(np.median(heights)), int(heights.max())] if len(heights)
                                else None),
                   "gstar_nodes": len(gstar["nodes"]), "gstar_nodes_on_a_ground_node": int(sum(votes.values())),
                   "gstar_nodes_on_the_free_floor": int(votes[main])},
        "codes": {str(k): v for k, v in CODES.items()}, "no_floor": NO_FLOOR,
        "files": {name: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for name, b in sorted(raw.items())},
    }
    if barriers is not None:                    # a closure world's floor: the barriers its triangles hold
        record["barriers"] = dict(barriers)
    raw[RECORD] = json_bytes(record)
    return raw, record


def made_record(record: dict, seconds: float, colliders: dict) -> bytes:
    """``made.json``: what the pinned bytes do not hold."""
    import numpy
    import scipy
    return json_bytes({"area": record["area"], "seconds": round(seconds, 1),
                       "colliders_seconds": colliders.get("seconds"),
                       "libraries": {"numpy": numpy.__version__, "scipy": scipy.__version__},
                       "record_sha256": hashlib.sha256(json_bytes(record)).hexdigest()})


# ----- reading --------------------------------------------------------------------------------------------------------
class FreeFloor:
    """A free floor as its files hold it (``read``): its grid, each frame cell's free-floor node height, start code and
    lowest node of the part the point walks (``walk_k``: furniture it climbs and all)."""

    def __init__(self, record: dict, floor_k, start, walk_k, sha256: str):
        g = record["grid"]
        self.record, self.sha256 = record, sha256
        self.grid = Grid(x0=g["x0"], y0=g["y0"], side_m=g["side_m"], cell_m=g["cell_m"], dz_m=g["dz_m"],
                         pad=g["box_pad_cells"])
        if any(a.shape != (self.grid.n, self.grid.n) for a in (floor_k, start, walk_k)):
            raise FloorRefused(f"the free floor's arrays are not its grid's {self.grid.n} x {self.grid.n}")
        self.floor_k, self.start, self.walk_k = floor_k, start, walk_k
        self.step_k = int(record["body_rule"]["step_k"])
        self._graphs: Dict[tuple, tuple] = {}
        self._near: Dict[str, object] = {}

    @property
    def n(self) -> int:
        return self.grid.n

    def cell_of(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """(column, row) of the frame cell holding (x, y); None outside the frame's cells."""
        g = self.grid
        i, j = int(math.floor((x - g.x0) / g.cell_m)), int(math.floor((y - g.y0) / g.cell_m))
        return (i, j) if 0 <= i < g.n and 0 <= j < g.n else None

    def centre(self, i: int, j: int) -> Tuple[float, float]:
        g = self.grid
        return (g.x0 + (i + 0.5) * g.cell_m, g.y0 + (j + 0.5) * g.cell_m)

    def code_at(self, x: float, y: float) -> int:
        c = self.cell_of(x, y)
        return NOT_FLOOR if c is None else int(self.start[c[1], c[0]])

    def walk_cells(self, margin_m: float):
        """The free floor's cells whose centres lie at least ``margin_m`` inside the frame (bool, rows x columns)."""
        import numpy as np
        g = self.grid
        c = g.x0 + (np.arange(g.n) + 0.5) * g.cell_m
        r = g.y0 + (np.arange(g.n) + 0.5) * g.cell_m
        okx = (c >= g.x0 + margin_m) & (c <= g.x0 + g.side_m - margin_m)
        oky = (r >= g.y0 + margin_m) & (r <= g.y0 + g.side_m - margin_m)
        return (self.floor_k != NO_FLOOR) & oky[:, None] & okx[None, :]

    def graph(self, margin_m: float):
        """(the walk's cells, their index grid, the CSR matrix of 8-neighbour steps between them within the point's
        step, weighted by the distance of their centres, their rows, their columns)."""
        return self._graph(("floor", margin_m), self.walk_cells(margin_m), self.floor_k)

    def walked_graph(self):
        """``graph``'s tuple for the part the point walks (``walk_k``) in the whole frame."""
        return self._graph(("walked",), self.walk_k != NO_FLOOR, self.walk_k)

    def _graph(self, key, mask, heights):
        import numpy as np
        from scipy.sparse import coo_matrix
        if key in self._graphs:
            return self._graphs[key]
        idx = np.full(mask.shape, -1, np.int64)
        rows, cols = np.nonzero(mask)
        idx[rows, cols] = np.arange(len(rows))
        k = heights.astype(np.int64)
        ei, ej, ew = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            r2, c2 = rows + dy, cols + dx
            ok = (r2 >= 0) & (r2 < self.n) & (c2 >= 0) & (c2 < self.n)
            a, r2, c2 = np.nonzero(ok)[0], r2[ok], c2[ok]
            b = idx[r2, c2]
            good = (b >= 0) & (np.abs(k[rows[a], cols[a]] - k[r2, c2]) <= self.step_k)
            ei.append(a[good])
            ej.append(b[good])
            ew.append(np.full(int(good.sum()), self.grid.cell_m * math.hypot(dx, dy)))
        ei, ej, ew = np.concatenate(ei), np.concatenate(ej), np.concatenate(ew)
        m = coo_matrix((np.r_[ew, ew], (np.r_[ei, ej], np.r_[ej, ei])), shape=(len(rows), len(rows))).tocsr()
        self._graphs[key] = (mask, idx, m, rows, cols)
        return self._graphs[key]

    def node_proxies(self, gstar: dict) -> List[Tuple[int, float]]:
        """Each G* node's cell on the free floor (its index in ``graph(0)``) and its distance from it: the cell whose
        centre is nearest the node (a tie: the lower row, then the lower column)."""
        import numpy as np
        mask, idx, m, rows, cols = self.graph(0.0)
        g = self.grid
        xs, ys = g.x0 + (cols + 0.5) * g.cell_m, g.y0 + (rows + 0.5) * g.cell_m
        out = []
        for nd in gstar["nodes"]:
            d = np.hypot(xs - nd["x"], ys - nd["y"])
            tie = np.nonzero(d == d.min())[0]                      # the nearest; a tie: the lower row, then column
            t = int(tie[np.lexsort((cols[tie], rows[tie]))[0]])
            out.append((t, float(d[t])))
        return out

    def nearest_nodes(self, gstar: dict):
        """Each frame cell's G* node nearest it over the free floor (its index in G*'s nodes; -1 off the free floor or
        where none reaches): distances from each node's cell (``node_proxies``) plus its distance from it, by scipy's
        Dijkstra on ``graph(0)``, to the micrometre; a tie: the first node in G*."""
        import numpy as np
        from scipy.sparse.csgraph import dijkstra
        key = hashlib.sha256(json.dumps([[n["id"], n["x"], n["y"]] for n in gstar["nodes"]]).encode()).hexdigest()
        if key not in self._near:
            mask, idx, m, rows, cols = self.graph(0.0)
            proxies = self.node_proxies(gstar)
            best_d = np.full(len(rows), np.inf)
            best = np.full(len(rows), -1, np.int64)
            for s in range(0, len(proxies), NODES_PER_BATCH):
                part = proxies[s:s + NODES_PER_BATCH]
                D = np.atleast_2d(dijkstra(m, directed=False, indices=[t for t, _ in part]))
                for j, (_, off) in enumerate(part):
                    d = np.round(D[j] + off, DIST_DECIMALS)
                    better = d < best_d
                    best_d[better], best[better] = d[better], s + j
            near = np.full(self.floor_k.shape, -1, np.int64)
            near[rows, cols] = best
            self._near[key] = near
        return self._near[key]

    def line_ok(self, p, q, mask) -> bool:
        """Whether the straight line from p to q stays on the walk's cells: its points p + (q - p) (s / n), s = 1 ... n,
        n = ceil(|q - p| / half a cell), each on a walk cell within the point's step of the last (the area check
        replays these points: ``episode_checks.check_free_lengths``)."""
        g = self.grid
        c = self.cell_of(*p)
        if c is None or not mask[c[1], c[0]]:
            return False
        k = int(self.floor_k[c[1], c[0]])
        steps = max(1, int(math.ceil(math.dist(p, q) / (g.cell_m / 2.0))))
        for s in range(1, steps + 1):
            t = s / steps
            c = self.cell_of(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
            if c is None or not mask[c[1], c[0]]:
                return False
            kk = int(self.floor_k[c[1], c[0]])
            if abs(kk - k) > self.step_k:
                return False
            k = kk
        return True

    def smooth(self, pts: List[Tuple[float, float]], mask) -> List[Tuple[float, float]]:
        """A walk shortened by line of sight on the walk's cells: from each kept point on to the furthest later point
        it sees (by doubling, then halving)."""
        if len(pts) < 3:
            return list(pts)
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            step, best = 1, i + 1
            while i + step < len(pts) and self.line_ok(pts[i], pts[i + step], mask):
                best = i + step
                step *= 2
            lo, hi = best, min(len(pts) - 1, i + step)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if self.line_ok(pts[i], pts[mid], mask):
                    lo = mid
                else:
                    hi = mid
            out.append(pts[lo])
            i = lo
        return out


def read(folder: Path, pin: Optional[dict], sub: str = FOLDER) -> FreeFloor:
    """The free floor in an area's store folder (``sub``: ``FOLDER``, or a closure world's, ``mapladder_closures``), its
    record checked against the pin and each array against the record (``FloorRefused`` naming what is wrong)."""
    import numpy as np
    base = Path(folder) / sub
    if not pin:
        raise FloorRefused("the area's manifest pins no free floor")
    path = base / RECORD
    if not path.is_file():
        raise FloorRefused(f"{path} is missing")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != pin["sha256"]:
        raise FloorRefused(f"{path} has sha256 {digest}, the manifest pins {pin['sha256']}")
    record = json.loads(raw)
    arrays = {}
    for name, file in ARRAYS.items():
        p = base / file
        if not p.is_file():
            raise FloorRefused(f"{p} is missing")
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["files"][file]["sha256"]:
            raise FloorRefused(f"{p} is not the file its record pins")
        arrays[name] = np.load(io.BytesIO(data), allow_pickle=False)
    return FreeFloor(record, arrays["floor_k"], arrays["start"], arrays["walk_k"], digest)


# ----- the episodes on the free floor ---------------------------------------------------------------------------------
@dataclass
class Walks:
    """One goal's walks on the free floor: each walk cell's distance to the zone and its next cell on the way."""
    dist: object
    pred: object
    zone: object             # the walk cells (their indices) in the zone


def goal_walks(floor: FreeFloor, goal_geom, radius: float, margin_m: float, own=None) -> Walks:
    """Every walk cell's shortest walk to a cell whose centre lies within ``radius`` of ``goal_geom`` (and, given
    ``own``, a bool per walk cell, no wall between it and the goal: ``arrival_cells``): scipy's Dijkstra from the
    zone's cells."""
    import numpy as np
    import shapely
    from scipy.sparse.csgraph import dijkstra
    mask, idx, m, rows, cols = floor.graph(margin_m)
    g = floor.grid
    near = shapely.dwithin(goal_geom, shapely.points(g.x0 + (cols + 0.5) * g.cell_m, g.y0 + (rows + 0.5) * g.cell_m),
                           radius)
    inzone = np.nonzero(near if own is None else near & own)[0]
    if not len(inzone):
        return Walks(np.full(len(rows), np.inf), np.full(len(rows), -9999), inzone)
    dist, pred, _ = dijkstra(m, directed=False, indices=inzone, return_predecessors=True, min_only=True)
    return Walks(dist, pred, inzone)


def walk_length(floor: FreeFloor, goal_geom, radius: float, margin_m: float, start: Tuple[float, float],
                walks: Optional[Walks] = None, region: Optional[dict] = None):
    """(the length of the walk on ``floor`` from ``start`` into the zone of ``radius`` round ``goal_geom``, measured
    as ``REF_DEFINITION`` measures a frozen length; its polyline): (None, None) when the start's cell reaches no cell of
    the zone. ``region``: the goal's walls (a row's ``goal.walls``, the walls rule): the walk to the zone's cells with
    no wall between them and the goal, measured to its first point that counts as arrived (``arrival_walks``,
    ``arrived_on``). ``walks``: the goal's walks of that rule, made once. One rule for the draw's frozen lengths
    (``place_episodes``) and a closure world's (``mapladder_closures``)."""
    from .episode_draw import first_in_zone
    walls = None
    if region is not None:
        from mapnav_eval.score import walls as score_walls
        walls = score_walls.Walls(region)
    walks = walks if walks is not None else arrival_walks(floor, goal_geom, radius, margin_m, walls)
    if not len(walks.zone):
        return None, None
    pts = walk_from(floor, walks, start, margin_m)
    if pts is None:
        return None, None
    return first_in_zone(pts, goal_geom, radius, arrived_on(walls, goal_geom)), pts


def arrival_walks(floor: FreeFloor, goal_geom, radius: float, margin_m: float, walls=None) -> Walks:
    """The goal's walks (``goal_walks``) into its zone; under the walls rule (``walls``: the goal's
    ``mapnav_eval.score.walls.Walls``) into the zone's cells from which no wall stands between them and the goal
    (``arrival_cells``): a start's walk then reaches a place that counts as arrived, and only such a start reaches the
    zone (as ``episode_checks`` finds the zone's cells)."""
    own = None if walls is None else arrival_cells(floor, walls, goal_geom, margin_m)
    return goal_walks(floor, goal_geom, radius, margin_m, own)


def arrived_on(walls, goal_geom):
    """The test of a point of a walk that ``episode_draw.first_in_zone`` measures to under the walls rule (no wall
    between it and the goal: ``walls.side`` is not "far"); None without walls (within r is arrived)."""
    if walls is None:
        return None
    return lambda p: walls.side(p[0], p[1], goal_geom) != "far"


def arrival_cells(floor: FreeFloor, walls, goal_geom, margin_m: float):
    """Per walk cell (``graph``'s indices) whether no wall stands between its centre and the goal (``walls``: the
    goal's ``mapnav_eval.score.walls.Walls``; a cell beyond its radius counts as clear: the zone's own test leaves it
    out): the cells an arrival may be in."""
    mask, idx, m, rows, cols = floor.graph(margin_m)
    g = floor.grid
    return walls.sides(g.x0 + (cols + 0.5) * g.cell_m, g.y0 + (rows + 0.5) * g.cell_m, goal_geom) != 2


def reach_m(floor: FreeFloor) -> float:
    """How far from a drawn start the start rule looks for the floor in a straight line (``walk_source``): the body's
    radius and a cell, the floor's own (its record's point and grid)."""
    return float(floor.record["point"]["radius_m"]) + floor.grid.cell_m


def walk_from(floor: FreeFloor, walks: Walks, start: Tuple[float, float], margin_m: float):
    """The walk on the free floor from ``start`` (a point of a walk cell) into the zone: the start, its cell's centre
    (a step inside its own cell, so that no line leaves the floor at a corner) and the centres of the cells after it,
    shortened by line of sight; None when its cell reaches no zone."""
    import numpy as np
    mask, idx, m, rows, cols = floor.graph(margin_m)
    c = floor.cell_of(*start)
    if c is None or idx[c[1], c[0]] < 0 or not np.isfinite(walks.dist[idx[c[1], c[0]]]):
        return None
    path = [int(idx[c[1], c[0]])]
    while walks.pred[path[-1]] >= 0:
        path.append(int(walks.pred[path[-1]]))
    pts = [tuple(start)] + [floor.centre(int(cols[p]), int(rows[p])) for p in path]
    stored = [(round(float(x), STORED_DECIMALS), round(float(y), STORED_DECIMALS)) for x, y in pts]
    stored = [p for i, p in enumerate(stored) if i == 0 or p != stored[i - 1]]   # a start at its cell's centre: once
    if len(stored) == 1:
        stored.append(stored[0])
    return floor.smooth(stored, mask)          # its lines checked as the row stores them: rounding decides nothing


def walk_source(floor: FreeFloor, drawn: Tuple[float, float], route) -> int:
    """The cell of the part the point walks that the start rule's walk sets out from (its index in
    ``walked_graph``, -1: none): the drawn start's own cell; else, where cells of that part lie within the body's
    reach of the drawn start (its radius and a cell: a start on the floor too close to something), the nearest of
    them in a straight line (a tie: the lower row, then the lower column), which a wall puts beyond that reach; else
    (a start on furniture) the first such cell along ``route`` (the episode's walk on G* from its start,
    ``truth.gstar_route_polyline``'s points) at its points every 5 cm (``samples``): the way MapLadder drew the walk
    off it over its walkable ground, never the nearest cell in a straight line, which can lie across a wall."""
    import numpy as np
    from .episode_draw import REF_STEP_M
    _, widx, _, wr, wc = floor.walked_graph()
    c = floor.cell_of(*drawn)
    if c is not None and widx[c[1], c[0]] >= 0:
        return int(widx[c[1], c[0]])
    g = floor.grid
    d = np.round(np.hypot(g.x0 + (wc + 0.5) * g.cell_m - drawn[0], g.y0 + (wr + 0.5) * g.cell_m - drawn[1]),
                 DIST_DECIMALS)
    near = np.nonzero(d <= reach_m(floor) + EPS)[0]
    if len(near):
        return int(near[np.lexsort((wc[near], wr[near], d[near]))[0]])
    for p in samples(route, REF_STEP_M):
        c = floor.cell_of(*p)
        if c is not None and widx[c[1], c[0]] >= 0:
            return int(widx[c[1], c[0]])
    return -1


def place_start(floor: FreeFloor, walks: Walks, drawn: Tuple[float, float], members, more_than: float,
                margin_m: float, route, taken=frozenset()):
    """(the start, how far it moved) by ``START_RULE`` (``route``: the episode's walk on G* from its drawn start;
    ``taken``: the earlier episodes' starts); None when no cell keeps the draw's rules."""
    import numpy as np
    import shapely
    from shapely.ops import unary_union
    from mapnav_eval.score import d_goal
    from scipy.sparse.csgraph import dijkstra
    mask, idx, m, rows, cols = floor.graph(margin_m)
    c = floor.cell_of(*drawn)
    if c is not None and idx[c[1], c[0]] >= 0 and floor.start[c[1], c[0]] == START \
            and np.isfinite(walks.dist[idx[c[1], c[0]]]) and d_goal(members, drawn) > more_than \
            and tuple(drawn) not in taken:
        return tuple(drawn), 0.0
    g = floor.grid
    xs, ys = g.x0 + (cols + 0.5) * g.cell_m, g.y0 + (rows + 0.5) * g.cell_m
    ok = (floor.start[rows, cols] == START) & np.isfinite(walks.dist)
    geom = unary_union([mm["geom"] for mm in members])                  # a first cut, the rule's test below: a
    ok &= shapely.distance(geom, shapely.points(xs, ys)) > more_than - 0.001   # point to the mm moves under 0.71 mm
    source = walk_source(floor, drawn, route)           # the point's walk from where the start was drawn
    if source < 0:
        return None
    _, widx, W, _, _ = floor.walked_graph()
    D = dijkstra(W, directed=False, indices=source)
    at = widx[rows, cols]
    walk = np.where(at >= 0, D[np.maximum(at, 0)], np.inf)
    order = np.lexsort((cols, rows, np.round(walk, DIST_DECIMALS)))
    for t in order[ok[order] & np.isfinite(walk[order])]:
        x, y = round(float(xs[t]), 3), round(float(ys[t]), 3)
        if (x, y) not in taken and floor.cell_of(x, y) == (int(cols[t]), int(rows[t])) \
                and d_goal(members, (x, y)) > more_than:
            return (x, y), round(math.dist((x, y), drawn), 3)
    return None


def nearest_member(goal: dict, entry: Tuple[float, float]) -> int:
    """The index of the goal's member nearest the point where the walk enters the zone, by each member's own footprint
    (a hub's branch node its 0.5 m disc, a landmark's ring its polygon), as the draw takes it; a tie: the first."""
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    from . import episode_draw as ed

    def own(m):
        if m.get("position") is not None:
            return Point(m["position"]).buffer(ed.POSITION_DISC_M)
        polys = [Polygon(r) for r in (m.get("footprint") or []) if len(r) >= 3]
        return unary_union([p if p.is_valid else p.buffer(0) for p in polys])
    geoms = [own(m) for m in goal["members"]]
    return min(range(len(geoms)), key=lambda k: (geoms[k].distance(Point(entry)), k))


def samples(pts, step: float) -> List[Tuple[float, float]]:
    """A polyline's points every ``step`` along each segment from its start, and its last point."""
    out = [tuple(pts[0])]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / step)))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return out


def walk_nodes(floor: FreeFloor, gstar: dict, polyline) -> List[str]:
    """The walk read as G* nodes (``BITS_RULE``): each point every 5 cm as the G* node nearest it over the free floor,
    a node named once until another follows (a point off the free floor names none)."""
    from .episode_draw import REF_STEP_M
    near = floor.nearest_nodes(gstar)
    out: List[str] = []
    for x, y in samples(polyline, REF_STEP_M):
        c = floor.cell_of(x, y)
        k = -1 if c is None else int(near[c[1], c[0]])
        if k >= 0 and (not out or out[-1] != gstar["nodes"][k]["id"]):
            out.append(gstar["nodes"][k]["id"])
    return out


def walk_bits(floor: FreeFloor, spec: dict, gstar: dict, polyline, goal_node: str):
    """(bits, [(place, options)], the walk's G* nodes) of a walk on the free floor by the room graph's rule
    (``BITS_RULE``): ``route_bits.trip_places`` on the walk's nodes, the goal's own place (its node's) not counted."""
    from . import route_bits
    rg = route_bits.room_graph(spec, gstar)
    nodes = walk_nodes(floor, gstar, polyline)
    seq = route_bits.trip_places(rg, nodes)
    goal_place = rg["member_of"].get(goal_node)
    counted = seq[:-1] if seq and seq[-1] == goal_place else seq
    ways = rg["ways"]
    return (float(sum(math.log2(max(ways[p] - 1, 1)) for p in counted)),
            [(p, max(ways[p] - 1, 1)) for p in counted], nodes)


def place_episodes(rows: Sequence[dict], data) -> Tuple[List[dict], List[dict]]:
    """The drawn rows on the free floor (``data.floor``), the same at every level: each episode's start
    (``START_RULE``), its walk and frozen length (``REF_DEFINITION``), its bits (``BITS_RULE``) and every field they
    set; and one record per episode. Refused (``episode_draw.DrawRefused``) when the free floor reaches no cell of a
    goal's zone or no start keeps the draw's rules: a goal is never changed."""
    import copy
    from mapnav_eval.score import d_goal, goal_members
    from mapnav_eval.score import is_room_goal
    from shapely.ops import unary_union
    from . import episode_draw as ed
    from .truth import gstar_route_polyline
    floor: FreeFloor = data.floor
    margin = ed.EDGE_MARGIN_M[data.scale]
    radius, more_than = ed.headline_m(data.scale), ed.start_more_than_m(data.scale)
    by_slot = collections.defaultdict(list)
    for r in rows:
        by_slot[r["slot"]].append(r)
    walks: Dict[str, Walks] = {}
    out, records, taken = [], [], set()
    for slot in sorted(by_slot):
        r1 = next(r for r in by_slot[slot] if r["map_level"] == "L1")
        goal = r1["goal"]
        members = goal_members({"goal": goal})
        geom = unary_union([mm["geom"] for mm in members])
        gid = goal["destination_id"]
        region = wall = None
        if data.walls is not None and not is_room_goal(goal):   # the walls rule: the walk ends where no wall stands
            #                                         between it and the goal (a room goal's distance is a walk already)
            if (gid, "walls") not in walks:
                from mapnav_eval.score import walls as score_walls
                pieces = unary_union([mm["geom"] for mm in goal_members({"goal": {**goal, **(goal.get("before") or {})}})])
                reg = data.walls.region(geom, pieces, radius)
                walks[(gid, "walls")] = (reg, score_walls.Walls(reg))
            region, wall = walks[(gid, "walls")]
        if gid not in walks:                            # under the walls rule into the cells that count as arrived
            walks[gid] = arrival_walks(floor, geom, radius, margin, wall)
        if not len(walks[gid].zone):                    # the refusals name the episode only (a test area's, O24)
            raise ed.DrawRefused(f"{data.area}: episode {slot}: no cell of the free floor lies in its goal's zone: the "
                                 "goal is kept, so the episode cannot be (O91)")
        drawn = (float(r1["start"]["x"]), float(r1["start"]["y"]))
        route = [tuple(p) for p in gstar_route_polyline(r1, data.gstar).pts.tolist()]
        placed = place_start(floor, walks[gid], drawn, members, more_than, margin, route, taken)
        if placed is None:
            raise ed.DrawRefused(f"{data.area}: episode {slot}: no start of the free floor that the point walks to "
                                 "from where it was drawn reaches its goal's zone and keeps the draw's rules: the goal "
                                 "is kept, so the episode cannot be (O91)")
        (x, y), moved = placed
        taken.add((x, y))
        pts = walk_from(floor, walks[gid], (x, y), margin)
        ref_m = None if pts is None else ed.first_in_zone(pts, geom, radius, arrived_on(wall, geom))
        if ref_m is None:
            raise ed.DrawRefused(f"{data.area}: episode {slot}: its walk on the free floor never enters its goal's "
                                 "zone")
        entry = ed._entry_point(pts, ref_m)
        k_member = nearest_member(goal, entry)
        member = goal["members"][k_member]
        before = None
        if goal.get("before"):            # the second score: the frozen length on the free floor to the goal's pieces
            geom_b = unary_union([mm["geom"] for mm in goal_members({"goal": {**goal, **goal["before"]}})])
            key_b = (gid, "before")
            if key_b not in walks:
                walks[key_b] = goal_walks(floor, geom_b, radius, margin)
            pts_b = walk_from(floor, walks[key_b], (x, y), margin)
            ref_b = None if pts_b is None else ed.first_in_zone(pts_b, geom_b, radius)
            if ref_b is None:
                raise ed.DrawRefused(f"{data.area}: episode {slot}: its walk on the free floor never enters the zone "
                                     "of its goal's pieces (goal.before)")
            k_b = nearest_member(goal["before"], ed._entry_point(pts_b, ref_b))
            before = {"ref_length_m": round(ref_b, 3), "ref_footprint_id": goal["before"]["members"][k_b]["id"]}
        bits, places, read_as = walk_bits(floor, data.spec, data.gstar, pts, r1["ref_front_node"])
        yaw = r1["start"]["yaw_deg"]
        d_start = float(d_goal(members, (x, y)))
        g = floor.grid
        clear = min(min(px - g.x0, g.x0 + g.side_m - px, py - g.y0, g.y0 + g.side_m - py) for px, py in pts)
        block = {"rule": RULE, "floor_sha256": floor.sha256, "start_rule": START_RULE,
                 "drawn_start": {"x": drawn[0], "y": drawn[1]}, "start_moved_m": moved,
                 "walk_edge_clearance_min_m": round(clear, 3)}
        for r in by_slot[slot]:
            nr = copy.deepcopy(r)
            nr["start"].update(x=x, y=y, hash=ed.start_hash(x, y, yaw))
            nr["ref_length_m"] = round(ref_m, 3)
            nr["ref_footprint_id"] = member["id"]
            nr["reference_route"].update(length_m=round(ref_m, 3), definition=REF_DEFINITION,
                                         polyline=[ed._r(p) for p in pts], ideal_walk_nodes=[], via="free floor",
                                         step_off_walk_m=0.0, member=member["id"], leaves_frame=bool(clear < 0))
            nr["goal"]["nearest_member"].update(id=member["id"], index=k_member)
            nr["goal"]["oracle_goal"].update(member=member["id"])
            if before is not None:
                nr["goal"]["before"].update(before)
            if region is not None:
                nr["goal"]["walls"] = region
            nr["iworld"] = {"bits": round(float(bits), 3), "places": len(places),
                            "decision_places": [{"place": p, "options": k} for p, k in places],
                            "walk_read_as": read_as,
                            "basis": r["iworld"]["basis"] + " along the walk on the free floor", "rule": BITS_RULE}
            nr["start_rule"] = {"d_start_goal_footprint_m": round(d_start, 3), "more_than_m": more_than,
                                "margin_m": round(d_start - more_than, 3), "rule": "owner decision O26"}
            k = nr["settings"]["K"]
            k["start_pose_map"] = ed.k_start_pose(data.warps[r["map_level"]], x, y, yaw)
            k["start_pose_world"] = {"x": x, "y": y, "yaw_deg": round(yaw, 3)}
            nr["free_floor"] = dict(block)
            out.append(nr)
        records.append({"slot": slot, "start_moved_m": moved, "drawn_start_code": floor.code_at(*drawn),
                        "ref_length_m": round(ref_m, 3), "drawn_ref_length_m": r1["ref_length_m"],
                        "bits": round(float(bits), 3), "drawn_bits": r1["iworld"]["bits"]})
    out.sort(key=lambda r: (r["slot"], level_order(r["map_level"])))
    return out, records


def level_order(level: str) -> tuple:
    """A slot's rows in order: the area's levels as ``episode_draw.LEVELS`` lists them, then a given trip's own (a
    silent level, fw-64) by name."""
    from . import episode_draw as ed
    return (0, ed.LEVELS.index(level), "") if level in ed.LEVELS else (1, 0, level)
