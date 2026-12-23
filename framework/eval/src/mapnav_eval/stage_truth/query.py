"""The stage truth's interface: reachability and L* of a start and a goal zone, and the walkable field for G*.

``truth(product, carrier, start, goal)`` answers {schema, reachable, l_star_m, path, start_node, goal_nodes, provenance}
for one body (a carrier config dict) on one geometry product; ``walkable_field(product, carrier)`` gives the field
itself (nodes, levels, moves, and ``distances``/``path``) for a caller that needs more than one answer from it, such as
a G* derivation or a stage rung's base and rung pair. A goal zone is ``{"point": [x, y], "radius_m": r}`` or
``{"polygon": [[x, y], ...]}``, optionally with ``"z_range": [zmin, zmax]`` (the node's resting level); every
standable node whose cell centre lies in the zone is a goal node, and L* is the shortest walk to any of them. A zone
may also be a node set the caller made on this field, ``{"nodes": <(K, ny, nx) bool array of the field's shape>}``
(a room goal's headline zone, ``mapnav_eval.sim.world.room_zone_nodes``): its standable nodes are the goal nodes. A start
is [x, y] or [x, y, z]; z picks the level where a cell has more than one, and a start in a cell with several levels and
no z is refused (``TRUTH_AMBIGUOUS_LEVEL``), never guessed. A start with no standable node within one cell is refused
(``TRUTH_START_NOT_STANDABLE``): the truth of a start the body cannot stand at is not "unreachable", it is a wrong
start. A goal zone holding no standable node is unreachable, with its reason.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import field as F
from .geometry import GeometryProduct

SCHEMA = "mapnav.stage_truth/1"
START_NOT_STANDABLE = "TRUTH_START_NOT_STANDABLE"
BAD_ZONE = "TRUTH_BAD_ZONE"


def truth_code_sha256() -> str:
    """sha256 over the modules that turn a product into an answer (geometry, raster, field, query)."""
    from . import geometry, raster
    h = hashlib.sha256()
    for mod in (geometry, raster, F):
        p = Path(mod.__file__)
        h.update(p.name.encode() + b"\n" + p.read_bytes())
    p = Path(__file__)
    h.update(p.name.encode() + b"\n" + p.read_bytes())
    return h.hexdigest()


def walkable_field(product: GeometryProduct, carrier: dict, *, cell_m: Optional[float] = None) -> F.WalkableField:
    """The body's walkable field on the product (``field`` module), its provenance naming the product."""
    body = F.Body.from_carrier(carrier)
    wf = F.build(product, body, cell_m=cell_m)
    wf.provenance["geometry"] = product.identity()
    wf.provenance["method"] = "mapnav_eval.stage_truth (field: capsule raster, 16-direction bucket Dijkstra)"
    wf.provenance["truth_code_sha256"] = truth_code_sha256()
    return wf


def goal_mask(wf: F.WalkableField, goal: dict) -> np.ndarray:
    """Standable nodes whose cell centre lies in the zone (module docstring)."""
    if not isinstance(goal, dict):
        raise F.FieldError(BAD_ZONE, "a goal zone is an object")
    if "nodes" in goal:
        nodes = goal["nodes"]
        if "point" in goal or "polygon" in goal or not (
                isinstance(nodes, np.ndarray) and nodes.dtype == np.bool_ and nodes.shape == tuple(wf.shape)):
            raise F.FieldError(BAD_ZONE, f"a node zone is {{nodes: a bool array of the field's shape "
                                         f"{tuple(wf.shape)}}} and names no point or polygon")
        return _in_levels(wf, wf.standable & nodes, goal)
    g = wf.grid
    ii, jj = np.meshgrid(np.arange(g.nx), np.arange(g.ny))
    cx, cy = g.centre(ii, jj)
    if "point" in goal:
        p, r = goal.get("point"), goal.get("radius_m", 0.0)
        if not (isinstance(p, (list, tuple)) and len(p) >= 2 and isinstance(r, (int, float)) and r >= 0):
            raise F.FieldError(BAD_ZONE, "a point zone is {point: [x, y], radius_m: r >= 0}")
        inside = np.hypot(cx - p[0], cy - p[1]) <= max(float(r), g.cell_m / math.sqrt(2)) + 1e-9
    elif "polygon" in goal:
        poly = np.asarray(goal["polygon"], float)
        if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
            raise F.FieldError(BAD_ZONE, "a polygon zone needs three or more [x, y] corners")
        inside = _in_polygon(cx, cy, poly)
    else:
        raise F.FieldError(BAD_ZONE, "a goal zone names a point, a polygon or a node set")
    return _in_levels(wf, wf.standable & inside[None], goal)


def _in_levels(wf: F.WalkableField, mask: np.ndarray, goal: dict) -> np.ndarray:
    """The zone's nodes whose resting level lies in its ``z_range`` (all of them without one)."""
    z = goal.get("z_range")
    if z is not None:
        with np.errstate(invalid="ignore"):
            mask &= (wf.level >= z[0]) & (wf.level <= z[1])
    return mask


def _in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (x < xi)
    return inside


def answer(wf: F.WalkableField, start: Sequence[float], goal: dict, *, with_path: bool = True) -> dict:
    """Reachability and L* on a field already built (module docstring)."""
    z = float(start[2]) if len(start) > 2 and start[2] is not None else None
    node = wf.node_at(float(start[0]), float(start[1]), z)
    if node is None:
        raise F.FieldError(START_NOT_STANDABLE, f"no standable node within one cell of {list(start)}")
    mask = goal_mask(wf, goal)
    out = {"schema": SCHEMA, "start_node": wf.xyz(node), "goal_nodes": int(mask.sum()), "reachable": False,
           "l_star_m": None, "path": None, "reason": None, "provenance": dict(wf.provenance)}
    if not mask.any():
        out["reason"] = "the goal zone holds no node the body can stand at"
        return out
    dist = wf.distances(node)
    d = np.where(mask, dist, np.inf)
    best = np.unravel_index(int(np.argmin(d)), d.shape)
    if not math.isfinite(d[best]):
        out["reason"] = "no walk joins the start to the goal zone"
        return out
    out.update(reachable=True, l_star_m=round(float(d[best]), 4))
    if with_path:
        out["path"] = [wf.xyz(n) for n in wf.path(dist, tuple(int(v) for v in best))]
    return out


def truth(product: GeometryProduct, carrier: dict, start: Sequence[float], goal: dict, *,
          with_path: bool = True, cell_m: Optional[float] = None) -> dict:
    """{reachable, l_star_m, path, provenance} of one body from ``start`` to ``goal`` on ``product``."""
    return answer(walkable_field(product, carrier, cell_m=cell_m), start, goal, with_path=with_path)


__all__ = ["BAD_ZONE", "SCHEMA", "START_NOT_STANDABLE", "answer", "goal_mask", "truth", "truth_code_sha256",
           "walkable_field"]
