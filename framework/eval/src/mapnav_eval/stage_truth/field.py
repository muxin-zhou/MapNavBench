"""The walkable field of a capsule body over column spans, and shortest walks on it (numpy only).

**The body** is the carrier config's capsule (``mapnav_harness.carrier/1``, O73): ``radius_m``, ``height_m``,
``max_step_up_m``, ``max_step_down_m``, ``max_slope_deg`` and ``clearance_m`` (its other fields, speeds and camera,
change no truth). The field reads O73's mover as a raster can:

- **where it stands.** A node is a cell and a surface in it (the top of one of its spans, so a table's top and the
  floor under it are two nodes of one cell). The body over a node rests where its bottom sphere settles on what lies
  under it within its radius: the surface level H = max of (top - rim(d)) over the spans of the cells at distance
  d <= R around it whose rim-corrected top lies within ``max_step_up_m`` of the node's surface s, rim(d) =
  R - sqrt(R^2 - d^2), R = radius + clearance (the mover's sweep looks ``clearance_m`` beyond the capsule). So a kerb
  beside the body lifts it, as the mover's lift does. A body lower than it is wide (height < 2 R, which the mover's
  three spheres cannot hold) is read as a rounded cylinder whose edge has radius height / 2 (``Body.rim``).
- **support.** The ray under its centre must find ground within ``max_step_down_m``: H - s <= step down (the mover's
  landing check, which with O73's numbers also bounds the highest riser walked up).
- **room.** No span whose rim-corrected top rises more than a step over s may cut the capsule standing at H: a span
  (bottom, top) at distance d blocks the node when top - rim(d) > s + step up and bottom < H + height + clearance -
  rim(d). Walls, posts, a ceiling under the body's height (``low_ceiling``) and a riser over the step limit block; a
  table top over the body does not; a low thing under the capsule's rounded rim does not. A node whose room reaches
  above the product's band is not standable: what lies there was never extracted (so the next storey's floor, or the
  top of a slab cut by the band, is never a place to stand).
- **moves.** Between neighbouring nodes (16 directions: the 8 neighbours and the 8 knight moves, a knight move only
  where both two-step routes through the cells it crosses are moves) a move goes up by at most ``max_step_up_m`` and
  down by at most ``max_step_down_m`` (each settle); a node's target in a neighbouring cell is its node within that
  window, the nearest in height where two are.
- **slope.** A node whose surface is steeper than ``max_slope_deg`` (the normal of the triangle forming its top) is
  entered only where its level lies within ``max_step_up_m`` above and ``max_step_down_m`` below walkable (not steep)
  ground within R + one cell of it, whichever way the move goes: O73's mover refuses ``too_steep`` on a steep surface
  once it has risen more than a step up or fallen more than a step down from the last walkable height it stood at
  (``Carrier``'s landing check). So a short bevel is walked both ways and a long one neither way. Two raster
  approximations: "walkable ground near it" stands for the mover's "the last walkable height on its path", and the
  mover's overshoot on a long bevel (its sphere's rim, about 0.1 m at 55 degrees with O73's numbers) is not
  reproduced.

**Resolution** (``cell_for``). The cell is the largest of ``CELL_LADDER`` not over ``MAX_CELL_M``, half the radius,
half the smaller step limit, or that step over sqrt(2) tan(slope limit) (so a walkable slope never reads as a step
over the limit between diagonal neighbours, c sqrt(2) apart; a knight move is two such steps). Heights are never
rounded (the spans keep the triangles' float32 heights), so a step's height is compared exactly where a cell holds one
surface; a cell only places it. A cell's height is the highest point of what it holds, so on a slope it reads up to
c tan(slope) high, and where a body rests on a rim (d near R) its level carries the cell's placement error through
the rim's steep curve. A body that needs a cell under ``MIN_CELL_M`` is refused
(``BODY_TOO_FINE``); so is a grid over ``MAX_COLUMNS`` columns (``FIELD_TOO_LARGE``).

**Error bound.** A cell counts geometry that touches it anywhere, and a node's room is tested at its centre against
cell centres, so with delta = cell / sqrt(2) the field's node centres lie between the true free sets of radii R + delta
and R - delta (vertical faces). A walk is a polyline through node centres, and a diagonal move between two admitted
centres sags towards an obstacle at its midpoint, so the walk keeps a clearance of only about
rho_lo = sqrt((R - delta)^2 - cell^2 / 2). Its length L* satisfies
L(rho_lo) - 2 cell <= L* <= 1.0275 L(R + delta + cell) + 2 cell, L(rho) the shortest continuous walk at radius rho:
1.0275 = 1 / cos(13.28 degrees), the 16-direction metric's worst ratio to the straight line, and 2 cells the snap of
the two ends. Lengths are horizontal (x, y), as the box world's truth and the walk cap measure them.

**Search.** Exact Dijkstra by buckets one cell wide: every move is at least one cell long, so a node popped from bucket
k cannot improve another node of bucket k, and all of a bucket's nodes are final when it is reached; each bucket is
relaxed at once with numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .raster import MERGE_GAP_M, ColumnSpans, Grid, rasterize

CARRIER_SCHEMA = "mapnav_harness.carrier/1"
MAX_CELL_M = 0.05            # no truth coarser than the box world's half cell; 5 cm puts a door edge within 3.5 cm
CELL_LADDER = (0.05, 0.04, 0.025, 0.02, 0.0125, 0.01)
MIN_CELL_M = 0.01            # finer: jetbot's 1.2 cm step limit would need 6 mm cells, refused until measured
MAX_COLUMNS = 30_000_000     # a 55 x 55 m floor at 1 cm; past this a field is refused, never coarsened
METRIC_RATIO = 1.0 / math.cos(math.atan(0.5) / 2)   # 1.0275: the 16-direction metric's worst ratio to the line
BODY_TOO_FINE, FIELD_TOO_LARGE, BAD_BODY = "BODY_TOO_FINE", "FIELD_TOO_LARGE", "BODY_BAD"
USED = ("radius_m", "height_m", "max_step_up_m", "max_step_down_m", "max_slope_deg", "clearance_m")
STEPS8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHTS = ((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2))


class FieldError(ValueError):
    """A body or a field the truth refuses, with its code."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code


@dataclass(frozen=True)
class Body:
    """The capsule's truth-relevant numbers (module docstring)."""
    radius_m: float
    height_m: float
    max_step_up_m: float
    max_step_down_m: float
    max_slope_deg: float
    clearance_m: float = 0.01

    def __post_init__(self):
        for name in USED:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise FieldError(BAD_BODY, f"{name} must be a finite number")
        if self.radius_m <= 0 or self.max_step_up_m <= 0 or self.max_step_down_m <= 0:
            raise FieldError(BAD_BODY, "radius_m and both step limits must be positive")
        if self.height_m <= 0:
            raise FieldError(BAD_BODY, "height_m must be positive")
        if not 0 <= self.clearance_m < self.radius_m:
            raise FieldError(BAD_BODY, "clearance_m must lie from 0 to under radius_m")
        if not 0 < self.max_slope_deg < 90:
            raise FieldError(BAD_BODY, "max_slope_deg must lie between 0 and 90 degrees")

    @classmethod
    def from_carrier(cls, carrier: dict) -> "Body":
        """From a carrier config document (``schema`` + ``params``) or its ``params`` alone. Only the fields the truth
        reads are taken; a missing one is refused, never defaulted (``clearance_m`` takes the carrier's own default)."""
        if not isinstance(carrier, dict):
            raise FieldError(BAD_BODY, "a carrier config is a JSON object")
        if "params" in carrier:
            if carrier.get("schema") != CARRIER_SCHEMA:
                raise FieldError(BAD_BODY, f"not a {CARRIER_SCHEMA} document")
            carrier = carrier["params"]
        missing = [k for k in USED[:-1] if k not in carrier]
        if missing:
            raise FieldError(BAD_BODY, f"the carrier config lacks {missing}")
        return cls(**{k: carrier[k] for k in USED if k in carrier})

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in USED}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()

    @property
    def reach_m(self) -> float:
        return self.radius_m + self.clearance_m

    def rim(self, d: float) -> float:
        """How far the body's underside (and, mirrored, its top) curves away from its flat level at distance ``d`` from
        its axis: a capsule's hemisphere, and for a body lower than it is wide a rounded edge of radius height / 2
        (the capsule's generalisation; the mover itself refuses such a body, ``CarrierParams``)."""
        R = self.reach_m
        rho = min(R, self.height_m / 2)
        e = d - (R - rho)
        if e <= 0:
            return 0.0
        return rho - math.sqrt(max(rho * rho - e * e, 0.0))


def cell_bound(body: Body) -> float:
    """The coarsest cell the resolution rule allows this body (module docstring)."""
    step = min(body.max_step_up_m, body.max_step_down_m)
    return min(MAX_CELL_M, body.radius_m / 2, step / 2,
               step / (math.sqrt(2) * math.tan(math.radians(body.max_slope_deg))))


def cell_for(body: Body) -> float:
    """The cell this body's truth uses, or ``BODY_TOO_FINE``."""
    bound = cell_bound(body)
    for c in CELL_LADDER:
        if c <= bound + 1e-12:
            return c
    raise FieldError(BODY_TOO_FINE, f"the body needs a cell of at most {bound:.4f} m, under the finest {MIN_CELL_M} m")


def _shift(a: np.ndarray, di: int, dj: int, fill=np.nan) -> np.ndarray:
    """out[..., j, i] = a[..., j + dj, i + di] (fill outside)."""
    out = np.full_like(a, fill)
    ny, nx = a.shape[-2:]
    ys, yd = (slice(dj, ny), slice(0, ny - dj)) if dj >= 0 else (slice(0, ny + dj), slice(-dj, ny))
    xs, xd = (slice(di, nx), slice(0, nx - di)) if di >= 0 else (slice(0, nx + di), slice(-di, nx))
    out[..., yd, xd] = a[..., ys, xs]
    return out


@dataclass
class WalkableField:
    """Nodes, their surface levels and moves for one body over one product (module docstring)."""
    grid: Grid
    body: Body
    surface: np.ndarray        # float32 (K, ny, nx): s, the top a node stands on (NaN: no node)
    level: np.ndarray          # float32 (K, ny, nx): H, where the body rests (NaN: not standable)
    steep: np.ndarray          # bool (K, ny, nx)
    moves: Dict[Tuple[int, int], np.ndarray]   # offset -> int8 (K, ny, nx): the target node's layer, -1 none
    provenance: dict = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.level.shape

    @property
    def standable(self) -> np.ndarray:
        return np.isfinite(self.level)

    def node_at(self, x: float, y: float, z: Optional[float] = None, snap_m: Optional[float] = None):
        """The node at (x, y). Its own cell first: the standable node there (with ``z``, the one whose level is
        nearest it and within a step of it; several and no ``z``: refused as ambiguous). Only when its own cell holds
        none, the nearest standable node within ``snap_m`` (default: one cell), a neighbouring cell with several
        levels and no ``z`` passed over (it cannot be chosen; if it is all there is, refused as ambiguous). None when
        there is none."""
        g = self.grid
        snap = g.cell_m if snap_m is None else snap_m
        cell = g.index(x, y)
        if cell is None:
            return None
        tol = max(self.body.max_step_up_m, self.body.max_step_down_m)

        def levels(i, j):
            ks = np.flatnonzero(np.isfinite(self.level[:, j, i]))
            if z is not None:                           # a level more than a step from z is another floor
                ks = ks[np.abs(self.level[ks, j, i] - z) <= tol]
            return ks

        def pick(ks, i, j):
            return int(ks[0]) if z is None else int(ks[np.argmin(np.abs(self.level[ks, j, i] - z))])
        ks = levels(*cell)
        if len(ks):
            if z is None and len(ks) > 1:
                raise FieldError("TRUTH_AMBIGUOUS_LEVEL", f"({x}, {y}) has {len(ks)} standable levels; give z")
            return (pick(ks, *cell), cell[1], cell[0])
        n = int(math.ceil(snap / g.cell_m))
        best, ambiguous = None, False
        for dj in range(-n, n + 1):
            for di in range(-n, n + 1):
                i, j = cell[0] + di, cell[1] + dj
                if not (di or dj) or not (0 <= i < g.nx and 0 <= j < g.ny):
                    continue
                cx, cy = g.centre(i, j)
                d = math.hypot(float(cx) - x, float(cy) - y)
                if d > snap + 1e-9:
                    continue
                ks = levels(i, j)
                if not len(ks):
                    continue
                if z is None and len(ks) > 1:
                    ambiguous = True
                    continue
                k = pick(ks, i, j)
                key = (d, abs(float(self.level[k, j, i]) - z) if z is not None else 0.0)
                if best is None or key < best[0]:
                    best = (key, (k, j, i))
        if best is None and ambiguous:
            raise FieldError("TRUTH_AMBIGUOUS_LEVEL", f"the standable nodes near ({x}, {y}) have several levels; give z")
        return None if best is None else best[1]

    # ------------------------------------------------------------------------------------------------ search
    def _steps(self):
        c = self.grid.cell_m
        return [(o, c * math.hypot(*o)) for o in STEPS8 + KNIGHTS]

    def distances(self, start: Tuple[int, int, int]) -> np.ndarray:
        """Shortest walk length (m) from ``start`` to every node; inf where none (exact bucket Dijkstra)."""
        K, ny, nx = self.shape
        size = K * ny * nx
        dist = np.full(size, np.inf)
        s = (start[0] * ny + start[1]) * nx + start[2]
        dist[s] = 0.0
        width = self.grid.cell_m * (1 - 1e-9)
        buckets: Dict[int, List[np.ndarray]] = {0: [np.array([s])]}
        settled = np.zeros(size, bool)
        steps = [(o, w, self.moves[o].reshape(-1)) for o, w in self._steps()]
        k = 0
        while buckets:
            if k not in buckets:
                k = min(buckets)
            nodes = np.unique(np.concatenate(buckets.pop(k)))
            nodes = nodes[~settled[nodes] & (dist[nodes] < (k + 1) * width)]
            settled[nodes] = True
            if len(nodes):
                lay, rem = np.divmod(nodes, ny * nx)
                j, i = np.divmod(rem, nx)
                for (di, dj), w, mv in steps:
                    tl = mv[nodes]
                    ok = tl >= 0
                    if not ok.any():
                        continue
                    tgt = (tl[ok].astype(np.int64) * ny + (j[ok] + dj)) * nx + (i[ok] + di)
                    cand = dist[nodes[ok]] + w
                    better = cand < dist[tgt]
                    if not better.any():
                        continue
                    tgt, cand = tgt[better], cand[better]
                    np.minimum.at(dist, tgt, cand)
                    bk = np.floor(cand / width).astype(np.int64)
                    for b in np.unique(bk):
                        buckets.setdefault(int(b), []).append(tgt[bk == b])
            k += 1
        return dist.reshape(K, ny, nx)

    def path(self, dist: np.ndarray, goal: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
        """The nodes of a shortest walk ending at ``goal`` (from the start ``dist`` was computed from), start first."""
        K, ny, nx = self.shape
        if not math.isfinite(dist[goal]):
            return []
        out = [goal]
        cur = goal
        steps = self._steps()
        while dist[cur] > 0:
            k, j, i = cur
            best = None
            for (di, dj), w in steps:
                pj, pi = j - dj, i - di
                if not (0 <= pj < ny and 0 <= pi < nx):
                    continue
                mv = self.moves[(di, dj)][:, pj, pi]
                for pk in np.flatnonzero(mv == k):
                    d = dist[pk, pj, pi] + w
                    if abs(d - dist[cur]) <= 1e-7 * max(1.0, dist[cur]) and (best is None or dist[pk, pj, pi] <
                                                                            dist[best]):
                        best = (int(pk), pj, pi)
            if best is None:
                raise RuntimeError("a shortest walk could not be traced back")
            out.append(best)
            cur = best
        return out[::-1]

    def xyz(self, node: Tuple[int, int, int]) -> List[float]:
        k, j, i = node
        x, y = self.grid.centre(i, j)
        return [round(float(x), 4), round(float(y), 4), round(float(self.level[k, j, i]), 4)]


def build(spans_or_product, body: Body, *, cell_m: Optional[float] = None) -> WalkableField:
    """The walkable field of ``body`` over a product (rasterized at the body's cell) or over column spans already
    rasterized at a cell the rule allows."""
    rule_cell = cell_for(body)
    if isinstance(spans_or_product, ColumnSpans):
        spans = spans_or_product
        cell = spans.grid.cell_m
    else:
        cell = rule_cell if cell_m is None else float(cell_m)
        product = spans_or_product
        grid = Grid.over(product.region, cell)
        if grid.columns > MAX_COLUMNS:
            raise FieldError(FIELD_TOO_LARGE, f"{grid.columns} columns at {cell} m, over {MAX_COLUMNS}")
        # every door open (fw-27 (1)): a door element's triangles are never solid for the truth
        spans = rasterize(product.truth_triangles(), product.region, product.band, cell)
    if cell > cell_bound(body) + 1e-12:
        raise FieldError(BODY_TOO_FINE, f"a cell of {cell} m is coarser than this body allows ({cell_bound(body):.4f})")
    if spans.grid.columns > MAX_COLUMNS:
        raise FieldError(FIELD_TOO_LARGE, f"{spans.grid.columns} columns, over {MAX_COLUMNS}")
    gap = max(MERGE_GAP_M, body.height_m - body.radius_m)
    merged = spans.merged(gap)
    bot, top, nz = merged.layers()
    K, ny, nx = top.shape
    R = body.reach_m
    up, down = body.max_step_up_m, body.max_step_down_m
    n = int(math.floor(R / cell + 1e-9))
    offsets = [(di, dj, cell * math.hypot(di, dj)) for dj in range(-n, n + 1) for di in range(-n, n + 1)
               if cell * math.hypot(di, dj) <= R + 1e-12]
    # every span's top is a candidate node; each pass walks the footprint's offsets over the spans that exist, so its
    # cost follows the spans, not the densest column (the dense (K, ny, nx) arrays are built afterwards)
    sc = merged.col
    st_top, st_bot = merged.top.astype(np.float64), merged.bottom.astype(np.float64)
    count = np.bincount(sc, minlength=ny * nx)
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    cj, ci = np.divmod(sc, nx)
    cand_s = st_top
    lev = cand_s.copy()
    lift_top = cand_s + up
    room = body.height_m + body.clearance_m

    def neighbours(di, dj):
        """For each candidate, the first span index and span count of the column (di, dj) away (count 0 outside)."""
        i2, j2 = ci + di, cj + dj
        inside = (i2 >= 0) & (i2 < nx) & (j2 >= 0) & (j2 < ny)
        nc = np.where(inside, j2 * nx + i2, 0)
        return first[nc], np.where(inside, count[nc], 0)
    for di, dj, d in offsets:                                   # pass 1: where the body rests
        rim = body.rim(d)
        f0, cnt = neighbours(di, dj)
        for m in range(int(cnt.max(initial=0))):
            sel = np.flatnonzero(cnt > m)
            cm = st_top[f0[sel] + m] - rim
            ok = (cm <= lift_top[sel]) & (cm > lev[sel])
            lev[sel[ok]] = cm[ok]
    blocked = ((lev - cand_s) > down) | (lev + room > spans.band[1])    # its room must lie inside the band
    for di, dj, d in offsets:                                   # pass 2: what cuts the capsule
        rim = body.rim(d)
        f0, cnt = neighbours(di, dj)
        for m in range(int(cnt.max(initial=0))):
            sel = np.flatnonzero((cnt > m) & ~blocked)
            nb = f0[sel] + m
            hit = (st_top[nb] - rim > lift_top[sel]) & (st_bot[nb] < lev[sel] + room - rim)
            blocked[sel[hit]] = True
    rank = np.arange(len(sc)) - first[sc]
    level = np.full((K, ny * nx), np.nan, dtype=np.float32)
    level[rank, sc] = np.where(blocked, np.nan, lev)
    level = level.reshape(K, ny, nx)
    s = top
    steep = np.isfinite(level) & (nz < math.cos(math.radians(body.max_slope_deg)))
    flat = np.isfinite(level) & ~steep
    climbable = np.zeros_like(steep)
    reach = int(math.floor((R + cell) / cell + 1e-9))
    sk, sj, si = np.nonzero(steep)                              # steep nodes are few: test them one offset at a time
    flat_level = np.where(flat, level, np.nan)
    found = np.zeros(len(sk), bool)
    with np.errstate(invalid="ignore"):
        for dj in range(-reach, reach + 1):
            for di in range(-reach, reach + 1):
                if cell * math.hypot(di, dj) > R + cell + 1e-12 or not len(sk):
                    continue
                j2, i2 = sj + dj, si + di
                inside = (j2 >= 0) & (j2 < ny) & (i2 >= 0) & (i2 < nx)
                lv = level[sk, sj, si]
                for m in range(K):
                    ln = np.where(inside, flat_level[m, np.clip(j2, 0, ny - 1), np.clip(i2, 0, nx - 1)], np.nan)
                    found |= (ln >= lv - up) & (ln <= lv + down)
    climbable[sk, sj, si] = found
    moves: Dict[Tuple[int, int], np.ndarray] = {}
    for di, dj in STEPS8:
        ln = _shift(level, di, dj)
        st = _shift(steep & ~climbable, di, dj, fill=False)
        best = np.full((K, ny, nx), -1, dtype=np.int8)
        bestd = np.full((K, ny, nx), np.inf, dtype=np.float32)
        with np.errstate(invalid="ignore"):
            for m in range(K):
                dz = ln[m][None] - level
                ok = np.isfinite(dz) & (dz <= up) & (-dz <= down) & ~st[m][None]
                closer = ok & (np.abs(dz) < bestd)
                best = np.where(closer, np.int8(m), best)
                bestd = np.where(closer, np.abs(dz), bestd)
        moves[(di, dj)] = best
    for di, dj in KNIGHTS:
        # the two cells a knight move crosses: one step along its long axis, and one diagonal step
        a = (int(np.sign(di)), 0) if abs(di) == 2 else (0, int(np.sign(dj)))
        b = (int(np.sign(di)), int(np.sign(dj)))
        r1 = _chain(moves, a, (di - a[0], dj - a[1]))
        r2 = _chain(moves, b, (di - b[0], dj - b[1]))
        moves[(di, dj)] = np.where((r1 >= 0) & (r1 == r2), r1, -1).astype(np.int8)
    prov = {"cell_m": cell, "rule_cell_m": rule_cell, "layers": int(K), "columns": int(ny * nx),
            "merge_gap_m": round(gap, 6), "spans": int(len(merged.col)), "pairs": int(spans.pairs),
            "nodes": int(np.isfinite(level).sum()), "steep_nodes": int(steep.sum()),
            "body": body.as_dict(), "body_sha256": body.sha256(),
            "error_bound": {"delta_m": round(cell / math.sqrt(2), 6), "metric_ratio": round(METRIC_RATIO, 6),
                            "end_snap_m": round(2 * cell, 6)}}
    return WalkableField(spans.grid, body, s.astype(np.float32), level, steep, moves, prov)


def _chain(moves, first, second) -> np.ndarray:
    """The layer reached by ``first`` then ``second`` from every node, -1 where either is not a move."""
    m1 = moves[first]
    K, ny, nx = m1.shape
    m2 = _shift(moves[second], first[0], first[1], fill=-1)     # moves of the cell one ``first`` away
    out = np.full(m1.shape, -1, dtype=np.int8)
    for k in range(K):
        t = m1[k]
        ok = t >= 0
        jj, ii = np.nonzero(ok)
        out[k, jj, ii] = m2[t[jj, ii], jj, ii]
    return out


__all__ = ["BAD_BODY", "BODY_TOO_FINE", "Body", "CARRIER_SCHEMA", "CELL_LADDER", "FIELD_TOO_LARGE", "FieldError",
           "MAX_CELL_M", "MAX_COLUMNS", "METRIC_RATIO", "MIN_CELL_M", "WalkableField", "build", "cell_bound",
           "cell_for"]
