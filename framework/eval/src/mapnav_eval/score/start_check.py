"""Setting U's start check: is the method's first localization near enough the true start? (owner decisions O21, P24)

Two rules, each named in every gate record (``rule``); a record is scored under the rule it was judged by, and records
of the two rules never pool (``row_identity.check_record_row``).

``ground_share`` (P24, 2026-11-08; amends O21). A localization is a point on the level's map picture (``map_point``:
[fx, fy], fractions of the picture, fx to the right and fy down from the top-left corner, the parse's convention), which
the evaluation side places in the world through the level's warp (``place_map_point``), as it places parse nodes. The
first localization passes when its placed point lies within ``r`` of the settled true start, ``r`` the radius of the disc
around the true start that holds the share ``GROUND_SHARE_SHARE`` (0.05 since P25; 0.2 under P24) of the area's
ground-truth walkway graph G* by edge length (``share_radius``). A gate record keeps the share it was judged at
(``share``) and is scored and reported at that share; a localizing record of P24 that names no share was judged at 0.2
(``P24_GROUND_SHARE``, ``judged_share``). A point drawn uniformly at random on G*'s walkways then passes with probability exactly the
share, on every level of every area (the world, and so G*, is the same across a ladder's levels), and every level asks
for the same precision in metres. A level whose warp file states an uncertainty (``WARP_UNCERTAINTY_KEY``) gets it as a
floor on ``r`` (``warp_floor_m``), so a perfect answer is never failed by the warp; no warp in the repository or in the
Stage-1 development areas states one today, so the floor is null everywhere (no uncertainty is invented).

How G* is read (``walkway_segments``): every edge's polyline, world x and y in metres, each segment once; a node is not
length. Every G* this repository reads (area C's, the six Stage-1 areas' at MapLadder 2.5.0 and 2.6.0) is one planar
graph in the Isaac frame: its points are [x, y] with no z and no node or edge names a floor, and the indoor areas are
one storey each. The rule is planar for that reason: a G* whose points carry a third coordinate or whose nodes or edges
name a floor, level, storey or z is refused (``GraphFloorsError``), never flattened, because a disc in x and y would
then count the walkways of another floor as near the start. A multi-storey area needs its own rule first.

``nearest_nodes`` (O21, 2026-10-26; the old records'). The first localization names a node of the level's node table; it
passes when that node is one of the ``start_check_allowed(N)`` nodes nearest the settled true start, of the table's N
nodes, by ground distance (each node's world position through the level's warp); said as a radius: the named node lies
within ``radius_m``, the distance to the ``start_check_allowed(N)``-th nearest node. A uniformly random guess among the
nodes passes about ``NEAREST_NODES_SHARE`` (0.2, kept for the old records) of the time (within 1/(2N)), and naming the node nearest the start always
passes, however far it is. A record whose localizations carry no ``map_point`` is an old record and is judged so.

The blind bar (``blind_bar``): the best single fixed point's pass rate over a level's episodes, the candidates G*'s nodes
and points along its edges every ``BLIND_BAR_STEP_M`` (``blind_bar_candidates``), the first of the best in that order.
A guess smarter than random (an area's centre) can beat the share; the bar shows by how much. That bar is in-sample:
the point is chosen on the episodes it is scored on, the best of about 2,000. The held-out bar (P25,
``held_out_blind_bar``) chooses the point on one half of the episodes and tests it on the other, both ways, and
averages the two test rates; the halves (``held_out_halves``) are fixed by each episode's requested start alone, so
they do not depend on the rows' order and are the same at every level of a ladder whose rows share their starts. The
chance-corrected score (``chance_corrected``) is (pass - bar) / (1 - bar) with the held-out bar.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# The share each rule allows. ground_share: the share of G*'s walkway length around the true start, 0.05 (owner, P25,
# 2026-11-08, docs/DECISIONS.md fw-25: "Yes sure" to "A smaller circle (5%): yes or no?"; it was 0.2 under P24, where a
# fixed central point passed 0.68 of area C's start checks). nearest_nodes: the share of a node table's nodes nearest the
# true start, 0.2 (owner decision O21, 2026-10-26), kept so the old records score exactly as before.
GROUND_SHARE_SHARE = 0.05
NEAREST_NODES_SHARE = 0.2
# The share a ground_share verdict of P24 that records none was judged at (a localizing run's recorded localizations
# before P25: ``judged_share``); every P24 gate records its share.
P24_GROUND_SHARE = 0.2
START_CHECK_SHARE = GROUND_SHARE_SHARE  # the share a new gate record is judged at (its rule: START_CHECK_RULE)
GROUND_SHARE_RULE = "ground_share"      # P24: a point within the radius holding the share of G* (new records)
NEAREST_NODES_RULE = "nearest_nodes"    # O21: one of the nodes nearest the start (old records)
START_CHECK_RULE = GROUND_SHARE_RULE    # the rule a new gate record is judged by
START_CHECK_RULES = (GROUND_SHARE_RULE, NEAREST_NODES_RULE)
# The reason of a setting-U gate whose method never localized (mapnav_runner.scoring.scoring_gate): it names the rule
# it never met, but judged nothing, so it joins a row of either rule (row_identity.record_start_check_rule).
NEVER_LOCALIZED_REASON = "the method never localized, so its init gate was never passed"
# A setting-U gate the evaluation side could not judge for want of something of its own (a node named with no map point
# on a level whose node table it does not hold; a map point with no ground_share judge): ``pass`` null, status
# ``unjudged`` with its reason. It never fails the method, stops it or counts toward start_check_passed or
# localized_wrong; its run's success columns are null (not recorded), never passed on the arrival alone.
GATE_UNJUDGED = "unjudged"
GATE_NOT_APPLICABLE = "not_applicable"
# The reason of a localizing run's not-applicable gate (fw-19, ``mapnav_runner.gate.LOCALIZING_REASON``), and the key
# under which its gate names the rule its recorded localizations were judged by (P24): ``ground_share`` (a map point),
# ``node`` (node rows only, the old records' way) or null (none judged).
LOCALIZING_REASON = "localization optional and recorded, fw-19: no start check"
LOCALIZATIONS_JUDGED_BY = "localizations_judged_by"
# Beside it (P25), written only when its localizations were judged by ground_share: the share they were judged at. A
# localizing gate of P24 holds none and was judged at 0.2 (``P24_GROUND_SHARE``).
LOCALIZATIONS_SHARE = "localizations_share"
NODE_JUDGED = "node"
# The key of a level's warp.json that states its uncertainty in metres (a finite number >= 0), the floor on r. No warp
# file states one today (P24: "a level whose warp records an uncertainty gets a floor on r"; none is invented).
WARP_UNCERTAINTY_KEY = "uncertainty_m"
# The blind bar's candidates: G*'s nodes and points along its edges this far apart (metres, from each edge's first
# point). The owner's (2026-11-08, docs/DECISIONS.md fw-24 (defaults)). At share 0.05 (P25) the smallest radii met are
# indoors, mlH2's 0.54 to 3.27 m (median 1.01 m, every G* node a start): the 0.5 m step is 0.93 of the smallest radius
# (0.35 of it at 0.2, where the smallest was 1.42 m), and a point of a walkway lies at most 0.25 m from its nearest
# candidate along the walkway, about half the smallest radius. Measured (P25, docs/DECISIONS.md fw-25), the in-sample
# bar at 0.5 m equals the one at 0.1 m at 0.05 on area C's episodes and on the four development areas (mlA, mlC, mlH2,
# mlN02), and at 0.2 on all but mlN02 (0.382 against 0.389, one start of 157).
BLIND_BAR_STEP_M = 0.5
# The keys a node or an edge of G* may not carry: they would name a floor (module docstring).
FLOOR_KEYS = ("z", "floor", "level", "storey", "story")
BISECTION_STEPS = 200         # far more than float64 needs: the bracket stops shrinking first

Point = Tuple[float, float]


class GraphFloorsError(ValueError):
    """A G* the planar ground_share rule cannot read (module docstring): refused, never flattened."""


# ----- nearest_nodes (O21, old records) -------------------------------------------------------------------------------
def start_check_allowed(n_nodes: int, share: float = NEAREST_NODES_SHARE) -> int:
    """How many of a node table's ``n_nodes`` nodes, nearest the true start, the first localization may name: the
    share of them rounded half up, at least one."""
    if n_nodes < 1:
        raise ValueError("the start check needs a node table with at least one node")
    return max(1, math.floor(share * n_nodes + 0.5))


def start_check_verdict(predicted: Optional[Point], start: Point, nodes: Iterable[Point],
                        share: float = NEAREST_NODES_SHARE) -> dict:
    """The nearest_nodes start check of one localization: ``predicted`` the world position (x, y) of the node it names
    (None when the node table does not hold that node), ``start`` the settled true start, ``nodes`` the world positions
    of every node of the table. Returns the rule, the share, the node count, how many nearest nodes it allows, the
    radius (the distance from the start to the last of them), the named node's distance and ``pass``; distances are
    rounded to 0.01 m, the verdict is taken before rounding."""
    ranked: Sequence[float] = sorted(math.dist(start, p) for p in nodes)
    allowed = start_check_allowed(len(ranked), share)
    radius = ranked[allowed - 1]
    d = None if predicted is None else math.dist(start, predicted)
    return {"rule": NEAREST_NODES_RULE, "share": share, "nodes": len(ranked), "allowed_nodes": allowed,
            "radius_m": round(radius, 2), "predicted_m": None if d is None else round(d, 2),
            "pass": d is not None and d <= radius}


# ----- ground_share (P24) ---------------------------------------------------------------------------------------------
def map_point_of(value) -> Tuple[float, float]:
    """A localization's ``map_point`` as (fx, fy): two finite numbers in [0, 1] (not booleans); anything else raises
    ValueError naming it."""
    ok = (isinstance(value, (list, tuple)) and len(value) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0
                  for v in value))
    if not ok:
        raise ValueError(f"map_point must be [fx, fy], two finite fractions of the map picture in [0, 1], not "
                         f"{value!r}")
    return float(value[0]), float(value[1])


def place_map_point(map_point, warp, near=None) -> Point:
    """The world position (x, y) of a map point through the level's warp (``warp_model.Warp.frac_to_world``: u = fx *
    W, v = fy * H), as the scorer places a parse node. Through a level's drawing (``drawing.LevelDrawing``), which may
    draw several places at one point, ``near`` (the true place the pointed place is compared with) picks the one
    nearest it (W1b, R2); a warp draws one place at each point and ignores it."""
    fx, fy = map_point_of(map_point)
    import inspect
    if near is not None and "near" in inspect.signature(warp.frac_to_world).parameters:
        x, y = warp.frac_to_world(fx, fy, near=tuple(float(c) for c in near))
    else:
        x, y = warp.frac_to_world(fx, fy)
    return float(x), float(y)


def walkway_segments(gstar: Mapping) -> np.ndarray:
    """G*'s walkways as segments, an (N, 4) array of [x0, y0, x1, y1] in metres: every edge's polyline, zero-length
    pieces left out. Refused (``GraphFloorsError``): a G* with no edges or no length, an edge without a polyline of at
    least two points, a point that is not [x, y] (a z among them), a node or an edge naming a floor (``FLOOR_KEYS``),
    and a G* whose walkways overlap themselves (``overlapping_segments``: a segment duplicated in either direction, or
    two collinear segments sharing a positive length, in one edge or across two), which would count that length twice.
    Two edges joining the same two nodes by different polylines are legal (mlN02 has two such pairs)."""
    edges, nodes = gstar.get("edges"), gstar.get("nodes") or []
    if not isinstance(edges, list) or not edges:
        raise GraphFloorsError("G* has no edges: the ground_share radius needs its walkways")
    for what, items in (("node", nodes), ("edge", edges)):
        for item in items:
            named = [k for k in FLOOR_KEYS if isinstance(item, Mapping) and k in item]
            if named:
                raise GraphFloorsError(f"G* {what} {item.get('id')!r} names {named}: the ground_share rule is planar "
                                       "and reads a one-storey G* only (a multi-storey area needs its own rule)")
    out: List[List[float]] = []
    for e in edges:
        line = e.get("polyline") if isinstance(e, Mapping) else None
        if not isinstance(line, list) or len(line) < 2:
            raise GraphFloorsError(f"G* edge {e.get('id') if isinstance(e, Mapping) else e!r} has no polyline of two "
                                   "or more points")
        for p in line:
            if not (isinstance(p, (list, tuple)) and len(p) == 2
                    and all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in p)):
                raise GraphFloorsError(f"G* edge {e.get('id')!r} has the point {p!r}: the ground_share rule reads "
                                       "planar points [x, y] only (a z would mean floors)")
        out += [[*a, *b] for a, b in zip(line[:-1], line[1:]) if math.dist(a, b) > 0.0]
    segs = np.asarray(out, dtype=float).reshape(-1, 4)
    if not len(segs):
        raise GraphFloorsError("G* has no walkway length")
    owner = [e.get("id") for e in edges for a, b in zip(e["polyline"][:-1], e["polyline"][1:]) if math.dist(a, b) > 0.0]
    clash = overlapping_segments(segs)
    if clash:
        (i, j, length), more = clash[0], len(clash) - 1
        raise GraphFloorsError(f"G* walkways overlap: a segment of edge {owner[i]!r} and one of edge {owner[j]!r} share "
                               f"{length:.3f} m{f' ({more} more overlap(s))' if more else ''}; each walkway is counted "
                               "once, so such a G* is refused, never flattened")
    return segs


OVERLAP_TOL_M = 1e-6          # collinear within this distance, sharing more than this length: an overlap


def overlapping_segments(segs: np.ndarray, tol_m: float = OVERLAP_TOL_M) -> List[Tuple[int, int, float]]:
    """Every pair (i, j, shared length) of segments (``walkway_segments``' rows, i < j) that lie on one line (each end
    of j within ``tol_m`` of i's line and the reverse) and share more than ``tol_m`` of length: an exact duplicate in
    either direction among them. Segments meeting end to end share nothing. Vectorised over the pairs whose boxes
    touch."""
    n = len(segs)
    if n < 2:
        return []
    lo = np.minimum(segs[:, :2], segs[:, 2:]) - tol_m
    hi = np.maximum(segs[:, :2], segs[:, 2:]) + tol_m
    i, j = np.triu_indices(n, 1)
    touch = np.all(lo[i] <= hi[j], axis=1) & np.all(lo[j] <= hi[i], axis=1)
    i, j = i[touch], j[touch]
    if not len(i):
        return []
    a, b = segs[i, :2], segs[i, 2:]
    c, d = segs[j, :2], segs[j, 2:]
    ab, cd = b - a, d - c
    la, lc = np.hypot(*ab.T), np.hypot(*cd.T)

    def dist_line(p, o, v, length):          # distance of points p from the lines through o along v
        return np.abs((p - o)[:, 0] * v[:, 1] - (p - o)[:, 1] * v[:, 0]) / length
    collinear = ((dist_line(c, a, ab, la) <= tol_m) & (dist_line(d, a, ab, la) <= tol_m)
                 & (dist_line(a, c, cd, lc) <= tol_m) & (dist_line(b, c, cd, lc) <= tol_m))
    u = ab / la[:, None]
    tc = ((c - a) * u).sum(1)
    td = ((d - a) * u).sum(1)
    shared = np.minimum(la, np.maximum(tc, td)) - np.maximum(0.0, np.minimum(tc, td))
    hit = collinear & (shared > tol_m)
    return [(int(p), int(q), float(s)) for p, q, s in zip(i[hit], j[hit], shared[hit])]


def _segment_terms(segs: np.ndarray, centre) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per segment (its length L, the signed position t0 of the centre's foot along it from its first point, the
    centre's distance h to its line)."""
    c = np.asarray(centre, dtype=float)[:2]
    a, b = segs[:, :2], segs[:, 2:]
    d = b - a
    L = np.hypot(d[:, 0], d[:, 1])
    u = d / L[:, None]
    ac = c - a
    t0 = ac[:, 0] * u[:, 0] + ac[:, 1] * u[:, 1]
    h = np.abs(ac[:, 0] * u[:, 1] - ac[:, 1] * u[:, 0])
    return L, t0, h


def _within(terms, r: float) -> float:
    """The walkway length inside the closed disc of radius r: per segment, its chord [t0 - w, t0 + w], w = sqrt(r^2 -
    h^2), clipped to [0, L]."""
    L, t0, h = terms
    w = np.sqrt(np.clip(r * r - h * h, 0.0, None))
    inside = np.clip(np.minimum(L, t0 + w) - np.maximum(0.0, t0 - w), 0.0, None)
    return float(np.where(r >= h, inside, 0.0).sum())


def walkway_length_within(segs: np.ndarray, centre, r: float) -> float:
    """The length of G*'s walkways (``walkway_segments``) inside the closed disc of radius ``r`` around ``centre``."""
    return _within(_segment_terms(segs, centre), float(r))


def share_radius(segs: np.ndarray, centre, share: float = GROUND_SHARE_SHARE) -> float:
    """The smallest radius r of a closed disc around ``centre`` holding ``share`` of G*'s walkway length, exactly and
    deterministically: the length inside, f(r), is continuous and non-decreasing, and its form changes only at each
    segment's line distance h and its two end distances (``_within``); the first such breakpoint, in sorted order,
    where f reaches the share brackets r, and a bisection inside that bracket ends where float64 stops shrinking it.
    No sampling."""
    if not 0.0 < share <= 1.0:
        raise ValueError(f"the share must lie in (0, 1], not {share!r}")
    terms = _segment_terms(segs, centre)
    L, t0, h = terms
    target = share * float(L.sum())
    c = np.asarray(centre, dtype=float)[:2]
    ends = np.concatenate([np.hypot(*(segs[:, :2] - c).T), np.hypot(*(segs[:, 2:] - c).T)])
    breaks = np.unique(np.concatenate([[0.0], h, ends]))
    lo_i, hi_i = 0, len(breaks) - 1              # f(breaks[-1]) is the whole length (every end inside): >= target
    while hi_i - lo_i > 1:                        # the first breakpoint whose f reaches the target
        mid = (lo_i + hi_i) // 2
        if _within(terms, float(breaks[mid])) >= target:
            hi_i = mid
        else:
            lo_i = mid
    if _within(terms, float(breaks[lo_i])) >= target:
        return float(breaks[lo_i])
    lo, hi = float(breaks[lo_i]), float(breaks[hi_i])
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        if _within(terms, mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def warp_floor_m(warp_doc: Optional[Mapping]) -> Optional[float]:
    """The uncertainty a level's warp.json states (``WARP_UNCERTAINTY_KEY``, metres), the floor on r; None when it
    states none. A stated value that is not a finite number >= 0 raises ValueError."""
    if not isinstance(warp_doc, Mapping) or warp_doc.get(WARP_UNCERTAINTY_KEY) is None:
        return None
    v = warp_doc[WARP_UNCERTAINTY_KEY]
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0):
        raise ValueError(f"warp {WARP_UNCERTAINTY_KEY} must be a finite number of metres >= 0, not {v!r}")
    return float(v)


def ground_share_verdict(predicted: Optional[Point], start: Point, segs: np.ndarray,
                         share: float = GROUND_SHARE_SHARE, warp_floor: Optional[float] = None) -> dict:
    """The ground_share check of one placed point (``predicted``, world x, y; None: no point) around ``start``: the
    rule, the share, ``share_radius_m`` (the radius holding the share of G*), ``warp_floor_m`` (the level's stated warp
    uncertainty, null when none), ``r_m`` (the radius applied: the larger of the two), ``predicted_m`` (the point's
    distance) and ``pass``; distances rounded to 0.01 m, the verdict taken before rounding."""
    radius = share_radius(segs, start, share)
    r = radius if warp_floor is None else max(radius, float(warp_floor))
    d = None if predicted is None else math.dist(tuple(start)[:2], tuple(predicted)[:2])
    return {"rule": GROUND_SHARE_RULE, "share": share, "share_radius_m": round(radius, 2), "warp_floor_m": warp_floor,
            "r_m": round(r, 2), "predicted_m": None if d is None else round(d, 2), "pass": d is not None and d <= r}


@dataclass(frozen=True)
class GroundShare:
    """The ground_share judge of one level: G*'s walkway segments (``walkway_segments``), the level's warp
    (``warp_model.Warp``), its floor (``warp_floor_m``) and the share."""
    segments: np.ndarray
    warp: object
    warp_floor_m: Optional[float] = None
    share: float = GROUND_SHARE_SHARE

    def place(self, map_point) -> Point:
        return place_map_point(map_point, self.warp)

    def radius(self, centre) -> float:
        """The radius applied around ``centre``: the share radius, floored by the level's warp uncertainty."""
        r = share_radius(self.segments, centre, self.share)
        return r if self.warp_floor_m is None else max(r, self.warp_floor_m)

    def verdict(self, map_point, centre) -> dict:
        """``ground_share_verdict`` of a map point (placed through the warp) around ``centre``, with the point."""
        fx, fy = map_point_of(map_point)
        placed = place_map_point([fx, fy], self.warp, near=tuple(centre))       # the place drawn there nearest it
        return {**ground_share_verdict(placed, tuple(centre), self.segments, self.share,
                                       self.warp_floor_m), "map_point": [fx, fy]}


# ----- the blind bar --------------------------------------------------------------------------------------------------
def blind_bar_candidates(gstar: Mapping, step_m: float = BLIND_BAR_STEP_M) -> np.ndarray:
    """The blind bar's candidate points, an (M, 2) array in a fixed order: G*'s nodes in its order, then along each
    edge's polyline, in G*'s order, the points every ``step_m`` metres of arc length from its first point (its first
    point included, its last point when the step lands on it)."""
    walkway_segments(gstar)                       # the same refusals as the rule itself
    pts = [[float(n["x"]), float(n["y"])] for n in gstar.get("nodes") or []]
    for e in gstar["edges"]:
        line = np.asarray(e["polyline"], dtype=float)
        seg = np.hypot(*np.diff(line, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        k = np.arange(0, int(math.floor(s[-1] / step_m + 1e-9)) + 1) * step_m
        pts += np.column_stack([np.interp(k, s, line[:, 0]), np.interp(k, s, line[:, 1])]).tolist()
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def blind_bar(starts: Sequence[Point], radii: Sequence[float], candidates: np.ndarray) -> dict:
    """The best single fixed point over episodes (``starts`` their true starts, ``radii`` the radius applied around
    each): its pass rate, the passes and the episodes, the point (the first candidate in order with the most passes) and
    the number of candidates."""
    S = np.asarray(starts, dtype=float).reshape(-1, 2)
    R = np.asarray(radii, dtype=float).reshape(-1)
    if len(S) != len(R) or not len(S):
        raise ValueError("the blind bar needs one radius per episode and at least one episode")
    C = np.asarray(candidates, dtype=float).reshape(-1, 2)
    d = np.hypot(C[:, None, 0] - S[None, :, 0], C[:, None, 1] - S[None, :, 1])
    passes = (d <= R[None, :]).sum(axis=1)
    k = int(np.argmax(passes))
    return {"pass_rate": float(passes[k]) / len(S), "passes": int(passes[k]), "episodes": len(S),
            "point": [round(float(C[k, 0]), 3), round(float(C[k, 1]), 3)], "candidates": len(C)}


# ----- the held-out bar and the chance-corrected score (P25) ----------------------------------------------------------
START_KEY_DECIMALS = 3       # a requested start's key: its x and y rounded to the millimetre (``start_key``)


def start_key(x: float, y: float) -> str:
    """The key that places an episode in a half of the held-out split: its requested start's x and y rounded to
    ``START_KEY_DECIMALS`` (a millimetre), as text. Every level of a ladder whose rows share a start gives the same
    key, whatever its episode id or the rows' order."""
    return ",".join(f"{float(round(float(v), START_KEY_DECIMALS)) + 0.0:.{START_KEY_DECIMALS}f}" for v in (x, y))


def held_out_halves(keys: Sequence[str]) -> List[int]:
    """The half (0 or 1) of each episode, from its key (``start_key``): the distinct keys sorted by the sha256 of their
    text (then by the text), then dealt alternately to half 0 and half 1, so the halves differ by at most one start,
    every episode of one start falls in one half (a start is never fitted and tested at once), and the split depends on
    the set of keys alone: not on the rows' order, their ids or their level."""
    import hashlib
    order = sorted(set(keys), key=lambda k: (hashlib.sha256(k.encode("utf-8")).hexdigest(), k))
    half = {k: i % 2 for i, k in enumerate(order)}
    return [half[k] for k in keys]


def held_out_blind_bar(starts: Sequence[Point], radii: Sequence[float], candidates: np.ndarray,
                       halves: Sequence[int]) -> dict:
    """The held-out blind bar: the best fixed point (``blind_bar``: the first of the best in the candidates' order)
    chosen on one half's episodes (``halves``: 0 or 1 per episode, ``held_out_halves``) and its pass rate on the other
    half's, both ways; ``bar`` the mean of the two test rates. Returns {status "computed", bar, halves: [{fit_half,
    fit_episodes, test_episodes, point, fit_rate, test_rate}]}, or, when a half holds no episode, {status "not
    computed", bar None, why}: a held-out bar needs both halves, and none is ever made up."""
    S = np.asarray(starts, dtype=float).reshape(-1, 2)
    R = np.asarray(radii, dtype=float).reshape(-1)
    H = np.asarray(list(halves), dtype=int).reshape(-1)
    if not (len(S) == len(R) == len(H)) or not len(S):
        raise ValueError("the held-out bar needs one radius and one half per episode and at least one episode")
    if set(H.tolist()) - {0, 1}:
        raise ValueError("a held-out half is 0 or 1")
    sizes = [int((H == h).sum()) for h in (0, 1)]
    if min(sizes) == 0:
        return {"status": "not computed", "bar": None,
                "why": f"a half of the held-out split has no episode ({sizes[0]} and {sizes[1]} episode(s) over "
                       f"{len(S)}: the split is by requested start, and one start fills one half)"}
    C = np.asarray(candidates, dtype=float).reshape(-1, 2)
    ok = np.hypot(C[:, None, 0] - S[None, :, 0], C[:, None, 1] - S[None, :, 1]) <= R[None, :]
    out = []
    for fit in (0, 1):
        f, t = H == fit, H != fit
        k = int(np.argmax(ok[:, f].sum(axis=1)))         # as blind_bar: the first candidate with the most passes
        out.append({"fit_half": fit, "fit_episodes": int(f.sum()), "test_episodes": int(t.sum()),
                    "point": [round(float(C[k, 0]), 3), round(float(C[k, 1]), 3)],
                    "fit_rate": float(ok[k, f].mean()), "test_rate": float(ok[k, t].mean())})
    return {"status": "computed", "bar": float(np.mean([h["test_rate"] for h in out])), "halves": out}


def chance_corrected(pass_rate: Optional[float], bar: Optional[float]) -> dict:
    """The chance-corrected score (pass - bar) / (1 - bar) of a start check's raw pass rate against its held-out blind
    bar: {value, why}. Negative values are kept (worse than blind guessing). ``value`` is None, with ``why``, when no
    start check was judged (``pass_rate`` None), when the bar is not known (``bar`` None) or when the bar is 1 (no room
    above blind guessing)."""
    if pass_rate is None:
        return {"value": None, "why": "no start check passed or failed: no pass rate"}
    if bar is None:
        return {"value": None, "why": "no held-out blind bar"}
    if bar >= 1.0:
        return {"value": None, "why": "the held-out blind bar is 1: no room above blind guessing"}
    return {"value": (float(pass_rate) - float(bar)) / (1.0 - float(bar)), "why": None}


__all__ = ["BLIND_BAR_STEP_M", "GROUND_SHARE_RULE", "GraphFloorsError", "GroundShare", "NEAREST_NODES_RULE",
           "NEVER_LOCALIZED_REASON", "GATE_UNJUDGED", "GATE_NOT_APPLICABLE", "LOCALIZING_REASON",
           "LOCALIZATIONS_JUDGED_BY", "NODE_JUDGED",
           "START_CHECK_RULE", "START_CHECK_RULES", "START_CHECK_SHARE", "WARP_UNCERTAINTY_KEY", "blind_bar",
           "blind_bar_candidates", "ground_share_verdict", "map_point_of", "place_map_point", "share_radius",
           "start_check_allowed", "start_check_verdict", "walkway_length_within", "walkway_segments", "warp_floor_m",
           "overlapping_segments", "OVERLAP_TOL_M", "GROUND_SHARE_SHARE", "NEAREST_NODES_SHARE", "P24_GROUND_SHARE",
           "LOCALIZATIONS_SHARE", "START_KEY_DECIMALS", "start_key", "held_out_halves", "held_out_blind_bar",
           "chance_corrected"]
