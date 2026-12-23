"""A level's drawing on G*, as the evaluation side reads it, and a true pose told where the drawing draws it.
EVALUATION SIDE ONLY: it reads the level's truth (``truth/<L>/warp.json``, ``truth/<L>/drawn_graph.json``,
``truth/<L>/labels.json``, its drawn marks (``truth/<L>/marks.json``; ``marks_of``), the map's body its marks are cut
to (``truth/<L>/georef.json``; ``body_of``), the area's landmarks (``truth/area.json``) and G*,
``truth/gt_graph/gt_graph.json``).

The rule (clean round W1b, 2026-12-18, as the coordinator amended it that day: track A; ``RULE``): the told position
is the place on the drawing. Drawn ways are exact; every mark is a label. Between the ways the position is
interpolated. The direction is read against the drawn ways around the robot.

The drawing (``LevelDrawing``):

- a drawn line's world line is its G* chain (``chains``: its ``gstar_edges`` walked from a member of its u to a member
  of its v, the walk that joins best); a drawn node's members are its G* node and, on a sketch, its branch set; a line
  is **faithful** when it and its chain carried through the level's warp lie within tau (``TAU_FRAC`` of the map's
  long edge) of each other everywhere, each sampled every map pixel (``faithful``, a record only; ``way_off`` how far);
- a drawn mark (a box, an icon, a model, a lot, a drawn room or area, an area's word; a place marker, the numbered pin
  beside a mark, is none) is a label: it names the thing it is drawn for and pins nothing, wherever it is drawn. The
  drawing still pairs each mark with the footprint it stands for (``pairs``: the pieces its marks file names, one
  piece or the hull of several, a mark of several rings each ring with a piece of its landmark; else a landmark drawn
  piece by piece pairs mark and piece, and one drawn otherwise has its pieces grouped as W2's goal zone groups them,
  ``ZONE_GROUP_GAP_M``, each mark with a group, the pairing nearest on the map; a footprint reaching past the map's
  body is cut to it, as its mark is), for the checks that read the marks (``told_check``: how much of a marked
  footprint's ground is told inside its mark, and W2's rule 1, both reported); ``mark_off`` is how far each mark lies
  from the warp's image of its footprint;
- the drawing is **plain** when it draws every way of G* once, each within ``PLAIN_PX`` (3 px) of the warp's image of
  its chain, and no drawn node holds several G* nodes (``plain``, the same as ``ways_plain``): the pose is then the
  warp's (``warp.world_to_map_from_eval_warp``, the same function: the same numbers, byte for byte), wherever the
  marks are drawn.

The pose on a drawing that is not plain, ``LevelDrawing.pose``:

- **place: a rubber sheet pinned by the drawn ways and hubs, and nothing else** (``told_px``): told(p) = W(p) + the
  weighted mean of the corrections known where the map draws a way: on each drawn line, sampled every h = r0 / 6 along
  its chain, the drawn line's point at the same arc fraction of the chain's warp image minus that image; at a hub drawn
  as one point (a drawn node of several G* nodes), its middle at the drawn point and its nodes no line leaves from
  within the circle its lines start on (``hub_pins``). A sample's weight is the metres of line it stands for over
  (d^2 + h_i^2)^2, d its distance from p and h_i its softening: h, except where two drawn things run close
  (``SOFTENING``; W1b (a), the coordinator's of 18 Dec): a sample within 3 h of another way's or hub's sample, or of
  its own way's more than 6 h further along it (a chain that turns back beside itself), that the sheet at h tells more
  than 3 px off its drawn place (another thing's corrections leaking in, where two chains run 0.05 to 0.25 m apart and
  are drawn apart) starts a close stretch, and on it, out to where the gap reaches 3 h, the
  chain is sampled at a third of its gap to the other thing and each sample softened by that much, never below 1 cm
  (its nearest such sample on the other thing likewise). Elsewhere the sheet is the same, sample for sample. The told
  place lies on the drawn line along a drawn way and moves inside a hub.
  It is never clipped to the map's frame: a robot off the drawn ground is told beyond it, as the warp tells it there;
- **heading: read against the drawn ways round the robot** (``anchors``; ``kept_pairs`` chooses the pairs once a
  place and ``carry_kept`` carries a heading between them; ``carry`` is the two in one). Each drawn line whose chain
  passes within 2 r0 gives the pairs (the chain's direction at the robot's foot, the drawn line's direction at the
  same arc fraction), forward and back (one at a line's end); inside a hub of several G* nodes, or within 2 r0 of it,
  each of its lines gives (the world direction to the point r0 past its port, the map direction from the told place to
  that point's drawn place). The pairs are taken nearest first, and one that would break the world's order round the
  robot is dropped; the heading is interpolated between the two pairs round the robot's own direction. A line's or a
  hub's pairs farther than r0 fade in from 2 r0, nearest first; where the two nearest lie within r0 / 6 of each other
  their two orders are blended (R5). Further than 2 r0 from every drawn way (and from every hub) the heading is the
  told place's own: the direction from the told place to the told place of the point r ahead over rings r0, 2 r0,
  4 r0 ... that turn once round one way, blended continuously across each ring's validity margin
  (``RING_MARGIN_BLEND_DEG``, ``minpx`` to ``2 * minpx``; falling back to ``warp.warp_headings`` — the exact local
  triangle Jacobian on ``PiecewiseAffineWarp``, or a ``WARP_HEADING_EPS_M`` step on linear/other warps — when no ring
  reaches full weight); between r0 and 2 r0 the two
  are blended. Two headings are blended lifted together over a turn (``_lift_blend``), so the told heading turns once
  round one way (R3);
- r0 is the episode's success radius (``r0_m``; 3 m outdoors, 1 m indoors; ``R0_DEFAULT_M`` when none is given).

Each pose on a drawing that is not plain names how it was told (``carried``: ``by`` "sheet", the heading's source
``heading``: "ways", "sheet" or "blend", and what the robot stood at, ``on``: "line:<id>", "hub:<id>" or "off"). The
heading is degrees clockwise from the map's up direction, in [0, 360), as the warp's.

The drawing is also the level's frame for places (``to_frac``, ``frac_to_world``, ``world_to_map``): through the warp
on a plain drawing, through the told place (and its inverse) otherwise, so that whatever places a point on the map, or
reads one back, does so where the pose is told.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .warp import load_eval_warp, warp_headings, world_to_map_from_eval_warp

TAU_FRAC = 0.02           # tau: 2% of the map's long edge (the offline tasks' tau, which their Plan reading uses)
STEP_PX = 1.0             # a line and its chain's image are compared every map pixel (as the Plan reading compares them)
R0_DEFAULT_M = 3.0        # r0 when no success radius is given (an outdoor area's)
SHEET_POWER = 4           # the sheet's weights: metres of line over (d^2 + h^2)^(SHEET_POWER / 2)
SAMPLES_PER_R0 = 6        # h = r0 / SAMPLES_PER_R0: the sheet's sample spacing and its softening length
CLOSE_GAP_H = 3.0         # a sample within this many h of another way's or hub's sample is close (W1b (a), 18 Dec)
CLOSE_OFF_PX = 3.0        # ... and softened by its gap where the sheet at h tells it farther than this off its line
SOFT_MIN_M = 0.01         # the softening never below 1 cm
SOFTENING = ("h = r0/6, except where a way's or a hub's sample lies within 3 h of another way's or hub's sample (or "
             "of its own way's more than 6 h along it) and the sheet at h tells it more than 3 px off its drawn "
             "place: that stretch (out to where the gap reaches 3 h) is sampled and softened at a third of its gap, "
             "never below 1 cm")
ORDER_SLACK_DEG = 150.0   # a pair whose map gap differs from its world gap by more than this is dropped
SAME_DIRECTION_DEG = 1.0  # two pairs this near in the world are one (the nearer kept)
RING_POINTS = 72          # the sheet's heading: the ring checked round the robot (every 5 deg, as a turn is blended)
RING_DOUBLINGS = 6        # r0 doubled at most this often
RING_MARGIN_BLEND_DEG = 1.0  # continuous blend width on a ring's min clockwise step (deg); radius blends over [minpx, 2*minpx]
WARP_HEADING_EPS_M = 0.05  # local step for non-piecewise warp fallback heading (PiecewiseAffineWarp uses exact _Ai Jacobian)
INVERSE_STARTS = 8        # the sheet's inverse starts from this many samples told nearest the map point (and the warp)
INVERSE_STEPS = 12        # Gauss-Newton steps from each start
INVERSE_TOL_PX = 0.05     # a start is taken once the sheet tells its point this near the map point
PLAIN_PX = 3.0            # a drawn way this near the warp's image of its chain is the warp's (a mark, anywhere)
TIE_R0 = 1.0 / 6.0        # two lines or hubs nearer each other than this (times r0) blend their pairs' two orders
TURN_STEP_DEG = 5.0       # two headings blended at one place are lifted together over a turn sampled this finely
ZONE_GROUP_GAP_M = 15.0   # a landmark's pieces closer than this are one group (W2's goal zone, episode_draw)
MARK_KINDS = ("landmark", "building", "lot", "area", "icon", "plaza_outline", "hub", "box", "room")
LABEL_KINDS = ("area word",)   # W3's "word only" mark of an area (its word's box): a label, not the area's outline (R11)
PIN_KINDS = ("marker",)   # W3's "place marker": a numbered pin set beside a mark, not a drawing of the place
RULE = ("The told position is the place on the drawing. Drawn ways are exact; every mark is a label. Between the "
        "ways the position is interpolated. The direction is read against the drawn ways around the robot.")
POSE_RULE = ("W1b (2026-12-18, replacing O102's hub point; track A, marks are labels): " + RULE + " On a plain drawing "
             "(every way of G* drawn once within 3 px of the warp's image of its chain, no merged node) the warp's "
             "pose; otherwise a rubber sheet pinned by the drawn ways and hubs alone (the warp plus the inverse-distance "
             "mean, power 4 in metres, of the corrections known on the drawn ways, at the chain image's arc fraction, "
             "and at each hub drawn as one point; softened by r0/6, by a third of the gap where two drawn things run close and "
             "the sheet would miss one), never clipped to the frame, and the heading read against the drawn "
             "ways and hub exits round the robot (nearest first, the world's order kept, interpolated), the told "
             "place's own direction further than 2 r0 from every way (mapnav_eval.score.drawing)")


# ----- lines -----------------------------------------------------------------------------------------------------
def samples(pts, step: float) -> np.ndarray:
    """A line's points every ``step`` along each segment from its start, and its last point."""
    P = np.asarray(pts, float).reshape(-1, 2)
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)


def arc(P) -> np.ndarray:
    """Arc length at each point of a line."""
    P = np.asarray(P, float).reshape(-1, 2)
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))] if len(P) > 1 else np.zeros(len(P))


def seg_dist(P, Q) -> np.ndarray:
    """Each point of P's distance to the line Q."""
    P = np.asarray(P, float).reshape(-1, 2)
    Q = np.asarray(Q, float).reshape(-1, 2)
    if len(Q) == 1:
        return np.hypot(P[:, 0] - Q[0, 0], P[:, 1] - Q[0, 1])
    A, AB = Q[:-1], np.diff(Q, axis=0)
    L2 = np.einsum("ij,ij->i", AB, AB)
    L2 = np.where(L2 > 0, L2, 1.0)
    out = np.empty(len(P))
    for c in range(0, len(P), 2048):
        p = P[c:c + 2048]
        t = np.clip(((p[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None], 0.0, 1.0)
        fx = A[None, :, 0] + t * AB[None, :, 0]
        fy = A[None, :, 1] + t * AB[None, :, 1]
        out[c:c + 2048] = np.hypot(p[:, None, 0] - fx, p[:, None, 1] - fy).min(axis=1)
    return out


def foot(Q, p) -> Tuple[float, int]:
    """(the arc length along the line Q of its point nearest p, the index of the segment that point lies on; -1 for a
    line of one point). The first such segment on a tie."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    if len(Q) == 1:
        return 0.0, -1
    p = np.asarray(p, float).reshape(2)
    A, AB = Q[:-1], np.diff(Q, axis=0)
    L2 = np.einsum("ij,ij->i", AB, AB)
    t = np.where(L2 > 0, np.clip(((p - A) * AB).sum(1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0), 0.0)
    d = np.hypot(*(p - (A + t[:, None] * AB)).T)
    k = int(np.argmin(d))
    return float(arc(Q)[k] + t[k] * math.sqrt(float(L2[k]))), k


def map_bearing(a, b) -> float:
    """The direction from map point a to b, degrees clockwise from the map's up direction (image v down), [0, 360)."""
    return _wrap(math.degrees(math.atan2(float(b[0]) - float(a[0]), -(float(b[1]) - float(a[1])))))


def convex_hull(P) -> np.ndarray:
    """The convex hull of points, counter-clockwise in (u, v) without its last point repeated (Andrew's monotone
    chain); one or two points (or all on one line) are returned as their ends."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(P, float).reshape(-1, 2)})
    if len(pts) <= 2:
        return np.asarray(pts, float).reshape(-1, 2)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], float).reshape(-1, 2)


def hull_dist(hull: np.ndarray, p) -> float:
    """A point's distance to a convex hull (``convex_hull``), 0 inside it or on its edge."""
    p = np.asarray(p, float).reshape(2)
    if len(hull) >= 3:
        edges = np.roll(hull, -1, axis=0) - hull
        side = edges[:, 0] * (p[1] - hull[:, 1]) - edges[:, 1] * (p[0] - hull[:, 0])
        if np.all(side >= 0) or np.all(side <= 0):
            return 0.0
        return float(seg_dist(p[None], np.vstack([hull, hull[:1]]))[0])
    return float(seg_dist(p[None], hull)[0])


def _wrap(h: float) -> float:
    v = float(h) % 360.0
    return 0.0 if v >= 360.0 else v


TURN_YAWS = np.arange(0.0, 360.0, TURN_STEP_DEG)
_RING_ANGLES = np.radians(np.arange(RING_POINTS) * 360.0 / RING_POINTS)
_RING_U = np.c_[np.cos(_RING_ANGLES), np.sin(_RING_ANGLES)]
# ``_ring_stack`` reads a ring's bearings at ``_RING_ANGLES`` as that ring's headings over a turn at ``TURN_YAWS``:
# the two must be the same angles (the lead's review of repair (c), 18 Dec)
assert len(TURN_YAWS) == RING_POINTS and np.array_equal(np.degrees(_RING_ANGLES).round(9), TURN_YAWS)


def _lift_blend(ha: float, hb: float, t: float, Ha, Hb, yaw: float) -> float:
    """(1 - t) A + t B of two headings A, B of one place that both turn once round with the robot (their values ``ha``,
    ``hb`` at the robot's ``yaw``, ``Ha``, ``Hb`` at ``TURN_YAWS``): the difference B - A lifted continuously over the
    turn (its mean within half a turn of none), so the blend turns once round one way as both do, never jumping a turn
    where the difference passes half a turn (W1b, R3)."""
    if t <= 0.0:
        return ha
    if t >= 1.0:
        return hb
    D = np.degrees(np.unwrap(np.radians([_signed(b - a) for a, b in zip(Ha, Hb)])))
    D -= 360.0 * np.round(float(np.mean(D)) / 360.0)
    Dq = float(np.interp(float(yaw) % 360.0, np.r_[TURN_YAWS, 360.0], np.r_[D, D[0]]))
    d = _signed(hb - ha)
    d += 360.0 * round((Dq - d) / 360.0)
    return ha + t * d


def _signed(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def _dedup(P) -> np.ndarray:
    """A polyline without its repeated points."""
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) < 2:
        return P
    return P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-9]]


def _at(Q: np.ndarray, s) -> np.ndarray:
    """The points at arc lengths ``s`` along the polyline Q (clipped to its ends)."""
    s = np.asarray(s, float).reshape(-1)
    q = arc(Q)
    if len(Q) < 2 or q[-1] <= 0:
        return np.repeat(np.asarray(Q, float).reshape(-1, 2)[:1], len(s), axis=0)
    s = np.clip(s, 0.0, q[-1])
    return np.c_[np.interp(s, q, Q[:, 0]), np.interp(s, q, Q[:, 1])]


def _world_angle(v) -> float:
    """A world direction as an angle that turns as a map heading turns: minus its angle counter-clockwise from +x."""
    return _wrap(-math.degrees(math.atan2(float(v[1]), float(v[0]))))


def _load(doc: Union[str, Path, Mapping, None]):
    if doc is None:
        return None
    return json.loads(Path(doc).read_text()) if not isinstance(doc, Mapping) else dict(doc)


def footprints_of(labels) -> List[np.ndarray]:
    """The footprints (world polygons of three points or more) of a level's labels: its labels.json (path or dict),
    or a list of footprints."""
    if labels is None:
        return []
    if isinstance(labels, (str, Path)) or isinstance(labels, Mapping):
        doc = _load(labels)
        rows = [label.get("footprint") for label in doc.get("labels") or []]
    else:
        rows = list(labels)
    out = []
    for fp in rows:
        P = _dedup(np.asarray(fp if fp is not None else [], float).reshape(-1, 2))
        if len(P) >= 2 and np.hypot(*(P[0] - P[-1])) <= 1e-9:
            P = P[:-1]
        if len(P) >= 3:
            out.append(P)
    return out


def _ring(P) -> np.ndarray:
    """A polygon's ring without its closing point repeated (and without repeated points)."""
    P = _dedup(np.asarray(P if P is not None else [], float).reshape(-1, 2))
    if len(P) >= 2 and np.hypot(*(P[0] - P[-1])) <= 1e-9:
        P = P[:-1]
    return P


def _rings(v) -> List[np.ndarray]:
    """One ring ([[x, y], ...]) or several ([[[x, y], ...], ...]) as a list of rings of three points or more."""
    if v is None or not len(v):
        return []
    depth = 0
    x = v
    while isinstance(x, (list, tuple)) and x:
        x, depth = x[0], depth + 1
    out = [_ring(v)] if depth == 2 else [_ring(r) for r in v]
    return [r for r in out if len(r) >= 3]


def marks_of(source, map_size_px: Optional[Sequence[float]] = None) -> List[dict]:
    """A level's drawn marks, the one reader of them (so that another source of marks replaces this function alone):
    each ``{"ids": the landmark ids it is drawn for, "kind", "outline": its ring in map pixels, "pieces": the indices
    of the footprint pieces it is drawn for (None: not said)}``. ``source``: the level's ``truth/<L>/marks.json``
    (W3's ``mapnav.mapladder_marks/1``: ``{"marks": [{"landmark" (or "id", "ids"), "kind", "item_kind",
    "outline_px": rings, "pieces": indices into the landmark's ``footprint_world``}]}``, pixels of the picture after
    the page's rotation; a place marker, ``item_kind`` in ``PIN_KINDS``, is a pin beside a mark and no mark), or,
    without one, the level's georef record (``drawn_items`` of a kind in ``MARK_KINDS`` and their
    ``page_polygon_px``, in the master page's pixels, scaled to the reader's by its ``page_sizes``); a path, a dict, a
    list already read, or None (no marks)."""
    if source is None:
        return []
    if isinstance(source, list):
        return [dict(m, ids=tuple(m["ids"]), outline=np.asarray(m["outline"], float),
                     pieces=None if m.get("pieces") is None else tuple(int(i) for i in m["pieces"]))
                for m in source]
    doc = _load(source)
    out = []
    if "marks" in doc:
        for n, m in enumerate(doc["marks"]):
            if m.get("item_kind") in PIN_KINDS:
                continue
            ids = m.get("ids") or [m.get("landmark", m.get("id"))]
            pieces = m.get("pieces")
            for r in _rings(m.get("outline_px")):
                out.append({"ids": tuple(str(i) for i in ids if i is not None), "kind": str(m.get("kind")),
                            "outline": r, "pieces": None if pieces is None else tuple(int(i) for i in pieces),
                            "mark": n})
        return out
    k = 1.0
    sizes = doc.get("page_sizes") or {}
    if sizes.get("master_px") and sizes.get("reader_px"):
        k = float(sizes["reader_px"][0]) / float(sizes["master_px"][0])
    elif map_size_px is not None and (doc.get("master") or {}).get("map_size_px"):
        k = float(map_size_px[0]) / float(doc["master"]["map_size_px"][0])
    for it in doc.get("drawn_items") or []:
        if it.get("kind") not in MARK_KINDS:
            continue
        src = it.get("source")
        ids = tuple(str(i) for i in (src if isinstance(src, list) else [src]) if isinstance(i, str))
        if not ids:
            continue
        kind = "area word" if str(it.get("note") or "").startswith("area word") else str(it["kind"])
        for r in _rings(it.get("page_polygon_px")):
            out.append({"ids": ids, "kind": kind, "outline": r * k, "pieces": None})
    return out


def body_of(source, map_size_px: Sequence[float]):
    """The map's body (a shapely polygon in map pixels, after the page's rotation), the part of the picture a mark is
    cut to (W3's marks file: "cut to the map body"): the level's georef record's ``body_quad_px_master`` (else its
    ``body_box_px_master``), scaled from the master page's pixels to the reader's by its ``page_sizes``; None without
    one (nothing is cut). ``source``: a georef path or dict, a polygon's points, or None."""
    from shapely.geometry import Polygon, box
    if source is None:
        return None
    if isinstance(source, (list, tuple, np.ndarray)):
        return Polygon(np.asarray(source, float)).buffer(0)
    doc = _load(source)
    sizes = doc.get("page_sizes") or {}
    if not (sizes.get("master_px") and sizes.get("reader_px")):
        return None
    k = float(sizes["reader_px"][0]) / float(sizes["master_px"][0])
    if doc.get("body_quad_px_master"):
        return Polygon(np.asarray(doc["body_quad_px_master"], float) * k).buffer(0)
    b = doc.get("body_box_px_master")
    return None if not b else box(*(float(v) * k for v in b))


def pieces_of(labels=None, landmarks=None) -> Dict[str, List[np.ndarray]]:
    """Each labelled thing's footprint pieces (world rings), by its landmark id: the area's landmarks
    (``truth/area.json``: ``footprint_world``, one ring per piece) where it names them, else the level's label
    (``labels.json``: its ``target`` and ``footprint``)."""
    out: Dict[str, List[np.ndarray]] = {}
    spec = _load(landmarks) if isinstance(landmarks, (str, Path, Mapping)) else None
    for lm in (spec or {}).get("landmarks") or []:
        rings = _rings(lm.get("footprint_world"))
        if rings:
            out[str(lm["id"])] = rings
    if isinstance(labels, (str, Path, Mapping)):
        for label in _load(labels).get("labels") or []:
            t = label.get("target")
            rings = _rings(label.get("footprint"))
            if t is not None and str(t) not in out and rings:
                out[str(t)] = rings
    return out


def _groups(pieces: Sequence[np.ndarray], members: bool = False):
    """A landmark's pieces grouped as W2's goal zone groups them (``episode_draw.zone_shape``, rule one_area): pieces
    closer than ``ZONE_GROUP_GAP_M`` (outline to outline) are one group, by single linkage; a group of one piece is the
    piece, of several the convex hull of their points; groups in the order of their first piece (``members``: also
    the indices of each group's pieces)."""
    from shapely.geometry import Polygon
    polys = [Polygon(p).buffer(0) for p in pieces]
    group = list(range(len(polys)))

    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    for a in range(len(polys)):
        for b in range(a + 1, len(polys)):
            if polys[a].distance(polys[b]) < ZONE_GROUP_GAP_M:
                group[root(b)] = root(a)
    out, seen, who = [], [], []
    for k in range(len(polys)):
        r = root(k)
        if r in seen:
            continue
        seen.append(r)
        idx = [j for j in range(len(polys)) if root(j) == r]
        mine = [np.asarray(pieces[j], float) for j in idx]
        out.append(mine[0] if len(mine) == 1 else convex_hull(np.vstack(mine)))
        who.append(idx)
    return (out, who) if members else out


def _ray_hits(ring, origin, directions, reach: float) -> np.ndarray:
    """For each direction, the farthest point where the ray from ``origin`` meets the closed ring (nan when none)."""
    A = np.asarray(ring, float)
    B = np.roll(A, -1, axis=0)
    E = B - A                                                    # edges
    o = np.asarray(origin, float)
    D = np.asarray(directions, float)
    D = D / np.maximum(np.hypot(*D.T), 1e-12)[:, None]
    # o + t d = a + s e:  [d, -e] [t, s]^T = a - o
    den = D[:, None, 0] * (-E[None, :, 1]) - D[:, None, 1] * (-E[None, :, 0])
    AO = A - o
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (AO[None, :, 0] * (-E[None, :, 1]) - AO[None, :, 1] * (-E[None, :, 0])) / den
        sp = (D[:, None, 0] * AO[None, :, 1] - D[:, None, 1] * AO[None, :, 0]) / den
    hit = np.isfinite(t) & (t >= 0.0) & (t <= reach) & (sp >= -1e-9) & (sp <= 1.0 + 1e-9)
    tt = np.where(hit, t, -np.inf).max(axis=1)
    out = o + D * np.where(np.isfinite(tt), tt, np.nan)[:, None]
    return out


class _Way:
    """A drawn line as the sheet reads it: its chain (world), samples along it, the arc fraction of the chain's image
    at each, and the drawn line."""

    def __init__(self, drawing: "LevelDrawing", e: str, h: float):
        self.id = e
        self.u, self.v = drawing.ends[e]
        self.chain = _dedup(drawing.chains[e][1])
        self.L = float(arc(self.chain)[-1]) if len(self.chain) > 1 else 0.0
        n = max(2, int(math.ceil(self.L / h)) + 1)
        self.s = np.linspace(0.0, self.L, n)
        self.P = _at(self.chain, self.s)
        image = drawing.to_map(self.P)
        a = arc(image)
        self.f = a / a[-1] if a[-1] > 1e-9 else np.linspace(0.0, 1.0, n)
        self.line = _dedup(drawing.lines[e])
        self.Ld = float(arc(self.line)[-1]) if len(self.line) > 1 else 0.0
        self.C = _at(self.line, self.f * self.Ld) - image

    def drawn(self, s) -> np.ndarray:
        """The drawn line's point(s) at the chain's arc length(s) ``s``."""
        f = np.interp(np.clip(np.asarray(s, float).reshape(-1), 0.0, self.L), self.s, self.f)
        return _at(self.line, f * self.Ld)


class LevelDrawing:
    """A level's drawing on G* (module text): ``warp`` a ``warp_model.Warp`` (``load_eval_warp``), ``drawn`` the level's
    drawn graph and ``gstar`` the area's G* (dicts, as their files hold them); ``labels`` the level's labels.json (path
    or dict) or its footprints; ``marks`` its drawn marks (``marks_of``: its marks.json or, until then, its georef
    record); ``landmarks`` the area's landmarks (``truth/area.json``: each one's footprint pieces); ``tau_px``
    defaults to ``TAU_FRAC`` of the map's long edge, ``r0_m`` to ``R0_DEFAULT_M``."""

    def __init__(self, warp, drawn: Mapping, gstar: Mapping, tau_px: Optional[float] = None, labels=None,
                 r0_m: Optional[float] = None, marks=None, landmarks=None, body=None):
        self.warp = warp
        W, H = (float(v) for v in warp.map_size_px)
        self.size = (W, H)
        self.map_size_px = list(warp.map_size_px)
        self.type_name = "drawing"
        self.tau = TAU_FRAC * max(W, H) if tau_px is None else float(tau_px)
        self.r0 = R0_DEFAULT_M if r0_m is None else float(r0_m)
        if not self.r0 > 0:
            raise ValueError(f"r0_m must be positive, not {r0_m!r}")
        self.gpos = {str(n["id"]): np.asarray((float(n["x"]), float(n["y"]))) for n in gstar["nodes"]}
        self.gedges = {str(e["id"]): e for e in gstar["edges"]}
        self.members: Dict[str, List[str]] = {}
        self.uv: Dict[str, np.ndarray] = {}
        for n in drawn["nodes"]:
            self.members[n["id"]] = [n["gstar_node"], *[m for m in (n.get("branch_set") or []) if m != n["gstar_node"]]]
            self.uv[n["id"]] = np.asarray(n["uv"], float)
        self.lines: Dict[str, np.ndarray] = {}
        self.ends: Dict[str, Tuple[str, str]] = {}
        self.chains: Dict[str, Tuple[str, np.ndarray, str]] = {}
        drawn_edges: List[str] = []
        for e in drawn["edges"]:
            self.lines[e["id"]] = np.asarray(e["polyline_px"], float).reshape(-1, 2)
            self.ends[e["id"]] = (e["u"], e["v"])
            self.chains[e["id"]] = self._chain(e)
            drawn_edges += [str(g) for g in e["gstar_edges"]]
        self.ids = sorted(self.lines)
        self.at_node: Dict[str, List[str]] = {n: [] for n in self.uv}
        for e in self.ids:
            u, v = self.ends[e]
            self.at_node[u].append(e)
            self.at_node[v].append(e)
        self.chain_images = {e: self.to_map(self.chains[e][1]) for e in self.ids}
        self.way_off = {e: self._off(self.lines[e], self.chain_images[e]) for e in self.ids}
        self.faithful = {e: self.way_off[e] <= self.tau for e in self.ids}
        self.merged = sorted(n for n in self.uv if len(self.members[n]) > 1)
        self.complete = sorted(drawn_edges) == sorted(self.gedges)
        self.footprints = footprints_of(labels)
        self.marks = marks_of(marks, self.size)
        self.body = body_of(body, self.size)          # the map's body (px): a mark is cut to it
        self.pieces = pieces_of(labels, landmarks)
        spec = _load(landmarks) if isinstance(landmarks, (str, Path, Mapping)) else None
        self.landmark_spec = {str(lm["id"]): lm for lm in (spec or {}).get("landmarks") or []}
        self.pairs = self._pair_marks()             # (landmark id, footprint ring (world), mark ring (px), kind)
        self.mark_off = [self._off(m, self.to_map(f), closed=True) for _, f, m, _ in self.pairs]
        self.ways_plain = (self.complete and not self.merged
                           and max(self.way_off.values(), default=0.0) <= PLAIN_PX)
        self.plain = self.ways_plain                # every mark is a label: where it is drawn does not matter
        self.warp_pose = world_to_map_from_eval_warp(warp)     # the warp's pose (O75): the plain drawing's own
        self._sheet: Optional[dict] = None
        self._here: Optional[dict] = None             # the last point's place and pairs (``pose``)

    @property
    def built_with(self) -> dict:
        """What the drawing was built with, for a checker to print and a test to assert (read-only; it changes no told
        place): the footprints its labels hold, the marks, the area's landmarks, whether the map's body was given, r0,
        the footprints paired with a mark, whether it is plain, and what its marks are (``marks_are``: "labels", track
        A: they name things and pin nothing, so a drawing built bare, ``LevelDrawing(warp, drawn, gstar)``, tells the
        same place and heading as the one the robot is told by, ``oracle_rows.level_drawing``; only the checks that
        read the marks differ)."""
        return {"labels": len(self.footprints), "marks": len(self.marks), "landmarks": len(self.landmark_spec),
                "body": self.body is not None, "r0_m": float(self.r0), "pairs": len(self.pairs),
                "ways_plain": bool(self.ways_plain), "plain": bool(self.plain), "marks_are": "labels",
                "softening": SOFTENING}

    @classmethod
    def from_files(cls, warp: Union[str, Path, Mapping], drawn: Union[str, Path, Mapping],
                   gstar: Union[str, Path, Mapping], tau_px: Optional[float] = None, labels=None,
                   r0_m: Optional[float] = None, marks=None, landmarks=None, body=None) -> "LevelDrawing":
        """A level's drawing from its files (paths or parsed dicts; ``body``: the level's georef record)."""
        return cls(load_eval_warp(warp), _load(drawn), _load(gstar), tau_px, labels, r0_m, marks, landmarks, body)

    @staticmethod
    def _off(a, b, closed: bool = False) -> float:
        """How far two lines (or, ``closed``, two rings) lie apart at most (px): the larger of each one's farthest
        sample (every map pixel) from the other."""
        a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
        if len(a) < 1 or len(b) < 1:
            return 0.0
        if closed:
            a, b = np.vstack([a, a[:1]]), np.vstack([b, b[:1]])
        return float(max(seg_dist(samples(a, STEP_PX), b).max(), seg_dist(samples(b, STEP_PX), a).max()))

    def _pair_marks(self) -> List[Tuple[str, np.ndarray, np.ndarray, str]]:
        """Each drawn mark with the footprint it is drawn for (landmark id, footprint ring (world), mark ring (px),
        kind). A mark that names its pieces (W3's marks file) is drawn for them: a mark of one ring for its piece, or
        the hull of its pieces (as W2's goal zone joins a group); a mark of several rings has each ring paired with a
        piece of its landmark. Otherwise a landmark drawn piece by piece (as many marks as pieces) pairs mark and piece,
        and one drawn otherwise has its pieces grouped as W2's goal zone groups them (closer than
        ``ZONE_GROUP_GAP_M``: one group, the hull of its pieces), each mark paired with a group. A pairing is the one
        nearest on the map overall (each footprint's image against each ring). A footprint reaching past the map's
        body is cut to it, as its mark is (``body``). The pairs are read by the checks only: no mark pins the told
        place. A word that names an area (``LABEL_KINDS``, the marks file's kind "area word": W3's "word only" form, its
        outline the word's box) is paired with no footprint (it stays the area's mark for a goal, ``told_check``)."""
        from shapely.geometry import MultiPoint
        out = []
        for lid, pieces in sorted(self.pieces.items()):
            rings = [m for m in self.marks if lid in m["ids"] and m["kind"] not in LABEL_KINDS]
            if not rings:
                continue
            if all(m.get("pieces") and all(0 <= i < len(pieces) for i in m["pieces"]) for m in rings):
                for k in sorted({m.get("mark", id(m)) for m in rings}):
                    mine = [m for m in rings if m.get("mark", id(m)) == k]
                    idx = sorted(set(mine[0]["pieces"]))
                    if len(mine) == 1:
                        foot = (pieces[idx[0]] if len(idx) == 1 else
                                np.asarray(MultiPoint(np.vstack([pieces[i] for i in idx])).convex_hull.exterior.coords,
                                           float)[:-1])
                        out.append((lid, self._cut(foot), mine[0]["outline"], mine[0]["kind"]))
                        continue
                    feet = [pieces[i] for i in (idx if len(idx) >= len(mine) else range(len(pieces)))]
                    for i, j in self._nearest(mine, feet):
                        out.append((lid, self._cut(feet[j]), mine[i]["outline"], mine[i]["kind"]))
                continue
            feet = pieces if len(rings) == len(pieces) else _groups(pieces)
            for i, j in self._nearest(rings, feet):
                out.append((lid, self._cut(feet[j]), rings[i]["outline"], rings[i]["kind"]))
        return out

    def _nearest(self, rings: Sequence[Mapping], feet: Sequence[np.ndarray]) -> List[Tuple[int, int]]:
        """The pairing of marks' rings with footprints nearest on the map overall: (ring index, footprint index)."""
        from scipy.optimize import linear_sum_assignment
        from shapely.geometry import Polygon
        mk = [Polygon(m["outline"]).buffer(0) for m in rings]
        im = [Polygon(self.to_map(f)).buffer(0) for f in feet]
        cost = np.array([[a.distance(b) + 0.01 * a.centroid.distance(b.centroid) for b in im] for a in mk])
        return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(cost))]

    def _cut(self, foot: np.ndarray) -> np.ndarray:
        """A footprint (world ring) cut to the map's body: where its image reaches past the body, the world ring of the
        largest piece of its image inside the body (its outline read back through the warp every map pixel)."""
        from shapely.geometry import Polygon
        if self.body is None:
            return foot
        im = Polygon(self.to_map(foot)).buffer(0)
        if im.is_empty or im.within(self.body.buffer(1e-6)):
            return foot
        cut = im.intersection(self.body)
        if cut.is_empty:
            return foot
        if cut.geom_type != "Polygon":
            cut = max(getattr(cut, "geoms", [cut]), key=lambda g: g.area)
            if cut.geom_type != "Polygon" or cut.area <= 0:
                return foot
        ring = samples(np.asarray(cut.exterior.coords, float), STEP_PX)[:-1]
        W, H = self.size
        back = np.array([self.warp.frac_to_world(float(u) / W, float(v) / H) for u, v in ring], float)
        return back

    def _walk(self, ids: Sequence[str], cur: str) -> Tuple[List[str], np.ndarray, int]:
        """(the G* nodes, the world line, the gaps) of a chain of G* edges walked from node ``cur``."""
        nodes, pts, gaps = [cur], [], 0
        for gid in ids:
            g = self.gedges[gid]
            pl = np.asarray(g["polyline"], float)
            if g["u"] == cur:
                nxt = g["v"]
            elif g["v"] == cur:
                pl, nxt = pl[::-1], g["u"]
            else:                                   # a gap in the chain: oriented by the nearer end
                gaps += 1
                here = np.asarray(pts[-1]) if pts else self.gpos[cur]
                if np.hypot(*(pl[-1] - here)) < np.hypot(*(pl[0] - here)):
                    pl, nxt = pl[::-1], g["u"]
                else:
                    nxt = g["v"]
            pts.extend(pl.tolist() if not pts else pl[1:].tolist())
            cur = nxt
            nodes.append(cur)
        return nodes, np.asarray(pts, float), gaps

    def _chain(self, e: Mapping) -> Tuple[str, np.ndarray, str]:
        """(u's port, the chain's world line from it, v's port) of a drawn line: its G* chain walked from the end that
        joins it best (no gap), in the direction that leaves from a member of u and ends at a member of v."""
        ids = [str(g) for g in e["gstar_edges"]]
        mu, mv = set(self.members[e["u"]]), set(self.members[e["v"]])
        first, last = self.gedges[ids[0]], self.gedges[ids[-1]]
        options = []
        for chain, starts in ((ids, (first["u"], first["v"])), (ids[::-1], (last["u"], last["v"]))):
            for s in starts:
                nodes, line, gaps = self._walk(chain, s)
                options.append((gaps, nodes[0] not in mu, nodes[-1] not in mv,
                                float(np.hypot(*(self.gpos[nodes[0]] - self.gpos[self.members[e["u"]][0]]))),
                                nodes, line))
        gaps, _, _, _, nodes, line = min(options, key=lambda o: o[:4])
        start = nodes[0] if nodes[0] in mu else min(mu, key=lambda m: (float(np.hypot(*(self.gpos[m] - line[0]))), m))
        end = nodes[-1] if nodes[-1] in mv else min(mv, key=lambda m: (float(np.hypot(*(self.gpos[m] - line[-1]))),
                                                                       m))
        return start, line, end

    def to_map(self, pts_world) -> np.ndarray:
        """World points through the level's warp, in map pixels (as the Plan reading carries them)."""
        return np.asarray(self.warp.world_to_frac(np.asarray(pts_world, float).reshape(-1, 2)),
                          float).reshape(-1, 2) * np.asarray(self.size)

    def summary(self) -> dict:
        """What a record keeps of the drawing: its tau, whether it is plain (and why not), its r0 and, on a drawing that
        is not plain, the sheet's samples."""
        out = {"tau_px": round(self.tau, 3), "plain": bool(self.plain), "lines": len(self.ids),
               "complete": bool(self.complete), "merged_nodes": list(self.merged),
               "not_faithful": [e for e in self.ids if not self.faithful[e]], "r0_m": self.r0,
               "footprints": len(self.footprints), "plain_px": PLAIN_PX,
               "ways_off": sum(1 for v in self.way_off.values() if v > PLAIN_PX), "marks": len(self.pairs),
               "marks_off": sum(1 for v in self.mark_off if v > PLAIN_PX)}
        if not self.plain:
            out["sheet_samples"] = int(len(self.sheet()["X"]))
            out["sheet_close"] = int(self.sheet()["close"])
        return out

    # --- the sheet --------------------------------------------------------------------------------------------------
    def sheet(self) -> dict:
        """The sheet's samples (built once): world points ``X``, their corrections ``C`` (px), weights ``w`` (m), the
        ways, every chain's segments, and the hubs of several G* nodes with their exits."""
        if self._sheet is not None:
            return self._sheet
        h = self.r0 / SAMPLES_PER_R0
        ways = {e: _Way(self, e, h) for e in self.ids}
        X, C, w, own = [], [], [], []
        for e, way in ways.items():
            X.append(way.P)
            C.append(way.C)
            w.append(np.full(len(way.P), h))
            own += [e] * len(way.P)
            way.pin_s = way.s
        for n in self.merged:                   # a hub drawn as one point: inside the rim its lines start on
            X_n, C_n = self.hub_pins(n)
            X.append(X_n)
            C.append(C_n)
            w.append(np.full(len(X_n), h))
            own += [f"hub:{n}"] * len(X_n)
        segs, owner, offset = [], [], []
        order = [e for e in self.ids if len(ways[e].chain) > 1]
        for k, e in enumerate(order):
            ch = ways[e].chain
            segs.append(np.c_[ch[:-1], ch[1:]])
            owner.append(np.full(len(ch) - 1, k))
            offset.append(arc(ch)[:-1])
        hubs = {}
        for n in self.merged:
            exits = []
            for e in sorted(set(self.at_node[n])):
                if ways[e].u == n:
                    exits.append((e, +1))
                if ways[e].v == n:
                    exits.append((e, -1))
            hubs[n] = (convex_hull([self.gpos[m] for m in self.members[n]]), exits)
        Xa = np.vstack(X) if X else np.zeros((0, 2))
        self._sheet = {"h": h, "ways": ways, "order": order, "X": Xa, "C": np.vstack(C) if C else np.zeros((0, 2)),
                       "w": np.concatenate(w) if w else np.zeros(0), "e2": np.full(len(Xa), h * h),
                       "own": np.asarray(own, dtype=object), "close": 0,
                       "segs": np.vstack(segs) if segs else np.zeros((0, 4)),
                       "seg_way": np.concatenate(owner) if owner else np.zeros(0, int),
                       "seg_off": np.concatenate(offset) if offset else np.zeros(0), "hubs": hubs}
        self._close()
        return self._sheet

    def _gap(self, P, owner: str, s=None) -> np.ndarray:
        """How far each world point lies from the nearest drawn thing other than ``owner`` (a way's id or
        ``hub:<node>``): another way's chain, another hub's sample or, for points of the way ``owner`` at its chain's
        arc lengths ``s``, its own chain more than 2 ``CLOSE_GAP_H`` h along it (m)."""
        sh = self._sheet
        P = np.asarray(P, float).reshape(-1, 2)
        g = np.full(len(P), np.inf)
        if len(sh["segs"]):
            mine = np.asarray([sh["order"][int(k)] == owner for k in sh["seg_way"]], bool)
            A, B = sh["segs"][:, :2], sh["segs"][:, 2:]
            AB = B - A
            n2 = (AB ** 2).sum(1)
            L2 = np.where(n2 > 0, n2, 1.0)
            far = 2.0 * CLOSE_GAP_H * sh["h"]
            sv = None if s is None else np.asarray(s, float).reshape(-1)
            for c in range(0, len(P), 256):
                p = P[c:c + 256]
                t = np.clip((((p[:, None, :] - A[None]) * AB[None]).sum(-1)) / L2[None], 0.0, 1.0)
                q = A[None] + t[..., None] * AB[None]
                D = np.hypot(*(p[:, None, :] - q).transpose(2, 0, 1))
                if mine.any():
                    if sv is None:
                        D[:, mine] = np.inf
                    else:
                        sq = sh["seg_off"][None, :] + t * np.sqrt(n2)[None, :]
                        D[:, mine] = np.where(np.abs(sq[:, mine] - sv[c:c + 256, None]) > far, D[:, mine], np.inf)
                g[c:c + 256] = D.min(1)
        hub = np.asarray([str(o).startswith("hub:") and o != owner for o in sh["own"]], bool)
        if hub.any():
            H = sh["X"][hub]
            for c in range(0, len(P), 256):
                p = P[c:c + 256]
                g[c:c + 256] = np.minimum(g[c:c + 256], np.hypot(*(p[:, None, :] - H[None]).transpose(2, 0, 1)).min(1))
        return g

    def _close(self) -> None:
        """Where two drawn things run close (``SOFTENING``): the samples within ``CLOSE_GAP_H`` h of another thing's
        sample that the sheet at h tells more than ``CLOSE_OFF_PX`` off their drawn place, each with its nearest such
        sample on the other thing, mark their stretches (the runs of samples within 3 h of another thing round them);
        each stretch is sampled again at a third of its gap, softened by as much (never below ``SOFT_MIN_M``), its
        weights the metres of line each sample stands for, as the way's other samples' are. A hub's sample keeps its
        place and takes the softening. Nothing else changes."""
        sh = self._sheet
        X, C, own, h = sh["X"], sh["C"], sh["own"], sh["h"]
        if len(X) < 2:
            return
        reach = CLOSE_GAP_H * h
        sa = np.full(len(X), np.nan)                    # each way sample's arc length on its chain
        k = 0
        for way in sh["ways"].values():
            sa[k:k + len(way.P)] = way.s
            k += len(way.P)
        near = np.full(len(X), -1)
        gap = np.full(len(X), np.inf)
        for c in range(0, len(X), 512):
            D = np.hypot(*(X[c:c + 512, None, :] - X[None]).transpose(2, 0, 1))
            same = own[c:c + 512, None] == own[None, :]
            along = np.abs(sa[c:c + 512, None] - sa[None, :])
            D[same & ~(along > 2.0 * reach)] = np.inf     # its own thing, but for its own way far along it
            near[c:c + 512] = np.argmin(D, axis=1)
            gap[c:c + 512] = D[np.arange(len(D)), near[c:c + 512]]
        close = gap < reach
        if not close.any():
            return
        cand = np.flatnonzero(close)
        T = self._told_sheet(X[cand])
        off = np.zeros(len(X))
        for k, i in zip(cand, range(len(cand))):
            o = str(own[k])
            if o.startswith("hub:"):
                off[k] = float(np.hypot(*(T[i] - self.to_map(X[k:k + 1])[0] - C[k])))
            else:
                line = sh["ways"][o].line
                off[k] = float(seg_dist(T[i:i + 1], line)[0]) if len(line) > 1 else 0.0
        hit = close & (off > CLOSE_OFF_PX)
        if not hit.any():
            return
        hit[near[np.flatnonzero(hit)]] = True
        hit &= close
        Xn, Cn, wn, en, on = [], [], [], [], []
        start = 0
        added = 0
        for e, way in sh["ways"].items():
            n = len(way.P)
            idx = np.arange(start, start + n)
            start += n
            runs, k = [], 0
            while k < n:
                if close[idx[k]]:
                    j = k
                    while j + 1 < n and close[idx[j + 1]]:
                        j += 1
                    if hit[idx[k:j + 1]].any():
                        runs.append((k, j))
                    k = j + 1
                else:
                    k += 1
            if not runs or way.L <= 0:
                Xn.append(way.P), Cn.append(way.C), wn.append(np.full(n, h)), en.append(np.full(n, h * h))
                on += [e] * n
                continue
            step0 = float(way.s[1] - way.s[0]) if n > 1 else way.L
            S, Wt, E2, k0 = [], [], [], 0
            for a, b in runs:
                S += list(way.s[k0:a]); Wt += [h] * (a - k0); E2 += [h * h] * (a - k0)
                sa, sb = float(way.s[a]), float(way.s[b])
                ss, cur = [sa], sa
                while cur < sb - 1e-12 and len(ss) < 100000:
                    hl = float(np.clip(self._gap(_at(way.chain, [cur]), e, [cur])[0] / 3.0, SOFT_MIN_M, h))
                    cur = min(cur + min(hl, step0), sb)
                    ss.append(cur)
                ss = np.asarray(ss)
                hl = np.clip(self._gap(_at(way.chain, ss), e, ss) / 3.0, SOFT_MIN_M, h)
                gaps = np.diff(ss)
                dl = 0.5 * (np.r_[gaps[:1], gaps] + np.r_[gaps, gaps[-1:]]) if len(ss) > 1 else np.array([step0])
                S += list(ss); Wt += list(dl * h / step0); E2 += list(hl ** 2)
                added += len(ss) - (b - a + 1)
                k0 = b + 1
            S += list(way.s[k0:]); Wt += [h] * (n - k0); E2 += [h * h] * (n - k0)
            S = np.asarray(S)
            P = _at(way.chain, S)
            Xn.append(P)
            Cn.append(way.drawn(S) - self.to_map(P))
            wn.append(np.asarray(Wt)), en.append(np.asarray(E2))
            on += [e] * len(S)
            way.pin_s = S
        hubs = np.flatnonzero(np.asarray([str(o).startswith("hub:") for o in own], bool))
        if len(hubs):
            Xn.append(X[hubs]), Cn.append(C[hubs]), wn.append(sh["w"][hubs])
            eh = np.full(len(hubs), h * h)
            for m, k in enumerate(hubs):
                if hit[k]:
                    eh[m] = float(np.clip(gap[k] / 3.0, SOFT_MIN_M, h)) ** 2
            en.append(eh)
            on += [str(own[k]) for k in hubs]
        sh.update(X=np.vstack(Xn), C=np.vstack(Cn), w=np.concatenate(wn), e2=np.concatenate(en),
                  own=np.asarray(on, dtype=object), close=int(added + hit.sum()))

    def rim(self, n: str) -> float:
        """How far from a drawn node its lines start (px): the circle a hub drawn as one point has them start on."""
        ends = [self.lines[e][0] if self.ends[e][0] == n else self.lines[e][-1] for e in self.at_node[n]]
        return max([float(np.hypot(*(p - self.uv[n]))) for p in ends] or [0.0])

    def hub_pins(self, n: str) -> Tuple[np.ndarray, np.ndarray]:
        """The sheet's points (world) and corrections (px) of a hub drawn as one point: its centre (the mean of its G*
        nodes) at the drawn point, and each of its G* nodes no line leaves from where the warp's image of the hub, shrunk
        about the centre to fit the rim its lines start on (never grown), puts it; the nodes lines leave from are their
        lines' (the line's first sample)."""
        P = np.asarray([self.gpos[m] for m in self.members[n]], float)
        c = P.mean(axis=0)
        Q = self.to_map(P) - self.to_map(c[None])[0]
        span = float(np.hypot(*Q.T).max()) if len(Q) else 0.0
        s = min(1.0, self.rim(n) / span) if span > 0 else 0.0
        ports = {self.chains[e][0] for e in self.at_node[n] if self.ends[e][0] == n} | \
                {self.chains[e][2] for e in self.at_node[n] if self.ends[e][1] == n}
        keep = [i for i, m in enumerate(self.members[n]) if m not in ports]
        X = np.vstack([c[None], P[keep]])
        T = np.vstack([self.uv[n][None], self.uv[n] + s * Q[keep]])
        return X, T - self.to_map(X)

    def told_px(self, pts_world) -> np.ndarray:
        """World points where the drawing draws them, in map pixels: the warp's on a plain drawing, the sheet's
        otherwise (module text); never clipped to the frame."""
        P = np.asarray(pts_world, float).reshape(-1, 2)
        if self.plain:
            return self.to_map(P)
        return self._told_sheet(P)

    def _told_sheet(self, P) -> np.ndarray:
        """The sheet: the warp plus the mean of the corrections known on the drawn ways and at the hubs drawn as one
        point, map px."""
        P = np.asarray(P, float).reshape(-1, 2)
        out = self.to_map(P)
        sh = self.sheet()
        if not len(sh["X"]):
            return out
        for c in range(0, len(P), 256):
            p = P[c:c + 256]
            D2 = ((p[:, None, :] - sh["X"][None]) ** 2).sum(-1) + sh["e2"][None]
            Wt = sh["w"][None] / D2 ** (SHEET_POWER / 2)
            out[c:c + 256] += (Wt @ sh["C"]) / Wt.sum(1)[:, None]
        return out

    # --- the level's frame for places (Warp-like) -------------------------------------------------------------------
    def world_to_frac(self, pts_world) -> np.ndarray:
        """World points as map fractions where the drawing draws them (the warp's on a plain drawing)."""
        P = np.asarray(pts_world, float).reshape(-1, 2)
        if self.plain:
            return np.asarray(self.warp.world_to_frac(P), float)
        return self.told_px(P) / np.asarray(self.size)

    to_frac = world_to_frac

    def world_to_map(self, pt) -> Tuple[float, float]:
        """A world point where the drawing draws it, in map pixels."""
        if self.plain:
            u, v = self.warp.world_to_map([float(pt[0]), float(pt[1])])
            return float(u), float(v)
        q = self.told_px([pt])[0]
        return float(q[0]), float(q[1])

    def frac_to_world(self, fx: float, fy: float, near=None) -> Tuple[float, float]:
        """The world point the drawing draws at map fractions (fx, fy): the warp's inverse on a plain drawing; otherwise
        the sheet's: Gauss-Newton steps from the sheet's samples told nearest the point, then from the warp's inverse,
        the first that the sheet tells within ``INVERSE_TOL_PX`` of it (the one told nearest when none is). Where none
        does (between two things that run close, the sheet changes within a few cm: W1b (a)), the same starts again with
        steps that never move away from the point (halved until they come nearer) and differences a quarter of the
        softening of the sample nearest each step. Where the drawing draws several places at one point (a hub drawn as
        a point),
        ``near`` (a world point: the true place a pointed place is compared with) is the first start and, of all the
        points told there, the one nearest it is taken (R2)."""
        if self.plain:
            x, y = self.warp.frac_to_world(float(fx), float(fy))
            return float(x), float(y)
        q = np.array([float(fx) * self.size[0], float(fy) * self.size[1]])
        hint = None if near is None else np.asarray(near, float).reshape(2)
        sh = self.sheet()
        if "X_told" not in sh:
            sh["X_start"] = sh["X"]
            sh["X_told"] = self.told_px(sh["X_start"])
        starts = [sh["X_start"][i] for i in np.argsort(np.hypot(*(sh["X_told"] - q).T), kind="stable")[:INVERSE_STARTS]]
        starts.append(np.asarray(self.warp.frac_to_world(float(fx), float(fy)), float))
        best = (math.inf, starts[-1])
        if hint is not None:
            starts.insert(0, hint)
        roots = []
        step = self.r0 / SAMPLES_PER_R0 / 10.0
        for p in starts:
            p = np.asarray(p, float).copy()
            for _ in range(INVERSE_STEPS):
                t = self.told_px(np.vstack([p, p + [step, 0.0], p + [0.0, step]]))
                r = q - t[0]
                err = float(np.hypot(*r))
                if err < best[0]:
                    best = (err, p.copy())
                if err <= INVERSE_TOL_PX:
                    roots.append(p.copy())
                    break
                J = np.c_[(t[1] - t[0]) / step, (t[2] - t[0]) / step]
                move = np.linalg.lstsq(J, r, rcond=None)[0]
                n = float(np.hypot(*move))
                if not np.isfinite(n):
                    break
                if n > self.r0:
                    move *= self.r0 / n
                p = p + move
            if best[0] <= INVERSE_TOL_PX and hint is None:
                break
        if best[0] > INVERSE_TOL_PX and not roots:
            soft = np.sqrt(sh["e2"])
            for p in starts:
                p = np.asarray(p, float).copy()
                e0 = float(np.hypot(*(q - self.told_px(p)[0])))
                for _ in range(4 * INVERSE_STEPS):
                    if e0 <= INVERSE_TOL_PX:
                        roots.append(p.copy())
                        break
                    fd = min(step, 0.25 * float(soft[int(np.argmin(np.hypot(*(sh["X"] - p).T)))]))
                    t = self.told_px(np.vstack([p, p + [fd, 0.0], p + [0.0, fd]]))
                    J = np.c_[(t[1] - t[0]) / fd, (t[2] - t[0]) / fd]
                    move = np.linalg.lstsq(J, q - t[0], rcond=None)[0]
                    n = float(np.hypot(*move))
                    if not np.isfinite(n):
                        break
                    if n > self.r0:
                        move *= self.r0 / n
                    lam, took = 1.0, False
                    while lam > 1e-4:
                        pn = p + lam * move
                        en = float(np.hypot(*(q - self.told_px(pn)[0])))
                        if en < e0:
                            p, e0, took = pn, en, True
                            break
                        lam *= 0.5
                    if e0 < best[0]:
                        best = (e0, p.copy())
                    if not took:
                        break
                if e0 <= INVERSE_TOL_PX and not any(np.array_equal(p, r) for r in roots):
                    roots.append(p.copy())
                if best[0] <= INVERSE_TOL_PX and hint is None:
                    break
        if hint is not None and roots:
            best = (0.0, min(roots, key=lambda x: float(np.hypot(*(x - hint)))))
        return float(best[1][0]), float(best[1][1])

    # --- the pose ---------------------------------------------------------------------------------------------------
    def near_ways(self, p, within: float) -> List[Tuple[float, str, float]]:
        """[(distance, line, arc length of the foot on its chain)] of the drawn lines whose chain passes within
        ``within`` of the world point p, nearest first."""
        sh = self.sheet()
        if not len(sh["segs"]):
            return []
        p = np.asarray(p, float).reshape(2)
        A, B = sh["segs"][:, :2], sh["segs"][:, 2:]
        AB = B - A
        L2 = (AB ** 2).sum(1)
        t = np.clip(((p - A) * AB).sum(1) / np.where(L2 > 0, L2, 1.0), 0.0, 1.0)
        dist = np.hypot(*(p - (A + t[:, None] * AB)).T)
        found: Dict[str, Tuple[float, float]] = {}
        for k in np.nonzero(dist <= within)[0]:
            e = sh["order"][int(sh["seg_way"][k])]
            s = float(sh["seg_off"][k] + t[k] * math.sqrt(float(L2[k])))
            if e not in found or dist[k] < found[e][0] - 1e-12:
                found[e] = (float(dist[k]), s)
        return sorted((d, e, s) for e, (d, s) in found.items())

    def _along(self, way: _Way, s: float, sign: int) -> Optional[Tuple[float, float]]:
        """(world angle, map heading) along a line from its chain's arc length s, forward (``sign`` 1) or back; at the
        end it would leave by, its direction there, carried on past the end (as just before it: no jump where the
        robot's foot reaches the end)."""
        ab = self.along_points(way, s, sign)
        if ab is None:
            return None
        a, b, A, B = ab
        return _world_angle(b - a), map_bearing(A, B)

    def along_points(self, way: _Way, s: float, sign: int):
        """The chain's two points (world) and the drawn line's two (px) that ``_along`` reads a line's direction
        between, or None where either is too short."""
        end = way.L if sign > 0 else 0.0
        if abs(end - s) <= 1e-6:
            s0 = min(max(end - sign * 1e-4, 0.0), way.L)
            a, b = _at(way.chain, [s0, end])
            A, B = way.drawn([s0, end])
            if np.hypot(*(b - a)) <= 1e-12 or np.hypot(*(B - A)) <= 1e-12:
                return None
            return a, b, A, B
        h, minpx = self.r0 / SAMPLES_PER_R0, 0.001 * max(self.size)
        step = h
        while True:
            s1 = min(max(s + sign * step, 0.0), way.L)
            a, b = _at(way.chain, [s, s1])
            A, B = way.drawn([s, s1])
            if (np.hypot(*(B - A)) >= minpx and np.hypot(*(b - a)) > 1e-9) or abs(s1 - end) <= 1e-9:
                break
            step *= 2.0
        if np.hypot(*(b - a)) <= 1e-9 or np.hypot(*(B - A)) <= 1e-9:
            return None
        return a, b, A, B

    def anchors(self, p, told, far: bool = False):
        """The pairs (world angle, map heading, rank, key) at world point p told at ``told`` (px): a line's ranked by
        the distance to its chain (past its end at a hub of several G* nodes fading out over h: ``gain``), a hub
        exit's by the distance to the hub (after a line's on a tie), then to its port, so that each line's and hub's
        pairs come together and two of them swap their order whole (R9); the distance
        to the nearest drawn way (0 inside a hub) and what the robot stands at ("line:<id>", "hub:<id>" or "off"). Each
        pair names the line or hub it comes from (its fifth item); a hub counts within 2 r0 of its rim, as a line does
        of its chain. With ``far``, also each line's and hub's distance: beyond r0 their pairs fade out by 2 r0
        (``_ways_heading``; R5), so the heading does not jump where a line or a hub comes into reach."""
        sh = self.sheet()
        p = np.asarray(p, float).reshape(2)
        out, near, on, dist, gain = [], math.inf, "off", {}, {}
        h = self.r0 / SAMPLES_PER_R0
        for d, e, s in self.near_ways(p, 2.0 * self.r0):
            if d < near:
                near, on = d, f"line:{e}"
            way = sh["ways"][e]
            g = 1.0
            if (s <= 1e-9 and way.u in sh["hubs"]) or (s >= way.L - 1e-9 and way.v in sh["hubs"]):
                # past its end at a hub, where the hub's exits tell the robot: the line fades out over h past the end
                # (it was dropped beyond h of the end, a jump; W1b R9)
                s_end, sg = (0.0, -1.0) if s <= 1e-9 else (way.L, 1.0)
                a, b = _at(way.chain, [min(max(s_end - sg * 1e-3, 0.0), way.L), s_end])
                t_out = (b - a) / max(float(np.hypot(*(b - a))), 1e-12)
                g = min(max(1.0 - max(0.0, float(np.dot(p - b, t_out))) / h, 0.0), 1.0)
                if g <= 0.0:
                    continue
            for sign in (1, -1):
                pair = self._along(way, s, sign)
                if pair is not None:
                    out.append((pair[0], pair[1], d, f"0 {e}{'+' if sign > 0 else '-'}", f"line {e}"))
                    dist[f"line {e}"] = min(d, dist.get(f"line {e}", math.inf))
                    if g < 1.0:
                        gain[f"line {e}"] = g
        for n, (hull, exits) in sh["hubs"].items():
            hd = hull_dist(hull, p)
            if hd > 2.0 * self.r0:
                continue
            if hd <= near:
                near, on = hd, (f"hub:{n}" if hd <= self.r0 else on)
            tag = "1" if hd <= self.r0 else "2"
            for e, sign in exits:       # ranked by the hub's distance (after a line's on a tie), then by its port's
                way = sh["ways"][e]
                s0 = 0.0 if sign > 0 else way.L
                s1 = min(max(s0 + sign * self.r0, 0.0), way.L)
                X, port = _at(way.chain, [s1, s0])
                Y = way.drawn([s1])[0]
                if np.hypot(*(X - p)) <= 1e-9 or np.hypot(*(Y - told)) <= 1e-9:
                    continue
                out.append((_world_angle(X - p), map_bearing(told, Y), float(hd),
                            f"{tag} {float(np.hypot(*(port - p))):013.6f} {n}>{e}", f"hub {n}"))
                dist[f"hub {n}"] = hd
        return (out, near, on, dist, gain) if far else (out, near, on)

    @staticmethod
    def kept_pairs(pairs: list) -> list:
        """The pairs a heading is carried between, in the world's order round the robot: nearest first, a pair dropped
        that would break the world's order round the robot or duplicate a nearer one's direction. They do not depend on
        the heading asked for, so the 72 headings of a turn at one place read them once (``_ways_variant``). Until
        19 Dec 2026 each heading chose them anew: the same numbers, but most of a pose's time where many lines lie
        near (I36's L2: 2.4 s a place on average, up to 11 s)."""
        kept: list = []
        for a in sorted(pairs, key=lambda r: (r[2], r[3])):
            if any(min((a[0] - k[0]) % 360.0, (k[0] - a[0]) % 360.0) < SAME_DIRECTION_DEG for k in kept):
                continue
            trial = sorted(kept + [a])
            n = len(trial)
            if n >= 2:
                gm = [(trial[(i + 1) % n][1] - trial[i][1]) % 360.0 for i in range(n)]
                gw = [((trial[(i + 1) % n][0] - trial[i][0]) % 360.0) or 360.0 for i in range(n)]
                if (n >= 3 and abs(sum(gm) - 360.0) > 1e-6) or min(gm) <= 1e-9 or \
                        any(abs(x - y) > ORDER_SLACK_DEG for x, y in zip(gm, gw)):
                    continue
            kept = trial
        return kept

    @staticmethod
    def carry_kept(kept: list, h: float) -> Optional[float]:
        """The heading for the world angle h (``_world_angle``'s sense) between the pairs ``kept`` (``kept_pairs``),
        which it only reads."""
        if not kept:
            return None
        if len(kept) == 1:
            return _wrap(kept[0][1] + (h - kept[0][0]))
        n = len(kept)
        back = [(h - k[0]) % 360.0 for k in kept]       # how far h lies past each pair, turning its way
        i = min(range(n), key=lambda j: back[j])        # the pair h lies just past
        a, b = kept[i], kept[(i + 1) % n]
        gap = (b[0] - a[0]) % 360.0 or 360.0
        return _wrap(a[1] + min(back[i], gap) / gap * ((b[1] - a[1]) % 360.0))

    @staticmethod
    def carry(pairs: list, h: float) -> Optional[float]:
        """The heading for the world angle h (``_world_angle``'s sense) between the pairs kept (``kept_pairs``)."""
        return LevelDrawing.carry_kept(LevelDrawing.kept_pairs(pairs), h)

    def ring_radius(self, p, told) -> float:
        """The smallest of r0, 2 r0, 4 r0 ... whose ring round p the sheet carries once round the told place, turning
        one way (None when none does)."""
        a = np.radians(np.arange(RING_POINTS) * 360.0 / RING_POINTS)
        U = np.c_[np.cos(a), np.sin(a)]
        r, minpx = self.r0, 0.001 * max(self.size)
        for _ in range(RING_DOUBLINGS):
            V = self.told_px(np.asarray(p, float) + r * U) - told
            b = np.degrees(np.arctan2(V[:, 0], -V[:, 1]))
            steps = (np.diff(np.r_[b, b[:1]]) + 180.0) % 360.0 - 180.0
            if np.all(steps < 0) and abs(steps.sum() + 360.0) < 1e-6 and np.hypot(*V.T).min() >= minpx:
                return r
            r *= 2.0
        return None

    def sheet_heading(self, p, yaw_deg: float, told, ring: Optional[float] = None) -> float:
        """The sheet's own heading: blended continuously across valid rings ``r0, 2 r0, ...`` (and the warp fallback
        when no ring reaches full weight) when ``ring`` is None; on the fixed ring ``ring`` (0: warp) when given."""
        if ring is None:
            here = {"p": np.asarray(p, float), "told": np.asarray(told, float), "ring": None}
            return float(self._sheet_headings(here, [yaw_deg])[0])
        u = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
        if not ring:
            return float(warp_headings(self.warp, p, [yaw_deg], WARP_HEADING_EPS_M)[0])
        q = self.told_px([np.asarray(p, float) + ring * u])[0]
        return map_bearing(told, q)

    def _weights(self, dist: dict, gain: dict) -> dict:
        """Each line's and hub's weight: 1 within r0, fading to none at 2 r0, times its gain (a line past its end at a
        hub fading out)."""
        r0 = self.r0
        return {i: min(max((2.0 * r0 - dd) / r0, 0.0), 1.0) * gain.get(i, 1.0) for i, dd in dist.items()}

    def _ways_variant(self, here: dict, pairs: list, dist: Optional[dict] = None, gain: Optional[dict] = None) -> dict:
        """The ways' heading's parts at the place ``here`` from ``pairs``: the pairs of the lines and hubs within r0,
        then each farther one's (within 2 r0), nearest first, with its weight (2 r0 - d) / r0, and each step's headings
        over a turn (``TURN_YAWS``) for lifting; ``dist``, the distances to order them by (the place's own). ``kept``:
        the pairs kept of the base and of each step (``kept_pairs``), read once for every heading asked here."""
        dist = here["dist"] if dist is None else dist
        w = self._weights(dist, here.get("gain", {}) if gain is None else gain)
        base = {i for i, x in w.items() if x >= 1.0}
        v = {"base": [q for q in pairs if q[4] in base], "steps": [], "H": []}
        have = set(base)
        for x, dd, i in sorted((-x, dist[i], i) for i, x in w.items() if 0.0 < x < 1.0):
            have = have | {i}
            v["steps"].append((-x, [q for q in pairs if q[4] in have]))
        v["kept"] = [self.kept_pairs(v["base"])] + [self.kept_pairs(ps) for _, ps in v["steps"]]
        H = [self.carry_kept(v["kept"][0], _wrap(-y)) if v["base"] else None for y in TURN_YAWS]
        for k, (w, ps) in enumerate(v["steps"], 1):
            Hb = [self.carry_kept(v["kept"][k], _wrap(-y)) for y in TURN_YAWS]
            v["H"].append((H, Hb))
            if any(x is None for x in H):
                H = Hb
            elif not any(x is None for x in Hb):
                H = [_lift_blend(a, b, w, H, Hb, y) for a, b, y in zip(H, Hb, TURN_YAWS)]
        v["Hfull"] = H
        return v

    def _variant_heading(self, v: dict, yaw: float) -> Optional[float]:
        hq = _wrap(-float(yaw))
        h = self.carry_kept(v["kept"][0], hq) if v["base"] else None
        for k, ((w, ps), (H, Hb)) in enumerate(zip(v["steps"], v["H"]), 1):
            hb = self.carry_kept(v["kept"][k], hq)
            if h is None or hb is None or any(x is None for x in H) or any(x is None for x in Hb):
                h = hb if hb is not None else h
            else:
                h = _lift_blend(h, hb, w, H, Hb, yaw)
        return h

    def _ways_heading(self, here: dict, yaw: float) -> Optional[float]:
        """The ways' heading at the place ``here`` for the robot's yaw: carried (``carry_kept``) between the pairs
        kept of the lines and hubs within r0 (``kept_pairs``, chosen once a place: ``_ways_variant``), each farther
        one's pairs (within 2 r0) faded in by its weight, each step lifted over a turn; where
        the two nearest lines or hubs lie about as near (within ``TIE_R0`` r0 of each other), their pairs' two orders
        blended, even where the robot crosses the line between them (R5)."""
        if not here["pairs"]:
            return None
        if "variant" not in here:
            here["variant"] = self._ways_variant(here, here["pairs"])
            here["tie"] = None
            near2 = sorted((dd, i) for i, dd in here["dist"].items() if dd <= 2.0 * self.r0)[:2]
            if len(near2) == 2 and near2[1][0] - near2[0][0] < TIE_R0 * self.r0:
                (d1, i1), (d2, i2) = near2
                # the other order: the second's pairs ranked just before the first's (also at an exact tie, where the
                # ranks alone would leave the order to the keys)
                swap = [(q[0], q[1], (d2 + 1e-9 if q[4] == i1 else d1 - 1e-9 if q[4] == i2 else q[2]), q[3], q[4])
                        for q in here["pairs"]]
                gain = here.get("gain", {})
                g2 = dict(gain)
                g2[i1], g2[i2] = gain.get(i2, 1.0), gain.get(i1, 1.0)
                vs = self._ways_variant(here, swap, dict(here["dist"], **{i1: d2, i2: d1}), g2)
                if not any(x is None for x in vs["Hfull"] + here["variant"]["Hfull"]):
                    # the swapped order's share, none where either fades out (coming into reach at 2 r0, or past its
                    # end at a hub): there the swap would give it the other's weight
                    wts = self._weights(here["dist"], gain)
                    share = (0.5 - 0.5 * (d2 - d1) / (TIE_R0 * self.r0)) * \
                        min(max(min(wts[i1], wts[i2]) / TIE_R0, 0.0), 1.0)
                    here["tie"] = (1.0 - share, vs)
        h = self._variant_heading(here["variant"], yaw)
        if here["tie"] is None or h is None:
            return h
        w, vs = here["tie"]
        hs = self._variant_heading(vs, yaw)
        return h if hs is None else _lift_blend(hs, h, w, vs["Hfull"], here["variant"]["Hfull"], yaw)

    def _ring_stack(self, here: dict):
        """Continuous margin-weighted ring stack at ``here``: each ring ``r0, 2 r0, ...`` carries weight
        ``alpha = min(1, min_step_deg / RING_MARGIN_BLEND_DEG, (min_r - minpx) / minpx)`` when valid (0 otherwise),
        stopping at the first ring with ``alpha == 1`` (else falling back to the warp as base) and lifting finer
        valid rings onto coarser ones via ``_lift_blend``. Eliminates discrete ring-switch jumps while remaining
        bit-identical to single-ring ``r0`` wherever ``r0`` has ``alpha == 1``."""
        if "ring_stack" in here:
            return here["ring_stack"]
        p, told = here["p"], here["told"]
        minpx = 0.001 * max(self.size)
        r = self.r0
        layers = []
        reached_full = False
        for _ in range(RING_DOUBLINGS):
            V = self.told_px(p + r * _RING_U) - told
            b = np.degrees(np.arctan2(V[:, 0], -V[:, 1])) % 360.0
            steps = (np.diff(np.r_[b, b[:1]]) + 180.0) % 360.0 - 180.0
            min_r = float(np.hypot(*V.T).min())
            valid = bool(np.all(steps < 0) and abs(float(steps.sum()) + 360.0) < 1e-6 and min_r >= minpx)
            if valid:
                margin_deg = float(np.min(-steps))
                m_w = 1.0 if RING_MARGIN_BLEND_DEG <= 0.0 else margin_deg / RING_MARGIN_BLEND_DEG
                alpha = min(1.0, m_w, (min_r - minpx) / minpx)
            else:
                alpha = 0.0
            layers.append((r, alpha, b))
            if alpha >= 1.0:
                reached_full = True
                break
            r *= 2.0
        if reached_full:
            base_r = layers[-1][0]
            H_cur = layers[-1][2].copy()
            start_idx = len(layers) - 2
            base_is_warp = False
        else:
            H_cur = warp_headings(self.warp, p, TURN_YAWS, WARP_HEADING_EPS_M)
            base_r = 0.0
            start_idx = len(layers) - 1
            base_is_warp = True
        blend_steps = []
        for k in range(start_idx, -1, -1):
            rk, ak, Hk = layers[k]
            if ak > 0.0:
                blend_steps.append((rk, ak, H_cur.copy(), Hk))
                H_cur = np.array([_wrap(_lift_blend(float(a), float(b), ak, H_cur, Hk, float(y)))
                                  for a, b, y in zip(H_cur, Hk, TURN_YAWS)])
        here["ring"] = next((rk for rk, ak, _ in layers if ak > 0.0), 0.0)
        here["ring_stack"] = (base_is_warp, base_r, blend_steps, H_cur)
        return here["ring_stack"]

    def _sheet_headings(self, here: dict, yaws) -> np.ndarray:
        """``sheet_heading`` at the place ``here`` for each yaw of ``yaws`` at once."""
        yaws = np.asarray(yaws, float).reshape(-1)
        base_is_warp, base_r, blend_steps, H_turn = self._ring_stack(here)
        if len(yaws) == len(TURN_YAWS) and np.array_equal(yaws, TURN_YAWS):
            return H_turn.copy()
        p, told = here["p"], here["told"]
        U = np.c_[np.cos(np.radians(yaws)), np.sin(np.radians(yaws))]
        if base_is_warp:
            h = warp_headings(self.warp, p, yaws, WARP_HEADING_EPS_M)
        else:
            Q = self.told_px(p + base_r * U)
            h = np.array([map_bearing(told, q) for q in Q])
        for rk, ak, H_coarse, H_fine in blend_steps:
            Q = self.told_px(p + rk * U)
            hb = np.array([map_bearing(told, q) for q in Q])
            h = np.array([_wrap(_lift_blend(float(ha), float(hbi), ak, H_coarse, H_fine, float(y)))
                          for ha, hbi, y in zip(h, hb, yaws)])
        return h

    def _turn(self, here: dict, yaw: float) -> Tuple[float, str]:
        """The told heading at the place ``here`` for the robot's yaw, and its source: the ways' within r0 of the
        nearest, the sheet's beyond 2 r0, between them the two blended, lifted together over a turn (R3)."""
        h_ways = self._ways_heading(here, yaw)
        t = 0.0 if h_ways is None else max(self._weights(here["dist"], here.get("gain", {})).values(), default=0.0)
        if t >= 1.0:
            return h_ways, "ways"
        h_sheet = float(self._sheet_headings(here, [yaw])[0])
        if t <= 0.0:
            return h_sheet, "sheet"
        if "Hs" not in here:
            here["Hs"] = self._sheet_headings(here, TURN_YAWS)
            here["Hw"] = [self._ways_heading(here, y) for y in TURN_YAWS]
        if any(h is None for h in here["Hw"]):
            return h_ways, "ways"
        return _lift_blend(h_sheet, h_ways, t, here["Hs"], here["Hw"], yaw), "blend"

    def pose(self, x: float, y: float, yaw_deg: float) -> dict:
        """The true pose where the drawing draws it (module text): {fx, fy, heading_map_deg} and, on a drawing that is
        not plain, ``carried`` {"by": "sheet", "heading", "on"}."""
        if self.plain:
            return self.warp_pose(x, y, yaw_deg)
        key = (float(x), float(y))
        if self._here is None or self._here["key"] != key:     # what does not turn with the robot, kept for a turn
            p = np.array(key)
            told = self.told_px(p)[0]
            pairs, near, on, dist, gain = self.anchors(p, told, far=True)
            self._here = {"key": key, "p": p, "told": told, "pairs": pairs, "near": near, "on": on, "ring": None,
                          "gain": gain,
                          "dist": dist}
        here = self._here
        heading, source = self._turn(here, float(yaw_deg))
        W, H = self.size
        told = here["told"]
        return {"fx": float(told[0]) / W, "fy": float(told[1]) / H, "heading_map_deg": _wrap(heading),
                "carried": {"by": "sheet", "heading": source, "on": here["on"]}}


def world_to_map_from_drawing(drawing: LevelDrawing):
    """``world_to_map(x, y, yaw_deg) -> {fx, fy, heading_map_deg[, carried]}`` where ``drawing`` draws the pose:
    ``LevelDrawing.pose``, the one function every teller calls (W1b: the oracle's pose at each step and the ask_where
    answer read through it, setting K's start, its words, its arrow and the start-route row's start through
    ``gate.k_start_pose_map``); on a plain drawing the warp's own function (``warp.world_to_map_from_eval_warp``)."""
    return drawing.pose
