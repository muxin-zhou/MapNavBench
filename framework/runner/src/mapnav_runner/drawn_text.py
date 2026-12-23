"""The exact text of a drawn map (W7): a level's topology (wg-topology-1, the schema Claude's readings meet) written by
our own program from the map maker's record of that drawing, never read from the picture. The map-reading switch's
``drawn`` reader (``mapnav_toolkit.map_parse.DRAWN_STEP``); Claude's readings stay the ``model`` reader.

ONLY WHAT THE PICTURE DRAWS (the rule for the drawn text in the clean round, decided by the lead of the repair).
Every node, edge and place of the text is traceable to drawn ink or to a drawn outline of the level's own picture;
nothing of the truth that the drawing does not carry, so that the text is never a second, better map. Positions are fractions of the picture (``POS_DECIMALS``); lengths run
along the drawn line or the straight link, in metres by the drawn scale bar where the picture has one, else in fractions
of the picture's width; names are exactly as drawn.

SOURCES (the only fields read; ``tests/test_drawn_text.py`` holds every text to them and scans it for true numbers and
record ids):
- the picture: its size (its PNG header); its pixels only in the check (``audit``: ink under every drawn way, no
  barrier's ink across a straight link, blank paper between unjoined ends) and in admitting a barrier not recorded
  (``visible_share``, 3);
- ``truth/<L>/drawn_graph.json``: each node's place on the picture (``uv``), each edge's drawn line (``polyline_px``,
  reader pixels), its drawn kind and ``drawn_as`` (a room's floor, drawn as floor and not as a line); ids only to join;
- ``truth/<L>/labels.json``: each name's text, the thing it names (``target``, only to join the marks of one thing) and
  its box (``page_box_px``);
- ``truth/<L>/georef.json``, the engine's record of the drawing: its exit arrows' outlines, its north sign and stubs,
  ``legend``, ``scale.scale_bar``, ``page_sizes``, ``page_rotation_deg`` (the north sign's turn),
  ``params.stroke_wobble_px`` and ``params.landmark_enlarge``, its label items' ink (L2's ribbon names);
- ``truth/<L>/marks.json`` (``MARKS_SCHEMA``), the drawing's shapes: each thing's drawn pieces, the piece its name is
  written on, its name's box, its form, L2's numbered marker; the open areas (their inside as drawn); the barriers
  (walls, building and room outlines, boxes: their ink); the covers (what is painted over a way's line: L2's exit
  boxes and hub island, a thing painted over it; their outline); its ``not_recorded`` barriers (drawn too thin or
  too mixed to hold one ink: their rings, where given, are barriers held to no ink; listed by the check, their ink
  counted as a barrier's); never its ``truth`` key;
- never: a true coordinate or length, a G* id, the georef's ``fronts``, ``sides``, ``kept`` or ``hub_world``, a title,
  a request, a goal, anything of another level.

THE TEXT (``convert``; the numbers are the picture's pixels, 2000 across):
1. Ways. Every edge the level draws as a line (not a room's floor) is a stroke: its drawn line, less what a cover
   hides (``_visible``): a way is its visible pieces, each ending where its ink ends at the cover's edge (an end that
   is no unjoined end, 4; at an exit's box, the end at its exit arrow, 2); a piece that only runs along one cover's
   edge is no piece. A stroke's inked end within ``JOIN_PX`` of its node meets the node there; else the way ends
   where its ink ends (a way end of its own).
   Nodes where strokes meet or end; bends where a stroke leaves its straight line by more than ``BEND_TOL_PX``
   (Douglas-Peucker on the drawn line); a kind change where two kinds meet. Kind by how the level draws it (``KINDS``).
2. Exits. A way's inked end at an exit arrow (within ``EXIT_TOL_PX`` of the arrow or of the box painted at it), or a
   room's doorway there (indoors), is a boundary_exit node; the arrows no way reaches are listed in map_notes.
3. Open floor. A room drawn as floor (indoors, L0 to L2: its floor drawn, not its ways), and a room, hub or square
   drawn (by its outline or filled) on which no way is drawn (no point where ways meet inside it, no way across it), is
   open floor.
   Its members: the points where drawn ways reach it (a room's doorways: where its floor meets a drawn way, another room
   or an exit; else the inked ends of ways at it or inside it, at a cover painted on it included) and the places drawn
   inside it (5). Every two members' line: the shortest line between them that stays inside it (``EDGE_TOL_PX``) and
   crosses no barrier (its ink; or a barrier not recorded whose outline the picture visibly draws, ``visible_share``
   at least ``VIS_SHARE``; but within ``CLEAR_PX`` of a member, where it starts in an opening or at a mark): straight
   where it can, else turning at the floor's inner corners (``CORNER_PX`` inside its drawn edge or a barrier's ink, a
   node at each turn). The lines in order of length (ties by the two members' keys): a line is listed only if the
   lines already listed give no route between its two members within ``LINK_STRETCH`` of its length; each straight
   piece of a listed line is an open_area edge (also where a drawn way joins the same two points: the way is drawn
   longer than the straight line). So the edges are a selection of the lines, and between any two members
   the text's edges give a route at most ``LINK_STRETCH`` times the shortest way across the floor (``audit`` proves it
   for every two). Two members no such line joins stay apart.
4. Unjoined ends. Ways the drawing meets at one point whose ink stops short of it, not on one open floor: two such ends
   at most ``GAP_PX`` apart are joined by an edge of kind unknown, status uncertain, with the sentence
   ``WORDS["edge.gap"]``; farther apart they stay two ends.
5. Places. One per named or numbered thing, named as drawn (a thing drawn with neither is no place). Its mark is its
   drawn shape (the piece its name is written on, or the open area it names; the name's box only where no shape is
   drawn); its middle, the centre or a point inside it where the centre is not (``_point_of``). Its node:
   (i) its drawn marker (L2's numbered circle): a node of the ways within the marker, else the point of the way under
       it, else (on open floor) a node at the marker, a member of that floor; or, for a thing that is not an open area,
       the inked end of a way of degree 1 (not an exit, not a member of an open floor) within ``END_TOL_PX`` of its
       mark (every such end);
   (iii) a thing that is open floor: a node at its middle, a member of it; a thing drawn inside open floor (its mark's
       middle within ``EDGE_TOL_PX`` of the floor): a node at that middle moved into the floor, a member of it;
   (ii) else the point of the drawn ways nearest to its mark that a straight line from the mark reaches without
       crossing a barrier's ink, a node of its own (where ways run across the mark, the point of them nearest its
       middle); where every way is cut off by drawn lines, the nearest point regardless, and its words say so;
   a mark farther than ``REACH_FRAC`` of the picture's width from that point is drawn apart: a node at its mark's middle
   with no edge. The place's description says which (``WORDS`` place.*), and where its mark is drawn (place.where)
   when two places have one name or one node (two things whose own rules bind them to one drawn point share it: no
   point is made up to part them).
6. map_notes: fixed sentences (``WORDS``) filled with what the picture shows (scale bar, north sign, legend, exits).
``text_bytes`` is the stored form (``mapnav_toolkit.map_parse.topology_bytes``). ``explain`` gives the reason of every
edge and the binding of every place; ``audit`` proves them again from the outside, against the record's raw lines and
the picture's pixels (one table per level, ``reports/W7``).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

FORMAT = "mapnav.drawn_text/2"
VERSION = 2                     # raise when a rule, a number or a word below changes the text of any map
SCHEMA_VERSION = "wg-topology-1"
MARKS_SCHEMA = "mapnav.mapladder_marks/2"
LEVELS = ("L0", "L1", "L2", "L3", "L4")
JOIN_PX = 2.5                   # 1: a stroke's inked end this close to its node meets it there
BEND_TOL_PX = 6.0               # 1: a bend where the drawn line leaves the straight line by more
EXIT_TOL_PX = 5.0               # 2: an exit arrow this close to a way's inked end (or a doorway) is its exit
EDGE_TOL_PX = 10.0              # 3: a point this close to an open floor's drawn edge is at it
CLEAR_PX = 10.0                 # 3, 4, 5: a straight line may meet ink this close to its ends (an opening, a mark)
CORNER_PX = 6.0                 # 3: a line across open floor turns this far inside the floor's edge or a barrier's ink
SIMPLIFY_PX = 2.0               # 3: the floor's inside less the barriers' ink, simplified by this to find its corners
LINK_STRETCH = 1.01             # 3: a line across open floor is listed unless listed lines give a route within this
GAP_PX = 40.0                   # 4: unjoined ends this close are joined as "unknown"
END_TOL_PX = 10.0               # 5 (i): a way's inked end this close to a mark ends at it
REACH_FRAC = 0.05               # 5 (ii): a mark farther from the ways than this share of the picture's width is apart
SAMPLE_PX = 3.0                 # 5 (ii): the drawn ways are searched at points this far apart
POS_DECIMALS = 3                # fx, fy: about two picture pixels
REL_DECIMALS = 3                # relative lengths
M_DECIMALS = 1                  # metres

# The drawn kind of an edge -> its kind in the text, by how the level draws it: L0/L1 draw each kind in its own line
# style (the legend's walkway, crossing and dotted path); L2 draws walkways and open paths alike (one band) and crossings
# striped; the sketches draw every way as the same stroke.
KINDS = {
    "L0": {"walkway": "walkway", "crossing": "crossing", "open_area": "open_area"},
    "L1": {"walkway": "walkway", "crossing": "crossing", "open_area": "open_area"},
    "L2": {"walkway": "walkway", "crossing": "crossing", "open_area": "walkway"},
    "L3": {"walkway": "walkway", "crossing": "walkway", "open_area": "walkway"},
    "L4": {"connection": "walkway", "walkway": "walkway", "crossing": "walkway", "open_area": "walkway"},
}
LINK_KIND = "open_area"         # 3: a straight piece of a line across open floor
GAP_KIND = "unknown"            # 4: unjoined ends
OPEN_KINDS = ("room", "hub", "square")  # 3: the open areas an outline makes open floor (a lawn, water or lot is a mark)
# The words a silent map draws in its patch ("not" over "mapped": mapladder_silent.WORDS is built from them), and the
# words style.open_floor names the patch by: one constant, so the text names the patch exactly as the picture marks it.
NOT_MAPPED = "not mapped"

# Every fixed word of the text (approved by the lead of the repair on 18 Dec 2026, the clean round's question 4; the
# report lists them all under "Words for the owner").
WORDS = {
    "label.exit": "exit",
    "label.junction": "junction",
    "label.way_end": "way end",
    "label.bend": "bend",
    "label.kind_change": "kind change",
    "label.opening": "opening",
    "style.top_view": "Plan drawn to scale over a top view of the place.",
    "style.plan": "Plan drawn to scale.",
    "style.illustrated": "Illustrated plan.",
    "style.sketch": "Hand-drawn sketch.",
    "style.open_floor": "Rooms and other open floor are drawn as floor, not as ways: the text joins their openings and "
                        "the places drawn inside them by open_area edges, straight lines across the floor that cross no "
                        "drawn line, meeting at a node where a line turns at a corner of the floor. The edges are a "
                        "selection: a missing edge does not mean a blocked line. Between any two openings or places of "
                        "one floor, the edges give a route at most 1 % longer than the shortest way across the floor, "
                        "unless part of the floor is marked " + NOT_MAPPED + ".",
    "exits.many": "{n} exit arrows are drawn at the end of a way or at a room's opening; each such point is a "
                  "boundary_exit node.",
    "exits.one": "One exit arrow is drawn at the end of a way or at a room's opening; that point is a boundary_exit node.",
    "exits.none": "No exit arrow is drawn at the end of a way or at a room's opening.",
    "exits.lone_many": "{n} more exit arrows are drawn with no way or room at them: {where}.",
    "exits.lone_one": "One more exit arrow is drawn with no way or room at it: {where}.",
    "at": "at fx {fx}, fy {fy}",
    "warn.not_to_scale": "Not drawn to scale: positions and lengths are only roughly in proportion.",
    "warn.enlarged": "Places and symbols are drawn larger than the things they stand for.",
    "other.stubs": "{n} short strokes branch off the lines and stop; they are not listed as ways.",
    "other.stub_one": "One short stroke branches off the lines and stops; it is not listed as a way.",
    "legend.numbered": "{number}: {text}",
    "edge.gap": "The lines stop near each other; no line is drawn between them.",
    "place.marker": "At its drawn marker.",
    "place.way_end": "A drawn way ends at its mark.",
    "place.own_floor": "The middle of its own open floor; joined across the floor to its openings.",
    "place.inside": "Drawn inside open floor; joined across the floor to its openings.",
    "place.on_way": "A drawn way runs across its mark; this is the point of the ways nearest its middle.",
    "place.nearest": "No way is drawn to it; this is the nearest point of the drawn ways.",
    "place.cut_off": "No way is drawn to it and drawn lines cut every way off from it; this is the nearest point of "
                     "the drawn ways.",
    "place.apart": "Drawn apart from the ways; no way reaches it.",
    "place.where": "Drawn at fx {fx}, fy {fy}.",
}
RULE_WORDS = {"marker": "place.marker", "way end": "place.way_end", "own floor": "place.own_floor",
              "inside": "place.inside", "on way": "place.on_way", "nearest": "place.nearest", "cut off": "place.cut_off",
              "apart": "place.apart"}


class DrawnTextError(ValueError):
    """A level whose record the rules cannot write (a missing file, a name with two places, an outline missing)."""


# -- reading the record ------------------------------------------------------------------------------------------------

def png_size(path: str | Path) -> Tuple[int, int]:
    """(width, height) of a PNG from its header."""
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise DrawnTextError(f"{path} is not a PNG")
    return struct.unpack(">II", head[16:24])


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def level_inputs(area_dir: str | Path, level: str, georef: str | Path | None = None,
                 marks: str | Path | None = None) -> Dict[str, Any]:
    """The record of one level: the store's files of the area (``area_dir``: the store folder holding ``maps/`` and
    ``truth/``), each with its sha256 (``sha256``: what the text derives from). The georef and the marks file are the
    store's (``truth/<L>/georef.json``, ``truth/<L>/marks.json``) unless named (an area whose store holds none)."""
    area_dir = Path(area_dir)
    files = {"map": area_dir / "maps" / level / "map.png",
             "drawn_graph": area_dir / "truth" / level / "drawn_graph.json",
             "labels": area_dir / "truth" / level / "labels.json",
             "georef": Path(georef) if georef else area_dir / "truth" / level / "georef.json",
             "marks": Path(marks) if marks else area_dir / "truth" / level / "marks.json"}
    for name, path in files.items():
        if not path.is_file():
            raise DrawnTextError(f"the {name} of {level} is missing: {path}")
    out: Dict[str, Any] = {"level": level, "files": {k: str(v) for k, v in files.items()},
                           "sha256": {k: sha256_file(v) for k, v in files.items()},
                           "size": png_size(files["map"])}
    for k in ("drawn_graph", "labels", "georef", "marks"):
        out[k] = json.loads(files[k].read_text(encoding="utf-8"))
    if out["marks"].get("schema") != MARKS_SCHEMA:
        raise DrawnTextError(f"the marks file of {level} is not {MARKS_SCHEMA}: {files['marks']}")
    return out


# -- geometry ----------------------------------------------------------------------------------------------------------

def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _plen(pts: Sequence[Sequence[float]]) -> float:
    return sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _seg_dist(p, a, b) -> float:
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def _project(pts: Sequence[Sequence[float]], p: Sequence[float]) -> Tuple[float, int, float]:
    """(distance, segment index, t in it) of the point of the line ``pts`` nearest to ``p``."""
    best = (math.inf, 0, 0.0)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 <= 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
        d = math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)
        if d < best[0] - 1e-9:
            best = (d, i, t)
    return best


def _at(pts: Sequence[Sequence[float]], i: int, t: float) -> Tuple[float, float]:
    a, b = pts[i], pts[i + 1]
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _dp(pts: Sequence[Sequence[float]], tol: float) -> List[int]:
    """Douglas-Peucker: the indices kept (the first and last always)."""
    keep = {0, len(pts) - 1}
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        best, k = -1.0, -1
        for m in range(i + 1, j):
            d = _seg_dist(pts[m], pts[i], pts[j])
            if d > best:
                best, k = d, m
        if best > tol:
            keep.add(k)
            stack += [(i, k), (k, j)]
    return sorted(keep)


def _rings(item: Mapping[str, Any]) -> List[List[List[float]]]:
    """The item's outline rings in master pixels (``page_polygon_px``: one ring, or a list of rings)."""
    poly = [r for r in (item.get("page_polygon_px") or []) if r]
    if not poly:
        return []
    if isinstance(poly[0][0], (int, float)):
        return [poly]
    return [r for r in poly if r and isinstance(r[0][0], (int, float))]


def _poly(items: Iterable[Sequence[Any]]):
    """The union of filled shapes (picture px), or None: each item a ring ([[x, y], ...]) or a polygon with holes
    ([exterior ring, hole ring, ...])."""
    import shapely
    from shapely.geometry import Polygon
    ps = []
    for it in items:
        if not it or not it[0]:
            continue
        ring, holes = (it, []) if isinstance(it[0][0], (int, float)) else (it[0], list(it[1:]))
        if len(ring) < 3:
            continue
        P = shapely.make_valid(Polygon([(float(x), float(y)) for x, y in ring],
                                       [[(float(x), float(y)) for x, y in h] for h in holes if len(h) >= 3]))
        ps += [q for q in getattr(P, "geoms", [P]) if q.geom_type in ("Polygon", "MultiPolygon") and not q.is_empty]
    return shapely.union_all(ps) if ps else None


def _union(geoms: Sequence[Any]):
    import shapely
    return shapely.union_all(list(geoms))


def _visible(s: Mapping[str, Any], covers) -> List[dict]:
    """1: a stroke less the stretches the covers hide (painted over it): its visible pieces in its order, each a stroke
    (an id of its own when there are several, ``id~k``); an end at a cover's edge is cut (``cut``), the way ending
    there. A piece that only runs along one cover's edge (within ``JOIN_PX`` of it, both its ends on it) is that
    edge, half painted over: no piece. A stroke no cover meets is itself."""
    from shapely.geometry import LineString, Point
    line = LineString(s["pts"])
    if not line.intersects(covers):
        return [dict(s, cut=(False, False))]
    vis = line.difference(covers)
    polys = list(getattr(covers, "geoms", [covers]))

    def along_edge(g) -> bool:
        a, b = Point(g.coords[0]), Point(g.coords[-1])
        return any(P.distance(a) <= 1e-6 and P.distance(b) <= 1e-6 and P.exterior.buffer(JOIN_PX).covers(g)
                   for P in polys)
    parts = [g for g in getattr(vis, "geoms", [vis]) if not g.is_empty and g.length > 1e-6 and not along_edge(g)]
    parts.sort(key=lambda g: min(line.project(Point(g.coords[0])), line.project(Point(g.coords[-1]))))
    out = []
    for k, g in enumerate(parts):
        pts = [(float(x), float(y)) for x, y in g.coords]
        if line.project(Point(pts[0])) > line.project(Point(pts[-1])):
            pts = pts[::-1]
        cut_a = line.project(Point(pts[0])) > 1e-6
        cut_b = line.project(Point(pts[-1])) < line.length - 1e-6
        out.append({**s, "id": s["id"] if len(parts) == 1 else f"{s['id']}~{k + 1}", "pts": pts,
                    "gap": (math.inf if cut_a else s["gap"][0], math.inf if cut_b else s["gap"][1]),
                    "cut": (cut_a, cut_b)})
    return out


def _inner(a: Sequence[float], b: Sequence[float], ca: float = CLEAR_PX, cb: float = CLEAR_PX):
    """The segment a-b less ``ca`` at a and ``cb`` at b (None when nothing is left): what of a straight line must meet
    no barrier's ink."""
    from shapely.geometry import LineString
    L = _dist(a, b)
    if L <= ca + cb + 1e-9:
        return None
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    return LineString([(a[0] + ux * ca, a[1] + uy * ca), (b[0] - ux * cb, b[1] - uy * cb)])


def _point_of(shape) -> Tuple[float, float]:
    """A mark's own point: its centre, or a point inside it where the centre is not."""
    p = shape.centroid if shape.contains(shape.centroid) else shape.representative_point()
    return (float(p.x), float(p.y))


# -- the drawing ---------------------------------------------------------------------------------------------------------

class _Drawing:
    """The level's drawing on the picture (reader pixels): its strokes, rooms' floors, exit arrows, things (their marks,
    names, markers), open areas and barriers."""

    def __init__(self, inp: Mapping[str, Any]):
        self.level = inp["level"]
        if self.level not in LEVELS:
            raise DrawnTextError(f"{self.level!r} is not a drawn level ({', '.join(LEVELS)})")
        geo, dg, mk = inp["georef"], inp["drawn_graph"], inp["marks"]
        self.W, self.H = inp["size"]
        reader = geo["page_sizes"]["reader_px"]
        master = geo["page_sizes"]["master_px"]
        if [self.W, self.H] != list(reader):
            raise DrawnTextError(f"the picture is {self.W}x{self.H}, the georef's reader page {reader}")
        if list((mk.get("picture") or {}).get("size_px") or []) != [self.W, self.H]:
            raise DrawnTextError("the marks file is not of this picture's size")
        self.m2r = reader[0] / master[0]
        self.geo = geo
        self.pos = {n["id"]: (float(n["uv"][0]), float(n["uv"][1])) for n in dg["nodes"]}
        self.strokes: List[dict] = []
        self.floors: Dict[str, List[Tuple[str, str]]] = {}
        for e in dg["edges"]:
            floor = e.get("drawn_as") or ""
            if floor.startswith("floor of "):
                self.floors.setdefault(floor[len("floor of "):], []).append((e["u"], e["v"]))
                continue
            if e["kind"] not in KINDS[self.level]:
                raise DrawnTextError(f"{self.level} draws no edge kind {e['kind']!r}")
            pts = [(float(x), float(y)) for x, y in e["polyline_px"]]
            pu, pv = self.pos[e["u"]], self.pos[e["v"]]
            if _dist(pts[0], pu) + _dist(pts[-1], pv) > _dist(pts[0], pv) + _dist(pts[-1], pu):
                pts = pts[::-1]
            self.strokes.append({"id": e["id"], "u": e["u"], "v": e["v"], "pts": pts,
                                 "kind": KINDS[self.level][e["kind"]], "gap": (_dist(pts[0], pu), _dist(pts[-1], pv)),
                                 "cut": (False, False)})
        # 1: what is painted over a way hides it there (the marks file's covers): a way is its visible pieces
        covers = [(c, _poly(c.get("rings_px") or [])) for c in (mk.get("covers") or [])]
        self.covers = _poly([r for c, _ in covers for r in (c.get("rings_px") or [])])
        if self.covers is not None:
            self.strokes = [piece for st in self.strokes for piece in _visible(st, self.covers)]
        self.arrows = []                # (outline, centre) of each exit arrow, with the box painted at it (a cover)
        for it in geo["drawn_items"]:
            if it["kind"] == "exit":
                P = _poly([[(x * self.m2r, y * self.m2r) for x, y in r] for r in _rings(it)])
                if P is not None:
                    b = P.bounds
                    boxes = [g for c, g in covers if c.get("kind") == "exit" and g is not None
                             and g.distance(P) <= EXIT_TOL_PX]
                    self.arrows.append((P if not boxes else _union([P, *boxes]),
                                        ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)))
        self.areas = []
        for a in mk.get("open_areas") or []:
            P = _poly([a["polygon_px"]])
            if P is None:
                raise DrawnTextError(f"an open area of the {self.level} marks file has no inside")
            self.areas.append({"id": a["id"], "kind": a.get("kind"), "drawn_as": a.get("drawn_as"), "poly": P})
        self.barriers = []                          # held: its ring held to the picture's ink (not_recorded: not)
        for b in mk.get("barriers") or []:
            G = _poly(b.get("rings_px") or [])
            if G is not None:
                self.barriers.append({"id": b["id"], "kind": b.get("kind"), "of": b.get("of"), "geom": G,
                                      "ink": b.get("ink"), "held": True})
        self.unrecorded = []                        # not_recorded: admitted by its outline's visibility (3)
        pix = None
        for b in mk.get("not_recorded") or []:
            G = _poly(b.get("rings_px") or [])
            share = None
            if G is not None:
                pix = pix or _Pixels(inp["files"]["map"])
                share = visible_share(pix, G)
                if share >= VIS_SHARE:
                    self.barriers.append({"id": b["id"], "kind": b.get("kind"), "of": b.get("of"), "geom": G,
                                          "ink": b.get("ink"), "held": False})
            self.unrecorded.append({**{k: b.get(k) for k in ("id", "kind", "of", "ink", "reason")},
                                    "visible_share": share, "admitted": share is not None and share >= VIS_SHARE})
        missing = [r for r in self.floors if not any(a["id"] == r and a["drawn_as"] == "floor" for a in self.areas)]
        if missing:
            raise DrawnTextError(f"{len(missing)} rooms of the {self.level} drawing have no floor in the marks file")
        self.things = _things(self, inp["labels"], mk)
        self._tree = None

    def clear(self, a: Sequence[float], b: Sequence[float], exclude: Iterable[Optional[str]] = (),
              ca: float = CLEAR_PX, cb: float = CLEAR_PX) -> bool:
        """Whether the straight line a-b crosses no barrier's ink (but within ``ca`` of a and ``cb`` of b; and but the
        ink of ``exclude``, the things whose own outline a line may cross)."""
        seg = _inner(a, b, ca, cb)
        if seg is None or not self.barriers:
            return True
        if self._tree is None:
            from shapely.strtree import STRtree
            self._tree = STRtree([x["geom"] for x in self.barriers])
        mine = {str(x) for x in exclude if x is not None}
        return not any(str(self.barriers[int(i)]["of"]) not in mine
                       for i in self._tree.query(seg, predicate="intersects"))

    def free(self, area: Mapping[str, Any]):
        """An open floor's inside less every barrier's ink: where a line across it may turn (3)."""
        if "free" not in area:
            from shapely.ops import unary_union
            ink = [b["geom"] for b in self.barriers]
            area["free"] = area["poly"].difference(unary_union(ink)) if ink else area["poly"]
        return area["free"]


def _drawn_text(d: _Drawing, label: Mapping[str, Any], item: Optional[Mapping[str, Any]]) -> str:
    """A name exactly as drawn: the record keeps a name's own spelling; L2 draws an area's name on a ribbon in
    capitals (``level2``: ``text.upper()`` for the ribbon style, the white-ink names but the hub's banner)."""
    text = " ".join(str(label["text"]).split())
    if d.level == "L2" and item is not None and str(item.get("ink")).lower() == "#ffffff" and item["source"] != "hub":
        return text.upper()
    return text


def _things(d: _Drawing, labels: Mapping[str, Any], mk: Mapping[str, Any]) -> Dict[str, dict]:
    """Each named or numbered thing of the drawing: {target: {names, number, legend, shape, form, marker, boxes}}: its
    names as drawn, its mark (the drawn piece its name is written on; the name's box where no shape is drawn) and L2's
    marker (centre, radius) with its legend entry. A thing drawn with neither a name nor a numbered marker is no place
    (5; its outline may still be a barrier or open floor): it is left out and listed in ``d.unnamed``."""
    from shapely.geometry import Point
    from shapely.geometry import box as sbox
    items = d.geo["drawn_items"]
    label_items = {it["source"]: it for it in items if it["kind"] == "label" and isinstance(it.get("source"), str)}
    things: Dict[str, dict] = {}

    def thing(t):
        return things.setdefault(t, {"target": t, "names": [], "boxes": [], "number": None, "marker": None,
                                     "shape": None, "form": None, "area": None})
    for lab in labels["labels"]:
        th = thing(lab["target"])
        th["names"].append(_drawn_text(d, lab, label_items.get(lab["target"])))
        th["boxes"].append([float(v) for v in lab["page_box_px"]])
    by_t: Dict[str, List[dict]] = {}
    for m in mk.get("marks") or []:
        by_t.setdefault(m["landmark"], []).append(m)
    for t, entries in sorted(by_t.items()):
        th = thing(t)
        for m in entries:
            if m.get("marker"):
                mm = m["marker"]
                th["marker"] = ((float(mm["centre_px"][0]), float(mm["centre_px"][1])), float(mm["radius_px"]))
                th["number"] = int(mm["number"])
                continue
            rings = m.get("outline_px") or []
            if m.get("open_area"):
                area = next((a for a in d.areas if a["id"] == m["open_area"]), None)
                if area is None:
                    raise DrawnTextError(f"a mark of the {d.level} marks file names an open area it does not hold")
                th["shape"], th["form"], th["area"] = area["poly"], area["drawn_as"], area["id"]
            elif th["shape"] is None and rings and m.get("form") not in ("word only", "no piece"):
                k = m.get("name_piece")
                th["shape"] = _poly([rings[k]] if isinstance(k, int) and 0 <= k < len(rings) else rings)
                th["form"] = m.get("form")
    legend = list(d.geo.get("legend") or [])
    numbered = sorted((th for th in things.values() if th["number"] is not None), key=lambda th: th["number"])
    for k, th in enumerate(numbered, start=1):
        if th["number"] != k or k > len(legend):
            raise DrawnTextError(f"the numbered markers of {d.level} are not 1..n with a legend entry each")
        th["legend"] = " ".join(str(legend[k - 1]).split())
        if th["names"] and th["names"][0].upper() != th["legend"].upper():
            raise DrawnTextError(f"the legend's entry {k} of {d.level} is not the name of its marker's thing")
        if not th["names"]:
            th["names"] = [th["legend"]]
    d.unnamed = sorted(t for t, th in things.items() if not th["names"])
    for t in d.unnamed:
        if things[t]["shape"] is None and things[t]["area"] is None:
            raise DrawnTextError(f"a mark of the {d.level} marks file is of a thing with no name, marker or shape")
        del things[t]
    for th in things.values():
        if th["shape"] is None:
            if th["boxes"]:
                th["shape"], th["form"] = sbox(*min(th["boxes"], key=lambda b: (b[1], b[0]))), "word only"
            else:
                (c, r) = th["marker"]
                th["shape"], th["form"] = Point(c).buffer(r), "marker"
    return things


# -- the text's graph -----------------------------------------------------------------------------------------------------

class _Text:
    """The text being made: its points (key -> picture position), the strokes with their ends' keys and the points
    places split them at, the exits, the open floors' members and the places."""

    def __init__(self, d: _Drawing):
        self.d = d
        self.at: Dict[str, Tuple[float, float]] = {}
        self.sdeg: Dict[str, int] = {}
        for s in d.strokes:
            ka, kb = self._end(s, 0), self._end(s, 1)
            line = list(s["pts"])
            line[0], line[-1] = self.at[ka], self.at[kb]
            s["ka"], s["kb"], s["line"], s["splits"] = ka, kb, line, []
            self.sdeg[ka] = self.sdeg.get(ka, 0) + 1
            self.sdeg[kb] = self.sdeg.get(kb, 0) + 1
        self.inked: Dict[str, Tuple[float, float]] = {}     # a way end's key -> where its ink ends
        for s in d.strokes:
            self.inked.setdefault(s["ka"], tuple(s["pts"][0]))
            self.inked.setdefault(s["kb"], tuple(s["pts"][-1]))
        self.exits: Dict[str, Tuple[float, float]] = {}
        self.lone: List[Tuple[float, float]] = []
        self.arrows: List[Tuple[Any, Optional[str]]] = []      # each exit arrow's outline, its node (lone: None)
        self.members: Dict[str, List[str]] = {}
        self.places: List[dict] = []

    def _end(self, s: dict, which: int) -> str:
        n = s["u"] if which == 0 else s["v"]
        if s["gap"][which] <= JOIN_PX:
            self.at.setdefault(n, self.d.pos[n])
            return n
        key = f"end:{s['id']}:{'uv'[which]}"
        self.at[key] = tuple(s["pts"][0] if which == 0 else s["pts"][-1])
        return key

    def bind_exits(self) -> None:
        """2: each exit arrow's way end (or doorway), else a lone arrow."""
        from shapely.geometry import Point
        d = self.d
        ends = [k for k in sorted(self.sdeg) if self.sdeg[k] == 1]
        floor_nodes = sorted({n for edges in d.floors.values() for e in edges for n in e})
        for P, centre in d.arrows:
            near = [(P.distance(Point(self.inked[k])), k) for k in ends]
            near += [(P.distance(Point(d.pos[n])), n) for n in floor_nodes]
            near = [x for x in near if x[0] <= EXIT_TOL_PX]
            if near:
                k = min(near)[1]
                self.at.setdefault(k, d.pos.get(k))
                self.exits[k] = self.at[k]
                self.arrows.append((P, k))
            else:
                self.lone.append(centre)
                self.arrows.append((P, None))

    def _ways_on(self, a: Mapping[str, Any]) -> bool:
        """Whether ways are drawn on an area: a point where ways meet inside it, or a way across it."""
        from shapely.geometry import LineString, Point
        inner = a["poly"].buffer(-EDGE_TOL_PX)
        if inner.is_empty:                          # an area thinner than twice the tolerance: itself
            inner = a["poly"]
        zone = a["poly"].buffer(EDGE_TOL_PX)
        if any(v >= 2 and inner.contains(Point(self.at[k])) for k, v in self.sdeg.items()):
            return True
        for s in self.d.strokes:
            if not zone.contains(Point(self.at[s["ka"]])) and not zone.contains(Point(self.at[s["kb"]])) \
                    and LineString(s["line"]).intersects(inner):
                return True
        return False

    def open_floor(self) -> None:
        """3: which areas are open floor, and each one's doorways and way ends."""
        from shapely.geometry import Point
        d = self.d
        for a in d.areas:
            rooms = a["id"] in d.floors                 # a room whose floor the drawing draws (and not its ways)
            a["open"] = rooms or (a["kind"] in OPEN_KINDS and not self._ways_on(a))      # drawn by outline or fill
            if not a["open"]:
                continue
            zone = a["poly"].buffer(EDGE_TOL_PX)
            mem: List[str] = []
            if rooms:
                mine = {n for e in d.floors.get(a["id"], []) for n in e}
                others = {n for r, edges in d.floors.items() if r != a["id"] for e in edges for n in e}
                for n in sorted(mine):
                    if (n in self.sdeg or n in others or n in self.exits) and zone.contains(Point(d.pos[n])):
                        self.at.setdefault(n, d.pos[n])
                        mem.append(n)
            else:
                for k in sorted(self.at):
                    if (self.sdeg.get(k, 0) == 1 or k in self.exits) and zone.contains(Point(self.at[k])):
                        mem.append(k)
            self.members[a["id"]] = mem

    def area_of(self, p: Sequence[float], but: Optional[str] = None) -> Optional[dict]:
        """The open floor a point lies in, or within ``EDGE_TOL_PX`` of (one holding it first, then the smallest), that
        a way reaches (it has a member); None for none."""
        from shapely.geometry import Point
        P = Point(p)
        inside = [a for a in self.d.areas if a.get("open") and self.members.get(a["id"])
                  and a["id"] != but and a["poly"].distance(P) <= EDGE_TOL_PX]
        return min(inside, key=lambda a: (not a["poly"].contains(P), a["poly"].area, a["id"])) if inside else None

    @staticmethod
    def on_floor(a: Mapping[str, Any], p: Sequence[float]) -> Tuple[float, float]:
        """A point at its drawn edge moved onto the floor: itself inside the floor, else the floor's nearest point
        ``CORNER_PX`` in from its edge."""
        from shapely.geometry import Point
        from shapely.ops import nearest_points
        if a["poly"].contains(Point(p)):
            return (float(p[0]), float(p[1]))
        inner = a["poly"].buffer(-CORNER_PX)
        q = nearest_points(inner if not inner.is_empty else a["poly"], Point(p))[0]
        return (float(q.x), float(q.y))

    def bind_places(self) -> None:
        """5: each thing's place."""
        d = self.d
        reach = REACH_FRAC * d.W
        self.doorways = {k for m in self.members.values() for k in m}
        for t in sorted(d.things):
            th = d.things[t]
            got = self._marker(t, th) if th["marker"] else None
            if got is None and th["area"]:
                got = self._own_floor(t, th["area"])
            if got is None and not th["area"]:
                got = self._way_ends(th["shape"])
            if got is None:
                got = self._inside(t, th["shape"], th["area"])
            if got is None:
                got = self._nearest(t, th["shape"], reach)
            self.places.append({"target": t, "names": th["names"], **got})

    def _own_floor(self, t: str, aid: str) -> Optional[dict]:
        a = next(a for a in self.d.areas if a["id"] == aid)
        if not (a.get("open") and self.members.get(aid)):
            return None
        free = self.d.free(a)
        key = f"place:{t}"
        self.at[key] = _point_of(free if not free.is_empty else a["poly"])
        self.members[aid].append(key)
        return {"nodes": [key], "rule": "own floor", "dist_px": 0.0, "area": aid}

    def _key_near(self, p: Sequence[float], tol: float) -> Optional[str]:
        best = min(((_dist(self.at[k], p), k) for k in self.at if not k.startswith("place:")), default=None)
        return best[1] if best is not None and best[0] <= tol else None

    def _split(self, t: str, si: int, i: int, tt: float) -> str:
        """The key of the point (segment i, t) of stroke si: a point of the text within a pixel, else a new one."""
        s = self.d.strokes[si]
        p = _at(s["line"], i, tt)
        k = self._key_near(p, 1.0)
        if k is not None:
            return k
        for x in s["splits"]:
            if _dist(x["p"], p) <= 1.0:
                return x["key"]
        key = f"place:{t}"
        self.at[key] = p
        s["splits"].append({"key": key, "i": i, "t": tt, "p": p})
        return key

    def _marker(self, t: str, th: dict) -> Optional[dict]:
        (c, r) = th["marker"]
        k = self._key_near(c, r + JOIN_PX)
        if k is not None:
            return {"nodes": [k], "rule": "marker", "dist_px": _dist(self.at[k], c)}
        best = min(((_project(s["line"], c), si) for si, s in enumerate(self.d.strokes)), default=None)
        if best is not None and best[0][0] <= r:
            (dd, i, tt), si = best
            return {"nodes": [self._split(t, si, i, tt)], "rule": "marker", "dist_px": dd}
        area = self.area_of(c)
        if area is not None:
            key = f"place:{t}"
            self.at[key] = self.on_floor(area, c)
            self.members[area["id"]].append(key)
            return {"nodes": [key], "rule": "marker", "dist_px": _dist(self.at[key], c), "area": area["id"]}
        return None

    def _way_ends(self, shape) -> Optional[dict]:
        from shapely.geometry import Point
        ends = []
        for k in sorted(self.sdeg):
            if self.sdeg[k] != 1 or k in self.exits or k in self.doorways:
                continue
            dd = shape.distance(Point(self.inked[k]))
            if dd <= END_TOL_PX:
                ends.append((dd, k))
        if not ends:
            return None
        return {"nodes": sorted(k for _, k in ends), "rule": "way end", "dist_px": min(x[0] for x in ends)}

    def _inside(self, t: str, shape, own: Optional[str]) -> Optional[dict]:
        p = _point_of(shape)
        area = self.area_of(p, but=own)
        if area is None:
            return None
        key = f"place:{t}"
        self.at[key] = self.on_floor(area, p)
        self.members[area["id"]].append(key)
        return {"nodes": [key], "rule": "inside", "dist_px": _dist(self.at[key], p), "area": area["id"]}

    def _nearest(self, t: str, shape, reach: float) -> dict:
        """5 (ii): the nearest point of the drawn ways that the mark reaches by a straight line crossing no barrier's
        ink; every way cut off: the nearest regardless; farther than ``reach``: apart."""
        d = self.d
        found = nearest_way_point(d, [s["line"] for s in d.strokes], shape, exclude=(t,))
        if found is None:
            return self._apart(t, shape, math.inf)
        seen, first = found
        if seen is not None:
            dd, si, i, tt = seen
            if dd > reach:
                return self._apart(t, shape, dd)
            return {"nodes": [self._split(t, si, i, tt)], "rule": "on way" if dd <= 1e-9 else "nearest",
                    "dist_px": dd}
        dd, si, i, tt = first
        if dd > reach:
            return self._apart(t, shape, dd)
        return {"nodes": [self._split(t, si, i, tt)], "rule": "cut off", "dist_px": dd}

    def _apart(self, t: str, shape, dd: float) -> dict:
        key = f"place:{t}"
        self.at[key] = _point_of(shape)
        return {"nodes": [key], "rule": "apart", "dist_px": dd}


def nearest_way_point(d: _Drawing, lines: Sequence[Sequence[Sequence[float]]], shape, exclude=(),
                      step: float = SAMPLE_PX, clear=None):
    """5 (ii)'s search: ((distance, line, segment, t) of the nearest point of the drawn lines a straight line from
    ``shape`` reaches crossing no barrier's ink, or None; the same of the nearest point regardless). A line that runs
    across the shape: distance 0, at the point of the lines inside the shape nearest the mark's own point (exact).
    Else the lines are sampled every ``step`` px; ties (within half a pixel) go to the point nearest the mark's own
    point. None for no line at all. ``clear(a, b)``: whether the line from the shape's point a to the lines' point b
    is clear (``_Drawing.clear`` with ``exclude`` unless given)."""
    import numpy as np
    import shapely
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points
    centre = Point(_point_of(shape))
    across = None
    for si, line in enumerate(lines):
        if len(line) >= 2 and LineString(line).intersects(shape):
            q = nearest_points(LineString(line).intersection(shape), centre)[0]
            if across is None or q.distance(centre) < across[0] - 1e-9:
                across = (q.distance(centre), si, (q.x, q.y))
    if across is not None:
        _, si, q = across
        _, i, tt = _project(lines[si], q)
        return (0.0, si, i, tt), (0.0, si, i, tt)
    cand = []
    for si, line in enumerate(lines):
        for i in range(len(line) - 1):
            n = max(1, int(math.ceil(_dist(line[i], line[i + 1]) / step)))
            last = i == len(line) - 2
            cand += [(si, i, j / n) for j in range(n + (1 if last else 0))]
    if not cand:
        return None
    pts = np.array([_at(lines[si], i, tt) for si, i, tt in cand])
    dist = shapely.distance(shape, shapely.points(pts))
    cx, cy = _point_of(shape)
    order = sorted(range(len(cand)), key=lambda q: (round(float(dist[q]) * 2.0) / 2.0,
                                                    math.hypot(pts[q][0] - cx, pts[q][1] - cy), q))
    seen = None
    for q in order:
        if dist[q] <= 1e-9:
            seen = q
            break
        a = nearest_points(shape, Point(pts[q]))[0]
        if (clear((a.x, a.y), (float(pts[q][0]), float(pts[q][1]))) if clear is not None
                else d.clear((a.x, a.y), (float(pts[q][0]), float(pts[q][1])), exclude=exclude)):
            seen = q
            break

    def rec(q):
        return (float(dist[q]),) + cand[q]
    return (rec(seen) if seen is not None else None, rec(order[0]))


def _chains(keep: set, pieces: List[dict]) -> Tuple[set, List[tuple]]:
    """The pieces joined into chains between kept points; a closed loop of carrying points only keeps its first
    point (by key)."""
    keep = set(keep)
    inc: Dict[str, List[int]] = {}
    for i, e in enumerate(pieces):
        inc.setdefault(e["u"], []).append(i)
        inc.setdefault(e["v"], []).append(i)
    while True:
        used = [False] * len(pieces)
        chains = []
        for s0 in sorted(keep):
            for i in inc.get(s0, []):
                if used[i]:
                    continue
                line, n, j = [], s0, i
                while True:
                    used[j] = True
                    e = pieces[j]
                    pts = e["pts"] if e["u"] == n else e["pts"][::-1]
                    nxt = e["v"] if e["u"] == n else e["u"]
                    line += list(pts) if not line else list(pts[1:])
                    n = nxt
                    if n in keep:
                        break
                    nxt_e = [k for k in inc[n] if not used[k]]
                    if not nxt_e:
                        break
                    j = nxt_e[0]
                chains.append((s0, n, pieces[i]["kind"], line))
        if all(used):
            return keep, chains
        keep.add(min(e["u"] for i, e in enumerate(pieces) if not used[i]))


def floor_corners(d: _Drawing, a: Mapping[str, Any]) -> List[Tuple[float, float]]:
    """3: an open floor's inner corners: the corners of its inside less every barrier's ink (``CORNER_PX`` in from the
    ink, simplified by ``SIMPLIFY_PX``) that turn into the floor, where a line across it may turn."""
    from shapely.geometry.polygon import orient
    free = d.free(a).buffer(-CORNER_PX).simplify(SIMPLIFY_PX)
    out = []
    for P in getattr(free, "geoms", [free]):
        if P.is_empty or P.geom_type != "Polygon":
            continue
        P = orient(P, 1.0)
        for ring in [P.exterior, *P.interiors]:
            c = list(ring.coords)[:-1]
            for i in range(len(c)):
                p0, p1, p2 = c[i - 1], c[i], c[(i + 1) % len(c)]
                if (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]) < -1e-9:
                    out.append((float(p1[0]), float(p1[1])))
    return out


def _across(T: _Text, a: Mapping[str, Any], place_of: Mapping[str, str]) -> List[Tuple[str, str]]:
    """3: the lines across an open floor (``_floor_lines``). Returns the listed lines' straight pieces (key, key), each
    once; the corners they turn at enter the text's points."""
    mem = set(T.members.get(a["id"], []))
    keys, pts, m, listed = _floor_lines(T.d, a, {k: T.at[k] for k in mem}, place_of)
    links = {piece for _, _, pieces in listed for piece in pieces}
    for i, j in links:
        for k in (i, j):
            if k >= m:
                T.at[keys[k]] = pts[k]
    return [(keys[i], keys[j]) for i, j in sorted(links)]


def _floor_lines(d: _Drawing, a: Mapping[str, Any], at: Mapping[str, Tuple[float, float]],
                 place_of: Mapping[str, str], bare: Iterable[str] = ()
                 ) -> Tuple[List[str], List[Tuple[float, float]], int, List[tuple]]:
    """3: the lines across an open floor between its members ``at`` ({key: point}). Every two members' line: the
    shortest line between them that stays inside it and crosses no barrier's ink, straight or turning at its inner
    corners (``floor_corners``; a line turns at corners only, never at another member). The lines in order of length
    (ties by the two members' keys); a line is listed only if the lines already listed give no route between its
    members within ``LINK_STRETCH`` of its length (a route along listed lines may pass other members and corners).
    Returns (keys, pts, m, listed): the members' keys in order and then the floor's corners' keys, their points, the
    number of members, and the listed lines in the order they were listed, (s, t, pieces): s < t index keys, pieces
    the line's straight pieces from s to t, each (i, j) with i < j. A line may meet ink within ``CLEAR_PX`` of a
    member's end (an opening, a mark), but not of a member named in ``bare`` (a point on free floor: ``place_points``)
    nor of a corner."""
    import heapq
    from shapely.geometry import LineString
    from shapely.prepared import prep
    mem = sorted(at)
    if len(mem) < 2:
        return mem, [at[k] for k in mem], len(mem), []
    zone = prep(a["poly"].buffer(EDGE_TOL_PX))
    corners = floor_corners(d, a)
    keys = mem + [f"corner:{a['id']}:{i}" for i in range(len(corners))]
    pts = [at[k] for k in mem] + corners
    m = len(mem)
    bare = set(bare)
    adj: List[List[Tuple[int, float]]] = [[] for _ in keys]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            p, q = pts[i], pts[j]
            if _dist(p, q) < 1e-6 or not zone.covers(LineString([p, q])):
                continue
            if not d.clear(p, q, exclude=(place_of.get(keys[i]), place_of.get(keys[j])),
                           ca=CLEAR_PX if i < m and keys[i] not in bare else 0.0,
                           cb=CLEAR_PX if j < m and keys[j] not in bare else 0.0):
                continue
            adj[i].append((j, _dist(p, q)))
            adj[j].append((i, _dist(p, q)))
    lines = []                                   # (length, s, t, pieces): every two members' line
    for s in range(m):
        best, prev, heap = {s: 0.0}, {}, [(0.0, s)]
        while heap:
            dd, i = heapq.heappop(heap)
            if dd > best.get(i, math.inf) or (i != s and i < m):
                continue
            for j, w in adj[i]:
                if dd + w < best.get(j, math.inf) - 1e-9:
                    best[j], prev[j] = dd + w, i
                    heapq.heappush(heap, (dd + w, j))
        for t in range(s + 1, m):
            if t not in best:
                continue
            pieces, j = [], t
            while j != s:
                pieces.append((min(j, prev[j]), max(j, prev[j])))
                j = prev[j]
            lines.append((round(best[t], 6), keys[s], keys[t], s, t, pieces[::-1]))
    lines.sort(key=lambda x: x[:3])
    links: set = set()
    graph: Dict[int, Dict[int, float]] = {}
    listed = []
    for length, _, _, s, t, pieces in lines:
        if _route_within(graph, s, t, LINK_STRETCH * length):
            continue
        listed.append((s, t, pieces))
        for i, j in pieces:
            if (i, j) not in links:
                links.add((i, j))
                w = _dist(pts[i], pts[j])
                graph.setdefault(i, {})[j] = w
                graph.setdefault(j, {})[i] = w
    return keys, pts, m, listed


def _route_within(graph: Mapping[Any, Mapping[Any, float]], s: Any, t: Any, limit: float) -> bool:
    """Whether ``graph`` ({node: {node: length}}) joins s to t by a route no longer than ``limit``."""
    import heapq
    best, heap = {s: 0.0}, [(0.0, s)]
    while heap:
        dd, i = heapq.heappop(heap)
        if i == t:
            return True
        if dd > best.get(i, math.inf):
            continue
        for j, w in graph.get(i, {}).items():
            if dd + w <= limit + 1e-9 and dd + w < best.get(j, math.inf) - 1e-12:
                best[j] = dd + w
                heapq.heappush(heap, (dd + w, j))
    return False


def _edges(T: _Text) -> Tuple[Dict[str, Tuple[float, float]], List[dict]]:
    """1, 3, 4: the text's points and edges: the strokes in chains with their bends, the open floors' straight links
    and the unjoined ends' links."""
    from shapely.geometry import LineString
    d = T.d
    required = set(T.exits) | {k for p in T.places for k in p["nodes"]} | {k for m in T.members.values() for k in m}
    pieces = []
    for s in d.strokes:
        cuts = sorted(s["splits"], key=lambda x: (x["i"], x["t"]))
        lines, keys, cur, idx = [], [s["ka"]], [s["line"][0]], 0
        for i in range(len(s["line"]) - 1):
            while idx < len(cuts) and cuts[idx]["i"] == i:
                cur.append(cuts[idx]["p"])
                lines.append(cur)
                keys.append(cuts[idx]["key"])
                cur = [cuts[idx]["p"]]
                idx += 1
            cur.append(s["line"][i + 1])
        lines.append(cur)
        keys.append(s["kb"])
        for (a, b), pts in zip(zip(keys, keys[1:]), lines):
            pieces.append({"u": a, "v": b, "pts": pts, "kind": s["kind"]})
    deg: Dict[str, int] = {}
    kinds: Dict[str, set] = {}
    for e in pieces:
        for n in (e["u"], e["v"]):
            deg[n] = deg.get(n, 0) + 1
            kinds.setdefault(n, set()).add(e["kind"])
    keep = {n for n in deg if deg[n] != 2 or len(kinds[n]) > 1} | (required & set(deg))
    keep, chains = _chains(keep, pieces)
    nodes = {n: T.at[n] for n in keep}
    out = []
    joined = set()
    for s0, t0, kind, line in chains:
        idx = _dp(line, BEND_TOL_PX)
        names = [s0]
        for k in idx[1:-1]:
            bid = f"bend:{s0}:{t0}:{len(out)}:{k}"
            nodes[bid] = (line[k][0], line[k][1])
            names.append(bid)
        names.append(t0)
        for a, b, i0, i1 in zip(names, names[1:], idx, idx[1:]):
            out.append({"u": a, "v": b, "kind": kind, "pts": line[i0:i1 + 1], "why": "stroke", "status": "supported",
                        "description": ""})
        joined.add(frozenset((s0, t0)))
    place_of = {k: p["target"] for p in T.places for k in p["nodes"]}
    linked = set()                      # a piece two floors list is one edge; a drawn way between its two points
    for a in d.areas:                   # does not stand for it (the way is drawn longer than the straight line)
        for ka, kb in _across(T, a, place_of):
            if frozenset((ka, kb)) in linked:
                continue
            pa, pb = T.at[ka], T.at[kb]
            nodes[ka], nodes[kb] = pa, pb
            out.append({"u": ka, "v": kb, "kind": LINK_KIND, "pts": [pa, pb], "why": f"open floor {a['id']}",
                        "status": "supported", "description": ""})
            joined.add(frozenset((ka, kb)))
            linked.add(frozenset((ka, kb)))
    member_of: Dict[str, set] = {}
    for aid, mem in T.members.items():
        for k in mem:
            member_of.setdefault(k, set()).add(aid)
    at_node: Dict[str, List[str]] = {}
    for s in d.strokes:
        for which, key in ((0, s["ka"]), (1, s["kb"])):
            n = s["u"] if which == 0 else s["v"]
            if key != n and not s["cut"][which]:     # an end a cover hides is no end the drawing stops short of
                at_node.setdefault(n, []).append(key)
    for n, ends in sorted(at_node.items()):
        keys = sorted(set(ends) | ({n} if n in T.sdeg else set()))
        for i, ka in enumerate(keys):
            for kb in keys[i + 1:]:
                if member_of.get(ka, set()) & member_of.get(kb, set()):
                    continue                        # both on one open floor: joined there (3)
                pa, pb = T.at[ka], T.at[kb]
                if _dist(pa, pb) > GAP_PX or frozenset((ka, kb)) in joined or not d.clear(pa, pb):
                    continue
                nodes[ka], nodes[kb] = pa, pb
                out.append({"u": ka, "v": kb, "kind": GAP_KIND, "pts": [pa, pb], "why": "unjoined ends",
                            "status": "uncertain", "description": WORDS["edge.gap"]})
                joined.add(frozenset((ka, kb)))
    for p in T.places:
        for k in p["nodes"]:
            nodes[k] = T.at[k]
    for k in T.exits:
        nodes[k] = T.at[k]
    used = {n for e in out for n in (e["u"], e["v"])} | set(place_of) | set(T.exits)
    return {n: xy for n, xy in nodes.items() if n in used}, out


# -- the text ----------------------------------------------------------------------------------------------------------

def _r(v: float, k: int) -> float:
    return round(float(v) + 0.0, k)


def _scale(d: _Drawing) -> Optional[dict]:
    """The drawn scale bar: its words, its metres and its length on the picture (reader px), or None."""
    sb = (d.geo.get("scale") or {}).get("scale_bar")
    if not sb:
        return None
    return {"text": " ".join(sb["words"]), "units": sb["words"][-1], "metres": float(sb["B1_m"]),
            "px": float(sb["px"]) * d.m2r}


def _north(d: _Drawing) -> Optional[float]:
    """The drawn north sign's direction, degrees clockwise from the picture's up, or None when the level draws none:
    the page's own turn (``page_rotation_deg``, which turns the sign with the drawing; the arrow's box as drawn gives the
    same, ``north_from_arrow``)."""
    if not any(it["kind"] == "symbol" and it["source"] in ("north", "compass") for it in d.geo["drawn_items"]):
        return None
    return (-float(d.geo.get("page_rotation_deg") or 0.0)) % 360.0


def north_from_arrow(d: "_Drawing") -> Optional[float]:
    """The north arrow's direction from its box as drawn (a check of ``_north``; None without an arrow): the box's
    ring keeps the arrow's own corners in order, its second corner to its first pointing the way the arrow points
    (any turn of the page, all the way round)."""
    for it in d.geo["drawn_items"]:
        if it["kind"] == "symbol" and it["source"] == "north":
            ring = _rings(it)[0]
            (x1, y1), (x0, y0) = ring[0], ring[1]
            return (math.degrees(math.atan2(x1 - x0, y0 - y1)) + 360.0) % 360.0
    return None


def _build(inp: Mapping[str, Any]):
    """The writer's work on one level: (d, T, nodes, order, nid, es): the drawing, the text being made, its points
    ({key: picture position}), their keys in the text's order and node ids, and its edges in the text's order, each
    (rank of u, rank of v, length px, kind, u, v, pts from u, the edge of ``_edges``); edge ``w<i>`` is the i-th."""
    d = _Drawing(inp)
    T = _Text(d)
    T.bind_exits()
    T.open_floor()
    T.bind_places()
    nodes, edges = _edges(T)
    order = sorted(nodes, key=lambda n: (_r(nodes[n][1] / d.H, POS_DECIMALS), _r(nodes[n][0] / d.W, POS_DECIMALS),
                                         nodes[n][1], nodes[n][0], n))
    nid = {n: f"x{i}" for i, n in enumerate(order, start=1)}
    rank = {n: i for i, n in enumerate(order)}
    es = []
    for e in edges:
        u, v, pts = e["u"], e["v"], e["pts"]
        if rank[u] > rank[v]:
            u, v, pts = v, u, pts[::-1]
        es.append((rank[u], rank[v], _plen(pts), e["kind"], u, v, pts, e))
    es.sort(key=lambda t: t[:4])
    return d, T, nodes, order, nid, es


def _length(d: _Drawing, sc: Optional[dict], px: float) -> dict:
    """An edge's length as the text gives it: metres by the scale bar, else a share of the picture's width."""
    if sc:
        return {"value": max(_r(px * sc["metres"] / sc["px"], M_DECIMALS), 10 ** -M_DECIMALS), "unit": "m",
                "source": "scale_bar"}
    return {"value": max(_r(px / d.W, REL_DECIMALS), 10 ** -REL_DECIMALS), "unit": "relative", "source": "estimated"}


def explain(inp: Mapping[str, Any]) -> dict:
    """The text of one level with the reason of every edge and the binding of every place: {topology, edges: [{id, u,
    v, kind, why, pts}], places: [{target, rule, dist_px, nodes, area, form}], exits, lone_exits}. ``convert`` is its
    topology; ``audit`` proves the rest again from the outside."""
    return _explain(inp)[0]


def _explain(inp: Mapping[str, Any]):
    """``explain``'s result and the writer's work it is made of (``_build``)."""
    built = _build(inp)
    d, T, nodes, order, nid, es = built
    sc = _scale(d)
    deg: Dict[str, int] = {}
    kinds: Dict[str, set] = {}
    for *_, e in es:
        for n in (e["u"], e["v"]):
            deg[n] = deg.get(n, 0) + 1
            kinds.setdefault(n, set()).add(e["kind"])
    names_at: Dict[str, List[str]] = {}
    for p in T.places:
        for k in p["nodes"]:
            names_at.setdefault(k, []).append(p["names"][0])
    openings = {k for m in T.members.values() for k in m}
    out_nodes = []
    for n in order:
        x, y = nodes[n]
        own = sorted(set(names_at.get(n, [])))
        many = deg.get(n, 0) >= 3
        if n in T.exits:
            kind, label = "boundary_exit", WORDS["label.exit"]
        elif own:
            kind, label = "place", own[0]
        elif n in openings:                         # where a way, another room or an exit reaches open floor (3)
            kind, label = "junction" if many else "waypoint", WORDS["label.opening"]
        elif many:
            kind, label = "junction", WORDS["label.junction"]
        elif deg.get(n, 0) <= 1 or (len(kinds.get(n, ())) > 1 and T.sdeg.get(n) == 1):
            kind, label = "waypoint", WORDS["label.way_end"]     # a drawn way's end (an unknown link may go on from it)
        elif len(kinds.get(n, ())) > 1:
            kind, label = "waypoint", WORDS["label.kind_change"]
        else:                                       # a drawn way's turn, a line's turn at a floor's corner
            kind, label = "waypoint", WORDS["label.bend"]
        out_nodes.append({"id": nid[n], "label": label, "kind": kind, "fx": _r(x / d.W, POS_DECIMALS),
                          "fy": _r(y / d.H, POS_DECIMALS), "names": own, "description": "", "visible_landmarks": []})
    out_edges, why = [], []
    for i, (_, _, px, kind, u, v, pts, e) in enumerate(es, start=1):
        out_edges.append({"id": f"w{i}", "u": nid[u], "v": nid[v], "kind": kind, "length": _length(d, sc, px),
                          "status": e["status"], "description": e["description"]})
        why.append({"id": f"w{i}", "u": nid[u], "v": nid[v], "kind": kind, "why": e["why"],
                    "pts": [[round(x, 2), round(y, 2)] for x, y in pts]})
    first = [p["names"][0] for p in T.places]
    dup = {n for n in first if first.count(n) > 1}
    held: Dict[str, int] = {}                       # 5: a node two places are bound to (each by its own rule)
    for p in T.places:
        for k in set(p["nodes"]):
            held[k] = held.get(k, 0) + 1
    mark_xy = {p["target"]: _point_of(d.things[p["target"]]["shape"]) for p in T.places}
    out_places, pwhy = [], []
    for p in sorted(T.places, key=lambda p: (_r(mark_xy[p["target"]][1] / d.H, POS_DECIMALS),
                                             _r(mark_xy[p["target"]][0] / d.W, POS_DECIMALS), p["names"][0],
                                             p["target"])):
        desc = WORDS[RULE_WORDS[p["rule"]]]
        if p["names"][0] in dup or any(held[k] > 1 for k in p["nodes"]):
            mx, my = mark_xy[p["target"]]
            desc += " " + WORDS["place.where"].format(fx=_r(mx / d.W, POS_DECIMALS), fy=_r(my / d.H, POS_DECIMALS))
        ids = sorted({nid[k] for k in p["nodes"]}, key=lambda s: int(s[1:]))
        out_places.append({"name": p["names"][0], "nodes": ids, "description": desc})
        pwhy.append({"target": p["target"], "rule": p["rule"], "dist_px": round(float(p["dist_px"]), 1)
                     if math.isfinite(p["dist_px"]) else None, "nodes": ids, "area": p.get("area"),
                     "form": d.things[p["target"]]["form"]})
    topology = {"schema_version": SCHEMA_VERSION, "map_notes": _notes(d, sc, T, [e for *_, e in es]),
                "nodes": out_nodes, "edges": out_edges, "places": out_places}
    return {"topology": topology, "edges": why, "places": pwhy, "exits": sorted(nid[k] for k in T.exits),
            "lone_exits": len(T.lone)}, built


def convert(inp: Mapping[str, Any]) -> dict:
    """The exact text of one level (module docstring) from its record (``level_inputs``)."""
    return explain(inp)["topology"]


# -- a point placed on the text (the check side: a trip's start) -----------------------------------------------------

START_KEY = "start:"            # place_points: the placed point's key (no key of the writer's begins so)
START_TIE = 0.5                 # place_points: floors this nearly as near (px) a point outside them are each its floor
# START_TIE is named without a _PX ending on purpose: the rule file's test collects every *_PX, *_TOL, ... constant
# into D-drawn.md, whose sha256 is in the drawn step's key. START_TIE is the check side's (place_points) and changes
# no byte of any text (a test writes every level with it set to another value), so it must not move that key.


def place_points(inp: Mapping[str, Any], points: Sequence[Sequence[float]],
                 patch_px: Optional[Sequence[Sequence[float]]] = None) -> List[dict]:
    """Points that are no thing of the drawing (a trip's start, picture px) placed on the level's text by the
    coordinator's rule for starts (W7 report), each alone and without writing it (``convert`` gives the same bytes).
    No line from the point may meet ink at the point's own end (it stands on free floor, it is no boxed mark); at the
    line's far end the writer's own rule stays (an opening or a mark: ``CLEAR_PX``; a way: ``CLEAR_PX``; a floor's
    corner or edge: none). With ``patch_px`` (a silent map's patch, M0's picture px) the text is the silent map's: M0's
    less what ``silent_cut`` takes out (the one rule its text is written by; a refused text places no point: Drawn-
    TextError), and the point is placed as on M0 less the same: no link to a node the patch covers, no line the patch
    takes (inside the closed patch for ``PATCH_OUTLINE_PX`` or more). In order:
    - ``on ink``: the point lies on a barrier's ink. Not joined.
    - ``at patch edge``: the point lies within ``PATCH_OUTLINE_PX`` of the patch's edge, on either side (``dist_px``:
      how far), where a pixel would decide it, as for a node there; ``in patch``: the closed patch covers it, farther
      in. Not joined.
    - ``inside``: on open floor that a way reaches (it has members). Its floor: the one holding the point (two: the
      smaller), else of those within ``EDGE_TOL_PX`` whose nearest point the point reaches by a straight line crossing
      no ink, the nearest (within ``START_TIE`` px of it: each, an open doorway between two). On each, the point is one
      more member at itself, moved onto the floor where outside it (``_Text.on_floor``), joined by the lines rule 3
      would list with it a member: straight, else turning at the floor's corners (``floors``: [{floor, at, dist_px,
      links}], links in the order listed: ``to`` the member's node, ``pts`` from the point, ``length_px``, ``length``
      as the text would give it). No line: not joined.
    - ``on way`` or ``nearest``: else the nearest point of the text's drawn ways that a straight line from the point
      reaches crossing no ink (5 (ii), within ``REACH_FRAC`` of the picture's width): a node within a pixel
      (``nodes``), else the point where it splits an edge (``split``: edge, u, v, u_px, v_px along it).
    - ``cut off`` (ink cuts every way off from the point) or ``apart`` (farther than ``REACH_FRAC``): not joined.
    - ``line at patch edge``: on a silent map, a line of the point's (to its floor, to a way, or a link it would be
      joined by) lies inside the closed patch for less than ``PATCH_OUTLINE_PX`` but some (``dist_px``: the least
      such length), and the point is joined otherwise with such lines taken by the patch than with them left to it:
      decided within the outline's width, as an edge there refuses the text. Not joined. Where the two agree, it is
      placed as with them taken.
    Each: {rule, joined, at, dist_px, floor (the first floor's id, ``inside``), floors, nodes, split}."""
    from shapely.geometry import Point
    removed: set = set()
    hidden: set = set()
    patch = None
    if patch_px is None:
        built = _build(inp)
    else:
        m0, built = _explain(inp)
        cut = silent_cut(inp, patch_px, built, m0)          # the silent text's own rule, not a second copy of it
        if cut["problems"]:
            raise DrawnTextError(f"the silent map's text is not made, so no point is placed on it: "
                                 f"{'; '.join(cut['problems'])}")
        if [e["id"] for e in m0["edges"]] != [f"w{x + 1}" for x in range(len(built[5]))]:
            raise DrawnTextError("the text's edges are not the writer's, in its order")
        removed, hidden, patch = set(cut["edges"]), set(cut["nodes"]), _patch(patch_px)
    d, T, nodes, order, nid, es = built
    sc = _scale(d)
    reach = REACH_FRAC * d.W
    place_of = {k: p["target"] for p in T.places for k in p["nodes"]}
    band: List[float] = []                  # the point's lines inside the closed patch for less than PATCH_OUTLINE_PX
    mode = {"strict": True}

    def taken(line) -> bool:
        """Whether the patch takes the point's own line, as it takes the text's edges (``silent_inside``): inside the
        closed patch for ``PATCH_OUTLINE_PX`` or more, yes; for less but some (noted in ``band``), yes when strict,
        no when not: the point is placed both ways and refused when the two differ (nothing decided in that band)."""
        if patch is None:
            return False
        inside = silent_inside({"pts": line}, patch_px)
        if 1e-9 < inside < PATCH_OUTLINE_PX:
            band.append(inside)
            return mode["strict"]
        return inside > 1e-9

    def clear(a, b, cb=CLEAR_PX) -> bool:
        return d.clear(a, b, ca=0.0, cb=cb) and not taken([a, b])

    ways = [x for x, e in enumerate(es) if e[7]["why"] == "stroke" and f"w{x + 1}" not in removed]
    floors = [a for a in d.areas if a.get("open") and T.members.get(a["id"])]
    if d._tree is None and d.barriers:
        from shapely.strtree import STRtree
        d._tree = STRtree([x["geom"] for x in d.barriers])

    def one(p) -> dict:
        P = Point(p)
        got = {"rule": None, "joined": False, "at": None, "dist_px": None, "floor": None, "floors": [], "nodes": [],
               "split": None}
        if d.barriers and len(d._tree.query(P, predicate="intersects")):
            got.update(rule="on ink", at=list(p), dist_px=0.0)
            return got
        if patch is not None and patch.exterior.distance(P) <= PATCH_OUTLINE_PX:
            got.update(rule="at patch edge", at=list(p), dist_px=patch.exterior.distance(P))
            return got
        if patch is not None and patch.covers(P):
            got.update(rule="in patch", at=list(p), dist_px=0.0)
            return got
        held = [a for a in floors if a["poly"].contains(P)]
        if held:
            mine = [min(held, key=lambda a: (a["poly"].area, a["id"]))]
        else:
            near = []
            for a in floors:
                dd = a["poly"].distance(P)
                if dd <= EDGE_TOL_PX:
                    from shapely.ops import nearest_points
                    q = nearest_points(a["poly"], P)[0]
                    if clear(p, (q.x, q.y), cb=0.0):
                        near.append((dd, a["id"], a))
            near.sort(key=lambda x: x[:2])
            mine = [a for dd, _, a in near if dd <= near[0][0] + START_TIE]
        if mine:
            for a in mine:
                q = T.on_floor(a, p)
                at = {k: T.at[k] for k in set(T.members[a["id"]])}
                at[START_KEY] = q
                keys, pts, m, listed = _floor_lines(d, a, at, place_of, bare=(START_KEY,))
                s0 = keys.index(START_KEY)
                links = []
                for s, t, pieces in listed:
                    if s0 not in (s, t):
                        continue
                    idx = [s0]
                    for i, j in (pieces if s == s0 else pieces[::-1]):
                        idx.append(j if i == idx[-1] else i)
                    line = [list(pts[k]) for k in idx]
                    to = nid.get(keys[idx[-1]])
                    if to is None or to in hidden or taken(line):     # no node of the text; the patch takes it
                        continue
                    links.append({"to": to, "pts": line, "length_px": _plen(line),
                                  "length": _length(d, sc, _plen(line))})
                got["floors"].append({"floor": a["id"], "at": list(q), "dist_px": _dist(q, p), "links": links})
            first = got["floors"][0]
            got.update(rule="inside", joined=any(f["links"] for f in got["floors"]), at=first["at"],
                       dist_px=first["dist_px"], floor=first["floor"])
            return got
        found = nearest_way_point(d, [es[x][6] for x in ways], P, clear=clear) if ways else None
        if found is None:
            got.update(rule="apart", dist_px=math.inf)
            return got
        seen, first = found
        dd, si, i, tt = seen if seen is not None else first
        pts = es[ways[si]][6]
        q = _at(pts, i, tt)
        rule = "apart" if dd > reach else "cut off" if seen is None else "on way" if dd <= 1e-9 else "nearest"
        got.update(rule=rule, joined=rule in ("on way", "nearest"), at=list(q), dist_px=dd)
        if got["joined"]:
            px, u, v = es[ways[si]][2], es[ways[si]][4], es[ways[si]][5]
            to_u = _plen(pts[:i + 1]) + (tt * _dist(pts[i], pts[i + 1]) if i + 1 < len(pts) else 0.0)
            if nid[u] in hidden or nid[v] in hidden:          # never: an edge kept keeps its ends
                raise DrawnTextError(f"edge w{ways[si] + 1} is kept with an end the patch covers")
            if min(to_u, px - to_u) <= 1.0:
                got["nodes"] = [nid[u] if to_u <= px - to_u else nid[v]]
            else:
                got["split"] = {"edge": f"w{ways[si] + 1}", "u": nid[u], "v": nid[v], "u_px": to_u, "v_px": px - to_u}
        return got

    def joins(g) -> tuple:
        """Where a placement joins the text: its rule, its floors' links' nodes, its node, its split edge."""
        return (g["rule"], g["joined"], tuple((f["floor"], tuple(sorted(x["to"] for x in f["links"])))
                                              for f in g["floors"]), tuple(g["nodes"]),
                (g["split"] or {}).get("edge"))

    out = []
    for p in points:
        p = (float(p[0]), float(p[1]))
        band.clear()
        mode["strict"] = True
        got = one(p)
        if band:                              # a line of the point's lies inside the closed patch for less than 2 px
            seen = min(band)
            mode["strict"] = False
            other = one(p)
            mode["strict"] = True
            if joins(other) != joins(got):
                got = {"rule": "line at patch edge", "joined": False, "at": list(p), "dist_px": seen, "floor": None,
                       "floors": [], "nodes": [], "split": None}
        out.append(got)
    return out


def _notes(d: _Drawing, sc: Optional[dict], T: _Text, edges: List[dict]) -> dict:
    geo = d.geo
    wobble = float((geo.get("params") or {}).get("stroke_wobble_px") or 0.0)
    legend = list(geo.get("legend") or [])
    if sc and d.level == "L0":
        style = WORDS["style.top_view"]
    elif sc:
        style = WORDS["style.plan"]
    elif wobble > 0:
        style = WORDS["style.sketch"]
    else:
        style = WORDS["style.illustrated"]
    if any(e["why"].startswith("open floor") for e in edges):
        style += " " + WORDS["style.open_floor"]
    north = _north(d)
    numbered = {th["number"] for th in d.things.values() if th.get("number")}
    items = []
    for k, text in enumerate(legend, start=1):
        text = " ".join(str(text).split())
        items.append(WORDS["legend.numbered"].format(number=k, text=text) if k in numbered else text)
    n_exits = len(T.exits)
    frame = (WORDS["exits.many"].format(n=n_exits) if n_exits > 1 else WORDS["exits.one"] if n_exits
             else WORDS["exits.none"])
    if T.lone:
        where = "; ".join(WORDS["at"].format(fx=_r(x / d.W, POS_DECIMALS), fy=_r(y / d.H, POS_DECIMALS))
                          for x, y in sorted(T.lone, key=lambda p: (p[1], p[0])))
        n = len(T.lone)
        frame += " " + (WORDS["exits.lone_many"].format(n=n, where=where) if n > 1
                        else WORDS["exits.lone_one"].format(where=where))
    warn = []
    if not sc:
        warn.append(WORDS["warn.not_to_scale"])
        if float((geo.get("params") or {}).get("landmark_enlarge") or 1.0) > 1.0:
            warn.append(WORDS["warn.enlarged"])
    stubs = sum(1 for it in geo["drawn_items"] if it["kind"] == "symbol" and str(it.get("note")).startswith("stub:"))
    out = {"style": style,
           "scale_bar": ({"present": True, "text": sc["text"], "units": sc["units"],
                          "meters_per_image_width": _r(d.W * sc["metres"] / sc["px"], 1)} if sc else
                         {"present": False, "text": None, "units": None, "meters_per_image_width": None}),
           "north_arrow": ({"present": True, "direction_deg_cw_from_image_up": round(north) % 360}
                           if north is not None else {"present": False, "direction_deg_cw_from_image_up": None}),
           "legend_items": items, "frame_semantics": frame, "floors": [], "distortion_warnings": warn}
    if stubs:
        out["other"] = WORDS["other.stubs"].format(n=stubs) if stubs > 1 else WORDS["other.stub_one"]
    return out


def text_bytes(topology: Mapping[str, Any]) -> bytes:
    """The stored form of a text: the parse cache's (``mapnav_toolkit.map_parse.topology_bytes``)."""
    from mapnav_toolkit.map_parse import topology_bytes
    return topology_bytes(topology)



# -- the check from the outside (``audit``): every edge's reason and every place's rule proved again ----------------------

CHECK_TOL_PX = BEND_TOL_PX + 2.0        # a text edge called a drawn way lies this close to the drawn line (bends, rounding)
INK_TOL = 48                            # a pixel within this of an ink's colour (the most of R, G, B) is of that ink
WAY_INK_SHARE = 0.9                     # an edge called a drawn way: this share of its points at least has way ink near
BARRIER_INK_SHARE = 0.5                 # a barrier of the marks file: this share of its pixels at least is its ink
BLANK_END_PX = 3.0                      # unjoined ends: their link's pixels are tested but this near its ends
STEP_PX = 1.0                           # the brute-force search of 5 (ii) samples the drawn lines this densely
COVER_PX = 2.0                          # a point this close to a drawn item lies under it (or at it)
RUN_PX = 3                              # a straight link crosses a barrier's ink where this many pixels in a row are it
PATCH_OUTLINE_PX = 2.0                  # a silent map's patch decides nothing nearer its edge than this
# The runs of pixels the audit's colour test takes for a barrier's ink on an open-floor link where the record draws no
# barrier, each listed on the coordinator's ruling (w111, 18 Dec) and held by a test to its picture: {(the picture's
# sha256, the link's id): its pixels}. The audit leaves out exactly those pixels of that link on that picture and
# needs every one of them found; any other run on any link is a problem as before.
INK_RUN_ROWS = {("e1897f1636808639f48574ae4970351ac94b0965ad2aba0f22c31ecdb2cbcef2", "w111"):       # N02 L0's picture
                ((1171, 1002), (1171, 1003), (1171, 1004), (1171, 1005))}
VIS_STEP_PX = 2.0                       # 3: a barrier not recorded is admitted by its outline's visibility, tested this often,
VIS_IN_PX = 2.0                         # ... the drawn outline: its pixels this near the point, on or inside it
VIS_OUT_PX = 3.0                        # ... the floor's colour around it: its pixels from this far outside it
VIS_FLOOR_PX = 6.0                      # ... to this far, and this near the point
VIS_DIFF = 32                           # ... visible where the two differ by this at least (the most of R, G, B)
VIS_SHARE = 0.6                         # ... admitted where visible over this share of its outline at least
PAPER_SHARE = 0.005                     # a colour this share of the picture's pixels at least is one it is drawn in
NAMED_TOL = 4                           # ... unless this near an ink the record names (then it is that ink)
PANELS = ("title", "legend", "note", "north", "compass")   # the georef's symbols that are panels drawn over the map


def _hex(ink: Any) -> Optional[Tuple[int, int, int]]:
    if not isinstance(ink, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", ink):
        return None
    return (int(ink[1:3], 16), int(ink[3:5], 16), int(ink[5:7], 16))


class _Pixels:
    """The picture's pixels: a mask per set of inks, with an integral image for counts in a window."""

    def __init__(self, path: str | Path):
        import numpy as np
        from PIL import Image
        self.rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
        self.H, self.W = self.rgb.shape[:2]
        self._masks: Dict[Tuple[Tuple[int, int, int], ...], Any] = {}

    def mask(self, inks: Iterable[Tuple[int, int, int]]):
        import numpy as np
        key = tuple(sorted(set(inks)))
        if key not in self._masks:
            m = np.zeros(self.rgb.shape[:2], dtype=bool)
            for c in key:
                m |= np.abs(self.rgb - np.array(c, dtype=np.int16)).max(axis=2) <= INK_TOL
            sat = np.zeros((self.H + 1, self.W + 1), dtype=np.int64)
            sat[1:, 1:] = m.astype(np.int64).cumsum(0).cumsum(1)
            self._masks[key] = (m, sat)
        return self._masks[key]

    def near(self, inks, p: Sequence[float], r: float) -> bool:
        """Whether a pixel of ``inks`` lies in the square of half side ``r`` around p."""
        _, sat = self.mask(inks)
        x0, y0 = max(0, int(math.floor(p[0] - r))), max(0, int(math.floor(p[1] - r)))
        x1, y1 = min(self.W, int(math.ceil(p[0] + r)) + 1), min(self.H, int(math.ceil(p[1] + r)) + 1)
        return x1 > x0 and y1 > y0 and bool(sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0] > 0)

    def nearest(self, palette: Iterable[Tuple[int, int, int]], targets: Iterable[Tuple[int, int, int]]):
        """The pixels whose nearest colour of ``palette`` (the most of R, G, B; a tie goes to ``targets``) is one of
        ``targets`` and within ``INK_TOL`` of it: a boolean array [y, x]."""
        import numpy as np
        pal, tg = sorted(set(palette) | set(targets)), set(targets)
        key = ("nearest", tuple(pal), tuple(sorted(tg)))
        if key not in self._masks:
            best = np.full(self.rgb.shape[:2], 10 ** 4, dtype=np.int16)
            hit = np.zeros(self.rgb.shape[:2], dtype=bool)
            for c in sorted(pal, key=lambda c: c in tg):         # the targets last: a tie goes to them
                dist = np.abs(self.rgb - np.array(c, dtype=np.int16)).max(axis=2)
                closer = dist <= best if c in tg else dist < best
                best = np.where(closer, dist, best)
                hit = np.where(closer, c in tg, hit)
            self._masks[key] = (hit & (best <= INK_TOL), None)
        return self._masks[key][0]

    def common(self, share: float) -> List[Tuple[int, int, int]]:
        """The colours that make at least ``share`` of the picture's pixels (its paper, floors and fills)."""
        import numpy as np
        packed = (self.rgb[..., 0].astype(np.int32) << 16) | (self.rgb[..., 1].astype(np.int32) << 8) | self.rgb[..., 2]
        vals, counts = np.unique(packed.ravel(), return_counts=True)
        keep = vals[counts >= share * packed.size]
        return [(int(v) >> 16, (int(v) >> 8) & 255, int(v) & 255) for v in keep]

    def share_inside(self, c: Tuple[int, int, int], mask) -> float:
        """The share of the pixels of exactly colour ``c`` that lie in ``mask``."""
        import numpy as np
        m = np.all(self.rgb == np.array(c, dtype=np.int16), axis=2)
        n = int(m.sum())
        return float((m & mask).sum()) / n if n else 0.0

    def at(self, inks, p: Sequence[float]) -> bool:
        m, _ = self.mask(inks)
        x, y = int(round(p[0])), int(round(p[1]))
        return bool(0 <= x < self.W and 0 <= y < self.H and m[y, x])


def _mask(geom, W: int, H: int, grow: float):
    """The picture's pixels within ``grow`` (in x and in y) of a shape: a boolean array [y, x]; all False for None.
    Each polygon is drawn with its own holes cleared, on its own, and the polygons are joined: a polygon that lies in
    another's hole stays drawn."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("L", (W, H), 0)
    if geom is not None:
        for poly in getattr(geom, "geoms", [geom]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            bx0, by0, bx1, by1 = poly.bounds
            x0, y0 = max(0, int(math.floor(bx0)) - 1), max(0, int(math.floor(by0)) - 1)
            x1, y1 = min(W, int(math.ceil(bx1)) + 2), min(H, int(math.ceil(by1)) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            one = Image.new("L", (x1 - x0, y1 - y0), 0)
            dr = ImageDraw.Draw(one)
            dr.polygon([(x - x0, y - y0) for x, y in poly.exterior.coords], fill=255)
            for hole in poly.interiors:
                dr.polygon([(x - x0, y - y0) for x, y in hole.coords], fill=0)
            im.paste(255, (x0, y0), one)
        if grow > 0:
            im = im.filter(ImageFilter.MaxFilter(2 * int(math.ceil(grow)) + 1))
    return np.asarray(im) > 0


def visible_share(pix: "_Pixels", geom) -> float:
    """3: how much of a barrier's recorded outline the picture visibly draws: at a point every ``VIS_STEP_PX`` along
    its rings, its pixels within ``VIS_IN_PX`` of the point (on or inside the outline, grown by a pixel) against the
    median colour of the floor around it (its pixels ``VIS_OUT_PX`` to ``VIS_FLOOR_PX`` outside it and within
    ``VIS_FLOOR_PX`` of the point): visible where one of them differs from the floor by ``VIS_DIFF`` at least (the
    most of R, G, B). The share of its points visible; an outline the picture does not draw is near 0."""
    import numpy as np
    H, W = pix.rgb.shape[:2]
    inside = _mask(geom.buffer(1.0), W, H, 0)
    floor = _mask(geom.buffer(VIS_FLOOR_PX), W, H, 0) & ~_mask(geom.buffer(VIS_OUT_PX), W, H, 0)
    r = int(math.ceil(VIS_FLOOR_PX))
    seen = total = 0
    for poly in getattr(geom, "geoms", [geom]):
        for ring in [poly.exterior, *poly.interiors]:
            n = max(1, int(ring.length // VIS_STEP_PX))
            for k in range(n):
                q = ring.interpolate(k * ring.length / n)
                x, y = int(round(q.x)), int(round(q.y))
                x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(W, x + r + 1), min(H, y + r + 1)
                total += 1
                if x1 <= x0 or y1 <= y0:
                    continue
                ys, xs = np.mgrid[y0:y1, x0:x1]
                d2 = (xs + 0.5 - q.x) ** 2 + (ys + 0.5 - q.y) ** 2
                ins = inside[y0:y1, x0:x1] & (d2 <= VIS_IN_PX ** 2)
                out = floor[y0:y1, x0:x1] & (d2 <= VIS_FLOOR_PX ** 2)
                if not ins.any() or not out.any():
                    continue
                win = pix.rgb[y0:y1, x0:x1].astype(float)
                around = np.median(win[out], axis=0)
                seen += int(np.abs(win[ins] - around).max() >= VIS_DIFF)
    return round(seen / total, 3) if total else 0.0


def _hit(mask, p: Sequence[float]) -> bool:
    x, y = int(round(p[0])), int(round(p[1]))
    return bool(0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x])


def _along(a: Sequence[float], b: Sequence[float], step: float, skip_a: float = 0.0,
           skip_b: float = 0.0) -> List[Tuple[float, float]]:
    """Points of the segment a-b every ``step`` or less, but within ``skip_a`` of a and ``skip_b`` of b."""
    L = _dist(a, b)
    if L < 1e-9 or L <= skip_a + skip_b:
        return [] if L > 1e-9 else [(float(a[0]), float(a[1]))]
    n = max(1, int(math.ceil((L - skip_a - skip_b) / step)))
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            for t in ((skip_a + (L - skip_a - skip_b) * i / n) / L for i in range(n + 1))]


class _Raw:
    """The level's drawing read again from the record for ``audit``, without ``convert``'s help: its lines (each
    from its u end, less what the covers hide), their inked ends with their keys (a node where the ink meets it within
    ``JOIN_PX``, an end at a cover's edge, else an end of its own) and degrees, the rooms' floors, the exits at arrows,
    the open floors and their members."""

    def __init__(self, d: _Drawing, inp: Mapping[str, Any]):
        from shapely.geometry import LineString, Point
        dg = inp["drawn_graph"]
        self.pos = {n["id"]: (float(n["uv"][0]), float(n["uv"][1])) for n in dg["nodes"]}
        self.lines, self.ends = [], []
        self.floors: Dict[str, set] = {}
        for e in dg["edges"]:
            if str(e.get("drawn_as") or "").startswith("floor of "):
                self.floors.setdefault(str(e["drawn_as"])[len("floor of "):], set()).update((e["u"], e["v"]))
                continue
            pts = [(float(x), float(y)) for x, y in e["polyline_px"]]
            pu, pv = self.pos[e["u"]], self.pos[e["v"]]
            if _dist(pts[0], pu) + _dist(pts[-1], pv) > _dist(pts[0], pv) + _dist(pts[-1], pu):
                pts = pts[::-1]
            st = {"id": e["id"], "u": e["u"], "v": e["v"], "pts": pts, "gap": (0.0, 0.0)}
            for k, piece in enumerate(_visible(st, d.covers) if d.covers is not None else [dict(st, cut=(False, False))]):
                self.lines.append(piece["pts"])
                for which, node, q in ((0, e["u"], piece["pts"][0]), (1, e["v"], piece["pts"][-1])):
                    if piece["cut"][which]:
                        key = f"cut:{e['id']}:{k}:{which}"
                    else:
                        key = node if _dist(q, self.pos[node]) <= JOIN_PX else f"end:{e['id']}:{node}"
                    self.ends.append((key, q, node))
        self.deg: Dict[str, int] = {}
        for key, _, _ in self.ends:
            self.deg[key] = self.deg.get(key, 0) + 1
        self.point = {key: (self.pos[key] if key in self.pos else p) for key, p, _ in self.ends}
        self.inked = {}
        for key, p, _ in self.ends:
            self.inked.setdefault(key, p)
        floor_nodes = sorted({n for ns in self.floors.values() for n in ns})
        self.exits = set()
        for P, _ in d.arrows:
            near = [(P.distance(Point(self.inked[k])), k) for k in sorted(self.deg) if self.deg[k] == 1]
            near += [(P.distance(Point(self.pos[n])), n) for n in floor_nodes]
            near = [x for x in near if x[0] <= EXIT_TOL_PX]
            if near:
                self.exits.add(min(near)[1])
        self.open: Dict[str, List[Tuple[float, float]]] = {}       # open floor -> its members' points
        for a in d.areas:
            zone, inner = a["poly"].buffer(EDGE_TOL_PX), a["poly"].buffer(-EDGE_TOL_PX)
            if inner.is_empty:
                inner = a["poly"]
            if a["id"] in self.floors:
                others = {n for r, ns in self.floors.items() if r != a["id"] for n in ns}
                mem = [self.pos[n] for n in sorted(self.floors[a["id"]])
                       if (n in self.deg or n in others or n in self.exits) and zone.contains(Point(self.pos[n]))]
            elif a["kind"] in OPEN_KINDS:
                meet = any(self.deg[k] >= 2 and inner.contains(Point(self.point[k])) for k in self.deg)
                across = any(not zone.contains(Point(L[0])) and not zone.contains(Point(L[-1]))
                             and LineString(L).intersects(inner) for L in self.lines)
                if meet or across:
                    continue
                mem = [self.point[k] for k in sorted(self.deg) if (self.deg[k] == 1 or k in self.exits)
                       and zone.contains(Point(self.point[k]))]
            else:
                continue
            self.open[a["id"]] = mem


def audit(inp: Mapping[str, Any], topology: Optional[Mapping[str, Any]] = None) -> dict:
    """The rule proved from the outside for one level (``text_problems`` runs it; the reviewer reads its tables): the
    text made again (``explain``) must be ``topology`` byte for byte; then, against the record read again (``_Raw``)
    and the picture's pixels, independently of how ``convert`` found it:
    - every edge has one reason and passes its test: a drawn way (its straight line within ``CHECK_TOL_PX`` of a raw
      drawn line, and way ink within ``CHECK_TOL_PX`` of at least ``WAY_INK_SHARE`` of its points); open floor (inside
      that open floor, ``EDGE_TOL_PX``; crossing no barrier's ring but its own things', each ring first held to the
      picture's ink, ``BARRIER_INK_SHARE``; and no ``RUN_PX`` pixels in a row on it a barrier's ink: their nearest
      colour of those the picture is drawn in, the record's inks and its own colours of ``PAPER_SHARE`` of it, a
      barrier's ink or a colour drawn mostly inside the barriers' rings (a fill as drawn); but along
      the floor's own drawn edge, ``CORNER_PX`` of its outline as the turns keep inside it, which a link may follow);
      unjoined ends (two inked ends of raw lines, at most ``GAP_PX`` apart, blank paper between: no pixel of a way's
      or a barrier's ink); the marks file's ``not_recorded`` barriers' ink counts as a barrier's ink, their rings
      (where given) are barriers no link crosses, held to no ink, and each is listed;
    - every two members of an open floor: the text's route along its edges at most ``LINK_STRETCH`` times the shortest
      way across the floor, found over all its members and corners at once (``_audit_floors``, the promise of
      ``WORDS["style.open_floor"]``); members the floor parts into two groups or more are a problem;
    - every raw drawn line is under the text's drawn-way edges (every point of it within ``CHECK_TOL_PX``);
    - every node where three or more raw lines meet, every end of a raw line and every exit is a node of the text;
    - every named or numbered thing is one place, bound by the first rule of 5 that holds for it, found again
      (``_audit_places``: (ii) by brute force on the raw lines every ``STEP_PX``), at its distance (within
      ``SAMPLE_PX``).
    Returns {problems, edges, places, barriers, floors: the tables' rows (ids only), not_recorded, unnamed, counts}."""
    import numpy as np
    import shapely
    from shapely.geometry import LineString, MultiLineString, Point
    from shapely.ops import unary_union
    ex = explain(inp)
    problems: List[str] = []
    if topology is not None and text_bytes(topology) != text_bytes(ex["topology"]):
        problems.append("the text is not the record's text made again")
    topo = ex["topology"]
    d = _Drawing(inp)
    R = _Raw(d, inp)
    W, H = d.W, d.H
    pix = _Pixels(inp["files"]["map"])
    way_inks = sorted({c for c in (_hex(it.get("ink")) for it in d.geo["drawn_items"] if it["kind"] in ("way", "crossing"))
                       if c is not None})
    unrecorded = list(inp["marks"].get("not_recorded") or [])       # barriers the marks file could not hold to ink
    barrier_inks = sorted({c for c in (_hex(b.get("ink")) for b in [*d.barriers, *unrecorded]) if c is not None})
    # the colours the picture is drawn in: every ink the record names, and the colours of PAPER_SHARE of its pixels at
    # least but those within NAMED_TOL of a named ink: a barrier's fill as drawn where most of its pixels lie inside the
    # barriers' rings, else its paper or a floor; a pixel is a barrier's ink where its nearest of them is one of those
    named = {c for c in (_hex(it.get("ink")) for it in d.geo["drawn_items"]) if c is not None} | set(barrier_inks)
    named |= {c for c in [_hex((d.geo.get("body_paint") or {}).get("colour"))] if c is not None}
    common = [c for c in pix.common(PAPER_SHARE) if all(max(abs(c[i] - n[i]) for i in range(3)) > NAMED_TOL
                                                       for n in named)]
    rings = _mask(unary_union([b["geom"] for b in d.barriers]), W, H, 0) if d.barriers else None
    fills = [c for c in common if rings is not None and pix.share_inside(c, rings) >= 0.5]
    palette = sorted(named | set(common))
    on_barrier_ink = pix.nearest(palette, sorted(set(barrier_inks) | set(fills)))
    on_any_ink = pix.nearest(palette, sorted(set(way_inks) | set(barrier_inks) | set(fills)))
    rnd = 0.5 * 10 ** -POS_DECIMALS * max(W, H) * math.sqrt(2)      # a node's place as the text rounds it
    pos = {n["id"]: (n["fx"] * W, n["fy"] * H) for n in topo["nodes"]}
    at_place: Dict[str, set] = {}
    for p in ex["places"]:
        for n in p["nodes"]:
            at_place.setdefault(n, set()).add(p["target"])
    # the barriers' rings held to the picture's ink
    barrier_rows = []
    for b in d.barriers:
        if not b["held"]:                       # not_recorded, admitted by its visibility: no ink held (listed below)
            barrier_rows.append({"barrier": b["id"], "kind": b["kind"], "ink": b.get("ink"), "pixels": None,
                                 "ink_share": None, "visible_share": next(u["visible_share"] for u in d.unrecorded
                                                                          if u["id"] == b["id"])})
            continue
        c = _hex(b.get("ink"))
        x0, y0, x1, y1 = (int(v) for v in b["geom"].bounds)
        xs, ys = np.meshgrid(np.arange(max(0, x0), min(W, x1 + 1)), np.arange(max(0, y0), min(H, y1 + 1)))
        xs, ys = xs.ravel(), ys.ravel()
        inside = shapely.contains_xy(b["geom"], xs + 0.5, ys + 0.5) if xs.size else np.zeros(0, dtype=bool)
        share = None
        if c is not None and inside.any():
            m, _ = pix.mask([c])
            share = round(float(m[ys[inside], xs[inside]].mean()), 3)
            if share < BARRIER_INK_SHARE:
                problems.append(f"barrier {b['id']}: {share:.0%} of its pixels are its ink")
        elif c is None:
            problems.append(f"barrier {b['id']}: no ink to hold it to the picture")
        barrier_rows.append({"barrier": b["id"], "kind": b["kind"], "ink": b.get("ink"), "pixels": int(inside.sum()),
                             "ink_share": share, "visible_share": None})
    raw_lines = MultiLineString([L for L in R.lines if len(L) >= 2]) if R.lines else None
    # what may lie over a drawn way or across open floor without being a way or a wall: the names (labels), the
    # panels drawn over the map, the georef's other symbols (door swings, stubs), the exit arrows
    def items(test):
        return _poly([[(x * d.m2r, y * d.m2r) for x, y in r] for it in d.geo["drawn_items"] if test(it)
                      for r in _rings(it)])
    text = _mask(items(lambda it: it["kind"] == "label" or (it["kind"] == "symbol" and it.get("source") in PANELS)),
                 W, H, COVER_PX)
    other = _mask(items(lambda it: it["kind"] in ("label", "symbol", "way", "crossing", "exit")), W, H, COVER_PX)
    arrows = unary_union([P for P, _ in d.arrows]) if d.arrows else None
    exit_inks = sorted({c for c in (_hex(it.get("ink")) for it in d.geo["drawn_items"] if it["kind"] == "exit") if c})
    by_thing: Dict[str, Any] = {}
    for b in d.barriers:
        if b["of"] is not None:
            by_thing[str(b["of"])] = by_thing[str(b["of"])].union(b["geom"]) if str(b["of"]) in by_thing else b["geom"]
    shrunk = [b["geom"].buffer(-rnd) for b in d.barriers]       # a barrier less the text's rounding
    edge_rows, stroke_segs = [], []
    rims: Dict[str, Any] = {}                   # an open floor's own drawn edge: a link along it crosses nothing
    for e, w in zip(topo["edges"], ex["edges"]):
        a, b = pos[e["u"]], pos[e["v"]]
        row = {"edge": e["id"], "u": e["u"], "v": e["v"], "kind": e["kind"], "why": w["why"],
               "length_px": round(_dist(a, b), 1), "test": "", "ok": False}
        if w["why"] == "stroke":
            stroke_segs.append((a, b))
            pts = _along(a, b, 2.0)
            off = 0 if raw_lines is None else int((shapely.distance(raw_lines, shapely.points(np.array(pts)))
                                                   > CHECK_TOL_PX + rnd).sum())
            tol = CHECK_TOL_PX + rnd
            inked = under = at_exit = 0
            for q in pts:
                if pix.near(way_inks, q, tol):
                    inked += 1
                elif _hit(text, q):
                    under += 1
                elif arrows is not None and arrows.distance(Point(q)) <= tol and pix.near(exit_inks, q, tol):
                    at_exit += 1
            share = (inked + under + at_exit) / len(pts)
            row["test"] = (f"off the drawn lines: {off} of {len(pts)} points; way ink near {inked}, under a name or a "
                           f"panel {under}, at its exit arrow {at_exit}, neither {len(pts) - inked - under - at_exit}")
            row["ok"] = raw_lines is not None and off == 0 and share >= WAY_INK_SHARE
        elif w["why"].startswith("open floor "):
            aid = w["why"][len("open floor "):]
            area = next((x for x in d.areas if x["id"] == aid), None)
            inside = area is not None and area["poly"].buffer(EDGE_TOL_PX + rnd).covers(LineString([a, b]))
            own = at_place.get(e["u"], set()) | at_place.get(e["v"], set())
            ca = 0.0 if _is_corner(e["u"], topo, ex) else CLEAR_PX + rnd
            cb = 0.0 if _is_corner(e["v"], topo, ex) else CLEAR_PX + rnd
            inner = _inner(a, b, ca, cb)
            hits = sorted(x["id"] for x, g in zip(d.barriers, shrunk)
                          if str(x["of"]) not in own and inner is not None and g.intersects(inner))
            mine = [by_thing[t] for t in own if t in by_thing]
            if area is not None and aid not in rims:
                rims[aid] = _mask(area["poly"].boundary.buffer(CORNER_PX + rnd), W, H, 0)
            inked = run = 0                     # the longest run of pixels in a row on a barrier's ink
            listed, found = set(INK_RUN_ROWS.get((inp["sha256"]["map"], e["id"]), ())), set()
            for q in ([] if inner is None else _along(inner.coords[0], inner.coords[-1], 1.0)):
                if _hit(on_barrier_ink, q) and not _hit(other, q) and not (aid in rims and _hit(rims[aid], q)) \
                        and not any(g.distance(Point(q)) <= COVER_PX for g in mine):
                    if (int(round(q[0])), int(round(q[1]))) in listed:      # a listed pixel neither counts nor breaks
                        found.add((int(round(q[0])), int(round(q[1]))))
                        continue
                    run += 1
                    inked = max(inked, run)
                else:
                    run = 0
            row["test"] = (f"inside its open floor: {inside}; open floor again: {aid in R.open}; barriers crossed: "
                           f"{len(hits)}; pixels of a barrier's ink in a row on it: {inked}"
                           + (f"; listed pixels (INK_RUN_ROWS) found: {len(found)} of {len(listed)}" if listed else ""))
            row["ok"] = inside and aid in R.open and not hits and inked < RUN_PX and found == listed
        elif w["why"] == "unjoined ends":
            pts = _along(a, b, 1.0, BLANK_END_PX, BLANK_END_PX)
            inked = sum(1 for p in pts if _hit(on_any_ink, p))
            ends_ok = all(min(_dist(q, p) for p in R.inked.values()) <= rnd + 0.5 for q in (a, b))
            row["test"] = f"at two inked ends: {ends_ok}; {_dist(a, b):.1f} px apart; inked pixels between: {inked}"
            row["ok"] = ends_ok and _dist(a, b) <= GAP_PX + 2 * rnd and inked == 0
        else:
            row["test"] = "no reason"
        if not row["ok"]:
            problems.append(f"edge {e['id']} ({w['why']}): {row['test']}")
        edge_rows.append(row)
    if stroke_segs and R.lines:
        segs = MultiLineString([[s0, s1] for s0, s1 in stroke_segs if _dist(s0, s1) > 1e-9])
        pts = np.array([q for L in R.lines for s0, s1 in zip(L, L[1:]) for q in _along(s0, s1, 4.0)])
        missing = int((shapely.distance(segs, shapely.points(pts)) > CHECK_TOL_PX + rnd).sum())
        if missing:
            problems.append(f"{missing} points of the drawn lines are under no drawn-way edge of the text")
    elif R.lines:
        problems.append("the text has no drawn-way edge for the drawing's lines")
    tn = np.array(list(pos.values())) if pos else np.zeros((0, 2))
    for k, v in sorted(R.deg.items()):
        if v != 2 or k in R.exits:
            q = R.point[k]
            if not len(tn) or float(np.hypot(*(tn - np.array(q)).T).min()) > rnd + 0.5:
                problems.append("a junction, a way end or an exit of the drawing is no node of the text")
    for n in topo["nodes"]:
        if n["kind"] == "boundary_exit" and not any(P.distance(Point(pos[n["id"]])) <= EXIT_TOL_PX + rnd
                                                    for P, _ in d.arrows):
            problems.append(f"node {n['id']} is an exit at no exit arrow")
    floor_rows = _audit_floors(d, R, ex, pos, rnd, at_place, problems)
    place_rows = _audit_places(d, R, inp, ex, topo, pos, rnd, problems)
    return {"problems": problems, "edges": edge_rows, "places": place_rows, "barriers": barrier_rows,
            "floors": floor_rows,
            "not_recorded": [dict(u) for u in d.unrecorded],
            "unnamed": list(d.unnamed),
            "counts": {"nodes": len(topo["nodes"]), "edges": len(topo["edges"]), "places": len(topo["places"])}}


def _is_corner(nid: str, topo: Mapping[str, Any], ex: Mapping[str, Any]) -> bool:
    """Whether a text node is a turn of a line across open floor: a bend whose every edge crosses open floor."""
    node = next(n for n in topo["nodes"] if n["id"] == nid)
    whys = [w["why"] for w in ex["edges"] if nid in (w["u"], w["v"])]
    return node["label"] == WORDS["label.bend"] and bool(whys) and all(x.startswith("open floor ") for x in whys)


def _audit_floors(d: _Drawing, R: _Raw, ex: Mapping[str, Any], pos: Mapping[str, Tuple[float, float]], rnd: float,
                  at_place: Mapping[str, set], problems: List[str]) -> List[dict]:
    """``audit``'s open floors (3, the promise of ``WORDS["style.open_floor"]``): for every two members of an open floor
    (its members found again from the raw record, ``_Raw.open``, and the places bound to it) the text's route along
    its edges (each its own line: a drawn way's drawn length, a link's straight line) must be at most ``LINK_STRETCH``
    times the shortest way across the floor. That way is found here, apart from how ``convert`` lists its lines: over
    every member and every corner of the floor (``floor_corners``) at once, a straight piece where it stays inside
    the floor (``EDGE_TOL_PX``) and crosses no barrier but its ends' own things' (``_Drawing.clear``; ``CLEAR_PX`` at
    a member), passing other members where shorter. A member no way across the floor reaches is listed in the row (a
    doorway the picture walls off from this floor); members the floor parts into two groups or more are a problem
    (the floor is not one floor). One row per floor: members, pairs, the pairs whose shortest way turns at a corner,
    the members not reached, the groups, the largest ratio."""
    import heapq
    from shapely.geometry import LineString
    from shapely.prepared import prep
    exact: Dict[str, Tuple[float, float]] = {}          # a node's place before the text rounds it: its edges' ends
    graph: Dict[str, Dict[str, float]] = {}             # the text's edges, each its own line's length
    for w in ex["edges"]:
        pts = [tuple(p) for p in w["pts"]]
        exact.setdefault(w["u"], pts[0])
        exact.setdefault(w["v"], pts[-1])
        length = _dist(pts[0], pts[-1]) if w["why"].startswith("open floor ") else _plen(pts)
        if length < graph.get(w["u"], {}).get(w["v"], math.inf):
            graph.setdefault(w["u"], {})[w["v"]] = length
            graph.setdefault(w["v"], {})[w["u"]] = length
    where = {n: exact.get(n, pos[n]) for n in pos}
    ids = sorted(where)
    rows = []
    for a in d.areas:
        aid = a["id"]
        if aid not in R.open:
            continue
        members = set()
        for q in R.open[aid]:
            n = min(ids, key=lambda k: _dist(where[k], q)) if ids else None
            if n is None or _dist(where[n], q) > rnd + 0.5:
                problems.append(f"open floor {aid}: a member found again is no node of the text")
                continue
            members.add(n)
        for p in ex["places"]:
            if p.get("area") == aid:
                members |= set(p["nodes"])
        members = sorted(members)
        k = len(members)
        corners = floor_corners(d, a)
        pts = [where[n] for n in members] + list(corners)
        own = [tuple(sorted(at_place.get(n, set()))) for n in members] + [()] * len(corners)
        zone = prep(a["poly"].buffer(EDGE_TOL_PX))
        adj: List[List[Tuple[int, float]]] = [[] for _ in pts]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                p, q = pts[i], pts[j]
                if _dist(p, q) < 1e-6 or not zone.covers(LineString([p, q])):
                    continue
                if not d.clear(p, q, exclude=own[i] + own[j], ca=CLEAR_PX if i < k else 0.0,
                               cb=CLEAR_PX if j < k else 0.0):
                    continue
                adj[i].append((j, _dist(p, q)))
                adj[j].append((i, _dist(p, q)))
        pairs = turning = 0
        worst = 1.0
        reach: Dict[int, set] = {}
        for s in range(k):
            best, prev, heap = {s: 0.0}, {}, [(0.0, s)]          # the shortest ways across the floor from s
            while heap:
                dd, i = heapq.heappop(heap)
                if dd > best.get(i, math.inf):
                    continue
                for j, w in adj[i]:
                    if dd + w < best.get(j, math.inf) - 1e-9:
                        best[j], prev[j] = dd + w, i
                        heapq.heappush(heap, (dd + w, j))
            reach[s] = {t for t in range(k) if t in best}
            got, heap = {members[s]: 0.0}, [(0.0, members[s])]  # the text's routes along its edges from s
            while heap:
                dd, n = heapq.heappop(heap)
                if dd > got[n]:
                    continue
                for m2, w in graph.get(n, {}).items():
                    if dd + w < got.get(m2, math.inf) - 1e-9:
                        got[m2] = dd + w
                        heapq.heappush(heap, (dd + w, m2))
            for t in range(s + 1, k):
                if t not in best:
                    continue
                pairs += 1
                j = t
                while j != s:
                    if j >= k:
                        turning += 1
                        break
                    j = prev[j]
                way, route = best[t], got.get(members[t])
                if route is None:
                    problems.append(f"open floor {aid}: the text does not join {members[s]} and {members[t]} "
                                    f"(the shortest way across the floor: {way:.1f} px)")
                    continue
                if way > 1e-9:
                    worst = max(worst, route / way)
                if route > LINK_STRETCH * way + 1e-6:
                    problems.append(f"open floor {aid}: the text joins {members[s]} and {members[t]} by {route:.1f} "
                                    f"px, more than {LINK_STRETCH:g} times the shortest way across the floor "
                                    f"({way:.1f} px)")
        alone = [members[s] for s in range(k) if reach[s] == {s}] if k > 1 else []
        groups, seen = 0, set()
        for s in range(k):
            if s in seen or members[s] in alone:
                continue
            groups += 1
            seen |= reach[s]
        if groups > 1:
            problems.append(f"open floor {aid}: no way across the floor joins its members in one group ({groups} "
                            "groups)")
        rows.append({"floor": aid, "members": k, "corners": len(corners), "pairs": pairs, "pairs_turning": turning,
                     "not_reached": " ".join(alone), "groups": groups, "largest_ratio": round(worst, 5)})
    return rows


def _audit_places(d: _Drawing, R: _Raw, inp, ex, topo, pos, rnd, problems) -> List[dict]:
    """``audit``'s places: for each thing the first rule of 5 that holds, found again from the raw drawing (``R``):
    its marker on a line or on open floor; it is an open floor a way reaches; inked ends of degree 1 (no exit, no
    member of an open floor) within ``END_TOL_PX`` of its mark; its mark at an open floor a way reaches; else the raw
    lines searched every ``STEP_PX`` for the nearest point a straight line from the mark reaches crossing no barrier."""
    import numpy as np
    import shapely
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points
    label_id: Dict[str, str] = {}
    for lab in inp["labels"]["labels"]:
        label_id.setdefault(lab["target"], str(lab.get("label_id") or lab["target"]))
    linked = {n for e in topo["edges"] for n in (e["u"], e["v"])}
    members = [p for mem in R.open.values() for p in mem]
    reached = {aid for aid, mem in R.open.items() if mem}
    pts, step = [], STEP_PX
    for L in R.lines:
        for s0, s1 in zip(L, L[1:]):
            pts += _along(s0, s1, step)
    P = np.array(pts) if pts else np.zeros((0, 2))
    reach = REACH_FRAC * d.W
    rows = []
    for pr in ex["places"]:
        t, th, nodes = pr["target"], d.things[pr["target"]], pr["nodes"]
        shape, mark = th["shape"], _point_of(th["shape"])
        want, how = None, ""
        if th["marker"] is not None:
            c, r = th["marker"]
            on_line = any(L for L in R.lines if _project(L, c)[0] <= r) or any(
                _dist(q, c) <= r + JOIN_PX for q in R.point.values())
            on_floor = any(a["poly"].distance(Point(c)) <= EDGE_TOL_PX for a in d.areas if a["id"] in reached)
            if on_line or on_floor:
                want = "marker"
                how = f"{min(_dist(pos[n], c) for n in nodes):.1f} px from its centre"
        if want is None and th["area"] in reached:
            want, how = "own floor", f"open floor {th['area']}"
        if want is None and not th["area"]:
            ends = [p for k, p in R.inked.items() if R.deg[k] == 1 and k not in R.exits
                    and not any(_dist(R.point[k], m) <= 1e-6 for m in members)
                    and shape.distance(Point(p)) <= END_TOL_PX]
            if ends:
                want, how = "way end", f"{len(ends)} inked way ends within {END_TOL_PX:g} px"
                if len(ends) != len(nodes):
                    problems.append(f"place {label_id.get(t, t)}: {len(ends)} way ends at its mark, {len(nodes)} nodes")
        if want is None and any(a["poly"].distance(Point(mark)) <= EDGE_TOL_PX for a in d.areas
                                if a["id"] in reached and a["id"] != th["area"]):
            want, how = "inside", "its mark at an open floor a way reaches"
        if want is None and any(len(L) >= 2 and LineString(L).intersects(shape) for L in R.lines):
            want, how = "on way", "a drawn line runs across its mark (exact)"
            if pr["dist_px"] not in (0, 0.0):
                problems.append(f"place {label_id.get(t, t)}: on a way, but {pr['dist_px']} px from it")
        if want is None:
            if len(P):
                dist = shapely.distance(shape, shapely.points(P))
                order = np.argsort(dist, kind="stable")
                seen = None
                for q in order:
                    if dist[q] <= 1e-9:
                        seen = 0.0
                        break
                    a = nearest_points(shape, Point(P[q]))[0]
                    if d.clear((a.x, a.y), (float(P[q][0]), float(P[q][1])), exclude=(t,)):
                        seen = float(dist[q])
                        break
                dd = float(dist[order[0]]) if seen is None else seen
                want = "apart" if dd > reach else "cut off" if seen is None else "on way" if seen <= 1e-9 else "nearest"
                how = f"{dd:.1f} px (searched every {STEP_PX:g} px)"
                if pr["dist_px"] is not None and abs(dd - pr["dist_px"]) > SAMPLE_PX + 0.5:
                    problems.append(f"place {label_id.get(t, t)}: {pr['dist_px']} px from the ways, found again "
                                    f"{dd:.1f} px")
            else:
                want, how = "apart", "no drawn line"
        ok = want == pr["rule"] and len(nodes) >= 1
        if pr["rule"] == "apart" and any(n in linked for n in nodes):
            ok = False
        if pr["rule"] in ("own floor", "inside") and not any(n in linked for n in nodes) and len(
                R.open.get(pr.get("area"), [])) >= 1:
            ok = False
        if not ok:
            problems.append(f"place {label_id.get(t, t)}: bound by {pr['rule']}; the rule that holds: {want}")
        rows.append({"label": label_id.get(t, t), "rule": pr["rule"], "found_again": want, "dist_px": pr["dist_px"],
                     "how": how, "nodes": " ".join(nodes), "form": pr["form"], "ok": ok})
    return rows


# -- the words and numbers a text may hold ----------------------------------------------------------------------------------

# The numbers a text may hold, by where they stand: a node's fx and fy (0..1), an edge's length, the scale bar's metres
# per picture width and its own words, the north sign's degrees, the count of exits, stubs and the fx, fy of the fixed
# sentences, the legend's own words and numbers. Ids are x<n> and w<n>; names are the picture's.
ALLOWED = ("nodes[].fx", "nodes[].fy", "edges[].length.value", "map_notes.scale_bar.meters_per_image_width",
           "map_notes.scale_bar.text (the bar's own words)", "map_notes.north_arrow.direction_deg_cw_from_image_up",
           "map_notes.frame_semantics (the count of exit arrows; a lone arrow's fx, fy)",
           "map_notes.legend_items (the legend's own words; a marker's number)", "map_notes.other (the count of stubs)",
           "places[].description (a mark's fx, fy when two places share a name)", "names as drawn")
# An id of the record or of the study, in a fixed word: the drawn graph's (dn3, de5), the world graph's (n12, e40, G7),
# a room's (pz13), a landmark's or a label's (lm.., lab_..), an area's (mlI13) or a level's (L0 .. L4, L3A, L0s3).
RECORD_ID = re.compile(r"\b(?:d?[ne]\d+|[gG]\d+|pz\d+|lm[0-9a-f]{4,}|lab_\w+|ml[A-Z0-9]+|L[0-4](?:[A-Z]|s\d+)?)\b")


def _fixed(template: str) -> "re.Pattern[str]":
    """A fixed sentence with its fields as a pattern."""
    parts = re.split(r"(\{[a-z]+\})", template)
    field = {"{n}": r"[1-9][0-9]*", "{fx}": r"[0-9.]+", "{fy}": r"[0-9.]+", "{where}": r"at fx [0-9.]+, fy [0-9.]+(?:; at fx "
             r"[0-9.]+, fy [0-9.]+)*", "{number}": r"[1-9][0-9]*", "{text}": r".+"}
    return re.compile("".join(field.get(x, re.escape(x)) for x in parts))


def number_problems(topology: Mapping[str, Any]) -> List[str]:
    """Words, numbers and ids where the text may not hold them (``ALLOWED``, ``RECORD_ID``): every label and description
    a fixed word of ``WORDS`` or a name as drawn, every note a fixed sentence or the picture's own words."""
    out = []
    labels = {WORDS[k] for k in WORDS if k.startswith("label.")}
    for n in topology["nodes"]:
        if not re.fullmatch(r"x[1-9][0-9]*", n["id"]) or not (0.0 <= n["fx"] <= 1.0 and 0.0 <= n["fy"] <= 1.0):
            out.append(f"node {n['id']!r}: an id or a position not allowed")
        if n["label"] not in labels and n["label"] not in n["names"]:
            out.append(f"node {n['id']}: its label is neither a fixed word nor its name")
        if n["description"] or n.get("visible_landmarks"):
            out.append(f"node {n['id']}: a description or a landmark")
    for e in topology["edges"]:
        if not re.fullmatch(r"w[1-9][0-9]*", e["id"]) or e["description"] not in ("", WORDS["edge.gap"]):
            out.append(f"edge {e['id']!r}: an id or a description not allowed")
    rules = [WORDS[k] for k in WORDS if k.startswith("place.") and k != "place.where"]
    where = _fixed(WORDS["place.where"])
    for p in topology["places"]:
        desc = p.get("description", "")
        head = next((r for r in rules if desc == r or desc.startswith(r + " ")), None)
        if head is None or (desc != head and not where.fullmatch(desc[len(head) + 1:])):
            out.append("a place's description is not a fixed sentence")
    mn = topology["map_notes"]
    styles = [WORDS[k] for k in ("style.top_view", "style.plan", "style.illustrated", "style.sketch")]
    if not any(mn["style"] in (s0, s0 + " " + WORDS["style.open_floor"]) for s0 in styles):
        out.append("map_notes.style is not a fixed sentence")
    if any(w not in (WORDS["warn.not_to_scale"], WORDS["warn.enlarged"]) for w in mn["distortion_warnings"]):
        out.append("map_notes.distortion_warnings holds a sentence that is not fixed")
    heads = [_fixed(WORDS[k]) for k in ("exits.many", "exits.one", "exits.none")]
    tails = [_fixed(WORDS[k]) for k in ("exits.lone_many", "exits.lone_one")]
    frame = mn["frame_semantics"]
    if not any(h.fullmatch(frame) or any(re.fullmatch(h.pattern + " " + t.pattern, frame) for t in tails)
               for h in heads):
        out.append("map_notes.frame_semantics is not a fixed sentence")
    if "other" in mn and not (_fixed(WORDS["other.stubs"]).fullmatch(mn["other"]) or mn["other"] == WORDS["other.stub_one"]):
        out.append("map_notes.other is not a fixed sentence")
    fixed = [n["label"] for n in topology["nodes"] if n["label"] in labels] + [e["description"] for e in topology["edges"]] \
        + [p.get("description", "") for p in topology["places"]] + [mn["style"], frame, mn.get("other", "")] \
        + list(mn["distortion_warnings"])
    for text in fixed:
        if RECORD_ID.search(text):
            out.append("an id of the record or the study in a fixed sentence")
            break
    return out


# -- where the georef is, when the store holds none (an engine output) --------------------------------------------------

GEOREF = "georef_PRIVATE.json"          # the engine's record of a drawing, beside its picture in the engine's output
ENGINE_TRUTH = {"drawn_graph": "drawn_graph_PRIVATE.json", "labels": "labels_PRIVATE.json"}


def find_georef(map_path: str | Path, roots: Iterable[str | Path]) -> Path:
    """The engine's georef of the picture ``map_path``: under each root (an engine output's folder, or a folder above
    some), the first ``out/maps/<tag>/<L>/map_2000.png`` whose bytes equal the picture's; its georef is
    ``out/truth/<tag>/<L>/georef_PRIVATE.json``. DrawnTextError when none is."""
    want = sha256_file(map_path)
    for root in roots:
        for png in sorted(Path(root).glob("**/maps/*/L*/map_2000.png")):
            if sha256_file(png) != want:
                continue
            geo = png.parents[3] / "truth" / png.parent.parent.name / png.parent.name / GEOREF
            if geo.is_file():
                return geo
    raise DrawnTextError(f"no engine build under {[str(r) for r in roots]} drew {Path(map_path)} (sha256 {want[:12]})")


def georef_problems(inp: Mapping[str, Any]) -> List[str]:
    """Why a georef found in an engine output may not be the picture's record (empty: it is): the engine's drawn graph
    and labels beside it must equal the store's byte for byte."""
    geo_dir = Path(inp["files"]["georef"]).parent
    return [f"the engine's {engine_name} beside the georef is not the store's {name}.json"
            for name, engine_name in ENGINE_TRUTH.items()
            if not (geo_dir / engine_name).is_file() or sha256_file(geo_dir / engine_name) != inp["sha256"][name]]


# -- the parse cache: the drawn reader's entries --------------------------------------------------------------------------

def drawn_from(inp: Mapping[str, Any], area: str, decision: str) -> dict:
    """The entry's ``drawn_from`` (``mapnav_toolkit.map_parse.DRAWN_KEYS``): the rule, this writer and its version,
    the area and level, the record's files by sha256 (never a path: the cache is committed), its decision."""
    from mapnav_toolkit import map_parse
    return {"rule": map_parse.DRAWN_RULE, "writer": map_parse.DRAWN_WRITER, "version": VERSION, "area": area,
            "level": inp["level"], "inputs": {k: inp["sha256"][k] for k in map_parse.DRAWN_INPUTS},
            "decision": decision}


def text_problems(topology: Mapping[str, Any], inp: Mapping[str, Any], goals: Sequence[Mapping[str, Any]] = ()) -> List[str]:
    """Every check of a level's text before it is entered: ``audit`` (the text made again, every edge's reason and
    every place's rule proved against the raw record and the picture), ``number_problems``, and every goal of the
    level's trips one place (``inputs.goal_place_problems``)."""
    from .inputs import goal_place_problems
    return audit(inp, topology)["problems"] + number_problems(topology) + goal_place_problems(dict(topology), list(goals))


def entry_problems(folder: str | Path, inp: Mapping[str, Any]) -> List[str]:
    """The entry ``folder`` derived again (its own check): its provenance names ``inp``'s record by sha256, this
    writer's version, and its text is ``convert(inp)``'s, byte for byte."""
    from mapnav_toolkit import map_parse
    folder = Path(folder)
    entry = json.loads((folder / map_parse.ENTRY).read_text(encoding="utf-8"))
    made = (entry.get("provenance") or {}).get("drawn_from") or {}
    out = []
    if made.get("inputs") != {k: inp["sha256"][k] for k in map_parse.DRAWN_INPUTS}:
        out.append("its record is not this one (the files' sha256 differ)")
    if made.get("version") != VERSION:
        out.append(f"written by version {made.get('version')} of the writer, this is {VERSION}")
    if (folder / map_parse.TOPOLOGY).read_bytes() != text_bytes(convert(inp)):
        out.append("its text is not the record's text made again")
    return out


def write_entry(inp: Mapping[str, Any], area: str, decision: str, goals: Sequence[Mapping[str, Any]] = (),
                cache: str | Path | None = None) -> dict:
    """Make, check and enter the text of ``inp``'s level: {level, key, topology_sha256, written}; an entry already
    there must be the same text (``entry_problems``), else DrawnTextError (remove it in a commit of its own)."""
    from mapnav_toolkit import map_parse
    topology = convert(inp)
    problems = text_problems(topology, inp, goals)
    if problems:
        raise DrawnTextError(f"the {inp['level']} text is not entered: {'; '.join(problems)}")
    key = map_parse.ParseKey.of(inp["sha256"]["map"], map_parse.DRAWN_STEP)
    folder = Path(map_parse.CACHE if cache is None else cache) / key.id
    written = False
    if (folder / map_parse.ENTRY).is_file():
        problems = entry_problems(folder, inp)
        if problems:
            raise DrawnTextError(f"the cache holds another {inp['level']} text of this picture: {'; '.join(problems)}")
    else:
        map_parse.write_drawn(inp["files"]["map"], topology, drawn_from=drawn_from(inp, area, decision), cache=cache)
        written = True
    return {"level": inp["level"], "key": key.id, "topology_sha256": hashlib.sha256(text_bytes(topology)).hexdigest(),
            "written": written}


# -- a silent map (M0^-): M0's text less what the patch hides ---------------------------------------------------------------

def silent_edges(m0: Mapping[str, Any], patch_px: Sequence[Sequence[float]]) -> List[str]:
    """The edges of M0's text (``explain``'s: each with its own line, the drawn line it stands for or its straight
    link) that meet a silent map's patch (its corners in M0's picture pixels, ``mapladder_silent.patch_px``): their
    line lies inside the closed patch (its inside and its edge) for ``PATCH_OUTLINE_PX`` or more of its length
    (``silent_inside``). An edge whose line touches it at points only stays; one inside it for less is refused
    (``silent_problems``). In the text's order."""
    return [e["id"] for e in m0["edges"] if silent_inside(e, patch_px) >= PATCH_OUTLINE_PX]


def silent_inside(edge: Mapping[str, Any], patch_px: Sequence[Sequence[float]]) -> float:
    """How much of an edge's own line (``explain``'s ``pts``) lies inside the closed patch (its inside and its edge), in
    pixels: the length of the line's intersection with the closed patch, which is 0 for a line that touches it at
    points only (a point has no length) and positive for one that runs along its edge for a stretch."""
    from shapely.geometry import LineString
    return LineString(edge["pts"]).intersection(_patch(patch_px)).length


def silent_cut(inp: Mapping[str, Any], patch_px: Sequence[Sequence[float]], built=None,
               m0: Optional[Mapping[str, Any]] = None) -> dict:
    """The one rule of a silent map (M0^-): what its patch takes out of M0's text, as its text (``silent_text``) and a
    start placed on it (``place_points``) both take it. {edges: every edge whose own line lies inside the closed patch
    for ``PATCH_OUTLINE_PX`` or more (``silent_edges``), nodes: every node the closed patch covers (``silent_nodes``),
    lone_exits: every exit arrow with no way or room at it the patch hides (``silent_arrows``), problems: what refuses
    the text (``silent_problems``; else a patch that takes no edge)}. ``m0`` and ``built``: ``_explain(inp)``'s."""
    if built is None or m0 is None:
        m0, built = _explain(inp)
    removed = silent_edges(m0, patch_px)
    hidden = silent_nodes(built, patch_px)
    problems = silent_problems(inp, built, m0, patch_px, removed, hidden)
    if not removed and not problems:
        problems.append("no way of M0's text crosses the patch: the silent map would hide nothing")
    lone = [a["lone_at"] for a in silent_arrows(built, patch_px) if a["node"] is None and a["hidden_share"] >= 0.5]
    return {"edges": removed, "nodes": hidden, "lone_exits": lone, "problems": problems}


def silent_text(m0_inp: Mapping[str, Any], chord: Mapping[str, Any], warp) -> Tuple[dict, dict]:
    """(the silent map's text, what it leaves out: {edges, nodes, lone_exits}): M0's exact text, made from M0's record,
    less every edge whose own line crosses the patch of the closure's chord (``silent_edges``; the patch by
    ``mapladder_silent.patch_px`` through M0's warp), every node whose drawn point the closed patch covers
    (``silent_nodes``: the picture paints over it) and every exit arrow it hides whole (``silent_arrows``), the
    sentence on exit arrows counting the arrows kept, at a node and with no way or room at them; nothing else changed
    (``mapnav_toolkit.map_parse.drawn_derived_topology``). Refused where the patch hides what the text cannot leave
    out alone (``silent_problems``)."""
    from mapnav_toolkit.map_parse import Refused, drawn_derived_topology
    from . import mapladder_silent
    patch = mapladder_silent.patch_px(dict(chord), warp)
    m0, built = _explain(m0_inp)
    cut = silent_cut(m0_inp, patch, built, m0)
    if cut["problems"]:
        raise DrawnTextError(f"the silent map's text is not made: {'; '.join(cut['problems'])}")
    gone = {k: cut[k] for k in ("edges", "nodes", "lone_exits")}
    try:
        return drawn_derived_topology(m0["topology"], gone["edges"], gone["nodes"], gone["lone_exits"]), gone
    except Refused as exc:
        raise DrawnTextError(f"the silent map's text is not made: {exc}") from exc


def _patch(patch_px: Sequence[Sequence[float]]):
    from shapely.geometry import Polygon
    return Polygon([(float(x), float(y)) for x, y in patch_px])


def silent_nodes(built, patch_px: Sequence[Sequence[float]]) -> List[str]:
    """The nodes of a text (``_build``'s) whose drawn point the closed patch of a silent map covers (its inside or its
    edge, M0's picture pixels): the picture paints over them. In the text's order."""
    from shapely.geometry import Point
    d, T, nodes, order, nid, es = built
    poly = _patch(patch_px)
    return [nid[k] for k in order if poly.covers(Point(nodes[k]))]


def _arrow_outlines(d: "_Drawing") -> List[Any]:
    """Each exit arrow's own drawn outline (the georef's rings, without a box painted at it), in ``d.arrows``' order."""
    out = []
    for it in d.geo["drawn_items"]:
        if it["kind"] == "exit":
            P = _poly([[(x * d.m2r, y * d.m2r) for x, y in r] for r in _rings(it)])
            if P is not None:
                out.append(P)
    return out


def silent_arrows(built, patch_px: Sequence[Sequence[float]]) -> List[dict]:
    """Each exit arrow of M0's drawing: its node (None for one with no way or room at it, then ``lone_at``, its
    [fx, fy] as the sentence on exit arrows gives it) and the share of its own drawn outline the patch hides."""
    d, T, nodes, order, nid, es = built
    poly = _patch(patch_px)
    out = []
    for P, (_, k), (_, centre) in zip(_arrow_outlines(d), T.arrows, d.arrows):
        out.append({"node": nid.get(k) if k is not None else None,
                    "lone_at": None if k is not None else [_r(centre[0] / d.W, POS_DECIMALS),
                                                           _r(centre[1] / d.H, POS_DECIMALS)],
                    "hidden_share": P.intersection(poly).area / P.area if P.area > 0 else 0.0})
    return out


def silent_problems(inp: Mapping[str, Any], built, m0: Mapping[str, Any], patch_px: Sequence[Sequence[float]],
                    removed: Sequence[str], hidden: Sequence[str]) -> List[str]:
    """What a silent map's patch hides, or nearly, that its text cannot leave out alone (fail closed): a node it
    covers that holds a place; a name's box, a thing's mark, a panel (``PANELS``), the scale bar or a short stroke
    meeting its inside; a node within ``PATCH_OUTLINE_PX`` of its edge on either side (where the dashed outline the
    patch paints just inside it, and a pixel, decide whether it is drawn), an edge whose line lies inside it for some
    but less than ``PATCH_OUTLINE_PX``; a node kept with no edge and no place once the edges through the patch are left
    out (M0's text is ``explain``'s, ``m0``); an exit
    arrow hidden in part (strictly between none and all of its own outline), hidden whole while its node stays, or
    drawn whole while its node is left out."""
    from shapely.geometry import Point, Polygon, box
    d, T, nodes, order, nid, es = built
    poly = _patch(patch_px)
    out = []
    placed = {nid[k] for p in T.places for k in p["nodes"]}
    out += [f"the patch hides node {n}, which holds a place" for n in hidden if n in placed]
    for lab in inp["labels"]["labels"]:
        if box(*[float(v) for v in lab["page_box_px"]]).relate_pattern(poly, "T********"):
            out.append(f"the patch hides the name {lab['label_id']}")
    for t, th in sorted(d.things.items()):
        if th["shape"] is not None and th["shape"].relate_pattern(poly, "T********"):
            out.append(f"the patch hides the mark of a thing ({t})")
    for it in d.geo["drawn_items"]:
        if it["kind"] == "symbol" and (it.get("source") in PANELS or str(it.get("note")).startswith("stub:")):
            P = _poly([[(x * d.m2r, y * d.m2r) for x, y in r] for r in _rings(it)])
            if P is not None and P.relate_pattern(poly, "T********"):
                out.append(f"the patch hides the drawn {it.get('source')} ({str(it.get('note'))[:5]})")
    sb = ((d.geo.get("scale") or {}).get("scale_bar") or {}).get("box_px")
    if sb and box(*[float(v) * d.m2r for v in sb]).relate_pattern(poly, "T********"):
        out.append("the patch hides the scale bar")
    edge = poly.exterior
    for k in order:
        if edge.distance(Point(nodes[k])) <= PATCH_OUTLINE_PX:
            out.append(f"node {nid[k]} lies {edge.distance(Point(nodes[k])):.2f} px "
                       f"{'inside' if poly.covers(Point(nodes[k])) else 'outside'} the patch's edge")
    for w in m0["edges"]:
        inside = silent_inside(w, patch_px)
        if 1e-9 < inside < PATCH_OUTLINE_PX:
            out.append(f"edge {w['id']} lies {inside:.2f} px inside the patch")
    before = {n for w in m0["edges"] for n in (w["u"], w["v"])}
    after = {n for w in m0["edges"] if w["id"] not in set(removed) for n in (w["u"], w["v"])}
    for n in sorted(before - after - set(hidden) - placed, key=lambda x: int(x[1:])):
        out.append(f"node {n} is kept outside the patch with no edge and no place")
    for a in silent_arrows(built, patch_px):
        s = a["hidden_share"]
        who = f"node {a['node']}" if a["node"] else f"no node, at {a['lone_at']}"
        if 1e-9 < s < 1.0 - 1e-9:
            out.append(f"the patch hides {s:.3f} of an exit arrow ({who})")
        elif s >= 1.0 - 1e-9 and a["node"] is not None and a["node"] not in hidden:
            out.append(f"the patch hides a whole exit arrow whose node {a['node']} stays")
        elif s <= 1e-9 and a["node"] is not None and a["node"] in hidden:
            out.append(f"the patch hides node {a['node']} of an exit arrow it leaves drawn")
    return out


# -- one command per area --------------------------------------------------------------------------------------------------

# What every entry records as its decision (provenance.drawn_from.decision). Written into the committed entries, so it is
# in its final wording before the first final text is entered (the lead, 18 Dec 2026: the owner handed the repair's
# decisions to its lead that day, as the last cell of docs/DECISIONS.md fw-65 quotes, and can overrule any of them).
DECISION = "W7 drawn reader (decided by the lead of the repair, the clean round of December 2026)"


def _pin_problems(manifest: Mapping[str, Any], inp: Mapping[str, Any], L: str, georef_given: bool,
                  marks_given: bool) -> List[str]:
    """The level's record against the manifest's pins: its picture always; its georef and marks when they are the
    store's (a georef from an engine output: ``georef_problems``; marks given from elsewhere are never pinned)."""
    from . import areas
    out = []
    if ((manifest.get("files") or {}).get(f"maps/{L}/map.png") or {}).get("sha256") != inp["sha256"]["map"]:
        out.append(f"the store's {L} picture is not the one the manifest pins")
    if georef_given:
        out += georef_problems(inp)
    else:
        pin = ((manifest.get(areas.GEOREFS_KEY) or {}).get("files") or {}).get(areas.georef_rel(L)) or {}
        if pin.get("sha256") != inp["sha256"]["georef"]:
            out.append(f"the store's {L} georef is not the one the manifest pins")
    pin = ((manifest.get(areas.MARKS_KEY) or {}).get("files") or {}).get(areas.marks_rel(L)) or {}
    if marks_given or pin.get("sha256") != inp["sha256"]["marks"]:
        out.append(f"the {L} marks are not the ones the manifest pins")
    return out


def area_texts(area: str, machine=None, *, roots: Optional[Sequence[str | Path]] = None,
               marks_root: Optional[str | Path] = None, write: bool = False, pin: bool = False,
               decision: str = DECISION, cache: str | Path | None = None,
               levels: Optional[Sequence[str]] = None) -> dict:
    """``./mapnav area drawn-text AREA``: every level of a MapLadder area's manifest made, checked (``text_problems``,
    the record against the manifest's pins) and, with ``write``, entered into the parse cache; a silent level
    (``silent_levels``) derived from L0's entry (``silent_text``, ``map_parse.write_derived``). The georef and the
    marks are the store's (``truth/<L>/``) unless ``roots`` (engine outputs: ``find_georef``) or ``marks_root`` (a
    folder of ``area_<area>/truth/<L>/marks.json``) name others; marks from elsewhere are made and checked, never
    entered. With ``pin`` the manifest names each entry under ``drawn_parses`` (all levels: the block is theirs; with
    ``levels``, only those levels are made, and their pins join the block's others: each level is read from the store
    and held to its own pins, so the levels of an area may come from different drawings). Returns {level: {key,
    topology_sha256, written, nodes, edges, places, bytes} or {problems}}."""
    from mapnav_toolkit import map_parse
    from . import areas, truth
    if pin and not write:
        raise DrawnTextError("pin names the entries write enters: give both")
    manifest = areas.read_manifest(area, pinned=False)
    known = [L for L in manifest["parses"] if L in LEVELS]
    silent = sorted(manifest.get("silent_levels") or {})
    if levels is not None:
        unknown = sorted(set(levels) - set(known) - set(silent))
        if unknown:
            raise DrawnTextError(f"the manifest of {area} has no level {', '.join(unknown)}")
        if set(levels) & set(silent) and "L0" not in levels:
            raise DrawnTextError("a silent level is derived from L0's text: give L0 too")
    folder = areas.root(area, machine, manifest)
    rows = truth.episode_rows(area, manifest.get("split") or truth.area_split(area))
    out: Dict[str, Any] = {}
    inputs: Dict[str, Any] = {}
    for L in [L for L in known if levels is None or L in levels]:
        georef = find_georef(folder / "maps" / L / "map.png", roots) if roots else None
        marks = Path(marks_root) / f"area_{area}" / "truth" / L / "marks.json" if marks_root else None
        try:
            inp = level_inputs(folder, L, georef, marks)
        except DrawnTextError as exc:
            out[L] = {"problems": [str(exc)]}
            continue
        inputs[L] = inp
        goals = [r["goal"] for r in rows if r["map_level"] == L]
        topology = convert(inp)
        problems = _pin_problems(manifest, inp, L, bool(roots), bool(marks_root)) + text_problems(topology, inp, goals)
        body = text_bytes(topology)
        rec = {"nodes": len(topology["nodes"]), "edges": len(topology["edges"]), "places": len(topology["places"]),
               "bytes": len(body)}
        if problems:
            out[L] = {**rec, "problems": problems}
            continue
        if write:
            rec.update(write_entry(inp, area, decision, goals, cache=cache))
        else:
            rec.update(key=map_parse.ParseKey.of(inp["sha256"]["map"], map_parse.DRAWN_STEP).id,
                       topology_sha256=hashlib.sha256(body).hexdigest(), written=False)
        out[L] = rec
    for S, block in sorted((manifest.get("silent_levels") or {}).items()):
        if levels is not None and S not in levels:
            continue
        if "L0" not in inputs or "key" not in out.get("L0", {}):
            out[S] = {"problems": ["L0's text is not made"]}
            continue
        out[S] = _silent_level(area, folder, S, block, inputs["L0"], out["L0"], write=write, decision=decision,
                               cache=cache, rows=rows)
    if pin and not any("problems" in v for v in out.values()):
        manifest = areas.read_manifest(area, pinned=False)
        made = {L: {"key": v["key"], "topology_sha256": v["topology_sha256"]} for L, v in out.items()}
        block = made if levels is None else {**(manifest.get(areas.DRAWN_KEY) or {}), **made}
        manifest[areas.DRAWN_KEY] = {L: block[L] for L in [*known, *silent] if L in block}
        areas.write_manifest(area, manifest)
    return out


def _silent_level(area, folder, S, block, m0_inp, m0, *, write, decision, cache, rows) -> dict:
    """One silent level's text (``area_texts``): the closure's chord from the area's closure record; M0's text made
    again from M0's record and held to M0's entry, byte for byte."""
    from mapnav_toolkit import map_parse
    from . import truth, mapladder_silent
    from .inputs import goal_place_problems
    from .mapladder_closures import read_record
    record = read_record(area)
    chord = next(c["chord"] for c in record["closures"] if c["id"] == block["closure"])
    warp = truth.load_warp(folder / "truth" / "L0" / "warp.json")
    src = Path(map_parse.CACHE if cache is None else cache) / m0["key"] / map_parse.TOPOLOGY
    if write and not src.is_file():
        return {"problems": ["L0's text is not in the cache"]}
    text, gone = silent_text(m0_inp, chord, warp)
    removed, hidden = gone["edges"], gone["nodes"]
    if src.is_file() and src.read_bytes() != text_bytes(convert(m0_inp)):
        return {"problems": ["L0's entry is not L0's text made again"]}
    want = block.get("mark", {}).get("patch_px")
    got = mapladder_silent.patch_px(chord, warp)
    if want and max(abs(a - b) for p, q in zip(got, want) for a, b in zip(p, q)) > 0.01:
        return {"problems": ["the chord's patch is not the one the silent map's record marks"]}
    goals = [r["goal"] for r in rows if r["map_level"] == S]
    problems = goal_place_problems(text, goals) + _joined_problems(text, goals)
    body = text_bytes(text)
    rec = {"nodes": len(text["nodes"]), "edges": len(text["edges"]), "places": len(text["places"]),
           "bytes": len(body), "removed_edges": removed, "removed_nodes": hidden,
           "removed_lone_exits": gone["lone_exits"]}
    if problems:
        return {**rec, "problems": problems}
    map_path = folder / "maps" / S / "map.png"
    key = map_parse.ParseKey.of(sha256_file(map_path), map_parse.DRAWN_STEP)
    if write and not (Path(map_parse.CACHE if cache is None else cache) / key.id / map_parse.ENTRY).is_file():
        map_parse.write_derived(map_path, m0["key"], removed, removed_nodes=hidden,
                                removed_lone_exits=gone["lone_exits"], decision=decision,
                                why={"patch": f"closure {block['closure']}: the edges of M0's text whose own line meets "
                                              "the inside of its patch (mapnav_runner.drawn_text.silent_edges), "
                                              "the nodes it covers (silent_nodes) and the exit arrows with no way "
                                              "or room at them it hides (silent_arrows)",
                                     "writer_version": VERSION},
                                step=map_parse.DRAWN_STEP, cache=cache)
    return {**rec, "key": key.id, "topology_sha256": hashlib.sha256(body).hexdigest(), "written": write}


def _joined_problems(text: Mapping[str, Any], goals: Sequence[Mapping[str, Any]]) -> List[str]:
    """A silent map's text must still join every goal to the rest of the map: every goal place's part of the graph
    holds another place's node or an exit (a goal cut off with a few ways of its own is refused)."""
    from .truth import goal_members, goal_place
    adj: Dict[str, set] = {}
    for e in text["edges"]:
        adj.setdefault(e["u"], set()).add(e["v"])
        adj.setdefault(e["v"], set()).add(e["u"])
    exits = {n["id"] for n in text["nodes"] if n["kind"] == "boundary_exit"}
    out = []
    for g in goals:
        nodes = goal_place(dict(text), g["name"], goal_members(g))["nodes"]
        seen, todo = set(nodes), list(nodes)
        while todo:
            for m in adj.get(todo.pop(), ()):
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        others = {n for p in text["places"] if set(p["nodes"]) != set(nodes) for n in p["nodes"]}
        if not (seen - set(nodes)) & (others | exits):
            out.append("a goal's place is cut off from every other place and exit")
    return out
