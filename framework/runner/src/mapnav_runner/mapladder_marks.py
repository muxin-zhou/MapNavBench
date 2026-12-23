"""The marks file of a MapLadder level (``truth/<L>/marks.json``, ``mapnav.mapladder_marks/2``): where each named thing
is drawn on the level's map picture, from the map engine's own records of that drawing (its georef's drawn items and
ink record, its labels, its drawn graph and the area spec it drew from) and, for a trip's goal, the goal's zone as the
episode rows hold it. Evaluation side: the told position reads a mark's outline and the footprint it stands for, the
map text names it and binds by the drawn mark. In the picture's pixels (the reader copy, ``maps/<L>/map.png``, after
the page's rotation: x right, y down); a polygon is [exterior, hole, ...], each ring closed (its first point again at
its end) in the ink lists, open in a mark's outline (as version 1).

``marks``: one entry per drawn mark of a landmark (a box, an icon, a lot, a model, an area's or a room's outline, L2's
place marker), and one per other label target of the level (the hub, an area, a landmark the level names but does not
draw: ``form`` "word only", no outline):
- ``landmark`` (the target's id), ``kind``, ``item_kind``, ``step``, ``form`` (box, blob, glyph, word only);
- ``outline_px``: one ring per drawn piece, cut to the map's body (its frame) as the picture shows it; a word only's
  is its word's box where the level writes it as its glyph (an area at L3 and L4, kind "area word"), else empty;
- ``pieces``: the indices of the landmark's ``footprint_world`` pieces it stands for (the group at its front at L2 to
  L4, engine 1.8.1; every piece at L0 and L1), ``pieces_of``, ``rings_pieces`` (the pieces each ring stands for);
- ``name_box_px`` (where its name is written, from the labels) and ``name_piece`` (the ring nearest its name);
- ``marker``: an L2 place marker's ``{centre_px, radius_px, number}``;
- ``open_area``: the id of the open area (below) its shape is, else null;
- ``front_node``, ``front_place`` (as version 1, for its readers) and under ``truth`` the G* keys: ``front_node``,
  ``front_place``, ``gstar_node``, ``true_xy``, and ``footprint_world`` (one list of polygons, world metres to the mm,
  per outline ring: the footprint that ring stands for), ``footprint_rule`` ("zone of the rows": the goal's zone as
  every row with that goal holds it (``goal.members[].footprint``), split between the mark's rings, each ring the part
  nearest its own pieces, the parts tiling the whole zone (one ring: all of it); "pieces": the ring's piece, the hull
  of a one-ring mark's pieces, or none), ``zone_sha256`` (sha256 of the rows' ``json.dumps([m["footprint"] for m in goal["members"]],
  separators=(",", ":"))``) and ``zone_trips`` (the trips whose rows gave it).
``barriers``, ``open_areas``, ``covers``, ``not_recorded``: the engine's ink record (1.8.1, ``mapladder.inkrec``) in
the picture's pixels. A barrier's ``ink`` is the colour its pixels (those whose centres lie in it, as W7's reader takes
them) hold (W7's pixel test: at least INK_SHARE of them within INK_TOL a channel): the engine's ink, else the colour
most of them hold (where the engine drew the picture's own colours, or where that colour stands out from the ground
around it and from the paper, floors and fills of the picture, PAPER_SHARE); a polygon whose pixels hold no one ink is
listed under ``not_recorded`` with the ink it is drawn in (``_drawn_ink``: its drawn item's ink, else the engine's;
never a colour read off the picture, never one that half the picture holds) and its ``rings_px`` (only the polygons
held out), for the map text's links to keep off it: none where the picture does not draw it (``outline_seen``, the
coordinator's test by W7's measure: a fault of the drawing, said in its ``reason``). A barrier painted over a drawn way
(WAY_HIDDEN_PX of the way's line in it without way ink, ``hidden_px``) is listed under ``covers`` as well, by its id.

    python -m mapnav_runner.mapladder_marks OUT AREA LEVEL DEST [ROWS]   OUT: an engine output folder (out/); ROWS: an
                                                                       area folder of the episode rows (truth/episodes)
"""
from __future__ import annotations

import json
import os
import sys
from typing import List

SCHEMA = "mapnav.mapladder_marks/2"
GROUP_GAP_M = 15.0          # the engine's mark_group_gap_m: pieces closer than this (outline to outline) are one group
KINDS = {"icon": "icon", "lot": "lot", "area": "area outline", "building": "model", "plaza_outline": "room outline",
         "marker": "place marker"}
MARK_KEYS = ("landmark", "kind", "item_kind", "step", "outline_px", "pieces", "pieces_of", "front_node", "front_place",
             "form", "rings_pieces", "name_piece", "name_box_px", "marker", "open_area", "truth")
TRUTH_KEYS = ("front_node", "front_place", "gstar_node", "true_xy", "footprint_world", "footprint_rule", "zone_sha256",
              "zone_trips")
FORMS = {"box": "box", "model": "box", "icon": "glyph", "place marker": "glyph", "lot": "blob", "area outline": "blob",
         "room outline": "blob", "hub": "blob", "area": "blob", "area word": "word only"}


def _is_word(item: dict) -> bool:
    """An area the level writes as its word only (L3, L4: the word is its glyph, the engine's note "area word")."""
    return item.get("kind") == "area" and "area word" in str(item.get("note") or "")
BARRIER_KEYS = ("id", "kind", "of", "rings_px", "ink", "width_px", "drawn_as")
OPEN_KEYS = ("id", "kind", "drawn_as", "polygon_px", "openings_px", "ink", "width_px")
COVER_KEYS = ("id", "kind", "of", "rings_px")
MISSING_KEYS = ("id", "kind", "of", "rings_px", "ink", "reason")
RULE_ZONE, RULE_PIECES = "zone of the rows", "pieces"


def _kind(item: dict) -> str:
    if item["kind"] == "landmark":
        step = str(item.get("step") or "")
        return "model" if step.startswith("illustrated model") else "box"
    return KINDS[item["kind"]]


def _rings(fp) -> list:
    out = []

    def walk(x):
        if x and isinstance(x[0], (list, tuple)) and len(x[0]) == 2 and not isinstance(x[0][0], (list, tuple)):
            out.append(x)
        else:
            for y in x:
                walk(y)
    walk(fp or [])
    return [r for r in out if len(r) >= 3]


def front_pieces(landmark: dict, gstar_xy: dict) -> List[int]:
    """The indices of the footprint pieces a mark of `landmark` stands for (every piece, or the group at its front)."""
    from shapely.geometry import Point, Polygon
    pieces = [Polygon(r).buffer(0) for r in _rings(landmark.get("footprint_world"))]
    n = len(pieces)
    front = gstar_xy.get(landmark.get("front_node"))
    if n < 2 or front is None:
        return list(range(n))
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if pieces[i].distance(pieces[j]) < GROUP_GAP_M:
                par[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    if len(groups) < 2:
        return list(range(n))
    p = Point(*front)
    return sorted(min(groups.values(), key=lambda g: (min(pieces[i].distance(p) for i in g), g)))


def zone_digest(members) -> str:
    """The digest of a goal's zone (W2's): sha256 of its members' footprints in row order."""
    import hashlib
    return hashlib.sha256(json.dumps([m.get("footprint") for m in members], separators=(",", ":")).encode()).hexdigest()


def read_rows(area_folder) -> dict:
    """{goal id: {"members": the rows' goal members, "trips": the trip ids}} from an area folder's episode rows
    (``truth/episodes/*/episodes.jsonl``), the goals with a footprint only (a hub's members are G* positions: none);
    refused when two rows of one goal hold different zones."""
    import glob
    out = {}
    for f in sorted(glob.glob(os.path.join(str(area_folder), "truth", "episodes", "*", "episodes.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            g = r["goal"] if isinstance(r["goal"], dict) else json.loads(r["goal"])
            ms = g.get("members") or []
            if not ms or not all(m.get("footprint") for m in ms):
                continue
            d = str(g["destination_id"])
            lad = str(r.get("ladder_episode") or "")
            trip = lad.replace("area_ml", "").replace("-test", "") if lad else None
            have = out.setdefault(d, {"members": ms, "trips": [], "sha256": zone_digest(ms)})
            if have["sha256"] != zone_digest(ms):
                raise ValueError(f"goal {d}: two rows hold different zones")
            if trip and trip not in have["trips"]:
                have["trips"].append(trip)
    for v in out.values():
        v["trips"].sort()
    return out


def _poly_list(g, nd=3) -> list:
    """A geometry as a list of polygons [exterior, hole, ...] (closed rings, rounded to ``nd`` decimals)."""
    out = []
    if g is None or g.is_empty:
        return out
    for q in getattr(g, "geoms", [g]):
        if q.geom_type != "Polygon" or q.is_empty:
            continue
        rings = [q.exterior] + list(q.interiors)
        out.append([[[round(float(x), nd), round(float(y), nd)] for x, y in r.coords] for r in rings])
    return out


def _geom(polys):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    return unary_union([Polygon(p[0], p[1:]).buffer(0) for p in polys if len(p[0]) >= 4])


def split_zone(member, seeds: dict, step: float = 0.25) -> dict:
    """{key: the part of the zone member nearest seed `key`} (the seeds: shapely geometries, the pieces each ring stands
    for): the cells of the Voronoi diagram of points along the seeds' outlines, joined per seed, cut by the member. The
    parts tile the member."""
    import numpy as np
    import shapely
    from shapely.geometry import MultiPoint, Point
    from shapely.ops import unary_union
    keys = sorted(seeds)
    if len(keys) == 1:
        return {keys[0]: member}
    pts, lab, seen = [], [], set()
    for k in keys:
        for q in getattr(seeds[k], "geoms", [seeds[k]]):
            if q.is_empty:
                continue
            ring = q.exterior if q.geom_type == "Polygon" else q
            n = max(8, int(ring.length / step))
            for t in np.linspace(0.0, ring.length, n, endpoint=False):
                p = ring.interpolate(float(t))
                key = (round(p.x, 4), round(p.y, 4))
                if key in seen:
                    continue
                seen.add(key)
                pts.append(key)
                lab.append(k)
    env = member.envelope.buffer(10.0 + member.length)
    cells = shapely.voronoi_polygons(MultiPoint(pts), extend_to=env)
    region = {k: [] for k in keys}
    # each cell holds exactly one of the points: match them by containment
    tree = shapely.STRtree([Point(*p) for p in pts])
    for c in cells.geoms:
        hit = [int(i) for i in tree.query(c, predicate="covers")]
        if hit:
            region[lab[hit[0]]].append(c)
    parts = {}
    for k in keys:
        rg = unary_union(region[k]) if region[k] else None
        parts[k] = member.intersection(rg) if rg is not None else member.difference(member)
    return parts


def _affine(src, dst):
    """The least-squares affine map src -> dst (N x 2 each, N >= 3), as a function of points."""
    import numpy as np
    A = np.hstack([np.asarray(src, float), np.ones((len(src), 1))])
    M, *_ = np.linalg.lstsq(A, np.asarray(dst, float), rcond=None)
    return lambda P: np.hstack([np.asarray(P, float).reshape(-1, 2), np.ones((len(P), 1))]) @ M


def _marker(it, s):
    """An L2 place marker's centre, radius (picture px) and number (the engine's note: "numbered marker N")."""
    import re
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    g = unary_union([Polygon(r).buffer(0) for r in it.get("page_polygon_px") or [] if len(r) >= 3])
    if g.is_empty:
        return None
    m = re.search(r"(\d+)\s*$", str(it.get("note") or ""))
    return {"centre_px": [round(g.centroid.x * s, 2), round(g.centroid.y * s, 2)],
            "radius_px": round((g.area / 3.141592653589793) ** 0.5 * s, 2), "number": int(m.group(1)) if m else None}


def _scaled_ring(ring, s, nd=2):
    return [[round(float(x) * s, nd), round(float(y) * s, nd)] for x, y in ring]


def _scaled_polys(polys, s):
    return [[_scaled_ring(r, s) for r in p] for p in polys]


INK_TOL, INK_SHARE = 48, 0.5      # W7's pixel test: a barrier's pixels within INK_TOL per channel of its ink, at
# least INK_SHARE of them
PAPER_SHARE = 0.005               # W7's reader: a colour this share of the picture's pixels at least is its paper, a
# floor or a fill; a colour read off the picture within INK_TOL of one is never a barrier's ink (the floor would read
# as the barrier)
SEEN_STEP, SEEN_NEAR, SEEN_DIFF, SEEN_SHARE = 2.0, 2.0, 32, 0.6   # the coordinator's test that a held-out polygon is
# drawn (W7's measure): a point every SEEN_STEP px along its outline is seen where a pixel within SEEN_NEAR px of it,
# on or inside the outline grown by 1 px, differs by SEEN_DIFF or more (the most of R, G, B) from the median floor 3 to
# 6 px outside it; drawn when SEEN_SHARE of its points are seen. One drawn nowhere is a fault of the drawing: no rings
WAY_HIDDEN_PX = 12.0              # a barrier is painted over a drawn way where this length (px) of the way's line in it
# holds no way ink within 1.5 px (twice a wall's width: a line drawn across a way hides less): listed under covers
LINE_KINDS = {"L0": ("walkway", "crossing"), "L1": ("walkway", "crossing"),
              "L2": ("walkway", "crossing", "open_area"), "L3": ("walkway", "crossing", "open_area"),
              "L4": ("connection", "walkway", "crossing", "open_area")}   # the edges each level draws as a line


def _geom_px(polys):
    """The union of polygons in picture px ([exterior, hole, ...] each), or None."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    ps = []
    for p in polys or []:
        if p and len(p[0]) >= 3:
            g = shapely.make_valid(Polygon(p[0], [h for h in p[1:] if len(h) >= 3]))
            ps += [q for q in getattr(g, "geoms", [g]) if q.geom_type in ("Polygon", "MultiPolygon") and not q.is_empty]
    g = unary_union(ps) if ps else None
    return None if g is None or g.is_empty else g


def _poly_mask(picture, polys):
    """The picture's pixels whose centres lie inside the polygons (their holes left out), as W7's reader takes a
    barrier's pixels: a boolean array [y, x]."""
    import numpy as np
    import shapely
    H, W = picture.shape[:2]
    m = np.zeros((H, W), dtype=bool)
    G = _geom_px(polys)
    if G is None:
        return m
    x0, y0, x1, y1 = (int(v) for v in G.bounds)
    xs, ys = np.meshgrid(np.arange(max(0, x0), min(W, x1 + 1)), np.arange(max(0, y0), min(H, y1 + 1)))
    xs, ys = xs.ravel(), ys.ravel()
    if xs.size:
        inside = shapely.contains_xy(G, xs + 0.5, ys + 0.5)
        m[ys[inside], xs[inside]] = True
    return m


def common_colours(picture, share: float = PAPER_SHARE):
    """The colours (RGB) that make at least `share` of the picture's pixels: its paper, floors and fills."""
    import numpy as np
    px = picture[..., :3].astype(np.int32)
    packed = (px[..., 0] << 16) | (px[..., 1] << 8) | px[..., 2]
    vals, counts = np.unique(packed.ravel(), return_counts=True)
    return [((int(v) >> 16) & 255, (int(v) >> 8) & 255, int(v) & 255) for v in vals[counts >= share * packed.size]]


def _near(ink, colours) -> bool:
    """Whether the colour `ink` (hex) lies within INK_TOL per channel of one of `colours` (RGB)."""
    v = [int(ink[i:i + 2], 16) for i in (1, 3, 5)]
    return any(all(abs(v[i] - c[i]) <= INK_TOL for i in range(3)) for c in colours)


def _samples(geom, step: float = 1.0):
    """Points every `step` px along the lines of `geom` (a line, its parts, or a polygon's outline)."""
    import numpy as np
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        if g.geom_type == "Polygon":
            out += _samples(g.boundary, step)
            continue
        if g.geom_type != "LineString" or g.length <= 0:
            continue
        n = max(1, int(np.ceil(g.length / step)))
        out += [(q.x, q.y) for q in (g.interpolate(t) for t in np.linspace(0.0, g.length, n + 1))]
    return out


def _disc(picture, x, y, r):
    """The picture's pixels (xs, ys) whose centres lie within r px of (x, y)."""
    import numpy as np
    H, W = picture.shape[:2]
    xs, ys = np.meshgrid(np.arange(int(np.floor(x - r)), int(np.floor(x + r)) + 1),
                         np.arange(int(np.floor(y - r)), int(np.floor(y + r)) + 1))
    xs, ys = xs.ravel(), ys.ravel()
    k = ((xs + 0.5 - x) ** 2 + (ys + 0.5 - y) ** 2 <= r * r) & (xs >= 0) & (ys >= 0) & (xs < W) & (ys < H)
    return xs[k], ys[k]


def outline_seen(picture, polys, band=(3.0, 6.0), reach: float = 8.0) -> float:
    """The share of the points along the polygons' outline (SEEN_STEP apart) where a pixel within SEEN_NEAR px, on or
    inside the outline grown by 1 px, differs by SEEN_DIFF or more (the most of R, G, B) from the floor around: the
    median of the pixels outside the polygons `band` px from them, within `reach` px of the point. About 1 for an
    outline the picture draws, about 0 for one it draws nowhere (the coordinator's test, W7's measure)."""
    import numpy as np
    import shapely
    G = _geom_px(polys)
    pts = _samples(G, SEEN_STEP) if G is not None else []
    if not pts:
        return 0.0
    grown = G.buffer(1.0)
    rgb = picture[..., :3].astype(np.int32)
    seen = 0
    for x, y in pts:
        fx, fy = _disc(picture, x, y, reach)
        d = shapely.distance(G, shapely.points(fx + 0.5, fy + 0.5))
        out = (d >= band[0]) & (d <= band[1])
        nx, ny = _disc(picture, x, y, SEEN_NEAR)
        on = shapely.contains_xy(grown, nx + 0.5, ny + 0.5) if len(nx) else np.zeros(0, dtype=bool)
        if not out.any() or not on.any():
            continue
        floor = np.median(rgb[fy[out], fx[out]], axis=0)
        if (np.abs(rgb[ny[on], nx[on]] - floor[None]).max(axis=1) >= SEEN_DIFF).any():
            seen += 1
    return seen / len(pts)


def hidden_px(picture, geom, lines, inks) -> float:
    """The longest length (px) of one drawn way's line inside `geom` with no pixel of a way's ink (`inks`, hex) within
    1.5 px: what a barrier painted over the way hides."""
    import numpy as np
    if geom is None or not inks:
        return 0.0
    V = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in inks], dtype=np.int32)
    rgb = picture[..., :3].astype(np.int32)
    worst = 0.0
    for ln in lines:
        inside = ln.intersection(geom)
        pts = _samples(inside) if not inside.is_empty else []
        if not pts:
            continue
        off = 0
        for x, y in pts:
            nx, ny = _disc(picture, x, y, 1.5)
            if not (len(nx) and (np.abs(rgb[ny, nx][:, None, :] - V[None]) <= INK_TOL).all(-1).any()):
                off += 1
        worst = max(worst, inside.length * off / len(pts))
    return worst


def ink_share(picture, polys, ink) -> float:
    """The share of the picture's pixels under the polygons within INK_TOL per channel of `ink` (W7's pixel test)."""
    import numpy as np
    sel = _poly_mask(picture, polys)
    if not sel.any() or not ink:
        return 0.0
    v = np.array([int(ink[i:i + 2], 16) for i in (1, 3, 5)], int)
    return float((np.abs(picture[sel][:, :3].astype(int) - v[None]) <= INK_TOL).all(1).mean())


def ground_share(picture, polys, ink, reach: int = 4) -> float:
    """The share of the picture's pixels in a band `reach` px wide around the polygons (outside them) within INK_TOL
    per channel of `ink`."""
    import numpy as np
    from PIL import Image, ImageFilter
    sel = _poly_mask(picture, polys)
    grown = np.asarray(Image.fromarray(sel.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * reach + 1))) > 0
    band = grown & ~sel
    if not band.any() or not ink:
        return 0.0
    v = np.array([int(ink[i:i + 2], 16) for i in (1, 3, 5)], int)
    return float((np.abs(picture[band][:, :3].astype(int) - v[None]) <= INK_TOL).all(1).mean())


def _best_ink(picture, polys):
    """The colour (hex) that most of the picture's pixels under the polygons lie within INK_TOL of: the median and the
    commonest colours (to 8 levels a channel) tried; None without pixels."""
    import numpy as np
    sel = _poly_mask(picture, polys)
    if not sel.any():
        return None
    px = picture[sel][:, :3].astype(int)
    q, n = np.unique(px // 8, axis=0, return_counts=True)
    cands = [np.median(px, axis=0).round().astype(int)] + [c * 8 + 4 for c in q[np.argsort(-n)[:16]]]
    best = max(cands, key=lambda c: ((np.abs(px - c[None]) <= INK_TOL).all(1).mean(), -int(c.sum())))
    return "#%02x%02x%02x" % tuple(int(v) for v in best)


def page_share(picture, ink) -> float:
    """The share of all the picture's pixels within INK_TOL per channel of `ink`."""
    import numpy as np
    if not ink:
        return 0.0
    v = np.array([int(ink[i:i + 2], 16) for i in (1, 3, 5)], int)
    return float((np.abs(picture[..., :3].astype(int) - v) <= INK_TOL).all(-1).mean())


def _drawn_ink(picture, barrier, georef):
    """The ink a barrier the picture does not hold is drawn in, for its `not_recorded` entry (a reader counts it as
    barrier ink over the whole picture): its drawn item's ink (an L2 flat box's rim; its fill is the page's colour),
    else the engine's ink for it, never a colour read off the picture (a blend of the ink with the ground or a word's)
    and never one that half the picture holds (the page's); None where neither (an illustrated model: the picture's own
    colours)."""
    of = barrier.get("of")
    inks = [it.get("ink") for it in georef.get("drawn_items", []) if of is not None and it.get("source") == of]
    return next((c for c in inks + [barrier.get("ink")] if c and page_share(picture, c) < INK_SHARE), None)


def _median_ink(picture, polys) -> str:
    """The median colour of the picture's pixels under the polygons (hex)."""
    import numpy as np
    sel = _poly_mask(picture, polys)
    if not sel.any():
        return None
    c = np.median(picture[sel][:, :3], axis=0).round().astype(int)
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def build(georef: dict, spec: dict, drawn_graph: dict, gt_graph: dict, area: str, level: str,
          picture_size: list, labels: dict = None, rows: dict = None, picture=None) -> dict:
    """The marks file of one level from the engine's records of its drawing (``rows``: ``read_rows`` of the area's
    episode rows, for the goals' zones; ``picture``: the level's picture as an array, for an ink the engine does not
    record)."""
    import numpy as np
    from shapely.geometry import MultiPoint, Polygon, box
    from shapely.ops import unary_union
    lms = {l["id"]: l for l in spec.get("landmarks", [])}
    xy = {n["id"]: (float(n["x"]), float(n["y"])) for n in gt_graph.get("nodes", [])}
    place_of = {}
    for n in drawn_graph.get("nodes", []):
        for g in n.get("branch_set") or [n.get("gstar_node")]:
            place_of.setdefault(g, n["id"])
    s = float(picture_size[0]) / float(georef["page_sizes"]["master_px"][0])
    reader = (georef["page_sizes"].get("reader_px") or picture_size)
    k_reader = float(picture_size[0]) / float(reader[0])
    bq = georef.get("body_quad_px_master")
    body = Polygon(bq).buffer(0) if bq else (box(*georef["body_box_px_master"]) if georef.get("body_box_px_master")
                                             else None)
    names = {}
    for lab in (labels or {}).get("labels", []):
        b = lab.get("page_box_px")
        if lab.get("target") is not None and b:
            names.setdefault(str(lab["target"]), []).append([round(float(v) * k_reader, 2) for v in b])
    # the world through the level's drawn places (an affine fit of the G* places to their drawn places: for the
    # pairing of rings and pieces only)
    pairs = []
    for n in drawn_graph.get("nodes", []):
        w_ = n.get("true_xy") or xy.get(n.get("gstar_node"))
        uv, k_ = (n.get("uv_master"), s) if n.get("uv_master") is not None else (n.get("uv"), k_reader)
        if w_ is not None and uv is not None:
            pairs.append((w_, [float(uv[0]) * k_, float(uv[1]) * k_]))
    to_px = _affine([p for p, _ in pairs], [q for _, q in pairs]) if len(pairs) >= 3 else None
    ink = georef.get("ink_record") or {}
    open_ids = {o["id"] for o in ink.get("open_areas", [])}

    def cut(polys):
        g = unary_union(polys) if polys else None
        if g is not None and body is not None:
            g = g.intersection(body)
        if g is None or g.is_empty:
            return []
        return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and not q.is_empty]

    def name_of(target, rings):
        nb = names.get(target)
        if not nb:
            return None, None
        if not rings:
            return None, nb[0]
        bx = box(*nb[0])
        d = [Polygon(r).buffer(0).distance(bx) for r in rings]
        return int(min(range(len(rings)), key=lambda i: (round(d[i], 3), i))), nb[0]

    def pair_rings(rings, fw, pieces):
        """The pieces each ring stands for: one ring all the mark's pieces; several rings each its nearest pieces."""
        if len(rings) == 1 or to_px is None or len(pieces) <= 1:
            return [list(pieces) for _ in rings]
        imgs = {k: Polygon(to_px(np.asarray(fw[k], float))).buffer(0) for k in pieces}
        out = []
        for r in rings:
            R_ = Polygon(r).buffer(0)
            hit = [k for k in pieces if imgs[k].area > 0 and
                   R_.intersection(imgs[k]).area >= 0.25 * min(imgs[k].area, max(R_.area, 1e-9))]
            out.append(hit or [int(min(pieces, key=lambda k: (imgs[k].distance(R_), k)))])
        return out

    def footprints(lid, rp, n_rings):
        """(footprint_world per ring, rule, zone digest, zone trips). A goal's ring stands for the zone members that
        hold its pieces (each piece in the member that holds most of it; a piece that meets no member has no home and
        is no seed); a member several rings stand for is split between them, each the part nearest its own pieces
        (``split_zone``); a member no ring's pieces lie in (its pieces not drawn on this level) is split between all
        the rings that stand for a member, the same way (W2's rule: each ring takes the part of the zone nearest its
        own piece). The rings' parts tile the whole zone: one ring takes all of it. A ring whose pieces all lie outside
        the zone takes none of it (footprint []). A goal whose zone meets none of the drawn pieces keeps the pieces
        rule (its zone is not where it is drawn: for the helper who keeps the rows to settle)."""
        lm = lms.get(lid) or {}
        fw = _rings(lm.get("footprint_world"))
        geo = [Polygon(r).buffer(0) for r in fw]
        z = (rows or {}).get(lid)
        if z is not None and geo:
            members = [unary_union([Polygon(r).buffer(0) for r in m["footprint"] if len(r) >= 3]).buffer(0)
                       for m in z["members"]]
            home = []
            for g in geo:
                areas = [members[j].intersection(g).area for j in range(len(members))]
                best = max(range(len(members)), key=lambda j: (areas[j], -j)) if members else None
                home.append(best if best is not None and areas[best] > 0.0 else None)
            of_ring = [sorted({home[i] for i in rp[k] if home[i] is not None}) for k in range(n_rings)]
            every = {k: unary_union([geo[i] for i in rp[k] if home[i] is not None])
                     for k in range(n_rings) if of_ring[k]}
            if every:
                parts = [[] for _ in range(n_rings)]
                for j in range(len(members)):
                    ks = [k for k in range(n_rings) if j in of_ring[k]]
                    seeds = {k: unary_union([geo[i] for i in rp[k] if home[i] == j]) for k in ks} if ks else every
                    for k, part in split_zone(members[j], seeds).items():
                        parts[k].append(part)
                return ([_poly_list(unary_union(p)) if len(p) > 1 else _poly_list(p[0]) if p else [] for p in parts],
                        RULE_ZONE, z["sha256"], list(z["trips"]))
        out = []
        for k in range(n_rings):
            idx = rp[k] if k < len(rp) else []
            if not idx:
                out.append([])
            elif n_rings == 1 and len(idx) > 1:
                out.append(_poly_list(MultiPoint(np.vstack([np.asarray(fw[i], float) for i in idx])).convex_hull))
            else:
                out.append(_poly_list(unary_union([geo[i] for i in idx])))
        return out, RULE_PIECES, None, []

    marks = []
    for it in georef.get("drawn_items", []):
        src = it.get("source")
        if it["kind"] not in (*KINDS, "landmark") or not isinstance(src, str) or src not in lms:
            continue
        parts = cut([Polygon(r).buffer(0) for r in it.get("page_polygon_px") or [] if len(r) >= 3])
        rings = [_scaled_ring(list(q.exterior.coords)[:-1], s) for q in parts]
        if not rings:
            continue
        lm = lms[src]
        fw = _rings(lm.get("footprint_world"))
        all_pieces = len(fw)
        pieces = front_pieces(lm, xy) if level in ("L2", "L3", "L4") else list(range(all_pieces))
        rp = pair_rings(rings, fw, pieces)
        kind = "area word" if _is_word(it) else _kind(it)
        npc, nbox = name_of(src, rings)
        fn = lm.get("front_node")
        fpw, rule, zsha, ztrips = footprints(src, rp, len(rings))
        marks.append({"landmark": src, "kind": kind, "item_kind": it["kind"], "step": it.get("step"),
                      "outline_px": rings, "pieces": pieces, "pieces_of": all_pieces,
                      "front_node": fn, "front_place": place_of.get(fn),
                      "form": FORMS.get(kind, "glyph"), "rings_pieces": rp, "name_piece": npc, "name_box_px": nbox,
                      "marker": _marker(it, s) if it["kind"] == "marker" else None,
                      "open_area": None,
                      "truth": {"front_node": fn, "front_place": place_of.get(fn), "gstar_node": fn,
                                "true_xy": list(xy[fn]) if fn in xy else None, "footprint_world": fpw,
                                "footprint_rule": rule, "zone_sha256": zsha, "zone_trips": ztrips}})
    # every other label target of the level: the hub, an area, a landmark named but not drawn (its word only)
    drawn = {m["landmark"] for m in marks}
    shown = {it.get("source") for it in georef.get("drawn_items", [])
             if it["kind"] in ("hub", "area") and isinstance(it.get("source"), str)}
    for t in sorted((set(names) | shown) - drawn):
        if t.startswith("exit_") or t.startswith("road_"):
            continue
        its = [it for it in georef.get("drawn_items", []) if it.get("source") == t and it["kind"] in ("hub", "area")]
        parts = cut([Polygon(r).buffer(0) for it in its for r in it.get("page_polygon_px") or [] if len(r) >= 3])
        rings = [_scaled_ring(list(q.exterior.coords)[:-1], s) for q in parts]
        ik = its[0]["kind"] if its else None
        kd = ("area word" if _is_word(its[0]) else ik) if its else "word only"
        npc, nbox = name_of(t, rings)
        lm = lms.get(t) or {}
        fn = lm.get("front_node")
        marks.append({"landmark": t, "kind": kd, "item_kind": ik, "step": its[0].get("step") if its
                      else None, "outline_px": rings, "pieces": None, "pieces_of": None,
                      "front_node": fn, "front_place": place_of.get(fn),
                      "form": FORMS.get(kd, "glyph") if rings else "word only", "rings_pieces": None,
                      "name_piece": npc, "name_box_px": nbox, "marker": None,
                      "open_area": t if (t in open_ids and rings) else None,
                      "truth": {"front_node": fn, "front_place": place_of.get(fn), "gstar_node": fn,
                                "true_xy": list(xy[fn]) if fn in xy else None, "footprint_world": [[] for _ in rings],
                                "footprint_rule": RULE_PIECES, "zone_sha256": None, "zone_trips": []}})
    barriers, held_out, hiding = [], [], []
    why = ("drawn, but too thin or too mixed in the picture for its pixels to hold one ink (under %d %% within %d per "
           "channel)" % (INK_SHARE * 100, INK_TOL))
    common = common_colours(picture) if picture is not None else []
    floors = _geom_px([[_scaled_ring(r, s) for r in o["polygon_px"]] for o in ink.get("open_areas", [])
                       if o.get("drawn_as") == "floor" and o.get("polygon_px")])
    hides = _geom_px([q for c in ink.get("covers", []) for q in _scaled_polys(c["rings_px"], s)])
    lines = []
    if picture is not None:
        from shapely.geometry import LineString
        for e in drawn_graph.get("edges", []):
            if e.get("kind") in LINE_KINDS.get(level, ()) and len(e.get("polyline_px") or []) >= 2:
                ln = LineString([(float(x), float(y)) for x, y in e["polyline_px"]])
                ln = ln.difference(floors) if floors is not None else ln          # a room drawn as floor: no line
                ln = ln.difference(hides) if hides is not None else ln            # what the engine records it hides
                if not ln.is_empty:
                    lines.append(ln)
    way_inks = sorted({it["ink"] for it in georef.get("drawn_items", [])
                       if it.get("kind") in ("way", "crossing") and it.get("ink")})
    for b in ink.get("barriers", []):
        polys = _scaled_polys(b["rings_px"], s)
        colour = b.get("ink")
        if picture is not None:
            # a barrier painted over a drawn way hides it there: listed under covers as well (its polygons)
            if hidden_px(picture, _geom_px(polys), lines, way_inks) >= WAY_HIDDEN_PX:
                hiding.append({"id": b["id"], "kind": b["kind"], "of": b.get("of"), "rings_px": polys})
            # the ink is the colour its pixels have (their centres in the polygon, as W7's reader takes them): the
            # engine's when they hold it (W7's pixel test, INK_TOL and INK_SHARE, on each polygon), else the colour
            # most of them hold (a box's fill under its rim's ink); a polygon whose pixels hold no one ink is listed as
            # not recorded, with its rings where the picture draws it (outline_seen), never shipped as a barrier
            if colour is None or ink_share(picture, polys, colour) < INK_SHARE:
                best = _best_ink(picture, polys)
                if b.get("ink") is None:
                    # the engine drew the picture's own colours there (an illustrated model): read them off it
                    colour = best
                else:
                    # the engine's ink is not what the pixels hold: the picture's colour is taken only where it stands
                    # out from the ground around the polygons (a polygon the picture draws nowhere holds the ground's)
                    # and from the paper, floors and fills of the whole picture (PAPER_SHARE: a plan's white or black
                    # would make its floor read as the barrier)
                    colour = (best if best and ground_share(picture, polys, best) < INK_SHARE
                              and not _near(best, common) else None)
            keep = [p for p in polys if colour and ink_share(picture, [p], colour) >= INK_SHARE]
            if len(keep) < len(polys):
                out_ = [p for p in polys if p not in keep]
                seen = outline_seen(picture, out_)
                reason = why if not keep else "%d of its %d polygons %s" % (len(polys) - len(keep), len(polys), why)
                if seen < SEEN_SHARE:
                    reason += ("; not drawn: %d %% of its outline differs from the floor around (a fault of the "
                               "drawing, no rings)" % int(100 * seen))
                held_out.append({"id": b["id"] if not keep else b["id"] + "_rest", "kind": b["kind"],
                                 "of": b.get("of"), "rings_px": out_ if seen >= SEEN_SHARE else [],
                                 "ink": _drawn_ink(picture, b, georef), "reason": reason})
            if not keep:
                continue
            polys = keep
        barriers.append({"id": b["id"], "kind": b["kind"], "of": b.get("of"), "rings_px": polys, "ink": colour,
                         "width_px": None if b.get("width_px") is None else round(float(b["width_px"]) * s, 2),
                         "drawn_as": b.get("drawn_as")})
    opens = [{"id": o["id"], "kind": o["kind"], "drawn_as": o["drawn_as"],
              "polygon_px": [_scaled_ring(r, s) for r in o["polygon_px"]],
              "openings_px": [_scaled_ring(q, s) for q in o.get("openings_px") or []], "ink": o.get("ink"),
              "width_px": None if o.get("width_px") is None else round(float(o["width_px"]) * s, 2)}
             for o in ink.get("open_areas", []) if o.get("polygon_px")]
    covers = [{"id": c["id"], "kind": c["kind"], "of": c.get("of"), "rings_px": _scaled_polys(c["rings_px"], s)}
              for c in ink.get("covers", [])] + hiding
    missing = [dict({k: m.get(k) for k in MISSING_KEYS}, rings_px=_scaled_polys(m.get("rings_px") or [], s))
               for m in ink.get("not_recorded", [])] if ink else [
        {"id": "not_recorded_1", "kind": "ink", "of": None, "rings_px": [], "ink": None,
         "reason": "the engine recorded no ink for this level (before 1.8.1's ink record)"}]
    missing += held_out
    return {"schema": SCHEMA, "area": area, "level": level,
            "picture": {"store_path": f"maps/{level}/map.png", "size_px": [int(picture_size[0]), int(picture_size[1])],
                        "frame": "the map picture's pixels after the page's rotation: x right, y down"},
            "rule": "the map engine's records of the drawing (georef drawn items and ink record, labels, drawn graph, "
                    "area spec) and the goals' zones of the episode rows",
            "marks": marks, "barriers": barriers, "open_areas": opens, "covers": covers, "not_recorded": missing}


def _ring_ok(r, n=3):
    return isinstance(r, list) and len(r) >= n and all(isinstance(p, list) and len(p) == 2 for p in r)


def _polys_ok(v):
    return isinstance(v, list) and v and all(isinstance(p, list) and p and all(_ring_ok(r, 4) for r in p) for p in v)


def problems(doc) -> List[str]:
    """What is wrong with a marks file (empty: nothing)."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"not a {SCHEMA} document"]
    out = []
    if doc.get("level") not in ("L0", "L1", "L2", "L3", "L4"):
        out.append("level must be one of L0 to L4")
    size = (doc.get("picture") or {}).get("size_px")
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) and v > 0 for v in size)):
        out.append("picture.size_px must be [width, height]")
    for key in ("marks", "barriers", "open_areas", "covers", "not_recorded"):
        if not isinstance(doc.get(key), list):
            out.append(f"{key} must be a list")
    for i, m in enumerate(doc.get("marks") if isinstance(doc.get("marks"), list) else []):
        if not isinstance(m, dict) or sorted(m) != sorted(MARK_KEYS):
            out.append(f"marks[{i}] must hold exactly {list(MARK_KEYS)}")
            continue
        rings = m["outline_px"]
        what = f"marks[{i}] ({m['landmark']})"
        if not (isinstance(rings, list) and all(_ring_ok(r) for r in rings)):
            out.append(f"{what}: outline_px must be rings of three points or more")
            continue
        if not rings and m["form"] != "word only":
            out.append(f"{what}: a mark without an outline is a word only")
        if m["pieces"] is not None:
            if not (rings and isinstance(m["pieces"], list) and all(
                    isinstance(k, int) and 0 <= k < m["pieces_of"] for k in m["pieces"])):
                out.append(f"{what}: pieces must be indices of its footprint's pieces")
            if not (isinstance(m["rings_pieces"], list) and len(m["rings_pieces"]) == len(rings) and all(
                    isinstance(rp, list) and all(isinstance(k, int) and 0 <= k < m["pieces_of"] for k in rp)
                    for rp in m["rings_pieces"])):
                out.append(f"{what}: rings_pieces must give the pieces of each ring")
        t = m["truth"]
        if not (isinstance(t, dict) and sorted(t) == sorted(TRUTH_KEYS)):
            out.append(f"{what}: truth must hold exactly {list(TRUTH_KEYS)}")
            continue
        if not (isinstance(t["footprint_world"], list) and len(t["footprint_world"]) == len(rings)):
            out.append(f"{what}: truth.footprint_world must give one list of polygons per ring")
        if t["footprint_rule"] not in (RULE_ZONE, RULE_PIECES):
            out.append(f"{what}: truth.footprint_rule must be {RULE_ZONE!r} or {RULE_PIECES!r}")
        if (t["footprint_rule"] == RULE_ZONE) != bool(t["zone_sha256"]):
            out.append(f"{what}: a zone's footprint names its digest, no other")
        nb = m["name_box_px"]
        if nb is not None and not (isinstance(nb, list) and len(nb) == 4):
            out.append(f"{what}: name_box_px must be [x0, y0, x1, y1] or null")
        if m["name_piece"] is not None and not (isinstance(m["name_piece"], int) and 0 <= m["name_piece"] < len(rings)):
            out.append(f"{what}: name_piece must index its rings or be null")
        mk = m["marker"]
        if mk is not None and not (isinstance(mk, dict) and sorted(mk) == ["centre_px", "number", "radius_px"]):
            out.append(f"{what}: marker must be {{centre_px, radius_px, number}} or null")
    for key, keys, poly_key in (("barriers", BARRIER_KEYS, "rings_px"), ("covers", COVER_KEYS, "rings_px")):
        for i, b in enumerate(doc.get(key) if isinstance(doc.get(key), list) else []):
            if not (isinstance(b, dict) and sorted(b) == sorted(keys) and _polys_ok(b[poly_key])):
                out.append(f"{key}[{i}] must hold exactly {list(keys)}, {poly_key} polygons of closed rings")
    for i, o in enumerate(doc.get("open_areas") if isinstance(doc.get("open_areas"), list) else []):
        if not (isinstance(o, dict) and sorted(o) == sorted(OPEN_KEYS) and _polys_ok([o["polygon_px"]])
                and isinstance(o["openings_px"], list) and all(_ring_ok(q, 2) and len(q) == 2
                                                                for q in o["openings_px"])):
            out.append(f"open_areas[{i}] must hold exactly {list(OPEN_KEYS)}: one polygon, its openings segments")
    for i, m in enumerate(doc.get("not_recorded") if isinstance(doc.get("not_recorded"), list) else []):
        if not (isinstance(m, dict) and sorted(m) == sorted(MISSING_KEYS)
                and (m["rings_px"] == [] or _polys_ok(m["rings_px"]))):
            out.append(f"not_recorded[{i}] must hold exactly {list(MISSING_KEYS)}, rings_px polygons of closed rings "
                       f"or none")
    return out


def main(argv=None) -> int:
    import numpy as np
    from PIL import Image
    args = (argv or sys.argv[1:])
    out, area, level, dest = args[:4]
    rows = read_rows(args[4]) if len(args) > 4 else None
    t = os.path.join(out, "truth", area)
    pic = Image.open(os.path.join(out, "maps", area, level, "map_2000.png")).convert("RGB")
    doc = build(json.load(open(os.path.join(t, level, "georef_PRIVATE.json"))),
                json.load(open(os.path.join(out, "areas", area + ".json"))),
                json.load(open(os.path.join(t, level, "drawn_graph_PRIVATE.json"))),
                json.load(open(os.path.join(t, "gt_graph", "gt_graph.json"))), area, level, list(pic.size),
                json.load(open(os.path.join(t, level, "labels_PRIVATE.json"))), rows, np.asarray(pic))
    bad = problems(doc)
    if bad:
        print("\n".join(bad))
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "w") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    print(f"{area} {level}: {len(doc['marks'])} marks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
