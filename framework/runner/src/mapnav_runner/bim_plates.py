"""Number plates beside a BIM floor's numbered rooms (DECISIONS fw-53 (4)): the floor's plates layer, and the worlds
that carry it, each a whole pinned stage of its own (``mapnav_eval.scenes.bim_plates``).

    ./mapnav area plates <A> --pin --worlds W0,t44,...   make the floor's plates layer, install and measure each named
                                                         world with it, and pin them (``data/bim/plates/<A>.usda``,
                                                         ``data/bim/plates_<A>.json``, the world files
                                                         ``data/bim/worlds/<A>/plates/<world>.json``)
    ./mapnav area plates <A> --pin --worlds ... --height-m 1.2
                                                         the same with each board's centre that high over the walkway's
                                                         floor, in place of the front camera's eye height
                                                         (``plate_height``)
    ./mapnav area plates <A>                             another machine: make the layer again (at the height its
                                                         record names) and say whether it is the pinned bytes; install
                                                         and measure every pinned world here
    ./mapnav area plates <A> --pin --edits FILE          pin edited worlds (W0 with an edit of ours) beside the pinned
                                                         ones (``bim_edits``)

WHERE A PLATE GOES (``plates``; inputs: the floor's numbered plan's labels, its pinned G*, W0's geometry product; nothing
is placed by hand). A numbered room is a label of M0 (``bim_numbered``: its place's outer ring). Its **entrances** are
the crossings of G*'s edges with that ring (``crossings``), those within ``CLUSTER_M`` of each other with a like
boundary normal one entrance (``entrances``). An entrance is the room's **door to a walkway** when, G* cut at the ring
and the room's inside taken out, the piece the crossing leads out to is longer than the room's own inside walk
(``walkway_lengths``); otherwise what lies beyond is the room's own annex (a balcony, a closet reached only through it)
and gets no plate. At each door to a walkway one plate stands outside the room, facing out (the boundary's outward
normal), beside the opening: horizontal rays at the plate's height toward the room, cast from the walkway against W0's
truth triangles (every door left out, ``GeometryProduct.truth_triangles``), find the first wall face at least
``FACE_MIN_M`` outside the boundary going sideways from the entrance (the jamb), and the plate goes ``GAP_M`` past it
where the face is flat within ``FLAT_M`` under the whole board, ``OFF_WALL_M`` in front of it: on the viewer's right
first, else the left (``place``). With no such wall on either side within ``SCAN_MAX_M`` the plate stands at the
boundary, right of the entrance (recorded ``on_wall`` false). Its board's centre is at the front camera's eye height
(``mapnav_eval.sim.params.CameraConfig.height_m``) above the walkway's floor (the crossing edge's lower G* node level).
Two plates whose boards would overlap: the later one takes its other side. A pin may name another height
(``--height-m``, ``plate_height``; 1.2 m is the lowest height accessibility codes allow for a sign's characters, about
48 in): the rays and the boards are then at that height, the record keeps it among its inputs (``eye_height_m``) and
its rule names it, and another machine makes the layer at the height its record names. Pinned today: the eye height.

WHAT A PLATE IS (``layer_text``). A board (``BOARD_RGB``, ``DEPTH_M`` deep) and its number (``TEXT_RGB``, flat quads
``PROUD_M`` in front of the board): the number drawn by Pillow in M0's own font (``bim_numbered.FONT``) at ``EM_PX``,
its ink as rectangles (each row's runs merged down while equal), scaled so a digit is ``TEXT_M`` high, the board
``MARGIN_M`` wider and taller than the ink. The bitmap's columns run to the viewer's right and its rows down, so the
number reads unmirrored from the walkway. ``UsdPreviewSurface`` materials and ``primvars:displayColor``; no physics
schema and no class label anywhere: PhysX never meets a plate, the stage truth leaves every plate out
(``no_collision_api``) and the obstacle census never counts one. One layer per floor, the same in every world.

THE PIN (``data/bim/plates_<A>.json``, ``mapnav_eval.scenes.bim_plates.SCHEMA``): the layer's file, sha256 and bytes, the
keys its bytes depend on (``pin_keys``: this module's code, the font, Pillow's and FreeType's versions, and the inputs:
the labels' and G*'s pins, W0's product key, the eye height), the plates (room, entrance, position, yaw, side, whether
on a wall) and the rooms left without a plate, and per world its base, its plated root and its measured stage
identity. A world's stage is measured by installing it here (``mapnav_eval.scenes.bim_plates.prepare``: the base scene
must be prepared here). Re-pinning is on purpose: the record is taken away first.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

KIND = "number_plates"
CLUSTER_M = 1.0                 # crossings of one room this near (and alike in normal) are one entrance
CLUSTER_COS = 0.7               # ... their boundary normals within about 45 degrees
WALK_OUT_M = 0.6                # how far along the crossing's G* edge the walkway is looked for
START_M = (0.3, 1.2)            # a ray starts this far out from the boundary, at least and at most
FACE_MIN_M = 0.03               # a wall face lies at least this far outside the boundary
SCAN_STEP_M = 0.05              # the sideways scan's step
SCAN_MAX_M = 2.5                # and its reach from the entrance's centre
GAP_M = 0.10                    # between the jamb and the board
FLAT_M = 0.02                   # the wall face under the whole board varies at most this much
OFF_WALL_M = 0.002              # the board's back stands this far in front of the face
TEXT_M = 0.10                   # a digit's height: 16 px at 4 m in the front camera's 1280 px frame, 8 px as received
MARGIN_M = 0.03                 # the board around the ink
DEPTH_M = 0.01                  # the board's depth
PROUD_M = 0.001                 # the number in front of the board
EM_PX = 96                      # the number's drawing size (a digit about 73 px high: 1.4 mm a pixel)
INK_LEVEL = 128                 # a drawn pixel at least this bright is ink
BOARD_RGB = (0.92, 0.92, 0.92)
TEXT_RGB = (0.02, 0.02, 0.02)
ROOT_PRIM = "MapnavPlates"
MADE_BY = "mapnav_runner.bim_plates/1"
RULE = ("a plate outside each numbered room's door to a walkway (a crossing of G* with the room's ring whose outside "
        "piece of G*, the room's inside taken out, is longer than the room's own inside walk), facing out, beside the "
        "opening on W0's wall (rays at the plate's height from the walkway: the first wall face 3 cm or more outside "
        "the boundary, the board 0.10 m past it where the face is flat under it; right as seen from the walkway, else "
        "left; standing at the boundary where no wall is within 2.5 m), its centre at the front camera's eye height "
        "above the walkway's floor; a light board with the number in M0's bold font, 0.10 m digits; no collider, no "
        "class label; one layer per floor, the same in every world (mapnav_runner.bim_plates)")


class PlatesRefused(Exception):
    """The plates cannot be made or pinned as the rule says."""


# ----- the rooms and their entrances ----------------------------------------------------------------------------------
def numbered_rooms(labels_doc: dict) -> List[dict]:
    """M0's numbered places: {text, place, ring} per label (its place's outer ring, closed)."""
    out = []
    for lab in labels_doc["labels"]:
        if lab.get("kind") != "place":
            continue
        ring = [tuple(float(v) for v in p) for p in lab["footprint"]]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        out.append({"text": lab["text"], "place": lab["target"], "ring": ring})
    return out


def _signed_area(ring) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:])) / 2


def inside(pt, ring) -> bool:
    """Whether a point lies inside a closed ring (even-odd)."""
    x, y = pt
    c = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def _cross(p, q, a, b) -> Optional[Tuple[float, float]]:
    """(t along p->q, u along a->b) where two segments meet, or None (parallel ones never)."""
    rx, ry, sx, sy = q[0] - p[0], q[1] - p[1], b[0] - a[0], b[1] - a[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-12:
        return None
    wx, wy = a[0] - p[0], a[1] - p[1]
    t, u = (wx * sy - wy * sx) / den, (wx * ry - wy * rx) / den
    return (t, u) if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0 else None


def crossings(ring, edges: Sequence[dict], levels: Dict[str, float]) -> List[dict]:
    """Every crossing of a G* edge's polyline with the ring: its point ``c``, the boundary's outward normal ``n``, the
    edge, where along its polyline (``s``: segment index plus fraction) and the walkway's floor level (``level``: the
    level of the edge's node outside the ring; of its lower node when both or neither are)."""
    out = []
    ccw = _signed_area(ring) > 0
    for e in edges:
        pl = [tuple(p) for p in e["polyline"]]
        ends = [(float(levels[e["u"]]), inside(pl[0], ring)), (float(levels[e["v"]]), inside(pl[-1], ring))]
        outside = [lev for lev, held in ends if not held]
        level = outside[0] if len(outside) == 1 else min(lev for lev, _ in ends)
        seen = []
        for i, (p, q) in enumerate(zip(pl, pl[1:])):
            for a, b in zip(ring, ring[1:]):
                hit = _cross(p, q, a, b)
                if hit is None:
                    continue
                c = (p[0] + hit[0] * (q[0] - p[0]), p[1] + hit[0] * (q[1] - p[1]))
                if any(abs(c[0] - o[0]) < 1e-6 and abs(c[1] - o[1]) < 1e-6 for o in seen):
                    continue                    # a vertex shared by two segments: one crossing
                seen.append(c)
                dx, dy = b[0] - a[0], b[1] - a[1]
                norm = math.hypot(dx, dy)
                n = (dy / norm, -dx / norm) if ccw else (-dy / norm, dx / norm)
                out.append({"c": c, "n": n, "edge": e["id"], "s": i + hit[0], "level": level})
    return out


def entrances(cr: List[dict]) -> List[List[dict]]:
    """The crossings grouped into entrances: one joins a group holding a crossing within ``CLUSTER_M`` whose normal is
    alike (cosine above ``CLUSTER_COS``), in crossing order."""
    groups: List[List[dict]] = []
    for x in cr:
        for g in groups:
            if any(math.dist(x["c"], y["c"]) <= CLUSTER_M and x["n"][0] * y["n"][0] + x["n"][1] * y["n"][1] > CLUSTER_COS
                   for y in g):
                g.append(x)
                break
        else:
            groups.append([x])
    return groups


def _point_at(pl, s: float):
    i = min(int(s), len(pl) - 2)
    f = s - i
    return (pl[i][0] + f * (pl[i + 1][0] - pl[i][0]), pl[i][1] + f * (pl[i + 1][1] - pl[i][1]))


def _length(pl, s0: float, s1: float) -> float:
    pts = [_point_at(pl, s0)] + [tuple(pl[k]) for k in range(int(math.floor(s0)) + 1, int(math.ceil(s1)))
                                  if s0 < k < s1] + [_point_at(pl, s1)]
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def walkway_lengths(ring, edges: Sequence[dict], cr: List[dict]) -> Tuple[float, List[float]]:
    """(the room's inside walk, for each crossing of ``cr`` the walk of the G* piece it leads out to): G* cut at the
    ring, its inside pieces taken out, the rest joined at shared nodes."""
    parent: Dict[str, str] = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    by_edge: Dict[str, List[Tuple[float, int]]] = {}
    for k, x in enumerate(cr):
        by_edge.setdefault(x["edge"], []).append((x["s"], k))
    inside_m, pieces = 0.0, []
    for e in edges:
        pl = [tuple(p) for p in e["polyline"]]
        cuts = sorted(by_edge.get(e["id"], []))
        stops = [(0.0, f"n:{e['u']}")] + [(s, f"x:{k}") for s, k in cuts] + [(len(pl) - 1.0, f"n:{e['v']}")]
        for (s0, a), (s1, b) in zip(stops, stops[1:]):
            length = _length(pl, s0, s1)
            mid = _point_at(pl, (s0 + s1) / 2)
            if inside(mid, ring):
                inside_m += length
            else:
                pieces.append((a, b, length))
                parent[find(a)] = find(b)
    total: Dict[str, float] = {}
    for a, _, length in pieces:
        total[find(a)] = total.get(find(a), 0.0) + length
    return inside_m, [total.get(find(f"x:{k}"), 0.0) for k in range(len(cr))]


# ----- where a plate goes ---------------------------------------------------------------------------------------------
def _ray_hits(tris: np.ndarray, o: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Distances along the unit ``d`` from ``o`` to every triangle it meets (either face)."""
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    pv = np.cross(d, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = o - v0
    u = (tv * pv).sum(1) * inv
    qv = np.cross(tv, e1)
    v = (qv * d).sum(1) * inv
    t = (e2 * qv).sum(1) * inv
    return t[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)]


def _walk_out(x: dict, edges_by_id: Dict[str, dict]) -> float:
    """How far (along the boundary's normal) the crossing's G* edge runs outside the boundary within ``WALK_OUT_M`` of
    walk either way: where the walkway is."""
    pl = [tuple(p) for p in edges_by_id[x["edge"]]["polyline"]]
    best = 0.0
    for sign in (1, -1):
        s, walked = x["s"], 0.0
        pos = _point_at(pl, s)
        while walked < WALK_OUT_M:
            nxt = math.floor(s) + 1 if sign == 1 else math.ceil(s) - 1
            if nxt < 0 or nxt > len(pl) - 1:
                break
            target = tuple(pl[nxt])
            step = math.dist(pos, target)
            take = min(step, WALK_OUT_M - walked)
            if step > 0:
                pos = (pos[0] + (target[0] - pos[0]) * take / step, pos[1] + (target[1] - pos[1]) * take / step)
            walked += take
            s = float(nxt)
        best = max(best, (pos[0] - x["c"][0]) * x["n"][0] + (pos[1] - x["c"][1]) * x["n"][1])
    return best


def _near(tris: np.ndarray, c, reach: float, z0: float, z1: float) -> np.ndarray:
    """The triangles within ``reach`` of ``c`` (horizontally) that reach into the heights ``z0``..``z1``."""
    near = tris[np.abs(tris[..., :2] - c).max(axis=(1, 2)) < reach]
    return near[(near[..., 2].min(axis=1) <= z1) & (near[..., 2].max(axis=1) >= z0)].astype(float)


def place(entrance: List[dict], tris: np.ndarray, solid: np.ndarray, width: float, eye_m: float,
          edges_by_id: Dict[str, dict], sides=(1, -1)) -> dict:
    """One plate at an entrance (module docstring): its board's back centre ``xyz``, its outward normal, its yaw (the
    board's x axis: the viewer's right), the side taken (right as seen from the walkway), whether a wall stands behind
    it and whether it is seen from the walkway in front of the entrance. ``tris``: W0's truth triangles (every door
    left out: a wall face is looked for on them); ``solid``: every triangle of W0 as it stands (doors closed: what a
    camera sees past)."""
    c = np.mean([x["c"] for x in entrance], axis=0)
    n = np.mean([x["n"] for x in entrance], axis=0)
    n = n / np.linalg.norm(n)
    right = np.array([-n[1], n[0]])                 # the viewer's right, facing the plate from the walkway: (-n) x z
    z = min(x["level"] for x in entrance) + eye_m
    start = min(max(max(_walk_out(x, edges_by_id) for x in entrance), START_M[0]), START_M[1])
    reach = SCAN_MAX_M + width + GAP_M + start + 0.5
    near = _near(tris, c, reach, z, z)
    blocks = _near(solid, c, reach, z, z)
    toward = np.array([-n[0], -n[1], 0.0])
    walkway = np.array([*(c + n * start), z])

    def face(lateral: float) -> Optional[float]:
        """How far toward the room the first surface is from the walkway point ``lateral`` along, when it is a wall face
        outside the boundary; else None."""
        o = np.array([*(c + n * start + right * lateral), z])
        hits = _ray_hits(near, o, toward) if len(near) else np.zeros(0)
        hits = hits[hits <= start + 0.05]
        if not len(hits):
            return None
        h = float(hits.min())
        return h if 0.02 <= h <= start - FACE_MIN_M else None

    def seen(xy) -> bool:
        """Whether the board's face is in plain view from the walkway in front of the entrance."""
        front = np.array([*(xy + n * (DEPTH_M + 0.003)), z])
        d = front - walkway
        length = float(np.linalg.norm(d))
        if length < 1e-6 or not len(blocks):
            return True
        hits = _ray_hits(blocks, walkway, d / length)
        return not len(hits[hits < length])

    for side in sides:
        lateral = 0.0
        while lateral <= SCAN_MAX_M:
            if lateral > 0 and face(side * lateral) is not None:
                mid = lateral + GAP_M + width / 2
                hs = [face(side * (mid + k * width / 2)) for k in (-1, 0, 1)]
                if all(h is not None for h in hs) and max(hs) - min(hs) <= FLAT_M:
                    xy = c + n * (start - hs[1] + OFF_WALL_M) + right * side * mid
                    if seen(xy):
                        return _plate(xy, z, n, right, side, True, True)
            lateral += SCAN_STEP_M
    xy = c + n * OFF_WALL_M + right * sides[0] * (0.5 + GAP_M + width / 2)
    return _plate(xy, z, n, right, sides[0], False, seen(xy))


def _plate(xy, z, n, right, side, on_wall, seen) -> dict:
    return {"xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z), 4)],
            "normal": [round(float(n[0]), 4), round(float(n[1]), 4)],
            "yaw_deg": round(math.degrees(math.atan2(right[1], right[0])), 3), "side": "right" if side == 1 else "left",
            "on_wall": bool(on_wall), "seen_from_walkway": bool(seen)}


def _overlaps(a: dict, b: dict, wa: float, wb: float) -> bool:
    """Whether two boards would overlap (their centres closer than half their widths, side by side, at one height)."""
    if abs(a["xyz"][2] - b["xyz"][2]) >= TEXT_M + 2 * MARGIN_M:
        return False
    return math.dist(a["xyz"][:2], b["xyz"][:2]) < (wa + wb) / 2


def plates(labels_doc: dict, gstar: dict, tris: np.ndarray, solid: np.ndarray, eye_m: float
           ) -> Tuple[List[dict], List[dict]]:
    """(the plates, the numbered rooms left without one, with why) of a floor (module docstring); ``tris`` and
    ``solid``: W0's truth triangles and all its triangles (``place``)."""
    edges, levels = gstar["edges"], gstar["node_levels"]
    by_id = {e["id"]: e for e in edges}
    out, without = [], []
    for room in numbered_rooms(labels_doc):
        cr = crossings(room["ring"], edges, levels)
        if not cr:
            without.append({"text": room["text"], "place": room["place"], "why": "G* never crosses its ring"})
            continue
        inside_m, outside = walkway_lengths(room["ring"], edges, cr)
        board = board_size(text_rects(room["text"])[1])
        placed = 0
        for k, ent in enumerate(entrances(cr)):
            beyond = max(outside[next(i for i, y in enumerate(cr) if y is x)] for x in ent)
            if beyond <= inside_m:
                continue
            p = place(ent, tris, solid, board[0], eye_m, by_id)
            if any(_overlaps(p, q, board[0], q["board_m"][0]) for q in out):
                p = place(ent, tris, solid, board[0], eye_m, by_id,
                          sides=(-1, 1) if p["side"] == "right" else (1, -1))
            out.append({"text": room["text"], "place": room["place"], "entrance": k, **p,
                        "board_m": [round(v, 4) for v in board], "walk_beyond_m": round(beyond, 2),
                        "walk_inside_m": round(inside_m, 2)})
            placed += 1
        if not placed:
            without.append({"text": room["text"], "place": room["place"],
                            "why": f"each of its entrances leads to its own annex (the G* beyond is shorter than its "
                                   f"own inside walk, {inside_m:.1f} m): no door to a walkway"})
    return out, without


# ----- what a plate is ------------------------------------------------------------------------------------------------
def font_path() -> Path:
    from .bim_numbered import font_path as fp
    return fp()


def text_rects(text: str) -> Tuple[List[Tuple[int, int, int, int]], Tuple[float, float]]:
    """(the number's ink as rectangles (x0, y0, x1, y1) in pixels of its drawing, y down; its ink's width and height in
    metres at ``TEXT_M`` a digit)."""
    from PIL import ImageFont
    font = ImageFont.truetype(str(font_path()), EM_PX)
    a = _ink(font, text)
    scale = TEXT_M / _digit_px(font)
    rows = np.nonzero(a.any(axis=1))[0]
    cols = np.nonzero(a.any(axis=0))[0]
    a = a[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    out, open_ = [], {}
    for y in range(a.shape[0] + 1):
        runs = set()
        if y < a.shape[0]:
            edges = np.flatnonzero(np.diff(np.concatenate(([0], a[y].astype(np.int8), [0]))))
            runs = {(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)}
        for key in sorted(open_):
            if key not in runs:
                out.append((key[0], open_.pop(key), key[1], y))
        for key in sorted(runs):
            if key not in open_:
                open_[key] = y
    return sorted(out, key=lambda r: (r[1], r[0])), (a.shape[1] * scale, a.shape[0] * scale)


def _ink(font, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    left, top, right, bottom = font.getbbox(text)
    im = Image.new("L", (right - left + 4, bottom - top + 4), 0)
    ImageDraw.Draw(im).text((2 - left, 2 - top), text, font=font, fill=255)
    return np.asarray(im) >= INK_LEVEL


def _digit_px(font) -> int:
    """A digit's ink height in pixels (the 0's), the scale every number is drawn to."""
    rows = np.nonzero(_ink(font, "0").any(axis=1))[0]
    return int(rows.max() - rows.min() + 1)


def board_size(ink_m: Tuple[float, float]) -> Tuple[float, float]:
    """(width, height) of a board around ink of this size: ``MARGIN_M`` around, at least a digit's height of ink."""
    return ink_m[0] + 2 * MARGIN_M, max(ink_m[1], TEXT_M) + 2 * MARGIN_M


def _f(v: float) -> str:
    s = f"{v:.4f}"
    return "0.0000" if s == "-0.0000" else s


def _box(x0, x1, y0, y1, z0, z1):
    pts = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return pts, faces


def _mesh(name: str, pts, faces, look: str, rgb) -> List[str]:
    xs, ys, zs = zip(*pts)
    return [f'        def Mesh "{name}" (', '            prepend apiSchemas = ["MaterialBindingAPI"]', "        )",
            "        {", "            uniform bool doubleSided = 1",
            f"            float3[] extent = [({_f(min(xs))}, {_f(min(ys))}, {_f(min(zs))}), "
            f"({_f(max(xs))}, {_f(max(ys))}, {_f(max(zs))})]",
            f"            int[] faceVertexCounts = [{', '.join(str(len(f)) for f in faces)}]",
            f"            int[] faceVertexIndices = [{', '.join(str(i) for f in faces for i in f)}]",
            f"            rel material:binding = </{ROOT_PRIM}/Looks/{look}>",
            "            point3f[] points = [" + ", ".join(f"({_f(x)}, {_f(y)}, {_f(z)})" for x, y, z in pts) + "]",
            f"            color3f[] primvars:displayColor = [({rgb[0]}, {rgb[1]}, {rgb[2]})]",
            '            uniform token subdivisionScheme = "none"', "        }"]


def number_mesh(text: str) -> Tuple[list, list]:
    """The number's points and quads in the plate's frame (x the viewer's right, y into the wall, z up; the ink's
    centre at x = z = 0), each rectangle one quad, corners shared."""
    from PIL import ImageFont
    rects, (w_m, h_m) = text_rects(text)
    scale = TEXT_M / _digit_px(ImageFont.truetype(str(font_path()), EM_PX))
    y = -(DEPTH_M + PROUD_M)
    index: Dict[tuple, int] = {}
    pts, faces = [], []

    def at(px: int, py: int) -> int:
        key = (px, py)
        if key not in index:
            index[key] = len(pts)
            pts.append((px * scale - w_m / 2, y, h_m / 2 - py * scale))
        return index[key]
    for x0, y0, x1, y1 in rects:          # counter-clockwise as the viewer sees it: its normal toward the walkway
        faces.append((at(x0, y1), at(x1, y1), at(x1, y0), at(x0, y0)))
    return pts, faces


def layer_text(area: str, placed: List[dict]) -> bytes:
    """The floor's plates layer (module docstring): ``/MapnavPlates`` with its two looks and one Xform per plate."""
    out = ["#usda 1.0", "(", f'    defaultPrim = "{ROOT_PRIM}"',
           f'    doc = "number plates of {area} beside its numbered rooms\' doors to a walkway (DECISIONS fw-53 (4)): '
           f'{MADE_BY}"', "    metersPerUnit = 1", '    upAxis = "Z"', ")", "",
           f'def Xform "{ROOT_PRIM}"', "{", '    def Scope "Looks"', "    {"]
    for look, rgb in (("Board", BOARD_RGB), ("Number", TEXT_RGB)):
        out += [f'        def Material "{look}"', "        {",
                f"            token outputs:surface.connect = </{ROOT_PRIM}/Looks/{look}/Surface.outputs:surface>",
                "", '            def Shader "Surface"', "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = ({rgb[0]}, {rgb[1]}, {rgb[2]})",
                "                float inputs:metallic = 0", "                float inputs:roughness = 0.6",
                "                token outputs:surface", "            }", "        }"]
    out += ["    }"]
    for i, p in enumerate(placed):
        name = f"Plate_{i:02d}_" + "".join(ch if ch.isalnum() else "_" for ch in p["text"])
        w, h = p["board_m"]
        bpts, bfaces = _box(-w / 2, w / 2, -DEPTH_M, 0.0, -h / 2, h / 2)
        npts, nfaces = number_mesh(p["text"])
        x, y, z = p["xyz"]
        out += ["", f'    def Xform "{name}" (',
                f'        doc = "room {p["text"]} (place {p["place"]}), entrance {p["entrance"]}: '
                f'{"on a wall" if p["on_wall"] else "standing"}, {p["side"]} of the entrance as seen from the walkway"',
                "    )", "    {", f"        double3 xformOp:translate = ({_f(x)}, {_f(y)}, {_f(z)})",
                f"        float xformOp:rotateZ = {p['yaw_deg']:.3f}",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]', ""]
        out += _mesh("Board", bpts, bfaces, "Board", BOARD_RGB) + [""]
        out += _mesh("Number", npts, nfaces, "Number", TEXT_RGB)
        out += ["    }"]
    out += ["}", ""]
    return "\n".join(out).encode()


# ----- the pin --------------------------------------------------------------------------------------------------------
RUNNER = "framework/runner/src/mapnav_runner"
# The pin's own bookkeeping: no byte of the layer depends on it, so an edit of it stales no pin. Every other top-level
# definition of this module is hashed (``CODE``), a helper added later among them.
PIN_BOOKKEEPING = ("RUNNER", "PIN_BOOKKEEPING", "CODE", "PIN_KEYS", "PlatesRefused", "inputs_of", "pin_keys",
                   "moved_keys", "record_path", "read_record", "world_file", "world_files", "plate_height", "make",
                   "_pin_worlds", "check_line", "__all__")
CODE = ((f"{RUNNER}/bim_plates.py", "except", PIN_BOOKKEEPING),
        (f"{RUNNER}/bim_numbered.py", "only", ("FONT", "font_path")))
PIN_KEYS = ("code_sha256", "font_sha256", "pillow", "freetype", "inputs")


def inputs_of(manifest: dict, product_key: Optional[tuple], eye_m: float) -> dict:
    """What the layer is made from, as pinned: M0's labels file, G*, W0's geometry product (its cache key: stage, box,
    extractor, pxr, census) and the eye height."""
    from .bim_numbered import LABELS, pins_of
    return {"labels_sha256": (pins_of(manifest).get(LABELS) or {}).get("sha256"),
            "gt_graph_sha256": (manifest.get("gstar") or {}).get("sha256"),
            "w0_product_key_sha256": None if product_key is None else
            hashlib.sha256(json.dumps(list(product_key), sort_keys=True).encode()).hexdigest(),
            "eye_height_m": eye_m}


def pin_keys(manifest: dict, product_key: Optional[tuple], eye_m: float, read=None) -> dict:
    from PIL import features
    from .bim_episodes import Except, named_sha256, repo_read
    from .bim_numbered import FONT, _pillow
    read = read or repo_read
    parts = [(path, Except(names) if how == "except" else names) for path, how, names in CODE]
    return {"code_sha256": named_sha256(parts, read), "font_sha256": hashlib.sha256(read(FONT)).hexdigest(),
            "pillow": _pillow(), "freetype": features.version("freetype2"),
            "inputs": inputs_of(manifest, product_key, eye_m)}


def moved_keys(was: dict, now: dict) -> List[str]:
    shown = (lambda v: json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v))
    return [f"{k} {shown((was or {}).get(k))} at pin, {shown(now.get(k))} now" for k in PIN_KEYS
            if (was or {}).get(k) != now.get(k)]


def record_path(area: str) -> Path:
    from mapnav_eval.scenes import bim_plates
    from .paths import REPO
    return bim_plates.record_path(REPO, area)


def read_record(area: str) -> Optional[dict]:
    from mapnav_eval.scenes import SceneError, bim_plates
    from .paths import REPO
    if not record_path(area).is_file():
        return None
    try:
        return bim_plates.read_record(REPO, area)
    except SceneError as exc:
        raise PlatesRefused(str(exc)) from None


def world_file(area: str, world: str, entry: dict, label: str) -> dict:
    """A plated world's world file (``mapnav.world/1``): its label (``W0``, the rung's own label on its ladder, or an
    edited world's own, ``bim_edits``), its stage pin; no layers or events. W0 keeps every goal reachable, and so does
    an edited world (its edit's rule keeps it so, and the truth refuses a run where it does not); a rung may cut one
    off, as unplated."""
    from mapnav_eval.scenes import bim_plates
    if not entry.get("stage_sha256"):
        raise PlatesRefused(f"{bim_plates.scene_id(area, world)}: its stage identity is not pinned")
    edit = entry.get("edit")
    if edit is not None:
        what = (f"W0 of {area} with an edit of ours, {edit['name']} (copies of the stage's own objects, DECISIONS "
                "fw-61), and the floor's number plates: the whole stage, the map unchanged")
    else:
        what = ("W0" if world == bim_plates.W0 else f"construction rung {world}") + \
            f" of {area} with the floor's number plates (DECISIONS fw-53 (4)): the whole stage, the map unchanged"
    return {"schema": "mapnav.world/1", "rung": label, "summary": what, "layers": [], "events": [],
            "goal_may_be_unreachable": world != bim_plates.W0 and edit is None,
            "stage": {"scene": f"bim:{bim_plates.scene_id(area, world)}", "area": area, "ladder": bim_plates.LADDER,
                      "rung": world, "root_sha256": entry["root_sha256"], "stage_sha256": entry["stage_sha256"]}}


def world_files(area: str, record: dict) -> Dict[Path, bytes]:
    """{path: bytes} of every pinned plated world's world file (``data/bim/worlds/<A>/plates/<world>.json``), each
    labelled as its unplated world is (``W0``; a construction rung ``W<n>`` by its place on the ladder; an edited world
    by its edit's label)."""
    from mapnav_eval.scenes import bim_plates, bim_rungs
    from .bim_rungs import WORLDS
    from .paths import REPO
    order = {e["id"]: n for n, e in enumerate(bim_rungs.read_rungs(REPO, area)["ladders"][bim_plates.LADDER]["rungs"],
                                              1)}
    out = {}
    for world, e in sorted(record["worlds"].items()):
        label = "W0" if world == bim_plates.W0 else e["edit"]["label"] if e.get("edit") else f"W{order[world]}"
        out[WORLDS / area / "plates" / f"{world}.json"] = (json.dumps(world_file(area, world, e, label), indent=1)
                                                          + "\n").encode()
    return out


def plate_height(pin: bool, height_m: Optional[float], record: Optional[dict]) -> float:
    """The height of the boards' centres over the walkway's floor (``make``): a pin's is ``height_m`` when it names one
    (the switch: 1.2 m, the lowest height accessibility codes allow for a sign's characters), else the front camera's
    eye height (``CameraConfig.height_m``); a redo's is the height its record was pinned at (its inputs'
    ``eye_height_m``), so another machine makes the pinned bytes whatever its camera says. Refused
    (``bim_areas.AreaRefused``): a height without ``pin`` (the record's is the only one a redo takes), and one that is
    not a number from 0.2 m to 2.0 m."""
    from mapnav_eval.sim.params import CameraConfig
    from .bim_areas import AreaRefused
    if not pin:
        if height_m is not None:
            raise AreaRefused("--height-m is a pin's (--pin): another machine makes the layer at the height its "
                              "record names")
        recorded = (((record or {}).get("pin_keys") or {}).get("inputs") or {}).get("eye_height_m")
        return float(CameraConfig().height_m if recorded is None else recorded)
    if height_m is None:
        return float(CameraConfig().height_m)
    if isinstance(height_m, bool) or not isinstance(height_m, (int, float)) or not 0.2 <= float(height_m) <= 2.0:
        raise AreaRefused(f"--height-m {height_m!r}: a plate's centre stands 0.2 m to 2.0 m over the walkway's floor")
    return float(height_m)


def make(area: str, machine=None, *, pin: bool = False, worlds: Sequence[str] = (), height_m: Optional[float] = None,
         log=print) -> dict:
    """``./mapnav area plates <A> [--pin --worlds W0,... [--height-m M]]`` (module docstring); returns what the command
    prints."""
    from mapnav_eval.scenes import SceneError, bim_plates
    from mapnav_eval.sim.params import CameraConfig
    from . import bim_areas, bim_episodes, bim_numbered
    from .paths import REPO
    from .scenes_cli import scene_env
    machine = machine if machine is not None else bim_areas._machine()
    manifest = bim_areas.read_manifest(area)
    folder = bim_areas.root(area, machine, manifest)
    if not (folder / bim_areas.RECORD).is_file():
        raise bim_areas.AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare "
                                    f"{area}")
    record = read_record(area)
    if pin and record is not None:
        raise bim_areas.AreaRefused(f"{record_path(area)} pins {area}'s plates already: re-pin on purpose by taking "
                                    "the record away first")
    if not pin and record is None:
        raise bim_areas.AreaRefused(f"{area} pins no plates yet: ./mapnav area plates {area} --pin --worlds W0,...")
    if pin and not worlds:
        raise bim_areas.AreaRefused("--pin names the worlds that carry the plates: --worlds W0,<rung>,...")
    eye_m = plate_height(pin, height_m, record)
    if (manifest.get("levels") or {}).get(bim_numbered.NUMBERED) is None:
        raise bim_areas.AreaRefused(f"area {area} has no numbered plan (M0) pinned, whose labels the plates carry: "
                                    f"./mapnav area number {area} --pin first")
    moved = bim_numbered.stale(manifest)
    if moved:
        raise bim_areas.AreaRefused(f"area {area}'s numbered plan is stale ({'; '.join(moved)}): pin it again first")
    if manifest["gstar"] is None or bim_areas.stale_pins(manifest):
        raise bim_areas.AreaRefused(f"area {area}'s G* is not pinned or is stale: ./mapnav area draw {area} first")
    gpath = folder / bim_areas.GSTAR_FILE
    if not gpath.is_file() or hashlib.sha256(gpath.read_bytes()).hexdigest() != manifest["gstar"]["sha256"]:
        raise bim_areas.AreaRefused(f"{gpath} is not the G* the manifest pins: ./mapnav area draw {area}")
    labels = json.loads(bim_areas.checked(folder, bim_numbered.LABELS, manifest).read_text())
    plan = json.loads(bim_areas.checked(folder, bim_areas.PLAN, manifest).read_text())
    product = bim_episodes.geometry(area, manifest, folder, plan, machine, log=log)
    keys = pin_keys(manifest, bim_episodes.cache_key(product), eye_m)
    placed, without = plates(labels, json.loads(gpath.read_text()), product.truth_triangles(), product.triangles, eye_m)
    if not placed:
        raise bim_areas.AreaRefused(f"area {area}: no numbered room has a door to a walkway, so there is no plate")
    raw = layer_text(area, placed)
    sha = hashlib.sha256(raw).hexdigest()
    env = scene_env(machine)
    if not pin:
        moved = moved_keys(record.get("pin_keys"), keys)
        same = sha == record["layer"]["sha256"]
        log(f"{area}: the layer made here is {'the pinned bytes' if same else 'other bytes than the pin'} ({sha[:12]})"
            + (f"; its keys moved: {'; '.join(moved)}" if moved else ""))
        done = {}
        for world in sorted(record["worlds"]):
            try:
                bim_plates.prepare(bim_plates.scene_id(area, world), env, log=log)
                done[world] = "ready"
            except SceneError as exc:
                done[world] = str(exc)
        return {"area": area, "pinned": False, "height_m": eye_m, "layer_sha256": sha, "same_as_pin": same,
                "moved_keys": moved, "worlds": done}
    rel = bim_plates.layer_rel(area)
    rule = RULE
    if eye_m != float(CameraConfig().height_m):          # the switch: the record's rule names the height it was pinned at
        eye_words = "its centre at the front camera's eye height above the walkway's floor"
        assert eye_words in RULE
        rule = RULE.replace(eye_words, f"its centre {eye_m:g} m above the walkway's floor")
    record = {"schema": bim_plates.SCHEMA, "area": area, "kind": KIND, "rule": rule, "made_by": MADE_BY,
              "layer": {"file": rel, "sha256": sha, "bytes": len(raw), "plates": len(placed)},
              "pin_keys": keys, "plates": placed, "rooms_without_plate": without, "worlds": {}}
    record["worlds"] = _pin_worlds(area, env, record, raw, worlds, log)
    (REPO / rel).parent.mkdir(parents=True, exist_ok=True)
    (REPO / rel).write_bytes(raw)
    record_path(area).write_text(json.dumps(record, indent=1) + "\n")
    for path, data in world_files(area, record).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    log(f"{area}: {len(placed)} plates ({sum(p['on_wall'] for p in placed)} on a wall) at {eye_m:g} m, layer "
        f"{sha[:12]} ({len(raw)} bytes); worlds {', '.join(sorted(record['worlds']))} pinned")
    return {"area": area, "pinned": True, "height_m": eye_m, "layer": record["layer"], "plates": len(placed),
            "on_wall": sum(p["on_wall"] for p in placed), "rooms_without_plate": without,
            "worlds": {w: e["stage_sha256"] for w, e in record["worlds"].items()}}


def _pin_worlds(area: str, env, record: dict, raw: bytes, worlds: Sequence[str], log) -> Dict[str, dict]:
    """Each named world's pin: its base and plated root (written here from the installed base root) and the stage
    identity measured by installing it here (``bim_plates.prepare``)."""
    from mapnav_eval.scenes import SceneError, bim, bim_plates
    from mapnav_eval.scenes.base import read_json
    from . import bim_areas
    out: Dict[str, dict] = {}
    for world in worlds:
        if world in out:
            raise bim_areas.AreaRefused(f"--worlds names {world} twice")
        try:
            base = bim_plates.base_of(env, area, world)
            base_dir = bim.scene_dir(env, bim_plates.base_scene_id(area, world))
            text = bim_plates.root_text(base_dir / "root" / base["root"], record["layer"]["sha256"])
        except SceneError as exc:
            raise bim_areas.AreaRefused(f"{area}'s plated {world}: {exc}") from None
        root = (Path(base["root"]).parent / bim_plates.ROOT_NAME).as_posix()
        out[world] = {"base_scene": base["scene"], "base_root": base["root"], "base_root_sha256": base["root_sha256"],
                      "base_stage_sha256": base["stage_sha256"], "root": root,
                      "root_sha256": hashlib.sha256(text).hexdigest(), "root_bytes": len(text), "stage_sha256": None}
        draft = {**record, "worlds": out}
        sid = bim_plates.scene_id(area, world)
        try:
            bim_plates.prepare(sid, env, record=draft, layer=raw, force=True, log=log)
        except SceneError as exc:
            raise bim_areas.AreaRefused(f"{sid}: {exc}") from None
        prep = read_json(bim.scene_dir(env, sid) / "prepared.json")
        out[world]["stage_sha256"] = prep["stage_sha256"]
        out[world]["obstacle_colliders"] = prep["checks"]["obstacle_colliders"]
    return out


def check_line(area: str, machine=None) -> Tuple[str, str]:
    """The area check's line of the number plates: PENDING while none is pinned, or while a pinned world is not
    installed here; FAIL when the committed layer, a world file or the record does not read as pinned; PASS
    otherwise."""
    from mapnav_eval.scenes import SceneError, bim_plates
    from . import bim_areas
    from .paths import REPO
    from .scenes_cli import scene_env
    try:
        record = read_record(area)
    except PlatesRefused as exc:
        return bim_areas.FAIL, str(exc)
    if record is None:
        return bim_areas.PENDING, (f"no number plates pinned: ./mapnav area plates {area} --pin --worlds W0,... "
                                   "(fw-53 (4))")
    try:
        bim_plates.layer_bytes(REPO, record)
        for path, raw in world_files(area, record).items():
            if not path.is_file() or path.read_bytes() != raw:
                return bim_areas.FAIL, f"{path} is not the world file its plates record gives"
    except (SceneError, PlatesRefused, KeyError) as exc:
        return bim_areas.FAIL, str(exc)
    names = {s.id: s for s in bim_plates.scenes(scene_env(machine))}
    waiting = sorted(w for w in record["worlds"] if names.get(bim_plates.scene_id(area, w)) is None
                     or names[bim_plates.scene_id(area, w)].state != "ready")
    head = (f"{record['layer']['plates']} plates in {record['layer']['file']}, worlds "
            f"{', '.join(sorted(record['worlds']))}")
    if waiting:
        return bim_areas.PENDING, f"{head}; not installed here: {', '.join(waiting)} (./mapnav area plates {area})"
    return bim_areas.PASS, f"{head}, each installed here as pinned"


__all__ = ["BOARD_RGB", "CLUSTER_M", "CODE", "DEPTH_M", "EM_PX", "FACE_MIN_M", "FLAT_M", "GAP_M", "KIND", "MADE_BY",
           "MARGIN_M", "OFF_WALL_M", "PIN_KEYS", "PROUD_M", "PlatesRefused", "ROOT_PRIM", "RULE", "SCAN_MAX_M",
           "TEXT_M", "TEXT_RGB", "board_size", "check_line", "crossings", "entrances", "inside", "layer_text", "make",
           "number_mesh", "numbered_rooms", "pin_keys", "place", "plate_height", "plates", "read_record",
           "record_path", "text_rects",
           "walkway_lengths", "world_file", "world_files"]
