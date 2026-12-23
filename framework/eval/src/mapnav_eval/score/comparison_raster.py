"""A MapLadder area's comparison raster (the comparison rasters, D8): the five classes of the band classes files
(``mapnav-band-classes-1``, as area C's ``gt_graph/band_20m/``) over the area's frame and, outdoors, over the
out-of-area rule's band around it, made from the area's own capture by the MapLadder engine's own rules. EVALUATION
SIDE ONLY. This docstring is the rule's one home: docs/DECISIONS.md ("Pending review", D8) says why each choice was
made, and every other document points here.

The scorer reads the raster as area C's: the PNG ``band_20m/walkable_classes_band20.png`` beside the area's G*
(``truth/gt_graph/``) and its classes file ``band_20m/band_20m_classes.json`` (``compliance.band_raster_path``,
``compliance.gt_raster``); a comparison is scored only with the raster, the grid and the sources the scorer config pins
(``episode.require_band_raster``, ``episode.require_band_stage``). ``./mapnav area rasters <A>`` makes both
(``mapnav_runner.area_rasters``).

THE GRID. The frame's capture (the MapLadder capture the area's truth was derived from, ``inputs/topdown_tags.png``,
north up, N x N pixels over the frame's ``extent_m``, a pixel the side over N), where the area spec's own
``frame.pixel_to_nav`` places it (nav(u, v) = A [u, v] + b at the capture's pixel centres, rounded to the micrometre:
A must be diag(mpp, -mpp), b the frame's top-left pixel centre), grown on every side by ``band_px`` pixels: the
out-of-area margin in whole pixels outdoors (20 m: 256 px at 0.078125 m), none indoors. The grid's own frame is the
band files' (area C's): x = Isaac x and y = -Isaac y, ``carla_to_isaac`` diag(1, -1, 1), so the PNG is north up and
every reader of the band files (``compliance.RasterFrame``, ``provenance.parse_area_frame``, the runner's
``truth.LegalGeodesic``) reads it unchanged.

THE ROLES, as the engine's ``surface.py`` computes them (PROMPT.md G.1). A capture pixel's class id takes the role the
spec's ``class_roles`` give it (an id the table lacks: occluder); a band pixel takes the role of the class whose name
(normalised as G.1 does) is the first word of its label the table names (no such word, or a surface with no label:
occluder), and a band pixel whose ray met nothing is ``none``. An occluder or vegetation pixel takes the role of the
nearest pixel of another role within the spec's ``occluder_reach_m``, else ``unknown``; a ``none`` pixel is neither
filled nor a source of the fill (when the raster holds any). The nearest pixel is the engine's own: scipy's nearest
feature (``distance_transform_edt``), whose choice between equally near pixels is scipy's (THE IDENTITY). The frame
is resolved by itself, as the engine resolved its capture; the band with the frame's roles beside it, so the frame's
roles are the same whatever the band holds. A bridge is refused: G.1's bridge rule is not built here.

THE CLASSES. 1 way: sidewalk, opening. 2 open ground: open_ground, lawn. 4 carriageway: road, parking, road_line.
0: every other role (building, wall, fence, water, barrier, unknown, none). 3, a marked crossing: the carriageway
inside the corridor of a zebra crossing the road shows. The zebras are PROMPT.md G.3's, found as the engine's
``paint.py`` finds them (``zebra_crossings``), on the road-line pixels of the whole raster, the frame's and the band's
(a zebra the frame's edge cuts is found whole, and one in the band marks its crossing there): a stripe is a road-line
component (8-connected) whose minimum-area rectangle is ``zebra_stripe_width_m`` wide and ``zebra_stripe_length_m``
long (each side counted as the engine counts it, one pixel more than between the outer pixel centres); a zebra is at
least ``zebra_stripes_min`` stripes parallel within ``paint_parallel_deg``, side by side ``zebra_spacing_m`` apart
along their common normal, their long sides overlapping by ``paint_overlap``; its crossing runs along that normal
through the middle of the stripes, from the first to the last, extended ``zebra_end_reach_m[0]`` at each end and on to
the walkable surface (a pixel of role sidewalk, opening or open_ground: the engine's walkable surface before its later
steps) within ``zebra_end_reach_m[1]`` more; a crossing that reaches it at neither end is dropped, and two half
crossings facing each other across a refuge are one (the engine's ``join_over_refuges``). A crossing's corridor is its
length by its zebra's painted width: the extent of its stripes along their axis. G*'s crossing edges are not read: the
engine adds an inferred crossing at every junction whatever the road shows (B.1), and a painted one where it replaces
an inferred one, not where its paint is.

THE IDENTITY. A raster is its pixels: the scorer config pins the sha256 of the decoded pixels
(``compliance.pixels_sha256``), not of the PNG's bytes, which depend on the zlib Pillow links, with the raster's grid
and what it was made from (``score.episode.RASTER_SOURCES``). The same inputs give the same pixels and the same classes
file with the libraries the MapLadder engine pins (``ENGINE_LIBRARIES``: the kit's requirements.txt; the fill's choice
between equally near pixels is scipy's), which the classes file records (``made.libraries``); the runner makes a raster
with no others (``library_problems``). No time, path or machine fact enters either file.
"""
from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .compliance import CARRIAGEWAY_CLASS, LEGAL_CLASSES, pixels_sha256

SCHEMA = "mapnav-band-classes-1"                 # area C's band classes file's schema, read by the same readers
MADE_BY = "mapnav_eval.score.comparison_raster/2"
FOLDER = "band_20m"                              # beside G*: <gt_dir>/band_20m/ (compliance.band_raster_path)
RASTER = "walkable_classes_band20.png"
CLASSES_FILE = "band_20m_classes.json"
CAPTURE = "band_capture.json"                    # the GPU capture's own record, beside them (outdoors)
CROSSING_CLASS = 3
CLASS_KEY = {"0": "not walkable or not public", "1": "way", "2": "open ground (walkable, not a way)",
             "3": "marked-crossing corridor / island refuge", "4": "carriageway outside marked crossings"}
FRAME_TOLERANCE_M = 1e-3                         # the spec's frame and its pixel_to_nav agree within this
# the engine's roles (roles.ROLES, its order) and their classes (CLASS_KEY)
ROLES = ("occluder", "road", "parking", "road_line", "sidewalk", "lawn", "open_ground", "building", "wall", "fence",
         "water", "bridge", "barrier", "vegetation", "unknown", "opening", "none")
CODE = {r: i for i, r in enumerate(ROLES)}
ROLE_CLASS = {"sidewalk": 1, "opening": 1, "open_ground": 2, "lawn": 2,
              "road": CARRIAGEWAY_CLASS, "parking": CARRIAGEWAY_CLASS, "road_line": CARRIAGEWAY_CLASS}
OCCLUDING = ("occluder", "vegetation")
WALKABLE = ("sidewalk", "opening", "open_ground")  # where a zebra's crossing ends (G.3's walkable surface)
NO_HIT, NO_LABEL = 0, 1                          # the band capture's two label indices before the labels it found
ZEBRA_PARAMS = ("zebra_stripe_width_m", "zebra_stripe_length_m", "zebra_spacing_m", "zebra_stripes_min",
                "paint_parallel_deg", "paint_overlap", "zebra_end_reach_m", "median_max_u", "crossing_pair_offset_u",
                "unit_m", "occluder_reach_m")
# the libraries the pixels and the classes file depend on, at the versions the MapLadder engine pins
# (framework/mapladder/requirements.txt; tests/test_comparison_raster.py checks they are its pins)
ENGINE_LIBRARIES = {"numpy": "2.2.6", "scipy": "1.15.3", "shapely": "2.1.2", "PIL": "12.3.0"}
RULE = (f"{MADE_BY}: the rule of the module mapnav_eval.score.comparison_raster (its docstring): the engine's roles "
        "(G.1), class 3 the corridors of the zebras the road shows (G.3), the frame from its capture, the band from "
        "its Isaac stage's labels")

_CLASS_OF_CODE = np.zeros(len(ROLES), np.uint8)
for _r, _c in ROLE_CLASS.items():
    _CLASS_OF_CODE[CODE[_r]] = _c


class ComparisonRasterError(ValueError):
    """An input the comparison raster cannot be made from: refused, never guessed."""


# ----- the spec's class table ---------------------------------------------------------------------------------------
def normalised(name) -> str:
    """A class name as G.1 normalises it (the engine's ``roles.norm_class_name``): lower case, letters only, a final
    "s" dropped from a name longer than one letter."""
    s = re.sub(r"[^a-z]", "", str(name).lower())
    return s[:-1] if s.endswith("s") and len(s) > 1 else s


def roles_of(spec: dict) -> Dict[int, str]:
    """{class id: G.1 role} of the area spec (``class_roles``), as the engine recorded them; a role the engine does
    not have is refused."""
    table = spec.get("class_roles")
    if not isinstance(table, dict) or not table:
        raise ComparisonRasterError("the area spec has no class_roles")
    out = {}
    for k, v in table.items():
        role = (v or {}).get("role")
        if role not in CODE:
            raise ComparisonRasterError(f"class {k} has the role {role!r}, which is no role of the engine "
                                        f"({list(ROLES)})")
        out[int(k)] = role
    return out


def names_of(spec: dict) -> Dict[str, int]:
    """{normalised class name: class id} of the area spec's class table (every name of every id); a name two ids share
    is refused."""
    out: Dict[str, int] = {}
    for k, v in (spec.get("class_roles") or {}).items():
        for name in (v or {}).get("names") or []:
            n = normalised(name)
            if n in out and out[n] != int(k):
                raise ComparisonRasterError(f"the class name {name!r} names two classes, {out[n]} and {k}")
            out[n] = int(k)
    return out


def label_roles(labels: Sequence[Sequence[str]], spec: dict) -> Tuple[List[str], Dict[str, int]]:
    """The role of each label of a band capture (a label: the class words of the nearest labelled prim), and the
    labels the class table does not name, with their index: the first word the table names gives its class's role,
    else the label is an occluder (G.1's "no match" row)."""
    names, roles = names_of(spec), roles_of(spec)
    out, unnamed = [], {}
    for k, words in enumerate(labels):
        ids = [names[normalised(w)] for w in words if normalised(w) in names]
        if ids:
            out.append(roles[ids[0]])
        else:
            out.append("occluder")
            unnamed[",".join(words)] = k
    return out, unnamed


def params_of(spec: dict) -> dict:
    """The engine's parameters the raster uses (``ZEBRA_PARAMS``), from the spec's ``params`` over ``params_all``."""
    out = {}
    for key in ZEBRA_PARAMS:
        for where in ("params", "params_all"):
            v = (spec.get(where) or {}).get(key)
            if v is not None:
                out[key] = v
                break
        else:
            raise ComparisonRasterError(f"the area spec names no {key} (params, params_all)")
    return out


# ----- the grid -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    """The raster's grid: the frame's N x N capture pixels grown by ``band_px`` on every side; ``x0``, ``y0`` in the
    band files' frame (x = Isaac x, y = -Isaac y) at the grid's top-left corner; ``mpp`` a pixel's side."""
    x0: float
    y0: float
    mpp: float
    n: int                    # the frame's side in pixels
    band_px: int

    @property
    def side(self) -> int:
        return self.n + 2 * self.band_px

    def isaac_xy(self, rows, cols):
        """Isaac (x, y) of pixel centres given by their rows and columns."""
        rows, cols = np.asarray(rows, float), np.asarray(cols, float)
        return self.x0 + (cols + 0.5) * self.mpp, -(self.y0 + (rows + 0.5) * self.mpp)

    def frame_box(self) -> Tuple[int, int, int, int]:
        """(r0, r1, c0, c1) of the frame's pixels in the grid."""
        b = self.band_px
        return b, b + self.n, b, b + self.n

    def doc(self) -> dict:
        """The classes file's ``grid``: the reader's pixel frame (``compliance.RasterFrame``)."""
        return {"x0": self.x0, "y0": self.y0, "metres_per_pixel": self.mpp, "shape_hw": [self.side, self.side],
                "pixel_to_carla": f"x = {self.x0!r} + (u + 0.5) * {self.mpp!r}, y = {self.y0!r} + (v + 0.5) * "
                                  f"{self.mpp!r} (u = col, v = row); here x is Isaac x and y is -Isaac y",
                "carla_to_isaac": {"M": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0],
                                   "note": "the grid's frame is Isaac x and -y, as area C's band files (north up)"},
                "frame_offset_px": [self.band_px, self.band_px]}


def pin_of_grid(grid_doc: dict) -> dict:
    """What of a classes file's grid the scorer config pins (``band_raster_grid``): where its pixels lie."""
    return {"x0": grid_doc["x0"], "y0": grid_doc["y0"], "metres_per_pixel": grid_doc["metres_per_pixel"],
            "shape_hw": list(grid_doc["shape_hw"]),
            "carla_to_isaac": {"M": grid_doc["carla_to_isaac"]["M"], "t": grid_doc["carla_to_isaac"]["t"]}}


def grid_of(spec: dict, n: int, band_m: float) -> Grid:
    """The grid of an area spec's frame (``frame``: x0, y0, extent_m, in the Isaac frame) captured on ``n`` x ``n``
    pixels, a pixel the frame's side over ``n``, grown by ``band_m`` metres rounded to whole pixels (0: indoors). The
    spec's ``frame.pixel_to_nav`` (nav(u, v) = A [u, v] + b at pixel centres, rounded to the micrometre) must place
    the capture so: A diag(mpp, -mpp) (north up, rows southwards) within its rounding, the top-left corner within
    ``FRAME_TOLERANCE_M``."""
    f = spec.get("frame") or {}
    if f.get("world_frame") != "isaac":
        raise ComparisonRasterError(f"the area's frame is in {f.get('world_frame')!r}, not the Isaac frame")
    p2n = f.get("pixel_to_nav") or {}
    try:
        x0, y0, side = float(f["x0"]), float(f["y0"]), float(f["extent_m"])
        (a00, a01), (a10, a11) = ((float(v) for v in row) for row in p2n["A"])
        bx, by = (float(v) for v in p2n["b"])
    except (KeyError, TypeError, ValueError):
        raise ComparisonRasterError("the area spec's frame needs x0, y0, extent_m and pixel_to_nav (A, b)") from None
    if n <= 0 or side <= 0:
        raise ComparisonRasterError(f"a frame of {side} m on {n} px")
    mpp = side / n
    if f.get("mpp") is not None and abs(float(f["mpp"]) - mpp) > 1e-6:
        raise ComparisonRasterError(f"the capture's {n} px over the frame's {side} m make {mpp} m a pixel, the spec "
                                    f"names {f['mpp']}")
    if a01 != 0 or a10 != 0 or abs(a00 - mpp) > 1e-6 or abs(a11 + mpp) > 1e-6:
        raise ComparisonRasterError(f"the frame's pixel_to_nav A {p2n['A']} is not diag({mpp}, {-mpp}): a capture that "
                                    "is not north up with its rows southwards at the frame's scale")
    if max(abs(bx - 0.5 * a00 - x0), abs(by - 0.5 * a11 - (y0 + side))) > FRAME_TOLERANCE_M:
        raise ComparisonRasterError(f"the frame's pixel_to_nav b {p2n['b']} does not place the capture at the frame's "
                                    f"top-left corner ({x0}, {y0 + side})")
    band_px = int(round(float(band_m) / mpp))
    return Grid(x0=x0 - band_px * mpp, y0=-(y0 + side + band_px * mpp), mpp=mpp, n=int(n), band_px=band_px)


def band_pixels(grid: Grid) -> np.ndarray:
    """(rows, cols) of the band's pixels, row by row: every grid pixel outside the frame."""
    side = grid.side
    inside = np.zeros((side, side), bool)
    r0, r1, c0, c1 = grid.frame_box()
    inside[r0:r1, c0:c1] = True
    return np.nonzero(~inside)


# ----- the roles ----------------------------------------------------------------------------------------------------
def codes_of_ids(tags: np.ndarray, roles: Dict[int, str]) -> np.ndarray:
    """The role codes of a capture's class ids (an id the table lacks: occluder, as the engine's lookup)."""
    lut = np.full(256, CODE["occluder"], np.uint8)
    for k, role in roles.items():
        if 0 <= k < 256:
            lut[k] = CODE[role]
    return lut[tags]


def fill_occluders(raw: np.ndarray, reach_px: float) -> np.ndarray:
    """G.1's occluder rule as the engine computes it (``surface.Surface.masks``): every occluder or vegetation pixel
    takes the role of the nearest pixel that is neither occluding nor ``none`` (when the raster holds any) within
    ``reach_px`` pixels, else ``unknown``; scipy's nearest feature decides between equally near pixels."""
    from scipy import ndimage
    occ = (raw == CODE["occluder"]) | (raw == CODE["vegetation"])
    none = raw == CODE["none"]
    bad = (occ | none) if none.any() else occ
    if not (occ.any() and (~bad).any()):
        return raw.copy()
    dist, idx = ndimage.distance_transform_edt(bad, return_indices=True)
    return np.where(occ, np.where(dist <= reach_px, raw[idx[0], idx[1]], CODE["unknown"]), raw).astype(np.uint8)


# ----- the zebras (G.3; the engine's paint.py) ----------------------------------------------------------------------
def _rectangle(xs: np.ndarray, ys: np.ndarray):
    """The minimum-area rectangle of pixel centres: (centre x, y; its long side; its short side; the long side's unit
    direction), the sides between the outer pixel centres (as OpenCV's minAreaRect gives them to the engine)."""
    import shapely
    pts = shapely.multipoints(np.column_stack([xs, ys]).astype(np.float64))
    rect = shapely.oriented_envelope(pts)
    if rect.geom_type == "Polygon":
        c = np.asarray(rect.exterior.coords)[:4]
    else:                                                          # collinear pixels: a segment (or a point)
        c = np.asarray(rect.coords)
        c = np.vstack([c, c[::-1]])[:4] if len(c) > 1 else np.repeat(c, 4, 0)
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    long_, short, d = (l1, l2, e1) if l1 >= l2 else (l2, l1, e2)
    n = float(np.hypot(*d))
    axis = d / n if n > 0 else np.array([1.0, 0.0])
    if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
        axis = -axis
    return c.mean(0), long_, short, axis


def stripes_of(road_line: np.ndarray, mpp: float, P: dict) -> List[dict]:
    """G.3's stripes: road-line components (8-connected, at least 3 pixels) whose minimum-area rectangle is
    ``zebra_stripe_width_m`` wide and ``zebra_stripe_length_m`` long, each side one pixel more than between its outer
    pixel centres (the engine's ``paint_strokes``); a component too large or too small to be one is passed over."""
    from scipy import ndimage
    (w0, w1), (l0, l1) = P["zebra_stripe_width_m"], P["zebra_stripe_length_m"]
    lab, _ = ndimage.label(road_line, structure=np.ones((3, 3), int))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if max(h, w) * mpp > l1 + w1 + 2 * mpp or math.hypot(h, w) * mpp < l0 - 2 * mpp:
            continue                                               # a rectangle of those sides fits no such box
        ys, xs = np.nonzero(lab[sl] == i + 1)
        if len(xs) < 3:
            continue
        c, long_, short, axis = _rectangle(xs + sl[1].start, ys + sl[0].start)
        L_m, W_m = (long_ + 1) * mpp, (short + 1) * mpp
        if w0 <= W_m <= w1 and l0 <= L_m <= l1:
            out.append({"id": i + 1, "c": c, "axis": axis, "L_m": L_m, "W_m": W_m})
    return out


def _parallel(a, b, tol_deg) -> bool:
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b)))))) <= tol_deg


def _chains(items, mpp, tol_deg, gap_lo, gap_hi, overlap_share, min_count) -> List[List[int]]:
    """Chains of parallel stripes side by side, consecutive along their common normal (the engine's ``_chains``)."""
    n = len(items)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            if not _parallel(a["axis"], b["axis"], tol_deg):
                continue
            ax = a["axis"] + (b["axis"] if np.dot(a["axis"], b["axis"]) > 0 else -b["axis"])
            ax = ax / np.linalg.norm(ax)
            nr = np.array([-ax[1], ax[0]])
            gap = abs(float(np.dot((b["c"] - a["c"]) * mpp, nr)))
            if not (gap_lo <= gap <= gap_hi):
                continue
            pa, pb = float(np.dot(a["c"] * mpp, ax)), float(np.dot(b["c"] * mpp, ax))
            lo = max(pa - a["L_m"] / 2, pb - b["L_m"] / 2)
            hi = min(pa + a["L_m"] / 2, pb + b["L_m"] / 2)
            if hi - lo < overlap_share * min(a["L_m"], b["L_m"]):
                continue
            adj[i].append(j)
            adj[j].append(i)
    seen, groups = [False] * n, []
    for i in range(n):
        if seen[i] or not adj[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            k = stack.pop()
            comp.append(k)
            for j in adj[k]:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
        if len(comp) >= min_count:
            groups.append(sorted(comp))
    return groups


def zebra_crossings(road_line: np.ndarray, walkable: np.ndarray, mpp: float, P: dict) -> Tuple[List[dict], dict]:
    """G.3's zebra crossings of a raster (the engine's ``paint.zebras`` and ``join_over_refuges``): each one's ends
    (``a_px``, ``b_px``: x = column, y = row), its stripes, whether each end reached the walkable surface, and its
    painted band along the stripes' axis (``axis``, ``across_px``: the least and the most of its stripes' extents);
    and the counts the spec's ``paint.zebras`` records."""
    stripes = stripes_of(road_line, mpp, P)
    g0, g1 = P["zebra_spacing_m"]
    groups = _chains(stripes, mpp, P["paint_parallel_deg"], g0, g1, P["paint_overlap"], P["zebra_stripes_min"])
    N = walkable.shape[0]
    kept, dropped = [], 0
    for g in groups:
        ss = [stripes[k] for k in g]
        ax = np.mean([s["axis"] if np.dot(s["axis"], ss[0]["axis"]) > 0 else -s["axis"] for s in ss], 0)
        ax /= np.linalg.norm(ax)
        nr = np.array([-ax[1], ax[0]])
        cs = np.array([s["c"] for s in ss])
        mid_long = float(np.mean(cs @ ax))
        tn = cs @ nr
        t0, t1 = float(tn.min()), float(tn.max())
        base = ax * mid_long
        ext, more = P["zebra_end_reach_m"][0] / mpp, P["zebra_end_reach_m"][1] / mpp
        ends, reached = [], []
        for t_end, sgn in ((t0, -1), (t1, 1)):
            t, hit = t_end + sgn * ext, None
            for k in range(0, int(more) + 2):
                tt = t + sgn * k
                p = base + nr * tt
                u, v = int(round(p[0])), int(round(p[1]))
                if 0 <= u < N and 0 <= v < N and walkable[v, u]:
                    hit = tt
                    break
            ends.append(base + nr * (t if hit is None else hit))
            reached.append(hit is not None)
        along = [float(np.dot(s["c"], ax)) for s in ss]
        half = [s["L_m"] / mpp / 2 for s in ss]
        rec = {"a_px": ends[0], "b_px": ends[1], "reached": reached, "dir": nr, "axis": ax,
               "across_px": [min(p - h for p, h in zip(along, half)), max(p + h for p, h in zip(along, half))],
               "stripes": len(ss)}
        if any(reached):
            kept.append(rec)
        else:
            dropped += 1
    crossings, joined = _join_over_refuges(kept, mpp, P)
    return crossings, {"stripes": len(stripes), "zebra_groups": len(groups), "joined_over_refuge": joined,
                       "dropped": dropped, "crossings": len(crossings)}


def _join_over_refuges(crossings: List[dict], mpp: float, P: dict):
    """Two half crossings (each reaching the walkable surface at one end only) on one line (parallel within 10 deg,
    their dead ends ``median_max_u`` apart at most and offset ``crossing_pair_offset_u`` at most) are one crossing from
    one reached end to the other (the engine's ``join_over_refuges``)."""
    unit = float(P["unit_m"])
    half = [k for k, c in enumerate(crossings) if sum(c["reached"]) == 1]
    pairs = []
    for i in half:
        for j in half:
            if j <= i:
                continue
            a, b = crossings[i], crossings[j]
            da, db = np.asarray(a["dir"]), np.asarray(b["dir"])
            if abs(float(np.dot(da, db))) < math.cos(math.radians(10.0)):
                continue
            ea = np.asarray(a["a_px"] if not a["reached"][0] else a["b_px"])
            eb = np.asarray(b["a_px"] if not b["reached"][0] else b["b_px"])
            gap = float(np.hypot(*(eb - ea))) * mpp
            off = abs(float(np.dot(eb - ea, np.array([-da[1], da[0]])))) * mpp
            if gap <= P["median_max_u"] * unit and off <= P["crossing_pair_offset_u"] * unit:
                pairs.append((gap, i, j))
    used, out, joined = set(), [], 0
    for gap, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        used |= {i, j}
        a, b = crossings[i], crossings[j]
        pa = np.asarray(a["b_px"] if not a["reached"][0] else a["a_px"])
        pb = np.asarray(b["b_px"] if not b["reached"][0] else b["a_px"])
        out.append({"a_px": pa, "b_px": pb, "reached": [True, True], "dir": a["dir"], "axis": a["axis"],
                    "across_px": [min(a["across_px"][0], _shift(b, a)[0]), max(a["across_px"][1], _shift(b, a)[1])],
                    "stripes": a["stripes"] + b["stripes"], "joined_over_refuge_m": round(gap, 2)})
        joined += 1
    out += [c for k, c in enumerate(crossings) if k not in used]
    return out, joined


def _shift(b: dict, a: dict) -> List[float]:
    """``b``'s painted band along ``a``'s stripe axis (the two are parallel within 10 deg)."""
    s = 1.0 if np.dot(b["axis"], a["axis"]) >= 0 else -1.0
    lo, hi = sorted((s * b["across_px"][0], s * b["across_px"][1]))
    return [lo, hi]


def corridors(crossings: Sequence[dict], side: int) -> np.ndarray:
    """The pixels whose centres lie in a crossing's corridor: along it from one end to the other, across it within its
    zebra's painted band."""
    mask = np.zeros((side, side), bool)
    for c in crossings:
        a, b = np.asarray(c["a_px"], float), np.asarray(c["b_px"], float)
        d = b - a
        length = float(np.hypot(*d))
        if length <= 0:
            continue
        d /= length
        ax = np.asarray(c["axis"], float)
        lo, hi = c["across_px"]
        corners = [a + ax * (lo - float(np.dot(a, ax))), a + ax * (hi - float(np.dot(a, ax))),
                   b + ax * (lo - float(np.dot(b, ax))), b + ax * (hi - float(np.dot(b, ax)))]
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        c0, c1 = max(0, int(math.floor(min(xs))) - 1), min(side, int(math.ceil(max(xs))) + 2)
        r0, r1 = max(0, int(math.floor(min(ys))) - 1), min(side, int(math.ceil(max(ys))) + 2)
        if r0 >= r1 or c0 >= c1:
            continue
        rows, cols = np.mgrid[r0:r1, c0:c1]
        pts = np.stack([cols, rows], -1).astype(float)              # pixel centres in the engine's pixel coordinates
        t = (pts - a) @ d
        s = pts @ ax
        mask[r0:r1, c0:c1] |= (t >= 0) & (t <= length) & (s >= lo) & (s <= hi)
    return mask


# ----- the classes --------------------------------------------------------------------------------------------------
def classes(spec: dict, frame_tags: np.ndarray, *, band_m: float,
            band: Optional[Tuple[np.ndarray, Sequence[Sequence[str]]]] = None) -> Tuple[np.ndarray, Grid, dict]:
    """(the class raster, its grid, what made it): the frame from its capture's class ids ``frame_tags`` (N x N), with
    ``band`` (outdoors) the band from its capture: (the label index of every grid pixel, ``NO_HIT``, ``NO_LABEL`` or 2
    and up for ``labels[index - 2]``; the frame's pixels are not read) and the labels."""
    tags = np.asarray(frame_tags)
    if tags.ndim != 2 or tags.shape[0] != tags.shape[1] or tags.dtype != np.uint8:
        raise ComparisonRasterError(f"the frame capture is {tags.shape} {tags.dtype}, not a square of class ids "
                                    "(8 bit)")
    if (band is None) != (band_m == 0):
        raise ComparisonRasterError("a band is captured exactly when the raster has one (band_m > 0)")
    grid = grid_of(spec, tags.shape[0], band_m)
    P = params_of(spec)
    reach_px = float(P["occluder_reach_m"]) / grid.mpp
    frame_raw = codes_of_ids(tags, roles_of(spec))
    raw = np.full((grid.side, grid.side), CODE["none"], np.uint8)
    r0, r1, c0, c1 = grid.frame_box()
    raw[r0:r1, c0:c1] = frame_raw
    role = raw.copy()
    role[r0:r1, c0:c1] = fill_occluders(frame_raw, reach_px)          # the frame by itself, as the engine
    made: dict = {"frame_ids": sorted(np.unique(tags).tolist()), "occluder_reach_m": float(P["occluder_reach_m"])}
    if band is not None:
        index, labels = band
        index = np.asarray(index)
        if index.shape != (grid.side, grid.side):
            raise ComparisonRasterError(f"the band capture is {index.shape}, the grid {grid.side} x {grid.side}")
        lroles, unnamed = label_roles(labels, spec)
        lut = np.array([CODE["none"], CODE["occluder"], *[CODE[r] for r in lroles]], np.uint8)
        if index.max(initial=0) >= len(lut):
            raise ComparisonRasterError(f"the band capture holds label index {int(index.max())} of "
                                        f"{len(labels)} labels")
        rows, cols = band_pixels(grid)
        raw[rows, cols] = lut[index[rows, cols]]
        role[rows, cols] = fill_occluders(raw, reach_px)[rows, cols]   # the band with the frame's roles beside it
        counts = np.bincount(index[rows, cols].ravel(), minlength=len(lut))
        made["band_labels"] = {"no surface": int(counts[NO_HIT]), "no label": int(counts[NO_LABEL]),
                               **{",".join(w): int(counts[k + 2]) for k, w in enumerate(labels)}}
        made["band_labels_unnamed"] = sorted(unnamed)
        unnamed_rays = sum(int(counts[k + 2]) for k in unnamed.values())
        unclassed, named = int(counts[NO_LABEL]) + unnamed_rays, int(counts[2:].sum()) - unnamed_rays
        if unclassed > named:
            raise ComparisonRasterError(f"the band capture has {named} rays on a surface whose label the class table "
                                        f"names and {unclassed} on one it does not (no label, or a label it does not "
                                        "name): the stage does not carry the labels the band is classed by")
    if (role == CODE["bridge"]).any():
        raise ComparisonRasterError(f"the raster holds {int((role == CODE['bridge']).sum())} pixels of a bridge: G.1's "
                                    "bridge rule (walkable where it joins the walkable surface at both ends) is not "
                                    "built here")
    out = _CLASS_OF_CODE[role]
    crossings, counts = zebra_crossings(raw == CODE["road_line"], np.isin(role, [CODE[r] for r in WALKABLE]),
                                        grid.mpp, P)
    out[(out == CARRIAGEWAY_CLASS) & corridors(crossings, grid.side)] = CROSSING_CLASS
    made["zebras"] = counts
    made["crossings"] = [_crossing_doc(c, grid) for c in crossings]
    return out, grid, made


def _crossing_doc(c: dict, grid: Grid) -> dict:
    """A crossing as the classes file records it: its ends in Isaac x, y, its painted width and its stripes."""
    ends = []
    for p in (c["a_px"], c["b_px"]):
        x, y = grid.isaac_xy([float(p[1])], [float(p[0])])
        ends.append([round(float(x[0]), 3), round(float(y[0]), 3)])
    out = {"a": ends[0], "b": ends[1], "reached": [bool(v) for v in c["reached"]], "stripes": int(c["stripes"]),
           "painted_width_m": round((c["across_px"][1] - c["across_px"][0]) * grid.mpp, 3)}
    if "joined_over_refuge_m" in c:
        out["joined_over_refuge_m"] = c["joined_over_refuge_m"]
    return out


def area_m2_by_class(out: np.ndarray, mpp: float, where: Optional[np.ndarray] = None) -> Dict[str, float]:
    """{class: m2 rounded to 0.1} over ``where`` (all pixels when None), every class of the key."""
    vals = out if where is None else out[where]
    counts = np.bincount(vals.ravel(), minlength=len(CLASS_KEY))
    return {str(k): round(float(counts[k]) * mpp * mpp, 1) for k in range(len(CLASS_KEY))}


def libraries() -> Dict[str, str]:
    """The versions here of the libraries the raster's pixels and its classes file depend on (``ENGINE_LIBRARIES``)."""
    import importlib
    return {name: str(getattr(importlib.import_module(name), "__version__", "?")) for name in ENGINE_LIBRARIES}


def library_problems() -> List[str]:
    """Each library here at another version than the engine pins (``ENGINE_LIBRARIES``), in words; empty: a raster
    made here is the one made anywhere else from the same inputs."""
    here = libraries()
    return [f"{name} {here[name]} here, the MapLadder engine pins {v}" for name, v in ENGINE_LIBRARIES.items()
            if here[name] != v]


# ----- the files ----------------------------------------------------------------------------------------------------
def png_bytes(out: np.ndarray) -> bytes:
    """The class raster as an 8-bit greyscale PNG with no metadata. Its bytes depend on the zlib Pillow links; its
    pixels (``compliance.pixels_sha256``) are what is pinned."""
    from PIL import Image
    arr = np.ascontiguousarray(out, dtype=np.uint8)
    if arr.ndim != 2:
        raise ComparisonRasterError(f"a class raster is 2-D, not {arr.shape}")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False, compress_level=6)      # 8-bit greyscale ("L")
    return buf.getvalue()


def classes_doc(area: str, out: np.ndarray, grid: Grid, made: dict, sources: dict) -> dict:
    """The classes file of the raster ``out``: its area (``area_<A>``), file, pixels' sha256, grid, class key, rule,
    the class areas of the frame and of the band, what made it (with its libraries) and its sources (``sources``: each
    input's sha256, the band capture's summary)."""
    frame = np.zeros(out.shape, bool)
    r0, r1, c0, c1 = grid.frame_box()
    frame[r0:r1, c0:c1] = True
    doc = {"schema_version": SCHEMA, "area": area, "file": RASTER, "pixels_sha256": pixels_sha256(out),
           "grid": grid.doc(), "classes": dict(CLASS_KEY), "legal_classes": list(LEGAL_CLASSES),
           "carriageway_class": CARRIAGEWAY_CLASS, "rule": RULE,
           "frame_area_m2_by_class": area_m2_by_class(out, grid.mpp, frame)}
    if grid.band_px:
        doc["band_m"] = grid.band_px * grid.mpp
        doc["band_area_m2_by_class"] = area_m2_by_class(out, grid.mpp, ~frame)   # parse_area_frame's symmetry check
    doc["made"] = {"by": MADE_BY, "libraries": libraries(), **made}
    doc["sources"] = sources
    return doc


def json_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def read_capture_index(path) -> np.ndarray:
    """A band capture's label index raster (``band_labels.npy``, written by ``sim.isaac.band_capture``)."""
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 2 or arr.dtype != np.uint16:
        raise ComparisonRasterError(f"{path}: not a band capture's label index raster ({arr.shape} {arr.dtype})")
    return arr
