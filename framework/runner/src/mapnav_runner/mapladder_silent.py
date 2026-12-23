"""A MapLadder area's silent maps (M0^-, RQ3 on the Stage-1 areas; DECISIONS fw-64): for a closure world that shuts one
way with a slab (``mapladder_closures``), M0's picture with the closed stretch marked as not mapped. A map level of the
area of its own, one per closure its closure record marks so (the draft's ``silent``): ``L0s<k>``, k the closure's place
in the record (``bim_silent.level_of``: one naming of a silent level for every family).

THE PATCH (``patch_world``, ``patch_px``): the closure's chord wall to wall (the record's ``chord``), each end
``INTO_SOLID_M`` further into its solid, swept along the way by +-clamp(span / 2, ``HALF_ALONG_MIN_M``,
``HALF_ALONG_MAX_M``): a parallelogram in world metres, mapped to M0's picture by M0's warp (the M_s patch rule of
23 Nov 09:40Z; only its fill changed, fw-64).

THE MARK (``mark``; the coordinator's D3 of 29 Nov, under the owner's go for the pilot, fw-64), on M0's picture:
- every pixel whose centre lies inside the patch takes ``FILL`` (a light grey) with a thin grey hatch of one direction
  (``HATCH``: lines along x - y = const; never a cross, which is the map's own mark) and a thin grey dashed outline just
  inside its edge (``OUTLINE``): the picture's own drawing there is gone, so the way cannot be seen through it;
- the words ``WORDS`` ("not" over "mapped") in ``TEXT`` (a dark grey), in an oblique of the repository's regular DejaVu
  Sans (``FONT`` sheared by ``SLANT``: not the bold black of M0's place names, so they cannot read as a place name),
  centred on the patch, at the largest whole em (``EM_MAX_PX`` down to ``EM_MIN_PX``) at which every pixel the words ink
  lies inside the patch, its centre at least ``WORDS_INSET_PX`` inside the patch's edge (off the dashed outline); none
  fits: refused (``SilentRefused``). Until the clean round (W9, 18 Dec) the words might reach 0.5 m (``NEAR_M``) past
  the patch, and on N02 their letters did (7 to 9 px); the coordinator's rule since: the label lies inside its patch;
- never orange (M0's walls) or red (its doors), no legend; every other pixel is M0's: the mark changes no pixel whose
  centre lies outside the patch, which ``mark`` measures and refuses otherwise, and ``block_problems`` checks in the pin
  (the words' ink and the changed pixels outside the patch, both 0), so a level pinned before is refused until made
  again.

THE LEVEL'S FILES: ``maps/L0s<k>/map.png`` (the marked picture, PNG); its warp and labels are M0's own files (the same
picture frame: the mark changes no pixel outside the patch); it draws no graph of its own
(``drawn_graph`` None). Its reading is M0's pinned reading less the edges through the slab, a derived entry of the
parse cache (``mapnav_toolkit.map_parse.write_derived``), which the manifest names under ``parses.L0s<k>`` (null until
it is entered).

THE PIN (the manifest's ``silent_levels.L0s<k>``, ``pin_block``): the closure, the patch, the mark's record, the map
file by sha256 (and its pixels' sha256) and the keys its bytes depend on (``pin_keys``: this module's code, the font
file, Pillow's and FreeType's versions, M0's map and warp pins and the chord). Another machine makes it again
(``./mapnav area closures <A>``), the pinned bytes.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .bim_silent import LEVEL_RE, is_silent, level_of       # one naming of a silent level, L0s<k>

KIND = "silent_map"
OF = "L0"                           # the level whose drawing a silent map marks (M0)
INTO_SOLID_M = 0.15                 # each end of the chord this far into its solid
HALF_ALONG_MIN_M, HALF_ALONG_MAX_M = 0.5, 3.0
NEAR_M = 0.5                        # the rule until the clean round: the mark within the patch plus this (M_s test 5)
SAFETY_PX = 1.0                     # the words' ink kept this far off the outline
OUTLINE_WIDTH_PX = 2.0              # inside the patch's edge
WORDS_INSET_PX = OUTLINE_WIDTH_PX + SAFETY_PX   # every inked pixel's centre this far inside the patch's edge
FILL = (228, 228, 228)              # light grey
HATCH = (160, 160, 160)             # grey
HATCH_STEP_PX = 10.0                # between the hatch's lines, along x (map pixels)
HATCH_WIDTH_PX = 2.0                # each line's width along x
OUTLINE = (128, 128, 128)           # grey
DASH_PX = (7.0, 5.0)                # the outline's dash and gap along the edge
TEXT = (64, 64, 64)                 # dark grey
WORDS = ("not", "mapped")           # two lines
FONT = "framework/mapladder/fonts/DejaVuSans.ttf"      # the repository's regular DejaVu Sans (FONTS.tsv)
SLANT = round(math.tan(math.radians(12.0)), 6)         # the oblique: x shifts by this times the height above centre
LINE_STEP_EM = 1.12                 # between the two lines' middles, in ems
EM_MAX_PX, EM_MIN_PX = 96, 6
RULE = ("M0's picture with the closure's patch (its chord wall to wall, 0.15 m into each solid, swept along the way by "
        "+-clamp(span/2, 0.5, 3) m) marked as not mapped: every pixel whose centre lies inside it light grey "
        "(228,228,228) with a one-direction diagonal grey hatch (160,160,160; 2 px lines every 10 px along x) and a "
        "dashed grey outline just inside its edge (128,128,128; 2 px, 7 px on and 5 off); the words 'not' over "
        "'mapped' in dark grey (64,64,64), DejaVu Sans sheared 12 degrees (an oblique), centred on the patch at the "
        "largest whole em whose ink lies inside the patch, every inked pixel's centre at least 3 px inside its edge; "
        "no pixel outside the patch changes (mapnav_runner.mapladder_silent)")


class SilentRefused(ValueError):
    """A silent map the rule cannot draw (a chord along its way, a patch off the picture, words that fit nowhere)."""


def files_of(level: str) -> Tuple[str]:
    """The store paths of a silent level's own files: its map alone (its warp and labels are M0's)."""
    return (f"maps/{level}/map.png",)


def base_files() -> Tuple[str, str]:
    """The store paths of M0's warp and labels, which a silent level's picture shares."""
    return f"truth/{OF}/warp.json", f"truth/{OF}/labels.json"


# ----- the patch ------------------------------------------------------------------------------------------------------
def patch_world(chord: dict) -> Tuple[List[List[float]], dict]:
    """The patch of a record's chord ({ends: [[x, y], [x, y]], way_direction: [dx, dy]}): its four corners in world
    metres, in order (the near end's side before the chord, the far end's, the far end's after it, the near end's), and
    its numbers."""
    (ax, ay), (bx, by) = [(float(p[0]), float(p[1])) for p in chord["ends"]]
    ux, uy = (float(v) for v in chord["way_direction"])
    span = math.hypot(bx - ax, by - ay)
    nu = math.hypot(ux, uy)
    if not span > 0 or not nu > 0:
        raise SilentRefused(f"a chord of length {span} or a way of length {nu}: {chord!r}")
    cx, cy = (bx - ax) / span, (by - ay) / span
    ux, uy = ux / nu, uy / nu
    sin = abs(cx * uy - cy * ux)
    if sin < math.sin(math.radians(30.0)):
        raise SilentRefused(f"the chord runs within 30 degrees of its way: {chord!r}")
    h = min(max(span / 2.0, HALF_ALONG_MIN_M), HALF_ALONG_MAX_M)
    A = (ax - cx * INTO_SOLID_M, ay - cy * INTO_SOLID_M)
    B = (bx + cx * INTO_SOLID_M, by + cy * INTO_SOLID_M)
    corners = [[A[0] - ux * h, A[1] - uy * h], [B[0] - ux * h, B[1] - uy * h], [B[0] + ux * h, B[1] + uy * h],
               [A[0] + ux * h, A[1] + uy * h]]
    return corners, {"span_m": round(span, 4), "half_along_m": round(h, 4), "into_solid_m": INTO_SOLID_M,
                     "angle_to_way_deg": round(math.degrees(math.asin(min(1.0, sin))), 2)}


def to_px(warp, points) -> List[List[float]]:
    """World points as M0's picture pixels (continuous, (0, 0) the top-left corner of the top-left pixel) through its
    warp (``truth.load_warp``)."""
    import numpy as np
    w, h = (int(v) for v in warp.map_size_px)
    out = []
    for x, y in points:
        fx, fy = (float(v) for v in warp.world_to_frac(np.array([float(x), float(y)])))
        out.append([fx * w, fy * h])
    return out


def patch_px(chord: dict, warp) -> List[List[float]]:
    return to_px(warp, patch_world(chord)[0])


# ----- the mark -------------------------------------------------------------------------------------------------------
def _inside(poly, shape: Tuple[int, int]):
    """(H, W) bool: the pixels whose centres lie inside ``poly`` (a shapely polygon in picture pixels)."""
    import numpy as np
    import shapely
    h, w = shape
    out = np.zeros((h, w), bool)
    u0, v0, u1, v1 = poly.bounds
    i0, i1 = max(int(math.floor(u0)) - 1, 0), min(int(math.ceil(u1)) + 1, w)
    j0, j1 = max(int(math.floor(v0)) - 1, 0), min(int(math.ceil(v1)) + 1, h)
    if i0 >= i1 or j0 >= j1:
        return out
    jj, ii = np.mgrid[j0:j1, i0:i1]
    out[j0:j1, i0:i1] = shapely.contains_xy(poly, ii + 0.5, jj + 0.5)
    return out


def font_path() -> Path:
    from .paths import REPO
    return REPO / FONT


def words_mask(em: int):
    """(the words' ink, 0-255, as an (H, W) uint8 array; the array's middle (x, y), where the patch's centre goes): the
    two lines centred one above the other, ``LINE_STEP_EM`` apart, drawn in DejaVu Sans at ``em`` px and sheared by
    ``SLANT`` about the middle."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(font_path()), int(em))
    w, h = int(em * 8) + 16, int(em * 4) + 16
    cx, cy = w / 2.0, h / 2.0
    canvas = Image.new("L", (w, h), 0)
    pen = ImageDraw.Draw(canvas)
    step = LINE_STEP_EM * em
    n = len(WORDS)
    for k, word in enumerate(WORDS):
        pen.text((cx, cy + (k - (n - 1) / 2.0) * step), word, fill=255, font=font, anchor="mm")
    sheared = canvas.transform((w, h), Image.Transform.AFFINE, (1.0, SLANT, -SLANT * cy, 0.0, 1.0, 0.0),
                               resample=Image.Resampling.BICUBIC)
    return np.asarray(sheared, dtype=np.uint8).copy(), (cx, cy)


def _place(mask, middle, centre_px, shape):
    """The words' ink at its place on the picture: (H, W) uint8, the mask's middle at the patch's centre rounded to a
    whole pixel shift."""
    import numpy as np
    h, w = shape
    dx, dy = int(round(centre_px[0] - middle[0])), int(round(centre_px[1] - middle[1]))
    out = np.zeros((h, w), np.uint8)
    mh, mw = mask.shape
    x0, y0 = max(dx, 0), max(dy, 0)
    x1, y1 = min(dx + mw, w), min(dy + mh, h)
    if x0 >= x1 or y0 >= y1:
        return out, (dx, dy)
    out[y0:y1, x0:x1] = mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out, (dx, dy)


def _outside_px(poly, mask) -> int:
    """How many pixels set in ``mask`` have their centres outside ``poly`` (on its edge counts as inside)."""
    import numpy as np
    import shapely
    jj, ii = np.nonzero(mask)
    if not len(jj):
        return 0
    return int((~shapely.intersects_xy(poly, ii + 0.5, jj + 0.5)).sum())


def _outside_m(poly, mask, px_per_m: float) -> float:
    """The farthest pixel centre where ``mask`` is set, from ``poly``, in metres (0.0 inside it)."""
    import numpy as np
    import shapely
    jj, ii = np.nonzero(mask)
    if not len(jj):
        return 0.0
    return float(shapely.distance(poly, shapely.points(ii + 0.5, jj + 0.5)).max()) / px_per_m


def mark(picture, corners_px: Sequence[Sequence[float]], px_per_m: float):
    """(the picture with the patch marked, the mark's record): ``picture`` an (H, W, 3) uint8 array (not changed),
    ``corners_px`` the patch in its pixels, ``px_per_m`` the picture's pixels per metre at the patch."""
    import numpy as np
    import shapely
    from shapely.geometry import Polygon
    h, w = picture.shape[:2]
    poly = Polygon([(float(u), float(v)) for u, v in corners_px])
    if not poly.is_valid or poly.area <= 0:
        raise SilentRefused(f"the patch {corners_px} is no polygon on the picture")
    inside = _inside(poly, (h, w))
    if not inside.any():
        raise SilentRefused("the patch holds no pixel of the picture")
    out = picture.copy()
    jj, ii = np.nonzero(inside)
    xs, ys = ii + 0.5, jj + 0.5
    hatch = np.mod(xs - ys, HATCH_STEP_PX) < HATCH_WIDTH_PX
    edge = poly.exterior
    pts = shapely.points(xs, ys)
    near_edge = shapely.distance(edge, pts) <= OUTLINE_WIDTH_PX
    along = shapely.line_locate_point(edge, pts)
    dashed = near_edge & (np.mod(along, DASH_PX[0] + DASH_PX[1]) < DASH_PX[0])
    colour = np.empty((len(jj), 3), np.uint8)
    colour[:] = FILL
    colour[hatch] = HATCH
    colour[dashed] = OUTLINE
    out[jj, ii] = colour
    inner = poly.buffer(-WORDS_INSET_PX, join_style="mitre")
    centre = (poly.centroid.x, poly.centroid.y)
    chosen = None
    for em in range(EM_MAX_PX, EM_MIN_PX - 1, -1):
        if inner.is_empty:
            break
        mask, middle = words_mask(em)
        placed, shift = _place(mask, middle, centre, (h, w))
        if int(placed.astype(bool).sum()) != int(mask.astype(bool).sum()):
            continue                                    # the words run off the picture
        if _outside_px(inner, placed > 0) == 0:
            chosen = (em, placed, shift)
            break
    if chosen is None:
        raise SilentRefused(f"the words fit nowhere inside the patch ({WORDS_INSET_PX} px inside its edge) at "
                            f"{EM_MIN_PX} px or more")
    em, placed, shift = chosen
    a = placed.astype(np.uint16)[..., None]
    out = ((out.astype(np.uint16) * (255 - a) + np.asarray(TEXT, np.uint16) * a + 127) // 255).astype(np.uint8)
    changed = (out != picture).any(axis=2)
    ink = placed > 0
    if _outside_px(poly, ink) or _outside_px(poly, changed):
        raise SilentRefused(f"the mark changes {_outside_px(poly, changed)} pixel(s) outside its patch")
    rec = {"patch_px": [[round(float(u), 3), round(float(v), 3)] for u, v in corners_px],
           "centre_px": [round(centre[0], 3), round(centre[1], 3)], "px_per_m": round(px_per_m, 4),
           "words": {"lines": list(WORDS), "em_px": em, "shift_px": list(shift),
                     "ink_box_px": _box(ink), "ink_pixels": int(ink.sum()), "inset_px": WORDS_INSET_PX,
                     "ink_outside_patch_px": _outside_px(poly, ink),
                     "farthest_outside_patch_m": round(_outside_m(poly, ink, px_per_m), 4)},
           "pixels": {"inside_patch": int(inside.sum()), "hatch": int(hatch.sum()), "outline": int(dashed.sum()),
                      "changed": int(changed.sum()), "changed_outside_patch_px": _outside_px(poly, changed),
                      "farthest_changed_outside_patch_m": round(_outside_m(poly, changed, px_per_m), 4)}}
    return out, rec


def _box(mask) -> Optional[List[int]]:
    import numpy as np
    jj, ii = np.nonzero(mask)
    if not len(jj):
        return None
    return [int(ii.min()), int(jj.min()), int(ii.max()) + 1, int(jj.max()) + 1]


def px_per_m_at(warp, point: Sequence[float]) -> float:
    """The picture's pixels per metre at a world point (its warp's local scale, measured over 1 m east)."""
    (u0, v0), (u1, v1) = to_px(warp, [point, [float(point[0]) + 1.0, float(point[1])]])
    return math.hypot(u1 - u0, v1 - v0)


def render(m0_png: bytes, warp, chord: dict) -> Tuple[bytes, dict]:
    """(the silent map's PNG bytes, its record) of M0's picture (``m0_png``, its bytes), M0's warp (``truth.load_warp``)
    and a record's chord."""
    import numpy as np
    from PIL import Image
    corners_w, numbers = patch_world(chord)
    corners = to_px(warp, corners_w)
    with Image.open(io.BytesIO(m0_png)) as im:
        mode, size = im.mode, im.size
        picture = np.asarray(im.convert("RGB")).copy()
    if tuple(size) != tuple(int(v) for v in warp.map_size_px):
        raise SilentRefused(f"M0's picture is {size[0]} x {size[1]}, its warp's {list(warp.map_size_px)}")
    centre = [sum(p[0] for p in corners_w) / 4.0, sum(p[1] for p in corners_w) / 4.0]
    out, rec = mark(picture, corners, px_per_m_at(warp, centre))
    buf = io.BytesIO()
    Image.fromarray(out, mode="RGB").save(buf, format="PNG")
    rec = {"patch_world": [[round(x, 4), round(y, 4)] for x, y in corners_w], **numbers, **rec,
           "m0": {"mode": mode, "size_px": list(size)}}
    return buf.getvalue(), rec


def pixels_sha256(png: bytes) -> str:
    """The sha256 of a picture's RGB pixels (row-major), whatever its PNG encoding."""
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        return hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()


# ----- the pin --------------------------------------------------------------------------------------------------------
RUNNER = "framework/runner/src/mapnav_runner"
PIN_BOOKKEEPING = ("PIN_BOOKKEEPING", "RUNNER", "pin_keys", "moved_keys", "pin_block", "block_problems", "level_files",
                   "__all__")


def pin_keys(manifest: dict, chord: dict, read=None) -> dict:
    """Every key the silent map's bytes depend on: this module's code (every top-level definition but the pin's
    bookkeeping), the font file's sha256, Pillow's and FreeType's versions, M0's map and warp pins (the manifest's)
    and the chord."""
    from PIL import features
    from .bim_episodes import Except, named_sha256, repo_read
    from .bim_numbered import _pillow
    read = read or repo_read
    files = manifest.get("files") or {}
    return {"code_sha256": named_sha256([(f"{RUNNER}/mapladder_silent.py", Except(PIN_BOOKKEEPING))], read),
            "font_sha256": hashlib.sha256(read(FONT)).hexdigest(), "pillow": _pillow(),
            "freetype": features.version("freetype2"),
            "inputs": {rel: (files.get(rel) or {}).get("sha256") for rel in (f"maps/{OF}/map.png", base_files()[0])},
            "chord": {"ends": chord["ends"], "way_direction": chord["way_direction"]}}


def moved_keys(block: dict, now: dict) -> List[str]:
    """Each key whose pinned value differs from ``now``'s, as ``<key> <at pin> at pin, <now> now``."""
    was = (block or {}).get("pin_keys") or {}
    shown = (lambda v: json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v))
    return [f"{k} {shown(was.get(k))} at pin, {shown(now.get(k))} now" for k in sorted(set(was) | set(now))
            if was.get(k) != now.get(k)]


def pin_block(level: str, png: bytes, record: dict, keys: dict, closure: str) -> dict:
    """``silent_levels.<level>``: what the level is, the closure whose stretch it marks, the mark's record, its map's
    pin (at the level's own store path) and its keys."""
    (map_rel,) = files_of(level)
    return {"map": f"M0 with the stretch closure {closure} shuts marked as not mapped (M0^-, RQ3)", "kind": KIND,
            "of": OF, "closure": closure, "valid": True,
            "files": {map_rel: {"sha256": hashlib.sha256(png).hexdigest(), "bytes": len(png),
                                "pixels_sha256": pixels_sha256(png)}},
            "mark": record, "rule": RULE, "pin_keys": keys}


def block_problems(level: str, block) -> List[str]:
    """What is wrong with a silent level's pin block (empty: nothing)."""
    if not is_silent(level):
        return [f"{level!r} is not a silent level (L0s<k>)"]
    if not isinstance(block, dict) or block.get("kind") != KIND:
        return [f"silent_levels.{level} is not a {KIND} block"]
    out = []
    files = block.get("files")
    if not isinstance(files, dict) or sorted(files) != sorted(files_of(level)) or not all(
            isinstance(v, dict) and isinstance(v.get("sha256"), str) and len(v["sha256"]) == 64
            for v in files.values()):
        out.append(f"silent_levels.{level}.files must pin {list(files_of(level))} by sha256")
    if block.get("of") != OF or not isinstance(block.get("closure"), str) or not block["closure"]:
        out.append(f"silent_levels.{level} names the level it marks ({OF}) and its closure")
    if block.get("valid") is not True:
        out.append(f"silent_levels.{level}.valid must be true")
    if not isinstance(block.get("pin_keys"), dict):
        out.append(f"silent_levels.{level}.pin_keys must hold the keys its bytes depend on")
    mark_ = block.get("mark") if isinstance(block.get("mark"), dict) else {}
    ink = (mark_.get("words") or {}).get("ink_outside_patch_px")
    changed = (mark_.get("pixels") or {}).get("changed_outside_patch_px")
    if ink != 0 or changed != 0:
        out.append(f"silent_levels.{level}: the mark must lie inside its patch (the words' ink {ink}, the changed "
                   f"pixels {changed} outside it, both 0 by the rule; a level made before the rule is made again: "
                   f"./mapnav area closures <A> --pin)")
    return out


def level_files(area: str, manifest: dict, folder: Path, level: str, parse: Optional[dict]) -> dict:
    """A silent level's files, as ``areas.level_files`` serves a level: its map (a method input, checked against its
    pin), M0's warp and labels (checked against theirs), no drawn graph, and its parse where the manifest names one
    (``parse``: ``parses.<level>``)."""
    from .areas import AreaRefused, read_checked
    block = (manifest.get("silent_levels") or {}).get(level)
    problems = block_problems(level, block)
    if problems:
        raise AreaRefused(f"area {area}: " + "; ".join(problems))
    (map_rel,) = files_of(level)
    if manifest["files"]:
        for rel in (map_rel, *base_files()):
            read_checked(folder, rel, manifest)
    entry = None
    if parse is not None:
        from mapnav_toolkit.map_parse import CACHE
        entry = CACHE / parse["key"]
    from mapnav_toolkit.map_parse import ENTRY, TOPOLOGY
    warp_rel, labels_rel = base_files()
    return {"map": folder / map_rel, "parse": None if entry is None else entry / TOPOLOGY,
            "parse_record": None if entry is None else entry / ENTRY,
            "warp": folder / warp_rel, "labels": folder / labels_rel, "drawn_graph": None}


__all__ = ["DASH_PX", "EM_MAX_PX", "EM_MIN_PX", "FILL", "FONT", "HALF_ALONG_MAX_M", "HALF_ALONG_MIN_M", "HATCH",
           "HATCH_STEP_PX", "HATCH_WIDTH_PX", "INTO_SOLID_M", "KIND", "LEVEL_RE", "LINE_STEP_EM", "NEAR_M", "OF",
           "OUTLINE", "OUTLINE_WIDTH_PX", "RULE", "SAFETY_PX", "SLANT", "SilentRefused", "TEXT", "WORDS",
           "WORDS_INSET_PX", "base_files", "block_problems", "files_of", "font_path", "is_silent", "level_files",
           "level_of", "mark", "moved_keys", "patch_px", "patch_world", "pin_block", "pin_keys", "pixels_sha256",
           "px_per_m_at", "render", "to_px", "words_mask"]
