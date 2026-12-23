"""A BIM floor's silent maps (M_s, the RQ3 design; DECISIONS fw-57): for a closure world that shuts one whole doorway,
the part of the numbered plan (M0, ``bim_numbered``) true in both worlds, drawn by M0's own code: the plan picture with
that doorway drawn as wall, then numbered by ``bim_numbered.render`` exactly as M0 is. A map level of the floor of its
own, one per doorway the floor's closure record shuts (``bim_closures``): ``L0s<k>``, k the doorway's place in that
record (``level_of``).

THE DOORWAY AS WALL (``doorway_as_wall``), on the plan picture before M0's code reads it (the plan's own three greys:
ink 0, the cut fill ``bim_numbered.CUT_FILL``, floor 255), for each door the doorway holds:

- its footprint: the door's footprint rings (the W0 geometry product's door record, world metres) through the plan's
  exact affine; the pixels whose centres they hold;
- its axes: the footprint's principal axes (along: the opening's width; across: the wall's thickness);
- its jambs: from each end of the footprint along the opening, outward (at most ``JAMB_SEARCH_PX``), the first pixel at
  the footprint's middle across that is not floor: there the wall the doorway cuts resumes; its cross-section (the
  plan's pixels across the wall, at most ``REACH_PX`` either side of the footprint's band) is read ``JAMB_INSET_PX``
  further into the wall, past its end cap, where that is still wall; the wall's band at a jamb is its run of pixels
  that are not floor through the footprint's middle;
- the fill: the wall's band is where the two jambs' bands meet across; every pixel from jamb to jamb (their own
  pixels with them) inside it is drawn as the plan draws that wall: the cut fill with ink on the band's two edges
  (its outline), or ink where the wall is an ink line (no cut fill at either jamb), so the wall runs on through the
  doorway; the footprint's other pixels (the door's own drawing beyond the wall's band) become floor;
- the door's own ink on the floor: off the wall's band, the ink pixels that are no wall's outline (not 4-adjacent to
  the cut fill), in 8-connected pieces; each piece that touches the opening and lies wholly within the door's reach
  of the opening's ends at the wall's two faces, where a door hinges (its width plus ``SWING_MARGIN_PX``), becomes
  floor: its swing and its leaf drawn open.
  A piece that runs on beyond that reach (a wall's line, another door's swing crossing it) is kept whole.

Nothing else of the plan changes. No hatch and no blank: the reader sees a wall where M0 draws the doorway. A doorway
whose jambs cannot be read (no wall within the search on a side) is refused (``SilentRefused``), never drawn otherwise.

THE LEVEL'S FILES: ``maps/L0s<k>/map.png``, ``truth/L0s<k>/warp.json`` and ``truth/L0s<k>/labels.json``, the three
bytes ``bim_numbered.render`` writes of the edited plan (its warp and labels name the level ``L0`` as M0's code writes
them: the same picture frame and the same numbers as M0). THE PIN (the manifest's ``levels.L0s<k>``, ``pin_block``):
the doorway's doors, the edit's record (``edit``: per door its jambs, band and the pixels it changed), each file by
sha256 (the map also by its pixels' sha256), and the keys the bytes depend on (``pin_keys``: M0's own keys,
``bim_numbered.pin_keys``, with this module's code and the doorway's door records' sha256).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LEVEL_RE = re.compile(r"^L0s([1-9][0-9]{0,2})$")
KIND = "silent_plan"
JAMB_SEARCH_PX = 10           # how far beyond the footprint's end a jamb is looked for, plan pixels (0.5 m at 20 px/m)
REACH_PX = 12                 # how far across either side of the footprint's band the wall's cross-section is read
JAMB_INSET_PX = 2             # the wall's cross-section is read this far into the wall past its end (its end cap)
SWING_MARGIN_PX = 3           # the door's reach on the floor beyond its width (its swing's arc, plan pixels)
FLOOR, INK = 255, 0
RULE = ("the numbered plan (M0) of the plan picture with the closure's doorway drawn as wall: each door's footprint "
        "through the plan's affine; its jambs read at its ends (the first non-floor pixel at its middle, at most 10 px "
        "out); from jamb to jamb, inside the band where the two jambs' walls meet across, the wall drawn as the plan "
        "draws it (the cut fill with an ink outline on the band's edges, or an ink line); the footprint's other pixels "
        "floor; and the door's own ink on the floor (pieces off the band, no wall's outline, touching the opening and "
        "wholly within its width plus 3 px of the opening's ends at the wall's faces) floor; then numbered by M0's "
        "own code (mapnav_runner.bim_silent, bim_numbered.render)")


class SilentRefused(Exception):
    """A doorway the rule cannot draw as wall (no jamb to continue, a footprint off the picture)."""


def level_of(k: int) -> str:
    """The map level of the k-th doorway of a floor's closure record (1-based): ``L0s<k>``."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 999:
        raise ValueError(f"a silent level's number is 1 to 999, not {k!r}")
    return f"L0s{k}"


def is_silent(level) -> bool:
    return isinstance(level, str) and LEVEL_RE.match(level) is not None


def files_of(level: str) -> Tuple[str, str, str]:
    """(map, warp, labels) store paths of a silent level."""
    return f"maps/{level}/map.png", f"truth/{level}/warp.json", f"truth/{level}/labels.json"


# ----- the doorway as wall --------------------------------------------------------------------------------------------
def _mask(rings_px: Sequence[Sequence[Sequence[float]]], shape: Tuple[int, int]):
    """The pixels whose centres lie inside any ring (each ring a polygon of (u, v) plan pixels, (0, 0) the top-left
    corner of the top-left pixel; a centre on a ring's edge is outside)."""
    import numpy as np
    import shapely
    from shapely.geometry import Polygon
    h, w = shape
    out = np.zeros(shape, bool)
    for ring in rings_px:
        poly = Polygon([(float(u), float(v)) for u, v in ring])
        if poly.is_empty or not poly.is_valid:
            poly = poly.buffer(0)
        u0, v0, u1, v1 = poly.bounds
        a, b = max(int(np.floor(u0)), 0), min(int(np.ceil(u1)), w)
        c, d = max(int(np.floor(v0)), 0), min(int(np.ceil(v1)), h)
        if a >= b or c >= d:
            continue
        vv, uu = np.mgrid[c:d, a:b]
        out[c:d, a:b] |= shapely.contains_xy(poly, uu + 0.5, vv + 0.5)
    return out


def doorway_as_wall(plan, rings_px: Sequence[Sequence[Sequence[float]]]):
    """(the plan's pixels with one door's doorway drawn as wall, its record): ``plan`` an (H, W) uint8 array of the
    plan's greys (not changed), ``rings_px`` the door's footprint rings in plan pixels (module docstring)."""
    import numpy as np
    from scipy import ndimage
    from .bim_numbered import CUT_FILL
    out = plan.copy()
    h, w = plan.shape
    foot = _mask(rings_px, plan.shape)
    if not foot.any():
        raise SilentRefused("the door's footprint holds no pixel of the plan")
    vs, us = np.nonzero(foot)
    pts = np.stack([us + 0.5, vs + 0.5], axis=1)
    centre = np.floor(pts.mean(axis=0)) + 0.5               # a pixel's centre: offsets across are whole pixels
    cov = np.cov((pts - centre).T) if len(pts) > 1 else np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    along = vecs[:, int(np.argmax(vals))]
    if along[0] < 0 or (along[0] == 0 and along[1] < 0):      # a fixed sense, so the record reads the same each time
        along = -along
    across = np.array([-along[1], along[0]])
    ae, an = (pts - centre) @ along, (pts - centre) @ across
    e0, e1, n0, n1 = float(ae.min()), float(ae.max()), float(an.min()), float(an.max())
    mid = (n0 + n1) / 2.0

    def at(e: float, n: float):
        p = centre + along * e + across * n
        u, v = int(np.floor(p[0])), int(np.floor(p[1]))
        return (v, u) if 0 <= v < h and 0 <= u < w else None

    def section(e: float) -> Tuple[List[int], dict]:
        """The wall's band across at ``e`` (the run of non-floor pixels through the footprint's middle) and its
        pixels."""
        t_lo, t_hi = int(np.floor(n0)) - REACH_PX, int(np.ceil(n1)) + REACH_PX
        prof = {}
        for t in range(t_lo, t_hi + 1):
            qq = at(e, t)
            prof[t] = None if qq is None else int(plan[qq])
        tm = int(round(mid))
        if prof.get(tm) in (None, FLOOR):                          # the middle sample's own offset, rounded
            tm = min((t for t in prof if prof[t] not in (None, FLOOR)), key=lambda t: abs(t - mid))
        lo = hi = tm
        while lo - 1 in prof and prof[lo - 1] not in (None, FLOOR):
            lo -= 1
        while hi + 1 in prof and prof[hi + 1] not in (None, FLOOR):
            hi += 1
        return [lo, hi], {t: prof[t] for t in range(lo, hi + 1)}

    def jamb(sign: int) -> Tuple[float, dict]:
        start = e1 if sign > 0 else e0
        for step in range(1, JAMB_SEARCH_PX + 1):
            e = start + sign * step
            q = at(e, mid)
            if q is None:
                break
            if plan[q] != FLOOR:                     # the wall resumes here (its end cap); its run is read further in
                band, prof = section(e)
                inner = at(e + sign * JAMB_INSET_PX, mid)
                if inner is not None and plan[inner] != FLOOR:
                    band, prof = section(e + sign * JAMB_INSET_PX)
                return e, {"e": round(e, 2), "band": band, "profile": prof}
        raise SilentRefused(f"no wall within {JAMB_SEARCH_PX} px beyond the door's {'far' if sign > 0 else 'near'} end "
                            "along its opening: the doorway's jamb cannot be read")

    ea, ja = jamb(-1)
    eb, jb = jamb(+1)
    band_lo, band_hi = max(ja["band"][0], jb["band"][0]), min(ja["band"][1], jb["band"][1])
    if band_lo > band_hi:
        raise SilentRefused("the walls at the doorway's two jambs share no band across: the wall it cuts cannot be "
                            "read")
    filled_wall = any(v == CUT_FILL for j in (ja, jb) for k, v in j["profile"].items() if band_lo <= k <= band_hi)
    # the pixels strictly between the jambs, inside the band: the wall as the plan draws its walls (the cut fill with
    # its outline on the band's two edges; an ink line where the wall is one)
    jj, ii = np.mgrid[0:h, 0:w]
    rel = np.stack([ii + 0.5 - centre[0], jj + 0.5 - centre[1]], axis=-1)
    pe, pn = rel @ along, rel @ across
    between = (pe >= ea - 0.5) & (pe <= eb + 0.5)          # from jamb to jamb, the jambs' own pixels with them
    t = np.floor(pn + 0.5).astype(int)
    in_band = between & (t >= band_lo) & (t <= band_hi)
    edge = (t == band_lo) | (t == band_hi)
    wall = np.where(edge | (not filled_wall), INK, CUT_FILL).astype(plan.dtype)
    filled = int((in_band & (out != wall)).sum())
    out[in_band] = wall[in_band]
    # the footprint's other pixels: the door's own drawing beyond the wall's band
    grown = ndimage.binary_dilation(foot, iterations=1)
    beyond = grown & ~in_band & between & (plan != FLOOR)
    out[beyond] = FLOOR
    # the door's own ink on the floor: off the band, no wall's outline (4-adjacent to the cut fill), each 8-connected
    # piece that touches the opening and lies wholly within the door's reach of the opening's ends at the wall's faces
    # (where a door hinges): its width and the margin
    reach = (eb - ea) + SWING_MARGIN_PX
    near = np.zeros(plan.shape, bool)
    for e in (ea, eb):
        for n in (band_lo - 0.5, band_hi + 0.5):
            p = centre + along * e + across * n
            near |= np.hypot(ii + 0.5 - p[0], jj + 0.5 - p[1]) <= reach
    off_band = (t < band_lo) | (t > band_hi)
    fill_next = ndimage.binary_dilation(plan == CUT_FILL, structure=ndimage.generate_binary_structure(2, 1))
    ink = off_band & (out == INK) & ~fill_next
    opening = ndimage.binary_dilation(in_band | grown, iterations=2)
    lab, _ = ndimage.label(ink, structure=np.ones((3, 3), bool))
    touch = set(np.unique(lab[opening & ink]).tolist()) - {0}
    beyond_reach = set(np.unique(lab[ink & ~near]).tolist()) - {0}
    pieces = sorted(touch - beyond_reach)
    swing = np.isin(lab, pieces) & ink
    out[swing] = FLOOR
    rec = {"axes": {"centre_px": [round(float(centre[0]), 2), round(float(centre[1]), 2)],
                    "along": [round(float(along[0]), 4), round(float(along[1]), 4)]},
           "footprint_px": int(foot.sum()), "jambs": [ja, jb], "band": [band_lo, band_hi],
           "wall": "cut fill with its outline" if filled_wall else "an ink line", "door_ink_pieces": len(pieces),
           "pixels": {"filled": int(filled), "beyond_band": int(beyond.sum()), "door_ink": int(swing.sum()),
                      "changed": int((out != plan).sum())}}
    for j in rec["jambs"]:
        j["profile"] = {str(k): v for k, v in j["profile"].items()}
    return out, rec


def plan_with_doorway(plan_png: bytes, warp_l1: dict, doors: Sequence[dict]) -> Tuple[bytes, List[dict]]:
    """(the plan picture's bytes with every door of ``doors`` (the W0 product's door records: id, footprint rings in
    world metres) drawn as wall, in their order; each door's edit record)."""
    import numpy as np
    from PIL import Image
    from .bim_numbered import to_px
    with Image.open(io.BytesIO(plan_png)) as im:
        plan = np.asarray(im.convert("L")).copy()
    records = []
    for d in doors:
        rings = [[to_px(warp_l1, float(x), float(y)) for x, y in ring] for ring in d["footprint"]]
        plan, rec = doorway_as_wall(plan, rings)
        records.append({"door": d["id"], **rec})
    buf = io.BytesIO()
    Image.fromarray(plan, mode="L").save(buf, format="PNG")
    return buf.getvalue(), records


def render(plan_png: bytes, warp_l1: dict, places: Sequence[dict], area: str, doors: Sequence[dict],
           levels: Optional[Dict[str, Optional[float]]] = None, cut_plane_z_m: Optional[float] = None,
           storey: Optional[str] = None) -> Tuple[Dict[str, bytes], List[dict]]:
    """(the silent level's three files, as ``bim_numbered.render`` writes them of the plan with the doorway drawn as
    wall, keyed by M0's store paths; the edit's records)."""
    from . import bim_numbered
    edited, records = plan_with_doorway(plan_png, warp_l1, doors)
    files = bim_numbered.render(edited, warp_l1, places, area, levels, cut_plane_z_m, storey)
    return files, records


def doors_sha256(doors: Sequence[dict]) -> str:
    """The sha256 of the doorway's door records as the drawing reads them (id and footprint), canonical JSON."""
    what = [{"id": d["id"], "footprint": d["footprint"]} for d in doors]
    return hashlib.sha256(json.dumps(what, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ----- the pin --------------------------------------------------------------------------------------------------------
RUNNER = "framework/runner/src/mapnav_runner"
PIN_BOOKKEEPING = ("PIN_BOOKKEEPING", "RUNNER", "pin_keys", "pin_block", "block_problems", "level_files",
                   "moved_keys", "__all__")


def pin_keys(manifest: dict, doors: Sequence[dict], read=None) -> dict:
    """M0's keys (``bim_numbered.pin_keys``: its code, the font, Pillow, FreeType and its inputs) with this module's
    code (every top-level definition but the pin's bookkeeping) and the doorway's door records (``doors_sha256``)."""
    from . import bim_numbered
    from .bim_episodes import Except, named_sha256, repo_read
    read = read or repo_read
    keys = bim_numbered.pin_keys(manifest, read)
    keys["silent_code_sha256"] = named_sha256([(f"{RUNNER}/bim_silent.py", Except(PIN_BOOKKEEPING))], read)
    keys["doors_sha256"] = doors_sha256(doors)
    return keys


def moved_keys(block: dict, now: dict) -> List[str]:
    """Each key whose pinned value differs from ``now``'s, as ``<key> <at pin> at pin, <now> now``."""
    was = (block or {}).get("pin_keys") or {}
    shown = (lambda v: json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v))
    return [f"{k} {shown(was.get(k))} at pin, {shown(now.get(k))} now" for k in sorted(set(was) | set(now))
            if was.get(k) != now.get(k)]


def pin_block(level: str, files: Dict[str, bytes], doors: Sequence[dict], records: List[dict], keys: dict,
              closure: str) -> dict:
    """``levels.<level>``: what the level is, the doorway it draws as wall, the edit's records, its files' pins (at the
    level's own store paths) and its keys."""
    from .bim_numbered import LABELS, MAP, WARP, pixels_sha256
    doc = json.loads(files[LABELS])
    mine = dict(zip((MAP, WARP, LABELS), files_of(level)))
    pins = {mine[rel]: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)} for rel, raw in files.items()}
    pins[mine[MAP]]["pixels_sha256"] = pixels_sha256(files[MAP])
    return {"map": f"the numbered plan (M0) with the doorway closure {closure} shuts drawn as wall (M_s, RQ3)",
            "kind": KIND, "of": "L0", "closure": closure, "doors": [d["id"] for d in doors],
            "size_px": doc["size_px"], "enlargement": doc["enlargement"], "sent_size_px": doc["sent_size_px"],
            "numbers": len(doc["labels"]), "valid": True, "files": pins, "edit": records, "rule": RULE,
            "pin_keys": keys}


def block_problems(level: str, block) -> List[str]:
    """What is wrong with a silent level's pin block (empty: nothing)."""
    if not is_silent(level):
        return [f"{level!r} is not a silent level (L0s<k>)"]
    if not isinstance(block, dict) or block.get("kind") != KIND:
        return [f"levels.{level} is not a {KIND} block"]
    out = []
    want = set(files_of(level))
    files = block.get("files")
    if not isinstance(files, dict) or set(files) != want:
        out.append(f"levels.{level}.files must pin {sorted(want)}")
    if not isinstance(block.get("doors"), list) or not block["doors"]:
        out.append(f"levels.{level}.doors must name the doorway's doors")
    if not isinstance(block.get("pin_keys"), dict):
        out.append(f"levels.{level}.pin_keys must hold the keys its bytes depend on")
    return out


def level_files(area: str, manifest: dict, folder: Path, level: str) -> dict:
    """A silent level's files, as ``bim_areas.level_files`` serves a level: its map (a method input), warp and labels,
    each checked against its pin; its parse where the manifest names one (``parses.<level>``; none until its reading
    is paid for: then its map is unparsed, as ``inputs`` says)."""
    from mapnav_eval.provenance import file_sha256
    from .bim_areas import AreaRefused
    block = (manifest.get("levels") or {}).get(level)
    problems = block_problems(level, block)
    if problems:
        raise AreaRefused(f"area {area}: " + "; ".join(problems))
    map_rel, warp_rel, labels_rel = files_of(level)
    for rel in (map_rel, warp_rel, labels_rel):
        path = folder / rel
        if not path.is_file():
            raise AreaRefused(f"{path} is missing: make the silent levels in this store (./mapnav area closures "
                              f"{area})")
        if file_sha256(path) != block["files"][rel]["sha256"]:
            raise AreaRefused(f"{path} has sha256 {file_sha256(path)}, the manifest pins "
                              f"{block['files'][rel]['sha256']}")
    return {"map": folder / map_rel, "parse": None, "parse_record": None, "warp": folder / warp_rel,
            "labels": folder / labels_rel, "places": None, "plan": None}


__all__ = ["FLOOR", "INK", "JAMB_INSET_PX", "JAMB_SEARCH_PX", "KIND", "LEVEL_RE", "REACH_PX", "RULE",
           "SWING_MARGIN_PX", "SilentRefused", "block_problems", "doors_sha256", "doorway_as_wall", "files_of",
           "is_silent", "level_files", "level_of", "moved_keys", "pin_block", "pin_keys", "plan_with_doorway",
           "render"]
