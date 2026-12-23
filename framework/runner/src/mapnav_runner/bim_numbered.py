"""A BIM floor's numbered plan (M0, DECISIONS fw-53 (3)): map level ``L0``, the floor's design plan (level ``L1``)
with each numbered place's own number drawn in it, a labelled level of the area.

    ./mapnav area number <A> --pin      make the level's three files into the area's store and pin them in its
                                        manifest (``levels.L0``)
    ./mapnav area number <A>            another machine: make them again, each the pinned bytes, into its store

THE NUMBERS (``numbers``). The places of the floor's places file in use, as the draw reads them (the plan's rooms,
``truth/places.json``; on a floor whose plan names no rooms, the pinned places file's units,
``truth/unit_places.json``, its common places left out): each place whose own name (``plan_name``: the plan's room
number, the places file's unit name) is a number by ``NUMBER_RE`` (one to eight letters, digits, dots and hyphens,
at least one digit) is numbered with that name, as the drafts of 14 Nov numbered them. A name that is not one is not
drawn (the labels file lists it, with why): the corpus's text is untrusted, and only a number reaches the picture. Two
places of one number are refused: the map would not tell them apart. M0 shows one storey, the floor's (its manifest's
``corpus.storey``, ``shown_storey``), so a name that begins with that storey's key and a hyphen (``storey_key``: the
storey's name up to its first underscore, ``L1`` of ``L1_Storey_1ST_FLOOR``) is numbered without that prefix where
what is left is a number (ctr's ``L1-U03`` is drawn ``U03``; sixty5's ``5.01`` on its storey ``L7_...`` keeps its
name): on the one storey the map shows the prefix tells the reader nothing, and it would only widen the boxes
(DECISIONS fw-56). The labels file records each number so drawn with its name (``storey_prefix``), only where the rule
acted: a floor whose names carry no such prefix keeps its labels' form.

THE PICTURE (``render``). The plan picture enlarged by an integer factor ``k`` with nearest-neighbour sampling (every
pixel of the plan an exact k x k block: no resampling arithmetic), ``k`` the smallest from 1 to ``K_MAX`` at which the
box a model receives a map in binds (``mapnav_agent.pictures.map_sent_size`` makes the picture smaller), so the plan
reaches the model at the most detail the box allows. Each number is written in bold (``FONT``, the repository's DejaVu
Sans Bold, pinned by its sha256), black on a white box with a black outline, centred at its place's inner point (the
places file's ``inner_point``, pinned with it); the font's em is ``SENT_EM_PX`` as the model receives the map (in the
picture's own pixels: that over the box's scale, rounded up), the box's padding, outline and corners in proportion. A
number whose box leaves the picture, or two boxes that overlap, are refused, never drawn over: every number is whole
and apart. A place whose floor lies above the plan's cut plane (its floor height in G*'s destinations, over the plan
JSON's ``cut_plane_z_m``: the plane cuts through that floor, so the plan fills the place as it fills a cut element) is
drawn as floor first (``above_cut``, ``drawn_as_floor``): the plan's cut fill (``CUT_FILL``) inside its outline turns
white, its lines (door swings, fixtures) stay, before the enlargement. Nothing else of the plan changes.

THE WARP (``truth/L0/warp.json``): the plan's own exact affine (L1's) with its pixels scaled by ``k`` (an integer:
exact). THE LABELS (``truth/L0/labels.json``, EVALUATION SIDE as every level's labels): one label per number, its
``text``, its ``target`` (the place's id), the place's outer ring in world metres (``footprint``), its inner point
(``anchor_world``), where it is drawn (``anchor_px``, ``box_px``), with the font, ``k`` and the size the model receives;
and the places not numbered, with why.

THE PIN (``levels.L0`` of the manifest, ``pin_block``): each file by sha256 and bytes (the map also by its decoded
pixels' sha256: a picture made again by another PNG encoder is told apart from one drawn otherwise), the picture's
size, its number count, the rule, and the keys the bytes depend on (``pin_keys``: this module's drawing code, the
client box's code, the warp's code, the font file, Pillow's and FreeType's versions, and the pinned sha256 of the plan
picture, its warp, the places file read, the plan's JSON and G*). A level whose keys moved is stale and never
served (``level_files``); it is made again and pinned on purpose: ``levels.L0`` and ``parses.L0`` taken out of the
manifest (and its request pin, which names M0's numbers), then ``./mapnav area number <A> --pin``.

The level has no episode rows yet: the BIM draw gives its rows at L1 (``bim_areas.LEVELS``); its rows come with the
request sentences (docs/KNOWN_GAPS.md).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mapnav_eval.provenance import file_sha256

NUMBERED = "L0"
MAP = f"maps/{NUMBERED}/map.png"
WARP = f"truth/{NUMBERED}/warp.json"
LABELS = f"truth/{NUMBERED}/labels.json"
FILES = (MAP, WARP, LABELS)
LABELS_SCHEMA = "mapnav.bim_labels/1"
KIND = "numbered_plan"
FONT = "framework/mapladder/fonts/DejaVuSans-Bold.ttf"      # a repository path (``font_path``)
NUMBER_RE = re.compile(r"^(?=.*[0-9])[0-9A-Za-z][0-9A-Za-z.\-]{0,7}$")
K_MAX = 4                     # the plan's largest enlargement
SENT_EM_PX = 20               # the numbers' em as the model receives the map
PAD_EM = (0.3, 0.15)          # a box's padding around its text, in ems (across, down)
OUTLINE_EM = 0.1              # a box's outline, in ems (at least 1 px)
CORNER_EM = 0.25              # a box's corner radius, in ems
GAP_PX = 1                    # two boxes keep at least this between them
CUT_FILL = 90                 # the grey the corpus's plans fill what their cut plane cuts with (every BIM plan here)
FLOOR_GREY = 255              # the plans' floor
RULE = ("the floor's design plan (L1), each place whose floor (G*) lies above the plan's cut plane drawn as floor (the "
        "plan's cut fill inside its outline white, its lines kept), enlarged by the smallest integer factor (1 to 4, "
        "nearest-neighbour) at which "
        "the box a model receives a map in binds; each place of the places file in use whose own name is a number "
        "(1 to 8 letters, digits, dots and hyphens, at least one digit) numbered with it, black bold DejaVu Sans on a "
        "white outlined box centred at the place's inner point, the font's em 20 px as the model receives the map; a "
        "box leaving the picture or two boxes overlapping refused (mapnav_runner.bim_numbered)")


class NumberedRefused(Exception):
    """The numbered plan cannot be drawn as the rule says (a number's box, two places of one number)."""


# ----- the numbers, the picture, the warp, the labels ----------------------------------------------------------------
def storey_key(storey: Optional[str]) -> Optional[str]:
    """The key of a corpus storey's name: the part before its first underscore (``L1`` of ``L1_Storey_1ST_FLOOR``);
    None for no name or a name without one."""
    if not isinstance(storey, str) or "_" not in storey:
        return None
    return storey.split("_", 1)[0] or None


def shown_storey(manifest: dict) -> Optional[str]:
    """The one storey a floor's M0 shows: its manifest's corpus storey."""
    return (manifest.get("corpus") or {}).get("storey")


def numbers(places: Sequence[dict], storey: Optional[str] = None) -> Tuple[List[Tuple[dict, str]], List[dict]]:
    """([(place, its number)], [{target, why}] of the places not numbered), each in the places' id order: a place is
    numbered by its own name when that name is a number (``NUMBER_RE``); a common place (a places file's corridor) and
    a place whose name is not a number are not. ``storey``: the one storey the map shows; a name that begins with its
    key and a hyphen is numbered without that prefix where what is left is a number (module docstring). Two places of
    one number: ``NumberedRefused``."""
    key = storey_key(storey)
    prefix = f"{key}-" if key else None
    out, left, seen = [], [], {}
    for p in sorted(places, key=lambda q: q["id"]):
        name = p.get("plan_name")
        if p.get("kind") == "common":
            left.append({"target": p["id"], "why": "a common place (shared floor), never a goal"})
        elif not isinstance(name, str) or not NUMBER_RE.match(name):
            left.append({"target": p["id"], "why": "its name is not a number (1 to 8 letters, digits, dots and "
                                                   "hyphens, at least one digit)"})
        elif p.get("inner_point") is None:
            left.append({"target": p["id"], "why": "it has no inner point"})
        else:
            text = name[len(prefix):] if prefix and name.startswith(prefix) and NUMBER_RE.match(name[len(prefix):]) \
                else name
            if text in seen:
                raise NumberedRefused(f"places {seen[text]} and {p['id']} have the one number {text!r}: the map would "
                                      "not tell them apart")
            seen[text] = p["id"]
            out.append((p, text))
    return out, left


def enlargement(width: int, height: int) -> Tuple[int, Tuple[int, int]]:
    """(k, the size the model receives the k-fold picture at): the smallest k from 1 to ``K_MAX`` at which the box
    binds (``map_sent_size`` makes the picture smaller), else ``K_MAX``."""
    from mapnav_agent.pictures import map_sent_size
    for k in range(1, K_MAX + 1):
        sent = map_sent_size(width * k, height * k)
        if sent != (width * k, height * k) or k == K_MAX:
            return k, sent
    raise AssertionError("unreachable")


def scaled_warp(warp_l1: dict, k: int, size: Sequence[int]) -> dict:
    """L1's affine with its pixels scaled by ``k``: world = M1 diag(1/k, 1/k, 1) p, p = diag(k, k, 1) N1 world."""
    from mapnav_eval.score import make_affine
    p = warp_l1["params"]
    m1, n1 = p["matrix_px_to_world"], p["matrix_world_to_px"]
    m0 = [[m1[r][0] / k, m1[r][1] / k, m1[r][2]] for r in range(2)] + [list(m1[2])]
    n0 = [[n1[r][c] * k for c in range(3)] for r in range(2)] + [list(n1[2])]
    return make_affine([int(size[0]), int(size[1])], m0, n0, level=NUMBERED)


def to_px(warp: dict, x: float, y: float) -> Tuple[float, float]:
    n = warp["params"]["matrix_world_to_px"]
    return n[0][0] * x + n[0][1] * y + n[0][2], n[1][0] * x + n[1][1] * y + n[1][2]


def font_path() -> Path:
    from .paths import REPO
    return REPO / FONT


def above_cut(places: Sequence[dict], levels: Dict[str, Optional[float]], cut_plane_z_m: float) -> List[dict]:
    """The places whose floor (``levels``: {place id: its floor height}, G*'s destinations) lies above the plan's cut
    plane, in the places' order: the plane cuts through their floor, and the plan fills them as a cut element."""
    return [p for p in places if levels.get(p["id"]) is not None and levels[p["id"]] > cut_plane_z_m]


def drawn_as_floor(plan, warp_l1: dict, places: Sequence[dict]) -> int:
    """``plan`` (the plan's own grey pixels, changed in place) with the cut fill (``CUT_FILL``) inside each place's
    outline (its holes left out) drawn as floor (``FLOOR_GREY``), every other pixel kept (the lines: door swings,
    fixtures); returns how many pixels it changed."""
    from PIL import Image, ImageChops, ImageDraw
    inside = Image.new("1", plan.size, 0)
    pen = ImageDraw.Draw(inside)
    for place in places:
        rings = place["footprint_rings"]
        pen.polygon([to_px(warp_l1, *q[:2]) for q in rings[0]], fill=1)
        for hole in rings[1:]:
            pen.polygon([to_px(warp_l1, *q[:2]) for q in hole], fill=0)
    where = ImageChops.logical_and(inside, plan.point(lambda v: 255 if v == CUT_FILL else 0, "1"))
    changed = where.convert("L").histogram()[255]
    plan.paste(FLOOR_GREY, mask=where)
    return changed


def render(plan_png: bytes, warp_l1: dict, places: Sequence[dict], area: str,
           levels: Optional[Dict[str, Optional[float]]] = None,
           cut_plane_z_m: Optional[float] = None, storey: Optional[str] = None) -> Dict[str, bytes]:
    """The level's three files ({``MAP``, ``WARP``, ``LABELS``: bytes}) of the plan picture, L1's warp and the places
    (module docstring), each place above the plan's cut plane (``cut_plane_z_m``, its floor in ``levels``) drawn as
    floor first, each number of the one storey the map shows (``storey``) without that storey's prefix;
    ``NumberedRefused`` where the rule cannot be kept."""
    from PIL import Image, ImageDraw, ImageFont, features
    from .bim_areas import json_bytes
    numbered, left = numbers(places, storey)
    with Image.open(io.BytesIO(plan_png)) as im:
        plan = im.convert("L")
    floor = above_cut(places, levels or {}, cut_plane_z_m) if cut_plane_z_m is not None else []
    floor_px = {p["id"]: drawn_as_floor(plan, warp_l1, [p]) for p in floor}
    k, sent = enlargement(*plan.size)
    size = (plan.width * k, plan.height * k)
    picture = plan.resize(size, Image.Resampling.NEAREST)
    scale = max(sent) / max(size)                  # the box's scale: the picture's pixels as the model receives them
    em = math.ceil(SENT_EM_PX / scale)
    pad = (round(PAD_EM[0] * em), round(PAD_EM[1] * em))
    outline, corner = max(1, round(OUTLINE_EM * em)), round(CORNER_EM * em)
    font = ImageFont.truetype(str(font_path()), em)
    warp = scaled_warp(warp_l1, k, size)
    pen = ImageDraw.Draw(picture)
    labels, boxes = [], []
    for place, text in numbered:
        x, y = place["inner_point"][:2]
        u, v = to_px(warp, x, y)
        cu, cv = int(math.floor(u + 0.5)), int(math.floor(v + 0.5))
        left_, top, right, bottom = pen.textbbox((cu, cv), text, font=font, anchor="mm")
        box = (left_ - pad[0] - outline, top - pad[1] - outline, right + pad[0] + outline, bottom + pad[1] + outline)
        if box[0] < 0 or box[1] < 0 or box[2] > size[0] - 1 or box[3] > size[1] - 1:
            raise NumberedRefused(f"number {text!r} (place {place['id']}): its box {list(box)} leaves the "
                                  f"{size[0]} x {size[1]} picture")
        for other, b in boxes:
            if not (box[2] + GAP_PX < b[0] or b[2] + GAP_PX < box[0] or box[3] + GAP_PX < b[1]
                    or b[3] + GAP_PX < box[1]):
                raise NumberedRefused(f"numbers {other!r} and {text!r}: their boxes {list(b)} and {list(box)} overlap")
        boxes.append((text, box))
        labels.append({"label_id": f"{NUMBERED}-{place['id']}", "text": text, "target": place["id"], "kind": "place",
                       "footprint": place["footprint_rings"][0], "anchor_world": [x, y], "anchor_px": [cu, cv],
                       "box_px": list(box)})
    for (text, box), lab in zip(boxes, labels):
        pen.rounded_rectangle(box, radius=corner, fill=255, outline=0, width=outline)
        pen.text(tuple(lab["anchor_px"]), text, fill=0, font=font, anchor="mm")
    buf = io.BytesIO()
    picture.save(buf, format="PNG")
    doc = {"schema_version": LABELS_SCHEMA, "area": area, "level": NUMBERED, "rule": RULE,
           "size_px": list(size), "enlargement": k, "sent_size_px": list(sent),
           "font": {"file": FONT, "sha256": file_sha256(font_path()), "em_px": em, "sent_em_px": SENT_EM_PX,
                    "pillow": _pillow(), "freetype": features.version("freetype2")},
           "labels": labels, "not_numbered": left}
    if floor:                       # only where the rule drew: a floor without such a place keeps its labels' form
        doc["drawn_as_floor"] = [{"target": p["id"], "floor_level_m": levels[p["id"]], "cut_plane_z_m": cut_plane_z_m,
                                  "pixels": floor_px[p["id"]]} for p in floor]
    short = [{"target": p["id"], "name": p["plan_name"], "number": text} for p, text in numbered
             if text != p["plan_name"]]
    if short:                       # only where the prefix rule acted: other floors keep their labels' form
        doc["storey_prefix"] = {"storey": storey, "prefix": f"{storey_key(storey)}-", "numbers": short}
    return {MAP: buf.getvalue(), WARP: json_bytes(warp), LABELS: json_bytes(doc)}


def pixels_sha256(png: bytes) -> str:
    """The sha256 of a picture's decoded pixels (its mode and size first), whatever encoder wrote the file."""
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        im.load()
        head = f"{im.mode} {im.width} {im.height}\n".encode()
        return hashlib.sha256(head + im.tobytes()).hexdigest()


def _pillow() -> str:
    import PIL
    return PIL.__version__


# ----- the pin --------------------------------------------------------------------------------------------------------
RUNNER = "framework/runner/src/mapnav_runner"
# The pin's own bookkeeping in this module: no byte of the level depends on it, so an edit of it stales no pin. Every
# other top-level definition of this module is hashed (``CODE``), a helper added later among them; with it the box a
# model receives a map in, the warp's form and the JSON form.
PIN_BOOKKEEPING = ("PIN_BOOKKEEPING", "CODE", "RUNNER", "PIN_KEYS", "pin_keys", "moved_keys", "inputs_of",
                   "pin_block", "pins_of", "block_problems", "stale", "make", "level_files", "check_line",
                   "NumberedRefused", "__all__")
CODE = (
    (f"{RUNNER}/bim_numbered.py", "except", PIN_BOOKKEEPING),
    ("framework/agent/src/mapnav_agent/pictures.py", "only", ("MAP_LONG_MAX_PX", "MAP_MAX_PIXELS", "map_sent_size",
                                                              "_inside")),
    ("framework/eval/src/mapnav_eval/score/warp_model.py", "only", ("AffineWarp", "_homogeneous", "make_affine")),
    (f"{RUNNER}/bim_areas.py", "only", ("json_bytes",)),
)
PIN_KEYS = ("code_sha256", "font_sha256", "pillow", "freetype", "inputs")


def inputs_of(manifest: dict) -> Dict[str, Optional[str]]:
    """{the store path of each file the level is made from: its pinned sha256}: the plan picture, its warp, the
    places file the draw reads (``bim_areas.level_files``' places: the units' where the floor pins them), the plan's
    JSON (its cut plane) and G* (each place's floor height)."""
    from . import bim_areas
    from .bim_units import UNIT_PLACES
    units = bim_areas.unit_pins(manifest)
    pins = {**manifest.get("files", {}), **manifest.get("derived", {}), **units,
            bim_areas.GSTAR_FILE: manifest.get("gstar") or {}}
    places = UNIT_PLACES if units else bim_areas.PLACES
    return {rel: (pins.get(rel) or {}).get("sha256")
            for rel in (bim_areas.MAP, bim_areas.WARP, places, bim_areas.PLAN, bim_areas.GSTAR_FILE)}


def pin_keys(manifest: dict, read=None) -> dict:
    """Every key the level's bytes depend on (``PIN_KEYS``), now: the code by content through ``read`` (default this
    checkout's files), the font file's sha256, Pillow's and FreeType's versions, and the inputs' pins
    (``inputs_of``)."""
    from PIL import features
    from .bim_episodes import Except, named_sha256, repo_read
    read = read or repo_read
    parts = [(path, Except(names) if how == "except" else names) for path, how, names in CODE]
    return {"code_sha256": named_sha256(parts, read), "font_sha256": hashlib.sha256(read(FONT)).hexdigest(),
            "pillow": _pillow(), "freetype": features.version("freetype2"), "inputs": inputs_of(manifest)}


def moved_keys(block: dict, now: dict) -> List[str]:
    """Each key of ``PIN_KEYS`` whose pinned value differs from ``now``'s, as ``<key> <at pin> at pin, <now> now``."""
    was = (block or {}).get("pin_keys") or {}
    shown = (lambda v: json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v))
    return [f"{k} {shown(was.get(k))} at pin, {shown(now.get(k))} now" for k in PIN_KEYS if was.get(k) != now.get(k)]


def pins_of(manifest: dict) -> Dict[str, dict]:
    """The level's file pins ({path: {sha256, bytes, ...}}), empty when the manifest pins no numbered plan."""
    block = (manifest.get("levels") or {}).get(NUMBERED)
    return dict(block.get("files") or {}) if isinstance(block, dict) else {}


def pin_block(files: Dict[str, bytes], manifest: dict) -> dict:
    """``levels.L0``: what the level is, its files' pins and its keys."""
    doc = json.loads(files[LABELS])
    pins = {rel: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)} for rel, raw in files.items()}
    pins[MAP]["pixels_sha256"] = pixels_sha256(files[MAP])
    return {"map": "the floor's design plan with each numbered place's number drawn in it (M0, DECISIONS fw-53 (3))",
            "kind": KIND, "size_px": doc["size_px"], "enlargement": doc["enlargement"],
            "sent_size_px": doc["sent_size_px"], "numbers": len(doc["labels"]),
            "valid": manifest["levels"]["L1"].get("valid"), "files": dict(sorted(pins.items())), "rule": RULE,
            "pin_keys": pin_keys(manifest)}


def block_problems(block) -> List[str]:
    """What is wrong with a manifest's ``levels.L0`` (empty: nothing)."""
    if not isinstance(block, dict):
        return [f"levels.{NUMBERED} must be the numbered plan's pin (./mapnav area number <A> --pin)"]
    out = []
    if block.get("kind") != KIND:
        out.append(f"levels.{NUMBERED}.kind must be {KIND!r}")
    files = block.get("files")
    if not isinstance(files, dict) or sorted(files) != sorted(FILES):
        out.append(f"levels.{NUMBERED}.files must pin exactly {sorted(FILES)}")
    else:
        for rel, pin in files.items():
            sha = pin.get("sha256") if isinstance(pin, dict) else None
            if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) and isinstance(pin.get("bytes"), int)):
                out.append(f"levels.{NUMBERED}.files[{rel}] needs sha256 and bytes")
    keys = block.get("pin_keys")
    if not isinstance(keys, dict) or tuple(keys) != PIN_KEYS:
        out.append(f"levels.{NUMBERED}.pin_keys must name {list(PIN_KEYS)}")
    if not isinstance(block.get("rule"), str) or not block["rule"]:
        out.append(f"levels.{NUMBERED}.rule must say how the level is drawn")
    return out


def stale(manifest: dict) -> List[str]:
    """The keys of the pinned level that moved (``moved_keys``); empty when it is fresh or not pinned."""
    block = (manifest.get("levels") or {}).get(NUMBERED)
    return moved_keys(block, pin_keys(manifest)) if isinstance(block, dict) else []


# ----- the command, the level's files, the check ----------------------------------------------------------------------
def make(area: str, machine=None, *, pin: bool = False, log=print) -> dict:
    """``./mapnav area number <A> [--pin]`` (module docstring): the level's files made from the store's pinned inputs;
    with ``pin`` (the manifest pins no numbered plan yet) pinned in the manifest, else each the pinned bytes; nothing
    is written before every check has passed. Returns what the command prints."""
    from . import bim_areas
    from .areas import _write
    from .bim_units import UNIT_PLACES
    machine = machine if machine is not None else bim_areas._machine()
    manifest = bim_areas.read_manifest(area)
    folder = bim_areas.root(area, machine, manifest)
    if not (folder / bim_areas.RECORD).is_file():
        raise bim_areas.AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare "
                                    f"{area}")
    pinned = (manifest.get("levels") or {}).get(NUMBERED)
    if pin and pinned is not None:
        raise bim_areas.AreaRefused(f"the manifest of {area} pins its numbered plan already: re-pin on purpose by "
                                    f"taking levels.{NUMBERED} and parses.{NUMBERED} out of it (and its request pin) "
                                    "and making it with --pin")
    if not pin and pinned is None:
        raise bim_areas.AreaRefused(f"the manifest of {area} pins no numbered plan yet: ./mapnav area number {area} "
                                    "--pin")
    if not pin:
        moved = stale(manifest)
        if moved:
            raise bim_areas.AreaRefused(f"area {area}'s numbered plan is stale ({'; '.join(moved)}): re-pin on purpose "
                                        f"by taking levels.{NUMBERED} and parses.{NUMBERED} out of the manifest (and "
                                        "its request pin) and making it with --pin")
    places_rel = UNIT_PLACES if bim_areas.unit_pins(manifest) else bim_areas.PLACES
    plan_png = bim_areas.checked(folder, bim_areas.MAP, manifest).read_bytes()
    warp_l1 = json.loads(bim_areas.checked(folder, bim_areas.WARP, manifest).read_text())
    places = json.loads(bim_areas.checked(folder, places_rel, manifest).read_text())["places"]
    cut_plane_z_m = json.loads(bim_areas.checked(folder, bim_areas.PLAN, manifest).read_text())["cut_plane_z_m"]
    gstar_path = folder / bim_areas.GSTAR_FILE
    if not manifest.get("gstar") or not gstar_path.is_file() \
            or file_sha256(gstar_path) != manifest["gstar"].get("sha256"):
        raise bim_areas.AreaRefused(f"area {area}'s numbered plan reads each place's floor height from G*, and "
                                    f"{gstar_path} is missing or not as pinned: ./mapnav area draw {area}")
    levels = {d["id"]: d.get("floor_level_m") for d in json.loads(gstar_path.read_text()).get("destinations") or []}
    try:
        files = render(plan_png, warp_l1, places, area, levels=levels, cut_plane_z_m=cut_plane_z_m,
                       storey=shown_storey(manifest))
    except NumberedRefused as exc:
        raise bim_areas.AreaRefused(f"area {area}'s numbered plan: {exc}") from None
    doc = json.loads(files[LABELS])
    if not doc["labels"]:
        raise bim_areas.AreaRefused(f"area {area}: no place of {places_rel} has a number to draw, so the floor has no "
                                    "numbered plan")
    if not pin:
        for rel, raw in files.items():
            want, got = pinned["files"][rel], hashlib.sha256(raw).hexdigest()
            if got != want["sha256"]:
                same = rel == MAP and pixels_sha256(raw) == want.get("pixels_sha256")
                raise bim_areas.AreaRefused(
                    f"area {area}: {rel} is made here with sha256 {got}, the manifest pins {want['sha256']}"
                    + (" (the same pixels: this machine's PNG encoder differs from the pin's)" if same else ""))
    for rel, raw in files.items():
        _write(folder, rel, raw, manifest["split"])
    if pin:
        manifest["levels"] = {NUMBERED: pin_block(files, manifest),
                              **{k: v for k, v in manifest["levels"].items() if k != NUMBERED}}
        manifest["parses"] = {NUMBERED: None, **{k: v for k, v in manifest["parses"].items() if k != NUMBERED}}
        bim_areas.write_manifest(area, manifest)
    log(f"{area}: {len(doc['labels'])} numbers drawn ({', '.join(lab['text'] for lab in doc['labels'])}) on a "
        f"{doc['size_px'][0]} x {doc['size_px'][1]} picture (x{doc['enlargement']}), received at "
        f"{doc['sent_size_px'][0]} x {doc['sent_size_px'][1]}"
        + "".join(f"; place {d['target']} drawn as floor (its floor {d['floor_level_m']} m above the cut plane at "
                  f"{d['cut_plane_z_m']} m, {d['pixels']} pixels)" for d in doc.get("drawn_as_floor") or ()))
    return {"area": area, "level": NUMBERED, "pinned": pin, "store": str(folder),
            "drawn_as_floor": doc.get("drawn_as_floor") or [],
            "numbers": [{"text": lab["text"], "target": lab["target"]} for lab in doc["labels"]],
            "not_numbered": doc["not_numbered"], "size_px": doc["size_px"], "enlargement": doc["enlargement"],
            "sent_size_px": doc["sent_size_px"], "font_em_px": doc["font"]["em_px"],
            "files": {rel: hashlib.sha256(raw).hexdigest() for rel, raw in files.items()}}


def level_files(area: str, manifest: dict, folder: Path) -> dict:
    """The level's files (``bim_areas.level_files``' form), each checked against its pin; refused when the manifest
    pins no numbered plan or its pin is stale (``stale``: never served)."""
    from . import bim_areas
    from .bim_units import UNIT_PLACES
    if (manifest.get("levels") or {}).get(NUMBERED) is None:
        raise bim_areas.AreaRefused(f"area {area} has no numbered plan pinned (./mapnav area number {area} --pin)")
    moved = stale(manifest)
    if moved:
        raise bim_areas.AreaRefused(f"area {area}'s numbered plan is stale ({'; '.join(moved)}): it is never served "
                                    f"(re-pin on purpose: levels.{NUMBERED} and parses.{NUMBERED} taken out, then "
                                    f"./mapnav area number {area} --pin)")
    for rel in FILES:
        bim_areas.checked(folder, rel, manifest)
    places = UNIT_PLACES if bim_areas.unit_pins(manifest) else bim_areas.PLACES
    return {"map": folder / MAP, "parse": None, "parse_record": None, "warp": folder / WARP,
            "labels": folder / LABELS, "places": bim_areas.checked(folder, places, manifest),
            "plan": folder / bim_areas.PLAN}


def check_line(area: str, manifest: dict, folder: Optional[Path]) -> Tuple[str, str]:
    """The area check's line of the numbered plan: PENDING while the manifest pins none or this store lacks its files;
    FAIL when its pin is stale or a store file is not the pinned one; PASS otherwise."""
    from . import bim_areas
    if (manifest.get("levels") or {}).get(NUMBERED) is None:
        return bim_areas.PENDING, (f"no numbered plan (M0, level {NUMBERED}) pinned: ./mapnav area number {area} --pin "
                                   "draws each numbered place's number on the plan (fw-53 (3))")
    moved = stale(manifest)
    if moved:
        return bim_areas.FAIL, f"the pinned numbered plan is stale ({'; '.join(moved)})"
    if folder is None or not all((folder / rel).is_file() for rel in FILES):
        return bim_areas.PENDING, f"this store holds no numbered plan: ./mapnav area number {area}"
    try:
        for rel in FILES:
            bim_areas.checked(folder, rel, manifest)
    except bim_areas.AreaRefused as exc:
        return bim_areas.FAIL, str(exc)
    block = manifest["levels"][NUMBERED]
    return bim_areas.PASS, (f"{block['numbers']} numbers on a {block['size_px'][0]} x {block['size_px'][1]} picture, "
                            "as pinned")
