"""A BIM area's G*, places and episodes (P26 part A, fw-26): ``./mapnav area draw <bim A> [--pin]``.

    ./mapnav area draw bimlakekegonsahomeF1 --pin     G* and the episodes drawn and pinned in the manifest
    ./mapnav area draw bimlakekegonsahomeF1           drawn again into this machine's store, checked against the pins
    ./mapnav area draw bimlakekegonsahomeF1 --pin --requests FILE    the episodes pinned again with the floor's
                                                      request file (``bim_requests``), G* and every trip as pinned
    ./mapnav area draw bimlakekegonsahomeF1 --requests FILE          another machine: the pinned file placed first

Everything here is evaluation side (truth); nothing reaches a method. No model, no GPU, no Isaac: the W0 stage's
collision geometry is read with the framework's own pxr (``mapnav_eval.stage_truth.extract``), its walkable field
computed for the reference body (numpy), G* derived from it (``gstar``) and the episodes drawn by MapLadder's rules
(``episode_draw``) where they apply.

- **The floor's box** (``floor_box``): the plan picture's world extent (``truth/area_frame.json``) and the band from
  ``BAND_BELOW_M`` under the storey's elevation to ``BAND_ABOVE_M`` over it (the truth package's cross-check window:
  the corpus's support window under the floor, and above the tallest room a body needs).
- **The reference body** (``REFERENCE_BODY``): ``capsule``, O73's body and the default run body (its carrier config
  ``point-carrier.json``): one body for every floor, so every BIM area's G* is the same rule's.
- **G*** (``gstar.derive``): from the field, the plan's elevation and cut plane and the building's footprint as the
  plan draws it (``plan_footprint``: what its drawn outline encloses, the ink (which draws each door leaf) closed over
  cracks and its holes filled; the yard and the street at grade outside it are never the floor), checked against the
  stage's floor slabs and replaced by them where it disagrees (``choose_footprint``), with the places
  as its ``destinations`` (MapLadder's form: id, footprint, front node; the name is not on the map). The cached
  geometry is used again only for this stage, box, extractor, pxr and census (``cache_key``); a draw without ``--pin`` also checks the geometry's digest and the stage
  truth's code against those at pin.
- **Places** (``places_of``): the plan's rooms (``truth/places.json``); where the plan names none, the units of the
  floor's pinned places file (``truth/unit_places.json``, below), and the stage's IfcSpace elements are then counted and
  pinned as not its places; else the W0 stage's ``IfcSpace`` elements of the storey (``stage_spaces``: their outline
  from their meshes, their IFC GlobalId and name); where the stage holds none either, the floor has no places, so no
  goals and no episodes (said by its check).
- **A places file** (fw-31; ``./mapnav area places <A> --from FILE --origin TEXT --pin``, ``bim_units``): a floor
  whose plan names no rooms takes its places from a places file another team derives from the building model: its
  units (kind ``unit``, the goals) and its shared floor (kind ``common``, never a goal), with its declared start rule
  (``starts``). Reading and checking it live in ``bim_units``, outside this module's hashed code; what the drawn bytes
  depend on stays here: the places derived from the stored file (``unit_places``) and the start rule
  (``start_rule_of``: ``in_common``, a start covered by a common place; ``outside_places``, covered by no place).
- **Goals**: a place is on its own level (``place_levels``: the median standing height of the floor's nodes inside
  its outline); every place with a G* node inside its outline on that level (within the reference body's step) is a
  goal; its front node is the one of them nearest its inner point, and its target nodes (as the hub's branch set is
  MapLadder's: the length class reads the walk to the nearest) every G* node in its headline success zone, by walking
  (below). A place with no node there is no goal, and its destination says why. Its rows carry its floor height
  (``goal.floor_level_m``), which the scorer's zone reads.
- **Success zones** (indoor, O25 amended for rooms by the owner's ruling fw-27 (4)): a room goal's distance is the
  body's shortest walk to the room's floor (``mapnav_eval.score.room_zone``: the standable nodes inside its outline
  within a step of its floor height, 0 on it), so the headline zone is the room's floor and 1.0 m walked from it (1.5 m
  and 2.0 m the further columns): never through a wall or a closed leaf that is no door element (a door element is open
  in the truth, MAINTAINING 7.30, so the zone passes its doors), never on a level over or under the room. The
  draw measures it with the reference body on W0 (``room_zones.reference_zones``); a run with its own body on its own
  stage (``room_zones.for_run``).
- **Episodes** (``episode_draw.draw`` with this family's ``AreaData``): the design plan's level (L1), and the numbered
  plan's (M0, ``L0``, ``numbered_of``) where the manifest pins it, one row per trip and level, a trip's rows alike but
  for their level's own fields (M0's row names the goal by its number, ``goals_of``); the indoor length classes and
  cuts, the edge margin inside the plan's frame, the start rule (O26), starts on G* nodes, the deterministic seed;
  start class "landmark" never applies (no landmark is drawn on a design plan), so every cell takes its length class's
  general start (the existing fallback); the start rule's distance is the scorer's, by walking (``AreaData.distance``).
  The room graph's bits read the places as its rooms (``UNIT_M`` as MapLadder's indoor unit). ``ref_length_m`` is
  map2world's own L* (``reference``): the field's shortest walk of the reference body from the start into the goal
  room's headline zone (its floor and the radius walked from it, principle T), not the G* walk.
- **The pin's keys** (``pin_keys``, ``PIN_KEYS``; MAINTAINING 7.30): everything the drawn files depend on, written
  with the pin into the manifest's ``gstar.pin_keys`` ({established, keys}): the extractor's and the stage truth's
  code identities, pxr's version, the census, the code of G* (``gstar``), of the draw (``episode_draw``,
  ``route_bits``, and ``DRAW_CODE``: every top-level definition of this module but the pin's own bookkeeping
  (``PIN_BOOKKEEPING``), so a helper added later is keyed by default, and the named definitions elsewhere the drawn
  bytes read: the manifest's JSON form, the request rule, the start and zone constants, the warp loader, the walk cap),
  of the scorer's warp (``score.warp``, ``score.warp_model``: the start poses on the map) and of the room zones
  (``room_zones``, ``score.room_zone``), the reference body and the carrier configs the draw reads (resolved through
  the body's card, as the draw resolves them), the W0 stage identity and the area files the draw reads. A pin whose
  keys differ from now's, or that records none, is stale (``bim_areas.stale_pins``). A draw again that gives every
  pinned byte writes the keys as they are now (``record_draw``) into the committed manifest, whose data pin is then
  re-pinned; every draw leaves this machine's record of it in the store (``DRAWN``, naming the machine and the
  interpreter, ``here``), which ``./mapnav area check`` reads ("drawn here": PASS only for a record made on this
  machine under this interpreter). The block's ``geometry_at_pin`` and ``truth_code_sha256`` stay as the pin made them
  (a draw again compares the bytes against them); ``pin_keys.keys`` is the identity a stale check reads.
- **Requests** (``bim_requests``): the floor's request file, its sentences made by one rule from M0's labels ("Please
  take me to room 12."), pinned over the pinned episodes by ``--pin --requests FILE`` once M0 is pinned
  (``repin_problems``: G*, the stage places and every trip's measured content as pinned, each row of a pinned level
  its pinned row but for its request sentence and its goal's names on the maps), the manifest's ``requests`` its
  sha256 and the owner's approval; the rows carry the sentences only once the file names that approval (O27,
  ``area_requests.request_of``), else ``request`` None and its pending source. The episodes block pins the verdicts'
  measuring key with them (``episodes.measuring_sha256``, ``bim_rungs.measuring_sha256``: what the rung verdicts
  measure of the trips).

The store (beside the area's files, ``bim_areas``)::

    truth/w0_geometry.npz            the W0 stage's collision geometry in the floor's box (a cache; its digest recorded)
    truth/gt_graph/gt_graph.json     G* (pinned: manifest ``gstar``)
    truth/stage_places.json          the stage's IfcSpace places, where the plan names no rooms (pinned with G*)
    truth/unit_places_source.json    a places file's bytes as accepted (pinned: manifest ``places.units.source``)
    truth/unit_places.json           its places with their kinds, derived (pinned: manifest ``places.units``)
    truth/episodes/dev/episodes.jsonl, draw.json      the episodes (pinned: manifest ``episodes``) and the draw's record
    truth/DRAWN.json                 this machine's record of its last draw: when, which pins, which keys (``DRAWN``)
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GEOMETRY = "truth/w0_geometry.npz"
GSTAR = "truth/gt_graph/gt_graph.json"
STAGE_PLACES = "truth/stage_places.json"
REFERENCE_BODY = "capsule"            # O73's body, the default run body; its carrier config is point-carrier.json
BAND_BELOW_M = 1.0
BAND_ABOVE_M = 3.0
UNIT_M = 0.25                         # MapLadder's indoor unit (its indoor areas' spec scale), for the draw's spread
STAGE_PLACES_SCHEMA = "mapnav.bim_stage_places/1"
SPACE_CLASS = "ifcspace"
# The stage places document's ``rule`` (stage_spaces): stored in truth/stage_places.json, whose sha256 the area
# manifests pin (their gstar block's stage_places; today ctr's and sixty5's, both with no place). Written out
# in full, never taken from a docstring: Python 3.13 strips a docstring's indentation at compile time and 3.12 and
# older keep it, so a rule read from ``__doc__`` gave two byte strings on two interpreters. These are the bytes the
# pins were made with (on Python 3.13.13): the first paragraph of stage_spaces' docstring as 3.13 stored it, its line
# breaks kept. They change only with a deliberate re-pin of every area whose manifest pins a stage places file
# (framework/runner/tests/test_bim_episodes.py ties them to the pins).
STAGE_PLACES_RULE = (
    "The storey's ``IfcSpace`` elements in a stage (a path or an open ``Usd.Stage``) as places, in the plan places'\n"
    "form: an element is the nearest prim holding a class label (``stage_truth.census``) that names IfcSpace and lies\n"
    "under the storey's prim (a path segment equal to the plan's storey key); its outline the union of its meshes'\n"
    "triangles projected on the floor (world frame), its largest part where they fall apart (a place has one outline, as\n"
    "a plan room has; the other parts are counted, ``parts``, ``parts_left_out_m2``), its id its ``ifc:globalId`` (else\n"
    "its path), its name its ``ifc:name``. Read only; pxr, the framework's own.")
REF_DEFINITION = ("map2world's own L* (principle T): the reference body's shortest walk on the W0 stage's walkable "
                  "field (mapnav_eval.stage_truth) from the start to the nearest standable node within the headline "
                  "zone of the goal's room (its floor and the radius walked from it, fw-27 (4)); polyline its nodes, "
                  "simplified within one cell")


def _areas():
    from . import bim_areas
    return bim_areas


# ----- what a pin depends on (MAINTAINING 7.30) ------------------------------------------------------------------------
# Everything the drawn files (G*, the stage places, the episodes) depend on, as keys a pin records (the manifest's
# ``gstar.pin_keys``) and ``bim_areas.stale_pins`` compares with now. Code is hashed by content in the two ways the
# framework already uses: a whole file by its bytes (``score.room_zone.code_sha256``, ``extractor_sha256``) and named
# top-level definitions by their source text as ``inspect.getsource`` gives it, joined by newlines
# (``bim_rungs.verdict_code_sha256``). Neither ignores a docstring or a comment: an edit of either moves its key.
RUNNER = "framework/runner/src/mapnav_runner"
EVAL = "framework/eval/src/mapnav_eval"
PIN_FILES = {                                  # key -> the file whose bytes it hashes
    "gstar_code_sha256": f"{RUNNER}/gstar.py",
    "episode_draw_code_sha256": f"{RUNNER}/episode_draw.py",
    "route_bits_code_sha256": f"{RUNNER}/route_bits.py",
    "room_zones_code_sha256": f"{RUNNER}/room_zones.py",
    "room_zone_code_sha256": f"{EVAL}/score/room_zone.py",        # = mapnav_eval.score.room_zone_code_sha256()
    "warp_code_sha256": f"{EVAL}/score/warp.py",                  # the scorer's warp (start_pose_map, truth.load_warp)
    "warp_model_code_sha256": f"{EVAL}/score/warp_model.py",
}
class Except(tuple):
    """In ``DRAW_CODE``: every top-level definition of the file but these names (fails closed: a definition added to
    the file is hashed unless it is named here)."""


# The pin's own bookkeeping in this module: no drawn byte depends on it, so an edit of it stales no pin. Every other
# top-level definition of this module is hashed (``DRAW_CODE``), a helper added later among them.
PIN_BOOKKEEPING = Except((
    "RUNNER", "EVAL", "PIN_FILES", "Except", "PIN_BOOKKEEPING", "DRAW_CODE", "CENSUS_FILE", "PIN_KEYS",
    "definition_source", "top_level_names", "named_sha256", "census_sha256", "carrier_docs", "carrier_sha256",
    "repo_read", "pin_keys", "moved_keys", "redraw_problems", "repin_problems", "pin_blocks", "DRAWN", "DRAWN_SCHEMA",
    "here", "record_draw", "__all__"))
DRAW_CODE = (                                  # the definitions the drawn bytes depend on, file by file
    (f"{RUNNER}/bim_episodes.py", PIN_BOOKKEEPING),
    (f"{RUNNER}/bim_areas.py", ("SCORING", "json_bytes", "ring_area", "inner_point")),
    (f"{RUNNER}/area_requests.py", ("FILE", "PENDING", "approved", "request_of")),
    (f"{RUNNER}/start_check.py", ("SETTLED_START_MAX_M",)),
    (f"{RUNNER}/truth.py", ("load_warp",)),                       # the warp the start poses go through
    (f"{EVAL}/score/episode.py", ("ZONE_SCALES",)),
    (f"{EVAL}/run_config.py", ("WALK_CAP_FACTOR", "WALK_CAP_MARGIN_M", "WALK_CAP_ROUTE", "WALK_CAP_ROUTE_FACTOR",
                               "walk_cap_m")),                    # the summary's walk caps (the route term's two)
)
CENSUS_FILE = f"{EVAL}/stage_truth/census.py"
# The keys of a pin, in the order a stale pin names them. extractor_sha256 and truth_code_sha256 are the stage truth's
# own identities; carrier_sha256 the carrier configs the draw reads (the field's and the room zones'), resolved as the
# draw resolves them; stage_sha256 the W0 stage's (the manifest's stage); inputs the sha256 of each area file the draw
# reads (the plan picture and JSON, the warp, the places, the area frame: the floor's box comes from the frame).
PIN_KEYS = ("extractor_sha256", "truth_code_sha256", "pxr_version", "census_sha256", *PIN_FILES, "draw_code_sha256",
            "reference_body", "carrier_sha256", "stage_sha256", "inputs")


def definition_source(text: str, name: str) -> Optional[str]:
    """The source of the top-level definition ``name`` in a module's text: a function or class as
    ``inspect.getsource`` gives it (its decorators and every line to its end, each with its line break), an assignment
    the whole lines it spans; the last one when the module defines it twice; None when it defines it nowhere."""
    import ast
    lines = text.splitlines(keepends=True)
    found = None
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            found = node
        elif name in _assigned(node):
            found = node
    if found is None:
        return None
    first = min([found.lineno] + [d.lineno for d in getattr(found, "decorator_list", [])])
    return "".join(lines[first - 1:found.end_lineno])


def _assigned(node) -> List[str]:
    """The names a top-level assignment binds (``A = ...``, ``A: T = ...``, ``A, B = ...``)."""
    import ast
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return []
    out = []
    for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
        out += [e.id for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)]
    return out


def top_level_names(text: str) -> List[str]:
    """Every name a module's text defines at its top level (functions, classes, assignments), in file order, once."""
    import ast
    out = []
    for node in ast.parse(text).body:
        names = ([node.name] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                 else _assigned(node))
        out += [n for n in names if n not in out]
    return out


def named_sha256(parts, read) -> str:
    """One sha256 over the named definitions of ``parts`` ((repository path, names), ...), read by ``read`` (a
    repository path -> its bytes): their sources joined by newlines (``definition_source``), a name the file does not
    define the line ``<path>:<name> absent`` (so a definition added or removed moves the key). Names given as
    ``Except(...)`` are every top-level definition of the file (``top_level_names``) but those."""
    out = []
    for path, names in parts:
        text = read(path).decode("utf-8")
        if isinstance(names, Except):
            names = [n for n in top_level_names(text) if n not in names]
        out += [definition_source(text, n) or f"{path}:{n} absent" for n in names]
    return _sha("\n".join(out).encode())


def census_sha256(text: str) -> str:
    """The census's classes and categories (``stage_truth.census``'s ``CENSUS`` and ``CATEGORIES``) as the cached
    geometry's key holds them (``current_key``), hashed as ``bim_rungs.current_keys``' ``census_sha256``; read from
    the module's text (literal values), so a commit's file hashes the same way."""
    import ast
    values = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("CENSUS", "CATEGORIES")
                                                for t in node.targets):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    census, categories = values["CENSUS"], values["CATEGORIES"]
    a = json.dumps({k: list(v) for k, v in census.items()}, sort_keys=True)
    b = json.dumps({k: list(v) for k, v in categories.items() if k in census}, sort_keys=True)
    return _sha((a + "\n" + b).encode())


def carrier_docs(read, body: str) -> dict:
    """The carrier configs the draw reads, resolved as the draw resolves them and read through ``read``: ``field`` the
    walkable field's (``reference_carrier``: ``sim.carrier.config.DEFAULT_CONFIG``) and ``zones`` the room zones' of
    ``body`` (``room_zones.zone_body`` -> ``bim_rungs.carrier_config``: the file the body's ``body.json`` names,
    relative to the repository for a body of ``data/robots/bodies/``, else to its own folder; the field's for a body
    with none). So the key follows the content the body's card points at, not a fixed path."""
    import os
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG
    from . import robots
    from .paths import REPO

    def rel(path: Path) -> str:
        return Path(path).resolve().relative_to(REPO.resolve()).as_posix()
    field_doc = json.loads(read(rel(DEFAULT_CONFIG)))
    folder = robots.body_folder(body)
    card = json.loads(read(rel(folder / "body.json")))
    if card.get("kind") != "carrier":
        return {"field": field_doc, "zones": field_doc}
    base = "" if folder.parent == robots.BODIES else rel(folder)
    return {"field": field_doc, "zones": json.loads(read(os.path.normpath(os.path.join(base, card["carrier_config"]))
                                                         .replace(os.sep, "/")))}


def carrier_sha256(docs: dict) -> str:
    """The carrier configs' hash (``carrier_docs``), each as ``bim_rungs.carrier_sha256`` makes it (its JSON, keys
    sorted): the field's and the room zones' hashes joined by a line break."""
    return _sha("\n".join(_sha(json.dumps(docs[k], sort_keys=True).encode()) for k in ("field", "zones")).encode())


def repo_read(path: str) -> bytes:
    from .paths import REPO
    return (REPO / path).read_bytes()


def pin_keys(manifest: dict, *, read=None, identities: Optional[dict] = None, reference_body: Optional[str] = None
             ) -> dict:
    """Every key a pin of G* and the episodes depends on (``PIN_KEYS``), computed now: the code by content through
    ``read`` (default this checkout's files), the stage truth's identities and pxr's version as the running code gives
    them, the W0 stage identity and the draw's input files from ``manifest``. ``identities``
    ({extractor_sha256, truth_code_sha256, pxr_version}) and ``reference_body`` stand in for what cannot be read from
    files, when the keys of another commit are computed from git (``scripts/bim_pin_keys.py``)."""
    read = read or repo_read
    if identities is None:
        from pxr import Usd
        from mapnav_eval.stage_truth.extract import extractor_sha256
        from mapnav_eval.stage_truth.query import truth_code_sha256
        identities = {"extractor_sha256": extractor_sha256(), "truth_code_sha256": truth_code_sha256(),
                      "pxr_version": ".".join(str(v) for v in Usd.GetVersion())}
    bim = _areas()
    from .bim_numbered import pins_of as numbered_pins
    numbered = numbered_pins(manifest)                             # M0's files, read by the draw where pinned
    from .bim_closures import record_path as closures_path, silent_levels
    for level in silent_levels(manifest):                          # a closure record's silent levels (bim_silent)
        numbered.update(manifest["levels"][level]["files"])
    pins = {**manifest.get("files", {}), **manifest.get("derived", {}), **bim.unit_pins(manifest), **numbered}
    keys = {k: identities[k] for k in ("extractor_sha256", "truth_code_sha256", "pxr_version")}
    keys["census_sha256"] = census_sha256(read(CENSUS_FILE).decode("utf-8"))
    keys.update({k: _sha(read(path)) for k, path in PIN_FILES.items()})
    keys["draw_code_sha256"] = named_sha256(DRAW_CODE, read)
    keys["reference_body"] = reference_body or REFERENCE_BODY
    keys["carrier_sha256"] = carrier_sha256(carrier_docs(read, keys["reference_body"]))
    keys["stage_sha256"] = (manifest.get("stage") or {}).get("stage_sha256")
    keys["inputs"] = {rel: (pins.get(rel) or {}).get("sha256")          # the unit and M0 files only where pinned
                      for rel in sorted((*bim.FILE_RULES, *bim.DERIVED, *bim.unit_pins(manifest), *numbered))}
    if closures_path(manifest["area"]).is_file():                    # the floor's closure trips (bim_closures)
        keys["inputs"]["closures"] = _sha(closures_path(manifest["area"]).read_bytes())
    from .bim_trips import record_path as trips_path
    if trips_path(manifest["area"]).is_file():                       # the floor's added trips (bim_trips)
        keys["inputs"]["trips"] = _sha(trips_path(manifest["area"]).read_bytes())
    if tuple(keys) != PIN_KEYS:                                 # a key named and not computed, or the other way
        raise RuntimeError(f"pin_keys computes {list(keys)}, PIN_KEYS names {list(PIN_KEYS)}")
    return keys


def moved_keys(recorded, now: dict) -> List[str]:
    """Each key of ``PIN_KEYS`` whose value at pin (``recorded``) differs from ``now``, as ``<key> <at pin> at pin,
    <now> now``; compared exactly (a version as its whole string, a dict by every value)."""
    rec = recorded if isinstance(recorded, dict) else {}

    def shown(v):
        return json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
    return [f"{k} {shown(rec.get(k))} at pin, {shown(now[k])} now" for k in PIN_KEYS if rec.get(k) != now[k]]


def episodes_rel(split: str) -> str:
    return f"truth/episodes/{split}/episodes.jsonl"


def draw_rel(split: str) -> str:
    return f"truth/episodes/{split}/draw.json"


# ----- the floor's box and the field --------------------------------------------------------------------------------
def floor_box(plan: dict, frame: dict) -> Tuple[Tuple[float, float, float, float], Tuple[float, float]]:
    """(region (xmin, xmax, ymin, ymax), band (zmin, zmax)) of the floor (module docstring)."""
    f = frame["frame_carla"]
    e = float(plan["elevation_m"])
    return (float(f["x0"]), float(f["x1"]), float(f["y0"]), float(f["y1"])), (e - BAND_BELOW_M, e + BAND_ABOVE_M)


def reference_carrier() -> dict:
    """The reference body's carrier config document (``capsule``: point-carrier.json)."""
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG
    return json.loads(Path(DEFAULT_CONFIG).read_text())


def stage_path(area: str, manifest: dict, machine) -> Path:
    """The W0 stage's root as installed in the scene store, its identity the pinned one."""
    from mapnav_eval.scenes import SceneError, get
    from .scenes_cli import scene_env
    AreaRefused = _areas().AreaRefused
    try:
        s = get(manifest["scene"], scene_env(machine))
    except SceneError as exc:
        raise AreaRefused(str(exc).removeprefix("refused: ")) from None
    if s.state != "ready":
        raise AreaRefused(f"{manifest['scene']} is not ready: {'; '.join(s.problems)} (./mapnav area prepare {area})")
    prepared = json.loads((Path(s.manifest).parent / "prepared.json").read_text())
    if prepared.get("stage_sha256") != manifest["stage"].get("stage_sha256"):
        raise AreaRefused(f"{manifest['scene']}'s stage identity {prepared.get('stage_sha256')} is not the pinned "
                          f"{manifest['stage'].get('stage_sha256')}")
    return Path(json.loads(Path(s.manifest).read_text())["isaac_stage"])


def geometry(area: str, manifest: dict, folder: Path, plan: dict, machine, log=print):
    """The W0 stage's collision geometry in the floor's box: the store's cache when it is this stage's and this box's,
    else extracted now (pxr, the framework's own) and cached."""
    from mapnav_eval.stage_truth import GeometryError, geometry as G
    from mapnav_eval.stage_truth.extract import ExtractError, extract
    region, band = floor_box(plan, json.loads((folder / _areas().AREA_FRAME).read_text()))
    path = folder / GEOMETRY
    want = manifest["stage"].get("stage_sha256")
    if path.is_file():
        try:
            p = G.load(path)
            if cache_key(p) == current_key(want, region, band):
                return p
        except GeometryError:
            pass
    stage = stage_path(area, manifest, machine)
    log(f"area {area}: extracting the W0 stage's colliders in {region} x {band} (pxr)")
    try:
        p = extract(stage, region, band)
    except ExtractError as exc:
        raise _areas().AreaRefused(f"the W0 stage's geometry: {exc}") from None
    if p.identity()["stage_sha256"] != want:
        raise _areas().AreaRefused(f"the extracted stage's identity {p.identity()['stage_sha256']} is not the pinned "
                                   f"{want}")
    p.save(path)
    return p


def cache_key(p) -> tuple:
    """What a cached product must share with the one an extraction would make now: the stage, the box, the extractor,
    the pxr and the census's classes."""
    ident = p.identity()
    census = (p.provenance.get("census") or {})
    return (ident["stage_sha256"], tuple(p.region), tuple(p.band), ident["extractor_sha256"], ident["pxr_version"],
            json.dumps(census.get("classes"), sort_keys=True), json.dumps(census.get("categories"), sort_keys=True))


def current_key(stage_sha256: str, region, band) -> tuple:
    from pxr import Usd
    from mapnav_eval.stage_truth.census import CATEGORIES, CENSUS
    from mapnav_eval.stage_truth.extract import extractor_sha256
    return (stage_sha256, tuple(float(v) for v in region), tuple(float(v) for v in band), extractor_sha256(),
            ".".join(str(v) for v in Usd.GetVersion()),
            json.dumps({k: list(v) for k, v in CENSUS.items()}, sort_keys=True),
            json.dumps({k: list(v) for k, v in CATEGORIES.items() if k in CENSUS}, sort_keys=True))


INK_LEVEL = 200          # a plan pixel darker than this (of 255, grey) is ink: a drawn wall, window, door or fixture
FOOTPRINT_CLOSE_M = 0.6  # ink closed by a disc of this radius: a crack bridged (0.4 m in a 0.15 m wall)


def plan_footprint(picture: Path, plan: dict, grid) -> "np.ndarray":
    """The building's footprint as its design plan draws it (``gstar``'s step 1), on the field's grid: the plan's ink
    (pixels darker than ``INK_LEVEL``) closed by a disc of ``FOOTPRINT_CLOSE_M``, its holes filled (what the drawn walls
    enclose), each cell's centre read through the plan's exact ``world_to_pixel``."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    ink = np.asarray(Image.open(picture).convert("L")) < INK_LEVEL
    r = int(round(FOOTPRINT_CLOSE_M * float(plan["px_per_m"])))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    closed = ndimage.binary_closing(np.pad(ink, r + 1), structure=(xx * xx + yy * yy) <= r * r)[r + 1:-r - 1,
                                                                                                    r + 1:-r - 1]
    fp = ndimage.binary_fill_holes(closed)
    w2p = np.asarray(plan["world_to_pixel"], float)
    ii, jj = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny))
    cx, cy = grid.centre(ii, jj)
    u = np.floor(w2p[0, 0] * cx + w2p[0, 1] * cy + w2p[0, 2]).astype(int)
    v = np.floor(w2p[1, 0] * cx + w2p[1, 1] * cy + w2p[1, 2]).astype(int)
    ok = (u >= 0) & (u < fp.shape[1]) & (v >= 0) & (v < fp.shape[0])
    out = np.zeros(ok.shape, bool)
    out[ok] = fp[v[ok], u[ok]]
    return out


SLAB_COVER_MIN = 0.5      # the plan's footprint holds at least this share of the storey's own floor slabs
OFF_SLAB_M = 1.0          # a standable cell farther than this from every floor slab in the band is off the slabs
OFF_SLAB_MAX = 0.05       # the plan's footprint holds at most this share of its standable cells off the slabs


def slab_masks(product, storey: str, band, grid) -> Tuple["np.ndarray", "np.ndarray"]:
    """(the storey's own IfcSlab elements, every IfcSlab element whose top lies in the floor's ``band``), each
    projected onto the grid as a (ny, nx) mask: an element is an owner whose stage path names ``IfcSlab`` (the
    corpus's IFC class group), the storey's when its path passes through the storey's prim."""
    import numpy as np
    from PIL import Image, ImageDraw
    isslab = np.array(["/IfcSlab/" in o["path"] for o in product.owners], bool)
    mine = np.array([f"/{storey}/" in o["path"] for o in product.owners], bool)
    top = np.full(len(product.owners), -np.inf)
    if len(product.triangles):
        np.maximum.at(top, product.owner, product.triangles[:, :, 2].max(axis=1))
    inband = (top >= band[0]) & (top <= band[1])

    def raster(sel):
        im = Image.new("1", (grid.nx, grid.ny), 0)
        d = ImageDraw.Draw(im)
        for t in product.triangles[sel[product.owner]]:
            d.polygon([((x - grid.x0) / grid.cell_m, (y - grid.y0) / grid.cell_m) for x, y, _ in t], fill=1, outline=1)
        return np.asarray(im, bool)
    return raster(isslab & mine), raster(isslab & inband)


def choose_footprint(drawn, storey_slabs, band_slabs, standable, cell_m: float) -> Tuple["np.ndarray", dict]:
    """The building's footprint (``gstar``'s step 1) and its record: the plan's drawn footprint (``plan_footprint``)
    when it agrees with the stage's floor slabs, else the slabs in the floor's band, closed by a disc of
    ``FOOTPRINT_CLOSE_M`` and their holes filled. Agreeing: it holds at least ``SLAB_COVER_MIN`` of the storey's own
    slabs (a drawing whose outline does not close, or whose lines are too light to be ink, holds next to none), and at
    most ``OFF_SLAB_MAX`` of the standable cells in it lie more than ``OFF_SLAB_M`` from every slab in the band (a line
    round the yard, a dimension box or a site boundary brings the ground at grade in). A stage with no slab leaves the
    plan's footprint unchecked. ``standable``: (ny, nx) cells with a standable node in the floor's band."""
    import numpy as np
    from scipy import ndimage
    cell2 = cell_m * cell_m
    rec = {"plan_m2": round(float(drawn.sum()) * cell2, 3), "storey_slab_m2": round(float(storey_slabs.sum()) * cell2, 3),
           "band_slab_m2": round(float(band_slabs.sum()) * cell2, 3)}
    problems = []
    if storey_slabs.any():
        cover = float((storey_slabs & drawn).sum()) / float(storey_slabs.sum())
        rec["storey_slab_held"] = round(cover, 4)
        if cover < SLAB_COVER_MIN:
            problems.append(f"it holds {cover:.3f} of the storey's floor slabs (under {SLAB_COVER_MIN})")
    if band_slabs.any():
        near = ndimage.distance_transform_edt(~band_slabs) * cell_m <= OFF_SLAB_M
        held = standable & drawn
        off = float((held & ~near).sum()) / max(1.0, float(held.sum()))
        rec["standable_off_slabs"] = round(off, 4)
        if off > OFF_SLAB_MAX:
            problems.append(f"{off:.3f} of the standable floor in it lies over {OFF_SLAB_M} m from every floor slab "
                            f"(over {OFF_SLAB_MAX})")
    if not problems or not band_slabs.any():
        rec.update(rule="the plan's drawn footprint", problems=problems)
        return drawn, rec
    r = int(round(FOOTPRINT_CLOSE_M / cell_m))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    closed = ndimage.binary_closing(np.pad(band_slabs, r + 1), structure=(xx * xx + yy * yy) <= r * r)[r + 1:-r - 1,
                                                                                                          r + 1:-r - 1]
    fp = ndimage.binary_fill_holes(closed)
    rec.update(rule="the floor slabs in the band (the plan's footprint disagrees with them)", problems=problems)
    return fp, rec


def room_masks(places: List[dict], grid) -> List["np.ndarray"]:
    """Each place's outline as a (ny, nx) mask of the grid's cell centres."""
    import numpy as np
    import shapely
    out = []
    for p in places:
        poly = place_polygon(p)
        x0, y0, x1, y1 = poly.bounds
        i0, j0 = max(0, int((x0 - grid.x0) / grid.cell_m) - 1), max(0, int((y0 - grid.y0) / grid.cell_m) - 1)
        i1, j1 = min(grid.nx, int((x1 - grid.x0) / grid.cell_m) + 2), min(grid.ny, int((y1 - grid.y0) / grid.cell_m) + 2)
        m = np.zeros((grid.ny, grid.nx), bool)
        if i1 > i0 and j1 > j0:
            ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
            cx, cy = grid.centre(ii, jj)
            m[j0:j1, i0:i1] = shapely.contains_xy(poly, cx, cy)
        out.append(m)
    return out


def place_levels(rooms, floor, level) -> List[Optional[float]]:
    """Each place's own floor height: the median standing height of the floor's nodes inside its outline (None: none
    there)."""
    import numpy as np
    out = []
    for m in rooms:
        with np.errstate(invalid="ignore"):
            lv = level[floor & m[None]]
        out.append(round(float(np.median(lv)), 4) if len(lv) else None)
    return out


def field(product):
    from mapnav_eval.stage_truth import walkable_field
    return walkable_field(product, reference_carrier())


# ----- places -------------------------------------------------------------------------------------------------------
def stage_spaces(stage, storey: str, area: str) -> dict:
    """The storey's ``IfcSpace`` elements in a stage (a path or an open ``Usd.Stage``) as places, in the plan places'
    form: an element is the nearest prim holding a class label (``stage_truth.census``) that names IfcSpace and lies
    under the storey's prim (a path segment equal to the plan's storey key); its outline the union of its meshes'
    triangles projected on the floor (world frame), its largest part where they fall apart (a place has one outline, as
    a plan room has; the other parts are counted, ``parts``, ``parts_left_out_m2``), its id its ``ifc:globalId`` (else
    its path), its name its ``ifc:name``. Read only; pxr, the framework's own. The document's ``rule`` is
    ``STAGE_PLACES_RULE``, a constant: the pinned bytes, whatever this docstring says."""
    from pxr import Usd, UsdGeom
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from mapnav_eval.stage_truth.census import element_of
    import numpy as np
    bim = _areas()
    st = Usd.Stage.Open(str(stage), Usd.Stage.LoadAll) if not hasattr(stage, "Traverse") else stage
    cache: dict = {}
    tris: Dict[str, list] = {}
    elems: Dict[str, object] = {}
    for prim in Usd.PrimRange.Stage(st, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if not prim.IsA(UsdGeom.Mesh) or storey not in str(prim.GetPath()).split("/"):
            continue
        path, labels, _ = element_of(prim, cache)
        if path is None or SPACE_CLASS not in {x.lower() for x in labels}:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        idx = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        if not len(pts):
            continue
        m = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        w = np.c_[pts, np.ones(len(pts))] @ m
        k = 0
        for c in counts:
            face = idx[k:k + c]
            k += c
            for a in range(1, c - 1):
                tri = Polygon([tuple(w[face[0], :2]), tuple(w[face[a], :2]), tuple(w[face[a + 1], :2])])
                if tri.area > 1e-9:
                    tris.setdefault(path, []).append(tri)
        elems[path] = st.GetPrimAtPath(path)
    places = []
    for path in sorted(tris):
        shape = unary_union(tris[path]).buffer(0)
        polys = sorted(getattr(shape, "geoms", [shape]), key=lambda g: (-g.area, g.bounds))
        if not polys or polys[0].is_empty:
            continue
        poly = polys[0]
        rings = [[[round(x, 4), round(y, 4)] for x, y in poly.exterior.coords]]
        rings += [[[round(x, 4), round(y, 4)] for x, y in r.coords] for r in poly.interiors]
        prim = elems[path]
        gid = prim.GetAttribute("ifc:globalId")
        name = prim.GetAttribute("ifc:name")
        area_m2 = bim.ring_area(rings[0]) - math.fsum(bim.ring_area(r) for r in rings[1:])   # exact: gstar.left_out_m2
        pt = bim.inner_point(rings)
        if pt is None:
            continue
        places.append({"id": str(gid.Get()) if gid and gid.Get() else path,
                       "plan_name": str(name.Get()) if name and name.Get() else None,
                       "footprint_rings": rings, "area_m2": round(area_m2, 4),
                       "inner_point": [round(pt[0], 4), round(pt[1], 4)], "stage_path": path,
                       "parts": len(polys), "parts_left_out_m2": round(math.fsum(g.area for g in polys[1:]), 4)})
    return {"schema_version": STAGE_PLACES_SCHEMA, "area": area, "storey": storey, "named_on_map": False,
            "rule": STAGE_PLACES_RULE,
            "places": sorted(places, key=lambda p: p["id"])}


UNITS_PLACES_SOURCE = "the pinned places file's units (truth/unit_places.json)"


def places_of(area: str, manifest: dict, folder: Path, plan: dict, machine) -> Tuple[List[dict], str, Optional[bytes]]:
    """(places, their source, the stage places file's bytes or None): the plan's rooms; else the goals of the pinned
    places file (its places of kind ``unit``; ``bim_units.stored_units`` checks both files against ``places.units``
    and derives the places again from the stored source); else the stage's IfcSpace elements of the storey (module
    docstring). On a units floor the stage's IfcSpace elements are read too and their file returned (pinned, with
    their count, as not this floor's places)."""
    bim = _areas()
    rooms = json.loads(bim.checked(folder, bim.PLACES, manifest).read_text())["places"]
    if rooms:
        return rooms, "the plan's rooms (truth/places.json)", None
    doc = None
    if bim.unit_pins(manifest):
        from . import bim_units
        doc = bim_units.stored_units(manifest, folder)
    spaces = stage_spaces(stage_path(area, manifest, machine), plan["storey"], area)
    raw = bim.json_bytes(spaces)
    if doc is not None:
        return [p for p in doc["places"] if p["kind"] == "unit"], UNITS_PLACES_SOURCE, raw
    return spaces["places"], ("the W0 stage's IfcSpace elements (truth/stage_places.json)" if spaces["places"] else
                              "none: the plan names no rooms and the W0 stage holds no IfcSpace element of the storey"), raw


# ----- a places file's places and its start rule (fw-31) ------------------------------------------------------------
# What the drawn bytes depend on of a floor's places file, and only that (MAINTAINING 5.38): the places derived from an
# accepted file (``unit_places``) and the start rule it declares (``start_rule_of``). Reading the file, its layouts,
# the producer's flags, the thresholds and the command live in ``bim_units``, outside DRAW_CODE, so an edit there moves
# no floor's draw_code_sha256; an edit here moves every floor's.
UNIT_PLACES_SCHEMA = "mapnav.bim_unit_places/1"
PLACE_KINDS = ("unit", "common")       # unit: a goal; common: shared floor (a corridor), never a goal
# A places file declares where a start may lie. "Covered" is the place's area, its outline less its holes, its edges
# (the outline's and the holes') included: a point strictly inside a hole is not covered.
START_RULES = {
    "in_common": ("a start is a G* node covered by a common place of the floor's places file and by no unit (a "
                  "place's area: the outline less its holes, edges included; a node a unit covers is never a start): "
                  "the owner's 'start in the corridor', fw-31"),
    "outside_places": ("a start is a G* node covered by no place of the floor's places file (a place's area: the "
                       "outline less its holes, edges included; a node a unit covers is never a start)"),
}
# The unit places document's ``rule`` (``unit_places``): stored in truth/unit_places.json, whose sha256 a manifest's
# places.units pins. A constant written in full, never taken from a docstring (MAINTAINING 10.8).
UNIT_PLACES_RULE = ("one place per place of the accepted places file (mapnav.bim_units_source/1), with its kind (unit: "
                    "a goal; common: shared floor, never a goal): id and name as the file gives them, the outline its "
                    "outer ring and then its holes, each point rounded to 4 decimals, the area the outer ring's less "
                    "the holes' (exactly rounded sums), an inner point by plain arithmetic (bim_areas.inner_point); "
                    "sorted by id; the file's floor heights are not copied (a place's floor height is the one the "
                    "walkable field measures); the start rule as the file declares it")


def exact_ring_area(ring) -> float:
    """The unsigned shoelace area of a ring, its sum exactly rounded (``math.fsum``, MAINTAINING 10.8)."""
    pts = [(float(p[0]), float(p[1])) for p in ring]
    return abs(math.fsum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2.0


def unit_places(src: dict, area: str, source_sha256: str) -> dict:
    """The places of an accepted places file (``bim_units.units_source``'s form: its places with id, name, kind, outline
    and holes, and its declared ``starts``) in the plan places' form (``UNIT_PLACES_RULE``). Derivation only: what is
    wrong with the file is refused by ``bim_units.check_places`` on what this gives (an inner point None where the
    outline has no inside, which that check refuses)."""
    bim = _areas()
    places = []
    for u in src["places"]:
        rings = [[[round(x, 4), round(y, 4)] for x, y in r] for r in [u["outline"], *u["holes"]]]
        area_m2 = exact_ring_area(rings[0]) - math.fsum(exact_ring_area(r) for r in rings[1:])
        pt = bim.inner_point(rings)
        places.append({"id": u["id"], "plan_name": u["name"], "footprint_rings": rings, "area_m2": round(area_m2, 4),
                       "inner_point": None if pt is None else [round(pt[0], 4), round(pt[1], 4)], "kind": u["kind"]})
    return {"schema_version": UNIT_PLACES_SCHEMA, "area": area, "level": bim.LEVEL, "storey": src["storey"],
            "named_on_map": False, "rule": UNIT_PLACES_RULE, "source_sha256": source_sha256,
            "starts": src["starts"], "start_rule": START_RULES[src["starts"]],
            "places": sorted(places, key=lambda p: p["id"])}


def start_rule_of(doc: dict):
    """The draw's start rule of a places file's document (``unit_places``; ``episode_draw.AreaData.no_start``): (its
    words, (x, y) -> why no start may lie there, or None where one may). One precedence for both: a node a unit
    covers is never a start ("inside a unit"), also on an edge a unit shares with a common place or where they
    overlap. ``in_common``: else "covered by no place" outside every common place; ``outside_places``: else "inside a
    common place"."""
    from shapely.geometry import Point
    by_kind = {k: [place_polygon(p) for p in doc["places"] if p["kind"] == k] for k in PLACE_KINDS}
    starts = doc["starts"]

    def no_start(x, y):
        pt = Point(float(x), float(y))
        common = any(poly.covers(pt) for poly in by_kind["common"])
        unit = any(poly.covers(pt) for poly in by_kind["unit"])
        if starts == "in_common":
            return "inside a unit" if unit else (None if common else "covered by no place")
        return "inside a unit" if unit else ("inside a common place" if common else None)
    return START_RULES[starts], no_start


# ----- goals and L* -------------------------------------------------------------------------------------------------
def place_polygon(place: dict):
    from shapely.geometry import Polygon
    rings = [r for r in place["footprint_rings"] if len(r) >= 4]
    poly = Polygon(rings[0], rings[1:])
    return poly if poly.is_valid else poly.buffer(0)


def inside_nodes(place: dict, gstar: dict, within_m: float = 0.0, level_m: Optional[float] = None,
                 step_m: float = 0.0) -> List[str]:
    """The G* nodes within ``within_m`` of the place's outline (0: inside it, its edge included), in G*'s order; given
    the place's own floor height ``level_m``, only the nodes standing within ``step_m`` of it (a place is on its own
    level: a node a storey or a split level away is not in its zone)."""
    from shapely.geometry import Point
    poly = place_polygon(place)
    z = gstar.get("node_levels") or {}
    return [n["id"] for n in gstar["nodes"] if poly.distance(Point(n["x"], n["y"])) <= within_m + 1e-9
            and (level_m is None or abs(float(z[n["id"]]) - level_m) <= step_m + 1e-9)]


def headline_m() -> float:
    from mapnav_eval.score import ZONE_SCALES
    return float(ZONE_SCALES[_areas().SCORING["success_zones"]]["headline_m"])


def front_node(place: dict, gstar: dict, level_m: Optional[float] = None, step_m: float = 0.0) -> Optional[str]:
    """The place's front node (module docstring): of the G* nodes inside its outline on its own level, the one nearest
    its inner point; None when G* has none there (never a node behind a wall, or on another level)."""
    ix, iy = place["inner_point"]
    pos = {n["id"]: (k, n["x"], n["y"]) for k, n in enumerate(gstar["nodes"])}
    inside = [((math.hypot(pos[n][1] - ix, pos[n][2] - iy), pos[n][0]), n)
              for n in inside_nodes(place, gstar, 0.0, level_m, step_m)]
    return min(inside)[1] if inside else None


def zone_nodes(place: dict, gstar: dict, level_m: float, zones, radius: float) -> List[str]:
    """The G* nodes in a room's zone of ``radius`` by walking (``zones``: ``room_zones.FieldZones``; each node met at
    its own height), in G*'s order."""
    zone = zones.of(place["id"], place["footprint_rings"], level_m)
    z = gstar.get("node_levels") or {}
    return [n["id"] for n in gstar["nodes"] if zone.distance(n["x"], n["y"], z.get(n["id"])) <= radius + 1e-9]


def destinations(places: List[dict], gstar: dict, levels: List[Optional[float]], step_m: float, zones,
                 reasons: Optional[List[Optional[str]]] = None) -> List[dict]:
    """G*'s ``destinations`` (MapLadder's form): each place, its outline as its footprint, its own floor height
    (``floor_level_m``), its front node on that level and its target nodes in its headline zone by walking
    (``zone_nodes``), and why it has no front node."""
    out = []
    for k, p in enumerate(places):
        lv = levels[k]
        f = front_node(p, gstar, lv, step_m)
        d = {"id": p["id"], "name": None, "label_id": None, "footprint": p["footprint_rings"], "front_node": f,
             "target_nodes": zone_nodes(p, gstar, lv, zones, headline_m()) if f else [],
             "plan_name": p.get("plan_name"), "named_on_map": False}
        if any(v is not None for v in levels):
            d["floor_level_m"] = lv
        if f is None:
            d["no_front_node"] = (reasons[k] if reasons and reasons[k] else
                                  "no G* node inside its outline on its own level")
        out.append(d)
    return out


def no_front_reasons(rooms, footprint, floor, gstar: dict, places: List[dict], levels, step_m: float) -> List[str]:
    """Why a place has no front node, from what the rule kept (the footprint, the floor, G*)."""
    import numpy as np
    out = []
    for m, p, lv in zip(rooms, places, levels):
        area = float(m.sum())
        if area and float((m & ~footprint).sum()) > 0.5 * area:
            out.append("it lies outside the building's footprint")
        elif lv is None:
            out.append("no node of the floor stands inside its outline (its floor is on no level of this floor)")
        elif not inside_nodes(p, gstar, 0.0, None, 0.0):
            out.append("its floor inside the outline is left out of G* (a component under "
                       "4 m2 or with no walkway)")
        else:
            out.append(f"no G* node inside its outline stands within {step_m} m of its own floor ({lv} m)")
    return out


def goals_of(gstar: dict, source: str, numbers: Optional[dict] = None,
             silent: Optional[Dict[str, dict]] = None) -> List[dict]:
    """The draw's goals (``episode_draw.Walks._goals``'s form): every destination with a front node, its name on the
    design plan none (the plan names no place on the map) and, where M0's labels are given (``numbers``), its name on
    M0 its number (None where M0 does not number it); at each silent level (``silent``: {level: its labels}, a closure
    record's M_s, ``bim_silent``) its number there."""
    bim = _areas()
    pos = {n["id"]: [n["x"], n["y"]] for n in gstar["nodes"]}
    named = None if numbers is None else {lab["target"]: lab["text"] for lab in numbers.get("labels") or []}
    quiet = {L: {lab["target"]: lab["text"] for lab in doc.get("labels") or []} for L, doc in (silent or {}).items()}
    out = []
    for d in gstar["destinations"]:
        f, ts = d["front_node"], list(d["target_nodes"])
        if f is None:
            continue
        poly = place_polygon({"footprint_rings": d["footprint"]})
        labels = {bim.LEVEL: None, **({} if named is None else {bim.NUMBERED: named.get(d["id"])}),
                  **{L: q.get(d["id"]) for L, q in quiet.items()}}
        out.append({"key": d["id"], "kind": "place", "id": d["id"], "labels": labels, "named_on_map": False,
                    "targets": ts, "fronts": ts, "geoms": [poly], "member_geoms": [poly],
                    "members": [{"id": f"{d['id']}#0", "footprint": d["footprint"], "front_nodes": ts,
                                 "front_nodes_world": {t: pos[t] for t in ts}}],
                    "level_m": d.get("floor_level_m"),
                    "source": f"{source}: a place, its outline and front node"})
    return out


class Reference:
    """``ref_length_m`` by the stage truth (module docstring): one field, one distance map per start."""

    def __init__(self, wf, gstar: dict, zones):
        self.wf, self.zones = wf, zones           # zones: ``room_zones.FieldZones`` (a room's zone by walking)
        self.z = dict(gstar.get("node_levels") or {})
        self.step_m = float(wf.body.max_step_up_m)
        self._dist: Dict[str, tuple] = {}
        self.walks: Dict[tuple, list] = {}       # (start node, goal id) -> the walk's nodes [x, y, z] (doors_on_route)

    def __call__(self, walks, start: str, goal: dict, radius: float) -> dict:
        import numpy as np
        from .episode_draw import DrawRefused
        from .gstar import simplify
        x, y = walks.pos[start]
        node = self.wf.node_at(x, y, self.z.get(start))
        if node is None:
            raise DrawRefused(f"{walks.data.area}: G* node {start} has no standable node of the field")
        if start not in self._dist:
            self._dist[start] = (node, self.wf.distances(node))
        _, dist = self._dist[start]
        with np.errstate(invalid="ignore"):            # the room's zone by walking (fw-27 (4)), the scorer's
            inside = self.zones.of_goal(goal).dist <= radius + 1e-9
        d = np.where(inside, dist, np.inf)
        best = np.unravel_index(int(np.argmin(d)), d.shape)
        if not math.isfinite(d[best]):
            raise DrawRefused(f"{walks.data.area}: the reference body cannot walk from G* node {start} into the "
                              f"headline zone of {goal['id']} (the stage truth)")
        walk = [self.wf.xyz(n) for n in self.wf.path(dist, tuple(int(v) for v in best))]
        self.walks[(start, goal["id"])] = walk
        pts = [tuple(p[:2]) for p in walk]
        return {"nodes": [], "polyline": simplify(pts, self.wf.grid.cell_m), "length_m": float(d[best]),
                "step_m": 0.0, "via": "the stage truth", "definition": REF_DEFINITION}


# ----- doors on the route (fw-27 (1)) -------------------------------------------------------------------------------
DOOR_PROBE_M = 0.5        # a door is in the body's way when its leaf spans this height over the floor the walk stands on
DOORS_RULE = ("the W0 product's doors (stage_truth.operable; the elements sharing an IFC GlobalId one door) whose "
              "footprint (the union of its triangles' floor projections) a step of the reference walk (the stage "
              "truth's, node to node, in the floor plane) meets, the door's span holding the step's standing "
              f"height + {DOOR_PROBE_M} m and its foot within a step over it; in the order the walk meets them, each "
              "with its id, the point where the walk first meets it, and its distance along the row's reference "
              "polyline (mapnav_runner.bim_episodes.doors_on_route)")


def doors_on_route(walk: List[List[float]], polyline, doors: List[dict], step_m: float) -> List[dict]:
    """The doors a reference walk crosses (``DOORS_RULE``): [{id, xy, along_m}] in the order the walk meets
    them; ``walk``: its nodes [x, y, z]; ``polyline``: the row's reference polyline, along which ``along_m`` is
    measured; ``doors``: the product's door records."""
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union
    line = LineString(polyline) if len(polyline) >= 2 else None
    polys = [(d, unary_union([Polygon(r).buffer(0) for r in d["footprint"]])) for d in doors]
    out, seen = [], set()
    for a, b in zip(walk[:-1], walk[1:]):
        seg = LineString([a[:2], b[:2]]) if a[:2] != b[:2] else Point(a[:2])
        z = float(a[2])
        hits = []
        for d, poly in polys:
            if d["id"] in seen or not (d["level_m"] <= z + step_m + 1e-9 and d["top_m"] >= z + DOOR_PROBE_M):
                continue
            if seg.intersects(poly):
                first = seg.intersection(poly)
                q = min(((Point(c).distance(Point(a[:2])), c) for c in _coords(first)), default=(0.0, a[:2]))
                hits.append((q[0], d["id"], q[1]))
        for t, did, q in sorted(hits):
            seen.add(did)
            along = (line.project(Point(q)) if line is not None else 0.0)
            out.append({"id": did, "xy": [round(float(q[0]), 4), round(float(q[1]), 4)],
                        "along_m": round(float(along), 3)})
    return out


def _coords(geom):
    if hasattr(geom, "geoms"):
        return [c for g in geom.geoms for c in _coords(g)]
    if geom.is_empty:
        return []
    if hasattr(geom, "exterior"):
        return list(geom.exterior.coords)
    return list(geom.coords)


def add_doors(rows: List[dict], reference: "Reference", doors: List[dict]) -> None:
    """Each row's ``doors_on_route`` (``doors_on_route``), from the walk its reference L* took."""
    for r in rows:
        walk = reference.walks.get((r["start"]["node"], r["goal"]["destination_id"]))
        if walk is None:
            raise _areas().AreaRefused(f"{r['episode_id']}: its reference walk is not known (doors on its route)")
        r["doors_on_route"] = doors_on_route(walk, r["reference_route"]["polyline"], doors, reference.step_m)


# ----- the draw -----------------------------------------------------------------------------------------------------
def spec_of(plan: dict, frame: dict, places: List[dict]) -> dict:
    """What the draw reads of a MapLadder area spec, for a floor: its unit, its frame's corner and side, no hub, no
    landmark drawn, and its places as the room graph's rooms (``route_bits``)."""
    f = frame["frame_carla"]
    return {"scale": {"unit_m": UNIT_M, "source": "MapLadder's indoor unit (BIM areas, pending review)"},
            "frame": {"x0": f["x0"], "y0": f["y0"], "extent_m": max(f["x1"] - f["x0"], f["y1"] - f["y0"])},
            "hub": {}, "landmarks": [], "exits": [],
            "plazas": [{"id": p["id"], "kind": "enclosed", "outline_world": p["footprint_rings"], "in_gstar": True,
                        "area_m2": p["area_m2"]} for p in places]}


def floor_data(area: str, split: str, dataset: dict, plan: dict, frame: dict, warp, valid: bool, gstar: dict,
               places: List[dict], source: str, wf, zones=None, no_start=None, numbered: Optional[dict] = None,
               requests: Optional[dict] = None, silent: Optional[Dict[str, dict]] = None,
               given: Optional[dict] = None):
    """The draw's view of one floor (``episode_draw.AreaData``, this family's fields): its levels (the design plan's,
    and M0's before it where ``numbered`` ({warp, labels, valid}, ``numbered_of``) gives them), its places as goals,
    the plan's frame, map2world's own L*, the start rule's distance by walking (``zones``, default the reference body's
    on ``wf``: ``room_zones.reference_zones``), the start rule a places file declares (``no_start``:
    ``start_rule_of``; None, every other floor: any G* node), and the floor's request file (``requests``, its
    sentences in the rows once approved, O27; None: none); ``silent`` ({level: {warp, labels, valid}}, ``silent_of``):
    the silent levels of the floor's closure record, and ``given``: the trips a record of the floor adds
    (``added_trips``: its closure trips, drawn after the floor's own slots at its levels and their doorway's silent
    level, or its added trips, at its levels)."""
    from . import episode_draw, room_zones
    bim = _areas()
    zones = zones if zones is not None else room_zones.reference_zones(wf)
    f = frame["frame_carla"]
    m0 = {} if numbered is None else {bim.NUMBERED: numbered}
    quiet = dict(silent or {})
    return episode_draw.AreaData(
        area=area, split=split, scale=bim.SCORING["success_zones"], dataset_area=area, dataset=dict(dataset),
        spec=spec_of(plan, frame, places), gstar=gstar, rstar={},
        warps={**{L: v["warp"] for L, v in m0.items()}, bim.LEVEL: warp, **{L: v["warp"] for L, v in quiet.items()}},
        labels={**{L: v["labels"] for L, v in m0.items()}, bim.LEVEL: {}, **{L: v["labels"] for L, v in quiet.items()}},
        valid={**{L: bool(v["valid"]) for L, v in m0.items()}, bim.LEVEL: bool(valid),
               **{L: bool(v["valid"]) for L, v in quiet.items()}}, requests=requests,
        levels=(*m0, bim.LEVEL), goals=goals_of(gstar, source, None if numbered is None else numbered["labels"],
                                                {L: v["labels"] for L, v in quiet.items()}),
        box=(f["x0"], f["x1"], f["y0"], f["y1"]), reference=Reference(wf, gstar, zones), distance=zones.distance,
        no_start=no_start, given=given)


def numbered_of(area: str, manifest: dict, folder: Path) -> Optional[dict]:
    """M0's level as the draw reads it ({warp, labels, valid}) where the manifest pins the numbered plan, its files
    checked and never stale (``bim_numbered.level_files``); None where it pins none."""
    from . import truth
    from .bim_numbered import level_files
    bim = _areas()
    block = (manifest.get("levels") or {}).get(bim.NUMBERED)
    if block is None:
        return None
    files = level_files(area, manifest, folder)
    return {"warp": truth.load_warp(files["warp"]), "labels": json.loads(Path(files["labels"]).read_text()),
            "valid": block.get("valid")}


def silent_of(area: str, manifest: dict, folder: Path) -> Optional[Dict[str, dict]]:
    """The silent levels of the floor's closure record as the draw reads them ({level: {warp, labels, valid}}), each
    file checked against its pin (``bim_silent.level_files``); None where the manifest pins none."""
    from . import truth
    from .bim_closures import silent_levels
    from .bim_silent import level_files
    levels = silent_levels(manifest)
    if not levels:
        return None
    out = {}
    for level in levels:
        files = level_files(area, manifest, folder, level)
        out[level] = {"warp": truth.load_warp(files["warp"]), "labels": json.loads(Path(files["labels"]).read_text()),
                      "valid": manifest["levels"][level].get("valid")}
    return out


def closure_trips(area: str, manifest: dict) -> Optional[dict]:
    """The floor's closure trips as the draw's given trips (``bim_closures.given_trips``), None where it has none; a
    record whose silent levels the manifest does not pin is refused."""
    from .bim_closures import ClosuresRefused, given_trips, silent_levels
    try:
        given = given_trips(area)
    except ClosuresRefused as exc:
        raise _areas().AreaRefused(str(exc)) from None
    if given is not None:
        missing = sorted({L for t in given["trips"] for L in t["levels"]} - set(silent_levels(manifest)))
        if missing:
            raise _areas().AreaRefused(f"area {area}: its closure record names silent levels the manifest does not pin: "
                                       f"{missing} (./mapnav area closures {area} --from FILE --pin)")
    return given


def added_trips(area: str, manifest: dict) -> Optional[dict]:
    """The trips a record of the floor gives the draw beyond its own slots (``episode_draw.GIVEN_SCHEMA``): its
    closure trips (``closure_trips``) or its added trips (``bim_trips.given_trips``: the world ladder's long trips),
    None where it has neither; a floor with both records is refused (one record gives a floor's added trips)."""
    from .bim_trips import TripsRefused, given_trips
    closures = closure_trips(area, manifest)
    try:
        trips = given_trips(area)
    except TripsRefused as exc:
        raise _areas().AreaRefused(str(exc)) from None
    if closures is not None and trips is not None:
        raise _areas().AreaRefused(f"area {area} has a closure record and a trips record: a floor's added trips come "
                                   "from one record")
    return closures if closures is not None else trips


def area_data(area: str, manifest: dict, folder: Path, gstar: dict, places: List[dict], source: str, wf, zones=None,
              no_start=None, requests: Optional[dict] = None):
    """``floor_data`` of a prepared area, every file it reads checked against the manifest (M0's where it pins it,
    ``numbered_of``); ``requests``: the floor's request file (checked by the draw)."""
    from . import truth
    from mapnav_eval.score import SuccessZonesError, success_zones
    bim = _areas()
    try:
        scale = success_zones(f"area_{area}")["scale"]
    except SuccessZonesError as exc:
        raise bim.AreaRefused(str(exc)) from None
    if scale != bim.SCORING["success_zones"]:
        raise bim.AreaRefused(f"area {area}'s success zones are {scale}, not a floor's {bim.SCORING['success_zones']}")
    plan = json.loads(bim.checked(folder, bim.PLAN, manifest).read_text())
    frame = json.loads(bim.checked(folder, bim.AREA_FRAME, manifest).read_text())
    return floor_data(area, manifest["split"], {"name": manifest["corpus"]["name"],
                                                "version": manifest["corpus"]["revision"]},
                      plan, frame, truth.load_warp(bim.checked(folder, bim.WARP, manifest)),
                      manifest["levels"][bim.LEVEL].get("valid"), gstar, places, source, wf, zones, no_start,
                      numbered_of(area, manifest, folder), requests, silent_of(area, manifest, folder),
                      added_trips(area, manifest))


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def draw(area: str, *, machine=None, pin: bool = False, requests: Optional[Path] = None, log=print) -> dict:
    """G* and the episodes of a BIM area (module docstring) into its store; ``pin``: the manifest pins neither yet, and
    this draw pins both (and the stage places file, where the plan names no rooms) with their keys; ``pin`` with
    ``requests`` (a request file, ``bim_requests``): the manifest pins both, and this draw pins its episodes again with
    that file over them (``repin_problems``); ``requests`` without ``pin``: the request file the manifest pins, placed
    in this store. Without ``pin`` every file must give its pinned bytes (``redraw_problems``), and then the pin's keys
    are brought up to date where they moved (``record_draw``). Nothing is written before every check has passed.
    Returns what the command prints."""
    from . import bim_requests, episode_draw, gstar as GS, room_zones
    from .areas import _write, goal_ids
    bim = _areas()
    machine = machine if machine is not None else bim._machine()
    manifest = bim.read_manifest(area)
    folder = bim.root(area, machine, manifest)
    if not (folder / bim.RECORD).is_file():
        raise bim.AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
    repin = pin and requests is not None
    if pin and not repin and manifest["gstar"] is not None:
        raise bim.AreaRefused(f"the manifest of {area} pins its G* already: re-pin on purpose by setting gstar and "
                              "episodes to null and drawing with --pin (its episodes again with a request file: "
                              "--pin --requests FILE)")
    if repin and not (manifest["episodes"] or {}).get("rows"):
        raise bim.AreaRefused(f"the manifest of {area} pins no episodes to pin a request file over: draw them with "
                              "--pin first (a request file is made for the pinned goals)")
    if not pin and manifest["gstar"] is None:
        raise bim.AreaRefused(f"the manifest of {area} pins no G* yet: ./mapnav area draw {area} --pin")
    raw_requests, requests_doc = None, None
    if requests is not None:
        raw_requests, requests_doc = bim_requests.read_file(Path(requests), manifest, pin=pin)
    elif manifest.get("requests"):
        requests_doc = bim_requests.stored(area, manifest, folder)
    if requests_doc is not None and (manifest.get("levels") or {}).get(bim.NUMBERED) is None:
        raise bim.AreaRefused(f"a request file names its goals by their numbers on M0, and the manifest of {area} pins "
                              f"no numbered plan (./mapnav area number {area} --pin)")
    plan = json.loads(bim.checked(folder, bim.PLAN, manifest).read_text())
    places, source, raw_places = places_of(area, manifest, folder, plan, machine)
    fl = floor_of(area, manifest, folder, plan, places, machine, log=log)
    product, wf, footprint, fp_record, rooms = fl["product"], fl["wf"], fl["footprint"], fl["fp_record"], fl["rooms"]
    g, got, levels = fl["gstar"], fl["got"], fl["levels"]
    no_start = None
    if source == UNITS_PLACES_SOURCE:              # the places file's declared start rule, its starts counted first
        from . import bim_units
        no_start = start_rule_of(bim_units.stored_units(manifest, folder))
        short = bim_units.starts_problem(g, no_start)
        if short:
            raise bim.AreaRefused(f"area {area}: {short}")
    step = float(wf.body.max_step_up_m)
    zones = room_zones.reference_zones(wf)
    g["destinations"] = destinations(places, g, levels, step, zones,
                                     no_front_reasons(rooms, footprint, got["floor"], g, places, levels, step))
    g["provenance"]["footprint"] = fp_record
    g["provenance"]["reference_body"] = REFERENCE_BODY
    g["provenance"]["places_source"] = source
    raw_g = bim.json_bytes(g)
    rows, record, refused, cells = [], None, None, None
    data = area_data(area, manifest, folder, g, places, source, wf, zones, no_start, requests_doc)
    try:
        rows, record = episode_draw.draw(data)
        add_doors(rows, data.reference, product.doors)
        record["doors_on_route"] = {"rule": DOORS_RULE, "doors": len(product.doors),
                                    "episodes_with_doors": sum(bool(r["doors_on_route"]) for r in rows)}
    except episode_draw.DrawRefused as exc:
        refused = str(exc)
        try:
            walks = episode_draw.Walks(data)
            cells = {f"{lc}/{sc}": 0 for lc, sc in episode_draw.CELLS}
            for c in walks.candidates():
                cells[f"{c['length_class']}/{c['start_class']}"] += 1
            if no_start is not None:               # a places file's floor names what its start rule left out
                left = {why: n for why, n in sorted(collections.Counter(
                    no_start[1](*xy) for xy in walks.pos.values()).items(), key=lambda t: str(t[0])) if why}
                refused += (f" (the places file's start rule: {no_start[0]}; G* nodes it leaves out as starts, by "
                            f"reason: {left})")
        except episode_draw.DrawRefused:
            cells = None
    raw_rows = episode_draw.rows_bytes(rows) if rows else None
    if requests_doc is not None:
        problems = bim_requests.problems(requests_doc, area, data.labels[bim.NUMBERED], goal_ids(rows),
                                         bim_requests.noun_of(manifest),     # every goal's sentence checked; a closure
                                         # trip's goal may lack one (its rows stay pending, area_requests.request_of)
                                         required=goal_ids([r for r in rows if not r.get("closure")]))
        if problems:
            raise bim.AreaRefused(f"the request file of {area}: " + "; ".join(problems))
    if repin:
        problems = (redraw_problems(manifest, product, wf, raw_g, raw_places, raw_rows, episodes=False)
                    + repin_problems(manifest, folder, rows))
        if problems:
            raise bim.AreaRefused(f"area {area}: " + "; ".join(problems) + " (a request file is pinned over the "
                                  "pinned trips only: G* and every trip as pinned)")
    elif not pin:
        problems = redraw_problems(manifest, product, wf, raw_g, raw_places, raw_rows)
        if problems:
            raise bim.AreaRefused(f"area {area}: " + "; ".join(problems) + " (the generator, the stage truth or the "
                                  "area's files changed: re-pin on purpose by setting gstar and episodes to null and "
                                  "drawing with --pin)")
    _write(folder, GSTAR, raw_g, manifest["split"])
    if raw_places is not None:
        _write(folder, STAGE_PLACES, raw_places, manifest["split"])
    if raw_rows is not None:
        _write(folder, episodes_rel(manifest["split"]), raw_rows, manifest["split"])
        _write(folder, draw_rel(manifest["split"]), bim.json_bytes(record), manifest["split"])
    if raw_requests is not None:
        _write(folder, bim_requests.FILE, raw_requests, manifest["split"])
    summ = GS.summary(g)
    goals = [d for d in g["destinations"] if d["front_node"] is not None]
    if pin:
        blocks = pin_blocks(manifest, product, wf, g, raw_g, raw_places, raw_rows, rows, places, source, fp_record,
                            refused, cells)
        if repin:                                   # G* stays as pinned; the episodes and the request file anew
            manifest["episodes"] = blocks[1]
            manifest["requests"] = {"sha256": _sha(raw_requests),
                                    "approved": (requests_doc.get("approved") or {}).get("decision")}
        else:
            manifest["gstar"], manifest["episodes"] = blocks
        bim.write_manifest(area, manifest)
    keys = record_draw(area, manifest, folder, pin=pin, requests=repin, log=log)
    return {"area": area, "gstar": summ, "places": len(places), "places_source": source, "goals": len(goals),
            "episodes": len(rows), "levels": list(data.levels), "refused": refused, "candidates_by_cell": cells,
            "requests": None if requests_doc is None else {
                "sentences": requests_doc.get("sentences"),
                "approved": (requests_doc.get("approved") or {}).get("decision")},
            "summary": episode_draw.summary(rows) if rows else [], "pin_keys": keys}


def floor_of(area: str, manifest: dict, folder: Path, plan: dict, places: List[dict], machine, log=print) -> dict:
    """The floor as the draw reads it, with ``places`` as its places: the W0 stage's geometry in the floor's box
    (``geometry``), the reference body's walkable field, G*'s band, the standable cells in it, the building's
    footprint and its record (``choose_footprint``: the standable area and the places left outside it), each place's
    mask (``room_masks``), G* and the floor's nodes (``gstar.derive``) and each place's own floor height
    (``place_levels``). The draw and the places file's check (``bim_units.place_units``) read one floor."""
    import numpy as np
    from . import gstar as GS
    bim = _areas()
    product = geometry(area, manifest, folder, plan, machine, log=log)
    wf = field(product)
    e, cut = float(plan["elevation_m"]), float(plan["cut_plane_z_m"])
    try:
        band = GS.band(wf, e, cut)
    except GS.GstarError as exc:
        raise bim.AreaRefused(f"area {area}'s G*: {exc}") from None
    with np.errstate(invalid="ignore"):
        standable = (wf.standable & (wf.level >= band[0]) & (wf.level <= band[1])).any(axis=0)
    footprint, fp_record = choose_footprint(plan_footprint(bim.checked(folder, bim.MAP, manifest), plan, wf.grid),
                                            *slab_masks(product, plan["storey"], band, wf.grid), standable,
                                            wf.grid.cell_m)
    rooms = room_masks(places, wf.grid)
    cell2 = wf.grid.cell_m ** 2
    fp_record["standable_outside_m2"] = round(float((standable & ~footprint).sum()) * cell2, 3)
    fp_record["places_outside"] = [p.get("plan_name") or p["id"] for p, m in zip(places, rooms)
                                   if m.any() and float((m & ~footprint).sum()) > 0.5 * float(m.sum())]
    got = {}
    try:
        g = GS.derive(wf, e, cut, footprint, rooms, out=got)
    except GS.GstarError as exc:
        raise bim.AreaRefused(f"area {area}'s G*: {exc}") from None
    return {"product": product, "wf": wf, "band": band, "standable": standable, "footprint": footprint,
            "fp_record": fp_record, "rooms": rooms, "gstar": g, "got": got,
            "levels": place_levels(rooms, got["floor"], wf.level)}


def redraw_problems(manifest: dict, product, wf, raw_g: bytes, raw_places: Optional[bytes],
                    raw_rows: Optional[bytes], *, episodes: bool = True) -> List[str]:
    """What a draw again (no ``--pin``) gives that is not as pinned: the W0 geometry's digest, the stage truth's code,
    G*, the stage places and (``episodes``) the episodes, each against its pin (empty: every drawn file is its pin's
    bytes)."""
    problems = []
    at_pin = manifest["gstar"].get("geometry_at_pin") or {}
    if product.identity()["content_sha256"] != at_pin.get("content_sha256"):
        problems.append(f"the W0 geometry's digest {product.identity()['content_sha256']} is not the one at pin "
                        f"{at_pin.get('content_sha256')}")
    if wf.provenance["truth_code_sha256"] != manifest["gstar"].get("truth_code_sha256"):
        problems.append(f"the stage truth's code sha256 {wf.provenance['truth_code_sha256']} is not the one at pin "
                        f"{manifest['gstar'].get('truth_code_sha256')}")
    if _sha(raw_g) != manifest["gstar"]["sha256"]:
        problems.append(f"G* derives to sha256 {_sha(raw_g)}, the manifest pins {manifest['gstar']['sha256']}")
    sp = manifest["gstar"].get("stage_places")
    if (sp or {}).get("sha256") != (None if raw_places is None else _sha(raw_places)):
        problems.append("the stage places are not the pinned ones")
    ep = manifest["episodes"] or {}
    if episodes and ep.get("sha256") != (None if raw_rows is None else _sha(raw_rows)):
        problems.append(f"the draw gives episodes of sha256 {None if raw_rows is None else _sha(raw_rows)}, the "
                        f"manifest pins {ep.get('sha256')}")
    return problems


def repin_problems(manifest: dict, folder: Path, rows: List[dict]) -> List[str]:
    """What a re-pin of the episodes with a request file changes beyond what it may (empty: nothing): every trip must
    measure as pinned (``bim_rungs.rows_measuring_sha256``, the rung verdicts' measuring key: the manifest's, else the
    pinned rows' in this store), and each row of a level the pinned episodes have must be its pinned row but for its
    request sentence and its goal's names on the maps (``goal.labels``: M0's number added beside the plan's none). A
    closure trip's rows (``bim_closures``: the floor's closure record, drawn after its own trips) and an added trip's
    (``bim_trips``: the floor's trips record) are no pinned trip's: the re-pin adds or keeps them, and the floor's own
    rows are compared alone."""
    from mapnav_eval.jsonl import jsonl_lines
    from . import bim_rungs
    from .areas import but_requests
    path = folder / episodes_rel(manifest["split"])
    raw = path.read_bytes() if path.is_file() else b""
    if _sha(raw) != manifest["episodes"]["sha256"]:
        return [f"{path} is not the pinned episodes file: draw again first (./mapnav area draw {manifest['area']})"]
    pinned = [json.loads(line) for line in jsonl_lines(raw.decode()) if line.strip()]
    want = manifest["episodes"].get("measuring_sha256") or bim_rungs.rows_measuring_sha256(pinned)
    out = []
    got = bim_rungs.rows_measuring_sha256(rows)
    if got != want:
        out.append(f"the trips measure {got}, the pinned episodes {want} (their starts, goals or goal zones moved)")

    def bare(rs):
        rs = but_requests(rs)
        for r in rs:
            r["goal"] = {**r["goal"], "labels": None}
        return rs
    levels = {r["map_level"] for r in pinned}
    own = (lambda rs: [r for r in rs if not r.get("closure") and not r.get("trips")])   # the floor's own trips
    if bare([r for r in own(rows) if r["map_level"] in levels]) != bare(own(pinned)):
        out.append(f"the rows of the pinned levels {sorted(levels)} change beyond their request sentences and their "
                   "goals' names on the maps")
    return out


def pin_blocks(manifest: dict, product, wf, g: dict, raw_g: bytes, raw_places: Optional[bytes],
               raw_rows: Optional[bytes], rows: List[dict], places: List[dict], source: str, fp_record: dict,
               refused: Optional[str], cells) -> Tuple[dict, dict]:
    """The manifest's ``gstar`` and ``episodes`` blocks of a draw with ``--pin`` (its keys are added by
    ``record_draw``)."""
    from . import episode_draw, gstar as GS
    goals = [d for d in g["destinations"] if d["front_node"] is not None]
    gstar = {
        "file": GSTAR, "sha256": _sha(raw_g), "bytes": len(raw_g), "generator": GS.GENERATOR, "rule": GS.RULE,
        "reference_body": REFERENCE_BODY, "body_sha256": wf.provenance["body_sha256"],
        "floor_box": {"region_xy": list(product.region), "band_z": list(product.band),
                      "rule": f"the plan picture's extent; the storey's elevation - {BAND_BELOW_M} m to + "
                              f"{BAND_ABOVE_M} m"},
        "geometry_at_pin": {k: product.identity()[k] for k in ("content_sha256", "triangles", "stage_sha256",
                                                               "extractor_sha256", "pxr_version")},
        "truth_code_sha256": wf.provenance["truth_code_sha256"],
        "summary": GS.summary(g), "places_source": source, "goals": len(goals), "footprint": fp_record,
        "no_front_node": {d.get("plan_name") or d["id"]: d["no_front_node"] for d in g["destinations"]
                          if d["front_node"] is None},
        "stage_places": None if raw_places is None else stage_places_block(raw_places, source)}
    from .bim_rungs import rows_measuring_sha256
    episodes = (
        {"file": episodes_rel(manifest["split"]), "sha256": _sha(raw_rows), "rows": len(rows),
         "levels": sorted({r["map_level"] for r in rows}), "measuring_sha256": rows_measuring_sha256(rows),
         "generator": episode_draw.GENERATOR, "seed": episode_draw.SEED,
         **({"summary": episode_draw.summary(rows)} if manifest["split"] == "dev" else {})}
        if raw_rows is not None else
        {"file": None, "sha256": None, "rows": 0, "generator": episode_draw.GENERATOR, "seed": episode_draw.SEED,
         "refused": refused, "candidates_by_cell": cells})
    return gstar, episodes


STAGE_NOT_PLACES = ("whatever IfcSpace elements of the storey the W0 stage holds (counted here, none or any) are not "
                    "this floor's places: its places are the units of its pinned places file")


def stage_places_block(raw_places: bytes, source: str) -> dict:
    """The gstar block's ``stage_places``: the stage places file, its sha256 and its count of IfcSpace elements; on a
    floor whose places are its units, also that they are not its places (``STAGE_NOT_PLACES``)."""
    return {"file": STAGE_PLACES, "sha256": _sha(raw_places), "count": len(json.loads(raw_places)["places"]),
            **({"not_places": STAGE_NOT_PLACES} if source == UNITS_PLACES_SOURCE else {})}


DRAWN = "truth/DRAWN.json"               # the store's record of the last draw on this machine (``record_draw``)
DRAWN_SCHEMA = "mapnav.bim_drawn/1"


def here() -> dict:
    """Which machine and interpreter this is, as a store's records of a derivation name them (``DRAWN``,
    ``bim_areas.RUNGS_MEASURED``): the host name, the sha256 of the machine's ``/etc/machine-id`` (None where it has
    none) and Python's version. A record whose ``here`` is not this one was made elsewhere, or under another
    interpreter, and copied in."""
    import platform
    import socket
    try:
        mid = _sha(Path("/etc/machine-id").read_bytes().strip())
    except OSError:
        mid = None
    return {"host": socket.gethostname(), "machine_id": mid, "python": platform.python_version()}


def record_draw(area: str, manifest: dict, folder: Path, *, pin: bool, requests: bool = False, log=print) -> dict:
    """After a draw whose files are written (with ``--pin``, or again with every drawn file equal to its pin): the keys
    as they are now (``pin_keys``) written into the manifest's ``gstar.pin_keys`` where they are not there already
    (a pin, or a pin whose keys moved or were never recorded: its files are shown to derive unchanged by this code;
    ``requests``: a re-pin of the episodes with a request file, G* shown to derive unchanged), and this machine's record
    of the draw (``DRAWN``: when, which pins, which keys; ``./mapnav area check`` reads it). Returns the keys."""
    import datetime as dt
    from .areas import _write
    bim = _areas()
    keys = pin_keys(manifest)
    now = dt.datetime.now(dt.timezone.utc)
    held = manifest["gstar"].get("pin_keys")
    if pin or not isinstance(held, dict) or moved_keys(held.get("keys"), keys):
        how = (f"at the episodes' re-pin: ./mapnav area draw {area} --pin --requests FILE gave G* and the stage "
               f"places their pinned bytes and every trip its pinned measure, {now.date().isoformat()}" if requests
               else f"at pin: ./mapnav area draw {area} --pin, {now.date().isoformat()}" if pin else
               f"re-derived: ./mapnav area draw {area} gave every drawn file its pinned bytes, {now.date().isoformat()}")
        if not pin:
            log(f"area {area}: every drawn file is as pinned; the pin's keys are written as they are now ({how}) into "
                f"{bim.shown(bim.manifest_path(area))}: re-pin its sha256 in tests/test_data_pins.py in the same "
                "commit")
        manifest["gstar"]["pin_keys"] = {"established": how, "keys": keys}
        bim.write_manifest(area, manifest)
    doc = {"schema": DRAWN_SCHEMA, "area": area, "drawn_utc": now.isoformat(timespec="seconds"),
           "mode": "re-pin with requests" if requests else "pin" if pin else "again",
           "gstar_sha256": manifest["gstar"]["sha256"],
           "episodes_sha256": (manifest["episodes"] or {}).get("sha256"),
           "stage_places_sha256": (manifest["gstar"].get("stage_places") or {}).get("sha256"),
           "keys": keys, "here": here()}
    _write(folder, DRAWN, bim.json_bytes(doc), manifest["split"])
    return keys

__all__ = ["BAND_ABOVE_M", "BAND_BELOW_M", "GSTAR", "REFERENCE_BODY", "Reference", "UNIT_M", "area_data",
           "destinations", "draw", "floor_box", "front_node", "goals_of", "places_of", "stage_spaces", "start_rule_of",
           "unit_places"]
