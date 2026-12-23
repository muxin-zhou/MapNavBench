"""MapLadder areas (owner decision O30): one manifest per area under ``data/mapladder/``, the area's files prepared per
machine into the profile's area store, and the area tools ``./mapnav area prepare | draw | check <A>``.

    ./mapnav area prepare mlA [--dataset ARCHIVE] [--pin] [--force]  the files the manifest pins into the store
    ./mapnav area draw mlA [--pin] [--requests FILE] [--slot-fixes FILE]    draw the area's episodes into the store
    ./mapnav area check mlA [--json]                                 check everything; exit 0, or 1 on a failed check
    ./mapnav area floor mlH2 [--pin]                                 an indoor area's free floor (O91: area_floor)
    ./mapnav area rasters mlA [--dataset ARCHIVE] [--pin] [--wait-gpu [S]]   its comparison raster (D8)
    ./mapnav area upload-truth --dataset ARCHIVE [--commit]          a MapLadder version's truth to its Hub dataset

Where the files come from (owner decisions O48, O51): the Hub, at the manifest's Hub tag, with the access token from
``HF_TOKEN`` only (never a file, never printed): the five maps from the MapLadder dataset (``HUB_REPO``, private), the
truth from a private dataset of its own, never made public (``HUB_TRUTH_REPO``; each file at its archive path,
``archive_path``, put there per version by ``upload-truth``, ``truth_upload``). Each file is checked against its pin
in the manifest. A new area's pins come from the full MapLadder archive of its version (``--pin``: from its
``index.json``, its truth copied from it), which ``--dataset`` or the machine profile's ``mapladder_archives`` names;
``--dataset`` also copies a pinned area's truth from that archive in place of the Hub. The manifests name no Hub
repository: each repository's name is once in the code.

A MapLadder area's id is ``ml`` and the dataset's area id without its underscores (pending review, D6: mlA, mlC,
mlBUDAPEST1, mlH2, mlI13, mlN02): MapLadder's area_C is not the repository's area C, and an episode id names no
underscore (``inputs.EPISODE_RE``). Its manifest, ``data/mapladder/area_<id>.json`` (``mapnav.mapladder_area/1``;
a new area's, ``new_manifest``; an optional ``scoring`` block holds its scoring settings,
``mapnav_eval.score.area_scoring``), names its split (dev or test, owner decisions O24, O32), its dataset (MapLadder, the
version O29 and O32 pin, its own area id and config), its scene (``scene``: the scene of ``mapnav_eval.scenes`` whose
prepared stage is its Isaac stage, ``scene_of``; null while it names none, O90) and pins by sha256 every file the
repository uses: the dataset
files it copies (``FILE_RULES``), the files derived from them (``DERIVED``), its episodes, and its request file once
drafted; per level the slot of its map's parse (to-do: ``./mapnav parse-map``); an indoor area's, its free floor once
made (``free_floor``, a key no outdoor manifest holds: O91, ``area_floor``); an area whose slots the owner fixed, its
slot fixes file (``slot_fixes``, a key no other manifest holds: O97, ``episode_draw.fix_slots``); an area whose closure
record marks a closure's stretch as not mapped, each such silent level (``silent_levels``: {``L0s<k>``: its pin
block}, ``mapladder_silent``, fw-64), a map level of its own whose parse ``parses`` names beside L0 to L4. A
development area's manifest also shows a summary of its episodes; a test area's holds the pins only.

The store (the machine profile): a development area lives in ``area_store``, a test area wholly in
``sealed_area_store``, each at ``<store>/area_<id>/``; both stores lie outside any git checkout, and a test area's
files and folders are read only once prepared (sealed). Nothing of an area's store is ever committed::

    <store>/area_<id>/
      AREA.json                         the preparation record: the manifest's sha256, the dataset, every file's sha256
                                        and where it came from (a Hub repository, its tag and path; the archive's)
      maps/<L>/map.png                  the map of level L (the Hub's <L>.png, byte for byte the archive's
                                        <L>/map_2000.png): a method input
      maps/L0s<k>/map.png               a silent level's map (``mapladder_silent``: M0 with a closure's stretch marked
                                        not mapped), made by ``./mapnav area closures``: a method input
      truth/area.json                   EVALUATION SIDE from here on: the area spec (frame, hub, landmarks, ...)
      truth/gt_graph/gt_graph.json      the ground-truth walkway graph G*
      truth/gt_graph/band_20m/          its comparison raster and classes file, once made (``area_rasters``: pinned in
                                        the scorer config, not the manifest; outdoors with the band capture's record)
      truth/r_star/r_star.json          the road-level graph R*
      truth/<L>/warp.json, labels.json, drawn_graph.json    each level's warp, labels and drawn graph
      truth/area_frame.json             the out-of-area rule's frame, from area.json's frame (``area_frame``)
      truth/free_floor/                 an indoor area's free floor, once made from its stage (``area_floor``, O91: the
                                        manifest's ``free_floor`` pins it; its episodes' starts and walks lie on it)
      truth/walls/                      an indoor area's wall grid, once made in its stage (``walls_grid``, clean round
                                        W2: the manifest's ``walls`` pins it; its draw then follows the walls rule)
      truth/episodes/<split>/episodes.jsonl, draw.json      the episodes (``episode_draw``) and the draw's record
      requests.json                     the request sentences (``area_requests``), once drafted
      slot_fixes.json                   the owner's fixes of single slots (O97), where the owner fixed one: each a
                                        slot's goal and start node in place of the draw's pick (``episode_draw``),
                                        and where the owner moved that start, its start shift (O101)

The runner's truth reader finds a MapLadder area's files here (``truth.files``, ``truth.level_files``), so every
evaluation-side tool reads it as it reads area C (whose data stays in ``data/``, R4).
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
from typing import Dict, List, Optional, Sequence, Tuple

from mapnav_eval.jsonl import jsonl_lines
from mapnav_eval.provenance import file_sha256
from mapnav_eval.scenes.base import SceneError, hf_download

from .paths import DATA, REPO

MANIFESTS = DATA / "mapladder"
SCHEMA = "mapnav.mapladder_area/1"     # the scorer reads it too (mapnav_eval.score.MANIFEST_SCHEMA)
BUILDER = "mapnav_runner.areas/3"
RECORD = "AREA.json"
ID_RE = re.compile(r"^ml[A-Za-z0-9]+$")
SPLITS = ("dev", "test")
LEVELS = ("L0", "L1", "L2", "L3", "L4")
STORE_KEYS = {"dev": "area_store", "test": "sealed_area_store"}
DATASET_NAME = "MapLadder"
_UNSET_HUB_REPO = "UNSET_MAPNAV_HUB_REPO"
_UNSET_HUB_TRUTH_REPO = "UNSET_MAPNAV_HUB_TRUTH_REPO"
HUB_REPO = os.environ.get("MAPNAV_HUB_REPO", _UNSET_HUB_REPO)
HUB_TRUTH_REPO = os.environ.get("MAPNAV_HUB_TRUTH_REPO", _UNSET_HUB_TRUTH_REPO)
HUB_REVISION = os.environ.get("MAPNAV_HUB_REVISION", "main")
# The dataset files an area uses: its store path -> its path in the dataset's area folder (data/<config>/<area>/) of
# the full archive, where every manifest's pin was taken from.
FILE_RULES = {"truth/area.json": "area.json", "truth/gt_graph/gt_graph.json": "truth/gt_graph/gt_graph.json",
              "truth/r_star/r_star.json": "truth/r_star/r_star.json",
              **{f"maps/{L}/map.png": f"{L}/map_2000.png" for L in LEVELS},
              **{f"truth/{L}/warp.json": f"truth/{L}/warp.json" for L in LEVELS},
              **{f"truth/{L}/labels.json": f"truth/{L}/labels_PRIVATE.json" for L in LEVELS},
              **{f"truth/{L}/drawn_graph.json": f"truth/{L}/drawn_graph_PRIVATE.json" for L in LEVELS}}
# The files a prepare downloads from the Hub: the maps from the MapLadder dataset, each store path -> its path in the
# dataset's area folder (byte for byte the archive's, FILE_RULES), and the truth, the other files, from the truth
# dataset at their archive paths (``archive_path``, owner decision O51).
HUB_MAPS = {f"maps/{L}/map.png": f"{L}.png" for L in LEVELS}
HUB_TRUTH = tuple(rel for rel in FILE_RULES if rel not in HUB_MAPS)
AREA_FRAME = "truth/area_frame.json"
DERIVED = {AREA_FRAME: "the frame of truth/area.json (x0, y0, extent_m; its world frame is the Isaac frame, so the "
                       "transform is the identity) with the out-of-area rule's margin "
                       "(mapnav_eval.provenance.DEFAULT_AREA_MARGIN_M)"}
REQUESTS = "requests.json"
MANIFEST_KEYS = ("schema_version", "area", "split", "dataset", "scene", "files", "derived", "episodes", "requests",
                 "parses")
# optional: the area's scoring settings (mapnav_eval.score.area_scoring, checked by its block_problems)
OPTIONAL_KEYS = ("scoring",)
FREE_FLOOR_KEY = "free_floor"       # an indoor area's, once made (O91, ``area_floor``): a key no outdoor manifest holds
WALLS_KEY = "walls"                 # an indoor area's wall grid (``walls_grid``, the walls rule, clean round W2): its pin
#                                     {file, sha256, bytes, rule}, beside its free floor; the draw then follows the rule
SLOT_FIXES = "slot_fixes.json"      # the owner's fixes of single slots (O97): the store's file ...
SLOT_FIXES_KEY = "slot_fixes"       # ... and the manifest's pin of it, {sha256}: a key only an area with fixes holds
CLOSURES_KEY = "closures"           # the pin of the area's closure record (RQ3, ``mapladder_closures``, fw-62):
#                                     {file, sha256, trips}; the draw then takes its trips (its episodes hold their rows)
GIVEN = "given_trips.json"          # the trips a study design gives the area beyond the policy's slots, in its store
GIVEN_KEY = "given_trips"           # ... and the manifest's pin of it, {sha256, trips}: a key only an area with them holds
GOAL_ZONE_KEY = "goal_zone"         # the rule that makes a landmark goal one area (``episode_draw.GOAL_ZONE_RULES``), where
#                                   # the area's draw takes one: {rule}; absent or null: "footprint", each piece a member
NOT_SOUND_KEY = "not_sound"         # the trips not sound for use (clean round W2): [{slot, why, decision}], each a slot the
#                                     draw makes whose rows it marks (``episode_draw.NOT_SOUND``) and no run takes
#                                     (``episode.sound``) until it is repaired; absent or null: none
SILENT_KEY = "silent_levels"        # the silent levels the closure record makes ({L0s<k>: its pin block},
#                                     ``mapladder_silent``, fw-64): a key only an area with one holds
MARKS_KEY = "marks"                 # the marks files, one per level ({schema, files: {truth/<L>/marks.json: {sha256,
#                                     bytes, rule}}}, ``mapladder_marks``): a key only an area with them holds
GEOREFS_KEY = "georefs"             # the engine's record of each level's drawing ({schema, files: {truth/<L>/georef.json:
#                                     {sha256, bytes, rule}}}), what the map's exact text is made from: evaluation side
#                                     only, read by no method input (inputs copies a level's map.png and parse alone)
GEOREF_SCHEMA = "mapnav.mapladder_georef/1"     # the MapLadder engine's georef record, as the engine writes it
REDESIGN_KEY = "redesign_levels"    # the redesigned levels ({L3A: its pin block}, ``mapladder_redesign``, O114): a key
#                                     only an area with one holds
DRAWN_KEY = "drawn_parses"          # the drawn reader's texts (W7, ``drawn_text``): {level: null or {key,
#                                     topology_sha256}} beside ``parses`` (the model's); a key only an area with one holds
SCENE_RE = re.compile(r"^[a-z][a-z0-9_]*:[A-Za-z0-9_]+$")    # a scene name, <source>:<id> (mapnav_eval.scenes)
DATASET_KEYS = ("name", "version", "hub_tag", "area", "config", "engine", "valid", "source_scene", "license")


class AreaRefused(ValueError):
    """An area tool refused (one line, ``refused: ...``, exit 2)."""


# ----- the manifest ---------------------------------------------------------------------------------------------------
def manifest_path(area: str) -> Path:
    return MANIFESTS / f"area_{area}.json"


def shown(path: Path) -> str:
    """A path as a message shows it: relative to the repository when it lies in it."""
    try:
        return str(Path(path).relative_to(REPO))
    except ValueError:
        return str(path)


def new_manifest(area: str, split: str, dataset_area: str, version: str, hub_tag: str) -> dict:
    """A new area's manifest, as it is committed before ``prepare --pin``: its id, its split and its dataset (MapLadder,
    the version and Hub tag it is pinned at, the dataset's own area id); every pin empty."""
    return {"schema_version": SCHEMA, "area": area, "split": split,
            "dataset": {"name": DATASET_NAME, "version": version, "hub_tag": hub_tag, "area": dataset_area,
                        "config": None, "engine": None, "valid": None, "source_scene": None, "license": None},
            "scene": None, "files": {}, "derived": {}, "episodes": None, "requests": None,
            "parses": {L: None for L in LEVELS}}


def ids() -> List[str]:
    """The MapLadder areas of this repository: those with a manifest under ``data/mapladder/``."""
    return sorted(p.stem[len("area_"):] for p in MANIFESTS.glob("area_*.json"))


def is_mapladder(area: str) -> bool:
    return isinstance(area, str) and bool(ID_RE.match(area)) and manifest_path(area).is_file()


def scene_of(area: str) -> Optional[str]:
    """The scene (``mapnav_eval.scenes``, ``<source>:<id>``) whose prepared stage is the area's Isaac stage, as its
    manifest names it; None when it names none (a machine profile's ``area_manifests`` names the stage then)."""
    return read_manifest(area, pinned=False)["scene"]


def read_manifest(area: str, *, pinned: bool = True) -> dict:
    """An area's manifest, checked (``AreaRefused`` naming what is wrong); ``pinned`` False also takes one whose files
    are not pinned yet (``prepare --pin``)."""
    path = manifest_path(area)
    if not ID_RE.match(str(area)):
        raise AreaRefused(f"{area!r} is not a MapLadder area id (ml<letters and digits>)")
    if not path.is_file():
        raise AreaRefused(f"area {area} has no manifest ({shown(path)})")
    try:
        doc = json.loads(path.read_text())
    except ValueError as exc:
        raise AreaRefused(f"{shown(path)} is not JSON: {exc}") from None
    problems = manifest_problems(doc, area, pinned=pinned)
    if problems and pinned and not manifest_problems(doc, area, pinned=False) and not doc["files"]:
        raise AreaRefused(f"the manifest of {area} pins no files yet: ./mapnav area prepare {area} --pin")
    if problems:
        raise AreaRefused(f"{shown(path)}: " + "; ".join(problems))
    return doc


def manifest_problems(doc, area: str, *, pinned: bool = True) -> List[str]:
    """What is wrong with a manifest (empty: nothing)."""
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    out = []
    unknown = sorted(set(doc) - set(MANIFEST_KEYS) - set(OPTIONAL_KEYS)
                     - {FREE_FLOOR_KEY, SLOT_FIXES_KEY, CLOSURES_KEY, SILENT_KEY, GIVEN_KEY, REDESIGN_KEY,
                        GOAL_ZONE_KEY, WALLS_KEY, NOT_SOUND_KEY, MARKS_KEY, GEOREFS_KEY, DRAWN_KEY})
    missing = [k for k in MANIFEST_KEYS if k not in doc]
    if unknown:
        out.append(f"unknown keys {unknown}")
    if missing:
        out.append(f"missing keys {missing}")
    if out:
        return out
    if doc["schema_version"] != SCHEMA:
        out.append(f"schema_version is {doc['schema_version']!r}, not {SCHEMA!r}")
    if doc["area"] != area:
        out.append(f"its area is {doc['area']!r}, not {area!r}")
    if doc["split"] not in SPLITS:
        out.append(f"split {doc['split']!r} is not one of {list(SPLITS)}")
    ds = doc["dataset"]
    if not isinstance(ds, dict) or sorted(ds) != sorted(DATASET_KEYS):
        out.append(f"dataset must hold exactly {list(DATASET_KEYS)}")
    elif ds["name"] != DATASET_NAME or not all(isinstance(ds[k], str) and ds[k] for k in ("version", "hub_tag", "area")):
        out.append("dataset names MapLadder, its version, its Hub tag and its area id")
    elif pinned and not (isinstance(ds["config"], str) and isinstance(ds["valid"], dict)
                         and sorted(ds["valid"]) == sorted(LEVELS) and all(isinstance(v, bool) for v in ds["valid"].values())):
        out.append("dataset names the area's config and its validity at every level")
    if doc["scene"] is not None and not (isinstance(doc["scene"], str) and SCENE_RE.match(doc["scene"])):
        out.append(f"scene must be null or a scene name <source>:<id> (mapnav_eval.scenes), not {doc['scene']!r}")
    files = doc["files"]
    if not isinstance(files, dict):
        out.append("files must be an object")
    elif files or pinned:
        if sorted(files) != sorted(FILE_RULES):
            out.append(f"files must pin exactly {len(FILE_RULES)} store paths (FILE_RULES): "
                       f"missing {sorted(set(FILE_RULES) - set(files))}, unknown {sorted(set(files) - set(FILE_RULES))}")
        else:
            out += [f"files[{k}] needs from, sha256 and bytes" for k, v in files.items() if not _pin_ok(v, "from")]
            out += [f"files[{k}] is not taken from {FILE_RULES[k]}" for k, v in files.items()
                    if isinstance(v, dict) and not str(v.get("from", "")).endswith("/" + FILE_RULES[k])]
    derived = doc["derived"]
    if not isinstance(derived, dict):
        out.append("derived must be an object")
    elif (derived or pinned) and sorted(derived) != sorted(DERIVED):
        out.append(f"derived must pin exactly {sorted(DERIVED)}")
    elif any(not _pin_ok(v, "rule") for v in derived.values()):
        out.append("each derived file needs its sha256, bytes and rule")
    ep = doc["episodes"]
    if ep is not None:
        need = ("file", "sha256", "rows", "generator", "seed")
        if not isinstance(ep, dict) or any(k not in ep for k in need) or not _sha_ok(ep.get("sha256")):
            out.append(f"episodes must be null or hold {list(need)}")
        elif ep["file"] != episodes_rel(doc["split"]):
            out.append(f"episodes.file must be {episodes_rel(doc['split'])}")
        elif doc["split"] == "test" and "summary" in ep:
            out.append("a test area's manifest holds the pins only: no episode summary (owner decision O24)")
        elif doc["split"] == "dev" and not isinstance(ep.get("summary"), list):
            out.append("a development area's episodes show their summary")
    rq = doc["requests"]
    if rq is not None and not (isinstance(rq, dict) and _sha_ok(rq.get("sha256"))):
        out.append("requests must be null or {sha256}")
    fixes = doc.get(SLOT_FIXES_KEY)
    if fixes is not None and not (isinstance(fixes, dict) and list(fixes) == ["sha256"] and _sha_ok(fixes["sha256"])):
        out.append("slot_fixes must be null or {sha256} (the pin of the store's slot fixes file, owner decision O97)")
    zone = doc.get(GOAL_ZONE_KEY)
    if zone is not None:
        from .episode_draw import GOAL_ZONE_RULES
        if not (isinstance(zone, dict) and list(zone) == ["rule"] and zone["rule"] in GOAL_ZONE_RULES[1:]):
            out.append(f"goal_zone must be null or {{rule: one of {list(GOAL_ZONE_RULES[1:])}}} (episode_draw.zone_shape)")
    unsound = doc.get(NOT_SOUND_KEY)
    if unsound is not None:
        from .episode_draw import NOT_SOUND_KEYS
        entries = unsound if isinstance(unsound, list) else []
        if not entries or not all(
                isinstance(e, dict) and sorted(e) == list(NOT_SOUND_KEYS) and isinstance(e["slot"], int)
                and not isinstance(e["slot"], bool) and e["slot"] >= 1
                and all(isinstance(e[k], str) and e[k].strip() for k in ("why", "decision")) for e in entries) \
                or len({e["slot"] for e in entries}) != len(entries):
            out.append(f"{NOT_SOUND_KEY} must be null or a list of {{slot, why, decision}}, each slot a whole number "
                       "from 1 named once, why and decision in words")
    silent = doc.get(SILENT_KEY)
    if silent is not None:
        from . import mapladder_silent
        if not isinstance(silent, dict) or not silent:
            out.append(f"{SILENT_KEY} must be null or {{L0s<k>: its pin block}} (mapladder_silent)")
        else:
            for level, block in sorted(silent.items()):
                out += mapladder_silent.block_problems(level, block)
    redesigned = doc.get(REDESIGN_KEY)
    if redesigned is not None:
        from . import mapladder_redesign
        if not isinstance(redesigned, dict) or not redesigned:
            out.append(f"{REDESIGN_KEY} must be null or {{L3A/L0B: its pin block}} (mapladder_redesign)")
        else:
            for level, block in sorted(redesigned.items()):
                out += mapladder_redesign.block_problems(level, block)
    # marks files and georefs: for some or all of L0 to L4 (N02 pins L0's and L1's alone: engine 1.8.1 does not draw
    # its L2 to L4, docs/KNOWN_GAPS.md), and for the same levels when both are pinned
    marks, marks_ok = doc.get(MARKS_KEY), False
    if marks is not None:
        from .mapladder_marks import SCHEMA as MARKS_SCHEMA
        marks_ok = (isinstance(marks, dict) and sorted(marks) == ["files", "schema"] and marks["schema"] == MARKS_SCHEMA
                    and isinstance(marks["files"], dict) and bool(marks["files"])
                    and set(marks["files"]) <= {marks_rel(L) for L in LEVELS}
                    and all(_pin_ok(v, "rule") for v in marks["files"].values()))
        if not marks_ok:
            out.append(f"marks must be null or {{schema: {MARKS_SCHEMA}, files: {{truth/<L>/marks.json: {{sha256, "
                       "bytes, rule}} for one or more of the levels L0 to L4}}}} (mapladder_marks)")
    georefs, georefs_ok = doc.get(GEOREFS_KEY), False
    if georefs is not None:
        georefs_ok = (isinstance(georefs, dict) and sorted(georefs) == ["files", "schema"]
                      and georefs["schema"] == GEOREF_SCHEMA and isinstance(georefs["files"], dict)
                      and bool(georefs["files"]) and set(georefs["files"]) <= {georef_rel(L) for L in LEVELS}
                      and all(_pin_ok(v, "rule") for v in georefs["files"].values()))
        if not georefs_ok:
            out.append(f"georefs must be null or {{schema: {GEOREF_SCHEMA}, files: {{truth/<L>/georef.json: {{sha256, "
                       "bytes, rule}} for one or more of the levels L0 to L4}}}} (the engine's record of each drawing)")
    if marks_ok and georefs_ok and \
            sorted(r.split("/")[1] for r in marks["files"]) != sorted(r.split("/")[1] for r in georefs["files"]):
        out.append("marks and georefs must name the same levels (a level's marks file is made from its georef)")
    parses = doc["parses"]
    levels = (levels_of(doc) if (isinstance(silent, dict) or silent is None)
              and (isinstance(redesigned, dict) or redesigned is None) else LEVELS)
    if not isinstance(parses, dict) or sorted(parses) != sorted(levels):
        out.append(f"parses must name every level {list(levels)} (null: not parsed yet)")
    elif any(v is not None and not (isinstance(v, dict) and isinstance(v.get("key"), str) and _sha_ok(v.get("topology_sha256")))
             for v in parses.values()):
        out.append("a level's parse is null or {key: its parse cache key, topology_sha256}")
    drawn = doc.get(DRAWN_KEY)
    if drawn is not None:
        if not isinstance(drawn, dict) or not drawn or set(drawn) - set(levels):
            out.append(f"{DRAWN_KEY} must be null or {{level: its drawn text}} for some of the levels {list(levels)}")
        elif any(v is not None and not (isinstance(v, dict) and sorted(v) == ["key", "topology_sha256"]
                                        and isinstance(v["key"], str) and _sha_ok(v["topology_sha256"]))
                 for v in drawn.values()):
            out.append(f"a level's drawn text is null or {{key: its parse cache key, topology_sha256}} ({DRAWN_KEY})")
    if "scoring" in doc:                      # the scorer's one check of the block
        from mapnav_eval.score import block_problems
        out += block_problems(doc["scoring"])
    floor = doc.get(FREE_FLOOR_KEY)
    if floor is not None:
        if not (_pin_ok(floor, "rule") and floor.get("file") == "truth/free_floor/free_floor.json"):
            out.append("free_floor must be null or {file: truth/free_floor/free_floor.json, sha256, bytes, rule}")
        elif not (isinstance(ds, dict) and str(ds.get("config")).startswith("indoor")):
            out.append("only an indoor area pins a free floor (owner decision O91)")
    walls = doc.get(WALLS_KEY)
    if walls is not None:
        from . import walls_grid
        if not (_pin_ok(walls, "rule") and walls.get("file") == f"{walls_grid.FOLDER}/{walls_grid.RECORD}"):
            out.append(f"walls must be null or {{file: {walls_grid.FOLDER}/{walls_grid.RECORD}, sha256, bytes, rule}}")
        elif floor is None:
            out.append("walls needs the area's free floor (free_floor): the wall grid lies on its grid")
    closures = doc.get(CLOSURES_KEY)
    if closures is not None and not (isinstance(closures, dict) and sorted(closures) == ["file", "sha256", "trips"]
                                     and closures["file"] == f"data/mapladder/closure_trips_{area}.json"
                                     and _sha_ok(closures["sha256"]) and isinstance(closures["trips"], int)
                                     and not isinstance(closures["trips"], bool) and closures["trips"] > 0):
        out.append(f"closures must be null or {{file: data/mapladder/closure_trips_{area}.json, sha256, trips}} (the "
                   "pin of the area's closure record, mapladder_closures)")
    given = doc.get(GIVEN_KEY)
    if given is not None and not (isinstance(given, dict) and sorted(given) == ["sha256", "trips"]
                                  and _sha_ok(given["sha256"]) and isinstance(given["trips"], int)
                                  and not isinstance(given["trips"], bool) and given["trips"] > 0):
        out.append(f"given_trips must be null or {{sha256, trips}} (the pin of the store's {GIVEN})")
    elif given is not None and closures is not None:
        out.append("an area takes its given trips from one record: its closure record or its given trips file")
    return out


def _sha_ok(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def silent_levels(manifest: dict) -> List[str]:
    """The silent levels the manifest pins (``SILENT_KEY``), by their number."""
    from .bim_silent import LEVEL_RE
    found = [L for L in (manifest.get(SILENT_KEY) or {}) if isinstance(L, str) and LEVEL_RE.match(L)]
    return sorted(found, key=lambda L: int(LEVEL_RE.match(L).group(1)))


def redesign_levels(manifest: dict) -> List[str]:
    """The redesigned levels the manifest pins (``REDESIGN_KEY``), in ``mapladder_redesign.REDESIGNS``' order."""
    from .mapladder_redesign import levels_of as pinned
    return pinned(manifest)


def levels_of(manifest: dict) -> Tuple[str, ...]:
    """The area's map levels: L0 to L4, then each silent level it pins (``silent_levels``), then each redesigned
    level (``redesign_levels``)."""
    return (*LEVELS, *silent_levels(manifest), *redesign_levels(manifest))


def _pin_ok(v, extra: str) -> bool:
    return (isinstance(v, dict) and _sha_ok(v.get("sha256")) and isinstance(v.get("bytes"), int)
            and isinstance(v.get(extra), str) and bool(v[extra]))


def marks_rel(level: str) -> str:
    """A level's marks file in the store (``mapladder_marks``)."""
    return f"truth/{level}/marks.json"


def marks_files(manifest: dict) -> List[str]:
    """The store paths of the marks files the manifest pins (none when it pins none)."""
    m = manifest.get(MARKS_KEY)
    return sorted(m["files"]) if isinstance(m, dict) and isinstance(m.get("files"), dict) else []


def georef_rel(level: str) -> str:
    """A level's georef in the store: the engine's record of its drawing (the map text's source, evaluation side)."""
    return f"truth/{level}/georef.json"


def georef_files(manifest: dict) -> List[str]:
    """The store paths of the georefs the manifest pins (none when it pins none)."""
    m = manifest.get(GEOREFS_KEY)
    return sorted(m["files"]) if isinstance(m, dict) and isinstance(m.get("files"), dict) else []


def episodes_rel(split: str) -> str:
    return f"truth/episodes/{split}/episodes.jsonl"


def draw_rel(split: str) -> str:
    return f"truth/episodes/{split}/draw.json"


def manifest_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def write_manifest(area: str, doc: dict) -> None:
    manifest_path(area).write_bytes(manifest_bytes(doc))


# ----- the store --------------------------------------------------------------------------------------------------
_MACHINE = None        # the machine profile of this process's command (``use_machine``), else the default profile


def use_machine(machine) -> None:
    """The machine profile this process's commands read the area stores from (``__main__`` sets it; None: the
    default profile, ``machine.load()``)."""
    global _MACHINE
    _MACHINE = machine


def current_machine():
    if _MACHINE is not None:
        return _MACHINE
    from .machine import load
    return load()


def _kind(p: Path) -> Optional[int]:
    """The file type of a path, its links followed (``stat.S_IFMT``), or None when it names nothing (absent, a
    dangling link, a loop of links); a permission refused is raised, never read as "nothing"."""
    try:
        return stat.S_IFMT(os.stat(p).st_mode)
    except PermissionError:
        raise
    except OSError:
        return None


def _is_git_dir(d: Path) -> bool:
    """Whether a folder is one git would take for a git directory: it holds ``HEAD`` (a file or a link) and either
    both ``objects`` and ``refs`` or a ``commondir`` file (a linked worktree's or a submodule's own git directory). A
    folder that cannot be read and searched counts as one."""
    if _kind(d) != stat.S_IFDIR:
        return False
    if not os.access(d, os.R_OK | os.X_OK):
        return True
    head = d / "HEAD"
    if not (_kind(head) == stat.S_IFREG or os.path.islink(head)):
        return False
    return ((_kind(d / "objects") == stat.S_IFDIR and _kind(d / "refs") == stat.S_IFDIR)
            or _kind(d / "commondir") == stat.S_IFREG)


def _is_repository(q: Path) -> bool:
    """Whether the folder ``q`` is the top of a git checkout: its ``.git`` is a git directory (``_is_git_dir``), or a
    file whose text starts ``gitdir:`` naming one (relative to ``q``; a linked worktree, a submodule; its bytes read
    as the file system's names are, ``os.fsdecode``). A ``.git`` that cannot be read (a permission refused) counts as
    one, checked by ``os.access`` and ``os.stat`` themselves: what cannot be told apart is refused, never let through."""
    dot = q / ".git"
    try:
        kind = _kind(dot)
        if kind == stat.S_IFDIR:
            return _is_git_dir(dot)
        if kind != stat.S_IFREG:                    # absent, a dangling link, or something that is neither
            return False
        if not os.access(dot, os.R_OK):
            return True
        with open(dot, "rb") as f:
            text = os.fsdecode(f.read(4096))
        if not text.startswith("gitdir:"):
            return False
        lines = text[len("gitdir:"):].splitlines()
        named = lines[0].strip() if lines else ""
        if not named:
            return False
        target = Path(named)
        return _is_git_dir(target if target.is_absolute() else q / target)
    except PermissionError:
        return True


def checkout_of(path: Path) -> Optional[Path]:
    """The git checkout a path lies in, or None: the nearest of the path's folder and its parents whose ``.git`` git
    would call a repository (``_is_repository``: a git directory, or a ``gitdir:`` file naming one), the path as
    written first, then with its symbolic links resolved. Anything else named ``.git`` (an empty folder, a folder of
    other things, a file of other text, a ``gitdir:`` that leads nowhere, a dangling link) is no repository and the
    walk goes on to the parent. It reads the files only: no subprocess, no environment variable (``GIT_DIR``)."""
    p = Path(path).expanduser()
    for q0 in (p.absolute(), p.resolve()):
        for q in (q0, *q0.parents):
            if _is_repository(q):
                return q
    return None


def store_dir(split: str, machine=None) -> Path:
    """The store of a split's areas (``STORE_KEYS``), checked: set in the profile, absolute, outside any checkout."""
    from .machine import default_profile
    machine = machine if machine is not None else current_machine()
    key = STORE_KEYS[split]
    store = getattr(machine, key, None)
    profile = machine.profile or default_profile()
    if store is None:
        raise AreaRefused(f"the machine profile ({profile}) names no {key}: a {split} area lives there (a folder "
                          "outside every checkout)")
    store = Path(store)
    if not store.is_absolute():
        raise AreaRefused(f"{key} {store} is not an absolute path")
    inside = checkout_of(store)
    if inside is not None:
        raise AreaRefused(f"{key} {store} lies in the git checkout {inside}: an area store lies outside every checkout "
                          "(its truth is never committed; owner decision O30)")
    return store


def root(area: str, machine=None, manifest: Optional[dict] = None) -> Path:
    """The area's folder in its split's store."""
    manifest = manifest if manifest is not None else read_manifest(area, pinned=False)
    return store_dir(manifest["split"], machine) / f"area_{area}"


def prepared_root(area: str, machine=None) -> Path:
    """The area's folder, which must be prepared (``AreaRefused`` naming the command otherwise)."""
    folder = root(area, machine)
    if not (folder / RECORD).is_file():
        raise AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
    return folder


def area_split(area: str) -> str:
    return read_manifest(area, pinned=False)["split"]


def truth_files(area: str, split: Optional[str] = None, machine=None) -> dict:
    """The evaluation-side files of a MapLadder area, as ``truth.files`` names area C's: its episodes, its G* folder
    and its area frame (the out-of-area rule), each checked against its pin (``read_checked``; the episodes once
    pinned). The store is the process's machine profile's unless ``machine`` names one (``use_machine``)."""
    manifest = read_manifest(area, pinned=False)
    if split is not None and split != manifest["split"]:
        raise ValueError(f"area {area} is a {manifest['split']} area: it has no {split} episodes")
    folder = root(area, machine, manifest)
    if manifest["files"]:
        for rel in ("truth/gt_graph/gt_graph.json", AREA_FRAME, *([episodes_rel(manifest["split"])]
                                                                  if manifest["episodes"] else [])):
            read_checked(folder, rel, manifest)
    return {"episodes": folder / episodes_rel(manifest["split"]), "gt_directory": folder / "truth" / "gt_graph",
            "area_frame": folder / AREA_FRAME}


def pinned_parse(manifest: dict, level: str, reader: str = "model") -> Optional[dict]:
    """The level's pinned parse by ``reader`` (W7, ``mapnav_toolkit.map_parse.READERS``): ``parses`` for the model's
    reading, ``drawn_parses`` for the drawn reader's text; None when none is pinned. ValueError for a reader that is
    none."""
    from mapnav_toolkit.map_parse import reader_step
    reader_step(reader)
    if reader == "drawn":
        return (manifest.get(DRAWN_KEY) or {}).get(level)
    return manifest["parses"].get(level)


def level_files(area: str, level: str, machine=None, reader: str = "model") -> dict:
    """One level's files of a MapLadder area, as ``truth.level_files`` names area C's: its map (a method input), its
    parse (the parse cache entry the manifest names for ``reader``, ``pinned_parse``: the model's reading, or the drawn
    reader's text, W7; None before one is pinned) and its warp and labels (truth); the map, the warp, the labels and
    the drawn graph each checked against its pin (``read_checked``; the parse is checked where it is used:
    ``check_parses``, the inputs builder)."""
    manifest = read_manifest(area, pinned=False)
    if level not in levels_of(manifest):
        raise ValueError(f"area {area} has no level {level} (levels: {list(levels_of(manifest))})")
    folder = root(area, machine, manifest)
    if level in redesign_levels(manifest):      # a redesigned level (M3^A, ``mapladder_redesign``): its map, the
        from . import mapladder_redesign        # redrawn level's warp and labels
        return mapladder_redesign.level_files(area, manifest, folder, level, pinned_parse(manifest, level, reader))
    if level not in LEVELS:                     # a silent level (M0^-, ``mapladder_silent``): its map, M0's warp
        from . import mapladder_silent
        return mapladder_silent.level_files(area, manifest, folder, level, pinned_parse(manifest, level, reader))
    if manifest["files"]:
        for rel in (f"maps/{level}/map.png", f"truth/{level}/warp.json", f"truth/{level}/labels.json",
                    f"truth/{level}/drawn_graph.json"):
            read_checked(folder, rel, manifest)
    parse = pinned_parse(manifest, level, reader)
    entry = None
    if parse is not None:
        from mapnav_toolkit.map_parse import CACHE, ENTRY, TOPOLOGY
        entry = CACHE / parse["key"]
    return {"map": folder / "maps" / level / "map.png",
            "parse": None if entry is None else entry / TOPOLOGY,
            "parse_record": None if entry is None else entry / ENTRY,
            "warp": folder / "truth" / level / "warp.json", "labels": folder / "truth" / level / "labels.json",
            "drawn_graph": folder / "truth" / level / "drawn_graph.json",
            # the level's marks file where the manifest pins one (mapladder_marks), checked against its pin
            "marks": (read_checked(folder, marks_rel(level), manifest) if marks_rel(level) in marks_files(manifest)
                      else None)}


def _pin_of(rel: str, manifest: dict) -> Optional[dict]:
    pin = manifest["files"].get(rel) or manifest["derived"].get(rel)
    if rel == episodes_rel(manifest["split"]) and manifest["episodes"]:
        pin = manifest["episodes"]
    if rel == REQUESTS and manifest["requests"]:
        pin = manifest["requests"]
    if rel == SLOT_FIXES and manifest.get(SLOT_FIXES_KEY):
        pin = manifest[SLOT_FIXES_KEY]
    if rel == GIVEN and manifest.get(GIVEN_KEY):
        pin = manifest[GIVEN_KEY]
    if pin is None and rel in marks_files(manifest):
        pin = manifest[MARKS_KEY]["files"][rel]
    if pin is None and rel in georef_files(manifest):
        pin = manifest[GEOREFS_KEY]["files"][rel]
    for block in [*(manifest.get(SILENT_KEY) or {}).values(), *(manifest.get(REDESIGN_KEY) or {}).values()]:
        if pin is None and isinstance(block, dict) and rel in (block.get("files") or {}):   # a silent or
            pin = block["files"][rel]                                                       # redesigned level's map
    return pin


def remedy(rel: str, manifest: dict) -> str:
    """The command that puts a missing store file back."""
    area = manifest["area"]
    if rel == episodes_rel(manifest["split"]):
        given = " --requests <its pinned request file>" if manifest["requests"] else ""
        given += " --slot-fixes <its pinned slot fixes file>" if manifest.get(SLOT_FIXES_KEY) else ""
        given += " --given-trips <its pinned given trips file>" if manifest.get(GIVEN_KEY) else ""
        return f"draw the area's episodes (./mapnav area draw {area}{given})"
    if rel == REQUESTS:
        return f"place the area's pinned request file (./mapnav area draw {area} --requests FILE)"
    if rel == SLOT_FIXES:
        return f"place the area's pinned slot fixes file (./mapnav area draw {area} --slot-fixes FILE)"
    if rel == GIVEN:
        return f"place the area's pinned given trips file (./mapnav area draw {area} --given-trips FILE)"
    if any(rel in (b.get("files") or {}) for b in (manifest.get(SILENT_KEY) or {}).values() if isinstance(b, dict)):
        return f"make the area's silent maps again (./mapnav area closures {area})"
    if any(rel in (b.get("files") or {}) for b in (manifest.get(REDESIGN_KEY) or {}).values() if isinstance(b, dict)):
        return f"make the area's redesigned maps again (./mapnav area redesign {area})"
    if rel in marks_files(manifest):
        return "install the area's marks files (scripts/install_redrawn_maps.py)"
    if rel in georef_files(manifest):
        return "install the area's georefs (scripts/install_redrawn_maps.py)"
    return f"prepare the area again (./mapnav area prepare {area} --force)"


def checked_file(folder: Path, rel: str, manifest: dict) -> Path:
    """A store file the manifest pins, checked against its pin (``AreaRefused`` when it is missing or changed)."""
    pin = _pin_of(rel, manifest)
    path = folder / rel
    if pin is None:
        raise AreaRefused(f"{rel} is not pinned by the manifest of {manifest['area']}")
    if not path.is_file():
        raise AreaRefused(f"{path} is missing: {remedy(rel, manifest)}")
    digest = file_sha256(path)
    if digest != pin["sha256"]:
        raise AreaRefused(f"{path} has sha256 {digest}, the manifest pins {pin['sha256']}")
    return path


_READ_OK: Dict[tuple, str] = {}       # (path, size, mtime, ctime, inode) -> the sha256 its bytes were found to have


def read_checked(folder: Path, rel: str, manifest: dict) -> Path:
    """``checked_file`` for the truth reader, which may be asked for one file many times: a file whose size,
    modification and change times and inode are as they were when it matched its pin in this process is not hashed
    again."""
    path, pin = folder / rel, _pin_of(rel, manifest)
    try:
        st = path.stat()
    except OSError:
        return checked_file(folder, rel, manifest)            # refused, naming what is missing
    key = (str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    if pin is None or _READ_OK.get(key) != pin["sha256"]:
        checked_file(folder, rel, manifest)
        _READ_OK[key] = pin["sha256"]
    return path


def check_parses(area: str, machine=None) -> None:
    """Every level's parse the manifest names is in the parse cache as pinned (``AreaRefused`` otherwise; a level not
    parsed yet is not checked here)."""
    manifest = read_manifest(area)
    problems = _parse_problems(area, manifest, root(area, machine, manifest), machine,
                               levels=[L for L in levels_of(manifest) if manifest["parses"][L] is not None])
    problems += drawn_pin_problems(manifest)
    if problems:
        raise AreaRefused(f"the parses of area {area}: " + "; ".join(problems))


def drawn_pin_problems(manifest: dict, cache=None) -> List[str]:
    """W7: what is wrong with the drawn reader's texts the manifest pins (``DRAWN_KEY``; empty: nothing): each is the
    drawn step's key for its level's pinned map, in the parse cache with the pinned topology, meeting the entry rules
    (``map_parse.entry_errors``: its record by sha256, or a silent level's text derived from L0's again)."""
    from mapnav_toolkit.map_parse import CACHE, DRAWN_STEP, TOPOLOGY, ParseKey, entry_errors
    out = []
    for L, pin in sorted((manifest.get(DRAWN_KEY) or {}).items()):
        if pin is None:
            continue
        map_pin = _pin_of(f"maps/{L}/map.png", manifest)
        if map_pin is None:
            out.append(f"{L}: its drawn text is pinned, its map is not")
            continue
        want = ParseKey.of(map_pin["sha256"], DRAWN_STEP).id
        if pin["key"] != want:
            out.append(f"{L}: its drawn text {pin['key'][:12]} is not the drawn step's {want[:12]} for its map")
            continue
        folder = Path(CACHE if cache is None else cache) / pin["key"]
        if not (folder / TOPOLOGY).is_file():
            out.append(f"{L}: its drawn text {pin['key'][:12]} is not in the parse cache")
            continue
        if hashlib.sha256((folder / TOPOLOGY).read_bytes()).hexdigest() != pin["topology_sha256"]:
            out.append(f"{L}: its drawn text in the parse cache is not the pinned topology")
        out += [f"{L}: its drawn text: {p}" for p in entry_errors(folder)]
    return out


# ----- sealing ------------------------------------------------------------------------------------------------------
def seal(folder: Path) -> None:
    """Make a test area's files and folders read only (its truth stays as it was prepared)."""
    for dirpath, dirnames, filenames in os.walk(folder, topdown=False):
        for name in filenames:
            p = Path(dirpath) / name
            p.chmod(stat.S_IMODE(p.stat().st_mode) & ~0o222)
        Path(dirpath).chmod(stat.S_IMODE(Path(dirpath).stat().st_mode) & ~0o222)


def unseal(folder: Path) -> None:
    """Give the owner back the right to write (``seal`` undone), to prepare or draw again."""
    for dirpath, dirnames, filenames in os.walk(folder, topdown=True):
        Path(dirpath).chmod(stat.S_IMODE(Path(dirpath).stat().st_mode) | 0o700)
        for name in filenames:
            p = Path(dirpath) / name
            p.chmod(stat.S_IMODE(p.stat().st_mode) | 0o600)


def writable(folder: Path) -> List[str]:
    """The files and folders under ``folder`` that someone may write."""
    out = []
    for dirpath, dirnames, filenames in os.walk(folder):
        for p in [Path(dirpath)] + [Path(dirpath) / n for n in filenames]:
            if stat.S_IMODE(p.stat().st_mode) & 0o222:
                out.append(str(p.relative_to(folder)) or ".")
    return out


# ----- prepare ------------------------------------------------------------------------------------------------------
def dataset_index(archive: Path) -> Tuple[str, dict]:
    """(DATASET_VERSION, index.json) of a MapLadder archive, which must agree."""
    archive = Path(archive)
    try:
        version = (archive / "DATASET_VERSION").read_text().strip()
        index = json.loads((archive / "index.json").read_text())
    except (OSError, ValueError) as exc:
        raise AreaRefused(f"{archive} is not a MapLadder archive (DATASET_VERSION and index.json): {exc}") from None
    if index.get("dataset_version") != version or index.get("dataset") != DATASET_NAME:
        raise AreaRefused(f"{archive}: DATASET_VERSION {version} is not index.json's {index.get('dataset_version')} "
                          f"of {index.get('dataset')}")
    return version, index


def is_unified_hub(split: str = "dev") -> bool:
    """True when ``MAPNAV_HUB_REPO`` names a single unified Hub dataset (no separate ``MAPNAV_HUB_TRUTH_REPO``)
    for a ``dev`` practice area (public download requires no ``HF_TOKEN``)."""
    return (split == "dev" and HUB_REPO != _UNSET_HUB_REPO
            and HUB_TRUTH_REPO in (_UNSET_HUB_TRUTH_REPO, HUB_REPO))


def unified_hub_path(area: str, rel: str) -> str:
    """A practice area file's path inside the unified ``MapNavBench`` dataset layout."""
    return f"map_ladder/area_{area}/{rel}"


def _public_redacted_rows(folder: Path, manifest: dict) -> Optional[List[dict]]:
    """Return parsed rows when ``folder`` is an explicit public redacted copy of a ``dev`` practice area:
    ``AREA.json`` carries ``public_copy`` matching ``manifest['episodes']['sha256']``, ``requests.json`` and
    ``requests/`` are absent, and every row has ``request``, ``request_source``, and ``public.request`` set to
    ``None``. Returns ``None`` otherwise (never loosens checks for non-redacted or ``test`` areas)."""
    if manifest["split"] != "dev":
        return None
    record_path = folder / RECORD
    if not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pc = record.get("public_copy")
    if not isinstance(pc, dict):
        return None
    ep_rel = episodes_rel(manifest["split"])
    changed = (pc.get("changed") or {}).get(ep_rel)
    if not isinstance(changed, dict):
        return None
    if changed.get("sha256_of_the_full_file") != manifest["episodes"]["sha256"]:
        return None
    if changed.get("rows") != manifest["episodes"]["rows"]:
        return None
    if REQUESTS not in (pc.get("left_out") or []):
        return None
    if set(changed.get("fields_set_to_null") or []) != {"request", "request_source", "public.request"}:
        return None
    if (folder / REQUESTS).exists() or (folder / "truth" / "episodes" / manifest["split"] / "requests").exists():
        return None
    ep_path = folder / ep_rel
    if not ep_path.is_file():
        return None
    try:
        rows = [json.loads(line) for line in jsonl_lines(ep_path.read_text(encoding="utf-8")) if line.strip()]
    except (OSError, ValueError):
        return None
    if len(rows) != manifest["episodes"]["rows"]:
        return None
    for r in rows:
        pub = r.get("public")
        if (not isinstance(r, dict) or r.get("request") is not None or r.get("request_source") is not None
                or not isinstance(pub, dict) or "request" not in pub or pub.get("request") is not None):
            return None
    return rows


def hub_path(dataset: dict, rel: str) -> str:
    """Where the Hub dataset holds a store file it holds (``HUB_MAPS``: a map), at the area's Hub tag:
    ``data/<config>/<area>/<L>.png`` of ``dataset`` (a manifest's: its config and area)."""
    return f"data/{dataset['config']}/{dataset['area']}/{HUB_MAPS[rel]}"


def archive_path(config: str, dataset_area: str, rel: str) -> str:
    """A store file's path in a full MapLadder archive, and a truth file's in the truth dataset (owner decision O51):
    ``data/<config>/<area>/`` and its ``FILE_RULES`` path."""
    return f"data/{config}/{dataset_area}/{FILE_RULES[rel]}"


def archive_of(manifest: dict, machine, given=None) -> Optional[Path]:
    """The full MapLadder archive an area's truth is copied from: ``given`` (``--dataset``), else the machine profile's
    ``mapladder_archives`` entry for the manifest's version; None when neither names one."""
    if given is not None:
        return Path(given)
    return machine.mapladder_archives.get(manifest["dataset"]["version"])


def prepare_problems(area: str, machine=None, archive=None, manifest: Optional[dict] = None) -> List[str]:
    """What ``./mapnav area prepare <A>`` still needs on this machine, one line each ([]: nothing): the access token of
    the private Hub datasets in ``HF_TOKEN`` (the area's maps and truth come from there, owner decisions O48, O51), the
    full MapLadder archive of the manifest's version when the area pins no files yet (a new area's pins come from it:
    ``archive``, else the profile's ``mapladder_archives``) or ``archive`` names one (``--dataset``), and the store of
    the area's split (``store_dir``). ``./mapnav machine`` shows them for every MapLadder area."""
    from .machine import HF_TOKEN_ENV
    machine = machine if machine is not None else current_machine()
    manifest = manifest if manifest is not None else read_manifest(area, pinned=False)
    version = manifest["dataset"]["version"]
    out = []
    if not is_unified_hub(manifest["split"]) and not machine.hf_token():
        out.append(f"the maps and truth of {area} come from the private Hub datasets {HUB_REPO} and {HUB_TRUTH_REPO}, "
                   f"and their access token is not in the {HF_TOKEN_ENV} environment variable (owner decisions O48, "
                   "O51: never in a file)")
    if archive is not None or not manifest["files"]:     # --dataset names one; a new area's pins come from one
        folder = archive_of(manifest, machine, archive)
        if folder is None:
            out.append(f"{area} pins no files yet, and a new area's pins come from the full MapLadder {version} "
                       f"archive: none is named (give --dataset ARCHIVE, or name it in the machine profile's "
                       f"mapladder_archives, {{\"{version}\": <its folder>}})")
        elif not folder.is_dir():
            out.append(f"the MapLadder {version} archive {folder} does not exist")
    try:
        store_dir(manifest["split"], machine)
    except AreaRefused as exc:
        out.append(str(exc))
    return out


def area_frame(spec: dict, area: str) -> dict:
    """The out-of-area rule's frame of an area spec (``mapnav_eval.provenance.parse_area_frame``'s ``frame_carla``
    form: the spec's frame is in the Isaac frame, so its transform is the identity)."""
    from mapnav_eval.provenance import DEFAULT_AREA_MARGIN_M
    f = spec["frame"]
    x0, y0, side = float(f["x0"]), float(f["y0"]), float(f["extent_m"])
    if spec["frame"].get("world_frame") != "isaac":
        raise AreaRefused(f"area {area}: its frame is in {spec['frame'].get('world_frame')!r}, not the Isaac frame")
    return {"schema_version": "mapnav.area_frame/1", "area": f"area_{area}",
            "frame_carla": {"x0": x0, "x1": x0 + side, "y0": y0, "y1": y0 + side},
            "carla_to_isaac": {"M": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]},
            "margin_m": float(DEFAULT_AREA_MARGIN_M), "rule": DERIVED[AREA_FRAME],
            "note": "frame_carla holds Isaac coordinates here: the transform is the identity"}


def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def prepare(area: str, archive=None, *, machine=None, force: bool = False, pin: bool = False) -> dict:
    """Prepare the area in its store (owner decisions O30, O48, O51): its maps downloaded from the MapLadder dataset
    (``HUB_REPO``) and its truth from the truth dataset (``HUB_TRUTH_REPO``), at the manifest's Hub tag with the access
    token from ``HF_TOKEN``, each checked against the manifest's pin; with ``archive`` (``--dataset``) its truth copied
    from that full MapLadder archive instead, each file checked against the manifest's pin and the archive's own index;
    then its derived files and its record (``AREA.json``, which says where each file came from); a test area sealed.
    Without the token, an archive it needs or the store it is refused before anything is made (``prepare_problems``).
    ``pin``: the manifest pins no files yet, so its pins (and the dataset's details) are written from the archive
    (``archive``, else the machine profile's ``mapladder_archives``), its truth copied from it and each map checked
    against its index.json. The area is built in a folder beside its own and put in its place
    only once every check has passed: a refused prepare leaves a prepared area as it was (a test area sealed), and one
    prepared again keeps its store's request file, slot fixes file (O97), given trips file and episodes (with their
    draw's record) where each still matches its pin (an approved request file or the owner's slot fixes may be this
    machine's only copy); with ``pin`` the first three only, as episodes drawn from the files it pins again are not
    theirs; and its comparison
    raster with its classes file where the raster
    is the scorer config's pin, made from the area spec the manifest pins (``area_rasters.kept_rasters``: an outdoor
    one took a GPU capture; D8). A prepare stopped
    between its two renames is put back first.
    Returns the record."""
    from mapnav_eval.provenance import parse_area_frame
    manifest = read_manifest(area, pinned=not pin)
    if pin and manifest["files"]:
        raise AreaRefused(f"the manifest of {area} pins its files already: --pin writes the pins of a new area only "
                          "(a changed pin is changed by hand, with its reason)")
    machine = machine if machine is not None else current_machine()
    lacking = prepare_problems(area, machine, archive, manifest)
    if lacking:
        raise AreaRefused("; ".join(lacking))
    ds = manifest["dataset"]
    archive = archive_of(manifest, machine, archive) if pin or archive is not None else None   # None: the Hub's truth
    if archive is None:
        version, index, config = ds["version"], {}, ds["config"]
    else:
        version, index = dataset_index(archive)
        if version != ds["version"]:
            raise AreaRefused(f"{archive} is MapLadder {version}; the manifest of {area} pins {ds['version']} (owner "
                              "decision O29)")
        entry = (index.get("areas") or {}).get(ds["area"])
        if entry is None:
            raise AreaRefused(f"MapLadder {version} has no area {ds['area']}")
        config = entry["config"]
    unified = archive is None and not pin and is_unified_hub(manifest["split"])
    hub_rev = HUB_REVISION if unified else ds["hub_tag"]
    hub_token = (machine.hf_token() or None) if unified else machine.hf_token()
    hub = {"config": config if pin else ds["config"], "area": ds["area"]}
    files, maps, truth = {}, {}, {}
    for rel in FILE_RULES:
        drel = archive_path(config, ds["area"], rel)
        listed = (index.get("files") or {}).get(drel)
        if rel in HUB_MAPS:                   # downloaded below, checked against its pin (a new area's: the index's)
            if pin and listed is None:
                raise AreaRefused(f"MapLadder {version} has no file {drel}")
            maps[rel] = {"from": drel, "path": unified_hub_path(area, rel) if unified else hub_path(hub, rel),
                         "sha256": listed["sha256"] if pin else manifest["files"][rel]["sha256"]}
            continue
        if archive is None:                   # from the truth dataset (O51) or unified public practice layout
            truth[rel] = {"from": drel,
                          "path": unified_hub_path(area, rel) if unified else archive_path(hub["config"], hub["area"], rel),
                          "sha256": manifest["files"][rel]["sha256"]}
            continue
        path = Path(archive) / drel
        if listed is None or not path.is_file():
            raise AreaRefused(f"MapLadder {version} has no file {drel}")
        digest = file_sha256(path)
        if digest != listed["sha256"]:
            raise AreaRefused(f"{path} has sha256 {digest}, the archive's index.json lists {listed['sha256']}")
        if not pin and digest != manifest["files"][rel]["sha256"]:
            raise AreaRefused(f"{path} has sha256 {digest}, the manifest of {area} pins {manifest['files'][rel]['sha256']}")
        files[rel] = {"from": drel, "sha256": digest, "bytes": path.stat().st_size}
    folder = root(area, machine, manifest)
    staging, replaced = folder.with_name(f".{folder.name}.preparing"), folder.with_name(f".{folder.name}.replaced")
    if replaced.exists() and not folder.exists():       # a prepare stopped between its two renames: the area back
        replaced.rename(folder)
        if manifest["split"] == "test":
            seal(folder)
    if folder.exists() and not force:
        raise AreaRefused(f"{folder} exists (use --force to prepare it again)")
    for left in (staging, replaced):                    # what an interrupted prepare left behind
        _remove(left)
    try:
        staging.mkdir(parents=True)
        for rel, row in files.items():
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(archive) / row["from"], staging / rel)
            if file_sha256(staging / rel) != row["sha256"]:
                raise AreaRefused(f"{Path(archive) / row['from']} changed while it was copied")
        pins = "the archive's index.json" if pin else f"the manifest of {area}"
        truth_repo = HUB_REPO if unified else HUB_TRUTH_REPO
        for rel, row in maps.items():                   # from the Hub, the token (if any) sent to the Hub's host only
            try:
                hf_download(HUB_REPO, row["path"], staging / rel, revision=hub_rev, token=hub_token,
                            sha256=row["sha256"])
            except SceneError as exc:
                raise AreaRefused(f"the map {rel} of {area} from the Hub ({HUB_REPO} at {hub_rev}, checked "
                                  f"against {pins}): {str(exc).removeprefix('refused: ')}") from None
            files[rel] = {"from": row["from"], "sha256": row["sha256"], "bytes": (staging / rel).stat().st_size}
        for rel, row in truth.items():                  # from the truth dataset (O51) or unified Hub dataset
            try:
                hf_download(truth_repo, row["path"], staging / rel, revision=hub_rev,
                            token=hub_token, sha256=row["sha256"])
            except SceneError as exc:
                raise AreaRefused(f"the truth file {rel} of {area} from the Hub ({truth_repo} at {hub_rev}, "
                                  f"checked against the manifest of {area}): "
                                  f"{str(exc).removeprefix('refused: ')}") from None
            files[rel] = {"from": row["from"], "sha256": row["sha256"], "bytes": (staging / rel).stat().st_size}
        files = {rel: files[rel] for rel in FILE_RULES}
        spec = json.loads((staging / "truth" / "area.json").read_text())
        frame = json_bytes(area_frame(spec, area))
        (staging / AREA_FRAME).write_bytes(frame)
        parse_area_frame(staging / AREA_FRAME)
        derived = {AREA_FRAME: {"sha256": hashlib.sha256(frame).hexdigest(), "bytes": len(frame),
                                "rule": DERIVED[AREA_FRAME]}}
        if not pin and derived[AREA_FRAME]["sha256"] != manifest["derived"][AREA_FRAME]["sha256"]:
            raise AreaRefused(f"{AREA_FRAME} derives to sha256 {derived[AREA_FRAME]['sha256']}, the manifest pins "
                              f"{manifest['derived'][AREA_FRAME]['sha256']}")
        if pin:
            manifest["dataset"] = {"name": DATASET_NAME, "version": version, "hub_tag": ds["hub_tag"],
                                   "area": ds["area"], "config": entry["config"],
                                   # the area's own engine where its entry names one (MapLadder 2.6.1: three areas
                                   # drawn by engine 1.7.3 in a version of engine 1.7.2), else the archive's
                                   "engine": entry.get("engine_version") or (index.get("engine") or {}).get("version"),
                                   "valid": {L: bool((entry.get("valid") or {}).get(L)) for L in LEVELS},
                                   "source_scene": entry.get("source_scene"), "license": entry.get("license")}
            manifest["files"], manifest["derived"] = files, derived
        kept = []
        for rel in (REQUESTS, SLOT_FIXES, GIVEN, *([] if pin else [episodes_rel(manifest["split"])])):  # draws put there
            pinned, old = _pin_of(rel, manifest), folder / rel
            if pinned is not None and old.is_file() and file_sha256(old) == pinned["sha256"]:
                (staging / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(old, staging / rel)
                kept.append(rel)
        if episodes_rel(manifest["split"]) in kept and (folder / draw_rel(manifest["split"])).is_file():
            shutil.copyfile(folder / draw_rel(manifest["split"]), staging / draw_rel(manifest["split"]))
        from .area_rasters import kept_rasters
        for rel in kept_rasters(area, folder, manifest):   # the comparison raster stays where it is the pinned one
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / rel, staging / rel)
            kept.append(rel)
        from . import area_floor, walls_grid
        for rel in area_floor.kept(manifest, folder):   # the free floor stays where it is the pinned one (O91)
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / rel, staging / rel)
            kept.append(rel)
        for rel in walls_grid.kept(manifest, folder):   # and the wall grid beside it (the walls rule, clean round W2)
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / rel, staging / rel)
            kept.append(rel)
        raw_manifest = manifest_bytes(manifest) if pin else manifest_path(area).read_bytes()
        hub_public_copy = None
        if unified:
            hub_area_tmp = staging / ".hub_AREA.json"
            try:
                hf_download(HUB_REPO, unified_hub_path(area, RECORD), hub_area_tmp,
                            revision=hub_rev, token=hub_token)
                hub_doc = json.loads(hub_area_tmp.read_text(encoding="utf-8"))
                if isinstance(hub_doc.get("public_copy"), dict):
                    hub_public_copy = hub_doc["public_copy"]
            except (SceneError, OSError, ValueError):
                hub_public_copy = None
            finally:
                hub_area_tmp.unlink(missing_ok=True)
            if hub_public_copy is not None and manifest.get(FREE_FLOOR_KEY):
                from . import area_floor, free_floor
                for fname in (*area_floor.FILES, free_floor.MADE):
                    frel = area_floor.floor_rel(fname)
                    if frel not in kept:
                        fsha = manifest[FREE_FLOOR_KEY]["sha256"] if fname == "free_floor.json" else None
                        try:
                            hf_download(HUB_REPO, unified_hub_path(area, frel), staging / frel,
                                        revision=hub_rev, token=hub_token, sha256=fsha)
                        except SceneError as exc:
                            raise AreaRefused(f"the free-floor file {frel} of {area} from the Hub "
                                              f"({HUB_REPO} at {hub_rev}): {str(exc).removeprefix('refused: ')}") from None
            ep_rel = episodes_rel(manifest["split"])
            if hub_public_copy is not None and ep_rel not in kept and manifest["episodes"] is not None:
                for erel in (ep_rel, draw_rel(manifest["split"])):
                    try:
                        hf_download(HUB_REPO, unified_hub_path(area, erel), staging / erel,
                                    revision=hub_rev, token=hub_token)
                    except SceneError as exc:
                        raise AreaRefused(f"the public practice file {erel} of {area} from the Hub "
                                          f"({HUB_REPO} at {hub_rev}): {str(exc).removeprefix('refused: ')}") from None
        record = {"builder": BUILDER, "area": area, "split": manifest["split"],
                  "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
                  "dataset": {"version": version, "area": ds["area"],
                              "hub": {"repo": HUB_REPO, "tag": hub_rev,
                                      "truth_repo": None if (unified or not truth) else HUB_TRUTH_REPO,
                                      **({"layout": "unified"} if unified else {})},
                              "archive": None if archive is None else str(Path(archive).absolute())},
                  "files": {rel: {"sha256": row["sha256"],
                                  **({"source": "hub", "repo": HUB_REPO, "path": maps[rel]["path"]} if rel in maps else
                                     {"source": "hub", "repo": truth_repo, "path": truth[rel]["path"]}
                                     if rel in truth else {"source": "archive", "path": row["from"]})}
                            for rel, row in files.items()},
                  "derived": {rel: row["sha256"] for rel, row in derived.items()},
                  "kept_from_before": kept,
                  "prepared_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "repo": _repo(),
                  **({"public_copy": hub_public_copy} if hub_public_copy is not None else {})}
        if unified and hub_public_copy is not None and manifest["episodes"] is not None:
            (staging / RECORD).write_text(json.dumps(record, indent=1) + "\n")
            if _public_redacted_rows(staging, manifest) is None:
                raise AreaRefused(f"the downloaded public episodes file of {area} from {HUB_REPO} failed "
                                  "redacted-null-request validation")
        (staging / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    except BaseException:
        _remove(staging)
        raise
    if pin:
        write_manifest(area, manifest)
    if folder.exists():
        unseal(folder)                                  # a read-only folder cannot be moved
        folder.rename(replaced)
    staging.rename(folder)
    _remove(replaced)
    if manifest["split"] == "test":
        seal(folder)
    return record


def _remove(folder: Path) -> None:
    """Delete a folder of the store (a sealed one unsealed first)."""
    if folder.exists():
        unseal(folder)
        shutil.rmtree(folder)


def _repo() -> dict:
    from .inputs import repo_identity
    return repo_identity()


# ----- draw ---------------------------------------------------------------------------------------------------------
def area_data(area: str, machine=None, manifest: Optional[dict] = None, stored_requests: bool = True,
              stored_fixes: bool = True, stored_given: bool = True):
    """The draw's view of a prepared area (``episode_draw.AreaData``), every file it reads checked against the
    manifest; its setting from the scorer config (``mapnav_eval.score.success_zones``). ``stored_requests`` False:
    without the store's request file (a draw that is given one); ``stored_fixes`` False: without the store's slot
    fixes file (O97; a draw that is given one). Where the manifest pins the area's closure record (``CLOSURES_KEY``),
    the draw is given its trips (``mapladder_closures.pinned_given``, the record checked against the pin); where it
    pins a given trips file (``GIVEN_KEY``, ``stored_given`` False: without it, a draw that is given one), the store's
    file, checked against the pin and holding the number of trips it pins."""
    from mapnav_eval.score import SuccessZonesError, success_zones
    from . import episode_draw, mapladder_closures, truth
    manifest = manifest if manifest is not None else read_manifest(area)
    folder = prepared_root(area, machine)

    def read(rel):
        return json.loads(checked_file(folder, rel, manifest).read_text())
    try:
        scale = success_zones(f"area_{area}")["scale"]
    except SuccessZonesError as exc:
        raise AreaRefused(str(exc)) from None
    requests, fixes = None, None
    if manifest["requests"] and stored_requests:
        requests = json.loads(checked_file(folder, REQUESTS, manifest).read_text())
    if manifest.get(SLOT_FIXES_KEY) and stored_fixes:    # the owner's fixes of single slots (O97)
        fixes = json.loads(checked_file(folder, SLOT_FIXES, manifest).read_text())
    spec, floor = read("truth/area.json"), None
    if manifest.get(FREE_FLOOR_KEY):                     # an indoor area's free floor (O91): its starts and walks
        from . import area_floor, free_floor
        try:
            floor = free_floor.read(folder, manifest[FREE_FLOOR_KEY])
        except free_floor.FloorRefused as exc:
            raise AreaRefused(f"the free floor of {area}: {exc} (./mapnav area floor {area})") from None
        stale = area_floor.truth_problems(floor, manifest, spec)
        if stale:
            raise AreaRefused(f"the free floor of {area}: {stale} (made again on purpose: free_floor set to null, "
                              f"./mapnav area floor {area} --pin)")
    walls = None
    if manifest.get(WALLS_KEY):                          # an indoor area's wall grid (the walls rule, clean round W2)
        from . import walls_grid
        try:
            walls = walls_grid.read(folder, manifest[WALLS_KEY])
        except (walls_grid.WallsRefused, OSError, KeyError, ValueError) as exc:
            raise AreaRefused(f"the wall grid of {area}: {exc}") from None
        g = floor.record["grid"] if floor is not None else {}
        if floor is None or (walls.x0, walls.y0, walls.cell) != (float(g["x0"]), float(g["y0"]), float(g["cell_m"])):
            raise AreaRefused(f"the wall grid of {area} does not lie on its free floor's grid")
    ground = None
    if manifest.get(GOAL_ZONE_KEY) and scale == "outdoor":   # an open area's ground classes (``AreaData.ground``)
        from mapnav_eval.score import band_raster_path, gt_raster, pixels_sha256
        if band_raster_path(folder / "truth/gt_graph") is not None:
            cls, frame = gt_raster(folder / "truth/gt_graph")
            ground = (cls, frame, pixels_sha256(cls))
    given = mapladder_closures.pinned_given(area, manifest)
    if manifest.get(GIVEN_KEY) and stored_given:         # the trips a study design gives the area (``GIVEN``)
        given = json.loads(checked_file(folder, GIVEN, manifest).read_text())
        if not isinstance(given, dict) or len(given.get("trips") or []) != manifest[GIVEN_KEY]["trips"]:
            raise AreaRefused(f"the given trips file of {area} holds another number of trips than its pin, "
                              f"{manifest[GIVEN_KEY]['trips']}")
    warps = {L: truth.load_warp(checked_file(folder, f"truth/{L}/warp.json", manifest)) for L in LEVELS}
    labels = {L: read(f"truth/{L}/labels.json") for L in LEVELS}
    # the drawn graphs, for each trip's drawn route in its walk budget (clean round W2 Q4), where the area pins them
    # and its manifest names a goal zone rule (the areas drawn anew in the clean round; the others keep their bytes)
    drawn = {L: read(f"truth/{L}/drawn_graph.json") for L in LEVELS
             if manifest.get(GOAL_ZONE_KEY) and f"truth/{L}/drawn_graph.json" in (manifest.get("files") or {})}
    valid = dict(manifest["dataset"]["valid"])
    drawing_of = {}
    for L in silent_levels(manifest):           # a silent level (M0^-): M0's picture frame, warp and labels
        checked_file(folder, f"maps/{L}/map.png", manifest)
        of = manifest[SILENT_KEY][L]["of"]
        warps[L], labels[L], valid[L], drawing_of[L] = warps[of], labels[of], True, of
    return episode_draw.AreaData(
        area=area, split=manifest["split"], scale=scale, dataset_area=manifest["dataset"]["area"],
        dataset={"name": manifest["dataset"]["name"], "version": manifest["dataset"]["version"]},
        spec=spec, gstar=read("truth/gt_graph/gt_graph.json"), rstar=read("truth/r_star/r_star.json"),
        warps=warps, labels=labels, valid=valid, requests=requests, floor=floor, slot_fixes=fixes,
        given=given, drawing_of=drawing_of, goal_zone=(manifest.get(GOAL_ZONE_KEY) or {}).get("rule", "footprint"),
        drawn=drawn, walls=walls, ground=ground,
        not_sound={e["slot"]: {"why": e["why"], "decision": e["decision"]} for e in manifest.get(NOT_SOUND_KEY) or []})


def request_names(data):
    """What the area's request sentences are checked against (``area_requests.Names``, O50): every label on every
    level's map, its text and its target, and the area's name."""
    from .area_requests import Names
    labels = tuple((lab.get("text", ""), lab.get("target")) for L in LEVELS
                   for lab in (data.labels.get(L) or {}).get("labels") or [])
    name = (data.spec.get("area_name") or {}).get("text") if isinstance(data.spec.get("area_name"), dict) else None
    return Names(labels=labels, area_name=name)


def goal_ids(rows: Sequence[dict]) -> List[str]:
    return sorted({r["goal"]["destination_id"] for r in rows})


def draw(area: str, *, machine=None, pin: bool = False, requests: Optional[Path] = None,
         slot_fixes: Optional[Path] = None, given_trips: Optional[Path] = None) -> Tuple[List[dict], dict]:
    """Draw the area's episodes into its store (``episode_draw.draw``), checked against the manifest's pin; ``pin``:
    the manifest pins no episodes yet, so the draw pins them (with a development area's summary). ``requests``: a
    request file (``area_requests``), checked against the draw's goals and placed in the store: with ``pin`` a new
    one, which the manifest then pins, and the episodes, which carry its sentences once it names the owner's approval,
    are pinned again, each the pinned episode but for its request sentence; without ``pin`` the request file the
    manifest pins (its sha256), placed in a store that lacks it (another machine, or an area prepared again).
    ``slot_fixes``: the owner's fixes of single slots (O97, ``episode_draw.fix_slots``), placed in the store: with
    ``pin`` a new file, whose episodes are pinned anew (so the manifest must pin none: set to null on purpose) and
    which the manifest then pins; without ``pin`` the file the manifest pins (its sha256), placed in a store that
    lacks it. ``given_trips``: the trips a study design gives the area beyond the policy's six slots
    (``episode_draw.GIVEN_SCHEMA``, its area the repository's id; ``episode_draw.given_rows``: each a candidate of the
    policy, its slot after the policy's, its rows built by the policy's own code), placed in the store like the slot
    fixes: with ``pin`` a new file, whose episodes are pinned anew and which the manifest then pins (its sha256 and its
    number of trips; a test area's trips stay in its sealed store, O24); without ``pin`` the pinned file. Nothing is
    written before every check has passed. Returns (rows, record)."""
    import dataclasses
    from . import area_requests, episode_draw
    manifest = read_manifest(area)
    folder = prepared_root(area, machine)
    data = area_data(area, machine, manifest, stored_requests=requests is None, stored_fixes=slot_fixes is None,
                     stored_given=given_trips is None)
    raw_requests, pinned_rows, raw_fixes, raw_given = None, None, None, None
    repin = pin and requests is not None
    # slot fixes that take a goal off the area's routes, with the request file without that goal's sentence (each
    # alone is refused: the old fix names the goal, the old file names a goal no route has): both pinned at once,
    # the episodes drawn anew (so the manifest must pin none), the file checked against the new draw's goals
    together = repin and slot_fixes is not None and manifest["episodes"] is None and given_trips is None
    if given_trips is not None:
        if pin and (repin or slot_fixes is not None):
            raise AreaRefused("--pin pins a request file over the pinned episodes (--requests), slot fixes "
                              "(--slot-fixes) or given trips (--given-trips) with episodes drawn anew: one at a time")
        if manifest.get(CLOSURES_KEY):
            raise AreaRefused(f"the manifest of {area} pins a closure record, which gives its trips: an area takes "
                              "its given trips from one record")
        try:
            raw_given = Path(given_trips).read_bytes()
        except OSError as exc:
            raise AreaRefused(f"the given trips file {given_trips} cannot be read: {exc.strerror or exc}") from None
        got, want = hashlib.sha256(raw_given).hexdigest(), (manifest.get(GIVEN_KEY) or {}).get("sha256")
        if not pin and got != want:
            raise AreaRefused(f"{given_trips} has sha256 {got}, the manifest of {area} pins {want or 'no given trips'}: "
                              "without --pin, --given-trips places the pinned given trips file (a new one is pinned "
                              "with --pin)")
        if pin and manifest["episodes"] is not None:
            raise AreaRefused(f"the manifest of {area} pins its episodes, and given trips add to them: they are "
                              "pinned again on purpose (episodes set to null, then draw with --pin --given-trips FILE)")
        try:
            given_doc = json.loads(raw_given)
        except ValueError as exc:
            raise AreaRefused(f"{given_trips} is not JSON: {exc}") from None
        problems = episode_draw.given_problems(given_doc, area)
        if problems:
            raise AreaRefused(f"the given trips file {given_trips}: " + "; ".join(problems))
        data = dataclasses.replace(data, given=given_doc)
    if slot_fixes is not None:
        if repin and not together:
            raise AreaRefused("--pin pins either a request file over the pinned episodes (--requests) or slot fixes "
                              "with episodes drawn anew (--slot-fixes): one at a time")
        try:
            raw_fixes = Path(slot_fixes).read_bytes()
        except OSError as exc:
            raise AreaRefused(f"the slot fixes file {slot_fixes} cannot be read: {exc.strerror or exc}") from None
        got, want = hashlib.sha256(raw_fixes).hexdigest(), (manifest.get(SLOT_FIXES_KEY) or {}).get("sha256")
        if not pin and got != want:
            raise AreaRefused(f"{slot_fixes} has sha256 {got}, the manifest of {area} pins {want or 'no slot fixes'}: "
                              "without --pin, --slot-fixes places the pinned slot fixes file (a new one is pinned with "
                              "--pin)")
        if pin and manifest["episodes"] is not None:
            raise AreaRefused(f"the manifest of {area} pins its episodes, and slot fixes change them: they are pinned "
                              "again on purpose (episodes set to null, then draw with --pin --slot-fixes FILE)")
        try:
            fixes = json.loads(raw_fixes)
        except ValueError as exc:
            raise AreaRefused(f"{slot_fixes} is not JSON: {exc}") from None
        problems = episode_draw.slot_fix_problems(fixes, area)
        if problems:
            raise AreaRefused(f"the slot fixes file {slot_fixes}: " + "; ".join(problems))
        data = dataclasses.replace(data, slot_fixes=fixes)
    try:
        if requests is not None:
            try:
                raw_requests = Path(requests).read_bytes()
            except OSError as exc:
                raise AreaRefused(f"the request file {requests} cannot be read: {exc.strerror or exc}") from None
            got, want = hashlib.sha256(raw_requests).hexdigest(), (manifest["requests"] or {}).get("sha256")
            if not pin and got != want:
                raise AreaRefused(f"{requests} has sha256 {got}, the manifest of {area} pins "
                                  f"{want or 'no request file'}: without --pin, --requests places the pinned request "
                                  "file (a new one is pinned with --pin)")
            if repin and manifest["episodes"] is None and not together:
                raise AreaRefused(f"the manifest of {area} pins no episodes yet: draw with --pin first (a request file "
                                  "is drafted for the pinned goals)")
            try:
                doc = json.loads(raw_requests)
            except ValueError as exc:
                raise AreaRefused(f"{requests} is not JSON: {exc}") from None
            goals, _ = episode_draw.draw(dataclasses.replace(data, requests=None))
            problems = area_requests.check_file(doc, goal_ids(goals), request_names(data), area)
            if problems:
                raise AreaRefused(f"the request file {requests}: " + "; ".join(problems))
            if repin and not together:
                pinned_rows = _pinned_rows(area, manifest, folder, goals)
            data = dataclasses.replace(data, requests=doc)
        rows, record = episode_draw.draw(data)
    except episode_draw.DrawRefused as exc:
        raise AreaRefused(str(exc)) from None
    if data.requests is not None and raw_requests is None:          # the pinned request file, checked again
        problems = area_requests.check_file(data.requests, goal_ids(rows), request_names(data), area)
        if problems:
            raise AreaRefused(f"the request file of {area}: " + "; ".join(problems))
    if repin and not together \
            and episode_draw.rows_bytes(but_requests(rows)) != episode_draw.rows_bytes(but_requests(pinned_rows)):
        raise AreaRefused(f"the draw with {requests} changes the pinned episodes of {area} beyond their request "
                          "sentences (the generator or the area's files changed since they were pinned): the episodes "
                          "are re-pinned on purpose by setting episodes to null and drawing with --pin")
    raw = episode_draw.rows_bytes(rows)
    digest = hashlib.sha256(raw).hexdigest()
    pinned = None if repin else manifest["episodes"]
    if pinned is not None and pinned["sha256"] != digest:
        raise AreaRefused(f"the draw gives episodes of sha256 {digest}, the manifest of {area} pins {pinned['sha256']} "
                          "(the generator or the area's files changed: re-pin on purpose by setting episodes to null "
                          "and drawing with --pin)")
    if pinned is None and not pin:
        raise AreaRefused(f"the manifest of {area} pins no episodes yet: draw with --pin")
    if raw_requests is not None:
        _write(folder, REQUESTS, raw_requests, manifest["split"])
    if raw_fixes is not None:
        _write(folder, SLOT_FIXES, raw_fixes, manifest["split"])
    if raw_given is not None:
        _write(folder, GIVEN, raw_given, manifest["split"])
    if repin:
        manifest["requests"] = {"sha256": hashlib.sha256(raw_requests).hexdigest(),
                                "approved": (data.requests.get("approved") or {}).get("decision")}
    if pin and raw_fixes is not None:
        manifest[SLOT_FIXES_KEY] = {"sha256": hashlib.sha256(raw_fixes).hexdigest()}
    if pin and raw_given is not None:
        manifest[GIVEN_KEY] = {"sha256": hashlib.sha256(raw_given).hexdigest(), "trips": len(data.given["trips"])}
    _write(folder, episodes_rel(manifest["split"]), raw, manifest["split"])
    _write(folder, draw_rel(manifest["split"]), json_bytes(record), manifest["split"])
    if pinned is None:
        manifest["episodes"] = {"file": episodes_rel(manifest["split"]), "sha256": digest, "rows": len(rows),
                                "generator": episode_draw.GENERATOR, "seed": episode_draw.SEED}
        if manifest["split"] == "dev":
            manifest["episodes"]["summary"] = episode_draw.summary(rows)
        write_manifest(area, manifest)
    return rows, record


def but_requests(rows: Sequence[dict]) -> List[dict]:
    """Rows with their request sentences taken out (``request``, ``request_source``, ``public.request``)."""
    out = []
    for r in rows:
        r = copy.deepcopy(r)
        r["request"] = r["request_source"] = None
        r["public"] = {**(r.get("public") or {}), "request": None}
        out.append(r)
    return out


def _pinned_rows(area: str, manifest: dict, folder: Path, goals: Sequence[dict]) -> List[dict]:
    """The area's pinned episode rows: its store's file when it holds them as pinned, else the draw without a request
    file (``goals``) when that gives them; refused otherwise."""
    from . import episode_draw
    path = folder / episodes_rel(manifest["split"])
    if path.is_file() and file_sha256(path) == manifest["episodes"]["sha256"]:
        return [json.loads(line) for line in jsonl_lines(path.read_text()) if line.strip()]
    if hashlib.sha256(episode_draw.rows_bytes(goals)).hexdigest() == manifest["episodes"]["sha256"]:
        return list(goals)
    raise AreaRefused(f"this machine's store does not hold the pinned episodes of {area}, and the draw without a "
                      f"request file does not give them: {remedy(episodes_rel(manifest['split']), manifest)} first")


def _write(folder: Path, rel: str, raw: bytes, split: str) -> None:
    """Write a file into an area's folder (a sealed test area is unsealed for it, then sealed again)."""
    if split == "test":
        unseal(folder)
    try:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(raw)
    finally:
        if split == "test":
            seal(folder)


def redesign(area: str, machine=None, *, pin: bool = False, level: Optional[str] = None) -> dict:
    """``./mapnav area redesign <A> [--pin] [--level L]`` (``mapladder_redesign``): with ``pin``, each redesigned
    level (``level``: that one) the manifest pins none of yet is made from the store's scene inputs, checked (T1, T2),
    written into the store and pinned (``redesign_levels``; its parse named null under ``parses``); without, each
    pinned level is made again into this machine's store, refused unless it is the pinned bytes. Prints counts,
    checks and pins only, never a label's text."""
    from . import mapladder_redesign as mr
    manifest = read_manifest(area)
    folder = root(area, machine, manifest)
    pinned = manifest.get(REDESIGN_KEY) or {}
    out = {"area": area, "levels": {}}
    try:
        if pin:
            todo = [level] if level else [L for L in mr.REDESIGNS if L not in pinned]
            again = [L for L in todo if L in pinned]
            if again:
                raise AreaRefused(f"area {area} pins {again} already: make it again without --pin (or set "
                                  f"{REDESIGN_KEY}.<level> to null on purpose to pin it anew)")
            if not todo:
                raise AreaRefused(f"area {area} pins every redesigned level already ({sorted(pinned)})")
            blocks = {}
            for L in todo:
                assets, record = mr.make_assets(L, folder, manifest)
                png = assets["png"]
                blocks[L] = (assets, mr.pin_block(L, png, record, mr.pin_keys(L, manifest)))
            for L, (assets, block) in blocks.items():
                (rel,) = mr.files_of(L)
                _write(folder, rel, assets["png"], manifest["split"])
                if L == "L0B":
                    _write(folder, f"maps/{L}/map.svg", assets["svg"], manifest["split"])
                manifest.setdefault(REDESIGN_KEY, {})[L] = block
                manifest["parses"][L] = None
                out["levels"][L] = {"pinned": True, "sha256": block["files"][rel]["sha256"],
                                    "redesign": block["redesign"]}
            write_manifest(area, manifest)
        else:
            if level:
                raise AreaRefused("--level names the level to pin (with --pin)")
            for L in mr.levels_of(manifest):
                png = mr.made_again(area, L, folder, manifest)
                (rel,) = mr.files_of(L)
                if not (folder / rel).is_file() or file_sha256(folder / rel) != hashlib.sha256(png).hexdigest():
                    _write(folder, rel, png, manifest["split"])
                out["levels"][L] = {"pinned": False, "sha256": hashlib.sha256(png).hexdigest(), "in_store": True}
    except mr.RedesignRefused as exc:
        raise AreaRefused(str(exc)) from None
    return out


def read_rows(area: str, machine=None) -> List[dict]:
    manifest = read_manifest(area)
    if manifest["episodes"] is None:
        raise AreaRefused(f"the manifest of {area} pins no episodes yet: ./mapnav area draw {area} --pin")
    path = checked_file(prepared_root(area, machine), episodes_rel(manifest["split"]), manifest)
    return [json.loads(line) for line in jsonl_lines(path.read_text()) if line.strip()]


# ----- check --------------------------------------------------------------------------------------------------------
PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"


def check(area: str, machine=None) -> List[Tuple[str, str, str]]:
    """Every check of a MapLadder area: [(PASS | FAIL | PENDING, check, detail)]. A PENDING line names what the area
    still waits for (its request sentences, its comparison raster: the scorer config's pins and this machine's raster,
    this machine's Isaac stage, its maps' parses), also for an area not prepared on this machine (``waits_for``); a
    FAIL is a broken area."""
    from . import episode_checks, episode_draw
    from mapnav_eval.score import SuccessZonesError, success_zones
    out: List[Tuple[str, str, str]] = []

    def line(ok, name, detail):
        out.append((PASS if ok else FAIL, name, detail))
    try:
        manifest = read_manifest(area)
    except AreaRefused as exc:
        return [(FAIL, "manifest", str(exc))]
    line(True, "manifest", f"{shown(manifest_path(area))}: {manifest['split']} area, "
                           f"MapLadder {manifest['dataset']['version']} {manifest['dataset']['area']}")
    suite = "indoor" if str(manifest["dataset"]["config"]).startswith("indoor") else "outdoor"
    try:
        zones = success_zones(f"area_{area}")
        line(zones["scale"] == suite, "success zones", f"the scorer config names {zones['scale']} for area_{area}; "
             f"its dataset config {manifest['dataset']['config']} is {suite}")
    except SuccessZonesError as exc:
        line(False, "success zones", str(exc))
    invalid = [L for L in LEVELS if not manifest["dataset"]["valid"].get(L)]
    line(not invalid, "valid at every level", "every level valid in the dataset" if not invalid else f"invalid: {invalid}")
    try:
        folder = prepared_root(area, machine)
    except AreaRefused as exc:
        line(False, "store", str(exc))
        return out + waits_for(area, manifest, machine)       # what it waits for still, told without its store
    detail = f"{folder} ({STORE_KEYS[manifest['split']]}, outside every checkout)"
    if manifest["split"] == "test":
        open_ = writable(folder)
        line(not open_, "store", detail + ("; sealed: every file and folder read only" if not open_ else
                                          f"; not sealed: {open_[:5]} may be written"))
    else:
        line(True, "store", detail)
    bad = []
    silent_files = [f"maps/{L}/map.png" for L in (*silent_levels(manifest), *redesign_levels(manifest))]
    silent_files += marks_files(manifest) + georef_files(manifest)
    for rel in [*FILE_RULES, *DERIVED, *silent_files]:
        try:
            checked_file(folder, rel, manifest)
        except AreaRefused as exc:
            bad.append(str(exc))
    line(not bad, "files as pinned", f"{len(FILE_RULES) + len(DERIVED) + len(silent_files)} files match the "
         "manifest's sha256" if not bad else "; ".join(bad[:3]))
    if bad:
        return out
    if manifest["episodes"] is None:
        line(False, "episodes", f"the manifest pins no episodes: ./mapnav area draw {area} --pin")
        return out
    public_redacted = False
    try:
        rows = read_rows(area, machine)
        line(True, "episodes as pinned", f"{len(rows)} rows, sha256 {manifest['episodes']['sha256'][:12]}...")
    except AreaRefused as exc:
        redacted = _public_redacted_rows(folder, manifest)
        if redacted is None:
            line(False, "episodes as pinned", str(exc))
            return out
        rows = redacted
        public_redacted = True
    try:
        data = area_data(area, machine, manifest, stored_requests=not public_redacted)
    except AreaRefused as exc:
        if public_redacted:
            line(False, "episodes as pinned", f"public redacted copy failed verification: {exc}")
        line(False, "the area's data", str(exc))
        return out
    try:
        again, _ = episode_draw.draw(data)
        if public_redacted:
            same = episode_draw.rows_bytes(but_requests(again)) == episode_draw.rows_bytes(but_requests(rows))
            ep_sha = file_sha256(folder / episodes_rel(manifest["split"]))
            line(same, "episodes as pinned",
                 f"{len(rows)} rows (public copy: request fields null, no {REQUESTS}; "
                 f"non-request fields match redraw of pinned files; sha256 {ep_sha[:12]}..., "
                 f"full pin {manifest['episodes']['sha256'][:12]}...)" if same else
                 "public redacted copy differs from redraw of pinned files beyond request fields")
            if not same:
                return out
        else:
            same = episode_draw.rows_bytes(again) == episode_draw.rows_bytes(rows)
        fixes = (data.slot_fixes or {}).get("fixes") or []
        fixed, shifted = len(fixes), sum(1 for f in fixes if f.get(episode_draw.SLOT_FIX_SHIFT))
        given_n = len((data.given or {}).get("trips") or []) if manifest.get(GIVEN_KEY) else 0
        draw_msg = ("this checkout's generator draws the same non-request bytes (public copy: request fields null)"
                    if public_redacted else "this checkout's generator draws the same bytes")
        line(same, "the draw again", draw_msg + (
            f", with the owner's slot fixes ({fixed} of 6 slots, O97"
            + (f"; {shifted} with a start shift, O101" if shifted else "") + ")" if fixed else "")
            + (f", with its {given_n} given trips ({GIVEN})" if given_n else "") if same else
             "this checkout's generator draws other episodes than the pinned ones (the libraries here: "
             f"{episode_draw.libraries()}; the pinning draw's are in its draw.json)")
    except episode_draw.DrawRefused as exc:
        if public_redacted:
            line(False, "episodes as pinned", f"public redacted copy failed redraw check: {exc}")
            return out
        line(False, "the draw again", str(exc))
    for name, ok, detail in episode_checks.run_all(rows, data, folder / "truth" / "gt_graph"):
        line(ok, name, detail)
    status, detail = episode_checks.requests_status(rows, data, request_names(data))
    out.append((status, "request sentences", detail))
    return out + waits_for(area, manifest, machine, folder)


def waits_for(area: str, manifest: dict, machine=None, folder: Optional[Path] = None) -> List[Tuple[str, str, str]]:
    """The check's lines of what the area waits for beside its episodes: its comparison raster (the scorer config's
    pins and this machine's area spec and stage against them; with ``folder``, the store's raster and out-of-area frame
    too: ``area_rasters.comparison_status``), an indoor area's free floor (``area_floor.status``, O91),
    this machine's Isaac stage and its maps' parses, each PASS, FAIL or PENDING. ``folder`` None (the area not
    prepared on this machine): its request sentences too, as far as its manifest tells (no request file pinned, or one
    not approved), its comparison pins alone, and its parses only while some are not made (their pinned entries are
    checked against the store's maps)."""
    from . import episode_checks
    from .area_rasters import comparison_status
    out: List[Tuple[str, str, str]] = []
    requests = manifest["requests"]
    if folder is None and requests is None:
        out.append((PENDING, "request sentences", episode_checks.NO_REQUEST_FILE))
    elif folder is None and not requests.get("approved"):
        out.append((PENDING, "request sentences", "the manifest pins a request file the owner has not approved yet "
                                                  "(owner decision O27)"))
    machine = machine if machine is not None else current_machine()
    status, detail = comparison_status(area, manifest, folder, machine)
    out.append((status, "comparison scoring", detail))
    from .area_floor import status as floor_status
    out += floor_status(area, manifest, folder, machine)        # an indoor area's free floor (O91)
    stage, why = machine.area_stage(area)
    if stage is None:
        out.append((PENDING, "Isaac stage", f"this machine has no Isaac stage of {area}: {why}; or name one as "
                                            f"area_manifests.{area} in the machine profile"))
    else:
        named = f"area_manifests.{area}" if area in machine.area_manifests else f"the scene {manifest['scene']}"
        out.append((PASS if stage.exists() else FAIL, "Isaac stage",
                    f"{named}: {stage}" + ("" if stage.exists() else " does not exist")))
    levels = levels_of(manifest)
    parsed = [L for L in levels if manifest["parses"][L] is not None]
    if len(parsed) == len(levels) and folder is not None:
        problems = _parse_problems(area, manifest, folder, machine, levels)
        out.append((FAIL if problems else PASS, "map parses", "; ".join(problems) if problems else
                    "every level's parse is in the parse cache as pinned"))
    elif len(parsed) < len(levels):
        maps = f"{folder}/maps/<L>/map.png" if folder is not None else "<the area's store>/maps/<L>/map.png"
        out.append((PENDING, "map parses", f"not parsed yet: {[L for L in levels if L not in parsed]} (./mapnav "
                                           f"parse-map --map {maps}, then name each entry under parses in the "
                                           "manifest)"))
    other = other_step_pins(area, manifest, [L for L in levels if L in parsed])
    if other:
        out.append((PENDING, "parse step", "; ".join(other) + ": the evaluation side places the pinned parse, and a "
                    "harness that reads no parse runs; a run whose method reads a parse reads the parse step's entry "
                    "and is refused before it starts while that entry is missing or another topology than the pin "
                    "(READING_MISMATCH); pin the parse step's entry to run one"))
    return out


def _parse_problems(area: str, manifest: dict, folder: Path, machine=None,
                    levels: Sequence[str] = LEVELS) -> List[str]:
    from mapnav_toolkit.map_parse import entry_errors
    out = []
    for L in levels:
        files = level_files(area, L, machine)
        if not files["parse"].is_file():
            out.append(f"{L}: no parse cache entry {manifest['parses'][L]['key']}")
            continue
        out += [f"{L}: {e}" for e in entry_errors(files["parse"].parent)]
        if file_sha256(files["parse"]) != manifest["parses"][L]["topology_sha256"]:
            out.append(f"{L}: its parse is not the pinned one")
        key = json.loads(files["parse_record"].read_text()).get("key") or {}
        if key.get("map_image_sha256") != file_sha256(folder / "maps" / L / "map.png"):
            out.append(f"{L}: its parse was made from another map")
    return out


def other_step_pins(area: str, manifest: dict, levels: Sequence[str] = LEVELS) -> List[str]:
    """The levels whose pinned parse is not the parse step's key for the level's pinned map (round 3, R), each in
    words; [] when every pin is the parse step's. Reported by ``./mapnav area check`` (``waits_for``), never a refusal
    of the area: the evaluation side places the pinned parse whatever step made it, and a harness that reads no parse
    (the reference bounds, MapGPT) runs there as before; a run whose method reads a parse reads the parse step's entry
    (``designs.planned_reading``), so it is refused before it starts when that entry is missing or another topology
    than the pin (``episode.pre_run_reading_problem``, READING_MISMATCH)."""
    from mapnav_toolkit.map_parse import PARSE_STEP, ParseKey
    out = []
    for L in levels:
        pin, map_pin = manifest["parses"].get(L), _pin_of(f"maps/{L}/map.png", manifest)
        if pin is None or map_pin is None:
            continue
        step_key = ParseKey.of(map_pin["sha256"], PARSE_STEP).id
        if pin["key"] != step_key:
            out.append(f"{L}: its pinned parse {pin['key'][:12]} is not the parse step's {step_key[:12]} "
                       f"({PARSE_STEP.reader})")
    return out


# ----- the command ------------------------------------------------------------------------------------------------
COMMAND = "area"


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND)
    s = p.add_subparsers(dest="area_command", required=True)
    q = s.add_parser("prepare")
    q.add_argument("area")
    q.add_argument("--dataset", metavar="ARCHIVE")       # the truth from it, not the Hub; --pin: else the profile's
                                                         # mapladder_archives of the manifest's version
    q.add_argument("--pin", action="store_true")
    q.add_argument("--force", action="store_true")
    q.add_argument("--machine")
    q = s.add_parser("draw")
    q.add_argument("area")
    q.add_argument("--pin", action="store_true")
    q.add_argument("--requests", metavar="FILE")
    q.add_argument("--slot-fixes", metavar="FILE")       # the owner's fixes of single slots (O97)
    q.add_argument("--given-trips", metavar="FILE")      # the trips a study design gives the area (GIVEN)
    q.add_argument("--machine")
    q = s.add_parser("check")
    q.add_argument("area")
    q.add_argument("--json", action="store_true")
    q.add_argument("--machine")
    q = s.add_parser("places")                          # a BIM floor's places from a places file (fw-31, bim_units)
    q.add_argument("area")
    q.add_argument("--from", dest="from_file", metavar="FILE", required=True)
    q.add_argument("--origin", metavar="TEXT")           # with --pin: who produced the file, how it came here
    q.add_argument("--pin", action="store_true")
    q.add_argument("--machine")
    q = s.add_parser("number")                          # a BIM floor's numbered plan, M0 (fw-53 (3), bim_numbered)
    q.add_argument("area")
    q.add_argument("--pin", action="store_true")
    q.add_argument("--draft-requests", metavar="FILE")  # its request sentences, by rule from M0's labels (bim_requests)
    q.add_argument("--machine")
    q = s.add_parser("plates")                          # a BIM floor's number plates (fw-53 (4), bim_plates)
    q.add_argument("area")
    q.add_argument("--pin", action="store_true")
    q.add_argument("--worlds", metavar="W0,RUNG,...")    # with --pin: the worlds that carry the plates
    q.add_argument("--height-m", type=float, metavar="METRES")   # with --pin: the boards' height (default: eye height)
    q.add_argument("--edits", metavar="FILE")            # with --pin: edited worlds to pin beside the pinned (bim_edits)
    q.add_argument("--machine")
    q = s.add_parser("closures")                        # closure trips (RQ3): a BIM floor's (fw-57, bim_closures), a
    q.add_argument("area")                              # MapLadder area's (fw-62, mapladder_closures)
    q.add_argument("--from", dest="source", metavar="FILE")     # with --pin: the draft record
    q.add_argument("--pin", action="store_true")
    q.add_argument("--measure", action="store_true")    # a BIM floor's: each trip's L* in its two worlds
    q.add_argument("--workers", type=int, default=6)    # a MapLadder area's: its closures' floors made at once
    q.add_argument("--machine")
    q = s.add_parser("updated")                         # a BIM floor's updated plans (P1, fw-60, bim_updated)
    q.add_argument("area")
    q.add_argument("--from", dest="source", metavar="DIR", required=True)    # the generator's pictures, records
    q.add_argument("--pin", action="store_true")
    q.add_argument("--generator", metavar="PATH", action="append")   # with --pin: its files (a folder: each)
    q.add_argument("--approved", metavar="O<n>@<date>")   # with --pin: the owner's yes on the pictures (O27)
    q.add_argument("--machine")
    q = s.add_parser("rungs")                           # a BIM area's world ladders (P26 part B, bim_rungs)
    q.add_argument("area")
    q.add_argument("--pin", action="store_true")
    q.add_argument("--install", action="store_true")
    q.add_argument("--truth", action="store_true")
    q.add_argument("--gc", action="store_true")         # the store's files no pin names (removed with --force)
    q.add_argument("--dataset", metavar="COPY")
    q.add_argument("--ladder", choices=("construction", "earthquake"))
    q.add_argument("--only", metavar="RUNG,...")
    q.add_argument("--force", action="store_true")
    q.add_argument("--machine")
    q = s.add_parser("redesign")                        # a redesigned level (M3^A O114, M0^B O115): mapladder_redesign
    q.add_argument("area")
    q.add_argument("--pin", action="store_true")
    q.add_argument("--level", choices=("L3A", "L0B"))   # with --pin: the one level to pin (default: every one)
    q.add_argument("--machine")
    q = s.add_parser("floor")                           # an indoor area's free floor (O91): area_floor
    q.add_argument("area")
    q.add_argument("--pin", action="store_true")
    q.add_argument("--machine")
    q = s.add_parser("rasters")                         # the comparison rasters (D8): area_rasters
    q.add_argument("area")
    q.add_argument("--dataset", metavar="ARCHIVE")       # the frame's capture from it; else the profile's archive
    q.add_argument("--pin", action="store_true")         # write the scorer config's pins of the area
    q.add_argument("--wait-gpu", nargs="?", type=float, const=-1.0, default=0.0, metavar="SECONDS")  # an outdoor
    # capture's wait for the GPU lock: 0 refuses at once when it is held, bare waits as long as it takes
    q.add_argument("--machine")
    q = s.add_parser("drawn-text")                      # the drawn reader's exact text of every level (W7): drawn_text
    q.add_argument("area")
    q.add_argument("--georefs", metavar="ROOT", action="append")  # engine outputs holding the georefs (else the store's)
    q.add_argument("--marks", metavar="ROOT")            # a folder of area_<A>/truth/<L>/marks.json (else the store's;
    # marks from elsewhere are made and checked, never entered)
    q.add_argument("--write", action="store_true")       # enter the texts into the parse cache (else: made and checked)
    q.add_argument("--pin", action="store_true")         # with --write: name them in the manifest's drawn_parses
    q.add_argument("--levels", metavar="L0,L1", type=lambda v: [x for x in v.split(",") if x])  # only these levels
    # (their pins join the manifest's others; each level is held to its own pins)
    q.add_argument("--machine")
    q = s.add_parser("upload-truth")                    # the dataset owner's: a version's truth to its Hub dataset
    q.add_argument("--dataset", metavar="ARCHIVE", required=True)
    q.add_argument("--commit", action="store_true")      # without it: what the upload holds, and nothing is sent
    q.add_argument("--machine")


def run(args, machine) -> int:
    from .exits import EXIT_FAILED, EXIT_OK, say_refused
    try:
        if args.area_command == "prepare":
            record = prepare(args.area, Path(args.dataset) if args.dataset else None, machine=machine,
                             force=args.force, pin=args.pin)
            print(json.dumps({k: record[k] for k in ("area", "split", "dataset", "manifest_sha256")}
                             | {"files": len(record["files"]) + len(record["derived"]),
                                "store": str(root(args.area, machine))}, indent=2))
            return EXIT_OK
        if args.area_command == "draw":
            rows, record = draw(args.area, machine=machine, pin=args.pin,
                                requests=Path(args.requests) if args.requests else None,
                                slot_fixes=Path(args.slot_fixes) if args.slot_fixes else None,
                                given_trips=Path(args.given_trips) if args.given_trips else None)
            manifest = read_manifest(args.area)
            print(f"area {args.area}: {len(rows)} rows ({len(rows) // len(LEVELS)} episodes x {len(LEVELS)} levels), "
                  f"sha256 {manifest['episodes']['sha256']}")
            if manifest["split"] == "dev":
                for line in manifest["episodes"]["summary"]:
                    print("  " + json.dumps(line, ensure_ascii=False))
            else:
                print(f"  a test area: its episodes and the draw's record are in {root(args.area, machine)} only")
            return EXIT_OK
        if args.area_command == "floor":
            from . import area_floor
            print(json.dumps(area_floor.make(args.area, machine, pin=args.pin), indent=2))
            return EXIT_OK
        if args.area_command == "drawn-text":
            from . import drawn_text
            if args.pin and not args.write:
                raise AreaRefused("--pin names the entries --write enters: give both")
            made = drawn_text.area_texts(args.area, machine, roots=args.georefs, marks_root=args.marks, write=args.write,
                                         pin=args.pin, levels=args.levels)
            print(json.dumps(made, indent=2))
            return EXIT_OK if not any("problems" in v for v in made.values()) else EXIT_FAILED
        if args.area_command == "redesign":
            print(json.dumps(redesign(args.area, machine, pin=args.pin, level=args.level), indent=2))
            return EXIT_OK
        if args.area_command == "rasters":
            from . import area_rasters
            from .scenes_cli import gpu_hold
            wait = None if args.wait_gpu < 0 else args.wait_gpu
            made = area_rasters.make(args.area, machine, archive=Path(args.dataset) if args.dataset else None,
                                     pin=args.pin, gpu_hold=gpu_hold(machine, wait))
            if read_manifest(args.area)["split"] == "test":           # a test area: its pins only (O24)
                made = {k: made[k] for k in ("area", "outdoor", "band_raster_sha256", "area_rule_sha256", "written",
                                             "pinned")}
            print(json.dumps(made, indent=2))
            return EXIT_OK
        if args.area_command == "upload-truth":
            from . import truth_upload
            from .machine import HF_TOKEN_ENV
            if not args.commit:
                print(json.dumps(truth_upload.plan(Path(args.dataset)), indent=2))
                return EXIT_OK
            if not machine.hf_token():
                raise AreaRefused(f"the upload needs an access token with write access to {HUB_TRUTH_REPO} in the "
                                  f"{HF_TOKEN_ENV} environment variable (owner decision O51: never in a file)")
            record = truth_upload.upload(Path(args.dataset), truth_upload.HubRepo(machine.hf_token()))
            print(json.dumps(record, indent=2))
            return EXIT_OK
        if args.area_command == "rungs":
            raise AreaRefused(f"area {args.area} has no world rungs: stage rungs are a BIM area's (P26 part B)")
        if args.area_command == "number":
            raise AreaRefused(f"area {args.area} is a MapLadder area: a numbered plan is a BIM floor's (fw-53 (3)); a "
                              "MapLadder area's labelled levels are its dataset's")
        if args.area_command == "plates":
            raise AreaRefused(f"area {args.area} is a MapLadder area: number plates are a BIM floor's (fw-53 (4))")
        if args.area_command == "closures":               # RQ3 on the Stage-1 areas (fw-62)
            from . import mapladder_closures as mc
            if args.measure:
                raise AreaRefused(f"area {args.area} is a MapLadder area: its closure record measures its trips' "
                                  "lengths when it is pinned (--measure is a BIM floor's)")
            try:
                print(json.dumps(mc.make(args.area, machine, source=Path(args.source) if args.source else None,
                                         pin=args.pin, workers=args.workers), indent=2))
            except mc.ClosuresRefused as exc:
                raise AreaRefused(str(exc)) from None
            return EXIT_OK
        if args.area_command == "updated":
            raise AreaRefused(f"area {args.area} is a MapLadder area: updated plans are a BIM floor's (fw-60)")
        if args.area_command == "places":
            raise AreaRefused(f"area {args.area} is a MapLadder area: places from a places file are a BIM floor's "
                              "whose plan names no rooms (fw-31); a MapLadder area's goals are its dataset's")
        lines = check(args.area, machine)
    except AreaRefused as exc:
        return say_refused(exc)
    if args.json:
        print(json.dumps([{"status": s, "check": n, "detail": d} for s, n, d in lines], indent=2, ensure_ascii=False))
    else:
        for s, n, d in lines:
            print(f"{s:8s}{n}: {d}")
    failed = [n for s, n, _ in lines if s == FAIL]
    pending = [n for s, n, _ in lines if s == PENDING]
    if not args.json:
        print(f"area {args.area}: " + (f"FAILED ({', '.join(failed)})" if failed else "dropped in") +
              (f"; waits for: {', '.join(pending)}" if pending else "" if failed else "; ready for runs"))
    return EXIT_FAILED if failed else EXIT_OK
