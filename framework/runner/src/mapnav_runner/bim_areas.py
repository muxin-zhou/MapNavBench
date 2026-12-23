"""BIM areas (P26, fw-26): a floor of the BIM-USD corpus as a map2world area, the second area family
(``area_families``) beside MapLadder.

    ./mapnav area prepare bimctrF1 [--dataset COPY] [--force]     the floor's files, checked, into the area store, and
                                                                    its W0 stage into the scene store (bim:bimctrF1)
    ./mapnav area prepare bimctrF1 --pin --dataset COPY           a new floor's pins (or a floor's on a new corpus
                                                                    revision), from a local copy of the corpus
    ./mapnav area check bimctrF1 [--json]                          its checks, and what it still waits for
    ./mapnav area places bimsixty5F5 --from FILE --origin TEXT --pin   a roomless floor's places file (fw-31)

The corpus is the private HF dataset the private BIM-USD corpus (not distributed in this release) at the pinned revision (``mapnav_eval.scenes.bim``:
``HUB_REPO``, ``REVISION``; each repository's name is once in the code, the manifests name none). Its scenes, plans and
checksums are sound; its own truth is not trusted (principle T, DECISIONS fw-26) and never installed.

An area is one storey of one building: id ``bim`` + the corpus's building id without its underscores + ``F`` + the
storey's level index (the ladder's RUNGS.tsv ``storey``, ``L<n> <storey key>``): ``bimctrF1``,
``bimfantasyofficebuilding1F1``, ``bimlakekegonsahomeF1``, ``bimsixty5F5`` (``area_id``). Its manifest,
``data/bim/area_<id>.json`` (``mapnav.bim_area/1``, framework data: not the colleague's ``data/maps|areas|truth``),
pins by sha256:

- ``files``: the floor's design plan, taken from the building's corpus archive (``corpus/<b>.tar.zst``, itself pinned
  under ``archives`` with the corpus MANIFEST.json's sha256): the picture (``maps/L1/map.png``, a method input) and its
  JSON (``truth/plan.json``: the exact affine, the rooms; evaluation side);
- ``derived``: what the framework makes of the plan: the level's warp (``truth/L1/warp.json``, the plan's exact pair
  ``pixel_to_world`` / ``world_to_pixel`` as an ``affine`` warp, ``mapnav_eval.score.warp_model``), the places
  (``truth/places.json``: the plan's rooms, one place per room, id = its IFC GlobalId, its outline in world metres) and
  the out-of-area rule's frame (``truth/area_frame.json``: the plan picture's extent with the rule's margin);
- ``stage``: the W0 stage (the finished-construction rung of the floor's construction ladder v0.2, its root from the
  v0.2.1 roots folder over the rung's v0.2 root, its ``base_root``, and its whole closure,
  ``data/bim/closure_<id>.tsv``; ``mapnav_eval.scenes.bim``), with its pinned identity;
- ``scoring``: the indoor success zones (owner decision O25), read by the scorer (``area_scoring``);
- ``places.units`` (optional, null or absent: none): a floor's places file and the places derived from it, for a floor
  whose plan names no rooms (fw-31; ``bim_units.units_block``, checked by ``units_problems``);
- ``corpus.unchanged_since`` and ``corpus.unchanged_basis`` (optional): written by a re-pin on a new corpus revision
  only, when the manifest it replaced pins the same plan files and W0 base root (``UNCHANGED_RULE``); a places file of
  that older revision is then accepted (``bim_units.revision_match``), and the check refuses what it can tell offline
  is not borne out (``unchanged_problems``).

Its map levels are the same at every rung of the floor (the world changes, the map does not): ``L1``, the design
plan, and, once pinned, ``L0``, the numbered plan (M0, DECISIONS fw-53 (3): the plan with each numbered place's own
number drawn in it, labelled; made and pinned by ``./mapnav area number <A> --pin``, ``bim_numbered``, its pin under
``levels.L0``; its episode rows are drawn with the design plan's, ``bim_episodes``).
G* and the episodes are drawn and pinned by ``./mapnav area draw <A> --pin`` (``bim_episodes``: ``gstar`` and
``episodes``, from map2world's own truth on the W0 stage), the pin recording everything they depend on
(``gstar.pin_keys``: ``bim_episodes.PIN_KEYS``), so a pin made with other code or inputs is stale and never served
(``stale_pins``); ``requests`` pins the floor's request file once its episodes are pinned again with it
(``./mapnav area draw <A> --pin --requests FILE``, ``bim_requests``: each goal M0 numbers asked for by its number, by
one rule; its sha256 and the DECISIONS id of the owner's approval, or null while it awaits it, O27), and
``./mapnav area check`` lists what the area waits for, with its map parse (none cached; a paid parse needs the
owner's yes, O5) and the comparison pins. Every BIM area is a development area until the owner names test floors (O24).

The store (the profile's ``area_store``; a development area), outside every checkout, never committed::

    <store>/area_<id>/
      AREA.json               the preparation record: the manifest's sha256, each file's sha256 and source
      maps/L1/map.png         the design plan: a method input
      truth/plan.json         EVALUATION SIDE from here on: the plan's JSON as the corpus ships it
      truth/L1/warp.json      the exact affine warp
      truth/places.json       the rooms as places
      truth/area_frame.json   the out-of-area rule's frame
      truth/gt_graph/, truth/episodes/, ...   G* and the episodes (``bim_episodes``)
      truth/unit_places_source.json, truth/unit_places.json   a floor's units as its places, where its plan names no
                              rooms (``./mapnav area places``, ``bim_episodes``; pinned: ``places.units``, kept by a
                              prepare again: ``carry_units``)
      maps/L0/map.png, truth/L0/warp.json, truth/L0/labels.json   the numbered plan (``bim_numbered``; pinned:
                              ``levels.L0``; made again by ``./mapnav area number <A>`` after a prepare again)
      requests.json           the request sentences (``bim_requests``; pinned: ``requests``; placed again by
                              ``./mapnav area draw <A> --requests FILE``)

The stage is installed into the scene store (``<scene store>/bim/bim-usd-corpus@<rev8>/<id>/``), where every Isaac
stage of the harness lives, and the area links its scene (``scene``: ``bim:<id>``), so a machine profile need not
name it under ``area_manifests``. A floor's number plates (DECISIONS fw-53 (4): beside each numbered room's door to a
walkway, the same in every world) are pinned apart from the manifest, with the worlds that carry them, each a whole
stage of its own (``./mapnav area plates <A> --pin --worlds W0,...``, ``bim_plates``: ``data/bim/plates_<id>.json``).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

from mapnav_eval.provenance import file_sha256

from .paths import DATA, REPO

MANIFESTS = DATA / "bim"
SCHEMA = "mapnav.bim_area/1"          # the scorer reads it too (mapnav_eval.score.area_scoring.BIM_MANIFEST_SCHEMA)
PLACES_SCHEMA = "mapnav.bim_places/1"
BUILDER = "mapnav_runner.bim_areas/1"
RECORD = "AREA.json"
ID_RE = re.compile(r"^bim[a-z0-9]+F[0-9]+$")
BUILDING_RE = re.compile(r"^[a-z0-9_]+$")
LEVEL = "L1"                          # the design plan, drawn to scale (MapLadder's L1 is the drawn-to-scale level)
LEVELS = (LEVEL,)                     # the level every floor's draw gives rows at (M0's too where pinned: bim_episodes)
NUMBERED = "L0"                       # the numbered plan (M0, fw-53 (3)): ``bim_numbered``, where the manifest pins it
MAP_LEVELS = (NUMBERED, LEVEL)        # the levels an area may pin files of
SPLITS = ("dev", "test")
DEFAULT_SPLIT = "dev"                 # every BIM floor until the owner names test floors (O24; DECISIONS fw-26)
CORPUS_NAME = "bim-usd-corpus"
MAP = f"maps/{LEVEL}/map.png"
PLAN = "truth/plan.json"
WARP = f"truth/{LEVEL}/warp.json"
PLACES = "truth/places.json"
AREA_FRAME = "truth/area_frame.json"
FILE_RULES = {MAP: "plans/{plan}.png", PLAN: "plans/{plan}.json"}          # store path -> member below <building>/
DERIVED = {WARP: "the plan's exact pair pixel_to_world / world_to_pixel as an affine warp (warp_model.AffineWarp), "
                 "pixels (col, row) with (0, 0) the picture's top-left corner",
           PLACES: "one place per room of the plan JSON (id: its IFC GlobalId; its outline in world metres, the first "
                   "ring the outside and the others holes; an inner point: the middle of the widest inside run of "
                   "the horizontal line midway between the two vertex heights around the outline's middle "
                   "(bim_areas.inner_point, no geometry library))",
           AREA_FRAME: "the plan picture's world extent (its corners through pixel_to_world) with the out-of-area "
                       "rule's margin (mapnav_eval.provenance.DEFAULT_AREA_MARGIN_M)"}
GSTAR_FILE = "truth/gt_graph/gt_graph.json"     # bim_episodes.GSTAR
MANIFEST_KEYS = ("schema_version", "area", "split", "corpus", "levels", "files", "archives", "derived", "stage",
                 "scene", "places", "gstar", "episodes", "requests", "parses", "scoring")
SCORING = {"schema": "mapnav.area_scoring/1", "success_zones": "indoor"}     # a building floor is indoors (O25)
PROBE_TOLERANCE_M = 0.3


from .areas import AreaRefused  # noqa: E402  (one refusal for every area tool: ``refused: ...``, exit 2)


# ----- ids and manifests ----------------------------------------------------------------------------------------------
def area_id(building: str, level_index: int) -> str:
    """The id of a building's storey (module docstring)."""
    if not BUILDING_RE.match(str(building)):
        raise AreaRefused(f"{building!r} is not a corpus building id (lower-case letters, digits, underscores)")
    return f"bim{building.replace('_', '')}F{int(level_index)}"


def manifest_path(area: str) -> Path:
    return MANIFESTS / f"area_{area}.json"


def closure_rel(area: str) -> str:
    return f"data/bim/closure_{area}.tsv"


def ids() -> List[str]:
    return sorted(p.stem[len("area_"):] for p in MANIFESTS.glob("area_*.json"))


def owns(area) -> bool:
    return isinstance(area, str) and bool(ID_RE.match(area)) and manifest_path(area).is_file()


def shown(path: Path) -> str:
    try:
        return str(Path(path).relative_to(REPO))
    except ValueError:
        return str(path)


def new_manifest(building: str, level_index: int, split: str = DEFAULT_SPLIT) -> dict:
    """A new floor's manifest before ``prepare --pin``: its id, split and building; every pin empty."""
    return {"schema_version": SCHEMA, "area": area_id(building, level_index), "split": split,
            "corpus": {"name": CORPUS_NAME, "revision": None, "building": building, "level_index": int(level_index),
                       "storey": None, "plan": None, "ladder": None, "license": None},
            "levels": {}, "files": {}, "archives": {}, "derived": {}, "stage": None, "scene": None, "places": None,
            "gstar": None, "episodes": None, "requests": None, "parses": {LEVEL: None}, "scoring": dict(SCORING)}


def manifest_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def write_manifest(area: str, doc: dict) -> None:
    """The manifest written whole: a temporary file of this process's own beside it, then renamed over it."""
    import os
    path = manifest_path(area)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    tmp.write_bytes(manifest_bytes(doc))
    os.replace(tmp, path)


def _sha_ok(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _pin_ok(v, extra: str) -> bool:
    return (isinstance(v, dict) and _sha_ok(v.get("sha256")) and isinstance(v.get("bytes"), int)
            and isinstance(v.get(extra), str) and bool(v[extra]))


def manifest_problems(doc, area: str, *, pinned: bool = True) -> List[str]:
    """What is wrong with a BIM manifest (empty: nothing); ``pinned`` False also takes one not pinned yet."""
    from mapnav_eval.scenes import bim as scene
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    unknown, missing = sorted(set(doc) - set(MANIFEST_KEYS)), [k for k in MANIFEST_KEYS if k not in doc]
    if unknown or missing:
        return [f"unknown keys {unknown}" if unknown else f"missing keys {missing}"]
    out = []
    if doc["schema_version"] != SCHEMA:
        out.append(f"schema_version is {doc['schema_version']!r}, not {SCHEMA!r}")
    if doc["area"] != area:
        out.append(f"its area is {doc['area']!r}, not {area!r}")
    if doc["split"] not in SPLITS:
        out.append(f"split {doc['split']!r} is not one of {list(SPLITS)}")
    c = doc["corpus"]
    if not isinstance(c, dict) or c.get("name") != CORPUS_NAME or not isinstance(c.get("building"), str):
        out.append(f"corpus names {CORPUS_NAME} and the building")
    else:
        try:
            if area_id(c["building"], c.get("level_index", -1)) != area:
                out.append(f"its id is not {area_id(c['building'], c['level_index'])} (the id rule)")
        except (AreaRefused, TypeError, ValueError) as exc:
            out.append(str(exc))
        if pinned and c.get("revision") != scene.REVISION:
            out.append(f"corpus.revision is {c.get('revision')!r}, not the pinned {scene.REVISION}")
        if pinned:
            out += unchanged_problems(doc)
    from .bim_silent import is_silent
    from .bim_updated import is_updated
    levels_named = (sorted(doc["levels"]) if isinstance(doc["levels"], dict)
                    and (NUMBERED in doc["levels"] or any(is_silent(L) or is_updated(L) for L in doc["levels"]))
                    else [LEVEL])
    if not (isinstance(doc["parses"], dict) and sorted(doc["parses"]) == levels_named):
        out.append(f"parses names the levels {levels_named}, as levels does")
    if doc["scoring"] is not None:
        from mapnav_eval.score import block_problems
        out += block_problems(doc["scoring"])
    rq = doc["requests"]
    if rq is not None and not (isinstance(rq, dict) and sorted(rq) == ["approved", "sha256"] and _sha_ok(rq["sha256"])
                               and (rq["approved"] is None or (isinstance(rq["approved"], str) and rq["approved"]))):
        out.append("requests must be null or {sha256: the request file's, approved: the DECISIONS id of the owner's "
                   "yes, or null} (./mapnav area draw <A> --pin --requests FILE, bim_requests)")
    elif rq is not None and not (isinstance(doc["levels"], dict) and doc["levels"].get(NUMBERED)):
        out.append(f"requests name their goals by M0's numbers: the numbered plan ({NUMBERED}) must be pinned")
    if (doc["gstar"] is None) != (doc["episodes"] is None):
        out.append("gstar and episodes are pinned together (./mapnav area draw --pin), or neither")
    elif doc["gstar"] is not None:
        g, e = doc["gstar"], doc["episodes"]
        if not (isinstance(g, dict) and g.get("file") == GSTAR_FILE and _sha_ok(g.get("sha256"))):
            out.append(f"gstar must pin {GSTAR_FILE} by its sha256")
        if not (isinstance(e, dict) and isinstance(e.get("rows"), int)
                and (_sha_ok(e.get("sha256")) if e.get("rows") else isinstance(e.get("refused"), str))):
            out.append("episodes must pin its file by its sha256, or record why the draw gave none (refused)")
        elif e.get("rows") and "measuring_sha256" in e and not _sha_ok(e["measuring_sha256"]):
            out.append("episodes.measuring_sha256 must be the sha256 of what the rung verdicts measure of them "
                       "(bim_rungs.measuring_sha256, written by the draw's pin)")
    if not pinned:
        return out
    if sorted(doc["files"]) != sorted(FILE_RULES):
        out.append(f"files must pin exactly {sorted(FILE_RULES)}")
    else:
        out += [f"files[{k}] needs from, sha256 and bytes" for k, v in doc["files"].items() if not _pin_ok(v, "from")]
    if sorted(doc["derived"]) != sorted(DERIVED) or any(not _pin_ok(v, "rule") for v in doc["derived"].values()):
        out.append(f"derived must pin exactly {sorted(DERIVED)}, each with sha256, bytes and rule")
    if not doc["archives"] or any(not (isinstance(v, dict) and _sha_ok(v.get("sha256")))
                                  for v in doc["archives"].values()):
        out.append("archives must pin the corpus archive(s) the files come from")
    st = doc["stage"]
    if not isinstance(st, dict) or not isinstance(st.get("closure"), dict) or not _sha_ok(st["closure"].get("sha256")):
        out.append("stage must pin the W0 stage's closure")
    elif st["closure"].get("file") != closure_rel(area):
        out.append(f"stage.closure.file must be {closure_rel(area)}")
    if doc["scene"] != f"{scene.SOURCE}:{area}":
        out.append(f"scene must be {scene.SOURCE}:{area} (its W0 stage)")
    from . import bim_silent, bim_updated
    silent = sorted(L for L in doc["levels"] if bim_silent.is_silent(L)) if isinstance(doc["levels"], dict) else []
    updated = bim_updated.levels_of(doc) if isinstance(doc["levels"], dict) else []
    if sorted(set(doc["levels"]) - set(silent) - set(updated)) not in ([LEVEL], sorted(MAP_LEVELS)) \
            or ((silent or updated) and NUMBERED not in doc["levels"]):
        out.append(f"levels names the level {LEVEL}, and {NUMBERED} where the numbered plan is pinned, and with it the "
                   "silent levels of the floor's closure record (L0s<k>, bim_silent) and the updated plans of its "
                   "changed worlds (L0u<t>, bim_updated)")
    elif NUMBERED in doc["levels"]:
        from .bim_numbered import block_problems
        out += block_problems(doc["levels"][NUMBERED])
        for level in silent:
            out += bim_silent.block_problems(level, doc["levels"][level])
        for level in updated:
            out += bim_updated.block_problems(level, doc["levels"][level])
    if not isinstance(doc["places"], dict) or not isinstance(doc["places"].get("probes"), list):
        out.append("places must give its count, file and probes")
    elif doc["places"].get("units") is not None:
        out += units_problems(doc["places"]["units"], c if isinstance(c, dict) else {},
                              (doc.get("stage") or {}).get("w0") if isinstance(doc.get("stage"), dict) else None)
        if doc["places"].get("count"):
            out.append("places.units is for a floor whose plan names no rooms, and this plan names "
                       f"{doc['places']['count']}: set places.units to null")
    return out


def units_problems(u, corpus: dict, w0=None) -> List[str]:
    """What is wrong with a manifest's ``places.units`` block (``bim_units.units_block``), empty when nothing: the
    derived places file and its source each by file, sha256 and bytes, the source's format, floor and revision (or,
    for a file that names the stage it was made on, that stage: ``w0``, the manifest's ``stage.w0``)."""
    from .bim_units import NAME_MAX, STARTS, UNIT_PLACES, UNITS_SCHEMA, UNITS_SOURCE
    if not isinstance(u, dict):
        return ["places.units must be null or the pin of the floor's units (./mapnav area places <A> --from FILE --pin)"]
    out = []

    def count(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v > 0
    if u.get("file") != UNIT_PLACES or not _sha_ok(u.get("sha256")) or not count(u.get("bytes")):
        out.append(f"places.units must pin {UNIT_PLACES} by its sha256 and bytes")
    if not count(u.get("count")):
        out.append("places.units.count must be the number of units, at least 1")
    if not (isinstance(u.get("commons"), int) and not isinstance(u.get("commons"), bool) and u["commons"] >= 0):
        out.append("places.units.commons must be the number of common places, 0 or more")
    if u.get("starts") not in STARTS:
        out.append(f"places.units.starts is {u.get('starts')!r}, not one of {list(STARTS)}")
    elif u["starts"] == "in_common" and not u.get("commons"):
        out.append("places.units.starts is in_common and the file holds no common place")
    src = u.get("source")
    if not isinstance(src, dict) or src.get("file") != UNITS_SOURCE or not _sha_ok(src.get("sha256")) \
            or not count(src.get("bytes")):
        out.append(f"places.units.source must pin {UNITS_SOURCE} by its sha256 and bytes")
        return out
    if src.get("schema") != UNITS_SCHEMA:
        out.append(f"places.units.source.schema is {src.get('schema')!r}, not {UNITS_SCHEMA!r}")
    for k in ("building", "storey"):
        if src.get(k) != corpus.get(k):
            out.append(f"places.units.source.{k} is {src.get(k)!r}, the area's is {corpus.get(k)!r}")
    from .bim_units import source_match
    rev, match = src.get("corpus_revision"), src.get("revision_match")
    got = source_match(src, corpus, w0)
    if isinstance(src.get("stage_sha256"), str) and (got is None or got != match):
        out.append(f"places.units.source was made on the stage of sha256 {src['stage_sha256']!r} ({match!r}), which "
                   f"is not the area's W0 root or its base root")
    elif got is None or got != match:
        out.append(f"places.units.source's corpus revision {rev!r} ({match!r}) is not the area's revision "
                   f"{corpus.get('revision')!r} or its unchanged_since {corpus.get('unchanged_since')!r}, or a prefix "
                   "of one of at least 8 characters" + ("" if got is None else f" (it is a {got!r} match)"))
    if not all(isinstance(src.get(k), str) and src.get(k) for k in ("layout", "rule", "pinned_on")):
        out.append("places.units.source must name its layout, its rule and the day it was pinned")
    origin = src.get("origin")
    if not (isinstance(origin, str) and origin.strip() and len(origin) <= NAME_MAX and origin.isprintable()):
        out.append(f"places.units.source.origin must say where the file came from (printable, at most {NAME_MAX} "
                   "characters)")
    if not isinstance(u.get("known_looseness"), str) or not (u.get("hub") is None or isinstance(u.get("hub"), str)):
        out.append("places.units must state its known looseness, and its hub is null or where the corpus publishes it")
    return out


def unit_pins(manifest) -> Dict[str, dict]:
    """The unit files a manifest pins ({store path: its pin}: ``truth/unit_places.json`` and its source,
    ``bim_units.UNIT_PLACES``, ``UNITS_SOURCE``), from its ``places.units``; empty for a floor without units."""
    u = ((manifest or {}).get("places") or {}).get("units") if isinstance(manifest, dict) else None
    if not isinstance(u, dict):
        return {}
    from .bim_units import UNIT_PLACES, UNITS_SOURCE
    return {UNIT_PLACES: u, UNITS_SOURCE: u.get("source") if isinstance(u.get("source"), dict) else {}}


def read_manifest(area: str, *, pinned: bool = True) -> dict:
    path = manifest_path(area)
    if not ID_RE.match(str(area)):
        raise AreaRefused(f"{area!r} is not a BIM area id (bim<building>F<level>)")
    if not path.is_file():
        raise AreaRefused(f"area {area} has no manifest ({shown(path)})")
    try:
        doc = json.loads(path.read_text())
    except ValueError as exc:
        raise AreaRefused(f"{shown(path)} is not JSON: {exc}") from None
    problems = manifest_problems(doc, area, pinned=pinned)
    if problems and pinned and not manifest_problems(doc, area, pinned=False) and not doc["files"]:
        raise AreaRefused(f"the manifest of {area} pins no files yet: ./mapnav area prepare {area} --pin "
                          "--dataset COPY")
    if problems:
        raise AreaRefused(f"{shown(path)}: " + "; ".join(problems))
    return doc


def area_split(area: str) -> str:
    return read_manifest(area, pinned=False)["split"]


def scene(area: str) -> Optional[str]:
    """The scene of the area's W0 stage (``bim:<id>``) once pinned, else None."""
    try:
        return read_manifest(area)["scene"]
    except AreaRefused:
        return None


# ----- the store ------------------------------------------------------------------------------------------------------
def root(area: str, machine=None, manifest: Optional[dict] = None) -> Path:
    from .areas import store_dir
    manifest = manifest if manifest is not None else read_manifest(area, pinned=False)
    try:
        return store_dir(manifest["split"], machine) / f"area_{area}"
    except ValueError as exc:                          # the MapLadder store check's refusal, as this family's
        raise AreaRefused(str(exc)) from None


def checked(folder: Path, rel: str, manifest: dict) -> Path:
    """The store's file ``rel`` of an area, checked against the manifest's pin of it (its ``files``, ``derived``, for
    the unit files ``places.units``: ``unit_pins``, for the numbered plan's ``levels.L0``: ``bim_numbered.pins_of``):
    its sha256, and its bytes where the pin records them."""
    from .bim_numbered import pins_of
    units, numbered = unit_pins(manifest), pins_of(manifest)
    pin = manifest["files"].get(rel) or manifest["derived"].get(rel) or units.get(rel) or numbered.get(rel)
    path = folder / rel
    if pin is None:
        raise AreaRefused(f"{rel} is not pinned by the manifest of {manifest['area']}")
    if not path.is_file():
        if rel in units:
            from .bim_units import UNITS_SOURCE
            src = units[UNITS_SOURCE]
            raise AreaRefused(f"{path} is missing: put the floor's pinned places file in this store (./mapnav area "
                              f"places {manifest['area']} --from <the file of sha256 {src.get('sha256')}>; it came "
                              f"from: {src.get('origin')})")
        if rel in numbered:
            raise AreaRefused(f"{path} is missing: make the numbered plan in this store (./mapnav area number "
                              f"{manifest['area']})")
        raise AreaRefused(f"{path} is missing: prepare the area again (./mapnav area prepare {manifest['area']} "
                          "--force)")
    digest = file_sha256(path)
    if digest != pin.get("sha256"):
        raise AreaRefused(f"{path} has sha256 {digest}, the manifest pins {pin.get('sha256')}")
    if "bytes" in pin and path.stat().st_size != pin["bytes"]:
        raise AreaRefused(f"{path} is {path.stat().st_size} bytes, the manifest pins {pin['bytes']}")
    return path


NO_KEYS = ("its pin records no keys (gstar.pin_keys), so nothing shows it was drawn by the code as it is now: "
           "establish them from git (scripts/bim_pin_keys.py <A> --write, fresh only where every key at the pin's "
           "commit equals now's) or draw it again (./mapnav area draw <A>, which writes the keys when every drawn "
           "file is its pinned bytes)")


def stale_pins(manifest: dict) -> List[str]:
    """Why a manifest's pinned G* and episodes are stale against the code as it is now (MAINTAINING 7.30: a product, a
    G* and a ladder verdict made before a change to what they depend on go stale), empty when they are not. The pin
    records its keys (``gstar.pin_keys.keys``: ``bim_episodes.PIN_KEYS``, written by ``./mapnav area draw <A>
    --pin``, by a draw again that gives every pinned byte, or from git by ``scripts/bim_pin_keys.py``), and each is
    compared exactly with ``bim_episodes.pin_keys`` now: the extractor's and the stage truth's code identities, pxr's
    version, the census, the code of G*, of the draw, of the scorer's warp and of the room zones by content, the
    reference body and the carrier configs the draw reads, the W0 stage identity and the draw's input files. One line per moved key, with its value at pin and
    now; a pin with no keys block is stale (``NO_KEYS``), never read as fresh. G* and its episodes are one pin: a stale
    G* makes its episodes stale too. Reads no store. A stale pin is never served (``truth_files``) and the check says
    PENDING (``check``)."""
    g = manifest.get("gstar")
    if not g:
        return []
    from . import bim_episodes
    held = g.get("pin_keys")
    if not isinstance(held, dict) or not isinstance(held.get("keys"), dict):
        return [NO_KEYS.replace("<A>", str(manifest.get("area")))]
    return bim_episodes.moved_keys(held["keys"], bim_episodes.pin_keys(manifest))


REDRAW_HOW = ("where every drawn file is still its pinned bytes, the pin's keys are brought up to date in the "
              "committed manifest, whose sha256 in tests/test_data_pins.py is then re-pinned in the same commit "
              "(MAINTAINING 10.1); where a file differs, or the extractor's or the stage truth's identity moved (a "
              "draw again compares both with the pin), --pin with the pins set to null")


def truth_files(area: str, split: Optional[str] = None, machine=None) -> dict:
    """The evaluation-side files the runner reads (``truth.files``'s form): its episodes, its G* folder and its area
    frame, each checked against its pin; refused before G* and the episodes are pinned (``./mapnav area draw --pin``),
    and the truth reader is never given paths of files that do not exist."""
    from .bim_episodes import episodes_rel
    manifest = read_manifest(area)
    if split is not None and split != manifest["split"]:
        raise ValueError(f"area {area} is a {manifest['split']} area: it has no {split} episodes")
    if manifest["gstar"] is None:
        raise AreaRefused(f"area {area} has no G* and no episodes pinned yet: ./mapnav area draw {area} --pin")
    stale = stale_pins(manifest)
    if stale:                                  # never served: its rows (doors_on_route among them) predate the code
        raise AreaRefused(f"area {area}'s pinned G* and episodes are stale ({'; '.join(stale)}): draw them again "
                          f"(./mapnav area draw {area}: {REDRAW_HOW})")
    if not manifest["episodes"]["rows"]:
        raise AreaRefused(f"area {area} has no episodes: {manifest['episodes']['refused']}")
    folder = root(area, machine, manifest)
    for rel in (AREA_FRAME,):
        checked(folder, rel, manifest)
    for rel, pin_ in ((GSTAR_FILE, manifest["gstar"]), (episodes_rel(manifest["split"]), manifest["episodes"])):
        path = folder / rel
        if not path.is_file():
            raise AreaRefused(f"{path} is missing: draw the area's episodes (./mapnav area draw {area})")
        if file_sha256(path) != pin_["sha256"]:
            raise AreaRefused(f"{path} has sha256 {file_sha256(path)}, the manifest pins {pin_['sha256']}")
    return {"episodes": folder / episodes_rel(manifest["split"]), "gt_directory": folder / "truth" / "gt_graph",
            "area_frame": folder / AREA_FRAME}


def check_parses(area: str, machine=None) -> None:
    """A BIM area's map has no parse yet (``parses`` null): nothing to check; a run that reads one is refused where its
    parse is read (``inputs``: the level is unparsed)."""
    read_manifest(area)


def level_files(area: str, level: str, machine=None) -> dict:
    """The level's files: at ``LEVEL`` its map (a method input), its warp and places (truth: the plan's rooms, or on
    a floor that pins a places file that file's places, ``bim_units.UNIT_PLACES``), each checked against its pin; no
    parse (none cached: ``parses``) and no labels (the plan draws no room names). At ``NUMBERED``, where the manifest
    pins it, the numbered plan's, with its labels (``bim_numbered.level_files``); at a silent level the manifest pins
    (``L0s<k>``, a closure world's M_s), its own (``bim_silent.level_files``); at an updated plan's level the manifest
    pins (``L0u<t>``, a changed world's M0 updated, P1), its own (``bim_updated.level_files``)."""
    from . import bim_silent, bim_updated
    if bim_updated.is_updated(level):              # a changed world's updated plan (P1: bim_updated)
        manifest = read_manifest(area)
        if level not in (manifest.get("levels") or {}):
            raise ValueError(f"area {area} has no level {level} (its updated plans: {bim_updated.levels_of(manifest)})")
        return bim_updated.level_files(area, manifest, root(area, machine, manifest), level)
    if level not in MAP_LEVELS and not bim_silent.is_silent(level):
        raise ValueError(f"area {area} has no level {level} (levels: {list(MAP_LEVELS)} and the silent levels its "
                         "closure record pins)")
    manifest = read_manifest(area)
    folder = root(area, machine, manifest)
    if bim_silent.is_silent(level):                # a closure world's silent map (M_s, RQ3: bim_silent)
        if level not in (manifest.get("levels") or {}):
            raise ValueError(f"area {area} has no level {level} (its silent levels: "
                             f"{[L for L in manifest.get('levels') or {} if bim_silent.is_silent(L)]})")
        return bim_silent.level_files(area, manifest, folder, level)
    if level == NUMBERED:
        from .bim_numbered import level_files as numbered_files
        return numbered_files(area, manifest, folder)
    for rel in (MAP, WARP, PLACES):
        checked(folder, rel, manifest)
    places = PLACES
    if unit_pins(manifest):
        from .bim_units import UNIT_PLACES
        places = UNIT_PLACES
        checked(folder, UNIT_PLACES, manifest)
    return {"map": folder / MAP, "parse": None, "parse_record": None, "warp": folder / WARP, "labels": None,
            "places": folder / places, "plan": folder / PLAN}


def derived_rows(area: str, rows) -> List[dict]:
    """The rows the floor's updated plans derive from its pinned rows (``bim_updated.rows``: each one's trips at its
    level, their M0 rows but for the level's own fields); none for a floor that pins no updated plan."""
    from . import bim_updated
    try:
        return bim_updated.rows(read_manifest(area), rows)
    except bim_updated.UpdatedRefused as exc:
        raise AreaRefused(str(exc)) from None


# ----- the derived files ----------------------------------------------------------------------------------------------
def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def plan_warp(plan: dict) -> dict:
    """The level's warp: the plan's exact affine (its own two matrices), refused unless they are mutually inverse."""
    from mapnav_eval.score import make_affine
    try:
        return make_affine([int(plan["width"]), int(plan["height"])], plan["pixel_to_world"], plan["world_to_pixel"],
                           level=LEVEL)
    except (KeyError, TypeError, ValueError) as exc:
        raise AreaRefused(f"the plan's warp: {exc}") from None


def ring_area(ring: Sequence[Sequence[float]]) -> float:
    """The unsigned shoelace area of a ring (closed or not)."""
    pts = [(float(p[0]), float(p[1])) for p in ring]
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))) / 2.0


def inner_point(rings: Sequence[Sequence[Sequence[float]]]) -> Optional[Tuple[float, float]]:
    """A point inside the outline (even-odd over every ring), by plain arithmetic so its bytes depend on no geometry
    library: the horizontal line midway between the two distinct vertex heights that straddle the outline's middle
    height (so it meets no vertex), its crossings with every edge sorted, and the middle of the widest inside run.
    None when the line finds no inside run."""
    pts = [(float(p[0]), float(p[1])) for r in rings for p in r]
    ys = sorted({y for _, y in pts})
    if len(ys) < 2:
        return None
    mid = (ys[0] + ys[-1]) / 2.0
    i = max(k for k in range(len(ys) - 1) if ys[k] <= mid)
    y = (ys[i] + ys[i + 1]) / 2.0
    xs = []
    for r in rings:
        rp = [(float(p[0]), float(p[1])) for p in r]
        for (x0, y0), (x1, y1) in zip(rp, rp[1:] + rp[:1]):
            if (y0 < y) != (y1 < y):
                xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    xs.sort()
    runs = [(xs[k + 1] - xs[k], k) for k in range(0, len(xs) - 1, 2)]
    if not runs:
        return None
    _, k = max(runs, key=lambda t: (t[0], -t[1]))
    return ((xs[k] + xs[k + 1]) / 2.0, y)


def plan_places(plan: dict, area: str) -> dict:
    """The rooms of the plan as places: id = IFC GlobalId (unique), the plan's name (not drawn on the map), the outline
    rings in world metres (the first the outside, the others holes), the area, an inner point (``inner_point``) and the
    floor's elevation. A plan that names no rooms (ctr's and sixty5's) gives no places: the area exists, and its check
    says its goals wait for another source of places (DECISIONS fw-26)."""
    places, seen = [], set()
    for room in plan.get("rooms") or []:
        gid, rings = room.get("globalId"), room.get("outline_world_m") or []
        if not isinstance(gid, str) or not gid or gid in seen:
            raise AreaRefused(f"area {area}: a room without a unique globalId ({gid!r})")
        seen.add(gid)
        rings = [r for r in rings if isinstance(r, list) and len(r) >= 4]
        area_m2 = (ring_area(rings[0]) - sum(ring_area(r) for r in rings[1:])) if rings else 0.0
        pt = inner_point(rings) if area_m2 > 0 else None
        if pt is None:
            raise AreaRefused(f"area {area}: room {gid} has no outline")
        places.append({"id": gid, "plan_name": room.get("name"), "footprint_rings": room.get("outline_world_m"),
                       "area_m2": round(area_m2, 4), "inner_point": [round(pt[0], 4), round(pt[1], 4)]})
    return {"schema_version": PLACES_SCHEMA, "area": area, "level": LEVEL, "storey": plan.get("storey"),
            "elevation_m": plan.get("elevation_m"), "named_on_map": False,
            "rule": DERIVED[PLACES], "places": sorted(places, key=lambda p: p["id"])}


def plan_frame(plan: dict, area: str) -> dict:
    """The out-of-area rule's frame: the picture's world extent (``area_frame``'s form, the Isaac frame, identity
    transform) with the rule's margin."""
    from mapnav_eval.provenance import DEFAULT_AREA_MARGIN_M
    import numpy as np
    M = np.asarray(plan["pixel_to_world"], float)
    W, H = float(plan["width"]), float(plan["height"])
    pts = np.array([M @ [u, v, 1.0] for u, v in ((0, 0), (W, 0), (0, H), (W, H))])[:, :2]
    return {"schema_version": "mapnav.area_frame/1", "area": f"area_{area}",
            "frame_carla": {"x0": float(pts[:, 0].min()), "x1": float(pts[:, 0].max()),
                            "y0": float(pts[:, 1].min()), "y1": float(pts[:, 1].max())},
            "carla_to_isaac": {"M": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]},
            "margin_m": float(DEFAULT_AREA_MARGIN_M), "rule": DERIVED[AREA_FRAME],
            "note": "frame_carla holds Isaac coordinates here: the transform is the identity"}


def derive(plan: dict, area: str) -> Dict[str, bytes]:
    return {WARP: json_bytes(plan_warp(plan)), PLACES: json_bytes(plan_places(plan, area)),
            AREA_FRAME: json_bytes(plan_frame(plan, area))}


def probes(places: dict) -> List[List[float]]:
    """Each place's inner point at the floor's elevation: where the stage check asks for a floor collider."""
    z = float(places.get("elevation_m") or 0.0)
    return [[p["inner_point"][0], p["inner_point"][1], z] for p in places["places"]]


# ----- prepare --------------------------------------------------------------------------------------------------------
def prepare_problems(area: str, machine=None, dataset=None) -> List[str]:
    """What ``./mapnav area prepare <A>`` still needs here, one line each: the HF token (``HF_TOKEN``) unless a local
    copy is given (a file it lacks still needs the token: told when the prepare starts), the ``zstd`` binary (the
    corpus's archives are tar.zst) and the store of the area's split."""
    from mapnav_eval.scenes import bim as scene
    from .areas import current_machine
    from .machine import HF_TOKEN_ENV
    machine = machine if machine is not None else current_machine()
    out = []
    try:
        manifest = read_manifest(area, pinned=False)
    except AreaRefused as exc:
        return [str(exc)]
    if dataset is None and not machine.hf_token():
        out.append(f"the files of {area} come from the private Hub dataset {scene.HUB_REPO}, and its access token is "
                   f"not in the {HF_TOKEN_ENV} environment variable (or give a local copy: --dataset COPY)")
    if scene.zstd_binary() is None:
        out.append("the zstd binary is not on PATH (the corpus's archives are tar.zst)")
    try:
        root(area, machine, manifest)
    except AreaRefused as exc:
        out.append(str(exc))
    return out


def _corpus_member(building: str, rule: str, plan: str) -> str:
    return f"{building}/{rule.format(plan=plan)}"


UNCHANGED_RULE = ("corpus.unchanged_since: the oldest corpus revision at which this floor's pinned plan files and W0 "
                  "base root were already these bytes, written by the pin step only: when the manifest it replaced was "
                  "pinned at another revision with the same plan files (sha256) and the same base root sha256, that "
                  "manifest's unchanged_since, else its revision; corpus.unchanged_basis records the comparison")


def unchanged_since(old: dict, files: dict, base_root_sha256: str) -> Optional[dict]:
    """The ``unchanged_since`` and ``unchanged_basis`` the pin writes into a re-pinned manifest's ``corpus``
    (``UNCHANGED_RULE``), from the manifest ``old`` it replaces, the new pins of the plan files (``files``) and the new
    W0's base root sha256; None when ``old`` was pinned at this revision, or its plan files or base root differ.
    ``old``'s own ``unchanged_since`` is carried over only when ``unchanged_problems`` finds nothing wrong with it on
    ``old``'s own pins: ``pin`` refuses otherwise (``carried_problems``) before anything is crawled or written."""
    from mapnav_eval.scenes import bim as scene
    c = old.get("corpus") or {}
    rev = c.get("revision")
    if not isinstance(rev, str) or rev == scene.REVISION or not old.get("files"):
        return None
    w0 = (old.get("stage") or {}).get("w0") or {}
    old_base = w0.get("base_root_sha256") or w0.get("root_sha256")
    same_files = {k: (v or {}).get("sha256") for k, v in old["files"].items()} == \
        {k: v["sha256"] for k, v in files.items()}
    if not same_files or old_base != base_root_sha256:
        return None
    return {"unchanged_since": c.get("unchanged_since") or rev,
            "unchanged_basis": {"revision": rev, "files": {k: v["sha256"] for k, v in sorted(files.items())},
                                "base_root_sha256": base_root_sha256, "rule": UNCHANGED_RULE}}


def carried_problems(old: dict) -> Optional[str]:
    """Why the manifest a re-pin replaces holds a ``corpus.unchanged_since`` the re-pin may not carry over (its basis
    absent or not borne out by that manifest's own pins, ``unchanged_problems``: only the pin step writes one, always
    with its basis), or None. The re-pin is then refused naming it: the value is never kept, never silently dropped."""
    c = old.get("corpus") or {}
    if c.get("unchanged_since") is None and c.get("unchanged_basis") is None:
        return None
    bad = unchanged_problems(old)
    if not bad:
        return None
    return (f"the manifest of {old.get('area')} that this pin replaces holds corpus.unchanged_since "
            f"{c.get('unchanged_since')!r}, which its own pins do not bear out ({'; '.join(bad)}): the pin step never "
            "wrote it, so it is not carried over; remove corpus.unchanged_since and corpus.unchanged_basis from that "
            "manifest on purpose, then pin again")


def unchanged_problems(doc: dict) -> List[str]:
    """What the area check can tell offline of a manifest's ``corpus.unchanged_since`` (empty: nothing wrong, or none
    held): a full revision other than the pinned one, its basis present (``unchanged_since``'s record) and naming the
    manifest's own plan files and W0 base root sha256 as they are now, its revision a full revision other than the
    pinned one, and ``unchanged_since`` that revision unless the basis carried an older one over (which cannot be told
    offline: that the corpus held these bytes at those revisions is the pin step's comparison, made on the manifests
    the pin replaced)."""
    from mapnav_eval.scenes import bim as scene
    c = doc.get("corpus") or {}
    since = c.get("unchanged_since")
    if since is None and c.get("unchanged_basis") is None:
        return []

    def full(v) -> bool:
        return isinstance(v, str) and len(v) == 40 and all(ch in "0123456789abcdef" for ch in v)
    if not full(since) or since == scene.REVISION:
        return [f"corpus.unchanged_since {since!r} is not a full corpus revision other than the pinned one"]
    basis = c.get("unchanged_basis")
    if not isinstance(basis, dict):
        return ["corpus.unchanged_since has no unchanged_basis: only the pin step writes it, from a comparison it "
                "makes (./mapnav area prepare <A> --pin on a new corpus revision)"]
    out = []
    w0 = ((doc.get("stage") or {}).get("w0") or {})
    base = w0.get("base_root_sha256") or w0.get("root_sha256")
    files = {k: (v or {}).get("sha256") for k, v in (doc.get("files") or {}).items()}
    if not full(basis.get("revision")) or basis["revision"] == scene.REVISION:
        out.append(f"corpus.unchanged_basis.revision {basis.get('revision')!r} is not a full revision other than the "
                   "pinned one")
    if basis.get("files") != files:
        out.append("corpus.unchanged_basis names other plan files than the manifest pins")
    if basis.get("base_root_sha256") != base:
        out.append("corpus.unchanged_basis names another W0 base root than the manifest pins")
    return out


def pin(area: str, dataset: Path, *, machine=None, log=print) -> dict:
    """A floor's pins from a local copy of the corpus (``dataset``; files it lacks from the Hub with the HF token):
    the corpus details, the plan files and their archive, the derived files, the W0 stage and its closure
    (``mapnav_eval.scenes.bim.pin_stage``, with the framework's own pxr: the lock's usd-core). Writes the manifest and
    the closure list; the stage identity is pinned by the prepare that follows (``prepare(pin=True)``). A new floor's
    manifest (no files pinned), or one pinned at another corpus revision (a re-pin on a new release): that one keeps
    its split, scoring, G* and episodes (a moved W0 identity makes them stale: ``stale_pins``), its places file
    (``places.units``, its revision match taken again: refused when the file's revision is no longer accepted), and
    gets ``corpus.unchanged_since`` where the comparison bears it out (``unchanged_since``). A manifest pinned at this
    revision is refused."""
    from mapnav_eval.scenes import bim as scene
    from mapnav_eval.scenes.base import SceneError
    from .scenes_cli import scene_env
    machine = machine if machine is not None else _machine()
    manifest = read_manifest(area, pinned=False)
    old = json.loads(json.dumps(manifest))
    if manifest["files"] and manifest["corpus"].get("revision") == scene.REVISION:
        raise AreaRefused(f"the manifest of {area} pins its files already at this corpus revision: --pin writes a new "
                          "floor's pins, or a floor's pins on a new corpus revision")
    if carried_problems(old):                     # before anything is crawled or written
        raise AreaRefused(carried_problems(old))
    env = scene_env(machine)
    building = manifest["corpus"]["building"]
    try:
        index = scene.w0_index(Path(dataset))
        w0 = scene.finished_rung(index, building)
    except SceneError as exc:
        raise AreaRefused(str(exc).removeprefix("refused: ")) from None
    level_tok, storey = (w0["storey"].split(None, 1) + [""])[:2]
    if level_tok != f"L{manifest['corpus']['level_index']}":
        raise AreaRefused(f"{w0['rung']} is storey {w0['storey']!r}, not level {manifest['corpus']['level_index']}")
    archive = f"corpus/{building}.tar.zst"
    apin = index["base"].get(archive)
    if apin is None:
        raise AreaRefused(f"the corpus's MANIFEST.json lists no {archive}")
    with tempfile.TemporaryDirectory(prefix="bim_pin_") as tmp:
        tmp = Path(tmp)
        fetch = scene.Fetcher(Path(dataset), machine.hf_token(), tmp / "downloads", log=log)
        try:
            src, _ = fetch.get(archive, apin["sha256"])
            members = {_corpus_member(building, FILE_RULES[rel], w0["plan"]): tmp / rel for rel in FILE_RULES}
            lic = f"{building}/SOURCE_license.txt"
            _extract_any(src, members, {**members, lic: tmp / "license.txt"})
        except SceneError as exc:
            raise AreaRefused(str(exc).removeprefix("refused: ")) from None
        files = {rel: {"from": f"{archive}:{_corpus_member(building, FILE_RULES[rel], w0['plan'])}",
                       "sha256": file_sha256(tmp / rel), "bytes": (tmp / rel).stat().st_size} for rel in FILE_RULES}
        plan = json.loads((tmp / PLAN).read_text())
        license_line = ((tmp / "license.txt").read_text(errors="replace").strip().splitlines() or [None])[0] \
            if (tmp / "license.txt").is_file() else None
        derived = derive(plan, area)
        work = scene.scene_dir(env, area).parent / "_pin" / area     # kept: a pin run again extracts nothing twice
        try:
            stage, rows = scene.pin_stage(area, building, Path(dataset), work, token=machine.hf_token(),
                                          index=index, log=log)
        except SceneError as exc:
            raise AreaRefused(str(exc).removeprefix("refused: ")) from None
    places = json.loads(derived[PLACES])
    corpus = {k: v for k, v in manifest["corpus"].items() if k not in ("unchanged_since", "unchanged_basis")}
    corpus.update({"revision": scene.REVISION, "storey": storey or w0["storey"], "plan": w0["plan"],
                   "ladder": scene.LADDER, "roots": scene.ROOTS, "license": license_line})
    corpus.update(unchanged_since(old, files, w0.get("base_root_sha256") or w0["root_sha256"]) or {})
    units = (old.get("places") or {}).get("units")
    if units is not None:                     # the places file's revision taken again against the new corpus block
        from .bim_units import source_match
        match = source_match(units.get("source", {}), corpus, w0)
        if match is None:
            raise AreaRefused(f"the manifest of {area} pins a places file of corpus revision "
                              f"{units.get('source', {}).get('corpus_revision')!r} (stage sha256 "
                              f"{units.get('source', {}).get('stage_sha256')!r}), which the re-pin's corpus block (with "
                              f"W0) no longer accepts ({UNCHANGED_RULE}): re-pin the places file on purpose (set "
                              "places.units to null, then ./mapnav area places --pin)")
        units = {**units, "source": {**units["source"], "revision_match": match}}
    if stage.get("base"):                      # the base stage's element counts: from the pin replaced, its root the base
        ow = (old.get("stage") or {}) if old.get("files") else {}
        same = (ow.get("w0") or {}).get("root_sha256") == w0.get("base_root_sha256")
        held = scene.census_elements(ow.get("obstacle_colliders")) if same else None
        stage["base"]["elements"] = held
        stage["base"]["elements_from"] = (
            f"the pin it replaces (corpus revision {old['corpus'].get('revision')}, its stage root this base root, "
            f"stage {str(ow.get('stage_sha256'))[:12]})" if held is not None else None)
    raw_closure = scene.closure_bytes(rows)
    (REPO / closure_rel(area)).write_bytes(raw_closure)
    stage["closure"] = {"file": closure_rel(area), "sha256": hashlib.sha256(raw_closure).hexdigest(),
                        "rows": len(rows), "bytes": sum(int(r["bytes"]) for r in rows)}
    manifest.update({
        "corpus": corpus,
        "levels": {LEVEL: {"map": "the floor's design plan (the same at every rung)", "kind": "design_plan",
                           "px_per_m": plan.get("px_per_m"), "size_px": [plan["width"], plan["height"]],
                           "valid": plan.get("valid"), "cut_plane_z_m": plan.get("cut_plane_z_m")}},
        "files": files, "archives": {archive: apin},
        "derived": {rel: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "rule": DERIVED[rel]}
                    for rel, b in derived.items()},
        "stage": stage, "scene": f"{scene.SOURCE}:{area}",
        "places": {"count": len(places["places"]), "file": PLACES, "probes": probes(places),
                   "probe_tolerance_m": PROBE_TOLERANCE_M, **({"units": units} if units is not None else {})}})
    write_manifest(area, manifest)
    return manifest


UNITS_HOW = "./mapnav area places {area} --from <the pinned places file>"


def held_units(area: str, manifest: dict, folder: Path) -> Path:
    """The stored source of a floor's pinned places file, refused before a prepare again downloads or removes anything
    when the folder holds none of its pinned bytes."""
    from . import bim_units as E
    src = folder / E.UNITS_SOURCE
    pin = unit_pins(manifest)[E.UNITS_SOURCE]
    if not src.is_file() or file_sha256(src) != pin.get("sha256"):
        raise AreaRefused(f"the manifest of {area} pins a places file, and {folder} holds no file of its pinned bytes "
                          f"({E.UNITS_SOURCE}, sha256 {pin.get('sha256')}; it came from: {pin.get('origin')}), so a "
                          f"prepare again would lose it: run {UNITS_HOW.format(area=area)} first")
    return src


def carry_units(area: str, manifest: dict, folder: Path, staging: Path) -> dict:
    """A prepare of a floor that pins units (``places.units``) rebuilds its folder from ``files`` and ``derived``, and
    would drop the unit files, which come from no corpus archive: they are carried across from the folder being
    replaced once the stored source is its pinned bytes, and the places file derived from it again and checked against
    its pin (so a damaged places file is made good). A folder without its pinned source is refused before anything is
    removed (``UNITS_HOW`` puts them in first); a first prepare, with no folder yet, records that the units still wait
    (the draw and the check refuse until ``UNITS_HOW`` puts them in). Returns the record's ``units``."""
    from . import bim_units as E
    pins = unit_pins(manifest)
    how = UNITS_HOW.format(area=area)
    if not folder.exists():
        return {"waiting": f"the manifest pins {pins[E.UNIT_PLACES].get('count')} unit(s), and this store holds no "
                           f"unit file yet: {how}"}
    src = held_units(area, manifest, folder)
    raw = src.read_bytes()
    _, _, places = E.unit_places_bytes(raw, manifest)
    got = hashlib.sha256(places).hexdigest()
    if got != pins[E.UNIT_PLACES].get("sha256"):
        raise AreaRefused(f"{E.UNIT_PLACES} derives from the stored places file to sha256 {got}, the manifest pins "
                          f"{pins[E.UNIT_PLACES].get('sha256')}")
    for rel, b in ((E.UNITS_SOURCE, raw), (E.UNIT_PLACES, places)):
        (staging / rel).parent.mkdir(parents=True, exist_ok=True)
        (staging / rel).write_bytes(b)
    return {E.UNITS_SOURCE: file_sha256(src), E.UNIT_PLACES: got}


def _extract_any(archive: Path, wanted: Dict[str, Path], optional: Dict[str, Path]) -> None:
    """``wanted`` members of a tar.zst (each must be there), and ``optional`` ones where present; at pin time, when
    their sha256 is not known yet (the archive itself is checked against the corpus MANIFEST.json)."""
    import subprocess
    import tarfile
    from mapnav_eval.scenes import bim as scene
    from mapnav_eval.scenes.base import SceneError
    exe = scene.zstd_binary()
    if exe is None:
        raise SceneError("the zstd binary is not on PATH")
    left = dict(optional)
    proc = subprocess.Popen([exe, "-dc", "--", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for m in tar:
                if m.name in left and m.isfile():
                    dest = left.pop(m.name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(m) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
                if not left:
                    break
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    lacking = sorted(set(wanted) & set(left))
    if lacking:
        raise SceneError(f"{archive.name} holds no {lacking}")


def _machine():
    from .areas import current_machine
    return current_machine()


def prepare(area: str, dataset=None, *, machine=None, force: bool = False, pin_new: bool = False,
            log=print) -> dict:
    """Prepare the area (module docstring): ``pin_new`` first writes a new floor's pins (``pin``). The plan's two
    files from the building's corpus archive (``dataset`` first, a cache checked like the Hub; else the Hub with the
    token), each checked against its pin; the derived files made and checked against theirs; the area put in place
    only once every check passed (a refused prepare leaves a prepared area as it was); then the W0 stage installed and
    checked by the scene source (``bim:<id>``). Returns the record (with the stage's sizes and times)."""
    import time
    from mapnav_eval.scenes import bim as scene
    from mapnav_eval.scenes.base import SceneError
    from .scenes_cli import scene_env
    machine = machine if machine is not None else _machine()
    t0 = time.time()
    restore = {}
    if pin_new:
        if dataset is None:
            raise AreaRefused("--pin takes its pins from a local copy of the corpus: give --dataset COPY")
        restore = {p: p.read_bytes() if p.is_file() else None for p in (manifest_path(area), REPO / closure_rel(area))}
        pin(area, Path(dataset), machine=machine, log=log)
    manifest = read_manifest(area)
    lacking = prepare_problems(area, machine, dataset)
    if lacking:
        raise AreaRefused("; ".join(lacking))
    folder = root(area, machine, manifest)
    if folder.exists() and not force and not pin_new:
        raise AreaRefused(f"{folder} exists (use --force to prepare it again)")
    if unit_pins(manifest) and folder.exists():          # before any download: a prepare again keeps the places file
        held_units(area, manifest, folder)
    staging = folder.with_name(f".{folder.name}.preparing")
    shutil.rmtree(staging, ignore_errors=True)
    sources = {}
    try:
        staging.mkdir(parents=True)
        with tempfile.TemporaryDirectory(prefix="bim_prepare_") as tmp:
            fetch = scene.Fetcher(None if dataset is None else Path(dataset), machine.hf_token(), Path(tmp), log=log)
            by_archive: Dict[str, Dict[str, Path]] = {}
            sha: Dict[str, str] = {}
            for rel, pin_ in manifest["files"].items():
                archive, member = pin_["from"].split(":", 1)
                if archive not in manifest["archives"]:
                    raise AreaRefused(f"files[{rel}] comes from {archive}, which the manifest does not pin")
                by_archive.setdefault(archive, {})[member] = staging / rel
                sha[member] = pin_["sha256"]
            for archive, wanted in by_archive.items():
                src, temp = fetch.get(archive, manifest["archives"][archive]["sha256"])
                scene.extract_members(src, wanted, sha)
                sources[archive] = "downloaded" if temp else f"local copy {dataset}"
        plan = json.loads((staging / PLAN).read_text())
        for rel, raw in derive(plan, area).items():
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            (staging / rel).write_bytes(raw)
            got = hashlib.sha256(raw).hexdigest()
            if got != manifest["derived"][rel]["sha256"]:
                raise AreaRefused(f"{rel} derives to sha256 {got}, the manifest pins "
                                  f"{manifest['derived'][rel]['sha256']}")
        carried = carry_units(area, manifest, folder, staging) if unit_pins(manifest) else None
        record = {"builder": BUILDER, "area": area, "split": manifest["split"],
                  "manifest_sha256": hashlib.sha256(manifest_path(area).read_bytes()).hexdigest(),
                  "corpus": {"repo": scene.HUB_REPO, "revision": scene.REVISION, "archives": sources},
                  "files": {rel: manifest["files"][rel]["sha256"] for rel in FILE_RULES},
                  "derived": {rel: manifest["derived"][rel]["sha256"] for rel in DERIVED},
                  **({"units": carried} if carried is not None else {}),
                  "prepared_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        (staging / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    except (SceneError, OSError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise AreaRefused(str(exc).removeprefix("refused: ")) from None
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    from .areas import seal, unseal
    if folder.exists():
        unseal(folder)                                 # a test area's sealed folder cannot be removed
        shutil.rmtree(folder)
    staging.rename(folder)
    if manifest["split"] == "test":                    # a test area's files read only, as areas.seal leaves MapLadder's
        seal(folder)
    t_area = time.time() - t0
    env = scene_env(machine)
    try:
        scene_manifest = scene.prepare(area, env, force=force or pin_new, log=log,
                                       dataset=None if dataset is None else Path(dataset))
    except SceneError as exc:
        raise AreaRefused(f"the area's files are prepared ({folder}); its stage: "
                          f"{str(exc).removeprefix('refused: ')}") from None
    prepared = json.loads((scene_manifest.parent / "prepared.json").read_text())
    base = manifest["stage"].get("base")
    if pin_new and manifest["stage"].get("stage_sha256") is None and base:     # D3 at the level of elements
        if base.get("elements") is None:
            base["elements"] = scene.base_elements(scene_manifest.parent / "root", base["root"])
            base["elements_from"] = f"measured on the base root {base['root']} by bim_usd.check at this pin"
        bad = scene.element_problems(prepared["checks"]["obstacle_colliders"], base["elements"])
        if bad:
            for p, raw in restore.items():          # the pins as they were before this one, which is refused
                if raw is None:
                    p.unlink(missing_ok=True)
                else:
                    p.write_bytes(raw)
            raise AreaRefused(f"{area}: the stage on {base['root']}'s roots folder is refused ({scene.ELEMENTS_RULE}): "
                              + "; ".join(bad) + f" (the base stage's counts: {base['elements_from']})")
    if pin_new and manifest["stage"].get("stage_sha256") is None:
        manifest["stage"]["stage_sha256"] = prepared["stage_sha256"]
        manifest["stage"]["obstacle_colliders"] = prepared["checks"]["obstacle_colliders"]
        write_manifest(area, manifest)
    installed = json.loads((scene_manifest.parent / "installed.json").read_text())
    return {**record, "store": str(folder), "seconds_area": round(t_area, 1), "scene_manifest": str(scene_manifest),
            "stage": {"stage_sha256": prepared["stage_sha256"], "installed": installed,
                      "physics_scene": prepared["checks"]["physics_scene"]}}


# ----- check ----------------------------------------------------------------------------------------------------------
PASS, FAIL, PENDING = "PASS", "FAIL", "PENDING"
GSTAR_PENDING = ("no G* pinned yet: ./mapnav area draw <A> --pin derives it from the W0 stage's walkable field for "
                 "the reference body by one rule for every building (mapnav_runner.gstar, principle T)")
PLACES_PENDING = ("the plan names no rooms, so the floor's places come from a pinned places file (./mapnav area "
                  "places <A> --from FILE --origin TEXT --pin), else from the W0 stage's IfcSpace elements, read when "
                  "its G* is drawn (./mapnav area draw <A> --pin)")
EPISODES_PENDING = "no episodes yet: they are drawn with G* (./mapnav area draw <A> --pin)"


def check(area: str, machine=None) -> List[Tuple[str, str, str]]:
    """Every check of a BIM area and what it still waits for: [(PASS | FAIL | PENDING, check, detail)]."""
    from mapnav_eval.score import SuccessZonesError, success_zones
    out: List[Tuple[str, str, str]] = []

    def line(ok, name, detail):
        out.append((PASS if ok else FAIL, name, detail))
    try:
        manifest = read_manifest(area)
    except AreaRefused as exc:
        return [(FAIL, "manifest", str(exc))]
    c = manifest["corpus"]
    line(True, "manifest", f"{shown(manifest_path(area))}: {manifest['split']} area, {c['building']} {c['storey']} "
                           f"({c['name']}@{c['revision'][:8]}, W0 {manifest['stage']['w0']['rung']})")
    try:
        zones = success_zones(f"area_{area}")
        line(zones["scale"] == "indoor", "success zones", f"its manifest's scoring block names {zones['scale']} "
                                                          "(a building floor is indoors, O25)")
    except SuccessZonesError as exc:
        line(False, "success zones", str(exc))
    lv = manifest["levels"][LEVEL]
    line(lv.get("valid") is True, "map level", f"{LEVEL}: {lv['map']}, {lv['size_px']} px at {lv['px_per_m']} px/m; "
                                               f"the plan {'is' if lv.get('valid') else 'is NOT'} valid in the corpus")
    try:
        folder = root(area, machine, manifest)
        if not (folder / RECORD).is_file():
            raise AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
        if manifest["split"] == "test":
            from .areas import writable
            open_ = writable(folder)
            line(not open_, "store", f"{folder}; " + ("sealed: every file and folder read only" if not open_ else
                                                      f"not sealed: {open_[:5]} may be written"))
        bad = []
        units = unit_pins(manifest)
        for rel in (*FILE_RULES, *DERIVED):
            try:
                checked(folder, rel, manifest)
            except AreaRefused as exc:
                bad.append(str(exc))
        unit_places = None
        if units:
            from . import bim_units
            try:                     # the unit files checked against their pins, the places derived again from the source
                unit_places = [p for p in bim_units.stored_units(manifest, folder)["places"] if p["kind"] == "unit"]
            except AreaRefused as exc:
                bad.append(str(exc))
        n_files = len(FILE_RULES) + len(DERIVED) + len(units)
        line(not bad, "files as pinned", f"{n_files} files in {folder} match the manifest" + (
             " (the unit places as their stored source derives them)" if units else "")
             if not bad else "; ".join(bad[:3]))
        if not bad:
            places = json.loads((folder / PLACES).read_text())
            if places["places"]:
                line(len(places["places"]) == manifest["places"]["count"], "places",
                     f"{len(places['places'])} rooms of the plan as places (ids: IFC GlobalIds; no name drawn on the "
                     "map)")
            elif unit_places is not None:
                u = manifest["places"]["units"]
                sp = (manifest["gstar"] or {}).get("stage_places") or {}
                line(len(unit_places) == u["count"], "places",
                     f"the plan names no rooms; {len(unit_places)} units of the pinned places file as places "
                     f"and {u['commons']} common place(s), starts {u['starts']} ({u['source']['layout']}, "
                     + (f"made on the W0 root of sha256 {u['source']['stage_sha256'][:12]}, a "
                        if u["source"].get("stage_sha256") else f"corpus revision {u['source']['corpus_revision']}, a ")
                     + f"{u['source']['revision_match']} match; from: "
                     f"{u['source']['origin']}; no name drawn on the map); the W0 stage's IfcSpace elements are not "
                     "its places" + (f" (it gives {sp['count']})" if "count" in sp else ""))
            elif manifest["gstar"] is not None:
                n = (manifest["gstar"].get("stage_places") or {}).get("count", 0)
                out.append((PASS if n else PENDING, "places",
                            f"the plan names no rooms; the W0 stage gives {n} IfcSpace place(s)" + (
                                "" if n else ": the floor has no places, so no goals and no episodes (a places file "
                                f"gives a floor its places: ./mapnav area places {area} --from FILE --origin TEXT "
                                "--pin)")))
            else:
                out.append((PENDING, "places", PLACES_PENDING.replace("<A>", area)))
    except AreaRefused as exc:
        line(False, "store", str(exc))
    out += _stage_lines(area, manifest, machine)
    out += _draw_lines(area, manifest, machine)
    from . import bim_rungs
    out += bim_rungs.check_lines(area)                          # the world ladders (P26 part B)
    here = rungs_here_line(area, manifest, machine)
    if here is not None:
        out.append(here)
    from .bim_numbered import check_line as numbered_line
    try:
        here_folder = root(area, machine, manifest)
    except AreaRefused:
        here_folder = None
    status, detail = numbered_line(area, manifest, here_folder)
    out.append((status, "numbered plan", detail))
    from .bim_updated import check_line as updated_line
    got = updated_line(area, manifest, here_folder)            # P1's updated plans, where the floor pins them
    if got is not None:
        out.append((got[0], "updated plans", got[1]))
    from .bim_plates import check_line as plates_line
    status, detail = plates_line(area, machine)
    out.append((status, "number plates", detail))
    from .bim_requests import check_line as requests_line
    status, detail = requests_line(area, manifest, here_folder)
    out.append((status, "request sentences", detail))
    out.append((PENDING, "map parses", f"not parsed: {sorted(manifest['parses'])} (no parse cached for the plan, so "
                                       "a run whose harness reads a parse (mip_nav's default) is refused offline; a parse is a "
                                       "paid model call, made only with the owner's yes, O5; a run that reads no "
                                       "parse, e.g. mip_nav --option map_text=none, needs none)"))
    from .bim_rasters import check_line as raster_line
    status, detail = raster_line(area, manifest, here_folder)
    out.append((status, "comparison scoring", detail))
    return out


def _draw_lines(area: str, manifest: dict, machine=None) -> List[Tuple[str, str, str]]:
    """The check's G*, places-for-goals and episodes lines: as pinned (the files in this machine's store checked
    against their pins), or what the area waits for."""
    if manifest["gstar"] is None:
        return [(PENDING, "G*", GSTAR_PENDING), (PENDING, "episodes", EPISODES_PENDING)]
    g, e = manifest["gstar"], manifest["episodes"]
    s = g["summary"]
    stale = stale_pins(manifest)
    if stale:                                  # as the rungs' stale truth: PENDING, never PASS
        why = (f"pinned with other code or inputs ({'; '.join(stale)}): draw it again, ./mapnav area draw {area} "
               f"({REDRAW_HOW})")
        return [(PENDING, "G*", f"stale: {why}"), (PENDING, "episodes", f"stale: {why}"),
                drawn_here_line(area, manifest, machine)]
    out = []
    try:
        truth_ok = None
        folder = root(area, machine, manifest)
        path = folder / GSTAR_FILE
        truth_ok = path.is_file() and file_sha256(path) == g["sha256"]
    except AreaRefused:
        pass
    out.append((PASS if truth_ok else FAIL, "G*",
                f"{s['nodes']} nodes, {s['edges']} edges, {s['length_m']} m of walkway in {s['components']} "
                f"component(s), the largest {s['largest_component_m2']} m2, for the reference body "
                f"{g['reference_body']} ({g['rule'][:60]}...; mapnav_runner.gstar)"
                + ("" if truth_ok else f"; this machine's store does not hold it as pinned: ./mapnav area draw {area}")))
    out.append((PASS if g["goals"] else PENDING, "goals",
                f"{g['goals']} place(s) with a front node on G*; places from {g['places_source']}"))
    if e["rows"]:
        levels = e.get("levels") or [LEVEL]
        out.append((PASS, "episodes", f"{e['rows']} rows pinned, one per episode at {' and '.join(levels)} (sha256 "
                                      f"{e['sha256'][:12]}...)"))
    elif unit_pins(manifest):                  # a places file gave the floor goals: no episode is a fault, said so
        out.append((FAIL, "episodes", f"no episodes: the draw finds none by the rules ({e['refused']}), and the "
                                      "floor's places file gives it goals"))
    else:
        out.append((PENDING, "episodes", f"no episodes: the draw finds none by the rules ({e['refused']})"))
    out.append(drawn_here_line(area, manifest, machine))
    return out


def drawn_here_line(area: str, manifest: dict, machine=None) -> Tuple[str, str, str]:
    """Whether this machine has derived the area's pinned G*, stage places and episodes itself, and when (the store's
    record of its last draw, ``bim_episodes.DRAWN``): PASS only when the record names the pins as they are and the
    keys as they are now, and was made on this machine and interpreter (``bim_episodes.here``); files merely copied
    into the store, or drawn by other code, are PENDING (MAINTAINING 10.8:
    a pin that does not derive on this machine is found by ``./mapnav area draw <A>``, never by luck)."""
    from . import bim_episodes
    name = "drawn here"
    try:
        path = root(area, machine, manifest) / bim_episodes.DRAWN
        doc = json.loads(path.read_text()) if path.is_file() else None
    except (AreaRefused, OSError, ValueError):
        doc = None
    redo = f"./mapnav area draw {area} derives them again here and checks every byte against its pin"
    if not isinstance(doc, dict) or doc.get("schema") != bim_episodes.DRAWN_SCHEMA:
        return (PENDING, name, f"this machine has no record of drawing G* and the episodes (the store's files may "
                               f"have been copied in): {redo}")
    g, e = manifest["gstar"], manifest["episodes"] or {}
    pins = (g.get("sha256"), e.get("sha256"), (g.get("stage_places") or {}).get("sha256"))
    if (doc.get("gstar_sha256"), doc.get("episodes_sha256"), doc.get("stage_places_sha256")) != pins:
        return (PENDING, name, f"this machine last drew other pins ({doc.get('drawn_utc')}): {redo}")
    moved = [k.split(" ")[0] for k in bim_episodes.moved_keys(doc.get("keys"), bim_episodes.pin_keys(manifest))]
    held = (g.get("pin_keys") or {}).get("keys") if isinstance(g.get("pin_keys"), dict) else None
    if not moved and held != doc.get("keys"):
        return (PENDING, name, f"this machine drew these pins on {doc.get('drawn_utc')} with the code as it is now, "
                               f"and the pin records other keys: {redo}")
    if moved:
        return (PENDING, name, f"this machine drew these pins on {doc.get('drawn_utc')} with other code or inputs "
                               f"({', '.join(moved)} moved since): {redo}")
    if doc.get("here") != bim_episodes.here():
        return (PENDING, name, f"the store's record of the draw on {doc.get('drawn_utc')} was made on another machine "
                               f"or interpreter ({_here_shown(doc.get('here'))}; "
                               f"here {_here_shown(bim_episodes.here())}), and copied in: {redo}")
    how = {"pin": "the pin", "re-pin with requests": "the episodes' re-pin with their request file"}.get(
        doc.get("mode"), "a draw again")
    units = unit_pins(manifest)
    return (PASS, name, f"derived on this machine on {doc.get('drawn_utc')} ({how}, {_here_shown(doc['here'])}), "
                        "every drawn file its pinned bytes, with the keys as they are now" + (
                            f" (its places the {next(iter(units.values())).get('count')} units of its pinned places "
                            "file, both its files among the keys' inputs)" if units else ""))


def _here_shown(h) -> str:
    """A record's ``here`` (``bim_episodes.here``) as a line shows it."""
    if not isinstance(h, dict):
        return "no machine recorded"
    return f"host {h.get('host')}, Python {h.get('python')}"


RUNGS_MEASURED = "truth/RUNGS_MEASURED.json"     # the store's record of this machine's last rung truth (``run``)


def rungs_here_line(area: str, manifest: dict, machine=None) -> Optional[Tuple[str, str, str]]:
    """Whether this machine measured the committed rung truth (``data/bim/ladder_<A>.json``) itself, and when (the
    store's ``RUNGS_MEASURED``, written when ``./mapnav area rungs <A> --truth`` wrote that file): PASS when the
    record names the file's bytes as they are and was made on this machine and interpreter (``bim_episodes.here``);
    None when the area has no rung truth."""
    from . import bim_rungs
    lp = bim_rungs.ladder_path(area)
    if not lp.is_file():
        return None
    name = "rung truth here"
    try:
        path = root(area, machine, manifest) / RUNGS_MEASURED
        doc = json.loads(path.read_text()) if path.is_file() else None
    except (AreaRefused, OSError, ValueError):
        doc = None
    redo = f"./mapnav area rungs {area} --truth measures it again here"
    if not isinstance(doc, dict) or doc.get("ladder_sha256") != file_sha256(lp):
        return (PENDING, name, f"this machine has no record of measuring {shown(lp)} as it is (measured elsewhere, or "
                               f"changed since): {redo}")
    from . import bim_episodes
    if doc.get("here") != bim_episodes.here():
        return (PENDING, name, f"the store's record of measuring {shown(lp)} was made on another machine or "
                               f"interpreter ({_here_shown(doc.get('here'))}; "
                               f"here {_here_shown(bim_episodes.here())}), and copied in: {redo}")
    return (PASS, name, f"{shown(lp)} measured on this machine on {doc.get('measured_utc')} "
                        f"({_here_shown(doc['here'])})")


def _record_rungs(area: str, machine, before) -> None:
    """After ``./mapnav area rungs <A> --truth``: where it wrote the rung truth (its file is new or rewritten; a run of
    some rungs only writes none), this machine's record of it (``RUNGS_MEASURED``)."""
    from . import bim_episodes, bim_rungs
    from .areas import _write
    lp = bim_rungs.ladder_path(area)
    if not lp.is_file() or lp.stat().st_mtime_ns == before:
        return
    manifest = read_manifest(area)
    try:
        folder = root(area, machine, manifest)
    except AreaRefused:
        return
    if not folder.is_dir():
        return
    doc = {"area": area, "measured_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "ladder": shown(lp), "ladder_sha256": file_sha256(lp), "here": bim_episodes.here()}
    _write(folder, RUNGS_MEASURED, json_bytes(doc), manifest["split"])


def _stage_lines(area: str, manifest: dict, machine=None) -> List[Tuple[str, str, str]]:
    from mapnav_eval.scenes import SceneError, get
    from .scenes_cli import scene_env
    machine = machine if machine is not None else _machine()
    name = manifest["scene"]
    pinned = manifest["stage"].get("stage_sha256")
    over = machine.area_manifests.get(area)
    out = []
    if over is not None:                   # a building floor runs on its pinned stage only (round 3)
        from mapnav_eval.scenes.bim import pinned_stage_problem, prepared_manifest_problem
        from .scenes_cli import scene_env
        env = scene_env(machine)
        bad = None if not Path(over).exists() else (pinned_stage_problem(area, over, env.repo)
                                                    or prepared_manifest_problem(area, over, env))
        out.append((PASS if Path(over).exists() and not bad else FAIL, "Isaac stage",
                    f"area_manifests.{area}: {over} (the profile names it over {name})" + (f": {bad}" if bad else
                                                                                            "")))
        return out
    try:
        s = get(name, scene_env(machine))
    except SceneError as exc:
        return [(FAIL, "Isaac stage", str(exc))]
    if s.state != "ready":
        return [(FAIL, "Isaac stage", f"{name}: {'; '.join(s.problems)}")]
    from mapnav_eval.scenes.bim import pinned_stage_problem
    bad = pinned_stage_problem(area, s.manifest, scene_env(machine).repo)
    if bad:
        return [(FAIL, "Isaac stage", f"{name}: {bad}")]
    prepared = json.loads((Path(s.manifest).parent / "prepared.json").read_text())
    out.append((PASS if pinned else FAIL, "Isaac stage",
                f"{name}: {s.manifest}, identity {prepared['stage_sha256'][:12]}"
                + (" (as pinned)" if pinned else " (the manifest pins no identity yet)")))
    ps = prepared["checks"]["physics_scene"]
    from mapnav_eval.sim.physics_scene import SESSION_PATH
    out.append((PASS, "physics scene",
                f"{ps}" + ("" if ps.startswith("authored") else
                           f": a standard one is authored in the session layer at load ({SESSION_PATH}, never saved; "
                           "mapnav_eval.sim.physics_scene, recorded in the run's backend description; DECISIONS "
                           "fw-26 stage rungs)")))
    from mapnav_eval.scenes.bim import OBSTACLE_RULE, obstacle_problems
    lacking = obstacle_problems(prepared["checks"].get("obstacle_colliders"))
    out.append((PENDING if lacking else PASS, "obstacle colliders",
                ("an Isaac run is refused until a stage with those colliders is pinned: " + "; ".join(lacking)
                 + f" ({OBSTACLE_RULE})") if lacking else
                "every window, furniture, MEP and worker element carries a physics collider"))
    held, why = prepared["checks"].get("render_in_stack"), None
    if held is None:              # a prepare made before the check existed: measured now, never a forced re-install
        from mapnav_eval.scenes.bim import render_in_stack
        try:
            held = dict(render_in_stack(Path(json.loads(Path(s.manifest).read_text())["isaac_stage"])), measured="now")
        except (SceneError, OSError, ValueError, KeyError) as exc:
            why = f"{type(exc).__name__}: {exc}"
    out.append(render_line(held, area, why))
    pxr = prepared["checks"].get("pxr")
    if pxr:
        rooms = pxr["rooms_with_floor_collider"]
        covered, total = (int(x) for x in rooms.split(" of "))
        out.append((FAIL if covered != total else PASS if total else PENDING, "stage checks",
                    f"metres, Z up, {pxr['colliders']} enabled colliders; rooms with a floor collider: "
                    + (rooms if total else "not checked (no rooms to probe: the floor-collider check waits for "
                                           "places)")))
    else:
        out.append((FAIL, "stage checks", "the prepare recorded no pxr checks (./mapnav area prepare "
                                          f"{area} --force)"))
    return out


def render_line(held: Optional[dict], area: str, why: Optional[str] = None) -> Tuple[str, str, str]:
    """The area check's line for whether a layer of the root's own stack holds /Render
    (``mapnav_eval.scenes.bim.render_in_stack``): PASS when none does; PENDING when one does (every open_door on Isaac
    would be refused no_geometry). ``held`` is the prepare's record (``checks.render_in_stack``) or, for a prepare made
    before the check existed, the same walk made now from the installed root (``measured: "now"``: it opens the
    stack's layers only, so the check never asks for a floor to be installed again); None, with ``why``, when the
    prepare recorded none and it could not be measured here: PENDING."""
    name = "doors on Isaac"
    if held is None:
        return (PENDING, name, "the prepare recorded no /Render check of the root's layer stack and it could not be "
                               f"measured now ({why}; ./mapnav area prepare {area} --force records it)")
    when = " (measured now: the prepare recorded none)" if held.get("measured") == "now" else ""
    if held["layers"] or held["unresolved"]:
        what = ([f"{len(held['layers'])} layer(s) of the root's own stack hold /Render ({', '.join(held['layers'][:3])})"]
                if held["layers"] else []) + ([f"sublayers that do not resolve: {held['unresolved'][:3]}"]
                                              if held["unresolved"] else [])
        return (PENDING, name, "; ".join(what) + ": every open_door on Isaac would be refused no_geometry (the door "
                "policy's line of sight accepts Kit's render writes only where no layer of the stack holds /Render: "
                "mapnav_eval.sim.doors.stage_edits)" + when)
    return (PASS, name, f"no layer of the root's own stack ({held['layers_in_stack']} layers) holds /Render, so Kit's "
                        "render writes on Isaac are accepted by the door policy's line of sight (sim.doors.stage_edits)"
                        + when)


# ----- the command ----------------------------------------------------------------------------------------------------
def run(args, machine) -> int:
    from .exits import EXIT_FAILED, EXIT_OK, say_refused
    try:
        if args.area_command == "prepare":
            import sys
            record = prepare(args.area, Path(args.dataset) if args.dataset else None, machine=machine,
                             force=args.force, pin_new=args.pin, log=lambda line: print(line, file=sys.stderr))
            print(json.dumps(record, indent=2))
            return EXIT_OK
        if args.area_command == "draw":
            from . import bim_episodes
            import sys
            doc = bim_episodes.draw(args.area, machine=machine, pin=args.pin,
                                    requests=Path(args.requests) if getattr(args, "requests", None) else None,
                                    log=lambda line: print(line, file=sys.stderr))
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command == "places":                       # a floor's places from a places file (fw-31)
            from . import bim_units
            import sys
            doc = bim_units.place_units(args.area, Path(args.from_file), machine=machine, pin=args.pin,
                                        origin=getattr(args, "origin", None),
                                        log=lambda line: print(line, file=sys.stderr))
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command == "rungs":                        # the world ladders (P26 part B)
            from . import bim_rungs
            lp = bim_rungs.ladder_path(args.area)
            before = lp.stat().st_mtime_ns if lp.is_file() else None
            code = bim_rungs.run(args, machine)
            if code == EXIT_OK and getattr(args, "truth", False):
                _record_rungs(args.area, machine, before)
            return code
        if args.area_command == "rasters":                      # the comparison raster (D8): bim_rasters
            from . import bim_rasters
            import sys
            doc = bim_rasters.make(args.area, machine, pin=args.pin, log=lambda line: print(line, file=sys.stderr))
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command == "number":                       # the numbered plan, M0 (fw-53 (3))
            from . import bim_numbered
            import sys
            if getattr(args, "draft_requests", None):          # M0's request sentences for the owner (bim_requests)
                from . import bim_requests
                if args.pin:
                    raise AreaRefused("--draft-requests writes the floor's request file for the owner, --pin pins the "
                                      "numbered plan: one at a time")
                raw, doc = bim_requests.draft(args.area, machine)
                Path(args.draft_requests).write_bytes(raw)
                print(json.dumps({"area": args.area, "file": str(args.draft_requests), "approved": None,
                                  "sentences": doc["sentences"]}, indent=2, ensure_ascii=False))
                return EXIT_OK
            doc = bim_numbered.make(args.area, machine, pin=args.pin, log=lambda line: print(line, file=sys.stderr))
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command == "plates":                       # the number plates (fw-53 (4))
            from . import bim_plates
            import sys
            if getattr(args, "edits", None):                   # edited worlds beside the pinned (fw-61, bim_edits)
                from . import bim_edits
                if not args.pin or args.worlds or getattr(args, "height_m", None) is not None:
                    raise AreaRefused("--edits FILE pins edited worlds beside the pinned ones: it goes with --pin "
                                      "alone (no --worlds, no --height-m)")
                try:
                    doc = bim_edits.pin(args.area, machine, source=Path(args.edits),
                                        log=lambda line: print(line, file=sys.stderr))
                except bim_edits.EditsRefused as exc:
                    raise AreaRefused(str(exc)) from None
                print(json.dumps(doc, indent=2, ensure_ascii=False))
                return EXIT_OK
            if args.worlds and not args.pin:
                raise AreaRefused("--worlds names the worlds to pin: it goes with --pin")
            worlds = [w for w in (args.worlds or "").split(",") if w]
            doc = bim_plates.make(args.area, machine, pin=args.pin, worlds=worlds,
                                  height_m=getattr(args, "height_m", None),
                                  log=lambda line: print(line, file=sys.stderr))
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command == "updated":                      # the updated plans of P1 (fw-60): bim_updated
            from . import bim_updated
            import sys
            try:
                doc = bim_updated.make(args.area, machine, source=Path(args.source), pin=args.pin,
                                       generator=[Path(g) for g in args.generator or ()],
                                       approved=args.approved,
                                       log=lambda line: print(line, file=sys.stderr))
            except bim_updated.UpdatedRefused as exc:
                raise AreaRefused(str(exc)) from None
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command == "closures":                     # the closure trips (RQ3, fw-57): bim_closures
            from . import bim_closures
            import sys
            if args.source and not args.pin:
                raise AreaRefused("--from names the draft record to pin: it goes with --pin")
            if args.measure and args.source:
                raise AreaRefused("--measure measures the pinned record's trips: it takes no --from")
            try:
                doc = bim_closures.make(args.area, machine, source=Path(args.source) if args.source else None,
                                        pin=args.pin, measure=args.measure,
                                        log=lambda line: print(line, file=sys.stderr))
            except bim_closures.ClosuresRefused as exc:
                raise AreaRefused(str(exc)) from None
            print(json.dumps(doc, indent=2, ensure_ascii=False))
            return EXIT_OK
        if args.area_command != "check":
            raise AreaRefused(f"{args.area_command} is not a BIM area command")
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
              (f"; waits for: {', '.join(pending)}" if pending else ""))
    return EXIT_FAILED if failed else EXIT_OK
