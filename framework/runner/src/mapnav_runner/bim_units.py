"""A BIM floor's places from a places file (fw-31): ``./mapnav area places <A> --from FILE --origin TEXT --pin``.

    ./mapnav area places bimsixty5F5 --from FILE --origin "<who made it, how it came here>" --pin
    ./mapnav area places bimsixty5F5 --from FILE          the pinned file into this machine's store, checked

A floor whose design plan names no rooms takes its places from a places file another team derives from the building
model: apartment outlines (kind ``unit``, a goal) and shared floor such as the corridor (kind ``common``, never a
goal), with the rule of where an episode may start (``starts``: ``in_common`` or ``outside_places``). The file is
untrusted data. This module reads it in the framework's own format (``UNITS_SCHEMA``, ``OWN_FIELDS``), or in its
producer's layout by explicit names (``PRODUCER``, ``PRODUCER_FIELDS``: the BIM-USD corpus agent's places file v2), and
checks it by the framework's own measures (``check_places``, ``units_on_floor``, ``starts_problem``); the producer's
own flags are an extra refusal, each by name. The producer's layout v3 (``PRODUCER_V3``, ``PRODUCER_V3_FIELDS``: its
rooms, units and doors apart) is read too: its units are the places, and it names no corpus revision but the sha256 of
the W0 root it was made on, which must be the floor's (``stage_match``). It writes two files into the area store's
``truth/`` and pins them in the manifest's ``places.units`` (``units_block``); every reader checks both and derives
the places again from the stored source (``stored_units``).

The outlines must already be in the W0 stage's world frame, metres, z up: the file says so in ``frame`` (refused
otherwise), and nothing here transforms a point. What holds out a file that is not: the producer's transform evidence,
read by its exact fields (``transform.max_err_m``, ``n_err_over_1cm``, ``n_missing_in_stage``, ``n_checked``), and
``stage_w0``'s file name, which must be the floor's W0 root's; the floor's own truth (``units_on_floor``: each unit's
standable share inside the footprint, each place's floor height) catches a file of another storey or off the
building, but not one shifted by about a metre, mirrored, or scaled with a consistent area (docs/KNOWN_GAPS.md).

This module is outside the draw's hashed code (``bim_episodes.DRAW_CODE``): an edit to a threshold, a status word or a
layout here moves no floor's pin keys. What the drawn bytes depend on of a places file, the derivation of its places
(``bim_episodes.unit_places``) and its start rules (``bim_episodes.start_rule_of``), stays there; an edit of those
moves every floor's ``draw_code_sha256`` (MAINTAINING 5.38)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

UNITS_SOURCE = "truth/unit_places_source.json"   # the accepted file's bytes as received (places.units.source)
UNIT_PLACES = "truth/unit_places.json"           # its places, derived (places.units)
UNITS_SCHEMA = "mapnav.bim_units_source/1"       # the places file the framework accepts (``units_source``)
PRODUCER = "bim-usd-corpus places v2"            # the BIM-USD corpus agent's places file, its layout v2
PRODUCER_V3 = "bim-usd-corpus places v3"         # its layout v3: rooms, units and the corridor apart (fw-56 (7))
STAGE_FRAME = "stage world, metres, z up"        # the only frame a places file's outlines may be in

# ----- the thresholds (none is hashed: an edit here moves no floor's pin keys) -----------------------------------------
UNITS_MAX_BYTES = 4 * 1024 * 1024    # read no more: sixty5's file is 32 KB for 8 units, so this holds about 1000
UNIT_COORD_MAX_M = 100000.0          # a coordinate farther from the origin is no building's (a scale or frame error)
UNIT_OVERLAP_MAX_M2 = 0.5            # two places may share at most this area, unscaled (a sliver along a wall; outlines
                                     # drawn to a party wall's outer faces share its thickness x its length: refused)
UNIT_AREA_REL_TOL = 0.01             # an outline's area agrees with the file's area_m2 within 1 % ...
UNIT_AREA_ABS_TOL_M2 = 0.05          # ... or this, whichever is larger (a wrong scale is a factor, never 1 %)
UNIT_STANDABLE_MIN = 0.5             # a unit: at least this share of its area standable floor inside the footprint
TRANSFORM_ERROR_MAX_M = 0.01         # the producer's stated transform error over this is a refusal (its own count is
                                     # of errors over 1 cm)
NAME_MAX = 200                       # an id, a name or an origin text longer than this is refused
PLACES_MAX = 512                     # a file of more places is refused before their pairwise overlaps are measured
N_CHECKED_MAX = 10 ** 9              # the producer's transform.n_checked over this is refused (it reaches the manifest)
WRITTEN_MAX = 40                     # the producer's ``written`` (an ISO date-time) longer than this is refused
UNITS_LOOSENESS = ("a unit's outline is the apartment's whole outline: its interior walls and shafts lie inside it, so "
                   "its standable floor is less than its area (about 0.8 of it on sixty5's floor), and a robot inside the "
                   "outline may stand in any of its rooms")

# ----- the fields read: every one named, with its kind (everything else in a file is ignored) -------------------------
# kinds: name (a non-empty printable string, no control, format or bidi character, no outer whitespace, at most
# NAME_MAX), text (a string), number (finite, not a
# bool), count (an int, not a bool), bool, list, object, ring (a list of [x, y] points), rings (a list of rings),
# sha256 (64 lower-case hex), datetime (an ISO date-time with its offset, at most WRITTEN_MAX characters)
OWN_FIELDS = {"schema": "text", "building": "name", "storey": "name", "corpus_revision": "name", "frame": "text",
              "starts": "text", "places": "list"}
OWN_PLACE_FIELDS = {"id": "name", "name": "name", "kind": "text", "outline": "ring", "finished_floor_m": "number",
                    "area_m2": "number"}
OWN_PLACE_OPTIONAL = {"holes": ("rings", [])}    # optional in the framework's own format, default no hole
PRODUCER_SIGNATURE = ("corridor_shared", "shared_pieces_rule_v2", "transform", "stage_w0", "extract_tool_sha256",
                      "finalize_tool_sha256")    # with version "v2": the producer's file, else refused by name
PRODUCER_FIELDS = {"version": "text", "building": "name", "storey": "name", "corpus_revision": "name",
                   "frame": "text", "stage_w0": "text", "transform": "object", "places": "list",
                   "corridor_shared": "object", "floor": "object", "unowned_finish_slabs": "list",
                   "supersedes_v1": "object", "written": "datetime", "extract_tool_sha256": "sha256",
                   "finalize_tool_sha256": "sha256", "extract_json_sha256": "sha256"}
PRODUCER_TRANSFORM_FIELDS = {"max_err_m": "number", "n_err_over_1cm": "count", "n_missing_in_stage": "count",
                             "n_checked": "count", "world_prim_matrix_is_identity": "bool"}
PRODUCER_PLACE_FIELDS = {"id": "name", "name": "name", "outline": "ring", "holes": "rings",
                         "finished_floor_m": "number", "area_m2": "number", "status": "text", "contiguous": "bool",
                         "overlaps_corridor": "bool", "flags": "list", "extra_parts": "list"}
PRODUCER_CORRIDOR_FIELDS = {"outline_parts": "list"}
PRODUCER_PART_FIELDS = {"outer": "ring", "holes": "rings", "area_m2": "number"}
PRODUCER_FLOOR_FIELDS = {"finish_top_m": "number"}
PRODUCER_SUPERSEDES_FIELDS = {"sha256": "sha256"}
PRODUCER_STATUS_OK = "ok"            # a unit's status that says nothing is wrong
# ----- the producer's layout v3 (``PRODUCER_V3``): its own tables, every field by name ------------------------------
PRODUCER_V3_SIGNATURE = ("units", "corridor_shared", "rooms_info", "gates", "verdict", "stage", "stage_sha256",
                         "extract_tool_sha256", "finalize_tool_sha256")    # with version "v3": the v3 file
PRODUCER_V3_FIELDS = {"version": "text", "building": "name", "storey": "name", "frame": "text", "stage": "text",
                      "stage_sha256": "sha256", "transform": "object", "units": "list", "corridor_shared": "object",
                      "floor": "object", "orphan_rooms": "list", "gates": "object", "verdict": "object",
                      "supersedes_v2": "object", "written": "datetime", "extract_tool_sha256": "sha256",
                      "finalize_tool_sha256": "sha256", "extract_json_sha256": "sha256"}
PRODUCER_V3_UNIT_FIELDS = {"id": "name", "name": "name", "outline": "ring", "holes": "rings", "floor_level_m": "number",
                           "area_m2": "number", "status": "text", "flags": "list", "extra_parts": "list"}
PRODUCER_V3_VERDICT_FIELDS = {"ok": "bool", "gates_pass": "bool", "negs_fail_for_stated_reason": "bool"}
PRODUCER_V3_GATE_FIELDS = {"pass": "bool"}
PRODUCER_V3_FLAGGED = "flagged"      # a v3 unit's status when it carries flags
# a v3 unit flag that states the outcome of the producer's registered rule, not a fault: CLOSET-1, "a common room
# whose every door or passage leads into one unit joins it (flag closet_joined)"; written "closet_joined:<count>"
PRODUCER_V3_RULE_FLAGS = ("closet_joined",)
STARTS = ("in_common", "outside_places")
LAYOUT_RULE = {
    UNITS_SCHEMA: f"{UNITS_SCHEMA}: read as it is (OWN_FIELDS, OWN_PLACE_FIELDS; holes optional)",
    PRODUCER: ("the BIM-USD corpus agent's places file v2 (PRODUCER_FIELDS): its places each a unit (id, name, outline, "
               "holes, finished_floor_m, area_m2), each outline part of its corridor_shared a common place (its "
               "finished floor the file's floor.finish_top_m), starts in_common; its transform, status, contiguous, "
               "overlaps_corridor, flags, extra_parts, unowned_finish_slabs and frame the producer's flags; its "
               "stage_w0's file name the floor's W0 root's; everything else ignored"),
    PRODUCER_V3: ("the BIM-USD corpus agent's places file v3 (PRODUCER_V3_FIELDS): its units each a unit (id, name, "
                  "outline, holes, floor_level_m as the finished floor, area_m2), each outline part of its "
                  "corridor_shared a common place (its finished floor the file's floor.finish_top_m), starts "
                  "in_common; its transform, verdict, gates, orphan_rooms, each unit's status, flags (a rule's "
                  "outcome, closet_joined, accepted and recorded) and extra_parts the producer's flags; its stage's "
                  "file name the floor's W0 root's and its stage_sha256 that root's sha256 (it names no corpus "
                  "revision); its rooms, doors and everything else ignored"),
}


def _refused():
    from .bim_areas import AreaRefused
    return AreaRefused


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _short(v) -> str:
    s = repr(v)
    return s if len(s) <= 80 else s[:77] + "..."


# ----- reading -------------------------------------------------------------------------------------------------------
def _no_constant(name: str):
    raise ValueError(f"{name} is no number (NaN and Infinity are refused)")


def _finite_float(text: str) -> float:
    v = float(text)
    if not math.isfinite(v):
        raise ValueError(f"{text} is no finite number")
    if v == 0.0 and any(ch in "123456789" for ch in text.lower().split("e")[0]):
        raise ValueError(f"{text} underflows to zero")
    return v


def _unique_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"the key {k!r} is given twice in one object")
        out[k] = v
    return out


def read_units_file(path: Path) -> bytes:
    """A places file's bytes, refused over ``UNITS_MAX_BYTES`` before any parsing (at most that many read)."""
    try:
        with open(path, "rb") as f:
            raw = f.read(UNITS_MAX_BYTES + 1)
    except OSError as exc:
        raise _refused()(f"the places file {path}: {exc}") from None
    if len(raw) > UNITS_MAX_BYTES:
        raise _refused()(f"the places file {path} is over the cap of {UNITS_MAX_BYTES} bytes (untrusted data is read "
                         "no further)")
    return raw


def parse(raw: bytes) -> dict:
    """The file's JSON object: UTF-8, no NaN or Infinity, no number too large to be finite or underflowing to zero, no
    key twice in an object, no nesting deeper than the parser reads (each a refusal with its reason, never a crash)."""
    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_no_constant, parse_float=_finite_float,
                         object_pairs_hook=_unique_keys)
    except RecursionError:
        raise _refused()("the places file nests deeper than the parser reads (refused, not read)") from None
    except (UnicodeDecodeError, ValueError) as exc:
        raise _refused()(f"the places file is not JSON as the format reads it: {exc}") from None
    if not isinstance(doc, dict):
        raise _refused()("the places file is not a JSON object")
    return doc


def _number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{what} is {_short(v)}, not a number")
    if isinstance(v, int) and abs(v) > UNIT_COORD_MAX_M:
        raise ValueError(f"{what} is {_short(v)}, farther than {UNIT_COORD_MAX_M:g} m")
    f = float(v)
    if not math.isfinite(f) or abs(f) > UNIT_COORD_MAX_M:
        raise ValueError(f"{what} is {_short(v)}, farther than {UNIT_COORD_MAX_M:g} m")
    return f


def _ring(v, what: str) -> List[List[float]]:
    if not isinstance(v, list) or not all(isinstance(p, list) and len(p) == 2 for p in v):
        raise ValueError(f"{what} is not a list of [x, y] points")
    return [[_number(p[0], f"{what} x"), _number(p[1], f"{what} y")] for p in v]


def _value(obj: dict, key: str, kind: str, where: str):
    """``obj[key]`` read as ``kind`` (module's field kinds); a ValueError naming ``where.key`` when absent or of another
    kind."""
    what = f"{where}.{key}" if where else key
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"{what} is absent")
    v = obj[key]
    if kind == "name":
        if not isinstance(v, str) or not v or v != v.strip() or len(v) > NAME_MAX:
            raise ValueError(f"{what} is {_short(v)}: a name is a non-empty string, at most {NAME_MAX} characters, "
                             "with no space before or after it")
        if not v.isprintable():
            raise ValueError(f"{what} is {_short(v)}: a name is printable text (no control, format or bidi "
                             "character)")
        return v
    if kind == "text":
        if not isinstance(v, str):
            raise ValueError(f"{what} is {_short(v)}, not a string")
        return v
    if kind == "number":
        return _number(v, what)
    if kind == "count":
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{what} is {_short(v)}, not an integer")
        return v
    if kind == "bool":
        if not isinstance(v, bool):
            raise ValueError(f"{what} is {_short(v)}, not true or false")
        return v
    if kind == "list":
        if not isinstance(v, list):
            raise ValueError(f"{what} is {_short(v)}, not a list")
        return v
    if kind == "object":
        if not isinstance(v, dict):
            raise ValueError(f"{what} is {_short(v)}, not an object")
        return v
    if kind == "ring":
        return _ring(v, what)
    if kind == "rings":
        if not isinstance(v, list):
            raise ValueError(f"{what} is {_short(v)}, not a list of rings")
        return [_ring(r, f"{what}[{j}]") for j, r in enumerate(v)]
    if kind == "sha256":
        if not (isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)):
            raise ValueError(f"{what} is {_short(v)}, not a sha256 (64 lower-case hex characters)")
        return v
    if kind == "datetime":
        try:
            ok = isinstance(v, str) and len(v) <= WRITTEN_MAX and dt.datetime.fromisoformat(v).tzinfo is not None
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"{what} is {_short(v)}, not an ISO date-time with its offset of at most {WRITTEN_MAX} "
                             "characters")
        return v
    raise RuntimeError(f"no field kind {kind}")


def _fields(obj, table: dict, where: str) -> dict:
    return {k: _value(obj, k, kind, where) for k, kind in table.items()}


def _w0_file_names(manifest: dict) -> List[str]:
    """The file names of the area's W0 root and, for a W0 on a roots folder (BIM-USD v0.2.1), of its base root, which
    the new root composes unchanged (``scenes.bim.base_problems``): a places file made on either stage names one."""
    w0 = ((manifest.get("stage") or {}).get("w0") or {})
    return [PurePosixPath(r).name for r in (w0.get("root"), w0.get("base_root")) if isinstance(r, str) and r]


def revision_match(rev, corpus: dict) -> Optional[str]:
    """How a places file's corpus revision ``rev`` matches an area's ``corpus`` block: ``full`` (its revision),
    ``prefix`` (a prefix of it of at least 8 characters), ``unchanged_since`` (the block's ``unchanged_since``, or such
    a prefix of it: the revision since which the floor's plan files and W0 base root are these bytes,
    ``bim_areas.UNCHANGED_RULE``), else None."""
    if not isinstance(rev, str) or not rev:
        return None
    full, since = corpus.get("revision"), corpus.get("unchanged_since")
    if rev == full:
        return "full"
    if isinstance(full, str) and len(rev) >= 8 and full.startswith(rev):     # the pinned revision is 40 hex
        return "prefix"
    if isinstance(since, str) and (rev == since or (len(rev) >= 8 and since.startswith(rev))):
        return "unchanged_since"
    return None


def stage_match(sha, w0) -> Optional[str]:
    """``stage_sha256`` when ``sha`` is the sha256 of the floor's W0 root or of its base root (``w0``: the manifest's
    ``stage.w0``, or a re-pin's new one), else None: how a places file that names the stage it was made on, and no
    corpus revision (the producer's layout v3), is matched to the floor."""
    w0 = w0 if isinstance(w0, dict) else {}
    ok = isinstance(sha, str) and len(sha) == 64 and sha in (w0.get("root_sha256"), w0.get("base_root_sha256"))
    return "stage_sha256" if ok else None


def source_match(source: dict, corpus: dict, w0) -> Optional[str]:
    """How a places file (its reading, or the manifest's ``places.units.source``) matches the floor: by the stage it
    names (``stage_match``) when it names one (v3), else by its corpus revision (``revision_match``)."""
    if isinstance(source.get("stage_sha256"), str):
        return stage_match(source["stage_sha256"], w0)
    return revision_match(source.get("corpus_revision"), corpus)


def units_source(raw: bytes, manifest: dict) -> dict:
    """A places file's bytes read into the framework's own form (``{schema, layout, building, storey, corpus_revision,
    revision_match, frame, starts, places: [{id, name, kind, outline, holes, finished_floor_m, area_m2}], producer,
    stage_w0}``, and ``stage_sha256`` for a v3 file): in the framework's own format (``schema`` = ``UNITS_SCHEMA``) or
    the producer's layout (``PRODUCER``: ``version`` "v2" and every field of ``PRODUCER_SIGNATURE``; ``PRODUCER_V3``:
    ``version`` "v3" and every field of ``PRODUCER_V3_SIGNATURE``), any other refused by name; every field read named
    in its table, an absent field or one of another kind refused naming it; checked against the floor's manifest (the
    building and storey its ``corpus``'s; the corpus revision its whole revision or a prefix of it of at least 8
    characters, ``revision_match``, or for v3, which names none, the stage's sha256 its W0 root's, ``stage_match``)
    and, for the producer's layouts, against its own flags (``producer_flags``, ``producer_flags_v3``) and the W0 root
    file name. Raises ``AreaRefused`` with the reason."""
    AreaRefused = _refused()
    doc = parse(raw)
    if "schema" in doc:
        if doc["schema"] != UNITS_SCHEMA:
            raise AreaRefused(f"the places file's schema is {_short(doc['schema'])}, not {UNITS_SCHEMA}")
        layout = UNITS_SCHEMA
    elif doc.get("version") == "v2":
        missing = [k for k in PRODUCER_SIGNATURE if k not in doc]
        if missing:
            raise AreaRefused(f"the places file calls itself version v2 but is not the {PRODUCER} layout: it lacks "
                              f"{missing}")
        layout = PRODUCER
    elif doc.get("version") == "v3":
        missing = [k for k in PRODUCER_V3_SIGNATURE if k not in doc]
        if missing:
            raise AreaRefused(f"the places file calls itself version v3 but is not the {PRODUCER_V3} layout: it lacks "
                              f"{missing}")
        layout = PRODUCER_V3
    else:
        raise AreaRefused(f"the places file is neither {UNITS_SCHEMA} (it names no schema) nor the {PRODUCER} or "
                          f"{PRODUCER_V3} layout (its version: {_short(doc.get('version'))})")
    try:
        out = (_own(doc) if layout == UNITS_SCHEMA else _producer(doc, manifest) if layout == PRODUCER
               else _producer_v3(doc))
    except ValueError as exc:
        raise AreaRefused(f"the places file ({layout}): {exc}") from None
    out.update(schema=UNITS_SCHEMA, layout=layout)
    c = manifest.get("corpus") or {}
    for k in ("building", "storey"):
        if out[k] != c.get(k):
            raise AreaRefused(f"the places file is of {k} {_short(out[k])}, the area's is {_short(c.get(k))}")
    full, rev = c.get("revision"), out["corpus_revision"]
    w0 = (manifest.get("stage") or {}).get("w0") or {}
    out["revision_match"] = source_match(out, c, w0)
    if out["revision_match"] is None and layout == PRODUCER_V3:
        raise AreaRefused(f"the places file was made on the stage of sha256 {out['stage_sha256']}, which is neither "
                          f"the area's W0 root ({w0.get('root_sha256')}) nor its base root "
                          f"({w0.get('base_root_sha256')}); it names no corpus revision to match instead")
    if out["revision_match"] is None:
        raise AreaRefused(f"the places file's corpus revision {_short(rev)} is neither the area's revision {full} nor "
                          f"its unchanged_since {c.get('unchanged_since')}, nor a prefix of one of at least 8 "
                          "characters")
    if out["frame"] != STAGE_FRAME:
        raise AreaRefused(f"the places file's frame is {_short(out['frame'])}, not {STAGE_FRAME!r} (the outlines must "
                          "already be in the W0 stage's world frame)")
    if out["starts"] not in STARTS:
        raise AreaRefused(f"the places file's starts is {_short(out['starts'])}, not one of {list(STARTS)}")
    kinds = [p["kind"] for p in out["places"]]
    if len(kinds) > PLACES_MAX:
        raise AreaRefused(f"the places file holds {len(kinds)} places, over the limit of {PLACES_MAX} (refused before "
                          "their pairwise overlaps are measured)")
    if "unit" not in kinds:
        raise AreaRefused("the places file holds no place of kind unit (no goal)")
    if out["starts"] == "in_common" and "common" not in kinds:
        raise AreaRefused("the places file declares starts in_common and holds no place of kind common")
    if out["producer"] is not None:
        wrong = (producer_flags_v3 if layout == PRODUCER_V3 else producer_flags)(out["producer"]["read"])
        if wrong:
            raise AreaRefused("the places file's producer says something is wrong: " + "; ".join(wrong))
        w0 = _w0_file_names(manifest)
        if out["stage_w0"] not in w0:
            raise AreaRefused(f"the places file was made on the stage {_short(out['stage_w0'])}, the area's W0 root is "
                              f"{' on its base '.join(_short(n) for n in w0) or None} (its file name names its "
                              "content)")
    return out


def _own(doc: dict) -> dict:
    top = _fields(doc, OWN_FIELDS, "")
    places = []
    for k, e in enumerate(top["places"]):
        p = _fields(e, OWN_PLACE_FIELDS, f"places[{k}]")
        kind, default = OWN_PLACE_OPTIONAL["holes"]
        p["holes"] = _value(e, "holes", kind, f"places[{k}]") if isinstance(e, dict) and "holes" in e else list(default)
        if p["kind"] not in ("unit", "common"):
            raise ValueError(f"places[{k}].kind is {_short(p['kind'])}, not unit or common")
        places.append(p)
    return {"building": top["building"], "storey": top["storey"], "corpus_revision": top["corpus_revision"],
            "frame": top["frame"], "starts": top["starts"], "places": places, "producer": None, "stage_w0": None}


def _producer(doc: dict, manifest: dict) -> dict:
    top = _fields(doc, PRODUCER_FIELDS, "")
    transform = _fields(top["transform"], PRODUCER_TRANSFORM_FIELDS, "transform")
    floor = _fields(top["floor"], PRODUCER_FLOOR_FIELDS, "floor")
    supersedes = _fields(top["supersedes_v1"], PRODUCER_SUPERSEDES_FIELDS, "supersedes_v1")
    corridor = _fields(top["corridor_shared"], PRODUCER_CORRIDOR_FIELDS, "corridor_shared")
    places, flags = [], {}
    for k, e in enumerate(top["places"]):
        p = _fields(e, PRODUCER_PLACE_FIELDS, f"places[{k}]")
        places.append({"id": p["id"], "name": p["name"], "kind": "unit", "outline": p["outline"], "holes": p["holes"],
                       "finished_floor_m": p["finished_floor_m"], "area_m2": p["area_m2"]})
        flags[p["id"]] = {f: p[f] for f in ("status", "contiguous", "overlaps_corridor", "flags", "extra_parts")}
    for k, e in enumerate(corridor["outline_parts"]):
        part = _fields(e, PRODUCER_PART_FIELDS, f"corridor_shared.outline_parts[{k}]")
        places.append({"id": f"corridor_shared.{k}", "name": f"corridor (shared, part {k})", "kind": "common",
                       "outline": part["outer"], "holes": part["holes"], "finished_floor_m": floor["finish_top_m"],
                       "area_m2": part["area_m2"]})
    stage = top["stage_w0"].replace("\\", "/")
    recorded = {"extract_tool_sha256": top["extract_tool_sha256"], "finalize_tool_sha256": top["finalize_tool_sha256"],
                "extract_json_sha256": top["extract_json_sha256"], "supersedes_v1_sha256": supersedes["sha256"],
                "written": top["written"], "transform": transform,
                "units_checked": len(flags), "unowned_finish_slabs": len(top["unowned_finish_slabs"])}
    return {"building": top["building"], "storey": top["storey"], "corpus_revision": top["corpus_revision"],
            "frame": top["frame"], "starts": "in_common", "places": places, "stage_w0": PurePosixPath(stage).name,
            "producer": {"recorded": recorded,
                         "read": {"transform": transform, "units": flags,
                                  "unowned_finish_slabs": top["unowned_finish_slabs"]}}}


def _producer_v3(doc: dict) -> dict:
    top = _fields(doc, PRODUCER_V3_FIELDS, "")
    transform = _fields(top["transform"], PRODUCER_TRANSFORM_FIELDS, "transform")
    floor = _fields(top["floor"], PRODUCER_FLOOR_FIELDS, "floor")
    supersedes = _fields(top["supersedes_v2"], PRODUCER_SUPERSEDES_FIELDS, "supersedes_v2")
    corridor = _fields(top["corridor_shared"], PRODUCER_CORRIDOR_FIELDS, "corridor_shared")
    verdict = _fields(top["verdict"], PRODUCER_V3_VERDICT_FIELDS, "verdict")
    gates = {name: _fields(g, PRODUCER_V3_GATE_FIELDS, f"gates.{name}")["pass"] for name, g in top["gates"].items()}
    if not gates:
        raise ValueError("gates names no gate")
    places, flags = [], {}
    for k, e in enumerate(top["units"]):
        p = _fields(e, PRODUCER_V3_UNIT_FIELDS, f"units[{k}]")
        places.append({"id": p["id"], "name": p["name"], "kind": "unit", "outline": p["outline"], "holes": p["holes"],
                       "finished_floor_m": p["floor_level_m"], "area_m2": p["area_m2"]})
        flags[p["id"]] = {f: p[f] for f in ("status", "flags", "extra_parts")}
    for k, e in enumerate(corridor["outline_parts"]):
        part = _fields(e, PRODUCER_PART_FIELDS, f"corridor_shared.outline_parts[{k}]")
        places.append({"id": f"corridor_shared.{k}", "name": f"corridor (shared, part {k})", "kind": "common",
                       "outline": part["outer"], "holes": part["holes"], "finished_floor_m": floor["finish_top_m"],
                       "area_m2": part["area_m2"]})
    stage = top["stage"].replace("\\", "/")
    rule_flags = {uid: [w for w in f["flags"] if isinstance(w, str) and w.split(":", 1)[0] in PRODUCER_V3_RULE_FLAGS]
                  for uid, f in flags.items()}
    recorded = {"extract_tool_sha256": top["extract_tool_sha256"], "finalize_tool_sha256": top["finalize_tool_sha256"],
                "extract_json_sha256": top["extract_json_sha256"], "supersedes_v2_sha256": supersedes["sha256"],
                "written": top["written"], "transform": transform, "verdict": verdict, "gates": gates,
                "units_checked": len(flags), "orphan_rooms": len(top["orphan_rooms"]),
                "rule_flags": {uid: w for uid, w in rule_flags.items() if w}}
    return {"building": top["building"], "storey": top["storey"], "corpus_revision": None, "frame": top["frame"],
            "starts": "in_common", "places": places, "stage_w0": PurePosixPath(stage).name,
            "stage_sha256": top["stage_sha256"],
            "producer": {"recorded": recorded,
                         "read": {"transform": transform, "units": flags, "verdict": verdict, "gates": gates,
                                  "orphan_rooms": top["orphan_rooms"]}}}


def _transform_flags(t: dict) -> List[str]:
    """The producer's transform evidence that says something is wrong (every producer layout's first flags)."""
    out = []
    if t["max_err_m"] < 0:
        out.append(f"transform.max_err_m is {t['max_err_m']}, not a non-negative number")
    if not t["max_err_m"] <= TRANSFORM_ERROR_MAX_M:
        out.append(f"transform.max_err_m is {t['max_err_m']} (over {TRANSFORM_ERROR_MAX_M} m)")
    for k in ("n_err_over_1cm", "n_missing_in_stage"):
        if t[k] != 0:
            out.append(f"transform.{k} is {t[k]}, not 0")
    if not t["n_checked"] > 0:
        out.append(f"transform.n_checked is {t['n_checked']}, not a positive count")
    if t["n_checked"] > N_CHECKED_MAX:
        out.append(f"transform.n_checked is over {N_CHECKED_MAX}")
    if t["world_prim_matrix_is_identity"] is not True:
        out.append("transform.world_prim_matrix_is_identity is not true")
    return out


def producer_flags_v3(read: dict) -> List[str]:
    """What the producer's v3 file says is wrong, each by its name (an extra refusal, as ``producer_flags``): the
    transform's evidence (``_transform_flags``); ``verdict.ok``, ``gates_pass`` or ``negs_fail_for_stated_reason`` not
    true; a gate whose ``pass`` is not true; ``orphan_rooms`` not empty; a unit's ``extra_parts`` not empty (one outline
    per unit), a flag that is not the outcome of a registered rule (``PRODUCER_V3_RULE_FLAGS``), or a ``status`` other
    than ``PRODUCER_STATUS_OK`` with no flag and ``PRODUCER_V3_FLAGGED`` with only such flags. One line each."""
    out = _transform_flags(read["transform"])
    for k, v in read["verdict"].items():
        if v is not True:
            out.append(f"verdict.{k} is not true")
    for name, ok in read["gates"].items():
        if ok is not True:
            out.append(f"gates.{name}.pass is not true")
    if read["orphan_rooms"]:
        out.append(f"orphan_rooms is {_short(read['orphan_rooms'])}, not empty")
    for uid, f in read["units"].items():
        other = [w for w in f["flags"] if not (isinstance(w, str) and w.split(":", 1)[0] in PRODUCER_V3_RULE_FLAGS)]
        if other:
            out.append(f"unit {uid}'s flags hold {_short(other)}, not the outcome of a registered rule "
                       f"({', '.join(PRODUCER_V3_RULE_FLAGS)})")
        want = PRODUCER_V3_FLAGGED if f["flags"] else PRODUCER_STATUS_OK
        if f["status"] != want:
            out.append(f"unit {uid}'s status is {_short(f['status'])}, not {want!r}")
        if f["extra_parts"]:
            out.append(f"unit {uid}'s extra_parts is {_short(f['extra_parts'])}, not empty")
    return out


def producer_flags(read: dict) -> List[str]:
    """What the producer itself says is wrong, each by its name (an extra refusal, never the check: ``check_places``
    and ``units_on_floor`` measure for themselves): the transform's ``max_err_m`` negative or over
    ``TRANSFORM_ERROR_MAX_M`` (exactly the limit is accepted), ``n_err_over_1cm`` or ``n_missing_in_stage`` not 0,
    ``n_checked`` not positive or over ``N_CHECKED_MAX``, ``world_prim_matrix_is_identity``
    not true; a unit's ``status`` not ``PRODUCER_STATUS_OK``, ``contiguous`` not true, ``overlaps_corridor`` not false,
    ``flags`` or ``extra_parts`` (the framework takes one outline per unit) not empty; ``unowned_finish_slabs`` not
    empty. One line each."""
    out = _transform_flags(read["transform"])
    for uid, f in read["units"].items():
        if f["status"] != PRODUCER_STATUS_OK:
            out.append(f"unit {uid}'s status is {_short(f['status'])}, not {PRODUCER_STATUS_OK!r}")
        if f["contiguous"] is not True:
            out.append(f"unit {uid}'s contiguous is not true")
        if f["overlaps_corridor"] is not False:
            out.append(f"unit {uid}'s overlaps_corridor is not false")
        for k in ("flags", "extra_parts"):
            if f[k]:
                out.append(f"unit {uid}'s {k} is {_short(f[k])}, not empty")
    if read["unowned_finish_slabs"]:
        out.append(f"unowned_finish_slabs is {_short(read['unowned_finish_slabs'])}, not empty")
    return out


# ----- the framework's own checks of the file ------------------------------------------------------------------------
def _ring_problem(ring) -> Optional[str]:
    """Why a ring (rounded) is no outline: not closed, under 3 distinct points, of no area, crossing itself."""
    from shapely.geometry import LinearRing
    from .bim_episodes import exact_ring_area
    if len(ring) < 4 or ring[0] != ring[-1]:
        return "is not a closed ring (its last point is not its first)"
    if len({tuple(p) for p in ring[:-1]}) < 3:
        return "has fewer than 3 distinct points"
    if exact_ring_area(ring) <= 0.0:
        return "encloses no area"
    if not LinearRing(ring).is_simple:
        return "crosses itself"
    return None


def check_places(src: dict, doc: dict) -> None:
    """The framework's own checks of a places file's places (``src``, and ``doc`` derived from it by
    ``bim_episodes.unit_places``, points rounded): ids and names unique, also after Unicode NFC normalisation and
    with their case and spaces set aside; every ring closed, simple, of 3 distinct points and some area, the holes inside their outline (one polygon
    per place, its holes its later rings); an inside point; each area within ``UNIT_AREA_REL_TOL`` (at least
    ``UNIT_AREA_ABS_TOL_M2``) of the file's ``area_m2``; no two places, whatever their kinds, sharing more than
    ``UNIT_OVERLAP_MAX_M2``. Raises ``AreaRefused`` with the reason."""
    from shapely.geometry import Polygon
    from shapely.validation import explain_validity
    AreaRefused = _refused()
    for kind in ("id", "name"):
        seen: Dict[str, str] = {}
        for p in src["places"]:
            key = unicodedata.normalize("NFC", p[kind]).strip().casefold()
            if key in seen:
                raise AreaRefused(f"the places file names {kind}s {seen[key]!r} and {p[kind]!r}, one {kind} twice "
                                  "(their Unicode normal form, case and spaces set aside)")
            seen[key] = p[kind]
    stated = {p["id"]: p["area_m2"] for p in src["places"]}
    polys = []
    for p in doc["places"]:
        rings = p["footprint_rings"]
        for j, r in enumerate(rings):
            why = _ring_problem(r)
            if why:
                raise AreaRefused(f"{p['kind']} {p['id']}: its {'outline' if j == 0 else f'hole {j - 1}'} {why}")
        poly = Polygon(rings[0], rings[1:])
        if not poly.is_valid:
            raise AreaRefused(f"{p['kind']} {p['id']}: its holes do not lie inside its outline as one polygon "
                              f"({explain_validity(poly)})")
        if p["inner_point"] is None:
            raise AreaRefused(f"{p['kind']} {p['id']}: its outline has no inside point")
        tol = max(UNIT_AREA_ABS_TOL_M2, UNIT_AREA_REL_TOL * abs(stated[p["id"]]))
        if not abs(p["area_m2"] - stated[p["id"]]) <= tol:
            raise AreaRefused(f"{p['kind']} {p['id']}: its outline encloses {p['area_m2']:.4f} m2, the file states "
                              f"{stated[p['id']]} m2 (more than {tol:.4f} m2 apart: a wrong frame or scale?)")
        polys.append((p, poly))
    for a in range(len(polys)):
        for b in range(a + 1, len(polys)):
            shared = polys[a][1].intersection(polys[b][1]).area
            if shared > UNIT_OVERLAP_MAX_M2:
                pa, pb = polys[a][0], polys[b][0]
                raise AreaRefused(f"{pa['kind']} {pa['id']} and {pb['kind']} {pb['id']} share {shared:.3f} m2 (over "
                                  f"{UNIT_OVERLAP_MAX_M2} m2)")


def unit_places_bytes(raw: bytes, manifest: dict) -> Tuple[dict, dict, bytes]:
    """(the accepted source, its places document, that document's bytes) of a places file's bytes for an area: read
    (``units_source``), derived (``bim_episodes.unit_places``) and checked (``check_places``)."""
    from . import bim_areas, bim_episodes
    src = units_source(raw, manifest)
    doc = bim_episodes.unit_places(src, manifest["area"], _sha(raw))
    check_places(src, doc)
    return src, doc, bim_areas.json_bytes(doc)


def stored_units(manifest: dict, folder: Path) -> dict:
    """The pinned places document from the area store (the places file's reader): both files checked against the
    manifest's ``places.units`` (``bim_areas.checked``: sha256 and bytes), the file read and checked again and its
    places derived again and compared byte for byte with the stored places file, so the two never disagree
    unnoticed, and its units and common places counted against the pin's."""
    from . import bim_areas
    AreaRefused = _refused()
    src_path = bim_areas.checked(folder, UNITS_SOURCE, manifest)
    places_path = bim_areas.checked(folder, UNIT_PLACES, manifest)
    _, doc, raw = unit_places_bytes(src_path.read_bytes(), manifest)
    if raw != places_path.read_bytes():
        raise AreaRefused(f"{places_path} is not what its stored source derives to (sha256 {_sha(raw)}): the two "
                          f"places files disagree; put them in again: ./mapnav area places {manifest['area']} --from "
                          "<the pinned places file>")
    u = manifest["places"]["units"]
    counts = {k: sum(1 for p in doc["places"] if p["kind"] == k) for k in ("unit", "common")}
    if (counts["unit"], counts["common"]) != (u.get("count"), u.get("commons")):
        raise AreaRefused(f"the stored places file holds {counts['unit']} unit(s) and {counts['common']} common "
                          f"place(s), the manifest pins {u.get('count')} and {u.get('commons')}")
    return doc


# ----- the floor's own truth -----------------------------------------------------------------------------------------
def measure(doc: dict, fl: dict) -> Dict[str, dict]:
    """Each place's measures on the floor (``bim_episodes.floor_of`` of the floor with its units as its places): its
    area, its standable floor inside the footprint and its floor height (``place_levels``, None where no floor node
    stands in it)."""
    from . import bim_episodes as E
    wf = fl["wf"]
    cell2 = wf.grid.cell_m ** 2
    free = fl["standable"] & fl["footprint"]
    masks = E.room_masks(doc["places"], wf.grid)
    levels = E.place_levels(masks, fl["got"]["floor"], wf.level)
    return {p["id"]: {"kind": p["kind"], "area_m2": p["area_m2"],
                      "standable_m2": round(float((free & m).sum()) * cell2, 3), "floor_level_m": lv}
            for p, m, lv in zip(doc["places"], masks, levels)}


def units_on_floor(doc: dict, src: dict, measured: Dict[str, dict], step_m: float) -> List[str]:
    """What the floor's own truth says against the places (``measure``): a unit with less than ``UNIT_STANDABLE_MIN``
    of its area standable inside the footprint; a place whose floor height lies more than the reference body's step
    from the file's finished floor (a file of another storey under this storey's name), or with no floor node in it.
    One line per problem. A file shifted by about a metre, mirrored, or scaled with a consistent area passes these
    (docs/KNOWN_GAPS.md): the producer's transform evidence and the W0 root's name hold such a file out."""
    finished = {p["id"]: p["finished_floor_m"] for p in src["places"]}
    out = []
    for p in doc["places"]:
        m = measured[p["id"]]
        share = m["standable_m2"] / float(p["area_m2"])
        if p["kind"] == "unit" and not share >= UNIT_STANDABLE_MIN:
            out.append(f"unit {p['id']}: {share:.3f} of its outline is standable floor inside the building's footprint "
                       f"(at least {UNIT_STANDABLE_MIN} is needed)")
        lv = m["floor_level_m"]
        if lv is None:
            out.append(f"{p['kind']} {p['id']}: no node of the floor stands inside its outline")
        elif not abs(lv - finished[p["id"]]) <= step_m + 1e-9:
            out.append(f"{p['kind']} {p['id']}: its floor stands at {lv} m, the file's finished floor at "
                       f"{finished[p['id']]} m (more than the reference body's step, {step_m} m, apart)")
    return out


def starts_problem(gstar: dict, no_start) -> Optional[str]:
    """Why the declared start rule leaves the draw too few starts (each episode its own start node: as many as the
    draw's cells), naming the rule and the nodes it leaves out by reason; None when it leaves enough."""
    import collections
    from .episode_draw import CELLS
    why = [no_start[1](n["x"], n["y"]) for n in gstar["nodes"]]
    left = sum(1 for w in why if not w)
    if left >= len(CELLS):
        return None
    by = dict(sorted(collections.Counter(w for w in why if w).items()))
    return (f"the places file's start rule ({no_start[0]}) leaves {left} of {len(why)} G* node(s) as starts, and the "
            f"draw needs {len(CELLS)} (one start node per episode); left out, by reason: {by}")


# ----- the manifest's block and the command --------------------------------------------------------------------------
def units_block(raw: bytes, src: dict, raw_places: bytes, doc: dict, origin: str, measured: dict) -> dict:
    """The manifest's ``places.units`` block of an accepted places file: the derived places file and the source by
    file, sha256 and bytes, their counts and declared start rule; the source's format and floor, its origin (the text
    given at pin time), its producer's recorded values (named fields only, bounded) and its own date
    (``file_written``: the producer's ``written``), the day it was pinned (``pinned_on``); the checks' thresholds and
    each place's measures."""
    producer = src["producer"]
    return {"file": UNIT_PLACES, "sha256": _sha(raw_places), "bytes": len(raw_places),
            "count": sum(1 for p in doc["places"] if p["kind"] == "unit"),
            "commons": sum(1 for p in doc["places"] if p["kind"] == "common"), "starts": doc["starts"],
            "source": {"file": UNITS_SOURCE, "sha256": _sha(raw), "bytes": len(raw), "schema": UNITS_SCHEMA,
                       "layout": src["layout"], "building": src["building"], "storey": src["storey"],
                       "corpus_revision": src["corpus_revision"], "revision_match": src["revision_match"],
                       "frame": src["frame"], "rule": LAYOUT_RULE[src["layout"]], "stage_w0": src["stage_w0"],
                       **({"stage_sha256": src["stage_sha256"]} if src.get("stage_sha256") else {}),
                       "producer": None if producer is None else producer["recorded"], "origin": origin,
                       "file_written": None if producer is None else producer["recorded"]["written"],
                       "pinned_on": dt.datetime.now(dt.timezone.utc).date().isoformat()},
            "checks": {"overlap_max_m2": UNIT_OVERLAP_MAX_M2, "area_rel_tol": UNIT_AREA_REL_TOL,
                       "area_abs_tol_m2": UNIT_AREA_ABS_TOL_M2, "standable_min": UNIT_STANDABLE_MIN,
                       "floor_level": "within the reference body's step of finished_floor_m"},
            "measured": measured, "known_looseness": UNITS_LOOSENESS, "hub": None}


def origin_problem(origin) -> Optional[str]:
    if not isinstance(origin, str) or not origin.strip() or len(origin) > NAME_MAX or not origin.isprintable():
        return (f"--origin must say who produced the file and how it reached this machine: printable text, at most "
                f"{NAME_MAX} characters")
    return None


def write_atomic(folder: Path, rel: str, raw: bytes, split: str) -> None:
    """A file written whole into an area's folder (a temporary file of this process's own, then renamed; a sealed test
    area unsealed for it and sealed again)."""
    from .areas import seal, unseal
    if split == "test":
        unseal(folder)
    try:
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if split == "test":
            seal(folder)


def place_units(area: str, path: Path, *, machine=None, pin: bool = False, origin: Optional[str] = None,
                log=print) -> dict:
    """``./mapnav area places <A> --from FILE [--origin TEXT --pin]``: a floor's places from a places file. Refused for
    a floor whose plan names rooms (its places are its rooms). Every check of the file (``units_source``,
    ``check_places``), of the floor's own truth (``units_on_floor``) and of its starts (``starts_problem``) first; then
    without ``pin`` the two files must be the pinned ones byte for byte (refused when the manifest pins none) and are
    written into this machine's store; with ``pin`` (``origin`` required; refused when the manifest pins a places file
    already: re-pin on purpose by setting ``places.units`` to null) they are written and the manifest's
    ``places.units`` block with them. No places file and no manifest change is written before every check has
    passed; the checks read the floor as the draw does, so they may leave the draw's geometry cache
    (``truth/w0_geometry.npz``) made in the store, as a refusal for too few starts does."""
    from . import bim_areas, bim_episodes as E
    AreaRefused = _refused()
    machine = machine if machine is not None else bim_areas._machine()
    manifest = bim_areas.read_manifest(area)
    if manifest["places"]["count"]:
        raise AreaRefused(f"area {area}'s plan names {manifest['places']['count']} room(s): its places are its "
                          "rooms, and a places file is for a floor whose plan names none")
    folder = bim_areas.root(area, machine, manifest)
    if not (folder / bim_areas.RECORD).is_file():
        raise AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
    held = bim_areas.unit_pins(manifest)
    if pin and held:
        raise AreaRefused(f"the manifest of {area} pins its places file already: re-pin on purpose by setting "
                          "places.units to null and running --pin again")
    if not pin and not held:
        raise AreaRefused(f"the manifest of {area} pins no places file yet: ./mapnav area places {area} --from FILE "
                          "--origin TEXT --pin")
    if pin and origin_problem(origin):
        raise AreaRefused(origin_problem(origin))
    raw = read_units_file(Path(path))
    src, doc, raw_places = unit_places_bytes(raw, manifest)
    plan = json.loads(bim_areas.checked(folder, bim_areas.PLAN, manifest).read_text())
    units = [p for p in doc["places"] if p["kind"] == "unit"]
    fl = E.floor_of(area, manifest, folder, plan, units, machine, log=log)       # the floor as the draw reads it
    measured = measure(doc, fl)
    problems = units_on_floor(doc, src, measured, float(fl["wf"].body.max_step_up_m))
    if problems:
        raise AreaRefused(f"area {area}: the places do not stand on this floor: " + "; ".join(problems))
    short = starts_problem(fl["gstar"], E.start_rule_of(doc))
    if short:
        raise AreaRefused(f"area {area}: {short}")
    if not pin:
        bad = [f"{rel} would be sha256 {_sha(b)}, the manifest pins {held[rel].get('sha256')}"
               for rel, b in ((UNITS_SOURCE, raw), (UNIT_PLACES, raw_places)) if _sha(b) != held[rel].get("sha256")]
        if bad:
            raise AreaRefused(f"area {area}: the places file is not the pinned one: " + "; ".join(bad))
    write_atomic(folder, UNITS_SOURCE, raw, manifest["split"])
    write_atomic(folder, UNIT_PLACES, raw_places, manifest["split"])
    record = json.loads((folder / bim_areas.RECORD).read_text())
    if "units" in record:                           # a prepare's record that said they wait: now they are here
        record["units"] = {UNITS_SOURCE: _sha(raw), UNIT_PLACES: _sha(raw_places)}
        write_atomic(folder, bim_areas.RECORD, (json.dumps(record, indent=1) + "\n").encode(), manifest["split"])
    if pin:
        manifest["places"]["units"] = units_block(raw, src, raw_places, doc, origin, measured)
        bim_areas.write_manifest(area, manifest)
    return {"area": area, "pinned": pin, "units": len(units), "commons": len(doc["places"]) - len(units),
            "starts": doc["starts"], "layout": src["layout"], "revision_match": src["revision_match"],
            "source_sha256": _sha(raw), "places_sha256": _sha(raw_places), "measured": measured,
            "written": [str(folder / UNITS_SOURCE), str(folder / UNIT_PLACES)]}
