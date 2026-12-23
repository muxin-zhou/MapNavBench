"""A BIM floor's updated plans (P1 of the validation plan, the map-correction comparison; DECISIONS fw-60): for a
changed world of the construction pilot, the numbered plan (M0, ``bim_numbered``) updated to that world, a map level
of the floor of its own per world, ``L0u<t>``, ``<t>`` the digits of the world's corpus time as its world file names
it (``t09`` -> ``L0u09``, ``t114`` -> ``L0u114``: ``level_of``).

    ./mapnav area updated <A> --from DIR --pin [--generator PATH ...] [--approved O<n>@<date>]
                                                     pin each world's picture in DIR as its level (and its approval)
    ./mapnav area updated <A> --from DIR             another machine: the pinned levels, its store

NOT DRAWN HERE. Each picture is the generator's, outside the framework (the validation plan's updated-plans tool),
drawn by one rule fixed before drawing and not varied (its record's ``rule``): the plan elements absent in the world
whose absence frees walkable floor removed (doors always; windows, railings and slabs kept); the static objects new or
moved against W0, inside the building, on walkable floor, drawn in the plan's own cut-fill and outline style; people
never drawn; labels, size, frame, warp and the plan's three greys unchanged, numbered by ``bim_numbered.render``
exactly as M0. The pin takes the picture as it is and records how it was made (``made_by``); the framework neither
draws nor changes it.

THE INPUT (DIR, ``--from``): per world ``<A>_<t>_map.png`` (the picture) and ``<A>_<t>_record.json`` (the generator's
record of it). A picture is pinned only when its record is its own and exact (``record_problems``): the record names
the area and the time, its status is ``exact`` (drawn from the corpus's per-pixel element raster, never a stand-in),
its output's sha256 is the picture's, its M0 is the manifest's pinned M0 map, its frame check passed with M0's warp
and labels bytes, the world file it names is this checkout's (by sha256), its trips name their slots, each with an M0
row, and the picture has M0's size.

THE LEVEL'S FILES (``files_of``): ``maps/L0u<t>/map.png`` (the picture), ``truth/L0u<t>/warp.json`` and
``truth/L0u<t>/labels.json``: M0's own two files, byte for byte (the rule keeps M0's frame, warp and labels: every
numbered unit keeps its place in these worlds), so the evaluation side reads a map point and names a goal on the
level exactly as on M0.

THE PIN (the manifest's ``levels.L0u<t>``, ``pin_block``; named under ``parses``, null as M0's: a run reads its map's
reading from the method's parse cache): the world (its time, its plated world file and that file's sha256), the trips
the level is run on (``slots``: the record's trips, the pilot's trips that run in that world, with their level there
and whether their W0 route stays open), the three files by sha256 and bytes (the map also by its pixels' sha256), M0's
three pins as they were at the pin (``m0``: a level whose M0 moved since is stale and never served, ``moved``), the
rule, and ``made_by``: the record by path and sha256, its status, the inputs it names (M0's map, the two worlds'
files, stages and geometry products, the element raster), its counts and checks, and, given ``--generator``, the
generator's files by path and sha256; and ``approved``, the owner's yes on its picture (O27: {decision, date},
the DECISIONS row that quotes it, as a floor's request file holds its own; null until then). A level not approved
is never served (``level_files``); ``--approved`` with ``--pin`` records it, on a level pinned already too when
the pin made again from DIR is the pinned one but for it.

ITS ROWS (``rows``): each trip of ``slots`` gets a row at the level, its pinned M0 row (``L0``) with the level's own
fields set to the level (its episode id, ``map_level``, the same two in its public block: ``ladder.LEVEL_FIELDS``);
the goal keeps M0's number (the labels are M0's bytes) and everything else, the request sentence among it, is M0's
row's. The rows are derived, never stored: ``truth.episode_rows`` adds them after the floor's pinned rows
(``bim_areas.derived_rows``) for a run's row, the inputs build and the lookup by id, while every other reader
reads the pinned rows alone (``truth.read_episodes``), so the pinned episodes file and every pin of the draw stay
as drawn, and the rung verdicts never measure them (``bim_rungs.measured_rows`` reads L1's rows alone). An episode
id names an updated plan as ``area_<A>-L0u<t>-<split>-NNNN`` (``inputs.EPISODE_RE``).
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LEVEL_RE = re.compile(r"^L0u([0-9]{2,3})$")
APPROVED_RE = re.compile(r"^(O[0-9]+)@([0-9]{4}-[0-9]{2}-[0-9]{2})$")      # --approved O<n>@<date>
TIME_RE = re.compile(r"^t([0-9]{2,3})$")
KIND = "updated_plan"
STATUS = "exact"
MAP_NAME = "{area}_{time}_map.png"
RECORD_NAME = "{area}_{time}_record.json"
NAME_RE = re.compile(r"^(?P<area>bim[a-z0-9]+F[0-9]+)_(?P<time>t[0-9]{2,3})_map\.png$")
WORLD_FILE = "data/bim/worlds/{area}/plates/{time}.json"      # the world the pilot ran: its rung with the plates
RULE = ("the numbered plan (M0) updated to the world by the generator's one rule, fixed before drawing: the plan "
        "elements absent in the world whose absence frees walkable floor removed (doors always; windows, railings and "
        "slabs kept, their removal would draw a false opening; any other element when at least 5 % of its footprint "
        "becomes walkable), by the corpus's per-pixel element raster; the static objects new or moved against W0, "
        "inside the building and on walkable floor, drawn in the plan's own cut-fill and outline style; people never "
        "drawn; labels, size, frame, warp and the plan's three greys unchanged, numbered by bim_numbered.render as M0; "
        "pinned as drawn, its warp and labels M0's own files (mapnav_runner.bim_updated)")


class UpdatedRefused(Exception):
    """A picture or record the pin does not take, or a trip with no M0 row."""


def approval_of(text) -> Optional[dict]:
    """``--approved O<n>@<date>`` as a pin records it ({decision, date}); None for None."""
    if text is None:
        return None
    m = APPROVED_RE.match(text) if isinstance(text, str) else None
    if m is None:
        raise UpdatedRefused(f"--approved {text!r}: give the DECISIONS row of the owner's yes and its date, "
                             "O<n>@YYYY-MM-DD")
    return {"decision": m.group(1), "date": m.group(2)}


def level_of(time: str) -> str:
    """The level of a world's updated plan: ``t09`` -> ``L0u09``."""
    m = TIME_RE.match(time) if isinstance(time, str) else None
    if m is None:
        raise ValueError(f"a world's corpus time is t and two or three digits, not {time!r}")
    return f"L0u{m.group(1)}"


def time_of(level: str) -> str:
    """The world time of an updated plan's level: ``L0u09`` -> ``t09``."""
    m = LEVEL_RE.match(level) if isinstance(level, str) else None
    if m is None:
        raise ValueError(f"{level!r} is not an updated plan's level (L0u<t>)")
    return f"t{m.group(1)}"


def is_updated(level) -> bool:
    return isinstance(level, str) and LEVEL_RE.match(level) is not None


def levels_of(manifest: dict) -> List[str]:
    """The updated plans' levels a manifest pins, sorted."""
    return sorted(L for L in (manifest.get("levels") or {}) if is_updated(L))


def files_of(level: str) -> Tuple[str, str, str]:
    """(map, warp, labels) store paths of an updated plan's level."""
    return f"maps/{level}/map.png", f"truth/{level}/warp.json", f"truth/{level}/labels.json"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def world_path(area: str, time: str) -> Path:
    """This checkout's plated world file of the world (``WORLD_FILE``)."""
    from .paths import REPO
    return REPO / WORLD_FILE.format(area=area, time=time)


def _shown(path) -> str:
    """A path as a record shows it: from the home as ``~/``, else whole."""
    p, home = Path(path).resolve(), Path.home().resolve()
    try:
        return "~/" + p.relative_to(home).as_posix()
    except ValueError:
        return str(p)


def _size(png: bytes) -> List[int]:
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        return [int(im.width), int(im.height)]


# ----- the record ------------------------------------------------------------------------------------------------------
def record_problems(record, area: str, time: str, png: bytes, m0_pins: Dict[str, dict], world_sha256: Optional[str],
                    m0_size: Sequence[int]) -> List[str]:
    """Why the generator's record is not the picture's own, exact one (empty: it is; module docstring)."""
    from .bim_numbered import MAP
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    out = []
    if record.get("area") != area or record.get("time") != time:
        out.append(f"the record is of {record.get('area')} {record.get('time')}, not {area} {time}")
    if record.get("status") != STATUS:
        out.append(f"its status is {record.get('status')!r}, not {STATUS!r} (a stand-in is never pinned)")
    if (record.get("outputs") or {}).get("map_sha256") != _sha(png):
        out.append("its output's sha256 is not the picture's")
    if (record.get("m0") or {}).get("sha256") != (m0_pins.get(MAP) or {}).get("sha256"):
        out.append("its M0 is not the manifest's pinned M0 map")
    a = (record.get("checks") or {}).get("a_same_frame_and_greys") or {}
    if not (a.get("pass") is True and a.get("warp_bytes_same_as_M0") is True
            and a.get("labels_bytes_same_as_M0") is True):
        out.append("its frame check did not pass with M0's warp and labels bytes")
    world = (record.get("worlds") or {}).get("world") or {}
    if world.get("file") != WORLD_FILE.format(area=area, time=time):
        out.append(f"its world is {world.get('file')!r}, not {WORLD_FILE.format(area=area, time=time)}")
    elif world_sha256 is None or world.get("file_sha256") != world_sha256:
        out.append(f"its world file's sha256 is not this checkout's {world.get('file')}")
    trips = record.get("trips")
    if not (isinstance(trips, list) and trips and all(isinstance(t, dict) and isinstance(t.get("slot"), int)
                                                       and not isinstance(t.get("slot"), bool) for t in trips)
            and len({t["slot"] for t in trips}) == len(trips)):
        out.append("its trips do not name their slots, each once")
    if _size(png) != list(m0_size):
        out.append(f"the picture is {_size(png)} px, M0 is {list(m0_size)} px")
    return out


def made_by(record: dict, record_path: Path, generator: Sequence[Path] = ()) -> dict:
    """What the pin records of how the picture was made: the record (path, sha256), its status, the inputs, counts and
    checks it names, and the generator's files given."""
    hide = record.get("hide") or {}
    raster = hide.get("raster") or {}
    checks = record.get("checks") or {}
    c = checks.get("c_free_space") or {}
    e = checks.get("e_ink_and_labels") or {}
    blockers = checks.get("d_route_blockers") or []
    rule1, rule2 = record.get("rule1") or {}, record.get("rule2") or {}
    worlds = record.get("worlds") or {}
    return {
        "record": {"file": _shown(record_path), "sha256": _sha(Path(record_path).read_bytes())},
        "status": record.get("status"),
        "rule": record.get("rule"),
        "inputs": {
            "m0_map_sha256": (record.get("m0") or {}).get("sha256"),
            "worlds": {k: worlds[k] for k in ("W0", "world") if k in worlds},
            "geometry_products": worlds.get("geometry_products"),
            "stage_kind": record.get("stage_kind"),
            "element_raster": {"source": hide.get("source"), "ids_sha256": raster.get("ids_sha256"),
                               "json_sha256": raster.get("json_sha256"),
                               "cuts_npz_sha256": (raster.get("cuts_npz") or {}).get("sha256")},
        },
        "counts": {"plan_elements_absent": rule1.get("absent_in_world"), "removed": rule1.get("removed"),
                   "removed_by_class": rule1.get("removed_by_class"), "kept": rule1.get("kept"),
                   "objects_drawn": rule2.get("occupying_walkable_floor_drawn"),
                   "drawn_by_kind": rule2.get("drawn_by_kind"), "people_never_drawn": rule2.get("people_never_drawn")},
        "checks": {"a_same_frame_and_greys": (checks.get("a_same_frame_and_greys") or {}).get("pass"),
                   "agreement_updated_vs_world": c.get("agreement_updated_vs_world"),
                   "agreement_updated_vs_world_near_routes": c.get("agreement_updated_vs_world_near_routes"),
                   "agreement_M0_vs_world": c.get("agreement_M0_vs_world"),
                   "agreement_M0_vs_world_near_routes": c.get("agreement_M0_vs_world_near_routes"),
                   "route_blockers": len(blockers), "route_blockers_drawn": sum(1 for b in blockers if b.get("drawn")),
                   "labels_M0": e.get("labels_M0"), "labels_updated": e.get("labels_updated")},
        "generator": [{"file": _shown(p), "sha256": _sha(Path(p).read_bytes())} for p in generator],
    }


# ----- the pin ---------------------------------------------------------------------------------------------------------
def pin_block(level: str, files: Dict[str, bytes], m0_pins: Dict[str, dict], world: dict, trips: List[dict],
              how: dict, valid=True, approved: Optional[dict] = None) -> dict:
    """``levels.<level>``: what the level is, its world and trips, its files' pins (at the level's own store paths),
    M0's pins at the pin, the rule and how the picture was made (``files``: M0's store paths -> bytes); ``valid``:
    M0's (its plan's); ``approved``: the owner's yes on the picture ({decision, date}) or None."""
    from .bim_numbered import LABELS, MAP, WARP, pixels_sha256
    doc = json.loads(files[LABELS])
    mine = dict(zip((MAP, WARP, LABELS), files_of(level)))
    pins = {mine[rel]: {"sha256": _sha(raw), "bytes": len(raw)} for rel, raw in files.items()}
    pins[mine[MAP]]["pixels_sha256"] = pixels_sha256(files[MAP])
    return {"map": f"the numbered plan (M0) updated to the world {world['time']} (P1, the map-correction comparison)",
            "kind": KIND, "of": "L0", "world": world, "slots": [t["slot"] for t in trips], "trips": trips,
            "size_px": doc["size_px"], "enlargement": doc["enlargement"], "sent_size_px": doc["sent_size_px"],
            "numbers": len(doc["labels"]), "valid": valid, "files": dict(sorted(pins.items())),
            "m0": {rel: {"sha256": p["sha256"], "bytes": p["bytes"]} for rel, p in sorted(m0_pins.items())},
            "rule": RULE, "made_by": how, "approved": approved}


def block_problems(level: str, block) -> List[str]:
    """What is wrong with an updated plan's pin block (empty: nothing)."""
    from .bim_numbered import FILES as M0_FILES
    if not is_updated(level):
        return [f"{level!r} is not an updated plan's level (L0u<t>)"]
    if not isinstance(block, dict) or block.get("kind") != KIND:
        return [f"levels.{level} is not an {KIND} block"]
    out = []
    files = block.get("files")
    want = set(files_of(level))
    if not isinstance(files, dict) or set(files) != want or not all(
            isinstance(p, dict) and isinstance(p.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", p["sha256"])
            and isinstance(p.get("bytes"), int) for p in files.values()):
        out.append(f"levels.{level}.files must pin {sorted(want)}, each by sha256 and bytes")
        files = None
    world = block.get("world")
    if not (isinstance(world, dict) and world.get("time") == time_of(level)
            and isinstance(world.get("file_sha256"), str)):
        out.append(f"levels.{level}.world must name its world {time_of(level)} and its file's sha256")
    slots = block.get("slots")
    if not (isinstance(slots, list) and slots and len(set(slots)) == len(slots)
            and all(isinstance(s, int) and not isinstance(s, bool) for s in slots)):
        out.append(f"levels.{level}.slots must name the trips it is run on, each once")
    m0 = block.get("m0")
    if not (isinstance(m0, dict) and set(m0) == set(M0_FILES) and all(isinstance(p, dict) for p in m0.values())):
        out.append(f"levels.{level}.m0 must hold M0's three pins at the pin")
    elif files is not None:
        _, warp, labels = files_of(level)
        _, m0_warp, m0_labels = M0_FILES
        if (files[warp]["sha256"], files[labels]["sha256"]) != (m0[m0_warp].get("sha256"), m0[m0_labels].get("sha256")):
            out.append(f"levels.{level}: its warp and labels must be M0's own files")
    if not (isinstance(block.get("made_by"), dict) and block["made_by"].get("status") == STATUS):
        out.append(f"levels.{level}.made_by must record how the picture was made, by an exact record")
    ok = block.get("approved") is None or (                  # absent or null: not approved, never served
        isinstance(block.get("approved"), dict) and sorted(block["approved"]) == ["date", "decision"]
        and APPROVED_RE.match(f"{block['approved']['decision']}@{block['approved']['date']}") is not None)
    if not ok:
        out.append(f"levels.{level}.approved must be null or the owner's yes on the picture: {{decision: the "
                   "DECISIONS row, date}} (O27)")
    return out


def moved(manifest: dict, level: str) -> List[str]:
    """M0's pins that moved since the level was pinned (a stale level, never served): empty when none did."""
    from .bim_numbered import pins_of
    now = pins_of(manifest)
    was = ((manifest.get("levels") or {}).get(level) or {}).get("m0") or {}
    return [f"M0's {rel} {(was.get(rel) or {}).get('sha256')} at pin, {(now.get(rel) or {}).get('sha256')} now"
            for rel in sorted(set(was) | set(now))
            if (was.get(rel) or {}).get("sha256") != (now.get(rel) or {}).get("sha256")]


def level_files(area: str, manifest: dict, folder: Path, level: str) -> dict:
    """An updated plan's files, as ``bim_areas.level_files`` serves a level: its map (a method input), warp and labels,
    each checked against its pin; refused when M0 moved since the pin (``moved``); its parse None, as M0's (a run reads
    its map's reading from the method's parse cache)."""
    from mapnav_eval.provenance import file_sha256
    from .bim_areas import AreaRefused
    block = (manifest.get("levels") or {}).get(level)
    problems = block_problems(level, block)
    if problems:
        raise AreaRefused(f"area {area}: " + "; ".join(problems))
    stale = moved(manifest, level)
    if stale:
        raise AreaRefused(f"area {area}'s updated plan {level} is stale ({'; '.join(stale)}): it is never served")
    if not block.get("approved"):
        raise AreaRefused(f"area {area}'s updated plan {level} awaits the owner's yes on its picture (O27): it is "
                          f"never served before it (./mapnav area updated {area} --from DIR --pin --approved "
                          "O<n>@<date>)")
    for rel in files_of(level):
        path = folder / rel
        if not path.is_file():
            raise AreaRefused(f"{path} is missing: put the floor's updated plans in this store (./mapnav area updated "
                              f"{area} --from DIR)")
        if file_sha256(path) != block["files"][rel]["sha256"]:
            raise AreaRefused(f"{path} has sha256 {file_sha256(path)}, the manifest pins "
                              f"{block['files'][rel]['sha256']}")
    map_rel, warp_rel, labels_rel = files_of(level)
    return {"map": folder / map_rel, "parse": None, "parse_record": None, "warp": folder / warp_rel,
            "labels": folder / labels_rel, "places": None, "plan": None}


# ----- the rows --------------------------------------------------------------------------------------------------------
def row_of(m0_row: dict, level: str) -> dict:
    """A trip's row at an updated plan's level: its M0 row with the level's own fields set to the level."""
    from .episode_draw import episode_id
    from .inputs import parse_episode_id
    area, at, split = parse_episode_id(m0_row["episode_id"])
    if at != "L0" or m0_row.get("map_level") != "L0":
        raise UpdatedRefused(f"{m0_row['episode_id']} is not an M0 row (L0)")
    out = copy.deepcopy(m0_row)
    eid = episode_id(area, level, split, m0_row["slot"])
    out["episode_id"], out["map_level"] = eid, level
    out["public"]["episode_id"], out["public"]["map_level"] = eid, level
    return out


def rows(manifest: dict, pinned_rows: Sequence[dict]) -> List[dict]:
    """The rows of the floor's updated plans (module docstring), level by level, each level's trips in its order."""
    by_slot = {r.get("slot"): r for r in pinned_rows if r.get("map_level") == "L0"}
    out = []
    for level in levels_of(manifest):
        for slot in manifest["levels"][level].get("slots") or []:
            if slot not in by_slot:
                raise UpdatedRefused(f"area {manifest.get('area')}: updated plan {level} names trip {slot}, which has "
                                     "no M0 row")
            out.append(row_of(by_slot[slot], level))
    return out


# ----- the command, the check ------------------------------------------------------------------------------------------
def sources(area: str, source: Path) -> List[Tuple[str, Path, Path]]:
    """(time, picture, record) of each world of ``area`` in the folder, by time."""
    out = []
    for p in Path(source).glob(f"{area}_t*_map.png"):
        m = NAME_RE.match(p.name)
        if m and m.group("area") == area:
            out.append((m.group("time"), p, p.with_name(RECORD_NAME.format(area=area, time=m.group("time")))))
    return sorted(out, key=lambda x: int(x[0][1:]))


def generator_files(paths: Sequence[Path]) -> List[Path]:
    """The generator's files: each path given, a folder as its regular files (sorted, not recursing)."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.is_file())
        elif p.is_file():
            out.append(p)
        else:
            raise UpdatedRefused(f"--generator {p}: no such file or folder")
    return out


def make(area: str, machine=None, *, source: Path, pin: bool = False, generator: Sequence[Path] = (),
         approved: Optional[str] = None, log=print) -> dict:
    """``./mapnav area updated <A> --from DIR [--pin]`` (module docstring): with ``pin``, each world's picture in DIR
    whose level the manifest does not pin yet is checked against its record and pinned with M0's warp and labels;
    without, each pinned level's files are put into this machine's store from DIR and M0's, each the pinned bytes.
    ``approved`` (``O<n>@<date>``, with ``pin``): the owner's yes, recorded on each level pinned now and on each
    level pinned already whose pin, made again from DIR, is the pinned one but for it. Nothing is written before
    every check has passed. Returns what the command prints."""
    from mapnav_eval.jsonl import jsonl_lines
    from . import bim_areas
    from .areas import _write
    from .bim_numbered import FILES as M0_FILES, LABELS, MAP, WARP, pins_of
    machine = machine if machine is not None else bim_areas._machine()
    manifest = bim_areas.read_manifest(area)
    folder = bim_areas.root(area, machine, manifest)
    if not (folder / bim_areas.RECORD).is_file():
        raise UpdatedRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
    m0_pins = pins_of(manifest)
    if not m0_pins:
        raise UpdatedRefused(f"area {area} pins no numbered plan (M0): an updated plan is M0 updated "
                             f"(./mapnav area number {area} --pin)")
    m0 = {rel: bim_areas.checked(folder, rel, manifest).read_bytes() for rel in M0_FILES}
    m0_size = json.loads(m0[LABELS])["size_px"]
    found = sources(area, Path(source))
    pinned = levels_of(manifest)
    yes = approval_of(approved)
    if yes is not None and not pin:
        raise UpdatedRefused("--approved records the owner's yes with the pin: give --pin too")
    if pin:
        gen = generator_files(generator)
        new = [(t, p, r) for t, p, r in found if level_of(t) not in pinned or yes is not None]
        if not new:
            raise UpdatedRefused(f"{source} holds no picture of {area} whose level is not pinned yet "
                                 f"({MAP_NAME.format(area=area, time='t<k>')})")
        episodes = Path(bim_areas.truth_files(area, machine=machine)["episodes"])
        pinned_rows = [json.loads(line) for line in jsonl_lines(episodes.read_text()) if line.strip()]
        made = []
        for time, picture, record_path in new:
            level = level_of(time)
            png = picture.read_bytes()
            if not record_path.is_file():
                raise UpdatedRefused(f"{picture.name} has no record ({record_path.name}) in {source}")
            record = json.loads(record_path.read_text())
            wpath = world_path(area, time)
            world_sha = _sha(wpath.read_bytes()) if wpath.is_file() else None
            problems = record_problems(record, area, time, png, m0_pins, world_sha, m0_size)
            if problems:
                raise UpdatedRefused(f"{picture.name}: " + "; ".join(problems))
            trips = [{k: t.get(k) for k in ("slot", "level", "route_ok", "number")} for t in record["trips"]]
            world = {"time": time, "file": WORLD_FILE.format(area=area, time=time), "file_sha256": world_sha}
            files = {MAP: png, WARP: m0[WARP], LABELS: m0[LABELS]}
            block = pin_block(level, files, m0_pins, world, trips, made_by(record, record_path, gen),
                              valid=manifest["levels"]["L0"].get("valid"), approved=yes)
            if level in pinned:                       # pinned already: the owner's yes on the same pin alone
                was = {k: v for k, v in manifest["levels"][level].items() if k != "approved"}
                if was != {k: v for k, v in block.items() if k != "approved"}:
                    raise UpdatedRefused(f"{picture.name}: {level} is pinned already, and its pin made again from "
                                         f"{source} is not the pinned one: an approval is recorded on the "
                                         "pinned files only")
            made.append((level, files, block))
        doc = json.loads(json.dumps(manifest))
        for level, _, block in made:
            doc["levels"][level] = block
            doc["parses"][level] = None
        rows(doc, pinned_rows)                        # every trip a level names has its M0 row
        problems = bim_areas.manifest_problems(doc, area)
        if problems:
            raise UpdatedRefused(f"the updated plans would leave the manifest of {area} wrong: " + "; ".join(problems))
        for level, files, _ in made:
            if level in pinned:                       # its files are the pinned ones (the block equal)
                continue
            for rel, dest in zip((MAP, WARP, LABELS), files_of(level)):
                _write(folder, dest, files[rel], manifest["split"])
        bim_areas.write_manifest(area, doc)
        done = [(level, block) for level, _, block in made]
    else:
        if not pinned:
            raise UpdatedRefused(f"the manifest of {area} pins no updated plan yet: ./mapnav area updated {area} "
                                 "--from DIR --pin")
        stale = {L: moved(manifest, L) for L in pinned if moved(manifest, L)}
        if stale:
            raise UpdatedRefused(f"area {area}'s updated plans are stale (M0 moved since their pin): {stale}")
        by_time = {t: p for t, p, _ in found}
        writes = []
        for level in pinned:
            block = manifest["levels"][level]
            picture = by_time.get(time_of(level))
            if picture is None:
                raise UpdatedRefused(f"{source} holds no {MAP_NAME.format(area=area, time=time_of(level))}")
            raw = dict(zip(files_of(level), (picture.read_bytes(), m0[WARP], m0[LABELS])))
            for rel, data in raw.items():
                if _sha(data) != block["files"][rel]["sha256"]:
                    raise UpdatedRefused(f"area {area}: {rel} from {source} has sha256 {_sha(data)}, the manifest "
                                         f"pins {block['files'][rel]['sha256']}")
            writes += list(raw.items())
        for rel, data in writes:
            _write(folder, rel, data, manifest["split"])
        done = [(level, manifest["levels"][level]) for level in pinned]
    for level, block in done:
        log(f"{area}: {level} (world {block['world']['time']}, trips {block['slots']}) "
            f"{'pinned' if pin else 'put in the store'}: map {block['files'][files_of(level)[0]]['sha256'][:12]}"
            + (f", approved ({block['approved']['decision']}, {block['approved']['date']})"
               if block.get("approved") else ", awaiting the owner's yes (O27)"))
    return {"area": area, "pinned": pin, "store": str(folder),
            "levels": {level: {"world": block["world"]["time"], "slots": block["slots"],
                               "approved": block.get("approved"),
                               "files": {rel: p["sha256"] for rel, p in block["files"].items()}}
                       for level, block in done}}


def check_line(area: str, manifest: dict, folder: Optional[Path]) -> Optional[Tuple[str, str]]:
    """The area check's line of the updated plans: None for a floor that pins none; FAIL when one is stale or a store
    file is not its pin; PENDING when this store lacks their files; PASS otherwise."""
    from . import bim_areas
    levels = levels_of(manifest)
    if not levels:
        return None
    stale = sorted(L for L in levels if moved(manifest, L))
    if stale:
        return bim_areas.FAIL, f"updated plans stale (M0 moved since their pin): {stale}"
    waiting = [L for L in levels if not manifest["levels"][L].get("approved")]
    if waiting:
        return bim_areas.PENDING, f"{waiting} await the owner's yes on their pictures (O27): never served before it"
    if folder is None or not all((folder / rel).is_file() for L in levels for rel in files_of(L)):
        return bim_areas.PENDING, (f"this store lacks the files of some of {levels}: ./mapnav area updated {area} "
                                   "--from DIR")
    try:
        for L in levels:
            level_files(area, manifest, folder, L)
    except bim_areas.AreaRefused as exc:
        return bim_areas.FAIL, str(exc)
    yes = sorted({(manifest["levels"][L]["approved"]["decision"], manifest["levels"][L]["approved"]["date"])
                  for L in levels})
    return bim_areas.PASS, (f"{len(levels)} updated plans ({', '.join(f'{L} of {time_of(L)}' for L in levels)}) "
                            "with M0's warp and labels, as pinned, approved ("
                            + "; ".join(f"{d}, {t}" for d, t in yes) + ")")


__all__ = ["APPROVED_RE", "KIND", "LEVEL_RE", "RULE", "STATUS", "TIME_RE", "UpdatedRefused", "approval_of",
           "block_problems", "check_line",
           "files_of", "generator_files", "is_updated", "level_files", "level_of", "levels_of", "made_by", "make",
           "moved", "pin_block", "record_problems", "row_of", "rows", "sources", "time_of", "world_path"]
