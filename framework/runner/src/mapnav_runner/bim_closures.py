"""A BIM floor's closure trips (RQ3, contradiction against omission; DECISIONS fw-57): trips that run in W0 and in a
closure world W_c, W0 with one whole doorway shut for the whole trip, each with the silent map M_s of its doorway.

    ./mapnav area closures <A> --from FILE --pin    the floor's closure record from a draft (FILE): its world files, its
                                                    silent maps (``bim_silent``) into the store and the manifest
    ./mapnav area closures <A>                      another machine: the silent maps made again into its store, each
                                                    the pinned bytes; the record and world files checked
    ./mapnav area closures <A> --measure --pin      after the draw: each trip's L* in each of its worlds, and its walk
                                                    caps from them, pinned in the record

THE RECORD (``data/bim/closure_trips_<A>.json``, ``SCHEMA``; framework data, committed, pinned among the root
suite's pins):

- ``design``: the DECISIONS id of the owner's approval and the rule in words;
- ``w0``: the floor's W0 for these trips: a world file (``data/bim/worlds/<A>/closure_trips/W0.json``) on the
  floor's plated W0 stage (its pin copied from ``data/bim/worlds/<A>/plates/W0.json``) whose door states open every
  door of the W0 geometry product (``mapnav.world/1``'s ``doors``: every door open, none shut; the body cannot work a
  door);
- ``doorways``: the doorways the trips' closure worlds shut, in their first trip's order, the k-th drawn as wall in the
  silent level ``L0s<k>`` (``bim_silent.level_of``); a doorway is its doors (the product's door ids: a doorway's
  leaves, every one, shut together);
- ``trips``: each its slot (over the floor's drawn slots: ``episode_draw.given_problems``), its set (``pilot``:
  held-out calibration trips; ``test``: the frozen test draw), its start node and goal (a G* node and a goal id of the
  floor's pool), its doorway, its closure world (``data/bim/worlds/<A>/closure_trips/<slot>.json``: W0's door
  states with the doorway's doors shut, labelled ``W<level>``), its trip level as computed before any run
  (``level``, 3 or 4, with ``level_source``: the tool and its output, by sha256) and, after ``--measure``, its
  ``worlds``: per world (``W0``, ``W_c``) the world file's identity, the trip's L* there (the stage truth of the
  world: ``mapnav_eval.sim.world``'s ``stage_truth``, the reference body) and the walk cap the cap table gives that
  L* (``run_config.walk_cap_m``).

The draw (``bim_episodes``) gives each trip's rows after the floor's own slots (``given_trips``: the floor's levels and
then its doorway's silent level), each row naming its trip (``closure``). A run of a closure trip's row takes its walk
cap from its world's own L* (``walk_cap``), the same rule as every run's, never W0's for W_c.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mapnav_eval.run_config import WALK_CAP_WORLD_RULE      # a closure world's run's walk cap rule (fw-57)

from .paths import DATA, REPO

SCHEMA = "mapnav.bim_closures/1"
SETS = ("pilot", "test")
WORLDS_DIR = "closure_trips"               # data/bim/worlds/<A>/closure_trips/
DOORS_RULE = ("RQ3 door states (DECISIONS fw-57): the body cannot work a door, so every door of the floor's W0 "
              "geometry "
              "product is open for the whole trip (its elements inactive), but the doors a closure world shuts, which "
              "stay shut and solid for the whole trip")
W0_TOLERANCE_M = 0.001           # W0's measured L* is the row's frozen one to the millimetre (--measure refuses else)
TRIP_KEYS = ("slot", "set", "start", "goal", "doors", "level", "level_source")     # a draft's trip
RECORD_TRIP_KEYS = ("slot", "set", "start", "goal", "doorway", "level", "level_source", "world")   # a pinned one


class ClosuresRefused(ValueError):
    """The floor's closure record cannot serve (a refusal in one line)."""


def record_path(area: str) -> Path:
    return DATA / "bim" / f"closure_trips_{area}.json"


def record_rel(area: str) -> str:
    return record_path(area).relative_to(REPO).as_posix()


def worlds_dir(area: str) -> Path:
    return DATA / "bim" / "worlds" / area / WORLDS_DIR


def read_record(area: str) -> Optional[dict]:
    """The floor's closure record, or None where it has none; ClosuresRefused where it does not read."""
    p = record_path(area)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text())
    except ValueError as exc:
        raise ClosuresRefused(f"{p} is not JSON: {exc}") from None
    problems = record_problems(doc, area)
    if problems:
        raise ClosuresRefused(f"{p}: " + "; ".join(problems))
    return doc


def record_problems(doc, area: str) -> List[str]:
    """What is wrong with a closure record's form (empty: nothing)."""
    from .bim_silent import is_silent
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"not a {SCHEMA} record"]
    if doc.get("area") != area:
        return [f"its area is {doc.get('area')!r}, not {area!r}"]
    out = []
    for key in ("design", "w0", "doorways", "trips"):
        if key not in doc:
            out.append(f"it holds no {key}")
    if out:
        return out
    levels = [d.get("level") for d in doc["doorways"] if isinstance(d, dict)]
    if not all(is_silent(L) for L in levels) or len(set(levels)) != len(levels):
        out.append("each doorway names its own silent level (L0s<k>)")
    for k, t in enumerate(doc["trips"]):
        if not isinstance(t, dict) or not set(RECORD_TRIP_KEYS) <= set(t):
            out.append(f"trip {k + 1} holds {list(RECORD_TRIP_KEYS)}")
            continue
        if t["set"] not in SETS:
            out.append(f"trip {k + 1}'s set is one of {list(SETS)}")
        if t.get("doorway") not in levels:
            out.append(f"trip {k + 1} names no doorway of the record")
        if t["level"] not in (3, 4):
            out.append(f"trip {k + 1}'s level is 3 or 4 (a closure on its part), not {t['level']!r}")
    slots = [t.get("slot") for t in doc["trips"] if isinstance(t, dict)]
    out += [f"slot {s} is given twice" for s in sorted({s for s in slots if slots.count(s) > 1}, key=str)]
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----- the worlds -----------------------------------------------------------------------------------------------------
def plated_w0_stage(area: str) -> dict:
    """The stage pin of the floor's plated W0 (``data/bim/worlds/<A>/plates/W0.json``'s ``stage``)."""
    p = DATA / "bim" / "worlds" / area / "plates" / "W0.json"
    if not p.is_file():
        raise ClosuresRefused(f"{area} pins no plated W0 world ({p}): ./mapnav area plates {area} --pin --worlds W0")
    return dict(json.loads(p.read_text())["stage"])


def door_entry(door: dict) -> dict:
    return {"id": door["id"], "elements": list(door.get("elements") or [door["id"]])}


def world_doc(area: str, product_doors: Sequence[dict], shut: Sequence[str], rung: str, summary: str) -> dict:
    """A closure trip's world (``mapnav.world/1``): the plated W0 stage with every door of the product open but the
    ``shut`` ones (``DOORS_RULE``); ``rung`` W0 when none is shut."""
    shut = set(shut)
    unknown = shut - {d["id"] for d in product_doors}
    if unknown:
        raise ClosuresRefused(f"no door {sorted(unknown)} in the floor's W0 geometry product")
    doors = sorted(product_doors, key=lambda d: d["id"])
    return {"schema": "mapnav.world/1", "rung": rung, "summary": summary, "layers": [], "events": [],
            "goal_may_be_unreachable": False, "stage": plated_w0_stage(area),
            "doors": {"rule": DOORS_RULE, "open": [door_entry(d) for d in doors if d["id"] not in shut],
                      "shut": [door_entry(d) for d in doors if d["id"] in shut]}}


def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=False, ensure_ascii=False) + "\n").encode()


def world_identity(raw: bytes) -> str:
    """The world's identity (``WorldRung.sha256``) of a world file's bytes."""
    from mapnav_eval.sim import world as world_mod
    return world_mod.from_document(json.loads(raw)).sha256


# ----- what the draw reads --------------------------------------------------------------------------------------------
def given_trips(area: str, record: Optional[dict] = None) -> Optional[dict]:
    """The floor's closure trips as the draw's given trips (``episode_draw.GIVEN_SCHEMA``), or None where the floor has
    no closure record: each trip's slot, start and goal, its doorway's silent level, and its rows' ``closure`` block
    (the record, its set, its doorway and doors, its two world files and its level)."""
    from .episode_draw import GIVEN_SCHEMA
    record = record if record is not None else read_record(area)
    if record is None:
        return None
    doors = {d["level"]: d["doors"] for d in record["doorways"]}
    trips = []
    for t in record["trips"]:
        trips.append({"slot": t["slot"], "start": t["start"], "goal": t["goal"], "levels": [t["doorway"]],
                      "row": {"closure": {"record": record_rel(area), "set": t["set"], "doorway": t["doorway"],
                                          "doors": list(doors[t["doorway"]]), "level": t["level"],
                                          "worlds": {"W0": record["w0"]["file"], "W_c": t["world"]["file"]}}}})
    return {"schema_version": GIVEN_SCHEMA, "area": area,
            "source": f"{record_rel(area)} ({file_sha256(record_path(area))[:12]})", "trips": trips}


def silent_levels(manifest: dict) -> List[str]:
    """The silent levels the manifest pins, in their number's order."""
    from .bim_silent import LEVEL_RE
    found = [L for L in (manifest.get("levels") or {}) if LEVEL_RE.match(L)]
    return sorted(found, key=lambda L: int(LEVEL_RE.match(L).group(1)))


# ----- a run's walk cap -----------------------------------------------------------------------------------------------
def walk_cap(row: dict, world: Optional[dict]) -> Optional[Tuple[float, str]]:
    """(the walk cap, its rule) of a run of a closure trip's row (its ``closure``) in ``world`` (the run's world axis:
    {file, rung, sha256}): in the trip's W0 the cap table's of the row's own frozen L* (``WALK_CAP_RULE``, as every
    run's; ``--measure`` checks W0's measured L* is the row's), in its closure world the cap table's of that world's own
    L* as the record pins it (``WALK_CAP_WORLD_RULE``); None for a row of no closure trip. ClosuresRefused for a closure
    trip's run in no world or in a world that is not one of its two, or before its lengths are measured."""
    from mapnav_eval.run_config import row_walk_cap
    c = row.get("closure")
    if not c:
        return None
    if not world or not world.get("sha256"):
        raise ClosuresRefused(f"{row.get('episode_id')} is a closure trip: it runs in W0 or its closure world (give "
                              f"--world {c['worlds']['W0']} or {c['worlds']['W_c']})")
    area = str(row.get("area", "")).removeprefix("area_")
    record = read_record(area)
    trip = next((t for t in (record or {}).get("trips", []) if t["slot"] == row.get("slot")), None)
    if trip is None or not trip.get("worlds"):
        raise ClosuresRefused(f"{row.get('episode_id')}: its closure trip's lengths are not measured yet "
                              f"(./mapnav area closures {area} --measure --pin)")
    for name, w in trip["worlds"].items():
        if w["world_sha256"] == world["sha256"]:
            if name == "W0":                     # the row's own cap (and its drawn route R, recorded)
                return row_walk_cap(row)
            return row_walk_cap(row, w["ref_length_m"])
    raise ClosuresRefused(f"{row.get('episode_id')} is a closure trip of {sorted(trip['worlds'])}; the run's world "
                          f"{world['sha256'][:12]} ({world.get('rung')}) is neither")


# ----- the command ----------------------------------------------------------------------------------------------------
def _floor_inputs(area: str, machine):
    """The manifest, the store folder, the W0 geometry product, the plan picture's bytes, L1's warp, the places, each
    place's floor height, the plan's cut plane and the storey M0 shows, as M0's code and the draw read them, each
    checked against its pin."""
    from . import bim_areas, bim_episodes
    from .bim_numbered import shown_storey
    from .bim_units import UNIT_PLACES
    manifest = bim_areas.read_manifest(area)
    folder = bim_areas.root(area, machine, manifest)
    if not (folder / bim_areas.RECORD).is_file():
        raise ClosuresRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
    plan = json.loads(bim_areas.checked(folder, bim_areas.PLAN, manifest).read_text())
    product = bim_episodes.geometry(area, manifest, folder, plan, machine, log=lambda *_: None)
    places_rel = UNIT_PLACES if bim_areas.unit_pins(manifest) else bim_areas.PLACES
    places = json.loads(bim_areas.checked(folder, places_rel, manifest).read_text())["places"]
    gstar_path = folder / bim_areas.GSTAR_FILE
    if not manifest.get("gstar") or not gstar_path.is_file() or file_sha256(gstar_path) != manifest["gstar"]["sha256"]:
        raise ClosuresRefused(f"{gstar_path} is missing or not as pinned: ./mapnav area draw {area}")
    gstar = json.loads(gstar_path.read_text())
    return {"manifest": manifest, "folder": folder, "product": product,
            "plan_png": bim_areas.checked(folder, bim_areas.MAP, manifest).read_bytes(),
            "warp_l1": json.loads(bim_areas.checked(folder, bim_areas.WARP, manifest).read_text()),
            "places": places, "levels": {d["id"]: d.get("floor_level_m") for d in gstar.get("destinations") or []},
            "cut": plan["cut_plane_z_m"], "storey": shown_storey(manifest), "gstar": gstar}


def _silent_files(area: str, f: dict, level: str, door_ids: Sequence[str]):
    """(M0's code's three files of the plan with the doorway drawn as wall, keyed by M0's paths; the same bytes at
    the silent level's store paths; the edit's records; the doors' records)."""
    from . import bim_silent
    from .bim_numbered import LABELS, MAP, WARP
    by_id = {d["id"]: d for d in f["product"].doors}
    doors = [by_id[i] for i in door_ids]
    try:
        files, records = bim_silent.render(f["plan_png"], f["warp_l1"], f["places"], area, doors, f["levels"], f["cut"],
                                           f["storey"])
    except bim_silent.SilentRefused as exc:
        raise ClosuresRefused(f"area {area}, silent level {level}: {exc}") from None
    stored = dict(zip(bim_silent.files_of(level), (files[MAP], files[WARP], files[LABELS])))
    return files, stored, records, doors


def make(area: str, machine=None, *, source: Optional[Path] = None, pin: bool = False, measure: bool = False,
         log=print) -> dict:
    """``./mapnav area closures <A>`` (module docstring). ``source`` with ``pin``: the draft record (its ``design`` and
    its trips' ``slot``, ``set``, ``start``, ``goal``, ``doors``, ``level`` and ``level_source``), made into the pinned
    record with its world files and silent levels; without either: the silent levels made again into this store, each
    the pinned bytes; ``measure``: each trip's L* in its two worlds (``measure_lengths``), pinned with ``pin``.
    Nothing is written before every check has passed. Returns what the command prints."""
    from . import bim_areas, bim_silent
    from .areas import _write
    machine = machine if machine is not None else bim_areas._machine()
    if measure:
        return measure_lengths(area, machine, pin=pin, log=log)
    f = _floor_inputs(area, machine)
    manifest, folder = f["manifest"], f["folder"]
    if pin:
        if source is None:
            raise ClosuresRefused("--pin makes the record from a draft: give --from FILE")
        if read_record(area) is not None or silent_levels(manifest):
            raise ClosuresRefused(f"{area} pins a closure record already: re-pin on purpose by removing "
                                  f"{record_rel(area)}, its world files and the manifest's silent levels")
        draft = json.loads(Path(source).read_text())
        trips = draft.get("trips") or []
        bad = [k + 1 for k, t in enumerate(trips) if not isinstance(t, dict) or not set(TRIP_KEYS) <= set(t)]
        if not trips or bad or not isinstance(draft.get("design"), dict):
            raise ClosuresRefused(f"the draft {source} holds design and trips each with {list(TRIP_KEYS)} "
                                  f"(trips {bad})")
        product_doors = f["product"].doors
        known = {d["id"] for d in product_doors}
        doorways: List[Tuple[str, ...]] = []
        for t in trips:
            key = tuple(sorted(t["doors"]))
            missing = set(key) - known
            if missing or not key:
                raise ClosuresRefused(f"trip slot {t['slot']}: its doors {sorted(missing) or '(none)'} are no doors of "
                                      "the floor's W0 geometry product")
            if key not in doorways:
                doorways.append(key)
        level_of = {key: bim_silent.level_of(k + 1) for k, key in enumerate(doorways)}
        out_files: Dict[Path, bytes] = {}
        w0_raw = json_bytes(world_doc(area, product_doors, (), "W0", f"W0 of {area} for its closure trips: the plated "
                                      "W0 stage, every door open (DECISIONS fw-57)"))
        w0_path = worlds_dir(area) / "W0.json"
        out_files[w0_path] = w0_raw
        rec_trips = []
        for t in sorted(trips, key=lambda t: t["slot"]):
            key = tuple(sorted(t["doors"]))
            raw = json_bytes(world_doc(area, product_doors, key, f"W{int(t['level'])}",
                                       f"closure world of {area}'s trip slot {t['slot']}: W0 with doorway "
                                       f"{level_of[key]} shut (its doors {list(key)}), labelled by the trip's level "
                                       f"{t['level']} (DECISIONS fw-57)"))
            p = worlds_dir(area) / f"{int(t['slot']):04d}.json"
            out_files[p] = raw
            rec_trips.append({**{k: t[k] for k in ("slot", "set", "start", "goal")}, "doorway": level_of[key],
                              "level": t["level"], "level_source": t["level_source"],
                              "world": {"file": p.relative_to(REPO).as_posix(),
                                        "sha256": hashlib.sha256(raw).hexdigest(), "world_sha256": world_identity(raw)},
                              **({"note": t["note"]} if t.get("note") else {})})
        levels_blocks, store_files = {}, {}
        for key in doorways:
            level = level_of[key]
            files, stored, records, doors = _silent_files(area, f, level, key)
            keys = bim_silent.pin_keys(manifest, doors)
            levels_blocks[level] = bim_silent.pin_block(level, files, doors, records, keys,
                                                        f"{record_rel(area)} {level}")
            store_files.update(stored)
        record = {"schema": SCHEMA, "area": area, "design": draft["design"],
                  "w0": {"file": w0_path.relative_to(REPO).as_posix(), "sha256": hashlib.sha256(w0_raw).hexdigest(),
                         "world_sha256": world_identity(w0_raw)},
                  "doorways": [{"level": level_of[k], "doors": list(k)} for k in doorways], "trips": rec_trips}
        problems = record_problems(record, area)
        if problems:
            raise ClosuresRefused(f"the record made from {source}: " + "; ".join(problems))
        for p, raw in out_files.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        for rel, raw in store_files.items():
            _write(folder, rel, raw, manifest["split"])
        manifest["levels"].update(levels_blocks)
        manifest["parses"].update({level: None for level in levels_blocks})     # no reading yet (a paid parse)
        bim_areas.write_manifest(area, manifest)
        record_path(area).write_bytes(json_bytes(record))
        log(f"{area}: closure record {record_rel(area)} pinned: {len(rec_trips)} trips, {len(doorways)} doorways "
            f"({', '.join(level_of[k] for k in doorways)}), {len(out_files)} world files")
        return {"area": area, "trips": len(rec_trips), "doorways": [level_of[k] for k in doorways],
                "worlds": [p.relative_to(REPO).as_posix() for p in out_files]}
    record = read_record(area)
    if record is None:
        raise ClosuresRefused(f"{area} pins no closure record ({record_rel(area)})")
    problems = []
    for entry in [record["w0"], *(t["world"] for t in record["trips"])]:
        p = REPO / entry["file"]
        if not p.is_file() or file_sha256(p) != entry["sha256"]:
            problems.append(f"{entry['file']} is missing or not the pinned world file")
    store_files = {}
    for d in record["doorways"]:
        block = manifest["levels"].get(d["level"])
        if block is None:
            problems.append(f"the manifest pins no silent level {d['level']}")
            continue
        by_id = {x["id"]: x for x in f["product"].doors}
        moved = bim_silent.moved_keys(block, bim_silent.pin_keys(manifest, [by_id[i] for i in d["doors"]]))
        if moved:
            problems.append(f"silent level {d['level']} is stale ({'; '.join(moved)})")
            continue
        _, stored, _, _ = _silent_files(area, f, d["level"], d["doors"])
        for rel, raw in stored.items():
            if hashlib.sha256(raw).hexdigest() != block["files"][rel]["sha256"]:
                problems.append(f"{rel} made here is not the pinned bytes")
        store_files.update(stored)
    if problems:
        raise ClosuresRefused(f"area {area}'s closure record: " + "; ".join(problems))
    for rel, raw in store_files.items():
        _write(folder, rel, raw, manifest["split"])
    log(f"{area}: {len(record['doorways'])} silent levels made here, each the pinned bytes; world files as pinned")
    return {"area": area, "doorways": [d["level"] for d in record["doorways"]], "trips": len(record["trips"])}


def measure_lengths(area: str, machine, *, pin: bool, log=print) -> dict:
    """Each closure trip's L* in its two worlds, as a run's plan measures them (``world_truth.plan`` with the stage
    rungs' inputs, ``bim_rungs.truth_inputs``: the world's own stage product, its door states, the reference body),
    from its pinned row at the design plan's level; with ``pin`` written into the record with each world's walk cap
    (``run_config.walk_cap_m``)."""
    from types import SimpleNamespace
    from mapnav_eval.run_config import row_walk_cap
    from . import bim_rungs, robots, truth as truth_mod, world_truth
    from .bim_areas import LEVEL
    from .bim_episodes import REFERENCE_BODY
    record = read_record(area)
    if record is None:
        raise ClosuresRefused(f"{area} pins no closure record ({record_rel(area)})")
    rows = {r["slot"]: r for r in truth_mod.read_episodes(area) if r.get("closure") and r["map_level"] == LEVEL}
    radius = robots.method_files(REFERENCE_BODY)["geometry"]["footprint_radius_m"]
    out = []
    for t in record["trips"]:
        row = rows.get(t["slot"])
        if row is None:
            raise ClosuresRefused(f"{area}: closure trip slot {t['slot']} has no row (./mapnav area draw {area} --pin)")
        worlds = {}
        for name, entry in (("W0", record["w0"]), ("W_c", t["world"])):
            spec = SimpleNamespace(world={"file": str(REPO / entry["file"])}, area=area, body=REFERENCE_BODY,
                                   purpose="comparison")
            found = world_truth.plan(spec, row, None, radius, **(bim_rungs.truth_inputs(spec, machine, log=log) or {}))
            if found is None or found.get("ref_length_m") is None:
                raise ClosuresRefused(f"{area}: trip slot {t['slot']} has no L* in {name} ({found})")
            length = float(found["ref_length_m"])
            worlds[name] = {"world_sha256": entry["world_sha256"], "ref_length_m": round(length, 3),
                            "walk_cap_m": round(row_walk_cap(row, length)[0], 3), "reachable": found.get("reachable"),
                            "grid_m": found.get("grid_m"), "geometry_sha256": found.get("geometry_sha256"),
                            "goal_zone": found.get("goal_zone")}
        if abs(worlds["W0"]["ref_length_m"] - float(row["ref_length_m"])) > W0_TOLERANCE_M:
            raise ClosuresRefused(f"{area}: trip slot {t['slot']}'s L* in its W0 world is "
                                  f"{worlds['W0']['ref_length_m']} m, its row froze {row['ref_length_m']} m: W0's "
                                  "walk cap would not be the row's")
        t["worlds"] = worlds
        out.append({"slot": t["slot"], "W0": worlds["W0"]["ref_length_m"], "W_c": worlds["W_c"]["ref_length_m"],
                    "row_ref_length_m": row["ref_length_m"]})
        log(f"{area} slot {t['slot']}: L* W0 {worlds['W0']['ref_length_m']} m (row {row['ref_length_m']} m), W_c "
            f"{worlds['W_c']['ref_length_m']} m")
    if pin:
        record["measured"] = {"rule": "world_truth.plan with bim_rungs.truth_inputs (the stage truth of each world, "
                                      f"the reference body {REFERENCE_BODY}), from the trip's {LEVEL} row"}
        record_path(area).write_bytes(json_bytes(record))
    return {"area": area, "trips": out}


__all__ = ["ClosuresRefused", "DOORS_RULE", "RECORD_TRIP_KEYS", "SCHEMA", "SETS", "TRIP_KEYS", "W0_TOLERANCE_M",
           "WALK_CAP_WORLD_RULE", "WORLDS_DIR", "door_entry", "file_sha256", "given_trips", "json_bytes", "make",
           "measure_lengths", "plated_w0_stage", "read_record", "record_path", "record_problems", "record_rel",
           "silent_levels", "walk_cap", "world_doc", "world_identity", "worlds_dir"]
