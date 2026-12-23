#!/usr/bin/env python3
"""The clean round's driver: a small plan file, a schedule of complete blocks, lanes that run it under one money limit.

    python3 -I scripts/clean_round.py schedule PLAN [--out FILE]                  free: the schedule, one line a run
    python3 -I scripts/clean_round.py dry-run PLAN [--lanes N] [--out FILE]       free: schedule, price, time, gates
    python3 -I scripts/clean_round.py status PLAN                                 free: blocks, tries, money, stops
    python3 -I scripts/clean_round.py results PLAN --out FILE                     free: the analysis's one input
    python3 -I scripts/clean_round.py stop PLAN [--lane LANE]                     free: stop after the run in hand
    python3 -I scripts/clean_round.py charge PLAN --label TEXT --usd X            free: book money spent elsewhere
    python3 -I scripts/clean_round.py guard PLAN --label TEXT --reserve-usd X [--report FILE] --allow-model-calls -- CMD
    python3 -I scripts/clean_round.py lane PLAN --lane LANE --allow-model-calls   PAID: one lane until done or stopped
    python3 -I scripts/clean_round.py cause PLAN --attempt TRY --text TEXT [--no-rerun]   free: the coordinator's line
    python3 -I scripts/clean_round.py rerun-parked PLAN --lane LANE [--from-lane DOWN] --allow-model-calls   PAID

Every rule below is a value of the plan file (scripts/clean_round_plan.json), fixed before the first run; the plan is
approved by its sha256 (the approval files must name it), so a changed plan starts nothing. Its paths name no
machine: ``~`` and ``${CLEAN_ROUND}``, which each machine sets. How to run it: scripts/clean_round_README.md.

- Arms: one line each (setting, level, options, repeats, on or off; a closure arm also its world, open or the trip's
  closure, and the trip's own or silent level). A choice of the plan (``choices``) may move arms between groups: one
  word. Groups run in the plan's order, each in blocks of its own, so the money limit cuts the groups listed last; a
  group may start only with money left (``start_if_left_usd``); a model's last day (``available_until``) starts no new
  block.
- Blocks: one trip in one repeat round of one group: every arm of the group, for every model, once, in an order
  shuffled with the plan's seed; the trips in the order the plan lists (the analysis plan's, checked against its file)
  or a seeded one. A lane takes the first open cell of the earliest block; two runs of one episode and repeat never
  run at once (the runner names their folders alike). In the last ``quiet_time.before_midnight_min`` minutes of the
  lane's local day no Claude run starts: the lane takes the same block's next other cell, or waits.
- Two passes (``passes``, the coordinator's design of 18 Dec 2026 with the stage-2 review's points): a block is one
  model's half of a trip; the first model's half of every group runs first, then the next model's, its twin, in the
  same order. A first-pass block starts only if the money left after everything owed covers both its halves at the
  high guess and a margin; a later half runs once its twin finished (done or lost), the paired blocks first; in
  ``halves_alone`` (main) also when its twin was cut by the first model's last day, never when it was cut for the
  money (then the pair is cut, in every group; from the last day the row ``last_day`` keeps each cut's kind);
  elsewhere such a pair is cut (``next_cell_passes``).
- Lanes: a lane runs a cell when it serves the cell's site (its arm's ``site``; ``any`` is every lane's) and the
  cell's area is not one of the lane's ``not_areas`` (``lane_serves``; decision 42, 19 Dec 2026: desktop2 does not run
  I24; the oracle arms are desktop1's: a labelled oracle row runs on its lane's own machine only). A lane never starts
  a cell it does not run, and while a first-pass block of which it runs no cell is not started and its start fits
  the money, the lane starts no later block (it waits for a lane that runs the block; exit 13 when none of them is
  running), so the first-pass blocks start in the schedule's order whichever lanes run. A lane with nothing left but
  later halves whose first halves have cells of other lanes still open waits for those lanes and says so, and ends
  with exit 13 when none of them is running (``twin_stop``). A plan in which a lane whose
  machine profile names a simulator site (``sim_site``) runs an oracle arm's cells is refused (``gate_problems``).
- Money: one journal for every lane, check run (``guard``) and booked spend (``charge``), and the round's earlier
  journals (``money.previous_journals``; a journal beside the state folder that the plan does not name stops the
  gate). One count (``Count``): spent + every running try at the larger of its reservation and its cell's high guess
  + (two passes) the set-aside of every owed cell = committed. Every start goes through one door (``door``: the stop
  files, the gates, the cell's state, its model's last day, an open try of the same run on any lane, the block's
  rule, the quiet time, the money), under the journal's lock: an owed cell must fit with the owed cells ahead of it
  in the group order, any other start with everything committed, what it adds and a margin; a lane with nothing that
  fits and nothing running stops (exit 4) once nothing can still free money (no cell in its retry wait, no owed cell
  whose start fits that only another lane runs, a running one, exit 13 when only lanes not running run it; no owed
  cell parked, for which it waits and names the coordinator's two commands). So money spent never passes the
  limit. A try's cost: the larger of report.json's priced cost
  and its tokens at the checkout's pinned prices, plus a map reading it paid for; unknown when a call has no price
  (charged the whole reservation, and the lane stops); zero only when the method never started or the run's ledger
  counted no call. Run folders no journal knows count too. A row is written whole (fsync), a number that is not finite
  is refused, a torn line stops every reader, and the state folder holds one plan's journal.
- Gates, before a lane and before each of its runs: the approval files, the plan's commit with a clean tree, each
  program's sha256 and version, a pinned price for every model, every map and map text a cell reads pinned in the
  area manifests, the disk, the journals, the order file, the analysis's fields (W8's: the trip rule, the main tests,
  no list of cells left out of the numbers, the runs per closure cell equal to the closure arms' repeats), the
  lane's TMPDIR (a writable folder whose path names none of the plan's words nor the account); a failed gate stops
  the lane before the run.
- Tries: exit 75 or SIM_BUSY = not started (``busy_max_in_a_row`` stop the lane); exit 2 with no report = refused (the
  lane stops). A GPU other work uses (``watch.gpu_used_mib_max``, decision 44): a lane with ``local_gpu`` starts
  nothing while its machine's GPU has more in use, or cannot be read (a busy answer of its own, nothing charged); a
  lane with ``nodes`` puts the node of a busy try's refusal (the site's start wrapper's line in its server log) or of
  a run whose job saw more in use on its list (``busy_nodes``), and its later launches leave the listed nodes out
  (MAPNAV_SIM_EXCLUDE); FAILED, no report.json or a folder that cannot be told = technical: tried again after
  ``technical_wait_s``, at most ``technical_max`` more times. Class D (SIMULATOR_FAILED, PROVIDER_FAILED, a try its
  lane lost) is never run again by a lane (RUNS.md 4, the coordinator's standing decision of 18 Dec 2026): its cause is
  named from its records into the journal and its cell is parked; the lane goes on with its next cells. A second class
  D within ``class_d_window_runs`` runs of the lane, or a cause the driver cannot name, stops the lane (exit 12).
  ``cause`` writes the coordinator's line on a parked try; ``rerun-parked`` then runs each parked cell of a lane once
  (a scored provider failure with ``--rerun-of``, any other as a new run), through the same door as a lane's run
  (``--from-lane``: the parked cells of a lane down for good, on another lane); once that one re-run failed, whatever
  its class, the cell is lost; one rule (``fate``) decides a cell's state and its end row's ``parked``.
  METHOD_FAILED, WATCHDOG_STALL, WALL_TIMEOUT, PLACEMENT_REJECTED and METHOD_ENDED_BEFORE_INIT are the method's own
  (class C): never re-run. Every try keeps its own run folder.
- Watcher (``watch``), one function in one order on every finished run, a result or the method's own failure, before
  any outcome is read: the plan's identity of the run (trip, setting, repeat, options, model, effort, commit and clean
  tree, program version, the provider's model, map, map text, world, words, the simulator's code on a site) and the
  framework's own rules (``pairing.integrity_refusal``, ``unpairable_reason``, ``like_key`` against the plan's scene
  pins and the first run of the trip and world). Void for a reason of this run only (client text, manifest, map
  reading changed, no session inputs, no record, its job's GPU had more than ``gpu_used_mib_max`` in use): kept,
  tried again within the same tries. Void for a fault that
  would hit other runs: kept, the lane stops at once. The score computed again differs: never run again, the lane
  stops. Else the run counts, with notes (moved little, dark pictures). ``bad_in_a_row`` void, failed or noted runs in
  a row stop the lane, over the lane and over each model's runs. With the plan's ``watch.looks`` (fw-68), the run's
  first look is compared with its trip's reference look (scripts/clean_round_pictures.py): pictures that differ beyond
  the limits make it void (``look``), and the lane stops; a look that cannot be compared is a note
  (``look_not_comparable``); the numbers go into the journal either way.

Stop and go on: ``stop`` (or the file ``STOP`` / ``STOP_<lane>`` in the state folder) ends a lane after the run in
hand; the same ``lane`` command goes on with the next cell. A lane killed mid-run finds its open try at its next start
(by its process id, or by two marks in its processes' environment, the try and its state folder, so that a run of
another state folder with the same cell is never taken for its own): a run that finished is read and watched as
usual; one that did not, or that ended failed while its lane was gone, is recorded as lost (class D) and tried again.
Exit codes: 0 done or stopped, 2 refused (also: a try's own folder could not be told), 3 gate, 4 money limit, 5 run
refused, 6 bad in a row, 7 cost unknown or above its reservation, 8 busy too long, 9 void for a fault that would hit
other runs, 10 the score differs when computed again, 11 a placement rejected (a person tells the coordinator), 12
class D: a second within the lane's window, or a cause not named, 13 the lane waits for an owed cell, for a block
of an area it leaves out, or with nothing else left for later halves whose first halves have open cells, that only
lanes not running run (start one of them). No model is called by any
command but ``lane``, ``rerun-parked`` and ``guard``, and those refuse without ``--allow-model-calls``.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

PLAN_SCHEMA = "clean_round.plan/3"
SCHEDULE_SCHEMA = "clean_round.schedule/1"
OK_STATUSES = {"COMPLETED", "INIT_GATE_FAILED"}
TECHNICAL_STATUSES = {"SIMULATOR_FAILED", "PROVIDER_FAILED", "FAILED"}
METHOD_STATUSES = {"METHOD_FAILED", "WATCHDOG_STALL", "WALL_TIMEOUT", "PLACEMENT_REJECTED", "METHOD_ENDED_BEFORE_INIT"}
BUSY_EXIT = 75
REFUSED_EXIT = 2
HERE = Path(__file__).resolve().parent


class Refused(Exception):
    """A command refused before anything started (exit 2)."""


class LaneStop(Exception):
    def __init__(self, code: int, why: str):
        super().__init__(why)
        self.code, self.why = code, why


# ----- plan and schedule ------------------------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_path(value, base: Path) -> str:
    """A folder or file the plan names: ``~`` and ``${VAR}`` expanded (the plan holds no machine's folders: each machine
    sets the variables), then taken relative to the plan's own folder."""
    text = os.path.expanduser(os.path.expandvars(str(value)))
    if "$" in text:
        raise Refused(f"plan path {value!r}: a variable it names is not set on this machine")
    return str((base / text).resolve())


ARM_KEYS = {"id", "group", "on", "setting", "level", "options", "repeats", "world", "reading", "site", "note"}
WORLDS = (None, "open", "closure")
READINGS = ("pinned", "drawn", "none", "unchecked")
GROUP_ORDERS = ("listed", "seeded")
TRIP_ID = re.compile(r"^([A-Za-z0-9]+)-(\d{4})$")
EPISODE_AREA = re.compile(r"^area_([A-Za-z0-9]+)-")         # an episode id's area, as the runner reads it (inputs)
EPISODE_SLOT = re.compile(r"-(\d{4})$")
PROFILE_VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")      # $VAR or ${VAR} in a machine profile's path (machine.py)
SILENT_LEVEL = re.compile(r"^L0s\d+$")


def load_plan(path) -> dict:
    path = Path(path).resolve()
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused(f"plan {path}: {e}")
    if plan.get("schema") != PLAN_SCHEMA:
        raise Refused(f"plan {path}: schema is not {PLAN_SCHEMA}")
    for key in ("seed", "trip_sets", "groups", "arms", "models", "money", "retry", "watch", "gates", "lanes",
                "state_dir", "checkout", "runner", "run_flags"):
        if key not in plan:
            raise Refused(f"plan {path}: no {key!r}")
    where = f"plan {path}"
    groups = [g["name"] for g in plan["groups"]]
    if len(set(groups)) != len(groups):
        raise Refused(f"{where}: a group is named twice")
    for g in plan["groups"]:
        ts = plan["trip_sets"].get(g.get("trips"))
        if ts is None:
            raise Refused(f"{where}: group {g['name']} names no trip set of the plan ({g.get('trips')!r})")
        if sum(k in ts for k in ("areas", "trips", "closures")) != 1 or "episode" not in ts:
            raise Refused(f"{where}: trip set {g['trips']} holds an episode form and one of areas, trips or closures")
        if g.get("order", "seeded") not in GROUP_ORDERS:
            raise Refused(f"{where}: group {g['name']}: order is one of {GROUP_ORDERS}")
        if "start_if_left_usd" in g and not float(g["start_if_left_usd"]) >= 0:
            raise Refused(f"{where}: group {g['name']}: start_if_left_usd is a sum of dollars")
    for name, ts in plan["trip_sets"].items():
        bad = [t for t in ts.get("trips") or [] if not TRIP_ID.match(str(t))]
        if bad or ("trips" in ts and len(set(ts["trips"])) != len(ts["trips"])):
            raise Refused(f"{where}: trip set {name}: trips are AREA-SLOT ids, each once ({bad[:3]})")
        if ("trips" in ts and not ts["trips"]) or ("areas" in ts and not any((ts["areas"] or {}).values())):
            raise Refused(f"{where}: trip set {name}: it lists no trip (its arms would run nothing, and say nothing)")
    choices = plan.get("choices") or {}
    for a in plan["arms"]:                      # an arm's group may follow a choice: one word of the plan moves it
        rule = a.get("group")
        if isinstance(rule, dict):
            value = choices.get(rule.get("by"))
            if value is None or value not in rule or value == "by":
                raise Refused(f"{where}: arm {a.get('id')}: its group follows choice {rule.get('by')!r}, whose value "
                              f"{value!r} the arm does not name ({sorted(k for k in rule if k != 'by')})")
            a["_group_rule"], a["group"] = dict(rule), rule[value]
    for m in plan["models"]:
        if m.get("available_until"):
            try:
                dt.date.fromisoformat(m["available_until"])
            except ValueError:
                raise Refused(f"{where}: model {m['key']}: available_until is a date (YYYY-MM-DD)")
    first = plan.get("first_in_block")
    if first is not None and first not in {m["key"] for m in plan["models"]}:
        raise Refused(f"{where}: first_in_block {first!r} is no model key of the plan")
    passes = plan.get("passes")
    if passes is not None and sorted(passes) != sorted(m["key"] for m in plan["models"]):
        raise Refused(f"{where}: passes {passes!r} must name every model key of the plan once")
    if set(plan.get("halves_alone") or []) - set(groups):
        raise Refused(f"{where}: halves_alone names a group the plan does not have")
    ids = [a.get("id") for a in plan["arms"]]
    if len(set(ids)) != len(ids) or len({m["key"] for m in plan["models"]}) != len(plan["models"]):
        raise Refused(f"{where}: an arm id or a model key is there twice")
    for a in plan["arms"]:
        bad = {k for k in a if not k.startswith("_")} - ARM_KEYS          # _group_rule: the driver's own note
        if bad:
            raise Refused(f"{where}: arm {a.get('id')} has keys the driver does not know: {sorted(bad)}")
        if a.get("group") not in groups:
            raise Refused(f"{where}: arm {a.get('id')} names no group of the plan ({a.get('group')!r})")
        if not isinstance(a.get("options", {}), dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                               for k, v in a.get("options", {}).items()):
            raise Refused(f"{where}: arm {a['id']}: options are {{name: value}}, both text")
        if a.get("world") not in WORLDS or a.get("reading", "pinned") not in READINGS:
            raise Refused(f"{where}: arm {a['id']}: world is one of {WORLDS[1:]} or absent, reading one of {READINGS}")
        closures = "closures" in plan["trip_sets"][next(g["trips"] for g in plan["groups"] if g["name"] == a["group"])]
        if (a.get("world") is not None or a.get("level") in ("trip", "silent")) and not closures:
            raise Refused(f"{where}: arm {a['id']}: a world, the trip's own level or its silent map needs a closure "
                          "trip set")
        if a.get("on", True) and int(a.get("repeats", 0)) < 1:
            raise Refused(f"{where}: arm {a['id']} is on with no repeat")
    money = plan["money"]
    if not (float(money["limit_usd"]) > 0 and float(money["reserve_per_run_usd"]) > 0):
        raise Refused(f"{where}: money.limit_usd and money.reserve_per_run_usd must be positive")
    held = set().union(*(trip_set_areas(ts) for ts in plan["trip_sets"].values()))
    for name, spec in plan["lanes"].items():   # a lane that does not run an area (decision 42, 19 Dec 2026)
        if "not_areas" not in spec:
            continue
        out = spec["not_areas"]
        if not (isinstance(out, list) and all(isinstance(a, str) and a for a in out) and len(set(out)) == len(out)):
            raise Refused(f"{where}: lane {name}: not_areas is a list of area ids, each once ({out!r})")
        if not plan.get("passes"):
            raise Refused(f"{where}: lane {name}: not_areas needs passes (next_cell_passes holds the later blocks' "
                          "starts behind a block of an area the lane does not run; the plan without passes keeps its "
                          "own path as it is)")
        if set(out) - held:
            raise Refused(f"{where}: lane {name}: not_areas names {sorted(set(out) - held)}, which no trip set of "
                          "the plan holds")
    if any("not_areas" in spec for spec in plan["lanes"].values()):
        for a in arms_on(plan):                 # every cell is run by a lane: its arm's site, its area
            ts = plan["trip_sets"][next(g["trips"] for g in plan["groups"] if g["name"] == a["group"])]
            for area in sorted(trip_set_areas(ts)):
                if not any(lane_serves(plan, n, {"site": a.get("site", "any"), "area": area}) for n in plan["lanes"]):
                    raise Refused(f"{where}: no lane runs arm {a['id']}'s cells of area {area} (its site "
                                  f"{a.get('site', 'any')}; the lanes' serves and not_areas)")
    seats = plan["watch"].get("model_in_session", {})   # a seat that names no model in its calls (decision 51)
    if not (isinstance(seats, dict) and all(
            b in SESSION_RECORDS and isinstance(v, dict) and set(v) <= {"provider"}
            and all(isinstance(x, str) and x for x in v.values()) for b, v in seats.items())):
        raise Refused(f"{where}: watch.model_in_session is {{BACKEND: {{\"provider\": NAME}}}} (the provider may be "
                      f"left out) for a backend whose session record the driver reads ({sorted(SESSION_RECORDS)})")
    named = plan["watch"].get("model_reported_backends", ["claude"])
    for m in plan["models"]:                    # no model whose runs nothing holds to it
        if m.get("backend") not in named and m.get("backend") not in seats:
            raise Refused(f"{where}: model {m['key']} (backend {m.get('backend')!r}): nothing holds its runs to the "
                          "model: name its backend in watch.model_reported_backends (the provider names the model in "
                          "every call) or in watch.model_in_session (the seat's own session record names it)")
    lim = plan["watch"].get("gpu_used_mib_max")     # a GPU other work uses (decision 44, 19 Dec 2026)
    if lim is not None and not (isinstance(lim, (int, float)) and not isinstance(lim, bool) and math.isfinite(lim)
                                and lim > 0):
        raise Refused(f"{where}: watch.gpu_used_mib_max is a positive number of MiB ({lim!r})")
    for name, spec in plan["lanes"].items():
        if "nodes" in spec and not (isinstance(spec["nodes"], str) and re.fullmatch(r"[A-Za-z0-9_-]+", spec["nodes"])):
            raise Refused(f"{where}: lane {name}: nodes is a name of letters, digits, _ and - ({spec['nodes']!r})")
        if "local_gpu" in spec and not isinstance(spec["local_gpu"], bool):
            raise Refused(f"{where}: lane {name}: local_gpu is true or false ({spec['local_gpu']!r})")
        if (spec.get("nodes") or spec.get("local_gpu")) and lim is None:
            raise Refused(f"{where}: lane {name}: nodes and local_gpu need watch.gpu_used_mib_max, the limit of MiB "
                          "in use by other work")
    plan["_path"], plan["_sha256"] = str(path), sha256_file(path)
    base = path.parent
    for key in ("state_dir", "checkout"):
        plan[key] = plan_path(plan[key], base)
    for lane in plan["lanes"].values():
        lane["runs_dir"] = plan_path(lane["runs_dir"], base)
        if lane.get("machine"):
            lane["machine"] = plan_path(lane["machine"], base)
    for pin in (plan["gates"].get("programs") or {}).values():
        if pin.get("path"):
            pin["path"] = plan_path(pin["path"], base)
    marker = plan["gates"].get(WALKS_MARKER)
    if marker is not None and not (isinstance(marker, str) and HEX64.fullmatch(marker)):
        raise Refused(f"plan: gates.{WALKS_MARKER} is the sha256 of the official walks' marker (64 hex digits in lower "
                      "case, as sha256sum prints them), or null while it is not pinned")
    looks = plan["watch"].get("looks")
    if looks is not None:                       # the look check (fw-68); without the block it is off
        if not isinstance(looks, dict) or not isinstance(looks.get("folder"), str):
            raise Refused(f"{where}: watch.looks is {{folder, limits, refs}} (scripts/clean_round_pictures.py)")
        looks["folder"] = plan_path(looks["folder"], base)
    return plan


def arms_on(plan: dict) -> list:
    return [a for a in plan["arms"] if a.get("on", True)]


def trip_set_areas(ts: dict) -> set:
    """The areas a trip set holds, as its cells name them (``trips_of``): a listed trip's, a key of ``areas`` with a
    slot, a closure set's own."""
    if "trips" in ts:
        return {TRIP_ID.match(str(t)).group(1) for t in ts["trips"] or [] if TRIP_ID.match(str(t))}
    if "areas" in ts:
        return {a for a, slots in (ts["areas"] or {}).items() if slots}
    return {ts["closures"]} if isinstance(ts.get("closures"), str) else set()


def reading_of(arm: dict) -> str:
    """What map text a run of the arm must show: the arm's own word, else none for a run without the map (the map
    withheld or blank, or no map text), else drawn for the drawn reader (``map_reader=drawn``: the map's exact text,
    W7, pinned under the manifest's ``drawn_parses``), else the model's reading the area manifest pins (``parses``)."""
    if arm.get("reading"):
        return arm["reading"]
    o = arm.get("options") or {}
    if o.get("map_condition") in ("blank", "withheld") or o.get("map_text") == "none":
        return "none"
    return "drawn" if o.get("map_reader") == "drawn" else "pinned"


def read_manifest(root, plan: dict, area: str) -> dict | None:
    path = Path(root) / plan.get("area_manifests", "data/mapladder") / f"area_ml{area}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def trips_of(plan: dict, name: str, root) -> list:
    """The trips of one trip set, each {area, slot, episode form}; a closure trip set's (an area manifest's closure
    record, sha256-checked) also its own level, its closure's world file and each world's identity (open: W0, as
    mapped; closure: W_c)."""
    ts = plan["trip_sets"][name]
    if "trips" in ts:                                   # in the order listed (the analysis plan's order)
        return [{"area": TRIP_ID.match(t).group(1), "slot": TRIP_ID.match(t).group(2), "form": ts["episode"]}
                for t in ts["trips"]]
    if "areas" in ts:
        return [{"area": area, "slot": slot, "form": ts["episode"]} for area, slots in ts["areas"].items() for slot in slots]
    area = ts["closures"]
    man = read_manifest(root, plan, area)
    rec_pin = (man or {}).get("closures") or {}
    rec_path = Path(root) / str(rec_pin.get("file", ""))
    if not rec_pin or not rec_path.is_file():
        raise Refused(f"trip set {name}: {root} holds no closure record of area {area}")
    if sha256_file(rec_path) != rec_pin.get("sha256"):
        raise Refused(f"trip set {name}: {rec_path} is not the record the manifest pins")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    closures = {c["id"]: c for c in rec["closures"]}
    picked = ts.get("trip_ids")
    out = []
    for t in rec["trips"]:
        if ts.get("set") and t.get("set") != ts["set"]:
            continue
        if picked is not None and t["id"] not in picked:
            continue
        c = closures[t["closure"]]
        silent = (c.get("silent") or {}).get("level")
        if ts.get("with_silent_map") and not silent:
            continue
        out.append({"area": area, "slot": f"{int(t['slot']):04d}", "form": ts["episode"], "level": f"L{int(t['level'])}",
                    "closure": t["closure"], "record_id": t["id"], "silent_level": silent,
                    "world_file": c["world"]["file"], "world_file_sha256": c["world"]["sha256"],
                    "worlds": {"open": t["worlds"]["W0"]["world_sha256"], "closure": t["worlds"]["W_c"]["world_sha256"]}})
    if picked is not None and set(picked) - {t["record_id"] for t in out}:
        raise Refused(f"trip set {name}: the record has no usable trip {sorted(set(picked) - {t['record_id'] for t in out})}")
    if ts.get("order") == "closure_rounds":            # round k: the k-th trip of every closure, closures in record order
        rank, seen = [c["id"] for c in rec["closures"]], {}
        keyed = []
        for t in out:
            seen[t["closure"]] = seen.get(t["closure"], -1) + 1
            keyed.append(((seen[t["closure"]], rank.index(t["closure"])), t))
        out = [t for _, t in sorted(keyed, key=lambda kv: kv[0])]
    return out


def pins_of(root, plan: dict, area: str, level: str, reading: str) -> dict:
    """The map file and the map reading the area manifest pins for one area and level (None: no pin)."""
    man = read_manifest(root, plan, area)
    if man is None:
        return {"map_sha256": None, "parse_sha256": None}
    files = dict(man.get("files") or {})
    for key in ("redesign_levels", "silent_levels"):       # a redesigned or silent level pins its map in its own block
        for extra in (man.get(key) or {}).values():
            files.update(extra.get("files") or {})
    map_sha = (files.get(f"maps/{level}/map.png") or {}).get("sha256")
    table = {"pinned": "parses", "drawn": "drawn_parses"}.get(reading)
    parse = ((man.get(table) or {}).get(level) or {}).get("topology_sha256") if table else ""
    return {"map_sha256": map_sha, "parse_sha256": parse}


# the part of the study an arm belongs to, for the analysis (results): by its setting, a world makes it the blocked way
PART_OF_SETTING = {"oracle-ask-where": "skill", "K": "told_once"}


def make_schedule(plan: dict, root=None, arms=None) -> dict:
    """The blocks: group by group in the plan's order (so the money limit, which stops the last blocks, cuts the
    groups listed last), in each group round by round, in each round one block per trip in a seeded order, each block
    every arm of the group that has the round, for every model, once, in a seeded order: a block is complete per trip.
    ``root``: the checkout the trips and pins are read from (default the plan's); ``arms``: these arms in place of the
    arms switched on (the dry run's look at the arms switched off)."""
    root = Path(root or plan["checkout"])
    rng = random.Random(int(plan["seed"]))
    units = []
    arms = arms_on(plan) if arms is None else arms
    blocks = []
    for group in plan["groups"]:
        garms = [a for a in arms if a["group"] == group["name"]]
        if not garms:
            continue
        trips = trips_of(plan, group["trips"], root)
        for rnd in range(max(int(a["repeats"]) for a in garms)):
            order = list(trips)
            if group.get("order", "seeded") == "seeded":
                rng.shuffle(order)
            for t in order:
                cells = []
                for a in garms:
                    if int(a["repeats"]) <= rnd:
                        continue
                    level = {"trip": t.get("level"), "silent": t.get("silent_level")}.get(a.get("level"), a.get("level"))
                    if not level:
                        raise Refused(f"arm {a['id']}: trip {t['area']}-{t['slot']} (closure {t.get('closure')}) has no "
                                      f"{a.get('level')} level")
                    reading = reading_of(a)
                    world = a.get("world")
                    if SILENT_LEVEL.match(level) and world == "closure":     # W9: the silent map of the world's closure
                        sl = ((read_manifest(root, plan, t["area"]) or {}).get("silent_levels") or {}).get(level) or {}
                        if sl.get("closure") != t.get("closure"):
                            raise Refused(f"arm {a['id']}: level {level} is the silent map of closure {sl.get('closure')},"
                                          f" the world closes {t.get('closure')}")
                    part = ("blocked" if world else PART_OF_SETTING.get(a["setting"], "main"))
                    for m in plan["models"]:
                        cells.append({
                            "id": f"{trip_key(t)}|{a['id']}|{m['key']}|r{rnd}", "trip": trip_key(t),
                            "area": t["area"], "slot": t["slot"], "group": group["name"], "condition": a["id"],
                            "setting": a["setting"], "level": level, "reading": reading,
                            "map": "none" if reading == "none" else "shown", "options": dict(a.get("options") or {}),
                            "world_file": t["world_file"] if world == "closure" else None,
                            "world_sha256": t["worlds"][world] if world else None, "repeat": rnd,
                            "site": a.get("site", "any"), "model_key": m["key"], "model": m["model"],
                            "backend": m["backend"], "effort": m["effort"], "program": m.get("program", m["backend"]),
                            "episode": t["form"].format(area=t["area"], level=level, slot=t["slot"]),
                            "part": part, "world": world,
                            "pair": f"{t['record_id']} {t['closure']}" if t.get("record_id") else None,
                            **pins_of(root, plan, t["area"], level, reading)})
                rng.shuffle(cells)
                if plan.get("first_in_block"):     # its half of the block first (a model whose access ends)
                    cells.sort(key=lambda c: c["model_key"] != plan["first_in_block"])
                units.append({"group": group["name"], "trip": trip_key(t), "round": rnd, "cells": cells})
    passes = plan.get("passes")
    for p in passes or [None]:                  # passes: every group's half of one model, then of the next
        for u in units:
            half = [c for c in u["cells"] if p is None or c["model_key"] == p]
            if half:
                blocks.append({"index": len(blocks), "group": u["group"], "trip": u["trip"], "round": u["round"],
                               "pass": p, "cells": half})
    at = {(b["group"], b["trip"], b["round"], b["pass"]): b["index"] for b in blocks}
    for b in blocks:
        b["twins"] = [at[(b["group"], b["trip"], b["round"], q)] for q in passes or []
                      if q != b["pass"] and (b["group"], b["trip"], b["round"], q) in at]
        for pos, cell in enumerate(b["cells"]):
            cell["block"], cell["pos"], cell["pass"] = b["index"], pos, b["pass"]
    if passes:                                  # each cell's share of its arm's guesses: the set-asides
        guesses = arm_guesses(plan, [c for b in blocks for c in b["cells"]])
        for c in (c for b in blocks for c in b["cells"]):
            got = guesses.get((c["model_key"], c["condition"]))
            if got is None:
                raise Refused(f"passes: cell {c['id']} has no old cost to guess its price by, so its set-aside "
                              "cannot be computed")
            c["guess_usd"], c["guess_s"], c["high_usd"] = got["usd"], got["s"], got["usd"]["high"]
    shared = shared_runs(plan, blocks)
    if shared:
        raise Refused(f"two cells would be the same run ({'; '.join(shared[:3])}{' ...' if len(shared) > 3 else ''}): "
                      "each pair gets runs of its own; a trip set may share them only on purpose "
                      "(\"shared_runs\": \"on purpose\")")
    return {"schema": SCHEDULE_SCHEMA, "plan": plan["_path"], "plan_sha256": plan["_sha256"], "seed": plan["seed"],
            "runs": sum(len(b["cells"]) for b in blocks), "blocks": blocks}


CLOSED_WORLD = "+closure"                       # the cost table's level of a closed world's own row: "L0+closure"


def old_cost_key(c: dict) -> tuple:
    """The cost table's key of one cell: its model, the setting it is priced as (``OLD_SETTING``) and its level (a
    silent level as L0, a run with no map as ``none``)."""
    level = "L0" if SILENT_LEVEL.match(c["level"]) else c["level"]
    return c["model"], OLD_SETTING.get(c["setting"], c["setting"]), "none" if c["map"] != "shown" else level


def old_cost_row(table: dict, c: dict):
    """One cell's row of the cost table, or None. A cell of a closed world (a blocked way: the robot must find the
    closure and walk around it, so its run costs several times the open world's) is priced by a row of its own, level
    ``<level>+closure``, when the table has one; else as the open world's (the old round closed no way: a table of
    its runs alone has no such row)."""
    model, setting, level = old_cost_key(c)
    if c.get("world") == "closure" and (model, setting, level + CLOSED_WORLD) in table:
        return table[(model, setting, level + CLOSED_WORLD)]
    return table.get((model, setting, level))


def arm_guesses(plan: dict, cells: list) -> dict:
    """{(model key, condition): {"usd": the low, middle and high guess per run, "s": the mean wall seconds}}: the
    estimate's guess for all the runs of one model and condition (``price_range``: the error of their sum) shared out
    equally over them, so that the set-asides of a block's or a group's cells add up to the estimate's guess. One
    run's own high guess, with its whole spread, would be far too high a set-aside for a sum of runs."""
    table, per, out = old_costs(plan), {}, {}
    for c in cells:
        row = old_cost_row(table, c)
        if row is not None:
            per.setdefault((c["model_key"], c["condition"]), []).append(row)
    for k, rows in per.items():
        pr = price_range(rows)
        out[k] = {"usd": {x: round(max(0.0, pr[x]) / len(rows), 6) for x in ("low", "middle", "high")},
                  "s": sum(r["mean_wall_s"] for r in rows) / len(rows)}
    return out


def trip_key(t: dict) -> str:
    """A cell's trip key: AREA-SLOT; in a closure trip set the pair, AREA-SLOT~CLOSURE (its start and goal, and the
    closure it is run under): each pair gets its own run of each of its cells."""
    return f"{t['area']}-{t['slot']}" + (f"~{t['closure']}" if t.get("record_id") else "")


def run_identity(c: dict) -> tuple:
    """What makes two cells the same run: episode, setting, options, world, model, effort and repeat."""
    return (c["episode"], c["setting"], tuple(sorted(c["options"].items())), c.get("world_sha256"), c["model"],
            c["effort"], c["repeat"])


def shared_runs(plan: dict, blocks: list) -> list:
    """The cells of two trips (two pairs of a closure trip set, or two arms alike) that would be one run, unless both
    trip sets say so on purpose (``shared_runs``)."""
    on_purpose = {g["name"]: plan["trip_sets"][g["trips"]].get("shared_runs") == "on purpose" for g in plan["groups"]}
    seen, out = {}, []
    for b in blocks:
        for c in b["cells"]:
            k = run_identity(c)
            if k in seen and not (on_purpose[c["group"]] and on_purpose[seen[k]["group"]]):
                out.append(f"{seen[k]['id']} and {c['id']}")
            seen.setdefault(k, c)
    return out


def schedule_of(plan: dict) -> dict:
    """The schedule the lanes run: written once into the state folder; a lane refuses one made from another plan."""
    state = Path(plan["state_dir"])
    path = state / "schedule.json"
    if path.exists():
        sched = json.loads(path.read_text(encoding="utf-8"))
        if sched.get("plan_sha256") != plan["_sha256"]:
            raise Refused(f"{path} was made from another plan (sha256 {sched.get('plan_sha256')}, this plan "
                          f"{plan['_sha256']}): a plan never changes under a round; use a new state_dir")
        return sched
    state.mkdir(parents=True, exist_ok=True)
    with locked(plan):
        if path.exists():                      # another lane wrote it while this one waited for the lock
            sched = json.loads(path.read_text(encoding="utf-8"))
            if sched.get("plan_sha256") != plan["_sha256"]:
                raise Refused(f"{path} was made from another plan")
            return sched
        sched = make_schedule(plan)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(sched, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return sched


def cells_of(sched: dict) -> list:
    return [c for b in sched["blocks"] for c in b["cells"]]


def run_argv(plan: dict, cell: dict, rerun_of: str | None) -> list:
    argv = list(plan["runner"]) + list(plan["run_flags"]) + [
        "--episode", cell["episode"], "--setting", cell["setting"], "--repeat", str(cell["repeat"]),
        "--model", f"navigator={cell['model']}", "--backend", f"navigator={cell['backend']}",
        "--effort", f"navigator={cell['effort']}"]
    for name, value in cell["options"].items():
        argv += ["--option", f"{name}={value}"]
    if cell.get("world_file"):
        argv += ["--world", cell["world_file"]]
    if rerun_of:
        argv += ["--rerun-of", rerun_of]
    return argv + ["--allow-model-calls"]


# ----- the journal: one lock, append-only lines -------------------------------------------------------------------
def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


@contextlib.contextmanager
def locked(plan: dict):
    state = Path(plan["state_dir"])
    state.mkdir(parents=True, exist_ok=True)
    with open(state / "lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def journal_path(plan: dict) -> Path:
    return Path(plan["state_dir"]) / "journal.jsonl"


def _no_constant(name):
    raise ValueError(f"{name} is not a number the journal holds")


def read_rows(path) -> list:
    """A journal's rows. A line that cannot be read (a torn write: a full disk, a kill) is refused, never skipped: no
    lane counts money from a journal it cannot read whole (the README, "A torn journal")."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=_no_constant)
        except ValueError as e:
            raise Refused(f"journal {path} line {n} cannot be read ({e}): a torn write; repair it by hand before any "
                          "lane, guard or charge goes on (the README, 'A torn journal')") from None
        if not isinstance(row, dict):
            raise Refused(f"journal {path} line {n} is not a row")
        rows.append(row)
    return rows


def read_journal(plan: dict) -> list:
    return read_rows(journal_path(plan))


PLAN_MARK = "PLAN_SHA256"           # the one plan whose rows the state folder's journal holds


def append(plan: dict, row: dict) -> dict:
    """Write one journal row, whole: a number that is not finite is refused; a torn last line never swallows this one
    (a new line comes first); the row is on disk (fsync) before the caller goes on. The state folder belongs to one
    plan (``PLAN_SHA256``): a row of another plan is refused, so two plans never share (or split) one money count."""
    row = {"t": now(), **row}
    try:
        data = (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    except ValueError as e:
        raise Refused(f"journal: a row with a number that is not finite ({e})") from None
    mark = Path(plan["state_dir"]) / PLAN_MARK
    if mark.exists():
        if mark.read_text(encoding="utf-8").strip() != plan["_sha256"]:
            raise Refused(f"{plan['state_dir']} holds the journal of plan {mark.read_text().strip()}, not of this plan "
                          f"{plan['_sha256']}: a changed plan needs a new state_dir, the old journal named in "
                          "money.previous_journals")
    else:
        tmp = mark.with_name(PLAN_MARK + f".{os.getpid()}.tmp")
        tmp.write_text(plan["_sha256"] + "\n", encoding="utf-8")
        os.replace(tmp, mark)
    path = journal_path(plan)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        size = os.fstat(fd).st_size
        if size:
            with open(path, "rb") as fh:
                fh.seek(size - 1)
                if fh.read(1) != b"\n":
                    data = b"\n" + data
        n = os.write(fd, data)
        if n != len(data):
            raise OSError(f"journal: {n} of {len(data)} bytes written")
        os.fsync(fd)
    finally:
        os.close(fd)
    return row


def _amounts(values) -> float:
    """The sum of journal amounts; one that is not a finite number of zero or more is refused (fail closed)."""
    total = 0.0
    for v in values:
        x = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("nan")
        if not math.isfinite(x) or x < 0:
            raise Refused(f"journal: the amount {v!r} is not a finite number of zero or more")
        total += x
    return total


class State:
    """What the journal says: tries by cell (start, end), open tries, booked money, open guard reservations."""

    def __init__(self, rows: list):
        self.rows = rows
        self.starts, self.ends, self.charges, self.reserves, self.settles, self.pids = {}, {}, [], {}, {}, {}
        self.causes = {}                            # attempt -> the coordinator's lines on its class D failure
        self.last_day = None                        # the first model's last day: its cut kinds (``mark_last_day``)
        for r in rows:
            ev = r.get("event")
            if ev == "start":
                if r["attempt"] in self.starts:
                    raise Refused(f"journal: two starts of try {r['attempt']}")
                self.starts[r["attempt"]] = r
            elif ev == "end":
                self.ends[r["attempt"]] = r
            elif ev == "charge":
                self.charges.append(r)
            elif ev == "reserve":                       # by id, in order: two reservations of one id are two
                self.reserves.setdefault(r["id"], []).append(r)
            elif ev == "settle":
                self.settles.setdefault(r["id"], []).append(r)
            elif ev == "spawned":
                self.pids[r["attempt"]] = r["pid"]
            elif ev == "cause":
                self.causes.setdefault(r["attempt"], []).append(r)
            elif ev == "last_day" and self.last_day is None:
                self.last_day = r
        self.by_cell = {}
        for a, s in self.starts.items():
            self.by_cell.setdefault(s["cell"], []).append((s, self.ends.get(a)))
        self.folders = {os.path.realpath(f) for f in                # one spelling of a folder: its real path
                        ({e["folder"] for e in self.ends.values() if e.get("folder")}
                         | {f for ss in self.settles.values() for x in ss for f in x.get("folders") or []})}

    def open_tries(self, lane: str | None = None) -> list:
        return [s for a, s in self.starts.items() if a not in self.ends and (lane is None or s["lane"] == lane)]

    def spent(self) -> float:
        return _amounts([e.get("charged_usd") or 0 for e in self.ends.values()] + [c["usd"] for c in self.charges]
                        + [s["usd"] for ss in self.settles.values() for s in ss])

    def reserved(self) -> float:
        return _amounts([s["reserve_usd"] for a, s in self.starts.items() if a not in self.ends]
                        + [r["usd"] for i, rs in self.reserves.items() for r in rs[len(self.settles.get(i, [])):]])

    def like_key_seen(self, scope: str):
        """(t, cell, like key) of the round's first counted run of a scene (its trip and world), or None."""
        for s, e in sorted(((s, e) for tries in self.by_cell.values() for s, e in tries if e), key=lambda x: x[1]["t"]):
            w = e.get("watch") or {}
            if e.get("kind") in ("result", "method") and w.get("scope") == scope and w.get("like_key") is not None:
                return e["t"], e["cell"], w["like_key"]
        return None

    def words_seen(self, cell: dict):
        """The words of the first other run of the same trip and condition (any model, any repeat), or None."""
        found = []
        for cid, tries in self.by_cell.items():
            trip, cond = cid.split("|")[:2]
            if trip == cell["trip"] and cond == cell["condition"] and cid != cell["id"]:
                for s, e in tries:
                    if e and e.get("kind") in ("result", "method") and (e.get("watch") or {}).get("words"):
                        found.append((e["t"], cid, e["watch"]["words"]))
        return min(found) if found else None


def made_at(folder: Path) -> float:
    """When a run folder was made, as far as its files show: the oldest time of the folder, its config.json and its
    report.json (a folder written into later keeps its config's time)."""
    times = []
    for p in (folder, folder / "config.json", folder / "report.json"):
        try:
            times.append(p.stat().st_mtime)
        except OSError:
            pass
    return min(times) if times else 0.0


def outside_runs(plan: dict, state: State, prev=()) -> tuple:
    """(cost, folders) of the run folders in the lanes' results folders that no journal knows: a run made by hand
    still counts. A folder without a report.json (running, or killed) counts a reservation. A folder is left out only
    while a try of its trip and repeat is open and the folder was made after that try started (its own folder,
    counted by its reservation): a finished run made earlier by hand always counts."""
    seen = set(state.folders) | {os.path.realpath(s["folder"]) for s in state.starts.values() if s.get("folder")}
    for p in prev:
        seen |= set(p.folders)
    open_since = [(s, _epoch(s["t"])) for s in state.open_tries()]
    usd, found = 0.0, []
    for runs_dir in sorted({lane["runs_dir"] for lane in plan["lanes"].values()}):
        d = Path(runs_dir)
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_dir() or os.path.realpath(f) in seen or f.name.endswith((".view", ".tmp")):
                continue
            if any(f.name.startswith(f"{s['episode']}-r{s['repeat']}-") and made_at(f) >= t0 - 1.0
                   for s, t0 in open_since):     # 1 s: a file's time is the kernel's coarse time, a little behind
                continue                       # the folder of a try still running: counted by its reservation
            cost, _ = run_cost(plan, f, None)
            usd += float(plan["money"]["reserve_per_run_usd"]) if cost is None else cost
            found.append(str(f))
    return usd, found


def previous_states(plan: dict) -> list:
    """The round's earlier journals (``money.previous_journals``: the check trips', a plan's before it changed): their
    money counts here, every open reservation of theirs as spent."""
    return [State(read_rows(p)) for p in plan["money"].get("previous_journals") or []]


def money_parts(plan: dict, state: State) -> dict:
    """Money spent: this journal's runs, charges and settled guard runs, the earlier journals' (spent and still
    reserved), and every run folder no journal knows."""
    prev = previous_states(plan)
    out_usd, out_folders = outside_runs(plan, state, prev)
    before = sum(p.spent() + p.reserved() for p in prev)
    return {"spent": state.spent() + out_usd + before, "outside_runs": len(out_folders), "outside_usd": out_usd,
            "previous_usd": before}


TO_RUN = ("todo", "waiting", "parked")          # a cell that can still run (after a retry's wait, or the coordinator's line)


def real_try(end) -> bool:
    """A try that started a run: still open, or ended other than busy or refused (``cell_result``'s rule)."""
    return end is None or end.get("kind") not in ("busy", "refused")


def started_cells(state: State) -> set:
    return {cid for cid, tries in state.by_cell.items() if any(real_try(e) for _, e in tries)}


def first_pass_ended(plan: dict, local) -> bool:
    passes = plan.get("passes") or []
    m = next((m for m in plan["models"] if passes and m["key"] == passes[0]), None)
    return bool(m and m.get("available_until") and local is not None
                and local.date() >= dt.date.fromisoformat(m["available_until"]))


class Count:
    """The one money count at one moment; the door checks every start by it, the status and the dry run show it.

    - spent: this journal's runs, charges and guard runs, the earlier journals', and every run folder no journal knows;
    - running: every open try at the larger of its reservation and its cell's high guess, and every open guard
      reservation;
    - set aside (``passes``): the high guess of every owed cell, a cell still to run (to do, waiting for a retry, or
      parked) of a started block (one with a real try, not only busy or refused ones): the block's own first-pass
      cells (until the first model's last day) and its twin's later-pass cells; a pair is cut (nothing owed) when its
      first half is cut: not finished (every cell done or lost) by the first model's last day, or never started while
      money spent alone already leaves too little for its two halves (cut for the money); in ``halves_alone`` (main) a
      later half is owed also when its first half was cut by the last day, never when it was cut for the money (the
      coordinator, 18 Dec 2026); from the last day the cut kinds are the row ``last_day``'s (``mark_last_day``), so
      money spent after the day changes neither;
    - committed = spent + running + set aside.

    A start is checked by ``after``: an owed cell by spent + running + the set-asides of the owed cells ahead of it
    (the strict group order: by group, then pass, then paired before alone, then block) + its own running value; any
    other start (a block's first run, or any run of a plan without passes) by committed + the set-asides it adds (its
    block's cells and its twin's) + its running value + a margin of one reservation (passes), kept free so that the
    owed cells can always start one at a time. Every start keeps spent + running within the limit, and a run never
    costs more than its reservation: so money spent never passes the limit. That one assumption is checked after
    every run: a run that cost more than its reservation is charged its cost and stops its lane (exit 7), as does
    a guard run."""

    def __init__(self, plan: dict, sched, state: State, local=None):
        self.plan, self.sched, self.state = plan, sched, state
        self.local = local or dt.datetime.now()
        self.limit = float(plan["money"]["limit_usd"])
        self.reserve = float(plan["money"]["reserve_per_run_usd"])
        self.parts = money_parts(plan, state)
        self.spent = self.parts["spent"]
        self.by_id = cell_by_id(sched) if sched is not None else {}
        self.running = _amounts([max(float(x.get("reserve_usd", self.reserve)), self.high(self.by_id.get(x["cell"])))
                                 for x in state.open_tries()]
                                + [r["usd"] for i, rs in state.reserves.items() for r in rs[len(state.settles.get(i, [])):]])
        self.passes = plan.get("passes") if sched is not None else None
        self.margin = self.reserve if self.passes else 0.0
        self.st, self.owed, self.ahead, self.to_run = {}, {}, {}, {}
        self.started, self.finished, self.cut, self.cut_money, self.ended = set(), set(), set(), set(), False
        if self.passes:
            self._owe()
        self.set_aside = sum(self.owed.values())
        self.committed = self.spent + self.running + self.set_aside
        if not all(math.isfinite(x) for x in (self.spent, self.running, self.set_aside)):
            raise Refused("money: the count is not a finite number")

    @staticmethod
    def high(cell) -> float:
        return float((cell or {}).get("high_usd") or 0.0)

    def _owe(self):
        plan, sched, state = self.plan, self.sched, self.state
        first, alone = self.passes[0], set(plan.get("halves_alone") or [])
        self.ended = first_pass_ended(plan, self.local)
        self.st = {c["id"]: cell_state(c, state, plan)[0] for c in cells_of(sched)}
        self.started = {self.by_id[c]["block"] for c in started_cells(state) if c in self.by_id}
        blocks = sched["blocks"]
        self.to_run = {b["index"]: sum(self.high(c) for c in b["cells"] if self.st[c["id"]] in TO_RUN) for b in blocks}
        groups = [g["name"] for g in plan["groups"]]
        group_started = {blocks[i]["group"] for i in self.started}
        frozen = set(state.last_day.get("money_cut") or []) if self.ended and state.last_day else None
        for b in (b for b in blocks if b["pass"] == first):
            i = b["index"]
            if all(self.st[c["id"]] in ("done", "lost") for c in b["cells"]):
                self.finished.add(i)
                continue
            if i not in self.started:
                if frozen is not None:          # from the last day: the kind its row wrote, money spent since aside
                    money = i in frozen
                else:                           # money spent alone leaves too little for its two halves
                    x = self.first_to_run(b)
                    g = next(g for g in plan["groups"] if g["name"] == b["group"])
                    thr = g.get("start_if_left_usd") if b["group"] not in group_started else None
                    money = ((x is not None and self.spent + self.adds(x) + max(self.reserve, self.high(x))
                              + self.margin > self.limit + 1e-9)
                             or (thr is not None and self.limit - self.spent < float(thr) - 1e-9))
                if money:
                    self.cut.add(i)             # it never starts, and its pair is cut, in every group
                    self.cut_money.add(i)
                    continue
            if self.ended:
                self.cut.add(i)                 # the first model's last day came before it finished
        for b in blocks:
            i = b["index"]
            if b["pass"] == first:
                owe = i in self.started and i not in self.cut
            elif b["group"] in alone:           # main: also alone, when its first half was cut by the last day
                owe = i in self.started or any(t in self.started or (t in self.cut and t not in self.cut_money)
                                               for t in b["twins"])
            else:
                owe = any(t in self.started for t in b["twins"]) and not any(t in self.cut for t in b["twins"])
            if owe:
                for c in b["cells"]:
                    if self.st[c["id"]] in TO_RUN:
                        self.owed[c["id"]] = self.high(c)
        def key(cid):
            c = self.by_id[cid]
            b = blocks[c["block"]]
            paired = b["pass"] == first or any(t in self.started for t in b["twins"])
            return (groups.index(c["group"]), self.passes.index(c["pass"]), 0 if paired else 1, c["block"], c["pos"])
        total = 0.0
        for cid in sorted(self.owed, key=key):
            self.ahead[cid] = total
            total += self.owed[cid]

    def first_to_run(self, block: dict):
        return next((c for c in block["cells"] if self.st.get(c["id"]) == "todo"), None)

    def adds(self, cell: dict) -> float:
        """What a start of this cell adds to the set-asides (passes): nothing for an owed cell; for a block's first
        run its block's other cells still to run and, for a first-pass block, its twin's."""
        if not self.passes or cell["id"] in self.owed:
            return 0.0
        b = self.sched["blocks"][cell["block"]]
        add = self.to_run.get(b["index"], 0.0) - (self.high(cell) if self.st.get(cell["id"]) in TO_RUN else 0.0)
        if b["pass"] == self.passes[0]:
            add += sum(self.to_run.get(t, 0.0) for t in b["twins"]
                       if not any(c["id"] in self.owed for c in self.sched["blocks"][t]["cells"]))
        return add

    def after(self, cell: dict) -> float:
        run = max(self.reserve, self.high(cell))
        if cell["id"] in self.owed:
            return self.spent + self.running + self.ahead[cell["id"]] + run
        return self.committed + self.adds(cell) + run + self.margin

    def check(self, cell: dict, first_of_group: bool = False):
        """None when a start of this cell fits now; else ("wait", why) while money spent alone still leaves enough
        (owed cells paid below their guesses and running tries ending free money), or ("closed", why) when it never
        will (money spent only grows). ``first_of_group``: the group's first block, which starts only with its
        ``start_if_left_usd`` left after everything owed."""
        after = self.after(cell)
        g = next(g for g in self.plan["groups"] if g["name"] == cell["group"])
        thr = float(g["start_if_left_usd"]) if first_of_group and g.get("start_if_left_usd") is not None else None
        left = self.limit - self.committed
        if after <= self.limit + 1e-9 and (thr is None or left >= thr - 1e-9):
            return None
        why = (f"the money: ${after:.2f} counted with this run (committed ${self.committed:.2f}, set aside "
               f"${self.set_aside:.2f}) > ${self.limit:.2f}" if after > self.limit + 1e-9 else
               f"group {cell['group']} starts only with ${thr:.2f} left after everything owed: ${left:.2f} left")
        if cell["id"] in self.owed:
            return "wait", why
        ever = (self.spent + self.adds(cell) + max(self.reserve, self.high(cell)) + self.margin <= self.limit + 1e-9
                and (thr is None or self.limit - self.spent >= thr - 1e-9))
        return ("wait", why) if ever else ("closed", why)

    def summary(self) -> dict:
        p = self.parts
        return {"limit": self.limit, "spent": round(self.spent, 4), "reserved": round(self.running, 4),
                "set_aside": round(self.set_aside, 4), "margin": self.margin, "committed": round(self.committed, 4),
                "outside_runs": p["outside_runs"], "outside_usd": round(p["outside_usd"], 4),
                "previous_usd": round(p["previous_usd"], 4)}


def money(plan: dict, state: State, sched=None, local=None) -> dict:
    """The one count (``Count``) as numbers: spent, reserved (running), set aside, margin, committed, the limit."""
    if plan.get("passes") and sched is None:
        sched = round_schedule(plan)
    return Count(plan, sched if plan.get("passes") else None, state, local).summary()


def round_schedule(plan: dict):
    """The round's schedule if a lane has written it (read only; None before)."""
    path = Path(plan["state_dir"]) / "schedule.json"
    try:
        sched = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return sched if sched.get("plan_sha256") == plan["_sha256"] else None


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def price_table_rows(plan: dict, root=None) -> dict | None:
    """The rows of the repository's one price table (``money.price_table`` in the checkout: the table MIP and the run
    ledger price by), by model id; None when it cannot be read."""
    path = Path(root or plan["checkout"]) / plan["money"]["price_table"]
    try:
        stamp = path.stat().st_mtime_ns
        if _PRICES.get("key") != (str(path), stamp):
            rows = {}
            for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
                rows.setdefault(str(row["model"]), []).append(row)
            _PRICES.update(key=(str(path), stamp), rows=rows)
        return _PRICES["rows"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


_PRICES: dict = {}


def rates_of(plan: dict, model: str | None, root=None) -> dict | None:
    """USD per million tokens {input, cache_read, cache_write, output} of a model: its row on a MIP seat if it has one,
    else its only priced row (as MIP chooses); None when the table prices no such model."""
    rows = [r for r in ((price_table_rows(plan, root) or {}).get(str(model)) or []) if isinstance(r.get("usd_per_mtok"), dict)]
    row = next((r for r in rows if any(str(s).startswith("mip:") for s in r.get("seats") or ())), rows[0] if rows else None)
    if row is None:
        return None
    usd = row["usd_per_mtok"]
    return {k: float(usd.get(k) or 0.0) for k in ("input", "cache_read", "cache_write", "output")}


def _usd(x):
    """A cost the journal may hold: a finite number of zero or more, else None."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 else None


def _calls(x):
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def run_cost(plan: dict, folder: Path, model: str | None):
    """(cost in USD, or None when unknown; how it was found) of a run folder: the larger of report.json's priced cost
    (its ``caps_check``) and its tokens at the repository's pinned prices, plus a map reading the run paid for (not
    cached). Unknown (the caller charges the reservation and stops the lane) when any call has no price and the
    tokens cannot price them all, or when calls were made and nothing prices them. Zero only when nothing could have
    called a model: the method never started (``method_command`` is written before it starts; the runner's own test)
    or the run's ledger counted no call, and no count shows a call."""
    rep = read_json(Path(folder) / "report.json")
    if not isinstance(rep, dict):
        return None, "no report.json"
    caps = rep.get("caps_check") if isinstance(rep.get("caps_check"), dict) else {}
    cost_block = caps.get("cost_usd") if isinstance(caps.get("cost_usd"), dict) else {}
    calls_block = caps.get("model_calls") if isinstance(caps.get("model_calls"), dict) else {}
    priced = _usd(cost_block.get("priced"))
    unpriced = _calls(cost_block.get("unpriced_calls"))
    result = rep.get("method_result") if isinstance(rep.get("method_result"), dict) else {}
    usage = (result.get("usage_by_role") or {}).get("navigator") or {}
    model = model or ((rep.get("config") or {}).get("models") or {}).get("navigator", {}).get("model")
    rates = rates_of(plan, model)
    by_tokens = None
    if rates and isinstance(usage.get("input_tokens"), (int, float)) and isinstance(usage.get("output_tokens"), (int, float)):
        i, cr, cw, o = (float(usage.get(k) or 0) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens",
                                                            "output_tokens"))
        by_tokens = _usd((max(0.0, i - cr - cw) * rates["input"] + cr * rates["cache_read"] + cw * rates["cache_write"]
                          + o * rates["output"]) / 1e6)
    others = [r for r, u in (result.get("usage_by_role") or {}).items() if r != "navigator" and isinstance(u, dict)
              and (_calls(u.get("calls")) or 0) > 0]
    if others:                 # another role called a model: the navigator's tokens do not price every call
        by_tokens = None
    reading = rep.get("map_reading") if isinstance(rep.get("map_reading"), dict) else {}
    extra = 0.0
    if reading.get("cached") is False:          # the run read the map itself (a reader "none" spends 0.0)
        extra = _usd(reading.get("cost_usd"))
        if extra is None:
            return None, "cost unknown: the run read the map itself (not cached) and its reading names no cost"
    seen = [c for c in (_calls(calls_block.get("charged")), _calls(calls_block.get("counted")),
                        _calls(calls_block.get("reported_calls")), unpriced, _calls(result.get("calls")),
                        _calls(usage.get("calls"))) if c]
    known = [x for x in (priced, by_tokens) if x is not None]
    if known and not (unpriced and by_tokens is None) and not (seen and max(known) == 0):
        return max(known) + extra, ("report" if priced is not None and priced >= (by_tokens or 0) else
                                    "tokens at the pinned prices")
    if known or seen:
        return None, (f"cost unknown: {unpriced} calls without a price and no tokens to price them" if unpriced
                      else "cost unknown: calls were made and nothing prices them")
    if "method_command" not in rep:
        return extra, "no model call: the method never started"
    if _calls(calls_block.get("charged")) == 0:
        return extra, "no model call: the run's ledger counted none"
    return None, "cost unknown: the run's ledger does not show its calls"


RUN_FOLDER_LINE = re.compile(r"^run folder: (.+)$", re.M)       # the runner's last line (seal.py)


def said_folder(log_path) -> str | None:
    """The run folder a try's own output names (the runner prints ``run folder: <path>`` when it seals the run)."""
    try:
        found = RUN_FOLDER_LINE.findall(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    return found[-1].strip() if found else None


def config_is_cell(cell: dict, cfg) -> bool:
    """Whether a run's config is this cell's: episode, setting, model, effort and every option it sets."""
    if not isinstance(cfg, dict) or not cfg:
        return False
    nav = (cfg.get("models") or {}).get("navigator") or {}
    opts = cfg.get("options")
    return (cfg.get("episode_id", cell["episode"]) == cell["episode"] and cfg.get("setting") == cell["setting"]
            and nav.get("model") == cell["model"] and nav.get("effort") == cell.get("effort")
            and isinstance(opts, dict) and all(str(opts.get(k)) == str(v) for k, v in (cell.get("options") or {}).items()))


RUN_STAMP = re.compile(r"-(\d{8}T\d{6})\d*Z?$")  # the runner names a run folder <episode>-r<K>-<its start, UTC>


def named_since(folder: Path, since: float) -> bool:
    """Whether a run folder's name says it started at or after ``since`` (the try's start; 2 s for the second the
    stamp is cut to): a folder of another round, or of an earlier try, never is, whatever its files' times."""
    m = RUN_STAMP.search(Path(folder).name)
    if not m:
        return False
    started = dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
    return started >= since - 2.0


def find_folder(cell: dict, runs_dir: str, known: set, since: float, said: str | None = None):
    """(folder, candidates) of the run folder this try made. First the folder the try's own output names, when it is
    in the lane's results folder, of this trip and repeat, named for a start after the try's, and not another try's;
    only without it a search by name, which takes a folder only when its name says it started after the try did and
    its config.json exists and names this cell (a neighbour's folder still starting has none and is never taken). A
    folder of another round (round 1's, copied in) is never taken: its name's start is older. Two candidates: (None,
    both): the caller records the try and stops."""
    d = Path(runs_dir)
    prefix = f"{cell['episode']}-r{cell['repeat']}-"
    if said:
        p = Path(said)
        if (p.is_dir() and os.path.realpath(p.parent) == os.path.realpath(d) and p.name.startswith(prefix)
                and os.path.realpath(p) not in known and named_since(p, since)):
            return d / p.name, [d / p.name]
    if not d.is_dir():
        return None, []
    found = []
    for f in sorted(d.iterdir()):
        if not f.is_dir() or not f.name.startswith(prefix) or os.path.realpath(f) in known:
            continue
        if not named_since(f, since):
            continue
        try:
            if f.stat().st_mtime < since - 5:
                continue
        except OSError:
            continue
        cfg = read_json(f / "config.json") or (read_json(f / "report.json") or {}).get("config")
        if config_is_cell(cell, cfg):
            found.append(f)
    return (found[0] if len(found) == 1 else None), found


def classify(rc, folder) -> tuple:
    """(kind, status): result, method, technical, busy or refused."""
    rep = read_json(Path(folder) / "report.json") if folder else None
    status = rep.get("status") if isinstance(rep, dict) else None
    if rc == BUSY_EXIT or status == "SIM_BUSY":
        return "busy", status or f"exit {rc}"
    if status is None:
        return ("refused", f"exit {rc}") if rc == REFUSED_EXIT and folder is None else ("technical", "no report.json")
    if status in OK_STATUSES:
        return "result", status
    if status in METHOD_STATUSES:
        return "method", status
    return "technical", status


def class_d_cause(folder, status) -> str | None:
    """The cause of a class D failure in one line, named from the run's own records: the scored record's failure (its
    type, message and problems), else report.json's provider failure or the truth dump's error; None when they name
    none (the lane then stops: a person looks)."""
    if folder is None:
        return None
    rec = read_json(Path(folder) / "evaluation" / "episode_record.json")
    if isinstance(rec, dict) and rec.get("failure_class") == "D" and isinstance(rec.get("failure"), dict):
        f = rec["failure"]
        if f.get("type"):
            probs = "; ".join(str(p) for p in f.get("problems") or [])
            return f"{f['type']}: {f.get('message') or ''}{f' ({probs})' if probs else ''}".strip()
    rep = read_json(Path(folder) / "report.json")
    rep = rep if isinstance(rep, dict) else {}
    pf = rep.get("provider_failure")
    if status == "PROVIDER_FAILED" and isinstance(pf, dict):
        p = pf.get("provider") if isinstance(pf.get("provider"), dict) else {}
        if p or pf.get("message"):
            return (f"ProviderUnavailable: {pf.get('message') or 'the provider failed the call'} (api_error_status "
                    f"{p.get('api_error_status')}, api_error {p.get('api_error')}, origin {p.get('api_error_origin')}, "
                    f"kind {pf.get('kind')})")
    dump = rep.get("truth_dump")
    if status == "SIMULATOR_FAILED" and isinstance(dump, dict):
        if dump.get("server_killed"):
            return "SimCrashed: the simulator server hung after the trip and the runner killed it"
        err = dump.get("error") if isinstance(dump.get("error"), dict) else {}
        if err.get("type"):
            return f"{err['type']}: {err.get('message') or ''}".strip()
    return None


def is_class_d(end: dict) -> bool:
    return bool(end.get("class_d")) or end.get("kind") == "interrupted" or end.get("status") in CLASS_D


def calls_of(rep: dict) -> int:
    """The model calls a run made: the largest of every counter its report holds (the run ledger's charged, counted
    and reported calls, its unpriced ones, result.json's calls and the navigator's usage). One alone may be missing: a
    method stopped before its result writes no usage, while its ledger counted its calls."""
    caps = rep.get("caps_check") if isinstance(rep.get("caps_check"), dict) else {}
    calls_block = caps.get("model_calls") if isinstance(caps.get("model_calls"), dict) else {}
    cost_block = caps.get("cost_usd") if isinstance(caps.get("cost_usd"), dict) else {}
    result = rep.get("method_result") if isinstance(rep.get("method_result"), dict) else {}
    by_role = result.get("usage_by_role") if isinstance(result.get("usage_by_role"), dict) else {}
    usage = by_role.get("navigator") if isinstance(by_role.get("navigator"), dict) else {}
    found = [_calls(calls_block.get(k)) for k in ("charged", "counted", "reported_calls")]
    found += [_calls(cost_block.get("unpriced_calls")), _calls(result.get("calls")), _calls(usage.get("calls"))]
    return max([c for c in found if c is not None] or [0])


# ----- the watcher ------------------------------------------------------------------------------------------------
def words_of(folder: Path) -> dict | None:
    """sha256 of the system prompt, the opening and the tools the method's session was given (its session_inputs)."""
    path = Path(folder) / "method" / "mip" / "run" / "episode_0.jsonl"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.split("\n"):
        if '"session_inputs"' not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("kind") != "session_inputs":
            continue

        def h(x):
            return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]
        tools = [{k: t.get(k) for k in ("name", "description", "input_schema")} for t in (r.get("tool_schemas") or [])
                 if isinstance(t, dict)]
        return {"system": h(r.get("system_prompt") or ""), "opening": h(r.get("first_prompt") or ""), "tools": h(tools),
                "effort_sent": r.get("effort_sent")}
    return None


# A seat whose client names no model in its calls (the Codex CLI: MIP's recorder keeps "model": None for it) is held
# to the planned model by its client's own record of the session instead (decision 51, 19 Dec 2026): the rollout file
# the client writes into the run's private home, one per run. Read of it, and nothing else: the model and the effort
# each turn ran with (turn_context), the same where the turn's collaboration settings and the thread's settings name
# them (client 0.172.0 names both in both), the model where the session's state names it (it names no effort), the
# provider (session_meta, and the thread's settings where they name one), and the turn of every response whose usage
# it holds. No text of a session is read.
SESSION_RECORDS = {"codex": "method/mip/run/codex_home/*/sessions/*/*/*/rollout-*.jsonl"}
NOT_NAMED = "(not named)"


def _at(doc, *keys):
    """doc[k1][k2]..., or None where a step is no table."""
    for k in keys:
        doc = doc.get(k) if isinstance(doc, dict) else None
    return doc


def session_model(folder: Path, backend: str) -> dict:
    """What a seat's own records of the session say of the model that ran: ``files`` (the records under the run's
    folder), ``turns`` (the turns they name), ``models``, ``efforts`` and ``providers`` (every one named, sorted; a turn
    or a session that names none counts as ``NOT_NAMED``, and so does the provider of a record with a turn and no
    session row: the thread's settings add to the session's word and never stand in for it), ``responses`` (those
    whose usage the records hold), ``stray`` (those of a turn the records do not name; a turn id that is no string
    names no turn) and ``unread`` (rows that are no JSON table: a client that was killed may cut its last row);
    ``error`` when a record cannot be opened. A value of another type than the client writes is never an error here:
    it names nothing, and so does an empty text (in a turn: ``NOT_NAMED``; in the other places: nothing). A row
    nested deeper than Python reads is an unread row."""
    got = {"files": 0, "turns": 0, "models": set(), "efforts": set(), "providers": set(), "responses": 0, "stray": 0,
           "unread": 0, "error": None}

    def name(x):
        return x if isinstance(x, str) and x else NOT_NAMED
    files = sorted(Path(folder).glob(SESSION_RECORDS[backend]))
    got["files"] = len(files)
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            got["error"] = f"{path.name}: {type(e).__name__}"
            break
        turns, used, n_turns, n_metas = set(), [], 0, 0
        for line in text.split("\n"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):        # no JSON, or nested deeper than Python reads
                row = None
            if not isinstance(row, dict):
                got["unread"] += 1
                continue
            kind, payload = row.get("type"), row.get("payload")
            named = []                          # (models, efforts or providers; what the row may name there)
            if kind == "turn_context":
                got["turns"] += 1
                n_turns += 1
                if isinstance(_at(payload, "turn_id"), str):
                    turns.add(payload["turn_id"])
                got["models"].add(name(_at(payload, "model")))
                got["efforts"].add(name(_at(payload, "effort")))
                also = _at(payload, "collaboration_mode", "settings")
                named = [(got["models"], _at(also, "model")), (got["efforts"], _at(also, "reasoning_effort"))]
            elif kind == "session_meta":
                n_metas += 1
                got["providers"].add(name(_at(payload, "model_provider")))
            elif kind == "world_state":
                named = [(got["models"], _at(payload, "state", "model", "model")),
                         (got["models"], _at(payload, "state", "collaboration_mode", "model"))]
            elif kind == "event_msg" and _at(payload, "type") == "thread_settings_applied":
                settings = _at(payload, "thread_settings")
                also = _at(settings, "collaboration_mode", "settings")
                named = [(got["models"], _at(settings, "model")), (got["efforts"], _at(settings, "reasoning_effort")),
                         (got["models"], _at(also, "model")), (got["efforts"], _at(also, "reasoning_effort")),
                         (got["providers"], _at(settings, "model_provider_id"))]
            elif kind == "token_usage_record":
                used.append(_at(payload, "turn_id"))
            for into, value in named:
                if isinstance(value, str) and value:        # "where they name one": an empty text names none
                    into.add(value)
        if n_turns and not n_metas:             # the provider is the session's word: the thread's settings add to
            got["providers"].add(NOT_NAMED)     # it and never stand in for it
        got["responses"] += len(used)
        got["stray"] += sum(1 for t in used if not isinstance(t, str) or t not in turns)
    for k in ("models", "efforts", "providers"):
        got[k] = sorted(got[k])
    return got


def session_model_problems(got: dict, cell: dict, seat: dict, asked: bool) -> list:
    """Why a run's own session records do not vouch for the planned model; empty when they do. A run that called the
    model and wrote its result (``asked``) shows one record, a turn at least, the planned model and effort and no other
    in every place that names one, the planned provider (when the plan names one) and no response of a turn it does
    not name. A run that ended before that may show no record; what it shows is never another's, and a turn that
    names no model or no effort, or a record with a turn and no session row (no provider), is another's there too:
    the client names all three in every record it starts, so such a record is void and a person looks (reviewer L,
    20 Dec 2026: kept so, and said in the manual)."""
    if got.get("error"):
        return [f"the seat's own record of the session cannot be read ({got['error']})"]
    if asked and got["files"] != 1:
        return [f"the seat's own records of the session: {got['files']}, not one (they name models {got['models']}, "
                f"efforts {got['efforts']}, providers {got['providers']})"]
    if asked and got["turns"] < 1:
        return ["the seat's own record of the session names no turn"]
    want = [("model", got["models"], cell["model"])]
    if cell["effort"] != "default":             # the seat word default sends no effort: the client fills in its own
        want.append(("effort", got["efforts"], cell["effort"]))
    if seat.get("provider"):
        want.append(("provider", got["providers"], seat["provider"]))
    out = [f"the seat's own record of the session names {what} {seen}, planned {planned}"
           for what, seen, planned in want if ((seen != [planned]) if asked else bool(set(seen) - {planned}))]
    if got["stray"]:
        out.append(f"{got['stray']} of the {got['responses']} responses on the seat's own record of the session belong "
                   "to no turn it names")
    return out


def helper_facts(plan: dict, folder: Path) -> dict:
    """Pictures and the score computed again, from scripts/clean_round_check.py in the checkout's interpreter."""
    w = plan["watch"]
    py = w.get("check_python") or ".venv/bin/python"
    py = str(Path(plan["checkout"]) / py) if not os.path.isabs(py) else py
    helper = w.get("check_script") or str(HERE / "clean_round_check.py")
    looks = w.get("looks")                      # the look check (fw-68): its block, its folder resolved, on stdin
    argv = [py, "-I", "-B", helper, str(folder), "--framework", "--dark-mean", str(w["dark_mean"]), "--dark-std",
            str(w["dark_std"]), "--pictures-max", str(w["pictures_max"])] + (["--rescore"] if w.get("rescore") else []
                                                                            ) + (["--looks-stdin"] if looks else [])
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=float(w.get("check_timeout_s", 600)),
                             cwd=plan["checkout"], input=json.dumps(looks) if looks else None)
        return json.loads(out.stdout.strip().split("\n")[-1]) if out.returncode == 0 else {
            "error": f"check exit {out.returncode}: {out.stderr.strip()[-300:]}"}
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError) as e:
        return {"error": f"check failed: {e}"}


SIM_CODE = "framework/eval/src"            # the simulator server's code (mapnav_eval: carrier.py, course.py, the server)
HASHING = "framework/eval/src/mapnav_eval/hashing.py"     # the repository's folder hash, standard library only


def sim_code_digest(root) -> str | None:
    """The digest of the simulator side's code in a checkout as a site's host checks it (``link.digest(folder,
    "code")``: ``hashing.tree_sha256`` over the .py and .json files), by the checkout's own hashing module."""
    path = Path(root) / HASHING
    if not path.is_file() or not (Path(root) / SIM_CODE).is_dir():
        return None
    spec = importlib.util.spec_from_file_location("_clean_round_hashing", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.tree_sha256(str(Path(root) / SIM_CODE), (".py", ".json"))


def site_job(rep) -> dict:
    """report.json's ``sim.site.job``: the site's job as its host saw it when the job started (its node, ``slurm_node``,
    and its GPUs, ``gpus``), or {}."""
    job = rep
    for key in ("sim", "site", "job"):
        job = job.get(key) if isinstance(job, dict) else None
    return job if isinstance(job, dict) else {}


def gpu_in_use(rep) -> int | None:
    """The most memory in use, in MiB, on the GPUs the run's simulator job saw when it started (``sim.site.job.gpus``,
    one text a GPU, "NAME, DRIVER, TOTAL MiB, USED MiB"; a free card shows 35 to 362 MiB); None when the report names
    no GPU, or when a text's last field is not a whole number of MiB."""
    gpus, used = site_job(rep).get("gpus"), []
    if not isinstance(gpus, list) or not gpus:
        return None
    for g in gpus:
        m = re.fullmatch(r"([0-9]+) MiB", g.rsplit(",", 1)[1].strip()) if isinstance(g, str) and "," in g else None
        if m is None:
            return None
        used.append(int(m.group(1)))
    return max(used)


def sim_code_problem(plan: dict, rep: dict) -> str | None:
    """None when the run's report shows that its simulator ran the checkout's simulator code. A server on this machine
    runs it from the checkout itself (its commit and clean tree are checked apart); a site's server starts only after
    the site's host found its copy of every code folder byte for byte equal to this machine's: the report's
    ``sim.site.inputs_verified`` (the runner records it from the host's check) must name no mismatch and hold the
    pinned checkout's digest of the simulator's code."""
    site = (rep.get("sim") or {}).get("site")
    if not site:
        return None
    name = site.get("name") if isinstance(site, dict) else site
    ver = site.get("inputs_verified") if isinstance(site, dict) else None
    if not isinstance(ver, dict):
        return f"site {name}: the report does not say which code the site checked (sim.site.inputs_verified)"
    count = ver.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return f"site {name}: its host reported no check of its copies (inputs_verified count {count!r})"
    if ver.get("mismatches") != []:
        return f"site {name}: its copies differ: {ver.get('mismatches')}"
    if "_sim_code_digest" not in plan:
        plan["_sim_code_digest"] = sim_code_digest(plan["checkout"])
    want = plan["_sim_code_digest"]
    if not want or want not in set((ver.get("code") or {}).values()):
        return f"site {name}: the simulator code it checked is not the checkout's ({want})"
    return None


# The class of a finished run (the coordinator's final rule, 18 Dec 2026), decided by one function in one order on
# every finished run, a result or the method's own failure, before any outcome is read:
# - void for a reason of this one run (THIS_RUN): never counts, kept, tried again within the same number of tries;
# - void for a fault that would hit other runs too (every other code): never counts, kept, and the lane stops at once;
# - the score computed again differs: counts once scored again from its record, never run again; the lane stops;
# - else it counts (a method's failure too), with notes for what looks odd (moved little, dark pictures).
THIS_RUN = ("client_text", "manifest", "map_reading_changed", "no_session_inputs", "no_record",
            "gpu_in_use")             # its node's GPU was used by other work: the node is left out from now on
# What the journal keeps of a run's look check (fw-68), whatever its verdict: every number measured (per camera too)
# and the limits that judged them, so that the round's whole distribution is on record.
LOOK_FIELDS = ("state", "key", "verdict", "pictures", "mean_abs_diff", "largest_abs_diff", "largest_share_off",
               "mean_share_off", "per_view", "limits", "over", "why")
# A method's end the runner scores without a record: the start check failed (RUNS.md 4: no re-run, log it and tell
# the coordinator). It counts as the method's end, and its lane stops so that a person tells the coordinator.
NO_RECORD_STATUSES = ("PLACEMENT_REJECTED",)


def watch(plan: dict, cell: dict, folder: Path, state: State) -> dict:
    """The watcher's verdict on one finished run: its class (void, rescore or counts), the void reasons (code, text)
    and whether one of them would hit other runs too (``stop``), the notes, its words and like key. The framework's
    own rules decide what they know (``pairing.integrity_refusal``, ``unpairable_reason``, ``like_key``, by the
    helper in the checkout's interpreter); the plan's identity of the run adds what they do not know: trip, setting,
    repeat, options, model, effort, the provider's model (of a seat that names none in its calls: its own session
    record's model, effort and provider, ``session_model``), program version, commit, map, map text, world, words, the
    simulator's code. No outcome field (arrived, declared, end reason, path) is read before the class is decided."""
    w = plan["watch"]
    rep = read_json(folder / "report.json") or {}
    cfg = rep.get("config") or read_json(folder / "config.json") or {}
    void, notes = [], []

    def need(cond, code, why):
        if not cond:
            void.append((code, why))

    # 1. the plan's identity of the run
    nav = (cfg.get("models") or {}).get("navigator") or {}
    opts = cfg.get("options") or {}
    need(cfg.get("episode_id") == cell["episode"], "trip", f"trip: the run's episode is {cfg.get('episode_id')!r}")
    need(cfg.get("setting") == cell["setting"], "setting", f"setting {cfg.get('setting')!r}")
    need(cfg.get("repeat") == cell["repeat"], "repeat", f"repeat {cfg.get('repeat')!r}")
    for k, v in cell["options"].items():
        need(str(opts.get(k)) == v, f"option_{k}", f"option {k}={opts.get(k)!r}, planned {v}")
    need(nav.get("model") == cell["model"] and nav.get("backend") == cell["backend"], "model",
         f"model {nav.get('model')}/{nav.get('backend')}")
    need(nav.get("effort") == cell["effort"], "effort", f"effort {nav.get('effort')}")
    src = rep.get("method_source") or {}
    need(src.get("commit") == plan["gates"]["commit"], "commit", f"code: commit {src.get('commit')}")
    need((rep.get("worktree") or {}).get("clean") is True, "commit", "code: the checkout was not clean")
    result = rep.get("method_result") if isinstance(rep.get("method_result"), dict) else None
    usage = ((result or {}).get("usage_by_role") or {}).get("navigator") or {}
    calls = calls_of(rep)                       # any counter: a run that called the model shows its session inputs
    asked = result is not None and calls > 0    # its program and model are asked of a run that wrote its result
    words = words_of(folder)
    # what a run that called the model must show; a method that ended before its first call (its own failure, class C)
    # shows none of it, and nothing it shows may be another's
    pin = (plan["gates"].get("programs") or {}).get(cell["program"]) or {}
    versions = set(usage.get("client_versions") or [])
    if pin.get("version"):
        need(versions == {pin["version"]} if asked else versions <= {pin["version"]}, "program_version",
             f"program {cell['program']} {sorted(versions)} not {pin['version']}")
    reported = ((rep.get("models") or {}).get("navigator") or {}).get("reported") or []
    if cell["backend"] in w.get("model_reported_backends", ["claude"]) and asked:
        need(set(reported) == {cell["model"]}, "reported_model", f"the provider reported model {reported}")
    else:
        need(set(reported) <= {cell["model"]}, "reported_model", f"the provider reported model {reported}")
    session = None                              # a seat that names no model in its calls: its own session record
    seat = (w.get("model_in_session") or {}).get(cell["backend"])
    if seat is not None:
        session = session_model(folder, cell["backend"])
        for why in session_model_problems(session, cell, seat, asked):
            need(False, "session_model", why)
    need(cell.get("map_sha256") and (rep.get("inputs_sha256") or {}).get("map") == cell["map_sha256"], "map",
         f"map {(rep.get('inputs_sha256') or {}).get('map')} not the pinned {cell.get('map_sha256')}")
    # the map text: the reading the runner planned and gave the method before it started (report.json planned_parse,
    # written for a method that later failed too); whether it changed under the run is the framework's check
    # (integrity.parse_cache_changed); a method that read another is the method's own failure (class C)
    reading = rep.get("map_reading") or {}
    planned = (rep.get("planned_parse") or {}).get("topology_sha256")
    if cell.get("reading", "pinned") in ("pinned", "drawn"):
        need(cell.get("parse_sha256") and planned == cell["parse_sha256"], "map_text",
             f"map text {planned} not the {cell.get('reading', 'pinned')} one the manifest pins "
             f"({cell.get('parse_sha256')})")
        if cell.get("reading", "pinned") == "pinned" and w.get("map_reading_must_be_cached") and "cached" in reading:
            need(reading.get("cached") is True, "map_text", "the map reading was not the cached one")
    elif cell.get("reading") == "none":
        need(not planned and not reading.get("parse_sha256"), "map_text", "a map reading in a run with no map")
    rec = read_json(folder / "evaluation" / "episode_record.json")
    rec = rec if isinstance(rec, dict) else None
    if cell.get("world_sha256"):                # the record's world, and the row identity's (a run without a record)
        row = rep.get("row_identity") if isinstance(rep.get("row_identity"), dict) else {}
        ran = ([(rec.get("identity") or {}).get("world_sha256")] if rec is not None else []) + (
            [row.get("world_sha256")] if rec is None or "world_sha256" in row else [])
        need(bool(ran) and all(x == cell["world_sha256"] for x in ran), "world",
             f"world {', '.join(map(str, ran)) or None} not the planned {cell['world_sha256']}")
    if w.get("sim_code_must_match"):            # the simulator side's code as it ran (here, or on a site)
        why = sim_code_problem(plan, rep)
        need(why is None, "sim_code", why)
    lim = w.get("gpu_used_mib_max")
    if lim is not None:                         # decision 44: a run on a GPU other work already uses never counts
        used = gpu_in_use(rep)
        need(used is None or used <= lim, "gpu_in_use",
             f"its GPU had {used} MiB in use by other work when its simulator's job started, more than the limit of "
             f"{lim:g} MiB (node {site_job(rep).get('slurm_node') or 'not named'})")
    man = read_json(folder / "manifest.json") or {}
    need(man.get("status") == "finalized", "manifest", f"manifest {man.get('status')}")
    need(words is not None or not calls, "no_session_inputs", "the model was called but no session inputs were recorded")
    if words:
        need(words.get("effort_sent") == cell["effort"], "effort", f"effort sent {words.get('effort_sent')}")
        seen = state.words_seen(cell)
        if seen:
            need(all(seen[2].get(k) == words.get(k) for k in ("system", "opening", "tools")), "words",
                 f"words differ from {seen[1]}")
    # 2. the framework's own rules, and the like key against the plan and the round's first run of this scene
    facts = helper_facts(plan, folder)
    scope = f"{cell['trip']}|{cell.get('world') or 'W0'}"
    lk = facts.get("like_key")
    halt = None
    if facts.get("error"):
        need(False, "check_failed", facts["error"])
    elif rep.get("scoring_refused"):            # the scoring's fault: it would refuse other runs too
        sr = rep["scoring_refused"]
        need(False, "scoring_refused", f"the scorer refused to score it ({sr.get('type') if isinstance(sr, dict) else sr}"
                                       "): a fault of the scoring, never of this run")
    elif not facts.get("record") and rep.get("status") in NO_RECORD_STATUSES:
        halt = (f"{rep.get('status')}: no record by the runner's rule, never run again (RUNS.md 4); a person tells "
                "the coordinator")
        notes.append(("no_record", halt))
    elif not facts.get("record"):
        need(False, "no_record", "no scored record (evaluation/episode_record.json)")
    else:
        if w.get("coordinate_rule") is not None:    # the leak scan's rule the plan asks (rule 2: one written point)
            scan = rep.get("leak_scan") if isinstance(rep.get("leak_scan"), dict) else {}
            need(scan.get("coordinate_rule") == w["coordinate_rule"], "leak_rule",
                 f"its leak scan used coordinate rule {scan.get('coordinate_rule')}, not rule {w['coordinate_rule']}")
        integ = facts.get("integrity") or {}
        if integ.get("refusal"):                        # every reason, so that none hides another (a leak hit too)
            codes = integ.get("codes") or [integ.get("code") or "integrity"]
            for i, code in enumerate(codes):
                need(False, code, integ["refusal"] if i == 0 else f"the record's integrity also refuses it: {code}")
        need(not facts.get("unpairable"), "unpairable", facts.get("unpairable"))
        if lk is None:
            need(False, "like_key", "no scoring meta (evaluation/episode_scoring.json)")
        else:
            commit = str((lk.get("harness") or {}).get("commit") or "").split(":")[0]
            need(commit == plan["gates"]["commit"], "like_key", f"scored by the harness of commit {commit}")
            for k, v in ((w.get("scene_pins") or {}).get(cell["area"]) or {}).items():     # the planned scene
                need(lk.get(k) == v, "like_key", f"the loaded scene's {k} is {lk.get(k)}, not the planned {v}")
            ref = state.like_key_seen(scope)
            if ref:
                diff = like_key_diff(ref[2], lk)
                need(not diff, "like_key", f"scored or run unlike {ref[1]} (same trip and world): {', '.join(diff)}")
    look = None                                 # the first look against its trip's reference (fw-68)
    if w.get("looks") and not facts.get("error"):
        got = facts.get("look") if isinstance(facts.get("look"), dict) else {
            "state": "error", "why": "the helper said nothing of the look"}
        look = {k: got[k] for k in LOOK_FIELDS if k in got}
        if got.get("state") == "compared":
            how = (f"{got.get('pictures')} pictures, (a) mean difference {got.get('mean_abs_diff')}, (b) largest "
                   f"picture's {got.get('largest_abs_diff')} of 255, (c) largest share of pixels off "
                   f"{got.get('largest_share_off')}; above the limits of {(got.get('limits') or {}).get('of')}: "
                   f"{', '.join(got.get('over') or [])}" if got.get("pictures") else got.get("why"))
            need(got.get("verdict") == "same", "look", f"its first look differs from the reference look "
                                                       f"{got.get('key')}: {how}; a person looks at the pictures")
        elif got.get("state") != "not_comparable":
            need(False, "look", f"the look check: {got.get('why')}")
    rescore = None
    if w.get("rescore") and not facts.get("error") and facts.get("record"):
        if facts.get("rescore_error"):
            rescore = f"it cannot be scored again: {facts['rescore_error']}"
        elif facts.get("rescore_equal") is not True:
            rescore = f"the score computed again differs: {facts.get('rescore_diff')}"
    # 3. what looks odd in the planned run (read only now)
    path_m = (rep.get("evaluation") or {}).get("path_length_m")
    if not (isinstance(path_m, (int, float)) and path_m >= float(w["min_path_m"])):
        notes.append((f"moved_lt_{w['min_path_m']}m", f"the robot moved {path_m} m"))
    if not facts.get("error"):
        if facts.get("pictures", 0) <= 0:
            notes.append(("no_pictures", "no pictures found"))
        if facts.get("dark", 0):
            notes.append(("black_pictures", f"{facts.get('dark')} of {facts.get('pictures')} pictures black"))
    if look and look.get("state") == "not_comparable":
        notes.append(("look_not_comparable", f"its first look cannot be compared with a reference: {look.get('why')}"))
    cost, how = run_cost(plan, folder, cell["model"])
    if cost is None:
        notes.append(("cost_unknown", "cost unknown"))
    stop = [c for c, _ in void if c not in THIS_RUN]
    cls = "void" if void else ("rescore" if rescore else "counts")
    stop_kind = ("void" if stop else None) if void else ("rescore" if rescore else ("halt" if halt else None))
    return {"ok": not void and not notes and not rescore, "class": cls, "stop": stop_kind is not None,
            "stop_kind": stop_kind, "void": [t for _, t in void], "void_codes": sorted({c for c, _ in void}),
            "stop_codes": sorted(set(stop)), "rescore": rescore, "halt": halt,
            "notes": [t for _, t in notes], "note_codes": [c for c, _ in notes],
            "reasons": [t for _, t in void] + ([rescore] if rescore else []) + [t for _, t in notes],
            "words": words, "cost_how": how, "scope": scope, "like_key": lk if not void else None, "look": look,
            "session": session}


def stop_of(end: dict):
    """(exit code, why) when a finished try stops its lane at once (the coordinator's final rule), else None."""
    wt = end.get("watch") or {}
    if wt.get("stop_kind") == "void":
        return 9, (f"{end['attempt']} is void for a fault that would hit other runs too ({', '.join(wt['stop_codes'])}):"
                   " a person looks before the lane goes on")
    if wt.get("stop_kind") == "rescore":
        return 10, (f"{end['attempt']}: {wt['rescore']}; it is never run again: score it again from its record once the "
                    "cause is repaired")
    if wt.get("stop_kind") == "halt":
        return 11, f"{end['attempt']}: {wt['halt']}"
    return None


def like_key_diff(a, b, path="") -> list:
    """The paths at which two like keys differ (``pairing._diff``'s rule: what must be identical to pair)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += like_key_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def remote_profile(*, machine=None, **_) -> bool:
    """Whether a lane's machine profile (the file its plan key names) names a simulator site (sim_site, present and
    not null), read as JSON, that key only. False for a lane without a profile or one this machine cannot read (a
    lane's own missing profile has its own gate line)."""
    try:
        return machine is not None and json.loads(Path(machine).read_text()).get("sim_site") is not None
    except (OSError, ValueError, AttributeError):
        return False


def gate_problems(plan: dict, lane: str | None) -> list:
    g, problems = plan["gates"], []
    root = Path(plan["checkout"])
    for name in g.get("approval_files") or []:
        p = Path(plan["state_dir"]) / name if not os.path.isabs(name) else Path(name)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            problems.append(f"approval file {p} is missing")
            continue
        if plan["_sha256"] not in text:
            problems.append(f"approval file {p} does not name this plan's sha256 {plan['_sha256']}")
    if not g.get("approval_files"):
        problems.append("the plan names no approval file")
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=120)
        if head != g.get("commit"):
            problems.append(f"checkout {root} is at {head or '?'}, the plan pins {g.get('commit')}")
        if dirty.returncode != 0 or dirty.stdout.strip():
            problems.append(f"checkout {root} is not clean")
    except (OSError, subprocess.TimeoutExpired) as e:
        problems.append(f"git: {e}")
    for prog, pin in (g.get("programs") or {}).items():
        path = pin.get("path")
        if not path or not os.path.isfile(path):
            problems.append(f"program {prog}: {path} is missing")
            continue
        if pin.get("sha256") and sha256_file(path) != pin["sha256"]:
            problems.append(f"program {prog}: {path} is not the pinned file (sha256)")
        if pin.get("version"):
            try:
                out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
                if pin["version"] not in out.stdout + out.stderr:
                    problems.append(f"program {prog}: version is not {pin['version']}")
            except (OSError, subprocess.TimeoutExpired) as e:
                problems.append(f"program {prog}: {e}")
    for where, gb in (g.get("disk_free_gb") or {}).items():
        try:
            free = shutil.disk_usage(where).free / 1e9
        except OSError as e:
            problems.append(f"disk {where}: {e}")
            continue
        if free < float(gb):
            problems.append(f"disk {where}: {free:.1f} GB free, the plan asks {gb} GB")
    for name, ts in plan["trip_sets"].items():
        if ts.get("order_file"):
            problems += [f"trip set {name}: {p}" for p in order_problems(ts, root)]
    problems += judged_trips_problems(plan, root, lane)
    problems += judged_code_problems(root)
    problems += judged_marker_problems(plan, root)
    problems += journal_problems(plan)
    problems += leak_rule_problems(plan, root)
    analysis = plan.get("analysis") or {}
    for key, what in (("trip_rule", "the trip set's rule"), ("main_tests", "the order of the main tests")):
        if not analysis.get(key):
            problems.append(f"the plan does not carry {what} yet (analysis.{key}, written by the analysis, W8)")
    problems += closure_runs_problems(plan) + old_l2_list_problems(plan)
    if "_pin_problems" not in plan:             # once a process: the pins do not change under a clean checkout
        try:
            sched = make_schedule(plan, data_root(plan)[0])
            plan["_pin_problems"] = pin_problems(plan, sched, data_root(plan)[0])
        except Refused as e:
            plan["_pin_problems"] = [f"schedule: {e}"]
    problems += plan["_pin_problems"]
    if plan["watch"].get("looks") is not None:  # once a process, as the pins: the reference looks (fw-68)
        if "_look_problems" not in plan:
            try:
                plan["_look_problems"] = look_problems(plan, make_schedule(plan, data_root(plan)[0]))
            except Refused as e:
                plan["_look_problems"] = [f"schedule: {e}"]
        problems += plan["_look_problems"]
    if "static_leak_scan" in g:                 # once a process, as the pins
        if "_static_problems" not in plan:
            try:
                plan["_static_problems"] = static_scan_problems(plan, make_schedule(plan, data_root(plan)[0]))
            except Refused as e:
                plan["_static_problems"] = [f"schedule: {e}"]
        problems += plan["_static_problems"]
    rows = price_table_rows(plan)
    for m in plan["models"]:
        if rows is None:
            problems.append(f"price table {plan['money']['price_table']}: not readable in the checkout")
            break
        if rates_of(plan, m["model"]) is None:
            problems.append(f"price table: no pinned price for {m['model']}")
    for name, spec in plan["lanes"].items():    # lease.py: a labelled oracle row runs on its lane's own machine
        remote = remote_profile(**spec)
        for a in arms_on(plan) if remote else []:
            if a["setting"].startswith("oracle-") and a.get("site", "any") in ["any"] + (spec.get("serves") or []):
                problems.append(f"lane {name} runs arm {a['id']}'s cells (setting {a['setting']}), but its machine "
                                "profile names a simulator site (sim_site): a labelled oracle row runs on this machine "
                                "only (its relay serves the method here); tie the arm to a lane without one (its site)")
    if lane is not None:
        spec = plan["lanes"].get(lane)
        if spec is None:
            problems.append(f"no lane {lane} in the plan")
        else:
            if spec.get("machine") and not os.path.isfile(spec["machine"]):
                problems.append(f"lane {lane}: machine profile {spec['machine']} is missing")
            problems += tmpdir_problems(plan, lane, root)
    return problems


PICTURES = HERE / "clean_round_pictures.py"     # the look check (fw-68): its plan check, standard library only


def pictures_module():
    spec = importlib.util.spec_from_file_location("_clean_round_pictures", PICTURES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def look_problems(plan: dict, sched: dict) -> list:
    """The plan check of the look check (fw-68, ``watch.looks``, scripts/clean_round_pictures.py ``block_problems``):
    its folder outside the checkout and outside this driver's repository, its limits, every reference pinned by sha256
    and there with those bytes, one set of cameras and one picture size, each reference's scene the plan's pin
    (``scene_pins``), and a reference for every planned cell's trip and world. Nothing without the block: the check is
    off."""
    block = plan["watch"].get("looks")
    if block is None:
        return []
    try:
        mod = pictures_module()
    except (OSError, SyntaxError) as e:
        return [f"the look check {PICTURES} cannot be read: {e}"]
    return mod.block_problems(block, {mod.cell_key(c) for c in cells_of(sched)},
                              checkouts=(plan["checkout"], str(HERE.parent)), scene_pins=plan["watch"].get("scene_pins"))


LEAK_SCAN_FILE = "framework/runner/src/mapnav_runner/leak_scan.py"
COORD_RULE_LINE = re.compile(r"^COORD_RULE\s*=\s*(\d+)", re.M)


def leak_rule_problems(plan: dict, root) -> list:
    """The checkout's leak scan must use the coordinate rule the plan asks (``watch.coordinate_rule``; rule 2, cr/score:
    two numbers written as one point), read from its ``COORD_RULE``."""
    want = plan["watch"].get("coordinate_rule")
    if want is None:
        return []
    try:
        found = COORD_RULE_LINE.search((Path(root) / LEAK_SCAN_FILE).read_text(encoding="utf-8"))
    except OSError:
        found = None
    got = int(found.group(1)) if found else None
    return [] if got == int(want) else [f"the checkout's leak scan uses coordinate rule {got}, the plan asks rule "
                                        f"{want} ({LEAK_SCAN_FILE} COORD_RULE)"]


def old_l2_list_problems(plan: dict) -> list:
    """``analysis.rule1_l2_told_not_used`` was the list of the trip rule before 18 Dec 2026 (the trips whose told
    cell on L2 was run and left out of the numbers). The rule now leaves no cell out (docs/CLEAN_ROUND_TRIP_SET.md:
    on a sketch a failing rule is a property of the row), so a plan that still carries the key is refused, empty
    list or not: nobody would read it."""
    if "rule1_l2_told_not_used" in (plan.get("analysis") or {}):
        return ["analysis.rule1_l2_told_not_used is a key of the trip rule before 18 Dec 2026: take it out of the "
                "plan (no cell is left out of a number now, docs/CLEAN_ROUND_TRIP_SET.md)"]
    return []


def closure_runs_problems(plan: dict) -> list:
    """``analysis.closure_runs_per_cell`` (W8, 18 Dec 2026, cr/score 771bb036): the runs of each blocked-way cell as the
    analysis's tables read them (run indexes 0 to n-1; without the key they read one run and refuse every later line):
    a count of 1 or more, equal to the repeats of every closure arm switched on (no key: 1)."""
    n = (plan.get("analysis") or {}).get("closure_runs_per_cell")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        return [f"analysis.closure_runs_per_cell is {n!r}, not a count of 1 or more (W8)"]
    sets = {g["name"]: plan["trip_sets"][g["trips"]] for g in plan["groups"]}
    off = [f"{a['id']} ({a['repeats']})" for a in arms_on(plan)
           if "closures" in sets[a["group"]] and int(a["repeats"]) != (n or 1)]
    return [f"analysis.closure_runs_per_cell is {'absent (one run)' if n is None else n}, the repeats of closure arms "
            f"{', '.join(off)} are not: W8's tables would refuse their runs"] if off else []


def static_key(cell: dict) -> str:
    """What fixes the static texts a cell sends (its map text, briefing and tool descriptions) and the truth points
    they are scanned against: its episode, setting and options (both models send the same)."""
    return f"{cell['episode']}|{cell['setting']}|{json.dumps(cell['options'], sort_keys=True)}"


def static_sources(cell: dict) -> set:
    """The pinned sources a cell's static texts are made from (the scan of kind "sources"): its level text, by the
    reading it is pinned to (none when the map is withheld), its trip's request sentence, its setting's request form
    with the briefing and tool descriptions its options choose, and with K its start text (trip and level)."""
    out = {f"request|{cell['trip']}", f"form|{cell['setting']}|{json.dumps(cell['options'], sort_keys=True)}"}
    if cell.get("reading") != "none":
        out.add(f"level|{cell['area']}|{cell['level']}|{cell.get('parse_sha256')}")
    if cell["setting"] == "K":
        out.add(f"kstart|{cell['trip']}|{cell['level']}")
    return out


STATIC_SCAN_KINDS = {"rendered": "cells", "sources": "sources"}     # the scan's kind: the list that must be whole


def static_scan_problems(plan: dict, sched: dict) -> list:
    """The free check before the round (the coordinator, 18 Dec 2026; W8 scans): every static text a cell will send,
    scanned against its trip's true points under the plan's coordinate rule, with no hit. ``gates.static_leak_scan``
    {kind, file, sha256} names the scan's result: {"kind", "coordinate_rule", "commit" (the checkout whose texts were
    scanned), "hits" (a count), and the list its kind makes whole}; null: not done yet. Exactly one of two kinds, the
    plan's, so that no partial scan passes (the coordinator, 18 Dec 2026): "rendered", every cell's sent texts made
    without a run (W4's texts.py), "cells" holding the ``static_key`` of every cell; or "sources", the pinned sources
    they are made from, "sources" holding every ``static_sources`` key of every cell (the rendered prompts are then
    scanned run by run, by the watcher's leak scan)."""
    pin = plan["gates"].get("static_leak_scan")
    if not pin:
        return ["the static texts' leak scan is not done yet (gates.static_leak_scan)"]
    if not isinstance(pin, dict) or pin.get("kind") not in STATIC_SCAN_KINDS or not pin.get("sha256"):
        return [f"static leak scan: gates.static_leak_scan must be {{kind, file, sha256}}, kind one of "
                f"{sorted(STATIC_SCAN_KINDS)}"]
    try:
        path = plan_path(pin["file"], Path(plan["_path"]).parent)
        if sha256_file(path) != pin["sha256"]:
            return [f"static leak scan {path}: not the pinned file (sha256)"]
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, Refused) as e:
        return [f"static leak scan: {e}"]
    if not isinstance(doc, dict) or doc.get("kind") != pin["kind"]:
        return [f"static leak scan: a scan of kind {(doc or {}).get('kind') if isinstance(doc, dict) else None}, the "
                f"plan names kind {pin['kind']}"]
    out = []
    if doc.get("coordinate_rule") != plan["watch"].get("coordinate_rule"):
        out.append(f"static leak scan: coordinate rule {doc.get('coordinate_rule')}, the plan asks "
                   f"{plan['watch'].get('coordinate_rule')}")
    if doc.get("commit") != plan["gates"].get("commit"):
        out.append(f"static leak scan: the texts of commit {doc.get('commit')}, the plan pins {plan['gates'].get('commit')}")
    if doc.get("hits") != 0 or isinstance(doc.get("hits"), bool):
        out.append(f"static leak scan: {doc.get('hits')} hits (the gate needs 0)")
    field = STATIC_SCAN_KINDS[pin["kind"]]
    want = ({static_key(c) for c in cells_of(sched)} if pin["kind"] == "rendered"
            else {k for c in cells_of(sched) for k in static_sources(c)})
    got = doc.get(field)
    missing = sorted(want - set(got if isinstance(got, list) else []))
    if missing:
        out.append(f"static leak scan: {len(missing)} {'cells' if field == 'cells' else 'sources'} not scanned, "
                   f"e.g. {missing[0]}")
    return out


def pin_problems(plan: dict, sched: dict, root=None) -> list:
    """What the watcher could only find void, said before any run: a cell whose map the area manifest does not pin, or
    whose reading (pinned: the model's parse; drawn: the drawn reader's text, ``drawn_parses``) it does not pin; by
    what is missing, with the area levels and their cells. Then the plan's own pins (``gates.map_texts``: {area:
    {level: topology_sha256}}, each a text its owner named): every drawn cell of a pinned area must read exactly that
    text; and a drawn cell whose text is one of the area's model-made readings (``parses``: an old Claude reading) is
    refused."""
    root = root or data_root(plan)[0]
    out, wrong, made = [], {}, {}
    pinned = {a: v for a, v in ((plan["gates"].get("map_texts") or {}).items()) if isinstance(v, dict)}
    model_made = {}
    for c in cells_of(sched):
        if c.get("reading") != "drawn":
            continue
        if c["area"] not in model_made:
            man = read_manifest(root, plan, c["area"]) or {}
            model_made[c["area"]] = {(v or {}).get("topology_sha256"): lv for lv, v in (man.get("parses") or {}).items()
                                     if isinstance(v, dict)}
        if c.get("parse_sha256") and c["parse_sha256"] in model_made[c["area"]]:
            made[(c["area"], c["level"])] = model_made[c["area"]][c["parse_sha256"]]
        if c["area"] in pinned:
            want = pinned[c["area"]].get(c["level"])
            if want is None or want != c.get("parse_sha256"):
                wrong[(c["area"], c["level"])] = "not given yet" if want is None else f"{want[:12]} pinned, the manifest {str(c.get('parse_sha256'))[:12]}"
    out += [f"the drawn map text of {a} {lv} is the model-made reading parses.{p}: refused" for (a, lv), p in sorted(made.items())]
    out += [f"gates.map_texts {a} {lv}: {why}" for (a, lv), why in sorted(wrong.items())]
    missing = {}
    for c in cells_of(sched):
        what = ([] if c.get("map_sha256") else ["map"]) + (
            [f"{c['reading']} map text"] if c.get("reading", "pinned") in ("pinned", "drawn") and not c.get("parse_sha256")
            else [])
        for w in what:
            missing[(w, c["area"], c["level"])] = missing.get((w, c["area"], c["level"]), 0) + 1
    by_what = {}
    for (w, area, level), n in sorted(missing.items()):
        by_what.setdefault(w, []).append(f"{area} {level} ({n} cells)")
    return out + [f"the area manifests pin no {w} for {len(v)} area levels: {', '.join(v)}" for w, v in by_what.items()]


def journal_problems(plan: dict) -> list:
    """The round's money is one count: a journal beside this state folder (an earlier plan's, the check trips') that
    the plan does not name in ``money.previous_journals`` would be forgotten; a named one must be readable."""
    state = Path(plan["state_dir"])
    named = {os.path.realpath(p) for p in plan["money"].get("previous_journals") or []}
    out = []
    if state.parent.is_dir():
        for j in sorted(state.parent.glob("*/journal.jsonl")):
            if os.path.realpath(j.parent) != os.path.realpath(state) and os.path.realpath(j) not in named:
                out.append(f"journal {j} is not named in money.previous_journals: its money would not count")
    for p in plan["money"].get("previous_journals") or []:
        try:
            read_rows(p)
            if not Path(p).exists():
                out.append(f"money.previous_journals: {p} is not there")
        except Refused as e:
            out.append(str(e))
    return out


TRIP_SET = "framework/runner/src/mapnav_runner/trip_set.py"    # the trip set's rule and checks, standard library only
WALKS_MARKER = "walks_marker_sha256"            # gates: the marker of the official walks the judgment read (H6)
HEX64 = re.compile(r"[0-9a-f]{64}")


def profile_store(profile) -> str:
    """The sealed areas folder a machine profile names (``sealed_area_store``), read as the runner reads it
    (``mapnav_runner.machine``: each ``$VAR`` or ``${VAR}`` replaced, ``~`` expanded, a relative path taken from the
    profile's own folder, its links followed). Refused: a profile that cannot be read, names none, or names a
    variable that is not set."""
    try:
        data = json.loads(Path(profile).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused(f"machine profile {profile} cannot be read: {e}")
    value = data.get("sealed_area_store") if isinstance(data, dict) else None
    if not value:
        raise Refused(f"machine profile {profile} names no sealed_area_store")

    def variable(match) -> str:
        name = match.group(1) or match.group(2)
        if not os.environ.get(name):
            raise Refused(f"machine profile {profile}: its sealed_area_store names ${name}, which is not set")
        return os.environ[name]
    path = Path(os.path.expanduser(PROFILE_VARIABLE.sub(variable, str(value))))
    return str(path if path.is_absolute() else Path(os.path.realpath(profile)).parent / path)


def judged_rows_problems(plan: dict, root, lane, mod) -> list:
    """The rows the lanes' runs read against the checkout's judgment (``trip_set.rows_problems``): each lane's machine
    profile names the sealed areas folder its runs read (the driver hands the profile to every run), and the six
    areas' rows there must be the rows the judgment judged, each row with the judgment's rule results. ``lane``: that
    lane alone (its own start), None: every lane whose profile is on this machine. Without this, rows drawn and
    pinned again after the final judgment ran unless the whole suite happened to be run with the store (the second
    reviewer's note 94). A lane without a profile is refused: its runs would read a store nobody named."""
    try:
        doc = json.loads((Path(root) / mod.JUDGMENT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []                                           # no judgment to hold them to: the trips' check says so
    if mod.judgment_problems(doc):
        return []                                           # likewise
    out = []
    lanes = plan.get("lanes") or {}
    for name in ([lane] if lane is not None else sorted(lanes)):
        spec = lanes.get(name)
        if spec is None:
            continue                                        # the gate says so
        profile = spec.get("machine")
        if not profile:
            out.append(f"lane {name}: it names no machine profile, so the rows its runs read cannot be held to the "
                       "judgment")
            continue
        if not os.path.isfile(profile):
            continue                                        # the gate says so at the lane's own start
        try:
            store = profile_store(profile)
        except Refused as e:
            out.append(f"lane {name}: {e}")
            continue
        out += [f"lane {name}: the rows in {store}: {q}" for q in mod.rows_problems(doc, store)]
    return out


def judged_trips_problems(plan: dict, root, lane: str | None = None) -> list:
    """The trips of the study's areas against the checkout's pinned judgment (docs/CLEAN_ROUND_TRIP_SET.md), by the
    checkout's own module (``trip_set.stale_plan_problems``, loaded by its path: standard library only). A trip set
    that runs a trip of one of the judged areas (``trip_set.AREAS``) must list its trips (``trips``); the list must
    be the set the judgment derives; the judgment must be final (no trip that passes the rules lacks its free walk);
    the manifests must carry the judgment's marks and no other; the rows each lane reads must be the rows judged
    (``judged_rows_problems``). Without this the gate held a list only to its order file, and a list made from a
    judgment with open walks passed (the second reviewer's note 92).

    Which area a trip is of is read from the episode it runs, the set's form filled as the schedule fills it, and
    from the area's name with and without the ``ml`` of a MapLadder area: a form that writes the ``ml`` itself, or
    an area named with it, runs the same rows (note 94). A closure record's trips are held by the record's own pins,
    and the judgment judges none: a closure set on a judged area is refused. A checkout without the module can hold
    no judged area: a set that lists trips is refused there, a set of other areas (a test's own) is not judged."""
    path = Path(root) / TRIP_SET
    if not path.is_file():
        return [f"trip set {name}: the checkout holds no {TRIP_SET}, so its listed trips cannot be held to the judgment"
                for name, ts in plan["trip_sets"].items() if "closures" not in ts and "trips" in ts]
    spec = importlib.util.spec_from_file_location("_clean_round_trip_set", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    judged = {f"ml{a}".lower(): a for a in mod.AREAS}

    def trip_of(ts: dict, area, slot) -> tuple:
        """(the judged area of this trip or None, the trip's id as the judgment writes it)."""
        try:
            episode = str(ts.get("episode") or "").format(area=area, level="L0", slot=slot)
        except (KeyError, IndexError, ValueError):
            episode = ""
        token, number = EPISODE_AREA.match(episode), EPISODE_SLOT.search(episode)
        names = {str(area).lower(), f"ml{area}".lower()} | ({token.group(1).lower()} if token else set())
        found = next((a for key, a in judged.items() if key in names), None)
        return found, f"{found or area}-{number.group(1) if number else slot}"

    out, held = [], False
    for name, ts in plan["trip_sets"].items():
        if "closures" in ts:
            found = trip_of(ts, ts["closures"], "0000")[0]
            if found:
                out.append(f"trip set {name}: a closure record's trips on the judged area {found}: the judgment "
                           "judges no closure trip, so none runs there")
            continue
        ids = [m.groups() for m in map(TRIP_ID.match, map(str, ts.get("trips") or [])) if m]
        ids += [(area, slot) for area, slots in (ts.get("areas") or {}).items() for slot in slots]
        trips = [trip_of(ts, area, slot) for area, slot in ids]
        named = sorted({a for a, _ in trips if a})
        if not named:
            continue
        held = True
        if "trips" not in ts:
            out.append(f"trip set {name}: it names judged areas ({', '.join(named)}) without listing its trips: only "
                       "the set the judgment derives runs there")
            continue
        out += [f"trip set {name}: {q}" for q in mod.stale_plan_problems(root, [t for _, t in trips])]
    return out + (judged_rows_problems(plan, root, lane, mod) if held else [])


def judged_code_problems(root) -> list:
    """The checkout's code against its pinned judgment (``trip_set.code_problems``, by the checkout's own module): no
    file that may decide a walk may differ between the checkout's commit and the commit the judgment's tables were
    made on, or a commit one of its free walks ran on. A checkout without the module or without a judgment that the
    module takes has nothing to hold here, and the trips' check says so where a judged trip is listed
    (``judged_trips_problems``). Until 19 Dec 2026 nothing held this: a file of the method, the scorer or the told
    position changed after the final judgment would have started a paid run on trips other code had judged."""
    path = Path(root) / TRIP_SET
    if not path.is_file():
        return []
    spec = importlib.util.spec_from_file_location("_clean_round_trip_set_code", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        doc = json.loads((Path(root) / mod.JUDGMENT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if mod.judgment_problems(doc):
        return []
    if not hasattr(mod, "code_problems"):
        return [f"the checkout's {TRIP_SET} cannot hold its code to the judgment (it is older than 19 Dec 2026)"]
    return [f"the judgment's code: {q}" for q in mod.code_problems(doc, root)]


def judged_marker_problems(plan: dict, root) -> list:
    """The walks the checkout's pinned judgment read, against the plan's pin of them (``gates.walks_marker_sha256``).
    The first walks command writes a marker beside the tables; the judging run's import record names that marker by
    sha256 (``walks.records.marker_sha256``), and the judgment names its import record by sha256. So a judgment made
    from the walks of another pass (other tables, another experiments folder), or an import record that is not the
    judgment's own, refuses the start. A checkout without the module or without a judgment that the module takes has
    nothing to hold here, and the trips' check says so where a judged trip is listed; with one, the plan must pin
    the marker. Until 19 Dec 2026 nothing held this: the judging program holds the walks to the marker beside the
    tables it is given, whichever pass's those are, and the pin was a line in the lead's notes."""
    path = Path(root) / TRIP_SET
    if not path.is_file():
        return []
    spec = importlib.util.spec_from_file_location("_clean_round_trip_set_marker", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        doc = json.loads((Path(root) / mod.JUDGMENT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if mod.judgment_problems(doc):
        return []
    pin = plan["gates"].get(WALKS_MARKER)
    if not (isinstance(pin, str) and HEX64.fullmatch(pin)):
        return [f"the plan does not pin the walks its checkout's judgment read (gates.{WALKS_MARKER}: the sha256 of "
                "the marker the first walks command wrote)"]
    where = Path(mod.JUDGMENT).with_name(Path(mod.JUDGMENT).stem + "_import_log.json")
    try:
        data = (Path(root) / where).read_bytes()
    except OSError:
        return [f"the checkout holds no import record beside its judgment ({where}): the judgment's walks cannot be "
                "held to the marker the plan pins"]
    got = hashlib.sha256(data).hexdigest()
    if got != doc["import_log"]:
        return [f"the import record beside the judgment ({where}, sha256 {got[:12]}) is not the one the judgment "
                f"names ({doc['import_log'][:12]})"]
    try:
        named = _at(json.loads(data.decode("utf-8")), "walks", "records", "marker_sha256")
    except ValueError:
        named = None
    if not isinstance(named, str):
        return ["the judgment's import record names no walks marker (a judgment of the rules alone judges no walk)"]
    if named != pin:
        return [f"the judgment was made from the walks of the marker {named[:12]}, and the plan pins {pin[:12]} "
                f"(gates.{WALKS_MARKER})"]
    return []


def order_problems(ts: dict, root) -> list:
    """A listed trip set's order against the file it was taken from (``order_file``: {file, column, by}, read in the
    checkout): the same trips in the same order, or what differs."""
    spec = ts["order_file"]
    path = Path(root) / spec["file"]
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        order = [r[spec.get("column", "trip")] for r in sorted(rows, key=lambda r: float(r[spec.get("by", "block")]))]
    except (OSError, KeyError, ValueError) as e:
        return [f"its order file {path} cannot be read ({e})"]
    if order != list(ts.get("trips") or []):
        first = next((i for i, (a, b) in enumerate(zip(order, ts.get("trips") or [])) if a != b), min(len(order),
                                                                                                    len(ts.get("trips") or [])))
        return [f"its trips are not in the order of {spec['file']} (first difference at position {first + 1})"]
    return []


# the folder under TMPDIR that mip_nav's trips work in (its trip.py), the rest of the path a Claude run is told
WORK_ROOT_FILE = "harnesses/ours/mip_nav/src/mip_nav/trip.py"
WORK_ROOT_LINE = re.compile(r'^WORK_ROOT = Path\(tempfile\.gettempdir\(\)\) / "([^"/]+)"', re.M)


def tmpdir_problems(plan: dict, lane: str, root=None) -> list:
    """A lane's TMPDIR (its ``env``): a Claude run is told its working folder, ``<TMPDIR>/<mip_nav's WORK_ROOT
    name>/...``, so neither part may name anything of the study, the method or a person (W4's F5: round 1's said
    "mapnav" twice and a name): TMPDIR absolute, every part of it and the checkout's work folder name free of the
    plan's ``tmpdir_must_not_name`` words and the account's name, and a folder this account can write."""
    words = [w.lower() for w in plan["gates"].get("tmpdir_must_not_name") or []]
    if not words:
        return []
    tmp = str(((plan["lanes"][lane].get("env") or {}).get("TMPDIR")) or "")
    if not tmp:
        return [f"lane {lane}: no TMPDIR in its env (a Claude run is told a working folder under it)"]
    try:
        import getpass
        words.append(getpass.getuser().lower())
    except (OSError, KeyError):
        pass
    problems = []
    if root is not None:
        try:
            found = WORK_ROOT_LINE.search((Path(root) / WORK_ROOT_FILE).read_text())
        except OSError:
            found = None
        named = sorted({w for w in words if found and w in found.group(1).lower()})
        if found is None or named:
            problems.append(f"mip_nav's work folder under TMPDIR ({found.group(1) if found else 'not found'} in "
                            f"{WORK_ROOT_FILE}) is not neutral (it names {named})")
    named = sorted({w for w in words if w and any(w in part.lower() for part in Path(tmp).parts[1:])})
    if not os.path.isabs(tmp) or named:
        return problems + [f"lane {lane}: TMPDIR {tmp} is not a neutral absolute folder (it names {named})"]
    if not (os.path.isdir(tmp) and os.access(tmp, os.W_OK | os.X_OK)):
        return problems + [f"lane {lane}: TMPDIR {tmp} is not a folder this account can write (mkdir -p {tmp})"]
    return problems


# ----- picking the next cell --------------------------------------------------------------------------------------
CLASS_D = ("PROVIDER_FAILED", "SIMULATOR_FAILED")      # with an interrupted run: one re-run, never a second (RUNS.md 4)


def cell_state(cell: dict, state: State, plan: dict) -> tuple:
    return fate(state.by_cell.get(cell["id"], []), plan, state.causes)


def fate(tries: list, plan: dict, causes: dict) -> tuple:
    """(state, rerun_of) of a cell from its tries, the one rule ``cell_state``, ``finish_try`` and ``recover`` use:
    'running'; 'done' (a result or the method's own failure); 'lost': more failed tries than the rule allows
    (``technical_max`` more), a failed try after a class D failure (its one re-run, RUNS.md 4, failed, whatever its
    class), a failed re-run of a scored provider failure, or the coordinator's line that a parked cell is not run
    again; 'parked' (its last failure class D: until the coordinator's line and rerun-parked); 'waiting' (the wait
    after a failed or busy try); or 'todo'. rerun_of: the folder a next try re-runs."""
    if any(e is None for _, e in tries):
        return "running", None
    ends = [e for _, e in tries]
    if any(e["kind"] in ("result", "method") for e in ends):
        return "done", None
    failed = sorted((e for e in ends if e["kind"] in ("technical", "interrupted", "void")), key=lambda e: e["t"])
    if len(failed) > int(plan["retry"]["technical_max"]):
        return "lost", None
    first_d = next((i for i, e in enumerate(failed) if is_class_d(e)), None)
    if first_d is not None and first_d < len(failed) - 1:
        return "lost", None                     # its class D failure had its one re-run, and that failed too
    rerun_of = None
    if failed and failed[-1].get("status") == "PROVIDER_FAILED" and failed[-1].get("scored"):
        if failed[-1].get("rerun_of"):
            return "lost", None
        rerun_of = failed[-1]["folder"]
    if failed and is_class_d(failed[-1]):        # parked until the coordinator's line and ``rerun-parked``
        lines = causes.get(failed[-1]["attempt"]) or []
        if lines and lines[-1].get("rerun") is False:
            return "lost", None                 # he decided it is not run again
        return "parked", rerun_of
    if ends and max(float(e.get("not_before", 0)) for e in ends) > time.time():
        return "waiting", rerun_of
    return "todo", rerun_of


def parked_by_rule(plan: dict, state: State, start: dict, end: dict) -> bool:
    """Whether a try's class D end parks its cell, by ``fate`` with this end in (so the end row and the state agree)."""
    tries = [(x, e) for x, e in state.by_cell.get(start["cell"], []) if x["attempt"] != start["attempt"]]
    return fate(tries + [(start, {"t": now(), "attempt": start["attempt"], **end})], plan, state.causes)[0] == "parked"


def lane_local_time(plan: dict, lane: str) -> dt.datetime:
    """The lane's local time, as its runs' programs see it: the lane's ``TZ`` (its env) if it sets one, read as the C
    library reads it (``date``), else this process's local time."""
    tz = ((plan["lanes"].get(lane) or {}).get("env") or {}).get("TZ")
    if tz:
        try:
            out = subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S"], env={"TZ": str(tz), "PATH": os.environ.get("PATH", "")},
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            return dt.datetime.fromisoformat(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return dt.datetime.now()


def quiet_now(plan: dict, local: dt.datetime) -> bool:
    """In the last ``quiet_time.before_midnight_min`` minutes of the lane's local day no run of the ``quiet_time.backends``
    starts: the Claude program writes a line of its own ("The date has changed ...") into a run that crosses local
    midnight, which makes the run's client text unpinned (7 of round 1's 710); the plan's 100 minutes is a run's wall
    limit, the cap's 90 and the runner's margin of 10."""
    minutes = float((plan.get("quiet_time") or {}).get("before_midnight_min", 0))
    left = 24 * 60 - (local.hour * 60 + local.minute + local.second / 60)
    return minutes > 0 and left <= minutes


WAIT = "wait"                                   # closed_reason: not now, maybe later (running tries hold money)


def closed_reason(plan: dict, cell: dict, started_groups: set, started_blocks: set, left_usd, local,
                  left_spent_usd=None) -> str | None:
    """Why a cell will not start in this round any more (None: it may): its group's money condition failed when the group
    was reached (``start_if_left_usd``: the group starts only with that much left), or a model of the plan is no longer
    available (``available_until``), so no new block starts (a block stays complete). ``WAIT`` when only the running
    tries' reservations make the money short (the limit less what is spent leaves enough): the group is not closed;
    the lane waits for them to settle."""
    group = next(g for g in plan["groups"] if g["name"] == cell["group"])
    need = group.get("start_if_left_usd")
    if need is not None and cell["group"] not in started_groups and left_usd is not None and left_usd < float(need):
        if left_spent_usd is not None and left_spent_usd >= float(need):
            return WAIT
        return f"group {cell['group']} not started: ${left_usd:.2f} left, it starts only with ${float(need):.2f}"
    if cell["block"] not in started_blocks:
        for m in plan["models"]:
            if m.get("available_until") and local.date() >= dt.date.fromisoformat(m["available_until"]):
                return f"model {m['key']} is available until {m['available_until']}: no new block starts"
    return None


def next_cell(plan: dict, sched: dict, state: State, lane: str, local=None, closed=None, blocked=None, waits=None):
    """(cell, rerun_of, try number) of the first cell this lane may run, earliest block first, or (None, None, 0).
    In the quiet time before the lane's local midnight a Claude cell is passed over for the next other cell of the same
    block, never one of a later block (the lane waits instead). ``closed``: a dict the closed cells seen go to, with why."""
    if plan.get("passes"):
        return next_cell_passes(plan, sched, state, lane, local, closed, blocked, waits)
    by_id = cell_by_id(sched)
    local = local or lane_local_time(plan, lane)
    started = [by_id[c] for c in started_cells(state) if c in by_id]    # a busy or refused try started no run
    started_groups, started_blocks = {c["group"] for c in started}, {c["block"] for c in started}
    count = Count(plan, None, state, local)
    left, left_spent = count.limit - count.committed, count.limit - count.spent
    # two runs of the same episode and repeat never run at once, whatever their setting or model (``run_key``): their
    # folders would share a name's start, or the name (the open and closed worlds of a trip, two arms that differ by
    # an option only, the two models' runs of one trip)
    running = {run_key(by_id[s["cell"]]) for s in state.open_tries() if s["cell"] in by_id}
    ended = {m["key"]: m["available_until"] for m in plan["models"]
             if m.get("available_until") and local.date() >= dt.date.fromisoformat(m["available_until"])}
    broken = {}                                 # started blocks with a cell of an ended model that will never count
    for c in cells_of(sched) if ended else []:
        if c["model_key"] in ended and c["block"] in started_blocks and c["block"] not in broken:
            if cell_state(c, state, plan)[0] in TO_RUN:     # cut by the date; a lost cell is finished
                broken[c["block"]] = c["model_key"]
    held = None
    for cell in cells_of(sched):
        if held is not None and cell["block"] != held:
            break
        if not lane_serves(plan, lane, cell):   # its site (a plan without passes has no not_areas: load_plan)
            continue
        if cell["model_key"] in ended:
            why = f"model {cell['model_key']} is available until {ended[cell['model_key']]}: its cells no longer start"
        elif cell["block"] in broken:
            why = (f"block {cell['block']} lost {broken[cell['block']]}'s cells at its last day: its other cells no "
                   "longer start (the block is cut)")
        else:
            why = closed_reason(plan, cell, started_groups, started_blocks, left, local, left_spent)
        if why == WAIT:                         # never a later group meanwhile: the order of the groups holds
            break
        if why:
            if closed is not None:
                closed[cell["id"]] = why
            continue
        if run_key(cell) in running:
            continue
        st, rerun_of = cell_state(cell, state, plan)
        if st != "todo":
            continue
        kind, why = cell_door(plan, sched, state, lane, cell, local, count=count)
        if kind == "money":                     # every run reserves alike: no later cell fits either
            if blocked is not None:
                blocked[cell["id"]] = why
            break
        if kind == "quiet":
            if waits is not None:
                waits[cell["id"]] = ("quiet", why)
            held = cell["block"]
            continue
        if kind is not None:
            continue
        return cell, rerun_of, len(state.by_cell.get(cell["id"], [])) + 1
    return None, None, 0


def next_cell_passes(plan: dict, sched: dict, state: State, lane: str, local=None, closed=None, blocked=None,
                     waits=None):
    """next_cell under ``passes`` (the coordinator's design of 18 Dec 2026, with the stage-2 review's five points):
    the first pass (the model whose access ends) over every group, then the next pass over the same groups, a block
    being one model's half of a trip. The money is the one count (``Count``):
    - a first-pass block starts (its first run) only if the money left after everything owed covers both its halves
      at the high guess and the margin (a group with ``start_if_left_usd``: its first block also only with that much
      left after everything owed); else it waits while money spent alone leaves enough (G6), holding every later
      block's start (the order holds), but never the owed cells; it is closed when money spent alone leaves too little,
      or at the first model's last day;
    - a later-pass block runs once its twin (the first-pass half of the same trip) has finished (every cell done or
      lost: a lost cell does not hold it back); in a group of ``halves_alone`` (main) also when its twin was cut by
      the first model's last day, after the group's paired blocks; never when its twin was cut for the money: then
      the pair is cut, in every group (the coordinator's decision of 18 Dec 2026); elsewhere a pair whose twin was cut
      is cut; a twin with a parked cell waits for the coordinator's line while it can still run, not once it is cut
      (from the last day its later half runs alone in main, and the pair is cut elsewhere);
    - every start goes through the door's checks (``cell_door``): an open try of the same run, the quiet time, the
      money;
    - a lane never starts a cell it does not run (``lane_serves``: its arm's site, the lane's ``not_areas``); a
      first-pass block that is not started yet, whose start fits the money and of which the lane runs no cell to do
      holds every later block's start on this lane, as a block that waits for the money does, until a lane that runs
      it has started it: blocks start in the schedule's order whatever the lanes (when the money ends, a later block
      is never in while an earlier one is out). A block of which the lane runs some cells to do is started by one of
      them. A block whose start does not fit is held or closed as for any lane, so every lane sees one money state. A
      cell the lane does not run, of a started block or of a later pass, is never offered (no hold).
    ``blocked``: the cells the money holds now; ``waits``: {cell: (why, text)} for the cells that wait for the quiet
    time to end ("quiet"), for a parked first half ("parked"), for a lane that runs their block ("lane") or, a later
    half's cell this lane runs, for its first half to finish ("twin": ``twin_stop`` asks who can finish it)."""
    local = local or lane_local_time(plan, lane)
    count = Count(plan, sched, state, local)
    passes, alone = plan["passes"], set(plan.get("halves_alone") or [])
    first, blocks = passes[0], sched["blocks"]
    closed = {} if closed is None else closed
    blocked = {} if blocked is None else blocked
    waits = {} if waits is None else waits
    group_started = {blocks[i]["group"] for i in count.started}
    order = [b for b in blocks if b["pass"] == first]
    for g in plan["groups"]:                    # the later pass: per group, the paired blocks first
        later = [b for b in blocks if b["pass"] != first and b["group"] == g["name"]]
        order += [b for b in later if all(t in count.finished for t in b["twins"])]
        order += [b for b in later if not all(t in count.finished for t in b["twins"])]
    hold, held = False, None
    for b in order:
        if held is not None:
            break
        for cell in b["cells"]:
            st = count.st[cell["id"]]
            if b["pass"] == first:
                if b["index"] in count.cut and st in TO_RUN:
                    closed[cell["id"]] = (f"model {first} is available until its last day: its cells no longer start"
                                          if count.ended else f"block {b['index']} not started: money spent leaves "
                                                              "too little for its two halves")
                    continue
                if st != "todo":
                    continue
                if b["index"] not in count.started:
                    if hold:
                        continue
                    why = count.check(cell, first_of_group=b["group"] not in group_started)
                    if why:
                        if why[0] == "wait":    # G6: it waits, and every later block's start waits behind it
                            hold = True
                            blocked[cell["id"]] = f"block {b['index']} waits: {why[1]}"
                        else:
                            closed[cell["id"]] = f"block {b['index']} not started: {why[1]}"
                        break
                    if not lane_serves(plan, lane, cell):
                        if any(count.st[c["id"]] == "todo" and lane_serves(plan, lane, c) for c in b["cells"]):
                            continue            # a cell of this block that this lane runs starts it
                        hold = True             # another lane starts it, and every later block's start waits behind it
                        waits[cell["id"]] = ("lane", f"block {b['index']} (area {cell['area']}, site {cell['site']}) "
                                                     f"is not started and lane {lane} runs none of its cells: no later "
                                                     "block starts on this lane before a lane that runs them has "
                                                     "started it")
                        break
            else:
                twins = b["twins"]
                if not all(t in count.finished for t in twins):
                    cut = [t for t in twins if t in count.cut]
                    if not cut:                 # its first half can still run (P1: a parked cell only until then)
                        if any(count.st[c["id"]] == "parked" for t in twins for c in blocks[t]["cells"]):
                            waits[cell["id"]] = ("parked", f"its {first} half has a parked cell: it waits for "
                                                           "rerun-parked")
                        elif st == "todo" and lane_serves(plan, lane, cell):
                            waits[cell["id"]] = ("twin", f"its {first} half is not finished")
                        continue                # its first half still runs: the pair first
                    money = any(t in count.cut_money for t in cut)
                    if b["group"] not in alone or money:
                        if st in TO_RUN:
                            closed[cell["id"]] = (f"the pair is cut: its {first} half was cut "
                                                  + ("for the money" if money else f"at {first}'s last day"))
                        continue
                if st != "todo":
                    continue
            if not lane_serves(plan, lane, cell):   # a cell this lane does not run: never offered
                continue
            kind, why = cell_door(plan, sched, state, lane, cell, local, count=count)
            if kind == "money":
                blocked[cell["id"]] = why
                continue
            if kind == "quiet":
                waits[cell["id"]] = ("quiet", why)
                held = b["index"]
                continue
            if kind is not None:
                continue
            return cell, cell_state(cell, state, plan)[1], len(state.by_cell.get(cell["id"], [])) + 1
    return None, None, 0


class Held(Exception):
    """The door holds a start back: ``kind`` (stop, gate, state, date, open, rule, quiet, money) and why."""

    def __init__(self, kind: str, why: str):
        super().__init__(f"{kind}: {why}")
        self.kind, self.why = kind, why


def stop_reason(plan: dict, lane: str | None) -> str | None:
    for f in ("STOP",) + ((f"STOP_{lane}",) if lane else ()):
        if (Path(plan["state_dir"]) / f).exists():
            return f"stop file {f}"
    return None


def door(plan: dict, sched, state: State, lane: str | None, cell: dict | None, local=None, parked_rerun=False,
         reserve_usd=None) -> tuple:
    """(kind, why) of what holds a start back now, or (None, None): the one door every start in the driver goes
    through, a lane's run (``start_row``), a parked cell's re-run (``rerun-parked``, through ``start_row`` too) and a
    guard run (``cell`` None: a reservation of ``reserve_usd``): the stop files, the gates, then the cell's own
    checks (``cell_door``): its state, its model's last day, an open try of the same run on any lane, the block's
    rule, the quiet time and the money, the one count (``Count``) with the set-asides; a guard run: the count + its
    reservation + the margin within the limit."""
    why = stop_reason(plan, lane)
    if why:
        return "stop", why
    problems = gate_problems(plan, lane)
    if problems:
        return "gate", "; ".join(problems)
    if cell is None:
        count = Count(plan, sched if plan.get("passes") else None, state, local)
        if count.committed + float(reserve_usd) + count.margin > count.limit + 1e-9:
            return "money", (f"committed ${count.committed:.2f} (set aside ${count.set_aside:.2f}) + "
                             f"${float(reserve_usd):.2f} + margin ${count.margin:.2f} > ${count.limit:.2f}")
        return None, None
    return cell_door(plan, sched, state, lane, cell, local or lane_local_time(plan, lane), parked_rerun)


def cell_door(plan: dict, sched: dict, state: State, lane: str, cell: dict, local, parked_rerun=False,
              count=None) -> tuple:
    """The door's checks of one cell (``next_cell`` asks them of every cell it offers, so the two agree): its state
    (todo; parked for rerun-parked), its model's last day, an open try of the cell or of the same run (episode and
    repeat, whatever the setting or model: ``run_key``) on any lane, the block's rule (passes: a later half only after its twin finished, or in
    ``halves_alone`` after its twin was cut; else no cell of a block broken at a model's last day, no new block after
    it, a group's ``start_if_left_usd``), the quiet time, and the money (``Count.check``)."""
    st, _ = cell_state(cell, state, plan)
    if st != ("parked" if parked_rerun else "todo"):
        return "state", f"{cell['id']} is {st}"
    model = next(m for m in plan["models"] if m["key"] == cell["model_key"])
    if model.get("available_until") and local.date() >= dt.date.fromisoformat(model["available_until"]):
        return "date", f"model {model['key']} is available until {model['available_until']}"
    by_id = cell_by_id(sched)
    for x in state.open_tries():
        if x["cell"] == cell["id"] or (x["cell"] in by_id and run_key(by_id[x["cell"]]) == run_key(cell)):
            return "open", f"try {x['attempt']} of the same run is open on lane {x['lane']}"
    count = count or Count(plan, sched, state, local)
    rule = block_rule(plan, sched, state, cell, local, count)
    if rule:
        return "rule", rule
    quiet_backends = set((plan.get("quiet_time") or {}).get("backends") or ["claude"])
    if quiet_now(plan, local) and cell["backend"] in quiet_backends:
        return "quiet", "the quiet time before the lane's midnight"
    blocks = sched["blocks"]
    first_of_group = bool(plan.get("passes")) and cell["pass"] == plan["passes"][0] and not any(
        blocks[i]["group"] == cell["group"] for i in count.started)
    why = count.check(cell, first_of_group=first_of_group)
    if why:
        return "money", why[1]
    return None, None


def block_rule(plan: dict, sched: dict, state: State, cell: dict, local, count) -> str | None:
    """The block's rule for one cell (see ``cell_door``)."""
    blocks = sched["blocks"]
    if plan.get("passes"):
        b = blocks[cell["block"]]
        if b["pass"] == plan["passes"][0]:
            return f"block {b['index']} was cut" if b["index"] in count.cut else None
        if all(t in count.finished for t in b["twins"]):
            return None
        cut = [t for t in b["twins"] if t in count.cut]
        money = any(t in count.cut_money for t in cut)
        if cut and not money and b["group"] in (plan.get("halves_alone") or []):
            return None
        return f"its {plan['passes'][0]} half has not finished" + (
            "" if not cut else " and was cut for the money: the pair is cut" if money else
            " and was cut: the pair is cut")
    by_id = cell_by_id(sched)
    started = [by_id[c] for c in started_cells(state) if c in by_id]
    started_groups, started_blocks = {c["group"] for c in started}, {c["block"] for c in started}
    for m in plan["models"]:
        if m.get("available_until") and local.date() >= dt.date.fromisoformat(m["available_until"]):
            if cell["block"] in started_blocks and any(
                    c["model_key"] == m["key"] and cell_state(c, state, plan)[0] in TO_RUN
                    for c in blocks[cell["block"]]["cells"]):
                return f"block {cell['block']} lost {m['key']}'s cells at its last day (the block is cut)"
    left = left_spent = None
    if any("start_if_left_usd" in g and g["name"] not in started_groups for g in plan["groups"]):
        left, left_spent = count.limit - count.committed, count.limit - count.spent
    why = closed_reason(plan, cell, started_groups, started_blocks, left, local, left_spent)
    return ("its group waits for the running tries (G6)" if why == WAIT else why) or None


def cell_by_block(sched: dict, cell: dict) -> list:
    return sched["blocks"][cell["block"]].get("twins") or []


def cell_by_id(sched: dict) -> dict:
    return {c["id"]: c for c in cells_of(sched)}


def run_key(cell: dict) -> tuple:
    """Two runs of one episode and repeat never run at once, whatever their setting or model: the runner names a run
    folder by episode, repeat and the second it starts (RUNS.md 1), so two would share a name's start, or the name."""
    return cell["episode"], cell["repeat"]


# ----- one lane ---------------------------------------------------------------------------------------------------
def log(plan: dict, lane: str, text: str):
    line = f"{now()} [{lane}] {text}"
    print(line, flush=True)
    d = Path(plan["state_dir"]) / "lanes"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{lane}.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


NODE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# The line the lab's start wrapper writes into the server log when it refuses a start on a node whose GPU other work
# uses (a busy try, SIM_BUSY; its report names no job). Desktop2's wrapper writes it with no node: nothing to leave out.
REFUSAL_LINE = re.compile(r"isaac-python-cr: node ([A-Za-z0-9][A-Za-z0-9_.-]*): GPU memory in use by other work: "
                          r"([0-9]+|unreadable) MiB \(limit [0-9]+\): nothing started")


def busy_nodes_path(plan: dict, name: str) -> Path:
    return Path(plan["state_dir"]) / "lanes" / f"busy_nodes_{name}.txt"


def busy_nodes(plan: dict, name: str) -> list:
    """The nodes on the list of the lanes whose ``nodes`` is ``name``, sorted, each once (one a line; a person takes
    a node off by deleting its line; a line that is no node name is passed over)."""
    path = busy_nodes_path(plan, name)
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n") if path.exists() else []
    return sorted({x.strip() for x in lines if NODE_NAME.fullmatch(x.strip())})


def busy_node_seen(plan: dict, end: dict, folder) -> tuple | None:
    """(node, MiB in use or None, source) when a finished try shows a node whose GPU other work uses (decision 44):
    its report's job (``report``: more than ``watch.gpu_used_mib_max`` in use, the node named), else, for a busy try,
    the site's start wrapper's refusal in its own folder's server log (``refusal``: the log read line by line, nothing
    kept but the line's node and number)."""
    if folder is None:
        return None
    rep = read_json(Path(folder) / "report.json")
    used, node = gpu_in_use(rep), site_job(rep).get("slurm_node")
    if used is not None and used > plan["watch"]["gpu_used_mib_max"] and isinstance(node, str) \
            and NODE_NAME.fullmatch(node):
        return node, used, "report"
    if end["kind"] == "busy":
        try:
            with open(Path(folder) / "evaluation" / "harness" / "server_0001.log", encoding="utf-8",
                      errors="replace") as fh:
                for line in fh:
                    m = REFUSAL_LINE.fullmatch(line.rstrip("\n"))
                    if m:
                        return m.group(1), None if m.group(2) == "unreadable" else int(m.group(2)), "refusal"
        except OSError:
            pass
    return None


def note_busy_node(plan: dict, lane: str, end: dict, folder) -> str | None:
    """After a finished try of a lane with ``nodes`` (the caller holds the journal's lock, the one hold that wrote the
    try's end row, so no try starts between the two): a node whose GPU other work uses goes on the list once, with a
    journal row ``busy_node``; every later launch of a lane with the same ``nodes`` leaves the listed nodes out
    (``run_try``). The line to log, or None."""
    name = plan["lanes"][lane].get("nodes")
    seen = busy_node_seen(plan, end, folder) if name else None
    if seen is None or seen[0] in busy_nodes(plan, name):
        return None
    node, used, source = seen
    path = busy_nodes_path(plan, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    had = path.read_bytes() if path.exists() else b""
    with open(path, "a", encoding="utf-8") as fh:         # a last line a person left without its end: ended first
        fh.write(("\n" if had and not had.endswith(b"\n") else "") + node + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    append(plan, {"event": "busy_node", "lane": lane, "nodes": name, "node": node, "used_mib": used,
                  "attempt": end["attempt"], "source": source})
    return (f"node {node} goes on list {name} ({source}: {'unreadable' if used is None else used} MiB in use by "
            "other work): later launches leave it out")


def finish_try(plan: dict, sched: dict, start: dict, rc, folder, lane: str, state_rows_reader=read_journal) -> dict:
    """Classify, watch and charge one try; write its end line; return it."""
    cell = cell_by_id(sched)[start["cell"]]
    kind, status = classify(rc, folder)
    end = {"event": "end", "attempt": start["attempt"], "cell": cell["id"], "lane": lane, "exit": rc,
           "folder": str(folder) if folder else None, "kind": kind, "status": status,
           "rerun_of": start.get("rerun_of")}
    if kind == "technical" and status == "PROVIDER_FAILED" and folder is not None:
        end["scored"] = (Path(folder) / "evaluation" / "episode_record.json").exists()
    if kind in ("technical", "busy"):
        end["not_before"] = time.time() + float(plan["retry"]["technical_wait_s" if kind == "technical" else "busy_wait_s"])
    if kind == "technical" and status in CLASS_D:  # parked (``fate``): its cause named, never run again by a lane
        end["class_d"], end["cause"] = True, class_d_cause(folder, status)
        with locked(plan):
            end["parked"] = parked_by_rule(plan, State(state_rows_reader(plan)), start, end)
    if folder is not None:
        cost, how = run_cost(plan, Path(folder), cell["model"])
    elif kind in ("busy", "refused"):
        cost, how = 0.0, "no run folder: not started"
    else:
        cost, how = None, "no run folder"
    if cost is None:
        has_report = folder is not None and (Path(folder) / "report.json").exists()
        cost, how = float(start["reserve_usd"]), ("cost unknown: charged its reservation" if has_report else
                                                  f"{how}: charged its reservation")
        end["cost_unknown"] = has_report        # a report without a price: the money count cannot be trusted
    elif cost > float(start["reserve_usd"]) + 1e-9:   # the money rule's one assumption failed: charged, the lane stops
        end["over_reserve"] = True
    if kind in ("result", "method"):            # a result, or the method's own failure: the planned run or void
        with locked(plan):
            state = State(state_rows_reader(plan))
        end["watch"] = watch(plan, cell, Path(folder), state)
        if end["watch"]["class"] == "void":         # not the planned run: never counts, kept, tried again by the rule
            end["kind"] = "void"
            end["not_before"] = time.time() + float(plan["retry"]["technical_wait_s"])
    end["charged_usd"], end["charge_source"] = round(cost, 6), how
    with locked(plan):
        append(plan, end)
        listed = note_busy_node(plan, lane, end, folder)   # under the same hold: no try starts before its node is out
    if listed:
        log(plan, lane, listed)
    return end


ATTEMPT_ENV = "CLEAN_ROUND_ATTEMPT"
STATE_ENV = "CLEAN_ROUND_STATE"             # the try's state folder, resolved: a second mark beside the try's


def stdout_log(plan: dict, attempt: str) -> Path:
    out_dir = Path(plan["state_dir"]) / "stdout"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / (attempt.replace("|", "_").replace("#", "_t") + ".log")


def state_mark(plan: dict) -> str:
    return str(Path(plan["state_dir"]).resolve())


def attempt_processes(plan: dict, attempt: str) -> list:
    """The processes of a try, found by the marks its lane put in their environment, the try (``ATTEMPT_ENV``) and
    its state folder (``STATE_ENV``): a lane killed between its "start" and "spawned" rows leaves no process id, and
    its run may still be running. A process of another state folder with the same try id (a rehearsal under a twin
    of the plan, the check trips' plan, this test file run twice at once) is not this try's."""
    mark, state = f"{ATTEMPT_ENV}={attempt}".encode(), f"{STATE_ENV}={state_mark(plan)}".encode()
    found = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                marks = (p / "environ").read_bytes().split(b"\0")
            except OSError:
                continue
            if mark in marks and state in marks:
                found.append(int(p.name))
    return found


def book_unknown_folder(plan: dict, start: dict, cell: dict, lane: str, rc, many: list) -> None:
    """A try whose own folder cannot be told from others': its end row first (charged its reservation; tried again
    by the rule once a person has looked), then the lane stops."""
    with locked(plan):
        append(plan, {"event": "end", "attempt": start["attempt"], "cell": cell["id"], "lane": lane, "exit": rc,
                      "folder": None, "kind": "technical", "status": "own run folder unknown",
                      "candidates": [str(m) for m in many], "charged_usd": float(start["reserve_usd"]),
                      "charge_source": "own run folder unknown: charged its reservation",
                      "not_before": time.time() + float(plan["retry"]["technical_wait_s"]),
                      "rerun_of": start.get("rerun_of")})


def recover(plan: dict, sched: dict, lane: str):
    """The tries this lane left open (it was killed): read the finished ones, record the others as lost. A try
    whose processes still run stops the lane; a cost that cannot be known stops it too (exit 7), after its row."""
    with locked(plan):
        state = State(read_journal(plan))
    for start in state.open_tries(lane):
        pid = state.pids.get(start["attempt"])
        if pid and _alive(pid):
            raise LaneStop(2, f"try {start['attempt']} still runs as process {pid}: wait for it or stop it first")
        alive = attempt_processes(plan, start["attempt"])
        if alive:
            raise LaneStop(2, f"try {start['attempt']} still runs as process(es) {alive}: wait for them or stop them first")
        cell = cell_by_id(sched)[start["cell"]]
        runs_dir = plan["lanes"][lane]["runs_dir"]
        folder, many = find_folder(cell, runs_dir, state.folders, _epoch(start["t"]),
                                   said=said_folder(stdout_log(plan, start["attempt"])))
        if folder is None and len(many) > 1:
            book_unknown_folder(plan, start, cell, lane, None, many)
            raise LaneStop(2, f"{start['attempt']}: {len(many)} folders could be its own: " + ", ".join(map(str, many)))
        kind, status = classify(None, folder) if folder is not None else ("technical", "no run folder")
        if kind in ("result", "busy"):          # it finished on its own: read and watched as usual
            end = finish_try(plan, sched, start, None, folder, lane)
            log(plan, lane, f"RECOVERED {start['attempt']}: {end['kind']} {end['status']}")
            if end.get("cost_unknown"):
                raise LaneStop(7, f"{start['attempt']}: its cost is unknown (charged its reservation)")
            if end.get("over_reserve"):
                raise LaneStop(7, f"{start['attempt']} cost ${end['charged_usd']:.2f}, more than its reservation")
            stop = stop_of(end)
            if stop:
                raise LaneStop(*stop)
            class_d_stop(plan, lane, end)
            continue
        # it did not finish, or it ended failed while its lane died (an interrupted run ends METHOD_FAILED): it counts
        # for no method and is tried again by the rule (RUNS.md 4: an interrupted run is class D)
        cause = (class_d_cause(folder, status) if folder is not None and status in CLASS_D else None) or (
            f"Interrupted: its lane ended while the run went on ({status})")
        end = {"event": "end", "attempt": start["attempt"], "cell": cell["id"], "lane": lane, "exit": None,
               "folder": str(folder) if folder else None, "kind": "interrupted",
               "status": f"lost by its lane ({status})", "class_d": True, "cause": cause,
               "not_before": time.time(), "rerun_of": start.get("rerun_of")}
        with locked(plan):
            end["parked"] = parked_by_rule(plan, State(read_journal(plan)), start, end)
        cost, how = run_cost(plan, folder, cell["model"]) if folder is not None else (None, "no run folder")
        end["charged_usd"], end["charge_source"] = ((cost, how) if cost is not None else
                                                    (float(start["reserve_usd"]), f"interrupted ({how}): charged its "
                                                                                  "reservation"))
        end["cost_unknown"] = cost is None and folder is not None and (Path(folder) / "report.json").exists()
        with locked(plan):
            append(plan, end)
        log(plan, lane, f"LOST {start['attempt']} ({status}): " + ("parked for the coordinator" if end["parked"] else
                                                                     "its cell's tries are used up (lost)"))
        if end["cost_unknown"]:
            raise LaneStop(7, f"{start['attempt']}: its cost is unknown (charged its reservation)")
        class_d_stop(plan, lane, end)


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def _epoch(t: str) -> float:
    return dt.datetime.fromisoformat(t).timestamp()


def run_lane(plan: dict, lane: str) -> int:
    if lane not in plan["lanes"]:
        raise Refused(f"no lane {lane} in the plan")
    sched = schedule_of(plan)
    state_dir = Path(plan["state_dir"])
    (state_dir / "lanes").mkdir(parents=True, exist_ok=True)
    lock = open(state_dir / "lanes" / f"{lane}.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise Refused(f"lane {lane} is already running")
    try:
        return _lane_loop(plan, sched, lane)
    except LaneStop as stop:
        log(plan, lane, f"STOP ({stop.code}): {stop.why}")
        with locked(plan):
            append(plan, {"event": "lane_stop", "lane": lane, "code": stop.code, "why": stop.why})
        return stop.code
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def class_d_stop(plan: dict, lane: str, end: dict) -> None:
    """After a class D try (parked): the lane stops (exit 12) when its cause cannot be named, or when another class D
    ended among the lane's ``class_d_window_runs`` tries before it (busy and refused tries are none)."""
    if not is_class_d(end):
        return
    log(plan, lane, f"{'PARKED' if end.get('parked') else 'LOST (its tries are used up)'} {end['attempt']} "
                    f"({end.get('status')}): {end.get('cause') or 'its cause is not named'}")
    if not end.get("cause"):
        raise LaneStop(12, f"{end['attempt']}: a class D failure ({end.get('status')}) whose cause cannot be named from "
                           "its records: a person looks and tells the coordinator")
    window = int(plan["retry"].get("class_d_window_runs", 10))
    with locked(plan):
        state = State(read_journal(plan))
    mine = [e for e in state.ends.values() if e.get("lane") == lane and e["kind"] not in ("busy", "refused")]
    at = next((i for i, e in enumerate(mine) if e["attempt"] == end["attempt"]), len(mine))
    before = [e for e in mine[max(0, at - window):at] if is_class_d(e)]
    if before:
        raise LaneStop(12, f"{end['attempt']}: a second class D failure within {window} runs of lane {lane} (the first: "
                           f"{before[-1]['attempt']}, {before[-1].get('cause')}): a person looks and tells the coordinator")


def start_row(plan: dict, state: State, lane: str, cell: dict, rerun_of, try_no: int, extra=None, sched=None,
              parked_rerun=False, local=None) -> dict:
    """A try's start row, after the one door (``door``) lets it through (the caller holds the journal's lock): every
    start goes this way, a lane's and rerun-parked's; ``Held`` when the door holds it back."""
    kind, why = door(plan, sched, state, lane, cell, local, parked_rerun)
    if kind is not None:
        raise Held(kind, why)
    reserve = float(plan["money"]["reserve_per_run_usd"])
    return append(plan, {"event": "start", "attempt": f"{cell['id']}#{try_no}", "cell": cell["id"], "lane": lane,
                         "try": try_no, "episode": cell["episode"], "repeat": cell["repeat"], "reserve_usd": reserve,
                         "rerun_of": rerun_of, "argv": run_argv(plan, cell, rerun_of), **(extra or {})})


def run_try(plan: dict, sched: dict, lane: str, cell: dict, start: dict) -> tuple:
    """(end, exit) of one started try: its runner run, its own folder found, then classified, watched and charged."""
    spec = plan["lanes"][lane]
    attempt = start["attempt"]
    env = dict(os.environ)
    if spec.get("machine"):
        env["MAPNAV_MACHINE"] = spec["machine"]
    env.update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    with locked(plan):                          # its nodes' list (decision 44): a busy GPU's node is left out
        left_out = busy_nodes(plan, spec["nodes"]) if spec.get("nodes") else []
    if left_out:                                # added to a value the lane's env or this machine's already has
        had = [x for x in env.get("MAPNAV_SIM_EXCLUDE", "").split(",") if x]
        env["MAPNAV_SIM_EXCLUDE"] = ",".join(had + [n for n in left_out if n not in had])
    log(plan, lane, f"START {attempt}" + (f" (MAPNAV_SIM_EXCLUDE={env['MAPNAV_SIM_EXCLUDE']})" if left_out else ""))
    env[ATTEMPT_ENV] = attempt               # recover() finds the try's processes by it if the lane dies before "spawned"
    env[STATE_ENV] = state_mark(plan)        # and by its state folder: another folder's try of the same cell is not it
    t0 = time.time()
    log_file = stdout_log(plan, attempt)
    with open(log_file, "w") as out:
        proc = subprocess.Popen(start["argv"], cwd=plan["checkout"], env=env, stdout=out, stderr=subprocess.STDOUT)
        with locked(plan):
            append(plan, {"event": "spawned", "attempt": attempt, "pid": proc.pid})
        rc = proc.wait()
    with locked(plan):
        known = State(read_journal(plan)).folders
    folder, many = find_folder(cell, spec["runs_dir"], known, t0, said=said_folder(log_file))
    if folder is None and len(many) > 1:
        book_unknown_folder(plan, start, cell, lane, rc, many)
        raise LaneStop(2, f"{attempt}: {len(many)} new folders could be its own: " + ", ".join(map(str, many)))
    end = finish_try(plan, sched, start, rc, folder, lane)
    verdict = ""
    if end.get("watch"):
        verdict = ("ok" if end["watch"]["ok"] else ("VOID: " if end["kind"] == "void" else "NOTE: ")
                   + "; ".join(end["watch"]["reasons"]))
    log(plan, lane, f"END {attempt} exit={rc} {end['kind']} {end['status']} ${end['charged_usd']:.2f} {verdict}")
    return end, rc


def try_stops(plan: dict, lane: str, end: dict, rc) -> None:
    """What stops a lane after one finished try: its cost unknown (7), a fault the watcher found (9, 10, 11), a refusal
    (5), class D (12)."""
    attempt = end["attempt"]
    if end.get("cost_unknown") and end["kind"] in ("result", "void", "method", "technical"):
        raise LaneStop(7, f"{attempt}: its cost is unknown (charged its reservation); the money count can no longer "
                          "be trusted for this lane")
    if end.get("over_reserve"):
        raise LaneStop(7, f"{attempt} cost ${end['charged_usd']:.2f}, more than its reservation: the money rule assumes "
                          "no run costs more than its reservation; find why, raise money.reserve_per_run_usd (a new "
                          "plan) before going on")
    stop = stop_of(end)
    if stop:
        raise LaneStop(*stop)
    if end["kind"] == "refused":
        raise LaneStop(5, f"{attempt} was refused before it started (exit {rc}): see {Path(plan['state_dir']) / 'stdout'}")
    class_d_stop(plan, lane, end)


def local_gpu_used() -> int | None:
    """The most memory in use, in MiB, on this machine's GPUs (nvidia-smi), or None when it cannot be read."""
    try:
        got = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    vals = [x.strip() for x in got.stdout.split("\n") if x.strip()]
    if got.returncode != 0 or not vals or not all(re.fullmatch(r"[0-9]+", v) for v in vals):
        return None
    return max(int(v) for v in vals)


def card_busy(plan: dict, used) -> str | None:
    """Why the GPU of a lane with ``local_gpu`` holds its next start back (decision 44: a run on a GPU other work
    already uses never counts), or None: more than ``watch.gpu_used_mib_max`` in use, or no reading."""
    lim = plan["watch"]["gpu_used_mib_max"]
    if used is None:
        return "its GPU's memory in use cannot be read (nvidia-smi)"
    return f"its GPU has {used} MiB in use by other work, more than the limit of {lim:g} MiB" if used > lim else None


def _lane_loop(plan: dict, sched: dict, lane: str) -> int:
    spec, r, w = plan["lanes"][lane], plan["retry"], plan["watch"]
    problems = gate_problems(plan, lane)
    if problems:
        raise LaneStop(3, "; ".join(problems))
    recover(plan, sched, lane)
    bad, busy, bad_model, said = 0, 0, {}, None
    with locked(plan):
        append(plan, {"event": "lane_start", "lane": lane, "pid": os.getpid()})
    while True:
        why = stop_reason(plan, lane)
        if why:
            log(plan, lane, f"{why}: the lane stops")
            return 0
        problems = gate_problems(plan, lane)
        if problems:
            raise LaneStop(3, "; ".join(problems))
        reading = local_gpu_used() if spec.get("local_gpu") else None     # read outside the journal's lock
        card = None
        with locked(plan):
            state = State(read_journal(plan))
            if mark_last_day(plan, sched, state, lane):
                state = State(read_journal(plan))
            closed, blocked, waits = {}, {}, {}
            cell, rerun_of, try_no = next_cell(plan, sched, state, lane, closed=closed, blocked=blocked, waits=waits)
            if cell is not None:
                said = None                     # the lane has work: a wait for other lanes that comes back is said again
            opened = state.open_tries() if cell is None else []
            dead = [s for s in opened if not lane_running(plan, s.get("lane"))]     # a try of a lane that is down ends
            live = len(opened) - len(dead)                                         # only when that lane starts again
            if (cell is None and blocked and not live
                    and not any(why in ("quiet", "parked", "lane") for why, _ in waits.values())):
                stop = money_stop(plan, sched, state, lane, closed)
                if stop is not None and stop[0] == "wait":
                    log(plan, lane, f"held by the money: {stop[1]}")       # once per look; the lane waits
                elif stop is not None:
                    held_ = f"{len(blocked)} cells held by the money, e.g. {next(iter(blocked.values()))}"
                    if stop[0] == 13:
                        raise LaneStop(*stop)
                    if dead:                    # nothing else can free money: the try that is left does when it ends
                        raise LaneStop(13, dead_try_stop(dead, f"nothing runs and nothing fits ({held_})"))
                    raise LaneStop(4, f"money limit: nothing runs and nothing fits ({held_})")
            held = next(((c, text) for c, (why, text) in waits.items() if why == "lane"), None)
            if cell is None and held is not None:       # a block this lane runs no cell of: its start fits,
                runners = [n for n in plan["lanes"]     # so it waits for a lane that runs it, never the money
                           if n != lane and lane_serves(plan, n, cell_by_id(sched)[held[0]])]
                if not any(lane_running(plan, n) for n in runners):
                    raise LaneStop(13, f"{held[1]}; it runs only on lane {' or '.join(runners) or '(none)'}, and none "
                                       "of them is running: start one of them again, then this lane")
                log(plan, lane, f"held for lane {' or '.join(runners)}: {held[1]}")      # once per look; it waits
            if cell is None:
                states = {c["id"]: cell_state(c, state, plan)[0] for c in cells_of(sched)
                          if lane_serves(plan, lane, c)}
                waiting = [c for c, st in states.items() if c not in closed      # closed: its group or model's time
                           and st in ("waiting", "todo")                         # todo: its twin runs, or quiet
                           and (waits.get(c) or ("",))[0] != "parked"]           # its first half waits for the line
                if not waiting:
                    for why in sorted(set(closed.values())):
                        log(plan, lane, f"closed: {why}")
                        append(plan, {"event": "closed", "lane": lane, "why": why})
                    parked = sum(1 for st in states.values() if st == "parked")
                    behind = sum(1 for c, st in states.items() if c not in closed and st in ("waiting", "todo"))
                    # (``waiting`` is empty: every cell still to run here waits for a parked first half)
                    notes = ([f"{parked} cells parked: status names them; rerun-parked after the coordinator's line"]
                             if parked else []) + (
                        [f"{behind} cells wait for a first half that has a parked cell: after rerun-parked, start "
                         "this lane again"] if behind else [])
                    log(plan, lane, "nothing left for this lane" + (f" ({'; '.join(notes)})" if notes else ""))
                    return 0
                stop = twin_stop(plan, sched, state, lane, waits, waiting)
                if stop is not None and stop[0] == "money":     # no first half it waits for can go on for the money:
                    ask = None if live else money_stop(plan, sched, state, lane, closed)    # its rule, once no try
                    if ask is not None and ask[0] == 13:                                    # is open whose lane runs
                        raise LaneStop(*ask)
                    if ask is not None and ask[0] != "wait":
                        if dead:                # nothing else can free money: the try that is left does when it ends
                            raise LaneStop(13, dead_try_stop(dead, f"nothing runs and nothing fits ({stop[1]})"))
                        raise LaneStop(4, f"money limit: nothing runs and nothing fits ({stop[1]})")
                    stop = ("wait", f"held by the money: {ask[1] if ask is not None else stop[1]}")
                if stop is not None and stop[0] == 13:
                    raise LaneStop(*stop)
                if stop is None:
                    said = None                                 # another wait is in force: this one is said again
                elif stop[1] != said:                           # said when it changes, not at each look: this wait
                    said = stop[1]                              # can last for days
                    log(plan, lane, said)
            elif spec.get("local_gpu") and card_busy(plan, reading):
                card = card_busy(plan, reading)         # no start row: nothing started, nothing charged
            else:
                try:
                    start = start_row(plan, state, lane, cell, rerun_of, try_no, sched=sched,
                                      extra={"gpu_used_mib": reading} if spec.get("local_gpu") else None)
                except Held as h:               # the door's last word (a stop file or a gate since the top)
                    if h.kind == "stop":
                        log(plan, lane, f"{h.why}: the lane stops")
                        return 0
                    if h.kind == "gate":
                        raise LaneStop(3, h.why)
                    log(plan, lane, f"held {cell['id']}: {h.why}")
                    cell = None
        if card is not None:                    # the lane's own GPU, before the start: a busy answer of its own
            busy += 1
            log(plan, lane, f"not started {cell['id']}: {card} ({busy} busy in a row)")
            if busy >= int(r["busy_max_in_a_row"]):
                raise LaneStop(8, f"busy {busy} times in a row (the lane's GPU or the simulator site; the last: {card})")
            time.sleep(float(r["busy_wait_s"]))
            continue
        if cell is None:
            time.sleep(float(r.get("idle_wait_s", 30)))
            continue
        end, rc = run_try(plan, sched, lane, cell, start)
        attempt = end["attempt"]
        try_stops(plan, lane, end, rc)
        if end["kind"] == "busy":
            busy += 1
            if busy >= int(r["busy_max_in_a_row"]):
                raise LaneStop(8, f"the simulator site was busy {busy} times in a row")
            time.sleep(float(r["busy_wait_s"]))
            continue
        busy = 0
        if end["kind"] == "result" and not (end.get("watch") or {}).get("note_codes"):
            bad, bad_model[cell["model_key"]] = 0, 0
        else:
            bad += 1
            bad_model[cell["model_key"]] = bad_model.get(cell["model_key"], 0) + 1
            if bad >= int(w["bad_in_a_row"]) or bad_model[cell["model_key"]] >= int(w["bad_in_a_row"]):
                raise LaneStop(6, f"{max(bad, bad_model[cell['model_key']])} bad or failed runs in a row "
                                  f"({cell['model_key']}), the last {attempt}")


def mark_last_day(plan: dict, sched: dict, state: State, lane: str) -> bool:
    """From the first model's last day (``passes``), once, by the first lane that looks (under the journal's lock): the
    row ``last_day`` with the first-pass blocks never started that were cut for the money (money spent alone left too
    little for their two halves) and the ones cut by the day. Every count from then on reads the kinds from this row,
    so money spent after the day changes neither: a half alone in main owed from that day stays owed, and a pair cut
    for the money before the day stays cut."""
    if not plan.get("passes") or state.last_day is not None:
        return False
    local = lane_local_time(plan, lane)
    if not first_pass_ended(plan, local):
        return False
    count = Count(plan, sched, state, local)
    append(plan, {"event": "last_day", "lane": lane, "model": plan["passes"][0], "local": local.isoformat(),
                  "money_cut": sorted(count.cut_money), "day_cut": sorted(count.cut - count.cut_money)})
    return True


def lane_serves(plan: dict, lane: str, cell: dict) -> bool:
    """Whether a lane may run a cell, the one place that says so: the lane serves the cell's site (its arm's
    ``site``; ``any`` is every lane's) and the cell's area is not one of the lane's ``not_areas`` (decision 42: desktop2
    does not run I24, whose simulator it cannot start within the runner's ready limit)."""
    spec = plan["lanes"][lane]
    return ((cell["site"] == "any" or cell["site"] in set(spec.get("serves") or ["any"]))
            and cell["area"] not in (spec.get("not_areas") or ()))


def lane_running(plan: dict, lane: str) -> bool:
    """Whether a lane runs now: a fact on disk, its lock (``run_lane`` and ``rerun-parked`` hold it while they run)."""
    path = Path(plan["state_dir"]) / "lanes" / f"{lane}.lock"
    if not path.exists():
        return False
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def dead_try_stop(dead: list, what: str) -> str:
    """The line of exit 13 of a lane that the money holds (``what``) when nothing else can free money and the only
    tries open are tries of lanes that are not running (``dead``). Such a try does not end by itself: its lane's next
    start closes it (``recover``), and its end can free money (a run costs at most its reservation), so this is no
    exit 4 yet. A wait for it had no end, and where the lane's own cells were held it had no line either (reviewer L,
    20 Dec 2026). While something else can still free money (a try of a lane that runs, a cell in its retry wait,
    an owed cell that fits on a lane that runs, a parked cell) the lane waits as ``money_stop`` has it."""
    lanes = sorted({str(s.get("lane")) for s in dead})
    return (f"{what}; {len(dead)} {'try is' if len(dead) == 1 else 'tries are'} open of lane {' and '.join(lanes)}, "
            f"which is not running (the first: {dead[0]['attempt']}): such a try ends only when its lane is started "
            "again, and its end can free money: start it again (its parked cells: rerun-parked --from-lane), then "
            "this lane")


def twin_stop(plan: dict, sched: dict, state: State, lane: str, waits: dict, waiting: list):
    """When a lane has nothing to start and every cell it still waits for (``waiting``) is a later half's cell that
    waits for its first half (``waits``: "twin"): can those first halves still finish? Their cells still open (to do,
    in the retry wait, or with an open try) are other lanes': one this lane runs would have been offered, or keeps
    its own wait in ``waiting``. An open cell can go on while a lane that runs it is running (one with an open try:
    the try's own lane). While, for one waiting cell at least, every open cell of its first half can go on: ("wait",
    why), the lane waits and says so. When none can: (13, why), naming a cell, the first-half cell it waits for and
    the lanes to start, instead of a wait without end and without a line (the open case of the lanes' review, 19
    Dec 2026: with the oracle arms on desktop1's lane, lab and desktop2 waited so for the Opus halves of the trips whose
    Astra half had desktop1 cells left, when desktop1's lane was down). A first half with an owed cell to do whose start
    no longer fits the money cannot go on whichever lane runs (runs that cost more than their guesses: no lane starts
    that cell). While another waiting cell's first half can go on, or a lane that is down would help one, the answer
    is as above (a half with both, a cell of a lane that is down and an owed cell that no longer fits, counts for
    the lane that is down: its start can change the money's count); when every first half is held by the money
    alone: ("money", why), and the caller asks the money rule: it waits while a try is open whose own lane runs;
    else it asks ``money_stop``, which waits while something can still free money, and stops with 13 when it names
    a cell of another lane that is down (one in its retry wait, or an owed one that fits); when nothing else can
    free money the caller stops with 13 if a try of a lane that is down is still open (``dead_try_stop``) and with
    4 if none is (reviewers K and L, 19 and 20 Dec 2026). The 13 of this function counts the cells that wait for
    the money apart. None when
    a cell of the lane waits for anything else (its retry's wait, the quiet time, an open try of the same run, the
    money: those waits end by themselves or have their own rule, ``money_stop``), and when an open cell is one this
    lane runs."""
    twin = [c for c in waiting if (waits.get(c) or ("",))[0] == "twin"]
    if not twin or len(twin) != len(waiting):
        return None
    count = Count(plan, sched, state, lane_local_time(plan, lane))
    by_id, blocks = cell_by_id(sched), sched["blocks"]
    on = {s["cell"]: s.get("lane") for s in state.open_tries()}
    down, up, broke = None, None, None          # (waiting cell, the open cell it waits for, that cell's lanes)
    n_down, n_broke, lanes_up = 0, 0, set()
    for cid in twin:
        need = [c for t in blocks[by_id[cid]["block"]]["twins"] for c in blocks[t]["cells"]
                if count.st[c["id"]] not in ("done", "lost")]
        stuck, short, live = None, None, set()
        for c in need:
            if c["id"] in on:
                lanes = [on[c["id"]]] if on[c["id"]] in plan["lanes"] else []
            elif lane_serves(plan, lane, c):
                return None                     # a cell of this lane: its own wait, never another lane's
            else:
                lanes = [n for n in plan["lanes"] if n != lane and lane_serves(plan, n, c)]
                if count.st[c["id"]] == "todo" and c["id"] in count.owed and count.check(c) is not None:
                    short = short or (cid, c)   # owed, and its start does not fit: no lane starts it now
                    continue
            running = [n for n in lanes if n != lane and lane_running(plan, n)]
            if not running:
                stuck = stuck or (cid, c, lanes)
            live.update(running)
        if stuck:                               # a lane that is down decides before the money, in one half as
            n_down += 1                         # across halves: its start closes its open try and runs its cells,
            down = down or stuck                # which changes the count, and then the money's rule is asked
        elif short:
            n_broke += 1
            broke = broke or short
        else:
            lanes_up |= live
            up = up or (cid, need[0])
    first = plan["passes"][0]
    if up is None and down is None:
        cid, c = broke
        return "money", (f"{len(twin)} cells of this lane wait for their {first} half and nothing else is left for "
                         f"it; each such half has an owed cell whose start no longer fits the money (the first: {cid} "
                         f"waits for {c['id']})")
    if up is None:
        cid, c, lanes = down
        held = f" ({n_broke} of them for an owed cell whose start no longer fits the money)" if n_broke else ""
        return 13, (f"{len(twin)} cells of this lane wait for their {first} half and nothing else is left for "
                    f"it{held}: "
                    f"{cid} waits for {c['id']} ({count.st[c['id']]}), which runs only on lane "
                    f"{' or '.join(lanes) or '(none)'} (site {c['site']}, area {c['area']}), and none of them is "
                    "running: start it again (its parked cells: rerun-parked --from-lane), then this lane")
    text = (f"held for lane {' or '.join(sorted(lanes_up))}: {len(twin) - n_down - n_broke} cells of this lane wait "
            f"for their {first} half, whose cells still to run are that lane's (the first: {up[0]} for {up[1]['id']})")
    if down is not None:
        cid, c, lanes = down
        text += (f"; {n_down} more wait for lane {' or '.join(lanes) or '(none)'}, which is not running (the first: "
                 f"{cid} for {c['id']})")
    if broke is not None:
        text += (f"; {n_broke} more wait for an owed cell whose start no longer fits the money (the first: "
                 f"{broke[0]} for {broke[1]['id']})")
    return "wait", text


def money_stop(plan: dict, sched: dict, state: State, lane: str, closed: dict):
    """When a lane has nothing to start, nothing runs and the money holds cells: can anything still free money? With
    nothing running only owed cells hold money (``Count``: to do, in the retry wait, or parked, ``TO_RUN``), so each
    kind is asked. An owed cell to do that this lane runs frees nothing: the money itself holds it (or it waits for
    its first half, whose cells are of these kinds or run). A cell in its technical wait will run: None (the lane
    waits). An owed cell to do that only other lanes run (``lane_serves``: its site, their ``not_areas``) and whose
    start fits the money now runs while one of them runs (None), else never: (13, why); one whose start does not fit
    is held by the money as this lane's own are, and keeps nothing waiting. So two lanes that each wait for the
    other's owed cell cannot wait for ever: the count is one, so a cell fits for both or for neither; one that fits is
    started by its lane at its next look, and when neither fits neither lane waits (4). An owed parked cell is freed
    by the coordinator's line either way, run again (perhaps for less) or not: ("wait", why), the lane waits and says
    at each look which cell holds how much and the two commands (Gemini's Q1, 18 Dec). Else (4, None): the round is at
    its limit. The one-line rule "wait while an owed cell is open that this lane cannot start now" would never give 4:
    at the limit the owed cells this lane runs are held by the money itself. In the clean round's plan the oracle
    arms are desktop1's and desktop2 leaves out I24: see the README (the money rule, 8)."""
    count = Count(plan, sched, state, lane_local_time(plan, lane))
    st = count.st or {c["id"]: cell_state(c, state, plan)[0] for c in cells_of(sched)}     # without passes: no owed
    pending = [c for c in cells_of(sched) if c["id"] not in closed
               and (st[c["id"]] == "waiting"
                    or (st[c["id"]] == "todo" and c["id"] in count.owed and not lane_serves(plan, lane, c)
                        and count.check(c) is None))]       # another lane could start it now
    for c in pending:
        if lane_serves(plan, lane, c):
            continue                            # its technical wait ends, and this lane runs it
        lanes = [n for n in plan["lanes"] if n != lane and lane_serves(plan, n, c)]
        if not any(lane_running(plan, n) for n in lanes):
            return 13, (f"{c['id']} ({st[c['id']]}) runs only on lane {' or '.join(lanes) or '(none)'} "
                        f"(site {c['site']}, area {c['area']}), and none of them is running: start it again (its "
                        f"parked cells: rerun-parked --from-lane), then this lane")
    parked = [(c, e) for c, e, _ in parked_tries(plan, sched, state) if c["id"] in count.owed and c["id"] not in closed]
    if parked:
        def line(c, e):
            lane_ = e.get("lane")
            again = (f"`stop --lane {lane_}` if it runs (its STOP file away once it has stopped), "
                     f"`rerun-parked --lane {lane_} --allow-model-calls`, then that lane again (README, Class D)")
            held = (f"parked {c['id']} (try {e['attempt']}, lane {lane_}) holds "
                    f"${count.owed[c['id']]:.2f} set aside")
            if state.causes.get(e["attempt"]):
                return f"{held}: the coordinator's line is written, it is run again: {again}"
            return (f"{held} until the coordinator's line: `cause --attempt {e['attempt']} --text TEXT "
                    f"--no-rerun` (not run again: the money is free at this lane's next look), or "
                    f"`cause --attempt {e['attempt']} --text TEXT` and {again}")
        return "wait", "; ".join(line(c, e) for c, e in parked)
    return None if pending else (4, None)


def add_cause(plan: dict, attempt: str, text: str, rerun: bool = True) -> dict:
    """The coordinator's line on a parked class D try (RUNS.md 4: first the cause, told to the coordinator, who decides
    when to start again): ``rerun-parked`` runs its cell once after it; ``rerun`` False makes the cell lost."""
    if not str(text).strip():
        raise Refused("cause: say the cause in words")
    with locked(plan):
        state = State(read_journal(plan))
        end = state.ends.get(attempt)
        if end is None or not is_class_d(end):
            raise Refused(f"cause: {attempt!r} is no class D try of this journal (status names the parked ones)")
        return append(plan, {"event": "cause", "attempt": attempt, "cell": end["cell"], "text": str(text).strip(),
                             "rerun": bool(rerun)})


def parked_tries(plan: dict, sched: dict, state: State) -> list:
    """(cell, its last class D end, rerun_of) of every parked cell, in the schedule's order."""
    out = []
    for cell in cells_of(sched):
        st, rerun_of = cell_state(cell, state, plan)
        if st == "parked":
            last = [e for _, e in state.by_cell.get(cell["id"], []) if e is not None and is_class_d(e)][-1]
            out.append((cell, last, rerun_of))
    return out


def rerun_parked(plan: dict, lane: str, from_lane: str | None = None) -> int:
    """The coordinator's one command for class D (his standing decision of 18 Dec 2026): each parked cell of this lane
    (``from_lane``: of that lane instead, a lane down for good, which must not be running) whose failure he has written
    a line on (``cause``) is run once on this lane, a scored provider failure with ``--rerun-of``, any other as a new
    run, each logged; then it stops. Every re-run goes through the one door (``start_row``): the stop files, the
    gates, its state, its model's last day, an open try of the same run on any lane, the block's rule, the quiet time
    and the money with the set-asides; a cell the door holds stays parked and is named."""
    if lane not in plan["lanes"]:
        raise Refused(f"no lane {lane} in the plan")
    if from_lane is not None and (from_lane not in plan["lanes"] or from_lane == lane):
        raise Refused(f"--from-lane {from_lane}: another lane of the plan")
    sched = schedule_of(plan)
    state_dir = Path(plan["state_dir"])
    (state_dir / "lanes").mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        for name in [lane] + ([from_lane] if from_lane else []):
            lock = open(state_dir / "lanes" / f"{name}.lock", "a")
            locks.append(lock)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Refused(f"lane {name} is running: stop it first")
        problems = gate_problems(plan, lane)
        if problems:
            raise LaneStop(3, "; ".join(problems))
        recover(plan, sched, lane)
        if from_lane:
            recover(plan, sched, from_lane)
        with locked(plan):
            state = State(read_journal(plan))
        for cell, last, _ in parked_tries(plan, sched, state):
            if last.get("lane") != (from_lane or lane):
                continue
            if not lane_serves(plan, lane, cell):
                log(plan, lane, f"parked {cell['id']}: lane {lane} does not run it (its site {cell['site']}, its area "
                                f"{cell['area']}; the lane's serves and not_areas)")
                continue
            if not state.causes.get(last["attempt"]):
                log(plan, lane, f"parked {cell['id']}: no line on its cause yet (cause --attempt {last['attempt']})")
                continue
            reading = local_gpu_used() if plan["lanes"][lane].get("local_gpu") else None
            card = card_busy(plan, reading) if plan["lanes"][lane].get("local_gpu") else None
            if card:
                log(plan, lane, f"parked {cell['id']}: stays parked ({card})")
                continue
            with locked(plan):
                state = State(read_journal(plan))
                if mark_last_day(plan, sched, state, lane):
                    state = State(read_journal(plan))
                st, rerun_of = cell_state(cell, state, plan)
                if st != "parked":
                    continue
                try:
                    start = start_row(plan, state, lane, cell, rerun_of, len(state.by_cell.get(cell["id"], [])) + 1,
                                      {"parked_rerun": True, "cause_line": state.causes[last["attempt"]][-1]["text"],
                                       **({"from_lane": from_lane} if from_lane else {}),
                                       **({"gpu_used_mib": reading} if plan["lanes"][lane].get("local_gpu") else {})},
                                      sched=sched, parked_rerun=True)
                except Held as h:
                    if h.kind == "stop":
                        log(plan, lane, f"{h.why}: rerun-parked stops")
                        return 0
                    if h.kind == "gate":
                        raise LaneStop(3, h.why)
                    if h.kind == "money":
                        raise LaneStop(4, f"money limit: {h.why}")
                    log(plan, lane, f"parked {cell['id']}: stays parked ({h.kind}: {h.why})")
                    continue
            end, rc = run_try(plan, sched, lane, cell, start)
            try_stops(plan, lane, end, rc)
            with locked(plan):
                state = State(read_journal(plan))
        return 0
    except LaneStop as stop:
        log(plan, lane, f"STOP ({stop.code}): {stop.why}")
        with locked(plan):
            append(plan, {"event": "lane_stop", "lane": lane, "code": stop.code, "why": stop.why})
        return stop.code
    finally:
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


# ----- guard, charge, stop, status --------------------------------------------------------------------------------
def guard(plan: dict, label: str, reserve: float, report: str | None, cmd: list) -> int:
    if not cmd:
        raise Refused("guard: no command after --")
    problems = gate_problems(plan, None)
    if problems:
        raise Refused("; ".join(problems))
    if not math.isfinite(reserve) or reserve < float(plan["money"]["reserve_per_run_usd"]):
        raise Refused(f"guard: a reservation of ${reserve} is less than a run's (${plan['money']['reserve_per_run_usd']})")
    gid = f"guard:{label}:{now()}:{os.getpid()}:{secrets.token_hex(4)}"
    with locked(plan):
        state = State(read_journal(plan))
        kind, why = door(plan, round_schedule(plan) if plan.get("passes") else None, state, None, None,
                         reserve_usd=reserve)
        if kind is not None:
            print(f"refused: {'money limit: ' if kind == 'money' else ''}{why}", file=sys.stderr)
            return 4 if kind == "money" else 2
        append(plan, {"event": "reserve", "id": gid, "label": label, "usd": reserve, "argv": cmd})
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    named = []
    for line in proc.stdout:                    # shown as it comes; the run folders it names are read afterwards
        sys.stdout.write(line)
        sys.stdout.flush()
        m = RUN_FOLDER_LINE.match(line.rstrip("\n"))
        if m:
            named.append(m.group(1).strip())
    rc = proc.wait()
    folders = ([Path(os.path.realpath(Path(report).parent if Path(report).name == "report.json" else Path(report)))]
               if report else [Path(os.path.realpath(x)) for x in dict.fromkeys(named)])
    costs = [run_cost(plan, f, None) for f in folders]
    if folders and all(c is not None for c, _ in costs):
        cost, how = sum(c for c, _ in costs), "; ".join(f"{f.name}: {h}" for f, (_, h) in zip(folders, costs))
    else:
        cost, how = None, ("no run folder named" if not folders else
                           "; ".join(f"{f.name}: {h}" for f, (_, h) in zip(folders, costs)))
    usd = reserve if cost is None else cost
    with locked(plan):
        append(plan, {"event": "settle", "id": gid, "label": label, "usd": round(usd, 6),
                      "folders": [str(f) for f in folders],
                      "how": how if cost is not None else f"{how}: charged its reservation", "exit": rc})
    if cost is not None and cost > reserve + 1e-9:
        print(f"guard {label}: cost ${cost:.2f}, more than its reservation ${reserve:.2f}: the money rule assumes no "
              "run costs more than its reservation (exit 7)")
        return 7
    return rc


def status(plan: dict) -> dict:
    sched = schedule_of(plan)
    with locked(plan):
        state = State(read_journal(plan))
    blocks = []
    for b in sched["blocks"]:
        states = [cell_state(c, state, plan)[0] for c in b["cells"]]
        blocks.append((b["index"], b["trip"], b["round"], len(b["cells"]), states.count("done"), states.count("lost")))
    kinds = {}
    for e in state.ends.values():
        k = e["kind"] + ("" if e["kind"] != "result" else (" ok" if (e.get("watch") or {}).get("ok") else " notes"))
        kinds[k] = kinds.get(k, 0) + 1
    owed = Count(plan, sched, state).owed if plan.get("passes") else {}
    parked = [{"cell": c["id"], "attempt": e["attempt"], "lane": e.get("lane"), "status": e.get("status"),
               "cause": e.get("cause"), "folder": e.get("folder"),
               "coordinator": ((state.causes.get(e["attempt"]) or [{}])[-1]).get("text"),
               "holds_usd": round(owed.get(c["id"], 0.0), 4)}       # its high guess set aside until the line
              for c, e, _ in parked_tries(plan, sched, state)]
    return {"plan_sha256": plan["_sha256"], "runs": sched["runs"], "blocks": len(blocks), "parked": parked,
            "blocks_complete": sum(1 for b in blocks if b[4] == b[3]),
            "blocks_open": [f"{b[0]} {b[1]} round {b[2]}: {b[4]}/{b[3]} done, {b[5]} lost" for b in blocks
                            if 0 < b[4] + b[5] < b[3] or (b[5] and b[4] + b[5] == b[3])],
            "tries": kinds, "running": [s["attempt"] for s in state.open_tries()],
            "money": money(plan, state),
            "lane_stops": [f"{r['t']} {r['lane']} ({r['code']}): {r['why']}" for r in state.rows
                           if r.get("event") == "lane_stop"][-10:],
            "busy_nodes": {n: busy_nodes(plan, n) for n in sorted({s["nodes"] for s in plan["lanes"].values()
                                                                    if s.get("nodes")})}}


RESULT_COLUMNS = ("cell", "part", "block", "trip", "setting", "map", "world", "row_label", "model", "repeat", "state",
                  "folder", "attempts", "notes", "plan_sha256", "group", "arm", "level", "episode", "block_state",
                  "tries_left", "status", "charged_usd", "pass", "twin_block", "twin_state")


def cell_result(plan: dict, cell: dict, state: State) -> dict:
    """One cell's line: ``state`` counts (its folder is the one run that counts: a result or the method's own failure,
    never void), void or lost (tried, nothing counts, nothing running: the last try void, or failed for a technical
    reason or lost), running, or not_run (never tried)."""
    tries = state.by_cell.get(cell["id"], [])
    ends = [e for _, e in tries if e is not None]
    real = [e for e in ends if e["kind"] not in ("busy", "refused")]        # a busy or refused try never started
    counted = [e for e in ends if e["kind"] in ("result", "method")]
    st, _ = cell_state(cell, state, plan)
    if counted and not Path(counted[-1].get("folder") or "/nonexistent").is_dir():
        state_, folder, notes = "lost", "", [f"folder_missing={counted[-1].get('folder')}"]   # moved away: never read
    elif counted:
        e = counted[-1]
        w = e.get("watch") or {}
        state_, folder, notes = ("rescore" if w.get("class") == "rescore" else "counts"), e.get("folder") or "", \
            list(w.get("note_codes") or [])
        if e.get("status") not in ("COMPLETED", None):
            notes.append(f"status_{e['status']}")
    elif any(e is None for _, e in tries):
        state_, folder, notes = "running", "", []
    elif st == "parked":                         # class D, waiting for the coordinator's line and rerun-parked
        last = [e for e in real if is_class_d(e)][-1]
        cause = str(last.get("cause") or "not named").replace(";", ",").replace("\n", " ")
        state_, folder, notes = "parked", "", [f"class_d_{last.get('status') or last['kind']}", f"cause={cause}"]
    elif real:
        last = real[-1]                          # the journal's order (start order of the tries)
        folder = ""
        if last["kind"] == "void":
            state_, notes = "void", list((last.get("watch") or {}).get("void_codes") or [])
        else:
            state_, notes = "lost", [f"{last['kind']}_{last.get('status') or 'no_status'}"]
    else:                                        # never started (only busy or refused tries, or none)
        state_, folder, notes = "not_run", "", ([f"{ends[-1]['kind']}_{ends[-1].get('status') or 'no_status'}"]
                                                if ends else [])
    failed = [e for e in ends if e["kind"] in ("technical", "interrupted", "void")]
    left = 0 if counted or st == "lost" else (1 if st == "parked" else
                                              max(0, int(plan["retry"]["technical_max"]) + 1 - len(failed)))
    rec = read_json(Path(folder) / "evaluation" / "episode_record.json") if folder else None
    level = cell["level"]
    if cell.get("world"):
        shown = "M0-" if SILENT_LEVEL.match(level) else ("M0" if level == "L0" else level)
    else:
        shown = "none" if cell["map"] != "shown" else level
    return {"cell": cell["id"], "part": cell.get("part") or PART_OF_SETTING.get(cell["setting"], "main"),
            "block": cell["block"], "trip": cell.get("pair") or cell["trip"], "setting": cell["setting"], "map": shown,
            "world": {None: "", "open": "open", "closure": "blocked"}[cell.get("world")],
            "row_label": ((rec or {}).get("ids") or {}).get("row_label") or "", "model": cell["model"],
            "repeat": cell["repeat"], "state": state_, "folder": folder,
            "attempts": sum(1 for e in ends if e["kind"] not in ("busy", "refused")) + sum(
                1 for _, e in tries if e is None),
            "notes": ";".join(notes), "plan_sha256": plan["_sha256"], "group": cell["group"],
            "arm": cell["condition"], "level": cell["level"], "episode": cell["episode"], "block_state": "",
            "tries_left": left,
            "status": (counted[-1].get("status") or "") if counted else "",
            "charged_usd": round(sum(float(e.get("charged_usd") or 0) for e in ends), 4)}


def block_state(lines: list) -> str:
    """A block's state for the analysis: complete (every cell counts), with_losses (every cell ended, some void or
    lost), cut (the round stopped in it: some cells never ran), running, or not_started."""
    states = [x["state"] for x in lines]
    if all(s == "not_run" for s in states):
        return "not_started"
    if "running" in states or "parked" in states:        # parked: the round is not over for this block
        return "running"
    if "not_run" in states:
        return "cut"
    return "complete" if all(s == "counts" for s in states) else "with_losses"


def results(plan: dict, out: str) -> dict:
    """Write the analysis's one input: a CSV, one line per planned cell in the schedule's order (RESULT_COLUMNS), the
    folder that counts for each, the block's state; the analysis never reads the folder of runs on its own."""
    sched = schedule_of(plan)
    with locked(plan):
        state = State(read_journal(plan))
    lines = [cell_result(plan, c, state) for c in cells_of(sched)]
    by_block = {}
    for x in lines:
        by_block.setdefault(x["block"], []).append(x)
    for b, xs in by_block.items():
        bs = block_state(xs)
        for x in xs:
            x["block_state"] = bs
    for b, xs in by_block.items():              # passes: the other model's half of the same trip (pooled numbers: a
        twins = sched["blocks"][b].get("twins") or []          # trip whose two halves have both ended, README)
        for x in xs:
            x["pass"] = sched["blocks"][b].get("pass") or ""
            x["twin_block"] = ";".join(str(t) for t in twins)
            x["twin_state"] = ";".join(by_block[t][0]["block_state"] for t in twins if t in by_block)
    folders = [os.path.realpath(x["folder"]) for x in lines if x["folder"]]
    if len(folders) != len(set(folders)):
        raise Refused("results: a run folder counts for two cells")
    tmp = Path(out).with_name(Path(out).name + f".{os.getpid()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(lines)
    os.replace(tmp, out)
    count = {}
    for x in lines:
        count[x["state"]] = count.get(x["state"], 0) + 1
    blocks = {}
    for xs in by_block.values():
        blocks[xs[0]["block_state"]] = blocks.get(xs[0]["block_state"], 0) + 1
    by_id = cell_by_id(sched)
    voids = [{"attempt": e["attempt"], "cell": e["cell"], "arm": by_id[e["cell"]]["condition"],
              "model": by_id[e["cell"]]["model"], "folder": e.get("folder") or "",
              "reasons": ";".join((e.get("watch") or {}).get("void_codes") or []),
              "stopped_the_lane": bool((e.get("watch") or {}).get("stop"))}
             for e in state.ends.values() if e.get("kind") == "void" and e["cell"] in by_id]
    vout = Path(out).with_name(Path(out).stem + "_void_tries.csv")
    tmp = vout.with_name(vout.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=("attempt", "cell", "arm", "model", "folder", "reasons", "stopped_the_lane"),
                            lineterminator="\n")
        wr.writeheader()
        wr.writerows(voids)
    os.replace(tmp, vout)
    by_reason, by_arm = {}, {}
    for v in voids:
        by_arm[v["arm"]] = by_arm.get(v["arm"], 0) + 1
        for r in v["reasons"].split(";"):
            if r:
                by_reason[r] = by_reason.get(r, 0) + 1
    return {"file": str(out), "cells": len(lines), "states": count, "blocks": blocks, "void_tries": str(vout),
            "void_by_reason": by_reason, "void_by_arm": by_arm}


# ----- the dry run ------------------------------------------------------------------------------------------------
def old_costs(plan: dict) -> dict:
    """The old round's real cost and time per run by (model, setting, level), with what Part A's a_newsetup.py
    guesses the clean round's set-up changes (``se_usd``: the old mean's standard error; ``shift_low_usd`` and
    ``shift_high_usd``: the set-up's changes to a run's cost, low and high; ``low_usd`` and ``high_usd``: one run's
    guess, the old mean's 95 % interval moved by them). A table without them gives no shift."""
    path = Path(plan["_path"]).parent / plan["money"]["old_costs"]
    table = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            got = {k: float(row[k]) for k in ("mean_usd", "sd_usd", "p90_usd", "mean_wall_s")}
            runs = max(float(row.get("runs") or 1), 1.0)
            for k, default in (("se_usd", got["sd_usd"] / math.sqrt(runs)), ("shift_low_usd", 0.0),
                               ("shift_high_usd", 0.0)):
                got[k] = float(row[k]) if row.get(k) not in (None, "") else default
            got["low_usd"] = got["mean_usd"] - 1.96 * got["se_usd"] + got["shift_low_usd"]
            got["high_usd"] = got["mean_usd"] + 1.96 * got["se_usd"] + got["shift_high_usd"]
            table[(row["model"], row["setting"], row["level"])] = got
    return table


# the old round ran settings U and oracle-pose only: a setting it did not run is priced as the nearest one it did (K
# and ask-where: U's map and words, the start told once or a few questions more); a silent level is L0's map with one
# stretch marked, priced as L0; a closed world by a row of its own when the table has one (``old_cost_row``)
OLD_SETTING = {"K": "U", "oracle-ask-where": "U"}


def price_range(rows: list) -> dict:
    """What a set of runs costs (one table row per run): ``mean``, the old round's real costs; ``old_high``, that plus
    2 sd of the sum (the runs' own spread); the new set-up's ``low``, ``middle`` and ``high``: the old means moved by
    the set-up's low, middle or high shift, less or plus 1.96 times the error of the sum, in which each old mean's
    error counts as one for all its runs and as one with every other condition's (the conditions share the trips:
    the safe side), and the new runs' own spread adds in quadrature."""
    mean = sum(r["mean_usd"] for r in rows)
    var = sum(r["sd_usd"] ** 2 for r in rows)
    err = 1.96 * math.sqrt(sum(r["se_usd"] for r in rows) ** 2 + var)
    low = mean + sum(r["shift_low_usd"] for r in rows)
    high = mean + sum(r["shift_high_usd"] for r in rows)
    return {"runs": len(rows), "mean": mean, "old_high": mean + 2 * math.sqrt(var), "low": low - err,
            "middle": (low + high) / 2, "high": high + err}


def estimate(plan: dict, sched: dict, lanes: int) -> dict:
    table = old_costs(plan)
    rows, secs, missing, per = [], 0.0, set(), {}
    by_group, group_secs = {}, {}
    for c in cells_of(sched):
        row = old_cost_row(table, c)             # the one rule: the set-asides are shares of these same rows
        if row is None:
            missing.add(old_cost_key(c))
            continue
        rows.append(row)
        secs += row["mean_wall_s"]
        per.setdefault((c["model_key"], c["condition"]), []).append(row)
        by_group.setdefault(c["group"], []).append(row)
        group_secs[c["group"]] = group_secs.get(c["group"], 0.0) + row["mean_wall_s"]
    other = float(plan["money"].get("other_expected_usd", 0))
    tot = price_range(rows)
    return {"runs_usd_mean": round(tot["mean"], 2), "runs_usd_high": round(tot["old_high"], 2),
            "runs_usd_low_setup": round(tot["low"], 2), "runs_usd_middle_setup": round(tot["middle"], 2),
            "runs_usd_high_setup": round(tot["high"], 2), "other_usd": other,
            "total_usd_mean": round(max(tot["mean"], tot["middle"]) + other, 2),
            "total_usd_high": round(max(tot["old_high"], tot["high"]) + other, 2),
            "limit_usd": plan["money"]["limit_usd"], "hours_one_lane": round(secs / 3600, 1), "lanes": lanes,
            "hours": round(secs / 3600 / max(lanes, 1), 1), "missing_prices": sorted(map(list, missing)),
            "by_model_condition": {f"{k[0]} {k[1]}": {n: round(v, 2) if n != "runs" else v
                                                      for n, v in price_range(got).items()}
                                   for k, got in sorted(per.items())},
            "by_group": {g: {**{n: round(v, 2) if n != "runs" else v for n, v in price_range(got).items()},
                             "lane_hours": round(group_secs[g] / 3600, 1)} for g, got in by_group.items()}}


def simulate(plan: dict, sched: dict, guess: str, lanes: int, local=None) -> dict:
    """The dry run's play of the round at one guess (low, middle or high): every run costs its cell's guess and takes
    its cell's mean wall time; ``lanes`` lanes take cells by ``next_cell`` itself (the passes, the set-asides, the
    money stop), at a noon before the first model's last day (no quiet time, no date cut). Returns what ran, by group
    and pass, its cost, and the hours (on these lanes) at which the first pass's last run and the last run end."""
    names = (list(plan["lanes"]) * lanes)[:lanes] if plan["lanes"] else [f"lane{i}" for i in range(lanes)]
    names = [f"{n}#{i}" for i, n in enumerate(names)]
    nowhere = str(Path(plan["state_dir"]) / "simulated-lanes-have-no-runs")
    sim = {**plan, "lanes": {n: {**plan["lanes"].get(n.split("#")[0], {}), "runs_dir": nowhere}    # its serves,
                             for n in names}}                                                   # its not_areas
    local = local or dt.datetime(2026, 12, 20, 12, 0)
    base = dt.datetime(2026, 12, 20, 8, 0, tzinfo=dt.timezone.utc)
    first = (plan.get("passes") or [None])[0]
    rows, flight, now_s, free = [], [], 0.0, {n: True for n in names}
    ran, first_end, last_end = {}, 0.0, 0.0
    stamp = lambda sec: (base + dt.timedelta(seconds=sec)).isoformat(timespec="microseconds")
    while True:
        for n in names:
            if not free[n]:
                continue
            cell, rerun_of, try_no = next_cell(sim, sched, State(rows), n, local=local)
            if cell is None:
                continue
            attempt = f"{cell['id']}#{try_no}"
            rows.append({"event": "start", "attempt": attempt, "cell": cell["id"], "lane": n, "t": stamp(now_s),
                         "reserve_usd": float(plan["money"]["reserve_per_run_usd"]), "episode": cell["episode"],
                         "repeat": cell["repeat"]})
            usd, secs = cell["guess_usd"][guess], float(cell["guess_s"])
            flight.append((now_s + secs, n, attempt, cell, usd))
            free[n] = False
        if not flight:
            break
        flight.sort(key=lambda x: x[0])
        end_s, n, attempt, cell, usd = flight.pop(0)
        now_s, free[n] = end_s, True
        rows.append({"event": "end", "attempt": attempt, "cell": cell["id"], "lane": n, "t": stamp(now_s),
                     "kind": "result", "status": "COMPLETED", "charged_usd": round(usd, 4), "folder": None})
        k = (cell["group"], cell.get("pass") or "both")
        got = ran.setdefault(k, {"runs": 0, "usd": 0.0})
        got["runs"], got["usd"] = got["runs"] + 1, got["usd"] + usd
        last_end = now_s
        if cell.get("pass") == first and first is not None:
            first_end = now_s
    planned = {}
    for c in cells_of(sched):
        k = (c["group"], c.get("pass") or "both")
        planned[k] = planned.get(k, 0) + 1
    return {"ran": ran, "planned": planned, "spent": round(sum(x["usd"] for x in ran.values()), 2),
            "first_pass_ends_h": round(first_end / 3600, 1), "ends_h": round(last_end / 3600, 1)}


def schedule_lines(sched: dict) -> list:
    lines = []
    for c in cells_of(sched):
        extra = " ".join(f"{k}={v}" for k, v in c["options"].items())
        if c.get("world_file"):
            extra += f" world={c['world_file']}"
        lines.append(f"{c['block']:4d} {c['pos']:2d}  {c['group']:9s} {c['trip']:15s} {c['condition']:12s} "
                     f"{c['model_key']:6s} r{c['repeat']}  {c['episode']}  {c['setting']}  {extra}")
    return lines


def data_root(plan: dict) -> tuple:
    """(the folder trips and pins are read from, a note): the plan's checkout, or for a dry run before it exists this
    repository (the note says so)."""
    if (Path(plan["checkout"]) / ".git").exists():
        return plan["checkout"], ""
    return str(HERE.parent), f"the checkout {plan['checkout']} is not there yet: trips and pins read from {HERE.parent}"


def dry_run(plan: dict, lanes: int | None, out: str | None) -> int:
    root, note = data_root(plan)
    sched = make_schedule(plan, root)
    lines = schedule_lines(sched)
    if out:
        Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        print("\n".join(lines))
    est = estimate(plan, sched, lanes or len(plan["lanes"]))
    print(f"\nplan {plan['_path']}\nplan sha256 {plan['_sha256']} (the approval files must name it)")
    if note:
        print(note)
    firsts, spans = {}, {}
    for b in sched["blocks"]:
        firsts.setdefault(b["group"], [b["index"], b["index"]])[1] = b["index"]
        spans.setdefault(b["group"], {}).setdefault(b.get("pass"), []).append(b)
    for name, value in (plan.get("choices") or {}).items():
        moved = [f"{a['id']} -> {a['group']}" for a in plan["arms"] if (a.get("_group_rule") or {}).get("by") == name]
        print(f"choice {name} = {value}: {', '.join(moved)}")
    print(f"schedule: {sched['runs']} runs in {len(sched['blocks'])} blocks (seed {plan['seed']}); groups in this order, "
          f"each in blocks of its own, so the money limit cuts the last first"
          + (" (two passes: what is left is played below, by pass; here each group is counted whole, in the plan's "
             "order)" if plan.get("passes") else "") + ":")
    guesses = ("low", "middle", "high")
    limit = float(plan["money"]["limit_usd"])
    spent_before = {k: float(plan["money"].get("other_expected_usd", 0)) for k in guesses}
    for g in plan["groups"]:
        span, price = firsts.get(g["name"]), est["by_group"].get(g["name"])
        text = f"  {g['name']}: " + (f"blocks {span[0]}-{span[1]}" if span else "no arm switched on")
        if span and plan.get("passes"):
            text = f"  {g['name']}: " + ", ".join(
                f"{p} blocks {bs[0]['index']}-{bs[-1]['index']} ({len(bs[0]['cells'])} runs a block)"
                for p, bs in spans[g["name"]].items())
        if span:
            n = span[1] - span[0] + 1
            text += (f" ({price['runs']} runs" + ("" if plan.get("passes") else f", {price['runs'] // n} a block")
                     + f"; trips {g.get('order', 'seeded')}"
                     f"; ${price['mean']:.2f} old, ${price['low']:.2f} / ${price['middle']:.2f} / ${price['high']:.2f} new"
                     f"; {price['lane_hours']} lane-hours)")
        left = {k: limit - spent_before[k] for k in guesses}       # the checks and the groups before it, spent
        text += ("; left when it is reached, at the low / middle / high guess: "
                 + " / ".join(f"${left[k]:.2f}" for k in guesses))
        if g.get("start_if_left_usd") is not None:
            need = float(g["start_if_left_usd"])
            text += (f"; it starts only with ${need:.2f} left: "
                     + " / ".join("starts" if left[k] >= need else "not started" for k in guesses))
        print(text)
        if price:
            for k in guesses:
                spent_before[k] += price[k]
    for name, ts in plan["trip_sets"].items():
        if "closures" in ts:
            try:
                got = trips_of(plan, name, root)
                print(f"trip set {name}: {len(got)} trips of closures {sorted({t['closure'] for t in got})}, in "
                      f"{ts.get('order', 'record')} order" + ("" if ts.get("trip_ids") is not None else
                                                                 "; every usable trip (no trip_ids chosen yet)"))
            except Refused as e:
                print(f"trip set {name}: {e}")
        if ts.get("order_file"):
            problems = order_problems(ts, root)
            print(f"trip set {name}: order as {ts['order_file']['file']} " + ("(checked: the same)" if not problems
                                                                          else f"(NOT CHECKED: {'; '.join(problems)})"))
    print("arms (on: scheduled; off: what switching it on would add), per model: runs, old cost, the new set-up's low, "
          "middle and high:")
    for arm in plan["arms"]:
        on = arm.get("on", True)
        try:
            got = est["by_model_condition"] if on else estimate(
                plan, make_schedule(plan, root, arms=[{**arm, "repeats": max(int(arm.get("repeats", 1)), 1)}]),
                1)["by_model_condition"]
        except Refused as e:
            print(f"  {arm['id']:12s} {arm['group']:9s} {'on ' if on else 'off'}  cannot be scheduled here: {e}")
            continue
        for m in plan["models"]:
            row = got.get(f"{m['key']} {arm['id']}")
            if row:
                print(f"  {arm['id']:12s} {arm['group']:9s} {'on ' if on else 'off'} {m['key']:6s} {row['runs']:4d} runs  "
                      f"${row['mean']:8.2f}  ${row['low']:.2f} / ${row['middle']:.2f} / ${row['high']:.2f}")
    print(f"price, the old round's real costs: runs ${est['runs_usd_mean']:.2f} expected, ${est['runs_usd_high']:.2f} high "
          f"(mean + 2 sd of the sum); the new set-up's guesses ${est['runs_usd_low_setup']:.2f} low, "
          f"${est['runs_usd_middle_setup']:.2f} middle, ${est['runs_usd_high_setup']:.2f} high; other spend "
          f"${est['other_usd']:.2f}; total ${est['total_usd_mean']:.2f} expected, ${est['total_usd_high']:.2f} high; "
          f"limit ${est['limit_usd']}")
    if est["missing_prices"]:
        print(f"  no old cost for: {est['missing_prices']}")
    print(f"time: {est['hours_one_lane']} lane-hours, {est['hours']} h on {est['lanes']} lanes")
    if plan.get("passes"):
        n = lanes or len(plan["lanes"])
        print(f"passes {plan['passes']} (halves alone: {plan.get('halves_alone') or []}), played on {n} lanes at each "
              f"guess (check trips booked as ${float(plan['money'].get('other_expected_usd', 0)):.2f}):")
        for guess in ("low", "middle", "high"):
            sim_plan = plan
            if plan["money"].get("other_expected_usd"):
                sim_plan = {**plan, "money": {**plan["money"], "limit_usd": float(plan["money"]["limit_usd"])
                                              - float(plan["money"]["other_expected_usd"])}}
            got = simulate(sim_plan, sched, guess, n)
            parts = [f"{g}/{p} {got['ran'].get((g, p), {}).get('runs', 0)} of {k} runs "
                     f"${got['ran'].get((g, p), {}).get('usd', 0.0):.2f}" for (g, p), k in got["planned"].items()]
            print(f"  {guess}: " + "; ".join(parts) + f"; spent ${got['spent']:.2f}; {plan['passes'][0]}'s last run "
                  f"ends after {got['first_pass_ends_h']} h, the last run after {got['ends_h']} h on {n} lanes")
    looks = plan["watch"].get("looks")
    lim = (looks or {}).get("limits")
    print("look check (fw-68): " + (
        f"on: {len(looks.get('refs') or {})} reference looks in {looks['folder']}; limits for "
        f"{', '.join(sorted(lim)) if isinstance(lim, dict) and lim else 'no area or trip yet'}" if looks else
        "off: the plan has no watch.looks, so no run's first look is compared with a reference"))
    problems = gate_problems(plan, None)
    print("gates: " + ("all pass" if not problems else "WOULD REFUSE: " + "; ".join(problems)))
    for name, spec in plan["lanes"].items():
        lane_problems = tmpdir_problems(plan, name, root)
        print(f"lane {name}: serves {spec.get('serves', ['any'])}, machine {spec.get('machine')}, results "
              f"{spec['runs_dir']}, TMPDIR {(spec.get('env') or {}).get('TMPDIR')}"
              + (f", not areas {spec['not_areas']} (decision 42)" if spec.get("not_areas") else "")
              + (f", nodes {spec['nodes']} (left out now: {busy_nodes(plan, spec['nodes'])})" if spec.get("nodes")
                 else "")
              + (", its GPU read before each start" if spec.get("local_gpu") else "")
              + (f" (WOULD REFUSE: {'; '.join(lane_problems)})" if lane_problems else "")
              + f"\n  needs: {spec.get('needs', '')}")
    return 0


# ----- command line -----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="clean_round.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("schedule", "dry-run", "status", "results", "stop", "charge", "guard", "lane", "cause",
                 "rerun-parked"):
        p = sub.add_parser(name)
        p.add_argument("plan")
        if name in ("schedule", "dry-run"):
            p.add_argument("--out")
        if name == "results":
            p.add_argument("--out", required=True)
        if name == "dry-run":
            p.add_argument("--lanes", type=int)
        if name in ("stop", "lane", "rerun-parked"):
            p.add_argument("--lane", required=name in ("lane", "rerun-parked"))
        if name == "rerun-parked":
            p.add_argument("--from-lane", help="re-run the parked cells of this other lane, which is down for good "
                                               "(it must not be running), on --lane (the coordinator's word)")
        if name == "cause":
            p.add_argument("--attempt", required=True)
            p.add_argument("--text", required=True)
            p.add_argument("--no-rerun", action="store_true")
        if name in ("charge", "guard"):
            p.add_argument("--label", required=True)
        if name == "charge":
            p.add_argument("--usd", type=float, required=True)
        if name == "guard":
            p.add_argument("--reserve-usd", type=float, required=True)
            p.add_argument("--report")
        if name in ("guard", "lane", "rerun-parked"):
            p.add_argument("--allow-model-calls", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    try:
        if a.cmd in ("guard", "lane", "rerun-parked") and not a.allow_model_calls:
            raise Refused(f"{a.cmd} makes paid model calls: pass --allow-model-calls (the owner's yes); "
                          "dry-run shows what it would do")
        plan = load_plan(a.plan)
        if a.cmd == "schedule":
            sched = make_schedule(plan, data_root(plan)[0])
            if a.out:
                Path(a.out).write_text(json.dumps(sched, indent=1) + "\n", encoding="utf-8")
            print("\n".join(schedule_lines(sched)))
            print(f"{sched['runs']} runs in {len(sched['blocks'])} blocks; plan sha256 {plan['_sha256']}")
            return 0
        if a.cmd == "dry-run":
            return dry_run(plan, a.lanes, a.out)
        if a.cmd == "status":
            print(json.dumps(status(plan), indent=1))
            return 0
        if a.cmd == "results":
            print(json.dumps(results(plan, a.out), indent=1))
            return 0
        if a.cmd == "stop":
            p = Path(plan["state_dir"]) / ("STOP" if not a.lane else f"STOP_{a.lane}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(now() + "\n")
            print(f"wrote {p}: the lane(s) stop after the run in hand; remove it to go on")
            return 0
        if a.cmd == "charge":
            if not math.isfinite(a.usd) or a.usd < 0:
                raise Refused(f"charge: {a.usd} is not a finite amount of zero or more")
            with locked(plan):
                append(plan, {"event": "charge", "label": a.label, "usd": a.usd})
                m = money(plan, State(read_journal(plan)))
            print(f"booked ${a.usd:.2f} ({a.label}); committed ${m['committed']:.2f} of ${m['limit']:.2f}")
            return 0
        if a.cmd == "guard":
            return guard(plan, a.label, a.reserve_usd, a.report, command)
        if a.cmd == "lane":
            return run_lane(plan, a.lane)
        if a.cmd == "cause":
            row = add_cause(plan, a.attempt, a.text, rerun=not a.no_rerun)
            print(f"written: the coordinator's line on {row['attempt']}"
                  + ("; rerun-parked runs its cell once" if row["rerun"] else "; its cell is lost, never run again"))
            return 0
        if a.cmd == "rerun-parked":
            return rerun_parked(plan, a.lane, a.from_lane)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
