"""A BIM floor's added trips (the world ladder's long trips; DECISIONS fw-58): trips a record of the floor gives the
draw beyond its own six slots, each a start node and a goal of the floor's pool, drawn by the floor's own rules (the
draw's row code at the floor's levels, ``episode_draw.given_rows``: the start rule, the edge margin, map2world's own
L*, the zones, the bits; any length class).

THE RECORD (``data/bim/trips_<A>.json``, ``SCHEMA``; framework data, committed; its sha256 is one of the draw's input
keys, ``bim_episodes.pin_keys``)::

    {"schema_version": "mapnav.bim_trips/1", "area": "<A>", "design": "<the decision id and its rule in words>",
     "set": "<the trips' name>", "trips": [{"slot": 7.., "start": "<G* node>", "goal": "<goal id>"}, ...]}

The draw (``bim_episodes``) gives each trip's rows after the floor's own slots, each row naming its record (``trips``:
the record's path and its set). They are added trips, not the floor's own: the rung verdicts do not measure them
(``bim_rungs.measured_rows``: lc's verdicts stay as measured on the floor's own trips), and a re-pin of the episodes
with a request file adds or keeps them (``bim_episodes.repin_problems``). Their goals need approved sentences like
every goal of the floor (O27). A floor gives added trips from this record or from its closure record
(``bim_closures``), never both at once.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional

from .paths import DATA, REPO

SCHEMA = "mapnav.bim_trips/1"
KEYS = ["area", "design", "schema_version", "set", "trips"]
TRIP_KEYS = ["goal", "slot", "start"]


class TripsRefused(ValueError):
    """The floor's trips record cannot serve (a refusal in one line)."""


def record_path(area: str) -> Path:
    return DATA / "bim" / f"trips_{area}.json"


def record_rel(area: str) -> str:
    return record_path(area).relative_to(REPO).as_posix()


def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def record_problems(doc, area: str) -> List[str]:
    """What is wrong with a trips record (empty: nothing): its form (``SCHEMA``'s keys and nothing else, a non-empty
    design and set, at least one trip, each {slot, start, goal}: a whole slot over the draw's six, a start and a goal
    named), its area, each slot given once. The draw checks the rest (``episode_draw.given_rows``: the goal of the
    pool, the start a G* node, the pair a candidate of the floor's rules, each (start, goal) given once)."""
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA:
        return [f"not a {SCHEMA} document"]
    if sorted(doc) != KEYS:
        return [f"it holds {', '.join(KEYS)} and nothing else"]
    if doc["area"] != area:
        return [f"its area is {doc['area']!r}, not {area!r}"]
    out = [f"its {k} is a non-empty text" for k in ("design", "set") if not isinstance(doc[k], str) or not doc[k].strip()]
    trips = doc["trips"]
    if not isinstance(trips, list) or not trips:
        return out + ["its trips are a list of at least one trip"]
    for k, t in enumerate(trips):
        if not (isinstance(t, dict) and sorted(t) == TRIP_KEYS and isinstance(t["slot"], int)
                and not isinstance(t["slot"], bool) and 6 < t["slot"] <= 9999
                and all(isinstance(t[key], str) and t[key] for key in ("start", "goal"))):
            out.append(f"trip {k + 1} is not {{slot: 7-9999, start, goal}}")
    slots = [t.get("slot") for t in trips if isinstance(t, dict)]
    out += [f"slot {v} is given twice" for v in sorted({v for v in slots if slots.count(v) > 1}, key=str)]
    return out


def read_record(area: str) -> Optional[dict]:
    """The floor's trips record, checked (``record_problems``), or None where the floor has none."""
    path = record_path(area)
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise TripsRefused(f"{record_rel(area)}: not JSON ({exc})") from None
    problems = record_problems(doc, area)
    if problems:
        raise TripsRefused(f"{record_rel(area)}: " + "; ".join(problems))
    return doc


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def given_trips(area: str, record: Optional[dict] = None) -> Optional[dict]:
    """The floor's added trips as the draw's given trips (``episode_draw.GIVEN_SCHEMA``), or None where the floor has
    no trips record: each trip's slot, start and goal at the floor's own levels, and its rows' ``trips`` block (the
    record's path and its set)."""
    from .episode_draw import GIVEN_SCHEMA
    record = record if record is not None else read_record(area)
    if record is None:
        return None
    trips = [{"slot": t["slot"], "start": t["start"], "goal": t["goal"], "levels": [],
              "row": {"trips": {"record": record_rel(area), "set": record["set"]}}} for t in record["trips"]]
    return {"schema_version": GIVEN_SCHEMA, "area": area,
            "source": f"{record_rel(area)} ({file_sha256(record_path(area))[:12]})", "trips": trips}
