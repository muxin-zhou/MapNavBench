"""The clean round's trip set and its not-sound marks come from one judgment (clean round W2, 18 Dec 2026). The rule is
in docs/CLEAN_ROUND_TRIP_SET.md, decided by the lead of the repair on 18 Dec 2026: the exact maps (L0, L1) decide, the
sketches (L2 to L4) are described (``OUT_LEVELS``).

The source is the judgment table (``JUDGMENT``: data/clean_round/judgment.json, pinned by tests/test_data_pins.py once
it exists). It holds the final check per trip and level (rules 1, 3 and 6) and each trip's free walk, made on the
store of record's rows. Its header names the code that judged them (``head``), the commits the free walks ran on
(``walks_heads``; none while no walk is judged; each trip names its own walk's, ``walk_commit``), the drawn reader's
texts (``texts``), the store, every area's rows and every area's table of the final check by sha256 (``rows``,
``tables``) and the run's import log. Two things are derived from it, by rule and never by hand:
- ``derived_trip_set``: the trips the main study runs. ``choose`` is the set rule's one implementation;
  analysis/clean_round/cr_goals.py's ``choose`` is this function.
- ``derived_marks``: each area's ``not_sound`` entries. A trip that is not sound gets a mark whose why names the rules
  and levels that put it out. So does every trip of a goal the owner's decisions keep out (``KNOWN_UNSOUND``). A trip
  that passes the rules and whose free walk is not judged yet gets none: no run takes a marked trip, so a mark would
  keep its walk from ever being made (``unjudged_walks`` keeps such a judgment from any paid run).
And one check uses both:
- ``plan_problems`` and ``stale_plan_problems``: the clean round driver's check before any paid run. The plan's list
  (``trip_sets.main.trips``) is held against the derived set, and any difference refuses the run. A listed trip that is
  marked refuses it too, so a hand list can no longer drift unseen. The checkout's manifests must carry exactly the
  derived marks (``marks_problems``), and no trip that passes the rules may lack its free walk (``unjudged_walks``).

The table names the rows it judged (``rows``) by ``judged_rows_sha256``. That is each area's rows file without the
fields the judgment itself puts in a row (``JUDGED_OUT``): the not-sound mark, and the level's rule results
(``RESULTS_FIELD``; no drawing code writes it today, so the rows of record carry none: the results are read from the
judgment). ``rows_problems`` holds a store's rows to it, so a row that
changed after the judgment in anything else is found.

And the code is held to the judgment as the rows are: ``code_problems`` refuses a checkout in which a file that may
decide a walk (``decides_a_walk``: every file but the documents, the tests, the analysis and the round's own scripts)
differs from the commit the tables were made on or from a commit a free walk ran on. The judging program asks it of
the walks, the walks' driver of its own checkout, and the driver's check before a paid run of the pinned commit.

It uses the standard library alone and no package import, so the driver (scripts/clean_round.py) loads this file by
its path from the pinned checkout (``framework/runner/src/mapnav_runner/trip_set.py``).

    python trip_set.py set JUDGMENT            the derived set, each trip with its why
    python trip_set.py marks JUDGMENT          the derived not_sound entries of the six manifests, of a final
                                               judgment (the final draw); with --second-draw, of a judgment that
                                               judges no walk yet (the second draw: the marks the rules alone ask
                                               for). A judgment with some walks judged and some not gives none.
    python trip_set.py check CHECKOUT PLAN     the driver's check of PLAN's main trips against CHECKOUT's table
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

JUDGMENT = "data/clean_round/judgment.json"
JUDGMENT_SCHEMA = "mapnav.clean_round_judgment/2"
MANIFEST = "data/mapladder/area_ml{area}.json"
AREAS = ("BUDAPEST1", "T1", "D", "I13", "I24", "I36")
LEVELS = ("L0", "L1", "L2", "L3", "L4")
RULES = ("rule1", "rule3", "rule6")
# The levels on which a rule's failure puts the trip out: the exact maps, where one point of the map is one place on
# the ground (the page: the exact maps decide, the sketches are described). On L2 to L4 a failure is a row property:
# the trip stays, and none of its cells is left out of a run or of a number.
EXACT_LEVELS = ("L0", "L1")
OUT_LEVELS = {"rule1": EXACT_LEVELS, "rule3": EXACT_LEVELS, "rule6": EXACT_LEVELS}
RESULTS = {"rule1": ("ok", "fail"), "rule3": ("ok", "fail"), "rule6": ("ok", "fail", "n/a")}   # n/a: outdoors
FREE_WALK = ("arrived", "failed")
PER_GOAL_MAX = 2
DRAFT_SLOTS = {"BUDAPEST1": (1, 6), "I13": (1, 6), "T1": (7, 12), "D": (7, 12), "I24": (7, 12), "I36": (7, 12)}
KNOWN_UNSOUND = {"T1-0001": "its goal is a hub goal that failed O97's first test (DECISIONS O110)"}
TRIP_ID = re.compile(r"^([A-Z][A-Z0-9]*)-(\d{4})$")
GOAL_KEY = re.compile(r"^([A-Z][A-Z0-9]*)-G(\d+)$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{8,40}$")
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
HEADER = ("schema", "head", "walks_heads", "texts", "store", "rows", "tables", "import_log", "decision", "trips")
NOT_SOUND = "not_sound"            # a row's mark, which the draw copies from its manifest (episode_draw.NOT_SOUND)
RESULTS_FIELD = "text_rules"       # a row's rule results on its level, where a row carries them (none does today)
JUDGED_OUT = (NOT_SOUND, RESULTS_FIELD)       # what the judgment itself puts in a row: not part of the rows it judged
ROWS_FILE = "area_ml{area}/truth/episodes/test/episodes.jsonl"      # an area's rows in a sealed areas folder
TRIP_KEYS = ("free_walk", "goal", "levels", "walk_commit")


def area(trip: str) -> str:
    return trip.split("-")[0]


def slot(trip: str) -> int:
    return int(trip.rsplit("-", 1)[1])


def is_draft(trip: str) -> bool:
    lo, hi = DRAFT_SLOTS.get(area(trip), (1, 0))
    return lo <= slot(trip) <= hi


def choose(labels: Mapping[str, str], sound: Mapping[str, bool], per_goal: int = PER_GOAL_MAX) -> Dict[str, str]:
    """Return {trip: why} for every slot of ``labels`` ({trip: goal}), by the set rule. Each why is "in: ..." or
    "out: ...".
    1. The candidates are the trips draft's 36 (``DRAFT_SLOTS``).
    2. A trip is in when it is sound.
    3. At most ``per_goal`` trips per goal, lowest slots first.
    4. A sound goal that no sound draft trip reaches gets one trip of the framework's own draw: its lowest sound slot.
    5. The goal of a ``KNOWN_UNSOUND`` trip stays out.
    ``sound``: {trip: True when the judgment finds it sound}; a trip it does not name is not sound."""
    key = {t: (area(t), lab) for t, lab in labels.items()}
    unsound = {key[t]: why for t, why in KNOWN_UNSOUND.items() if t in key}
    trips = sorted(key, key=lambda t: (area(t), slot(t)))
    out: Dict[str, str] = {}
    reached: Dict[tuple, list] = {}
    for t in trips:
        if not is_draft(t):
            continue
        if key[t] in unsound:
            out[t] = f"out: a draft trip; {unsound[key[t]]}"
        elif sound.get(t) is not True:
            out[t] = "out: a draft trip, not sound"
        else:
            reached.setdefault(key[t], []).append(t)
            n = len(reached[key[t]])
            out[t] = ("in: a sound draft trip" if n <= per_goal else
                      f"out: sound draft trip {n} of its goal (at most {per_goal}, lowest slots first)")
    added: Dict[tuple, str] = {}
    for t in trips:
        if is_draft(t):
            continue
        if key[t] in unsound:
            out[t] = f"out: own draw; {unsound[key[t]]}"
        elif key[t] in reached:
            out[t] = "out: own draw; a sound draft trip reaches its goal"
        elif sound.get(t) is not True:
            out[t] = "out: own draw, not sound"
        elif key[t] in added:
            out[t] = f"out: own draw; its goal has its trip ({added[key[t]]}, a lower sound slot)"
        else:
            added[key[t]] = t
            out[t] = "in: own draw, the lowest sound slot of a sound goal no sound draft trip reaches"
    return out


def rules_verdict(levels: Mapping[str, Mapping[str, str]]) -> Tuple[bool, str]:
    """(sound by the rules, why) of one trip from its levels' results. A rule that fails on one of its ``OUT_LEVELS``
    puts the trip out. The why names every such rule with its levels, e.g. "rule 3 fails on L0, L1"."""
    out = []
    for rule in RULES:
        bad = [L for L in OUT_LEVELS[rule] if (levels.get(L) or {}).get(rule) == "fail"]
        if bad:
            out.append(f"rule {rule[-1]} fails on {', '.join(bad)}")
    return (not out, "; ".join(out) if out else "rules 1, 3 and 6 hold where they put a trip out")


def trip_sound(trip_doc: Mapping) -> Tuple[bool, str]:
    """(sound, why) of one trip of the judgment: by the rules, and a free walk that arrived."""
    ok, why = rules_verdict(trip_doc["levels"])
    if not ok:
        return False, why
    walk = trip_doc.get("free_walk")
    if walk != "arrived":
        return False, "its free walk " + ("did not arrive" if walk == "failed" else "is not judged")
    return True, why


def judgment_problems(doc) -> List[str]:
    """What is wrong with a judgment table (``JUDGMENT_SCHEMA``). Every key of the header must be present: ``head``
    and ``texts`` are commits, ``walks_heads`` lists the commits the free walks ran on (sorted, each once; empty
    only while no trip has a walk), ``store`` names the store, ``rows`` gives every area's rows file and ``tables``
    every area's table of the final check by sha256, and ``import_log`` is the sha256 of the judging run's import
    log. Every trip of the six areas has its goal key, all five levels with the three rules' results, its free walk
    ("arrived", "failed" or null: not judged) and the commit that walk ran on (``walk_commit``: a full commit id,
    null without a walk). The goal keys are numbered in the order of each goal's lowest slot (I24-G2: the second of
    I24's goals)."""
    if not isinstance(doc, dict):
        return ["the judgment table is not a JSON object"]
    out = [f"the judgment table lacks {k}" for k in HEADER if k not in doc]
    out += [f"the judgment table has an unknown key {k}" for k in sorted(set(doc) - set(HEADER))]
    if out:
        return out
    if doc["schema"] != JUDGMENT_SCHEMA:
        out.append(f"schema must be {JUDGMENT_SCHEMA}")
    for k in ("head", "texts"):
        if not (isinstance(doc[k], str) and COMMIT.match(doc[k])):
            out.append(f"{k} must be a commit (8 to 40 hex digits)")
    if not (isinstance(doc["store"], str) and doc["store"].strip()):
        out.append("store must name the store the rows were judged in")
    heads = doc["walks_heads"]
    if not (isinstance(heads, list) and all(isinstance(c, str) and FULL_COMMIT.match(c) for c in heads)
            and heads == sorted(set(heads))):
        out.append("walks_heads must list the commits the free walks ran on (full ids, sorted, each once)")
    for k, what in (("rows", "rows file"), ("tables", "table of the final check")):
        named = doc[k]
        if not (isinstance(named, dict) and sorted(named) == sorted(f"ml{a}" for a in AREAS)
                and all(isinstance(v, str) and HEX64.match(v) for v in named.values())):
            out.append(f"{k} must give each of the six areas' {what} by its sha256 (ml<AREA>: 64 hex digits)")
    if not (isinstance(doc["import_log"], str) and HEX64.match(doc["import_log"])):
        out.append("import_log must be the sha256 of the judging run's import log")
    if not (isinstance(doc["decision"], str) and doc["decision"].strip()):
        out.append("decision must say who chose the rule")
    trips = doc["trips"]
    if not isinstance(trips, dict) or not trips:
        return out + ["trips must be an object of trip ids"]
    for a in AREAS:                               # every slot of each area, from 1 without a gap: the own-draw rule
        mine = sorted((t for t in trips if TRIP_ID.match(t) and area(t) == a), key=slot)   # needs a goal's every trip
        if [slot(t) for t in mine] != list(range(1, len(mine) + 1)) or not mine:
            out.append(f"trips must hold every slot of {a} from 1 without a gap")
        first: Dict[str, int] = {}
        for t in mine:
            if isinstance(trips[t], dict):
                first.setdefault(str(trips[t].get("goal")), slot(t))
        if sorted(first, key=first.get) != [f"{a}-G{i}" for i in range(1, len(first) + 1)]:
            out.append(f"{a}: the goal keys must be {a}-G1, {a}-G2, ... in the order of each goal's lowest slot")
    for t, td in sorted(trips.items()):
        m = TRIP_ID.match(t)
        if not m or m.group(1) not in AREAS:
            out.append(f"{t}: not a trip id of the six areas")
            continue
        if not isinstance(td, dict) or sorted(td) != list(TRIP_KEYS):
            out.append(f"{t}: must hold exactly {', '.join(TRIP_KEYS)}")
            continue
        g = GOAL_KEY.match(str(td["goal"]))
        if not g or g.group(1) != m.group(1):
            out.append(f"{t}: goal must be an anonymous key of its area ({m.group(1)}-G<n>)")
        if td["free_walk"] not in (*FREE_WALK, None):
            out.append(f"{t}: free_walk must be one of {', '.join(FREE_WALK)} or null")
        walked, commit = td["free_walk"] is not None, td["walk_commit"]
        named = isinstance(commit, str) and bool(FULL_COMMIT.match(commit))
        if walked != named or (not walked and commit is not None):
            out.append(f"{t}: walk_commit must be the full commit id its free walk ran on, and null without a walk")
        lv = td["levels"]
        if not isinstance(lv, dict) or sorted(lv) != list(LEVELS):
            out.append(f"{t}: levels must be {', '.join(LEVELS)}")
            continue
        for L in LEVELS:
            r = lv[L]
            if not isinstance(r, dict) or sorted(r) != list(RULES) or any(r[k] not in RESULTS[k] for k in RULES):
                out.append(f"{t} {L}: must give " + "; ".join(f"{k} one of {'/'.join(RESULTS[k])}" for k in RULES))
    named = sorted({td["walk_commit"] for td in trips.values() if isinstance(td, dict)
                    and isinstance(td.get("walk_commit"), str)})
    if isinstance(heads, list) and heads != named and not out:
        out.append("walks_heads must be exactly the commits the trips' walks name (walk_commit)")
    return out


def _checked(doc) -> dict:
    problems = judgment_problems(doc)
    if problems:
        raise ValueError("the judgment table is refused: " + "; ".join(problems))
    return doc


def trip_reasons(doc) -> Dict[str, str]:
    """{trip: why} of every trip of the judgment by the set rule (``choose``)."""
    doc = _checked(doc)
    labels = {t: td["goal"] for t, td in doc["trips"].items()}
    sound = {t: trip_sound(td)[0] for t, td in doc["trips"].items()}
    return choose(labels, sound)


def derived_trip_set(doc) -> List[str]:
    """The trips the main study runs, derived from the judgment by the set rule: sorted by area and slot."""
    why = trip_reasons(doc)
    return sorted((t for t, w in why.items() if w.startswith("in")), key=lambda t: (area(t), slot(t)))


def derived_marks(doc) -> Dict[str, List[dict]]:
    """{area: its manifest's ``not_sound`` entries}, derived from the judgment. A trip that is not sound gets a mark
    whose why names what put it out. So does every trip of a goal that a ``KNOWN_UNSOUND`` trip keeps out. A trip that
    passes the rules and whose free walk is not judged yet (``unjudged_walks``) gets none: its walk can only be made
    while it is unmarked, and the final judgment marks it if that walk fails. Every area of the six is present; an
    area with no such trip has []."""
    doc = _checked(doc)
    goal_of = {t: td["goal"] for t, td in doc["trips"].items()}
    kept_out = goals_kept_out(doc)
    out: Dict[str, List[dict]] = {a: [] for a in AREAS}
    waiting = set(unjudged_walks(doc))           # pass the rules, not walked yet: neither sound nor shown unsound
    for t in sorted(doc["trips"], key=lambda t: (area(t), slot(t))):
        ok, why = trip_sound(doc["trips"][t])
        if goal_of[t] in kept_out:
            ok, why = False, kept_out[goal_of[t]]
        elif t in waiting:
            continue
        if not ok:
            out[area(t)].append({"slot": slot(t), "why": f"{why} (the clean round's final judgment)",
                                 "decision": doc["decision"]})
    return out


def derived_marked(doc) -> Set[str]:
    """The trips ``derived_marks`` marks, by trip id."""
    return {f"{a}-{int(e['slot']):04d}" for a, entries in derived_marks(doc).items() for e in entries}


def marks_problems(doc, marked: Iterable[str]) -> List[str]:
    """Why a checkout's manifests do not carry the judgment's marks. ``marked`` (``manifest_marks``) must be exactly
    the trips the judgment marks (``derived_marked``): a mark set by hand, or one the second draw did not set, is
    found. The rule is the page's (docs/CLEAN_ROUND_TRIP_SET.md, "The marks")."""
    derived, marked = derived_marked(doc), set(marked)
    out = []
    for said, trips in (("the manifests mark trips the judgment does not mark", marked - derived),
                        ("the judgment marks trips the manifests do not mark", derived - marked)):
        if trips:
            out.append(f"{said}: {', '.join(sorted(trips, key=lambda t: (area(t), slot(t))))}")
    return out


def goals_kept_out(doc) -> Dict[str, str]:
    """{goal: why} of the goals a ``KNOWN_UNSOUND`` trip keeps out, by the judgment's own goal keys."""
    goal_of = {t: td["goal"] for t, td in doc["trips"].items()}
    return {goal_of[t]: why for t, why in KNOWN_UNSOUND.items() if t in goal_of}


def unjudged_walks(doc) -> List[str]:
    """The trips that pass the rules and whose free walk is not judged (null), sorted. A final judgment has none: such
    a trip is neither sound nor shown unsound. A trip the rules put out needs no walk. Nor does a trip of a goal kept
    out (``goals_kept_out``): ``derived_marks`` marks it whatever its rules say, a marked trip is never walked, and a
    judgment that waited for its walk could never become final (the second reviewer's note 92)."""
    doc = _checked(doc)
    kept_out = goals_kept_out(doc)
    return sorted((t for t, td in doc["trips"].items()
                   if rules_verdict(td["levels"])[0] and td["free_walk"] is None and td["goal"] not in kept_out),
                  key=lambda t: (area(t), slot(t)))


def manifest_marks(root) -> Set[str]:
    """The trips each of the six areas' manifests in a checkout marks not sound (``not_sound``), by trip id."""
    out = set()
    for a in AREAS:
        doc = json.loads((Path(root) / MANIFEST.format(area=a)).read_text(encoding="utf-8"))
        out |= {f"{a}-{int(e['slot']):04d}" for e in doc.get("not_sound") or []}
    return out


def plan_problems(plan_trips: Sequence[str], doc, marked: Iterable[str] = ()) -> List[str]:
    """Why a plan's list of trips (``trip_sets.main.trips``) may not run: an empty list is fine. The list must be the
    set derived from the judgment, each trip once. Order is free: the analysis plan orders it. No listed trip may be
    marked (``marked``: the trips the pinned manifests mark not sound)."""
    problems = judgment_problems(doc)
    if problems:
        return ["the judgment table is refused: " + "; ".join(problems)]
    listed = list(plan_trips)
    out = []
    twice = sorted({t for t in listed if listed.count(t) > 1})
    if twice:
        out.append(f"the plan lists trips more than once: {', '.join(twice)}")
    derived = set(derived_trip_set(doc))
    extra = sorted(set(listed) - derived, key=lambda t: (area(t), slot(t)))
    missing = sorted(derived - set(listed), key=lambda t: (area(t), slot(t)))
    if extra:
        why = trip_reasons(doc)
        out.append("the plan lists trips the judgment does not put in: "
                   + ", ".join(f"{t} ({why.get(t, 'not in the judgment')})" for t in extra))
    if missing:
        out.append(f"the judgment puts in trips the plan does not list: {', '.join(missing)}")
    bad = sorted(set(listed) & set(marked), key=lambda t: (area(t), slot(t)))
    if bad:
        out.append(f"the plan lists trips their area's manifest marks not sound: {', '.join(bad)}")
    return out


def stale_plan_problems(root, plan_trips: Sequence[str]) -> List[str]:
    """``plan_problems`` against the checkout ``root``'s pinned judgment table and manifests. A checkout without the
    table has no derived set, so its plan may not run. Nor may it run on a judgment that is not final
    (``unjudged_walks``), or from manifests whose marks are not the derived ones (``marks_problems``)."""
    path = Path(root) / JUDGMENT
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [f"no judgment table in {root} ({JUDGMENT}): the trip set cannot be derived"]
    except (OSError, ValueError) as exc:
        return [f"the judgment table {path} cannot be read: {exc}"]
    marked = manifest_marks(root)
    out = plan_problems(plan_trips, doc, marked)
    if judgment_problems(doc):
        return out
    walks = unjudged_walks(doc)
    if walks:
        out.append(f"the judgment is not final: {len(walks)} of the trips that pass the rules have no free walk "
                   f"({', '.join(walks[:6])}{', ...' if len(walks) > 6 else ''})")
    return out + marks_problems(doc, marked)


def rows_of(data: bytes) -> List[dict]:
    """The rows of an episodes file, split at "\\n" only as ``mapnav_eval.jsonl.jsonl_lines`` splits (a row's text may
    hold U+2028 and the like raw, where ``splitlines`` would cut it; MAINTAINING 3.18), blank lines skipped. The
    split is written out here, so that the module needs no package import."""
    lines = data.decode("utf-8").split("\n")
    return [json.loads(line[:-1] if line.endswith("\r") else line) for line in lines if line.strip()]


def judged_rows_sha256(data: bytes) -> str:
    """The sha256 the judgment names an area's rows by. Take the episodes file's rows without the fields the judgment
    itself puts in (``JUDGED_OUT``) and write them as the draw does (episode_draw.rows_bytes): one row per line, keys
    sorted. A rows file without those fields hashes to its own sha256."""
    rows = rows_of(data)
    body = "".join(json.dumps({k: v for k, v in r.items() if k not in JUDGED_OUT}, sort_keys=True,
                              ensure_ascii=False) + "\n" for r in rows)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def mark_sound_cells(doc) -> Set[Tuple[str, str]]:
    """The (trip, level) cells on which rule 1 is ok: the analysis' subset "the mark is sound" (the page)."""
    doc = _checked(doc)
    return {(t, L) for t, td in doc["trips"].items() for L in LEVELS if td["levels"][L]["rule1"] == "ok"}


def strict_trips(doc) -> List[str]:
    """The trips on which rule 1 is ok on all five levels, sorted: the analysis' strict subset (the page)."""
    cells = mark_sound_cells(doc)
    return sorted((t for t in doc["trips"] if all((t, L) in cells for L in LEVELS)),
                  key=lambda t: (area(t), slot(t)))


def level_results(doc) -> Dict[Tuple[str, str], dict]:
    """{(trip, level): the level's rule results}: what a row that carries them (``RESULTS_FIELD``) must carry."""
    doc = _checked(doc)
    return {(t, L): {k: td["levels"][L][k] for k in RULES} for t, td in doc["trips"].items() for L in LEVELS}


def rows_problems(doc, store) -> List[str]:
    """Why the rows in ``store`` (a sealed areas folder) are not the rows the judgment judged. Each of the six areas'
    rows files must hash (``judged_rows_sha256``) to the judgment's ``rows``. A row that carries the rule results
    (``RESULTS_FIELD``) must carry the judgment's results for its trip and level."""
    problems = judgment_problems(doc)
    if problems:
        return ["the judgment table is refused: " + "; ".join(problems)]
    want = level_results(doc)
    out = []
    for a in AREAS:
        path = Path(store) / ROWS_FILE.format(area=a)
        try:
            data = path.read_bytes()
        except OSError as exc:
            out.append(f"ml{a}: its rows cannot be read ({exc})")
            continue
        got, named = judged_rows_sha256(data), doc["rows"][f"ml{a}"]
        if got != named:
            out.append(f"ml{a}: the store's rows are not the rows the judgment names (sha256 {got[:12]} without "
                       f"{' and '.join(JUDGED_OUT)}, the judgment names {named[:12]})")
        for r in rows_of(data):
            if RESULTS_FIELD in r:
                key = (f"{a}-{int(r['slot']):04d}", r.get("map_level"))
                if r[RESULTS_FIELD] != want.get(key):
                    out.append(f"{key[0]} {key[1]}: its row's {RESULTS_FIELD} are not the judgment's")
    return out


# ----- the code a judgment judged ------------------------------------------------------------------------------------
# What may differ between the commit a free walk ran on, the tables' commit and the commit a run of the round is made
# on. Every other file of the checkout decides a walk. The first form of this guard listed the files that do (the
# walker, the runner's side that prepares its run, the simulator and the body, the arrival test), and the second
# reviewer found files it missed twice (its notes 90 and 92: a path that named nothing, then the scorer's
# configuration and zones, the spawn, the truth loaders, the body's card, the lock file). A list of what matters is
# never whole, so the guard is turned round: nothing may differ but
# - the documents: docs/, a top-level .md, a README.md or CHANGELOG.md outside the source trees (src/);
# - the tests: tests/, a package's tests/ folder outside its source tree, the top-level conftest.py;
# - the analysis and the clean round's own scripts, plan and pinned judgment (analysis/, scripts/clean_round*,
#   data/clean_round/), which no walk reads or runs;
# - in an area's manifest, the pin of its rows and its not-sound marks (``MANIFEST_FREE``): the judgment sets them
#   through the second draw, and the rows a walk read are held apart by the judgment's ``rows``.
# No exception is made for a change that "cannot matter" (a comment): the tables and the walks are made again. So the
# official walks are made last, on the pinned state.
AFTER_WALK = ("docs/", "tests/", "analysis/", "data/clean_round/", "scripts/clean_round")
AFTER_WALK_NAMES = ("README.md", "CHANGELOG.md")
AFTER_WALK_TOP = ("conftest.py",)
MANIFEST_PATH = re.compile(r"data/mapladder/area_ml[A-Za-z0-9]+\.json")
MANIFEST_FREE = ("not_sound",)                      # a manifest's key the judgment itself sets: its marks
EPISODES_FREE = ("sha256",)                         # and, in its rows' pin, the file's hash (a row carries its mark)


def decides_a_walk(path: str) -> bool:
    """Whether a difference in the checkout's file ``path`` puts a free walk out: every file does, but the documents,
    the tests, the analysis and the clean round's own scripts, plan and judgment (``AFTER_WALK`` and its notes). An
    area's manifest is judged by its keys (``manifest_moved``), not here."""
    name = path.rsplit("/", 1)[-1]
    top = "/" not in path
    in_src = "/src/" in f"/{path}"                  # a source tree's file is read or run, whatever its name
    return not (path.startswith(AFTER_WALK) or (not in_src and ("/tests/" in path or name in AFTER_WALK_NAMES))
                or (top and (path.endswith(".md") or path in AFTER_WALK_TOP)))


def _git(root, *args: str) -> Tuple[int, str]:
    """(exit code, output) of git in the checkout ``root``; (-1, "") where git cannot be started. Replace refs are
    switched off (GIT_NO_REPLACE_OBJECTS): a commit is read as it is, never as a local ``git replace`` says it is
    (with one, a commit the tables were made on could be shown with a later change inside, and no file would differ)."""
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"})
    except OSError:
        return -1, ""
    return done.returncode, done.stdout


def hidden_files(root) -> List[str]:
    """The tracked files of the checkout ``root`` that git's status does not watch: marked skip-worktree or
    assume-unchanged (``git ls-files -v``: the tag ``S``, or a lower-case one). Such a file may differ on disk from
    its commit while the status is empty, so a checkout with one cannot be held to a commit: the seal of a
    comparison run (``episode.worktree_state``), the free runs' driver and ``code_problems`` refuse it. Raises
    ValueError where git cannot list the files."""
    rc, text = _git(root, "ls-files", "-v")
    if rc != 0:
        raise ValueError(f"git cannot list the files of {root}")
    return sorted(line[2:] for line in text.split("\n") if len(line) > 2 and (line[0] == "S" or line[0].islower()))


def manifest_moved(root, path: str, a: str, b: str) -> List[str]:
    """The keys in which an area's manifest differs between the commits ``a`` and ``b`` of the checkout ``root``, but
    for what the judgment itself sets: its marks (``MANIFEST_FREE``) and, inside the rows' pin ``episodes``, the rows
    file's hash (``EPISODES_FREE``; any other key of the pin is named as ``episodes.<key>``). The hash is free because
    a row carries its mark; that the rows walked are the rows judged is held by each walk's own ``rows_sha256``, not
    here. ["the whole file"] for a manifest that one of the two does not hold or that is no JSON object there."""
    docs = []
    for c in (a, b):
        rc, text = _git(root, "show", f"{c}:{path}")
        try:
            docs.append(json.loads(text) if rc == 0 else None)
        except ValueError:
            docs.append(None)
    if not all(isinstance(d, dict) for d in docs):
        return ["the whole file"]
    def moved(x, y) -> bool:              # by the JSON text, not by Python's ==, for which 7 is 7.0 and 1 is True
        return json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True)
    out = [k for k in set(docs[0]) | set(docs[1])
           if k not in MANIFEST_FREE + ("episodes",) and moved(docs[0].get(k, None), docs[1].get(k, None))]
    pins = [d.get("episodes") for d in docs]
    if moved(pins[0], pins[1]):
        if all(isinstance(e, dict) for e in pins):
            out += [f"episodes.{k}" for k in set(pins[0]) | set(pins[1])
                    if k not in EPISODES_FREE and moved(pins[0].get(k, None), pins[1].get(k, None))]
        else:
            out.append("episodes")
    return sorted(out)


def one_history(root, a: str, b: str) -> bool:
    """Whether one of the commits ``a`` and ``b`` is the other or lies in its history, in the checkout ``root``. False
    also where the checkout does not hold one of them."""
    return any(_git(root, "merge-base", "--is-ancestor", x, y)[0] == 0 for x, y in ((a, b), (b, a)))


def changed_between(root, a: str, b: str) -> Tuple[List[str], List[str]]:
    """(every file that differs between the commits ``a`` and ``b`` of the checkout ``root``, those of them that may
    decide a walk): a file that ``decides_a_walk``, and an area's manifest that moved in more than its rows' pin and
    its marks (``manifest_moved``), named with the keys that moved. Raises ValueError where git cannot compare the
    two (ask ``one_history`` first)."""
    rc, text = _git(root, "diff", "--no-renames", "--name-only", a, b)
    if rc != 0:
        raise ValueError(f"git cannot compare {a[:12]} and {b[:12]} in {root}")
    changed = [f for f in text.split("\n") if f.strip()]
    own = []
    for f in changed:
        if MANIFEST_PATH.fullmatch(f):
            keys = manifest_moved(root, f, a, b)
            own += [f"{f} ({', '.join(keys)})"] if keys else []
        elif decides_a_walk(f):
            own.append(f)
    return changed, own


def code_problems(doc, root) -> List[str]:
    """Why the checkout ``root`` does not hold the code the judgment judged. Its commit must be of one history with
    the tables' commit (``head``) and with every commit a free walk ran on (``walks_heads``), and no file that may
    decide a walk may differ between it and any of them (``changed_between``). Without this a file of the method,
    the scorer or the told position could change after the final judgment and a paid run would start on trips that
    other code had judged; the page's rule ("the tables and the walks are made again") was kept by hand alone until
    19 Dec 2026. A checkout that is no git clone, or that does not hold one of the commits, is refused: the code
    cannot be held there. So is one with a tracked file that git's status does not watch (``hidden_files``): its
    files cannot be held to its commit."""
    problems = judgment_problems(doc)
    if problems:
        return ["the judgment table is refused: " + "; ".join(problems)]
    rc, here = _git(root, "rev-parse", "HEAD")
    here = here.strip()
    if rc != 0 or not here:
        return [f"{root} is no git checkout: its code cannot be held to the judgment's"]
    out = []
    try:
        hidden = hidden_files(root)
    except ValueError as exc:
        return [f"{exc}: its code cannot be held to the judgment's"]
    if hidden:
        more = f", and {len(hidden) - 6} more" if len(hidden) > 6 else ""
        out.append(f"{len(hidden)} tracked file(s) are hidden from git's status (skip-worktree or assume-unchanged: "
                   f"{', '.join(hidden[:6])}{more}): the checkout's files cannot be held to its commit")
    for said, c in [("the commit the tables were made on", doc["head"])] + \
            [("a commit a free walk ran on", c) for c in doc["walks_heads"] if c != doc["head"]]:
        if not one_history(root, c, here):
            out.append(f"{said} ({c[:12]}) and the checkout's commit ({here[:12]}) are not of one history, or the "
                       "checkout does not hold it")
            continue
        own = changed_between(root, c, here)[1]
        if own:
            more = f", and {len(own) - 12} more" if len(own) > 12 else ""
            out.append(f"files that may decide a walk differ between {said} ({c[:12]}) and the checkout's commit "
                       f"({here[:12]}): {', '.join(own[:12])}{more}: the tables and the walks are made again")
    return out


def main(argv: Sequence[str] = None) -> int:
    ap = argparse.ArgumentParser(description="The clean round's trip set and its not-sound marks, derived from the "
                                             "judgment table (docs/CLEAN_ROUND_TRIP_SET.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("set", "marks"):
        sub.add_parser(name).add_argument("judgment", type=Path)
    sub.choices["marks"].add_argument("--second-draw", action="store_true",
                                      help="the marks of a judgment that judges no walk yet (the second draw: the "
                                           "marks the rules alone ask for); without it the judgment must be final")
    ck = sub.add_parser("check")
    ck.add_argument("checkout", type=Path)
    ck.add_argument("plan", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        plan = json.loads(a.plan.read_text(encoding="utf-8"))
        problems = stale_plan_problems(a.checkout, plan["trip_sets"]["main"]["trips"])
        print("\n".join(problems) if problems else "the plan's main trips are the set the judgment derives")
        return 1 if problems else 0
    doc = json.loads(a.judgment.read_text(encoding="utf-8"))
    if a.cmd == "set":
        why = trip_reasons(doc)
        for t in sorted(why, key=lambda t: (area(t), slot(t))):
            print(f"{t}\t{why[t]}")
        print(f"in: {len(derived_trip_set(doc))} trips")
    else:
        def few(trips):
            return ", ".join(trips[:6]) + (f", and {len(trips) - 6} more" if len(trips) > 6 else "")
        waiting = unjudged_walks(doc)        # a final judgment has none: the marks of the final draw come from one
        judged = sorted((t for t, td in doc["trips"].items() if td["free_walk"] is not None),
                        key=lambda t: (area(t), slot(t)))
        if a.second_draw and judged:
            print(f"the judgment {a.judgment} judges {len(judged)} free walks ({few(judged)}): the marks of the second "
                  "draw come from a judgment that judges no walk yet, and those of the final draw from a final "
                  "judgment, without --second-draw: no marks are derived from it", file=sys.stderr)
            return 1
        if waiting and not a.second_draw:
            print(f"the judgment {a.judgment} is not final: {len(waiting)} trips that pass the rules have no judged "
                  f"free walk ({few(waiting)}): no marks are derived from it (the marks of the second draw, from a "
                  "judgment that judges no walk yet, are printed with --second-draw)", file=sys.stderr)
            return 1
        print(json.dumps(derived_marks(doc), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
