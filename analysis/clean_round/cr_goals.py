"""The clean round's trips and goals: the goal of each trip (``goals.csv``), the trip set by the goal-coverage rule,
and the order of the main study's blocks (``trip_order.csv``). Trip ids and goal keys only: a goal is named by its
first trip id, so no label id reaches a table.

    python analysis/clean_round/cr_goals.py w2 W2_ROWS.csv [--trips trip_order.csv] [--out goals.csv]
    python analysis/clean_round/cr_goals.py choose W2_ROWS.csv --sound W2_TRIPS60.csv --out-dir DIR
    python analysis/clean_round/cr_goals.py choose --judgment data/clean_round/judgment.json --out-dir DIR
    python analysis/clean_round/cr_goals.py order GOALS.csv [--out trip_order.csv] [--seed 20261218]
    python analysis/clean_round/cr_goals.py labels TRIP_LABELS.csv [--out goals.csv]

``w2``: the goals of the plan's trips (default: those of ``trip_order.csv``) from W2's final rows
(``reports/W2/trips_changed.csv``: ``trip`` and ``goal_new``, the goal's label id after W2's repair). Trips of one
area with one label id share a goal. ``labels`` does the same from a plain (``trip``, ``label_id``) table.

``choose``: the trip set by the coordinator's rule of 18 Dec 2026 (after Gemini's note 25), fixed before any paid
call from the trips' soundness alone, never from a run's outcome:

1. The candidates are the trips draft's 36 (``DRAFT_SLOTS``: slots 1 to 6 on BUDAPEST1 and I13, 7 to 12 on T1, D,
   I24 and I36); the other 24 slots are the framework's own draw, not the study's.
2. A trip is in when it is sound: W2's rules on the final maps, and a free walk of its true route in the simulator
   with the repaired body (W2's table says both: ``sound``, or ``goal_sound`` with no ``fails``).
3. At most two trips per goal, lowest slots first.
4. A sound goal that no draft trip reaches, or whose draft trips are all unsound, gets one trip of the framework's
   own draw: its lowest sound slot.

The goal of T1-0001 is a known unsound hub goal (DECISIONS O110, ``KNOWN_UNSOUND``) and stays out whatever the table
says. W2_TRIPS60.csv: one line per slot (``trip``; ``sound``, or ``goal_sound`` and ``fails``; a ``draft trip or own
draw`` column, when there, must agree with ``DRAFT_SLOTS``). Writes DIR/trips.csv (every slot, in or out and why),
DIR/goals.csv and DIR/trip_order.csv and prints the counts; the pinned files change only when W2 has confirmed the
list. With ``--judgment`` the goals and the soundness come from the pinned judgment table instead. The rule's one
implementation is ``mapnav_runner.trip_set`` (``choose``, ``derived_trip_set``), and the clean round driver's check
before a paid run derives the plan's set with it from the same table.

``order``: the blocks' order (``ORDER_SEED``): the trips of a goal in slot order, round r holding the r-th trip of
every goal that has one, so that one trip of every goal comes first; within a round the areas take turns, in an order
drawn for that round, each giving its next goal in an order drawn for that area and round (numpy default_rng with
the seed, the draws in the order of the rounds, then of the areas' sorted names)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np

from mapnav_runner import trip_set as TS     # the set rule's one implementation (the driver's check uses it too)

HERE = Path(__file__).resolve().parent
ORDER_SEED = 20261218
PER_GOAL_MAX = TS.PER_GOAL_MAX
DRAFT_SLOTS = TS.DRAFT_SLOTS
KNOWN_UNSOUND = TS.KNOWN_UNSOUND
DRAFT_COLUMN = "draft trip or own draw"
# What the driver's plan carries for the analysis (W5, cr/driver ca897f35: ``analysis.trip_rule``); a test compares
# the pinned plan's field with this.
# The rule (which drafted trips are paid for): decided by the lead of the repair.
TRIP_RULE = ("The trips draft's 36 are the candidates (slots 1 to 6 on BUDAPEST1 and I13, 7 to 12 on T1, D, I24 and "
             "I36; the other 24 slots are the framework's own draw). A trip is in when it is sound: the three rules "
             "of docs/CLEAN_ROUND_TRIP_SET.md hold for it on the exact maps (L0 and L1; on the sketches, L2 to L4, a "
             "rule that fails is a property of the row and puts no trip out), and a free walk of its true route in "
             "the simulator with the repaired body arrives. At most two "
             "trips per goal, lowest slots first. A sound goal that no draft trip reaches, or whose draft trips are "
             "all unsound, gets one trip of the framework's own draw, its lowest sound slot. T1-0001's goal (a hub "
             "goal, DECISIONS O110) stays out. The blocks' order: one trip of every goal first, then the second "
             "trips, the areas taking turns (cr_goals.py order, seed 20261218).")


def slot(trip: str) -> int:
    return int(trip.rsplit("-", 1)[1])


def area(trip: str) -> str:
    return trip.rsplit("-", 1)[0]


def goals_of(lines: Iterable[Mapping[str, str]], label: str = "label_id") -> Dict[str, str]:
    """{trip: goal}: a goal is (area, label id), named by its first trip id."""
    by: Dict[tuple, list] = {}
    for r in lines:
        trip, lab = r["trip"].strip(), (r.get(label) or "").strip()
        if not trip or not lab:
            raise SystemExit(f"refused: a line without a trip or a label id: {trip or '?'}")
        by.setdefault((area(trip), lab), []).append(trip)
    trips = [t for ts in by.values() for t in ts]
    if len(trips) != len(set(trips)):
        raise SystemExit("refused: a trip has two lines")
    return {t: min(ts, key=lambda x: (slot(x), x)) for ts in by.values() for t in ts}


def read_csv(path: Path) -> List[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def w2_labels(path: Path) -> Dict[str, str]:
    """{trip: goal label id} of W2's final rows."""
    return {r["trip"].strip(): r["goal_new"].strip() for r in read_csv(path)}


def plan_trips(order_file: Path) -> List[str]:
    return [r["trip"] for r in sorted(read_csv(order_file), key=lambda r: int(r["block"]))]


def goals_for(trips: Iterable[str], labels: Mapping[str, str]) -> Dict[str, str]:
    trips = list(trips)
    missing = [t for t in trips if not labels.get(t)]
    if missing:
        raise SystemExit(f"refused: no goal in W2's rows for {', '.join(missing)}")
    return goals_of([{"trip": t, "label_id": labels[t]} for t in trips])


def is_draft(trip: str) -> bool:
    lo, hi = DRAFT_SLOTS.get(area(trip), (1, 0))
    return lo <= slot(trip) <= hi


def choose(labels: Mapping[str, str], sound: Mapping[str, bool], per_goal: int = PER_GOAL_MAX) -> Dict[str, str]:
    """{trip: why} for every slot of ``labels`` ({trip: goal}) by the trip rule (module docstring): "in: ..." or
    "out: ...". ``sound``: {trip: True when W2 finds it sound}; a trip it does not name is not sound. The rule's one
    implementation is ``mapnav_runner.trip_set.choose``, which the clean round driver's check derives the plan's set
    with (from the pinned judgment table); this is that function."""
    return TS.choose(labels, sound, per_goal)


def read_sound(path: Path) -> Dict[str, bool]:
    """{trip: sound} from W2's table: ``sound``, or ``goal_sound`` with an empty ``fails``; a ``draft trip or own
    draw`` column must agree with ``DRAFT_SLOTS``."""
    out = {}
    for r in read_csv(path):
        t = r["trip"].strip()
        yes = (lambda v: str(v).strip().lower() in ("1", "true", "yes"))
        out[t] = yes(r["sound"]) if "sound" in r else yes(r.get("goal_sound")) and not (r.get("fails") or "").strip()
        said = (r.get(DRAFT_COLUMN) or "").strip().lower()
        if said and said.startswith("draft") != is_draft(t):
            raise SystemExit(f"refused: W2's table calls {t} {said!r}; the draft's slots (DRAFT_SLOTS) say "
                             f"{'draft trip' if is_draft(t) else 'own draw'}")
    return out


def trip_order(goal_of: Mapping[str, str], seed: int = ORDER_SEED) -> List[dict]:
    """The blocks' order (module docstring): [{block, trip, goal, area, goal_round}]."""
    by_goal: Dict[str, list] = {}
    for t, g in goal_of.items():
        by_goal.setdefault(g, []).append(t)
    for ts in by_goal.values():
        ts.sort(key=lambda t: (slot(t), t))
    rng = np.random.default_rng(seed)
    out: List[dict] = []
    rounds = max((len(ts) for ts in by_goal.values()), default=0)
    for r in range(rounds):
        goals: Dict[str, list] = {}
        for g, ts in sorted(by_goal.items()):
            if len(ts) > r:
                goals.setdefault(area(g), []).append(g)
        names = sorted(goals)
        turn = [names[i] for i in rng.permutation(len(names))]
        queue = {a: [goals[a][i] for i in rng.permutation(len(goals[a]))] for a in names}
        while any(queue.values()):
            for a in turn:
                if queue[a]:
                    g = queue[a].pop(0)
                    out.append({"block": len(out) + 1, "trip": by_goal[g][r], "goal": g, "area": a,
                                "goal_round": r + 1})
    return out


def write_rows(path: Path, rows: List[dict], fields: List[str]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_goals(path: Path, goal: Mapping[str, str]) -> Dict[str, str]:
    """Write goals.csv; returns the table it replaced ({} when there was none)."""
    old = {r["trip"]: r["goal"] for r in read_csv(path)} if Path(path).is_file() else {}
    write_rows(path, [{"trip": t, "goal": goal[t]} for t in sorted(goal)], ["trip", "goal"])
    return old


ORDER_FIELDS = ["block", "trip", "goal", "area", "goal_round"]


def plan_fields() -> dict:
    """What the driver's plan carries for the analysis (``analysis``): the main family's order and procedure, and the
    trip rule. No list of cells: every cell of the set's trips runs and is used (docs/CLEAN_ROUND_TRIP_SET.md)."""
    import cr_plan as P
    return {"main_tests": P.PLAN_MAIN_TESTS, "trip_rule": TRIP_RULE}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w2 = sub.add_parser("w2", help="goals.csv from W2's final rows")
    w2.add_argument("rows", type=Path)
    w2.add_argument("--trips", type=Path, default=HERE / "trip_order.csv")
    w2.add_argument("--out", type=Path, default=HERE / "goals.csv")
    lab = sub.add_parser("labels", help="goals.csv from a (trip, label_id) table")
    lab.add_argument("rows", type=Path)
    lab.add_argument("--out", type=Path, default=HERE / "goals.csv")
    ch = sub.add_parser("choose", help="the trip set by the trip rule")
    ch.add_argument("rows", type=Path, nargs="?", help="W2's final rows (with --sound)")
    src = ch.add_mutually_exclusive_group(required=True)
    src.add_argument("--sound", type=Path)
    src.add_argument("--judgment", type=Path, help="the pinned judgment table (mapnav_runner.trip_set.JUDGMENT): "
                                                   "goals and soundness both from it, as the driver's check reads them")
    ch.add_argument("--out-dir", type=Path, required=True)
    ch.add_argument("--seed", type=int, default=ORDER_SEED)
    ch.add_argument("--provisional", action="store_true",
                    help="with --judgment: take a judgment that is not final (a trip that passes the rules has no "
                         "free walk yet, and counts as out); the files are then written as provisional_*.csv, "
                         "never under the names the plan and the driver read")
    pf = sub.add_parser("fields", help="the plan's analysis fields (JSON): the main tests' order and the trip rule")
    pf.add_argument("--out", type=Path, required=True)
    od = sub.add_parser("order", help="trip_order.csv from a goals table")
    od.add_argument("goals", type=Path)
    od.add_argument("--out", type=Path, default=HERE / "trip_order.csv")
    od.add_argument("--seed", type=int, default=ORDER_SEED)
    a = ap.parse_args(argv)
    if a.cmd in ("w2", "labels"):
        goal = (goals_for(plan_trips(a.trips), w2_labels(a.rows)) if a.cmd == "w2"
                else goals_of(read_csv(a.rows)))
        old = write_goals(a.out, goal)
        changed = sorted(t for t in set(goal) | set(old) if goal.get(t) != old.get(t))
        print(f"trips {len(goal)}, goals {len(set(goal.values()))}; changed from the file before: "
              f"{', '.join(changed) if changed else 'none'}")
        return 0
    if a.cmd == "fields":
        fields = plan_fields()
        a.out.write_text(json.dumps(fields, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{a.out}: {', '.join(fields)}")
        return 0
    if a.cmd == "choose":
        if a.judgment:
            doc = json.loads(a.judgment.read_text(encoding="utf-8"))
            try:
                why = TS.trip_reasons(doc)
                waiting = TS.unjudged_walks(doc)
            except ValueError as e:
                raise SystemExit(f"refused: {e}")
            if waiting and not a.provisional:
                raise SystemExit(f"refused: the judgment is not final: {len(waiting)} of the trips that pass the rules "
                                 f"have no free walk ({', '.join(waiting[:6])}{', ...' if len(waiting) > 6 else ''}); "
                                 "a trip without its walk would count as out and another trip of its goal would take "
                                 "its place (--provisional writes provisional_*.csv for a look)")
            labels = {t: td["goal"] for t, td in doc["trips"].items()}
        else:
            if a.rows is None:
                raise SystemExit("refused: choose --sound needs W2's rows")
            labels = w2_labels(a.rows)
            why = choose(labels, read_sound(a.sound))
        a.out_dir.mkdir(parents=True, exist_ok=True)
        pre = "provisional_" if a.judgment and a.provisional else ""
        write_rows(a.out_dir / f"{pre}trips.csv", [{"trip": t, "draft": is_draft(t), "why": w} for t, w in why.items()],
                   ["trip", "draft", "why"])
        goal = goals_for([t for t, w in why.items() if w.startswith("in")], labels)
        write_goals(a.out_dir / f"{pre}goals.csv", goal)
        write_rows(a.out_dir / f"{pre}trip_order.csv", trip_order(goal, a.seed), ORDER_FIELDS)
        for w in sorted(set(why.values())):
            print(f"{w}: {', '.join(t for t, x in why.items() if x == w)}")
        print(f"draft trips {sum(map(is_draft, why))} of {len(why)} slots")
        print(f"trips {len(goal)}, goals {len(set(goal.values()))}")
        return 0
    goal = {r["trip"]: r["goal"] for r in read_csv(a.goals)}
    write_rows(a.out, trip_order(goal, a.seed), ORDER_FIELDS)
    print(f"blocks {len(goal)}, goals {len(set(goal.values()))}, seed {a.seed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
