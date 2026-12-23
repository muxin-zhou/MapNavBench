"""``python analysis/clean_round/cr_tables.py --results FILE --goals analysis/clean_round/goals.csv --out DIR``: every
table of the clean round from the driver's results file (the plan: README.md; the fixed comparisons: ``cr_plan``;
the statistics: ``cr_stats``).

The clean round is read from the driver's results file alone (``clean_round.py results PLAN --out FILE``, W5: one
line per planned cell, ``RESULT_COLUMNS``: the folder that counts, its block, its state ``counts``, ``void``,
``lost`` or ``not_run``, and its notes; a file with a cell ``running``, ``rescore`` or ``parked`` is refused, the
round not being over; a counted line noted ``no_record`` whose folder has no record is a missing run); a folder scan
of clean-round runs is refused. No run of another round or plan enters: the file's plan sha256 must be that of the
plan pinned beside the analysis (``PLAN_FILE``), and every record read must have been made by the code commit that
plan pins (``gates.commit``; round 1 ran 584e7b4a). Old rounds are read by a folder scan under their own flag, ``--old-runs DIR`` (repeatable).
Nothing is ever written into a run folder.

A run counts only when its folder is finalized and unchanged since (its manifest, for every file read here), its
record passes the comparison's integrity rule (``mapnav_eval.score.pairing.integrity_refusal``: a leak-scan hit, an
unverified picture, an unknown usage, a client text not pinned ...) and no re-run replaced it (``outcome.supersedes``).
A clean-round line that names such a folder as counting is refused (the command stops: the driver voids and runs the
cell again); an old run is left out with its reason (``runs.csv``, ``excluded``).

It writes into ``--out``:

- ``runs.csv``: one line per run: trip, goal, area, indoors, arm, the plan's arm id, block, model, repeat, class D,
  success, SPL, declared and false arrival, end reason, cost, the skill arm's asks (``asked``, ``first_ask_*_approx``),
  the driver's notes, why it was left out;
- ``cells.csv``: per arm, model (and both models) and place (all, indoors, outdoors): the plan's cells (planned in
  started blocks, counted, void, lost, the share void or lost and whether it is over 5 %), runs, class-D runs, trips,
  goals; success as k/n runs and as the mean over goals (repeats averaged, then trips, then models) with its 95 %
  interval over goals; SPL the same; false arrivals as a share of all runs and of the declared arrivals, both named;
  the endings; the cost; for an arm whose robot may ask where it is, how often and when it asked;
- ``tests.csv`` and ``summary.txt``: the main, secondary and exploratory comparisons (``cr_plan``) per model scope
  (both together, each alone) over goals and over areas, with the trips each leaves out; the adjusted p
  (``p_t_adjusted``, ``p_sign_flip_adjusted``; ``procedure`` says which): the main part a fixed sequence (each step
  its own p at 5 %, a step after the first that does not read difference "not tested (gated)"), the secondary family Holm
  within its fixed members (a member not run keeps its place, p 1); the verdict, whose "difference" names the sign;
- ``tests_missing_as_failures.csv``: the same with every void or lost cell, every counted cell without a record and
  every class-D run counted as a failure (success 0, SPL 0): it shows that nothing hangs on the missing runs;
- ``cells_subsets.csv`` (and lines of both test tables and the summary): the three subsets fixed before the round
  (docs/CLEAN_ROUND_TRIP_SET.md): the reference reader arrives (``--reference-runs DIR``: the free runs of
  ``ideal_reader``, written out as ``reference_reader.csv``), the mark is sound and the strict subset (``--judgment
  FILE``, else the checkout's pinned judgment table). Descriptive, no test; a subset without its source is said to
  be not computed, and the file is written only when one has its source;
- ``closures.csv`` (and ``closures_missing_as_failures.csv``, ``closure_predictions.csv``): the blocked-way arm's
  run table from the results file (``cr_closures``), with the depth into the branch when ``--branches`` gives W9's
  branch lines; its lines join ``tests.csv`` and the summary; ``closures_reference.csv``: the reference reader's own
  walks of the arm's pairs, when ``--reference-runs`` holds them (a table of its own: no test of the arm reads it;
  its lines stand beside B4's predictions);
- ``plan.json``: the plan's constants, the sha256 of the analysis files, which optional inputs were given, C's skill arm
  (the swap rule), the results file's plan sha256 and the chosen pairs' spread of d_c.

``summary.txt`` starts with the inputs given (``--trips``, ``--verdicts``, ``--goals``, ...), then the void and lost
cells per arm (its title names every arm over 5 %), then the results. The crossing-aware progress
(``geodesic_progress_m``) is in no table: it is missing on most outdoor runs (README.md).

Old rounds only: ``--verdicts CSV`` (W2's ``rescored.csv``: run, success_new, spl_new, moved_goal) replaces an old
run's success and SPL by the verdicts under the repaired goals and leaves out a run whose goal moved;
``--old-blank-as-none`` reads an old blank-map arm as the no-map arm (refused when a withheld one is there too).
Both: ``--trips`` keeps only the named trips; ``--goals CSV`` (trip, goal) fixes the goal grouping; ``--check-runs
DIR`` (the check trips' runs, never in a table) or the results file's check lines decide C's skill arm by the swap rule
(``cr_plan.SWAP_RULE``)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
for _src in ("framework/eval/src", "framework/runner/src", "framework/agent/src", "framework/toolkit/src"):
    if str(ROOT / _src) not in sys.path:
        sys.path.append(str(ROOT / _src))
import cr_plan as P  # noqa: E402
import cr_stats as S  # noqa: E402
from mapnav_runner import trip_set as TS  # noqa: E402    the judgment's one reader (the driver's gate uses it too)

EPISODE_RE = re.compile(r"^area_ml(?P<area>[A-Za-z0-9]+)-(?P<level>L[0-9A-Za-z]+)-(?P<split>test|dev)-(?P<slot>\d+)$")
RECORD = Path("evaluation") / "episode_record.json"
TRUTH = Path("evaluation") / "trace" / "episode_truth.json"
REPORT = Path("report.json")
RESULT = Path("method") / "result.json"
EVENTS = Path("method") / "events.jsonl"
MANIFEST = "manifest.json"
READ_FILES = (RECORD, REPORT, TRUTH, RESULT, EVENTS)       # every file of a run folder this command reads
RUN_FIELDS = ("run", "trip", "goal", "area", "indoor", "arm", "plan_arm", "block", "setting", "map", "row_label",
              "model", "repeat", "class_d", "success", "spl", "declared", "false_arrival", "end_reason", "cost_usd",
              "asked", "first_ask_walked_m_approx", "first_ask_model_call_approx", "first_ask_steps_approx", "notes",
              "excluded")
# The driver's results file (W5, clean_round.py results; its columns as agreed on 18 Dec): one line per planned cell,
# not-run cells too. The analysis reads these columns and checks episode, setting, map and world where given.
RESULT_COLUMNS = ("cell", "group", "arm", "block", "trip", "model", "repeat", "state", "folder", "notes")
STATES = ("counts", "void", "lost", "not_run")
# The round is not over: refused (a rescore line counts once scored again; a parked one is class D waiting for the
# coordinator, its block running: W5, cr/driver ca897f35).
UNFINISHED = ("running", "rescore", "parked")
# The clean round's plan, pinned beside the analysis (byte-equal to the driver's scripts/clean_round_plan.json): the
# results file must name its sha256, and every record the code commit it pins (Gemini's note 25: no run of round 1
# may enter the clean round's tables). Pin the plan the round ran before the analysis reads its results.
PLAN_FILE = HERE / "driver_plan.json"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
NO_RECORD = "no_record"         # a counting line's note: the runner gave the run no record (PLACEMENT_REJECTED)
MISSING = ("void", "lost")
KNOWN_GAPS = "approximate, see known gaps (README.md)"     # the first ask's timings (W6's race; ``first_ask``)
CHECK_GROUP, CLOSURE_GROUP = "check", "closures"
OVER = 0.05                       # an arm with more than 5 % of its cells void or lost says so in the title
NOT_SHOWN = {"withheld": "none", "blank": "blank"}     # the map of an arm that was not shown the map
CONDITION_LABELS = ("blank map", "map withheld")      # row-label parts the arm's map already says


def _json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _bool(v):
    return None if v is None else bool(v)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arm_name(setting, level, condition, label, *, blank_as_none: bool = False) -> str:
    """The arm of a run: its setting, its map (``none`` for a withheld map, ``blank`` for a white one, else its
    level) and its row label's other parts in brackets (``cr_plan.arm``). ``blank_as_none`` (old rounds only): a
    blank map is read as the no-map arm."""
    condition = condition or "shown"
    mp = NOT_SHOWN.get(condition, level)
    if blank_as_none and condition == "blank":
        mp = "none"
    parts = [p.strip() for p in str(label or "").split(",") if p.strip() and p.strip() not in CONDITION_LABELS]
    return P.arm(setting, mp, ", ".join(parts) or None)


def sealed_problem(folder: Path) -> Optional[str]:
    """Why ``folder`` is not as it was finalized, for the files this command reads, or None: no manifest, one that is
    not finalized, or a file read here that the manifest does not list as it now is (``READ_FILES``)."""
    man = _json(folder / MANIFEST)
    if not isinstance(man, dict):
        return "no readable manifest.json: not a finalized run"
    if man.get("status") != "finalized" or not isinstance(man.get("files"), dict):
        return f"its manifest is {man.get('status')!r}, not finalized"
    for rel in READ_FILES:
        listed, path = man["files"].get(rel.as_posix()), folder / rel
        if not path.is_file():
            if listed:
                return f"{rel.as_posix()} is listed in its manifest but missing"
            continue
        if not isinstance(listed, dict) or listed.get("sha256") != _sha256(path):
            return f"{rel.as_posix()} is not as its manifest lists it (changed after the run was finalized)"
    return None


def integrity_problem(rec: dict) -> Optional[str]:
    """The comparison's integrity rule (``pairing.integrity_refusal``), the same one ``./mapnav compare`` applies."""
    from mapnav_eval.score.pairing import integrity_refusal
    return integrity_refusal(rec)


# Every JSON-lines file the tables read (a run's events, its true trajectory) is split at "\n" only
# (``mapnav_eval.jsonl.jsonl_lines``: a model's text keeps U+2028 and its kin raw, at which str.splitlines() cut a row
# in two, and both halves were skipped); a line that is not blank and does not parse is counted here by file and
# printed in the summary and in ``unparsed_lines.csv``, never skipped unsaid (W6, 18 Dec). Emptied by ``main``.
JSONL_READ: Dict[str, List[int]] = {}


def jsonl_rows(path: Path) -> list:
    """The rows of a JSON-lines file (``JSONL_READ`` above); OSError as ``read_text``."""
    from mapnav_eval.jsonl import jsonl_lines
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    bad = JSONL_READ[str(path)] = []        # a file read twice (the first ask, then the depth) is counted once
    rows = []
    for number, line in enumerate(jsonl_lines(text), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            bad.append(number)
    return rows


def unparsed_lines() -> List[dict]:
    """[{file, lines}] of every JSON-lines file read with a line that does not parse."""
    return [{"file": f, "lines": " ".join(map(str, n))} for f, n in sorted(JSONL_READ.items()) if n]


def jsonl_line() -> str:
    """The summary's line on the JSON-lines files read."""
    bad = unparsed_lines()
    count = sum(len(b["lines"].split()) for b in bad)
    return (f"JSON-lines files read {len(JSONL_READ)} (events, trajectories): lines that do not parse {count}"
            + ("" if not bad else f" in {len(bad)} files, left out of the first ask's timings and the depth into the "
               "branch (unparsed_lines.csv): " + "; ".join(f"{b['file']} line {b['lines']}" for b in bad[:5])
               + ("; ..." if len(bad) > 5 else "")))


def first_ask(folder: Path) -> dict:
    """The skill arm's asks (W6's ask_where): {asked (questions asked, past the count too), first_ask_walked_m_approx
    (the robot's own walked total, ``walked_total_m``, of the last step before the first answer),
    first_ask_model_call_approx (the model call it came in), first_ask_steps_approx (steps taken before it)}; all
    None for a run without the tool. The three timings are approximate (W6, reports/W6_merge.md: on the Claude seat
    the note's model-call number and a tool call's stop number can be one too high, 12 tool calls in 6 of 710 runs
    of round 1; not repaired before the round): they are printed with that label and nothing else reads them."""
    out = {"asked": None, "first_ask_walked_m_approx": None, "first_ask_model_call_approx": None,
           "first_ask_steps_approx": None}
    result = _json(folder / RESULT) or {}
    aw = result.get("ask_where") if isinstance(result, dict) else None
    if not isinstance(aw, dict):
        return out
    out["asked"] = int(aw.get("asked") or 0)
    answers = [a for a in aw.get("answers") or [] if isinstance(a, dict)]
    if not answers:
        return out
    first = answers[0]
    out["first_ask_model_call_approx"], out["first_ask_steps_approx"] = first.get("model_call"), first.get("steps")
    walked = 0.0
    try:
        rows = jsonl_rows(folder / EVENTS)
    except OSError:
        return out
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") != "tool_result" or not isinstance(row.get("seq"), int):
            continue
        if first.get("seq") is not None and row["seq"] >= first["seq"]:
            break
        value = ((row.get("x") or {}).get("value")) if isinstance(row.get("x"), dict) else None
        if (row.get("data") or {}).get("tool") == "step" and isinstance(value, dict) \
                and isinstance(value.get("walked_total_m"), (int, float)):
            walked = float(value["walked_total_m"])
    out["first_ask_walked_m_approx"] = walked
    return out


# The plan's key of the trip rule before 18 Dec 2026 (the told cells on L2 that were run and not used): refused.
OLD_L2_KEY = "rule1_l2_told_not_used"


def clean_round_identity(plan_file: Optional[Path] = None) -> dict:
    """The clean round's plan sha256 (of the pinned plan file's bytes, as the driver computes it), the code commit
    its gate pins (``gates.commit``; None while it is not a full commit id) and the blocked-way arm's runs per cell
    (``analysis.<cr_plan.CLOSURE_RUNS_KEY>``; none named: 1). A plan that still carries the list of told cells on L2
    that were run and not used (``analysis.rule1_l2_told_not_used``, the trip rule before 18 Dec 2026) is refused: no
    cell is left out of a number any more, and a list would be read by nobody."""
    data = Path(plan_file or PLAN_FILE).read_bytes()
    plan = json.loads(data)
    commit = str((plan.get("gates") or {}).get("commit") or "")
    if OLD_L2_KEY in (plan.get("analysis") or {}):
        raise SystemExit(f"refused: the plan carries analysis.{OLD_L2_KEY}, a list of the trip rule before 18 Dec "
                         "2026; no cell is left out of a number now (docs/CLEAN_ROUND_TRIP_SET.md)")
    runs = (plan.get("analysis") or {}).get(P.CLOSURE_RUNS_KEY, 1)
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise SystemExit(f"refused: the plan's analysis.{P.CLOSURE_RUNS_KEY} is {runs!r}, not a count of runs (1 or more)")
    return {"plan_sha256": hashlib.sha256(data).hexdigest(), "commit": commit if COMMIT_RE.match(commit) else None,
            "commit_named": commit, "closure_runs": runs}


def run_index(value) -> Optional[int]:
    """A results line's run index (its ``repeat`` column, the cell id's r<k>): 0, 1, ...; None when it is not one."""
    text = str(value if value is not None else "").strip()
    text = text[1:] if text[:1] == "r" else text
    return int(text) if text.isdigit() else None


def round_problem(rec: Mapping, identity: Mapping) -> Optional[str]:
    """Why a record is not a run of the clean round, or None: it must have been made by the code commit the clean
    round's plan pins (``ids.method_commit``, with no ``+dirty``)."""
    made = str((rec.get("ids") or {}).get("method_commit") or "")
    if made != identity["commit"]:
        return (f"its record was made by code {made[:12] or 'not named'}, not the clean round's {identity['commit'][:12]}"
                " (a run of another round or of changed code)")
    return None


def read_run(folder: Path, verdicts: Optional[Mapping[str, dict]] = None, *, blank_as_none: bool = False) \
        -> Optional[dict]:
    """One run's line (``RUN_FIELDS``) from its folder, or None for a folder without a scored record. ``refusal``
    (not in the CSV) says why it cannot count: not sealed, an integrity refusal, or a re-run that replaced it (the
    caller knows the last)."""
    rec = _json(folder / RECORD)
    if not isinstance(rec, dict):
        return None
    report = _json(folder / REPORT) or {}
    truth = _json(folder / TRUTH) or {}
    ids, out = rec.get("ids") or {}, rec.get("outcome") or {}
    m = EPISODE_RE.match(str(ids.get("episode_id")))
    if not m:
        return None
    area, slot = m.group("area"), m.group("slot")
    options = ((report.get("config") or {}).get("options") or {})
    setting = ids.get("setting")
    model_id = (((ids.get("models") or {}).get("navigator") or {}).get("model"))
    cost = ((report.get("caps_check") or {}).get("cost_usd") or {}).get("priced")
    if cost is None:
        cost = (rec.get("cost") or {}).get("usd_list_equiv")
    goal = (truth.get("goal") or {}).get("label_id")
    a = arm_name(setting, ids.get("map_level"), options.get("map_condition"), ids.get("row_label"),
                 blank_as_none=blank_as_none)
    row = {"run": folder.name, "trip": f"{area}-{slot}", "goal": f"{area}:{goal}", "area": area,
           "indoor": area in P.INDOOR_AREAS, "arm": a, "plan_arm": None, "block": None, "setting": setting,
           "map": a.split("/", 1)[1].split("[", 1)[0], "row_label": ids.get("row_label"),
           "model": P.MODEL_NAMES.get(model_id, model_id), "repeat": ids.get("repeat"),
           "class_d": rec.get("failure_class") == "D", "success": _bool(out.get("success")), "spl": out.get("spl"),
           "declared": _bool(out.get("declared_arrival")), "false_arrival": _bool(out.get("false_arrival")),
           "end_reason": out.get("end_reason"), "cost_usd": cost, **first_ask(folder), "notes": None,
           "excluded": None, "run_id": ids.get("run_id"), "supersedes": out.get("supersedes") if out.get("rerun")
           else None, "condition": options.get("map_condition") or "shown", "episode": ids.get("episode_id"),
           "code_commit": ids.get("method_commit"), "map_reader": (rec.get("identity") or {}).get("map_reader")}
    row["refusal"] = sealed_problem(folder) or integrity_problem(rec)
    if area not in P.AREAS:
        row["excluded"] = "not a test area of the main study (the blocked-way arm has its own table)"
    v = (verdicts or {}).get(folder.name)
    if v is not None:
        if str(v.get("moved_goal")).strip().lower() in ("1", "true"):     # W2 wrote 1/0, from 18 Dec 03:56 True/False
            row["excluded"] = "its goal moved (W2): not rescored"
        else:
            row["success"] = str(v.get("success_new")).strip().lower() in ("1", "true")
            row["spl"] = float(v["spl_new"]) if v.get("spl_new") not in (None, "") else row["spl"]
            if row["declared"]:
                row["false_arrival"] = not row["success"]
    return row


def _no_both_no_map_arms(rows: List[dict]) -> None:
    """A withheld map and a blank one are two arms (``none``, ``blank``), never pooled: refused if a table would."""
    names = {r["arm"].replace("/blank", "/none") for r in rows if "/blank" in r["arm"]}
    clash = sorted(n for n in names if any(r["arm"] == n and r["condition"] == "withheld" for r in rows))
    if clash and any(r["condition"] == "blank" and r["arm"] in clash for r in rows):
        raise SystemExit(f"refused: a blank map was read as the no-map arm beside withheld ones ({clash}): never pooled")


def read_old_runs(folders: Sequence[Path], verdicts=None, *, blank_as_none: bool = False) -> List[dict]:
    """An old round's runs, by a folder scan: every folder under ``folders`` with a scored record. A run that is not
    sealed, fails the integrity rule or was replaced by its re-run is left out with its reason. Refused: a folder of
    the clean round (made by the code commit the clean round's plan pins, or its report.json marked) and a run
    folder name found twice."""
    rows, seen = [], set()
    clean_commit = clean_round_identity()["commit"]
    for root in folders:
        for rec in sorted(Path(root).rglob(str(RECORD))):
            run = rec.parent.parent
            if run.resolve() in seen:
                continue
            seen.add(run.resolve())
            report = _json(run / REPORT) or {}
            if any(key in report for key in P.CLEAN_ROUND_MARKS):
                raise SystemExit(f"refused: {run} is a run of the clean round; read the clean round from the "
                                 "driver's results file (--results), never by a folder scan")
            row = read_run(run, verdicts, blank_as_none=blank_as_none)
            if row is not None and clean_commit is not None and row["code_commit"] == clean_commit:
                raise SystemExit(f"refused: {run} is a run of the clean round (made by its code {clean_commit[:12]}); "
                                 "read the clean round from the driver's results file (--results)")
            if row is not None:
                rows.append(row)
    names = [r["run"] for r in rows]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise SystemExit(f"refused: run folders of one name found twice ({twice[:5]}): a run counts once")
    replaced = {r["supersedes"]: r["run"] for r in rows if r.get("supersedes")}
    for r in rows:
        if r["run_id"] in replaced:
            r["refusal"] = f"replaced by its re-run {replaced[r['run_id']]}"
        if r["refusal"] and r["excluded"] is None:
            r["excluded"] = f"refused: {r['refusal']}"
    if blank_as_none and any(r["condition"] == "withheld" for r in rows):
        raise SystemExit("refused: --old-blank-as-none with withheld-map runs among them: a blank map and a withheld "
                         "one are never pooled")
    return rows


def read_results(path: Path, branches: Optional[Mapping[str, dict]] = None) -> Tuple[List[dict], List[dict], dict]:
    """The clean round from the driver's results file: (runs: one line per counting cell, its folder read and checked
    against the line; cells: one per planned cell, with its arm and state; meta: the plan's sha256, the check
    lines, the clean round's identity). Refused: a missing column, an unknown state or arm id, two plan sha256s or
    one that is not the pinned plan's, a plan that pins no code commit, a folder named twice, a counting line whose
    folder is missing, unscored, not sealed, refused by the integrity rule, replaced by a re-run, made by another
    code commit than the plan pins (a run of another round), or whose record is not the run the line plans (trip,
    arm, model, repeat)."""
    with Path(path).open(newline="", encoding="utf-8") as fh:
        lines = list(csv.DictReader(fh))
    if not lines:
        raise SystemExit(f"refused: {path} holds no line")
    missing = [c for c in RESULT_COLUMNS if c not in lines[0]]
    if missing:
        raise SystemExit(f"refused: the results file lacks the columns {missing} ({', '.join(RESULT_COLUMNS)})")
    shas = sorted({ln.get("plan_sha256") or "" for ln in lines})
    if len(shas) > 1:
        raise SystemExit(f"refused: the results file names {len(shas)} plans ({shas[:3]}): one plan, one study")
    identity = clean_round_identity()
    if shas[0] != identity["plan_sha256"]:
        raise SystemExit(f"refused: the results file is of plan {shas[0][:12] or 'not named'}, not the clean round's "
                         f"plan pinned beside the analysis ({identity['plan_sha256'][:12]}, {PLAN_FILE.name}): a run "
                         "of another round or plan never enters these tables (pin the plan the round ran)")
    if identity["commit"] is None:
        raise SystemExit(f"refused: the clean round's plan pins no code commit (gates.commit "
                         f"{identity['commit_named']!r}): no record can be shown to be a run of the clean round")
    runs, cells, checks, folders, closure_lines, counted = [], [], [], {}, [], []
    unfinished = [ln["cell"] for ln in lines if ln["state"].strip() in UNFINISHED]
    if unfinished:
        raise SystemExit(f"refused: the round is not finished: {len(unfinished)} cell(s) running or waiting for a "
                         f"rescore ({', '.join(unfinished[:5])}{', ...' if len(unfinished) > 5 else ''})")
    for ln in lines:
        state, group = ln["state"].strip(), ln["group"].strip()
        if state not in STATES:
            raise SystemExit(f"refused: cell {ln['cell']} has the state {state!r}, not one of {STATES}")
        if group == CHECK_GROUP:
            checks.append(ln)
            continue
        if group == CLOSURE_GROUP:
            arm = P.CLOSURE_ARM
            k, most = run_index(ln["repeat"]), int(identity.get("closure_runs") or 1)
            if k is None or k >= most:
                raise SystemExit(f"refused: blocked-way cell {ln['cell']} is run index {ln['repeat']!r}; the plan runs "
                                 f"each cell of the arm {most} time(s) (analysis.{P.CLOSURE_RUNS_KEY}): run indexes "
                                 f"0 to {most - 1}, no run repeated beyond the plan")
        else:
            arm = P.PLAN_ARMS.get(ln["arm"].strip())
            if arm is None:
                raise SystemExit(f"refused: cell {ln['cell']} names the arm {ln['arm']!r}, which the analysis does "
                                 f"not know (cr_plan.PLAN_ARMS): plan and analysis have drifted apart")
        model = P.MODEL_NAMES.get(ln["model"].strip(), ln["model"].strip())
        cell = {"cell": ln["cell"], "group": group, "plan_arm": ln["arm"].strip(), "arm": arm, "block": ln["block"],
                "trip": ln["trip"].strip(), "model": model, "repeat": ln["repeat"], "state": state,
                "notes": ln.get("notes") or "", "folder": (ln.get("folder") or "").strip()}
        cells.append(cell)
        if state != "counts":
            continue
        folder = Path(cell["folder"])
        if NO_RECORD in {n.strip() for n in cell["notes"].split(";")} and not (folder / RECORD).is_file():
            cell["no_record"] = True       # no run to read (the placement was rejected): a missing run, never a value
            continue
        if group == CLOSURE_GROUP:
            row, rec = closure_record(ln, cell, folder, folders, identity)
            counted.append(row)
            cell["class_d"] = row["class_d"]
            if not row["class_d"]:          # a class-D run: in no value of the first table, a failure in the mirror
                closure_lines.append(closure_run(ln, folder, rec, branches))
            continue
        planned = {"trip": cell["trip"], "arm": arm, "model": model, "repeat": str(cell["repeat"])}
        if (ln.get("episode") or "").strip():
            planned["episode"] = ln["episode"].strip()
        row, _ = counted_record(ln, folder, folders, identity, planned,
                                lambda r, rec: {"trip": r["trip"], "arm": r["arm"], "model": r["model"],
                                                "repeat": str(r["repeat"]), "episode": r["episode"]})
        counted.append(row)
        cell["class_d"] = row["class_d"]
        row.update(plan_arm=cell["plan_arm"], block=cell["block"], notes=cell["notes"] or None)
        runs.append(row)
    problem = supersede_problem(counted)           # over every counted run, the main arm's and the blocked way's
    if problem:
        raise SystemExit(problem)
    first: Dict[object, str] = {}          # a goal is named by its first trip (as goal_keys does), never its label
    for ln in closure_lines:
        first[ln["goal"]] = min(first.get(ln["goal"], ln["start"]), ln["start"])
    for ln in closure_lines:
        ln["goal"] = first[ln["goal"]]
    buildings = sorted({ln.pop("area") for ln in closure_lines})
    if len(buildings) > 1:
        raise SystemExit(f"refused: the blocked-way arm's runs come from {len(buildings)} buildings ({', '.join(buildings)}): "
                         "its pairs, closures and goals are named within one building (W9's pair ids, the claim "
                         "sentence): a second building needs them named by building first (README.md)")
    return runs, cells, {"plan_sha256": shas[0] or None, "check_lines": checks, "closure_lines": closure_lines,
                         "identity": identity}


CLOSURE_FIELDS = ("run", "pair", "closure", "unit", "start", "goal", "map", "world", "model", "repeat", "spl",
                  "success", "path_length_m", "ref_length_m", "entered", "depth_m", "short_of_slab_m")


def pair_unit(branch: Optional[Mapping]) -> str:
    """The pair's independent detour (the coordinator, 18 Dec: the blocked-way arm's unit), from W9's branch file
    (``unit``), or "" (then the closure is its own detour)."""
    return str((branch or {}).get("unit") or "") if isinstance(branch, Mapping) else ""
TRAJECTORY = Path("evaluation") / "trace" / "trajectory.jsonl"
PREDICTION_FIELDS = ("pair", "predicted_cost", "predicted_gain", "predicted_gain_sight", "predicted_gain_sight10",
                     "predicted_extra_m", "predicted_extra_m_sight", "predicted_extra_m_sight10", "L0_m", "Lc_m",
                     "depth_touch_m", "depth_sight_m", "depth_sight10_m", "f_m", "rule_S", "rule_S_A",
                     "rule_S_reading")
SILENT_LEVEL = re.compile(r"^L0s\d+$")      # a level that leaves the closed way out (M0-); L0 draws it (M0)


def trajectory_xy(folder: Path) -> List[Tuple[float, float]]:
    """The run's true (x, y), in order (``evaluation/trace/trajectory.jsonl``)."""
    out = []
    try:
        rows = jsonl_rows(folder / TRAJECTORY)
    except OSError:
        return out
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("x"), (int, float)) and isinstance(row.get("y"), (int, float)):
            out.append((float(row["x"]), float(row["y"])))
    return out


def branch_predictions(branches: Mapping[str, dict], reading: Optional[str] = None) -> List[dict]:
    """The predictions of each pair from W9's branch file (``reports/W9/order2/branches.json``): the extra path of
    the three models (touch, the primary; clear view within 10 m; first sight) and their depths into the branch
    (touch: the branch's length; the others: how far past the junction the robot is when it sees the slab, 0 when it
    sees it before), the two lengths L0 and Lc; the predicted cost (one value: it does not depend on where the robot
    turns) and gain (W9's JSON: {touch, sight, sight10}, or one value per column of ``PREDICTION_FIELDS``), SPL as a
    fraction (the JSON's ``*_pts``, percentage points, are not read). Pool rule S (the coordinator, 18 Dec): ``f_m``
    is W9's f under the reading in force, the least a robot that looks walks in before it can see the slab: reading
    A's ``f_A`` (older: ``f``), else s_v - s_B; reading Q's ``f_Q``, else s_v_clear - s_B; where the slab is not in
    view before the touch point (s_v or s_v_clear null), the branch's length: such a robot walks to the slab; under
    Q with neither f_Q nor s_v_clear, none (B0's second dose is then not given). Rule S's two
    readings: A, no point of the slab's face in view up to ``cr_closures.ENTERED_M`` past J (W9's ``S_A``, or its
    older ``S``; else s_v null or s_v - s_B >= ENTERED_M), and Q, less than a quarter of it (W9's ``S_Q``; else
    s_v_clear null or s_v_clear - s_B >= ENTERED_M, when the file gives s_v_clear); ``rule_S`` is the reading in force
    (``reading``, the branch file's top-level ``rule_S``: "A" or "Q"; none named: A), ``rule_S_A`` reading A."""
    import cr_closures as closures
    out = []
    for pair, b in sorted(branches.items()):
        if not isinstance(b, dict) or "branch_xy" not in b:
            continue
        s_b = float(b["s_B"])
        if reading == "Q":
            f = b.get("f_Q")
            if f is None and "s_v_clear" in b:
                f = float(b["length_m"]) if b["s_v_clear"] is None else float(b["s_v_clear"]) - s_b
        else:
            f = b.get("f_A", b.get("f"))
            if f is None:
                f = float(b["length_m"]) if b.get("s_v") is None else float(b["s_v"]) - s_b
        rule_a = b.get("S_A", b.get("S"))
        if rule_a is None:
            rule_a = b.get("s_v") is None or float(b["s_v"]) - s_b >= closures.ENTERED_M
        rule_q = b.get("S_Q")
        if rule_q is None and "s_v_clear" in b:
            rule_q = b["s_v_clear"] is None or float(b["s_v_clear"]) - s_b >= closures.ENTERED_M
        rule_s = rule_q if reading == "Q" else rule_a
        gain = b.get("predicted_gain")
        by_model = ({"predicted_gain": gain.get("touch"), "predicted_gain_sight": gain.get("sight"),
                     "predicted_gain_sight10": gain.get("sight10")} if isinstance(gain, dict) else {})
        cost = b.get("predicted_cost")
        out.append({**{k: b.get(k) for k in PREDICTION_FIELDS[1:8]}, **by_model, "pair": pair,
                    "predicted_cost": cost.get("touch") if isinstance(cost, dict) else cost, "L0_m": b.get("L0"),
                    "Lc_m": b.get("Lc"), "depth_touch_m": float(b["length_m"]),
                    "depth_sight_m": None if b.get("s_v") is None else max(0.0, float(b["s_v"]) - s_b),
                    "depth_sight10_m": None if b.get("s_v10") is None else max(0.0, float(b["s_v10"]) - s_b),
                    "f_m": None if f is None else float(f), "rule_S": None if rule_s is None else bool(rule_s),
                    "rule_S_A": bool(rule_a),
                    "rule_S_reading": reading or ""})
    return out


# The pooled rule (a trip counts in the joint numbers when both models' halves have ended; a lost run is a failure
# in the second table): decided by the lead of the repair.
def counted_record(ln: Mapping, folder: Path, folders: dict, identity: Optional[Mapping], planned: Mapping,
                   found_of: Callable[[dict, dict], dict]) -> Tuple[dict, dict]:
    """The one path of every counting results line's run, the main arm's and the blocked-way arm's alike (the
    coordinator, 18 Dec: so that a check added to one cannot be forgotten in the other): (1) its folder is named and
    named once; (2) it holds a scored record (``read_run``); (3) the record is the planned run (``planned``, the
    fields its arm fixes, against ``found_of(row, record)``); (4) it is sealed and (5) passes the integrity rule; (6)
    it was made by the clean round's code (``round_problem``). Returned with it, for the caller: (7) its class
    (``class_d``: a class-D run is in no value of the first table and a failure in the mirror) and (8) its re-run
    link (``supersedes``: ``supersede_problem`` checks it over every counted run of both arms)."""
    if not str(ln.get("folder") or "").strip() or folder.resolve() in folders:
        raise SystemExit(f"refused: cell {ln['cell']} counts {str(ln.get('folder') or '').strip() or 'no folder'}"
                         + (f", which cell {folders[folder.resolve()]} counts too"
                            if str(ln.get("folder") or "").strip() else ""))
    folders[folder.resolve()] = ln["cell"]
    row, rec = read_run(folder), _json(folder / RECORD)
    if row is None or not isinstance(rec, dict):
        raise SystemExit(f"refused: cell {ln['cell']} counts {folder}, which holds no scored record")
    found = {k: v for k, v in found_of(row, rec).items() if k in planned}
    if dict(planned) != found:
        raise SystemExit(f"refused: cell {ln['cell']} counts {folder}, whose record is {found}, not the planned "
                         f"{dict(planned)}")
    if row["refusal"]:
        raise SystemExit(f"refused: cell {ln['cell']} counts {folder}, which cannot count: {row['refusal']}")
    other = round_problem({"ids": {"method_commit": row["code_commit"]}}, identity) if identity is not None else None
    if other:
        raise SystemExit(f"refused: cell {ln['cell']} counts {folder}: {other}")
    return row, rec


def supersede_problem(rows: Iterable[Mapping]) -> Optional[str]:
    """Why the counted runs cannot all count, or None: a run counts whose re-run (``outcome.supersedes``) counts too,
    in either arm (two runs per cell: a superseded run 1 beside the run 2 that replaced it)."""
    ids = {r["run_id"]: r["run"] for r in rows if r.get("run_id")}
    for r in rows:
        if r.get("supersedes") in ids:
            return f"refused: {ids[r['supersedes']]} counts, but its re-run {r['run']} replaced it"
    return None


def closure_record(ln: Mapping, cell: Mapping, folder: Path, folders: dict, identity: Optional[Mapping]) \
        -> Tuple[dict, dict]:
    """A counting blocked-way line's run through the one path (``counted_record``), its planned run fixed by its arm:
    the level (L0 for M0, a silent level L0s<k> for M0-), the setting (``cr_plan.CLOSURE_SETTING``), the model, the
    run index and the episode, which the line must name (its trip column is the pair, so the episode is what ties
    the run to its start); the arm id and the line's map, world and setting columns checked first."""
    arm = ln["arm"].strip()
    if arm not in P.CLOSURE_ARMS:
        raise SystemExit(f"refused: blocked-way cell {ln['cell']} has the arm {arm!r}, not one of "
                         f"{sorted(P.CLOSURE_ARMS)}")
    mp, world = P.CLOSURE_ARMS[arm]
    for column, want in (("map", mp), ("world", world), ("setting", P.CLOSURE_SETTING)):
        said = (ln.get(column) or "").strip()
        if said not in ("", want) and not (column == "world" and said == "closure" and want == "blocked"):
            raise SystemExit(f"refused: blocked-way cell {ln['cell']} says {column} {ln[column]!r}; its arm {arm} "
                             f"is {column} {want}")
    episode = (ln.get("episode") or "").strip()
    if not episode:
        raise SystemExit(f"refused: blocked-way cell {ln['cell']} names no episode: its trip column is the pair, so "
                         "the episode (the results file's episode column) is what ties its run to its start")

    def level_kind(level):
        return "L0" if level == "L0" else "L0s<k>" if SILENT_LEVEL.match(str(level)) else str(level)
    planned = {"level": "L0" if mp == "M0" else "L0s<k>", "setting": P.CLOSURE_SETTING, "model": cell["model"],
               "repeat": run_index(ln["repeat"]), "episode": episode}
    return counted_record(ln, folder, folders, identity, planned,
                          lambda r, rec: {"level": level_kind((rec.get("ids") or {}).get("map_level")),
                                          "setting": r["setting"], "model": r["model"],
                                          "repeat": run_index(r["repeat"]), "episode": r["episode"]})


def closure_pair(ln: dict) -> Tuple[str, str, str]:
    """(pair, trip, closure) of a blocked-way line: W5's trip column is "<record trip id> <closure>" (the cell key is
    the pair); the pair is named "<trip>:<closure>", as W9's tables name it."""
    parts = ln["trip"].split()
    if len(parts) != 2:
        raise SystemExit(f"refused: blocked-way cell {ln['cell']} names the trip {ln['trip']!r}, not '<trip> <closure>'")
    return f"{parts[0]}:{parts[1]}", parts[0], parts[1]


def closure_run(ln: dict, folder: Path, rec: Mapping, branches: Optional[Mapping[str, dict]] = None) -> dict:
    """The blocked-way arm's table line (``CLOSURE_FIELDS``) of one counting results line whose run passed the one
    path (``closure_record``): the map and world from the plan's arm id (``cr_plan.CLOSURE_ARMS``); the measured
    depth into the branch when W9's branch line of the pair is given (blocked world)."""
    pair, trip, closure = closure_pair(ln)
    mp, world = P.CLOSURE_ARMS[ln["arm"].strip()]
    ids, out = rec.get("ids") or {}, rec.get("outcome") or {}
    model = (((ids.get("models") or {}).get("navigator") or {}).get("model"))
    found = {"model": P.MODEL_NAMES.get(model, model)}
    goal = ((_json(folder / TRUTH) or {}).get("goal") or {}).get("label_id")
    spl = out.get("spl")
    if spl is None and out.get("success") is False:
        spl = 0.0                   # a run that did not arrive counts with SPL 0 (B1, B2: no pair chosen by outcome)
    area = re.match(r"^area_([^-]+)-", str(ids.get("episode_id") or ""))
    line = {"area": area.group(1) if area else "", "run": folder.name, "pair": pair, "closure": closure,
            "start": trip, "goal": goal, "map": mp, "world": world, "model": found["model"], "repeat": ids.get("repeat"), "spl": spl,
            "success": out.get("success"), "path_length_m": out.get("path_length_m"),
            "ref_length_m": out.get("ref_length_m")}
    branch = (branches or {}).get(pair)
    line["unit"] = pair_unit(branch)
    if world == "blocked" and isinstance(branch, dict):     # the measured depth into the branch, arrived or not
        import cr_closures as closures
        depth = closures.branch_depth(trajectory_xy(folder), branch["branch_xy"], float(branch["width_m"]),
                                      slab_line=branch.get("slab_line_xy"),
                                      baseline_m=float(branch.get("Pc_depth_m") or 0.0),
                                      across_wall_m=closures.across_wall_stretch(branch))
        line.update({k: depth[k] for k in ("entered", "depth_m", "short_of_slab_m")})
    return line


def closure_failure_lines(cells: List[dict], closure_lines: List[dict],
                          branches: Optional[Mapping[str, dict]] = None) -> List[dict]:
    """The blocked-way table's lines for the second table: every void or lost run of the arm, every counted one
    without a record and every class-D one, as a run that did not arrive (SPL 0), also beside a counting run of its
    cell (the coordinator, 18 Dec: this table shows the worst the losses could have done, so here a cell's value is
    the mean of its runs started and ended, a void or lost one as 0). A run the money or the date cut before it
    started (not run) is not a run: it is in neither table."""
    goal = {ln["pair"]: ln["goal"] for ln in closure_lines}
    out = []
    for c in cells:
        if c["group"] != CLOSURE_GROUP or (c["state"] not in MISSING and not c.get("no_record")
                                           and not c.get("class_d")):
            continue
        pair, trip, closure = closure_pair({"cell": c["cell"], "trip": c["trip"]})
        mp, world = P.CLOSURE_ARMS[c["plan_arm"]]
        out.append({"run": f"missing:{c['cell']}", "pair": pair, "closure": closure,
                    "unit": pair_unit((branches or {}).get(pair)), "start": trip,
                    "goal": goal.get(pair, ""), "map": mp, "world": world, "model": c["model"], "repeat": c["repeat"],
                    "spl": 0.0, "success": False})
    return out


def goal_keys(rows: Iterable[dict], override: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """{trip: goal key}: trips sharing a goal (the truth's label id in its area, or ``override``) share the key, which
    is the goal's first trip id (no label in any table)."""
    by_goal: Dict[str, set] = {}
    trip_goal = {}
    for r in rows:
        g = (override or {}).get(r["trip"], r["goal"])
        trip_goal.setdefault(r["trip"], g)
        if trip_goal[r["trip"]] != g:
            raise SystemExit(f"refused: trip {r['trip']} has runs of two goals: a goal moved between runs")
        by_goal.setdefault(g, set()).add(r["trip"])
    name = {g: min(trips) for g, trips in by_goal.items()}
    return {t: name[g] for t, g in trip_goal.items()}


def grouping_note(rows: List[dict], override: Optional[Mapping[str, str]]) -> str:
    """Whether the runs' own goals (the truth's label ids) group the trips as ``--goals`` does: a goal that moved
    after the plan was fixed shows here."""
    if not override:
        return "goals: grouped as the runs' truth gives them"
    try:
        own = goal_keys(rows)
    except SystemExit as exc:
        return f"goals: from --goals; the runs' truth cannot group them ({exc})"
    given = goal_keys(rows, override)
    differ = sorted(t for t in own if own[t] != given[t])
    if not differ:
        return "goals: from --goals, which groups the trips as the runs' truth does"
    return f"goals: from --goals; the runs' truth groups {len(differ)} trip(s) otherwise: {', '.join(differ)}"


# --------------------------------------------------------------------------------------------- the swap rule
def skill_check(rows: List[dict]) -> dict:
    """The swap rule (``cr_plan.SWAP_RULE``) on the check trips' runs: per model, its check trips with a run of the
    ask_where arm and those where a question was asked. C's arm is K when a model has such trips and asked in none. A
    class-D run (the simulator's fault) or a refused one (a leak hit, an unpinned text, ...) says nothing about
    asking: it is left out and counted (``left_out``), so a crash never moves the rule. A dev trip counts (check trips
    may be dev trips)."""
    per: Dict[str, dict] = {}
    for r in rows:
        if r["setting"] != P.ASK:
            continue
        m = per.setdefault(r["model"], {"trips": set(), "asked": set(), "left_out": 0})
        if r.get("class_d") or r.get("refusal"):
            m["left_out"] += 1
            continue
        m["trips"].add(r["trip"])
        if (r.get("asked") or 0) > 0:
            m["asked"].add(r["trip"])
    counts = {m: {"check_trips": len(v["trips"]), "asked_in": len(v["asked"]), "left_out": v["left_out"]}
              for m, v in sorted(per.items())}
    never = sorted(m for m, c in counts.items() if c["check_trips"] and not c["asked_in"])
    return {"per_model": counts, "never_asked": never, "m3": "K" if never else P.M3_DEFAULT}


# --------------------------------------------------------------------------------------------- cells
def _usable(rows):
    return [r for r in rows if not r["class_d"] and r["excluded"] is None]


def _goal_mean(rows, value, models, goal_of):
    """{goal: value}: the mean of ``value`` per (model, trip) (repeats averaged), per goal (trips averaged), over
    ``models`` (a goal kept where every model has it)."""
    cells = S.cell_means([{**r, "arm": "x", value: (None if r[value] is None else float(r[value]))}
                          for r in rows], value)
    per_trip = {(m, t): v for (m, t, _), (v, n) in cells.items()}
    return S.goal_values(per_trip, goal_of, models)


def arm_states(cells: List[dict]) -> Dict[tuple, dict]:
    """{(arm, model or "all"): {planned, counts, void, lost, not_run, share, over}}: the plan's cells per arm.
    Planned: the cells the driver ran or tried (counts, void, lost; a cell not run, as after the money's stop, is
    not), so counts + void + lost = planned; share: void and lost over planned; over: share above 5 %."""
    out: Dict[tuple, dict] = {}
    for c in cells:
        for key in ((c["arm"], c["model"]), (c["arm"], "all")):
            s = out.setdefault(key, {"planned": 0, "counts": 0, "void": 0, "lost": 0, "not_run": 0, "no_record": 0,
                                     "class_d": 0})
            s[c["state"]] += 1
            s["no_record"] += bool(c.get("no_record"))
            s["class_d"] += bool(c.get("class_d"))
            s["planned"] += c["state"] != "not_run"
    for s in out.values():
        s["share"] = (s["void"] + s["lost"]) / s["planned"] if s["planned"] else 0.0
        s["over"] = s["share"] > OVER
    return out


def ended_halves(cells: List[dict], models: Sequence[str]) -> Dict[str, set]:
    """{group: the trips whose halves in that group have ended for every model of ``models``}: each model has cells
    of the trip in the group and none of them is not run (each is done, void or lost: the driver's block state
    complete or with_losses). W5's two passes (the coordinator, 18 Dec): Astra's half of every block runs first,
    Opus's later, and the date or the money can cut a half."""
    seen: Dict[tuple, Dict[str, bool]] = {}
    for c in cells:
        if c["model"] in models:
            by = seen.setdefault((c["group"], c["trip"]), {})
            by[c["model"]] = by.get(c["model"], True) and c["state"] != "not_run"
    out: Dict[str, set] = {}
    for (group, trip), by in seen.items():
        if all(by.get(m) for m in models):
            out.setdefault(group, set()).add(trip)
    return out


def two_model_trips(have: Iterable[tuple], models: Sequence[str], groups: Iterable[str],
                    cells: Optional[List[dict]] = None) -> set:
    """The trips a number of ``models`` together may use: every model has its part there (``have``: (model, trip)
    pairs) and, with the plan's cells, the trip's halves have ended in every group of ``groups`` (the groups of the
    number's arms): a trip enters the pooled numbers when both its halves have ended, that is, every cell of both is
    done, void or lost (block state complete or with_losses); a trip with a void or lost cell is left out of the
    comparisons that need that cell, and that cell is a failure in the missing-as-failures table (the coordinator,
    18 Dec)."""
    have = set(have)
    whole = {t for _, t in have if all((m, t) in have for m in models)}
    if cells:
        done = ended_halves(cells, models)
        whole = {t for t in whole if all(t in done.get(g, set()) for g in set(groups))}
    return whole


def cell_table(rows: List[dict], goal_of: Mapping[str, str], states: Optional[Mapping[tuple, dict]] = None,
               cells: Optional[List[dict]] = None) -> List[dict]:
    """Per arm, model (each alone, then both together) and place. Both models together use only the trips where
    every model has its value of the arm (a usable run: a class-D run or one left out is no value, README "Goals as
    units") and, with the plan's cells, both halves have ended (``two_model_trips``); ``trips_one_model``: the other
    trips with a value, in each model's own line. Every line lists every class-D run and every run left out of its
    arm, models and place, whatever their trips (22 Dec 2026, before any result of the round was read: until then a
    trip stayed in the line of both models when every model had a run folder there, so one model's run could count
    alone beside the other's class-D run; the tests table already used the values)."""
    out = []
    arms = sorted({r["arm"] for r in rows} | {a for a, _ in (states or {}) if a != P.CLOSURE_ARM})
    models = model_order(cells) if cells else model_order(rows)
    group_of = {c["arm"]: c["group"] for c in cells or []}
    for a in arms:
        for scope_models in [[m] for m in models] + ([models] if len(models) > 1 else []):
            for place, keep in (("all", lambda r: True), ("indoors", lambda r: r["indoor"]),
                                ("outdoors", lambda r: not r["indoor"])):
                mine = [r for r in rows if r["arm"] == a and r["model"] in scope_models and keep(r)]
                listed = [r for r in mine if r["class_d"] or r["excluded"] is not None]     # in no rate, and named
                one_model = 0
                if len(scope_models) > 1:
                    have = {(r["model"], r["trip"]) for r in _usable(mine)}
                    whole = two_model_trips(have, scope_models, [group_of.get(a, "main")], cells)
                    one_model = len({t for _, t in have} - whole)
                    mine = [r for r in mine if r["trip"] in whole]
                st = (states or {}).get((a, scope_models[0] if len(scope_models) == 1 else "all"))
                if not mine and not listed and not (st and place == "all"):
                    continue
                use = _usable(mine)
                k = sum(bool(r["success"]) for r in use)
                declared = [r for r in use if r["declared"]]
                false = sum(bool(r["false_arrival"]) for r in use)
                costs = [float(r["cost_usd"]) for r in use if r["cost_usd"] is not None]
                ends: Dict[str, int] = {}
                for r in use + listed:
                    key = "class D" if r["class_d"] else ("left out: " + r["excluded"]) if r["excluded"] else \
                        str(r["end_reason"])
                    ends[key] = ends.get(key, 0) + 1
                row = {"arm": a, "model": "+".join(scope_models), "place": place}
                if len(scope_models) > 1:
                    row["trips_one_model"] = one_model
                if st and place == "all":
                    row.update({"cells_planned": st["planned"], "cells_counted": st["counts"], "cells_void": st["void"],
                                "cells_lost": st["lost"], "void_or_lost_share": st["share"],
                                "over_5_percent_void_or_lost": st["over"]})
                row.update({"runs": len(use), "class_d": sum(r["class_d"] for r in listed),
                            "left_out": sum(r["excluded"] is not None for r in listed),
                            "trips": len({r["trip"] for r in use}), "goals": len({goal_of[r["trip"]] for r in use}),
                            "success_k": k, "success_runs": k / len(use) if use else None})
                for value in ("success", "spl"):
                    g = _goal_mean(use, value, scope_models, goal_of)
                    t = S.paired_t(list(g.values()))
                    row.update({f"{value}_goals": t["mean"], f"{value}_lo": t["lo"], f"{value}_hi": t["hi"]})
                row.update({"declared": len(declared), "false_arrivals": false,
                            "false_per_run": false / len(use) if use else None,
                            "false_per_declared": false / len(declared) if declared else None,
                            "endings": json.dumps(dict(sorted(ends.items()))),
                            "cost_mean_usd": float(np.mean(costs)) if costs else None,
                            "cost_p90_usd": float(np.quantile(costs, 0.9)) if costs else None,
                            "cost_total_usd": float(np.sum(costs)) if costs else None,
                            "cost_known_runs": len(costs)})
                if a.startswith(P.ASK + "/"):
                    asked = [r for r in use if r.get("asked") is not None]
                    first = [r for r in asked if (r.get("asked") or 0) > 0]

                    def med(key):
                        vals = [float(r[key]) for r in first if r.get(key) is not None]
                        return float(np.median(vals)) if vals else None
                    row.update({"asked_runs": len(first), "asked_share": len(first) / len(asked) if asked else None,
                                "first_ask_walked_m_median_approx": med("first_ask_walked_m_approx"),
                                "first_ask_model_call_median_approx": med("first_ask_model_call_approx"),
                                "first_ask_steps_median_approx": med("first_ask_steps_approx"),
                                "first_ask_timing": KNOWN_GAPS})
                out.append(row)
    return out


# --------------------------------------------------------------------------------------------- tests
def contrast(rows: List[dict], weights: Mapping[str, float], goal_of: Mapping[str, str], models: Sequence[str],
             value: str = "success", margin: Optional[float] = None, planned: Optional[List[dict]] = None) -> dict:
    """One comparison over goals and over areas for ``models`` together (each model's goal values averaged). A trip
    that has a run of some arm of the comparison but not of every arm, for some model, gives no value: it is left
    out (``trips_left_out``); so is a trip the plan ran or tried for an arm of it (``planned``: the results file's
    cells, state counts, void or lost) that has no value. Both models together use only the trips where every model
    has a value and, with the plan's cells, both halves have ended (``two_model_trips``); ``trips_one_model``: the
    other trips with a value, in each model's own line."""
    c = contrast_trips(rows, weights, goal_of, models, value, planned)
    goals = S.goal_values(c["per_trip"], goal_of, models)
    area_of_goal = {g: g.split("-")[0] for g in goals}
    areas = S.area_values(goals, area_of_goal)
    return {"models": "+".join(models), "trips": len(c["trips_in"]), "goals": goals, "areas": areas,
            "over_goals": S.test_units(goals, margin=margin), "over_areas": S.test_units(areas),
            "runs": len(c["use"]), "trips_left_out": c["left_out"], "trips_one_model": c["one_model"]}


def contrast_trips(rows: List[dict], weights: Mapping[str, float], goal_of: Mapping[str, str], models: Sequence[str],
                   value: str = "success", planned: Optional[List[dict]] = None) -> dict:
    """The (model, trip) values a comparison uses (``contrast``'s one selection, so that every table built on a
    comparison uses its trips): {"use" (the runs), "cells" (``cr_stats.cell_means``), "per_trip" ({(model, trip):
    contrast}), "trips_in", "touched" (the (model, trip) with a run or a planned cell of an arm), "left_out",
    "one_model"}."""
    use = [r for r in _usable(rows) if r["arm"] in weights and r["model"] in models]
    cells = S.cell_means([{**r, value: (None if r[value] is None else float(r[value]))} for r in use], value)
    per_trip = S.trip_contrasts(cells, weights)
    trips_in = {t for _, t in per_trip}
    touched = {(m, t) for m, t, _ in cells}
    touched |= {(c["model"], c["trip"]) for c in planned or [] if c["arm"] in weights and c["model"] in models
                and c["state"] != "not_run"}
    left_out = sorted({t for m, t in touched if (m, t) not in per_trip})
    one_model: List[str] = []
    if len(models) > 1:
        groups = {c["group"] for c in planned or [] if c["arm"] in weights}
        whole = two_model_trips(per_trip, models, groups, planned)
        one_model = sorted({t for _, t in per_trip} - whole - set(left_out))
        per_trip = {k: v for k, v in per_trip.items() if k[1] in whole}
        trips_in = {t for _, t in per_trip}
    return {"use": use, "cells": cells, "per_trip": per_trip, "trips_in": trips_in, "touched": touched,
            "left_out": left_out, "one_model": one_model}


# ----- the within-trip noise table (Gemini's note 29, section 3; the coordinator, note 31, 18 Dec) -----------------
WITHIN_FILE = "within_trip_noise.csv"
WITHIN_QUESTION = ("on this fixed set of trips, could run-to-run episode stochasticity alone explain the observed "
                   "difference?")
WITHIN_COMPARISONS = 3          # the main family's first three: M1, F and C
WITHIN_FIELDS = ("comparison", "models", "question", "label", "goals", "trips", "strata", "strata_that_can_change",
                 "strata_left_out", "k_plus", "k_minus", "discordant", "estimate", "p_within_trip", "method",
                 "var_goal_values", "var_within_trip", "share_within_trip", "share_between_goal", "weights", "note")


def _level(arm_name: str) -> str:
    return arm_name.split("/", 1)[1].split("[", 1)[0]


def within_strata(cells: Mapping[tuple, tuple], weights: Mapping[str, float], model: str, trip: str) -> List[list]:
    """The strata of one (model, trip) of a comparison, each as its equally likely values under its labels permuted
    inside it alone, the observed value first, in the comparison's units (its arm weights applied): arms of one
    setting (M1: U on the four levels) are one block whose cell values are permuted over its arms (24 orders); else
    the arms pair by level (F, C: the arm and U on L3, and on L4), a pair's two runs swapped (a sign flip)."""
    arms = list(weights)
    y = {a: cells[(model, trip, a)][0] for a in arms}
    if len({a.split("/", 1)[0] for a in arms}) == 1:
        return [[float(sum(weights[arms[k]] * y[arms[order[k]]] for k in range(len(arms))))
                 for order in itertools.permutations(range(len(arms)))]]
    by_level: Dict[str, List[str]] = {}
    for a in arms:
        by_level.setdefault(_level(a), []).append(a)
    out = []
    for lv in sorted(by_level):
        pair = sorted(by_level[lv], key=lambda a: -weights[a])
        if len(pair) != 2 or weights[pair[0]] != -weights[pair[1]]:
            raise ValueError(f"the arms on {lv} are not a pair of opposite weights: {pair}")
        x = weights[pair[0]] * (y[pair[0]] - y[pair[1]])
        out.append([float(x), float(-x)])
    return out


def within_trip(rows: List[dict], goal_of: Mapping[str, str], *, m3: str = P.M3_DEFAULT,
                planned: Optional[set] = None, cells: Optional[List[dict]] = None) -> List[dict]:
    """The within-trip noise table (README.md, "Within-trip noise"): for M1, F and C, both models together and each
    alone, whether run-to-run noise alone could give the observed estimate on these fixed trips. The trips, goals
    and weights are the main estimate's (``contrast_trips``: the same selection, so the estimate is tests.csv's; a
    (model, trip) the main estimate leaves out takes its strata out with it, counted in ``strata_left_out``); each
    stratum's labels are permuted inside it (``within_strata``) with its weight fixed, the strata independent
    (``cr_stats.stratified_permutation``: exact, else 200,000 draws). Beside the p: the strata, the discordant
    counts, and the share of the goal values' variance that run noise alone would give (within-trip) against the
    rest (between-goal). No verdict words: it treats the goals and trips as fixed. ``planned`` and ``cells`` as in
    ``test_table``."""
    models = model_order(cells) if cells else model_order(rows)
    scopes = [models] + ([[m] for m in models] if len(models) > 1 else [])
    arms = {r["arm"] for r in _usable(rows)}
    out = []
    for name, weights in list(P.main_tests(m3).items())[:WITHIN_COMPARISONS]:
        block = len({a.split("/", 1)[0] for a in weights}) == 1
        per_unit = 1 if block else len({_level(a) for a in weights})
        discordant = ("k_plus / k_minus: the (trip, model) blocks whose detailed - sketch value is above / below 0"
                      if block else "k_plus / k_minus = n_10 / n_01: the (trip, model, level) pairs where the "
                                    "first arm succeeded and U failed / the reverse")
        for scope in scopes:
            base = {"comparison": name, "models": "+".join(scope), "question": WITHIN_QUESTION,
                    "discordant": discordant}
            unplanned = sorted(a for a in weights if planned is not None and a not in planned)
            lacking = sorted(a for a in weights if a not in arms)
            if unplanned or lacking:
                out.append({**base, "note": f"not planned: the plan has no cells of {', '.join(unplanned)}"
                            if unplanned else f"not run: no runs of {', '.join(lacking)}"})
                continue
            c = contrast_trips(rows, weights, goal_of, scope, "success", cells)
            by: Dict[tuple, List[str]] = {}
            for m, t in sorted(c["per_trip"]):
                by.setdefault((m, goal_of[t]), []).append(t)
            goals = sorted(g for g in {g for _, g in by} if all((m, g) in by for m in scope))
            used = {(m, t) for (m, g), ts in by.items() if g in goals for t in ts}
            left = per_unit * len({u for u in c["touched"] if u[0] in scope} - used)
            if not goals:
                out.append({**base, "strata_left_out": left, "note": "no goal with a value"})
                continue
            options, noise, plus, minus = [], {g: 0.0 for g in goals}, 0, 0
            for g in goals:
                for m in scope:
                    for t in by[(m, g)]:
                        u = 1.0 / (len(goals) * len(scope) * len(by[(m, g)]))
                        for vals in within_strata(c["cells"], weights, m, t):
                            options.append([u * v for v in vals])
                            plus += vals[0] > 1e-12
                            minus += vals[0] < -1e-12
                            noise[g] += (u * len(goals)) ** 2 * float(np.var(vals))
            res = S.stratified_permutation(options)
            values = S.goal_values({k: v for k, v in c["per_trip"].items() if k in used}, goal_of, scope)
            v = np.array([values[g] for g in goals])
            if abs(sum(o[0] for o in options) - float(v.mean())) > 1e-9:       # the strata are the estimate's parts
                raise AssertionError(f"{name} [{'+'.join(scope)}]: the strata do not add up to the estimate")
            observed = float(np.var(v, ddof=1)) if len(v) > 1 else None
            within = float(np.mean(list(noise.values())))
            share = None if not observed else min(1.0, within / observed)
            trips = len({t for _, t in used})
            multi = sum(1 for (m, t, a), (_, n) in c["cells"].items() if (m, t) in used and n > 1)
            out.append({**base, "label": f"treats these {len(goals)} goals and their {trips} trips as fixed; tests "
                                         "run-to-run sampling noise only, not generalization to new goals",
                        "goals": len(goals), "trips": trips, "strata": res["strata"],
                        "strata_that_can_change": res["moving"], "strata_left_out": left, "k_plus": plus,
                        "k_minus": minus, "estimate": float(v.mean()), "p_within_trip": res["p"],
                        "method": res["method"], "var_goal_values": observed, "var_within_trip": within,
                        "share_within_trip": share, "share_between_goal": None if share is None else 1.0 - share,
                        "weights": "the main estimate's: 1 / goals x 1 / models x 1 / the goal's trips of the model "
                                   "(x the arm weights), fixed to each stratum while its labels are permuted inside "
                                   "it",
                        "note": "var_within_trip: the mean over goals of the variance the permutation alone gives a "
                                "goal value (a true difference inside a trip counts as noise here, so the within-trip "
                                "share leans high: an upper estimate of what run noise explains)" + (
                                    f"; {multi} cells hold more than one run: each cell's mean is permuted as one "
                                    "value, so the p is approximate" if multi else "")})
    return out


def within_lines(within: List[dict], failures: Optional[List[dict]] = None) -> List[str]:
    """The summary's lines on the within-trip noise table: per comparison, its line of every model together (the
    first of its lines), with its goals, trips, discordant counts and between-goal share; the p stays in the file
    (Gemini's note 29: the counts and the share go in the main text, the p in the appendix)."""
    lines = []
    for title, table in (("", within), (" (every missing run a failure)", failures)):
        first: Dict[str, dict] = {}
        for r in table or []:
            first.setdefault(r["comparison"], r)
        rows = [r for r in first.values() if r.get("label")]
        if not rows:
            continue
        name = WITHIN_FILE if not title else WITHIN_FILE.replace(".csv", "_missing_as_failures.csv")
        lines.append(f"== within-trip noise{title} ({name}; a diagnostic beside the tests, no test of the claim: each "
                     "line treats its goals and trips as fixed and asks whether run-to-run sampling noise alone could "
                     "give its estimate, not whether it holds for new goals; the p is in the file, not here)")
        for r in rows:
            share = "" if r["share_between_goal"] is None else (
                f"; between-goal share of the goal values' variance {100 * r['share_between_goal']:.0f} %")
            lines.append(f"  {r['comparison'].split(' ', 1)[0]} [{r['models']}]: {r['goals']} goals, {r['trips']} "
                         f"trips; k+ {r['k_plus']}, k- {r['k_minus']} of {r['strata']} strata "
                         f"({r['strata_left_out']} left out){share}")
        lines.append("")
    return lines


def recovered_share(rows, goal_of, models, which: str = P.M3_DEFAULT, seed=S.SEED, resamples=S.BOOT,
                    planned: Optional[List[dict]] = None) -> dict:
    """(skill - U) / (told - U) on sketches: the ratio of the goal means, with a percentile interval over goals (the
    draws whose denominator is 0 have no ratio)."""
    plan = P.recovered(which)
    num = contrast(rows, plan["numerator"], goal_of, models, planned=planned)["goals"]
    den = contrast(rows, plan["denominator"], goal_of, models, planned=planned)["goals"]
    goals = sorted(set(num) & set(den))
    if len(goals) < 2:
        return {"arm": which, "goals": len(goals), "share": None, "lo": None, "hi": None}
    a, b = np.array([num[g] for g in goals]), np.array([den[g] for g in goals])
    share = float(a.mean() / b.mean()) if b.mean() != 0 else None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(goals), size=(resamples, len(goals)))
    bm = b[idx].mean(axis=1)
    ratios = np.where(bm != 0, a[idx].mean(axis=1) / np.where(bm != 0, bm, 1.0), np.nan)
    ratios = ratios[np.isfinite(ratios)]
    if not len(ratios):
        return {"arm": which, "goals": len(goals), "share": share, "lo": None, "hi": None}
    return {"arm": which, "goals": len(goals), "share": share, "lo": float(np.quantile(ratios, 0.025)),
            "hi": float(np.quantile(ratios, 0.975))}


def model_order(rows) -> List[str]:
    """The models of ``rows``: the plan's first (``cr_plan.MODELS``), then any other in sorted order."""
    present = {r["model"] for r in rows}
    return [m for m in P.MODELS if m in present] + sorted(present - set(P.MODELS), key=str)


def test_table(rows: List[dict], goal_of: Mapping[str, str], *, m3: str = P.M3_DEFAULT,
               planned: Optional[set] = None, cells: Optional[List[dict]] = None) -> List[dict]:
    """Every comparison of the plan. ``planned``: the arms the plan has cells of (the results file); a comparison
    with an arm outside it is "not planned", one whose arms are planned but have no run is "not run". ``cells``: the
    results file's cells of the study, so a trip whose runs are all missing is counted as left out too. The models are
    the plan's (its cells'; without cells, the runs'): when a model's runs are all missing, the line of both models
    together reads n 0, not tested, and the other model's own line stays exploratory (Gemini's S7)."""
    models = model_order(cells) if cells else model_order(rows)
    scopes = [models] + ([[m] for m in models] if len(models) > 1 else [])
    arms = {r["arm"] for r in _usable(rows)}
    out = []
    plan = [("main", n, w) for n, w in P.main_tests(m3).items()]
    plan += [("secondary", n, w) for n, w in P.secondary_tests(m3).items()]
    plan += [("exploratory", n, w) for n, w in P.exploratory_tests(m3).items()]
    plan += [("exploratory", f"E SPL: {n}", w) for n, w in list(P.main_tests(m3).items())
             + list(P.secondary_tests(m3).items())]
    for family, name, weights in plan:
        value = "spl" if name.startswith("E SPL") else "success"
        unplanned = sorted(a for a in weights if planned is not None and a not in planned)
        missing = sorted(a for a in weights if a not in arms)
        for scope in scopes:
            fam = family if scope == models else "exploratory"
            base = {"family": fam, "comparison": name, "measure": value, "models": "+".join(scope)}
            if unplanned or missing:
                why = (f"not planned: the plan has no cells of {', '.join(unplanned)}" if unplanned else
                       f"not run: no runs of {', '.join(missing)}")
                out.append({**base, "units": "goals", "note": why})
                continue
            c = contrast(rows, weights, goal_of, scope, value, P.MARGIN[value], cells)
            for units, key in (("goals", "over_goals"), ("areas", "over_areas")):
                t, sf = c[key]["t"], c[key]["sign_flip"]
                lo_b, hi_b = c[key]["bootstrap_95"]
                eq = c[key].get("equivalence") or {}
                out.append({**base, "family": fam if units == "goals" else "exploratory", "units": units,
                            "n": t["n"], "trips": c["trips"], "trips_left_out": len(c["trips_left_out"]),
                            "trips_one_model": len(c["trips_one_model"]) if len(scope) > 1 else None,
                            "runs": c["runs"], "estimate": t["mean"],
                            "lo": t["lo"], "hi": t["hi"], "p_t": t["p"], "p_sign_flip": sf["p"],
                            "sign_flip": sf["method"], "boot_lo": lo_b, "boot_hi": hi_b,
                            "lo90": eq.get("lo90"), "hi90": eq.get("hi90"),
                            "equivalent": eq.get("equivalent"),
                            "note": "; ".join(x for x in (
                                f"left out (a run missing): {', '.join(c['trips_left_out'])}"
                                if c["trips_left_out"] else "",
                                f"one model only, in that model's own line: {', '.join(c['trips_one_model'])}"
                                if c["trips_one_model"] else "") if x)})
    return out


# ----- the main family without the trips whose G* walk goes through a solid (W3's list; the coordinator, 18 Dec) --
SOLID_FILE = HERE / "trips_way_through_solid.csv"   # W3's list (reports/W3/final), pinned; plan.json keeps its sha256


def solid_trips(path: Path = SOLID_FILE) -> List[str]:
    """The trips of W3's list: their shortest walk on the ground truth (G*) goes through a wall or a lower solid."""
    with path.open(newline="", encoding="utf-8") as fh:
        return sorted({r["trip"] for r in csv.DictReader(fh)})


# The twelve trips through a solid stay in, the main results also shown without them (descriptive): decided by
# the lead of the repair.
def without_solid(rows: List[dict], goal_of: Mapping[str, str], *, m3: str = P.M3_DEFAULT,
                  planned: Optional[set] = None, cells: Optional[List[dict]] = None,
                  trips: Optional[Iterable[str]] = None) -> List[dict]:
    """Descriptive lines (no p, no verdict words): each main comparison, every model together, over goals, without
    the trips of W3's list (``trips``; default ``solid_trips()``), their runs and cells left out: its estimate and
    95 % t interval, the goals and trips it keeps, and in its note the listed trips it used and the goals lost with
    them (a goal all of whose trips are listed)."""
    trips = solid_trips() if trips is None else sorted(set(trips))
    drop = set(trips)
    kept = [r for r in rows if r["trip"] not in drop]
    kept_cells = None if cells is None else [c for c in cells if c["trip"] not in drop]
    models = model_order(cells) if cells else model_order(rows)
    arms = {r["arm"] for r in _usable(rows)}
    out = []
    for name, weights in P.main_tests(m3).items():
        base = {"family": "descriptive", "measure": "success", "models": "+".join(models), "units": "goals",
                "without": SOLID_FILE.name,
                "comparison": f"{name} [without the {len(trips)} trips whose G* walk goes through a solid]"}
        unplanned = sorted(a for a in weights if planned is not None and a not in planned)
        lacking = sorted(a for a in weights if a not in arms)
        if unplanned or lacking:
            out.append({**base, "note": f"not planned: the plan has no cells of {', '.join(unplanned)}"
                        if unplanned else f"not run: no runs of {', '.join(lacking)}"})
            continue
        full = contrast_trips(rows, weights, goal_of, models, "success", cells)
        c = contrast(kept, weights, goal_of, models, "success", None, kept_cells)
        removed = sorted(full["trips_in"] & drop)
        lost = len(set(S.goal_values(full["per_trip"], goal_of, models)) - set(c["goals"]))
        t = c["over_goals"]["t"]
        out.append({**base, "n": t["n"], "trips": c["trips"], "trips_left_out": len(c["trips_left_out"]),
                    "trips_one_model": len(c["trips_one_model"]) if len(models) > 1 else None, "runs": c["runs"],
                    "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
                    "note": f"descriptive, no test: without the {len(trips)} trips of {SOLID_FILE.name} (W3: their "
                            f"G* walk goes through a wall or a lower solid); {len(removed)} of them among this "
                            f"comparison's trips{': ' + ', '.join(removed) if removed else ''}; goals lost with "
                            f"them {lost}"})
    return out


def solid_lines(tests: List[dict]) -> List[str]:
    """The summary's lines on ``without_solid``: estimate, interval and counts, no p, no verdict words."""
    rows = [r for r in tests if r["family"] == "descriptive" and "G* walk goes through a solid" in r["comparison"]]
    if not rows:
        return []
    lines = [f"== descriptive: the main family {rows[0]['comparison'].rsplit('[', 1)[1].rstrip(']')} (W3's list, "
             f"{SOLID_FILE.name}; both models together, over goals; estimates and 95 % intervals, no p, no verdict "
             "words)"]
    for r in rows:
        name = r["comparison"].split(" ", 1)[0]
        if r.get("estimate") is None or r.get("lo") is None:
            lines.append(f"  {name}: {r.get('note') or 'no value'}" + (
                "" if r.get("estimate") is None else f" (estimate {r['estimate']:+.3f}, goals {r['n']})"))
            continue
        lines.append(f"  {name}: {r['estimate']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (goals {r['n']}, trips "
                     f"{r['trips']}, runs {r['runs']}); {r['note'].split('; ', 1)[1]}")
    lines.append("")
    return lines


# ----- M1 and the path-efficiency lines without the trips whose L0 or L1 text route is over 1.5 times L* (W7's list;
# the coordinator, 18 Dec) -----------------------------------------------------------------------------------------
LONG_ROUTE_FILE = HERE / "trips_long_text_route.csv"    # W7's list (its final table, 19 Dec), pinned; plan.json keeps
# its sha256. Until W7's list comes it is a made-up stand-in of no study trip (ZA, ZB), so its lines leave nothing out.
LONG_ROUTE_WORDS = "whose L0 or L1 text route is over 1.5 times L*"


def long_route_trips(path: Optional[Path] = None) -> List[str]:
    """The trips of W7's list (the coordinator's rule, 18 Dec): the L0 or L1 text route is over 1.5 times the row's
    frozen ``ref_length_m`` (L* of the rows of record, the length the walk cap and the path efficiency use), and W7's
    cause class says the text's goal place stands elsewhere on the goal (its kinds 1 to 3)."""
    with Path(path or LONG_ROUTE_FILE).open(newline="", encoding="utf-8") as fh:
        return sorted({r["trip"] for r in csv.DictReader(fh)})


def long_route_comparisons(m3: str = P.M3_DEFAULT) -> List[Tuple[str, Mapping[str, float], str]]:
    """What is described without W7's trips (the coordinator, 18 Dec): (name, weights, measure) of the main test M1's
    success difference, then the path-efficiency line (SPL) of every main and secondary comparison, named as the table
    names it ("E SPL: <comparison>")."""
    first, weights = next(iter(P.main_tests(m3).items()))
    return [(first, weights, "success")] + [(f"E SPL: {n}", w, "spl") for n, w in
                                            list(P.main_tests(m3).items()) + list(P.secondary_tests(m3).items())]


def without_long_route(rows: List[dict], goal_of: Mapping[str, str], *, m3: str = P.M3_DEFAULT,
                       planned: Optional[set] = None, cells: Optional[List[dict]] = None,
                       trips: Optional[Iterable[str]] = None) -> List[dict]:
    """Descriptive lines (no p, no verdict words), every model together, over goals: each of
    ``long_route_comparisons`` with all trips (``with_*``) and without the trips of W7's list (``trips``; default
    ``long_route_trips()``), their runs and cells left out; its note names the listed trips the comparison used and
    counts the goals lost with them. A family of its own: it leaves out W7's trips alone, never W3's
    (``without_solid``), and each line names its list in ``without``."""
    trips = long_route_trips() if trips is None else sorted(set(trips))
    drop = set(trips)
    kept = [r for r in rows if r["trip"] not in drop]
    kept_cells = None if cells is None else [c for c in cells if c["trip"] not in drop]
    models = model_order(cells) if cells else model_order(rows)
    arms = {r["arm"] for r in _usable(rows)}
    in_round = len(drop & {r["trip"] for r in rows} | drop & {c["trip"] for c in cells or []})
    out = []
    for name, weights, value in long_route_comparisons(m3):
        base = {"family": "descriptive", "measure": value, "models": "+".join(models), "units": "goals",
                "without": LONG_ROUTE_FILE.name, "listed": len(trips), "listed_in_round": in_round,
                "comparison": f"{name} [without the {len(trips)} trips {LONG_ROUTE_WORDS}]"}
        unplanned = sorted(a for a in weights if planned is not None and a not in planned)
        lacking = sorted(a for a in weights if a not in arms)
        if unplanned or lacking:
            out.append({**base, "note": f"not planned: the plan has no cells of {', '.join(unplanned)}"
                        if unplanned else f"not run: no runs of {', '.join(lacking)}"})
            continue
        full_trips = contrast_trips(rows, weights, goal_of, models, value, cells)
        full = contrast(rows, weights, goal_of, models, value, None, cells)
        c = contrast(kept, weights, goal_of, models, value, None, kept_cells)
        removed = sorted(full_trips["trips_in"] & drop)
        lost = len(set(full["goals"]) - set(c["goals"]))
        t, whole = c["over_goals"]["t"], full["over_goals"]["t"]
        out.append({**base, "n": t["n"], "trips": c["trips"], "trips_left_out": len(c["trips_left_out"]),
                    "trips_one_model": len(c["trips_one_model"]) if len(models) > 1 else None, "runs": c["runs"],
                    "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
                    "with_n": whole["n"], "with_trips": full["trips"], "with_runs": full["runs"],
                    "with_estimate": whole["mean"], "with_lo": whole["lo"], "with_hi": whole["hi"],
                    "note": f"descriptive, no test: without the {len(trips)} trips of {LONG_ROUTE_FILE.name} (W7: the "
                            "text's goal place stands elsewhere on the goal, so their L0 or L1 text route is over 1.5 "
                            f"times L*); {len(removed)} of them among this comparison's trips"
                            f"{': ' + ', '.join(removed) if removed else ''}; goals lost with them {lost}"})
    return out


def _estimate_words(est, lo, hi) -> str:
    if est is None:
        return "no value"
    return f"{est:+.3f}" + (" (no interval)" if lo is None else f" [{lo:+.3f}, {hi:+.3f}]")


def long_route_lines(tests: List[dict]) -> List[str]:
    """The summary's part on ``without_long_route``, apart from W3's (``solid_lines``): each line with all trips and
    without W7's, estimates, intervals and counts, no p, no verdict words."""
    rows = [r for r in tests if r["family"] == "descriptive" and r.get("without") == LONG_ROUTE_FILE.name]
    if not rows:
        return []
    lines = [f"== descriptive: M1 and the path-efficiency (SPL) lines, with all trips and without the "
             f"{rows[0]['listed']} trips {LONG_ROUTE_WORDS} (W7's list, {LONG_ROUTE_FILE.name}, "
             f"{rows[0]['listed_in_round']} of them in this round's trips; both models together, over goals; "
             "estimates and 95 % intervals, no p, no verdict words)"]
    for r in rows:
        name = r["comparison"].split(" [without the ")[0]
        short = (f"SPL {name[len('E SPL: '):].split(' ', 1)[0]}" if name.startswith("E SPL: ")
                 else f"{name.split(' ', 1)[0]} success")
        if r.get("estimate") is None and r.get("with_estimate") is None:
            lines.append(f"  {short}: {r.get('note') or 'no value'}")
            continue
        whole = _estimate_words(r.get("with_estimate"), r.get("with_lo"), r.get("with_hi"))
        part = _estimate_words(r.get("estimate"), r.get("lo"), r.get("hi"))
        lines.append(f"  {short}: all trips {whole} (goals {r.get('with_n')}, trips {r.get('with_trips')}); without "
                     f"them {part} (goals {r.get('n')}, trips {r.get('trips')}, runs {r.get('runs')}); "
                     f"{r['note'].split('; ', 1)[1]}")
    lines.append("")
    return lines


# ----- the three subsets fixed before any paid run (docs/CLEAN_ROUND_TRIP_SET.md, "What the analysis does with a row
# property"; the lead of the repair, 18 Dec): each a check of how much a result leans on the sketches' rows, none a
# second headline ----------------------------------------------------------------------------------------------------
JUDGMENT_FILE = ROOT / TS.JUDGMENT          # the checkout's pinned judgment table (the driver's gate reads the same)
REFERENCE_METHOD = "ideal_reader"           # the reference reader (harnesses/reference/ideal_reader): rules, no model
READER, MARK, STRICT = "the reference reader arrives", "the mark is sound", "the strict subset"
SUBSET_FILE, REFERENCE_FILE = "cells_subsets.csv", "reference_reader.csv"
REFERENCE_FIELDS = ("trip", "level", "arrived", "end_reason", "class_d", "run", "code_commit")
SUBSET_RULE = ("a trip is in a comparison only when the cell of every arm of the comparison is in the subset, so both "
               "sides are the same trips; a cell without a map level (the map withheld) has no text and no mark and is "
               "in both subsets of cells")


def reference_cells(folder: Path, identity: Optional[Mapping] = None, readers: Iterable[str] = ()) \
        -> Tuple[Dict[Tuple[str, str], bool], List[dict]]:
    """The reference reader's free runs under ``folder``: ({(trip, level): arrived}, their lines ``REFERENCE_FIELDS``
    sorted by trip and level). Arrived is the scorer's success, as for every run. Refused: a scored record there that
    is not the reference reader's (``ids.method``), a run that is not sealed or that the integrity rule refuses, one
    made by another code commit than the clean round's (``identity``; an old round names none), one that is not the
    arm "position told always" on a level L0 to L4 with the map shown, one that read its map by another map reader
    than the round's runs did (``readers``: their records' ``identity.map_reader``; the reference follows the text
    the arms were sent, or it is no reference for them), and two runs of one trip and level that both count. A
    class-D run says nothing of the reader: its line is kept, its cell has no reference run unless another run of
    the cell counts. A run outside the six test areas is not read here (the blocked-way arm has its own table)."""
    readers = sorted(set(readers))
    lines: Dict[Tuple[str, str], List[dict]] = {}
    for f in sorted(Path(folder).rglob(str(RECORD))):
        run = f.parent.parent
        r = read_run(run)
        if r is None:
            continue
        method = ((_json(f) or {}).get("ids") or {}).get("method")
        if method != REFERENCE_METHOD:
            raise SystemExit(f"refused: {run} is a run of {method!r}, not of the reference reader ({REFERENCE_METHOD}): "
                             "--reference-runs takes its free runs alone")
        if r["excluded"]:
            continue
        if r["refusal"]:
            raise SystemExit(f"refused: the reference reader's run {r['run']}: {r['refusal']}")
        other = round_problem({"ids": {"method_commit": r["code_commit"]}}, identity) if identity else None
        if other:
            raise SystemExit(f"refused: the reference reader's run {r['run']}: {other}")
        level = r["map"]
        if level not in P.LEVELS or r["arm"] != P.arm(P.TOLD, level):
            raise SystemExit(f"refused: the reference reader's run {r['run']} is the arm {r['arm']}, not "
                             f"{P.arm(P.TOLD, 'L0')} to {P.arm(P.TOLD, 'L4')}: the reader reads its told pose and the "
                             "level's text, shown")
        if readers and r["map_reader"] not in readers:
            raise SystemExit(f"refused: the reference reader's run {r['run']} read its map by {r['map_reader']!r}, the "
                             f"round's runs by {', '.join(readers)}: it must follow the text the arms were sent "
                             "(its option map_reader)")
        lines.setdefault((r["trip"], level), []).append({
            "trip": r["trip"], "level": level, "arrived": None if r["class_d"] else bool(r["success"]),
            "end_reason": r["end_reason"], "class_d": r["class_d"], "run": r["run"], "code_commit": r["code_commit"]})
    arrived: Dict[Tuple[str, str], bool] = {}
    for cell, runs in lines.items():
        counted = [ln for ln in runs if not ln["class_d"]]
        if len(counted) > 1:
            raise SystemExit(f"refused: the reference reader has {len(counted)} runs of {cell[0]} on {cell[1]} "
                             f"({', '.join(ln['run'] for ln in counted)}): one run a cell")
        if counted:
            arrived[cell] = counted[0]["arrived"]
    return arrived, [ln for cell in sorted(lines) for ln in lines[cell]]


CLOSURE_REFERENCE_FILE = "closures_reference.csv"       # the reference reader's own walks of the blocked-way pairs


def plan_closure_trips(plan_file: Optional[Path] = None, root: Optional[Path] = None) -> Dict[Tuple[str, str], dict]:
    """{(area, slot): {"pair", "trip", "closure", "silent", "open", "blocked"}} of the blocked-way trip sets of the
    plan pinned beside the analysis (``PLAN_FILE``), read as the driver reads them (``scripts/clean_round.py``,
    ``trips_of``): each trip of the area's closure record (pinned by the area's manifest, its sha256 checked) that
    the set names, with its closure's silent level and the two worlds' identities (``world_sha256``: open, the
    world as mapped; blocked, its closure's). {} for a plan without such a set. Refused: a record that is not the
    one the manifest pins, a named trip the record lacks, and two different pairs on one slot (a run's record names
    its pair by its slot)."""
    plan = json.loads(Path(plan_file or PLAN_FILE).read_text(encoding="utf-8"))
    root = Path(root or ROOT)
    out: Dict[Tuple[str, str], dict] = {}
    for name, ts in sorted((plan.get("trip_sets") or {}).items()):
        if not isinstance(ts, dict) or "closures" not in ts:
            continue
        area = str(ts["closures"])
        manifest = _json(root / plan.get("area_manifests", "data/mapladder") / f"area_ml{area}.json") or {}
        pin = manifest.get("closures") or {}
        record = root / str(pin.get("file", ""))
        if not pin or not record.is_file():
            raise SystemExit(f"refused: trip set {name}: this checkout holds no closure record of area {area}")
        if _sha256(record) != pin.get("sha256"):
            raise SystemExit(f"refused: trip set {name}: {record} is not the record the manifest pins")
        rec = json.loads(record.read_text(encoding="utf-8"))
        closures = {c["id"]: c for c in rec["closures"]}
        picked = ts.get("trip_ids")
        found = set()
        for t in rec["trips"]:
            if (ts.get("set") and t.get("set") != ts["set"]) or (picked is not None and t["id"] not in picked):
                continue
            silent = (closures[t["closure"]].get("silent") or {}).get("level")
            if ts.get("with_silent_map") and not silent:
                continue
            key = (area, f"{int(t['slot']):04d}")
            pair = {"pair": f"{t['id']}:{t['closure']}", "trip": t["id"], "closure": t["closure"],
                    "silent": silent, "open": t["worlds"]["W0"]["world_sha256"],
                    "blocked": t["worlds"]["W_c"]["world_sha256"]}
            if out.get(key, pair) != pair:             # (the same pair in two sets of the plan is one pair)
                raise SystemExit(f"refused: trip set {name}: {t['id']} and {out[key]['trip']} share the slot "
                                 f"{key[1]} of area {area}: a run's record names its pair by its slot")
            found.add(t["id"])
            out[key] = pair
        if picked is not None and set(picked) - found:
            raise SystemExit(f"refused: trip set {name}: the record has no usable trip {sorted(set(picked) - found)}")
    return out


def reference_closure_lines(folder: Path, trips: Mapping[Tuple[str, str], dict], identity: Optional[Mapping] = None,
                            readers: Iterable[str] = (), branches: Optional[Mapping[str, dict]] = None) -> List[dict]:
    """The reference reader's free runs of the blocked-way arm under ``folder``, as lines of the arm's table
    (``CLOSURE_FIELDS``) with the model ``cr_closures.REFERENCE``: its own table, never joined to the arm's. A run
    is of the arm when its area is the building of ``trips`` (``plan_closure_trips``), its slot a pair's, and its
    level one that draws the way (L0) or leaves a way out (``SILENT_LEVEL``); every other run there is not read
    here (the runs of the six test areas are ``reference_cells``'; a run of the building that is no cell of the
    arm enters no line, and a cell the reader did not walk is named in its line). Its pair is the trip of its
    slot; its map is the way drawn or left out; its world is read from its record (``identity.world_sha256``): the
    open one, or the one its pair's closure blocks. Checked as every reference run (``reference_cells``): the
    reader's own method, sealed, the integrity rule, the clean round's code commit, the arm's setting
    (``cr_plan.CLOSURE_SETTING``), the map reader of the round's runs. Refused besides, because such a run could
    be read as a cell it is not: a level that leaves out another way than its pair's, another world than its
    pair's two (a record that names none included), and two counted runs of one cell. A class-D run says nothing
    of the reader and gives no line. The goal is named by its first trip, never by its label."""
    import cr_closures as closures
    readers = sorted(set(readers))
    lines, seen = [], {}
    for f in sorted(Path(folder).rglob(str(RECORD))):
        run = f.parent.parent
        r = read_run(run)
        if r is None:
            continue
        rec = _json(f) or {}
        ids, out = rec.get("ids") or {}, rec.get("outcome") or {}
        if ids.get("method") != REFERENCE_METHOD:
            raise SystemExit(f"refused: {run} is a run of {ids.get('method')!r}, not of the reference reader "
                             f"({REFERENCE_METHOD}): --reference-runs takes its free runs alone")
        level = str(ids.get("map_level"))
        trip = trips.get((r["area"], EPISODE_RE.match(str(ids.get("episode_id"))).group("slot")))
        if trip is None or not (level == "L0" or SILENT_LEVEL.match(level)):
            continue                       # no cell of the arm (another slot or map of the building): not read here
        if r["refusal"]:
            raise SystemExit(f"refused: the reference reader's run {r['run']}: {r['refusal']}")
        other = round_problem({"ids": {"method_commit": r["code_commit"]}}, identity) if identity else None
        if other:
            raise SystemExit(f"refused: the reference reader's run {r['run']}: {other}")
        if r["setting"] != P.CLOSURE_SETTING:
            raise SystemExit(f"refused: the reference reader's run {r['run']} is setting {r['setting']!r}; the "
                             f"blocked-way arm runs {P.CLOSURE_SETTING}")
        if readers and r["map_reader"] not in readers:
            raise SystemExit(f"refused: the reference reader's run {r['run']} read its map by {r['map_reader']!r}, the "
                             f"round's runs by {', '.join(readers)}: it must follow the text the arms were sent "
                             "(its option map_reader)")
        if level not in ("L0", trip["silent"]):
            raise SystemExit(f"refused: the reference reader's run {r['run']} is on level {level}, which leaves out "
                             f"another way than the one of its pair {trip['pair']} ({trip['silent']})")
        world_id = (rec.get("identity") or {}).get("world_sha256")
        world = {trip["open"]: closures.OPEN, trip["blocked"]: closures.BLOCKED}.get(world_id)
        if world is None:
            named = str(world_id)[:12] if world_id else "not named"
            raise SystemExit(f"refused: the reference reader's run {r['run']} was made in the world {named}, which "
                             f"is neither the open world of pair {trip['pair']} nor the one its closure blocks")
        if r["class_d"]:
            continue
        cell = (trip["pair"], closures.DRAWN if level == "L0" else closures.LEFT_OUT, world)
        if cell in seen:
            raise SystemExit(f"refused: the reference reader has two runs of {cell[0]} with {cell[1]} in the "
                             f"{cell[2]} world ({seen[cell]}, {r['run']}): one run a cell")
        seen[cell] = r["run"]
        spl = out.get("spl")
        if spl is None and out.get("success") is False:
            spl = 0.0                      # as in the arm's table: a run that did not arrive counts with SPL 0
        lines.append({"run": r["run"], "pair": cell[0], "closure": trip["closure"],
                      "unit": pair_unit((branches or {}).get(cell[0])), "start": trip["trip"],
                      "goal": ((_json(run / TRUTH) or {}).get("goal") or {}).get("label_id"), "map": cell[1],
                      "world": world, "model": closures.REFERENCE, "repeat": ids.get("repeat"), "spl": spl,
                      "success": out.get("success"), "path_length_m": out.get("path_length_m"),
                      "ref_length_m": out.get("ref_length_m")})
    first: Dict[object, str] = {}          # a goal is named by its first trip, never its label (as the arm's table)
    for ln in lines:
        first[ln["goal"]] = min(first.get(ln["goal"], ln["start"]), ln["start"])
    for ln in lines:
        ln["goal"] = first[ln["goal"]]
    return sorted(lines, key=lambda ln: (ln["pair"], ln["map"], ln["world"]))


def read_judgment(path: Path) -> dict:
    """The judgment table at ``path``, checked (``trip_set.judgment_problems``); refused when it does not hold."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"refused: the judgment table {path} cannot be read ({exc})")
    problems = TS.judgment_problems(doc)
    if problems:
        raise SystemExit(f"refused: the judgment table {path}: " + "; ".join(problems))
    return doc


def subsets_of(judgment: Optional[Mapping] = None, reference: Optional[Mapping[Tuple[str, str], bool]] = None, *,
               judgment_words: str = "", reference_words: str = "") -> List[dict]:
    """The three subsets, in the page's order: [{"name", "by" ("cells": (trip, level) pairs; "trips"), "inside" (the
    cells or trips in it), "known" (those its source says anything of), "missing" (why it is not computed, or None),
    "source" (words for the summary)}]. The reference reader arrives: the cells whose free run of the reader arrived
    (``reference``, from ``reference_cells``). The mark is sound and the strict subset: read off the judgment by the
    trip set's own functions (``trip_set.mark_sound_cells``, ``strict_trips``). A subset whose source is not given is
    not computed, and its lines say so."""
    out = []
    if reference is None:
        out.append({"name": READER, "by": "cells", "inside": set(), "known": set(),
                    "missing": "no free runs of the reference reader given (--reference-runs)", "source": ""})
    else:
        inside = {c for c, ok in reference.items() if ok}
        out.append({"name": READER, "by": "cells", "inside": inside, "known": set(reference), "missing": None,
                    "source": f"{len(reference)} cells with a free run of the reference reader, {len(inside)} of them "
                              f"arrived{reference_words}; a cell without such a run is not in the subset"})
    if judgment is None:
        why = f"no judgment table (--judgment; the checkout's pinned one is {TS.JUDGMENT})"
        out += [{"name": n, "by": by, "inside": set(), "known": set(), "missing": why, "source": ""}
                for n, by in ((MARK, "cells"), (STRICT, "trips"))]
    else:
        sound, strict = TS.mark_sound_cells(judgment), set(TS.strict_trips(judgment))
        judged = set(judgment["trips"])
        out.append({"name": MARK, "by": "cells", "inside": sound, "missing": None,
                    "known": {(t, lv) for t in judged for lv in TS.LEVELS},
                    "source": f"rule 1 ok on {len(sound)} of the {len(judged) * len(TS.LEVELS)} cells of the "
                              f"{len(judged)} judged trips{judgment_words}"})
        out.append({"name": STRICT, "by": "trips", "inside": strict, "known": judged, "missing": None,
                    "source": f"rule 1 ok on all five levels on {len(strict)} of the {len(judged)} judged trips"
                              f"{judgment_words}"})
    return out


def _in_subset(sub: Mapping, trip: str, level: str, key: str = "inside") -> bool:
    """Whether the cell (trip, level) is in the subset (``key`` "known": whether its source says anything of it). A
    cell without a map level is in every subset of cells (``SUBSET_RULE``)."""
    if sub["by"] == "trips":
        return trip in sub[key]
    return level not in P.LEVELS or (trip, level) in sub[key]


def subset_comparisons(m3: str = P.M3_DEFAULT) -> List[Tuple[str, Mapping[str, float]]]:
    """What is described on each subset: every main and secondary comparison of the main study (success)."""
    return list(P.main_tests(m3).items()) + list(P.secondary_tests(m3).items())


def on_subsets(rows: List[dict], goal_of: Mapping[str, str], subsets: Sequence[Mapping], *, m3: str = P.M3_DEFAULT,
               planned: Optional[set] = None, cells: Optional[List[dict]] = None) -> List[dict]:
    """Descriptive lines (no p, no verdict words), every model together, over goals: each of ``subset_comparisons``
    on each subset, beside the same with all trips (``with_*``). A trip is in a line only when the cell of every arm
    of the comparison is in the subset (``SUBSET_RULE``): its runs and cells are left out otherwise, as a listed trip
    is in ``without_solid``. The note names the trips of the comparison that are out, how many of those for want of a
    source (no reference run; a trip the judgment does not judge), and the goals lost with them."""
    models = model_order(cells) if cells else model_order(rows)
    arms = {r["arm"] for r in _usable(rows)}
    out = []
    for sub in subsets:
        for name, weights in subset_comparisons(m3):
            base = {"family": "descriptive", "measure": "success", "models": "+".join(models), "units": "goals",
                    "subset": sub["name"], "comparison": f"{name} [on the subset: {sub['name']}]"}
            unplanned = sorted(a for a in weights if planned is not None and a not in planned)
            lacking = sorted(a for a in weights if a not in arms)
            if unplanned or sub["missing"] or lacking:       # not planned first: no source would change that
                out.append({**base, "note": f"not planned: the plan has no cells of {', '.join(unplanned)}"
                            if unplanned else f"not computed: {sub['missing']}" if sub["missing"] else
                            f"not run: no runs of {', '.join(lacking)}"})
                continue
            levels = sorted({_level(a) for a in weights})
            full_trips = contrast_trips(rows, weights, goal_of, models, "success", cells)
            full = contrast(rows, weights, goal_of, models, "success", None, cells)
            touched = {t for _, t in full_trips["touched"]}
            drop = {t for t in touched if not all(_in_subset(sub, t, lv) for lv in levels)}
            unknown = {t for t in drop if not all(_in_subset(sub, t, lv, "known") for lv in levels)}
            kept = [r for r in rows if r["trip"] not in drop]
            kept_cells = None if cells is None else [c for c in cells if c["trip"] not in drop]
            c = contrast(kept, weights, goal_of, models, "success", None, kept_cells)
            removed = sorted(full_trips["trips_in"] & drop)
            lost = len(set(full["goals"]) - set(c["goals"]))
            t, whole = c["over_goals"]["t"], full["over_goals"]["t"]
            out.append({**base, "n": t["n"], "trips": c["trips"], "trips_left_out": len(c["trips_left_out"]),
                        "trips_one_model": len(c["trips_one_model"]) if len(models) > 1 else None, "runs": c["runs"],
                        "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
                        "with_n": whole["n"], "with_trips": full["trips"], "with_runs": full["runs"],
                        "with_estimate": whole["mean"], "with_lo": whole["lo"], "with_hi": whole["hi"],
                        "trips_out": len(removed), "trips_out_no_source": len(set(removed) & unknown),
                        "note": f"descriptive, no test: on the subset \"{sub['name']}\" (fixed before the round, "
                                "docs/CLEAN_ROUND_TRIP_SET.md); " + (
                                    f"all {len(full_trips['trips_in'])} trips of this comparison are in it"
                                    if not removed else
                                    f"{len(removed)} of this comparison's {len(full_trips['trips_in'])} trips "
                                    f"{'is' if len(removed) == 1 else 'are'} out: {', '.join(removed)}; of them for "
                                    f"want of a source {len(set(removed) & unknown)}; goals lost with them {lost}")})
    return out


def subset_cells(rows: List[dict], goal_of: Mapping[str, str], subsets: Sequence[Mapping],
                 cells: Optional[List[dict]] = None) -> List[dict]:
    """The per-arm table (``cell_table``) on each computed subset: every arm's runs whose cell is in it, the subset
    named in ``subset``. On a subset of cells the trips differ from arm to arm (each arm keeps the trips whose cell
    of its own level is in the subset); on the strict subset they are the same in every arm."""
    out = []
    for sub in subsets:
        if sub["missing"]:
            continue
        mine = [r for r in rows if _in_subset(sub, r["trip"], _level(r["arm"]))]
        out += [{"subset": sub["name"], **row} for row in cell_table(mine, goal_of, None, cells)]
    return out


def subset_lines(tests: List[dict], subsets: Sequence[Mapping]) -> List[str]:
    """The summary's part on ``on_subsets``: per subset its source, then each comparison on the subset and with all
    trips; estimates, intervals and counts, no p, no verdict words."""
    rows = [r for r in tests if r["family"] == "descriptive" and r.get("subset")]
    if not rows:
        return []
    lines = ["== descriptive: the main and secondary comparisons on the three subsets fixed before the round "
             "(docs/CLEAN_ROUND_TRIP_SET.md; both models together, over goals; estimates and 95 % intervals, no p, no "
             f"verdict words; none is a second headline; {SUBSET_RULE})"]
    for sub in subsets:
        lines.append(f" -- {sub['name']}: " + (f"not computed: {sub['missing']}" if sub["missing"] else sub["source"]))
        if sub["missing"]:
            continue
        for r in rows:
            if r["subset"] != sub["name"]:
                continue
            short = r["comparison"].split(" ", 1)[0]
            if r.get("estimate") is None and r.get("with_estimate") is None:
                lines.append(f"  {short}: {r.get('note') or 'no value'}")
                continue
            whole = _estimate_words(r.get("with_estimate"), r.get("with_lo"), r.get("with_hi"))
            part = _estimate_words(r.get("estimate"), r.get("lo"), r.get("hi"))
            lines.append(f"  {short}: on the subset {part} (goals {r.get('n')}, trips {r.get('trips')}, runs "
                         f"{r.get('runs')}); all trips {whole} (goals {r.get('with_n')}, trips {r.get('with_trips')}); "
                         f"{r['note'].split('; ', 1)[1]}")
    lines.append("")
    return lines


def closure_placeholders() -> List[dict]:
    """B1 and B2 when no closure table is given: they keep their places in the secondary family."""
    return [{"family": "secondary", "comparison": name, "measure": "spl_world", "models": "+".join(P.MODELS),
             "units": "closures", "note": "not run: no closure table given"} for name in P.CLOSURE_SECONDARY]


def holm_family(rows: List[dict], fam: str, m3: str = P.M3_DEFAULT) -> None:
    """Holm's adjustment of both p (t and sign flip) over the fixed members of ``fam`` (``cr_plan.family_names``: a
    member that was not run, or not planned, keeps its place with p 1): the adjusted p (``p_t_adjusted``,
    ``p_sign_flip_adjusted``), Holm's largest factor (``factor``) and the procedure's words."""
    members = [r for r in rows if r["family"] == fam]
    names = P.family_names(fam, m3)
    present = {r["comparison"] for r in members}
    for key in ("p_t", "p_sign_flip"):
        ps = {r["comparison"]: (1.0 if r.get(key) is None else r[key]) for r in members}
        ps.update({n: 1.0 for n in names if n not in present})
        adj = S.holm(ps)
        for r in members:
            r[f"{key}_adjusted"] = adj[r["comparison"]] if r.get(key) is not None else None
    for r in members:
        r.update(family_size=len(names), factor=len(names), procedure=FAMILY_WORDS.get(fam, f"Holm over {len(names)}"))


FAMILY_WORDS = {"main": "main family, fixed order, 5 %",
                "secondary": "secondary family, Holm over nine, 5 %, secondary claims only"}
HOLM_FOR_COMPARISON = ("p_t_holm_for_comparison", "p_sign_flip_holm_for_comparison")


def sequence_family(rows: List[dict], fam: str = "main", m3: str = P.M3_DEFAULT) -> None:
    """The main family's fixed order (``cr_plan.main_tests``: M1, F, C, I): each step is tested at 5 % with both
    tests on its own p (``p_*_adjusted`` is the raw p; ``factor`` 1); ``step`` its place; the gate is
    ``gate_sequence``. Beside it, for comparison and never read by a verdict (Gemini's note 27): Holm with equal
    weight over the four (``HOLM_FOR_COMPARISON``; a member not run keeps its place with p 1)."""
    names = P.family_names(fam, m3)
    members = [r for r in rows if r["family"] == fam and r["comparison"] in names]
    for key, out in zip(("p_t", "p_sign_flip"), HOLM_FOR_COMPARISON):
        ps = {n: 1.0 for n in names}
        ps.update({r["comparison"]: r[key] for r in members if r.get(key) is not None})
        adj = S.holm(ps)
        for r in members:
            r[out] = adj[r["comparison"]] if r.get(key) is not None else None
    for r in members:
        k = names.index(r["comparison"]) + 1
        r.update(p_t_adjusted=r.get("p_t"), p_sign_flip_adjusted=r.get("p_sign_flip"), family_size=len(names),
                 factor=1, step=k, procedure=f"{FAMILY_WORDS[fam]}: step {k} of {len(names)}")


GATED = "not tested (gated)"


def gate_sequence(rows: List[dict], fam: str = "main", m3: str = P.M3_DEFAULT) -> None:
    """A step reads its own words only when every step before it read "difference"; from the first that did not (or
    was not run or not planned) on, every later step reads "not tested (gated)", never a verdict, whatever its raw
    p; ``gate`` names the step that closed it. Its estimate, interval and p stay in the table."""
    by_name = {r["comparison"]: r for r in rows if r["family"] == fam}
    stop = None
    for name in P.family_names(fam, m3):
        r = by_name.get(name)
        if stop is not None:
            if r is not None:
                r.update(verdict=GATED, gate=f"{stop} did not read difference")
            continue
        if r is None or not str(r.get("verdict", "")).startswith("difference"):
            stop = name.split(" ", 1)[0]


def sign_flip_can_decide(n, factor) -> bool:
    """Whether the sign-flip test can get under 5 % at all: its smallest p (every unit of one sign: 2 in 2^n) times
    the procedure's largest factor (Holm's: the family's size; a step of the fixed sequence: 1) must be under 5 %.
    Six closures cannot under Holm over nine (2/64 x 9); 21 goals can, and so can 9."""
    if not n:
        return False
    return n > 60 or 2.0 / 2 ** int(n) * max(1, int(factor or 1)) < S.ALPHA


def verdict(r: dict) -> str:
    """The words a comparison may carry (README.md, "What we will say"): a difference when the adjusted t p (Holm
    within the secondary family; a step of the main sequence its own p) is under 5 % and the adjusted sign-flip p is
    too (or the sign flip cannot get under 5 % with so few units: the t test decides alone, and the words say so);
    both tests are two-sided and the words name the sign: "the first side higher" (the estimate of "A - B" above 0)
    or "the second side higher". No difference only when the 90 % interval is inside the margin; else inconclusive.
    Exploratory lines say only their estimate and interval; a main step after the gate closed, "not tested (gated)"
    (``gate_sequence``)."""
    if r["family"] == "descriptive":
        return "descriptive"
    if r.get("p_t") is None:
        return "not tested"
    if r["family"] == "exploratory":
        return "exploratory"
    p_t, p_sf = r.get("p_t_adjusted"), r.get("p_sign_flip_adjusted")
    if p_t is not None and p_t < S.ALPHA:
        est = r.get("estimate")
        word = "difference" if not est else f"difference, the {'first' if est > 0 else 'second'} side higher"
        if not sign_flip_can_decide(r.get("n"), r.get("factor") or r.get("family_size")):
            return f"{word} (t test alone: the sign flip cannot reach 5 % with so few units)"
        if p_sf is not None and p_sf < S.ALPHA:
            return word
        return "inconclusive (the sign-flip test does not confirm the t test)"
    if r.get("equivalent"):
        return "no difference (within the margin)"
    return "inconclusive"


def all_tests(rows, goal_of, *, m3, planned, cells=None, closure_table=None, closure_predictions=None,
              shared_trips=False, closure_models=None, closure_runs=None, losses_as_failures=False,
              route_note=None, subsets=None, closure_reference=None) -> List[dict]:
    """Every test, adjusted and worded. ``closure_models``: the plan's models of the blocked-way arm (its cells');
    ``closure_runs``: the plan's runs per cell of the arm (None: an old round); ``losses_as_failures``: the second
    table (the arm's void and lost runs are lines of SPL 0 in ``closure_table``); ``route_note``: W9's route note
    (``cr_closures.read_route_note``); ``subsets``: the three fixed subsets (``subsets_of``; None: their lines are
    not made); ``closure_reference``: the reference reader's own table of the arm (``reference_closure_lines``),
    whose lines stand beside B4's."""
    tests = test_table(rows, goal_of, m3=m3, planned=planned, cells=cells)
    tests += without_solid(rows, goal_of, m3=m3, planned=planned, cells=cells)
    tests += without_long_route(rows, goal_of, m3=m3, planned=planned, cells=cells)
    if subsets is not None:
        tests += on_subsets(rows, goal_of, subsets, m3=m3, planned=planned, cells=cells)
    if closure_table:
        import cr_closures as closures
        tests += closures.tests_from(closure_table, closure_predictions, shared_trips=shared_trips,
                                     models=closure_models, runs_per_cell=closure_runs,
                                     losses_as_failures=losses_as_failures, route_note=route_note,
                                     reference=closure_reference)
    else:
        tests += closure_placeholders()
    holm_family(tests, "secondary", m3)
    sequence_family(tests, "main", m3)
    for r in tests:
        r["verdict"] = verdict(r)
    gate_sequence(tests, "main", m3)
    return tests


def as_failures(rows: List[dict], cells: List[dict], goal_of: Mapping[str, str]) -> List[dict]:
    """The runs with every void or lost cell (of the main study and the skill arms), every counted cell without a
    record and every class-D run counted as a failure: success 0, SPL 0, no declared arrival."""
    out = [({**r, "class_d": False, "success": False, "spl": 0.0, "declared": False, "false_arrival": False}
            if r["class_d"] else r) for r in rows]
    for c in cells:
        if (c["state"] not in MISSING and not c.get("no_record")) or c["group"] in (CHECK_GROUP, CLOSURE_GROUP) \
                or c["trip"] not in goal_of:
            continue
        area = c["trip"].split("-")[0]
        out.append({"run": f"missing:{c['cell']}", "trip": c["trip"], "goal": goal_of[c["trip"]], "area": area,
                    "indoor": area in P.INDOOR_AREAS, "arm": c["arm"], "plan_arm": c["plan_arm"], "block": c["block"],
                    "model": c["model"], "repeat": c["repeat"], "class_d": False, "success": False, "spl": 0.0,
                    "declared": False, "false_arrival": False,
                    "end_reason": f"{'counted without a record' if c.get('no_record') else c['state']}: counted as a "
                                  "failure",
                    "cost_usd": None, "excluded": None})
    return out


# --------------------------------------------------------------------------------------------- writing
def _fmt(v):
    if isinstance(v, float):
        return "" if not math.isfinite(v) else f"{v:.6g}"
    return "" if v is None else v


def write_csv(path: Path, rows: List[dict], fields: Optional[Sequence[str]] = None):
    fields = list(fields or (rows[0].keys() if rows else []))
    for r in rows:
        fields += [k for k in r if k not in fields and k not in ("refusal", "run_id", "supersedes", "condition",
                                                                 "map_reader")]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})


def plan_record() -> dict:
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py", ".md", ".csv", ".json"))
    return {"seed": S.SEED, "bootstrap": S.BOOT, "sign_flip_exact_max": S.EXACT_MAX, "sign_flip_draws": S.DRAWS,
            "alpha": S.ALPHA, "margin": P.MARGIN, "families": {k: list(v) for k, v in P.FAMILIES.items()},
            "procedures": FAMILY_WORDS, "main_change": P.MAIN_CHANGE, "swap_rule": P.SWAP_RULE,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}}


def inputs_line(a) -> str:
    """The first line of the summary: which input and which optional choices were given."""
    given = [f"--results {a.results}" if a.results else f"--old-runs {', '.join(str(p) for p in a.old_runs)}"]
    for flag, value in (("--goals", a.goals), ("--verdicts", a.verdicts), ("--trips", a.trips),
                        ("--old-blank-as-none", a.old_blank_as_none or None), ("--check-runs", a.check_runs),
                        ("--closure-table", a.closure_table), ("--closure-predictions", a.closure_predictions),
                        ("--branches", a.branches), ("--route-note", a.route_note),
                        ("--trips-shared-on-purpose", a.trips_shared_on_purpose or None),
                        ("--judgment", a.judgment), ("--reference-runs", a.reference_runs)):
        given.append(f"{flag} {value}" if value not in (None, True) else (flag if value else f"{flag}: not given"))
    return "inputs: " + "; ".join(given)


def state_lines(states: Mapping[tuple, dict]) -> List[str]:
    if not states:
        return ["== cells of the plan per arm: no results file (an old round): none planned, none void or lost", ""]
    over = sorted(a for (a, m), s in states.items() if m == "all" and s["over"])
    title = "== cells of the plan per arm: planned (run or tried), counted, void, lost"
    title += f" -- MORE THAN 5 % VOID OR LOST: {', '.join(over)}" if over else " -- no arm over 5 % void or lost"
    lines = [title]
    for (a, m), s in sorted(states.items()):
        if m == "all":
            lines.append(f"  {a}: planned {s['planned']}, counted {s['counts']}, void {s['void']}, lost {s['lost']} "
                         f"({100 * s['share']:.1f} %), not run {s['not_run']}"
                         + (f"; counted without a record (left out as missing runs) {s['no_record']}"
                            if s.get("no_record") else "")
                         + (f"; class D (in no rate; a failure in the mirror) {s['class_d']}"
                            if s.get("class_d") else ""))
    return lines + [""]


def _test_line(r) -> str:
    if r.get("p_t") is None:
        return f"  {r['comparison']}: {r.get('note') or 'not tested'}"
    units = r.get("units")
    one = r.get("trips_one_model")
    counts = (f"goals {r['n']}, trips {r['trips']}, runs {r['runs']}, trips left out {r.get('trips_left_out', 0)}"
              + (f", trips with one model only {one}" if one else "")
              if units == "goals" else
              f"pairs {r['n']} (detours {r.get('detours')}, closures {r.get('closures')}), runs {r.get('runs')}"
              + ("" if r.get("detour_mean") is None else f"; mean of the detour means {r['detour_mean']:+.3f}")
              if units == "pairs" else
              f"detours {r['n']} (pairs {r.get('pairs')}, closures {r.get('closures')}), runs {r.get('runs')}")
    lo90 = "" if r.get("lo90") is None else f"; 90 % [{r['lo90']:+.3f}, {r['hi90']:+.3f}]"
    if r.get("step") is None:
        p_words = (f"p t {r['p_t']:.4f} (Holm {r['p_t_adjusted']:.4f}), sign flip {r['p_sign_flip']:.4f} (Holm "
                   f"{r['p_sign_flip_adjusted']:.4f})")
    else:
        holm = HOLM_FOR_COMPARISON
        p_words = (f"p t {r['p_t']:.4f}, sign flip {r['p_sign_flip']:.4f} (step {r['step']}, at 5 %; Holm over the "
                   f"four, for comparison, not the planned test: t {r[holm[0]]:.4f}, sign flip {r[holm[1]]:.4f})")
    gate = f" ({r['gate']})" if r.get("gate") else ""
    return (f"  {r['comparison']}: {r['estimate']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] ({counts}); "
            f"{p_words}{lo90}: {r['verdict']}{gate}")


def _closure_line(r) -> str:
    """One line of the blocked-way arm beside its tests: its estimate and interval, no verdict words (a pooled or
    per-model B1 or B2 line beside the family's own says "exploratory")."""
    name, who = r["comparison"], f"[{r['models']}]"
    if name.startswith("B0"):
        if r.get("estimate") is None:
            return f"  {name} {who}: matched {r['matched']}: nothing to compare; {r['note']}"
        ci = "" if r.get("lo") is None else f" [{r['lo']:.2f}, {r['hi']:.2f}]"
        slope = "" if r.get("slope") is None else (
            f"; slope {r['slope']:.2f}" + ("" if r.get("slope_lo") is None else
                                          f" [{r['slope_lo']:.2f}, {r['slope_hi']:.2f}]")
            + f", intercept {r['intercept']:+.1f} m" + ("" if r.get("intercept_lo") is None else
                                                       f" [{r['intercept_lo']:+.1f}, {r['intercept_hi']:+.1f}]"))
        return (f"  {name} {who}: matched {r['matched']} (pair x model), observed {r['observed_mean']:.1f} m, "
                f"predicted {r['predicted_mean']:.1f} m, ratio {r['estimate']:.2f}{ci}{slope}; {r['note']}")
    if name.startswith("B5"):
        entered = "not told" if r.get("entered_share") is None else f"{100 * r['entered_share']:.0f} %"
        return (f"  {name} {who}: {r['n']} cells (pair x model; {r.get('runs', r['n'])} runs, each cell's "
                f"averaged), entered {entered}, median depth "
                f"{r['estimate']:.1f} m, median short of the slab {r['short_of_slab_median_m']:.1f} m"
                + (f"; W9's models' depths: {r['note']}" if r.get("note") else ""))
    if name.startswith("B4 the reference reader's walks"):      # cr_closures.REFERENCE_WALKS: its shares, by pair
        def share(key):
            return "none" if r.get(key) is None else f"{r[key]:.2f}"
        return (f"  {name}: with the way left out it walked {share('estimate')} of Lc in the blocked world (pairs "
                f"{r['n']} of {r['pairs']}) and {share('left_out_open_share')} of Lc in the open world; with the way "
                f"drawn, {share('drawn_open_share')} of L0 in the open world; {r['note']}")
    if name.startswith("B3"):
        est = "none" if r.get("estimate") is None else f"{r['estimate']:.3f}"
        ci = "" if r.get("boot_lo") is None else f" [{r['boot_lo']:.3f}, {r['boot_hi']:.3f}]"
        return f"  {name} {who}: {est}{ci} (the measured means); {r['note']}"
    if r.get("estimate") is None:
        return f"  {name} {who}: no value"
    ci = "" if r.get("lo") is None else f" [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    tag = "" if r["family"] == "descriptive" else f" ({r['family']})"
    if "[detour " in name and r.get("runs_1") is not None:     # a detour's part of B1 or B2 (the coordinator, 18 Dec)
        shared = ("" if r.get("shared_to_slab_max_m") is None else
                  f"; two of its pairs share {r['shared_to_slab_min_m']:.2f} to {r['shared_to_slab_max_m']:.2f} m of "
                  "their ways from the junction to the slab")
        return (f"  {name} {who}: {r['estimate']:+.3f}{ci}, pairs {r['n']}, runs {r['runs']}; {arm_words(r)}"
                f"{shared}{tag}")
    return f"  {name} {who}: {r['estimate']:+.3f}{ci}, {r['units']} {r['n']}{tag}"


def arm_words(r) -> str:
    """The successes of a B1 or B2 line's two arms (``cr_closures.arm_counts``), in words."""
    diff = "" if r.get("success_difference") is None else f" (difference {r['success_difference']:+.3f})"
    return (f"succeeded: {r['arm_1']} {r['successes_1']} of {r['runs_1']}, {r['arm_2']} {r['successes_2']} of "
            f"{r['runs_2']}{diff}")


def closure_summary(tests: List[dict]) -> List[str]:
    """The blocked-way arm's part of the summary: its caption names what the claim is about; then the range of the
    chosen pairs, and every line of the arm beside B1 and B2 (whose family lines stand above), the pooled line of each
    first, each model's own after it."""
    claim = next((r for r in tests if r["comparison"] == "B the claim is about"), None)   # the models run: pooled
    pooled = claim["models"] if claim else "+".join(P.MODELS)
    span = next((r for r in tests if r["comparison"].startswith("B the range")), None)
    runs = next((r for r in tests if r["comparison"] == CLOSURE_RUNS_NAME), None)
    def beside(r):          # the secondary family's B1 and B2 stand above, in their family
        name = r["comparison"]
        if name[:2] in ("B0", "B3", "B4", "B5", "B6") or "[detour " in name:
            return True
        return name[:2] in ("B1", "B2") and r["family"] != "secondary"

    arm = [r for r in tests if beside(r)]
    if not (arm or claim or span):
        return []
    def kind(name):         # each model's B1 and B2 first (beside the pooled test above), then the pair test or
        if "[detour " in name:      # the one-pair-per-trip lines, by detour, B0, B3, B4, B5, B6
            return 2
        if name[:2] in ("B1", "B2"):
            return 1 if "[" in name else 0
        return {"B0": 3, "B3": 4, "B4": 5, "B5": 6, "B6": 7}[name[:2]]
    order = {}
    for r in arm:
        order.setdefault(r["comparison"], len(order))
    arm.sort(key=lambda r: (kind(r["comparison"]), order[r["comparison"]], r["models"] != pooled, r["models"]))
    head = claim["note"].split(";")[0] if claim else "the blocked ways run"
    lines = [f"== the blocked-way arm: {head} (beside B1 and B2: descriptive, intervals and no verdict words; "
             "the pooled line first, each model's own after it)"]
    if claim:
        lines.append(f"  the claim is about {claim['note']}")
    for r in tests:                 # the pooled B1 and B2: what they treat as independent, and their arms' counts
        if r["comparison"] in P.CLOSURE_SECONDARY and r["models"] == pooled and r.get("runs_1") is not None:
            lines.append(f"  {r['comparison'].split(' ', 1)[0]} [{pooled}] {r['label']}; pairs {r['pairs']}, runs "
                         f"{r['runs']}; {arm_words(r)}; by detour below, adding up to these counts")
    if span:
        lines.append(f"  the chosen pairs: {span['note']}")
    if runs:
        lines.append(f"  runs per cell: {runs['note']}")
    lines += [_closure_line(r) for r in arm]
    return lines + [""]


CLOSURE_RUNS_NAME = "B the runs per cell"        # cr_closures.runs_row: the cells with two runs and the run spread


HALVES_OLD = ("both models together: over the trips where every model has the comparison's runs (an old round has "
              "no halves)")


def halves_line(cells: List[dict], models: Sequence[str]) -> str:
    """How many trips the numbers of both models together use (the coordinator, 18 Dec: W5's two passes)."""
    main = [c for c in cells if c["group"] == "main"]
    tried = {c["trip"] for c in main if c["state"] != "not_run"}
    done = ended_halves(main, models).get("main", set()) & tried
    rest = sorted(tried - done)
    return (f"both models together ({'+'.join(models)}): over the {len(done)} trips whose halves have both ended "
            f"(every cell done, void or lost), "
            f"of {len(tried)} trips run or tried; a trip with one model only is in that model's own lines alone: "
            f"{', '.join(rest) if rest else 'none'}")


def summary_lines(rows, tests, goal_of, recovered, failures=None, subsets=()) -> List[str]:
    use = _usable(rows)
    lines = [f"runs read {len(rows)}: used {len(use)}, class D {sum(r['class_d'] for r in rows)}, left out "
             f"{sum(r['excluded'] is not None for r in rows)}; trips {len({r['trip'] for r in use})}, goals "
             f"{len({goal_of[r['trip']] for r in use})}, areas {len({r['area'] for r in use})}",
             "geodesic progress: in no table (missing on most outdoor runs; README.md)",
             "false arrivals: 'false_per_run' is a share of all runs, 'false_per_declared' of the declared arrivals",
             ""]
    heads = {"main": f"== {FAMILY_WORDS['main']}: {' > '.join(n.split(' ', 1)[0] for n in P.FAMILIES['main'])}, "
                     "each step tested at 5 % with both tests (the t test and the sign flip, two-sided; the words "
                     "name the sign), stopping at the first that does not read difference: every later step reads "
                     f"\"{GATED}\" (both models together, over goals)",
             "secondary": f"== {FAMILY_WORDS['secondary']} (both models together, over goals; the blocked-way arm "
                          f"over pairs, or closures from {P.CLOSURE_TEST_MIN} closures on; a member not run keeps "
                          "its place with p 1; B1 and B2 are not gated by the main family)"}
    for fam in ("main", "secondary"):
        lines.append(heads[fam])
        for r in tests:
            if r["family"] == fam:
                lines.append(_test_line(r))
        lines.append("")
    lines += solid_lines(tests)
    lines += long_route_lines(tests)
    lines += subset_lines(tests, subsets)
    lines += closure_summary(tests)
    if failures is not None:
        lines.append("== the same with every void or lost cell, every counted cell without a record and every "
                     "class-D run counted as a failure")
        for r in failures:
            if r["family"] in ("main", "secondary"):         # B1 and B2 too (their units: pairs or closures)
                lines.append(_test_line(r))
        lines.append("")
    for rec in recovered:
        if rec.get("share") is not None:
            interval = "" if rec["lo"] is None else f" [{rec['lo']:.3f}, {rec['hi']:.3f}]"
            lines.append(f"share of the told-position gain the {rec['arm']} arm gives back (sketches): "
                         f"{rec['share']:.3f}{interval} over {rec['goals']} goals (exploratory)")
    return lines


def main(argv=None) -> int:
    JSONL_READ.clear()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--results", type=Path, help="the clean round: the driver's results file (its only input)")
    src.add_argument("--old-runs", action="append", type=Path, help="an old round: a folder of runs (repeatable)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--verdicts", type=Path, help="old rounds: W2's rescored.csv")
    ap.add_argument("--old-blank-as-none", action="store_true", help="old rounds: a blank map is the no-map arm")
    ap.add_argument("--trips", help="keep only these trips (comma-separated trip ids)")
    ap.add_argument("--goals", type=Path, help="CSV trip,goal fixing the goal grouping")
    ap.add_argument("--check-runs", type=Path, help="the check trips' runs: the swap rule's input, in no table")
    ap.add_argument("--closure-table", type=Path, help="the blocked-way arm's table (cr_closures.py)")
    ap.add_argument("--closure-predictions", type=Path,
                    help="the geometry's predictions per pair (CSV: PREDICTION_FIELDS); else from --branches")
    ap.add_argument("--branches", type=Path,
                    help="W9's branch lines per pair (reports/W9/order2/branches.json): the depth into the branch")
    ap.add_argument("--route-note", type=Path,
                    help="the stretch from the junction to the slab that two pairs of one detour share (W9); without "
                         "it, the branch file's per_unit (rule v5.1 on)")
    ap.add_argument("--trips-shared-on-purpose", action="store_true",
                    help="the plan gives some trip two pairs on purpose (else such a trip is refused)")
    ap.add_argument("--judgment", type=Path,
                    help="the judgment table the subsets \"the mark is sound\" and \"the strict subset\" are read "
                         f"off (default: the checkout's pinned {TS.JUDGMENT}, when it is there)")
    ap.add_argument("--reference-runs", type=Path,
                    help="the reference reader's free runs (ideal_reader, one a trip and level): the subset \"the "
                         "reference reader arrives\"")
    a = ap.parse_args(argv)
    if a.results and (a.verdicts or a.old_blank_as_none):
        raise SystemExit("refused: --verdicts and --old-blank-as-none are for old rounds; the clean round's verdicts "
                         "are its records'")
    verdicts = None
    if a.verdicts:
        with a.verdicts.open(newline="", encoding="utf-8") as fh:
            verdicts = {r["run"]: r for r in csv.DictReader(fh)}
    override = None
    if a.goals:
        with a.goals.open(newline="", encoding="utf-8") as fh:
            override = {r["trip"]: r["goal"] for r in csv.DictReader(fh)}
    cells: List[dict] = []
    meta: dict = {"plan_sha256": None, "check_lines": []}
    branches = json.loads(a.branches.read_text()) if a.branches else None
    reading = branches.get("rule_S") if isinstance(branches, dict) and isinstance(branches.get("rule_S"), str) \
        else None                                  # rule S's reading in force, A or Q (W9's count, before the builds)
    if isinstance(branches, dict) and isinstance(branches.get("pairs"), dict):
        branches = branches["pairs"]
    if a.results:
        rows, cells, meta = read_results(a.results, branches)
    else:
        rows = read_old_runs(a.old_runs, verdicts, blank_as_none=a.old_blank_as_none)
    check_rows = []
    if a.check_runs:            # read for the swap rule alone: never in a table
        check_rows = [r for r in (read_run(f.parent.parent) for f in sorted(a.check_runs.rglob(str(RECORD)))) if r]
        for r in check_rows if a.results else ():         # with the clean round, its own check runs only
            other = round_problem({"ids": {"method_commit": r["code_commit"]}}, meta["identity"])
            if other:
                raise SystemExit(f"refused: the check run {r['run']}: {other}")
    for ln in meta["check_lines"]:
        if ln["state"] == "counts" and ln.get("folder"):
            r = read_run(Path(ln["folder"]))
            if r is not None:
                other = round_problem({"ids": {"method_commit": r["code_commit"]}}, meta["identity"])
                if other:
                    raise SystemExit(f"refused: check cell {ln['cell']} counts {ln['folder']}: {other}")
                check_rows.append(r)
    swap = skill_check(check_rows) if check_rows else {"per_model": {}, "never_asked": [], "m3": P.M3_DEFAULT,
                                                       "note": "no check runs given: C is ask_where"}
    if a.trips:
        keep = {t.strip() for t in a.trips.split(",") if t.strip()}
        rows = [r for r in rows if r["trip"] in keep]
        cells = [c for c in cells if c["trip"] in keep]
    rows = [r for r in rows if r["arm"] != P.CLOSURE_ARM]
    if not rows:
        print("refused: no scored run in the input given", file=sys.stderr)
        return 2
    _no_both_no_map_arms(rows)
    judgment_path = a.judgment or (JUDGMENT_FILE if JUDGMENT_FILE.is_file() else None)
    judgment = read_judgment(judgment_path) if judgment_path else None
    reference = reference_lines = None
    closure_reference_lines: List[dict] = []
    if a.reference_runs:
        readers = {r["map_reader"] for r in rows if r["excluded"] is None and r["map"] in P.LEVELS and r["map_reader"]}
        reference, reference_lines = reference_cells(
            a.reference_runs, meta.get("identity") if a.results else None, readers)
        closure_trips = plan_closure_trips() if a.results else {}
        if closure_trips:                      # the reader's own walks of the blocked-way pairs: a table of their own
            closure_reference_lines = reference_closure_lines(a.reference_runs, closure_trips, meta.get("identity"),
                                                              readers, branches)
    subsets = subsets_of(
        judgment, reference,
        judgment_words=f" ({judgment_path}, sha256 {_sha256(judgment_path)[:12]})" if judgment_path else "",
        reference_words=f" ({a.reference_runs})" if a.reference_runs else "")
    grouping = grouping_note([r for r in rows if r["excluded"] is None], override)
    seen = {r["trip"] for r in rows}         # a trip with no run at all takes its goal from --goals, if given
    goal_of = goal_keys(rows + [{"trip": t, "goal": override[t]} for t in sorted({c["trip"] for c in cells} - seen)
                                if override and t in override], override)
    for r in rows:
        r["goal"] = goal_of[r["trip"]]
    main_cells = [c for c in cells if c["group"] not in (CHECK_GROUP, CLOSURE_GROUP)]
    states = arm_states([c for c in cells if c["group"] != CHECK_GROUP]) if a.results else {}
    planned = {c["arm"] for c in main_cells} if a.results else None
    a.out.mkdir(parents=True, exist_ok=True)
    closure_table, predictions = a.closure_table, a.closure_predictions
    if meta.get("closure_lines") and not closure_table:        # the blocked-way arm's table, from the results file
        closure_table = a.out / "closures.csv"
        write_csv(closure_table, meta["closure_lines"], CLOSURE_FIELDS)
    if branches and not predictions:                            # the predictions, from W9's branch file
        predictions = a.out / "closure_predictions.csv"
        write_csv(predictions, branch_predictions(branches, reading), PREDICTION_FIELDS)
    closure_reference = None
    if closure_reference_lines:
        closure_reference = a.out / CLOSURE_REFERENCE_FILE
        write_csv(closure_reference, closure_reference_lines, CLOSURE_FIELDS)
    write_csv(a.out / "runs.csv", rows, RUN_FIELDS)
    write_csv(a.out / "cells.csv", cell_table(rows, goal_of, states, main_cells if a.results else None))
    m3 = swap["m3"]
    closure_models = model_order([c for c in cells if c["group"] == CLOSURE_GROUP]) or None
    closure_runs = int((meta.get("identity") or {}).get("closure_runs") or 1) if a.results else None
    tests = all_tests(rows, goal_of, m3=m3, planned=planned, cells=main_cells, closure_table=closure_table,
                      closure_predictions=predictions, shared_trips=a.trips_shared_on_purpose,
                      closure_models=closure_models, closure_runs=closure_runs,
                      route_note=a.route_note or a.branches, subsets=subsets, closure_reference=closure_reference)
    write_csv(a.out / "tests.csv", tests)
    on_subset = subset_cells(rows, goal_of, subsets, main_cells if a.results else None)
    if on_subset:                                      # no file while no subset has its source
        write_csv(a.out / SUBSET_FILE, on_subset)
    if reference_lines is not None:
        write_csv(a.out / REFERENCE_FILE, reference_lines, REFERENCE_FIELDS)
    within = within_trip(rows, goal_of, m3=m3, planned=planned, cells=main_cells)
    write_csv(a.out / WITHIN_FILE, within, WITHIN_FIELDS)
    failures = within_failures = None
    if a.results:
        closure_failures = closure_table
        missing = closure_failure_lines(cells, meta.get("closure_lines") or [], branches)
        if missing and not a.closure_table:
            closure_failures = a.out / "closures_missing_as_failures.csv"
            write_csv(closure_failures, meta["closure_lines"] + missing, CLOSURE_FIELDS)
        failed_rows = as_failures(rows, main_cells, goal_of)
        failures = all_tests(failed_rows, goal_of, m3=m3, planned=planned,
                             cells=main_cells, closure_table=closure_failures, closure_predictions=predictions,
                             shared_trips=a.trips_shared_on_purpose, closure_models=closure_models,
                             closure_runs=closure_runs, losses_as_failures=True,
                             route_note=a.route_note or a.branches, subsets=subsets,
                             closure_reference=closure_reference)
        write_csv(a.out / "tests_missing_as_failures.csv", failures)
        within_failures = within_trip(failed_rows, goal_of, m3=m3, planned=planned, cells=main_cells)
        write_csv(a.out / WITHIN_FILE.replace(".csv", "_missing_as_failures.csv"), within_failures, WITHIN_FIELDS)
    models = model_order(main_cells) if main_cells else model_order(rows)
    recovered = [recovered_share(rows, goal_of, models, which, planned=main_cells) for which in P.SKILL_ARMS]
    inputs = inputs_line(a)
    span = next((r.get("range") for r in tests if r["comparison"].startswith("B the range")), None)
    (a.out / "plan.json").write_text(json.dumps({**plan_record(), "inputs": inputs, "m3": m3, "skill_check": swap,
                                                 "closure_range": span,
                                                 "subsets": [{"name": s["name"], "by": s["by"],
                                                              "in_subset": len(s["inside"]),
                                                              "with_a_source": len(s["known"]),
                                                              "not_computed": s["missing"], "source": s["source"]}
                                                             for s in subsets],
                                                 "judgment_sha256": _sha256(judgment_path) if judgment_path else None,
                                                 "results_plan_sha256": meta["plan_sha256"],
                                                 "recovered_share": recovered, "goal_grouping": grouping},
                                                indent=1, default=str) + "\n")
    write_csv(a.out / "unparsed_lines.csv", unparsed_lines(), ("file", "lines"))
    text = [inputs, grouping, f"C's skill arm: {m3} ({P.SWAP_RULE} Check runs: {json.dumps(swap['per_model'])})",
            halves_line(main_cells, models) if a.results else HALVES_OLD, jsonl_line(), ""]
    text += state_lines(states)
    text += summary_lines(rows, tests, goal_of, recovered, failures, subsets)
    text += [""] + within_lines(within, within_failures)
    (a.out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
