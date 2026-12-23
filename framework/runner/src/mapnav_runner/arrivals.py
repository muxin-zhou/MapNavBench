"""``./mapnav arrivals [--runs DIR ...] [--json]``: the declared and false arrivals of every episode record under the
run folders (default: the machine profile's ``experiments/runs``), read only.

Per record (every ``episode_record.json`` under the folders, any schema): the harness (``ids.method``), the episode,
the repeat, the run id, the start date, the declared arrival, the footprint distance, the false arrival and where it
comes from, the schema version, and whether the record can be paired today, with the reason in words when it cannot:
the refusals ``./mapnav compare`` applies, in its order (``pairing_refusal``): mapnav_eval's
``score.unpairable_reason`` (the one pairing uses), the run folder against its finalized manifest
(``run_manifest.verify``) and the record's integrity for its run's purpose (``score.integrity_refusal`` with
``score.run_purpose``, the scoring meta ``episode_scoring.json`` beside the record), so it never calls a record
pairable that compare refuses. A record of ``mapnav-episode-3`` or a later schema carries
``outcome.false_arrival`` (``recorded``); an older one (``mapnav-episode-2`` and earlier,
``SCHEMAS_WITHOUT_FALSE_ARRIVAL``) has none, and it is derived from its declared arrival and distance by the same rule
(``score.false_arrival``) at the one success radius those records were scored at (``DERIVED_AT_M``): ``derived``.
Then per harness and purpose: the records, the declared arrivals, the false arrivals and the false arrivals per
declared arrival (``./mapnav compare``'s false arrival is a share of all runs, the per-declared figure beside it),
false arrivals over the declared arrivals whose distance is known (its n); the test areas' records apart from the
development areas' (owner decision O24: ``<harness> (test areas)``, by the episode id's split, ``inputs.EPISODE_RE``),
and a record of a row of its own (its ``ids.row_label``: a blank or withheld map, an ablation, the kinematic world) apart
from the harness's main row (``<harness> (ablation position=tracked)``; its record line's ``row_label``).
A rate holds the runs of one purpose (round 1): each record carries its run's ``purpose`` (``score.run_purpose`` of
the scoring meta beside it; comparison when there is none or it names none, as an older record's), a diagnostic run's
records are totalled under ``<harness> (diagnostic runs)`` (``<harness> (test areas, diagnostic runs)``), after the
comparison totals, and a record line names a purpose other than comparison; a folder of comparison runs prints as
before. A scoring meta whose purpose is there and is not a known one is refused, naming the record.

A class-D record (the simulator or the model's provider failed the run, or its trip never reached its model:
``failure_class`` "D") is the infrastructure's: it is read and checked as every record, then left out of the rows and
the totals, as ``./mapnav compare`` drops it, and only their number is printed (``counted``).

Each record file is read once (a folder named twice, or inside another named, is read once), and one run is counted
once: two record files that claim one run id (a folder and a copy of it, a record copied and edited) are refused,
naming both paths and saying whether their bytes are the same or differ (``compare_cli.duplicate_run_refusal``, the
rule ``./mapnav compare`` keeps), so a harness's totals never count one run twice.

A run folder whose report.json says ``scoring_refused`` (the run ended and was never scored, so it has no record)
is listed after the totals, with its reason and their count, and counted in none (``run_records.scoring_refused_runs``;
``--json``: ``scoring_refused``, written only when there is one); a run folder whose report.json cannot be read (a run
still being written, or one killed while it wrote) is listed apart as unreadable (``report_unreadable``), and the
command goes on.

It never writes anything: old records stay as they are (they never pair with new runs, by design) and stay readable
for diagnostics here. A folder that is not there, and a record that is there but unreadable or malformed (no ids or
outcome object, or no run id: ``score.record_refusal``, the check ``./mapnav compare`` makes), are refused in one line
with its path (MAINTAINING.md rule 3.7).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .exits import EXIT_OK, say_refused
from .run_records import read_json, scoring_refused_runs

RECORD_FILE = "episode_record.json"
SCORING_META = "episode_scoring.json"      # the scorer's meta beside the record (its params.purpose)
# The record schemas whose records hold no false arrival (the scorer records it from mapnav-episode-3 on), and the one
# success radius their records were scored at, in every scene (owner decision 2026-10-13; the zones of each setting,
# owner decision O25, came with mapnav-episode-4): their false arrival is derived at it.
SCHEMAS_WITHOUT_FALSE_ARRIVAL = ("mapnav-episode-1", "mapnav-episode-2")
DERIVED_AT_M = 3.0
COMPARISON = "comparison"                  # the default purpose (``score.run_purpose``): its totals come first


def record_purpose(path: Path, record: dict) -> str:
    """The purpose of a record's run (``score.run_purpose``) from the scoring meta beside it (``SCORING_META``;
    comparison when there is none, or it names none); ValueError, naming the record, for a purpose that is not a known
    one."""
    from mapnav_eval.score import RowIdentityRefused, run_purpose
    meta_file = Path(path).parent / SCORING_META
    meta = read_json(meta_file) if meta_file.is_file() else {}
    try:
        return run_purpose(record, {record["ids"]["run_id"]: meta})
    except RowIdentityRefused as exc:
        raise ValueError(f"{path}: {exc}") from None


def pairing_refusal(path: Path, record: dict, purpose: str) -> Optional[str]:
    """Why ``./mapnav compare`` would refuse this record, in words, or None: not pairable (``unpairable_reason``),
    its run folder (``<run>/evaluation/episode_record.json``'s ``<run>``) not as its manifest was finalized, or its
    integrity refused for its run's ``purpose`` (``record_purpose``)."""
    from mapnav_eval.score import integrity_refusal, unpairable_reason
    from .run_manifest import verify
    why = unpairable_reason(record)
    if why:
        return why
    unsealed = verify(Path(path).parent.parent)
    if unsealed:
        return f"its run is not as it was finalized: {unsealed}"
    return integrity_refusal(record, purpose)


def record_row(path: Path, record: dict) -> dict:
    """One record as this command shows it (see the module docstring); ValueError, naming ``path``, for a record that
    is no episode record a row can hold (``score.record_refusal``: no ids or outcome object, or no run id) or whose
    scoring meta names an unknown purpose."""
    from mapnav_eval.score import false_arrival, record_refusal
    refused = record_refusal(record)
    if refused:
        raise ValueError(f"{path}: {refused}")
    ids, outcome = record["ids"], record["outcome"]
    declared, distance = outcome.get("declared_arrival"), outcome.get("d_footprint_m")
    recorded = "false_arrival" in outcome and record.get("schema_version") not in SCHEMAS_WITHOUT_FALSE_ARRIVAL
    purpose = record_purpose(path, record)
    why = pairing_refusal(path, record, purpose)
    return {"harness": ids.get("method"), "episode_id": ids.get("episode_id"), "split": split_of(ids.get("episode_id")),
            "repeat": ids.get("repeat"),
            "run_id": ids.get("run_id"), "date": (ids.get("t_start") or "")[:10] or None,
            "declared_arrival": declared, "d_footprint_m": distance,
            "false_arrival": outcome["false_arrival"] if recorded else false_arrival(declared, distance, DERIVED_AT_M),
            "false_arrival_source": "recorded" if recorded else "derived",
            "schema_version": record.get("schema_version"), "pairable": why is None, "not_pairable_because": why,
            "purpose": purpose, "failure_class": record.get("failure_class"), "file": str(path),
            **({"row_label": ids["row_label"]} if ids.get("row_label") else {})}


def split_of(episode_id) -> Optional[str]:
    """An episode id's split (dev or test), None for an id that names none (``inputs.parse_episode_id``)."""
    from .inputs import parse_episode_id
    try:
        return parse_episode_id(str(episode_id))[2]
    except ValueError:
        return None


def total_key(row: dict) -> str:
    """The total a record row counts in: its harness, its row label when it has one (``ids.row_label``: a blank or a
    withheld map, an ablation such as "ablation position=tracked", the kinematic world; ``episode.row_label``), so a run
    of a row of its own never pools with the harness's main row, "(test areas)" for a test area's (O24), and its purpose
    when it is not comparison ("<harness> (diagnostic runs)", "<harness> (test areas, diagnostic runs)")."""
    parts = ([row["row_label"]] if row.get("row_label") else []) + \
        (["test areas"] if row.get("split") == "test" else []) + \
        ([f"{row['purpose']} runs"] if row.get("purpose", COMPARISON) != COMPARISON else [])
    return (row["harness"] or "?") + (f" ({', '.join(parts)})" if parts else "")


def harness_totals(rows: Sequence[dict]) -> Dict[str, dict]:
    """Per harness and purpose (``total_key``): records, declared arrivals, false arrivals, and the false-arrival rate
    over the declared arrivals whose false arrival is known (``rate_n``; the rate is None when it is 0); a test area's
    records under ``<harness> (test areas)``, never pooled with the development areas' (owner decision O24), and a
    run of another purpose than comparison never pooled with the comparison runs: the comparison totals first, each
    group in sorted order."""
    out: Dict[str, dict] = {}
    purposes: Dict[str, str] = {}
    for row in rows:
        key = total_key(row)
        purposes[key] = row.get("purpose", COMPARISON)
        t = out.setdefault(key, {"records": 0, "declared_arrivals": 0, "false_arrivals": 0, "rate_n": 0})
        t["records"] += 1
        t["declared_arrivals"] += row["declared_arrival"] is True
        t["false_arrivals"] += row["false_arrival"] is True
        t["rate_n"] += row["declared_arrival"] is True and row["false_arrival"] is not None
    for t in out.values():
        t["false_arrival_rate"] = None if not t["rate_n"] else round(t["false_arrivals"] / t["rate_n"], 4)
    return dict(sorted(out.items(), key=lambda kv: (purposes[kv[0]] != COMPARISON, purposes[kv[0]], kv[0])))


def collect(folders: Sequence[Path]) -> List[dict]:
    """Every record under the folders, read only, each file once, in (harness, start, run id) order; ValueError for a
    folder that is not there, a record that cannot be read or two record files that claim one run id
    (``compare_cli.duplicate_run_refusal``)."""
    from .compare_cli import duplicate_run_refusal
    files: Dict[Path, Path] = {}
    for folder in folders:
        if not Path(folder).is_dir():
            raise ValueError(f"--runs {folder} is not a folder")
        for path in sorted(Path(folder).rglob(RECORD_FILE)):
            files.setdefault(path.resolve(), path)
    found = [(path, read_json(path)) for path in files.values()]
    rows = [record_row(path, record) for path, record in found]      # first: a file that is no record is named as such
    twice = duplicate_run_refusal(found)
    if twice:
        raise ValueError(twice)
    return sorted(rows, key=lambda r: (str(r["harness"]), str(r["date"]), str(r["run_id"])))


def _text(value) -> str:
    return "-" if value is None else (f"{value:.2f} m" if isinstance(value, float) else str(value))


def lines(rows: Sequence[dict], totals: Dict[str, dict], folders: Sequence[Path]) -> List[str]:
    """The text form: one line per record, then one per harness."""
    out = [f"episode records under {', '.join(map(str, folders))}: {len(rows)}"]
    for r in rows:
        paired = "pairable" if r["pairable"] else f"not pairable: {r['not_pairable_because']}"
        out.append(f"{r['harness']}  {r['episode_id']}  repeat {_text(r['repeat'])}  {r['run_id']}  {_text(r['date'])}  "
                   f"declared_arrival {_text(r['declared_arrival'])}  d_footprint {_text(r['d_footprint_m'])}  "
                   f"false_arrival {_text(r['false_arrival'])} ({r['false_arrival_source']})  "
                   f"{r['schema_version']}  {paired}"
                   + ("" if r.get("purpose", COMPARISON) == COMPARISON else f"  {r['purpose']} run"))
    for harness, t in totals.items():
        rate = ("-" if t["false_arrival_rate"] is None else
                f"{t['false_arrivals']}/{t['rate_n']} = {t['false_arrival_rate']:.2f}")
        out.append(f"{harness}: {t['records']} record(s), {t['declared_arrivals']} declared arrival(s), "
                   f"{t['false_arrivals']} false arrival(s); false arrivals per declared arrival {rate} "
                   f"(n = {t['rate_n']} declared arrival(s) of known distance; ./mapnav compare's false arrival is "
                   "a share of all runs)")
    return out


def run(folders: Sequence[Path], *, as_json: bool = False) -> int:
    """The command: print the records and the totals (``--json``: one JSON object); refuses in one line."""
    try:
        rows = collect(folders)
    except (OSError, ValueError) as exc:
        return say_refused(exc)
    rows, left_out = counted(rows)
    rows = [{k: v for k, v in r.items() if k != "failure_class"} for r in rows]    # the output as before
    totals = harness_totals(rows)
    unscored, unreadable = scoring_refused_runs(folders)
    if as_json:
        print(json.dumps({"folders": [str(f) for f in folders], "records": rows, "harnesses": totals,
                          **({"class_d_left_out": len(left_out)} if left_out else {}),
                          **({"scoring_refused": unscored} if unscored else {}),
                          **({"report_unreadable": unreadable} if unreadable else {})}, indent=2))
    else:
        print("\n".join(lines(rows, totals, folders)
                        + ([f"left out: {len(left_out)} class-D record(s) (the infrastructure's failure: counted for "
                            "no harness, re-run once)"] if left_out else [])
                        + unscored_lines(unscored, unreadable)))
    return EXIT_OK


def unscored_lines(unscored: Sequence[dict], unreadable: Sequence[dict] = ()) -> List[str]:
    """The text form of the run folders refused for scoring and of those whose report.json cannot be read
    (``run_records.scoring_refused_runs``): each group's count, apart from every total, then one line each with its
    reason; none when there are none (the output as before)."""
    out = []
    if unscored:
        out += ([f"not scored: {len(unscored)} run folder(s) whose report.json says scoring_refused: no record, so in no "
                 "total, row or pairing (round 3, R)"]
                + [f"  {u['run_folder']}  {u['type']}: {u['message'][:300]}" for u in unscored])
    if unreadable:
        out += ([f"unreadable: {len(unreadable)} run folder(s) whose report.json cannot be read (a run still being "
                 "written, or one killed while it wrote): whether it was scored cannot be told"]
                + [f"  {u['run_folder']}  {u['why']}" for u in unreadable])
    return out


def counted(rows: Sequence[dict]) -> tuple:
    """(the rows a harness's totals count, the class-D rows left out): a class-D record (``failure_class`` "D": the
    simulator or the model's provider failed the run, or its trip never reached its model) is the infrastructure's,
    counted for no harness, as ``./mapnav compare`` drops it."""
    return ([r for r in rows if r.get("failure_class") != "D"], [r for r in rows if r.get("failure_class") == "D"])
