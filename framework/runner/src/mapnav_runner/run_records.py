"""A finished run's records, read on the evaluation side: the runner's report.json, the method's events.jsonl and
result.json, its captures, the truth trace, a Stage 0 tool's frames, labels and answers. Every harness's summaries and
analyses read them through these functions.

MAINTAINING.md rule 3.7: a record that a stopped run may not have written may give a default when it is missing; a
record that is there but unreadable or malformed is refused, naming its path, never read as if it were missing. The
one tolerance: a writer that appends line by line (an ``EventLog``, a resumable replay) and is stopped can leave its
last line cut short, and that line alone may be skipped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Tuple

from mapnav_eval.jsonl import jsonl_lines

REQUIRED = object()          # read_json's default: the file must be there


def read_json(path, default: Any = REQUIRED) -> dict:
    """The JSON object in a file (UTF-8 text). A missing file gives ``default`` when one is given (an optional
    record), else raises FileNotFoundError; an unreadable file, text that is not UTF-8 JSON and JSON that is not an
    object raise, naming the path, whatever the default."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is REQUIRED:
            raise
        return default
    except ValueError as exc:                  # not JSON, or not UTF-8 text
        raise ValueError(f"{path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a JSON object")
    return data


REPORT = "report.json"


def scoring_refused_runs(folders) -> Tuple[List[dict], List[dict]]:
    """(refused, unreadable) over every run folder under ``folders`` (its run manifest beside its report.json), in path
    order. ``refused``: [{run_folder, type, message}] of the run folders whose report.json says ``scoring_refused`` (the
    run ended and was never scored: a door policy's evaluation-side fault, or a refusal of the scorer): such a run has
    no record, so it is in no row, no total and no pairing, and these are the lines that keep it findable (round 3, R:
    ``./mapnav arrivals`` lists them, ``./mapnav compare`` warns of them). ``unreadable``: [{run_folder, why}] of the
    run folders whose report.json cannot be read as a JSON object: a run another session is still writing (the seal
    writes report.json in one plain write, and a live run's manifest is there from its start), or one killed while it
    wrote; whether such a run was refused for scoring cannot be told, so it is listed apart, named as unreadable, and
    the reading goes on (a refusal here would stop every reader of the folders for one run in progress)."""
    from .run_manifest import MANIFEST
    refused_runs, unreadable = [], []
    seen = set()
    for folder in folders:
        for path in sorted(Path(folder).rglob(REPORT)):
            if path.resolve() in seen or not (path.parent / MANIFEST).is_file():
                continue              # a run folder's own report.json only (its run manifest beside it)
            seen.add(path.resolve())
            try:
                report = read_json(path)
            except (OSError, ValueError) as exc:
                unreadable.append({"run_folder": str(path.parent), "why": " ".join(str(exc).split())[:300]})
                continue
            refused = report.get("scoring_refused")
            if refused is not None:
                refused = refused if isinstance(refused, dict) else {"message": refused}
                refused_runs.append({"run_folder": str(path.parent), "type": refused.get("type"),
                                     "message": str(refused.get("message"))})
    return refused_runs, unreadable


def read_jsonl(path, *, missing_ok: bool = False, cut_ok: bool = False) -> List[dict]:
    """The JSON objects of a JSON-lines record (UTF-8 text), in file order; blank lines are skipped. A missing file gives [] when
    ``missing_ok`` (a record that a stopped run may not have written), else raises FileNotFoundError. A line that is
    not a JSON object raises, naming the path and the line; with ``cut_ok`` (the record of a writer that appends line
    by line and can be stopped mid-line) a LAST line that does not parse is skipped. An unreadable file raises."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return []
        raise
    except ValueError as exc:                  # not UTF-8 text
        raise ValueError(f"{path}: {exc}") from None
    lines = [(number, line) for number, line in enumerate(jsonl_lines(text), 1) if line.strip()]
    rows = []
    for i, (number, line) in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if cut_ok and i == len(lines) - 1:
                break
            raise ValueError(f"{path}:{number}: not JSON") from None
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: not a JSON object")
        rows.append(row)
    return rows


def read_events(path, *, missing_ok: bool = True) -> dict:
    """A method's events.jsonl with its format: {"format": "mapnav.events/1" or None (an old stream: rows without
    ``schema_version``, read with the old readers), "rows": [...]}. The scorer's reader
    (``mapnav_eval.score.read_event_stream``, one reader of the file): a stopped writer's cut last line is skipped; a
    bad line before it, a row of an unknown format version or a stream mixing formats is refused (ValueError, naming
    the path and line)."""
    from mapnav_eval.score import read_event_stream
    return read_event_stream(path, missing_ok=missing_ok)


def read_run(run_dir) -> dict:
    """What every analysis of a finished run starts from: its folder, its name (the report's run name, else the
    folder's), its design (the one its report's configuration names: the run's spec, as the runner writes it), its
    report (report.json), its episode row (evaluation/episode.json) and the report's evaluation block. Both records
    are required, and a report whose configuration names no design is refused (ValueError, naming the file)."""
    run_dir = Path(run_dir)
    report = read_json(run_dir / "report.json")
    episode, config = read_json(run_dir / "evaluation/episode.json"), report.get("config") or {}
    if not config.get("design"):
        raise ValueError(f"{run_dir / 'report.json'}: its config names no design")
    return {"dir": str(run_dir), "name": config.get("run_name") or run_dir.name, "design": config["design"],
            "report": report, "episode": episode, "evaluation": report.get("evaluation") or {}}


def path_summary(evaluation) -> dict:
    """The path the scorer measured against the frozen reference, from a report's evaluation block:
    ``{"path": {"path_length_m", "ref_length_m", "path_over_ref"}}`` (``path_length_m`` is the scorer's: the true path
    with rescue jumps and teleports left out), or ``{}`` for a run that was not scored."""
    evaluation = evaluation or {}
    walked, ref = evaluation.get("path_length_m"), evaluation.get("ref_length_m")
    if walked is None:
        return {}
    return {"path": {"path_length_m": walked, "ref_length_m": ref,
                     "path_over_ref": round(float(walked) / float(ref), 2) if ref else None}}


# The names report.json's evaluation block has given its success columns, newest first: since mapnav_eval 0.10.0 the
# record's (owner decision O25: the zones have a scale per setting); before it the outdoor radii named them, and a
# report.json written before 2026-10-22 names the outer zone's column success_paper_10m.
SUCCESS_NAMES = {"success": ("success", "success_harness_3m"),
                 "success_outer_zone": ("success_outer_zone", "success_footprint_10m", "success_paper_10m")}


def success_summary(evaluation) -> dict:
    """The success columns of a report's evaluation block under the record's names, whatever names the report gave
    them (``SUCCESS_NAMES``): ``{"success", "success_outer_zone", "success_zones"}``. A column the report does not
    have is None, and so are the zones of a report written before mapnav_eval 0.10.0, which did not record them."""
    evaluation = evaluation or {}
    out = {key: next((evaluation[name] for name in names if name in evaluation), None)
           for key, names in SUCCESS_NAMES.items()}
    out["success_zones"] = evaluation.get("success_zones")
    return out


def reported_or(record: dict, key: str, fallback):
    """The record's value for ``key`` when it has one (a count the method reports in its result.json), else
    ``fallback`` (the count from its events)."""
    return record[key] if record.get(key) is not None else fallback
