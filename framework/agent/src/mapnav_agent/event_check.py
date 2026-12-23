"""The check of a trip's events against mapnav.events/1 (the schemas in ``configs/schemas/events/v1/``): every row against its
kind's schema (a harness-only kind against the envelope), and the stream rules no row schema states:

- S1 seq is dense from 0; S2 the first row is trip_start; S3 at most one trip_end, and it is the last row;
- S4 a kind that is not common is ``<harness>.<name>`` of the trip's harness;
- S5 a row's cause names an earlier row (a model_call end names a model_call start of the same role, an action end
  an action start);
- S6 every model_call start is answered by its end before the next start of the same role, and none is left open at
  trip_end (so a call is pending exactly when the last row is a model_call start);
- S7 (when the harness's counted sources are given) a localization row is counted exactly when its source is one the
  harness declares as counted (its contract's counted sources; a harness that declares none counts none).

Every harness's tests run it on the rows their trips write (``mapnav_agent.testing.event_schema``), and the runner runs
it after every trip on the method's events.jsonl (report.json ``events_check``; the one module of the agent core the
runner reads events with). Needs jsonschema, imported when a row is first checked."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from .events import COMMON_KINDS, schema_dir
from .jsonl import jsonl_lines


def _registry():
    from referencing import Registry, Resource
    resources = []
    for path in [schema_dir() / "envelope.schema.json", *sorted((schema_dir() / "kinds").glob("*.schema.json"))]:
        schema = json.loads(path.read_text(encoding="utf-8"))
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


_VALIDATORS: dict = {}


def validator(kind: str):
    """The jsonschema validator of one kind's rows (the envelope's for a harness-only kind)."""
    from jsonschema import Draft7Validator
    key = kind if kind in COMMON_KINDS else "<harness>"
    if key not in _VALIDATORS:
        path = schema_dir() / ("envelope.schema.json" if key == "<harness>" else f"kinds/{kind}.schema.json")
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft7Validator.check_schema(schema)
        _VALIDATORS[key] = Draft7Validator(schema, registry=_registry())
    return _VALIDATORS[key]


def row_problems(row: Mapping) -> list[str]:
    kind = row.get("kind") if isinstance(row.get("kind"), str) else ""
    return [f"seq {row.get('seq')} {kind}: {'/'.join(map(str, e.absolute_path))}: {e.message}"
            for e in validator(kind).iter_errors(dict(row))]


def stream_problems(rows: Iterable[Mapping], harness: str, *,
                    counted_sources: Iterable[str] | None = None) -> list[str]:
    """Every problem of a stream: its rows' schema problems, then S1-S6, and S7 when ``counted_sources`` is given."""
    rows = list(rows)
    problems: list[str] = []
    for row in rows:
        problems += row_problems(row)
    if [r.get("seq") for r in rows] != list(range(len(rows))):
        problems.append("S1: seq is not dense from 0")
    if rows and rows[0].get("kind") != "trip_start":
        problems.append("S2: the first row is not trip_start")
    ends = [i for i, r in enumerate(rows) if r.get("kind") == "trip_end"]
    if len(ends) > 1 or (ends and ends[0] != len(rows) - 1):
        problems.append("S3: trip_end is not the one last row")
    by_seq = {r.get("seq"): r for r in rows}
    open_calls: dict[str, int] = {}
    for row in rows:
        kind, seq = row.get("kind"), row.get("seq")
        if kind not in COMMON_KINDS and not str(kind).startswith(f"{harness}."):
            problems.append(f"S4: seq {seq}: kind {kind!r} is neither common nor {harness}.<name>")
        cause = row.get("cause")
        if cause is not None:
            earlier = by_seq.get(cause)
            if earlier is None or cause >= seq:
                problems.append(f"S5: seq {seq}: cause {cause} names no earlier row")
            elif kind in ("model_call", "action") and row.get("phase") == "end" and (
                    earlier.get("kind") != kind or earlier.get("phase") != "start"
                    or (kind == "model_call" and earlier.get("role") != row.get("role"))):
                problems.append(f"S5: seq {seq}: a {kind} end's cause is not its start")
        if kind == "model_call":
            role = row.get("role")
            if row.get("phase") == "start":
                if role in open_calls:
                    problems.append(f"S6: seq {seq}: a {role} model_call starts before seq {open_calls[role]} ended")
                open_calls[role] = seq
            elif row.get("phase") == "end":
                if open_calls.get(role) != cause:
                    problems.append(f"S6: seq {seq}: a {role} model_call end answers no open start")
                open_calls.pop(role, None)
        if kind == "trip_end" and open_calls:
            problems.append(f"S6: model_call starts {sorted(open_calls.values())} never ended")
        if counted_sources is not None and kind == "localization" and isinstance(row.get("data"), Mapping):
            data, declared = row["data"], set(counted_sources)
            if bool(data.get("counted")) != (data.get("source") in declared):
                problems.append(f"S7: seq {seq}: a localization of source {data.get('source')!r} has counted "
                                f"{data.get('counted')!r}, but the harness counts {sorted(declared)}")
    return problems


def read_events(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in jsonl_lines(Path(path).read_text(encoding="utf-8")) if line.strip()]


def assert_valid_events(path_or_rows, harness: str, *, counted_sources: Iterable[str] | None = None) -> list[dict]:
    """Every row valid and the stream rules kept, else AssertionError naming every problem; returns the rows."""
    rows = read_events(path_or_rows) if isinstance(path_or_rows, (str, Path)) else list(path_or_rows)
    problems = stream_problems(rows, harness, counted_sources=counted_sources)
    assert not problems, "events not in mapnav.events/1:\n" + "\n".join(problems[:40])
    return rows


MAX_PROBLEMS = 50


def check_file(path: str | Path, harness: str) -> dict:
    """The post-run check of a method's events.jsonl (the runner's report.json ``events_check``): {"format", "rows",
    "problems" (at most MAX_PROBLEMS), "problems_total", "valid"}; an old stream (rows without ``schema_version``, the
    runs before C8) is {"format": None, "skipped": why, "valid": None}; a missing file {"skipped", "valid": None}; a
    line that is not JSON or a row of an unknown format version is a problem (``unknown_format``: that version)."""
    path = Path(path)
    if not path.is_file():
        return {"format": None, "skipped": f"no events file ({path})", "valid": None}
    rows, problems, unknown = [], [], None
    for number, line in enumerate(jsonl_lines(path.read_text(encoding="utf-8")), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            problems.append(f"line {number}: not JSON ({exc})")
    versions = {row.get("schema_version") for row in rows if isinstance(row, dict)}
    if versions == {None}:
        return {"format": None, "skipped": "an old stream (no schema_version): not mapnav.events/1", "valid": None,
                "rows": len(rows)}
    from .events import SCHEMA_VERSION
    other = sorted(str(v) for v in versions - {SCHEMA_VERSION})
    if other:
        unknown = other[0]
        problems.append(f"rows of a format this checker does not read: {other}")
    else:
        problems += stream_problems(rows, harness)
    return {"format": SCHEMA_VERSION if not other else unknown, "rows": len(rows),
            "problems": problems[:MAX_PROBLEMS], "problems_total": len(problems), "valid": not problems,
            **({"unknown_format": unknown} if unknown else {})}
