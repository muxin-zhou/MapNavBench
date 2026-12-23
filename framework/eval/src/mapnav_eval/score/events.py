"""The method's event rows (``events.jsonl``, ``mapnav.events/1``) as the evaluation side reads them. EVALUATION
SIDE ONLY.

``read_stream`` is the one reader of the file (the runner's ``run_records.read_events`` is this one): a missing file
or an old stream (rows without ``schema_version``) is read as such; a line that is not a JSON object before the last,
a row of an unknown format version, a stream mixing formats and text that is not UTF-8 are refused
(``EventsStreamError``, naming the path and line: MAINTAINING.md rule 3.7). The one tolerance: a last line cut short
(a killed method) is dropped. ``read_events`` gives the scorer's view: the rows, or None when not recorded.

``blind_arrival`` says whether the trip's arrival was declared with no look since the robot last moved (fw-21: the
metric that says whether a refusal rule is worth adding; nothing the model reads changes). What counts, over every
harness's rows (the shared kinds only; a row's ``x`` is never read):
- a motion: a ``tool_result`` with status ok whose ``tool_call`` (its ``cause``) has effect ``move`` (the tool
  registry's class, written on every served call, so a plug-in's motion tool counts whatever its name), or an
  ``action`` end row with ok true of a motion action (MapGPT's legs; ``LOOK_ACTIONS`` are not motions). A compound
  tool (``COMPOUND_TOOLS``: mip_nav's ``step``, a list of actions run through the action tools) is no motion by its
  own result: each action it ran has its own ``tool_call`` and ``tool_result`` rows, and those count. Its own result
  comes after them, so it would count a step that only declared, or only localized, as a motion;
- a look: a ``tool_result`` with status ok of a look tool (``LOOK_TOOLS``), or a ``views`` row;
- the arrival: the moment it was declared, the ``tool_call`` row the trip's ``arrival_declared`` row names
  (``data.details.tool_call``, the declaring call's seq: ``mapnav_agent.actions``), or, when it names none in the
  stream, the ``arrival_declared`` row itself (one per declared arrival, the runner's arrival check), which the agent
  core writes at the trip's end, after the rows of the call that declared.
A trip that never moved before declaring is blind exactly when it never looked. This is version 2 of the metric
(``metrics.LADDER``); version 1 counted a compound tool's own result as a motion and read up to the trip's
``arrival_declared`` row, so every arrival declared inside a ``step`` was blind.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Mapping, Optional, Sequence

from ..jsonl import jsonl_lines

SCHEMA_VERSION = "mapnav.events/1"
MOVE = "move"                       # mapnav_agent.tools.MOVE: the effect class of a tool that moves the robot
LOOK_TOOLS = ("look",)
LOOK_ACTIONS = ("look",)
# mapnav_agent.tools.STEP: a tool that runs a list of actions through the action tools, each with its own tool_call and
# tool_result rows; its own result is no motion (module docstring)
COMPOUND_TOOLS = ("step",)
OK = "ok"


class EventsStreamError(ValueError):
    """An events.jsonl that is there but cannot be read as one event stream (``read_stream``): a scoring refusal."""


def row_format(row: Mapping) -> Optional[str]:
    """The format of one row: SCHEMA_VERSION, or None for a row of an old stream; any other version is refused."""
    version = row.get("schema_version")
    if version is None:
        return None
    if version != SCHEMA_VERSION:
        raise EventsStreamError(f"events row seq {row.get('seq')}: unknown event format {version!r} "
                                f"(this reader reads {SCHEMA_VERSION} and the old rows without schema_version)")
    return version


def read_stream(path, *, missing_ok: bool = True) -> dict:
    """{"format": SCHEMA_VERSION or None (an old stream, or no rows), "rows": [...]} of an events.jsonl (module
    docstring). A missing file gives no rows when ``missing_ok``, else raises FileNotFoundError."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return {"format": None, "rows": []}
        raise
    except ValueError as exc:                  # not UTF-8 text
        raise EventsStreamError(f"{path}: {exc}") from None
    lines = [(number, line) for number, line in enumerate(jsonl_lines(text), 1) if line.strip()]
    rows, formats = [], set()
    for i, (number, line) in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if i == len(lines) - 1:
                break
            raise EventsStreamError(f"{path}:{number}: not JSON") from None
        if not isinstance(row, dict):
            raise EventsStreamError(f"{path}:{number}: not a JSON object")
        try:
            formats.add(row_format(row))
        except EventsStreamError as exc:
            raise EventsStreamError(f"{path}:{number}: {exc}") from None
        rows.append(row)
    if len(formats) > 1:
        raise EventsStreamError(f"{path}: rows of more than one event format ({sorted(map(str, formats))})")
    return {"format": formats.pop() if formats else None, "rows": rows}


def read_events(path) -> Optional[List[dict]]:
    """The scorer's view of an events.jsonl: its rows in order, or None (not recorded) when the file is missing or
    holds an old stream. Anything else ``read_stream`` refuses raises EventsStreamError."""
    stream = read_stream(path)
    return stream["rows"] if stream["format"] == SCHEMA_VERSION else None


def _data(row: Mapping) -> Mapping:
    data = row.get("data")
    return data if isinstance(data, Mapping) else {}


def is_motion(row: Mapping, calls: Optional[Mapping[int, Mapping]] = None) -> bool:
    """``calls``: {seq: tool_call row} of the stream, which a tool_result's ``cause`` names."""
    kind, data = row.get("kind"), _data(row)
    if kind == "tool_result":
        call = _data((calls or {}).get(row.get("cause")) or {})
        return data.get("status") == OK and call.get("effect") == MOVE and call.get("tool") not in COMPOUND_TOOLS
    return (kind == "action" and row.get("phase") == "end" and data.get("ok") is True
            and data.get("action") not in LOOK_ACTIONS)


def is_look(row: Mapping) -> bool:
    kind, data = row.get("kind"), _data(row)
    if kind == "tool_result":
        return data.get("tool") in LOOK_TOOLS and data.get("status") == OK
    return kind == "views"


def declared_at(rows: Sequence[Mapping]) -> Optional[int]:
    """The index of the row at which the trip's arrival was declared (module docstring): the ``tool_call`` row its
    ``arrival_declared`` row names (``data.details.tool_call``) when that row comes before it, else the
    ``arrival_declared`` row; None without one."""
    arrival = next((i for i, row in enumerate(rows) if row.get("kind") == "arrival_declared"), None)
    if arrival is None:
        return None
    details = _data(rows[arrival]).get("details")
    named = details.get("tool_call") if isinstance(details, Mapping) else None
    if named is None or isinstance(named, bool):
        return arrival
    return next((i for i, row in enumerate(rows[:arrival]) if row.get("kind") == "tool_call"
                 and row.get("seq") == named), arrival)


def blind_arrival(rows: Optional[Sequence[Mapping]]) -> Optional[bool]:
    """True when the trip's arrival was declared with no look after its last motion (module docstring); False when a
    look came after it; None without rows or without a declared arrival."""
    if not rows:
        return None
    arrival = declared_at(rows)
    if arrival is None:
        return None
    calls = {row.get("seq"): row for row in rows if row.get("kind") == "tool_call"}
    fresh = False
    for row in rows[:arrival]:
        if is_motion(row, calls):
            fresh = False
        elif is_look(row):
            fresh = True
    return not fresh
