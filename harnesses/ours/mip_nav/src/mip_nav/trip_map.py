"""The trip's working map (P30, the option ``working_map=on``; W2b-2a): one ``mapnav_toolkit.working_map.WorkingMap`` on
the base of the map's reading as the run sends it (``trip.build_map_base``), written as the step's rows run and read
back by the evaluation through ``read_log``. The env (``env.Map2WorldEnv``) calls it; nothing here is a verb.

What is written, and from what (``env.Map2WorldEnv.act``, row by row, as each row runs):
- a localize row: the agent's ``at``, its point as given, on the base's picture (``working_map_loop.localize_operation``);
- a mark row (mark_way, mark_place, remark): the agent's mark, the action as given (``working_map_loop.mark_operation``);
- a walk or a turn row: what ``working_map_loop.moves_of`` gives for that one row as it is sent, with the turn that
  waits on this map from the rows before (``pending``): a walk's ``moved``, the harness's only entry. The numbers are
  the row's as sent (15.149 m asked is 15.1 m shown and logged), never the odometry or the unrounded metres. A walk the
  trip's end cut short is a ``moved`` with no metres: its row as step.py dumps it has none, and the agent was never sent
  it (the step's result is the trip's end); no number the step tool did not show is ever written.
A row with ``refused`` writes nothing. Every entry's ``ref`` is ``event:<seq>`` of the step's ``tool_call`` row and its
stop is the trip's stop (``trip.stop``). A mark the check refused (the whole step is then refused) is no entry: it
goes to ``step_refusals.jsonl``. An operation the core refuses while a row runs cannot be the model's (the check
ran the same rules first): it is a bug of ours, kept in the core's refusal log and named in result.json's
``details.close_errors``; it is never sent to the model.

Records, under the trip's folder (``WORKING_MAP_DIR``):
- ``log.jsonl``: the core's log (``working_map.log_bytes``): its header at the start, then one canonical line per
  entry, each written whole and flushed as it is made. A trip killed mid-write leaves a last line without ``\\n``:
  ``read_trip_log`` drops that line and says so; the state of a killed trip is the replay of the entries read.
- ``refusals.jsonl``: the core's refusal log (``working_map.refusals_bytes``), the same way: expected to hold its header
  alone.
- ``step_refusals.jsonl``: each mark the step-wide check refused (``STEP_REFUSALS_SCHEMA``): the step's ``event:<seq>``,
  the stop, the action's index, the action as given, the core's code and the words the model read.
- ``state.json``: the state at the close (``working_map.state_bytes``), written by ``close``.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from mapnav_agent.tools import (LOCALIZE, OPTIONAL_STEP_ACTIONS, REMARK_SHAPE, WORKING_MAP_ACTIONS, WORKING_MAP_AT,
                                WORKING_MAP_LINES, WORKING_MAP_ON_WAY, WORKING_MAP_REFUSALS)
from mapnav_agent.working_map_loop import MarkProblem, localize_operation, mark_operation, moves_of
from mapnav_toolkit.records import canonical_json, canonical_line
from mapnav_toolkit.working_map import Base, WorkingMap, log_bytes, read_log, refusals_bytes, state_bytes
from mapnav_toolkit.working_map_text import loop_words_sha256

WORKING_MAP_DIR = "working_map"
LOG_FILE, REFUSALS_FILE, STEP_REFUSALS_FILE, STATE_FILE = "log.jsonl", "refusals.jsonl", "step_refusals.jsonl", "state.json"
STEP_REFUSALS_SCHEMA = "mip_nav.working_map_step_refusals/1"
# One event row per step that wrote an entry, was refused for a mark, or was sent the snapshot: {entries: the log's sequence numbers
# (``Entry.seq``, not event seqs) of the entries the step wrote, step_refusals: [{index, code}], snapshot_sha256: the text sent, or null}
EVENT_KIND = "mip_nav.working_map"
TORN_LINE = ("the log's last line ends in no newline (the trip was stopped while it was written): that line is dropped, "
             "and the state is the replay of the {entries} entries before it")


def ref_of(seq: int) -> str:
    """An entry's reference: the step's ``tool_call`` row."""
    return f"event:{seq}"


def action_words() -> dict:
    """The step's words for the working map's three actions, which the toolkit's ``loop_words_sha256`` does not cover
    (they are the agent core's, ``mapnav_agent.tools``): each action's sentence and shape refusal, the refusals by the
    core's code, the two forms of where the agent last said it is, and the step's closing clause."""
    return {"sentences": {name: list(OPTIONAL_STEP_ACTIONS[name]) for name in WORKING_MAP_ACTIONS},
            "refusals": {name: dict(WORKING_MAP_REFUSALS[name]) for name in WORKING_MAP_ACTIONS},
            "remark_shape": REMARK_SHAPE, "at": WORKING_MAP_AT, "on_way": WORKING_MAP_ON_WAY, "lines": WORKING_MAP_LINES}


def action_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``action_words``."""
    return hashlib.sha256(canonical_json(action_words()).encode("utf-8")).hexdigest()


def _line(value: Mapping[str, Any]) -> bytes:
    """One JSON line of a record of ours: canonical, or, for a text no UTF-8 holds (a lone surrogate the model sent), the
    same with every non-ASCII character escaped (never lost)."""
    try:
        return canonical_line(value)
    except (UnicodeEncodeError, ValueError):
        return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")


class TripMap:
    """One trip's working map on ``base`` (its picture is the map picture as sent: ``trip.MipNavTrip.run`` holds them
    equal before the first model call), its records in ``folder`` (module docstring)."""

    def __init__(self, base: Base, folder: str | Path, rules: Any = None):
        self.map = WorkingMap.start(base, rules)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pending: float | int | None = 0           # the turn waiting for a walk, across steps (``moves_of``)
        self.errors: list[dict] = []                    # what went wrong on our side: result.json's close errors
        self.step_refused: Counter = Counter()          # the step refusals by the core's code
        self._log = (self.folder / LOG_FILE).open("wb")
        self._refusals = (self.folder / REFUSALS_FILE).open("wb")
        self._step = (self.folder / STEP_REFUSALS_FILE).open("wb")
        self._write(self._log, log_bytes(self.map))                   # the header alone
        self._write(self._refusals, refusals_bytes(self.map))
        self._write(self._step, _line({"schema": STEP_REFUSALS_SCHEMA, **base.identity}))
        self.closed = False

    @property
    def base(self) -> Base:
        return self.map.base

    @staticmethod
    def _write(handle: Any, data: bytes) -> None:
        handle.write(data)
        handle.flush()

    def _apply(self, writer: str, op: str, args: Mapping[str, Any], *, stop: int, ref: str) -> int | None:
        """One operation: an accepted one is one more line of the log (its seq returned); a refused one, a bug of ours,
        goes to the core's refusal log and to the close errors (None returned)."""
        outcome = self.map.apply(writer, op, args, stop=stop, ref=ref)
        self.map = outcome.map
        if outcome.accepted:
            self._write(self._log, canonical_line(outcome.entry.to_json()))
            return outcome.entry.seq
        self._write(self._refusals, canonical_line(outcome.refusal.to_json()))
        self.errors.append({"type": "WorkingMapRefusal", "message": f"the working map refused the {writer}'s {op} of "
                            f"{ref} while its row ran ({outcome.refusal.code}: {outcome.refusal.reason}): a bug of ours"})
        return None

    def row(self, kind: str, value: Any, row: Mapping[str, Any], *, stop: int, ref: str, ran: bool = True) -> list[int]:
        """The entries of one row of a step as it is sent (``row``: the entry ``act`` returns, which step.py puts in the
        step's result), written now; their seqs. ``ran``: the row ran to its end (False: the trip's end cut it short,
        and only what ``moves_of`` gives for the row is written: a walk's ``moved`` with its metres unknown)."""
        if "refused" in row:
            return []
        written = []
        if ran and kind == LOCALIZE:
            op, args = localize_operation(value, self.base.picture)
            written.append(self._apply("agent", op, args, stop=stop, ref=ref))
        elif ran and kind in WORKING_MAP_ACTIONS:
            op, args = mark_operation(self.base, kind, value)
            written.append(self._apply("agent", op, args, stop=stop, ref=ref))
        moves, self.pending = moves_of({"results": [dict(row)]}, self.pending)
        for _, args in moves:
            written.append(self._apply("harness", "moved", args, stop=stop, ref=ref))
        return [seq for seq in written if seq is not None]

    def step_refusals(self, problems: Sequence[MarkProblem], actions: Sequence[Any], *, stop: int, ref: str) -> list[dict]:
        """The marks the step-wide check refused, each one line of ``step_refusals.jsonl``; their {index, code}."""
        out = []
        for problem in problems:
            action = actions[problem.index]
            self._write(self._step, _line({"ref": ref, "stop": stop, "index": problem.index, "action": action,
                                           "code": problem.code, "words": problem.line}))
            self.step_refused[problem.code] += 1
            out.append({"index": problem.index, "code": problem.code})
        return out

    def close(self) -> None:
        """At the trip's end: the files closed, and the state written (``state.json``)."""
        if self.closed:
            return
        self.closed = True
        for handle in (self._log, self._refusals, self._step):
            handle.close()
        (self.folder / STATE_FILE).write_bytes(state_bytes(self.map.state))

    def record(self) -> dict:
        """result.json's ``working_map``: the rules, the base, the words' hashes (the toolkit's snapshot words and the
        step's action words), the entries by writer and operation, the core's refusals, the step refusals by code, and
        the sha256 of the log as written."""
        counts: dict[str, Counter] = {}
        for entry in self.map.entries:
            counts.setdefault(entry.writer, Counter())[entry.op] += 1
        log = self.folder / LOG_FILE
        return {"rules": self.map.rules.to_json(), "topology_sha256": self.base.topology_sha256,
                "picture": list(self.base.picture), "loop_words_sha256": loop_words_sha256(),
                "action_words_sha256": action_words_sha256(),
                "entries": {writer: dict(sorted(ops.items())) for writer, ops in sorted(counts.items())},
                "refusals": len(self.map.refusals), "step_refusals": dict(sorted(self.step_refused.items())),
                "log": f"{WORKING_MAP_DIR}/{LOG_FILE}",
                "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest() if log.is_file() else None}


def read_trip_log(base: Base, data: bytes, rules: Any = None) -> tuple[WorkingMap, str | None]:
    """A trip's ``log.jsonl`` read back (``working_map.read_log``), and None; or, for a trip killed while it wrote a
    line, the log less its last line, which ends in no newline, and the words that say so (``TORN_LINE``). Every
    other fault is ``read_log``'s refusal."""
    torn = None
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        torn = TORN_LINE.format(entries=max(data.count(b"\n") - 1, 0))
    return read_log(base, data, rules), torn
