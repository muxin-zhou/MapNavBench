"""The trip's owned map (P31, the option ``working_map=graph``; G2): one ``mapnav_toolkit.working_graph.WorkingGraph`` seeded with
the base of the map's reading as the run sends it (``trip.build_map_base``, the frozen map's base), which the agent corrects through
the ``map`` tool and the harness feeds with what the step tool reported. The env (``env.Map2WorldEnv``) calls it; nothing here is a
verb.

What is written, and from what (each a call of the core's of its own, one writer a call):
- a ``map`` call: the agent's statements and question as given (``WorkingGraph.call``, writer ``agent``), each accepted or refused on
  its own; the core's answer is what the model reads;
- a localize row of a step, as it runs: the agent's ``at`` by its point, on the base's picture (writer ``agent``): one way of stating
  the position, the map's ``at`` the other;
- a walk or a turn row: what ``working_map_loop.moves_of`` gives for that one row as it is sent, with the turn that waits from the rows
  before (``pending``; a localize, and an ``at`` the core accepted in a map call, drop it): a walk's ``moved`` (writer ``harness``). The
  numbers are the row's as sent, never the odometry; a walk the trip's end cut short is a ``moved`` with no metres.
A row with ``refused`` writes nothing. Every entry's ``ref`` is ``event:<seq>`` of the tool call's ``tool_call`` row (the map call's,
or the step's) and its stop is the trip's (``trip.stop``). A localize's ``at`` the core refuses is the agent's own doing, not a bug: the
core refuses it only when no live node is left to place the point on (``NOTHING_HERE``: the agent retired them all; the point is on the
picture, which step's check held first) or when both its numbers are below 1 (``POINT_FRACTIONS``: fractions of the picture, as the
JSON reading gives a node's position, not pixels; G3's fix pass); the localize still counts as a localize, and the core's refusal is the first line of the line
after that step. A ``moved`` the core refuses is a bug of ours: kept in the refusal log and named in result.json's
``details.close_errors``; never sent to the model.

The line after a step (``line``): the core's ``working_graph_text.step_line_text``, where the agent last said it is (``LAST_AT``, or
``NO_AT``) and, after a position, the metres the step tool reported since, after the refusal of a localize of that step, if any: the
core's own words (``working_graph_words``), so its words' sha256 covers it, and no join of the harness's.

Records, under the trip's folder (``WORKING_GRAPH_DIR``):
- ``log.jsonl``: the core's log (``working_graph.log_bytes``), written whole after each call that logs, through a temporary file and a
  rename (the core has no line writer, and its reader refuses a torn line): a killed trip's log reads with ``read_log`` as of its
  last write;
- ``refusals.jsonl``: the core's refusal log (``working_graph.refusals_bytes``), the same way;
- ``answers.jsonl``: its header (``ANSWERS_SCHEMA`` and the base's identity), then one line per text sent, each written whole and
  flushed: a ``map`` call's whole answer and each line after a step ({ref, stop, tool, text}); ``read_answers`` reads it back and
  names a torn last line (a trip killed while it wrote one);
- ``state.json``: the state at the close (``working_graph.state_bytes``), written by ``close``.
A kill between the two renames of a call leaves the log of that call and the refusal log of the call before it. result.json's
``log_sha256`` and ``log_entries`` are checked by ``read_log`` when it is given them; ``refusals_sha256``, ``refusals_count`` and
``answers_sha256``, written at the close, record the set, and nothing in the framework reads them yet.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from mapnav_agent.tools import LOCALIZE, graph_model_words_sha256, map_words_sha256
from mapnav_agent.working_map_loop import moves_of
from mapnav_toolkit.working_graph import WorkingGraph, log_bytes, refusals_bytes, state_bytes
from mapnav_toolkit.working_graph_text import step_line_text, words_sha256
from mapnav_toolkit.working_map import Base

WORKING_GRAPH_DIR = "working_graph"
LOG_FILE, REFUSALS_FILE, ANSWERS_FILE, STATE_FILE = "log.jsonl", "refusals.jsonl", "answers.jsonl", "state.json"
ANSWERS_SCHEMA = "mip_nav.working_graph_answers/1"
# One event row per map call, and per step that wrote an entry or was sent the line, after its tool_result row, caused by its
# tool_call row: {entries: the log's sequence numbers (``Entry.seq``) of the entries it wrote, refused: [{index, code}] of its refused
# statements (index 1, 2, ... in the call's list; a step's localize the core refused: its row's index from 0, code and all, beside a
# close error), question: {"kind", "code"} of the map call's question (code null when answered) or null, text_sha256: the sha256 of
# the text sent (the map call's answer, the step's line) or null}
EVENT_KIND = "mip_nav.working_graph"
MAP_AT_SOURCE = "map_at"            # the localization rows of a map call's last accepted at (counted, as localize's)
ANSWER_KEYS = ("ref", "stop", "text", "tool")
TORN_ANSWER = ("the answers' last line ends in no newline (the trip was stopped while it was written): that line is dropped, and "
               "{lines} answers are read")


def ref_of(seq: int) -> str:
    """An entry's reference: the tool call's ``tool_call`` row."""
    return f"event:{seq}"


def stated_point(state: Any, statement: Any) -> tuple[float, float]:
    """The point on the picture (pixels) an accepted ``at`` states, as things stood at it: the point given, or the node's point,
    or the point at the fraction along the way, each end at its newest point not after the statement (``Node.points``)."""
    effect = statement.effect
    if effect.get("point") is not None:
        return float(effect["point"][0]), float(effect["point"][1])
    seq, position = statement.entry.seq, effect["position"]

    def at(node: str) -> tuple[float, float]:
        x, y, _ = [p for p in state.nodes[node].points if p[2] <= seq][-1]
        return x, y

    if position.node is not None:
        return at(position.node)
    way = state.ways[position.way]
    (ux, uy), (vx, vy), f = at(way.u), at(way.v), position.fraction
    return ux + f * (vx - ux), uy + f * (vy - uy)


def _ascii_line(value: Mapping[str, Any]) -> bytes:
    """One JSON line of answers.jsonl: keys sorted, no spaces, every non-ASCII character escaped, so no line of it can
    split on any kind of line break."""
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")


class TripGraph:
    """One trip's owned map on ``base`` (its picture is the map picture as sent: ``trip.MipNavTrip.run`` holds them equal before the
    first model call), its records in ``folder`` (module docstring)."""

    def __init__(self, base: Base, folder: str | Path, parameters: Any = None):
        self.graph = WorkingGraph.start(base, parameters)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pending: float | int | None = 0          # the turn waiting for a walk, across steps (``moves_of``)
        self.errors: list[dict] = []                   # what went wrong on our side: result.json's close errors
        self.calls = 0                                 # the map calls answered
        self.lines = 0                                 # the lines after a step sent
        self.statements: Counter = Counter()           # the statements accepted, by (writer, kind)
        self.questions: Counter = Counter()            # the questions answered, by kind
        self.refused: Counter = Counter()              # the agent's statements and questions refused, by code
        self.call_refusals = 0                         # the map calls refused whole (``MAP_CALL_REFUSAL``)
        self._refused: dict[str, list] = {}            # the localizes the core refused, by their step's ref, for its line
        self.ended_by: dict | None = None              # the map call an exception of ours ended the trip at: {ref, type}
        self._sync()
        self._answers = (self.folder / ANSWERS_FILE).open("wb")
        self._answers.write(_ascii_line({"schema": ANSWERS_SCHEMA, **base.identity}))
        self._answers.flush()
        self.closed = False

    @property
    def base(self) -> Base:
        return self.graph.base

    @property
    def state(self) -> Any:
        return self.graph.state

    def _whole(self, name: str, data: bytes) -> None:
        temporary = self.folder / f".{name}.tmp"
        temporary.write_bytes(data)
        os.replace(temporary, self.folder / name)

    def _sync(self) -> None:
        """The log and the refusal log, each rewritten whole by a rename."""
        self._whole(LOG_FILE, log_bytes(self.graph))
        self._whole(REFUSALS_FILE, refusals_bytes(self.graph))

    def _apply(self, writer: str, statements: list, ask: Any = None, *, stop: int, ref: str) -> Any:
        before = len(self.graph.entries), len(self.graph.refusals)
        called = self.graph.call(statements, ask, stop=stop, ref=ref, writer=writer)
        self.graph = called.graph
        if (len(self.graph.entries), len(self.graph.refusals)) != before:
            self._sync()
        for statement in called.statements:
            if statement.accepted:
                self.statements[(writer, statement.op)] += 1
        return called

    # -- the agent's map call ----------------------------------------------------------------------------------------
    def call(self, do: Sequence[Any], ask: Any, *, stop: int, ref: str) -> Any:
        """One map call of the agent's (``WorkingGraph.call``): the core's ``Called``. An ``at`` accepted drops the turn waiting for a
        walk, as a localize does."""
        called = self._apply("agent", list(do), ask, stop=stop, ref=ref)
        self.calls += 1
        for statement in called.statements:
            if statement.refusal is not None:
                self.refused[statement.refusal.code] += 1
        if called.question is not None:
            self.questions[next(iter(called.question.args))] += 1
        if called.question_refusal is not None:
            self.refused[called.question_refusal.code] += 1
        if any(s.accepted and s.op == "at" for s in called.statements):
            self.pending = 0
        return called

    # -- a step's rows, as they run --------------------------------------------------------------------------------------
    def row(self, kind: str, value: Any, row: Mapping[str, Any], *, index: int, stop: int, ref: str,
            ran: bool = True) -> tuple[list[int], list[dict]]:
        """The entries of one row of a step as it is sent (``row``: the entry ``act`` returns), written now: their seqs, and the
        localize the core refused ({index, code}, a close error of ours). ``ran``: the row ran to its end (False: the trip's end cut
        it short, and only what ``moves_of`` gives for the row is written)."""
        if "refused" in row:
            return [], []
        written, refused = [], []
        if ran and kind == LOCALIZE:
            called = self._apply("agent", [{"at": {"point": list(value)}}], stop=stop, ref=ref)
            (statement,) = called.statements
            if statement.accepted:
                written.append(statement.entry.seq)
            else:                     # the agent's doing (NOTHING_HERE, POINT_FRACTIONS): said in the line after the step
                refused.append({"index": index, "code": statement.refusal.code})
                self.refused[statement.refusal.code] += 1
                self._refused.setdefault(ref, []).append(statement)
        moves, self.pending = moves_of({"results": [dict(row)]}, self.pending)
        for _, args in moves:
            called = self._apply("harness", [{"moved": args}], stop=stop, ref=ref)
            (statement,) = called.statements
            if statement.accepted:
                written.append(statement.entry.seq)
            else:
                self.errors.append({"type": "WorkingGraphRefusal", "message": f"the owned map refused the harness's moved of "
                                    f"{ref} ({statement.refusal.code}: {statement.refusal.reason}): a bug of ours"})
        return written, refused

    def line(self, ref: str | None = None, now: int = 0) -> str:
        """The line after the step of ``ref`` (module docstring), from the state as it stands: the core's
        ``step_line_text``, after the core's refusal of that step's localize, if any."""
        return step_line_text(self.state, self._refused.pop(ref, []) if ref is not None else (), now)

    def sent(self, tool: str, text: str, *, stop: int, ref: str) -> str:
        """A text sent to the model (a map call's answer, a step's line), kept whole in ``answers.jsonl``; its sha256."""
        self._answers.write(_ascii_line({"ref": ref, "stop": stop, "tool": tool, "text": text}))
        self._answers.flush()
        if tool == "step":
            self.lines += 1
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def close(self) -> None:
        """At the trip's end: the answers' file closed, and the state written (``state.json``)."""
        if self.closed:
            return
        self.closed = True
        self._answers.close()
        (self.folder / STATE_FILE).write_bytes(state_bytes(self.state))

    def record(self) -> dict:
        """result.json's ``working_graph``: the seed (its identity), the parameters, the words' hashes (the core's and the map tool's
        own), the accepted statements by writer and kind, the questions by kind, the refusals by code, the map calls and the lines sent,
        and the log as written: its path, sha256 and number of entries (what ``read_log`` takes as the record); the refusal log's
        sha256 and count and the answers' sha256 (kept for a reader of the set; nothing in the framework reads them yet); and
        ``ended_by``, the map call ({ref, type}) at which an exception of ours ended the trip, or null."""
        by_writer: dict[str, dict] = {}
        for (writer, op), count in sorted(self.statements.items()):
            by_writer.setdefault(writer, {})[op] = count
        log = self.folder / LOG_FILE
        return {"topology_sha256": self.base.topology_sha256, "picture": list(self.base.picture),
                "parameters": self.graph.parameters.to_json(), "words_sha256": words_sha256(),
                "map_words_sha256": map_words_sha256(), "model_words_sha256": graph_model_words_sha256(), "statements": by_writer,
                "questions": dict(sorted(self.questions.items())), "refused": dict(sorted(self.refused.items())),
                "calls": self.calls, "call_refusals": self.call_refusals, "lines": self.lines,
                "log": f"{WORKING_GRAPH_DIR}/{LOG_FILE}", "log_entries": len(self.graph.entries),
                "log_sha256": _file_sha256(log), "refusals_count": len(self.graph.refusals),
                "refusals_sha256": _file_sha256(self.folder / REFUSALS_FILE),
                "answers_sha256": _file_sha256(self.folder / ANSWERS_FILE), "ended_by": self.ended_by}


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read_answers(base: Base, data: bytes) -> tuple[list[dict], str | None]:
    """``answers.jsonl`` read back strictly: its header (``ANSWERS_SCHEMA`` and ``base``'s identity), then each line a JSON
    object of exactly ``ANSWER_KEYS``; and None, or, for a trip killed while it wrote a line, the answers less that torn last
    line and the words that say so (``TORN_ANSWER``). Any other fault is a ValueError naming its line."""
    torn = None
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        torn = TORN_ANSWER.format(lines=max(data.count(b"\n") - 1, 0))
    lines = data.decode("utf-8").split("\n")[:-1] if data else []
    if not lines or json.loads(lines[0]) != {"schema": ANSWERS_SCHEMA, **base.identity}:
        raise ValueError(f"line 1 of answers.jsonl is not its header {ANSWERS_SCHEMA} of this base")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f"line {number} of answers.jsonl is not JSON") from None
        if not (isinstance(row, dict) and tuple(sorted(row)) == ANSWER_KEYS and isinstance(row["text"], str)):
            raise ValueError(f"line {number} of answers.jsonl is not one answer {list(ANSWER_KEYS)}")
        rows.append(row)
    return rows, torn
