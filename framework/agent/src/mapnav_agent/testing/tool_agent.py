"""A test-only harness trip driven only by the action tools: the model (a stand-in that replies from a script) makes
one tool call per reply, ``look``, ``walk``, ``turn``, ``note`` or ``declare_arrival``, and nothing else moves the robot
or ends the trip. It proves the framework's action tools end to end on the CPU stand-in (the toolkit's box world behind
the real adapter and point controller): each reply is one call as structured output, a JSON object checked as every
``ToolRequest`` is, against the tool's JSON Schema from the registry (``read_call``; a native tool call carries the same
object), served by ``mapnav_agent.actions.ToolCalls`` over ``ActionTools`` (tool_call / tool_result rows with their effect, the
optional call-order rules, the trip's end on ``declare_arrival``), and the trip writes the shared records
(``events.jsonl`` in mapnav.events/1, ``result.json`` with the one arrival event of a declared arrival), which the
runner's readers and the scorer read like any harness's.

Not a harness of ours and not a method: it has no prompt set, no contract and no command; the turn texts below are a
test's words. A rejected reply gets one ``reply_rejected`` row and a turn naming its problems (``own_history``);
``max_turns`` model calls end the trip ``turn_budget`` (its ``limit`` row first).
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import time
from typing import Any, Callable, Sequence

import mapnav_agent
from ..actions import ActionTools, ToolCalls
from ..channels import fixed, picture, tag
from ..events import EventLog, RecordedGateway, ended_by_limit, record_rejected, trip_end_error, trip_start_data, trip_usage
from ..loop import TRIP_ENDINGS, call_model, trip_ending, write_result
from ..tools import REGISTRY, ToolRequest, ToolRequestError

HARNESS = "tool_agent"                   # its event log's harness name (its own kinds would be tool_agent.<name>)
ROLE = "driver"
ACTIONS = REGISTRY.allow("look", "walk", "turn", "note", "declare_arrival")
SEES = ("request", "tool_result:*", "own_history")
INSTRUCTIONS = ("You drive a robot only with tools. Each reply is one tool call, a JSON object: \"tool\" names one of "
                + ", ".join(ACTIONS.names) + ", the other keys are its arguments.\n")


class UnusableCall(ValueError):
    """A reply that is no allowed tool call; ``problems`` says why, in the words the next turn shows."""

    def __init__(self, problems: Sequence[str]):
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def _no_constant(name: str):
    raise ValueError(f"{name} is not a JSON number")


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} overflows a float")
    return value


def read_call(text: str, tools=ACTIONS) -> ToolRequest:
    """One tool call from a reply that is a JSON object: its ``tool`` must be allowed and the rest is its arguments,
    checked as every request is (``ToolSpec.problems``: the tool's JSON Schema, no key it does not take, the conditions
    the schema states only in words, such as a walk's one target); NaN, Infinity and a float that overflows are no
    numbers. UnusableCall otherwise."""
    try:
        obj = json.loads(text, parse_constant=_no_constant, parse_float=_finite)
    except ValueError:
        raise UnusableCall(["the reply is not one JSON object"]) from None
    if not isinstance(obj, dict) or obj.get("tool") not in tools:
        raise UnusableCall([f"tool: {obj.get('tool') if isinstance(obj, dict) else None!r} is not one of "
                            f"{', '.join(tools.names)}"])
    tool = obj.pop("tool")
    try:
        return ToolRequest(tool, obj)
    except ToolRequestError as refused:
        raise UnusableCall(refused.problems) from None


def session_room(gateway: Any) -> int | None:
    """The picture bytes ``gateway``'s session can still take; None when its backend has no image bound."""
    bound = getattr(gateway, "max_session_image_bytes", None)
    return None if bound is None else int(bound) - int(getattr(gateway, "session_image_bytes", 0) or 0)


class ToolDrivenTrip:
    """One trip. ``executor``: the shared point controller; ``gateway``: a frontier gateway (a ``ScriptedGateway``);
    ``rules``: a call-order rule set (``mapnav_agent.rules.Rules``) or None; ``ledger``: the run ledger (None offline);
    ``max_cap_m``: the largest walk a request may ask."""

    def __init__(self, *, executor: Any, gateway: Any, trip_dir: str | Path, request: str, rules: Any = None,
                 ledger: Any = None, max_turns: int = 20, max_cap_m: float | None = 20.0, setting: str = "K",
                 cameras: Sequence[str] | None = None, clock: Callable[[], float] = time.monotonic):
        self.executor, self.gateway, self.dir, self.request = executor, gateway, Path(trip_dir), request
        self.rules, self.ledger, self.max_turns, self.setting, self.clock = rules, ledger, max_turns, setting, clock
        self.max_cap_m = max_cap_m
        self.cameras = cameras
        self.dir.mkdir(parents=True, exist_ok=True)
        self.turns = 0

    def run(self) -> dict:
        started = self.clock()
        events = EventLog(self.dir / "events.jsonl", self.clock, harness=HARNESS)
        events.emit("trip_start", None, **trip_start_data(
            harness=HARNESS, setting=self.setting, roles={ROLE: {"model": "scripted", "backend": "scripted"}},
            tools={ROLE: ACTIONS.names}, prompt_dir=Path(__file__).parent, version=mapnav_agent.__version__))
        recorded = RecordedGateway(self.gateway, events, ROLE, sees=SEES, ledger=self.ledger,
                                   stop_id=lambda: self.turns)
        handler = ActionTools(self.executor, trip_dir=self.dir, events=events, ledger=self.ledger,
                              stop_id=lambda: self.turns, cameras=self.cameras)
        calls = ToolCalls(ACTIONS, handler, events, stop_id=lambda: self.turns,
                          order=None if self.rules is None else self.rules.start())
        termination, details, declared = None, {}, False
        try:
            self.gateway.start_trip(INSTRUCTIONS + "Request: " + self.request, [], channels=("request",))
            turn = fixed("Your first tool call.").turn()
            while True:
                if self.turns >= self.max_turns:
                    raise ended_by_limit(events, self.turns, name="turn_budget", value=self.turns,
                                         limit=self.max_turns)
                self.turns += 1
                reply = call_model(lambda: recorded.ask(turn, reason="act"), retries=0,
                                   on_failure=lambda exc, failure: None)
                try:
                    request = read_call(reply.raw_text)
                    if request.tool == "walk" and self.max_cap_m is not None and request.args["cap_m"] > self.max_cap_m:
                        raise UnusableCall([f"cap_m: at most {self.max_cap_m:g} m per walk"])
                except UnusableCall as err:
                    record_rejected(recorded, problems=err.problems, reasks_used=0, reasks_left=0, next="kept")
                    turn = tag("own_history", "Your reply was not used: " + "; ".join(err.problems)).turn()
                    continue
                result = calls.call(request, room=session_room(self.gateway))
                shown = tag(f"tool_result:{result.tool}", result.text or result.status)
                for path in result.images:
                    shown = shown + picture(f"tool_result:{result.tool}", path)
                turn = shown.turn(tools=ACTIONS.used(result))
        except TRIP_ENDINGS as exc:
            termination, details, declared = trip_ending(exc)
        result = {"declared_arrival": declared, "termination": termination, "turns": self.turns,
                  "walked_m": round(handler.walked_m, 3), "notes": list(handler.notes),
                  "tools": [r.record() for r in calls.results], "usage": trip_usage({ROLE: recorded}),
                  "wall_s": round(self.clock() - started, 3), "details": details}
        write_result(self.dir, result, emit=events.emit)
        events.emit("trip_end", None, termination=termination, declared_arrival=declared, wall_s=result["wall_s"],
                    usage_by_role=result["usage"], error=trip_end_error(termination, details))
        events.close()
        return result


__all__ = ["ACTIONS", "HARNESS", "ROLE", "SEES", "ToolDrivenTrip", "UnusableCall", "read_call"]
