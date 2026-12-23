"""The model's actions as tools: the handler of the action tools over the shared point controller (``ActionTools``)
and the server of a tool call of any effect outside a turn's read-only tool round (``ToolCalls``).

Owner's review (2026-10-22, §1.1.3, §1.5 item 1): walking, turning, capturing and declaring arrival were harness code
driven by a parsed "decide" object, so the call-order gates, the skills and the events could not bind to them and no
other harness could reuse them. Here they are registry tools (``mapnav_agent.tools``: ``walk``, ``turn``, ``look``,
``declare_arrival``, ``note``) with arguments, typed results and refusal words. No harness of ours offers them to a
model directly; mip_nav's env runs them under its ``observe`` and ``step``. A harness allows them by name
(``REGISTRY.allow``) and checks its handler before any model call (``ToolSet.check_handler``, which refuses a handler
that cannot serve an allowed action: ``ActionTools.serves``).

``ActionTools`` (the handler) reuses the toolkit's point controller and never moves the robot itself:
- ``walk(bearing_deg, view_id, pixel, cap_m)``: one leg (``PointController.run_leg``, a ``LegSpec``): a bearing target
  from the current heading, or a pixel of a view of the LAST look (a ``visible_point`` target, grounded in that
  capture; refused ``unknown_view`` when the view is not in it or the robot has moved since, refused ``bad_target``
  when the controller cannot make the leg). The controller checks every step's corridor (the blocked check) and caps
  the leg at its ``WalkLimits.max_leg_cap_m``; the result says how far it walked and how the leg ended, with the
  controller's note of a blocked leg;
- ``go_to(view_id, pixel, cap_m)``: an approach of a pixel of a view of the LAST look (round 3 T5; ``PointController.investigate``
  of kind approach), refused before any motion without a look since the robot last moved, for a view not in it, and when the
  depth at the pixel has no return (``PointController.target``, read first); it stops the controller's stop distance short of
  the measured range, at most ``cap_m``;
- ``turn(degrees)``: a turn in place (``PointController.investigate`` with a look of that bearing, clockwise
  positive, the controller's convention); the result gives the degrees turned by odometry;
- ``look()``: a capture now (``PointController.capture``), its views (the cameras the role is given, ``cameras``)
  stored under ``<trip_dir>/looks/L<n>/`` (``memory.store_views``) and returned as pictures with their view ids and
  directions; the robot does not move. A look whose pictures are refused for the session's image bound
  (``ToolSpec.serve`` calls ``withheld``) never reached the model and grounds no pixel walk;
- ``declare_arrival(evidence, node)``: the claim (its value); ``ToolCalls`` ends the trip with it;
- ``note(text)``: kept in ``notes`` (the tool_call row records its text); the result is the count kept.
Every executor call goes through ``loop.execute`` with the trip's event log and run ledger: the simulator's end of the
episode ends the trip ``episode_ended``, a benchmark cap the ledger refuses writes its ``limit`` row and ends it with
the budget termination, any other executor exception ends it ``execution_error``, as in every harness. A controller
outcome ``error`` (an invalid target) is the model's to correct: a typed refusal, not a failed action.

``ToolCalls`` (the server) serves one request of any allowed tool, outside a turn's tool round:
1. a ``tool_call`` row (the tool, its own arguments, the round, and its ``effect``) at the trip's stop;
2. the harness's call-order rules (``rules.CallOrder``, optional): a tool the rule set declares as an action is
   checked first (``Call(name, at, view_at)``: ``at`` counts the tool calls served so far, ``view_at`` is the count at
   the last served ``views_from`` tool, ``look`` by default, so ``FreshViews`` measures in tool calls, and a rule set
   whose ``FreshViews`` names another unit than ``TOOL_CALLS_UNIT`` is refused when ToolCalls is built); a refusal is a
   ``gate`` result whose text is the tool's refusal words and the rules' words, which the model reads, and whose
   problems are ``<rule>: <code>`` (the verdict's record goes under the row's ``x``); nothing is served or recorded;
3. the tool through its one definition (``ToolSpec.serve``; ``room``: the session's picture room);
4. a served call (status ok) is recorded on the rules (a name the rule set declares, as an action or an event; its
   outcome the result's ``outcome`` value, else its status);
5. a ``tool_result`` row (cause: its tool_call row; ``x``: the picture bytes, who called (``by``: ``model``, the
   default, or ``harness`` for a call the harness makes itself, the ``by`` given when ToolCalls is built), the
   result's ``value`` when it has one, the verdict);
6. an end-trip tool served ok ends the trip: ``TripEnd(arrival_termination, declared=True, ...)`` with its stop, its
   ``node`` and ``evidence`` (``loop.write_result`` then writes the one ``arrival_declared`` event).
A trip end raised while a tool runs (the simulator's end of the episode, a cap, an executor failure) gets its
tool_result row first (status failed, code ``budget`` for a run-ledger refusal, else ``trip_ended``), then goes on.

Decisions (2026-10-22, recorded here): action results carry text only, no pictures (the model sees by ``look``, so the
picture budget is explicit and no motion sends a picture the model did not ask for); a controller ``error`` outcome is
a refusal and not a failed action (``MAX_CONSECUTIVE_FAILED_ACTIONS`` stays the harness's own rule for its executor
failures); the default termination of a declared arrival is ``declared_arrival``; an action spends no tool round.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mapnav_toolkit.runtime import BudgetExceeded
from .loop import TripEnd, error_of, execute
from .memory import store_views, view_direction
from .tools import (BAD_TARGET, BUDGET, END_TRIP, FAILED, GATE, GO_TO_NO_DEPTH, GO_TO_NO_LOOK, MODEL, NO_DOOR,
                    OPEN_DOOR_REFUSAL, REFUSED, TRIP_ENDED, UNKNOWN_VIEW, Answer, go_to_view_refusal,
                    HARNESS, ToolRefusal, ToolRequest, ToolResult, ToolSet, model_tool_problems, result_data)

DECLARED_ARRIVAL = "declared_arrival"     # the default termination of a trip a declare_arrival call ends
TOOL_CALLS_UNIT = "tool_calls"           # the unit of ToolCalls' clock: a FreshViews rule it checks must name it
LOOKS_DIR = "looks"                      # <trip_dir>/looks/L<n>/: the views of the n-th look
# What each action tool needs of the executor (``ActionTools.serves``): the point controller's methods (a tool that needs several
# names them all).
EXECUTOR_METHODS = {"walk": "run_leg", "turn": "investigate", "look": "capture", "open_door": "open_door",
                    "go_to": ("target", "investigate")}


class ActionTools:
    """The action tools' handler over the shared point controller (``executor``: ``capture``, ``run_leg``,
    ``investigate``, ``last_observation``). ``trip_dir``: where looks are stored; ``events``, ``ledger``, ``stop_id``:
    the trip's event log, run ledger and stop (a value or a callable), given to ``loop.execute``;
    ``budget_termination`` and ``describe`` as ``loop.execute`` takes them; ``cameras``: the cameras the role is given
    (None: every camera of the rig)."""

    def __init__(self, executor: Any, *, trip_dir: str | Path, events: Any = None, ledger: Any = None,
                 stop_id: int | None | Callable[[], int | None] = None,
                 budget_termination: str = "execution_budget",
                 describe: Callable[[BaseException], dict] = error_of, cameras: Sequence[str] | None = None):
        self.executor, self.dir = executor, Path(trip_dir)
        self.events, self.ledger, self.stop_id = events, ledger, stop_id
        self.budget_termination, self.describe = budget_termination, describe
        self.cameras = None if cameras is None else tuple(cameras)
        self.looks = 0
        self.seen: Any = None            # the last look's Observation (a pixel target's capture)
        self.seen_views: dict = {}       # its stored views by view id (memory.View)
        self.moved_since_look = True     # no look yet: no pixel target
        self.walked_m = 0.0
        self.notes: list[str] = []

    def serves(self, name: str) -> bool:
        """Whether the executor can serve the tool (``ToolSet.check_handler`` asks it before any model call)."""
        methods = EXECUTOR_METHODS.get(name)
        methods = () if methods is None else (methods,) if isinstance(methods, str) else methods
        return all(callable(getattr(self.executor, method, None)) for method in methods)

    def _execute(self, call: Callable, *args) -> Any:
        return execute(call, *args, budget_termination=self.budget_termination, describe=self.describe,
                       events=self.events, ledger=self.ledger, stop_id=self.stop_id)

    def _current(self) -> Any:
        """The capture the robot stands at: the controller's last one, else a new capture."""
        observation = getattr(self.executor, "last_observation", None)
        return observation if observation is not None else self._execute(self.executor.capture)

    def walk(self, bearing_deg: float | None, view_id: str | None, pixel: tuple[float, float] | None,
             cap_m: float) -> Answer:
        from mapnav_toolkit.controller import LegSpec
        if view_id is not None:
            if self.seen is None or self.moved_since_look:
                raise ToolRefusal(UNKNOWN_VIEW, "a pixel target needs a look since the robot last moved; look first")
            if view_id not in self.seen_views:
                raise ToolRefusal(UNKNOWN_VIEW, f"{view_id!r} is not a view of the last look "
                                                f"({', '.join(self.seen_views)})")
            observation, kind = self.seen, "visible_point"
        else:
            observation, kind = self._current(), "bearing"
        leg = LegSpec(toward_node="", target_kind=kind, view_id=view_id, pixel=pixel, bearing_deg=bearing_deg,
                      cap_m=cap_m, expected_end_view="", runner_up_cue=None, route_text="")
        outcome = self._execute(self.executor.run_leg, leg, observation)
        if outcome.ending == "error":
            raise ToolRefusal(BAD_TARGET, str((outcome.details or {}).get("error") or "the leg cannot be made"))
        self.moved_since_look = True
        self.walked_m += float(outcome.walked_m)
        text = f"walked {outcome.walked_m:.1f} m of at most {cap_m:g} m; the leg ended {outcome.ending}"
        if outcome.blocked_note:
            text += f": {outcome.blocked_note}"
        return Answer(text, value={"outcome": outcome.ending, "walked_m": round(float(outcome.walked_m), 3),
                                   "observation_id": outcome.observation_id, "blocked_note": outcome.blocked_note})

    def go_to(self, view_id: str, pixel: tuple[float, float], cap_m: float) -> Answer:
        """An approach of a pixel of a view of the LAST look (round 3 T5): the point controller's (``PointController.investigate``,
        kind approach, its cap ``cap_m`` and the controller's own stop distance), grounded in that capture. Its rules, checked in
        this order before any motion: a look since the robot last moved or turned whose capture the controller still stands at
        (else ``UNKNOWN_VIEW``, ``GO_TO_NO_LOOK``: the depth it keeps is the latest capture's alone); the view one of that look's
        (``UNKNOWN_VIEW``, ``GO_TO_VIEW``); the pixel's range measured by depth (``PointController.target``, no motion: a range from
        level ground or none is refused, ``BAD_TARGET``, ``GO_TO_NO_DEPTH``; so the approach never walks its whole cap for want of a
        range). The answer's value: the outcome, the range measured and its source, the bearing, the stop distance and the cap used,
        the metres walked, how far the target point is from where the robot stopped (``left_m``: the controller's, by odometry:
        the point fixed in the odometry frame at the start), the go-arounds it made (``go_arounds``: after each, the approach aims at
        the point again, round 3 T7), the degrees turned by odometry (clockwise, from the look's heading to
        the heading it ends at), the observation ids and a blocked approach's note."""
        import math
        from mapnav_toolkit.controller import Investigation
        from mapnav_toolkit.runtime import wrap_deg
        current = getattr(self.executor, "last_observation", None)
        if self.seen is None or self.moved_since_look or current is None or current.id != self.seen.id:
            raise ToolRefusal(UNKNOWN_VIEW, GO_TO_NO_LOOK)
        if view_id not in self.seen_views:
            raise ToolRefusal(UNKNOWN_VIEW, go_to_view_refusal([view_direction(v) for v in self.seen_views.values()]))
        try:
            target = self.executor.target(view_id, tuple(pixel), self.seen)
        except (ValueError, TypeError) as exc:
            raise ToolRefusal(BAD_TARGET, str(exc)) from None
        if target.range_source != "depth" or target.range_m is None:
            raise ToolRefusal(BAD_TARGET, GO_TO_NO_DEPTH)
        approach = Investigation(kind="approach", view_id=view_id, pixel=tuple(pixel), stop_distance_m=None, bearing_deg=None,
                                 predictions={}, changes_choice="", cap_m=float(cap_m))
        start = self.seen
        outcome = self._execute(self.executor.investigate, approach, start)
        if outcome.ending == "error":
            raise ToolRefusal(BAD_TARGET, str((outcome.details or {}).get("error") or "the approach cannot be made"))
        aimed = (outcome.details or {}).get("target") or {}
        if aimed.get("range_source") != "depth":        # the controller aimed at what the check read, or the rule is broken
            raise RuntimeError(f"the approach aimed at a range from {aimed.get('range_source')!r}, not the depth checked")
        self.moved_since_look = True
        self.walked_m += float(outcome.walked_m)
        final = getattr(self.executor, "last_observation", None) or start
        turned = wrap_deg(math.degrees(start.odom.yaw_rad - final.odom.yaw_rad))
        details = outcome.details or {}
        text = (f"measured {target.range_m:.1f} m; walked {outcome.walked_m:.1f} m of at most "
                f"{details.get('approach_cap_m', cap_m):g} m; the approach ended {outcome.ending}")
        if outcome.blocked_note:
            text += f": {outcome.blocked_note}"
        return Answer(text, value={"outcome": outcome.ending, "measured_m": target.range_m, "range_source": target.range_source,
                                   "bearing_deg": target.bearing_deg, "stop_distance_m": details.get("stop_distance_m"),
                                   "cap_m": details.get("approach_cap_m"), "approach_m": details.get("approach_distance_m"),
                                   "walked_m": round(float(outcome.walked_m), 3), "left_m": details.get("left_m"), "turned_deg": turned,
                                   "go_arounds": int(details.get("go_arounds", 0)),
                                   "from_observation_id": start.id, "observation_id": outcome.observation_id,
                                   "blocked_note": outcome.blocked_note})

    def turn(self, degrees: float) -> Answer:
        from mapnav_toolkit.controller import Investigation
        look = Investigation(kind="look", view_id=None, pixel=None, stop_distance_m=None, bearing_deg=degrees,
                             predictions={}, changes_choice="")
        outcome = self._execute(self.executor.investigate, look, self._current())
        if outcome.ending == "error":
            raise ToolRefusal(BAD_TARGET, str((outcome.details or {}).get("error") or "the turn cannot be made"))
        self.moved_since_look = True
        turned = (outcome.details or {}).get("turned_deg")
        text = (f"turned {turned:.0f} degrees clockwise (asked {degrees:g})" if turned is not None
                else f"turned (asked {degrees:g} degrees clockwise)")
        return Answer(text, value={"outcome": outcome.ending, "turned_deg": turned,
                                   "observation_id": outcome.observation_id})

    def look(self) -> Answer:
        observation = self._execute(self.executor.capture)
        self.looks += 1
        views = store_views(observation, self.dir / LOOKS_DIR / f"L{self.looks}", self.cameras)
        self.seen, self.moved_since_look = observation, False
        self.seen_views = {v.view_id: v for v in views}
        lines = [f"look L{self.looks}: {len(views)} views"]
        lines += [f"#{i} {v.view_id} ({view_direction(v)})" for i, v in enumerate(views, 1)]
        return Answer("\n".join(lines), tuple(v.image_path for v in views),
                      value={"outcome": "captured", "observation_id": observation.id,
                             "views": [asdict(v) for v in views]})

    def withheld(self, name: str) -> None:
        """``ToolSpec.serve`` refused the answer just given (its pictures would pass the session's image bound), so
        the model never saw it: a withheld look grounds no pixel walk, and no earlier look does either (the
        controller's perception is now this capture's, so an earlier capture is stale for a visible-point leg). The
        look's number and its stored files stay (``looks/L<n>`` is not reused)."""
        if name == "look":
            self.seen, self.seen_views, self.moved_since_look = None, {}, True

    def declare_arrival(self, evidence: str, node: str | None) -> Answer:
        return Answer(f"arrival declared: {evidence}", value={"outcome": "declared", "evidence": evidence,
                                                              "node": node})

    def open_door(self) -> Answer:
        """The door action (fw-27 (1)): the executor's ``open_door`` (the body's door policy, through ``loop.execute``);
        refused ``no_door`` with its approved words (``tools.OPEN_DOOR_REFUSAL``, fw-32 (c)) when no closed door is close
        in front of the robot. A door opened changes what the next look sees; the robot does not move."""
        out = self._execute(self.executor.open_door)
        if not out.get("opened"):
            raise ToolRefusal(NO_DOOR, OPEN_DOOR_REFUSAL.removeprefix("open_door: "))
        self.seen, self.seen_views, self.moved_since_look = None, {}, True     # the last look shows the leaf: a pixel
        return Answer("opened", value={"outcome": "opened"})                    # walk needs a look of the open doorway

    def note(self, text: str) -> Answer:
        self.notes.append(text)
        return Answer(f"note kept ({len(self.notes)} kept)", value={"outcome": "kept", "notes": len(self.notes)})


class ToolCalls:
    """Serves tool calls of any effect through a harness's allowlist (``tools``) and handler, outside a turn's tool
    round, with their rows on the trip's event log and the harness's call-order rules (``order``: a
    ``rules.CallOrder``, or None). ``by``: who makes the calls, ``tools.MODEL`` (a model asked for them) or
    ``tools.HARNESS`` (the harness makes them itself); each tool_result row records it under ``x.by``. See the
    module's docstring for the order of what it does."""

    def __init__(self, tools: ToolSet, handler: Any, events: Any, *,
                 stop_id: int | None | Callable[[], int | None] = None, order: Any = None,
                 arrival_termination: str = DECLARED_ARRIVAL, views_from: Sequence[str] = ("look",),
                 by: str = MODEL):
        if by not in (MODEL, HARNESS):
            raise ValueError(f"ToolCalls: by is {MODEL!r} or {HARNESS!r}, not {by!r}")
        if by == MODEL and model_tool_problems(tools.names):       # a harness-only tool, or a name whose words are switched off
            raise ValueError("ToolCalls: " + "; ".join(model_tool_problems(tools.names)))
        tools.check_handler(handler, "ToolCalls")
        from .rules import FreshViews
        for gate in getattr(getattr(order, "rules", None), "gates", ()):
            if isinstance(gate, FreshViews) and gate.unit != TOOL_CALLS_UNIT:
                raise ValueError(f"ToolCalls: rule {gate.rule!r} measures max_age in {gate.unit!r}, but ToolCalls' "
                                 f"clock counts served tool calls; name its unit {TOOL_CALLS_UNIT!r}")
        self.tools, self.handler, self.events, self.stop_id, self.order = tools, handler, events, stop_id, order
        self.arrival_termination, self.views_from, self.by = arrival_termination, tuple(views_from), by
        self.served = 0                  # tool calls served (status ok): the rules' clock (FreshViews' unit)
        self.view_at: int | None = None  # the count at the last served views_from tool
        self.results: list[ToolResult] = []

    def _stop(self) -> int | None:
        return self.stop_id() if callable(self.stop_id) else self.stop_id

    def _call(self, name: str, outcome: str | None = None):
        from .rules import Call
        return Call(name, outcome=outcome, at=float(self.served),
                    view_at=None if self.view_at is None else float(self.view_at))

    def call(self, request: ToolRequest, *, round_no: int = 1, max_rounds: int = 1,
             room: int | None = None) -> ToolResult:
        """Serve one request (its tool must be allowed: KeyError otherwise, a harness bug: the harness
        refuses an unknown tool before it calls); returns the typed result, or raises the TripEnd that ends the trip."""
        spec = self.tools.spec(request.tool)
        stop = self._stop()
        args = spec.arguments(request)
        call_seq = self.events.emit("tool_call", stop, tool=spec.name, args=args, round=round_no,
                                    rounds_left=max(max_rounds - round_no, 0), effect=spec.effect)
        verdict = None
        rules = getattr(self.order, "rules", None)
        if rules is not None and spec.name in rules.actions:
            verdict = self.order.check(self._call(spec.name))
            if not verdict.allowed:
                result = ToolResult(spec.name, REFUSED, GATE, f"{spec.refusal_words}{verdict.words}",
                                    problems=tuple(f"{r.rule}: {r.code}" for r in verdict.refusals))
                return self._result(result, stop, call_seq, verdict)
        try:
            result = spec.serve(self.handler, request, room=room)
        except TripEnd as end:
            code = BUDGET if _is_ledger_refusal(end) else TRIP_ENDED
            self._result(ToolResult(spec.name, FAILED, code, "", problems=(end.termination,)), stop, call_seq,
                         verdict)
            raise
        if result.ok:
            if rules is not None and (spec.name in rules.actions or spec.name in rules.events):
                value = result.value if isinstance(result.value, Mapping) else {}
                self.order.record(self._call(spec.name, str(value.get("outcome") or result.status)))
            self.served += 1
            if spec.name in self.views_from:
                self.view_at = self.served
        self._result(result, stop, call_seq, verdict)
        if spec.effect == END_TRIP and result.ok:
            value = result.value if isinstance(result.value, Mapping) else {}
            raise TripEnd(self.arrival_termination, declared=True, stop_id=stop, node=value.get("node"),
                          evidence=value.get("evidence"), tool_call=call_seq)
        return result

    def _result(self, result: ToolResult, stop: int | None, call_seq: int, verdict: Any) -> ToolResult:
        x = {"image_bytes": result.image_bytes, "by": self.by}
        if result.value is not None:
            x["value"] = result.value          # walked_m, turned_deg, a look's views: readable from events.jsonl
        if verdict is not None:
            x["verdict"] = verdict.to_record()
        self.events.emit("tool_result", stop, cause=call_seq, x=x, **result_data(result))
        self.results.append(result)
        return result

    def used(self) -> tuple[dict, ...]:
        """The call record's entries of every result served so far (``ToolSet.used``)."""
        return self.tools.used(*self.results)


def _is_ledger_refusal(end: TripEnd) -> bool:
    error = end.details.get("error") if isinstance(end.details, Mapping) else None
    return isinstance(error, Mapping) and error.get("type") == BudgetExceeded.__name__    # as loop.ledger_cap reads it


__all__ = ["ActionTools", "DECLARED_ARRIVAL", "EXECUTOR_METHODS", "LOOKS_DIR", "TOOL_CALLS_UNIT", "ToolCalls"]
