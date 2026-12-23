"""The ideal reader's trip: the reader's rules (``reader.py``) fed by the told pose of the labelled oracle channel
(setting oracle-pose, channel ``pose``) and walked by the shared point controller one leg at a time.

Method side. Of each ``pose`` read it takes only what a model is told (``fx``, ``fy``, ``heading_map_deg``, as their
words give them: ``mapnav_agent.prompt_text.start_pose_words``); the other keys the relay adds (the goal distance, the
nearest node, how the pose was carried) are never read, and the trip's events record only the words. The loop:

1. read the pose, word it, and ask the reader (``Reader.next``) with how far the last leg went;
2. the reader's arrival ends the trip ``arrived`` (a declared arrival, through the agent core's ``TripEnd``: nothing
   moves after the read); its giving up ends it ``no_way_in_reading``, its stop (R10: it gets no nearer)
   ``no_progress``, and neither declares anything;
3. else walk one leg: the reader's turn as the leg's bearing (clockwise from the heading) and its walk as the leg's
   cap; an obstructed step is answered by the controller's model-free go-around rule
   (``RuleBlockedCheck("feel_around")``), as oracle_route's are.

A request whose goal the reading does not hold (``reader.goal_nodes``: neither a place nor a node of a name in the
request) ends the trip ``goal_not_in_reading`` before any leg. ``MAX_CONSECUTIVE_FAILED_ACTIONS`` legs ending in an
error end it ``execution_error``; the step and wall budgets ``step_budget`` and ``wall_budget``; a run cap the
ledger refuses ``execution_budget``; the simulator's end ``episode_ended``.

Records: ``events.jsonl`` (``trip_start``, ``ideal_reader.goal``, ``ideal_reader.told_pose`` with the reader's answer
before every leg and, as ``plan``, the reader's note of it: the way left in map pixels, the legs since that was last
shorter, whether the plan is the kept one; ``action`` pairs around every leg, ``trip_end``) and ``result.json``. No
model is called.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Callable, Mapping

from mapnav_agent.events import EventLog, ended_by_limit, error_row, trip_end_error, trip_start_data
from mapnav_agent.loop import MAX_CONSECUTIVE_FAILED_ACTIONS, TRIP_ENDINGS, TripEnd, execute, trip_ending, write_result
from mapnav_agent.prompt_text import start_pose_words
from mapnav_toolkit.controller import LegSpec, WalkLimits
from mapnav_toolkit.runtime import BudgetLimits

from .reader import Reader, ReadingGraph, goal_nodes, lengths_for

ARRIVED = "arrived"
NO_PROGRESS = "no_progress"                      # the reader's stop (R10): the trip ends and declares nothing
POSE_KEYS = ("fx", "fy", "heading_map_deg")      # what a model is told of the pose; nothing else is read
NO_MODEL_USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "elapsed_s": 0.0}


@dataclass(frozen=True)
class IdealReaderBudgets:
    """The trip's budgets (all reported). ``max_steps``: legs walked (the reader's R9)."""
    max_steps: int = 600


class IdealReaderTrip:
    """One trip. ``oracle.read("pose")`` is the run's oracle channel (``OracleClient`` on the relay); ``executor`` the
    shared point controller; ``reading`` the run's map reading (the parse's topology, a dict); ``map_size_px`` the map
    image's (width, height); ``request`` the navigation request; ``success_radius_m`` the radius it is scored at."""

    def __init__(self, *, oracle: Any, executor: Any, reading: Mapping[str, Any], map_size_px: tuple[int, int],
                 request: str, success_radius_m: float, trip_dir: str | Path,
                 budgets: IdealReaderBudgets = IdealReaderBudgets(), limits: WalkLimits = WalkLimits(),
                 run_info: Mapping | None = None, clock: Callable[[], float] = time.monotonic,
                 max_wall_s: float = BudgetLimits.max_wall_s, ledger: Any = None):
        self.oracle, self.executor, self.budgets, self.limits = oracle, executor, budgets, limits
        self.reading, self.request, self.radius = reading, str(request), float(success_radius_m)
        self.size = (int(map_size_px[0]), int(map_size_px[1]))
        self.max_wall_s, self.ledger = float(max_wall_s), ledger
        self.dir = Path(trip_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_info, self.clock = dict(run_info or {}), clock
        self.events = EventLog(self.dir / "events.jsonl", clock, harness="ideal_reader")
        self.started = clock()
        self.steps = self.reads = 0
        self.walked_m = 0.0

    def _pose_words(self) -> dict:
        self.reads += 1
        pose = self.oracle.read("pose")
        if not isinstance(pose, Mapping) or any(not isinstance(pose.get(k), (int, float)) for k in POSE_KEYS):
            raise ValueError(f"the oracle pose lacks {list(POSE_KEYS)}")
        return start_pose_words({k: pose[k] for k in POSE_KEYS})

    def _check_budgets(self) -> None:
        if self.steps >= self.budgets.max_steps:
            raise ended_by_limit(self.events, None, name="step_budget", value=self.steps, limit=self.budgets.max_steps,
                                 steps=self.steps)
        wall_s = self.clock() - self.started
        if wall_s > self.max_wall_s:
            raise ended_by_limit(self.events, None, name="wall_budget", value=round(wall_s, 3), limit=self.max_wall_s,
                                 wall_s=round(wall_s, 1))

    def run(self) -> dict:
        termination, details, declared = None, {}, False
        lengths = lengths_for(self.radius)
        self.events.emit("trip_start", None, **trip_start_data(
            harness="ideal_reader", setting="oracle-pose", roles={}, tools={}, prompt_dir=Path(__file__).parent,
            config_sha256=self.run_info.get("config_sha256")),
            x={"budgets": asdict(self.budgets), "max_wall_s": self.max_wall_s, "lengths": asdict(lengths),
               "success_radius_m": self.radius, "run_info": self.run_info})
        goals, how = goal_nodes(self.reading, self.request)
        graph = ReadingGraph(self.reading, self.size)
        reader = Reader(graph, goals, lengths, self.radius)
        try:
            self.events.emit("ideal_reader.goal", None, found=how, goal_nodes=list(goals),
                             reading_nodes=len(graph.pos), reading_edges=len(graph.edges))
            if not goals:
                raise TripEnd("goal_not_in_reading", steps=self.steps)
            observation = execute(self.executor.capture, events=self.events, ledger=self.ledger)
            failed, walked = 0, None
            while True:
                self._check_budgets()
                words = self._pose_words()
                act = reader.next(float(words["fx"]), float(words["fy"]), float(words["h"]), walked)
                self.events.emit("ideal_reader.told_pose", self.steps, words=words, answer=act,
                                 plan=dict(reader.note))
                if "arrive" in act:
                    raise TripEnd(ARRIVED, declared=True, why=act["arrive"], steps=self.steps)
                if "give_up" in act:
                    raise TripEnd("no_way_in_reading", why=act["give_up"], steps=self.steps)
                if "stop" in act:
                    raise TripEnd(NO_PROGRESS, why=act["stop"], steps=self.steps)
                cap_m = min(float(act["walk"]), self.limits.max_leg_cap_m)      # R6's walk, steps and all
                leg = LegSpec(toward_node="the reading's goal", target_kind="bearing", view_id=None, pixel=None,
                              bearing_deg=float(act["turn"]), cap_m=cap_m, expected_end_view="", runner_up_cue=None,
                              route_text="the reading's plan")
                started = self.events.emit("action", self.steps, phase="start", action="leg", target=None,
                                           budget_left={"steps": self.budgets.max_steps - self.steps},
                                           x={"leg": leg})
                outcome = execute(self.executor.run_leg, leg, observation, events=self.events, ledger=self.ledger)
                self.steps += 1
                walked = float(outcome.walked_m)
                self.walked_m += walked
                self.events.emit("action", self.steps - 1, phase="end", cause=started, action="leg",
                                 ok=outcome.ending != "error", outcome=outcome.ending, walked_m=outcome.walked_m,
                                 turned_deg=None, observation_id=outcome.observation_id,
                                 blocked_note=outcome.blocked_note,
                                 error=error_row(outcome.details.get("error"), "ExecutionError")
                                 if outcome.ending == "error" else None, x={"outcome": outcome})
                failed = failed + 1 if outcome.ending == "error" else 0
                if failed >= MAX_CONSECUTIVE_FAILED_ACTIONS:
                    raise TripEnd("execution_error", error=outcome.details, steps=self.steps)
                last = getattr(self.executor, "last_observation", None)
                observation = last if last is not None and getattr(last, "id", None) == outcome.observation_id \
                    else execute(self.executor.capture, events=self.events, ledger=self.ledger)
        except TRIP_ENDINGS as exc:   # the trip's end, an interruption or a bug (traceback)
            termination, details, declared = trip_ending(exc)
        finally:
            try:
                self.executor.close()
            except Exception as exc:  # noqa: BLE001 - recorded; the result is still written
                details.setdefault("close_errors", []).append({"type": type(exc).__name__, "message": str(exc)})
            close = getattr(self.oracle, "close", None)
            if callable(close):
                close()
        result = {"declared_arrival": declared, "termination": termination, "steps": self.steps,
                  "walked_m": round(self.walked_m, 3), "oracle_reads": self.reads, "goal_found": how,
                  "goal_nodes": len(goals), "scale_px_per_m": reader.scale(), "usage": NO_MODEL_USAGE,
                  "wall_s": round(self.clock() - self.started, 1), "budgets": asdict(self.budgets),
                  "max_wall_s": self.max_wall_s, "details": details,
                  **({"map_reading": self.run_info["map_reading"]} if "map_reading" in self.run_info else {})}
        write_result(self.dir, result, emit=self.events.emit)
        self.events.emit("trip_end", None, termination=termination, declared_arrival=declared,
                         wall_s=result["wall_s"], usage_by_role={}, error=trip_end_error(termination, details))
        self.events.close()
        return result
