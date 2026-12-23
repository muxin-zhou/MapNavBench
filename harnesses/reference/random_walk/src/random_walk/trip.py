"""The random-walk trip: the published convention for random agents in embodied navigation (Habitat's random agent:
each step one action drawn uniformly from forward, turn left, turn right and stop), under the shared point
controller's own steps. Method side: it reads no truth and no input but the run's seed, and calls no model.

- ``forward``: one controller step straight ahead (a leg of bearing 0 capped at ``WalkLimits.step_m``, the
  controller's own step); the controller checks the step's corridor, and an obstructed step is not taken
  (``RuleBlockedCheck("stop")``: a forward action into an obstacle does not move the agent, a navigation simulator's
  collision);
- ``turn_left`` / ``turn_right``: a turn in place by the controller's own turn, its go-around angle
  (``ControllerParams.go_around_turn_deg``), to the left (negative bearing, the controller's clockwise-positive
  convention) or the right;
- ``stop``: the trip declares arrival and ends (``stopped``, through the agent core's ``TripEnd``).

The actions come from ``random.Random(seed)`` and only from its ``random()`` (``ACTIONS[int(rng.random() * 4)]``):
the sequence Python guarantees to reproduce for a seed across versions, so a seed gives the same actions everywhere,
and on the stand-in simulator the same trip. ``max_actions`` actions (Habitat's episode step limit) end the trip
``action_budget``; the wall budget ``wall_budget``; ``MAX_CONSECUTIVE_FAILED_ACTIONS`` actions ending in an error
``execution_error`` (as in every harness). Executor calls go through ``mapnav_agent.loop.execute`` (the simulator's
end of the episode ends the trip ``episode_ended``).

Records: ``events.jsonl`` (``trip_start`` with the seed, ``action_start`` and ``action_end`` around every action,
``trip_end``), ``result.json`` (the actions drawn, in order). No model is called: the result's usage is empty.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import time
from typing import Any, Callable, Mapping

from mapnav_agent.events import EventLog, ended_by_limit, error_row, trip_end_error, trip_start_data
from mapnav_agent.loop import MAX_CONSECUTIVE_FAILED_ACTIONS, TRIP_ENDINGS, TripEnd, execute, trip_ending, write_result
from mapnav_toolkit.controller import ControllerParams, Investigation, LegSpec, WalkLimits
from mapnav_toolkit.runtime import BudgetLimits

ACTIONS = ("forward", "turn_left", "turn_right", "stop")     # Habitat's random agent's actions, drawn uniformly
STOPPED = "stopped"
# What result.json reports of model usage: no call (the runner's record reads it: cost.calls 0, cost 0 USD).
NO_MODEL_USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "elapsed_s": 0.0}


@dataclass(frozen=True)
class RandomWalkBudgets:
    """The trip's budgets (all reported). ``max_actions``: Habitat's episode step limit (habitat-lab's task
    configurations, ``environment.max_episode_steps: 500``); a uniform stop ends a walk after four actions on average,
    so it is seldom reached."""
    max_actions: int = 500


def actions(seed: int):
    """The endless action sequence of a seed: ``ACTIONS[int(random.Random(seed).random() * len(ACTIONS))]``, each
    draw one call of ``random()``."""
    rng = random.Random(seed)
    while True:
        yield ACTIONS[int(rng.random() * len(ACTIONS))]


class RandomWalkTrip:
    """One trip. ``executor`` is the shared point controller (``capture``, ``run_leg``, ``investigate``,
    ``last_observation``, ``close``) with the model-free stop rule as its blocked check."""

    def __init__(self, *, seed: int, executor: Any, trip_dir: str | Path,
                 budgets: RandomWalkBudgets = RandomWalkBudgets(), limits: WalkLimits = WalkLimits(),
                 params: ControllerParams = ControllerParams(), run_info: Mapping | None = None,
                 clock: Callable[[], float] = time.monotonic, max_wall_s: float = BudgetLimits.max_wall_s,
                 ledger: Any = None, map_reading: Mapping | None = None):
        # map_reading: its map-reading stage's record (P24, fw-24), named in result.json (None: a hand-made trip names
        # none)
        self.map_reading = None if map_reading is None else dict(map_reading)
        self.max_wall_s = float(max_wall_s)     # the run's wall cap (its ledger's max_wall_s: --caps, else the default)
        self.ledger = ledger    # the run ledger (the command's; None offline): a cap it refuses writes a limit row
        self.seed, self.executor, self.budgets, self.limits, self.params = int(seed), executor, budgets, limits, params
        self.dir = Path(trip_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_info, self.clock = dict(run_info or {}), clock
        self.events = EventLog(self.dir / "events.jsonl", clock, harness="random_walk")    # mapnav.events/1
        self.started = clock()
        self.drawn: list = []
        self.walked_m = 0.0

    def _forward(self) -> LegSpec:
        return LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0,
                       cap_m=self.limits.step_m, expected_end_view="", runner_up_cue=None, route_text="random walk")

    def _turn(self, sign: int) -> Investigation:
        return Investigation(kind="look", view_id=None, pixel=None, stop_distance_m=None,
                             bearing_deg=sign * self.params.go_around_turn_deg, predictions={},
                             changes_choice="none: a random walk")

    def _execute(self, call: Callable, *args) -> Any:
        """An executor call (``mapnav_agent.loop.execute``); a benchmark cap the run ledger refuses it for writes its
        ``limit`` row (at no stop, like this bound's own budgets) before the trip ends."""
        return execute(call, *args, events=self.events, ledger=self.ledger)

    def run(self) -> dict:
        termination, details, declared = None, {}, False
        self.events.emit("trip_start", None, **trip_start_data(
            harness="random_walk", setting=self.run_info.get("setting", "U"), roles={}, tools={},
            prompt_dir=Path(__file__).parent, config_sha256=self.run_info.get("config_sha256")),
            x={"seed": self.seed, "max_wall_s": self.max_wall_s, "actions": list(ACTIONS), "step_m": self.limits.step_m,
               "turn_deg": self.params.go_around_turn_deg, "budgets": asdict(self.budgets), "run_info": self.run_info})
        try:
            observation = self._execute(self.executor.capture)
            failed = 0
            for action in actions(self.seed):
                if len(self.drawn) >= self.budgets.max_actions:
                    raise ended_by_limit(self.events, None, name="action_budget", value=len(self.drawn),
                                         limit=self.budgets.max_actions, actions=len(self.drawn))
                wall_s = self.clock() - self.started
                if wall_s > self.max_wall_s:
                    raise ended_by_limit(self.events, None, name="wall_budget", value=round(wall_s, 3),
                                         limit=self.max_wall_s, wall_s=round(wall_s, 1))
                index = len(self.drawn)
                self.drawn.append(action)
                started = self.events.emit("action", index, phase="start", action=action, target=None,
                                           budget_left={"actions": self.budgets.max_actions - index})
                if action == "stop":            # the stop is an action too: it declares arrival, nothing moves
                    self.events.emit("action", index, phase="end", cause=started, action=action, ok=True,
                                     outcome="done", walked_m=0.0, turned_deg=None, observation_id=None,
                                     blocked_note=None, error=None)
                    raise TripEnd(STOPPED, declared=True, actions=len(self.drawn))
                if action == "forward":
                    outcome = self._execute(self.executor.run_leg, self._forward(), observation)
                else:
                    outcome = self._execute(self.executor.investigate, self._turn(-1 if action == "turn_left" else 1),
                                      observation)
                self.walked_m += float(outcome.walked_m)
                self.events.emit("action", index, phase="end", cause=started, action=action,
                                 ok=outcome.ending != "error", outcome=outcome.ending, walked_m=outcome.walked_m,
                                 turned_deg=None, observation_id=outcome.observation_id,
                                 blocked_note=outcome.blocked_note,
                                 error=error_row(outcome.details.get("error"), "ExecutionError")
                                 if outcome.ending == "error" else None, x={"outcome": outcome})
                failed = failed + 1 if outcome.ending == "error" else 0
                if failed >= MAX_CONSECUTIVE_FAILED_ACTIONS:
                    raise TripEnd("execution_error", error=outcome.details, actions=len(self.drawn))
                last = getattr(self.executor, "last_observation", None)
                observation = last if last is not None and getattr(last, "id", None) == outcome.observation_id \
                    else self._execute(self.executor.capture)
        except TRIP_ENDINGS as exc:   # the trip's end, an interruption or a bug (traceback)
            termination, details, declared = trip_ending(exc)
        finally:
            try:
                self.executor.close()
            except Exception as exc:  # noqa: BLE001 - recorded; the result is still written
                details.setdefault("close_errors", []).append({"type": type(exc).__name__, "message": str(exc)})
        result = {"declared_arrival": declared, "termination": termination, "seed": self.seed,
                  "actions": list(self.drawn), "action_counts": dict(Counter(self.drawn)),
                  "walked_m": round(self.walked_m, 3), "usage": NO_MODEL_USAGE,
                  "wall_s": round(self.clock() - self.started, 1), "budgets": asdict(self.budgets),
                  "max_wall_s": self.max_wall_s, "details": details,
                  **({"map_reading": self.map_reading} if self.map_reading is not None else {})}
        write_result(self.dir, result, emit=self.events.emit)     # with the arrival event of a declared arrival
        self.events.emit("trip_end", None, termination=termination, declared_arrival=declared,
                         wall_s=result["wall_s"], usage_by_role={}, error=trip_end_error(termination, details))
        self.events.close()
        return result
