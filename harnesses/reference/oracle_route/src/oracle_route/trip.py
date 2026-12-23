"""The oracle-route trip: the true route and the true pose, read only through the labelled oracle channel, walked by
the shared point controller (``mapnav_toolkit.controller.PointController``) one step at a time.

Method side. Its only truth is what the run's oracle channels give (setting ``oracle-route``, channels ``pose`` and
``map``; the evaluation side's relay labels and logs every read, ``mapnav_eval.sim.client.OracleClient``):

- ``map``, read once: the route, its points on the map (``fx``, ``fy``: fractions of the map image's width and
  height) with their distance along the route in metres (``along_m``), and the scorer's success radius
  (``success_radius_m``);
- ``pose``, read before every step: the true pose on the map (``fx``, ``fy``, ``heading_map_deg`` clockwise from the
  map image's up), the true position's distance to the goal (``goal_distance_m``) and the scorer's own headline
  arrival verdict (``goal_arrived`` bool, plus optional ``goal_side``).

The loop, from the start (route point 0 is the start):

1. read the pose (refusing any pose that lacks boolean ``goal_arrived``); if ``goal_arrived`` is True, declare arrival
   (the trip ends ``arrived``, through the agent core's ``TripEnd``; nothing moves after the read, so the scorer sees
   that position); never declare on distance alone;
2. skip every intermediate route point within the controller's smallest step (``ControllerParams.min_step_m``: the
   controller walks no shorter distance). At the last route point, while ``goal_arrived`` is False and the robot is
   closer than ``min_step_m`` (but not already on it within ``FINAL_POINT_EPS_M``), take up to ``FINAL_APPROACH_STEPS``
   smallest steps (``min_step_m``) toward that last point, re-reading the pose verdict after each; past the last point
   the trip ends ``route_end_outside_goal`` without an arrival;
3. walk one leg toward the next point: its bearing from the true pose on the map, relative to the true heading; its
   cap the distance to the point in metres (the map distance times the route leg's own metres per map pixel), at most
   one controller step (``WalkLimits.step_m``). The controller turns and walks (on a body with a look-ahead, after
   checking the step's corridor); an obstructed or refused step is answered by the model-free go-around rule
   (``RuleBlockedCheck("feel_around")``), as every other harness's blocked steps are handled by its blocked check.

Doors (fw-27 (1)): where the route crosses closed doors (the ``map`` payload's ``doors``: each crossing point on the
map with its distance along the route and its id), a leg toward a route point past the next door not yet passed walks
toward the door's crossing point instead and stops ``DOOR_STANDOFF_M`` short of it (or opens at once when the trip
starts or a bend leaves it already that close); there the trip (``_pass_door``):

1. turns to face the crossing point (a ``turn`` action pair: the body's door policy opens only a door in front of the
   robot) when it lies more than ``DOOR_FACING_TOLERANCE_DEG`` off the heading;
2. calls ``open_door`` (the executor's: the body's door policy, through ``mapnav_agent.loop.execute``), recorded as an
   ``action`` pair (``action`` "open_door");
3. checks the door that opened is the route's: the next oracle pose names the doors opened so far (``doors_opened``,
   in a world with doors); when another door opened (a side door nearer in front), it calls again, at most
   ``DOOR_CALLS`` times in all;
4. after a refusal, closes in to ``DOOR_CLOSE_IN_M`` of the crossing point, faces it again and calls once more.

It then goes on along the route whatever the answer (a door still closed blocks the next leg, which the blocked rule
answers). It never walks to a door the route does not cross.

A leg the controller ends ``blocked`` is tried again from the new pose; ``max_blocked_legs`` in a row end the trip
``blocked``. ``MAX_CONSECUTIVE_FAILED_ACTIONS`` legs ending in an error end it ``execution_error`` (as in every
harness); the steps and wall budgets end it ``step_budget`` and ``wall_budget``. Executor calls go through
``mapnav_agent.loop.execute`` (the simulator's end of the episode ends the trip ``episode_ended``).

Records: ``events.jsonl`` (``trip_start``, ``route``, ``oracle_pose`` before every step, ``action_start`` and
``action_end`` around every leg, ``trip_end``), ``result.json``. No model is called: the result's usage is empty.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping

from mapnav_agent.events import EventLog, ended_by_limit, error_row, trip_end_error, trip_start_data
from mapnav_agent.loop import MAX_CONSECUTIVE_FAILED_ACTIONS, TRIP_ENDINGS, TripEnd, execute, trip_ending, write_result
from mapnav_toolkit.controller import ControllerParams, LegSpec, WalkLimits
from mapnav_toolkit.runtime import BudgetLimits, wrap_deg

ARRIVED = "arrived"
ROUTE_KEYS = ("fx", "fy", "along_m")
DOOR_STANDOFF_M = 0.5    # the leg toward a door stops this short of its crossing point, then opens it (pending review:
                         # under the door policy's reach, sim.doors: any body's radius + 0.6 m)
DOOR_FACING_TOLERANCE_DEG = 10.0   # the trip turns to face the door's crossing point when it lies further off than this
DOOR_CLOSE_IN_M = 0.4    # after a refusal, the trip closes in to this of the crossing point and calls once more (inside
                         # every body's reach, radius + 0.6 m; past the largest body's radius, so a walk can end there)
DOOR_CALLS = 3           # at most this many open_door calls at one door (another door opening first: called again)
FINAL_APPROACH_STEPS = 3 # max smallest steps toward the route's last point when within min_step_m and not yet arrived
FINAL_POINT_EPS_M = 1e-4 # closer than 0.1 mm to the last point: already on it, bearing is noise
POSE_KEYS = ("fx", "fy", "heading_map_deg", "goal_distance_m")
# What result.json reports of model usage: no call (the runner's record reads it: cost.calls 0, cost 0 USD).
NO_MODEL_USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "elapsed_s": 0.0}


@dataclass(frozen=True)
class OracleRouteBudgets:
    """The trip's budgets (all reported). ``max_steps``: legs walked (600 controller steps of 2 m, 1200 m: past the
    walk cap, ``mapnav_eval.run_config.walk_cap_m``, of every episode shorter than 600 m); ``max_blocked_legs``:
    blocked legs in a row before the trip ends ``blocked`` (the controller already tries its go-arounds inside each
    leg)."""
    max_steps: int = 600
    max_blocked_legs: int = 3


def checked_doors(payload: Any) -> list:
    """The doors the route crosses (``doors``: {fx, fy, along_m}, by distance along the route), [] when it names none;
    ValueError for any other shape."""
    doors = payload.get("doors", []) if isinstance(payload, Mapping) else None
    if not isinstance(doors, list) or any(not isinstance(d, Mapping) or any(
            not isinstance(d.get(k), (int, float)) for k in ROUTE_KEYS) or not isinstance(d.get("id", ""), str)
            for d in doors):
        raise ValueError("the oracle route's doors are points {fx, fy, along_m} with an optional id")
    return sorted(({**{k: float(d[k]) for k in ROUTE_KEYS}, "id": d.get("id")} for d in doors),
                  key=lambda d: d["along_m"])


def checked_route(payload: Any) -> tuple[list, float]:
    """(the route points, the success radius) from the ``map`` channel's payload; ValueError for any other shape."""
    if not isinstance(payload, Mapping) or payload.get("kind") != "route":
        raise ValueError("the oracle map payload is not a route")
    points = payload.get("waypoints")
    radius = payload.get("success_radius_m")
    if (not isinstance(points, list) or len(points) < 2 or not isinstance(radius, (int, float)) or radius <= 0
            or any(not isinstance(p, Mapping) or any(not isinstance(p.get(k), (int, float)) for k in ROUTE_KEYS)
                   for p in points)):
        raise ValueError("the oracle route needs two or more points {fx, fy, along_m} and a positive success radius")
    return [{k: float(p[k]) for k in ROUTE_KEYS} for p in points], float(radius)


class OracleRouteTrip:
    """One trip. ``oracle.read(channel)`` is the run's oracle channel (``OracleClient`` on the relay); ``executor`` the
    shared point controller (``capture``, ``run_leg``, ``last_observation``, ``close``); ``map_size_px`` the map
    image's (width, height), which turns map fractions into isotropic pixels."""

    def __init__(self, *, oracle: Any, executor: Any, map_size_px: tuple[int, int], trip_dir: str | Path,
                 budgets: OracleRouteBudgets = OracleRouteBudgets(), limits: WalkLimits = WalkLimits(),
                 params: ControllerParams = ControllerParams(), run_info: Mapping | None = None,
                 clock: Callable[[], float] = time.monotonic, max_wall_s: float = BudgetLimits.max_wall_s,
                 ledger: Any = None):
        self.max_wall_s = float(max_wall_s)     # the run's wall cap (its ledger's max_wall_s: --caps, else the default)
        self.ledger = ledger    # the run ledger (the command's; None offline): a cap it refuses writes a limit row
        self.oracle, self.executor, self.budgets, self.limits, self.params = oracle, executor, budgets, limits, params
        self.width, self.height = (float(v) for v in map_size_px)
        self.dir = Path(trip_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_info, self.clock = dict(run_info or {}), clock
        self.events = EventLog(self.dir / "events.jsonl", clock, harness="oracle_route")    # mapnav.events/1
        self.started = clock()
        self.steps = self.reads = self.checks = 0
        self.walked_m = 0.0
        self.route: list = []
        self.next_point = 1
        self.doors: list = []           # the doors the route crosses, by distance along it
        self.next_door = 0
        self.doors_opened = 0

    # ----- geometry on the map ---------------------------------------------------------------------------------------
    def _px(self, point: Mapping) -> tuple[float, float]:
        return float(point["fx"]) * self.width, float(point["fy"]) * self.height

    def _metres_per_px(self, k: int) -> float | None:
        """The route leg into point ``k``: its metres per map pixel (None for a leg of no length on the map)."""
        (x0, y0), (x1, y1) = self._px(self.route[k - 1]), self._px(self.route[k])
        length_px = math.hypot(x1 - x0, y1 - y0)
        return None if length_px <= 1e-9 else (self.route[k]["along_m"] - self.route[k - 1]["along_m"]) / length_px

    def _toward(self, pose: Mapping, k: int, point: Mapping | None = None) -> tuple[float, float] | None:
        """(distance in metres, bearing clockwise from the true heading) from the true pose to route point ``k`` (or
        to ``point``, measured at route leg ``k``'s scale)."""
        scale = self._metres_per_px(k)
        if scale is None:
            return None
        (x, y), (tx, ty) = self._px(pose), self._px(point if point is not None else self.route[k])
        bearing_map = math.degrees(math.atan2(tx - x, -(ty - y)))        # clockwise from the map image's up
        return math.hypot(tx - x, ty - y) * scale, wrap_deg(bearing_map - float(pose["heading_map_deg"]), upper=True)

    # ----- the trip -------------------------------------------------------------------------------------------------
    def _read(self, channel: str) -> Any:
        self.reads += 1
        return self.oracle.read(channel)

    def _pose(self) -> dict:
        pose = self._read("pose")
        if not isinstance(pose, Mapping) or any(
                isinstance(pose.get(k), bool) or not isinstance(pose.get(k), (int, float)) for k in POSE_KEYS):
            raise ValueError(f"the oracle pose lacks {list(POSE_KEYS)}: {pose!r}")
        if not isinstance(pose.get("goal_arrived"), bool):
            raise ValueError(f"the oracle pose lacks boolean 'goal_arrived': {pose!r}")
        return dict(pose)

    def _check_budgets(self) -> None:
        if self.steps >= self.budgets.max_steps:
            raise ended_by_limit(self.events, None, name="step_budget", value=self.steps, limit=self.budgets.max_steps,
                                 steps=self.steps)
        wall_s = self.clock() - self.started
        if wall_s > self.max_wall_s:
            raise ended_by_limit(self.events, None, name="wall_budget", value=round(wall_s, 3), limit=self.max_wall_s,
                                 wall_s=round(wall_s, 1))

    def _leg(self, distance_m: float, bearing_deg: float) -> LegSpec:
        return LegSpec(toward_node=f"route point {self.next_point}", target_kind="bearing", view_id=None, pixel=None,
                       bearing_deg=bearing_deg, cap_m=min(distance_m, self.limits.step_m), expected_end_view="",
                       runner_up_cue=None, route_text="the oracle route")

    def _execute(self, call: Callable, *args) -> Any:
        """An executor call (``mapnav_agent.loop.execute``); a benchmark cap the run ledger refuses it for writes its
        ``limit`` row (at no stop, like this bound's own budgets) before the trip ends."""
        return execute(call, *args, events=self.events, ledger=self.ledger)

    def _door_ahead(self, pose: Mapping) -> tuple[float, float] | None:
        """(distance, bearing) to the next door not yet passed when the leg toward the next route point reaches past
        it, else None."""
        if self.next_door >= len(self.doors):
            return None
        door = self.doors[self.next_door]
        if door["along_m"] > self.route[self.next_point]["along_m"] + 1e-6:
            return None
        return self._toward(pose, self.next_point, door)

    def _turn_to_door(self, observation: Any) -> Any:
        """Face the next door's crossing point (a ``turn`` action pair) when it lies more than
        ``DOOR_FACING_TOLERANCE_DEG`` off the heading; returns the capture the robot stands at."""
        from mapnav_toolkit.controller import Investigation
        toward = self._toward(self._pose(), self.next_point, self.doors[self.next_door])
        if toward is None or abs(toward[1]) <= DOOR_FACING_TOLERANCE_DEG:
            return observation
        started = self.events.emit("action", self.steps, phase="start", action="turn", target=None,
                                   budget_left={"steps": self.budgets.max_steps - self.steps},
                                   x={"door": self.next_door, "bearing_deg": round(toward[1], 3)})
        outcome = self._execute(self.executor.investigate, Investigation(
            kind="look", view_id=None, pixel=None, stop_distance_m=None, bearing_deg=toward[1], predictions={},
            changes_choice="faces the door before the door action"), observation)
        self.events.emit("action", self.steps, phase="end", cause=started, action="turn", ok=outcome.ending != "error",
                         outcome=outcome.ending, walked_m=0.0, turned_deg=None, observation_id=outcome.observation_id,
                         blocked_note=None, error=error_row(outcome.details.get("error"), "ExecutionError")
                         if outcome.ending == "error" else None, x={"outcome": outcome})
        return self._execute(self.executor.capture)

    def _close_in(self, observation: Any) -> Any:
        """Walk toward the next door's crossing point to ``DOOR_CLOSE_IN_M`` of it (a ``leg`` action pair); returns the
        capture the robot stands at."""
        toward = self._toward(self._pose(), self.next_point, self.doors[self.next_door])
        if toward is None or toward[0] - DOOR_CLOSE_IN_M < self.params.min_step_m:
            return observation
        leg = self._leg(toward[0] - DOOR_CLOSE_IN_M, toward[1])
        started = self.events.emit("action", self.steps, phase="start", action="leg", target=None,
                                   budget_left={"steps": self.budgets.max_steps - self.steps},
                                   x={"leg": leg, "distance_m": round(toward[0] - DOOR_CLOSE_IN_M, 3),
                                      "door": self.next_door})
        outcome = self._execute(self.executor.run_leg, leg, observation)
        self.steps += 1
        self.walked_m += float(outcome.walked_m)
        self.events.emit("action", self.steps - 1, phase="end", cause=started, action="leg",
                         ok=outcome.ending != "error", outcome=outcome.ending, walked_m=outcome.walked_m,
                         turned_deg=None, observation_id=outcome.observation_id, blocked_note=outcome.blocked_note,
                         error=error_row(outcome.details.get("error"), "ExecutionError")
                         if outcome.ending == "error" else None, x={"outcome": outcome})
        return self._execute(self.executor.capture)

    def _door_call(self, observation: Any) -> tuple[Any, bool | None]:
        """One ``open_door`` call at the next door, recorded as an action pair: (whether it opened, whether the route's
        door is now open: from the next oracle pose's ``doors_opened`` when the world names them and the route names
        the door's id, else whether the call opened a door)."""
        door = self.doors[self.next_door]
        started = self.events.emit("action", self.steps, phase="start", action="open_door", target=None,
                                   budget_left={"steps": self.budgets.max_steps - self.steps},
                                   x={"door": self.next_door})
        out = self._execute(self.executor.open_door)
        opened = bool(out.get("opened"))
        route_open = opened
        if opened and door.get("id"):
            pose = self._pose()
            if isinstance(pose.get("doors_opened"), list):
                route_open = door["id"] in pose["doors_opened"]
        self.events.emit("action", self.steps, phase="end", cause=started, action="open_door", ok=True,
                         outcome="done" if route_open else "blocked", walked_m=0.0, turned_deg=None,
                         observation_id=getattr(observation, "id", None), blocked_note=None, error=None,
                         x={"door": out, "route_door_open": route_open})
        return opened, route_open

    def _pass_door(self, observation: Any) -> Any:
        """The door action at the next door (module docstring: face it, call, check the door that opened is the
        route's, close in and call once more after a refusal); the door is passed either way. Returns the capture the
        robot stands at: the controller's capture after the last call when that call opened a door
        (``PointController.open_door`` takes one), else a fresh one."""
        calls, closed_in, route_open, opened = 0, False, False, False
        observation = self._turn_to_door(observation)
        while calls < DOOR_CALLS and not route_open:
            opened, route_open = self._door_call(observation)
            calls += 1
            if route_open:
                break
            if not opened:                       # refused: close in and face it, once
                if closed_in:
                    break
                closed_in = True
                observation = self._turn_to_door(self._close_in(observation))
        self.next_door += 1
        self.doors_opened += int(route_open)
        if opened and getattr(self.executor, "last_observation", None) is not None:
            return self.executor.last_observation                # captured after the opening: one capture, not two
        return self._execute(self.executor.capture)

    def run(self) -> dict:
        termination, details, declared = None, {}, False
        self.events.emit("trip_start", None, **trip_start_data(
            harness="oracle_route", setting="oracle-route", roles={}, tools={}, prompt_dir=Path(__file__).parent,
            config_sha256=self.run_info.get("config_sha256")),
            x={"budgets": asdict(self.budgets), "max_wall_s": self.max_wall_s, "step_m": self.limits.step_m,
               "reach_m": self.params.min_step_m, "run_info": self.run_info})
        try:
            payload = self._read("map")
            self.route, radius = checked_route(payload)
            self.doors = checked_doors(payload)
            self.events.emit("oracle_route.route", None, points=len(self.route), length_m=self.route[-1]["along_m"],
                             success_radius_m=radius)
            observation = self._execute(self.executor.capture)
            failed, blocked, final_steps = 0, 0, 0
            while True:
                self._check_budgets()
                pose = self._pose()
                self.events.emit("oracle_route.oracle_pose", self.steps, pose=pose, next_point=self.next_point)
                if pose["goal_arrived"] is True:
                    raise TripEnd(ARRIVED, declared=True, goal_distance_m=pose["goal_distance_m"],
                                  goal_side=pose.get("goal_side"), steps=self.steps)
                toward, final_step = None, False
                while self.next_point < len(self.route) - 1:
                    toward = self._toward(pose, self.next_point)
                    if toward is not None and toward[0] >= self.params.min_step_m:
                        break
                    self.next_point += 1
                if self.next_point == len(self.route) - 1:
                    toward = self._toward(pose, self.next_point)
                    if toward is None:
                        self.next_point = len(self.route)
                    elif toward[0] < self.params.min_step_m:
                        if toward[0] <= FINAL_POINT_EPS_M or final_steps >= FINAL_APPROACH_STEPS:
                            self.next_point = len(self.route)
                        else:
                            toward = (self.params.min_step_m, toward[1])
                            final_step = True
                if self.next_point >= len(self.route):
                    raise TripEnd("route_end_outside_goal", goal_distance_m=pose["goal_distance_m"],
                                  goal_side=pose.get("goal_side"), steps=self.steps)
                door = self._door_ahead(pose)
                if door is not None:
                    if door[0] <= DOOR_STANDOFF_M + self.params.min_step_m:
                        observation = self._pass_door(observation)
                        continue
                    toward = (door[0] - DOOR_STANDOFF_M, door[1])
                    final_step = False
                if final_step:
                    final_steps += 1
                leg = self._leg(*toward)
                started = self.events.emit("action", self.steps, phase="start", action="leg", target=None,
                                           budget_left={"steps": self.budgets.max_steps - self.steps},
                                           x={"leg": leg, "distance_m": round(toward[0], 3)})
                outcome = self._execute(self.executor.run_leg, leg, observation)
                self.steps += 1
                self.walked_m += float(outcome.walked_m)
                self.checks += int(outcome.jev_calls)
                self.events.emit("action", self.steps - 1, phase="end", cause=started, action="leg",
                                 ok=outcome.ending != "error", outcome=outcome.ending, walked_m=outcome.walked_m,
                                 turned_deg=None, observation_id=outcome.observation_id,
                                 blocked_note=outcome.blocked_note,
                                 error=error_row(outcome.details.get("error"), "ExecutionError")
                                 if outcome.ending == "error" else None, x={"outcome": outcome})
                failed = failed + 1 if outcome.ending == "error" else 0
                blocked = blocked + 1 if outcome.ending == "blocked" else 0
                if failed >= MAX_CONSECUTIVE_FAILED_ACTIONS:
                    raise TripEnd("execution_error", error=outcome.details, steps=self.steps)
                if blocked >= self.budgets.max_blocked_legs:
                    raise TripEnd("blocked", note=outcome.blocked_note, steps=self.steps)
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
            close = getattr(self.oracle, "close", None)
            if callable(close):
                close()
        result = {"declared_arrival": declared, "termination": termination, "steps": self.steps,
                  "walked_m": round(self.walked_m, 3), "oracle_reads": self.reads, "blocked_checks": self.checks,
                  "route_points": len(self.route), "route_point_reached": self.next_point - 1,
                  **({"doors_on_route": len(self.doors), "doors_opened": self.doors_opened} if self.doors else {}),
                  "usage": NO_MODEL_USAGE, "wall_s": round(self.clock() - self.started, 1), "budgets": asdict(self.budgets),
                  "max_wall_s": self.max_wall_s, "details": details}
        write_result(self.dir, result, emit=self.events.emit)     # with the arrival event of a declared arrival
        self.events.emit("trip_end", None, termination=termination, declared_arrival=declared,
                         wall_s=result["wall_s"], usage_by_role={}, error=trip_end_error(termination, details))
        self.events.close()
        return result
