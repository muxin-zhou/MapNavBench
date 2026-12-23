"""Offline trips of the oracle-route bound: the real OracleRouteTrip and the shared PointController with the model-free
go-around rule over the toolkit's fake box world, with a stand-in oracle channel that reads the box world's true pose
(the fake simulator's: odometry is exact there) and places it on a stand-in map, as the evaluation side's relay gives
it (pose with the goal distance; map: the route). No model, no simulator process.

Run with `python -B -m pytest tests/test_trip_offline.py` (tests/conftest.py sets the import path)."""
import json
import math

import pytest

from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.controller import PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter, FakeParams

from oracle_route.trip import ARRIVED, OracleRouteBudgets, OracleRouteTrip, checked_route

MAP_PX = (1000, 800)            # the stand-in map: 0.1 m per pixel, the world origin at its pixel (500, 400)
M_PER_PX = 0.1


def to_map(x, y):
    return (500 + x / M_PER_PX) / MAP_PX[0], (400 - y / M_PER_PX) / MAP_PX[1]


class StandInOracle:
    """The relay's two channels over the fake world: ``map`` the route (world points placed on the map, their metres
    along it, the radius), ``pose`` the true pose on the map with the scorer's goal distance and arrival verdict."""

    def __init__(self, sim, route, goal, radius=3.0, arrival_fn=None):
        self.sim, self.route, self.goal, self.radius, self.arrival_fn = sim, route, goal, radius, arrival_fn
        self.reads = []

    def read(self, channel):
        self.reads.append(channel)
        if channel == "map":
            along, points = 0.0, []
            for i, (x, y) in enumerate(self.route):
                along += math.dist(self.route[i - 1], (x, y)) if i else 0.0
                fx, fy = to_map(x, y)
                points.append({"fx": fx, "fy": fy, "along_m": along})
            return {"kind": "route", "waypoints": points, "success_radius_m": self.radius}
        if channel == "pose":
            fx, fy = to_map(self.sim.x, self.sim.y)
            if self.arrival_fn is not None:
                d, side, arrived = self.arrival_fn(self.sim.x, self.sim.y)
            else:
                d = math.dist((self.sim.x, self.sim.y), self.goal)
                side, arrived = None, d <= self.radius
            return {"fx": fx, "fy": fy, "heading_map_deg": (90.0 - math.degrees(self.sim.yaw)) % 360.0,
                    "goal_distance_m": float(d), "goal_arrived": bool(arrived), "goal_side": side}
        raise AssertionError(f"read {channel!r}: the bound reads only pose and map")

    def close(self):
        self.closed = True


def run(tmp_path, route, goal, boxes=(), budgets=OracleRouteBudgets(), params=None, yaw_deg=0.0,
        radius=3.0, arrival_fn=None):
    adapter = FakeAdapter(boxes, params=params)
    adapter.place(route[0][0], route[0][1], yaw_deg)
    check = RuleBlockedCheck("go_around")
    executor = PointController(adapter, check, WalkLimits())
    oracle = StandInOracle(adapter.sim, route, goal, radius=radius, arrival_fn=arrival_fn)
    result = OracleRouteTrip(oracle=oracle, executor=executor, map_size_px=MAP_PX, trip_dir=tmp_path / "trip",
                             budgets=budgets).run()
    events = [json.loads(line) for line in (tmp_path / "trip" / "events.jsonl").read_text().splitlines()]
    assert json.loads((tmp_path / "trip" / "result.json").read_text()) == result
    return result, events, adapter.sim, oracle, check


def test_it_walks_the_route_around_its_corner_and_declares_arrival_inside_the_radius(tmp_path):
    """An L-shaped route 30 m long, started facing away from it: it turns, walks each leg, turns at the corner, and
    declares arrival at its first pose within the radius; nothing moves after that read."""
    route, goal = [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0)], (20.0, 12.0)
    result, events, sim, oracle, check = run(tmp_path, route, goal, yaw_deg=180.0)
    assert result["termination"] == ARRIVED and result["declared_arrival"] is True
    final = math.dist((sim.x, sim.y), goal)
    assert final <= 3.0 and result["details"]["goal_distance_m"] == pytest.approx(final)
    assert abs(sim.x - 20.0) < 0.05 and 28.0 < result["walked_m"] < 30.5       # along the route, not across it
    assert oracle.reads[0] == "map" and set(oracle.reads[1:]) == {"pose"} and result["oracle_reads"] == len(oracle.reads)
    assert result["steps"] == sum(1 for e in events if e["kind"] == "action" and e["phase"] == "start") and check.calls == 0
    assert result["usage"]["calls"] == 0 and result["usage"]["cost_usd"] == 0.0
    assert [e["kind"] for e in events][:3] == ["trip_start", "oracle_route.route", "oracle_route.oracle_pose"] and events[-1]["kind"] == "trip_end"
    assert oracle.closed


def test_an_obstacle_on_the_route_is_passed_by_the_go_around_rule(tmp_path):
    """A box across the straight route with a clear side: the controller's model-free check sidesteps it, the next
    pose read steers back to the route, and the trip arrives."""
    route, goal = [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0)
    result, events, sim, oracle, check = run(tmp_path, route, goal, boxes=[Box(5.0, 5.5, -4.0, 0.5)])
    assert result["termination"] == ARRIVED and check.calls >= 1 and result["blocked_checks"] == check.calls
    assert math.dist((sim.x, sim.y), goal) <= 3.0


def test_a_wall_across_the_route_ends_the_trip_blocked(tmp_path):
    route, goal = [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0)
    result, events, sim, oracle, check = run(tmp_path, route, goal, boxes=[Box(3.0, 3.5, -30.0, 30.0)])
    assert result["termination"] == "blocked" and result["declared_arrival"] is False
    endings = [e["data"]["outcome"] for e in events if e["kind"] == "action" and e["phase"] == "end"]
    blocked = OracleRouteBudgets().max_blocked_legs
    assert endings[-blocked:] == ["blocked"] * blocked and "blocked" not in endings[:-blocked] and sim.x < 3.0


def test_a_route_that_ends_outside_the_radius_ends_without_an_arrival(tmp_path):
    route, goal = [(0.0, 0.0), (10.0, 0.0)], (10.0, 8.0)
    result, events, sim, oracle, check = run(tmp_path, route, goal)
    assert result["termination"] == "route_end_outside_goal" and result["declared_arrival"] is False
    assert result["route_point_reached"] == 1 and abs(sim.x - 10.0) < 0.2


def test_the_simulator_ending_the_episode_ends_the_trip_episode_ended(tmp_path):
    route, goal = [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0)
    result, *_ = run(tmp_path, route, goal, params=FakeParams(ends_episode_at_m=5.0))
    assert result["termination"] == "episode_ended" and result["details"]["end_reason"] == "out_of_area"
    assert result["declared_arrival"] is False


def test_the_step_budget_ends_the_trip(tmp_path):
    route, goal = [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0)
    result, *_ = run(tmp_path, route, goal, budgets=OracleRouteBudgets(max_steps=3))
    assert result["termination"] == "step_budget" and result["steps"] == 3


def test_a_payload_that_is_no_route_is_refused():
    for payload in (None, {"kind": "graph"}, {"kind": "route", "waypoints": [{"fx": 0, "fy": 0, "along_m": 0}],
                                              "success_radius_m": 3.0},
                    {"kind": "route", "waypoints": [{"fx": 0, "fy": 0, "along_m": 0}] * 2, "success_radius_m": 0}):
        with pytest.raises(ValueError):
            checked_route(payload)


def test_a_refused_oracle_read_ends_the_trip_as_an_error(tmp_path):
    """A read the relay refuses is a failed method (termination error with its traceback), never a guess."""
    from mapnav_eval.sim.client import OracleReadRefused

    class Refusing:
        def read(self, channel):
            raise OracleReadRefused(f"oracle channel {channel!r} is not enabled in this run")
    adapter = FakeAdapter()
    result = OracleRouteTrip(oracle=Refusing(), executor=PointController(adapter, RuleBlockedCheck(), WalkLimits()),
                             map_size_px=MAP_PX, trip_dir=tmp_path / "trip").run()
    assert result["termination"] == "error" and "not enabled" in result["details"]["error"]["message"]
    assert not adapter.sim.walks


class DoorOracle(StandInOracle):
    """The stand-in relay with the doors the route crosses (fw-27 (1)): each crossing point on the map, its metres
    along the route and its id, as ``oracle_rows.route_payload`` gives them; ``pose`` names the doors opened so far
    (``doors_opened``), as the evaluation side's true pose does in a world with doors."""

    def __init__(self, sim, route, goal, doors, opened=None):
        super().__init__(sim, route, goal)
        self.doors, self.opened = doors, opened

    def read(self, channel):
        out = super().read(channel)
        if channel == "map":
            out["doors"] = [{"fx": to_map(x, y)[0], "fy": to_map(x, y)[1], "along_m": along, "id": did}
                            for (x, y), along, did in self.doors]
        if channel == "pose" and self.opened is not None:
            out["doors_opened"] = list(self.opened)
        return out


def _leaf(door_id, x0, x1, y0, y1):
    from mapnav_eval.sim.doors import Door
    return Door(door_id, (((x0, y0), (x1, y0), (x1, y1), (x0, y1)),), ((x0 + x1) / 2, (y0 + y1) / 2), 0.0, 2.0)


def door_run(tmp_path, route, goal, doors, yaw_deg=0.0, side=(), named=True, params=None, leaf_box=True):
    """A wall across the route at x 10 with a door leaf (a box) in its doorway; the door action is the real placeholder
    rule (``mapnav_eval.sim.doors.OracleDoor``: reach, the cone in front, the line of sight over the world's boxes less
    the judged door's leaf) over the closed doors, the route's and any ``side`` doors (no box), which takes an opened
    door's leaf out; ``named`` False: the pose names no doors opened;
    ``leaf_box`` False: the leaf is no box (only the rule's door), so a walk toward it is not turned aside."""
    from mapnav_eval.sim.carrier.boxworld import Solid
    from mapnav_eval.sim.doors import DoorState, OracleDoor, solids_clear
    leaf = Box(10.0, 10.2, -0.6, 0.6)
    adapter = FakeAdapter([Box(10.0, 10.2, -5.0, -0.6), Box(10.0, 10.2, 0.6, 5.0)] + ([leaf] if leaf_box else []),
                          params=params)
    adapter.place(route[0][0], route[0][1], yaw_deg)
    closed, opened, calls = [_leaf("d", 10.0, 10.2, -0.6, 0.6), *side], [], []

    def clear(door_id, segments):                   # the world's boxes as they stand, the judged door's leaf left out
        return solids_clear([Solid("b", ((b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2, b.height_m / 2),
                                   ((b.x_max - b.x_min) / 2, (b.y_max - b.y_min) / 2, b.height_m / 2))
                             for b in adapter.sim.boxes if not (door_id == "d" and b is leaf)], segments)

    def open_door():
        s = adapter.sim
        out = OracleDoor().open(DoorState(s.x, s.y, 0.0, s.yaw, 0.15, tuple(closed), clear=clear))
        calls.append((round(s.x, 2), round(s.y, 2), round(math.degrees(s.yaw), 1), out.door))
        if out.door is None:
            return {"opened": False, "reason": out.reason}
        closed[:] = [d for d in closed if d.id != out.door]
        opened.append(out.door)
        if out.door == "d":
            adapter.sim.boxes = tuple(b for b in adapter.sim.boxes if b is not leaf)
        return {"opened": True, "reason": None}
    adapter.open_door = open_door
    executor = PointController(adapter, RuleBlockedCheck("feel_around"), WalkLimits())
    oracle = DoorOracle(adapter.sim, route, goal, [(*d, "d") for d in doors], opened if named else None)
    result = OracleRouteTrip(oracle=oracle, executor=executor, map_size_px=MAP_PX, trip_dir=tmp_path / "trip").run()
    events = [json.loads(line) for line in (tmp_path / "trip" / "events.jsonl").read_text().splitlines()]
    return result, events, calls


def _actions(events, name):
    return [e for e in events if e["kind"] == "action" and e["data"].get("action") == name]


def test_it_opens_the_door_its_route_crosses_from_just_short_of_it_and_walks_on(tmp_path):
    route, goal = [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0)
    result, events, calls = door_run(tmp_path, route, goal, [((10.0, 0.0), 10.0)])
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1 and result["doors_on_route"] == 1
    assert len(calls) == 1 and calls[0][3] == "d" and 9.0 <= calls[0][0] < 10.0      # opened from just short of it
    doors = _actions(events, "open_door")
    assert [e.get("phase", e["data"].get("phase")) for e in doors] == ["start", "end"]
    assert doors[1]["data"]["outcome"] == "done" and doors[1]["x"]["route_door_open"]
    assert not _actions(events, "turn")                                              # it faced the door already


def test_a_route_bending_just_before_the_door_turns_to_face_it_before_the_call(tmp_path):
    route = [(9.4, -4.0), (9.4, 0.0), (20.0, 0.0)]
    result, events, calls = door_run(tmp_path, route, (21.0, 0.0), [((10.0, 0.0), 4.6)], yaw_deg=90.0)
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1
    assert [c[3] for c in calls] == ["d"] and abs(calls[0][2]) <= 10.0               # facing east when it called
    assert len(_actions(events, "turn")) == 2                                        # one turn: its start and end


def test_a_start_beside_the_door_facing_away_turns_round_and_opens_it(tmp_path):
    result, events, calls = door_run(tmp_path, [(9.6, 0.0), (20.0, 0.0)], (21.0, 0.0), [((10.0, 0.0), 0.4)],
                                     yaw_deg=180.0)
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1 and [c[3] for c in calls] == ["d"]


def test_a_refused_call_closes_in_and_calls_once_more(tmp_path, monkeypatch):
    """Out of reach where the trip first calls (a standoff of 1.2 m, past the placeholder's 0.75 m), the call is
    refused; the trip closes in to 0.4 m of the crossing point and the second call opens the door. (The leaf is the
    rule's only: a box would turn the fake controller's walk aside, its go-around rule, before it got that close.)"""
    import oracle_route.trip as trip
    monkeypatch.setattr(trip, "DOOR_STANDOFF_M", 1.2)
    result, events, calls = door_run(tmp_path, [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0), [((10.0, 0.0), 10.0)],
                                     leaf_box=False)
    assert [c[3] for c in calls] == [None, "d"] and calls[1][0] == pytest.approx(9.6, abs=0.05)
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1


def test_when_a_side_door_opens_first_it_calls_again_until_the_route_s_door_is_open(tmp_path):
    """A side door's leaf swung into the corridor, nearer in front than the route's door: the placeholder opens it
    first; the next pose shows the route's door still closed, so the trip calls again."""
    side = (_leaf("s", 9.7, 9.75, 0.3, 1.0),)
    result, events, calls = door_run(tmp_path, [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0), [((10.0, 0.0), 10.0)],
                                     side=side)
    assert [c[3] for c in calls] == ["s", "d"]
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1
    ends = [e for e in _actions(events, "open_door") if e["data"].get("phase", e.get("phase")) == "end"
            or "route_door_open" in e.get("x", {})]
    assert [e["x"]["route_door_open"] for e in ends] == [False, True]


def test_a_route_with_no_door_never_calls_the_door_action(tmp_path):
    result, events, calls = door_run(tmp_path, [(0.0, 0.0), (8.0, 0.0)], (9.0, 0.0), [])
    assert result["termination"] == ARRIVED and calls == [] and "doors_opened" not in result


def test_a_pose_that_names_no_doors_opened_takes_the_call_s_answer(tmp_path):
    result, events, calls = door_run(tmp_path, [(9.6, 0.0), (20.0, 0.0)], (21.0, 0.0), [((10.0, 0.0), 0.4)],
                                     yaw_deg=180.0, named=False)
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1 and [c[3] for c in calls] == ["d"]


def test_passing_a_door_takes_one_capture_after_it_opens_not_two(tmp_path, monkeypatch):
    """The controller takes a fresh capture after a door opens (PointController.open_door, round 3 O-a fix pass), so
    _pass_door walks on from that one and asks the executor for no capture of its own: between the opening and the
    trip's next action, the trip makes no executor call."""
    import oracle_route.trip as trip
    seq = []
    execute = trip.OracleRouteTrip._execute

    def recorded(self, call, *args):
        out = execute(self, call, *args)
        seq.append((getattr(call, "__name__", "?"), out.get("opened") if isinstance(out, dict) else None))
        return out
    monkeypatch.setattr(trip.OracleRouteTrip, "_execute", recorded)
    result, _, calls = door_run(tmp_path, [(0.0, 0.0), (20.0, 0.0)], (21.0, 0.0), [((10.0, 0.0), 10.0)])
    assert result["termination"] == ARRIVED and result["doors_opened"] == 1 and [c[3] for c in calls] == ["d"]
    at = seq.index(("open_door", True))
    assert seq[at + 1][0] != "capture" and seq[at + 1][0] in ("run_leg", "investigate"), seq[at:at + 3]


@pytest.mark.parametrize("bad_value", [None, 1, "yes", "MISSING"])
def test_it_refuses_an_oracle_pose_without_boolean_goal_arrived(tmp_path, bad_value):
    """The walker declares only on the scorer's boolean ``goal_arrived`` verdict and refuses a pose that lacks it."""
    route, goal = [(0.0, 0.0), (5.0, 0.0)], (5.5, 0.0)

    class MissingVerdictOracle(StandInOracle):
        def read(self, channel):
            out = super().read(channel)
            if channel == "pose":
                if bad_value == "MISSING":
                    out.pop("goal_arrived")
                else:
                    out["goal_arrived"] = bad_value
            return out

    adapter = FakeAdapter()
    adapter.place(0.0, 0.0, 0.0)
    oracle = MissingVerdictOracle(adapter.sim, route, goal)
    result = OracleRouteTrip(oracle=oracle, executor=PointController(adapter, RuleBlockedCheck(), WalkLimits()),
                             map_size_px=MAP_PX, trip_dir=tmp_path / "trip").run()
    assert result["termination"] == "error" and result["declared_arrival"] is False
    assert "goal_arrived" in result["details"]["error"]["message"]
    assert not adapter.sim.walks


def test_it_never_declares_arrival_behind_a_wall_even_within_radius(tmp_path):
    """A toy goal at (5.5, 5.0) east of a wall at x = 5.0: a pose west of the wall (x < 5.0) is within r = 1.0 m
    but on the far side (goal_arrived=False). Walking past the far side never falsely declares; walking around to the
    own side (x > 5.0) declares there; ending on the far side terminates route_end_outside_goal without declaring."""
    goal = (5.5, 5.0)
    radius = 1.0

    def wall_verdict(x, y):
        d = math.dist((x, y), goal)
        if d > radius:
            return d, None, False
        side = "far" if x < 5.0 else "own"
        return d, side, (side == "own")

    # Route ends on the far side (d = 0.7 <= 1.0, side="far"): must NOT declare arrival
    far_route = [(3.0, 5.0), (4.8, 5.0)]
    res_far, _, sim_far, _, _ = run(tmp_path / "far", far_route, goal, radius=radius, arrival_fn=wall_verdict)
    assert res_far["termination"] == "route_end_outside_goal" and res_far["declared_arrival"] is False
    assert res_far["details"]["goal_side"] == "far" and math.dist((sim_far.x, sim_far.y), goal) <= radius

    # Route passes the far side (4.8, 5.0) then walks around to the own side (5.8, 5.0): declares only on the own side
    around_route = [(3.0, 5.0), (4.8, 5.0), (4.8, 3.0), (5.8, 3.0), (5.8, 5.0)]
    res_ok, _, sim_ok, _, _ = run(tmp_path / "around", around_route, goal, radius=radius, arrival_fn=wall_verdict)
    assert res_ok["termination"] == ARRIVED and res_ok["declared_arrival"] is True
    assert res_ok["details"]["goal_side"] == "own" and sim_ok.x > 5.0


def test_at_the_last_point_within_min_step_m_it_takes_bounded_smallest_steps_until_arrived(tmp_path):
    """Route ends at (1.15, 0.0), 0.98 m from goal (2.13, 0.0) (r = 1.0 m, 2 cm margin). Stopping at (1.0, 0.0) leaves
    0.15 m < min_step_m (0.2 m) to the last point and d = 1.13 m > 1.0 m. Rather than skipping the last point into a
    false route_end_outside_goal, the walker takes a smallest step (min_step_m) toward the last point and arrives."""
    route, goal = [(0.0, 0.0), (1.0, 0.0), (1.15, 0.0)], (2.13, 0.0)
    result, _, sim, _, _ = run(tmp_path, route, goal, radius=1.0)
    assert result["termination"] == ARRIVED and result["declared_arrival"] is True
    assert math.dist((sim.x, sim.y), goal) <= 1.0


def test_at_the_last_point_outside_goal_bounded_steps_stop_at_route_end_outside_goal(tmp_path):
    """When the robot stops within min_step_m (0.10 m) of a last point genuinely outside the goal, the final approach
    is capped at FINAL_APPROACH_STEPS smallest steps and then ends route_end_outside_goal without an arrival."""
    from oracle_route.trip import FINAL_APPROACH_STEPS
    route, goal = [(0.0, 0.0), (1.0, 0.0), (1.10, 0.0)], (1.10, 5.0)
    result, _, sim, _, _ = run(tmp_path, route, goal, radius=1.0)
    assert result["termination"] == "route_end_outside_goal" and result["declared_arrival"] is False
    assert result["route_point_reached"] == len(route) - 1
    assert result["steps"] <= 1 + FINAL_APPROACH_STEPS and abs(sim.x - 1.10) < 0.2
