"""Offline trips of the ideal reader: the real IdealReaderTrip and the shared PointController with the model-free
go-around rule over the toolkit's fake box world, with a stand-in oracle channel that tells the box world's pose on a
stand-in map as the evaluation side's relay does (pose: fx, fy, heading, and keys a model is not told, here a goal
distance that lies). No model, no simulator process.

Run with `python -B -m pytest tests/test_trip_offline.py` (tests/conftest.py sets the import path)."""
import json
import math

from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.controller import PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter

from ideal_reader.reader import NO_PROGRESS_LEGS
from ideal_reader.trip import ARRIVED, NO_PROGRESS, IdealReaderBudgets, IdealReaderTrip

MAP_PX = (1000, 800)            # the stand-in map: 0.1 m per pixel, the world origin at its pixel (500, 400)
M_PER_PX = 0.1


def to_map(x, y):
    return (500 + x / M_PER_PX) / MAP_PX[0], (400 - y / M_PER_PX) / MAP_PX[1]


def reading_of(nodes, edges, places):
    """A reading (the parse's shape) of world points placed on the stand-in map."""
    out = {"nodes": [], "edges": [{"u": u, "v": v} for u, v in edges],
           "places": [{"name": name, "nodes": list(ns)} for name, ns in places]}
    for k, (x, y) in nodes.items():
        fx, fy = to_map(x, y)
        out["nodes"].append({"id": k, "fx": fx, "fy": fy})
    return out


CORNER = reading_of({"a": (0.0, 0.0), "b": (20.0, 0.0), "c": (20.0, 10.0), "d": (-10.0, 0.0)},
                    [("a", "b"), ("b", "c"), ("a", "d")], [("Cafe", ["c"]), ("Bank", ["d"])])


class StandInOracle:
    """The relay's pose channel over the fake world: the pose on the map, with a goal distance a model is not told
    (always 0: a reader that read it would stop at once)."""

    def __init__(self, sim):
        self.sim, self.reads = sim, []

    def read(self, channel):
        self.reads.append(channel)
        assert channel == "pose", f"read {channel!r}: the reader reads only the told pose"
        fx, fy = to_map(self.sim.x, self.sim.y)
        return {"fx": fx, "fy": fy, "heading_map_deg": (90.0 - math.degrees(self.sim.yaw)) % 360.0,
                "goal_distance_m": 0.0, "nearest_node": "c"}

    def close(self):
        self.closed = True


def run(tmp_path, request, reading=CORNER, start=(0.0, 0.0, 180.0), boxes=(), radius=3.0,
        budgets=IdealReaderBudgets()):
    adapter = FakeAdapter(boxes)
    adapter.place(*start)
    check = RuleBlockedCheck("go_around")
    executor = PointController(adapter, check, WalkLimits())
    oracle = StandInOracle(adapter.sim)
    result = IdealReaderTrip(oracle=oracle, executor=executor, reading=reading, map_size_px=MAP_PX, request=request,
                             success_radius_m=radius, trip_dir=tmp_path / "trip", budgets=budgets).run()
    events = [json.loads(line) for line in (tmp_path / "trip" / "events.jsonl").read_text().splitlines()]
    assert json.loads((tmp_path / "trip" / "result.json").read_text()) == result
    return result, events, adapter.sim, oracle


def test_it_follows_the_reading_round_its_corner_and_declares_at_the_mark(tmp_path):
    """Started facing away from the way, it turns, walks the reading's two edges and declares arrival on the mark
    the request names (G1, R1-R7); every read is the pose channel's, and the goal distance it carries is never used."""
    result, events, sim, oracle = run(tmp_path, "Please go to the cafe.")
    assert result["termination"] == ARRIVED and result["declared_arrival"] is True
    assert result["details"]["why"] == "at the mark" and math.dist((sim.x, sim.y), (20.0, 10.0)) <= 0.3
    assert 28.0 < result["walked_m"] < 34.0 and result["steps"] > 5               # along the reading, not across
    assert set(oracle.reads) == {"pose"} and result["oracle_reads"] == len(oracle.reads) and oracle.closed
    assert result["goal_found"] == "place" and result["goal_nodes"] == 1 and result["usage"]["calls"] == 0
    told = [e for e in events if e["kind"] == "ideal_reader.told_pose"]
    assert told and all(set(e["data"]["words"]) == {"fx", "fy", "h"} for e in told)   # the words alone are kept
    notes = [e["data"]["plan"] for e in told]                      # and what the reader made of them (R3, R10)
    assert all(set(n) == {"left_px", "idle", "plan"} for n in notes)
    assert notes[0]["plan"] == "new" and {n["plan"] for n in notes[1:]} == {"kept"}    # one plan, never changed
    assert max(n["idle"] for n in notes) <= 2 and notes[-1]["left_px"] < 3.0            # nearly every leg nearer
    assert [e["kind"] for e in events][:3] == ["trip_start", "ideal_reader.goal", "ideal_reader.told_pose"]
    assert events[-1]["kind"] == "trip_end"
    caps = [e["x"]["leg"]["cap_m"] for e in events if e["kind"] == "action" and e["phase"] == "start"]
    assert caps[0] == 1.0 and max(caps) == 2.0 and caps.count(2.0) > len(caps) // 2    # R5's first walk, then LOOK


def test_off_its_way_a_walk_is_a_whole_step_and_goes_to_the_controller_as_one_leg(tmp_path):
    """Started 8 m beside its way, the point it aims at (R4: LOOK along the plan from its place on it) is farther
    than STEP, so the walk is STEP (R6): longer than one controller step, and the leg's cap all the same."""
    result, events, sim, oracle = run(tmp_path, "Please go to the cafe.", start=(5.0, -8.0, 90.0))
    assert result["termination"] == ARRIVED and math.dist((sim.x, sim.y), (20.0, 10.0)) <= 0.3
    caps = [e["x"]["leg"]["cap_m"] for e in events if e["kind"] == "action" and e["phase"] == "start"]
    assert caps[0] == 1.0 and caps[1] == 3.0 > WalkLimits().step_m


def test_a_goal_the_reading_does_not_hold_ends_the_trip_before_any_leg(tmp_path):
    result, events, sim, oracle = run(tmp_path, "Go to the museum")
    assert result["termination"] == "goal_not_in_reading" and not result["declared_arrival"]
    assert result["steps"] == 0 and oracle.reads == [] and (sim.x, sim.y) == (0.0, 0.0)


def test_a_goal_the_reading_does_not_connect_ends_the_trip_without_arrival(tmp_path):
    cut = reading_of({"a": (0.0, 0.0), "b": (20.0, 0.0), "c": (20.0, 10.0)}, [("a", "b")], [("Cafe", ["c"])])
    result, *_ = run(tmp_path, "Go to the cafe", reading=cut)
    assert result["termination"] == "no_way_in_reading" and not result["declared_arrival"]
    assert result["details"]["why"] == "no way to the goal in the reading"


def test_a_mark_inside_a_wall_is_declared_from_as_near_as_the_body_comes(tmp_path):
    """The mark lies inside a solid box: the body stops at its face, within the radius, and the reader declares
    there (R7's second clause) instead of walking on."""
    wall = Box(19.0, 21.5, 8.5, 12.0)
    result, events, sim, oracle = run(tmp_path, "Go to the cafe", boxes=(wall,))
    assert result["declared_arrival"] and result["details"]["why"] == "nearest the mark"
    assert math.dist((sim.x, sim.y), (20.0, 10.0)) <= 3.0


def test_the_step_budget_ends_a_trip_that_cannot_get_there(tmp_path):
    result, *_ = run(tmp_path, "Go to the cafe", budgets=IdealReaderBudgets(max_steps=3))
    assert result["termination"] == "step_budget" and not result["declared_arrival"] and result["steps"] == 3


def test_a_way_through_a_solid_it_cannot_get_round_ends_no_progress_and_declares_nothing(tmp_path):
    """The reading's one way runs through a wall too long to feel round, far from the mark. The reader ends the trip
    when NO_PROGRESS_LEGS legs in a row brought it no nearer (R10), long before the step budget, and declares nothing;
    the last told pose's row says so."""
    wall = Box(8.0, 12.0, -400.0, 400.0)
    straight = reading_of({"a": (0.0, 0.0), "b": (30.0, 0.0)}, [("a", "b")], [("Cafe", ["b"])])
    result, events, sim, oracle = run(tmp_path, "Go to the cafe", reading=straight, start=(0.0, 0.0, 0.0),
                                      boxes=(wall,))
    assert result["termination"] == NO_PROGRESS and result["declared_arrival"] is False
    assert result["details"]["why"] == f"no nearer in {NO_PROGRESS_LEGS} legs"
    assert sim.x < 8.0 and NO_PROGRESS_LEGS < result["steps"] < 3 * NO_PROGRESS_LEGS < IdealReaderBudgets().max_steps
    told = [e["data"] for e in events if e["kind"] == "ideal_reader.told_pose"]
    assert told[-1]["answer"] == {"stop": result["details"]["why"]} and told[-1]["plan"]["idle"] == NO_PROGRESS_LEGS
    assert all("arrive" not in t["answer"] for t in told)
    assert [e["kind"] for e in events][-2:] == ["result", "trip_end"] or events[-1]["kind"] == "trip_end"
