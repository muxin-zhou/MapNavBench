"""Offline trips of the random-walk bound: the real RandomWalkTrip and the shared PointController with the model-free
stop rule over the toolkit's fake box world. Its actions follow Habitat's random agent (uniform over forward, turn left,
turn right and stop) with the controller's own step and turn; a seed gives the same trip. No model, no truth.

Run with `python -B -m pytest tests/test_trip_offline.py` (tests/conftest.py sets the import path)."""
from collections import Counter
from itertools import islice
import json
import math
import random

import pytest

from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.controller import ControllerParams, PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter, FakeParams

from random_walk import trip as trip_module
from random_walk.trip import ACTIONS, STOPPED, RandomWalkBudgets, RandomWalkTrip, actions

SEED = 1863939646                # area_C-L2-dev-0029's public seed


def run(tmp_path, seed=SEED, boxes=(), budgets=RandomWalkBudgets(), params=None, name="trip"):
    adapter = FakeAdapter(boxes, params=params)
    check = RuleBlockedCheck("stop")
    result = RandomWalkTrip(seed=seed, executor=PointController(adapter, check, WalkLimits()),
                            trip_dir=tmp_path / name, budgets=budgets).run()
    events = [json.loads(line) for line in (tmp_path / name / "events.jsonl").read_text().splitlines()]
    assert json.loads((tmp_path / name / "result.json").read_text()) == result
    return result, events, adapter.sim, check


def first_seed_with(predicate, length=6):
    return next(seed for seed in range(10_000) if predicate(list(islice(actions(seed), length))))


def test_the_actions_are_uniform_and_reproducible_from_the_seed():
    """random.Random(seed).random() alone: the same sequence for a seed (the one Python keeps across versions),
    another for another seed, and close to uniform over the four actions."""
    drawn = list(islice(actions(SEED), 4000))
    assert drawn == list(islice(actions(SEED), 4000)) and drawn != list(islice(actions(SEED + 1), 4000))
    rng = random.Random(SEED)
    assert drawn[:50] == [ACTIONS[int(rng.random() * 4)] for _ in range(50)]
    counts = Counter(drawn)
    assert set(counts) == set(ACTIONS) and all(abs(n / 4000 - 0.25) < 0.03 for n in counts.values())


def test_a_trip_follows_its_seed_and_stop_declares_arrival(tmp_path):
    """Every action before the first stop is executed with the controller's own step and turn, the stop declares
    arrival; the same seed gives the same trip, pose for pose."""
    seed = first_seed_with(lambda a: "stop" in a and a.index("stop") >= 3 and {"forward", "turn_left"} <= set(a[:a.index("stop")]))
    expected = list(islice(actions(seed), 50))
    expected = expected[:expected.index("stop") + 1]
    result, events, sim, check = run(tmp_path, seed)
    assert result["termination"] == STOPPED and result["declared_arrival"] is True and result["actions"] == expected
    forwards = expected.count("forward")
    assert result["walked_m"] == pytest.approx(forwards * WalkLimits().step_m)
    turned = sum({"turn_left": 1, "turn_right": -1}.get(a, 0) for a in expected) * ControllerParams().go_around_turn_deg
    assert math.degrees(sim.yaw) % 360 == pytest.approx(turned % 360, abs=1e-6)        # left = counter-clockwise
    assert [e["data"]["action"] for e in events if e["kind"] == "action" and e["phase"] == "start"] == expected
    assert events[0]["x"]["seed"] == seed and result["usage"]["calls"] == 0 and check.calls == 0
    again, _, sim_again, _ = run(tmp_path, seed, name="again")
    assert again["actions"] == result["actions"] and (sim_again.x, sim_again.y, sim_again.yaw) == (sim.x, sim.y,
                                                                                                    sim.yaw)


def test_a_forward_step_into_an_obstacle_is_not_taken(tmp_path):
    seed = first_seed_with(lambda a: a[0] == "forward")
    result, events, sim, check = run(tmp_path, seed, boxes=[Box(1.0, 1.5, -10.0, 10.0)])
    first = next(e for e in events if e["kind"] == "action" and e["phase"] == "end")
    assert first["data"]["outcome"] == "blocked" and first["data"]["walked_m"] == 0
    assert check.calls >= 1 and sim.x < 1.0


def test_the_action_budget_ends_a_walk_that_never_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(trip_module, "actions", lambda seed: iter(lambda: "turn_left", None))
    result, *_ = run(tmp_path, budgets=RandomWalkBudgets(max_actions=5))
    assert result["termination"] == "action_budget" and result["actions"] == ["turn_left"] * 5
    assert result["declared_arrival"] is False


def test_the_simulator_ending_the_episode_ends_the_trip_episode_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(trip_module, "actions", lambda seed: iter(lambda: "forward", None))
    result, *_ = run(tmp_path, params=FakeParams(ends_episode_at_m=3.0))
    assert result["termination"] == "episode_ended" and result["details"]["end_reason"] == "out_of_area"


def test_a_benchmark_cap_first_reached_at_a_capture_writes_its_limit_row(tmp_path):
    """The run ledger refuses the first capture (its wall cap passed): the trip ends execution_budget after a `limit`
    row naming the cap (mapnav_agent.loop.execute with the trip's log and ledger), the row before trip_end."""
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    now = [0.0]
    ledger = Ledger(BudgetLimits(max_wall_s=10.0), clock=lambda: now[0])
    adapter = FakeAdapter(ledger=ledger)
    now[0] = 11.0
    result = RandomWalkTrip(seed=SEED, executor=PointController(adapter, RuleBlockedCheck("stop"), WalkLimits()),
                            trip_dir=tmp_path / "trip", ledger=ledger).run()
    events = [json.loads(line) for line in (tmp_path / "trip" / "events.jsonl").read_text().splitlines()]
    assert result["termination"] == "execution_budget" and result["actions"] == []
    assert [e["kind"] for e in events] == ["trip_start", "limit", "trip_end"]
    assert events[1]["data"] == {"name": "max_wall_s", "value": 11.0, "limit": 10.0, "effect": "ended_trip"}
