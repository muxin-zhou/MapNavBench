"""What the runner's readers read of random_walk's events (mapnav_runner.supervise and the init gate, on the events its
real trip writes): it calls no model, so no event means a pending model call and every event gets the plain stall
limit; it never localizes, so in setting U the live init gate is never passed (the runner's METHOD_ENDED_BEFORE_INIT, a
failed init gate in the record: a random walk cannot succeed in U), and in setting K its start is given."""
import json

from mapnav_agent.testing.command_contract import check_arrival_event
from mapnav_runner import gate, scoring, supervise
from mapnav_toolkit.testing.siblings import sibling

from random_walk.cli import CONTRACT

from random_walk import trip as trip_module
from random_walk.trip import RandomWalkBudgets

_OFFLINE = sibling(__file__, "test_trip_offline")        # its offline trips (another suite has one too)
first_seed_with, run = _OFFLINE.first_seed_with, _OFFLINE.run


def test_no_event_is_a_pending_model_call_and_none_localizes(tmp_path):
    result, events, *_ = run(tmp_path)
    assert CONTRACT.pending_kinds == ()
    watcher = supervise.EventWatcher(tmp_path / "trip" / "events.jsonl")
    assert len(watcher.poll()) == len(events) and watcher.last_kind == "trip_end"
    for event in events:
        assert supervise.stall_limit_s(event["kind"], CONTRACT.pending_kinds, 1500.0) == supervise.WATCHDOG_STALL_S
    assert gate.first_localization(events) is None
    assert scoring.episode_status(gate=None) == "METHOD_ENDED_BEFORE_INIT"
    assert scoring.scoring_gate(None, "U")["pass"] is False
    assert scoring.scoring_gate(gate.k_gate(), "K")["pass"] is True


def test_its_trips_name_no_role_and_their_termination(tmp_path, monkeypatch):
    """What is random_walk's own in its rows (tier 1, tests/test_harness_conformance.py, checks the event format and the
    arrival contract of every harness's trips): trip_start names no role (it calls no model), a declared arrival's
    event names the trip's termination, and a trip that does not arrive declares none."""
    result, *_ = run(tmp_path, first_seed_with(lambda a: "stop" in a), name="stops")
    trip_dir = tmp_path / "stops"
    rows = [json.loads(line) for line in (trip_dir / "events.jsonl").read_text().splitlines()]
    assert rows[0]["kind"] == "trip_start" and rows[0]["data"]["roles"] == {} and rows[-1]["kind"] == "trip_end"
    assert result["declared_arrival"] and check_arrival_event(trip_dir)["data"]["termination"] == result["termination"]
    monkeypatch.setattr(trip_module, "actions", lambda seed: iter(lambda: "turn_left", None))
    ended, *_ = run(tmp_path, budgets=RandomWalkBudgets(max_actions=3), name="budget")
    assert not ended["declared_arrival"] and check_arrival_event(tmp_path / "budget") is None
