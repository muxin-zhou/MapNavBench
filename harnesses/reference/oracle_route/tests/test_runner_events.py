"""What the runner's watchdog reads of oracle_route's events (mapnav_runner.supervise, on the events its real trip
writes): it calls no model, so no event means a pending model call and every event gets the plain stall limit; its
start is given (a labelled oracle row), so the runner judges no live init gate."""
import json

from mapnav_agent.testing.command_contract import check_arrival_event
from mapnav_runner import gate, scoring, supervise
from mapnav_toolkit.testing.siblings import sibling

from oracle_route.cli import CONTRACT

run = sibling(__file__, "test_trip_offline").run          # its offline trips (another suite has one too)


def test_no_event_is_a_pending_model_call(tmp_path):
    result, events, *_ = run(tmp_path, [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0)], (20.0, 12.0))
    assert result["declared_arrival"] and CONTRACT.pending_kinds == ()
    watcher = supervise.EventWatcher(tmp_path / "trip" / "events.jsonl")
    assert len(watcher.poll()) == len(events) and watcher.last_kind == "trip_end"
    for event in events:
        assert supervise.stall_limit_s(event["kind"], CONTRACT.pending_kinds, 1500.0) == supervise.WATCHDOG_STALL_S
    assert gate.first_localization(events) is None             # no localization: nothing for a live gate to judge


def test_its_trips_name_no_role_and_their_termination(tmp_path):
    """What is oracle_route's own in its rows (tier 1, tests/test_harness_conformance.py, checks the event format and the
    arrival contract of every harness's trips): trip_start names no role (it calls no model), a declared arrival's
    event names the trip's termination, and a trip that does not arrive declares none."""
    result, *_ = run(tmp_path / "a", [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0)], (20.0, 12.0))
    trip_dir = tmp_path / "a" / "trip"
    rows = [json.loads(line) for line in (trip_dir / "events.jsonl").read_text().splitlines()]
    assert rows[0]["kind"] == "trip_start" and rows[0]["data"]["roles"] == {} and rows[-1]["kind"] == "trip_end"
    assert result["declared_arrival"] and check_arrival_event(trip_dir)["data"]["termination"] == result["termination"]
    ended, *_ = run(tmp_path / "b", [(0.0, 0.0), (10.0, 0.0)], (10.0, 8.0))
    assert not ended["declared_arrival"] and check_arrival_event(tmp_path / "b" / "trip") is None
