"""What the three trips share (mapnav_agent.loop, mapnav_agent.protocol): TripEnd, the terminations of a failed trip,
the executor step, the retried model call, the reading of what ended a trip's loop, the result file and the one arrival
event of a declared arrival."""
import json
import re

import pytest

from mapnav_eval.sim.api import EpisodeEnded
from mapnav_toolkit.blocked_check import BlockedCheck
from mapnav_toolkit.controller import LegSpec, PointController, WalkLimits
from mapnav_agent.gateways import IMAGE_BOUND_KIND, REFUSAL_KIND, GatewayError
from mapnav_toolkit.runtime import BudgetExceeded
from mapnav_toolkit.testing.fake_world import FakeAdapter, FakeParams
from mapnav_agent.events import ARRIVAL_DECLARED as EVENTS_ARRIVAL_DECLARED, EventLog
from mapnav_agent.loop import TRIP_ENDINGS, TripEnd, call_model, execute, trip_ending, write_result
from mapnav_agent.protocol import (ARRIVAL_DECLARED, EPISODE_ENDED, ERROR, ERROR_TERMINATIONS, EXECUTION_ERROR,
                                   GATEWAY_ERROR, INTERRUPTED, RESULT_FILE)
from mapnav_agent.testing.command_contract import check_arrival_event


def test_trip_end_passes_through_a_components_exception_handler():
    def component(callback):
        try:
            callback()
        except Exception:  # noqa: BLE001 - the component's own handler
            return "swallowed"

    def callback():
        raise TripEnd("budget_navigator_calls", calls=3)
    with pytest.raises(TripEnd) as end:
        component(callback)
    assert (end.value.termination, end.value.details) == ("budget_navigator_calls", {"calls": 3})


def test_the_executor_step_ends_the_trip_by_the_exceptions_type():
    assert execute(lambda a, b: a + b, 1, 2) == 3

    def refused():
        raise BudgetExceeded("action_limit")
    with pytest.raises(TripEnd) as end:
        execute(refused)
    error = end.value.details["error"]
    assert end.value.termination == "execution_budget" and error["type"] == "BudgetExceeded"
    assert "action_limit" in error["message"] and "Traceback" in error["traceback"]
    with pytest.raises(TripEnd) as end:                           # a design's own label and error fields
        execute(refused, budget_termination="budget_ledger", describe=lambda exc: {"kind": "k"})
    assert end.value.termination == "budget_ledger" and set(end.value.details["error"]) == {"kind", "traceback"}

    named = type("BudgetExceeded", (RuntimeError,), {})          # the name alone is not the ledger's refusal
    with pytest.raises(TripEnd) as end:
        execute(lambda: (_ for _ in ()).throw(named("x")))
    assert end.value.termination == "execution_error"

    def interrupted():
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        execute(interrupted)


def test_the_simulator_ending_the_episode_mid_walk_ends_the_trip_episode_ended():
    """Owner decision J3 (2026-10-21): the simulator ends the episode in the middle of a leg (the fake world's
    out-of-area end, raised as the simulator raises it, through the shared adapter and the point controller). The
    executor step ends the trip EPISODE_ENDED, never EXECUTION_ERROR, with the simulator's end reason, rescues and info
    in the details, no declared arrival; it is not an error termination. The trip ends at this first raise: the
    simulator raises again at every later call, and the shared run ledger refuses the next action anyway (the failed
    walk's displacement is unknown)."""
    adapter = FakeAdapter([], params=FakeParams(ends_episode_at_m=3.0))
    point = PointController(adapter, BlockedCheck("jev-test", transport=lambda body: pytest.fail("no Jev call")),
                            WalkLimits())
    leg = LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0, cap_m=6.0,
                  expected_end_view="", runner_up_cue=None, route_text="")
    with pytest.raises(TripEnd) as end:
        execute(point.run_leg, leg, point.capture())
    termination, details, declared = trip_ending(raised(end.value))
    assert termination == EPISODE_ENDED == "episode_ended" and declared is False
    assert EPISODE_ENDED not in ERROR_TERMINATIONS and EPISODE_ENDED != INTERRUPTED
    assert set(details) == {"end_reason", "rescues", "info"} and "error" not in details
    assert (details["end_reason"], details["rescues"], set(details["info"])) == ("out_of_area", 0, {"t", "rescues"})
    assert details["info"]["t"] == pytest.approx(3.0 / FakeParams().walk_speed_m_s)
    assert adapter.sim.x == pytest.approx(3.0) and adapter.sim.end_reason == "out_of_area"   # stopped mid-leg
    with pytest.raises(EpisodeEnded) as again:
        adapter.sim.capture_views()
    assert again.value.end_reason == "out_of_area"


@pytest.mark.parametrize("reason", ["rescue_limit", "budget:walk_m", "budget:sim_time"])
def test_every_end_reason_of_the_simulator_ends_the_trip_episode_ended(reason):
    def ended():
        raise EpisodeEnded(reason, 3, {"t": 41.2, "during": "walk"})
    with pytest.raises(TripEnd) as end:
        execute(ended, budget_termination="budget_ledger")
    assert end.value.termination == EPISODE_ENDED
    assert end.value.details == {"end_reason": reason, "rescues": 3,
                                 "info": {"t": 41.2, "during": "walk", "rescues": 3}}


def test_only_the_simulator_s_own_episode_end_is_episode_ended():
    """As mapnav_eval's failure classifier matches it: its exact class. A harness's own subclass, or a class of that
    name, is an executor failure (EXECUTION_ERROR)."""
    class HarnessOwn(EpisodeEnded):
        pass
    named = type("EpisodeEnded", (RuntimeError,), {"end_reason": "out_of_area", "rescues": 0, "info": {}})
    for exc in (HarnessOwn("out_of_area"), named("out_of_area")):
        with pytest.raises(TripEnd) as end:
            execute(lambda: (_ for _ in ()).throw(exc))
        assert end.value.termination == EXECUTION_ERROR and end.value.details["error"]["type"] == type(exc).__name__


def test_the_result_file(tmp_path):
    emitted = []
    write_result(tmp_path, {"termination": "max_stops"}, emit=lambda *a, **kw: emitted.append((a, kw)))
    assert RESULT_FILE == "result.json"
    assert json.loads((tmp_path / "result.json").read_text()) == {"termination": "max_stops"} and emitted == []


def _ended(tmp_path, exc):
    """A trip's end as the harnesses write it: trip_ending, write_result with the event log's emit, then trip_end."""
    log = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="hmx")
    termination, details, declared = trip_ending(exc)
    details["close_errors"] = [{"type": "OSError", "message": "a gateway did not close"}]
    result = {"declared_arrival": declared, "termination": termination, "details": details}
    write_result(tmp_path, result, emit=log.emit)
    log.emit("trip_end", None, termination=termination)
    log.close()
    return [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]


def test_a_declared_arrival_writes_one_arrival_event_with_its_evidence(tmp_path):
    """The shared kind (protocol's, re-exported by the event log), the termination, the node, the stop and the evidence
    from the TripEnd's details, the rest of them as details (closing errors left out), before the result file."""
    assert ARRIVAL_DECLARED == EVENTS_ARRIVAL_DECLARED == "arrival_declared"
    events = _ended(tmp_path, TripEnd("arrival_confirmed", declared=True, node="n7", stop_id=4,
                                      evidence="the shelter's red roof", view_id="front_b000"))
    assert [e["kind"] for e in events] == [ARRIVAL_DECLARED, "trip_end"]
    assert (events[0]["stop_id"], events[0]["data"]) == (4, {"termination": "arrival_confirmed", "node": "n7",
                                                              "evidence": "the shelter's red roof",
                                                              "details": {"view_id": "front_b000"}})
    assert check_arrival_event(tmp_path) == events[0]
    (tmp_path / "bare").mkdir()                                  # hm4's details: its arrival claim alone
    bare = _ended(tmp_path / "bare", TripEnd("arrival_declared", declared=True, arrival={"goal_node": "bus_stop"}))
    assert bare[0]["data"] == {"termination": "arrival_declared", "node": None, "evidence": None,
                               "details": {"arrival": {"goal_node": "bus_stop"}}} and bare[0]["stop_id"] is None


@pytest.mark.parametrize("exc", [TripEnd("max_stops", node="n7"), TripEnd(EPISODE_ENDED, end_reason="out_of_area"),
                                 KeyboardInterrupt(), RuntimeError("a bug")])
def test_a_trip_without_a_declared_arrival_writes_no_arrival_event(tmp_path, exc):
    events = _ended(tmp_path, exc)
    assert [e["kind"] for e in events] == ["trip_end"] and check_arrival_event(tmp_path) is None


def test_the_arrival_check_fails_a_trip_that_breaks_the_contract(tmp_path):
    """The shared check every harness's suite runs on its real trips: a declared arrival without its event, an event
    without a declared arrival, two events for one arrival, an event of another termination."""
    def records(name, declared, kinds, termination="arrival_confirmed"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / RESULT_FILE).write_text(json.dumps({"declared_arrival": declared, "termination": termination}))
        (folder / "events.jsonl").write_text("".join(
            json.dumps({"kind": k, "data": {"termination": "arrival_confirmed"}}) + "\n" for k in kinds))
        return folder
    for name, declared, kinds, words in (
            ("silent", True, ["trip_end"], "0 arrival_declared event(s) for one declared arrival"),
            ("unasked", False, [ARRIVAL_DECLARED, "trip_end"], "1 arrival_declared event(s) without"),
            ("twice", True, [ARRIVAL_DECLARED, ARRIVAL_DECLARED, "trip_end"], "2 arrival_declared event(s) for one"),
            ("after", True, ["trip_end", ARRIVAL_DECLARED], "before the trip's end")):
        with pytest.raises(AssertionError, match=re.escape(words)):
            check_arrival_event(records(name, declared, kinds))
    with pytest.raises(AssertionError):
        check_arrival_event(records("other", True, [ARRIVAL_DECLARED, "trip_end"], termination="arrival_declared"))


def test_the_terminations_of_a_failed_trip():
    assert (ERROR, GATEWAY_ERROR, EXECUTION_ERROR, INTERRUPTED) == ("error", "gateway_error", "execution_error",
                                                                   "interrupted")
    assert ERROR_TERMINATIONS == (ERROR, GATEWAY_ERROR, EXECUTION_ERROR)    # an interruption is not one of them


class Calls:
    """A model call that fails with the scripted exceptions first, then answers; and the failures it was told of."""

    def __init__(self, *failures):
        self.failures, self.attempts, self.told = list(failures), 0, []

    def __call__(self):
        self.attempts += 1
        if self.failures:
            raise self.failures.pop(0)
        return "the reply"

    def on_failure(self, exc, failure):
        self.told.append((exc, failure))


def test_a_model_call_is_made_again_after_a_gateway_error():
    calls = Calls(GatewayError("the CLI timed out", kind="timeout", record_path="calls/0001"))
    assert call_model(calls, retries=1, on_failure=calls.on_failure) == "the reply" and calls.attempts == 2
    (exc, failure), = calls.told
    assert isinstance(exc, GatewayError) and list(failure) == ["attempt", "final", "traceback", "type", "message",
                                                               "kind", "record_path"]
    assert (failure["attempt"], failure["final"], failure["type"], failure["kind"]) == (0, False, "GatewayError",
                                                                                         "timeout")
    assert failure["record_path"] == "calls/0001" and "the CLI timed out" in failure["message"]
    assert "Traceback" in failure["traceback"] and "the CLI timed out" in failure["traceback"]


def test_the_last_failed_attempt_ends_the_trip_gateway_error():
    calls = Calls(GatewayError("down", kind="exit"), GatewayError("down again", kind="exit", record_path="calls/2"))
    with pytest.raises(TripEnd) as end:
        call_model(calls, retries=1, on_failure=calls.on_failure, details={"where": "walker"})
    assert end.value.termination == GATEWAY_ERROR and calls.attempts == 2
    assert end.value.details == {"where": "walker", "error": {"type": "GatewayError", "message": "down again (record: "
                                                              "calls/2)", "kind": "exit", "record_path": "calls/2"}}
    assert [(f["attempt"], f["final"]) for _, f in calls.told] == [(0, False), (1, True)]
    calls = Calls(GatewayError("down", kind="exit"))                        # no retries: the first failure ends it
    with pytest.raises(TripEnd) as end:
        call_model(calls, retries=0, on_failure=calls.on_failure)
    assert end.value.termination == GATEWAY_ERROR and calls.attempts == 1 and calls.told[0][1]["final"] is True
    assert set(end.value.details) == {"error"}
    with pytest.raises(ValueError):
        call_model(calls, retries=-1, on_failure=calls.on_failure)


def test_a_call_refused_for_the_image_bound_is_not_made_again():
    """The refusal comes before any CLI runs and would come again: the first one ends the trip, with its kind and its
    message (the bytes) in the details."""
    refused = GatewayError("refused before the CLI ran: ... past its bound of 18000000", kind=IMAGE_BOUND_KIND)
    calls = Calls(refused, GatewayError("never reached", kind="exit"))
    with pytest.raises(TripEnd) as end:
        call_model(calls, retries=1, on_failure=calls.on_failure, details={"where": "navigator"})
    assert end.value.termination == GATEWAY_ERROR and calls.attempts == 1
    assert [(f["attempt"], f["final"], f["kind"], f["record_path"]) for _, f in calls.told] == [
        (0, True, "image_bound", None)]
    assert end.value.details == {"where": "navigator", "error": {"type": "GatewayError", "message": str(refused),
                                                                 "kind": "image_bound", "record_path": None}}


def test_a_call_the_provider_refused_is_not_made_again():
    """A refusal by the model's provider (REFUSAL_KIND: its usage policy) would come again for the same text, and a
    retry would pay for the whole prompt in a new session: the first one ends the trip, as an image-bound refusal does."""
    refused = GatewayError("CLI reported failure: ... (refusal category: reasoning_extraction)", kind=REFUSAL_KIND,
                           record_path="calls/0001")
    calls = Calls(refused, GatewayError("never reached", kind="exit"))
    with pytest.raises(TripEnd) as end:
        call_model(calls, retries=1, on_failure=calls.on_failure)
    assert end.value.termination == GATEWAY_ERROR and calls.attempts == 1
    assert [(f["attempt"], f["final"], f["kind"]) for _, f in calls.told] == [(0, True, "refusal")]


@pytest.mark.parametrize("failure", [RuntimeError("a bug"), type("GatewayError", (RuntimeError,), {})("named alike"),
                                     KeyboardInterrupt(), TripEnd("budget_navigator_calls")])
def test_only_a_gateway_error_is_retried(failure):
    """Anything but a GatewayError (a class of that name included) passes at once: no retry, no failure recorded."""
    calls = Calls(failure)
    with pytest.raises(type(failure)):
        call_model(calls, retries=3, on_failure=calls.on_failure)
    assert calls.attempts == 1 and calls.told == []


def raised(exc):
    """The exception as a trip's outer handler catches it (with its traceback)."""
    try:
        raise exc
    except TRIP_ENDINGS as caught:
        return caught


def test_what_ended_a_trip_s_loop():
    end = TripEnd("arrival_confirmed", declared=True, node="g1")
    assert trip_ending(raised(end)) == ("arrival_confirmed", {"node": "g1"}, True)
    assert end.details == {"declared": True, "node": "g1"}                  # the TripEnd itself is left as it was
    assert trip_ending(raised(TripEnd("budget_steps", steps=4))) == ("budget_steps", {"steps": 4}, False)
    assert trip_ending(raised(KeyboardInterrupt())) == (INTERRUPTED, {}, False)
    termination, details, declared = trip_ending(raised(GatewayError("rollover() before start_trip()", kind="state")))
    assert (termination, declared, set(details["error"])) == (GATEWAY_ERROR, False, {"type", "message", "traceback"})
    assert details["error"]["type"] == "GatewayError" and "raise exc" in details["error"]["traceback"]
    termination, details, _ = trip_ending(raised(ValueError("a bug")))
    assert termination == ERROR and details["error"]["message"] == "a bug"
    assert "ValueError" in details["error"]["traceback"]
    named = type("GatewayError", (RuntimeError,), {})                       # the name alone is not a gateway error
    assert trip_ending(raised(named("x")))[0] == ERROR
    described = trip_ending(raised(ValueError("a bug")), describe=lambda exc: {"kind": None})[1]
    assert set(described["error"]) == {"kind", "traceback"}                 # a design's own error fields


def test_a_trip_s_outer_handler_lets_system_exit_pass():
    assert not isinstance(SystemExit(), TRIP_ENDINGS) and isinstance(TripEnd("x"), TRIP_ENDINGS)
