"""Every model call of a trip is charged on its run ledger (F1): a frontier ask through events.RecordedGateway, and a
decision-model call through loop.charge_model_call / record_model_call. The caps then count every call
(max_model_calls) and stop a trip BEFORE its next call once the priced calls' sum has reached max_cost_usd, with the
ledger's budget termination; an unpriced call is a recorded gap (calls_without_cost), never a stop."""
import time

import pytest

from mapnav_agent.events import EventLog, RecordedGateway
from mapnav_agent.gateways import GatewayError, GatewayReply, GatewayTurn
from mapnav_agent.loop import TripEnd, charge_model_call, record_model_call
from mapnav_toolkit.runtime import BudgetLimits, Ledger


class Gateway:
    """A frontier gateway stand-in: each ask answers with the next usage (an exception is raised instead)."""

    def __init__(self, usages):
        self.usages, self.asked = list(usages), 0

    def ask(self, turn):
        self.asked += 1
        usage = self.usages.pop(0)
        if isinstance(usage, BaseException):
            raise usage
        return GatewayReply(raw_text="ok", usage=usage, record_path=None)


def recorded(tmp_path, usages, **limits):
    ledger = Ledger(BudgetLimits(**limits), tmp_path / "ledger")
    gateway = Gateway(usages)
    events = EventLog(tmp_path / "events.jsonl", time.monotonic, harness="toy")
    return RecordedGateway(gateway, events, "navigator", sees=("request",), ledger=ledger), gateway, ledger


TURN = GatewayTurn(text="where now?", image_paths=(), channels=("request",))
PRICED = {"input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.4}


def test_frontier_calls_are_counted_and_priced_on_the_run_ledger(tmp_path):
    rec, gateway, ledger = recorded(tmp_path, [PRICED, PRICED])
    rec.ask(TURN)
    rec.ask(TURN)
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 2 and gateway.asked == 2
    assert summary["known_cost_usd"] == pytest.approx(0.8) and summary["calls_without_cost"] == 0
    assert summary["model_usage_by_stage"]["frontier:navigator"]["calls"] == 2


def test_a_call_its_declaration_refuses_is_never_charged(tmp_path):
    from mapnav_agent.channels import ChannelError
    rec, gateway, ledger = recorded(tmp_path, [PRICED])
    with pytest.raises(ChannelError):
        rec.ask(GatewayTurn(text="look", image_paths=(), channels=("map_image",)))
    assert gateway.asked == 0 and ledger.summary()["counts"].get("model_calls", 0) == 0


def test_max_model_calls_counts_frontier_calls_and_stops_before_the_next(tmp_path):
    rec, gateway, ledger = recorded(tmp_path, [PRICED, PRICED, PRICED], max_model_calls=2)
    rec.ask(TURN)
    rec.ask(TURN)
    with pytest.raises(TripEnd) as ended:
        rec.ask(TURN)
    assert ended.value.termination == "execution_budget" and "model_call_limit" in str(ended.value.details)
    assert gateway.asked == 2                                             # the third call was never sent


def test_the_cost_cap_stops_the_trip_before_the_next_call(tmp_path):
    """Two calls of $0.40 against a $0.80 cap: the second reaches it, so the third is refused before it is sent."""
    rec, gateway, ledger = recorded(tmp_path, [PRICED, PRICED, PRICED], max_cost_usd=0.8)
    rec.ask(TURN)
    rec.ask(TURN)                                                         # the reply of the call that reached it
    with pytest.raises(TripEnd) as ended:
        rec.ask(TURN)
    assert ended.value.termination == "execution_budget" and "cost_threshold" in str(ended.value.details)
    assert gateway.asked == 2


def _rows(folder):
    import json
    return [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("cap, limits, value, limit", [
    ("max_model_calls", {"max_model_calls": 2}, 2, 2),
    ("max_cost_usd", {"max_cost_usd": 0.8}, pytest.approx(0.8), 0.8)])
def test_a_cap_the_ledger_refuses_writes_its_limit_row_before_the_trip_ends(tmp_path, cap, limits, value, limit):
    """A gateway with an explicit run ledger: the call after the cap is refused before its start row, with a `limit`
    row (the cap, the ledger's value, the limit, ended_trip) and termination execution_budget (fix-c8's
    ended_by_limit over F1's charge)."""
    rec, gateway, ledger = recorded(tmp_path, [PRICED, PRICED, PRICED], **limits)
    rec.ask(TURN)
    rec.ask(TURN)
    with pytest.raises(TripEnd) as ended:
        rec.ask(TURN)
    assert ended.value.termination == "execution_budget" and gateway.asked == 2
    rows = _rows(tmp_path)
    limits_rows = [r for r in rows if r["kind"] == "limit"]
    assert [(r["data"]["name"], r["data"]["value"], r["data"]["limit"], r["data"]["effect"]) for r in limits_rows] \
        == [(cap, value, limit, "ended_trip")]
    assert rows[-1]["kind"] == "limit"                                    # no start row for the refused call
    assert sum(r["kind"] == "model_call" and r.get("phase") == "start" for r in rows) == 2


def test_an_unpriced_call_is_a_gap_never_a_stop(tmp_path):
    unpriced = {"input_tokens": 10, "output_tokens": 5, "cost_usd": None}
    rec, gateway, ledger = recorded(tmp_path, [unpriced, unpriced, PRICED], max_cost_usd=0.5)
    for _ in range(3):
        rec.ask(TURN)
    summary = ledger.summary()
    assert gateway.asked == 3 and summary["calls_without_cost"] == 2 and summary["known_cost_usd"] == pytest.approx(0.4)


def test_a_failed_frontier_call_is_counted_with_its_gap(tmp_path):
    rec, gateway, ledger = recorded(tmp_path, [GatewayError("the CLI timed out", kind="timeout"), PRICED])
    with pytest.raises(GatewayError):
        rec.ask(TURN)
    rec.ask(TURN)
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 2 and summary["counts"]["model_failures"] == 1
    assert summary["calls_without_cost"] == 1


def test_decision_model_calls_share_the_same_count_and_cost(tmp_path):
    """A decision-model call (hm_rd's step check, through the loop helpers) and a frontier call: one count, one sum."""
    rec, gateway, ledger = recorded(tmp_path, [PRICED, PRICED], max_model_calls=3)
    rec.ask(TURN)
    charge_model_call(ledger, "step_check")
    record_model_call(ledger, "step_check", {"input_tokens": 50, "output_tokens": 5}, elapsed_s=0.2)
    rec.ask(TURN)
    with pytest.raises(TripEnd):
        charge_model_call(ledger, "step_check")
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 3 and summary["calls_without_cost"] == 1
    assert charge_model_call(None, "step_check") is None and record_model_call(None, "step_check") is None


def test_a_failure_before_the_start_row_takes_the_charge_back(tmp_path):
    """Something raises between the charge and the model_call start row (here the event log's write of the start row;
    the stop id is read before the charge, for a cap's limit row): nothing was sent, the ledger takes the charge back
    (no open attempt, the count restored, a cancellation in its chain), and the next call is charged normally instead
    of failing with the ledger's ContractError."""
    rec, gateway, ledger = recorded(tmp_path, [PRICED, PRICED], max_model_calls=2)
    log = rec.events
    write = log.emit

    def broken(*args, **kwargs):
        raise RuntimeError("the event log is full")
    log.emit = broken
    with pytest.raises(RuntimeError, match="the event log is full"):
        rec.ask(TURN)
    log.emit = write
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 0 and summary["usage_pending"] == 0 and gateway.asked == 0
    assert [e["kind"] for e in ledger.events][-2:] == ["model_attempt_started", "model_attempt_cancelled"]
    rec.ask(TURN)
    rec.ask(TURN)                                       # both calls fit the cap of 2: the failed one was not counted
    assert ledger.summary()["counts"]["model_calls"] == 2 and gateway.asked == 2
    events = [line for line in (tmp_path / "events.jsonl").read_text().splitlines() if '"model_call"' in line]
    assert len(events) == 4                              # two answered calls; none for the one never sent


def test_the_run_ledger_is_named_by_every_caller():
    """A RecordedGateway is never built without saying which ledger charges it (None only for a trip under none)."""
    with pytest.raises(TypeError, match="ledger"):
        RecordedGateway(Gateway([]), None, "navigator", sees=())


class Clock:
    """A wall clock a test moves by hand."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize("cap, limits, act", [
    ("max_wall_s", {"max_wall_s": 10.0}, "capture"),
    ("max_walk_m", {"max_distance_m": 1.0}, "leg")])
def test_a_cap_first_reached_at_an_executor_call_writes_its_limit_row(tmp_path, cap, limits, act):
    """loop.execute with the trip's event log and run ledger: a benchmark cap the ledger first refuses at a capture
    (the wall clock passed) or after a leg (the walk passed) writes its `limit` row, at the stop given, before the
    trip ends with the harness's budget termination; without the log the trip ends the same way with no row (an
    offline executor's)."""
    from mapnav_agent.loop import execute
    from mapnav_toolkit.controller import LegSpec, PointController, WalkLimits
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    from mapnav_toolkit.testing.fake_world import FakeAdapter
    for with_log in (True, False):
        folder = tmp_path / str(with_log)
        folder.mkdir()
        clock = Clock()
        ledger = Ledger(BudgetLimits(**limits), clock=clock)
        controller = PointController(FakeAdapter(ledger=ledger), RuleBlockedCheck("stop"), WalkLimits())
        events = EventLog(folder / "events.jsonl", time.monotonic, harness="toy")
        events.emit("trip_start", None, harness="toy")
        log = dict(events=events, ledger=ledger, stop_id=lambda: 7) if with_log else {}
        observation = execute(controller.capture, **log)
        if act == "capture":
            clock.now = 11.0
            call, args = controller.capture, ()
        else:
            leg = LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0, cap_m=4.0,
                          expected_end_view="", runner_up_cue=None, route_text="")
            call, args = controller.run_leg, (leg, observation)
        with pytest.raises(TripEnd) as ended:
            execute(call, *args, budget_termination="toy_budget", **log)
        events.close()
        assert ended.value.termination == "toy_budget"
        rows = [r for r in _rows(folder) if r["kind"] == "limit"]
        if not with_log:
            assert rows == []
            continue
        assert len(rows) == 1 and rows[0]["stop_id"] == 7 and rows[0]["data"]["name"] == cap
        assert rows[0]["data"]["effect"] == "ended_trip" and rows[0]["data"]["limit"] == list(limits.values())[0]


def test_a_failure_offering_the_tools_leaves_no_open_start_row_and_no_charge(tmp_path):
    """The offered tools' schemas are handed to the gateway inside the guarded ask: an exception there answers the
    model_call start with its end row and takes the charge back (before: an open start row and a charge left)."""
    rec, gateway, ledger = recorded(tmp_path, [PRICED])

    def broken(schemas):
        raise RuntimeError("no schemas today")
    gateway.offer_tools = broken
    rec.events.trip_start = {"tools": []}
    with pytest.raises(RuntimeError, match="no schemas today"):
        rec.ask(TURN)
    import json as _json
    rows = [_json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [r["data"].get("phase") or r.get("phase") for r in rows if r["kind"] == "model_call"] == ["start", "end"]
    assert ledger.summary()["counts"].get("model_calls", 0) == 0 and ledger.summary()["usage_pending"] == 0
    assert gateway.asked == 0


def test_a_call_refused_before_sending_is_not_charged_or_counted_as_a_call(tmp_path):
    """A gateway's pre-send refusal (GatewayError.sent False, no call record): the run ledger takes its charge back,
    so max_model_calls never counts it, and usage_totals counts it as calls_not_sent, not as a call or an error."""
    from mapnav_agent.events import trip_usage
    from mapnav_agent.testing.gateways import ScriptedGateway
    ledger = Ledger(BudgetLimits(max_model_calls=2), tmp_path / "ledger")
    events = EventLog(tmp_path / "events.jsonl", time.monotonic, harness="toy")
    inner = ScriptedGateway(trip_dir=tmp_path / "trip", replies=["one", "two"], refuse_before_sending=(2,))
    rec = RecordedGateway(inner, events, "navigator", sees=("request",), ledger=ledger)
    inner.start_trip("static", [], channels=("request",))
    rec.ask(TURN)
    with pytest.raises(GatewayError) as refused:
        rec.ask(TURN)
    assert refused.value.sent is False and refused.value.record_path is None
    rec.ask(TURN)                                    # the cap of 2 still has room: the refused attempt was not charged
    totals = trip_usage({"navigator": rec})["navigator"]
    assert (totals["calls"], totals["errors"], totals["calls_not_sent"]) == (2, 0, 1)
    assert ledger.summary()["counts"]["model_calls"] == 2 and len(list(inner.calls_dir.iterdir())) == 2
