"""The model's actions as registry tools (mapnav_agent.actions over mapnav_agent.tools): walk, turn, look,
declare_arrival and note, served on the CPU stand-in (the toolkit's box world behind the real adapter and the shared
point controller): their input checks and typed results, their tool_call / tool_result rows with the effect, the
call-order rules binding to them (a gate refusal is a typed result the model reads), the trip's end on
declare_arrival, the run ledger's caps and the simulator's end of the episode while acting, the handler check, a
whole trip driven only by tools (mapnav_agent.testing.tool_agent), and step, the registry's move tool a harness serves
over these action tools (mip_nav's env), with its rows, a gate over it and a cap reached while it runs."""
import json
from pathlib import Path

import pytest

from mapnav_agent.actions import DECLARED_ARRIVAL, ActionTools, ToolCalls
from mapnav_agent.events import EventLog, trip_start_data
from mapnav_agent.testing import tool_agent
from mapnav_agent.loop import TripEnd
from mapnav_agent.rules import ChallengeGate, Rules
from mapnav_agent.testing.event_schema import assert_valid_events
from mapnav_agent.testing.gateways import ScriptedGateway
from mapnav_agent.testing.tool_agent import ACTIONS, ToolDrivenTrip, UnusableCall, read_call
from mapnav_agent.tools import (BAD_TARGET, BUDGET, END_TRIP, GATE, MOVE, OK, READ, REFUSED, REGISTRY, TRIP_ENDED,
                                UNKNOWN_VIEW, Answer, ToolRequest)
from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.controller import PointController, WalkLimits
from mapnav_toolkit.runtime import BudgetLimits, Ledger
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter, FakeParams

# The arrival rule of the review's example (§1.1.5, SuperNav's audited close): declare_arrival needs a fresh confirming
# look, and a walk or a turn since the look voids it.
ARRIVAL_RULES = Rules(harness="tool_agent", actions=("look", "walk", "turn", "note", "declare_arrival"), gates=(
    ChallengeGate(rule="arrival_needs_fresh_look", action="declare_arrival", confirm="look", void_on=("walk", "turn"),
                  words={"challenge_missing": "look around first: {action} needs a {confirm} since the last move",
                         "challenge_voided": "the {voided_by} since your last {confirm} voided it: look again"}),))


def world(tmp_path, boxes=(), ledger=None, params=None):
    adapter = FakeAdapter(boxes, ledger=ledger, params=params)
    return adapter, PointController(adapter, RuleBlockedCheck("stop"), WalkLimits(step_m=1.0))


def server(tmp_path, controller, *, rules=None, ledger=None):
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="tool_agent")
    events.emit("trip_start", None, **trip_start_data(harness="tool_agent", setting="K", roles={}, tools={},
                                                      prompt_dir=Path(tool_agent.__file__).parent, version="0"))
    handler = ActionTools(controller, trip_dir=tmp_path, events=events, ledger=ledger, stop_id=3)
    return ToolCalls(ACTIONS, handler, events, stop_id=3, order=None if rules is None else rules.start()), events


def rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]


def read(obj):
    return read_call(json.dumps(obj))


def test_each_action_tool_has_its_effect_and_a_call_holds_to_its_schema():
    """The test agent reads each reply as one structured tool call, checked against the tool's JSON Schema from the
    registry (no reply text is searched for a call, fw-1)."""
    assert [(s.name, s.effect) for s in ACTIONS.specs] == [("look", READ), ("walk", MOVE), ("turn", MOVE),
                                                            ("note", READ), ("declare_arrival", END_TRIP)]
    assert read({"tool": "walk", "bearing_deg": -30, "cap_m": 4}) == ToolRequest("walk", {"bearing_deg": -30, "cap_m": 4})
    assert read({"tool": "walk", "view_id": "front_b000", "pixel": [10, 20], "cap_m": 2}).get("pixel") == [10, 20]
    assert read({"tool": "turn", "degrees": -90}).args["degrees"] == -90
    assert read({"tool": "declare_arrival", "evidence": "the cafe door", "node": None}).args["evidence"] == "the cafe door"
    for obj, problems in [
            ({"tool": "walk", "bearing_deg": 200, "cap_m": 0},
             ["bearing_deg: 200 is greater than the maximum of 180",
              "cap_m: 0 is less than or equal to the minimum of 0"]),
            ({"tool": "walk", "bearing_deg": 0}, ["call: 'cap_m' is a required property"]),
            ({"tool": "turn", "degrees": 0}, ["degrees: 0 should not be valid under {'const': 0}"]),
            ({"tool": "declare_arrival", "evidence": ""}, ["evidence: '' does not match '\\\\S'"]),
            ({"tool": "note", "text": "x" * 1001}, [f"text: {'x' * 1001!r} is too long"]),
            ({"tool": "look", "views": 4}, ["views: not an argument of look"]),
            ({"tool": "fly"}, ["tool: 'fly' is not one of look, walk, turn, note, declare_arrival"]),
            ({"tool": "walk", "cap_m": 2}, ["bearing_deg: give a bearing (degrees) or a view_id with a pixel"]),
            ({"tool": "walk", "bearing_deg": 10, "view_id": "front_b000", "pixel": [1, 2], "cap_m": 2},
             ["bearing_deg: give a bearing or a view_id with a pixel, not both"]),
            ({"tool": "walk", "view_id": "front_b000", "cap_m": 2}, ["view_id: must come with pixel"]),
            ({"tool": "walk", "pixel": [1, 2], "cap_m": 2}, ["pixel: must come with view_id"])]:
        with pytest.raises(UnusableCall) as err:
            read(obj)
        assert list(err.value.problems) == problems, obj
    for text in ('walking now {"tool": "look"}', "[]", '{"tool": "walk", "bearing_deg": 0, "cap_m": NaN}',
                 '{"tool": "turn", "degrees": Infinity}', '{"tool": "walk", "bearing_deg": -Infinity, "cap_m": 1}',
                 '{"tool": "walk", "bearing_deg": 0, "cap_m": 1e999}'):
        with pytest.raises(UnusableCall) as err:
            read_call(text)
        assert err.value.problems in (("the reply is not one JSON object",), ("tool: None is not one of look, walk, "
                                                                               "turn, note, declare_arrival",))


def test_look_walk_turn_and_note_move_the_robot_through_the_controller_and_write_their_rows(tmp_path):
    adapter, controller = world(tmp_path)
    calls, events = server(tmp_path, controller)
    look = calls.call(ToolRequest("look"))
    assert look.status == OK and len(look.images) == 4 and all((tmp_path / "looks" / "L1").glob("*.png"))
    assert look.text.splitlines()[0] == "look L1: 4 views" and "front_b000 (ahead)" in look.text
    walked = calls.call(ToolRequest("walk", {"bearing_deg": 0.0, "cap_m": 3.0}))
    assert walked.status == OK and walked.value["outcome"] == "cap_reached" and walked.images == ()
    assert adapter.sim.x == pytest.approx(3.0) and walked.text == "walked 3.0 m of at most 3 m; the leg ended cap_reached"
    turned = calls.call(ToolRequest("turn", {"degrees": 90.0}))
    assert turned.value["turned_deg"] == pytest.approx(90.0) and turned.text.startswith("turned 90 degrees clockwise")
    noted = calls.call(ToolRequest("note", {"text": "past the first box"}))
    assert noted.text == "note kept (1 kept)" and calls.handler.notes == ["past the first box"]
    events.close()
    out = rows(tmp_path)
    tool_calls = [r for r in out if r["kind"] == "tool_call"]
    assert [(r["data"]["tool"], r["data"]["effect"], r["stop_id"]) for r in tool_calls] == [
        ("look", "read", 3), ("walk", "move", 3), ("turn", "move", 3), ("note", "read", 3)]
    assert tool_calls[1]["data"]["args"] == {"bearing_deg": 0.0, "view_id": None, "pixel": None, "cap_m": 3.0,
                                             "reason": ""}
    assert tool_calls[3]["data"]["args"]["text"] == "past the first box"          # the note is recorded
    results = [r for r in out if r["kind"] == "tool_result"]
    assert [r["cause"] for r in results] == [r["seq"] for r in tool_calls]
    assert results[0]["data"]["images"] == list(look.images) and results[0]["x"]["image_bytes"] == look.image_bytes
    assert results[1]["x"]["value"]["walked_m"] == pytest.approx(3.0)                 # the value is on the row
    assert results[2]["x"]["value"]["turned_deg"] == pytest.approx(90.0)
    assert [v["view_id"] for v in results[0]["x"]["value"]["views"]] == [v["view_id"] for v in look.value["views"]]
    assert_valid_events(out, "tool_agent")


def test_a_pixel_walk_is_grounded_in_the_last_look_and_refused_after_a_move(tmp_path):
    adapter, controller = world(tmp_path)
    calls, _ = server(tmp_path, controller)
    early = calls.call(ToolRequest("walk", {"view_id": "front_b000", "pixel": (48.0, 40.0), "cap_m": 2.0}))
    assert (early.status, early.code) == (REFUSED, UNKNOWN_VIEW) and early.text.startswith("walk error: ")
    calls.call(ToolRequest("look"))
    unknown = calls.call(ToolRequest("walk", {"view_id": "up_b000", "pixel": (1.0, 1.0), "cap_m": 2.0}))
    assert unknown.code == UNKNOWN_VIEW and "front_b000" in unknown.text
    bad = calls.call(ToolRequest("walk", {"view_id": "front_b000", "pixel": (500.0, 500.0), "cap_m": 2.0}))
    assert (bad.status, bad.code) == (REFUSED, BAD_TARGET) and adapter.sim.x == 0.0
    ground = calls.call(ToolRequest("walk", {"view_id": "front_b000", "pixel": (48.0, 40.0), "cap_m": 2.0}))
    assert ground.ok and adapter.sim.x > 0.5
    again = calls.call(ToolRequest("walk", {"view_id": "front_b000", "pixel": (48.0, 40.0), "cap_m": 2.0}))
    assert again.code == UNKNOWN_VIEW and "moved" in again.text


def test_declare_arrival_ends_the_trip_with_its_evidence(tmp_path):
    _, controller = world(tmp_path)
    calls, events = server(tmp_path, controller)
    with pytest.raises(TripEnd) as ended:
        calls.call(ToolRequest("declare_arrival", {"evidence": "the red door is ahead", "node": "n4"}))
    end = ended.value
    assert end.termination == DECLARED_ARRIVAL and end.details["declared"] is True
    assert (end.details["node"], end.details["evidence"], end.details["stop_id"]) == ("n4", "the red door is ahead", 3)
    events.close()
    assert [r["kind"] for r in rows(tmp_path)][-2:] == ["tool_call", "tool_result"]


def test_a_gate_refuses_an_early_arrival_as_a_typed_result_the_model_reads(tmp_path):
    """ChallengeGate(declare_arrival, confirm=look, void_on=walk/turn): an arrival with no look is refused (gate,
    challenge_missing), one after a look and a walk is refused (challenge_voided), one right after a look ends the
    trip; a refused call is not served and changes nothing; the verdict is on the result row."""
    _, controller = world(tmp_path)
    calls, events = server(tmp_path, controller, rules=ARRIVAL_RULES)
    arrive = ToolRequest("declare_arrival", {"evidence": "I think so"})
    first = calls.call(arrive)
    assert (first.status, first.code) == (REFUSED, GATE)
    assert first.text == "declare_arrival error: look around first: declare_arrival needs a look since the last move"
    assert first.problems == ("arrival_needs_fresh_look: challenge_missing",)
    calls.call(ToolRequest("look"))
    calls.call(ToolRequest("walk", {"bearing_deg": 0.0, "cap_m": 1.0}))
    voided = calls.call(arrive)
    assert voided.code == GATE and voided.problems == ("arrival_needs_fresh_look: challenge_voided",)
    assert voided.text.endswith("the walk since your last look voided it: look again")
    calls.call(ToolRequest("look"))
    with pytest.raises(TripEnd):
        calls.call(arrive)
    events.close()
    out = rows(tmp_path)
    gated = [r for r in out if r["kind"] == "tool_result" and r["data"]["code"] == GATE]
    assert [g["x"]["verdict"]["refusals"][0]["code"] for g in gated] == ["challenge_missing", "challenge_voided"]
    assert calls.order.history == ["look", "walk", "look", "declare_arrival"]
    assert_valid_events(out, "tool_agent")


@pytest.mark.parametrize("what", ["cap", "episode"])
def test_a_cap_or_the_simulator_ending_the_episode_while_acting_ends_the_trip(tmp_path, what):
    """A walk the run ledger refuses (its walk cap) writes the cap's limit row, then a failed tool_result (budget),
    and ends the trip with the budget termination; a walk the simulator ends writes a failed tool_result
    (trip_ended) and ends the trip episode_ended."""
    ledger = Ledger(BudgetLimits(max_distance_m=2.0)) if what == "cap" else None
    params = FakeParams(ends_episode_at_m=1.5) if what == "episode" else None
    adapter, controller = world(tmp_path, ledger=ledger, params=params)
    calls, events = server(tmp_path, controller, ledger=adapter.ledger)
    with pytest.raises(TripEnd) as ended:
        calls.call(ToolRequest("walk", {"bearing_deg": 0.0, "cap_m": 5.0}))
    events.close()
    out = rows(tmp_path)
    last = out[-1]
    assert last["kind"] == "tool_result" and last["data"]["status"] == "failed"
    if what == "cap":
        assert ended.value.termination == "execution_budget" and last["data"]["code"] == BUDGET
        assert out[-2]["kind"] == "limit" and out[-2]["data"]["name"] == "max_walk_m"
    else:
        assert ended.value.termination == "episode_ended" and last["data"]["code"] == TRIP_ENDED
        assert not any(r["kind"] == "limit" for r in out)


def test_a_handler_that_cannot_serve_an_allowed_action_is_refused(tmp_path):
    class CaptureOnly:
        last_observation = None

        def capture(self):
            raise AssertionError("never called")
    handler = ActionTools(CaptureOnly(), trip_dir=tmp_path)
    with pytest.raises(ValueError, match="does not serve walk, turn"):
        ACTIONS.check_handler(handler)
    REGISTRY.allow("look", "note").check_handler(handler)                 # a capture is all a look needs
    with pytest.raises(ValueError, match="does not serve walk"):
        ToolCalls(REGISTRY.allow("walk"), handler, None)


def test_a_whole_trip_driven_only_by_tools(tmp_path):
    """The test-only tool-driven agent: look, walk, turn, walk, look, declare_arrival from scripted replies; an
    early arrival refused by the gate first; a malformed reply rejected; the robot ends where the tools walked it."""
    replies = ['{"tool": "declare_arrival", "evidence": "surely"}', '{"tool": "look"}',
               '{"tool": "walk", "bearing_deg": 0, "cap_m": 4}', '{"tool": "turn", "degrees": -90}',
               '{"tool": "walk", "bearing_deg": 0, "cap_m": 2, "reason": "toward the door"}', '{"tool": "fly"}',
               '{"tool": "note", "text": "door should be ahead"}', '{"tool": "look"}',
               '{"tool": "declare_arrival", "evidence": "the door is ahead", "node": "door"}']
    adapter, controller = world(tmp_path)
    gateway = ScriptedGateway(trip_dir=tmp_path / "trip", replies=replies)
    result = ToolDrivenTrip(executor=controller, gateway=gateway, trip_dir=tmp_path / "trip", request="go to the door",
                            rules=ARRIVAL_RULES).run()
    assert result["termination"] == DECLARED_ARRIVAL and result["declared_arrival"] is True
    assert result["turns"] == len(replies) and result["walked_m"] == pytest.approx(6.0)
    assert (adapter.sim.x, adapter.sim.y) == (pytest.approx(4.0), pytest.approx(2.0))   # turned left: +y
    assert [(t["tool"], t["status"]) for t in result["tools"]] == [
        ("declare_arrival", "refused"), ("look", "ok"), ("walk", "ok"), ("turn", "ok"), ("walk", "ok"), ("note", "ok"),
        ("look", "ok"), ("declare_arrival", "ok")]
    out = assert_valid_events(tmp_path / "trip" / "events.jsonl", "tool_agent")
    kinds = [r["kind"] for r in out]
    assert kinds.count("arrival_declared") == 1 and kinds.count("reply_rejected") == 1
    arrival = next(r for r in out if r["kind"] == "arrival_declared")
    assert arrival["data"]["evidence"] == "the door is ahead" and arrival["data"]["node"] == "door"
    assert sum(r["kind"] == "model_call" and r["phase"] == "start" for r in out) == len(replies)
    sent = [t["text"] for t in gateway.turns]
    assert "look around first" in sent[1] and "is not one of look, walk, turn, note, declare_arrival" in sent[6]
    assert len(gateway.turns[2]["image_paths"]) == 4                     # the look's pictures reach the model
    # W1 x W4: the action tools the agent is offered are named in trip_start with their schema hashes (never null),
    # and every call's tools.json records their JSON Schemas as tools_offered
    start = next(r for r in out if r["kind"] == "trip_start")
    assert {t["name"]: t["spec_sha256"] for t in start["data"]["tools"]} == {
        name: REGISTRY[name].schema_sha256 for name in ACTIONS.names}
    for call in sorted(gateway.calls_dir.iterdir()):
        offered = json.loads((call / "tools.json").read_text())["tools_offered"]
        assert offered == [REGISTRY[name].json_schema() for name in ACTIONS.names]


def test_a_look_withheld_for_the_picture_bound_grounds_no_pixel_walk(tmp_path):
    """A look whose pictures would pass the session's room is refused (picture_bound) and never reaches the model: it
    grounds no pixel walk, in ToolCalls (which does not count it on the rules' clock either) and served through the
    registry alone. A withheld look after one the model did see voids that one too (the controller's perception is the
    withheld capture's); the next look that reaches the model grounds again."""
    adapter, controller = world(tmp_path)
    calls, _ = server(tmp_path, controller)
    pixel_walk = ToolRequest("walk", {"view_id": "front_b000", "pixel": (48.0, 40.0), "cap_m": 2.0})
    withheld = calls.call(ToolRequest("look"), room=10)
    assert (withheld.status, withheld.code) == (REFUSED, "picture_bound") and calls.view_at is None
    refused = calls.call(pixel_walk)
    assert refused.code == UNKNOWN_VIEW and adapter.sim.x == 0.0
    seen = calls.call(ToolRequest("look"))
    assert seen.ok and calls.view_at == 1 and calls.call(ToolRequest("look"), room=10).code == "picture_bound"
    assert calls.view_at == 1 and calls.call(pixel_walk).code == UNKNOWN_VIEW and adapter.sim.x == 0.0
    assert calls.call(ToolRequest("look")).ok and calls.view_at == 2
    assert calls.call(pixel_walk).ok and adapter.sim.x > 0.5
    handler = ActionTools(world(tmp_path / "round")[1], trip_dir=tmp_path / "round")
    result = REGISTRY.allow("look").serve(handler, ToolRequest("look"), room=10)
    assert result.code == "picture_bound" and handler.moved_since_look and handler.seen is None


def test_a_turn_voids_the_grounding_of_a_pixel_walk(tmp_path):
    adapter, controller = world(tmp_path)
    calls, _ = server(tmp_path, controller)
    calls.call(ToolRequest("look"))
    assert calls.call(ToolRequest("turn", {"degrees": 45.0})).ok
    after = calls.call(ToolRequest("walk", {"view_id": "front_b000", "pixel": (48.0, 40.0), "cap_m": 2.0}))
    assert after.code == UNKNOWN_VIEW and "moved" in after.text and adapter.sim.x == 0.0


def test_a_refused_action_is_not_recorded_on_the_rules(tmp_path):
    """A walk refused for its target (bad_target, unknown_view) did not happen: it is not on the rules' history, so it
    does not void the arrival gate's confirming look."""
    _, controller = world(tmp_path)
    calls, _ = server(tmp_path, controller, rules=ARRIVAL_RULES)
    calls.call(ToolRequest("look"))
    assert calls.call(ToolRequest("walk", {"view_id": "front_b000", "pixel": (500.0, 500.0), "cap_m": 2.0})).code == BAD_TARGET
    assert calls.call(ToolRequest("walk", {"view_id": "up_b000", "pixel": (1.0, 1.0), "cap_m": 2.0})).code == UNKNOWN_VIEW
    assert calls.order.history == ["look"] and calls.served == 1
    with pytest.raises(TripEnd):
        calls.call(ToolRequest("declare_arrival", {"evidence": "the door is ahead"}))


def test_a_look_keeps_only_the_cameras_the_role_is_given(tmp_path):
    _, controller = world(tmp_path)
    every = ActionTools(controller, trip_dir=tmp_path / "all").look()
    cameras = [v["view_id"] for v in every.value["views"]]           # the fake rig's camera ids carry their bearing
    assert len(cameras) == 4
    some = ActionTools(controller, trip_dir=tmp_path / "some", cameras=cameras[1:2]).look()
    assert [v["view_id"] for v in some.value["views"]] == cameras[1:2]
    assert len(some.images) == 1 and some.text.splitlines()[0] == "look L1: 1 views"


def test_tool_calls_refuses_fresh_views_measured_in_another_unit(tmp_path):
    """ToolCalls' clock counts served tool calls; a FreshViews rule in steps or seconds would silently be measured in
    tool calls, so it is refused before any call."""
    from mapnav_agent.actions import TOOL_CALLS_UNIT
    from mapnav_agent.rules import FreshViews
    _, controller = world(tmp_path)
    for unit, ok in [("steps", False), ("seconds", False), (TOOL_CALLS_UNIT, True)]:
        (tmp_path / unit).mkdir()
        rules = Rules(harness="tool_agent", actions=("look", "declare_arrival"), gates=(
            FreshViews(rule="fresh", action="declare_arrival", max_age=1, unit=unit, words="look again"),))
        if ok:
            server(tmp_path / unit, controller, rules=rules)
        else:
            with pytest.raises(ValueError, match=f"fresh.*{unit}"):
                server(tmp_path / unit, controller, rules=rules)


def test_tool_calls_records_who_called(tmp_path):
    """Each tool_result row says who made the call: ``model`` by default, ``harness`` for a ToolCalls built with
    ``by=HARNESS`` (hm_lg serves declare_arrival itself for its navigator's confirmed arrival check); any other value
    is refused when ToolCalls is built."""
    from mapnav_agent.tools import HARNESS, MODEL
    _, controller = world(tmp_path)
    calls, events = server(tmp_path, controller)
    calls.call(ToolRequest("note", {"text": "by the model"}))
    handler = ActionTools(controller, trip_dir=tmp_path, events=events, stop_id=3)
    by_harness = ToolCalls(REGISTRY.allow("declare_arrival"), handler, events, stop_id=3, by=HARNESS)
    with pytest.raises(TripEnd):
        by_harness.call(ToolRequest("declare_arrival", {"evidence": "the navigator confirmed it", "node": "n4"}))
    events.close()
    out = rows(tmp_path)
    assert [r["x"]["by"] for r in out if r["kind"] == "tool_result"] == [MODEL, HARNESS]
    assert_valid_events(out, "tool_agent")
    with pytest.raises(ValueError, match="by is"):
        ToolCalls(ACTIONS, handler, events, by="walker")


class StepOverActions(ActionTools):
    """A stand-in for a harness's own step handler (our_mip serves step so, over these action tools): each of step's
    actions on the action tools themselves, a walk straight ahead (bearing 0, cap m) or a turn; a refusal of the run
    ledger or the simulator's end of the episode raises out of the step."""

    def step(self, actions):
        ran = [self.walk(0.0, None, None, float(value)).value if kind == "walk" else self.turn(float(value)).value
               for kind, value in (next(iter(action.items())) for action in actions)]
        return Answer(json.dumps({"ran": len(ran)}), value={"outcome": "stepped", "ran": len(ran)})


# A gate over step: a step needs a look, and a turn since the look voids it (the arrival rule's shape, over a move
# tool).
STEP_RULES = Rules(harness="tool_agent", actions=("look", "turn", "step"), gates=(
    ChallengeGate(rule="step_needs_fresh_look", action="step", confirm="look", void_on=("turn",),
                  words={"challenge_missing": "look first: {action} needs a {confirm} since the last move",
                         "challenge_voided": "the {voided_by} since your last {confirm} voided it: look again"}),))


def step_server(tmp_path, controller, *, rules=None, ledger=None):
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="tool_agent")
    events.emit("trip_start", None, **trip_start_data(harness="tool_agent", setting="K", roles={}, tools={},
                                                      prompt_dir=Path(tool_agent.__file__).parent, version="0"))
    handler = StepOverActions(controller, trip_dir=tmp_path, events=events, ledger=ledger, stop_id=3)
    return ToolCalls(REGISTRY.allow("look", "turn", "step"), handler, events, stop_id=3,
                     order=None if rules is None else rules.start()), events


def test_step_is_a_move_tool_with_its_rows_a_gate_over_it_and_a_cap_reached_while_it_runs(tmp_path):
    """MAINTAINING section 13 for a move tool, here step (the registry's, offered by our_mip, served by the harness's
    handler over the action tools): on the box world its tool_call row (effect move) and its tool_result row; a gate
    over it refuses a step with no look as a typed result (gate), changing nothing, and a step after a turn that voided
    the look; a cap the run ledger reaches while a step walks ends the trip with the budget termination, after the
    cap's limit row, and the step's tool_result row fails (budget)."""
    assert (REGISTRY["step"].effect, REGISTRY["step"].method) == (MOVE, "step")
    adapter, controller = world(tmp_path)
    calls, events = step_server(tmp_path, controller, rules=STEP_RULES)
    refused = calls.call(ToolRequest("step", {"actions": [{"walk": 2.0}]}))
    assert (refused.status, refused.code) == (REFUSED, GATE) and adapter.sim.x == pytest.approx(0.0)
    assert refused.problems == ("step_needs_fresh_look: challenge_missing",)
    calls.call(ToolRequest("look"))
    stepped = calls.call(ToolRequest("step", {"actions": [{"walk": 2.0}, {"turn": 90.0}]}))
    assert stepped.status == OK and stepped.value == {"outcome": "stepped", "ran": 2}
    assert adapter.sim.x == pytest.approx(2.0)
    calls.call(ToolRequest("look"))
    calls.call(ToolRequest("turn", {"degrees": -90.0}))
    voided = calls.call(ToolRequest("step", {"actions": [{"walk": 1.0}]}))
    assert voided.code == GATE and voided.problems == ("step_needs_fresh_look: challenge_voided",)
    assert voided.text.endswith("the turn since your last look voided it: look again")
    events.close()
    out = rows(tmp_path)
    tool_calls = [r for r in out if r["kind"] == "tool_call"]
    assert [(r["data"]["tool"], r["data"]["effect"]) for r in tool_calls] == [
        ("step", "move"), ("look", "read"), ("step", "move"), ("look", "read"), ("turn", "move"), ("step", "move")]
    assert tool_calls[2]["data"]["args"] == {"actions": [{"walk": 2.0}, {"turn": 90.0}]}
    results = [r for r in out if r["kind"] == "tool_result"]
    assert [r["cause"] for r in results] == [r["seq"] for r in tool_calls]
    assert results[2]["x"]["value"] == {"outcome": "stepped", "ran": 2}
    assert calls.order.history == ["look", "step", "look", "turn"] and adapter.sim.x == pytest.approx(2.0)
    assert_valid_events(out, "tool_agent")

    capped = tmp_path / "capped"
    capped.mkdir()
    adapter, controller = world(capped, ledger=Ledger(BudgetLimits(max_distance_m=2.0)))
    calls, events = step_server(capped, controller, ledger=adapter.ledger)
    with pytest.raises(TripEnd) as ended:
        calls.call(ToolRequest("step", {"actions": [{"walk": 5.0}, {"turn": 90.0}]}))
    events.close()
    out = rows(capped)
    assert ended.value.termination == "execution_budget"
    assert out[-2]["kind"] == "limit" and out[-2]["data"]["name"] == "max_walk_m"
    assert (out[-1]["kind"], out[-1]["data"]["tool"], out[-1]["data"]["status"], out[-1]["data"]["code"]) == (
        "tool_result", "step", "failed", BUDGET)
