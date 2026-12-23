"""The odometry tool (``odometry=tool``; W6's example of one skill as its own MCP tool, beside observe and step): the real module
mip/tools/map2world/odometry.py over the env's verbs with no CLI, its words' switch patched open in this process (in the code it is
off: the tool's description awaits the owner's yes, rule 9.3). It answers the line ``odometry=line`` sends after each step
(``mapnav_agent.tools.odometry_line``), made from the capture the robot stands at when it is asked; no step carries that line; each
answer is one ``mip_nav.odometry`` row caused by the tool's own tool_call row; a call outside the option ends the trip with nothing
sent. The trip's tools gain it, in name order, only under the option, and the briefing's list of tools its line: observe, step and
every other run's overrides stay as they were. Closed, the switch refuses the option on each path before any record."""
import json
import math
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.tracked_position import Pose, from_start

import mip_nav.trip
from mip_nav.env import Map2WorldEnv
from mip_nav.trip import MipNavBudgets
from mip_nav.trip_odometry import EVENT_KIND, TripOdometry

from mapnav_agent.testing.command_contract import set_keys
from mip_nav import cli

from navigate_stub import captured
from test_odometry_run import RIG, overrides
from test_tracked_position_env import PICTURE, SEES, Body, events, step
from test_tracked_position_run import a_trip, check, u_argv
from test_working_graph_run import _Bridge

GATE = "odometry tool: " + T.ODOMETRY_TOOL_GATE
TOOL_SEES = (*SEES, "tool_result:odometry")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)


def an_env(tmp_path, *, form="tool", start=(0.0, 0.0, 0.0), position=None):
    """An env under odometry=tool (``form`` "line": the odometry line's env; None: no odometry kept); the robot's odometry starts at
    ``start`` (x, y, yaw), the trip's first capture, which is the origin. ``position``: the trip's tracked position
    (``trip_position.TripPosition``) under position tracked, whose step offers the at in place of localize; None: off."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    body = Body()
    body.x, body.y, body.yaw = start
    body.last_observation = body._observation()
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None,
                           budgets=MipNavBudgets(), dir=tmp_path, calls=1, request="Go", view_size="640x360", start_pose=None,
                           parse_text=None, oracle=None, reads=0, sees=TOOL_SEES, tool_input="rgb", executor=body,
                           step_actions=("at", "declare_unreachable") if position is not None else ("declare_unreachable",),
                           picture=PICTURE, routes_topo=None, map_turn_text=None)
    trip.stop = lambda: trip.calls
    actions = SimpleNamespace(walked_m=0.0, looks=0, executor=body)
    odometer = None if form is None else TripOdometry(body.last_observation.odom, form=form)
    env = Map2WorldEnv(trip, actions, SimpleNamespace(call=body.call), sent_map=None, first_channels=("request",), odometry=odometer,
                       position=position)
    return env, body, odometer


def the_tool(env):
    """The real tool of mip/tools/map2world/odometry.py, registered on the env through the bridge's JSON (one per env)."""
    if getattr(env, "_test_bridge", None) is None:
        import sys
        from mip_nav.trip import MIP_CODE
        if str(MIP_CODE) not in sys.path:
            sys.path.insert(0, str(MIP_CODE))
        import mip.tools.map2world.odometry as module
        bridge = _Bridge(env)
        module.register(bridge, bridge, "the description")
        env._test_bridge = bridge
    return env._test_bridge.fn


def test_the_tool_answers_the_pose_from_the_start_and_no_step_carries_the_line(tmp_path, opened):
    """The robot starts at odometry (5, -3) facing +y: the origin. Asked before it moves: 0.0 m ahead, 0.0 m to the right, facing 0.
    A turn of 90 to the right and a walk of 2 m, then asked: 2.0 m to the right, facing 90, the line ``odometry=line`` would have sent
    after that step, word for word. The steps' results carry no line (the env's answer to them is empty). Rows: one odometry row a
    tool call, caused by its own tool_call row, none for the steps; the tool's result row is ok with the line's text."""
    env, body, odometer = an_env(tmp_path, start=(5.0, -3.0, math.pi / 2))
    tool = the_tool(env)
    (first,) = tool()
    assert first == T.odometry_line(from_start(odometer.origin, odometer.origin))
    assert first.startswith("By the robot's own odometry, it is now 0.0 m ahead and 0.0 m to the right,")
    _, line, problems = step(env, [{"turn": 90}, {"walk": 2}])
    assert problems == [] and line is None                                  # no line after a step under the tool
    (second,) = tool()
    assert second == ("By the robot's own odometry, it is now 0.0 m ahead and 2.0 m to the right, measured from where the trip started "
                      "(ahead is the way it first faced), facing 90 degrees clockwise from the way it first faced.")
    assert second == T.odometry_line(from_start(odometer.origin, Pose.of(body.last_observation.odom)))
    calls = [r["seq"] for r in events(tmp_path, "tool_call") if r["data"]["tool"] == "odometry"]
    rows = events(tmp_path, EVENT_KIND)
    assert len(calls) == 2 and len(rows) == 2 and odometer.lines == 2
    assert [r["cause"] for r in rows] == calls                              # each caused by its own tool_call row, none by a step
    assert rows[1]["data"]["right_m"] == pytest.approx(2) and rows[1]["data"]["facing"] == pytest.approx(90)
    assert rows[1]["data"]["text_sha256"] != rows[0]["data"]["text_sha256"] and rows[1]["data"]["start"] is None
    results = [r for r in events(tmp_path, "tool_result") if r["cause"] in calls]
    assert [r["data"]["status"] for r in results] == ["ok", "ok"]
    assert results[1]["x"]["value"]["right_m"] == pytest.approx(2)
    record = odometer.record()
    assert record["form"] == "tool" and record["lines"] == 2 and record["words_sha256"] == T.odometry_tool_model_words_sha256()


def test_the_line_s_env_still_sends_it_after_each_step_and_offers_no_tool(tmp_path, monkeypatch):
    """Control: under odometry=line the step's answer holds the line, as before; the tool's verb is no part of that run (a call of it
    ends the trip with nothing sent)."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
    env, body, odometer = an_env(tmp_path, form="line")
    _, line, _ = step(env, [{"turn": 90}, {"walk": 2}])
    assert line == T.odometry_line(from_start(odometer.origin, Pose.of(body.last_observation.odom)))
    env.called("odometry", {})
    assert env.odometry_call() == {"over": True} and "the odometry tool" in str(env.ended)


def test_with_the_tracked_position_a_fix_says_no_start_and_the_tool_still_answers(tmp_path, opened, monkeypatch):
    """position tracked and odometry=tool, both on (a run may switch both on: neither refuses the other). The start a fix implies
    is the odometry line's sentence (fw-40), sent after the fix's tracked line only under odometry=line: under the tool a fix's step
    says its tracked line alone, its fix's record holds no start, and no odometry row is written for a step (a sentence sent is
    always a row's: here none is sent). The tool still answers the pose from the start, one row a call. Control: the line's env
    with the same fix says the start, and its row holds it."""
    from mapnav_toolkit.tracked_position import Start
    from mip_nav.trip_position import TripPosition
    from test_tracked_position_env import NOTES
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", True)
    start = T.odometry_start(Start((400, 220), 0, True))
    position = TripPosition(PICTURE, NOTES, tmp_path / "tool" / "tracked_position")
    env, body, odometer = an_env(tmp_path / "tool", position=position)
    step(env, [{"at": "lost"}, {"walk": 2}, {"turn": 90}])
    _, text, problems = step(env, [{"at": {"point": [400, 200], "facing": 90}}])
    assert problems == [] and text == position.line(None) and start not in text and "the trip started" not in text
    assert T.ODOMETRY_BREAK not in text and "start" not in position.fixes[0]
    assert events(tmp_path / "tool", EVENT_KIND) == []                      # no step's row: no sentence of the odometry was sent
    (answer,) = the_tool(env)()
    assert answer == T.odometry_line(from_start(odometer.origin, Pose.of(body.last_observation.odom))) and "2.0 m ahead" in answer
    rows = events(tmp_path / "tool", EVENT_KIND)
    assert len(rows) == 1 and rows[0]["data"]["start"] is None and odometer.lines == 1
    line_position = TripPosition(PICTURE, NOTES, tmp_path / "line" / "tracked_position")       # control: the line's env says it
    env, body, odometer = an_env(tmp_path / "line", form="line", position=line_position)
    step(env, [{"at": "lost"}, {"walk": 2}, {"turn": 90}])
    _, text, _ = step(env, [{"at": {"point": [400, 200], "facing": 90}}])
    assert text.split(T.ODOMETRY_BREAK)[0] == line_position.line(None) + start
    assert line_position.fixes[0]["start"]["point"] == pytest.approx([400, 220])
    assert [r["data"]["start"] is not None for r in events(tmp_path / "line", EVENT_KIND)] == [False, True]


def test_a_call_outside_the_option_or_its_tool_call_ends_the_trip_with_nothing_sent(tmp_path, opened):
    env, _, _ = an_env(tmp_path / "none", form=None)
    env.called("odometry", {})
    assert env.odometry_call() == {"over": True} and "no odometry is kept" in str(env.ended)
    env2, _, _ = an_env(tmp_path / "outside")
    assert env2.odometry_call() == {"over": True} and "outside an odometry tool call" in str(env2.ended)
    assert events(tmp_path / "outside", EVENT_KIND) == []


def test_after_a_declared_end_the_tool_is_answered_over_and_writes_nothing(tmp_path, opened):
    """After "can't" (the model's declared end) the tool says the one words of the end and no odometry row is written; the trip is
    not ended by it (no failure of ours)."""
    env, _, odometer = an_env(tmp_path)
    tool = the_tool(env)
    step(env, [{"declare_unreachable": "a wall"}])
    from mip.tools.map2world.inside import OVER
    assert tool() == [OVER] and events(tmp_path, EVENT_KIND) == [] and odometer.lines == 0 and odometer.errors == []


def test_the_overrides_add_the_tool_in_name_order_and_off_changes_nothing(opened):
    """Under the option the cell's tools become map2world's observe, odometry and step (the order of their names, which the Claude CLI
    sends), the tool's description is the registry's words, and the briefing's list of tools gains its line after step's (the system
    text as an override); with the owned map as well, map comes first. Without it the overrides are byte for byte the base's: observe
    and step and every main run stay as they were."""
    base = overrides()
    assert overrides(odometry_tool=False) == base and not any(o.startswith("agent.tools.use") for o in base)
    system = mip_nav.trip.tool_lines_system(mip_nav.trip.briefing_system("map2world_u"), (T.ODOMETRY_BRIEFING_LINE,))
    added = [o for o in overrides(odometry_tool=True) if o not in base]
    assert added == ["agent.tools.use=[map2world.observe,map2world.odometry,map2world.step]",
                     "++prompts.tools.odometry.text=" + mip_nav.trip.quoted(T.ODOMETRY_DESCRIPTION),
                     "prompts.system=" + mip_nav.trip.quoted(system)]
    lines = system.split("\n")
    assert lines[lines.index("${prompts.fragments.step_line}") + 1] == T.ODOMETRY_BRIEFING_LINE
    assert system.replace(T.ODOMETRY_BRIEFING_LINE + "\n", "", 1) == mip_nav.trip.briefing_system("map2world_u")   # the one line
    assert [o for o in overrides(odometry_tool=True) if o in base] == base     # nothing of the base changes
    with pytest.raises(ValueError):
        overrides(odometry=True, odometry_tool=True)        # the line or the tool, not both


def test_with_the_owned_map_both_tools_are_offered_in_name_order(opened, monkeypatch):
    """With working_map graph as well: map, observe, odometry, step, each tool's description, and the odometry line after the map
    tool's line in the graph briefing; the owned map alone keeps its overrides as before (control)."""
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "WORKING_GRAPH_WORDS_APPROVED", True)
    graph = dict(graph=True, variant="map2world_u_graph")
    alone = overrides(**graph)
    assert [o for o in alone if o.startswith(("agent.tools.use", "++prompts.tools"))] == mip_nav.trip.map_tool_overrides()
    both = overrides(**graph, odometry_tool=True)
    assert "agent.tools.use=[map2world.map,map2world.observe,map2world.odometry,map2world.step]" in both
    system = [o for o in both if o.startswith("prompts.system=")]
    lines = mip_nav.trip.tool_lines_system(mip_nav.trip.briefing_system("map2world_u_graph"), ("X",)).split("\n")
    assert len(system) == 1 and lines[lines.index("${prompts.map_line}") + 1] == "X"


def test_closed_the_switch_refuses_the_option_on_each_path_before_any_record(tmp_path, monkeypatch, capsys):
    """As the code sets it (no patch): the tool's words are off, so the plan's check, MipNavTrip (no folder made), the overrides and
    the env's verb each refuse in the gate's sentence. Control: odometry off and line are admitted as before."""
    assert T.ODOMETRY_TOOL_WORDS_APPROVED is False and T.odometry_tool_offer_problems() == [T.ODOMETRY_TOOL_GATE]
    status, err = check({"odometry": "tool"}, capsys)
    assert status == 2 and err.startswith(GATE + " (options ")
    assert check({"odometry": "off"}, capsys)[0] == 0 and check({"odometry": "line"}, capsys)[0] == 0       # controls
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t", step_actions=("localize",), position="off", odometry="tool")
    assert str(refused.value) == GATE and not (tmp_path / "t" / "trip").exists()
    with pytest.raises(ValueError) as refused:
        overrides(odometry_tool=True)
    assert str(refused.value) == T.ODOMETRY_TOOL_GATE
    env, _, odometer = an_env(tmp_path / "env")
    env.called("odometry", {})
    assert env.odometry_call() == {"over": True} and T.ODOMETRY_TOOL_GATE in str(env.ended) and odometer.lines == 0


def test_the_tool_s_words_are_listed_and_hashed():
    """Every text the tool adds to a run (its description, the briefing's line) and the answer it shares with the odometry line, in
    order, hashed: what the owner says yes to."""
    names = [name for name, _, _ in T.odometry_tool_model_words()]
    assert names == ["ODOMETRY_DESCRIPTION", "ODOMETRY_BRIEFING_LINE", "ODOMETRY_LINE", "ODOMETRY_AHEAD", "ODOMETRY_BEHIND",
                     "ODOMETRY_RIGHT", "ODOMETRY_LEFT"]
    assert len(T.odometry_tool_model_words_sha256()) == 64
    assert json.dumps(T.odometry_tool_model_words())        # plain JSON


def test_navigate_hands_the_trip_a_declaration_that_shows_the_tool_s_result(tmp_path, monkeypatch, opened):
    """navigate gives the trip the navigator's declaration for the run's options: under odometry=tool it holds the tool's result
    (``tool_result:odometry``, the contract's option_tools), or the env's first answer would end the trip as a channel the role does
    not declare. Control: odometry line's declaration holds no such channel."""
    set_keys(monkeypatch, cli.CONTRACT)
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, value in (("tool", "tool"), ("line", "line")):
        (tmp_path / name).mkdir()
        assert cli.main(u_argv(tmp_path / name) + ["--odometry", value]) == 0
    tool, line = trips
    assert tool["odometry"] == "tool" and "tool_result:odometry" in tool["sees"]
    assert line["odometry"] == "line" and "tool_result:odometry" not in line["sees"]
