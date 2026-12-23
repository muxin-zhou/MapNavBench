"""The ask_where tool (``ask_where=<questions>`` in the labelled oracle row ``oracle-ask-where``; W6: the robot asks a person nearby
where it is): the real module mip/tools/map2world/ask_where.py over the env's verbs with no CLI, its words' switch patched open in this
process (in the code it is open since 18 Dec 2026, docs/DECISIONS.md fw-65, the lead's decision; the words as they are since
19 Dec 2026: fw-66; the patch keeps these tests independent of it). While questions are left, each answer is one read of the
relay's pose, told in the oracle level's own words (mip's ``inside.POSITION``, O75, with the oracle level's numbers), then the questions
left; past the count nothing is read and the answer says so. Each question is one ``mip_nav.ask_where`` row caused by its own tool_call
row, with the steps taken, the pose read and its numbers as told. Nothing else of the row reads or tells the pose; the relay's extras
(the nearest node, the goal distance) reach no text and no row. The trip offers the tool, in name order, only with 1 question or more
and only in its row; the command hands the trip the count and the row and refuses the tool elsewhere. Closed, the switch refuses the
option on each path before any record."""
import json
import math
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog
from mapnav_agent.prompt_text import start_pose_words
from mapnav_agent.testing.command_contract import set_keys
from mapnav_toolkit.refusal import Refused

import mip_nav.trip
from mip_nav import cli
from mip_nav.env import ASK_WHERE_EVENT, Map2WorldEnv
from mip_nav.trip import ORACLE_ASK_WHERE, MipNavBudgets
from mip_nav.trip_odometry import EVENT_KIND as ODOMETRY_EVENT, TripOdometry

from navigate_stub import captured
from test_odometry_run import overrides
from test_tracked_position_env import PICTURE, Body, events, step
from test_tracked_position_run import _HOOK, a_trip, check, u_argv
from test_working_graph_run import _Bridge

SEES = ("request", "rgb:*", "tool_result:observe", "tool_result:step", "odometry", "map_image", "true_pose", "tool_result:ask_where")
SECRET_NODE, SECRET_DISTANCE = "n-secret-node", 123.25


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ASK_WHERE_WORDS_APPROVED", True)


class Relay:
    """The oracle relay's pose channel as the method reads it: the body's true pose on a 40 m x 20 m map (its x to the right, its y
    up, its yaw counter-clockwise from x), with the extras the relay adds (a node, a goal distance), which must reach no text."""

    def __init__(self, body):
        self.body, self.reads = body, []

    def read(self, channel):
        assert channel == "pose", channel
        pose = {"fx": 0.25 + self.body.x / 40.0, "fy": 0.5 - self.body.y / 20.0,
                "heading_map_deg": (90.0 - math.degrees(self.body.yaw)) % 360.0,
                "nearest_node": SECRET_NODE, "goal_distance_m": SECRET_DISTANCE}
        self.reads.append(pose)
        return pose

    def close(self):
        pass


def an_env(tmp_path, *, questions=1, row=ORACLE_ASK_WHERE, relay=True, sees=SEES, odometry=None):
    """An env of the ask_where row with ``questions`` (0: none allowed); ``row`` the trip's oracle row; ``relay`` False: no oracle;
    ``odometry`` the odometry's form (line or tool; None: off), whose origin is the robot's first capture."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    body = Body()
    oracle = Relay(body) if relay else None
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None,
                           budgets=MipNavBudgets(), dir=tmp_path, calls=1, request="Go", view_size="640x360", start_pose=None,
                           parse_text=None, oracle=oracle, oracle_row=row if relay else None, tells_pose=row == "oracle-pose",
                           reads=0, sees=sees, tool_input="rgb", executor=body, step_actions=("declare_unreachable",),
                           picture=PICTURE, routes_topo=None, map_turn_text=None)
    trip.stop = lambda: trip.calls
    actions = SimpleNamespace(walked_m=0.0, looks=0, executor=body)
    odometer = None if odometry is None else TripOdometry(body.last_observation.odom, form=odometry)
    env = Map2WorldEnv(trip, actions, SimpleNamespace(call=body.call), sent_map=None, first_channels=("request",),
                       ask_where=questions, odometry=odometer)
    return env, trip, body, oracle


def the_tool(env):
    """The real tool of mip/tools/map2world/ask_where.py, registered on the env through the bridge's JSON (one per env)."""
    if getattr(env, "_test_bridge", None) is None:
        import sys
        from mip_nav.trip import MIP_CODE
        if str(MIP_CODE) not in sys.path:
            sys.path.insert(0, str(MIP_CODE))
        import mip.tools.map2world.ask_where as module
        bridge = _Bridge(env)
        module.register(bridge, bridge, "the description")
        env._test_bridge = bridge
    return env._test_bridge.fn


def odometry_tool(env):
    """The real odometry tool of mip/tools/map2world/odometry.py on the same env (a bridge of its own, as MIP registers each tool)."""
    the_tool(env)                                   # MIP's code on the path
    import mip.tools.map2world.odometry as module
    bridge = _Bridge(env)
    module.register(bridge, bridge, "the description")
    return bridge.fn


def position_words(pose):
    """The oracle level's sentence for a pose (mip's inside.POSITION, O75), as observe and step send it in the oracle level."""
    from mip.tools.map2world.inside import POSITION
    return POSITION.format(**start_pose_words(pose))


def test_each_answer_is_the_told_position_then_the_questions_left_and_past_the_count_nothing_is_read(tmp_path, opened):
    """Two questions. Asked at the start: the start's pose in the oracle level's words, then "Questions left: 1."; after a turn of 90 to
    the right and a walk of 4 m: the new pose, then "Questions left: 0."; a third and a fourth time: the words that say none is left,
    and the relay is read no more. Rows: one per question, numbered in the order asked (past the count too), caused by its own
    tool_call row, with the steps taken, the pose read (none past the count), its numbers as told and the questions left; the reads
    are the trip's oracle reads; the record counts every question asked and the ones answered."""
    env, trip, body, relay = an_env(tmp_path, questions=2)
    tool = the_tool(env)
    first = tool()
    assert first == [position_words(relay.reads[0]), "Questions left: 1."]
    assert first[0] == ("you are right now 25% of the way across the map from its left edge and 50% of the way down from its top "
                        "edge, facing 90 degrees clockwise from the map's up direction")
    _, _, problems = step(env, [{"turn": 90}, {"walk": 4}])
    assert problems == []
    second = tool()
    assert second == [position_words(relay.reads[1]), "Questions left: 0."] and "facing 180 degrees" in second[0]
    assert "25% of the way across" in second[0] and "70% of the way down" in second[0]      # 4 m down the map after the turn
    third, fourth = tool(), tool()
    assert third == fourth == [T.ASK_WHERE_NONE_LEFT] and len(relay.reads) == 2 and trip.reads == 2
    calls = [r["seq"] for r in events(tmp_path, "tool_call") if r["data"]["tool"] == "ask_where"]
    rows = [r for r in events(tmp_path, ASK_WHERE_EVENT)]
    assert len(calls) == 4 and [r["cause"] for r in rows] == calls
    assert [r["data"]["question"] for r in rows] == [1, 2, 3, 4] and [r["data"]["left"] for r in rows] == [1, 0, 0, 0]
    assert [r["data"]["steps"] for r in rows] == [0, 1, 1, 1]
    assert rows[0]["data"]["told"] == start_pose_words(relay.reads[0]) and rows[2]["data"]["pose"] is rows[3]["data"]["pose"] is None
    assert rows[1]["data"]["pose"] == {k: pytest.approx(relay.reads[1][k]) for k in ("fx", "fy", "heading_map_deg")}
    results = [r for r in events(tmp_path, "tool_result") if r["cause"] in calls]
    assert [r["data"]["status"] for r in results] == ["ok", "ok", "ok", "ok"]
    assert env.ask_where["asked"] == 4 and env.ask_where["answered"] == len(env.ask_where["answers"]) == 2
    assert env.ask_where["errors"] == []
    record = mip_nav.trip.ask_where_record(env.ask_where)
    assert record["questions"] == 2 and record["asked"] == 4 and record["answered"] == 2
    assert record["words_sha256"] == T.ask_where_model_words_sha256() and [a["question"] for a in record["answers"]] == [1, 2]


def test_nothing_else_of_the_row_reads_or_tells_the_pose_and_the_relay_s_extras_reach_no_text(tmp_path, opened):
    """In the row, a step's position verb reads nothing and tells nothing (only the oracle level is told its pose after each step), so
    the relay is read by the tool alone; neither the node nor the goal distance the relay adds reaches an answer, a row or a result."""
    env, trip, body, relay = an_env(tmp_path, questions=1)
    assert env.position() == {"position": None} and relay.reads == []
    step(env, [{"walk": 1}])
    assert env.position() == {"position": None} and relay.reads == []
    answer = the_tool(env)()
    assert len(relay.reads) == 1
    written = (tmp_path / "events.jsonl").read_text() + json.dumps(answer) + json.dumps(mip_nav.trip.ask_where_record(env.ask_where))
    assert SECRET_NODE not in written and str(SECRET_DISTANCE) not in written and "goal_distance" not in written


@pytest.mark.parametrize("form", ["line", "tool"])
def test_with_the_odometry_line_or_its_tool_each_answer_keeps_to_its_own_call_and_row(tmp_path, opened, monkeypatch, form):
    """The odometry, line or tool, is the one option of the robot's own position that a run of the row may switch on with ask_where
    (the tracked position and the working maps are refused there: the next test). A step's answer carries the odometry line under
    line and nothing under the tool, and never a told pose; ask_where's answer is the told pose and the count, never an odometry
    sentence; the odometry tool's answer is its line alone, never a told pose. Each call gets its own row: one odometry row, caused
    by the step under line and by the odometry call under the tool; one ask_where row, caused by its own call. The relay is read
    once, by ask_where."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)
    env, trip, body, relay = an_env(tmp_path, odometry=form, sees=(*SEES, "tool_result:odometry"))
    _, line, problems = step(env, [{"turn": 90}, {"walk": 2}])
    assert problems == [] and (line is None) == (form == "tool")
    if form == "line":
        assert line.startswith("By the robot's own odometry, it is now 0.0 m ahead and 2.0 m to the right") and "map" not in line
    told, left = the_tool(env)()
    assert told == position_words(relay.reads[0]) and left == "Questions left: 0." and "odometry" not in told + left
    if form == "tool":
        (odometry,) = odometry_tool(env)()
        assert odometry.startswith("By the robot's own odometry, it is now 0.0 m ahead and 2.0 m to the right")
        assert "of the way across the map" not in odometry
    assert len(relay.reads) == trip.reads == 1
    calls = {r["data"]["tool"]: r["seq"] for r in events(tmp_path, "tool_call")}
    assert [r["cause"] for r in events(tmp_path, ODOMETRY_EVENT)] == [calls["step" if form == "line" else "odometry"]]
    assert [r["cause"] for r in events(tmp_path, ASK_WHERE_EVENT)] == [calls["ask_where"]]
    assert not [e for e in env.ask_where["errors"]] and env.ask_where["answered"] == 1


def test_in_its_row_the_options_of_the_agent_s_own_position_are_refused_and_the_odometry_is_taken(tmp_path, opened, monkeypatch):
    """The row tells the robot where it is when it asks, so the options that carry the agent's own statement of where it is are
    refused there, as at the oracle level, each before any record: position tracked (``TRACKED_ORACLE``), working_map on
    (``WORKING_MAP_ORACLE``) and working_map graph (``WORKING_GRAPH_ORACLE``). The odometry, line or tool, is taken: the trip is
    made and offered ask_where beside it."""
    monkeypatch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)
    row = dict(oracle=Relay(Body()), oracle_row=ORACLE_ASK_WHERE, ask_where=1)
    cases = (("tracked", dict(position="tracked"), mip_nav.trip.TRACKED_ORACLE),
             ("on", dict(position="off", working_map=True, map_text="list",
                         step_actions=("localize", *T.WORKING_MAP_ACTIONS, "declare_unreachable")), mip_nav.trip.WORKING_MAP_ORACLE),
             ("graph", dict(position="off", working_graph=True, step_actions=("localize", "declare_unreachable")),
              mip_nav.trip.WORKING_GRAPH_ORACLE))
    for name, options, words in cases:
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / name, **row, **options)
        assert str(refused.value) == words and not (tmp_path / name / "trip").exists(), name
    line = a_trip(tmp_path / "line", **row, position="off", step_actions=("localize",), odometry="line")
    assert line.odometry == "line" and line.tools == ("observe", "step", "ask_where")
    tool = a_trip(tmp_path / "tool", **row, position="off", step_actions=("localize",), odometry="tool")
    assert sorted(tool.tools) == ["ask_where", "observe", "odometry", "step"] and len(set(tool.tools)) == 4


def test_a_call_outside_its_count_its_row_or_its_tool_call_ends_the_trip_with_nothing_sent(tmp_path, opened):
    env, _, _, relay = an_env(tmp_path / "none", questions=0)
    env.called("ask_where", {})
    assert env.ask_where_call() == {"over": True} and "no questions are allowed" in str(env.ended) and relay.reads == []
    env, _, _, relay = an_env(tmp_path / "pose_row", row="oracle-pose")
    env.called("ask_where", {})
    assert env.ask_where_call() == {"over": True} and "not the ask_where row" in str(env.ended) and relay.reads == []
    env, _, _, _ = an_env(tmp_path / "no_relay", relay=False)
    env.called("ask_where", {})
    assert env.ask_where_call() == {"over": True} and "not the ask_where row" in str(env.ended)
    env, _, _, relay = an_env(tmp_path / "outside")
    assert env.ask_where_call() == {"over": True} and "outside an ask_where tool call" in str(env.ended) and relay.reads == []
    assert events(tmp_path / "outside", ASK_WHERE_EVENT) == []


def test_a_declaration_without_the_channel_ends_the_trip_before_the_relay_is_read(tmp_path, opened):
    """The navigator's declaration must hold true_pose (its row's: ``setting_sees``): without it the answer is a harness bug that
    ends the trip with nothing read and nothing sent."""
    env, _, _, relay = an_env(tmp_path, sees=tuple(s for s in SEES if s != "true_pose"))
    the_tool(env)()
    assert "true_pose" in str(env.ended) and relay.reads == []


def test_after_a_declared_end_the_tool_is_answered_over_and_reads_nothing(tmp_path, opened):
    env, _, _, relay = an_env(tmp_path)
    tool = the_tool(env)
    step(env, [{"declare_unreachable": "a wall"}])
    from mip.tools.map2world.inside import OVER
    assert tool() == [OVER] and relay.reads == [] and events(tmp_path, ASK_WHERE_EVENT) == [] and env.ask_where["errors"] == []


def test_the_overrides_add_the_tool_in_name_order_and_its_line_with_the_count(opened, monkeypatch):
    """With 1 question: the cell's tools become ask_where, observe and step (name order, as the Claude CLI sends them), its description
    the registry's words, the briefing's list of tools gains its line, with the count, after step's, and the briefing's rule on
    questions is the row's own (the next test). With 3: the line says 3. With
    the odometry tool too: ask_where, observe, odometry, step, and the odometry line before ask_where's. Without it (0) the overrides
    are byte for byte the base's."""
    base = overrides()
    assert overrides(ask_where=0) == base
    system = mip_nav.trip.ask_where_rule_system(
        mip_nav.trip.tool_lines_system(mip_nav.trip.briefing_system("map2world_u"), (T.ask_where_briefing_line(1),)))
    added = [o for o in overrides(ask_where=1) if o not in base]
    assert added == ["agent.tools.use=[map2world.ask_where,map2world.observe,map2world.step]",
                     "++prompts.tools.ask_where.text=" + mip_nav.trip.quoted(T.ASK_WHERE_DESCRIPTION),
                     "prompts.system=" + mip_nav.trip.quoted(system)]
    assert T.ask_where_briefing_line(1).endswith("questions you can ask in this trip: 1.")
    assert any(T.ask_where_briefing_line(3) in o for o in overrides(ask_where=3))
    monkeypatch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)
    both = overrides(ask_where=1, odometry_tool=True)
    assert "agent.tools.use=[map2world.ask_where,map2world.observe,map2world.odometry,map2world.step]" in both
    (told,) = [o for o in both if o.startswith("prompts.system=")]
    assert told.index(T.ODOMETRY_BRIEFING_LINE) < told.index(T.ask_where_briefing_line(1))
    assert [o for o in overrides(ask_where=1) if o in base] == base       # nothing of the base changes
    line_base = overrides(odometry=True)                                     # with the odometry line: the same three, added
    assert [o for o in overrides(odometry=True, ask_where=1) if o not in line_base] == added
    with pytest.raises(ValueError):
        overrides(ask_where=-1)


def test_with_the_tool_the_rule_that_nobody_answers_questions_is_the_row_s_own_and_no_other_run_s(opened, monkeypatch):
    """Beside a tool that asks a person, MIP's rule "nobody can answer questions." is false, and a model that keeps it never asks
    (19 Dec 2026: until then the row's briefing held both). The row's briefing holds the row's form in that rule's place: MIP's own
    sentence with the tool named as the one way to an answer, once, every other line the base's. A run without the tool keeps
    MIP's rule, the odometry tool's run too; a briefing without that rule's line is refused. The description states no count
    that the row's own count (1 to 3) could contradict."""
    import yaml
    fragments = yaml.safe_load((mip_nav.trip.BRIEFINGS / "fragments" / "map2world.yaml").read_text(encoding="utf-8"))
    rule = fragments["rule_autonomous"]
    assert rule.endswith("; nobody can answer questions.")                           # control: MIP's rule is the one read here
    assert T.ASK_WHERE_AUTONOMY_RULE == rule[:-1] + " except through ask_where."
    base = mip_nav.trip.briefing_system("map2world_u").split("\n")
    assert base.count(mip_nav.trip.RULE_AUTONOMOUS_LINE) == 1                        # control: the base holds the rule's line once
    told = mip_nav.trip.ask_where_rule_system("\n".join(base)).split("\n")
    assert len(told) == len(base) and [(a, b) for a, b in zip(base, told) if a != b] == [
        (mip_nav.trip.RULE_AUTONOMOUS_LINE, T.ASK_WHERE_AUTONOMY_RULE)]
    (system,) = [o for o in overrides(ask_where=1) if o.startswith("prompts.system=")]
    assert system.count(T.ASK_WHERE_AUTONOMY_RULE) == 1 and mip_nav.trip.RULE_AUTONOMOUS_LINE not in system
    assert not any(T.ASK_WHERE_AUTONOMY_RULE in o for o in overrides(ask_where=0))
    monkeypatch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)
    (other,) = [o for o in overrides(odometry_tool=True) if o.startswith("prompts.system=")]
    assert mip_nav.trip.RULE_AUTONOMOUS_LINE in other and T.ASK_WHERE_AUTONOMY_RULE not in other
    with pytest.raises(ValueError):
        mip_nav.trip.ask_where_rule_system("\n".join(told))                          # the rule's line is not there
    assert "a few" not in T.ASK_WHERE_DESCRIPTION and "limited number of times" in T.ASK_WHERE_DESCRIPTION


def test_the_trip_takes_the_tool_in_its_row_alone_and_the_row_with_a_question_alone(tmp_path, opened):
    """In setting U (no relay) the tool is refused, naming the row; the row with 0 questions is refused, naming the count; a count that
    is no value is refused. Nothing is written. Control: the row with 1 question is made, its briefing U's, offered the tool, shown its
    result and the true pose, and told no start; the tools it records are observe, step and ask_where."""
    common = dict(step_actions=("localize",), position="off")
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "u", ask_where=1, **common)
    assert str(refused.value) == mip_nav.trip.ASK_WHERE_NEEDS_ROW.format(questions=1, setting="U")
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "row0", oracle=Relay(Body()), oracle_row=ORACLE_ASK_WHERE, **common)
    assert str(refused.value) == mip_nav.trip.ASK_WHERE_ROW_NEEDS_QUESTIONS
    with pytest.raises(ValueError, match="ask_where is one of"):
        a_trip(tmp_path / "bad", ask_where=4, **common)
    assert not any((tmp_path / name / "trip").exists() for name in ("u", "row0", "bad"))
    trip = a_trip(tmp_path / "row", oracle=Relay(Body()), oracle_row=ORACLE_ASK_WHERE, ask_where=1, **common)
    assert trip.setting == ORACLE_ASK_WHERE and trip.variant == "map2world_u" and not trip.tells_pose and trip.start_pose is None
    assert {"true_pose", "tool_result:ask_where"} <= set(trip.sees) and "told_route" not in trip.sees
    assert trip.tools == ("observe", "step", "ask_where") and trip.reads == 0


def test_navigate_hands_the_trip_the_count_and_its_row_and_refuses_the_tool_elsewhere(tmp_path, monkeypatch, capsys, opened):
    """The runner's plan cannot see the setting; navigate can: the tool in setting U and the row without a question are refused there
    with their words, nothing written and nothing connected. Control: the row with 1 question hands the trip the count, the row and
    a declaration that shows the tool's result and the true pose."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    import mapnav_eval.sim.client
    monkeypatch.setattr(mapnav_eval.sim.client, "OracleClient", lambda path: SimpleNamespace(read=None, close=lambda: None))
    socket = tmp_path / "relay.sock"
    socket.write_text("")
    row = ["--oracle-socket", str(socket), "--oracle-row", ORACLE_ASK_WHERE]
    (tmp_path / "u").mkdir()
    assert cli.main(u_argv(tmp_path / "u") + ["--ask-where", "1"]) == 2
    assert mip_nav.trip.ASK_WHERE_NEEDS_ROW.format(questions=1, setting="U") in capsys.readouterr().err
    (tmp_path / "zero").mkdir()
    assert cli.main(u_argv(tmp_path / "zero") + row) == 2
    assert mip_nav.trip.ASK_WHERE_ROW_NEEDS_QUESTIONS in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "u" / "trip").exists() and not (tmp_path / "zero" / "trip").exists()
    (tmp_path / "row").mkdir()
    assert cli.main(u_argv(tmp_path / "row") + row + ["--ask-where", "1"]) == 0, capsys.readouterr().err
    (handed,) = trips
    assert handed["ask_where"] == 1 and handed["oracle_row"] == ORACLE_ASK_WHERE and handed["start_pose"] is None
    assert {"true_pose", "tool_result:ask_where"} <= set(handed["sees"]) and "told_route" not in handed["sees"]


def test_a_blank_or_withheld_map_refuses_the_tool_on_each_path(tmp_path, monkeypatch, capsys, opened):
    """The answer is a place on the map picture: a white picture has none to point at, and a withheld map no picture. The plan's
    check, navigate and the trip refuse ask_where with map_condition blank or withheld, naming it, before any record (as the
    tracked position needs a shown map). Control: the shown map is admitted on each path."""
    needs = mip_nav.trip.ASK_WHERE_NEEDS_SHOWN
    for condition, extra in (("blank", {}), ("withheld", {"map_text": "none"})):
        status, err = check({"ask_where": "1", "map_condition": condition, **extra}, capsys)
        assert status == 2 and err.startswith(needs.format(questions=1, map_condition=condition)), condition
    assert check({"ask_where": "1"}, capsys)[0] == 0                                              # control: shown
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "blank", map_blank=True, step_actions=("localize",), position="off", oracle=Relay(Body()),
               oracle_row=ORACLE_ASK_WHERE, ask_where=1)
    assert str(refused.value) == needs.format(questions=1, map_condition="blank") and not (tmp_path / "blank" / "trip").exists()
    assert a_trip(tmp_path / "shown", step_actions=("localize",), position="off", oracle=Relay(Body()),
                  oracle_row=ORACLE_ASK_WHERE, ask_where=1).ask_where == 1                       # control: shown
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    socket = tmp_path / "relay.sock"
    socket.write_text("")
    (tmp_path / "nav").mkdir()
    argv = u_argv(tmp_path / "nav") + ["--oracle-socket", str(socket), "--oracle-row", ORACLE_ASK_WHERE, "--ask-where", "1"]
    argv = [*argv, "--map-condition", "blank"] if "--map-condition" not in argv else argv
    argv[argv.index("--map-condition") + 1] = "blank"
    assert cli.main(argv) == 2 and needs.format(questions=1, map_condition="blank") in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "nav" / "trip").exists()


def test_by_default_the_gate_is_open_and_names_its_decision():
    """Unpatched (the switch as the code sets it: docs/DECISIONS.md fw-65, decided by the lead of the repair): no problem is found.
    The gate's one sentence names the switch and fw-65, and is no word a model reads (it is not in the list)."""
    assert T.ASK_WHERE_WORDS_APPROVED is True and T.ask_where_offer_problems() == []
    assert "are switched off" in T.ASK_WHERE_GATE and "ASK_WHERE_WORDS_APPROVED is False" in T.ASK_WHERE_GATE
    assert "fw-65" in T.ASK_WHERE_GATE and T.ASK_WHERE_GATE.count(". ") == 0 and not T.ASK_WHERE_GATE.endswith(".")
    assert T.ASK_WHERE_GATE not in {text for _, text, _ in T.ask_where_model_words()}


def test_closed_the_switch_refuses_the_option_on_each_path_before_any_record(tmp_path, capsys, monkeypatch):
    """Switched off (a patch of the module's flag, as before fw-65): the plan's check, MipNavTrip (no folder made), the overrides and
    the env's verb each refuse in the gate's sentence. Control: ask_where 0 is admitted as before."""
    monkeypatch.setattr(T, "ASK_WHERE_WORDS_APPROVED", False)
    assert T.ASK_WHERE_WORDS_APPROVED is False and T.ask_where_offer_problems() == [T.ASK_WHERE_GATE]
    status, err = check({"ask_where": "1"}, capsys)
    assert status == 2 and err.startswith("ask_where: " + T.ASK_WHERE_GATE + " (options ")
    assert check({"ask_where": "0"}, capsys)[0] == 0                                              # control
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t", step_actions=("localize",), position="off", oracle=Relay(Body()), oracle_row=ORACLE_ASK_WHERE,
               ask_where=1)
    assert str(refused.value) == "ask_where: " + T.ASK_WHERE_GATE and not (tmp_path / "t" / "trip").exists()
    with pytest.raises(ValueError) as refused:
        overrides(ask_where=1)
    assert str(refused.value) == T.ASK_WHERE_GATE
    env, _, _, relay = an_env(tmp_path / "env")
    env.called("ask_where", {})
    assert env.ask_where_call() == {"over": True} and T.ASK_WHERE_GATE in str(env.ended) and relay.reads == []
    assert T.model_offer_problems(["ask_where"]) == [T.ASK_WHERE_GATE]


def test_the_tool_s_words_are_listed_and_hashed():
    """Every text the tool adds to a run of setting U but the told position (O75's), in order, hashed: what a decision row names
    (docs/DECISIONS.md fw-66: the lead's, not the owner's own yes). The row's rule on questions is one of them since 19 Dec 2026."""
    names = [name for name, _, _ in T.ask_where_model_words()]
    assert names == ["ASK_WHERE_DESCRIPTION", "ASK_WHERE_BRIEFING_LINE", "ASK_WHERE_AUTONOMY_RULE", "ASK_WHERE_LEFT",
                     "ASK_WHERE_NONE_LEFT"]
    assert len(T.ask_where_model_words_sha256()) == 64 and json.dumps(T.ask_where_model_words())
    assert T.ask_where_left(0) == "Questions left: 0." and T.ask_where_briefing_line(2).endswith(": 2.")
    for bad in (0, -1, True, 1.0):
        with pytest.raises(ValueError):
            T.ask_where_briefing_line(bad)
    with pytest.raises(ValueError):
        T.ask_where_left(-1)
