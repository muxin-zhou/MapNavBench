"""The door action (fw-27 (1)): ``open_door`` as an optional step action (one sentence, the coordinator's draft for the
owner, byte for byte) and as a registry tool served by ``ActionTools.open_door`` through ``loop.execute`` to the
executor's door action, with a typed result and its refusal. Its words are the owner's, approved 2026-11-10
(docs/DECISIONS.md fw-32 (a) to (d)), and every path offers it to a model: no flag, no gate."""
import pytest

from mapnav_agent import tools as T
from mapnav_agent.actions import ActionTools, ToolCalls
from mapnav_agent.events import EventLog
from mapnav_agent.event_check import read_events, row_problems
from mapnav_agent.tools import HARNESS, NO_DOOR, OK, REFUSED, REGISTRY, ToolRequest, step_parts, step_problems

# fw-32's words, written out (not the constants): (a) the step sentence, (b) the tool description, (c) the refusal,
# (d) the success text
SENTENCE = ('{"open_door": true} = open the closed door in front of the robot; the robot must face the door and be '
            'close to it')
DESCRIPTION = "open the closed door in front of the robot; the robot must face the door and be close to it"
REFUSAL = "open_door: there is no closed door close in front of the robot"
OPENED = "opened"


def test_its_words_are_fw_32_s_byte_for_byte_and_no_flag_holds_them_back():
    assert T.OPTIONAL_STEP_ACTIONS[T.OPEN_DOOR] == (SENTENCE, REFUSAL)
    # the gate is removed with the owner's yes (fw-32): no flag and no gate text is left to flip or to read
    assert not any(hasattr(T, name) for name in ("OPEN_DOOR_WORDS_APPROVED", "OPEN_DOOR_GATE"))
    # the registry tool's description is (b), the same words after step's "="
    assert T.OPEN_DOOR_TOOL.description == DESCRIPTION == SENTENCE.split(" = ", 1)[1]
    assert T.OPEN_DOOR_TOOL.json_schema()["description"].startswith(DESCRIPTION)


def _executor_tools(tmp_path):
    return ActionTools(_Executor([{"opened": True, "reason": None}]), trip_dir=tmp_path)


def test_every_path_offers_open_door_to_a_model_and_harness_code_calls_it_too(tmp_path):
    """Every way a model could be offered the action takes it: a model's tool calls, the tools a trip offers a role
    (its trip_start row, the schemas sent with a call), step's text; harness code (no model) calls it as before."""
    from mapnav_agent.events import offered_tool_schemas, trip_start_data
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="t")
    ToolCalls(REGISTRY.allow("look", "open_door"), _executor_tools(tmp_path), events, by=T.MODEL)
    row = trip_start_data(harness="t", setting="U", roles={"navigator": {"model": "m", "backend": "b"}},
                          tools={"navigator": ["look", "open_door"]}, prompt_dir=tmp_path, version="0")
    assert [t["name"] for t in row["tools"]] == ["look", "open_door"]

    class Started:
        trip_start = {"tools": [{"role": "navigator", "name": "open_door"}]}
    assert offered_tool_schemas(Started(), "navigator")[0]["description"].startswith(DESCRIPTION)
    assert SENTENCE in step_parts(20.0, 3.0, ("open_door",))[0]
    harness = ToolCalls(REGISTRY.allow("open_door"), _executor_tools(tmp_path), events, by=HARNESS)
    assert harness.call(ToolRequest("open_door", {})).status == OK          # harness code (no model) calls it
    events.close()


def test_a_model_s_call_is_served_and_answered_in_fw_32_s_words(tmp_path):
    """A model's call (``ToolCalls`` by ``MODEL``, the path that reads the registry tool's own texts, (b) and (d)):
    its success text is "opened"."""
    from mapnav_agent.events import offered_tool_schemas, trip_start_data
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="t")
    calls = ToolCalls(REGISTRY.allow("open_door"), _executor_tools(tmp_path), events, by=T.MODEL)
    served = calls.call(ToolRequest("open_door", {}))
    assert (served.status, served.text) == (OK, OPENED)
    row = trip_start_data(harness="t", setting="U", roles={"navigator": {"model": "m", "backend": "b"}},
                          tools={"navigator": ["open_door"]}, prompt_dir=tmp_path, version="0")
    assert [t["name"] for t in row["tools"]] == ["open_door"]

    class Started:
        trip_start = row
    assert offered_tool_schemas(Started(), "navigator")[0]["description"].startswith(DESCRIPTION)
    events.close()


def test_open_door_asks_no_gate_and_the_working_map_s_switch_still_does(monkeypatch):
    """No gate is left for open_door. ``model_offer_problems`` stays, for the working map's switch: on (fw-35), it
    offers everything; switched off (a patch in this process), it refuses the loop's names and still offers open_door."""
    assert T.model_offer_problems(("open_door", "remark")) == []                     # both on
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", False)
    assert T.model_offer_problems(("open_door",)) == []
    assert T.model_offer_problems(("localize", "declare_unreachable")) == []
    assert T.model_offer_problems(("open_door", "remark")) == [T.WORKING_MAP_LOOP_GATE]
    assert step_parts(20.0, 3.0, ("open_door",))[0].count(SENTENCE) == 1


def test_with_the_default_actions_its_sentence_sits_between_turn_s_and_localize_s():
    """The place of (a) in step's text, the order of ``OPTIONAL_STEP_ACTIONS``, whatever order the actions are given in:
    right after turn's sentence, before localize's and declare_unreachable's (what a mip_nav run of open_door=yes reads)."""
    for given in (("localize", "declare_unreachable", "open_door"), ("open_door", "localize", "declare_unreachable")):
        text = step_parts(20.0, 3.0, given, (1143, 1006))[0]
        assert '(0 < |d| <= 180); ' + SENTENCE + '; {"localize": [x, y]} = ' in text
        assert text.index(SENTENCE) < text.index('{"declare_unreachable"')


def test_its_one_sentence_follows_turn_s_and_its_value_is_true():
    before, after = step_parts(20.0, 3.0)
    door, door_after = step_parts(20.0, 3.0, ("open_door",))
    turn_end = "(0 < |d| <= 180); "
    assert door_after == after and door == before.replace(turn_end, turn_end + SENTENCE + "; ")
    assert step_problems([{"open_door": True}], max_cap_m=20.0, max_actions=None, offered=("open_door",)) == []
    shapes = ('must be {"walk": m}, {"turn": d}, {"open_door": true} or {"declare_arrival": "<what shows you are '
              'there>"}')
    assert step_problems([{"open_door": "yes"}, {"open_door": 1}], max_cap_m=20.0, max_actions=None,
                         offered=("open_door",)) == [f"actions[0]: {shapes}", f"actions[1]: {shapes}"]
    assert step_problems([{"open_door": True}], max_cap_m=20.0, max_actions=None) == [
        'actions[0]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}']


class _Executor:
    last_observation = None

    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def capture(self):
        raise AssertionError("open_door captures nothing")

    def open_door(self):
        self.calls += 1
        return self.answers.pop(0)


def test_the_tool_serves_the_executor_s_door_action_its_refusal_in_fw_32_s_words(tmp_path):
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="t")
    executor = _Executor([{"opened": False, "reason": "no_door_in_reach"}, {"opened": True, "reason": None}])
    calls = ToolCalls(REGISTRY.allow("open_door"), ActionTools(executor, trip_dir=tmp_path), events, by=HARNESS)
    refused = calls.call(ToolRequest("open_door", {}))
    assert refused.status == REFUSED and refused.code == NO_DOOR and refused.text == REFUSAL
    opened = calls.call(ToolRequest("open_door", {}))
    assert opened.status == OK and opened.value == {"outcome": "opened"} and executor.calls == 2
    events.close()
    rows = read_events(tmp_path / "events.jsonl")
    assert [r["data"]["code"] for r in rows if r["kind"] == "tool_result"] == [NO_DOOR, None]
    assert all(row_problems(r) == [] for r in rows)          # no_door is a code of the events schema


def test_a_handler_whose_executor_has_no_door_action_cannot_serve_it(tmp_path):
    class NoDoor:
        last_observation = None

        def capture(self):
            return None
    with pytest.raises(ValueError, match="does not serve open_door"):
        REGISTRY.allow("open_door").check_handler(ActionTools(NoDoor(), trip_dir=tmp_path))


def test_an_opened_door_drops_the_last_look_and_a_refused_one_keeps_it(tmp_path):
    """B1 (round 3 O-a fix pass): the last look shows the leaf standing, so once a door opens a pixel walk needs a new
    look (the controller takes its own fresh capture: toolkit test_point_controller.py); a refused call changes nothing."""
    look = object()
    for opened in (False, True):
        tools = ActionTools(_Executor([{"opened": opened, "reason": None if opened else "no_door_in_reach"}]),
                            trip_dir=tmp_path)
        tools.seen, tools.seen_views, tools.moved_since_look = look, {"front": {}}, False
        if opened:
            assert tools.open_door().text == OPENED
            assert (tools.seen, tools.seen_views, tools.moved_since_look) == (None, {}, True)
        else:
            with pytest.raises(T.ToolRefusal):
                tools.open_door()
            assert (tools.seen, tools.seen_views, tools.moved_since_look) == (look, {"front": {}}, False)
