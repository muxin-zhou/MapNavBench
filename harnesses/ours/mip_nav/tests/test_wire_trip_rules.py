"""The wire of free trips with the trip rules (round 3 T22, mip_nav's ``trip_rules``), the gate patched open in this test's own process
(the switch as the code sets it is closed: nobody has approved the words; MIP's processes read no flag: the trip hands them the line
and the env the sentence): the requests the real pinned Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. No
model is called.

Each told trip has a twin: the same moves and options with trip_rules untold. Trips: setting U, setting K, the oracle level, the owned
map (working_map graph), the no-map briefing, the card version (the default run's), the map gap (stated, beside it in both twins),
and a cell whose outside tool's motion fails the step's bounds. Each script but the outside tool's has a step its check refuses whole.
Request by request, the told trip less exactly what ``trip_rules_model_words`` lists, put in the places the list names, equals its
twin byte for byte (the patterns are built from the list itself): one line in the system prompt, once, directly after the arrival
rule's line; the end of each whole-step refusal. Every trip's ledger leaves the walk unbounded (the walk cap null, as the runner
gives it): the trip refuses told otherwise."""
import copy
import json
from pathlib import Path
import re

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.robot_card import card_path, load_card
from mapnav_toolkit.testing.fake_world import Box, FakeParams

from mip_nav.trip import MipNavBudgets, seat_clients

from standin import needs_mip, run
from test_trip_rules_run import L_STAR, _leaks, make_spec, switched_in_the_harness_s_process
from test_wire import BUDGET_USD
from test_wire_graph import named
from test_wire_tracked import scaled_reading
from graph_fixture import yard_reading
from wire_capture import Relay

SIZE = (800, 400)
LU = ("localize", "declare_unreachable")
LISTED = {name: text for name, text, _ in T.trip_rules_model_words()}
WORDS_SHA256 = "6dc6f8d3f7ae6477b45b1417e36b85e98eb3c189e8676cb28e03a7ddb9d70a66"      # test_trip_rules_words.py's pin
ARRIVAL = "- You succeed only if you declare arrival while within 3 meters of the destination"
BAD = ["step", {"actions": [{"turn": 30}, {"walk": 99}]}]          # refused whole by the check: its second walk is past the bound
REFUSAL = "actions[1]: walk takes meters, 0 < m <= 20"             # the check's words for it, today's (no full stop of its own)
PLAIN = [["observe", {"target": "world"}], BAD, ["observe", {"target": "map"}], ["step", {"actions": [{"turn": 30}]}],
         ["step", {"actions": [{"declare_arrival": "the field is here"}]}]]
NO_MAP = [["observe", {"target": "world"}], BAD, ["step", {"actions": [{"turn": 30}]}],
          ["step", {"actions": [{"declare_arrival": "the field is here"}]}]]
GRAPH = [["observe", {"target": "world"}], BAD, ["observe", {"target": "map"}],
         ["step", {"actions": [{"localize": [200, 200]}, {"turn": 30}]}],
         ["step", {"actions": [{"declare_arrival": "the field is here"}]}]]
# map2world_free_tool's outside go_to answers [{"turn": 30}, {"walk": 2.5}] (mip/tools/map2world/example_outside_tool.py): with the
# longest walk 2 m its motion fails the step's bounds at step.py's own check of it, once after a turn ran, once as the first action.
OUTSIDE = [["observe", {"target": "world"}], ["step", {"actions": [{"turn": 30}, {"go_to": 1}]}], ["step", {"actions": [{"go_to": 1}]}],
           ["step", {"actions": [{"declare_arrival": "the field is here"}]}]]
CASES = {       # name: (moves, options): each told, and its twin untold
    "u": (PLAIN, dict(parse=scaled_reading(), step_actions=LU)),
    "k": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, start_pose="START_POSE")),
    "oracle": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, oracle="ORACLE")),
    "graph": (GRAPH, dict(parse=yard_reading(), working_graph=True, step_actions=LU)),
    "no_map": (NO_MAP, dict(map_condition="withheld", step_actions=("declare_unreachable",))),
    "card": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, card="CARD")),
    "map_gap": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, map_gap="stated")),
    "outside_tool": (OUTSIDE, dict(parse=scaled_reading(), step_actions=LU, cell="map2world_free_tool",
                                   budgets=MipNavBudgets(longest_walk_m=2.0))),
}
REFUSING = [name for name, (moves, _) in CASES.items() if BAD in moves]
# The runner check's control (test_wire_map_gap.py's ``mark`` trip): told with the measured arrival, whose declaration shows the
# navigator depth_point, a channel told's options alone do not declare. A trip of its own, read alone (no twin).
WALL = Box(4.3, 4.7, -10.0, 10.0, height_m=2.0)
MARK = [["observe", {"target": "world"}], ["observe", {"target": "map"}],
        ["step", {"actions": [{"declare_arrival": {"evidence": "the wall", "view": "ahead", "point": [320, 180]}}]}],     # too far
        ["step", {"actions": [{"declare_unreachable": "the wall is in the way"}]}]]
MARK_OPTIONS = dict(parse=scaled_reading(), step_actions=LU, arrival_mark="depth", boxes=(WALL,),
                    params=FakeParams(width_px=960, height_px=540))


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    from standin import START_POSE, StandInOracle
    options = {**options, **{k: v for k, v in (("start_pose", START_POSE), ("oracle", StandInOracle))
                             if options.get(k) in ("START_POSE", "ORACLE")}}
    if options.get("card") == "CARD":
        options["card"] = load_card(card_path("go2_harness"))
    relay = Relay(folder / "wire")
    try:       # the walk unbounded by the ledger, as under the runner's --caps (walk cap null): told refuses a bounded one
        result, events, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD, max_distance_m=None)), map_size=SIZE, **options)
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [named(r.json()) for r in relay.messages()], "result": result, "events": events}


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    assert T.TRIP_RULES_WORDS_APPROVED is False                    # the code's: closed; opened in this process only, below
    out = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)
        for name, (moves, options) in CASES.items():
            out[name] = a_trip(tmp_path_factory.mktemp(f"wire_trip_rules_{name}"), moves, trip_rules="told", **options)
            out[f"{name}_untold"] = a_trip(tmp_path_factory.mktemp(f"wire_trip_rules_{name}_untold"), moves, **options)
    assert T.TRIP_RULES_WORDS_APPROVED is False
    return out


@pytest.fixture(scope="module")
def mark_trip(tmp_path_factory):
    needs_mip()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)
        trip = a_trip(tmp_path_factory.mktemp("wire_trip_rules_mark"), MARK, trip_rules="told", **MARK_OPTIONS)
    assert T.TRIP_RULES_WORDS_APPROVED is False
    return trip


def texts(body):
    """Every harness text of a request as the model reads it, with where it is: the system blocks, each tool's description, and every
    text of every user message (tool results and the CLI's own). The model's own replies are left out (the script's words)."""
    out = [("system", b["text"]) for b in body["system"] if isinstance(b, dict) and isinstance(b.get("text"), str)]
    out += [("tool", tool.get("description") or "") for tool in body["tools"]]
    for message in body["messages"]:
        if message["role"] != "user":
            continue
        blocks = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                content = block.get("content")
                parts = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
                out += [("result", part.get("text")) for part in parts if part.get("type") == "text"]
            elif isinstance(block, dict) and block.get("type") == "text":
                out.append(("user", block["text"]))
    return out


def without_the_option(body, listed=LISTED):
    """A request less exactly what the option may add, each text as the list holds it, in the place the list names: the rule line, a
    line of its own directly after the arrival rule's line in the system prompt (taken out with its newline, once in the whole system
    prompt); and at the end of a tool result that is a whole-step refusal, the sentence, with the full stop before it (the refusals
    here end with none of their own). What is not in ``listed`` is not stripped."""
    body = copy.deepcopy(body)
    line = listed.get("TRIP_RULES_LINE")
    for block in body["system"]:
        if line is not None and isinstance(block, dict) and isinstance(block.get("text"), str):
            block["text"] = re.sub(r"(\n" + re.escape(ARRIVAL) + r"[^\n]*\n)" + re.escape(line) + r"\n", r"\1", block["text"], count=1)
    end = listed.get("TRIP_RULES_FULL_STOP", "") + listed.get("TRIP_RULES_NOTHING_DONE", "")
    if listed.get("TRIP_RULES_NOTHING_DONE"):
        for message in body["messages"]:
            for block in message["content"] if message["role"] == "user" and isinstance(message["content"], list) else []:
                if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                    continue
                if isinstance(block.get("content"), str) and block["content"].endswith(end):
                    block["content"] = block["content"][:-len(end)]
                for part in block.get("content") or [] if isinstance(block.get("content"), list) else []:
                    if part.get("type") == "text" and part["text"].endswith(end):
                        part["text"] = part["text"][:-len(end)]
    return body


# ----- a, b: the twins differ by the listed words in their listed places alone ---------------------------------------------------
@pytest.mark.parametrize("name", list(CASES))
def test_every_text_the_option_adds_is_in_the_words_list_and_nothing_else_differs(wire, name):
    """Request by request, the told trip's whole request (every field: the system prompt, the tools with their descriptions and input
    schemas, every message, the settings; the trips' random parts named), less what the list holds in the places it names, equals its
    twin's byte for byte. Controls: as sent they differ in every request (the line is in each system prompt); a list without the words
    strips nothing; no field of a twin's request holds a listed text but the full stop."""
    on, off = wire[name]["bodies"], wire[f"{name}_untold"]["bodies"]
    assert len(on) == len(off) >= len(CASES[name][0])
    for i, (a, b) in enumerate(zip(on, off)):
        assert a != b, i                                                            # control: the option shows in every request
        assert without_the_option(a) == b, i                                       # whole requests, every field
        assert without_the_option(a, listed={}) != b, i                            # control: nothing listed, nothing stripped
    for body in off:
        assert not any(text in json.dumps(body, ensure_ascii=False) for key, text in LISTED.items() if key != "TRIP_RULES_FULL_STOP")


@pytest.mark.parametrize("name", list(CASES))
def test_the_line_is_sent_once_in_the_system_prompt_directly_after_the_arrival_rule_and_nowhere_else(wire, name):
    """Each request holds the rule line exactly once, in the system prompt, directly after the arrival rule's line and before the next
    rule, never in a tool's description, a tool result or a message of the client's."""
    line = LISTED["TRIP_RULES_LINE"]
    for i, body in enumerate(wire[name]["bodies"]):
        found = [(where, t.count(line)) for where, t in texts(body) if line in t]
        assert found == [("system", 1)], (i, found)
    off = "\n".join(t for where, t in texts(wire[f"{name}_untold"]["bodies"][0]) if where == "system").split("\n")
    on = "\n".join(t for where, t in texts(wire[name]["bodies"][0]) if where == "system").split("\n")
    (at,) = [i + 1 for i, text in enumerate(off) if text.startswith(ARRIVAL)]
    assert on == [*off[:at], line, *off[at:]] and on[at - 1].startswith(ARRIVAL) and on[at + 1].startswith("- ")


# ----- c, d: the refused step's sentence, where and only where nothing ran --------------------------------------------------------
def results(body):
    return [t for where, t in texts(body) if where == "result"]


@pytest.mark.parametrize("name", REFUSING)
def test_a_step_refused_whole_ends_with_the_sentence_and_its_twin_s_does_not(wire, name):
    """The last request holds the step refused whole as its tool result: told, the check's words, one full stop, then the sentence;
    the twin's, the check's words alone (today's). No other result of either trip holds the sentence."""
    told, untold = results(wire[name]["bodies"][-1]), results(wire[f"{name}_untold"]["bodies"][-1])
    sentence = LISTED["TRIP_RULES_NOTHING_DONE"]
    assert [t for t in told if sentence in t] == [REFUSAL + ". Nothing in this step was done."]
    assert REFUSAL in untold and not any(sentence.strip() in t for t in untold)


def test_an_outside_tool_s_failed_motion_after_a_turn_and_as_the_first_action_says_no_sentence(wire):
    """map2world_free_tool's go_to with the longest walk 2 m: its motion (a 2.5 m walk) fails the step's bounds at step.py's own check
    of it. After a turn ran, the step's result says the turn ran and names the error; as the first action, the step's error alone. In
    neither is the sentence sent (something did run, or the outside tool was called), told or untold; the two trips' requests are
    twins (the test above). Control: the error is the bound's (so the instrument sees the failure)."""
    sentence = LISTED["TRIP_RULES_NOTHING_DONE"].strip()
    told = results(wire["outside_tool"]["bodies"][-1])
    ran = [json.loads(t) for t in told if t.startswith("{") and '"error"' in t]
    assert len(ran) == 1 and ran[0]["ran"] == 1 and "0 < m <= 2" in ran[0]["error"]
    errors = [t for t in told if t.startswith("step error: ")]
    assert len(errors) == 1 and "0 < m <= 2" in errors[0]
    every = json.dumps([texts(body) for key in ("outside_tool", "outside_tool_untold") for body in wire[key]["bodies"]])
    assert sentence not in every


# ----- e: the records -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CASES))
def test_the_records_name_the_option_and_the_twin_s_do_not(wire, name):
    """trip_start's x names told, result.json's trip_rules its value and the words' sha256 (the pin); the twin's name neither, and the
    twins' result keys are the told trip's but for trip_rules. Both trips end as their script says."""
    trip, twin = wire[name], wire[f"{name}_untold"]
    start, = [e for e in trip["events"] if e["kind"] == "trip_start"]
    twin_start, = [e for e in twin["events"] if e["kind"] == "trip_start"]
    assert start["x"]["trip_rules"] == "told" and "trip_rules" not in twin_start["x"]
    assert trip["result"]["trip_rules"] == {"value": "told", "words_sha256": WORDS_SHA256} == {
        "value": "told", "words_sha256": T.trip_rules_model_words_sha256()}
    assert json.loads((trip["trip"] / "result.json").read_text())["trip_rules"] == trip["result"]["trip_rules"]
    assert "trip_rules" not in twin["result"] and set(trip["result"]) - set(twin["result"]) == {"trip_rules"}
    assert trip["result"]["termination"] == twin["result"]["termination"] == "declared_arrival"


# ----- f: the runner's check of a run -------------------------------------------------------------------------------------------
def test_the_runner_s_check_of_a_run_passes_the_trips_by_the_options_the_runner_s_plan_resolves(wire, mark_trip, tmp_path, monkeypatch):
    """The runner's own check of a run's channels (``conformance.run_channel_problems``, the one ``./mapnav conformance``'s runner
    trip makes) passes the told trips' own records with a report whose options are those the runner's plan resolves for them (make_spec:
    the harness's real check, in a process of its own, the gate opened there by a sitecustomize): the option shows the navigator
    nothing new; the untold twin passes by the untold options. Control (test_wire_map_gap.py's): the told trip with the measured
    arrival, which shows the navigator depth_point, is refused by the options of told alone, naming depth_point (the check sees a
    channel the options do not declare), and passes by told's with arrival_mark depth."""
    from mip_nav import cli
    from mapnav_runner import conformance, designs
    design = designs.get("mip_nav")
    with monkeypatch.context() as patch:
        switched_in_the_harness_s_process(tmp_path, patch, True)
        told = make_spec({"trip_rules": "told"}).options
        told_graph = make_spec({"trip_rules": "told", "working_map": "graph"}).options
        told_gap = make_spec({"trip_rules": "told", "map_gap": "stated"}).options
        told_mark = make_spec({"trip_rules": "told", "arrival_mark": "depth"}).options
    untold = make_spec({}).options
    assert told["trip_rules"] == "told" and untold["trip_rules"] == "untold"
    for name, options in (("u", told), ("card", told), ("map_gap", told_gap), ("graph", told_graph), ("u_untold", untold)):
        assert conformance.run_channel_problems(design, {"config": {"options": options}}, wire[name]["trip"] / "events.jsonl") == [], name
    mark = mark_trip["trip"] / "events.jsonl"
    assert mark_trip["result"]["termination"] == "declared_unreachable" and told_mark["arrival_mark"] == "depth"
    assert conformance.run_channel_problems(design, {"config": {"options": told}}, mark) == [
        f"navigator was sent 'depth_point', which its declaration {list(cli.NAVIGATOR.sees)} does not name"]       # control
    assert conformance.run_channel_problems(design, {"config": {"options": told_mark}}, mark) == []


# ----- g: the method folder -----------------------------------------------------------------------------------------------------
TEXT_FILES = (".json", ".jsonl", ".txt", ".log", ".yaml", ".md")


def text_files(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix in TEXT_FILES)


@pytest.mark.parametrize("name", list(CASES))
def test_the_told_method_folder_holds_no_cap_or_length(wire, name):
    """No text file of the told trip's folder (or its twin's) holds the walk cap's value or the made episode's shortest walk
    (test_trip_rules_run's distinctive marks, ``_leaks``). A free trip is given no episode, so these marks are absent by construction:
    this holds the folder to it; the runner's command for a planned episode with that shortest walk is searched in
    test_trip_rules_run.py. Control: the folder has text files to search, and the search finds a mark where one is written."""
    for root in (wire[name]["trip"], wire[f"{name}_untold"]["trip"]):
        found = text_files(root)
        assert found, root                                                                       # control: something searched
        for path in found:
            assert _leaks(path.read_text(encoding="utf-8", errors="replace")) == [], path
    assert repr(L_STAR) in _leaks(f"walked {L_STAR} m")                                          # control: the search sees a mark
