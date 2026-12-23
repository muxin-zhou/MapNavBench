"""The wire of free trips with the map gap (round 3 T12, mip_nav's ``map_gap``), with no patch: the gate as the code sets it, on since
the owner's yes for test rows (docs/DECISIONS.md fw-47; MIP's processes read no flag: the trip hands them the words): the requests the
real pinned Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. No model is called.

Each option trip has a twin: the same moves and options with map_gap off. Trips: stated in setting U, in setting K, at the oracle
level, with working_map graph, with arrival_mark depth, with position tracked, with a blank map (O40: its briefing is the shown
one's); stated_reading with map_text parse and with map_text list. Request by request, the option trip less exactly what
``map_gap_model_words`` lists, put in the places the list names, equals its twin byte for byte (the patterns are built from the list
itself): under stated one added line in the system prompt, once, first in the paragraph after the request; under
stated_reading that, and in each map turn the line before the reading replaced, the reading after it byte for byte the twin's."""
import copy
import json
import re

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.testing.fake_world import Box, FakeParams

from mip_nav.trip import seat_clients

from graph_fixture import yard_reading
from standin import needs_mip, run
from test_wire import BUDGET_USD
from test_wire_graph import named
from test_wire_tracked import scaled_reading
from wire_capture import Relay

SIZE = (800, 400)
LU = ("localize", "declare_unreachable")
LISTED = {name: text for name, text, _ in T.map_gap_model_words()}
BASE_HEAD = "this is the topological map of your map:"         # observe's own line before the reading (mip/tools/map2world/observe.py)
PLAIN = [["observe", {"target": "world"}], ["observe", {"target": "map"}], ["step", {"actions": [{"turn": 30}]}],
         ["observe", {"target": "map"}], ["step", {"actions": [{"declare_arrival": "the field is here"}]}]]
GRAPH = [["observe", {"target": "world"}], ["observe", {"target": "map"}],
         ["step", {"actions": [{"localize": [200, 200]}, {"turn": 30}]}],
         ["step", {"actions": [{"declare_arrival": "the field is here"}]}]]
TRACKED = [["observe", {"target": "world"}], ["observe", {"target": "map"}],
           ["step", {"actions": [{"at": {"point": [400, 200], "facing": 0}}, {"turn": 30}]}], ["observe", {"target": "map"}],
           ["step", {"actions": [{"at": "tracked"}, {"declare_arrival": "the field is here"}]}]]
WALL = Box(4.3, 4.7, -10.0, 10.0, height_m=2.0)
MARK = [["observe", {"target": "world"}], ["observe", {"target": "map"}],
        ["step", {"actions": [{"declare_arrival": {"evidence": "the wall", "view": "ahead", "point": [320, 180]}}]}],     # too far
        ["step", {"actions": [{"declare_unreachable": "the wall is in the way"}]}]]
CASES = {       # name: (moves, options, map_gap)
    "u": (PLAIN, dict(parse=scaled_reading(), step_actions=LU), "stated"),
    "k": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, start_pose="START_POSE"), "stated"),
    "oracle": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, oracle="ORACLE"), "stated"),
    "graph": (GRAPH, dict(parse=yard_reading(), working_graph=True, step_actions=LU), "stated"),
    "mark": (MARK, dict(parse=scaled_reading(), step_actions=LU, arrival_mark="depth", boxes=(WALL,),
                        params=FakeParams(width_px=960, height_px=540)), "stated"),
    "tracked": (TRACKED, dict(parse=scaled_reading(), position="tracked", step_actions=("at", "declare_unreachable")), "stated"),
    "blank": (PLAIN, dict(map_condition="blank", step_actions=LU), "stated"),
    "reading": (PLAIN, dict(parse=scaled_reading(), step_actions=LU), "stated_reading"),
    "reading_list": (PLAIN, dict(parse=yard_reading(), map_text="list", step_actions=LU), "stated_reading"),
}


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    from standin import START_POSE, StandInOracle
    options = {**options, **{k: v for k, v in (("start_pose", START_POSE), ("oracle", StandInOracle))
                             if options.get(k) in ("START_POSE", "ORACLE")}}
    relay = Relay(folder / "wire")
    try:
        result, events, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_size=SIZE, **options)
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [named(r.json()) for r in relay.messages()], "result": result, "events": events}


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    assert T.MAP_GAP_WORDS_APPROVED is True                        # the code's (fw-47): no patch below
    out = {}
    for name, (moves, options, value) in CASES.items():
        out[name] = a_trip(tmp_path_factory.mktemp(f"wire_map_gap_{name}"), moves, map_gap=value, **options)
        out[f"{name}_off"] = a_trip(tmp_path_factory.mktemp(f"wire_map_gap_{name}_off"), moves, **options)
    assert T.MAP_GAP_WORDS_APPROVED is True
    return out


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
                out += [("result", part.get("text")) for part in block.get("content") or [] if part.get("type") == "text"]
            elif isinstance(block, dict) and block.get("type") == "text":
                out.append(("user", block["text"]))
    return out


def without_the_option(body, value, listed=LISTED):
    """A request less exactly what the option may add, each text as the list holds it, in the place the list names: the gap
    sentence, a line of its own at the start of the paragraph after the request in the system prompt (taken out with its newline,
    once in the whole system prompt); under stated_reading each map turn's line before the reading, put back as observe's own. What is
    not in ``listed`` is not stripped."""
    body = copy.deepcopy(body)
    sentence = listed.get("MAP_GAP_SENTENCE")
    for block in body["system"]:
        if sentence is not None and isinstance(block, dict) and isinstance(block.get("text"), str):
            block["text"] = re.sub(r'(\n"[^\n]*"\n\n)' + re.escape(sentence) + r"\n(?=[^\n])", r"\1", block["text"], count=1)
    head = listed.get("MAP_GAP_READING")
    if value == "stated_reading" and head is not None:
        for message in body["messages"]:
            for block in message["content"] if message["role"] == "user" and isinstance(message["content"], list) else []:
                for part in block.get("content") or [] if isinstance(block, dict) and block.get("type") == "tool_result" else []:
                    if part.get("type") == "text" and part["text"].startswith(head + "\n\n"):
                        part["text"] = BASE_HEAD + part["text"][len(head):]
    return body


@pytest.mark.parametrize("name", list(CASES))
def test_every_text_the_option_adds_is_in_the_words_list_and_nothing_else_differs(wire, name):
    """Request by request, the option trip's whole request (every field: the system prompt, the tools with their descriptions and
    input schemas, every message, the settings; the trips' random parts named), less what the list holds in the places it names,
    equals its twin's byte for byte (the T12 review's N2: a field outside the texts would pass a comparison of texts). Controls: as
    sent they differ in every request; a list without the sentence strips nothing; no field of a twin's request holds a listed
    text."""
    on, off = wire[name]["bodies"], wire[f"{name}_off"]["bodies"]
    value = CASES[name][2]
    assert len(on) == len(off) >= len(CASES[name][0])
    for i, (a, b) in enumerate(zip(on, off)):
        assert a != b, i                                                           # control: the option shows in every request
        assert without_the_option(a, value) == b, i                               # whole requests, every field
        assert without_the_option(a, value, listed={}) != b, i                     # control: nothing listed, nothing stripped
    for body in off:
        assert not any(text in json.dumps(body, ensure_ascii=False) for text in LISTED.values())


@pytest.mark.parametrize("name", list(CASES))
def test_the_sentence_is_sent_once_in_the_briefing_and_nowhere_else(wire, name):
    """Each request holds the gap sentence exactly once, in the system prompt, first in the paragraph after the request, directly
    before the sentence on where the robot is on the map, never in a tool's description or a result."""
    sentence = LISTED["MAP_GAP_SENTENCE"]
    for i, body in enumerate(wire[name]["bodies"]):
        found = [(where, t.count(sentence)) for where, t in texts(body) if sentence in t]
        assert found == [("system", 1)], (i, found)
    off = "\n".join(t for where, t in texts(wire[f"{name}_off"]["bodies"][0]) if where == "system")
    on = "\n".join(t for where, t in texts(wire[name]["bodies"][0]) if where == "system")
    lines = off.split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith('"') and line.endswith('"') and i + 2 < len(lines)) + 2
    assert on.split("\n") == [*lines[:at], sentence, *lines[at:]] and lines[at - 1] == ""
    where = "Your map marks your start: " if name == "k" else "The map does not show where you are"
    assert lines[at].startswith(where) and on.split("\n")[at + 1] == lines[at]


@pytest.mark.parametrize("name", list(CASES))
def test_the_reading_s_line_is_replaced_exactly_under_stated_reading(wire, name):
    """Under stated_reading every map turn's text after the picture starts with the reading's words, a blank line, then the twin's
    reading byte for byte, and observe's own line is sent nowhere; under stated the reading's words are sent nowhere and observe's
    own line is the twin's, in each map turn."""
    value = CASES[name][2]
    on, off = wire[name]["bodies"][-1], wire[f"{name}_off"]["bodies"][-1]
    head = LISTED["MAP_GAP_READING"]
    turns_on = [t for where, t in texts(on) if where == "result" and t.startswith((head + "\n\n", BASE_HEAD + "\n\n"))]
    turns_off = [t for where, t in texts(off) if where == "result" and t.startswith(BASE_HEAD + "\n\n")]
    expected = 0 if name == "blank" else sum(1 for tool, args in CASES[name][0] if args == {"target": "map"})    # a blank turn: no reading
    assert len(turns_on) == len(turns_off) == expected and (expected >= 1 or name == "blank")
    for a, b in zip(turns_on, turns_off):
        if value == "stated_reading":
            assert a == head + b[len(BASE_HEAD):] and a.count(head) == 1
        else:
            assert a == b
    every = json.dumps([texts(body) for body in wire[name]["bodies"]])
    assert (BASE_HEAD in every) == (value == "stated" and name != "blank") and (head in every) == (value == "stated_reading")


@pytest.mark.parametrize("name", list(CASES))
def test_the_records_name_the_option_and_the_twin_s_do_not(wire, name):
    """trip_start's x names the value, result.json's map_gap its value and the words' sha256; the twin's name neither, and the twins'
    result keys are the option trip's but for map_gap."""
    trip, twin = wire[name], wire[f"{name}_off"]
    value = CASES[name][2]
    start, = [e for e in trip["events"] if e["kind"] == "trip_start"]
    twin_start, = [e for e in twin["events"] if e["kind"] == "trip_start"]
    assert start["x"]["map_gap"] == value and "map_gap" not in twin_start["x"]
    assert trip["result"]["map_gap"] == {"value": value, "words_sha256": T.map_gap_model_words_sha256()}
    assert "map_gap" not in twin["result"] and set(trip["result"]) - set(twin["result"]) == {"map_gap"}
    ending = "declared_unreachable" if name == "mark" else "declared_arrival"        # each script's own last action
    assert trip["result"]["termination"] == twin["result"]["termination"] == ending


def test_the_runner_s_check_of_a_run_passes_the_trips_by_the_options_the_runner_s_plan_resolves(wire):
    """With no patch, the runner's own check of a run's channels (``conformance.run_channel_problems``, the one ``./mapnav
    conformance``'s runner trip makes) passes the stated and stated_reading trips' own records with a report whose options are those
    the runner's plan resolves for them (make_spec: the harness's real check, in a process of its own): the option shows the
    navigator nothing new. Control: the measured arrival's trip with map_gap stated is refused by the options of map_gap stated alone,
    naming depth_point (the check sees a channel the options do not declare), and passes by its own."""
    from mapnav_runner import conformance, designs, episode, machine
    from mip_nav import cli
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    stated, reading = spec({"map_gap": "stated"}).options, spec({"map_gap": "stated_reading"}).options
    assert stated["map_gap"] == "stated" and reading["map_gap"] == "stated_reading"
    design = designs.get("mip_nav")
    for name, options in (("u", stated), ("reading", reading), ("reading_list", spec({"map_gap": "stated_reading", "map_text": "list"}).options),
                          ("u_off", spec({}).options)):
        assert conformance.run_channel_problems(design, {"config": {"options": options}}, wire[name]["trip"] / "events.jsonl") == [], name
    mark = wire["mark"]["trip"] / "events.jsonl"
    assert conformance.run_channel_problems(design, {"config": {"options": stated}}, mark) == [
        f"navigator was sent 'depth_point', which its declaration {list(cli.NAVIGATOR.sees)} does not name"]       # control
    both = spec({"map_gap": "stated", "arrival_mark": "depth"}).options
    assert conformance.run_channel_problems(design, {"config": {"options": both}}, mark) == []


# ----- the T12 review's S1: under stated_reading no request names the reading "topological map" anywhere ------------------------
GO_TO = ("go_to", *LU)
# More trips that stated_reading admits, beyond CASES' two, for the rule below (no twins: they are read alone): K, the oracle level,
# list_xy, the owned map, the tracked position, the measured arrival, the odometry line, go_to, the card's fragments, a cell that
# attaches an outside tool (its own words between observe's and step's parts).
READING_CASES = {
    "k": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, start_pose="START_POSE")),
    "oracle": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, oracle="ORACLE")),
    "list_xy": (PLAIN, dict(parse=yard_reading(), map_text="list_xy", step_actions=LU)),
    "graph": (GRAPH, dict(parse=yard_reading(), working_graph=True, step_actions=LU)),
    "tracked": (TRACKED, dict(parse=scaled_reading(), position="tracked", step_actions=("at", "declare_unreachable"))),
    "mark": (MARK, dict(parse=scaled_reading(), step_actions=LU, arrival_mark="depth", boxes=(WALL,),
                        params=FakeParams(width_px=960, height_px=540))),
    "odometry": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, odometry="line")),
    "go_to": (PLAIN, dict(parse=scaled_reading(), step_actions=GO_TO, go_to="point")),
    "card": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, card="CARD")),
    "outside_tool": (PLAIN, dict(parse=scaled_reading(), step_actions=LU, cell="map2world_free_tool")),
}
ANOTHER_NAME = "topological map"


@pytest.fixture(scope="module")
def reading_trips(tmp_path_factory):
    from mapnav_toolkit.robot_card import card_path, load_card
    needs_mip()
    assert T.MAP_GAP_WORDS_APPROVED is True                        # the code's (fw-47): no patch below
    out = {}
    for name, (moves, options) in READING_CASES.items():
        if options.get("card") == "CARD":
            options = {**options, "card": load_card(card_path("go2_harness"))}
        out[name] = a_trip(tmp_path_factory.mktemp(f"wire_map_gap_reading_{name}"), moves, map_gap="stated_reading", **options)
    assert T.MAP_GAP_WORDS_APPROVED is True
    return out


def test_under_stated_reading_no_request_names_the_reading_a_topological_map_anywhere(wire, reading_trips):
    """The rule, not the case: in every stated_reading trip (CASES' parse and list trips, and READING_CASES: K, oracle, list_xy, the
    owned map, tracked, the measured arrival, odometry, go_to, the card, an outside tool's cell), no field of any request holds
    "topological map": not the system prompt, a tool's description or input schema, a tool result or a reminder of the client's (the
    whole request as sent, its JSON). Each trip ended as its script says, and its map turns hold the reading's words. Control: each
    twin with map_gap off holds it (observe's own line), so the search sees it where it is."""
    trips = {**{name: wire[name] for name in CASES if CASES[name][2] == "stated_reading"}, **reading_trips}
    assert len(trips) == 12
    for name, trip in trips.items():
        found = [i for i, body in enumerate(trip["bodies"]) if ANOTHER_NAME in json.dumps(body)]
        assert not found, (name, found)
        assert any(LISTED["MAP_GAP_READING"] in json.dumps(body) for body in trip["bodies"]), name
        assert trip["result"]["termination"] == ("declared_unreachable" if name == "mark" else "declared_arrival"), name
    for name in ("reading", "reading_list"):
        assert ANOTHER_NAME in json.dumps(wire[f"{name}_off"]["bodies"][-1])                     # control
