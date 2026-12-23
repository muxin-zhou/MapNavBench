"""The wire of a free list trip with the owned map (P31, G2; mip_nav's option ``working_map=graph``), with no patch: the owned map's
words are switched on as the code sets them since the owner's yes for test rows (docs/DECISIONS.md fw-36), so each trip here also holds
that a graph run is admitted by default, on a list and on parse: the requests the real pinned Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay and walked
with its closed list, playing the owner's example (page P31 section 3) on the core's YARD reading (graph_fixture; area C's reading has
no stairs) at an 800 x 400 picture (the fixture's halves, sent at its size): every request word for word, the map tool's description
and schema as the model is offered them, each map answer and each line after a step held to answers.jsonl and to the core's own
answer, the log replayed to state.json. Its own module, so that test_wire.py and test_wire_working_map.py stay as they are. And
(P31 G3) a graph trip on the main row's reading, map_text parse, beside the off trip of the same script: its map turn is the off
trip's byte for byte, and its requests differ from that trip's only by the owned map's own parts."""
import hashlib
import json
import re

import pytest

from mapnav_toolkit.working_graph import WorkingGraph, read_log, replay, state_bytes
from mapnav_toolkit.working_map import make_base

from mip_nav import client_text as ct
from mip_nav.trip import seat_clients
from mip_nav.trip_graph import ANSWERS_FILE, EVENT_KIND, LOG_FILE, MAP_AT_SOURCE, STATE_FILE

from graph_fixture import yard_reading
from standin import needs_mip, run
from test_wire import BUDGET_USD, HEADERS, MODEL, call, of, parts_of
from wire_capture import Relay

SIZE = (800, 400)          # YARD's picture halved: gate (50, 200), yard (250, 200), hall (450, 200), store (350, 325)
RULE = {"rule": {"avoid": {"kind": "stairs"}, "why": "I am wheeled (my card)"}}
ARRIVE_WALKING = ["step", {"actions": [{"walk": 1}, {"declare_arrival": "here"}]}]     # a walk's moved, then the end: no line
GRAPH_MOVES = [
    ["observe", {"target": "map"}],
    ["map", {"do": [{"at": {"node": "gate"}}, RULE], "ask": {"way_to": "hall"}}],                       # the card's rule
    ["step", {"actions": [{"walk": 1}]}],                                                                # the line after a step
    ["map", {"do": [{"at": {"node": "store"}}, {"set": {"on": "w4", "name": "kind", "value": "stairs", "known": "seen"}}],
             "ask": {"way_to": "hall"}}],                                                                # w4 is steps
    ["map", {"do": [{"at": {"node": "yard"}}, {"add": {"way": ["yard", "hall"], "facts": {"kind": "ramp"}, "known": "seen"}}],
             "ask": {"way_to": "hall"}}],                                                                # a ramp the map lacks
    ["map", {"do": [{"judge": {"on": "w3", "for_me": "no", "why": "kerb too high, I tried twice"}}]}],   # a judgment, no rule
    ["step", {"actions": [{"localize": [350, 325]}]}],                                                   # the other way of saying it
    ["map", {"do": {"at": {"node": "gate"}}}],                                                           # a do that is no list
    ["map", {"do": '[{"at": {"way": "w1", "fraction": NaN}}]'}],          # FastMCP parses the text: NaN, not plain JSON
    ["map", {"statements": [{"at": {"node": "gate"}}]}],                  # a misnamed argument: FastMCP drops it
    ["map", {"ask": {"here": True}}],
    ARRIVE_WALKING]
MAP_SCHEMA = {"properties": {"do": {"default": None, "title": "Do"}, "ask": {"default": None, "title": "Ask"}}, "title": "mapArguments",
              "type": "object"}


@pytest.fixture(scope="module")
def wire_graph(tmp_path_factory):
    """A free list trip with working_map graph, the list's and the owned map's switches as the code sets them (on: fw-35, fw-36; no
    patch), its moves scripted one tool call a reply (MIP's scripted endpoint plays one tool use per reply)."""
    import mapnav_agent.tools as T
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    needs_mip()
    assert T.WORKING_MAP_WORDS_APPROVED is True and T.WORKING_GRAPH_WORDS_APPROVED is True       # the code's, unpatched
    folder = tmp_path_factory.mktemp("wire_graph")
    relay = Relay(folder / "wire")
    try:
        result, _, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=GRAPH_MOVES,
                           ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_text="list", parse=yard_reading(),
                           working_graph=True, step_actions=("localize", "declare_unreachable"), map_size=SIZE)
    finally:
        relay.close()
    requests = relay.messages()
    return {"trip": folder / "trip", "requests": requests, "bodies": [request.json() for request in requests], "result": result}


def blocks_of(body, turn):
    """The tool result of move ``turn`` in a request: its blocks."""
    return body["messages"][3 + 2 * turn]["content"][0]["content"]


def test_a_graph_trip_s_requests_are_mip_nav_s_words_and_the_map_tool_is_offered_as_pinned(wire_graph):
    """Every request walked: no part on no list, the closed headers, mip_nav's words word for word against the trip's records. The
    tools: observe, step and map, exactly as the call records offer them; map's description is MAP_DESCRIPTION and its input schema
    FastMCP's, pinned here (the titles Do, Ask and mapArguments are words the model reads); step's closing sentence holds the clause.
    The Claude CLI sends the tools in the order of their names, so the trip registers map first (trip.GRAPH_TOOLS). The briefing
    lists the map tool's line after step's (the graph variant)."""
    import mapnav_agent.tools as T
    trip, bodies = wire_graph["trip"], wire_graph["bodies"]
    assert len(bodies) == len(GRAPH_MOVES) + 1
    for index, (request, body) in enumerate(zip(wire_graph["requests"], bodies), 1):
        assert of(parts_of(body), ct.UNKNOWN) == [], index
        names = {row.split(b":", 1)[0].strip().lower().decode() for row in request.head.split(b"\r\n")[1:]}
        assert names == HEADERS, index
        offered = call(trip, index, "tools.json")["tools_offered"]
        assert body["tools"] == [{**tool, "name": ct.TOOL_PREFIX + tool["name"]} for tool in offered]
        assert [tool["name"] for tool in offered] == ["map", "observe", "step"]      # the CLI's order: by name
    words = ct.trip_words(trip, MODEL)
    assert all(ct.words_problems(body, **words) == [] for body in bodies)
    tools = {t["name"]: t for t in bodies[0]["tools"]}
    the_map = tools[ct.TOOL_PREFIX + "map"]
    listed = {name: text for name, text, _ in T.graph_model_words()}      # the words list itself, never the module's constants
    assert the_map["description"] == listed.get("MAP_DESCRIPTION") and the_map["input_schema"] == MAP_SCHEMA
    assert the_map["name"] == listed.get("MAP_CLIENT_NAME")
    assert json.dumps(the_map["input_schema"], separators=(",", ":")) == listed["MAP_SCHEMA"]        # the client's bytes, its order
    assert listed.get("MAP_STEP_CLAUSE", "(not listed)") + ". The camera views" in tools[ct.TOOL_PREFIX + "step"]["description"]
    assert tools[ct.TOOL_PREFIX + "step"]["description"].endswith(
        "then whether the episode is over, then where you last said you are on your map. The camera views change after stepping "
        '— call observe("world") to see the result.')
    briefing = bodies[0]["system"][2]["text"].split("\n")         # the briefing's list of tools (G2b: map2world_u_graph)
    at = next(i for i, line in enumerate(briefing) if line.startswith("- step(actions): "))
    assert briefing[at + 1] == listed.get("MAP_BRIEFING_LINE") and all(b["system"][2]["text"] == bodies[0]["system"][2]["text"] for b in bodies)
    start = [json.loads(line) for line in (trip / "events.jsonl").read_text().splitlines()][0]
    assert [t["name"] for t in start["data"]["tools"]] == ["observe", "step", "map"]


def test_each_map_answer_and_each_line_is_the_core_s_and_is_kept_whole(wire_graph):
    """The owner's example as the model reads it: each map call's result is one text part, the core's own answer to the same calls at
    the same stops; each step that ran ends with the line after a step; the refused call is MAP_CALL_REFUSAL; the arrival gets no
    line. Every text sent is a line of answers.jsonl (in order) and its sha256 is on the call's mip_nav.working_graph row; each part
    is the call record's prompt."""
    import mapnav_agent.tools as T
    trip, last = wire_graph["trip"], wire_graph["bodies"][-1]
    refusal = {name: text for name, text, _ in T.graph_model_words()}.get("MAP_CALL_REFUSAL")     # as the words list holds it
    base = make_base(yard_reading(), None, SIZE)
    kept = [json.loads(line) for line in (trip / "working_graph" / ANSWERS_FILE).read_text().splitlines()[1:]]
    events = [json.loads(line) for line in (trip / "events.jsonl").read_text().splitlines()]
    calls = [e for e in events if e["kind"] == "tool_call" and e["data"]["tool"] in ("map", "step")]
    rows = {e["cause"]: e["data"] for e in events if e["kind"] == EVENT_KIND}
    graph, sent = WorkingGraph.start(base), []
    for turn, (tool, args) in enumerate(GRAPH_MOVES):
        blocks = blocks_of(last, turn)
        texts = [b["text"] for b in blocks if b["type"] == "text"]
        rendered = "\n\n".join("<image elided>" if b["type"] == "image" else b["text"] for b in blocks)
        assert rendered == call(trip, turn + 2, "prompt.txt"), turn
        if tool == "map":
            stop = turn + 1                     # the model call whose reply made it
            if isinstance(args.get("do", []), list) and set(args) <= {"do", "ask"}:
                expected = graph.call(args.get("do", []), args.get("ask"), stop=stop, ref="event:1")
                graph = expected.graph
                assert texts == [expected.text], turn
            else:
                assert texts == [refusal], turn
            sent.append(texts[0])
        elif args is ARRIVE_WALKING[1]:
            assert len(texts) == 1 and json.loads(texts[0])["episode_over"] is True
            (row,) = [r for seq, r in rows.items() if seq == calls[-1]["seq"]]
            assert row["entries"] and row["text_sha256"] is None
        elif tool == "step":
            assert len(texts) == 2, turn
            sent.append(texts[1])
            for row in json.loads(texts[0])["results"]:
                if "localize" in row:
                    graph = graph.call([{"at": {"point": row["localize"]}}], stop=turn + 1, ref="event:1").graph
                if "walk" in row:
                    graph = graph.call([{"moved": {"turn_deg": 0, "walked_m": row["walked_m"]}}], stop=turn + 1, ref="event:1",
                                       writer="harness").graph
    assert [k["text"] for k in kept] == sent
    assert [k["ref"] for k in kept] == [f"event:{c['seq']}" for c in calls if c["seq"] in rows and rows[c["seq"]]["text_sha256"]]
    assert all(rows[int(k["ref"].split(":")[1])]["text_sha256"] == hashlib.sha256(k["text"].encode()).hexdigest() for k in kept)
    texts = [[b["text"] for b in blocks_of(last, turn) if b["type"] == "text"] for turn in range(len(GRAPH_MOVES))]
    assert texts[1] == ["You say you are at: gate.\nYour rules: you avoid kind = stairs (I am wheeled (my card)).\n"
                        "That takes out: way w2, yard to hall (kind = stairs, from the map: your rule).\n"
                        "A way to hall on your map: gate, w1, yard, w3, store, w4, hall.\n"]
    assert texts[2][1] == f"You last said you are at gate (stop 2). Since then the step tool has reported {json.loads(texts[2][0])['results'][0]['walked_m']} m walked."
    assert texts[4][0].endswith("A way to hall on your map: yard, x1, hall.\n")
    assert texts[6][1] == "You last said you are at store (stop 7). Since then the step tool has reported no walk."
    assert texts[7] == texts[8] == texts[9] == [refusal]
    assert texts[10][0].startswith("You say you are at: store (Store), since stop 7.\n")


def test_the_log_replays_to_the_state_the_record_reads_it_and_both_ways_of_saying_where_are_counted(wire_graph):
    """The log reads with read_log under result.json's record (its sha256 and entries), replays to state.json; the record counts the
    statements by writer and kind, the questions, the three calls refused whole (a do that is no list, NaN, a misnamed argument),
    each with its tool_call row (the NaN call's args as text, the misnamed call's empty); the localization rows: one localize and
    three map calls' last ats, each counted; the trip ended by its declared arrival with the client pinned."""
    trip, result = wire_graph["trip"], wire_graph["result"]
    base = make_base(yard_reading(), None, SIZE)
    record = result["working_graph"]
    data = (trip / "working_graph" / LOG_FILE).read_bytes()
    graph = read_log(base, data, record_sha256=record["log_sha256"], record_entries=record["log_entries"])
    assert (trip / "working_graph" / STATE_FILE).read_bytes() == state_bytes(replay(base, graph.entries))
    assert record["statements"] == {"agent": {"add": 1, "at": 4, "judge": 1, "rule": 1, "set": 1}, "harness": {"moved": 2}}
    assert record["questions"] == {"here": 1, "way_to": 3} and record["refused"] == {} and record["call_refusals"] == 3
    assert record["calls"] == 5 and record["lines"] == 2 and record["picture"] == list(SIZE)
    events = [json.loads(line) for line in (trip / "events.jsonl").read_text().splitlines()]
    calls = [e["data"] for e in events if e["kind"] == "tool_call" and e["data"]["tool"] == "map"]
    assert calls[5]["args"] == {"not_plain": '{"do": [{"at": {"way": "w1", "fraction": NaN}}]}'} and calls[6]["args"] == {}
    results = [e["data"] for e in events if e["kind"] == "tool_result" and e["data"]["tool"] == "map"]
    assert [(r["status"], r["code"]) for r in results[4:7]] == [("refused", "bad_arguments")] * 3     # the three refused whole
    assert {r["status"] for r in results[:4] + results[7:]} == {"ok"}
    sources = [e["data"]["source"] for e in events if e["kind"] == "localization"]
    assert sources == [MAP_AT_SOURCE, MAP_AT_SOURCE, MAP_AT_SOURCE, "localize"] and all(
        e["data"]["counted"] for e in events if e["kind"] == "localization")
    assert [p["map_point"] for p in result["localized"]] == [[50 / 800, 0.5], [350 / 800, 325 / 400], [250 / 800, 0.5],
                                                             [350 / 800, 325 / 400]]
    assert result["termination"] == "declared_arrival" and "close_errors" not in result["details"]
    assert result["client_text_pin"] == {"verdict": "pinned", "reasons": []}
    assert result["tool_calls"] == {"observe": 1, "map": 8, "step": 3}


# -- G3: the owned map on the main row's reading (map_text parse) -------------------------------------------------------------------------
PARSE_MOVES = [
    ["observe", {"target": "map"}],
    ["map", {"do": [{"at": {"node": "gate"}}], "ask": {"way_to": "hall"}}],
    ["step", {"actions": [{"walk": 1}]}],
    ["map", {"do": [{"move": {"node": "yard", "point": [260, 210]}},
                    {"set": {"on": "w2", "name": "kind", "value": "stairs", "known": "seen"}}]}],   # a seed node's pixel, said back
    ["step", {"actions": [{"localize": [350, 325]}]}],
    ["map", {"ask": {"here": True}}],
    ARRIVE_WALKING]
OFF_MOVES = [move for move in PARSE_MOVES if move[0] != "map"]       # the same trip with no map call: the main row's


@pytest.fixture(scope="module")
def wire_parse(tmp_path_factory):
    """Two free trips on the YARD reading at SIZE, map_text parse: working_map graph (the owned map's switch as the code sets it, on
    since fw-36; no patch) and off, the same moves but the map calls."""
    import mapnav_agent.tools as T
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    needs_mip()
    assert T.WORKING_GRAPH_WORDS_APPROVED is True                                              # the code's, unpatched
    out = {}
    for name, moves, graph in (("graph", PARSE_MOVES, True), ("off", OFF_MOVES, False)):
        folder = tmp_path_factory.mktemp(f"wire_parse_{name}")
        relay = Relay(folder / "wire")
        try:
            result, _, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                               ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), parse=yard_reading(), working_graph=graph,
                               step_actions=("localize", "declare_unreachable"), map_size=SIZE)
        finally:
            relay.close()
        out[name] = {"trip": folder / "trip", "bodies": [request.json() for request in relay.messages()], "result": result}
    return out


RANDOM = ((re.compile(r"cli_work/[0-9a-f]{12}"), "cli_work/X"), (re.compile(r"cli-work-[0-9a-f]{12}"), "cli-work-X"),
          (re.compile(r"mcp-env-blob-[0-9]+(-[0-9a-z]+)?"), "BLOB"),
          (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "UUID"),
          (re.compile(r"\[fake\] turn [0-9]+"), "[fake] turn N"), (re.compile(r"toolu_fake_[0-9]+"), "toolu_fake_N"))


def named(body) -> dict:
    """A request with each trip's random parts named (the CLI's work folder and session, its env blob, ids) and the scripted endpoint's
    own turn numbers, which count the map calls: what two trips of one script can share byte for byte."""
    text = json.dumps(body, sort_keys=True)
    for pattern, name in RANDOM:
        text = pattern.sub(name, text)
    return json.loads(text)


def without_the_owned_map(body) -> dict:
    """A graph run's request less exactly what G3 lets differ from the off run's: the map tool offered, the briefing's map line,
    step's clause, each map call's turn (its tool use and its result; no budget line follows it since the CLI is handed no money limit
    of its own, trip.CLI_MONEY_LIMIT) and the line after a step
    (the second text of a step's result). The tool's name, the briefing's line and step's clause are taken from the words list
    itself (``graph_model_words``), never from the module's constants: one the list does not hold is left in place. The map calls'
    answers and the line are the core's own text (compared with the core's answers elsewhere in this file; the core's words module
    holds every literal it sends: framework/toolkit/tests/test_working_graph_words_hold.py)."""
    import mapnav_agent.tools as T
    listed = {name: text for name, text, _ in T.graph_model_words()}
    client_name, clause, line = (listed.get(name) for name in ("MAP_CLIENT_NAME", "MAP_STEP_CLAUSE", "MAP_BRIEFING_LINE"))
    body = json.loads(json.dumps(body))
    body["tools"] = [tool for tool in body["tools"] if tool["name"] != client_name]
    step = next(tool for tool in body["tools"] if tool["name"] == ct.TOOL_PREFIX + "step")
    if clause is not None:
        step["description"] = step["description"].replace(clause, "", 1)
    if line is not None:
        body["system"][2]["text"] = body["system"][2]["text"].replace("\n" + line, "", 1)
    messages, kept, skip = body["messages"], [], 0
    for message in messages:
        if skip:
            skip -= 1
            continue
        content = message["content"]
        if message["role"] == "assistant" and any(b.get("type") == "tool_use" and b["name"] == client_name for b in content):
            skip = 1                     # its result (no budget line after it: trip.CLI_MONEY_LIMIT is off)
            continue
        kept.append(message)
    for message in kept:
        for block in message["content"] if isinstance(message["content"], list) else ():
            if block.get("type") == "tool_result":
                texts = [b for b in block["content"] if b["type"] == "text"]
                if texts and texts[0]["text"].startswith('{"ran"') and len(block["content"]) == 2:
                    block["content"] = block["content"][:1]          # the line after a step
    body["messages"] = kept
    return body


def test_a_graph_trip_on_parse_sends_the_main_row_s_map_turn_and_differs_only_by_the_owned_map(wire_parse):
    """G3: the map turn of a graph trip on parse is the off trip's byte for byte (the picture, the client's line naming it, the parse
    as JSON: the reading's own bytes after observe's words); its requests are the off trip's but for the map tool, the briefing's map
    line, step's clause, the map calls' turns and the line after each step that ran (``without_the_owned_map``), the random parts of
    each trip named. Three map calls, three requests more; each map answer is the core's (the graph seeded from that same reading).
    Control: the graph trip's requests are not the off trip's as they stand."""
    import mapnav_agent.tools as T
    graph, off = wire_parse["graph"], wire_parse["off"]
    assert graph["result"]["termination"] == off["result"]["termination"] == "declared_arrival"
    assert len(graph["bodies"]) == len(off["bodies"]) + 3 == len(PARSE_MOVES) + 1
    turn_graph, turn_off = blocks_of(graph["bodies"][-1], 0), blocks_of(off["bodies"][-1], 0)
    assert [b["type"] for b in turn_graph] == ["text", "image", "text", "text"]
    assert turn_graph[0] == turn_off[0] and turn_graph[1] == turn_off[1] and turn_graph[3] == turn_off[3]       # raw bytes
    assert named(turn_graph[2]) == named(turn_off[2])              # the client's line naming the picture's file: its session folder
    assert turn_graph[3]["text"] == "this is the topological map of your map:\n\n" + yard_reading().decode("utf-8")
    assert "map_view" not in graph["result"] and "map_view" not in off["result"]
    assert named(graph["bodies"][-1]) != named(off["bodies"][-1])                          # control
    assert named(without_the_owned_map(graph["bodies"][-1])) == named(off["bodies"][-1])
    assert named(without_the_owned_map(graph["bodies"][0])) == named(off["bodies"][0])
    base = make_base(yard_reading(), None, SIZE)
    assert graph["result"]["working_graph"]["topology_sha256"] == base.topology_sha256 == hashlib.sha256(yard_reading()).hexdigest()
    called, texts = WorkingGraph.start(base), []
    for turn, (tool, args) in enumerate(PARSE_MOVES):
        if tool == "map":
            got = called.call(args.get("do", []), args.get("ask"), stop=turn + 1, ref="event:1")
            called = got.graph
            texts.append([b["text"] for b in blocks_of(graph["bodies"][-1], turn)] == [got.text])
        elif tool == "step":
            for row in json.loads(blocks_of(graph["bodies"][-1], turn)[0]["text"])["results"]:
                if "localize" in row:
                    called = called.call([{"at": {"point": row["localize"]}}], stop=turn + 1, ref="event:1").graph
                if "walk" in row:
                    called = called.call([{"moved": {"turn_deg": 0, "walked_m": row["walked_m"]}}], stop=turn + 1, ref="event:1",
                                         writer="harness").graph
    assert texts == [True, True, True]
    assert blocks_of(graph["bodies"][-1], 3)[0]["text"].startswith(
        "Moved: node yard to [260, 210] (it was at [250, 200]); its ways follow it.\n")      # fx 0.3125, fy 0.5 of 800 x 400
    assert T.WORKING_GRAPH_WORDS_APPROVED is True                                          # no patch: the code's switch (fw-36)


# -- G4: a position stated as a point says how far the point is from where the map put it -------------------------------------------------
FAR_MOVES = [
    ["observe", {"target": "map"}],
    ["step", {"actions": [{"localize": [40, 380]}]}],                    # far from everything: put on gate (50, 200), 180 px away
    ["step", {"actions": [{"walk": 1}]}],
    ["map", {"do": [{"at": {"point": [700, 40]}}]}],                     # far from everything: put on hall (450, 200), 297 px away
    ["map", {"ask": {"here": True}}],
    ["map", {"do": [{"at": {"point": [150, 300]}}], "ask": {"way_to": "hall"}}],   # beside w1, 100 px from it
    ["map", {"do": [{"at": {"point": [458, 200]}}]}],                    # control: 8 px from hall, there
    ARRIVE_WALKING]


@pytest.fixture(scope="module")
def wire_far(tmp_path_factory):
    """A free graph trip on the YARD reading at SIZE, map_text parse, the owned map's switch as the code sets it (on since fw-36; no
    patch)."""
    import mapnav_agent.tools as T
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    needs_mip()
    assert T.WORKING_GRAPH_WORDS_APPROVED is True                                              # the code's, unpatched
    folder = tmp_path_factory.mktemp("wire_far")
    relay = Relay(folder / "wire")
    try:
        result, _, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=FAR_MOVES,
                           ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), parse=yard_reading(), working_graph=True,
                           step_actions=("localize", "declare_unreachable"), map_size=SIZE)
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [request.json() for request in relay.messages()], "result": result}


def test_a_far_point_s_distance_is_said_on_the_wire_after_a_localize_s_step_and_in_a_map_at_s_answer_and_here(wire_far):
    """G4 on the free wire: a localize of a point far from everything, then the line after the step (and after the next step's
    walk); a map at of a far point, then here; a point beside a way; each says the distance in whole pixels, as the model reads it,
    each the core's own answer and kept whole in answers.jsonl. Control: a point within node_radius_px is there, as before."""
    import mapnav_agent.tools as T
    trip, last = wire_far["trip"], wire_far["bodies"][-1]
    assert wire_far["result"]["termination"] == "declared_arrival" and len(wire_far["bodies"]) == len(FAR_MOVES) + 1
    texts = [[b["text"] for b in blocks_of(last, turn) if b["type"] == "text"] for turn in range(len(FAR_MOVES))]
    gate = " The point [40, 380] you gave is 180 pixels from gate on your map."
    hall = " The point [700, 40] you gave is 297 pixels from hall on your map."
    assert texts[1][1] == "You last said you are at gate (stop 2)." + gate + " Since then the step tool has reported no walk."
    walked = json.loads(texts[2][0])["results"][0]["walked_m"]
    assert texts[2][1] == f"You last said you are at gate (stop 2).{gate} Since then the step tool has reported {walked} m walked."
    assert texts[3] == ["You say you are at: hall." + hall + "\n"]
    assert texts[4][0].startswith("You say you are at: hall (Hall), since stop 4." + hall + "\n")
    assert texts[5] == ["You say you are on way w1, at 0.5 of the way from gate to yard. The point [150, 300] you gave is 100 pixels "
                        "from way w1 on your map.\nA way to hall on your map: from where you are on w1, w1 to yard, w2, hall.\n"]
    assert texts[6] == ["You say you are at: hall. (The point [458, 200] is there on your map.)\n"]          # control
    kept = [json.loads(line)["text"] for line in (trip / "working_graph" / ANSWERS_FILE).read_text().splitlines()[1:]]
    assert kept == [texts[1][1], texts[2][1], *texts[3], *texts[4], *texts[5], *texts[6]]
    base = make_base(yard_reading(), None, SIZE)
    graph = WorkingGraph.start(base).call([{"at": {"point": [40, 380]}}], stop=2, ref="event:1").graph
    assert graph.call([{"at": {"point": [700, 40]}}], stop=4, ref="event:2").text == texts[3][0]
    assert T.WORKING_GRAPH_WORDS_APPROVED is True                                          # no patch: the code's switch (fw-36)
