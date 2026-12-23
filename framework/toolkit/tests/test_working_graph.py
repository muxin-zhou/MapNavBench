"""The working graph's core (``mapnav_toolkit.working_graph``, P31 G1a): the owner's example call by call, the seed,
the elements, facts, judgments and rules, the two questions, the log and its reader, the words and their sha256, the
copies of today's private helpers, and what the core does not know."""
import ast
from dataclasses import replace
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from working_graph_fixtures import PICTURE, YARD, yard_base
from working_map_fixtures import PLAZA, RELATIVE, cached, edge, every_cached_key, plaza, reading_bytes

from mapnav_toolkit import working_graph as wg, working_graph_text as wt, working_graph_words as words
from mapnav_toolkit import working_map as wm
from mapnav_toolkit.records import canonical_json
from mapnav_toolkit.working_map import make_base


def start(base=None, **parameters):
    return wg.WorkingGraph.start(base or yard_base(), wg.default_parameters(**parameters) if parameters else None)


def run(graph, *statements, ask=None, stop=0, writer="agent"):
    return graph.call(list(statements), ask, stop=stop, ref=f"call:{stop}", writer=writer)


def refused(called, index=1):
    statement = called.statements[index - 1]
    assert statement.refusal is not None, called.text
    return statement.refusal.code


# ----- the owner's example (P31 section 3), call by call ----------------------------------------------------------

EXAMPLE = [
    ([{"at": {"node": "gate"}}, {"rule": {"avoid": {"kind": "stairs"}, "why": "I am wheeled (my card)"}}],
     {"way_to": "hall"},
     "You say you are at: gate.\n"
     "Your rules: you avoid kind = stairs (I am wheeled (my card)).\n"
     "That takes out: way w2, yard to hall (kind = stairs, from the map: your rule).\n"
     "A way to hall on your map: gate, w1, yard, w3, store, w4, hall.\n"),
    ([{"at": {"node": "store"}}, {"set": {"on": "w4", "name": "kind", "value": "stairs", "known": "seen"}}],
     {"way_to": "hall"},
     "You say you are at: store.\n"
     "Changed: way w4 kind = stairs (seen; the map said walkway).\n"
     "That takes out: way w4, store to hall (kind = stairs, seen, this stop: your rule).\n"
     "No way to hall is left on your map that keeps your judgments and rules.\n"
     "Taken out on the best way there if nothing were taken out: way w4 (kind = stairs, seen, this stop: your "
     "rule).\n"),
    ([{"at": {"node": "yard"}}, {"add": {"way": ["yard", "hall"], "facts": {"kind": "ramp"}, "known": "seen"}}],
     {"way_to": "hall"},
     "You say you are at: yard.\n"
     "Added: way x1 (yours), yard to hall, kind = ramp (seen).\n"
     "A way to hall on your map: yard, x1, hall.\n"),
    ([{"judge": {"on": "w3", "for_me": "no", "why": "kerb too high, I tried twice"}}], None,
     "Your judgment: way w3 is not for you (kerb too high, I tried twice).\n"
     "That takes out: way w3, yard to store (your judgment: not for you).\n"
     "You last said you are at yard (stop 2).\n"),
]


def owner_example():
    graph, answers = start(), []
    for stop, (statements, ask, _) in enumerate(EXAMPLE):
        called = graph.call(statements, ask, stop=stop, ref=f"call:{stop}")
        graph = called.graph
        answers.append(called)
    return graph, answers


def test_the_owner_s_example_runs_call_by_call():
    graph, answers = owner_example()
    for (_, _, expected), called in zip(EXAMPLE, answers):
        assert all(s.accepted for s in called.statements)
        assert called.text == expected
    # the harness knew nothing of wheels or stairs: the agent's rule did it, on the map's own kind and on its own fact
    assert graph.state.taken_out().keys() == {"w2", "w4", "w3"}
    assert [r.name for r in graph.state.rules.values()] == ["kind"]
    # a legged body writes no rule and is given the stairs
    legged = run(start(), {"at": {"node": "gate"}}, ask={"way_to": "hall"})
    assert legged.text.endswith("A way to hall on your map: gate, w1, yard, w2, hall.\n")


def test_the_example_s_log_is_pinned_and_reads_back_to_the_same_state():
    graph, _ = owner_example()
    data = wg.log_bytes(graph)
    lines = data.decode("utf-8").splitlines()
    header = json.loads(lines[0])
    assert header == {"schema": "mapnav.working_graph_log/1", "topology_sha256": yard_base().topology_sha256,
                      "picture": list(PICTURE), "parameters": wg.default_parameters().to_json(),
                      "words_sha256": wt.words_sha256()}
    assert [json.loads(line)["op"] for line in lines[1:]] == ["at", "rule", "ask", "at", "set", "ask", "at", "add",
                                                              "ask", "judge"]
    assert json.loads(lines[3])["answer"] == "A way to hall on your map: gate, w1, yard, w3, store, w4, hall.\n"
    again = wg.read_log(yard_base(), data)
    assert wg.state_bytes(again.state) == wg.state_bytes(graph.state) and wg.log_bytes(again) == data
    assert hashlib.sha256(data).hexdigest() == EXAMPLE_LOG_SHA256


EXAMPLE_LOG_SHA256 = "5c197dbc84c703a4018e829830a6fb154e9c00b60d3683cccbb2763394ae3c86"   # a re-pin is deliberate (G2 fix
# passes 1 and 2, G3's fix pass and G4: only its header's words_sha256 moved each time; with the hashes before, 593638ad...,
# ad8f9280..., f62a9d24... and 141830a0...)


# ----- the seed ---------------------------------------------------------------------------------------------------

def test_the_seed_s_own_attributes_are_facts_known_from_the_map():
    state = start().state
    assert state.counting_facts("w2") == {"kind": (wg.Fact("kind", "stairs", "map", None, "seed", 0, None), None),
                                          "status": (wg.Fact("status", "supported", "map", None, "seed", 0, None),
                                                     None)}
    assert state.counting_facts("hall") == {"kind": (wg.Fact("kind", "place", "map", None, "seed", 0, None), None)}
    assert state.base.identity == yard_base().identity               # the seed's identity is the reading's
    # a rule matches a seed fact like any other; the agent overrides it by setting the same name
    called = run(start(), {"rule": {"avoid": {"kind": "stairs"}}},
                 {"set": {"on": "w2", "name": "kind", "value": "ramp", "known": "seen"}})
    assert called.statements[0].taken_out.keys() == {"w2"} and called.statements[1].brought_back == ("w2",)
    assert "Changed: way w2 kind = ramp (seen; the map said stairs).\n" in called.text


def test_a_point_of_two_numbers_below_1_is_refused_as_fractions_in_every_statement_that_takes_one():
    """G3 fix pass: a reading as JSON gives positions as fractions of the picture; a point is in pixels. A point whose two
    numbers are both below 1 is refused (POINT_FRACTIONS, its words naming pixels, the picture's size and fractions) by at,
    add and move, and nothing changes. Control: one number at 1 or more is a pixel point, accepted (and OUTSIDE still comes
    first for a point off the picture)."""
    width, height = PICTURE
    for statement in ({"at": {"point": [0.5625, 0.5]}}, {"add": {"node": [0.5, 0.5], "name": "Kiosk"}},
                      {"move": {"node": "yard", "point": [0.33, 0.52]}}, {"at": {"point": [0, 0]}}):
        called = run(start(), statement)
        assert refused(called) == "POINT_FRACTIONS", statement
        point = next(iter(statement.values()))
        x, y = point.get("point") or point.get("node")
        assert called.statements[0].refusal.reason == words.REFUSALS["POINT_FRACTIONS"].format(
            x=wg.given_text(x), y=wg.given_text(y), picture=f"{width} x {height}")
        assert "pixels" in called.statements[0].refusal.reason and "fractions" in called.statements[0].refusal.reason
        assert wg.state_bytes(called.state) == wg.state_bytes(start().state)
    for statement in ({"at": {"point": [1, 0.5]}}, {"at": {"point": [0.5, 300]}},
                      {"add": {"node": [1, 1], "name": "Kiosk"}}, {"move": {"node": "yard", "point": [0.9, 1]}}):
        assert run(start(), statement).statements[0].accepted, statement
    assert refused(run(start(), {"at": {"point": [-0.5, 0.5]}})) == "OUTSIDE"


def test_a_seed_id_longer_than_its_bound_is_refused():
    """G3 fix pass: a seed's node or way id holds at most SEED_ID_MAX_CHARS characters (64; the longest cached is 19), as every
    answer that names it says it whole. Control: an id of exactly 64 builds; 65, a node's or an edge's, is SEED_ID_LONG, its
    words the operator's, the id cut by given_text."""
    longest = max(len(i) for key in every_cached_key() for i in (*cached(key).topology.nodes, *cached(key).topology.edges))
    assert longest <= wg.SEED_ID_MAX_CHARS == 64
    def renamed(old, new):
        data = json.loads(reading_bytes(PLAZA))
        for n in data["nodes"]:
            n["id"] = new if n["id"] == old else n["id"]
        for e in data["edges"]:
            e["id"] = new if e["id"] == old else e["id"]
            e["u"], e["v"] = (new if e["u"] == old else e["u"]), (new if e["v"] == old else e["v"])
        for place in data.get("places", []):
            place["nodes"] = [new if n == old else n for n in place["nodes"]]
        return make_base(json.dumps(data).encode("utf-8"), None, (1600, 800))
    node, way = PLAZA["nodes"][0]["id"], PLAZA["edges"][0]["id"]
    assert "a" * 64 in wg.WorkingGraph.start(renamed(node, "a" * 64)).state.nodes
    for old in (node, way):
        with pytest.raises(wg.WorkingGraphError) as caught:
            wg.WorkingGraph.start(renamed(old, "b" * 65))
        assert caught.value.code == "SEED_ID_LONG" and caught.value.reason == words.SEED_ID_LONG.format(
            id=wg.given_text("b" * 65), count=65, most=64)


def test_a_seed_naming_a_node_and_a_way_alike_is_refused():
    data = {**PLAZA, "edges": [*PLAZA["edges"], edge("gate", "j1", "kiosk", 5)]}
    with pytest.raises(wg.WorkingGraphError) as caught:
        wg.WorkingGraph.start(make_base(reading_bytes(data), None, (1600, 800)))
    assert caught.value.code == "SEED_ID_TWICE" and "'gate'" in caught.value.reason


def test_an_untouched_graph_takes_nothing_out_on_every_cached_reading():
    """No rule exists until the agent writes one: on every cached reading the seed alone takes nothing out."""
    keys = every_cached_key()
    # the last five: the drawn texts of N02's final closure record (L0 and the silent levels L0s7 to L0s10; clean round)
    assert len(keys) == 130       # with the Phase-1 test areas' 17 (O112), mlD's L2-L4 (O113) and the six L3A (O114);
    # the 90th: mlN02 L0B's reading aeb8bb37 (604712bb); then the 30 drawn texts of the six study areas (the drawn
    # reader's version 2, L0 to L4 each)
    # and the five derived texts of N02's old silent levels (L0s2, L0s4 to L0s7, fw-64)
    for key in keys:
        state = start(cached(key)).state
        assert state.rules == {} and state.judgments == {} and state.taken_out() == {}, key


# ----- ids --------------------------------------------------------------------------------------------------------

def test_added_ids_skip_every_id_the_seed_holds():
    area_c = start(cached(*RELATIVE))
    assert {"a1", "a2", "a3", "a4"} <= set(area_c.state.ways)                # area C's reading holds ways a1 to a4
    called = run(area_c, {"add": {"way": ["lawn", "red_roofed"]}}, {"add": {"node": [10, 10]}},
                 {"add": {"region": ["lawn"], "name": "the lawn"}})
    assert [s.effect["id"] for s in called.statements] == ["x1", "x2", "g1"]
    assert called.state.ways["x1"].origin == "added" and called.state.ways["a1"].origin == "seed"
    key = next(k for k in every_cached_key() if k.startswith("d18c92e1"))   # holds x1 to x12 and g01 to g98
    other = start(cached(key))
    assert {f"x{k}" for k in range(1, 13)} <= set(other.state.nodes) | set(other.state.ways)
    called = run(other, {"add": {"node": [10, 10]}}, {"add": {"node": [20, 10]}},
                 {"add": {"region": ["x1"], "name": "r"}})
    assert [s.effect["id"] for s in called.statements] == ["x13", "x14", "g1"]


def test_a_region_id_skips_a_seed_id_of_its_form():
    """No cached reading holds g1, so a seed is written that does: the first region is g2."""
    data = {**PLAZA, "nodes": [*PLAZA["nodes"], {**PLAZA["nodes"][1], "id": "g1", "label": "G one"}]}
    called = run(start(make_base(reading_bytes(data), None, (1600, 800))), {"add": {"region": ["j1"], "name": "r"}})
    assert called.statements[0].effect["id"] == "g2" and called.state.regions["g2"].members == ("j1",)


# ----- statements: at ---------------------------------------------------------------------------------------------

def test_at_takes_a_node_a_way_with_or_without_a_fraction_or_a_point():
    called = run(start(), {"at": {"way": "w3"}})
    assert called.state.located.position == wg.Position(way="w3", fraction=0.5)
    assert called.text.startswith("You say you are on way w3, at 0.5 of the way from yard to store. "
                                  "(You gave no fraction: half way.)\n")
    assert run(start(), {"at": {"way": "w3", "fraction": 0.333}}).state.located.position.fraction == 0.35
    assert run(start(), {"at": {"way": "w3", "fraction": 0.99}}).state.located.position == wg.Position(node="store")
    point = run(start(), {"at": {"point": [505, 395]}})
    assert point.state.located.position == wg.Position(node="yard")
    assert "(The point [505, 395] is there on your map.)" in point.text
    assert refused(run(start(), {"at": {"way": "w3", "fraction": 1}})) == "BAD_VALUE"
    assert refused(run(start(), {"at": {"point": [1700, 10]}})) == "OUTSIDE"
    assert refused(run(start(), {"at": {"node": "w3"}})) == "NOT_A"
    assert refused(run(start(), {"at": {"node": "moon"}})) == "UNKNOWN_ID"


def test_the_graph_s_locate_is_today_s_on_an_untouched_graph_of_every_cached_reading():
    """The copy of today's ``working_map.locate`` over the graph gives the same position on every cached reading."""
    for key in every_cached_key():
        base = cached(key)
        state = start(base).state
        for x in range(0, 1569, 74):
            for y in range(0, 1103, 74):
                old, new = wm.locate(base, x, y), wg.locate(state, x, y)
                assert (old.node, old.edge, old.fraction) == (new.node, new.way, new.fraction), (key, x, y)


def test_a_point_exactly_the_radius_from_a_node_is_that_node():
    """On a 1024 x 512 picture every distance here is exact in binary (yard at 320, 256)."""
    base = make_base(reading_bytes(YARD), None, (1024, 512))
    state = start(base).state
    assert wg.nearest_node(state, 336, 256) == ("yard", 256.0)
    assert wg.locate(state, 336, 256) == wg.Position(node="yard")                # 16 px: the boundary is in
    assert wg.locate(state, 337, 256) == wg.Position(way="w2", fraction=0.05)    # 17 px: on w2
    assert wm.locate(base, 336, 256).node == "yard"                              # as today's rule


def test_locate_follows_added_moved_and_retired_nodes():
    graph = run(start(), {"add": {"node": [300, 100], "name": "Shed"}}).graph
    assert wg.locate(graph.state, 305, 100) == wg.Position(node="x1")
    moved = run(graph, {"move": {"node": "x1", "point": [1500, 700]}}).graph
    assert wg.locate(moved.state, 1500, 702) == wg.Position(node="x1")
    retired = run(moved, {"retire": {"on": "hall"}}).graph
    assert wg.locate(retired.state, 900, 400).node != "hall"


# ----- elements: add, move, retire --------------------------------------------------------------------------------

def test_an_added_way_joins_two_live_nodes_and_an_added_node_is_by_point_or_here():
    assert refused(run(start(), {"add": {"way": ["yard", "yard"]}})) == "SAME_NODE"
    assert refused(run(start(), {"add": {"way": ["yard", "moon"]}})) == "UNKNOWN_ID"
    assert refused(run(start(), {"add": {"way": ["yard", "w1"]}})) == "NOT_A"
    gone = run(start(), {"retire": {"on": "hall"}}, {"add": {"way": ["yard", "hall"]}})
    assert refused(gone, 2) == "RETIRED"
    here = run(start(), {"at": {"node": "store"}}, {"add": {"node": "here", "name": "Store door"}})
    assert here.state.nodes["x1"].pixel == here.state.nodes["store"].pixel
    assert here.state.goal_nodes("Store door") == ("x1",)                     # its name is a place way_to reaches
    assert "Added: node x1 (yours) (Store door), at [700, 650].\n" in here.text
    assert refused(run(start(), {"add": {"node": "here"}})) == "NO_POSITION"
    assert refused(run(start(), {"add": {"node": [5, 5], "facts": {"kind": "shed"}}})) == "BAD_VALUE"   # no known
    assert refused(run(start(), {"add": {"node": [5, 5], "known": "seen"}})) == "BAD_VALUE"            # no facts


def test_a_node_on_a_way_is_not_built():
    called = run(start(), {"at": {"way": "w3"}}, {"add": {"node": "here"}})
    assert refused(called, 2) == "NOT_BUILT"
    assert "Not done (add): a node on a way (splitting the way you are on) is not built." in called.text


def test_a_trip_adds_at_most_the_bound_and_a_long_or_shortcut_way_comes_with_a_note():
    graph = start()
    called = run(graph, *[{"add": {"node": [10 + k, 10]}} for k in range(25)])
    assert [s.accepted for s in called.statements] == [True] * 24 + [False]
    assert refused(called, 25) == "TOO_MANY" and called.state.added == 24
    assert "and 13 more lines\n" in called.text and "Not done among those not shown: statement 25" in called.text
    # longer than the seed's longest drawn way (400 px)
    far = run(start(), {"add": {"node": [1600, 800]}}, {"add": {"way": ["gate", "x1"]}})
    assert "Note: way x2 is longer than any way the map draws.\n" in far.text
    assert "Note: before it, your map had no way between gate and x1.\n" in far.text
    # gate to store was gate, yard, store (720 px); the new way is 650 px, longer than the seed's longest (400 px),
    # and not a shortcut of 3 times
    assert run(start(), {"add": {"way": ["gate", "store"]}}).text.startswith(
        "Added: way x1 (yours), gate to store.\nNote: way x1 is longer than any way the map draws.\nYou have")
    assert "Note" not in run(start(), {"add": {"way": ["yard", "hall"]}}).text
    near = run(start(), {"add": {"node": [700, 600]}}, {"add": {"way": ["x1", "gate"]}},
               {"add": {"way": ["x1", "store"]}})
    assert "Note: before it, the way between x1 and store on your map was 27.1 times as long as x3.\n" in near.text


def test_retiring_a_node_retires_its_ways_and_bringing_it_back_brings_back_only_those():
    graph = run(start(), {"retire": {"on": "w4", "why": "not there"}}).graph
    called = run(graph, {"retire": {"on": "hall"}}, stop=1)
    assert "Retired: node hall.\nIts ways are out with it: w2.\n" in called.text
    state = called.state
    assert not state.live("w2") and not state.live("w4") and state.ways["w2"].retired is None
    assert refused(run(called.graph, {"retire": {"on": "w2", "back": True}}, stop=2)) == "NOT_RETIRED"
    assert refused(run(called.graph, {"retire": {"on": "w4", "back": True}}, stop=2)) == "END_RETIRED"
    back = run(called.graph, {"retire": {"on": "hall", "back": True}}, stop=2)
    assert "Brought back: node hall.\nIts ways are back with it: w2.\n" in back.text
    assert back.state.live("w2") and not back.state.live("w4")              # w4 was retired on its own
    assert refused(run(graph, {"retire": {"on": "w4"}})) == "ALREADY_RETIRED"
    # the log keeps every retirement: nothing is erased
    assert [e.op for e in back.graph.entries] == ["retire", "retire", "retire"]


def test_a_retired_element_is_out_of_the_search_and_the_questions():
    graph = run(start(), {"at": {"node": "yard"}}, {"retire": {"on": "w2"}}).graph
    found = run(graph, ask={"way_to": "hall"}, stop=1)
    assert found.text.endswith("A way to hall on your map: yard, w3, store, w4, hall.\n")
    assert "w2" not in run(graph, ask={"here": True}, stop=1).question.answer
    assert refused(run(graph, {"set": {"on": "w2", "name": "wet", "value": True, "known": "seen"}})) == "RETIRED"
    stated = run(graph, {"retire": {"on": "yard"}}, ask={"here": True}, stop=1)
    assert "It is where you last said you are.\n" in stated.text
    assert stated.question_refusal.code == "POSITION_RETIRED"
    assert run(graph, {"retire": {"on": "hall"}}, ask={"way_to": "hall"}).question_refusal.code == "GOAL_RETIRED"


def test_a_moved_node_keeps_its_id_ways_facts_and_names_and_its_lengths_follow():
    graph = run(start(), {"set": {"on": "hall", "name": "door", "value": "open", "known": "seen"}}).graph
    before = graph.state.length_px("w2")
    called = run(graph, {"move": {"node": "hall", "point": [900, 100], "why": "it is north of the yard"}}, stop=1)
    assert "Moved: node hall to [900, 100] (it was at [900, 400]); its ways follow it.\n" in called.text
    state = called.state
    assert state.nodes["hall"].points == ((900.0, 400.0, 0), (900.0, 100.0, 2))      # every point it had
    assert state.length_px("w2") == 500.0 != before and state.goal_nodes("Hall") == ("hall",)
    assert state.counting_facts("hall")["door"][0].value == "open"
    assert state.metres("w2") is None and start().state.metres("w2") == 20.0    # the map's metres are for its drawing
    assert run(called.graph, {"at": {"node": "yard"}}, ask={"here": True}, stop=1).question.answer.count(
        "to hall (Hall), up and right") == 1


# ----- facts ------------------------------------------------------------------------------------------------------

def test_a_fact_has_a_short_name_a_short_value_and_says_how_it_is_known():
    ok = {"on": "w1", "name": "width", "value": "narrow", "known": "seen"}
    assert run(start(), {"set": ok}).statements[0].accepted
    for change in ({"name": "Width"}, {"name": "w" * 25}, {"name": "1st"}, {"value": "x" * 41}, {"value": ""},
                   {"value": "   "}, {"value": [1]}, {"value": float("nan")}, {"value": 10 ** 400},
                   {"value": "a\nb"}, {"known": "card"}, {"why": "x" * 121}):
        assert refused(run(start(), {"set": {**ok, **change}})) == "BAD_VALUE", change
    no_known = dict(ok)
    del no_known["known"]
    assert refused(run(start(), {"set": no_known})) == "BAD_VALUE"
    assert refused(run(start(), {"set": {**ok, "colour": "red"}})) == "ARGS"
    for value in ("x" * 40, 0.15, -3, True, False):
        assert run(start(), {"set": {**ok, "value": value}}).statements[0].accepted, value


def test_values_compare_as_exact_json():
    graph = run(start(), {"rule": {"avoid": {"open": False}}}).graph
    for value, out in (("false", False), ("no", False), (0, False), (False, True)):
        called = run(graph, {"set": {"on": "w1", "name": "open", "value": value, "known": "seen"}})
        assert ("w1" in called.state.taken_out()) is out, value
    one = run(start(), {"rule": {"avoid": {"steps": 1}}},
              {"set": {"on": "w1", "name": "steps", "value": 1.0, "known": "seen"}})
    assert "w1" not in one.state.taken_out()                 # 1.0 and 1 are other JSON texts


def test_an_element_holds_at_most_twelve_facts_the_seed_s_included():
    facts = [{"set": {"on": "w1", "name": f"f{k}", "value": k, "known": "guess"}} for k in range(11)]
    called = run(start(), *facts)
    assert [s.accepted for s in called.statements] == [True] * 10 + [False]       # kind and status are two
    assert refused(called, 11) == "TOO_MANY_FACTS"
    unset = run(called.graph, {"set": {"on": "w1", "name": "status", "value": None}},
                {"set": {"on": "w1", "name": "f10", "value": 10, "known": "guess"}})
    assert all(s.accepted for s in unset.statements)


def test_null_takes_a_fact_off_and_a_contradiction_says_which_counts_with_its_stop():
    graph = run(start(), {"set": {"on": "w3", "name": "surface", "value": "dry", "known": "seen"}}, stop=4).graph
    called = run(graph, {"set": {"on": "w3", "name": "surface", "value": "wet", "known": "seen"}}, stop=6)
    assert "Changed: way w3 surface = wet (seen; you said dry at stop 4, and this one counts now).\n" in called.text
    off = run(called.graph, {"set": {"on": "w2", "name": "kind", "value": None}}, stop=6)
    assert "Took off: way w2 kind (the map said stairs); it is off now.\n" in off.text and "kind" not in off.state.counting_facts("w2")
    ruled = run(off.graph, {"rule": {"avoid": {"kind": "stairs"}}}, stop=6)
    assert "That takes out nothing yet.\n" in ruled.text
    assert [f.value for f in off.state.facts["w2"]["kind"]] == ["stairs", None]       # nothing erased


def test_every_fact_shown_carries_its_age_in_stops():
    graph = run(start(), {"set": {"on": "w1", "name": "wet", "value": True, "known": "seen"}}, stop=2).graph
    answer = run(graph, {"at": {"node": "gate"}}, ask={"here": True}, stop=7).question.answer
    assert "- w1 to yard (Yard), right; the map: kind = walkway, status = supported; " \
           "wet = true (seen, 5 stops ago)\n" in answer


# ----- regions ----------------------------------------------------------------------------------------------------

def test_a_region_s_fact_counts_for_members_without_their_own_and_the_latest_region_wins():
    graph = run(start(), {"add": {"region": ["w3", "w4", "store"], "name": "the store's side"}},
                {"add": {"region": ["w4"], "name": "east"}}).graph
    called = run(graph, {"set": {"on": "g1", "name": "wet", "value": True, "known": "seen"}},
                 {"set": {"on": "w3", "name": "wet", "value": False, "known": "tried"}},
                 {"set": {"on": "g2", "name": "wet", "value": "puddles", "known": "guess"}}, stop=1)
    state = called.state
    assert state.counting_facts("store")["wet"] == (state.facts["g1"]["wet"][-1], "g1")
    assert state.counting_facts("w3")["wet"][0].value is False                # its own wins
    assert state.counting_facts("w4")["wet"] == (state.facts["g2"]["wet"][-1], "g2")   # the latest region wins
    # the seed's facts are the members' own: a region's kind never counts for them
    kind = run(called.graph, {"set": {"on": "g1", "name": "kind", "value": "mud", "known": "seen"}}, stop=1)
    assert "3 of its members have a kind of their own, which counts for them instead.\n" in kind.text
    assert kind.state.counting_facts("w3")["kind"][0].value == "walkway"
    retired = run(called.graph, {"retire": {"on": "g2"}}, stop=1).state
    assert retired.counting_facts("w4")["wet"] == (retired.facts["g1"]["wet"][-1], "g1")


def test_a_member_s_own_judgment_wins_over_its_region_s():
    graph = run(start(), {"add": {"region": ["w3", "w4", "store"], "name": "the store's side"}},
                {"judge": {"on": "g1", "for_me": "no", "why": "a wing I stay out of"}}).graph
    assert graph.state.taken_out().keys() == {"w3", "w4", "store"}
    mine = run(graph, {"judge": {"on": "w3", "for_me": "unknown"}}, {"judge": {"on": "w4", "for_me": "yes"}}).state
    assert mine.taken_out().keys() == {"store"}
    assert mine.out_reasons("store") == (wg.Out(judgment=mine.judgments["g1"][-1], region="g1"),)


# ----- judgments and rules ----------------------------------------------------------------------------------------

def test_the_particular_beats_the_general_and_the_answer_says_what_a_yes_lifts():
    """S3: the element's own judgment first (its yes lifts every rule and every region judgment, its no takes it out),
    then its region's, then the rules."""
    graph = run(start(), {"rule": {"avoid": {"kind": "stairs"}}}).graph
    assert "w2" in graph.state.taken_out()                                                    # control
    called = run(graph, {"judge": {"on": "w2", "for_me": "yes", "why": "two low steps"}}, stop=3)
    assert ("Your judgment: way w2 is for you (two low steps).\n"
            "For way w2 it lifts: kind = stairs, from the map: your rule.\n"
            "That brings back: way w2, yard to hall.\n") in called.text
    assert "w2" not in called.state.taken_out()
    again = run(called.graph, {"judge": {"on": "w2", "for_me": "no"}}, stop=5)
    assert "You said yes at stop 3; this one counts now.\n" in again.text and "w2" in again.state.taken_out()
    unknown = run(called.graph, {"judge": {"on": "w2", "for_me": "unknown"}}, stop=5)
    assert "Way w2 stays taken out all the same: kind = stairs, from the map: your rule.\n" in unknown.text
    # a region's no, and its yes: the member's own judgment wins either way, a region's yes lifts no rule
    wing = run(start(), {"rule": {"avoid": {"kind": "stairs"}}}, {"add": {"region": ["w2", "w3"], "name": "wing"}},
               {"judge": {"on": "g1", "for_me": "no"}}, {"judge": {"on": "w3", "for_me": "yes"}}).state
    assert "w3" not in wing.taken_out() and "w2" in wing.taken_out()
    lifted = run(start(), {"rule": {"avoid": {"kind": "stairs"}}}, {"add": {"region": ["w2"], "name": "wing"}},
                 {"judge": {"on": "g1", "for_me": "yes"}}).state
    assert "w2" in lifted.taken_out()
    own_no = run(start(), {"add": {"region": ["w1"], "name": "wing"}}, {"judge": {"on": "g1", "for_me": "yes"}},
                 {"judge": {"on": "w1", "for_me": "no"}}).state
    assert "w1" in own_no.taken_out()
    assert refused(run(graph, {"judge": {"on": "w2", "for_me": "No"}})) == "BAD_VALUE"


def test_a_judgment_s_answer_is_the_state_s_when_it_was_made():
    """S1: an earlier statement's line never sees a later statement of the same call."""
    graph = run(start(), {"rule": {"avoid": {"kind": "stairs"}}}, {"at": {"node": "yard"}}).graph
    both = run(graph, {"judge": {"on": "w3", "for_me": "yes"}}, {"judge": {"on": "w3", "for_me": "no"}})
    assert both.text.startswith("Your judgment: way w3 is for you.\nYour judgment: way w3 is not for you.\n")
    assert "stays taken out" not in both.text and "lifts" not in both.text
    lifted = run(graph, {"judge": {"on": "w2", "for_me": "yes"}},
                 {"set": {"on": "w2", "name": "kind", "value": "ramp", "known": "seen"}})
    assert lifted.text.startswith("Your judgment: way w2 is for you.\n"
                                  "For way w2 it lifts: kind = stairs, from the map: your rule.\n")
    still = run(graph, {"judge": {"on": "w2", "for_me": "unknown"}},
                {"set": {"on": "w2", "name": "kind", "value": "ramp", "known": "seen"}})
    assert "Way w2 stays taken out all the same: kind = stairs, from the map: your rule.\n" in still.text


def test_a_rule_covers_what_has_the_fact_now_and_later_and_can_be_dropped():
    graph = run(start(), {"rule": {"avoid": {"surface": "ice"}, "why": "I slip"}}).graph
    assert "That takes out nothing yet.\n" in run(start(), {"rule": {"avoid": {"surface": "ice"}}}).text
    later = run(graph, {"set": {"on": "w1", "name": "surface", "value": "ice", "known": "seen"}}, stop=1)
    assert later.statements[0].taken_out.keys() == {"w1"}
    added = run(later.graph, {"add": {"way": ["gate", "hall"], "facts": {"surface": "ice"}, "known": "guess"}}, stop=1)
    assert added.statements[0].taken_out.keys() == {"x1"}
    assert refused(run(added.graph, {"rule": {"avoid": {"surface": "ice"}}}, stop=1)) == "RULE_EXISTS"
    dropped = run(added.graph, {"rule": {"drop": {"surface": "ice"}}}, stop=2)
    assert "Your rules: you no longer avoid surface = ice.\n" in dropped.text
    assert set(dropped.statements[0].brought_back) == {"w1", "x1"}
    assert refused(run(dropped.graph, {"rule": {"drop": {"surface": "ice"}}}, stop=2)) == "NO_SUCH_RULE"
    assert dropped.state.rule_log[0][1] == dropped.graph.entries[-1].seq   # the dropped rule stays, naming its drop


def test_a_node_a_rule_takes_out_is_not_entered_but_the_start_and_the_goal_never_are_taken_out():
    graph = run(start(), {"at": {"node": "gate"}}, {"rule": {"avoid": {"crowded": True}}},
                {"set": {"on": "yard", "name": "crowded", "value": True, "known": "seen"}}).graph
    none = run(graph, ask={"way_to": "hall"})
    assert "Taken out on the best way there if nothing were taken out: node yard (crowded = true, seen, this stop: " \
           "your rule).\n" in none.text
    to_yard = run(graph, ask={"way_to": "yard"})
    assert to_yard.text.endswith("A way to yard on your map: gate, w1, yard.\n"
                                 "yard is taken out (crowded = true, seen, this stop: your rule); "
                                 "the way ends there all the same.\n")
    from_yard = run(graph, {"at": {"node": "yard"}}, ask={"way_to": "hall"})
    assert "Where you are is taken out (crowded = true, seen, this stop: your rule); " \
           "the way starts there all the same.\n" in from_yard.text


def test_from_a_way_taken_out_way_to_gives_the_way_on_from_each_end():
    """S4: on w2 (stairs, taken out by the agent's rule) at 0.3 from the yard, way_to does not choose between the ends
    by cost: it gives the way on from each end that is itself not taken out, with the share of w2 walked first."""
    graph = run(start(), {"rule": {"avoid": {"kind": "stairs"}}}, {"at": {"way": "w2", "fraction": 0.3}}).graph
    to_hall = run(graph, ask={"way_to": "hall"})
    assert to_hall.question.answer == (
        "Ways to hall on your map from where you are on w2, which is taken out (kind = stairs, from the map: your "
        "rule):\n"
        "- along 30% of w2 to yard, then w3, store, w4, hall.\n"
        "- along 70% of w2 to hall: you are there.\n")
    assert all("w2" not in leg.ways for leg in to_hall.result.legs)
    # an end that is itself taken out, and an end with no way on
    judged = run(graph, {"judge": {"on": "yard", "for_me": "no"}}, ask={"way_to": "store"})
    assert judged.question.answer.endswith("- along 30% of w2 to yard: yard is taken out (your judgment: not for you).\n"
                                           "- along 70% of w2 to hall, then w4, store.\n")
    cut = run(graph, {"retire": {"on": "w4"}}, ask={"way_to": "gate"})
    assert cut.question.answer.endswith("- along 30% of w2 to yard, then w1, gate.\n"
                                        "- along 70% of w2 to hall: no way on from there keeps your judgments and "
                                        "rules.\n")
    # neither end gives a way: the no-way answer
    none = run(graph, {"judge": {"on": "yard", "for_me": "no"}}, ask={"way_to": "gate"})
    assert none.question.answer.startswith("No way to gate is left on your map that keeps your judgments and rules.\n")
    # a start on a way that is not taken out: one way, the cheapest end
    plain = run(start(), {"at": {"way": "w3", "fraction": 0.25}}, ask={"way_to": "gate"})
    assert plain.text.endswith("A way to gate on your map: from where you are on w3, w3 to yard, w1, gate.\n")


def test_with_no_agent_statement_way_to_is_today_s_state_routes_on_area_c():
    base = cached(*RELATIVE)
    graph, today = start(base), wm.WorkingMap.start(base)
    state = graph.state
    assert all(state.cost(e) == base.tools.edge_cost[e] for e in base.topology.edges)
    goals = [*base.topology.nodes, *base.tools.places]
    count = 0
    for nid in base.topology.nodes:
        mine = run(graph, {"at": {"node": nid}}).state
        theirs = today.apply("agent", "at", {"node": nid}, stop=0, ref="call:0").state
        for goal in goals:
            route = wm.state_routes(base, theirs, goal).routes[0]
            found = wg.way_to(mine, goal, 0)
            assert (found.nodes, found.ways) == (route.nodes, route.edges), (nid, goal)
            count += 1
    for eid in base.topology.edges:
        mine = run(graph, {"at": {"way": eid, "fraction": 0.25}}).state
        theirs = wm.replace(today.state, located=wm.Located(wm.Position(edge=eid, fraction=0.25), 1, 0))
        for goal in goals:
            route = wm.state_routes(base, theirs, goal).routes[0]
            found = wg.way_to(mine, goal, 0)
            assert (found.nodes, found.ways) == (route.nodes, route.edges), (eid, goal)
            count += 1
    assert count == (58 + 59) * (58 + 8)


def test_the_reader_s_doubt_is_said_and_any_statement_on_the_way_lifts_it():
    """S2: the penalty counts on a way the reader did not mark supported only while the agent has said nothing about
    it; an answer whose way would differ without it names the way."""
    doubtful = {**YARD, "edges": [dict(e, status="uncertain") if e["id"] == "w2" else e for e in YARD["edges"]]}
    base = make_base(reading_bytes(doubtful), None, PICTURE)
    graph = run(start(base), {"at": {"node": "yard"}}).graph
    assert graph.state.cost("w2") == base.tools.edge_cost["w2"] > graph.state.length_px("w2")   # today's cost
    round_it = run(graph, ask={"way_to": "hall"})
    assert round_it.question.answer == (
        "A way to hall on your map: yard, w3, store, w4, hall.\n"
        "It goes round w2, which the map draws unsurely; anything you state about such a way lifts that.\n")
    for statement in ({"set": {"on": "w2", "name": "status", "value": "supported", "known": "tried"}},
                      {"set": {"on": "w2", "name": "lit", "value": True, "known": "seen"}},
                      {"judge": {"on": "w2", "for_me": "yes"}}):
        lifted = run(graph, statement, ask={"way_to": "hall"})
        assert lifted.question.answer == "A way to hall on your map: yard, w2, hall.\n", statement
        assert lifted.state.cost("w2") == lifted.state.length_px("w2")
    # an answer the doubt does not change says nothing of it
    assert run(graph, ask={"way_to": "store"}).question.answer == "A way to store on your map: yard, w3, store.\n"
    # the penalty stays the reader's, fixed from the seed: additions do not move it
    added = run(graph, {"add": {"node": [10, 10]}}, {"add": {"way": ["x1", "gate"]}}).state
    assert added.penalty == start(base).state.penalty


def test_no_way_at_all_is_said_as_the_map_holding_none():
    called = run(start(plaza()), {"at": {"node": "gate"}}, ask={"way_to": "Island"})
    assert called.text.endswith("Your map holds no way to Island.\n")


# ----- the questions ----------------------------------------------------------------------------------------------

def test_here_says_the_metres_reported_since_and_not_known_after_a_walk_with_none():
    graph = run(start(), {"at": {"node": "yard"}}).graph
    assert "Since then the step tool has reported no walk.\n" in run(graph, ask={"here": True}).text
    walked = run(graph, {"moved": {"turn_deg": 10, "walked_m": 2.25}}, {"moved": {"turn_deg": None, "walked_m": 3}},
                 writer="harness").graph
    answer = run(walked, ask={"here": True}).question.answer
    assert "Since then the step tool has reported 5.3 m walked.\n" in answer
    unknown = run(walked, {"moved": {"turn_deg": 0, "walked_m": None}}, writer="harness").graph
    assert "Since then a step did not report its metres, so how far you have walked is not known.\n" in \
        run(unknown, ask={"here": True}).question.answer
    assert refused(run(graph, {"moved": {"turn_deg": 0, "walked_m": 1}})) == "WRITER"
    assert refused(run(graph, {"at": {"node": "yard"}}, writer="harness")) == "WRITER"
    assert run(start(), ask={"here": True}).question_refusal.code == "NO_POSITION"


def test_here_from_a_way_gives_both_ends_and_lengths_only_under_the_switches():
    plain = run(start(), {"at": {"way": "w2", "fraction": 0.25}}, ask={"here": True})
    assert plain.question.answer == (
        "You say you are on way w2, at 0.25 of the way from yard to hall, since stop 0.\n"
        "Since then the step tool has reported no walk.\n"
        "Ways out:\n"
        "- along w2 to yard (Yard), left; the map: kind = stairs, status = supported\n"
        "- along w2 to hall (Hall), right; the map: kind = stairs, status = supported\n")
    both = run(start(coordinates=True, metres=True), {"at": {"way": "w2", "fraction": 0.25}}, ask={"here": True})
    assert "- along w2 to yard (Yard), left, 100 px, 5 m; " in both.question.answer
    assert "- along w2 to hall (Hall), right, 300 px, 15 m; " in both.question.answer
    relative = run(start(cached(*RELATIVE), metres=True), {"at": {"node": "lawn"}}, ask={"here": True})
    assert " m;" not in relative.question.answer


def test_the_eight_directions_are_on_the_picture_and_a_boundary_takes_the_word_clockwise():
    assert [wt.direction_text(d) for d in (0, 22.4999, 22.5, 45, 90, 135, 180, 225, 270, 315, 337.5, 359.9)] == [
        "up", "up", "up and right", "up and right", "right", "down and right", "down", "down and left", "left",
        "up and left", "up", "up"]
    assert wt.direction_text(None) == "on the same point"
    assert wg._direction((0, 0), (0, -5)) == 0.0 and wg._direction((0, 0), (5, 0)) == 90.0


def test_a_question_names_its_goal_by_node_or_place_and_refuses_one_the_map_lacks():
    graph = run(start(), {"at": {"node": "gate"}}).graph
    assert run(graph, ask={"way_to": "Hall"}).text.endswith("A way to Hall on your map: gate, w1, yard, w2, hall.\n")
    assert run(graph, ask={"way_to": "gate"}).text.endswith("You are at gate already.\n")
    assert run(graph, ask={"way_to": "Moon"}).question_refusal.code == "UNKNOWN_GOAL"
    assert run(graph, ask={"way_to": "hall", "here": True}).question_refusal.code == "ARGS"


# ----- one call, several statements -------------------------------------------------------------------------------

def test_each_statement_is_accepted_or_refused_on_its_own_and_a_refused_one_changes_nothing():
    graph = run(start(), {"at": {"node": "gate"}}).graph
    called = run(graph, {"set": {"on": "moon", "name": "wet", "value": True, "known": "seen"}},
                 {"fly": {}}, "not a statement", {"at": {"node": "yard"}, "set": {}},
                 {"judge": {"on": "w1", "for_me": "no"}}, stop=1)
    assert [s.accepted for s in called.statements] == [False, False, False, False, True]
    assert [s.refusal.code for s in called.statements[:4]] == ["UNKNOWN_ID", "UNKNOWN_OP", "SHAPE", "SHAPE"]
    assert called.text.startswith('Not done (set): your map has no node, way or region "moon".\n'     # given_text's echo
                                  'Not done ("fly"): "fly" is not a word of your map (at, add, move, set, judge, '
                                  "retire, rule).\n")
    only = run(graph, {"judge": {"on": "w1", "for_me": "no"}}, stop=1)
    assert wg.state_bytes(called.state) == wg.state_bytes(only.state)
    assert [r.code for r in called.graph.refusals] == ["UNKNOWN_ID", "UNKNOWN_OP", "SHAPE", "SHAPE"]
    lines = wg.refusals_bytes(called.graph).decode("utf-8").splitlines()
    assert json.loads(lines[0])["schema"] == "mapnav.working_graph_refusals/1"
    assert json.loads(lines[1])["code"] == "UNKNOWN_ID" and json.loads(lines[1])["after_seq"] == 1


def test_every_refusal_code_has_its_words_and_a_case():
    cases = {
        "SHAPE": ([7], None), "UNKNOWN_OP": ([{"ask": {"here": True}}], None),
        "WRITER": ([{"moved": {"turn_deg": 0, "walked_m": 0}}], None), "ARGS": ([{"at": {}}], None),
        "BAD_VALUE": ([{"judge": {"on": "w1", "for_me": "maybe"}}], None),
        "UNKNOWN_ID": ([{"retire": {"on": "moon"}}], None), "NOT_A": ([{"move": {"node": "w1", "point": [1, 1]}}], None),
        "OUTSIDE": ([{"move": {"node": "gate", "point": [-1, 1]}}], None),
        "POINT_FRACTIONS": ([{"at": {"point": [0.5625, 0.5]}}], None),
        "NO_POSITION": ([{"add": {"node": "here"}}], None), "SAME_NODE": ([{"add": {"way": ["gate", "gate"]}}], None),
        "NO_SUCH_RULE": ([{"rule": {"drop": {"kind": "stairs"}}}], None),
        "NOT_RETIRED": ([{"retire": {"on": "w1", "back": True}}], None),
    }
    seen = set()
    for code, (statements, ask) in cases.items():
        called = start().call(statements, ask, stop=0, ref="call:0")
        assert called.statements[0].refusal.code == code, code
        seen.add(code)
    assert run(start(), ask={"way_to": "gate"}).question_refusal.code == "NO_POSITION"
    stop = run(run(start(), {"at": {"node": "gate"}}, stop=5).graph, {"at": {"node": "yard"}}, stop=4)
    ref = start().call([{"at": {"node": "gate"}}], stop=0, ref="tool 3")
    assert refused(stop) == "STOP" and ref.statements[0].refusal.code == "REF"
    seen |= {"STOP", "REF", "RETIRED", "END_RETIRED", "ALREADY_RETIRED", "NOT_BUILT", "TOO_MANY", "TOO_MANY_FACTS",
             "RULE_EXISTS", "POSITION_RETIRED", "UNKNOWN_GOAL", "GOAL_RETIRED"}      # each with a test above
    nothing = run(start(), *[{"retire": {"on": n}} for n in ("gate", "yard", "hall", "store")],
                  {"at": {"point": [5, 5]}})
    assert refused(nothing, 5) == "NOTHING_HERE"
    seen.add("NOTHING_HERE")
    assert seen == set(words.REFUSALS)


# ----- the log and its reader -------------------------------------------------------------------------------------

def _rows(data: bytes) -> list:
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def _chained(rows: list) -> bytes:
    """A log's rows as lines again, each entry's prev_sha256 made the sha256 of the line before it."""
    lines = [canonical_json(rows[0]).encode("utf-8") + b"\n"]
    for row in rows[1:]:
        lines.append(canonical_json({**row, "prev_sha256": hashlib.sha256(lines[-1]).hexdigest()}).encode() + b"\n")
    return b"".join(lines)


def _refused(data: bytes, **record):
    with pytest.raises(wg.LogError) as caught:
        wg.read_log(yard_base(), data, **record)
    return caught.value.code, caught.value.index


def test_a_log_of_another_seed_is_refused_and_one_is_read_under_its_own_header():
    graph, _ = owner_example()
    data = wg.log_bytes(graph)
    with pytest.raises(wg.LogError) as caught:
        wg.read_log(plaza(), data)
    assert caught.value.code == "LOG_OTHER_BASE" and caught.value.index == 0
    # the parameters are the header's: a log written with both switches on reads back with them, its answers equal
    switched = start(coordinates=True, metres=True)
    called = run(switched, {"at": {"way": "w2", "fraction": 0.25}}, ask={"here": True})
    again = wg.read_log(yard_base(), wg.log_bytes(called.graph))
    assert again.parameters == wg.default_parameters(coordinates=True, metres=True) and again.answers_rederived
    assert "100 px, 5 m" in again.entries[-1].answer
    rows = _rows(data)
    rows[0]["parameters"]["version"] = 7
    assert _refused(_chained(rows)) == ("LOG_PARAMETERS", 0)
    rows = _rows(data)
    rows[0]["parameters"]["max_added"] = "24"
    assert _refused(_chained(rows)) == ("LOG_PARAMETERS", 0)
    rows = _rows(data)
    del rows[0]["parameters"]["metres"]
    assert _refused(_chained(rows)) == ("LOG_PARAMETERS", 0)


def test_a_log_under_other_words_is_read_with_its_answers_kept_and_under_these_words_re_derived():
    """S6: a log written under other words reads back, its answers kept as written (the chain holds them) and said so;
    under the current words each answer is re-derived and compared."""
    graph, _ = owner_example()
    data = wg.log_bytes(graph)
    assert wg.read_log(yard_base(), data).answers_rederived is True                      # control
    rows = _rows(data)
    rows[0]["words_sha256"] = "0" * 64
    rows[3]["answer"] = "Some older words: gate, w1, yard, w3, store, w4, hall.\n"
    older = wg.read_log(yard_base(), _chained(rows))
    assert older.answers_rederived is False and older.entries[2].answer == rows[3]["answer"]
    assert wg.state_bytes(older.state) == wg.state_bytes(graph.state)
    rows[0]["words_sha256"] = wt.words_sha256()                                          # these words: re-derived
    assert _refused(_chained(rows)) == ("LOG_ANSWER", 3)


def test_a_log_invalid_at_an_entry_is_refused_naming_it():
    graph, _ = owner_example()
    data = wg.log_bytes(graph)
    assert wg.read_log(yard_base(), data).entries == graph.entries                       # control: it reads
    assert wg.read_log(yard_base(), _chained(_rows(data))).entries == graph.entries     # and the re-chaining is exact
    cases = [
        (lambda r: r[3].update(answer="A way to hall on your map: gate, w1, yard, w2, hall.\n"), "LOG_ANSWER", 3),
        (lambda r: r[3].pop("answer"), "LOG_ENTRY", 3),
        (lambda r: r[1].update(answer="x"), "LOG_ENTRY", 1),
        (lambda r: r[2].update(seq=9), "LOG_ENTRY", 2),
        (lambda r: r[2].update(writer="harness"), "WRITER", 2),
        (lambda r: r[5]["args"].update(on="moon"), "UNKNOWN_ID", 5),
        (lambda r: r[4].update(said_at="gate"), "LOG_ENTRY", 4),
    ]
    for change, code, index in cases:
        rows = _rows(data)
        change(rows)
        assert _refused(_chained(rows)) == (code, index), code
    assert _refused(data.replace(b'"seq":1,', b'"seq": 1,'))[0] == "LOG_NOT_CANONICAL"
    assert _refused(data[:-1])[0] == "LOG_BYTES"
    with pytest.raises(wg.LogError) as caught:
        wg.read_log(yard_base(), b"")
    assert caught.value.code == "LOG_BYTES" and "it is empty" in caught.value.reason


def test_the_chain_and_the_record_refuse_every_tampering_by_name():
    """S5: each entry names the sha256 of the line before it, so an entry dropped, changed or moved breaks the chain
    at the entry after it; what a run's record keeps (the log's sha256 and its number of entries) refuses a log cut
    short or its last entry changed. The reviewer's tamperings (probe_tamper.py), each refused by name."""
    graph, _ = owner_example()
    data = wg.log_bytes(graph)
    lines = data.splitlines(keepends=True)
    record = {"record_sha256": hashlib.sha256(data).hexdigest(), "record_entries": len(lines) - 1}
    assert wg.read_log(yard_base(), data, **record).entries == graph.entries             # control
    rows = _rows(data)

    def edited(change, at):
        changed = [dict(r, args=dict(r["args"])) if "args" in r else dict(r) for r in rows]
        change(changed)
        out = list(lines)
        out[at] = canonical_json(changed[at]).encode() + b"\n"
        return b"".join(out)

    swapped = [lines[0], lines[2], lines[1], *lines[3:]]
    renumbered = _rows(data)
    renumbered[1], renumbered[2] = renumbered[2], renumbered[1]
    renumbered[1]["seq"], renumbered[2]["seq"] = 1, 2
    renumbered_lines = list(lines)
    renumbered_lines[1] = canonical_json(renumbered[1]).encode() + b"\n"
    renumbered_lines[2] = canonical_json(renumbered[2]).encode() + b"\n"
    accepted = None                     # read back by the chain alone: only the record can refuse it
    cases = {
        "the last entry dropped": (b"".join(lines[:-1]), accepted),
        "the last two dropped": (b"".join(lines[:-2]), accepted),
        "a middle entry dropped": (b"".join(lines[:3] + lines[4:]), ("LOG_CHAIN", 3)),
        "the last judgment made yes": (edited(lambda r: r[10]["args"].update(for_me="yes"), 10), accepted),
        "the last judgment moved to w1": (edited(lambda r: r[10]["args"].update(on="w1"), 10), accepted),
        "a rule's why changed": (edited(lambda r: r[2]["args"].update(why="I like walkways"), 2), ("LOG_CHAIN", 3)),
        "at and rule swapped, renumbered": (b"".join(renumbered_lines), ("LOG_CHAIN", 1)),
        "at and rule swapped": (b"".join(swapped), ("LOG_CHAIN", 1)),
    }
    for name, (tampered, by_chain) in cases.items():
        if by_chain is None:
            wg.read_log(yard_base(), tampered)
        else:
            assert _refused(tampered) == by_chain, name
        assert _refused(tampered, record_sha256=record["record_sha256"]) == ("LOG_RECORD", 0), name
    # the number of entries alone catches a cut
    assert _refused(b"".join(lines[:-1]), record_entries=record["record_entries"]) == ("LOG_RECORD", 0)


def test_a_question_s_answer_is_in_the_log_and_the_state_derives_the_stated_position():
    graph, answers = owner_example()
    asks = [e for e in graph.entries if e.op == "ask"]
    assert [e.answer for e in asks] == [c.question.answer for c in answers if c.question is not None]
    assert all("said_at" not in e.to_json() for e in graph.entries)
    assert graph.state.located == wg.Located(wg.Position(node="yard"), 7, 2)


# ----- words ------------------------------------------------------------------------------------------------------

def test_every_word_is_in_one_module_and_hashed():
    named = {name for name, value in vars(words).items() if name.isupper() and name != "WORDS"}
    assert named == set(words.WORDS)
    first = wt.words_sha256()
    for name in words.WORDS:
        value = getattr(words, name)
        changed = value + " " if isinstance(value, str) else value + 1 if isinstance(value, int) else (
            {**value, "SHAPE": value.get("SHAPE", "") + " "} if isinstance(value, dict) else (*value[:-1], "x"))
        setattr(words, name, changed)
        try:
            assert wt.words_sha256() != first, name
        finally:
            setattr(words, name, value)
    assert wt.words_sha256() == first == WORDS_SHA256
    for module in (wg, wt):                                      # no sentence of the answers outside the words
        source = inspect.getsource(module)
        assert "You say" not in source and "Your map" not in source and "your rule" not in source


WORDS_SHA256 = "a7f959b1406027d8e34019c4b5a010ea30d31250789a5ee487d3440382b37cad"   # a re-pin is deliberate (G4: POINT_AWAY_NODE,
# POINT_AWAY_WAY; a4b20f0c... before it, after G3's fix pass: POINT_FRACTIONS, SEED_ID_LONG)


# ----- the copies of today's private helpers, held equal ----------------------------------------------------------

def test_the_copied_helpers_equal_today_s():
    values = [0, 1, -1.5, 1e308, float("inf"), float("nan"), 10 ** 400, True, False, None, "1", [1], {"a": 1}, (1, 2)]
    assert [wg._is_number(v) for v in values] == [wm._is_number(v) for v in values]
    nested = [{"a": (1, [2, (3,)]), "b": {"c": (4,)}}, (1,), [], "x", 5]
    assert [wg._thawed(v) for v in nested] == [wm._thawed(v) for v in nested]
    assert wg._size_text((1600, 800)) == wm._size_text((1600, 800))     # the same text; written with the words module's form
    for name in ("_is_number", "_thawed"):                         # the bodies are the same code, docstrings aside
        assert _body(getattr(wg, name)) == _body(getattr(wm, name)), name


def _body(function) -> list[str]:
    tree = ast.parse(inspect.getsource(function)).body[0]
    body = tree.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return [ast.dump(item) for item in body]


# ----- what the core does not know --------------------------------------------------------------------------------

def test_the_core_gives_no_fact_name_a_meaning():
    """The same statements with any fact name, and any value, take out the same elements."""
    outs = set()
    for name, value in (("kind", "stairs_up"), ("door", "closed"), ("zz9", 7), ("flooded", True)):
        state = run(start(), {"set": {"on": "w3", "name": name, "value": value, "known": "seen"}},
                    {"rule": {"avoid": {name: value}}}).state
        outs.add(tuple(state.taken_out()))
    assert outs == {("w3",)}


def test_the_core_imports_no_body_no_card_and_nothing_outside_the_toolkit():
    allowed = {"__future__", "dataclasses", "decimal", "hashlib", "json", "math", "re", "statistics", "types", "typing",
               "unicodedata"}                                   # the Unicode classes of a line break (the G2 second fix pass)
    toolkit = {"working_graph", "working_graph_text", "working_graph_words", "working_map", "working_map_text",
               "records", "contracts", "topo"}
    for module in (wg, wt, words):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for item in ast.walk(tree):
            if isinstance(item, ast.Import):
                assert {a.name for a in item.names} <= allowed, module.__name__
            elif isinstance(item, ast.ImportFrom):
                if item.level:
                    names = {item.module} if item.module else {a.name for a in item.names}
                    assert names <= toolkit, (module.__name__, names)
                else:
                    assert item.module in allowed, (module.__name__, item.module)
        assert "robot_card" not in Path(module.__file__).read_text(encoding="utf-8")


# ----- the fix pass: S7, S8 and the name note ---------------------------------------------------------------------

def test_way_to_from_an_earlier_position_says_the_metres_reported_since():
    graph = run(start(), {"at": {"node": "gate"}}, ask={"way_to": "store"}).graph
    assert run(graph, ask={"way_to": "store"}, stop=1).question.answer == \
        "A way to store on your map: gate, w1, yard, w3, store.\n"                     # control: no walk, no line
    walked = run(graph, {"moved": {"turn_deg": 0, "walked_m": 12.5}}, {"moved": {"turn_deg": 90, "walked_m": 12.5}},
                 stop=3, writer="harness").graph
    answer = run(walked, ask={"way_to": "store"}, stop=9).question.answer
    assert answer.startswith("You said you are at gate at stop 0; since then the step tool has reported 25 m walked.\n"
                             "A way to store on your map: gate, w1, yard, w3, store.\n")
    unknown = run(walked, {"moved": {"turn_deg": None, "walked_m": None}}, stop=9, writer="harness").graph
    assert run(unknown, ask={"way_to": "store"}, stop=9).question.answer.startswith(
        "You said you are at gate at stop 0; since then a step did not report its metres, so how far you have walked "
        "is not known.\n")


def test_retiring_a_taken_out_element_does_not_bring_it_back():
    """R06: an element that leaves the taken-out set because it is retired is not brought back."""
    graph = run(start(), {"judge": {"on": "w3", "for_me": "no"}}).graph
    called = run(graph, {"retire": {"on": "w3"}})
    assert called.statements[0].brought_back == () and "brings back" not in called.text
    back = run(graph, {"judge": {"on": "w3", "for_me": "yes"}})
    assert back.statements[0].brought_back == ("w3",)                                  # control


def test_a_retired_region_s_judgment_stops_counting_and_between_regions_the_latest_judgment_wins():
    """R07 and R08."""
    graph = run(start(), {"add": {"region": ["w3"], "name": "a"}}, {"add": {"region": ["w3"], "name": "b"}},
                {"judge": {"on": "g1", "for_me": "no"}}, {"judge": {"on": "g2", "for_me": "unknown"}}).graph
    assert "w3" not in graph.state.taken_out()                          # g2 is the latest: unknown counts
    later = run(graph, {"judge": {"on": "g1", "for_me": "no"}})
    assert later.state.out_reasons("w3") == (wg.Out(judgment=later.state.judgments["g1"][-1], region="g1"),)
    retired = run(later.graph, {"retire": {"on": "g1"}}).state
    assert "w3" not in retired.taken_out()
    only = run(start(), {"add": {"region": ["w3"], "name": "a"}}, {"judge": {"on": "g1", "for_me": "no"}},
               {"retire": {"on": "g1"}}).state
    assert "w3" not in only.taken_out()


def test_here_s_way_lines_are_bounded():
    """R15: a node with 13 ways shows 12 and says how many more."""
    from working_map_fixtures import star
    called = run(start(star(leaves=13)), {"at": {"node": "hub"}}, ask={"here": True})
    lines = called.question.answer.splitlines()
    assert sum(line.startswith("- s") for line in lines) == 12 and lines[-1] == "and 1 more lines"


def test_an_age_of_one_stop_and_of_more():
    """R16."""
    graph = run(start(), {"set": {"on": "w1", "name": "wet", "value": True, "known": "seen"}}, stop=2).graph
    assert "wet = true (seen, 1 stop ago)" in run(graph, {"at": {"node": "gate"}}, ask={"here": True},
                                                  stop=3).question.answer
    assert "wet = true (seen, 2 stops ago)" in run(graph, {"at": {"node": "gate"}}, ask={"here": True},
                                                   stop=4).question.answer
    assert "wet = true (seen, this stop)" in run(graph, {"at": {"node": "gate"}}, ask={"here": True},
                                                 stop=2).question.answer


def test_taking_a_fact_off_never_counts_against_the_twelve():
    """R20: at twelve facts, taking off a name the element does not hold is accepted."""
    full = run(start(), *[{"set": {"on": "w1", "name": f"f{k}", "value": k, "known": "guess"}} for k in range(10)])
    assert all(s.accepted for s in full.statements)
    off = run(full.graph, {"set": {"on": "w1", "name": "absent", "value": None}},
              {"set": {"on": "w1", "name": "one_more", "value": 1, "known": "guess"}})
    assert off.statements[0].accepted and refused(off, 2) == "TOO_MANY_FACTS"


def test_an_added_node_named_like_a_place_says_it_joins_it():
    called = run(start(), {"add": {"node": [1500, 100], "name": "Hall"}})
    assert "Note: hall already has that name; a way to Hall goes to whichever of them is best.\n" in called.text
    assert called.state.goal_nodes("Hall") == ("hall", "x1")
    assert "Note" not in run(start(), {"add": {"node": [1500, 100], "name": "Shed"}}).text             # control


def test_the_steps_report_and_a_region_are_said_in_plain_words():
    graph = run(start(), {"at": {"node": "gate"}}).graph
    moved = run(graph, {"moved": {"turn_deg": None, "walked_m": None}}, writer="harness")
    assert moved.text.startswith("The step tool reported: turn not reported, metres not reported.\n")
    region = run(graph, {"add": {"region": ["w3"], "name": "side", "facts": {"wet": False}, "known": "seen"}})
    assert region.text.startswith("Added: region g1 (yours), side, with 1 member: w3. Its facts: wet = false (seen).\n")
    one = run(region.graph, {"set": {"on": "g1", "name": "kind", "value": "mud", "known": "seen"}})
    assert "1 of its members has a kind of its own, which counts for it instead.\n" in one.text
    why = run(graph, {"set": {"on": "w1", "name": "status", "value": "supported", "known": "tried",
                              "why": "I walked it"}})
    assert "Changed: way w1 status = supported (tried): I walked it.\n" in why.text


def test_replay_refuses_an_answer_on_a_statement_s_entry():
    graph = run(start(), {"at": {"node": "gate"}}).graph
    assert wg.replay(yard_base(), graph.entries).located.position == wg.Position(node="gate")      # control
    entry = replace(graph.entries[0], answer="You are at gate already.\n")
    with pytest.raises(wg.LogError) as caught:
        wg.replay(yard_base(), [entry])
    assert (caught.value.code, caught.value.index) == ("LOG_ENTRY", 1)


def test_an_answer_the_doubt_does_not_change_says_nothing_of_it():
    """A way the map draws unsurely that the found way uses all the same is not named."""
    doubtful = {**YARD, "edges": [dict(e, status="uncertain") if e["id"] == "w1" else e for e in YARD["edges"]]}
    graph = run(start(make_base(reading_bytes(doubtful), None, PICTURE)), {"at": {"node": "gate"}}).graph
    assert graph.state.doubted("w1")                                                       # control: it is doubted
    assert run(graph, ask={"way_to": "yard"}).question.answer == "A way to yard on your map: gate, w1, yard.\n"


def test_a_call_asking_here_says_the_position_once():
    graph = run(start(), {"at": {"node": "yard"}}).graph
    called = run(graph, {"judge": {"on": "w3", "for_me": "no"}}, ask={"here": True}, stop=1)
    assert "You last said" not in called.text and called.text.count("You say you are at: yard (Yard)") == 1
    plain = run(graph, {"judge": {"on": "w3", "for_me": "no"}}, ask={"way_to": "hall"}, stop=1)
    assert "You last said you are at yard (stop 0).\n" in plain.text                       # control


def test_the_chain_alone_does_not_catch_the_last_entry_dropped_or_changed():
    """What the chain is, and no more: nothing after the last entry holds its hash, so a log with its last entry
    dropped, or its last entry changed, still reads by the chain alone. Only what the run's record keeps (the log's
    sha256 and number of entries) refuses it; the wiring package records them."""
    graph, _ = owner_example()
    data = wg.log_bytes(graph)
    lines = data.splitlines(keepends=True)
    last = json.loads(lines[-1])
    last["args"]["for_me"] = "yes"
    changed = b"".join(lines[:-1]) + canonical_json(last).encode() + b"\n"
    dropped = b"".join(lines[:-1])
    assert len(wg.read_log(yard_base(), dropped).entries) == len(graph.entries) - 1         # reads: chain alone
    assert wg.read_log(yard_base(), changed).entries[-1].args["for_me"] == "yes"           # reads: chain alone
    inner = b"".join(lines[:2]) + lines[2].replace(b"I am wheeled", b"I am tracked") + b"".join(lines[3:])
    assert _refused(inner) == ("LOG_CHAIN", 3)                                               # control: inside, refused
    record = {"record_sha256": hashlib.sha256(data).hexdigest(), "record_entries": len(graph.entries)}
    assert _refused(dropped, **record) == ("LOG_RECORD", 0)
    assert _refused(changed, **record) == ("LOG_RECORD", 0)
    assert _refused(dropped, record_entries=record["record_entries"]) == ("LOG_RECORD", 0)


# ----- G4: a position stated by a point says how far the point is from where the map put it -----------------------
# The yard's picture is 1600 x 800: gate (100, 400), yard (500, 400), hall (900, 400), store (700, 650); w1 runs from gate
# to yard along y = 400; node_radius_px is 16.

def _at(point, *more, ask=None, graph=None, stop=1):
    return run(graph or start(), {"at": {"point": point}}, *more, ask=ask, stop=stop)


@pytest.mark.parametrize("point, line", [
    ([100, 400], "You say you are at: gate. (The point [100, 400] is there on your map.)"),                # on the node
    ([100, 384], "You say you are at: gate. (The point [100, 384] is there on your map.)"),                # at the radius
    ([100, 383], "You say you are at: gate. The point [100, 383] you gave is 17 pixels from gate on your map."),  # 1 px beyond
    ([100, 382.5], "You say you are at: gate. The point [100, 382.5] you gave is 18 pixels from gate on your map."),  # half up
    ([1, 1], "You say you are at: gate. The point [1, 1] you gave is 411 pixels from gate on your map."),  # far from all
    ([300, 400], "You say you are on way w1, at 0.5 of the way from gate to yard. (The point [300, 400] is there on your map.)"),
    ([300, 416], "You say you are on way w1, at 0.5 of the way from gate to yard. (The point [300, 416] is there on your map.)"),
    ([300, 417], "You say you are on way w1, at 0.5 of the way from gate to yard. The point [300, 417] you gave is 17 pixels "
                 "from way w1 on your map."),
    ([300, 600], "You say you are on way w1, at 0.5 of the way from gate to yard. The point [300, 600] you gave is 200 pixels "
                 "from way w1 on your map."),
    # to the way, not to the position's rounded fraction: the projection is at 0.525 (50 px), the position at 0.55 (51 px)
    ([310, 450], "You say you are on way w1, at 0.55 of the way from gate to yard. The point [310, 450] you gave is 50 pixels "
                 "from way w1 on your map."),
    # beside a way near its end: the fraction rounds to 0, so the position is gate and the distance is to gate (18.8 px)
    ([108, 383], "You say you are at: gate. The point [108, 383] you gave is 19 pixels from gate on your map."),
])
def test_an_at_by_a_point_says_how_far_the_point_is_from_where_it_was_put_beyond_the_radius(point, line):
    """Within node_radius_px of the node (or of the way) it was put on, the point is there (AT_POINT, as before); beyond it,
    the answer gives the distance in whole pixels instead (POINT_AWAY_NODE, POINT_AWAY_WAY): to the node, or to the way."""
    called = _at(point)
    assert called.text == line + "\n"
    assert called.state.point_away(called.state.located)[1] == ("pixels" in line)


def test_every_telling_of_a_far_point_says_the_distance_and_a_near_one_says_nothing_new():
    """The line after a step and every LAST_AT, here's first line and way_to's line on the walks since each carry the
    sentence for a far point; for a point within the radius each is as it was. Control: a position stated by a node."""
    far = _at([1, 1]).graph
    sentence = " The point [1, 1] you gave is 411 pixels from gate on your map."
    assert wt.step_line_text(far.state) == ("You last said you are at gate (stop 1)." + sentence +
                                            " Since then the step tool has reported no walk.")
    assert run(far, {"rule": {"avoid": {"kind": "stairs"}}}, stop=2).text.endswith(
        "You last said you are at gate (stop 1)." + sentence + "\n")
    assert run(far, ask={"here": True}, stop=2).text.startswith("You say you are at: gate (Gate), since stop 1." + sentence + "\n")
    walked = run(far, {"moved": {"turn_deg": 0, "walked_m": 2}}, stop=2, writer="harness").graph
    assert ("\nYou said you are at gate at stop 1; since then the step tool has reported 2 m walked." + sentence + "\n") in run(
        walked, ask={"way_to": "hall"}, stop=3).text
    # in one call with here, the at's line is dropped and here says it once
    both = _at([1, 1], ask={"here": True}).text
    assert both.count(sentence) == 1 and both.startswith("You say you are at: gate (Gate), since stop 1." + sentence)
    for near in (_at([100, 384]).graph, run(start(), {"at": {"node": "gate"}}, stop=1).graph):
        assert wt.step_line_text(near.state) == "You last said you are at gate (stop 1). Since then the step tool has reported no walk."
        assert run(near, ask={"here": True}, stop=2).text.startswith("You say you are at: gate (Gate), since stop 1.\n")
    on_way = _at([300, 600]).graph
    assert wt.step_line_text(on_way.state) == ("You last said you are on way w1 at 0.5 (stop 1). The point [300, 600] you gave is "
                                               "200 pixels from way w1 on your map. Since then the step tool has reported no walk.")
    assert run(on_way, ask={"here": True}, stop=2).text.startswith(
        "You say you are on way w1, at 0.5 of the way from gate to yard, since stop 1. The point [300, 600] you gave is 200 "
        "pixels from way w1 on your map.\n")


def test_a_later_at_by_a_node_or_a_way_says_no_distance():
    far = _at([1, 1]).graph
    for at in ({"node": "yard"}, {"way": "w1", "fraction": 0.5}):
        assert "pixels" not in wt.step_line_text(run(far, {"at": at}, stop=2).state)


def test_after_a_move_the_distance_is_measured_to_the_node_s_newest_point():
    """The state keeps the point; the distance is measured as the graph stands, so a move of the node the position was put
    on changes it: moved onto the point, the tellings say nothing more; moved away from a point that was there, they say
    the new distance. The at's own answer is the state's when the at was applied, even with a move after it in the call."""
    called = _at([1, 1], {"move": {"node": "gate", "point": [1, 1]}})
    assert called.text.startswith("You say you are at: gate. The point [1, 1] you gave is 411 pixels from gate on your map.\n")
    assert wt.step_line_text(called.state) == "You last said you are at gate (stop 1). Since then the step tool has reported no walk."
    assert called.state.point_away(called.state.located) == (0.0, False)
    near = _at([100, 384]).graph
    moved = run(near, {"move": {"node": "gate", "point": [100, 700]}}, stop=2)
    assert moved.text.endswith("You last said you are at gate (stop 1). The point [100, 384] you gave is 316 pixels from gate "
                               "on your map.\n")
    # a way's end moved: measured to the way as it stands (yard moved down, w1 slants away from [300, 417])
    on_way = _at([300, 417]).graph
    assert "17 pixels from way w1" in wt.step_line_text(on_way.state)
    slanted = run(on_way, {"move": {"node": "yard", "point": [500, 800]}}, stop=2).graph
    # w1 now runs from (100, 400) to (500, 800); the foot of [300, 417] is (208.5, 508.5), 129.4 px away
    assert "The point [300, 417] you gave is 129 pixels from way w1 on your map." in wt.step_line_text(slanted.state)
    # past an end of the way as it stands, measured to that end: yard moved to the left of the point
    past = run(on_way, {"move": {"node": "yard", "point": [200, 400]}}, stop=2).graph
    assert "The point [300, 417] you gave is 101 pixels from way w1 on your map." in wt.step_line_text(past.state)


def test_after_the_node_is_retired_the_last_at_still_says_the_distance_and_here_is_refused_as_before():
    far = _at([1, 1]).graph
    retired = run(far, {"retire": {"on": "gate"}}, stop=2)
    assert retired.text == ("Retired: node gate.\nIts ways are out with it: w1.\nIt is where you last said you are.\n"
                            "You last said you are at gate (stop 1). The point [1, 1] you gave is 411 pixels from gate on your map.\n")
    asked = run(retired.graph, ask={"here": True}, stop=3)
    assert asked.question_refusal.code == "POSITION_RETIRED"
    assert asked.text.endswith("Not done (ask): you last said you are at gate, which is retired now; say where you are (at).\n")


def test_the_point_is_folded_from_the_log_and_replay_equals_the_incremental_state():
    """The at entry holds the point, so replay gives it: the state's position keeps it (state.json's optional "point", only
    for a position stated by a point), the log's lines are as before, and a here asked after it reads back re-derived."""
    graph = _at([1, 1], ask={"here": True}).graph
    graph = run(graph, {"move": {"node": "gate", "point": [100, 700]}}, ask={"here": True}, stop=2).graph
    data = wg.log_bytes(graph)
    again = wg.read_log(yard_base(), data)
    assert again.answers_rederived and wg.state_bytes(again.state) == wg.state_bytes(graph.state)
    assert wg.state_bytes(wg.replay(yard_base(), graph.entries)) == wg.state_bytes(graph.state)
    assert graph.state.to_json()["position"] == {"node": "gate", "seq": 1, "stop": 1, "walked": [], "point": [1.0, 1.0]}
    assert json.loads(data.splitlines()[1])["args"] == {"point": [1, 1]}
    assert "point" not in run(start(), {"at": {"node": "gate"}}, stop=1).state.to_json()["position"]
    assert "pixels" in graph.entries[-1].answer and "pixels" in graph.entries[1].answer


def test_a_refused_point_is_refused_as_before():
    """Outside the picture, fractions, no live node: refused in today's words; nothing is said of a distance."""
    assert refused(_at([5000, 1])) == "OUTSIDE" and refused(_at([0.5, 0.5])) == "POINT_FRACTIONS"
    graph = start()
    for node in ("gate", "yard", "hall", "store"):
        graph = run(graph, {"retire": {"on": node}}).graph
    empty = _at([1, 1], graph=graph)
    assert refused(empty) == "NOTHING_HERE" and "pixels" not in empty.text


# ----- G4's fix pass: the point kept exactly, the log's own radius, the two tellings left, half up ----------------

def test_the_point_is_kept_exactly_in_every_later_telling_and_in_state_json():
    """A point with fractions is told back as given, in the line after a step and in here, and state.json's position holds
    its exact numbers (bytes, so 100.5 is not 100 and 382.25 is not 382)."""
    graph = _at([100.5, 382.25]).graph                               # 17.76 px from gate (100, 400)
    sentence = " The point [100.5, 382.25] you gave is 18 pixels from gate on your map."
    assert wt.step_line_text(graph.state) == ("You last said you are at gate (stop 1)." + sentence +
                                              " Since then the step tool has reported no walk.")
    assert run(graph, ask={"here": True}, stop=2).text.startswith("You say you are at: gate (Gate), since stop 1." + sentence + "\n")
    assert (b'"position":{"node":"gate","point":[100.5,382.25],"seq":1,"stop":1,"walked":[]}'
            in wg.state_bytes(graph.state))
    again = wg.read_log(yard_base(), wg.log_bytes(graph))
    assert wg.state_bytes(again.state) == wg.state_bytes(graph.state)


def test_the_threshold_is_the_log_s_own_node_radius_px():
    """Under node_radius_px 30, a point 20 px from gate is there and says nothing more later; one 31 px away is told its
    distance. Control: under the default 16, the point 20 px away is told its distance."""
    wide = start(node_radius_px=30)
    near = _at([100, 380], graph=wide)
    assert near.text == "You say you are at: gate. (The point [100, 380] is there on your map.)\n"
    assert wt.step_line_text(near.state) == "You last said you are at gate (stop 1). Since then the step tool has reported no walk."
    far = _at([100, 369], graph=wide)
    assert far.text == "You say you are at: gate. The point [100, 369] you gave is 31 pixels from gate on your map.\n"
    assert _at([100, 380]).text == "You say you are at: gate. The point [100, 380] you gave is 20 pixels from gate on your map.\n"


def test_way_since_unknown_and_the_call_s_last_at_on_a_way_carry_the_distance():
    """The two tellings the first build left untested: way_to after a walk that reported no metres (WAY_SINCE_UNKNOWN), and
    the LAST_AT of a call with no at when the position is on a way."""
    far = _at([1, 1]).graph
    unknown = run(far, {"moved": {"turn_deg": 0, "walked_m": None}}, stop=2, writer="harness").graph
    assert ("\nYou said you are at gate at stop 1; since then a step did not report its metres, so how far you have walked is "
            "not known. The point [1, 1] you gave is 411 pixels from gate on your map.\n") in run(
        unknown, ask={"way_to": "hall"}, stop=3).text
    on_way = _at([300, 600]).graph
    assert run(on_way, {"rule": {"avoid": {"kind": "mud"}}}, stop=2).text.endswith(
        "You last said you are on way w1 at 0.5 (stop 1). The point [300, 600] you gave is 200 pixels from way w1 on your map.\n")


@pytest.mark.parametrize("point, px", [([100, 381.5], "19"), ([100, 382.5], "18")])
def test_the_pixels_are_rounded_half_up_not_to_even(point, px):
    """18.5 px is told 19 (banker's rounding would say 18); 17.5 px is told 18 (both say 18)."""
    assert _at(point).text == (f"You say you are at: gate. The point [{point[0]}, {point[1]}] you gave is {px} pixels from gate "
                               "on your map.\n")
