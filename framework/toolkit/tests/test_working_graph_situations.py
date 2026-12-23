"""The seven situations (P31's spec attack, section 2) as statements to the working graph
(``mapnav_toolkit.working_graph``, P31 G1a.5): each is the agent's own statements, and the core answers from them
alone; nothing in it knows doors, water, stairs or bodies. Readings: PLAZA (a door, e5, and stairs, e3) and area C's
reading (39b92b93..., the pilot's map: a lawn and its sculptures, an uncertain crossing xs)."""
from working_map_fixtures import RELATIVE, cached, plaza

from mapnav_toolkit import working_graph as wg


def run(graph, *statements, ask=None, stop=0):
    return graph.call(list(statements), ask, stop=stop, ref=f"call:{stop}")


def area_c():
    return wg.WorkingGraph.start(cached(*RELATIVE))


def test_a_closed_door_for_a_body_that_cannot_open_one():
    """The agent meets door e5 closed; its card says it cannot open doors: one fact and its judgment."""
    graph = run(wg.WorkingGraph.start(plaza()), {"at": {"node": "j1"}},
                {"set": {"on": "e5", "name": "door", "value": "closed", "known": "seen"}},
                {"judge": {"on": "e5", "for_me": "no", "why": "closed, and I cannot open doors (my card)"}},
                ask={"way_to": "kiosk"})
    assert graph.text.endswith("No way to kiosk is left on your map that keeps your judgments and rules.\n"
                               "Taken out on the best way there if nothing were taken out: way e5 (your judgment: not for you).\n")
    # a body that can open doors writes no judgment and is given the door
    other = run(wg.WorkingGraph.start(plaza()), {"at": {"node": "j1"}},
                {"set": {"on": "e5", "name": "door", "value": "closed", "known": "seen"}}, ask={"way_to": "kiosk"})
    assert other.text.endswith("A way to kiosk on your map: j1, e5, kiosk.\n")
    # the same as a standing rule: every door the agent finds closed, now and later
    ruled = run(wg.WorkingGraph.start(plaza()), {"rule": {"avoid": {"door": "closed"}, "why": "I cannot open doors"}},
                {"set": {"on": "e5", "name": "door", "value": "closed", "known": "seen"}})
    assert ruled.statements[1].taken_out.keys() == {"e5"}



def test_a_door_found_propped_open_for_a_body_that_cannot_open_doors():
    """S3 (the reviewer's probe_bodies.py, part B): a rule from the card avoids every door; at the kiosk the agent finds
    e5 propped open and judges it yes. Its own yes lifts the rule for e5 alone: no false fact is needed."""
    graph = run(wg.WorkingGraph.start(plaza()), {"at": {"node": "gate"}},
                {"rule": {"avoid": {"kind": "door"}, "why": "I cannot open doors (my card)"}}, ask={"way_to": "Kiosk"})
    assert graph.text.endswith("Taken out on the best way there if nothing were taken out: way e5 (kind = door, from "
                               "the map: your rule).\n")
    called = run(graph.graph, {"at": {"node": "j1"}},
                 {"set": {"on": "e5", "name": "door", "value": "open", "known": "seen", "why": "propped open"}},
                 {"judge": {"on": "e5", "for_me": "yes", "why": "it is propped open"}}, ask={"way_to": "Kiosk"}, stop=1)
    assert ("Your judgment: way e5 is for you (it is propped open).\n"
            "For way e5 it lifts: kind = door, from the map: your rule.\n"
            "That brings back: way e5, j1 to kiosk.\n") in called.text
    assert called.text.endswith("A way to Kiosk on your map: j1, e5, kiosk.\n")
    assert called.state.counting_facts("e5")["kind"][0].value == "door"          # the map's kind stays true
    assert called.state.rules                                                      # the rule stands for other doors


def test_a_flooded_path():
    graph = run(area_c(), {"at": {"node": "lawn"}},
                {"set": {"on": "l2", "name": "flooded", "value": True, "known": "seen", "why": "water across it"}},
                {"judge": {"on": "l2", "for_me": "no", "why": "flooded"}}, ask={"way_to": "sculptures"}, stop=3)
    assert graph.text.endswith("Taken out on the best way there if nothing were taken out: way l2 (your judgment: not for you).\n")
    dry = run(graph.graph, {"at": {"node": "lawn"}},
              {"set": {"on": "l2", "name": "flooded", "value": False, "known": "seen"}},
              {"judge": {"on": "l2", "for_me": "yes", "why": "dry now"}}, ask={"way_to": "sculptures"}, stop=9)
    assert ("Changed: way l2 flooded = false (seen; you said true at stop 3, and this one counts now).\n"
            "Your judgment: way l2 is for you (dry now).\nYou said no at stop 3; this one counts now.\n"
            "That brings back: way l2, lawn to sculptures.\n") in dry.text
    assert dry.text.endswith("A way to sculptures on your map: lawn, l2, sculptures.\n")


def test_stairs_for_a_wheeled_body():
    """One rule from the card; the map's own kind does the rest (C1)."""
    called = run(wg.WorkingGraph.start(plaza()), {"at": {"node": "gate"}},
                 {"rule": {"avoid": {"kind": "stairs"}, "why": "I am wheeled (my card)"}}, ask={"way_to": "terrace"})
    assert "That takes out: way e3, j1 to stairs_top (kind = stairs, from the map: your rule).\n" in called.text
    assert called.text.endswith("Taken out on the best way there if nothing were taken out: way e3 (kind = stairs, from the map: "
                                "your rule).\n")


def test_a_place_that_moved():
    """The red-roofed building is further east than the map drew it: one move; its id, way and place name stay."""
    graph = area_c()
    before = graph.state.length_px("rd")
    x, y = graph.state.nodes["red_roofed"].pixel
    called = run(graph, {"move": {"node": "red_roofed", "point": [x + 120, y], "known": "seen",
                                  "why": "it stands past the junction"}},
                 {"at": {"node": "c_red_jn"}}, ask={"way_to": "Red-roofed building"})
    state = called.state
    assert state.length_px("rd") != before and state.nodes["red_roofed"].points[0][:2] == (x, y)
    assert called.text.endswith("A way to Red-roofed building on your map: c_red_jn, rd, red_roofed.\n")
    assert wg.locate(state, x + 120, y) == wg.Position(node="red_roofed")


def test_a_path_the_map_lacks():
    """A path from the sculptures to the red-roofed building that the map does not draw: one add."""
    graph = run(area_c(), {"at": {"node": "sculptures"}},
                {"add": {"way": ["sculptures", "red_roofed"], "facts": {"kind": "walkway"}, "known": "seen",
                         "why": "a paved path between them"}}, ask={"way_to": "red_roofed"})
    assert "Added: way x1 (yours), sculptures to red_roofed, kind = walkway (seen).\n" in graph.text
    assert graph.text.endswith("A way to red_roofed on your map: sculptures, x1, red_roofed.\n")
    # an end the map lacks too: a node, then the way to it
    shed = run(area_c(), {"add": {"node": [700, 300], "name": "Shed"}}, {"add": {"way": ["x1", "lawn"]}},
               {"at": {"node": "lawn"}}, ask={"way_to": "Shed"})
    assert shed.text.endswith("A way to Shed on your map: lawn, x2, x1.\n")


def test_a_map_link_that_is_not_there():
    graph = area_c()
    through = run(graph, {"at": {"node": "f_xs_e"}}, ask={"way_to": "e_xs_w"})
    assert through.result.ways == ("xs",)                                    # control: the map's link is used
    called = run(graph, {"retire": {"on": "xs", "why": "no crossing here"}}, {"at": {"node": "f_xs_e"}},
                 ask={"way_to": "e_xs_w"})
    assert "Retired: way xs (no crossing here).\n" in called.text
    assert "xs" not in called.result.ways and called.result.found
    answer = run(called.graph, ask={"here": True}).question.answer
    assert "- f5 to exit_s_east" in answer and "- xs " not in answer


def test_a_wing_to_stay_out_of():
    """The lawn and its sculptures as a region, judged not for this body; the goal inside is still reached."""
    members = ["l1", "lawn", "l2", "sculptures", "l3", "sc_bend", "l4", "l5"]
    called = run(area_c(), {"add": {"region": members, "name": "the lawn"}},
                 {"judge": {"on": "g1", "for_me": "no", "why": "soft ground; my wheels sink"}},
                 {"at": {"node": "rb_e_jn"}}, ask={"way_to": "sculptures"})
    assert called.statements[1].taken_out.keys() == set(members)
    assert called.text.endswith("No way to sculptures is left on your map that keeps your judgments and rules.\n"
                                "Taken out on the best way there if nothing were taken out: way l1 (your judgment on region g1: not for "
                                "you), node lawn (your judgment on region g1: not for you), way l2 (your judgment on "
                                "region g1: not for you).\n")
    # the goal node itself is never taken out, but the wing's ways into it are: from outside, no way reaches it
    assert "No way to lawn is left" in run(called.graph, ask={"way_to": "lawn"}).text
    # a wing of nodes only: the goal inside is reached, and the answer says it is taken out
    nodes = run(area_c(), {"add": {"region": ["lawn", "sculptures"], "name": "the lawn"}},
                {"judge": {"on": "g1", "for_me": "no"}}, {"at": {"node": "rb_e_jn"}}, ask={"way_to": "lawn"})
    assert nodes.text.endswith("A way to lawn on your map: rb_e_jn, l1, lawn.\n"
                               "lawn is taken out (your judgment on region g1: not for you); "
                               "the way ends there all the same.\n")
