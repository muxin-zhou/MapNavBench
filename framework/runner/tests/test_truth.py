"""The evaluation side's truth module (mapnav_runner.truth): the area's files, episodes and G*, a level's warp, node
positions and label footprints, names and places, route geometry, the true pose at a time (the scorer's) and the
legal geodesic distance. Synthetic geometry where a rule is checked; this repository's area C truth for the files."""
import json
import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from mapnav_runner import truth
from mapnav_runner.paths import REPO

L_LEFT = truth.Polyline([(0, 0), (10, 0), (10, 10)])     # east, then a left turn to north
L_RIGHT = truth.Polyline([(0, 0), (10, 0), (10, -10)])   # east, then a right turn to south


def close(a, b, tol=1e-6) -> bool:
    return a is not None and abs(a - b) <= tol


# ----- files, episodes, G* --------------------------------------------------------------------------------------------
def test_the_files_of_an_area_and_a_level():
    assert truth.files("C") == {"episodes": REPO / "data/truth/area_C/episodes/dev/episodes.jsonl",
                                "gt_directory": REPO / "data/truth/area_C/gt_graph",
                                "area_frame": REPO / "data/truth/area_C/gt_graph/band_20m/band_20m_classes.json"}
    assert truth.files("Q", "test")["episodes"] == REPO / "data/truth/area_Q/episodes/test/episodes.jsonl"
    level = truth.level_files("C", "L2")
    assert level == {"map": REPO / "data/maps/area_C/L2/map.png", "parse": REPO / "data/areas/area_C/L2/prior/topology.json",
                     "parse_record": REPO / "data/areas/area_C/L2/prior/parse_record.json",
                     "warp": REPO / "data/truth/area_C/L2/warp.json", "labels": REPO / "data/truth/area_C/L2/labels.json"}
    assert all(p.is_file() for p in level.values())


def test_episodes_are_read_strictly_and_their_goal_decoded(tmp_path, monkeypatch):
    rows = truth.read_episodes("C")
    assert len(rows) == 100 and rows[0]["episode_id"] == "area_C-L1-dev-0001" and isinstance(rows[0]["goal"], dict)
    assert truth.episodes("C")["area_C-L2-dev-0029"]["goal"]["name"] == "Tall sculptures"
    assert truth.read_episodes("C") is not rows and truth.read_episodes("C")[0] is not rows[0]    # fresh rows
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(json.dumps({"episode_id": "e1", "goal": json.dumps({"name": "G"})}) + "\n\n")
    monkeypatch.setattr(truth, "files", lambda area, split=truth.SPLIT: {"episodes": episodes})
    assert truth.read_episodes("X") == [{"episode_id": "e1", "goal": {"name": "G"}}]
    episodes.write_text("not json\n")
    with pytest.raises(ValueError):
        truth.read_episodes("X")


def test_one_episode_by_its_id():
    assert truth.episode("area_C-L2-dev-0029") is truth.episodes("C")["area_C-L2-dev-0029"]
    with pytest.raises(ValueError, match="episode area_C-L2-dev-9999 is not in the dev list of area C"):
        truth.episode("area_C-L2-dev-9999")
    with pytest.raises(ValueError, match="expected area_"):
        truth.episode("C-0029")


def test_gstar_and_its_route_polyline_follow_the_walkways():
    graph = truth.gstar("C")
    row = truth.episodes("C")["area_C-L2-dev-0010"]
    g = truth.gstar_route_polyline(row, graph)
    end = {n["id"]: (n["x"], n["y"]) for n in graph["nodes"]}[row["reference_route"]["gt_nodes"][-1]]
    assert close(float(g.pts[0][0]), row["start"]["x"]) and math.dist(g.pts[-1], end) < 0.01
    assert g.length >= row["reference_route"]["gt_length_m"]


# ----- a level's warp, nodes and labels -------------------------------------------------------------------------------
def test_the_warp_is_the_scorers_loader_on_this_repositorys_eval_warp():
    from mapnav_eval.score import load_eval_warp
    x, y = truth.warp("C", "L2").frac_to_world(0.525656, 0.73772)
    assert abs(x - 472.186) < 0.01 and abs(y + 576.705) < 0.01
    direct = load_eval_warp(str(REPO / "data/truth/area_C/L2/warp.json"))
    assert type(truth.warp("C", "L2")).__name__ == type(direct).__name__
    assert np.array_equal(truth.load_warp(REPO / "data/truth/area_C/L1/warp.json").frac_to_world(0.3, 0.6),
                          load_eval_warp(str(REPO / "data/truth/area_C/L1/warp.json")).frac_to_world(0.3, 0.6))


def test_nodes_are_placed_as_the_scorer_places_them():
    from mapnav_eval.score import nodes_world_from_eval_warp
    parse = truth.parse("C", "L1")
    placed = truth.node_world("C", "L1")
    assert list(placed) == [n["id"] for n in parse["nodes"]]
    assert placed == {k: tuple(v) for k, v in nodes_world_from_eval_warp(parse, truth.warp("C", "L1")).items()}
    wrapped = {"schema_version": "hm3-map-1", "topology": parse}
    assert truth.node_positions(wrapped, truth.warp("C", "L1")) == placed


def test_label_footprints_and_the_place_of_a_node():
    fps = truth.label_footprints("C", "L1")
    assert "tall sculptures" in fps and all(not g.is_empty for g in fps.values())
    topo = {"places": [{"name": "Nowhere", "nodes": ["n1"]}, {"name": "Tall  SCULPTURES", "nodes": ["n1", "n2"]}]}
    name, geom = truth.node_footprint("C", "L1", topo, "n1")
    assert name == "Tall  SCULPTURES" and geom.equals(fps["tall sculptures"])           # the first labelled place
    assert truth.node_footprint("C", "L1", {"schema_version": "hm3-map-1", "topology": topo}, "n2")[0] == name
    assert truth.node_footprint("C", "L1", topo, "n3") is None


# ----- names, places, nodes -------------------------------------------------------------------------------------------
def test_names_places_and_the_nearest_node():
    assert truth.norm_name("  Tall\tSCULPTURES ") == "tall sculptures" and truth.norm_name(12) == "12"
    body = {"places": [{"name": "Cafe", "nodes": ["a"]}, {"name": "Pub", "nodes": ["b"]},
                       {"name": "pub ", "nodes": []}]}
    assert truth.goal_place(body, " CAFE")["nodes"] == ["a"]
    with pytest.raises(ValueError, match="not a place"):
        truth.goal_place(body, "Bank")
    with pytest.raises(ValueError, match="more than one"):
        truth.goal_place(body, "Pub")
    assert truth.topology_body({"schema_version": "hm3-map-1", "topology": body}) is body
    assert truth.topology_body(body) is body
    table = {"nodes": {"a": {"x": 0, "y": 0}, "b": {"x": 10, "y": 0}, "c": {"x": 0, "y": 10}}}
    assert truth.nearest_node(table, 6, 0.5) == ("b", math.hypot(4, 0.5))
    assert truth.nearest_node(table, 5, 5)[0] == "a"                                   # a tie: the first listed


def test_the_place_of_a_group_goal_is_every_place_of_its_name():
    """A goal of several members (a group: area mlC's four sculptures, which its L0 parse names as four places
    "Sculptures") is the place of every place of its name together, their nodes in order; a goal of one member named
    by two places, or a goal no place is named like, is refused."""
    body = {"places": [{"name": "Sculptures", "nodes": ["s1"]}, {"name": "Cafe", "nodes": ["c"]},
                       {"name": " sculptures", "nodes": ["s2", "s1"]}]}
    assert truth.goal_place(body, "SCULPTURES", 4) == {"name": "Sculptures", "nodes": ["s1", "s2"]}
    assert truth.goal_place(body, "Cafe", 4) is body["places"][1]
    with pytest.raises(ValueError, match="more than one"):
        truth.goal_place(body, "Sculptures")
    with pytest.raises(ValueError, match="not a place"):
        truth.goal_place(body, "Pub", 4)
    assert truth.goal_members({"members": [{"id": "g#0"}, {"id": "g#1"}]}) == 2
    assert truth.goal_members({"name": "Cafe"}) == truth.goal_members({"members": []}) == 1


def test_the_goal_lookup_reads_a_name_past_its_typography():
    """The goal lookup (``goal_place``, and so the inputs builder's goal rule) compares names by ``goal_name_key``
    (O100): Unicode NFKC, case folded, every punctuation or symbol character a space, whitespace collapsed; a
    diacritic is a letter and stays. A reading that writes a punctuation mark where the goal's name has a space finds
    the goal; two places of one name under the key are still refused for a goal of one member and are its group's
    otherwise; ``norm_name`` (the other comparisons) keeps its rule."""
    key = truth.goal_name_key
    assert key("  North-East\tGate ") == key("north east gate") == key("NORTH_EAST.GATE") == "north east gate"
    assert key("North\u2013East Gate") == key("North\u2019East  Gate") == "north east gate"   # a dash, a quote
    assert key("\uff23\uff41\uff46\u00e9") == "caf\u00e9" != key("Cafe")      # full-width folded, the accent kept
    assert key("Cafe\u0301") == "caf\u00e9"                                    # NFKC composes it
    assert key("Stra\u00dfe") == key("STRASSE") == "strasse"                       # case folded
    assert key("Tom's Bar") == "tom s bar" and key("A & B") == "a b" and key("+ Lab +") == "lab"
    assert key(12) == "12" and key("") == ""
    body = {"places": [{"name": "North-East Gate", "nodes": ["a"]}, {"name": "Caf\u00e9", "nodes": ["b"]}]}
    assert truth.goal_place(body, "North East Gate")["nodes"] == ["a"]
    assert truth.goal_place(body, "CAF\u00c9")["nodes"] == ["b"]
    with pytest.raises(ValueError, match="not a place"):
        truth.goal_place(body, "Cafe")                     # a letter that differs is another name
    twice = {"places": [{"name": "Gate A", "nodes": ["a"]}, {"name": "Gate-A", "nodes": ["b", "a"]}]}
    with pytest.raises(ValueError, match="more than one"):
        truth.goal_place(twice, "gate a")
    assert truth.goal_place(twice, "Gate A", 2) == {"name": "Gate A", "nodes": ["a", "b"]}
    from mapnav_runner import inputs
    assert inputs.goal_place_problems(body, [{"name": "North_East Gate"}]) == []
    assert len(inputs.goal_place_problems(body, [{"name": "South Gate"}])) == 1
    assert truth.norm_name("North-East  Gate") == "north-east gate"


def test_footprints_distance_and_nearest_point():
    goal = {"members": [{"footprint": [[(0, 0), (10, 0), (10, 10), (0, 10)], [(4, 4), (6, 4), (6, 6), (4, 6)]]},
                        {"footprint": None}]}
    (poly,) = truth.goal_footprints(goal)
    assert len(poly.interiors) == 1 and close(poly.area, 96.0)                         # the second ring is a hole
    assert len(truth.goal_footprints({"footprint": [[(0, 0), (1, 0), (1, 1)]]})) == 1      # a goal without members
    assert truth.distance_to([], (0, 0)) is None
    assert close(truth.distance_to([poly, Polygon([(20, 0), (21, 0), (21, 1)])], (13, 5)), 3.0)
    assert close(truth.distance_to([poly], (5, 5)), 1.0)                                # inside the hole
    assert truth.nearest_point(poly, (2, 2)) == (2.0, 2.0) and truth.nearest_point(poly, (13, 5)) == (10.0, 5.0)


# ----- angles ---------------------------------------------------------------------------------------------------------
def test_angles():
    assert close(truth.wrap_deg(190), -170) and close(truth.wrap_deg(-190), 170)
    assert close(truth.wrap_deg(180), 180) and close(truth.wrap_deg(-180), 180) and close(truth.wrap_deg(720), 0)
    from mapnav_eval.sim.api import wrap_deg                          # the harness's: exact inside the range
    assert truth.wrap_deg(0.1) == wrap_deg(0.1) == 0.1 and truth.wrap_deg(-359.9) == wrap_deg(-359.9)
    assert close(truth.heading_deg(1, 0), 0) and close(truth.heading_deg(0, 1), 90)
    assert close(truth.heading_deg(-1, 0), 180)
    assert close(truth.bearing_ccw((0, 0), 0.0, (0, 5)), 90.0)                       # north of facing east: left
    assert close(truth.bearing_ccw((0, 0), 90.0, (5, 0)), -90.0)                     # facing north, east is right
    assert close(truth.bearing_ccw((1, 1), 180.0, (1, -4)), 90.0)                    # facing west, south is left


# ----- routes ---------------------------------------------------------------------------------------------------------
def test_projection_and_arc_length():
    assert close(L_LEFT.length, 20)
    d, s, foot = L_LEFT.project((5, 2))
    assert close(d, 2) and close(s, 5) and close(foot[0], 5) and close(foot[1], 0)
    d, s, _ = L_LEFT.project((12, 5))
    assert close(d, 2) and close(s, 15)
    d, s, _ = L_LEFT.project((-3, 4))          # before the start: clipped to s = 0
    assert close(d, 5) and close(s, 0)
    d, s, _ = L_LEFT.project((10, 14))         # past the end
    assert close(d, 4) and close(s, 20)
    assert L_LEFT.project((5, 5))[1] == 5.0    # equally near both legs: the earliest segment
    p = L_LEFT.point_at(15)
    assert close(p[0], 10) and close(p[1], 5)
    assert close(L_LEFT.point_at(-5)[0], 0) and close(L_LEFT.point_at(99)[1], 10)
    dup = truth.Polyline([(0, 0), (0, 0), (3, 4), (3, 4)])   # repeated points are dropped
    assert close(dup.length, 5) and len(dup.pts) == 2
    one = truth.Polyline([(2, 3), (2, 3)])
    assert one.length == 0.0 and list(one.point_at(4)) == [2, 3] and close(one.project((5, 7))[0], 5)
    assert truth.polyline_length([(0, 0), (3, 4), (3, 10)]) == 11.0
    assert truth.polyline_length([(1, 1)]) == 0.0 and truth.polyline_length([]) == 0.0


def test_projection_near_a_hint_keeps_to_its_stretch():
    fold = truth.Polyline([(0, 0), (20, 0), (20, 2), (0, 2)])       # goes east, then back west 2 m away
    assert close(fold.project((5, 1.2))[1], 37.0)                     # globally nearest: the way back
    assert close(fold.project_near((5, 1.2), 4.0, 8.0)[1], 5.0)       # near the hint: the way out
    straight = truth.Polyline([[0.0, 0.0], [100.0, 0.0]])
    assert close(straight.project_near((60.0, 1.0), 58.0, 8.0)[1], 60.0)
    assert close(straight.project_near((60.0, 1.0), 500.0, 8.0)[1], 60.0)  # no segment in the window: the full one


def test_turns_and_headings_ccw_positive():
    assert close(L_LEFT.turn_at(10, 8), 90) and close(L_RIGHT.turn_at(10, 8), -90)
    gentle = truth.Polyline([(0, 0), (10, 0), (10 + 10 * math.cos(math.radians(20)), 10 * math.sin(math.radians(20)))])
    assert close(gentle.turn_at(10, 8), 20)
    assert L_LEFT.turn_at(0, 8) is None and L_LEFT.turn_at(20, 8) is None       # no route before / after it
    assert close(L_LEFT.turn_at(2, 8), 0) and close(L_LEFT.turn_at(18, 8), 0)  # windows clipped to one leg
    assert close(L_LEFT.turn_at(5, 8), math.degrees(math.atan2(3, 5)))           # after-window chord (5,0)->(10,3)
    assert close(L_LEFT.chord_heading(0, 8), 0) and close(L_LEFT.chord_heading(12, 20), 90)
    assert L_LEFT.chord_heading(3, 3.2) is None                                   # shorter than 0.5 m
    assert close(L_LEFT.heading_at(10, 8), 45) and close(L_RIGHT.heading_at(10, 8), -45)


# ----- the true pose at a time ----------------------------------------------------------------------------------------
def test_the_true_pose_at_a_time_is_the_scorers():
    from mapnav_eval.score import pose_at as scorer_pose_at
    rows = [{"t": 2.0, "x": 2, "y": 4}, {"t": 0.0, "x": 0, "y": 0, "yaw_deg": 90}, {"t": 1.0, "x": 1, "y": 0}]
    traj = truth.trajectory_array(rows)
    assert traj.tolist() == [[0.0, 0.0, 0.0, 90.0], [1.0, 1.0, 0.0, 0.0], [2.0, 2.0, 4.0, 0.0]]   # sorted by time
    assert truth.pose_at(traj, 1.4) == (1.4, pytest.approx(1.6))                  # between samples: interpolated
    assert truth.pose_at(traj, -3) == (0.0, 0.0) and truth.pose_at(traj, 9) == (2.0, 4.0)   # clamped to the ends
    for t in (0.0, 0.25, 1.0, 1.75):
        assert truth.pose_at(traj, t) == tuple(float(v) for v in scorer_pose_at(traj, t))
    assert truth.pose_at(traj, None) is None and truth.pose_at(truth.trajectory_array([]), 1.0) is None
