"""The told route of the labelled row oracle-start-route (``mapnav_runner.told_route``, O105): the map's own route
on the drawn graph, every point told in order, a point the reading has a node at by that node, any other by its place on
the map; refused unless its text is the one the owner approved (O27), or if it holds anything its level's map does not
draw (``level_problem``); and the relay's start pose, setting K's pinned one."""
import hashlib
import json

import pytest
from PIL import Image

from mapnav_runner import told_route as tr

SIZE = (1000, 500)          # tau = 2% of the long edge = 20 px


def drawn_graph():
    """a - b - d - e and b - c - e, the second way longer (c - e is bent): the shortest route is a, b, d, e."""
    nodes = {"a": (100, 100), "b": (300, 100), "c": (300, 300), "d": (500, 100), "e": (500, 300)}
    edges = [("ab", "a", "b", [(100, 100), (300, 100)]), ("bd", "b", "d", [(300, 100), (500, 100)]),
             ("bc", "b", "c", [(300, 100), (300, 300)]), ("de", "d", "e", [(500, 100), (500, 300)]),
             ("ce", "c", "e", [(300, 300), (400, 350), (500, 300)])]
    return {"nodes": [{"id": n, "uv": list(uv), "gstar_node": "g" + n} for n, uv in nodes.items()],
            "edges": [{"id": i, "u": u, "v": v, "polyline_px": [list(p) for p in line]} for i, u, v, line in edges]}


def reading():
    """r1 at a (labelled), r2 near b (no label), none at d, r4 near e (labelled), r5 far from every drawn node."""
    w, h = SIZE
    nodes = [("r1", 100, 100, "Start corner"), ("r2", 305, 95, None), ("r4", 495, 305, "Goal hall"),
             ("r5", 800, 450, "Far shed")]
    return {"nodes": [{"id": i, "fx": x / w, "fy": y / h, **({"label": lab} if lab else {})} for i, x, y, lab in nodes],
            "edges": []}


def row(goal=("ge",), start=(0.09, 0.21)):
    return {"episode_id": "area_toy-L0-test-0001", "goal": {"target_nodes": list(goal)},
            "settings": {"K": {"start_pose_map": {"fx": start[0], "fy": start[1], "heading_map_deg": 90.0}}}}


def test_the_told_route_is_the_map_s_own_route_every_point_told_in_order():
    """The drawn node nearest the start, the shortest route by the drawn lines' lengths to the goal's drawn node; a
    point with a reading node within tau is told as that node (its label when it has one), any other as its place on
    the map in setting K's percent words (whole percents without '.0'); none is left out."""
    route = tr.told_route(row(), drawn_graph(), reading(), SIZE)
    assert route["drawn_route"] == ["a", "b", "d", "e"]
    assert route["text"] == "r1 (Start corner); r2; a point 50% across and 20% down the map; r4 (Goal hall)"
    assert (route["named"], route["by_position"]) == (3, 1)
    assert route["sha256"] == hashlib.sha256(route["text"].encode("utf-8")).hexdigest()
    assert [p["id"] for p in route["points"]] == ["r1", "r2", None, "r4"]
    assert route["rule"] == tr.RULE


def test_the_match_is_one_to_one_within_tau_and_a_goal_holds_its_branch_set():
    """Two drawn nodes never share one reading node, nor a node beyond tau match; a drawn node holds its G* node and
    its branch set's, so a goal's target in a branch set is found."""
    drawn = drawn_graph()
    match = tr.node_match(drawn, reading(), SIZE)
    assert match == {"a": "r1", "b": "r2", "e": "r4"}
    drawn["nodes"][3]["branch_set"] = ["gx"]                      # d also holds gx
    assert tr.goal_drawn_nodes(drawn, ["gx"]) == ["d"]
    assert tr.told_route(row(goal=("gx",)), drawn, reading(), SIZE)["drawn_route"] == ["a", "b", "d"]


def test_a_route_that_cannot_be_told_is_refused():
    with pytest.raises(tr.ToldRouteError, match="no start pose"):
        tr.told_route({"episode_id": "x", "goal": {"target_nodes": ["ge"]}, "settings": {}}, drawn_graph(),
                      reading(), SIZE)
    with pytest.raises(tr.ToldRouteError, match="holds no drawn node"):
        tr.told_route(row(goal=("nowhere",)), drawn_graph(), reading(), SIZE)
    cut = drawn_graph()
    cut["edges"] = [e for e in cut["edges"] if e["id"] not in ("bd", "bc")]
    with pytest.raises(tr.ToldRouteError, match="no route"):
        tr.told_route(row(), cut, reading(), SIZE)


def test_the_told_route_reads_the_level_s_files(tmp_path):
    """From the level's files (``truth.level_files``): its drawn graph, its parse and its map's size."""
    files = {"drawn_graph": tmp_path / "drawn_graph.json", "parse": tmp_path / "topology.json",
             "map": tmp_path / "map.png"}
    files["drawn_graph"].write_text(json.dumps(drawn_graph()))
    files["parse"].write_text(json.dumps(reading()))
    Image.new("RGB", SIZE, "white").save(files["map"])
    assert tr.told_route_of(row(), files) == tr.told_route(row(), drawn_graph(), reading(), SIZE)
    with pytest.raises(tr.ToldRouteError, match="no drawn graph or no parse"):
        tr.told_route_of(row(), {**files, "drawn_graph": None})


def test_a_told_route_holds_nothing_its_level_does_not_draw():
    """The owner's check before batch A (``level_problem``): a route told on a level is that level's own: its points
    are nodes of the level's drawn graph at their places on its map, joined by its edges, from the node nearest K's
    start to a goal node by the level's shortest route, named by the level's reading. A route worked out on another
    level or on the world graph is refused, whichever of these it breaks."""
    route = tr.told_route(row(), drawn_graph(), reading(), SIZE)
    assert tr.level_problem(route, row(), drawn_graph(), reading(), SIZE) is None

    def refused(drawn=None, read=None, r=None, told=None):
        return tr.level_problem(told or route, r or row(), drawn or drawn_graph(), read or reading(), SIZE)

    no_d = drawn_graph()                                    # a level that does not draw d
    no_d["nodes"] = [n for n in no_d["nodes"] if n["id"] != "d"]
    no_d["edges"] = [e for e in no_d["edges"] if "d" not in (e["u"], e["v"])]
    assert "d, which is not a node of this level's drawn graph" in refused(drawn=no_d)
    moved = drawn_graph()                                   # d drawn elsewhere on this level's map
    moved["nodes"][3]["uv"] = [520, 100]
    moved["edges"] = [{**e, "polyline_px": [[520, 100] if p == [500, 100] else p for p in e["polyline_px"]]}
                      for e in moved["edges"]]
    assert "not at its place on this level's map" in refused(drawn=moved)
    unjoined = drawn_graph()                                # b and d not joined on this level
    unjoined["edges"] = [e for e in unjoined["edges"] if e["id"] != "bd"]
    assert "joins b and d, which no edge of this level's drawn graph joins" in refused(drawn=unjoined)
    shortcut = drawn_graph()                                # this level draws a shorter way: a straight to e
    shortcut["edges"].append({"id": "ae", "u": "a", "v": "e", "polyline_px": [[100, 100], [500, 300]]})
    assert "longer than its shortest route" in refused(drawn=shortcut)
    assert "a drawn node holding a goal target" in refused(r=row(goal=("gd",)))       # another goal
    assert "a drawn node holding a goal target" in refused(r=row(start=(0.49, 0.61)))  # another start
    no_r4 = reading()
    no_r4["nodes"] = [n for n in no_r4["nodes"] if n["id"] != "r4"]
    assert "r4, which is not a node of this level's reading" in refused(read=no_r4)
    far = reading()
    far["nodes"][2]["fx"] = 0.6
    assert "farther than 20 px" in refused(read=far)
    relabelled = reading()
    relabelled["nodes"][2]["label"] = "Other hall"
    assert "with the label 'Goal hall', not this level's reading's 'Other hall'" in refused(read=relabelled)
    assert "is not its points' words" in refused(told={**route, "text": route["text"] + "; r5 (Far shed)"})
    assert "its points are not its drawn route's nodes" in refused(told={**route, "drawn_route": ["a", "b", "e"]})
    assert all(p.startswith(tr.OFF_LEVEL) for p in (refused(drawn=no_d), refused(read=far)))


def test_a_reading_not_read_from_the_level_s_map_is_refused(tmp_path):
    """The level's files name the parse's record (a map parse cache entry, or a prior's): the reading is the one the
    record names and the record's map is the level's map, else the route is refused."""
    import hashlib as h
    files = {"drawn_graph": tmp_path / "drawn_graph.json", "parse": tmp_path / "topology.json",
             "map": tmp_path / "map.png", "parse_record": tmp_path / "entry.json"}
    files["drawn_graph"].write_text(json.dumps(drawn_graph()))
    files["parse"].write_text(json.dumps(reading()))
    Image.new("RGB", SIZE, "white").save(files["map"])
    topo, png = (h.sha256(files[k].read_bytes()).hexdigest() for k in ("parse", "map"))
    route = tr.told_route(row(), drawn_graph(), reading(), SIZE)
    for record in ({"topology_sha256": topo, "key": {"map_image_sha256": png}},        # a cache entry
                   {"topology_sha256": topo, "map_image_sha256": png}):                  # a prior's record
        files["parse_record"].write_text(json.dumps(record))
        assert tr.level_files_problem(route, row(), files) is None
        assert tr.told_route_of(row(), files) == route
    files["parse_record"].write_text(json.dumps({"topology_sha256": "0" * 64, "map_image_sha256": png}))
    assert "is not the one its record" in tr.level_files_problem(route, row(), files)
    with pytest.raises(tr.ToldRouteError, match="TOLD-ROUTE-OFF-LEVEL"):
        tr.told_route_of(row(), files)
    files["parse_record"].write_text(json.dumps({"topology_sha256": topo, "key": {"map_image_sha256": "0" * 64}}))
    assert "was not read from this level's map" in tr.level_files_problem(route, row(), files)


def test_only_a_text_the_owner_approved_is_told(tmp_path):
    """The pins hold each approved text's sha256 by episode (O27): an episode without one, or with another text, is
    refused, each naming why."""
    route = tr.told_route(row(), drawn_graph(), reading(), SIZE)
    pins = tmp_path / "told_routes.json"
    assert "TOLD-ROUTE-UNAPPROVED" in tr.approved_problem(row()["episode_id"], route, pins)       # no file yet
    pins.write_text(json.dumps({"texts": {row()["episode_id"]: route["sha256"]}}))
    assert tr.approved_problem(row()["episode_id"], route, pins) is None
    assert "TOLD-ROUTE-UNAPPROVED" in tr.approved_problem("area_toy-L0-test-0002", route, pins)
    pins.write_text(json.dumps({"texts": {row()["episode_id"]: "0" * 64}}))
    assert "TOLD-ROUTE-CHANGED" in tr.approved_problem(row()["episode_id"], route, pins)


def test_the_relay_tells_setting_k_s_pinned_start_and_the_approved_route():
    """A row told its start is told setting K's pinned pose at t = 0, never the live pose's second reading of it, and
    the route channel tells the text the episode worked out; the record keeps both."""
    from mapnav_eval.sim.oracle import OracleChannel, OracleError, SimOracleSource
    from mapnav_runner.oracle_rows import told_record

    class Sim:
        t = 0.0

        def sim_time(self):
            return self.t

        def _oracle_true_pose(self):
            return {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}

    sim, k = Sim(), {"fx": 0.25, "fy": 0.75, "heading_map_deg": 370.0}
    route = tr.told_route(row(), drawn_graph(), reading(), SIZE)
    source = SimOracleSource(sim, lambda x, y, yaw: {"fx": 0.9, "fy": 0.9, "heading_map_deg": 5.0},
                             route_text=route["text"], start_pose_map=k)
    channel = OracleChannel(("start_pose", "route"), source)
    assert channel.start_pose() == {"fx": 0.25, "fy": 0.75, "heading_map_deg": 10.0}
    assert channel.route() == route["text"]
    sim.t = 1.0
    with pytest.raises(OracleError, match="t = 0 only"):
        channel.start_pose()
    live = SimOracleSource(Sim(), lambda x, y, yaw: {"fx": 0.9, "fy": 0.9, "heading_map_deg": 5.0})
    assert live.start_pose_map() == {"fx": 0.9, "fy": 0.9, "heading_map_deg": 5.0}      # none given: the live pose
    kept = told_record({"start_pose_map": k, "route": route})
    assert kept["start_pose_map"] == k and kept["route"]["sha256"] == route["sha256"]
    assert (kept["route"]["points"], kept["route"]["named"], kept["route"]["by_position"]) == (4, 3, 1)


def test_a_place_is_worded_in_setting_k_s_own_percent_words():
    """The runner takes no word helper of the agent core (MAINTAINING.md §2), so it keeps its own copy of setting K's
    percent (``percent_words``); this holds it equal to K's (``start_pose_words``) on every fraction a map point can
    have and past the edges: one decimal, no trailing zero, never "-0"."""
    from mapnav_agent.prompt_text import start_pose_words
    for i in range(-50, 1051):
        for f in (i / 1000.0, i / 1000.0 + 0.00049, i / 1000.0 + 0.00051):
            assert tr.percent_words(f) == start_pose_words({"fx": f, "fy": 0.0, "heading_map_deg": 0.0})["fx"], f
    assert [tr.percent_words(f) for f in (0.2704, 0.5, -0.0001, 1.0)] == ["27", "50", "0", "100"]
