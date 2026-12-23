"""A labelled oracle row on the evaluation side (``mapnav_runner.oracle_rows``): the route its ``map`` channel gives,
the scorer's goal distance its ``pose`` carries, the rows' settings and channels as mapnav_eval's run config takes
them, and the given start a row scores with (no model, no simulator)."""
import json
import math

import pytest

from mapnav_runner import gate, oracle_rows, scoring, truth

EPISODE = "area_C-L2-dev-0029"


def row():
    return next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)


def test_the_route_is_the_reference_route_then_the_goals_front_node():
    r = row()
    points = oracle_rows.route_points(r)
    assert points[:-1] == [[float(x), float(y)] for x, y in r["reference_route"]["polyline"]]
    assert points[-1] == [float(c) for c in r["goal"]["oracle_goal"]["front_world"]]


def test_the_route_payload_is_on_the_map_with_its_lengths_in_metres():
    """Each point placed by the level's evaluation-side warp as the oracle source places the pose (fractions of the
    map image), its distance along the world route, the radius of the episode's headline zone (its area's success
    zones: area C, outdoors, 3 m)."""
    from mapnav_eval.score import EvalChannel, load_eval_warp, success_zones
    r = row()
    files = truth.level_files("C", "L2")
    warp = load_eval_warp(files["warp"])
    payload = oracle_rows.route_payload(r, warp)
    points = oracle_rows.route_points(r)
    assert payload["success_radius_m"] == success_zones(r["area"])["headline_m"] == 3.0
    assert payload["source"] == oracle_rows.ROUTE_SOURCE
    assert len(payload["waypoints"]) == len(points) and payload["waypoints"][0]["along_m"] == 0.0
    total = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    assert payload["waypoints"][-1]["along_m"] == pytest.approx(total, abs=1e-3)
    start_map = r["settings"]["K"]["start_pose_map"]            # the polyline starts at the start: the K pose's place
    assert payload["waypoints"][0]["fx"] == pytest.approx(start_map["fx"], abs=2e-3)
    assert payload["waypoints"][0]["fy"] == pytest.approx(start_map["fy"], abs=2e-3)
    assert json.loads(json.dumps(payload)) == payload


def test_the_goal_distance_is_the_scorers():
    from mapnav_eval.score import d_goal, goal_members
    r = row()
    distance = oracle_rows.goal_distance(r)
    members = goal_members({"goal": r["goal"]})
    for x, y in oracle_rows.route_points(r):
        assert distance(x, y) == d_goal(members, (x, y))
    end = oracle_rows.route_points(r)[-2]                       # the polyline ends on the success region's edge
    assert distance(*end) <= r["goal"]["success_radius_m"] + 0.05
    assert distance(r["start"]["x"], r["start"]["y"]) > 10.0


@pytest.mark.parametrize("setting, channels, words", [
    ("oracle-route", ("pose", "map"), None),
    ("K", ("pose",), "not a labelled oracle row's setting"),
    ("oracle-route", ("telepathy",), "its channels are some of"),
    ("oracle-route", (), "its channels are some of"),
])
def test_a_rows_setting_and_channels_are_the_run_configs(setting, channels, words):
    if words is None:
        oracle_rows.check_contract(setting, channels)
        return
    with pytest.raises(ValueError, match=words):
        oracle_rows.check_contract(setting, channels)


def test_an_oracle_rows_start_is_given():
    g = gate.oracle_gate("oracle-route", ("pose", "map"))
    assert g["pass"] is True and g["setting"] == "oracle-route" and g["oracle_channels"] == ["pose", "map"]
    scored = scoring.scoring_gate(g, "oracle-route")
    assert scored["pass"] is True and scored["given"] is True and scored["setting"] == "oracle-route"
    assert scoring.scoring_gate(gate.k_gate(), "K")["given"] is True
    assert scoring.episode_status(gate=g) == "COMPLETED"


def test_a_rows_pose_and_places_are_told_in_its_levels_drawing(monkeypatch):
    """W1b (clean round, replacing O102's split): every labelled row's pose and the places it is told on the map (the
    route, the goal, setting K's start) are told where the level's drawing draws them (the warp's own numbers on a
    plain drawing), so that all of them share one frame; O102's split, a row also told one of ``MAP_PLACED`` told its
    pose through the warp, stays as the switch ``MAP_PLACED_IN_WARP``; a level without a drawn graph (area C's) has no
    drawing."""
    for channels in (("pose",), ("pose", "map"), ("pose", "goal"), ("start_pose", "pose"), ("map",)):
        assert oracle_rows.pose_frame(channels) == "drawing"
    monkeypatch.setattr(oracle_rows, "MAP_PLACED_IN_WARP", True)
    assert oracle_rows.pose_frame(("pose",)) == "drawing"
    for channels in (("pose", "map"), ("pose", "goal"), ("start_pose", "pose"), ("map",)):
        assert oracle_rows.pose_frame(channels) == "warp"
    gstar = truth.files("C")["gt_directory"] / "gt_graph.json"
    assert oracle_rows.level_drawing(truth.level_files("C", "L2"), gstar) is None
    assert oracle_rows.level_drawing({"warp": "w", "drawn_graph": "d"}, None) is None


def test_a_level_without_a_parse_is_refused_to_an_oracle_row_naming_the_parse_to_make(tmp_path):
    files = truth.level_files("C", "L2")
    assert oracle_rows.parse_problem(files, "C", "L2") is None
    problem = oracle_rows.parse_problem({**files, "parse": tmp_path / "none.json"}, "C", "L2")
    assert problem.startswith(oracle_rows.ORACLE_LEVEL_UNPARSED) and f"--map {files['map']}" in problem
    assert oracle_rows.parse_problem({**files, "parse": None}, "C", "L2").startswith(oracle_rows.ORACLE_LEVEL_UNPARSED)


class _Server:
    """An in-process simulator as the oracle source reads it (its logged true pose and its time)."""
    def __init__(self, x, y, yaw):
        self.at = {"x": float(x), "y": float(y), "yaw_deg": float(yaw)}

    def _oracle_true_pose(self):
        return dict(self.at)

    def sim_time(self):
        return 0.0


def _off_chain_level(tmp_path):
    """Area C's L2 given a drawn graph of its own: G* edge e000 drawn as one line 300 px off its chain's image (not
    faithful: the drawing is not plain), its two ends drawn nodes."""
    from mapnav_eval.score import load_eval_warp
    files = dict(truth.level_files("C", "L2"))
    gstar = json.loads((truth.files("C")["gt_directory"] / "gt_graph.json").read_text())
    edge = next(e for e in gstar["edges"] if e["id"] == "e000")
    nodes = {n["id"]: n for n in gstar["nodes"]}
    warp = load_eval_warp(files["warp"])
    size = [float(v) for v in warp.map_size_px]
    fracs = warp.world_to_frac([[nodes[k]["x"], nodes[k]["y"]] for k in (edge["u"], edge["v"])])
    ends = [[float(f[0]) * size[0], float(f[1]) * size[1]] for f in fracs]
    line = [[u + 300.0, v] for u, v in ends]
    drawn = {"level": "L2", "nodes": [{"id": "du", "gstar_node": edge["u"], "uv": line[0]},
                                      {"id": "dv", "gstar_node": edge["v"], "uv": line[1]}],
             "edges": [{"id": "x1", "u": "du", "v": "dv", "gstar_edges": ["e000"], "polyline_px": line}]}
    files["drawn_graph"] = tmp_path / "drawn_graph.json"
    files["drawn_graph"].write_text(json.dumps(drawn))
    return files, edge


def _plain_level(tmp_path):
    """Area C's L2 given a drawn graph that draws every G* way where its warp does (a plain drawing)."""
    from mapnav_eval.score import load_eval_warp
    files = dict(truth.level_files("C", "L2"))
    gstar = json.loads((truth.files("C")["gt_directory"] / "gt_graph.json").read_text())
    warp = load_eval_warp(files["warp"])
    size = [float(v) for v in warp.map_size_px]

    def image(points):
        return [[float(f[0]) * size[0], float(f[1]) * size[1]] for f in warp.world_to_frac(points)]
    drawn = {"level": "L2",
             "nodes": [{"id": f"d{n['id']}", "gstar_node": n["id"], "uv": image([[n["x"], n["y"]]])[0]}
                       for n in gstar["nodes"]],
             "edges": [{"id": f"d{e['id']}", "u": f"d{e['u']}", "v": f"d{e['v']}", "gstar_edges": [e["id"]],
                        "polyline_px": image(e["polyline"])} for e in gstar["edges"]]}
    files["drawn_graph"] = tmp_path / "plain_drawn_graph.json"
    files["drawn_graph"].write_text(json.dumps(drawn))
    return files


def test_every_teller_tells_the_one_told_pose_for_the_same_world_pose(tmp_path):
    """W1b (W6's F5): whatever tells a place on the map tells the one told pose (``LevelDrawing.pose``) of the same
    world pose, on a drawing that is not plain and on a plain one: the oracle's pose at a step (``oracle-pose``; the
    ask_where tool reads the same channel), setting K's start, which its words and its arrow show
    (``gate.k_start_pose_map``, rounded as a pinned pose is), and the start-route row's start (``told_route``: its
    route runs from the drawn node nearest that start, and is checked again from it)."""
    from mapnav_eval.score import EvalChannel
    from mapnav_runner import told_route
    gstar = truth.files("C")["gt_directory"] / "gt_graph.json"
    off, edge = _off_chain_level(tmp_path)
    sketch = oracle_rows.level_drawing(off, gstar, r0_m=3.0)
    plain = oracle_rows.level_drawing(_plain_level(tmp_path), gstar, r0_m=3.0)
    assert not sketch.plain and plain.plain
    (x0, y0), (x1, y1) = edge["polyline"][1], edge["polyline"][2]
    r = row()
    s = r["start"]
    poses = [(x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0), 30.0), (x0 + 0.5 * (x1 - x0) + 4.0, y0, -100.0),
             (float(s["x"]), float(s["y"]), float(s["yaw_deg"]))]
    for drawing in (sketch, plain):
        for x, y, yaw in poses:
            told = drawing.pose(x, y, yaw)
            source = EvalChannel(_Server(x, y, yaw)).oracle_source(warp=off["warp"], drawing=drawing)
            oracle = source.pose_map()
            k_row = {"settings": {"K": {"oracle_channels": ["start_pose"],
                                        "start_pose_map": dict(r["settings"]["K"]["start_pose_map"]),
                                        "start_pose_world": {"x": x, "y": y, "yaw_deg": yaw}}}}
            k = gate.k_start_pose_map(k_row, {"x": x, "y": y, "yaw_deg": yaw}, drawing)
            for got in (oracle, k):
                assert abs(got["fx"] - told["fx"]) <= 5e-7 and abs(got["fy"] - told["fy"]) <= 5e-7, (x, y)
                assert abs((got["heading_map_deg"] - told["heading_map_deg"] + 180.0) % 360.0 - 180.0) <= 5e-4
    files = _told_level(tmp_path)                       # the start-route row's route, from the told start
    drawn = json.loads(files["drawn_graph"].read_text())
    from PIL import Image
    with Image.open(files["map"]) as image:
        width, height = image.size
    b = next(n["uv"] for n in drawn["nodes"] if n["id"] == "db")
    told_start = {"fx": b[0] / width + 0.001, "fy": b[1] / height, "heading_map_deg": 10.0}
    route = told_route.told_route_of(_told_row(), files, told_start)
    assert route["drawn_route"][0] == "db"
    assert told_route.level_files_problem(route, _told_row(), files, told_start) is None
    assert "not from the drawn node nearest" in told_route.level_files_problem(route, _told_row(), files)


@pytest.mark.parametrize("channels", [("pose",), ("pose", "map")])
def test_the_relay_tells_the_pose_in_the_levels_drawing_and_logs_how_it_was_told(tmp_path, channels):
    """The whole relay, as a method reads it: an oracle-pose row (pose alone) and an oracle-route row (pose and map)
    on a level whose drawing is not plain are told the pose where the drawing draws it (W1b), the read's log saying how
    and the value read not, the nearest node with the parse placed in the same frame; the route row's route is placed
    through the same drawing. report.json's record names the frame and the drawing."""
    from mapnav_eval.run_config import RunConfig
    from mapnav_eval.score import success_zones
    from mapnav_eval.sim.client import OracleClient
    files, edge = _off_chain_level(tmp_path)
    gstar = truth.files("C")["gt_directory"] / "gt_graph.json"
    (x0, y0), (x1, y1) = edge["polyline"][1], edge["polyline"][2]
    x, y = x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0)            # on the chain, in its long segment
    yaw = math.degrees(math.atan2(y1 - y0, x1 - x0)) + 20.0
    setting = "oracle-pose" if channels == ("pose",) else "oracle-route"
    rc = RunConfig(method="mip_nav", purpose="diagnostic", setting=setting, oracle_channels=channels)
    sock = str(tmp_path / "oracle.sock")
    with oracle_rows.relay(_Server(x, y, yaw), rc, row(), files, tmp_path, sock, gstar=gstar) as record:
        client = OracleClient(sock)
        told = client.read("pose")
        route = client.read("map") if "map" in channels else None
        client.close()
    logged = [json.loads(line) for line in (tmp_path / oracle_rows.READS_FILE).read_text().splitlines()]
    assert "carried" not in told and len(logged) == len(channels)
    drawing = oracle_rows.level_drawing(files, gstar, r0_m=success_zones(row()["area"])["headline_m"])
    want = drawing.pose(x, y, yaw)
    carried = want.pop("carried")
    assert carried["by"] == "sheet" and carried["on"] == "line:x1"
    assert logged[0]["value"].pop("carried") == carried
    assert record["source_info"]["pose_frame"] == "drawing"
    assert record["source_info"]["drawing"] == drawing.summary() and not drawing.plain
    assert {k: told[k] for k in want} == want and {k: logged[0]["value"][k] for k in want} == want
    assert told["nearest_node"] and told["goal_distance_m"] > 0 and told["goal_arrived"] is False
    assert "goal_side" in told
    if route is not None:
        assert route["waypoints"] == oracle_rows.route_payload(row(), drawing)["waypoints"]


def test_with_o102s_split_a_route_row_is_told_the_warps_pose(tmp_path, monkeypatch):
    """The switch ``MAP_PLACED_IN_WARP`` (O102's rule): an oracle-route row is told the warp's pose and route, as an
    oracle source without a drawing tells them."""
    from mapnav_eval.run_config import RunConfig
    from mapnav_eval.score import EvalChannel, load_eval_warp
    from mapnav_eval.sim.client import OracleClient
    monkeypatch.setattr(oracle_rows, "MAP_PLACED_IN_WARP", True)
    files, edge = _off_chain_level(tmp_path)
    gstar = truth.files("C")["gt_directory"] / "gt_graph.json"
    (x0, y0), (x1, y1) = edge["polyline"][1], edge["polyline"][2]
    x, y, yaw = x0 + 0.5 * (x1 - x0), y0 + 0.5 * (y1 - y0), 10.0
    rc = RunConfig(method="mip_nav", purpose="diagnostic", setting="oracle-route", oracle_channels=("pose", "map"))
    sock = str(tmp_path / "oracle.sock")
    with oracle_rows.relay(_Server(x, y, yaw), rc, row(), files, tmp_path, sock, gstar=gstar) as record:
        client = OracleClient(sock)
        told, route = client.read("pose"), client.read("map")
        client.close()
    before = EvalChannel(_Server(x, y, yaw)).oracle_source(warp=files["warp"]).pose_map()
    assert {k: told[k] for k in ("fx", "fy", "heading_map_deg")} == {k: before[k] for k in ("fx", "fy",
                                                                                          "heading_map_deg")}
    assert record["source_info"]["pose_frame"] == "warp" and "drawing" not in record["source_info"]
    assert route["waypoints"] == oracle_rows.route_payload(row(), load_eval_warp(files["warp"]))["waypoints"]


def _told_row():
    """The episode's row with a goal target G* node (``goal.target_nodes``): area C's rows predate that key and carry
    the goal's front nodes instead, so the first of them is named the target; the told level's goal node holds it."""
    r = row()
    r["goal"] = dict(r["goal"], target_nodes=[r["goal"].get("target_nodes", r["goal"]["front_nodes"])[0]])
    return r


def _told_level(tmp_path):
    """Area C's L2 given a drawn graph of its own: three drawn nodes in a row, the first at the episode's setting-K
    start, the last holding the goal's first target (``_told_row``), so the level has a told route (``told_route_of``)."""
    from PIL import Image
    files = dict(truth.level_files("C", "L2"))
    r = _told_row()
    with Image.open(files["map"]) as image:
        width, height = image.size
    k = r["settings"]["K"]["start_pose_map"]
    a = [k["fx"] * width, k["fy"] * height]
    c = [a[0] + (0.2 if a[0] < 0.5 * width else -0.2) * width, a[1]]
    b = [(a[0] + c[0]) / 2.0, a[1] + (0.1 if a[1] < 0.5 * height else -0.1) * height]
    drawn = {"nodes": [{"id": "da", "gstar_node": "near-start", "uv": a}, {"id": "db", "gstar_node": "between", "uv": b},
                       {"id": "dc", "gstar_node": r["goal"]["target_nodes"][0], "uv": c}],
             "edges": [{"id": "x1", "u": "da", "v": "db", "polyline_px": [a, b]},
                       {"id": "x2", "u": "db", "v": "dc", "polyline_px": [b, c]}]}
    files["drawn_graph"] = tmp_path / "drawn_graph.json"
    files["drawn_graph"].write_text(json.dumps(drawn))
    return files


def test_the_relay_refuses_a_told_route_its_level_does_not_draw(tmp_path):
    """Checked again as the run starts (the owner's check before batch A): a told route the level's files do not draw
    (here the level joins its start and goal nodes directly, so the route told through db is not its own) is refused
    before anything is served."""
    from mapnav_eval.run_config import RunConfig
    from mapnav_runner import told_route
    files = _told_level(tmp_path)
    route = told_route.told_route_of(_told_row(), files)
    drawn = json.loads(files["drawn_graph"].read_text())
    a, c = drawn["nodes"][0]["uv"], drawn["nodes"][2]["uv"]
    drawn["edges"] = [e for e in drawn["edges"] if e["id"] != "x2"] + [
        {"id": "x3", "u": "da", "v": "dc", "polyline_px": [a, c]}]
    files["drawn_graph"].write_text(json.dumps(drawn))
    rc = RunConfig(method="mip_nav", purpose="diagnostic", setting="oracle-start-route",
                   oracle_channels=("start_pose", "route"))
    sock = tmp_path / "oracle.sock"
    with pytest.raises(told_route.ToldRouteError, match="TOLD-ROUTE-OFF-LEVEL"):
        with oracle_rows.relay(_Server(1.0, 2.0, 0.0), rc, _told_row(), files, tmp_path, str(sock),
                               told={"route": route}):
            pass
    assert not sock.exists() and not (tmp_path / oracle_rows.READS_FILE).exists()


def test_the_start_and_route_row_is_told_setting_k_s_start_and_its_route_and_the_record_keeps_both(tmp_path):
    """oracle-start-route (O105): the relay tells the start pose the episode pinned (setting K's, as K's arrow
    draws it), not the live pose's reading of it, and the route text the episode worked out and the owner approved; the
    pose channel is not open; report.json's record keeps both, and each read is counted."""
    from mapnav_eval.run_config import RunConfig
    from mapnav_eval.sim.client import OracleClient
    from mapnav_runner import told_route
    files = _told_level(tmp_path)
    k = {"fx": 0.3125, "fy": 0.625, "heading_map_deg": 45.0}
    route = told_route.told_route_of(_told_row(), files)
    text = route["text"]
    rc = RunConfig(method="mip_nav", purpose="diagnostic", setting="oracle-start-route",
                   oracle_channels=("start_pose", "route"))
    sock = str(tmp_path / "oracle.sock")
    with oracle_rows.relay(_Server(1.0, 2.0, 0.0), rc, _told_row(), files, tmp_path, sock,
                           told={"start_pose_map": k, "route": route}) as record:
        client = OracleClient(sock)
        start, told = client.read("start_pose"), client.read("route")
        with pytest.raises(Exception):
            client.read("pose")
        client.close()
    assert {key: start[key] for key in k} == k and told == text
    assert record["channels"] == ["start_pose", "route"] and record["source_info"]["pose_frame"] == "warp"   # no G*
    assert record["told"] == oracle_rows.told_record({"start_pose_map": k, "route": route})
    assert record["told"]["route"]["points"] == 3 and record["told"]["start_pose_map"] == k
    assert record["reads"] == {"start_pose": 1, "route": 1}


def _toy_walled_row(front_world):
    """A toy indoor episode row with a vertical wall at x in [5.00, 5.15] west of a goal box [5.3, 5.8] x [4.5, 5.5]
    (headline_m = 1.0 m) and a reference route ending on the own side at (6.2, 5.0) (d = 0.4 m)."""
    import numpy as np
    from mapnav_eval.score import walls as score_walls
    cell = 0.05
    ni, nj = 60, 60
    cells = np.zeros((nj, ni), dtype=bool)
    cells[:, 20:23] = True     # x in [5.00, 5.15]
    region = {"rule": score_walls.RULE, "radius_m": 1.0, "own_m": score_walls.OWN_M,
              "grid": {"x0": 4.0, "y0": 3.5, "cell_m": cell}, "box": [0, 0, ni, nj],
              "cells": score_walls.encode(cells), "source_sha256": "0" * 64}
    fp = [[5.3, 4.5], [5.8, 4.5], [5.8, 5.5], [5.3, 5.5], [5.3, 4.5]]
    return {
        "episode_id": "toy-L0-0001",
        "reference_route": {"polyline": [[8.0, 5.0], [6.2, 5.0]]},
        "goal": {"destination_id": "toy-1", "success_radius_m": 1.0,
                 "members": [{"id": "m1", "footprint": [fp], "front_nodes_world": {"n1": list(front_world)}}],
                 "oracle_goal": {"member": "m1", "front_node": "n1", "front_world": list(front_world)},
                 "walls": region},
    }


def test_route_points_appends_front_world_only_when_scorer_arrival_accepts_it():
    """route_points appends front_world only when mapnav_eval.score.goal_arrival accepts it: own side inside r is
    appended; far side behind a wall (even within r) and points outside r (e.g. 1.005 m) are omitted."""
    own_row = _toy_walled_row([6.0, 5.0])       # d = 0.2 m, own side -> appended
    assert oracle_rows.route_points(own_row) == [[8.0, 5.0], [6.2, 5.0], [6.0, 5.0]]
    far_row = _toy_walled_row([4.6, 5.0])       # d = 0.7 m <= 1.0 m, far side -> NOT appended
    assert oracle_rows.route_points(far_row) == [[8.0, 5.0], [6.2, 5.0]]
    out_row = _toy_walled_row([6.805, 5.0])     # d = 1.005 m > 1.0 m -> NOT appended
    assert oracle_rows.route_points(out_row) == [[8.0, 5.0], [6.2, 5.0]]


def test_route_points_for_a_room_goal_uses_the_walked_room_zone_with_no_walls():
    """A room goal is measured by walking on its RoomZone with no walls rule: front_world is appended iff the walked
    distance is within headline_m, omitted when beyond headline_m or unreachable (inf), and refused without a zone."""
    from mapnav_eval.score import RoomZoneError

    class StubZone:
        def __init__(self, d):
            self.d = d

        def distance(self, x, y, z=None):
            return self.d

    r = _toy_walled_row([4.6, 5.0])     # note: behind the wall on footprint walls, but room goals ignore goal.walls!
    r["goal"].update({"goal_kind": "place", "outline": r["goal"]["members"][0]["footprint"], "floor_level_m": 0.0})
    with pytest.raises(RoomZoneError):
        oracle_rows.route_points(r)
    assert oracle_rows.route_points(r, zone=StubZone(0.5)) == [[8.0, 5.0], [6.2, 5.0], [4.6, 5.0]]
    assert oracle_rows.route_points(r, zone=StubZone(1.2)) == [[8.0, 5.0], [6.2, 5.0]]
    assert oracle_rows.route_points(r, zone=StubZone(float("inf"))) == [[8.0, 5.0], [6.2, 5.0]]


def test_store_study_rows_route_points_appends_front_iff_scorer_accepts_it():
    """Store check on the six study areas' L0 test rows (runs when MAPNAV_TOLD_STORE or MAPNAV_SEALED_STORE names
    the sealed_areas store; skipped offline): route_points appends front_world on exactly the rows where
    mapnav_eval.score.goal_arrival accepts it. No count is held: a count is one draw of the rows' (the draft rows of
    18 December 2026: 53 appended, 7 left out)."""
    import os
    from pathlib import Path
    from mapnav_eval.score import goal_arrival as scorer_arrival
    store = os.environ.get("MAPNAV_TOLD_STORE") or os.environ.get("MAPNAV_SEALED_STORE")
    if not store:
        pytest.skip("set MAPNAV_TOLD_STORE or MAPNAV_SEALED_STORE to check the 60 study rows")
    study_areas = ("mlBUDAPEST1", "mlI13", "mlT1", "mlD", "mlI24", "mlI36")
    rows = []
    for area in study_areas:
        ep_file = Path(store) / f"area_{area}" / "truth" / "episodes" / "test" / "episodes.jsonl"
        if not ep_file.is_file():
            pytest.skip(f"missing {ep_file}")
        rows.extend(r for line in ep_file.read_text().splitlines() if line.strip()
                    if (r := json.loads(line))["map_level"] == "L0")
    assert rows
    appended, omitted = [], []
    for r in rows:
        poly = [[float(x), float(y)] for x, y in r["reference_route"]["polyline"]]
        front = [float(c) for c in r["goal"]["oracle_goal"]["front_world"]]
        _, _, ok = scorer_arrival(r)(front[0], front[1])
        pts = oracle_rows.route_points(r)
        if math.dist(poly[-1], front) > 1e-6 and ok:
            assert pts == poly + [front], r["episode_id"]
            appended.append(r["episode_id"])
        else:
            assert pts == poly, r["episode_id"]
            omitted.append(r["episode_id"])
    assert len(appended) + len(omitted) == len(rows)
