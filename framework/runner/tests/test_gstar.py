"""G* from a walkable field (P26 part A, fw-26; ``mapnav_runner.gstar``): one rule for every floor, tested on synthetic
cell masks through the production graph (a corridor is one edge, a T junction three, a room a spine, a room round an
island a loop), on the pruning rule itself, and on box-world floors through the real field
(``mapnav_eval.stage_truth``): the footprint, the floor's dominant level, the components (closed door leaves split a
floor; a one-way step does not join), every node on the walkable space, the start check's and the blind bar's own
readers on the derived G*, and the same bytes every time. No pxr, no stage."""
import json
import math

import numpy as np
import pytest

import bim_floor_fixture as FF
from mapnav_runner import gstar as G

CELL = 0.05
SLACK = 0.32


@pytest.fixture
def no_waypoints(monkeypatch):
    """The skeleton's structure alone: no edge is long enough to be cut at waypoints."""
    monkeypatch.setattr(G, "WAYPOINT_SPACING_M", 1e9)


def structure(mask):
    """(the node kinds, the edge count) of a mask's production graph."""
    nodes, edges, _ = G.graph_of_mask(mask, 0.0, 0.0, CELL, SLACK)
    return sorted(d["kind"] for d in nodes.values()), len(edges)


def corridor(length_cells=380, width_cells=20):
    m = np.zeros((width_cells + 40, length_cells + 20), bool)
    m[20:20 + width_cells, 10:10 + length_cells] = True
    return m


# ----- the shapes the spec names ------------------------------------------------------------------------------------
def test_a_corridor_is_one_edge(no_waypoints):
    assert structure(corridor()) == (["dead_end", "dead_end"], 1)


def test_a_t_junction_is_three_edges_at_one_junction(no_waypoints):
    m = np.zeros((300, 400), bool)
    m[20:40, 10:390] = True
    m[20:290, 190:210] = True
    assert structure(m) == (["dead_end", "dead_end", "dead_end", "junction"], 3)


@pytest.mark.parametrize("shape", ["rectangle", "rotated"])
def test_a_room_is_a_spine(shape, no_waypoints):
    m = np.zeros((300, 300), bool)
    if shape == "rectangle":
        m[10:190, 10:290] = True
    else:
        jj, ii = np.mgrid[0:300, 0:300]
        m = (abs((ii - 150) + (jj - 150)) < 120) & (abs((ii - 150) - (jj - 150)) < 60)
    assert structure(m) == (["dead_end", "dead_end"], 1)


def test_a_room_round_an_island_is_a_loop_at_two_waypoints(no_waypoints):
    m = np.zeros((200, 300), bool)
    m[10:190, 10:290] = True
    m[80:120, 120:180] = False                                    # a 2 m x 3 m island: 6 m2, walked round
    assert structure(m) == (["waypoint", "waypoint"], 2)          # a ring cut at two waypoints, no self-loop


def on_mask(mask, nodes, edges):
    """Every node's cell and every polyline point lie on the mask (rule step 7)."""
    def cell(p):
        return int(math.floor(p[1] / CELL)), int(math.floor(p[0] / CELL))
    assert all(mask[d["cell"]] and mask[cell(d["xy"])] for d in nodes.values())
    assert all(mask[cell(p)] for e in edges for p in e["polyline"])
    from scipy.ndimage import distance_transform_edt     # and every segment departs from it by at most one cell
    off = distance_transform_edt(~mask)                    # (the simplification's tolerance, rule step 8)
    for e in edges:
        for a, b in zip(e["polyline"], e["polyline"][1:]):
            for t in np.linspace(0.0, 1.0, 200):
                assert off[cell((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))] <= 1.0 + 1e-9


@pytest.mark.parametrize("post", [(95, 105, 145, 155), (25, 33, 150, 158), (60, 70, 270, 280), (95, 105, 95, 105)])
def test_a_small_post_is_passed_on_one_side_and_every_node_and_point_stays_on_the_floor(post):
    """A post under 1 m2 (in the middle, by a wall, at a corner, on the spine's end) makes no ring round it: its hole
    is filled for the thinning, and the line through it and a node in it are moved back onto the floor."""
    m = np.zeros((200, 300), bool)
    m[10:190, 10:290] = True
    j0, j1, i0, i1 = post
    m[j0:j1, i0:i1] = False
    nodes, edges, _ = G.graph_of_mask(m, 0.0, 0.0, CELL, SLACK)
    assert sum(d["kind"] == "dead_end" for d in nodes.values()) == 2 and not [
        d for d in nodes.values() if d["kind"] == "junction"]
    on_mask(m, nodes, edges)


def test_a_waypoint_cut_off_the_cells_moves_onto_them():
    """A one-cell walkway bent round a 7 m arc: its simplified polyline cuts the bend's chords, so a waypoint at a
    piece's end can fall off the cells; it is moved to the nearest cell, and every node and point stays on them."""
    jj, ii = np.mgrid[0:180, 0:180]
    r = np.hypot(jj, ii)
    m = (r > 140) & (r <= 141)
    nodes, edges, _ = G.graph_of_mask(m, 0.0, 0.0, CELL, SLACK)
    assert sum(d["kind"] == "waypoint" for d in nodes.values()) >= 3
    on_mask(m, nodes, edges)


def _star(spurs):
    """A junction (1.0 m clear) at cell (0, 0) and its branches, row by row: [(cells long, its end's clearance m)],
    each narrowing evenly from the junction's clearance to its end's."""
    clearance = np.zeros((len(spurs), 400))
    clearance[0, 0] = 1.0
    nodes, edges = {0: {"cell": (0, 0), "kind": "junction"}}, []
    for k, (n, end_clear) in enumerate(spurs):
        clearance[k, 1:n + 1] = np.linspace(1.0, end_clear, n)       # narrowing to its end (a waist: below)
        nodes[k + 1] = {"cell": (k, n), "kind": "dead_end"}
        edges.append({"u": 0, "v": k + 1, "cells": [(0, 0)] + [(k, i) for i in range(1, n + 1)]})
    return nodes, edges, clearance


def test_a_dead_end_stub_or_recess_stays_and_a_corner_trace_goes():
    """The pruning rule on its own graph (``prune``): a branch to a dead end goes when it is no longer than sqrt(2) x
    its junction's clearance + one body width (1.734 m here) AND narrows to at most half the junction's clearance; a
    stub that keeps its width (a corridor's end at a door, a recess) stays, and so does a longer branch."""
    for cells, end_clear, gone in ((32, 0.1, True), (36, 0.1, False), (24, 0.1, True), (24, 0.4, True),
                                   (24, 0.6, False)):
        nodes, edges, clearance = _star([(cells, end_clear), (300, 0.0), (300, 0.0)])
        assert (G.prune(nodes, edges, clearance, CELL, SLACK) == 1) == gone, (cells, end_clear)


def test_a_branch_through_a_waist_into_a_space_stays():
    """A short branch ending in under half its junction's clearance, but narrowing to a waist (a door, 0.2 m clear)
    and widening again to its end (0.4 m, a closet): it leads into a space, so it stays; the same branch narrowing
    evenly to 0.4 m is a corner's trace and goes; one widening by under a cell (0.04 m) past its waist goes too."""
    for waist, gone in ((0.2, False), (0.36, True), (None, True)):
        nodes, edges, clearance = _star([(24, 0.4), (300, 0.0), (300, 0.0)])
        if waist is not None:
            clearance[0, 12:20] = waist
        assert (G.prune(nodes, edges, clearance, CELL, SLACK) == 1) == gone, waist


@pytest.mark.parametrize("room_m", [3.0, 5.0, 6.0])
def test_a_closet_off_a_room_keeps_its_walkway(no_waypoints, room_m):
    """A 1.0 m x 1.4 m closet through a 0.5 m door (the body's free space) off the middle of a room 8 m long and
    ``room_m`` wide: the branch narrows to the door and widens into the closet, so it is no corner's trace and G*
    reaches into the closet, whatever the room's width."""
    H, W = int((room_m + 0.5 + 1.4) / CELL) + 20, int(8 / CELL) + 20
    m = np.zeros((H, W), bool)
    r0, r1 = 10, 10 + int(room_m / CELL)
    m[r0:r1, 10:10 + int(8 / CELL)] = True
    cx, wall = 10 + int(4 / CELL), int(0.5 / CELL)
    m[r1:r1 + wall, cx - 5:cx + 5] = True
    m[r1 + wall:r1 + wall + int(1.4 / CELL), cx - 10:cx + 10] = True
    nodes, edges, _ = G.graph_of_mask(m, 0.0, 0.0, CELL, SLACK)
    assert [d for d in nodes.values() if d["cell"][0] >= r1 + wall]


def test_the_last_edge_of_a_component_is_never_pruned():
    """Three corner traces round one junction and nothing else: every branch qualifies, the longest stays."""
    nodes, edges, clearance = _star([(20, 0.1), (22, 0.1), (24, 0.1)])
    G.prune(nodes, edges, clearance, CELL, SLACK)
    assert len(edges) == 1 and edges[0]["v"] == 3 and len(nodes) == 2


def test_waypoints_cut_long_edges_into_equal_pieces_and_keep_the_length():
    pts = [(0.0, 0.0), (5.0, 0.0), (5.0, 3.0)]
    pieces = G.split_polyline(pts, 2.0)
    assert len(pieces) == 4 and all(abs(G.polyline_length(p) - 2.0) < 1e-9 for p in pieces)
    assert pieces[0][0] == pts[0] and pieces[-1][-1] == pts[-1]
    assert all(a[-1] == b[0] for a, b in zip(pieces, pieces[1:]))
    assert G.split_polyline([(0.0, 0.0), (1.5, 0.0)], 2.0) == [[(0.0, 0.0), (1.5, 0.0)]]
    nodes, edges, _ = G.graph_of_mask(corridor(), 0.0, 0.0, CELL, SLACK)
    assert all(e["length_m"] <= G.WAYPOINT_SPACING_M + 1e-9 for e in edges) and len(edges) == 9


def test_douglas_peucker_keeps_the_corner_and_drops_the_staircase():
    stairs = [(i * 0.05, (i // 2) * 0.05) for i in range(20)]
    assert len(G.simplify(stairs, 0.05)) == 2
    corner = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    assert G.simplify(corner, 0.05) == corner


# Rule step 8's end. A floor (0.05 m cells; found among random ones) on which two edges leave their junction's cells
# through one cell: before the step both began with the step from the node to it, one walkway counted twice.
SHARED_EXIT = """
.......................
...##..................
..#####................
.#######...............
.#########.............
.##########............
...##########..........
....##########.........
......##########.......
.......##########......
.........##########....
.......#############...
.....################..
.....#####...########..
.....################..
.......###############.
........##############.
........##############.
........###########....
......###########......
......###########......
......###########......
.......................
"""


def overlaps(edges):
    """The start check's own finder (``start_check.overlapping_segments``) over the edges' segments."""
    from mapnav_eval.score import overlapping_segments
    segs = [[*a, *b] for e in edges for a, b in zip(e["polyline"], e["polyline"][1:]) if math.dist(a, b) > 0]
    return overlapping_segments(np.asarray(segs, float))


def test_two_edges_leaving_a_junction_through_one_cell_share_their_walkway_as_one_edge(monkeypatch):
    """Controls first: without step 8's end (``part_shared_starts`` doing nothing) the floor's two edges leave their
    junction along one ray and share one diagonal cell's step (0.071 m). With it no two walkways overlap, the shared
    stretch is an edge of its own to a second junction where they part, every node and point stays on the floor, and
    the walkways are as long as before less the stretch that was counted twice."""
    m = np.array([[c == "#" for c in row] for row in SHARED_EXIT.split()], bool)
    monkeypatch.setattr(G, "part_shared_starts", lambda *a, **k: 0)
    nodes0, edges0, _ = G.graph_of_mask(m, 0.0, 0.0, CELL, SLACK)
    twice = overlaps(edges0)
    assert len(twice) == 1 and twice[0][2] == pytest.approx(CELL * math.sqrt(2))
    monkeypatch.undo()
    nodes, edges, _ = G.graph_of_mask(m, 0.0, 0.0, CELL, SLACK)
    assert overlaps(edges) == []
    assert [d["kind"] for d in nodes0.values()].count("junction") == 1
    assert [d["kind"] for d in nodes.values()].count("junction") == 2 and len(edges) == len(edges0) + 1
    on_mask(m, nodes, edges)
    assert math.fsum(e["length_m"] for e in edges) == pytest.approx(
        math.fsum(e["length_m"] for e in edges0) - twice[0][2])


def test_a_curved_walkway_s_polyline_stays_within_one_cell_of_its_medial_line(no_waypoints):
    """The simplification's tolerance (one cell): every cell of the medial line of a curved corridor (a quarter ring)
    lies within one cell of the edge's polyline."""
    jj, ii = np.mgrid[0:300, 0:300]
    r = np.hypot(jj, ii)
    m = (r > 200) & (r < 230)
    nodes, edges, _ = G.graph_of_mask(m, 0.0, 0.0, CELL, SLACK)
    assert len(edges) == 1
    from shapely.geometry import LineString, Point
    line = LineString(edges[0]["polyline"])
    sk = G.thin(m)
    far = max(line.distance(Point((i + 0.5) * CELL, (j + 0.5) * CELL)) for j, i in zip(*np.nonzero(sk)))
    assert far <= 1.0 * CELL + 1e-9 and len(edges[0]["polyline"]) > 6     # the rule's one cell, not the constant


# ----- through the real field ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def floor():
    wf = FF.field()
    return wf, G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))


def test_the_floor_s_g_star_is_in_mapladder_s_form_and_every_node_stands_on_the_floor(floor):
    wf, g = floor
    assert set(g) >= {"world_frame", "nodes", "edges", "destinations", "node_levels"} and g["world_frame"] == "isaac"
    pos = {n["id"]: (n["x"], n["y"]) for n in g["nodes"]}
    assert len(pos) == len(g["nodes"]) and all(n["kind"] in G.NODE_KINDS for n in g["nodes"])
    for e in g["edges"]:
        assert e["kind"] == "walkway" and e["u"] != e["v"]
        assert math.dist(e["polyline"][0], pos[e["u"]]) < 1e-3 and math.dist(e["polyline"][-1], pos[e["v"]]) < 1e-3
        assert abs(G.polyline_length(e["polyline"]) - e["length_m"]) < 1e-3
    for n in g["nodes"]:                                          # every node stands where the body can stand
        assert set(n) & {"z", "floor", "level", "storey", "story"} == set()
        node = wf.node_at(n["x"], n["y"], g["node_levels"][n["id"]], snap_m=0.0)
        assert node is not None and abs(wf.xyz(node)[2] - g["node_levels"][n["id"]]) < 1e-3
    from mapnav_runner import episode_draw          # the episode draw's own G* checks pass
    _, _, data = FF.floor()
    episode_draw.Walks(data)


def test_the_pruning_s_slack_is_the_reference_body_s_width(monkeypatch):
    """``derive`` prunes with one body width (2 x the body's reach) of slack, and records it."""
    wf = FF.field()
    seen, prune = [], G.prune
    monkeypatch.setattr(G, "prune", lambda n, e, c, cell, slack: seen.append(slack) or prune(n, e, c, cell, slack))
    g = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
    assert seen and set(seen) == {2.0 * wf.body.reach_m} and g["provenance"]["slack_m"] == round(2.0 * wf.body.reach_m, 4)


def test_the_start_check_and_the_blind_bar_read_the_derived_g_star(floor):
    """The planar readers take G* as derived (no node names a height: ``FLOOR_KEYS``): ``walkway_segments``, the
    ground_share judge and the blind bar."""
    import mapnav_eval.score as S  # the package's names (test_scorer_imports), never its modules
    _, g = floor
    segs = S.walkway_segments(g)
    assert len(segs) >= len(g["edges"])
    total = sum(e["length_m"] for e in g["edges"])
    centre = (g["nodes"][0]["x"], g["nodes"][0]["y"])
    r = S.share_radius(segs, centre)
    assert S.walkway_length_within(segs, centre, r) == pytest.approx(S.GROUND_SHARE_SHARE * total, rel=1e-3)
    v = S.ground_share_verdict(centre, centre, segs)
    assert v["pass"] and v["share"] == S.GROUND_SHARE_SHARE
    cands = S.blind_bar_candidates(g)
    bar = S.blind_bar([centre, (g["nodes"][-1]["x"], g["nodes"][-1]["y"])], [r, r], cands)
    assert bar["episodes"] == 2 and 0 < bar["pass_rate"] <= 1 and bar["candidates"] == len(cands)
    with pytest.raises(S.GraphFloorsError, match="names"):
        S.walkway_segments({**g, "nodes": [{**g["nodes"][0], "z": 0.0}, *g["nodes"][1:]]})


def test_the_footprint_leaves_out_the_ground_outside_the_building():
    """Without the footprint the 2 m ring of ground outside the outer walls is a component of its own; with it, G*
    holds the building alone (its rooms and corridor, one component)."""
    wf = FF.field()
    outside = G.derive(wf, 0.0, 1.2)
    inside = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
    assert G.summary(outside)["components"] == 2 and G.summary(inside)["components"] == 1
    assert all(FF.X0 < n["x"] < FF.X1 and FF.Y0 < n["y"] < FF.Y1 for n in inside["nodes"])


def test_closed_door_leaves_split_the_floor_into_its_rooms():
    wf = FF.field(door_leaves=True)
    g = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
    assert G.summary(g)["components"] == 7                        # six rooms and the corridor


def _boxes_field(extra):
    from mapnav_eval.stage_truth import walkable_field
    from mapnav_eval.stage_truth.geometry import from_boxes
    from mapnav_runner.bim_episodes import reference_carrier
    return walkable_field(from_boxes(FF.walls() + list(extra), (-2, 32, -2, 22), ground_z=0.0, band=(-1.0, 3.0)),
                          reference_carrier())


def test_the_floor_is_its_dominant_level_one_step_either_way():
    """A platform 0.8 m high under the south rooms and the corridor holds most of the building: the floor is the level
    window one step down and one step up wide (0.695 m) that holds the most nodes, here from a 0.5 m dais (0.3 m under
    the platform) up: the dais and the platform are the floor, the ground 0.8 m under it is not."""
    platform = (0.0, 30.0, 0.0, 10.8, 0.45, 0.8)                 # slabs no body fits under or inside (boxes are hollow)
    dais = (2.0, 6.0, 12.0, 15.0, 0.2, 0.5)
    wf = _boxes_field([platform, dais])
    fp = FF.footprint(wf.grid)
    bottom, top = G.floor_window(wf, wf.standable & fp[None], 0.0, 1.2)
    assert bottom == pytest.approx(0.5, abs=1e-4) and top == pytest.approx(bottom + 0.345 + 0.35, abs=1e-6)
    lv = wf.level[G.floor_nodes(wf, 0.0, 1.2, fp)]
    assert lv.min() == pytest.approx(0.5, abs=1e-4) and lv.max() == pytest.approx(0.8, abs=1e-4)
    with pytest.raises(G.GstarError, match="cut plane"):
        G.floor_nodes(wf, 0.0, -1.0, fp)
    with pytest.raises(G.GstarError, match="no standable node"):
        G.derive(wf, 10.0, 11.2, fp)


def test_a_shelf_over_the_floor_reached_by_a_step_is_flagged_stacked():
    """A thin shelf 0.6 m up over part of a room (0.55 m clear under it), reached from the floor by a 0.3 m step: the
    shelf and the floor under it are in the window and one component, so its cells hold two nodes (``stacked``)."""
    step = (2.0, 3.0, 2.0, 6.0, 0.0, 0.3)
    shelf = (3.0, 6.0, 2.0, 6.0, 0.55, 0.6)
    wf = _boxes_field([step, shelf])
    g = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
    stacked = [c for c in g["components"] if c.get("stacked")]
    assert len(stacked) == 1 and stacked[0]["stacked_cells"] > 0
    assert G.summary(g)["stacked_components"] == 1
    under = [n for n in g["nodes"] if 3.2 < n["x"] < 5.8 and 2.2 < n["y"] < 5.8]
    assert under and all(abs(g["node_levels"][n["id"]]) < 0.01 for n in under)   # a node's height: its cell's lowest


def _solid(x0, x1, y0, y1, top):
    """A solid block from the ground to ``top`` as slabs 0.3 m thick (the box world's boxes are hollow, and no body
    fits inside a slab that thin)."""
    zs = list(np.arange(0.0, top, 0.3)) + [top]
    return [(x0, x1, y0, y1, float(a), float(b)) for a, b in zip(zs, zs[1:]) if b - a > 1e-9]


def test_a_split_level_reached_by_a_three_riser_stair_is_the_floor_s():
    """A level 1.0 m up over the south-west room's south part (9.8 m x 3.9 m), reached by three 0.25 m risers: more
    than a step over the floor's window (0 .. 0.695 m), but the body reaches it by its own moves inside the band, so
    the level and its stair are the floor's, in the floor's one component."""
    extra = _solid(0.1, 9.9, 0.1, 4.0, 1.0)
    for k, z in enumerate((0.75, 0.5, 0.25)):
        extra += _solid(4.0, 5.2, 4.0 + 0.4 * k, 4.4 + 0.4 * k, z)
    wf = _boxes_field(extra)
    fp = FF.footprint(wf.grid)
    floor = G.floor_nodes(wf, 0.0, 1.2, fp)
    with np.errstate(invalid="ignore"):
        up = floor & (np.abs(wf.level - 1.0) < 0.01)
        treads = [(floor & (np.abs(wf.level - z) < 0.01)).any() for z in (0.75, 0.5, 0.25)]
    assert up.sum() * CELL * CELL > 20.0 and all(treads)
    g = G.derive(wf, 0.0, 1.2, fp)
    assert G.summary(g)["components"] == 1
    assert [n for n in g["nodes"] if g["node_levels"][n["id"]] > 0.9]          # G* reaches the split level


def test_a_level_just_over_the_cut_plane_reached_by_its_stair_is_the_floor_s():
    """The band reaches one step (0.35 m) over the plan's cut plane (1.2 m): a level the plan draws whose floor sits
    1.4 m up, reached by its stair, is the floor's; the same level 1.6 m up, by the same stair, is over the band's top,
    and not."""
    def floor_at(z):
        extra = _solid(0.1, 9.9, 0.1, 4.0, z)
        n = int(np.ceil(z / 0.32))                                  # risers of at most 0.32 m
        for k in range(n - 1):
            extra += _solid(4.0, 5.2, 4.0 + 0.4 * k, 4.4 + 0.4 * k, z * (n - 1 - k) / n)
        wf = _boxes_field(extra)
        floor = G.floor_nodes(wf, 0.0, 1.2, FF.footprint(wf.grid))
        with np.errstate(invalid="ignore"):
            return (floor & (np.abs(wf.level - z) < 0.01)).sum() * CELL * CELL
    assert floor_at(1.4) > 20.0
    assert floor_at(1.6) == 0.0


def test_a_flight_to_the_next_storey_is_not_the_floor_s():
    """A straight flight, 3 m wide with 0.8 m treads, of 0.2 m risers from the floor up to 2.0 m (the next storey's),
    its top out of the band (over a step over the cut plane, 1.2 + 0.35 m): its treads are no level (each rises 0.2 m
    from the last) and it joins none, so its treads over the floor's window are not the floor's (those
    within it, a step or two up, are the window's as any step is)."""
    extra = []
    for k in range(10):
        extra += _solid(22.0, 25.0, 11.5 + 0.8 * k, 12.3 + 0.8 * k, 0.2 * (k + 1))     # over the window: 7 m2
    wf = _boxes_field(extra)
    fp = FF.footprint(wf.grid)
    with np.errstate(invalid="ignore"):
        assert (wf.standable & fp[None] & (np.abs(wf.level - 1.4) < 0.01)).any()   # a tread inside the band
    floor = G.floor_nodes(wf, 0.0, 1.2, fp)
    assert np.nanmax(np.where(floor, wf.level, np.nan)) <= 0.695 + 1e-6
    g = G.derive(wf, 0.0, 1.2, fp)
    assert not [n for n in g["nodes"] if g["node_levels"][n["id"]] > 0.7]


def _dog_leg(landing_m, width_m):
    """A dog-leg stair in the north-east room: a lower flight north at x 22 .. 23.2 from y 12, six risers up to a
    half-landing ``landing_m`` high (x 22 .. 22 + ``width_m``, y 13.5 .. 15.5), and an upper flight south from it, 0.25 m
    risers up to 3.0 m (the next storey's, over the band)."""
    extra, n = [], 6
    for k in range(n - 1):
        extra += _solid(22.0, 23.2, 12.0 + 0.3 * k, 12.3 + 0.3 * k, landing_m * (k + 1) / n)
    extra += _solid(22.0, 22.0 + width_m, 13.5, 15.5, landing_m)
    z, k = landing_m, 0
    while z + 0.25 < 3.0:
        z += 0.25
        extra += _solid(22.0 + width_m - 1.2, 22.0 + width_m, 13.2 - 0.3 * k, 13.5 - 0.3 * k, z)
        k += 1
    return extra


def _room_masks(grid, rects):
    ii, jj = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny))
    cx, cy = grid.centre(ii, jj)
    return [(cx > x0) & (cx < x1) & (cy > y0) & (cy < y1) for x0, x1, y0, y1 in rects]


@pytest.mark.parametrize("width_m", [2.6, 1.8])
def test_a_half_landing_on_a_flight_to_the_next_storey_is_not_the_floor_s(width_m):
    """A dog-leg flight to the next storey with a half-landing 1.5 m up of 5.2 m2 (a level) or 3.6 m2 (part of the
    run): the landing joins a run that leaves the band, so it is vertical circulation, not the floor's, though it lies
    in a room the plan draws (whose own level is the floor's); no G* node stands on the stair."""
    wf = _boxes_field(_dog_leg(1.5, width_m))
    fp = FF.footprint(wf.grid)
    with np.errstate(invalid="ignore"):
        assert (wf.standable & fp[None] & (np.abs(wf.level - 1.5) < 0.01)).sum() * CELL * CELL > 3.0
    rooms = _room_masks(wf.grid, [(20.1, 29.9, 10.9, 19.9)])                  # the north-east room
    for given in ((), rooms):
        floor = G.floor_nodes(wf, 0.0, 1.2, fp, given)
        assert np.nanmax(np.where(floor, wf.level, np.nan)) <= 0.695 + 1e-6
    g = G.derive(wf, 0.0, 1.2, fp, rooms)
    assert not [n for n in g["nodes"] if g["node_levels"][n["id"]] > 0.4]


def test_a_split_level_room_on_a_flight_up_is_kept_as_its_room_s_own_level():
    """A split level 1.0 m up (the south-west room's south part), reached by its stair, with a flight going on up from
    it to the next storey: a level on a run that leaves the band is kept only as a room's own level, so it is the
    floor's when the plan draws a room there, and not when no room holds it."""
    extra = _solid(0.1, 9.9, 0.1, 4.0, 1.0)
    for k, z in enumerate((0.75, 0.5, 0.25)):
        extra += _solid(4.0, 5.2, 4.0 + 0.4 * k, 4.4 + 0.4 * k, z)
    for k in range(7):                                                       # on up from the split level, east
        extra += _solid(6.0 + 0.5 * k, 6.5 + 0.5 * k, 4.0, 5.2, 1.0 + 0.25 * (k + 1))
    wf = _boxes_field(extra)
    fp = FF.footprint(wf.grid)

    def up(rooms):
        floor = G.floor_nodes(wf, 0.0, 1.2, fp, rooms)
        with np.errstate(invalid="ignore"):
            return (floor & (np.abs(wf.level - 1.0) < 0.01)).sum() * CELL * CELL
    assert up(_room_masks(wf.grid, [(0.1, 9.9, 0.1, 4.0)])) > 20.0
    assert up(()) == 0.0


def test_a_table_top_is_never_the_floor():
    """A 4 m x 3 m table top 0.75 m high (the census makes furniture solid): more than a step over the floor, so it is
    no floor node and no G* component (the floor under it, 0.7 m clear, is the floor's)."""
    wf = _boxes_field([(22.0, 26.0, 12.0, 15.0, 0.7, 0.75)])
    fp = FF.footprint(wf.grid)
    assert (wf.standable & (np.abs(wf.level - 0.75) < 0.01)).any()             # the body could stand on it
    g = G.derive(wf, 0.0, 1.2, fp)
    assert G.summary(g)["components"] == 1
    assert not [n for n in g["nodes"] if g["node_levels"][n["id"]] > 0.4]


def test_the_window_s_foot_is_a_step_under_the_storey_s_elevation():
    """The dominant level is sought from one step down (0.345 m) under the storey's elevation: a floor 0.3 m under it
    is found, one 0.4 m under it is not."""
    wf = _boxes_field([])
    fp = FF.footprint(wf.grid)
    assert G.floor_window(wf, wf.standable & fp[None], 0.3, 1.5)[0] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(G.GstarError, match="no standable node"):
        G.floor_window(wf, wf.standable & fp[None], 0.4, 1.6)


def test_of_two_equal_levels_the_floor_is_the_lower():
    """``floor_window``: two levels holding as many nodes each (a mezzanine as large as the floor under it), the
    floor is the lower one."""
    from types import SimpleNamespace
    level = np.full((2, 1, 10), np.nan)
    level[0, 0, :5], level[1, 0, 5:] = 0.0, 1.0
    wf = SimpleNamespace(level=level, body=SimpleNamespace(max_step_down_m=0.345, max_step_up_m=0.35))
    bottom, top = G.floor_window(wf, ~np.isnan(level), 0.0, 1.2)
    assert bottom == 0.0 and top == pytest.approx(0.695)


def test_a_move_the_body_cannot_make_back_joins_nothing():
    """Components join only by moves both ways (``components``): three cells in a row, a move from the second to the
    third with no move back (a step climbed but not come down) leaves the third on its own."""
    from types import SimpleNamespace
    right = np.array([[[0, 0, -1]]], dtype=np.int8)               # cell 0 -> 1, cell 1 -> 2
    left = np.array([[[-1, 0, -1]]], dtype=np.int8)               # cell 1 -> 0 only: no move from 2 back to 1
    wf = SimpleNamespace(moves={(1, 0): right, (-1, 0): left})
    lab = G.components(wf, np.ones((1, 1, 3), bool))
    assert lab[0, 0, 0] == lab[0, 0, 1] != lab[0, 0, 2]


def test_a_knight_move_joins_nothing_by_itself():
    """Components join by the eight neighbour moves only: a knight move (two cells across, one along) is two neighbour
    moves, so two cells it alone links stay apart."""
    from types import SimpleNamespace
    fwd = np.array([[[0, -1, -1], [-1, -1, -1]]], dtype=np.int8)     # cell (0, 0) -> (1, 2) by (2, 1)
    back = np.array([[[-1, -1, -1], [-1, -1, 0]]], dtype=np.int8)    # cell (1, 2) -> (0, 0) by (-2, -1)
    mask = np.zeros((1, 2, 3), bool)
    mask[0, 0, 0] = mask[0, 1, 2] = True
    lab = G.components(SimpleNamespace(moves={(2, 1): fwd, (-2, -1): back}), mask)
    assert lab[0, 0, 0] >= 0 and lab[0, 1, 2] >= 0 and lab[0, 0, 0] != lab[0, 1, 2]


def test_node_ids_run_by_component_then_x_then_y(floor):
    _, g = floor
    for k in {n["component"] for n in g["nodes"]}:
        keys = [(n["x"], n["y"]) for n in g["nodes"] if n["component"] == k]
        assert keys == sorted(keys)
    assert [n["id"] for n in g["nodes"]] == [f"n{i}" for i in range(len(g["nodes"]))]


def test_a_floor_component_under_the_minimum_is_left_out_and_counted():
    """A walled pen of 1.0 m x 3.6 m inside a room: its floor is a component of its own under 4 m2 (with a medial line
    of its own), left out (no G* node inside it) and counted."""
    pen = [(4.0, 5.4, 2.0, 2.2, 0, 2.6), (4.0, 5.4, 5.8, 6.0, 0, 2.6), (4.0, 4.2, 2.0, 6.0, 0, 2.6),
           (5.2, 5.4, 2.0, 6.0, 0, 2.6)]
    wf = _boxes_field(pen)
    g = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
    assert g["provenance"]["components_left_out"] >= 1
    assert not [n for n in g["nodes"] if 4.2 < n["x"] < 5.2 and 2.2 < n["y"] < 5.8]
    plain = G.derive(FF.field(), 0.0, 1.2, FF.footprint(FF.field().grid))
    assert g["provenance"]["components_left_out"] > plain["provenance"]["components_left_out"]


def test_the_same_field_gives_the_same_bytes(floor):
    wf, g = floor
    again = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
    assert json.dumps(again, sort_keys=True) == json.dumps(g, sort_keys=True)
    assert "body" in g["provenance"]["field"] and "geometry" not in g["provenance"]["field"]


# ----- the same bytes on every interpreter: exact float sums ----------------------------------------------------------
def test_the_left_out_area_is_the_exactly_rounded_sum_not_the_left_to_right_one():
    """Python 3.12 made the built-in sum() of floats compensated; 3.11 and older add left to right. Here the two
    round to different third decimals; G*'s left-out area is the exactly rounded sum (math.fsum) on every one."""
    import functools
    import operator
    areas = [0.1, 0.1, 0.1, 0.0005]
    left_to_right = functools.reduce(operator.add, areas, 0.0)
    assert (left_to_right, round(left_to_right, 3)) == (0.30050000000000004, 0.301)      # Python 3.11's sum()
    assert (G.left_out_m2(areas), G._r(G.left_out_m2(areas), 3)) == (0.3005, 0.3)
    assert G.left_out_m2(areas) == math.fsum(areas)


def test_a_derive_gives_the_same_bytes_whatever_the_built_in_sum_of_floats_does(monkeypatch):
    """The same derive under a sum() that adds left to right and under one that is off by a centimetre for any float
    terms (an exaggerated stand-in for another interpreter's rounding) gives the same bytes, and the same summary (the
    manifest's gstar record): no float sum that G* holds goes through the built-in. A component is left out
    (MIN_COMPONENT_M2 raised) so its area is summed."""
    import builtins
    import functools
    import operator
    wf = FF.field(door_leaves=True)
    monkeypatch.setattr(G, "MIN_COMPONENT_M2", 30.0)

    def left_to_right(items, start=0):
        return functools.reduce(operator.add, items, start)

    def off(items, start=0):
        items = list(items)
        total = builtins.sum(items, start)
        return total + 1e-2 if items and all(isinstance(x, float) for x in items) else total

    out = []
    for stand_in in (left_to_right, off):
        monkeypatch.setattr(G, "sum", stand_in, raising=False)        # the module's globals shadow the built-in
        g = G.derive(wf, 0.0, 1.2, FF.footprint(wf.grid))
        out.append(json.dumps([g, G.summary(g)], sort_keys=True))
    assert json.loads(out[0])[0]["provenance"]["components_left_out"] == 1     # control: an area is left out
    assert out[0] == out[1]


def test_the_pruning_s_branch_length_is_the_exact_sum_of_its_steps(monkeypatch):
    """The pruning compares a branch's length (``_cells_length``) with its bound: an exact sum, whatever the built-in
    sum() does (here off by a centimetre)."""
    cells = [(0, 0)] + [(k, k) for k in range(1, 8)] + [(8, 7), (9, 7)]       # seven diagonal steps, two straight
    exact = math.fsum([math.sqrt(2)] * 7 + [1.0, 1.0]) * 0.1
    assert G._cells_length(cells, 0.1) == exact
    import builtins
    monkeypatch.setattr(G, "sum", lambda items, start=0: builtins.sum(items, start) + 1e-2, raising=False)
    assert G._cells_length(cells, 0.1) == exact
