"""A level's drawing on G* and the true pose told where it draws it (``mapnav_eval.score.drawing``; clean round W1b,
2026-12-18, replacing O102's hub point): the drawing read as the offline Plan reading reads it (each line's chain,
faithful lines, tau), a plain drawing (every way of G* drawn once as the warp's image, no merged node) telling the
warp's own numbers, and on a sketch (a merged hub, lines trimmed at its rim, lines drawn off their chains, a wobbly
way, a landmark inside the hub) the acceptance tests of the told pose: P1 the told place on the drawn way, P2 the
heading along it, P3 a full turn on the spot one full turn on the map, one way, P4 no jump and no freeze, P5 the
landmark told at its mark and its mark read back inside it; the level's frame for places (its inverse); the oracle
source telling it, its log saying how. CPU only, synthetic levels."""
import math

import numpy as np
import pytest

from eval_support import AREA_RULE
from mapnav_eval import score
from mapnav_eval.run_config import RunConfig
from mapnav_eval.score.drawing import (POSE_RULE, RULE, SOFTENING, TAU_FRAC, LevelDrawing, _at, convex_hull, foot,
                                       footprints_of, hull_dist, map_bearing, marks_of, pieces_of, seg_dist,
                                       world_to_map_from_drawing)
from mapnav_eval.score.warp import load_eval_warp, nodes_world_from_eval_warp, world_to_map_from_eval_warp
from mapnav_eval.sim.oracle import make_oracle

W, H = 1000, 800
# world (x right, y up, metres) -> map (u right, v down, px): u = 10 x, v = 800 - 10 y (0.1 m a pixel, north up)
SIM_WARP = {"level": "L4", "map_size_px": [W, H], "world_frame": "isaac", "type": "similarity",
            "params": {"s": 0.1, "theta_deg": 0.0, "px0": [0.0, 0.0], "w0": [0.0, 80.0]},
            "inverse_params": {"s_inv": 10.0, "theta_deg": 0.0, "px0": [0.0, 0.0], "w0": [0.0, 80.0]},
            "matrix_px_to_world": [[0.1, 0.0, 0.0], [0.0, -0.1, 80.0], [0.0, 0.0, 1.0]],
            "matrix_world_to_px": [[10.0, 0.0, 0.0], [0.0, -10.0, 800.0], [0.0, 0.0, 1.0]]}
TAU = TAU_FRAC * max(W, H)            # 20 px, 2 m
R0 = 3.0                              # the success radius the sketch's pose is read at (an outdoor area's)
HUB = (400.0, 400.0)                  # the hub's drawn point: the warp's image of the hub's centre (40, 40)
R = 15.0                              # its lines start this far from it (trimmed at its rim)
D = R / math.sqrt(2.0)
NE, SW = (HUB[0] + D, HUB[1] - D), (HUB[0] - D, HUB[1] + D)    # where a line leaves it up-right, down-left
LANDMARK = [[39.4, 39.6], [40.6, 39.6], [40.6, 40.4], [39.4, 40.4]]   # a labelled thing inside the hub (world)
WOBBLE = 25.0                         # the east way drawn wobbling this far (px) either side of its chain's image


def px(x, y):
    return [10.0 * x, 800.0 - 10.0 * y]


def gnode(i, x, y):
    return {"id": i, "x": float(x), "y": float(y)}


def gedge(i, u, v, pts):
    pts = [[float(a), float(b)] for a, b in pts]
    return {"id": i, "u": u, "v": v, "kind": "walkway", "polyline": pts,
            "length_m": float(sum(math.dist(a, b) for a, b in zip(pts, pts[1:])))}


def gstar():
    """G*: a hub of four nodes 2 m round (40, 40) (h1 east, h2 north, h3 west, h4 south, joined round), a way east
    from h1 to e (one edge, 40 m), a way north from h2 to n (two edges, 28 m) and a way west from w to h3 (28 m); a
    way from e on to f, which a sketch does not draw."""
    nodes = [gnode("h1", 42, 40), gnode("h2", 40, 42), gnode("h3", 38, 40), gnode("h4", 40, 38), gnode("e", 82, 40),
             gnode("m", 40, 55), gnode("n", 40, 70), gnode("w", 10, 40), gnode("f", 82, 75)]
    edges = [gedge("g1", "h1", "h2", [(42, 40), (40, 42)]), gedge("g2", "h2", "h3", [(40, 42), (38, 40)]),
             gedge("g3", "h3", "h4", [(38, 40), (40, 38)]), gedge("g4", "h4", "h1", [(40, 38), (42, 40)]),
             gedge("ge", "h1", "e", [(42, 40), (82, 40)]),
             gedge("gn1", "h2", "m", [(40, 42), (40, 55)]), gedge("gn2", "m", "n", [(40, 55), (40, 70)]),
             gedge("gw", "w", "h3", [(10, 40), (38, 40)]), gedge("gf", "e", "f", [(82, 40), (82, 75)])]
    return {"nodes": nodes, "edges": edges}


def drawn_plain(moved_px=0.0):
    """Every way of G* drawn once, each the warp's image of its edge, each drawn node one G* node: a plain drawing.
    ``moved_px``: the east way drawn that far north of its image (its ends kept)."""
    g = gstar()
    nodes = [{"id": f"d{n['id']}", "gstar_node": n["id"], "uv": px(n["x"], n["y"])} for n in g["nodes"]]
    edges = []
    for e in g["edges"]:
        line = [px(x, y) for x, y in e["polyline"]]
        if e["id"] == "ge" and moved_px:
            line = [line[0], [line[0][0] + 100.0, line[0][1] - moved_px], [line[1][0] - 100.0, line[1][1] - moved_px],
                    line[1]]
        edges.append({"id": f"L_{e['id']}", "u": f"d{e['u']}", "v": f"d{e['v']}", "gstar_edges": [e["id"]],
                      "polyline_px": line})
    return {"nodes": nodes, "edges": edges}


def drawn_subgraph():
    """Three ways drawn where the warp draws them, the others not: not every way of G* is drawn (a sketch whose lines
    lie on the warp's images)."""
    nodes = [{"id": "dh1", "gstar_node": "h1", "uv": px(42, 40)}, {"id": "de", "gstar_node": "e", "uv": px(82, 40)},
             {"id": "dw", "gstar_node": "w", "uv": px(10, 40)}, {"id": "dh3", "gstar_node": "h3", "uv": px(38, 40)},
             {"id": "dh2", "gstar_node": "h2", "uv": px(40, 42)}, {"id": "dn", "gstar_node": "n", "uv": px(40, 70)}]
    edges = [{"id": "L_east", "u": "dh1", "v": "de", "gstar_edges": ["ge"], "polyline_px": [px(42, 40), px(82, 40)]},
             {"id": "L_west", "u": "dw", "v": "dh3", "gstar_edges": ["gw"], "polyline_px": [px(10, 40), px(38, 40)]},
             {"id": "L_north", "u": "dh2", "v": "dn", "gstar_edges": ["gn1", "gn2"],
              "polyline_px": [px(40, 42), px(40, 55), px(40, 70)]}]
    return {"nodes": nodes, "edges": edges}


def wobbly(a, b, amplitude, wavelength=200.0, step=2.0):
    """The map line from a to b wobbling ``amplitude`` px either side of the straight line, a sine of ``wavelength``
    px that is 0 at both ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    n = int(L / step)
    waves = max(1, round(L / wavelength))
    t = np.linspace(0.0, 1.0, n + 1)
    normal = np.array([-(b - a)[1], (b - a)[0]]) / L
    return (a + t[:, None] * (b - a) + amplitude * np.sin(2 * math.pi * waves * t)[:, None] * normal).tolist()


def drawn_schematic(swapped=False):
    """The hub (branch set h1 to h4) drawn as one node, its lines starting R from it: east to e drawn wobbling about
    its chain's image, north to n drawn off it (up-right to (700, 100)), west from w drawn off it (from (100, 700)
    up-right to the hub). ``swapped``: north drawn down-left and west drawn from the up-right, so that round the hub the
    lines are drawn in another order than they leave it in the world."""
    north_far, west_far = ((100.0, 700.0), (700.0, 100.0)) if swapped else ((700.0, 100.0), (100.0, 700.0))
    north_near, west_near = (SW, NE) if swapped else (NE, SW)
    nodes = [{"id": "dhub", "gstar_node": "h1", "branch_set": ["h1", "h2", "h3", "h4"], "uv": list(HUB)},
             {"id": "de", "gstar_node": "e", "uv": px(82, 40)}, {"id": "dn", "gstar_node": "n", "uv": list(north_far)},
             {"id": "dw", "gstar_node": "w", "uv": list(west_far)}]
    edges = [{"id": "L_east", "u": "dhub", "v": "de", "gstar_edges": ["ge"],
              "polyline_px": wobbly([HUB[0] + R, HUB[1]], px(82, 40), WOBBLE)},
             {"id": "L_north", "u": "dhub", "v": "dn", "gstar_edges": ["gn1", "gn2"],
              "polyline_px": [list(north_near), list(north_far)]},
             {"id": "L_west", "u": "dw", "v": "dhub", "gstar_edges": ["gw"],
              "polyline_px": [list(west_far), list(west_near)]}]
    return {"nodes": nodes, "edges": edges}


def labels():
    return {"labels": [{"label_id": "lm1", "is_place": True, "footprint": LANDMARK}]}


def drawing(drawn, with_labels=True, r0=R0, marks=None, labels_doc=None, landmarks=None, body=None):
    lab = labels_doc if labels_doc is not None else (labels() if with_labels else None)
    return LevelDrawing(load_eval_warp(SIM_WARP), drawn, gstar(), labels=lab, r0_m=r0, marks=marks,
                        landmarks=landmarks, body=body)


BUILDING = [[60.0, 50.0], [66.0, 50.0], [66.0, 56.0], [60.0, 56.0]]       # a labelled building, 10 m off every way
BOX = [[640.0, 220.0], [720.0, 220.0], [720.0, 300.0], [640.0, 300.0]]  # its mark: larger than, and beside, its image


def box_labels(footprint=BUILDING, target="b1"):
    return {"labels": [{"label_id": f"lab_{target}", "target": target, "is_place": True, "footprint": footprint}]}


def box_marks(outline=BOX, target="b1", kind="box"):
    return {"marks": [{"id": target, "kind": kind, "outline_px": outline}]}


WARP = world_to_map_from_eval_warp(load_eval_warp(SIM_WARP))


def told_px(d, x, y, yaw=0.0):
    p = d.pose(x, y, yaw)
    return np.array([p["fx"] * W, p["fy"] * H])


def along(line, step):
    """Points every ``step`` along a world polyline, with the arc length of each."""
    P = np.asarray(line, float)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    k = np.arange(0.0, s[-1] + 1e-9, step)
    return np.c_[np.interp(k, s, P[:, 0]), np.interp(k, s, P[:, 1])], k


def point_at(line, s):
    """The point at arc length ``s`` along a world polyline."""
    P = np.asarray(line, float)
    q = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    return np.array([np.interp(s, q, P[:, 0]), np.interp(s, q, P[:, 1])])


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# ----- the drawing ----------------------------------------------------------------------------------------------------
def test_the_drawing_is_read_as_the_plan_reading_reads_it_and_plain_is_every_way_where_the_warp_draws_it():
    """Each line's world line is its G* chain from u's member to v's; a line is faithful when it and its chain's image
    lie within tau (2% of the long edge) of each other; the drawing is plain when it draws every way of G* once, each
    within 3 px of its chain's image, and no drawn node holds several G* nodes. A way drawn 2 px off keeps it plain,
    10 px off (still faithful) does not, nor a way not drawn or a merged hub; a mark drawn 6 px off its footprint's
    image keeps it plain (track A: every mark is a label), and the record still counts it."""
    plain = drawing(drawn_plain())
    assert plain.tau == TAU == 20.0 and plain.plain and plain.complete and plain.merged == []
    assert drawing(drawn_plain(moved_px=2.0)).plain                   # within 3 px: the warp's numbers still
    off = drawing(drawn_plain(moved_px=10.0))
    assert not off.plain and off.complete and off.faithful["L_ge"] and off.way_off["L_ge"] == pytest.approx(10.0)
    assert drawing(drawn_plain(moved_px=30.0)).faithful["L_ge"] is False
    image = [px(x, y) for x, y in BUILDING]
    near = drawing(drawn_plain(), labels_doc=box_labels(), marks=box_marks([[u + 2.0, v] for u, v in image]))
    assert near.plain and near.mark_off == [pytest.approx(2.0)]
    beside = drawing(drawn_plain(), labels_doc=box_labels(), marks=box_marks([[u + 6.0, v] for u, v in image]))
    assert beside.plain and beside.summary()["marks_off"] == 1 and beside.mark_off == [pytest.approx(6.0)]
    sub = drawing(drawn_subgraph())
    assert not sub.plain and not sub.complete and all(sub.faithful.values())
    d = drawing(drawn_schematic())
    assert not d.plain and d.merged == ["dhub"] and d.faithful == {"L_east": False, "L_north": False, "L_west": False}
    port_u, line, port_v = d.chains["L_north"]
    assert (port_u, port_v) == ("h2", "n") and line.tolist() == [[40, 42], [40, 55], [40, 70]]
    assert d.chains["L_west"][0] == "w" and d.chains["L_west"][2] == "h3"        # walked from u to v
    assert d.summary() == {"tau_px": 20.0, "plain": False, "lines": 3, "complete": False, "merged_nodes": ["dhub"],
                           "not_faithful": ["L_east", "L_north", "L_west"], "r0_m": R0, "footprints": 1,
                           "plain_px": 3.0, "ways_off": 3, "marks": 0, "marks_off": 0,
                           "sheet_samples": len(d.sheet()["X"]), "sheet_close": d.sheet()["close"]}
    assert [p.tolist() for p in footprints_of(labels())] == [LANDMARK]
    assert footprints_of({"labels": [{"footprint": LANDMARK + LANDMARK[:1]}, {"footprint": None},
                                     {"footprint": [[0, 0], [1, 1]]}]})[0].tolist() == LANDMARK   # closed ring: once


def test_a_plain_drawing_tells_the_warps_own_numbers_and_is_the_warps_frame():
    """On a plain drawing (L0, L1 and L2 of the MapLadder areas) the pose is the warp's, by the same function: the same
    numbers and no other key, whatever the pose, so the words told there stay byte for byte; its places are the
    warp's both ways."""
    d = drawing(drawn_plain())
    f = world_to_map_from_drawing(d)
    w = load_eval_warp(SIM_WARP)
    rng = np.random.default_rng(7)
    for x, y, yaw in rng.uniform([-10, -10, -360], [110, 90, 720], (200, 3)):
        assert f(x, y, yaw) == WARP(x, y, yaw) == d.pose(x, y, yaw)
        assert d.world_to_frac([[x, y]]).tolist() == np.asarray(w.world_to_frac(np.array([[x, y]]))).tolist()
        fx, fy = x / 120.0, y / 100.0
        assert d.frac_to_world(fx, fy) == tuple(float(c) for c in w.frac_to_world(fx, fy))
    assert set(f(41.0, 40.5, 12.0)) == {"fx", "fy", "heading_map_deg"}


def test_a_sketch_that_draws_its_ways_where_the_warp_does_tells_the_warps_pose():
    """A sketch whose lines lie on the warp's images (every correction zero) tells the warp's place everywhere and,
    the warp being a similarity, the warp's heading: the rule adds nothing a drawing does not draw."""
    d = drawing(drawn_subgraph(), with_labels=False)
    rng = np.random.default_rng(3)
    for x, y, yaw in rng.uniform([0, 20, -180], [90, 80, 180], (150, 3)):
        p, q = d.pose(x, y, yaw), WARP(x, y, yaw)
        assert p["fx"] == pytest.approx(q["fx"], abs=1e-9) and p["fy"] == pytest.approx(q["fy"], abs=1e-9)
        assert abs(wrap180(p["heading_map_deg"] - q["heading_map_deg"])) < 1e-6


# ----- the sketch's acceptance tests ----------------------------------------------------------------------------------
def test_p1_on_a_drawn_way_the_told_place_lies_on_the_drawn_line():
    """Along every drawn way (its chain every 0.5 m), the told place lies on the drawn line: within 3 px (95 %) and
    10 px (all), on a line drawn off its chain, on the wobbly way, and on the lines trimmed at the hub's rim."""
    d = drawing(drawn_schematic())
    for e in d.ids:
        pts, _ = along(d.chains[e][1], 0.5)
        off = seg_dist(np.array([told_px(d, x, y) for x, y in pts]), d.lines[e])
        assert np.percentile(off, 95) <= 3.0 and off.max() <= 10.0, (e, float(off.max()))


def _drawn_direction(d, e, s0, s1):
    """The drawn line's direction between the points it draws at the chain's arc lengths s0 and s1."""
    way = d.sheet()["ways"][e]
    A, B = way.drawn([s0, s1])
    return map_bearing(A, B)


def test_p2_facing_along_a_drawn_way_the_heading_is_the_drawn_ways_direction_either_way():
    """Facing along a drawn way, either way, the heading is the drawn line's direction there (median under 3 deg, 95 %
    under 20, none over 45), on a line drawn off its chain, on the wobbly way and leaving the hub by each of its lines."""
    d = drawing(drawn_schematic())
    errs = []
    for e in d.ids:
        chain = d.chains[e][1]
        pts, s = along(chain, 0.5)
        L = s[-1]
        for (x, y), s0 in zip(pts, s):
            for sign in (1, -1):
                s1 = s0 + sign * 0.5
                if s1 < -1e-9 or s1 > L + 1e-9:
                    continue
                a, b = point_at(chain, s0), point_at(chain, s1)
                yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                errs.append(abs(wrap180(d.pose(x, y, yaw)["heading_map_deg"] - _drawn_direction(d, e, s0, s1))))
    errs = np.array(errs)
    assert np.median(errs) < 3.0 and np.percentile(errs, 95) < 20.0 and errs.max() <= 45.0, \
        (float(np.median(errs)), float(np.percentile(errs, 95)), float(errs.max()))


def test_p2_at_the_hub_each_exit_is_told_as_drawn_and_a_heading_between_two_is_between_them():
    """Standing in the hub and facing where a line leaves it, the heading is towards that line's drawn place r0 past
    its port; facing between two lines, between their drawn directions."""
    d = drawing(drawn_schematic())
    here = told_px(d, 40.0, 40.0)
    way = d.sheet()["ways"]
    for e, port_s, sign in (("L_east", 0.0, 1), ("L_north", 0.0, 1), ("L_west", way["L_west"].L, -1)):
        target_world = point_at(way[e].chain, port_s + sign * R0)
        yaw = math.degrees(math.atan2(target_world[1] - 40.0, target_world[0] - 40.0))
        want = map_bearing(here, way[e].drawn([port_s + sign * R0])[0])
        assert abs(wrap180(d.pose(40.0, 40.0, yaw)["heading_map_deg"] - want)) < 1.0, e
    east, north = d.pose(40.0, 40.0, 0.0)["heading_map_deg"], d.pose(40.0, 40.0, 90.0)["heading_map_deg"]
    between = d.pose(40.0, 40.0, 45.0)["heading_map_deg"]
    assert 0.0 < wrap180(between - north) < wrap180(east - north)       # turned from north towards east, short of it


@pytest.mark.parametrize("swapped", [False, True])
def test_p3_a_full_turn_on_the_spot_turns_the_told_heading_once_round_always_one_way(swapped):
    """Everywhere (on the lines, in the hub, at its rim, off the drawing, on the way the sketch does not draw), a full
    turn on the spot turns the told heading once round, the same way as the warp turns it; also when the lines are
    drawn round the hub in another order than they leave it in the world."""
    d = drawing(drawn_schematic(swapped))
    pts = [(40.0, 40.0), (40.5, 39.7), (41.0, 38.5), (41.5, 38.0), (42.5, 40.2), (40.2, 43.0), (37.0, 40.5),
           (60.0, 41.0), (40.3, 56.0), (25.0, 40.6), (82.0, 60.0), (60.0, 60.0), (10.0, 10.0), (44.0, 44.0)]
    rng = np.random.default_rng(11)
    pts += [tuple(p) for p in rng.uniform([30, 30], [55, 60], (40, 2))]
    yaws = np.arange(0.0, 360.0, 5.0)
    for x, y in pts:
        h = np.array([d.pose(x, y, yaw)["heading_map_deg"] for yaw in yaws])
        steps = wrap180(np.diff(np.r_[h, h[:1]]))
        assert np.all(steps < 0) and steps.sum() == pytest.approx(-360.0), (x, y, swapped)


def test_p4_walking_through_the_hub_the_told_place_neither_jumps_nor_stops():
    """Walking west to east through the hub, and north out of it, in 0.1 m steps: the told place moves on (no step
    of more than 4 px, the drawing's own stretch at most 3 px for such a step, and no 0.5 m without moving)."""
    d = drawing(drawn_schematic())
    for route in ([(20.0, 40.0), (38.0, 40.0), (42.0, 40.0), (60.0, 40.0)],
                  [(30.0, 40.0), (38.0, 40.0), (40.0, 42.0), (40.0, 60.0)]):
        pts, _ = along(route, 0.1)
        T = np.array([told_px(d, x, y) for x, y in pts])
        steps = np.hypot(*np.diff(T, axis=0).T)
        assert steps.max() < 4.0, float(steps.max())
        still = np.convolve(steps < 0.05, np.ones(5, int), "valid")
        assert still.max() < 5, "stopped for 0.5 m"


def test_p5_the_landmark_in_the_hub_is_told_at_its_mark_and_its_mark_reads_back_inside_it():
    """A robot standing at the landmark (inside the hub) is told at the warp's image of its footprint, where the map
    marks it; the mark read back through the level's frame is a point of the landmark."""
    from shapely.geometry import Point, Polygon
    d = drawing(drawn_schematic())
    image = Polygon([px(x, y) for x, y in LANDMARK])
    for x, y in [(40.0, 40.0), (39.5, 39.7), (40.5, 40.3), (39.6, 40.2)]:
        assert image.distance(Point(*told_px(d, x, y))) <= 1.0, (x, y)
    mark = np.array(px(40.0, 40.0)) / [W, H]
    back = d.frac_to_world(*mark)
    assert Polygon(LANDMARK).distance(Point(*back)) <= 0.1


def drawn_hub_away(hub=(460.0, 340.0)):
    """The hub drawn as one point away from the warp's image of its centre (60 px right, 60 px up), its three lines
    starting R from it, each drawn from there to its far node's image."""
    def rim(towards):
        v = np.asarray(towards, float) - hub
        return (np.asarray(hub) + R * v / np.hypot(*v)).tolist()
    nodes = [{"id": "dhub", "gstar_node": "h1", "branch_set": ["h1", "h2", "h3", "h4"], "uv": list(hub)},
             {"id": "de", "gstar_node": "e", "uv": px(82, 40)}, {"id": "dn", "gstar_node": "n", "uv": px(40, 70)},
             {"id": "dw", "gstar_node": "w", "uv": px(10, 40)}]
    edges = [{"id": "L_east", "u": "dhub", "v": "de", "gstar_edges": ["ge"], "polyline_px": [rim(px(82, 40)), px(82, 40)]},
             {"id": "L_north", "u": "dhub", "v": "dn", "gstar_edges": ["gn1", "gn2"],
              "polyline_px": [rim(px(40, 70)), px(40, 70)]},
             {"id": "L_west", "u": "dw", "v": "dhub", "gstar_edges": ["gw"], "polyline_px": [px(10, 40), rim(px(10, 40))]}]
    return {"nodes": nodes, "edges": edges}


def test_p5_a_hub_drawn_as_one_point_tells_its_centre_there_and_reads_it_back_there():
    """A hub drawn as one point (a hub goal's mark) away from the warp's image of its centre: a robot at the hub's
    centre is told at the drawn point, anywhere in the hub within the rim its lines start on, and the drawn point read
    back through the level's frame is the hub's centre."""
    d = drawing(drawn_hub_away(), with_labels=False)
    hub = np.array([460.0, 340.0])
    assert np.hypot(*(told_px(d, 40.0, 40.0) - hub)) < 1.0
    for x, y in [(41.0, 40.0), (40.0, 41.5), (38.6, 40.2), (40.3, 38.9)]:
        assert np.hypot(*(told_px(d, x, y) - hub)) <= R + 1.0, (x, y)
    back = d.frac_to_world(hub[0] / W, hub[1] / H)
    assert np.hypot(*(np.array(back) - [40.0, 40.0])) < 0.05


def test_the_marks_are_read_from_the_marks_file_or_until_then_the_georef_record():
    """One reader of a level's marks (``marks_of``): W3's marks.json (an id, a kind, an outline in picture pixels) or a
    georef record's drawn items of a mark's kind (their master-page polygons scaled to the reader's picture); a label,
    a way and an item drawn for no landmark are no mark; a landmark's footprint pieces come from the area's landmarks
    where it names them, else from its label."""
    m = marks_of(box_marks())
    assert [(x["ids"], x["kind"], x["outline"].tolist()) for x in m] == [(("b1",), "box", BOX)]
    georef = {"page_sizes": {"master_px": [2000, 1600], "reader_px": [1000, 800]},
              "drawn_items": [{"kind": "landmark", "source": "b1", "page_polygon_px": [[[2 * u, 2 * v] for u, v in BOX]]},
                              {"kind": "label", "source": "b1", "page_polygon_px": [[[0, 0], [9, 0], [9, 9]]]},
                              {"kind": "way", "source": "x", "page_polygon_px": [[[0, 0], [9, 0], [9, 9]]]},
                              {"kind": "area", "source": None, "page_polygon_px": [[[0, 0], [9, 0], [9, 9]]]}]}
    assert [(x["ids"], x["kind"], x["outline"].tolist()) for x in marks_of(georef)] == [(("b1",), "landmark", BOX)]
    assert marks_of(None) == []
    two = {"landmarks": [{"id": "b1", "footprint_world": [BUILDING, LANDMARK]}]}
    assert [r.tolist() for r in pieces_of(box_labels(), two)["b1"]] == [BUILDING, LANDMARK]
    assert [r.tolist() for r in pieces_of(box_labels())["b1"]] == [BUILDING]
    w3 = {"schema": "mapnav.mapladder_marks/1",                 # W3's file: the landmark, its pieces, rings
          "marks": [{"landmark": "b1", "kind": "box", "item_kind": "landmark", "outline_px": [BOX], "pieces": [0],
                     "pieces_of": 1},
                    {"landmark": "b1", "kind": "place marker", "item_kind": "marker", "pieces": [0], "pieces_of": 1,
                     "outline_px": [[[700.0, 300.0], [730.0, 300.0], [730.0, 330.0], [700.0, 330.0]]]}]}
    assert [(x["ids"], x["kind"], x["outline"].tolist(), x["pieces"]) for x in marks_of(w3)] == [
        (("b1",), "box", BOX, (0,))]


def test_a_mark_stands_for_the_pieces_its_file_names_cut_to_the_maps_body():
    """A mark of W3's file is drawn for the pieces it names: a mark of one ring for its piece (here the second of
    two), a mark of as many rings as pieces each ring for its own piece; a place marker is no mark; a footprint whose
    image reaches past the map's body is cut to it as its mark is, so a mark drawn where the warp draws the cut
    footprint lies on it (``mark_off``, a record: no mark pins the told place)."""
    lm = {"landmarks": [{"id": "b1", "footprint_world": [LANDMARK, BUILDING]}]}
    one = {"marks": [{"landmark": "b1", "kind": "box", "outline_px": [BOX], "pieces": [1], "pieces_of": 2}]}
    d = drawing(drawn_plain(), labels_doc=box_labels(), marks=one, landmarks=lm)
    assert [(lid, f.tolist(), kind) for lid, f, m, kind in d.pairs] == [("b1", BUILDING, "box")]
    image = [[600.0, 300.0], [660.0, 300.0], [660.0, 240.0], [600.0, 240.0]]          # BUILDING's image
    both = {"marks": [{"landmark": "b1", "kind": "box", "outline_px": [image, [px(x, y) for x, y in LANDMARK]],
                       "pieces": [1], "pieces_of": 2}]}
    d = drawing(drawn_plain(), labels_doc=box_labels(), marks=both, landmarks=lm)
    assert sorted(f.tolist() for _, f, _, _ in d.pairs) == sorted([LANDMARK, BUILDING])
    assert d.plain and max(d.mark_off) < 1e-6
    cut = {"marks": [{"landmark": "b1", "kind": "box", "outline_px": [[[600.0, 300.0], [630.0, 300.0], [630.0, 240.0],
                                                                         [600.0, 240.0]]], "pieces": [1]}]}
    body = [[0.0, 0.0], [630.0, 0.0], [630.0, 800.0], [0.0, 800.0]]                  # the body ends at u = 630
    d = drawing(drawn_plain(), labels_doc=box_labels(), marks=cut, landmarks=lm, body=body)
    assert d.plain and max(d.mark_off) < 0.5
    uncut = drawing(drawn_plain(), labels_doc=box_labels(), marks=cut, landmarks=lm)
    assert uncut.plain and max(uncut.mark_off) > 3.0           # the footprint not cut: its mark lies off its image


def test_a_mark_drawn_off_its_footprint_changes_no_told_number_every_mark_is_a_label():
    """Track A (the coordinator's of 18 Dec): every mark is a label. A level whose ways are all drawn within 3 px of
    their images and one mark drawn off its footprint's image is plain: the told pose is the warp's own numbers, byte
    for byte, at the footprint as everywhere else (and read back the same way); its footprint is told where the warp
    draws it, not on its mark."""
    from shapely.geometry import Point, Polygon
    d = drawing(drawn_plain(), labels_doc=box_labels(), marks=box_marks())
    assert d.ways_plain and d.plain and d.mark_off[0] > 3.0 and d.built_with["marks_are"] == "labels"
    for x, y, yaw in [(20.0, 40.0, 0.0), (30.0, 20.0, 33.0), (40.0, 65.0, -70.0), (95.0, 5.0, 120.0), (60.0, 53.0, 10.0),
                      (63.0, 53.0, 200.0)]:
        assert d.pose(x, y, yaw) == WARP(x, y, yaw)
        assert d.world_to_map([x, y]) == tuple(float(v) for v in load_eval_warp(SIM_WARP).world_to_map([x, y]))
        f = d.world_to_frac([[x, y]])[0]
        assert d.frac_to_world(*f) == pytest.approx((x, y), abs=1e-9)
    assert Polygon(BOX).distance(Point(*told_px(d, 63.0, 53.0))) > 3.0


def test_on_a_sketch_a_mark_is_a_label_the_told_place_is_the_sheets_with_or_without_it():
    """Track A: a building whose mark is drawn larger than, and beside, the warp's image of its footprint, on a sketch
    (not plain). The told pose is the sheet's, the same numbers as the drawing built without labels or marks; the
    check reads how much of the footprint is told inside the mark (``told_check.marks_read``, reported)."""
    from mapnav_eval.score import told_check
    d = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=box_marks())
    bare = drawing(drawn_subgraph(), with_labels=False)
    assert not d.plain and len(d.pairs) == 1 and bare.built_with["pairs"] == 0
    xs, ys = np.meshgrid(np.arange(52.0, 74.01, 0.5), np.arange(42.0, 64.01, 0.5))
    G = np.c_[xs.ravel(), ys.ravel()]
    assert np.array_equal(d.told_px(G), bare.told_px(G))
    for x, y, yaw in [(60.0, 53.0, 0.0), (63.0, 53.0, 90.0), (59.0, 53.0, 200.0)]:
        assert d.pose(x, y, yaw) == bare.pose(x, y, yaw)
    out = told_check.marks_read(d)
    assert out["marks"] == 1 and out["marks_read"] == 1 and 0.0 <= out["marks_footprint_told_inside"][0] <= 1.0


def test_a_mark_drawn_over_a_way_leaves_the_way_exact():
    """A labelled thing beside the east way (its footprint 0.5 m from the chain) whose mark is drawn over the way: the
    way stays exact (P1: the told place on the drawn line), as on the drawing without the mark."""
    kiosk = [[60.0, 40.5], [64.0, 40.5], [64.0, 44.0], [60.0, 44.0]]
    mark = [[595.0, 365.0], [645.0, 365.0], [645.0, 395.0], [595.0, 395.0]]     # its image 405 to 440, drawn on the way
    d = drawing(drawn_subgraph(), labels_doc=box_labels(kiosk, "k1"), marks=box_marks(mark, "k1"))
    east = d.sheet()["ways"]["L_east"]
    for x in np.arange(55.0, 69.01, 0.5):
        assert seg_dist(told_px(d, x, 40.0)[None], east.line)[0] < 1.0, x


def test_a_landmark_of_two_pieces_pairs_each_mark_with_its_piece_or_one_mark_with_both():
    """A landmark of two pieces drawn as two marks pairs each mark with the piece whose image is nearest (whatever the
    order); drawn as one mark it stands for both pieces together (their hull)."""
    other = [[70.0, 50.0], [74.0, 50.0], [74.0, 54.0], [70.0, 54.0]]
    spec = {"landmarks": [{"id": "b1", "footprint_world": [BUILDING, other]}]}
    marks = {"marks": [{"id": "b1", "kind": "box", "outline_px": [px(x + 0.5, y) for x, y in other]},
                       {"id": "b1", "kind": "box", "outline_px": [px(x + 0.5, y) for x, y in BUILDING]}]}
    d = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=marks, landmarks=spec)
    assert sorted((f.tolist(), m[0].tolist()) for _, f, m, _ in d.pairs) == sorted(
        [(BUILDING, px(60.5, 50.0)), (other, px(70.5, 50.0))])
    one = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=box_marks([px(60, 56), px(74, 56), px(74, 50),
                                                                                  px(60, 50)]), landmarks=spec)
    (lid, foot_ring, _, _), = one.pairs
    assert lid == "b1" and sorted(map(tuple, foot_ring.tolist())) == sorted([(60.0, 50.0), (74.0, 50.0), (74.0, 54.0),
                                                                             (66.0, 56.0), (60.0, 56.0)])


def test_a_landmark_of_pieces_far_apart_drawn_once_is_drawn_for_the_group_nearest_its_mark():
    """Pieces farther apart than W2's zone gap are groups (one piece each here); one mark drawn on one of them pairs
    with it, and the other has none (told where the sheet puts it, as any ground)."""
    far = [[60.0, 20.0], [64.0, 20.0], [64.0, 24.0], [60.0, 24.0]]       # 26 m south of the building
    spec = {"landmarks": [{"id": "b1", "footprint_world": [BUILDING, far]}]}
    d = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=box_marks(), landmarks=spec)
    (lid, foot_ring, mark, _), = d.pairs
    assert lid == "b1" and foot_ring.tolist() == BUILDING and mark.tolist() == BOX
    assert np.hypot(*(told_px(d, 62.0, 22.0) - np.asarray(px(62.0, 22.0)))) < 1.0


def test_the_sketchs_frame_reads_its_told_places_back():
    """``frac_to_world`` is the inverse of the told place: a map point read back is a world point told there (within
    0.05 px), and on the lines and in the hub, where the sheet folds nothing, the very point told (within 1 cm); its
    other methods are the told place's."""
    d = drawing(drawn_schematic())
    rng = np.random.default_rng(5)
    own = [(40.3, 56.0), (25.0, 40.6), (60.0, 40.0), (40.0, 40.0), (41.2, 39.1), (82.0, 60.0), (40.0, 65.0)]
    for x, y in own + [tuple(p) for p in rng.uniform([20, 30], [70, 65], (20, 2))]:
        fx, fy = d.world_to_frac([[x, y]])[0]
        back = d.frac_to_world(fx, fy)
        assert np.hypot(*(told_px(d, *back) - told_px(d, x, y))) <= 0.05, (x, y)
        if (x, y) in own:
            assert np.hypot(*(np.array(back) - [x, y])) < 0.01, (x, y)
        assert d.world_to_map([x, y]) == pytest.approx(tuple(told_px(d, x, y)), abs=1e-9)
    assert d.map_size_px == [W, H] and d.type_name == "drawing"
    m = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=box_marks())      # under a mark (a label)
    for x, y in [(63.0, 53.0), (61.0, 55.0), (65.5, 50.5), (58.0, 53.0), (63.0, 47.0)]:
        fx, fy = m.world_to_frac([[x, y]])[0]
        back = m.frac_to_world(fx, fy)
        assert np.hypot(*(np.array(back) - [x, y])) < 0.01, (x, y)


def test_p5_the_check_reports_w2s_rule_one_and_its_reverse_with_the_told_place():
    """``told_check.p5`` (reported, not a gate: marks are labels, W2's goal check holds rule 1): for a goal whose mark
    is drawn larger than, and beside, its footprint's image, ground told inside the mark lies beyond r of the goal and
    part of the footprint is told off the mark, and both are reported; for a mark drawn where the warp draws the
    footprint, the ground told inside it is the goal's and the robot at the goal is told on it."""
    from mapnav_eval.score import told_check
    row = {"episode_id": "e1", "map_level": "L4",
           "goal": {"destination_id": "b1", "goal_kind": "landmark", "success_radius_m": 1.0,
                    "members": [{"id": "b1#0", "footprint": [BUILDING], "front_nodes_world": {"x": [63.0, 49.0]}}]}}
    ground = told_check.Ground(indoor=False)
    d = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=box_marks(), r0=1.0)
    out = told_check.p5(d, [row], ground, "L3")
    (rec,) = out["P5_per_goal"]
    assert not rec["rule1"] and rec["far_m"] > 5.0 and out["P5_rule1_fail"][0][0] == "e1"
    assert not rec["reverse"] and out["P5_reverse_fail"] and rec["footprint_told_inside_share"] < 0.5
    image = [px(x, y) for x, y in BUILDING]
    on = drawing(drawn_subgraph(), labels_doc=box_labels(), marks=box_marks(image), r0=1.0)
    out = told_check.p5(on, [row], ground, "L3")
    (rec,) = out["P5_per_goal"]
    assert rec["rule1"] and rec["reverse"] and rec["far_m"] <= 0.5 and rec["at_zone_told_off_mark_px"] == 0.0
    assert out["P5_rule1_fail"] == [] and out["P5_reverse_fail"] == [] and rec["mark_back_off_zone_m"] == 0.0


def test_the_told_pose_says_how_it_was_told():
    """A sketch's pose carries how it was told: by the sheet, its heading from the ways, the sheet or both, and what the
    robot stood at."""
    d = drawing(drawn_schematic())
    assert d.pose(40.3, 56.0, 90.0)["carried"] == {"by": "sheet", "heading": "ways", "on": "line:L_north"}
    assert d.pose(40.0, 40.0, 0.0)["carried"]["on"] == "hub:dhub"
    assert d.pose(60.0, 70.0, 0.0)["carried"] == {"by": "sheet", "heading": "sheet", "on": "off"}
    assert d.pose(46.0, 44.5, 0.0)["carried"]["heading"] == "blend"       # between r0 and 2 r0 from the east way
    assert POSE_RULE.startswith("W1b") and RULE in POSE_RULE
    assert RULE == ("The told position is the place on the drawing. Drawn ways are exact; every mark is a label. "
                    "Between the ways the position is interpolated. The direction is read against the drawn ways "
                    "around the robot.")


def test_the_geometry_helpers():
    assert foot([[0, 0], [10, 0], [10, 10]], [12, 5]) == (15.0, 1)
    hull = convex_hull([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]])
    assert len(hull) == 4 and hull_dist(hull, [5, 5]) == 0.0 and hull_dist(hull, [13, 14]) == pytest.approx(5.0)
    assert hull_dist(convex_hull([[0, 0], [10, 0]]), [5, 3]) == pytest.approx(3.0)
    assert map_bearing([0, 0], [0, -1]) == 0.0 and map_bearing([0, 0], [1, 0]) == 90.0


class _Sim:
    """An in-process simulator as the oracle source reads it: the true pose and the time."""
    def __init__(self, x, y, yaw):
        self.pose = {"x": x, "y": y, "yaw_deg": yaw}

    def _oracle_true_pose(self):
        return dict(self.pose)

    def sim_time(self):
        return 0.0


def test_the_oracle_source_tells_the_pose_where_the_drawing_draws_it_and_logs_how():
    """``EvalChannel.oracle_source(drawing=...)``: the pose as the drawing tells it; the read's log keeps how
    (``carried``) and the value read does not; the source's info names the frame, the rule and the drawing; the nearest
    node is the parse node nearest the true position with the parse placed through the same frame. Without a drawing,
    or on a plain one, the warp's pose and places as before."""
    rc = RunConfig(area_rule_sha256=AREA_RULE, method="mip_nav", purpose="diagnostic", setting="oracle-pose",
                   oracle_channels=("pose",))
    d = drawing(drawn_schematic())
    # a: the north line's far end (n, 40, 70 in the frame; 70, 70 through the warp); b: on the east way (60, 41)
    topology = {"nodes": [{"id": "a", "fx": 0.70, "fy": 0.125}, {"id": "b", "fx": 0.60, "fy": 0.4875}]}
    sim = _Sim(40.3, 56.0, 90.0)
    drawn = score.EvalChannel(sim).oracle_source(warp=SIM_WARP, drawing=d, topology=topology)
    assert drawn.info["pose_frame"] == "drawing" and drawn.info["drawing"] == d.summary()
    assert drawn.info["pose_rule"] == POSE_RULE
    o = make_oracle(rc, drawn)
    pose = o.pose()
    want = d.pose(40.3, 56.0, 90.0)
    assert {k: pose[k] for k in ("fx", "fy", "heading_map_deg")} == {k: want[k] for k in ("fx", "fy",
                                                                                         "heading_map_deg")}
    assert "carried" not in pose and o.reads()[0]["value"]["carried"] == want["carried"]
    assert pose["nearest_node"] == "a"           # 14 m away in the frame (b 25 m); through the warp b is nearer
    assert nodes_world_from_eval_warp(topology, d)["a"] == pytest.approx([40.0, 70.0], abs=0.3)   # a line's end
    plain = score.EvalChannel(sim).oracle_source(warp=SIM_WARP, topology=topology)
    assert plain.info["pose_frame"] == "warp" and "drawing" not in plain.info
    p2 = make_oracle(rc, plain).pose()
    assert {k: p2[k] for k in ("fx", "fy", "heading_map_deg")} == WARP(40.3, 56.0, 90.0) and p2["nearest_node"] == "b"
    on_plain = score.EvalChannel(sim).oracle_source(warp=SIM_WARP, drawing=drawing(drawn_plain()))
    o2 = make_oracle(rc, on_plain)
    assert o2.pose() == WARP(40.3, 56.0, 90.0) and o2.reads()[0]["value"] == WARP(40.3, 56.0, 90.0)


def test_r0_must_be_positive():
    with pytest.raises(ValueError, match="r0_m"):
        drawing(drawn_schematic(), r0=0.0)


# ----- W1b repairs after the audit of e931579b (R1 to R5): each fails on that commit ------------------------------------
_SIM = {"level": "L4", "map_size_px": [1000, 800], "world_frame": "isaac", "type": "similarity",
        "params": {"s": 0.1, "theta_deg": 0.0, "px0": [0.0, 0.0], "w0": [0.0, 80.0]},
        "inverse_params": {"s_inv": 10.0, "theta_deg": 0.0, "px0": [0.0, 0.0], "w0": [0.0, 80.0]},
        "matrix_px_to_world": [[0.1, 0.0, 0.0], [0.0, -0.1, 80.0], [0.0, 0.0, 1.0]],
        "matrix_world_to_px": [[10.0, 0.0, 0.0], [0.0, -10.0, 800.0], [0.0, 0.0, 1.0]]}


def _px(x, y):
    return [10.0 * x, 800.0 - 10.0 * y]


def _cross(nodes_px=None):
    g = {"nodes": [{"id": "a", "x": 10.0, "y": 40.0}, {"id": "b", "x": 90.0, "y": 40.0},
                   {"id": "c", "x": 50.0, "y": 10.0}, {"id": "d", "x": 50.0, "y": 70.0}],
         "edges": [{"id": "e1", "u": "a", "v": "b", "kind": "walkway", "polyline": [[10.0, 40.0], [90.0, 40.0]],
                    "length_m": 80.0},
                   {"id": "e2", "u": "c", "v": "d", "kind": "walkway", "polyline": [[50.0, 10.0], [50.0, 70.0]],
                    "length_m": 60.0}]}
    at = nodes_px or {n["id"]: _px(n["x"], n["y"]) for n in g["nodes"]}
    drawn = {"nodes": [{"id": f"d{k}", "gstar_node": k, "uv": at[k]} for k in "abcd"],
             "edges": [{"id": "L_e1", "u": "da", "v": "db", "gstar_edges": ["e1"], "polyline_px": [at["a"], at["b"]]},
                       {"id": "L_e2", "u": "dc", "v": "dd", "gstar_edges": ["e2"], "polyline_px": [at["c"], at["d"]]}]}
    return g, drawn


def _sim_drawing(g, drawn, r0, footprint=None, mark=None):
    from mapnav_eval.score.warp import load_eval_warp
    kw = {}
    if footprint is not None:
        kw = {"labels": {"labels": [{"label_id": "l", "target": "b1", "is_place": True, "footprint": footprint}]},
              "marks": {"marks": [{"id": "b1", "kind": "box", "outline_px": mark}]}}
    return LevelDrawing(load_eval_warp(_SIM), drawn, g, r0_m=r0, **kw)


def test_r2_a_place_drawn_twice_is_read_back_nearest_the_true_place_given():
    """R2: where the drawing tells two world places at one point, ``frac_to_world(near=...)`` returns the one nearest
    the true place, and the start check places a pointed place so (a perfect start passes at 0 m)."""
    g, drawn = _cross()
    d = _sim_drawing(g, drawn, 3.0, [[46.0, 36.0], [54.0, 36.0], [54.0, 44.0], [46.0, 44.0]],
                     [[620.0, 280.0], [700.0, 280.0], [700.0, 360.0], [620.0, 360.0]])
    W, H = d.size
    for p in ([50.0, 40.0], [30.0, 40.0], [51.0, 41.0]):
        t = d.told_px([p])[0]
        back = np.asarray(d.frac_to_world(t[0] / W, t[1] / H, near=p))
        assert np.hypot(*(d.told_px([back])[0] - t)) <= 0.05 + 1e-9
        assert np.hypot(*(back - p)) < 0.05, (p, back)
    from mapnav_eval.score.start_check import place_map_point
    t = d.told_px([[30.0, 40.0]])[0]
    assert np.hypot(*(np.asarray(place_map_point([t[0] / W, t[1] / H], d, near=(30.0, 40.0))) - [30.0, 40.0])) < 0.05


def test_r3_a_turn_on_the_spot_in_the_blend_band_turns_the_told_heading_once_round_one_way():
    """R3: between r0 and 2 r0 of a drawn way, where the ways' and the sheet's headings blend, a full turn on the spot
    turns the told heading once round one way, also where the two differ by about half a turn."""
    g, _ = _cross()
    _, drawn = _cross({"a": _px(90.0, 42.0), "b": _px(10.0, 38.0), "c": _px(50.0, 10.0), "d": _px(50.0, 70.0)})
    d = _sim_drawing(g, drawn, 3.0)
    for x, y in ((30.0, 44.5), (30.0, 35.5), (70.0, 44.5), (45.5, 20.0)):
        h = np.array([d.pose(x, y, float(yw))["heading_map_deg"] for yw in np.arange(0.0, 360.0, 5.0)])
        st = (np.diff(np.r_[h, h[:1]]) + 180.0) % 360.0 - 180.0
        assert np.all(st < 0) and abs(st.sum() + 360.0) < 1e-6, (x, y, float(st.max()))


def test_r5_the_heading_does_not_jump_where_a_hub_or_a_line_comes_into_reach():
    """R5: nowhere does the told heading jump where a line or a hub comes within 2 r0 (pairs straddling those edges
    2 cm apart)."""
    from mapnav_eval.score import told_check
    gx, _ = _cross()
    _, dx = _cross({"a": _px(90.0, 42.0), "b": _px(10.0, 38.0), "c": _px(50.0, 10.0), "d": _px(50.0, 70.0)})
    s = _sim_drawing(gx, dx, 3.0)
    out = told_check.continuity(s, np.random.default_rng(0))
    assert out["C_pairs"] > 0 and not out["C_jumps"], out["C_jumps"][:5]


def test_r6_the_store_command_fails_when_any_gate_fails_on_any_level(monkeypatch, capsys):
    """R6: ``told_check --store`` exits 1 when any level fails any gate (P2, P3, P5 as much as P1), 0 when none does."""
    from mapnav_eval.score import told_check
    rec = {"area": "area_X", "level": "L4", "plain": False, "passes": {"P1": True, "P2": True, "P3": True, "P5": True}}
    for bad, code in ((None, 0), ("P2", 1), ("P3", 1), ("P5", 1)):
        r = dict(rec, passes=dict(rec["passes"], **({bad: False} if bad else {})))
        monkeypatch.setattr(told_check, "run_all", lambda *a, **k: [r])
        monkeypatch.setattr(told_check, "_summary", lambda recs: "")
        assert told_check.main(["--store", "/nowhere"]) == code, bad


def _hub(moved=True):
    """Three lines into a hub of three G* nodes drawn as one point (a sketch), the drawn lines bent off their chains."""
    g = {"nodes": [{"id": "a", "x": 10.0, "y": 40.0}, {"id": "b", "x": 90.0, "y": 40.0}, {"id": "c", "x": 51.0, "y": 80.0},
                   {"id": "h1", "x": 49.0, "y": 40.0}, {"id": "h2", "x": 53.0, "y": 40.0},
                   {"id": "h3", "x": 51.0, "y": 43.0}],
         "edges": [{"id": "ea", "u": "a", "v": "h1", "kind": "walkway", "polyline": [[10.0, 40.0], [49.0, 40.0]]},
                   {"id": "eb", "u": "h2", "v": "b", "kind": "walkway", "polyline": [[53.0, 40.0], [90.0, 40.0]]},
                   {"id": "ec", "u": "h3", "v": "c", "kind": "walkway", "polyline": [[51.0, 43.0], [51.0, 80.0]]},
                   {"id": "e12", "u": "h1", "v": "h2", "kind": "walkway", "polyline": [[49.0, 40.0], [53.0, 40.0]]},
                   {"id": "e23", "u": "h2", "v": "h3", "kind": "walkway", "polyline": [[53.0, 40.0], [51.0, 43.0]]},
                   {"id": "e31", "u": "h3", "v": "h1", "kind": "walkway", "polyline": [[51.0, 43.0], [49.0, 40.0]]}]}
    for e in g["edges"]:
        e["length_m"] = float(np.hypot(*np.diff(np.asarray(e["polyline"]), axis=0)[0]))
    at = {"a": _px(10.0, 44.0 if moved else 40.0), "b": _px(90.0, 34.0 if moved else 40.0),
          "c": _px(58.0 if moved else 51.0, 80.0), "h": _px(51.0, 41.0)}
    drawn = {"nodes": [{"id": "da", "gstar_node": "a", "uv": at["a"]}, {"id": "db", "gstar_node": "b", "uv": at["b"]},
                       {"id": "dc", "gstar_node": "c", "uv": at["c"]},
                       {"id": "dh", "gstar_node": "h1", "branch_set": ["h1", "h2", "h3"], "uv": at["h"]}],
             "edges": [{"id": "La", "u": "da", "v": "dh", "gstar_edges": ["ea"], "polyline_px": [at["a"], at["h"]]},
                       {"id": "Lb", "u": "dh", "v": "db", "gstar_edges": ["eb"], "polyline_px": [at["h"], at["b"]]},
                       {"id": "Lc", "u": "dh", "v": "dc", "gstar_edges": ["ec"], "polyline_px": [at["h"], at["c"]]}]}
    return g, drawn


def test_r9_the_heading_does_not_jump_at_a_lines_end_nor_where_it_yields_to_a_hub():
    """R9 (found by told_check's line ends): where the robot's foot reaches a line's end, past a line's end at a hub
    (where the hub's exits take over) and where a line and a hub swap their order, the told heading does not jump
    (pairs straddling those edges 2 cm apart, ``told_check.continuity``); a full turn still turns it once round."""
    from mapnav_eval.score import told_check
    g, drawn = _hub()
    d = _sim_drawing(g, drawn, 3.0)
    assert not d.plain and d.sheet()["hubs"], "a hub drawn as a point"
    out = told_check.continuity(d, np.random.default_rng(0))
    ends = [j for j in out["C_jumps"] if j[0] in ("hub r0", "hub 2 r0")]
    ends += [[k, *v] for k, v in out["C_open"].items() if k in ("line end", "line end at a hub", "anywhere")]
    assert out["C_pairs"] > 0 and not ends, ends[:5]
    for x, y in ((48.0, 41.5), (55.0, 39.0), (51.0, 46.5), (46.0, 43.0)):
        h = np.array([d.pose(x, y, float(yw))["heading_map_deg"] for yw in np.arange(0.0, 360.0, 5.0)])
        st = (np.diff(np.r_[h, h[:1]]) + 180.0) % 360.0 - 180.0
        assert np.all(st < 0) and abs(st.sum() + 360.0) < 1e-6, (x, y)


def test_rule1_a_goal_mark_that_holds_no_told_ground_is_judged_by_the_ground_told_nearest_it():
    """The goal-mark property (W2's final_check, the reference): a robot whose told place is on the goal's mark, or as
    near to it as told standable ground gets, stands within r of the goal's zone. A footprint no one stands in (solid
    ground) leaves its mark holding no told ground: rule 1 is then judged on the ground told within 3 px of the mark,
    or the nearest (``P5_rule1_edge``), not passed unjudged; a place marker drawn where the warp draws it, on its middle
    read back through the warp."""
    import shapely
    from shapely.geometry import Polygon
    from mapnav_eval.score import told_check
    from mapnav_eval.score.warp import load_eval_warp
    g, drawn = _cross()
    fp = [[62.0, 47.0], [78.0, 47.0], [78.0, 63.0], [62.0, 63.0]]
    box = [[620.0, 170.0], [780.0, 170.0], [780.0, 330.0], [620.0, 330.0]]      # the warp's image of the footprint
    d = _sim_drawing(g, drawn, 1.0, fp, box)

    class Solid(told_check.Ground):
        def __call__(self, xy):
            xy = np.asarray(xy, float).reshape(-1, 2)
            return ~shapely.contains_xy(Polygon(fp).buffer(-1e-9), xy[:, 0], xy[:, 1])
    row = {"episode_id": "area_X-L4-test-0001",
           "goal": {"destination_id": "b1", "footprint_polygon": fp, "success_radius_m": 1.0}}
    out = told_check.p5(d, [row], Solid(indoor=False), "L4")
    assert out["P5_goals_marked"] == 1
    edge = out["P5_rule1_edge"]
    assert edge and edge[0][0] == "area_X-L4-test-0001" and edge[0][2] is not None, out
    assert edge[0][2] <= 1.0 + 0.5 and not out["P5_rule1_fail"], out
    # a place marker drawn where the warp draws it (a plain drawing), holding no told ground: its middle read back
    plain = LevelDrawing(load_eval_warp(_SIM), drawn, g, r0_m=1.0,
                         labels={"labels": [{"label_id": "l", "target": "b1", "is_place": True, "footprint": fp}]},
                         marks={"marks": [{"id": "b1", "kind": "icon", "outline_px": [_px(x, y) for x, y in fp]}]})
    assert plain.plain
    out = told_check.p5(plain, [row], Solid(indoor=False), "L4")
    assert out["P5_goal_marks"][0][2] == 0.0 and not out["P5_rule1_edge"], out


# The told poses (fx, fy, heading at yaw 30, as float.hex) of 36 fixed points on two synthetic levels, recorded on
# e86668b3: one with a hub, moved lines and a mark off its footprint (its patch gone with track A, so its number is
# kept only as a record), one plain (sha256 of the hex strings, in order).
_TOLD_E86668B3 = {"marked": "4fc08ba2da0fd3e7820a67942a841345ed7b263d2b99db31f883456e04398aee",
                  "plain": "38fa7875917dd187049c5afb290534a4b741fdbca63b268b3e9cfefb9c8e14fa"}


def test_a_drawing_says_what_it_was_built_with_and_saying_it_changes_no_told_number(tmp_path):
    """``LevelDrawing.built_with``: a bare drawing (warp, drawn graph and G* alone) holds no labels, marks, landmarks or
    body, r0 3 m, and says marks are labels; the drawing the runner and the check build (``oracle_rows.level_drawing``,
    ``told_check.load``) holds them, at the rows' radius. Neither reading it nor the marks change a told number: the
    told poses of fixed points on a level with a mark are byte-equal to the bare drawing's, and on a plain level to
    those recorded on e86668b3."""
    import hashlib
    from mapnav_eval.score import told_check
    from mapnav_eval.score.warp import load_eval_warp
    g, drawn = _hub()
    bare = LevelDrawing(load_eval_warp(_SIM), drawn, g)
    assert bare.built_with == {"labels": 0, "marks": 0, "landmarks": 0, "body": False, "r0_m": 3.0, "pairs": 0,
                               "ways_plain": False, "plain": False, "marks_are": "labels", "softening": SOFTENING}
    fp = [[62.0, 47.0], [78.0, 47.0], [78.0, 63.0], [62.0, 63.0]]
    box = [[670.0, 170.0], [830.0, 170.0], [830.0, 330.0], [670.0, 330.0]]
    marked = _sim_drawing(g, drawn, 3.0, fp, box)
    plain = _sim_drawing(*_cross(), 1.0)
    assert marked.built_with["labels"] == 1 and marked.built_with["marks"] == 1 and marked.built_with["pairs"] == 1
    assert not marked.built_with["plain"] and plain.built_with["plain"] and plain.built_with["r0_m"] == 1.0
    xs, ys = (20.0, 45.0, 51.0, 58.0, 70.0, 85.0), (38.0, 41.0, 46.0, 55.0, 62.0, 75.0)

    def told_hex(d):
        return "".join(float(v).hex() for p in (d.pose(x, y, 30.0) for x in xs for y in ys)
                       for v in (p["fx"], p["fy"], p["heading_map_deg"]))
    marked.built_with
    assert told_hex(marked) == told_hex(bare)
    plain.built_with
    assert hashlib.sha256(told_hex(plain).encode()).hexdigest() == _TOLD_E86668B3["plain"]
    # the check's loader (the runner's, oracle_rows.level_drawing, reads the same files): a level's files give it all
    import json
    lv = tmp_path / "truth" / "L4"
    (tmp_path / "truth" / "gt_graph").mkdir(parents=True)
    lv.mkdir(parents=True)
    (tmp_path / "truth" / "gt_graph" / "gt_graph.json").write_text(json.dumps(g))
    for name, doc in (("warp", _SIM), ("drawn_graph", drawn), ("marks", {"marks": [{"id": "b1", "kind": "box",
                                                                                     "outline_px": box}]}),
                      ("labels", {"labels": [{"label_id": "l", "target": "b1", "is_place": True, "footprint": fp}]})):
        (lv / f"{name}.json").write_text(json.dumps(doc))
    (tmp_path / "truth" / "area.json").write_text(json.dumps({"landmarks": [{"id": "b1"}]}))
    loaded = told_check.load(tmp_path / "truth", "L4", rows=[{"goal": {"success_radius_m": 1.0}}])
    assert loaded.built_with == {"labels": 1, "marks": 1, "landmarks": 1, "body": False, "r0_m": 1.0, "pairs": 1,
                                 "ways_plain": False, "plain": False, "marks_are": "labels", "softening": SOFTENING}


def test_r11_a_word_that_names_an_area_is_a_label_and_stays_the_areas_mark_for_a_goal():
    """R11 (the coordinator's decision of 18 Dec): a word that names an area (the marks file's kind "area word", W3's
    "word only" form whose outline is the word's box) is a label, as every mark is under track A: the area's ground is
    told by the sheet and the warp (here a plain drawing: the warp's place), and the word stays the area's mark for a
    goal (rule 1 reads it)."""
    import shapely
    from shapely.geometry import Polygon
    from mapnav_eval.score import told_check
    from mapnav_eval.score.warp import load_eval_warp
    g, drawn = _cross()
    area = [[55.0, 44.0], [85.0, 44.0], [85.0, 66.0], [55.0, 66.0]]
    word = [[690.0, 240.0], [730.0, 240.0], [730.0, 260.0], [690.0, 260.0]]
    d = LevelDrawing(load_eval_warp(_SIM), drawn, g, r0_m=3.0,
                     marks={"marks": [{"landmark": "p1", "kind": "area word", "item_kind": "area",
                                       "outline_px": word, "pieces": [0]}]},
                     landmarks={"landmarks": [{"id": "p1", "footprint_world": [area]}]})
    assert d.built_with["marks"] == 1 and d.built_with["pairs"] == 0 and d.plain
    P = np.array([[58.0, 46.0], [82.0, 63.0], [70.0, 55.0], [60.0, 64.0]])
    assert np.allclose(d.told_px(P), d.to_map(P))
    told = d.told_px(P[:2])
    assert not shapely.contains_xy(Polygon(word), told[:, 0], told[:, 1]).any()
    goal = {"destination_id": "p1", "footprint_polygon": area, "success_radius_m": 3.0}
    assert told_check.goal_mark(d, goal).equals(Polygon(word))


def test_every_kind_of_mark_leaves_the_sheet_as_it_is_without_marks():
    """Track A on a sketch (moved lines, a hub drawn as a point): an area drawn as its word, the same area drawn as a
    box, and no mark at all tell the same place and heading everywhere, byte for byte; nothing is held where the warp
    draws it."""
    from mapnav_eval.score.warp import load_eval_warp
    g, drawn = _hub()
    area = [[55.0, 50.0], [85.0, 50.0], [85.0, 66.0], [55.0, 66.0]]
    word = [[690.0, 240.0], [730.0, 240.0], [730.0, 260.0], [690.0, 260.0]]
    kw = dict(landmarks={"landmarks": [{"id": "p1", "footprint_world": [area]}]})
    as_word = LevelDrawing(load_eval_warp(_SIM), drawn, g, r0_m=3.0, marks={"marks": [
        {"landmark": "p1", "kind": "area word", "item_kind": "area", "outline_px": word, "pieces": [0]}]}, **kw)
    as_box = LevelDrawing(load_eval_warp(_SIM), drawn, g, r0_m=3.0, marks={"marks": [
        {"landmark": "p1", "kind": "box", "item_kind": "area", "outline_px": word, "pieces": [0]}]}, **kw)
    none = LevelDrawing(load_eval_warp(_SIM), drawn, g, r0_m=3.0)
    assert as_box.built_with["pairs"] == 1 and not as_box.plain and len(as_box.sheet()["X"]) == len(none.sheet()["X"])
    P = np.array([[x, y] for x in np.arange(12.0, 90.0, 4.0) for y in np.arange(36.0, 80.0, 4.0)])
    assert np.array_equal(as_word.told_px(P), none.told_px(P)) and np.array_equal(as_box.told_px(P), none.told_px(P))
    for x, y in P[::7]:
        assert as_box.pose(x, y, 75.0) == none.pose(x, y, 75.0)


def _off_cross():
    """The cross with its north end drawn 30 px east of its image: a sketch (no way plain), no mark."""
    g, drawn = _cross({"a": _px(10, 40), "b": _px(90, 40), "c": _px(50, 10), "d": [530.0, 100.0]})
    d = _sim_drawing(g, drawn, 3.0)
    assert not d.plain and not d.ways_plain
    return d


def test_the_gates_find_a_cliff_a_fold_a_flip_and_a_frame_overrun_and_nothing_on_the_sheet():
    """The told place's gates in absolute form (``told_check.sheet_gates``; the coordinator's of 18 Dec) on a sketch
    (the cross, its north end drawn 30 px east). The sheet itself passes P6 (no jump), P8 (heading) and P9 (frame and
    back), and folds only within a metre of where the two chains cross without a node (their lines drawn crossing
    1.5 m east of it), which P7 counts. A told map with a cliff (100 px across x = 59.6 m) fails P6 on the dense ground and on a walk
    across it; one that runs backwards over x = 70 to 74 m folds there (P7) and the walk on it is counted; a told
    heading that turns half round at x = 59.6 m fails P8; a told place pushed up to 60 px west near the frame's west
    edge fails P9."""
    from mapnav_eval.score import told_check
    d = _off_cross()
    n = 400
    walk = [["w", np.c_[np.linspace(20.0, 85.0, n), np.full(n, 42.0), np.zeros(n)]]]
    sets, cells = told_check.dense_ground(d, cells=True)
    sheet, pose = d._told_sheet, d.pose

    def gates():
        return told_check.sheet_gates(d, walk, None, "L4", sets=sets, cells=cells)
    out = gates()
    assert out["P6_fail"] == 0 and out["P6_walk_fail"] == 0 and out["P6_hub_fail"] == 0 and out["P6_walk_steps"] > 300
    assert out["P7_folds"] == 0 and out["P7_walk_steps_share"] == 0.0
    assert all(math.hypot(q[0] - 50.0, q[1] - 40.0) < 1.0 for q in out["P7_where"]), out["P7_where"]
    assert out["P8_fail"] == 0 and out["P8_steps"] > 300 and out["P9_out"] == 0 and out["P9_back_fail"] == 0

    def cliff(P):
        P = np.asarray(P, float).reshape(-1, 2)
        return sheet(P) + np.where(P[:, 0] > 59.6, 100.0, 0.0)[:, None] * np.array([1.0, 0.0])
    d.told_px = cliff
    out = gates()
    assert out["P6_fail"] > 0 and out["P6_walk_fail"] > 0 and out["P7_folds"] == 0
    assert all(abs(w[0] - 59.6) <= max(told_check.P6_STEPS_M) + 0.05 for w in out["P6_worst"]), out["P6_worst"]
    assert abs(out["P6_worst"][0][0] - 59.6) <= 0.25, out["P6_worst"]          # the worst within the 0.2 m stencil

    def mirror(P):
        P = np.asarray(P, float).reshape(-1, 2)
        return sheet(P) - 20.0 * np.clip(P[:, 0] - 70.0, 0.0, 4.0)[:, None] * np.array([1.0, 0.0])
    d.told_px = mirror
    out = gates()
    assert out["P7_folds"] > 0 and out["P7_walk_steps_share"] > 0.0 and out["P7_walk_steps_share_most_on_one"][1] == "w"
    assert sum(69.9 < q[0] < 74.1 for q in out["P7_where"]) >= len(out["P7_where"]) - 2, out["P7_where"]

    def frame(P):
        P = np.asarray(P, float).reshape(-1, 2)
        return sheet(P) - 60.0 * np.clip((15.0 - P[:, 0]) / 10.0, 0.0, 1.0)[:, None] * np.array([1.0, 0.0])
    d.told_px = frame
    out = gates()
    assert out["P9_out"] > 0 and out["P9_out_max_px"] > 1.0
    d.told_px = sheet

    def flip(x, y, yaw):
        p = pose(x, y, yaw)
        return dict(p, heading_map_deg=(p["heading_map_deg"] + (180.0 if x > 59.6 else 0.0)) % 360.0)
    d.pose = flip
    out = gates()
    assert out["P8_fail"] >= 1 and all(abs(20.0 + w[1] - 59.6) < 0.3 for w in out["P8_worst"]), out["P8_worst"]


def test_p6_reads_the_walks_of_a_run_folder_for_its_area_and_level(tmp_path):
    """P6's walks (``told_check.walks_of``): every run of the folder whose name holds the area and level, its path
    and the robot's yaw."""
    import json
    from mapnav_eval.score import told_check
    for run in ("r1_L4_a_area_mlD-L4-test-0009_r0", "r1_L3_a_area_mlD-L3-test-0009_r0", "r1_L4_a_area_mlT1-L4-test-0001_r0"):
        f = tmp_path / "mip_nav" / run / "evaluation" / "trace" / "trajectory.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("".join(json.dumps({"t": 0.1 * k, "x": float(k), "y": 2.0, "yaw_deg": 0.0}) + "\n" for k in range(5)))
    got = told_check.walks_of(tmp_path, "mlD", "L4")
    assert [g[0] for g in got] == ["r1_L4_a_area_mlD-L4-test-0009_r0"] and got[0][1].shape == (5, 3)


def test_the_ring_round_the_robot_is_read_every_5_degrees_so_a_fold_between_two_10_degree_points_is_seen():
    """The ring the sheet's own heading is read on (``ring_radius``) takes 72 points (W1b, Gemini's R11-ring): a told
    map that turns back over 2 to 9 degrees round the robot, between two points 10 degrees apart, is not taken as
    turning once round; the warp's own map is."""
    d = _off_cross()
    p = np.array([30.0, 60.0])

    def folded(Q):
        Q = np.asarray(Q, float).reshape(-1, 2)
        rel = Q - p
        r = np.hypot(*rel.T)
        th = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360.0
        phi = np.where((th > 2.0) & (th < 5.5), 4.0 - th, np.where((th >= 5.5) & (th < 9.0), -1.5 + 3.0 * (th - 5.5), th))
        return d.to_map(p + r[:, None] * np.c_[np.cos(np.radians(phi)), np.sin(np.radians(phi))])

    d.told_px = folded
    assert d.ring_radius(p, folded(p[None])[0]) is None
    d.told_px = lambda Q: d.to_map(np.asarray(Q, float).reshape(-1, 2))
    assert d.ring_radius(p, d.to_map(p[None])[0]) == d.r0


# ----- W1b (a): where two drawn things run close, the softening follows the gap (the coordinator's of 18 Dec) ----------
def _close_pair(gap_m=0.1, apart_px=30.0, r0=1.0, hairpin=False):
    """Two ways 20 m long running ``gap_m`` apart (no shared node), the north one drawn ``apart_px`` further north than
    the warp draws it; with ``hairpin`` one way that runs east and turns back west ``gap_m`` north of itself, its two
    legs drawn ``apart_px`` apart on the map."""
    if hairpin:
        g = {"nodes": [{"id": "a", "x": 10.0, "y": 40.0}, {"id": "b", "x": 10.0, "y": 40.0 + gap_m}],
             "edges": [{"id": "e1", "u": "a", "v": "b", "kind": "walkway",
                        "polyline": [[10.0, 40.0], [30.0, 40.0], [30.0, 40.0 + gap_m], [10.0, 40.0 + gap_m]],
                        "length_m": 40.0 + gap_m}]}
        line = [_px(10, 40), _px(30, 40), [300.0, 400.0 - apart_px], [100.0, 400.0 - apart_px]]
        drawn = {"nodes": [{"id": "da", "gstar_node": "a", "uv": line[0]}, {"id": "db", "gstar_node": "b", "uv": line[-1]}],
                 "edges": [{"id": "L1", "u": "da", "v": "db", "gstar_edges": ["e1"], "polyline_px": line}]}
        return _sim_drawing(g, drawn, r0)
    g = {"nodes": [{"id": "a", "x": 10.0, "y": 40.0}, {"id": "b", "x": 30.0, "y": 40.0},
                   {"id": "c", "x": 10.0, "y": 40.0 + gap_m}, {"id": "d", "x": 30.0, "y": 40.0 + gap_m}],
         "edges": [{"id": "e1", "u": "a", "v": "b", "kind": "walkway", "polyline": [[10.0, 40.0], [30.0, 40.0]],
                    "length_m": 20.0},
                   {"id": "e2", "u": "c", "v": "d", "kind": "walkway",
                    "polyline": [[10.0, 40.0 + gap_m], [30.0, 40.0 + gap_m]], "length_m": 20.0}]}
    up = [[u, v - apart_px] for u, v in (_px(10, 40.0 + gap_m), _px(30, 40.0 + gap_m))]
    drawn = {"nodes": [{"id": "da", "gstar_node": "a", "uv": _px(10, 40)}, {"id": "db", "gstar_node": "b", "uv": _px(30, 40)},
                       {"id": "dc", "gstar_node": "c", "uv": up[0]}, {"id": "dd", "gstar_node": "d", "uv": up[1]}],
             "edges": [{"id": "L1", "u": "da", "v": "db", "gstar_edges": ["e1"], "polyline_px": [_px(10, 40), _px(30, 40)]},
                       {"id": "L2", "u": "dc", "v": "dd", "gstar_edges": ["e2"], "polyline_px": up}]}
    return _sim_drawing(g, drawn, r0)


def _uniform_told(d, P):
    """The sheet without the close stretches: every way sampled every h and softened by h (as before W1b (a))."""
    sh = d.sheet()
    h = sh["h"]
    X = np.vstack([w.P for w in sh["ways"].values()] + [d.hub_pins(n)[0] for n in d.merged])
    C = np.vstack([w.C for w in sh["ways"].values()] + [d.hub_pins(n)[1] for n in d.merged])
    P = np.asarray(P, float).reshape(-1, 2)
    D2 = ((P[:, None, :] - X[None]) ** 2).sum(-1) + h * h
    Wt = h / D2 ** 2
    return d.to_map(P) + (Wt @ C) / Wt.sum(1)[:, None]


def test_where_two_chains_run_close_and_are_drawn_apart_a_robot_on_either_is_told_on_its_line():
    """W1b (a): two ways 0.1 m apart indoors (h = r0 / 6 = 0.17 m, wider than the gap), the north one drawn 30 px off.
    With one softening h the two lines' corrections average and a robot on either way is told about 12 px off its
    line; the sheet softens there by a third of the gap (never below 1 cm) and samples as finely, so the told place
    lies within 3 px of each line at every point of its chain, also between the samples, and is finite exactly on a
    sample. The drawing says so (``built_with["softening"]``)."""
    d = _close_pair()
    sh = d.sheet()
    assert sh["close"] > 0 and float(np.sqrt(sh["e2"].min())) == pytest.approx(0.1 / 3.0, rel=0.05)
    for e in ("L1", "L2"):
        way = sh["ways"][e]
        s = np.r_[np.arange(0.0, way.L, 0.05), 0.5 * (way.pin_s[:-1] + way.pin_s[1:])]
        P = _at(way.chain, s)
        off = seg_dist(d.told_px(P), way.line)
        assert off.max() < 3.0, (e, float(off.max()))
        before = seg_dist(_uniform_told(d, P), way.line)
        assert np.median(before) > 5.0
    assert np.isfinite(d.told_px(sh["X"])).all() and np.isfinite(d.told_px(sh["X"] + 1e-12)).all()
    assert "a third of its gap" in d.built_with["softening"] and d.summary()["sheet_close"] == sh["close"]


def test_where_nothing_runs_close_the_sheet_is_the_same_sample_for_sample():
    """W1b (a) changes nothing where no drawn thing comes within 3 h of another (or where the sheet at h already tells
    those samples within 3 px of their lines): the sketches of these tests keep every sample, its weight and its
    softening, and tell the same place as the sheet with one softening, to 1e-9 px."""
    for d in (drawing(drawn_schematic()), _sim_drawing(*_hub(), 3.0), _close_pair(gap_m=0.6), drawing(drawn_subgraph())):
        sh = d.sheet()
        n = sum(len(w.P) for w in sh["ways"].values()) + sum(len(d.hub_pins(m)[0]) for m in d.merged)
        assert sh["close"] == 0 and len(sh["X"]) == n and np.all(sh["e2"] == sh["h"] ** 2)
        rng = np.random.default_rng(1)
        P = rng.uniform([5.0, 5.0], [95.0, 75.0], (400, 2))
        assert np.abs(d.told_px(P) - _uniform_told(d, P)).max() <= 1e-9


def test_the_inverse_reads_back_points_on_and_between_two_close_chains():
    """The level's frame on two close chains (softened to 3 cm there, the sheet changing 30 px over 0.1 m): from points
    on both chains and between them ``frac_to_world`` converges, without the true place, to a point the sheet tells
    within 0.05 px of the map point (it stepped 10 px and more off before the damped second pass); given the true place
    as P9 and the start check give it, it returns the ground itself (within ``P9_BACK_M``). (North of the pair the
    sheet folds, as a squeezed pair does (P7), so a map point there is also told from a second ground point.)"""
    from mapnav_eval.score import told_check
    d = _close_pair()
    W, H = d.size
    pts = [(x, y) for x in (12.0, 15.3, 20.0, 27.7) for y in (39.97, 40.0, 40.03, 40.05, 40.07, 40.1, 40.13)]
    for x, y in pts:
        t = d.told_px([[x, y]])[0]
        free = np.asarray(d.frac_to_world(t[0] / W, t[1] / H))
        assert np.hypot(*(d.told_px([free])[0] - t)) <= 0.05, (x, y, free)
        back = np.asarray(d.frac_to_world(t[0] / W, t[1] / H, near=(x, y)))
        assert np.hypot(*(d.told_px([back])[0] - t)) <= 0.05 and np.hypot(*(back - [x, y])) <= told_check.P9_BACK_M


def test_finer_samples_where_a_chain_turns_back_beside_itself_do_not_raise_the_forced_scale(monkeypatch):
    """A way that turns back 0.1 m beside itself (a hairpin, its legs drawn 30 px apart): the sheet samples it finely
    where its legs run close (its own way more than 6 h along it counts as another thing), and the forced scale
    (``told_check.Forced``) is the same as with the way's samples every h alone: the along-line scale is read on those,
    and pairs on one chain never count."""
    from mapnav_eval.score import drawing as drawing_mod
    from mapnav_eval.score import told_check
    d = _close_pair(hairpin=True)
    assert d.sheet()["close"] > 0
    P = np.array([[x, y] for x in (12.0, 20.0, 28.0, 29.5, 30.2) for y in (39.5, 40.05, 40.6)])
    F = told_check.Forced(d)(P)
    monkeypatch.setattr(drawing_mod, "CLOSE_OFF_PX", math.inf)
    plain = _close_pair(hairpin=True)
    assert plain.sheet()["close"] == 0
    F0 = told_check.Forced(plain)(P)
    assert np.allclose(F["F"], F0["F"], rtol=0.0, atol=1e-9) and list(F["by"]) == list(F0["by"])


# ----- P8 on one way, signed (Gemini's note 62, the coordinator's of 18 Dec), and P6's hub term -----------------------
def _bend(deg=58.0):
    """Indoors (r0 1 m): a way whose true line runs east 20 m and bends ``deg`` to the left, drawn as one straight line
    40 m east (its drawn direction never turns)."""
    a = math.radians(deg)
    end = [30.0 + 20.0 * math.cos(a), 40.0 + 20.0 * math.sin(a)]
    g = {"nodes": [{"id": "a", "x": 10.0, "y": 40.0}, {"id": "b", "x": end[0], "y": end[1]}],
         "edges": [{"id": "e1", "u": "a", "v": "b", "kind": "walkway", "polyline": [[10.0, 40.0], [30.0, 40.0], end],
                    "length_m": 40.0}]}
    drawn = {"nodes": [{"id": "da", "gstar_node": "a", "uv": _px(10, 40)}, {"id": "db", "gstar_node": "b", "uv": [500.0, 400.0]}],
             "edges": [{"id": "L1", "u": "da", "v": "db", "gstar_edges": ["e1"], "polyline_px": [_px(10, 40), [500.0, 400.0]]}]}
    return _sim_drawing(g, drawn, 1.0)


def test_a_level_finds_its_pin_by_any_of_its_area_s_names_and_every_pinned_level_is_found():
    """Gemini's audit of 1c2928e9: ``told_check --store`` and the one-level command name the area as the store's folder
    does (mlI24), the store test and the gate runs by its short name (I24). Each finds the same pin. Control: with the
    key built as before (the name as given), the folder's spelling finds no pin on any of the pinned levels."""
    from mapnav_eval.score import told_check
    assert len(told_check.PINNED) == 35
    for key in told_check.PINNED:
        area, level = key.split(" ")
        for name in (area, "ml" + area, "area_ml" + area):
            assert told_check.pinned_key(name, level) == key, (name, level)
            assert told_check.against_pinned({}, told_check.pinned_key(name, level))["pinned"] == key
        assert f"ml{area} {level}" not in told_check.PINNED                                  # control: the old key
    assert told_check.pinned_key(None, "L0") is None and told_check.pinned_key("", "L0") is None
    assert told_check.against_pinned({}, None)["pinned"] is None


def test_p2_and_p4_are_held_to_the_pin_within_one_rounding_step_and_a_missing_p2_fails():
    """Both sides are rounded to 0.01, so a level is worse only past one step: a value one step above its pin passes,
    two steps above fails, for each of P2's three numbers and for P4; one more P2 over 45 degrees fails; a check
    without P2, or with another count of numbers, on a level whose pin has P2 fails as missing (before, it was not
    compared). Control: the pin's own numbers pass."""
    from mapnav_eval.score import told_check
    key = "BUDAPEST1 L4"
    pin = told_check.PINNED[key]
    same = {"P2_deg": list(pin["P2_deg"]), "P2_over_45_count": pin["P2_over_45_count"],
            "P4_longest_still_m": pin["P4_longest_still_m"]}
    worse = lambda **change: told_check.against_pinned({**same, **change}, key)["pinned_worse"]
    assert worse() == []                                                                     # control
    for i in range(3):
        one, two = list(pin["P2_deg"]), list(pin["P2_deg"])
        one[i], two[i] = round(one[i] + 0.01, 2), round(two[i] + 0.02, 2)
        assert worse(P2_deg=one) == [] and worse(P2_deg=two) == ["P2 worse than a4ddde71"], i
    assert worse(P2_over_45_count=pin["P2_over_45_count"] + 1) == ["P2 worse than a4ddde71"]
    assert worse(P4_longest_still_m=round(pin["P4_longest_still_m"] + 0.01, 2)) == []
    assert worse(P4_longest_still_m=round(pin["P4_longest_still_m"] + 0.02, 2)) == ["P4 worse than a4ddde71"]
    for missing in (None, [], pin["P2_deg"][:2]):
        assert worse(P2_deg=missing) == ["P2 missing"], missing
    assert told_check.against_pinned({"P2_deg": None}, None)["pinned_worse"] == []           # no pin: not compared


def test_p8_on_one_way_the_told_turn_is_held_to_the_robots_turn_plus_the_ways_own_change_signed():
    """P8 (``told_check.p8_error``): |wrap180(told turn - robot's turn - dphi)| <= 45 deg, every turn in the map's
    heading convention (degrees clockwise on the map) and dphi the change of (drawn direction - true direction) at the
    robot's foot between the step's two feet, taken only where both feet are within r0 of one way alone, no tie, no hub
    within r0. A +58 deg bend (dphi = +58) with the reader turning +58 gives 0 and passes; the reader turning -58 gives
    116 and fails. On a way whose true line bends 58 deg left where its drawn line runs straight, a robot walking
    straight east 0.3 m inside the bend, whose foot jumps round the bend within one 0.2 m step, is told a turn of
    58 deg there: the raw error (the number without dphi, printed per level) counts it, the gate does not; a reader
    turning the other way fails."""
    from mapnav_eval.score import told_check
    assert told_check.p8_error(58.0, 0.0, 58.0) == 0.0 and told_check.p8_error(-58.0, 0.0, 58.0) == 116.0
    assert told_check.p8_error(10.0, -20.0) == 30.0 and told_check.p8_error(170.0, -170.0) == pytest.approx(20.0)
    d = _bend()
    n = 41
    walk = [["w", np.c_[np.linspace(26.0, 30.4, n), np.full(n, 40.3), np.zeros(n)]]]
    sets = {"on": np.array([[20.0, 40.0]])}
    out = told_check.sheet_gates(d, walk, None, "L4", sets=sets, cells={})
    assert out["P8_steps_on_one_way"] > 10 and out["P8_fail"] == 0, out["P8_worst"]
    assert out["P8_raw_over_share"] > 0.0 and out["P8_raw_over_most_on_one"][1] == "w"
    pose = d.pose

    def other_way(x, y, yaw):
        p = pose(x, y, yaw)
        return dict(p, heading_map_deg=(180.0 - p["heading_map_deg"]) % 360.0)     # its turns mirrored
    d.pose = other_way
    out = told_check.sheet_gates(d, walk, None, "L4", sets=sets, cells={})
    assert out["P8_fail"] >= 1 and max(w[2] for w in out["P8_worst"]) > 90.0, out["P8_worst"]


def test_p6s_forced_scale_takes_a_hubs_pin_and_a_leaving_lines_pin_within_3_r0_of_the_point(monkeypatch):
    """P6's forced scale (``told_check.Forced``; Gemini's note 62): at a point it also takes the pairs of a hub's pin
    and a pin of a line leaving that hub with both pins within 3 r0 of the point, local to it (no allowance from a
    pair farther off). The hub drawn as a point its lines start 40 px from: 6.5 m north of its middle (beyond the 2 r0
    the other pairs are read within) the forced scale takes its middle and a leaving line's first pin, 20 px/m; 12 m
    and more from every hub pin it takes none."""
    from mapnav_eval.score import told_check
    g, drawn = _hub()
    dot = np.asarray(_px(51.0, 41.0))
    starts = {"La": (dot + [-40.0, 0.0]).tolist(), "Lb": (dot + [40.0, 0.0]).tolist(), "Lc": (dot + [0.0, -40.0]).tolist()}
    for e in drawn["edges"]:
        line = e["polyline_px"]
        e["polyline_px"] = [line[0], starts[e["id"]]] if e["id"] == "La" else [starts[e["id"]], line[-1]]
    d = _sim_drawing(g, drawn, 3.0)
    assert d.rim("dh") == pytest.approx(40.0)
    F = told_check.Forced(d)
    p, far = np.array([[51.0, 47.5]]), np.array([[51.0, 53.0]])
    hub = np.flatnonzero(F.hub_of == "dh")
    lines = np.flatnonzero(np.isin(F.own.astype(str), ["La", "Lb", "Lc"]))
    want = 0.0
    for i in hub:
        for j in lines:
            if max(np.hypot(*(F.X[i] - p[0])), np.hypot(*(F.X[j] - p[0]))) <= 9.0:
                gw = float(np.hypot(*(F.X[i] - F.X[j])))
                if gw >= max(F.soft[i], F.soft[j]):
                    want = max(want, float(np.hypot(*(F.Pd[i] - F.Pd[j]))) / gw)
    got = F(p)
    assert want > 0.0 and got["F"][0] >= want - 1e-9
    monkeypatch.setattr(told_check, "P6_HUB_R0", 0.0)
    without = told_check.Forced(d)
    assert without(p)["F"][0] < want - 1e-6 and str(got["by"][0]).startswith("hub:dh")
    assert np.allclose(without(far)["F"], F(far)["F"])


# ----- P6's forced scale over the drawn things the told place reads from (the coordinator's of 18 Dec, W1's (i)) -----
def test_p6s_forced_scale_takes_the_ways_the_told_place_reads_from_where_none_lies_within_2_r0():
    """P6's forced scale (``told_check.Forced``; the coordinator's of 18 Dec after Gemini's note 66): midway between
    two ways 14 m apart outdoors (r0 3 m: none within 2 r0 of the point), the north one drawn 150 px further north than
    the warp draws it, the told place must stretch 290 px over 14 m somewhere between them. The first form saw the warp
    alone there (10 px per m) and called the sheet's stretch a jump (ratio over 3); the forced scale now takes the two
    ways, each carrying half of the told place's weight there, their pins nearest the point: 290 / 14 px per m, and the
    ratio is under 3. The dense ground and a walk across the gap pass; the first form's count is reported."""
    from mapnav_eval.score import told_check
    d = _close_pair(gap_m=14.0, apart_px=150.0, r0=3.0)
    F = told_check.Forced(d)
    p = np.array([[20.0, 47.0]])
    f = F(p)
    assert f["F_near"][0] < 10.5 and f["F"][0] == pytest.approx(290.0 / 14.0, rel=0.02), f
    assert "(heavy)" in str(f["by"][0])
    R = told_check._Ratios(d, F, p)
    R.fill([0])
    assert R.rn[0] > told_check.P6_C >= R.r[0], (R.rn, R.r)
    n = 141
    walk = [["w", np.c_[np.full(n, 20.0), np.linspace(40.0, 54.0, n), np.full(n, 90.0)]]]
    out = told_check.sheet_gates(d, walk, None, "L4")
    assert out["P6_fail"] == 0 and out["P6_open_over"] == 0 and out["P6_walk_steps_over"] == 0
    assert out["P6_open_over_first_form"] > 0 and out["P6_walk_steps_over_share_first_form"] > 0.0
    assert out["P6_bands"]["(2 r0, 4 r0]"]["over_first_form"] > 0 and out["P6_bands"]["(2 r0, 4 r0]"]["over"] == 0


def test_p6_holds_within_r0_of_every_pin_and_at_every_walk_step_and_reports_open_ground_apart():
    """P6's gate (the coordinator's of 18 Dec): on two ways 14 m apart (the north one drawn 20 px off), a told map
    with a cliff (60 px across y = 47 m) in open ground, more than r0 from every pin, is counted beside the gate (``P6_open_over``, by bands), not in ``P6_fail``; a walk across it
    is held (``P6_walk_steps_over``, with where); the same cliff within r0 of a way's pins is ``P6_fail``."""
    from mapnav_eval.score import told_check
    d = _close_pair(gap_m=14.0, apart_px=20.0, r0=3.0)
    assert not d.plain
    sheet = d._told_sheet
    n = 141
    walk = [["w", np.c_[np.full(n, 20.0), np.linspace(40.0, 54.0, n), np.full(n, 90.0)]]]

    def cliff_at(y0):
        def told(P):
            P = np.asarray(P, float).reshape(-1, 2)
            near = (np.abs(P[:, 0] - 20.0) < 2.0) & (np.abs(P[:, 1] - y0) < 2.0)
            return sheet(P) + np.where(near & (P[:, 1] > y0), 60.0, 0.0)[:, None] * np.array([1.0, 0.0])
        return told
    d.told_px = cliff_at(47.0)
    out = told_check.sheet_gates(d, walk, None, "L4")
    assert out["P6_fail"] == 0 and out["P6_open_over"] > 0 and out["P6_walk_steps_over"] > 0
    assert all(45.9 <= w[2] <= 50.1 for w in out["P6_walk_steps_over_where"]), out["P6_walk_steps_over_where"]
    d.told_px = cliff_at(41.0)
    out = told_check.sheet_gates(d, walk, None, "L4")
    assert out["P6_fail"] > 0


def test_the_sheet_is_the_blend_it_claims_its_corrections_change_at_most_p_d_over_d_min():
    """What the sheet is (not a P6 result; the coordinator's and Gemini's of 18 Dec): the told place less the warp's
    is a power-p blend of the pins' corrections, whose Jacobian is sum_i w_i (c_i - c_bar) grad(ln phi_i)^T (the
    weights' gradients sum to nothing against c_bar), so at most p D / d_min (``told_check.blend_bound``: D the
    weights' mean of |c_i - c_bar|, d_min the nearest pin's distance; the softening only lowers it). Checked by
    central differences at points round a hub and between two ways drawn apart."""
    from mapnav_eval.score import told_check
    g, drawn = _hub()
    rng = np.random.default_rng(3)
    for d, box in ((_sim_drawing(g, drawn, 3.0), (35.0, 65.0, 30.0, 55.0)),
                   (_close_pair(gap_m=14.0, apart_px=150.0, r0=3.0), (8.0, 32.0, 36.0, 58.0)),
                   (_close_pair(gap_m=0.1, apart_px=30.0, r0=1.0), (8.0, 32.0, 38.0, 42.0))):
        X = d.sheet()["X"]
        P = np.c_[rng.uniform(box[0], box[1], 200), rng.uniform(box[2], box[3], 200)]
        P = P[np.min(np.hypot(P[:, None, 0] - X[None, :, 0], P[:, None, 1] - X[None, :, 1]), axis=1) > 0.05]
        h = 1e-5

        def corr(Q):
            return d.told_px(Q) - d.to_map(Q)
        J = np.stack([(corr(P + [h, 0.0]) - corr(P - [h, 0.0])) / (2 * h),
                      (corr(P + [0.0, h]) - corr(P - [0.0, h])) / (2 * h)], axis=2)
        sv = np.linalg.svd(J, compute_uv=False)[:, 0]
        bound = told_check.blend_bound(d, P)
        assert np.all(sv <= bound * (1.0 + 1e-4) + 1e-3), float(np.max(sv - bound))
        assert np.max(sv / np.maximum(bound, 1e-9)) > 0.05       # not vacuous here: the corrections do change


def test_sheet_heading_blends_continuously_across_ring_validity_boundary_and_keeps_p3():
    """Request C(c): where ring r0 loses validity (its smallest clockwise angular step approaches 0 deg) while 2*r0
    points differently, a hard ring switch jumps discontinuously, whereas the margin-weighted ring blend transitions
    smoothly across the boundary and preserves strict clockwise -360 deg turn monotonicity (P3) at every point."""
    from mapnav_eval.score import drawing as dr
    d = _off_cross()
    p0 = np.array([30.0, 60.0])

    # Parameter s in [0, 1] moves p0 along x; at r = r0, a local angular pinch tightens as s increases past 0.5
    # (crossing validity at s ~ 0.5) while at r = 2*r0 the sheet rotates by +55 deg relative to r0.
    def make_told(amp):
        def told(Q):
            Q = np.asarray(Q, float).reshape(-1, 2)
            rel = Q - p0
            r = np.hypot(*rel.T)
            th = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360.0
            # Local pinch near r = r0: d(phi)/d(th) = 1 - amp * cos(th) drops below 0 when amp > 1
            ring_w = np.exp(-((r - d.r0) / (0.35 * d.r0)) ** 2)
            rot_2r = 55.0 * np.clip((r - d.r0) / d.r0, 0.0, 1.0)
            phi = th - (amp * 180.0 / math.pi) * np.sin(np.radians(th)) * ring_w + rot_2r
            return d.to_map(p0 + r[:, None] * np.c_[np.cos(np.radians(phi)), np.sin(np.radians(phi))])
        return told

    amps = np.linspace(0.60, 1.15, 221)
    hard_h, blend_h = [], []
    blended_seen = False
    for amp in amps:
        d.told_px = make_told(float(amp))
        t0 = d.told_px(p0[None])[0]
        rr = d.ring_radius(p0, t0) or 0.0
        hard_h.append(d.sheet_heading(p0, 90.0, t0, ring=rr))
        here = {"p": p0, "told": t0, "ring": None}
        hs = d._sheet_headings(here, dr.TURN_YAWS)
        steps = (np.diff(np.r_[hs, hs[:1]]) + 180.0) % 360.0 - 180.0
        assert np.all(steps < 0) and abs(float(steps.sum()) + 360.0) < 1e-6     # P3 holds at every blend weight
        if here["ring_stack"][2]:
            blended_seen = True
        blend_h.append(float(d._sheet_headings(here, [90.0])[0]))

    def max_jump(seq):
        return max(abs(((b - a + 180.0) % 360.0) - 180.0) for a, b in zip(seq[:-1], seq[1:]))

    assert blended_seen
    assert max_jump(hard_h) > 40.0        # old hard switch has an O(1) ~55 deg discontinuity
    assert max_jump(blend_h) < 2.0        # continuous ring blend shrinks cleanly as O(delta)

    # Fast path: when r0 is cleanly valid (pure warp), _sheet_headings matches single-ring r0 to float precision
    d.told_px = lambda Q: d.to_map(np.asarray(Q, float).reshape(-1, 2))
    t0 = d.told_px(p0[None])[0]
    here = {"p": p0, "told": t0, "ring": None}
    h_blend = float(d._sheet_headings(here, [37.5])[0])
    h_exact = d.sheet_heading(p0, 37.5, t0, ring=d.r0)
    assert here["ring_stack"][2] == []
    assert abs(((h_blend - h_exact + 180.0) % 360.0) - 180.0) < 1e-12


def test_sheet_heading_warp_fallback_uses_local_jacobian_and_matches_warp_pose():
    """When no sheet ring turns once round (all rings folded or collapsed), the warp fallback uses warp_headings
    (exact local triangle Jacobian on PiecewiseAffineWarp) instead of stepping r0, so even an exterior
    centroid-Voronoi bisector 0.01 m away preserves turn-in-place monotonicity (P3) and matches warp_pose."""
    from mapnav_eval.score import drawing as dr, warp_model
    from mapnav_eval.score.warp import world_to_map_from_eval_warp
    d = _off_cross()
    assert d.r0 >= 3.0
    cw = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [5.0, 10.0], [15.0, 10.0]])
    cp = np.array([[100.0, 200.0], [200.0, 200.0], [350.0, 240.0], [150.0, 100.0], [260.0, 100.0]])
    tri = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4]])
    d.warp = warp_model.PiecewiseAffineWarp(cp, cw, tri, level="L3", map_size_px=[500, 500])
    d.warp_pose = world_to_map_from_eval_warp(d.warp)
    p0 = np.array([9.99, -20.0])
    t0 = np.asarray(d.warp.world_to_map(p0), float)
    d.told_px = lambda Q: np.broadcast_to(t0, (len(np.asarray(Q, float).reshape(-1, 2)), 2)).copy()
    here = {"p": p0, "told": t0, "ring": None}
    hs = d._sheet_headings(here, dr.TURN_YAWS)
    steps = (np.diff(np.r_[hs, hs[:1]]) + 180.0) % 360.0 - 180.0
    assert here["ring"] == 0.0 and here["ring_stack"][0] is True
    assert np.all(steps < 0) and abs(float(steps.sum()) + 360.0) < 1e-6         # P3 holds across exterior bisector
    for yaw in (0.0, 45.0, 90.0, 180.0, 270.0):
        h_fb = float(d._sheet_headings(here, [yaw])[0])
        h_wp = d.warp_pose(float(p0[0]), float(p0[1]), yaw)["heading_map_deg"]
        h_dir = d.sheet_heading(p0, yaw, t0, ring=0.0)
        assert abs(((h_fb - h_wp + 180.0) % 360.0) - 180.0) < 1e-9
        assert abs(((h_dir - h_wp + 180.0) % 360.0) - 180.0) < 1e-9


# ----- a turn's pairs are chosen once (19 Dec 2026) -------------------------------------------------------------------


def _carry_one_heading_at_a_time(pairs, h):
    """``LevelDrawing.carry`` word for word as it stood until 19 Dec 2026, when every heading chose its pairs anew:
    the reference that ``kept_pairs`` and ``carry_kept`` are held to."""
    from mapnav_eval.score.drawing import ORDER_SLACK_DEG, SAME_DIRECTION_DEG, _wrap
    kept: list = []
    for a in sorted(pairs, key=lambda r: (r[2], r[3])):
        if any(min((a[0] - k[0]) % 360.0, (k[0] - a[0]) % 360.0) < SAME_DIRECTION_DEG for k in kept):
            continue
        trial = sorted(kept + [a])
        n = len(trial)
        if n >= 2:
            gm = [(trial[(i + 1) % n][1] - trial[i][1]) % 360.0 for i in range(n)]
            gw = [((trial[(i + 1) % n][0] - trial[i][0]) % 360.0) or 360.0 for i in range(n)]
            if (n >= 3 and abs(sum(gm) - 360.0) > 1e-6) or min(gm) <= 1e-9 or \
                    any(abs(x - y) > ORDER_SLACK_DEG for x, y in zip(gm, gw)):
                continue
        kept = trial
    if not kept:
        return None
    if len(kept) == 1:
        return _wrap(kept[0][1] + (h - kept[0][0]))
    n = len(kept)
    back = [(h - k[0]) % 360.0 for k in kept]
    i = min(range(n), key=lambda j: back[j])
    a, b = kept[i], kept[(i + 1) % n]
    gap = (b[0] - a[0]) % 360.0 or 360.0
    return _wrap(a[1] + min(back[i], gap) / gap * ((b[1] - a[1]) % 360.0))


def _variant_heading_one_at_a_time(v, yaw):
    """``LevelDrawing._variant_heading`` as it stood until 19 Dec 2026, on the reference above."""
    from mapnav_eval.score.drawing import _lift_blend, _wrap
    hq = _wrap(-float(yaw))
    h = _carry_one_heading_at_a_time(v["base"], hq) if v["base"] else None
    for (w, ps), (H, Hb) in zip(v["steps"], v["H"]):
        hb = _carry_one_heading_at_a_time(ps, hq)
        if h is None or hb is None or any(x is None for x in H) or any(x is None for x in Hb):
            h = hb if hb is not None else h
        else:
            h = _lift_blend(h, hb, w, H, Hb, yaw)
    return h


def test_the_pairs_kept_do_not_depend_on_the_heading_and_carry_is_the_number_it_was_bit_for_bit():
    """The pairs a heading is carried between are chosen without the heading, so they are chosen once and read for
    every heading: the number of choosing them anew each time, bit for bit, on lists whose pairs repeat a direction,
    break the world's order, tie in distance, or are one or none; and reading them changes nothing in them."""
    from mapnav_eval.score.drawing import TURN_YAWS, _wrap
    rng = np.random.default_rng(20261219)
    sizes, dropped = set(), 0
    for _ in range(400):
        twist, pairs = float(rng.uniform(0.0, 360.0)), []
        for k in range(int(rng.integers(0, 16))):
            world = float(rng.uniform(0.0, 360.0))
            if pairs and rng.random() < 0.15:                      # nearly another pair's direction
                world = (pairs[int(rng.integers(len(pairs)))][0] + float(rng.uniform(-1.5, 1.5))) % 360.0
            spread = 200.0 if rng.random() < 0.15 else 25.0        # some drawn far from the world's order
            drawn = (world + twist + float(rng.uniform(-spread, spread))) % 360.0
            dist = round(float(rng.uniform(0.0, 6.0)), 1 if rng.random() < 0.3 else 6)      # some at one distance
            pairs.append((world, drawn, dist, f"0 e{k:02d}{'+' if k % 2 else '-'}", f"line e{k // 2:02d}"))
        kept = LevelDrawing.kept_pairs(pairs)
        as_chosen = [tuple(q) for q in kept]
        sizes.add(len(kept))
        dropped += len(pairs) - len(kept)
        for h in [_wrap(-float(y)) for y in TURN_YAWS] + [float(x) for x in rng.uniform(0.0, 360.0, 8)]:
            want = _carry_one_heading_at_a_time(pairs, h)
            assert LevelDrawing.carry_kept(kept, h) == want and LevelDrawing.carry(pairs, h) == want
        assert [tuple(q) for q in kept] == as_chosen               # read, not changed
    assert {0, 1, 2, 3, 4, 5} <= sizes and dropped >= 500          # every kind of list was among them


@pytest.mark.parametrize("swapped", [False, True])
def test_a_place_chooses_its_pairs_once_for_every_heading_asked_there_and_tells_what_it_told(swapped, monkeypatch):
    """Round the hub, where farther lines fade in and two lie about as near: the base's pairs and each step's are
    chosen once at a place, however many headings are asked there (until 19 Dec 2026 once for each of a turn's 72
    headings, and again for every heading asked); each turn table and each heading is what one heading at a time
    gives, bit for bit."""
    from mapnav_eval.score.drawing import TURN_YAWS, _wrap
    d = drawing(drawn_schematic(swapped))
    chosen, calls = LevelDrawing.kept_pairs, []
    monkeypatch.setattr(LevelDrawing, "kept_pairs", staticmethod(lambda pairs: calls.append(1) or chosen(pairs)))
    seen = {"places": 0, "two steps": 0, "tie": 0, "hub": 0}
    for x in np.arange(30.0, 47.0, 1.0):
        for y in np.arange(32.0, 47.0, 1.0):
            del calls[:]
            d.pose(float(x), float(y), 10.0)
            here = d._here
            if "variant" not in here:              # no line or hub within 2 r0: the sheet alone tells the heading
                assert not calls
                continue
            variants = [here["variant"]] + ([here["tie"][1]] if here["tie"] is not None else [])
            lists = 1 + len(here["variant"]["steps"])      # the base's and each step's; twice where two lie as near
            assert len(calls) in (lists, 2 * lists)        # (the other order's lists, also where it is then not used)
            for v in variants:
                assert v["kept"] == [chosen(ps) for ps in [v["base"]] + [ps for _, ps in v["steps"]]]
                turn = [_carry_one_heading_at_a_time(v["base"], _wrap(-a)) if v["base"] else None for a in TURN_YAWS]
                assert (v["H"][0][0] if v["steps"] else v["Hfull"]) == turn
                for (_, ps), (_, Hb) in zip(v["steps"], v["H"]):
                    assert Hb == [_carry_one_heading_at_a_time(ps, _wrap(-a)) for a in TURN_YAWS]
                for yaw in (0.0, 10.0, 123.4, 180.0, 271.0, 359.9):
                    assert d._variant_heading(v, yaw) == _variant_heading_one_at_a_time(v, yaw)
            del calls[:]
            for yaw in (0.0, 45.0, 123.4, 180.0, 271.0, 359.9):
                d.pose(float(x), float(y), yaw)
            assert not calls                       # six more headings at the place chose nothing anew
            seen["places"] += 1
            seen["two steps"] += len(here["variant"]["steps"]) >= 2
            seen["tie"] += here["tie"] is not None
            seen["hub"] += len(here["variant"]["base"]) >= 5
    assert seen["places"] >= 150 and min(seen["two steps"], seen["tie"], seen["hub"]) >= 5, seen
