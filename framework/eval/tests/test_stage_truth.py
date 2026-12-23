"""map2world's own truth on a stage (P26, principle T; ``mapnav_eval.stage_truth``), numpy only: the geometry product,
the raster, the walkable field of a capsule body (O73's step, slope, room and radius rules) and the walk length L*,
with its stated error bound; the box world's truth (``sim.world.plan_truth``) agrees with it within that bound. The
stage extraction from real USD (pxr) is ``test_stage_truth_extract.py``."""
import math

import numpy as np
import pytest

from mapnav_eval.sim import world as W
from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
from mapnav_eval.sim.carrier.carrier import Carrier
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.course import WIDTH_M, _ramp
from mapnav_eval.stage_truth import field as F
from mapnav_eval.stage_truth import geometry as G
from mapnav_eval.stage_truth import query as Q
from mapnav_eval.stage_truth import raster as R

POINT = load_config(DEFAULT_CONFIG)["params"]                    # O73's carrier: r 0.15, h 0.45, steps 0.35 / 0.345
CARRIER = {k: getattr(POINT, k) for k in F.USED}
FLAT = dict(CARRIER, max_step_up_m=0.199, max_step_down_m=0.199, clearance_m=0.0)   # the box world's 0.2 m rule


def solid_triangles(s: Solid) -> np.ndarray:
    """A box world solid (pitched about its y, then turned about z) as triangles."""
    hx, hy, hz = s.half
    t = G.box_triangles((-hx, -hy, -hz), (hx, hy, hz)).reshape(-1, 3)
    p, y = math.radians(getattr(s, "pitch_deg", 0.0)), math.radians(getattr(s, "yaw_deg", 0.0))
    ry = np.array([[math.cos(p), 0, -math.sin(p)], [0, 1, 0], [math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return (t @ ry.T @ rz.T + np.asarray(s.center)).reshape(-1, 3, 3)


def solids_product(solids, region, band=(-0.5, 3.0)) -> G.GeometryProduct:
    """The box world (its ground plane at z 0 and its solids) as a product."""
    ground = G.from_boxes([], region, band=band)
    tris = [ground.triangles] + [solid_triangles(s) for s in solids]
    owner = np.concatenate([np.zeros(2, np.int32)] + [np.full(12, k + 1, np.int32) for k in range(len(solids))])
    owners = ground.owners + [{"path": s.name, "type": "Cube", "approximation": "box"} for s in solids]
    return G.GeometryProduct(np.concatenate(tris), owner, owners, dict(ground.provenance, source="box world solids"))


def reach(product, carrier, start, goal, **kw):
    return Q.truth(product, carrier, start, {"point": goal, "radius_m": 0.0}, **kw)


# ------------------------------------------------------------------------------------------------ the product
def test_a_product_saves_and_loads_by_its_content_digest(tmp_path):
    p = G.from_boxes([(1, 2, 1, 2, 0, 1)], (0, 3, 0, 3))
    back = G.load(p.save(tmp_path / "g.npz"))
    assert back.digest == p.digest and np.array_equal(back.triangles, p.triangles) and back.owners == p.owners
    moved = G.from_boxes([(1, 2, 1, 2.01, 0, 1)], (0, 3, 0, 3))
    assert moved.digest != p.digest


def test_a_product_edited_after_it_was_made_is_refused(tmp_path):
    p = G.from_boxes([(1, 2, 1, 2, 0, 1)], (0, 3, 0, 3))
    path = p.save(tmp_path / "g.npz")
    with np.load(path) as z:
        tri, own, meta = z["triangles"].copy(), z["owner"], z["meta"]
    tri[2, 0, 2] += 0.5                                          # a box raised, the digest left as it was
    np.savez(path, triangles=tri, owner=own, meta=meta)
    with pytest.raises(G.GeometryError, match="STAGE_GEOMETRY_BAD: content sha256"):
        G.load(path)


def test_a_product_with_a_bad_part_is_refused():
    with pytest.raises(G.GeometryError, match="not finite"):
        G.GeometryProduct(np.full((1, 3, 3), np.nan), np.zeros(1), [{"path": "a"}],
                          {"source": "x", "region_xy": [0, 1, 0, 1], "band_z": [0, 1]})
    with pytest.raises(G.GeometryError, match="outside the owners"):
        G.GeometryProduct(np.zeros((1, 3, 3)), np.ones(1), [{"path": "a"}],
                          {"source": "x", "region_xy": [0, 1, 0, 1], "band_z": [0, 1]})


def test_round_shapes_are_drawn_around_the_true_shape():
    for tri, r in ((G.cylinder_triangles(0.5, 1.0, "X"), 0.5), (G.sphere_triangles(0.4), 0.4),
                   (G.capsule_triangles(0.3, 1.0, "Y"), 0.3)):
        pts = tri.reshape(-1, 3)
        # every face's plane lies at or outside the true surface: the polygon's inradius is at least the radius
        assert np.abs(pts).max() <= (r + 0.5 + 0.3) / math.cos(math.pi / G.ROUND_SIDES) ** 2 + 1e-9
    cyl = G.cylinder_triangles(0.5, 1.0, "Z")
    s = R.rasterize(cyl, (-1, 1, -1, 1), (-1, 1), 0.05)
    _, top, _ = s.layers()
    ii, jj = np.meshgrid(np.arange(40), np.arange(40))
    cx, cy = -1 + (ii + 0.5) * 0.05, -1 + (jj + 0.5) * 0.05
    assert np.isfinite(top[0][np.hypot(cx, cy) <= 0.5 - 0.04]).all()        # the whole disc is covered
    assert axis_extent(G.cylinder_triangles(0.1, 2.0, "X")) == pytest.approx((2.0, 0.2, 0.2), rel=0.01)


def axis_extent(tri):
    pts = tri.reshape(-1, 3)
    return tuple(pts.max(axis=0) - pts.min(axis=0))


def test_a_convex_hull_holds_its_points_and_fills_a_concave_shape():
    l_shape = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [1, 2, 0], [0, 2, 0]], float)
    pts = np.concatenate([l_shape, l_shape + [0, 0, 1]])
    hull = G.convex_hull_triangles(pts)
    s = R.rasterize(hull, (0, 2, 0, 2), (-1, 2), 0.1)
    _, top, _ = s.layers()
    assert np.nanmax(top) == pytest.approx(1.0)
    assert np.isfinite(top[0, 15, 15])                          # (1.55, 1.55): inside the hull, outside the L
    assert len(G.convex_hull_triangles(np.zeros((5, 3)))) == 0


# ------------------------------------------------------------------------------------------------ the raster
def test_the_raster_finds_the_exact_heights_of_a_slope_cell_by_cell():
    tri = np.array([[[0, 0, 0], [3, 0, 3], [0, 3, 0]]], float)              # z = x over x + y <= 3
    s = R.rasterize(tri, (0, 3, 0, 3), (-1, 4), 1.0)
    bot, top, nz = s.layers()
    assert top[0, 0].tolist() == [1, 2, 3] and bot[0, 0].tolist() == [0, 1, 2]
    assert np.isnan(top[0, 2, 2])                                # x + y >= 4 there: no part of the triangle
    assert nz[0, 0, 0] == pytest.approx(math.cos(math.radians(45)))


def test_the_band_cuts_what_lies_above_and_below_it():
    p = G.from_boxes([(1, 2, 1, 2, 0, 5.0)], (0, 3, 0, 3), band=(-0.5, 2.0))
    s = R.rasterize(p.triangles, p.region, p.band, 0.5)
    _, top, _ = s.layers()
    assert np.nanmax(top) == pytest.approx(2.0)                  # the wall stops at the band, not at its 5 m top


def test_a_huge_ground_triangle_is_cut_to_the_floor_and_not_into_millions_of_pieces():
    ground = np.array([[[-2500, -2500, 0], [2500, -2500, 0], [0, 2500, 0]]], float)
    s = R.rasterize(ground, (0, 10, 0, 10), (-1, 1), 0.05)
    assert len(s.col) == 200 * 200 and s.pairs < 3 * 200 * 200


# ------------------------------------------------------------------------------------------------ the body and the cell
def test_the_cell_rule_and_the_bodies_it_refuses():
    assert F.cell_for(F.Body.from_carrier(CARRIER)) == 0.05
    jackal = dict(radius_m=0.215, height_m=0.40, max_step_up_m=0.05, max_step_down_m=0.05, max_slope_deg=25.0)
    assert F.cell_for(F.Body.from_carrier(jackal)) == 0.025      # half its 5 cm step
    nova = dict(jackal, radius_m=0.28, height_m=0.8, max_step_up_m=0.02, max_step_down_m=0.02, max_slope_deg=10.0)
    assert F.cell_for(F.Body.from_carrier(nova)) == 0.01
    jetbot = dict(jackal, radius_m=0.065, height_m=0.15, max_step_up_m=0.012, max_step_down_m=0.012, max_slope_deg=10.0)
    with pytest.raises(F.FieldError, match="^BODY_TOO_FINE"):
        F.cell_for(F.Body.from_carrier(jetbot))
    p = G.from_boxes([], (0, 2, 0, 2))
    with pytest.raises(F.FieldError, match="^BODY_TOO_FINE"):
        Q.walkable_field(p, CARRIER, cell_m=0.1)                 # coarser than its rule allows


def test_a_carrier_config_is_read_whole_or_by_its_params_and_a_missing_number_is_refused():
    doc = {"schema": F.CARRIER_SCHEMA, "params": dict(POINT.as_dict())}
    assert F.Body.from_carrier(doc) == F.Body.from_carrier(CARRIER)
    with pytest.raises(F.FieldError, match="lacks"):
        F.Body.from_carrier({k: v for k, v in CARRIER.items() if k != "max_slope_deg"})
    with pytest.raises(F.FieldError, match="not a mapnav_harness.carrier/1"):
        F.Body.from_carrier({"schema": "x", "params": CARRIER})


def test_the_field_refuses_a_grid_too_large(monkeypatch):
    monkeypatch.setattr(F, "MAX_COLUMNS", 100)
    with pytest.raises(F.FieldError, match="^FIELD_TOO_LARGE"):
        Q.walkable_field(G.from_boxes([], (0, 5, 0, 5)), CARRIER)


# ------------------------------------------------------------------------------------------------ L* and its bound
def test_in_the_open_l_star_lies_within_the_stated_bound_of_the_straight_line():
    p = G.from_boxes([], (0, 12, 0, 12))
    wf = Q.walkable_field(p, CARRIER)
    c = wf.grid.cell_m
    rng = np.random.default_rng(3)
    start = (2.0, 2.0)
    dist = wf.distances(wf.node_at(*start))
    worst = 0.0
    for _ in range(60):
        g = rng.uniform(1.0, 11.0, 2)
        node = wf.node_at(*g)
        line = math.hypot(g[0] - start[0], g[1] - start[1])
        got = float(dist[node])
        assert line - 2 * c <= got <= F.METRIC_RATIO * line + 2 * c
        worst = max(worst, got / max(line, 1e-9))
    assert worst > 1.01                                          # the metric's error is real, not a 1.0 stand-in


def test_around_a_wall_l_star_lies_between_the_continuous_walks_at_r_plus_and_minus_delta():
    wall = (3.03, 3.43, -5.0, 3.03, 0.0, 1.5)                   # a wall from the floor's edge: one way round it
    p = G.from_boxes([wall], (0, 7, -5, 6))
    r = Q.truth(p, FLAT, [1.0, 1.0], {"point": [5.5, 1.0], "radius_m": 0.0})
    c = 0.05
    delta = c / math.sqrt(2)

    def walk(rho):                                              # tangent, arc around both corners, tangent
        a, b = np.array([1.0, 1.0]), np.array([5.5, 1.0])
        c1, c2 = np.array([wall[0], wall[3]]), np.array([wall[1], wall[3]])
        def leg(p, q):
            d = np.linalg.norm(q - p)
            return math.sqrt(max(d * d - rho * rho, 0))
        return leg(a, c1) + (wall[1] - wall[0]) + leg(c2, b) + rho * math.pi / 2 * 0.9
    lo, hi = walk(0.15 - delta) - 2 * c - 0.1, F.METRIC_RATIO * walk(0.15 + delta + c) + 2 * c + 0.1
    assert r["reachable"] and lo <= r["l_star_m"] <= hi
    assert r["provenance"]["error_bound"]["delta_m"] == pytest.approx(delta, abs=1e-6)


def test_the_path_is_a_chain_of_moves_whose_length_is_l_star():
    p = G.from_boxes([(2.03, 2.43, -1.03, 3.03, 0, 1.5)], (0, 5, -2, 4))
    r = Q.truth(p, CARRIER, [1, 1], {"point": [4, 1], "radius_m": 0})
    pts = np.array(r["path"])
    steps = np.hypot(*np.diff(pts[:, :2], axis=0).T)
    c = r["provenance"]["cell_m"]
    assert np.all(steps <= c * math.sqrt(5) + 1e-6)
    assert steps.sum() == pytest.approx(r["l_star_m"], abs=1e-3)


# ------------------------------------------------------------------------------------------------ the box world
def _random_world(rng):
    boxes = []
    for _ in range(int(rng.integers(3, 9))):
        x, y = rng.uniform(1.5, 8.5, 2)
        w, h = rng.uniform(0.2, 2.5, 2)
        boxes.append((round(x, 3) + 0.013, round(x + w, 3) + 0.013, round(y, 3) + 0.017, round(y + h, 3) + 0.017,
                      0.0, float(rng.choice([0.5, 1.2, 2.0]))))
    return boxes


def _blocked(boxes, p, r):
    return any(math.hypot(p[0] - min(max(p[0], b[0]), b[1]), p[1] - min(max(p[1], b[2]), b[3])) < r + 0.15
               for b in boxes)


def test_on_box_worlds_the_stage_truth_agrees_with_the_box_worlds_truth_within_both_bounds():
    """``plan_truth`` (8 directions, 0.1 m cells, disc inflation of every box 0.2 m or higher) and the stage truth
    (16 directions, the body's cell, the capsule over the boxes' triangles) answer the same question on the same
    boxes: the same reachability, and lengths within the sum of their two discretisation bounds."""
    rng = np.random.default_rng(20261109)
    bounds = (0.0, 10.0, 0.0, 10.0)
    checked = 0
    for trial in range(12):
        boxes = _random_world(rng)
        start, goal = (0.6, 0.6), (9.4, 9.4)
        if _blocked(boxes, start, 0.15) or _blocked(boxes, goal, 0.15):
            continue
        old = W.plan_truth(W.base_rung(), boxes, start, goal, radius_m=0.15, bounds=bounds)
        new = Q.truth(G.from_boxes(boxes, bounds), FLAT, start, {"point": goal, "radius_m": 0.0}, with_path=False)
        tight = _narrowest_gap_near(boxes, 0.30, 0.15)
        if tight:
            continue                                             # a gap within both cells of 2 r: either answer holds
        assert new["reachable"] == old["reachable"], (trial, boxes)
        if old["reachable"]:
            lo = old["ref_length_m"] / 1.0824 - 2 * (0.1 + 0.05) - 0.1
            hi = F.METRIC_RATIO * old["ref_length_m"] + 2 * (0.1 + 0.05) + 0.1
            assert lo <= new["l_star_m"] <= hi, (trial, old["ref_length_m"], new["l_star_m"])
        checked += 1
    assert checked >= 6


def _narrowest_gap_near(boxes, width, tol):
    """True when two boxes leave a gap within ``tol`` of ``width`` (the body's diameter)."""
    for a in boxes:
        for b in boxes:
            if a is b:
                continue
            dx = max(b[0] - a[1], a[0] - b[1], 0.0)
            dy = max(b[2] - a[3], a[2] - b[3], 0.0)
            if abs(math.hypot(dx, dy) - width) <= tol:
                return True
    return False


def test_a_wall_across_the_floor_cuts_the_goal_off_and_a_gap_wider_than_the_body_opens_it():
    full = (4.0, 4.4, 0.0, 6.0, 0.0, 2.0)
    p = G.from_boxes([full], (0, 8, 0, 6))
    assert not reach(p, CARRIER, [1, 3], [7, 3])["reachable"]
    # a door narrower than 2 (R - delta) is closed, one wider than 2 (R + delta + cell / 2) open (the stated bound)
    for gap, open_ in ((0.22, False), (0.46, True)):
        lo = (4.0, 4.4, 0.0, 3.0 - gap / 2, 0.0, 2.0)
        hi = (4.0, 4.4, 3.0 + gap / 2, 6.0, 0.0, 2.0)
        r = reach(G.from_boxes([lo, hi], (0, 8, 0, 6)), CARRIER, [1, 3], [7, 3])
        assert r["reachable"] is open_, gap


# ------------------------------------------------------------------------------------------------ O73's rules
def _walks_across(solids, x_to=4.0, y=0.0, params=POINT):
    """Whether O73's mover (the CPU carrier) walks from x = 0 to ``x_to`` along y on these solids."""
    c = Carrier(params, BoxWorld(list(solids)))
    c.place(0.0, y, 0.0, 0.0)
    for _ in range(int(6 * x_to / 0.5 / 0.02)):
        c.step(0.5, 0.0, 0.0, 0.02)
        if c.pose.x >= x_to:
            return True
    return False


@pytest.mark.parametrize("rise", [0.20, 0.33, 0.36, 0.45])
def test_a_riser_is_walked_up_by_the_truth_exactly_when_the_mover_walks_it(rise):
    riser = Solid("riser", (3.0, 0.0, rise / 2), (1.0, 3.0, rise / 2))   # from x = 2 to 4, 6 m wide
    region = (-1.0, 5.0, -3.0, 3.0)
    mover = _walks_across([riser], x_to=3.0)
    truth = reach(solids_product([riser], region), CARRIER, [0.0, 0.0], [3.0, 0.0])["reachable"]
    assert truth == mover == (rise <= POINT.max_step_down_m)


@pytest.mark.parametrize("drop", [0.30, 0.40])
def test_a_ledge_is_walked_down_exactly_when_it_is_within_the_step_down(drop):
    deck = Solid("deck", (0.5, 0.0, drop / 2), (2.5, 3.0, drop / 2))     # from x = -2 to 3; floor beyond
    region = (-1.5, 5.0, -3.0, 3.0)
    p = solids_product([deck], region)
    r = Q.truth(p, CARRIER, [0.0, 0.0, drop], {"point": [4.2, 0.0], "radius_m": 0.0})
    assert r["reachable"] is (drop <= POINT.max_step_down_m)


@pytest.mark.parametrize("rise", [0.15, 0.25])
def test_with_a_shorter_step_down_the_ray_under_the_centre_limits_a_riser_walked_up(rise):
    """O73: the landing's ray looks one step down, so a riser is walked up only within the step down, even under a
    higher step up; the truth's support rule and the mover agree."""
    params = POINT.__class__(**{**POINT.as_dict(), "max_step_down_m": 0.2})
    carrier = dict(CARRIER, max_step_down_m=0.2)
    riser = Solid("riser", (3.0, 0.0, rise / 2), (1.0, 3.0, rise / 2))
    mover = _walks_across([riser], x_to=3.0, params=params)
    truth = reach(solids_product([riser], (-1.0, 5.0, -3.0, 3.0)), carrier, [0.0, 0.0], [3.0, 0.0])["reachable"]
    assert truth == mover == (rise <= 0.2)


def test_a_low_ceiling_blocks_a_body_taller_than_its_room_and_not_a_lower_one():
    for under, open_ in ((0.40, False), (0.50, True)):
        beam = (3.0, 3.6, 0.0, 6.0, under, under + 0.3)          # a beam across the floor, ``under`` above it
        r = reach(G.from_boxes([beam], (0, 7, 0, 6)), CARRIER, [1, 3], [6, 3])
        assert r["reachable"] is open_, under


def _ramp_world(deg, rise):
    """A deck from x -3 to 0 with its top at ``rise``, and a ramp of ``deg`` degrees from its edge down to the floor,
    both the lane's width (the region is no wider, so no way leads round the ramp)."""
    deck = Solid("deck", (-1.5, 0.0, rise / 2), (1.5, WIDTH_M / 2, rise / 2))
    return [deck, _ramp("ramp", 0.0, rise, -rise, deg)]


def _mover_reaches(solids, params, x0, h0, vx, x_to):
    c = Carrier(params, BoxWorld(list(solids)))
    c.place(x0, 0.0, 0.0, h0)
    for _ in range(4000):
        c.step(vx, 0.0, 0.0, 0.02)
        if (c.pose.x - x_to) * (1 if vx > 0 else -1) >= 0:
            return True
        if c.refusal:
            return False
    return False


GO2_LIKE = dict(radius_m=0.155, height_m=0.62, base_height_m=0.3, max_step_up_m=0.16, max_step_down_m=0.16,
                max_slope_deg=30.0, clearance_m=0.01)


@pytest.mark.parametrize("params,deg,rise", [(POINT.as_dict(), 40.0, 1.0), (POINT.as_dict(), 60.0, 1.0),
                                             (POINT.as_dict(), 60.0, 0.25), (GO2_LIKE, 35.0, 0.5),
                                             (dict(POINT.as_dict(), max_slope_deg=30.0), 40.0, 0.3),
                                             (GO2_LIKE, 25.0, 0.5)])
def test_a_slope_beyond_the_limit_is_walked_neither_up_nor_down_past_a_step_as_the_mover_refuses_it(params, deg, rise):
    """O73's mover refuses ``too_steep`` once it has risen more than a step up or fallen more than a step down on a
    steep surface from the last walkable height: a long steep ramp is walked neither way, a short one both ways, a
    ramp under the limit both ways. The truth agrees with the mover, each way."""
    mover = POINT.__class__(**{k: v for k, v in params.items() if k in POINT.as_dict()} | {
        k: POINT.as_dict()[k] for k in POINT.as_dict() if k not in params})
    carrier = {k: params[k] for k in F.USED}
    solids = _ramp_world(deg, rise)
    product = solids_product(solids, (-3.0, 5.0, -WIDTH_M / 2, WIDTH_M / 2), band=(-0.5, rise + 2.5))
    down_m = _mover_reaches(solids, mover, -1.0, rise, 0.5, 3.0)
    up_m = _mover_reaches(solids, mover, 3.0, 0.0, -0.5, -1.0)
    down_t = Q.truth(product, carrier, [-1.0, 0.0, rise], {"point": [3.0, 0.0], "radius_m": 0.0}, with_path=False)
    on_deck = {"point": [-1.0, 0.0], "radius_m": 0.0, "z_range": [rise - 0.1, rise + 0.1]}   # not the floor under it
    up_t = Q.truth(product, carrier, [3.0, 0.0, 0.0], on_deck, with_path=False)
    steep = deg > params["max_slope_deg"]
    long_ = rise > min(params["max_step_up_m"], params["max_step_down_m"])
    assert down_t["reachable"] == down_m == (not (steep and long_))
    assert up_t["reachable"] == up_m == (not (steep and long_))


def test_under_a_table_and_on_a_deck_are_two_levels_of_one_cell():
    deck = [(3.0, 6.0, 0.0, 4.0, 0.9, 1.0)]                     # a deck 0.9-1.0 m over the floor, room under it
    stair = [(1.8 + 0.3 * k, 2.1 + 0.3 * k, 0.0, 4.0, 0.0, 0.25 * (k + 1)) for k in range(4)]   # 4 risers of 0.25
    p = G.from_boxes(deck + stair, (-1, 8, -1, 5))
    wf = Q.walkable_field(p, CARRIER)
    with pytest.raises(F.FieldError, match="TRUTH_AMBIGUOUS_LEVEL"):
        wf.node_at(4.5, 2.0)
    under = Q.answer(wf, [0.0, 2.0, 0.0], {"point": [4.5, 2.0], "radius_m": 0, "z_range": [-0.1, 0.1]})
    on = Q.answer(wf, [0.0, 2.0, 0.0], {"point": [4.5, 2.0], "radius_m": 0, "z_range": [0.9, 1.1]})
    assert under["reachable"] and on["reachable"]
    assert on["path"][-1][2] == pytest.approx(1.0) and under["path"][-1][2] == pytest.approx(0.0)
    assert max(z for _, _, z in on["path"]) == pytest.approx(1.0)
    # the floor ends where the deck begins, so the deck's cells hold the deck alone: still no step up to it
    floor = [(-1.0, 3.0, -1.0, 5.0, -0.1, 0.0)]
    no_stair = Q.walkable_field(G.from_boxes(deck + floor, (-1, 8, -1, 5), ground_z=None), CARRIER)
    up = Q.answer(no_stair, [0.0, 2.0, 0.0], {"point": [4.5, 2.0], "radius_m": 0, "z_range": [0.9, 1.1]})
    assert up["goal_nodes"] > 0 and not up["reachable"]


def test_a_surface_whose_room_reaches_above_the_band_is_no_place_to_stand():
    """The next storey's floor at the band's top: nothing above it was extracted, so it is not standable."""
    upper = [(4.0, 8.0, 0.0, 4.0, 2.7, 3.0)]                    # a slab whose top is the band's top
    p = G.from_boxes(upper, (0, 8, 0, 4), band=(-0.5, 3.0))
    wf = Q.walkable_field(p, CARRIER)
    lv = wf.level[:, 40, 120]
    assert not np.any(np.isfinite(lv) & (lv > 2.5)) and np.any(np.isclose(lv, 0.0))   # the floor under it stays
    roomy = Q.walkable_field(G.from_boxes(upper, (0, 8, 0, 4), band=(-0.5, 4.0)), CARRIER)
    assert np.isclose(np.nanmax(roomy.level[:, 40, 120]), 3.0)


def test_a_start_the_body_cannot_stand_at_is_refused_and_an_empty_goal_zone_is_unreachable():
    p = G.from_boxes([(2, 4, 0, 6, 0, 2)], (0, 6, 0, 6))
    with pytest.raises(F.FieldError, match="TRUTH_START_NOT_STANDABLE"):
        Q.truth(p, CARRIER, [2.02, 3, 0.0], {"point": [5, 3], "radius_m": 0})    # on the floor at the face
    face = {"polygon": [[1.9, 2.5], [2.0, 2.5], [2.0, 3.5], [1.9, 3.5]], "z_range": [-0.1, 0.1]}   # inside its margin
    r = Q.truth(p, CARRIER, [1, 3], face)
    assert not r["reachable"] and r["goal_nodes"] == 0 and "no node" in r["reason"]
    with pytest.raises(F.FieldError, match="TRUTH_BAD_ZONE"):
        Q.truth(p, CARRIER, [1, 3], {"circle": [5, 3]})


def test_a_polygon_zone_takes_the_nearest_of_its_nodes():
    p = G.from_boxes([], (0, 10, 0, 4))
    r = Q.truth(p, CARRIER, [1, 2], {"polygon": [[6, 0], [9, 0], [9, 4], [6, 4]]}, with_path=False)
    assert r["l_star_m"] == pytest.approx(5.0, abs=0.06)


def test_the_answer_names_its_geometry_body_and_cell():
    p = G.from_boxes([], (0, 4, 0, 4))
    r = Q.truth(p, CARRIER, [1, 1], {"point": [3, 3], "radius_m": 0.2}, with_path=False)
    prov = r["provenance"]
    assert r["schema"] == "mapnav.stage_truth/1"
    assert prov["geometry"]["content_sha256"] == p.digest and prov["body_sha256"] == F.Body.from_carrier(CARRIER).sha256()
    assert prov["cell_m"] == 0.05 and prov["body"]["radius_m"] == POINT.radius_m


# ------------------------------------------------------------------------------------------------ review fixes (P26)
def test_a_rung_with_usd_layer_objects_is_refused_by_the_stage_truth_not_left_out():
    """Their geometry is not in the base stage's product: the truth refuses rather than plan without them."""
    from mapnav_eval.sim.capabilities import SimRefusal
    rung = W.from_document({"schema": W.SCHEMA, "rung": "W1", "summary": "a prim appears",
                            "layers": [{"id": "l", "kind": "usd", "path": "/layers/x.usda", "sha256": "a" * 64,
                                        "objects": [{"name": "crate", "initial": "present", "prim_path": "/World/c"}]}],
                            "events": []})
    p = G.from_boxes([], (0, 6, 0, 6))
    with pytest.raises(SimRefusal) as e:
        W.stage_truth(rung, p, CARRIER, [1.0, 1.0], (5.0, 5.0))
    assert e.value.code == W.TRUTH_UNSUPPORTED
    boxes = W.from_document({"schema": W.SCHEMA, "rung": "W1", "summary": "a box",
                             "layers": [{"id": "b", "kind": "boxes", "objects": [
                                 {"name": "wall", "initial": "present", "xmin": 2.03, "xmax": 2.43, "ymin": -1.0,
                                  "ymax": 4.03, "zmin": 0.0, "zmax": 1.5}]}], "events": []})
    got = W.stage_truth(boxes, p, CARRIER, [1.0, 1.0], (5.0, 1.0))
    assert got["reachable"] and got["ref_length_m"] > got["base_ref_length_m"] + 1.0     # the wall is in the truth


def test_a_start_in_a_one_level_cell_beside_a_two_level_cell_is_its_own_cell():
    deck = [(3.0, 6.0, 0.0, 4.0, 0.9, 1.0)]                     # room under the deck: two levels in its cells
    wf = Q.walkable_field(G.from_boxes(deck, (-1, 8, -1, 5)), CARRIER)
    k, j, i = wf.node_at(2.94, 2.0)                             # the next cell touches the deck: two levels
    assert wf.grid.index(2.94, 2.0) == (i, j) and np.isclose(wf.level[k, j, i], 0.0)
    ni, nj = wf.grid.index(2.975, 2.0)
    assert np.isfinite(wf.level[:, nj, ni]).sum() == 2           # the neighbour within the snap: two levels
    nj, ni = wf.grid.index(2.975, 2.0)[::-1]
    assert np.isfinite(wf.level[:, nj, ni]).sum() == 2           # the neighbour within the snap: two levels
    with pytest.raises(F.FieldError, match="TRUTH_AMBIGUOUS_LEVEL"):
        wf.node_at(3.5, 2.0)                                    # its own cell has two levels


def test_a_capsule_passes_under_an_overhang_its_rounded_top_clears():
    """Overhangs 0.38 m up leave a 0.32 m slot; the point's capsule (top 0.46 m with its clearance) passes, because its
    upper hemisphere curves down under their edges (the rim term of the room test; a flat-topped body would not)."""
    over = [(3.0, 5.0, 0.0, 2.84, 0.38, 1.0), (3.0, 5.0, 3.16, 6.0, 0.38, 1.0)]
    r = reach(G.from_boxes(over, (0, 8, 0, 6)), CARRIER, [1.0, 3.0], [7.0, 3.0])
    assert r["reachable"]
    low = [(3.0, 5.0, 0.0, 2.84, 0.30, 1.0), (3.0, 5.0, 3.16, 6.0, 0.30, 1.0)]   # lower: the rim does not clear them
    assert not reach(G.from_boxes(low, (0, 8, 0, 6)), CARRIER, [1.0, 3.0], [7.0, 3.0])["reachable"]


def test_every_knight_move_is_a_move_by_both_of_the_two_step_routes_it_crosses():
    boxes = [(2.03, 2.43, 0.0, 3.03, 0.0, 1.0), (4.0, 4.07, 1.0, 5.0, 0.0, 1.0), (1.0, 1.6, 4.0, 4.6, 0.0, 0.3)]
    wf = Q.walkable_field(G.from_boxes(boxes, (0, 6, 0, 6)), CARRIER)
    K, ny, nx = wf.shape
    checked = 0
    for di, dj in F.KNIGHTS:
        a = (int(np.sign(di)), 0) if abs(di) == 2 else (0, int(np.sign(dj)))
        b = (int(np.sign(di)), int(np.sign(dj)))
        mv = wf.moves[(di, dj)]
        for k, j, i in zip(*np.nonzero(mv >= 0)):
            for first in (a, b):
                second = (di - first[0], dj - first[1])
                k1 = wf.moves[first][k, j, i]
                assert k1 >= 0
                assert wf.moves[second][k1, j + first[1], i + first[0]] == mv[k, j, i]
            checked += 1
    assert checked > 1000
    # and a knight move exists wherever both routes do (the rule is not stricter than it says)
    m1 = wf.moves[(1, 0)]
    assert (wf.moves[(2, 1)] >= 0).sum() > 0.5 * (m1 >= 0).sum()


def test_the_cell_rule_holds_a_steep_limit_for_diagonal_neighbours():
    steep = dict(radius_m=0.3, height_m=0.8, max_step_up_m=0.1, max_step_down_m=0.1, max_slope_deg=80.0)
    # 0.1 / (sqrt(2) tan 80 deg) = 0.0125 m, a hair under the 1.25 cm rung: 1 cm
    assert F.cell_bound(F.Body.from_carrier(steep)) == pytest.approx(0.1 / (math.sqrt(2) * math.tan(math.radians(80))))
    assert F.cell_for(F.Body.from_carrier(steep)) == 0.01


def test_a_steep_wedge_with_a_flat_underside_reads_steep_by_its_top():
    """A span's slope is that of the triangle forming its top, never of a flat face under it in the same span."""
    L, rise = 1.0 / math.tan(math.radians(60)), 1.0
    a, b = 2.0, 2.0 + L
    w = [[a, -2, 0], [b, -2, 0], [b, 2, 0], [a, 2, 0], [b, -2, rise], [b, 2, rise]]
    w = np.array(w, float)
    wedge = np.array([w[[0, 1, 2]], w[[0, 2, 3]],                     # flat underside
                      w[[0, 4, 5]], w[[0, 5, 3]],                     # the 60 degree top
                      w[[1, 4, 5]], w[[1, 5, 2]], w[[0, 1, 4]], w[[3, 5, 2]]])
    plateau = G.box_triangles((b, -2, 0), (8, 2, rise))
    ground = np.array([[[-1, -2, 0], [a, -2, 0], [a, 2, 0]], [[-1, -2, 0], [a, 2, 0], [-1, 2, 0]]], float)
    tris = np.concatenate([ground, wedge, plateau])
    prov = {"source": "wedge", "region_xy": [-1, 8, -2, 2], "band_z": [-0.5, 3.0]}
    p = G.GeometryProduct(tris, np.zeros(len(tris), np.int32), [{"path": "w"}], prov)
    r = Q.truth(p, CARRIER, [0, 0, 0], {"point": [6, 0], "radius_m": 0, "z_range": [0.9, 1.1]})
    assert r["goal_nodes"] > 0 and not r["reachable"]


def test_the_answer_names_the_code_that_computed_it():
    p = G.from_boxes([], (0, 4, 0, 4))
    r = Q.truth(p, CARRIER, [1, 1], {"point": [3, 3], "radius_m": 0.2}, with_path=False)
    assert r["provenance"]["truth_code_sha256"] == Q.truth_code_sha256() and len(Q.truth_code_sha256()) == 64
