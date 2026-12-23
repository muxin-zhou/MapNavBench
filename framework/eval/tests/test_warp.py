"""The evaluation-side map warp (``mapnav_eval.score.warp`` over ``warp_model``, the one warp implementation),
the map-heading convention (degrees clockwise from the image's up direction, from the warp's local direction) and a
non-affine (piecewise) level. CPU only (the piecewise warp needs scipy)."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from mapnav_eval import paths
from mapnav_eval.score import warp_model
from mapnav_eval.score.warp import (WARP_SOURCE, load_eval_warp, nodes_world_from_eval_warp, warp_headings,
                                    world_to_map_fn, world_to_map_from_eval_warp)
from mapnav_eval.sim.oracle import nearest_node

REPO = paths.require_repo()


def test_heading_convention():
    """heading_map_deg = clockwise from image up (-v), in [0, 360). A north-up map (v grows to the south)."""
    W, H = 2000, 1760
    north_up = world_to_map_fn(lambda x, y: (6.4 * x - 1982.4, -6.4 * y - 2322.0), (W, H))
    for yaw, want in ((90.0, 0.0), (0.0, 90.0), (-90.0, 180.0), (180.0, 270.0), (45.0, 45.0), (135.0, 315.0)):
        assert north_up(400.0, -450.0, yaw)["heading_map_deg"] == pytest.approx(want, abs=1e-6)
    m = north_up(400.0, -450.0, 0.0)
    assert m["fx"] == pytest.approx((6.4 * 400 - 1982.4) / W) and m["fy"] == pytest.approx((6.4 * 450 - 2322.0) / H)
    # a map rotated by 30 deg: the heading follows the warp's local direction
    c, s_ = math.cos(math.radians(30)), math.sin(math.radians(30))
    rot = world_to_map_fn(lambda x, y: (c * x - s_ * y, -s_ * x - c * y), (W, H))
    assert rot(0, 0, 90.0)["heading_map_deg"] == pytest.approx(330.0)
    # area C L1 (a similarity warp, theta ~ 0) through warp_model: the same convention and its affine matrix
    wd = json.loads((REPO / "data" / "truth" / "area_C" / "L1" / "warp.json").read_text())
    f = world_to_map_from_eval_warp(load_eval_warp(wd))
    th = wd["params"]["theta_deg"]
    for yaw in (90.0, 0.0, -90.0, 180.0, 45.0, 135.0):
        assert f(400.0, -450.0, yaw)["heading_map_deg"] == pytest.approx((90.0 + th - yaw) % 360.0, abs=1e-6)
    M = np.array(wd["matrix_world_to_px"])
    u, v, _ = M @ [400.0, -450.0, 1.0]
    assert f(400.0, -450.0, 0.0)["fx"] == pytest.approx(u / W, abs=1e-6)
    assert f(400.0, -450.0, 0.0)["fy"] == pytest.approx(v / H, abs=1e-6)


def test_piecewise_levels_use_the_eval_warp():
    """A non-affine level (area C L2, piecewise): world -> map, the topology nodes in the world (in topology order,
    the tie-break of the scorer's nearest-node rule) and the nearest node, through warp_model, whose file and sha256 an
    oracle source records (``WARP_SOURCE``)."""
    wd = json.loads((REPO / "data" / "truth" / "area_C" / "L2" / "warp.json").read_text())
    topo = json.loads((REPO / "data" / "areas" / "area_C" / "L2" / "prior" / "topology.json").read_text())
    w = load_eval_warp(wd)
    assert w.type_name == "piecewise"
    src = Path(warp_model.__file__)
    assert WARP_SOURCE == {"path": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
    nodes = nodes_world_from_eval_warp(topo, w)
    assert list(nodes) == [str(n["id"]) for n in topo["nodes"]] and len(nodes) == 58
    for n in topo["nodes"]:
        assert nodes[str(n["id"])] == pytest.approx(list(w.frac_to_world(float(n["fx"]), float(n["fy"]))), abs=1e-9)
    f = world_to_map_from_eval_warp(w)
    ids = list(nodes)
    P = np.array([nodes[i] for i in ids])
    rng = np.random.default_rng(0)
    for _ in range(40):
        fx, fy = rng.uniform(0.2, 0.8, 2)
        x, y = w.frac_to_world(fx, fy)
        m = f(x, y, 30.0)
        assert abs(m["fx"] - fx) < 1e-6 and abs(m["fy"] - fy) < 1e-6 and 0.0 <= m["heading_map_deg"] < 360.0
        assert nearest_node(x, y, nodes) == ids[int(np.argmin(np.linalg.norm(P - np.array([x, y]), axis=1)))]


def test_piecewise_exterior_voronoi_bisector_uses_local_jacobian_and_keeps_interior_exact():
    """Outside the Delaunay convex hull, PiecewiseAffineWarp._locate picks the nearest triangle by centroid, so its
    extrapolation jumps discontinuously across centroid-Voronoi bisectors. Any finite-difference step (0.5 m or even
    0.05 m) across such a bisector breaks turn-in-place monotonicity (P3) and swings >120 deg; world_to_map_from_eval_warp
    and warp_headings use the exact local triangle Jacobian there while remaining bit-identical to world_to_map_fn
    inside the convex hull."""
    cw = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [5.0, 10.0], [15.0, 10.0]])
    cp = np.array([[100.0, 200.0], [200.0, 200.0], [350.0, 240.0], [150.0, 100.0], [260.0, 100.0]])
    tri = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4]])
    w = warp_model.PiecewiseAffineWarp(cp, cw, tri, level="L3", map_size_px=[500, 500])
    yaws = np.arange(0.0, 360.0, 5.0)
    f_new = world_to_map_from_eval_warp(w)
    f_old05 = world_to_map_fn(lambda x, y: tuple(w.world_to_map([x, y])), w.map_size_px, eps_m=0.5)
    f_old005 = world_to_map_fn(lambda x, y: tuple(w.world_to_map([x, y])), w.map_size_px, eps_m=0.05)

    def is_p3(hs):
        st = (np.diff(np.r_[hs, hs[:1]]) + 180.0) % 360.0 - 180.0
        return bool(np.all(st < 0) and abs(float(st.sum()) + 360.0) < 1e-6)

    # Exterior point 0.01 m from the centroid-Voronoi bisector x = 10 between tri 0 and tri 2
    p = np.array([9.99, -20.0])
    h_new = np.array([f_new(p[0], p[1], y)["heading_map_deg"] for y in yaws])
    h_wh = warp_headings(w, p, yaws)
    h_o05 = np.array([f_old05(p[0], p[1], y)["heading_map_deg"] for y in yaws])
    h_o005 = np.array([f_old005(p[0], p[1], y)["heading_map_deg"] for y in yaws])
    assert not is_p3(h_o05) and not is_p3(h_o005)
    assert is_p3(h_new) and is_p3(h_wh)
    assert np.max(np.abs(((h_o05 - h_new) + 180.0) % 360.0 - 180.0)) > 120.0
    assert np.max(np.abs(((h_wh - h_new) + 180.0) % 360.0 - 180.0)) < 1e-9

    # Interior point crossing a shared triangle edge: 0 ULP change relative to world_to_map_fn(eps_m=0.5)
    pi = np.array([7.5, 4.9])
    for y in yaws:
        assert f_new(pi[0], pi[1], y) == f_old05(pi[0], pi[1], y)


def test_the_piecewise_pose_keeps_the_warp_s_own_place_and_triangle_bit_for_bit():
    """``world_to_map_from_eval_warp`` on a piecewise warp computes the place by itself and finds the triangle with
    its own locator (repair (c)). Both must stay the warp's own numbers, bit for bit, inside the hull and outside it:
    the place ``warp.world_to_map`` gives (what a pose told before the repair), the triangle ``_locate`` gives. The
    heading is the stepped one wherever the step stays inside the hull or in one triangle (the lead's review, 18 Dec:
    the identity was by measurement, here it is held). On area C's L2 warp and on a small one."""
    from mapnav_eval.score import warp as warp_module
    small = warp_model.PiecewiseAffineWarp(
        np.array([[100.0, 200.0], [200.0, 200.0], [350.0, 240.0], [150.0, 100.0], [260.0, 100.0]]),
        np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [5.0, 10.0], [15.0, 10.0]]),
        np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4]]), level="L3", map_size_px=[500, 500])
    area_c = load_eval_warp(json.loads((REPO / "data" / "truth" / "area_C" / "L2" / "warp.json").read_text()))
    rng = np.random.default_rng(20261218)
    for w, n in ((small, 3000), (area_c, 1500)):
        W, H = float(w.map_size_px[0]), float(w.map_size_px[1])
        lo, hi = w.cw.min(0), w.cw.max(0)
        P = rng.uniform(lo - 0.6 * (hi - lo), hi + 0.6 * (hi - lo), size=(n, 2))
        f = world_to_map_from_eval_warp(w)
        old = world_to_map_fn(lambda x, y: tuple(w.world_to_map([x, y])), w.map_size_px, eps_m=0.5)
        locate = warp_module._piecewise_locator(w)
        idx = w._locate(P, w.cw, w.tri)
        inside = outside = stepped = 0
        for (x, y), i in zip(P, idx):
            x, y = float(x), float(y)
            yaw = float(rng.uniform(0.0, 360.0))
            i0, in0 = locate(x, y)
            assert i0 == int(i)
            u, v = w.world_to_map([x, y])
            m = f(x, y, yaw)
            assert m["fx"] == float(u) / W and m["fy"] == float(v) / H
            i1, in1 = locate(x + 0.5 * math.cos(math.radians(yaw)), y + 0.5 * math.sin(math.radians(yaw)))
            if i1 == i0 or (in0 and in1):
                assert m == old(x, y, yaw)
                stepped += 1
            inside += in0
            outside += not in0
        assert inside > 50 and outside > 50 and stepped > 100          # both sides of the hull are read
