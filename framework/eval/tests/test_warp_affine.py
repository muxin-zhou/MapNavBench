"""The exact affine warp (``warp_model.AffineWarp``, type ``affine``, P26/fw-26): a BIM floor's design plan carries its
own exact pair ``pixel_to_world`` / ``world_to_pixel``, and the warp applies each as given. The round trip is exact to
float rounding, fractions convert as every warp converts them (u = fx W, v = fy H), a pair that is not mutually inverse
is refused, and the similarity and piecewise warps are what they were."""
import json

import numpy as np
import pytest

from mapnav_eval import paths
from mapnav_eval.score import warp_model
from mapnav_eval.score.warp import load_eval_warp, world_to_map_from_eval_warp

REPO = paths.require_repo()

# fantasy_office_building_1 plan_L1_OG1 (corpus a1fb815b): 562 x 764 px, 20 px/m, the plan's own two matrices
SIZE = (562, 764)
P2W = [[0.05, 0.0, -15.05], [-0.0, -0.05, 13.838000000000001], [0.0, 0.0, 1.0]]
W2P = [[20.0, 0.0, 301.0], [0.0, -20.0, 276.76], [0.0, 0.0, 1.0]]


def plan_warp():
    return load_eval_warp(warp_model.make_affine(SIZE, P2W, W2P, level="L1"))


def test_the_plan_pair_round_trips_exactly_and_maps_the_corners():
    w = plan_warp()
    assert isinstance(w, warp_model.AffineWarp) and w.type_name == "affine"
    px = np.array([[0.0, 0.0], [562.0, 764.0], [301.0, 276.76], [12.5, 700.25], [561.9, 0.1]])
    assert w.round_trip_error(px) < 1e-9
    assert np.allclose(w.map_to_world([0.0, 0.0]), [-15.05, 13.838], atol=1e-12)       # top-left: frame lo-x, hi-y
    assert np.allclose(w.world_to_map([0.0, 0.0]), [301.0, 276.76], atol=1e-12)        # the plan's own world_to_pixel
    world = np.array([[-15.05, 13.838], [5.616, 6.123], [-7.644, 10.383], [13.0, -24.3]])
    assert np.max(np.abs(w.map_to_world(w.world_to_map(world)) - world)) < 1e-9
    assert w.local_scale([10.0, 10.0]) == pytest.approx(0.05)
    f = w.world_to_frac([5.616, 6.123])
    assert np.allclose(w.frac_to_world(f[0], f[1]), [5.616, 6.123], atol=1e-9)
    assert np.allclose(f, [(20 * 5.616 + 301.0) / 562, (-20 * 6.123 + 276.76) / 764])


def test_each_direction_applies_its_own_matrix():
    """Given both, the inverse direction is the given world_to_pixel itself, not a computed inverse (bit for bit)."""
    w = plan_warp()
    x, y = 3.3, -7.1
    assert tuple(w.world_to_map([x, y])) == (20.0 * x + 0.0 * y + 301.0, 0.0 * x + -20.0 * y + 276.76)


def test_the_map_heading_follows_the_plan():
    """Image up is world +y on a plan (v grows to the south): yaw 90 points up (0 deg clockwise), yaw 0 right."""
    f = world_to_map_from_eval_warp(plan_warp())
    assert f(0.0, 0.0, 90.0)["heading_map_deg"] == pytest.approx(0.0, abs=1e-6)
    assert f(0.0, 0.0, 0.0)["heading_map_deg"] == pytest.approx(90.0, abs=1e-6)


@pytest.mark.parametrize("w2p, why", [
    ([[20.0, 0.0, 301.0], [0.0, -20.0, 277.76], [0.0, 0.0, 1.0]], "not the inverse"),       # one pixel off
    ([[20.0, 0.0, 301.0], [0.0, 20.0, 276.76], [0.0, 0.0, 1.0]], "not the inverse"),        # mirrored wrong
    ([[20.0, 0.0, 301.0], [0.0, -20.0, 276.76], [0.0, 0.1, 1.0]], "last row"),
])
def test_a_pair_that_is_not_exact_is_refused(w2p, why):
    with pytest.raises(ValueError, match=why):
        warp_model.make_affine(SIZE, P2W, w2p)


def test_singular_or_missing_matrix_is_refused():
    with pytest.raises(ValueError, match="singular"):
        warp_model.make_affine(SIZE, [[0.05, 0.0, 1.0], [0.1, 0.0, 2.0], [0, 0, 1]])
    with pytest.raises(ValueError, match="needs params.matrix_px_to_world"):
        warp_model.load_warp({"type": "affine", "world_frame": "isaac", "params": {}})


def test_one_matrix_alone_takes_its_inverse():
    w = load_eval_warp(warp_model.make_affine(SIZE, P2W))
    assert np.allclose(w.N, W2P, atol=1e-9)


def test_the_similarity_and_piecewise_warps_are_unchanged():
    """The registry gains ``affine`` only; area C's L1 similarity warp gives what its own matrices give."""
    assert sorted(warp_model.WARP_TYPES) == ["affine", "piecewise", "similarity"]
    assert warp_model.WARP_TYPES["similarity"] == warp_model.SimilarityWarp.from_dict
    assert warp_model.WARP_TYPES["piecewise"] == warp_model.PiecewiseAffineWarp.from_dict
    wd = json.loads((REPO / "data" / "truth" / "area_C" / "L1" / "warp.json").read_text())
    w = load_eval_warp(wd)
    assert type(w) is warp_model.SimilarityWarp
    M = np.array(wd["matrix_px_to_world"])
    for p in ([0.0, 0.0], [1000.0, 880.0], [1999.0, 1.0]):
        assert np.allclose(w.map_to_world(p), M[:2, :2] @ p + M[:2, 2], atol=1e-6)
    pw = warp_model.PiecewiseAffineWarp([[0, 0], [10, 0], [0, 10], [10, 10]], [[0, 0], [20, 0], [0, -20], [20, -20]])
    assert np.allclose(pw.map_to_world([5.0, 5.0]), [10.0, -10.0])
