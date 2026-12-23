"""mapnav_eval.score.warp_model: map <-> world warps."""
import json
import math

import numpy as np
import pytest

# The one warp implementation (until 2026-11-05 framework/eval/warp.py, compiled from source by the scorer).
from mapnav_eval.score.warp_model import (PiecewiseAffineWarp, SimilarityWarp, Warp, fit_similarity, load_warp,
                                          make_similarity, register_warp_type, save_warp, warp_from_dict)

RNG = np.random.default_rng(7)


@pytest.mark.parametrize("theta", [0.0, 17.5, 90.0, -135.0, 179.9])
@pytest.mark.parametrize("s", [0.05, 0.25, 3.0])
def test_similarity_round_trip(theta, s):
    w = load_warp(make_similarity([1200, 900], s, theta, [600.0, 450.0], [441.0, -505.0]))
    p = RNG.uniform(-100, 1300, size=(200, 2))
    assert np.max(np.abs(w.world_to_map(w.map_to_world(p)) - p)) < 1e-9
    q = RNG.uniform(-1000, 1000, size=(200, 2))
    assert np.max(np.abs(w.map_to_world(w.world_to_map(q)) - q)) < 1e-9
    # distances scale by s, the map is mirrored (image v down, world y up)
    a, b = w.map_to_world(p[0]), w.map_to_world(p[1])
    assert math.isclose(np.linalg.norm(a - b), s * np.linalg.norm(p[0] - p[1]), rel_tol=1e-12)


def test_similarity_convention_y_down():
    w = SimilarityWarp(0.5, 0.0, [0, 0], [10.0, 20.0], map_size_px=[100, 100])
    assert np.allclose(w.map_to_world([2, 0]), [11.0, 20.0])  # image right = world +x
    assert np.allclose(w.map_to_world([0, 2]), [10.0, 19.0])  # image down = world -y
    w90 = SimilarityWarp(1.0, 90.0, [0, 0], [0.0, 0.0])
    assert np.allclose(w90.map_to_world([1, 0]), [0.0, 1.0])  # image right turned CCW onto +y
    # fractions as in topology.json
    assert np.allclose(w.frac_to_world(0.5, 0.5), w.map_to_world([50, 50]))
    assert np.allclose(w.world_to_frac(w.frac_to_world(0.2, 0.7)), [0.2, 0.7])
    assert np.allclose(w.frac_to_world([[0.2, 0.7], [1.0, 0.0]]), w.map_to_world([[20, 70], [100, 0]]))


def test_dict_matrix_and_inverse_consistency(tmp_path):
    d = make_similarity([800, 600], 0.2, 33.0, [400, 300], [450.0, -500.0])
    assert d["type"] == "similarity" and d["world_frame"] == "isaac"
    M = np.array(d["matrix_px_to_world"])
    w = load_warp(d)
    p = RNG.uniform(0, 800, size=(20, 2))
    assert np.allclose(p @ M[:2, :2].T + M[:2, 2], w.map_to_world(p))
    Minv = np.array(d["matrix_world_to_px"])
    assert np.allclose(Minv @ M, np.eye(3))
    # tampered redundant fields are rejected
    bad = json.loads(json.dumps(d))
    bad["matrix_px_to_world"][0][2] += 1.0
    with pytest.raises(ValueError):
        load_warp(bad)
    bad2 = json.loads(json.dumps(d))
    bad2["inverse_params"]["px0"] = [0, 0]
    with pytest.raises(ValueError):
        load_warp(bad2)
    # matrix-only file
    only = {k: v for k, v in d.items() if k not in ("params", "inverse_params")}
    w2 = load_warp(only)
    assert np.allclose(w2.map_to_world(p), w.map_to_world(p))
    # file round trip
    f = tmp_path / "warp.json"
    save_warp(d, f)
    w3 = load_warp(f)
    assert np.allclose(w3.map_to_world(p), w.map_to_world(p))


def test_param_aliases():
    d = {"level": "L1", "map_size_px": [100, 100], "world_frame": "isaac", "type": "similarity",
         "params": {"scale": 2.0, "theta_rad": math.pi / 2, "origin_px": [10, 10], "origin_world": [5, 5]}}
    w = load_warp(d)
    assert np.allclose(w.map_to_world([11, 10]), [5.0, 7.0])


def test_fit_similarity_recovers_params():
    true = SimilarityWarp(0.137, -61.0, [512, 384], [400.0, -560.0])
    p = RNG.uniform(0, 1024, size=(30, 2))
    wpts = true.map_to_world(p) + RNG.normal(0, 1e-6, size=(30, 2))
    fit = fit_similarity(p, wpts)
    assert math.isclose(fit.s, true.s, rel_tol=1e-6)
    assert abs(((fit.theta_deg - true.theta_deg) + 180) % 360 - 180) < 1e-4
    q = RNG.uniform(0, 1024, size=(10, 2))
    assert np.allclose(fit.map_to_world(q), true.map_to_world(q), atol=1e-4)


def _smooth_warp(p):
    # an orientation-preserving smooth homeomorphism of the plane composed with the y flip
    x, y = p[:, 0], p[:, 1]
    return np.stack([0.2 * x + 3.0 * np.sin(y / 200.0), -0.2 * y + 2.0 * np.sin(x / 300.0)], 1) + [400, -500]


def test_piecewise_round_trip_and_extension_point():
    g = np.stack(np.meshgrid(np.linspace(0, 1000, 9), np.linspace(0, 800, 7)), -1).reshape(-1, 2)
    d = {"level": "L2", "map_size_px": [1000, 800], "world_frame": "isaac", "type": "piecewise",
         "params": {"method": "piecewise_affine", "control_px": g.tolist(),
                    "control_world": _smooth_warp(g).tolist()}}
    w = load_warp(d)
    assert isinstance(w, PiecewiseAffineWarp)
    assert np.allclose(w.map_to_world(g), _smooth_warp(g), atol=1e-9)  # exact at control points
    p = RNG.uniform(5, 795, size=(100, 2))
    assert np.max(np.abs(w.world_to_map(w.map_to_world(p)) - p)) < 1e-6
    assert np.all(w.local_scale(p) > 0)
    # a folding warp is rejected
    bad = json.loads(json.dumps(d))
    cw = np.array(bad["params"]["control_world"])
    cw[10] = cw[40]
    bad["params"]["control_world"] = cw.tolist()
    with pytest.raises(ValueError):
        load_warp(bad)


def test_unknown_type_and_registration(monkeypatch):
    from mapnav_eval.score import warp_model
    # the registry is process-wide: the test's type is registered into a copy, so no later test sees it
    monkeypatch.setattr(warp_model, "_WARP_TYPES", dict(warp_model._WARP_TYPES))
    with pytest.raises(NotImplementedError):
        warp_from_dict({"type": "thin_plate", "world_frame": "isaac", "params": {}})
    with pytest.raises(ValueError):
        load_warp(dict(make_similarity([10, 10], 1.0, 0.0, [0, 0], [0, 0]), world_frame="carla"))

    @register_warp_type("test_shift")
    class Shift(Warp):
        def __init__(self, t):
            self.t = np.asarray(t, float)
            self.map_size_px = (10, 10)

        @classmethod
        def from_dict(cls, d):
            return cls(d["params"]["t"])

        def _fwd(self, p):
            return p + self.t

        def _inv(self, w):
            return w - self.t

    w = load_warp({"type": "test_shift", "world_frame": "isaac", "params": {"t": [1, 2]}})
    assert np.allclose(w.map_to_world([0, 0]), [1, 2])
    assert w.round_trip_error([[3, 4], [5, 6]]) == 0.0
