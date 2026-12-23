"""Setting U's start check (``mapnav_eval.score``, module ``start_check``): the first localization passes when it names
one of the nodes nearest the settled true start, a share of the level's node table; a random guess then passes about
that share on a sketch and on a detailed map alike, and the node nearest the start always passes. CPU only."""
import math
import random

import pytest

from mapnav_eval import score

LINE = [(10.0 * i, 0.0) for i in range(10)]          # ten nodes 10 m apart: two of them allowed (0.2 x 10)


def test_the_allowed_nearest_nodes_pass_and_the_next_one_does_not():
    start = (1.0, 0.0)                               # 1 m from the first node, 9 m from the second, 19 m from the third
    second = score.start_check_verdict(LINE[1], start, LINE)
    assert second == {"rule": "nearest_nodes", "share": 0.2, "nodes": 10, "allowed_nodes": 2, "radius_m": 9.0,
                      "predicted_m": 9.0, "pass": True}
    assert score.start_check_verdict(LINE[0], start, LINE)["pass"] is True
    assert score.start_check_verdict(LINE[2], start, LINE)["pass"] is False
    assert score.start_check_verdict(None, start, LINE) == {**second, "predicted_m": None, "pass": False}


def test_a_node_exactly_at_the_radius_passes():
    nodes = LINE + [(5.0, 5.0)]                      # 5 m from the start, as far as the second nearest node
    assert score.start_check_verdict((5.0, 5.0), (5.0, 0.0), nodes)["pass"] is True
    assert score.start_check_verdict((20.0, 0.0), (5.0, 0.0), nodes)["pass"] is False


@pytest.mark.parametrize("n,allowed", [(1, 1), (2, 1), (4, 1), (5, 1), (8, 2), (10, 2), (13, 3), (35, 7), (195, 39)])
def test_the_share_of_the_nodes_rounds_half_up_and_allows_at_least_one(n, allowed):
    assert score.start_check_allowed(n) == allowed


def test_an_empty_node_table_is_refused():
    with pytest.raises(ValueError, match="at least one node"):
        score.start_check_allowed(0)
    with pytest.raises(ValueError, match="at least one node"):
        score.start_check_verdict(None, (0.0, 0.0), [])


@pytest.mark.parametrize("n", [4, 5, 6, 11, 22, 58, 195])
def test_a_random_guess_passes_about_the_share_on_a_sketch_and_on_a_detailed_map(n):
    """Why the rule exists (owner decision O21): on a table of n nodes a uniformly random guess passes within 1/(2n)
    of the share, however coarse the map, and the node nearest the start always passes."""
    rng = random.Random(20261026)
    nodes = [(rng.uniform(0.0, 250.0), rng.uniform(0.0, 250.0)) for _ in range(n)]
    starts = [(rng.uniform(0.0, 250.0), rng.uniform(0.0, 250.0)) for _ in range(40)]
    chance = sum(sum(score.start_check_verdict(p, s, nodes)["pass"] for p in nodes) / n for s in starts) / len(starts)
    assert abs(chance - score.NEAREST_NODES_SHARE) <= 1 / (2 * n) + 1e-9
    for s in starts:
        assert score.start_check_verdict(min(nodes, key=lambda p: math.dist(s, p)), s, nodes)["pass"] is True


# ----- ground_share (P24) ---------------------------------------------------------------------------------------------
import numpy as np                                  # noqa: E402

# Three small graphs: a straight walk, an L with a spur, and a loop with a far piece (the second component of area C's
# kind), each as G* holds it (nodes and edges with polylines, world metres).
GRAPHS = {
    "line": {"nodes": [{"id": "a", "x": 0.0, "y": 0.0}, {"id": "b", "x": 100.0, "y": 0.0}],
             "edges": [{"id": "e0", "u": "a", "v": "b", "polyline": [[0.0, 0.0], [40.0, 0.0], [100.0, 0.0]]}]},
    "ell": {"nodes": [{"id": "a", "x": 0.0, "y": 0.0}, {"id": "b", "x": 30.0, "y": 0.0},
                      {"id": "c", "x": 30.0, "y": 40.0}, {"id": "d", "x": 12.0, "y": -7.0}],
            "edges": [{"id": "e0", "u": "a", "v": "b", "polyline": [[0.0, 0.0], [30.0, 0.0]]},
                      {"id": "e1", "u": "b", "v": "c", "polyline": [[30.0, 0.0], [31.0, 15.0], [30.0, 40.0]]},
                      {"id": "e2", "u": "a", "v": "d", "polyline": [[0.0, 0.0], [12.0, -7.0]]}]},
    "loop": {"nodes": [{"id": "a", "x": 0.0, "y": 0.0}, {"id": "b", "x": 20.0, "y": 20.0},
                       {"id": "f", "x": 200.0, "y": 0.0}, {"id": "g", "x": 210.0, "y": 0.0}],
             "edges": [{"id": "e0", "u": "a", "v": "b", "polyline": [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]]},
                       {"id": "e1", "u": "b", "v": "a", "polyline": [[20.0, 20.0], [0.0, 20.0], [0.0, 0.0]]},
                       {"id": "e2", "u": "f", "v": "g", "polyline": [[200.0, 0.0], [210.0, 0.0]]}]},
}
CENTRES = [(0.0, 0.0), (37.5, 2.0), (10.0, 10.0), (-15.0, 30.0), (205.0, 1.0)]


def _samples(segs, spacing):
    """Brute force: the midpoints of every segment cut into pieces at most ``spacing`` long, each with its length."""
    pts, lens = [], []
    for x0, y0, x1, y1 in segs:
        L = float(np.hypot(x1 - x0, y1 - y0))
        k = max(1, int(np.ceil(L / spacing)))
        t = (np.arange(k) + 0.5) / k
        pts.append(np.column_stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]))
        lens.append(np.full(k, L / k))
    return np.vstack(pts), np.concatenate(lens)


@pytest.mark.parametrize("name", sorted(GRAPHS))
@pytest.mark.parametrize("share", [0.05, 0.2, 0.5, 0.9])
def test_the_share_radius_is_exact_against_a_fine_brute_force_sampling(name, share):
    """share_radius against brute force: the walkways cut into 1 cm pieces, the radius where the pieces' length within
    it first reaches the share. They agree within the piece size, and the exact radius holds the share to float
    precision (``walkway_length_within``, which the brute force also checks at 2 cm either side, within a piece per
    segment)."""
    segs = score.walkway_segments(GRAPHS[name])
    total = float(np.hypot(*(segs[:, 2:] - segs[:, :2]).T).sum())
    pts, lens = _samples(segs, 0.01)
    for c in CENTRES:
        r = score.share_radius(segs, c, share)
        assert score.walkway_length_within(segs, c, r) == pytest.approx(share * total, rel=1e-9, abs=1e-9)
        assert score.walkway_length_within(segs, c, r - 1e-6) < share * total   # the smallest such radius
        d = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        order = np.argsort(d, kind="stable")
        cum = np.cumsum(lens[order])
        r_brute = float(d[order][np.searchsorted(cum, share * total - 1e-9)])
        assert abs(r - r_brute) <= 0.01, (name, c, r, r_brute)
        for dr in (-0.02, 0.02):
            # each segment's chord loses or gains at most half a piece at each of its two ends
            assert abs(float(lens[d <= r + dr].sum()) - score.walkway_length_within(segs, c, r + dr)) <= 0.01 * len(segs)
        assert score.share_radius(segs, c, share) == r                          # deterministic


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_a_uniformly_random_point_on_the_walkways_passes_with_the_share(name):
    """Why the rule exists (P24): a point drawn uniformly by length on G*'s walkways passes with probability exactly
    the share (``START_CHECK_SHARE``, 0.05 since P25), around any start. 40 000 draws per start with a fixed seed; the
    tolerance is 4 binomial standard deviations (0.0044 at p = 0.05), so a correct rule fails this about once in
    16 000 seeds."""
    segs = score.walkway_segments(GRAPHS[name])
    lens = np.hypot(*(segs[:, 2:] - segs[:, :2]).T)
    rng = np.random.default_rng(20261108)
    n, p = 40_000, score.START_CHECK_SHARE
    for c in CENTRES:
        k = rng.choice(len(segs), size=n, p=lens / lens.sum())
        t = rng.random(n)
        pts = segs[k, :2] + t[:, None] * (segs[k, 2:] - segs[k, :2])
        r = score.share_radius(segs, c)
        rate = float(np.mean(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) <= r))
        assert abs(rate - p) <= 4 * math.sqrt(p * (1 - p) / n), (name, c, rate)


def test_the_ground_share_verdict_records_its_rule_radius_floor_and_distance():
    """The verdict: the rule's name, the share, the share radius, the warp floor (null when the warp states none), the
    radius applied and the point's distance (r exact to float precision: a point 1 cm inside passes, 1 cm outside
    fails); a stated floor widens r."""
    segs = score.walkway_segments(GRAPHS["line"])            # 100 m of line: 20 m of it within 10 m of (50, 0)
    v = score.ground_share_verdict((58.0, 0.0), (50.0, 0.0), segs, 0.2)      # P24's share: 20 m within 10 m
    assert v == {"rule": "ground_share", "share": 0.2, "share_radius_m": 10.0, "warp_floor_m": None, "r_m": 10.0,
                 "predicted_m": 8.0, "pass": True}
    assert score.ground_share_verdict((59.99, 0.0), (50.0, 0.0), segs, 0.2)["pass"] is True    # 1 cm inside r
    assert score.ground_share_verdict((60.01, 0.0), (50.0, 0.0), segs, 0.2)["pass"] is False   # 1 cm outside
    assert score.ground_share_verdict((50.0, 10.5), (50.0, 0.0), segs, 0.2)["pass"] is False
    assert score.ground_share_verdict(None, (50.0, 0.0), segs)["pass"] is False
    floored = score.ground_share_verdict((50.0, 10.5), (50.0, 0.0), segs, 0.2, warp_floor=12.0)
    assert (floored["share_radius_m"], floored["warp_floor_m"], floored["r_m"], floored["pass"]) == (10.0, 12.0, 12.0,
                                                                                                     True)


def test_a_map_point_is_two_fractions_placed_through_the_level_s_warp():
    """A map point is [fx, fy] in [0, 1], placed as a parse node is (warp_model: u = fx W, v = fy H); anything else is
    refused, naming it."""
    from mapnav_eval.score import warp_model
    warp = warp_model.load_warp(warp_model.make_similarity([200, 100], s=0.5, theta_deg=0.0, px0=[0.0, 0.0],
                                                           w0=[10.0, 20.0]))
    assert score.place_map_point([0.5, 0.2], warp) == pytest.approx((60.0, 10.0))       # u 100 px, v 20 px (y down)
    assert score.place_map_point((1, 0), warp) == pytest.approx(tuple(warp.frac_to_world(1.0, 0.0)))
    for bad in ([0.5], [0.5, 1.2], [-0.1, 0.5], [True, 0.5], ["0.5", 0.5], [float("nan"), 0.5], None, {"fx": 0.5}):
        with pytest.raises(ValueError, match="map_point must be"):
            score.map_point_of(bad)


def test_a_warp_states_its_uncertainty_or_has_no_floor():
    """The floor on r comes only from a warp that states an uncertainty (P24: none is invented); every warp of area C
    states none."""
    from mapnav_eval.paths import repo_root
    assert score.warp_floor_m({"type": "similarity"}) is None and score.warp_floor_m(None) is None
    assert score.warp_floor_m({score.WARP_UNCERTAINTY_KEY: 1.5}) == 1.5
    for bad in (-1.0, "2", True, float("inf")):
        with pytest.raises(ValueError, match="uncertainty_m"):
            score.warp_floor_m({score.WARP_UNCERTAINTY_KEY: bad})
    import json
    for warp in sorted((repo_root() / "data" / "truth" / "area_C").glob("L*/warp.json")):
        assert score.warp_floor_m(json.loads(warp.read_text())) is None, warp


def test_a_g_star_with_floors_or_z_is_refused_never_flattened():
    """The rule is planar (every G* read today is one storey of [x, y] points): a z, a floor key or a G* without
    walkways is refused, naming it."""
    base = GRAPHS["ell"]
    with pytest.raises(score.GraphFloorsError, match=r"point \[0.0, 0.0, 3.0\]"):
        score.walkway_segments({**base, "edges": [{**base["edges"][0], "polyline": [[0.0, 0.0, 3.0], [30.0, 0.0, 3.0]]}]})
    with pytest.raises(score.GraphFloorsError, match=r"node 'a' names \['floor'\]"):
        score.walkway_segments({**base, "nodes": [{**base["nodes"][0], "floor": 1}, *base["nodes"][1:]]})
    with pytest.raises(score.GraphFloorsError, match=r"edge 'e0' names \['level'\]"):
        score.walkway_segments({**base, "edges": [{**base["edges"][0], "level": 2}]})
    with pytest.raises(score.GraphFloorsError, match="no edges"):
        score.walkway_segments({"nodes": [], "edges": []})
    with pytest.raises(score.GraphFloorsError, match="no polyline"):
        score.walkway_segments({"edges": [{"id": "e", "polyline": [[0.0, 0.0]]}]})


def test_area_c_s_g_star_is_read_as_one_planar_graph():
    """Area C's G* (data/truth, read only): every edge's polyline is [x, y] points, its share radius holds the share."""
    import json
    from mapnav_eval.paths import repo_root
    g = json.loads((repo_root() / "data" / "truth" / "area_C" / "gt_graph" / "gt_graph.json").read_text())
    segs = score.walkway_segments(g)
    total = float(np.hypot(*(segs[:, 2:] - segs[:, :2]).T).sum())
    assert total == pytest.approx(sum(e["polyline_length_m"] for e in g["edges"]), abs=0.05)
    c = (g["nodes"][0]["x"], g["nodes"][0]["y"])
    assert score.walkway_length_within(segs, c, score.share_radius(segs, c)) == pytest.approx(0.05 * total)
    assert score.walkway_length_within(segs, c, score.share_radius(segs, c, 0.2)) == pytest.approx(0.2 * total)


def test_the_blind_bar_is_the_best_fixed_point_over_the_episodes():
    """The blind bar: G*'s nodes, then points every step along each edge, in a fixed order; the first candidate with
    the most passes, its rate over the episodes; the same inputs give the same bar."""
    g = GRAPHS["line"]
    cands = score.blind_bar_candidates(g, step_m=10.0)
    assert cands[:2].tolist() == [[0.0, 0.0], [100.0, 0.0]] and len(cands) == 2 + 11
    assert cands[2:].tolist() == [[10.0 * k, 0.0] for k in range(11)]
    starts, radii = [(0.0, 0.0), (8.0, 0.0), (95.0, 0.0)], [10.0, 10.0, 10.0]
    bar = score.blind_bar(starts, radii, cands)
    assert bar == {"pass_rate": 2 / 3, "passes": 2, "episodes": 3, "point": [0.0, 0.0], "candidates": 13}
    assert score.blind_bar(starts, radii, cands) == bar
    assert score.blind_bar([(50.0, 0.0)], [0.5], cands)["point"] == [50.0, 0.0]
    with pytest.raises(ValueError, match="one radius per episode"):
        score.blind_bar(starts, radii[:2], cands)


@pytest.mark.parametrize("case", ["u_wrong", "u_right", "u_localize"])
def test_an_old_record_scores_exactly_as_before_under_nearest_nodes(case, tmp_path):
    """P24 keeps old records under their rule: three stored setting-U score inputs of the old kind (localizations with
    nodes and no map point: a nearest_nodes gate failed, one passed, and a fw-19 localize run's record), each with the
    record the scorer at framework-v1 7d3f63f made of them (``scored_at_7d3f63f.json``, made by that tree's
    ``score_inputs``), scored again now: every outcome, the localization block and every metric value are the same;
    only the versions of what P24 and P25 redefined move (start_check_passed 1 -> 3, the failure reason's rules 2 -> 4,
    both with the same value: the share moved for new records only, so the old ones keep nearest_nodes at 0.2), and of
    reached_zone 1 -> 2 (the walls rule, clean round W2: the same value, these rows store no walls), and a rescore over
    the stored record keeps the old ones beside them.
    The clean round (W8) moved two more, with the same values here: blind_arrival 1 -> 2 (an arrival declared inside a
    step) and the failure reason's rules 4 -> 5 (never_localized no longer a reason of its own when localize is optional).
    What Stage 2 Phase 0 added comes beside them, and only that: the world metrics (``score.metrics.WORLD``: in W0,
    ``spl_world`` is the run's SPL and the closure telemetry none) and the navigation failure mode; and what the
    clean round's W2 added to the outcome, none for these rows (``goal_side``, ``goal_before``)."""
    import json
    import shutil
    from pathlib import Path
    from mapnav_eval.score import failure, metrics
    src = Path(__file__).parent / "data" / "p24_old_records" / case
    shutil.copytree(src, tmp_path / case)
    before = json.loads((src / "scored_at_7d3f63f.json").read_text())
    after = score.score_inputs(tmp_path / case / "score_inputs.json")
    assert before["localization"]["initial"]["gate"]["rule"] in (None, "nearest_nodes")
    for key in ("ids", "outcome", "localization", "cost", "failure_class", "failure", "integrity", "identity"):
        assert after.get(key) == before.get(key) or key == "outcome", key
    added = {"goal_side", "goal_before"}            # clean round W2: the walls rule's side and the second score
    assert {k: v for k, v in after["outcome"].items() if k not in added} == before["outcome"]
    assert {after["outcome"][k] for k in added} == {None}               # an old row: no walls, no goal before
    old_m, new_m = before["metrics"], after["metrics"]
    values, world = {k: v["value"] for k, v in new_m["values"].items()}, {m.name for m in metrics.WORLD}
    assert set(values) - set(old_m["values"]) == world
    assert {k: values[k] for k in old_m["values"]} == {k: v["value"] for k, v in old_m["values"].items()}
    assert values["spl_world"] == after["outcome"]["spl"] and {values[k] for k in world - {"spl_world"}} == {None}
    assert {k: (v["version"], new_m["values"][k]["version"]) for k, v in old_m["values"].items()
            if v["version"] != new_m["values"][k]["version"]} == {"start_check_passed": (1, 3), "blind_arrival": (1, 2),
                                                                  "reached_zone": (1, 2)}
    assert (old_m["failure_reason"]["version"], new_m["failure_reason"]["version"]) == (2, 5)
    assert old_m["failure_reason"]["reason"] == new_m["failure_reason"]["reason"]
    assert "nav_failure_mode" not in old_m and new_m["nav_failure_mode"]["version"] == failure.NAV_FAILURE_MODE_VERSION
    assert {k: v for k, v in new_m.items() if k not in ("values", "failure_reason", "nav_failure_mode")} == {
        k: v for k, v in old_m.items() if k not in ("values", "failure_reason")}
    shutil.copy(src / "scored_at_7d3f63f.json", tmp_path / case / "episode_record.json")     # a rescore over it
    again = score.score_inputs(tmp_path / case / "score_inputs.json")
    assert again["metrics"]["previous"] == {"failure_reason@2": old_m["failure_reason"]["reason"],
                                            "start_check_passed@1": old_m["values"]["start_check_passed"]["value"],
                                            "blind_arrival@1": old_m["values"]["blind_arrival"]["value"],
                                            "reached_zone@1": old_m["values"]["reached_zone"]["value"]}


@pytest.mark.parametrize("polys, words", [
    ([[[0.0, 0.0], [10.0, 0.0]], [[0.0, 0.0], [10.0, 0.0]]], "share 10.000 m"),                     # a duplicate
    ([[[0.0, 0.0], [10.0, 0.0]], [[10.0, 0.0], [0.0, 0.0]]], "share 10.000 m"),                     # reversed
    ([[[0.0, 0.0], [10.0, 0.0]], [[4.0, 0.0], [15.0, 0.0]]], "share 6.000 m"),                      # collinear overlap
    ([[[0.0, 0.0], [10.0, 0.0], [3.0, 0.0]]], "share 7.000 m"),                                     # doubling back
])
def test_a_g_star_whose_walkways_overlap_is_refused(polys, words):
    """P24 review: each walkway counts once, so a G* with a segment duplicated in either direction or two collinear
    segments sharing a positive length (across edges or inside one) is refused, never flattened."""
    g = {"nodes": [], "edges": [{"id": f"e{i}", "polyline": p} for i, p in enumerate(polys)]}
    with pytest.raises(score.GraphFloorsError, match=f"walkways overlap.*{words}"):
        score.walkway_segments(g)


def test_walkways_that_only_meet_or_join_the_same_nodes_twice_are_legal():
    """End to end along one line, crossing, or two edges joining the same nodes by different polylines (mlN02 has two
    such pairs): no overlap."""
    g = {"nodes": [], "edges": [{"id": "a", "u": "p", "v": "q", "polyline": [[0.0, 0.0], [10.0, 0.0]]},
                                {"id": "b", "polyline": [[10.0, 0.0], [20.0, 0.0]]},
                                {"id": "c", "polyline": [[5.0, -5.0], [5.0, 5.0]]},
                                {"id": "d", "u": "p", "v": "q", "polyline": [[0.0, 0.0], [5.0, 3.0], [10.0, 0.0]]}]}
    assert len(score.walkway_segments(g)) == 5 and score.overlapping_segments(score.walkway_segments(g)) == []


def test_no_real_g_star_is_refused_for_overlap():
    """Area C's G* and, where this machine has them, the four development areas' (mlA, mlC, mlH2, mlN02) read with no
    overlap, mlN02's two duplicate node pairs among them, each within a second."""
    import json
    import time
    from pathlib import Path
    from mapnav_eval.paths import repo_root
    files = [repo_root() / "data" / "truth" / "area_C" / "gt_graph" / "gt_graph.json"]
    store = Path.home() / ".local" / "share" / "mapnav" / "areas"
    files += [p for a in ("mlA", "mlC", "mlH2", "mlN02")
              for p in [store / f"area_{a}" / "truth" / "gt_graph" / "gt_graph.json"] if p.is_file()]
    for f in files:
        t = time.monotonic()
        segs = score.walkway_segments(json.loads(f.read_text()))
        assert score.overlapping_segments(segs) == [] and time.monotonic() - t < 1.0, f


# ----- P25: the share, the held-out bar, the chance-corrected score ---------------------------------------------------
def test_each_rule_has_its_own_share_new_records_005_old_records_02():
    """P25 (owner, 2026-11-08): ground_share judges new records at 0.05; nearest_nodes (the old records') keeps 0.2, so
    an old record is never rescored at 0.05 by a default."""
    segs = score.walkway_segments(GRAPHS["line"])
    assert (score.GROUND_SHARE_SHARE, score.NEAREST_NODES_SHARE, score.P24_GROUND_SHARE) == (0.05, 0.2, 0.2)
    assert score.START_CHECK_SHARE == score.GROUND_SHARE_SHARE
    assert score.GroundShare(segs, None).share == 0.05
    assert score.ground_share_verdict((50.0, 0.0), (50.0, 0.0), segs)["share"] == 0.05
    assert score.share_radius(segs, (50.0, 0.0)) == pytest.approx(2.5)        # 5 m of the 100 m line
    assert score.start_check_verdict(LINE[1], (1.0, 0.0), LINE)["share"] == 0.2
    assert score.start_check_allowed(10) == 2


def test_the_held_out_halves_are_fixed_by_the_starts_alone():
    """The split: keyed on each requested start (``start_key``, to the millimetre), dealt alternately in sha256 order,
    so it does not move with the rows' order, gives a start's episodes one half, is the same for two levels sharing
    their starts, and splits the starts evenly."""
    rng = random.Random(7)
    starts = [(rng.uniform(-500, 500), rng.uniform(-500, 500)) for _ in range(49)]
    keys = [score.start_key(*s) for s in starts] * 2                    # two episodes (two goals) per start
    halves = score.held_out_halves(keys)
    by_key = dict(zip(keys, halves))
    assert all(by_key[k] == h for k, h in zip(keys, halves))           # one start, one half
    assert sorted(by_key.values()).count(0) - sorted(by_key.values()).count(1) in (0, 1)
    for _ in range(5):                                                  # any row order: the same half per start
        order = list(range(len(keys)))
        rng.shuffle(order)
        shuffled = score.held_out_halves([keys[i] for i in order])
        assert all(shuffled[j] == by_key[keys[i]] for j, i in enumerate(order))
    assert score.start_key(1.00004, -2.0) == score.start_key(1.0, -2.00001) == "1.000,-2.000"
    assert score.start_key(-0.0001, 0.0) == "0.000,0.000"


def test_the_held_out_bar_is_chosen_on_one_half_and_tested_on_the_other():
    """A bar computed in-sample but labelled held-out would give 1.0 here: every start of one half sits at one spot
    and every start of the other at another, so the best point of the whole set passes half, the best point of either
    half passes all of that half and none of the other."""
    cands = np.asarray([[0.0, 0.0], [100.0, 0.0]])
    starts = [(0.0, 0.0), (0.5, 0.0), (100.0, 0.0), (100.5, 0.0)]
    radii = [1.0] * 4
    ho = score.held_out_blind_bar(starts, radii, cands, [0, 0, 1, 1])
    assert ho["status"] == "computed" and ho["bar"] == 0.0
    assert [(h["fit_rate"], h["test_rate"], h["point"]) for h in ho["halves"]] == [(1.0, 0.0, [0.0, 0.0]),
                                                                                  (1.0, 0.0, [100.0, 0.0])]
    assert score.blind_bar(starts, radii, cands)["pass_rate"] == 0.5
    mixed = score.held_out_blind_bar(starts, radii, cands, [0, 1, 0, 1])
    assert mixed["bar"] == 0.5                  # each half's point passes its twin in the other half, as in-sample
    one = score.held_out_blind_bar(starts[:2], radii[:2], cands, [0, 0])
    assert one["status"] == "not computed" and one["bar"] is None and "no episode" in one["why"]
    with pytest.raises(ValueError, match="one radius and one half"):
        score.held_out_blind_bar(starts, radii, cands, [0, 1])


def test_the_held_out_bar_is_the_mean_of_the_two_test_rates_not_the_pooled_rate():
    """Unequal halves (review N2): half 0 holds 1 start, half 1 holds 3. Chosen on half 0 (at 0), the point passes 1
    of half 1's 3 starts (1/3); chosen on half 1 (at 100, two of its three), it passes none of half 0's one (0). The bar
    is the plain mean of the two test rates, 1/6, the page's method, not the pooled 1 of 4 passes (1/4)."""
    cands = np.asarray([[0.0, 0.0], [100.0, 0.0]])
    starts = [(0.0, 0.0), (0.2, 0.0), (100.0, 0.0), (100.3, 0.0)]
    ho = score.held_out_blind_bar(starts, [1.0] * 4, cands, [0, 1, 1, 1])
    assert [(h["fit_episodes"], h["test_episodes"], h["test_rate"]) for h in ho["halves"]] == [
        (1, 3, pytest.approx(1 / 3)), (3, 1, 0.0)]
    assert ho["bar"] == pytest.approx(1 / 6) and ho["bar"] != pytest.approx(1 / 4)


def test_the_chance_corrected_score():
    """(pass - bar) / (1 - bar): kept when negative; no value, with a reason, for a bar of 1, an unknown bar or no
    pass rate."""
    assert score.chance_corrected(0.6, 0.2) == {"value": pytest.approx(0.5), "why": None}
    assert score.chance_corrected(0.1, 0.2)["value"] == pytest.approx(-0.125)
    assert score.chance_corrected(1.0, 1.0) == {"value": None,
                                                "why": "the held-out blind bar is 1: no room above blind guessing"}
    assert score.chance_corrected(0.5, None)["value"] is None
    assert score.chance_corrected(None, 0.2)["value"] is None


def test_area_c_s_held_out_bar_at_005():
    """The page's area C numbers (P25) with the built code, L1's 50 starts (L2's are the same): in-sample 0.26 at 0.05;
    held out with the page's even/odd split 0.16 (the page), with the built start-key split 0.20; at 0.2, in-sample
    0.68."""
    import json
    from mapnav_eval.paths import repo_root
    root = repo_root() / "data" / "truth" / "area_C"
    g = json.loads((root / "gt_graph" / "gt_graph.json").read_text())
    rows = [json.loads(x) for x in (root / "episodes" / "dev" / "episodes.jsonl").read_text().splitlines() if x]
    st = [(r["start"]["x"], r["start"]["y"]) for r in rows if r["map_level"] == "L1"]
    segs, cands = score.walkway_segments(g), score.blind_bar_candidates(g)
    radii = [score.share_radius(segs, s) for s in st]
    assert score.blind_bar(st, radii, cands)["pass_rate"] == pytest.approx(0.26)
    assert score.held_out_blind_bar(st, radii, cands, [i % 2 for i in range(50)])["bar"] == pytest.approx(0.16)
    halves = score.held_out_halves([score.start_key(*s) for s in st])
    assert score.held_out_blind_bar(st, radii, cands, halves)["bar"] == pytest.approx(0.20)
    wide = [score.share_radius(segs, s, 0.2) for s in st]
    assert score.blind_bar(st, wide, cands)["pass_rate"] == pytest.approx(0.68)
