"""Stage 2's world metrics (``mapnav_eval.score.closure``, registered in ``score.metrics.WORLD``): SPL against the
world's own L* (``spl_world``; ``spl`` in W0) and a closure world's turnaround telemetry (``entered_closed_corridor``,
``turnaround_depth_m`` d_c, ``turnaround_excess_m`` L - L_-^*, ``dc_over_l_minus``) read off the true trajectory and
the truth dump's ``world_rung.closure``; null where unknown, a malformed block refused; the record's schema, the row
summaries and the paired comparison carry them only where recorded, so records scored before them read as before."""
import copy

import numpy as np
import pytest

from mapnav_eval import score
from mapnav_eval.score import closure as C
from mapnav_eval.score import metrics, stats
from test_score import GOAL, _dump, _score

# One closed way along x: a dead end from its mouth at x = 0 to its gate at x = 10, 1 m to each side of y = 0 (the
# other side of the gate, mouth at x = 20, is the way's other half).
WEST = {"id": "c1-", "mouth": [0.0, 0.0], "gate": [10.0, 0.0], "half_width_m": 1.0}
EAST = {"id": "c1+", "mouth": [20.0, 0.0], "gate": [10.0, 0.0], "half_width_m": 1.0}
BLOCK = {"schema": C.SCHEMA, "closure": "c1", "gates": [[[10.0, -1.0], [10.0, 1.0]]], "corridors": [WEST, EAST],
         "rule": "test"}
WORLD = {"rung": "W_c1", "sha256": "c" * 64, "events": [], "barriers": {"slabs": 1, "ids": ["c1"], "sha256": "b" * 64},
         "ref_length_m": 15.0, "base_ref_length_m": 12.0, "scored_ref_length_m": 12.0, "closure": BLOCK}


def _record(success=True, walked=27.0, ref=12.0):
    r = score.new_record(method="m", episode_id="e", run_id="r", seed=1)
    r["outcome"].update(success=success, path_length_m=walked, ref_length_m=ref,
                        spl=None if success is None or walked is None else
                        (0.0 if not success else round(ref / max(walked, ref), 4)))
    return r


def _traj(*xy, t=None):
    """Rows (t, x, y, yaw) of the points ``xy``, one second apart unless ``t`` gives the times."""
    t = list(range(len(xy))) if t is None else t
    return np.array([[ti, x, y, 0.0] for ti, (x, y) in zip(t, xy)], float)


# ------------------------------------------------------------------------------------------------- spl_world
@pytest.mark.parametrize("doc, success, walked, want", [
    ({}, True, 30.0, 0.4),                                          # W0: the frozen L* (12), so spl
    ({"world_rung": {**WORLD, "ref_length_m": 27.0}}, True, 30.0, 0.9),   # the world's own L*
    ({"world_rung": {**WORLD, "ref_length_m": 27.0}}, True, 20.0, 1.0),   # a walk shorter than L_-^*: capped at 1
    ({"world_rung": {**WORLD, "ref_length_m": None}}, True, 30.0, None),  # a world whose L* is unknown
    ({"world_rung": WORLD}, False, 30.0, 0.0),                     # a failed run
    ({"world_rung": WORLD}, None, 30.0, None),                     # success unknown
    ({"world_rung": WORLD}, True, None, None),                     # its walk unknown
])
def test_spl_world_is_spl_in_w0_and_against_the_world_s_own_l_star_elsewhere(doc, success, walked, want):
    rec = _record(success, walked)
    assert C.spl_world(rec, doc) == want
    if not doc:
        assert C.spl_world(rec, doc) == rec["outcome"]["spl"]


# ------------------------------------------------------------------------------------------------- the depth
def test_a_walk_into_the_dead_end_and_back_has_its_depth_and_its_excess_is_twice_it():
    """Start 5 m before the mouth, walk 6 m into the corridor, back out and 10 m on to the goal: L_-^* (the start to
    the mouth, then to the goal) is 15 m, L 27 m, d_c 6 m and L - L_-^* = 12 m = 2 d_c (the bound, met exactly)."""
    traj = _traj((-5, 0), (0, 0), (3, 0.2), (6, 0), (3, -0.2), (0, 0), (0, -5), (0, -10))
    walked = float(np.sum(np.linalg.norm(np.diff(traj[:, 1:3], axis=0), axis=1)))
    rec = _record(True, round(walked, 3))
    got = C.turnaround(rec, {"world_rung": WORLD}, traj)
    assert got["depth_m"] == 6.0 and got["entered"] is True and got["corridor"] == "c1-"
    assert got["excess_m"] == pytest.approx(walked - 15.0, abs=1e-3)
    assert got["excess_m"] >= 2 * got["depth_m"] - 0.02
    assert got["dc_over_l_minus"] == round(6.0 / 15.0, 4) and got["ref_length_world_m"] == 15.0


def test_the_depth_counts_the_walked_segment_between_two_samples():
    """Both samples lie outside the band (1 m to each side); the walk between them crosses it at x 2.67 to 3.33."""
    got = C.corridor_depth(np.array([[2.0, 3.0], [4.0, -3.0]]), np.array([0.0, 1.0]), {
        "mouth": np.array([0.0, 0.0]), "gate": np.array([10.0, 0.0]), "half_width_m": 1.0})
    assert got == pytest.approx(10.0 / 3.0, abs=1e-6)


def test_a_rescue_s_jump_across_the_corridor_is_not_walked():
    """Two rows at one time are a rescue's jump: its line crosses the band, but nobody walked it."""
    traj = _traj((5, -6), (5, -3), (5, 3), (5, 6), t=[0, 1, 1, 2])   # at (5, -3) at t = 1, put back at (5, 3)
    got = C.turnaround(_record(), {"world_rung": WORLD}, traj)
    assert got["depth_m"] == 0.0 and got["entered"] is False and got["corridor"] is None
    walked_across = _traj((5, -3), (5, 3))                    # the same line walked: 5 m deep
    assert C.turnaround(_record(), {"world_rung": WORLD}, walked_across)["depth_m"] == 5.0


def test_grazing_the_mouth_on_the_way_past_is_no_entry_and_beside_the_band_is_not_inside():
    past = _traj((0.3, -5), (0.3, 5))                         # across the mouth, 0.3 m in
    got = C.turnaround(_record(), {"world_rung": WORLD}, past)
    assert got["depth_m"] == pytest.approx(0.3) and got["entered"] is False and got["corridor"] == "c1-"
    beside = _traj((0, 1.5), (8, 1.5))                       # along the corridor, 1.5 m off its axis: outside
    assert C.turnaround(_record(), {"world_rung": WORLD}, beside)["depth_m"] == 0.0
    assert C.ENTRY_DEPTH_M == 0.5
    deep = _traj((-1, 0), (C.ENTRY_DEPTH_M, 0))               # exactly the entry depth: an entry
    assert C.turnaround(_record(), {"world_rung": WORLD}, deep)["entered"] is True


def test_the_deepest_corridor_is_named_and_a_depth_never_exceeds_its_corridor():
    east = _traj((25, 0), (20, 0), (12.5, 0), (20, 0))          # into the east half from its mouth, 7.5 m
    got = C.turnaround(_record(), {"world_rung": WORLD}, east)
    assert got["depth_m"] == 7.5 and got["corridor"] == "c1+"
    through = _traj((-1, 0), (25, 0))                         # a line through both halves (W0 would allow it)
    assert C.turnaround(_record(), {"world_rung": WORLD}, through)["depth_m"] == 10.0


@pytest.mark.parametrize("doc, traj, want", [
    ({}, _traj((0, 0), (5, 0)), {"entered": None, "depth_m": None, "excess_m": None, "dc_over_l_minus": None}),
    ({"world_rung": {k: v for k, v in WORLD.items() if k != "closure"}}, _traj((0, 0), (5, 0)),
     {"entered": None, "depth_m": None, "excess_m": 12.0, "dc_over_l_minus": None}),   # a world without geometry
    ({"world_rung": WORLD}, None, {"entered": None, "depth_m": None, "excess_m": 12.0, "dc_over_l_minus": None}),
    ({"world_rung": {**WORLD, "ref_length_m": None}}, _traj((-1, 0), (4, 0)),
     {"entered": True, "depth_m": 4.0, "excess_m": None, "dc_over_l_minus": None}),    # L_-^* unknown
])
def test_each_value_is_null_where_its_inputs_are_unknown(doc, traj, want):
    got = C.turnaround(_record(walked=27.0), doc, traj)
    assert {k: got[k] for k in want} == want


@pytest.mark.parametrize("block, fault", [
    ({**BLOCK, "schema": "mapnav.closure_geometry/0"}, "is not a"),
    ({**BLOCK, "corridors": []}, "non-empty list"),
    ({**BLOCK, "corridors": [{**WEST, "mouth": [0.0]}]}, "mouth is not two finite numbers"),
    ({**BLOCK, "corridors": [{**WEST, "gate": [float("nan"), 0.0]}]}, "gate is not two finite numbers"),
    ({**BLOCK, "corridors": [{**WEST, "half_width_m": 0}]}, "half_width_m is not a positive number"),
    ({**BLOCK, "corridors": [{**WEST, "gate": [0.0, 0.0]}]}, "mouth is its gate"),
    ("not a block", "is not a"),
])
def test_a_malformed_closure_block_is_refused_naming_its_fault(block, fault):
    with pytest.raises(ValueError, match=fault):
        C.turnaround(_record(), {"world_rung": {**WORLD, "closure": block}}, _traj((0, 0), (1, 0)))


# ------------------------------------------------------------------------------------------------- scored records
def _closure_dump(tmp_path, world=WORLD):
    """A run in a closure world on area C's goal (its footprint at x 40 to 42): into the west corridor 6 m deep and
    back, then on to the goal."""
    traj = [{"t": i, "x": float(x), "y": float(y)} for i, (x, y) in
            enumerate([(-5, 0), (0, 0), (6, 0), (0, 0), (0, -5), (20, -5), (38, -1), (39, 0)])]
    return _dump(tmp_path / "wc", traj, GOAL, world_rung=world)


def test_a_scored_closure_world_run_carries_its_world_metrics_and_their_inputs_and_validates(tmp_path):
    rec, _ = _score(_closure_dump(tmp_path), True)
    values, out = rec["metrics"]["values"], rec["outcome"]
    assert out["success"] is True and out["ref_length_m"] == 12.0                     # the headline: W0's frozen L*
    walked, l_minus = out["path_length_m"], WORLD["ref_length_m"]
    assert values["spl_world"] == {"version": 1, "value": round(l_minus / max(walked, l_minus), 4)}
    assert values["spl_world"]["value"] != out["spl"]
    assert values["entered_closed_corridor"] == {"version": 1, "value": True}
    assert values["turnaround_depth_m"] == {"version": 1, "value": 6.0}
    assert values["turnaround_excess_m"] == {"version": 1, "value": round(walked - l_minus, 3)}
    assert values["dc_over_l_minus"] == {"version": 1, "value": round(6.0 / l_minus, 4)}
    assert rec["metrics"]["closure"] == {"schema": C.SCHEMA, "closure": "c1", "ref_length_world_m": 15.0,
                                         "corridor": "c1-", "entry_depth_m": 0.5, "rule": C.CORRIDOR_RULE}
    assert score.validate(rec) == []
    bad = copy.deepcopy(rec)
    bad["metrics"]["closure"]["entry_depth_m"] = -1
    assert any("metrics/closure" in e for e in score.validate(bad))
    bad = copy.deepcopy(rec)
    bad["metrics"]["closure"]["extra"] = 1
    assert any("metrics/closure" in e for e in score.validate(bad))


def test_a_w0_run_s_record_keeps_its_headline_and_its_spl_world_is_its_spl(tmp_path):
    traj = [{"t": i, "x": float(x), "y": 0.0} for i, x in enumerate((0, 20, 39))]
    rec, _ = _score(_dump(tmp_path / "w0", traj, GOAL), True)
    values = rec["metrics"]["values"]
    assert values["spl_world"]["value"] == rec["outcome"]["spl"] and "closure" not in rec["metrics"]
    assert all(values[k]["value"] is None for k in ("entered_closed_corridor", "turnaround_depth_m",
                                                    "turnaround_excess_m", "dc_over_l_minus"))


def test_the_world_metrics_are_optional_and_registered_beside_the_ladder():
    names = [m.name for m in metrics.WORLD]
    assert names == ["spl_world", "entered_closed_corridor", "turnaround_depth_m", "turnaround_excess_m",
                     "dc_over_l_minus"]
    assert all(m.optional and m.needs_truth and m.field is None and not m.paired for m in metrics.WORLD)
    assert [m.kind for m in metrics.WORLD] == ["mean", "rate", "mean", "mean", "mean"]
    assert all(metrics.REGISTRY[n] is m for n, m in zip(names, metrics.WORLD))
    assert not any(m.optional for m in metrics.LADDER + metrics.BESIDE)
    assert "closure.py" in score.episode.SCORER_FILES


from test_metrics import _row        # noqa: E402  (a row of 12 old-style records, the metrics block without these)
from test_pairing import _meta       # noqa: E402


def test_a_row_and_a_paired_comparison_report_an_optional_metric_only_where_recorded():
    """A row of records scored before the world metrics reads exactly as before (none of them); a row where one run
    recorded them carries them with the others not recorded; a paired comparison likewise."""
    old = _row(12)
    (row,) = stats.row_summaries(old, _meta(old))
    assert not any(m.name in row for m in metrics.WORLD)
    new = _row(12)
    for i, r in enumerate(new):
        if i < 11:
            r["metrics"]["values"].update({"spl_world": {"version": 1, "value": 0.5},
                                           "turnaround_depth_m": {"version": 1, "value": float(i)}})
    (row,) = stats.row_summaries(new, _meta(new))
    assert row["spl_world"]["estimate"] == 0.5 and row["spl_world"]["not_recorded_runs"] == 1
    assert row["turnaround_depth_m"]["estimate"] == pytest.approx(5.0)
    assert "entered_closed_corridor" not in row and "dc_over_l_minus" not in row
    a, b = _row(12), _row(12)
    pairs = {"pairs": list(zip(a, b)), "only_a": [], "only_b": [], "lost_class_d": [], "summary": {}}
    diff = stats.paired_difference(pairs)
    assert not any(m.name in diff["metrics"] for m in metrics.WORLD) and "spl" in diff["metrics"]
    for side, value in ((a, 0.5), (b, 0.25)):
        for r in side:
            r["metrics"]["values"]["spl_world"] = {"version": 1, "value": value}
    diff = stats.paired_difference(pairs)["metrics"]
    assert diff["spl_world"]["mean_difference"] == pytest.approx(0.25) and diff["spl_world"]["n"] == 12
    assert "turnaround_depth_m" not in diff
