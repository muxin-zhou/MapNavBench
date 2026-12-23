"""Stage 2's per-level attribution (``score.attribution``, H2): the content, grounding and reading-planning terms of a
model's arrivals at each ladder level, each a contrast of two rows on the same trips (a trip missing a row is left out
of every term), adding up to Ideal(M0) - Plain(Mk); their trip bootstrap intervals, deterministic under a seed and
the same draws for every term; the within-model partial Spearman r_s(I_world, SR | L*), checked against the residual
form of a partial correlation; the readers of a table and of scored records. Synthetic runs, CPU only."""
import json

import numpy as np
import pytest

from mapnav_eval import score
from mapnav_eval.score import attribution as A
from mapnav_eval.score import stats


def _rows(cells, model="m"):
    """Table rows from {(condition, level): [value per trip, ...]} over trips t00, t01, ...; None: no run."""
    out = []
    for (condition, level), values in cells.items():
        for i, v in enumerate(values):
            if v is not None:
                out.append({"trip": f"t{i:02d}", "level": level, "condition": condition,
                            "model": None if condition == "ideal" else model, "success": v})
    return out


def _runs(cells, model="m"):
    runs, skipped = A.runs_from_rows(_rows(cells, model))
    assert skipped == 0
    return runs


# Twelve trips. The ideal navigator arrives on every trip at M0 and on 9 at M2; told its pose, the model arrives on 6
# at M2, alone on 3.
HAND = {("ideal", "M0"): [1] * 12, ("ideal", "M2"): [1] * 9 + [0] * 3,
        ("true_pose", "M2"): [1] * 6 + [0] * 6, ("plain", "M2"): [1] * 3 + [0] * 9}


# ------------------------------------------------------------------------------------------------- the decomposition
def test_the_terms_of_a_hand_made_ladder_are_its_contrasts_and_add_up():
    got = A.decompose(_runs(HAND), levels=["M2"], resamples=2000)
    cell = got["models"]["m"]["M2"]
    assert cell["n_trips"] == 12 and cell["trips_left_out"] == []
    assert cell["means"] == {"ideal_m0": 1.0, "ideal": 0.75, "true_pose": 0.5, "plain": 0.25}
    assert cell["content_loss"]["estimate"] == 0.25                       # Ideal(M0) - Ideal(M2)
    assert cell["grounding_loss"]["estimate"] == 0.25                     # TruePose(M2) - Plain(M2)
    assert cell["reading_planning_residual"]["estimate"] == 0.25          # Ideal(M2) - TruePose(M2)
    assert cell["total"]["estimate"] == 0.75                              # Ideal(M0) - Plain(M2): their sum
    for term in (*A.TERMS, "total"):
        assert cell[term]["lo"] <= cell[term]["estimate"] <= cell[term]["hi"]
    assert got["ideal"] == {"M0": {"n_trips": 12, "mean": 1.0}, "M2": {"n_trips": 12, "mean": 0.75}}


def test_the_terms_add_up_to_the_total_on_any_runs_and_repeats():
    rng = np.random.default_rng(7)
    rows = []
    for t in range(15):
        for level in A.LEVELS:
            rows.append({"trip": f"t{t}", "level": level, "condition": "ideal", "success": float(rng.random() < 0.8)})
            for model in ("a", "b"):
                for cond in ("true_pose", "plain"):
                    for _ in range(int(rng.integers(1, 4))):              # one to three repeats
                        rows.append({"trip": f"t{t}", "level": level, "condition": cond, "model": model,
                                     "success": float(rng.random() < 0.5)})
    runs, _ = A.runs_from_rows(rows)
    got = A.decompose(runs, resamples=500)
    for model in ("a", "b"):
        for level in A.LEVELS:
            cell = got["models"][model][level]
            parts = sum(cell[term]["estimate"] for term in A.TERMS)
            assert parts == pytest.approx(cell["total"]["estimate"], abs=1e-5)
            means = cell["means"]
            assert cell["total"]["estimate"] == pytest.approx(means["ideal_m0"] - means["plain"], abs=1e-5)
    assert got["models"]["a"]["M0"]["content_loss"]["estimate"] == 0.0     # M0 against itself


def test_a_trip_missing_a_row_is_left_out_of_every_term():
    cells = {**HAND, ("true_pose", "M2"): [1] * 6 + [0] * 5 + [None]}       # t11 has no told-pose run at M2
    cell = A.decompose(_runs(cells), levels=["M2"], resamples=200)["models"]["m"]["M2"]
    assert cell["n_trips"] == 11 and cell["trips_left_out"] == ["t11"] and "t11" not in cell["trips"]
    assert cell["means"]["plain"] == pytest.approx(3 / 11, abs=1e-6)        # plain's mean on the same 11 trips
    cells = {**HAND, ("ideal", "M0"): [None] + [1] * 11}                    # and a trip the M0 ideal lacks
    cell = A.decompose(_runs(cells), levels=["M2"], resamples=200)["models"]["m"]["M2"]
    assert cell["trips_left_out"] == ["t00"] and cell["n_trips"] == 11


def test_a_trip_s_repeats_are_averaged_before_the_contrast():
    rows = _rows({("ideal", "M0"): [1] * 10, ("ideal", "M1"): [1] * 10, ("true_pose", "M1"): [1] * 10,
                  ("plain", "M1"): [0] * 10})
    rows += [{"trip": "t00", "level": "M1", "condition": "plain", "model": "m", "success": 1}] * 3   # 3 more of t00
    runs, _ = A.runs_from_rows(rows)
    cell = A.decompose(runs, levels=["M1"], resamples=200)["models"]["m"]["M1"]
    assert cell["means"]["plain"] == pytest.approx(0.75 / 10)               # t00: 3 of 4, the rest 0
    assert cell["grounding_loss"]["estimate"] == pytest.approx(1 - 0.075)


# ------------------------------------------------------------------------------------------------- the bootstrap
def test_the_interval_is_the_trip_bootstrap_s_under_its_seed_and_resamples():
    col = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 1.0]
    got = A.trip_bootstrap({"x": col, "y": [1 - v for v in col]}, seed=11, resamples=3000, min_trips=10)
    draws = np.random.default_rng(11).integers(0, len(col), size=(3000, len(col)))
    lo, hi = np.percentile(np.asarray(col)[draws].mean(axis=1), [2.5, 97.5])
    assert got["x"] == {"estimate": round(float(np.mean(col)), 6), "lo": round(float(lo), 6),
                        "hi": round(float(hi), 6), "interval": A.INTERVAL}
    assert got["y"]["lo"] == pytest.approx(1 - got["x"]["hi"]) and got["y"]["hi"] == pytest.approx(1 - got["x"]["lo"])
    assert A.trip_bootstrap({"x": col}, seed=11, resamples=3000) == A.trip_bootstrap({"x": col}, seed=11,
                                                                                      resamples=3000)
    assert A.trip_bootstrap({"x": col}, seed=12, resamples=3000)["x"]["lo"] != got["x"]["lo"] or \
        A.trip_bootstrap({"x": col}, seed=12, resamples=3000)["x"]["hi"] != got["x"]["hi"]


def test_too_few_trips_give_no_interval_and_no_trip_no_estimate():
    few = A.trip_bootstrap({"x": [1.0, 0.0, 1.0]}, min_trips=10)
    assert few["x"]["estimate"] == pytest.approx(2 / 3, abs=1e-6) and few["x"]["lo"] is None
    assert few["x"]["interval"] == "none: 3 trip(s); an interval needs at least 10"
    assert A.trip_bootstrap({"x": []})["x"]["estimate"] is None
    with pytest.raises(ValueError, match="different lengths"):
        A.trip_bootstrap({"x": [1.0], "y": [1.0, 0.0]})
    assert stats.MIN_BOOTSTRAP_EPISODES == 10 and stats.BOOTSTRAP_SEED == 20261021      # the defaults it takes


# ------------------------------------------------------------------------------------------------- partial Spearman
def _residual_partial(x, y, z):
    """The partial correlation as the correlation of the residuals of x's and y's ranks on z's (the reference)."""
    rx, ry, rz = (A.ranks(v) for v in (x, y, z))
    design = np.c_[np.ones(len(rz)), rz]
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    return float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey)))


def test_the_partial_spearman_is_the_correlation_of_the_ranks_residuals():
    rng = np.random.default_rng(3)
    for _ in range(20):
        x, y, z = rng.normal(size=25), rng.integers(0, 4, size=25) / 3.0, rng.normal(size=25)   # y with ties
        assert A.partial_spearman(x, y, z) == pytest.approx(_residual_partial(x, y, z), abs=1e-9)


def test_route_length_held_out_removes_a_correlation_it_alone_makes():
    """Load and rate each follow the route's length plus their own noise: strongly correlated with each other, not at
    all once the length is held out (over 200 draws the partial correlation's mean is within 0.03 of 0 and its 95 %
    band within 0.4; the correlation against a length-free control stays strong)."""
    held, plain = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        length = np.arange(1.0, 41.0)
        load = length + rng.normal(scale=3.0, size=40)
        rate = -length + rng.normal(scale=3.0, size=40)
        held.append(A.partial_spearman(load, rate, length))
        plain.append(A.partial_spearman(load, rate, rng.normal(size=40)))
    assert None not in held and abs(np.mean(held)) < 0.03 and np.percentile(np.abs(held), 95) < 0.4
    assert max(plain) < -0.8


def test_ranks_share_a_tie_s_mean_rank_and_an_undefined_correlation_is_none():
    from scipy.stats import rankdata
    assert A.ranks([3.0, 1.0, 2.0, 2.0]).tolist() == [4.0, 1.0, 2.5, 2.5]
    rng = np.random.default_rng(1)
    v = rng.integers(0, 5, size=40).astype(float)
    assert A.ranks(v).tolist() == rankdata(v).tolist()
    assert A.partial_spearman([1, 2, 3, 4], [1, 1, 1, 1], [4, 3, 1, 2]) is None    # a constant rank
    assert A.partial_spearman([1, 2, 3, 4], [2, 1, 4, 3], [1, 2, 3, 4]) is None    # z is x, whole
    assert A.partial_spearman([1, 2], [2, 1], [1, 2]) is None                      # too few values


def _sr_runs(n=14, model="m", left_out=()):
    rng = np.random.default_rng(9)
    rows = []
    for t in range(n):
        length, load = 20.0 + 5 * t, float(rng.integers(1, 9))
        for _ in range(3):
            rows.append({"trip": f"t{t:02d}", "level": "M1", "condition": "plain", "model": model,
                         "success": float(rng.random() < 0.6), "ref_length_m": length,
                         "i_world": None if f"t{t:02d}" in left_out else load})
    return A.runs_from_rows(rows)[0]


def test_within_model_partial_spearman_reads_each_trip_s_rate_and_its_interval_is_deterministic():
    runs = _sr_runs(left_out=("t03",))
    got = A.within_model_partial_spearman(runs, seed=4, resamples=500)
    block = got["m"]
    assert block["n_trips"] == 13 and block["trips_left_out"] == ["t03"]
    by_trip = {}
    for r in runs:
        if r.i_world is not None:
            by_trip.setdefault(r.trip, []).append(r)
    trips = sorted(by_trip)
    x = [by_trip[t][0].i_world for t in trips]
    y = [np.mean([r.value for r in by_trip[t]]) for t in trips]
    z = [by_trip[t][0].ref_length_m for t in trips]
    assert block["r_s"] == round(A.partial_spearman(x, y, z), 6)
    assert block["lo"] <= block["r_s"] <= block["hi"] or block["undefined_resamples"] > 0
    assert A.within_model_partial_spearman(runs, seed=4, resamples=500) == got
    assert block["conditions"] == ["plain"] and block["levels"] == list(A.LEVELS)


def test_a_trip_whose_runs_disagree_on_its_length_is_refused_and_ideal_is_no_model_s_row():
    runs = _sr_runs()
    bad = runs + [A.Run("t00", "M1", "plain", "m", 1.0, ref_length_m=999.0, i_world=runs[0].i_world)]
    with pytest.raises(ValueError, match="trip 't00': its runs give ref_length_m"):
        A.within_model_partial_spearman(bad)
    with pytest.raises(ValueError, match="conditions"):
        A.within_model_partial_spearman(runs, conditions=("ideal",))


# ------------------------------------------------------------------------------------------------- the readers
@pytest.mark.parametrize("given, want", [("M2", "M2"), ("L2", "M2"), (2, "M2"), ("0", "M0"), ("l4", "M4")])
def test_a_level_is_named_as_the_ladder_names_it(given, want):
    assert A.level_name(given) == want


@pytest.mark.parametrize("given", ["L5", "X", "", None, "M-1"])
def test_a_level_off_the_ladder_is_refused(given):
    with pytest.raises(ValueError, match="not a ladder level"):
        A.level_name(given)


@pytest.mark.parametrize("row, words", [
    ({"level": "M1", "condition": "plain", "model": "m", "success": 1}, "row 0: no trip"),
    ({"trip": "t", "level": "M1", "condition": "told", "model": "m", "success": 1}, "row 0: condition 'told'"),
    ({"trip": "t", "level": "L9", "condition": "plain", "model": "m", "success": 1}, "row 0: not a ladder level"),
    ({"trip": "t", "level": "M1", "condition": "plain", "success": 1}, "row 0: a plain row names its model"),
])
def test_a_malformed_row_is_refused_naming_it(row, words):
    with pytest.raises(ValueError, match=words):
        A.runs_from_rows([row])


def test_a_row_without_a_value_is_not_recorded_and_values_read_as_numbers():
    rows = [{"trip": "t", "level": "M1", "condition": "plain", "model": "m", "success": v}
            for v in (True, "false", "1", 0, 0.5, None, "", "n/a")]
    runs, skipped = A.runs_from_rows(rows)
    assert [r.value for r in runs] == [1.0, 0.0, 1.0, 0.0, 0.5] and skipped == 3
    ideal, _ = A.runs_from_rows([{"trip": "t", "level": "M0", "condition": "ideal", "model": "x", "success": 1}])
    assert ideal[0].model is None                                           # the ideal navigator is model-free


def _record(setting, success, level="L2", episode="e1", method="mip_nav", fc=None):
    r = score.new_record(method=method, episode_id=episode, run_id=f"{setting}-{episode}", seed=0, setting=setting,
                         map_level=level, models={"navigator": {"model": "claude-x", "backend": "claude"}})
    r["outcome"].update(success=success, ref_length_m=42.0)
    r["failure_class"] = fc
    return r


def test_scored_records_give_their_row_by_setting_and_their_model_by_method_and_roles():
    recs = [_record("U", True), _record("oracle-pose", False), _record("K", True), _record("U", True, fc="D"),
            _record("U", None, episode="e2"), _record("oracle-route", True, method="oracle_route")]
    runs, skipped = A.runs_from_records(recs)
    assert [(r.condition, r.level, r.trip, r.value, r.ref_length_m) for r in runs] == [
        ("plain", "M2", "e1", 1.0, 42.0), ("true_pose", "M2", "e1", 0.0, 42.0)]
    assert skipped == 1                                                     # e2's success unknown
    assert runs[0].model == "mip_nav:navigator=claude-x" == A.model_of(recs[0])
    runs, _ = A.runs_from_records(recs, setting_conditions={**A.SETTING_CONDITIONS, "oracle-route": "ideal"})
    assert ("ideal", None) in {(r.condition, r.model) for r in runs}


def test_a_trip_table_fills_what_the_runs_do_not_give_and_refuses_a_disagreement():
    runs = [A.Run("t1", "M1", "plain", "m", 1.0, ref_length_m=10.0)]
    filled = A.with_trips(runs, {"t1": {"i_world": "4", "ref_length_m": 10.0}})
    assert filled[0].i_world == 4.0 and filled[0].ref_length_m == 10.0
    with pytest.raises(ValueError, match="trip 't1': a run gives ref_length_m 10.0, the trip table 11.0"):
        A.with_trips(runs, {"t1": {"ref_length_m": 11}})


def test_the_document_names_its_schema_settings_and_terms():
    runs = _runs(HAND) + _sr_runs(model="m")
    doc = A.attribution(runs, levels=["M0", "M1", "M2"], seed=5, resamples=300, min_trips=10, not_recorded=2)
    assert doc["schema"] == A.SCHEMA and doc["metric"] == "success" and doc["not_recorded_runs"] == 2
    assert doc["bootstrap"] == {"seed": 5, "resamples": 300, "min_trips": 10, "unit": "trip", "interval": A.INTERVAL}
    assert set(doc["terms"]) == {*A.TERMS, "total"} and set(doc["models"]["m"]) == {"M1", "M2"}
    assert doc["partial_spearman"]["m"]["n_trips"] == 14
    json.dumps(doc, allow_nan=False)                                       # JSON as it is, no NaN
