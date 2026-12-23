"""analysis/clean_round: the clean round's analysis, fixed before its runs (its README.md). The statistics against known
answers and scipy; the test over goals keeps its 5 % when trips share goals, where a test that counts trips as
independent does not; a known effect is found as often as the power formula says; the one command on a made-up
folder of runs gives the numbers it was built to give, names both false-arrival rates and leaves the crossing-aware
progress out. CPU only, no model, no network."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "analysis" / "clean_round"
sys.path.insert(0, str(HERE))
import cr_static_scan as X  # noqa: E402
try:        # this checkout's packages first, whatever environment runs the tests (the coordinator, 18 Dec)
    X.use_checkout(ROOT)
except SystemExit as refused:
    raise ImportError(str(refused)) from None
import cr_closures as CL  # noqa: E402
import cr_goals as G  # noqa: E402
import cr_plan as P  # noqa: E402
import cr_power as W  # noqa: E402
import cr_stats as S  # noqa: E402
import cr_tables as T  # noqa: E402

CLEAN_COMMIT = "c1ea" * 10                                   # the made-up clean round's code commit
ROUND1_COMMIT = "584e7b4a8a33594c4387ac7897f64f517be35ce1"   # round 1's frozen code
ROUND_COMMIT = "3e95bf12d1e077151f81dbe636f5b969fc8dd0f7"    # the clean round's code (the freeze of 21 Dec 2026)
ROUND_PLAN_SHA256 = "0661e157483f3f3600f6a65e64dd2855432200c4808dabf14669b6ceb5d22b31"      # the plan the clean round runs: this public copy
ROUND_PLAN_SHA256_FROZEN = "36f58a7561ae13d1ca5ef05d5fe4779853b1c71002a74aab3ad71a60cdeafe60"   # its frozen original (kept by the authors; docs/PUBLIC_EXPORT.md)
REAL_IDENTITY = T.clean_round_identity
REAL_CLOSURE_TRIPS = T.plan_closure_trips


@pytest.fixture(autouse=True)
def _the_made_up_round_is_the_clean_round(monkeypatch):
    """The made-up results files name the plan "f00d" and their records the code commit CLEAN_COMMIT: the tests read
    them as the clean round's (the fence itself: test_no_run_of_another_round_or_plan_enters_the_tables)."""
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": CLEAN_COMMIT, "commit_named": CLEAN_COMMIT})
    # no made-up study reads the checkout's own judgment table (pinned at the official pass): a test names its own
    monkeypatch.setattr(T, "JUDGMENT_FILE", HERE / "no_judgment_in_a_test.json")
    # nor the checkout's closure record: a made-up round has the blocked-way pairs a test names (none otherwise)
    monkeypatch.setattr(T, "plan_closure_trips", lambda plan_file=None, root=None: {})


# ------------------------------------------------------------------------------------------------- the statistics
def test_the_t_test_and_its_interval_are_scipy_s():
    d = [0.5, -0.25, 1.0, 0.0, 0.75, 0.25, -0.5, 1.0]
    got = S.paired_t(d)
    ref = st.ttest_1samp(d, 0.0)
    assert got["p"] == pytest.approx(ref.pvalue) and got["t"] == pytest.approx(ref.statistic)
    half = st.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d))
    assert (got["lo"], got["hi"]) == pytest.approx((np.mean(d) - half, np.mean(d) + half))
    assert S.paired_t([0.3])["p"] is None and S.paired_t([0.2, 0.2])["p"] == 0.0


def test_the_sign_flip_p_is_exact_and_its_random_form_agrees():
    assert S.sign_flip([1, 1, 1, 1])["p"] == 2 / 16              # all four agree: the two extreme sign vectors
    assert S.sign_flip([1, -1])["p"] == 1.0
    assert S.sign_flip([0.0, 0.0, 0.0])["p"] == 1.0
    d = [0.9, 0.4, 0.3, -0.2, 0.7, 0.1, 0.5, -0.1, 0.6, 0.2]
    exact = S.sign_flip(d)
    drawn = S.sign_flip(d, exact_max=3, draws=40_000)
    assert exact["method"].startswith("exact") and drawn["method"].startswith("40000 random")
    assert drawn["p"] == pytest.approx(exact["p"], abs=0.006)


def test_holm_steps_down():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj == {"a": pytest.approx(0.03), "b": pytest.approx(0.06), "c": pytest.approx(0.06), "d": None}


def test_the_mde_is_the_difference_found_with_80_percent_power():
    for sd, n in ((0.3, 22), (0.45, 22), (0.2, 6)):
        assert S.power_at(S.mde(sd, n), sd, n) == pytest.approx(0.80, abs=0.02)


def test_repeats_are_averaged_then_trips_then_models():
    rows = [{"model": "a", "trip": "t1", "arm": "x", "v": 1}, {"model": "a", "trip": "t1", "arm": "x", "v": 0},
            {"model": "a", "trip": "t1", "arm": "y", "v": 0},
            {"model": "a", "trip": "t2", "arm": "x", "v": 1}, {"model": "a", "trip": "t2", "arm": "y", "v": 0},
            {"model": "b", "trip": "t1", "arm": "x", "v": 1}, {"model": "b", "trip": "t1", "arm": "y", "v": 1},
            {"model": "b", "trip": "t2", "arm": "x", "v": 1}, {"model": "b", "trip": "t2", "arm": "y", "v": 1},
            {"model": "b", "trip": "t3", "arm": "x", "v": 1}]                       # t3 lacks y: no contrast
    cells = S.cell_means(rows, "v")
    assert cells[("a", "t1", "x")] == (0.5, 2)
    per_trip = S.trip_contrasts(cells, {"x": 1.0, "y": -1.0})
    assert per_trip == {("a", "t1"): 0.5, ("a", "t2"): 1.0, ("b", "t1"): 0.0, ("b", "t2"): 0.0}
    goals = S.goal_values(per_trip, {"t1": "g", "t2": "g", "t3": "h"}, ["a", "b"])
    assert goals == {"g": pytest.approx((0.75 + 0.0) / 2)}                         # h: model a has none there


# ------------------------------------------------------------------------------------------------- made-up studies
def _study(rng, *, effect=0.0, tau=0.0, goals=22, models=2, runs=1):
    """One made-up study of the clean round's shape: ``goals`` goals of 1 to 3 trips (33 trips for 22), each trip
    its own success chance (between-trip spread), an arm effect per goal drawn around ``effect`` with sd ``tau``
    (trips of a goal share it), ``runs`` runs per cell, Bernoulli outcomes. Returns (goal values of the paired
    contrast b - a, the trip-level contrasts, the true goal effects after clipping the chances to [0, 1])."""
    sizes = ([2] * 11 + [1] * 11)[:goals] if goals == 22 else [1 + (g % 3) for g in range(goals)]
    goal_vals, trip_vals, truth = [], [], []
    for g, m_g in enumerate(sizes):
        delta = effect + tau * rng.standard_normal()
        per_model, true_model = [], []
        for _ in range(models):
            trips, true_trips = [], []
            for _ in range(m_g):
                base = rng.uniform(0.15, 0.85)
                pa, pb = base, float(np.clip(base + delta, 0.0, 1.0))
                c = rng.binomial(runs, pb) / runs - rng.binomial(runs, pa) / runs
                trips.append(c)
                true_trips.append(pb - pa)
                trip_vals.append(c)
            per_model.append(np.mean(trips))
            true_model.append(np.mean(true_trips))
        goal_vals.append(np.mean(per_model))
        truth.append(np.mean(true_model))
    return np.array(goal_vals), np.array(trip_vals), np.array(truth)


def test_the_test_over_goals_keeps_its_5_percent_where_counting_trips_does_not():
    """The null: no mean effect, but goals differ in it (tau 0.4) and trips of a goal share it. The t test and the
    sign flip over goals reject about 5 % of 1,500 studies; a t test that counts every trip and model as
    independent rejects more often (its units are not independent)."""
    rng = np.random.default_rng(7)
    rej_t = rej_sf = rej_naive = 0
    n = 1500
    for _ in range(n):
        g, t, _truth = _study(rng, effect=0.0, tau=0.4)
        rej_t += S.paired_t(g)["p"] < 0.05
        rej_sf += S.sign_flip(g, exact_max=0, draws=999, seed=int(rng.integers(1 << 30)))["p"] < 0.05
        rej_naive += st.ttest_1samp(t, 0.0).pvalue < 0.05
    assert 0.03 <= rej_t / n <= 0.07 and 0.03 <= rej_sf / n <= 0.07
    assert rej_naive / n > 0.09


def test_the_area_test_keeps_its_5_percent():
    rng = np.random.default_rng(11)
    hits = sum(S.paired_t(rng.normal(0, 0.2, 6))["p"] < 0.05 for _ in range(4000))
    assert 0.035 <= hits / 4000 <= 0.065
    assert S.sign_flip([0.1] * 6)["p"] == pytest.approx(2 / 64)          # its smallest p: every area agrees


def test_a_known_effect_is_found_as_often_as_the_power_formula_says():
    """Effect 0.25, tau 0.25, one run per cell: the estimate centres on the true effect (after the chances are
    clipped to [0, 1]), and the share of 800 studies whose goal test rejects is the noncentral-t power at the
    studies' own sd, within sampling error."""
    rng = np.random.default_rng(3)
    made = [_study(rng, effect=0.25, tau=0.25) for _ in range(800)]
    goals = [m[0] for m in made]
    means = np.array([g.mean() for g in goals])
    true = np.array([m[2].mean() for m in made])
    sd = float(np.sqrt(np.mean([g.var(ddof=1) for g in goals])))
    found = np.mean([S.paired_t(g)["p"] < 0.05 for g in goals])
    assert (means - true).mean() == pytest.approx(0.0, abs=0.01)            # unbiased
    assert true.mean() == pytest.approx(0.25, abs=0.05)
    assert found == pytest.approx(S.power_at(float(true.mean()), sd, 22), abs=0.06)


def test_holm_s_rows_are_cr_stats_holm():
    p = np.array([[0.01, 0.04, 0.03], [0.2, 0.001, 0.5], [0.04, 0.04, 0.01]])
    for row, adj in zip(p, W._holm_rows(p)):
        ref = S.holm(dict(enumerate(row.tolist())))
        assert adj.tolist() == pytest.approx([ref[i] for i in range(3)])


def test_the_chance_of_each_verdict_follows_holm_and_both_tests():
    """``cr_power.verdict_chance`` (Holm over a family; the secondary family's design): a large effect reads
    "difference" in nearly every made-up study; with no effect a member reads it in under 5 % (Holm over three),
    while its t test alone rejects in 5 %; the t test alone is found as often as the noncentral t says (the smallest
    differences' basis), Holm and the sign flip less often; a true zero with a small spread reads "no difference",
    except in the 5 % its t test rejects (cr_tables.verdict: a t test under 5 % never reads "no difference")."""
    big = W.verdict_chance([0.8, 0.8, 0.8], [0.3] * 3, np.eye(3), 22, draws=400, flips=999)
    assert all(r["difference"] > 0.99 for r in big)
    null = W.verdict_chance([0.0] * 3, [0.3] * 3, np.eye(3), 22, draws=3000, flips=999)
    assert all(r["difference"] < 0.035 and r["t_alone"] == pytest.approx(0.05, abs=0.015) for r in null)
    one = W.verdict_chance([0.2, 0.0, 0.0], [0.33] * 3, np.eye(3), 22, draws=4000, flips=999)[0]
    assert one["t_alone"] == pytest.approx(S.power_at(0.2, 0.33, 22), abs=0.025)
    assert one["difference"] < one["t_alone"] - 0.1
    tiny = W.verdict_chance([0.0], [0.05], [[1.0]], 22, draws=2000, flips=999)[0]
    assert tiny["no_difference"] == pytest.approx(1.0 - tiny["t_alone"]) and tiny["t_alone"] < 0.07
    assert tiny["difference"] + tiny["no_difference"] + tiny["inconclusive"] == pytest.approx(1.0)


def test_the_chance_of_each_step_of_the_fixed_order_is_gated_by_the_steps_before_it():
    """``cr_power.sequence_chance``: a step reads "difference" only with every step before it; a large first effect
    with nothing after reads at once and stops there (each later step under 5 %); with no first effect nothing after
    it can read; independent steps multiply; a step's own chance ("alone") is the t test and sign flip at 5 %."""
    eye = np.eye(4) * 0.3 ** 2
    first = W.sequence_chance([0.8, 0.0, 0.0, 0.0], eye, 21, draws=2000, flips=999)
    assert first[0]["difference"] > 0.99 and all(r["difference"] < 0.05 for r in first[1:])
    closed = W.sequence_chance([0.0, 0.8, 0.8, 0.8], eye, 21, draws=2000, flips=999)
    assert closed[1]["alone"] > 0.99 and all(r["difference"] <= closed[0]["alone"] for r in closed)
    mid = W.sequence_chance([0.2] * 4, eye, 21, draws=4000, flips=999)
    chances = [r["difference"] for r in mid]
    assert chances == sorted(chances, reverse=True) and mid[0]["difference"] == mid[0]["alone"]
    assert mid[3]["difference"] == pytest.approx(np.prod([r["alone"] for r in mid]), abs=0.03)
    assert all(r["wrong_sign"] < 0.01 for r in mid)


def test_the_fixed_order_s_chances_read_c_from_f_with_its_own_noise():
    """``cr_power.main_sequence`` on made-up old runs (two runs a cell, goals that differ): the spread of M1, F and I
    from the runs; C at each share of the told gain (1, 0.8, 0.7: the weak skill arm) is F with the told runs'
    noise replaced by its own (``c_model``): at share 1 its spread is F's and its correlation with F 1 - n_T / var F;
    the chances fall along the order, 22 goals find more than 20."""
    rng = np.random.default_rng(5)
    rows = []
    for g in range(22):
        hard = rng.normal(0.0, 0.15)
        for t in range(1 + g % 2):
            for model in P.MODELS:
                base = rng.uniform(0.25, 0.55)
                for arm in ("U/L0", "U/L1", "U/L3", "U/L4", "oracle-pose/L0", "oracle-pose/L1", "oracle-pose/L3",
                            "oracle-pose/L4"):
                    p = base + 0.2 * arm.endswith(("L0", "L1")) + (0.2 + hard) * arm.startswith("oracle")
                    for _ in range(2):
                        rows.append({"model": model, "trip": f"T{g}-{t}", "goal": f"g{g}", "arm": arm,
                                     "success": float(rng.random() < min(max(p, 0.0), 1.0))})
    seq = W.main_sequence(rows, {r["trip"]: r["goal"] for r in rows}, list(P.MODELS), draws=300, flips=199)
    assert seq["goals_in_data"] == 22 and set(seq["spread"]) == {"M1", "F", "I"}
    var_f, n_t = seq["spread"]["F"]["sd_r1"] ** 2, seq["noise_r1"]["told_sketch"]
    one = seq["c_model"]["1"]
    assert one["sd_r1"] ** 2 == pytest.approx(var_f, rel=1e-6) and one["corr_with_F"] == pytest.approx(1 - n_t / var_f,
                                                                                                       rel=1e-6)
    assert [seq["c_model"][k]["expected"] for k in ("1", "0.8", "0.7")] == pytest.approx([0.24, 0.192, 0.168])
    designs = {(d["goals"], d["c_share"]): d for d in seq["designs"]}
    assert sorted(designs) == [(g, c) for g in (20, 21, 22) for c in (0.7, 0.8, 1.0)]
    for d in seq["designs"]:
        got = [d["chance"][n]["difference"] for n in ("M1", "F", "C", "I")]
        assert got == sorted(got, reverse=True)
        assert d["mde"]["F"] == pytest.approx(S.mde(seq["spread"]["F"]["sd_r1"], d["goals"]))
    assert designs[(22, 1.0)]["mde"]["M1"] < designs[(21, 1.0)]["mde"]["M1"] < designs[(20, 1.0)]["mde"]["M1"]
    assert designs[(21, 0.7)]["mde"]["C"] < designs[(21, 1.0)]["mde"]["C"]       # a smaller true part spreads less


# ------------------------------------------------------------------------------------------------- the one command
ARMS = [("U", "none"), *[("U", lv) for lv in P.LEVELS], *[("oracle-pose", lv) for lv in P.LEVELS]]
TRIPS = {"T1-0001": "g1", "T1-0002": "g1", "T1-0003": "g2", "I13-0001": "g3", "I13-0002": "g4", "D-0001": "g5",
         "D-0002": "g6", "D-0003": "g6", "I24-0001": "g7", "I24-0002": "g8", "N02-0001": "g9"}


CONDITIONS = {"none": ("withheld", "map withheld"), "blank": ("blank", "blank map")}
MODEL_IDS = {"opus": "claude-opus-5-5", "astra": "gpt-6-astra"}


def _finalize(run):
    """The run's manifest, finalized, listing every file the command reads (``cr_tables.READ_FILES``)."""
    files = {}
    for rel in T.READ_FILES:
        if (run / rel).is_file():
            files[rel.as_posix()] = {"sha256": T._sha256(run / rel), "size": (run / rel).stat().st_size}
    (run / "manifest.json").write_text(json.dumps({"schema": "mapnav.run_manifest/1", "status": "finalized",
                                                   "files": files}))


def _write_run(root, trip, setting, level, model, repeat, success, *, declared=True, class_d=False, cost=1.0,
               label=None, ask=None, name=None, report_extra=None, integrity=None, rerun_of=None,
               commit=ROUND1_COMMIT):
    area, slot = trip.split("-")
    condition, cond_label = CONDITIONS.get(level, ("shown", None))
    ep_level = "L1" if level in CONDITIONS else level
    name = name or f"r_{setting}_{level}_{model}_{trip}_r{repeat}"
    run = root / name
    (run / "evaluation" / "trace").mkdir(parents=True)
    row_label = ", ".join(p for p in (cond_label, label) if p) or None
    rec = {"ids": {"episode_id": f"area_ml{area}-{ep_level}-test-{slot}", "setting": setting, "map_level": ep_level,
                   "row_label": row_label, "repeat": repeat, "run_id": name, "method_commit": commit,
                   "models": {"navigator": {"model": MODEL_IDS[model]}}},
           "outcome": {"success": success, "spl": 0.8 if success else 0.0, "declared_arrival": declared,
                       "false_arrival": declared and not success, "end_reason": "declared_arrival" if declared
                       else "budget:walk_m", "geodesic_progress_m": 3.0, "rerun": rerun_of is not None,
                       "supersedes": rerun_of},
           "failure_class": "D" if class_d else None, "cost": {"usd_list_equiv": cost},
           "integrity": integrity or {"leak_scan": "clean"}}
    (run / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    (run / "report.json").write_text(json.dumps({"config": {"options": {"map_condition": condition}},
                                                 "caps_check": {"cost_usd": {"priced": cost}}, **(report_extra or {})}))
    (run / "evaluation" / "trace" / "episode_truth.json").write_text(json.dumps({"goal": {"label_id": TRIPS[trip]}}))
    if ask is not None:            # (questions asked, seq of the first, model call, steps, walked before it)
        asked, seq, call, steps, walked = ask
        answers = [{"seq": seq, "question": 1, "steps": steps, "model_call": call}] if asked else []
        (run / "method").mkdir(parents=True, exist_ok=True)
        (run / "method" / "result.json").write_text(json.dumps({"ask_where": {"questions": 1, "asked": asked,
                                                                               "answered": min(asked, 1),
                                                                               "answers": answers}}))
        rows = [{"kind": "tool_result", "seq": 2, "data": {"tool": "step"}, "x": {"value": {"walked_total_m": 1.0}}},
                {"kind": "tool_result", "seq": seq - 1, "data": {"tool": "step"},
                 "x": {"value": {"walked_total_m": walked}}},
                {"kind": "tool_result", "seq": seq + 5, "data": {"tool": "step"}, "x": {"value": {"walked_total_m": 99.0}}}]
        (run / "method" / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _finalize(run)
    return name


def _folder(root):
    """Every trip x arm x model once: under U the detailed maps (L0, L1) succeed and the sketches (L3, L4) fail; told,
    every map succeeds; no map fails; L2 succeeds. M1 is 1, S1 0, the difference of differences 1, S2 1. Opus's
    sketch runs declare (false arrivals), astra's sketch runs end without declaring; plus a class-D run, and a run
    outside the six test areas (left out)."""
    _write_run(root, "N02-0001", "oracle-pose", "L0", "opus", 0, True)
    for trip in list(TRIPS)[:-1]:
        for setting, level in ARMS:
            for model in ("opus", "astra"):
                ok = setting == "oracle-pose" or level in ("L0", "L1", "L2")
                declared = ok or model == "opus"
                _write_run(root, trip, setting, level, model, 0, ok, declared=declared)
    _write_run(root, "T1-0001", "U", "L0", "opus", 1, False, class_d=True)


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_the_command_writes_every_table_with_the_answers_it_was_built_to_give(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    _folder(runs)
    res = subprocess.run([sys.executable, "-B", str(HERE / "cr_tables.py"), "--old-runs", str(runs), "--out",
                          str(out)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    made = {p.name for p in out.iterdir()}
    assert made - {T.SUBSET_FILE} == {"runs.csv", "cells.csv", "tests.csv", "plan.json", "summary.txt",
                                      "unparsed_lines.csv", "within_trip_noise.csv"}
    # the subsets' table is written with a judgment alone; run as a program, the command reads the checkout's pinned
    # one (from the freeze on), which the fixture above hides from the calls made inside this process only
    assert (T.SUBSET_FILE in made) == (ROOT / G.TS.JUDGMENT).is_file()
    assert (out / "unparsed_lines.csv").read_text().strip() == "file,lines"
    tests = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests.csv")}
    both = "opus+astra"
    m1, f, c, i = (tests[(n, both, "goals")] for n in P.MAIN)          # the fixed sequence M1 > F > C > I
    assert float(m1["estimate"]) == 1.0 and m1["n"] == "8" and m1["trips"] == "10" and m1["family"] == "main"
    assert m1["verdict"] == f["verdict"] == "difference, the first side higher" and float(f["estimate"]) == 1.0
    assert (m1["procedure"], m1["factor"], m1["p_t_adjusted"]) == ("main family, fixed order, 5 %: step 1 of 4", "1",
                                                                   m1["p_t"])
    assert c["note"].startswith("not run: no runs of oracle-ask-where/L3") and c["verdict"] == "not tested"
    assert float(i["estimate"]) == 1.0 and float(i["p_t"]) < 0.001                # I would read difference alone,
    assert (i["verdict"], i["gate"]) == ("not tested (gated)", "C did not read difference")   # but C closed the gate
    assert float(i["p_t_holm_for_comparison"]) < 0.01                             # its Holm p is shown, and not used
    s1 = tests[(next(iter(P.SECONDARY)), both, "goals")]
    assert float(s1["estimate"]) == 0.0 and s1["verdict"] == "no difference (within the margin)"
    assert tests[(next(iter(P.MAIN)), both, "areas")]["n"] == "4"                 # T1, D, I13, I24
    assert tests[(next(iter(P.MAIN)), "opus", "goals")]["family"] == "exploratory"
    runs_csv = {r["run"]: r for r in _read_csv(out / "runs.csv")}
    assert runs_csv["r_oracle-pose_L0_opus_N02-0001_r0"]["excluded"].startswith("not a test area")
    summary = (out / "summary.txt").read_text().splitlines()
    assert summary[0].startswith(f"inputs: --old-runs {runs}; --goals: not given; --verdicts: not given; --trips: "
                                 "not given")
    assert summary[1].startswith("goals: grouped as the runs")
    assert "runs read 222: used 220, class D 1, left out 1; trips 10, goals 8, areas 4" in summary
    cells = {(r["arm"], r["model"], r["place"]): r for r in _read_csv(out / "cells.csv")}
    u0 = cells[("U/L0", "opus", "all")]
    assert (u0["runs"], u0["class_d"], u0["success_k"]) == ("10", "1", "10")      # the class-D run counts in no rate
    u3 = cells[("U/L3", "opus+astra", "all")]
    assert float(u3["false_per_run"]) == 0.5 and float(u3["false_per_declared"]) == 1.0   # both named, both given
    assert json.loads(cells[("U/L3", "astra", "all")]["endings"]) == {"budget:walk_m": 10}
    assert cells[("U/L0", "opus", "indoors")]["trips"] == "4"
    tables = "".join(p.read_text() for p in out.iterdir() if p.suffix == ".csv")
    assert "geodesic" not in tables and "geodesic progress: in no table" in (out / "summary.txt").read_text()
    assert not any(f"g{i}" in tables for i in range(1, 9))          # goals named by trip ids, never by their labels
    plan = json.loads((out / "plan.json").read_text())
    assert plan["families"]["main"] == list(P.MAIN) and set(plan["sha256"]) >= {
        "cr_tables.py", "cr_stats.py", "cr_plan.py", "README.md", "goals.csv", "cr_goals.py", "driver_plan.json"}
    assert plan["inputs"] == summary[0] and plan["m3"] == "ask_where"
    assert plan["procedures"] == {"main": "main family, fixed order, 5 %",
                                  "secondary": "secondary family, Holm over nine, 5 %, secondary claims only"}


def test_verdicts_replace_old_outcomes_and_a_moved_goal_leaves_the_run_out(tmp_path):
    runs = tmp_path / "runs"
    a = _write_run(runs, "T1-0001", "U", "L3", "opus", 0, False)
    b = _write_run(runs, "T1-0002", "U", "L3", "opus", 0, False)
    verdicts = {a: {"success_new": "1", "spl_new": "0.5", "moved_goal": "0"}, b: {"moved_goal": "1"}}
    rows = {r["run"]: r for r in T.read_old_runs([runs], verdicts)}
    assert (rows[a]["success"], rows[a]["spl"], rows[a]["false_arrival"], rows[a]["excluded"]) == (True, 0.5, False, None)
    assert rows[b]["excluded"].startswith("its goal moved")
    # W2's rescore of 18 Dec 03:56 writes True/False: a moved goal still leaves the run out, an unmoved one is read
    verdicts = {a: {"success_new": "True", "spl_new": "0.5", "moved_goal": "False"}, b: {"moved_goal": "True"}}
    rows = {r["run"]: r for r in T.read_old_runs([runs], verdicts)}
    assert (rows[a]["success"], rows[a]["excluded"]) == (True, None) and rows[b]["excluded"].startswith("its goal moved")
    twice = tmp_path / "twice"
    _write_run(twice / "x", "T1-0001", "U", "L3", "opus", 0, False)
    _write_run(twice / "y", "T1-0001", "U", "L3", "opus", 0, False)
    with pytest.raises(SystemExit, match="found twice"):
        T.read_old_runs([twice])


def test_goals_are_named_by_their_first_trip_and_a_trip_of_two_goals_is_refused():
    rows = [{"trip": "T1-0002", "goal": "T1:x"}, {"trip": "T1-0001", "goal": "T1:x"}, {"trip": "T1-0003", "goal": "T1:y"}]
    assert T.goal_keys(rows) == {"T1-0002": "T1-0001", "T1-0001": "T1-0001", "T1-0003": "T1-0003"}
    with pytest.raises(SystemExit, match="two goals"):
        T.goal_keys(rows + [{"trip": "T1-0003", "goal": "T1:z"}])


def test_the_fixed_goal_table_is_checked_against_the_runs_own_goals():
    rows = [{"trip": "T1-0001", "goal": "T1:x"}, {"trip": "T1-0002", "goal": "T1:x"}, {"trip": "T1-0003", "goal": "T1:y"}]
    same = {"T1-0001": "T1-0001", "T1-0002": "T1-0001", "T1-0003": "T1-0003"}
    assert T.grouping_note(rows, same) == "goals: from --goals, which groups the trips as the runs' truth does"
    moved = {**same, "T1-0003": "T1-0001"}
    assert T.grouping_note(rows, moved).endswith("groups 1 trip(s) otherwise: T1-0003")
    assert T.grouping_note(rows, None).startswith("goals: grouped as the runs' truth")


W2_ROWS = Path(__import__("os").environ.get("MAPNAV_W2_ROWS", "/nonexistent"))     # W2's report (18 Dec, 04:36)


@pytest.mark.needs_held_out_data
@pytest.mark.skipif(not (ROOT / G.TS.JUDGMENT).is_file(), reason="needs held-out data/clean_round/judgment.json")
def test_the_goal_table_holds_the_driver_s_trips():
    """The goal table and the blocks' order are the ones the trip rule derives from the checkout's pinned judgment
    (``cr_goals.py choose --judgment data/clean_round/judgment.json``; the freeze of 21 Dec 2026: 31 trips, 22 goals,
    the six test areas), and the driver's main trip set is that list in that order (its plan reads the file). Derived
    again here, so that neither table is typed: a judgment that is not final has no set. The copy of the driver's plan
    beside the analysis was the driver's plan, byte for byte, until the round's own plan was pinned there (22 Dec 2026,
    while the round ran and before any of its results was read): since then it is the plan the round runs, held by its
    sha256, and it differs from the driver's plan only in what the freeze filled in (the watch's reference looks and
    limits, the gates' commit and scan, the money already booked)."""
    doc = json.loads((ROOT / G.TS.JUDGMENT).read_text(encoding="utf-8"))
    assert G.TS.unjudged_walks(doc) == []
    why = G.TS.trip_reasons(doc)
    derived = G.goals_for([t for t, w in why.items() if w.startswith("in")], {t: td["goal"] for t, td in doc["trips"].items()})
    assert sorted(derived) == sorted(G.TS.derived_trip_set(doc))
    with (HERE / "goals.csv").open(newline="") as fh:
        goals = {r["trip"]: r["goal"] for r in csv.DictReader(fh)}
    assert goals == derived
    plan = _driver_plan()["trip_sets"]["main"]["trips"]
    assert sorted(goals) == sorted(plan)
    assert len(goals) == 31 and len(set(goals.values())) == 22 and {t.split("-")[0] for t in goals} == set(P.AREAS)
    with (HERE / "trip_order.csv").open(newline="") as fh:
        order = sorted(csv.DictReader(fh), key=lambda r: int(r["block"]))
    assert [r["trip"] for r in order] == plan and all(r["goal"] == goals[r["trip"]] for r in order)
    assert order == [{k: str(v) for k, v in r.items()} for r in G.trip_order(derived, G.ORDER_SEED)]
    pinned = HERE / "driver_plan.json"
    assert hashlib.sha256(pinned.read_bytes()).hexdigest() == ROUND_PLAN_SHA256
    export = (ROOT / "docs" / "PUBLIC_EXPORT.md").read_text()     # both stated, the differences named
    assert ROUND_PLAN_SHA256 in export and ROUND_PLAN_SHA256_FROZEN in export and ROUND_PLAN_SHA256 != ROUND_PLAN_SHA256_FROZEN
    record, live = json.loads(pinned.read_text()), json.loads((ROOT / "scripts" / "clean_round_plan.json").read_text())
    assert {k for k in set(record) | set(live) if record.get(k) != live.get(k)} == {"watch", "gates", "money"}
    assert record["gates"]["commit"] == ROUND_COMMIT


@pytest.mark.skipif(not W2_ROWS.is_file(), reason="W2's report of 18 Dec is not on this machine")
def test_w2_s_report_is_not_the_goal_table_s_source_since_the_freeze(tmp_path):
    """Until the freeze goals.csv was made from W2's report (``cr_goals.py w2``: ``trip`` and ``goal_new``). The report
    was written before the final draw of 18 Dec and gives two trips of I24 a goal the rows of record do not hold
    (I24-0010 and I24-0011; docs/CLEAN_ROUND_TRIP_SET.md: a trip "is not moved to another goal"). The table of record
    is the judgment's (the test above), and the judging program reads each trip's goal off the rows. Held here: the
    two groupings differ on those two trips and on the six that share a goal with one of them in either, and on no
    other of the 60; ``w2`` still makes what W2's labels give for the plan's trips, which is no table of record."""
    doc = json.loads((ROOT / G.TS.JUDGMENT).read_text(encoding="utf-8"))
    rows_goal, w2 = {t: td["goal"] for t, td in doc["trips"].items()}, G.w2_labels(W2_ROWS)
    assert sorted(rows_goal) == sorted(w2) and len(w2) == 60
    of_its_goal = lambda goal_of, t: {u for u in goal_of if goal_of[u] == goal_of[t]}
    assert {t for t in w2 if of_its_goal(w2, t) != of_its_goal(rows_goal, t)} == {
        "I24-0001", "I24-0005", "I24-0008", "I24-0010",      # W2: I24-0010 with -0001; the rows: with -0005 and -0008
        "I24-0003", "I24-0004", "I24-0009", "I24-0011"}      # W2: I24-0011 with -0004 and -0009; the rows: with -0003
    out = tmp_path / "goals.csv"
    assert G.main(["w2", str(W2_ROWS), "--out", str(out)]) == 0
    with out.open(newline="") as fh:
        assert {r["trip"]: r["goal"] for r in csv.DictReader(fh)} == G.goals_for(
            G.plan_trips(HERE / "trip_order.csv"), w2)


def test_the_trip_set_follows_the_trip_rule():
    """The rule of 18 Dec (after Gemini's note 25): the draft's slots are the candidates, a sound one is in, at most
    two per goal (lowest slots first); a sound goal no sound draft trip reaches gets its lowest sound own-draw slot;
    T1-0001's goal stays out (DECISIONS O110) whatever the table says; a slot the table does not name is not sound."""
    labels = {"T1-0007": "a", "T1-0008": "a", "T1-0011": "a", "T1-0002": "a", "T1-0001": "h", "T1-0003": "h",
              "D-0010": "b", "D-0004": "b", "D-0001": "b", "I36-0001": "c", "I36-0005": "c", "I36-0003": "c",
              "I36-0007": "d", "I13-0005": "e"}
    sound = {"T1-0007": True, "T1-0008": True, "T1-0011": True, "T1-0002": True, "T1-0001": True, "T1-0003": True,
             "D-0010": False, "D-0004": True, "D-0001": True, "I36-0001": False, "I36-0005": True,
             "I36-0003": True, "I36-0007": False}
    why = G.choose(labels, sound)
    assert sorted(t for t, w in why.items() if w.startswith("in")) == ["D-0001", "I36-0003", "T1-0007", "T1-0008"]
    assert why["T1-0011"].startswith("out: sound draft trip 3 of its goal")
    assert why["T1-0002"] == "out: own draw; a sound draft trip reaches its goal"
    assert why["T1-0001"].endswith("(DECISIONS O110)") and why["T1-0003"].endswith("(DECISIONS O110)")
    assert why["D-0010"] == why["I13-0005"] == why["I36-0007"] == "out: a draft trip, not sound"
    assert why["D-0001"] == why["I36-0003"] == "in: own draw, the lowest sound slot of a sound goal no sound draft " \
        "trip reaches"                                    # D-0010 is not sound; I36's goal has no draft trip
    assert why["D-0004"] == "out: own draw; its goal has its trip (D-0001, a lower sound slot)"
    assert why["I36-0001"] == "out: own draw, not sound" and why["I36-0005"].endswith("(I36-0003, a lower sound slot)")
    assert [G.is_draft(t) for t in ("BUDAPEST1-0006", "BUDAPEST1-0007", "I13-0001", "T1-0006", "T1-0007",
                                    "D-0012", "I24-0008", "I36-0005")] == [True, False, True, False, True, True,
                                                                           True, False]


def test_choose_reads_the_judgment_table_as_the_driver_s_check_does(tmp_path):
    """``choose --judgment``: the goals and the soundness come from a judgment table (mapnav_runner.trip_set's form),
    and the trips it puts in are the set the clean round driver's check derives from it (``derived_trip_set``)."""
    from mapnav_runner import trip_set as TS
    trips = {}
    for a, n in {"BUDAPEST1": 6, "I13": 6, "T1": 12, "D": 12, "I24": 12, "I36": 12}.items():
        for s in range(1, n + 1):
            trips[f"{a}-{s:04d}"] = {"goal": f"{a}-G{(s - 1) % (n // 2) + 1}", "free_walk": "arrived",
                                     "walk_commit": "c" * 40,
                                     "levels": {L: {"rule1": "ok", "rule3": "ok", "rule6": "n/a"} for L in TS.LEVELS}}
    trips["I24-0011"]["levels"]["L0"]["rule3"] = "fail"           # I24-G5's one draft trip is out
    areas = ("BUDAPEST1", "I13", "T1", "D", "I24", "I36")
    doc = {"schema": TS.JUDGMENT_SCHEMA, "head": "a" * 40, "walks_heads": ["c" * 40], "texts": "b" * 8,
           "store": "store_of_record", "rows": {f"ml{a}": "0" * 64 for a in areas},
           "tables": {f"ml{a}": "2" * 64 for a in areas},
           "import_log": "1" * 64, "decision": "the coordinator of the clean round", "trips": trips}
    table = tmp_path / "judgment.json"
    table.write_text(json.dumps(doc))
    assert G.main(["choose", "--judgment", str(table), "--out-dir", str(tmp_path / "out")]) == 0
    why = {r["trip"]: r["why"] for r in _read_csv(tmp_path / "out" / "trips.csv")}
    assert sorted(t for t, w in why.items() if w.startswith("in")) == sorted(TS.derived_trip_set(doc))
    assert why["I24-0011"] == "out: a draft trip, not sound" and why["I24-0005"].startswith("in: own draw")
    # a judgment that is not final is refused: a trip without its walk would count as out, and another trip of its
    # goal would take its place in the order the plan follows (the second reviewer's note 92)
    trips["D-0008"].update(free_walk=None, walk_commit=None)
    table.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match=r"the judgment is not final: 1 of the trips .* \(D-0008\)"):
        G.main(["choose", "--judgment", str(table), "--out-dir", str(tmp_path / "open")])
    assert not (tmp_path / "open").exists()
    assert G.main(["choose", "--judgment", str(table), "--out-dir", str(tmp_path / "open"), "--provisional"]) == 0
    assert sorted(p.name for p in (tmp_path / "open").iterdir()) == \
        ["provisional_goals.csv", "provisional_trip_order.csv", "provisional_trips.csv"]
    trips["D-0008"].update(free_walk="arrived", walk_commit="c" * 40)
    doc.pop("import_log")
    table.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="the judgment table is refused"):
        G.main(["choose", "--judgment", str(table), "--out-dir", str(tmp_path / "out2")])


@pytest.mark.skipif(not W2_ROWS.is_file(), reason="W2's final rows are not on this machine")
def test_the_coordinator_s_example_of_the_trip_rule_on_w2_s_goals(tmp_path):
    """On W2's goals: with every slot sound but the five unsound goals W2 names (I24's three, and the goals of
    T1-0001 and I13-0005 kept unsound here), BUDAPEST1-0004, T1-0011 and T1-0012 are out and D-0010, I36-0001 come
    in: 33 trips, 23 goals; with I13-0005 sound too, 24 goals, the most the coordinator expects (18 Dec)."""
    labels = G.w2_labels(W2_ROWS)
    unsound = {"I24-0003", "I24-0005", "I24-0008", "I13-0005"}
    table = tmp_path / "trips60.csv"
    for extra_sound, trips, goals in ((set(), 32, 23), ({"I13-0005"}, 33, 24)):
        rows = ["trip,goal_sound,fails," + G.DRAFT_COLUMN]
        rows += [f"{t},{t not in unsound or t in extra_sound},,{'draft trip' if G.is_draft(t) else 'own draw'}"
                 for t in labels]
        table.write_text("\n".join(rows) + "\n")
        out = tmp_path / f"out{trips}"
        assert G.main(["choose", str(W2_ROWS), "--sound", str(table), "--out-dir", str(out)]) == 0
        why = {r["trip"]: r["why"] for r in _read_csv(out / "trips.csv")}
        assert sorted(t for t, w in why.items() if w.startswith("out: sound draft trip")) == \
            ["BUDAPEST1-0004", "T1-0011", "T1-0012"]
        assert why["D-0010"] == "in: a sound draft trip" and why["I36-0001"].startswith("in: own draw")
        assert why["D-0004"].startswith("out: own draw") and why["T1-0001"].endswith("(DECISIONS O110)")
        goal = {r["trip"]: r["goal"] for r in _read_csv(out / "goals.csv")}
        assert (len(goal), len(set(goal.values()))) == (trips, goals)
        order = _read_csv(out / "trip_order.csv")
        assert sorted(r["trip"] for r in order) == sorted(goal) and {r["goal_round"] for r in order[:goals]} == {"1"}
    table.write_text("trip,sound," + G.DRAFT_COLUMN + "\nT1-0007,true,own draw\n")
    with pytest.raises(SystemExit, match="the draft's slots"):
        G.read_sound(table)


def test_the_block_order_puts_one_trip_of_every_goal_first_and_lets_the_areas_take_turns():
    """``cr_goals.trip_order``: every trip once; round r holds the r-th trip (slot order) of every goal that has
    one; within a round no area gives two blocks running while another area still has a goal in that round; the
    same seed gives the same order."""
    goal = {"A-0001": "A-0001", "A-0003": "A-0001", "A-0002": "A-0002", "B-0001": "B-0001", "B-0004": "B-0004",
            "B-0005": "B-0004", "B-0006": "B-0004", "C-0002": "C-0002"}
    order = G.trip_order(goal)
    assert order == G.trip_order(goal) and sorted(r["trip"] for r in order) == sorted(goal)
    assert [r["goal_round"] for r in order] == [1] * 5 + [2, 2] + [3]
    assert {r["goal"] for r in order[:5]} == set(goal.values())
    assert [r["trip"] for r in order if r["goal"] == "B-0004"] == ["B-0004", "B-0005", "B-0006"]
    first = [r["area"] for r in order[:5]]
    assert all(a != b or first[i + 1:].count(a) == len(first) - i - 1 for i, (a, b) in enumerate(zip(first, first[1:])))
    assert G.trip_order(goal, seed=1) != order or len({r["area"] for r in order}) < 2


# ------------------------------------------------------------------------------------------------- the blocked ways
def _closure_table(path):
    """6 closures x 3 goals, both models: drawing the way gives SPL 0.7 open and 0.3 blocked; leaving it out 0.6
    either way (cost 0.1, gain 0.3, p* = 0.25)."""
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "pair", "closure", "goal", "map", "world", "model", "spl"])
        i = 0
        for c in range(6):
            for g in range(3):
                for mp, world, spl in (("M0", "open", 0.7), ("M0-", "open", 0.6), ("M0", "blocked", 0.3),
                                       ("M0-", "blocked", 0.6)):
                    for model in ("opus", "astra"):
                        noise = 0.02 * (c % 3 - 1) if mp == "M0" else 0.0
                        w.writerow([i, f"p{c}{g}", f"c{c}", f"g{g}", mp, world, model, spl + noise])
                        i += 1
    return path


def _named(rows, models="opus+astra"):
    return {r["comparison"]: r for r in rows if r["models"] == models}


def test_the_blocked_way_arm_s_cost_gain_and_break_even(tmp_path):
    """Cost 0.1, gain 0.3, p* = 0.25; with 6 closures the tests run over the closures (the rule, 6 or more), and the
    pair test and the closures' own lines are printed beside."""
    path = _closure_table(tmp_path / "closures.csv")
    rows = _named(CL.tests_from(path))
    cost, gain = rows[P.CLOSURE_SECONDARY[0]], rows[P.CLOSURE_SECONDARY[1]]
    p_star = rows["B3 break-even closure probability p*"]
    assert cost["estimate"] == pytest.approx(0.1) and gain["estimate"] == pytest.approx(0.3)
    assert cost["units"] == "detours" and cost["n"] == 6 and cost["family"] == "secondary"
    assert cost["p_sign_flip"] == pytest.approx(2 / 64) and cost["boot"].startswith("crossed")
    beside = rows[P.CLOSURE_SECONDARY[0] + " [over pairs]"]
    assert (beside["units"], beside["n"], beside["family"]) == ("pairs", 18, "exploratory")
    assert rows[P.CLOSURE_SECONDARY[0] + " [detour c0]"]["family"] == "exploratory"
    assert p_star["estimate"] == pytest.approx(0.25) and p_star["boot_lo"] <= 0.25 <= p_star["boot_hi"]
    assert "0.39" in p_star["note"] and "0.59" in p_star["note"] and "0.75" in p_star["note"]
    assert CL.break_even(0.1, -0.2) is None and CL.break_even(0.1, 0.3) == pytest.approx(0.25)


def _closure_runs(path, closures, *, cost=0.1, gain=0.3, twin=None, extra=None):
    """Made-up runs of the blocked-way arm: ``closures`` {closure: pairs}, each pair its own trip (``twin``: the first
    pair of the second closure is on the first closure's first trip), both models; the cost and gain vary a little
    by pair. ``extra`` {pair: (predicted, observed)}: in the blocked world (L* 40 m) the way left out walks 42 m,
    the way drawn 42 m plus the observed detour."""
    lines, i = [], 0
    for c, n in closures.items():
        for k in range(n):
            start = f"t{c}{k}"
            if twin and c == twin[1] and k == 0:
                start = f"t{twin[0]}0"
            pair = f"{start}:{c}"
            wobble = 0.01 * (k % 3 - 1)
            for model in ("opus", "astra"):
                for mp, world, spl in (("M0", "open", 0.7), ("M0-", "open", 0.7 - cost - wobble),
                                       ("M0", "blocked", 0.3), ("M0-", "blocked", 0.3 + gain + wobble)):
                    ext = (extra or {}).get(pair)
                    walked = 42.0 + (ext[1] if ext and mp == "M0" and world == "blocked" else 0.0)
                    lines.append([i, pair, c, start, "g1", mp, world, model, spl, True, walked, 40.0])
                    i += 1
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "pair", "closure", "start", "goal", "map", "world", "model", "spl", "success",
                    "path_length_m", "ref_length_m"])
        w.writerows(lines)
    return path


def test_with_fewer_than_six_closures_the_pairs_are_the_units_and_the_closures_a_description(tmp_path):
    """4 closures of 4, 4, 5 and 5 pairs: B1 and B2 over the 18 pairs (the exact sign flip over 2^18 vectors: every
    pair positive gives 2/2^18), one line per detour (each closure its own, without unit ids) marked descriptive;
    each model alone in its own lines."""
    path = _closure_runs(tmp_path / "c.csv", {"e1": 4, "e2": 4, "e3": 5, "e4": 5})
    rows = _named(CL.tests_from(path))
    cost = rows[P.CLOSURE_SECONDARY[0]]
    assert (cost["units"], cost["n"], cost["pairs"], cost["closures"]) == ("pairs", 18, 18, 4)
    assert cost["estimate"] == pytest.approx(0.1, abs=0.01) and cost["p_sign_flip"] == pytest.approx(2 / 2 ** 18)
    assert cost["note"].startswith("detours fixed (4 < 6)") and cost["family"] == "secondary"
    by = [r for n, r in rows.items() if n.startswith(P.CLOSURE_SECONDARY[0] + " [detour ")]
    assert len(by) == 4 and {r["family"] for r in by} == {"descriptive"} and {r["n"] for r in by} == {4, 5}
    assert T.verdict({**by[0], "p_t": None}) == "descriptive"
    alone = _named(CL.tests_from(path), "opus")[P.CLOSURE_SECONDARY[0]]
    assert alone["family"] == "exploratory" and alone["n"] == 18
    assert CL.unit_rule(5) == "pairs" and CL.unit_rule(6) == "detours"


def test_a_trip_under_two_closures_is_refused_unless_the_plan_shares_it_and_then_one_pair_per_trip_is_kept(tmp_path):
    """Every pair has its own trip (the coordinator, 18 Dec): a trip under two closures is refused, unless the plan
    shares trips on purpose; then it is two pairs, and a second analysis keeps one pair per trip."""
    path = _closure_runs(tmp_path / "c.csv", {"e1": 4, "e2": 4, "e3": 4, "e4": 4}, twin=("e1", "e2"))
    with pytest.raises(SystemExit, match=r"trips with two pairs \(te10\)"):
        CL.tests_from(path)
    rows = _named(CL.tests_from(path, shared_trips=True))
    assert rows["B the claim is about"]["note"].endswith("trips shared on purpose: te10")
    assert rows[P.CLOSURE_SECONDARY[0]]["n"] == 16
    once = rows[P.CLOSURE_SECONDARY[0] + " [one pair per trip]"]
    assert once["n"] == 15 and once["note"].startswith("one pair per trip, drawn with seed 20261218: 1 pair(s)")
    pairs = CL.pair_values(CL.pair_effects(CL.read_table(path)), ["opus", "astra"])
    kept = CL.one_pair_per_trip(pairs)
    assert len(kept) == 15 and kept == CL.one_pair_per_trip(pairs)              # the plan's seed: the same draw
    assert sum(p.startswith("te10:") for p in kept) == 1


def test_the_claim_names_its_blocked_ways_and_a_pair_mean_is_a_closure_mean_only_with_even_pairs(tmp_path):
    even = _named(CL.tests_from(_closure_runs(tmp_path / "a.csv", {"e1": 4, "e2": 4, "e3": 4, "e4": 4})))
    assert even["B the claim is about"]["note"] == (f"these four detours to one goal in one building ({CL.SIGHT_WORDS}); "
                                                    "the pair mean is the mean of the detour means too (4 pairs per "
                                                    "detour); each closure its own detour (no unit ids given); rule S "
                                                    "not checked (no sight line in the predictions); every trip has "
                                                    "one pair")
    assert f"these four detours to one goal in one building ({CL.SIGHT_WORDS})" in even[P.CLOSURE_SECONDARY[0]]["note"]
    uneven = _named(CL.tests_from(_closure_runs(tmp_path / "b.csv", {"e1": 4, "e2": 4, "e3": 5, "e4": 5})))
    assert "the pair mean, not the mean of the detour means (pairs per detour: e1 4, e2 4, e3 5, e4 5)" in \
        uneven["B the claim is about"]["note"]
    eight = _named(CL.tests_from(_closure_runs(tmp_path / "c.csv", {f"e{i}": 2 for i in range(1, 9)})))
    assert eight["B the claim is about"]["note"].startswith("detours like these (8 detours as units; closures")


def test_the_depth_into_the_blocked_branch_is_measured_on_every_run():
    """The branch runs 10 m along x from the junction; width 1 m. A robot that walks 6 m in and turns: entered, depth
    6, 4 m short of the slab; one that touches the slab: depth 10; one that stays by the junction or walks a parallel
    way 2 m off: not entered; nor one that reaches floor across a wall beside the branch (W9, 18 Dec)."""
    branch = [[0.05 * i, 0.0] for i in range(201)]
    walk_in = [(x / 10, 0.3) for x in range(-20, 61)] + [(x / 10, 0.3) for x in range(60, -21, -1)]
    assert CL.branch_depth(walk_in, branch, 1.0) == {"entered": True, "depth_m": pytest.approx(6.0),
                                                     "short_of_slab_m": pytest.approx(4.0),
                                                     "branch_m": pytest.approx(10.0)}
    assert CL.branch_depth([(x / 10, 0.0) for x in range(0, 101)], branch, 1.0)["depth_m"] == pytest.approx(10.0)
    assert CL.branch_depth([(0.5, 0.2), (-3.0, 0.0)], branch, 1.0)["entered"] is False
    assert CL.branch_depth([(x / 10, 2.0) for x in range(0, 101)], branch, 1.0)["depth_m"] == 0.0
    # W9's two guards: floor beyond the slab line is not the branch (a robot that comes round by the detour), and
    # where the blocked world's own shortest walk runs beside the branch for 3 m, entering means 1 m beyond that
    beyond = [(x / 10, 0.2) for x in range(130, 104, -1)]
    assert CL.branch_depth(beyond, branch, 1.0)["depth_m"] == pytest.approx(10.0)
    assert CL.branch_depth(beyond, branch, 1.0, slab_line=[[10.25, -2.0], [10.25, 2.0]])["entered"] is False
    # in open floor a robot may enter the band at an angle, past the junction: it entered
    angled = [(x / 10, -3.0 + x / 10) for x in range(0, 31)] + [(x / 10, 0.0) for x in range(31, 71)]
    assert CL.branch_depth(angled, branch, 1.0)["depth_m"] == pytest.approx(7.0)
    # W9's three pairs with floor in the band across a wall (W9, 18 Dec): beside that stretch of the line, a parallel
    # way 0.8 m off from 3.3 m on, or the next room at the touch point, is reached from elsewhere and does not count;
    # a robot that came in from the junction's end counts there, and one that stepped out of the band keeps what it
    # walked, not what it reaches again from outside
    wall = {"other_way_within_w": {"cells": 575, "beyond_slab": 254, "stretch_m": [3.3, 8.35]}}
    assert CL.across_wall_stretch(wall) == (3.3, 8.35)
    assert CL.across_wall_stretch({"other_way_within_w": {"cells": 220, "beyond_slab": 220, "stretch_m": [5, 5]}}) is None
    # W9's new field: the stretch of the cells on J's side alone, read in place of the stretch of all
    mixed = {"cells": 228, "beyond_slab": 221, "stretch_m": [3.2, 12.15]}
    assert CL.across_wall_stretch({"other_way_within_w": {**mixed, "stretch_m_j_side": [6.0, 6.5]}}) == (6.0, 6.5)
    assert CL.across_wall_stretch({"other_way_within_w": {**mixed, "stretch_m_j_side": None}}) is None
    parallel = [(3.3, 3.0), (3.3, 2.0)] + [(x / 10, 0.8) for x in range(33, 84)]
    assert CL.branch_depth(parallel, branch, 1.0)["depth_m"] == pytest.approx(8.3)            # the fault W9 found
    assert CL.branch_depth(parallel, branch, 1.0, across_wall_m=(3.3, 8.35))["depth_m"] == 0.0
    assert CL.branch_depth(angled, branch, 1.0, across_wall_m=(3.3, 8.35))["depth_m"] == pytest.approx(7.0)
    out_and_back = walk_in[:61] + [(4.0, 2.0), (7.0, 2.0)] + [(7.0, 0.5), (8.0, 0.5)]
    assert CL.branch_depth(out_and_back, branch, 1.0, across_wall_m=(3.3, 8.35))["depth_m"] == pytest.approx(4.0)
    room = [(10.1, 3.0), (10.1, 1.5)] + [(10.1, 0.9 - x / 20) for x in range(0, 5)]
    slab = [[10.25, -2.0], [10.25, 2.0]]
    assert CL.branch_depth(room, branch, 1.0, slab_line=slab)["entered"] is True              # the fault W9 found
    assert CL.branch_depth(room, branch, 1.0, slab_line=slab, across_wall_m=(10.0, 10.0))["entered"] is False
    assert CL.branch_depth(walk_in[:121], branch, 1.0, slab_line=slab, across_wall_m=(10.0, 10.0))["entered"]
    assert CL.branch_depth(walk_in[:56], branch, 1.0, baseline_m=3.0)["entered"] is False        # 3.5 m in
    assert CL.branch_depth(walk_in, branch, 1.0, baseline_m=3.0)["entered"] is True              # 6 m in
    assert CL.branch_depth(walk_in, branch, 1.0, baseline_m=9.5)["entered"] is None              # cannot tell


def test_b0_is_conditional_on_arrival_and_compares_the_two_map_arms_against_the_predicted_detour(tmp_path):
    """The way drawn walks 0.5 x 2 d_c + 2 m more than the way left out on every pair: the two-arm B0 has slope 0.5
    and intercept 2 m, the one-arm form (drawn minus L*) intercept 4 m; a (pair, model) whose run with the way drawn
    did not arrive in the blocked world is left out and listed with its predicted detour, and the matched share says
    so; first sight (half the detour) spans less than 10 m: no slope, the ratio alone. All descriptive."""
    predicted = {f"t{c}{k}:{c}": 4.0 + 3 * k + (1.5 if c == "e2" else 0) for c in ("e1", "e2", "e3", "e4")
                 for k in range(4)}
    extra = {p: (x, 2 + 0.5 * x) for p, x in predicted.items()}
    path = _closure_runs(tmp_path / "c.csv", {"e1": 4, "e2": 4, "e3": 4, "e4": 4}, extra=extra)
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        if r["pair"] == "te13:e1" and r["model"] == "astra" and r["map"] == "M0" and r["world"] == "blocked":
            r["success"], r["spl"] = "False", "0"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pred = tmp_path / "pred.csv"
    pred.write_text("pair,predicted_cost,predicted_gain,predicted_extra_m,predicted_extra_m_sight,Lc_m\n" + "".join(
        f"{p},0.1,0.3,{x},{x / 2},40\n" for p, x in predicted.items()))
    rows = _named(CL.tests_from(path, pred))
    b0 = rows[P.B0_NAME]
    assert (b0["family"], b0["matched"], b0["n"], b0["pairs"]) == ("descriptive", "31/32", 31, 16)
    assert b0["slope"] == pytest.approx(0.5) and b0["intercept"] == pytest.approx(2.0)
    assert b0["slope_lo"] <= 0.5 <= b0["slope_hi"] and b0["intercept_lo"] <= 2.0 <= b0["intercept_hi"]
    assert b0["note"].startswith("conditional on arrival; left out (did not arrive): te13:e1 (astra; predicted 13.0 m)")
    assert rows[P.B0_ONE_ARM_NAME]["intercept"] == pytest.approx(4.0)
    sight = rows[P.B0_NAME + " [first sight]"]
    assert sight["slope"] is None and "no slope: 16 pairs, predictions spanning 5.2 m" in sight["note"]
    assert sight["estimate"] == pytest.approx(sum(2 + 0.5 * x for p, x in predicted.items() for m in ("opus", "astra")
                                                  if (p, m) != ("te13:e1", "astra")) /
                                              sum(x / 2 for p, x in predicted.items() for m in ("opus", "astra")
                                                  if (p, m) != ("te13:e1", "astra")))
    alone = _named(CL.tests_from(path, pred), "astra")[P.B0_NAME]
    assert alone["matched"] == "15/16" and alone["slope"] == pytest.approx(0.5)
    assert T.verdict({**b0, "p_t": None}) == "descriptive"
    span = rows["B the range of the chosen pairs"]
    assert span["note"].startswith("16 pairs: d_c 2.0 / 4.6 / 7.2 m (min / median / max), d_c / L* 0.05 / 0.12 / 0.18")
    assert span["note"].endswith("spans 10.5 m: B0's slope can be printed (it needs 6 pairs and 10 m)")
    assert CL.main(["--predictions", str(pred)]) == 0                       # the range alone, before any run


def _design(path, closures=0, per=0, *, one_model=(), per_unit=1, layout=None):
    """A made-up blocked-way table of ``closures`` closures of ``per`` pairs, one goal, both models: closure i's cost
    0.08 + 0.01 (i mod 3), gain 0.25 + 0.02 i, a pair's wobble 0.01 k; the way drawn walks 2 m + half the predicted
    detour more than the way left out (predicted 3 m + 1.5 m per pair: past 10 m); in the blocked world the way
    drawn enters the branch 6 m (4 m short of the slab), the way left out never. ``one_model``: pairs with Opus's
    runs alone (the Astra half cut). ``per_unit``: closures per detour (W9's unit id: u0 holds e1 and e2 when 2).
    ``layout``: instead, (unit, pairs) of each closure in turn (e1, e2, ...)."""
    lines, pred, i, j = [], [], 0, 0
    for ci, (unit, n_pairs) in enumerate(layout or [(f"u{ci // per_unit}", per) for ci in range(closures)]):
        c = f"e{ci + 1}"
        for k in range(n_pairs):
            pair, x = f"t{c}{k}:{c}", 3.0 + 1.5 * j
            j += 1
            pred.append(f"{pair},0.1,0.3,0.2,0.25,{x},{x / 2},{x / 3},50,{50 + x},10,5,4,5,True\n")
            cost, gain = 0.08 + 0.01 * (ci % 3) + 0.01 * k, 0.25 + 0.02 * ci + 0.01 * k
            for model in ("opus", "astra"):
                if model == "astra" and pair in one_model:
                    continue
                for mp, world, spl in (("M0", "open", 0.7), ("M0-", "open", 0.7 - cost), ("M0", "blocked", 0.3),
                                       ("M0-", "blocked", 0.3 + gain)):
                    walked = 52.0 + (2 + 0.5 * x if (mp, world) == ("M0", "blocked") else 0.0)
                    depth = ((6.0, True, 4.0) if (mp, world) == ("M0", "blocked") else (0.0, False, 10.0)
                             if world == "blocked" else ("", "", ""))
                    lines.append([i, pair, c, unit, f"t{c}{k}", "g1", mp, world, model, spl, True, walked, 50.0,
                                  *depth])
                    i += 1
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "pair", "closure", "unit", "start", "goal", "map", "world", "model", "spl", "success",
                    "path_length_m", "ref_length_m", "depth_m", "entered", "short_of_slab_m"])
        w.writerows(lines)
    predictions = path.with_name("pred.csv")
    predictions.write_text("pair,predicted_cost,predicted_gain,predicted_gain_sight,predicted_gain_sight10,"
                           "predicted_extra_m,predicted_extra_m_sight,predicted_extra_m_sight10,L0_m,Lc_m,"
                           "depth_touch_m,depth_sight_m,depth_sight10_m,f_m,rule_S\n" + "".join(pred))
    return path, predictions


@pytest.mark.parametrize("closures, per, per_unit, units, n, claim", [
    (4, 4, 2, "pairs", 16, f"these two detours to one goal in one building (four slab positions; {CL.SIGHT_WORDS}); "
                           "the pair mean is the mean of the detour means too (8 pairs per detour)"),
    (8, 2, 1, "detours", 8, f"detours like these (8 detours as units; {CL.SIGHT_WORDS}), to one goal in one building; "
                            "the pair mean is the mean of the detour means too (2 pairs per detour)"),
    (9, 2, 1, "detours", 9, f"detours like these (9 detours as units; {CL.SIGHT_WORDS}), to one goal in one building; "
                            "the pair mean is the mean of the detour means too (2 pairs per detour)")])
def test_the_blocked_way_arm_works_alike_for_four_closures_of_four_and_eight_or_nine_of_two(
        tmp_path, closures, per, per_unit, units, n, claim):
    """The coordinator (18 Dec): the units are independent detours (W9's unit id beside the closure id), and the arm
    may be W9's fallback, 4 closures of 4 pairs on 2 detours (pairs as units; each detour's two slab positions give
    the same-detour dose line, B6), or 8 or 9 detours of one closure and 2 pairs. The units (pairs below 6 detours,
    else detours), the sign flip's reach under Holm over nine (2/2^8 x 9 = 0.070: at 8 detours the t test decides
    alone and the words say so; 2/2^9 x 9 = 0.035), B0's slope over the pairs, B3, B4, B5, B6 and the claim
    sentence; with one goal the detours' bootstrap is over detours alone, and says so (Gemini)."""
    rows = CL.tests_from(*_design(tmp_path / "c.csv", closures, per, per_unit=per_unit))
    T.holm_family(rows, "secondary")
    for r in rows:
        r["verdict"] = T.verdict(r)
    named = _named(rows)
    assert CL.unit_rule(closures) == units
    for name in P.CLOSURE_SECONDARY:
        b = named[name]
        assert (b["family"], b["units"], b["n"], b["pairs"], b["closures"], b["detours"]) == (
            "secondary", units, n, closures * per, closures, closures // per_unit)
        assert b["estimate"] > 0 and b["p_t_adjusted"] < 0.05
        alone = not T.sign_flip_can_decide(b["n"], b["factor"])
        assert alone == (closures == 8)
        assert b["verdict"] == ("difference, the first side higher" + (
            " (t test alone: the sign flip cannot reach 5 % with so few units)" if alone else ""))
        assert b["boot"] == ("over pairs" if units == "pairs" else "over detours (one goal)")
        if units == "detours":
            assert named[f"{name} [over pairs]"]["n"] == closures * per
            assert named[f"{name} [over pairs]"]["family"] == "exploratory"
    assert named[P.B0_NAME]["boot"].startswith(f"over {units} (")
    assert T.sign_flip_can_decide(8, 9) is False and T.sign_flip_can_decide(9, 9) is True
    assert named["B the claim is about"]["note"] == claim + "; rule S, reading A: no point of the slab's face in " \
        "view within 1 m past J (the predictions name no reading: A, the stricter); every trip has one pair"
    assert T.closure_summary(rows)[0].startswith("== the blocked-way arm: " + claim.split(";")[0] + " (")
    b0 = named[P.B0_NAME]
    assert (b0["n"], b0["pairs"]) == (2 * closures * per, closures * per)
    assert b0["slope"] == pytest.approx(0.5) and b0["intercept"] == pytest.approx(2.0)
    assert named["B3 break-even closure probability p*"]["estimate"] is not None
    b4 = named["B4 observed - predicted gain (touch)"]
    assert (b4["units"], b4["n"]) == (units, n)
    b5 = named["B5 measured depth into the blocked branch: M0 in the blocked world"]
    assert (b5["n"], b5["entered_share"], b5["estimate"]) == (2 * closures * per, 1.0, 6.0)
    assert named["B5 measured depth into the blocked branch: M0- in the blocked world"]["entered_share"] == 0.0
    dose = named.get(CL.DOSE_NAME)          # the same detour at two depths: e2 (deeper) - e1, e4 - e3: +0.02 each
    if per_unit == 2:
        assert (dose["family"], dose["units"], dose["n"]) == ("descriptive", "detours with two depths", 2)
        assert dose["estimate"] == pytest.approx(0.02) and dose["predicted_extra_m"] == pytest.approx(6.0)
        assert dose["note"].startswith("u0: e2 - e1 +0.020 (predicted detour +6.0 m, gain +0.000)")
    else:
        assert dose is None


def test_a_detour_with_one_pair_counts_that_pair_and_rule_s_names_a_pair_in_view(tmp_path):
    """The coordinator (18 Dec): a detour with one pair that passes keeps it, and its value in B1 and B2 is that pair;
    the t test and the sign flip take detours of unequal pair counts as they are, and the tables print the pairs of
    each detour. Pool rule S: a pair whose slab is in view within 1 m past the junction (s_v - s_B < 1) is named in
    the claim's line. B0 prints its second dose, 2 f, beside the planned 2 d_c."""
    path, pred = _design(tmp_path / "c.csv", 7, 2)
    rows = [r for r in csv.DictReader(path.open()) if r["pair"] != "te71:e7"]      # e7 keeps one pair
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    named = _named(CL.tests_from(path, pred))
    gain = named[P.CLOSURE_SECONDARY[1]]
    per_detour = {u: 0.25 + 0.02 * i + (0.005 if i < 6 else 0.0) for i, u in enumerate(f"u{i}" for i in range(7))}
    assert (gain["units"], gain["n"], gain["pairs"]) == ("detours", 7, 13)
    assert gain["estimate"] == pytest.approx(np.mean(list(per_detour.values())))
    assert gain["p_t"] is not None and gain["p_sign_flip"] == pytest.approx(2 / 2 ** 7)
    assert named[P.CLOSURE_SECONDARY[1] + " [detour u6]"]["pairs"] == 1
    assert named[P.CLOSURE_SECONDARY[1] + " [detour u6]"]["estimate"] == pytest.approx(0.37)
    assert "the pair mean, not the mean of the detour means (pairs per detour: u0 2, u1 2, u2 2, u3 2, u4 2, u5 2, " \
           "u6 1)" in named["B the claim is about"]["note"]
    assert "RULE S" not in named["B the claim is about"]["note"]
    assert named[P.B0_NAME + " [dose 2 f, the least a robot that looks pays]"]["n"] == 26
    lines = pred.read_text().splitlines()
    lines[1] = lines[1].replace(",10,5,4,5,True", ",10,0.5,0.5,0.5,False")      # W9's S: the slab in view
    lines[2] = lines[2].replace(",10,5,4,5,True", ",10,5,4,0.75,")               # no S: f = 0.75 m < 1 m
    pred.write_text("\n".join(lines) + "\n")
    claim = _named(CL.tests_from(path, pred))["B the claim is about"]["note"]
    assert "; rule S, reading A: no point of the slab's face in view within 1 m past J (the predictions name no " \
           "reading: A, the stricter); RULE S NOT MET (reading A): te10:e1, te11:e1; every trip has one pair" in claim
    branch = {"branch_xy": [[0.0, 0.0], [1.0, 0.0]], "length_m": 6.0, "s_B": 5.0, "s_v": None, "L0": 20.0, "Lc": 30.0}
    got = T.branch_predictions({"a:e1": branch, "b:e1": {**branch, "s_v": 5.5}, "c:e1": {**branch, "s_v": 9.0},
                                "d:e1": {**branch, "s_v": 9.0, "f": 4.0, "S": False}})
    assert [(p["f_m"], p["rule_S"]) for p in got] == [(6.0, True), (0.5, False), (4.0, True), (4.0, False)]


FIVE_DETOURS = [("u0", 4), ("u1", 4), ("u2", 2), ("u2", 2), ("u3", 3), ("u4", 3)]   # u2: a second slab position


def _gain(layout):
    """The made-up gain of each pair of ``_design``'s layout, with its detour."""
    return [(unit, 0.25 + 0.02 * ci + 0.01 * k) for ci, (unit, n) in enumerate(layout) for k in range(n)]


@pytest.mark.parametrize("layout, word, slabs, counts", [
    (FIVE_DETOURS, "five", "six", "u0 4, u1 4, u2 4, u3 3, u4 3"),
    (FIVE_DETOURS[:-1], "four", "five", "u0 4, u1 4, u2 4, u3 3")])
def test_five_detours_of_three_or_four_pairs_have_the_pairs_as_units_and_print_the_mean_of_the_detour_means(
        tmp_path, layout, word, slabs, counts):
    """The coordinator (18 Dec): N02 holds five independent detours to the goal, so the arm is the low case: one
    closure per detour (a second slab position only where the first cannot give three pairs), three pairs per
    detour and one more round up to 18; the pairs are the units of B1 and B2, never the slab positions' count (six
    here, five detours: Gemini); the claim names the detours as they end (four if one drops); the tables print the
    mean of the detour means beside the mean over pairs, and each detour's pair count."""
    path, pred = _design(tmp_path / "c.csv", layout=layout)
    rows = CL.tests_from(path, pred)
    named = _named(rows)
    gain, pairs = named[P.CLOSURE_SECONDARY[1]], _gain(layout)
    units = sorted({u for u, _ in pairs})
    detour_mean = np.mean([np.mean([g for u, g in pairs if u == v]) for v in units])
    assert (gain["units"], gain["n"], gain["detours"], gain["closures"]) == ("pairs", len(pairs), len(units),
                                                                             len(layout))
    assert gain["estimate"] == pytest.approx(np.mean([g for _, g in pairs]))
    assert gain["detour_mean"] == pytest.approx(detour_mean) and abs(gain["detour_mean"] - gain["estimate"]) > 1e-3
    assert gain["p_sign_flip"] == pytest.approx(2 / 2 ** len(pairs))
    claim = named["B the claim is about"]["note"]
    assert claim.startswith(f"these {word} detours to one goal in one building ({slabs} slab positions; "
                            f"{CL.SIGHT_WORDS}); the pair mean, not the mean of the detour means (pairs per detour: "
                            f"{counts})")
    assert named[P.CLOSURE_SECONDARY[1] + " [detour u3]"]["n"] == 3
    summary = "\n".join(T.closure_summary(rows) + [T._test_line({**gain, "p_t_adjusted": gain["p_t"],
                                                                  "p_sign_flip_adjusted": gain["p_sign_flip"],
                                                                  "verdict": "-"})])
    assert f"(pairs {len(pairs)} (detours {len(units)}, closures {len(layout)}), runs {8 * len(pairs)}; mean of the " \
           f"detour means {detour_mean:+.3f})" in summary
    assert f"{P.CLOSURE_SECONDARY[1]} [detour u3] [opus+astra]: " in summary and ", pairs 3, runs 24; " in summary


def test_each_detour_s_part_of_b1_and_b2_adds_up_to_the_pooled_line_and_names_the_stretch_its_pairs_share(
        tmp_path):
    """The coordinator (18 Dec), after W9's route note: two pairs of one detour can share their whole way from the
    junction to the slab, so beside the pooled B1 and B2 each detour's part is shown, no p and no verdict words: its
    pairs, runs, successes per arm and the differences, which add up to the pooled counts (the estimate as its pairs'
    share of the pooled mean); the stretch two of its pairs share (W9's route note, the smaller of its two measures,
    each pair named "<trip> <closure>" there); and the pooled lines say what they treat as independent."""
    path, pred = _design(tmp_path / "c.csv", layout=[("u21", 3), ("u24", 3), ("u203", 2), ("u54", 2)])
    rows = list(csv.DictReader(path.open()))
    for r in rows:              # the way drawn fails in u24's blocked world, Astra's way left out in u21's open one
        if (r["unit"], r["map"], r["world"]) == ("u24", "M0", "blocked") or (
                (r["unit"], r["map"], r["world"], r["model"]) == ("u21", "M0-", "open", "astra")):
            r["success"] = "False"
    _write_csv_rows(path, rows)
    note = tmp_path / "route_note.json"
    note.write_text(json.dumps({"pairs": {}, "notes": [
        {"unit": "u24", "pairs": ["te20 e2", "te21 e2"], "J_to_slab_m": [36.04, 48.39],
         "together_J_to_slab_m": [36.04, 36.55]},
        {"unit": "u24", "pairs": ["te20 e2", "te22 e2"], "J_to_slab_m": [36.04, 10.44],
         "together_J_to_slab_m": [4.06, 4.05]},
        {"unit": "u24", "pairs": ["te21 e2", "te22 e2"], "J_to_slab_m": [48.39, 10.44],
         "together_J_to_slab_m": [4.07, 4.05]},
        {"unit": "u203", "pairs": ["te30 e3", "te31 e3"], "J_to_slab_m": [4.66, 2.28],
         "together_J_to_slab_m": [0.89, 0.84]}]}))
    out = CL.tests_from(path, pred, route_note=note)
    for scope in ("opus+astra", "opus", "astra"):
        named = _named(out, scope)
        for name, (first, second) in zip(P.CLOSURE_SECONDARY, (("M0 open", "M0- open"), ("M0- blocked", "M0 blocked"))):
            pooled = named[name]
            parts = [named[f"{name} [detour {u}]"] for u in ("u21", "u24", "u203", "u54")]
            assert (pooled["arm_1"], pooled["arm_2"]) == (first, second) and {(r["arm_1"], r["arm_2"]) for r in parts} \
                == {(first, second)}
            for key in ("pairs", "runs", "runs_1", "successes_1", "runs_2", "successes_2"):
                assert sum(r[key] for r in parts) == pooled[key], (scope, name, key)
            assert sum(r["pairs"] * r["estimate"] for r in parts) / pooled["pairs"] == pytest.approx(pooled["estimate"])
            assert pooled["success_difference"] == pytest.approx(
                pooled["successes_1"] / pooled["runs_1"] - pooled["successes_2"] / pooled["runs_2"])
            assert {r["family"] for r in parts} == {"descriptive"}
            assert not [r for r in parts if r.get("p_t") is not None]
    named = _named(out)
    b1, b2 = (named[n] for n in P.CLOSURE_SECONDARY)
    assert (b1["pairs"], b1["runs"], b1["runs_2"], b1["successes_2"]) == (10, 80, 20, 20 - 3)
    assert (b2["runs_1"], b2["successes_1"], b2["runs_2"], b2["successes_2"]) == (20, 20, 20, 20 - 6)
    u24, u203, u54 = (named[f"{P.CLOSURE_SECONDARY[1]} [detour {u}]"] for u in ("u24", "u203", "u54"))
    assert (u24["successes_2"], u24["success_difference"]) == (0, 1.0)
    assert (u24["shared_to_slab_min_m"], u24["shared_to_slab_max_m"]) == (4.05, 36.04)
    assert u24["shared_to_slab"].startswith("te20:e2 and te21:e2 share 36.04 m of their 36.04 and 48.39 m; ")
    assert (u203["shared_to_slab_min_m"], u203["shared_to_slab_max_m"]) == (0.84, 0.84)
    assert u54["shared_to_slab"] == "W9's shares name no two of these pairs" and "shared_to_slab_max_m" not in u54
    assert b2["label"] == ("treats these 10 pairs as independent units and their 4 detours as fixed; four detours to "
                           "one goal in one building, and the pairs of one detour end at the same closed place, so "
                           "they are not 10 independent trips; it speaks of these detours, not of other detours or "
                           "buildings")
    assert _named(CL.tests_from(path, pred))[f"{P.CLOSURE_SECONDARY[1]} [detour u24]"]["shared_to_slab"] == \
        "no shares from the junction to the slab given"
    # nothing assumes ten pairs (the coordinator: a join gate may leave 8 in 4 detours): the label counts them
    eight, pred8 = _design(tmp_path / "eight.csv", layout=[("u21", 3), ("u24", 1), ("u203", 2), ("u54", 2)])
    gain8 = _named(CL.tests_from(eight, pred8, route_note=note))[P.CLOSURE_SECONDARY[1]]
    assert (gain8["pairs"], gain8["runs"]) == (8, 64) and gain8["label"].startswith(
        "treats these 8 pairs as independent units and their 4 detours as fixed; four detours to one goal")
    assert "so they are not 8 independent trips" in gain8["label"]
    summary = T.closure_summary(out)
    assert f"  B2 [opus+astra] {b2['label']}; pairs 10, runs 80; succeeded: M0- blocked 20 of 20, M0 blocked 14 of " \
           "20 (difference +0.300); by detour below, adding up to these counts" in summary
    assert any(x.startswith(f"  {P.CLOSURE_SECONDARY[1]} [detour u24] [opus+astra]: ") and x.endswith(
        "succeeded: M0- blocked 6 of 6, M0 blocked 0 of 6 (difference +1.000); two of its pairs share 4.05 to 36.04 m "
        "of their ways from the junction to the slab") for x in summary)


def test_the_stretch_two_pairs_of_a_detour_share_is_read_from_the_branch_file_under_the_tables_own_pair_keys(
        tmp_path):
    """W9 (18 Dec, rule v5.1): the branch file's ``per_unit`` gives, per detour, what two of its pairs share from the
    junction to the slab (``together_m``, ``own_m``), its pairs keyed as the tables key them ("<trip>:<closure>");
    the command reads it from ``--branches`` when no ``--route-note`` is given (the results-file test). A detour of one
    pair (the gated set's) has nothing to share and no interval, and the mean of the detour means stands beside the
    pooled mean. A share naming a pair the table lacks (W9's route note spells a closure with a dot where the plan
    has an underscore) is said in the claim's line, so no detour's stretch is left out unsaid."""
    path, pred = _design(tmp_path / "c.csv", layout=[("u21", 3), ("u24", 1), ("u203", 2), ("u54", 2)])
    rows = list(csv.DictReader(path.open()))
    for r in rows:                                      # closure e4 spelt as the plan spells a dotted closure id
        if r["closure"] == "e4":
            r["closure"], r["pair"] = "e4_3", r["pair"].replace(":e4", ":e4_3")
    _write_csv_rows(path, rows)
    pred.write_text(pred.read_text().replace(":e4,", ":e4_3,"))

    def two(p1, p2, together, own):
        return {"pairs": [p1, p2], "together_m": together, "own_m": own, "together_before_J_m": [0.0, 0.0]}
    branches = tmp_path / "branches_v5_1.json"
    branches.write_text(json.dumps({"pairs": {}, "per_unit": {
        "u21": {"pairs": ["te10:e1", "te11:e1", "te12:e1"],
                "shared_J_to_slab": [two("te10:e1", "te11:e1", [7.5, 7.44], [14.38, 12.0]),
                                     two("te10:e1", "te12:e1", [10.37, 10.4], [14.38, 11.2])]},
        "u24": {"pairs": ["te20:e2"], "shared_J_to_slab": []},
        "u203": {"pairs": ["te30:e3", "te31:e3"], "shared_J_to_slab": [two("te30:e3", "te31:e3", [0.89, 0.84],
                                                                            [4.66, 2.28])]},
        "u54": {"pairs": ["te40:e4_3", "te41:e4_3"],
                "shared_J_to_slab": [two("te40:e4_3", "te41:e4_3", [6.63, 6.58], [9.51, 7.6])]}}}))
    out = CL.tests_from(path, pred, route_note=branches)
    named = _named(out)
    gain = P.CLOSURE_SECONDARY[1]
    u21, u24, u203, u54 = (named[f"{gain} [detour {u}]"] for u in ("u21", "u24", "u203", "u54"))
    assert (u21["shared_to_slab_min_m"], u21["shared_to_slab_max_m"]) == (7.44, 10.37)
    assert (u203["shared_to_slab_min_m"], u54["shared_to_slab_min_m"], u54["shared_to_slab_max_m"]) == (0.84, 6.58,
                                                                                                        6.58)
    assert u54["shared_to_slab"] == "te40:e4_3 and te41:e4_3 share 6.58 m of their 9.51 and 7.60 m"
    assert (u24["pairs"], u24["shared_to_slab"], u24["lo"], u24["hi"]) == (1, "one measured pair: nothing to share",
                                                                           None, None)
    assert "not in this table" not in named["B the claim is about"]["note"]
    assert named[gain]["detour_mean"] == pytest.approx(np.mean([r["estimate"] for r in (u21, u24, u203, u54)]))
    assert named[gain]["detour_mean"] != pytest.approx(named[gain]["estimate"])        # 3, 1, 2, 2 pairs: unequal
    line = T._test_line({**named[gain], "p_t_adjusted": named[gain]["p_t"], "verdict": "-",
                         "p_sign_flip_adjusted": named[gain]["p_sign_flip"]})
    assert f"(pairs 8 (detours 4, closures 4), runs 64; mean of the detour means {named[gain]['detour_mean']:+.3f})" \
        in line
    # W9's route note names its pairs "<trip> <closure>", the closure as W10 spells it: the shares miss the table
    note = tmp_path / "route_note.json"
    note.write_text(json.dumps({"pairs": {}, "notes": [{"unit": "u54", "pairs": ["te40 e4.3", "te41 e4.3"],
                                                        "J_to_slab_m": [9.51, 7.6],
                                                        "together_J_to_slab_m": [6.63, 6.58]}]}))
    named = _named(CL.tests_from(path, pred, route_note=note))
    assert named[f"{gain} [detour u54]"]["shared_to_slab"] == "W9's shares name no two of these pairs"
    assert named["B the claim is about"]["note"].endswith(
        "; the shares from the junction to the slab name pairs not in this table: te40:e4.3, te41:e4.3")
    # a file with neither form gives no shares, as no file does
    plain = tmp_path / "branches.json"
    plain.write_text(json.dumps({"te10:e1": {"length_m": 10.0}}))
    assert CL.read_route_note(plain) is None and CL.read_route_note(None) is None


def test_detours_of_equal_pair_counts_have_one_mean_and_the_pairs_as_units(tmp_path):
    """With as many pairs on every detour (here five detours of three; the count is the branch file's, never fixed)
    the mean over pairs is the mean of the detour means, and the claim's line says so; below 6 detours the pairs are
    the units (the exact sign flip over 2^15 sign vectors for 15 pairs)."""
    layout = [(f"u{i}", 3) for i in range(5)]
    path, pred = _design(tmp_path / "c.csv", layout=layout)
    named = _named(CL.tests_from(path, pred))
    gain = named[P.CLOSURE_SECONDARY[1]]
    assert (gain["units"], gain["n"], gain["detours"], gain["closures"]) == ("pairs", 15, 5, 5)
    assert gain["detour_mean"] == pytest.approx(gain["estimate"]) and gain["p_sign_flip"] == pytest.approx(2 / 2 ** 15)
    assert named["B the claim is about"]["note"].startswith(
        f"these five detours to one goal in one building ({CL.SIGHT_WORDS}); the pair mean is the mean of the detour "
        "means too (3 pairs per detour)")
    assert {r["pairs"] for r in W.pair_mde()} == {10, 8}


def test_rule_s_reading_q_prints_b2_again_over_the_pairs_that_also_pass_reading_a(tmp_path):
    """Rule S has two readings, A (no point of the slab's face in view within 1 m past J) and Q (less than a quarter
    of it), one in force by W9's count before the builds (the branch file's top-level rule_S); under Q, B2 over the
    pairs that also pass A is a descriptive line (the coordinator, Gemini, 18 Dec)."""
    path, pred = _design(tmp_path / "c.csv", layout=FIVE_DETOURS)
    with pred.open(newline="") as fh:
        table = list(csv.DictReader(fh))
    for r in table:
        r.update(rule_S="True", rule_S_reading="Q", rule_S_A="False" if r["pair"].startswith("te1") else "True")
    with pred.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    named = _named(CL.tests_from(path, pred))
    assert "; rule S, reading Q: less than a quarter of the slab's face in view within 1 m past J; 14 of 18 pairs " \
           "pass reading A too; every trip has one pair" in named["B the claim is about"]["note"]
    sub = named[P.CLOSURE_SECONDARY[1] + CL.A_SUBSET]
    kept = [0.25 + 0.02 * ci + 0.01 * k for ci, (unit, n) in enumerate(FIVE_DETOURS) for k in range(n) if ci > 0]
    assert (sub["family"], sub["units"], sub["n"], sub["detours"]) == ("descriptive", "pairs", 14, 4)   # u0 is out
    assert sub["estimate"] == pytest.approx(np.mean(kept))
    assert P.CLOSURE_SECONDARY[0] + CL.A_SUBSET not in named
    for r in table:
        r["rule_S_reading"] = "A"
    with pred.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    assert P.CLOSURE_SECONDARY[1] + CL.A_SUBSET not in _named(CL.tests_from(path, pred))
    branch = {"branch_xy": [[0.0, 0.0], [1.0, 0.0]], "length_m": 6.0, "s_B": 5.0, "L0": 20.0, "Lc": 30.0}
    got = T.branch_predictions({"a:e1": {**branch, "s_v": 5.5, "s_v_clear": 7.0},
                                "b:e1": {**branch, "s_v": 5.5, "s_v_clear": 5.75},
                                "c:e1": {**branch, "s_v": None, "s_v_clear": None},
                                "d:e1": {**branch, "s_v": 9.0, "S_A": True, "S_Q": False}}, "Q")
    assert [(p["rule_S"], p["rule_S_A"], p["rule_S_reading"]) for p in got] == [
        (True, False, "Q"), (False, False, "Q"), (True, True, "Q"), (False, True, "Q")]
    # B0's second dose, f, follows the reading in force (W9 gives f for both readings, f_A and f_Q; the coordinator)
    assert [p["f_m"] for p in got] == [2.0, 0.75, 6.0, None]
    both = {**branch, "s_v": 5.5, "s_v_clear": 7.0, "f_A": 0.4, "f_Q": 1.9}
    assert [T.branch_predictions({"a:e1": both}, r)[0]["f_m"] for r in ("A", "Q", None)] == [0.4, 1.9, 0.4]
    assert T.branch_predictions({"a:e1": {**branch, "s_v": 5.5, "f": 0.3}}, "A")[0]["f_m"] == 0.3   # the older name


def test_a_row_holding_u2028_is_read_whole_and_a_line_that_does_not_parse_is_counted_and_printed(tmp_path):
    """W6 (18 Dec): a JSON-lines writer keeps a model's text as it came, so U+2028 stands raw inside a row, where
    str.splitlines() cut it in two and both halves were skipped. The tables split at "\n" only; a line that does not
    parse is counted by file, printed and written to unparsed_lines.csv, never skipped unsaid."""
    run = tmp_path / "run"
    (run / "method").mkdir(parents=True)
    (run / "evaluation" / "trace").mkdir(parents=True)
    (run / "method" / "result.json").write_text(json.dumps(
        {"ask_where": {"asked": 1, "answers": [{"seq": 9, "model_call": 3, "steps": 2}]}}))
    events = [{"kind": "tool_result", "seq": 2, "data": {"tool": "step", "note": "on\u2028and on"},
               "x": {"value": {"walked_total_m": 12.5}}},
              {"kind": "tool_result", "seq": 4, "data": {"tool": "step"}, "x": {"value": {"walked_total_m": 20.0,
                                                                                         "said": "\u2029"}}}]
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    assert len(text.splitlines()) == 4                                   # the control: splitlines cuts both rows
    (run / "method" / "events.jsonl").write_text(text + '{"kind": "tool_res\n', encoding="utf-8")
    trajectory = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (
        {"t": 0.0, "x": 1.0, "y": 2.0}, {"t": 0.1, "x": 1.5, "y": 2.0, "note": "\u2028"}, {"t": 0.2, "x": 2.0, "y": 2.0}))
    (run / "evaluation" / "trace" / "trajectory.jsonl").write_text(trajectory, encoding="utf-8")
    T.JSONL_READ.clear()
    assert T.first_ask(run)["first_ask_walked_m_approx"] == 20.0
    assert T.trajectory_xy(run) == [(1.0, 2.0), (1.5, 2.0), (2.0, 2.0)]
    assert T.unparsed_lines() == [{"file": str(run / "method" / "events.jsonl"), "lines": "3"}]
    assert T.jsonl_line().startswith("JSON-lines files read 2 (events, trajectories): lines that do not parse 1 in 1 "
                                     "files, left out of the first ask's timings and the depth into the branch")
    assert T.first_ask(run)["first_ask_walked_m_approx"] == 20.0           # read again (Gemini's nit): counted once
    assert T.unparsed_lines() == [{"file": str(run / "method" / "events.jsonl"), "lines": "3"}]
    assert "lines that do not parse 1 in 1 files" in T.jsonl_line()
    T.JSONL_READ.clear()


def test_b0_draws_detours_when_the_detours_are_the_units():
    """Gemini (18 Dec): B0's bootstrap drew pairs; where the detours are the units it draws detours, each with all of
    its pairs' points. One detour: no interval, however many pairs."""
    x, y = [10.0 + 2 * i for i in range(8)], [9.0 + 2.2 * i + 0.3 * (i % 3) for i in range(8)]
    pairs = [f"p{i}" for i in range(8)]
    by_pair = CL.fit_against(x, y, pairs)
    assert by_pair["ratio_lo"] is not None
    one = CL.fit_against(x, y, pairs, units=["u0"] * 8)
    assert one["ratio_lo"] is None and one["slope"] is not None and one["pairs"] == 8
    two = CL.fit_against(x, y, pairs, units=["u0"] * 4 + ["u1"] * 4)
    assert two["ratio_lo"] is not None and (two["ratio_lo"], two["ratio_hi"]) != (by_pair["ratio_lo"],
                                                                                  by_pair["ratio_hi"])


def test_both_models_together_in_the_blocked_way_arm_use_only_its_measured_pairs(tmp_path):
    """W5's two passes: a pair whose Astra half was cut is in Opus's own lines, and in no line of both models together:
    not B1 to B4 (as before) and not B0 or B5 either."""
    rows = CL.tests_from(*_design(tmp_path / "c.csv", 4, 4, one_model=("te10:e1",)))
    both, opus = _named(rows), _named(rows, "opus")
    assert both[P.CLOSURE_SECONDARY[1]]["n"] == 15 and opus[P.CLOSURE_SECONDARY[1]]["n"] == 16
    assert both[P.CLOSURE_SECONDARY[1]]["note"].startswith("1 pair(s) not fully measured, left out")
    b5 = "B5 measured depth into the blocked branch: M0 in the blocked world"
    assert both[b5]["n"] == 30 and opus[b5]["n"] == 16
    assert (both[P.B0_NAME]["n"], both[P.B0_NAME]["pairs"]) == (30, 15) and opus[P.B0_NAME]["pairs"] == 16


def test_the_main_sequence_scales_the_run_noise_by_each_end_s_trips_per_goal():
    """The coordinator (18 Dec): the chance of M1, F, C and I at 19 to 22 goals with each end's trips per goal (W2's
    table). A goal's run noise is its trips' noise over its trip count: with as many trips per goal as the old runs
    had nothing changes; with more, the spread shrinks to the goals' own (tau) and no further."""
    assert W.noise_scale([2, 2], [1, 1, 1]) == pytest.approx(0.5)
    assert W.noise_scale([1, 2], [1, 2]) == pytest.approx(1.0)
    rng = np.random.default_rng(5)
    rows = []
    for g in range(22):                         # made-up old runs: goals of one or two trips, two runs a cell
        hard = rng.normal(0.0, 0.15)
        for t in range(1 + g % 2):
            for model in P.MODELS:
                base = rng.uniform(0.25, 0.55)
                for arm in ("U/L0", "U/L1", "U/L3", "U/L4", "oracle-pose/L0", "oracle-pose/L1", "oracle-pose/L3",
                            "oracle-pose/L4"):
                    p = base + 0.2 * arm.endswith(("L0", "L1")) + (0.2 + hard) * arm.startswith("oracle")
                    for _ in range(2):
                        rows.append({"model": model, "trip": f"T{g}-{t}", "goal": f"g{g}", "arm": arm,
                                     "success": float(rng.random() < min(max(p, 0.0), 1.0))})
    goal_of = {r["trip"]: r["goal"] for r in rows}
    run = dict(goal_counts=(20,), shares=(1.0,), draws=300, flips=300)
    plain = W.main_sequence(rows, goal_of, list(P.MODELS), **run)
    old = plain["old_trips_per_goal"]
    assert sorted(old) == [1] * 11 + [2] * 11
    same = W.main_sequence(rows, goal_of, list(P.MODELS), trip_counts={20: old}, **run)
    assert same["designs"][0]["mde"] == plain["designs"][0]["mde"] and same["designs"][0]["noise_scale"] == 1.0
    more = W.main_sequence(rows, goal_of, list(P.MODELS), trip_counts={20: [4] * 20}, **run)["designs"][0]
    tau_f = plain["spread"]["F"]["tau"]
    assert more["noise_scale"] < 1 and S.mde(tau_f, 20) < more["mde"]["F"] < plain["designs"][0]["mde"]["F"]


def test_the_chance_to_confirm_b1_or_b2_follows_the_verdict_s_rules():
    """The made-up rounds of ``cr_power.closure_chances`` decide as ``cr_tables.verdict`` does: no effect reads
    "difference, the first side higher" in about 2.5 % of rounds at Holm's loosest step; a large one always; at 8
    detours under Holm over nine the t test decides alone; the sign flip counted by halves is cr_stats' exact one."""
    assert W.closure_chance((2,) * 8, 0.0, factor=1, draws=2000) == pytest.approx(0.025, abs=0.015)
    assert W.closure_chance((2,) * 9, 1.0, s=0.01, tau=0.0, draws=50) == 1.0
    assert W.closure_chance((3, 3, 2, 2), 1.0, s=0.01, tau=0.0, draws=20) == 1.0    # four detours: pairs as units
    assert W.CLOSURE_DESIGNS[:3] == (((3, 3, 2, 2), 1), ((3, 3, 2, 2), 2), ((3, 3, 2), 1))     # W10's screen
    assert ((3, 2, 2, 1), 2) in W.CLOSURE_DESIGNS          # and 8 pairs in 4 detours, if a join gate takes two
    assert ((3, 2, 2), 2) in W.CLOSURE_DESIGNS             # and 7 pairs in 3 detours: e24 left the set (18 Dec)
    # two runs per cell halve the run-to-run variance of a pair's value: the same as one run at s / sqrt(2)
    two = W.closure_chance((3, 3, 2, 2), 0.07, s=0.17, tau=0.0, runs=2, draws=600)
    assert two == W.closure_chance((3, 3, 2, 2), 0.07, s=0.17 / np.sqrt(2), tau=0.0, draws=600)
    assert two > W.closure_chance((3, 3, 2, 2), 0.07, s=0.17, tau=0.0, draws=600)
    # at 9 detours and Holm's strictest step the sign flip asks for every detour above 0: one below never reads
    # difference, whatever the t test says; at 8 the t test alone decides
    assert W.closure_chance((2,) * 9, 0.3, s=0.6, tau=0.0, draws=400) < W.closure_chance((2,) * 8, 0.3, s=0.6,
                                                                                        tau=0.0, draws=400)
    rng = np.random.default_rng(5)
    for n in (1, 2, 5, 9, 12, 18):
        d = rng.normal(0.1, 0.2, n)
        assert W.sign_flip_p(d) == S.sign_flip(d)["p"]
    assert W.sign_flip_p([0.1, -0.1, 0.2, -0.2]) == S.sign_flip([0.1, -0.1, 0.2, -0.2])["p"] == 1.0
    assert W.sign_flip_p([0.25, 0.25, 0.5]) == S.sign_flip([0.25, 0.25, 0.5])["p"]


def test_the_blocked_way_arm_s_two_tests_join_the_secondary_family(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    _folder(runs)
    assert T.main(["--old-runs", str(runs), "--out", str(out), "--closure-table",
                   str(_closure_table(tmp_path / "closures.csv"))]) == 0
    second = [r for r in _read_csv(out / "tests.csv") if r["family"] == "secondary" and r["p_t"]]
    assert {r["procedure"] for r in second} == {"secondary family, Holm over nine, 5 %, secondary claims only"}
    assert {r["comparison"][:2] for r in second} == {"S1", "S2", "S3", "S4", "S5", "S6", "B1", "B2"}
    s7 = [r for r in _read_csv(out / "tests.csv") if r["family"] == "secondary" and r["comparison"].startswith("S7")]
    assert len(s7) == 1 and s7[0]["note"].startswith("not run: no runs of K/L3")   # K was not run: it keeps its place
    want = S.holm({**{r["comparison"]: float(r["p_t"]) for r in second}, s7[0]["comparison"]: 1.0})   # Holm over nine
    assert all(float(r["p_t_adjusted"]) == pytest.approx(want[r["comparison"]], rel=1e-4) for r in second)   # 6 digits
    b1 = next(r for r in second if r["comparison"].startswith("B1"))
    assert 0 < float(b1["p_t"]) < float(b1["p_t_adjusted"]) < 0.05 and b1["family_size"] == b1["factor"] == "9"
    summary = (out / "summary.txt").read_text()
    assert "  B1 open world" in summary and "  B2 blocked world" in summary
    assert "detours 6 (pairs 18, closures 6)" in summary
    assert b1["verdict"].startswith("difference, the first side higher (t test alone")   # the sign flip's least p:
    main = {r["comparison"][:2]: r for r in _read_csv(out / "tests.csv") if r["family"] == "main"}   # 2/64 x 9
    assert main["I "]["verdict"] == "not tested (gated)"          # the main gate closed at C (no skill runs), and
    assert "B1 and B2 are not gated by the main family" in summary        # B1 still reads its own words


def test_the_sign_flip_decides_with_the_t_test_when_it_can():
    """Both tests two-sided; "difference" names the sign; the sign flip's reach uses the procedure's own factor
    (Holm: the family's size; a step of the main sequence: 1)."""
    base = {"family": "secondary", "p_t": 0.001, "p_t_adjusted": 0.008, "equivalent": False, "estimate": 0.2}
    assert T.sign_flip_can_decide(22, 11) and T.sign_flip_can_decide(9, 6) and not T.sign_flip_can_decide(6, 2)
    assert T.sign_flip_can_decide(6, 1) and not T.sign_flip_can_decide(5, 1)          # 2/64 < 5 % <= 2/32
    assert T.verdict({**base, "n": 22, "factor": 11, "p_sign_flip_adjusted": 0.01}) == \
        "difference, the first side higher"
    assert T.verdict({**base, "estimate": -0.2, "n": 22, "factor": 11, "p_sign_flip_adjusted": 0.01}) == \
        "difference, the second side higher"
    assert T.verdict({**base, "n": 22, "factor": 11, "p_sign_flip_adjusted": 0.09}).startswith("inconclusive (the sign")
    assert T.verdict({**base, "n": 6, "factor": 8, "p_sign_flip_adjusted": 0.25}).startswith(
        "difference, the first side higher (t test alone")
    assert T.verdict({**base, "n": 6, "factor": 1, "p_sign_flip_adjusted": 0.25}).startswith("inconclusive (the sign")
    assert T.verdict({**base, "p_t_adjusted": 0.2, "n": 22, "equivalent": True}) == "no difference (within the margin)"
    assert T.verdict({**base, "family": "exploratory"}) == "exploratory"


def _step(name, p, est=0.2, n=21):
    return {"family": "main", "comparison": name, "p_t": p, "p_sign_flip": p, "estimate": est, "n": n, "lo": est - .1,
            "hi": est + .1, "equivalent": False}


def test_the_main_part_is_a_fixed_sequence_that_stops_at_the_first_step_without_a_difference():
    """M1 > F > C > I, each step at 5 % on its own p (no Holm): a step after the first one that does not read
    difference reads "not reached", keeping its estimate and interval; a step that was not run closes the gate too;
    the secondary family keeps Holm (the coordinator, 18 Dec)."""
    names = list(P.main_tests())
    assert [n.split(" ", 1)[0] for n in names] == ["M1", "F", "C", "I"] and list(P.FAMILIES["main"]) == names
    assert P.MAIN_PROCEDURE == "fixed sequence"
    rows = [_step(names[0], 0.03), _step(names[1], 0.04), _step(names[2], 0.2), _step(names[3], 0.001)]
    rows.append({"family": "secondary", "comparison": P.family_names("secondary")[0], "p_t": 0.03, "p_sign_flip": 0.03,
                 "estimate": 0.2, "n": 21, "equivalent": False})
    T.sequence_family(rows)
    T.holm_family(rows, "secondary")
    for r in rows:
        r["verdict"] = T.verdict(r)
    T.gate_sequence(rows)
    words = [r["verdict"] for r in rows]
    assert words[:2] == ["difference, the first side higher"] * 2          # 0.03 and 0.04: each at 5 %, no Holm
    assert words[2] == "inconclusive" and words[3] == "not tested (gated)" and rows[3]["gate"] == \
        "C did not read difference"                                         # whatever its raw p (0.001)
    assert rows[3]["estimate"] == 0.2 and rows[3]["lo"] == pytest.approx(0.1)     # its estimate and interval stay
    assert rows[3]["p_t_holm_for_comparison"] == pytest.approx(0.004)            # and its p, raw and Holm's
    assert words[4] == "inconclusive" and rows[4]["p_t_adjusted"] == pytest.approx(0.27)   # Holm over 9: 9 x 0.03
    assert "p_t_holm_for_comparison" not in rows[4]                  # the main family alone has the Holm column
    rows = [_step(names[0], 0.01, est=-0.2), _step(names[2], 0.01), _step(names[3], 0.01)]    # F not run
    T.sequence_family(rows)
    for r in rows:
        r["verdict"] = T.verdict(r)
    T.gate_sequence(rows)
    assert [r["verdict"] for r in rows] == ["difference, the second side higher", "not tested (gated)",
                                            "not tested (gated)"]
    assert {r.get("gate") for r in rows[1:]} == {"F did not read difference"}
    assert [r["p_t_holm_for_comparison"] for r in rows] == pytest.approx([0.04] * 3)   # F counts in Holm with p 1


def test_the_main_verdict_never_reads_the_holm_column():
    """Gemini's note 27: the main family prints, beside the fixed order's verdict, Holm over the four "for
    comparison, not the planned test"; the verdict is the fixed order's. Raw p 0.03, 0.04, 0.02, 0.01: Holm over the
    four keeps only the last under 5 %, the fixed order all four; and no value in the Holm column moves a verdict."""
    names = list(P.main_tests())
    rows = [_step(n, p) for n, p in zip(names, (0.03, 0.04, 0.02, 0.01))]
    T.sequence_family(rows)
    assert [r["p_t_holm_for_comparison"] for r in rows] == pytest.approx([0.06, 0.06, 0.06, 0.04])
    for r in rows:
        r["verdict"] = T.verdict(r)
    T.gate_sequence(rows)
    assert {r["verdict"] for r in rows} == {"difference, the first side higher"}
    for fake in (0.0, 0.5, 1.0, None):
        for r in rows:
            moved = {**r, "p_t_holm_for_comparison": fake, "p_sign_flip_holm_for_comparison": fake}
            assert T.verdict(moved) == r["verdict"]
    line = T._test_line({**rows[0], "lo90": None, "trips": 21, "runs": 84})
    assert "Holm over the four, for comparison, not the planned test: t 0.0600, sign flip 0.0600" in line
    assert line.endswith(": difference, the first side higher")


# ------------------------------------------------------------------------------------------------- the clean round
RESULT_HEADER = ["cell", "group", "arm", "block", "trip", "setting", "level", "model", "repeat", "state", "folder",
                 "attempts", "notes", "plan_sha256"]
PLAN_ID = {**{P.PLAN_ARMS[k]: k for k in P.PLAN_ARMS if P.PLAN_ARMS[k] != P.CLOSURE_ARM}}


def _results(path, lines):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_HEADER)
        w.writeheader()
        for ln in lines:
            w.writerow({"attempts": 1, "notes": "", "plan_sha256": "f00d", "setting": "", "level": "", **ln})
    return path


def _clean_round(tmp_path, *, void=(), lost=(), unstarted=("I24-0002",), ask=True, cut=()):
    """The made-up study as the driver's results file: every trip x arm x model of ``ARMS`` (and the two ask arms on
    the sketches) a planned cell, a block per trip; the ``void`` and ``lost`` cells (trip, arm, model) have no run,
    the ``unstarted`` trips' blocks never started, and the ``cut`` halves (trip, model) never ran (W5's two passes:
    the date or the money cut them)."""
    runs = tmp_path / "runs"
    lines = []
    arms = ARMS + ([(P.ASK, "L3"), (P.ASK, "L4")] if ask else [])
    for block, trip in enumerate(list(TRIPS)[:-1], start=1):
        for setting, level in arms:
            for model in ("opus", "astra"):
                a = P.ask(level) if setting == P.ASK else P.arm(setting, level)
                cell = {"cell": f"b{block}:{trip}:{a}:{model}:0", "group": "skill" if setting == P.ASK else "main",
                        "arm": PLAN_ID[a], "block": block, "trip": trip, "model": MODEL_IDS[model], "repeat": 0}
                if trip in unstarted or (trip, model) in cut:
                    lines.append({**cell, "state": "not_run"})
                elif (trip, a, model) in void or (trip, a, model) in lost:
                    lines.append({**cell, "state": "void" if (trip, a, model) in void else "lost"})
                else:
                    ok = setting == "oracle-pose" or level in ("L0", "L1", "L2")
                    name = _write_run(runs, trip, setting, level, model, 0, ok, declared=ok or model == "opus",
                                      commit=CLEAN_COMMIT, label=P.ASK_LABEL if setting == P.ASK else None,
                                      ask=(1, 10, 3, 4, 7.5) if setting == P.ASK and model == "opus" else
                                      (0, 0, 0, 0, 0.0) if setting == P.ASK else None)
                    lines.append({**cell, "state": "counts", "folder": str(runs / name)})
    return runs, _results(tmp_path / "results.csv", lines)


def test_the_plan_s_analysis_fields_are_the_order_and_the_trip_rule(tmp_path):
    """The plan's analysis fields (``cr_goals.py fields``): the main tests' order and the trip rule, and no list of
    cells (the trip rule of 18 Dec 2026 leaves no cell out)."""
    out = tmp_path / "fields.json"
    assert G.main(["fields", "--out", str(out)]) == 0
    fields = json.loads(out.read_text())
    assert fields == {"main_tests": P.PLAN_MAIN_TESTS, "trip_rule": G.TRIP_RULE}
    assert "exact maps (L0 and L1" in G.TRIP_RULE and "puts no trip out" in G.TRIP_RULE


def test_every_told_cell_on_l2_is_used_and_a_plan_with_the_old_list_is_refused(tmp_path, monkeypatch):
    """The trip rule of 18 Dec 2026: on a sketch a failing rule is a property of the row, and every cell runs and is
    in every number. The told arm on L2 counts every trip that ran, its table has no "not used" column and its runs
    carry no such reason; a plan that still carries the list of the rule before is refused by the analysis too."""
    told_l2 = P.arm("oracle-pose", "L2")
    runs, results = _clean_round(tmp_path, void={("T1-0002", told_l2, "opus")})
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": CLEAN_COMMIT, "commit_named": CLEAN_COMMIT})
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out)]) == 0
    cells = {(r["arm"], r["model"], r["place"]): r for r in _read_csv(out / "cells.csv")}
    told = cells[(told_l2, "opus+astra", "all")]
    assert "cells_not_used_rule1_l2" not in told
    assert (told["cells_void"], told["trips"], told["left_out"]) == ("1", "8", "0")
    summary = (out / "summary.txt").read_text()
    assert "not used" not in summary and "rule 1 on L2" not in summary
    assert f"  {told_l2}: planned 18, counted 17, void 1, lost 0 (5.6 %), not run 2" in summary.splitlines()
    rows, cells_read, meta = T.read_results(results)
    assert {r["excluded"] for r in rows if r["arm"] == told_l2} == {None}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"gates": {"commit": CLEAN_COMMIT}, "analysis": {"rule1_l2_told_not_used": []}}))
    with pytest.raises(SystemExit, match="a list of the trip rule before 18 Dec 2026"):
        REAL_IDENTITY(plan)
    plan.write_text(json.dumps({"gates": {"commit": CLEAN_COMMIT}, "analysis": {}}))
    assert "rule1_l2" not in REAL_IDENTITY(plan)


def test_the_clean_round_is_read_from_the_results_file_with_its_void_and_lost_cells_first(tmp_path):
    """Void and lost cells per arm come first in the summary, and an arm over 5 % says so in the title; a trip missing
    one run of a comparison is left out of it and counted; the second table counts the missing runs as failures; the
    skill arm says how often and when the robot asked."""
    void = {("T1-0001", "U/L3", "opus")}
    lost = {("D-0001", "U/L4", "astra")}
    runs, results = _clean_round(tmp_path, void=void, lost=lost)
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out)]) == 0
    summary = (out / "summary.txt").read_text().splitlines()
    assert summary[0].startswith(f"inputs: --results {results}; --goals: not given")
    assert summary[2].startswith("C's skill arm: ask_where")
    title = next(i for i, line in enumerate(summary) if line.startswith("== cells of the plan per arm"))
    assert title < next(i for i, line in enumerate(summary) if line.startswith("== main"))
    assert summary[title].endswith("MORE THAN 5 % VOID OR LOST: U/L3, U/L4")
    assert "  U/L3: planned 18, counted 17, void 1, lost 0 (5.6 %), not run 2" in summary
    tests = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests.csv")}
    m1 = tests[(list(P.MAIN)[0], "opus+astra", "goals")]
    assert m1["trips_left_out"] == "2" and m1["note"] == "left out (a run missing): D-0001, T1-0001"
    assert float(m1["estimate"]) == 1.0 and m1["trips"] == "7"      # both models together: both halves there
    failures = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests_missing_as_failures.csv")}
    assert failures[(list(P.MAIN)[0], "opus+astra", "goals")]["trips_left_out"] == "0"
    m3 = tests[(list(P.MAIN)[2], "opus+astra", "goals")]
    assert float(m3["estimate"]) == 0.0 and m3["family"] == "main"           # the ask arm fails as U does on sketches
    s2 = tests[(list(P.SECONDARY)[1], "opus+astra", "goals")]                 # L0 - no map: the withheld arm is found
    assert float(s2["estimate"]) == 1.0 and s2["p_t"] != ""
    cells = {(r["arm"], r["model"], r["place"]): r for r in _read_csv(out / "cells.csv")}
    ask = cells[(P.ask("L3"), "opus+astra", "all")]
    assert (ask["asked_runs"], float(ask["asked_share"])) == ("9", 0.5)
    assert float(ask["first_ask_walked_m_median_approx"]) == 7.5
    assert float(ask["first_ask_model_call_median_approx"]) == 3.0
    assert ask["first_ask_timing"] == "approximate, see known gaps (README.md)"
    assert cells[("U/L3", "opus+astra", "all")]["over_5_percent_void_or_lost"] == "True"
    assert cells[("U/L0", "opus+astra", "all")]["over_5_percent_void_or_lost"] == "False"
    runs_csv = _read_csv(out / "runs.csv")
    assert {r["plan_arm"] for r in runs_csv} >= {"none", "U-L0", "pose-L4", "ask-L3"}


def test_a_model_whose_runs_are_all_missing_never_leaves_the_other_alone_in_a_family(tmp_path):
    """Gemini's S7 (note 30): the plan has both models. When every Astra cell is lost, or never run, the line of
    both models together keeps its family and reads n 0, not tested, and Opus's own line stays exploratory; the
    blocked-way arm's B1 and B2 likewise. Before, the models came from the runs alone, and Opus alone stood in the
    main family under "both models together"."""
    every = [(t, P.ask(lv) if s == P.ASK else P.arm(s, lv)) for t in list(TRIPS)[:-1]
             for s, lv in ARMS + [(P.ASK, "L3"), (P.ASK, "L4")]]
    pairs = ("n12-n89 e1", "n13-n89 e1", "n14-n89 e2", "n15-n89 e3", "n16-n89 e4")
    m1 = list(P.MAIN)[0]
    for how in ("lost", "not_run"):
        root = tmp_path / how
        root.mkdir()
        if how == "lost":
            _, results = _clean_round(root, lost={(t, a, "astra") for t, a in every})
        else:
            _, results = _clean_round(root, cut={(t, "astra") for t in TRIPS})
        lines = _read_csv(results) + _blocked_way_lines(root / "closure_runs", void={
            (pair, arm, "astra") for pair in pairs for arm in P.CLOSURE_ARMS})
        out = root / "out"
        assert T.main(["--results", str(_write_results(root / "all.csv", lines)), "--out", str(out)]) == 0
        rows = _read_csv(out / "tests.csv")
        tests = {(r["comparison"], r["models"], r["units"]): r for r in rows}
        both = tests[(m1, "opus+astra", "goals")]
        assert (both["family"], both["n"], both["verdict"]) == ("main", "0", "not tested"), how
        alone = tests[(m1, "opus", "goals")]
        assert alone["family"] == "exploratory" and float(alone["estimate"]) == 1.0
        assert not any(r["family"] in ("main", "secondary") for r in rows if r["models"] == "opus")
        b1 = [r for r in rows if r["comparison"] == P.CLOSURE_SECONDARY[0] and r["family"] == "secondary"]
        assert [(r["models"], r["n"], r["verdict"]) for r in b1] == [("opus+astra", "0", "not tested")]
        assert b1[0]["note"].startswith("5 pair(s) not fully measured, left out")
        summary = (out / "summary.txt").read_text()
        assert f"  {m1}: " in summary and "== main family" in summary


def test_both_models_together_use_only_the_trips_with_both_halves_and_each_model_all_of_its_own(tmp_path):
    """W5's two passes (the coordinator, 18 Dec): Astra's half of every block runs first, Opus's later, and the date or
    the money can cut a half. Every number of both models together uses only the trips whose halves have both ended
    (every cell done, void or lost) and says how many; each model's own line uses all of its trips. D-0002 loses its Astra half (its goal keeps
    D-0003), T1-0003 too (its goal has no other trip, so it leaves the pooled numbers), and T1-0002's Astra half is
    cut after some cells: its M1 cells ran, but the half has not ended."""
    m1 = list(P.MAIN)[0]
    half = [(P.arm("oracle-pose", lv), "astra") for lv in P.LEVELS]       # T1-0002: Astra's told cells never ran
    runs, results = _clean_round(tmp_path, cut={("D-0002", "astra"), ("T1-0003", "astra")})
    lines = _read_csv(results)
    for ln in lines:
        if ln["trip"] == "T1-0002" and (ln["arm"], ln["model"]) in {(PLAN_ID[a], MODEL_IDS[m]) for a, m in half}:
            ln.update(state="not_run", folder="")
    out = tmp_path / "out"
    assert T.main(["--results", str(_write_results(tmp_path / "cut.csv", lines)), "--out", str(out)]) == 0
    tests = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests.csv")}
    both, opus, astra = (tests[(m1, m, "goals")] for m in ("opus+astra", "opus", "astra"))
    assert (both["trips"], both["n"], both["trips_one_model"]) == ("6", "6", "3")
    assert both["note"] == "one model only, in that model's own line: D-0002, T1-0002, T1-0003"
    assert (opus["trips"], opus["n"]) == ("9", "7") and (astra["trips"], astra["n"]) == ("7", "6")
    assert opus["trips_one_model"] == "" and float(both["estimate"]) == 1.0
    summary = (out / "summary.txt").read_text()
    assert ("both models together (opus+astra): over the 6 trips whose halves have both ended (every cell done, "
            "void or lost), of 9 trips run or tried; a trip with one model only is in that model's own lines alone: D-0002, T1-0002, T1-0003") in summary
    assert "trips with one model only 3" in summary
    cells = {(r["arm"], r["model"], r["place"]): r for r in _read_csv(out / "cells.csv")}
    u3 = cells[(P.arm("U", "L3"), "opus+astra", "all")]
    assert (u3["trips"], u3["runs"], u3["trips_one_model"]) == ("6", "12", "3")
    assert cells[(P.arm("U", "L3"), "opus", "all")]["trips"] == "9"
    # the second table: a half never run is not a missing run, so it stays out of both models together there too
    failures = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests_missing_as_failures.csv")}
    assert failures[(m1, "opus+astra", "goals")]["trips"] == "6"


def test_a_class_d_run_takes_its_trip_out_of_the_cell_line_of_both_models_as_out_of_their_tests(tmp_path):
    """README, "Goals as units" and "Cells": a trip enters a number of both models together only when every model has
    its value there, and a class-D run is in no rate. Astra's only U/L0 run on D-0002 is class D, and Opus failed that
    trip: the trip is out of the arm's line of both models (Opus's failure does not count alone there, and the goal,
    which keeps D-0003, is not averaged over two trips for one model and one for the other); it stays in Opus's own
    line; and the line of both models still says that the arm had a class-D run. The tests table already left such a
    trip out (the verifier's independent version, 22 Dec 2026, before any result of the round was read)."""
    runs, results = _clean_round(tmp_path)
    for model in ("astra", "opus"):
        record = runs / f"r_U_L0_{model}_D-0002_r0" / "evaluation" / "episode_record.json"
        rec = json.loads(record.read_text())
        if model == "astra":
            rec["failure_class"] = "D"
        else:
            rec["outcome"].update(success=False, spl=0.0, false_arrival=True)
        record.write_text(json.dumps(rec))
        _finalize(record.parents[1])
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out)]) == 0
    cells = {(r["arm"], r["model"], r["place"]): r for r in _read_csv(out / "cells.csv")}
    both, opus, astra = (cells[(P.arm("U", "L0"), m, "all")] for m in ("opus+astra", "opus", "astra"))
    assert (both["trips"], both["runs"], both["success_k"], both["goals"]) == ("8", "16", "16", "7")
    assert float(both["success_goals"]) == 1.0 and (both["class_d"], both["trips_one_model"]) == ("1", "1")
    assert (opus["trips"], opus["runs"], opus["success_k"]) == ("9", "9", "8")
    assert (astra["trips"], astra["runs"], astra["success_k"], astra["class_d"]) == ("8", "8", "8", "1")
    endings = json.loads(both["endings"])
    assert endings["class D"] == 1 and sum(endings.values()) == 17      # the 16 runs it counts and the one it lists
    tests = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests.csv")}
    assert tests[(list(P.MAIN)[0], "opus+astra", "goals")]["trips"] == "8"          # the trips of the tests, as before


def test_a_trip_whose_every_run_is_missing_is_left_out_and_counted_as_failures_in_the_second_table(tmp_path):
    """D-0001's every cell is lost: the main table leaves it out and says so; with --goals the second table counts
    its runs as failures, so M1 there has one goal more, of value 0."""
    lost = {("D-0001", P.arm(s_, lv), m) for s_, lv in ARMS for m in ("opus", "astra")}
    runs, results = _clean_round(tmp_path, lost=lost, ask=False)
    goals = tmp_path / "goals.csv"
    goals.write_text("trip,goal\n" + "".join(f"{t},{t}\n" for t in TRIPS))
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--goals", str(goals), "--out", str(out)]) == 0
    m1 = next(r for r in _read_csv(out / "tests.csv") if r["comparison"] == list(P.MAIN)[0]
              and r["models"] == "opus+astra" and r["units"] == "goals")
    assert m1["note"] == "left out (a run missing): D-0001" and m1["trips_left_out"] == "1"
    f1 = next(r for r in _read_csv(out / "tests_missing_as_failures.csv") if r["comparison"] == list(P.MAIN)[0]
              and r["models"] == "opus+astra" and r["units"] == "goals")
    assert int(f1["n"]) == int(m1["n"]) + 1 and f1["trips_left_out"] == "0"
    assert float(f1["estimate"]) == pytest.approx(float(m1["estimate"]) * int(m1["n"]) / int(f1["n"]))


def test_the_clean_round_refuses_a_folder_scan_and_every_run_that_cannot_count(tmp_path):
    runs, results = _clean_round(tmp_path, ask=False)
    marked = _write_run(tmp_path / "scan", "T1-0001", "U", "L0", "opus", 0, True, report_extra={"clean_round": "f00d"})
    with pytest.raises(SystemExit, match="is a run of the clean round"):
        T.read_old_runs([tmp_path / "scan"])
    assert marked
    lines = _read_csv(results)

    def refused(change, match, *, edit=None):
        changed = [dict(ln) for ln in lines]
        change(changed)
        path = _results(tmp_path / "changed.csv", changed)
        if edit:
            edit()
        with pytest.raises(SystemExit, match=match):
            T.read_results(path)

    first = lines[0]
    refused(lambda ls: ls[1].update(folder=first["folder"]), "counts too")                       # one folder, two cells
    refused(lambda ls: ls[0].update(arm="U-L1"), "not the planned")                             # the record is U/L0's
    refused(lambda ls: ls[0].update(arm="L9-x"), "drifted apart")                               # an arm id not known
    refused(lambda ls: ls[0].update(state="done"), "not one of")
    refused(lambda ls: ls[0].update(plan_sha256="beef"), "names 2 plans")
    refused(lambda ls: [ln.update(plan_sha256="beef") for ln in ls], "not the clean round's plan")
    refused(lambda ls: ls[0].update(state="parked"), "not finished")          # class D waiting for the coordinator
    rec = Path(first["folder"]) / "evaluation" / "episode_record.json"
    doc = json.loads(rec.read_text())
    refused(lambda ls: None, "changed after the run was finalized",
            edit=lambda: rec.write_text(json.dumps({**doc, "outcome": {**doc["outcome"], "success": True}})))
    rec.write_text(json.dumps(doc))
    leaky = Path(lines[1]["folder"])
    lrec = json.loads((leaky / "evaluation" / "episode_record.json").read_text())
    lrec["integrity"] = {"leak_scan": "hits", "leak_hits": {"count": 1, "files": ["calls/0002/prompt.txt"]}}
    (leaky / "evaluation" / "episode_record.json").write_text(json.dumps(lrec))
    _finalize(leaky)
    refused(lambda ls: None, "leak scan found 1 hit")
    lrec["integrity"] = {"leak_scan": "clean"}
    (leaky / "evaluation" / "episode_record.json").write_text(json.dumps(lrec))
    _finalize(leaky)
    second = Path(lines[2]["folder"])
    srec = json.loads((second / "evaluation" / "episode_record.json").read_text())
    srec["outcome"].update(rerun=True, supersedes=json.loads(rec.read_text())["ids"]["run_id"])
    (second / "evaluation" / "episode_record.json").write_text(json.dumps(srec))
    _finalize(second)
    refused(lambda ls: None, "replaced it")


def test_the_void_or_lost_alarm_reads_the_cells_the_driver_ran_or_tried():
    """Planned is counts + void + lost (a cell not run is no part of it), and the alarm is their void or lost share:
    3 void of 54 planned is 5.6 %, over 5 %; six cells not run change nothing."""
    arm = P.arm("oracle-pose", "L2")
    cells = ([{"arm": arm, "model": "opus", "state": "counts"}] * 51 + [{"arm": arm, "model": "opus", "state": "void"}]
             * 3 + [{"arm": arm, "model": "opus", "state": "not_run"}] * 6)
    s = T.arm_states(cells)[(arm, "all")]
    assert (s["planned"], s["counts"], s["void"], s["lost"], s["not_run"]) == (54, 51, 3, 0, 6) and "not_used" not in s
    assert s["counts"] + s["void"] + s["lost"] == s["planned"] and s["over"] and s["share"] == pytest.approx(3 / 54)
    lines = T.state_lines(T.arm_states(cells))
    assert lines[0].endswith(f"MORE THAN 5 % VOID OR LOST: {arm}")
    assert lines[1] == f"  {arm}: planned 54, counted 51, void 3, lost 0 (5.6 %), not run 6"


def test_a_blocked_way_record_passes_every_check_a_main_record_passes(tmp_path, monkeypatch):
    """Gemini's SC1 (the coordinator, 18 Dec): the blocked-way arm's records take the main arm's one path
    (``cr_tables.counted_record``), so every check of a main record holds on a blocked-way record: (1) the folder
    named, (2) named once, (3) a scored record, (4) the planned run (episode, which the line must name, model,
    level, run index), (5) sealed, (6) the integrity rule, (7) made by the clean round's code, (8) no counted run
    replaced by a counted re-run (two runs per cell: a superseded run 1 beside its run 2), (9) a class-D run in no
    value of the first table and a failure in the mirror."""
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": CLEAN_COMMIT, "commit_named": CLEAN_COMMIT, "closure_runs": 2})
    lines = _blocked_way_lines(tmp_path / "arm", runs=2)
    assert T.read_results(_write_results(tmp_path / "ok.csv", lines))[2]["closure_lines"]

    def refused(change, match, *, edit=None, undo=None):
        changed = [dict(ln) for ln in lines]
        change(changed)
        if edit:
            edit()
        with pytest.raises(SystemExit, match=match):
            T.read_results(_write_results(tmp_path / "changed.csv", changed))
        if undo:
            undo()

    def record(ln):
        return Path(ln["folder"]) / "evaluation" / "episode_record.json"

    def rewrite(ln, doc):
        record(ln).write_text(json.dumps(doc))
        _finalize(Path(ln["folder"]))

    first, other = lines[0], next(ln for ln in lines[1:] if ln["map"] == lines[0]["map"])
    doc = json.loads(record(first).read_text())
    refused(lambda ls: ls[0].update(folder=""), "counts no folder")                                       # (1)
    refused(lambda ls: ls[1].update(folder=first["folder"]), "counts too")                               # (2)
    refused(lambda ls: None, "holds no scored record", edit=lambda: record(first).rename(str(record(first)) + ".x"),
            undo=lambda: Path(str(record(first)) + ".x").rename(record(first)))                         # (3)
    refused(lambda ls: ls[0].update(episode=""), "names no episode")                                     # (4)
    refused(lambda ls: ls[0].update(episode=first["episode"].replace("-0012", "-0013")), "not the planned")
    refused(lambda ls: ls[0].update(model=MODEL_IDS["astra"] if "opus" in first["cell"] else MODEL_IDS["opus"]),
            "not the planned")
    refused(lambda ls: None, "not the planned", edit=lambda: rewrite(first, {**doc, "ids": {**doc["ids"],
            "map_level": "L0s1" if doc["ids"]["map_level"] == "L0" else "L0"}}), undo=lambda: rewrite(first, doc))
    refused(lambda ls: ls[0].update(repeat=1), "not the planned")
    refused(lambda ls: None, "changed after the run was finalized",                                       # (5)
            edit=lambda: record(first).write_text(json.dumps({**doc, "outcome": {**doc["outcome"], "spl": 1.0}})),
            undo=lambda: rewrite(first, doc))
    refused(lambda ls: None, "leak scan found 1 hit", edit=lambda: rewrite(first, {**doc, "integrity": {           # (6)
            "leak_scan": "hits", "leak_hits": {"count": 1, "files": ["calls/0002/prompt.txt"]}}}),
            undo=lambda: rewrite(first, doc))
    refused(lambda ls: None, "not the clean round's", edit=lambda: rewrite(first, {**doc, "ids": {               # (7)
            **doc["ids"], "method_commit": ROUND1_COMMIT}}), undo=lambda: rewrite(first, doc))
    run2 = next(ln for ln in lines if ln["cell"] == first["cell"].replace(":r0", ":r1"))                        # (8)
    doc2 = json.loads(record(run2).read_text())
    refused(lambda ls: None, "replaced it", edit=lambda: rewrite(run2, {**doc2, "outcome": {
            **doc2["outcome"], "rerun": True, "supersedes": doc["ids"]["run_id"]}}), undo=lambda: rewrite(run2, doc2))
    assert other
    rewrite(first, {**doc, "failure_class": "D"})                                                              # (9)
    _, results = _clean_round(tmp_path / "main", ask=False)
    out = tmp_path / "out"
    assert T.main(["--results", str(_write_results(tmp_path / "d.csv", _read_csv(results) + lines)),
                   "--out", str(out)]) == 0
    runs_of = {}
    for name in ("closures.csv", "closures_missing_as_failures.csv"):
        runs_of[name] = [r for r in _read_csv(out / name) if (r["pair"], r["model"], r["map"], r["world"], r["repeat"])
                         == ("n12-n89:e1", "opus", first["map"], first["world"], "0")]
    assert runs_of["closures.csv"] == []                       # in no value of the first table
    assert [float(r["spl"]) for r in runs_of["closures_missing_as_failures.csv"]] == [0.0]    # a failure in the mirror
    assert f"; class D (in no rate; a failure in the mirror) 1" in (out / "summary.txt").read_text()


def test_no_run_of_another_round_or_plan_enters_the_tables(tmp_path, monkeypatch):
    """Gemini's note 25 (the coordinator, 18 Dec): the results file must name the plan pinned beside the analysis,
    that plan must pin a code commit, and every record read (main, blocked way, check) must have been made by it: a
    run of round 1 (code 584e7b4a) or of changed code (+dirty) never enters, and a clean-round run is never read as
    an old one."""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"gates": {"commit": CLEAN_COMMIT}}))
    got = REAL_IDENTITY(plan)
    assert (got["plan_sha256"], got["commit"]) == (hashlib.sha256(plan.read_bytes()).hexdigest(), CLEAN_COMMIT)
    pinned = REAL_IDENTITY()                          # the plan pinned today: the round's own, with its code commit
    assert pinned["plan_sha256"] == hashlib.sha256((HERE / "driver_plan.json").read_bytes()).hexdigest()
    assert pinned["plan_sha256"] == ROUND_PLAN_SHA256 and pinned["commit"] == pinned["commit_named"] == ROUND_COMMIT
    runs, results = _clean_round(tmp_path, ask=False)
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: pinned)
    with pytest.raises(SystemExit, match="not the clean round's plan"):
        T.read_results(results)                      # "f00d" is not the pinned plan's sha256
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": None, "commit_named": "TO-BE-PINNED"})      # a plan whose commit is not pinned
    with pytest.raises(SystemExit, match="pins no code commit"):
        T.read_results(results)
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": CLEAN_COMMIT, "commit_named": CLEAN_COMMIT})
    assert T.read_results(results)[0]                # the made-up clean round reads
    first = Path(_read_csv(results)[0]["folder"])
    rec_path = first / "evaluation" / "episode_record.json"
    rec = json.loads(rec_path.read_text())
    for made in (ROUND1_COMMIT, CLEAN_COMMIT + "+dirty", None):
        rec["ids"]["method_commit"] = made
        rec_path.write_text(json.dumps(rec))
        _finalize(first)
        with pytest.raises(SystemExit, match="not the clean round's c1eac1eac1ea"):
            T.read_results(results)
    rec["ids"]["method_commit"] = CLEAN_COMMIT
    rec_path.write_text(json.dumps(rec))
    _finalize(first)
    with pytest.raises(SystemExit, match="is a run of the clean round"):      # never read as an old round's run
        T.read_old_runs([runs])
    blocked = _blocked_way_lines(tmp_path / "blocked")
    folder = Path(blocked[0]["folder"])
    crec = json.loads((folder / "evaluation" / "episode_record.json").read_text())
    crec["ids"]["method_commit"] = ROUND1_COMMIT
    (folder / "evaluation" / "episode_record.json").write_text(json.dumps(crec))
    _finalize(folder)
    with pytest.raises(SystemExit, match="not the clean round's"):
        T.read_results(_write_results(tmp_path / "blocked.csv", blocked))
    check = tmp_path / "check"
    _write_run(check, "T1-0001", P.ASK, "L3", "opus", 0, False, label=P.ASK_LABEL, ask=(1, 10, 3, 4, 7.5))
    with pytest.raises(SystemExit, match="the check run .* not the clean round's"):
        T.main(["--results", str(results), "--check-runs", str(check), "--out", str(tmp_path / "out")])


def test_an_old_round_leaves_out_what_cannot_count_and_never_pools_a_blank_map_with_a_withheld_one(tmp_path):
    runs = tmp_path / "runs"
    old = _write_run(runs, "T1-0001", "U", "blank", "opus", 0, False)
    new = _write_run(runs, "T1-0002", "U", "L0", "opus", 0, True, name="rerun", rerun_of="gone")
    _write_run(runs, "T1-0003", "U", "L0", "opus", 0, True, name="gone")
    leak = _write_run(runs, "T1-0002", "U", "L1", "opus", 0, True,
                      integrity={"leak_scan": "hits", "leak_hits": {"count": 2, "files": []}})
    rows = {r["run"]: r for r in T.read_old_runs([runs])}
    assert rows[old]["arm"] == "U/blank" and rows[old]["excluded"] is None
    assert rows["gone"]["excluded"] == "refused: replaced by its re-run rerun" and rows[new]["excluded"] is None
    assert rows[leak]["excluded"].startswith("refused: its leak scan found 2 hit")
    assert {r["run"]: r["arm"] for r in T.read_old_runs([runs], blank_as_none=True)}[old] == "U/none"
    _write_run(runs, "T1-0003", "U", "none", "opus", 0, False)
    with pytest.raises(SystemExit, match="never pooled"):
        T.read_old_runs([runs], blank_as_none=True)


def test_the_swap_rule_puts_k_in_m3_when_a_model_never_asks_in_its_check_trips(tmp_path):
    runs, results = _clean_round(tmp_path, ask=False)
    check = tmp_path / "check"
    for trip in ("T1-0001", "D-0001"):
        _write_run(check, trip, P.ASK, "L3", "opus", 0, False, label=P.ASK_LABEL, ask=(1, 10, 3, 4, 7.5),
                   commit=CLEAN_COMMIT)
        _write_run(check, trip, P.ASK, "L3", "astra", 0, False, label=P.ASK_LABEL, ask=(0, 0, 0, 0, 0.0),
                   commit=CLEAN_COMMIT)
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--check-runs", str(check), "--out", str(out)]) == 0
    plan = json.loads((out / "plan.json").read_text())
    assert plan["m3"] == "K" and plan["skill_check"]["never_asked"] == ["astra"]
    assert plan["skill_check"]["per_model"]["opus"] == {"check_trips": 2, "asked_in": 1 + 1, "left_out": 0}
    names = [r["comparison"] for r in _read_csv(out / "tests.csv") if r["family"] == "main"]
    assert any(n.startswith("C the cause probe: the skill arm, told once at the start (K)") for n in names)
    assert not any("cure" in n for n in list(P.main_tests()) + list(P.main_tests("K")) + P.PLAN_MAIN_TESTS["order"])
    s7 = next(r for r in _read_csv(out / "tests.csv") if r["comparison"] == P.S7_NAME)
    assert s7["note"].startswith("not planned: the plan has no cells of oracle-ask-where/L3")
    assert T.skill_check([])["m3"] == "ask_where"


def test_a_crashed_or_refused_check_run_never_moves_the_swap_rule(tmp_path):
    """A check run of class D (the simulator's fault) or refused (a leak hit) says nothing about asking: it is left
    out and counted, so a model whose only check run crashed does not put K in M3 (Gemini, 18 Dec)."""
    check = tmp_path / "check"
    _write_run(check, "T1-0001", P.ASK, "L3", "opus", 0, False, label=P.ASK_LABEL, ask=(0, 0, 0, 0, 0.0),
               class_d=True)
    _write_run(check, "D-0001", P.ASK, "L3", "opus", 0, False, label=P.ASK_LABEL, ask=(0, 0, 0, 0, 0.0),
               integrity={"leak_scan": "hits", "leak_hits": {"count": 1, "files": ["x"]}})
    _write_run(check, "T1-0001", P.ASK, "L3", "astra", 0, False, label=P.ASK_LABEL, ask=(1, 10, 3, 4, 7.5))
    rows = [T.read_run(f.parent.parent) for f in sorted(check.rglob(str(T.RECORD)))]
    assert sum(1 for r in rows if r["class_d"]) == 1 and sum(1 for r in rows if r["refusal"]) == 1
    got = T.skill_check(rows)
    assert got["m3"] == "ask_where" and got["never_asked"] == []
    assert got["per_model"] == {"astra": {"check_trips": 1, "asked_in": 1, "left_out": 0},
                                "opus": {"check_trips": 0, "asked_in": 0, "left_out": 2}}


def _driver_plan():
    """The driver's plan (W5): the live file when this checkout holds it, else the copy pinned beside the analysis
    (since the freeze of 21 Dec 2026 the freeze commit's scripts/clean_round_plan.json, byte for byte)."""
    live = ROOT / "scripts" / "clean_round_plan.json"
    return json.loads((live if live.is_file() else HERE / "driver_plan.json").read_text())


def test_the_plan_carries_the_analysis_s_order_and_trip_rule_word_for_word():
    """W5's plan (cr/driver ca897f35) holds analysis.main_tests and analysis.trip_rule, so that the owner's approval
    of its sha256 covers them: once written they must be the analysis's own (``cr_plan.PLAN_MAIN_TESTS``,
    ``cr_goals.TRIP_RULE``), and the order is the main family's."""
    assert [x.split(" ", 1)[0] for x in P.PLAN_MAIN_TESTS["order"]] == [n.split(" ", 1)[0] for n in P.FAMILIES["main"]]
    assert all(P.PLAN_MAIN_TESTS["order"][i] == n for i, n in enumerate(P.FAMILIES["main"]) if not n.startswith("C "))
    written = _driver_plan().get("analysis") or {}
    if written.get("main_tests") is not None:
        assert written["main_tests"] == P.PLAN_MAIN_TESTS
    if written.get("trip_rule") is not None:
        assert written["trip_rule"] == G.TRIP_RULE


def test_every_arm_of_the_driver_s_plan_is_found_and_every_comparison_is_planned_or_says_not(tmp_path):
    """Plan and analysis cannot drift apart: every arm id of the driver's plan has its arm here, no two ids share one,
    and on made-up runs of every arm the command finds each one, and names a comparison whose arms the plan lacks
    "not planned"."""
    plan = _driver_plan()

    def group(a):              # an arm whose group the plan's block_b choice decides (ask_where or K in block b)
        g = a["group"]
        return g[plan["choices"][g["by"]]] if isinstance(g, dict) else g
    arms = [a for a in plan["arms"] if group(a) != "closures"]
    assert {a["id"] for a in plan["arms"]} <= set(P.PLAN_ARMS)
    names = [P.PLAN_ARMS[a["id"]] for a in arms]
    assert len(set(names)) == len(names)
    assert all(a["setting"] == P.PLAN_ARMS[a["id"]].split("/")[0] for a in arms)
    blocked = {a["id"]: a for a in plan["arms"] if group(a) == "closures"}
    assert set(blocked) == set(P.CLOSURE_ARMS)                       # the four cells of a pair, as the analysis reads them
    for arm_id, a in blocked.items():
        mp, world = P.CLOSURE_ARMS[arm_id]
        assert a["setting"] == P.CLOSURE_SETTING == "oracle-pose"     # the position told always (the coordinator)
        assert (a["level"], a["world"]) == ("L0" if mp == "M0" else "silent", "open" if world == "open" else "closure")
    runs, lines = tmp_path / "runs", []
    trips = ["T1-0001", "T1-0003", "I13-0001"]
    for block, trip in enumerate(trips, start=1):
        for a in arms:
            name = P.PLAN_ARMS[a["id"]]
            setting, rest = name.split("/", 1)
            level, _, label = rest.partition("[")
            for model in ("opus", "astra"):
                folder = _write_run(runs, trip, setting, level, model, 0, model == "opus", commit=CLEAN_COMMIT,
                                    label=label.rstrip("]") or None, name=f"r_{a['id']}_{model}_{trip}")
                lines.append({"cell": f"{trip}:{a['id']}:{model}", "group": group(a), "arm": a["id"],
                              "block": block, "trip": trip, "model": MODEL_IDS[model], "repeat": 0,
                              "state": "counts", "folder": str(runs / folder)})
    out = tmp_path / "out"
    assert T.main(["--results", str(_results(tmp_path / "results.csv", lines)), "--out", str(out)]) == 0
    found = {r["arm"] for r in _read_csv(out / "cells.csv")}
    assert set(names) <= found
    planned = set(names)
    for r in _read_csv(out / "tests.csv"):
        if r["family"] == "exploratory" or r["units"] != "goals" or r["comparison"][0] == "B":
            continue
        name = r["comparison"].split(" [without the ")[0]       # a descriptive line without W3's or W7's trips too
        name = name.split(" [on the subset: ")[0]               # and one on a subset fixed before the round
        weights = {**P.main_tests(), **P.secondary_tests(), **P.exploratory_tests()}[name.removeprefix("E SPL: ")]
        outside = sorted(a for a in weights if a not in planned)
        assert r["note"].startswith("not planned") == bool(outside), (r["comparison"], r["note"])


def test_the_crossed_bootstrap_keeps_two_pairs_of_one_closure_and_goal(tmp_path):
    """Closure c0 has two pairs at goal g0 (gains 0 and 1), closure c1 one at goal g1 (gain 0.5): the point estimate
    is 0.5, and so is every draw of the crossed bootstrap (each closure's value is the mean of its pairs; before, the
    second pair of (c0, g0) overwrote the first, and the draws centred on 0 or 1's side)."""
    effects = {(p, m): {"closure": c, "goal": g, "cost": 0.1, "gain": gain}
               for p, c, g, gain in (("p1", "c0", "g0", 0.0), ("p2", "c0", "g0", 1.0), ("p3", "c1", "g1", 0.5))
               for m in ("opus", "astra")}
    assert np.mean(list(CL.unit_values(effects, "gain", ["opus", "astra"]).values())) == pytest.approx(0.5)
    boot = CL.crossed_bootstrap(effects, ["opus", "astra"], resamples=500)
    assert len(boot) > 300 and np.allclose(boot[:, 1], 0.5)


def test_b4_uses_the_same_models_and_measured_pairs_as_b1_to_b3(tmp_path):
    """A pair that one model never ran (p99: opus alone, its four cells) is in no test of the arm, B4 neither: with
    predictions equal to the measured pairs' own values, B4's deviations are all 0 (before, p99's opus deviation of
    5 entered closure c0)."""
    path = _closure_table(tmp_path / "closures.csv")
    rows = list(csv.DictReader(path.open()))
    lone = [dict(r, run=f"lone{i}", pair="p99", goal="g9", spl=str(float(r["spl"]) + (5.0 if r["map"] == "M0" and
                                                                                     r["world"] == "open" else 0)))
            for i, r in enumerate(rows) if r["pair"] == "p00" and r["model"] == "opus"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + lone)
    effects = CL.pair_effects(CL.read_table(path))
    measured = CL.pair_values(effects, ["opus", "astra"])
    assert "p99" not in measured and len(measured) == 18
    pred = tmp_path / "pred.csv"
    pred.write_text("pair,predicted_cost,predicted_gain\n" + "".join(
        f"{p},{v['cost']},{v['gain']}\n" for p, v in measured.items()) + "p99,0.1,0.3\n")
    b4 = {r["comparison"]: r for r in CL.tests_from(path, pred) if r["comparison"].startswith("B4")
          and r["models"] == "opus+astra"}
    assert b4["B4 observed - predicted cost"]["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert b4["B4 observed - predicted gain (touch)"]["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert b4["B4 observed - predicted cost"]["n"] == 6 and b4["B4 observed - predicted cost"]["family"] == "descriptive"


def test_no_quantile_of_an_empty_list(tmp_path):
    rows = [{"model": m, "trip": t, "goal": t, "arm": a, "success": s, "class_d": False, "excluded": None,
             "area": "T1", "indoor": False}
            for m in ("opus", "astra") for t in ("T1-0001", "T1-0002")
            for a, s in ((P.arm(P.TOLD, "L3"), True), (P.arm(P.TOLD, "L4"), True), (P.arm(P.U, "L3"), True),
                         (P.arm(P.U, "L4"), True), (P.arm(P.K, "L3"), False), (P.arm(P.K, "L4"), False))]
    got = T.recovered_share(rows, {"T1-0001": "T1-0001", "T1-0002": "T1-0002"}, ["opus", "astra"], "K")
    assert got["share"] is None and got["lo"] is None                   # told - U is 0 in every draw: no ratio


def test_the_stratified_permutation_counts_its_arrangements_exactly_beyond_the_float_range():
    """Gemini (note 53): the count of arrangements was a float product, infinite from 224 strata of 24 on (this
    round's most is about 66), and int() of it raised; it is an exact int now, and so many strata take the drawn
    branch: every stratum observed at its largest value, no draw reaches the sum, p = 1 / (draws + 1)."""
    options = [[1.0, -1.0] + [0.0] * 22 for _ in range(230)]           # 24 values each: 24^230 > 1.8e308
    assert math.prod(len(o) for o in options) > 10 ** 308
    res = S.stratified_permutation(options, draws=2000)
    assert (res["method"], res["moving"], res["p"]) == ("2000 random draws of the strata, seed 20261218", 230,
                                                        1 / 2001)
    exact = S.stratified_permutation([[0.5, -0.5]] * 3 + [[1.0, 1.0]])   # 2^3 arrangements, one stratum fixed
    assert (exact["p"], exact["moving"], exact["method"]) == (1 / 8, 3, "exact, 8 draws of the strata")


# U on L0, L1, L3, L4, then told (oracle-pose) and the ask arm on L3, L4, per (model, trip): 2 of M1's 8 blocks can
# change; F has 6 pairs where the told arm alone succeeded and 2 where U alone did; C 2 and 1.
WITHIN_RUNS = {("opus", "ZA-0001"): "1100 11 01", ("opus", "ZA-0002"): "1111 10 11", ("opus", "ZA-0003"): "0000 10 00",
               ("opus", "ZB-0004"): "1111 11 01", ("astra", "ZA-0001"): "1111 11 11", ("astra", "ZA-0002"): "0000 11 10",
               ("astra", "ZA-0003"): "1000 01 00", ("astra", "ZB-0004"): "1111 01 11"}
WITHIN_GOALS = {"ZA-0001": "ZA-0001", "ZA-0002": "ZA-0001", "ZA-0003": "ZA-0003", "ZB-0004": "ZB-0004"}


def _within_rows():
    arms = [P.arm(P.U, lv) for lv in ("L0", "L1", "L3", "L4")] + [P.arm(P.TOLD, "L3"), P.arm(P.TOLD, "L4"),
                                                                    P.ask("L3"), P.ask("L4")]
    return [{"model": m, "trip": t, "goal": WITHIN_GOALS[t], "arm": a, "success": bool(int(v)), "class_d": False,
             "excluded": None, "area": t[:2], "indoor": False}
            for (m, t), code in WITHIN_RUNS.items() for a, v in zip(arms, code.replace(" ", ""))]


def _relabelled(rows, weights, scope):
    """The oracle: the runs themselves relabelled, every distinct arrangement of their values over the arm labels
    inside each stratum (a (model, trip) for arms of one setting, else a (model, trip, level)), each equally likely,
    and on each the main estimate recomputed by ``contrast``: (observed estimate, two-sided p, the mean over goals of
    the variance of the goal's value over the arrangements)."""
    use = [r for r in rows if r["arm"] in weights and r["model"] in scope]
    one = len({a.split("/")[0] for a in weights}) == 1
    strata = {}
    for r in use:
        strata.setdefault((r["model"], r["trip"]) if one else
                          (r["model"], r["trip"], r["arm"].split("/")[1].split("[")[0]), []).append(r)
    keys = sorted(strata)

    def run(assign):
        new = [{**r, "success": v} for k, vals in zip(keys, assign) for r, v in zip(strata[k], vals)]
        c = T.contrast(new, weights, WITHIN_GOALS, scope)
        return c["over_goals"]["t"]["mean"], c["goals"]
    observed, _ = run([tuple(r["success"] for r in strata[k]) for k in keys])
    got = [run(a) for a in itertools.product(*[sorted(set(itertools.permutations([r["success"] for r in strata[k]])))
                                                 for k in keys])]
    p = sum(abs(e) >= abs(observed) - 1e-12 for e, _ in got) / len(got)
    noise = np.mean([np.var([g[goal] for _, g in got]) for goal in got[0][1]])
    return observed, p, float(noise)


def test_the_within_trip_table_relabels_runs_inside_each_trip_with_the_main_estimate_s_weights():
    """Gemini's note 29, section 3: for M1, F and C, both models together and each alone, the p of the main estimate
    when the arm labels of the runs are permuted inside each trip alone (a block of four for M1, a pair per level for
    F and C), the goals, trips and weights held fixed: equal to relabelling the runs themselves and recomputing the
    main estimate (``contrast``) on every arrangement; the estimate is the main one; the discordant counts and the
    variance shares are beside it, the label says what it treats as fixed."""
    rows = _within_rows()
    table = T.within_trip(rows, WITHIN_GOALS, m3=P.M3_DEFAULT)
    lines = {(r["comparison"].split(" ", 1)[0], r["models"]): r for r in table}
    assert len(table) == 9 and {n for n, _ in lines} == {"M1", "F", "C"}
    for name, weights in list(P.main_tests(P.M3_DEFAULT).items())[:3]:
        for scope in (["opus", "astra"], ["opus"], ["astra"]):
            r = lines[(name.split(" ", 1)[0], "+".join(scope))]
            observed, p, noise = _relabelled(rows, weights, scope)
            assert r["estimate"] == pytest.approx(observed, abs=1e-12)
            assert r["estimate"] == pytest.approx(T.contrast(rows, weights, WITHIN_GOALS, scope)["over_goals"]["t"]["mean"])
            assert r["p_within_trip"] == pytest.approx(p, abs=1e-12) and r["method"].startswith("exact")
            assert r["var_within_trip"] == pytest.approx(noise, abs=1e-12)
            assert r["share_within_trip"] == pytest.approx(min(1.0, noise / r["var_goal_values"]))
            assert r["share_between_goal"] == pytest.approx(1.0 - r["share_within_trip"])
    m1, f, c = lines[("M1", "opus+astra")], lines[("F", "opus+astra")], lines[("C", "opus+astra")]
    assert (m1["strata"], m1["strata_that_can_change"], m1["k_plus"], m1["k_minus"]) == (8, 2, 2, 0)
    assert m1["p_within_trip"] == pytest.approx(1 / 6) and m1["estimate"] == pytest.approx(1 / 6)
    assert (f["strata"], f["strata_that_can_change"], f["k_plus"], f["k_minus"]) == (16, 8, 6, 2)
    assert (c["strata"], c["strata_that_can_change"], c["k_plus"], c["k_minus"]) == (16, 3, 2, 1)
    assert lines[("M1", "opus")]["p_within_trip"] == pytest.approx(1 / 3)
    assert f["label"] == ("treats these 3 goals and their 4 trips as fixed; tests run-to-run sampling noise only, "
                          "not generalization to new goals")
    assert {r["strata_left_out"] for r in table} == {0} and f["question"] == T.WITHIN_QUESTION
    dropped = [r for r in rows if not (r["model"] == "astra" and r["trip"] == "ZA-0003" and r["arm"] == "U/L4")]
    f = {r["models"]: r for r in T.within_trip(dropped, WITHIN_GOALS) if r["comparison"].startswith("F")}
    assert (f["opus+astra"]["strata"], f["opus+astra"]["strata_left_out"], f["opus+astra"]["trips"]) == (12, 4, 3)
    assert (f["astra"]["strata"], f["astra"]["strata_left_out"], f["opus"]["strata_left_out"]) == (6, 2, 0)
    assert f["opus+astra"]["estimate"] == pytest.approx(T.contrast(dropped, P.main_tests(P.M3_DEFAULT)[
        list(P.MAIN)[1]], WITHIN_GOALS, ["opus", "astra"])["over_goals"]["t"]["mean"])
    unplanned = T.within_trip(rows, WITHIN_GOALS, planned={a for a in P.main_tests(P.M3_DEFAULT)[list(P.MAIN)[1]]})
    assert {r["note"] for r in unplanned if r["comparison"].startswith("C")} == {
        f"not planned: the plan has no cells of {P.ask('L3')}, {P.ask('L4')}"}


def test_the_command_writes_the_within_trip_table_and_its_mirror_beside_the_tests_never_in_them(tmp_path):
    """The one command writes within_trip_noise.csv and, from the missing-as-failures runs, its mirror; their
    estimates are tests.csv's; tests.csv gains no column; the summary gives the counts and the between-goal share,
    never the p (Gemini's note 29)."""
    void = {("T1-0001", "U/L3", "opus")}
    lost = {("D-0001", "U/L4", "astra")}
    runs, results = _clean_round(tmp_path, void=void, lost=lost)
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out)]) == 0
    tests = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / "tests.csv")}
    assert not [k for k in next(iter(tests.values())) if "within" in k or "strata" in k]
    for name, mirror in (("", "tests.csv"), ("_missing_as_failures", "tests_missing_as_failures.csv")):
        within = {(r["comparison"], r["models"]): r for r in _read_csv(out / f"within_trip_noise{name}.csv")}
        main = {(r["comparison"], r["models"], r["units"]): r for r in _read_csv(out / mirror)}
        assert len(within) == 9 and list(next(iter(within.values()))) == list(T.WITHIN_FIELDS)
        for (comparison, models), r in within.items():
            assert float(r["estimate"]) == pytest.approx(float(main[(comparison, models, "goals")]["estimate"]))
            assert int(r["goals"]) == int(main[(comparison, models, "goals")]["n"])
    m1, f, c = (_read_csv(out / "within_trip_noise.csv")[k] for k in (0, 3, 6))
    assert (m1["models"], m1["goals"], m1["trips"], m1["strata"], m1["strata_left_out"]) == ("opus+astra", "6", "7",
                                                                                             "14", "4")
    assert (f["strata"], f["strata_left_out"], f["k_plus"], f["k_minus"]) == ("28", "8", "28", "0")
    assert (c["strata_that_can_change"], float(c["p_within_trip"]), c["method"]) == ("0", 1.0, "no stratum can change")
    mirror = _read_csv(out / "within_trip_noise_missing_as_failures.csv")[3]
    assert (mirror["strata"], mirror["strata_left_out"], mirror["trips"]) == ("36", "0", "9")
    summary = (out / "summary.txt").read_text().splitlines()
    at = summary.index(next(x for x in summary if x.startswith("== within-trip noise (within_trip_noise.csv;")))
    assert summary[at + 1:at + 4] == [
        "  M1 [opus+astra]: 6 goals, 7 trips; k+ 14, k- 0 of 14 strata (4 left out)",
        "  F [opus+astra]: 6 goals, 7 trips; k+ 28, k- 0 of 28 strata (8 left out)",
        "  C [opus+astra]: 6 goals, 7 trips; k+ 0, k- 0 of 28 strata (8 left out)"]
    assert any(x.startswith("== within-trip noise (every missing run a failure)") for x in summary)
    assert summary[at].endswith("the p is in the file, not here)") and not [x for x in summary if "p_within" in x]


def test_the_main_family_is_also_described_without_w3_s_trips_whose_walk_goes_through_a_solid(tmp_path):
    """W3's final list: 12 trips whose shortest walk on the ground truth (G*) goes through a wall or a lower solid.
    Beside the main family, in both tables, a descriptive line per main comparison (both models together, over
    goals; no p, no verdict words) without those trips: its estimate and interval are the main ones on the runs of
    the other trips, a goal all of whose trips are listed is lost, and the note names the listed trips the
    comparison used. The pinned list is W3's file, byte for byte."""
    assert hashlib.sha256(T.SOLID_FILE.read_bytes()).hexdigest() == (
        "d86383e82dc4645972728440b437d2d198aebf5aaf505f6c649d5ece0d02a304")
    assert len(T.solid_trips()) == 12
    rows, listed = _within_rows(), ["ZA-0002", "ZA-0003", "ZC-0009"]
    lines = {r["comparison"].split(" ", 1)[0]: r for r in T.without_solid(rows, WITHIN_GOALS, trips=listed)}
    kept = [x for x in rows if x["trip"] not in listed]
    for name, weights in list(P.main_tests(P.M3_DEFAULT).items())[:3]:
        r, main = lines[name.split(" ", 1)[0]], T.contrast(kept, weights, WITHIN_GOALS, ["opus", "astra"])
        assert r["comparison"] == f"{name} [without the 3 trips whose G* walk goes through a solid]"
        assert (r["family"], r["models"], r["units"], r["n"], r["trips"]) == ("descriptive", "opus+astra", "goals", 2, 2)
        assert (r["estimate"], r["lo"], r["hi"]) == pytest.approx(
            (main["over_goals"]["t"]["mean"], main["over_goals"]["t"]["lo"], main["over_goals"]["t"]["hi"]))
        assert r.get("p_t") is None and T.verdict(r) == "descriptive"
        assert r["note"].endswith("2 of them among this comparison's trips: ZA-0002, ZA-0003; goals lost with them 1")
    assert lines["I"]["note"] == f"not run: no runs of {P.arm(P.TOLD, 'L0')}, {P.arm(P.TOLD, 'L1')}"
    runs, results = _clean_round(tmp_path)
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out)]) == 0
    for table in ("tests.csv", "tests_missing_as_failures.csv"):
        solid = [r for r in _read_csv(out / table) if "G* walk goes through a solid" in r["comparison"]]
        assert [r["comparison"].split(" ", 1)[0] for r in solid] == ["M1", "F", "C", "I"]
        assert {(r["family"], r["verdict"], r["p_t"], r["n"], r["trips"]) for r in solid} == {
            ("descriptive", "descriptive", "", "4", "6")}
        assert solid[0]["note"].endswith(": I13-0001, I13-0002, I24-0001; goals lost with them 3")
    summary = (out / "summary.txt").read_text().splitlines()
    at = summary.index(next(x for x in summary if x.startswith("== descriptive: the main family without the 12")))
    assert summary[at + 1] == ("  M1: +1.000 [+1.000, +1.000] (goals 4, trips 6, runs 48); 3 of them among this "
                               "comparison's trips: I13-0001, I13-0002, I24-0001; goals lost with them 3")
    assert json.loads((out / "plan.json").read_text())["sha256"][T.SOLID_FILE.name].startswith("d86383e8")


def test_m1_and_the_path_efficiency_lines_are_described_without_w7_s_trips_apart_from_w3_s(tmp_path, monkeypatch):
    """W7's list (its final table, 19 Dec; until then a made-up stand-in of no study trip): the trips whose L0 or L1
    text route is over 1.5 times L*, as the text's goal place stands elsewhere on the goal. Beside the tests, in both
    tables, the main test M1's success difference and the path-efficiency (SPL) line of every main and secondary
    comparison, both models together over goals, with all trips and without the listed ones; no p, no verdict words.
    The two lists and their two descriptive families never mix: each leaves out its own trips alone, names its list in
    ``without``, and has its own part of the summary."""
    assert hashlib.sha256(T.LONG_ROUTE_FILE.read_bytes()).hexdigest() == (     # W7's list and its pin come on 19 Dec
        "69c9aa63bc92619796ddc8747c0528a4f4b4d6646745f809bd7921c51e46d8b8")
    spl = {"ZA-0001": 0.9, "ZA-0002": 0.6, "ZA-0003": 0.3, "ZB-0004": 0.8}
    rows = [{**r, "spl": spl[r["trip"]] if r["success"] else 0.0} for r in _within_rows()]
    solid, listed = ["ZA-0002"], ["ZA-0003", "ZC-0009"]
    lines = T.without_long_route(rows, WITHIN_GOALS, trips=listed)
    plan = T.long_route_comparisons()
    assert [(name, value) for name, _, value in plan][:2] == [(next(iter(P.main_tests())), "success"),
                                                            (f"E SPL: {next(iter(P.main_tests()))}", "spl")]
    assert len(plan) == 1 + len(P.main_tests()) + len(P.secondary_tests())
    assert [r["comparison"] for r in lines] == [
        f"{name} [without the 2 trips whose L0 or L1 text route is over 1.5 times L*]" for name, _, _ in plan]
    kept = [x for x in rows if x["trip"] not in listed]
    measured = 0
    for r, (name, weights, value) in zip(lines, plan):
        assert (r["family"], r["measure"], r["models"], r["units"], r["without"]) == (
            "descriptive", value, "opus+astra", "goals", T.LONG_ROUTE_FILE.name)
        assert r.get("p_t") is None and T.verdict(r) == "descriptive"
        if r.get("estimate") is None:
            assert r["note"].startswith("not run: no runs of ")
            continue
        measured += 1
        part, whole = (T.contrast(x, weights, WITHIN_GOALS, ["opus", "astra"], value)["over_goals"]["t"]
                       for x in (kept, rows))
        assert (r["estimate"], r["lo"], r["hi"], r["n"]) == pytest.approx((part["mean"], part["lo"], part["hi"], 2))
        assert (r["with_estimate"], r["with_lo"], r["with_hi"], r["with_n"]) == pytest.approx(
            (whole["mean"], whole["lo"], whole["hi"], 3))
        assert r["note"].endswith("1 of them among this comparison's trips: ZA-0003; goals lost with them 1")
    assert measured == 4                                                 # M1's success; SPL of M1, F and C
    # W3's family leaves out W3's trips alone, W7's family W7's alone: each keeps the other's trip
    walls = T.without_solid(rows, WITHIN_GOALS, trips=solid)
    assert (walls[0]["trips"], lines[0]["trips"]) == (3, 3) and {r["without"] for r in walls} == {T.SOLID_FILE.name}
    assert walls[0]["estimate"] == pytest.approx(T.contrast([x for x in rows if x["trip"] not in solid],
                                                            P.main_tests()[next(iter(P.main_tests()))], WITHIN_GOALS,
                                                            ["opus", "astra"])["over_goals"]["t"]["mean"])
    assert not {r["comparison"] for r in walls} & {r["comparison"] for r in lines}
    tests = walls + lines
    by_walls, by_route = T.solid_lines(tests), T.long_route_lines(tests)
    assert len(by_walls) == 1 + 4 + 1 and len(by_route) == 1 + len(plan) + 1
    assert not [x for x in by_walls if "text route" in x] and not [x for x in by_route if "solid" in x]
    assert by_route[0].startswith("== descriptive: M1 and the path-efficiency (SPL) lines, with all trips and without "
                                  "the 2 trips whose L0 or L1 text route is over 1.5 times L* (W7's list, "
                                  "trips_long_text_route.csv, 1 of them in this round's trips; ")
    assert by_route[1] == ("  M1 success: all trips +0.167 [-0.192, +0.525] (goals 3, trips 4); without them +0.125 "
                           "[-1.463, +1.713] (goals 2, trips 3, runs 24); 1 of them among this comparison's trips: "
                           "ZA-0003; goals lost with them 1")
    assert by_route[2].startswith("  SPL M1: all trips +0.100 ") and by_route[5] == (
        f"  SPL I: not run: no runs of {P.arm(P.TOLD, 'L0')}, {P.arm(P.TOLD, 'L1')}")
    # the command: both tables carry both families, apart; the summary has a part for each
    w7 = tmp_path / "w7" / T.LONG_ROUTE_FILE.name
    w7.parent.mkdir()
    w7.write_text("trip,levels\nT1-0002,L0;L1\nD-0003,L0\n")
    monkeypatch.setattr(T, "LONG_ROUTE_FILE", w7)
    _, results = _clean_round(tmp_path)
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out)]) == 0
    for table in ("tests.csv", "tests_missing_as_failures.csv"):
        got = _read_csv(out / table)
        route = [r for r in got if r.get("without") == T.LONG_ROUTE_FILE.name]
        walls = [r for r in got if r.get("without") == T.SOLID_FILE.name]
        assert [r["comparison"].split(" [without the ")[0] for r in route] == [name for name, _, _ in plan]
        assert [r["comparison"].split(" ", 1)[0] for r in walls] == ["M1", "F", "C", "I"]
        assert {(r["family"], r["verdict"], r["p_t"]) for r in route + walls} == {("descriptive", "descriptive", "")}
        assert route[0]["note"].endswith("2 of them among this comparison's trips: D-0003, T1-0002; goals lost with "
                                         "them 0") and route[0]["measure"] == "success"
        assert walls[0]["note"].endswith(": I13-0001, I13-0002, I24-0001; goals lost with them 3")
        assert all("goes through a solid" not in r["comparison"] for r in route)
    summary = (out / "summary.txt").read_text().splitlines()
    at_walls = summary.index(next(x for x in summary if x.startswith("== descriptive: the main family without the 12")))
    at_route = summary.index(next(x for x in summary if x.startswith("== descriptive: M1 and the path-efficiency")))
    assert at_route == at_walls + 1 + 4 + 1 and summary[at_route + 1].startswith("  M1 success: all trips ")
    assert "2 of them in this round's trips" in summary[at_route]
    assert json.loads((out / "plan.json").read_text())["sha256"]["trips_long_text_route.csv"].startswith("69c9aa63")


def test_the_goals_follow_the_label_ids_and_are_named_by_their_first_trip(tmp_path):
    src = tmp_path / "trip_goals.csv"
    src.write_text("trip,label_id\nT1-0009,a1\nT1-0007,a1\nD-0007,a1\nT1-0010,b2\n")
    out = tmp_path / "goals.csv"
    assert G.main(["labels", str(src), "--out", str(out)]) == 0
    assert {r["trip"]: r["goal"] for r in _read_csv(out)} == {"T1-0007": "T1-0007", "T1-0009": "T1-0007",
                                                               "D-0007": "D-0007", "T1-0010": "T1-0010"}
    src.write_text("trip,label_id\nT1-0009,a1\nT1-0009,b2\n")
    with pytest.raises(SystemExit, match="two lines"):
        G.main(["labels", str(src), "--out", str(out)])


def test_the_blocked_way_arm_s_smallest_difference_follows_the_pairs_of_each_closure(tmp_path):
    """Closures as units: 4 closures of 18 pairs find less than 6 closures of 3; the sign flip's best p is 2/2^C."""
    table = tmp_path / "pairs.json"
    table.write_text(json.dumps({"pairs": [{"closure": c} for c in ["e1"] * 4 + ["e2"] * 4 + ["e3"] * 5 + ["e4"] * 5]}))
    four = W.closure_mde(W.closure_pairs(table), sds=(0.12,), taus=(0.05,))[0]
    six = W.closure_mde(W.closure_pairs(None), sds=(0.12,), taus=(0.05,))[0]
    assert (four["closures"], four["pairs"], six["closures"], six["pairs"]) == (4, 18, 6, 18)
    assert four["mde_closures_r1"] > six["mde_closures_r1"] and four["sign_flip_smallest_p"] == 2 / 16
    want = S.mde(math.sqrt(0.05 ** 2 + np.mean([0.12 ** 2 / (2 * m) for m in (4, 4, 5, 5)])), 4)
    assert four["mde_closures_r1"] == pytest.approx(want)


def _closure_folder(root, name, level, model, spl, *, success=True, walked=42.0, ref=40.0, setting="oracle-pose",
                    trajectory=(), repeat=0):
    run = root / name
    (run / "evaluation" / "trace").mkdir(parents=True)
    rec = {"ids": {"episode_id": f"area_mlN02-{level}-dev-0012", "setting": setting, "map_level": level, "repeat": repeat,
                   "run_id": name, "method_commit": CLEAN_COMMIT, "models": {"navigator": {"model": MODEL_IDS[model]}}},
           "outcome": {"success": success, "spl": spl, "path_length_m": walked, "ref_length_m": ref},
           "integrity": {"leak_scan": "clean"}}
    (run / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    (run / "report.json").write_text(json.dumps({"config": {"options": {}}}))
    (run / "evaluation" / "trace" / "episode_truth.json").write_text(json.dumps({"goal": {"label_id": SEALED}}))
    (run / "evaluation" / "trace" / "trajectory.jsonl").write_text(
        "".join(json.dumps({"t": 0.1 * i, "x": x, "y": y}) + "\n" for i, (x, y) in enumerate(trajectory)))
    _finalize(run)
    return run


BLOCKED_SPL = {("M0", "open"): 0.7, ("M0-", "open"): 0.6, ("M0", "blocked"): 0.3, ("M0-", "blocked"): 0.6}
WALK_IN = [(x / 10, 0.3) for x in range(-20, 61)] + [(x / 10, 0.3) for x in range(60, -21, -1)]   # 6 m in, back


SEALED = "label_text_of_a_sealed_goal"          # a truth label id: never in a table (the main tables' rule too)


RUN_SHIFT = {"M0": 0.05, "M0-": 0.03}         # two runs of a cell: SPL + shift, then - shift (their mean the cell's)


def _blocked_way_lines(root, pairs=None, *, void=(), runs=1, missing=None, spl=None):
    """The blocked-way arm's lines of the results file in W5's form: per pair ("<trip> <closure>") its four cells
    (``cr_plan.CLOSURE_ARMS``) x both models x ``runs`` run indexes (the cell id's r<k>, the repeat column), the
    position told always; with the way drawn in the blocked world the robot walks 6 m into the branch and back, with
    it left out it stays 5 m off. With two runs, the first's SPL is the cell's plus ``RUN_SHIFT``, the second's minus
    it. ``void``: (trip, arm, model) void in every run; ``missing``: {(trip, arm, model, run index): state};
    ``spl``: {(trip, arm, model, run index): its SPL instead}."""
    lines = []
    for trip, k in (pairs or {"n12-n89 e1": 1, "n13-n89 e1": 1, "n14-n89 e2": 2, "n15-n89 e3": 3,
                              "n16-n89 e4": 4}).items():
        for model in ("opus", "astra"):
            for arm, (mp, world) in P.CLOSURE_ARMS.items():
                for run_k in range(runs):
                    cell = {"cell": f"c:{trip}:{arm}:{model}" + (f":r{run_k}" if runs > 1 else ""), "group": "closures",
                            "arm": arm, "block": 90 + run_k, "trip": trip, "model": MODEL_IDS[model], "repeat": run_k,
                            "setting": P.CLOSURE_SETTING, "map": mp, "world": world,
                            "episode": f"area_mlN02-{'L0' if mp == 'M0' else f'L0s{k}'}-dev-0012"}
                    state = "void" if (trip, arm, model) in void else (missing or {}).get((trip, arm, model, run_k))
                    if state:
                        lines.append({**cell, "state": state})
                        continue
                    walk = WALK_IN if (mp, world) == ("M0", "blocked") else [(x / 10, 5.0) for x in range(0, 101)]
                    value = BLOCKED_SPL[(mp, world)] + (RUN_SHIFT[mp] * (1 - 2 * run_k) if runs > 1 else 0.0)
                    value = (spl or {}).get((trip, arm, model, run_k), value)
                    run = _closure_folder(root, f"{arm}_{trip.replace(' ', '_')}_{model}" + (f"_r{run_k}" if runs > 1
                                                                                             else ""),
                                          "L0" if mp == "M0" else f"L0s{k}", model, value, trajectory=walk,
                                          repeat=run_k)
                    lines.append({**cell, "state": "counts", "folder": str(run)})
    return lines


def _write_results(path, lines, extra=("map", "world", "episode")):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_HEADER + list(extra), extrasaction="ignore")
        w.writeheader()
        for ln in lines:
            w.writerow({"attempts": 1, "notes": "", "plan_sha256": "f00d", **ln})
    return path


def test_the_blocked_way_arm_s_table_comes_from_the_results_file(tmp_path):
    """The results file's blocked-way lines (W5's form: the trip "<trip> <closure>", the arm one of the four cells)
    give closures.csv, B1 and B2 in the secondary family over the measured pairs, the depth into the branch from W9's
    branch lines, and the claim in the caption of the arm's part of the summary. A void cell leaves its pair out
    (counted); the second table counts it as a run that did not arrive."""
    _, results = _clean_round(tmp_path, ask=False)
    lines = _read_csv(results) + _blocked_way_lines(tmp_path / "closure_runs",
                                                     void={("n13-n89 e1", "N02-silent-closed", "astra")})
    path = _write_results(tmp_path / "with_closures.csv", lines)
    branches = {f"n{n}-n89:{c}": {"branch_xy": [[0.05 * i, 0.0] for i in range(201)], "length_m": 10.0,
                                  "width_m": 1.0, "s_B": 20.0, "s_touch": 30.0, "s_v": 25.0, "s_v10": 22.0, "L0": 30.0,
                                  "Lc": 40.0, "predicted_extra_m": 20.0, "predicted_extra_m_sight": 10.0,
                                  "predicted_extra_m_sight10": 4.0}
                for n, c in ((12, "e1"), (13, "e1"), (14, "e2"), (15, "e3"), (16, "e4"))}
    (tmp_path / "branches.json").write_text(json.dumps(branches))
    out = tmp_path / "out"
    assert T.main(["--results", str(path), "--out", str(out), "--branches", str(tmp_path / "branches.json")]) == 0
    table = _read_csv(out / "closures.csv")
    assert len(table) == 5 * 2 * 4 - 1 and {r["map"] for r in table} == {"M0", "M0-"}
    # the goal is named by its first trip, never by the truth's label id (Gemini, 18 Dec: a sealed area's label)
    assert {r["goal"] for r in table} == {"n12-n89"} and SEALED not in (out / "closures.csv").read_text()
    assert SEALED not in (out / "closures_missing_as_failures.csv").read_text()
    assert {r["pair"] for r in table} == set(branches) and {r["start"] for r in table} == {
        p.split(":")[0] for p in branches}
    tests = {(r["comparison"], r["models"]): r for r in _read_csv(out / "tests.csv")}
    b1 = tests[(P.CLOSURE_SECONDARY[0], "opus+astra")]
    assert (b1["family"], b1["units"], b1["n"], b1["family_size"]) == ("secondary", "pairs", "4", "9")
    assert float(b1["estimate"]) == pytest.approx(0.1) \
        and b1["note"].startswith("1 pair(s) not fully measured, left out")
    second = {(r["comparison"], r["models"]): r for r in _read_csv(out / "tests_missing_as_failures.csv")}
    assert second[(P.CLOSURE_SECONDARY[1], "opus+astra")]["n"] == "5"           # the void cell: SPL 0, not arrived
    blocked = {(r["map"], r["entered"], r["depth_m"]) for r in table if r["world"] == "blocked"}
    assert blocked == {("M0", "True", "6"), ("M0-", "False", "0")}
    b5 = tests[("B5 measured depth into the blocked branch: M0 in the blocked world", "opus+astra")]
    assert b5["n"] == "8" and float(b5["entered_share"]) == 1.0 and float(b5["estimate"]) == pytest.approx(6.0)
    # (the 4 measured pairs x 2 models: n13's void cell leaves its pair out of both models together; Opus has it)
    assert b5["note"] == "touch 10.0 m; first sight 5.0 m; clear view within 10 m 2.0 m"
    assert ("B5 measured depth into the blocked branch: M0 in the blocked world", "astra") in tests   # each model too
    summary = (out / "summary.txt").read_text()
    assert "--branches" in summary.splitlines()[0]
    assert tests[(f"{P.CLOSURE_SECONDARY[1]} [detour e1]", "opus")]["shared_to_slab"] == \
        "no shares from the junction to the slab given"
    # W9's v5.1 form: the pairs under "pairs", and per detour what two of its pairs share from the junction to the
    # slab ("per_unit"); without --route-note the command reads the stretch from it
    (tmp_path / "v5_1.json").write_text(json.dumps({"pairs": branches, "per_unit": {"e1": {
        "pairs": ["n12-n89:e1", "n13-n89:e1"], "shared_J_to_slab": [{
            "pairs": ["n12-n89:e1", "n13-n89:e1"], "together_m": [3.1, 3.05], "own_m": [9.0, 8.5],
            "together_before_J_m": [0.0, 0.0]}]}}}))
    assert T.main(["--results", str(path), "--out", str(tmp_path / "v5_1"), "--branches",
                   str(tmp_path / "v5_1.json")]) == 0
    v5 = {(r["comparison"], r["models"]): r for r in _read_csv(tmp_path / "v5_1" / "tests.csv")}
    e1 = f"{P.CLOSURE_SECONDARY[1]} [detour e1]"
    assert float(v5[(e1, "opus")]["shared_to_slab_min_m"]) == pytest.approx(3.05)          # n13 measured by Opus
    assert v5[(e1, "opus+astra")]["shared_to_slab"] == "one measured pair: nothing to share"  # n13's Astra cell void
    # B1 and B2 stand in the second table's part of the summary too (Gemini, 18 Dec: they were left out)
    second_part = summary.split("== the same with every void or lost cell")[1]
    assert f"  {P.CLOSURE_SECONDARY[0]}: " in second_part and f"  {P.CLOSURE_SECONDARY[1]}: " in second_part
    assert f"== the blocked-way arm: these four detours to one goal in one building ({CL.SIGHT_WORDS}) (beside" \
        in summary
    assert f"  the claim is about these four detours to one goal in one building ({CL.SIGHT_WORDS}); the pair mean " \
           "is the mean of the detour means too (1 pair per detour); each closure its own detour (no unit ids " \
           "given); rule S, reading A: no point of the slab's face in view within 1 m past J (the predictions name " \
           "no reading: A, the stricter); every trip has one pair" in summary
    assert "  the chosen pairs: 5 pairs: d_c 10.0 / 10.0 / 10.0 m" in summary and "cannot be printed" in summary
    assert "[detour e1] [opus+astra]" in summary and f"{P.CLOSURE_SECONDARY[0]} [astra]" in summary
    plan = json.loads((out / "plan.json").read_text())
    assert plan["closure_range"]["slope_possible"] is False and plan["closure_range"]["pairs"] == 5
    # W9's JSON gives the gain per turn model ({touch, sight, sight10}) and one cost: read into the CSV's columns
    pred = T.branch_predictions({"n12-n89:e1": {**branches["n12-n89:e1"], "predicted_cost": 0.1,
                                                "predicted_gain": {"touch": 0.3, "sight": 0.2, "sight10": 0.25}}})[0]
    assert (pred["predicted_cost"], pred["predicted_gain"], pred["predicted_gain_sight"],
            pred["predicted_gain_sight10"], pred["Lc_m"]) == (0.1, 0.3, 0.2, 0.25, 40.0)


def test_each_blocked_way_cell_runs_twice_its_value_is_the_mean_of_its_counting_runs_and_s_is_printed(
        tmp_path, monkeypatch):
    """The coordinator (18 Dec): each cell of the arm runs twice (the plan's analysis.closure_runs_per_cell, 2). A
    cell's value is the mean of its counting runs (two, or one if the second was lost or cut); a pair's and a detour's
    value follow; the units stay the pairs. In the second table every void or lost run is a failure (0), also
    beside a counting run of its cell (the coordinator, 18 Dec). The summary prints how many cells have two runs and the run spread s of a pair and model's
    difference from them, beside the value the chances assumed. A run index beyond the plan's count, or a record of
    another run index than its line, is refused."""
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": CLEAN_COMMIT, "commit_named": CLEAN_COMMIT, "closure_runs": 2})
    _, results = _clean_round(tmp_path, ask=False)
    arm_lines = _blocked_way_lines(tmp_path / "closure_runs", runs=2, missing={
        ("n13-n89 e1", "N02-silent-closed", "astra", 1): "lost",          # the second run lost: the first stands
        ("n14-n89 e2", "N02-M0-open", "opus", 0): "void", ("n14-n89 e2", "N02-M0-open", "opus", 1): "void"})
    path = _write_results(tmp_path / "twice.csv", _read_csv(results) + arm_lines)
    out = tmp_path / "out"
    assert T.main(["--results", str(path), "--out", str(out)]) == 0
    assert len(_read_csv(out / "closures.csv")) == 5 * 2 * 4 * 2 - 3
    tests = {(r["comparison"], r["models"]): r for r in _read_csv(out / "tests.csv")}
    b1, b2 = (tests[(name, "opus+astra")] for name in P.CLOSURE_SECONDARY)
    assert (b1["units"], b1["n"], b2["n"]) == ("pairs", "4", "4")          # n14 lacks a cell of Opus: left out
    assert float(b1["estimate"]) == pytest.approx(0.1)                     # each cell the mean of its two runs
    assert float(b2["estimate"]) == pytest.approx((0.3 * 3 + (0.3 + 0.33) / 2) / 4)   # n13: Astra's first run alone
    second = {(r["comparison"], r["models"]): r for r in _read_csv(out / "tests_missing_as_failures.csv")}
    s1, s2 = (second[(name, "opus+astra")] for name in P.CLOSURE_SECONDARY)
    # n13: Astra's lost second run is a failure beside its first (0.63 and 0); n14 joins with its void cell as one
    assert float(s2["estimate"]) == pytest.approx((0.3 * 4 + (0.3 + (0.63 + 0.0) / 2 - 0.3) / 2) / 5)
    assert s1["n"] == "5" and float(s1["estimate"]) == pytest.approx((0.1 * 4 + (-0.6 + 0.1) / 2) / 5)
    runs = tests[(CL.RUNS_NAME, "opus+astra")]
    s = math.sqrt(0.1 ** 2 / 2 + 0.06 ** 2 / 2)
    assert float(runs["s_B1"]) == pytest.approx(s) and float(runs["s_B2"]) == pytest.approx(s)
    assert (runs["n"], runs["cells_two_runs"]) == ("32", "31") and T.CLOSURE_RUNS_NAME == CL.RUNS_NAME
    summary = (out / "summary.txt").read_text()
    assert (f"  runs per cell: 2 planned (analysis.{P.CLOSURE_RUNS_KEY}); of the 32 cells of the measured pairs, 31 "
            f"with 2 runs, 1 with 1 run (a cell's value is the mean of its counting runs); the run spread s of a pair "
            f"and model's difference at one run per cell, from the cells with two runs: B1 {s:.3f} (M0 8 cells, M0- "
            f"8), B2 {s:.3f} (M0 8 cells, M0- 7); the chances (README) assumed 0.12 (0.08 to 0.17), computed before "
            "s was known") in summary
    beyond = [dict(ln) for ln in arm_lines]
    beyond[0]["repeat"] = 2
    with pytest.raises(SystemExit, match="is run index '2'; the plan runs each cell of the arm 2 time"):
        T.read_results(_write_results(tmp_path / "beyond.csv", beyond))
    swapped = [dict(ln) for ln in arm_lines]
    first = next(ln for ln in swapped if ln["state"] == "counts" and ln["repeat"] == 0)
    first["repeat"] = 1                         # the line says run 2, its record is run 1
    with pytest.raises(SystemExit, match="whose record is"):
        T.read_results(_write_results(tmp_path / "swapped.csv", swapped))


def test_a_lost_second_run_is_a_failure_in_the_mirror_and_a_second_run_never_started_is_in_neither_table(
        tmp_path, monkeypatch):
    """The coordinator (18 Dec): the missing-as-failures table shows the worst the losses could have done, so there
    every lost run is a failure, also a lost second run beside a counting first one: a cell's value there is the
    mean of its runs started and ended, a lost one as 0. A second run the money or the date cut before it started
    is not a run and is in neither table. The first table stays the mean of the counting runs. So a cell with one
    counting run of 1.0 and one lost run is 1.0 in the first table and 0.5 in the mirror; a cell with one counting
    run of 1.0 and a second run never started (its pair's second block cut) is 1.0 in both."""
    monkeypatch.setattr(T, "clean_round_identity", lambda plan_file=None: {
        "plan_sha256": "f00d", "commit": CLEAN_COMMIT, "commit_named": CLEAN_COMMIT, "closure_runs": 2})
    _, results = _clean_round(tmp_path, ask=False)
    lost, cut = ("n12-n89 e1", "N02-silent-closed", "opus"), ("n15-n89 e3", "N02-silent-closed", "opus")
    missing = {(*lost, 1): "lost"}
    missing.update({("n15-n89 e3", arm, model, 1): "not_run" for arm in P.CLOSURE_ARMS for model in ("opus", "astra")})
    arm_lines = _blocked_way_lines(tmp_path / "closure_runs", runs=2, missing=missing,
                                   spl={(*lost, 0): 1.0, (*cut, 0): 1.0})
    out = tmp_path / "out"
    assert T.main(["--results", str(_write_results(tmp_path / "r.csv", _read_csv(results) + arm_lines)),
                   "--out", str(out)]) == 0

    def cell(name, pair):
        spl = [float(r["spl"]) for r in _read_csv(out / name)
               if (r["pair"], r["model"], r["map"], r["world"]) == (pair, "opus", "M0-", "blocked")]
        return len(spl), float(np.mean(spl))
    assert cell("closures.csv", "n12-n89:e1") == (1, 1.0)
    assert cell("closures_missing_as_failures.csv", "n12-n89:e1") == (2, 0.5)
    assert cell("closures.csv", "n15-n89:e3") == cell("closures_missing_as_failures.csv", "n15-n89:e3") == (1, 1.0)
    first = CL.pair_effects(CL.read_table(out / "closures.csv"))
    mirror = CL.pair_effects(CL.read_table(out / "closures_missing_as_failures.csv"))
    assert first[("n12-n89:e1", "opus")]["gain"] == pytest.approx(1.0 - 0.3)       # the M0 cell: 0.35 and 0.25
    assert mirror[("n12-n89:e1", "opus")]["gain"] == pytest.approx(0.5 - 0.3)
    assert first[("n15-n89:e3", "opus")]["gain"] == mirror[("n15-n89:e3", "opus")]["gain"] == pytest.approx(1 - 0.35)
    tests = {(r["comparison"], r["models"]): r for r in _read_csv(out / "tests.csv")}
    second = {(r["comparison"], r["models"]): r for r in _read_csv(out / "tests_missing_as_failures.csv")}
    assert tests[(CL.RUNS_NAME, "opus+astra")]["cells_two_runs"] == "31"     # 40 cells: n12's one, n15's eight
    assert second[(CL.RUNS_NAME, "opus+astra")]["cells_two_runs"] == "32"    # the lost run is a run here
    assert second[(CL.RUNS_NAME, "opus+astra")]["s_B2"] == "" and "in this table a cell's value is the mean of its " \
        "runs started and ended, a void or lost run as 0; a run cut before it started is none" in \
        second[(CL.RUNS_NAME, "opus+astra")]["note"]


def test_a_blocked_way_run_that_did_not_arrive_counts_with_spl_0_even_without_an_spl(tmp_path):
    lines = _blocked_way_lines(tmp_path / "r", {"n12-n89 e1": 1})
    folder = Path(lines[0]["folder"])
    rec = json.loads((folder / "evaluation" / "episode_record.json").read_text())
    rec["outcome"].update(success=False, spl=None)
    (folder / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    _finalize(folder)
    table = T.read_results(_write_results(tmp_path / "x.csv", lines))[2]["closure_lines"]
    assert [ln["spl"] for ln in table if ln["run"] == folder.name] == [0.0]


def test_the_blocked_way_part_of_the_summary_keeps_its_claim_with_one_model(tmp_path):
    """With one model in the arm, the caption still names the claim, and B1 and B2 of the secondary family (above,
    in their family) are not printed again beside it (Gemini, 18 Dec)."""
    path = tmp_path / "one.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "pair", "closure", "start", "goal", "map", "world", "model", "spl"])
        for k, c in enumerate(("e1", "e2", "e3", "e4")):
            for mp, world, spl in (("M0", "open", 0.7), ("M0-", "open", 0.6), ("M0", "blocked", 0.3),
                                   ("M0-", "blocked", 0.6)):
                w.writerow([f"r{k}{mp}{world}", f"t{k}:{c}", c, f"t{k}", "g1", mp, world, "opus", spl])
    lines = T.closure_summary(CL.tests_from(path))
    assert lines[0].startswith(f"== the blocked-way arm: these four detours to one goal in one building "
                               f"({CL.SIGHT_WORDS}) (beside")
    assert not any("(secondary)" in ln for ln in lines)
    assert sum(ln.startswith(f"  {P.CLOSURE_SECONDARY[0]} [opus]: ") for ln in lines) == 0


def test_the_blocked_way_arm_s_descriptive_lines_have_the_cell_as_unit_whatever_its_runs(tmp_path):
    """Gemini's SC3 (the coordinator, 18 Dec): with two runs per cell, no descriptive line may weigh a cell by its
    number of runs. B5 averages a cell's runs, then pools the cells: a cell of two runs that entered 10 m and a cell
    of one that did not (2 m) read entered 50 %, median 6 m (pooled as runs: 67 %, 10 m). B0 selects by arrival, so
    it takes run 1 of each cell alone: a cell whose run 1 did not arrive is left out even when its run 2 did; beside
    it, the touch line over every run says that its entry depends on the runs made and how many runs arrived."""
    cells = [{"pair": "ta0:e1", "model": "opus", "depth_m": 10.0, "entered": True, "short_of_slab_m": 0.0},
             {"pair": "ta0:e1", "model": "opus", "depth_m": 10.0, "entered": True, "short_of_slab_m": 0.0},
             {"pair": "tb0:e1", "model": "opus", "depth_m": 2.0, "entered": False, "short_of_slab_m": 8.0}]
    b5 = CL.depth_rows([{**r, "map": "M0", "world": "blocked"} for r in cells], ["opus"], {})[0]
    assert (b5["entered_share"], b5["estimate"], b5["short_of_slab_median_m"]) == (0.5, 6.0, 4.0)
    assert (b5["units"], b5["n"], b5["runs"], b5["entered_cells"]) == ("cells (pair x model)", 2, 3, 2)
    assert T._closure_line({**b5, "comparison": "B5 x"}).startswith(
        "  B5 x [opus]: 2 cells (pair x model; 3 runs, each cell's averaged), entered 50 %, median depth 6.0 m")

    lines = []
    for k, start in enumerate(("ta", "tb", "tc", "td")):
        pair = f"{start}0:e1"
        for mp, world, run in itertools.product(("M0", "M0-"), ("open", "blocked"), (0, 1)):
            late = (pair, mp, world, run) == ("tb0:e1", "M0", "blocked", 0)        # run 1 of this cell did not arrive
            walked = 40.0 + (10.0 + k if mp == "M0" and world == "blocked" else 2.0)
            lines.append({"run": f"{pair}-{mp}-{world}-r{run}", "pair": pair, "closure": "e1", "unit": "e1",
                          "start": pair.split(":")[0], "goal": "ta0", "map": mp, "world": world, "model": "opus",
                          "repeat": run, "spl": 0.0 if late else 0.8, "success": not late,
                          "path_length_m": "" if late else walked, "ref_length_m": 40.0})
    path = tmp_path / "c.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    pred = tmp_path / "pred.csv"
    pred.write_text("pair,predicted_extra_m\n" + "".join(f"t{s}0:e1,{8 + k}\n" for k, s in enumerate("abcd")))
    rows = _named(CL.tests_from(path, pred, models=["opus"]), "opus")
    first, every = rows[P.B0_NAME], rows[P.B0_NAME + CL.B0_EVERY_RUN]
    assert (first["matched"], every["matched"]) == ("3/4", "4/4")
    assert first["note"].startswith("conditional on arrival; run 1 of each cell alone; ")
    assert first["note"].endswith("; left out (did not arrive): tb0:e1 (opus; predicted 9.0 m)")
    assert (first["n"], every["n"]) == (3, 4) and first["observed_mean"] == pytest.approx(np.mean([8.0, 10.0, 11.0]))
    assert every["note"].startswith("conditional on arrival; every run: a cell enters when any of its runs arrived, "
                                    "so its entry depends on the runs made; runs arrived (pairs x models with both "
                                    "maps): with the way drawn 7 of 8, left out 8 of 8")
    assert P.B0_ONE_ARM_NAME + CL.B0_EVERY_RUN in rows
    assert not [n for n in rows if n.startswith(P.B0_NAME + CL.B0_EVERY_RUN + " [")]       # the touch model alone
    once = _named(CL.tests_from(_write_csv_rows(tmp_path / "once.csv", [ln for ln in lines if ln["repeat"] == 0]),
                                pred, models=["opus"]), "opus")
    assert P.B0_NAME + CL.B0_EVERY_RUN not in once and not once[P.B0_NAME]["note"].startswith(
        "conditional on arrival; run 1")                                    # one run per cell: as before


def _write_csv_rows(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_a_branch_without_a_sight_before_the_slab_has_no_sight_depth(tmp_path):
    """W9's s_v or s_v10 null (no such sight before the slab): that model's depth is left empty, never a number
    made up, and B5's words say over how many pairs the others' median is (Gemini, 18 Dec: it crashed)."""
    branch = {"branch_xy": [[0.0, 0.0], [1.0, 0.0]], "length_m": 1.0, "s_B": 5.0, "s_v": None, "s_v10": 5.5,
              "L0": 20.0, "Lc": 30.0}
    pred = T.branch_predictions({"n12-n89:e1": branch, "n13-n89:e1": {**branch, "s_v": 7.0}})
    assert [(p["depth_sight_m"], p["depth_sight10_m"]) for p in pred] == [(None, 0.5), (2.0, 0.5)]
    rows = [{"pair": p, "map": "M0", "world": "blocked", "model": "opus", "depth_m": 1.0, "entered": True,
             "short_of_slab_m": 0.0} for p in ("n12-n89:e1", "n13-n89:e1")]
    b5 = CL.depth_rows(rows, ["opus"], {p["pair"]: {k: ("" if v is None else str(v)) for k, v in p.items()}
                                         for p in pred})[0]
    assert b5["note"] == "touch 1.0 m; first sight 2.0 m (1 of 2 pairs); clear view within 10 m 0.5 m"


def test_a_blocked_way_line_that_is_not_its_planned_run_is_refused(tmp_path):
    """Run with the position not told (U), with a map the arm does not have, named without its closure, of another
    episode, or of a second building: refused."""
    runs = tmp_path / "r"
    good = _blocked_way_lines(runs / "a", {"n12-n89 e1": 1})
    wrong = _blocked_way_lines(runs / "b", {"n12-n89 e1": 1})
    folder = Path(wrong[0]["folder"])
    rec = json.loads((folder / "evaluation" / "episode_record.json").read_text())
    rec["ids"]["setting"] = "U"
    (folder / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    _finalize(folder)
    for lines, why in (([wrong[0]] + good[1:], "'setting': 'U'"), ([{**good[0], "map": "M0-"}] + good[1:], "says map"),
                       ([{**good[0], "trip": "n12-n89"}] + good[1:], "not '<trip> <closure>'"),
                       ([{**good[0], "episode": "area_mlN02-L0-dev-0099"}] + good[1:], "'episode'")):
        with pytest.raises(SystemExit, match=why):
            T.read_results(_write_results(tmp_path / "x.csv", lines))
    # a run of another building: the pairs, closures and goals are named within one building, so refused
    other = _blocked_way_lines(runs / "c", {"n12-n89 e1": 1})
    folder = Path(other[0]["folder"])
    rec = json.loads((folder / "evaluation" / "episode_record.json").read_text())
    rec["ids"]["episode_id"] = rec["ids"]["episode_id"].replace("mlN02", "mlI24")
    (folder / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    _finalize(folder)
    with pytest.raises(SystemExit, match=r"from 2 buildings \(mlI24, mlN02\)"):
        T.read_results(_write_results(tmp_path / "y.csv", [{**other[0], "episode": rec["ids"]["episode_id"]}]
                                      + good[1:]))
    assert "area" not in T.read_results(_write_results(tmp_path / "z.csv", good))[2]["closure_lines"][0]


def test_the_round_must_be_over_and_a_counted_run_without_a_record_is_a_missing_run(tmp_path):
    """A running cell or one waiting for a rescore: refused (the round is not over). A counted cell whose run has
    no record (W5: notes no_record, the placement rejected) has no value: its trip is left out of the comparisons of
    its arm and counted, the state lines say so, and the second table counts it as a failure."""
    _, results = _clean_round(tmp_path, ask=False)
    lines = _read_csv(results)
    for state in T.UNFINISHED:
        with pytest.raises(SystemExit, match="the round is not finished: 1 cell"):
            T.read_results(_write_results(tmp_path / "x.csv", [{**lines[0], "state": state}] + lines[1:]))
    i = next(k for k, ln in enumerate(lines) if ln["trip"] == "T1-0001" and ln["arm"] == "U-L3"
             and ln["model"] == MODEL_IDS["opus"])
    empty = tmp_path / "no_record_run"
    empty.mkdir()
    lines[i] = {**lines[i], "folder": str(empty), "notes": "no_record;status_PLACEMENT_REJECTED"}
    out = tmp_path / "out"
    assert T.main(["--results", str(_write_results(tmp_path / "r.csv", lines)), "--out", str(out)]) == 0
    m1 = next(r for r in _read_csv(out / "tests.csv") if r["comparison"].startswith("M1"))
    assert m1["trips_left_out"] == "1" and m1["note"] == "left out (a run missing): T1-0001"
    summary = (out / "summary.txt").read_text()
    assert "counted without a record (left out as missing runs) 1" in summary
    failed = [r for r in _read_csv(out / "tests_missing_as_failures.csv") if r["comparison"].startswith("M1")]
    assert failed[0]["trips_left_out"] == "0"


# ----- the three subsets fixed before the round (docs/CLEAN_ROUND_TRIP_SET.md) --------------------------------------
def _judgment_doc(fail=()):
    """A judgment table of the six areas that holds: every trip sound, rule 1 ok on every level but the (trip, level)
    cells of ``fail``."""
    from mapnav_runner import trip_set as TS
    trips = {}
    for a, n in {"BUDAPEST1": 6, "I13": 6, "T1": 12, "D": 12, "I24": 12, "I36": 12}.items():
        for s in range(1, n + 1):
            trips[f"{a}-{s:04d}"] = {"goal": f"{a}-G{(s - 1) % (n // 2) + 1}", "free_walk": "arrived",
                                     "walk_commit": "c" * 40,
                                     "levels": {L: {"rule1": "ok", "rule3": "ok", "rule6": "n/a"} for L in TS.LEVELS}}
    for t, level in fail:
        trips[t]["levels"][level]["rule1"] = "fail"
    return {"schema": TS.JUDGMENT_SCHEMA, "head": "a" * 40, "walks_heads": ["c" * 40], "texts": "b" * 8,
            "store": "store_of_record", "rows": {f"ml{a}": "0" * 64 for a in TS.AREAS},
            "tables": {f"ml{a}": "2" * 64 for a in TS.AREAS}, "import_log": "1" * 64,
            "decision": "the lead of the repair", "trips": trips}


def _reader_run(root, trip, level, arrived, *, commit=CLEAN_COMMIT, method="ideal_reader", class_d=False,
                setting="oracle-pose", reader=None, name=None):
    """A free run of the reference reader: its method named, no model, its folder finalized."""
    name = _write_run(root, trip, setting, level, "opus", 0, arrived, declared=arrived, class_d=class_d, commit=commit,
                      name=name or f"ref_{trip}_{level}")
    path = root / name / "evaluation" / "episode_record.json"
    rec = json.loads(path.read_text())
    rec["ids"].update(method=method, models={})
    if reader:
        rec["identity"] = {"map_reader": reader}
    path.write_text(json.dumps(rec))
    _finalize(root / name)
    return name


def test_each_comparison_is_described_on_the_three_subsets_with_the_same_trips_on_both_sides():
    """docs/CLEAN_ROUND_TRIP_SET.md, "What the analysis does with a row property": beside the first lines stand three
    subsets fixed before any paid run. Every main and secondary comparison is described on each (both models
    together, over goals; no p, no verdict words), beside the same with all trips. A trip is in a line only when the
    cell of every arm of the comparison is in the subset, so both sides are the same trips; a cell without a map
    level is in both subsets of cells; the strict subset is by trip."""
    rows = _within_rows()
    rows += [{**r, "arm": P.arm(P.U, "none")} for r in rows if r["arm"] == P.arm(P.U, "L4")]
    trips = sorted(WITHIN_GOALS)
    every = {(t, lv) for t in trips for lv in P.LEVELS}
    reader = {"name": T.READER, "by": "cells", "inside": every - {("ZA-0002", "L3"), ("ZA-0003", "L4")},
              "known": every - {("ZA-0003", "L4")}, "missing": None, "source": "made up"}
    mark = {"name": T.MARK, "by": "cells", "inside": every - {("ZB-0004", "L0")}, "known": every, "missing": None,
            "source": "made up"}
    strict = {"name": T.STRICT, "by": "trips", "inside": {"ZA-0001", "ZA-0002"}, "known": set(trips), "missing": None,
              "source": "made up"}
    plan = T.subset_comparisons()
    assert [n for n, _ in plan] == list(P.main_tests()) + list(P.secondary_tests()) and len(plan) == 11
    lines = T.on_subsets(rows, WITHIN_GOALS, [reader, mark, strict])
    assert [r["comparison"] for r in lines] == [f"{n} [on the subset: {s['name']}]" for s in (reader, mark, strict)
                                                for n, _ in plan]
    weights = {n.split(" ", 1)[0]: w for n, w in plan}
    by = {(r["subset"], r["comparison"].split(" ", 1)[0]): r for r in lines}
    for r in lines:
        assert (r["family"], r["measure"], r["models"], r["units"]) == ("descriptive", "success", "opus+astra", "goals")
        assert r.get("p_t") is None and T.verdict(r) == "descriptive"

    def on(kept, short):
        return T.contrast([x for x in rows if x["trip"] in kept], weights[short], WITHIN_GOALS,
                          ["opus", "astra"])["over_goals"]["t"]
    whole = on(set(trips), "M1")
    # M1 reads U on L0, L1, L3 and L4. The reader does not arrive on ZA-0002's L3 and has no run on ZA-0003's L4
    r, t = by[(T.READER, "M1")], on({"ZA-0001", "ZB-0004"}, "M1")
    assert (r["estimate"], r["lo"], r["hi"], r["n"], r["trips"]) == pytest.approx((t["mean"], t["lo"], t["hi"], 2, 2))
    assert (r["with_estimate"], r["with_lo"], r["with_hi"], r["with_n"], r["with_trips"]) == pytest.approx(
        (whole["mean"], whole["lo"], whole["hi"], 3, 4))
    assert r["estimate"] != pytest.approx(whole["mean"])                 # the made-up subset moves the estimate
    assert (r["trips_out"], r["trips_out_no_source"]) == (2, 1)
    assert r["note"].endswith("; 2 of this comparison's 4 trips are out: ZA-0002, ZA-0003; of them for want of a source "
                              "1; goals lost with them 1")
    # the mark fails on ZB-0004's L0 alone: M1 loses the trip, F (L3 and L4 alone) keeps every trip
    r, t = by[(T.MARK, "M1")], on({"ZA-0001", "ZA-0002", "ZA-0003"}, "M1")
    assert (r["estimate"], r["n"], r["trips"], r["trips_out"], r["trips_out_no_source"]) == pytest.approx(
        (t["mean"], 2, 3, 1, 0))
    r, t = by[(T.MARK, "F")], on(set(trips), "F")
    assert (r["estimate"], r["n"], r["trips"], r["trips_out"]) == pytest.approx((t["mean"], 3, 4, 0))
    assert r["estimate"] == pytest.approx(r["with_estimate"])
    # a cell without a map level is in both subsets of cells: "L0 - no map" loses a trip for its L0 cell alone
    assert (by[(T.READER, "S2")]["trips"], by[(T.READER, "S2")]["trips_out"]) == (4, 0)
    assert by[(T.READER, "S2")]["note"].endswith("; all 4 trips of this comparison are in it")
    assert (by[(T.MARK, "S2")]["trips"], by[(T.MARK, "S2")]["trips_out"]) == (3, 1)
    assert by[(T.MARK, "S2")]["note"].endswith("1 of this comparison's 4 trips is out: ZB-0004; of them for want of a "
                                               "source 0; goals lost with them 1")
    # the strict subset is by trip, whatever levels a comparison reads: two trips of one goal stay
    for short in ("M1", "F", "C", "S2", "S6"):
        r, t = by[(T.STRICT, short)], on({"ZA-0001", "ZA-0002"}, short)
        assert (r["estimate"], r["n"], r["trips"], r["trips_out"]) == pytest.approx((t["mean"], 1, 2, 2))
        assert r["lo"] is None and r["note"].endswith("ZA-0003, ZB-0004; of them for want of a source 0; goals lost "
                                                      "with them 2")
    # a comparison with an arm that was not run says so on every subset; a subset without its source is not computed
    assert {by[(s, "I")]["note"] for s in (T.READER, T.MARK, T.STRICT)} == {
        f"not run: no runs of {P.arm(P.TOLD, 'L0')}, {P.arm(P.TOLD, 'L1')}"}
    empty = T.on_subsets(rows, WITHIN_GOALS, T.subsets_of())
    assert len(empty) == 33 and {r["note"] for r in empty if r["subset"] == T.READER} == {
        "not computed: no free runs of the reference reader given (--reference-runs)"}
    assert {r["note"] for r in empty if r["subset"] != T.READER} == {
        "not computed: no judgment table (--judgment; the checkout's pinned one is data/clean_round/judgment.json)"}
    assert all(r.get("estimate") is None for r in empty)


def test_two_subsets_are_read_off_the_judgment_by_the_trip_set_s_own_functions():
    """"The mark is sound" (rule 1 ok on that trip and level) and "the strict subset" (rule 1 ok on all five levels)
    come from the judgment by ``mapnav_runner.trip_set``, the driver's own reader of it; "the reference reader
    arrives" from the reader's free runs. A judgment that does not hold is refused."""
    from mapnav_runner import trip_set as TS
    doc = _judgment_doc(fail={("T1-0002", "L3"), ("D-0002", "L4"), ("D-0002", "L2")})
    subs = T.subsets_of(doc, {("T1-0001", "L0"): True, ("T1-0001", "L3"): False})
    assert [(s["name"], s["by"], s["missing"]) for s in subs] == [(T.READER, "cells", None), (T.MARK, "cells", None),
                                                                  (T.STRICT, "trips", None)]
    assert subs[0]["inside"] == {("T1-0001", "L0")} and subs[0]["known"] == {("T1-0001", "L0"), ("T1-0001", "L3")}
    assert subs[1]["inside"] == TS.mark_sound_cells(doc) and len(subs[1]["inside"]) == 297
    assert subs[2]["inside"] == set(TS.strict_trips(doc)) and len(subs[2]["inside"]) == 58
    assert subs[1]["source"] == "rule 1 ok on 297 of the 300 cells of the 60 judged trips"
    assert subs[2]["source"] == "rule 1 ok on all five levels on 58 of the 60 judged trips"
    assert T._in_subset(subs[1], "T1-0002", "L4") and not T._in_subset(subs[1], "T1-0002", "L3")
    assert T._in_subset(subs[1], "T1-0002", "none") and not T._in_subset(subs[2], "T1-0002", "none")
    assert not T._in_subset(subs[1], "ZZ-0001", "L0") and not T._in_subset(subs[1], "ZZ-0001", "L0", "known")


def test_the_clean_round_s_tables_carry_the_three_subsets(tmp_path, monkeypatch):
    """The command reads the judgment (``--judgment``, else the checkout's pinned table) and the reference reader's
    free runs (``--reference-runs``), writes the comparisons on each subset into both test tables and the summary,
    the per-arm table on each subset (cells_subsets.csv) and the reference runs it read (reference_reader.csv), and
    records the subsets in plan.json. Without a source a subset is said to be not computed."""
    runs, results = _clean_round(tmp_path)
    started = [t for t in list(TRIPS)[:-1] if t != "I24-0002"]
    assert len(started) == 9
    table = tmp_path / "judgment.json"
    table.write_text(json.dumps(_judgment_doc(fail={("T1-0002", "L3"), ("D-0001", "L4")})))
    ref = tmp_path / "reader"
    for t in started:
        for lv in P.LEVELS:
            if (t, lv) == ("T1-0003", "L2"):
                continue                                               # no run of the reader on this cell
            _reader_run(ref, t, lv, (t, lv) != ("I13-0001", "L4"), class_d=(t, lv) == ("D-0003", "L3"))
    _reader_run(ref, "D-0002", "L0", False, class_d=True, name="ref_D-0002_L0_first")     # a class-D run beside a good one
    _reader_run(ref, "N02-0001", "L0", True)                           # outside the six areas: not read here
    out = tmp_path / "out"
    assert T.main(["--results", str(results), "--out", str(out), "--judgment", str(table), "--reference-runs",
                   str(ref)]) == 0
    for name in ("tests.csv", "tests_missing_as_failures.csv"):
        lines = [r for r in _read_csv(out / name) if r["subset"]]
        assert len(lines) == 33 and {(r["family"], r["verdict"], r["p_t"]) for r in lines} == {
            ("descriptive", "descriptive", "")}
    by = {(r["subset"], r["comparison"].split(" ", 1)[0]): r for r in _read_csv(out / "tests.csv") if r["subset"]}
    # the mark: M1 reads L0, L1, L3, L4 and loses both trips; "L3 - no map" loses T1-0002 alone, whose goal keeps a trip
    r = by[(T.MARK, "M1")]
    assert (r["n"], r["trips"], r["with_n"], r["with_trips"], r["trips_out"], r["trips_out_no_source"]) == (
        "6", "7", "7", "9", "2", "0")
    assert float(r["estimate"]) == 1.0 == float(r["with_estimate"])
    assert r["note"].endswith("; 2 of this comparison's 9 trips are out: D-0001, T1-0002; of them for want of a source "
                              "0; goals lost with them 1")
    r = by[(T.MARK, "S5")]
    assert (r["n"], r["trips"], r["trips_out"]) == ("7", "8", "1") and r["note"].endswith(
        "; 1 of this comparison's 9 trips is out: T1-0002; of them for want of a source 0; goals lost with them 0")
    assert {by[(T.STRICT, k)]["trips"] for k in ("M1", "F", "C", "I", "S1", "S2", "S6")} == {"7"}
    # the reader: it fails on I13-0001's L4, and D-0003's L3 has a class-D run alone; T1-0003's L2 has no run
    r = by[(T.READER, "M1")]
    assert (r["n"], r["trips"], r["trips_out"], r["trips_out_no_source"]) == ("6", "7", "2", "1")
    assert "are out: D-0003, I13-0001; of them for want of a source 1; goals lost with them 1" in r["note"]
    r = by[(T.READER, "S4")]
    assert (r["n"], r["trips"], r["trips_out"], r["trips_out_no_source"]) == ("6", "8", "1", "1")
    cells = {(r["subset"], r["arm"], r["model"], r["place"]): r for r in _read_csv(out / T.SUBSET_FILE)}
    assert cells[(T.MARK, "U/L3", "opus+astra", "all")]["trips"] == "8"
    assert cells[(T.MARK, "U/none", "opus+astra", "all")]["trips"] == "9"       # no level: nothing of a mark to fail
    assert cells[(T.STRICT, "U/none", "opus+astra", "all")]["trips"] == "7"
    assert cells[(T.READER, "oracle-pose/L4", "opus+astra", "all")]["trips"] == "8"
    assert cells[(T.READER, "oracle-pose/L4", "astra", "indoors")]["trips"] == "2"
    read = _read_csv(out / T.REFERENCE_FILE)
    assert len(read) == 45 and [r["run"] for r in read if r["class_d"] == "True"] == ["ref_D-0002_L0_first",
                                                                                      "ref_D-0003_L3"]
    assert [(r["trip"], r["level"]) for r in read if r["arrived"] == "False"] == [("I13-0001", "L4")]
    summary = (out / "summary.txt").read_text().splitlines()
    assert summary[0].endswith(f"--judgment {table}; --reference-runs {ref}")
    at = summary.index(next(x for x in summary if x.startswith("== descriptive: the main and secondary comparisons on "
                                                               "the three subsets fixed before the round")))
    assert "none is a second headline" in summary[at]
    assert summary[at + 1] == (f" -- {T.READER}: 43 cells with a free run of the reference reader, 42 of them arrived "
                               f"({ref}); a cell without such a run is not in the subset")
    assert summary[at + 2].startswith("  M1: on the subset +1.000 [+1.000, +1.000] (goals 6, trips 7, runs 56); all "
                                      "trips +1.000 [+1.000, +1.000] (goals 7, trips 9); 2 of this comparison's 9 "
                                      "trips are out: D-0003, I13-0001")
    sha = hashlib.sha256(table.read_bytes()).hexdigest()
    assert summary[at + 13] == (f" -- {T.MARK}: rule 1 ok on 298 of the 300 cells of the 60 judged trips ({table}, "
                                f"sha256 {sha[:12]})")
    assert summary[at + 25].startswith(f" -- {T.STRICT}: rule 1 ok on all five levels on 58 of the 60 judged trips")
    record = json.loads((out / "plan.json").read_text())
    assert [(x["name"], x["by"], x["in_subset"], x["with_a_source"], x["not_computed"]) for x in record["subsets"]] == [
        (T.READER, "cells", 42, 43, None), (T.MARK, "cells", 298, 300, None), (T.STRICT, "trips", 58, 60, None)]
    assert record["judgment_sha256"] == sha
    # the checkout's pinned judgment is read when --judgment names none; with no source a subset is not computed
    bare = tmp_path / "bare"
    assert T.main(["--results", str(results), "--out", str(bare)]) == 0
    text = (bare / "summary.txt").read_text().splitlines()
    assert text[0].endswith("--judgment: not given; --reference-runs: not given")
    assert f" -- {T.MARK}: not computed: no judgment table (--judgment; the checkout's pinned one is " \
           "data/clean_round/judgment.json)" in text
    assert f" -- {T.READER}: not computed: no free runs of the reference reader given (--reference-runs)" in text
    assert not (bare / T.SUBSET_FILE).exists() and not (bare / T.REFERENCE_FILE).exists()
    notes = {r["comparison"].split(" ", 1)[0]: r["note"] for r in _read_csv(bare / "tests.csv") if r["subset"]}
    assert notes.pop("S7") == f"not planned: the plan has no cells of {P.arm(P.K, 'L3')}, {P.arm(P.K, 'L4')}"
    assert {n.split(":")[0] for n in notes.values()} == {"not computed"} and len(notes) == 10
    monkeypatch.setattr(T, "JUDGMENT_FILE", table)
    pinned = tmp_path / "pinned"
    assert T.main(["--results", str(results), "--out", str(pinned)]) == 0
    assert any(x.startswith(f" -- {T.MARK}: rule 1 ok on 298 of the 300 cells") for x in
               (pinned / "summary.txt").read_text().splitlines())
    table.write_text(json.dumps({**_judgment_doc(), "schema": "another"}))
    with pytest.raises(SystemExit, match="refused: the judgment table .*: schema must be"):
        T.main(["--results", str(results), "--out", str(tmp_path / "refused")])


def test_only_the_reference_reader_s_own_runs_of_the_round_say_where_it_arrives(tmp_path):
    """The subset "the reference reader arrives" takes one counted free run of ``ideal_reader`` a trip and level:
    a run of another method, of another code commit, of another arm than "position told always" with the map shown,
    one that read its map by another reader than the round's runs, a folder that is not sealed and a second counted
    run of a cell are refused, each named."""
    identity = {"commit": CLEAN_COMMIT}
    ok = tmp_path / "ok"
    _reader_run(ok, "T1-0001", "L0", True, reader="drawn")
    _reader_run(ok, "T1-0001", "L3", False, reader="drawn")
    arrived, lines = T.reference_cells(ok, identity, {"drawn"})
    assert arrived == {("T1-0001", "L0"): True, ("T1-0001", "L3"): False}
    assert [(ln["trip"], ln["level"], ln["arrived"], ln["run"]) for ln in lines] == [
        ("T1-0001", "L0", True, "ref_T1-0001_L0"), ("T1-0001", "L3", False, "ref_T1-0001_L3")]
    assert T.reference_cells(ok, None)[0] == arrived                   # an old round names no commit and no reader
    for case, kwargs, why in (
            ("method", {"method": "mip_nav"}, "is a run of 'mip_nav', not of the reference reader"),
            ("commit", {"commit": ROUND1_COMMIT}, "its record was made by code 584e7b4a8a33"),
            ("arm", {"setting": "U"}, "is the arm U/L1, not oracle-pose/L0 to oracle-pose/L4"),
            ("reader", {"reader": "model"}, "read its map by 'model', the round's runs by drawn")):
        folder = tmp_path / case
        _reader_run(folder, "T1-0002", "L1", True, **{"reader": "drawn", **kwargs})
        with pytest.raises(SystemExit, match="refused: .*" + why):
            T.reference_cells(folder, identity, {"drawn"})
    twice = tmp_path / "twice"
    _reader_run(twice, "T1-0002", "L1", True)
    _reader_run(twice, "T1-0002", "L1", False, name="ref_again")
    with pytest.raises(SystemExit, match="the reference reader has 2 runs of T1-0002 on L1"):
        T.reference_cells(twice, identity)
    open_run = tmp_path / "open"
    name = _reader_run(open_run, "T1-0002", "L1", True)
    (open_run / name / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="the reference reader's run ref_T1-0002_L1: no readable manifest.json"):
        T.reference_cells(open_run, identity)
    blank = tmp_path / "blank"
    _reader_run(blank, "T1-0002", "blank", True)
    with pytest.raises(SystemExit, match="is the arm oracle-pose/blank, not oracle-pose/L0 to oracle-pose/L4"):
        T.reference_cells(blank, identity)


# ----- the reference reader beside the blocked-way arm's frozen predictions (plan.md 6.D 4c) ----------------------
OPEN_WORLD = "0a" * 32
REF_PAIRS = {"n12-n89:e1": ("0012", 1), "n13-n89:e1": ("0013", 1), "n14-n89:e2": ("0014", 2),
             "n15-n89:e3": ("0015", 3), "n16-n89:e4": ("0016", 4)}           # pair: (slot, its closure's number)


def _blocked_world(k):
    return f"{k}c" * 32


def _closure_trips():
    """The made-up plan's blocked-way pairs, as ``cr_tables.plan_closure_trips`` gives the real plan's."""
    return {("N02", slot): {"pair": pair, "trip": pair.split(":")[0], "closure": pair.split(":")[1],
                            "silent": f"L0s{k}", "open": OPEN_WORLD, "blocked": _blocked_world(k)}
            for pair, (slot, k) in REF_PAIRS.items()}


def _reader_closure_run(root, pair, mp, world, *, arrived=True, walked=44.0, ref=40.0, name=None, level=None,
                        world_id="", reader=None, setting="oracle-pose", method="ideal_reader", commit=CLEAN_COMMIT,
                        class_d=False, slot=None, spl="from the lengths"):
    """A free run of the reference reader on one cell of a blocked-way pair: its episode the pair's slot, its level
    L0 (the way drawn) or its pair's silent level, its world named in its record, no model."""
    pair_slot, k = REF_PAIRS[pair]
    level = level or ("L0" if mp == "M0" else f"L0s{k}")
    world_id = (OPEN_WORLD if world == "open" else _blocked_world(k)) if world_id == "" else world_id
    name = name or f"ref_{pair.replace(':', '_')}_{'drawn' if mp == 'M0' else 'left_out'}_{world}"
    run = root / name
    (run / "evaluation" / "trace").mkdir(parents=True)
    if spl == "from the lengths":
        spl = ref / walked if arrived else 0.0
    identity = {key: v for key, v in (("world_sha256", world_id), ("map_reader", reader)) if v is not None}
    rec = {"ids": {"episode_id": f"area_mlN02-{level}-dev-{slot or pair_slot}", "setting": setting,
                   "map_level": level, "repeat": 0, "run_id": name, "method": method, "method_commit": commit,
                   "models": {}},
           "outcome": {"success": arrived, "spl": spl, "path_length_m": walked, "ref_length_m": ref,
                       "end_reason": "arrived" if arrived else "no_way_in_reading"},
           "failure_class": "D" if class_d else None, "integrity": {"leak_scan": "clean"}, "identity": identity}
    (run / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    (run / "report.json").write_text(json.dumps({"config": {"options": {}}}))
    (run / "evaluation" / "trace" / "episode_truth.json").write_text(json.dumps({"goal": {"label_id": SEALED}}))
    _finalize(run)
    return name


def _reader_walks(root):
    """The reference reader's walks of the made-up pairs. n12: every cell, 1.1 of each shortest walk. n13: with the
    way left out it walks 60 m in both worlds (1.5 of Lc: the silent map's route is not the blocked world's shortest
    walk). n14: exact, and it does not arrive in the blocked world. n15: the way drawn alone. n16: no run."""
    for pair, cells in {"n12-n89:e1": {("M0", "open"): 33.0, ("M0-", "open"): 44.0, ("M0-", "blocked"): 44.0},
                        "n13-n89:e1": {("M0", "open"): 33.0, ("M0-", "open"): 60.0, ("M0-", "blocked"): 60.0},
                        "n14-n89:e2": {("M0", "open"): 30.0, ("M0-", "open"): 40.0, ("M0-", "blocked"): None},
                        "n15-n89:e3": {("M0", "open"): 30.0}}.items():
        for (mp, world), walked in cells.items():
            _reader_closure_run(root, pair, mp, world, arrived=walked is not None, walked=walked or 71.0,
                                ref=30.0 if world == "open" else 40.0, spl="from the lengths" if walked else None)


def test_the_reference_reader_s_walks_stand_beside_b4_in_a_table_of_their_own(tmp_path, monkeypatch):
    """plan.md 6.D 4c (the lead, 18 Dec, before any run): W9's frozen predictions take the walk with the way left out
    to be the blocked world's shortest walk in both worlds. The reference reader's free runs of the arm's pairs
    (``--reference-runs``; three cells a pair) are written to a table of their own (closures_reference.csv) and
    give two kinds of line beside B4: what it walked as a share of the lengths the predictions take, pair by pair,
    and the observed cost minus its own cost. No other line and no other table changes: the reader is no model of
    the arm."""
    monkeypatch.setattr(T, "plan_closure_trips", lambda plan_file=None, root=None: _closure_trips())
    _, results = _clean_round(tmp_path, ask=False)
    path = _write_results(tmp_path / "with_closures.csv",
                          _read_csv(results) + _blocked_way_lines(tmp_path / "closure_runs"))
    branches = {pair: {"branch_xy": [[0.05 * i, 0.0] for i in range(201)], "length_m": 10.0, "width_m": 1.0,
                       "s_B": 20.0, "s_touch": 30.0, "s_v": 25.0, "s_v10": 22.0, "L0": 30.0, "Lc": 40.0,
                       "predicted_extra_m": 20.0, "predicted_extra_m_sight": 10.0, "predicted_extra_m_sight10": 4.0,
                       "predicted_cost": 0.25} for pair in REF_PAIRS}
    (tmp_path / "branches.json").write_text(json.dumps(branches))
    without, given = tmp_path / "reader_without", tmp_path / "reader_given"
    for folder in (without, given):
        _reader_run(folder, "T1-0001", "L0", True)                     # a run of the six areas: the subsets' source
        _reader_run(folder, "N02-0001", "L0", True)                    # the building, but no pair: not read
        _reader_closure_run(folder, "n16-n89:e4", "M0", "open", level="L3", name="ref_other_map")   # not the arm's map
    _reader_walks(given)
    outs = {}
    for name, folder in (("without", without), ("given", given)):
        outs[name] = tmp_path / f"out_{name}"
        assert T.main(["--results", str(path), "--out", str(outs[name]), "--branches", str(tmp_path / "branches.json"),
                       "--reference-runs", str(folder)]) == 0
    assert not (outs["without"] / T.CLOSURE_REFERENCE_FILE).exists()
    table = _read_csv(outs["given"] / T.CLOSURE_REFERENCE_FILE)
    assert [(r["pair"], r["map"], r["world"]) for r in table] == [
        ("n12-n89:e1", "M0", "open"), ("n12-n89:e1", "M0-", "blocked"), ("n12-n89:e1", "M0-", "open"),
        ("n13-n89:e1", "M0", "open"), ("n13-n89:e1", "M0-", "blocked"), ("n13-n89:e1", "M0-", "open"),
        ("n14-n89:e2", "M0", "open"), ("n14-n89:e2", "M0-", "blocked"), ("n14-n89:e2", "M0-", "open"),
        ("n15-n89:e3", "M0", "open")]
    assert {r["model"] for r in table} == {CL.REFERENCE} and {r["goal"] for r in table} == {"n12-n89"}
    assert SEALED not in (outs["given"] / T.CLOSURE_REFERENCE_FILE).read_text()
    lost = next(r for r in table if (r["pair"], r["world"]) == ("n14-n89:e2", "blocked"))
    assert (lost["success"], float(lost["spl"])) == ("False", 0.0)      # did not arrive: SPL 0, as in the arm's table
    # the arm's own tables are the same bytes with and without the reader's walks
    for name in ("closures.csv", "closures_missing_as_failures.csv", "closure_predictions.csv", "runs.csv",
                 "cells.csv"):
        if (outs["without"] / name).exists() or (outs["given"] / name).exists():
            assert (outs["without"] / name).read_bytes() == (outs["given"] / name).read_bytes(), name
    mine = (CL.REFERENCE_WALKS, CL.REFERENCE_COST)
    for name in ("tests.csv", "tests_missing_as_failures.csv"):
        assert (outs["without"] / name).exists() == (outs["given"] / name).exists()
        if not (outs["given"] / name).exists():
            continue
        old = _read_csv(outs["without"] / name)
        new = [{k: v for k, v in r.items() if k in old[0]} for r in _read_csv(outs["given"] / name)
               if r["comparison"] not in mine]
        assert new == old, name                                         # every other line: unchanged, in its order
    tests = {(r["comparison"], r["models"]): r for r in _read_csv(outs["given"] / "tests.csv")}
    walks = tests[(CL.REFERENCE_WALKS, "opus+astra")]
    assert (walks["family"], walks["units"], walks["n"], walks["pairs"], walks["verdict"]) == (
        "descriptive", "pairs", "2", "4", "descriptive")
    assert float(walks["estimate"]) == pytest.approx((44 / 40 + 60 / 40) / 2)              # way left out, blocked
    assert float(walks["left_out_open_share"]) == pytest.approx((44 / 40 + 60 / 40 + 40 / 40) / 3)
    assert float(walks["drawn_open_share"]) == pytest.approx((33 / 30 + 33 / 30 + 1 + 1) / 4)
    assert walks["note"].startswith("the predictions take 1 of Lc with the way left out, in both worlds; n12-n89:e1: "
                                    "way left out, blocked world: 1.10 of Lc (walked 44.0 m, Lc 40.0 m), ")
    assert "n13-n89:e1: way left out, blocked world: 1.50 of Lc (walked 60.0 m, Lc 40.0 m)" in walks["note"]
    assert ("n14-n89:e2: way left out, blocked world: did not arrive, way left out, open world: 1.00 of Lc"
            in walks["note"])
    assert walks["note"].endswith("n15-n89:e3: way left out, blocked world: not walked, way left out, open world: "
                                  "not walked, way drawn, open world: 1.00 of L0 (walked 30.0 m, L0 30.0 m)")
    assert "n16-n89" not in walks["note"] and (CL.REFERENCE_WALKS, "opus") not in tests   # once, not per model
    # the observed cost (0.7 - 0.6 in every pair) minus the reader's own: over the three pairs it walked both ways
    own = [30 / 33 - 30 / 44, 30 / 33 - 30 / 60, 30 / 30 - 30 / 40]
    for scope in ("opus+astra", "opus", "astra"):
        cost = tests[(CL.REFERENCE_COST, scope)]
        assert (cost["family"], cost["units"], cost["n"], cost["pairs"], cost["p_t"]) == (
            "descriptive", "pairs", "3", "3", "")
        assert float(cost["estimate"]) == pytest.approx(float(np.mean([0.1 - c for c in own])), abs=1e-5)
        assert cost["note"].startswith("the measured pairs the reference reader walked with the way drawn and with "
                                       "it left out in the open world (3 of 5)")
    predicted = tests[("B4 observed - predicted cost", "opus+astra")]
    assert float(predicted["estimate"]) == pytest.approx(0.1 - 0.25) and predicted["n"] == "5"
    summary = (outs["given"] / "summary.txt").read_text()
    assert (f"  {CL.REFERENCE_WALKS}: with the way left out it walked 1.30 of Lc in the blocked world (pairs 2 of 4) "
            "and 1.20 of Lc in the open world; with the way drawn, 1.05 of L0 in the open world; ") in summary
    assert f"  {CL.REFERENCE_COST} [opus+astra]: " in summary
    assert CL.REFERENCE_WALKS not in (outs["without"] / "summary.txt").read_text()


def test_a_reference_run_of_a_blocked_way_pair_is_read_only_as_the_cell_it_is(tmp_path):
    """The reader's runs of the arm are not the driver's: what ties one to its cell is its own record. Its pair is
    its slot's, its map its level, its world the one its record names. Refused, each named: a level that leaves out
    another way than its pair's, a world that is neither of its pair's two (none named included), another setting,
    another map reader than the round's runs, another code commit, a folder that is not sealed, a second run of a
    cell, and a run of another method. A class-D run gives no line; a run on a slot or a map that is no cell of the
    arm is not read."""
    identity, trips = {"commit": CLEAN_COMMIT}, _closure_trips()
    ok = tmp_path / "ok"
    _reader_closure_run(ok, "n14-n89:e2", "M0-", "blocked", walked=50.0, reader="drawn")
    _reader_closure_run(ok, "n14-n89:e2", "M0", "open", walked=30.0, ref=30.0, reader="drawn")
    _reader_closure_run(ok, "n14-n89:e2", "M0-", "open", arrived=False, spl=None, reader="drawn")
    _reader_closure_run(ok, "n14-n89:e2", "M0", "blocked", class_d=True, reader="drawn", name="ref_class_d")
    _reader_closure_run(ok, "n14-n89:e2", "M0", "open", level="L2", reader="drawn", name="ref_other_map")
    _reader_closure_run(ok, "n14-n89:e2", "M0", "open", slot="0099", reader="drawn", name="ref_other_slot")
    lines = T.reference_closure_lines(ok, trips, identity, {"drawn"}, {"n14-n89:e2": {"unit": "d7"}})
    assert [(ln["pair"], ln["map"], ln["world"], ln["spl"], ln["success"], ln["unit"]) for ln in lines] == [
        ("n14-n89:e2", "M0", "open", 1.0, True, "d7"), ("n14-n89:e2", "M0-", "blocked", 0.8, True, "d7"),
        ("n14-n89:e2", "M0-", "open", 0.0, False, "d7")]
    assert {(ln["model"], ln["closure"], ln["start"], ln["goal"]) for ln in lines} == {
        (CL.REFERENCE, "e2", "n14-n89", "n14-n89")}
    assert T.reference_closure_lines(ok, {}, identity, {"drawn"}) == []           # a plan without the arm
    for case, kwargs, why in (
            ("another_way", {"level": "L0s9"}, "is on level L0s9, which leaves out another way than the one of its "
                                               r"pair n14-n89:e2 \(L0s2\)"),
            ("world", {"world_id": _blocked_world(3)}, "was made in the world 3c3c3c3c3c3c, which is neither the open "
                                                       "world of pair n14-n89:e2 nor the one its closure blocks"),
            ("no_world", {"world_id": None}, "was made in the world not named, which is neither"),
            ("setting", {"setting": "U"}, "is setting 'U'; the blocked-way arm runs oracle-pose"),
            ("reader", {"reader": "model"}, "read its map by 'model', the round's runs by drawn"),
            ("commit", {"commit": ROUND1_COMMIT}, "its record was made by code 584e7b4a8a33"),
            ("method", {"method": "mip_nav"}, "is a run of 'mip_nav', not of the reference reader")):
        folder = tmp_path / case
        _reader_closure_run(folder, "n14-n89:e2", "M0-", "blocked", **{"reader": "drawn", **kwargs})
        with pytest.raises(SystemExit, match="refused: .*" + why):
            T.reference_closure_lines(folder, trips, identity, {"drawn"})
    # the way drawn in the blocked world is a cell too (the fourth, which the plan does not run): read as it is
    fourth = tmp_path / "fourth"
    _reader_closure_run(fourth, "n14-n89:e2", "M0", "blocked", arrived=False)
    assert [(ln["map"], ln["world"]) for ln in T.reference_closure_lines(fourth, trips, identity)] == [
        ("M0", "blocked")]
    twice = tmp_path / "twice"
    _reader_closure_run(twice, "n14-n89:e2", "M0-", "open")
    _reader_closure_run(twice, "n14-n89:e2", "M0-", "open", name="ref_again")
    with pytest.raises(SystemExit, match="has two runs of n14-n89:e2 with M0- in the open world"):
        T.reference_closure_lines(twice, trips, identity)
    unsealed = tmp_path / "unsealed"
    name = _reader_closure_run(unsealed, "n14-n89:e2", "M0-", "open")
    (unsealed / name / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="the reference reader's run .*: no readable manifest.json"):
        T.reference_closure_lines(unsealed, trips, identity)


def test_the_reader_s_table_and_the_arm_s_table_are_never_read_as_each_other(tmp_path):
    """``cr_closures``: the reader's table holds its own walks alone, one a cell; the arm's table holds none of the
    reader's. Its cost needs both walks in the open world; its line of walks says of each cell what it is."""
    arm = _closure_table(tmp_path / "arm.csv")
    rows = _read_csv(arm)
    ref = [{**rows[0], "model": CL.REFERENCE, "pair": "p1:c1", "map": mp, "world": world, "spl": spl,
            "success": spl > 0, "path_length_m": walked, "ref_length_m": ref_m}
           for mp, world, spl, walked, ref_m in (("M0", "open", 1.0, 30.0, 30.0), ("M0-", "open", 0.6, 50.0, 30.0),
                                                 ("M0-", "blocked", 0.0, 71.0, 40.0))]
    table = _write_csv_rows(tmp_path / "ref.csv", ref)
    walks = CL.reference_walks(table)
    assert walks["p1:c1"][("M0-", "open")] == {"spl": 0.6, "arrived": True, "ref_m": 30.0, "walked_m": 50.0}
    assert walks["p1:c1"][("M0-", "blocked")]["walked_m"] is None      # did not arrive: no walked length
    assert CL.reference_cost(walks["p1:c1"]) == pytest.approx(0.4)
    assert CL.reference_cost({("M0", "open"): walks["p1:c1"][("M0", "open")]}) is None
    assert CL.reference_walks(None) == {}
    row = CL.reference_row(walks, {}, ["opus"])                         # no predictions: the runs' own L*
    assert (row["n"], row["pairs"], row["estimate"]) == (0, 1, None)
    assert row["left_out_open_share"] == pytest.approx(50 / 40) and row["drawn_open_share"] == pytest.approx(1.0)
    row = CL.reference_row(walks, {"p1:c1": {"Lc_m": "50.0", "L0_m": "25.0"}}, ["opus"])    # the predictions' lengths
    assert row["left_out_open_share"] == pytest.approx(1.0) and row["drawn_open_share"] == pytest.approx(1.2)
    mixed = _write_csv_rows(tmp_path / "mixed.csv", ref + [rows[0]])
    with pytest.raises(SystemExit, match="refused: the reference reader's table .* holds a line of"):
        CL.reference_walks(mixed)
    twice = _write_csv_rows(tmp_path / "twice.csv", ref + [ref[0]])
    with pytest.raises(SystemExit, match="holds two runs of p1:c1 with M0 in the open world"):
        CL.reference_walks(twice)
    in_arm = _write_csv_rows(tmp_path / "in_arm.csv", [ref[0]] + rows)
    with pytest.raises(SystemExit, match="refused: the arm's table .* holds lines of the reference reader"):
        CL.tests_from(in_arm)


@pytest.mark.needs_held_out_data
@pytest.mark.skipif(not (ROOT / "data/mapladder/closure_trips_mlN02.json").is_file(), reason="needs omitted mlN02 closure record (not part of this release)")
def test_the_analysis_reads_the_plan_s_blocked_way_trips_as_the_driver_does(tmp_path):
    """The reader's runs are tied to their pairs by the plan: the analysis reads the closure trip sets of the plan
    as the driver does (``scripts/clean_round.py``, ``trips_of``): the same pairs on the same slots, each with its
    silent level and its two worlds' identities; from the plan pinned beside the analysis too. A plan without such
    a set gives none; a record that is not the one the manifest pins is refused."""
    from mapnav_toolkit.testing.siblings import sibling
    driver = sibling(ROOT / "scripts" / "clean_round.py", "clean_round")
    live = ROOT / "scripts" / "clean_round_plan.json"
    plan = json.loads(live.read_text())
    theirs = {}
    for name, ts in plan["trip_sets"].items():
        if isinstance(ts, dict) and "closures" in ts:
            for t in driver.trips_of(plan, name, ROOT):
                theirs[(t["area"], t["slot"])] = {
                    "pair": f"{t['record_id']}:{t['closure']}", "trip": t["record_id"], "closure": t["closure"],
                    "silent": t["silent_level"], "open": t["worlds"]["open"], "blocked": t["worlds"]["closure"]}
    assert len(theirs) == 8 and REAL_CLOSURE_TRIPS(live) == theirs == REAL_CLOSURE_TRIPS()
    assert all(v["open"] != v["blocked"] and T.SILENT_LEVEL.match(v["silent"]) for v in theirs.values())
    bare = tmp_path / "plan.json"
    bare.write_text(json.dumps({"trip_sets": {"main": {"trips": ["T1-0001"]}}}))
    assert REAL_CLOSURE_TRIPS(bare) == {}
    root = tmp_path / "root"
    (root / "data" / "mapladder").mkdir(parents=True)
    (root / "record.json").write_text(json.dumps({"closures": [], "trips": []}))
    (root / "data" / "mapladder" / "area_mlN02.json").write_text(json.dumps(
        {"closures": {"file": "record.json", "sha256": "0" * 64}}))
    with pytest.raises(SystemExit, match="refused: trip set N02-closures: .* is not the record the manifest pins"):
        REAL_CLOSURE_TRIPS(live, root)
    with pytest.raises(SystemExit, match="this checkout holds no closure record of area N02"):
        REAL_CLOSURE_TRIPS(live, tmp_path / "empty")
    # a pair named by two sets of a plan is one pair; two different pairs on one slot are refused

    def made_up(name, trips):
        folder = tmp_path / name
        (folder / "data" / "mapladder").mkdir(parents=True)
        (folder / "record.json").write_text(json.dumps({
            "closures": [{"id": "c1", "silent": {"level": "L0s1"}}],
            "trips": [{"id": t, "slot": 5, "closure": "c1",
                       "worlds": {"W0": {"world_sha256": "open"}, "W_c": {"world_sha256": "shut"}}} for t in trips]}))
        (folder / "data" / "mapladder" / "area_mlN02.json").write_text(json.dumps(
            {"closures": {"file": "record.json", "sha256": T._sha256(folder / "record.json")}}))
        return folder
    two_sets = tmp_path / "two_sets.json"
    two_sets.write_text(json.dumps({"trip_sets": {"one": {"closures": "N02"}, "again": {"closures": "N02"}}}))
    assert REAL_CLOSURE_TRIPS(two_sets, made_up("same", ["a-b"])) == {("N02", "0005"): {
        "pair": "a-b:c1", "trip": "a-b", "closure": "c1", "silent": "L0s1", "open": "open", "blocked": "shut"}}
    with pytest.raises(SystemExit, match="refused: trip set again: c-d and a-b share the slot 0005 of area N02"):
        REAL_CLOSURE_TRIPS(two_sets, made_up("clash", ["a-b", "c-d"]))


# ----- the static texts' leak scan (cr_static_scan.py) ------------------------------------------------------------
FAKE_DRIVER = '''import json
from pathlib import Path


def load_plan(path):
    return json.loads(Path(path).read_text())


def data_root(plan):
    return ".", ""


def make_schedule(plan, root):
    return {"blocks": [{"cells": plan["cells"]}]}


def cells_of(sched):
    return [c for b in sched["blocks"] for c in b["cells"]]


def static_key(cell):     # W5's, cr/driver 363995cf
    return f"{cell['episode']}|{cell['setting']}|{json.dumps(cell['options'], sort_keys=True)}"


def static_sources(cell):     # W5's, cr/driver 363995cf
    out = {f"request|{cell['trip']}", f"form|{cell['setting']}|{json.dumps(cell['options'], sort_keys=True)}"}
    if cell.get("reading") != "none":
        out.add(f"level|{cell['area']}|{cell['level']}|{cell.get('parse_sha256')}")
    if cell["setting"] == "K":
        out.add(f"kstart|{cell['trip']}|{cell['level']}")
    return out
'''
STATIC_TRUTH = {"ZA-0007": {"ids": ["fp_q7x"], "coords": [[120.25, -45.5], [301.12, 77.4]], "missing": []},
                "ZB-0008": {"ids": [], "coords": [[10.0, 30.5]], "missing": []}}     # made up: no area of ours


def test_the_tests_use_this_checkout_s_packages_and_say_so_when_another_runner_is_loaded(tmp_path):
    """The coordinator (18 Dec): with another checkout's runner loaded first (604712bb's, no coordinate rule), three
    static-scan tests failed with an AttributeError and nothing said why. The test module puts this checkout's
    packages first (``cr_static_scan.use_checkout``) and, when one of them was already imported from elsewhere,
    refuses in one sentence."""
    import mapnav_runner
    assert (ROOT / "framework" / "runner" / "src").resolve() in Path(mapnav_runner.__file__).resolve().parents
    other = tmp_path / "other" / "mapnav_runner"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("")
    probe = (f"import sys; sys.path.insert(0, {str(other.parent)!r}); import mapnav_runner; "
             f"sys.path.insert(0, {str(ROOT / 'tests')!r}); import test_clean_round_analysis")
    got = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True, cwd=str(tmp_path),
                         env={"PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path)})
    assert got.returncode != 0
    assert (f"ImportError: refused: mapnav_runner was already loaded from {other / '__init__.py'}, not from this "
            f"checkout's {ROOT / 'framework' / 'runner' / 'src'}") in got.stderr


def _static_plan(tmp_path):
    def cell(trip, arm, setting, model, level="L3"):
        return {"id": f"{trip}|{arm}|{model}|r0", "trip": trip, "area": trip.split("-")[0], "level": level,
                "episode": f"area_ml{trip.split('-')[0]}-{level}-test-{trip.split('-')[1]}", "setting": setting,
                "options": {"cell": "map2world_minimal", "map_reader": "drawn"}, "reading": "drawn",
                "parse_sha256": "abc"}
    cells = [cell("ZA-0007", "U-L3", "U", "opus"), cell("ZA-0007", "U-L3", "U", "astra"),
             cell("ZA-0007", "K-L3", "K", "opus"), cell("ZB-0008", "U-L3", "U", "opus")]
    (tmp_path / "plan.json").write_text(json.dumps({"cells": cells, "run_flags": ["--harness", "mip_nav"]}))
    (tmp_path / "driver.py").write_text(FAKE_DRIVER)
    (tmp_path / "truth.json").write_text(json.dumps(STATIC_TRUTH))
    return cells


LEVEL_TEXT = "node a at 12.5 %, 40 %"            # every made-up cell's level text (its run's "parse" file)


def _text_entry(folder, rel, text):
    path = folder / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return {"file": rel, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "bytes": len(text.encode())}


def _static_index(tmp_path, cells, texts):
    """W4's index form (mip_nav.static_texts/1): ``texts`` {cell id: {name: text}}."""
    render = tmp_path / "render"
    out = []
    for c in cells:
        if c["id"] not in texts:
            continue
        folder = f"cells/{c['id'].replace('|', '_')}"
        entries = [{"name": n, **_text_entry(render, f"{folder}/{n}.txt", t), "source": "rendered"}
                   for n, t in texts[c["id"]].items()]
        out.append({"cell": c["id"], "static_key": f"{c['episode']}|{c['setting']}|"
                    f"{json.dumps(c['options'], sort_keys=True)}", "trip": c["trip"], "episode": c["episode"],
                    "repeat": 0, "area": c["area"], "level": c["level"], "setting": c["setting"],
                    "map_condition": "shown", "seat": "cc",
                    "options": c["options"], "folder": folder, "texts": entries,
                    "pictures": [{"name": "start", "file": "x.jpg", "sha256": "0"}],
                    "at_run_time": [{"name": "later tellings", "what": "position"}]})
    (render / "index.json").write_text(json.dumps({"schema": "mip_nav.static_texts/1", "round": CLEAN_COMMIT,
                                                   "cells": out}))
    return render / "index.json"


def _gate(doc, cells, kind, commit=CLEAN_COMMIT, rule=2):
    """W5's gate (cr/driver 363995cf, static_scan_problems), on a made-up plan's cells."""
    want = ({c["_key"] for c in cells} if kind == "rendered"
            else {s for c in cells for s in c["_sources"]})
    field = {"rendered": "cells", "sources": "sources"}[kind]
    return (doc.get("kind") == kind and doc.get("coordinate_rule") == rule and doc.get("commit") == commit
            and doc.get("hits") == 0 and not (want - set(doc.get(field) or [])))


def test_the_static_scan_of_rendered_texts_finds_a_true_point_and_covers_a_cell_only_when_read_whole(tmp_path,
                                                                                                      monkeypatch):
    """Kind rendered (the coordinator, 18 Dec; W4's index): every text of every cell of the plan, the cells and their
    static keys from the driver itself, scanned against its trip's truth with the post-run scan's own function. A
    true point written as one point in a sent text is a hit, named by text, trip and kind, never by its numbers; a
    static key is covered only when all its cells (both seats) were read whole (sha256 as the index names it); the
    doc has the gate's form (W5). Each index entry's static key must be the driver's (W4 writes it)."""
    monkeypatch.setattr(X, "use_checkout", lambda checkout: CLEAN_COMMIT)    # the checkout's HEAD, all 40 characters
    monkeypatch.setattr(X, "run_level_text", lambda machine=None, level=None: (lambda cell: LEVEL_TEXT))
    cells = _static_plan(tmp_path)
    clean = {"system": "You are a robot. Walk to the place the request names.", "map_turn": "node a at 12.5 %, 40 %"}
    texts = {c["id"]: dict(clean) for c in cells}
    texts["ZA-0007|K-L3|opus|r0"]["start_told"] = "You start at 23.4 % across and 61.2 % down, facing 90 degrees."
    texts["ZB-0008|U-L3|opus|r0"]["system"] += " Debug: start (10.01, 30.49)."
    index = _static_index(tmp_path, cells, texts)
    out = tmp_path / "result.json"
    args = ["--plan", str(tmp_path / "plan.json"), "--driver", str(tmp_path / "driver.py"), "--truth",
            str(tmp_path / "truth.json"), "--out", str(out)]
    assert X.main(args + ["--rendered", str(index)]) == 1                     # a hit: the command says no
    doc = json.loads(out.read_text())
    assert (doc["kind"], doc["coordinate_rule"], doc["commit"], doc["hits"]) == ("rendered", 2, CLEAN_COMMIT, 1)
    assert doc["hit_places"] == [{"text": "ZB-0008|U-L3|opus|r0/system", "trips": ["ZB-0008"],
                                  "what": "true_coordinates"}]
    assert "10.01" not in out.read_text() and "30.5" not in out.read_text()
    keys = {c["_key"] for c in X.plan_cells(X.load_driver(tmp_path / "driver.py"), tmp_path / "plan.json")}
    assert set(doc["cells"]) == keys and len(keys) == 3 and doc["not_texts"] == {"pictures": 4, "at_run_time": 4}
    texts["ZB-0008|U-L3|opus|r0"]["system"] = clean["system"]
    del texts["ZA-0007|U-L3|astra|r0"]                         # one seat of a key not rendered: the key is not whole
    index = _static_index(tmp_path / "second", cells, texts)
    assert X.main(args + ["--rendered", str(index)]) == 1
    doc = json.loads(out.read_text())
    assert doc["hits"] == 0 and len(doc["cells"]) == 2 and doc["not_covered"] == [
        {"key": "ZA-0007|U-L3|astra|r0", "why": "no text of this cell in the index"}]
    texts["ZA-0007|U-L3|astra|r0"] = dict(clean)
    index = _static_index(tmp_path / "third", cells, texts)
    entry = json.loads(index.read_text())
    entry["cells"][0]["texts"][0]["sha256"] = "0" * 64        # not the bytes the index names: not scanned
    index.write_text(json.dumps(entry))
    assert X.main(args + ["--rendered", str(index)]) == 1 and len(json.loads(out.read_text())["cells"]) == 2
    index = _static_index(tmp_path / "fourth", cells, texts)
    assert X.main(args + ["--rendered", str(index)]) == 0
    full = [{**c, "_key": X.load_driver(tmp_path / "driver.py").static_key(c)} for c in cells]
    assert _gate(json.loads(out.read_text()), full, "rendered")
    entry = json.loads(index.read_text())
    entry["cells"][0]["static_key"] = entry["cells"][1]["static_key"].replace("|U|", "|K|")
    index.write_text(json.dumps(entry))
    with pytest.raises(SystemExit, match="has the static key .*, the driver's is"):
        X.main(args + ["--rendered", str(index)])
    entry["cells"][0]["cell"] = "ZA-0007|U-L9|opus|r0"
    index.write_text(json.dumps(entry))
    with pytest.raises(SystemExit, match="which the plan does not hold"):
        X.main(args + ["--rendered", str(index)])
    index = _static_index(tmp_path / "fifth", cells, texts)
    for made, why in ((CLEAN_COMMIT[:12], "not a whole commit id"), (CLEAN_COMMIT[:39] + "0", "the checkout whose")):
        entry = json.loads(index.read_text())
        entry["round"] = made                                  # a prefix, or another commit: refused (Gemini's SS1)
        index.write_text(json.dumps(entry))
        with pytest.raises(SystemExit, match=why):
            X.main(args + ["--rendered", str(index)])
    monkeypatch.setattr(X, "use_checkout", lambda checkout: None)
    with pytest.raises(SystemExit, match="not a git checkout"):
        X.main(args + ["--rendered", str(_static_index(tmp_path / "sixth", cells, texts))])


def test_a_map_cell_is_covered_only_when_its_rendered_texts_hold_its_level_text_whole(tmp_path, monkeypatch):
    """The coordinator (18 Dec): W4's test index held each map cell's level text whole inside the answer to the first
    look at the map (map_turn.2), never as a file of its own; "covered" now means it: a cell whose run reads a level
    text (``run_level_text``: its run's "parse" file, through ``Inputs.level``, the call ``run_nodes`` makes) is
    covered only when one of its rendered texts holds that text whole; a cell without one (the map withheld) needs
    none; a level text that cannot be read leaves its cell out."""
    monkeypatch.setattr(X, "use_checkout", lambda checkout: CLEAN_COMMIT)
    cells = _static_plan(tmp_path)
    texts = {c["id"]: {"system": "You are a robot.", "map_turn.1": "The map:",
                       "map_turn.2": f"Map text follows.\n{LEVEL_TEXT}\nEnd."} for c in cells}
    texts["ZA-0007|U-L3|astra|r0"]["map_turn.2"] = "Map text follows.\nnode a at 12.5 %\nEnd."     # cut short
    kinds = {"ZA-0007|K-L3|opus|r0": "withheld", "ZB-0008|U-L3|opus|r0": "unreadable"}

    def level_text(cell):
        if kinds.get(cell["id"]) == "withheld":
            return None
        if kinds.get(cell["id"]) == "unreadable":
            raise FileNotFoundError("inputs not built")
        if kinds.get(cell["id"]) == "empty":           # run_level_text strips: a blank parse file reads ""
            return ""
        return LEVEL_TEXT
    monkeypatch.setattr(X, "run_level_text", lambda machine=None, level=None: level_text)
    out = tmp_path / "result.json"
    args = ["--plan", str(tmp_path / "plan.json"), "--driver", str(tmp_path / "driver.py"), "--truth",
            str(tmp_path / "truth.json"), "--out", str(out)]
    assert X.main(args + ["--rendered", str(_static_index(tmp_path, cells, texts))]) == 1
    doc = json.loads(out.read_text())
    assert doc["hits"] == 0 and doc["not_covered"] == [
        {"key": "ZA-0007|U-L3|astra|r0", "why": "its level text is in none of its rendered texts"},
        {"key": "ZB-0008|U-L3|opus|r0", "why": "its level text could not be read: FileNotFoundError"}]
    driver = X.load_driver(tmp_path / "driver.py")
    assert doc["cells"] == [driver.static_key(c) for c in cells if c["id"] == "ZA-0007|K-L3|opus|r0"]
    texts["ZA-0007|U-L3|astra|r0"]["map_turn.2"] = f"Map text follows.\n{LEVEL_TEXT}\nEnd."
    kinds["ZB-0008|U-L3|opus|r0"] = "empty"             # held by every text if "" counted: refused as unread
    assert X.main(args + ["--rendered", str(_static_index(tmp_path / "empty", cells, texts))]) == 1
    assert json.loads(out.read_text())["not_covered"] == [
        {"key": "ZB-0008|U-L3|opus|r0", "why": "its level text could not be read: an empty level text"}]
    del kinds["ZB-0008|U-L3|opus|r0"]
    assert X.main(args + ["--rendered", str(_static_index(tmp_path / "again", cells, texts))]) == 0
    assert len(json.loads(out.read_text())["cells"]) == 3


def test_the_static_scan_of_sources_covers_every_source_key_of_the_driver(tmp_path, monkeypatch):
    """Kind sources (the fallback): the level texts by pinned reading, the request sentences, the forms and K's start
    texts, keyed as the driver keys them (``static_sources``); a level text or a form is scanned against every trip
    that sends it, a request against its own; a footprint id in a request is a hit, never written out; a source
    without a file is not covered.; texts made on another commit than the checkout whose truth is read are refused."""
    monkeypatch.setattr(X, "use_checkout", lambda checkout: CLEAN_COMMIT)
    cells = _static_plan(tmp_path)
    src = tmp_path / "src"
    form = 'form|U|{"cell": "map2world_minimal", "map_reader": "drawn"}'
    files = {"level|ZA|L3|abc": "node a at 12.5 %, 40 %", "level|ZB|L3|abc": "node b at 50 %, 50 %",
             "request|ZA-0007": "Go to the place by fp_q7x.",                 # ZA-0007's footprint id: a hit
             "request|ZB-0008": "Go to (120.26, -45.51).",                    # ZA-0007's point: not ZB-0008's truth
             form: "You are a robot. (10.01, 30.49)",                         # ZB-0008's point in a form both send
             "kstart|ZA-0007|L3": "You start at 23.4 % across and 61.2 % down."}
    doc = {"commit": CLEAN_COMMIT, "sources": {k: [_text_entry(src, f"s{i}.txt", t)] for i, (k, t)
                                               in enumerate(files.items())}}
    (src / "sources.json").write_text(json.dumps(doc))
    out = tmp_path / "result.json"
    args = ["--plan", str(tmp_path / "plan.json"), "--driver", str(tmp_path / "driver.py"), "--truth",
            str(tmp_path / "truth.json"), "--out", str(out), "--sources", str(src / "sources.json")]
    assert X.main(args) == 1
    got = json.loads(out.read_text())
    assert (got["kind"], got["hits"], got["commit"]) == ("sources", 2, CLEAN_COMMIT)
    assert got["hit_places"] == [{"text": "request|ZA-0007#0", "trips": ["ZA-0007"], "what": "truth_id"},
                                 {"text": form + "#0", "trips": ["ZA-0007", "ZB-0008"], "what": "true_coordinates"}]
    assert "fp_q7x" not in out.read_text() and "10.01" not in out.read_text()
    driver = X.load_driver(tmp_path / "driver.py")
    want = sorted({s for c in cells for s in driver.static_sources(c)})
    assert got["sources"] == [s for s in want if s != 'form|K|{"cell": "map2world_minimal", "map_reader": "drawn"}']
    monkeypatch.setattr(X, "use_checkout", lambda checkout: "1" * 40)     # the truth read in another checkout
    with pytest.raises(SystemExit, match="the checkout whose truth is read is at 1111"):
        X.main(args)
    assert {nc["key"] for nc in got["not_covered"]} == {'form|K|{"cell": "map2world_minimal", "map_reader": "drawn"}'}


def test_the_static_scan_reads_each_trip_s_truth_before_a_run_and_names_what_it_cannot_read():
    """The truth before a run (``trip_truth``): over every episode of a trip's cells, the episode row's start, the
    goal's members, front nodes and position and its footprint ids, and the level's topology nodes in the world, as
    ``leak_scan.truth_items`` reads a truth dump; what cannot be read is named, so the trip's cells are not covered."""
    rows = {"area_ZA-L3-test-0007": {"start": {"x": 120.25, "y": -45.5, "yaw_deg": 90.0},
                                     "goal": {"members": [{"id": "fp_q7x", "position": [5.5, 6.5]}],
                                              "front_nodes_world": {"n1": [301.12, 77.4]}},
                                     "ref_footprint_id": "fp_q7x"},
            "area_ZA-L4-test-0007": {"start": {"x": 120.25, "y": -45.5}, "goal": {"members": []}},
            "area_ZA-L2-test-0007": {"start": {"x": 120.25, "y": -45.5}, "goal": {"members": []}}}
    nodes = {"area_ZA-L3-test-0007": {"a": (11.0, 12.0)}, "area_ZA-L2-test-0007": None}    # L2: a map-only level
    cells = [{"id": f"c{k}", "trip": "ZA-0007", "episode": e} for k, e in enumerate((
        "area_ZA-L3-test-0007", "area_ZA-L3-test-0007", "area_ZA-L4-test-0007", "area_ZA-L2-test-0007"))]
    got = X.trip_truth(cells, episode=lambda e: rows[e], nodes=lambda c: nodes[c["episode"]])["ZA-0007"]
    assert got["ids"] == ["fp_q7x"]
    assert set(got["coords"]) == {(120.25, -45.5), (5.5, 6.5), (301.12, 77.4), (11.0, 12.0)}
    assert got["missing"] == ["nodes of area_ZA-L4-test-0007 (cell c2): KeyError"]


class _RoundDesign:
    """The round's design as the scan calls it (cr/text's ``designs.Design``): ``resolve_options`` (the harness's own
    check), then ``eval_reader_in``: the drawn reader where the options name it, else the model's; ``reader_in``: the
    robot's own reader, None with the map withheld (it reads no parse)."""
    def __init__(self, calls):
        self.calls = calls

    def resolve_options(self, chosen):
        self.calls.append(dict(chosen))
        return {**chosen, "resolved": True}

    def eval_reader_in(self, options):
        assert options.get("resolved")                           # the run's reader is named from the resolved options
        return "drawn" if options.get("map_reader") == "drawn" else "model"

    def reader_in(self, options):
        assert options.get("resolved")
        return None if options.get("map_condition") == "withheld" else self.eval_reader_in(options)


class _RoundInputs:
    """The round's built inputs as the scan calls them (cr/text's ``inputs.Inputs.level``): each reader's node table
    of a level, made up (area ZA): the drawn text's nodes are not the parse's, and a silent level has the drawn
    reader's table alone."""
    def __init__(self, root):
        self.root = root

    def level(self, level, *, parse_needed=True, reader="model"):
        assert parse_needed is False                             # episode.PARSE_NEEDED, as a run asks
        tables = {("L3", "model"): {"a": {"x": 11.0, "y": 12.0}}, ("L3", "drawn"): {"d": {"x": 14.5, "y": 16.25}},
                  ("L0s1", "drawn"): {"s": {"x": 21.0, "y": -3.5}}}
        if (level, reader) not in tables:
            return {"map": None, "parse": None, "nodes_world": None}
        path = self.root / f"{level}_{reader}.json"
        path.write_text(json.dumps({"topology_sha256": "0" * 64, "nodes": tables[(level, reader)]}))
        text = self.root / f"{level}_{reader}.txt"
        text.write_text(f"\nthe {reader} text of {level}\n")
        return {"map": None, "parse": text, "nodes_world": path}


def test_the_static_scan_reads_each_cell_s_nodes_by_its_own_reading_as_its_run_does(tmp_path, monkeypatch):
    """Gemini's SS1 (the coordinator, 18 Dec): the scan read every level's nodes from the model's parse
    (``truth.node_world``), but a run with the drawn reader places the drawn text's nodes, and a silent level its
    own. Now each cell's node table is the one its run places, by the run's own calls (``run_nodes``: the design
    resolves the cell's options and names its reader, the area's inputs give that reader's level). A drawn node's
    point in a drawn cell's text is a hit; a silent level's node in a silent-map cell's text too; a withheld map reads
    the model's table."""
    from mapnav_runner import designs, inputs as I
    calls = []
    monkeypatch.setattr(designs, "get", lambda name: _RoundDesign(calls) if name == "mip_nav" else None)
    monkeypatch.setattr(I, "load", lambda area, machine, root=None: _RoundInputs(tmp_path))
    drawn = {"cell": "map2world_minimal", "map_reader": "drawn"}
    withheld = {"cell": "map2world_minimal", "map_condition": "withheld"}
    cells = [{"id": "ZA-0007|K-L3|opus|r0", "trip": "ZA-0007", "episode": "area_mlZA-L3-test-0007",
              "options": drawn, "_harness": "mip_nav"},
             {"id": "ZA-0007|U-L3|opus|r0", "trip": "ZA-0007", "episode": "area_mlZA-L3-test-0007",
              "options": withheld, "_harness": "mip_nav"},
             {"id": "ZB-0008|N02-M0--blocked|opus|r0", "trip": "ZB-0008", "episode": "area_mlZB-L0s1-dev-0008",
              "options": drawn, "_harness": "mip_nav"}]
    rows = {c["episode"]: {"start": {"x": 1.0, "y": 2.0}, "goal": {"members": []}} for c in cells}
    level = X.run_level(machine="this machine's profile, never read in a test")
    nodes, text = X.run_nodes(level=level), X.run_level_text(level=level)
    assert nodes(cells[0]) == {"d": [14.5, 16.25]} and nodes(cells[1]) == {"a": [11.0, 12.0]}
    assert nodes(cells[2]) == {"s": [21.0, -3.5]} and calls == [drawn, withheld]           # each option set once
    assert (text(cells[0]), text(cells[1]), text(cells[2])) == ("the drawn text of L3", None, "the drawn text of L0s1")
    # (the map withheld: the evaluation side places the model's nodes, but the robot reads no level text)
    truths = X.trip_truth(cells, episode=lambda e: rows[e], nodes=nodes)
    assert set(truths["ZA-0007"]["coords"]) == {(1.0, 2.0), (14.5, 16.25), (11.0, 12.0)}
    assert set(truths["ZB-0008"]["coords"]) == {(1.0, 2.0), (21.0, -3.5)}
    said = {"ZA-0007|K-L3|opus|r0": "The doorway is at (14.5, 16.25).", "ZA-0007|U-L3|opus|r0": "Walk on.",
            "ZB-0008|N02-M0--blocked|opus|r0": "Turn near (21.0, -3.5)."}
    texts = [{"id": f"{c['id']}/system", "unit": c["id"], "trips": [c["trip"]], "read": (lambda t=said[c["id"]]: t)}
             for c in cells]
    doc = X.scan("rendered", [{**c, "_key": c["id"]} for c in cells], truths, texts, CLEAN_COMMIT)
    assert [(h["text"], h["what"]) for h in doc["hit_places"]] == [
        ("ZA-0007|K-L3|opus|r0/system", "true_coordinates"), ("ZB-0008|N02-M0--blocked|opus|r0/system",
                                                              "true_coordinates")]
    monkeypatch.setattr(I, "load", lambda area, machine, root=None: (_ for _ in ()).throw(FileNotFoundError(area)))
    unbuilt = X.trip_truth(cells[:1], episode=lambda e: rows[e], nodes=X.run_nodes(machine="m"))["ZA-0007"]
    assert unbuilt["missing"] == ["nodes of area_mlZA-L3-test-0007 (cell ZA-0007|K-L3|opus|r0): FileNotFoundError"]
