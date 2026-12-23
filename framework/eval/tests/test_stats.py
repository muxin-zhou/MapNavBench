"""The comparison statistics (``mapnav_eval.score.stats``): the Wilson interval against known values, the cluster
bootstrap (reproducible with its fixed seed, resampling EPISODES with their repeats, never runs), the row summaries
(the episode as the unit of n, false arrival "not recorded" never guessed, class D left out) and the paired difference
(per-episode means over repeats, refused without enough paired episodes for its interval). Synthetic records, CPU."""
import copy

import pytest

from mapnav_eval import score
from mapnav_eval.score import stats

from test_pairing import CONFIG, META, _meta


def _rec(method, ep, *, repeat=0, success=True, spl=None, false_arrival="absent", usd=None, label="U", fc=None,
         end="arrived"):
    r = score.new_record(method=method, episode_id=ep, area="C", body="point", run_id=f"{method}-{label}-{ep}-{repeat}",
                         seed=0, repeat=repeat, setting="U", row_label=label, map_level="L1", episode_set_key="es-" + "7" * 16,
                         identity=CONFIG)
    r["outcome"].update(success=success, spl=(1.0 if success else 0.0) if spl is None else spl, end_reason=end)
    if false_arrival != "absent":
        r["outcome"]["false_arrival"] = false_arrival
    r["cost"]["usd_list_equiv"] = usd
    r["failure_class"] = fc
    r["integrity"]["leak_scan"] = "clean"
    return r


@pytest.mark.parametrize("k, n, lo, hi", [(0, 10, 0.0, 0.27753), (5, 10, 0.23659, 0.76341), (10, 10, 0.72247, 1.0),
                                          (1, 1, 0.20654, 1.0)])
def test_wilson_known_values(k, n, lo, hi):
    got = stats.wilson(k, n)
    assert got == pytest.approx((lo, hi), abs=1e-5)


def test_wilson_without_trials_and_out_of_range():
    assert stats.wilson(0, 0) == (None, None)
    with pytest.raises(ValueError):
        stats.wilson(3, 2)


def test_the_bootstrap_is_reproducible_with_its_fixed_seed():
    clusters = [[0.1 * i, 0.05 * i] for i in range(12)]
    a = stats.cluster_bootstrap(clusters)
    assert a == stats.cluster_bootstrap(clusters)                      # same seed, same interval, bit for bit
    assert a != stats.cluster_bootstrap(clusters, seed=stats.BOOTSTRAP_SEED + 1)
    assert a[1] < a[0] < a[2]
    assert stats.bootstrap_settings()["seed"] == stats.BOOTSTRAP_SEED
    assert stats.bootstrap_settings()["resamples"] == stats.BOOTSTRAP_RESAMPLES


def test_the_bootstrap_resamples_episodes_with_their_repeats_not_runs():
    """One episode with 10 repeats of 1, one with a single 0: the episode is the unit, so the estimate is 0.5 and the
    interval spans both episodes (a resample of two episodes draws the same one twice a quarter of the time). Resampling
    the 11 runs would give an interval near 10/11."""
    est, lo, hi = stats.cluster_bootstrap([[1.0] * 10, [0.0]], min_clusters=2)
    assert est == 0.5
    assert (lo, hi) == (0.0, 1.0)


def test_the_bootstrap_refuses_too_few_episodes():
    with pytest.raises(stats.TooFewEpisodes, match="3 episode"):
        stats.cluster_bootstrap([[1.0], [0.0], [1.0]])
    with pytest.raises(ValueError, match="empty cluster"):
        stats.cluster_bootstrap([[1.0], []], min_clusters=1)


def test_the_false_arrival_is_a_share_of_all_runs_and_beside_it_of_the_declared_ones():
    """Clean round, W8 (Gemini g2 finding 9a): compare's false arrival is a share of all runs, ``./mapnav arrivals``'
    a share of the declared arrivals; the row names both. 10 runs: 4 declared and succeeded, 2 declared and were
    false, 4 never declared; and a class-D run that declared falsely, counted in neither."""
    recs = []
    for i in range(10):
        declared, false = i < 6, 4 <= i < 6
        r = _rec("hm4", f"e{i}", success=i < 4, false_arrival=false, end="arrived" if declared else "stopped")
        r["outcome"]["declared_arrival"] = declared
        recs.append(r)
    lost = _rec("hm4", "e10", success=False, false_arrival=True, fc="D")
    lost["outcome"]["declared_arrival"] = True
    lost["failure"] = {"type": "SimCrashed"}
    (row,) = stats.row_summaries(recs + [lost], _meta(recs + [lost]))
    assert row["false_arrival"]["k"] == 2 and row["false_arrival"]["n"] == 10          # 2 of all 10 runs
    assert row["false_arrival_per_declared"] == {"false": 2, "declared": 6, "rate": 2 / 6}
    assert stats.false_arrival_per_declared([]) == {"false": 0, "declared": 0, "rate": None}
    unknown = _rec("hm4", "e11", success=False)                                      # declared, none recorded
    unknown["outcome"]["declared_arrival"] = True
    assert stats.false_arrival_per_declared([unknown])["declared"] == 0


def test_row_summary_one_run_per_episode_takes_wilson():
    recs = [_rec("hm4", f"e{i}", success=i < 5, usd=0.5) for i in range(10)]
    (row,) = stats.row_summaries(recs, _meta(recs))
    assert (row["method"], row["row_label"], row["setting"], row["map_level"]) == ("hm4", "U", "U", "L1")
    assert (row["n_episodes"], row["n_runs"]) == (10, 10)
    s = row["success"]
    assert s["interval"] == "wilson" and s["k"] == 5 and s["n"] == 10
    assert (s["lo"], s["hi"]) == pytest.approx(stats.wilson(5, 10))
    assert row["spl"]["interval"] == "wilson"                             # 0/1 SPL values, one run each
    assert row["cost_usd_mean"] == {"mean": 0.5, "n_runs": 10}
    assert row["end_reasons"] == {"arrived": 10}


def test_row_summary_with_repeats_counts_episodes_and_bootstraps():
    recs = [_rec("hm4", f"e{i}", repeat=k, success=(i + k) % 2 == 0, spl=0.3 + 0.01 * i) for i in range(12)
            for k in range(3)]
    (row,) = stats.row_summaries(recs, _meta(recs))
    assert (row["n_episodes"], row["n_runs"]) == (12, 36)
    assert row["success"]["n"] == 12 and row["success"]["n_runs"] == 36
    assert row["success"]["interval"] == "cluster bootstrap"
    assert row["success"]["lo"] <= row["success"]["estimate"] <= row["success"]["hi"]


def test_false_arrival_not_recorded_is_never_guessed():
    recs = ([_rec("hm4", f"e{i}", false_arrival=True) for i in range(2)]
            + [_rec("hm4", f"f{i}", false_arrival=False) for i in range(3)]
            + [_rec("hm4", "g0", false_arrival=None), _rec("hm4", "g1")])       # null and absent: not recorded
    (row,) = stats.row_summaries(recs, _meta(recs))
    fa = row["false_arrival"]
    assert (fa["n"], fa["k"], fa["not_recorded_runs"]) == (5, 2, 2)
    assert fa["estimate"] == pytest.approx(0.4)


def test_class_d_is_left_out_of_every_rate():
    recs = [_rec("hm4", "e0"), _rec("hm4", "e1", success=False, fc="D")]
    (row,) = stats.row_summaries(recs, _meta(recs))
    assert (row["n_episodes"], row["n_runs"], row["n_class_d"]) == (1, 1, 1)
    assert row["success"]["estimate"] == 1.0


def _paired(n_episodes, repeats=1, a_success=lambda i, k: True, b_success=lambda i, k: False):
    pairs = [(_rec("hm4", f"e{i}", repeat=k, success=a_success(i, k)),
              _rec("hm_rd", f"e{i}", repeat=k, success=b_success(i, k))) for i in range(n_episodes)
             for k in range(repeats)]
    return {"pairs": pairs, "only_a": [], "only_b": [_rec("hm_rd", "x")], "lost_class_d": [], "summary": {}}


def test_paired_difference_means_over_repeats_then_episodes():
    # episode i: a succeeds in 2 of 4 repeats when i is even, always when odd; b never
    out = stats.paired_difference(_paired(10, repeats=4, a_success=lambda i, k: i % 2 == 1 or k < 2))
    m = out["metrics"]["success"]
    assert m["mean_difference"] == pytest.approx(0.75) and m["n"] == 10 and m["n_pairs"] == 40
    assert m["lo"] <= 0.75 <= m["hi"]
    assert (out["n_paired_episodes"], out["n_pairs"], out["only_a"], out["only_b"]) == (10, 40, 0, 1)
    assert out["bootstrap"]["seed"] == stats.BOOTSTRAP_SEED


def test_paired_difference_refuses_without_enough_pairs_for_its_interval():
    with pytest.raises(stats.TooFewEpisodes, match=f"9 paired episode.*at least {stats.MIN_PAIRED_EPISODES}"):
        stats.paired_difference(_paired(9, repeats=3))


def test_paired_difference_from_pair_records():
    recs = [_rec("hm4", f"e{i}", success=True) for i in range(10)] + [_rec("hm_rd", f"e{i}", success=i < 4)
                                                                       for i in range(10)]
    meta = {r["ids"]["run_id"]: copy.deepcopy(META) for r in recs}
    out = stats.paired_difference(score.pair_records(recs, ("hm4", "U"), ("hm_rd", "U"), meta))
    assert out["metrics"]["success"]["mean_difference"] == pytest.approx(0.6)
    assert out["metrics"]["spl"]["n"] == 10


# ----- one row, one purpose (round 1, B1); one run counted once (B2) ------------------------------------------------
def _purposes(recs, purpose_of):
    """The records' scoring metas, each with the purpose ``purpose_of(record)`` gives (None: a meta naming none, as an
    older scorer's)."""
    meta = _meta(recs)
    for r in recs:
        p = purpose_of(r)
        if p is None:
            del meta[r["ids"]["run_id"]]["params"]["purpose"]
        else:
            meta[r["ids"]["run_id"]]["params"]["purpose"] = p
    return meta


def test_two_comparison_records_of_one_condition_pool_into_one_row():
    """Control: the same grouping that keeps purposes apart pools two comparison runs (one with a meta naming no
    purpose, read as comparison, as an old record's) of one condition into one row."""
    recs = [_rec("hm4", "e0", success=True), _rec("hm4", "e1", success=False)]
    (row,) = stats.row_summaries(recs, _purposes(recs, lambda r: "comparison" if r is recs[0] else None))
    assert (row["purpose"], row["n_runs"], row["success"]["k"]) == ("comparison", 2, 1)


def test_a_diagnostic_record_is_a_row_of_its_own_beside_the_comparison_row():
    """A comparison and a diagnostic record of one condition, setting and level: two rows, each with its own n and its
    purpose, comparison first; the comparison row's numbers are those of the comparison records alone."""
    comp = [_rec("hm4", f"e{i}", success=i < 7, usd=0.2) for i in range(10)]
    diag = [_rec("hm4", f"e{i}", repeat=1, success=False, usd=0.9) for i in range(4)]   # another run id, same ids
    recs = diag + comp
    rows = stats.row_summaries(recs, _purposes(recs, lambda r: "diagnostic" if r in diag else "comparison"))
    (alone,) = stats.row_summaries(comp, _meta(comp))
    assert [(r["purpose"], r["n_runs"], r["n_episodes"]) for r in rows] == [("comparison", 10, 10),
                                                                            ("diagnostic", 4, 4)]
    assert {k: v for k, v in rows[0].items() if k != "purpose"} == {k: v for k, v in alone.items() if k != "purpose"}
    assert rows[0]["success"]["interval"] == "wilson" and rows[0]["cost_usd_mean"]["mean"] == pytest.approx(0.2)
    assert rows[1]["success"]["k"] == 0 and rows[1]["cost_usd_mean"]["mean"] == pytest.approx(0.9)
    assert all(rows[0][k] == rows[1][k] for k in score.ROW_KEY)       # one condition, setting and level, two rows


def test_check_record_row_refuses_a_row_that_mixes_purposes_with_the_reason():
    recs = [_rec("hm4", "e0"), _rec("hm4", "e1"), _rec("hm4", "e2")]
    one = _purposes(recs, lambda r: None if r is recs[0] else "comparison")
    assert score.check_record_row(recs, one)["config_sha256"] == CONFIG["config_sha256"]       # control: one purpose
    mixed = _purposes(recs, lambda r: "diagnostic" if r is recs[2] else None)
    with pytest.raises(score.RowIdentityRefused) as exc:
        score.check_record_row(recs, mixed, row="the row X")
    assert str(exc.value) == ("the row X mixes runs made for 2 purposes: comparison in 2 run(s) (hm4-U-e0-0, "
                              "hm4-U-e1-0); diagnostic in 1 run(s) (hm4-U-e2-0); a row holds the runs of one purpose, "
                              "and a diagnostic run is never part of a comparison")


def test_two_records_of_one_run_id_are_refused_and_repeats_are_counted_as_two():
    """Control: two runs of one episode (repeats, two run ids) are one episode of two runs. A record given twice, or
    a second record claiming its run id, is refused, naming the run id; never one run counted twice."""
    reps = [_rec("hm4", "e0", repeat=0), _rec("hm4", "e0", repeat=1)]
    (row,) = stats.row_summaries(reps, _meta(reps))
    assert (row["n_episodes"], row["n_runs"]) == (1, 2)
    edited = copy.deepcopy(reps[0])
    edited["outcome"]["success"] = False
    for twice in ([*reps, copy.deepcopy(reps[0])], [*reps, edited]):
        with pytest.raises(stats.DuplicateRunRefused) as exc:
            stats.row_summaries(twice, _meta(twice))
        assert str(exc.value).startswith("1 run id(s) claimed by two records or more: 'hm4-U-e0-0' by 2 records; "
                                         "one run is counted once"), str(exc.value)
    assert isinstance(exc.value, score.RowIdentityRefused)               # every caller that refuses a row refuses it
    assert stats.duplicate_runs([{"ids": {"run_id": 1}}, {"ids": {"run_id": "1"}}, {"ids": {"run_id": None}},
                                 {"ids": {"run_id": None}}]) == []        # 1 is not "1"; a null run id claims none
    assert stats.duplicate_runs([{"ids": "oops"}, {"ids": "oops"}, {"ids": ["x"]}, {}]) == []  # no record: the
    # reader's own check names such a file; this one never raises on it


# ----- a record that names no run is refused, never tabled (round 1 fixes, T1; T3 the purpose) ----------------------
def _without_run_id(rec, how):
    """``rec`` with its run id as ``how`` says: "missing" (no key) or the value itself (null, true, 1, "")."""
    rec = copy.deepcopy(rec)
    if how == "missing":
        del rec["ids"]["run_id"]
    else:
        rec["ids"]["run_id"] = how
    return rec


NO_RUN_ID = [(None, 'its ids.run_id is null, not a run id'), ("missing", "its ids hold no run_id"),
             (True, "its ids.run_id is true, not a run id"), (1, "its ids.run_id is 1, not a run id"),
             ("", 'its ids.run_id is "", not a run id')]


@pytest.mark.parametrize("how, why", NO_RUN_ID)
def test_a_record_without_a_valid_run_id_is_refused_before_any_row(how, why):
    """Control: the same twelve records with their string run ids make one row. One whose run id is null, missing,
    true, 1 or empty is refused (``RecordRefused``, a ``RowIdentityRefused``), naming its place and why: every record
    schema names its run by a non-empty string, and a meta keyed by any other value merges runs."""
    recs = [_rec("hm4", f"e{i}", success=i < 6) for i in range(12)]
    (row,) = stats.row_summaries(recs, _meta(recs))
    assert row["n_runs"] == 12
    meta = {**_meta(recs), None: copy.deepcopy(META), True: copy.deepcopy(META), "": copy.deepcopy(META)}
    spoiled = recs[:3] + [_without_run_id(recs[3], how)] + recs[4:]
    with pytest.raises(score.RecordRefused) as exc:
        stats.row_summaries(spoiled, meta)
    assert str(exc.value).startswith(f"1 record(s) that can never join a row: record 3: {why}"), str(exc.value)
    assert isinstance(exc.value, score.RowIdentityRefused)


def test_null_run_ids_never_make_a_row_nor_hide_a_second_copy():
    """The reviewer's scenarios. Twelve records with a null run id (each its own run) once made one row of 12 with a
    Wilson interval, and the same twelve given twice a row of 24 with a bootstrap interval (every null-id record read
    the one meta at ``meta[None]``); twelve null-id comparison runs and one null-id diagnostic run pooled into one row
    of 13; a diagnostic run with id true pooled into the comparison row of run 1. Every one is refused now."""
    recs = [_without_run_id(_rec("hm4", f"e{i}", success=i < 6), None) for i in range(12)]
    meta = {None: copy.deepcopy(META)}
    for given in (recs, recs + copy.deepcopy(recs)):
        with pytest.raises(score.RecordRefused, match=r"record\(s\) that can never join a row: record 0: its "
                                                      r"ids.run_id is null"):
            stats.row_summaries(given, meta)
    diag = _without_run_id(_rec("hm4", "e0", repeat=1), None)
    with pytest.raises(score.RecordRefused, match="13 record"):
        stats.row_summaries(recs + [diag], meta)
    one, true = _without_run_id(_rec("hm4", "e0"), 1), _without_run_id(_rec("hm4", "e1"), True)
    with pytest.raises(score.RecordRefused, match="record 0: its ids.run_id is 1, not a run id"):
        stats.row_summaries([one, true], {1: copy.deepcopy(META)})


@pytest.mark.parametrize("purpose", ["paper", "", 0, False, ["diagnostic"], {"p": 1}])
def test_a_purpose_that_is_there_and_not_a_known_one_is_refused(purpose):
    """Control: every purpose of ``run_config.PURPOSES`` is read as itself, and a meta naming none (absent, null) as
    comparison. A purpose that is any other value (another word, "", 0, false, a list) is refused, naming the run and
    the value: never read as comparison, never a crash on an unhashable value."""
    import json
    from mapnav_eval.run_config import PURPOSES
    rec = _rec("hm4", "e0")
    rid = rec["ids"]["run_id"]
    for known in PURPOSES:
        assert score.run_purpose(rec, {rid: {"params": {"purpose": known}}}) == known
    assert score.run_purpose(rec, {rid: {"params": {"purpose": None}}}) == "comparison"
    assert score.run_purpose(rec, {rid: {"params": {}}}) == "comparison"
    assert score.run_purpose(rec, {}) == "comparison"
    want = (f"run 'hm4-U-e0-0': its scoring meta's params.purpose is {json.dumps(purpose)}, not one of "
            f"{list(PURPOSES)}; a run of an unknown purpose is never tabled or paired")
    meta = _purposes([rec], lambda r: purpose)
    with pytest.raises(score.RowIdentityRefused) as exc:
        score.run_purpose(rec, meta)
    assert str(exc.value) == want
    with pytest.raises(score.RowIdentityRefused) as exc:           # where rows are built
        stats.row_summaries([rec], meta)
    assert str(exc.value) == want
