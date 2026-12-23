"""Pairing (``mapnav_eval.score.pairing``): two ROWS (method, row_label) of scored episodes compared like with like
(the scorer file, the harness tag and commit, the scoring parameters, the run rules, the loaded scene); class-D
episodes count for no design and need their failure evidence; at most ONE D re-run per episode and design; the
per-design end-reason counts. CPU only, no simulator."""
import copy
import hashlib
import uuid

import pytest

from eval_support import AREA_RULE
from mapnav_eval import score
from mapnav_eval.episode_end import failure_class_of
from mapnav_eval.sim import SimCrashed

META = {"scorer": "mapnav-score-2", "sha256": "s" * 64, "harness": {"tag": "v0.4.0", "commit": "c" * 40},
        "params": {"success_zones": {"scale": "outdoor", "headline_m": 3.0, "middle_m": 5.0, "outer_m": 10.0},
                   "compliance_raster_sha256": "r" * 64, "purpose": "comparison",
                   "run_rules": {"area_rule_sha256": AREA_RULE, "executor_sha256": "x" * 64, "camera_sha256": "y" * 64,
                                 "episode_caps": {"max_walk_m": None, "max_sim_time_s": None}},
                   "goal_destination_id": "D00",
                   "scene": {"stage_sha256": "a" * 64, "policy_sha256": "b" * 64, "backend": "isaac_go2"}}}
A, B = ("hm4", "U"), ("hm_rd", "U")


def _meta(recs):
    return {r["ids"]["run_id"]: copy.deepcopy(META) for r in recs}


CONFIG = {"config_sha256": "c" * 64}         # the row identity every fixture record shares (row_identity)


def _rec(method, ep, run_id=None, label="U", seed=1, setting="U", success=None, fc=None, rerun=None, supersedes=None,
         repeat=0):
    r = score.new_record(method=method, episode_id=ep, area="C", body="point", run_id=run_id or f"{method}-{label}-{ep}", seed=seed, repeat=repeat,
                         setting=setting, row_label=label, map_level="L1", episode_set_key="es-" + "7" * 16,
                         identity=CONFIG)
    r["failure_class"] = fc
    r["outcome"].update({"success": success, "rerun": rerun, "supersedes": supersedes})
    r["integrity"]["leak_scan"] = "clean"          # a scanned, clean run: what a comparison takes
    return r


def _evidence(tmp_path, type_="SimCrashed", problems=None):
    f = tmp_path / f"trace_{uuid.uuid4().hex[:6]}.txt"
    f.write_text("Traceback ...")
    return {"type": type_, "problems": list(problems or []), "message": "m", "trace_file": str(f),
            "trace_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def _d(r, tmp_path):
    """A class-D record with the classifier's evidence (a lost simulator)."""
    try:
        raise SimCrashed("lost", -9, None)
    except SimCrashed as exc:
        r["failure_class"], r["failure"] = failure_class_of(exc, trace_dir=tmp_path / r["ids"]["run_id"])
    return r


# ------------------------------------------------------------------------------------------------- rows and keys
def test_pair_records_by_row_label():
    recs = [_rec("hm4", "e1", label="U"), _rec("hm4", "e2", label="U"), _rec("hm4", "e1", label="K", setting="K"),
            _rec("hm_rd", "e1", label="U"), _rec("hm_rd", "e2", label="oracle-heading", setting="oracle-heading"),
            _rec("hm_rd", "e3", label="U")]
    meta = _meta(recs)
    out = score.pair_records(recs, A, B, meta)
    assert [(a["ids"]["episode_id"], b["ids"]["episode_id"]) for a, b in out["pairs"]] == [("e1", "e1")]
    assert [r["ids"]["episode_id"] for r in out["only_a"]] == ["e2"]
    assert [r["ids"]["episode_id"] for r in out["only_b"]] == ["e3"]
    assert score.pair_records(recs, ("hm4", "K"), B, meta)["pairs"] == []          # K vs U: other settings
    with pytest.raises(score.PairingRefused, match="two records with run_id"):      # one run_id twice
        score.pair_records(recs + [_rec("hm_rd", "e1")], A, B, meta)
    with pytest.raises(ValueError, match="has two records"):                        # two records of one key in a row
        score.pair_records(recs + [_rec("hm_rd", "e1", run_id="hm_rd-again")], A, B,
                           {**meta, "hm_rd-again": copy.deepcopy(META)})


def test_repeats_of_one_episode_pair_repeat_by_repeat():
    """Every repeat resets with the row's seed: the repeat index alone tells two runs of one episode apart, and
    repeat k of one row pairs with repeat k of the other."""
    recs = [_rec(m, "e1", run_id=f"{m}-r{k}", repeat=k) for m in ("hm4", "hm_rd") for k in (0, 1, 2)]
    out = score.pair_records(recs, A, B, _meta(recs))
    assert [(a["ids"]["run_id"], b["ids"]["run_id"]) for a, b in out["pairs"]] == \
        [("hm4-r0", "hm_rd-r0"), ("hm4-r1", "hm_rd-r1"), ("hm4-r2", "hm_rd-r2")]
    assert score.pairing.JOIN_KEY == ("episode_id", "seed", "repeat", "setting", "map_level", "trip_index")
    lone = [r for r in recs if r["ids"]["run_id"] != "hm_rd-r2"]
    assert [r["ids"]["run_id"] for r in score.pair_records(lone, A, B, _meta(lone))["only_a"]] == ["hm4-r2"]


@pytest.mark.parametrize("spoil, why", [
    (lambda r: r.update(schema_version="mapnav-episode-2"),
     "made before the seed and repeat were recorded (schema mapnav-episode-2): diagnostics only"),
    (lambda r: r.update(schema_version="mapnav-episode-3"),          # scored before the success zones (O25)
     "schema mapnav-episode-3 is not the current mapnav-episode-6: diagnostics only"),
    (lambda r: r.update(schema_version="mapnav-episode-9"),
     "schema mapnav-episode-9 is not the current mapnav-episode-6: diagnostics only"),
    (lambda r: r["ids"].update(seed=None), "its seed is not recorded (null): diagnostics only"),
    (lambda r: r["ids"].update(repeat=None), "its repeat is not recorded (null): diagnostics only"),
    (lambda r: r["ids"].update(seed=None, repeat=None), "its seed and repeat are not recorded (null): diagnostics only"),
])
def test_a_record_without_its_seed_or_repeat_or_of_another_schema_is_set_aside(spoil, why):
    """Such a record is set aside with its reason in words: in neither row it takes no part, blocks nothing and is
    listed; a row whose only record it is is refused, naming it and the reason."""
    recs = [_rec("hm4", "e1"), _rec("hm_rd", "e1"), _rec("hm_lg", "e2")]
    assert score.unpairable_reason(recs[0]) is None
    for bad in range(3):
        spoilt = copy.deepcopy(recs)
        spoil(spoilt[bad])
        assert score.unpairable_reason(spoilt[bad]) == why
        if bad == 2:
            out = score.pair_records(spoilt, A, B, _meta(spoilt))
            assert out["summary"]["pairs"] == 1 and out["summary"]["set_aside"] == 1
            assert [(x["run_id"], x["why"]) for x in out["set_aside"]] == [(spoilt[bad]["ids"]["run_id"], why)]
            continue
        with pytest.raises(score.PairingRefused, match="holds only records that can never be paired") as refused:
            score.pair_records(spoilt, A, B, _meta(spoilt))
        assert why in str(refused.value) and spoilt[bad]["ids"]["run_id"] in str(refused.value)


def test_the_like_key():
    lk = score.like_key(META)
    assert set(lk) == {"scorer", "scorer_sha256", "harness", "stage_sha256", "policy_sha256", "backend", "params"}
    assert (lk["stage_sha256"], lk["policy_sha256"], lk["backend"]) == ("a" * 64, "b" * 64, "isaac_go2")
    assert "scene" not in lk["params"] and "goal_destination_id" not in lk["params"]   # per episode, or compared apart
    assert lk["params"]["run_rules"] == META["params"]["run_rules"]


def test_the_goal_area_is_a_value_of_the_episode_like_the_room_zone():
    """A hub goal's area (``goal_area``, O89: null for every other goal) is the episode's, as the room zone is: the
    like-key leaves it out, and every per-episode parameter is one a results file holds per run
    (``episode.RESULTS_FILE_PER_RUN``), never one of its fixed parameters."""
    from mapnav_eval.score.episode import RESULTS_FILE_PER_RUN
    from mapnav_eval.score.pairing import PER_EPISODE_PARAMS
    hub = copy.deepcopy(META)
    hub["params"].update(goal_area="hub: the convex hull of its 4 branch nodes (O89)", room_zone={"room": "R1"})
    plain = copy.deepcopy(META)
    plain["params"].update(goal_area=None, room_zone=None)
    assert "goal_area" not in score.like_key(hub)["params"] and "room_zone" not in score.like_key(hub)["params"]
    assert score.like_key(hub) == score.like_key(plain)
    assert set(PER_EPISODE_PARAMS) <= set(RESULTS_FILE_PER_RUN)


@pytest.mark.parametrize("where,value", [("scene.stage_sha256", "c" * 64), ("scene.policy_sha256", "d" * 64),
                                         ("scene.backend", "kinematic")])
def test_records_of_another_scene_or_backend_never_pair(where, value):
    recs = [_rec("hm4", "e1"), _rec("hm_rd", "e1")]
    meta = _meta(recs)
    assert score.pair_records(recs, A, B, meta)["summary"]["pairs"] == 1
    a, b = where.split(".")
    meta["hm_rd-U-e1"]["params"][a][b] = value
    with pytest.raises(score.PairingRefused, match=b):
        score.pair_records(recs, A, B, meta)


def test_runs_of_the_point_with_a_robot_in_the_simulator_and_with_none_never_pair():
    """O61: a changed body is a new version: runs before it never pair with runs after it. A body with no policy pairs
    with itself."""
    from mapnav_eval.sim import bodies
    with_robot = {"stage_sha256": "a" * 64, "policy_sha256": "1c" * 32, "backend": "isaac_idealized_carrier"}
    no_robot = {"stage_sha256": "a" * 64, "policy_sha256": None, "backend": bodies.backend_name("point", "isaac")}
    recs = [_rec("hm4", "e1"), _rec("hm_rd", "e1")]
    meta = _meta(recs)
    for m in meta.values():
        m["params"]["scene"] = dict(no_robot)
    assert score.pair_records(recs, A, B, meta)["summary"]["pairs"] == 1
    meta["hm_rd-U-e1"]["params"]["scene"] = dict(with_robot)
    with pytest.raises(score.PairingRefused, match="backend") as refused:
        score.pair_records(recs, A, B, meta)
    assert "policy_sha256" in str(refused.value)


def test_a_scoring_meta_without_its_scene_is_refused():
    recs = [_rec("hm4", "e1"), _rec("hm_rd", "e1")]
    meta = _meta(recs)
    for m in meta.values():
        del m["params"]["scene"]
    with pytest.raises(score.PairingRefused, match="no loaded stage or backend"):
        score.pair_records(recs, A, B, meta)


def _three_by_two():
    out = [_rec(m, e) for m in ("hm4", "hm_rd") for e in ("e1", "e2", "e3") if (m, e) != ("hm_rd", "e3")]
    return out + [_rec("hm_rd", "e4")]


def test_pairing_reports_only_a_only_b_and_class_d(tmp_path):
    recs = _three_by_two()
    meta = _meta(recs)
    meta["hm_rd-U-e1"]["params"]["goal_destination_id"] = "D01"                   # per-episode values may differ
    out = score.pair_records(recs, A, B, meta)
    assert out["summary"]["pairs"] == 2 and out["summary"]["only_a"] == ["e3"] and out["summary"]["only_b"] == ["e4"]
    recs[1]["failure_class"] = "D"                                                  # hm4 lost e2 (a spawn failure)
    recs[1]["failure"] = dict(_evidence(tmp_path, "SpawnFailed"), message="no standable surface")
    out = score.pair_records(recs, A, B, meta)
    assert out["summary"]["pairs"] == 1 and out["summary"]["lost_class_d"] == ["e2"]
    assert all(r["ids"]["episode_id"] != "e2" for r in out["only_a"] + out["only_b"])   # counts for NO design


def test_a_class_d_loss_in_a_third_row_drops_no_pair_of_the_two(tmp_path):
    """Clean round, W8 (Gemini g2 finding 4b): ``./mapnav compare`` hands pairing every record of a setting, so a
    third row's class-D record of an episode dropped the two compared rows' good pair of it, and a comparison's numbers
    changed with the rows beside it in the folder. An episode is lost only when one of the two rows lost it."""
    recs = [_rec(m, e) for m in ("hm4", "hm_rd") for e in ("e1", "e2")]
    third = _d(_rec("hm_other", "e2"), tmp_path)                    # another condition lost e2
    out = score.pair_records(recs + [third], A, B, _meta(recs + [third]))
    assert out["summary"]["pairs"] == 2 and out["summary"]["lost_class_d"] == []
    assert out["summary"]["pairs"] == score.pair_records(recs, A, B, _meta(recs))["summary"]["pairs"]
    _d(recs[1], tmp_path)                                           # the control: row a lost e2 itself
    out = score.pair_records(recs + [third], A, B, _meta(recs + [third]))
    assert out["summary"]["pairs"] == 1 and out["summary"]["lost_class_d"] == ["e2"]
    assert [x["run_id"] for x in out["lost_class_d"][0]["rows"]] == ["hm4-U-e2"]      # only the two rows' records


def test_rows_under_another_cap_table_never_pair_with_the_benchmark_tables():
    """A run whose caps override the benchmark cap table (``./mapnav run --caps``) records them in its run rules
    (``RunConfig.episode_caps``); its rows never pair with rows that ran under the table, whichever cap it changed. A
    walk cap the run gives has no rule (``walk_cap_rule`` None), so its rows never pair with the table's even where its
    value is the episode's own. Under the table every episode has its own walk cap (owner decision O31): the two runs of
    each episode share it, and the rows pair."""
    from mapnav_eval.run_config import CAP_NAMES, WALK_CAP_RULE, RunConfig, table_caps
    lengths = {"e1": 52.33, "e2": 21.5, "e3": 314.79, "e4": 129.0}    # four episodes: four walk caps, one rule

    def rules(caps, rule):                       # the run rules' caps and walk cap rule of a run under these caps
        rc = RunConfig(**caps, walk_cap_rule=rule, method="hm4", area_rule_sha256=AREA_RULE)
        return {"episode_caps": rc.episode_caps(), "walk_cap_rule": rc.walk_cap_rule}

    def under(recs, rules_of):                   # the scoring metas, each record's run rules rules_of(method, episode)
        meta = _meta(recs)
        for r in recs:
            ids = r["ids"]
            meta[ids["run_id"]]["params"]["run_rules"].update(rules_of(ids["method"], ids["episode_id"]))
        return meta

    table = {ep: rules(table_caps(length), WALK_CAP_RULE) for ep, length in lengths.items()}
    assert len({t["episode_caps"]["max_walk_m"] for t in table.values()}) == 4        # one walk cap per episode
    recs = _three_by_two()
    assert score.pair_records(recs, A, B, under(recs, lambda method, ep: table[ep]))["summary"]["pairs"] == 2
    for name in CAP_NAMES:
        def override(method, ep):
            caps = table_caps(lengths[ep])
            return table[ep] if method == "hm4" else rules({**caps, name: caps[name] * 2},
                                                           WALK_CAP_RULE if name != "max_walk_m" else None)
        meta = under(recs, override)
        assert score.like_key(meta["hm4-U-e1"]) != score.like_key(meta["hm_rd-U-e1"])
        with pytest.raises(score.PairingRefused, match="run_rules.episode_caps"):
            score.pair_records(recs, A, B, meta)
    given = under(recs, lambda method, ep: table[ep] if method == "hm4" else rules(table_caps(lengths[ep]), None))
    with pytest.raises(score.PairingRefused, match="run_rules.walk_cap_rule") as refused:   # the episode's value,
        score.pair_records(recs, A, B, given)                                              # given by --caps
    assert "run_rules.episode_caps" not in str(refused.value)


def test_a_record_of_an_earlier_cap_table_is_read_as_it_was_and_never_pairs_with_this_tables():
    """A record keeps the caps and the walk cap's rule its run ran under (its scoring meta's ``run_rules``): one made
    before the cap table of O42 (by mapnav_eval 0.10.0 or 0.11.0: R5's three caps and the rule max(3 L*, L* + 100 m))
    is read as it was written, and two rows of such records still pair. It never pairs with a record of this table,
    not even when both are scored by one release, for an episode whose walk cap is the same under both rules, with this
    table's three caps given to the earlier run (``--caps``): the rule alone tells them apart."""
    from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_RULE, RunConfig, table_caps
    earlier_rule, r5 = "max(3 L*, L* + 100 m)", {"max_wall_s": 10800.0, "max_model_calls": 832, "max_cost_usd": 10.0}
    lengths = {"e1": 52.33, "e2": 21.5, "e3": 314.79, "e4": 129.0}

    def earlier(length, fixed=r5):              # the run rules a run of mapnav_eval 0.11.0 recorded
        return {"episode_caps": {"max_walk_m": round(max(3 * length, length + 100), 3), "max_sim_time_s": None,
                                 **fixed}, "walk_cap_rule": earlier_rule}

    def now(length):                            # the run rules a run of this table records
        rc = RunConfig(**table_caps(length), walk_cap_rule=WALK_CAP_RULE, method="hm4", area_rule_sha256=AREA_RULE)
        return {"episode_caps": rc.episode_caps(), "walk_cap_rule": rc.walk_cap_rule}

    def under(recs, rules_of):                  # the scoring metas, each record's run rules rules_of(method, length)
        meta = _meta(recs)
        for r in recs:
            ids = r["ids"]
            meta[ids["run_id"]]["params"]["run_rules"].update(rules_of(ids["method"], lengths[ids["episode_id"]]))
        return meta

    recs = _three_by_two()
    old = under(recs, lambda method, length: earlier(length))
    kept = score.like_key(old["hm4-U-e1"])["params"]["run_rules"]
    assert (kept["walk_cap_rule"], kept["episode_caps"]["max_walk_m"]) == (earlier_rule, 156.99)   # 3 x 52.33 m
    assert score.pair_records(recs, A, B, old)["summary"]["pairs"] == 2
    mixed = under(recs, lambda method, length: earlier(length) if method == "hm4" else now(length))
    with pytest.raises(score.PairingRefused, match="run_rules.walk_cap_rule"):
        score.pair_records(recs, A, B, mixed)
    assert earlier(21.5, COMPARISON_CAPS)["episode_caps"] == now(21.5)["episode_caps"]       # e2: one walk cap
    short = [r for r in recs if r["ids"]["episode_id"] == "e2"]
    alike = under(short, lambda method, length: earlier(length, COMPARISON_CAPS) if method == "hm4" else now(length))
    with pytest.raises(score.PairingRefused, match="run_rules.walk_cap_rule") as refused:
        score.pair_records(short, A, B, alike)
    assert "run_rules.episode_caps" not in str(refused.value)


def test_a_record_that_counted_the_odometer_never_pairs_with_one_that_counts_the_true_path():
    """Owner decision O68, under O61: runs before and after a change never pair. A record whose run rules do not name
    what the walk cap counts (mapnav_eval 0.14.0 or earlier) counted the odometer, so it is refused beside one that
    counts the true path, either way round; two rows of such records still pair, like with like, as two rows of an
    earlier cap table do."""
    from mapnav_eval.run_config import WALK_CAP_COUNTS

    def under(recs, methods):                   # the scoring metas, the run rules of ``methods`` naming it
        meta = _meta(recs)
        for r in recs:
            if r["ids"]["method"] in methods:
                meta[r["ids"]["run_id"]]["params"]["run_rules"]["walk_cap_counts"] = WALK_CAP_COUNTS
        return meta

    recs = _three_by_two()
    assert score.pair_records(recs, A, B, under(recs, ("hm4", "hm_rd")))["summary"]["pairs"] == 2
    assert score.pair_records(recs, A, B, under(recs, ()))["summary"]["pairs"] == 2
    for newer in ("hm4", "hm_rd"):
        with pytest.raises(score.PairingRefused, match="run_rules.walk_cap_counts"):
            score.pair_records(recs, A, B, under(recs, (newer,)))


def test_rows_that_mix_cap_tables_never_pair_though_each_pair_shares_its_run_rules():
    """Two rows whose first episodes ran under mapnav_eval 0.11.0's cap table and whose others ran under this table's
    (owner decision O42): every pair shares its run rules, yet each row mixes two tables, so pairing refuses the rows
    (``check_record_row``), naming the two tables; a record of either row without its scoring meta, which holds its
    cap table, is refused, even one that would pair with nothing."""
    from mapnav_eval.run_config import WALK_CAP_RULE, table_caps
    lengths = {"e1": 52.33, "e2": 21.5, "e3": 314.79, "e4": 129.0}
    earlier = {"max_wall_s": 10800.0, "max_model_calls": 832, "max_cost_usd": 10.0}
    recs = [_rec(m, ep) for ep in lengths for m in ("hm4", "hm_rd")]
    meta = _meta(recs)
    for r in recs:
        length = lengths[r["ids"]["episode_id"]]
        meta[r["ids"]["run_id"]]["params"]["run_rules"].update(
            {"episode_caps": {"max_walk_m": round(max(3 * length, length + 100), 3), "max_sim_time_s": None,
                              **earlier}, "walk_cap_rule": "max(3 L*, L* + 100 m)"}
            if r["ids"]["episode_id"] in ("e1", "e2") else
            {"episode_caps": {**table_caps(length), "max_sim_time_s": None}, "walk_cap_rule": WALK_CAP_RULE})
    assert all(score.like_key(meta[f"hm4-U-{ep}"]) == score.like_key(meta[f"hm_rd-U-{ep}"]) for ep in lengths)
    with pytest.raises(score.RowIdentityRefused, match="row hm4, U mixes 2 cap tables") as refused:
        score.pair_records(recs, A, B, meta)
    assert "max_cost_usd 10" in str(refused.value) and "max_cost_usd 5" in str(refused.value)
    one = [r for r in recs if r["ids"]["episode_id"] in ("e3", "e4")]
    assert score.pair_records(one, A, B, meta)["summary"]["pairs"] == 2         # one table a row: they pair
    alone = _rec("hm4", "e9")                                                     # in row a only, without its meta
    with pytest.raises(score.PairingRefused, match="no scoring meta") as refused:
        score.pair_records(one + [alone], A, B, meta)
    assert "hm4-U-e9" in str(refused.value)


@pytest.mark.parametrize("where,value", [("compliance_raster_sha256", "q" * 64),
                                         ("success_zones", {"scale": "indoor", "headline_m": 1.0, "middle_m": 1.5,
                                                            "outer_m": 2.0}),
                                         ("run_rules.area_rule_sha256", "z" * 64),
                                         ("run_rules.executor_sha256", "w" * 64),
                                         ("run_rules.episode_caps", {"max_walk_m": 100.0, "max_sim_time_s": None}),
                                         ("harness.commit", "d" * 40), ("sha256", "t" * 64)])
def test_pairing_refuses_unlike_rows(where, value):
    recs = _three_by_two()
    meta = _meta(recs)
    m = meta["hm_rd-U-e1"]
    if where == "sha256":           # the scorer of the whole row: a row of two scorers is refused before any pair
        for r in recs:
            if r["ids"]["method"] == "hm_rd":
                meta[r["ids"]["run_id"]][where] = value
    elif where.startswith("harness."):
        m["harness"][where.split(".")[1]] = value
    elif where.startswith("run_rules."):
        m["params"]["run_rules"][where.split(".")[1]] = value
    else:
        m["params"][where] = value
    with pytest.raises(score.PairingRefused, match="e1"):
        score.pair_records(recs, A, B, meta)
    del meta["hm_rd-U-e2"]
    meta["hm_rd-U-e1"] = copy.deepcopy(META)
    with pytest.raises(score.PairingRefused, match="no scoring meta"):            # no meta: cannot verify, refused
        score.pair_records(recs, A, B, meta)


# The scorer versions the two lines used before they were merged (mapnav_eval 0.32.0, ``episode.SCORER_VERSION``'s
# comment): framework-v1's 5 and 6, mip-code's 5, 6 and 7, each a scorer other than 8.
OLD_SCORERS = ("mapnav-score-5", "mapnav-score-6", "mapnav-score-7")


@pytest.mark.parametrize("old", OLD_SCORERS)
def test_a_record_of_either_lines_old_scorer_never_pairs_with_one_of_the_merged_scorer(old):
    """A row scored under 5, 6 or 7 (of either line) never pairs with one scored under 8, even when nothing else of
    the scoring meta differs: the version alone refuses each pair, and the refusal names it. Control: the same metas
    under one version pair. (A row that mixes two scorers is refused before any pair:
    ``test_a_comparison_whose_rows_each_mix_two_scorers_is_refused``.)"""
    from mapnav_eval.score.episode import SCORER_VERSION
    assert SCORER_VERSION == "mapnav-score-8"
    recs = _three_by_two()
    meta = {k: dict(v, scorer=SCORER_VERSION) for k, v in _meta(recs).items()}
    assert score.pair_records(recs, A, B, meta)["summary"]["pairs"] == 2                   # the control: they pair
    for r in recs:
        if r["ids"]["method"] == "hm_rd":
            meta[r["ids"]["run_id"]]["scorer"] = old
    with pytest.raises(score.PairingRefused, match=r'"differ": \["scorer"\]'):
        score.pair_records(recs, A, B, meta)


def test_a_6_of_one_line_never_pairs_with_a_6_of_the_other():
    """Both lines scored records as mapnav-score-6 with different scorers. Their metas differ in the scorer's sha256
    (mip-code's ``sha256`` is episode.py's alone, framework-v1's the hash over every ``SCORER_FILES``; the files
    differ) and in the harness commit, and either one refuses the pair; the version string alone would not tell
    them apart (the control: two 6s with one sha256 and one commit pair)."""
    recs = _three_by_two()
    six = {k: dict(v, scorer="mapnav-score-6") for k, v in _meta(recs).items()}
    assert score.pair_records(recs, A, B, six)["summary"]["pairs"] == 2                    # the control
    for field, value in (("sha256", "6" * 64), ("harness", {"tag": "v0.4.0", "commit": "d" * 40})):
        other = copy.deepcopy(six)
        for r in recs:                                     # the whole row of the other line: one scorer per row
            if r["ids"]["method"] == "hm_rd":
                other[r["ids"]["run_id"]][field] = value
        with pytest.raises(score.PairingRefused, match=r'"differ": \["(scorer_sha256|harness\.commit)"\]'):
            score.pair_records(recs, A, B, other)


def test_a_comparison_whose_rows_each_mix_two_scorers_is_refused():
    """Two rows whose episodes e0-e3 were scored under mapnav-score-6 and e4-e7 under 8, on both sides: each pair's
    two metas agree, so ``like_key`` alone would pair all eight into one paired difference of two scorers. Each row
    is one scorer (``row_identity.check_scorers``), so the comparison is refused, naming the scorers. Control: the same
    rows under one scorer give eight pairs. With each row one scorer and every pair's scorers equal (``like_key``),
    every pair of a comparison shares one scorer."""
    recs = [_rec(m, f"e{i}") for m in ("hm4", "hm_rd") for i in range(8)]
    one = {k: dict(v, scorer="mapnav-score-8", sha256="8" * 64) for k, v in _meta(recs).items()}
    assert score.pair_records(recs, A, B, one)["summary"]["pairs"] == 8                    # the control
    two = copy.deepcopy(one)
    for r in recs:
        if int(r["ids"]["episode_id"][1:]) < 4:
            two[r["ids"]["run_id"]].update(scorer="mapnav-score-6", sha256="6" * 64)
    with pytest.raises(score.RowIdentityRefused, match="mixes runs scored by 2 scorers") as refused:
        score.pair_records(recs, A, B, two)
    assert "mapnav-score-6 (sha256 666666666666) in 4 run(s)" in str(refused.value)
    assert "mapnav-score-8 (sha256 888888888888) in 4 run(s)" in str(refused.value)


# ------------------------------------------------------------------------------------------------- class D
@pytest.mark.parametrize("failure,why", [(None, "no failure evidence"), ("ValueError", "not on the class-D list"),
                                         ("no-trace", "no trace file")])
def test_pairing_refuses_class_d_without_acceptable_evidence(tmp_path, failure, why):
    recs = [_rec(m, e) for m in ("hm4", "hm_rd") for e in ("e1", "e2")]
    recs[1]["failure_class"] = "D"
    if failure == "ValueError":
        recs[1]["failure"] = _evidence(tmp_path, "ValueError")
    elif failure == "no-trace":
        recs[1]["failure"] = dict(_evidence(tmp_path), trace_file=None, trace_sha256=None)
    with pytest.raises(score.PairingRefused, match=why) as ei:
        score.pair_records(recs, A, B, _meta(recs))
    assert "hm4-U-e2" in str(ei.value)


def test_pairing_accepts_class_d_with_evidence_and_lists_its_type(tmp_path):
    recs = [_rec(m, e) for m in ("hm4", "hm_rd") for e in ("e1", "e2")]
    _d(recs[1], tmp_path)
    out = score.pair_records(recs, A, B, _meta(recs))
    assert out["summary"]["lost_class_d"] == ["e2"] and out["summary"]["pairs"] == 1
    assert out["lost_class_d"][0]["rows"][0]["type"] == "SimCrashed"


def test_a_class_c_end_pairs_as_a_failure(tmp_path):
    """Class C (the method's process failed) is the method's failure: it pairs, it is never lost."""
    c = _rec("hm4", "e1", success=False, fc="C")
    c["failure"] = dict(_evidence(tmp_path, "ValueError"), trace_file=None, trace_sha256=None)
    out = score.pair_records([c, _rec("hm_rd", "e1", success=True)], A, B, _meta([c, _rec("hm_rd", "e1")]))
    assert out["summary"]["pairs"] == 1 and out["pairs"][0][0]["outcome"]["success"] is False
    assert out["summary"]["lost_class_d"] == [] and out["summary"]["d_reruns_per_method"] == {}


def _provider_d(r, tmp_path):
    """A class-D record of a provider failure, as the runner observes it (``failure_record``, the failed call's record
    as its trace): the method's model provider failed its first call (the 429 usage limit of 2026-10-22)."""
    from mapnav_eval.episode_end import failure_record
    call = tmp_path / r["ids"]["run_id"] / "invocation.json"
    call.parent.mkdir(parents=True)
    call.write_text('{"error_kind": "provider_account", "provider": {"api_error_status": 429}}')
    r["failure_class"], r["failure"] = failure_record("ProviderUnavailable", problems=["api_error_status 429"],
                                                      message="usage limit", trace_file=call)
    return r


def test_a_provider_failure_is_lost_for_every_method_and_re_run_once(tmp_path):
    """A provider failure (``ProviderUnavailable``, class D: owner, 2026-10-22) pairs like every class-D type: the
    episode counts for no method (excluded from both sides and listed with its type), its one re-run takes its place,
    and a second re-run of it is refused. Without its trace (the failed call's record) it is refused."""
    recs = [_rec(m, e, f"{m}-{e}") for m in ("hm4", "hm_rd") for e in ("e1", "e2")]
    _provider_d(recs[3], tmp_path)                                                  # hm_rd lost e2
    out = score.pair_records(recs, A, B, _meta(recs))
    assert out["summary"]["lost_class_d"] == ["e2"] and out["summary"]["pairs"] == 1
    assert out["lost_class_d"][0]["rows"][0]["type"] == "ProviderUnavailable"
    assert all(r["ids"]["episode_id"] != "e2" for r in out["only_a"] + out["only_b"])
    rerun = _rec("hm_rd", "e2", "hm_rd-e2b", rerun=True, supersedes="hm_rd-e2", success=True)
    out = score.pair_records(recs + [rerun], A, B, _meta(recs + [rerun]))
    assert out["summary"]["pairs"] == 2 and out["summary"]["lost_class_d"] == []
    assert out["summary"]["d_reruns_per_method"] == {"hm_rd": ["e2"]}
    again = _rec("hm_rd", "e2", "hm_rd-e2c", rerun=True, supersedes="hm_rd-e2")
    with pytest.raises(score.PairingRefused, match="2 re-runs"):
        score.pair_records(recs + [rerun, again], A, B, _meta(recs + [rerun, again]))
    recs[3]["failure"] = dict(recs[3]["failure"], trace_file=None, trace_sha256=None)
    with pytest.raises(score.PairingRefused, match="no trace file"):
        score.pair_records(recs, A, B, _meta(recs))


# ------------------------------------------------------------------------------------------------- re-runs
def test_a_d_plus_its_rerun_pairs_the_rerun(tmp_path):
    recs = [_d(_rec("hm4", "e1", "w1"), tmp_path), _rec("hm4", "e1", "w1b", rerun=True, supersedes="w1", success=True),
            _rec("hm_rd", "e1", "h1", success=False)]
    out = score.pair_records(recs, A, B, _meta(recs))
    assert out["summary"]["pairs"] == 1 and out["pairs"][0][0]["ids"]["run_id"] == "w1b"
    assert out["summary"]["lost_class_d"] == [] and out["summary"]["d_reruns_per_method"] == {"hm4": ["e1"]}


def test_a_rerun_that_ends_d_is_lost_for_every_method(tmp_path):
    recs = [_d(_rec("hm4", "e1", "w1"), tmp_path), _d(_rec("hm4", "e1", "w1b", rerun=True, supersedes="w1"), tmp_path),
            _rec("hm_rd", "e1", "h1", success=True), _rec("hm4", "e2", "w2", success=True),
            _rec("hm_rd", "e2", "h2", success=False)]
    out = score.pair_records(recs, A, B, _meta(recs))
    assert out["summary"]["lost_class_d"] == ["e1"] and out["summary"]["pairs"] == 1
    assert out["lost_class_d"][0]["rows"][0]["run_id"] == "w1b"                      # the re-run, not the old one
    assert out["summary"]["d_reruns_per_method"] == {"hm4": ["e1"]}


@pytest.mark.parametrize("case,why", [("rerun_of_rerun", "re-run of a re-run"), ("two_reruns", "2 re-runs"),
                                      ("not_d", "not D"), ("missing", "not given"), ("no_supersedes", "without"),
                                      ("supersedes_only", "without outcome.rerun"), ("other_episode", "another")])
def test_rerun_refusals(tmp_path, case, why):
    recs = [_d(_rec("hm4", "e1", "w1"), tmp_path), _rec("hm_rd", "e1", "h1"), _rec("hm_rd", "e2", "h2"),
            _rec("hm4", "e2", "w2")]
    if case == "rerun_of_rerun":
        recs += [_d(_rec("hm4", "e1", "w1b", rerun=True, supersedes="w1"), tmp_path),
                 _rec("hm4", "e1", "w1c", rerun=True, supersedes="w1b")]
    elif case == "two_reruns":
        recs += [_rec("hm4", "e1", "w1b", rerun=True, supersedes="w1"),
                 _rec("hm4", "e1", "w1c", rerun=True, supersedes="w1")]
    elif case == "not_d":
        recs += [_rec("hm4", "e2", "w2b", rerun=True, supersedes="w2")]
    elif case == "missing":
        recs += [_rec("hm4", "e3", "w3b", rerun=True, supersedes="w3")]
    elif case == "no_supersedes":
        recs += [_rec("hm4", "e1", "w1b", rerun=True)]
    elif case == "supersedes_only":
        recs += [_rec("hm4", "e1", "w1b", supersedes="w1")]
    elif case == "other_episode":
        recs += [_rec("hm4", "e3", "w3b", rerun=True, supersedes="w1")]
    with pytest.raises(score.PairingRefused, match=why):
        score.pair_records(recs, A, B, _meta(recs))


# ------------------------------------------------------------------------------------------------- end reasons
def test_end_reason_counts_per_method():
    recs = []
    for m, e in (("hm4", "out_of_area"), ("hm4", "declared"), ("hm4", "out_of_area"), ("hm_rd", "rescue_limit"),
                 ("hm_rd", None)):
        r = score.new_record(method=m, episode_id="e", area="C", body="point", run_id=f"{m}{len(recs)}", seed=1, repeat=0)
        r["outcome"]["end_reason"] = e
        recs.append(r)
    assert score.end_reason_counts(recs) == {"hm4": {"out_of_area": 2, "declared": 1},
                                             "hm_rd": {"rescue_limit": 1, "none": 1}}


def test_two_rows_judged_by_two_start_check_rules_never_pair():
    """P24: a row of old records (nearest_nodes) and a row of new ones (ground_share) are not compared: the pairing is
    refused, naming both rules, though each row holds one rule."""
    recs = _three_by_two()
    for r in recs:
        rule = "nearest_nodes" if r["ids"]["method"] == "hm4" else "ground_share"
        r["localization"]["initial"] = {"committed_node": None, "gate": {"pass": True, "rule": rule, "setting": "U",
                                                                         "given": False}}
    with pytest.raises(score.RowIdentityRefused, match="ground_share at 0.2 in 3 run.*nearest_nodes at 0.2 in 3 run"):
        score.pair_records(recs, A, B, _meta(recs))
    for r in recs:
        r["localization"]["initial"]["gate"]["rule"] = "ground_share"
    assert score.pair_records(recs, A, B, _meta(recs))["summary"]["pairs"] == 2


def test_success_judged_at_two_shares_never_pairs():
    """P25 (fw-25, the deviation kept by the coordinator): success and SPL keep their versions, so what keeps a
    success value of a run judged at 0.2 from pooling or pairing with one judged at 0.05 is the share-labelled rule
    guard: the comparison is refused, naming both shares; at one share it pairs."""
    recs = _three_by_two()
    for r in recs:
        share = 0.2 if r["ids"]["method"] == "hm4" else 0.05
        r["localization"]["initial"] = {"committed_node": None, "gate": {"pass": True, "rule": "ground_share",
                                                                         "share": share, "setting": "U",
                                                                         "given": False}}
    with pytest.raises(score.RowIdentityRefused, match="ground_share at 0.05 in 3 run.*ground_share at 0.2 in 3 run"):
        score.pair_records(recs, A, B, _meta(recs))
    for r in recs:
        r["localization"]["initial"]["gate"]["share"] = 0.05
    assert score.pair_records(recs, A, B, _meta(recs))["summary"]["pairs"] == 2


# ----- a record that names no run, a purpose that is no purpose (round 1 fixes, T1 and T3) ---------------------------
def _dump(root, name, rec):
    """A scored truth dump: the record and its scoring meta side by side."""
    import json
    d = root / name
    d.mkdir(parents=True)
    (d / "episode_record.json").write_text(json.dumps(rec))
    (d / "episode_scoring.json").write_text(json.dumps({**META, "name": name}))
    return d


def test_the_meta_index_refuses_a_record_that_names_no_run_and_never_merges_two_ids(tmp_path):
    """Control: string run ids key their metas, a meta without a record beside it by its folder's name. A record
    beside a meta whose run id is null, missing, true, 1 or "" is refused, naming the file: keyed by such a value,
    every null-id record would read one meta, and the ids 1 and true one slot."""
    a = _dump(tmp_path / "ok", "a", _rec("hm4", "e1", run_id="r-a"))
    (tmp_path / "ok" / "lone").mkdir()
    (tmp_path / "ok" / "lone" / "episode_scoring.json").write_text("{}")
    assert sorted(score.scoring_meta_index(tmp_path / "ok")) == ["lone", "r-a"]
    assert score.scoring_meta_index(tmp_path / "ok")["r-a"]["name"] == "a" and a.is_dir()
    for i, (value, why) in enumerate([(None, "its ids.run_id is null"), ("missing", "its ids hold no run_id"),
                                      (True, "its ids.run_id is true"), (1, "its ids.run_id is 1"),
                                      ("", 'its ids.run_id is ""')]):
        rec = _rec("hm4", "e1")
        if value == "missing":
            del rec["ids"]["run_id"]
        else:
            rec["ids"]["run_id"] = value
        bad = _dump(tmp_path / f"bad{i}", "x", rec)
        with pytest.raises(score.RecordRefused) as exc:
            score.scoring_meta_index(tmp_path / f"bad{i}")
        assert str(exc.value).startswith(f"{bad / 'episode_record.json'}: {why}"), str(exc.value)


def test_pairing_refuses_a_record_that_names_no_run_and_an_unknown_purpose():
    """Control: the rows pair. A record whose run id is null is refused before anything, named by its place; a run
    whose meta names an unknown purpose is refused where pairing reads it, naming the run and the value."""
    recs = [_rec("hm4", "e1"), _rec("hm_rd", "e1")]
    assert len(score.pair_records(recs, A, B, _meta(recs))["pairs"]) == 1
    spoiled = [recs[0], {**recs[1], "ids": {**recs[1]["ids"], "run_id": None}}]
    with pytest.raises(score.RecordRefused, match=r"^1 record\(s\) that can never be paired: record 1: its ids.run_id "
                                                  r"is null, not a run id"):
        score.pair_records(spoiled, A, B, {**_meta(recs), None: copy.deepcopy(META)})
    meta = _meta(recs)
    meta["hm_rd-U-e1"]["params"]["purpose"] = ["diagnostic"]
    with pytest.raises(score.RowIdentityRefused, match=r"run 'hm_rd-U-e1': its scoring meta's params.purpose is "
                                                       r"\[\"diagnostic\"\], not one of"):
        score.pair_records(recs, A, B, meta)


# ------------------------------------------------------------------------------------------------- weather (T19)
def _wx(recs, sha):
    """The metas of ``recs`` with the weather rung's run rule ``sha`` (None: today's light, no rule)."""
    out = _meta(recs)
    for m in out.values():
        if sha is not None:
            m["params"]["run_rules"]["weather_sha256"] = sha
    return out


def test_a_condition_pairs_with_today_s_light_by_episode_and_one_condition_s_arms_only_on_one_draw():
    """Round 3 T19: a row of a condition and the default row of one episode pair (``--a``/``--b`` name the two rows,
    as the world ladder's rungs do), their weather rule left out and every other rule compared; within one condition
    the rule stays, so two rows pair only on the same draw. Nothing is pooled: each row is its own."""
    low = "weather low_sun@1a2b3c4d"
    plain = [_rec("hm4", e, label="U") for e in ("e1", "e2")]
    lit = [_rec("hm4", e, label=f"U, {low}") for e in ("e1", "e2")]
    meta = {**_wx(plain, None), **_wx(lit, "w" * 64)}
    out = score.pair_records(plain + lit, ("hm4", "U"), ("hm4", f"U, {low}"), meta)
    assert [(a["ids"]["row_label"], b["ids"]["row_label"]) for a, b in out["pairs"]] == [("U", f"U, {low}")] * 2
    other = [_rec("hm4", e, label=f"U, {low}, x") for e in ("e1", "e2")]       # the same weather, other arm
    same = {**_wx(lit, "w" * 64), **_wx(other, "w" * 64)}
    assert len(score.pair_records(lit + other, ("hm4", f"U, {low}"), ("hm4", f"U, {low}, x"), same)["pairs"]) == 2
    drawn = {**_wx(lit, "w" * 64), **_wx(other, "v" * 64)}                    # one condition, two draws: refused
    with pytest.raises(score.PairingRefused, match="params.run_rules.weather_sha256"):
        score.pair_records(lit + other, ("hm4", f"U, {low}"), ("hm4", f"U, {low}, x"), drawn)
    spoilt = {**meta, **{r["ids"]["run_id"]: {**meta[r["ids"]["run_id"]], "params": {
        **meta[r["ids"]["run_id"]]["params"], "run_rules": {**meta[r["ids"]["run_id"]]["params"]["run_rules"],
                                                           "executor_sha256": "z" * 64}}} for r in lit}}
    with pytest.raises(score.PairingRefused, match="executor_sha256"):        # every other rule still compared
        score.pair_records(plain + lit, ("hm4", "U"), ("hm4", f"U, {low}"), spoilt)
    assert score.pairing.weather_part(f"ablation a=b, {low}") == low and score.pairing.weather_part("U") is None
