"""The metric registry and ladder (``score.metrics``), the failure reason per run (``score.failure``), goals as declared
predicates with partial credit (``score.goals``) and an area's scoring settings from its manifest
(``score.area_scoring``). Old rows score byte for byte the same: the golden outputs are unchanged, and the default goal's
success is the outcome's success on every golden case. Synthetic truth dumps and records, CPU only."""
import copy
from pathlib import Path
import json

import numpy as np
import pytest

import score_golden as SG
from mapnav_eval import score
from mapnav_eval.score import area_scoring, failure, goals, metrics, stats
from mapnav_eval.score import episode as E
from mapnav_eval.score.cli import REFUSALS
from mapnav_eval.score.refusal import SpecRefused

from test_score import _dump, _score, _square, _zones_config, CASES, GOLDEN, GT

ZONES = {"scale": "outdoor", **E.ZONE_SCALES["outdoor"]}
GOAL = {"destination_id": "D1", "footprint_polygon": _square(100.0, 0.0, 1.0), "front_nodes_world": {"P1": [97.0, 0.0]}}


def _line(*xs, y=0.0, dt=1.0):
    return [{"t": i * dt, "x": float(x), "y": y} for i, x in enumerate(xs)]


def _with_goal(tmp_path, traj, spec, name="d", **extra):
    episode = {"area": "area_C", **({} if spec is None else {"goal_spec": spec})}
    return _dump(tmp_path / name, traj, GOAL, episode=episode, **extra)


def _circle(x, y, r):
    return {"circle": {"x": x, "y": y, "r": r}}


# ------------------------------------------------------------------------------------------------- old rows
@pytest.mark.parametrize("name, label", [c for c in CASES if "refused" not in GOLDEN["cases"][c[0]][c[1]]])
def test_the_default_goal_scores_every_golden_case_as_its_outcome(tmp_path, name, label):
    """The golden outputs stay as pinned (``test_score``); here the default goal's success, and an explicitly declared
    default goal's whole outcome, equal the outcome the golden file pins."""
    declared, purpose = SG.LABELS[label]
    rec, _ = E.score_episode(SG.golden_record(name, declared), SG.DATA / "truth" / name, gt_dir=GT, purpose=purpose)
    pinned = GOLDEN["cases"][name][label]["outcome"]
    assert rec["outcome"] == pinned
    assert rec["metrics"]["goal"]["success"] is pinned["success"] and rec["metrics"]["goal"]["declared"] is False
    assert score.validate(rec) == []
    dst = tmp_path / name
    import shutil
    shutil.copytree(SG.DATA / "truth" / name, dst)
    doc = json.loads((dst / "episode_truth.json").read_text())
    doc["episode"]["goal_spec"] = goals.DEFAULT_SPEC
    (dst / "episode_truth.json").write_text(json.dumps(doc))
    again, _ = E.score_episode(SG.golden_record(name, declared), dst, gt_dir=GT, purpose=purpose)
    assert json.dumps(again["outcome"], sort_keys=True) == json.dumps(pinned, sort_keys=True)


def test_old_records_keep_their_values_and_record_only_metrics_compute_on_read():
    """A record scored before the registry (no ``metrics`` block): success, SPL and false arrival read from the outcome,
    the start check and the per-metre costs computed from the record, the truth-needing metrics not recorded."""
    r = score.new_record(method="m", episode_id="e", run_id="r", seed=1)
    r["outcome"].update(success=True, spl=0.8, false_arrival=False, path_length_m=20.0)
    r["cost"].update(usd_list_equiv=0.5, calls=10)
    r["localization"]["initial"] = {"gate": {"pass": True}}
    got = {m.name: m.read(r) for m in metrics.registered()}
    assert got == {"start_check_passed": 1.0, "reached_zone": None, "success": 1.0, "spl": 0.8, "false_arrival": 0.0,
                   "blind_arrival": None, "progress": None, "cost_per_metre": 0.025, "calls_per_metre": 0.5,
                   "geodesic_progress_m": None, "excess_walked_m": None, "correct_cant": None, "false_cant": None,
                   # Stage 2's world metrics (score.closure) read the truth: an old record has them not recorded
                   "spl_world": None, "entered_closed_corridor": None, "turnaround_depth_m": None,
                   "turnaround_excess_m": None, "dc_over_l_minus": None}


def test_a_stored_value_counts_only_at_its_metrics_version():
    r = score.new_record(method="m", episode_id="e", run_id="r", seed=1)
    r["metrics"] = {"values": {"progress": {"version": 99, "value": 0.5}, "reached_zone": {"version": 2, "value": True}}}
    assert metrics.REGISTRY["progress"].read(r) is None
    assert metrics.REGISTRY["reached_zone"].read(r) == 1.0
    r["metrics"]["values"]["reached_zone"]["version"] = 1                # before the walls rule (clean round W2)
    assert metrics.REGISTRY["reached_zone"].read(r) is None


def test_the_ladder_is_registered_in_order_and_a_duplicate_is_refused():
    assert [m.name for m in metrics.LADDER] == ["start_check_passed", "reached_zone", "success", "spl", "false_arrival",
                                                "blind_arrival", "progress", "cost_per_metre", "calls_per_metre"]
    assert [m.name for m in metrics.BESIDE] == ["geodesic_progress_m", "excess_walked_m", "correct_cant", "false_cant"]
    with pytest.raises(SpecRefused) as exc:
        metrics.register(metrics.Metric("spl", 2, "mean", lambda r, t: None))
    assert exc.value.code == "metric.duplicate" and "'spl' is already registered" in str(exc.value)
    with pytest.raises(SpecRefused) as exc:
        metrics.register(metrics.Metric("new_one", 1, "median", lambda r, t: None))
    assert exc.value.code == "metric.kind" and "new_one" not in metrics.REGISTRY


# ------------------------------------------------------------------------------------------------- the block
def test_a_scored_record_carries_its_metrics_block(tmp_path):
    d = _with_goal(tmp_path, _line(0, 50, 99.5, 120), None)
    rec, P = _score(d, False)
    block = rec["metrics"]
    assert block["schema"] == metrics.METRICS_SCHEMA and set(block["values"]) == {
        "start_check_passed", "reached_zone", "blind_arrival", "progress", "cost_per_metre", "calls_per_metre",
        "geodesic_progress_m", "excess_walked_m", "correct_cant", "false_cant",
        "spl_world", "entered_closed_corridor", "turnaround_depth_m", "turnaround_excess_m", "dc_over_l_minus"}
    # W0 (no world rung): SPL against the world's own L* is the headline SPL; no closure, no turnaround telemetry
    assert block["values"]["spl_world"] == {"version": 1, "value": rec["outcome"]["spl"]}
    assert all(block["values"][k]["value"] is None for k in ("entered_closed_corridor", "turnaround_depth_m",
                                                               "turnaround_excess_m", "dc_over_l_minus"))
    assert "closure" not in block
    assert block["values"]["blind_arrival"]["value"] is None             # no event rows given
    assert "motions" not in block and "cant" not in block
    assert block["values"]["reached_zone"] == {"version": 2, "value": True}
    assert block["values"]["progress"]["value"] == 1.0                    # reached the zone: its one stage
    assert block["failure_reason"] == {"version": failure.FAILURE_REASON_VERSION, "reason": "walked_past_goal"}
    assert "area_scoring" not in P                                        # the scorer config's settings


def test_the_record_schema_takes_the_block_and_refuses_a_malformed_one(tmp_path):
    rec, _ = _score(_with_goal(tmp_path, _line(0, 100), None), True)
    assert score.validate(rec) == []
    bad = copy.deepcopy(rec)
    bad["metrics"]["goal"]["progress"] = 1.5
    assert any("metrics/goal/progress" in e for e in score.validate(bad))
    bad = copy.deepcopy(rec)
    bad["metrics"]["schema"] = "mapnav.metrics/0"
    assert any("metrics/schema" in e for e in score.validate(bad))


# ------------------------------------------------------------------------------------------------- goal predicates
def _goal_spec(tree):
    return {"schema": goals.GOAL_SCHEMA, "tree": tree}


STAGED = _goal_spec({"sequence": [{"pass": _circle(50.0, 20.0, 3.0)}, {"reach": "headline"}]})


def test_a_staged_goal_gives_progress_per_stage_and_success_needs_every_stage(tmp_path):
    straight = _with_goal(tmp_path, _line(0, 50, 100), STAGED, "straight")      # skips the gate at (50, 20)
    rec, _ = _score(straight, True)
    assert rec["outcome"]["success"] is False and rec["outcome"]["spl"] == 0.0
    assert (rec["metrics"]["goal"]["stages_done"], rec["metrics"]["goal"]["progress"]) == (0, 0.0)
    via = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 50.0, "y": 20.0}, {"t": 2, "x": 100.0, "y": 0.0}]
    rec, _ = _score(_with_goal(tmp_path, via, STAGED, "via"), True)
    assert rec["outcome"]["success"] is True and rec["metrics"]["values"]["progress"]["value"] == 1.0
    half = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 50.0, "y": 20.0}, {"t": 2, "x": 60.0, "y": 0.0}]
    rec, _ = _score(_with_goal(tmp_path, half, STAGED, "half"), True)
    assert rec["outcome"]["success"] is False and rec["metrics"]["goal"]["progress"] == 0.5


def _evaluate(spec, path, final=None, declared=True, gate_failed=False):
    goal = goals.read_goal(spec)
    path = np.asarray(path, float)
    members = [{"geom": E.footprint_geometry(GOAL)}]
    return goals.evaluate(goal, path, path[-1] if final is None else np.asarray(final, float),
                          zone_distance=lambda xy: E.zone_distance(members, xy), zones=ZONES, declared=declared,
                          gate_failed=gate_failed)


def test_no_credit_for_what_held_at_spawn_until_the_trace_leaves_and_returns():
    spec = _goal_spec({"sequence": [{"pass": _circle(0.0, 0.0, 2.0)}, {"reach": "headline"}]})
    assert _evaluate(spec, [[0, 0], [50, 0]]).progress == 0.0              # spawned inside, never left and returned
    assert _evaluate(spec, [[0, 0], [5, 0], [0, 0], [50, 0]]).progress == 0.5


def test_any_of_takes_the_best_option_and_avoid_zeroes_its_option():
    north, south = _circle(50.0, 20.0, 3.0), _circle(50.0, -20.0, 3.0)
    spec = _goal_spec({"any_of": [{"sequence": [{"pass": north}, {"reach": "headline"}]},
                                  {"sequence": [{"pass": south}, {"reach": "headline"}]}]})
    r = _evaluate(spec, [[0, 0], [50, -20], [100, 0]])
    assert (r.success, r.progress, r.option) == (True, 1.0, 1)
    spec = _goal_spec({"sequence": [{"avoid": _circle(50.0, 0.0, 3.0)}, {"reach": "headline"}]})
    r = _evaluate(spec, [[0, 0], [50, 0], [100, 0]])
    assert (r.success, r.progress, r.avoid_entered, r.stages_total) == (False, 0.0, True, 1)
    assert _evaluate(spec, [[0, 0], [50, 10], [100, 0]]).success is True


def test_success_follows_the_declaration_and_the_gate():
    spec = goals.DEFAULT_SPEC
    assert _evaluate(spec, [[0, 0], [100, 0]], declared=None).success is None
    assert _evaluate(spec, [[0, 0], [100, 0]], declared=False).success is False
    assert _evaluate(spec, [[0, 0], [100, 0]], gate_failed=True).success is False
    assert _evaluate(spec, [[0, 0], [100, 0]], final=[80, 0]).success is False      # the last stage at the final pose


def test_a_failed_run_scores_zero_over_the_fixed_denominator():
    r = goals.failed_run(goals.read_goal(STAGED))
    assert (r.progress, r.stages_total) == (0.0, 2)


@pytest.mark.parametrize("tree, code", [
    ({"reach": "near"}, "goal.zone"),
    ({"sequence": [{"pass": _circle(0, 0, 1)}]}, "goal.last_stage"),
    ({"sequence": [{"any_of": [{"reach": "headline"}]}]}, "goal.sequence_item"),
    ({"sequence": []}, "goal.sequence"),
    ({"pass": {"circle": {"x": 0, "y": 0, "r": -1}}}, "goal.region"),
    ({"reach": {"polygon": [[0, 0], [1, 1]]}}, "goal.region"),
    ({"any_of": []}, "goal.any_of"),
])
def test_a_goal_spec_the_scorer_cannot_read_is_refused_with_its_reason(tree, code):
    with pytest.raises(goals.GoalSpecError) as exc:
        goals.read_goal(_goal_spec(tree))
    assert exc.value.code == code and exc.value.fix


def test_a_goal_spec_of_another_schema_is_refused_and_is_a_scoring_refusal(tmp_path):
    d = _with_goal(tmp_path, _line(0, 100), {"schema": "mapnav.goal/0", "tree": {"reach": "headline"}})
    with pytest.raises(REFUSALS) as exc:
        _score(d, True)
    assert isinstance(exc.value, goals.GoalSpecError) and exc.value.code == "goal.schema"


# ------------------------------------------------------------------------------------------------- failure reasons
def _scored(**kw):
    r = score.new_record(method="m", episode_id="e", run_id="r", seed=1, setting=kw.pop("setting", "U"))
    r["outcome"].update(success=kw.pop("success", False), declared_arrival=kw.pop("declared", False),
                        end_reason=kw.pop("end", "stopped"))
    r["localization"]["initial"] = {"committed_node": kw.pop("node", "N1"), "gate": kw.pop("gate", {"pass": True})}
    r["failure_class"] = kw.pop("fc", None)
    r["failure"] = {"type": kw.pop("ftype")} if "ftype" in kw else None
    return r, kw.pop("reached", False), kw.pop("stuck", None)


@pytest.mark.parametrize("kw, want", [
    ({"success": True}, None),
    ({"fc": "D", "ftype": "ProviderUnavailable"}, "provider_failure"),
    ({"end": "provider_failed"}, "provider_failure"),
    ({"fc": "D", "ftype": "SimCrashed"}, "simulator_failure"),
    ({"fc": "D", "ftype": "SpawnFailed"}, "simulator_failure"),
    ({"fc": "C", "end": "watchdog_stall"}, "method_error"),
    ({"fc": "C", "end": "wall_timeout"}, "out_of_budget"),
    ({"node": None, "gate": {"pass": False}}, "never_localized"),
    ({"node": None, "gate": {"pass": None, "status": "not_applicable"}}, "gave_up"),
    ({"node": None, "gate": None, "setting": "K"}, "gave_up"),
    ({"gate": {"pass": False}, "reached": True}, "localized_wrong"),
    ({"reached": True, "declared": True}, "walked_past_goal"),
    ({"reached": True}, "walked_past_goal"),
    ({"declared": True}, "stopped_short"),
    ({"stuck": True, "end": "budget:sim_time"}, "stuck_or_blocked"),
    ({"end": "rescue_limit"}, "stuck_or_blocked"),
    ({"end": "budget:walk_m"}, "out_of_budget"),
    ({"end": "session_full"}, "out_of_budget"),
    ({"end": "out_of_area"}, "left_area"),
    ({"end": "session_ended"}, "gave_up"),
])
def test_each_failure_reason_rule(kw, want):
    r, reached, stuck = _scored(**kw)
    got = failure.failure_reason(r, reached_zone=reached, stuck=stuck)
    assert got == want and (got is None or got in failure.FAILURE_REASONS)


@pytest.mark.parametrize("located, setting, want, want_v4", [
    ({"never_localized": True, "first_wrong": None}, "U", "gave_up", "never_localized"),    # optional: its walk's reason
    ({"never_localized": True, "first_wrong": None}, "K", "gave_up", "gave_up"),    # told its start
    ({"never_localized": False, "first_wrong": True}, "U", "localized_wrong", "localized_wrong"),
    ({"never_localized": False, "first_wrong": True}, "K", "localized_wrong", "localized_wrong"),
    ({"never_localized": False, "first_wrong": False}, "U", "gave_up", "gave_up"),
    ({"never_localized": False, "first_wrong": None}, "U", "gave_up", "gave_up"),     # unjudged (no node table): not wrong
])
def test_a_localize_run_s_failure_reason_reads_its_localization_record(located, setting, want, want_v4):
    """fw-19, from version 2: a run whose localizations are optional and recorded has a not-applicable start check,
    so the gate rules never fire for it; its localization record (judged at each localization's own time: a map point
    by ground_share, a node row as before) does. Version 5 (clean round, W8): never localizing was allowed, so it is
    no reason; the switch gives version 4's rule back."""
    r, reached, stuck = _scored(node=None, gate={"pass": None, "status": "not_applicable"}, setting=setting)
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck) == "gave_up"          # version 1's answer
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck, localization_record=located) == want
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck, localization_record=located,
                                  recorded_never_localized_is_reason=True) == want_v4
    assert failure.FAILURE_REASON_VERSION == 5 and failure.RECORDED_NEVER_LOCALIZED_IS_REASON is False


@pytest.mark.parametrize("kw, want", [
    ({"reached": True}, "walked_past_goal"),
    ({"declared": True}, "stopped_short"),
    ({"end": "budget:walk_m"}, "out_of_budget"),
    ({"end": "out_of_area"}, "left_area"),
])
def test_a_never_localized_optional_run_fails_by_what_its_walk_did(kw, want, monkeypatch):
    """Clean round, W8: under version 4 a setting-U run that never used its optional localize failed as
    never_localized whatever its walk did; version 5 gives the navigation rule's reason. The module switch restores
    version 4 for every call that does not choose."""
    r, reached, stuck = _scored(node=None, gate={"pass": None, "status": "not_applicable"}, **kw)
    located = {"never_localized": True, "first_wrong": None}
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck, localization_record=located) == want
    monkeypatch.setattr(failure, "RECORDED_NEVER_LOCALIZED_IS_REASON", True)
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck,
                                  localization_record=located) == "never_localized"


GROUND = {"rule": "ground_share", "share": 0.2, "share_radius_m": 10.0, "warp_floor_m": None, "r_m": 10.0}


@pytest.mark.parametrize("gate, located, want", [
    ({**GROUND, "pass": False, "predicted_m": 25.0, "map_point": [0.4, 0.6]}, None, "localized_wrong"),
    ({**GROUND, "pass": True, "predicted_m": 4.0, "map_point": [0.4, 0.6]}, None, "gave_up"),
    ({**GROUND, "pass": False, "predicted_m": None, "map_point": None}, None, "never_localized"),
    ({"pass": None, "status": "not_applicable"}, {"never_localized": False, "first_wrong": True}, "localized_wrong"),
])
def test_version_3_reads_a_point_localization(gate, located, want):
    """P24, version 3: a ground_share gate that holds a map point is a localization though it names no node (version 2
    would have called the first case never_localized); localized_wrong is that point beyond the radius around the true
    start; a ground_share gate with no point is never localized; a localize run's record (its first point judged at its
    own time) reads as in version 2."""
    r, reached, stuck = _scored(node=None, gate=gate)
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck, localization_record=located) == want


def test_infrastructure_comes_before_a_localization_record():
    r, reached, stuck = _scored(fc="D", ftype="SimCrashed", node=None, gate=None)
    assert failure.failure_reason(r, reached_zone=reached, stuck=stuck, localization_record={
        "never_localized": True, "first_wrong": None}) == "simulator_failure"


def test_stuck_is_little_motion_over_the_last_window():
    t = np.arange(0, 61, 1.0)
    moving = np.c_[t, t, np.zeros_like(t)]
    still = np.c_[t, np.minimum(t, 20.0), np.zeros_like(t)]
    rule = failure.StuckRule()
    assert failure.is_stuck(moving, rule) is False and failure.is_stuck(still, rule) is True
    assert failure.is_stuck(still[:10], rule) is None                    # shorter than the window
    assert failure.StuckRule.of({"body": {"limits": {"stuck": {"radius_m": 0.2}}}}) == failure.StuckRule(30.0, 0.2)


# ------------------------------------------------------------------------------------------------- statistics
def _row(n, **outcome):
    out = []
    for i in range(n):
        r = score.new_record(method="m", episode_id=f"e{i}", area="C", body="point", run_id=f"r{i}", seed=0, repeat=0,
                             setting="U", row_label="U", map_level="L1", episode_set_key="es-" + "7" * 16,
                             identity=CONFIG)
        r["outcome"].update(success=i % 2 == 0, spl=0.5, false_arrival=False, path_length_m=10.0, **outcome)
        r["cost"].update(usd_list_equiv=1.0, calls=10)
        r["integrity"]["leak_scan"] = "clean"
        r["metrics"] = {"schema": metrics.METRICS_SCHEMA, "values": {"progress": {"version": 1, "value": i / n}},
                        "failure_reason": {"version": failure.FAILURE_REASON_VERSION,
                                           "reason": None if i % 2 == 0 else "stopped_short"},
                        "goal": {}}
        out.append(r)
    return out


from test_pairing import CONFIG, _meta  # noqa: E402


def test_the_row_summary_iterates_the_registry_and_counts_failure_reasons():
    recs = _row(12)
    recs[0].pop("metrics")
    (row,) = stats.row_summaries(recs, _meta(recs))
    for m in metrics.registered():      # an optional metric (Stage 2's world metrics) only where a run recorded it
        assert (m.name in row and "not_recorded_runs" in row[m.name]) if not m.optional else m.name not in row
    assert row["success"]["interval"] == "wilson" and row["success"]["k"] == 6
    assert row["calls_per_metre"]["estimate"] == 1.0 and row["calls_per_metre"]["interval"] == "cluster bootstrap"
    assert row["progress"]["not_recorded_runs"] == 1 and row["reached_zone"]["n"] == 0
    assert row["failure_reasons"] == {"not_recorded": 1, "stopped_short": 6}


def test_a_paired_difference_reports_other_metrics_without_raising():
    a, b = _row(12), _row(12)
    pairs = {"pairs": list(zip(a, b)), "only_a": [], "only_b": [], "lost_class_d": [], "summary": {}}
    out = stats.paired_difference(pairs)
    assert out["metrics"]["success"]["mean_difference"] == 0.0
    assert out["metrics"]["reached_zone"]["interval"].startswith("none: reached_zone: 0 paired episode(s)")
    assert out["metrics"]["progress"]["n"] == 12


# ------------------------------------------------------------------------------------------------- area settings
def _manifest(tmp_path, area, block, doc=None):
    """A stand-in manifest of a MapLadder area (its schema and id, the rest left to the runner's check, which
    ``framework/runner/tests/test_area_scoring.py`` applies to a real manifest's copy)."""
    folder = tmp_path / "manifests"
    folder.mkdir(exist_ok=True)
    if doc is None:
        doc = {"schema_version": area_scoring.MANIFEST_SCHEMA, "area": area[len("area_"):],
               **({} if block is None else {"scoring": block})}
    (folder / f"{area}.json").write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return {**E.load_scorer_config(), "_manifest_dir": folder}


def test_an_area_manifest_scoring_block_comes_before_the_scorer_config(tmp_path):
    cfg = _manifest(tmp_path, "area_mlA", {"schema": area_scoring.AREA_SCORING_SCHEMA, "success_zones": "indoor"})
    assert E.success_zones("area_mlA", cfg) == {"scale": "indoor", **E.ZONE_SCALES["indoor"]}
    # the block is taken whole: its band raster and rule unpinned, and a block names no grid or sources (comparison_pins)
    assert E.comparison_unpinned("area_mlA", cfg) == ["band raster", "band raster grid", "band raster sources",
                                                      "out-of-area rule"]
    d = _dump(tmp_path / "d", _line(0, 97.5), GOAL, episode={"area": "area_mlA"})            # 1.5 m short
    rec, P = _score(d, True, scorer_config=cfg)
    assert rec["outcome"]["success_zones"]["scale"] == "indoor" and rec["outcome"]["success"] is False
    assert P["area_scoring"]["source"] == "manifest" and len(P["area_scoring"]["manifest_sha256"]) == 64
    cfg = _manifest(tmp_path, "area_mlA", None)                            # a manifest without a block: the config
    assert E.success_zones("area_mlA", cfg)["scale"] == "outdoor" and E.comparison_unpinned("area_mlA", cfg) == []
    # (the scorer config pins mlA's four since mip-code's D8 rasters; without them, its four are named)
    bare = {**cfg, **{k: {} for k in E.UNPINNED_WORDS}}
    assert E.comparison_unpinned("area_mlA", bare) == ["band raster", "band raster grid", "band raster sources",
                                                       "out-of-area rule"]
    assert area_scoring.area_settings("area_C", cfg)["source"] == "scorer_config"      # not a MapLadder area


def test_a_malformed_manifest_scoring_block_is_refused_with_its_reason(tmp_path):
    cfg = _manifest(tmp_path, "area_mlA", {"schema": area_scoring.AREA_SCORING_SCHEMA, "success_zones": "indoor",
                                           "band_raster_sha256": "abc"})
    with pytest.raises(area_scoring.AreaScoringError) as exc:
        E.success_zones("area_mlA", cfg)
    assert exc.value.code == "area_scoring.block" and "area_mlA.json" in exc.value.problem
    assert "scoring.band_raster_sha256 must be 64 hex" in exc.value.problem


@pytest.mark.parametrize("doc, what", [
    ("{not json", "not JSON"),
    ("[1, 2]", "(list)"),
    ({"schema_version": "mapnav.mapladder_area/0", "area": "mlA"}, "schema_version 'mapnav.mapladder_area/0'"),
    ({"schema_version": area_scoring.MANIFEST_SCHEMA, "area": "mlC"}, "area 'mlC'"),
])
def test_a_manifest_that_is_not_one_is_a_scoring_refusal_not_a_crash(tmp_path, doc, what):
    cfg = _manifest(tmp_path, "area_mlA", None, doc=doc if isinstance(doc, str) else doc)
    with pytest.raises(REFUSALS) as exc:
        E.success_zones("area_mlA", cfg)
    assert exc.value.code == "area_scoring.manifest" and what in exc.value.problem


def test_no_area_needs_its_zones_from_the_test_config_helper():
    assert E.success_zones("area_I", _zones_config())["scale"] == "indoor"     # the config path stays as it was


# ------------------------------------------------------------------------------------------------- through score_episode
def _score_rec(d, declared=True, *, failure_class=None, ftype=None, init_gate=None):
    rec = score.new_record(method="m", episode_id="e", area="C", body="point", run_id=d.name, seed=1, map_level="L1")
    rec["outcome"]["declared_arrival"] = declared
    if failure_class is not None:
        rec["failure_class"] = failure_class
        rec["failure"] = {"type": ftype, "problems": [], "message": "x", "trace_file": "t.log", "trace_sha256": "0" * 64}
    out, _ = E.score_episode(rec, d, purpose="diagnostic", init_gate=init_gate)
    assert score.validate(out) == []
    return out


VIA = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 50.0, "y": 20.0}, {"t": 2, "x": 100.0, "y": 0.0}]


def test_a_declared_tree_with_a_failed_init_gate_does_not_succeed(tmp_path):
    rec = _score_rec(_with_goal(tmp_path, VIA, STAGED), init_gate={"pass": False})
    assert rec["outcome"]["success"] is False and rec["metrics"]["goal"]["success"] is False
    assert _score_rec(_with_goal(tmp_path, VIA, STAGED, "ok"), init_gate={"pass": True})["outcome"]["success"] is True


def test_a_class_d_run_scores_zero_progress_over_the_trees_denominator(tmp_path):
    rec = _score_rec(_with_goal(tmp_path, VIA, STAGED), failure_class="D", ftype="SimCrashed")
    assert rec["metrics"]["values"]["progress"] == {"version": 1, "value": 0.0}
    assert (rec["metrics"]["goal"]["stages_total"], rec["metrics"]["goal"]["stages_done"]) == (2, 0)
    assert rec["metrics"]["failure_reason"]["reason"] == "simulator_failure"


def test_spawning_inside_an_avoid_region_and_leaving_it_is_not_entering_it(tmp_path):
    spec = _goal_spec({"sequence": [{"avoid": _circle(0.0, 0.0, 2.0)}, {"reach": "headline"}]})
    rec = _score_rec(_with_goal(tmp_path, _line(0, 50, 100), spec))
    assert rec["outcome"]["success"] is True and rec["metrics"]["goal"]["avoid_entered"] is False
    back = _score_rec(_with_goal(tmp_path, _line(0, 50, 1, 100), spec, "back"))           # left it, came back in
    assert back["outcome"]["success"] is False and back["metrics"]["goal"]["avoid_entered"] is True


def test_any_of_succeeds_when_any_option_does_and_reports_that_option(tmp_path):
    a, b, c = _circle(30.0, 30.0, 3.0), _circle(60.0, 30.0, 3.0), _circle(50.0, -20.0, 3.0)
    spec = _goal_spec({"any_of": [{"sequence": [{"pass": a}, {"pass": b}, {"reach": "headline"}]},
                                  {"sequence": [{"pass": c}, {"reach": "headline"}]}]})
    path = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 30.0, "y": 30.0}, {"t": 2, "x": 50.0, "y": -20.0},
            {"t": 3, "x": 100.0, "y": 0.0}]
    rec = _score_rec(_with_goal(tmp_path, path, spec))
    g = rec["metrics"]["goal"]
    assert rec["outcome"]["success"] is True and (g["option"], g["progress"], g["stages_total"]) == (1, 1.0, 2)


def test_a_successful_run_has_full_progress_even_through_a_stage_it_spawned_in():
    spec = _goal_spec({"sequence": [{"pass": _circle(0.0, 0.0, 2.0)}, {"reach": "headline"}]})
    r = _evaluate(spec, [[0, 0], [50, 0], [100, 0]])
    assert (r.success, r.progress, r.stages_done) == (True, 1.0, 2)


def test_a_failed_run_reports_its_first_option_and_its_stage_count():
    spec = _goal_spec({"any_of": [{"sequence": [{"pass": _circle(5, 5, 1)}, {"reach": "headline"}]},
                                  {"reach": "headline"}]})
    r = goals.failed_run(goals.read_goal(spec))
    assert (r.option, r.stages_total, r.progress) == (0, 2, 0.0)


@pytest.mark.parametrize("last", [{"reach": "middle"}, {"reach": _circle(100.0, 0.0, 3.0)}])
def test_an_option_must_end_in_the_headline_zone(last):
    with pytest.raises(goals.GoalSpecError) as exc:
        goals.read_goal(_goal_spec({"sequence": [{"pass": _circle(5, 5, 1)}, last]}))
    assert exc.value.code == "goal.last_stage" and '"headline"' in exc.value.fix


def test_a_run_that_skips_a_stage_and_stops_in_the_zone_missed_a_stage(tmp_path):
    rec = _score_rec(_with_goal(tmp_path, _line(0, 50, 100), STAGED))
    assert rec["outcome"]["success"] is False and rec["outcome"]["false_arrival"] is False
    assert rec["metrics"]["failure_reason"]["reason"] == "missed_stage"
    assert rec["metrics"]["goal"]["in_order"] is False


# ------------------------------------------------------------------------------------------------- registry guards
@pytest.mark.parametrize("name", ["n_runs", "end_reasons", "start_check", "condition"])
def test_a_metric_named_like_a_row_summary_key_is_refused(name):
    with pytest.raises(SpecRefused) as exc:
        metrics.register(metrics.Metric(name, 1, "mean", lambda r, t: None))
    assert exc.value.code == "metric.reserved" and name not in metrics.REGISTRY


def test_a_plug_in_metrics_values_are_stored_as_json_can_hold_them(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, "REGISTRY", dict(metrics.REGISTRY))
    metrics.register(metrics.Metric("np_int", 1, "mean", lambda r, t: np.int64(3)))
    metrics.register(metrics.Metric("np_bool", 1, "rate", lambda r, t: np.bool_(True)))
    metrics.register(metrics.Metric("nan", 1, "mean", lambda r, t: float("nan")))
    metrics.register(metrics.Metric("text", 1, "mean", lambda r, t: "x"))
    rec = _score_rec(_with_goal(tmp_path, _line(0, 100), None))
    v = rec["metrics"]["values"]
    assert (v["np_int"]["value"], v["np_bool"]["value"], v["nan"]["value"], v["text"]["value"]) == (3.0, True, None,
                                                                                                    None)
    json.dumps(rec, allow_nan=False)


# ------------------------------------------------------------------------------------------------- scorer identity
def test_the_scorer_identity_covers_every_scorer_module():
    """Every module of the score package a scorer module imports is in ``SCORER_FILES``, and a change to any one of
    them (here goals.py) changes the identity ``pairing.like_key`` compares."""
    import re
    here = Path(E.__file__).parent
    for name in E.SCORER_FILES:
        for dep in re.findall(r"^\s*from \.(\w+) import|^\s*from \. import (\w+)", (here / name).read_text(), re.M):
            mod = (dep[0] or dep[1]) + ".py"
            assert mod in E.SCORER_FILES, f"{name} imports {mod}, which the scorer identity does not cover"
    files = E.scorer_files()
    assert set(files) == {f"mapnav_eval/score/{n}" for n in E.SCORER_FILES}
    meta = {**_meta_one(), "sha256": E.scorer_sha256(files)}
    mutated = {**meta, "sha256": E.scorer_sha256({**files, "mapnav_eval/score/goals.py": "0" * 64})}
    assert score.like_key(meta) != score.like_key(mutated)
    assert E.scoring_meta({})["sha256"] == E.scorer_sha256(files) and E.SCORER_VERSION == "mapnav-score-8"


def test_an_installed_metric_plugin_enters_the_scoring_meta_and_its_version_the_scorer_identity(tmp_path, monkeypatch):
    """A ``map2world.metrics`` plug-in scores too: its {name, distribution, version, sha256} is in the scoring meta
    (``metric_plugins``) and in the sha256 ``pairing.like_key`` compares, so two versions never pair; without one the
    meta keeps its bytes."""
    import sys
    from mapnav_eval.testing import fake_distribution
    plain = E.scoring_meta({})
    assert "metric_plugins" not in plain
    monkeypatch.setattr(metrics, "REGISTRY", dict(metrics.REGISTRY))
    metas = []
    for version, value in (("1.0", 3.0), ("1.1", 4.0)):
        site = tmp_path / version
        site.mkdir()
        (site / "toy_metric_mod.py").write_text(f"from mapnav_eval.score.metrics import Metric\n"
                                                f"METRIC = Metric('toy_turns', 1, 'mean', lambda r, t: {value})\n")
        fake_distribution(site, "toy-metric", version,
                          entry_points={"map2world.metrics": {"toy_turns": "toy_metric_mod:METRIC"}})
        monkeypatch.setattr(metrics._PLUGINS, "installed", None)
        monkeypatch.setattr(metrics, "REGISTRY", {k: v for k, v in metrics.REGISTRY.items() if k != "toy_turns"})
        monkeypatch.delitem(sys.modules, "toy_metric_mod", raising=False)
        monkeypatch.syspath_prepend(str(site))
        metas.append(E.scoring_meta({}))
    [entry] = metas[0]["metric_plugins"]
    assert (entry["name"], entry["distribution"], entry["version"]) == ("toy_turns", "toy-metric", "1.0")
    assert metas[0]["files"] == plain["files"]
    assert len({plain["sha256"], metas[0]["sha256"], metas[1]["sha256"]}) == 3
    keys = {json.dumps(score.like_key({**_meta_one(), "sha256": m["sha256"]}), sort_keys=True) for m in (plain, *metas)}
    assert len(keys) == 3


def _meta_one():
    return {"scorer": E.SCORER_VERSION, "harness": {"tag": "t", "commit": "c"}, "params": {"scene": {}}}


# ------------------------------------------------------------------------------------------------- old schema
def test_a_mapnav_episode_5_record_reads_as_the_current_schema_and_still_pairs(tmp_path):
    old = score.new_record(method="m", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=0,
                           map_level="L1")
    old["schema_version"] = "mapnav-episode-5"
    assert score.validate(old) == [] and score.unpairable_reason(old) is None
    assert score.upgrade(old)["schema_version"] == score.SCHEMA_VERSION == "mapnav-episode-6"
    with_block = {**old, "metrics": {"schema": metrics.METRICS_SCHEMA}}
    assert any("schema_version" in e for e in score.validate(with_block))       # mapnav-episode-5 had no block
    old["outcome"]["declared_arrival"] = True
    rec, _ = E.score_episode(old, _with_goal(tmp_path, _line(0, 100), None), purpose="diagnostic")
    assert rec["schema_version"] == "mapnav-episode-6" and score.validate(rec) == []


# ------------------------------------------------------------------------------------------------- rescore
def test_a_rescore_keeps_the_old_values_beside_the_new(tmp_path):
    from mapnav_eval.score.cli import META_FILE, RECORD_FILE, score_inputs
    from test_score_cli import _inputs
    p = _inputs(tmp_path)
    first = score_inputs(p)
    assert "previous" not in first["metrics"]
    old = copy.deepcopy(first)                       # as an older scorer wrote it: other versions, another success
    old["metrics"]["values"]["progress"]["version"] = 0
    old["metrics"]["values"]["retired_metric"] = {"version": 2, "value": 0.25}
    old["metrics"]["failure_reason"]["version"] = 0
    old["outcome"]["success"] = not first["outcome"]["success"]
    (p.parent / RECORD_FILE).write_text(json.dumps(old))
    sha = json.loads((p.parent / META_FILE).read_text())["sha256"]
    again = score_inputs(p)
    prev = again["metrics"]["previous"]
    assert prev == {"failure_reason@0": first["metrics"]["failure_reason"]["reason"],
                    f"outcome.success@{sha[:12]}": old["outcome"]["success"],
                    "progress@0": first["metrics"]["values"]["progress"]["value"], "retired_metric@2": 0.25}
    assert again["outcome"] == first["outcome"] and score.validate(again) == []
    third = score_inputs(p)                          # the history stays through later rescores
    assert third["metrics"]["previous"] == prev


def test_a_row_of_two_start_check_rules_is_refused_never_pooled():
    """P24: an old record keeps nearest_nodes, a new one ground_share; a row (row_summaries) or a comparison
    (pair_records) whose records were judged by both is refused, naming each rule; records whose gate names no rule
    (a given start) join either."""
    recs = _row(12)
    for i, r in enumerate(recs):
        r["localization"]["initial"] = {"committed_node": None, "gate": {
            "pass": True, "rule": "ground_share" if i < 6 else "nearest_nodes", "setting": "U", "given": False}}
    with pytest.raises(score.RowIdentityRefused, match=r"mixes start checks judged by 2 rules or shares: ground_share at 0.2 in "
                                                       r"6 run\(s\) .*; nearest_nodes at 0.2 in 6 run\(s\)"):
        stats.row_summaries(recs, _meta(recs))
    for r in recs[6:]:
        r["localization"]["initial"]["gate"] = {"pass": True, "setting": "K", "given": True}
    assert stats.row_summaries(recs, _meta(recs))[0]["n_runs"] == 12
    assert score.row_identity.record_start_check_rule(recs[0]) == "ground_share"
    assert score.row_identity.record_start_check_rule(recs[6]) is None
    recs[6]["localization"]["initial"]["gate"] = {"pass": False, "rule": "nearest_nodes", "setting": "U",
                                                  "reason": score.NEVER_LOCALIZED_REASON}
    assert score.row_identity.record_start_check_rule(recs[6]) is None       # never localized: judged by neither
    assert stats.row_summaries(recs, _meta(recs))[0]["n_runs"] == 12


def test_localizing_runs_of_the_two_eras_never_pool():
    """P24 review: a localizing run (fw-19) has a not-applicable gate, yet its first_wrong and failure reason were
    node-judged before P24 and ground_share-judged after: check_record_row reads the rule its localizations met (the
    gate's localizations_judged_by; an older record holds none: node, unless it never localized), so the two eras are
    refused in one row; a run that never localized joins either."""
    from mapnav_eval.score import LOCALIZING_REASON, check_record_row
    recs = _row(4)
    na = {"pass": None, "status": "not_applicable", "reason": LOCALIZING_REASON, "setting": "U", "given": False}
    for i, r in enumerate(recs):
        r["localization"]["initial"] = {"committed_node": None, "gate": dict(na)}
        if i < 2:
            r["localization"]["initial"]["gate"]["localizations_judged_by"] = "ground_share"
    assert [score.record_start_check_rule(r) for r in recs] == ["ground_share", "ground_share", "node", "node"]
    with pytest.raises(score.RowIdentityRefused, match="ground_share at 0.2 in 2 run.*node in 2 run"):
        check_record_row(recs, _meta(recs))
    for r in recs[2:]:                       # the old ones never localized: they join either
        r["metrics"]["failure_reason"] = {"version": 2, "reason": "never_localized"}
    check_record_row(recs, _meta(recs))
    recs[2]["localization"]["initial"]["gate"]["localizations_judged_by"] = None      # a new one judged nothing
    assert score.record_start_check_rule(recs[2]) is None
    unjudged = {"pass": None, "status": "unjudged", "rule": "nearest_nodes", "setting": "U", "reason": "no table"}
    recs[3]["localization"]["initial"]["gate"] = unjudged
    assert score.record_start_check_rule(recs[3]) is None


def test_records_judged_at_two_shares_never_pool():
    """P25: a ground_share record of P24 (share 0.2) and a new one (0.05) are refused in one row and in one comparison
    (row_summaries, check_record_row), naming each share; a P24 gate that records no share reads as 0.2; a localizing
    run judged by ground_share carries its share beside localizations_judged_by (a P24 one holds none: 0.2); records of
    one share pool as before."""
    from mapnav_eval.score import LOCALIZING_REASON, check_record_row
    recs = _row(4)
    for i, r in enumerate(recs):
        r["localization"]["initial"] = {"committed_node": None, "gate": {
            "pass": True, "rule": "ground_share", "share": 0.05 if i < 2 else 0.2, "setting": "U", "given": False}}
    assert [score.record_start_check_share(r) for r in recs] == [0.05, 0.05, 0.2, 0.2]
    with pytest.raises(score.RowIdentityRefused, match=r"ground_share at 0.05 in 2 run.*ground_share at 0.2 in 2 run"):
        stats.row_summaries(recs, _meta(recs))
    with pytest.raises(score.RowIdentityRefused, match="rules or shares"):
        check_record_row(recs, _meta(recs))
    del recs[2]["localization"]["initial"]["gate"]["share"]
    assert score.record_start_check_share(recs[2]) == 0.2
    for r in recs[2:]:
        r["localization"]["initial"]["gate"]["share"] = 0.05
    assert stats.row_summaries(recs, _meta(recs))[0]["n_runs"] == 4
    na = {"pass": None, "status": "not_applicable", "reason": LOCALIZING_REASON, "setting": "U", "given": False,
          "localizations_judged_by": "ground_share"}
    recs[0]["localization"]["initial"]["gate"] = {**na, "localizations_share": 0.05}
    recs[1]["localization"]["initial"]["gate"] = dict(na)
    assert [score.record_start_check_share(r) for r in recs[:2]] == [0.05, 0.2]
    with pytest.raises(score.RowIdentityRefused, match="ground_share at 0.05 in 3 run.*ground_share at 0.2 in 1 run"):
        check_record_row(recs, _meta(recs))
    old = {"pass": True, "rule": "nearest_nodes", "share": 0.2, "setting": "U", "given": False}
    recs[1]["localization"]["initial"]["gate"] = old
    assert score.record_start_check_share(recs[1]) == 0.2
    with pytest.raises(score.RowIdentityRefused, match="nearest_nodes at 0.2 in 1 run"):
        check_record_row(recs, _meta(recs))
