"""How a failed run's walk failed (``score.failure.nav_failure_mode``, Stage 2 Phase 0): one mode per run, read off the
true trace beside the failure reason, whose rules it leaves unchanged. A run whose reason is ``never_localized`` (the
method never said where it was, as nearly every P40 trip under setting U) still says what its walk did. Each rule, the
order the rules apply in, the passes over the ground a loop is read from, the end inside a closed corridor, the
metrics block, the record's schema, a rescore and the row summary. Synthetic records and traces, CPU only."""
import copy
import json

import numpy as np
import pytest

from mapnav_eval import score
from mapnav_eval.score import closure as C
from mapnav_eval.score import failure, metrics, stats
from test_closure_metrics import WORLD
from test_score import GOAL, _dump, _score

U = 2.0                                             # the outer success zone of an indoor area (O25)


def _rec(**kw):
    """A scored record under setting U (default: a failed run that stopped, localized right at the start)."""
    r = score.new_record(method="m", episode_id="e", run_id="r", seed=1, setting=kw.pop("setting", "U"))
    r["outcome"].update(success=kw.pop("success", False), declared_arrival=kw.pop("declared", False),
                        end_reason=kw.pop("end", "stopped"))
    r["localization"]["initial"] = {"committed_node": kw.pop("node", "N1"), "gate": kw.pop("gate", {"pass": True})}
    r["failure_class"] = kw.pop("fc", None)
    r["failure"] = {"type": kw.pop("ftype")} if "ftype" in kw else None
    assert not kw, kw
    return r


def _walk(*xs, y=0.5, dt=1.0):
    """Trace rows (t, x, y, yaw) along a line, one second apart."""
    return np.array([[i * dt, float(x), y, 0.0] for i, x in enumerate(xs)], float)


STRAIGHT = _walk(*range(0, 11))                       # 10 m on, never over its own ground
LOOP = _walk(*range(0, 7), *range(5, -1, -1), *range(1, 7), *range(5, -1, -1))     # 4 passes over 6 m: 24 m walked
NEVER_LOCALIZED = {"node": None, "gate": {"pass": False, "predicted_m": None, "map_point": None}}
LOCALIZED_WRONG = {"node": "N7", "gate": {"pass": False, "predicted_m": 25.0, "map_point": [0.4, 0.6]}}


def _mode(rec, d, *, traj=STRAIGHT, stuck=False, trapped=None, located=None):
    got = failure.nav_failure_mode(rec, path_d=np.array(d, float), near_m=U, traj=traj, stuck=stuck,
                                   trapped=trapped, localization_record=located)
    if got is not None:
        assert got["mode"] in failure.NAV_FAILURE_MODES
    return got


# ------------------------------------------------------------------------------------------------- every rule
@pytest.mark.parametrize("rec", [
    _rec(success=True),
    _rec(fc="D", ftype="SimCrashed"),
    _rec(fc="D", ftype="ProviderUnavailable"),
    _rec(end="provider_failed"),
    _rec(end="simulator_failed"),
    _rec(fc="C", end="watchdog_stall"),
], ids=["success", "class D", "provider", "provider_failed", "simulator_failed", "method error"])
def test_a_run_with_no_walk_to_classify_has_no_mode(rec):
    assert _mode(rec, [20.0, 1.0, 30.0], stuck=True, trapped=True) is None


def test_a_spawn_whose_distance_to_the_goal_is_unknown_has_no_mode():
    assert _mode(_rec(), [np.inf, 3.0, 1.0]) is None


CASES = [
    # 1. came within U of the goal: walked past it, or stopped short of it
    ("near: walked past", _rec(), [20.0, 0.0, 6.0], {}, "goal_miss_near"),
    ("near: stopped short", _rec(declared=True), [20.0, 10.0, 1.8], {}, "goal_miss_near"),
    # 2. ended in a closed corridor
    ("trapped", _rec(end="budget:walk_m"), [20.0, 12.0, 9.0], {"trapped": True, "stuck": True}, "dead_end_trap"),
    # 3. wrong where it said it started, or never closer than U to the goal than its spawn
    ("set off the wrong way", _rec(), [20.0, 22.0, 30.0], {}, "start_localization_fail"),
    ("less than U closer", _rec(), [20.0, 18.5, 19.0], {}, "start_localization_fail"),
    ("never set off", _rec(), [20.0, 20.0], {"traj": None}, "start_localization_fail"),
    ("localized wrong", _rec(**LOCALIZED_WRONG), [20.0, 10.0, 6.0], {}, "start_localization_fail"),
    ("first localization wrong", _rec(node=None, gate={"pass": None, "status": "not_applicable"}),
     [20.0, 10.0, 6.0], {"located": {"never_localized": False, "first_wrong": True}}, "start_localization_fail"),
    # 4. stuck at the end, the rescue limit, or over its own ground
    ("stuck", _rec(end="budget:sim_time"), [20.0, 10.0, 8.0], {"stuck": True}, "stalled_loop"),
    ("rescue limit", _rec(end="rescue_limit"), [20.0, 10.0, 8.0], {}, "stalled_loop"),
    ("looping", _rec(end="budget:walk_m"), [20.0, 10.0, 9.0], {"traj": LOOP}, "stalled_loop"),
    # 5. ended U or more farther than its closest approach
    ("turned away", _rec(), [20.0, 6.0, 9.0, 14.0], {}, "wrong_branch"),
    ("left the area", _rec(end="out_of_area"), [20.0, 6.0, 40.0], {}, "wrong_branch"),
    # 6. a budget ended it on its way
    ("walk cap", _rec(end="budget:walk_m"), [20.0, 10.0, 6.0], {}, "budget_exhausted"),
    ("execution budget", _rec(end="execution_budget"), [20.0, 10.0, 6.0], {}, "budget_exhausted"),
    ("session full", _rec(end="session_full"), [20.0, 10.0, 6.0], {}, "budget_exhausted"),
    ("wall timeout", _rec(fc="C", end="wall_timeout"), [20.0, 10.0, 6.0], {}, "budget_exhausted"),
    # 7. none of these: it stopped on its way
    ("declared short", _rec(declared=True), [20.0, 10.0, 6.0], {}, "stopped_en_route"),
    ("gave up", _rec(end="session_ended"), [20.0, 10.0, 6.0], {}, "stopped_en_route"),
    ("left the area on its way", _rec(end="out_of_area"), [20.0, 10.0, 7.0], {}, "stopped_en_route"),
]


@pytest.mark.parametrize("name, rec, d, kw, want", CASES,
                         ids=[c[0].replace(": ", "-").replace(" ", "_") for c in CASES])
def test_each_navigation_failure_mode_rule(name, rec, d, kw, want):
    got = _mode(rec, d, **kw)
    assert got["mode"] == want, (name, got)


def test_the_rules_apply_in_their_order():
    """One run that meets every rule; taking away the first rule's ground leaves the next one's."""
    d = [20.0, 1.5, 30.0]
    kw = {"stuck": True, "trapped": True}
    assert _mode(_rec(end="budget:walk_m", **LOCALIZED_WRONG), d, **kw)["mode"] == "goal_miss_near"
    d = [20.0, 8.0, 30.0]
    assert _mode(_rec(end="budget:walk_m", **LOCALIZED_WRONG), d, **kw)["mode"] == "dead_end_trap"
    kw["trapped"] = False
    assert _mode(_rec(end="budget:walk_m", **LOCALIZED_WRONG), d, **kw)["mode"] == "start_localization_fail"
    assert _mode(_rec(end="budget:walk_m"), d, **kw)["mode"] == "stalled_loop"
    kw["stuck"] = False
    assert _mode(_rec(end="budget:walk_m"), d, **kw)["mode"] == "wrong_branch"
    assert _mode(_rec(end="budget:walk_m"), [20.0, 8.0, 9.0], **kw)["mode"] == "budget_exhausted"
    assert _mode(_rec(end="stopped"), [20.0, 8.0, 9.0], **kw)["mode"] == "stopped_en_route"


def test_a_never_localized_run_is_classified_by_its_walk_and_its_reason_is_unchanged():
    """The masking the mode removes: under setting U, a start check failed for want of any localization gives the
    reason ``never_localized`` whatever the walk did; the mode says what it did (never ``start_localization_fail``
    for the silence alone)."""
    for d, kw, want in (([20.0, 10.0, 1.0], {}, "goal_miss_near"),
                        ([20.0, 12.0, 9.0], {"trapped": True}, "dead_end_trap"),
                        ([20.0, 10.0, 9.0], {"traj": LOOP}, "stalled_loop"),
                        ([20.0, 6.0, 14.0], {}, "wrong_branch"),
                        ([20.0, 10.0, 6.0], {}, "stopped_en_route")):
        rec = _rec(**NEVER_LOCALIZED)
        assert failure.failure_reason(rec, reached_zone=False, stuck=False) == "never_localized"
        got = _mode(rec, d, **kw)
        assert got["mode"] == want and got["evidence"]["start_check_failed"] is False


def test_the_evidence_names_what_the_mode_was_read_from():
    got = _mode(_rec(end="budget:walk_m"), [20.0, 10.0, np.inf, 9.0], traj=LOOP, stuck=None, trapped=False)
    assert got == {"mode": "stalled_loop", "evidence": {
        "near_m": U, "start_m": 20.0, "best_m": 9.0, "end_m": 9.0, "walked_m": 24.0, "passes": round(24.0 / 7.0, 3),
        "stuck": None, "trapped": False, "start_check_failed": False}}        # 4 passes over 6 m: 7 squares
    assert _mode(_rec(), [20.0, 10.0, np.inf], traj=None)["evidence"]["end_m"] is None     # an end with no distance
    assert failure.NAV_FAILURE_MODE_VERSION == 1 and failure.FAILURE_REASON_VERSION == 5


# ------------------------------------------------------------------------------------------------- the passes
def test_the_passes_over_the_ground_count_how_often_the_walk_went_over_it():
    one, walked = failure.ground_passes(STRAIGHT)
    assert walked == 10.0 and one == pytest.approx(10.0 / 11.0)            # 11 squares of 1 m crossed
    back, walked = failure.ground_passes(_walk(*range(0, 11), *range(9, -1, -1)))
    assert walked == 20.0 and back == pytest.approx(20.0 / 11.0) and back < failure.LOOP_PASSES
    many, walked = failure.ground_passes(LOOP)
    assert walked == 24.0 and many == pytest.approx(24.0 / 7.0) and many >= failure.LOOP_PASSES
    sparse, walked = failure.ground_passes(_walk(0, 10))                     # one long segment: sampled along it
    assert walked == 10.0 and sparse == pytest.approx(one)


def test_a_rescue_s_jump_is_not_walked_and_a_trace_that_walked_nothing_has_no_passes():
    jump = np.array([[0, 0.0, 0.5, 0], [1, 5.0, 0.5, 0], [1, 50.0, 0.5, 0], [2, 52.0, 0.5, 0]], float)
    passes, walked = failure.ground_passes(jump)
    assert walked == 7.0 and passes == pytest.approx(7.0 / 9.0)               # 6 + 3 squares, the jump left out
    assert failure.ground_passes(None) == (None, 0.0)
    assert failure.ground_passes(_walk(3)) == (None, 0.0)
    assert failure.ground_passes(_walk(3, 3, 3)) == (None, 0.0)              # standing: nothing walked


def test_a_loop_needs_its_passes_and_its_walk():
    pacing = _walk(0, 2, 0, 2, 0, 2, 0)                                      # 12 m over 3 squares: 4 passes
    passes, walked = failure.ground_passes(pacing)
    assert passes == 4.0 and walked == 12.0
    assert _mode(_rec(end="budget:walk_m"), [20.0, 10.0, 9.0], traj=pacing)["mode"] == "stalled_loop"
    short = _walk(0, 1, 0, 1, 0, 1, 0)                                       # 6 m over 2 squares: 3 passes, too short
    passes, walked = failure.ground_passes(short)
    assert passes == 3.0 and walked == 6.0 < failure.LOOP_MIN_WALK_M
    assert _mode(_rec(end="budget:walk_m"), [20.0, 10.0, 9.0], traj=short)["mode"] == "budget_exhausted"


# ------------------------------------------------------------------------------------------------- a closed corridor
@pytest.mark.parametrize("xy, want", [
    ((5.0, 0.0), True),            # 5 m into the west corridor
    ((15.0, 0.9), True),           # 5 m into the east one (its mouth at x 20), inside its 1 m half width
    ((0.3, 0.0), False),           # at the mouth: less than ENTRY_DEPTH_M in
    ((5.0, 1.5), False),           # beside the band
    ((25.0, 0.0), False),          # outside both
])
def test_a_run_ends_in_a_closed_corridor_only_inside_its_band(xy, want):
    assert C.ended_in_corridor({"world_rung": WORLD}, xy) is want           # the corridors WEST and EAST
    assert C.ended_in_corridor({}, xy) is None                               # W0: no geometry


# ------------------------------------------------------------------------------------------------- scored records
def test_a_scored_record_carries_its_mode_beside_its_unchanged_reason_and_validates(tmp_path):
    traj = [{"t": i, "x": float(x), "y": 0.0} for i, x in enumerate((0, 20, 40.5, 46))]    # through the goal, on
    rec, _ = _score(_dump(tmp_path / "past", traj, GOAL), False)
    block = rec["metrics"]
    assert block["failure_reason"] == {"version": failure.FAILURE_REASON_VERSION, "reason": "walked_past_goal"}
    nav = block["nav_failure_mode"]
    assert nav["version"] == failure.NAV_FAILURE_MODE_VERSION and nav["mode"] == "goal_miss_near"
    assert nav["evidence"]["near_m"] == rec["outcome"]["success_zones"]["outer_m"] and nav["evidence"]["best_m"] == 0.0
    assert nav["evidence"]["trapped"] is None                                # W0: no closure geometry
    assert score.validate(rec) == []
    won, _ = _score(_dump(tmp_path / "won", traj[:3], GOAL), True)
    assert won["outcome"]["success"] is True
    assert won["metrics"]["nav_failure_mode"] == {"version": failure.NAV_FAILURE_MODE_VERSION, "mode": None,
                                                  "evidence": None}
    assert score.validate(won) == []


def test_a_closure_world_run_that_ends_in_its_dead_end_is_trapped(tmp_path):
    traj = [{"t": i, "x": float(x), "y": 0.0} for i, x in enumerate((-5, 0, 3, 6, 6, 6))]
    rec, _ = _score(_dump(tmp_path / "trap", traj, GOAL, world_rung=WORLD), False)
    nav = rec["metrics"]["nav_failure_mode"]
    assert nav["mode"] == "dead_end_trap" and nav["evidence"]["trapped"] is True
    assert rec["metrics"]["values"]["turnaround_depth_m"]["value"] == 6.0
    assert score.validate(rec) == []


def test_the_schema_holds_the_modes_and_refuses_a_malformed_block(tmp_path):
    from mapnav_eval.score import record as R
    schema = json.loads(R.SCHEMA_PATH.read_text())
    entry = schema["properties"]["metrics"]["properties"]["nav_failure_mode"]
    assert entry["properties"]["mode"]["enum"] == [None, *failure.NAV_FAILURE_MODES]
    rec, _ = _score(_dump(tmp_path / "s", [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 20.0, "y": 0.0}], GOAL), False)
    for change in ({"mode": "flew_away"}, {"version": 0}, {"evidence": {"near_m": 2.0}}, {"extra": 1}):
        bad = copy.deepcopy(rec)
        bad["metrics"]["nav_failure_mode"].update(change)
        assert any("metrics/nav_failure_mode" in e for e in score.validate(bad)), change


def test_a_rescore_keeps_a_mode_of_another_version_beside_the_new_one(tmp_path):
    rec, _ = _score(_dump(tmp_path / "r", [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 20.0, "y": 0.0}], GOAL), False)
    prior = copy.deepcopy(rec)
    prior["metrics"]["nav_failure_mode"] = {"version": 0, "mode": "lost", "evidence": None}
    block = metrics.with_previous(rec["metrics"], rec, prior, None)
    assert block["previous"]["nav_failure_mode@0"] == "lost"
    assert "previous" not in metrics.with_previous(rec["metrics"], rec, copy.deepcopy(rec), None)


# ------------------------------------------------------------------------------------------------- the row summary
def test_the_row_summary_counts_the_modes_only_where_a_run_recorded_one():
    from test_metrics import _meta, _row
    recs = _row(8)
    (old,) = stats.row_summaries(recs, _meta(recs))
    assert "nav_failure_modes" not in old                                    # scored before them: as before
    assert stats.nav_failure_mode_counts(recs) is None
    for i, r in enumerate(recs):
        if i % 2 and i != 7:                                                 # the failed runs but the last
            r["metrics"]["nav_failure_mode"] = {"version": failure.NAV_FAILURE_MODE_VERSION,
                                                "mode": "dead_end_trap" if i < 5 else "goal_miss_near",
                                                "evidence": None}
        elif i % 2 == 0:                                                     # a success: no mode
            r["metrics"]["nav_failure_mode"] = {"version": failure.NAV_FAILURE_MODE_VERSION, "mode": None,
                                                "evidence": None}
    (row,) = stats.row_summaries(recs, _meta(recs))
    assert row["nav_failure_modes"] == {"dead_end_trap": 2, "goal_miss_near": 1, "not_recorded": 1}
    assert row["failure_reasons"] == old["failure_reasons"]                  # the reasons' counts unchanged
    assert "nav_failure_modes" in metrics.RESERVED_NAMES
