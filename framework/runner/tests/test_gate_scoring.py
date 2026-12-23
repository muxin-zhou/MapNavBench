"""The init gate (U), the given start pose (K), the not-applicable start check of a map-free harness in U, scoring
and the episode status."""
import json
from pathlib import Path

import pytest

from mapnav_runner import gate, scoring

GOLDEN = json.loads((Path(__file__).parent / "data" / "design_contract.json").read_text())
EDGES = [["a", "b"], ["b", "c"], ["c", "d"], ["x", "y"]]
# The level's node table: a to d 10 m apart, the pair x-y apart from them, four nodes far off: ten nodes, two allowed.
NODES_WORLD = {"edges": EDGES, "nodes": {**{n: {"x": 10.0 * i, "y": 0.0} for i, n in enumerate("abcd")},
                                         "x": {"x": 100.0, "y": 0.0}, "y": {"x": 110.0, "y": 0.0},
                                         **{f"far{i}": {"x": 1000.0 + 10.0 * i, "y": 0.0} for i in range(4)}}}
START = (18.0, 0.0)          # c 2 m and b 8 m away (the two allowed), d 12 m, a 18 m, x 82 m


def _decision(*regions):
    return {"kind": "stop_decision", "seq": 7, "stop_id": 3, "data": {
        "loc_index": 0, "trigger": "start",
        "decision": {"localize": [{"region": r, "rank": i + 1} for i, r in enumerate(regions)]}}}


def test_hops_and_regions():
    assert gate.hops(EDGES, "a", "d") == 3 and gate.hops(EDGES, "a", "a") == 0
    assert gate.hops(EDGES, "a", "x") is None and gate.hops(EDGES, "a", "nowhere") is None
    assert gate.leading_region({"localize": [{"region": "c", "rank": 2}, {"region": "b", "rank": 1}]}) == "b"
    assert gate.leading_region({"localize": []}) is None


def test_first_localization_skips_fallbacks():
    fallback = {"kind": "stop_decision", "data": {"decision": {"localize": []}}}
    events = [{"kind": "trip_start"}, fallback, _decision("b")]
    assert gate.first_localization(events) is events[2]
    assert gate.first_localization([fallback]) is None


@pytest.mark.parametrize("region,hops,metres,ok", [("c", 0, 2.0, True), ("b", 1, 8.0, True), ("d", 1, 12.0, False),
                                                   ("x", None, 82.0, False), ("nowhere", None, None, False)])
def test_the_live_gate_passes_one_of_the_nodes_nearest_the_true_start(region, hops, metres, ok):
    """The start check (owner decision O21): the named node must be one of the nodes nearest the settled true start,
    two of these ten; the hop count to the true start node is only recorded (d, one hop away, fails), and a node the
    table does not hold fails."""
    v = gate.gate_verdict(_decision(region), START, NODES_WORLD)
    assert (v["hops"], v["predicted_m"], v["pass"], v["setting"], v["gate_stop_id"], v["trigger"]) == (
        hops, metres, ok, "U", 3, "start")
    assert (v["rule"], v["share"], v["nodes"], v["allowed_nodes"], v["radius_m"], v["true_start_node"]) == (
        "nearest_nodes", 0.2, 10, 2, 8.0, "c")


def test_every_scoring_gate_has_the_keys_of_its_rule():
    """The scorer's gate: the live verdict's start check with the keys of the rule it was judged by (an old record's
    nearest_nodes keys exactly as before P24), or the old keys left null (a given start, a map-free harness), and a
    setting-U method that never localized fails under the rule it never met (P24: ground_share)."""
    live = scoring.scoring_gate(gate.gate_verdict(_decision("b"), START, NODES_WORLD), "U")
    shapes = [scoring.scoring_gate(g, s) for g, s in ((gate.k_gate(), "K"), (gate.not_applicable_gate(), "U"),
                                                       (None, "U"))]
    assert all(set(gate.START_CHECK_KEYS) <= set(g) for g in [live, *shapes[:2]])
    assert list(live) == ["pass", *gate.START_CHECK_KEYS, "setting", "given"]
    assert (live["pass"], live["radius_m"], live["given"]) == (True, 8.0, False)
    assert shapes[0]["radius_m"] is None and shapes[0]["given"] is True
    assert set(gate.GROUND_SHARE_KEYS) <= set(shapes[2])
    assert (shapes[2]["pass"], shapes[2]["rule"], shapes[2]["share"]) == (False, "ground_share", 0.05)     # P25
    point = scoring.scoring_gate(gate.gate_verdict(_point(0.5, 1.0), (50.0, 0.0), None, LINE_JUDGE), "U")
    assert list(point) == ["pass", *gate.GROUND_SHARE_KEYS, "setting", "given"]
    assert (point["rule"], point["r_m"], point["predicted_m"], point["map_point"]) == ("ground_share", 10.0, 0.0,
                                                                                      [0.5, 1.0])


# ----- ground_share (P24): a localization is a point on the map ---------------------------------------------------------
def _line_judge():
    """A level whose map is 100 x 10 px at 1 m per px (x right, y up from the bottom-left), over a G* of one straight
    100 m walkway along y = 0: the radius holding 0.2 of it around (50, 0) is 10 m. Judged at P24's share 0.2 (the
    tests of P24's verdicts keep their numbers); P25's 0.05: ``LINE_JUDGE_005``."""
    from mapnav_eval.score import GroundShare, load_eval_warp, walkway_segments
    warp = load_eval_warp({"type": "similarity", "map_size_px": [100, 10], "world_frame": "isaac",
                           "params": {"s": 1.0, "theta_deg": 0.0, "px0": [0.0, 10.0], "w0": [0.0, 0.0]}})
    gstar = {"nodes": [], "edges": [{"id": "e", "polyline": [[0.0, 0.0], [100.0, 0.0]]}]}
    return GroundShare(walkway_segments(gstar), warp, None, 0.2)


LINE_JUDGE = _line_judge()
LINE_JUDGE_005 = type(LINE_JUDGE)(LINE_JUDGE.segments, LINE_JUDGE.warp)      # the default share: P25's 0.05


def _point(fx, fy, *, node=None, seq=9, t_s=0.0):
    """A counted localization row of mapnav.events/1 with a map point (and a node only when given)."""
    return {"schema_version": "mapnav.events/1", "seq": seq, "kind": "localization",
            "data": {"source": "localize", "counted": True, "node": node, "facing": None, "hypotheses": None,
                     "trigger": "start", "loc_index": 0, "t_s": t_s, "fallback": None, "map_point": [fx, fy]}}


@pytest.mark.parametrize("fy_point,metres,ok", [((0.55, 1.0), 5.0, True), ((0.5, 0.1), 9.0, True),
                                                ((0.62, 1.0), 12.0, False), ((0.5, 0.5), 5.0, True)])
def test_the_live_gate_places_a_map_point_and_passes_it_within_the_ground_share_radius(fy_point, metres, ok):
    """P24's start check: the first localization's map point, placed through the level's warp, passes within the radius
    holding the share of G* around the settled true start (10 m here), whatever node it names or none; the verdict
    records the rule, the share, the radii, the floor (none stated), the distance and the point."""
    v = gate.gate_verdict(_point(*fy_point), (50.0, 0.0), None, LINE_JUDGE)
    assert (v["rule"], v["share"], v["share_radius_m"], v["warp_floor_m"], v["r_m"]) == ("ground_share", 0.2, 10.0,
                                                                                          None, 10.0)
    assert (v["predicted_m"], v["pass"], v["map_point"], v["predicted_node"], v["hops"]) == (metres, ok,
                                                                                            list(fy_point), None, None)
    assert gate.first_localization([{"kind": "trip_start"}, _point(*fy_point)])["seq"] == 9


def test_a_point_gate_keeps_a_named_node_only_as_a_diagnostic():
    """A row with a map point and a node is judged by its point; the node, where the level's node table is held, is
    only recorded with its hops (here the far node x: the point still passes)."""
    v = gate.gate_verdict(_point(0.19, 1.0, node="x"), (18.0, 0.0), NODES_WORLD, LINE_JUDGE)
    assert (v["rule"], v["pass"], v["predicted_node"], v["true_start_node"], v["hops"]) == ("ground_share", True, "x",
                                                                                            "c", None)


def test_a_malformed_map_point_fails_the_gate_as_the_method_s_own_answer():
    """A map point that is not two fractions in [0, 1] is the method's answer and fails, saying why."""
    bad = _point(0.5, 0.5)
    bad["data"]["map_point"] = [0.5, 1.5]
    v = gate.gate_verdict(bad, (50.0, 0.0), None, LINE_JUDGE)
    assert v["pass"] is False and "map_point must be" in v["reason"] and not gate.is_unjudged(v)


def test_what_the_evaluation_side_lacks_leaves_the_gate_unjudged_never_failed(tmp_path):
    """P24 review: a node named with no point on a level built with its map alone (no node table), or a map point with
    no ground_share judge, is the evaluation side's lack: the gate is unjudged (pass null, its reason), the method is
    not stopped or failed (status COMPLETED, start check "unjudged"), and the scored record counts it toward neither
    start_check_passed nor localized_wrong, its success columns null (not recorded)."""
    from mapnav_eval.score import registered_metrics
    for v in (gate.gate_verdict(_decision("b"), START, None, LINE_JUDGE),
              gate.gate_verdict(_point(0.5, 0.5), (50.0, 0.0), None, None)):
        assert v["pass"] is None and v["status"] == "unjudged" and v["reason"]
        assert gate.is_unjudged(v) and not gate.gate_failed(v) and gate.start_check(v) == "unjudged"
        assert scoring.episode_status(gate=v) == "COMPLETED"
    v = gate.gate_verdict(_decision("b"), START, None, LINE_JUDGE)
    assert v["rule"] == "nearest_nodes" and "node table" in v["reason"]
    sg = scoring.scoring_gate(v, "U")
    assert (sg["pass"], sg["status"], sg["reason"]) == (None, "unjudged", v["reason"])
    rec, summary = _scored(tmp_path, distance=0.5, arrived=True, gate=v)
    assert rec["outcome"]["success"] is None and rec["outcome"]["success_outer_zone"] is None
    assert summary["start_check"] == "unjudged" and summary["init_ok"] is None
    passed = {m.name: m for m in registered_metrics()}["start_check_passed"]
    assert passed.read(rec) is None
    assert rec["metrics"]["failure_reason"]["reason"] not in ("localized_wrong", "never_localized")


def test_a_later_map_point_is_judged_in_metres_at_its_own_time():
    """judge_point: the placed point's error from the true position at its time and the ground_share verdict around
    that position; nothing without a time, a trajectory or a judge."""
    from mapnav_runner import truth
    traj = truth.trajectory_array([{"t": 0.0, "x": 20.0, "y": 0.0}, {"t": 10.0, "x": 60.0, "y": 0.0}])
    got = gate.judge_point([0.49, 1.0], 5.0, traj, LINE_JUDGE)         # true position (40, 0); the point (49, 0)
    assert got == {"map_point": [0.49, 1.0], "error_m": 9.0, "r_m": 10.0, "share_radius_m": 10.0,
                   "warp_floor_m": None, "pass": True}
    assert gate.judge_point([0.62, 1.0], 5.0, traj, LINE_JUDGE)["pass"] is False
    assert gate.judge_point([0.5, 1.0], None, traj, LINE_JUDGE) is None
    assert gate.judge_point([0.5, 1.0], 5.0, traj, None) is None


def test_recorded_point_localizations_are_judged_by_the_rule_and_node_rows_as_before():
    """fw-19's localization record under P24: a point row by its error and the ground_share rule at its own time (the
    first wrong when it fails), its node a diagnostic; an old node row exactly as before (no new key)."""
    from mapnav_runner import truth
    traj = truth.trajectory_array([{"t": 0.0, "x": 20.0, "y": 0.0}, {"t": 10.0, "x": 60.0, "y": 0.0}])
    rec = scoring.recorded_localizations([{"t_s": 5.0, "node": None, "map_point": [0.62, 1.0]},
                                          {"t_s": 10.0, "node": None, "map_point": [0.6, 1.0]}], traj, None,
                                         LINE_JUDGE)
    assert [r["pass"] for r in rec["localizations"]] == [False, True] and rec["first_wrong"] is True
    assert rec["point_accuracy"] == {"rule": "ground_share", "judged": 2, "passed": 0.5, "mean_error_m": 11.0,
                                     "unjudged": 0}
    assert rec["hop_accuracy"]["judged"] == 0 and "gate.judge_point" in rec["rule"]
    nodes_world = {"edges": EDGES, "nodes": {"a": {"x": 0.0, "y": 0.0}, "b": {"x": 40.0, "y": 0.0}}}
    old = scoring.recorded_localizations([{"t_s": 5.0, "node": "b"}], traj, nodes_world, LINE_JUDGE)
    assert old == {"rule": "each localization judged at its own time (gate.judge_node), none gated: optional and "
                           "recorded, fw-19",
                   "localizations": [{"t_s": 5.0, "node": "b", "true_node": "b", "true_node_distance_m": 0.0,
                                      "hops": 0}],
                   "never_localized": False, "first_wrong": False, "hop_accuracy": gate.hop_accuracy([0])}


@pytest.mark.parametrize("condition, shown", [("shown", True), ("blank", False), ("withheld", False)])
def test_a_map_is_shown_unless_it_is_blank_or_withheld(condition, shown):
    """Clean round, W8 (Gemini's review): mip_nav's no-map arm withholds the map (``map_condition=withheld``, its
    ``map_free_option``); a point named in such a run names no place, as one on a blank map: neither shows the map,
    and the record call takes ``map_shown`` from ``Design.map_shown_in`` (before, only a blank map counted)."""
    from mapnav_runner import designs
    mip = designs.get("mip_nav")
    assert mip.map_shown_in({"map_condition": condition}) is shown
    assert mip.map_shown_in(None) is True                 # the default shows the map
    source = (Path(scoring.__file__).parent / "episode_record.py").read_text(encoding="utf-8")
    assert "map_shown=ep.design.map_shown_in(spec.options)" in source


def test_a_blank_map_run_s_points_are_recorded_unjudged():
    """Clean round, W8: a blank-map run (localize offered on a white picture, fw-19) names points on a picture that
    holds nothing; they were judged against the level's warp, and one failed its run as localized_wrong. Now they are
    recorded unjudged with the reason, nothing is judged by ground_share, and the first is not wrong (end to end:
    test_episode.py::test_a_blank_map_run_s_map_point_is_recorded_unjudged)."""
    from mapnav_runner import truth
    traj = truth.trajectory_array([{"t": 0.0, "x": 20.0, "y": 0.0}, {"t": 10.0, "x": 60.0, "y": 0.0}])
    located = [{"t_s": 5.0, "node": None, "map_point": [0.62, 1.0]}, {"t_s": 10.0, "node": None, "map_point": [0.6, 1.0]}]
    shown = scoring.recorded_localizations(located, traj, None, LINE_JUDGE)
    assert shown["first_wrong"] is True and scoring.localizations_judged_by(shown) == "ground_share"   # the control
    blank = scoring.recorded_localizations(located, traj, None, LINE_JUDGE, map_shown=False)
    assert [r["pass"] for r in blank["localizations"]] == [None, None] and blank["first_wrong"] is None
    assert {r["why"] for r in blank["localizations"]} == {scoring.BLANK_MAP_UNJUDGED}
    assert [r["map_point"] for r in blank["localizations"]] == [[0.62, 1.0], [0.6, 1.0]]
    assert blank["never_localized"] is False and "judged_by" not in blank and "share" not in blank
    assert blank["point_accuracy"]["judged"] == 0 and blank["point_accuracy"]["unjudged"] == 2
    assert scoring.localizations_judged_by(blank) is None and scoring.localizations_share(blank) is None


def test_a_malformed_recorded_map_point_is_recorded_unjudged_and_never_raises():
    """P24 review: a localizing run's map point that is not two fractions in [0, 1] is recorded unjudged with its
    reason, never raised (the record is still scored); the next row is judged as usual."""
    from mapnav_runner import truth
    traj = truth.trajectory_array([{"t": 0.0, "x": 20.0, "y": 0.0}, {"t": 10.0, "x": 60.0, "y": 0.0}])
    rec = scoring.recorded_localizations([{"t_s": 5.0, "node": None, "map_point": [1.5, 0.2]},
                                          {"t_s": 10.0, "node": None, "map_point": [0.6, 1.0]}], traj, None,
                                         LINE_JUDGE)
    bad, good = rec["localizations"]
    assert bad["pass"] is None and bad["error_m"] is None and "map_point must be" in bad["why"]
    assert good["pass"] is True and rec["first_wrong"] is None
    assert rec["point_accuracy"]["judged"] == 1 and rec["point_accuracy"]["unjudged"] == 1
    assert scoring.localizations_judged_by(rec) == "ground_share"
    assert scoring.localizations_judged_by({"localizations": [{"node": "b", "true_node": "b"}]}) == "node"
    assert scoring.localizations_judged_by({"localizations": []}) is None


def test_setting_k_s_pointing_check_is_the_first_map_point_against_the_given_start():
    """B5: in setting K the first localization with a map point is judged against the start pose given on the map, in
    map fractions, pixels and metres; a run with none says so; the start check itself stays given."""
    given = {"fx": 0.5, "fy": 0.5, "heading_map_deg": 90.0}
    p = scoring.pointing_check([{"t_s": 0.0, "node": "a"}, {"t_s": 1.0, "node": None, "map_point": [0.53, 0.9]}],
                               given, LINE_JUDGE.warp)
    assert (p["status"], p["t_s"], p["map_point"], p["given_map_point"]) == ("judged", 1.0, [0.53, 0.9], [0.5, 0.5])
    assert p["error_frac"] == {"dfx": 0.03, "dfy": 0.4, "norm": 0.40112} and p["error_px"] == 5.0
    assert p["error_m"] == 5.0
    assert scoring.pointing_check([{"t_s": 0.0, "node": "a"}], given, LINE_JUDGE.warp)["status"] == "no_map_point"
    assert scoring.pointing_check([{"t_s": 0.0, "map_point": [0.5, 0.5]}], None, None)["status"] == "unjudged"
    rec, summary = _scored_k_pointing()
    assert summary["start_check"] == "given" and summary["pointing_check"]["status"] == "judged"


def _scored_k_pointing():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pointing = scoring.pointing_check([{"t_s": 1.0, "map_point": [0.5, 0.5]}], {"fx": 0.5, "fy": 0.5},
                                          LINE_JUDGE.warp)
        rec, _ = _scored(Path(d), distance=0.5, arrived=True, gate=gate.k_gate(), setting="K")
        return rec, scoring.summary(rec, gate=scoring.scoring_gate(gate.k_gate(), "K"), d_foot0=40.0,
                                    pointing=pointing)


def test_a_later_localization_is_judged_as_the_gate_judges_the_first():
    """judge_node: the node nearest the scorer's true position at the time (interpolated between the samples around
    it), its distance, the claim's hops to it; nothing to judge without a time, a trajectory or a node table."""
    from mapnav_runner import truth
    nodes_world = {"edges": EDGES, "nodes": {"a": {"x": 0.0, "y": 0.0}, "b": {"x": 10.0, "y": 0.0},
                                             "c": {"x": 20.0, "y": 0.0}, "d": {"x": 30.0, "y": 0.0}}}
    traj = truth.trajectory_array([{"t": 0.0, "x": 0.0, "y": 1.0}, {"t": 10.0, "x": 20.0, "y": 1.0}])
    assert gate.judge_node("a", 6.0, traj, nodes_world) == ("b", 2.24, 1, (12.0, 1.0))   # 12 m at t = 6: node b
    assert gate.judge_node("d", 10.0, traj, nodes_world)[:3] == ("c", 1.0, 1)
    assert gate.judge_node(None, 6.0, traj, nodes_world)[2] is None                       # no claim: no hops
    assert gate.judge_node("x", 6.0, traj, nodes_world)[2] is None                        # disconnected
    assert gate.judge_node("a", None, traj, nodes_world) == (None, None, None, None)
    assert gate.judge_node("a", 6.0, truth.trajectory_array([]), nodes_world) == (None, None, None, None)
    assert gate.judge_node("a", 6.0, traj, None) == (None, None, None, None)


def test_hop_accuracy_is_a_share_of_every_judged_localization():
    got = gate.hop_accuracy([0, 1, None, 3], (0, 1, 2))
    assert got == {"within_0_hops": 0.25, "within_1_hops": 0.5, "within_2_hops": 0.5, "judged": 4,
                   "mean_hop_error": 4 / 3, "unknown_or_unreachable": 1}
    assert list(got) == ["within_0_hops", "within_1_hops", "within_2_hops", "judged", "mean_hop_error",
                         "unknown_or_unreachable"]
    assert gate.hop_accuracy([], (0,)) == {"within_0_hops": None, "judged": 0, "mean_hop_error": None,
                                           "unknown_or_unreachable": 0}
    assert gate.hop_accuracy([None], (0,))["within_0_hops"] == 0.0


ROW = {"settings": {"K": {"oracle_channels": ["start_pose"],
                          "start_pose_map": {"fx": 0.2, "fy": 0.7, "heading_map_deg": 343.5},
                          "start_pose_world": {"x": 10.0, "y": -5.0, "yaw_deg": 106.4}}}}


def test_k_start_pose_belongs_to_the_start():
    start = {"x": 10.0, "y": -5.0, "yaw_deg": 106.4}
    assert gate.k_start_pose_map(ROW, start) == {"fx": 0.2, "fy": 0.7, "heading_map_deg": 343.5}
    with pytest.raises(ValueError, match="not the start used"):
        gate.k_start_pose_map(ROW, {**start, "x": 10.5})
    with pytest.raises(ValueError, match="not the start used"):
        gate.k_start_pose_map(ROW, {**start, "yaw_deg": 107.0})
    with pytest.raises(ValueError, match="no K start_pose channel"):
        gate.k_start_pose_map({"settings": {"K": {"oracle_channels": []}}}, start)
    assert gate.k_gate()["pass"] is True and gate.k_gate()["setting"] == "K"


class _Sketch:
    """A level's drawing as ``gate.k_start_pose_map`` reads it: plain or not, and the pose it tells (a plain one the
    warp's, the row's pinned pose)."""
    def __init__(self, plain):
        self.plain, self.asked = plain, []

    def pose(self, x, y, yaw):
        self.asked.append((x, y, yaw))
        if self.plain:
            return {"fx": 0.2000000001, "fy": 0.6999999999, "heading_map_deg": 343.5000001}
        return {"fx": 0.31234567, "fy": 0.65432109, "heading_map_deg": 359.9996, "carried": {"by": "sheet"}}


def test_k_start_pose_on_a_sketch_is_where_the_drawing_tells_the_pinned_start():
    """W1b: setting K's start is told where the level's drawing tells the row's pinned world start
    (``settings.K.start_pose_world``, ``LevelDrawing.pose``: the one told pose), rounded as the pinned pose is (6
    decimals, 3 for the heading, in [0, 360)), so that K's arrow, the method's start and an oracle row's pose share one
    frame; on a plain drawing that is the warp's, the pinned pose; with no drawing the pinned pose; a start that is
    not the one used is still refused."""
    start = {"x": 10.0, "y": -5.0, "yaw_deg": 106.4}
    sketch = _Sketch(plain=False)
    assert gate.k_start_pose_map(ROW, start, sketch) == {"fx": 0.312346, "fy": 0.654321, "heading_map_deg": 0.0}
    assert sketch.asked == [(10.0, -5.0, 106.4)]
    plain = _Sketch(plain=True)
    assert gate.k_start_pose_map(ROW, start, plain) == {"fx": 0.2, "fy": 0.7, "heading_map_deg": 343.5}
    assert plain.asked == [(10.0, -5.0, 106.4)]
    with pytest.raises(ValueError, match="not the start used"):
        gate.k_start_pose_map(ROW, {**start, "x": 10.5}, sketch)
    assert gate.K_START_IN_DRAWING is True


def test_the_ground_judge_places_map_points_in_the_levels_frame(monkeypatch, tmp_path):
    """W1b: a localization's map point is judged in the level's frame (``truth.frame``: its drawing, where the pose is
    told), and through its warp with ``JUDGE_IN_DRAWING`` off (as before)."""
    import mapnav_eval.score as score
    from mapnav_runner import truth
    (tmp_path / "warp.json").write_text("{}")
    monkeypatch.setattr(truth, "level_files", lambda area, level: {"warp": tmp_path / "warp.json"})
    monkeypatch.setattr(truth, "gstar", lambda area: "G*")
    monkeypatch.setattr(truth, "frame", lambda area, level: f"frame of {area} {level}")
    monkeypatch.setattr(truth, "warp", lambda area, level: f"warp of {area} {level}")
    monkeypatch.setattr(score, "walkway_segments", lambda g: f"segments of {g}")
    monkeypatch.setattr(score, "GroundShare", lambda segments, frame, floor, share: (segments, frame, floor, share))
    assert gate.ground_judge("mlX", "L4") == ("segments of G*", "frame of mlX L4", None, 0.05)
    monkeypatch.setattr(gate, "JUDGE_IN_DRAWING", False)
    assert gate.ground_judge("mlX", "L4") == ("segments of G*", "warp of mlX L4", None, 0.05)


def _scored(tmp_path, *, distance, arrived, gate, setting="U", path_length=1.0, ref_length=1.0, result=None,
            area="area_C", scorer_config=None):
    """One episode scored the runner's way: run fields, score_inputs.json, the harness scorer, the summary. The goal is
    a 2 m square around the origin; the robot ends ``distance`` metres east of its edge; the episode row's area is
    ``area``, whose success zones are its setting's in the scorer config (with ``scorer_config``, that config, the
    inputs scored by ``score_episode`` itself)."""
    from mapnav_eval.score import new_record, score_episode, score_inputs
    trace = tmp_path / "evaluation" / "trace"
    trace.mkdir(parents=True)
    square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]
    end = 1.0 + distance
    rows = [{"t": 0.0, "x": 50.0, "y": 0.0, "yaw_deg": 180.0}, {"t": 60.0, "x": end, "y": 0.0, "yaw_deg": 180.0}]
    (trace / "trajectory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    doc = {"schema_version": "mapnav-truth-1", "episode": {"area": area},
           "goal": {"destination_id": "G", "front_nodes_source": "gt_graph", "footprint": [square],
                    "front_nodes_world": {"F": [1.5, 0.0]}},
           "start_pose": {"x": 50.0, "y": 0.0, "yaw_deg": 180.0}, "final_pose": {"x": end, "y": 0.0, "yaw_deg": 180.0},
           "ref_length_m": ref_length, "ref_footprint_id": "G", "ref_front_node": "F", "path_length_m": path_length,
           "trajectory_file": "trajectory.jsonl", "rescues": [], "sim_time_s": 60.0, "end_reason": None}
    (trace / "episode_truth.json").write_text(json.dumps(doc))
    result = {"declared_arrival": arrived, "termination": "arrival_confirmed"} if result is None else result
    record = new_record(method="hm_rd", episode_id="area_C-L2-dev-0001", area="C", body="point", run_id="r", setting=setting)
    status = scoring.episode_status(gate=gate)
    scoring.run_fields(record, result=result, status=status, truth_doc=doc, wall_s=1.0, failure=(None, None))
    score_gate = scoring.scoring_gate(gate, setting)
    (tmp_path / "evaluation" / "score_inputs.json").write_text(json.dumps(
        {"record": record, "truth_dir": "trace", "purpose": "diagnostic", "init_gate": score_gate}))
    rec = (score_inputs(tmp_path / "evaluation" / "score_inputs.json") if scorer_config is None else
           score_episode(record, trace, purpose="diagnostic", init_gate=score_gate, scorer_config=scorer_config)[0])
    return rec, scoring.summary(rec, gate=score_gate, d_foot0=40.0)


def test_the_report_summary_is_pinned(tmp_path):
    """report.json's evaluation block of one episode, from the harness scorer, key for key as pinned in
    design_contract.json."""
    _, summary = _scored(tmp_path, distance=2.5, arrived=True, gate={"pass": True, "setting": "U"}, path_length=120.0,
                         ref_length=100.0)
    assert summary == GOLDEN["evaluation_summary"]
    assert summary["spl"] == round(100.0 / 120.0, 4) and summary["failure_class"] is None


@pytest.mark.parametrize("area,distance,arrived,gate_ok,expect", [
    ("area_C", 2.5, True, True, (True, True, True)), ("area_C", 5.0, True, True, (True, True, False)),
    ("area_C", 5.0, False, True, (False, True, False)), ("area_C", 2.5, True, False, (False, False, False)),
    ("area_C", 10.0, True, True, (True, True, False)), ("area_C", 10.01, True, True, (False, False, False)),
    ("area_I", 0.8, True, True, (True, True, True)), ("area_I", 1.5, True, True, (True, True, False)),
    ("area_I", 2.5, True, True, (False, True, False)), ("area_I", 2.5, False, True, (False, True, False))])
def test_success_rules(tmp_path, area, distance, arrived, gate_ok, expect):
    """report.json's columns (success_outer_zone, success_c17_scorer_10m, success) at the episode's zones (owner
    decision O25: area C outdoors 3 and 10 m; area_I, an indoor area this test's scorer config names, 1.0 and 2.0 m);
    the C17 column keeps the C17 scorer's own 10 m in both settings."""
    from mapnav_eval.score import load_scorer_config
    config = {**load_scorer_config(), "success_zones": {"area_C": "outdoor", "area_I": "indoor"}}
    _, e = _scored(tmp_path, distance=distance, arrived=arrived, gate={"pass": gate_ok, "setting": "U"}, area=area,
                   scorer_config=config)
    assert (e["success_outer_zone"], e["success_c17_scorer_10m"], e["success"]) == expect
    assert e["success_zones"]["scale"] == {"area_C": "outdoor", "area_I": "indoor"}[area]
    assert e["false_arrival"] is (arrived and distance > e["success_zones"]["headline_m"])   # whatever the gate


def test_the_arrival_check(tmp_path):
    """A declared arrival in result.json <=> exactly one arrival_declared event in events.jsonl; no result is no
    declaration; a missing log holds no event; a cut last line is skipped; an unreadable log fails the check."""
    from mapnav_agent.protocol import ARRIVAL_DECLARED
    log = tmp_path / "events.jsonl"

    def check(declared, kinds, tail=""):
        log.write_text("".join(json.dumps({"kind": k, "data": {}}) + "\n" for k in kinds) + tail)
        return scoring.arrival_check(None if declared is None else {"declared_arrival": declared}, log)
    assert check(True, ["trip_start", ARRIVAL_DECLARED, "trip_end"]) == {
        "declared_arrival": True, "arrival_events": 1, "ok": True, "problem": None}
    assert check(False, ["trip_start", "trip_end"])["ok"] and check(None, ["trip_end"])["ok"]
    assert check(True, ["trip_start", ARRIVAL_DECLARED], tail='{"kind": "trip_e')["ok"]          # cut short
    for declared, kinds, n in ((True, ["trip_end"], 0), (False, [ARRIVAL_DECLARED], 1), (None, [ARRIVAL_DECLARED], 1),
                               (True, [ARRIVAL_DECLARED, ARRIVAL_DECLARED], 2)):
        got = check(declared, kinds)
        assert (got["ok"], got["arrival_events"]) == (False, n)
        assert got["problem"] == (f"declared_arrival {str(bool(declared)).lower()} with {n} arrival_declared event(s): "
                                  "exactly one per declared arrival, none otherwise")
    log.unlink()
    assert scoring.arrival_check({"declared_arrival": False}, log)["ok"]
    assert scoring.arrival_check({"declared_arrival": True}, log)["arrival_events"] == 0
    log.write_text("not json\n{}\n")
    got = scoring.arrival_check({"declared_arrival": False}, log)
    assert got["ok"] is False and got["arrival_events"] is None and "could not be read" in got["problem"]
    assert scoring.method_failure(exit_status=0, result={"declared_arrival": True, "termination": "x"},
                                  error_terminations=(), trip_exits=(0, 1), stopped=False,
                                  arrival=check(True, [])).startswith("the method broke the arrival contract: ")
    assert scoring.method_failure(exit_status=0, result={"declared_arrival": True, "termination": "x"},
                                  error_terminations=(), trip_exits=(0, 1), stopped=True, arrival=check(True, [])) \
        is None                                                    # a method the runner stopped has not failed


def test_a_method_that_never_localized_has_not_passed_its_gate(tmp_path):
    rec, e = _scored(tmp_path, distance=0.5, arrived=True, gate=None)
    assert rec["localization"]["initial"]["gate"]["pass"] is False
    assert (e["success_outer_zone"], e["success_c17_scorer_10m"], e["success"]) == (False, False, False)


def test_setting_k_counts_as_passed(tmp_path):
    _, e = _scored(tmp_path, distance=0.5, arrived=True, gate=gate.k_gate(), setting="K")
    assert (e["success_outer_zone"], e["success"], e["init_ok"]) == (True, True, True)


def test_the_episode_statuses_are_pinned():
    cases = {"rejected": {"verification_ok": False}, "placement": {"placement_only": True},
             "watchdog": {"gate": {"pass": True}, "watchdog": {"x": 1}}, "no_gate": {},
             "gate_ok": {"gate": {"pass": True}}, "gate_failed": {"gate": {"pass": False}},
             "gate_not_applicable": {"gate": gate.not_applicable_gate()}}
    assert {k: scoring.episode_status(**v) for k, v in cases.items()} == GOLDEN["status"]


def test_a_failed_episode_never_gets_an_ok_status():
    ok = {"pass": True}
    assert scoring.episode_status(gate=ok, simulator_failed=True) == "SIMULATOR_FAILED"
    assert scoring.episode_status(gate=ok, wall_timeout=True) == "WALL_TIMEOUT"
    assert scoring.episode_status(gate=ok, method_failed="boom") == "METHOD_FAILED"
    assert scoring.episode_status(gate=None, method_failed="boom") == "METHOD_FAILED"
    assert scoring.episode_status(gate={"pass": False}, method_failed="interrupted") == "INIT_GATE_FAILED"
    assert "METHOD_FAILED" not in scoring.OK_STATUSES and "SIMULATOR_FAILED" not in scoring.OK_STATUSES


@pytest.mark.parametrize("exit_status,result,stopped,expect", [
    (0, {"termination": "arrival_confirmed"}, False, None),
    (1, {"termination": "budget_steps"}, False, None),                   # ended without a declared arrival
    (1, {"termination": "no_suitable_route"}, False, None),              # a judgment, scored as such
    (0, {"termination": "gateway_error"}, False, "termination 'gateway_error'"),
    (1, {"termination": "error"}, False, "termination 'error'"),
    (0, {"termination": "execution_error"}, False, "termination 'execution_error'"),
    (0, None, False, "no result.json"),
    (2, None, False, "no result.json"),                                 # refused before any record
    (-9, None, True, None),                                             # the runner stopped it
    (130, {"termination": "interrupted"}, True, None),
    (130, {"termination": "interrupted"}, False, "interrupted, not by the runner"),
    (3, {"termination": "stop_limit"}, False, "exited with status 3")])
def test_method_failure(exit_status, result, stopped, expect):
    from mapnav_runner.designs import ERROR_TERMINATIONS, TRIP_EXITS
    why = scoring.method_failure(exit_status=exit_status, result=result, error_terminations=ERROR_TERMINATIONS,
                                 trip_exits=TRIP_EXITS, stopped=stopped)
    assert (why is None) if expect is None else (expect in why)


def test_every_design_uses_the_trip_exit_contract():
    """Every harness's command runs through the agent core's scaffold (mapnav_agent.command), whose exit statuses
    after a trip (mapnav_agent.protocol) are the runner's trip exits: 0 after a declared arrival, 1 after a trip
    that ended without one."""
    import ast
    from mapnav_agent import protocol
    from mapnav_runner import designs
    assert protocol.trip_exit({"declared_arrival": True}) == 0 and protocol.trip_exit({}) == 1
    assert designs.TRIP_EXITS == (protocol.EXIT_ARRIVED, protocol.EXIT_ENDED)
    for design in designs.DESIGNS_BY_NAME.values():
        tree = ast.parse((design.folder / "src" / design.package / "cli.py").read_text())
        names = {a.asname or a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                 and node.module == "mapnav_agent.command" for a in node.names if a.name == "main"}
        calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)}
        assert names and names <= calls, design.name                # it imports the scaffold's main and calls it


def test_failure_classes_carry_their_evidence(tmp_path):
    log = tmp_path / "server_0001.log"
    log.write_text("server died\n")
    fc, ev = scoring.failure_of("SIMULATOR_FAILED", method_failed=None, watchdog=None, server_exit=-9,
                                server_log=log, console=None)
    from mapnav_eval.episode_end import check_d_evidence
    assert fc == "D" and ev["type"] == "SimCrashed" and check_d_evidence(ev) is None
    fc, ev = scoring.failure_of("SIMULATOR_FAILED", method_failed=None, watchdog=None, server_exit=None,
                                server_log=log, console=None, server_killed=True)       # hung and killed (O41)
    assert (fc, ev["type"], ev["problems"]) == ("D", "SimCrashed", ["no truth dump from a live server: the runner "
                                                                   "killed it"])
    assert ev["message"] == "the simulator server hung after the method's trip" and check_d_evidence(ev) is None
    console = tmp_path / "method-console.log"
    console.write_text("Traceback ...\n")
    fc, ev = scoring.failure_of("METHOD_FAILED", method_failed="the method wrote no result.json", watchdog=None,
                                server_exit=None, server_log=None, console=console)
    assert fc == "C" and ev["trace_file"] == str(console) and len(ev["trace_sha256"]) == 64
    watchdog = {"stalled_s": 901.4, "limit_s": 900.0, "last_event_kind": "stop_decision"}
    fc, ev = scoring.failure_of("WATCHDOG_STALL", method_failed=None, watchdog=watchdog, server_exit=None,
                                server_log=None, console=console)
    assert (fc, ev["type"], ev["problems"]) == ("C", "WatchdogStall", ["silent for 901 s (limit 900 s)",
                                                                       "last event stop_decision"])
    assert ev["trace_file"] == str(console) and ev["message"] == "the runner stopped a silent method"
    fc, ev = scoring.failure_of("WALL_TIMEOUT", method_failed=None, watchdog=None, server_exit=None, server_log=None,
                                console=console)
    assert (fc, ev["type"], ev["problems"], ev["trace_file"]) == ("C", "WallTimeout", [], str(console))
    fc, ev = scoring.failure_of("SIMULATOR_FAILED", method_failed=None, watchdog=None, server_exit=-9,
                                server_log=tmp_path / "no_such.log", console=None)
    assert fc == "D" and ev["trace_file"] is None and check_d_evidence(ev) == "no trace file with its sha256"
    assert scoring.failure_of("COMPLETED", method_failed=None, watchdog=None, server_exit=None, server_log=None,
                              console=console) == (None, None)


def test_usage_cost_reads_flat_and_per_role_totals():
    flat = {"usage": {"calls": 3, "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.5, "elapsed_s": 4.0}}
    per_role = {"usage": {"navigator": {"calls": 2, "input_tokens": 50, "output_tokens": None, "cost_usd": 0.25},
                          "walker": {"calls": 5, "input_tokens": 70, "output_tokens": 7, "cost_usd": None}}}
    assert scoring.usage_cost(flat) == {"calls": 3, "tokens_in": 100, "tokens_out": 10, "latency_s": 4.0,
                                        "usd_list_equiv": 0.5}
    assert scoring.usage_cost(per_role) == {"calls": 7, "tokens_in": 120, "tokens_out": 7, "latency_s": None,
                                            "usd_list_equiv": 0.25}
    assert set(scoring.usage_cost(None).values()) == {None}


def test_end_reason_precedence():
    assert scoring.end_reason("COMPLETED", "out_of_area", {"termination": "arrival_confirmed"}) == "out_of_area"
    assert scoring.end_reason("WATCHDOG_STALL", None, {"termination": "interrupted"}) == "watchdog_stall"
    assert scoring.end_reason("COMPLETED", None, {"termination": "stop_limit"}) == "stop_limit"
    assert scoring.end_reason("METHOD_FAILED", None, None) == "no_result"


def _cli_totals(requested, reported, versions=("2.1.306",)):
    return {"calls": 2, "client_versions": list(versions), "calls_without_client_version": 0,
            "models_requested": [requested], "models_reported": reported,
            "models_reported_not_requested": [m for m in reported if m != requested],
            "calls_without_model_reported": 0}


def test_the_models_requested_and_reported_per_role_in_every_usage_shape():
    """hm4's one totals dict, hm_lg's totals per role, hm_rd's totals per model (with by_role when one model serves
    two roles): the reported ids per role beside the requested one; a different id is said, never refused."""
    models = {"navigator": {"model": "claude-opus-5-5"}, "walker": {"model": "gpt-6-astra"},
              "blocked_check": {"model": "jev-test"}}
    one = scoring.models_reported({"usage": _cli_totals("claude-opus-5-5", ["claude-opus-5-5"])}, models,
                                  ["navigator"])
    assert one == {"navigator": {"requested": "claude-opus-5-5", "reported": ["claude-opus-5-5"],
                                 "reported_differs": False, "reported_not_requested": [],
                                 "calls_without_model_reported": 0, "client_versions": ["2.1.306"],
                                 "snapshots": None, "calls_without_snapshot": None, "snapshot": None}}
    per_role = scoring.models_reported({"usage": {"navigator": _cli_totals("claude-opus-5-5", ["claude-opus-4-1"]),
                                                  "walker": _cli_totals("gpt-6-astra", [])}},
                                       models, ["navigator", "walker"])
    assert per_role["navigator"]["reported_differs"] and per_role["navigator"]["reported_not_requested"] == [
        "claude-opus-4-1"]
    assert per_role["walker"]["reported"] == [] and not per_role["walker"]["reported_differs"]
    per_model = scoring.models_reported({"usage": {
        "claude-opus-5-5": {"role": "navigator+walker", **_cli_totals("claude-opus-5-5", ["claude-opus-5-5"]),
                            "by_role": {"navigator": _cli_totals("claude-opus-5-5", ["claude-opus-5-5"]),
                                        "walker": _cli_totals("claude-opus-5-5", ["claude-opus-5-5"])}},
        "jev-test": {"role": "step_check", "calls": 3}}}, models, ["navigator", "walker"])
    assert sorted(per_model) == ["navigator", "walker"]          # the decision model's calls hold no client totals
    assert scoring.models_reported(None, models, ["navigator"]) == {}
    assert scoring.models_reported({"usage": {"calls": 1}}, models, ["navigator"]) == {}


def test_a_role_s_snapshot_is_the_one_its_calls_reported():
    """The calls that reported a snapshot all reported one: that one, a call that reported none (a timed-out call)
    saying nothing of it; several reported, or none (the Codex CLI): null (owner decision O59)."""
    models = {"navigator": {"model": "claude-opus-5-5"}}

    def snap(snapshots, without):
        totals = {**_cli_totals("claude-opus-5-5", ["claude-opus-5-5-20261001"]), "model_snapshots": snapshots,
                  "calls_without_model_snapshot": without}
        return scoring.models_reported({"usage": totals}, models, ["navigator"])["navigator"]
    assert snap(["claude-opus-5-5-20261001"], 0)["snapshot"] == "claude-opus-5-5-20261001"
    assert snap(["claude-opus-5-5-20261001"], 1)["snapshot"] == "claude-opus-5-5-20261001"    # one reported none
    two = snap(["claude-opus-5-5-20261001", "claude-opus-5-5-20261101"], 0)
    assert two["snapshot"] is None and len(two["snapshots"]) == 2
    assert snap([], 2)["snapshot"] is None and snap([], 2)["calls_without_snapshot"] == 2      # the Codex CLI


def test_the_caps_check_compares_the_reported_usage_with_the_caps():
    """Every model call is on the run ledger (F1): its charged calls against max_model_calls, its priced calls' known
    cost against max_cost_usd, its unpriced calls counted (the result's usage is not added again); without a ledger
    summary the result's reported cost; an unknown usage is no verdict."""
    caps = {"max_wall_s": 900.0, "max_walk_m": 120.0, "max_model_calls": 20, "max_cost_usd": 1.0}
    per_role = {"usage": {"navigator": {"calls": 4, "cost_usd": 0.6, "calls_without_cost": 1},
                          "walker": {"calls": 6, "cost_usd": 0.3, "calls_without_cost": 0}}}
    stages = {"model_usage_by_stage": {"frontier:navigator": {"calls": 4}, "frontier:walker": {"calls": 6},
                                       "jev-blocked": {"calls": 7}}}
    ledger = {"counts": {"model_calls": 17}, "calls_without_cost": 8, "known_cost_usd": 0.9, **stages}  # 10 + 7 checks
    out = scoring.caps_check(caps, per_role, ledger)
    assert out["ok"] is True and out["caps"] == caps
    assert out["model_calls"] == {"charged": 17, "cap": 20, "within": True, "counts": scoring.MODEL_CALLS_COUNTED,
                                  "reported_calls": 10}
    assert out["cost_usd"] == {"priced": 0.9, "unpriced_calls": 8, "cap": 1.0, "within": True}
    over = scoring.caps_check(caps, per_role, {"counts": {"model_calls": 21}, "calls_without_cost": 9,
                                               "known_cost_usd": 1.25, **stages})
    assert over["ok"] is False and over["model_calls"]["within"] is False
    assert over["cost_usd"] == {"priced": 1.25, "unpriced_calls": 9, "cap": 1.0, "within": False}
    flat = {"usage": {"calls": 3, "cost_usd": 1.2, "calls_without_cost_usd": 0}}            # no ledger summary
    alone = scoring.caps_check(caps, flat, None)
    assert alone["cost_usd"] == {"priced": 1.2, "unpriced_calls": 0, "cap": 1.0, "within": False}
    assert alone["model_calls"]["charged"] is alone["model_calls"]["within"] is None and alone["ok"] is False
    unknown = scoring.caps_check(caps, {"usage": {"calls": 2, "cost_usd": None, "calls_without_cost_usd": 2}}, None)
    assert unknown["ok"] is None and unknown["model_calls"]["charged"] is unknown["model_calls"]["within"] is None
    assert unknown["cost_usd"] == {"priced": None, "unpriced_calls": 2, "cap": 1.0, "within": None}
    gaps = scoring.caps_check(caps, None, {"counts": {"model_calls": 3}, "calls_without_cost": 3, "known_cost_usd": 0.0})
    assert gaps["cost_usd"]["priced"] is None and gaps["cost_usd"]["unpriced_calls"] == 3   # no priced call: unknown


def test_the_caps_check_counts_an_unpriced_frontier_call_once():
    """A frontier call charged on the ledger without a cost is one gap: the result's usage reports the same call (its
    calls_without_cost), which is not added again."""
    caps = {"max_wall_s": 900.0, "max_walk_m": 120.0, "max_model_calls": 20, "max_cost_usd": 1.0}
    result = {"usage_by_role": {"navigator": {"calls": 3, "cost_usd": 0.2, "calls_without_cost": 1}}}
    ledger = {"counts": {"model_calls": 5}, "calls_without_cost": 3, "known_cost_usd": 0.2,     # 1 frontier + 2 checks
              "model_usage_by_stage": {"frontier:navigator": {"calls": 3}, "jev-blocked": {"calls": 2}}}
    out = scoring.caps_check(caps, result, ledger)
    assert out["cost_usd"] == {"priced": 0.2, "unpriced_calls": 3, "cap": 1.0, "within": True}
    unpriced_only = {**ledger, "calls_without_cost": 5, "known_cost_usd": 0.0}       # every call unpriced: no verdict
    nav = {"usage_by_role": {"navigator": {"calls": 3, "cost_usd": None, "calls_without_cost": 3}}}
    assert scoring.caps_check(caps, nav, unpriced_only)["cost_usd"] == {"priced": None, "unpriced_calls": 5,
                                                                         "cap": 1.0, "within": None}
    no_frontier = {"counts": {"model_calls": 2}, "calls_without_cost": 2, "known_cost_usd": 0.0,
                   "model_usage_by_stage": {"jev-blocked": {"calls": 2}}}      # the result's gaps are other calls
    assert scoring.caps_check(caps, nav, no_frontier)["cost_usd"]["unpriced_calls"] == 5   # read from usage_by_role


def test_the_caps_check_adds_the_result_s_cost_when_the_ledger_holds_only_unpriced_decision_calls():
    """A method that charges only its decision-model calls on the ledger (no frontier stage there): the ledger holds
    only unpriced calls and the result reports the frontier cost; the cost is the result's, the gaps both sides'."""
    caps = {"max_wall_s": 900.0, "max_walk_m": 120.0, "max_model_calls": 10, "max_cost_usd": 1.0}
    per_role = {"usage": {"navigator": {"calls": 4, "cost_usd": 0.6, "calls_without_cost": 1},
                          "walker": {"calls": 6, "cost_usd": 0.3, "calls_without_cost": 0}}}
    ledger = {"counts": {"model_calls": 7}, "calls_without_cost": 7, "known_cost_usd": 0.0,
              "model_usage_by_stage": {"jev-blocked": {"calls": 7}}}
    out = scoring.caps_check(caps, per_role, ledger)
    assert out["model_calls"]["charged"] == 7 and out["model_calls"]["within"] is True
    assert out["cost_usd"] == {"priced": 0.9, "unpriced_calls": 8, "cap": 1.0, "within": True}

def test_the_record_keeps_each_role_s_snapshot_and_the_post_run_checks():
    """episode.record_checks: ids.models.<role>.snapshot from report.json models (null for a role the client named no
    one snapshot for, or with no CLI calls) and integrity from the leak scan and the picture check."""
    from mapnav_eval import score
    from mapnav_runner import episode
    rec = score.new_record(method="hm_lg", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=0,
                           models={"navigator": {"model": "claude-opus-5-5", "backend": "claude", "effort": "high",
                                                 "snapshot": None},
                                   "walker": {"model": "gpt-6-astra", "backend": "codex", "effort": "low",
                                              "snapshot": None}})
    report = {"models": {"navigator": {"snapshot": "claude-opus-5-5-20261001"}, "walker": {"snapshot": None}},
              "leak_scan": {"hits_total": 0, "files_with_hits": [], "clean": True},
              "pictures_check": {"counts": {"sent": 3, "map": 1, "frame": 0, "frame_jpeg": 2, "unverified": 0,
                                            "missing": 0, "frames_hashed": 8, "unverified_files": []}}}
    episode.record_checks(rec, report)
    assert rec["ids"]["models"]["navigator"]["snapshot"] == "claude-opus-5-5-20261001"
    assert rec["ids"]["models"]["walker"]["snapshot"] is None
    assert rec["integrity"] == {"leak_scan": "clean", "leak_hits": {"count": 0, "files": []},
                                "pictures": report["pictures_check"]["counts"], "channel_reads": None}
    assert score.validate(rec) == []
    episode.record_checks(rec, {})                     # a report without the checks: not recorded, never clean
    assert rec["integrity"] == {"leak_scan": None, "leak_hits": None, "pictures": None, "channel_reads": None}
    assert rec["ids"]["models"]["navigator"]["snapshot"] is None


# ----- setting U of a map-free harness: the start check is not applicable -------------------------------------------
@pytest.mark.parametrize("distance,arrived,success", [(0.5, True, True), (0.5, False, False), (5.0, True, False)])
def test_a_map_free_harness_in_u_has_no_start_check_and_succeeds_on_its_arrival_alone(tmp_path, distance, arrived,
                                                                                       success):
    """Default of 2026-10-22 (owner review pending): a map-free harness never localizes on a map, so in setting U its
    start check is recorded as not applicable (status not_applicable, pass null: never passed, never failed), the
    episode completes, and success is the declared arrival within the headline zone alone."""
    na = gate.not_applicable_gate()
    assert na["status"] == "not_applicable" and na["pass"] is None and na["reason"] == "map-free: no localization on a map"
    assert scoring.episode_status(gate=na) == "COMPLETED" and not gate.gate_failed(na)
    rec, e = _scored(tmp_path, distance=distance, arrived=arrived, gate=na)
    recorded = rec["localization"]["initial"]["gate"]
    assert recorded["status"] == "not_applicable" and recorded["pass"] is None and recorded["given"] is False
    assert recorded["reason"] == gate.MAP_FREE_REASON
    assert e["init_ok"] is None and e["start_check"] == "not_applicable" and e["setting"] == "U"
    assert e["success"] is success and rec["outcome"]["success"] is success
    assert e["success_c17_scorer_10m"] is True                    # d_F <= 10 m, no gate to pass
    assert e["false_arrival"] is (arrived and distance > e["success_zones"]["headline_m"])


@pytest.mark.parametrize("distance,arrived,success", [(0.5, True, True), (5.0, True, False)])
def test_a_localization_free_harness_in_u_has_no_start_check_and_succeeds_on_its_arrival_alone(tmp_path, distance,
                                                                                               arrived, success):
    """A harness that reads the map but names no place on it (its contract declares localization_free) never
    localizes on the map, so in setting U its start check is not applicable too, with its own reason, and success is
    the declared arrival within the headline zone alone."""
    na = gate.not_applicable_gate(localization_free=True)
    assert na["status"] == "not_applicable" and na["pass"] is None
    assert na["reason"] == gate.LOCALIZATION_FREE_REASON == "localization-free: names no place on the map"
    assert scoring.episode_status(gate=na) == "COMPLETED" and not gate.gate_failed(na)
    rec, e = _scored(tmp_path, distance=distance, arrived=arrived, gate=na)
    recorded = rec["localization"]["initial"]["gate"]
    assert recorded["status"] == "not_applicable" and recorded["reason"] == gate.LOCALIZATION_FREE_REASON
    assert e["init_ok"] is None and e["start_check"] == "not_applicable"
    assert e["success"] is success and rec["outcome"]["success"] is success


def test_a_localization_free_harness_that_localizes_fails(tmp_path):
    """Its start check is dropped because it declares it names no place on the map: any localization row in its
    events, counted or not, with a node or without, or an old stream's stop_decision that localizes, breaks the
    declaration (a failed method); events without one, or that cannot be read, break nothing."""
    events = tmp_path / "events.jsonl"
    rows = [{"schema_version": "mapnav.events/1", "kind": "trip_start", "seq": 0, "data": {}},
            {"schema_version": "mapnav.events/1", "kind": "model_call", "phase": "start", "seq": 1,
             "data": {"channels": ["map_image", "request"]}}]          # it reads the map: that breaks nothing
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert scoring.localization_breach(events) is None
    assert scoring.localization_breach(tmp_path / "missing.jsonl") is None
    for seq, data in ((4, {"counted": True, "node": "n3", "t_s": 1.0}), (5, {"counted": False, "node": None})):
        located = [*rows, {"schema_version": "mapnav.events/1", "kind": "localization", "seq": seq, "data": data}]
        events.write_text("".join(json.dumps(r) + "\n" for r in located))
        assert scoring.localization_breach(events) == (
            f"the harness declares it names no place on the map (localization_free) but localized on it (event seq "
            f"{seq}, kind 'localization')")


@pytest.mark.parametrize("bad", [{"pass": None}, {"setting": "U"}, {"pass": None, "status": "passed"},
                                 {"pass": 1}, {"pass": "true"}])
def test_only_a_gate_that_says_not_applicable_escapes_the_start_check(tmp_path, bad):
    """A gate that neither passed nor says it is not applicable is a failed gate: a missing or null ``pass`` is never
    read as passed, so the check cannot be dropped by leaving a field out; and a setting-U method with no gate at all
    (it never localized) has not passed it."""
    assert gate.gate_failed(bad) and scoring.episode_status(gate=bad) == "INIT_GATE_FAILED"
    assert gate.start_check(bad) == "failed"
    assert scoring.episode_status(gate=None) == "METHOD_ENDED_BEFORE_INIT"
    assert scoring.scoring_gate(None, "U")["pass"] is False


def test_the_start_check_in_one_word():
    assert [gate.start_check(g) for g in (gate.not_applicable_gate(), gate.k_gate(), gate.oracle_gate("oracle-route",
                                                                                                     ("pose",)),
                                          {"pass": True, "setting": "U"}, {"pass": False, "setting": "U"}, None)] == [
        "not_applicable", "given", "given", "passed", "failed", "not_recorded"]
    assert [gate.start_check(scoring.scoring_gate(g, s)) for g, s in (
        (gate.not_applicable_gate(), "U"), (gate.k_gate(), "K"), ({"pass": True, "setting": "U"}, "U"), (None, "U"))] \
        == ["not_applicable", "given", "passed", "failed"]


def test_a_map_free_harness_that_shows_the_map_or_localizes_on_one_fails(tmp_path):
    """A map-free harness's start check is dropped because it declares it never localizes on a map: a picture of the
    map sent to a model, or a counted localization in its events, breaks the declaration (a failed method)."""
    events = tmp_path / "events.jsonl"
    rows = [{"schema_version": "mapnav.events/1", "kind": "trip_start", "seq": 0, "data": {}}]
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    clean = {"counts": {"sent": 3, "map": 0, "frame": 3}}
    assert scoring.map_free_breach(events, clean) is None
    assert scoring.map_free_breach(events, {"counts": None, "error": {"type": "OSError"}}) is None
    assert scoring.map_free_breach(tmp_path / "missing.jsonl", clean) is None
    shown = scoring.map_free_breach(events, {"counts": {"sent": 3, "map": 1, "frame": 2}})
    assert shown.startswith("the harness declares it reads no map (map_free) but sent the map to a model (1 picture")
    located = [*rows, {"schema_version": "mapnav.events/1", "kind": "localization", "seq": 4,
                       "data": {"counted": True, "node": "n3", "t_s": 1.0}}]
    events.write_text("".join(json.dumps(r) + "\n" for r in located))
    assert scoring.map_free_breach(events, clean) == ("the harness declares it reads no map (map_free) but localized "
                                                      "on one (event seq 4, kind 'localization')")


def test_an_old_node_only_run_s_gate_is_as_framework_v1_wrote_it():
    """P24 keeps old records under nearest_nodes: gate_verdict and scoring_gate of node-only localizations (an old
    stream's stop_decision and a mapnav.events/1 row with a node: passed, failed, a node off the table) give exactly
    what framework-v1 7d3f63f wrote (``data/p24_old_gates_7d3f63f.json``, made by that tree's runner), key order
    included; so do K's and the not-applicable scoring gates."""
    old = json.loads((Path(__file__).parent / "data" / "p24_old_gates_7d3f63f.json").read_text())
    for name, event in old["events"].items():
        v = gate.gate_verdict(event, tuple(old["start"]), old["nodes_world"], LINE_JUDGE)
        assert list(v.items()) == list(old["gate_verdict"][name].items()), name
        assert list(scoring.scoring_gate(v, "U").items()) == list(old["scoring_gate"][name].items()), name
    assert scoring.scoring_gate(gate.k_gate(), "K") == old["scoring_gate"]["K"]
    assert scoring.scoring_gate(gate.not_applicable_gate(), "U") == old["scoring_gate"]["not_applicable"]


# ----- P25: share 0.05 for new gates; the localizations' share ---------------------------------------------------------
def test_a_new_gate_is_judged_at_share_005_and_an_old_node_gate_at_02():
    """P25: the level's judge (``gate.ground_judge``) defaults to 0.05: on the 100 m line the radius around (50, 0)
    holds 5 m of walkway, 2.5 m, so a point 2 m off passes and one 3 m off fails (both passed at 0.2); a node-only row
    keeps nearest_nodes at 0.2; an unjudged map point names 0.05."""
    import inspect
    assert inspect.signature(gate.ground_judge).parameters["share"].default == 0.05
    near = gate.gate_verdict(_point(0.52, 1.0), (50.0, 0.0), None, LINE_JUDGE_005)
    far = gate.gate_verdict(_point(0.53, 1.0), (50.0, 0.0), None, LINE_JUDGE_005)
    assert (near["share"], near["r_m"], near["pass"], far["pass"]) == (0.05, 2.5, True, False)
    assert gate.gate_verdict(_point(0.53, 1.0), (50.0, 0.0), None, LINE_JUDGE)["pass"] is True
    assert gate.gate_verdict(_decision("b"), START, NODES_WORLD)["share"] == 0.2
    assert gate.gate_verdict(_point(0.5, 1.0), (50.0, 0.0), None, None)["share"] == 0.05


def test_a_localizing_run_records_the_share_its_points_were_judged_at():
    """P25: recorded_localizations names its judge's share; localizations_share reads it for the row guard (none for
    node rows, or a record of P24 that names none)."""
    from mapnav_runner import truth
    traj = truth.trajectory_array([{"t": 0.0, "x": 50.0, "y": 0.0}, {"t": 10.0, "x": 50.0, "y": 0.0}])
    rec = scoring.recorded_localizations([{"t_s": 1.0, "map_point": [0.52, 1.0], "node": None}], traj, None,
                                         LINE_JUDGE_005)
    assert (rec["judged_by"], rec["share"], rec["first_wrong"]) == ("ground_share", 0.05, False)
    assert scoring.localizations_share(rec) == 0.05
    assert scoring.localizations_share({k: v for k, v in rec.items() if k != "share"}) is None
    assert scoring.localizations_share({"localizations": [{"node": "a", "true_node": "a"}]}) is None
    unjudged = scoring.recorded_localizations([{"t_s": 1.0, "map_point": [0.52, 1.0], "node": None}], traj, None, None)
    assert "judged_by" not in unjudged and "share" not in unjudged          # no judge: nothing judged, neither written
    assert unjudged["localizations"][0]["pass"] is None and scoring.localizations_judged_by(unjudged) is None


def _threshold_run(tmp_path, costs, rest=None, *, cap=1.0, force_one_more=False):
    """A real run ledger (its records folder under ``tmp_path``) charging frontier calls of ``costs`` USD under the
    cost cap ``cap`` until its threshold stops the next one (BudgetExceeded cost_threshold), then a session rest
    of ``rest``; ``force_one_more``: one more call recorded on the chain after the threshold, as a harness that
    went round its ledger would leave it (written into the events folder the way Ledger.record writes)."""
    from mapnav_toolkit.runtime import BudgetExceeded, BudgetLimits, Ledger
    records = tmp_path / "method"
    ledger = Ledger(BudgetLimits(max_cost_usd=cap), records / "ledger")
    stopped = None
    for i, cost in enumerate(costs):
        try:                # the ledger checks the sum before a call and after recording one: either may stop it
            ledger.before_model_attempt("frontier:navigator", i)
            ledger.record_model_attempt({"stage": "frontier:navigator", "attempt": i,
                                         "usage": {"input_tokens": 3, "output_tokens": 0, "cost_usd": cost}})
        except BudgetExceeded as exc:
            stopped = str(exc)
            break
    if rest is not None:
        ledger.record_session_rest("frontier:navigator", {"input_tokens": 1, "output_tokens": 0, "cost_usd": rest})
    if force_one_more:
        events = records / "ledger" / "events"
        n = len(list(events.glob("*.json")))
        (events / f"{n:08d}.json").write_text(json.dumps({"sequence": n, "kind": "model_attempt_started",
                                                          "data": {"stage": "frontier:navigator", "attempt": 99}}))
    return records, ledger, stopped


def test_a_run_stopped_by_its_cost_threshold_kept_its_cost_cap(tmp_path):
    """Clean round, W8 (Gemini g3 finding 5): the cost cap is the ledger's stop threshold, checked before every call,
    so the call that crosses it and the session's rest go over it. Five old runs ended by their $5 threshold at $5.10
    to $5.18 were recorded over their cap (``ok`` false), like a run that broke it. Read against the ledger's chain,
    a run that started no call at or over the cap kept it; one that did (a harness going round its ledger) did not."""
    from types import SimpleNamespace
    from mapnav_runner import post_checks
    caps = {"max_wall_s": 900.0, "max_walk_m": 120.0, "max_model_calls": 20, "max_cost_usd": 1.0}
    spec = SimpleNamespace(caps=caps)
    result = {"usage_by_role": {"navigator": {"calls": 3, "cost_usd": 1.1, "calls_without_cost": 0}}}
    records, ledger, stopped = _threshold_run(tmp_path / "kept", [0.45, 0.45, 0.2, 0.3], rest=0.05)
    assert stopped == "cost_threshold" and ledger.summary()["known_cost_usd"] == pytest.approx(1.15)
    assert scoring.caps_check(caps, result, ledger.summary())["cost_usd"]["within"] is False    # the summary alone
    out = post_checks.caps_check(spec, result, records)
    assert out["cost_usd"]["priced"] == 1.15 and out["cost_usd"]["within"] is True and out["ok"] is True
    assert out["cost_usd"]["calls_started_at_or_over_cap"] == 0 and out["cost_usd"]["rule"] == scoring.COST_THRESHOLD_RULE
    records, ledger, _ = _threshold_run(tmp_path / "broke", [0.45, 0.45, 0.2, 0.3], rest=0.05, force_one_more=True)
    broke = post_checks.caps_check(spec, result, records)
    assert broke["cost_usd"]["within"] is False and broke["ok"] is False
    assert broke["cost_usd"]["calls_started_at_or_over_cap"] == 1
    records, ledger, stopped = _threshold_run(tmp_path / "under", [0.3, 0.3])                # the control: under it
    under = post_checks.caps_check(spec, result, records)
    assert stopped is None and under["cost_usd"] == {"priced": 0.6, "unpriced_calls": 0, "cap": 1.0, "within": True}


def test_the_calls_started_over_the_cap_are_counted_on_the_chain_in_sequence_order():
    def ev(seq, kind, cost=None):
        data = ({"record": {"usage": {"cost_usd": cost}}} if kind == "model_attempt_completed" else
                {"usage": {"cost_usd": cost}} if kind == "model_session_rest" else {})
        return {"sequence": seq, "kind": kind, "data": data}
    chain = [ev(0, "model_attempt_started"), ev(1, "model_attempt_completed", 0.6),
             ev(2, "model_attempt_started"), ev(3, "model_attempt_completed", None),     # unpriced: adds nothing
             ev(4, "model_attempt_started"), ev(5, "model_attempt_completed", 0.5),
             ev(6, "model_session_rest", 0.1), ev(7, "model_attempt_started")]
    assert scoring.calls_started_over_cap(list(reversed(chain)), 1.0) == 1          # read in sequence order
    assert scoring.calls_started_over_cap(chain[:7], 1.0) == 0
    assert scoring.calls_started_over_cap(chain, 1.25) == 0 and scoring.calls_started_over_cap(chain, 1.2) == 1   # at it: over
    assert scoring.calls_started_over_cap(chain, 0.6) == 3
    assert scoring.calls_started_over_cap(None, 1.0) is None and scoring.calls_started_over_cap(chain, None) is None


def test_the_caps_check_reads_a_ledger_stage_whose_usage_is_unknown_as_an_unknown_cost():
    """A real ledger with a priced decision stage beside a client stage found unknown (Ledger.record_usage_unknown): the caps check
    reports the cost unknown, never within on the other stage's priced sum alone; the same ledger before it is within (the control)."""
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    caps = {"max_wall_s": 900.0, "max_walk_m": 120.0, "max_model_calls": 20, "max_cost_usd": 1.0}
    ledger = Ledger(BudgetLimits())
    for stage, cost in (("frontier:navigator", 0.01), ("frontier:navigator", 0.01), ("jev-tool", 0.25)):
        ledger.before_model_attempt(stage, 0)
        ledger.record_model_attempt({"stage": stage, "attempt": 0, "usage": {"input_tokens": 3, "output_tokens": 0, "cost_usd": cost}})
    result = {"usage_by_role": {"navigator": {"calls": 2, "cost_usd": 0.02, "calls_without_cost": 0}}}
    assert scoring.caps_check(caps, result, ledger.summary())["cost_usd"]["within"] is True
    ledger.record_usage_unknown("frontier:navigator", "the client's session file was not there")
    out = scoring.caps_check(caps, result, ledger.summary())
    assert out["cost_usd"] == {"priced": None, "unpriced_calls": 2, "cap": 1.0, "within": None} and out["ok"] is None
