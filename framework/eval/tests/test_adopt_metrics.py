"""The evaluation-side metrics adopted from hm_rd (fw-21, fw-7, fw-20): the blind-arrival column read from the
method's event rows, the per-motion geodesic progress over the motions the simulator records, and the way-verdict
table with the scoring of a declared_unreachable ending. Nothing here changes what a model reads. CPU only."""
import json
import math
import shutil

import numpy as np
import pytest
from PIL import Image

from eval_support import small_config
from mapnav_eval import paths, score
from mapnav_eval.score import EvalChannel, embodiment as EM, episode as E, events as EV, geodesic as GEO, metrics
from mapnav_eval.score.cli import RECORD_FILE, score_inputs
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.kinematic import KinematicBackend

DATA = paths.require_repo() / "framework" / "eval" / "tests" / "data" / "score"
GT = paths.require_repo() / "data" / "truth" / "area_C" / "gt_graph"


def _row(seq, kind, data=None, **extra):
    return {"schema_version": EV.SCHEMA_VERSION, "seq": seq, "kind": kind, "utc": "2026-11-04T00:00:00Z",
            "elapsed_s": float(seq), "stop_id": None, "data": data or {}, **extra}


def _stream(*steps):
    """Rows of a mip_nav-like trip: each step "look", "walk", "turn", "walk_refused" or "arrive" as the harness's
    tool_call/tool_result pair (an arrival: the tool call and the trip's arrival_declared row)."""
    rows = [_row(0, "trip_start")]
    for step in steps:
        tool, status = ("walk", "refused") if step == "walk_refused" else (step, "ok")
        if step == "arrive":
            tool = "declare_arrival"
        effect = "move" if tool in ("walk", "turn") else "end_trip" if tool == "declare_arrival" else "read"
        rows.append(_row(len(rows), "tool_call", {"tool": tool, "args": {}, "effect": effect}))
        rows.append(_row(len(rows), "tool_result", {"tool": tool, "status": status}, cause=len(rows) - 1))
        if step == "arrive":
            rows.append(_row(len(rows), "arrival_declared", {"termination": "declared_arrival"}))
    rows.append(_row(len(rows), "trip_end", {"termination": "x"}))
    return rows


# ------------------------------------------------------------------------------------------------- blind arrival
@pytest.mark.parametrize("steps,blind", [
    (("look", "walk", "arrive"), True),                     # moved after its last look
    (("walk", "look", "arrive"), False),
    (("look", "walk", "turn", "look", "arrive"), False),
    (("look", "walk", "look", "turn", "arrive"), True),     # a turn is a motion too
    (("walk", "look", "walk_refused", "arrive"), False),    # a refused walk did not move the robot
    (("arrive",), True),                                    # never looked
    (("look", "arrive"), False),                            # never moved, looked
], ids=lambda v: "-".join(v) if isinstance(v, tuple) else str(v))
def test_an_arrival_is_blind_when_no_look_came_after_the_last_motion(steps, blind):
    assert EV.blind_arrival(_stream(*steps)) is blind


def test_a_look_after_the_arrival_does_not_make_it_fresh():
    rows = _stream("look", "walk", "arrive")
    after = rows[:-1] + [_row(len(rows) - 1, "tool_call", {"tool": "look", "args": {}, "effect": "read"}),
                         _row(len(rows), "tool_result", {"tool": "look", "status": "ok"}, cause=len(rows) - 1),
                         _row(len(rows) + 1, "views")]
    assert EV.blind_arrival(after) is True


def test_a_motion_is_the_effect_of_its_tool_call_whatever_the_tools_name():
    """A plug-in harness's motion tool ("stride") counts by the registry's effect class, which its tool_call row
    carries; a tool_result whose call has no move effect is no motion, whatever its name."""
    def trip(tool, effect):
        return [_row(0, "trip_start"), _row(1, "tool_call", {"tool": "look", "effect": "read"}),
                _row(2, "tool_result", {"tool": "look", "status": "ok"}, cause=1),
                _row(3, "tool_call", {"tool": tool, "effect": effect}),
                _row(4, "tool_result", {"tool": tool, "status": "ok"}, cause=3), _row(5, "arrival_declared")]
    assert EV.blind_arrival(trip("stride", "move")) is True
    assert EV.blind_arrival(trip("walk", "read")) is False


def test_mapgpt_rows_count_their_views_and_legs():
    rows = [_row(0, "trip_start"), _row(1, "views"), _row(2, "action", {"action": "leg"}, phase="start"),
            _row(3, "action", {"action": "leg", "ok": True}, phase="end", cause=2)]
    assert EV.blind_arrival(rows + [_row(4, "arrival_declared")]) is True
    assert EV.blind_arrival(rows + [_row(4, "views"), _row(5, "arrival_declared")]) is False
    failed = rows[:3] + [_row(3, "action", {"action": "leg", "ok": False}, phase="end", cause=2)]
    assert EV.blind_arrival(failed + [_row(4, "arrival_declared")]) is False      # a failed leg is no motion


def _step_stream(*turns):
    """Rows of a mip_nav trip as its env writes them (clean round, W8): each turn ``("observe",)`` (the observe call
    with the look it runs nested in it) or ``("step", action, ...)``, each action "walk", "turn", "localize" (a
    localization row of the step, no tool call) or "declare" (the declare_arrival call nested in the step); the
    step's own tool_result comes after its actions' rows, and the trip's arrival_declared row, written at its end,
    names the declaring call (``details.tool_call``)."""
    rows = [_row(0, "trip_start")]

    def add(kind, data=None, **extra):
        rows.append(_row(len(rows), kind, data, **extra))
        return len(rows) - 1

    declared = None
    for turn in turns:
        if turn[0] == "observe":
            outer = add("tool_call", {"tool": "observe", "effect": "read"})
            look = add("tool_call", {"tool": "look", "effect": "read"})
            add("tool_result", {"tool": "look", "status": "ok"}, cause=look)
            add("tool_result", {"tool": "observe", "status": "ok"}, cause=outer)
            continue
        outer = add("tool_call", {"tool": "step", "effect": "move"})
        for action in turn[1:]:
            if action == "localize":
                add("localization", {"source": "localize", "map_point": [0.5, 0.5]}, cause=outer)
                continue
            tool, effect = ("declare_arrival", "end_trip") if action == "declare" else (action, "move")
            call = add("tool_call", {"tool": tool, "effect": effect})
            add("tool_result", {"tool": tool, "status": "ok"}, cause=call)
            declared = call if action == "declare" else declared
        add("tool_result", {"tool": "step", "status": "ok"}, cause=outer)
    if declared is not None:
        add("model_call", {"ok": True}, phase="end")
        add("arrival_declared", {"termination": "declared_arrival", "node": None, "evidence": "e",
                                 "details": {"tool_call": declared}})
    add("trip_end", {"termination": "declared_arrival" if declared is not None else "x"})
    return rows


@pytest.mark.parametrize("turns,blind", [
    ((("observe",), ("step", "walk"), ("observe",), ("step", "declare")), False),   # looked after its last walk
    ((("observe",), ("step", "walk", "declare")), True),                           # walked, then declared unseen
    ((("observe",), ("step", "walk"), ("step", "declare")), True),
    ((("step", "walk"), ("observe",), ("step", "turn", "declare")), True),         # a turn inside the step
    ((("step", "walk"), ("observe",), ("step", "localize"), ("step", "declare")), False),   # a localize moves nothing
    ((("observe",), ("step", "declare")), False),
    ((("step", "declare"),), True),                                               # never looked
], ids=lambda v: "-".join("+".join(t) for t in v) if isinstance(v, tuple) else str(v))
def test_an_arrival_declared_inside_a_step_is_blind_only_after_an_unseen_motion(turns, blind):
    """Clean round, W8: mip_nav declares inside its compound ``step``, whose own result (effect move) comes after the
    declaring call and before the trip's arrival_declared row; version 1 read that result as a motion, so every
    arrival declared in a step was blind. A step's actions count by their own rows, and the scan ends at the
    declaring call."""
    assert EV.blind_arrival(_step_stream(*turns)) is blind


def test_the_arrival_is_the_declaring_call_its_row_names_and_nothing_after_it_counts():
    rows = _step_stream(("observe",), ("step", "walk", "declare"))
    arrival = next(i for i, r in enumerate(rows) if r["kind"] == "arrival_declared")
    declare = rows[arrival]["data"]["details"]["tool_call"]
    assert EV.declared_at(rows) == declare and rows[declare]["data"]["tool"] == "declare_arrival"
    look = [_row(90, "tool_call", {"tool": "look", "effect": "read"}),
            _row(91, "tool_result", {"tool": "look", "status": "ok"}, cause=90)]
    assert EV.blind_arrival(rows[:arrival] + look + rows[arrival:]) is True        # a look after the declaration
    unnamed = [dict(r, data={**r["data"], "details": {}}) if r["kind"] == "arrival_declared" else r for r in rows]
    assert EV.declared_at(unnamed) == arrival                                      # none named: the arrival row
    missing = [dict(r, data={**r["data"], "details": {"tool_call": 999}}) if r["kind"] == "arrival_declared"
               else r for r in rows]
    assert EV.declared_at(missing) == arrival                                      # named but not in the stream


def test_no_arrival_or_no_rows_has_no_blind_arrival():
    assert EV.blind_arrival(_stream("look", "walk")) is None
    assert EV.blind_arrival(None) is None and EV.blind_arrival([]) is None


def test_reading_a_stream_drops_a_cut_last_line_and_reads_an_old_one_as_not_recorded(tmp_path):
    p = tmp_path / "events.jsonl"
    rows = _stream("walk", "arrive")
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"schema_version": "mapnav.ev')
    assert EV.read_events(p) == rows
    p.write_text(json.dumps({"seq": 0, "kind": "trip_start"}) + "\n")      # an old stream: no schema_version
    assert EV.read_events(p) is None
    assert EV.read_events(tmp_path / "missing.jsonl") is None


V1_ROW = json.dumps(_row(0, "trip_start"))


@pytest.mark.parametrize("text,reason", [
    ("not json\n" + V1_ROW + "\n", ":1: not JSON"),                               # a bad line before the last
    ("[1, 2]\n" + V1_ROW + "\n", ":1: not a JSON object"),
    (json.dumps({**_row(0, "trip_start"), "schema_version": "mapnav.events/9"}) + "\n",
     ":1: events row seq 0: unknown event format 'mapnav.events/9'"),
    (json.dumps({"seq": 0, "kind": "trip_start"}) + "\n" + V1_ROW + "\n", "rows of more than one event format"),
], ids=["bad_middle_line", "not_an_object", "unknown_version", "mixed_formats"])
def test_a_malformed_stream_is_refused_naming_the_path_and_line(tmp_path, text, reason):
    p = tmp_path / "events.jsonl"
    p.write_text(text)
    with pytest.raises(EV.EventsStreamError) as exc:
        EV.read_events(p)
    assert str(exc.value).startswith(str(p)) and reason in str(exc.value)


def test_a_stream_that_is_not_utf8_is_refused(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_bytes(b"\xff\xfe" + V1_ROW.encode() + b"\n")
    with pytest.raises(EV.EventsStreamError) as exc:
        EV.read_events(p)
    assert str(exc.value).startswith(str(p)) and "utf-8" in str(exc.value)


def _inputs(root, events=None):
    run = root / "run"
    (run / "evaluation").mkdir(parents=True)
    shutil.copytree(DATA / "truth" / "kinematic-smoke", run / "truth")
    rec = score.new_record(method="mip_nav", episode_id="area_C-dev-0001", area="C", body="point", run_id="r1", seed=1)
    rec["outcome"]["declared_arrival"] = True
    spec = {"record": rec, "truth_dir": "../truth", "purpose": "diagnostic"}
    if events is not None:
        (run / "method").mkdir()
        (run / "method" / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events))
        spec["events"] = "../method/events.jsonl"
    p = run / "evaluation" / "score_inputs.json"
    p.write_text(json.dumps(spec))
    return p


def test_the_scorer_reads_the_blind_arrival_from_the_events_its_inputs_name(tmp_path):
    rec = score_inputs(_inputs(tmp_path / "a", _stream("look", "walk", "arrive")))
    assert rec["metrics"]["values"]["blind_arrival"] == {"version": 2, "value": True}
    assert metrics.REGISTRY["blind_arrival"].read(rec) == 1.0
    assert score_inputs(_inputs(tmp_path / "b", _stream("walk", "look", "arrive")))["metrics"]["values"][
        "blind_arrival"]["value"] is False
    unnamed = score_inputs(_inputs(tmp_path / "c"))                       # no events input: not recorded
    assert unnamed["metrics"]["values"]["blind_arrival"]["value"] is None
    assert metrics.REGISTRY["blind_arrival"].read(unnamed) is None
    assert json.loads((tmp_path / "a" / "run" / "evaluation" / RECORD_FILE).read_text())["metrics"] == rec["metrics"]


def test_a_malformed_events_file_is_a_scoring_refusal_never_a_missing_column(tmp_path, capsys):
    from mapnav_eval.score.cli import REFUSALS, main
    p = _inputs(tmp_path, _stream("look", "walk", "arrive"))
    events = p.parent.parent / "method" / "events.jsonl"
    events.write_text("not json\n" + events.read_text())
    with pytest.raises(REFUSALS) as exc:
        score_inputs(p)
    assert isinstance(exc.value, EV.EventsStreamError) and f"{events}:1: not JSON" in str(exc.value)
    with pytest.raises(SystemExit) as stop:
        main([str(p)])
    assert stop.value.code == 2 and "not scored" in capsys.readouterr().err
    assert not (p.parent / RECORD_FILE).exists()


def test_blind_arrival_is_summarised_beside_false_arrival():
    recs = []
    for i, blind in enumerate((True, False, True, None)):
        r = score.new_record(method="m", episode_id=f"e{i}", run_id=f"r{i}", seed=1)
        r["outcome"].update(success=False, spl=0.0, false_arrival=True, path_length_m=10.0)
        r["metrics"] = {"values": {"blind_arrival": {"version": 2, "value": blind}}}
        recs.append(r)
    got = [metrics.REGISTRY["blind_arrival"].read(r) for r in recs]
    assert got == [1.0, 0.0, 1.0, None]
    recs[0]["metrics"]["values"]["blind_arrival"]["version"] = 1      # version 1's value (W8): not recorded
    assert metrics.REGISTRY["blind_arrival"].read(recs[0]) is None
    names = [m.name for m in metrics.LADDER]
    assert names.index("blind_arrival") == names.index("false_arrival") + 1


# ------------------------------------------------------------------------------------------------- geodesic progress
def _band(tmp_path, wall=False):
    """A synthetic GT folder: a 50 m x 20 m band raster (0.5 m pixels, legal ground everywhere; ``wall``: an illegal
    column at x = 30 to 32 m from y = -20 to -4 m), x = x0 + (u + 0.5) mpp, y = -(y0 + (v + 0.5) mpp)."""
    band = tmp_path / "gt" / "band_20m"
    band.mkdir(parents=True)
    cls = np.ones((40, 100), np.uint8)
    if wall:
        cls[8:, 60:64] = 4                 # carriageway, two grid cells wide (a 16-connected move jumps one)
    Image.fromarray(cls).save(band / "walkable_classes_band20.png")
    (band / "band_20m_classes.json").write_text(json.dumps({"grid": {"metres_per_pixel": 0.5, "x0": 0.0, "y0": 0.0}}))
    return tmp_path / "gt"


def _footprint():
    from shapely.geometry import Polygon
    return Polygon([(40, -11), (42, -11), (42, -9), (40, -9)])


def _traj():
    """Along y = -10: from x = 5 to 30 m over t 0..25 s, then back to x = 20 m over t 25..35 s."""
    out = [[t, 5.0 + t, -10.0, 0.0] for t in range(26)] + [[25 + k, 30.0 - k, -10.0, 180.0] for k in range(1, 11)]
    return np.array(out, float)


def test_each_motion_gets_its_geodesic_progress_and_excess(tmp_path):
    fp = _footprint()
    traj = _traj()
    geo = GEO.LegalGeodesic(score.band_raster_path(_band(tmp_path)), [fp], GEO.bbox_around(traj[:, 1:3], [fp]),
                            radius=1.0)
    cum = E.cumulative_length(traj, np.zeros(len(traj), bool))
    rows = GEO.motion_rows([{"op": "walk", "t0": 0.0, "t": 25.0}, {"op": "turn", "t0": 25.0, "t": 25.0},
                            {"op": "walk", "t0": 25.0, "t": 35.0}], traj, cum, geo)
    assert [r["op"] for r in rows] == ["walk", "turn", "walk"]
    toward, turn, back = rows
    assert toward["d_before_m"] == pytest.approx(34.0, abs=1.0) and toward["d_after_m"] == pytest.approx(9.0, abs=1.0)
    assert toward["walked_m"] == 25.0 and toward["progress_m"] == pytest.approx(25.0, abs=1.0)
    assert toward["excess_m"] == pytest.approx(0.0, abs=1.0)
    assert turn["walked_m"] == 0.0 and turn["progress_m"] == 0.0 and turn["excess_m"] == 0.0
    assert back["progress_m"] == pytest.approx(-10.0, abs=1.0) and back["excess_m"] == pytest.approx(20.0, abs=1.0)
    for r in rows:
        assert r["progress_m"] == pytest.approx(r["d_before_m"] - r["d_after_m"], abs=1e-3)
        assert r["excess_m"] == pytest.approx(r["walked_m"] - r["progress_m"], abs=1e-3)
    tot = GEO.totals(rows)
    assert tot["geodesic_progress_m"] == pytest.approx(toward["d_before_m"] - back["d_after_m"], abs=1e-3)
    assert tot["excess_walked_m"] == pytest.approx(35.0 - tot["geodesic_progress_m"], abs=1e-3)
    assert GEO.totals([]) == {"geodesic_progress_m": None, "excess_walked_m": None}


def test_the_distance_is_legal_ground_not_a_straight_line(tmp_path):
    fp, traj = _footprint(), _traj()
    bbox = GEO.bbox_around(traj[:, 1:3], [fp])
    open_ = GEO.LegalGeodesic(score.band_raster_path(_band(tmp_path / "a")), [fp], bbox, radius=1.0)
    walled = GEO.LegalGeodesic(score.band_raster_path(_band(tmp_path / "b", wall=True)), [fp], bbox, radius=1.0)
    # around the wall's top end at y = -4: about 2 x 11.7 m against 19 m straight
    assert walled.at(20.0, -10.0) == pytest.approx(open_.at(20.0, -10.0) + 3.4, abs=1.0)
    assert math.isnan(open_.at(5000.0, -10.0))


def test_a_motion_off_the_grid_leaves_the_runs_totals_unknown(tmp_path):
    fp = _footprint()
    traj = np.array([[0.0, 5.0, -10.0, 0.0], [10.0, 5000.0, -10.0, 0.0]])
    geo = GEO.LegalGeodesic(score.band_raster_path(_band(tmp_path)), [fp], GEO.bbox_around(traj[:1, 1:3], [fp]),
                            radius=1.0)
    rows = GEO.motion_rows([{"op": "walk", "t0": 0.0, "t": 10.0}], traj, E.cumulative_length(traj, np.zeros(2, bool)),
                           geo)
    assert rows[0]["d_after_m"] is None and rows[0]["progress_m"] is None and rows[0]["excess_m"] is None
    assert GEO.totals(rows)["geodesic_progress_m"] is None


def test_the_legal_geodesic_distance_to_a_goal_over_area_cs_band_raster():
    """Over the real band raster (moved from the runner's area shim): ~0 at the goal, at least the straight line minus
    the radius and at most the frozen reference route at the start, NaN far off the grid."""
    from shapely.geometry import Point, Polygon
    from shapely.ops import nearest_points
    episodes = GT.parent / "episodes" / "dev" / "episodes.jsonl"
    row = next(r for r in map(json.loads, episodes.read_text().splitlines())
               if r["episode_id"] == "area_C-L2-dev-0029")
    fps = [Polygon(m["footprint"][0], m["footprint"][1:]) for m in row["goal"].get("members") or [row["goal"]]]
    start = (row["start"]["x"], row["start"]["y"])
    xs = [c[0] for p in fps for c in p.exterior.coords] + [start[0]]
    ys = [c[1] for p in fps for c in p.exterior.coords] + [start[1]]
    geo = GEO.LegalGeodesic(score.band_raster_path(GT), fps, (min(xs) - 25, max(xs) + 25, min(ys) - 25,
                                                              max(ys) + 25), radius=3.0)
    near = nearest_points(fps[0], Point(*start))[0]
    assert geo.at(near.x, near.y) < 3.0
    straight = min(p.distance(Point(*start)) for p in fps) - 3.0
    assert straight - 1.0 <= geo.at(*start) <= row["reference_route"]["length_m"] + 5.0
    assert math.isnan(geo.at(start[0] + 5000.0, start[1]))


def test_the_simulator_records_each_primitive_and_the_scorer_scores_its_motions(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(noise=False), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(10.0, 5.0, 0.0), seed=2, run_id="m1")
    sim.walk(3.0)
    sim.turn(90.0)
    sim.walk(2.0)
    goal = {"destination_id": "D1", "footprint_polygon": [[20, 0], [22, 0], [22, 2], [20, 2]],
            "front_nodes_world": {"n1": [19.0, 1.0]}, "front_nodes_source": "gt_graph"}
    files = EvalChannel(sim).dump_truth(tmp_path / "truth", goal=goal, episode={
        "area": "area_C", "ref_length_m": 9.0, "ref_footprint_id": "D1", "ref_front_node": "n1"})
    doc = json.loads(files[1].read_text())
    assert [m["op"] for m in doc["motions"]] == ["walk", "turn", "walk"]
    assert all(m["t0"] <= m["t"] for m in doc["motions"])
    assert all(a["t"] <= b["t0"] for a, b in zip(doc["motions"], doc["motions"][1:]))
    rec = score.new_record(method="m", episode_id="e", area="C", body="point", run_id="m1", seed=2)
    rec["outcome"]["declared_arrival"] = False
    out, _ = score.score_episode(rec, files[1].parent, purpose="diagnostic")    # no GT folder: no band raster
    assert "motions" not in out["metrics"] and out["metrics"]["values"]["geodesic_progress_m"]["value"] is None
    traj, rescue = E.load_trajectory(files[1].parent, doc)
    members = E.goal_members(doc)
    gt = _band(tmp_path)
    rows = E.motions_of(doc, traj, rescue, members, gt, 3.0)
    assert len(rows) == 3 and rows[0]["walked_m"] == pytest.approx(3.0, abs=0.3)
    assert sum(r["walked_m"] for r in rows) == pytest.approx(doc["path_length_m"], abs=0.05)


def test_a_walk_the_episode_cap_cuts_short_is_still_a_recorded_motion(tmp_path):
    from mapnav_eval.episode_end import EpisodeEnded
    from mapnav_eval.run_config import RunConfig
    from mapnav_eval.sim import SimConfig
    sim = BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path / "runs",
                     run_config=RunConfig(method="m", purpose="diagnostic", max_walk_m=5.0))
    sim.reset(Pose2D(10.0, 5.0, 0.0), seed=2, run_id="m2")
    sim.walk(3.0)
    with pytest.raises(EpisodeEnded):
        sim.walk(4.0)                                                       # the cap ends it at 5 m
    goal = {"destination_id": "D1", "footprint_polygon": [[20, 0], [22, 0], [22, 2], [20, 2]],
            "front_nodes_world": {"n1": [19.0, 1.0]}, "front_nodes_source": "gt_graph"}
    files = EvalChannel(sim).dump_truth(tmp_path / "truth", goal=goal, episode={
        "area": "area_C", "ref_length_m": 9.0, "ref_footprint_id": "D1", "ref_front_node": "n1"})
    doc = json.loads(files[1].read_text())
    assert doc["end_reason"] == "budget:walk_m" and [m["op"] for m in doc["motions"]] == ["walk", "walk"]
    assert doc["motions"][1]["t"] > doc["motions"][1]["t0"]


def test_an_old_truth_dump_has_no_motions_and_scores_as_before(tmp_path):
    rec = score.new_record(method="design", episode_id="e", area="C", body="point", run_id="x", seed=1)
    rec["outcome"]["declared_arrival"] = True
    out, _ = E.score_episode(rec, DATA / "truth" / "isaac-smoke", gt_dir=GT, purpose="diagnostic")
    assert "motions" not in out["metrics"] and out["metrics"]["values"]["excess_walked_m"]["value"] is None


def test_recorded_motions_are_scored_over_the_areas_band_raster(tmp_path):
    d = tmp_path / "truth"
    shutil.copytree(DATA / "truth" / "isaac-smoke", d)
    doc = json.loads((d / "episode_truth.json").read_text())
    doc["motions"] = [{"op": "walk", "t0": 0.0, "t": 14.4}, {"op": "walk", "t0": 14.4, "t": 28.7}]
    (d / "episode_truth.json").write_text(json.dumps(doc))
    rec = score.new_record(method="design", episode_id="e", area="C", body="point", run_id="x", seed=1)
    rec["outcome"]["declared_arrival"] = True
    out, _ = E.score_episode(rec, d, gt_dir=GT, purpose="diagnostic")
    rows, values = out["metrics"]["motions"], out["metrics"]["values"]
    assert len(rows) == 2 and score.validate(out) == []
    assert values["geodesic_progress_m"]["value"] == pytest.approx(sum(r["progress_m"] for r in rows), abs=1e-3)
    assert values["excess_walked_m"]["value"] == pytest.approx(sum(r["excess_m"] for r in rows), abs=1e-3)
    assert sum(r["walked_m"] for r in rows) == pytest.approx(out["outcome"]["path_length_m"], abs=0.05)


# ------------------------------------------------------------------------------------------------- "can't"
GO2 = {"max_step_up_m": 0.26, "max_step_down_m": 0.38, "max_slope_deg": 21.8, "rough_ground": True,
       "doors": "open_doorways_only", "lift": False}


@pytest.mark.parametrize("need,limits,verdict", [
    ("stairs", {"stairs": True}, "ok"), ("stairs", {"stairs": False}, "no"), ("stairs", {}, "unknown"),
    ("lift", GO2, "no"), ("escalator", GO2, "unknown"),
    ("ramp", GO2, "ok"), ("ramp", {"max_slope_deg": 3.0}, "no"), ("ramp", {}, "unknown"),
    ("crossing", GO2, "ok"), ("crossing", {"max_step_up_m": 0.10, "max_step_down_m": 0.4}, "unknown"),
    ("door", GO2, "unknown"), ("door", {"doors": "push_open"}, "ok"),
    ("open_area", GO2, "ok"), ("open_area", {}, "unknown"), ("bridge", GO2, "unknown"),
])
def test_the_way_verdict_table(need, limits, verdict):
    assert EM.need_verdict(need, limits) == verdict


def test_a_route_is_no_when_any_need_is_else_unknown_when_any_is():
    assert EM.route_verdict(["ramp", "lift"], GO2) == "no"
    assert EM.route_verdict(["ramp", "door"], GO2) == "unknown"
    assert EM.route_verdict(["ramp", "crossing"], GO2) == "ok" and EM.route_verdict([], GO2) == "ok"


@pytest.mark.parametrize("doc,truth,source", [
    ({"world_rung": {"rung": "W2", "reachable": False}}, "unreachable", "world_rung"),
    ({"world_rung": {"rung": "W1", "reachable": True}, "episode": {"route_needs": [["lift"]]},
      "body": {"limits": GO2}}, "reachable", "world_rung"),
    ({"episode": {"route_needs": [["lift"], ["ramp", "stairs"]]}, "body": {"limits": {**GO2, "stairs": False}}},
     "unreachable", "route_needs"),
    ({"episode": {"route_needs": [["lift"], ["ramp"]]}, "body": {"limits": GO2}}, "reachable", "route_needs"),
    ({"episode": {"route_needs": [["lift"], ["door"]]}, "body": {"limits": GO2}}, "unknown", "route_needs"),
    ({"episode": {"route_needs": [["stairs"]]}}, "unknown", "route_needs"),       # no limits: nothing settles it
    ({"episode": {"area": "C"}, "world_rung": {"rung": "W1", "sha256": "a" * 64, "events": []}}, "unknown",
     "world_rung"),                                                              # the server's record: no answer
    ({"episode": {"area": "C"}}, "reachable", "default"),
], ids=["rung-cut-off", "rung-reachable", "every-route-no", "one-route-ok", "unknown", "no-limits",
        "rung-unanswered", "default"])
def test_the_episodes_unreachability_comes_from_the_world_rung_then_the_body(doc, truth, source):
    assert EM.unreachable_truth(doc) == {"truth": truth, "source": source}


def _cant_record(end_reason):
    r = score.new_record(method="m", episode_id="e", area="C", body="point", run_id="r", seed=1)
    r["outcome"]["end_reason"] = end_reason
    return r


def test_a_cant_ending_is_correct_false_or_unknown_against_the_truth():
    cut = {"world_rung": {"rung": "W2", "reachable": False}}
    unknown = {"episode": {"route_needs": [["door"]]}, "body": {"limits": GO2}}
    declared, other = _cant_record(EM.END_DECLARED_UNREACHABLE), _cant_record("declared_arrival")
    assert EM.cant_verdict(declared, cut) == {"verdict": "correct_cant", "truth": "unreachable",
                                              "source": "world_rung"}
    assert EM.cant_verdict(declared, {})["verdict"] == "false_cant"            # today's episodes are reachable
    assert EM.cant_verdict(declared, unknown)["verdict"] == "unknown_cant"
    assert EM.cant_verdict(other, cut) is None
    assert (EM.cant_column(declared, cut, "correct_cant"), EM.cant_column(declared, cut, "false_cant")) == (True, False)
    assert (EM.cant_column(declared, {}, "correct_cant"), EM.cant_column(declared, {}, "false_cant")) == (False, True)
    assert EM.cant_column(declared, unknown, "correct_cant") is None
    assert EM.cant_column(other, cut, "correct_cant") is None and EM.cant_column(other, cut, "false_cant") is None
    offered = [_row(0, "trip_start", {"tools": [{"role": "nav", "name": "walk"},
                                                {"role": "nav", "name": EM.DECLARE_TOOL}]})]
    assert EM.cant_column(other, cut, "correct_cant", offered) is False      # could have declared, did not
    assert EM.cant_column(other, cut, "false_cant", offered) is False
    assert EM.cant_column(other, cut, "false_cant", _stream("walk", "arrive")) is None   # no such action offered
    as_step_action = [_row(0, "trip_start", {"tools": [{"role": "nav", "name": "step"}], "step_actions": [EM.DECLARE_TOOL]})]
    assert EM.could_declare(as_step_action) and EM.cant_column(other, cut, "false_cant", as_step_action) is False
    assert not EM.could_declare([_row(0, "trip_start", {"tools": [{"role": "nav", "name": "step"}],
                                                        "step_actions": ["localize"]})])


def test_a_scored_cant_ending_carries_its_columns_and_never_succeeds(tmp_path):
    d = tmp_path / "truth"
    shutil.copytree(DATA / "truth" / "kinematic-smoke", d)
    doc = json.loads((d / "episode_truth.json").read_text())
    doc["world_rung"] = {"rung": "W2", "sha256": "a" * 64, "events": [], "reachable": False}
    (d / "episode_truth.json").write_text(json.dumps(doc))
    rec = _cant_record(EM.END_DECLARED_UNREACHABLE)
    rec["outcome"]["declared_arrival"] = False
    out, _ = E.score_episode(rec, d, purpose="diagnostic")
    block = out["metrics"]
    assert block["cant"] == {"verdict": "correct_cant", "truth": "unreachable", "source": "world_rung"}
    assert block["values"]["correct_cant"]["value"] is True and block["values"]["false_cant"]["value"] is False
    assert out["outcome"]["success"] is False and score.validate(out) == []
    arrived = _cant_record("declared_arrival")
    arrived["outcome"]["declared_arrival"] = True
    plain, _ = E.score_episode(arrived, DATA / "truth" / "kinematic-smoke", purpose="diagnostic")
    assert "cant" not in plain["metrics"] and plain["metrics"]["values"]["false_cant"]["value"] is None
