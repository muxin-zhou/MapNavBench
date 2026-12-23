"""The perception probe (``mapnav_eval.probes``, fw-23): frames captured along a route on the CPU world, labelled
from truth, asked of a tool that serves recorded answers, and scored. No model call; the paid tool is refused."""
import json
from pathlib import Path

import pytest
from shapely.geometry import LineString, Polygon

from eval_support import small_config
from mapnav_eval.probes import capture as C, describe as DS, labels as L, replay as R, scoring as S
from mapnav_eval.score import EvalChannel, SpecRefused
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.kinematic import KinematicBackend

VIEWS = {"front": (0.0, 90.0), "right": (90.0, 90.0), "back": (180.0, 90.0), "left": (270.0, 90.0)}
ROUTE = LineString([(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)])
GOAL = Polygon([(19.0, 22.0), (21.0, 22.0), (21.0, 24.0), (19.0, 24.0)])
PARSE = {"nodes": [{"id": "J1", "label": "Fountain junction", "names": ["the fountain", "Fountain Junction"]},
                   {"id": "D", "label": "Library, about 30 m past the gate", "names": ["the 20 metre tower"]}]}
TARGETS = [L.named_target(PARSE, "J1", "decision", (20.0, 0.0)),
           L.named_target(PARSE, "D", "destination", (20.0, 21.0), GOAL)]
TRUTH_KEYS = ("truth", "truth_offered", "d_target_m", "node_id", "target_kind", "role", "frame", "k", "episode_id",
              "dropped_distance_phrases")


# ------------------------------------------------------------------------------------------------- labels
def test_bearings_are_clockwise_from_the_heading():
    assert L.bearing_cw((0, 0), 0.0, (10, 0)) == pytest.approx(0.0)
    assert L.bearing_cw((0, 0), 0.0, (0, -10)) == pytest.approx(90.0)       # on the right
    assert L.bearing_cw((0, 0), 90.0, (-10, 0)) == pytest.approx(-90.0)     # facing +y, -x is on the left
    assert L.in_view(40.0, 0.0, 90.0) and not L.in_view(50.0, 0.0, 90.0)


def test_a_footprint_straddling_a_view_is_in_it_without_a_vertex_inside():
    wide = Polygon([(10, -30), (11, -30), (11, 30), (10, 30)])             # spans the front view, corners outside it
    assert L.footprint_in_view(wide, (0, 0), 0.0, 0.0, 10.0)
    assert not L.footprint_in_view(wide, (0, 0), 0.0, 180.0, 90.0)
    assert L.footprint_in_view(wide, (10.5, 0.0), 0.0, 180.0, 10.0)        # inside it: in every view


def test_the_labels_and_schedule_follow_the_targets_along_the_route():
    rules = L.Rules(dest_reach_m=3.0, project_window_m=20.0)            # frames up to 16 m apart
    poses = [{"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, {"x": 16.0, "y": 0.0, "yaw_deg": 0.0},
             {"x": 20.0, "y": 4.0, "yaw_deg": 90.0}, {"x": 20.0, "y": 20.0, "yaw_deg": 90.0}]
    rows = L.label_frames([{"index": i, "true_pose": p} for i, p in enumerate(poses)], TARGETS, ROUTE, VIEWS, rules)
    by = {(r["frame"], r["node_id"]): r for r in rows}
    assert [r["s_robot_m"] for r in rows if r["node_id"] == "J1"] == [0.0, 16.0, 24.0, 40.0]
    assert by[0, "J1"]["seen"] and not by[0, "J1"]["reach"] and by[0, "J1"]["search_state"] == "seen"
    assert by[1, "J1"]["reach"] and by[1, "J1"]["approach_state"] == "reached"      # within 5 m of the node
    assert by[2, "J1"]["reach"] and not by[2, "J1"]["passed"]                      # 4 m beyond it, within 5 m
    assert by[3, "J1"]["passed"] and by[3, "J1"]["search_state"] == "too_far"     # at the next target's mark
    assert by[0, "D"]["d_target_m"] == pytest.approx(29.069, abs=0.01)     # to (19, 22)
    assert by[0, "D"]["search_state"] == "seen"                  # within 30 m, whatever is between: the proxy
    assert by[3, "D"]["reach"] and by[3, "D"]["approach_state"] == "reached"
    assert by[1, "J1"]["steer_route"] == "ahead" and by[2, "D"]["steer_target"] == "ahead"
    assert by[0, "J1"]["in_view"] == {"front": True, "right": False, "back": False, "left": False}
    current = [(r["frame"], r["node_id"], r["phase"]) for r in rows if r["current"]]
    assert current == [(0, "J1", "search"), (1, "J1", "approach"), (2, "D", "search"), (3, "D", "approach")]


def test_a_route_that_folds_back_is_projected_near_the_last_arc_length():
    fold = LineString([(0, 0), (10, 0), (10, 1), (0, 1)])
    poses = [{"x": x, "y": 0.0} for x in (0.0, 4.0, 8.0)] + [{"x": 10.0, "y": 0.5}] + \
            [{"x": x, "y": 1.0} for x in (8.0, 4.0)]
    assert L.arc_lengths(poses, fold, window_m=4.5) == pytest.approx([0.0, 4.0, 8.0, 10.5, 13.0, 17.0])


# ------------------------------------------------------------------------------------------------- capture
def test_frames_are_captured_along_the_route_on_the_cpu_world(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(noise=False), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="p1")
    route = LineString([(0.0, 0.0), (12.0, 0.0), (12.0, 8.0)])
    got = C.capture_along(sim, EvalChannel(sim), route, tmp_path / "cap", plan=C.Plan(step_m=4.0, lookahead_m=4.0))
    frames = [json.loads(line) for line in (tmp_path / "cap" / "frames.jsonl").read_text().splitlines()]
    assert got["ended"] == "route_end" and got["frames"] == len(frames) >= 5
    assert [f["index"] for f in frames] == list(range(len(frames)))
    assert frames[-1]["remaining_m"] < 1.0 and frames[-1]["true_pose"]["y"] == pytest.approx(8.0, abs=1.0)
    assert all(f["views"] and all(Path(v["image_path"]).is_file() for v in f["views"])
               for f in frames)
    rows = L.label_frames(frames, [L.Target("D", "destination", (12.0, 9.0), Polygon(
        [(11, 9), (13, 9), (13, 10), (11, 10)]))], route, VIEWS, L.Rules())
    assert rows[-1]["reach"] is True and rows[0]["reach"] is False


def test_the_planned_step_turns_toward_the_route_ahead():
    move = C.plan_step(ROUTE, {"x": 18.0, "y": 0.0, "yaw_deg": 0.0}, 18.0, C.Plan(lookahead_m=4.0))
    assert move["s"] == pytest.approx(18.0) and move["remaining_m"] == pytest.approx(22.0)
    assert move["turn_ccw_deg"] == pytest.approx(45.0, abs=0.5)             # (20, 2) ahead: half left
    assert not move["done"] and move["walk_m"] == 4.0


# ------------------------------------------------------------------------------------------------- questions, replay, score
def _labelled():
    poses = [{"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, {"x": 16.0, "y": 0.0, "yaw_deg": 0.0},
             {"x": 20.0, "y": 4.0, "yaw_deg": 90.0}, {"x": 20.0, "y": 20.0, "yaw_deg": 90.0}]
    frames = [{"index": i, "true_pose": p, "views": [{"view_id": "front", "image_path": f"f{i}.png"}]}
              for i, p in enumerate(poses)]
    return frames, L.label_frames(frames, TARGETS, ROUTE, VIEWS, L.Rules(project_window_m=20.0))


def test_questions_carry_their_options_and_truth():
    _, rows = _labelled()
    qs = R.questions(rows, episode_id="e1")
    assert len(qs) == 8 and {q["kind"] for q in qs} == {"state", "steer"}
    first = qs[0]
    assert first["question_id"] == "e1:0000:k1:search:state" and first["truth"] == "seen"
    assert first["options"] == ["seen", "not_seen", "too_far"] and first["truth_offered"]
    dest_search = next(q for q in qs if q["target_kind"] == "destination" and q["kind"] == "state"
                       and q["phase"] == "search")
    assert "too_far" not in dest_search["options"]                         # a destination is never too far
    probes = R.questions(rows, episode_id="e1", mode="probes")
    assert {q["role"] for q in probes} == {"current", "probe"} and len(probes) > len(qs)
    with pytest.raises(SpecRefused) as exc:
        R.questions(rows, episode_id="e1", mode="all")
    assert exc.value.code == "probe.mode"


def test_a_replay_of_recorded_answers_is_scored(tmp_path):
    frames, rows = _labelled()
    qs = R.questions(rows, episode_id="e1")
    recorded = {q["question_id"]: q["truth"] for q in qs}
    wrong = qs[0]["question_id"]                                           # truth "seen": the tool says not_seen
    recorded[wrong] = "not_seen"
    del recorded[qs[1]["question_id"]]                                     # one question unanswered: an error row
    tool = R.RecordedTool(recorded)
    assert R.estimate(qs, max_checks=5) == {"checks": 5, "questions": 8, "usd": None}
    assert R.estimate(qs, usd_per_check=0.01)["usd"] == 0.08
    first = R.replay(qs, {"e1": {f["index"]: f for f in frames}}, tool, tmp_path, max_checks=5)
    again = R.replay(qs, {"e1": {f["index"]: f for f in frames}}, tool, tmp_path)   # resumes: only the rest
    assert first == {"asked": 5, "errors": 1, "already_done": 0} and again == {"asked": 3, "errors": 0,
                                                                              "already_done": 5}
    answers = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == 8 and sorted(a["question_id"] for a in answers) == sorted(q["question_id"] for q in qs)
    s = S.score(answers)
    assert (s["questions"], s["answered"], s["errors"]) == (8, 7, 1)
    search_state = s["by"]["state/search"]["current"]
    assert search_state["n"] == 2 and search_state["accuracy"] == 0.5
    assert search_state["confusion"]["seen"]["not_seen"] == 1
    assert search_state["wake"]["missed_wake"] == 1                        # truth seen wakes; not_seen kept walking
    assert all(block["current"]["accuracy"] == 1.0 for key, block in s["by"].items() if key != "state/search")


def test_a_tool_that_costs_money_is_refused_without_the_owners_yes(tmp_path):
    class Paid:
        name, costs_money = "jev", True

        def answer(self, question, views):                                 # never reached
            raise AssertionError("a paid call was made")

    _, rows = _labelled()
    with pytest.raises(SpecRefused) as exc:
        R.replay(R.questions(rows, episode_id="e1"), {}, Paid(), tmp_path)
    assert exc.value.code == "probe.paid" and "estimate" in exc.value.fix
    assert not (tmp_path / "answers.jsonl").exists()


def test_recorded_answers_reload_from_a_replays_file(tmp_path):
    frames, rows = _labelled()
    qs = R.questions(rows, episode_id="e1")
    R.replay(qs, {"e1": {f["index"]: f for f in frames}}, R.RecordedTool({q["question_id"]: q["truth"] for q in qs}),
             tmp_path / "a")
    again = R.RecordedTool.from_answers_file(tmp_path / "a" / "answers.jsonl")
    R.replay(qs, {"e1": {f["index"]: f for f in frames}}, again, tmp_path / "b")
    rows_a = [json.loads(line) for line in (tmp_path / "a" / "answers.jsonl").read_text().splitlines()]
    rows_b = [json.loads(line) for line in (tmp_path / "b" / "answers.jsonl").read_text().splitlines()]
    assert S.score(rows_a) == S.score(rows_b) and S.score(rows_a)["by"]["state/search"]["current"]["accuracy"] == 1.0


# ------------------------------------------------------------------------------------------------- truth isolation
def test_a_tool_is_shown_no_truth_only_the_asked_part_and_the_views(tmp_path):
    """The tool under measurement never sees a question's truth, its distance or its node: a tool that tries to read
    them finds nothing (the review's leak: a tool returning q["truth"] scored 1.0)."""
    frames, rows = _labelled()
    qs = R.questions(rows, episode_id="e1", mode="probes")
    seen = []

    class Peeking:
        name, costs_money = "peek", False

        def answer(self, question, views):
            seen.append(question)
            assert set(question) == set(R.ASKED) and not set(TRUTH_KEYS) & set(question)
            assert views == frames[int(question["question_id"].split(":")[1])]["views"]
            return R.ToolAnswer(question.get("truth"))                     # None: the truth is not there

    got = R.replay(qs, {"e1": {f["index"]: f for f in frames}}, Peeking(), tmp_path)
    assert got["asked"] == len(qs) == len(seen)
    answers = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert all(a["answer"] is None for a in answers)                      # it found no truth to return
    assert {a["question_id"]: a["truth"] for a in answers} == {q["question_id"]: q["truth"] for q in qs}
    seen[0]["target"]["label"] = "changed"                                  # a tool cannot edit the question row
    assert qs[0]["target"]["label"] != "changed"


def test_the_target_is_described_in_the_maps_words_without_a_distance():
    frames, rows = _labelled()
    qs = R.questions(rows, episode_id="e1")
    j1 = next(q for q in qs if q["node_id"] == "J1")
    assert j1["target"] == {"kind": "decision", "label": "Fountain junction", "names": ["the fountain"],
                            "too_far": "Library, about past the gate"}
    dest = next(q for q in qs if q["node_id"] == "D")
    assert dest["target"] == {"kind": "destination", "label": "Library, about past the gate",
                              "names": ["the tower"], "too_far": None}
    assert dest["dropped_distance_phrases"] == ["30 m", "20 metre"]
    truth_numbers = {str(q["d_target_m"]) for q in qs} | {str(int(q["d_target_m"])) for q in qs}
    for q in qs:
        told = json.dumps(R.asked(q)["target"])                          # the id holds only frame and target index
        assert not DS.find_distances(told) and not any(c.isdigit() for c in told), (q["question_id"], told)
        assert not any(n in told for n in truth_numbers)


def test_distance_phrases_are_found_and_dropped():
    assert DS.find_distances("about 30 m, a few metres, 1.5-2 km and 10 feet") == ["30 m", "a few metres",
                                                                                   "1.5-2 km", "10 feet"]
    dropped = []
    assert DS.clean("Walled yard 40 metres on", dropped) == "Walled yard on" and dropped == ["40 metres"]
    assert DS.clean("12 m", []) is None and DS.find_distances("Building 7") == []


def test_a_node_the_parse_does_not_hold_is_refused():
    with pytest.raises(KeyError, match="'X' is not a node of the parse"):
        L.named_target(PARSE, "X", "landmark", (0.0, 0.0))
    wrapped = L.named_target({"schema_version": "hm3-map-1", "topology": PARSE}, "J1", "decision", (1, 2))
    assert (wrapped.label, wrapped.names) == ("Fountain junction", ("the fountain", "Fountain Junction"))


def test_a_replay_resumes_after_a_last_line_cut_short(tmp_path):
    frames, rows = _labelled()
    qs = R.questions(rows, episode_id="e1")
    tool = R.RecordedTool({q["question_id"]: q["truth"] for q in qs})
    by = {"e1": {f["index"]: f for f in frames}}
    R.replay(qs, by, tool, tmp_path, max_checks=3)
    answers = tmp_path / "answers.jsonl"
    text = answers.read_text()
    answers.write_text(text[:text.rstrip("\n").rfind("\n") + 1] + text.rstrip("\n").rsplit("\n", 1)[1][:25])
    assert R.replay(qs, by, tool, tmp_path) == {"asked": 6, "errors": 0, "already_done": 2}
    got = R.read_answers(answers)
    assert sorted(a["question_id"] for a in got) == sorted(q["question_id"] for q in qs)
    answers.write_text("{cut\n" + answers.read_text())
    with pytest.raises(ValueError, match=":1: not JSON"):
        R.replay(qs, by, tool, tmp_path)
