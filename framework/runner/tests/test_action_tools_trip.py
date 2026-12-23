"""A whole trip driven only by the framework's action tools (mapnav_agent.actions; the test-only agent
mapnav_agent.testing.tool_agent with scripted model replies) on the CPU stand-in (the toolkit's box world behind the
real adapter and the shared point controller), read the way the runner reads any harness's trip: the live event
watcher and its watchdog rule, the init gate of setting K, the post-run events check, the arrival check, the record's
run fields and the one scorer (mapnav_eval.score) with its summary.

The truth this test hands the scorer is built from the stand-in's own odometry (it starts at the origin and is exact),
since the box world has no area; no area truth is read, and the episode is scored at the success zones of the area
its record names (area C, outdoors). Two trips: one whose arrival rule (a ChallengeGate: declare
the arrival only after a look, voided by a walk or a turn) refuses an early arrival and that ends at the goal, a
success; and one with no rule whose model declares at the start, a false arrival by the scorer's one rule."""
import json

import pytest

from mapnav_agent.event_check import check_file
from mapnav_agent.rules import ChallengeGate, Rules
from mapnav_agent.testing.gateways import ScriptedGateway
from mapnav_agent.testing.tool_agent import HARNESS, ToolDrivenTrip
from mapnav_eval.jsonl import jsonl_lines
from mapnav_runner import gate, scoring, supervise
from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.controller import PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import FakeAdapter

RULES = Rules(harness="tool_agent", actions=("look", "walk", "turn", "note", "declare_arrival"), gates=(
    ChallengeGate(rule="arrival_needs_fresh_look", action="declare_arrival", confirm="look", void_on=("walk", "turn"),
                  words="{action} needs a {confirm} since the last move"),))
GOAL = [[9.0, -1.0], [11.0, -1.0], [11.0, 1.0], [9.0, 1.0], [9.0, -1.0]]    # a 2 m square 9-11 m ahead of the start


def trip(tmp_path, replies, rules):
    adapter = FakeAdapter()
    controller = PointController(adapter, RuleBlockedCheck("stop"), WalkLimits(step_m=2.0))
    gateway = ScriptedGateway(trip_dir=tmp_path / "trip", replies=replies)
    result = ToolDrivenTrip(executor=controller, gateway=gateway, trip_dir=tmp_path / "trip", request="the shelter",
                            rules=rules).run()
    return result, adapter.sim


def scored(tmp_path, result, sim):
    """The runner's scoring of one episode (as test_gate_scoring scores one): run fields, score inputs, the scorer,
    the summary, with the stand-in's trajectory as the truth (world = odometry)."""
    from mapnav_eval.score import new_record, score_inputs
    trace = tmp_path / "evaluation" / "trace"
    trace.mkdir(parents=True)
    end = {"x": sim.x, "y": sim.y, "yaw_deg": 0.0}
    rows = [{"t": 0.0, "x": 0.0, "y": 0.0, "yaw_deg": 0.0}, {"t": sim.t, **end}]
    (trace / "trajectory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    doc = {"schema_version": "mapnav-truth-1",
           "episode": {"area": "area_C"},              # the box world has none: scored at area C's zones, as recorded
           "goal": {"destination_id": "G", "front_nodes_source": "gt_graph", "footprint": [GOAL],
                    "front_nodes_world": {"F": [8.5, 0.0]}},
           "start_pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "final_pose": end, "ref_length_m": 9.0,
           "ref_footprint_id": "G", "ref_front_node": "F", "path_length_m": result["walked_m"],
           "trajectory_file": "trajectory.jsonl", "rescues": [], "sim_time_s": sim.t, "end_reason": None}
    (trace / "episode_truth.json").write_text(json.dumps(doc))
    record = new_record(method=HARNESS, episode_id="box-world-0001", area="C", body="point", run_id="r", setting="K")
    the_gate = gate.k_gate()
    scoring.run_fields(record, result=result, status=scoring.episode_status(gate=the_gate), truth_doc=doc, wall_s=1.0,
                       failure=(None, None))
    score_gate = scoring.scoring_gate(the_gate, "K")
    (tmp_path / "evaluation" / "score_inputs.json").write_text(json.dumps(
        {"record": record, "truth_dir": "trace", "purpose": "diagnostic", "init_gate": score_gate,
         "events": "../trip/events.jsonl"}))
    return scoring.summary(score_inputs(tmp_path / "evaluation" / "score_inputs.json"), gate=score_gate, d_foot0=9.0)


def read_like_the_runner(tmp_path, result):
    events_path = tmp_path / "trip" / "events.jsonl"
    watcher = supervise.EventWatcher(events_path)
    events = watcher.poll()
    assert watcher.last_kind == "trip_end" and len(events) == len(jsonl_lines(events_path.read_text()))
    starts = [e for e in events if e["kind"] == "model_call" and e["phase"] == "start"]
    assert all(supervise.model_call_pending(e, ()) for e in starts)          # the watchdog sees each pending call
    assert not supervise.model_call_pending(events[-1], ())
    assert gate.first_localization(events) is None                          # setting K: the start is given
    check = check_file(events_path, HARNESS)
    assert check["valid"] is True, check
    assert scoring.arrival_check(result, events_path) == {"declared_arrival": True, "arrival_events": 1, "ok": True,
                                                          "problem": None}
    return events


def test_a_tool_driven_trip_ends_at_the_goal_and_the_scorer_counts_a_success(tmp_path):
    replies = ['{"tool": "declare_arrival", "evidence": "the shelter must be near"}', '{"tool": "look"}',
               '{"tool": "walk", "bearing_deg": 0, "cap_m": 6}', '{"tool": "turn", "degrees": 30}',
               '{"tool": "turn", "degrees": -30}', '{"tool": "walk", "bearing_deg": 0, "cap_m": 4}',
               '{"tool": "look"}', '{"tool": "declare_arrival", "evidence": "the shelter is right here"}']
    result, sim = trip(tmp_path, replies, RULES)
    assert result["termination"] == "declared_arrival" and sim.x == pytest.approx(10.0, abs=0.05)
    events = read_like_the_runner(tmp_path, result)
    gated = [e for e in events if e["kind"] == "tool_result" and e["data"]["code"] == "gate"]
    assert len(gated) == 1 and gated[0]["data"]["problems"] == ["arrival_needs_fresh_look: challenge_missing"]
    effects = [(e["data"]["tool"], e["data"]["effect"]) for e in events if e["kind"] == "tool_call"]
    assert ("walk", "move") in effects and effects[-1] == ("declare_arrival", "end_trip")
    summary = scored(tmp_path, result, sim)
    assert summary["declared_arrival"] is True and summary["success"] is True
    assert summary["false_arrival"] is False and summary["d_footprint_m"] == 0.0
    assert summary["path_length_m"] == pytest.approx(10.0, abs=0.05)
    rec = json.loads((tmp_path / "evaluation" / "episode_record.json").read_text())
    assert rec["metrics"]["values"]["blind_arrival"]["value"] is False      # it looked after its last walk (fw-21)


def test_without_the_arrival_rule_an_early_declaration_is_a_false_arrival(tmp_path):
    result, sim = trip(tmp_path, ['{"tool": "declare_arrival", "evidence": "the shelter must be near"}'], None)
    assert result["termination"] == "declared_arrival" and (sim.x, sim.y) == (0.0, 0.0)
    read_like_the_runner(tmp_path, result)
    summary = scored(tmp_path, result, sim)
    assert summary["declared_arrival"] is True and summary["false_arrival"] is True
    assert summary["success"] is False and summary["d_footprint_m"] == pytest.approx(9.0)


def test_a_model_text_holding_a_unicode_line_separator_ends_with_events_the_runner_accepts(tmp_path):
    """MAINTAINING 3.18: a tool argument (note's text) and a declared arrival's evidence holding U+2028 (and U+2029,
    U+0085) are written raw into events.jsonl, and the runner's readers (the live watcher, the post-run check, the
    arrival check, the scorer's events read) still read every row. At b8663de4 the check found rows "not JSON" and the
    arrival check could not read the events."""
    note, evidence = "a sign says shelter ahead", "the shelter is here\x85now"
    replies = [json.dumps({"tool": "note", "text": note}, ensure_ascii=False),
               json.dumps({"tool": "declare_arrival", "evidence": evidence}, ensure_ascii=False)]
    result, sim = trip(tmp_path, replies, None)
    assert result["termination"] == "declared_arrival"
    text = (tmp_path / "trip" / "events.jsonl").read_text(encoding="utf-8")
    assert " " in text and " " in text and "\x85" in text          # control: written raw, as the model gave
    events = read_like_the_runner(tmp_path, result)
    calls = {e["data"]["tool"]: e["data"] for e in events if e["kind"] == "tool_call"}
    assert note in json.dumps(calls["note"], ensure_ascii=False)
    arrival = [e for e in events if e["kind"] == "arrival_declared"]
    assert len(arrival) == 1 and arrival[0]["data"]["evidence"] == evidence
    summary = scored(tmp_path, result, sim)
    assert summary["declared_arrival"] is True
