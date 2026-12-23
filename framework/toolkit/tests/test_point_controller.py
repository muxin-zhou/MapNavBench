"""The point controller: legs, go-arounds, blocked endings and investigations over the fake box world (offline)."""
import json
import math
from pathlib import Path

import pytest

from mapnav_toolkit.controller import Investigation, LegSpec, PointController, WalkLimits
from mapnav_toolkit.blocked_check import BlockedCheck
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter


def reply(choice, criteria):
    return {"model": "jev-test", "usage": {"input_tokens": 50, "output_tokens": 3},
            "answers": {"action": {"type": "choice", "choice": choice, "confidence": 0.8,
                                   "probabilities": {key: float(key == choice) for key in criteria}}}}


class Scripted:
    """A transport that answers with scripted choices and keeps every request body."""

    def __init__(self, *choices):
        self.choices, self.bodies = list(choices), []

    def __call__(self, body):
        self.bodies.append(body)
        return reply(self.choices.pop(0), body["questions"]["action"]["criteria"])


def controller(boxes=(), transport=None, limits=None, tmp_path=None, events=None):
    adapter = FakeAdapter(boxes)
    jev = BlockedCheck("jev-test", transport=transport or Scripted(),
                       record_dir=None if tmp_path is None else tmp_path / "jev")
    record = None if events is None else (lambda kind, **data: events.append((kind, data)))
    point = PointController(adapter, jev, limits or WalkLimits(), record=record)
    return point, adapter, point.capture()


def leg(cap, bearing=0.0, **kw):
    return LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=bearing,
                   cap_m=cap, expected_end_view="", runner_up_cue=None, route_text="", **kw)


def test_clear_leg_walks_to_the_cap_without_jev():
    transport = Scripted()
    point, adapter, observation = controller(transport=transport)
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "cap_reached" and outcome.jev_calls == 0 and not transport.bodies
    assert outcome.walked_m == pytest.approx(6.0) and adapter.sim.x == pytest.approx(6.0)
    assert outcome.observation_id == point.last_observation.id != observation.id
    assert [walk[0] for walk in adapter.sim.walks] == [2.0, 2.0, 2.0]


def test_leg_turns_to_its_bearing_first_and_partial_last_step():
    point, adapter, observation = controller()
    outcome = point.run_leg(leg(3.0, bearing=90.0), observation)   # CW+ = right = -y
    assert outcome.ending == "cap_reached"
    assert adapter.sim.y == pytest.approx(-3.0) and abs(adapter.sim.x) < 1e-9
    assert [walk[0] for walk in adapter.sim.walks] == [2.0, 1.0]


def test_obstacle_asks_jev_then_go_around_reaches_the_cap(tmp_path):
    transport = Scripted("go_around_left")
    events = []
    point, adapter, observation = controller([Box(2.0, 2.5, -0.5, 0.5, category="barrier")], transport,
                                             tmp_path=tmp_path, events=events)
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "cap_reached" and outcome.jev_calls == 1
    assert outcome.walked_m == pytest.approx(6.0)
    assert adapter.sim.y == pytest.approx(2 * math.sin(math.radians(60)))   # sidestep to the left
    assert abs(math.degrees(adapter.sim.yaw)) < 1e-6                        # rejoined the leg heading
    state = transport.bodies[0]["state"]
    assert state["target_bearing_deg"] == 0 and state["go_arounds_left"] == 3
    assert {row["bearing_deg"] for row in state["corridors"]} == {-90, -60, -30, 0, 30, 60, 90}
    ahead = next(row for row in state["corridors"] if row["bearing_deg"] == 0)
    assert ahead["nearest_obstacle_m"] == pytest.approx(2.0, abs=0.1)
    assert state["detections"] == [{"category": "barrier", "bearing_deg": 0.0, "range_m": 2.0}]
    assert set(transport.bodies[0]["questions"]["action"]["criteria"]) == {
        "continue", "go_around_left", "go_around_right", "blocked"}
    # Typed numeric state only: no free text besides detection categories.
    text = json.dumps(state)
    assert "barrier" in text and all(word not in text for word in ("node", "route", "goal"))
    assert outcome.details["steps"][0]["jev"]["choice"] == "go_around_left"
    assert Path(outcome.details["steps"][0]["jev"]["record_path"]).exists()
    assert ("jev", ) == tuple(kind for kind, _ in events if kind == "jev")


def test_jev_blocked_ends_the_leg_with_a_note_in_words():
    transport = Scripted("blocked")
    boxes = [Box(1.0, 1.5, -10, 10), Box(0.8, 1.0, -0.2, 0.2, category="person", height_m=1.7)]
    point, adapter, observation = controller(boxes, transport)
    outcome = point.run_leg(leg(10.0), observation)
    assert outcome.ending == "blocked" and outcome.walked_m == 0 and outcome.jev_calls == 1
    note = outcome.blocked_note
    assert note.startswith("Jev judged blocked: obstacle 0.8 m ahead")
    assert "detections: person 0.8 m at +0 deg" in note and "no clear corridor within ±60 deg" in note
    assert outcome.observation_id == observation.id and not adapter.sim.walks   # nothing moved, same capture


def test_go_around_budget_leaves_only_blocked():
    transport = Scripted("go_around_left")
    boxes = [Box(2.0, 2.5, -0.5, 0.5), Box(4.6, 5.0, 0.0, 10.0)]
    point, adapter, observation = controller(boxes, transport, WalkLimits(max_go_arounds_per_leg=1))
    outcome = point.run_leg(leg(20.0), observation)
    assert outcome.ending == "blocked" and outcome.jev_calls == 1
    assert outcome.blocked_note.startswith("go-around budget used (1 of 1); obstacle 1.6 m ahead")
    assert outcome.details["go_arounds"] == 1 and outcome.walked_m == pytest.approx(4.0)


def test_executor_safety_stop_is_a_blocked_ending():
    point, adapter, observation = controller([Box(3.0, 3.5, -10, 10, visible=False)])
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked" and outcome.jev_calls == 0
    assert outcome.walked_m == pytest.approx(2.6)
    assert outcome.blocked_note.startswith("executor safety stop: walk ended blocked after 0.6 m of 2.0 m")
    assert outcome.observation_id == point.last_observation.id


def test_malformed_jev_reply_is_treated_as_blocked(tmp_path):
    def malformed(body):
        return {"model": "jev-test", "answers": {"action": {"type": "choice", "choice": "fly"}}}
    point, adapter, observation = controller([Box(2.0, 2.5, -10, 10)], malformed, tmp_path=tmp_path)
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked" and outcome.jev_calls == 1
    assert outcome.blocked_note.startswith("Jev reply unusable; obstacle 2.0 m ahead")
    record = json.loads(Path(outcome.details["steps"][0]["jev"]["record_path"]).read_text())
    assert record["error"] == {"type": "ContractError"} and record["choice"] == "fly"


def test_jev_call_budget_blocks_without_a_call():
    transport = Scripted()
    point, adapter, observation = controller([Box(2.0, 2.5, -10, 10)], transport, WalkLimits(max_jev_calls=0))
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked" and outcome.blocked_note.startswith("Jev call budget used (0)")
    assert not transport.bodies


def test_continue_walks_into_the_executor_stop():
    point, adapter, observation = controller([Box(2.0, 2.5, -10, 10)], Scripted("continue"))
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked" and outcome.blocked_note.startswith("executor safety stop")
    assert outcome.walked_m == pytest.approx(1.6)


def test_approach_stops_before_the_depth_range():
    point, adapter, observation = controller([Box(5.0, 5.5, -0.5, 0.5)])
    cal = observation.frames[0].calibration
    inv = Investigation("approach", "front_b000", (cal.cx, cal.cy - 3), 1.5, None, {}, "which branch")
    outcome = point.investigate(inv, observation)
    target = outcome.details["target"]
    assert target["range_source"] == "depth" and target["range_m"] == pytest.approx(5.0, abs=0.02)
    assert outcome.ending == "cap_reached" and outcome.walked_m == pytest.approx(3.5, abs=0.02)
    assert adapter.sim.x == pytest.approx(3.5, abs=0.02)


def test_approach_in_a_stored_view_name_is_capped():
    point, adapter, observation = controller(limits=WalkLimits(approach_cap_m=2.0))
    cal = next(f for f in observation.frames if f.camera_id == "front_b090").calibration
    v = 31                                       # a ground row below the horizon
    ground_m = cal.T_base_cam[2][3] * cal.fy / (v - cal.cy) + 0.345
    inv = Investigation("approach", "right_b090", (cal.cx, v), 1.0, None, {}, "x")
    outcome = point.investigate(inv, observation)
    target = outcome.details["target"]
    assert target["range_source"] == "depth" and target["range_m"] == pytest.approx(ground_m, abs=0.01)
    assert target["bearing_deg"] == pytest.approx(90.0, abs=1.0)   # depth pixel centre: half a pixel at 96 px
    assert outcome.walked_m == pytest.approx(2.0) and adapter.sim.y == pytest.approx(-2.0, abs=0.01)


def test_look_turns_in_place_and_captures():
    point, adapter, observation = controller()
    outcome = point.investigate(Investigation("look", None, None, None, 90.0, {}, "which side"), observation)
    assert outcome.ending == "turned" and outcome.walked_m == 0 and outcome.jev_calls == 0
    assert math.degrees(adapter.sim.yaw) == pytest.approx(-90.0)
    assert outcome.observation_id == point.last_observation.id != observation.id


def test_invalid_target_is_an_error_ending_without_motion():
    point, adapter, observation = controller()
    bad = LegSpec("n1", "visible_point", "up_b045", (1.0, 1.0), None, 5.0, "", None, "")
    outcome = point.run_leg(bad, observation)
    assert outcome.ending == "error" and outcome.observation_id == observation.id and not adapter.sim.walks


# ----- the model-free blocked check (RuleBlockedCheck: the reference bounds') ----------------------------------------
def rule_controller(boxes, rule, limits=None):
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    adapter = FakeAdapter(boxes)
    check = RuleBlockedCheck(rule)
    point = PointController(adapter, check, limits or WalkLimits())
    return point, adapter, point.capture(), check


def test_the_go_around_rule_sidesteps_to_the_clear_side_without_a_model():
    """A wall ahead and on the right: the rule picks the clear left corridor (the right one at the go-around bearing
    measures the wall), walks past and rejoins the leg heading; mirrored, the right one."""
    point, adapter, observation, check = rule_controller([Box(1.0, 2.5, -4.0, 0.5)], "go_around")
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "cap_reached" and check.calls == outcome.jev_calls == 1
    assert outcome.details["steps"][0]["jev"] == {"choice": "go_around_left", "confidence": None, "record_path": None}
    assert adapter.sim.y > 0 and abs(math.degrees(adapter.sim.yaw)) < 1e-6
    point, adapter, observation, check = rule_controller([Box(1.0, 2.5, -0.5, 4.0)], "go_around")
    assert point.run_leg(leg(6.0), observation).details["steps"][0]["jev"]["choice"] == "go_around_right"
    assert adapter.sim.y < 0


def test_the_go_around_rule_answers_blocked_when_no_side_is_clear():
    point, adapter, observation, check = rule_controller([Box(1.0, 1.5, -10, 10)], "go_around")
    outcome = point.run_leg(leg(10.0), observation)
    assert outcome.ending == "blocked" and outcome.walked_m == 0 and check.calls == 1
    assert outcome.blocked_note.startswith("Jev judged blocked: obstacle")


def test_the_stop_rule_never_steps_around():
    """A forward step into an obstacle is not taken (a collision): blocked, nothing walked."""
    point, adapter, observation, check = rule_controller([Box(2.0, 2.5, -0.5, 0.5)], "stop")
    outcome = point.run_leg(leg(2.0), observation)
    assert outcome.ending == "blocked" and outcome.walked_m == 0 and not adapter.sim.walks and check.calls == 1


def test_the_rule_check_decides_from_the_typed_state_alone():
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    from mapnav_toolkit.runtime import ContractError

    def state(left=None, right=None, left_free=1.0, right_free=1.0, left_go=3):
        return {"go_around_turn_deg": 60.0, "go_arounds_left": left_go, "corridors": [
            {"bearing_deg": -60, "nearest_obstacle_m": left, "measured_free_fraction": left_free},
            {"bearing_deg": 0, "nearest_obstacle_m": 1.0, "measured_free_fraction": 0.2},
            {"bearing_deg": 60, "nearest_obstacle_m": right, "measured_free_fraction": right_free}]}
    check = RuleBlockedCheck()
    assert check.check(state())["choice"] == "go_around_left"                       # a tie: left
    assert check.check(state(left_free=0.5))["choice"] == "go_around_right"         # the freer side
    assert check.check(state(left=1.5))["choice"] == "go_around_right"
    assert check.check(state(left=1.5, right=1.5))["choice"] == "blocked"
    assert check.check(state(left_go=0))["choice"] == "blocked"
    terrain = state()
    terrain["corridors"][0]["terrain_beyond_capability_m"] = 0.4
    assert check.check(terrain)["choice"] == "go_around_right"
    assert RuleBlockedCheck("stop").check(state())["choice"] == "blocked"
    assert check.calls == 6 and check.check(state())["rule"] == "go_around"
    with pytest.raises(ContractError, match="rule is one of"):
        RuleBlockedCheck("guess")


def test_the_rule_without_continue_on_offer_counts_a_side_with_a_way_past():
    """The body itself refused the step and stands against what stopped it, which is in both corridors (a body with no
    look-ahead): a clear side first, then the freer of those offered with a way past; with none, no go-around left or
    none offered, blocked."""
    from mapnav_toolkit.blocked_check import CHOICES, OPEN_SIDE_FREE, RuleBlockedCheck

    def state(left=None, right=None, left_free=1.0, right_free=1.0, left_go=3):
        return {"go_around_turn_deg": 60.0, "go_arounds_left": left_go, "corridors": [
            {"bearing_deg": -60, "nearest_obstacle_m": left, "measured_free_fraction": left_free},
            {"bearing_deg": 60, "nearest_obstacle_m": right, "measured_free_fraction": right_free}]}
    offered = {name: text for name, text in CHOICES.items() if name != "continue"}
    only_right = {name: text for name, text in offered.items() if name != "go_around_left"}
    check = RuleBlockedCheck()
    assert check.check(state(1.5, 1.5, 0.5, 0.2), offered)["choice"] == "go_around_left"
    assert check.check(state(1.5, 1.5, 0.2, 0.5), offered)["choice"] == "go_around_right"
    assert check.check(state(1.5, None, 0.9, 0.2), offered)["choice"] == "go_around_right"       # clear beats freer
    assert check.check(state(1.5, 1.5, OPEN_SIDE_FREE, 0.1), offered)["choice"] == "go_around_left"
    assert check.check(state(1.5, 1.5, 0.11, 0.11), offered)["choice"] == "blocked"              # a wall, as measured
    assert check.check(state(1.5, 1.5), only_right)["choice"] == "go_around_right"
    assert check.check(state(1.5, 1.5, left_go=0), offered)["choice"] == "blocked"
    assert check.check(state(1.5, 1.5), {"blocked": CHOICES["blocked"]})["choice"] == "blocked"
    assert check.check(state(1.5, 1.5))["choice"] == "blocked"                                   # continue on offer
    assert RuleBlockedCheck("stop").check(state(), offered)["choice"] == "blocked"


def test_the_oracles_rule_tries_a_side_however_little_is_free():
    from mapnav_toolkit.blocked_check import CHOICES, FEEL_AROUND, RuleBlockedCheck
    offered = {name: text for name, text in CHOICES.items() if name != "continue"}
    check = RuleBlockedCheck(FEEL_AROUND)

    def state(left_free, right_free, left=3):
        rows = [{"bearing_deg": sign * 60.0, "nearest_obstacle_m": 0.3, "terrain_beyond_capability_m": None,
                 "measured_free_fraction": free} for sign, free in ((-1, left_free), (1, right_free))]
        return {"go_around_turn_deg": 60.0, "go_arounds_left": left, "corridors": rows}
    assert check.check(state(0.11, 0.12), offered)["choice"] == "go_around_right"
    assert check.check(state(0.11, 0.11), offered)["choice"] == "go_around_left"
    assert check.check(state(0.11, 0.11), {"go_around_right": "", "blocked": ""})["choice"] == "go_around_right"
    assert check.check(state(0.11, 0.12, left=0), offered)["choice"] == "blocked"
    assert check.check(state(0.11, 0.12))["choice"] == "blocked"                                  # continue on offer
    assert RuleBlockedCheck().check(state(0.11, 0.12), offered)["choice"] == "blocked"            # a navigator's rule


# ----- a body that stops itself: no look-ahead (the point) -------------------------------------------------------
def felt(boxes, *, check=None, limits=None, events=None):
    """A controller with no look-ahead."""
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    adapter = FakeAdapter(boxes)
    record = None if events is None else (lambda kind, **data: events.append((kind, data)))
    point = PointController(adapter, check or RuleBlockedCheck(), limits or WalkLimits(), look_ahead=False,
                            record=record)
    return point, adapter, point.capture()


def test_with_no_look_ahead_what_depth_measures_does_not_stop_a_step():
    """A box 1 m ahead is an obstacle in the corridor of the 2 m step; this body walks up to it all the same. Rising
    ground, read by depth against a level plane, looks just like it."""
    point, adapter, observation = felt([Box(1.2, 1.5, -10, 10)])
    outcome = point.run_leg(leg(0.5), observation)
    assert outcome.ending == "cap_reached" and outcome.jev_calls == 0 and adapter.sim.walks == [(0.5, 0.5, "done")]


def test_with_no_look_ahead_a_clear_leg_never_asks_anything():
    point, adapter, observation = felt([])
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "cap_reached" and outcome.jev_calls == 0
    assert [walk[0] for walk in adapter.sim.walks] == [2.0, 2.0, 2.0] and adapter.sim.x == pytest.approx(6.0)


def test_with_no_look_ahead_a_refused_step_goes_around_and_rejoins():
    """A post: it walks to contact, the check picks a side, it sidesteps, turns back and walks on past."""
    point, adapter, observation = felt([Box(2.0, 2.3, -0.15, 0.15)])
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "cap_reached" and outcome.jev_calls == 1 and outcome.details["go_arounds"] == 1
    first, side = outcome.details["steps"][:2]
    assert first["ending"] == "blocked"
    assert first["obstruction"].startswith("executor safety stop: walk ended blocked")
    assert side["go_around"] in ("go_around_left", "go_around_right") and side["ending"] == "done"
    assert abs(math.degrees(adapter.sim.yaw)) < 1e-6 and adapter.sim.x > 2.3


def test_with_no_look_ahead_the_check_is_not_offered_continue():
    transport = Scripted("go_around_left")
    jev = BlockedCheck("jev-test", transport=transport)
    point, adapter, observation = felt([Box(2.0, 2.3, -0.15, 0.15)], check=jev)
    point.run_leg(leg(6.0), observation)
    assert set(transport.bodies[0]["questions"]["action"]["criteria"]) == {"go_around_left", "go_around_right",
                                                                           "blocked"}


def test_with_no_look_ahead_a_refused_sidestep_is_not_the_end_nor_offered_again():
    """A wall ahead and a wall touching on the left: the left sidestep is refused at once; the walk goes on, and the
    next check has only the right to offer."""
    transport = Scripted("go_around_left", "go_around_right")
    boxes = [Box(1.0, 1.5, -0.3, 10.0), Box(-5.0, 1.0, 0.11, 10.0)]
    jev = BlockedCheck("jev-test", transport=transport)
    point, adapter, observation = felt(boxes, check=jev)
    outcome = point.run_leg(leg(6.0), observation)
    assert [set(body["questions"]["action"]["criteria"]) for body in transport.bodies][:2] == [
        {"go_around_left", "go_around_right", "blocked"}, {"go_around_right", "blocked"}]
    sides = [s for s in outcome.details["steps"] if "go_around" in s]
    assert sides[0]["go_around"] == "go_around_left" and sides[0]["walked_m"] == 0.0
    assert sides[1]["go_around"] == "go_around_right" and sides[1]["walked_m"] > 0.0


def test_with_no_look_ahead_both_sides_refused_ends_the_leg_with_no_further_call():
    transport = Scripted("go_around_left", "go_around_right")
    boxes = [Box(1.0, 1.5, -10.0, 10.0), Box(-5.0, 1.0, 0.11, 10.0), Box(-5.0, 1.0, -10.0, -0.11)]
    jev = BlockedCheck("jev-test", transport=transport)
    point, adapter, observation = felt(boxes, check=jev)
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked" and outcome.jev_calls == 2 and len(transport.bodies) == 2
    last = [s for s in outcome.details["steps"] if s.get("ending") == "blocked"][-1]
    assert "the body refused both sidesteps" in last["note"]


def test_with_no_look_ahead_moving_on_offers_both_sides_again():
    transport = Scripted("go_around_left", "go_around_right", "blocked")
    boxes = [Box(1.0, 1.5, -0.3, 10.0), Box(-5.0, 1.0, 0.11, 10.0), Box(2.5, 3.0, -10.0, 10.0)]
    jev = BlockedCheck("jev-test", transport=transport)
    point, adapter, observation = felt(boxes, check=jev)
    outcome = point.run_leg(leg(12.0), observation)
    assert set(transport.bodies[2]["questions"]["action"]["criteria"]) == {"go_around_left", "go_around_right",
                                                                           "blocked"}
    assert outcome.ending == "blocked" and outcome.blocked_note.startswith("executor safety stop: walk ended blocked")


def test_with_no_look_ahead_a_sidestep_that_moved_on_offers_the_refused_side_again():
    """Left refused where it stood, right moved it on, and the next stop has both sides to offer."""
    transport = Scripted("go_around_left", "go_around_right", "blocked")
    boxes = [Box(1.0, 1.5, -0.3, 10.0), Box(-5.0, 1.0, 0.11, 10.0), Box(2.0, 2.5, -10.0, -0.3)]
    jev = BlockedCheck("jev-test", transport=transport)
    point, adapter, observation = felt(boxes, check=jev)
    outcome = point.run_leg(leg(12.0), observation)
    sides = [s for s in outcome.details["steps"] if "go_around" in s]
    assert sides[0]["walked_m"] == 0.0 and sides[1]["walked_m"] > 0.0
    assert set(transport.bodies[2]["questions"]["action"]["criteria"]) == {"go_around_left", "go_around_right",
                                                                           "blocked"}


def test_with_no_look_ahead_a_straight_step_that_moved_on_offers_the_refused_side_again():
    """Left moved too little to count, just past the wall's end; the straight step then walks on, and the next stop has
    both sides to offer."""
    transport = Scripted("go_around_left", "blocked")
    boxes = [Box(1.0, 1.5, -10.0, 0.05), Box(0.5, 1.0, 0.52, 5.0), Box(3.0, 3.5, -10.0, 10.0)]
    jev = BlockedCheck("jev-test", transport=transport)
    point, adapter, observation = felt(boxes, check=jev)
    outcome = point.run_leg(leg(12.0), observation)
    side = next(s for s in outcome.details["steps"] if "go_around" in s)
    assert 0.0 < side["walked_m"] < 0.2
    assert set(transport.bodies[1]["questions"]["action"]["criteria"]) == {"go_around_left", "go_around_right",
                                                                           "blocked"}


def test_with_no_look_ahead_a_blocked_leg_reads_as_any_stopped_leg_to_a_model():
    """Its note holds the words every model already reads for an executor's stop, in both wordings: the raw note, and
    the range-free sentence with no open way straight ahead."""
    from mapnav_toolkit.blocked_notes import range_free_note
    point, adapter, observation = felt([Box(1.0, 1.5, -10.0, 10.0)], check=None)
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked"
    assert outcome.blocked_note.startswith("executor safety stop: walk ended blocked after ")
    words = range_free_note(outcome.blocked_note)
    assert words.startswith("The robot was stopped by something just ahead.") and "straight ahead" not in words


def test_with_no_look_ahead_the_go_arounds_of_a_leg_bound_it():
    """A post, gone around, and a wall behind it: the leg's budget is used, and that ends it."""
    boxes = [Box(2.0, 2.3, -0.15, 0.15), Box(4.6, 5.0, -5.0, 5.0)]
    point, adapter, observation = felt(boxes, limits=WalkLimits(max_go_arounds_per_leg=1))
    outcome = point.run_leg(leg(40.0), observation)
    assert outcome.ending == "blocked" and outcome.details["go_arounds"] == 1
    assert outcome.blocked_note.startswith("executor safety stop:")
    last = [s for s in outcome.details["steps"] if s.get("ending") == "blocked"][-1]
    assert "go-around budget used (1 of 1)" in last["note"]


def test_the_stop_rule_ends_a_leg_of_a_body_with_no_look_ahead_at_once():
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    point, adapter, observation = felt([Box(1.0, 1.5, -0.5, 0.5)], check=RuleBlockedCheck("stop"))
    outcome = point.run_leg(leg(6.0), observation)
    assert outcome.ending == "blocked" and outcome.jev_calls == 1 and outcome.details["go_arounds"] == 0
    assert outcome.walked_m == pytest.approx(0.6) and len(adapter.sim.walks) == 1


def test_a_body_with_a_look_ahead_is_the_default():
    point, adapter, observation = controller()
    assert point.look_ahead is True


def test_a_record_target_added_later_gets_every_record_with_the_checks_usage(tmp_path):
    """PointController.set_record: a target added after construction (a trip opened after its executor) gets every
    record after the one given at construction; a verdict's record carries the blocked check's usage and model."""
    first, later = [], []
    point, adapter, observation = controller([Box(2.0, 2.5, -0.5, 0.5, category="barrier")],
                                             Scripted("go_around_left"), tmp_path=tmp_path, events=first)
    point.set_record(lambda kind, **data: later.append((kind, data)))
    point.run_leg(leg(6.0), observation)
    assert [kind for kind, _ in later] == [kind for kind, _ in first] and later
    verdict = next(data for kind, data in later if kind == "jev")
    assert verdict["usage"]["input_tokens"] == 50 and verdict["model"] == "jev-test"
    with pytest.raises(Exception, match="callable"):
        point.set_record("not a callable")


def _door_world():
    """A wall across the way at x 3.0 to 3.2 with a 1.2 m doorway shut by a leaf (a box), the robot 0.5 m short of it
    facing it; the adapter's door action takes the leaf out of the world (the placeholder's effect, fw-27 (1))."""
    from mapnav_toolkit.blocked_check import GO_AROUND, RuleBlockedCheck
    leaf = Box(3.0, 3.2, -0.6, 0.6)
    adapter = FakeAdapter([Box(3.0, 3.2, -5.0, -0.6), Box(3.0, 3.2, 0.6, 5.0), leaf])
    adapter.place(2.5, 0.0, 0.0)
    answers = []

    def open_door():
        opened = answers.pop(0)
        if opened:
            adapter.sim.boxes = tuple(b for b in adapter.sim.boxes if b is not leaf)
        return {"opened": opened, "reason": None if opened else "no_door_in_reach"}
    adapter.open_door = open_door
    return adapter, answers, PointController(adapter, RuleBlockedCheck(GO_AROUND), WalkLimits())


def test_a_walk_right_after_a_door_opens_plans_on_a_fresh_capture_and_passes():
    """B1 (round 3 O-a fix pass): an opened door changes the world, so the controller takes a fresh capture after it;
    the next leg, planned on ``last_observation`` as a harness plans it, walks through the doorway. A refused call
    changes nothing and captures nothing. Control: with the leaf standing the same leg is blocked."""
    adapter, answers, c = _door_world()
    before = c.capture()
    assert c.run_leg(leg(2.0), c.last_observation).ending == "blocked"            # control: the leaf stands
    captures = adapter.ledger.summary()["counts"]["captures"]
    answers[:] = [False, True]
    assert c.open_door() == {"opened": False, "reason": "no_door_in_reach"}
    assert adapter.ledger.summary()["counts"]["captures"] == captures            # a refusal captures nothing
    assert c.open_door() == {"opened": True, "reason": None}
    assert adapter.ledger.summary()["counts"]["captures"] == captures + 1        # one capture after the opening
    assert c.last_observation.id != before.id and c.last_observation.odom is not None
    out = c.run_leg(leg(2.0), c.last_observation)
    assert out.ending != "blocked" and out.walked_m == pytest.approx(2.0, abs=0.05) and adapter.sim.x > 3.2
