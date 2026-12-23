"""What the point controller gives the go_to action (round 3 T5): ``PointController.target``, where a pixel of a capture's view lies, with no
motion, no capture and no record, the same target its approach aims at; ``keeps_depth``; and an approach's own cap (``Investigation.cap_m``),
never past ``WalkLimits.approach_cap_m``. On the box world (``FakeAdapter``), a wall whose near face is 5.0 m ahead of the robot's origin
across the ahead camera's axis: the picture's centre, the principal point, is measured 5.0 m off by depth."""
import pytest

from mapnav_toolkit.blocked_check import GO_AROUND, RuleBlockedCheck
from mapnav_toolkit.controller import Investigation, PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter

WALL = Box(5.0, 5.4, -10.0, 10.0, height_m=2.0)
CENTRE = (47.5, 26.5)                      # the 96 x 54 frame's principal point, (w - 1) / 2 and (h - 1) / 2


def a_controller(limits=None):
    adapter = FakeAdapter([WALL])
    records = []
    controller = PointController(adapter, RuleBlockedCheck(GO_AROUND), limits or WalkLimits(),
                                 record=lambda kind, **data: records.append(kind))
    return controller, adapter, records, controller.capture()


def approach(cap_m=None):
    return Investigation(kind="approach", view_id="front_b000", pixel=CENTRE, stop_distance_m=None, bearing_deg=None, predictions={},
                         changes_choice="", cap_m=cap_m)


def test_target_reads_where_a_pixel_lies_with_no_motion_and_is_what_the_approach_aims_at():
    controller, adapter, records, seen = a_controller()
    target = controller.target("front_b000", CENTRE, seen)
    assert target.range_source == "depth" and target.range_m == pytest.approx(5.0, abs=1e-3) and abs(target.bearing_deg) < 0.6
    sky = controller.target("front_b000", (47.5, 0.0), seen)
    assert sky.range_source == "none" and sky.range_m is None
    assert (adapter.sim.x, adapter.sim.yaw) == (0.0, 0.0) and not adapter.sim.walks and controller.last_observation is seen
    assert records == []
    with pytest.raises(ValueError, match="outside view"):
        controller.target("front_b000", (96.0, 10.0), seen)
    outcome = controller.investigate(approach(), seen)
    assert outcome.details["target"] == target.to_dict() and outcome.details["approach_distance_m"] == pytest.approx(4.0, abs=1e-3)


def test_keeps_depth_says_whether_the_adapter_keeps_a_capture_s_depth():
    controller, adapter, _, _ = a_controller()
    assert controller.keeps_depth is True
    assert PointController(adapter.adapter, RuleBlockedCheck(GO_AROUND), WalkLimits()).keeps_depth is False   # untapped


@pytest.mark.parametrize("cap_m, limits, walked", [(None, WalkLimits(), 4.0), (2.0, WalkLimits(), 2.0),
                                                   (30.0, WalkLimits(approach_cap_m=3.0), 3.0), (None, WalkLimits(approach_cap_m=3.0), 3.0)])
def test_an_approach_walks_its_own_cap_never_past_the_controller_s(cap_m, limits, walked):
    """Toward the wall 5.0 m off, stopping 1 m short: 4 m with no cap of its own; its cap of 2 m; never past the controller's approach
    cap (3 m), whatever cap it asks."""
    controller, adapter, _, seen = a_controller(limits)
    outcome = controller.investigate(approach(cap_m), seen)
    assert outcome.walked_m == pytest.approx(walked, abs=1e-3)
    assert outcome.details["approach_cap_m"] == min(limits.approach_cap_m, cap_m or limits.approach_cap_m)


@pytest.mark.parametrize("cap_m", [0, -1.0, float("nan"), float("inf"), True])
def test_an_approach_s_cap_that_is_not_a_positive_number_is_invalid_and_nothing_moves(cap_m):
    controller, adapter, records, seen = a_controller()
    outcome = controller.investigate(approach(cap_m), seen)
    assert outcome.ending == "error" and "cap_m" in outcome.details["error"] and not adapter.sim.walks and adapter.sim.yaw == 0.0


# ----- the fix round (T5): an approach's step is checked within its own sweep; left_m; the view's own camera --------------------------
import dataclasses
import math
from types import SimpleNamespace

from mapnav_toolkit.controller import LegSpec, frame_for_view

STOP = 1.0
SWEEP_R = 0.3 + 0.10       # the fake world's footprint radius + safety margin (FAKE_GEOMETRY, RobotGeometry's default margin)


def a_world(boxes, *, look_ahead, limits=None):
    adapter = FakeAdapter(list(boxes))
    controller = PointController(adapter, RuleBlockedCheck(GO_AROUND), limits or WalkLimits(), look_ahead=look_ahead)
    return controller, adapter, controller.capture()


def first_step(outcome):
    """The approach's or leg's first walking step (its entries begin with the turn to the heading, when it turns)."""
    return next(entry for entry in outcome.details["steps"] if "step_m" in entry)


def wall(face):
    return Box(face, face + 0.4, -10.0, 10.0, height_m=3.0)


@pytest.mark.parametrize("look_ahead", [True, False])
@pytest.mark.parametrize("face", [3.6, 4.2, 4.3, 5.0, 5.3, 6.4, 25.0])
def test_an_approach_stops_its_stop_distance_short_inside_and_outside_the_old_band(look_ahead, face):
    """A wall across the ahead axis at each range, on both bodies: the robot ends the stop distance short of it within the minimum step
    (25 m: beyond the 20 m cap, it walks the cap), never blocked, never going around. 4.2 and 4.3 m give a last step of 1.2 and 1.3 m,
    inside the old band (stop + step <= the 2 m corridor + 0.4 m): there the look-ahead body used to read the wall as an obstacle."""
    controller, adapter, seen = a_world([wall(face)], look_ahead=look_ahead)
    outcome = controller.investigate(approach(), seen)
    assert outcome.ending == "cap_reached" and outcome.details["go_arounds"] == 0
    expected = min(face - STOP, controller.limits.approach_cap_m)
    assert outcome.walked_m == pytest.approx(expected, abs=controller.params.min_step_m)
    assert math.hypot(adapter.sim.x, adapter.sim.y) == pytest.approx(expected, abs=controller.params.min_step_m)   # the 96-px frame: 0.55 degree off the axis
    assert outcome.details["left_m"] == pytest.approx(outcome.details["target"]["range_m"] - outcome.walked_m, abs=0.02)


@pytest.mark.parametrize("look_ahead", [True, False])
def test_a_real_obstacle_inside_the_last_step_s_sweep_still_stops_or_is_gone_around(look_ahead):
    """A low narrow box (0.25 m: under the camera's axis, in the body's band) 2.5 m ahead, a wall 6 m off: it lies inside the approach's second step's sweep (from 2 m: 0.5 m on),
    so the step is obstructed (look-ahead) or refused by the body (felt): the approach goes around it or ends blocked, never through."""
    controller, adapter, seen = a_world([Box(2.5, 2.7, -0.3, 0.3, height_m=0.25), wall(6.0)], look_ahead=look_ahead)
    outcome = controller.investigate(approach(), seen)
    assert outcome.ending == "blocked" or outcome.details["go_arounds"] >= 1
    assert not (abs(adapter.sim.y) < 0.4 and 2.4 < adapter.sim.x < 2.8)          # never inside the box


def test_an_obstacle_between_the_step_and_its_end_radius_obstructs_an_approach_s_step():
    """A narrow box whose face is 2.2 m ahead, a wall 8 m off: the first 2 m step sweeps to 2 + 0.4 m, so the box obstructs it before
    the robot moves (the step's entry names it), on the look-ahead body."""
    controller, adapter, seen = a_world([Box(2.2, 2.4, -0.3, 0.3, height_m=0.25), wall(8.0)], look_ahead=True)
    outcome = controller.investigate(approach(), seen)
    first = first_step(outcome)
    assert first["step_m"] == 2.0 and first["obstruction"] is not None and "2.2 m ahead" in first["obstruction"]


def test_a_leg_keeps_its_corridor_check_beyond_its_own_sweep():
    """A leg of 1.5 m toward a box face 2.2 m ahead: past the step's own sweep (1.5 + 0.4 = 1.9 m) but inside the 2 m corridor the step
    is checked at, with its end disc: the leg is obstructed, as before this round. Control: an approach of the same length toward the
    same face is not (its step is checked within its own sweep), and walks it."""
    controller, adapter, seen = a_world([Box(2.2, 2.4, -0.3, 0.3, height_m=1.0)], look_ahead=True)
    leg = LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0, cap_m=1.5, expected_end_view="",
                  runner_up_cue=None, route_text="")
    outcome = controller.run_leg(leg, seen)
    assert first_step(outcome)["obstruction"] is not None
    controller, adapter, seen = a_world([Box(2.2, 2.4, -0.3, 0.3, height_m=1.0)], look_ahead=True)
    outcome = controller.investigate(approach(cap_m=1.5), seen)
    assert first_step(outcome)["obstruction"] is None and outcome.walked_m == pytest.approx(1.2, abs=0.01)   # 2.2 - 1.0


def test_left_m_is_where_the_robot_stopped_from_the_point_by_odometry():
    """Straight: measured less walked (1 cm). At the cap: measured less the cap. Blocked (a box no camera sees): it still says how far
    the point is. After a go-around: the box world's own distance from the robot's pose to the wall point (5 cm), not measured less
    walked."""
    controller, adapter, seen = a_world([wall(6.4)], look_ahead=True)
    outcome = controller.investigate(approach(), seen)
    measured = outcome.details["target"]["range_m"]
    assert outcome.details["left_m"] == pytest.approx(measured - outcome.walked_m, abs=0.01)
    controller, adapter, seen = a_world([wall(6.4)], look_ahead=True, limits=WalkLimits(approach_cap_m=2.0))
    outcome = controller.investigate(approach(), seen)
    assert outcome.walked_m == pytest.approx(2.0, abs=1e-6)
    assert outcome.details["left_m"] == pytest.approx(outcome.details["target"]["range_m"] - 2.0, abs=0.01)
    controller, adapter, seen = a_world([Box(2.0, 2.2, -1.0, 1.0, visible=False), wall(6.4)], look_ahead=True)
    outcome = controller.investigate(approach(), seen)
    assert outcome.ending == "blocked" and outcome.details["left_m"] == pytest.approx(6.4 - adapter.sim.x, abs=0.02)
    controller, adapter, seen = a_world([Box(2.2, 2.4, -0.3, 0.3, height_m=0.25), wall(8.0)], look_ahead=True)
    outcome = controller.investigate(approach(), seen)
    assert outcome.details["go_arounds"] >= 1
    bearing = outcome.details["target"]["bearing_deg"]       # the wall point the pixel's ray meets: x 8.0, y by that ray
    true_left = math.hypot(8.0 - adapter.sim.x, -8.0 * math.tan(math.radians(bearing)) - adapter.sim.y)
    assert outcome.details["left_m"] == pytest.approx(true_left, abs=0.05)
    assert abs(outcome.details["left_m"] - (outcome.details["target"]["range_m"] - outcome.walked_m)) > 0.1


def _frame(camera_id, bearing):
    return SimpleNamespace(camera_id=camera_id, bearing_deg=bearing)


def test_a_view_resolves_its_own_camera_first():
    """The camera whose id is the view id; else the camera whose id plus a bearing suffix is it (a pitched ``down`` beside a level
    ``ring_b000`` at bearing 0); else the one frame at the bearing; two frames at the bearing with no id matching is an error."""
    observation = SimpleNamespace(frames=(_frame("ring_b000", 0.0), _frame("down", 0.0), _frame("ring_b090", 90.0)))
    assert frame_for_view(observation, "down_b000").camera_id == "down"
    assert frame_for_view(observation, "ring_b000").camera_id == "ring_b000"
    assert frame_for_view(observation, "right_b090").camera_id == "ring_b090"            # the one frame at 90
    with pytest.raises(ValueError, match="2 frames are at bearing 0"):
        frame_for_view(observation, "left_b000")
    pair = SimpleNamespace(frames=(_frame("left_eye", 0.0), _frame("right_eye", 0.0)))
    assert frame_for_view(pair, "right_eye_b000").camera_id == "right_eye"
    with pytest.raises(ValueError, match="2 frames are at bearing 0"):
        frame_for_view(pair, "front_b000")


def test_a_pitched_camera_s_pixel_is_measured_through_that_camera():
    """A level camera and a camera pitched 60 degrees down, both at bearing 0 (the pitched one 96 x 72, taller than the level one's
    96 x 54): the pitched view's centre is that camera's axis, which meets the ground 0.325 / tan(60) m past its mount, 0.345 m ahead:
    0.5326 m from the robot's origin by this arithmetic; a low point of it lies inside its own frame and does not raise."""
    from mapnav_eval.sim.rig import default_rig
    level, = [c for c in default_rig().cameras if c.camera_id == "front_b000"]
    cameras = [dataclasses.replace(level, camera_id="ring_b000", width=96, height=54),
               dataclasses.replace(level, camera_id="down", width=96, height=72, pitch_deg=60.0)]
    adapter = FakeAdapter([], rig=SimpleNamespace(cameras=cameras))
    controller = PointController(adapter, RuleBlockedCheck(GO_AROUND), WalkLimits())
    seen = controller.capture()
    expected = 0.345 + 0.325 / math.tan(math.radians(60.0))
    target = controller.target("down_b000", (47.5, 35.5), seen)
    assert target.range_source == "depth" and target.range_m == pytest.approx(expected, abs=0.01)
    low = controller.target("down_b000", (47.5, 70.0), seen)
    assert low.range_source == "depth" and low.range_m < target.range_m
    level_target = controller.target("ring_b000", (47.5, 35.5), seen)
    assert level_target.range_m > 1.0                                                      # the level camera's ray: farther


def test_the_sweep_s_safety_margin_counts():
    """N-a: a low post whose face is 2.35 m ahead, a wall 9 m off: between the first step's end plus the footprint radius (2.0 + 0.3)
    and that plus the safety margin (2.4). It obstructs the step before the robot moves (look-ahead body), so the approach goes
    around it or ends blocked, never walking up to 0.05 m of it."""
    controller, adapter, seen = a_world([Box(2.35, 2.85, -0.25, 0.25, height_m=0.25), wall(9.0)], look_ahead=True)
    outcome = controller.investigate(approach(), seen)
    first = first_step(outcome)
    assert first["step_m"] == 2.0 and (first["obstruction"] or "").startswith("obstacle ")
    assert outcome.details["go_arounds"] >= 1 or outcome.ending == "blocked"
    assert all(ending == "done" for _, _, ending in adapter.sim.walks)          # no step was stopped by the body against the post


def _terrain_perception(limit_m):
    """A perception with one clear straight-ahead corridor of 2 m and, under a declared capability, terrain beyond the body's
    capability starting ``limit_m`` along that corridor (the fields ``_corridors_at`` and ``_terrain_limit`` read)."""
    corridor = SimpleNamespace(bearing_deg=0, distance_m=2.0, obstacle_point_count=0, nearest_obstacle_m=None)
    row = SimpleNamespace(bearing_deg=0, distance_m=2.0, terrain="rise_beyond_capability", semantic_veto=False,
                          free_distance_m=limit_m)
    return SimpleNamespace(corridors=(corridor,), assessments=(row,))


def test_a_terrain_limit_obstructs_an_approach_step_only_within_its_own_sweep():
    """N-c: a rise beyond the body's capability 2.6 m along the corridor lies past a 2 m approach step's own sweep (2.4 m): it does not
    obstruct the approach's step; one at 2.2 m does. A leg's step (no sweep) is obstructed by either, as before."""
    controller, _, _ = a_world([], look_ahead=True)
    within = controller._sweep_end(2.0)
    assert within == pytest.approx(2.0 + SWEEP_R)
    assert controller._obstruction(_terrain_perception(2.6), 2.0, within=within) is None
    assert "terrain beyond capability 2.2 m ahead" in controller._obstruction(_terrain_perception(2.2), 2.0, within=within)
    assert "terrain beyond capability 2.6 m ahead" in controller._obstruction(_terrain_perception(2.6), 2.0)
