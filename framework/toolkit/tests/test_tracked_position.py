"""The tracked position's pure tracker (P35, ``mapnav_toolkit.tracked_position``): the one transform against hand-worked cases
(each axis and sign, a turn of 180, a wrap at 360, a walk after a turn, a point that leaves the picture), the scale's one source,
the metres since a fix, a new fix's check, lost, no scale, and determinism. Every case's numbers are worked out by hand in its
comment: a picture of 800 x 400 pixels, 0.1 m a pixel (a scale bar of 80 m over the image width), the fix at (400, 200)."""
import ast
import math
from pathlib import Path

import pytest

from mapnav_toolkit import tracked_position as tp
from mapnav_toolkit.tracked_position import Pose, Tracker, carry, facing_difference, facing_of, metres_per_pixel

PICTURE, SCALE, AT = (800, 400), 0.1, (400.0, 200.0)
NOTES = {"scale_bar": {"present": True, "text": "0 - 20 m", "units": "m", "meters_per_image_width": 80.0}}


def fixed(facing, pose=Pose(0.0, 0.0, 0.0), scale=SCALE):
    return Tracker(PICTURE, scale).fixed(AT, facing, pose)[0]


def near(a, b):
    return a is not None and b is not None and all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(a, b))


@pytest.mark.parametrize("facing, pose, point, now_facing", [
    (0, Pose(1, 0, 0), (400, 190), 0),              # facing the top edge, 1 m forward (odometry +x): 10 px up
    (90, Pose(1, 0, 0), (410, 200), 90),            # facing the right edge: 10 px right
    (180, Pose(1, 0, 0), (400, 210), 180),          # facing the bottom edge: 10 px down
    (270, Pose(1, 0, 0), (390, 200), 270),          # facing the left edge: 10 px left
    (0, Pose(-1, 0, 0), (400, 210), 0),             # 1 m backward: 10 px down
    (0, Pose(0, 1, 0), (390, 200), 0),              # 1 m to the robot's left (odometry +y): 10 px left
    (0, Pose(0, -1, 0), (410, 200), 0),             # 1 m to its right: 10 px right
    (90, Pose(0, 1, 0), (400, 190), 90),            # facing right, 1 m to its left: 10 px up
])
def test_each_axis_and_each_sign_of_the_carry(facing, pose, point, now_facing):
    tracked = fixed(facing).now(pose)
    assert near(tracked.point, point) and math.isclose(tracked.facing, now_facing) and tracked.inside is True


def test_the_displacement_is_taken_in_the_robot_s_own_frame_at_the_fix():
    """The odometry's origin and axes are the robot's own: a fix taken while its odometry yaw is 90 degrees (it faces odometry +y)
    and 1 m along odometry +y is 1 m forward: 10 px up on a fix facing 0. Control: the same displacement at yaw 0 is to its left."""
    at_yaw = fixed(0, Pose(5.0, -3.0, math.pi / 2)).now(Pose(5.0, -2.0, math.pi / 2))
    assert near(at_yaw.point, (400, 190))
    assert near(fixed(0, Pose(5.0, -3.0, 0.0)).now(Pose(5.0, -2.0, 0.0)).point, (390, 200))      # control


@pytest.mark.parametrize("facing, yaw_deg, now_facing", [
    (0, -90, 90),          # a turn to the right lowers the odometry yaw (counter-clockwise positive) and raises the facing
    (0, 90, 270),          # a turn to the left
    (0, 180, 180),         # a turn of 180
    (90, -180, 270),       # a turn of 180 the other way
    (350, -20, 10),        # a wrap at 360: 350 turned 20 to the right is 10
    (10, 20, 350),         # and back below 0
    (360, 0, 0),           # 360 is stored as 0
])
def test_the_facing_is_carried_by_the_yaw_change(facing, yaw_deg, now_facing):
    tracked = fixed(facing).now(Pose(0.0, 0.0, math.radians(yaw_deg)))
    assert math.isclose(tracked.facing, now_facing, abs_tol=1e-9) and 0 <= tracked.facing < 360
    assert near(tracked.point, AT)                     # a turn in place moves no point


def test_a_walk_after_a_turn():
    """Facing 0, a turn of 90 to the right (yaw -90), then 1 m forward (odometry -y at that yaw): 10 px right, facing 90. The step's
    two updates: the turn walked nothing, the walk 1 m."""
    tracker = fixed(0).moved(Pose(0.0, 0.0, -math.pi / 2)).moved(Pose(0.0, -1.0, -math.pi / 2))
    tracked = tracker.now()
    assert near(tracked.point, (410, 200)) and math.isclose(tracked.facing, 90) and math.isclose(tracked.walked_m, 1.0)


def test_a_point_that_leaves_the_picture_is_kept_never_clipped_and_said():
    tracked = fixed(0).now(Pose(25.0, 0.0, 0.0))            # 25 m up: 250 px above a point 200 px from the top
    assert near(tracked.point, (400, -50)) and tracked.inside is False
    edge = fixed(0).now(Pose(20.0, 0.0, 0.0))               # exactly on the top edge: on the picture
    assert near(edge.point, (400, 0)) and edge.inside is True
    right, bottom = fixed(90).now(Pose(40.0, 0.0, 0.0)), fixed(180).now(Pose(20.0, 0.0, 0.0))     # the far edges: x = W, y = H
    assert near(right.point, (800, 200)) and right.inside is True and near(bottom.point, (400, 400)) and bottom.inside is True
    assert fixed(90).now(Pose(40.1, 0.0, 0.0)).inside is False                                   # control: just past it


def test_the_metres_since_the_fix_add_up_each_action_s_displacement():
    """Two walks, 1 m forward then 1 m to the left: 2 m walked though the robot is 1.41 m from the fix; a new fix starts at 0."""
    tracker = fixed(0).moved(Pose(1.0, 0.0, 0.0)).moved(Pose(1.0, 1.0, 0.0))
    assert math.isclose(tracker.now().walked_m, 2.0) and near(tracker.now().point, (390, 190))
    again, _ = tracker.fixed((100, 100), 45, Pose(1.0, 1.0, 0.0))
    assert again.now().walked_m == 0.0


def test_a_new_fix_is_checked_against_where_the_last_one_was_carried_to():
    """Fix (400, 200) facing 0; 1 m forward: carried to (400, 190) facing 0, 1 m walked. A new fix (430, 190) facing 30: 30 px, 3 m,
    its facing 30 degrees clockwise of the carried one. Then the line's numbers start from the new fix."""
    tracker = fixed(0).moved(Pose(1.0, 0.0, 0.0))
    new, check = tracker.fixed((430, 190), 30, Pose(1.0, 0.0, 0.0))
    assert near(check.carried.point, (400, 190)) and math.isclose(check.distance_px, 30) and math.isclose(check.distance_m, 3.0)
    assert math.isclose(check.facing_difference, 30) and math.isclose(check.walked_m, 1.0)
    assert near(new.now().point, (430, 190)) and new.now().facing == 30
    first, none = Tracker(PICTURE, SCALE).fixed(AT, 0, Pose(0, 0, 0))
    assert none is None and first.fix is not None             # the first fix has nothing to be checked against


@pytest.mark.parametrize("new, old, difference", [(10, 350, 20), (350, 10, -20), (180, 0, 180), (0, 180, 180), (90, 90, 0),
                                                  (271, 90, -179)])
def test_the_facing_difference_is_the_smallest_turn(new, old, difference):
    assert math.isclose(facing_difference(new, old), difference)


def test_lost_drops_the_fix_and_moves_keep_none():
    tracker = fixed(0).moved(Pose(1, 0, 0)).lost()
    assert tracker.fix is None and tracker.now() is None and tracker.moved(Pose(2, 0, 0)).now() is None
    again, check = tracker.fixed(AT, 0, Pose(2, 0, 0))
    assert check is None and again.now() is not None            # after lost, a new fix is a first fix


def test_with_no_scale_the_facing_and_the_metres_are_tracked_and_the_point_is_not():
    tracker = fixed(0, scale=None).moved(Pose(0.0, 0.0, -math.pi / 2)).moved(Pose(0.0, -2.0, -math.pi / 2))
    tracked = tracker.now()
    assert tracked.point is None and tracked.inside is None and math.isclose(tracked.facing, 90) and math.isclose(tracked.walked_m, 2)
    _, check = tracker.fixed((10, 10), 100, Pose(0.0, -2.0, -math.pi / 2))
    assert check.distance_px is None and check.distance_m is None and math.isclose(check.facing_difference, 10)
    assert carry(tracker.fix, Pose(1, 0, 0), None)[0] is None


def test_the_scale_has_one_source_the_reading_s_scale_bar():
    """metres per pixel = the bar's meters_per_image_width over the picture's width as sent; None for every reading that gives no
    usable bar (a bar not present, a width null, 0, negative, a bool, NaN, no notes)."""
    assert metres_per_pixel(NOTES, 800) == 0.1 and metres_per_pixel(NOTES, 400) == 0.2
    for bar in ({"present": False, "meters_per_image_width": 80.0}, {"present": True, "meters_per_image_width": None},
                {"present": True, "meters_per_image_width": 0}, {"present": True, "meters_per_image_width": -5.0},
                {"present": True, "meters_per_image_width": True}, {"present": True, "meters_per_image_width": float("nan")},
                {"present": True}, None):
        assert metres_per_pixel({"scale_bar": bar}, 800) is None, bar
    assert metres_per_pixel(None, 800) is None and metres_per_pixel({}, 800) is None
    with pytest.raises(ValueError):
        metres_per_pixel(NOTES, 0)
    # the edge lengths the owned map reads in metres are not a second source: the tracker never reads an edge
    names = {node.attr for node in ast.walk(ast.parse(Path(tp.__file__).read_text(encoding="utf-8")))
             if isinstance(node, ast.Attribute)}
    assert not names & {"edges", "length", "metres"}, names & {"edges", "length", "metres"}


def test_the_tracker_is_deterministic_and_pure():
    """The same inputs give the same numbers; the module imports nothing that reads a clock, a file or a random stream."""
    def run():
        t = Tracker(PICTURE, SCALE)
        t, _ = t.fixed((123.4, 56.7), 33.3, Pose(1.5, -2.5, 0.7))
        t = t.moved(Pose(2.5, -1.0, 0.2)).moved(Pose(3.0, 0.5, -1.1))
        _, check = t.fixed((10, 20), 300, Pose(3.0, 0.5, -1.1))
        return t.now(), check
    assert run() == run()
    imported = {alias.name.split(".")[0] for node in ast.walk(ast.parse(Path(tp.__file__).read_text(encoding="utf-8")))
                if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in
                (node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")])}
    assert imported <= {"__future__", "dataclasses", "math", "typing"}, imported


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        Tracker((0, 400), SCALE)
    with pytest.raises(ValueError):
        Tracker(PICTURE, 0.0)
    with pytest.raises(ValueError):
        Tracker(PICTURE, SCALE).fixed((float("nan"), 1), 0, Pose(0, 0, 0))
    with pytest.raises(ValueError):
        Pose(float("inf"), 0, 0)
    assert facing_of(-90) == 270 and facing_of(720.5) == 0.5
