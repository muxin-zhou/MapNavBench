"""The robot's pose from the trip's start and the start by a fix (round 3 T3, mip_nav's ``odometry=line``;
``mapnav_toolkit.tracked_position.from_start`` and ``start_of``): both are the one transform, ``carry``. Hand-worked cases
(each axis and each sign, a turn of 180, a wrap at 360, a walk after a turn, an origin that is not the odometry's own), a
property that ties the pose from the start to the tracker, and the start by a fix (a round trip, no scale, a start off the
picture)."""
import ast
import math
import random
from pathlib import Path

import pytest

from mapnav_toolkit import tracked_position as tp
from mapnav_toolkit.tracked_position import Fix, FromStart, Pose, Start, Tracker, carry, from_start, start_of

PICTURE = (800, 400)
ORIGIN = Pose(0.0, 0.0, 0.0)


def close(a, b, tol=1e-9):
    return all(math.isclose(x, y, abs_tol=tol) for x, y in zip(a, b))


@pytest.mark.parametrize("pose, ahead, right, facing", [
    (Pose(1, 0, 0), 1, 0, 0),                                 # 1 m forward (odometry +x): 1 m ahead
    (Pose(-1, 0, 0), -1, 0, 0),                               # 1 m backward: behind
    (Pose(0, -1, 0), 0, 1, 0),                                # odometry -y is the robot's right
    (Pose(0, 1, 0), 0, -1, 0),                                # +y its left: right is negative
    (Pose(0, 0, math.radians(-90)), 0, 0, 90),                # a turn to the right lowers the yaw, raises the facing
    (Pose(0, 0, math.radians(90)), 0, 0, 270),                # a turn to the left
    (Pose(0, 0, math.pi), 0, 0, 180),                         # a turn of 180
    (Pose(0, 0, -math.pi), 0, 0, 180),                        # the other way round
    (Pose(0, 0, math.radians(10)), 0, 0, 350),                # a wrap below 0
    (Pose(0, -2, -math.pi / 2), 0, 2, 90),                    # right 90, then 2 m: 2 m to the right, facing 90
    (Pose(3, 4, 0), 3, -4, 0),                                # both axes at once
])
def test_each_axis_each_sign_and_each_turn(pose, ahead, right, facing):
    got = from_start(ORIGIN, pose)
    assert close((got.ahead_m, got.right_m, got.facing), (ahead, right, facing)) and 0 <= got.facing < 360


def test_the_origin_is_the_first_pose_in_its_own_frame():
    """An origin that is not the odometry's zero: the trip started at (5, -3) facing odometry +y (yaw 90). 1 m along +y is 1 m
    ahead; 1 m along +x is 1 m to the right (facing +y, +x is on its right); a yaw of 80 then is a turn of 10 to the right. Control: the same pose against the
    odometry's zero is not that."""
    origin = Pose(5.0, -3.0, math.pi / 2)
    got = from_start(origin, Pose(5.0, -2.0, math.pi / 2))
    assert close((got.ahead_m, got.right_m, got.facing), (1, 0, 0))
    got = from_start(origin, Pose(6.0, -3.0, math.radians(80)))
    assert close((got.ahead_m, got.right_m, got.facing), (0, 1, 10))
    control = from_start(ORIGIN, Pose(5.0, -2.0, math.pi / 2))
    assert not close((control.ahead_m, control.right_m), (1, 0))


def test_a_wrap_at_360_from_an_origin_near_it():
    got = from_start(Pose(0, 0, math.radians(-350)), Pose(0, 0, math.radians(-10)))     # yaw -350 is 10: it fell 20, right 20
    assert math.isclose(got.facing, 20, abs_tol=1e-9)
    got = from_start(Pose(0, 0, math.radians(170)), Pose(0, 0, math.radians(-170)))     # 170 to 190 (-170): left 20, so 340
    assert math.isclose(got.facing, 340, abs_tol=1e-9)


def test_it_is_carry_and_nothing_else():
    """The one transform: from_start is carry of a fix at the origin with facing 0 on one metre a pixel, its point (right,
    -ahead). The module defines one function that turns a displacement (``carry``): no second cos/sin pair."""
    origin, pose = Pose(1.5, -2.0, 0.7), Pose(-3.0, 4.0, -2.1)
    (x, y), facing = carry(Fix((0.0, 0.0), 0.0, origin), pose, 1.0)
    assert from_start(origin, pose) == FromStart(-y, x, facing)
    tree = ast.parse(Path(tp.__file__).read_text())
    turners = sorted({node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                      and any(isinstance(n, ast.Attribute) and n.attr in ("cos", "sin") for n in ast.walk(node))})
    assert turners == ["carry"]


def test_the_pose_from_the_start_is_tied_to_the_tracker():
    """For a fix given at the trip's first pose with facing f on a map of scale s, the tracked point after any moves is the fix's
    point plus (ahead, right) turned by f onto the picture (ahead is (sin f, -cos f), right is (cos f, sin f)) and divided by s;
    and the tracked facing is f plus the facing from the start."""
    rng = random.Random(20261112)
    for _ in range(200):
        origin = Pose(rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-math.pi, math.pi))
        f, s = rng.uniform(0, 360), rng.uniform(0.02, 2.0)
        point = (rng.uniform(0, 800), rng.uniform(0, 400))
        tracker, _ = Tracker(PICTURE, s).fixed(point, f, origin)
        pose = origin
        for _ in range(rng.randint(1, 6)):
            pose = Pose(pose.x_m + rng.uniform(-5, 5), pose.y_m + rng.uniform(-5, 5), pose.yaw_rad + rng.uniform(-3, 3))
            tracker = tracker.moved(pose)
        tracked, odo = tracker.now(), from_start(origin, pose)
        r = math.radians(f)
        expected = (point[0] + (odo.ahead_m * math.sin(r) + odo.right_m * math.cos(r)) / s,
                    point[1] + (-odo.ahead_m * math.cos(r) + odo.right_m * math.sin(r)) / s)
        assert close(tracked.point, expected, 1e-6)
        assert math.isclose((f + odo.facing) % 360, tracked.facing, abs_tol=1e-6) or \
            math.isclose(abs((f + odo.facing) % 360 - tracked.facing), 360, abs_tol=1e-6)


def test_the_start_by_a_fix_carried_forward_gives_the_fix_back():
    """A round trip: the start a fix implies, held as a fix at the trip's first pose and carried to the fix's pose by the same
    odometry, is the fix again. Hand-worked: the robot walked 2 m forward, then turned 90 to the right; a fix there at (400, 200)
    facing 90 on 0.1 m a pixel means it first faced the picture's top (90 less the right turn), so the start is 2 m back along
    that way, 20 px down: (400, 220), facing 0."""
    origin, at = Pose(0, 0, 0), Pose(2, 0, -math.pi / 2)
    fix = Fix((400.0, 200.0), 90.0, at)
    start = start_of(fix, origin, 0.1, PICTURE)
    assert close(start.point, (400, 220)) and math.isclose(start.facing, 0, abs_tol=1e-9) and start.inside is True
    rng = random.Random(7)
    for _ in range(100):
        origin = Pose(rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(-3, 3))
        at = Pose(rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(-3, 3))
        fix = Fix((rng.uniform(0, 800), rng.uniform(0, 400)), rng.uniform(0, 359.9), at)
        start = start_of(fix, origin, 0.1, PICTURE)
        back, facing = carry(Fix(start.point, start.facing, origin), at, 0.1)
        assert close(back, fix.point, 1e-6)
        assert math.isclose(facing, fix.facing, abs_tol=1e-6) or math.isclose(abs(facing - fix.facing), 360, abs_tol=1e-6)


def test_with_no_scale_the_start_is_the_facing_only():
    fix = Fix((400.0, 200.0), 90.0, Pose(2, 0, -math.pi / 2))
    assert start_of(fix, ORIGIN, None, PICTURE) == Start(None, start_of(fix, ORIGIN, 0.1, PICTURE).facing, None)
    assert math.isclose(start_of(fix, ORIGIN, None, PICTURE).facing, 0, abs_tol=1e-9)


def test_a_start_off_the_picture_is_kept_never_clipped():
    """The robot walked 30 m forward; a fix at (400, 10) facing 0 puts the start 300 px below it, at (400, 310) on 0.1 m a pixel:
    on the picture. At (400, 200), 30 m is (400, 500): off it, kept as it is. The far edges are on the picture."""
    at = Pose(30, 0, 0)
    assert start_of(Fix((400.0, 10.0), 0.0, at), ORIGIN, 0.1, PICTURE).inside is True
    off = start_of(Fix((400.0, 200.0), 0.0, at), ORIGIN, 0.1, PICTURE)
    assert close(off.point, (400, 500)) and off.inside is False
    edge = start_of(Fix((800.0, 100.0), 0.0, at), ORIGIN, 0.1, PICTURE)
    assert close(edge.point, (800, 400)) and edge.inside is True
