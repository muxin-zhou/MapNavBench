"""Pixel -> bearing / range through the native rig calibration (offline)."""
import math

import pytest

from mapnav_toolkit.controller import frame_for_view
from mapnav_toolkit.pixel_targets import bearing_of, pixel_height, pixel_ray, pixel_target
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter


@pytest.fixture
def observation():
    return FakeAdapter().capture()


def pixel_bearing(calibration, u, v):
    """The bearing of a pixel's ray (no range needed)."""
    _, direction = pixel_ray(calibration, u, v)
    return bearing_of(direction[0], direction[1])


def test_centre_pixel_bearings_of_the_four_views(observation):
    expected = {"front_b000": 0.0, "front_b090": 90.0, "front_b180": 180.0, "front_b270": -90.0}
    for frame in observation.frames:
        cal = frame.calibration
        bearing = pixel_bearing(cal, cal.cx, cal.cy)
        error = (bearing - expected[frame.camera_id] + 180) % 360 - 180
        assert abs(error) < 1e-6, frame.camera_id


def test_image_right_is_clockwise_and_edges_span_the_hfov(observation):
    cal = observation.frames[0].calibration
    right = pixel_bearing(cal, cal.width - 0.5, cal.cy)
    left = pixel_bearing(cal, -0.5, cal.cy)
    assert right == pytest.approx(45.0, abs=0.01) and left == pytest.approx(-45.0, abs=0.01)
    # The right view's left image edge points straight ahead (90 - 45).
    assert pixel_bearing(observation.frames[1].calibration, -0.5, cal.cy) == pytest.approx(45.0, abs=0.01)


def test_ground_plane_range_below_the_horizon(observation):
    cal = observation.frames[0].calibration          # level camera 0.345 m ahead, 0.325 m high
    ahead = 2.0                                       # ground point 2 m ahead of the camera
    v = cal.cy + cal.fy * cal.T_base_cam[2][3] / ahead
    target = pixel_target("front_b000", cal, (cal.cx, v))
    assert target.range_source == "ground_plane"
    assert target.range_m == pytest.approx(ahead + cal.T_base_cam[0][3], abs=1e-6)
    assert target.bearing_deg == pytest.approx(0.0, abs=1e-6)
    above = pixel_target("front_b000", cal, (cal.cx, cal.cy - 3))
    assert above.range_source == "none" and above.range_m is None


def test_depth_range_where_the_executor_measured_it():
    adapter = FakeAdapter([Box(5.0, 5.5, -1.0, 1.0)])
    observation = adapter.capture()
    frame = observation.frames[0]
    cal = frame.calibration
    depth = adapter.depth_frame(observation.id, frame.camera_id)
    target = pixel_target("front_b000", cal, (cal.cx, cal.cy - 3), depth=depth)
    assert target.range_source == "depth" and target.range_m == pytest.approx(5.0, abs=0.02)
    # Depth of another observation is never served.
    assert adapter.depth_frame("another", frame.camera_id) is None


def test_a_depth_point_s_height_above_the_ground_by_the_same_reading():
    """Round 3 T8 (the review's SF1): ``pixel_height`` reads a pixel as ``pixel_target`` does (its ray through the pixel's centre and
    its depth) and gives that point's height above the level ground. A wall 5 m ahead: at the camera's own row it is at the camera's
    height, 3 rows up (at the pixel centre's row) 3 * (5.0 - 0.345) / fy higher; the floor near the bottom row is at 0; with no depth
    the ground point is not told (None), nor is the sky."""
    adapter = FakeAdapter([Box(5.0, 5.5, -1.0, 1.0, height_m=2.0)])
    observation = adapter.capture()
    frame = observation.frames[0]
    cal = frame.calibration
    depth = adapter.depth_frame(observation.id, frame.camera_id)
    camera_z = cal.T_base_cam[2][3]
    row = round(cal.cy - 3)
    high = pixel_height("front_b000", cal, (cal.cx, cal.cy - 3), depth=depth)
    assert high == pytest.approx(camera_z + (5.0 - 0.345) * (cal.cy - row) / cal.fy, abs=0.01)
    assert pixel_height("front_b000", cal, (cal.cx, cal.height - 1), depth=depth) == pytest.approx(0.0, abs=0.01)
    assert pixel_height("front_b000", cal, (cal.cx, cal.height - 1)) is None
    assert pixel_height("front_b000", cal, (cal.cx, 0), depth=depth) is None
    assert pixel_target("front_b000", cal, (cal.cx, cal.cy - 3), depth=depth).range_m == pytest.approx(5.0, abs=0.02)


def test_stored_view_names_map_to_the_rig_frame_at_that_bearing(observation):
    assert frame_for_view(observation, "right_b090").camera_id == "front_b090"
    assert frame_for_view(observation, "left_b270").camera_id == "front_b270"
    assert frame_for_view(observation, "front_b000").camera_id == "front_b000"
    with pytest.raises(ValueError):
        frame_for_view(observation, "up_b045")


def test_pixel_outside_the_view_is_rejected(observation):
    with pytest.raises(ValueError):
        pixel_target("front_b000", observation.frames[0].calibration, (1e4, 0))
    # A View.calibration dict works like the typed calibration.
    cal = observation.frames[0].calibration
    assert pixel_bearing(cal.to_dict(), 0, cal.cy) == pytest.approx(pixel_bearing(cal, 0, cal.cy))
    assert math.isfinite(pixel_bearing(cal, 0, 0))
