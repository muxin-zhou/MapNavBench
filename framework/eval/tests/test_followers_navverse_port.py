"""The NavVerse follower port reproduces the ORIGINAL file step for step.

``data/followers/navverse_followers_golden.json.gz`` was recorded by running NavVerse-Benchmark's own
``navverse/path_following.py`` (commit 8b89bfe, sha256 in the file) in closed loop under torch and scipy (the producer: ``data/followers/make_navverse_golden.py``). Replaying the
recorded poses through the port must give the same command at every step (the original returned a float32 tensor, so
the port's float64 command is compared after the same float32 rounding) and the same follower state after it.
"""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from mapnav_eval.sim.followers.navverse import (NO_YAW, KinematicPIDPoseFollower, WaypointFollower,
                                                as_waypoint_array)

GOLDEN = json.loads(gzip.decompress((Path(__file__).parent / "data" / "followers" / "navverse_followers_golden.json.gz")
                                    .read_bytes()))
SOURCE_SHA256 = "0330c8b0d5619ad5"


def scenarios(kind):
    return [s for s in GOLDEN["scenarios"] if s["kind"] == kind]


def test_golden_is_from_the_pinned_source():
    assert GOLDEN["source_sha256"].startswith(SOURCE_SHA256)
    assert len(scenarios("waypoint")) >= 8 and len(scenarios("pose")) >= 2
    arrivals = [s["rows"][-1]["state"]["arrived_at_goal"] for s in scenarios("waypoint") if s["rows"]]
    assert any(arrivals) and not all(arrivals)          # both endings are exercised


@pytest.mark.parametrize("scenario", scenarios("waypoint"), ids=lambda s: s["name"])
def test_waypoint_follower_replays_the_original(scenario):
    f = WaypointFollower(**scenario["params"])
    assert scenario["rows"], "every scenario records at least one step"
    for row in scenario["rows"]:
        x, y, _ = row["pose"]
        cmd = f.update((x, y), row["yaw_derived"], scenario["waypoints"])
        assert [float(np.float32(c)) for c in cmd] == row["cmd"], (scenario["name"], row["k"])
        st = row["state"]
        assert f.current_wp_idx == st["current_wp_idx"], (scenario["name"], row["k"])
        assert f.arrived_at_goal == st["arrived_at_goal"], (scenario["name"], row["k"])
        assert list(f.error_integral) == st["error_integral"], (scenario["name"], row["k"])
        assert list(f.last_error) == st["last_error"], (scenario["name"], row["k"])


@pytest.mark.parametrize("scenario", scenarios("pose"), ids=lambda s: s["name"])
def test_pose_follower_replays_the_original(scenario):
    f = KinematicPIDPoseFollower(**scenario["params"])
    for row in scenario["rows"]:
        nxt = f.update(row["pose"], row["ref"], scenario["dt"])
        assert list(nxt) == row["next"], (scenario["name"], row["k"])
        assert list(f.previous_command) == row["command"], (scenario["name"], row["k"])


def test_reported_arrival_events():
    f = WaypointFollower(term_dist=0.05)
    assert f.update((0.0, 0.0), 0.0, [[0.01, 0.0, NO_YAW]]) == (0.0, 0.0, 0.0)
    assert f.arrived_at_goal and f.last_event == "reached_goal"
    f = WaypointFollower()
    assert f.update((0.0, 0.0), 0.0, []) == (0.0, 0.0, 0.0) and f.last_event is None


def test_two_column_waypoints_mean_no_heading():
    arr = as_waypoint_array([[1, 2], [3, 4]])
    assert arr.dtype == float and arr.shape == (2, 3) and (arr[:, 2] == NO_YAW).all()
    a, b = WaypointFollower(), WaypointFollower()
    assert a.update((0.0, 0.0), 0.3, [[2.0, 1.0]]) == b.update((0.0, 0.0), 0.3, [[2.0, 1.0, NO_YAW]])
    with pytest.raises(ValueError):
        as_waypoint_array([1.0, 2.0])
    assert math.isclose(arr[1, 0], 3.0)
