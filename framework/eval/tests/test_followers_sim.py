"""FollowerSim on the CPU kinematic backend.

1. The default follower is the plain harness, bit for bit: the same calls on ``BackendSim`` and ``FollowerSim`` give
   identical reports, odometry streams, run logs, truth (trajectory, events, run rules) and run folders, with odometry
   noise on (one random draw per control tick, so one extra or missing tick would show) and a rescue on the way.
2. ``follow_path`` with the harness follower is the harness's own turn_to + walk per waypoint.
3. The NavVerse waypoint follower is held to the shared rules: safety stop, stuck, fell and rescue, episode caps,
   odometry only; a non-default follower is named in run.json and the run rules, and refused in a comparison run.
"""
import math

import pytest

from mapnav_eval.episode_end import EpisodeEnded
from mapnav_eval.run_config import RunConfig
from mapnav_eval.sim import BackendSim, FollowReport, Pose2D, SimConfig
from mapnav_eval.sim.followers import CORE_MODULES, FollowerConfig
from mapnav_eval.sim.followers.sim import FollowerSim
from mapnav_eval.sim.kinematic import KinematicBackend

from eval_support import AREA_FRAME, AREA_RULE, CAPS, follower, run_files, small_config, small_rig

WALL = (8.0, 9.0, -6.0, 6.0, 0.0, 2.0)          # a wall 8 m ahead of the start, across the path
SCRIPT = [
    ("capture_views", {}),
    ("turn", {"delta_yaw_deg": 35.0}),
    ("set_walk_capture", {"every_s": 0.5}),
    ("walk", {"distance_m": 3.0}),
    ("set_walk_capture", {"every_s": None}),
    ("turn_to", {"yaw_odo_deg": -20.0}),
    ("follow_segments", {"segments": [(20.0, 2.0), (-45.0, 1.5), (5.0, 0.0)]}),
    ("capture_frame", {"camera_id": "front_b000"}),
    ("turn_to", {"yaw_odo_deg": 0.0}),
    ("walk", {"distance_m": 10.0}),              # blocked by the wall
    ("turn", {"delta_yaw_deg": 180.0}),
    ("walk", {"distance_m": 0.15}),
    ("drain_walk_frames", {}),
]


def _as_plain(value):
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if isinstance(value, list):
        return [_as_plain(v) for v in value]
    if hasattr(value, "frames"):                                     # Views
        return {"frames": [(f.camera_id, f.t, f.bearing_deg, f.index, f.rgb.tobytes(),
                            None if f.depth is None else f.depth.tobytes(), f.odom_pose.as_dict()) for f in value.frames],
                "odom_ref": value.odom_ref.as_dict(), "t": (value.t_start, value.t_end)}
    if hasattr(value, "camera_id"):                                  # Frame
        return (value.camera_id, value.t, value.index, value.rgb.tobytes(), value.odom_pose.as_dict())
    return value


def _play(sim, script, seed=3):
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=seed, run_id="parity_run")
    out = [(name, _as_plain(getattr(sim, name)(**args))) for name, args in script]
    truth = sim._eval_truth()
    return {"replies": out, "odom": [o.as_dict() for o in sim.odometry_stream()], "run_log": sim.run_log(),
            "truth": truth, "files": run_files(sim), "rescues": sim.rescues}


@pytest.mark.parametrize("backend_kw", [{}, {"fall_times": [6.0]}, {"yaw_gain_err": 0.15, "lateral_drift": 0.03}],
                         ids=["plain", "with_rescue", "actuation_error"])
def test_default_follower_is_the_plain_harness(make_follower_sim, backend_kw):
    a, _ = make_follower_sim(cls=BackendSim, boxes=[WALL], backend_kw=backend_kw)
    b, _ = make_follower_sim(cls=FollowerSim, follower=None, boxes=[WALL], backend_kw=backend_kw)
    assert a.cfg.odom_noise.enabled and b.cfg.odom_noise.enabled     # the parity holds with the noise draw too
    ra, rb = _play(a, SCRIPT), _play(b, SCRIPT)
    assert ra["replies"] == rb["replies"]
    assert ra["odom"] == rb["odom"]
    assert ra["run_log"] == rb["run_log"]
    assert ra["truth"] == rb["truth"]                    # trajectory, events, noise draw, run rules, identity
    assert ra["files"] == rb["files"]                    # run.json, sim_log, odometry log, frames
    assert "follower" not in rb["truth"]["run_rules"]
    walk_10 = [r for n, r in ra["replies"] if n == "walk" and r["commanded_m"] == 10.0][0]
    assert walk_10["ending"] == "blocked"                # the safety stop was exercised
    if backend_kw.get("fall_times"):
        assert ra["rescues"] == 1                        # so was the rescue


def test_harness_follow_path_is_turn_to_then_walk(make_follower_sim):
    pts = [[3.0, 1.0], [4.0, 4.0], [2.0, 5.0]]
    a, _ = make_follower_sim(cls=BackendSim)
    b, _ = make_follower_sim(cls=FollowerSim)
    a.reset(Pose2D(0, 0, 0), seed=5, run_id="r")
    b.reset(Pose2D(0, 0, 0), seed=5, run_id="r")
    manual = []
    for x, y in pts:
        o = a.odometry()
        tr = a.turn_to(math.degrees(math.atan2(y - o.y, x - o.x)))
        wr = a.walk(math.hypot(x - o.x, y - o.y))
        manual.append({"turn": tr.as_dict(), "walk": wr.as_dict()})
    rep = b.follow_path(pts)
    assert rep.ending == "done" and rep.waypoints_reached == 3 and rep.follower == "harness"
    assert rep.segments == manual
    assert [o.as_dict() for o in a.odometry_stream()] == [o.as_dict() for o in b.odometry_stream()]
    assert a._eval_truth()["trajectory"] == b._eval_truth()["trajectory"]
    assert rep.final_error_m < 0.3


def test_navverse_follower_reaches_a_path(make_follower_sim):
    sim, be = make_follower_sim(follower=follower(), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    pts = [[2.0, 0.0], [3.0, 1.5], [3.0, 3.0]]
    rep = sim.follow_path(pts)
    assert rep.ending == "done" and rep.waypoints_reached == 3
    assert rep.final_error_m <= 0.05 + 0.03            # term_dist, plus what the settle lets the robot coast
    assert rep.commanded_path_m == pytest.approx(2.0 + math.hypot(1, 1.5) + 1.5)
    assert rep.odom_path_m >= rep.commanded_path_m - 0.6   # the lookahead may cut corners, never by much
    assert math.hypot(be.x - 3.0, be.y - 3.0) <= 0.1    # noise off: the true pose agrees with odometry
    assert "follow_path" in [r["op"] for r in sim.run_log()]


def test_navverse_follower_final_heading(make_follower_sim):
    """A unicycle profile reaches the point, then turns in place to the heading (NavVerse's combined final approach
    stalls without sideways motion: with it the robot ended 0.32 m beside the point, facing 170 deg, commanding ~0)."""
    sim, _ = make_follower_sim(follower=follower(), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[2.0, 1.0]], final_yaw_deg=170.0)
    assert rep.ending == "done" and rep.final_error_m <= 0.05 + 0.03
    assert abs(((sim.odometry().yaw_deg - 170.0) + 180.0) % 360.0 - 180.0) <= 3.0 + 0.5
    holo, _ = make_follower_sim(follower=follower(max_vel=(0.6, 0.6, 1.0), min_vel=(0.35, 0.15, 0.4)), noise=False)
    holo.reset(Pose2D(0, 0, 0), seed=1)
    rep = holo.follow_path([[2.0, 1.0]], final_yaw_deg=170.0)      # sideways allowed: one combined approach
    assert rep.ending == "done" and rep.final_error_m <= 0.05 + 0.03


def test_navverse_follower_obeys_the_safety_stop(make_follower_sim):
    sim, be = make_follower_sim(follower=follower(), boxes=[WALL], noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[12.0, 0.0]])
    assert rep.ending == "blocked" and rep.blocked_at_m == pytest.approx(rep.odom_path_m, abs=0.2)
    cam_x = be.x + 0.345
    assert 8.0 - cam_x < 0.6 + 0.35                     # stopped by the stop distance, before the wall
    assert be.x < 8.0 - 0.3                             # and never touched it (robot radius 0.3 m)


def test_navverse_follower_stuck_without_safety(make_follower_sim):
    sim, be = make_follower_sim(follower=follower(), boxes=[WALL], noise=False, safety_enabled=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[12.0, 0.0]])
    assert rep.ending == "stuck"


def test_navverse_follower_fell_is_rescued(make_follower_sim):
    sim, _ = make_follower_sim(follower=follower(), noise=False, backend_kw={"fall_times": [2.0]})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[6.0, 0.0]])
    assert rep.ending == "fell" and rep.rescued and sim.rescues == 1


def test_navverse_follower_timeout(make_follower_sim):
    sim, _ = make_follower_sim(follower=follower(), noise=False, backend_kw={"speed_gain_err": -0.9})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    rep = sim.follow_path([[5.0, 0.0]])
    budget = sim.p.turn_timeout_s + sim.p.walk_timeout_s(5.0)
    assert rep.ending == "timeout" and budget <= rep.sim_time_s <= budget + sim.p.settle_s + 0.1


def test_episode_cap_ends_a_follow(make_follower_sim):
    sim, _ = make_follower_sim(follower=follower(), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    sim._caps["max_walk_m"] = 2.0                        # a binding per-episode cap, as BackendSim enforces it
    with pytest.raises(EpisodeEnded) as e:
        sim.follow_path([[6.0, 0.0]])
    assert e.value.end_reason == "budget:walk_m"


def test_follower_reads_odometry_not_the_true_pose(make_follower_sim):
    """With a distance scale error the odometry drifts from the truth: the follower closes on the waypoint in
    ODOMETRY, so the true pose ends short of it."""
    sim, be = make_follower_sim(follower=follower(), noise=True)
    sim.reset(Pose2D(0, 0, 0), seed=11)
    sim.odo.scale_err = 0.10                             # a 10 % scale error (the declared model draws ~N(0, 2 %))
    rep = sim.follow_path([[10.0, 0.0], [10.0, 10.0]])
    o = sim.odometry()
    assert rep.ending == "done" and math.hypot(o.x - 10.0, o.y - 10.0) <= 0.1
    assert math.hypot(be.x - 10.0, be.y - 10.0) > 0.5    # the true pose is elsewhere: no truth was used


def test_routed_primitives(make_follower_sim):
    sim, _ = make_follower_sim(follower=follower(route=True), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    t = sim.turn(90.0)
    assert t.ending == "done" and abs(t.odom_turn_deg - 90.0) <= 3.0 + 0.5
    w = sim.walk(4.0)
    assert w.ending == "done" and abs(w.odom_distance_m - 4.0) <= 0.08
    segs = sim.follow_segments([(-90.0, 2.0)])
    assert segs[0].walk.ending == "done"
    ops = [r for r in sim.run_log() if r["op"] in ("turn", "walk")]
    assert ops and all(r.get("follower") == "navverse_waypoint" for r in ops)
    with pytest.raises(ValueError):
        sim.walk(0.1)                                    # the same range check as the harness walk


def test_non_default_follower_is_named_in_the_run_rules(make_follower_sim):
    sim, _ = make_follower_sim(follower=follower(term_dist=0.08))
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="nv")
    rules = sim._eval_truth()["run_rules"]
    assert rules["follower"]["name"] == "navverse_waypoint"
    assert rules["follower"]["constants"]["term_dist"] == 0.08
    assert set(rules["follower"]["code"]["sha256"]) == set(CORE_MODULES) | {
        "mapnav_eval.sim.followers.builtin", "mapnav_eval.sim.followers.navverse"}
    assert all(len(h) == 64 for h in rules["follower"]["code"]["sha256"].values())
    assert run_files(sim)["run.json"]["run_meta"]["follower"]["name"] == "navverse_waypoint"


def test_comparison_run_refuses_another_lower_layer():
    """A comparison run that passes every other check of the simulator (the out-of-area rule) takes the harness
    follower and refuses any other; a diagnostic run takes either."""
    rc = RunConfig(**CAPS, method="x", area_rule_sha256=AREA_RULE)
    assert rc.purpose == "comparison"
    FollowerSim(KinematicBackend(), SimConfig(), run_config=rc, area_frame=AREA_FRAME)              # the default
    with pytest.raises(ValueError, match="lower layer"):
        FollowerSim(KinematicBackend(), SimConfig(), run_config=rc, area_frame=AREA_FRAME, follower=follower())
    with pytest.raises(ValueError, match="lower layer"):         # the harness follower with an override is not it
        FollowerSim(KinematicBackend(), SimConfig(), run_config=rc, area_frame=AREA_FRAME,
                    follower=FollowerConfig(name="navverse_waypoint", route_primitives=True))
    diag = RunConfig(method="x", purpose="diagnostic", rig=small_rig().as_dict())
    FollowerSim(KinematicBackend(), small_config(), run_config=diag, follower=follower())


@pytest.mark.parametrize("bad", [[], [1.0, 2.0], [[0.0, 0.0, 0.0]], [[float("nan"), 1.0]], [[50.0, 0.0]]])
def test_waypoint_validation(make_follower_sim, bad):
    sim, _ = make_follower_sim(follower=follower())
    sim.reset(Pose2D(0, 0, 0), seed=1)
    with pytest.raises(ValueError):
        sim.follow_path(bad)


def test_follower_config_validation():
    with pytest.raises(ValueError):
        FollowerConfig(name="nope")
    with pytest.raises(ValueError):
        FollowerConfig(name="navverse_waypoint", params={"no_such_constant": 1})
    with pytest.raises(ValueError):
        FollowerConfig(name="harness", route_primitives=True)
    assert FollowerConfig().is_default and not follower().is_default
    assert FollowerConfig(name="harness", params={}).is_default


def test_report_round_trip_and_text():
    rep = FollowReport("navverse_waypoint", 2, 1, 6.0, 3.2, 3.1, 2.9, -30.0, "blocked", 3.2, False, 9.5)
    assert FollowReport.from_dict(rep.as_dict()) == rep                  # exact: as_dict keeps 4 decimals
    assert "blocked after 3.2 m" in rep.text() and "30 deg right" in rep.text()
