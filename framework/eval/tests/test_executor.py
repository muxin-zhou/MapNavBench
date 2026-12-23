"""The executor primitives of SPEC §2.4 on the CPU kinematic backend (no Isaac)."""
import json
import math

import pytest

from mapnav_eval.sim import Pose2D, method_view

WALL_X = 5.0


def test_turn_reaches_tolerance(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    for d in (90, -90, 45, 180, -135, 10):
        r = sim.turn(d)
        assert r.ending == "done" and not r.rescued
        assert abs(r.odom_turn_deg - d) <= 3.0 + 1e-9
        assert r.sim_time_s < 15.0 + 1.0


def test_turn_timeout_when_robot_cannot_turn(make_sim):
    sim, be = make_sim(backend_kw={"yaw_gain_err": -1.0})      # the robot ignores yaw-rate commands
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.turn(90)
    assert r.ending == "timeout"
    assert 15.0 <= r.sim_time_s <= 15.0 + 1.0


def test_walk_done_and_timeout_formula(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.walk(3.0)
    assert r.ending == "done" and r.blocked_at_m is None
    assert r.odom_distance_m >= 3.0
    assert sim.p.walk_timeout_s(3.0) == pytest.approx(2 * 3.0 / 0.6 + 10.0)


@pytest.mark.parametrize("d", [0.1, 40.5])
def test_walk_range(make_sim, d):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    with pytest.raises(ValueError):
        sim.walk(d)


def test_short_walk_allowed(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.walk(0.15)                                          # R-H3: down to 0.15 m
    assert r.ending == "done"


def test_safety_stop_blocks_before_wall(make_sim):
    sim, be = make_sim(boxes=[(WALL_X, WALL_X + 1, -3, 3, 0.0, 2.0)])
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.walk(10.0)
    assert r.ending == "blocked"
    assert r.blocked_at_m == pytest.approx(r.odom_distance_m, abs=0.2)
    cam_x = be.x + 0.345
    assert 0.0 < WALL_X - cam_x < 0.6                       # stopped inside the stop distance, no contact
    # two consecutive positive checks at 10 Hz
    lines = [json.loads(l) for l in open(sim.run_dir / "executor.jsonl")]
    hits = [l for l in lines if l.get("check") == "safety" and l["hit"]]
    assert hits[-1]["consecutive"] == 2
    assert "depth" not in r.text().lower()


def test_a_safety_stop_ends_the_walk_and_the_trip_goes_on(make_sim):
    """Owner decision O65: only the walk stops."""
    sim, be = make_sim(boxes=[(WALL_X, WALL_X + 1, -3, 3, 0.0, 2.0)])
    sim.reset(Pose2D(0, 0, 0), seed=1)
    assert sim.walk(10.0).ending == "blocked" and sim.end_reason is None
    assert sim.turn(180).ending == "done" and sim.walk(2.0).ending == "done"


def test_low_obstacle_below_corridor_makes_stuck(make_sim):
    # 10 cm high bar: under the corridor floor (invisible to the safety check) but it blocks the body here
    sim, be = make_sim(boxes=[(2.0, 2.5, -3, 3, 0.0, 0.10)], step_height=0.05)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.walk(6.0)
    assert r.ending == "stuck"
    assert r.odom_distance_m < 2.0


def test_fell_rescue(make_sim):
    sim, be = make_sim(backend_kw={"fall_at_t": 4.0})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.walk(10.0)
    assert r.ending == "fell" and r.rescued
    assert sim.rescues == 1
    tr = sim._eval_truth()
    ev = [e for e in tr["events"] if e["event"] == "rescue"]
    assert len(ev) == 1 and ev[0]["restored_to_t"] <= 4.0 - 1.0 + 1e-6
    # after the rescue the robot is upright again and can walk on
    r2 = sim.walk(1.0)
    assert r2.ending == "done"


def test_heading_hold(make_sim):
    # the robot's true heading wanders by 0.05 rad/s while walking; heading hold on odometry (noise off) corrects it
    sim, be = make_sim(backend_kw={"yaw_drift_rad_s": 0.05})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.walk(8.0)
    assert r.ending == "done"
    assert abs(math.degrees(be.yaw)) < 3.0
    assert abs(be.y) < 0.3


def test_capture_views_bearings_without_turning(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    v = sim.capture_views()
    assert [f.bearing_deg for f in v.frames] == [0.0, 90.0, 180.0, 270.0]
    for f in v.frames:                                      # the rig: every frame at the start heading, no turn
        assert f.odom_pose.yaw_deg == pytest.approx(0.0)
        assert f.rgb.shape == (36, 64, 3) and f.depth.shape == (36, 64)
    assert v.turns == [] and v.mode == "rig"
    assert v.odom_ref.yaw_deg == pytest.approx(0.0)


def test_follow_segments_stops_at_first_failure(make_sim):
    sim, be = make_sim(boxes=[(WALL_X, WALL_X + 1, -3, 3, 0.0, 2.0)])
    sim.reset(Pose2D(0, 0, 0), seed=1)
    res = sim.follow_segments([(0.0, 2.0), (0.0, 10.0), (90.0, 1.0)])
    assert len(res) == 2
    assert res[0].walk.ending == "done" and res[1].walk.ending == "blocked"


def test_walk_capture(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    sim.set_walk_capture(0.5, ("front_b000",))
    r = sim.walk(3.0)
    frames = sim.drain_walk_frames()
    n_expected = int(r.sim_time_s / 0.5)
    assert abs(len(frames) - n_expected) <= 2
    assert all(f.depth is not None for f in frames)
    assert sim.drain_walk_frames() == []


def test_run_folder_has_no_truth(make_sim, tmp_path):
    sim, be = make_sim()
    start = Pose2D(123.456, -78.9012, 33.0)
    sim.reset(start, seed=4, run_id="r1")
    sim.capture_views()
    sim.walk(2.0)
    rd = sim.run_dir
    for name in ("run.json", "sim_log.jsonl", "odom.jsonl", "executor.jsonl"):
        assert (rd / name).exists()
    blob = "".join(p.read_text() for p in rd.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl"))
    assert "123.45" not in blob and "-78.90" not in blob    # the world start pose is nowhere in the run folder
    tr = sim._eval_truth()
    assert tr["trajectory"][0]["x"] == pytest.approx(123.456, abs=1e-3)


def test_method_view_of_backend_sim(make_sim):
    sim, be = make_sim(runs=False)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    mv = method_view(sim)
    assert mv.walk(1.0).ending == "done"
    for name in ("_eval_truth", "_oracle_true_pose", "backend", "reset", "odo"):
        with pytest.raises(AttributeError):
            getattr(mv, name)


def test_start_table_ids(make_sim, tmp_path):
    from mapnav_eval.sim import BackendSim
    from mapnav_eval.sim.kinematic import KinematicBackend
    from eval_support import small_config
    sim = BackendSim(KinematicBackend(), small_config(), start_table={"s1": Pose2D(1, 2, 90)})
    sim.reset("s1", seed=3)
    assert sim._eval_true_pose()["x"] == pytest.approx(1.0)
    with pytest.raises(KeyError):
        sim.reset("nope", seed=3)


def test_turn_stall_recovery(make_sim):
    # the robot ignores |wz| < 0.45 rad/s, above the 0.4 rad/s floor: the stall handler must raise the floor
    sim, be = make_sim(backend_kw={"yaw_deadzone_rad_s": 0.45})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r = sim.turn(60)
    assert r.ending == "done" and abs(r.odom_turn_deg - 60) <= 3.0
    lines = [json.loads(l) for l in open(sim.run_dir / "executor.jsonl")]
    assert any(l.get("check") == "turn_stall" for l in lines)


def test_walk_holds_turn_target(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    sim.turn(90)
    tgt = sim._heading_target
    r = sim.walk(4.0)
    assert r.ending == "done"
    assert abs(sim.odometry().yaw_deg - tgt) < 2.0


def test_rig_mode_one_step(make_sim, tmp_path):
    import dataclasses
    from mapnav_eval.sim import BackendSim
    from mapnav_eval.sim.kinematic import KinematicBackend
    from eval_support import rig_of, small_config
    cfg = small_config()                                   # the default rig's cameras at a small resolution
    be = KinematicBackend()
    sim = BackendSim(be, cfg, runs_root=tmp_path / "runs")
    sim.reset(Pose2D(0, 0, 30.0), seed=1)
    t0 = sim.sim_time()
    v = sim.capture_views()
    assert v.mode == "rig" and v.rescues == 0 and v.turns == []
    assert [f.bearing_deg for f in v.frames] == [0.0, 90.0, 180.0, 270.0]
    assert sim.sim_time() == t0 and len({f.t for f in v.frames}) == 1          # one step, no turning
    assert math.degrees(be.yaw) == pytest.approx(30.0)
    # same intrinsics on all; each camera sits on the ring the front mount sweeps about the trunk (turn in place)
    assert len({f.intrinsics for f in v.frames}) == 1
    right = v.frames[1].extrinsics
    assert right.yaw_offset_deg == -90.0
    T = right.matrix()
    assert T[0, 3] == pytest.approx(0.0, abs=1e-9) and T[1, 3] == pytest.approx(-0.345) and T[2, 3] == pytest.approx(0.325)
    assert T[:3, 2] == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)            # optical axis to the right
    meta = json.loads((sim.run_dir / "frames" / f"{v.frames[1].index:05d}_{v.frames[1].camera_id}.json").read_text())
    assert meta["camera_height_m"] == 0.325 and meta["T_base_cam"][1][3] == pytest.approx(-0.345)   # SR-3
    # MapGPT SR-1: 12 cameras at 30 deg (a rig of 12 cameras on the same ring)
    ring = [{"id": f"m12_b{30 * k:03d}", "width": 64, "height": 36, "hfov_deg": 90.0, "height_m": 0.325,
             "mount": {"forward_m": round(0.345 * math.cos(math.radians(-30.0 * k)), 9),
                       "left_m": round(0.345 * math.sin(math.radians(-30.0 * k)), 9), "yaw_deg": -30.0 * k}}
            for k in range(12)]
    cfg12 = dataclasses.replace(cfg, rig=rig_of(ring))
    sim12 = BackendSim(KinematicBackend(), cfg12)
    sim12.reset(Pose2D(0, 0, 0), seed=1)
    v12 = sim12.capture_views()
    assert [f.bearing_deg for f in v12.frames] == [30.0 * k for k in range(12)]
    assert v12.frames[3].camera_id == "m12_b090"


def test_rescue_limit_ends_episode(make_sim):
    """User decision Q6: rescues do not end the episode, the 3rd one does (end_reason "rescue_limit")."""
    from mapnav_eval.sim import EpisodeEnded
    sim, be = make_sim(backend_kw={"fall_times": [2.0, 9.0, 16.0]})
    sim.reset(Pose2D(0, 0, 0), seed=1)
    r1 = sim.walk(20.0)
    assert r1.ending == "fell" and r1.rescued and sim.rescues == 1
    r2 = sim.walk(20.0)
    assert r2.ending == "fell" and sim.rescues == 2
    with pytest.raises(EpisodeEnded) as ei:
        sim.walk(20.0)
    assert ei.value.end_reason == "rescue_limit" and ei.value.info["rescues"] == 3
    with pytest.raises(EpisodeEnded):
        sim.turn(30)                                   # the episode is over until the next reset
    assert [r["op"] for r in sim.run_log()].count("rescue") == 3
    assert any(r.get("op") == "episode_end" and r["end_reason"] == "rescue_limit" for r in sim.run_log())
    assert len(sim._eval_truth()["trajectory"]) > 10   # the eval side still reads the truth
    assert sim._eval_truth()["end_reason"] == "rescue_limit"
    sim.reset(Pose2D(0, 0, 0), seed=2)                 # a new episode starts clean
    assert sim.rescues == 0 and sim.end_reason is None


def test_rig_is_default_and_logged(make_sim):
    sim, be = make_sim()
    sim.reset(Pose2D(0, 0, 0), seed=1)
    v = sim.capture_views()
    assert v.mode == "rig" and len(v.frames) == 4
    run = json.loads((sim.run_dir / "run.json").read_text())
    assert [c["id"] for c in run["sim_config"]["rig"]["cameras"]] == ["front_b000", "front_b090", "front_b180",
                                                                     "front_b270"]          # the rig is in the run log
    assert run["hardware"]["rig_bearings_deg"] == {"front_b000": 0.0, "front_b090": 90.0, "front_b180": 180.0,
                                                   "front_b270": 270.0}
    assert run["hardware"]["rig_sha256"] == sim.cfg.rig.sha256
    rec = [r for r in sim.run_log() if r["op"] == "capture_views"][-1]
    assert rec["mode"] == "rig" and rec["bearings"] == [0.0, 90.0, 180.0, 270.0]


def test_capture_views_without_depth_and_no_frame_saving(tmp_path):
    from eval_support import small_config
    from mapnav_eval.sim import BackendSim
    from mapnav_eval.sim.kinematic import KinematicBackend
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path / "runs", save_frames=False)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="nf")
    v = sim.capture_views(with_depth=False)
    assert all(f.depth is None and f.rgb is not None for f in v.frames)
    assert all(f.depth is not None for f in sim.capture_views().frames)          # the default keeps depth
    assert not list((tmp_path / "runs" / "nf" / "frames").glob("*.png"))
    assert json.loads((tmp_path / "runs" / "nf" / "run.json").read_text())["frames_saved"] == {"rgb": False,
                                                                                               "depth": False}
