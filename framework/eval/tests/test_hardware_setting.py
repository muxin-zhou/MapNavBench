"""The owner's decisions as defaults (Q11-Q14, the stop's corridor O72), the camera rig of a run (rigs are data, owner
request 2026-10-22: any declared rig in any run, the default rig being today's four cameras) and the camera whose depth
the walk's stop reads (owner decision O69: the rig's level forward camera), recorded in every run.json with the run
config. CPU only."""
import dataclasses
import json
import sys

import pytest

from eval_support import AREA_FRAME, AREA_RULE, CAPS, rig_of, small_rig
from mapnav_eval import paths
from mapnav_eval.run_config import WITHHELD, RunConfig
from mapnav_eval.sim import BackendSim, Pose2D, SimConfig, SimRefused, backend_sim, launch_server
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld
from mapnav_eval.sim.params import USER_DECISIONS, ExecutorParams, RobotConfig, params_hash, stop_camera_problems
from mapnav_eval.sim.rig import default_rig, load, shipped


def test_user_decision_defaults():
    p = ExecutorParams()
    assert (p.safety_z_min_m, p.safety_z_max_m, p.safety_corridor_width_m,
            p.safety_stop_depth_m) == (0.24, 0.43, 0.3, 0.6)
    assert (USER_DECISIONS["O72_safety_z_min_m"], USER_DECISIONS["O72_safety_z_max_m"],
            USER_DECISIONS["O72_safety_corridor_width_m"], USER_DECISIONS["safety_stop_depth_m"]) == (
        p.safety_z_min_m, p.safety_z_max_m, p.safety_corridor_width_m, p.safety_stop_depth_m)
    assert p.turn_tol_deg == 3.0 and p.turn_recheck is False and p.max_rescues == 3
    for cam in default_rig().cameras:                                    # Q12 on every camera of the default rig
        assert (cam.width, cam.height, cam.hfov_deg, cam.pitch_deg) == (1280, 720, 90.0, 0.0)
        assert cam.rgb and cam.depth and cam.height_m == 0.325
    assert SimConfig().rig.sha256 == default_rig().sha256
    assert RobotConfig().go2_usd == paths.GO2_USD                                         # MAPNAV_GO2_USD, else None
    assert "camera_rig" in USER_DECISIONS and "one_hardware_setting" not in USER_DECISIONS


def test_the_walks_stop_rule():
    """Owner decision O65: the depth camera at the front mount (O69: the rig's level forward camera) reads something
    under 0.6 m inside a corridor 0.3 m wide and 0.24-0.43 m above the ground (O72), on 2 checks in a row at 10 Hz."""
    p = ExecutorParams()
    assert p.safety_enabled is True
    assert (p.safety_stop_depth_m, p.safety_consecutive, p.safety_rate_hz) == (0.6, 2, 10.0)
    assert (p.safety_corridor_width_m, p.safety_z_min_m, p.safety_z_max_m) == (0.3, 0.24, 0.43)
    front = default_rig().stop_camera
    assert front == default_rig().cameras[0] and front.depth and (front.width, front.height) == (1280, 720)
    assert (front.forward_m, front.left_m, front.mount_up_m, front.height_m) == (0.345, 0.0, 0.0, 0.325)
    assert (front.yaw_offset_deg, front.pitch_deg, front.roll_deg) == (0.0, 0.0, 0.0)


class Renders(KinematicBackend):
    """The kinematic backend, keeping every render call."""

    def __init__(self, world=None):
        super().__init__(world)
        self.renders = []

    def render(self, camera_id, rgb=True, depth=True):
        self.renders.append((camera_id, rgb, depth))
        return super().render(camera_id, rgb=rgb, depth=depth)


def _stop_rig():
    """A rig that hides its level forward camera among others, each of a size of its own: a rear one first, then one
    pitched down, one rolled, one at bearing 30, one forward without depth, the forward one with depth, and a second."""
    def cam(name, width, height, depth=True, **mount):
        return {"id": name, "width": width, "height": height, "hfov_deg": 90.0, "height_m": 0.325, "depth": depth,
                "mount": {"forward_m": 0.345, **mount}}
    return rig_of([cam("rear", 48, 27, yaw_deg=180.0), cam("down", 56, 32, pitch_deg=20.0),
                   cam("tilted", 56, 32, roll_deg=5.0), cam("aside", 40, 30, yaw_deg=-30.0),
                   cam("flat", 44, 25, depth=False), cam("ahead", 80, 45), cam("ahead_two", 96, 54, left_m=0.2)])


def test_the_walks_stop_reads_the_rigs_level_forward_camera_at_its_own_resolution(monkeypatch):
    """Owner decision O69: every check of a walk renders that one camera, depth only, through the same render call, and
    the corridor rule gets its depth whole, with no stride or downsampling."""
    rig = _stop_rig()
    assert rig.stop_camera.camera_id == "ahead"
    seen = []
    corridor = backend_sim.corridor_min_depth

    def read(depth, intr, extr, *args, **kwargs):
        seen.append((depth.shape, intr.width, intr.height, extr.yaw_offset_deg, extr.pitch_deg))
        return corridor(depth, intr, extr, *args, **kwargs)
    monkeypatch.setattr(backend_sim, "corridor_min_depth", read)
    backend = Renders(KinematicWorld())
    sim = BackendSim(backend, SimConfig(rig=rig))
    sim.reset(Pose2D(0, 0, 0), seed=1)
    backend.renders.clear()
    assert sim.walk(1.0).ending == "done" and len(seen) >= 10
    assert set(backend.renders) == {("ahead", False, True)} and len(backend.renders) == len(seen)
    assert set(seen) == {((45, 80), 80, 45, 0.0, 0.0)}


def test_a_wall_ahead_stops_a_walk_and_a_wall_behind_does_not():
    """With the rig's rear camera listed first: what that camera sees does not stop the walk, and what the forward one
    sees does."""
    def walk(wall, metres):
        sim = BackendSim(KinematicBackend(KinematicWorld([wall])), SimConfig(rig=_stop_rig()))
        sim.reset(Pose2D(0, 0, 0), seed=1)
        return sim.walk(metres).ending
    assert walk(Box(2.0, 2.4, -3.0, 3.0, 0.0, 1.0), 3.0) == "blocked"
    assert walk(Box(-1.0, -0.6, -3.0, 3.0, 0.0, 1.0), 0.5) == "done"


def _walk_past(thing, metres=3.0):
    """A walk along x past a box that never blocks the body, on depth alone: the simulator and its report."""
    backend = KinematicBackend(KinematicWorld([thing], step_height_m=10.0))
    sim = BackendSim(backend, SimConfig(rig=small_rig()))
    sim.reset(Pose2D(0, 0, 0), seed=1)
    return backend, sim.walk(metres)


@pytest.mark.parametrize("thing", [Box(1.5, 4.0, 0.38, 2.0, 0.0, 0.23), Box(1.5, 4.0, -2.0, -0.38, 0.0, 0.23),
                                   Box(1.5, 4.0, -2.0, 2.0, 0.0, 0.23), Box(1.5, 4.0, 0.2, 2.0, 0.0, 2.0),
                                   Box(1.5, 4.0, -2.0, -0.2, 0.0, 2.0), Box(1.5, 4.0, -2.0, 2.0, 0.44, 2.0)],
                         ids=["kerb_on_the_left_as_in_area_C", "kerb_on_the_right", "lower_than_the_box_in_the_path",
                              "wall_0.2_m_to_the_left", "wall_0.2_m_to_the_right", "higher_than_the_box_in_the_path"])
def test_what_is_outside_the_points_volume_does_not_stop_a_walk(thing):
    """Owner decision O72: area C's kerb, a raised surface reaching 0.20-0.23 m at 0.38-0.40 m to the side, stopped a
    walk in the corridor before it (0.8 m wide, from 0.20 m up), which the Go2's size gave; so did each of these."""
    assert _walk_past(thing)[1].ending == "done"


@pytest.mark.parametrize("thing", [Box(2.0, 2.2, -0.05, 0.05, 0.24, 0.43), Box(2.0, 2.2, -2.0, 2.0, 0.25, 0.27),
                                   Box(2.0, 2.2, -2.0, 2.0, 0.40, 0.42), Box(2.0, 2.2, 0.13, 2.0, 0.0, 2.0),
                                   Box(2.0, 2.2, -2.0, -0.13, 0.0, 2.0)],
                         ids=["the_points_own_size", "just_over_its_floor", "just_under_its_top",
                              "just_inside_the_left_edge", "just_inside_the_right_edge"])
def test_a_thing_in_the_points_volume_stops_a_walk_before_it(thing):
    """Owner decision O72, at the edges of the corridor. It sits inside the corridor before O72, so the values before it
    pass too: what this test holds down is a corridor narrower or lower than the point's volume."""
    backend, report = _walk_past(thing)
    assert report.ending == "blocked"
    assert 0.0 < thing.xmin - (backend.x + 0.345) < 0.6


@pytest.mark.parametrize("camera", [{"mount": {"forward_m": -0.3, "yaw_deg": 180.0}},
                                    {"mount": {"forward_m": 0.345, "pitch_deg": 10.0}},
                                    {"mount": {"forward_m": 0.345, "roll_deg": 5.0}},
                                    {"mount": {"forward_m": 0.345, "yaw_deg": -90.0}},
                                    {"mount": {"forward_m": 0.345}, "depth": False}],
                         ids=["only_a_rear_camera", "pitched", "rolled", "at_bearing_90", "forward_with_no_depth"])
def test_a_rig_with_no_level_forward_camera_with_depth_is_refused_while_the_stop_is_on(camera):
    """Owner decision O69: in every run, a diagnostic one too; with the stop off (the isolation body, a diagnostic)
    there is nothing to read."""
    rig = rig_of([{"id": "only", "width": 32, "height": 18, "hfov_deg": 90.0, "height_m": 0.325, **camera}])
    assert rig.stop_camera is None
    config = SimConfig(rig=rig)
    assert "has no level forward camera with depth" in stop_camera_problems(config)[0]
    with pytest.raises(ValueError, match="has no level forward camera with depth"):
        BackendSim(KinematicBackend(), config)
    off = dataclasses.replace(config, executor=dataclasses.replace(config.executor, safety_enabled=False))
    assert stop_camera_problems(off) == []
    sim = BackendSim(KinematicBackend(), off, runs_root=None)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    assert sim.walk(0.5).ending == "done"


def test_the_server_refuses_such_a_rig_before_any_backend(tmp_path):
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({"rig": {"schema": "mapnav.rig/1", "name": "rear", "cameras": [
        {"id": "rear", "width": 32, "height": 18, "hfov_deg": 90.0, "height_m": 0.325,
         "mount": {"forward_m": -0.3, "yaw_deg": 180.0}}]}}))
    log = tmp_path / "server.log"
    with pytest.raises(SimRefused):
        launch_server(["--backend", "kinematic", "--runs-root", str(tmp_path / "runs"), "--no-save-frames", "--config",
                       str(config)], python=sys.executable, log_path=str(log), ready_timeout_s=120)
    assert "refused: the rig 'rear' has no level forward camera with depth" in log.read_text()


def test_every_rig_in_the_tree_has_the_camera_the_stop_reads():
    """Each rig a run can name (the shipped ones); a test's small rig is the default's cameras at a small size."""
    assert {name: load(name).stop_camera.camera_id for name in shipped()} == {
        "centre": "front_b000", "default": "front_b000", "default_lidar": "front_b000", "front_pair": "left_eye", "ring6_down": "ring_b000"}
    assert small_rig().stop_camera.camera_id == "front_b000"
    for name in shipped():
        assert stop_camera_problems(SimConfig(rig=load(name))) == []


def test_the_run_rules_hash_the_rig_alone_so_new_runs_never_pair_with_old():
    """Owner decisions O61, O69: pairing compares these hashes, which held the executor's own camera until this rule."""
    rig, config = default_rig(), SimConfig()
    rules = BackendSim(KinematicBackend(), config)._run_rules()
    assert rules["camera_sha256"] == params_hash(rig.sha256)
    assert rules["sim_config_sha256"] == params_hash(config.executor, config.odom_noise, rig.sha256)
    assert "safety_camera" not in config.as_dict() and config.cameras == list(rig.cameras)      # no camera of its own


def test_run_json_records_decisions_and_rig(tmp_path):
    sim = BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path,
                     run_config=RunConfig(**{**CAPS, "max_walk_m": 300.0}, area_rule_sha256=AREA_RULE, method="hm4",
                                          split="test"),
                     area_frame=AREA_FRAME)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="r")
    run = json.loads((tmp_path / "r" / "run.json").read_text())
    assert run["user_decisions"] == USER_DECISIONS and run["user_decisions"]["O72_safety_z_min_m"] == 0.24
    assert run["hardware"]["stop_camera"] == "front_b000" and run["hardware"]["rig"] == "default"
    assert run["hardware"]["rig_bearings_deg"] == {"front_b000": 0.0, "front_b090": 90.0, "front_b180": 180.0,
                                                   "front_b270": 270.0}
    assert run["hardware"]["rig_sha256"] == run["run_config"]["rig"]["rig_sha256"] == default_rig().sha256
    assert run["run_config"]["episode_isolation"] == "process" and run["run_config"]["split"] == WITHHELD   # T20
    assert (run["run_config"]["max_walk_m"], run["run_config"]["max_sim_time_s"]) == (WITHHELD, WITHHELD)   # never told
    assert run["sim_config"]["executor"]["safety_z_max_m"] == 0.43
    assert "campaign" not in run


def test_any_declared_rig_in_a_comparison_run():
    for name in ("default", "front_pair", "ring6_down"):                  # any rig, a comparison run included
        rig = load(name)
        rc = RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", rig=rig.as_dict())
        assert rc.rig_sha256 == rig.sha256 and rc.camera_rig().camera_ids == rig.camera_ids
    assert RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4").rig_sha256 == default_rig().sha256
    for old in (dict(views_mode="turn"), dict(camera_preset="default"), dict(rig_bearings_deg=[0.0])):
        with pytest.raises(TypeError):                                    # the camera words before rigs were data
            RunConfig.from_dict({"method": "hm4", "purpose": "diagnostic", **old})
    with pytest.raises(ValueError, match="cameras must be a list"):
        RunConfig(method="hm4", purpose="diagnostic", rig={"schema": "mapnav.rig/1", "name": "x", "cameras": []})
    with pytest.raises(ValueError, match="is not the run config's"):      # the simulator builds the run config's rig
        BackendSim(KinematicBackend(), SimConfig(rig=small_rig()),
                   run_config=RunConfig(area_rule_sha256=AREA_RULE, method="hm4", purpose="diagnostic"))
