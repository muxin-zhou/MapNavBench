"""The stage smoke's fixture (``mapnav_eval.sim.smoke_stage``) and its checks (``mapnav_eval.remote.probe``: the
stage smoke), and the physics settings the Isaac backend sets before the stage opens (round 2, package I; no Isaac:
pxr from usd-core, the Isaac modules' stand-ins). The whole command on the CPU world is the root suite's
``tests/test_stage_smoke.py``."""
import json

import pytest

from mapnav_eval.remote import probe
from mapnav_eval.sim import backends, doors as D, physics_scene, server, smoke_stage as S, world
from mapnav_eval.sim.capabilities import SimRefusal
from mapnav_eval.sim.carrier.boxworld import BoxWorld
from mapnav_eval.sim.isaac import backend as isaac_backend


@pytest.fixture
def fixture(tmp_path):
    return S.build(tmp_path / "fixture")


class _Follower:
    is_default, name = True, "executor"


# ----- the fixture ----------------------------------------------------------------------------------------------------
def test_the_stage_has_no_physics_scene_and_gets_the_framework_s_in_the_session_layer(fixture):
    from pxr import Usd
    st = Usd.Stage.Open(str(fixture.stage))
    assert physics_scene.find(st) is None
    before = fixture.stage.read_bytes()
    rec = physics_scene.ensure(st)
    assert (rec["source"], rec["path"]) == ("session", physics_scene.SESSION_PATH)
    st.GetRootLayer().Save()
    assert fixture.stage.read_bytes() == before


def test_the_stage_and_its_twin_hold_the_same_doors_and_solids(fixture):
    from pxr import Usd
    st = Usd.Stage.Open(str(fixture.stage))
    on_stage = {d.id: d for d in D.stage_doors(st)}
    twin = BoxWorld.from_spec(json.loads(fixture.box_world.read_text()))
    in_twin = {d.id: d for d in D.doors_of_box_world(twin)}
    assert sorted(on_stage) == sorted(in_twin) == [S.DOOR_ID, S.DOOR_2_ID]
    for did in on_stage:
        assert on_stage[did].footprint == in_twin[did].footprint
        assert (on_stage[did].level_m, on_stage[did].top_m) == (in_twin[did].level_m, in_twin[did].top_m)
    assert sorted(s.name for s in twin.solids) == sorted(s.path for s in S.SOLIDS if not s.stage_only)
    plain = BoxWorld.from_spec(S.box_world_spec(doors_declared=False))       # the control's broken twin
    assert D.doors_of_box_world(plain) == () and [s.name for s in plain.solids] == [s.name for s in twin.solids]


def test_every_solid_collides_and_the_obstacle_and_the_round_collider_are_counted(fixture):
    from pxr import Usd, UsdPhysics
    from mapnav_eval.stage_truth.census import stage_census
    st = Usd.Stage.Open(str(fixture.stage))
    for s in S.SOLIDS:
        prim = st.GetPrimAtPath(s.path)
        assert prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    census = stage_census(st)
    assert census["furniture"]["elements"] == 1 and census["furniture"]["without_collider"] == 0
    assert census["mep"]["elements"] == 2 and census["mep"]["without_collider"] == 0
    listed = isaac_backend.round_colliders(st, robot_root="/World/Go2Root")
    assert listed["stage"]["Cylinder"] == {"count": 1, "paths": [S.CYLINDER], "listed_all": True}
    assert listed["robot"]["Cylinder"]["count"] == 0 and listed["stage"]["Cone"]["count"] == 0
    gap = S.SOLID[S.THIN_MESH].box[0] - (S.CYLINDER_XY[0] + S.CYLINDER_R)
    assert gap == pytest.approx(0.020) and 0.010 <= gap <= 0.040       # the corpus agent's 10 to 40 mm


def test_round_colliders_list_the_robot_s_apart_and_skip_a_disabled_one(tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateInMemory()
    for path in ("/World/Go2Root/leg", "/World/pipe", "/World/off"):
        c = UsdGeom.Cylinder.Define(st, path)
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.CollisionAPI(st.GetPrimAtPath("/World/off")).CreateCollisionEnabledAttr(False)
    UsdGeom.Cylinder.Define(st, "/World/no_collider")
    cone = UsdGeom.Cone.Define(st, "/World/cone")
    UsdPhysics.CollisionAPI.Apply(cone.GetPrim())
    got = isaac_backend.round_colliders(st, robot_root="/World/Go2Root")
    assert got["robot"]["Cylinder"]["paths"] == ["/World/Go2Root/leg"]
    assert got["stage"]["Cylinder"]["paths"] == ["/World/pipe"] and got["stage"]["Cone"]["count"] == 1
    assert isaac_backend.round_colliders(st, examples=0)["stage"]["Cylinder"] == {"count": 2, "paths": [], "listed_all": False}


def test_the_rung_is_admitted_on_isaac51_its_manifest_is_the_stage_s_and_the_cpu_world_refuses_it(fixture):
    from mapnav_eval import paths
    from mapnav_eval.provenance import stage_identity
    from mapnav_eval.scenes.bim import run_refusal
    rung = server.check_capabilities(backends.get("isaac51"), "capsule", _Follower(), str(fixture.world_rung))
    assert rung.stage.stage_sha256 == fixture.stage_sha256 == stage_identity(fixture.stage)["stage_sha256"]
    assert world.stage_manifest_problem(rung, str(fixture.manifest)) is None
    assert run_refusal(str(fixture.manifest), paths.REPO) is None          # not a BIM stage: no collider refusal
    with pytest.raises(SimRefusal, match="world_stages"):
        server.check_capabilities(backends.get("kinematic"), "capsule", _Follower(), str(fixture.world_rung))


def test_the_fixture_is_built_the_same_twice_and_its_ids_say_fixture(tmp_path):
    a, b = S.build(tmp_path / "a"), S.build(tmp_path / "b")
    assert a.stage.read_bytes() == b.stage.read_bytes() and a.stage_sha256 == b.stage_sha256
    assert a.episode["episode_id"] == S.EPISODE_ID and "fixture" in S.EPISODE_ID and "fixture" in S.AREA
    assert json.loads(a.manifest.read_text())["mapnav_scene"]["family"] == "fixture"


def test_no_scene_source_lists_the_fixture():
    from mapnav_eval import scenes
    names = set(scenes.sources())
    assert names and S.FAMILY not in names and S.SCENE.split(":")[0] not in names


# ----- the checks -----------------------------------------------------------------------------------------------------
def _row(name, status):
    return probe.smoke_row(name, status)


def test_the_verdict_passes_only_when_no_check_failed_or_did_not_run():
    rows = [_row(c, probe.PASSED) for c in probe.CHECKS]
    assert probe.smoke_verdict(rows)["ok"]
    skipped = rows[:-1] + [_row(probe.CHECKS[-1], probe.NOT_RUN)]
    v = probe.smoke_verdict(skipped)
    assert not v["ok"] and v["not_run"] == [probe.CHECKS[-1]] and probe.CHECKS[-1] not in v["passed"]
    assert probe.smoke_row("x", probe.NOT_RUN)["ok"] is None                  # never True
    assert not probe.smoke_verdict(rows[:-1])["ok"] and probe.smoke_verdict(rows[:-1])["missing"] == [probe.CHECKS[-1]]
    failed = rows[:-1] + [_row(probe.CHECKS[-1], probe.FAILED)]
    assert not probe.smoke_verdict(failed)["ok"]
    na = rows[:-1] + [_row(probe.CHECKS[-1], probe.NOT_APPLICABLE)]
    assert probe.smoke_verdict(na)["ok"] and probe.CHECKS[-1] not in probe.smoke_verdict(na)["passed"]


def test_a_lost_script_leaves_its_later_checks_not_run_with_the_reason(fixture):
    """A script whose server stopped answering (the budget ended it) before the door: the checks of what it measured
    are judged, the rest say they could not run and why; the hang guard fails by name."""
    played = {"state": {"info": {"backend": {}, "loaded_identity": {"stage_sha256": fixture.stage_sha256,
                                                                     "used_layers_outside_closure": []}}},
              "lost": "the server had not answered every call after the budget of 1 s and was ended",
              "timer_fired": True, "wall_s": 1.0, "budget_s": 1.0, "doors_declared": True, "fixture": "doors"}
    rows = {r["name"]: r for r in probe.stage_smoke_checks(played, fixture, backend="isaac", stage_sha256_before="a",
                                                            stage_sha256_after="a", exit_status=-9, crashes=[])}
    assert list(rows) == list(probe.CHECKS)
    assert rows["stage_identity"]["status"] == probe.PASSED
    for name in ("capsule_stands", "camera_views", "walk_stops_at_closed_door", "open_door_opens_the_doorway",
                 "step_rule_low_climbed_high_refused", "truth_dump_door_event_and_trajectory"):
        assert rows[name]["status"] == probe.NOT_RUN and "budget of 1 s" in rows[name]["why"], name
        assert rows[name]["ok"] is None
    assert rows["no_hang_beside_cylinder_guard_not_a_reproduction"]["status"] == probe.FAILED
    assert rows["server_exit_clean"]["status"] == probe.FAILED
    assert rows["physics_scene_in_session_layer"]["status"] == probe.FAILED   # no record of a session-layer scene
    assert not probe.smoke_verdict(list(rows.values()))["ok"]


def test_on_the_cpu_world_exactly_the_stage_s_checks_are_not_applicable(fixture):
    played = {"state": {}, "lost": "RuntimeError: x", "timer_fired": False, "wall_s": 0.1, "budget_s": 9.0,
              "doors_declared": True, "fixture": "doors"}
    rows = probe.stage_smoke_checks(played, fixture, backend="kinematic", stage_sha256_before="a",
                                    stage_sha256_after="a", exit_status=0, crashes=[])
    na = [r["name"] for r in rows if r["status"] == probe.NOT_APPLICABLE]
    assert na == [c for c in probe.CHECKS if c in probe.NOT_ON_BACKEND["kinematic"]]
    assert set(na) == {"stage_identity", "physics_scene_in_session_layer", "physics_settings_read_back",
                       "round_colliders_listed", "no_hang_beside_cylinder_guard_not_a_reproduction"}
    assert probe.NOT_ON_BACKEND["isaac"] == {}


# ----- the physics settings, before the stage opens -------------------------------------------------------------------
class _Settings:
    def __init__(self, reads=None):
        self.values, self.calls, self.reads = {}, [], reads or {}

    def set_bool(self, key, value):
        self.calls.append(("set_bool", key, value))
        self.values[key] = value

    def set(self, key, value):
        self.calls.append(("set", key, value))
        self.values[key] = value

    def get(self, key):
        return self.reads.get(key, self.values.get(key))


def test_the_cylinder_setting_is_set_as_a_bool_and_read_back():
    s = _Settings()
    assert isaac_backend.PHYSICS_SETTINGS == {"/physics/collisionApproximateCylinders": True}
    assert isaac_backend.apply_physics_settings(s) == {"/physics/collisionApproximateCylinders": True}
    assert s.calls == [("set_bool", "/physics/collisionApproximateCylinders", True)]


@pytest.mark.parametrize("read", [False, None, 1, "true"])
def test_a_read_back_that_is_not_the_bool_set_refuses_the_server(read):
    s = _Settings(reads={"/physics/collisionApproximateCylinders": read})
    with pytest.raises(isaac_backend.PhysicsSettingsRefused, match="read back"):
        isaac_backend.apply_physics_settings(s)


def test_the_capsule_on_isaac_sets_it_before_the_stage_opens_and_records_it(isaac_modules):
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
    from mapnav_eval.sim.params import CameraConfig
    stand = isaac_modules
    be = IsaacCarrierBackend(carrier=load_config(DEFAULT_CONFIG)["params"], area_manifest=str(stand.manifest),
                             cameras=(CameraConfig(),))
    order = [e for e in stand.events if e.split()[0] in ("start_app", "physics_setting", "open_stage")]
    assert order == ["start_app", "physics_setting /physics/collisionApproximateCylinders", "open_stage"]
    described = be.describe()
    assert described["physics_settings"] == {"/physics/collisionApproximateCylinders": True}
    assert set(described["round_colliders"]) == {"stage", "robot", "cooked"}


def test_a_server_whose_setting_does_not_hold_never_opens_the_stage(isaac_modules, monkeypatch):
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
    stand = isaac_modules
    import sys
    sys.modules["carb"].settings.get_settings.return_value.get.side_effect = lambda key: False
    with pytest.raises(isaac_backend.PhysicsSettingsRefused, match="collisionApproximateCylinders"):
        IsaacCarrierBackend(carrier=load_config(DEFAULT_CONFIG)["params"], area_manifest=str(stand.manifest))
    assert "open_stage" not in stand.events


def test_the_cooked_vertex_count_says_why_when_the_api_is_missing(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "omni.physx", None)
    got = isaac_backend.cooked_vertex_counts(["/World/Mep/pipe_segment"])
    assert "no cooking interface" in got["why"]


def _judge(fixture, state, backend="isaac", before="a", after="a"):
    played = {"state": state, "lost": None, "timer_fired": False, "wall_s": 1.0, "budget_s": 9.0,
              "doors_declared": True, "fixture": "doors"}
    return {r["name"]: r for r in probe.stage_smoke_checks(played, fixture, backend=backend, stage_sha256_before=before,
                                                            stage_sha256_after=after, exit_status=0, crashes=[])}


def _info(fixture, **backend):
    from mapnav_eval.sim.isaac.backend import PHYSICS_SETTINGS
    good = {"physics_scene": {"source": "session", "path": physics_scene.SESSION_PATH},
            "physics_settings": dict(PHYSICS_SETTINGS),
            "round_colliders": {"stage": {"Cylinder": {"count": 1, "paths": [S.CYLINDER]}}, "robot": {}, "cooked": {}},
            "locomotion": {"params": {"radius_m": 0.15, "clearance_m": 0.01}}}
    return {"loaded_identity": {"stage_sha256": fixture.stage_sha256, "used_layers_outside_closure": []},
            "backend": {**good, **backend}}


def test_each_stage_check_passes_its_control_and_fails_what_is_wrong(fixture):
    """Control first: the record a right run gives passes each check; each wrong value fails it, by name."""
    ok = _judge(fixture, {"info": _info(fixture)})
    for name in ("stage_identity", "physics_scene_in_session_layer", "physics_settings_read_back",
                 "round_colliders_listed"):
        assert ok[name]["status"] == probe.PASSED, ok[name]
    wrong_stage = dict(_info(fixture), loaded_identity={"stage_sha256": "b" * 64, "used_layers_outside_closure": []})
    assert _judge(fixture, {"info": wrong_stage})["stage_identity"]["status"] == probe.FAILED
    outside = dict(_info(fixture), loaded_identity={"stage_sha256": fixture.stage_sha256,
                                                     "used_layers_outside_closure": ["/elsewhere.usda"]})
    assert _judge(fixture, {"info": outside})["stage_identity"]["status"] == probe.FAILED
    own_scene = _info(fixture, physics_scene={"source": "stage", "path": "/World/physicsScene"})
    assert _judge(fixture, {"info": own_scene})["physics_scene_in_session_layer"]["status"] == probe.FAILED
    changed = _judge(fixture, {"info": _info(fixture)}, after="b")
    assert changed["physics_scene_in_session_layer"]["status"] == probe.FAILED
    off = _info(fixture, physics_settings={"/physics/collisionApproximateCylinders": False})
    assert _judge(fixture, {"info": off})["physics_settings_read_back"]["status"] == probe.FAILED
    none = _info(fixture, round_colliders={"stage": {"Cylinder": {"count": 0, "paths": []}}})
    assert _judge(fixture, {"info": none})["round_colliders_listed"]["status"] == probe.FAILED


def test_the_door_stop_and_the_step_rule_fail_off_their_marks(fixture):
    info = _info(fixture)
    expected_x = S.SOLID[S.DOOR_ID].box[0] - 0.15 - 0.01

    def door(x, ending="blocked"):
        return _judge(fixture, {"info": info, "walk_door": {"ending": ending}, "pose_door": {"x": x}})[
            "walk_stops_at_closed_door"]["status"]
    assert door(expected_x) == probe.PASSED and door(expected_x - probe.DOOR_STOP_TOL_M + 0.001) == probe.PASSED
    assert door(expected_x - probe.DOOR_STOP_TOL_M - 0.001) == probe.FAILED and door(expected_x, "done") == probe.FAILED

    def steps(low, high, ending="blocked", x=7.2):
        st = {"info": info, "pose_low": {"z": low + 0.325, "base_h": 0.325}, "walk_high": {"ending": ending},
              "pose_high": {"z": high + 0.325, "base_h": 0.325, "x": x}}
        return _judge(fixture, st)["step_rule_low_climbed_high_refused"]["status"]
    assert steps(S.LOW_STEP_M, S.LOW_STEP_M) == probe.PASSED
    assert steps(0.0, 0.0) == probe.FAILED                                    # the low one not climbed
    assert steps(S.LOW_STEP_M, S.HIGH_STEP_M, x=7.6) == probe.FAILED          # the high one climbed
    assert steps(S.LOW_STEP_M, S.LOW_STEP_M, ending="done") == probe.FAILED


def test_the_verdict_fails_a_check_listed_twice():
    rows = [_row(c, probe.PASSED) for c in probe.CHECKS]
    assert not probe.smoke_verdict(rows + [_row(probe.CHECKS[0], probe.PASSED)])["ok"]


def _stand_state(fixture, *, dx=0.0, dyaw=0.0, floor=0.0, wobble=0.0, ending="done"):
    start = fixture.episode["start"]
    base_h = 0.325

    def pose(k=0):
        z = floor + base_h + (wobble if k == 2 else 0.0)
        return {"x": start["x"] + dx + 0.2 * k, "y": start["y"], "yaw_deg": start["yaw_deg"] + dyaw, "z": z,
                "base_h": base_h}
    return {"info": _info(fixture), "pose_start": pose(),
            "steady": [{"walk": {"ending": ending}, "pose": pose(k + 1)} for k in range(probe.STEADY_STEPS)]}


def test_the_capsule_stands_check_fails_each_wrong_value(fixture):
    def status(**kw):
        return _judge(fixture, _stand_state(fixture, **kw))["capsule_stands"]["status"]
    assert status() == probe.PASSED                                          # the control
    assert status(dx=probe.POSE_TOL_M + 0.005) == probe.FAILED              # not at the start
    assert status(dyaw=probe.YAW_TOL_DEG + 0.5) == probe.FAILED             # not facing the start's way
    assert status(floor=-0.05) == probe.FAILED                              # sunk through the floor
    assert status(floor=0.05) == probe.FAILED                               # floating
    assert status(wobble=probe.HEIGHT_TOL_M + 0.002) == probe.FAILED        # its height not steady over the steps
    assert status(ending="blocked") == probe.FAILED                         # a flat walk that did not end done


class _Frame:
    def __init__(self, camera_id, bearing, rgb, depth):
        self.camera_id, self.bearing_deg, self.rgb, self.depth = camera_id, bearing, rgb, depth


class _Views:
    def __init__(self, frames):
        self.frames = frames


def _rig(*, depths=None, rgbs=None, n=3):
    import numpy as np
    rng = np.random.default_rng(3)
    rgbs = rgbs or [rng.integers(0, 255, (8, 8, 3), dtype=np.uint8) for _ in range(n)]
    depths = depths or [np.full((8, 8), 1.0 + k, dtype=np.float32) for k in range(n)]
    return _Views([_Frame(f"cam{k}", 90.0 * k, rgbs[k], depths[k]) for k in range(len(rgbs))])


def test_the_camera_check_fails_a_blank_a_repeated_a_too_deep_or_a_same_direction_view(fixture):
    import numpy as np

    def status(views):
        st = {"info": _info(fixture), "views_start": probe._views_stats(views)}
        return _judge(fixture, st)["camera_views"]["status"]
    assert status(_rig()) == probe.PASSED                                    # the control
    flat = _rig(rgbs=[np.zeros((8, 8, 3), np.uint8)] + [np.full((8, 8, 3), k, np.uint8) for k in (1, 2)])
    assert status(flat) == probe.FAILED                                      # one blank image
    same = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
    assert status(_rig(rgbs=[same, same, same + 1])) == probe.FAILED          # two cameras with one image
    deep = [np.full((8, 8), 1.0, np.float32), np.full((8, 8), 2.0, np.float32),
            np.full((8, 8), S.room_diagonal_m() + 1.0, np.float32)]
    assert status(_rig(depths=deep)) == probe.FAILED                         # depth beyond the rooms
    # one direction rendered by every camera: distinct RGB (render noise), the same depth -> not distinct
    one = [np.full((8, 8), 2.0, np.float32)] * 3
    assert status(_rig(depths=one)) == probe.FAILED
    assert status(_Views([])) == probe.FAILED                                # no frames


def _door_state(fixture, *, gain=2.0, same_rgb=False, ending="done", x=None):
    x0, x1, y0, y1 = S.ROOM_2
    return {"info": _info(fixture), "door_report": {"opened": True, "reason": None},
            "doorway": {"depth_closed_m": 1.0, "depth_open_m": 1.0 + gain, "rgb_closed": ["a"],
                        "rgb_open": ["a"] if same_rgb else ["b"]},
            "walk_room2": {"ending": ending},
            "pose_room2": {"x": (x0 + x1) / 2 if x is None else x, "y": (y0 + y1) / 2}}


def test_the_door_check_fails_each_of_its_conditions(fixture):
    def status(**kw):
        return _judge(fixture, _door_state(fixture, **kw))["open_door_opens_the_doorway"]["status"]
    assert status() == probe.PASSED                                          # the control
    assert status(gain=probe.DOORWAY_DEPTH_GAIN_M - 0.1) == probe.FAILED     # the doorway no deeper: the leaf stayed
    assert status(same_rgb=True) == probe.FAILED                             # the view did not change
    assert status(ending="blocked") == probe.FAILED                          # the walk did not pass the doorway
    assert status(x=S.ROOM_2[0] - 0.5) == probe.FAILED                       # it ended outside room 2


def _truth_state(fixture, tmp_path, *, rows=3, opened=(S.DOOR_ID,), episode_id=S.EPISODE_ID, write=True):
    trace = tmp_path / "trace"
    trace.mkdir(exist_ok=True)
    doc = {"episode": {"episode_id": episode_id},
           "doors": {"opened": [{"door": d} for d in opened], "doors_opened": len(opened)}}
    if write:
        (trace / "episode_truth.json").write_text(json.dumps(doc))
        (trace / "trajectory.jsonl").write_text("".join("{}\n" for _ in range(rows)))
    return {"info": _info(fixture), "truth": {"episode_truth.json": str(trace / "episode_truth.json"),
                                              "trajectory.jsonl": str(trace / "trajectory.jsonl")}}


def test_the_truth_check_fails_a_dump_without_the_door_event_or_the_trajectory(fixture, tmp_path):
    def row(**kw):
        return _judge(fixture, _truth_state(fixture, tmp_path, **kw))["truth_dump_door_event_and_trajectory"]
    assert row()["status"] == probe.PASSED                                   # the control
    assert row(opened=())["status"] == probe.FAILED                          # no door event
    assert row(opened=(S.DOOR_2_ID,))["status"] == probe.FAILED              # another door's
    assert row(rows=1)["status"] == probe.FAILED                             # no trajectory to speak of
    assert row(episode_id="area_C-L2-dev-0001")["status"] == probe.FAILED    # another episode's dump


def test_a_check_whose_judge_cannot_read_its_input_is_not_run_never_passed(fixture, tmp_path):
    """The judge's own failure (the truth dump's file is gone): not_run with the reason, never passed."""
    (tmp_path / "gone").mkdir()
    state = _truth_state(fixture, tmp_path / "gone", write=False)
    got = _judge(fixture, state)["truth_dump_door_event_and_trajectory"]
    assert got["status"] == probe.NOT_RUN and got["ok"] is None and "FileNotFoundError" in got["why"]


def test_a_server_ended_by_the_ready_timeout_fails_the_hang_guard_by_name(fixture, tmp_path):
    """Generated through launch's own wait: a server that never writes its ready file is ended by the ready timeout;
    every check that needs the server is not_run, with the launch's words, and the hang guard fails by name. A server
    that exits before it is ready (not a hang) leaves the guard not_run."""
    import subprocess
    import sys
    from mapnav_eval.sim import SimCrashed
    from mapnav_eval.sim.launch import _wait_ready
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with pytest.raises(SimCrashed) as hung:
            _wait_ready(proc, str(tmp_path / "never.ready"), 0.5, 5.0, None)
    finally:
        proc.kill()
        proc.wait()
    played = probe.load_failed(hung.value, budget_s=9.0, wall_s=0.6)
    assert played["load_error"]["hung"] is True
    rows = {r["name"]: r for r in probe.stage_smoke_checks(played, fixture, backend="isaac", stage_sha256_before="a",
                                                            stage_sha256_after="a", exit_status=None, crashes=[])}
    assert list(rows) == list(probe.CHECKS)
    guard = rows.pop("no_hang_beside_cylinder_guard_not_a_reproduction")
    assert guard["status"] == probe.FAILED and guard["measured"]["load_hung"] is True
    assert rows.pop("server_exit_clean")["status"] == probe.FAILED
    for name, row in rows.items():
        assert row["status"] == probe.NOT_RUN and probe.READY_TIMEOUT_WORDS in row["why"], name
    crashed = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    with pytest.raises(SimCrashed) as early:
        _wait_ready(crashed, str(tmp_path / "never.ready"), 30.0, 5.0, None)
    played = probe.load_failed(early.value, budget_s=9.0, wall_s=0.1)
    assert played["load_error"] == {"error": played["load_error"]["error"], "hung": False, "exit_status": 3,
                                    "log_path": None}
    rows = {r["name"]: r for r in probe.stage_smoke_checks(played, fixture, backend="isaac", stage_sha256_before="a",
                                                            stage_sha256_after="a", exit_status=3, crashes=[])}
    guard = rows["no_hang_beside_cylinder_guard_not_a_reproduction"]
    assert guard["status"] == probe.NOT_RUN and "exited with 3 before it was ready" in guard["why"]
    assert not probe.smoke_verdict(list(rows.values()))["ok"]
