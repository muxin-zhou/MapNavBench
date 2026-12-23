"""The point carrier's Isaac backend, its real constructor and the shared executor on it, over stand-ins for Isaac Sim's
modules (``isaac_support``; no Isaac, no GPU): it puts no robot in the simulator and runs no physics step during a trip.
What Isaac itself does with these calls is not checked here."""
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from isaac_support import PROBE, Collider, SceneQuery, Stand
from mapnav_eval.episode_end import SpawnFailed
from mapnav_eval.sim import BackendSim, Pose2D, SimConfig
from mapnav_eval.sim.carrier import isaac_backend
from mapnav_eval.sim.carrier.boxworld import BoxWorld, Hole, Solid
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.isaac_backend import PROBE_PATH, PROBE_XYZ, IsaacCarrierBackend, PhysxWorld, \
    paint_self_check, scene_query_self_check
from mapnav_eval.sim.carrier.isolation import IsaacIsolationBackend
from mapnav_eval.sim.carrier.isolation import load_config as load_isolation
from mapnav_eval.sim.isaac.backend import ROOT
from mapnav_eval.sim.params import CameraConfig
from mapnav_eval.testing import small_rig_document

WALL = Solid("/World/wall", (1.0, 0.0, 1.0), (0.05, 3.0, 1.0))


def _point(stand, cls=IsaacCarrierBackend, params=None, cameras=(CameraConfig(),)):
    return cls(carrier=params or load_config(DEFAULT_CONFIG)["params"], area_manifest=str(stand.manifest),
               cameras=cameras)


def _small_config():
    return SimConfig.from_dict({"rig": small_rig_document(), "executor": {"safety_enabled": False},
                                "odom_noise": {"enabled": False}})


# ------------------------------------------------------------------------------------------------- no robot
def test_the_point_backend_puts_no_robot_in_the_simulator(isaac_modules):
    stand = isaac_modules
    be = _point(stand)
    assert not stand.of("hash_policy", "resolve_asset", "define_prim", "reference", "articulation",
                        "articulation.initialize", "load_policy", "material")
    assert stand.articulations == [] and not hasattr(be, "go2") and not hasattr(be, "mass_kg")
    assert stand.identity["policy_sha256"] is None and stand.identity["policy_path"] is None
    identity = be.loaded_identity()
    assert identity["policy_sha256"] is None and identity["stage_sha256"] == "s" * 64
    assert identity["locomotion"] == "idealized_carrier"
    assert identity["carrier_params_sha256"] == be.carrier_params.sha256()


def test_the_point_backend_describes_no_robot_and_every_simulator_fact(isaac_modules):
    described = _point(isaac_modules).describe()
    assert described["backend"] == "isaac_capsule" and described["robot"].startswith("none in the simulator")
    assert described["policy_sha256"] is None
    assert described["legged_policy"] == {"loaded": False, "used_for_locomotion": False}
    assert not {"robot_usd", "robot_mass_kg", "policy", "policy_info", "dof_order", "actuator", "locomotion_inputs",
                "terrain_friction", "robot_friction"} & set(described)
    for key in ("isaacsim", "kit_build", "stage", "area_manifest", "physics_dt", "decimation", "render_settings",
                "render_warmup", "render_settle", "render_sync", "cameras", "timing"):
        assert key in described
    assert not {"policy_steps", "policy_wall_s"} & set(described["timing"])
    locomotion = described["locomotion"]
    assert locomotion["kind"] == "idealized_carrier" and locomotion["stats"]["refused"]["obstacle"] == 0
    assert locomotion["scene_query_check"] == {"ok": True}
    assert json.dumps(described)


def test_the_probe_is_authored_before_physics_starts(isaac_modules):
    stand = isaac_modules
    _point(stand)
    order = [e.split()[0] for e in stand.events]
    assert stand.of("mesh") == [f"mesh {PROBE_PATH}"] and stand.of("root") == [f"root {ROOT}"]
    assert order.index("root") < order.index("mesh") < order.index("camera") < order.index("simulation") \
        < order.index("initialize_physics") < order.index("play")


def test_the_probes_faces_all_turn_away_from_the_queries(isaac_modules, monkeypatch):
    """What a back face answers is real PhysX's, and its self-check's on real Isaac; here, that it is asked of them."""
    authored = {}
    author = isaac_backend.author_mesh
    monkeypatch.setattr(isaac_backend, "author_mesh", lambda stage, path, points, faces: (
        authored.update(points=np.array(points), faces=faces), author(stage, path, points, faces))[1])
    _point(isaac_modules)
    points, faces = authored["points"], authored["faces"]
    assert len(faces) == 6
    for face in faces:
        a, b, c = points[list(face[:3])]
        assert np.cross(b - a, c - b) @ (points[list(face)].mean(axis=0) - points.mean(axis=0)) < 0.0


def test_the_self_check_verifies_every_query_the_point_relies_on(isaac_modules):
    check = _point(isaac_modules).scene_query_check
    assert check["ok"] and check["ray_top_z"] == pytest.approx(600.5)
    assert check["sweep_side_m"] == pytest.approx(1.4) and check["sweep_down_m"] == pytest.approx(1.4)
    assert check["navigation_sees_probe"] is False


def test_the_self_check_refuses_a_scene_query_that_misses_the_probe_and_a_world_that_sees_it(isaac_modules):
    stand = isaac_modules
    stand.scene = SceneQuery(BoxWorld())
    with pytest.raises(RuntimeError, match="does not report a static collider"):
        _point(stand)
    query, carb = SceneQuery(BoxWorld([PROBE])), sys.modules["carb"]
    with pytest.raises(RuntimeError, match="navigation queries see the probe"):
        scene_query_self_check(PhysxWorld(query, carb, None), PhysxWorld(query, carb, None))


class Wrong(SceneQuery):
    """A scene query with one answer wrong, as another Isaac Sim's might be."""

    def __init__(self, world, fault):
        super().__init__(world)
        self.fault = fault

    def raycast_all(self, origin, direction, length, callback, both_sides=False):
        def wrong(hit):
            if self.fault == "ray_normal":
                hit.normal = (0.0, 0.0, 0.5)
            elif self.fault == "ray_position":
                hit.position = (hit.position[0], hit.position[1], hit.position[2] + 0.1)
            return callback(hit)
        super().raycast_all(origin, direction, length, wrong, both_sides)

    def sweep_sphere_closest(self, radius, origin, direction, distance, both_sides=False):
        hit = super().sweep_sphere_closest(radius, origin, direction, distance, both_sides)
        if not hit["hit"]:
            return hit
        if self.fault == "sweep_distance":
            hit["distance"] = hit["distance"] + 0.1
        elif self.fault == "sweep_normal":
            hit["normal"] = (hit["normal"][2], hit["normal"][1], hit["normal"][0])
        elif self.fault == "sweep_collider":
            hit["collision"] = "/World/other"
        return hit


@pytest.mark.parametrize("fault, words", [
    ("ray_normal", "a downward ray finds"), ("ray_position", "a downward ray finds"),
    ("sweep_distance", "swept at the probe's side"), ("sweep_normal", "swept at the probe's side"),
    ("sweep_collider", "navigation queries see the probe")])
def test_the_self_check_refuses_a_wrong_answer(isaac_modules, fault, words):
    query, carb = Wrong(BoxWorld([PROBE]), fault), sys.modules["carb"]
    with pytest.raises(RuntimeError, match=words):
        scene_query_self_check(PhysxWorld(query, carb, None), PhysxWorld(query, carb, ROOT))


def test_its_queries_count_a_triangle_from_either_side(isaac_modules):
    """PhysX skips a mesh's back faces unless it is told not to, and a back-facing hit may read its normal down."""
    asked = []

    class OneSided(SceneQuery):
        def raycast_all(self, origin, direction, length, callback, both_sides=False):
            asked.append(("ray", both_sides))
            super().raycast_all(origin, direction, length, lambda hit: callback(SimpleNamespace(
                collision=hit.collision, distance=hit.distance, position=hit.position, normal=(0.0, 0.0, -1.0))),
                both_sides)

        def sweep_sphere_closest(self, radius, origin, direction, distance, both_sides=False):
            asked.append(("sweep", both_sides))
            return super().sweep_sphere_closest(radius, origin, direction, distance, both_sides)
    world = PhysxWorld(OneSided(BoxWorld([PROBE])), sys.modules["carb"], None)
    found = world.ray_down(0.0, 0.0, 602.0, 3.0)
    assert (found.z, found.normal_z) == (600.5, 1.0)
    assert world.sweep_sphere((0.0, 0.0, 602.0), 0.1, (0.0, 0.0, -1.0), 3.0) is not None
    assert asked == [("ray", True), ("sweep", True)]


def test_the_points_world_skips_the_root_prim_and_the_check_world_skips_nothing(isaac_modules):
    query, carb = isaac_modules.scene, sys.modules["carb"]
    navigation, check = PhysxWorld(query, carb, ROOT), PhysxWorld(query, carb, None)
    assert navigation.overlap_sphere(PROBE_XYZ, 0.1) == [] and check.overlap_sphere(PROBE_XYZ, 0.1) == [PROBE_PATH]
    assert navigation.ray_down(0.0, 0.0, 602.0, 3.0) is None and check.ray_down(0.0, 0.0, 602.0, 3.0).z == 600.5
    assert navigation.sweep_sphere((0.0, 0.0, 602.0), 0.1, (0.0, 0.0, -1.0), 3.0) is None
    assert check.sweep_sphere((0.0, 0.0, 602.0), 0.1, (0.0, 0.0, -1.0), 3.0).collider == PROBE_PATH


def test_the_points_ray_keeps_the_highest_upward_face_and_says_what_it_is(isaac_modules):
    query, carb = isaac_modules.scene, sys.modules["carb"]
    query.world.solids.append(Solid("/World/kerb", (5.0, 0.0, 0.075), (1.0, 1.0, 0.075)))
    query.world.solids.append(Solid("/World/ramp", (5.0, 5.0, 0.5), (1.0, 1.0, 0.1), pitch_deg=30.0))
    world = PhysxWorld(query, carb, ROOT)
    kerb = world.ray_down(5.0, 0.0, 1.0, 2.0)
    assert (kerb.z, kerb.normal_z, kerb.collider) == (pytest.approx(0.15), pytest.approx(1.0), "/World/kerb")
    ramp = world.ray_down(5.0, 5.0, 2.0, 3.0)
    assert ramp.normal_z == pytest.approx(math.cos(math.radians(30.0))) and ramp.collider == "/World/ramp"
    assert world.ray_down(9.0, 0.0, 1.0, 0.5) is None           # the ground lies beyond the ray's length


# ---------------------------------------------------------------------------------------------- paint
QUAD = [(-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)]
BOX = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]


def test_the_stages_paint_stops_being_a_collider_before_physics_starts(isaac_modules):
    stand = isaac_modules
    by_prim = Collider("/World/Map/DecalTemplate_Inst1/NewDecalComponent", QUAD, at=(5.0, 0.0, 1.0))
    by_material = Collider("/World/Map/Mesh_7", QUAD, material="/World/Looks/M_Road_Decal", at=(6.0, 0.0, 1.0))
    instanced = Collider("/World/Map/Props/decal_3", QUAD, at=(7.0, 0.0, 1.0), proxy=2)
    plain = Collider("/World/Map/Plane", QUAD)
    volume = Collider("/World/Map/DecalBox", BOX)
    stand.meshes[:] = [by_prim, by_material, instanced, plain, volume]
    be = _point(stand)
    assert [m.enabled for m in stand.meshes] == [False, False, False, True, True]
    assert instanced.made_plain == [False] and not instanced.IsInstanceProxy()
    assert be.paint["taken_out"] == 3 and be.describe()["locomotion"]["paint"] == be.paint
    assert [sheet["at"] for sheet in be._paint] == [[5.0, 0.0, 1.0], [6.0, 0.0, 1.0], [7.0, 0.0, 1.0]]


def test_the_evaluation_log_names_the_paint_taken_out_and_the_method_only_counts_it(isaac_modules, tmp_path):
    stand = isaac_modules
    stand.meshes[:] = [Collider("/World/Map/Mesh_7", QUAD, material="/World/Looks/M_Road_Decal", at=(6.0, 0.0, 1.0)),
                       Collider("/World/Map/Decal_1", QUAD, at=(5.0, 0.0, 1.0)), Collider("/World/Map/Plane", QUAD)]
    log = tmp_path / "carrier.jsonl"
    be = IsaacCarrierBackend(carrier=load_config(DEFAULT_CONFIG)["params"], log_path=str(log),
                             area_manifest=str(stand.manifest), cameras=(CameraConfig(),))
    be.close()
    ready = next(row for row in map(json.loads, log.read_text().splitlines()) if row.get("op") == "carrier_ready")
    assert ready["paint_paths"] == ["/World/Map/Decal_1", "/World/Map/Mesh_7"] and ready["paint"] == be.paint
    assert "/World/Map" not in json.dumps(be.describe())


def test_a_stage_with_no_paint_takes_out_nothing(isaac_modules):
    be = _point(isaac_modules)
    assert be.paint["taken_out"] == 0 and be._paint == []


def test_the_self_check_refuses_paint_that_still_answers_queries(isaac_modules):
    query, carb = isaac_modules.scene, sys.modules["carb"]
    sheet = Solid("/World/Map/Plate", (5.0, 0.0, 1.0), (1.0, 1.0, 0.0))
    query.world.solids.append(sheet)
    check = PhysxWorld(query, carb, None)
    paint_self_check(check, [{"path": "/World/Map/Other", "at": [5.0, 0.0, 1.0]}])
    with pytest.raises(RuntimeError, match="paint taken out still answers queries: /World/Map/Plate"):
        paint_self_check(check, [{"path": sheet.name, "at": [5.0, 0.0, 1.0]}])


def test_the_backend_runs_that_check_before_it_serves(isaac_modules):
    stand = isaac_modules
    stand.meshes[:] = [Collider("/World/Map/Decal_1", QUAD, at=(5.0, 0.0, 1.0))]
    stand.world.solids.append(Solid("/World/Map/Decal_1", (5.0, 0.0, 1.0), (1.0, 1.0, 0.0)))
    with pytest.raises(RuntimeError, match="paint taken out still answers queries: /World/Map/Decal_1"):
        _point(stand)


# ----------------------------------------------------------------------------------------------- a trip
def test_a_trip_runs_no_physics_step(isaac_modules):
    """One settle at load, and nothing through the shared executor's reset, turns, walks, captures and rescue state:
    no physics step, and no app update, which would step physics while the simulation plays."""
    stand = isaac_modules
    stand.world.solids.append(Solid("/World/wall", (3.0, 0.0, 1.0), (0.05, 3.0, 1.0)))
    be = _point(stand, cameras=_small_config().cameras)
    updates = stand.app.update.call_count
    assert stand.steps == 1
    sim = BackendSim(be, _small_config(), runs_root=stand.tmp_path / "runs", save_frames=False,
                     eval_dir=stand.tmp_path / "eval")
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="trip")
    assert sim.turn(90.0).ending == "done" and sim.turn(-90.0).ending == "done"
    assert sim.walk(1.0).ending == "done"
    assert stand.renders == 0                                   # no depth stop: a walk renders nothing
    assert sim.capture_frames(sim.cfg.rig.camera_ids)
    assert sim.walk(6.0).ending == "blocked"                    # the refused move: the wall stops it at once
    be.restore(be.snapshot())
    be.true_state()
    assert be.overlaps() == []
    assert stand.steps == 1 and stand.app.update.call_count == updates and stand.articulations == []
    assert be.carrier.stats["refused"]["obstacle"] == 1 and be.carrier.pose.x < 3.0
    run = json.loads((stand.tmp_path / "runs" / "trip" / "run.json").read_text())
    assert run["backend"]["backend"] == "isaac_capsule" and "loaded_identity" not in run
    full = json.loads((stand.tmp_path / "eval" / "trip" / "run_full.json").read_text())
    assert full["loaded_identity"]["policy_sha256"] is None
    be.close()


def test_the_isaac_point_renders_depth_for_the_go_around_and_no_depth_stops_it(isaac_modules):
    """No robot and no physics step, and still depth for the go-around's choice of side: the rig's cameras, at a
    capture. A walk reads none: a depth reading of 0.5 m everywhere does not stop it (owner decision O73)."""
    stand = isaac_modules
    be = _point(stand, cameras=_small_config().cameras)
    sim = BackendSim(be, _small_config(), runs_root=stand.tmp_path / "runs", save_frames=False)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="depth")
    stand.depth_m = 0.5
    frames = sim.capture_views().frames
    assert len(frames) == 4 and all(f.depth.shape == (36, 64) and (f.depth == 0.5).all() for f in frames)
    assert sim.walk(1.0).ending == "done"
    assert stand.steps == 1


def test_the_executor_logs_the_refusal_on_the_evaluation_side(isaac_modules):
    stand = isaac_modules
    stand.world.solids.append(Solid("/World/wall", (1.0, 0.0, 1.0), (0.05, 3.0, 1.0)))
    be = _point(stand, cameras=_small_config().cameras)
    sim = BackendSim(be, _small_config(), runs_root=stand.tmp_path / "runs", save_frames=False,
                     eval_dir=stand.tmp_path / "eval")
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="refused")
    report = sim.walk(6.0)
    assert report.ending == "blocked" and report.blocked_at_m == pytest.approx(report.odom_distance_m, abs=0.02)
    log = stand.tmp_path / "eval" / "refused" / "executor.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["check"], r["reason"], r["colliders"]) for r in rows] == [("move_refused", "obstacle", ["/World/wall"])]
    assert not (stand.tmp_path / "runs" / "refused" / "executor.jsonl").exists()
    assert "colliders" not in json.dumps(report.as_dict())      # the method's report names no solid


def test_a_camera_is_placed_from_the_points_pose(isaac_modules):
    stand = isaac_modules
    be = _point(stand)
    be.reset(1.0, 2.0, math.pi / 2, 0.0)
    camera = next(iter(be._cams))
    world = be._place_cameras([camera])[camera]
    assert world.tolist() == stand.placed[be._cams[camera]["path"]].tolist()
    forward = be._cams[camera]["cfg"].forward_m
    assert world[3, :3].tolist() == pytest.approx([1.0, 2.0 + forward, be.carrier_params.base_height_m])
    assert be.render_many([camera])[camera].render_stamp["ok"]


def test_the_points_look_is_read_after_the_renderer_settled_and_its_safety_depth_at_once(isaac_modules):
    """fw-69 on the body of the clean round: a look (a capture with a picture) makes 32 renderer updates before it
    is read; the walk's safety check (depth alone) makes 3, as before, so a walk costs what it cost."""
    stand = isaac_modules
    be = _point(stand)
    be.reset(1.0, 2.0, math.pi / 2, 0.0)
    camera = next(iter(be._cams))
    before = stand.renders
    look = be.render_many([camera])[camera]
    assert stand.renders - before == 32 and look.render_stamp == {**look.render_stamp, "ok": True, "updates": 32}
    before = stand.renders
    safety = be.render(camera, rgb=False, depth=True)
    assert stand.renders - before == 3 and safety.rgb is None and safety.render_stamp["updates"] == 3


def test_no_camera_is_placed_before_the_first_reset(isaac_modules):
    be = _point(isaac_modules)
    assert be._place_cameras(list(be._cams)) == {}


def test_a_reset_takes_the_ground_and_a_start_without_it_fails_class_d(isaac_modules):
    stand = isaac_modules
    stand.world.holes.append(Hole("pit", 4.0, 5.0, -1.0, 1.0))
    be = _point(stand)
    be.reset(0.5, 0.5, 0.0, 0.0)
    assert be.reset_info == {"z_ground": 0.0, "z_given": True} and be.sim_time() == 0.0
    state = be.true_state()
    assert (state.roll_deg, state.pitch_deg, state.z) == (0.0, 0.0, be.carrier_params.base_height_m)
    assert state.base_height_m == be.carrier_params.base_height_m
    with pytest.raises(SpawnFailed, match="point carrier: no ground under the start"):
        be.reset(4.5, 0.0, 0.0, 0.0)


def test_a_reset_finds_the_ground_itself_when_it_is_not_given(isaac_modules):
    be = _point(isaac_modules)
    be.reset(0.5, 0.5, 0.0)
    assert be.reset_info == {"z_ground": 0.0, "z_given": False} and be.carrier.pose.h == 0.0


def test_the_ground_under_the_first_start_must_register_as_a_collider(isaac_modules, monkeypatch):
    be = _point(isaac_modules)
    monkeypatch.setattr(be._cworld, "overlap_sphere", lambda *a: [])
    with pytest.raises(RuntimeError, match="does not register as a collider"):
        be.reset(0.5, 0.5, 0.0, 0.0)


def test_overlaps_reads_the_points_pose(isaac_modules):
    stand = isaac_modules
    stand.world.solids.append(Solid("/World/post", (5.0, 0.0, 1.0), (0.2, 0.2, 1.0)))
    be = _point(stand)
    be.reset(0.0, 0.0, 0.0, 0.0)
    assert be.overlaps() == []
    be.restore({"pose": {"x": 5.0, "y": 0.0, "yaw": 0.0, "h": 0.0}})
    assert be.overlaps() == ["/World/post"]


def test_the_isaac_point_walks_a_kerb_and_stops_at_a_wall_and_a_hole(monkeypatch, tmp_path):
    kerb = Solid("/World/kerb", (0.4, 0.0, 0.075), (0.2, 3.0, 0.075))
    stand = Stand(monkeypatch, tmp_path, BoxWorld([PROBE, kerb, WALL]))
    be = _point(stand)
    be.reset(0.0, 0.0, 0.0, 0.0)
    be.set_command(0.5, 0.0, 0.0)
    for _ in range(300):
        be.step()
    assert 0.6 < be.carrier.pose.x < WALL.center[0] and be.carrier.stats["lifted"] > 0
    assert be.carrier.stats["refused"]["obstacle"] > 0 and be.move_refusal()["colliders"] == ["/World/wall"]
    assert stand.steps == 1 and be.timing["carrier_steps"] == 300 and be.sim_time() == pytest.approx(6.0)
    stand = Stand(monkeypatch, tmp_path, BoxWorld([PROBE], holes=[Hole("pit", 0.3, 0.6, -3.0, 3.0)]))
    be = _point(stand)
    be.reset(0.0, 0.0, 0.0, 0.0)
    be.set_command(0.5, 0.0, 0.0)
    for _ in range(100):
        be.step()
    assert be.carrier.pose.x <= 0.3 and be.move_refusal()["reason"] == "no_support"


def test_a_start_whose_body_overlaps_a_solid_fails_class_d(isaac_modules):
    stand = isaac_modules
    stand.world.solids.append(Solid("/World/post", (5.0, 0.0, 1.0), (0.2, 0.2, 1.0)))
    be = _point(stand)
    with pytest.raises(SpawnFailed, match="overlaps the scene at the start") as failed:
        be.reset(5.25, 0.0, 0.0, 0.0)
    assert failed.value.info == {"carrier": {"colliders": ["/World/post"]}}


def test_the_isaac_isolation_point_has_no_robot_and_passes_the_wall(monkeypatch, tmp_path):
    stand = Stand(monkeypatch, tmp_path, BoxWorld([PROBE, WALL], holes=[Hole("pit", 2.0, 2.5, -3.0, 3.0)]))
    be = _point(stand, IsaacIsolationBackend, load_isolation()["params"])
    assert not stand.of("hash_policy", "resolve_asset", "reference", "articulation", "load_policy")
    be.reset(0.0, 0.0, 0.0, 0.0)
    be.set_command(0.5, 0.0, 0.0)
    for _ in range(400):
        be.step()
    described = be.describe()
    assert be.carrier.pose.x > 2.5 and described["backend"] == "isaac_isolation_point"
    assert described["locomotion"]["kind"] == "isolation_point"
    stats = described["locomotion"]["stats"]
    assert stats["ground_held"] > 0 and not any(stats["refused"].values())
    assert be.loaded_identity()["locomotion"] == "isolation_point" and be.loaded_identity()["policy_sha256"] is None
    assert stand.steps == 1
