"""fw-26 (P26 decisions D and C phase 1): the point ignores geometry, the capsule keeps O73's rules and is the default
run body and E1, and the capsules in the BIM corpus's robot shapes, all on CPU box worlds. Old records keep their
meaning: the point of O73's backend names are retired, and a row never pools runs of two backend names."""
from __future__ import annotations

import copy
import json

import pytest

from mapnav_eval.score import RowIdentityRefused, check_backends, check_record_row, record_backend
from mapnav_eval.sim import SimConfig, bodies, execution
from mapnav_eval.sim.backends import CARRIER_BODIES
from mapnav_eval.sim.backends import get as backend_spec
from mapnav_eval.sim.carrier import capsules
from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
from mapnav_eval.sim.carrier.carrier import LABEL as CARRIER_LABEL
from mapnav_eval.sim.carrier.carrier import CarrierParams
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG as POINT_CARRIER_JSON
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
from mapnav_eval.sim.carrier.isolation import DEFAULT_CONFIG as ISOLATION_JSON
from mapnav_eval.sim.carrier.isolation import LABEL as ISOLATION_LABEL
from mapnav_eval.sim.carrier.point import DEFAULT_CONFIG as POINT_JSON
from mapnav_eval.sim.carrier.point import LABEL as POINT_LABEL

WALL = Solid("wall", (1.0, 0.0, 1.0), (0.05, 3.0, 1.0))                 # 10 cm thick, 2 m high, across the way
O73_PARAMS_SHA256 = "4eddad196adf7de6bc1d45852c053ceb1255e7cdb4ee8979c7035b899b4edeee"   # point-carrier.json, O73
CORPUS_SHA256 = "53ae3170d5b1e95be1447bd9cc09da55a52615973f9cd52cf69674a254d3256f"      # tools/robots.json, a1fb815b
SHAPED = ("capsule_go2", "capsule_spot", "capsule_anymal_c", "capsule_humanoid_g1")


def _world_file(tmp_path, solids=()):
    path = tmp_path / "box_world.json"
    path.write_text(json.dumps(BoxWorld(list(solids)).spec()))
    return str(path)


def _build(body, world_file):
    spec = bodies.get(body)
    request = bodies.BodyRequest(backend="kinematic", sim_config=SimConfig(), kinematic_world=world_file,
                                 config=bodies.load_body_config(spec, None))
    return bodies.build(spec, request)


def _drive(backend, vx=0.5, seconds=6.0):
    backend.reset(0.0, 0.0, 0.0, None)
    backend.set_command(vx, 0.0, 0.0)
    for _ in range(int(round(seconds / backend.control_dt))):
        backend.step()
    return backend.carrier.pose


# ----- D: the split ---------------------------------------------------------------------------------------------------
def test_the_point_ignores_a_wall_that_stops_the_capsule_exactly_as_the_earlier_point_did(tmp_path):
    world = _world_file(tmp_path, [WALL])
    capsule, point = _build("capsule", world), _build("point", world)
    stopped, passed = _drive(capsule), _drive(point)
    assert stopped.x < WALL.center[0] - WALL.half[0]                  # the capsule stops before the wall
    assert any(capsule.carrier.stats["refused"].values())
    assert passed.x > 2.5 and passed.h == pytest.approx(0.0)           # the point goes through, at the floor height
    assert not any(point.carrier.stats["refused"].values())
    # the earlier point (O73's carrier on point-carrier.json, built as every point run before fw-26 was): the same stop
    earlier = CpuCarrierBackend.from_spec_file(world, CarrierParams.from_dict(
        json.loads(POINT_CARRIER_JSON.read_text())["params"]))
    assert _drive(earlier) == stopped and earlier.carrier.stats == capsule.carrier.stats


def test_the_capsule_runs_point_carrier_json_unchanged_and_the_point_its_own_config():
    capsule, point = bodies.get("capsule"), bodies.get("point")
    cap_cfg, pt_cfg = bodies.load_body_config(capsule, None), bodies.load_body_config(point, None)
    assert cap_cfg["path"] == str(POINT_CARRIER_JSON.resolve()) and cap_cfg["params"].sha256() == O73_PARAMS_SHA256
    assert pt_cfg["path"] == str(POINT_JSON.resolve()) and pt_cfg["path"] != str(ISOLATION_JSON.resolve())
    assert capsule.label == CARRIER_LABEL and point.label == POINT_LABEL != ISOLATION_LABEL
    requires = {"executor.safety_enabled": False, "odom_noise.enabled": False}      # O73's stop, O76's odometer
    assert dict(capsule.sim_config_requires) == dict(point.sim_config_requires) == requires
    assert dict(bodies.get("isolation_point").sim_config_requires) == {"executor.safety_enabled": False}


# ----- records keep their meaning -------------------------------------------------------------------------------------
def test_backend_names_are_unique_and_the_earlier_point_s_are_retired():
    names = [n for spec in bodies.registry().values() for n in spec.backend_names.values()]
    assert len(names) == len(set(names))
    assert not set(names) & set(bodies.RETIRED_BACKEND_NAMES)                 # no body reports them
    assert set(bodies.RETIRED_BACKEND_NAMES) == {"isaac_point", "cpu_point"}
    for old in ("isaac_point", "cpu_point"):
        spec = bodies.BodySpec(name="later", description="x", backend_names={"kinematic": old}, build=lambda r: None)
        assert any("retired" in p for p in bodies.spec_problems(spec, bodies.registry()))
    assert bodies.backend_name("capsule", "isaac") == "isaac_capsule"
    assert bodies.backend_name("point", "kinematic") == "cpu_free_point"


def _rec(run_id, ep):
    from mapnav_eval import score
    r = score.new_record(method="hm4", episode_id=ep, area="C", body="point", run_id=run_id, seed=1, repeat=0,
                         setting="U", row_label="U", map_level="L1", episode_set_key="es-" + "7" * 16,
                         identity={"config_sha256": "c" * 64})
    r["integrity"]["leak_scan"] = "clean"
    return r


def _meta(recs, backends):
    from test_pairing import META
    out = {}
    for r, backend in zip(recs, backends):
        m = copy.deepcopy(META)
        m.setdefault("params", {})["scene"] = {**(m["params"].get("scene") or {}), "backend": backend}
        out[r["ids"]["run_id"]] = m
    return out


def test_a_row_never_pools_the_earlier_point_s_runs_with_the_new_point_s():
    old, new = _rec("old", "e1"), _rec("new", "e2")        # both executed "point": O73's and today's
    assert check_record_row([old, new], _meta([old, new], ["isaac_point", "isaac_point"]))["robot_executed"] == "point"
    with pytest.raises(RowIdentityRefused, match="backends"):
        check_record_row([old, new], _meta([old, new], ["isaac_point", "isaac_free_point"]))
    assert record_backend(old, _meta([old], [None])) is None
    check_backends([old, new], _meta([old, new], ["isaac_point", None]))     # a meta naming none joins either


# ----- C phase 1: the shaped capsules ---------------------------------------------------------------------------------
def test_the_shapes_are_the_corpus_s_five_ground_shapes_with_provenance():
    doc = capsules.read_shapes()
    assert doc["source"]["sha256"] == CORPUS_SHA256 and doc["source"]["revision"] == "a1fb815b"
    assert tuple(capsules.shaped_bodies()) == SHAPED
    assert all(s["type"] == "ground" for s in doc["shapes"].values())


@pytest.mark.parametrize("name, radius, height, up, down, slope", [
    ("go2", 0.155, 0.40, 0.165, 0.16, 30.0),          # half the width; its own height
    ("spot", 0.25, 0.72, 0.305, 0.30, 30.0),
    ("anymal_c", 0.265, 0.80, 0.255, 0.25, 30.0),
    ("humanoid_g1", 0.33, 1.32, 0.205, 0.20, 20.0)])  # taller than twice its width: height / 4
def test_the_rule_maps_each_shape(name, radius, height, up, down, slope):
    p = capsules.capsule_params(name, capsules.read_shapes()["shapes"][name])
    assert (p.radius_m, p.height_m, p.max_step_up_m, p.max_step_down_m, p.max_slope_deg) == \
        pytest.approx((radius, height, up, down, slope), abs=1e-9)
    base = capsules.template()
    fields = capsules.TEMPLATE_FIELDS
    assert {k: getattr(p, k) for k in fields} == {k: getattr(base, k) for k in fields}


def test_the_capsule_is_never_narrower_or_lower_than_its_robot():
    for name, shape in capsules.read_shapes()["shapes"].items():
        p = capsules.capsule_params(name, shape)
        assert 2 * p.radius_m >= shape["width_m"] and p.height_m >= shape["height_m"]
        assert p.max_step_down_m == shape["step_m"]                  # one number decides a step both ways (O73)


def test_a_robot_lower_than_its_width_gets_a_capsule_as_tall_as_it_is_wide():
    low = {"type": "ground", "width_m": 0.43, "height_m": 0.40, "step_m": 0.15, "max_slope_deg": 25}   # jackal-like
    p = capsules.capsule_params("low", low)
    assert (p.radius_m, p.height_m) == pytest.approx((0.215, 0.43))


def test_the_small_wheeled_robots_are_left_out_of_phase_1():
    """Owner, 2026-11-09: the corpus's heights are quantised at 5 cm, so step judgments for jackal, jetbot and
    nova_carter are dropped for now."""
    assert not {"jackal", "jetbot", "nova_carter"} & set(capsules.read_shapes()["shapes"])
    assert "quantised at 5 cm" in capsules.read_shapes()["trust"]


@pytest.mark.parametrize("shape, why", [
    ({"type": "aerial", "width_m": 0.5, "height_m": 0.15, "step_m": 0.1, "max_slope_deg": 10}, "not a ground robot"),
    ({"type": "ground", "width_m": 0.3, "height_m": 0.4, "max_slope_deg": 10}, "lacks"),
    ({"type": "ground", "width_m": -0.3, "height_m": 0.4, "step_m": 0.1, "max_slope_deg": 10}, "positive finite"),
    ({"type": "ground", "width_m": 0.3, "height_m": 0.4, "step_m": True, "max_slope_deg": 10}, "positive finite"),
    ({"type": "ground", "width_m": 0.3, "height_m": 0.4, "step_m": 0.1, "max_slope_deg": 95}, "under 90"),
    ({"type": "ground", "width_m": 0.13, "height_m": 0.15, "step_m": 0.012, "max_slope_deg": 10}, "cameras")])  # jetbot
def test_the_rule_refuses_a_shape_it_cannot_map(shape, why):
    with pytest.raises(capsules.ShapeRefused, match=why):
        capsules.capsule_params("x", shape)


def test_the_committed_capsule_files_are_what_the_rule_writes():
    assert capsules.differing() == []
    for body in SHAPED:
        doc = json.loads((capsules.BODIES_DIR / body / capsules.CONFIG_NAME).read_text())
        assert doc["params_sha256"] == CarrierParams.from_dict(doc["params"]).sha256()
        assert doc["provenance"]["corpus"]["sha256"] == CORPUS_SHA256


@pytest.mark.parametrize("body", SHAPED)
def test_each_shaped_capsule_builds_moves_and_stops_at_a_wall(body, tmp_path):
    open_ground = _build(body, _world_file(tmp_path))
    assert open_ground.describe()["backend"] == f"cpu_{body}"
    assert _drive(open_ground, seconds=2.0).x > 0.5
    walled = _build(body, _world_file(tmp_path, [WALL]))
    assert _drive(walled).x < WALL.center[0] - WALL.half[0]


def test_every_carrier_body_keeps_only_the_carrier_s_measured_flags():
    kinematic = backend_spec("kinematic")
    assert set(CARRIER_BODIES) == {"capsule", *SHAPED, "point", "isolation_point"}
    for body in CARRIER_BODIES:
        caps = kinematic.capabilities_for(body)
        assert not caps.warm_reset and caps.sensor_kinds == frozenset({"rgb", "depth"})


def test_a_carrier_body_other_than_the_built_ins_builds_with_its_own_backend_name(tmp_path):
    spec = bodies.carrier_body("test_plugin_capsule", "a plug-in carrier", config=str(POINT_CARRIER_JSON))
    assert bodies.spec_problems(spec, bodies.registry()) == []
    backend = bodies.build(spec, bodies.BodyRequest(backend="kinematic", sim_config=SimConfig(),
                                                    kinematic_world=_world_file(tmp_path),
                                                    config=bodies.load_body_config(spec, None)))
    assert backend.describe()["backend"] == "cpu_test_plugin_capsule"


# ----- review fixes (2026-11-09) --------------------------------------------------------------------------------------
def _slab_world(tmp_path, top):
    """Two slabs whose tops are at ``top``, a 1 m void between them (x 1..2): a stairwell's or an atrium's opening."""
    return _world_file(tmp_path, [Solid("slabA", (-1.0, 0.0, top - 0.1), (2.0, 3.0, 0.1)),
                                  Solid("slabB", (4.0, 0.0, top - 0.1), (2.0, 3.0, 0.1))])


def _drive_from(backend, z, seconds=10.0, vx=0.5):
    backend.reset(0.0, 0.0, 0.0, z)
    backend.set_command(vx, 0.0, 0.0)
    for _ in range(int(round(seconds / backend.control_dt))):
        backend.step()
    return backend.carrier.pose


def test_the_point_keeps_its_height_over_a_void_and_never_drops_to_the_storey_below(tmp_path):
    """D: the point keeps the floor height. Over an opening it holds its height (nothing within a step below) and walks
    on to the far slab; the isolation robot (3 m window, its records' meaning) drops to the ground under it."""
    world = _slab_world(tmp_path, 1.6)
    point = _build("point", world)
    held = _drive_from(point, 1.6)
    assert held.x > 4.0 and held.h == pytest.approx(1.6) and point.carrier.stats["ground_held"] > 0
    dropped = _drive_from(_build("isolation_point", world), 1.6)
    assert dropped.h == pytest.approx(0.0)                                   # isolation_point unchanged


def test_the_point_follows_a_ramp_and_a_stair_within_a_step_and_passes_through_a_taller_solid(tmp_path):
    ramp = Solid("ramp", (3.0, 0.0, 0.0), (2.0, 3.0, 0.1), pitch_deg=10.0)
    on_ramp = _drive_from(_build("point", _world_file(tmp_path, [ramp])), None, seconds=7.0)
    assert on_ramp.h > 0.15                                                  # it rose with the ramp
    steps = [Solid(f"s{i}", (1.5 + i, 0.0, 0.17 * (i + 1) / 2), (0.5, 3.0, 0.17 * (i + 1) / 2)) for i in range(3)]
    up = _drive_from(_build("point", _world_file(tmp_path, steps)), None, seconds=7.0)
    assert up.h == pytest.approx(0.51)                                       # three 0.17 m risers climbed
    tall = Solid("cupboard", (1.5, 0.0, 0.25), (0.25, 3.0, 0.25))             # 0.5 m: over a step
    through = _build("point", _world_file(tmp_path, [tall]))
    passed = _drive_from(through, None, seconds=6.0)
    assert passed.x > 2.5 and passed.h == pytest.approx(0.0)
    assert not any(through.carrier.stats["refused"].values())
    params = bodies.load_body_config(bodies.get("point"), None)["params"]
    assert (params.max_step_up_m, params.max_step_down_m) == (0.35, 0.345)   # the capsule's step window
    assert bodies.load_body_config(bodies.get("isolation_point"), None)["params"].max_step_down_m == 3.0


def _climb(body, riser, up, tmp_path):
    if up:
        solids, z0 = [Solid("plat", (4.0, 0.0, riser / 2), (3.0, 3.0, riser / 2))], 0.0
    else:
        solids, z0 = [Solid("plat", (-2.0, 0.0, riser / 2), (3.0, 3.0, riser / 2))], riser
    backend = _build(body, _world_file(tmp_path, solids))
    return _drive_from(backend, z0, seconds=8.0).x > 2.0


@pytest.mark.parametrize("body", ("capsule", *SHAPED))
def test_each_capsule_walks_a_riser_just_under_its_step_both_ways_and_refuses_one_just_over(body, tmp_path):
    step = bodies.load_body_config(bodies.get(body), None)["params"].max_step_down_m
    assert _climb(body, step - 0.001, True, tmp_path) and _climb(body, step - 0.001, False, tmp_path)
    assert not _climb(body, step + 0.01, True, tmp_path) and not _climb(body, step + 0.01, False, tmp_path)


def test_the_cameras_are_compared_with_the_robot_s_height_not_the_capsule_s():
    wide_low = {"type": "ground", "width_m": 0.8, "height_m": 0.30, "step_m": 0.05, "max_slope_deg": 10}
    with pytest.raises(capsules.ShapeRefused, match="cameras"):          # its capsule is 0.8 m tall, the robot 0.3 m
        capsules.capsule_params("wide_low", wide_low)


def test_a_slope_of_exactly_90_degrees_is_refused():
    with pytest.raises(capsules.ShapeRefused, match="under 90"):
        capsules.capsule_params("x", {"type": "ground", "width_m": 0.3, "height_m": 0.4, "step_m": 0.1,
                                      "max_slope_deg": 90})


def test_the_package_ships_every_capsule_record():
    """``framework/eval/pyproject.toml``'s package data covers every file under ``sim/carrier/bodies/`` and the point's
    config, so a non-editable install has them."""
    import fnmatch
    import tomllib
    from pathlib import Path
    root = Path(capsules.__file__).resolve().parents[4]                  # framework/eval
    globs = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["mapnav_eval"]
    package = root / "src" / "mapnav_eval"
    files = [p for p in capsules.BODIES_DIR.rglob("*.json")] + [package / "sim" / "carrier" / "point.json"]
    for f in files:
        rel = f.relative_to(package).as_posix()
        assert any(fnmatch.fnmatchcase(rel, g) and rel.count("/") == g.count("/") for g in globs), rel


def test_the_follower_diagnostics_carrier_embodiment_is_the_capsule():
    from mapnav_eval.sim.followers.followtest import EMBODIMENTS
    emb = EMBODIMENTS["point_carrier"]
    assert emb.body == "capsule" and emb.build().describe()["backend"] == "cpu_capsule"


# ----- the Isaac family's backend names, over Isaac's stand-ins (no Isaac, no GPU) ------------------------------------
@pytest.mark.parametrize("body", ("point", "capsule", "capsule_go2", "isolation_point"))
def test_each_carrier_body_reports_its_own_backend_name_on_the_isaac_family(body, isaac_modules):
    spec = bodies.get(body)
    request = bodies.BodyRequest(backend="isaac", sim_config=SimConfig(), area_manifest=str(isaac_modules.manifest),
                                 config=bodies.load_body_config(spec, None))
    backend = bodies.build(spec, request)
    assert backend.describe()["backend"] == spec.backend_names["isaac"]


def test_the_isaac_carrier_backend_and_build_backend_take_the_body_s_name(isaac_modules):
    from mapnav_eval.sim.carrier.config import build_backend
    from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
    from mapnav_eval.sim.params import CameraConfig
    params = capsules.template()
    named = IsaacCarrierBackend(carrier=params, area_manifest=str(isaac_modules.manifest), cameras=(CameraConfig(),),
                                backend_name="isaac_capsule_spot")
    assert named.describe()["backend"] == "isaac_capsule_spot"
    request = bodies.BodyRequest(backend="isaac", sim_config=SimConfig(), area_manifest=str(isaac_modules.manifest))
    built = build_backend(request, {"params": params}, None, backend_name="isaac_capsule_go2")
    assert built.describe()["backend"] == "isaac_capsule_go2"


@pytest.mark.parametrize("body", ("point", "isolation_point", "capsule"))
def test_a_body_built_on_a_carrier_builder_reports_the_name_it_declares_on_isaac(body, isaac_modules):
    """The builders pass the body's declared name to the backend: a plug-in body reusing a built-in's builder under
    names of its own reports them, not the class's constant."""
    import dataclasses
    spec = dataclasses.replace(bodies.get(body), name=f"toy_{body}", backend_names={"isaac": f"isaac_toy_{body}"})
    request = bodies.BodyRequest(backend="isaac", sim_config=SimConfig(), area_manifest=str(isaac_modules.manifest),
                                 config=bodies.load_body_config(spec, None))
    assert bodies.build(spec, request).describe()["backend"] == f"isaac_toy_{body}"
