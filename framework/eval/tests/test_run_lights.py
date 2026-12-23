"""Run lights (``mapnav_eval.sim.run_lights``, T18) and the scene probe's measure of its pictures: the manifest's
entries checked before the app starts; the lights authored on a real USD stage (usd-core's pxr, in memory) in its
session layer; the Isaac backend's sequence over stand-ins for Isaac Sim's modules (``isaac_support``; no Isaac, no
GPU): authored after the stage opens and before the first render, the lamp at the base before every render, for the
Go2 and the body without a robot, and nothing changed for a manifest that names none; the identity a run records; the
probe's brightness and ``dark``, as pure functions and on the probe's own path with a CPU backend stood in for Isaac's.
What Isaac itself renders under these lights is not checked here."""
import json
import math
import sys

import numpy as np
import pytest

from mapnav_eval.scenes import probe
from mapnav_eval.sim import BackendSim, Pose2D, SimConfig, run_lights
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
from mapnav_eval.sim.isaac import backend as isaac_backend
from mapnav_eval.sim.isaac.backend import ROOT, IsaacGo2Backend
from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld
from mapnav_eval.sim.params import CameraConfig
from mapnav_eval.testing import small_rig_document

RIG = [{"kind": "dome", "intensity": 400.0},
       {"kind": "robot_lamp", "intensity": 250000.0, "radius_m": 0.1, "above_base_m": 1.3, "normalize": False}]
# The Go2's construction on a manifest without run lights: the base's sequence (test_isaac_go2_backend's).
BASE_EVENTS = [
    "hash_policy", "start_app", "physics_setting /physics/collisionApproximateCylinders", "open_stage",
    "material /World/PhysicsMaterials/default", "render_setting",
    "render_setting", f"root {ROOT}", "resolve_asset", f"define_prim {ROOT}/go2", "reference",
    "material /World/PhysicsMaterials/go2", "camera", "simulation", "initialize_physics", "play", "articulation",
    "articulation.initialize", "load_policy"]
PRIMS = {"dome": "/World/MapnavRunLights/dome", "robot_lamp": "/World/MapnavRunLights/robot_lamp"}
LIGHT_EVENTS = [f"root {run_lights.ROOT}", f"light {PRIMS['dome']}", f"light {PRIMS['robot_lamp']}"]


# ------------------------------------------------------------------------------------------------- the measure
def test_a_start_is_dark_when_every_view_is_under_the_threshold():
    black, lit = np.zeros((4, 6, 3), np.uint8), np.full((4, 6, 3), 90, np.uint8)
    assert probe.luminance(black) == 0.0 and probe.luminance(lit) == 90.0
    assert probe.luminance(np.full((2, 2, 4), 200, np.uint8)) == 200.0           # a fourth channel is not read
    assert probe.DARK_MEAN == 12.0
    assert probe.pictures_dark({"front": 0.0}) is True and probe.pictures_dark({"front": 90.0}) is False
    assert probe.pictures_dark({"front": 11.967}) is True and probe.brightness(11.967) == 12.0  # unrounded: dark
    assert probe.pictures_dark({"front": 12.0}) is False                          # the edge
    four = {"front": 3.1, "left": 2.0, "right": 0.4, "back": 40.0}
    assert probe.pictures_dark(four) is False                          # one lit view of four: not dark
    assert probe.pictures_dark({**four, "back": 5.0}) is True
    assert probe.pictures_dark({}) is None                             # nothing measured is not dark


def test_the_measure_is_pils_luminance_not_the_rgb_mean():
    """PIL's "L" over the whole frame, as the coordinator and the corpus's maintainer measure: a saturated green of 30
    is 18, not the RGB mean's 10. Compared with PIL on made pictures (PIL is in the test interpreter)."""
    Image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(18)
    pictures = {"neutral": np.full((5, 7, 3), 77, np.uint8),
                "green": np.dstack([np.zeros((5, 7)), np.full((5, 7), 30), np.zeros((5, 7))]).astype(np.uint8),
                "blue": np.dstack([np.zeros((5, 7)), np.zeros((5, 7)), np.full((5, 7), 200)]).astype(np.uint8),
                "noise": rng.integers(0, 256, (31, 17, 3), dtype=np.uint8)}
    for name, pic in pictures.items():
        pil = float(np.asarray(Image.fromarray(pic).convert("L"), np.float64).mean())
        assert probe.luminance(pic) == pil, name
    assert probe.luminance(pictures["green"]) == 18.0 and float(pictures["green"].mean()) == 10.0
    assert probe.pictures_dark({"front": probe.luminance(pictures["green"])}) is False   # the RGB mean would say dark


@pytest.mark.parametrize("picture", [np.zeros((4, 4, 3), np.float32), np.zeros((4, 4), np.uint8),
                                     np.zeros((4, 4, 2), np.uint8), np.zeros((0, 4, 3), np.uint8)])
def test_a_picture_the_measure_cannot_read_is_refused_not_measured(picture):
    with pytest.raises(ValueError) as err:
        probe.luminance(picture)
    assert str(err.value).startswith("refused: a picture to measure must be uint8 of height x width x 3 or more")


# ------------------------------------------------------------------------------------------------- the manifest
def test_the_two_typed_entries_are_accepted_in_canonical_form_and_none_without_the_key():
    assert run_lights.scene_run_lights({}) == [] and run_lights.run_lights_sha256([]) is None
    got = run_lights.scene_run_lights({"run_lights": list(reversed(RIG))})
    assert got == RIG and all(isinstance(v, float) for e in got for k, v in e.items() if k not in ("kind", "normalize"))
    assert got[1]["normalize"] is False
    assert run_lights.scene_run_lights({"run_lights": [{"kind": "dome", "intensity": 400}]}) == RIG[:1]
    sha = run_lights.run_lights_sha256(got)
    assert len(sha) == 64 and sha != run_lights.run_lights_sha256(RIG[:1])
    assert sha != run_lights.run_lights_sha256([RIG[0], {**RIG[1], "above_base_m": 1.2}])


def test_the_sha256_and_the_pairing_key_move_with_every_field():
    from mapnav_eval.score.pairing import like_key
    variants = {"rig": RIG, "dome intensity": [{**RIG[0], "intensity": 401.0}, RIG[1]],
                "lamp intensity": [RIG[0], {**RIG[1], "intensity": 250001.0}],
                "radius_m": [RIG[0], {**RIG[1], "radius_m": 0.2}],
                "above_base_m": [RIG[0], {**RIG[1], "above_base_m": 1.4}],
                "normalize": [RIG[0], {**RIG[1], "normalize": True}],
                "dome alone": RIG[:1], "lamp alone": RIG[1:]}
    shas = {k: run_lights.run_lights_sha256(run_lights.scene_run_lights({"run_lights": v})) for k, v in variants.items()}
    assert len(set(shas.values())) == len(shas) and None not in shas.values()

    def key(sha):
        return like_key({"params": {"run_rules": {"run_lights_sha256": sha},
                                    "scene": {"stage_sha256": "s" * 64, "backend": "isaac_go2"}}})
    keys = [key(s) for s in shas.values()]
    assert all(keys[i] != keys[j] for i in range(len(keys)) for j in range(i + 1, len(keys)))
    again = run_lights.scene_run_lights({"run_lights": list(reversed(RIG))})
    assert key(shas["rig"]) == key(run_lights.run_lights_sha256(again))      # control: the same lights, one key


@pytest.mark.parametrize("value, why", [
    (None, "is not a non-empty list"), ([], "is not a non-empty list"), ({"kind": "dome"}, "is not a non-empty list"),
    (["dome"], "holds an entry that is not a map"),
    ([{"kind": "never_a_kind", "intensity": 1.0}], "holds an entry of unknown kind 'never_a_kind'"),
    ([{"intensity": 1.0}], "holds an entry of unknown kind None"),
    ([{"kind": "dome"}], "entry 'dome' must have exactly the fields ['intensity']; missing ['intensity']"),
    ([{"kind": "dome", "intensity": 1.0, "texture": "sky.hdr"}], "; extra ['texture']"),
    ([{"kind": "robot_lamp", "intensity": 1.0, "radius_m": 0.1, "normalize": False}], "missing ['above_base_m']"),
    ([{k: v for k, v in RIG[1].items() if k != "normalize"}], "missing ['normalize']"),
    ([{**RIG[1], "normalize": 0}], "entry 'robot_lamp' has a normalize that is not true or false: 0"),
    ([{**RIG[1], "normalize": "false"}], "has a normalize that is not true or false: 'false'"),
    ([{"kind": "dome", "intensity": 0.0}], "entry 'dome' has a intensity that is not a finite positive number"),
    ([{"kind": "dome", "intensity": -400.0}], "not a finite positive number: -400.0"),
    ([{"kind": "dome", "intensity": float("inf")}], "not a finite positive number: inf"),
    ([{"kind": "dome", "intensity": float("nan")}], "not a finite positive number: nan"),
    ([{"kind": "dome", "intensity": True}], "not a finite positive number: True"),
    ([{"kind": "dome", "intensity": "400"}], "not a finite positive number: '400'"),
    ([{**RIG[1], "radius_m": -0.1}], "entry 'robot_lamp' has a radius_m that is not"),
    ([RIG[0], dict(RIG[0])], "names the kind 'dome' twice"),
])
def test_each_malformed_run_lights_is_refused_in_one_sentence(value, why):
    with pytest.raises(run_lights.RunLightsRefused) as err:
        run_lights.scene_run_lights({"run_lights": value})
    assert str(err.value).startswith("refused: the scene manifest's run_lights ") and why in str(err.value)
    assert "\n" not in str(err.value)


def test_the_backend_refuses_them_before_the_app_starts(isaac_modules, tmp_path):
    base = json.loads(isaac_modules.manifest.read_text())
    bad = tmp_path / "bad_manifest.json"
    bad.write_text(json.dumps({**base, "run_lights": [RIG[0], RIG[0]]}))
    with pytest.raises(run_lights.RunLightsRefused, match="names the kind 'dome' twice"):
        IsaacGo2Backend(area_manifest=str(bad))
    assert isaac_modules.events == ["hash_policy"]                 # nothing started


# ------------------------------------------------------------------------------------------------- a real stage
def test_the_lights_are_authored_in_the_session_layer_of_a_real_stage_and_the_lamp_moves():
    from pxr import Usd, UsdGeom, UsdLux
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    UsdLux.SphereLight.Define(stage, "/World/stair_lamp")              # the stage's own light, in its root layer
    authored = run_lights.author(stage, RIG)
    assert authored["prims"] == PRIMS
    dome = UsdLux.DomeLight(stage.GetPrimAtPath(PRIMS["dome"]))
    lamp = UsdLux.SphereLight(stage.GetPrimAtPath(PRIMS["robot_lamp"]))
    assert dome and lamp and dome.GetPrim().GetTypeName() == "DomeLight"
    assert lamp.GetPrim().GetTypeName() == "SphereLight"
    assert dome.GetIntensityAttr().Get() == 400.0 and lamp.GetIntensityAttr().Get() == 250000.0
    assert lamp.GetRadiusAttr().Get() == pytest.approx(0.1)
    assert lamp.GetNormalizeAttr().HasAuthoredValue() and lamp.GetNormalizeAttr().Get() is False
    assert not dome.GetTextureFileAttr().HasAuthoredValue()            # untextured
    session, root = stage.GetSessionLayer(), stage.GetRootLayer()
    for path in [run_lights.ROOT, *PRIMS.values()]:
        assert session.GetPrimAtPath(path) is not None, path
        assert root.GetPrimAtPath(path) is None, path                  # nothing in the stage's own layer
    assert root.GetPrimAtPath("/World/stair_lamp") is not None         # control: the instrument sees the root layer
    [(op, above)] = authored["follow"]
    assert above == 1.3
    at = run_lights.place_lamp(stage, op, (1.0, -2.0, 0.4), above)
    assert at == [1.0, -2.0, pytest.approx(1.7)]
    world = UsdGeom.Xformable(lamp.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert list(world.ExtractTranslation()) == pytest.approx([1.0, -2.0, 1.7])
    run_lights.place_lamp(stage, op, (5.0, 0.0, 0.0), above)
    world = UsdGeom.Xformable(lamp.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert list(world.ExtractTranslation()) == pytest.approx([5.0, 0.0, 1.3])
    assert run_lights.light_counts(stage) == {"SphereLight": 1}         # the stage's own; the run lights apart
    assert run_lights.light_counts(stage, exclude_root=None) == {"DomeLight": 1, "SphereLight": 2}
    assert run_lights.author(Usd.Stage.CreateInMemory(), []) == {"prims": {}, "follow": []}


def test_a_further_kind_is_one_row_of_the_table(monkeypatch):
    """A sun as a distant light, added as one row of ``KINDS``: checked, canonical, authored in the session layer by its
    row alone (none of the code that reads the table changes)."""
    from pxr import Usd, UsdLux

    def sun(stage, path, entry):
        light = UsdLux.DistantLight.Define(stage, path)
        light.CreateIntensityAttr(entry["intensity"])
        light.CreateAngleAttr(entry["angle_deg"])
        return light
    monkeypatch.setitem(run_lights.KINDS, "test_sun", run_lights.Kind(("intensity", "angle_deg"), sun))
    lights = run_lights.scene_run_lights({"run_lights": [{"kind": "test_sun", "intensity": 3000, "angle_deg": 0.53},
                                                         RIG[0]]})
    assert lights == [RIG[0], {"kind": "test_sun", "intensity": 3000.0, "angle_deg": 0.53}]
    with pytest.raises(run_lights.RunLightsRefused, match="missing \\['angle_deg'\\]"):
        run_lights.scene_run_lights({"run_lights": [{"kind": "test_sun", "intensity": 1.0}]})
    stage = Usd.Stage.CreateInMemory()
    authored = run_lights.author(stage, lights)
    assert authored["prims"] == {"dome": PRIMS["dome"], "test_sun": "/World/MapnavRunLights/test_sun"}
    assert authored["follow"] == []                                    # neither follows the robot
    sun_light = UsdLux.DistantLight(stage.GetPrimAtPath("/World/MapnavRunLights/test_sun"))
    assert sun_light.GetIntensityAttr().Get() == 3000.0
    assert stage.GetRootLayer().GetPrimAtPath("/World/MapnavRunLights/test_sun") is None


def test_the_lights_and_the_lamp_s_moves_go_to_the_session_layer_whatever_the_edit_target():
    """A stage whose edit target is its root layer: authoring and every move still write the session layer only, and
    the root layer's text does not change."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetEditTarget(Usd.EditTarget(stage.GetRootLayer()))
    before = stage.GetRootLayer().ExportToString()
    [(op, above)] = run_lights.author(stage, RIG)["follow"]
    run_lights.place_lamp(stage, op, (2.0, 3.0, 0.5), above)
    assert stage.GetRootLayer().ExportToString() == before
    assert stage.GetEditTarget().GetLayer() == stage.GetRootLayer()       # the caller's edit target is left as it was
    spec = stage.GetSessionLayer().GetAttributeAtPath(PRIMS["robot_lamp"] + ".xformOp:translate")
    assert list(spec.default) == pytest.approx([2.0, 3.0, 1.8])
    UsdGeom.Xform.Define(stage, "/World/other")                            # control: the root layer does see edits
    assert stage.GetRootLayer().ExportToString() != before


def test_a_stage_that_holds_a_prim_at_the_run_lights_root_is_refused():
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, run_lights.ROOT)
    with pytest.raises(run_lights.RunLightsRefused, match="^refused: the stage already holds a prim at "
                                                          "/World/MapnavRunLights"):
        run_lights.author(stage, RIG)
    assert not stage.GetSessionLayer().GetPrimAtPath(PRIMS["dome"])


# ------------------------------------------------------------------------------------------------- the backend
def _lit(stand, tmp_path, lights=RIG):
    lit = tmp_path / "lit_manifest.json"
    lit.write_text(json.dumps({**json.loads(stand.manifest.read_text()), "run_lights": lights}))
    return str(lit)


def test_the_go2_authors_the_lights_after_the_stage_opens_and_before_the_first_render(isaac_modules, tmp_path):
    stand = isaac_modules
    be = IsaacGo2Backend(area_manifest=_lit(stand, tmp_path), cameras=[CameraConfig()])
    at = stand.events.index("open_stage")
    lights = [stand.events.index(e) for e in LIGHT_EVENTS]
    assert at < lights[0] < lights[1] < lights[2] < stand.events.index("camera")
    assert [e for e in stand.events if e not in LIGHT_EVENTS] == BASE_EVENTS     # the rest as the base's
    assert stand.renders == 0 and stand.lamp_at == []
    assert stand.lights == {PRIMS["dome"]: {"type": "DomeLight", "intensity": 400.0},
                            PRIMS["robot_lamp"]: {"type": "SphereLight", "intensity": 250000.0,
                                                             "radius": 0.1, "normalize": False}}
    camera = next(iter(be._cams))
    for k, xyz in enumerate([(0.0, 0.0, 500.4), (1.0, 2.0, 0.4), (1.5, 2.0, 0.41)]):    # the lamp follows the base
        stand.articulations[0].position = np.array(xyz)
        be.step()
        be.render_many([camera])
        assert stand.lamp_at[-1] == pytest.approx((xyz[0], xyz[1], xyz[2] + 1.3)) and len(stand.lamp_at) == k + 1
    described = be.describe()
    assert described["run_lights"] == {"lights": RIG, "prims": PRIMS, "layer": "session",
                                       "sha256": run_lights.run_lights_sha256(RIG)}
    assert be.loaded_identity()["run_lights_sha256"] == run_lights.run_lights_sha256(RIG)


def test_a_dome_alone_has_no_lamp_to_move(isaac_modules, tmp_path):
    stand = isaac_modules
    be = IsaacGo2Backend(area_manifest=_lit(stand, tmp_path, RIG[:1]), cameras=[CameraConfig()])
    be.render_many(list(be._cams))
    assert list(stand.lights) == [PRIMS["dome"]] and stand.lamp_at == []


def test_without_run_lights_the_go2_is_built_described_and_rendered_as_the_base(isaac_modules):
    stand = isaac_modules
    be = IsaacGo2Backend(area_manifest=str(stand.manifest), cameras=[CameraConfig()])
    assert stand.events == BASE_EVENTS and stand.lights == {}
    be.render_many(list(be._cams))
    assert stand.lamp_at == [] and "run_lights" not in be.describe()
    assert "run_lights_sha256" not in be.loaded_identity()


def _counted(stand, monkeypatch):
    """Count the Go2's pose reads: every stand-in articulation's ``get_world_pose``."""
    reads = []
    cls = type(stand.articulations[0])
    real = cls.get_world_pose
    monkeypatch.setattr(cls, "get_world_pose", lambda self: reads.append(1) or real(self))
    return reads


def test_without_run_lights_a_render_reads_the_pose_once_and_calls_nothing_more(isaac_modules, monkeypatch, tmp_path):
    """Per render, the Go2 reads its pose once (its cameras' placement), as the base did, and nothing else of the
    stand-in is called beyond the base's; with run lights, the lamp's move reads it once more (control)."""
    stand = isaac_modules
    be = IsaacGo2Backend(area_manifest=str(stand.manifest), cameras=[CameraConfig()])
    reads, events, placed = _counted(stand, monkeypatch), len(stand.events), dict(stand.placed)
    for _ in range(3):
        be.render_many(list(be._cams))
    assert len(reads) == 3 and len(stand.events) == events and stand.lamp_at == []
    assert set(stand.placed) == set(placed) | {be._cams[c]["path"] for c in be._cams}
    lit = IsaacGo2Backend(area_manifest=_lit(stand, tmp_path), cameras=[CameraConfig()])
    reads.clear()
    lit.render_many(list(lit._cams))
    assert len(reads) == 2 and len(stand.lamp_at) == 1                  # the instrument sees the lamp's read


def test_without_run_lights_the_body_without_a_robot_reads_its_point_once_per_render(isaac_modules, monkeypatch,
                                                                                     tmp_path):
    stand = isaac_modules
    params = load_config(DEFAULT_CONFIG)["params"]
    for manifest, want in ((str(stand.manifest), 1), (_lit(stand, tmp_path), 2)):
        be = IsaacCarrierBackend(carrier=params, area_manifest=manifest, cameras=[CameraConfig()])
        be.reset(0.5, 0.5, 0.0, 0.0)
        reads, real = [], be.carrier.base_position
        monkeypatch.setattr(be.carrier, "base_position", lambda pose: reads.append(1) or real(pose))
        events = len(stand.events)
        be.render_many(list(be._cams))
        assert len(reads) == want and len(stand.events) == events, manifest


def test_the_body_without_a_robot_moves_the_lamp_to_its_point(isaac_modules, tmp_path):
    stand = isaac_modules
    be = IsaacCarrierBackend(carrier=load_config(DEFAULT_CONFIG)["params"], area_manifest=_lit(stand, tmp_path),
                             cameras=[CameraConfig()])
    assert all(e in stand.events for e in LIGHT_EVENTS) and stand.lamp_at == []
    camera = next(iter(be._cams))
    be.render_many([camera])                                       # before the first reset: no point, no move
    assert stand.lamp_at == []
    be.reset(0.5, 0.5, 0.0, 0.0)
    base = be.carrier.base_position(be.carrier.pose)
    be.render_many([camera])
    assert stand.lamp_at[-1] == pytest.approx((base[0], base[1], base[2] + 1.3))
    be.set_command(0.5, 0.0, 0.0)
    for _ in range(5):
        be.step()
    moved = be.carrier.base_position(be.carrier.pose)
    assert moved[0] > base[0]
    be.render_many([camera])
    assert stand.lamp_at[-1] == pytest.approx((moved[0], moved[1], moved[2] + 1.3))
    assert be.describe()["run_lights"]["sha256"] == be.loaded_identity()["run_lights_sha256"]


def test_the_renderer_settings_are_read_back_with_what_was_asked(isaac_modules, tmp_path):
    stand = isaac_modules
    lit = tmp_path / "set_manifest.json"
    lit.write_text(json.dumps({**json.loads(stand.manifest.read_text()),
                               "render_settings": {"/rtx/sceneDb/ambientLightIntensity": 1.0}}))
    be = IsaacGo2Backend(area_manifest=str(lit))
    stand.settings["/rtx/post/histogram/minEV"] = 50.0                 # Kit's own, as shipped: read, never set
    stand.settings["/rtx/post/motionblur/enabled"] = True              # a setting the session dropped
    read = be.read_render_settings()
    assert isaac_backend.READ_BACK_SETTINGS[4:] == (
        "/rtx/post/histogram/whiteScale", "/rtx/post/histogram/tau", "/rtx/post/tonemap/op",
        "/rtx/post/tonemap/filmIso", "/rtx/post/tonemap/cameraShutter", "/rtx/post/tonemap/fNumber",
        "/rtx/post/tonemap/whitepoint")
    assert read["/rtx/post/tonemap/whitepoint"] == {"asked": None, "read": None}      # unknown to this session
    get = sys.modules["carb"].settings.get_settings.return_value.get
    get.side_effect = lambda key: (_ for _ in ()).throw(KeyError(key)) if "tonemap" in key else stand.settings.get(key)
    assert be.read_render_settings()["/rtx/post/tonemap/op"] == {"asked": None, "read": None}   # never a failure
    assert list(read) == [*isaac_backend.READ_BACK_SETTINGS, "/rtx/post/motionblur/enabled",
                          "/rtx/sceneDb/ambientLightIntensity"]
    assert read["/rtx/post/histogram/enabled"] == {"asked": True, "read": True}
    assert read["/rtx/post/histogram/minEV"] == {"asked": None, "read": 50.0}
    assert read["/rtx/post/histogram/useExposureClamping"] == {"asked": None, "read": None}
    assert read["/rtx/post/motionblur/enabled"] == {"asked": False, "read": True}
    assert read["/rtx/sceneDb/ambientLightIntensity"] == {"asked": 1.0, "read": 1.0}
    assert "/rtx/post/histogram/minEV" not in stand.of("render_setting") and stand.events.count("render_setting") == 3


# ------------------------------------------------------------------------------------------------- the identity
def _config():
    return SimConfig.from_dict({"rig": small_rig_document(), "executor": {"safety_enabled": False},
                                "odom_noise": {"enabled": False}})


def test_the_run_lights_are_in_the_runs_rules_only_when_the_scene_names_some(isaac_modules, tmp_path):
    from mapnav_eval.score.pairing import like_key
    stand = isaac_modules
    plain = BackendSim(IsaacGo2Backend(area_manifest=str(stand.manifest)), _config(), runs_root=None)._run_rules()
    lit = BackendSim(IsaacGo2Backend(area_manifest=_lit(stand, tmp_path)), _config(), runs_root=None)._run_rules()
    other = BackendSim(IsaacGo2Backend(area_manifest=_lit(stand, tmp_path, [RIG[0], {**RIG[1], "intensity": 1e5}])),
                       _config(), runs_root=None)._run_rules()
    assert "run_lights_sha256" not in plain and lit == {**plain, "run_lights_sha256": run_lights.run_lights_sha256(RIG)}
    assert other["run_lights_sha256"] != lit["run_lights_sha256"]
    keys = [like_key({"params": {"run_rules": rules, "scene": {"stage_sha256": "s" * 64, "backend": "isaac_go2"}}})
            for rules in (plain, lit, other)]
    assert keys[0] != keys[1] != keys[2] != keys[0]                    # never one condition
    assert keys[1] == like_key({"params": {"run_rules": dict(lit), "scene": {"stage_sha256": "s" * 64,
                                                                             "backend": "isaac_go2"}}})


# ------------------------------------------------------------------------------------------------- the probe's path
class _ProbeBackend(KinematicBackend):
    """A CPU body in place of the Isaac backend on the probe's own path: its pictures are black past x = 5 m (a room
    without light), and a start at y = 50 m stands nowhere (the spawn fails, so the probe saves its failed pictures)."""

    def __init__(self, area_manifest, cameras=(), weather=None):
        super().__init__(KinematicWorld())
        self.weather = weather
        for c in cameras:
            self.configure_camera(c)
        self.app_start_s = self.stage_setup_s = 0.0
        self.manifest = json.loads(open(area_manifest).read())

    def render(self, camera_id, rgb=True, depth=True):
        img = super().render(camera_id, rgb=rgb, depth=depth)
        if img.rgb is not None and self.x > 5.0:
            img.rgb[...] = 3
        return img

    def render_many(self, cameras, rgb=True, depth=True):
        return {c: self.render(c, rgb=rgb, depth=depth) for c in cameras}

    def reset(self, x, y, yaw_rad, z_ground=None):
        super().reset(x, y, yaw_rad, z_ground=z_ground)
        if y > 40.0:
            raise RuntimeError("stands nowhere")

    def read_render_settings(self):
        return {"/rtx/post/histogram/enabled": {"asked": True, "read": True}}

    def stage_lights(self):
        return {"SphereLight": 2}

    def _run_lights_record(self):
        return {"run_lights": {"lights": self.manifest.get("run_lights")}} if "run_lights" in self.manifest else {}

    def _weather_record(self):
        return {} if self.weather is None else {"weather": self.weather.record()}


def test_a_read_that_raises_still_writes_the_report(tmp_path, monkeypatch):
    class Raising(_ProbeBackend):
        def read_render_settings(self):
            raise RuntimeError("carb is gone")

        def stage_lights(self):
            raise KeyError("no stage")
    monkeypatch.setattr(isaac_backend, "IsaacGo2Backend", Raising)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"isaac_stage": "stage.usda"}))
    probe.main([str(man), str(tmp_path / "out"), "--start=0,0,0,0", "--walk", "0.5"])
    rep = json.loads((tmp_path / "out" / "probe.json").read_text())
    assert rep["render_settings_read"] == {"error": "RuntimeError: carb is gone"}
    assert rep["stage_lights"] == {"error": "KeyError: 'no stage'"} and rep["starts"][0]["dark"] is False


def test_the_probe_reports_each_starts_brightness_and_darkness_and_what_the_pictures_were_made_under(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(isaac_backend, "IsaacGo2Backend", _ProbeBackend)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"isaac_stage": "stage.usda", "run_lights": RIG}))
    out = tmp_path / "out"
    probe.main([str(man), str(out), "--start=0,0,0,0", "--start=8,0,0,0", "--start=0,50,0,0", "--walk", "0.5",
                "--frames"])
    rep = json.loads((out / "probe.json").read_text())
    lit, dark, failed = rep["starts"]
    cams = [c.camera_id for c in SimConfig().cameras]
    assert list(lit["brightness"]) == cams == list(dark["brightness"])
    assert all(v > 12 for v in lit["brightness"].values()) and lit["dark"] is False
    assert all(lit["brightness"][p["camera"]] != p["rgb_mean"] for p in lit["views"])   # luminance, not the mean
    assert set(dark["brightness"].values()) == {3.0} and dark["dark"] is True
    assert "error" in failed and "brightness" not in failed and failed["failed_dark"] is False
    assert sorted(failed["failed_brightness"]) == sorted(cams) and failed["failed_frames"] == sorted(cams)
    assert rep["render_settings_read"] == {"/rtx/post/histogram/enabled": {"asked": True, "read": True}}
    assert rep["stage_lights"] == {"SphereLight": 2} and rep["run_lights"] == {"lights": RIG}
    assert "1 of 3 starts dark" in capsys.readouterr().out
    man.write_text(json.dumps({"isaac_stage": "stage.usda"}))
    probe.main([str(man), str(tmp_path / "plain"), "--start=0,0,0,0", "--walk", "0.5"])        # no --frames: measured
    rep = json.loads((tmp_path / "plain" / "probe.json").read_text())
    assert rep["run_lights"] is None and rep["starts"][0]["dark"] is False and rep["starts"][0]["brightness"]
    assert rep["weather"] is None                                       # no weather rung: none


def test_no_scene_source_declares_run_lights():
    """No scene declares run lights today (the scenes' maintainers own their light; a run's light condition is to
    come): no scene source's code names the key (the prepared manifests of a BIM floor and rung, CARLA's and an
    NVIDIA environment's are checked in test_bim_probe_lights.py, test_bim_rungs.py, test_scenes.py and
    test_isaac_envs.py); only the probe, which reports them, does."""
    from pathlib import Path
    from mapnav_eval import scenes as sc
    here = Path(sc.__file__).parent
    texts = {p.name: p.read_text() for p in here.glob("*.py")}
    assert {"bim.py", "carla.py", "isaac_envs.py", "navverse.py", "grscenes.py", "vcplus.py"} <= set(texts)  # control
    assert sorted(n for n, t in texts.items() if "run_lights" in t or "RUN_LIGHTS" in t) == ["probe.py"]
