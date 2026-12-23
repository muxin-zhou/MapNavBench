"""Camera rigs as data (``mapnav_eval.sim.rig``, ``mapnav.rig/1``): the strict loader and its schema file, the default
rig = today's cameras exactly (calibrations and renders as before rigs were data), the shipped examples, and any rig
built by the CPU backends in one step with each camera's own calibration. CPU only."""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from eval_support import rig_of
from mapnav_eval.sim import BackendSim, Pose2D, SimConfig
from mapnav_eval.sim.camera import (extrinsics_from_config, intrinsics_from_config, intrinsics_from_usd,
                                    usd_camera_attrs, usd_local_transform)
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld
from mapnav_eval.sim.rig import (RIGS_DIR, RigError, bearing_of, default_rig, from_document, load, rig_sha256,
                                 shipped)

SCHEMA_FILE = Path(__file__).resolve().parents[3] / "configs" / "schemas" / "rig" / "v1" / "rig.schema.json"
# The default rig's identity, and the sha256 of its four renders in the box world of ``_render_digest`` as computed by
# the code BEFORE rigs were data (params.rig_cameras(DEFAULT_CAMERA), commit ba760f5): the default rig renders exactly
# as today's cameras did.
DEFAULT_RIG_SHA256 = "6128d0e79ddae55445988bb7ff31b5751a5e6a0ba9939d6d54b367b74ff63188"
TODAY_RENDERS_SHA256 = "96a92e5db0034783c0c1915400251a2ce1d6ee47aad41763584e87622f96505a"


def cam(cid, **kw):
    out = {"id": cid, "width": 48, "height": 32, "height_m": 0.325, "mount": {"forward_m": 0.345}}
    if "intrinsics" not in kw:
        out["hfov_deg"] = 90.0
    out.update(kw)
    return out


def test_the_centre_rig_is_the_default_rigs_cameras_on_the_axis():
    centre, default = load("centre"), default_rig()
    assert centre.camera_ids == default.camera_ids and centre.bearings() == default.bearings()
    assert centre.summary() == default.summary() and centre.stop_camera.camera_id == default.stop_camera.camera_id
    for ours, theirs in zip(centre.document["cameras"], default.document["cameras"]):
        assert {k: v for k, v in ours.items() if k != "mount"} == {k: v for k, v in theirs.items() if k != "mount"}
        assert {k: v for k, v in ours["mount"].items() if k not in ("forward_m", "left_m")} == \
            {k: v for k, v in theirs["mount"].items() if k not in ("forward_m", "left_m")}
        assert (ours["mount"]["forward_m"], ours["mount"]["left_m"]) == (0.0, 0.0)
    assert centre.sha256 != default.sha256 and default.sha256 == DEFAULT_RIG_SHA256


def _render_digest(cameras) -> str:
    be = KinematicBackend(KinematicWorld([Box(3.0, 4.0, -1.0, 1.0, 0.0, 1.0), Box(-2.0, 2.0, 2.5, 3.0, 0.0, 0.6),
                                          Box(-4.0, -3.5, -2.0, 2.0, 0.0, 2.0), Box(-1.0, 1.0, -3.0, -2.5, 0.0, 1.2)]))
    be.reset(0.3, -0.2, math.radians(20.0))
    h = hashlib.sha256()
    for c in cameras:
        be.configure_camera(c)
        raw = be.render(c.camera_id)
        h.update(raw.rgb.tobytes())
        h.update(raw.depth.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ the default rig
def test_the_default_rig_is_todays_cameras_exactly():
    rig = default_rig()
    assert rig.name == "default" and rig.source == "rigs/default.json" and rig.sha256 == DEFAULT_RIG_SHA256
    assert rig.camera_ids == ("front_b000", "front_b090", "front_b180", "front_b270")
    assert rig.bearings() == {"front_b000": 0.0, "front_b090": 90.0, "front_b180": 180.0, "front_b270": 270.0}
    for c in rig.cameras:
        K = intrinsics_from_config(c)
        assert (K.width, K.height, K.cx, K.cy) == (1280, 720, 639.5, 359.5)
        assert (K.fx, K.fy) == pytest.approx((640.0, 640.0), abs=1e-9)
        E = extrinsics_from_config(c)
        assert E.camera_height_m == 0.325 and E.pitch_deg == 0.0
        assert (c.near_clip_m, c.far_clip_m, c.rgb, c.depth) == (0.02, 2000.0, True, True)
    # each camera on the ring the head mount (0.345 m ahead of the trunk origin) sweeps when the robot turns in place
    expect = {"front_b000": (0.345, 0.0, 0.0), "front_b090": (0.0, -0.345, -90.0), "front_b180": (-0.345, 0.0, -180.0),
              "front_b270": (0.0, 0.345, -270.0)}
    for c in rig.cameras:
        T = extrinsics_from_config(c).matrix()
        assert T[:3, 3] == pytest.approx([expect[c.camera_id][0], expect[c.camera_id][1], 0.325], abs=1e-12)
        assert extrinsics_from_config(c).yaw_offset_deg == expect[c.camera_id][2]
        b = math.radians(bearing_of(c))
        assert T[:3, 2] == pytest.approx([math.cos(b), -math.sin(b), 0.0], abs=1e-9)      # the optical axis
        assert usd_camera_attrs(c) == pytest.approx({"focalLength": 10.4775, "horizontalAperture": 20.955,
                                                     "verticalAperture": 20.955 * 720 / 1280})
        assert usd_local_transform(c)[3, :3] == pytest.approx([expect[c.camera_id][0], expect[c.camera_id][1], 0.0],
                                                              abs=1e-12)


def test_the_default_rig_renders_as_todays_cameras_did():
    assert _render_digest(default_rig().cameras) == TODAY_RENDERS_SHA256


# ------------------------------------------------------------------------------------------------ format and schema
def test_every_shipped_rig_loads_and_agrees_with_the_schema_file():
    import jsonschema
    schema = json.loads(SCHEMA_FILE.read_text())
    jsonschema.Draft7Validator.check_schema(schema)
    assert set(shipped()) >= {"default", "front_pair", "ring6_down"}
    for name in shipped():
        raw = json.loads((RIGS_DIR / f"{name}.json").read_text())
        if raw["schema"] == "mapnav.rig/1":              # a mapnav.rig/2 rig: its own schema file (test_sensors.py)
            assert list(jsonschema.Draft7Validator(schema).iter_errors(raw)) == [], name
        rig = load(name)
        assert rig.name == name and rig.sha256 == rig_sha256(rig.document)
        assert from_document(rig.as_dict()).sha256 == rig.sha256          # a recorded rig reads back
    pair, ring = load("front_pair"), load("ring6_down")
    assert pair.camera_ids == ("left_eye", "right_eye")
    assert intrinsics_from_config(pair.camera("right_eye")).K() == [[400.0, 0.0, 319.5], [0.0, 400.0, 239.5],
                                                                    [0.0, 0.0, 1.0]]
    assert len(ring.cameras) == 7 and ring.camera("down").pitch_deg == 60.0
    assert [round(bearing_of(c)) for c in ring.cameras] == [0, 60, 120, 180, 240, 300, 0]


MALFORMED = [
    ("unknown top key", lambda d: d.update(cameraz=[]), "unknown keys \\['cameraz'\\]"),
    ("unknown camera key", lambda d: d["cameras"][0].update(fov=90), "unknown keys \\['fov'\\]"),
    ("unknown mount key", lambda d: d["cameras"][0]["mount"].update(tilt_deg=3), "unknown keys \\['tilt_deg'\\]"),
    ("wrong schema", lambda d: d.update(schema="mapnav.rig/3"), "schema must be"),
    ("v2 schema on a v1 rig", lambda d: d.update(schema="mapnav.rig/2"), "unknown keys \\['cameras'\\]"),
    ("no cameras", lambda d: d.update(cameras=[]), "cameras must be a list"),
    ("repeated id", lambda d: d["cameras"].append(copy.deepcopy(d["cameras"][0])), "camera ids repeat"),
    ("id not a plain name", lambda d: d["cameras"][0].update(id="Front Cam"), "plain name"),
    ("the word all as an id", lambda d: d["cameras"][0].update(id="all"), "names every camera"),
    ("both hfov and intrinsics", lambda d: d["cameras"][0].update(intrinsics={"fx": 1, "fy": 1, "cx": 1, "cy": 1}),
     "exactly one of hfov_deg"),
    ("neither hfov nor intrinsics", lambda d: d["cameras"][0].pop("hfov_deg"), "exactly one of hfov_deg"),
    ("hfov too wide", lambda d: d["cameras"][0].update(hfov_deg=180.0), "hfov_deg"),
    ("missing height_m", lambda d: d["cameras"][0].pop("height_m"), "missing keys \\['height_m'\\]"),
    ("height_m a word", lambda d: d["cameras"][0].update(height_m="measured"), "height_m"),
    ("width not an int", lambda d: d["cameras"][0].update(width=64.0), "width must be a whole number"),
    ("width a bool", lambda d: d["cameras"][0].update(width=True), "width must be a whole number"),
    ("pitch past straight down", lambda d: d["cameras"][0]["mount"].update(pitch_deg=95.0), "pitch_deg"),
    ("mount a typo far away", lambda d: d["cameras"][0]["mount"].update(forward_m=34.5), "forward_m"),
    ("no rgb and no depth", lambda d: d["cameras"][0].update(rgb=False, depth=False), "rgb, depth or both"),
    ("far before near", lambda d: d["cameras"][0].update(near_clip_m=1.0, far_clip_m=0.5), "far_clip_m"),
    ("principal point outside", lambda d: d["cameras"][0].pop("hfov_deg") and None
     or d["cameras"][0].update(intrinsics={"fx": 50.0, "fy": 50.0, "cx": 60.0, "cy": 10.0}), "cx"),
    ("an id and the same id with a bearing", lambda d: d["cameras"].append(cam("cam_b090", mount={})) or
     d["cameras"][0].update(id="cam"), "could be named"),
]


@pytest.mark.parametrize("why, change, message", MALFORMED, ids=[m[0] for m in MALFORMED])
def test_a_malformed_rig_is_refused_and_the_schema_agrees(why, change, message):
    import jsonschema
    doc = {"schema": "mapnav.rig/1", "name": "t", "cameras": [cam("front")]}
    from_document(copy.deepcopy(doc))                                      # unmutated: accepted
    assert list(jsonschema.Draft7Validator(json.loads(SCHEMA_FILE.read_text())).iter_errors(doc)) == []
    change(doc)
    with pytest.raises(RigError, match=message):
        from_document(doc)
    loader_only = {"repeated id", "far before near", "principal point outside", "no rgb and no depth",
                   "an id and the same id with a bearing",            # the loader's checks beyond the schema, and
                   "width not an int"}                                # JSON Schema counts 64.0 as an integer
    if why not in loader_only:
        assert list(jsonschema.Draft7Validator(json.loads(SCHEMA_FILE.read_text())).iter_errors(doc)), why


def test_identity_and_files():
    doc = {"schema": "mapnav.rig/1", "name": "a", "description": "one", "cameras": [cam("front")]}
    explicit = copy.deepcopy(doc)
    explicit.update(name="b", description="two")
    explicit["cameras"][0].update(rgb=True, depth=True, near_clip_m=0.02, far_clip_m=2000.0)
    explicit["cameras"][0]["mount"].update(left_m=0.0, up_m=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0)
    assert from_document(doc).sha256 == from_document(explicit).sha256   # labels and defaults: one identity
    moved = copy.deepcopy(doc)
    moved["cameras"][0]["mount"]["forward_m"] = 0.3
    assert from_document(moved).sha256 != from_document(doc).sha256
    derived = copy.deepcopy(doc)
    derived["cameras"][0].update(height_m="derived", mount={"forward_m": 0.345, "up_m": 0.05})
    assert from_document(derived).cameras[0].height_m == pytest.approx(0.31 + 0.05)   # nominal trunk + up_m
    with pytest.raises(RigError, match="the recorded rig_sha256"):
        from_document({**from_document(doc).as_dict(), "rig_sha256": "0" * 64})
    with pytest.raises(RigError, match="no shipped rig 'nope'"):
        load("nope")


def test_a_rig_file_by_path(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps({"schema": "mapnav.rig/1", "name": "mine", "cameras": [cam("front")]}))
    assert load(str(path)).source == str(path) and load(str(path)).camera_ids == ("front",)
    path.write_text("{not json")
    with pytest.raises(RigError, match="is not JSON"):
        load(str(path))
    path.write_text(json.dumps({**load("default").as_dict()}))
    with pytest.raises(RigError, match="never written in a rig file"):
        load(str(path))
    with pytest.raises(RigError, match="rig file"):
        load(str(tmp_path / "absent.json"))


# ------------------------------------------------------------------------------------------------ built by the simulator
def test_a_custom_rig_renders_every_camera_in_one_step_with_its_own_calibration(tmp_path):
    """Cameras of different intrinsics and mounts (one rear, one pitched down and rolled, one with full pinhole
    intrinsics, one offset to the left): one frame each, in the rig's order, in one simulator step, each with its own
    calibration and its mount's bearing."""
    rig = rig_of([
        cam("ahead", width=64, height=36, hfov_deg=100.0),
        cam("rear", width=40, height=30, hfov_deg=60.0, mount={"forward_m": -0.3, "yaw_deg": 180.0}),
        cam("down", width=32, height=32, hfov_deg=90.0, height_m=0.375,
            mount={"forward_m": 0.345, "up_m": 0.05, "pitch_deg": 45.0, "roll_deg": 10.0}),
        cam("pinhole", width=50, height=40, intrinsics={"fx": 30.0, "fy": 35.0, "cx": 20.0, "cy": 22.0},
            mount={"forward_m": 0.2, "left_m": 0.1, "yaw_deg": 30.0}),
    ])
    sim = BackendSim(KinematicBackend(KinematicWorld([Box(2.0, 3.0, -1.0, 1.0, 0.0, 1.0)])), SimConfig(rig=rig),
                     runs_root=tmp_path)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    t0 = sim.sim_time()
    v = sim.capture_views()
    assert [f.camera_id for f in v.frames] == ["ahead", "rear", "down", "pinhole"]
    assert sim.sim_time() == t0 and len({f.t for f in v.frames}) == 1 and v.mode == "rig"
    assert [f.bearing_deg for f in v.frames] == [0.0, 180.0, 0.0, 330.0]
    assert [f.rgb.shape for f in v.frames] == [(36, 64, 3), (30, 40, 3), (32, 32, 3), (40, 50, 3)]
    assert [f.depth.shape for f in v.frames] == [(36, 64), (30, 40), (32, 32), (40, 50)]
    for f in v.frames:
        c = rig.camera(f.camera_id)
        assert f.intrinsics == intrinsics_from_config(c) and f.extrinsics == extrinsics_from_config(c)
    assert v.frames[3].intrinsics.K() == [[30.0, 0.0, 20.0], [0.0, 35.0, 22.0], [0.0, 0.0, 1.0]]
    rear = v.frames[1].extrinsics.matrix()
    assert rear[:3, 3] == pytest.approx([-0.3, 0.0, 0.325]) and rear[:3, 2] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-9)
    down = v.frames[2].extrinsics.matrix()
    assert down[2, 3] == pytest.approx(0.375)
    assert down[:3, 2] == pytest.approx([math.cos(math.radians(45)), 0.0, -math.sin(math.radians(45))], abs=1e-9)
    # rolled 10 deg after the 45 deg pitch: the image's right side down, so its x axis (right) turns toward the
    # pitched image's down axis, whose up component is -cos 45
    assert down[2, 0] == pytest.approx(-math.sin(math.radians(10.0)) * math.cos(math.radians(45.0)), abs=1e-9)
    assert v.frames[2].depth[16:, :].mean() < 1.0                         # the pitched camera sees the ground close
    pin = v.frames[3].extrinsics.matrix()
    assert pin[:3, 3] == pytest.approx([0.2, 0.1, 0.325])
    assert sim.camera_rig().keys() == {"ahead", "rear", "down", "pinhole"}
    run = json.loads((sim.run_dir / "run.json").read_text())
    assert run["sim_config"]["rig"]["rig_sha256"] == rig.sha256 and run["hardware"]["rig"] == "test"
    assert run["hardware"]["stop_camera"] == "ahead"


def test_a_frame_by_camera_and_the_walk_capture_default_to_the_rigs_first_camera(tmp_path):
    rig = rig_of([cam("left_eye", mount={"forward_m": 0.345, "left_m": 0.06}), cam("right_eye")])
    sim = BackendSim(KinematicBackend(), SimConfig(rig=rig))
    sim.reset(Pose2D(0, 0, 0), seed=1)
    assert sim.capture_frame().camera_id == "left_eye"
    assert sim.capture_frame("right_eye").camera_id == "right_eye"
    with pytest.raises(ValueError, match="unknown method camera"):
        sim.capture_frame("front_b000")
    sim.set_walk_capture(0.5)
    sim.walk(1.0)
    assert {f.camera_id for f in sim.drain_walk_frames()} == {"left_eye"}


def test_the_carrier_holds_every_camera_at_its_trunk_height():
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, executor_problems, load_config
    params = load_config(DEFAULT_CONFIG)["params"]
    for name in shipped():                                                # every shipped rig fits the point carrier
        assert executor_problems(params, SimConfig(rig=load(name))) == [], name
    bad = rig_of([cam("ok"), cam("high", height_m=0.5)])
    assert executor_problems(params, SimConfig(rig=bad)) == [
        "base_height_m 0.325 != camera high's 0.5 (height_m - mount_up_m)"]


def test_full_intrinsics_round_trip_through_the_usd_attributes():
    """The USD attributes of a camera with full intrinsics read back (``intrinsics_from_usd``) as its intrinsics; the
    sign of the aperture offsets on Isaac itself is checked by the Isaac rig trial (README, "Cameras")."""
    c = load("front_pair").camera("right_eye")
    import dataclasses
    c = dataclasses.replace(c, cx=300.0, cy=250.0, fy=420.0)
    a = usd_camera_attrs(c)
    K = intrinsics_from_usd(c.width, c.height, a["focalLength"], a["horizontalAperture"], a["verticalAperture"],
                            a["horizontalApertureOffset"], a["verticalApertureOffset"])
    assert np.allclose(K.K(), intrinsics_from_config(c).K(), atol=1e-9)
    centred = default_rig().cameras[0]
    assert "horizontalApertureOffset" not in usd_camera_attrs(centred)    # a centred pinhole: today's attributes


def test_a_simulator_config_names_a_rig_not_a_camera():
    with pytest.raises(ValueError, match="names its cameras as a rig"):
        SimConfig.from_dict({"camera": {"camera_id": "front"}})
    rig = rig_of([cam("solo")])
    assert SimConfig.from_dict({"rig": rig.as_dict()}).rig.sha256 == rig.sha256
    assert SimConfig.from_dict({}).rig.sha256 == DEFAULT_RIG_SHA256
