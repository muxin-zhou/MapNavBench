"""Sensors as declared channels (``mapnav.rig/2``, ``sim.sensors``, fw-16): the v2 loader and its schema file, the v1
adapter (today's rigs keep their identity), the payload on the wire, the privilege per channel (method over the
socket, oracle only with the oracle token, eval never), the kinematic world's planar lidar, the backends' sensor-kind
flags and Isaac's camera data types against a fake annotator registry. CPU only."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from mapnav_eval.sim import BackendSim, Pose2D, SimConfig, SimError, SimRefused, launch_server, rpc, wire
from mapnav_eval.sim import backends, sensors
from mapnav_eval.sim.api import EXTENDED_API, SENSOR_CALLS, Payload, method_view
from mapnav_eval.sim.capabilities import MISSING_CAPABILITY, SimRefusal
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld
from mapnav_eval.sim.rig import RIGS_DIR, RigError, from_document, load

SCHEMA_V2 = Path(__file__).resolve().parents[3] / "configs" / "schemas" / "rig" / "v2" / "rig.schema.json"


def camera(cid="front", channels=("rgb", "depth"), **kw):
    out = {"id": cid, "kind": "camera", "width": 32, "height": 16, "hfov_deg": 90.0, "height_m": 0.325,
           "mount": {}, "channels": list(channels)}
    out.update(kw)
    return out


def lidar(sid="lidar0", **kw):
    out = {"id": sid, "kind": "lidar", "channels": ["ranges", "points"], "rays": 8, "hfov_deg": 360.0,
           "max_range_m": 20.0}
    out.update(kw)
    return out


def rig2(*items, name="t"):
    return {"schema": "mapnav.rig/2", "name": name, "sensors": list(items)}


def test_a_v1_rig_reads_through_the_adapter_with_its_identity_unchanged():
    rig = load("default")
    assert rig.sha256 == "6128d0e79ddae55445988bb7ff31b5751a5e6a0ba9939d6d54b367b74ff63188"
    assert [s.kind for s in rig.sensors] == ["camera"] * 4
    assert list(rig.channels)[:2] == ["front_b000.rgb", "front_b000.depth"]
    ch = rig.channels["front_b090.depth"]
    assert (ch.dtype, ch.shape, ch.privilege, ch.frame_id) == ("float32", (720, 1280), "method", "front_b090")


def test_a_v2_rig_declares_channels_of_any_kind_and_reads_back():
    rig = from_document(rig2(camera(channels=["rgb", "depth", "semantic_segmentation"]), lidar(),
                             {"id": "imu0", "kind": "imu", "channels": ["ang_vel"]}))
    assert rig.camera_ids == ("front",) and rig.stop_camera.camera_id == "front"
    s = rig.channel_summary()
    assert list(s) == ["front.rgb", "front.depth", "front.semantic_segmentation", "lidar0.ranges", "lidar0.points",
                       "imu0.ang_vel"]
    assert s["front.rgb"]["shape"] == [16, 32, 3] and s["front.semantic_segmentation"]["privilege"] == "oracle"
    assert s["lidar0.points"]["shape"] == [8, 3] and s["imu0.ang_vel"]["rate_hz"] is None
    again = from_document(rig.as_dict())
    assert again.sha256 == rig.sha256 and again.channel_summary() == s
    raised = from_document(rig2(camera(channels=["rgb", "depth", "normals"], privilege={"normals": "eval"})))
    assert raised.channels["front.normals"].privilege == "eval"
    assert raised.sha256 != from_document(rig2(camera(channels=["rgb", "depth", "normals"]))).sha256


def test_the_shipped_v2_rig_agrees_with_its_schema_file():
    import jsonschema
    schema = json.loads(SCHEMA_V2.read_text())
    jsonschema.Draft7Validator.check_schema(schema)
    raw = json.loads((RIGS_DIR / "default_lidar.json").read_text())
    assert list(jsonschema.Draft7Validator(schema).iter_errors(raw)) == []
    rig = load("default_lidar")
    assert rig.cameras == load("default").cameras                     # the default rig's cameras, exactly
    assert sensors.kinds_needed(rig.sensors) == {"rgb", "depth", "lidar"}


MALFORMED = [
    ("unknown kind", lambda d: d["sensors"][0].update(kind="sonar"), "kind must be one of"),
    ("unknown camera data type", lambda d: d["sensors"][0]["channels"].append("thermal"), "a camera gives"),
    ("a camera without rgb or depth", lambda d: d["sensors"][0].update(channels=["normals"]), "rgb, depth or both"),
    ("a v1 rgb flag on a v2 camera", lambda d: d["sensors"][0].update(rgb=True), "unknown keys \\['rgb'\\]"),
    ("a lidar key a camera lacks", lambda d: d["sensors"][1].update(width=3), "unknown keys \\['width'\\]"),
    ("repeated sensor id", lambda d: d["sensors"][1].update(id="front"), "sensor ids repeat"),
    ("no camera", lambda d: d.update(sensors=[lidar()]), "at least one camera"),
    ("lowered privilege", lambda d: d["sensors"][0].update(channels=["rgb", "semantic_segmentation"],
                                                           privilege={"semantic_segmentation": "method"}),
     "never lower"),
    ("rgb or depth raised", lambda d: d["sensors"][0].update(privilege={"depth": "oracle"}),
     "a camera's rgb and depth are method channels"),
    ("privilege of a channel it lacks", lambda d: d["sensors"][0].update(privilege={"normals": "oracle"}),
     "privilege maps"),
    ("lidar range backwards", lambda d: d["sensors"][1].update(min_range_m=30.0), "max_range_m"),
    ("lidar rays zero", lambda d: d["sensors"][1].update(rays=0), "rays"),
    ("a rate no backend honours", lambda d: d["sensors"][1].update(rate_hz=10), "no backend reads a sensor at a rate"),
    ("cameras key in v2", lambda d: d.update(cameras=[]), "unknown keys \\['cameras'\\]"),
    ("an unknown schema", lambda d: d.update(schema="mapnav.rig/3"), "schema must be"),
]


@pytest.mark.parametrize("why, change, message", MALFORMED, ids=[m[0] for m in MALFORMED])
def test_a_malformed_v2_rig_is_refused_and_the_schema_agrees(why, change, message):
    import jsonschema
    validator = jsonschema.Draft7Validator(json.loads(SCHEMA_V2.read_text()))
    doc = rig2(camera(), lidar())
    from_document(copy.deepcopy(doc))
    assert list(validator.iter_errors(doc)) == []
    change(doc)
    with pytest.raises(RigError, match=message):
        from_document(doc)
    loader_only = {"repeated sensor id", "no camera", "lowered privilege", "privilege of a channel it lacks",
                   "rgb or depth raised",
                   "lidar range backwards", "a camera without rgb or depth"}
    if why not in loader_only:
        assert list(validator.iter_errors(doc)), why


def test_a_payload_crosses_the_wire_with_its_header():
    p = Payload(channel="lidar0.ranges", kind="lidar", dtype="float32", shape=(4,), frame_id="lidar0", t_sim=1.5,
                data=np.arange(4, dtype=np.float32))
    a, b = __import__("socket").socketpair()
    with a, b:
        rpc.send(a, wire.payload_out(p))
        back = wire.payload_in(rpc.recv(b))
    assert back.meta() == p.meta() and np.array_equal(back.data, p.data)
    seg = np.ones((2, 2), np.uint32)                                   # segmentation ids are uint32 on the wire
    assert wire.payload_in({**wire.payload_out(p), "dtype": "uint32", "shape": [2, 2], "data": seg}).data.dtype == np.uint32
    with pytest.raises(ValueError, match="the header says float32 \\[5\\]"):
        wire.payload_in({**wire.payload_out(p), "shape": [5]})


def _sim(tmp_path, rig_doc, boxes=(Box(2.0, 3.0, -5.0, 5.0, 0.0, 1.0),)):
    sim = BackendSim(KinematicBackend(KinematicWorld(list(boxes))), SimConfig(rig=from_document(rig_doc)),
                     runs_root=tmp_path)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    return sim


def test_the_kinematic_lidar_casts_against_the_boxes(tmp_path):
    sim = _sim(tmp_path, rig2(camera(), lidar(rays=4, hfov_deg=360.0, mount={"forward_m": 0.5})))
    ranges, points = sim.read_channels(["lidar0.ranges", "lidar0.points"])
    assert [p.channel for p in (ranges, points)] == ["lidar0.ranges", "lidar0.points"]
    assert (ranges.kind, ranges.dtype, ranges.shape, ranges.frame_id) == ("lidar", "float32", (4,), "lidar0")
    # rays at -135, -45, 45, 135 deg from the axis: the box face at x = 2 is 1.5 m ahead of the sensor
    assert ranges.data[1] == pytest.approx(1.5 / math.cos(math.radians(45)), rel=1e-5)
    assert ranges.data[2] == pytest.approx(ranges.data[1]) and np.isinf(ranges.data[[0, 3]]).all()
    assert points.data[1] == pytest.approx([1.5, -1.5, 0.0], abs=1e-5) and np.isnan(points.data[0]).all()
    assert any(r["op"] == "read_channels" and r["privilege"] == "method" for r in sim.run_log())


def test_the_kinematic_lidar_turns_with_the_robot_and_its_mount_and_clamps_its_range(tmp_path):
    """The robot faces +y (yaw 90) and the lidar's mount turns it 90 more, so its one ray runs along -x from its mount
    0.5 m ahead of the trunk: the wall at x = -2 is 2 m away; the same ray with a 1.5 m range returns nothing."""
    wall = Box(-3.0, -2.0, -5.0, 5.0, 0.0, 1.0)
    level = {"forward_m": 0.5, "yaw_deg": 90.0}
    sim = BackendSim(KinematicBackend(KinematicWorld([wall])), SimConfig(rig=from_document(rig2(
        camera(), lidar(channels=["ranges"], rays=1, hfov_deg=1.0, mount=level),
        lidar("short", channels=["ranges"], rays=1, hfov_deg=1.0, max_range_m=1.5, mount=level)))),
        runs_root=tmp_path)
    sim.reset(Pose2D(0, 0, 90.0), seed=1)
    far, short = sim.read_channels(["lidar0.ranges", "short.ranges"])
    assert far.data[0] == pytest.approx(2.0, rel=1e-5) and np.isinf(short.data[0])


def test_a_tilted_lidar_is_refused_by_the_planar_caster(tmp_path):
    sim = _sim(tmp_path, rig2(camera(), lidar(mount={"pitch_deg": 10.0})))
    with pytest.raises(SimRefusal) as e:
        sim.read_channels(["lidar0.ranges"])
    assert e.value.code == "SENSOR-MOUNT" and "casts level rays" in e.value.problem


def test_read_channels_serves_a_cameras_rgb_and_depth_as_a_recorded_frame(tmp_path):
    """A camera read through read_channels is a frame of the trace like a capture: its run-log frame and the eval-side
    truth event with its rgb_sha256 (what the picture check attributes a model's picture to), and every read an
    eval-side channel_read event with its privilege and each payload's content sha256."""
    import hashlib
    from mapnav_eval.sim.backend_sim import rgb_sha256
    sim = _sim(tmp_path, rig2(camera()))
    rgb, depth = sim.read_channels(["front.rgb", "front.depth"])
    frame = sim.capture_frame("front")
    assert np.array_equal(rgb.data, frame.rgb) and np.array_equal(depth.data, frame.depth)
    assert (rgb.dtype, rgb.shape, depth.dtype, depth.shape) == ("uint8", (16, 32, 3), "float32", (16, 32))
    events = sim._eval_truth()["events"]
    frames = [e for e in events if e["event"] == "frame"]
    assert [f["index"] for f in frames] == [0, 1] and frames[0]["rgb_sha256"] == rgb_sha256(rgb.data) is not None
    assert [r["op"] for r in sim.run_log() if r["op"] in ("frame", "read_channels")] == ["frame", "read_channels",
                                                                                          "frame"]
    [read] = [e for e in events if e["event"] == "channel_read"]
    assert read["privilege"] == "method" and [c["channel"] for c in read["channels"]] == ["front.rgb", "front.depth"]
    assert read["channels"][0] == {"channel": "front.rgb", "privilege": "method", "frame_index": 0,
                                   "sha256": hashlib.sha256(rgb.data.tobytes()).hexdigest()}


def test_the_truth_dump_keeps_each_channel_read_on_the_eval_side(tmp_path):
    from mapnav_eval.score import EvalChannel
    sim = _sim(tmp_path, rig2(camera(), lidar()))
    assert "channel_reads" not in json.loads(EvalChannel(sim).dump_truth(tmp_path / "t0", episode={})[1].read_text())
    sim.read_channels(["lidar0.ranges"])
    doc = json.loads(EvalChannel(sim).dump_truth(tmp_path / "t1", episode={})[1].read_text())
    [read] = doc["channel_reads"]
    assert read["privilege"] == "method" and read["channels"][0]["channel"] == "lidar0.ranges"
    assert read["channels"][0]["frame_index"] is None and len(read["channels"][0]["sha256"]) == 64


def test_a_method_view_holds_read_channels_at_the_methods_privilege_only(tmp_path):
    sim = _sim(tmp_path, rig2(camera(channels=["rgb", "depth", "semantic_segmentation"]), lidar()))
    view = method_view(sim, EXTENDED_API + SENSOR_CALLS)
    (ranges,) = view.read_channels(["lidar0.ranges"])
    assert ranges.shape == (8,)
    with pytest.raises(TypeError):
        view.read_channels(["front.semantic_segmentation"], privilege="oracle")   # no privilege to pass
    with pytest.raises(SimRefusal, match="oracle-privileged and the reader is method"):
        view.read_channels(["front.semantic_segmentation"])
    assert not hasattr(method_view(sim, EXTENDED_API), "read_channels")


def test_the_schema_file_lists_each_kinds_channels():
    schema = json.loads(SCHEMA_V2.read_text())
    for kind, spec in sensors.KINDS.items():
        enum = schema["definitions"][kind]["properties"]["channels"]["items"]["enum"]
        assert sorted(enum) == sorted(spec.channels), kind


def test_privilege_decides_who_reads_a_channel(tmp_path):
    sim = _sim(tmp_path, rig2(camera(channels=["rgb", "depth", "normals", "semantic_segmentation"],
                                     privilege={"normals": "eval"})))
    with pytest.raises(SimRefusal) as e:
        sim.read_channels(["front.semantic_segmentation"])
    assert e.value.code == sensors.PRIVILEGE_REFUSED and "oracle-privileged and the reader is method" in e.value.problem
    for who in (sim.read_channels, sim._oracle_read_channels):        # eval: never on the socket, oracle token or not
        with pytest.raises(SimRefusal) as e:
            who(["front.normals"])
        assert e.value.code == sensors.PRIVILEGE_REFUSED and "never crosses the simulator socket" in e.value.problem
    with pytest.raises(SimRefusal) as e:
        sim.read_channels(["front.motion_vectors"])
    assert e.value.code == sensors.UNKNOWN_CHANNEL
    # the oracle's privilege passes the check; the CPU world renders no segmentation, which is refused by name
    with pytest.raises(SimRefusal) as e:
        sim._oracle_read_channels(["front.semantic_segmentation"])
    assert e.value.code == "SENSOR-BACKEND" and "'front.semantic_segmentation'" in e.value.problem


def test_the_backends_flags_name_the_sensor_kinds_measured_on_each_body():
    from mapnav_eval.sim import followers, server
    rig = load("default_lidar")
    follower = followers.FollowerConfig.from_args(None, None, False)
    assert server.check_capabilities(backends.get("kinematic"), "go2", follower, None, rig=rig) is None
    for backend, body in (("kinematic", "point"), ("isaac51", "go2")):
        with pytest.raises(SimRefusal) as e:
            server.check_capabilities(backends.get(backend), body, follower, None, rig=rig)
        assert e.value.code == MISSING_CAPABILITY and "needs sensor_kinds ['lidar']" in e.value.problem
    for backend in ("kinematic", "isaac51"):
        assert server.check_capabilities(backends.get(backend), "go2", follower, None, rig=load("default")) is None


def _world_args(tmp_path, rig_doc, oracle=False):
    w = tmp_path / "world.json"
    w.write_text(json.dumps({"boxes": [{"xmin": 5, "xmax": 6, "ymin": -3, "ymax": 3, "zmin": 0, "zmax": 2}]}))
    st = tmp_path / "starts.json"
    st.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"rig": from_document(rig_doc).as_dict()}))
    return ["--backend", "kinematic", "--kinematic-world", str(w), "--start-table", str(st), "--config", str(cfg),
            "--runs-root", str(tmp_path / "runs")]


def test_channels_over_the_socket_by_privilege(tmp_path):
    doc = rig2(camera(), lidar(rays=16, privilege={"points": "oracle"}),
               lidar("lidar1", channels=["ranges"], privilege={"ranges": "eval"}))
    h = launch_server(_world_args(tmp_path, doc), python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=60, enable_oracle=True)
    try:
        c = h.client()
        c.reset("s0", seed=1, run_id="ch1")
        (ranges,) = c.read_channels(["lidar0.ranges"])
        assert ranges.shape == (16,) and ranges.data.dtype == np.float32
        assert ranges.data.min() == pytest.approx(5.0 / math.cos(math.radians(11.25)), rel=1e-5)   # rays at +-11.25
        with pytest.raises(SimError, match="SENSOR-PRIVILEGE.*oracle-privileged and the reader is method"):
            c.read_channels(["lidar0.points"])
        with pytest.raises(SimError, match="oracle method without"):
            c._c.call("oracle_read_channels", channels=["lidar0.points"])   # the method side holds no oracle token
        (points,) = h.oracle_read_channels(["lidar0.points"])               # a labelled oracle row's token
        assert points.shape == (16, 3)
        with pytest.raises(SimError, match="SENSOR-PRIVILEGE.*never crosses"):
            h.oracle_read_channels(["lidar1.ranges"])                       # eval: not even with the token
        log = c.run_log()
        assert [r["privilege"] for r in log if r["op"] == "read_channels"] == ["method", "oracle"]
        c.close()
    finally:
        assert h.stop(30) == 0


def test_a_server_refuses_a_rig_its_backend_cannot_render(tmp_path):
    args = _world_args(tmp_path, rig2(camera(), lidar())) + ["--body", "point"]
    with pytest.raises(SimRefused):
        launch_server(args, python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"),
                      ready_timeout_s=60)
    assert "SIM-CAPABILITY: the rig 't' needs sensor_kinds ['lidar'], which backend 'kinematic (body point)' lacks" in (
        tmp_path / "srv.log").read_text()


class FakeAnnotator:
    def __init__(self, name, data):
        self.name, self.data, self.attached, self.detached = name, data, [], False

    def attach(self, products):
        self.attached += products

    def get_data(self):
        return self.data

    def detach(self):
        self.detached = True


class FakeRegistry:
    def __init__(self, h=2, w=3):
        self.made = {}
        self.outputs = {
            "rgb": np.full((h, w, 4), 7, np.uint8),
            "distance_to_image_plane": np.full((h, w, 1), 2.5, np.float32),
            "normals": np.ones((h, w, 4), np.float32),
            "semantic_segmentation": {"data": np.full((h, w), 3, np.uint32), "info": {"idToLabels": {"3": "wall"}}},
            "instance_id_segmentation_fast": {"data": np.full((h, w), 9, np.uint32), "info": {}},
        }

    def get_annotator(self, name):
        self.made[name] = FakeAnnotator(name, self.outputs[name])
        return self.made[name]


def test_isaac_shares_a_cameras_own_annotators_and_detaches_only_its_own():
    from mapnav_eval.sim.isaac import sensors as isaac_sensors
    reg = FakeRegistry()
    rgb = FakeAnnotator("rgb", reg.outputs["rgb"])
    anns = isaac_sensors.CameraAnnotators(reg, "rp0", ["rgba", "semantic_segmentation"], shared={"rgb": rgb,
                                                                                                "x": None})
    assert sorted(reg.made) == ["semantic_segmentation"] and anns.read()["rgba"].shape == (2, 3, 4)
    anns.detach()
    assert reg.made["semantic_segmentation"].detached and not rgb.detached


def test_isaac_attaches_a_cameras_other_data_types_with_the_camera_and_reads_them_with_its_frame(isaac_modules):
    from mapnav_eval.sim.isaac.backend import IsaacGo2Backend
    rig = from_document(rig2(camera(channels=["rgb", "depth", "semantic_segmentation"])))
    be = IsaacGo2Backend(area_manifest=str(isaac_modules.manifest), cameras=rig.cameras, sensors=rig.sensors)
    extra = be._cams["front"]["extra"]
    assert extra is not None and [a.kind for a in extra._own] == ["semantic_segmentation"]   # rgb, depth not twice
    isaac_modules.depth_m = 3.0                       # the stand's annotators all read its depth: a finite one
    raw = be.render_many(["front"])["front"]
    assert raw.render_stamp["ok"] and raw.extra["semantic_segmentation"].dtype == np.uint32
    assert raw.extra["semantic_segmentation"].shape == (16, 32)
    plain = IsaacGo2Backend(area_manifest=str(isaac_modules.manifest), cameras=rig.cameras)
    assert plain._cams["front"]["extra"] is None and plain.render_many(["front"])["front"].extra is None


def test_isaac_camera_data_types_map_to_annotators_and_convert():
    from mapnav_eval.sim.isaac import sensors as isaac_sensors
    reg = FakeRegistry()
    anns = isaac_sensors.CameraAnnotators(reg, "rp0", ["rgb", "rgba", "depth", "normals", "semantic_segmentation",
                                                       "instance_id_segmentation_fast"])
    assert sorted(reg.made) == ["distance_to_image_plane", "instance_id_segmentation_fast", "normals", "rgb",
                                "semantic_segmentation"]                 # rgb and rgba share one annotator
    assert all(a.attached == ["rp0"] for a in reg.made.values())
    got = anns.read()
    for dt, arr in got.items():
        ct = sensors.KINDS["camera"].channels[dt]
        assert arr.dtype.name == ct.dtype and arr.shape == tuple({"H": 2, "W": 3}.get(d, d) for d in ct.shape), dt
    assert got["rgb"].shape == (2, 3, 3) and got["depth"][0, 0] == 2.5 and got["semantic_segmentation"][0, 0] == 3
    assert got["instance_id_segmentation_fast"].dtype == np.int32
    anns.detach()
    assert all(a.detached for a in reg.made.values())
    with pytest.raises(ValueError, match="not H x W x >= 3"):
        isaac_sensors.convert("normals", np.zeros((2, 3), np.float32))
    every = set(sensors.KINDS["camera"].channels)
    assert {isaac_sensors.annotator_of(dt) for dt in every} <= {"rgb", "distance_to_image_plane", "distance_to_camera",
                                                                 "normals", "motion_vectors", "semantic_segmentation",
                                                                 "instance_segmentation_fast",
                                                                 "instance_id_segmentation_fast"}


def test_a_plugin_registers_a_kind_and_a_bad_one_is_refused(monkeypatch):
    monkeypatch.setattr(sensors, "KINDS", dict(sensors.KINDS))
    sensors.register_kind(sensors.SensorKind("sonar", {"range": sensors.ChannelType("float32", (1,))},
                                             lambda raw, where: {}))
    rig = from_document(rig2(camera(), {"id": "s0", "kind": "sonar", "channels": ["range"]}))
    assert rig.channels["s0.range"].shape == (1,)
    with pytest.raises(ValueError, match="name is taken"):
        sensors.register_kind(sensors.KINDS["sonar"])
    with pytest.raises(ValueError, match="a dtype the wire takes"):
        sensors.register_kind(sensors.SensorKind("bad", {"x": sensors.ChannelType("complex64", (1,))},
                                                 lambda raw, where: {}))
