"""What a method's tools may read (O83, fw-16): no framework table. A harness's ``tool_input`` option offers the spellings of
the rig's data types its tools can read (rgb first and always held, "rgbd" the v1 spelling of rgb and depth), a run's value is the
spelling of what its tools read, a contract declares what it reads (``reads``, ``reads_option``) and the plan checks those data types
against the rig's method channels (``read_problems``); one producer a data kind (``tool_inputs.KINDS``)."""
import os

import pytest

from mapnav_agent import config
from mapnav_agent.config import (VALUE, Contract, Option, read_problems, tool_input_option,
                                 tool_input_problem, tool_input_reads, tool_input_value)
from mapnav_agent.tool_inputs import KINDS, look_rows
from mapnav_toolkit.perception import DepthFrame
from mapnav_toolkit.runtime import CameraCalibration

IDENTITY = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _calibration(width=4, height=2):
    return CameraCalibration(width=width, height=height, fx=2.0, fy=2.0, cx=2.0, cy=1.0, T_base_cam=IDENTITY, camera_height_m=1.2,
                             pitch_deg=0.0, yaw_offset_deg=0.0)


def _view(tmp_path, view_id="front_b000", width=4, height=2):
    picture = tmp_path / f"{view_id}.png"
    picture.write_bytes(b"png")
    return {"view_id": view_id, "bearing_deg": 0.0, "image_path": str(picture), "calibration": _calibration(width, height).to_dict()}


def _depth(width=4, height=2, value=2.5):
    import struct
    return DepthFrame(camera_id="front_b000", calibration=_calibration(width, height),
                      depth_f32=struct.pack(f"<{width * height}f", *([value] * (width * height))), attitude_rp_deg=None, t_s=0.0)


def test_a_run_s_value_is_the_spelling_of_what_its_tools_read():
    assert tool_input_problem("rgb", ()) is None                    # tools that read nothing: the default
    assert tool_input_problem("rgb", ("rgb",)) is None
    assert tool_input_problem("rgbd", ("rgb", "depth")) is None
    assert tool_input_problem("rgbd", ("depth",)) is None
    more = tool_input_problem("rgbd", ("rgb",))
    assert "holds more than its tools read" in more and more.endswith("its type is rgb")
    lacks = tool_input_problem("rgb", ("depth", "rgb"))
    assert "does not hold what its tools read" in lacks and "['depth', 'rgb']" in lacks and lacks.endswith("its type is rgbd")
    assert tool_input_problem("rgbd", ("points",)).endswith("its type is rgb+points")


def test_any_data_type_is_spelled_with_no_table():
    assert tool_input_value(()) == "rgb" and tool_input_value(("depth",)) == "rgbd"               # the v1 spellings
    assert tool_input_value(("normals", "depth")) == "rgb+depth+normals"
    assert tool_input_reads("rgbd") == ("rgb", "depth") and tool_input_reads("rgb+lidar") == ("rgb", "lidar")
    assert tool_input_problem("rgb+depth+normals", ("normals", "depth")) is None
    option = tool_input_option([("rgb",), ("rgb", "depth"), ("semantic_segmentation",)])
    assert option.values == ("rgb", "rgbd", "rgb+semantic_segmentation")


def test_the_option_offers_what_the_harness_s_tools_can_read_never_a_switch():
    option = tool_input_option([("rgb",), ("rgb", "depth")])
    assert (option.name, option.flag, option.reaches) == ("tool_input", "--tool-input", VALUE)
    assert option.values == ("rgb", "rgbd") and option.values[0] == config.DEFAULT_TOOL_INPUT
    assert option.argv("rgbd") == ["--tool-input", "rgbd"] and option.accepts("rgb") and not option.accepts("yes")
    assert "rgb: rgb; rgbd: rgb, depth" in option.help and "pictures are the same in every type" in option.help
    assert tool_input_option().values == ("rgb",)                          # tools that read nothing


def test_every_kind_the_v1_spellings_hold_has_its_producer():
    assert {kind for kinds in config.TOOL_INPUT_V1.values() for kind in kinds} | {config.DEFAULT_TOOL_INPUT} <= set(KINDS)


def _channels(cameras=("front", "rear"), depth=("front", "rear"), oracle=()):
    out = {}
    for cam in cameras:
        out[f"{cam}.rgb"] = {"sensor": cam, "kind": "camera", "privilege": "method"}
        if cam in depth:
            out[f"{cam}.depth"] = {"sensor": cam, "kind": "camera", "privilege": "method"}
        if cam in oracle:
            out[f"{cam}.semantic_segmentation"] = {"sensor": cam, "kind": "camera", "privilege": "oracle"}
    out["lidar0.ranges"] = {"sensor": "lidar0", "kind": "lidar", "privilege": "method"}
    return out


def test_the_plan_checks_a_harness_s_reads_against_the_rig_s_method_channels():
    cams = Option("navigator_cameras", "--nav-cameras", "its cameras", config.CAMERAS, (config.ALL_CAMERAS,), "any")
    assert read_problems(("rgb", "depth"), (cams,), {}, _channels()) == []
    [missing] = read_problems(("depth",), (cams,), {}, _channels(depth=("front",)))
    assert missing.startswith("SENSOR-READS: the harness reads 'depth' and camera 'rear' of the rig gives none")
    assert read_problems(("depth",), (cams,), {cams.name: "front"}, _channels(depth=("front",))) == []   # only its cameras
    [oracle] = read_problems(("semantic_segmentation",), (cams,), {}, _channels(cameras=("front",), oracle=("front",)))
    assert "front.semantic_segmentation is oracle-privileged; a method reads method channels only" in oracle
    assert read_problems((), (cams,), {}, _channels()) == []


def test_a_harness_reads_a_full_channel_name_of_any_sensor():
    """A read with a dot is one channel of the rig (``lidar0.ranges``), checked by name and privilege, whatever cameras
    a role is shown; a bare data type is still that channel of every camera shown."""
    cams = Option("navigator_cameras", "--nav-cameras", "its cameras", config.CAMERAS, (config.ALL_CAMERAS,), "any")
    assert read_problems(("rgb", "lidar0.ranges"), (cams,), {cams.name: "front"}, _channels()) == []
    [missing] = read_problems(("lidar1.points",), (cams,), {}, _channels())
    assert missing.startswith("SENSOR-READS: the harness reads 'lidar1.points' and the rig has no such channel")
    chans = {**_channels(), "lidar0.ranges": {"sensor": "lidar0", "kind": "lidar", "privilege": "oracle"}}
    [raised] = read_problems(("lidar0.ranges",), (cams,), {}, chans)
    assert "lidar0.ranges is oracle-privileged; a method reads method channels only" in raised
    assert tool_input_value(("lidar0.ranges",)) == "rgb+lidar0.ranges"
    assert tool_input_reads("rgb+lidar0.ranges") == ("rgb", "lidar0.ranges")


def test_a_contract_declares_its_reads_and_describe_prints_them():
    tool = tool_input_option([("rgb", "depth")])

    class B:
        pass
    base = dict(package="h", summary="s", settings=("U",), roles=(), budgets_class=B)
    plain = Contract(**base)
    assert plain.reads_in({}) == () and "reads" not in plain.describe() and "reads_option" not in plain.describe()
    c = Contract(**base, options=(tool,), reads=("rgb",), reads_option="tool_input")
    assert c.reads_in({}) == ("rgb",) and c.reads_in({"tool_input": "rgbd"}) == ("rgb", "depth")
    assert c.describe()["reads"] == ["rgb"] and c.describe()["reads_option"] == "tool_input"
    with pytest.raises(ValueError, match="reads_option 'tool_input' is none of its options"):
        Contract(**base, reads_option="tool_input")


def test_a_tool_is_handed_only_the_kinds_asked(tmp_path):
    view = _view(tmp_path)
    [row] = look_rows([view], ("rgb",), depth_of=lambda view_id: _depth(), folder=tmp_path / "in")
    assert set(row) == {"view_id", "bearing_deg", "calibration", "rgb_path"} and row["rgb_path"] == view["image_path"]
    assert row["calibration"]["width"] == 4 and row["calibration"]["fx"] == 2.0
    assert not (tmp_path / "in").exists()                          # nothing of depth was made


def test_depth_is_the_file_the_run_recorded_linked_not_written_again(tmp_path):
    frame = _depth()
    recorded = tmp_path / "ledger" / "sensors"
    recorded.mkdir(parents=True)
    kept = recorded / f"{frame.sha256}.depth.f32"
    kept.write_bytes(frame.depth_f32)
    [row] = look_rows([_view(tmp_path)], ("rgb", "depth"), depth_of={"front_b000": frame}.get, folder=tmp_path / "in",
                      recorded=recorded)
    assert row["depth_sha256"] == frame.sha256 and row["depth_path"] == str(tmp_path / "in" / kept.name)
    assert os.stat(row["depth_path"]).st_ino == os.stat(kept).st_ino
    [again] = look_rows([_view(tmp_path)], ("depth",), depth_of={"front_b000": frame}.get, folder=tmp_path / "in2")
    assert open(again["depth_path"], "rb").read() == frame.depth_f32      # no recorded file: the bytes themselves


def test_a_compressed_record_is_handed_on_raw_bit_for_bit(tmp_path):
    """J4: the ledger records depth compressed (``sensors/<sha256>.depth.npz``, ``mapnav_toolkit.depth_record``); a
    look's tool data hands the tool the raw float32 bytes of that record, checked against its key. A compressed record
    whose content is not its key is refused (control: the right one is accepted)."""
    from mapnav_toolkit import depth_record
    frame = _depth()
    recorded = tmp_path / "ledger" / "sensors"
    kept = depth_record.write(recorded, frame.depth_f32, frame.calibration.width, frame.calibration.height,
                              frame.sha256)
    [row] = look_rows([_view(tmp_path)], ("depth",), depth_of={"front_b000": frame}.get, folder=tmp_path / "in",
                      recorded=recorded)
    assert row["depth_path"] == str(tmp_path / "in" / f"{frame.sha256}.depth.f32")
    assert open(row["depth_path"], "rb").read() == frame.depth_f32 and row["depth_sha256"] == frame.sha256
    other = _depth(value=3.0)
    kept.write_bytes(depth_record.encode(other.depth_f32, other.calibration.width, other.calibration.height))
    with pytest.raises(ValueError, match="does not hold the depth"):
        look_rows([_view(tmp_path)], ("depth",), depth_of={"front_b000": frame}.get, folder=tmp_path / "in3",
                  recorded=recorded)


def test_a_recorded_folder_that_lacks_the_frame_is_refused_not_made_up(tmp_path):
    """Perception records each depth frame before anything reads it, so a frame missing from the recorded folder is a fault to see."""
    frame = _depth()
    recorded = tmp_path / "ledger" / "sensors"
    recorded.mkdir(parents=True)
    with pytest.raises(ValueError, match="was not recorded"):
        look_rows([_view(tmp_path)], ("depth",), depth_of={"front_b000": frame}.get, folder=tmp_path / "in", recorded=recorded)


def test_no_depth_kept_is_no_file_not_a_failure(tmp_path):
    [row] = look_rows([_view(tmp_path)], ("rgb", "depth"), folder=tmp_path / "in")
    assert row["depth_path"] is None and row["depth_sha256"] is None


def test_a_depth_of_another_size_than_its_picture_is_refused(tmp_path):
    with pytest.raises(ValueError, match="the depth of front_b000 is 2 x 1, its picture 4 x 2"):
        look_rows([_view(tmp_path)], ("depth",), depth_of=lambda view_id: _depth(width=2, height=1), folder=tmp_path / "in")


def test_a_kind_with_no_producer_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no producer of"):
        look_rows([_view(tmp_path)], ("points",), folder=tmp_path / "in")
