"""The run's type of input in mip_nav (O83): the env serves a token only when the type holds what it reads, a look keeps its views'
depth when the type holds depth, and the model's own look is the same in every type; each cell reads what MIP's own composition of it
passes, the default cell nothing (MIP's interpreter: failing without it, naming the fix); and the example tool reads a depth file."""
import json
import os
import struct
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from mip_nav.cli import TOOL_INPUT
from mapnav_toolkit.perception import DepthFrame
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.runtime import CameraCalibration
from mapnav_toolkit.testing.siblings import sibling

from mip_nav.env import TOKENS, TOOL_DATA_DIR
from mip_nav.trip import MIP_CODE, Rig, cell_tokens, cells, prompt_overrides, reads_of

from standin import needs_mip
from test_env import an_env

READS = sibling(__file__, "test_command_contract").READS     # another suite has a test_command_contract too

IDENTITY = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
CAMERAS = (("front_b000", 0.0), ("right_b090", 90.0))
W, H = 64, 32


def _calibration():
    return CameraCalibration(width=W, height=H, fx=32.0, fy=32.0, cx=32.0, cy=16.0, T_base_cam=IDENTITY, camera_height_m=1.2,
                             pitch_deg=0.0, yaw_offset_deg=0.0)


def _frame(camera, metres):
    return DepthFrame(camera_id=camera, calibration=_calibration(), depth_f32=struct.pack(f"<{W * H}f", *([metres] * (W * H))),
                      attitude_rp_deg=None, t_s=0.0)


class Executor:
    """The point controller's depth: only of the capture the robot stands at (``at``)."""

    def __init__(self):
        self.frames = {camera: _frame(camera, 2.5 + i) for i, (camera, _) in enumerate(CAMERAS)}
        self.at, self.asked = "o1", []

    def depth_frame(self, observation_id, camera_id):
        self.asked.append((observation_id, camera_id))
        return self.frames.get(camera_id) if observation_id == self.at else None


def a_look(tmp_path, tool_input, executor=None):
    """An env of a trip of this type of input, after one look of two views."""
    views = []
    for camera, bearing in CAMERAS:
        png = tmp_path / "looks" / "L1" / f"{camera}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (W, H), (90, 120, 150)).save(png)
        views.append({"view_id": camera, "bearing_deg": bearing, "image_path": str(png), "calibration": _calibration().to_dict()})
    look = SimpleNamespace(ok=True, value={"outcome": "captured", "observation_id": "o1", "views": views})
    env, trip = an_env(tmp_path, calls=SimpleNamespace(call=lambda request: look), tool_input=tool_input, executor=executor)
    env._actions.looks = 1
    env._actions.seen = SimpleNamespace(id="o1", frames=[SimpleNamespace(camera_id=camera) for camera, _ in CAMERAS])
    return env, env.look()


def test_an_rgb_run_hands_its_tools_the_pictures_and_never_asks_for_depth(tmp_path):
    executor = Executor()
    env, _ = a_look(tmp_path, "rgb", executor)
    served = env.inputs()
    assert set(served) == {"$map.path", "$odom.trace", "$look.views"} and executor.asked == []
    assert [view["label"] for view in served["$look.views"]] == ["ahead", "right"]
    assert all(view["path"].endswith(".jpg") for view in served["$look.views"])


def test_an_rgbd_run_hands_each_view_s_depth_kept_at_its_look_after_the_robot_moved(tmp_path):
    executor = Executor()
    env, _ = a_look(tmp_path, "rgbd", executor)
    assert executor.asked == [("o1", "front_b000"), ("o1", "right_b090")]
    executor.at = "o2"                                   # a step: the controller no longer holds the look's depth
    served = env.inputs()
    assert set(served) == {"$map.path", "$odom.trace", "$look.views", "$look.views_depth"}
    rows = served["$look.views_depth"]
    assert [row["label"] for row in rows] == ["ahead", "right"] and [row["view_id"] for row in rows] == ["front_b000", "right_b090"]
    for row, (camera, _) in zip(rows, CAMERAS):
        frame = executor.frames[camera]
        assert row["path"] == served["$look.views"][rows.index(row)]["path"] and row["rgb_path"].endswith(f"{camera}.png")
        assert row["depth_sha256"] == frame.sha256 and open(row["depth_path"], "rb").read() == frame.depth_f32
        assert row["depth_path"].startswith(str(tmp_path / TOOL_DATA_DIR)) and row["calibration"]["width"] == W
    assert env.inputs()["$look.views_depth"] == rows      # made once a look


def test_the_model_s_own_look_is_the_same_in_every_type(tmp_path):
    _, rgb = a_look(tmp_path / "rgb", "rgb")
    _, rgbd = a_look(tmp_path / "rgbd", "rgbd", Executor())
    assert rgb == rgbd and set(rgb) == {"look", "views"} and all(set(view) == {"label", "jpeg"} for view in rgb["views"])


def test_every_token_reads_what_some_type_holds_and_a_token_no_verb_serves_is_refused():
    assert set(TOKENS) == {"$value", "$map.path", "$odom.trace", "$look.views", "$look.views_depth"}
    assert TOOL_INPUT.values == ("rgb", "rgbd")                         # the spellings of what its tokens read (fw-16)
    assert reads_of("c", ["$value", "$look.views"]) == ("rgb",) and reads_of("c", ["$look.views_depth"]) == ("depth", "rgb")
    with pytest.raises(Refused, match=r"cell c passes \['\$look.points'\], which no verb serves"):
        reads_of("c", ["$look.points", "$look.views"])


def _mip():
    return needs_mip()                            # fails, never skips, without MIP's interpreter (standin.needs_mip)


def _env():
    """MIP's interpreter's environment, as trip.cell_tokens gives it: none of this checkout's import path."""
    return {**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}, "PYTHONDONTWRITEBYTECODE": "1"}


def test_each_cell_reads_what_mip_s_composition_of_it_passes_and_the_default_cell_nothing():
    _mip()
    assert {cell: reads_of(cell, cell_tokens(cell)) for cell in cells()} == {"map2world_minimal": (), **READS}


def test_the_table_read_is_the_one_mip_s_runner_composes_with_the_launch_facts():
    """tokens.py composes a cell as runner.compose_app does and resolves only its inside table; with the facts a trip fills at launch,
    compose_app resolves the whole of it, and the table is the same."""
    rig = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=1.2, camera="front_b000")
    facts = prompt_overrides(rig, longest_walk_m=20.0, arrival_m=3.0, start_pose=None, variant="map2world_u")
    script = ("import json, sys; from runner import compose_app; from mip.tools.map2world.tokens import SEAT, inside_table\n"
              "facts = json.loads(sys.argv[1])\n"
              "print(json.dumps({cell: [compose_app(cell, [*SEAT, *facts])['agent']['tools'].get('inside') or {}, inside_table(cell, [])]"
              " for cell in sys.argv[2:]}))")
    done = subprocess.run([_mip(), "-c", script, json.dumps(facts), *cells()], cwd=MIP_CODE, capture_output=True, text=True, timeout=300,
                          env=_env())
    assert done.returncode == 0, done.stderr[-2000:]
    tables = json.loads(done.stdout.splitlines()[-1])
    assert set(tables) == set(cells()) and all(whole == alone for whole, alone in tables.values())
    assert tables["map2world_free_depth"][1]["observe"][0]["pass"] == {"views": "$look.views_depth"}


def test_the_example_tool_reads_a_depth_file(tmp_path):
    frame = _frame("front_b000", 4.25)
    (tmp_path / "front.depth.f32").write_bytes(frame.depth_f32)
    views = [{"label": "ahead", "depth_path": str(tmp_path / "front.depth.f32"), "calibration": _calibration().to_dict()},
             {"label": "right", "depth_path": None, "calibration": _calibration().to_dict()}]
    script = ("import json, sys; sys.path.insert(0, 'mip/tools/map2world'); import example_outside_tool as tool\n"
              "print(tool.nearest(json.loads(sys.argv[1])))")
    done = subprocess.run([_mip(), "-c", script, json.dumps(views)], cwd=MIP_CODE, capture_output=True, text=True, timeout=120,
                          env=_env())
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "ahead: 4.2 m at its centre; right: no depth"
