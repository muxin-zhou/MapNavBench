"""Cameras per role (rigs are data, owner request 2026-10-22): the camera option a harness declares for each role that
is shown pictures (``config.camera_option``: "all" or a list of the rig's camera ids, and what the role needs), its
check against a run's rig (``camera_problems``, the runner's preflight), its free value through the command, the
configuration and its schema, the views a role keeps (``memory.select_views``, ``store_views``) and the one direction
label every harness uses (``memory.direction_of``)."""
import argparse
import dataclasses
from types import SimpleNamespace

import pytest

from mapnav_agent import harness_config as hc
from mapnav_agent.command import _add_option_flags, check_options
from mapnav_agent.config import (ALL_CAMERAS, CAMERAS, Contract, Option, Role, camera_option, camera_problems,
                                 camera_selection)
from mapnav_agent.memory import (View, camera_of_view, direction_of, nearest_direction, select_frames, select_views,
                                 store_views, view_direction)
from mapnav_toolkit.refusal import Refused

NAV = Role("navigator", "nav", "the navigator", effort="xhigh", sees=("rgb:*",))
CHECK = Role("step_check", "step-check", "the check", model="jev-1.14.0", sees=("rgb:*",))


@dataclasses.dataclass
class Budgets:
    max_steps: int = 10


CONTRACT = Contract(package="toy", summary="a toy", settings=("U",), budgets_class=Budgets, pending_kinds=("ask",),
                    roles=(NAV, CHECK), options=(camera_option(NAV), camera_option(CHECK, "four_directions")))
RING4 = {"front_b000": {"bearing_deg": 0.0, "pitch_deg": 0.0}, "front_b090": {"bearing_deg": 90.0, "pitch_deg": 0.0},
         "front_b180": {"bearing_deg": 180.0, "pitch_deg": 0.0}, "front_b270": {"bearing_deg": 270.0, "pitch_deg": 0.0}}
RING6 = {f"r{b}": {"bearing_deg": float(b), "pitch_deg": 0.0} for b in range(0, 360, 60)}


def test_a_camera_option_is_declared_by_its_role():
    option = camera_option(NAV)
    assert (option.name, option.flag, option.reaches, option.values, option.needs) == \
        ("navigator_cameras", "--nav-cameras", CAMERAS, (ALL_CAMERAS,), "any")
    assert option.as_dict()["needs"] == "any" and Option.from_dict(option.as_dict()) == option
    assert "needs" not in Option("mode", "--mode", "a mode", values=("a", "b")).as_dict()   # other options unchanged
    for bad in (dict(values=("front",)), dict(needs="everything"), dict(needs=None)):
        with pytest.raises(ValueError, match="camera option"):
            dataclasses.replace(option, **bad)
    with pytest.raises(ValueError, match="camera option"):
        Option("mode", "--mode", "a mode", values=("a",), needs="any")


@pytest.mark.parametrize("value, chosen", [("all", None), ("front_b000", ("front_b000",)), ("a,b_2", ("a", "b_2")),
                                           ("", False), ("a,", False), ("a,a", False), ("Front", False),
                                           ("a b", False), ("all,a", False)])
def test_a_camera_value_is_all_or_distinct_ids(value, chosen):
    assert camera_selection(value) == chosen
    assert camera_option(NAV).accepts(value) == (chosen is not False)


def test_the_command_parses_a_camera_option_into_its_name():
    parser = argparse.ArgumentParser()
    _add_option_flags(parser, CONTRACT.options)
    args = parser.parse_args(["--nav-cameras", "front_b000,front_b180"])
    assert args.navigator_cameras == "front_b000,front_b180" and args.step_check_cameras == "all"
    with pytest.raises(SystemExit):
        parser.parse_args(["--nav-cameras", "a,a"])
    assert check_options(CONTRACT, {"navigator_cameras": "x,y"}) == {"navigator_cameras": "x,y",
                                                                      "step_check_cameras": "all"}
    with pytest.raises(Refused, match="or a comma-separated list of distinct camera ids"):
        check_options(CONTRACT, {"navigator_cameras": "x,x"})


def test_the_configuration_takes_a_camera_list_and_its_schema_says_so():
    contract, budgets = CONTRACT.describe(), {"max_steps": 10}
    config, _ = hc.resolve(contract, budgets, flags={"schema": hc.SCHEMA, "harness": "toy",
                                                     "options": {"navigator_cameras": "front_b000"}})
    assert config["options"] == {"navigator_cameras": "front_b000", "step_check_cameras": "all"}
    with pytest.raises(hc.ConfigError, match="navigator_cameras"):
        hc.resolve(contract, budgets, flags={"schema": hc.SCHEMA, "harness": "toy",
                                             "options": {"navigator_cameras": "Front Cam"}})
    import jsonschema
    prop = hc.harness_schema(contract, budgets)["properties"]["options"]["properties"]["navigator_cameras"]
    assert jsonschema.Draft7Validator(prop).is_valid("front_b000,front_b090")
    assert not jsonschema.Draft7Validator(prop).is_valid("Front Cam")


def test_the_check_against_a_rig():
    values = {"navigator_cameras": "all", "step_check_cameras": "all"}
    assert camera_problems(CONTRACT.options, values, RING4) == []         # today's rig serves today's choice
    six = camera_problems(CONTRACT.options, values, RING6)
    assert len(six) == 1 and "r60, r120 all look right" in six[0] and "r240, r300 all look left" in six[0]
    assert camera_problems(CONTRACT.options, {**values, "step_check_cameras": "r0,r60,r180,r240"}, RING6) == []
    pair = {"left": {"bearing_deg": 0.0}, "right": {"bearing_deg": 0.0}}
    words = camera_problems(CONTRACT.options, values, pair)[0]
    assert "left, right all look ahead" in words and "none looks right, behind, left" in words
    assert camera_problems(CONTRACT.options, {**values, "navigator_cameras": "front_b000,nope"}, RING4) == [
        "option navigator_cameras: the rig has no camera ['nope'] (its cameras: "
        "['front_b000', 'front_b090', 'front_b180', 'front_b270'])"]


@pytest.mark.parametrize("bearing, pitch, words", [(0.0, 0.0, "ahead"), (90.0, 0.0, "right"), (180.0, 0.0, "behind"),
                                                   (270.0, 0.0, "left"), (-90.0, 0.0, "left"), (0.4, 0.0, "ahead"),
                                                   (60.0, 0.0, "60° right of ahead"),
                                                   (300.0, 0.0, "60° left of ahead"),
                                                   (-120.0, 0.0, "120° left of ahead"),
                                                   (0.0, 60.0, "ahead, 60° down"), (90.0, -10.0, "right, 10° up")])
def test_one_direction_label(bearing, pitch, words):
    assert direction_of(bearing, pitch) == words


def test_the_nearest_direction_and_a_views_label():
    assert [nearest_direction(b) for b in (0, 44, 46, 134, 180, 226, 300, -90)] == \
        ["ahead", "ahead", "right", "right", "behind", "left", "left", "left"]
    view = View("down_b000", 0.0, "x.png", {"pitch_deg": 45.0})
    assert view_direction(view) == "ahead, 45° down"


def views(*ids):
    return tuple(View(i, 0.0, f"{i}.png", {}) for i in ids)


def test_a_role_keeps_its_cameras_views():
    stored = views("front_b000", "front_b090", "left_eye_b000", "right_eye_b000")
    assert select_views(stored, None) == stored
    assert [v.view_id for v in select_views(stored, ("right_eye", "front_b000"))] == ["front_b000", "right_eye_b000"]
    with pytest.raises(ValueError, match="cameras \\['nope'\\] are not in the capture"):
        select_views(stored, ("nope",))
    assert camera_of_view("left_eye_b000", ["left_eye"]) == "left_eye" and camera_of_view("front_b000", ["back"]) \
        is None
    assert camera_of_view("front_b000", ["front_b000"]) == "front_b000"    # a suffixed id is the camera's own
    assert camera_of_view("front_b000_b000", ["front_b000"]) is None       # never suffixed twice (view_id_for)


def test_store_views_keeps_only_the_cameras_given(tmp_path):
    from mapnav_toolkit.runtime import CameraCalibration
    cal = CameraCalibration(width=4, height=4, fx=2.0, fy=2.0, cx=1.5, cy=1.5, T_base_cam=tuple(
        tuple(float(i == j) for j in range(4)) for i in range(4)), camera_height_m=0.3, pitch_deg=0.0,
        yaw_offset_deg=0.0)
    frames = [SimpleNamespace(camera_id=c, bearing_deg=b, rgb_png=b"png", calibration=cal)
              for c, b in (("a", 0.0), ("b", 90.0), ("c", 180.0))]
    obs = SimpleNamespace(frames=frames)
    assert [v.view_id for v in store_views(obs, tmp_path / "all")] == ["a_b000", "b_b090", "c_b180"]
    assert [v.view_id for v in store_views(obs, tmp_path / "two", ("c", "a"))] == ["a_b000", "c_b180"]
    assert not (tmp_path / "two" / "b_b090.png").exists()
    with pytest.raises(ValueError, match="not in the capture"):
        select_frames(frames, ("z",))


def test_a_static_text_names_the_roles_cameras_from_a_capture():
    """frame_directions gives the labels of the cameras a role is shown, in the capture's order (pitch included);
    directions_words makes the static texts' phrase; the default rig's is today's wording."""
    from mapnav_agent.memory import DEFAULT_VIEW_DIRECTIONS, frame_directions
    from mapnav_agent.prompt_text import count_word, directions_words
    frames = [SimpleNamespace(camera_id=c, bearing_deg=b, calibration=SimpleNamespace(pitch_deg=p))
              for c, b, p in (("a", 0.0, 0.0), ("b", 60.0, 0.0), ("c", 180.0, 30.0))]
    obs = SimpleNamespace(frames=frames)
    assert frame_directions(obs) == ("ahead", "60° right of ahead", "behind, 30° down")
    assert frame_directions(obs, ("c", "a")) == ("ahead", "behind, 30° down")
    assert DEFAULT_VIEW_DIRECTIONS == ("ahead", "right", "behind", "left")
    assert directions_words(DEFAULT_VIEW_DIRECTIONS) == "ahead, right, behind and left"
    assert directions_words(DEFAULT_VIEW_DIRECTIONS, last=", ") == "ahead, right, behind, left"
    assert directions_words(("ahead", "behind")) == "ahead and behind"
    assert directions_words(("ahead",)) == "ahead"
    assert directions_words(frame_directions(obs)) == "ahead; 60° right of ahead and behind, 30° down"
    assert directions_words(frame_directions(obs), last=", ") == "ahead; 60° right of ahead; behind, 30° down"
    with pytest.raises(ValueError, match="at least one camera"):
        directions_words(())
    assert (count_word(4), count_word(6), count_word(13)) == ("four", "six", "13")


def test_a_count_carries_its_noun_singular_for_one():
    from mapnav_agent.prompt_text import count_noun
    assert count_noun(4, "camera view") == "4 camera views"
    assert count_noun(1, "camera view") == "1 camera view"
    assert count_noun(1, "view") == "1 view" and count_noun(2, "view") == "2 views"
    assert count_noun(3, "box", "boxes") == "3 boxes" and count_noun(1, "box", "boxes") == "1 box"
    assert count_noun(4, "camera view", in_words=True) == "four camera views"          # a static text in words
    assert count_noun(1, "camera view", in_words=True) == "one camera view"
