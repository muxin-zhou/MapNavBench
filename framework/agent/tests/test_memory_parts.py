"""The view pieces the harnesses share (mapnav_agent.memory): view ids, stored views and the rig the words say."""
import json

from PIL import Image
import pytest

from mapnav_agent.memory import Rig, View, rig_of, view_id_for


def test_rig_camera_ids_are_kept():
    assert view_id_for("front_b000", 0.0) == "front_b000"
    assert view_id_for("front_b090", 90.0) == "front_b090"


def test_bare_camera_names_get_a_bearing():
    assert view_id_for("front", 0.0) == "front_b000"
    assert view_id_for("left", -90.0) == "left_b270"


def test_stored_views_are_written_with_their_list(tmp_path):
    from io import BytesIO
    from types import SimpleNamespace
    buffer = BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="PNG")
    calibration = SimpleNamespace(to_dict=lambda: {"width": 8, "height": 6, "fx": 4.0})
    frames = [SimpleNamespace(camera_id=cam, bearing_deg=b, rgb_png=buffer.getvalue(), calibration=calibration)
              for cam, b in (("front_b000", 0.0), ("left", -90.0))]
    from mapnav_agent.memory import store_views
    views = store_views(SimpleNamespace(frames=frames), tmp_path / "views" / "3")
    assert [(v.view_id, v.bearing_deg) for v in views] == [("front_b000", 0.0), ("left_b270", -90.0)]
    assert (tmp_path / "views/3/left_b270.png").read_bytes() == buffer.getvalue()
    listed = json.loads((tmp_path / "views/3/views.json").read_text())
    assert [View(**row) for row in listed] == list(views)


def test_the_rig_the_words_say_comes_from_the_first_capture():
    """What both harnesses' words say of the cameras (O86): the views' labels, their one width, the first camera's height and id;
    refused for no view, or views of different widths."""
    from types import SimpleNamespace

    def frame(camera, bearing, fx=640.0):
        return SimpleNamespace(camera_id=camera, bearing_deg=bearing,
                               calibration=SimpleNamespace(width=1280, fx=fx, camera_height_m=0.325, pitch_deg=0.0))
    frames = [frame(f"cam{b}", b) for b in (0.0, 90.0, 180.0, 270.0)]
    rig = rig_of(SimpleNamespace(frames=frames))
    assert rig == Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.325, camera=view_id_for("cam0.0", 0.0))
    assert rig_of(SimpleNamespace(frames=frames), ["cam90.0"]).labels == ("right",)
    with pytest.raises(ValueError, match="one view width"):
        rig_of(SimpleNamespace(frames=[frames[0], frame("wide", 90.0, fx=320.0)]))
    with pytest.raises(ValueError, match="no view"):
        rig_of(SimpleNamespace(frames=[]))
