"""The prompt-text helpers the designs share (mapnav_agent.prompt_text)."""

import pytest

from mapnav_agent.memory import View
from mapnav_agent.prompt_text import start_pose_words, turned_words, whole_number
from mapnav_agent.prompt_text import TemplateFolder, number, signed, tidy, view_list


def test_a_turns_file_is_read_as_named_sections(tmp_path):
    (tmp_path / "turns.md").write_text("Intro text, not a section.\n## @first\nStop $stop_id.\n\n## @second\n\nLast "
                                       "words.\n## not a section\n", encoding="utf-8")
    folder = TemplateFolder(tmp_path)
    assert folder.sections("turns.md") == {"first": "Stop $stop_id.", "second": "Last words.\n## not a section"}
    assert folder.section("turns.md", "first", stop_id=3).text == "Stop 3."
    with pytest.raises(KeyError):
        folder.section("turns.md", "first")
    (tmp_path / "turns.md").write_text("## @first\nchanged\n", encoding="utf-8")
    assert folder.section("turns.md", "first", stop_id=3).text == "Stop 3."   # read once
    assert folder.text("turns.md").startswith("Intro")


def test_numbers_and_bearings_in_words():
    assert [number(v) for v in (60.0, 2.5, 3)] == ["60", "2.5", "3"]
    assert [signed(d) for d in (0.0, -0.4, 45.2, -90.0, 179.6, -180.0)] == ["0°", "0°", "+45°", "-90°", "180°",
                                                                           "180°"]


def test_the_view_list_and_tidy():
    views = (View("front_b000", 0.0, "/f.png", {"width": 640, "height": 480}), View("left_b270", -90.0, "/l.png", {}))
    assert view_list(views).text == "1. front_b000: bearing 0°, 640 x 480 px\n2. left_b270: bearing -90°"
    assert view_list(views).all_channels == ("rgb:front_b000", "rgb:left_b270") and view_list(()).text == ""
    assert tidy("\n\nA  \n\n\n\nB\n \nC\n\n") == "A\n\nB\n\nC\n"
    assert tidy("one line") == "one line\n"


def test_a_pose_a_whole_number_and_a_turn_as_the_words_say_them():
    """The words both harnesses use (O86): a pose in percent of the map and whole degrees from map-up, never "-0"; a whole number
    without its ".0"; a half turn with the sign asked."""
    assert start_pose_words({"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}) == {"fx": "25", "fy": "50", "h": "90"}
    assert start_pose_words({"fx": -0.0001, "fy": 1.234, "heading_map_deg": 360.4}) == {"fx": "0", "fy": "123.4", "h": "0"}
    assert (whole_number(2.0), whole_number(2.5)) == (2, 2.5) and isinstance(whole_number(2.0), int)
    assert (turned_words(180, -180.0), turned_words(-180, 180.0), turned_words(179.4, -179.9)) == (180, -180, 180)
    assert (turned_words(-170, 179.6), turned_words(30, 29.6), turned_words(-90, None)) == (-180, 30, None)
