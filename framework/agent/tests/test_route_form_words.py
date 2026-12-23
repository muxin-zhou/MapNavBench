"""Stage 2 Phase 0.5's arms (mip_nav's route_form): their words (approved, O107), the switch open, the told route read back from its text,
and its line drawn under setting K's start arrow (``mapnav_agent.pictures``)."""
import hashlib
from pathlib import Path

from PIL import Image
import pytest

from mapnav_agent import tools as T
from mapnav_agent.pictures import (ARROW_RGB, ROUTE_RGB, map_picture, mark_route, start_arrow_counts, start_arrow_problem,
                                   told_route_line)

NODES = [{"id": "hall", "fx": 0.1, "fy": 0.2, "label": "Hall"}, {"id": "hall_e", "fx": 0.3, "fy": 0.2, "label": "Hall (east)"},
         {"id": "n3", "fx": 0.9, "fy": 0.9, "label": "  "}, {"id": "semi", "fx": 0.5, "fy": 0.5, "label": "A; B"}]


def test_the_switch_is_open_and_the_words_are_the_three_listed_o107_approved(monkeypatch):
    assert T.ROUTE_FORM_WORDS_APPROVED is True and T.route_form_offer_problems() == []           # the owner's yes (O107)
    monkeypatch.setattr(T, "ROUTE_FORM_WORDS_APPROVED", False)                                  # control: closed, it refuses
    assert T.route_form_offer_problems() == [T.ROUTE_FORM_GATE]
    monkeypatch.undo()
    names = [name for name, _, _ in T.route_form_model_words()]
    assert names == ["DRAWN_PARAGRAPH", "SUGGESTED_PARAGRAPH", "CHECKPOINTS_PARAGRAPH"] == list(T.ROUTE_FORM_PARAGRAPHS.values())
    assert T.ROUTE_FORM_VALUES[0] == "list" and set(T.ROUTE_FORM_PARAGRAPHS) == set(T.ROUTE_FORM_VALUES[1:])
    assert T.ROUTE_FORM_GATE not in {text for _, text, _ in T.route_form_model_words()}
    for name in ("SUGGESTED_PARAGRAPH", "CHECKPOINTS_PARAGRAPH"):      # the told text where R1 has it; drawn tells none
        assert getattr(T, name).count("${prompts.route}") == 1
    assert "${prompts.route}" not in T.DRAWN_PARAGRAPH and "magenta" in T.DRAWN_PARAGRAPH and "blue arrow" in T.DRAWN_PARAGRAPH


def test_a_told_route_is_read_back_from_its_words_names_whole_places_as_told():
    text = "hall (Hall); hall_e (Hall (east)); a point 50.5% across and 7% down the map; n3; semi (A; B)"
    assert told_route_line(text, NODES, {"fx": 0.05, "fy": 0.25}) == [(0.05, 0.25), (0.1, 0.2), (0.3, 0.2), (0.505, 0.07),
                                                                        (0.9, 0.9), (0.5, 0.5)]
    for bad in ("hall (Hallway)", "nowhere", "hall (Hall),n3", "a point 5% across the map", "hall (Hall); "):
        with pytest.raises(ValueError):
            told_route_line(bad, NODES)


def test_the_line_is_drawn_under_the_arrow_and_a_picture_without_it_is_unchanged(tmp_path):
    base = tmp_path / "map.png"
    Image.new("RGB", (600, 400), (250, 250, 250)).save(base)
    pose = {"fx": 0.2, "fy": 0.5, "heading_map_deg": 90.0}
    line = [(0.2, 0.5), (0.5, 0.5), (0.5, 0.1)]
    drawn = mark_route(base, line, tmp_path / "r.png")
    with Image.open(drawn) as image:
        assert image.getpixel((210, 200)) == ROUTE_RGB and image.getpixel((300, 100)) == ROUTE_RGB
        assert image.getpixel((100, 100)) == (250, 250, 250)
    with pytest.raises(ValueError):
        mark_route(base, line[:1], tmp_path / "one.png")
    plain = map_picture(base, pose, tmp_path / "k")
    again = map_picture(base, pose, tmp_path / "k2", route=None)
    assert Path(plain["sent"]).read_bytes() == Path(again["sent"]).read_bytes()        # no route: every byte as before
    routed = map_picture(base, pose, tmp_path / "a", route=line)
    with Image.open(routed["png"]) as image:
        assert image.getpixel((120, 200)) == ARROW_RGB                       # the arrow lies on top of the line at the start
    u = map_picture(base, None, tmp_path / "u")
    assert start_arrow_problem(routed["sent"], u["sent"], pose) is None
    assert start_arrow_counts(routed["sent"], 0.2, 0.5)["red"] == start_arrow_counts(u["sent"], 0.2, 0.5)["red"]
    assert hashlib.sha256(Path(routed["sent"]).read_bytes()).hexdigest() != hashlib.sha256(Path(plain["sent"]).read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        map_picture(base, None, tmp_path / "x", route=line)
