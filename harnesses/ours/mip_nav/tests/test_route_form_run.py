"""Stage 2 Phase 0.5's arms on the start and its route row (mip_nav's option route_form; experiments/stage2_phase05_diag_spec.md):
- list (R1) is the row as batch A ran it: no override, every byte as before;
- each arm's briefing is the route row's own with R1's paragraph, and nothing else, replaced by the arm's (DRAFT words);
- every arm is refused while its switch is off, on every path (the plan's check, navigate's, the trip's, the override), and an arm
  needs the route row, a shown map, no map gap and the trip rules untold, and drawn the method's reading;
- with the switch patched open in this process, a trip of each arm sends the arm's words; drawn sends the map with the told
  route's line under the start arrow, its named points where the reading places them, and records the line.
The real MipNavTrip on the box world, MIP's runner and the real Claude CLI on MIP's scripted endpoint (tests/standin.py)."""
import argparse
import json
from pathlib import Path

from PIL import Image
import pytest

from mapnav_agent import tools as T
from mapnav_agent.pictures import ROUTE_RGB, start_arrow_problem
from mapnav_toolkit.refusal import Refused

from mip_nav import route_form as R
from mip_nav.trip import briefing_override, briefing_system

from standin import START_POSE, StandInRouteOracle, prompts, run

ARRIVE = ["step", {"actions": [{"declare_arrival": "here"}]}]
ROUTE_PARSE = {"nodes": [{"id": "n1", "label": "Main gate", "kind": "entrance", "fx": 0.3, "fy": 0.7},
                         {"id": "n7", "label": "Cafe", "kind": "place", "fx": 0.8, "fy": 0.3}],
               "edges": [{"u": "n1", "v": "n7", "kind": "walkway"}]}
ARMS = ("drawn", "suggested", "checkpoints")


@pytest.fixture
def opened(monkeypatch):
    """The arms' switch as it is, open (the owner's yes, O107), held open in this process."""
    monkeypatch.setattr(T, "ROUTE_FORM_WORDS_APPROVED", True)


@pytest.fixture
def closed(monkeypatch):
    """The arms' switch closed in this process only: what every path does while it is off."""
    monkeypatch.setattr(T, "ROUTE_FORM_WORDS_APPROVED", False)


def test_list_is_r1_with_no_override_and_the_arms_words_are_listed_and_pinned():
    assert T.ROUTE_FORM_WORDS_APPROVED is True and R.route_form_offer_problems() == []           # open since O107
    assert briefing_override("map2world_k_route") is None and briefing_override("map2world_k_route", route_form="list") is None
    assert briefing_system("map2world_k_route").split("\n").count(T.ROUTE_PARAGRAPH) == 1      # R1's approved paragraph, as is
    assert [name for name, _, _ in T.route_form_model_words()] == ["DRAWN_PARAGRAPH", "SUGGESTED_PARAGRAPH", "CHECKPOINTS_PARAGRAPH"]
    assert T.route_form_model_words_sha256() == "b3dbec3995ee5d8c9af64cba850257cc5f4f4d2ccf9686ae9b25c7d292a34932"   # O107
    assert R.route_form_record("suggested") == {"value": "suggested", "arm": "B", "words_sha256": T.route_form_model_words_sha256()}


@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_replaces_r1_s_paragraph_and_nothing_else(opened, arm):
    base = briefing_system("map2world_k_route").split("\n")
    mine = briefing_override("map2world_k_route", route_form=arm).split("\n")
    changed = [(a, b) for a, b in zip(base, mine) if a != b]
    assert len(base) == len(mine) and changed == [(T.ROUTE_PARAGRAPH, getattr(T, T.ROUTE_FORM_PARAGRAPHS[arm]))]
    assert ("${prompts.route}" in mine[base.index(T.ROUTE_PARAGRAPH)]) == (arm != "drawn")   # B and C keep the told text, A draws it
    with pytest.raises(ValueError, match="alone"):
        briefing_override("map2world_k", route_form=arm)
    with pytest.raises(ValueError, match="alone"):
        briefing_override("map2world_k_route", route_form=arm, trip_rules="told")


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_is_refused_while_its_switch_is_off_on_every_path(tmp_path, closed, arm):
    with pytest.raises(Refused, match="switched off"):
        R.route_form_refusal(arm)
    with pytest.raises(ValueError, match="switched off"):
        briefing_override("map2world_k_route", route_form=arm)
    from mip_nav import cli
    args = argparse.Namespace(**{o.name: o.values[0] for o in cli.CONTRACT.options})   # the plan's check: every option at its
    args.route_form = arm                                                                # default but route_form
    with pytest.raises(Refused, match="switched off"):
        cli.check_options(args)
    with pytest.raises(Refused, match="switched off"):           # the trip, before any record
        run(tmp_path, oracle=StandInRouteOracle, oracle_row="oracle-start-route", route_form=arm, parse=ROUTE_PARSE, moves=[ARRIVE])
    assert not (tmp_path / "trip" / "events.jsonl").exists()


def test_an_arm_needs_the_route_row_a_shown_map_its_briefing_alone_and_drawn_the_reading(opened):
    with pytest.raises(Refused, match="oracle-start-route"):
        R.route_form_refusal("suggested", setting="K")
    with pytest.raises(Refused, match="shown map"):
        R.route_form_refusal("checkpoints", map_condition="blank")
    with pytest.raises(Refused, match="map_gap stated"):
        R.route_form_refusal("suggested", map_gap="stated")
    with pytest.raises(Refused, match="map_text parse"):
        R.route_form_refusal("drawn", map_text="none")
    R.route_form_refusal("drawn", setting="oracle-start-route")
    R.route_form_refusal("list", setting="K", map_condition="withheld", map_gap="stated", map_text="none")    # R1: nothing
    with pytest.raises(ValueError, match="route_form is one of"):
        R.route_form_refusal("arrows")


def test_an_arm_in_setting_k_is_refused_by_the_trip_before_any_record(tmp_path, opened):
    with pytest.raises(Refused, match="oracle-start-route"):
        run(tmp_path, start_pose=START_POSE, route_form="suggested", moves=[ARRIVE])
    assert not (tmp_path / "trip" / "events.jsonl").exists()


@pytest.mark.parametrize("arm", ("suggested", "checkpoints"))
def test_a_suggested_or_checkpoints_trip_sends_the_arm_s_paragraph_with_the_told_route(tmp_path, opened, arm):
    result, events, _ = run(tmp_path, oracle=StandInRouteOracle, oracle_row="oracle-start-route", route_form=arm,
                            moves=[["observe", {"target": "map"}], ARRIVE])
    first = prompts(tmp_path / "trip")[0]
    told = getattr(T, T.ROUTE_FORM_PARAGRAPHS[arm]).replace("${prompts.route}", StandInRouteOracle.ROUTE)
    assert told in first and T.ROUTE_PARAGRAPH.split(":")[0] + ":" not in first.replace(told, "")
    assert events[0]["x"]["route_form"] == arm and result["route_form"]["arm"] == {"suggested": "B", "checkpoints": "C"}[arm]
    assert "line" not in result["route_form"] and result["oracle_reads"] == 2


def test_a_drawn_trip_sends_the_line_under_the_arrow_and_its_sentence_in_the_paragraph_s_place(tmp_path, opened):
    result, events, _ = run(tmp_path, oracle=StandInRouteOracle, oracle_row="oracle-start-route", route_form="drawn",
                            parse=ROUTE_PARSE, moves=[["observe", {"target": "map"}], ARRIVE])
    first = prompts(tmp_path / "trip")[0]
    assert T.DRAWN_PARAGRAPH in first and StandInRouteOracle.ROUTE not in first and "passes these points" not in first
    line = result["route_form"]["line"]          # the start, n1 where the reading places it, the place told, n7
    assert line == [[0.25, 0.5], [0.3, 0.7], [0.5, 0.2], [0.8, 0.3]] and result["route_form"]["arm"] == "A"
    assert events[0]["x"]["route_form"] == "drawn"
    inputs = tmp_path / "trip" / "inputs"
    drawn = Image.open(inputs / "map_route.png").convert("RGB")
    w, h = drawn.size
    for (ax, ay), (bx, by) in zip(line, line[1:]):          # the line's midpoints are magenta; the map has none elsewhere
        assert drawn.getpixel((int((ax + bx) / 2 * w), int((ay + by) / 2 * h))) == ROUTE_RGB
    sent = next(inputs.glob("*.jpg"))
    plain = Image.new("RGB", (w, h), (240, 236, 220))
    plain.save(tmp_path / "plain.png")
    from mapnav_agent.pictures import map_picture
    assert start_arrow_problem(sent, map_picture(tmp_path / "plain.png", None, tmp_path / "u")["sent"], START_POSE) is None
