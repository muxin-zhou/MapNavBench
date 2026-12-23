"""The controller's blocked notes as words for a model (mapnav_toolkit.blocked_notes): written cases, and every note the
real point controller writes in the fake box world, rewritten with no range and no number."""
import re

import pytest

from mapnav_toolkit.blocked_check import BlockedCheck
from mapnav_toolkit.blocked_notes import (BLOCKED_NOTES, DEFAULT_CAUSE, EXECUTION_ERROR_CAUSE, MEASURED, RANGE_FREE,
                                          REFUSED_ACTION_KINDS, note_for_model, range_free_error_note,
                                          range_free_note)
from mapnav_toolkit.controller import Investigation, LegSpec, PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter

# What a measured range or a corridor distance looks like in a raw note; none of it may reach the words.
RANGE_WORDS = re.compile(r"\d|m ahead|corridor|range|deg|°")


@pytest.mark.parametrize("raw, expected", [
    ("executor safety stop: walk ended blocked after 0.4 m of 2.0 m; no obstacle measured ahead within 4 m; "
     "clear 2 m corridors at +0", "The robot was stopped by something just ahead."),
    ("Jev judged blocked: obstacle 0.8 m ahead; detections: vehicle 5.2 m at -99 deg, person range unknown at "
     "+170 deg; clear 2 m corridors within ±60 deg at -30, +60 deg",
     "The way ahead is blocked, with no clear way around it. Nearby: a vehicle on your left and a person behind "
     "you. The way looks open half-left and to the right."),
    ("go-around budget used (3 of 3); obstacle 1.2 m ahead; no clear corridor within ±60 deg",
     "Something blocks the way ahead, and the robot has already tried to go around it. No open way shows ahead or "
     "to either side."),
    ("Jev reply unusable; obstacle 2.0 m ahead; detections: traffic_cone 1.0 m at +40 deg; clear 2 m corridors "
     "within ±60 deg at +0 deg",
     "Something is in the way ahead, and the obstacle check failed. Nearby: a traffic cone on your right. The way "
     "looks open straight ahead."),
    ("executor: turn ended timeout; obstacle 0.5 m ahead", "The robot could not finish turning."),
    ("vehicle 5.2 m at -99°", "The robot was stopped. Nearby: a vehicle on your left."),
])
def test_range_free_note(raw, expected):
    note = range_free_note(raw)
    assert note == expected and not re.search(r"\d", note)
    assert range_free_note(None) is None


def jev(*choices):
    queue = list(choices)

    def transport(body):
        criteria = body["questions"]["action"]["criteria"]
        choice = queue.pop(0)
        return {"model": "jev-test", "usage": {"input_tokens": 50, "output_tokens": 3},
                "answers": {"action": {"type": "choice", "choice": choice, "confidence": 0.8,
                                       "probabilities": {key: float(key == choice) for key in criteria}}}}
    return transport


def blocked_note(boxes, choices=(), limits=None):
    """The raw note of one leg of the real controller that ends blocked in the fake box world."""
    point = PointController(FakeAdapter(boxes), BlockedCheck("jev-test", transport=jev(*choices)),
                            limits or WalkLimits())
    leg = LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0, cap_m=6.0,
                  expected_end_view="", runner_up_cue=None, route_text="")
    outcome = point.run_leg(leg, point.capture())
    assert outcome.ending == "blocked" and outcome.blocked_note
    return outcome.blocked_note


@pytest.mark.parametrize("boxes, choices, limits, cause, words", [
    ([Box(1.5, 2.0, -10, 10, visible=False)], (), None, "executor safety stop: walk ended blocked after 1.1 m of 2.0 m",
     "The robot was stopped by something just ahead. The way looks open half-left, half-right, to the left and to "
     "the right."),
    ([Box(1.0, 1.5, -10, 10), Box(0.8, 1.0, -0.2, 0.2, category="person", height_m=1.7)], ("blocked",), None,
     "Jev judged blocked: obstacle 0.8 m ahead",
     "The way ahead is blocked, with no clear way around it. Nearby: a person ahead. No open way shows ahead or to "
     "either side."),
    ([Box(1.5, 2.0, -0.5, 0.5, category="barrier")], (), WalkLimits(max_go_arounds_per_leg=0),
     "go-around budget used (0 of 0); obstacle 1.5 m ahead",
     "Something blocks the way ahead, and the robot has already tried to go around it. Nearby: a barrier ahead. The "
     "way looks open to the left and to the right."),
    ([Box(1.5, 2.0, -0.5, 0.5)], (), WalkLimits(max_jev_calls=0), "Jev call budget used (0); obstacle 1.5 m ahead",
     "Something is in the way ahead, and no more obstacle checks are left. The way looks open to the left and to the "
     "right."),
])
def test_the_controllers_own_notes_lose_every_range(boxes, choices, limits, cause, words):
    raw = blocked_note(boxes, choices, limits)
    assert raw.startswith(cause) and re.search(r"\d+\.\d m|clear \d+ m corridors|no clear corridor", raw)
    assert range_free_note(raw) == words and not RANGE_WORDS.search(words)


def test_a_harness_chooses_the_measured_note_or_the_range_free_words():
    """The two values of every harness's blocked_note option (owner decision N9, 2026-10-21)."""
    raw = ("Jev judged blocked: obstacle 0.8 m ahead; detections: person 0.8 m at +0 deg; no clear corridor within "
           "±60 deg")
    assert BLOCKED_NOTES == (MEASURED, RANGE_FREE) == ("measured", "range_free")
    assert note_for_model(raw, MEASURED) == raw and note_for_model(raw, RANGE_FREE) == range_free_note(raw)
    assert note_for_model(None, MEASURED) is None and note_for_model(None, RANGE_FREE) is None
    with pytest.raises(ValueError, match="blocked_note must be one of"):
        note_for_model(raw, "metres")


@pytest.mark.parametrize("bearings, words", [
    ("-60, -30", "half-left and to the left"),
    ("-60, -30, +0, +30, +60", "straight ahead, half-left, half-right, to the left and to the right"),
    ("+30, +60", "half-right and to the right"),
])
def test_neighbouring_open_corridors_read_apart(bearings, words):
    """Owner decision N3 (2026-10-21): one phrase per sector the controller names (0, +-30, +-60), so two neighbouring
    corridors never read alike ("ahead to the left and to the left" before)."""
    raw = f"Jev judged blocked: obstacle 0.8 m ahead; clear 2 m corridors within ±60 deg at {bearings} deg"
    assert range_free_note(raw) == f"The way ahead is blocked, with no clear way around it. The way looks open {words}."


def test_a_move_that_never_started_has_its_own_cause_by_its_kind():
    """The real controller refuses a target before moving (a pixel outside its view, a look without a bearing): the
    outcome's kind says the move never started, so its range-free words are EXECUTION_ERROR_CAUSE, not "The robot was
    stopped." (which range_free_note gave it), whatever the error says, and never a digit."""
    point = PointController(FakeAdapter([]), BlockedCheck("jev-test", transport=jev()), WalkLimits())
    observation = point.capture()
    view = observation.frames[0].camera_id
    leg = LegSpec(toward_node="", target_kind="visible_point", view_id=view, pixel=(99999, 400), bearing_deg=None,
                  cap_m=6.0, expected_end_view="", runner_up_cue=None, route_text="")
    refused = [point.run_leg(leg, observation),
               point.investigate(Investigation("look", None, None, None, None, {}, ""), point.capture())]
    assert [(o.ending, o.walked_m, o.details["kind"]) for o in refused] == [("error", 0.0, "leg"), ("error", 0.0, "look")]
    assert {o.details["kind"] for o in refused} <= set(REFUSED_ACTION_KINDS)
    assert re.search(r"\d", refused[0].details["error"])
    for outcome in refused:
        assert range_free_note(outcome.details["error"]) == DEFAULT_CAUSE          # the old words: false here
        assert range_free_error_note(outcome.details["error"], outcome.details["kind"]) == EXECUTION_ERROR_CAUSE
    # the kind decides over the wording: a refused move whose error reads like a blocked note never started either
    assert range_free_error_note("executor safety stop: walk ended blocked after 0.4 m", "leg") == EXECUTION_ERROR_CAUSE
    assert EXECUTION_ERROR_CAUSE == "The target could not be reached from here."
    assert not re.search(r"\d", EXECUTION_ERROR_CAUSE)


def test_a_kindless_error_reads_as_a_blocked_note_only_when_it_is_one():
    """Without a kind the wording decides: a controller blocked note reads as range_free_note words it; any other
    error is a move that never started (EXECUTION_ERROR_CAUSE), never DEFAULT_CAUSE."""
    note = "executor safety stop: walk ended blocked after 1.1 m of 2.0 m; detections: vehicle 5.2 m at -99 deg"
    assert range_free_error_note(note) == range_free_note(note) == \
        "The robot was stopped by something just ahead. Nearby: a vehicle on your left."
    ground = "target pixel (1290, 400) projects 12.5 m away at -35 deg, beyond the 4 m ground limit"
    assert range_free_error_note(ground) == range_free_error_note(None) == EXECUTION_ERROR_CAUSE
    assert range_free_error_note(ground, "teleport") == EXECUTION_ERROR_CAUSE
