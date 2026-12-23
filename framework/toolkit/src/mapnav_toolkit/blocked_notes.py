"""The point controller's blocked notes as words for a model: as the controller wrote them, or with no ranges and no
numbers (``range_free_note``); ``note_for_model`` gives one of the two (``BLOCKED_NOTES``). A failed move's error
(a move that never started) has its own range-free words (``range_free_error_note``).

The controller (``controller.PointController``) ends a blocked leg with a note built from depth measurements, e.g.
``"executor safety stop: walk ended blocked after 0.4 m of 2.0 m; no obstacle measured ahead within 4 m;
detections: vehicle 5.2 m at -99 deg; clear 2 m corridors within ±60 deg at -30, +0 deg"``. The raw note stays in
the records; a harness that tells its models why the robot stopped gives them only:

- one sentence for what stopped the robot (from the note's cause prefix);
- the detected object categories with a side ("a vehicle on your left"), no ranges;
- the clear sides, no ranges, one phrase per sector the controller names (owner decision N3, 2026-10-21): straight
  ahead (0), half-left / half-right (within NEAR_AHEAD_DEG: the controller's corridors at -30 and +30), to the left /
  to the right (beyond it: -60 and +60), so neighbouring corridors never read alike.

After an executor safety stop the robot was physically stopped, so "clear straight ahead" and "no obstacle measured
ahead" are dropped: those depth readings missed what stopped it, and repeating them contradicts the stop. The
result never holds a digit.

Which of the two a harness's models read is its own design, chosen per run by its ``blocked_note`` option
(``mapnav_agent.config.blocked_note_option``; owner decision N9, 2026-10-21): RANGE_FREE for a harness whose models
never read a distance, MEASURED otherwise. The blocked check's request keeps its typed
numbers either way: this module only words a note for a frontier model.
"""
from __future__ import annotations

import re

# How a model reads the controller's blocked note (a harness's ``blocked_note`` option): MEASURED, the note as the
# controller wrote it, with its depth-measured ranges; RANGE_FREE, ``range_free_note``.
MEASURED, RANGE_FREE = "measured", "range_free"
BLOCKED_NOTES = (MEASURED, RANGE_FREE)

# Sides of a bearing (CW+, degrees): |b| <= AHEAD_DEG is ahead, |b| >= BEHIND_DEG is behind.
AHEAD_DEG = 30.0
BEHIND_DEG = 150.0
# A clear corridor within this of straight ahead is "half-left/half-right"; beyond it, "to the left/right".
NEAR_AHEAD_DEG = 45.0

_CAUSES = (
    (re.compile(r"^executor safety stop: turn ended"), "The robot could not finish turning."),
    (re.compile(r"^executor safety stop:"), "The robot was stopped by something just ahead."),
    (re.compile(r"^executor: turn ended"), "The robot could not finish turning."),
    (re.compile(r"^go-around budget used"),
     "Something blocks the way ahead, and the robot has already tried to go around it."),
    (re.compile(r"^Jev call budget used"), "Something is in the way ahead, and no more obstacle checks are left."),
    (re.compile(r"^Jev reply unusable"), "Something is in the way ahead, and the obstacle check failed."),
    (re.compile(r"^Jev judged blocked"), "The way ahead is blocked, with no clear way around it."),
)
DEFAULT_CAUSE = "The robot was stopped."

# A move that never started (an execution error: the point controller refused its target before moving, e.g. a target
# beyond the ground limit, ``PointController._invalid``) did not stop the robot, so it gets its own cause sentence,
# never DEFAULT_CAUSE (``range_free_error_note``). The error's kind decides, where it has one: the action kinds the
# controller names when it refuses a move (its outcome's details ``{"kind", "error"}``).
EXECUTION_ERROR_CAUSE = "The target could not be reached from here."
REFUSED_ACTION_KINDS = ("leg", "approach", "look")

_DETECTION = re.compile(r"([A-Za-z][A-Za-z _-]*?)\s+(?:range unknown|\d+(?:\.\d+)?\s*m)\s+at\s+([+-]?\d+(?:\.\d+)?)"
                        r"\s*(?:deg|°)")
_CLEAR = re.compile(r"clear [^;]*?corridors?[^;]*? at ((?:\s*[+-]?\d+(?:\.\d+)?\s*,?)+)")


def _side(bearing: float) -> str:
    if abs(bearing) <= AHEAD_DEG:
        return "ahead"
    if abs(bearing) >= BEHIND_DEG:
        return "behind you"
    return "on your right" if bearing > 0 else "on your left"


def _article(noun: str) -> str:
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun


def _clear_phrase(bearing: float) -> str:
    if bearing == 0:
        return "straight ahead"
    side = "right" if bearing > 0 else "left"
    return f"half-{side}" if abs(bearing) <= NEAR_AHEAD_DEG else f"to the {side}"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def range_free_note(raw: str | None) -> str | None:
    """Words for the models from a raw controller note; None for None. Never contains a digit."""
    if raw is None:
        return None
    text = raw.strip()
    cause = next((sentence for pattern, sentence in _CAUSES if pattern.search(text)), DEFAULT_CAUSE)
    safety_stop = text.startswith("executor")
    sentences = [cause]

    seen = []
    detections = text.split("detections:", 1)[1].split(";", 1)[0] if "detections:" in text else text
    for match in _DETECTION.finditer(detections):
        category = re.sub(r"[_-]+", " ", match.group(1)).strip().lower()
        phrase = f"{_article(category)} {_side(float(match.group(2)))}"
        if category and phrase not in seen:
            seen.append(phrase)
    if seen:
        sentences.append(f"Nearby: {_join(seen)}.")

    clear = _CLEAR.search(text)
    if clear:
        bearings = [float(value) for value in re.findall(r"[+-]?\d+(?:\.\d+)?", clear.group(1))]
        phrases = []
        for bearing in sorted(bearings, key=abs):
            if safety_stop and bearing == 0:
                continue
            phrase = _clear_phrase(bearing)
            if phrase not in phrases:
                phrases.append(phrase)
        if phrases:
            sentences.append(f"The way looks open {_join(phrases)}.")
    elif "no clear corridor" in text:
        sentences.append("No open way shows ahead or to either side.")

    note = " ".join(sentences)
    if re.search(r"\d", note):          # cannot happen with the patterns above; never let a number through
        note = cause
    assert not re.search(r"\d", note)
    return note


def range_free_error_note(raw: str | None, kind: str | None = None) -> str:
    """A failed move's error (a LegOutcome ending "error") in range-free words; never contains a digit.

    The kind decides where there is one: a kind in REFUSED_ACTION_KINDS is the controller refusing the move before it
    started, so EXECUTION_ERROR_CAUSE whatever the error says. Without such a kind the wording decides: an error that
    is a controller blocked note (one of ``range_free_note``'s causes) reads as that note does; anything else is
    EXECUTION_ERROR_CAUSE (not DEFAULT_CAUSE: nothing stopped the robot)."""
    if kind in REFUSED_ACTION_KINDS:
        return EXECUTION_ERROR_CAUSE
    text = (raw or "").strip()
    if any(pattern.search(text) for pattern, _ in _CAUSES):
        return range_free_note(text)
    return EXECUTION_ERROR_CAUSE


def note_for_model(raw: str | None, blocked_note: str) -> str | None:
    """The controller's note as a harness's models read it under its ``blocked_note`` choice (``BLOCKED_NOTES``):
    MEASURED gives it unchanged, RANGE_FREE through ``range_free_note``; None for None."""
    if blocked_note == MEASURED:
        return raw
    if blocked_note == RANGE_FREE:
        return range_free_note(raw)
    raise ValueError(f"blocked_note must be one of {list(BLOCKED_NOTES)}, not {blocked_note!r}")
