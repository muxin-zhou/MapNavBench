"""The trip's measured arrival (round 3 T8; the option ``arrival_mark=depth``, behind ``mapnav_agent.tools.ARRIVAL_MARK_WORDS_APPROVED``,
on since fw-45 for test rows): a declared arrival carries a mark, a point the agent marks in one picture of its last look,
and the harness measures how far that point is from the robot by the depth camera, with no motion. Nothing here is a verb and
nothing here reads truth: the mark is the agent's own, the range the robot's own sensor, and the radius the one step's words state.

How a declaration is measured (``env.Map2WorldEnv``): by go_to's own aim (``Map2WorldEnv._aim``: the view named as the agent was shown
it, the point in pixels of that picture as sent mapped to the frame's pixels by the two sizes, ``PointController.target``); a range
that is not the depth camera's, or not a finite number above 0, is refused before anything else; the depth camera's range is told
to one decimal, and that one number is compared (``mapnav_agent.tools.arrival_mark_verdict``): at most the radius, the declaration
stands, and the trip ends as a declared arrival ends it without the option (the one ``arrival_declared`` event, with the evidence);
farther: refused, the step's result gives that number, and the trip goes on.

Records: one ``EVENT_KIND`` row per declaration measured, after its step's tool_result row (and so before the ``arrival_declared``
row, which the trip's result writes); result.json's ``arrival_mark`` (``TripArrivalMark.record``). No localization row: the agent
stated nothing about the map, and a mark is no position on it.
"""
from __future__ import annotations

from collections import Counter

from mapnav_agent import tools as T

ARRIVAL_MARK_VALUES = ("off", "depth")
# One row per declaration measured (its mark had a range by the depth camera), caused by its step's tool_call row: {view (as given),
# view_id, point (as sent), sent (the picture's size as sent), pixel (in the frame), frame (its size), bearing_deg, measured_m (the
# range as told and compared, one decimal), range_source (the controller's target: the depth camera's), range_m (the controller's
# range unrounded), height_m (the marked point's height above the level ground the controller assumes, three decimals, by the same
# reading: told to no model), radius_m (the radius the words state), stood (measured_m <= radius_m)}
EVENT_KIND = "mip_nav.arrival_mark"
# The kinds of a declaration's refusal before it is measured (result.json's ``refusals``), each with its words: a value that is not
# the shape (the plain text form too); no look since the robot last moved, turned or opened a door (by the step's list or by the
# robot's state); a view not of the last look; a point off its picture; no range by the depth camera at the point (none, or one from
# level ground alone). A declaration measured and refused as too far is counted in ``too_far``.
SHAPE, NO_LOOK, VIEW, POINT, NO_DEPTH = "shape", "no_look", "view", "point", "no_depth"
REFUSAL_KINDS = (SHAPE, NO_LOOK, VIEW, POINT, NO_DEPTH)


def refusal_kind(words: str) -> str:
    """The kind of a declaration's refusal by its words (each kind's words are its own; ``GO_TO_VIEW`` and ``GO_TO_POINT`` by their
    fixed start)."""
    if words == T.ARRIVAL_MARK_SHAPE_REFUSAL:
        return SHAPE
    if words == T.ARRIVAL_MARK_NO_LOOK:
        return NO_LOOK
    if words == T.ARRIVAL_MARK_NO_DEPTH:
        return NO_DEPTH
    if words.startswith(T.GO_TO_VIEW.split("{")[0]):
        return VIEW
    if words.startswith(T.GO_TO_POINT.split("{")[0]):
        return POINT
    raise ValueError(f"not a declaration's refusal: {words!r}")


class TripArrivalMark:
    """One trip's measured arrival: ``radius_m`` the arrival radius step's words state (the trip's ``arrival_m``)."""

    def __init__(self, radius_m: float):
        if isinstance(radius_m, bool) or not float(radius_m) > 0:
            raise ValueError(f"an arrival is declared within a radius of more than 0 m, not {radius_m!r}")
        self.radius_m = float(radius_m)
        self.measured = 0                         # the declarations whose mark the depth camera gave a range
        self.stood = 0                            # ... of them, at most the radius: each ended the trip
        self.too_far = 0                          # ... of them, farther: refused, the trip went on
        self.refusals: Counter = Counter()        # the declarations refused before they were measured, by kind
        self.errors: list[dict] = []              # what went wrong on our side: result.json's close errors

    def refused(self, words: str) -> None:
        self.refusals[refusal_kind(words)] += 1

    def record(self) -> dict:
        """result.json's ``arrival_mark``: the words' sha256 (``arrival_mark_model_words_sha256``), the radius used, the declarations
        measured, how many stood, how many were refused as too far, and the other refusals by kind (each kind, 0 included)."""
        return {"words_sha256": T.arrival_mark_model_words_sha256(), "radius_m": self.radius_m, "measured": self.measured,
                "stood": self.stood, "too_far": self.too_far,
                "refusals": {kind: self.refusals.get(kind, 0) for kind in REFUSAL_KINDS}}
