"""The trip's go_to action (round 3 T5, proposal P34; the option ``go_to=point``, behind ``mapnav_agent.tools.GO_TO_WORDS_APPROVED``,
on since fw-42 for test rows): the agent marks a point in one picture of its last look, and the robot walks to it by the point controller's approach and is
told the distance the robot's depth camera measured to it. Nothing here is a verb and nothing here reads truth.

How a go_to runs (``env.Map2WorldEnv``): the view is named as the agent was shown it (its direction, ``memory.direction_of``, written in
the picture); the point is in pixels of that picture as sent, mapped to the frame's own pixels by the two sizes
(``mapnav_agent.pictures.sent_to_frame``); the controller says where that pixel lies with no motion (``PointController.target``) and
a range that is not the depth camera's is refused; then the registry's ``go_to`` tool (``mapnav_agent.actions.ActionTools.go_to``) runs
the controller's approach, which stops the controller's stop distance (``ControllerParams.default_stop_distance_m``) short of the
measured range, at most ``cap_m``: the trip's longest walk (``MipNavBudgets.longest_walk_m``) and never more than the controller's
``WalkLimits.approach_cap_m``. Its metres count in walked_total_m and in the ledger's distance as any walk's.

Records: one ``EVENT_KIND`` row per go_to that ran, after its step's tool_result row; result.json's ``go_to`` (``TripGoTo.record``).
No localization row: the agent stated nothing about the map.
"""
from __future__ import annotations

from collections import Counter

from mapnav_agent import tools as T

GO_TO_VALUES = ("off", "point")
# One row per go_to that ran (its controller approach began), caused by its step's tool_call row: {view (as given), view_id, point (as
# sent), sent (the picture's size as sent), pixel (in the frame), frame (its size), bearing_deg, measured_m and range_source (the
# controller's target before the robot moved), walked_m, left_m (how far the point is where the robot stopped, by odometry),
# turned_deg (clockwise, by odometry, from the look's heading), go_arounds (how many times the approach went around something, an
# integer; after each it aimed at the point again, round 3 T7; None, as walked_m, when the trip's end cut it short), ending (the
# approach's: cap_reached or blocked; trip_ended when the trip's end cut it short), blocked_note}
EVENT_KIND = "mip_nav.go_to"
# The kinds of a go_to's refusal (result.json's ``refusals``), each with its words: a value that is not the shape; no look since the
# robot last moved or turned (by the step's list or at the action); a view not of the last look; a point off its picture; no depth
# return at the point.
SHAPE, NO_LOOK, VIEW, POINT, NO_DEPTH = "shape", "no_look", "view", "point", "no_depth"
REFUSAL_KINDS = (SHAPE, NO_LOOK, VIEW, POINT, NO_DEPTH)


def refusal_kind(words: str) -> str:
    """The kind of a go_to refusal by its words (each kind's words are its own; ``GO_TO_VIEW`` and ``GO_TO_POINT`` by their fixed
    start)."""
    if words == T.GO_TO_SHAPE_REFUSAL:
        return SHAPE
    if words == T.GO_TO_NO_LOOK:
        return NO_LOOK
    if words == T.GO_TO_NO_DEPTH:
        return NO_DEPTH
    if words.startswith(T.GO_TO_VIEW.split("{")[0]):
        return VIEW
    if words.startswith(T.GO_TO_POINT.split("{")[0]):
        return POINT
    raise ValueError(f"not a go_to refusal: {words!r}")


class TripGoTo:
    """One trip's go_to: ``stop_m`` the controller's stop distance and ``cap_m`` the longest go_to, as step's sentence states them."""

    def __init__(self, stop_m: float, cap_m: float):
        if not (stop_m >= 0 and cap_m > 0):
            raise ValueError(f"go_to stops 0 m or more short and walks more than 0 m, not {stop_m!r} and {cap_m!r}")
        self.stop_m, self.cap_m = float(stop_m), float(cap_m)
        self.ran = 0                              # the go_tos whose approach began
        self.refusals: Counter = Counter()        # the go_to refusals sent, by kind
        self.errors: list[dict] = []              # what went wrong on our side: result.json's close errors

    def refused(self, words: str) -> None:
        self.refusals[refusal_kind(words)] += 1

    def record(self) -> dict:
        """result.json's ``go_to``: the words' sha256 (``go_to_model_words_sha256``), the stop distance and the cap used, the go_tos
        that ran and the refusals by kind (each kind, 0 included)."""
        return {"words_sha256": T.go_to_model_words_sha256(), "stop_m": self.stop_m, "cap_m": self.cap_m, "ran": self.ran,
                "refusals": {kind: self.refusals.get(kind, 0) for kind in REFUSAL_KINDS}}
