"""The trip's odometry line (round 3 T3, the option ``odometry=line``; behind ``mapnav_agent.tools.ODOMETRY_WORDS_APPROVED``, on
since fw-40 for test rows):
the robot's pose by its own odometry measured from the trip's start (``mapnav_toolkit.tracked_position.from_start``), fed by the env
(``env.Map2WorldEnv``) after each action that ran. Nothing here is a verb and nothing here reads truth.

What it reads: the odometry of the capture the robot stands at (``executor.last_observation.odom``: ``runtime.OdomPose``, the robot's
own relative estimate, method side; the same source the tracked position reads), never the step's rounded numbers and never the
evaluation side's pose. The origin is the odometry of the trip's first capture, which ``MipNavTrip.run`` makes before it starts MIP's
runner, so before the first model call. No odometry where one must be is ``trip_position.NoOdometry``, a bug of ours that ends the
trip: never guessed, never skipped.

With position=tracked too, each fix also says where the trip started by it (``tracked_position.start_of``): the env keeps it on the
fix's record and sends it after the fix's tracked line.

Records: in the events one ``EVENT_KIND`` row per line sent, after the call's tool_result row (and after its tracked position row);
in result.json the block ``record`` gives.
"""
from __future__ import annotations

from typing import Any, Sequence

from mapnav_agent import tools as T
from mapnav_toolkit.tracked_position import Fix, FromStart, Pose, Start, from_start, start_of

from .trip_position import NoOdometry

ODOMETRY_VALUES = ("off", "line", "tool")      # tool: the same pose as an MCP tool of its own, odometry() (W6; its words closed)
# One row per line sent, caused by its step's tool_call row: {ahead_m, right_m, facing: the pose from the start (unrounded), odom: the
# capture's odometry it was made from {t_s, x_m, y_m, yaw_rad}, start: under position tracked, the start the step's fix implies
# ({point, facing, inside}, said after the tracked line) or null, text_sha256: the line sent (the line alone, not the text before it)}
EVENT_KIND = "mip_nav.odometry"


def _pose_json(pose: Pose) -> dict:
    return {"t_s": pose.t_s, "x_m": pose.x_m, "y_m": pose.y_m, "yaw_rad": pose.yaw_rad}


def pose_json(pose: FromStart) -> dict:
    return {"ahead_m": pose.ahead_m, "right_m": pose.right_m, "facing": pose.facing}


def start_json(start: Start) -> dict:
    return {"point": None if start.point is None else [start.point[0], start.point[1]], "facing": start.facing, "inside": start.inside}


class TripOdometry:
    """One trip's odometry from its start: ``origin`` the odometry of its first capture (an ``OdomPose``; None: ``NoOdometry``)."""

    def __init__(self, origin: Any, form: str = "line"):
        if origin is None:
            raise NoOdometry("the trip's first capture came with no odometry to measure the trip from")
        if form not in ODOMETRY_VALUES[1:]:
            raise ValueError(f"the odometry's form is one of {list(ODOMETRY_VALUES[1:])}, not {form!r}")
        self.form = form                         # line: after every step that ran; tool: when the model calls odometry()
        self.origin = Pose.of(origin)
        self.last = self.origin                  # the odometry after the last action that ran
        self.lines = 0
        self.errors: list[dict] = []             # what went wrong on our side: result.json's close errors

    def moved(self, odom: Any) -> None:
        """The odometry after one action that ran; ``NoOdometry`` for none (never skipped)."""
        if odom is None:
            raise NoOdometry("an action ran with no capture's odometry after it")
        self.last = Pose.of(odom)

    def now(self) -> FromStart:
        return from_start(self.origin, self.last)

    def start(self, fix: Fix, m_per_px: float | None, picture: Sequence[int]) -> Start:
        """Where the trip started by ``fix`` (``start_of``)."""
        return start_of(fix, self.origin, m_per_px, picture)

    def line(self) -> str:
        return T.odometry_line(self.now())

    def record(self) -> dict:
        """result.json's ``odometry``: the words' sha256 (``odometry_model_words_sha256``), the origin, the lines sent and ``last``,
        the pose from the start of the last capture the env fed: the capture the robot stands at after the last action that ran,
        or, when a trip ending (a cap, the simulator's end) cut an action short, the capture the executor held then (its
        ``last_observation``: the latest capture of that action's motions, which the motion the ending stopped may have left
        behind; when it held none, the pose fed before)."""
        if self.form == "tool":          # the tool's words and form (W6); the line's record stays as it was
            return {"form": "tool", "words_sha256": T.odometry_tool_model_words_sha256(), "origin": _pose_json(self.origin),
                    "lines": self.lines, "last": pose_json(self.now())}
        return {"words_sha256": T.odometry_model_words_sha256(), "origin": _pose_json(self.origin), "lines": self.lines,
                "last": pose_json(self.now())}
