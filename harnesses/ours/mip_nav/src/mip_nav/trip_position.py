"""The trip's tracked position (P35, the option ``position=tracked``; behind ``mapnav_agent.tools.TRACKED_POSITION_WORDS_APPROVED``,
on since fw-38 for test rows): the toolkit's pure tracker (``mapnav_toolkit.tracked_position``) on the map picture as sent, fed by the env
(``env.Map2WorldEnv``) with what the agent states in each step's first action and with the robot's own odometry after each action.
Nothing here is a verb and nothing here reads truth.

What it reads:
- the agent's ``at`` (``mapnav_agent.tools.at_problem`` held it first): a fix (a point and a facing), ``tracked`` or ``lost``;
- the odometry of the capture the robot stands at (``executor.last_observation.odom``: ``mapnav_toolkit.runtime.OdomPose``, the
  robot's own relative estimate, method side), read by the env after each action; never the step's rounded numbers and never
  the evaluation side's pose. A capture always holds an odometry pose (``runtime.Observation`` refuses one without), and the trip
  makes its first capture before the first model call, so a fix with no capture is a bug of ours: ``NoOdometry``, which ends the
  trip (it is never guessed);
- the map's scale: the reading's scale bar (``tracked_position.metres_per_pixel`` of the parse's ``map_notes``), None for a run
  that reads no parse (map_text none) or a reading with no usable bar.

Records, under the trip's folder (``POSITION_DIR``): each marked map picture as sent (``map_NNNN.jpg`` with its numbers beside it,
``mapnav_agent.pictures.positioned_jpeg``); in the events one ``EVENT_KIND`` row per step and per marked map, after the call's
tool_result row; in result.json the block ``record`` gives.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
from typing import Any, Mapping

from mapnav_agent import tools as T
from mapnav_toolkit.tracked_position import Pose, Tracker, metres_per_pixel

POSITION_DIR = "tracked_position"
# One row per step of a run with the option (refused or run) and per observe("map") that sent a marked picture, after its
# tool_result row, caused by its tool_call row: {tool, stated: the at as given or null (a refused step), form: fix, tracked, lost or
# null, refused: [codes] (``REFUSAL_CODES``), tracked: {point, facing, walked_m, inside} after the step's moves or null, check: a new
# fix's check {carried, distance_px, distance_m, facing_difference, walked_m} or null, text_sha256: the line sent or null, picture:
# the marked picture's path in the trip's folder or null, picture_sha256, mark: [x, y, facing] the mark's numbers or null (what the
# runner's picture check holds the numbers beside the picture to: ``mapnav_agent.pictures.POSITION_ROW_FIELDS``)}
EVENT_KIND = "mip_nav.tracked_position"
FIX_SOURCE = "position_fix"           # a fix's localization rows: counted, the agent's own statement (as localize's)
TRACKED_SOURCE = "position_tracked"   # a tracked's: NOT counted, the harness's arithmetic the agent accepted
SCALE_SOURCE = "map_notes.scale_bar.meters_per_image_width"
FORMS = ("fix", "tracked", "lost")
# A refused step's reason, by the words of its problem line (``mapnav_agent.tools``): one code each, "other" for any other.
REFUSAL_CODES = {"no_at_first": T.AT_FIRST, "at_twice": T.AT_ONCE, "at_shape": T.AT_SHAPE, "at_facing": T.AT_FACING,
                 "at_none": T.AT_NONE}


class NoOdometry(RuntimeError):
    """A fix with no capture's odometry to tie it to: a bug of ours (module docstring)."""


def form_of(value: Any) -> str:
    """The form of an at's value that ``at_problem`` accepted: fix, tracked or lost."""
    return value if value in (T.AT_TRACKED, T.AT_LOST) else "fix"


def refusal_code(line: str) -> str:
    """The code of one problem line of a refused step ("actions[i]: <words>")."""
    words = line.split(": ", 1)[1] if ": " in line else line
    for code, text in REFUSAL_CODES.items():
        if words == text:
            return code
    return "at_outside" if words.startswith("[x, y] is outside your map picture") else "other"


def _tracked_json(tracked: Any) -> dict | None:
    if tracked is None:
        return None
    return {"point": None if tracked.point is None else [tracked.point[0], tracked.point[1]], "facing": tracked.facing,
            "walked_m": tracked.walked_m, "inside": tracked.inside}


def _check_json(check: Any) -> dict | None:
    if check is None:
        return None
    return {"carried": _tracked_json(check.carried), "distance_px": check.distance_px, "distance_m": check.distance_m,
            "facing_difference": check.facing_difference, "walked_m": check.walked_m}


class TripPosition:
    """One trip's tracked position on the map picture ``picture`` (W, H) as sent, the map's ``map_notes`` (None: no reading),
    its records in ``folder``."""

    def __init__(self, picture: tuple[int, int], map_notes: Mapping[str, Any] | None, folder: str | Path):
        self.picture = (int(picture[0]), int(picture[1]))
        self.m_per_px = metres_per_pixel(map_notes, self.picture[0])
        self.tracker = Tracker(self.picture, self.m_per_px)
        self.folder = Path(folder)
        self.forms: Counter = Counter()          # the steps' at, by form
        self.refused: Counter = Counter()        # the refused steps' problems, by code
        self.steps = self.refused_steps = self.lines = 0
        self.fixes: list[dict] = []              # each fix in order: {point, facing, stop, check}
        self.pictures: list[dict] = []           # each marked picture sent: {path, sha256, point, facing}
        self.errors: list[dict] = []             # what went wrong on our side: result.json's close errors
        self.step: dict | None = None            # what the step in progress stated and the line sent (the env's note)
        self.said_lost = False                   # the agent's last at was lost

    # -- a step ---------------------------------------------------------------------------------------------------------
    def problems(self, actions: Any) -> list[str]:
        """The step's problems the tracker alone can see, as lines: an at tracked with no tracked position (``AT_NONE``)."""
        if (isinstance(actions, list) and actions and isinstance(actions[0], dict) and len(actions[0]) == 1
                and actions[0].get(T.AT) == T.AT_TRACKED and self.tracker.fix is None):
            return [f"actions[0]: {T.AT_NONE}"]
        return []

    def state(self, value: Any, odom: Any, stop: int) -> dict:
        """The step's at, as it runs (``at_problem`` held it): the tracker takes it at the odometry ``odom`` (``OdomPose``; None:
        ``NoOdometry``). {"form", "check"}: its form and a new fix's check (None otherwise)."""
        if odom is None:
            raise NoOdometry("a step's at came with no capture's odometry to tie it to")
        pose, form, check = Pose.of(odom), form_of(value), None
        if form == "fix":
            self.tracker, check = self.tracker.fixed(value["point"], value["facing"], pose)
            self.fixes.append({"point": [float(value["point"][0]), float(value["point"][1])], "facing": self.tracker.fix.facing,
                               "stop": stop, "check": _check_json(check)})
        elif form == "lost":
            self.tracker = self.tracker.lost(pose)
        elif self.tracker.fix is None:           # held by ``problems`` first: a bug of ours if it gets here
            raise RuntimeError("an at tracked ran with no tracked position")
        else:
            self.tracker = self.tracker.moved(pose)
        self.said_lost = form == "lost"
        self.forms[form] += 1
        return {"form": form, "check": check}

    def moved(self, odom: Any) -> None:
        """The odometry after one action of the step (any but the at); ``NoOdometry`` for none (never skipped)."""
        if odom is None:
            raise NoOdometry("an action ran with no capture's odometry after it")
        self.tracker = self.tracker.moved(Pose.of(odom))

    def line(self, check: Any) -> str:
        """The line after the step (``mapnav_agent.tools.tracked_line``) from the tracker as it stands."""
        return T.tracked_line(self.tracker.now(), check, lost=self.said_lost)

    def tracked_now(self) -> dict | None:
        return _tracked_json(self.tracker.now())

    # -- the map picture -----------------------------------------------------------------------------------------------
    def mark(self) -> tuple[float, float, float] | None:
        """(x, y, facing) to draw on the map now: the tracked point on the picture; None with no fix, no scale or a point off the
        picture (the plain map is sent then)."""
        tracked = self.tracker.now()
        if tracked is None or tracked.point is None or not tracked.inside:
            return None
        return tracked.point[0], tracked.point[1], tracked.facing

    def marked_picture(self, png: str | Path, mark: tuple[float, float, float]) -> dict:
        """The map as sent with ``mark`` drawn (``positioned_jpeg``), kept as ``map_NNNN.jpg``: {path, sha256, point, facing}."""
        from mapnav_agent.pictures import positioned_jpeg
        path = positioned_jpeg(png, *mark, self.folder / f"map_{len(self.pictures) + 1:04d}.jpg")
        kept = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "point": [mark[0], mark[1]],
                "facing": mark[2]}
        self.pictures.append(kept)
        return kept

    def record(self, trip_dir: Path) -> dict:
        """result.json's ``tracked_position``: the words' sha256 (``tracked_model_words_sha256``), the scale and its source, the
        steps and their forms, the refused steps and their problems by code, the fixes in order (each new fix's check), the lines
        sent, the marked pictures sent (their paths in the trip's folder and sha256s)."""
        def relative(path: str) -> str:
            try:
                return Path(path).relative_to(trip_dir).as_posix()
            except ValueError:
                return path
        return {"words_sha256": T.tracked_model_words_sha256(), "picture": list(self.picture), "m_per_px": self.m_per_px,
                "scale_source": SCALE_SOURCE if self.m_per_px is not None else None, "steps": self.steps,
                "forms": {form: self.forms.get(form, 0) for form in FORMS}, "refused_steps": self.refused_steps,
                "refused": dict(sorted(self.refused.items())), "fixes": list(self.fixes), "lines": self.lines,
                "pictures": [{**p, "path": relative(p["path"])} for p in self.pictures]}
