"""The tracked position (P35, mip_nav's option ``position=tracked``): a pure tracker that carries the agent's last stated
position on its map picture forward by the robot's own odometry. No I/O, no clock, no randomness; numbers only (the words
a model reads are the agent core's, ``mapnav_agent.tools``, behind their gate).

The frames:
- The map picture as sent: x pixels to the right of its left edge, y pixels down from its top edge.
- A facing: degrees clockwise from the picture's up (0 = toward the top edge, 90 = toward the right edge), stored
  0 <= d < 360 (``facing_of``).
- The odometry: the robot's own relative estimate (``runtime.OdomPose``: REP-103, x forward at its origin, y left, yaw
  counter-clockwise positive, radians). Only differences of two poses are used, so its origin never matters.

The carry (``carry``), one transform: the odometry displacement since the fix, turned into the robot's own frame at the
fix (forward, left), then onto the picture by the fix's facing (forward is (sin f, -cos f) on the picture, left is
(-cos f, -sin f)), divided by the map's metres per pixel; the facing carried by the yaw change (a turn to the right lowers
the yaw and raises the facing). A point carried past the picture's edges is kept as it is, never clipped
(``Tracked.inside`` says whether it lies on the picture).

The scale (``metres_per_pixel``) has one source: the reading's scale bar, ``map_notes.scale_bar`` of the map's parse
(``meters_per_image_width``: the metres the full image width represents, the number the reader measured its ways'
metres with, P-parse), over the picture's width as sent. A reading without a usable bar gives None: the facing is
tracked and the metres since the fix are known, the point is not (``Tracked.point`` None).

The metres since the fix (``Tracker.walked_m``): the odometry's displacement summed over each update after the fix
(the harness updates once per action that ran), so a step of several walks counts each walk.

The check of a new fix (``FixCheck``): where the last fix had been carried to when the new one was stated, against the
new one: the distance between the two points in pixels and, with a scale, in metres; the new facing minus the carried
one, in (-180, 180]; and the metres walked between the two fixes. Numbers only; no verdict.

The pose from the trip's start (``from_start``; mip_nav's option ``odometry=line``, round 3 T3): the same carry, of a fix held
at the trip's first odometry pose with facing 0 on a map of one metre a pixel. Facing 0 puts forward toward the picture's top
and left toward its left, so the carried point is (metres to the right, minus metres ahead) and the carried facing is degrees
clockwise from the way the robot first faced. The start by a fix (``start_of``): the fix carried back to the trip's first
odometry pose, the point (with a scale) and the facing on the picture of the way the robot first faced.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


def _finite(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def facing_of(degrees: float) -> float:
    """A facing as stored: ``degrees`` modulo 360, in [0, 360) (a value that rounds to 360 is 0)."""
    value = float(degrees) % 360.0
    return 0.0 if value >= 360.0 else value


def facing_difference(new: float, old: float) -> float:
    """``new`` minus ``old`` as the smallest turn, in (-180, 180]: positive is clockwise on the picture."""
    value = (float(new) - float(old)) % 360.0
    return value - 360.0 if value > 180.0 else value


def metres_per_pixel(map_notes: Mapping[str, Any] | None, picture_width: int) -> float | None:
    """The map's metres per pixel of the picture as sent: the reading's scale bar (``map_notes["scale_bar"]``, present,
    with a positive finite ``meters_per_image_width``) over ``picture_width``; None when the reading has none (no notes,
    no bar, a bar it could not use). ``meters_per_image_width`` is metres by its name (the parse step asks for metres);
    the bar's ``units`` describes the bar's own text and is not read. No bound is set on the number: the scale is the
    sketch's own, as rough as the drawing."""
    if isinstance(picture_width, bool) or not isinstance(picture_width, int) or picture_width <= 0:
        raise ValueError(f"the picture's width is a whole number of pixels above 0, not {picture_width!r}")
    bar = (map_notes or {}).get("scale_bar") if isinstance(map_notes, Mapping) else None
    if not isinstance(bar, Mapping) or bar.get("present") is not True:
        return None
    width_m = bar.get("meters_per_image_width")
    if not (_finite(width_m) and width_m > 0):
        return None
    return float(width_m) / picture_width


@dataclass(frozen=True)
class Pose:
    """The odometry the tracker reads: ``x_m``, ``y_m``, ``yaw_rad`` of ``runtime.OdomPose`` (its ``t_s`` too, kept for
    the records)."""
    x_m: float
    y_m: float
    yaw_rad: float
    t_s: float | None = None

    def __post_init__(self):
        for name in ("x_m", "y_m", "yaw_rad"):
            if not _finite(getattr(self, name)):
                raise ValueError(f"an odometry pose's {name} is a finite number, not {getattr(self, name)!r}")

    @classmethod
    def of(cls, odom: Any) -> "Pose":
        """From an ``OdomPose`` (or anything with its fields, or its ``to_dict``)."""
        if isinstance(odom, Mapping):
            return cls(odom["x_m"], odom["y_m"], odom["yaw_rad"], odom.get("t_s"))
        return cls(odom.x_m, odom.y_m, odom.yaw_rad, getattr(odom, "t_s", None))


@dataclass(frozen=True)
class Fix:
    """A stated position: ``point`` (x, y) in pixels of the picture as sent, ``facing`` (stored, ``facing_of``) and the
    odometry ``pose`` at the capture it is about."""
    point: tuple[float, float]
    facing: float
    pose: Pose


@dataclass(frozen=True)
class Tracked:
    """Where a fix is carried to: ``point`` (None without a scale), ``facing``, ``walked_m`` since the fix, and
    ``inside``: the point lies on the picture, edges included (None without a point)."""
    point: tuple[float, float] | None
    facing: float
    walked_m: float
    inside: bool | None


@dataclass(frozen=True)
class FixCheck:
    """A new fix against where the last one was carried to when it was stated (module docstring)."""
    carried: Tracked
    distance_px: float | None
    distance_m: float | None
    facing_difference: float
    walked_m: float


def carry(fix: Fix, pose: Pose, m_per_px: float | None) -> tuple[tuple[float, float] | None, float]:
    """The fix carried to the odometry ``pose`` (module docstring): (point or None without a scale, facing)."""
    dx, dy = pose.x_m - fix.pose.x_m, pose.y_m - fix.pose.y_m
    c, s = math.cos(fix.pose.yaw_rad), math.sin(fix.pose.yaw_rad)
    forward, left = c * dx + s * dy, -s * dx + c * dy
    facing = facing_of(fix.facing - math.degrees(pose.yaw_rad - fix.pose.yaw_rad))
    if m_per_px is None:
        return None, facing
    f = math.radians(fix.facing)
    sx, sy = math.sin(f), math.cos(f)
    px = (forward * sx - left * sy) / m_per_px
    py = (-forward * sy - left * sx) / m_per_px
    return (fix.point[0] + px, fix.point[1] + py), facing


@dataclass(frozen=True)
class Tracker:
    """The tracker's state: the map's scale (``m_per_px``, None: none), the picture's size, the last fix or none, the
    last odometry pose it was told and the metres since the fix. Every change returns a new tracker."""
    picture: tuple[int, int]
    m_per_px: float | None
    fix: Fix | None = None
    last: Pose | None = None
    walked_m: float = 0.0

    def __post_init__(self):
        if not (isinstance(self.picture, (tuple, list)) and len(self.picture) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in self.picture)):
            raise ValueError(f"the picture is (width, height) in whole pixels, not {self.picture!r}")
        if self.m_per_px is not None and not (_finite(self.m_per_px) and self.m_per_px > 0):
            raise ValueError(f"metres per pixel is a positive number or None, not {self.m_per_px!r}")

    def _tracked(self, pose: Pose) -> Tracked:
        point, facing = carry(self.fix, pose, self.m_per_px)
        inside = None if point is None else on_picture(point, self.picture)
        return Tracked(point, facing, self.walked_m + (0.0 if self.last is None else _distance(self.last, pose)), inside)

    def now(self, pose: Pose | None = None) -> Tracked | None:
        """Where the fix is carried to at ``pose`` (None: the last pose told); None with no fix."""
        if self.fix is None:
            return None
        return self._tracked(self.last if pose is None else pose)

    def fixed(self, point: Sequence[float], facing: float, pose: Pose) -> tuple["Tracker", FixCheck | None]:
        """A new fix at ``pose``: the new tracker, and the check against the fix held before (None when none was)."""
        if not (len(point) == 2 and all(_finite(v) for v in point) and _finite(facing)):
            raise ValueError(f"a fix is a point [x, y] and a facing of finite numbers, not {point!r}, {facing!r}")
        check = None
        if self.fix is not None:
            carried = self._tracked(pose)
            distance_px = None if carried.point is None else math.hypot(point[0] - carried.point[0],
                                                                         point[1] - carried.point[1])
            check = FixCheck(carried, distance_px, None if distance_px is None else distance_px * self.m_per_px,
                             facing_difference(facing_of(facing), carried.facing), carried.walked_m)
        new = Tracker(self.picture, self.m_per_px, Fix((float(point[0]), float(point[1])), facing_of(facing), pose), pose, 0.0)
        return new, check

    def lost(self, pose: Pose | None = None) -> "Tracker":
        """The agent does not know: the fix is dropped."""
        return Tracker(self.picture, self.m_per_px, None, pose if pose is not None else self.last, 0.0)

    def moved(self, pose: Pose) -> "Tracker":
        """The odometry after one action: the metres since the fix grow by its displacement."""
        walked = self.walked_m + (0.0 if self.last is None or self.fix is None else _distance(self.last, pose))
        return Tracker(self.picture, self.m_per_px, self.fix, pose, walked)


def _distance(a: Pose, b: Pose) -> float:
    return math.hypot(b.x_m - a.x_m, b.y_m - a.y_m)


def on_picture(point: Sequence[float], picture: Sequence[int]) -> bool:
    """The point lies on the picture (width, height), its edges included."""
    return 0 <= point[0] <= picture[0] and 0 <= point[1] <= picture[1]


@dataclass(frozen=True)
class FromStart:
    """The robot's pose by its own odometry measured from the trip's start: ``ahead_m`` along the way it first faced (negative:
    behind), ``right_m`` to the right of that way (negative: left), ``facing`` degrees clockwise from that way, 0 <= f < 360."""
    ahead_m: float
    right_m: float
    facing: float


def from_start(origin: Pose, pose: Pose) -> FromStart:
    """The odometry ``pose`` measured from the trip's first pose ``origin`` (module docstring): ``carry`` of a fix at
    ``origin`` with facing 0 and one metre a pixel, its point (right, minus ahead)."""
    (right, minus_ahead), facing = carry(Fix((0.0, 0.0), 0.0, origin), pose, 1.0)
    return FromStart(-minus_ahead, right, facing)


@dataclass(frozen=True)
class Start:
    """Where the trip started by a fix: ``point`` on the picture (None without a scale), ``facing`` the way the robot first
    faced, clockwise from the picture's up, and ``inside`` (None without a point)."""
    point: tuple[float, float] | None
    facing: float
    inside: bool | None


def start_of(fix: Fix, origin: Pose, m_per_px: float | None, picture: Sequence[int]) -> Start:
    """The fix carried back to the trip's first odometry pose ``origin`` (``carry``): where the trip started by it. A point off
    the picture is kept as it is, never clipped (``inside`` False)."""
    point, facing = carry(fix, origin, m_per_px)
    return Start(point, facing, None if point is None else on_picture(point, picture))
