"""Deterministic point controller with the blocked check (hm4 DESIGN §4; every harness walks with it).

A leg turns in place to its target bearing, then walks in steps of ``WalkLimits.step_m`` until ``cap_m`` is walked.
Before each step the straight-ahead corridor of the step is read from the shared measured perception
(``adapter.perception(observation_id)``). A clear step is walked without any model call. When the corridor holds
measured obstacle points (or, under a declared robot capability, terrain beyond it), the blocked check's decision
model (Jev by default; ``blocked_check``) chooses ``continue``, ``go_around_left``, ``go_around_right`` or ``blocked``
from typed numeric state. A go-around is a bounded sidestep:
turn ``go_around_turn_deg`` to the side, walk one step, then turn back to the leg heading by odometry. After a go-around an
approach that knows its target point (a range, ``_Walk.target_xy``) aims at it again (round 3 T7): its heading becomes the
bearing from where the robot stands to that point, and what is left to walk the distance to it less the stop distance, within
the approach's cap. A leg, a look and an approach with no range keep their heading and distance; no walk re-aims without a
go-around.

A body that stops itself (the point: its refused move ends a walk) declares no look-ahead (``look_ahead`` false, the
body's method files): depth against a level plane reads rising ground as an obstacle, and that body needs no warning. It
walks every step, and only a refused one asks the blocked check, without ``continue``, for a way past what stopped it. A
sidestep the body refuses at once does not end the walk and is not offered again until it has moved on.

Every motion is one shared ``Action(bearing, distance, observation_id)`` grounded in the latest capture, and every
motion is followed by a fresh capture. ``walked_m`` is the path length by odometry and counts sidesteps too; the cap
bounds that path length. The executor's own stop (a walk ending ``blocked``, ``stuck`` or ``timeout``) also ends the leg
as ``blocked``, on a body with a look-ahead. Nothing here reads world poses or simulator truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping

from .blocked_check import CHOICES, BlockedCheck, BlockedCheckError
from .pixel_targets import PixelTarget, pixel_height, pixel_target
from .runtime import Action, ContractError, Observation, wrap_deg

EXECUTOR_STOP_ENDINGS = ("blocked", "stuck", "timeout")
TERRAIN_BLOCKS = ("rise_beyond_capability", "drop_beyond_capability")

LegEnding = Literal["cap_reached", "end_condition", "blocked", "turned", "error"]


@dataclass(frozen=True)
class LegSpec:
    """A progress leg toward the next landmark of the topology route (PLAN)."""
    toward_node: str             # next landmark/junction node of the route
    target_kind: Literal["visible_point", "bearing"]
    view_id: str | None          # for visible_point: the view and pixel of the target
    pixel: tuple[float, float] | None
    bearing_deg: float | None    # for bearing: CW+ from the current heading
    cap_m: float                 # distance cap, chosen by the model per leg (<= protocol maximum)
    expected_end_view: str       # what should be visible when the leg ends (the leg's prediction)
    runner_up_cue: str | None    # one cue that would favour the runner-up hypothesis
    route_text: str              # the topology route the leg belongs to, as the model stated it


@dataclass(frozen=True)
class Investigation:
    """An information action (DECIDE = investigate)."""
    kind: Literal["approach", "look"]
    view_id: str | None          # approach: target view + pixel; stops stop_distance_m before it
    pixel: tuple[float, float] | None
    stop_distance_m: float | None
    bearing_deg: float | None    # look: turn in place by this bearing (CW+)
    predictions: dict[str, str]  # hypothesis region -> what this check should show under it
    changes_choice: str          # which next-leg choice the result would change (required)
    cap_m: float | None = None   # approach: walk at most this far (> 0), never past WalkLimits.approach_cap_m; None: that cap


@dataclass(frozen=True)
class LegOutcome:
    """What the executor reports after a leg, an approach or a look."""
    ending: LegEnding
    walked_m: float
    observation_id: str          # fresh capture at the end (the next stop's views)
    blocked_note: str | None
    jev_calls: int
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class WalkLimits:
    """The bounds of one controller: a step, a leg, an approach, the go-arounds of a leg, the Jev calls of the trip.

    A harness may set them from its own budgets; the defaults are the controller's own settings when it sets none: the
    values the point controller was fixed with (a 2.0 m step, a 60 m leg cap, a 20 m approach cap, 3 go-arounds per
    leg; from hm4 DESIGN §7, git history) and a Jev-call budget of 600."""
    step_m: float = 2.0
    max_leg_cap_m: float = 60.0
    approach_cap_m: float = 20.0
    max_go_arounds_per_leg: int = 3
    max_jev_calls: int = 600


@dataclass(frozen=True)
class ControllerParams:
    """The controller's own constants (the per-run bounds are ``WalkLimits``)."""
    go_around_turn_deg: float = 60.0       # sidestep direction, each side
    jev_corridor_span_deg: float = 90.0    # corridors given to Jev: |bearing| <= this
    clear_corridor_span_deg: float = 60.0  # blocked notes name clear corridors within |bearing| <= this
    detection_range_m: float = 8.0         # detections given to Jev / named in notes: range <= this (or unknown)
    max_detections: int = 6                # at most this many detections, nearest first
    min_step_m: float = 0.2                # a remaining distance below this ends the walk
    turn_tolerance_deg: float = 0.5        # a target bearing within this of the heading needs no initial turn
    realign_deg: float = 5.0               # heading drift above this is turned out before the next step
    depth_window_px: int = 1               # pixel range: median depth in a (2w+1)^2 window
    default_stop_distance_m: float = 1.0   # approach without stop_distance_m stops this far before the target


_VIEW_BEARING = re.compile(r"_b(\d{3})$")


def frame_for_view(observation: Observation, view_id: str | None):
    """The current capture's frame for a view id, its own camera's, in this order: the camera whose id is the view id; else the
    camera whose id plus a bearing suffix is the view id (``<camera>_bNNN``, the stored form of a camera whose id carries no bearing,
    ``memory.view_id_for``), at that bearing; else the one frame at the view id's bearing (``*_bNNN``: stored views may be named by
    bearing, e.g. ``right_b090``), only when exactly one frame has it. Two frames at that bearing with no id matching is an error,
    never the first of them (round 3 T5: a pitched camera beside a level one at one bearing). ValueError when none is found."""
    frames = observation.frames
    frame = next((f for f in frames if f.camera_id == view_id), None)
    if frame is not None:
        return frame
    match = _VIEW_BEARING.search(view_id or "")
    if not match:
        raise ValueError(f"view {view_id!r} is not in the current capture")
    bearing = int(match.group(1)) % 360
    stem = view_id[:match.start()]
    own = [f for f in frames if f.camera_id == stem and not _VIEW_BEARING.search(f.camera_id)
           and round(f.bearing_deg) % 360 == bearing]
    if len(own) == 1:
        return own[0]
    at = [f for f in frames if round(f.bearing_deg) % 360 == bearing]
    if len(at) == 1:
        return at[0]
    if at:
        raise ValueError(f"view {view_id!r} names no camera of the capture, and {len(at)} frames are at bearing {bearing}: "
                         f"{', '.join(f.camera_id for f in at)}")
    raise ValueError(f"view {view_id!r} is not in the current capture")


@dataclass
class _Walk:
    """Mutable bookkeeping of one leg or approach."""
    kind: str
    heading_rad: float                     # leg heading in odometry (CCW+), fixed at the start
    distance_m: float                      # path length to walk
    observation: Observation
    details: dict
    walked_m: float = 0.0
    jev_calls: int = 0
    go_arounds: int = 0
    steps: list = field(default_factory=list)
    refused_sides: set = field(default_factory=set)   # no look-ahead: sidesteps refused where the body stands
    target_xy: tuple | None = None         # an approach's target point in odometry (x, y), fixed at its start; None: no range
    stop_m: float = 0.0                    # an approach: how far short of target_xy it stops
    cap_m: float | None = None             # an approach: the most it walks in all, sidesteps included (its approach_cap_m)

    @property
    def remaining_m(self) -> float:
        return self.distance_m - self.walked_m


class DepthTap:
    """Wraps a shared sensory provider and keeps the latest capture's depth frames (executor side only).

    ``DepthHarnessAdapter`` measures depth inside ``capture`` and keeps only the derived perception. The tap passes
    every call through unchanged and additionally retains the depth frames of the latest measured observation, so a
    pixel target's range can be read from depth. Depth never reaches a model.
    """

    def __init__(self, provider: Any):
        self.provider = provider
        self.observation_id: str | None = None
        self.frames: dict[str, Any] = {}

    def __getattr__(self, name: str):
        return getattr(self.provider, name)

    def measure(self, observation_id, frames, rgb_frames=(), accounting=None):
        self.observation_id, self.frames = None, {}
        result = self.provider.measure(observation_id, frames, rgb_frames=rgb_frames, accounting=accounting)
        self.observation_id, self.frames = observation_id, {frame.camera_id: frame for frame in frames}
        return result

    def depth_frame(self, observation_id: str, camera_id: str):
        return self.frames.get(camera_id) if observation_id == self.observation_id else None


class TappedAdapter:
    """A shared ``DepthHarnessAdapter`` with a ``DepthTap`` on its provider; otherwise a transparent proxy."""

    def __init__(self, adapter: Any):
        self.adapter = adapter
        self.tap = DepthTap(adapter.provider)
        adapter.provider = self.tap

    def __getattr__(self, name: str):
        return getattr(self.adapter, name)

    def capture(self) -> Observation:
        return self.adapter.capture()

    def execute(self, action: Action):
        return self.adapter.execute(action)

    def perception(self, observation_id: str):
        return self.adapter.perception(observation_id)

    def depth_frame(self, observation_id: str, camera_id: str):
        return self.tap.depth_frame(observation_id, camera_id)

    def close(self) -> None:
        self.adapter.close()


class PointController:
    """Executor over a shared measured adapter (``capture``, ``execute``, ``perception``; optional ``depth_frame``).

    ``jev_checker.check(state, choices)`` returns at least ``{choice, probabilities, confidence, record_path}`` and
    raises ``BlockedCheckError`` for an unusable reply. ``record(kind, **data)`` receives controller events.
    ``last_observation`` is the shared Observation whose id the latest outcome reports. ``look_ahead`` False: the body
    stops itself (module text).
    """

    def __init__(self, adapter: Any, jev_checker: Any, limits: WalkLimits, *,
                 record: Callable[..., Any] | None = None, params: ControllerParams | None = None,
                 look_ahead: bool = True):
        self.adapter, self.jev, self.limits = adapter, jev_checker, limits
        self.look_ahead = look_ahead
        self.params = params or ControllerParams()
        self._records: list[Callable[..., Any]] = [record] if record is not None else []
        self.jev_calls_total = 0
        self.last_observation: Observation | None = None

    # -- adapter plumbing --------------------------------------------------------------------------------------

    def record(self, kind: str, **data) -> None:
        for target in self._records:
            target(kind, **data)

    def set_record(self, record: Callable[..., Any]) -> None:
        """Send the controller's records to ``record`` too, after the targets it already has (the one given at
        construction first): how a trip opened after its executor receives the blocked check's verdicts
        (``mapnav_agent.events.record_blocked_checks``)."""
        if not callable(record):
            raise ContractError("a controller's record target must be callable")
        self._records.append(record)

    def capture(self) -> Observation:
        self.last_observation = self.adapter.capture()
        return self.last_observation

    def open_door(self) -> dict:
        """The door action (fw-27 (1)) through the adapter: {"opened", "reason"}; recorded (``door``). The robot does
        not move. A door it opens changes the world, so the controller then takes a fresh capture (its rule for every
        action: one action, then a fresh capture): the next leg plans on the open doorway, never on the capture taken
        while the leaf stood, and ``last_observation`` keeps its odometry. A refused call changes nothing and captures
        nothing."""
        out = self.adapter.open_door()
        self.record("door", **out)
        if out.get("opened"):
            self.capture()
        return out

    def close(self) -> None:
        self.adapter.close()

    def _execute(self, observation: Observation, bearing_deg: float, distance_m: float):
        """One grounded action, then a fresh capture."""
        action = Action(wrap_deg(bearing_deg), max(0.0, distance_m), observation.id)
        result = self.adapter.execute(action)
        return result, self.capture()

    def depth_frame(self, observation_id: str, camera_id: str):
        """The depth of a camera of the capture the robot stands at, for a tool of a run whose type of input holds depth
        (its ``tool_input`` option, ``mapnav_agent.tool_inputs``); None when none was kept. It reaches a model only
        through what that tool answers."""
        return self._depth(observation_id, camera_id)

    def _depth(self, observation_id: str, view_id: str):
        lookup = getattr(self.adapter, "depth_frame", None)
        return lookup(observation_id, view_id) if callable(lookup) else None

    @staticmethod
    def _relative(heading_rad: float, observation: Observation) -> float:
        """CW+ bearing from the observation's heading to ``heading_rad``."""
        return wrap_deg(math.degrees(observation.odom.yaw_rad - heading_rad))

    @property
    def keeps_depth(self) -> bool:
        """Whether the adapter keeps a capture's depth (``depth_frame``: a ``TappedAdapter``, ``connect``'s ``depth_tap``), so a
        pixel target's range can come from measured depth."""
        return callable(getattr(self.adapter, "depth_frame", None))

    def target(self, view_id: str | None, pixel, observation: Observation) -> PixelTarget:
        """Where a pixel of a view of ``observation`` lies from the robot at that capture (``pixel_targets.pixel_target``: the
        measured depth at the pixel first, else level ground, else a bearing alone; its ``range_source`` says which), as an
        approach of that view and pixel would aim at it. No motion, no capture, no record. ValueError for a view the capture
        does not hold or a pixel outside it."""
        return self._target("visible_point", view_id, pixel, None, observation)

    def point_height(self, view_id: str, pixel, observation: Observation) -> float | None:
        """The height above the level ground of the point a pixel of a view of ``observation`` shows, by its measured depth
        (``pixel_targets.pixel_height``: the same frame, ray and depth as ``target``); None without a depth return there. No motion,
        no capture, no record. ValueError for a view the capture does not hold or a pixel outside it."""
        frame = frame_for_view(observation, view_id)
        return pixel_height(view_id, frame.calibration, pixel, depth=self._depth(observation.id, frame.camera_id),
                            depth_window_px=self.params.depth_window_px)

    # -- public actions ----------------------------------------------------------------------------------------

    def run_leg(self, leg: LegSpec, observation: Observation) -> LegOutcome:
        self.last_observation = observation
        try:
            target = self._target(leg.target_kind, leg.view_id, leg.pixel, leg.bearing_deg, observation)
            cap = min(float(leg.cap_m), self.limits.max_leg_cap_m)
            if not cap > 0:
                raise ValueError("a leg needs a positive cap_m")
        except (ValueError, TypeError) as exc:
            return self._invalid(observation, "leg", exc)
        details = {"target": target.to_dict(), "cap_m": cap, "toward_node": leg.toward_node}
        return self._walk(_Walk("leg", self._heading(observation, target), cap, observation, details))

    def investigate(self, inv: Investigation, observation: Observation) -> LegOutcome:
        self.last_observation = observation
        if inv.kind == "look":
            if inv.bearing_deg is None:
                return self._invalid(observation, "look", ValueError("look needs bearing_deg"))
            result, final = self._execute(observation, inv.bearing_deg, 0.0)
            turned = None if result.turn is None else -result.turn.odom_turn_deg
            self.record("look", bearing_deg=inv.bearing_deg, odom_turn_deg_cw=turned, observation_id=final.id)
            return LegOutcome("turned", 0.0, final.id, None, 0,
                              {"kind": "look", "commanded_deg": inv.bearing_deg, "turned_deg": turned})
        try:
            target = self._target("visible_point", inv.view_id, inv.pixel, None, observation)
        except (ValueError, TypeError) as exc:
            return self._invalid(observation, "approach", exc)
        stop = self.params.default_stop_distance_m if inv.stop_distance_m is None else float(inv.stop_distance_m)
        cap = self.limits.approach_cap_m
        if inv.cap_m is not None:
            if not (isinstance(inv.cap_m, (int, float)) and not isinstance(inv.cap_m, bool) and math.isfinite(inv.cap_m)
                    and inv.cap_m > 0):
                return self._invalid(observation, "approach", ValueError("an approach's cap_m is a positive number of metres"))
            cap = min(cap, float(inv.cap_m))
        distance = cap if target.range_m is None else min(cap, max(0.0, target.range_m - stop))
        details = {"target": target.to_dict(), "stop_distance_m": stop, "approach_distance_m": distance,
                   "approach_cap_m": cap}
        heading = self._heading(observation, target)
        point = None if target.range_m is None else (observation.odom.x_m + target.range_m * math.cos(heading),
                                                     observation.odom.y_m + target.range_m * math.sin(heading))
        return self._walk(_Walk("approach", heading, distance, observation, details, target_xy=point, stop_m=stop, cap_m=cap))

    # -- targets -----------------------------------------------------------------------------------------------

    def _target(self, kind: str, view_id: str | None, pixel, bearing_deg: float | None,
                observation: Observation) -> PixelTarget:
        if kind == "bearing":
            if bearing_deg is None or not math.isfinite(float(bearing_deg)):
                raise ValueError("a bearing target needs a finite bearing_deg")
            return PixelTarget("", (0.0, 0.0), wrap_deg(float(bearing_deg)), None, "none")
        if kind != "visible_point" or pixel is None or len(pixel) != 2:
            raise ValueError("a visible_point target needs a view_id and a pixel (u, v)")
        frame = frame_for_view(observation, view_id)
        return pixel_target(view_id, frame.calibration, pixel, depth=self._depth(observation.id, frame.camera_id),
                            depth_window_px=self.params.depth_window_px)

    @staticmethod
    def _heading(observation: Observation, target: PixelTarget) -> float:
        return observation.odom.yaw_rad - math.radians(target.bearing_deg)

    def _invalid(self, observation: Observation, kind: str, exc: Exception) -> LegOutcome:
        self.record("action_invalid", action=kind, error=str(exc))
        return LegOutcome("error", 0.0, observation.id, None, 0, {"kind": kind, "error": str(exc)})

    # -- walking -----------------------------------------------------------------------------------------------

    def _walk(self, walk: _Walk) -> LegOutcome:
        p = self.params
        self.record(f"{walk.kind}_start", heading_bearing_deg=self._relative(walk.heading_rad, walk.observation),
                    distance_m=walk.distance_m, **walk.details)
        if abs(self._relative(walk.heading_rad, walk.observation)) > p.turn_tolerance_deg:
            # Turned to even when nothing remains to walk (an approach already within its stop distance).
            stopped = self._turn_to(walk)
            if stopped:
                return stopped
        while walk.remaining_m >= p.min_step_m:
            step = min(self.limits.step_m, walk.remaining_m)
            if not self.look_ahead:
                stopped = self._felt_step(walk, step)
                if stopped:
                    return stopped
                continue
            perception = self.adapter.perception(walk.observation.id)
            obstruction = self._obstruction(perception, step, within=self._sweep_end(step) if walk.kind == "approach" else None)
            entry = {"observation_id": walk.observation.id, "step_m": step, "obstruction": obstruction}
            walk.steps.append(entry)
            if obstruction is not None:
                choice = self._decide(walk, perception, step, entry)
                if choice == "blocked":
                    return self._end(walk, "blocked", entry["note"])
                if choice in ("go_around_left", "go_around_right"):
                    stopped = self._go_around(walk, choice, step, entry)
                    if stopped:
                        return stopped
                    continue
            stopped = self._step(walk, 0.0, step, entry)
            if stopped:
                return stopped
            if abs(self._relative(walk.heading_rad, walk.observation)) > p.realign_deg:
                stopped = self._turn_to(walk)
                if stopped:
                    return stopped
        return self._end(walk, "cap_reached", None)

    def _turn_to(self, walk: _Walk) -> LegOutcome | None:
        """Turn in place to the walk heading (by odometry); a turn that does not finish ends the walk."""
        bearing = self._relative(walk.heading_rad, walk.observation)
        result, walk.observation = self._execute(walk.observation, bearing, 0.0)
        walk.steps.append({"turn_deg": round(bearing, 2), "ending": result.ending})
        if result.ending != "done":
            return self._end(walk, "blocked", f"executor: turn ended {result.ending}; "
                             + self._describe(self.adapter.perception(walk.observation.id), self.limits.step_m))
        return None

    def _move(self, walk: _Walk, bearing: float, distance: float, entry: dict) -> tuple[Any, float]:
        """Walk (after an optional turn), keeping the books: (the executor's result, the distance moved)."""
        result, walk.observation = self._execute(walk.observation, bearing, distance)
        moved = result.walk.odom_distance_m if result.walk is not None else 0.0
        walk.walked_m += moved
        entry.update(commanded_m=distance, walked_m=round(moved, 3), ending=result.ending)
        self.record("step", bearing_deg=bearing, commanded_m=distance, walked_m=moved, ending=result.ending,
                    observation_id=walk.observation.id)
        return result, moved

    def _step(self, walk: _Walk, bearing: float, distance: float, entry: dict) -> LegOutcome | None:
        """Walk (after an optional turn); an executor stop ends the walk as blocked with a note."""
        result, moved = self._move(walk, bearing, distance, entry)
        if result.ending in EXECUTOR_STOP_ENDINGS or (result.turn is not None and result.turn.ending != "done"):
            what = "turn" if result.walk is None else "walk"
            note = (f"executor safety stop: {what} ended {result.ending} after {moved:.1f} m of {distance:.1f} m; "
                    + self._describe(self.adapter.perception(walk.observation.id), self.limits.step_m))
            return self._end(walk, "blocked", note)
        return None

    def _go_around(self, walk: _Walk, choice: str, step: float, entry: dict) -> LegOutcome | None:
        walk.go_arounds += 1
        side = -1.0 if choice == "go_around_left" else 1.0
        sidestep = {"go_around": choice}
        walk.steps.append(sidestep)
        stopped = self._step(walk, side * self.params.go_around_turn_deg, step, sidestep)
        if stopped:
            return stopped
        self._reaim(walk, sidestep)
        return self._turn_to(walk)

    @staticmethod
    def _aims(walk: _Walk) -> bool:
        """Whether the walk aims at a point again after a go-around: an approach with a range and its cap."""
        return walk.kind == "approach" and walk.target_xy is not None and walk.cap_m is not None

    def _reaim(self, walk: _Walk, sidestep: dict) -> None:
        """After a go-around (module text): an approach with a target point aims at it again from where the robot stands, by
        odometry. Its heading becomes the bearing to the point, and its distance what it has walked plus the rest, the distance
        to the point less the stop distance (never below 0), held so that the whole walk stays within its cap (on a body with no
        look-ahead its sidestep is held to the cap too, ``_felt_step``: where less than ``min_step_m`` of cap is left at a refused move, the
        walk ends ``blocked`` with the executor's stop note, no check asked). The sidestep's entry keeps what it was given (``reaim``). A
        leg, a look and an approach with no range: nothing changes."""
        if not self._aims(walk):
            return
        odom = walk.observation.odom
        dx, dy = walk.target_xy[0] - odom.x_m, walk.target_xy[1] - odom.y_m
        away = math.hypot(dx, dy)
        if away > 1e-9:
            walk.heading_rad = math.atan2(dy, dx)
        rest = min(max(0.0, away - walk.stop_m), max(0.0, walk.cap_m - walk.walked_m))
        walk.distance_m = walk.walked_m + rest
        sidestep["reaim"] = {"heading_bearing_deg": round(self._relative(walk.heading_rad, walk.observation), 2),
                             "away_m": round(away, 3), "rest_m": round(rest, 3)}

    def _felt_step(self, walk: _Walk, step: float) -> LegOutcome | None:
        """One step of a body with no look-ahead (module text): it walks, and a refused move asks the blocked check."""
        p = self.params
        entry = {"observation_id": walk.observation.id, "step_m": step, "obstruction": None}
        walk.steps.append(entry)
        result, moved = self._move(walk, 0.0, step, entry)
        if moved >= p.min_step_m:
            walk.refused_sides.clear()
        if result.ending not in EXECUTOR_STOP_ENDINGS:
            if abs(self._relative(walk.heading_rad, walk.observation)) > p.realign_deg:
                return self._turn_to(walk)
            return None
        stop = f"executor safety stop: walk ended {result.ending} after {moved:.1f} m of {step:.1f} m; "
        entry["obstruction"] = stop.rstrip("; ")
        aside_m = step
        if self._aims(walk):        # its sidestep stays within its cap (``_reaim``); none fits: the body's stop ends the walk
            room = walk.cap_m - walk.walked_m
            if room < p.min_step_m:     # blocked, as every executor stop ends a walk; no check is asked, no way round is left
                return self._end(walk, "blocked", stop + self._describe(self.adapter.perception(walk.observation.id),
                                                                          self.limits.step_m))
            aside_m = min(step, room)
        offered = {name: text for name, text in CHOICES.items()
                   if name != "continue" and name not in walk.refused_sides}
        perception = self.adapter.perception(walk.observation.id)
        choice = self._decide(walk, perception, step, entry, offered)
        if choice == "blocked":
            return self._end(walk, "blocked", stop + self._describe(perception, self.limits.step_m))
        walk.go_arounds += 1
        sidestep = {"go_around": choice}
        walk.steps.append(sidestep)
        bearing = (-1.0 if choice == "go_around_left" else 1.0) * p.go_around_turn_deg
        _, aside = self._move(walk, bearing, aside_m, sidestep)
        if aside < p.min_step_m:
            walk.refused_sides.add(choice)
        else:
            walk.refused_sides.clear()
        self._reaim(walk, sidestep)
        return self._turn_to(walk)

    # -- measured evidence -------------------------------------------------------------------------------------

    @staticmethod
    def _corridors_at(perception: Any, distance: float) -> tuple[float, list]:
        """The corridor distance used for a step (smallest measured >= step, else the longest) and its corridors."""
        distances = sorted({c.distance_m for c in perception.corridors})
        if not distances:
            raise ContractError("local perception reports no corridors")
        chosen = next((d for d in distances if d >= distance - 1e-9), distances[-1])
        return chosen, sorted((c for c in perception.corridors if c.distance_m == chosen),
                              key=lambda c: c.bearing_deg)

    @staticmethod
    def _terrain_limit(perception: Any, bearing: float, distance: float) -> float | None:
        """Under a declared capability: where terrain beyond capability starts on this corridor, else None."""
        for row in getattr(perception, "assessments", ()) or ():
            if row.bearing_deg == bearing and row.distance_m == distance and (
                    row.terrain in TERRAIN_BLOCKS or row.semantic_veto):
                return row.free_distance_m
        return None

    def _sweep_end(self, step: float) -> float:
        """How far along the track a step of ``step`` metres sweeps: the step and its end disc, whose radius is the perception's own
        (``RobotGeometry.footprint_radius_m + safety_margin_m``, as ``perception``'s ``_in_volume`` reads it from its provider's
        geometry). ContractError when the adapter names no geometry."""
        geometry = (getattr(getattr(self.adapter, "provider", None), "geometry", None)
                    or getattr(self.adapter, "geometry", None))
        if geometry is None:
            raise ContractError("an approach's step is checked within its own sweep: the adapter's perception geometry is needed")
        return step + geometry.footprint_radius_m + geometry.safety_margin_m

    def _obstruction(self, perception: Any, step: float, within: float | None = None) -> str | None:
        """Words for what lies within the straight step, or None when the step is clear. A leg's step (``within`` None) is
        obstructed by what the corridor the step is checked at holds (the smallest measured corridor at or above the step, its end
        disc included). An approach's step (``within``: ``_sweep_end`` of the step) only by what lies within its own sweep: a
        measured obstacle, or a terrain limit, at most ``within`` metres along the track; past it, nearer the target than the
        step goes, is the approach's to stop short of, never an obstruction."""
        distance, corridors = self._corridors_at(perception, step)
        ahead = next((c for c in corridors if c.bearing_deg == 0), None)
        if ahead is None:
            raise ContractError("local perception has no straight-ahead corridor (bearing 0)")
        reasons = []
        if ahead.obstacle_point_count and (within is None or ahead.nearest_obstacle_m <= within):
            reasons.append(f"obstacle {ahead.nearest_obstacle_m:.1f} m ahead")
        terrain = self._terrain_limit(perception, 0, distance)
        if terrain is not None and within is not None and terrain > within:
            terrain = None
        if terrain is not None:
            reasons.append(f"terrain beyond capability {terrain:.1f} m ahead")
        return "; ".join(reasons) or None

    def _detections(self, perception: Any) -> list[dict]:
        semantics = getattr(perception, "semantics", None)
        rows = [] if semantics is None else [
            {"category": o.category, "bearing_deg": round(o.bearing_deg, 1),
             "range_m": None if o.range_m is None else round(o.range_m, 2)}
            for o in semantics.objects if o.range_m is None or o.range_m <= self.params.detection_range_m]
        rows.sort(key=lambda row: math.inf if row["range_m"] is None else row["range_m"])
        return rows[:self.params.max_detections]

    def _describe(self, perception: Any, step: float) -> str:
        """Plain words from the measurements: what is ahead, what was detected, which corridors are clear."""
        p = self.params
        distance, corridors = self._corridors_at(perception, step)
        straight = [c for c in perception.corridors if c.bearing_deg == 0 and c.nearest_obstacle_m is not None]
        parts = [f"obstacle {min(c.nearest_obstacle_m for c in straight):.1f} m ahead" if straight
                 else f"no obstacle measured ahead within {max(c.distance_m for c in perception.corridors):g} m"]
        detections = self._detections(perception)
        if detections:
            parts.append("detections: " + ", ".join(
                f"{d['category']} {'range unknown' if d['range_m'] is None else format(d['range_m'], '.1f') + ' m'}"
                f" at {d['bearing_deg']:+.0f} deg" for d in detections))
        clear = [c.bearing_deg for c in corridors if abs(c.bearing_deg) <= p.clear_corridor_span_deg
                 and not c.obstacle_point_count and self._terrain_limit(perception, c.bearing_deg, distance) is None]
        span = f"±{p.clear_corridor_span_deg:g} deg"
        parts.append(f"clear {distance:g} m corridors within {span} at "
                     + ", ".join(f"{b:+.0f}" for b in clear) + " deg" if clear
                     else f"no clear corridor within {span}")
        return "; ".join(parts)

    def _state(self, walk: _Walk, perception: Any, step: float) -> dict:
        """Jev's typed numeric state; bearings CW+ relative to the current heading."""
        p = self.params
        distance, corridors = self._corridors_at(perception, step)
        terrain = getattr(perception, "capability", None) is not None
        rows = []
        for c in corridors:
            if abs(c.bearing_deg) <= p.jev_corridor_span_deg:
                row = {"bearing_deg": c.bearing_deg, "nearest_obstacle_m": None if c.nearest_obstacle_m is None
                       else round(c.nearest_obstacle_m, 2),
                       "measured_free_fraction": round(c.measured_free_fraction, 3),
                       "unobserved_fraction": round(c.unobserved_fraction, 3)}
                if terrain:
                    limit = self._terrain_limit(perception, c.bearing_deg, distance)
                    row["terrain_beyond_capability_m"] = None if limit is None else round(limit, 2)
                rows.append(row)
        return {"target_bearing_deg": round(self._relative(walk.heading_rad, walk.observation), 1),
                "step_m": round(step, 2), "corridor_distance_m": distance, "corridors": rows,
                "detections": self._detections(perception), "go_around_turn_deg": p.go_around_turn_deg,
                "go_arounds_used": walk.go_arounds,
                "go_arounds_left": self.limits.max_go_arounds_per_leg - walk.go_arounds}

    def _decide(self, walk: _Walk, perception: Any, step: float, entry: dict,
                choices: Mapping[str, str] = CHOICES) -> str:
        """Jev's choice among ``choices`` for an obstructed step; sets ``entry['note']`` when the answer is blocked."""
        description = self._describe(perception, step)
        if walk.go_arounds >= self.limits.max_go_arounds_per_leg:
            # Only continue (if clear) or blocked remain, and this step is not clear: no call is needed.
            entry["note"] = (f"go-around budget used ({walk.go_arounds} of "
                             f"{self.limits.max_go_arounds_per_leg}); {description}")
            return "blocked"
        if set(choices) == {"blocked"}:
            entry["note"] = f"the body refused both sidesteps; {description}"
            return "blocked"
        if self.jev_calls_total >= self.limits.max_jev_calls:
            entry["note"] = f"Jev call budget used ({self.limits.max_jev_calls}); {description}"
            return "blocked"
        state = self._state(walk, perception, step)
        self.jev_calls_total += 1
        walk.jev_calls += 1
        try:
            reply = self.jev.check(state, choices)
        except BlockedCheckError as exc:
            entry["jev"] = {"error": str(exc), "record_path": exc.record_path}
            entry["note"] = f"Jev reply unusable; {description}"
            self.record("jev", state=state, error=str(exc), record_path=exc.record_path)
            return "blocked"
        choice = reply["choice"]
        entry["jev"] = {"choice": choice, "confidence": reply.get("confidence"),
                        "record_path": reply.get("record_path")}
        self.record("jev", state=state, choice=choice, probabilities=reply.get("probabilities"),
                    confidence=reply.get("confidence"), record_path=reply.get("record_path"),
                    usage=reply.get("usage"), model=reply.get("model"))
        if choice == "blocked":
            entry["note"] = f"Jev judged blocked: {description}"
        return choice

    def _end(self, walk: _Walk, ending: str, note: str | None) -> LegOutcome:
        details = {"kind": walk.kind, **walk.details, "go_arounds": walk.go_arounds, "steps": walk.steps,
                   "heading_error_deg": round(self._relative(walk.heading_rad, walk.observation), 2)}
        if walk.target_xy is not None:      # an approach with a range: how far its target is where the robot stopped, by odometry
            odom = walk.observation.odom
            details["left_m"] = math.hypot(walk.target_xy[0] - odom.x_m, walk.target_xy[1] - odom.y_m)
        self.record(f"{walk.kind}_end", ending=ending, walked_m=walk.walked_m, jev_calls=walk.jev_calls,
                    blocked_note=note, observation_id=walk.observation.id)
        self.last_observation = walk.observation
        return LegOutcome(ending, round(walk.walked_m, 3), walk.observation.id, note, walk.jev_calls, details)


def connect(adapter_config: Mapping[str, Any], *, ledger: Any, blocked_check: Mapping[str, str] | None = None,
            limits: WalkLimits, records_dir: str | Path, record: Callable[..., Any] | None = None,
            params: ControllerParams | None = None, depth_tap: bool = True,
            checker: Any = None) -> PointController:
    """Build the shared measured adapter, the blocked check and the controller from a harness's adapter config.

    ``adapter_config`` has the shape the runner writes (``socket_path``, ``geometry``, ``semantics``, ``capability``,
    ``look_ahead``, whether the controller reads depth before each step: true unless the body declares otherwise;
    optionally the other ``connect_depth_harness`` options). The capability is validated with the shared
    ``robot_capability`` and passed as an object. ``blocked_check`` is the run's ``blocked_check`` role, resolved
    (``{model, backend}``: the model and its provider). The blocked check reads its credential from its provider's
    environment variable (``decisions.PROVIDERS``; checked before the simulator is connected) and records under
    ``<records_dir>/jev_calls``. With
    ``depth_tap`` the adapter's provider keeps the latest capture's depth, so a pixel target's range can be read from
    it (a harness whose legs never aim at a pixel passes False: the adapter keeps depth for its obstacle perception
    only). ``checker``, given instead of ``blocked_check``, is a blocked check that calls no model
    (``blocked_check.RuleBlockedCheck``, the reference bounds'): no decision model, no key, no record folder; exactly
    one of the two is given.
    """
    from .perception import connect_depth_harness
    from .robot import robot_capability
    options = dict(adapter_config)
    look_ahead = options.pop("look_ahead", True)
    if not isinstance(look_ahead, bool):
        raise ContractError("look_ahead must be true or false")
    capability = robot_capability(options.pop("capability", None))
    if capability is not None and options.get("provider") is None:
        options["capability"] = capability
    if (blocked_check is None) == (checker is None):
        raise ContractError("give the blocked check's model (blocked_check) or a check that calls none (checker), "
                            "not both")
    jev = checker if checker is not None else BlockedCheck(blocked_check["model"], provider=blocked_check["backend"],
                                                           record_dir=Path(records_dir) / "jev_calls", ledger=ledger)
    jev.preflight()
    adapter = connect_depth_harness(ledger=ledger, **options)
    return PointController(TappedAdapter(adapter) if depth_tap else adapter, jev, limits, record=record,
                           params=params, look_ahead=look_ahead)
