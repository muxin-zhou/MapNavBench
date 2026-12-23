"""Motion core of the point body (pure Python and NumPy; the scene comes in through a ``World``).

A collision-aware, terrain-following point. Its state is (x, y, yaw, h), h the height of the surface it stands on; its
body is an upright capsule of ``radius_m`` and ``height_m``, standing ``clearance_m`` over that surface, whose sweeps
look ``clearance_m`` beyond each move, so that it keeps clear of what it walks by (sweeps are not exact: in 460 random
worlds the deepest overlap was 3.3 mm, in one, and nothing passed through a solid); its cameras hang ``base_height_m``
above h. Nothing tilts. A turn from rest sweeps nothing. Right after a walk the walking velocity keeps decaying through
the turn, so its small moves are validated like any other (a 90 degree turn: about 480 sweeps and 1 mm moved), and a
refusal among them changes nothing: the turn goes on, and a turn is never refused. Each control step it

1. turns the body-velocity command into its actual velocity through a first-order response (``velocity_tau_s``) and
   the speed limits;
2. integrates the candidate position and heading, at most ``sample_spacing_m`` at a time, and validates each increment
   by itself; no position is ever set without its swept check;
3. sweeps the body sideways, as three spheres (bottom, middle, top), where it stands. Where that hits something it
   lifts the body, first by a sphere sweep up, so a ceiling limits the lift, at most what a riser of ``max_step_up_m``
   needs, and sweeps again: a stair's riser is a step, not a wall, and a riser higher than the limit stops the sweep;
4. slides along what stopped it when it meets it at a glancing angle (``slide_limit_deg``), else refuses the move. So a
   walk is not always straight, and a walk along a wall takes longer than a straight one (the executor counts distance
   along the heading);
5. settles: a sweep of the bottom sphere straight down, no further than ``max_step_down_m`` below h, gives the new h.
   So h changes only by a step from the surface it stands on, connected tick by tick: it cannot snap to another floor
   over or under it, and it needs no map of the walkable surfaces. It rises to keep ``clearance_m`` over what is under
   it only as far as there is room over it (a sweep up): under a low ceiling it keeps what clearance fits, so ground
   that rises by a rounding error there never holds it;
6. checks the landing with a ray under its centre: ground within the step down below it, or, for a crack the body
   bridges, on two opposite sides of its ring. Else it refuses the move at the edge, naming an excessive drop or no
   support. The same check limits a riser it walks up, whose foot lies under its centre until it is over the top: with
   ``max_step_down_m`` under what ``max_step_up_m``'s lift reaches, one number decides a step both ways. A surface
   steeper than ``max_slope_deg`` is walked only until it has risen a step over the last walkable ground (a kerb's
   bevel, a rough triangle), which its sphere's rim overshoots on a long bevel: about 0.45 m at 55 degrees, 0.48 at 60,
   0.61 at 70, against a limit of 0.35. Such a bevel can be one-way: walked down, refused ``too_steep`` going back.

A refused move stays where it is and stops the walking velocity; ``refusal`` holds why until the next step, which is how
the executor ends a walk (``move_refusal`` of the backends). A triangle counts from either side: a mesh's winding does
not decide what is solid. A sphere that starts in contact is asked again a little smaller, so that a body never sticks
to what it touches: it can leave and go no deeper. Two checks keep that true where a sweep is blind: PhysX's passes over
a triangle whose plane holds the sweep's direction (a level sheet met edge on) and one of a few square millimetres,
though its overlap query does not. So along a sphere's way its overlap is asked too (``_contact``); and no
position is set at which the smaller body is inside the scene, whatever the sweeps said (``_advance``). And the way it
came is never refused (``_way_back``): the sweeps look ahead of a move and not behind it, so between leaves or chair
legs each heading may meet something, the way it came too. Where they refuse an increment that points to a place where
the body has stood, it goes there, so any walk can be taken back. Nothing here models legs, gait, balance, slip or
controller tracking, and nothing reads a goal, a route, a map or the scene beyond the ``World`` queries.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from typing import Callable, Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple

import numpy as np

LABEL = ("a collision-aware point with no robot in the simulator: an upright capsule that walks ramps, kerbs and "
         "stairs and stops only at solids, gaps and drops; not a legged-robot result")
OBSTACLE, LOW_CEILING, NO_SUPPORT, EXCESSIVE_DROP, TOO_STEEP = ("obstacle", "low_ceiling", "no_support",
                                                                "excessive_drop", "too_steep")
REFUSALS = (OBSTACLE, LOW_CEILING, NO_SUPPORT, EXCESSIVE_DROP, TOO_STEEP)    # why a move is refused
UP, DOWN = (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
LIFT_SHARES = (0.25, 0.5, 1.0)          # the lifts tried, as shares of the riser's: the lowest that passes under a beam
DROP_SCAN_M = 100.0                     # how far a refused landing's ray looks, to tell a drop from no support at all
REACH = 1e-6                            # a window's last bit, so a surface exactly at its end counts
FIRST_BY_M = 1e-3                       # a sphere over the bottom one met it first by more than this: it is overhead
SKIN_M = 1e-3                           # a sphere may be this far into what it touches where its sweep ends: rounding
TILT = 0.02                             # a level sweep asked again this much off level sees a level sheet's edge


class Surface(NamedTuple):
    """What a downward ray found: the height of an upward-facing surface, the vertical part of its normal, its name."""
    z: float
    normal_z: float
    collider: str


class SweepHit(NamedTuple):
    """Where a sweep first touched the scene: how far it got (0: it started in contact, its normal then against the
    sweep), the contact's normal, the collider's name."""
    distance: float
    normal: Tuple[float, float, float]
    collider: str


class World(Protocol):
    """The scene, as the point queries it. Implementations exclude what is not the scene (a self-check's probe)."""

    def ray_down(self, x: float, y: float, z_from: float, length: float) -> Optional[Surface]:
        """The highest surface a downward ray from (x, y, z_from) meets within ``length``, from either side. A hit at
        the ray origin does not count."""

    def sweep_sphere(self, center: Sequence[float], radius: float, direction: Sequence[float],
                     distance: float) -> Optional[SweepHit]:
        """The first contact of a sphere moved from ``center`` along the unit ``direction``, at most ``distance``, a
        triangle counting from either side."""

    def overlap_sphere(self, center: Sequence[float], radius: float) -> List[str]:
        """Identifiers of the colliders that intersect the sphere."""


class CarrierError(RuntimeError):
    """The point cannot be placed: no ground under the start, or its body already overlaps the scene."""

    def __init__(self, msg: str, info: Optional[dict] = None):
        super().__init__(msg)
        self.msg = msg
        self.info = dict(info or {})


@dataclass(frozen=True)
class CarrierParams:
    radius_m: float             # the upright capsule's radius
    height_m: float             # its total height, from the surface it stands on; at most 4 x radius_m, three spheres
    base_height_m: float        # the point's origin above that surface (the camera mount height)
    max_step_up_m: float        # how high a riser its lift clears
    max_step_down_m: float      # the deepest ledge it steps down, and under that lift the highest riser it walks up
    max_slope_deg: float        # the steepest surface it walks on further than a step
    clearance_m: float = 0.01   # how far it stands over its surface, and its sweeps look beyond each move
    slide_limit_deg: float = 45.0  # it slides along what it meets at this angle or less, and stops at a steeper one
    sample_spacing_m: float = 0.02  # the most it moves between two validated positions
    velocity_tau_s: float = 0.1  # first-order response of the actual velocity to the command
    max_speed_m_s: float = 0.6
    max_yaw_rate_rad_s: float = 1.0
    source: str = ""            # where the values come from

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "source":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{f.name} must be a finite number")
        for name in ("radius_m", "base_height_m", "max_step_up_m", "clearance_m", "sample_spacing_m", "max_speed_m_s",
                     "max_yaw_rate_rad_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("max_step_down_m", "velocity_tau_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.clearance_m >= self.radius_m:
            raise ValueError("clearance_m must be under radius_m")
        if self.height_m < 2.0 * self.radius_m:
            raise ValueError("an upright capsule needs height_m >= 2 x radius_m")
        if self.height_m > 4.0 * self.radius_m:             # a beam would pass between the spheres of a taller body
            raise ValueError("three spheres cover a body of height_m <= 4 x radius_m")
        if not self.base_height_m < self.height_m:
            raise ValueError("base_height_m must lie inside the body, under height_m")
        if not 0.0 < self.max_slope_deg < 90.0:
            raise ValueError("max_slope_deg must lie between 0 and 90 degrees")
        if not 0.0 <= self.slide_limit_deg < 90.0:
            raise ValueError("slide_limit_deg must lie from 0 to under 90 degrees")
        if not isinstance(self.source, str):
            raise ValueError("source must be a string")

    def as_dict(self) -> dict:
        return asdict(self)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_dict(cls, value: dict) -> "CarrierParams":
        names = {f.name for f in fields(cls)}
        unknown = set(value) - names
        if unknown:
            raise ValueError(f"unknown carrier parameters {sorted(unknown)}")
        return cls(**value)


@dataclass(frozen=True)
class Pose:
    """The point's state (world frame, yaw counter-clockwise)."""
    x: float
    y: float
    yaw: float                  # radians, unwrapped
    h: float                    # the height of the surface it stands on

    def as_dict(self) -> dict:
        return asdict(self)


class _Block(NamedTuple):
    """What stopped a sideways sweep where the body stands: its hit, whether it was over the body's bottom sphere, and
    whether a ceiling cut the lift."""
    hit: SweepHit
    overhead: bool
    capped: bool = False


class Move(NamedTuple):
    """What one validated increment came to: the position it reached, or why it was refused (``refusal``)."""
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    lift: float = 0.0           # how far the sweep lifted the body
    slid: bool = False          # it slid along what stopped it
    support: Optional[Surface] = None   # the surface under its centre (None: a crack it bridges)
    walkable_h: float = 0.0     # the last height it stood at on walkable ground
    refusal: Optional[dict] = None
    back: bool = False          # the checks refused it and it went where it had stood before


class Carrier:
    """The point on a ``World``. ``sink`` (optional) receives every step record."""

    def __init__(self, params: CarrierParams, world: World, sink: Optional[Callable[[dict], None]] = None):
        self.p = params
        self.world = world
        self.sink = sink
        self.pose: Optional[Pose] = None
        self.v = np.zeros(3)                       # actual body velocity (vx, vy, wz)
        self.walkable_h = 0.0                      # the last height it stood at on walkable ground
        self.refusal: Optional[dict] = None        # why the last step's move was refused (None: it was not)
        self._stood: Dict[Tuple[int, int], list] = {}      # where it stood, (x, y, h, walkable_h) by cell (_way_back)
        self.stats = {"steps": 0, "moved": 0, "idle": 0, "lifted": 0, "slid": 0, "back": 0, "path_m": 0.0,
                      "turn_rad": 0.0, "refused": dict.fromkeys(REFUSALS, 0)}
        foot = params.clearance_m + params.radius_m
        span = params.height_m - 2.0 * params.radius_m
        self._spheres = tuple(foot + share * span for share in (0.0, 0.5, 1.0))    # the centres' heights above h
        self._foot = foot                          # the bottom sphere's centre above h
        self._steep_z = math.cos(math.radians(params.max_slope_deg))
        self._glancing = math.sin(math.radians(params.slide_limit_deg))
        self._along = math.cos(math.radians(params.slide_limit_deg)) - REACH

    # ------------------------------------------------------------------ geometry
    def rotation(self, pose: Pose) -> np.ndarray:
        """Body-to-world: the heading only; the point never tilts."""
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def base_position(self, pose: Pose) -> np.ndarray:
        """The point's origin: ``base_height_m`` above the surface it stands on, over (x, y)."""
        return np.array([pose.x, pose.y, pose.h + self.p.base_height_m])

    def overlaps_at(self, x: float, y: float, h: float) -> List[str]:
        """The colliders the body would intersect standing at (x, y, h)."""
        found = set()
        for offset in self._spheres:
            found.update(self.world.overlap_sphere((x, y, h + offset), self.p.radius_m))
        return sorted(found)

    # ------------------------------------------------------------------ placement
    def place(self, x: float, y: float, yaw: float, z_ground: float) -> dict:
        """Put the point at a start: settled on the surface at ``z_ground`` or the first above it within a step, its
        body free of the scene."""
        p, overlapping = self.p, []
        for lift in (0.0, 0.5 * p.max_step_up_m, p.max_step_up_m):
            top = z_ground + self._foot + lift
            overlapping = self.world.overlap_sphere((x, y, top), p.radius_m)
            if overlapping:
                continue
            down = self._contact((x, y, top), p.radius_m, DOWN, lift + p.clearance_m + p.max_step_down_m + REACH)
            if down is None:
                raise CarrierError("no ground under the start")
            h = top - down.distance - p.radius_m
            overlapping = self.overlaps_at(x, y, h)
            if not overlapping:
                return self._placed(Pose(float(x), float(y), float(yaw), h))
        raise CarrierError("the point's body overlaps the scene at the start", {"colliders": sorted(overlapping)[:8]})

    def _placed(self, pose: Pose) -> dict:
        self.restore(pose)
        record = {"op": "place", "pose": pose.as_dict()}
        if self.sink:
            self.sink(record)
        return record

    def restore(self, pose: Pose) -> None:
        self.pose, self.v, self.walkable_h, self.refusal = pose, np.zeros(3), pose.h, None
        self._stood = {}

    # ------------------------------------------------------------------ motion
    def step(self, vx: float, vy: float, wz: float, dt: float) -> dict:
        if self.pose is None:
            raise RuntimeError("place the point first")
        p = self.p
        self.stats["steps"] += 1
        self.refusal = None
        cmd = np.array([vx, vy, wz], float)
        a = 1.0 if p.velocity_tau_s <= 0 else 1.0 - math.exp(-dt / p.velocity_tau_s)
        v = self.v + a * (cmd - self.v)
        if not cmd.any() and np.all(np.abs(v) < 1e-6):
            v[:] = 0.0
        speed = math.hypot(v[0], v[1])
        if speed > p.max_speed_m_s:
            v[:2] *= p.max_speed_m_s / speed
        v[2] = max(-p.max_yaw_rate_rad_s, min(p.max_yaw_rate_rad_s, v[2]))
        cur = self.pose
        yaw_mid = cur.yaw + 0.5 * v[2] * dt
        dx = (math.cos(yaw_mid) * v[0] - math.sin(yaw_mid) * v[1]) * dt
        dy = (math.sin(yaw_mid) * v[0] + math.cos(yaw_mid) * v[1]) * dt
        dyaw = float(v[2] * dt)
        rec = {"op": "step", "command": [float(c) for c in cmd],
               "requested": {"dx_m": dx, "dy_m": dy, "dyaw_rad": dyaw}}
        if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
            self.v = v
            self.stats["idle"] += 1
            rec.update(moved=False, reason=None, executed={"dx_m": 0.0, "dy_m": 0.0, "dyaw_rad": 0.0})
            return self._emit(rec)
        x, y, h, last = cur.x, cur.y, cur.h, None
        if dx != 0.0 or dy != 0.0:                 # a turn in place stays where it is and sweeps nothing
            count = max(1, math.ceil(math.hypot(dx, dy) / p.sample_spacing_m))
            for _ in range(count):
                here = Pose(x, y, cur.yaw, h)
                move = self._advance(here, dx / count, dy / count)
                if move.refusal is None:
                    self._stood.setdefault(self._cell(x, y), []).append((x, y, h, self.walkable_h))
                else:
                    back = self._way_back(here, dx / count, dy / count)
                    if back is None:
                        self.refusal = move.refusal
                        break
                    move = back
                x, y, h, last = move.x, move.y, move.h, move
                self.walkable_h = move.walkable_h
                self.stats["lifted"] += int(move.lift > 0.0)
                self.stats["slid"] += int(move.slid)
                self.stats["back"] += int(move.back)
        moved = last is not None or dyaw != 0.0
        self.pose = Pose(x, y, cur.yaw + dyaw, h)
        self.v = v
        if self.refusal is not None:               # it stops walking; a turn it was also asked for goes on
            self.v[:2] = 0.0
            self.stats["refused"][self.refusal["reason"]] += 1
            rec.update(self.refusal)
        else:
            rec["reason"] = None
        self.stats["moved"] += int(moved)
        self.stats["path_m"] += math.hypot(x - cur.x, y - cur.y)
        self.stats["turn_rad"] += abs(dyaw)
        rec.update(moved=moved, executed={"dx_m": x - cur.x, "dy_m": y - cur.y, "dyaw_rad": dyaw})
        if last is not None:
            rec["support"] = self._support_record(last)
        return self._emit(rec)

    @staticmethod
    def _support_record(move: Move) -> dict:
        """What the step stood on, for the evaluation records."""
        out = {"h": move.h, "lift_m": move.lift, "slid": move.slid, **({"back": True} if move.back else {})}
        if move.support is not None:
            out.update(collider=move.support.collider,
                       slope_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, move.support.normal_z)))), 2))
        return out

    def _emit(self, rec: dict) -> dict:
        if self.sink:
            self.sink(rec)
        return rec

    # ------------------------------------------------------------------ one increment
    def _advance(self, cur: Pose, dx: float, dy: float) -> Move:
        """The body's swept move by (dx, dy) on the level of the surface it stands on, and where it lands."""
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        lift, block = self._clear_lift(cur, ux, uy, length)
        slid = False
        if block is not None:
            along = self._slide(ux, uy, length, block)
            if along is None:
                return self._blocked(block)
            tx, ty, tangent = along
            lift, second = self._clear_lift(cur, tx, ty, tangent)
            if second is not None:
                return self._blocked(block)
            dx, dy, slid = tx * tangent, ty * tangent, True
        move = self._land(cur, cur.x + dx, cur.y + dy, lift, ux, uy, slid)
        if move.refusal is None:
            inside = self._inside(move.x, move.y, move.h)
            if inside:
                return Move(refusal={"reason": OBSTACLE, "colliders": inside[:1]})
        return move

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        return math.floor(x / self.p.sample_spacing_m), math.floor(y / self.p.sample_spacing_m)

    # The way back (the body may always step back to where it just stood): decided by the lead of the repair.
    def _way_back(self, cur: Pose, dx: float, dy: float) -> Optional[Move]:
        """The refused increment (dx, dy) as one to a place where the body has stood, or None: no further away than
        ``sample_spacing_m`` and a step up or down, and within ``slide_limit_deg`` of the increment's direction. Of
        several the furthest that the increment reaches, else the nearest. It fits there, unless something is there by
        now."""
        p, size = self.p, math.hypot(dx, dy)
        best, found = None, None
        i, j = self._cell(cur.x, cur.y)
        for cell in ((i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            for place in self._stood.get(cell, ()):
                bx, by, rise = place[0] - cur.x, place[1] - cur.y, place[2] - cur.h
                way = math.hypot(bx, by)
                if (REACH < way <= p.sample_spacing_m + REACH and -p.max_step_down_m <= rise <= p.max_step_up_m
                        and dx * bx + dy * by >= self._along * size * way):
                    rank = way if way <= size + REACH else -way
                    if best is None or rank > best:
                        best, found = rank, place
        if found is None or self._inside(*found[:3]):
            return None
        x, y, h, walkable_h = found
        support = self.world.ray_down(x, y, h + self._foot, self._foot + p.max_step_down_m + REACH)
        return Move(x, y, h, 0.0, False, support, walkable_h, back=True)

    def _inside(self, x: float, y: float, h: float) -> List[str]:
        """The colliders the body, smaller by its clearance, would be inside at (x, y, h): never a position it takes."""
        found = set()
        for offset in self._spheres:
            found.update(self.world.overlap_sphere((x, y, h + offset), self.p.radius_m - self.p.clearance_m))
        return sorted(found)

    def _sweep(self, center: Sequence[float], direction: Sequence[float], reach: float) -> Optional[SweepHit]:
        """One sphere's sweep. A start in contact is asked again smaller by the clearance (module text); the distance is
        then as from the full sphere."""
        p = self.p
        hit = self._contact(center, p.radius_m, direction, reach)
        if hit is None or hit.distance > 0.0:
            return hit
        inner = self._contact(center, p.radius_m - p.clearance_m, direction, reach)
        return None if inner is None else inner._replace(distance=inner.distance - p.clearance_m)

    def _contact(self, center: Sequence[float], radius: float, direction: Sequence[float],
                 reach: float) -> Optional[SweepHit]:
        """The world's sweep, and its overlap along the way it found free: what the sweep passed over is met where the
        sphere first overlaps it (by halving), its normal from a sweep a little off level that meets the same thing
        there, else against the move. The overlaps lie half a radius apart, so a thin shelf in the middle of a long way
        down is met too, and what still fits between two of them reaches less into the way than the clearance."""
        hit = self.world.sweep_sphere(center, radius, direction, reach)
        way = reach if hit is None else hit.distance
        if way <= 0.0:
            return hit

        def touching(t: float) -> List[str]:
            return self.world.overlap_sphere([c + t * d for c, d in zip(center, direction)], radius - SKIN_M)

        count = max(1, math.ceil(way / (0.5 * (radius - SKIN_M))))
        free, met, names = 0.0, way, []
        for i in range(1, count + 1):
            met = way * i / count
            names = touching(met)
            if names:
                break
            free = met
        if not names:
            return hit
        while met - free > SKIN_M:
            middle = 0.5 * (free + met)
            found = touching(middle)
            if found:
                met, names = middle, found
            else:
                free = middle
        normal = tuple(-d for d in direction)
        if direction[2] == 0.0:
            size = math.hypot(1.0, TILT)
            for tilt in (TILT, -TILT):
                seen = self.world.sweep_sphere(center, radius, (direction[0] / size, direction[1] / size, tilt / size),
                                               met + SKIN_M)        # not what lies behind it
                if seen is not None and seen.distance > 0.0 and seen.collider in names:
                    normal = seen.normal
                    break
        return SweepHit(free, normal, names[0])

    def _sweep_body(self, cur: Pose, lift: float, ux: float, uy: float, reach: float) -> Optional[_Block]:
        """The body's sideways sweep, lifted by ``lift``: the first contact of any of its spheres, or None."""
        hits = [self._sweep((cur.x, cur.y, cur.h + offset + lift), (ux, uy, 0.0), reach) for offset in self._spheres]
        found = [hit for hit in hits if hit is not None]
        if not found:
            return None
        best = min(found, key=lambda hit: hit.distance)
        return _Block(best, hits[0] is None or hits[0].distance > best.distance + FIRST_BY_M)

    def _riser_lift(self, past_contact: float) -> float:
        """How far the body must rise to go ``past_contact`` beyond where it met a riser of exactly ``max_step_up_m``:
        the bottom sphere, touching the riser's edge there, must clear the edge by then. A taller riser stops the sweep;
        a lower one passes."""
        r, riser = self.p.radius_m, self.p.max_step_up_m
        above = self._foot - riser                 # the sphere's centre over the edge, before the lift
        contact = r if above <= 0.0 else math.sqrt(max(r * r - above * above, 0.0))
        gap = max(contact - past_contact, 0.0)
        return max(0.0, riser + math.sqrt(r * r - gap * gap) - self._foot)

    def _clear_lift(self, cur: Pose, ux: float, uy: float, length: float) -> Tuple[Optional[float], Optional[_Block]]:
        """(the lowest lift at which the body sweeps ``length`` and its clearance free, None), or (None, what stopped it
        where it stands). The sweep up is the top sphere's alone: the body moves along its own axis."""
        p = self.p
        reach = length + p.clearance_m
        block = self._sweep_body(cur, 0.0, ux, uy, reach)
        if block is None:
            return 0.0, None
        limit = self._riser_lift(reach - block.hit.distance)
        up = self._sweep((cur.x, cur.y, cur.h + self._spheres[-1]), UP, limit + p.clearance_m + REACH)
        room = limit if up is None else min(limit, max(0.0, up.distance - p.clearance_m))
        tried = 0.0
        for share in LIFT_SHARES:
            lift = min(share * limit, room)
            if lift <= tried:
                continue
            tried = lift
            if self._sweep_body(cur, lift, ux, uy, reach) is None:
                return lift, None
        return None, block._replace(capped=room < limit)

    def _slide(self, ux: float, uy: float, length: float, block: _Block) -> Optional[Tuple[float, float, float]]:
        """(the direction and length of the move along what stopped it): the part of the move that does not go into
        it, when it meets it at a glancing angle; None head on."""
        nx, ny, _ = block.hit.normal
        size = math.hypot(nx, ny)
        if size < 1e-6:
            return None
        nx, ny = nx / size, ny / size
        into = -(ux * nx + uy * ny)
        if not 0.0 < abs(into) <= self._glancing:      # a triangle hit from behind may give its normal either way
            return None
        tx, ty = ux + into * nx, uy + into * ny
        size = math.hypot(tx, ty)
        return tx / size, ty / size, length * size

    def _blocked(self, block: _Block) -> Move:
        reason = LOW_CEILING if block.overhead or block.capped else OBSTACLE
        return Move(refusal={"reason": reason, "colliders": [block.hit.collider]})

    def _land(self, cur: Pose, x: float, y: float, lift: float, ux: float, uy: float, slid: bool) -> Move:
        """Settle at (x, y) on the first surface under the bottom sphere, within the step down; check the landing."""
        p = self.p
        start = cur.h + self._foot + lift
        down = self._sweep((x, y, start), DOWN, lift + p.clearance_m + p.max_step_down_m + REACH)
        if down is None:
            return self._unsupported(x, y, start, cur.h)
        h = start - down.distance - p.radius_m
        swept = cur.h + lift
        if h > swept + REACH:
            up = self._sweep((x, y, swept + self._spheres[-1]), UP, h - swept)
            if up is not None:                     # it fits where it was swept; it rises as far as there is room
                h = swept + max(0.0, up.distance - SKIN_M)
        centre, window = h + self._foot, self._foot + p.max_step_down_m + REACH
        support = self.world.ray_down(x, y, centre, window)
        if support is None and not self._bridged(x, y, centre, window, ux, uy):
            return self._unsupported(x, y, centre, h)
        walkable_h = h
        if support is not None and support.normal_z < self._steep_z:
            rise = h - self.walkable_h
            if rise > p.max_step_up_m or -rise > p.max_step_down_m:
                return Move(refusal={"reason": TOO_STEEP, "colliders": [support.collider],
                                     "slope_deg": round(math.degrees(math.acos(support.normal_z)), 2)})
            walkable_h = self.walkable_h
        return Move(x, y, h, lift, slid, support, walkable_h)

    def _bridged(self, x: float, y: float, z: float, window: float, ux: float, uy: float) -> bool:
        """A crack under the centre the body spans: ground on opposite sides of its ring, along the move or across."""
        r, ray = self.p.radius_m, self.world.ray_down
        for ax, ay in ((ux, uy), (-uy, ux)):
            if (ray(x + ax * r, y + ay * r, z, window) is not None
                    and ray(x - ax * r, y - ay * r, z, window) is not None):
                return True
        return False

    def _unsupported(self, x: float, y: float, z: float, h: float) -> Move:
        """No ground within the step down: an excessive drop, when a floor lies further below, else no support."""
        floor = self.world.ray_down(x, y, z, DROP_SCAN_M)
        if floor is None:
            return Move(refusal={"reason": NO_SUPPORT, "colliders": []})
        return Move(refusal={"reason": EXCESSIVE_DROP, "colliders": [floor.collider], "drop_m": round(h - floor.z, 3)})


def describe_params(params: CarrierParams) -> Dict[str, object]:
    """The public description of the point: its parameters, their identity and the label (no scene data)."""
    return {"kind": "idealized_carrier", "label": LABEL, "params": params.as_dict(), "params_sha256": params.sha256()}
