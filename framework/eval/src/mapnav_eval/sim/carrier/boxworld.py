"""A CPU ``World`` of solid boxes and holes in the ground plane: the test oracle of the carrier's queries.

A solid box may be turned about z and pitched about its own y, so ramps and stairs are boxes too, and one with no
thickness is a sheet; a sheet that is only paint is taken out, as the Isaac backend takes it out (``paint.py``). Queries
keep triangle-mesh semantics where they matter: a downward ray that starts inside a solid does not see that solid's top,
and a hit at the origin does not count. A sphere sweep advances by the sphere's distance to the nearest surface
(conservative advancement), which cannot pass through a convex solid; it reports a start in contact as a hit at distance
0, its normal against the sweep, as PhysX does. The ground is solid below its plane, but for its holes, which have no
floor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cached_property
import hashlib
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .carrier import Surface, SweepHit
from .paint import is_paint

TOUCHING = 1e-7                 # a sweep has reached a surface at this distance
SWEEP_STEPS = 400               # a sweep's most advancements (a sphere grazing a surface takes many short ones)
TERRAIN = "terrain"             # the name of the ground plane as a collider


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@dataclass(frozen=True)
class Solid:
    """An oriented box: a wall, a vehicle, a kerb, a post, a ramp. Turned about z by ``yaw_deg`` and, before that,
    pitched about its own y by ``pitch_deg``, its +x end up."""
    name: str
    center: Tuple[float, float, float]
    half: Tuple[float, float, float]
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0

    @cached_property
    def axes(self) -> Tuple[Tuple[float, float, float], ...]:
        """Its local x, y and z axes in the world."""
        cy, sy = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        cp, sp = math.cos(math.radians(self.pitch_deg)), math.sin(math.radians(self.pitch_deg))
        return ((cy * cp, sy * cp, sp), (-sy, cy, 0.0), (-cy * sp, -sy * sp, cp))

    def rotation(self) -> np.ndarray:
        return np.array(self.axes).T

    @cached_property
    def bounding_radius(self) -> float:
        return math.hypot(*self.half)

    def corners(self) -> np.ndarray:
        """Its eight corners, in the order of x, y and z from the -half to the +half side."""
        signs = np.array([(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        return np.array(self.center) + (signs * np.array(self.half)) @ self.rotation().T

    def aabb(self) -> Tuple[float, float, float, float, float, float]:
        """(xmin, xmax, ymin, ymax, zmin, zmax) of the solid's axis-aligned bounds."""
        ext = np.abs(self.rotation()) @ np.array(self.half)
        c = self.center
        return (c[0] - ext[0], c[0] + ext[0], c[1] - ext[1], c[1] + ext[1], c[2] - ext[2], c[2] + ext[2])

    def closest(self, p: Sequence[float]) -> Tuple[float, Tuple[float, float, float]]:
        """(the distance from ``p`` to the solid, 0 inside it; the solid's nearest point)."""
        rel = (p[0] - self.center[0], p[1] - self.center[1], p[2] - self.center[2])
        q = list(self.center)
        dist2 = 0.0
        for axis, half in zip(self.axes, self.half):
            along = _dot(rel, axis)
            clamped = max(-half, min(half, along))
            dist2 += (along - clamped) ** 2
            q[0] += clamped * axis[0]
            q[1] += clamped * axis[1]
            q[2] += clamped * axis[2]
        return math.sqrt(dist2), (q[0], q[1], q[2])

    def ray_down(self, x: float, y: float, z_from: float) -> Optional[Tuple[float, float]]:
        """(how far down a downward ray from (x, y, z_from) enters the solid, the vertical part of that face's normal),
        or None: it misses, or starts inside."""
        rel = (x - self.center[0], y - self.center[1], z_from - self.center[2])
        enter, leave, normal_z = -math.inf, math.inf, 0.0
        for axis, half in zip(self.axes, self.half):
            origin, slope = _dot(rel, axis), -axis[2]               # the ray's speed along this axis
            if abs(slope) < 1e-12:
                if abs(origin) > half:
                    return None
                continue
            near, far = (-half - origin) / slope, (half - origin) / slope
            side = -1.0 if near < far else 1.0                      # the face it enters by: the -half or the +half one
            if near > far:
                near, far = far, near
            if near > enter:
                enter, normal_z = near, side * axis[2]
            leave = min(leave, far)
        return None if enter > leave or enter <= 1e-3 else (enter, normal_z)


@dataclass(frozen=True)
class Hole:
    """A rectangle where the base ground plane is absent."""
    name: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def covers(self, x: float, y: float) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax


@dataclass
class BoxWorld:
    solids: List[Solid] = field(default_factory=list)
    holes: List[Hole] = field(default_factory=list)
    ground_z0: Optional[float] = 0.0          # the base ground plane (None: none)
    # door elements (fw-27 (1), ``sim.doors``): {door id: [the names of the solids it is made of]}; closed at a run's
    # start, opened by the door policy (``sim.doors.BoxDoors``)
    doors: Dict[str, List[str]] = field(default_factory=dict)

    def __post_init__(self):
        self.solids = [s for s in self.solids if not is_paint((s.name,), s.corners())]
        names = [s.name for s in self.solids]
        for did, parts in self.doors.items():
            missing = [n for n in parts if n not in names]
            if not isinstance(did, str) or not did or not parts or missing:
                raise ValueError(f"door {did!r}: its solids {list(parts)} must be named solids of the world "
                                 f"(missing {missing})")
            if any(names.count(n) != 1 for n in parts):
                raise ValueError(f"door {did!r}: a door's solid name must name one solid")

    # ------------------------------------------------------------------ terrain
    def terrain_z(self, x: float, y: float) -> Optional[float]:
        """The base ground plane under (x, y) (solids excluded); None over a hole, or with no ground plane."""
        if self.ground_z0 is None or any(h.covers(x, y) for h in self.holes):
            return None
        return self.ground_z0

    def _terrain_closest(self, p: Sequence[float]) -> Optional[Tuple[float, Tuple[float, float, float]]]:
        """(the distance from ``p`` to the ground, 0 under its plane; its nearest point), a hole's rim over a hole."""
        g = self.ground_z0
        if g is None:
            return None
        x, y, z = p
        over = next((h for h in self.holes if h.covers(x, y)), None)
        if over is None:
            return max(z - g, 0.0), (x, y, g)
        to_rim = min((x - over.xmin, over.xmin, y), (over.xmax - x, over.xmax, y),
                     (y - over.ymin, x, over.ymin), (over.ymax - y, x, over.ymax))
        top = min(z, g)
        return math.hypot(to_rim[0], z - top), (to_rim[1], to_rim[2], top)

    # ------------------------------------------------------------------ the queries of the World protocol
    def ray_down(self, x: float, y: float, z_from: float, length: float) -> Optional[Surface]:
        best = None
        terrain = self.terrain_z(x, y)
        if terrain is not None and z_from - length <= terrain < z_from - 1e-3:
            best = Surface(terrain, 1.0, TERRAIN)
        for s in self.solids:
            entered = s.ray_down(x, y, z_from)
            if entered is not None and entered[0] <= length and (best is None or z_from - entered[0] > best.z):
                best = Surface(z_from - entered[0], entered[1], s.name)
        return best

    def sweep_sphere(self, center: Sequence[float], radius: float, direction: Sequence[float],
                     distance: float) -> Optional[SweepHit]:
        best = None
        for s in self.solids:
            if math.dist(center, s.center) - s.bounding_radius - radius > distance:
                continue
            hit = _sweep(s.closest, center, radius, direction, distance, s.name)
            if hit is not None and (best is None or hit.distance < best.distance):
                best = hit
        if self.ground_z0 is not None:
            hit = _sweep(self._terrain_closest, center, radius, direction, distance, TERRAIN)
            if hit is not None and (best is None or hit.distance < best.distance):
                best = hit
        return best

    def overlap_sphere(self, center: Sequence[float], radius: float) -> List[str]:
        hits = [s.name for s in self.solids if s.closest(center)[0] <= radius]
        terrain = self._terrain_closest(center)
        if terrain is not None and terrain[0] <= radius:
            hits.append(TERRAIN)
        return hits

    # ------------------------------------------------------------------ its description
    def spec(self) -> dict:
        out = {"solids": [asdict(s) for s in self.solids], "holes": [asdict(h) for h in self.holes],
               "ground_z0": self.ground_z0}
        if self.doors:                       # a world without doors keeps its sha256
            out["doors"] = {k: list(v) for k, v in sorted(self.doors.items())}
        return out

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.spec(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_spec(cls, spec: dict) -> "BoxWorld":
        unknown = set(spec) - {"solids", "holes", "ground_z0", "doors"}
        if unknown:
            raise ValueError(f"unknown box-world keys {sorted(unknown)}")
        return cls([Solid(s["name"], tuple(s["center"]), tuple(s["half"]), float(s.get("yaw_deg", 0.0)),
                          float(s.get("pitch_deg", 0.0))) for s in spec.get("solids", [])],
                   [Hole(**h) for h in spec.get("holes", [])], spec.get("ground_z0", 0.0),
                   {str(k): [str(n) for n in v] for k, v in (spec.get("doors") or {}).items()})


def _sweep(closest, center: Sequence[float], radius: float, direction: Sequence[float], distance: float,
           name: str) -> Optional[SweepHit]:
    """The first contact of a sphere with a convex distance field (``closest``), by conservative advancement."""
    t = 0.0
    for _ in range(SWEEP_STEPS):
        p = (center[0] + t * direction[0], center[1] + t * direction[1], center[2] + t * direction[2])
        dist, q = closest(p)
        gap = dist - radius
        if gap <= TOUCHING:
            if t == 0.0 or dist == 0.0:
                return SweepHit(0.0, (-direction[0], -direction[1], -direction[2]), name)
            return SweepHit(t, ((p[0] - q[0]) / dist, (p[1] - q[1]) / dist, (p[2] - q[2]) / dist), name)
        t += gap
        if t > distance:
            return None
    return None
