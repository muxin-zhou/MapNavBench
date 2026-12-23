"""The door policy slot (the owner's ruling fw-27 (1), 2026-11-10): opening a door is a callable action, as walking
and turning are, served by the robot's door policy. No real door-opening policy exists yet, so every body's policy is
a placeholder, ``oracle_door`` ("the god"), which opens the door at once; the slot stays so a learned policy can
replace it per body later (``BodySpec.door_policy``), without changing the action.

- **Doors** (``Door``): the physical doors of the world (``mapnav_eval.stage_truth.operable``; the door elements that
  share an IFC GlobalId are one door, ``stage_truth.geometry.group_doors``): the geometry product's door records (id,
  elements, footprint in the floor plane as rings, centre, level and top), a box world's declared doors
  (``doors_of_box_world``: the solids a door is made of, one ring each), an Isaac stage's doors (``stage_doors``, by
  the product's own rules, scanned at the first ``open_door``, never at start-up). They stay closed in the world at a
  run's start, and every reset closes them again.
- **A world's door states** (``sim.world.WorldDoors``, a world rung's ``doors`` block): fixed for the whole trip. The
  slot is given them (``DoorSlot(world=...)``, from the backend's ``WorldDriver``): every reset, after closing what the
  policy opened, opens each of the world's open doors and closes each of its shut ones through the opener; both lists
  are left out of what a policy may open (``closed``), and neither is ever an opening event (``events`` and
  ``doors_opened`` stay the policy's); the slot's record and truth name them (``world``: {open: how many, shut: ids}).
  The opener is given each of the world's doors by its elements, so an Isaac stage is never scanned for them
  (``UsdSessionDoors(world=...)``), and puts a reset's states in one edit of the session layer (``set_states``: one
  change block, one recomposition, however many doors a world names: a building floor's W0 world opens every door
  of it); a door named in neither list is as without the block. A world whose doors the
  backend cannot apply (no opener) or whose doors an opener that lists its own does not hold (the box world's, by id
  and elements) is refused ``WORLD-DOORS`` before any reset.
- **The interface** (``DoorPolicy``): ``open(state) -> DoorOutcome``. ``state`` (``DoorState``) is the robot's true
  pose, its body's radius and step-up, the doors still closed and the world's line of sight (``clear``: which of a
  set of segments meet no solid, the judged door's own leaf left out; None: the backend has no geometry); the outcome
  names the door to open, or a refusal reason (``NO_DOOR``, why in ``detail``), never both. A policy only chooses; the
  slot opens (``DoorSlot.open``) and gives the policy the line of sight of its opener (a learned policy may ignore it).
- **The placeholder** (``OracleDoor``, ``ORACLE_DOOR``, rule ``ORACLE_DOOR_RULE``): the nearest closed door some part of
  whose footprint lies within reach in front of the robot (``in_front_m``) and in its sight: a point of the footprint
  inside the cone of ``FACING_DEG`` either side of the heading, at most the body's radius plus ``REACH_MARGIN_M`` from
  the body's centre; its leaf spanning the height ``DOOR_PROBE_M`` over the floor the robot stands on, its foot at
  most the running body's step-up over that floor (``body_step_up``: the carrier's ``max_step_up_m``; a body whose
  backend names none, a policy body, ``DEFAULT_STEP_UP_M``, recorded in ``session.doors``); and nothing solid between
  the body and that part (``sight_bundles``): from the body's centre, at the heights ``SIGHT_HEIGHTS_M`` over the
  floor the robot stands on (raised to the door's foot when it stands higher), a bundle of ``SIGHT_LINES`` parallel
  horizontal segments ``MIN_CLEAR_WIDTH_M`` wide to each point of that part's outline (sampled every
  ``SIGHT_SPACING_M``), each ending ``SIGHT_INTO_M`` past it, inside the leaf; the door is in sight when every segment of at
  least one bundle meets no solid, so a hole narrower than the bundle (a hand through a gap) does not count. The solids
  are the world's collision geometry as it stands at the call: the box world's solids (a world rung's objects that are
  present among them, the doors still closed), an Isaac stage's colliders by the stage truth's own rules
  (``StageSight``; read only once the stage's layers in memory are shown to be their files, Kit's and Isaac's own
  render prims and time metadata aside: ``stage_edits``), less the doors already open and the judged door itself
  (another closed door in the way blocks it). A backend with no geometry opens no door: the call is refused, why
  ``no_geometry``. Ties go to the smaller id. It
  takes no simulated time (a real policy reports its own) and the door stays open for the episode.
- **Opening** (``DoorOpener``): on the CPU box world the door's solids leave the collision set the carrier's sweeps
  meet and the boxes its cameras render (``BoxDoors``); in Isaac every element prim of the door is made inactive in
  the session layer, never saved, so the camera sees an open doorway and PhysX drops its colliders (``UsdSessionDoors``;
  proved offline on pxr fixture stages, and on Isaac Sim 5.1 by the stage smoke on its fixture stage, 2026-11-11: the
  leaf opened, the doorway's depth grew 3.4 m in the next capture and the capsule walked through). A backend with no
  opener has no doors: every call is refused (``NO_DOOR``).
- **Records**: each opening is an event (door id, the robot's pose, the simulated time, the policy and its rule) in the
  evaluation side's truth (``DoorSlot.events``), and the run counts them (``doors_opened``); each refusal is an event
  too (``refused``: why, one of ``WHY``, the doors in front but occluded, and those with no line to sample, whose
  refusal alone is ``no_sight_line``, never ``occluded``), so a reader of the truth can tell an occluded door from one
  out of reach; an Isaac stage's truth also records its line of sight's build (``sight``: its wall time, its
  triangles, why it gave no geometry). The method reads only whether a door opened (``DoorReport``: the reason is
  ``NO_DOOR`` whatever the why), never which one or where. The policy's name and rule go into the run's provenance
  (run.json ``session.body.door_policy``, ``session.doors``: policy, rule, doors, the step-up and where it came from)
  and, for a run whose area has doors, the name into its row identity (``mapnav_eval.score.row_identity``:
  ``door_policy``), so runs under two door policies never pool.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from .api import DoorReport  # noqa: F401  (what the method reads: the client module holds it)

ORACLE_DOOR = "oracle_door"
DEFAULT_DOOR_POLICY = ORACLE_DOOR          # every body's door policy unless its spec names another (fw-27 (1))
REACH_MARGIN_M = 0.6         # within reach: the body's radius plus this from its centre to the footprint (pending review)
FACING_DEG = 60.0            # in front: a part of the footprint within this of the heading (pending review)
DOOR_PROBE_M = 0.5           # the door's leaf spans this height over the floor the robot stands on (pending review)
DEFAULT_STEP_UP_M = 0.35     # ... and its foot lies at most the body's step-up over it; this for a body whose backend
#                              names none (a policy body: the reference body's step up; pending review)
DEFAULT_BODY_RADIUS_M = 0.35  # a body whose backend names no radius (the Go2: half its length; pending review)
# line of sight (round 2, F1; pending review): what stands between the body and the door
SIGHT_HEIGHTS_M = (0.2, 0.35, 0.5)   # the segments' heights over the floor (clear of a threshold, up to DOOR_PROBE_M)
MIN_CLEAR_WIDTH_M = 0.3      # a bundle this wide must be clear: a contact patch on the leaf, not a hand through a gap
#                              (not the body's width: the bundle is parallel and must land on the leaf, so a body-wide
#                              one would refuse a 0.45 m leaf of a double door; that the body gets there is the walk's)
SIGHT_LINES = 7              # parallel segments per bundle (0.05 m apart: a solid thinner than that may slip between)
SIGHT_SPACING_M = 0.05       # the door's outline sampled this far apart (the footprint's own grid)
SIGHT_INTO_M = 0.02          # a segment ends this far past the outline, in the leaf: it reaches the door itself
ORACLE_DOOR_RULE = "oracle_door/2"   # the placeholder's rule (1: reach, cone, level; 2: + sight, the body's step-up)
NO_DOOR = "no_door_in_reach"
# why a call opened no door (the evaluation side's event, never the method's: it reads NO_DOOR alone)
NO_GEOMETRY, NO_CLOSED_DOOR, NOT_ON_LEVEL = "no_geometry", "no_closed_door", "not_on_level"
OUT_OF_REACH, NOT_IN_FRONT, OCCLUDED = "out_of_reach", "not_in_front", "occluded"
NO_SIGHT_LINE = "no_sight_line"   # the doors in front have no line to sample (no sight height under the leaf's top)
WHY = (NO_GEOMETRY, NO_CLOSED_DOOR, NOT_ON_LEVEL, OUT_OF_REACH, NOT_IN_FRONT, OCCLUDED, NO_SIGHT_LINE)
UNKNOWN_POLICY = "SIM-DOOR-POLICY"
NO_DOOR_WORDS = "there is no closed door close in front of the robot"


Ring = Tuple[Tuple[float, float], ...]


def _ring(points) -> Ring:
    return tuple((float(x), float(y)) for x, y in points)


def _ring_distance(pts: Ring, x: float, y: float) -> float:
    """The distance from (x, y) to a polygon (0 inside it)."""
    inside, best = False, math.inf
    for k in range(len(pts)):
        (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % len(pts)]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
        best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
    return 0.0 if inside else best


def _convex_hull(points) -> Ring:
    pts = sorted(set(points))
    if len(pts) <= 2:
        return tuple(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out
    return tuple(half(pts)[:-1] + half(pts[::-1])[:-1])


def _clip(poly: Ring, ox: float, oy: float, nx: float, ny: float) -> Ring:
    """The part of a convex polygon where (p - o) . n >= 0 (Sutherland-Hodgman, one half-plane)."""
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        dp = (p[0] - ox) * nx + (p[1] - oy) * ny
        dq = (q[0] - ox) * nx + (q[1] - oy) * ny
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return tuple(out)


@dataclass(frozen=True)
class Door:
    """One physical door: its id (the smallest of its elements' stage paths, or a box world's door name), its elements
    (the prims an opener deactivates), its footprint in the floor plane (rings, each convex: the product's cells merged
    into rectangles, a box world's solids), its centre, the lowest and highest z of its leaf."""
    id: str
    footprint: Tuple[Ring, ...]
    centre: Tuple[float, float]
    level_m: float
    top_m: float
    elements: Tuple[str, ...] = ()

    def __post_init__(self):
        if not self.elements:
            object.__setattr__(self, "elements", (self.id,))

    @classmethod
    def from_record(cls, d: dict) -> "Door":
        """A door of the geometry product's ``doors`` (``stage_truth.geometry.door_record``)."""
        return cls(str(d["id"]), tuple(_ring(r) for r in d["footprint"]),
                   (float(d["centre"][0]), float(d["centre"][1])), float(d["level_m"]), float(d["top_m"]),
                   tuple(str(e) for e in d.get("elements") or [d["id"]]))

    def distance(self, x: float, y: float) -> float:
        """The distance from (x, y) to the footprint (0 inside it)."""
        return min(_ring_distance(r, x, y) for r in self.footprint)

    def in_front_m(self, x: float, y: float, yaw: float, half_deg: float = FACING_DEG) -> float:
        """The distance from (x, y) to the part of the footprint inside the cone of ``half_deg`` either side of the
        heading ``yaw`` (radians, counter-clockwise); inf when no part lies in it. Each ring is convex (``Door``), so
        its part in the cone is the ring clipped by the cone's two half-planes (``half_deg`` under 90)."""
        h = math.radians(half_deg)
        left, right = yaw + h, yaw - h
        n1 = (math.sin(left), -math.cos(left))             # right of the left edge
        n2 = (-math.sin(right), math.cos(right))           # left of the right edge
        best = math.inf
        for ring in self.footprint:
            part = _convex_hull(ring)
            if len(part) < 3:
                continue
            part = _clip(_clip(part, x, y, *n1), x, y, *n2)
            if len(part) >= 3:
                best = min(best, _ring_distance(part, x, y))
            elif part:
                best = min(best, min(math.hypot(px - x, py - y) for px, py in part))
        return best

    def sight_targets(self, x: float, y: float, yaw: float, reach_m: float, half_deg: float = FACING_DEG,
                      spacing_m: float = SIGHT_SPACING_M) -> List[Tuple[float, float]]:
        """The points a line of sight may end at: the outline of each ring's part inside the cone (``in_front_m``'s
        clip), sampled at most ``spacing_m`` apart, those within ``reach_m`` of (x, y), nearest first (each ring is
        convex, so its outline is where a segment from outside first meets it)."""
        h = math.radians(half_deg)
        left, right = yaw + h, yaw - h
        n1 = (math.sin(left), -math.cos(left))
        n2 = (-math.sin(right), math.cos(right))
        pts = set()
        for ring in self.footprint:
            part = _convex_hull(ring)
            if len(part) < 3:
                continue
            part = _clip(_clip(part, x, y, *n1), x, y, *n2)
            for k in range(len(part)):
                (x1, y1), (x2, y2) = part[k], part[(k + 1) % len(part)]
                dx, dy = x2 - x1, y2 - y1
                L2 = dx * dx + dy * dy
                t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
                n = max(1, int(math.ceil(math.sqrt(L2) / spacing_m)))
                for f in [j / n for j in range(n + 1)] + [t]:          # the samples and the edge's nearest point
                    px, py = x1 + dx * f, y1 + dy * f
                    if math.hypot(px - x, py - y) <= reach_m + 1e-9:
                        pts.add((round(px, 6), round(py, 6)))
        return sorted(pts, key=lambda p: (round(math.hypot(p[0] - x, p[1] - y), 9), p))


@dataclass(frozen=True)
class DoorState:
    """What a door policy is given: the robot's true pose (world x, y, the height it stands at z, yaw in radians
    counter-clockwise), its body's radius, the doors still closed, the simulated time, the body's step-up
    (``body_step_up``) and the world's line of sight: ``clear(door_id, segments)`` (segments an (N, 2, 3) array of
    world points) answers, per segment, whether it meets no solid of the world as it stands, the door ``door_id``'s own
    leaf left out (``DoorSlot.open`` gives it from the opener); None: the backend has no geometry to ask."""
    x: float
    y: float
    z: float
    yaw: float
    radius_m: float
    closed: Tuple[Door, ...]
    t: float = 0.0
    step_up_m: float = DEFAULT_STEP_UP_M
    clear: Optional[Callable[[str, "object"], Sequence[bool]]] = None


@dataclass(frozen=True)
class DoorOutcome:
    """A policy's answer: the door to open (``door``), or why none (``reason``, ``NO_DOOR``), never both."""
    door: Optional[str] = None
    reason: Optional[str] = None
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if (self.door is None) == (self.reason is None):
            raise ValueError("a door outcome names a door or a refusal reason, not both and not neither")


class DoorPolicy(Protocol):
    name: str

    def open(self, state: DoorState) -> DoorOutcome: ...


def sight_bundles(state: DoorState, door: Door):
    """The placeholder's lines of sight to ``door`` (module docstring): an array (bundles, ``SIGHT_LINES``, 2, 3), one
    bundle per point of ``Door.sight_targets`` and height of ``SIGHT_HEIGHTS_M`` (over the floor under the robot, or the
    door's foot when higher) that the leaf spans, nearest point first; each bundle ``MIN_CLEAR_WIDTH_M`` wide across
    the line from the body's centre to the point, its segments parallel and ending ``SIGHT_INTO_M`` past the point,
    inside the leaf (so a segment meets the judged door's own leaf, which ``clear`` leaves out, and nothing can stand
    flush in front of the door unseen)."""
    import numpy as np
    reach = state.radius_m + REACH_MARGIN_M
    base = max(state.z, door.level_m)
    heights = [base + h for h in SIGHT_HEIGHTS_M if base + h <= door.top_m - 1e-9]
    offsets = np.linspace(-MIN_CLEAR_WIDTH_M / 2, MIN_CLEAR_WIDTH_M / 2, SIGHT_LINES)
    out = []
    for px, py in door.sight_targets(state.x, state.y, state.yaw, reach):
        dx, dy = px - state.x, py - state.y
        L = math.hypot(dx, dy)
        if L <= 1e-6:                               # the body's centre on the outline: nothing can stand between
            continue
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux
        ex, ey = state.x + ux * (L + SIGHT_INTO_M), state.y + uy * (L + SIGHT_INTO_M)
        for z in heights:
            out.append([[[state.x + o * nx, state.y + o * ny, z], [ex + o * nx, ey + o * ny, z]] for o in offsets])
    return np.asarray(out, dtype=np.float64).reshape(-1, SIGHT_LINES, 2, 3)


def in_sight(state: DoorState, door: Door) -> Optional[bool]:
    """Whether every segment of at least one of ``sight_bundles`` meets no solid (``state.clear``); None when the
    door has no bundle (no height of its leaf over the floor, no point of it in reach)."""
    bundles = sight_bundles(state, door)
    if not len(bundles):
        return None
    ok = [bool(v) for v in state.clear(door.id, bundles.reshape(-1, 2, 3))]
    if len(ok) != bundles.shape[0] * SIGHT_LINES:
        raise ValueError(f"line of sight answered {len(ok)} segments of {bundles.shape[0] * SIGHT_LINES}")
    return any(all(ok[k:k + SIGHT_LINES]) for k in range(0, len(ok), SIGHT_LINES))


class OracleDoor:
    """The placeholder door policy ("the god", fw-27 (1)): the nearest closed door some part of which lies within reach
    in front of the robot and in its sight (module docstring), opened at once; ties by id. A refusal says why
    (``detail["why"]``, one of ``WHY``: the first test no closed door passed; ``occluded`` lists the doors that passed
    every test but sight, ``unsampled`` those with no line of sight to sample, ``sight_lines``: why ``no_sight_line``
    when no door in front had one, ``occluded`` when one did)."""
    name = ORACLE_DOOR
    rule = ORACLE_DOOR_RULE

    def open(self, state: DoorState) -> DoorOutcome:
        def refuse(why, **more):
            return DoorOutcome(reason=NO_DOOR, detail={"why": why, **more})
        if not state.closed:
            return refuse(NO_CLOSED_DOOR)
        if state.clear is None:                     # never opened unchecked
            return refuse(NO_GEOMETRY)
        level = [d for d in state.closed
                 if d.level_m <= state.z + state.step_up_m + 1e-9 and d.top_m >= state.z + DOOR_PROBE_M - 1e-9]
        if not level:
            return refuse(NOT_ON_LEVEL)
        reach = state.radius_m + REACH_MARGIN_M + 1e-9
        near = [d for d in level if d.distance(state.x, state.y) <= reach]
        if not near:
            return refuse(OUT_OF_REACH)
        front = sorted((round(dist, 9), d.id, d) for d in near
                       for dist in [d.in_front_m(state.x, state.y, state.yaw)] if dist <= reach)
        if not front:
            return refuse(NOT_IN_FRONT)
        occluded, unsampled = [], []
        for dist, did, d in front:
            seen = in_sight(state, d)
            if seen:
                return DoorOutcome(door=did, detail={"distance_m": round(dist, 4)})
            (unsampled if seen is None else occluded).append(did)
        more = {"unsampled": unsampled} if unsampled else {}
        if not occluded:                            # nothing solid was tested: never filed as occluded
            return refuse(NO_SIGHT_LINE, **more)
        return refuse(OCCLUDED, occluded=occluded, **more)


_POLICIES: Dict[str, Callable[[], DoorPolicy]] = {ORACLE_DOOR: OracleDoor}


def register(name: str, factory: Callable[[], DoorPolicy]) -> None:
    """Add a door policy (a learned one, later) by name; ValueError for a name already taken."""
    if not isinstance(name, str) or not name or name in _POLICIES:
        raise ValueError(f"door policy {name!r} refused: the name is empty or taken")
    _POLICIES[name] = factory


def names() -> List[str]:
    return sorted(_POLICIES)


def get(name: str) -> DoorPolicy:
    """The door policy ``name`` names; ``SimRefusal`` ``SIM-DOOR-POLICY`` for an unknown one."""
    from .capabilities import SimRefusal
    if name not in _POLICIES:
        raise SimRefusal(UNKNOWN_POLICY, f"no door policy {name!r}", f"name one of {names()}")
    policy = _POLICIES[name]()
    if getattr(policy, "name", None) != name:
        raise SimRefusal(UNKNOWN_POLICY, f"door policy {name!r} names itself {getattr(policy, 'name', None)!r}",
                         "register a policy under its own name")
    return policy


# ------------------------------------------------------------------------------------------------- openers
class DoorOpener(Protocol):
    """How a backend opens and closes its doors."""

    def doors(self) -> Tuple[Door, ...]: ...

    def set_open(self, door: str, opened: bool) -> None: ...


def doors_of_box_world(world) -> Tuple[Door, ...]:
    """A box world's doors (``BoxWorld.doors``: {door id: [solid names]}), each from its solids: one ring per solid (the
    hull of its corners in the floor plane), the centre the mean of their corners, the lowest and highest corner."""
    import numpy as np
    by_name = {s.name: s for s in world.solids}
    out = []
    for did, names in sorted((getattr(world, "doors", None) or {}).items()):
        corners = [by_name[n].corners() for n in names]
        rings = tuple(_convex_hull(tuple((round(float(x), 9), round(float(y), 9)) for x, y in c[:, :2]))
                      for c in corners)
        allc = np.concatenate(corners)
        c = allc[:, :2].mean(axis=0)
        out.append(Door(did, rings, (float(c[0]), float(c[1])), float(allc[:, 2].min()), float(allc[:, 2].max())))
    return tuple(out)


# ------------------------------------------------------------------------------------------------- line of sight
TOUCH_M = 1e-9                # a segment touching a solid's face meets it (the conservative side)


def segments_meet_solid(segments, solid):
    """Which of ``segments`` ((N, 2, 3) world points) meet the oriented box ``solid`` (``carrier.boxworld.Solid``):
    the slab test in its own frame, a touch counted as meeting."""
    import numpy as np
    seg = np.asarray(segments, dtype=np.float64)
    R = solid.rotation()
    c = np.asarray(solid.center, dtype=np.float64)
    p0, p1 = (seg[:, 0] - c) @ R, (seg[:, 1] - c) @ R
    d = p1 - p0
    lo, hi = np.zeros(len(seg)), np.ones(len(seg))
    alive = np.ones(len(seg), dtype=bool)
    for k, h in enumerate(solid.half):
        flat = np.abs(d[:, k]) < 1e-15
        alive &= ~(flat & (np.abs(p0[:, k]) > h + TOUCH_M))
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-h - TOUCH_M - p0[:, k]) / d[:, k], (h + TOUCH_M - p0[:, k]) / d[:, k]
        lo = np.where(flat, lo, np.maximum(lo, np.minimum(t1, t2)))
        hi = np.where(flat, hi, np.minimum(hi, np.maximum(t1, t2)))
    return alive & (lo <= hi)


def segments_meet_triangles(segments, triangles, chunk: int = 4096, pairs: int = 1 << 18):
    """Which of ``segments`` ((N, 2, 3)) meet any of ``triangles`` ((M, 3, 3)): Moller-Trumbore, an edge or a vertex
    touched counted as met, a segment in a triangle's plane not (its closed solid's other faces meet it). Worked in
    blocks of ``chunk`` triangles by at most ``pairs`` segment-triangle pairs, so a query's transient arrays stay a few
    tens of MB however many segments a turned leaf's outline gives."""
    import numpy as np
    seg = np.asarray(segments, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.float64)
    out = np.zeros(len(seg), dtype=bool)
    if not len(seg) or not len(tri):
        return out
    for a in range(0, len(tri), chunk):
        t = tri[a:a + chunk]
        step = max(1, pairs // len(t))
        for b in range(0, len(seg), step):
            out[b:b + step] |= _meet_block(seg[b:b + step], t)
    return out


def _meet_block(seg, t):
    """``segments_meet_triangles`` for one block: which of ``seg`` meet any of ``t``."""
    import numpy as np
    o, d = seg[:, 0], seg[:, 1] - seg[:, 0]
    v0, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    p = np.cross(d[:, None, :], e2[None, :, :])
    det = np.einsum("mk,nmk->nm", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o[:, None, :] - v0[None, :, :]
    u = np.einsum("nmk,nmk->nm", s, p) * inv
    q = np.cross(s, e1[None, :, :])
    v = np.einsum("nk,nmk->nm", d, q) * inv
    tt = np.einsum("mk,nmk->nm", e2, q) * inv
    eps = 1e-9
    hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (tt >= -eps) & (tt <= 1 + eps)
    return hit.any(axis=1)


class TriangleSight:
    """Line of sight over a triangle set (an Isaac stage's colliders, ``StageSight``), each triangle owned by a door
    or none (``door_of``: a door id per triangle, None for no door). A grid of ``cell_m`` over the floor plane indexes
    the triangles by their bounds (a triangle spanning more than ``MAX_CELLS`` cells, a floor slab or a Plane, is
    tried for every query), so a query tries only the triangles near its segments (``candidates``)."""

    CELL_M = 0.5
    MAX_CELLS = 256

    def __init__(self, triangles, door_of: Sequence[Optional[str]], cell_m: float = CELL_M):
        import numpy as np
        self.triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
        ids = sorted({d for d in door_of if d})
        self.door_ids = {d: k for k, d in enumerate(ids)}
        self.door_index = np.array([self.door_ids[d] if d else -1 for d in door_of], dtype=np.int64)
        if len(self.door_index) != len(self.triangles):
            raise ValueError("a door (or none) per triangle")
        self.cell = float(cell_m)
        lo, hi = self.triangles.min(axis=1), self.triangles.max(axis=1)
        self.lo, self.hi = lo, hi
        i0, i1 = np.floor(lo[:, :2] / self.cell).astype(np.int64), np.floor(hi[:, :2] / self.cell).astype(np.int64)
        n = (i1[:, 0] - i0[:, 0] + 1) * (i1[:, 1] - i0[:, 1] + 1)
        big = n > self.MAX_CELLS
        self.big = np.flatnonzero(big)
        small = np.flatnonzero(~big)
        counts = n[small]
        tid = np.repeat(small, counts)
        k = np.arange(len(tid)) - np.repeat(np.cumsum(counts) - counts, counts)
        w = np.repeat(i1[small, 1] - i0[small, 1] + 1, counts)
        cx, cy = np.repeat(i0[small, 0], counts) + k // w, np.repeat(i0[small, 1], counts) + k % w
        keys = self._key(cx, cy)
        order = np.argsort(keys, kind="stable")
        self.keys, self.tids = keys[order], tid[order]

    @staticmethod
    def _key(cx, cy):
        return cx * 4294967296 + cy                 # one int64 per cell (|cy| under 2**31 cells)

    def candidates(self, segments, without=()):
        """The triangles a query of ``segments`` must try: those indexed in the cells the segments' bounds cover and
        the big ones, less the doors ``without``, whose bounds meet the segments' bounds."""
        import numpy as np
        seg = np.asarray(segments, dtype=np.float64)
        slo, shi = seg.reshape(-1, 3).min(axis=0), seg.reshape(-1, 3).max(axis=0)
        x0, y0 = np.floor(slo[:2] / self.cell).astype(np.int64)
        x1, y1 = np.floor(shi[:2] / self.cell).astype(np.int64)
        cx, cy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="ij")
        want = self._key(cx.ravel(), cy.ravel())
        a, b = np.searchsorted(self.keys, want, "left"), np.searchsorted(self.keys, want, "right")
        found = [self.tids[i:j] for i, j in zip(a, b) if j > i]
        cand = np.unique(np.concatenate(found + [self.big])) if found or len(self.big) else np.zeros(0, np.int64)
        cand = cand.astype(np.int64)
        skip = [self.door_ids[d] for d in without if d in self.door_ids]
        if skip:
            cand = cand[~np.isin(self.door_index[cand], skip)]
        near = np.all(self.lo[cand] <= shi + TOUCH_M, axis=1) & np.all(self.hi[cand] >= slo - TOUCH_M, axis=1)
        return cand[near]

    def clear(self, segments, without=()) -> List[bool]:
        """Per segment, whether it meets no triangle but those of the doors ``without``."""
        cand = self.candidates(segments, without)
        return [not h for h in segments_meet_triangles(segments, self.triangles[cand])]


class BoxDoors:
    """The CPU carrier's opener (``sim.carrier.cpu_backend.CpuCarrierBackend``): a door's solids leave (and on a close
    rejoin) the box world's collision set and the boxes of the view its cameras render. Its line of sight (``clear``)
    meets the box world's solids as they stand at the call (a world rung's objects that are present, the doors still
    closed), less the judged door's own."""

    def __init__(self, backend):
        self.world, self.view = backend.world, backend._view.world
        self._doors = doors_of_box_world(self.world)
        index = {s.name: k for k, s in enumerate(self.world.solids)}
        self._parts = {did: [(self.world.solids[index[n]], self.view.boxes[index[n]]) for n in names]
                       for did, names in (getattr(self.world, "doors", None) or {}).items()}

    def doors(self) -> Tuple[Door, ...]:
        return self._doors

    def set_open(self, door: str, opened: bool) -> None:
        for solid, box in self._parts[door]:
            for part, items in ((solid, self.world.solids), (box, self.view.boxes)):
                here = any(x is part for x in items)
                if opened and here:
                    items[:] = [x for x in items if x is not part]
                elif not opened and not here:
                    items.append(part)

    def line_of_sight(self):
        """(``clear``, None): the box world's line of sight (``DoorState.clear``)."""
        return self.clear, None

    def clear(self, door: str, segments) -> List[bool]:
        return solids_clear(self.world.solids, segments, skip=[solid for solid, _ in self._parts.get(door, ())])


def solids_clear(solids, segments, skip=()) -> List[bool]:
    """Per segment ((N, 2, 3) world points), whether it meets none of ``solids`` (oriented boxes,
    ``carrier.boxworld.Solid``) but those in ``skip`` (by identity): ``segments_meet_solid`` on each solid whose
    axis-aligned bounds meet the segments' joint bounds (``BoxDoors.clear``'s rule, shared so a test world asks the
    same)."""
    import numpy as np
    seg = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
    met = np.zeros(len(seg), dtype=bool)
    if not len(seg):
        return []
    slo, shi = seg.reshape(-1, 3).min(axis=0), seg.reshape(-1, 3).max(axis=0)
    for s in solids:
        if any(s is o for o in skip):
            continue
        b = s.aabb()
        if (b[0] > shi[0] + TOUCH_M or b[1] < slo[0] - TOUCH_M or b[2] > shi[1] + TOUCH_M or b[3] < slo[1] - TOUCH_M
                or b[4] > shi[2] + TOUCH_M or b[5] < slo[2] - TOUCH_M):
            continue
        met |= segments_meet_solid(seg, s)
    return [not m for m in met]


SIGHT_REGION_M = 1e5          # the stage sight's extraction box: every collider of a floor (a Plane spans it)


def _layer_specs(layer) -> Dict[str, object]:
    """Every spec of an ``Sdf.Layer`` by path (the pseudo-root ``/`` holds the layer's own metadata)."""
    from pxr import Sdf
    out: Dict[str, object] = {}

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if spec is None and path.IsPrimVariantSelectionPath():
            spec = layer.GetPrimAtPath(path)
        out[str(path)] = spec
    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return out


def _same(a, b) -> bool:
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - an array whose == is elementwise
        return repr(a) == repr(b)


def _info(spec, key: str, layer):
    """A spec's field; the layer's sublayer offsets through the layer (pxr hands that field to Python no other way)."""
    if key == "subLayerOffsets" and str(spec.path) == "/":
        return [(o.offset, o.scale) for o in layer.subLayerOffsets]
    return spec.GetInfo(key)


def layer_changes(layer, disk=None) -> List[dict]:
    """Every difference between ``layer`` (an ``Sdf.Layer`` in memory) and its file (``disk``: that file opened afresh
    as an anonymous layer, by default), spec by spec: a spec added or removed (``field`` None), or a field of a spec
    present in both added, removed or changed (every authored field ``ListInfoKeys`` names: a spec's children are
    specs of their own, so an added prim or property is an added spec). The pseudo-root ``/`` holds the layer's
    metadata (``subLayers``, ``customLayerData``, ``metersPerUnit`` ...). Each change is {path, field, change}, sorted;
    ``change`` is added, removed, changed, or unreadable (a field pxr cannot hand to Python, never taken as the same).
    Needs pxr."""
    from pxr import Sdf
    if disk is None:
        disk = Sdf.Layer.OpenAsAnonymous(layer.realPath)
        if disk is None:
            raise OSError(f"{layer.realPath}: its file could not be opened")
    mine, theirs = _layer_specs(layer), _layer_specs(disk)
    out = []
    for path in sorted(set(mine) | set(theirs)):
        a, b = mine.get(path, False), theirs.get(path, False)
        if b is False:
            out.append({"path": path, "field": None, "change": "added"})
            continue
        if a is False:
            out.append({"path": path, "field": None, "change": "removed"})
            continue
        if a is None or b is None:
            if Sdf.Path(path).IsTargetPath():   # a relationship target's or connection's path: compared on its
                continue                        # property (targetPaths, connectionPaths)
            out.append({"path": path, "field": None, "change": "unreadable"})   # any other spec pxr hands over as none
            continue
        ka, kb = set(a.ListInfoKeys()), set(b.ListInfoKeys())
        for key in sorted(ka | kb):
            if key not in kb:
                out.append({"path": path, "field": key, "change": "added"})
            elif key not in ka:
                out.append({"path": path, "field": key, "change": "removed"})
            else:
                try:
                    same = _same(_info(a, key, layer), _info(b, key, disk))
                except TypeError:              # a field pxr cannot hand to Python: never taken as unchanged
                    out.append({"path": path, "field": key, "change": "unreadable"})
                    continue
                if not same:
                    out.append({"path": path, "field": key, "change": "changed"})
    return out


# What Kit and Isaac Sim write into a stage's root layer in memory (never saved) as a run starts, measured on Isaac Sim
# 5.1 on the stage smoke's fixture (2026-11-11; the root layer compared with its file, spec by spec, after each start-up
# step): none of it is geometry, so the line of sight accepts exactly these differences, and every other difference
# between a layer the extraction reads and its file is "not the stage" (``stage_edits``). Unmeasured writes (Kit's
# ``customLayerData`` among them: not seen on 5.1) are refused, so the call says no_geometry rather than guess.
# (1) The stage's time metadata: ``timeCodesPerSecond`` (Isaac's ``SimulationContext``, in an edit context on the root
#     layer, at ``initialize_physics``) with ``startTimeCode`` and ``endTimeCode`` (written in the same step). The stage
#     truth reads every value at the default time (``Attribute.Get()``, ``Usd.TimeCode.Default()``), which no time
#     metadata moves.
ROOT_TIME_METADATA = ("timeCodesPerSecond", "startTimeCode", "endTimeCode")
# (2) Kit's render prims under ``/Render``, added: the viewport's and each camera's render product (Kit's Hydra texture,
#     at ``open_stage`` and at ``rep.create.render_product``), the global render settings and a render var, with Kit's
#     two editor flags. The rule, by structure: the root layer's differences under /Render are only specs the file does
#     not hold (a spec the file holds there may not change in any field, its specifier included), every prim spec under
#     /Render in the layer in memory, and so in its file, is one of Kit's render prims (a render type with only
#     ``KIT_RENDER_FIELDS``, or a typeless scope with only ``KIT_SCOPE_FIELDS`` and no property: nothing there is or
#     holds a shape, a variant or an arc), no other layer of the root's stack holds /Render, and on the stage the
#     extraction reads no prim outside /Render has a composition node under it and no prim under it has any node but
#     its own (``_render_problem``). A render prim is no shape
#     (``stage_truth.extract.SHAPES``), so then the truth takes no triangle from /Render and /Render gives nothing to
#     any other prim.
KIT_RENDER_ROOT = "/Render"
KIT_RENDER_TYPES = ("RenderSettings", "RenderProduct", "RenderVar")
KIT_SCOPE_FIELDS = ("specifier", "no_delete", "hide_in_stage_window")          # Kit's editor flags (omni.usd)
KIT_RENDER_FIELDS = KIT_SCOPE_FIELDS + ("typeName", "apiSchemas")


def _render_prim_why(spec) -> Optional[str]:
    """Why a prim spec under ``/Render`` is not one of Kit's render prims (None: it is)."""
    keys = set(spec.ListInfoKeys())
    if spec.typeName in KIT_RENDER_TYPES:
        extra = sorted(keys - set(KIT_RENDER_FIELDS))
    elif spec.typeName == "":
        if len(spec.properties):
            return "a typeless prim with a property"
        extra = sorted(keys - set(KIT_SCOPE_FIELDS))
    else:
        return f"type {spec.typeName}"
    return f"fields {', '.join(extra)}" if extra else None


def _render_subtree_why(layer) -> Optional[str]:
    """Why some spec under ``/Render`` in ``layer`` is not one of Kit's render prims (None: every one is, or the layer
    holds no /Render): the first one found, as "<path>: <why>"."""
    from pxr import Sdf
    if layer.GetPrimAtPath(KIT_RENDER_ROOT) is None:
        return None
    found: List[str] = []

    def visit(path):
        if found:
            return
        if path.ContainsPrimVariantSelection():
            found.append(f"{path}: a variant")
        elif path.IsPrimPath():
            why = _render_prim_why(layer.GetPrimAtPath(path))      # Traverse yields only the paths of specs it holds
            if why:
                found.append(f"{path}: {why}")
    layer.Traverse(Sdf.Path(KIT_RENDER_ROOT), visit)
    return found[0] if found else None


def _composition_why(stage) -> Optional[str]:
    """Why /Render is not apart on ``stage`` (None: it is): a prim outside /Render with a node of its prim index under
    /Render (an inherit, specialize, reference or payload into it, however spelled, a relocation from it), or a prim
    under /Render with any node but its own (it composes something). Every prim, inactive and abstract ones and the
    prototypes' included (an instance's prims are read in its prototype, named by the instance's path; a prototype's
    root has no index of its own); a prim whose composition cannot be read refuses."""
    from pxr import Sdf, Usd
    top = Sdf.Path(KIT_RENDER_ROOT)
    ranges = [stage.TraverseAll()] + [Usd.PrimRange(p, Usd.PrimAllPrimsPredicate) for p in stage.GetPrototypes()]
    for prims in ranges:
        for prim in prims:
            if prim.IsPrototype():            # a prototype's root has no index of its own: its instances carry it
                continue
            try:
                index = prim.GetPrimIndex()
                if not index.IsValid():
                    return f"{prim.GetPath()}: its composition cannot be read"
                nodes, todo = [], list(index.rootNode.children)
                while todo:
                    node = todo.pop()
                    nodes.append(node)
                    todo.extend(node.children)
            except Exception as exc:  # noqa: BLE001 - an unreadable composition is never taken as apart
                return f"{prim.GetPath()}: its composition cannot be read ({type(exc).__name__}: {exc})"
            at = index.rootNode.path                 # a prototype's prim: the instance's prim it stands for
            inside = at.HasPrefix(top)
            for node in nodes:
                if inside or node.path.HasPrefix(top):
                    return (f"{at} composes {node.path} ({node.arcType})" if not inside else
                            f"{at} under {KIT_RENDER_ROOT} composes {node.path} ({node.arcType})")
    return None


def _render_problem(opened, layer) -> Optional[str]:
    """Why the root layer's added /Render specs are not Kit's render prims alone (None: they are; the rule above). The
    subtree is read in memory only: a spec the file holds there is refused unless unchanged (``_root_refusal``), so an
    unchanged one is read here as it stands in the file."""
    stack = [lyr for lyr in opened.GetLayerStack(includeSessionLayers=False) if lyr != layer]
    other = next((lyr.identifier for lyr in stack if lyr.GetPrimAtPath(KIT_RENDER_ROOT)), None)
    if other is not None:
        return f"another layer of the stage holds {KIT_RENDER_ROOT}: {other}"
    return _render_subtree_why(layer) or _composition_why(opened)


def _root_refusal(change: dict) -> Optional[str]:
    """None when a root-layer difference is a candidate for the closed list above (the time metadata, a spec added
    under /Render), else why not ("" when it is no candidate at all)."""
    from pxr import Sdf
    if change["path"] == "/":
        return None if change["field"] in ROOT_TIME_METADATA else ""
    if not Sdf.Path(change["path"]).HasPrefix(Sdf.Path(KIT_RENDER_ROOT)):
        return ""
    if change["field"] is None and change["change"] == "added":
        return None
    return f"a spec the file holds under {KIT_RENDER_ROOT}: only added specs are Kit's"


def render_in_stack(root) -> dict:
    """Offline (CPU, pxr; the scene source's check at prepare): the layers of the root layer's own stack (it and its
    sublayers, recursively, as USD resolves them) that hold a prim spec at or under /Render, as paths relative to the
    root's folder (``layers``), and the sublayers that do not resolve (``unresolved``). Any such layer makes every
    ``open_door`` on Isaac refused ``no_geometry``: Kit writes its render prims under /Render in the root layer, and
    those are accepted only while no other layer of the stack holds /Render and the root layer's file holds no spec
    there that Kit would change (``stage_edits``). Opens layers only, never a stage."""
    import os
    from pxr import Sdf
    path, root = str(root), Sdf.Layer.FindOrOpen(str(root))
    if root is None:
        raise OSError(f"{path}: USD could not open it")
    base = os.path.dirname(root.realPath)
    held, unresolved, seen = [], [], set()
    todo = [root]
    while todo:
        layer = todo.pop(0)
        if layer.identifier in seen:
            continue
        seen.add(layer.identifier)
        if layer.GetPrimAtPath(KIT_RENDER_ROOT) is not None:
            held.append(os.path.relpath(layer.realPath, base) if layer.realPath else layer.identifier)
        for sub in layer.subLayerPaths:
            child = Sdf.Layer.FindOrOpenRelativeToLayer(layer, sub)
            if child is None:
                unresolved.append(f"{sub} (in {os.path.relpath(layer.realPath, base)})")
            else:
                todo.append(child)
    return {"layers": held, "unresolved": unresolved, "layers_in_stack": len(seen)}


def extraction_stage(path: str):
    """The stage the stage truth's extraction reads of the root layer file ``path``: the call it makes
    (``Usd.Stage.Open(path, LoadAll)``: every payload loaded, no layer muted, a session layer of its own), so USD
    composes it from the layers this process holds, edits in memory included."""
    from pxr import Usd
    return Usd.Stage.Open(str(path), Usd.Stage.LoadAll)


def stage_edits(stage, opened=None) -> Tuple[Optional[str], dict]:
    """Whether the geometry the line of sight would read is the stage the run loaded. ``opened``: the stage the
    extraction reads (``extraction_stage`` of ``stage``'s root layer file, opened here when None). Every layer it
    composes that has edits in memory (``dirty``; anonymous layers aside: its own session layer, and no file names
    one) is compared with its file (``layer_changes``). On the root layer the differences on the closed list above are
    accepted (``harmless``): the time metadata, and the specs added under /Render while ``_render_problem`` finds
    nothing; any other, on any layer (a prim spec added, removed or changed, a sublayer added, a reference changed),
    makes the stage not the stage. Returns (why it is not, or None; {layers compared, harmless, refused: counts})."""
    from pxr import Sdf
    root = stage.GetRootLayer()
    if opened is None:
        opened = extraction_stage(root.realPath)
    if opened is None or opened.GetRootLayer() != root:
        return "the extraction's stage is not this stage's root layer", {"layers": 0, "harmless": 0, "refused": 0}
    record = {"layers": 0, "harmless": 0, "refused": 0}
    problems = []
    for layer in opened.GetUsedLayers():
        if layer.anonymous or not layer.dirty:
            continue
        record["layers"] += 1
        where = "root layer" if layer == root else f"layer {layer.identifier}"
        disk = Sdf.Layer.OpenAsAnonymous(layer.realPath) if layer.realPath else None
        if disk is None:
            problems.append(f"the stage's {where} has unsaved edits and no file to compare them with")
            continue
        changes = layer_changes(layer, disk)
        bad, accepted = [], []
        for c in changes:
            why = _root_refusal(c) if layer == root else ""
            (accepted if why is None else bad).append(dict(c, why=why))
        render = [c for c in accepted if c["path"] != "/"]
        why = _render_problem(opened, layer) if render else None
        if why is not None:
            problems.append(f"the stage's root layer adds {len(render)} spec(s) under {KIT_RENDER_ROOT} that are not "
                            f"Kit's render prims alone: {why}")
        refused = len(bad) + (len(render) if why is not None else 0)
        bad.sort(key=lambda c: (c["path"].count("/") + c["path"].count("."), c["path"]))   # prims before properties
        record["harmless"] += len(changes) - refused
        record["refused"] += refused
        if bad:
            shown = "; ".join(f"{c['path']}: {c['field'] or 'spec'} {c['change']}" + (f" ({c['why']})" if c["why"]
                                                                                       else "") for c in bad[:5])
            problems.append(f"the stage's {where} in memory is not its file: {len(bad)} difference(s) that may "
                            f"change geometry ({shown}{'; ...' if len(bad) > 5 else ''})")
    return ("; ".join(problems) or None), record


class StageSight:
    """An Isaac stage's line of sight: its colliders by the stage truth's own rules (``stage_truth.extract.extract``
    of the stage's root layer, as the geometry product reads it: the obstacle census included, the session layer's
    robot, cameras and door openings not), built once, at the first query (the first ``open_door`` while a door is
    closed), into a ``TriangleSight``; each door's triangles leave it while that door is open (``opened``: the ids
    open now). The extraction opens the root layer's file by path, and USD composes it from the layers this process
    holds, edits in memory included: so the build opens that stage once (``extraction_stage``), checks its layers are
    their files (``stage_edits``: Kit's and Isaac's own writes to the root layer, render prims and time metadata,
    accepted by a closed list, anything else not the stage) and has the extraction read that same stage (under
    ``Usd.BlockStageCaches``, so no cache already active in the process answers, a stage cache it alone holds, the
    extraction's own open found in it). No geometry (``problem``): a stage with no root layer
    file, a layer the extraction reads whose edits in memory are not its file (a world rung's sublayer added to the
    root, a prim authored in the root layer), a stage that could not be compared, or an extraction refused."""

    def __init__(self, stage, opened: Callable[[], Sequence[str]]):
        self.stage, self.opened = stage, opened
        self.sight: Optional[TriangleSight] = None
        self.problem: Optional[str] = None
        self.builds, self.build_s = 0, None
        self.edits: Optional[dict] = None

    def build(self) -> None:
        if self.sight is not None or self.problem is not None:
            return
        import time
        t0 = time.perf_counter()
        self.builds += 1
        root = self.stage.GetRootLayer()
        path = getattr(root, "realPath", "") or ""
        if not path:
            self.problem = "the stage's root layer is no file"
        else:
            self._compare_and_extract(path)
        self.build_s = round(time.perf_counter() - t0, 3)

    def _compare_and_extract(self, path: str) -> None:
        from pxr import Usd
        from ..stage_truth import extract as X
        try:
            # no stage cache already active in the process answers these opens (one could hold another stage of
            # this root layer: its own session layer, a population mask); inside that block only the build's own
            # cache does, so the comparison and the extraction read one fresh stage
            with Usd.StageCacheContext(Usd.BlockStageCaches):
                opened = extraction_stage(path)
                cache = Usd.StageCache()
                cache.Insert(opened)
                with Usd.StageCacheContext(cache):       # the extraction's own open finds this stage, and only it
                    if extraction_stage(path) != opened or opened.GetSessionLayer() == self.stage.GetSessionLayer():
                        self.problem = "the extraction would not read the stage compared (a stage cache answered it)"
                        return
                    self.problem, self.edits = stage_edits(self.stage, opened)
                    if self.problem is not None:
                        return
                    r = SIGHT_REGION_M
                    try:
                        product = X.extract(path, (-r, r, -r, r), (-r, r), identity=False)
                    except X.ExtractError as exc:                       # refused: no geometry, no door
                        self.problem = f"the stage truth's extraction refused the stage: {type(exc).__name__}: {exc}"
                        return
                    except Exception as exc:  # noqa: BLE001 - any other failure is recorded as a refusal, never a crash
                        self.problem = f"the stage truth's extraction failed: {type(exc).__name__}: {exc}"
                        return
        except (RuntimeError, OSError, ValueError) as exc:          # pxr's errors are RuntimeErrors
            self.problem = f"the stage's layers could not be compared with their files: {type(exc).__name__}: {exc}"
            return
        door_of = [product.owners[k].get("door") for k in product.owner.tolist()]
        self.sight = TriangleSight(product.triangles, door_of)

    def line_of_sight(self):
        self.build()
        return (self.clear, None) if self.sight is not None else (None, self.problem)

    def record(self) -> dict:
        """What the truth records of it (``doors.sight``): how many builds, the first build's wall time in seconds
        (None: not built), its triangles, why there is no geometry (None: there is, or not yet asked) and what the
        layers' edits in memory came to (``layer_edits``, ``stage_edits``: the dirty layers of the extraction's stage
        compared, the differences accepted and refused; None: not compared. A truth that lacks it was made before
        2026-11-11, when any edit refused)."""
        return {"builds": self.builds, "build_s": self.build_s,
                "triangles": None if self.sight is None else int(len(self.sight.triangles)), "problem": self.problem,
                "layer_edits": self.edits}

    def clear(self, door: str, segments) -> List[bool]:
        self.build()
        return self.sight.clear(segments, without=(door, *self.opened()))


class UsdSessionDoors:
    """The Isaac opener: every element prim of a door made inactive in the stage's session layer (never saved: the
    root layer and its sublayers are not edited), so the camera sees the open doorway and PhysX drops its colliders; a
    close removes that opinion. ``doors``: the stage's doors (``stage_doors``), scanned at the first call (an
    ``open_door``), never at start-up, so a run that never opens a door never walks the stage; or the records given.
    ``world``: a world's door states (``sim.world.WorldDoors``): each of its doors is opened and closed by the elements
    the world names, never looked up by a scan."""

    lazy = True

    def __init__(self, stage, doors: Optional[Sequence[Door]] = None, world=None):
        self.stage = stage
        self._doors = tuple(doors) if doors is not None else None
        self._world = {} if world is None else {d.id: tuple(d.elements) for d in (*world.open, *world.shut)}
        self.scans = 0
        self.open_now: List[str] = []
        self.sight = StageSight(stage, lambda: tuple(self.open_now))

    def line_of_sight(self):
        """The stage's line of sight (``StageSight``): (``clear``, None), or (None, why there is no geometry)."""
        return self.sight.line_of_sight()

    def sight_record(self) -> dict:
        return self.sight.record()

    def doors(self) -> Tuple[Door, ...]:
        if self._doors is None:
            self.scans += 1
            self._doors = stage_doors(self.stage)
        return self._doors

    def _elements(self, door: str) -> Tuple[str, ...]:
        """A door's element prims: a world's door by the elements the world names (no scan), else the stage's record
        (scanned at the first call), else the id itself."""
        if door in self._world:
            return self._world[door]
        record = next((d for d in self.doors() if d.id == door), None)
        return record.elements if record is not None else (door,)

    def _openable(self, elements) -> list:
        """The prims of ``elements``, each checked to be on the stage and no instance proxy (``SimRefusal``
        ``SIM-DOOR`` otherwise), before any edit."""
        from .capabilities import SimRefusal
        prims = [self.stage.GetPrimAtPath(e) for e in elements]
        for e, prim in zip(elements, prims):
            if not prim.IsValid():
                raise SimRefusal("SIM-DOOR", f"no prim {e} on the stage", "the door list is not this stage's")
            if prim.IsInstanceProxy():
                raise SimRefusal("SIM-DOOR", f"{e} lies inside an instance: its prim cannot be made inactive",
                                 "a door element must not be an instance proxy")
        return prims

    def set_states(self, opened: Sequence[str] = (), closed: Sequence[str] = ()) -> None:
        """The doors ``opened`` open and ``closed`` closed in one edit of the session layer: every element prim of an
        opened door checked first (``_openable``), then, in one ``Sdf.ChangeBlock`` (one change notice, so the stage
        recomposes once however many doors there are), each given ``active = false`` there and each of a closed door
        its opinion removed: the opinions ``set_open`` writes one door at a time. An element already inactive there is
        neither looked up nor written again (a second reset writes nothing)."""
        from pxr import Sdf
        session = self.stage.GetSessionLayer()

        def inactive_here(e: str) -> bool:
            spec = session.GetPrimAtPath(Sdf.Path(e))
            return spec is not None and spec.HasInfo("active") and spec.active is False
        to_open = [e for d in opened for e in self._elements(d) if not inactive_here(e)]
        to_close = [e for d in closed for e in self._elements(d)]
        self._openable(to_open)
        with Sdf.ChangeBlock():
            for e in to_open:
                spec = session.GetPrimAtPath(Sdf.Path(e))
                (spec or Sdf.CreatePrimInLayer(session, Sdf.Path(e))).active = False
            for e in to_close:
                spec = session.GetPrimAtPath(Sdf.Path(e))
                if spec is not None and spec.HasInfo("active"):
                    spec.ClearInfo("active")
        shut = set(closed)
        self.open_now = [d for d in self.open_now if d not in shut] + [d for d in dict.fromkeys(opened)
                                                                      if d not in self.open_now]

    def set_open(self, door: str, opened: bool) -> None:
        from pxr import Sdf, Usd
        session = self.stage.GetSessionLayer()
        elements = self._elements(door)
        if opened:
            prims = self._openable(elements)
            with Usd.EditContext(self.stage, Usd.EditTarget(session)):
                for prim in prims:
                    prim.SetActive(False)
            if door not in self.open_now:
                self.open_now.append(door)
        else:
            for e in elements:
                spec = session.GetPrimAtPath(Sdf.Path(e))
                if spec is not None and spec.HasInfo("active"):
                    spec.ClearInfo("active")
            self.open_now = [d for d in self.open_now if d != door]


def stage_doors(stage) -> Tuple[Door, ...]:
    """The doors of a composed USD stage, by the product's rules: the operable rule (``stage_truth.operable``) on the
    shared census's element, each element with at least one shape holding an enabled collider, the elements sharing an
    IFC GlobalId one door (``stage_truth.geometry.group_doors``), its record from those colliders' triangles
    (``stage_truth.geometry.door_records``). Needs pxr."""
    import numpy as np
    from pxr import Usd, UsdPhysics
    from ..stage_truth import extract as X
    from ..stage_truth import geometry as G
    from ..stage_truth.census import element_of
    from ..stage_truth.operable import operable_of
    cache: dict = {}
    tris: Dict[str, list] = {}
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded & ~Usd.PrimIsAbstract)
    for prim in stage.Traverse(pred):
        if prim.GetTypeName() not in X.SHAPES or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        element, labels, category = element_of(prim, cache)
        if element is None or operable_of(labels, category) is None:
            continue
        t3, _ = X.shape_triangles(prim, (-1e9, 1e9, -1e9, 1e9), (-1e9, 1e9))
        if len(t3):
            tris.setdefault(element, []).append(np.asarray(t3))
    if not tris:
        return ()
    owners = [{"door": e} for e in sorted(tris)]
    arrays = [np.concatenate(tris[o["door"]]) for o in owners]
    owner = np.concatenate([np.full(len(a), k, np.int32) for k, a in enumerate(arrays)])
    groups = G.group_doors(owners, {o["door"]: X.st_prim_global_id(stage, o["door"]) for o in owners})
    return tuple(Door.from_record(r) for r in G.door_records(np.concatenate(arrays), owner, owners, groups))


def opener_for(backend, world=None) -> Optional[DoorOpener]:
    """The opener of a built backend: the CPU carrier's box world (``BoxDoors``), an Isaac backend's stage
    (``UsdSessionDoors``, given the world's door states ``world`` when there are any), else None (no doors: the Go2's
    CPU stand-in)."""
    inner = getattr(backend, "_backend", backend)          # a world rung's driver wraps the backend
    from .carrier.cpu_backend import CpuCarrierBackend
    if isinstance(inner, CpuCarrierBackend):
        return BoxDoors(inner)
    stage = getattr(inner, "stage", None)
    if stage is not None and hasattr(stage, "GetSessionLayer"):
        return UsdSessionDoors(stage, world=world)
    return None


def _carrier_params(backend):
    """The carrier parameters of a built backend: the CPU carrier's ``params``, the Isaac carrier's
    ``carrier_params``; None for a policy body."""
    inner = getattr(backend, "_backend", backend)
    for name in ("carrier_params", "params"):
        params = getattr(inner, name, None)
        if params is not None and hasattr(params, "radius_m"):
            return params
    return None


def body_radius(backend) -> float:
    """The body's radius for the reach rule: its carrier's capsule radius, else ``DEFAULT_BODY_RADIUS_M``."""
    r = getattr(_carrier_params(backend), "radius_m", None)
    return float(r) if isinstance(r, (int, float)) and not isinstance(r, bool) else DEFAULT_BODY_RADIUS_M


def body_step_up(backend) -> Tuple[float, str]:
    """The running body's step-up for the level rule and where it came from: its carrier's ``max_step_up_m``
    (``carrier``, O73's step rule, ``sim.carrier.carrier``), else ``DEFAULT_STEP_UP_M`` (``default``: a policy body,
    whose backend names none)."""
    v = getattr(_carrier_params(backend), "max_step_up_m", None)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
        return float(v), "carrier"
    return DEFAULT_STEP_UP_M, "default"


# ------------------------------------------------------------------------------------------------- the slot
class DoorSlot:
    """One run's doors and door policy: ``reset`` closes every door the policy opened and puts the world's door states
    back (``world``: ``sim.world.WorldDoors``, its open doors opened, its shut ones closed), ``open(state)`` asks the
    policy and opens what it names among the doors neither list fixes, recording each opening (``events``, eval side)."""

    def __init__(self, policy: DoorPolicy, opener: Optional[DoorOpener], step_up_m: float = DEFAULT_STEP_UP_M,
                 step_up_source: str = "default", world=None):
        self.policy, self.opener = policy, opener
        self.step_up_m, self.step_up_source = float(step_up_m), step_up_source
        self._doors: Optional[Tuple[Door, ...]] = None if getattr(opener, "lazy", False) else (
            () if opener is None else tuple(opener.doors()))
        self.world = world                   # the world's door states, fixed for the trip (None: no doors block)
        self._fixed = frozenset() if world is None else world.ids()
        if world is not None:
            why = self._world_problem()
            if why:
                from .capabilities import SimRefusal
                from .world import BAD_DOORS
                raise SimRefusal(BAD_DOORS, f"the world's doors block cannot be applied: {why}",
                                 "run the world on a backend that applies door states (its world_doors flag), and name "
                                 "the world's own doors, each by its id and all its elements")
        self.opened: List[str] = []
        self.events: List[dict] = []
        self.refusals: List[dict] = []

    def _world_problem(self) -> Optional[str]:
        """Why the world's door states cannot be applied here (None: they can): no opener; an opener that lists its
        doors at start-up (the box world's) that does not hold one of the world's, by its id and its elements. A lazy
        opener (an Isaac stage's) is never scanned for them: it opens each by the elements the world names."""
        if self.opener is None:
            return "the backend has no door opener"
        if self._doors is None:
            return None
        held = {d.id: d for d in self._doors}
        for name, listed in (("open", self.world.open), ("shut", self.world.shut)):
            for d in listed:
                if d.id not in held:
                    return f"{name} door {d.id!r} is no door of this world (it holds {sorted(held)[:5]})"
                if sorted(set(d.elements)) != sorted(set(held[d.id].elements)):
                    return (f"{name} door {d.id!r} names the elements {sorted(set(d.elements))}; this world's door is "
                            f"made of {sorted(set(held[d.id].elements))}")
        return None

    @property
    def doors(self) -> Tuple[Door, ...]:
        """The world's doors (a lazy opener's scanned here, at the first use: the first ``open_door``)."""
        if self._doors is None:
            self._doors = tuple(self.opener.doors())
        return self._doors

    def count(self) -> Optional[int]:
        """The number of doors, None while a lazy opener has not been scanned."""
        return None if self._doors is None else len(self._doors)

    def record(self) -> dict:
        """What run.json records of the slot (``session.doors``): the policy, its rule (``rule``: None for a policy
        that names none), the number of doors (None: not yet scanned, an Isaac stage's) and the body's step-up with
        where it came from (``carrier`` or ``default``). A record that lacks the rule was made under rule 1
        (``oracle_door/1``: no sight, a 0.35 m step for every body). In a world with door states, ``world``: how many
        doors it opens and which it shuts (``WorldDoors.record``; the evaluation side's: ``sim.public`` keeps it off the
        method side)."""
        out = {"policy": self.policy.name, "rule": getattr(self.policy, "rule", None), "doors": self.count(),
               "step_up_m": self.step_up_m, "step_up_source": self.step_up_source}
        if self.world is not None:
            out["world"] = self.world.record()
        return out

    def reset(self) -> None:
        if self.world is None:
            for d in self.opened:
                self.opener.set_open(d, False)
            self.opened, self.events, self.refusals = [], [], []
            return
        # the world's door states, for the whole trip (never a policy's event), with the policy's openings closed: in
        # one edit where the opener batches (``UsdSessionDoors.set_states``), else door by door
        opened, closed = [d.id for d in self.world.open], list(self.opened) + [d.id for d in self.world.shut]
        batch = getattr(self.opener, "set_states", None)
        if batch is not None:
            batch(opened, closed)
        else:
            for d in closed:
                self.opener.set_open(d, False)
            for d in opened:
                self.opener.set_open(d, True)
        self.opened, self.events, self.refusals = [], [], []

    def line_of_sight(self):
        """The opener's line of sight: (``clear``, None), or (None, why there is none: no opener, an opener that
        offers none, a stage it cannot read)."""
        if self.opener is None:
            return None, "the backend has no door opener"
        ask = getattr(self.opener, "line_of_sight", None)
        if ask is None:
            return None, f"the opener {type(self.opener).__name__} offers no line of sight"
        return ask()

    def closed(self) -> Tuple[Door, ...]:
        """The doors a policy may open: those still closed that the world does not fix (neither open nor shut)."""
        return tuple(d for d in self.doors if d.id not in self.opened and d.id not in self._fixed)

    def open(self, state: DoorState) -> DoorOutcome:
        """Ask the policy, given ``state`` with the opener's line of sight (``clear``: the slot's, whatever the state
        held), and open what it names; a refusal is recorded too (``refusals``: why, eval side)."""
        from dataclasses import replace
        # no closed door: nothing to judge, so a stage is not read for its geometry
        clear, problem = self.line_of_sight() if state.closed else (None, None)
        state = replace(state, clear=clear)
        out = self.policy.open(state)
        pose = {"x": round(float(state.x), 4), "y": round(float(state.y), 4), "z": round(float(state.z), 4),
                "yaw_deg": round(math.degrees(float(state.yaw)), 3)}
        if out.door is None:
            why = out.detail.get("why")
            rec = {"t": round(float(state.t), 3), "event": "door_refused", "why": why, "policy": self.policy.name,
                   "rule": getattr(self.policy, "rule", None), "pose": pose,
                   **{k: v for k, v in out.detail.items() if k != "why"}}
            if why == NO_GEOMETRY and problem:
                rec["geometry"] = problem
            self.refusals.append(rec)
        if out.door is not None:
            if out.door not in {d.id for d in state.closed}:
                raise ValueError(f"door policy {self.policy.name} named {out.door!r}, which is not a closed door")
            self.opener.set_open(out.door, True)
            self.opened.append(out.door)
            self.events.append({"t": round(float(state.t), 3), "event": "door_opened", "door": out.door,
                                "policy": self.policy.name, "rule": getattr(self.policy, "rule", None), "pose": pose,
                                **out.detail})
        return out

    def truth(self) -> dict:
        """The evaluation side's record: the policy and its rule, the doors, each opening and their count
        (``doors_opened``), each refusal with why (``refused``; a truth that lacks it recorded none: rule 1), and for an
        opener that builds its line of sight (an Isaac stage's, ``StageSight.record``) what that build cost and why it
        gave no geometry (``sight``; absent: an opener that builds none, or a truth older than it), and in a world with
        door states the states (``world``: {open: how many, shut: ids}; none of them is an opening)."""
        out = {"policy": self.policy.name, "rule": getattr(self.policy, "rule", None), "doors": self.count(),
               "opened": [dict(e) for e in self.events], "doors_opened": len(self.events),
               "refused": [dict(e) for e in self.refusals]}
        if self.world is not None:
            out["world"] = self.world.record()
        sight = getattr(self.opener, "sight_record", None)
        if sight is not None:
            out["sight"] = sight()
        return out


__all__ = ["BoxDoors", "DEFAULT_BODY_RADIUS_M", "DEFAULT_DOOR_POLICY", "DOOR_PROBE_M", "Door", "DoorOpener",
           "DoorOutcome", "DoorPolicy", "DoorReport", "DoorSlot", "DoorState", "DEFAULT_STEP_UP_M", "FACING_DEG",
           "MIN_CLEAR_WIDTH_M", "NO_DOOR", "NO_DOOR_WORDS", "NO_SIGHT_LINE", "OCCLUDED", "ORACLE_DOOR", "ORACLE_DOOR_RULE", "OracleDoor",
           "REACH_MARGIN_M", "SIGHT_INTO_M", "SIGHT_HEIGHTS_M", "SIGHT_LINES", "SIGHT_SPACING_M", "StageSight",
           "TriangleSight", "UsdSessionDoors", "WHY", "body_radius", "body_step_up", "doors_of_box_world", "get",
           "in_sight", "names", "opener_for", "register", "render_in_stack", "segments_meet_solid",
           "segments_meet_triangles", "sight_bundles", "solids_clear", "stage_doors"]
