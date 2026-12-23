"""The world ladder: a world rung changes the world an episode runs in while the map stays as drawn.

W0 is the area as mapped. One W0 may name a stage: its area's own W0 stage under an overlay of ours that every world
it is compared with carries alike (a BIM floor's number plates, ``scenes.bim_plates``: the stage pin's rung is ``W0``);
it runs as a stage world, never as the base world (``WorldRung.is_base``), with no layer and no event. A rung above it
(``mapnav.world/1``) may replace the whole stage (``stage``: a pinned stage
of the same floor, P26 part B: a construction snapshot or an earthquake level of a BIM area's ladder, loaded as the
run's stage, never as events; the map stays as drawn), and it may add layers of named objects over the stage and an
event timeline: an event makes an object appear or vanish (a barrier appears, a door closes) at a sim time or when the
robot enters a region. The simulator server applies the rung (``--world FILE``): ``WorldDriver`` wraps the backend,
puts every object back to its initial state on each reset, fires the events as the clock and the robot reach them,
and records each firing (``world_record()``: into the eval truth). The rung's sha256 enters the episode's identity; no map
file is read or written here.

A world may fix its doors' states for the whole trip (``doors``: ``WorldDoors``, ``{"rule", "open", "shut"}``, each door
``{"id", "elements"}``: the stage's door id, the smallest of its elements' paths, and those element prims): every door
of ``open`` is open (its elements inactive on the stage; out of the truth, as the truth leaves every door out), every
door of ``shut`` is shut (its elements on the stage, solid, and solid in the truth: ``door_states_product``), and a
door named in neither is as in a world without the block (closed in the stage, open in the truth, a door policy may
open it). No door policy changes a fixed state: the simulator's door slot opens the world's open doors at every reset
through the backend's door opener and leaves both lists out of what a policy may open (``sim.doors.DoorSlot``; the
backend flag ``world_doors``, ``capability_needs``). The rung's sha256 covers the two lists, never the block's
free-text ``rule``; a rung without a block hashes as before. On its area's W0 stage (no stage pin, or the pin of W0
under an overlay of ours) a block that shuts no door leaves the world W0; one that shuts a door makes it an edit of W0
above it, W1 or more.

A world may stand barriers for the whole trip (``barriers``: ``WorldBarriers``, ``{"rule", "slabs"}``, each slab ``{"id",
"ends", "thickness_m", "height_m"}``): an oriented slab whose bottom edge runs from one end point ``[x, y, z]`` to the
other (z the slab's base there), ``height_m`` tall and ``thickness_m`` thick across that edge, centred on it. One shape
serves every side (``WorldSlab.triangles``: its 8 corners, 12 triangles facing outward): its triangles join the world's
truth (``stage_truth``, ``plan_truth``; an indoor MapLadder area's free floor is made again with them: the runner's
``mapladder_closures``), and an Isaac backend authors it at load as a triangle-mesh collider in the session layer
before physics starts (``sim.barriers``; the backend flag ``world_barriers``, ``capability_needs``), which the world
driver checks before any reset (``barriers_problem``). The rung's sha256 covers the slabs (sorted by id, numbers as
floats), never the block's free-text ``rule``; a rung without a block hashes as before. A block makes the world an edit
of W0 (W1 or more), whose L* is its own.

A backend applies layers through a ``WorldStage``: ``KinematicStage`` on the CPU world and ``CarrierStage`` on the point carrier's box world (a layer of boxes), and
``UsdStage`` for Isaac (a USD sublayer whose prims are switched active), written against the small ``StageLike``
interface so it is tested with a fake stage. A backend applies a rung only when its ``world_events`` flag is set
(``sim.backends``).

Truth follows the world: ``plan_truth`` checks on a grid that the goal stays reachable with every object that is ever
present in place (refused ``WORLD-UNREACHABLE`` unless the rung declares ``goal_may_be_unreachable``), and gives the
rung's L* (the shortest free path) beside the base world's. The runner calls it in the plan, before any run folder
(``mapnav_runner.world_truth``), and writes its answer into the truth dump's ``world_rung``. Only an empty base world
(the CPU world's default flat ground) gives an exact answer there; on any other base world the plan sees the rung's
objects alone, so it can only refuse a rung whose objects by themselves cut the goal off, and the rung's L* is
unknown. SPL and the walk cap keep the episode row's frozen L* (the base world's), which is why a world rung above
W0 is never a comparison run (docs/KNOWN_GAPS.md). Over a stage (``stage_truth``) a rung with a doors block is measured
on its stage's product with its shut doors solid (``door_states_product``; a block that names a door or an element the
product does not hold is refused ``WORLD-DOORS``), beside its base stage as loaded (every door open).
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .capabilities import SimRefusal

SCHEMA = "mapnav.world/1"
BASE_RUNG = "W0"
ACTIONS = ("appear", "vanish")
LAYER_KINDS = ("boxes", "usd")
LADDERS = ("construction", "earthquake")      # a stage rung's ladder (P26 part B): reported apart, never mixed
STAGE_KEYS = ("scene", "area", "ladder", "rung", "root_sha256", "stage_sha256")
INITIAL = ("present", "absent")
BAD_RUNG, BAD_STAGE, UNREACHABLE = "WORLD-SCHEMA", "WORLD-STAGE", "WORLD-UNREACHABLE"
TRUTH_UNSUPPORTED = "WORLD-TRUTH-UNSUPPORTED"     # a rung whose objects the stage truth cannot place (USD layers)
BASELINE_INVALID = "WORLD-EPISODE-INVALID-ON-BASELINE"   # a stage rung's episode its ladder's baseline cannot serve
POINT_ZONE, ROOM_ZONE = "point", "room_walk"   # what a stage truth's goal is measured to (``truth_zone``)
DOORS_KEYS, DOOR_KEYS = ("rule", "open", "shut"), ("id", "elements")    # a world's doors block, and one door of it
BAD_DOORS = "WORLD-DOORS"         # a doors block that names a door or an element the stage does not hold
PRIM_PATH = re.compile(r"^(/[^\W\d]\w*)+$")     # an absolute prim path: each name a USD identifier
BARRIERS_KEYS, SLAB_KEYS = ("rule", "slabs"), ("id", "ends", "thickness_m", "height_m")   # a barriers block, a slab
BAD_BARRIERS = "WORLD-BARRIERS"   # a backend that did not author a world's barriers as the rung names them
SLAB_ID = re.compile(r"^[^\W\d]\w*$")      # a slab's id: a USD identifier (its prim's name on an Isaac stage)
SLAB_THICKNESS_M = (0.05, 1.0)    # a slab's thickness, inclusive: thinner is a sheet, thicker a building
SLAB_MIN_HEIGHT_M = 1.0           # a slab lower than 1 m is a step or a kerb, not a barrier
SLAB_MIN_LENGTH_M = 0.1           # its ends' horizontal distance: a slab must run somewhere


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class Region:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def contains(self, x: float, y: float) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax


@dataclass(frozen=True)
class WorldObject:
    """A named object of a layer: a box on the CPU world (``box``: xmin, xmax, ymin, ymax, zmin, zmax), a prim in a
    USD layer (``prim_path``)."""
    name: str
    initial: str                        # "present" | "absent"
    box: Optional[Tuple[float, float, float, float, float, float]] = None
    prim_path: Optional[str] = None


@dataclass(frozen=True)
class Layer:
    id: str
    kind: str                           # "boxes" | "usd"
    objects: Tuple[WorldObject, ...]
    path: Optional[str] = None          # a USD layer's file
    sha256: Optional[str] = None        # ... and its sha256


@dataclass(frozen=True)
class WorldEvent:
    """``action`` on ``target`` at sim time ``at_s``, or when the robot first enters ``enter``."""
    id: str
    action: str
    target: str
    at_s: Optional[float] = None
    enter: Optional[Region] = None


@dataclass(frozen=True)
class StagePin:
    """The stage a rung runs in instead of the area's (P26 part B): its scene (``<source>:<id>``, the scene store's name,
    whose prepared manifest is the run's ``--area-manifest``), the area and ladder it belongs to, the corpus's rung id,
    its root layer's sha256 and its stage identity (``provenance.stage_identity``), which the loaded stage must have."""
    scene: str
    area: str
    ladder: str
    rung: str
    root_sha256: str
    stage_sha256: str


@dataclass(frozen=True)
class WorldDoor:
    """One door of a world's ``doors`` block: its ``id`` (the stage's door id, the smallest of its elements' paths, as
    the geometry product and the stage scan name it) and its ``elements`` (the prims an opener makes inactive), as the
    world file gives them."""
    id: str
    elements: Tuple[str, ...]


@dataclass(frozen=True)
class WorldDoors:
    """A world's door states, fixed for the whole trip (module docstring): the doors ``open`` and ``shut`` (each a
    tuple of ``WorldDoor``), and ``rule``, the block's free text (why these doors; outside the identity, as the summary
    is)."""
    rule: str
    open: Tuple[WorldDoor, ...] = ()
    shut: Tuple[WorldDoor, ...] = ()

    def ids(self) -> frozenset:
        """Every door the block fixes, open or shut."""
        return frozenset(d.id for d in self.open + self.shut)

    def identity(self) -> dict:
        """What the rung's sha256 covers of the block: each list sorted by door id, each door's elements as given."""
        return {name: [{"id": d.id, "elements": list(d.elements)} for d in sorted(doors, key=lambda d: d.id)]
                for name, doors in (("open", self.open), ("shut", self.shut))}

    def record(self) -> dict:
        """What the evaluation side records of the states (the world's record, the door slot's): how many doors are
        open, and which are shut."""
        return {"open": len(self.open), "shut": sorted(d.id for d in self.shut)}


@dataclass(frozen=True)
class WorldSlab:
    """One slab of a world's ``barriers`` block: its ``id``, its two ``ends`` ((x, y, z) each, z the slab's base at
    that end), its ``thickness_m`` across the line of its ends and its ``height_m`` up from its base."""
    id: str
    ends: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
    thickness_m: float
    height_m: float

    @property
    def length_m(self) -> float:
        """Its ends' horizontal distance."""
        (ax, ay, _), (bx, by, _) = self.ends
        return math.hypot(bx - ax, by - ay)

    def matrix(self):
        """The row-vector 4x4 (USD's convention, ``stage_truth.geometry.transform``) that carries the slab's local box
        (``LOCAL_LO`` .. ``local_hi``: x 0 to 1 along its ends, y across, z up) to the world: x to the line of its ends
        (its base rising from one end's z to the other's), y to the horizontal normal on its left, z up; its
        determinant is the slab's length, so a face that turns outward in the local box turns outward in the world."""
        import numpy as np
        (ax, ay, az), (bx, by, bz) = self.ends
        length = self.length_m
        m = np.zeros((4, 4))
        m[0, :3] = (bx - ax, by - ay, bz - az)
        m[1, :3] = (-(by - ay) / length, (bx - ax) / length, 0.0)
        m[2, :3] = (0.0, 0.0, 1.0)
        m[3, :3] = (ax, ay, az)
        m[3, 3] = 1.0
        return m

    def local_box(self):
        """(lo, hi) of its local box (``matrix``)."""
        return (0.0, -self.thickness_m / 2.0, 0.0), (1.0, self.thickness_m / 2.0, self.height_m)

    def corners(self):
        """Its 8 corners (8, 3) in the world, corner i of ``stage_truth.geometry.box_triangles``'s order (bit 4 the end,
        bit 2 the side, bit 1 the top)."""
        import numpy as np
        from ..stage_truth.geometry import transform
        lo, hi = self.local_box()
        local = np.array([[(hi if i & 4 else lo)[0], (hi if i & 2 else lo)[1], (hi if i & 1 else lo)[2]]
                          for i in range(8)])
        return transform(local, self.matrix())

    def triangles(self):
        """Its 12 triangles (12, 3, 3), facing outward: ``stage_truth.geometry.box_triangles`` of its local box under
        ``matrix``; the same triangles as ``corners()[SLAB_FACES]``, which the Isaac stage authors."""
        from ..stage_truth.geometry import box_triangles
        lo, hi = self.local_box()
        return box_triangles(lo, hi, self.matrix())

    def footprint(self) -> List[Tuple[float, float]]:
        """Its base's four corners in the plane (x, y), in order round it."""
        c = self.corners()
        return [(float(c[i][0]), float(c[i][1])) for i in (0, 4, 6, 2)]

    def top_z_min(self) -> float:
        """The lower of its top's two ends."""
        return min(self.ends[0][2], self.ends[1][2]) + self.height_m

    def distance_xy(self, x: float, y: float) -> float:
        """The distance in the plane from (x, y) to its footprint (0 inside)."""
        (ax, ay, _), (bx, by, _) = self.ends
        length = self.length_m
        ux, uy = (bx - ax) / length, (by - ay) / length
        s = (x - ax) * ux + (y - ay) * uy
        d = -(x - ax) * uy + (y - ay) * ux
        return math.hypot(max(0.0, -s, s - length), max(0.0, abs(d) - self.thickness_m / 2.0))

    def identity(self) -> dict:
        return {"id": self.id, "ends": [[float(v) for v in e] for e in self.ends],
                "thickness_m": float(self.thickness_m), "height_m": float(self.height_m)}


@dataclass(frozen=True)
class WorldBarriers:
    """A world's barriers, standing for the whole trip (module docstring): its ``slabs`` (a tuple of ``WorldSlab``)
    and ``rule``, the block's free text (why these barriers; outside the identity, as the summary is)."""
    rule: str
    slabs: Tuple[WorldSlab, ...] = ()

    def identity(self) -> dict:
        """What the rung's sha256 covers of the block: the slabs sorted by id, their numbers as floats."""
        return {"slabs": [s.identity() for s in sorted(self.slabs, key=lambda s: s.id)]}

    @property
    def sha256(self) -> str:
        """The block's own identity (``identity``): what a backend that authored it reports (``barriers_problem``)."""
        return hashlib.sha256(_canonical(self.identity()).encode()).hexdigest()

    def record(self) -> dict:
        """What the evaluation side records of the barriers (the world's record): how many slabs, their ids and the
        block's sha256."""
        return {"slabs": len(self.slabs), "ids": sorted(s.id for s in self.slabs), "sha256": self.sha256}

    def triangles(self):
        """Every slab's triangles (12 each, in the block's order) as one (N, 3, 3) array."""
        import numpy as np
        return np.concatenate([s.triangles() for s in self.slabs]) if self.slabs else np.zeros((0, 3, 3))


def slab_faces():
    """The 12 triangles of a slab as indices into its 8 corners (``WorldSlab.corners``), facing outward: the box
    faces of ``stage_truth.geometry`` (one copy)."""
    from ..stage_truth.geometry import _BOX_FACES
    return [tuple(int(i) for i in f) for f in _BOX_FACES]


@dataclass(frozen=True)
class WorldRung:
    rung: str
    summary: str
    layers: Tuple[Layer, ...] = ()
    events: Tuple[WorldEvent, ...] = ()
    goal_may_be_unreachable: bool = False
    document: Mapping = field(default_factory=dict, compare=False, repr=False)
    stage: Optional[StagePin] = None
    doors: Optional[WorldDoors] = None
    barriers: Optional[WorldBarriers] = None

    @property
    def is_base(self) -> bool:
        return (not self.layers and not self.events and self.stage is None and self.doors is None
                and self.barriers is None)

    @property
    def sha256(self) -> str:
        """The rung's identity: what it does to the world, as parsed (numbers as floats, defaults filled), without
        its free-text summary. So every base W0 is ``BASE_SHA256``, however its file words it. A stage rung's covers
        its stage pin and not its ``W<n>`` label (the pin's corpus rung names it: a slot added to its ladder later
        moves no rung's identity); a rung without a pin hashes as it did before stage rungs existed. A doors block's
        open and shut doors are covered (``WorldDoors.identity``), never its free-text rule; a rung without one hashes
        as it did before doors blocks existed; so are a barriers block's slabs (``WorldBarriers.identity``)."""
        what = {"schema": SCHEMA, "rung": self.rung if self.stage is None else None,
                "layers": [asdict(x) for x in self.layers], "events": [asdict(e) for e in self.events]}
        if self.stage is not None:
            what["stage"] = asdict(self.stage)
        if self.doors is not None:
            what["doors"] = self.doors.identity()
        if self.barriers is not None:
            what["barriers"] = self.barriers.identity()
        if not self.is_base:
            what["goal_may_be_unreachable"] = self.goal_may_be_unreachable
        return hashlib.sha256(_canonical(what).encode()).hexdigest()

    def objects(self) -> Dict[str, WorldObject]:
        return {o.name: o for layer in self.layers for o in layer.objects}

    def ever_present(self) -> List[WorldObject]:
        """Every object present at some time: initially present, or the target of an ``appear`` event."""
        appear = {e.target for e in self.events if e.action == "appear"}
        return [o for o in self.objects().values() if o.initial == "present" or o.name in appear]


def _refuse(problem: str, fix: str = "correct the world file (mapnav.world/1, mapnav_eval.sim.world)"):
    raise SimRefusal(BAD_RUNG, problem, fix)


def _keys(doc: Mapping, where: str, required: set, optional: set = frozenset()) -> None:
    if not isinstance(doc, Mapping):
        _refuse(f"{where} must be an object")
    missing, extra = required - set(doc), set(doc) - required - set(optional)
    if missing or extra:
        _refuse(f"{where}: missing {sorted(missing)}, unknown {sorted(extra)}")


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _refuse(f"{where} must be a non-empty string, not {value!r}")
    return value


def _list(value, where: str) -> list:
    if not isinstance(value, list):
        _refuse(f"{where} must be a list, not {type(value).__name__}")
    return value


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _refuse(f"{where} must be a finite number, not {value!r}")
    return float(value)


def _region(doc, where: str) -> Region:
    _keys(doc, where, {"xmin", "xmax", "ymin", "ymax"})
    r = Region(*(_number(doc[k], f"{where}.{k}") for k in ("xmin", "xmax", "ymin", "ymax")))
    if r.xmin >= r.xmax or r.ymin >= r.ymax:
        _refuse(f"{where} is empty")
    return r


def _object(doc, kind: str, where: str) -> WorldObject:
    if kind == "boxes":
        _keys(doc, where, {"name", "initial", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
        box = tuple(_number(doc[k], f"{where}.{k}") for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"))
        if box[0] >= box[1] or box[2] >= box[3] or box[4] >= box[5]:
            _refuse(f"{where} is an empty box")
        obj = WorldObject(_text(doc["name"], f"{where}.name"), doc["initial"], box=box)
    else:
        _keys(doc, where, {"name", "initial", "prim_path"})
        obj = WorldObject(_text(doc["name"], f"{where}.name"), doc["initial"],
                          prim_path=_text(doc["prim_path"], f"{where}.prim_path"))
    if obj.initial not in INITIAL:
        _refuse(f"{where}.initial must be one of {list(INITIAL)}, not {obj.initial!r}")
    return obj


def _sha(value, where: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)):
        _refuse(f"{where} must be a sha256 (64 lowercase hex digits), not {value!r}")
    return value


def _stage(doc, where: str = "stage") -> StagePin:
    _keys(doc, where, set(STAGE_KEYS))
    scene = _text(doc["scene"], f"{where}.scene")
    if ":" not in scene or not all(scene.split(":", 1)):
        _refuse(f"{where}.scene {scene!r} is not a scene name <source>:<id>")
    if doc["ladder"] not in LADDERS:
        _refuse(f"{where}.ladder must be one of {list(LADDERS)}, not {doc['ladder']!r}")
    return StagePin(scene, _text(doc["area"], f"{where}.area"), doc["ladder"], _text(doc["rung"], f"{where}.rung"),
                    _sha(doc["root_sha256"], f"{where}.root_sha256"), _sha(doc["stage_sha256"], f"{where}.stage_sha256"))


def _doors(doc, where: str = "doors") -> WorldDoors:
    """A world's doors block, checked (module docstring): ``rule`` a non-empty string; ``open`` and ``shut`` lists of
    ``{"id", "elements"}``, each id a non-empty string named once across both lists, each door's elements a non-empty
    list of absolute prim paths (``PRIM_PATH``), each named once and by one door."""
    _keys(doc, where, set(DOORS_KEYS))
    rule = _text(doc["rule"], f"{where}.rule")
    named: Dict[str, str] = {}               # door id -> the list that names it
    owner: Dict[str, str] = {}               # element -> its door
    lists: Dict[str, Tuple[WorldDoor, ...]] = {}
    for name in ("open", "shut"):
        found = []
        for i, d in enumerate(_list(doc[name], f"{where}.{name}")):
            at = f"{where}.{name}[{i}]"
            _keys(d, at, set(DOOR_KEYS))
            did = _text(d["id"], f"{at}.id")
            if did in named:
                _refuse(f"{at}: door {did!r} is named twice (in {named[did]} and in {name}): a door is open or shut, "
                        "once")
            named[did] = name
            elements = _list(d["elements"], f"{at}.elements")
            if not elements:
                _refuse(f"{at}.elements must name the door's element prims, not none")
            for j, e in enumerate(elements):
                if not (isinstance(e, str) and PRIM_PATH.match(e)):
                    _refuse(f"{at}.elements[{j}] must be an absolute prim path, not {e!r}")
                if e in owner:
                    _refuse(f"{at}.elements[{j}]: {e} is named twice"
                            + ("" if owner[e] == did else f" (an element of door {owner[e]!r} too)"))
                owner[e] = did
            found.append(WorldDoor(did, tuple(elements)))
        lists[name] = tuple(found)
    return WorldDoors(rule, lists["open"], lists["shut"])


def _barriers(doc, where: str = "barriers") -> WorldBarriers:
    """A world's barriers block, checked (module docstring): ``rule`` a non-empty string; ``slabs`` a list of at least
    one ``{"id", "ends", "thickness_m", "height_m"}``, each id a USD identifier named once, its ends two [x, y, z] of
    finite numbers at least ``SLAB_MIN_LENGTH_M`` apart in the plane, its thickness within ``SLAB_THICKNESS_M`` and its
    height at least ``SLAB_MIN_HEIGHT_M``."""
    _keys(doc, where, set(BARRIERS_KEYS))
    rule = _text(doc["rule"], f"{where}.rule")
    given = _list(doc["slabs"], f"{where}.slabs")
    if not given:
        _refuse(f"{where}.slabs must hold at least one slab (a block without one changes nothing: leave it out)")
    slabs, seen = [], set()
    for i, s in enumerate(given):
        at = f"{where}.slabs[{i}]"
        _keys(s, at, set(SLAB_KEYS))
        sid = s["id"]
        if not (isinstance(sid, str) and SLAB_ID.match(sid)):
            _refuse(f"{at}.id must be an identifier (letters, digits and _, not first a digit), not {sid!r}")
        if sid in seen:
            _refuse(f"{at}: slab {sid!r} is named twice")
        seen.add(sid)
        ends = _list(s["ends"], f"{at}.ends")
        if len(ends) != 2:
            _refuse(f"{at}.ends must be two points [x, y, z], not {len(ends)}")
        pts = []
        for j, e in enumerate(ends):
            if not isinstance(e, list) or len(e) != 3:
                _refuse(f"{at}.ends[{j}] must be [x, y, z], not {e!r}")
            pts.append(tuple(_number(v, f"{at}.ends[{j}][{k}]") for k, v in enumerate(e)))
        thickness = _number(s["thickness_m"], f"{at}.thickness_m")
        height = _number(s["height_m"], f"{at}.height_m")
        if not SLAB_THICKNESS_M[0] <= thickness <= SLAB_THICKNESS_M[1]:
            _refuse(f"{at}.thickness_m must lie in [{SLAB_THICKNESS_M[0]}, {SLAB_THICKNESS_M[1]}] m, not {thickness}")
        if height < SLAB_MIN_HEIGHT_M:
            _refuse(f"{at}.height_m must be at least {SLAB_MIN_HEIGHT_M} m (lower is a step), not {height}")
        slab = WorldSlab(sid, (pts[0], pts[1]), thickness, height)
        if slab.length_m < SLAB_MIN_LENGTH_M:
            _refuse(f"{at}.ends lie {slab.length_m:.3f} m apart in the plane, less than {SLAB_MIN_LENGTH_M} m")
        slabs.append(slab)
    return WorldBarriers(rule, tuple(slabs))


def from_document(doc: Mapping) -> WorldRung:
    """A rung from its document, checked (``SimRefusal`` ``WORLD-SCHEMA`` with the problem)."""
    _keys(doc, "the world file", {"schema", "rung", "summary", "layers", "events"},
          {"goal_may_be_unreachable", "stage", "doors", "barriers"})
    if doc["schema"] != SCHEMA:
        _refuse(f"schema {doc['schema']!r} is not {SCHEMA}")
    rung = doc["rung"]
    if not (isinstance(rung, str) and rung.startswith("W") and rung[1:].isdigit()):
        _refuse(f"rung {rung!r} is not W0, W1, ...")
    summary = _text(doc["summary"], "summary")
    layers, names = [], set()
    for i, ld in enumerate(_list(doc["layers"], "layers")):
        where = f"layers[{i}]"
        if not isinstance(ld, Mapping) or ld.get("kind") not in LAYER_KINDS:
            _refuse(f"{where}.kind must be one of {list(LAYER_KINDS)}")
        if ld["kind"] == "usd":
            _keys(ld, where, {"id", "kind", "path", "sha256", "objects"})
        else:
            _keys(ld, where, {"id", "kind", "objects"})
        lid = _text(ld["id"], f"{where}.id")
        path = _text(ld["path"], f"{where}.path") if ld["kind"] == "usd" else None
        sha = _text(ld["sha256"], f"{where}.sha256") if ld["kind"] == "usd" else None
        objs = tuple(_object(o, ld["kind"], f"{where}.objects[{j}]")
                     for j, o in enumerate(_list(ld["objects"], f"{where}.objects")))
        for o in objs:
            if o.name in names:
                _refuse(f"object {o.name!r} is named twice")
            names.add(o.name)
        layers.append(Layer(lid, ld["kind"], objs, path, sha))
    events, ids = [], set()
    for i, ed in enumerate(_list(doc["events"], "events")):
        where = f"events[{i}]"
        _keys(ed, where, {"id", "action", "target"}, {"at_s", "enter"})
        _text(ed["id"], f"{where}.id")
        _text(ed["target"], f"{where}.target")
        if ("at_s" in ed) == ("enter" in ed):
            _refuse(f"{where} fires at a time (at_s) or on entering a region (enter): exactly one")
        if ed["action"] not in ACTIONS:
            _refuse(f"{where}.action must be one of {list(ACTIONS)}, not {ed['action']!r}")
        if ed["target"] not in names:
            _refuse(f"{where}.target {ed['target']!r} is no object of the rung's layers")
        if ed["id"] in ids:
            _refuse(f"event id {ed['id']!r} is used twice")
        ids.add(ed["id"])
        at = None if "at_s" not in ed else _number(ed["at_s"], f"{where}.at_s")
        if at is not None and at < 0:
            _refuse(f"{where}.at_s is negative")
        events.append(WorldEvent(ed["id"], ed["action"], ed["target"], at,
                                 None if "enter" not in ed else _region(ed["enter"], f"{where}.enter")))
    unreachable = doc.get("goal_may_be_unreachable", False)
    if not isinstance(unreachable, bool):
        _refuse("goal_may_be_unreachable must be true or false")
    stage = _stage(doc["stage"]) if "stage" in doc else None
    doors = _doors(doc["doors"]) if "doors" in doc else None
    barriers = _barriers(doc["barriers"]) if "barriers" in doc else None
    out = WorldRung(rung, summary, tuple(layers), tuple(events), unreachable, dict(doc), stage, doors, barriers)
    w0_stage = stage is not None and stage.rung == BASE_RUNG
    shuts = doors is not None and bool(doors.shut)          # a door shut: an edit of the world as mapped
    edits = shuts or barriers is not None                   # ... and so is a barrier
    if w0_stage and (layers or events or (rung != BASE_RUNG and not edits)):
        _refuse(f"rung {rung}: a stage whose rung is W0 is its area's W0 under an overlay of ours (module docstring): "
                "its world file is W0, with no layer and no event; only a doors block that shuts a door or a barriers "
                "block makes it an edit of W0 above it (W1 or more)")
    as_mapped = not layers and not events and (stage is None or w0_stage) and not edits
    if (rung == BASE_RUNG) != as_mapped:
        _refuse(f"rung {rung}: W0 is the area as mapped (no stage, no layer, no event, no shut door and no barrier; or "
                "its own W0 stage under an overlay), and every other rung changes it")
    return out


def load(path) -> WorldRung:
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise SimRefusal(BAD_RUNG, f"world file {path}: {type(exc).__name__}: {exc}", "give a readable JSON file")
    return from_document(doc)


def base_rung() -> WorldRung:
    """W0: the area as mapped. Every run without ``--world`` ran in it (old records too)."""
    return from_document({"schema": SCHEMA, "rung": BASE_RUNG, "summary": "the area as mapped", "layers": [],
                          "events": []})


BASE_SHA256 = base_rung().sha256


def capability_needs(rung: WorldRung) -> List[Tuple[dict, str]]:
    """What a rung needs of its backend's flags (``sim.capabilities``), each with what needs it, as the server
    (``server.check_capabilities``) and the runner (``episode_axes``) ask them: its stage ``world_stages`` (loaded as
    the run's stage, P26 part B), its layers and events ``world_events``, its doors block ``world_doors`` (its door
    states, applied at every reset by the door slot), its barriers block ``world_barriers`` (its slabs, authored at
    load). W0 needs none."""
    out = []
    if rung.stage is not None:
        out.append(({"world_stages": True}, f"world rung {rung.rung}'s stage"))
    if rung.layers or rung.events:
        out.append(({"world_events": True}, f"world rung {rung.rung}"))
    if rung.doors is not None:
        out.append(({"world_doors": True}, f"world rung {rung.rung}'s doors"))
    if rung.barriers is not None:
        out.append(({"world_barriers": True}, f"world rung {rung.rung}'s barriers"))
    return out


def barriers_problem(backend, barriers: Optional[WorldBarriers]) -> Optional[str]:
    """Why a built backend does not stand ``barriers`` (its ``describe()["barriers"]["sha256"]`` is not the block's),
    or None: a backend that does not author them (``sim.barriers``) would run the world without them."""
    if barriers is None:
        return None
    got = (backend.describe().get("barriers") or {}).get("sha256")
    if got == barriers.sha256:
        return None
    return (f"the backend stands the barriers {str(got)[:12]}, not the world's {barriers.sha256[:12]} (a backend "
            "authors a world's barriers at load: sim.barriers, the flag world_barriers)")


# ------------------------------------------------------------------------------------------------- stages
class WorldStage(Protocol):
    """How a backend applies a rung: add a layer once, switch an object's presence at any time."""

    def add_layer(self, layer: Layer) -> None: ...

    def set_present(self, obj: WorldObject, present: bool) -> None: ...


class KinematicStage:
    """The CPU world's stage (``sim.kinematic.KinematicWorld``): a ``boxes`` layer's objects are boxes that join or
    leave ``world.boxes``."""

    def __init__(self, world):
        self.world = world
        self._boxes: Dict[str, Any] = {}

    def add_layer(self, layer: Layer) -> None:
        if layer.kind != "boxes":
            raise SimRefusal(BAD_STAGE, f"layer {layer.id!r} is a {layer.kind} layer; the kinematic world takes boxes",
                             "give the CPU world a boxes layer, or run the rung on a backend with a USD stage")
        from .kinematic import Box
        for o in layer.objects:
            self._boxes[o.name] = Box(*o.box)

    def set_present(self, obj: WorldObject, present: bool) -> None:
        box = self._boxes[obj.name]
        here = any(b is box for b in self.world.boxes)
        if present and not here:
            self.world.boxes.append(box)
        elif not present and here:
            self.world.boxes[:] = [b for b in self.world.boxes if b is not box]


class CarrierStage:
    """The CPU point carrier's stage (``sim.carrier.boxworld.BoxWorld``): a ``boxes`` layer's objects are solids its
    sweeps meet, and boxes of the view its cameras render."""

    def __init__(self, backend):
        self.world, self.view = backend.world, backend._view.world
        self._parts: Dict[str, Tuple[Any, Any]] = {}

    def add_layer(self, layer: Layer) -> None:
        if layer.kind != "boxes":
            raise SimRefusal(BAD_STAGE, f"layer {layer.id!r} is a {layer.kind} layer; the box world takes boxes",
                             "give the CPU world a boxes layer")
        from .carrier.boxworld import Solid
        from .kinematic import Box
        for o in layer.objects:
            x0, x1, y0, y1, z0, z1 = o.box
            solid = Solid(o.name, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                          ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))
            self._parts[o.name] = (solid, Box(*o.box))

    def set_present(self, obj: WorldObject, present: bool) -> None:
        for part, items in zip(self._parts[obj.name], (self.world.solids, self.view.boxes)):
            here = any(x is part for x in items)
            if present and not here:
                items.append(part)
            elif not present and here:
                items[:] = [x for x in items if x is not part]


class StageLike(Protocol):
    """The part of a USD stage the world needs (``PxrStage`` adapts a ``pxr.Usd.Stage``)."""

    def insert_sublayer(self, path: str) -> None: ...

    def set_active(self, prim_path: str, active: bool) -> None: ...


class PxrStage:
    """``StageLike`` over a ``pxr.Usd.Stage`` (inside the Isaac env). Not exercised offline."""

    def __init__(self, stage):
        self.stage = stage

    def insert_sublayer(self, path: str) -> None:    # pragma: no cover - needs pxr
        self.stage.GetRootLayer().subLayerPaths.append(path)

    def set_active(self, prim_path: str, active: bool) -> None:    # pragma: no cover - needs pxr
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise SimRefusal(BAD_STAGE, f"no prim {prim_path} on the stage", "fix the layer's prim_path")
        prim.SetActive(active)


class UsdStage:
    """The Isaac stage: a ``usd`` layer is a sublayer, checked by sha256 before it is inserted; an object is a prim,
    present when active."""

    def __init__(self, stage: StageLike, sha256_of=None):
        from ..hashing import file_sha256
        self.stage, self._sha = stage, sha256_of or file_sha256

    def add_layer(self, layer: Layer) -> None:
        if layer.kind != "usd":
            raise SimRefusal(BAD_STAGE, f"layer {layer.id!r} is a {layer.kind} layer; a USD stage takes usd layers",
                             "give the Isaac stage a usd layer")
        got = self._sha(layer.path)
        if got != layer.sha256:
            raise SimRefusal(BAD_STAGE, f"layer {layer.id!r}: {layer.path} has sha256 {got}, the rung names "
                             f"{layer.sha256}", "re-hash the layer into the rung, or restore the layer file")
        self.stage.insert_sublayer(layer.path)

    def set_present(self, obj: WorldObject, present: bool) -> None:
        self.stage.set_active(obj.prim_path, present)


def stage_for(backend) -> WorldStage:
    """The stage a built backend applies a rung on; ``SimRefusal`` ``WORLD-STAGE`` for a backend without one."""
    from .carrier.cpu_backend import CpuCarrierBackend
    from .kinematic import KinematicBackend
    if isinstance(backend, KinematicBackend):
        return KinematicStage(backend.world)
    if isinstance(backend, CpuCarrierBackend):          # the point and the isolation point on the CPU
        return CarrierStage(backend)
    raise SimRefusal(BAD_STAGE, f"backend {backend.describe().get('backend')!r} has no world stage",
                     "run world rungs on a CPU backend (the Isaac stage is not admitted yet: sim.backends)")


def stage_manifest_problem(rung: WorldRung, area_manifest) -> Optional[str]:
    """Why ``area_manifest`` (the server's ``--area-manifest``) is not the stage rung's, before anything loads: none
    given, unreadable, or its provenance (``mapnav_scene.stage_sha256``) not the rung's pinned stage identity. None:
    it is. (After load, ``WorldDriver`` checks what the backend actually hashed.)"""
    if rung.stage is None:
        return None
    if not area_manifest:
        return f"rung {rung.rung} runs in the stage of {rung.stage.scene}: give its manifest as --area-manifest"
    try:
        doc = json.loads(Path(area_manifest).read_text())
    except (OSError, ValueError) as exc:
        return f"--area-manifest {area_manifest}: {type(exc).__name__}: {exc}"
    got = ((doc.get("mapnav_scene") or {}) if isinstance(doc, dict) else {}).get("stage_sha256")
    if got != rung.stage.stage_sha256:
        return (f"rung {rung.rung} runs in stage {rung.stage.stage_sha256[:12]} ({rung.stage.scene}); --area-manifest "
                f"{area_manifest} names stage {str(got)[:12]}")
    return None


def loaded_stage_problem(backend, scene: str, pinned_sha256: Optional[str]) -> Optional[str]:
    """Why the stage a built backend loaded is not the pinned stage of ``scene`` (its ``loaded_identity``, hashed from
    the files it opened, against ``pinned_sha256``), or None: one check for every pinned stage a run names, a world
    rung's (``WorldDriver``) and a BIM area's W0 (the server, ``scenes.bim.pinned_identity``)."""
    loaded = (dict(backend.loaded_identity()) if hasattr(backend, "loaded_identity") else {}).get("stage_sha256")
    if pinned_sha256 is None:
        return f"{scene} pins no stage identity yet: its stage cannot be told from another (prepare it with --pin)"
    if loaded != pinned_sha256:
        return f"{scene} runs in stage {pinned_sha256[:12]}; the backend loaded {str(loaded)[:12]}"
    return None


# ------------------------------------------------------------------------------------------------- the driver
class WorldDriver:
    """A backend with a rung applied (``sim.backend.RobotBackend`` by delegation). The layers are added once; each
    ``reset`` puts every object back to its initial state and re-arms the events; each ``step`` fires the events
    due, in timeline order, and records them (``world_record``)."""

    def __init__(self, backend, rung: WorldRung, stage: Optional[WorldStage] = None):
        self._backend, self.rung = backend, rung
        self._base_identity = dict(backend.loaded_identity()) if hasattr(backend, "loaded_identity") else None
        self._base_world = backend.describe().get("world_sha256")     # a box world's spec before any layer
        why = barriers_problem(backend, rung.barriers)       # authored at load (sim.barriers): checked, never assumed
        if why:
            raise SimRefusal(BAD_BARRIERS, f"rung {rung.rung}: {why}",
                             "run the world on a backend that authors its barriers (the flag world_barriers)")
        if rung.stage is not None:            # the backend loaded the rung's stage as its own: it must be the pinned one
            why = loaded_stage_problem(backend, f"rung {rung.rung} ({rung.stage.scene})", rung.stage.stage_sha256)
            if why:
                raise SimRefusal(BAD_STAGE, why,
                                 f"give the server the rung's stage as its --area-manifest (the scene {rung.stage.scene})")
        needs_stage = bool(rung.layers or rung.events)   # a stage rung alone changes nothing after load
        self._stage = stage if stage is not None else stage_for(backend) if needs_stage else None
        for layer in rung.layers:
            self._stage.add_layer(layer)
        self._objects = rung.objects()
        self._fired: List[dict] = []
        self._pending: List[WorldEvent] = []
        self._arm()

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def _arm(self) -> None:
        for o in self._objects.values():
            self._stage.set_present(o, o.initial == "present")
        self._fired = []
        self._pending = sorted(self.rung.events, key=lambda e: (e.at_s is None, e.at_s or 0.0, e.id))

    def reset(self, x: float, y: float, yaw_rad: float, z_ground: Optional[float] = None) -> None:
        self._arm()
        self._backend.reset(x, y, yaw_rad, z_ground=z_ground)

    def step(self) -> None:
        self._backend.step()
        if not self._pending:
            return
        st = self._backend.true_state()
        due = [e for e in self._pending
               if (e.at_s is not None and st.t >= e.at_s) or (e.enter is not None and e.enter.contains(st.x, st.y))]
        for e in due:
            self._stage.set_present(self._objects[e.target], e.action == "appear")
            self._fired.append({"id": e.id, "action": e.action, "target": e.target, "t_sim": st.t,
                                "robot_xy": [st.x, st.y]})
            self._pending.remove(e)

    def describe(self) -> dict:
        """The backend's description with the rung; a box world's ``world_sha256`` stays the base spec's, as loaded,
        however the events have changed the world since."""
        out = {**self._backend.describe(), "world": {"rung": self.rung.rung, "sha256": self.rung.sha256}}
        if self._base_world is not None:
            out["world_sha256"] = self._base_world
        return out

    def loaded_identity(self) -> dict:
        """The base stage's identity as loaded (before any layer) and the rung's sha256."""
        return {**(self._base_identity or {}), "world_sha256": self.rung.sha256}

    def world_record(self) -> dict:
        """The rung, every event fired in this episode, the door states it fixes (``WorldDoors.record``) and the
        barriers it stands (``WorldBarriers.record``) (EVAL SIDE: into the truth dump)."""
        out = {"rung": self.rung.rung, "sha256": self.rung.sha256, "events": [dict(e) for e in self._fired]}
        if self.rung.stage is not None:
            out["stage"] = asdict(self.rung.stage)
        if self.rung.doors is not None:
            out["doors"] = self.rung.doors.record()
        if self.rung.barriers is not None:
            out["barriers"] = self.rung.barriers.record()
        return out


# ------------------------------------------------------------------------------------------------- truth
GRID_M = 0.1
MAX_GRID_CELLS_PER_SIDE = 1500      # a longer trip's grid coarsens (grid_m in the record) instead of growing past this


def relevant_bounds(solids: Sequence, start: Tuple[float, float], goal: Tuple[float, float], radius_m: float,
                    margin_m: float) -> Tuple[float, float, float, float]:
    """The box around start and goal that grows to take in every solid (inflated by ``radius_m``) it meets, plus
    ``margin_m``, until no further solid meets it. The shortest path avoiding the solids inside lies in their convex
    hull with both ends, so inside this box; a solid outside it touches neither that path nor the box, so leaving it
    out changes neither reachability nor L*, and a far-away object does not blow the grid up."""
    x0, x1 = min(start[0], goal[0]) - margin_m, max(start[0], goal[0]) + margin_m
    y0, y1 = min(start[1], goal[1]) - margin_m, max(start[1], goal[1]) + margin_m
    left = [tuple(b) for b in solids]
    grew = True
    while grew:
        grew = False
        for b in list(left):
            if b[0] - radius_m <= x1 and b[1] + radius_m >= x0 and b[2] - radius_m <= y1 and b[3] + radius_m >= y0:
                x0, x1 = min(x0, b[0] - margin_m), max(x1, b[1] + margin_m)
                y0, y1 = min(y0, b[2] - margin_m), max(y1, b[3] + margin_m)
                left.remove(b)
                grew = True
    return x0, x1, y0, y1


def _free_path_length(blocked, start: Tuple[float, float], goal: Tuple[float, float], bounds, cell: float):
    """Shortest 8-connected path length over free cells (None: no path)."""
    x0, x1, y0, y1 = bounds
    nx, ny = int(math.ceil((x1 - x0) / cell)) + 1, int(math.ceil((y1 - y0) / cell)) + 1

    def idx(p):
        return (min(nx - 1, max(0, int(round((p[0] - x0) / cell)))), min(ny - 1, max(0, int(round((p[1] - y0) / cell)))))

    def free(i, j):
        return not blocked(x0 + i * cell, y0 + j * cell)
    s, g = idx(start), idx(goal)
    if not free(*s) or not free(*g):
        return None
    dist = {s: 0.0}
    heap = [(0.0, s)]
    steps = [(di, dj, cell * math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if (i, j) == g:
            return d
        if d > dist[(i, j)]:
            continue
        for di, dj, w in steps:
            n = (i + di, j + dj)
            if 0 <= n[0] < nx and 0 <= n[1] < ny and free(*n) and d + w < dist.get(n, math.inf):
                dist[n] = d + w
                heapq.heappush(heap, (d + w, n))
    return None


def plan_truth(rung: WorldRung, base_boxes: Sequence, start: Tuple[float, float], goal: Tuple[float, float], *,
               radius_m: float, bounds: Optional[Tuple[float, float, float, float]] = None,
               step_height_m: float = 0.2, margin_m: float = 2.0, cell_m: float = GRID_M) -> dict:
    """The rung's truth on the CPU world: the free path length from start to goal (L*, on a ``cell_m`` grid inside
    the area's ``bounds`` (xmin, xmax, ymin, ymax); default: ``relevant_bounds``, with the cell coarsened so no side
    passes ``MAX_GRID_CELLS_PER_SIDE``) with every object that is ever present in place, beside the base world's.
    Refused ``WORLD-UNREACHABLE`` when the goal is cut off and the rung does not declare
    ``goal_may_be_unreachable``. A barriers block's slabs are solids too (each by its footprint, ``WorldSlab``) where
    their top is at least the step's height."""
    boxes = [tuple(b) for b in base_boxes] + [o.box for o in rung.ever_present() if o.box is not None]
    solid = [b for b in boxes if b[5] >= step_height_m]
    slabs = [s for s in (rung.barriers.slabs if rung.barriers is not None else ()) if s.top_z_min() >= step_height_m]
    if bounds is None:
        hulls = [(min(p[0] for p in s.footprint()), max(p[0] for p in s.footprint()),
                  min(p[1] for p in s.footprint()), max(p[1] for p in s.footprint()), 0.0, s.top_z_min())
                 for s in slabs]
        bounds = relevant_bounds(solid + hulls, start, goal, radius_m, margin_m)
        cell_m = max(cell_m, max(bounds[1] - bounds[0], bounds[3] - bounds[2]) / MAX_GRID_CELLS_PER_SIDE)

    def blocked_by(bs, ss=()):
        def blocked(x, y):
            return (any(math.hypot(x - min(max(x, b[0]), b[1]), y - min(max(y, b[2]), b[3])) < radius_m for b in bs)
                    or any(s.distance_xy(x, y) < radius_m for s in ss))
        return blocked
    base_solid = [tuple(b) for b in base_boxes if b[5] >= step_height_m]
    base_len = _free_path_length(blocked_by(base_solid), start, goal, bounds, cell_m)
    rung_len = _free_path_length(blocked_by(solid, slabs), start, goal, bounds, cell_m)
    if rung_len is None and not rung.goal_may_be_unreachable:
        raise SimRefusal(UNREACHABLE, f"rung {rung.rung} cuts the goal off from the start",
                         "move the rung's objects, or declare goal_may_be_unreachable in the rung")
    return {"rung": rung.rung, "world_sha256": rung.sha256, "ref_length_m": rung_len, "base_ref_length_m": base_len,
            "reachable": rung_len is not None, "grid_m": cell_m}


def goal_zone_rule(goal) -> str:
    """The rule a stage truth's goal is measured by (``truth_zone``): ``ROOM_ZONE`` for a room goal, else
    ``POINT_ZONE``."""
    return ROOM_ZONE if isinstance(goal, Mapping) and goal.get("room") else POINT_ZONE


def room_zone_nodes(wf, rings, level_m: float, radius_m: float):
    """The nodes of a walkable field the scorer counts as arrived in a room's zone of ``radius_m``: (K, ny, nx) bool,
    every node whose walk to the room's floor is within the radius, as ``score.room_zone.RoomZone.build`` measures and
    stores it (``floor_mask``, ``walk_to``, kept float32) and ``score.episode`` compares it (``d <= radius``); none
    when the room has no floor on the field. Composed from ``score.room_zone``'s public functions, never a copy of
    them, and outside the scorer's files, so the scorer's identity (``SCORER_FILES``, ``room_zone.code_sha256``) stays.
    At a node's cell centre and level ``RoomZone.distance`` returns that node's own walk, so these are exactly the
    nodes where the scorer's distance is within the radius."""
    import numpy as np
    from ..score import room_zone as RZ
    floor = RZ.floor_mask(wf, rings, level_m)
    if not floor.any():
        return floor
    with np.errstate(invalid="ignore"):                  # NaN (a node the body cannot stand at) is never within
        return np.asarray(RZ.walk_to(wf, floor), np.float32) <= float(radius_m)


def truth_zone(wf, goal, goal_radius_m: float = 0.0) -> Tuple[dict, Optional[str]]:
    """(the stage truth's goal zone on one field, why it holds no node or None) of a stage truth's goal:

    - a **room goal** ``{"point": [x, y], "room": {"id", "outline" (its rings), "floor_level_m", "walk_m"}}`` is
      measured to the nodes the scorer counts as arrived (fw-27 (4)): the room's floor on this field plus ``walk_m``
      walked (its area's headline radius), ``room_zone_nodes``, as a node set (``{"nodes": ...}``); a room
      whose zone holds no node the body can stand at on this field (its floor covered, missing or at another level)
      gets its reason;
    - **any other goal** (a point ``(x, y)`` or ``{"point": [x, y]}``: an object or point goal's reference point, a
      MapLadder area's, a G* probe's) keeps the point, within ``goal_radius_m``.

    The zone is the field's own: each stage and body is measured to its own room zone, never another's."""
    if goal_zone_rule(goal) == ROOM_ZONE:
        room = goal["room"]
        nodes = room_zone_nodes(wf, room["outline"], float(room["floor_level_m"]), float(room["walk_m"]))
        why = None if nodes.any() else (
            f"room {room.get('id')!r} has no node the body can stand at within {float(room['walk_m']):g} m walked of "
            f"its floor on this stage (no standable node inside its outline within a step of "
            f"{float(room['floor_level_m'])} m)")
        return {"nodes": nodes}, why
    p = goal["point"] if isinstance(goal, Mapping) else goal
    return {"point": [float(p[0]), float(p[1])], "radius_m": float(goal_radius_m)}, None


def zone_answer(wf, start: Sequence[float], goal, *, goal_radius_m: float = 0.0, zone=None) -> dict:
    """``stage_truth.query.answer`` (no path) from ``start`` to the goal's zone on one field (``truth_zone``; ``zone``:
    the pair ``truth_zone`` gave for this field, when the caller made it already), an empty room zone's reason as the
    answer's ``reason``. ``FieldError`` as ``answer`` raises it (a start the body cannot stand at)."""
    from ..stage_truth import query as Q
    zone, empty = zone if zone is not None else truth_zone(wf, goal, goal_radius_m)
    out = Q.answer(wf, start, zone, with_path=False)
    if empty is not None and not out["reachable"]:
        out["reason"] = empty
    return out


def door_states_problem(doors: WorldDoors, product) -> Optional[str]:
    """Why a doors block is not the stage's whose geometry product is ``product`` (its door records are the stage's
    doors by the product's rules, ``stage_truth.geometry.group_doors``), or None: every door it names is one of the
    product's by its id, its elements exactly that door's (a door named in part would stand half open)."""
    held = {d["id"]: d for d in product.doors}
    for name, listed in (("open", doors.open), ("shut", doors.shut)):
        for d in listed:
            rec = held.get(d.id)
            if rec is None:
                return f"{name} door {d.id!r} is no door of the stage (its product holds {len(held)})"
            if sorted(set(d.elements)) != sorted(rec["elements"]):
                return (f"{name} door {d.id!r} names the elements {sorted(set(d.elements))}; the stage's door is made of "
                        f"{sorted(rec['elements'])}")
    return None


def with_doors_shut(product, ids: Sequence[str]):
    """``product`` with the doors ``ids`` shut, as a new product (never an edit of the pinned one): their owners lose
    their ``door`` tag and the door list loses them, so ``truth_triangles()`` counts their leaves solid; its provenance
    records ``doors_shut`` (``doors``: the ids, sorted; ``base_content_sha256``: ``product``'s digest). No id: the
    product itself. An id the product does not list is refused ``WORLD-DOORS``."""
    from ..stage_truth import geometry as G
    ids = sorted(set(ids))
    held = {d["id"] for d in product.doors}
    unknown = [i for i in ids if i not in held]
    if unknown:
        raise SimRefusal(BAD_DOORS, f"doors {unknown[:5]} are no doors of the geometry product",
                         "shut only the stage's own doors (its product's door records)")
    if not ids:
        return product
    shut = set(ids)
    owners = [{k: v for k, v in o.items() if k != "door"} if o.get("door") in shut else dict(o)
              for o in product.owners]
    doors = [dict(d) for d in product.doors if d["id"] not in shut]
    provenance = dict(product.provenance, doors_shut={"doors": ids, "base_content_sha256": product.digest})
    return G.GeometryProduct(product.triangles, product.owner, owners, provenance, doors=doors)


def door_states_product(rung: WorldRung, product):
    """The product a rung's stage truth is measured on as its world stands for the whole trip: ``product`` itself for
    a rung without a doors block; with one, the block checked against it (refused ``WORLD-DOORS`` when it names a door
    or an element the product does not hold, ``door_states_problem``) and its shut doors solid (``with_doors_shut``).
    Its open doors and the doors named in neither stay out of the truth, as every door is (fw-27 (1))."""
    if rung.doors is None:
        return product
    why = door_states_problem(rung.doors, product)
    if why:
        raise SimRefusal(BAD_DOORS, f"rung {rung.rung}'s doors block is not its stage's: {why}",
                         "name the stage's own doors, each by its id and all its elements (the geometry product's "
                         "door records)")
    return with_doors_shut(product, [d.id for d in rung.doors.shut])


def stage_truth(rung: WorldRung, product, carrier: dict, start: Sequence[float], goal, *,
                goal_radius_m: float = 0.0, base=None) -> dict:
    """The rung's truth over a stage the evaluation side holds the geometry of (P26, ``mapnav_eval.stage_truth``): the
    base stage's collision triangles (``product``, a pinned geometry product) with every object of the rung that is
    ever present beside them, for the body of ``carrier`` (a carrier config dict): the walk length L* of the base stage
    and of the rung, from ``start`` ([x, y] or [x, y, z]) to the goal's zone (``truth_zone``: a room goal's headline
    zone, the nodes the scorer counts as arrived, each stage's own; any other goal's point within ``goal_radius_m``),
    both exact to the stage truth's stated bound. Refused ``WORLD-UNREACHABLE`` as ``plan_truth`` is. The same keys as
    ``plan_truth``, with ``grid_m`` the cell the body's resolution rule chose and the geometry and body named, and
    ``goal_zone`` ``ROOM_ZONE`` for a room goal (absent for a point: a record without it reads as a point). A rung
    holding objects of a USD layer is refused ``WORLD-TRUTH-UNSUPPORTED``: their geometry is not in the base stage's
    product, so its truth would leave them out. A rung with a doors block is measured on ``door_states_product`` of
    ``product`` (its shut doors solid; refused ``WORLD-DOORS`` for a block the product does not hold), its base as
    loaded; ``geometry_sha256`` names ``product`` as given, as it does under a rung's boxes. A barriers block's slabs
    join the product as its boxes do (``WorldSlab.triangles``, each slab one owner ``rung/<W>/barrier/<id>``).

    A stage rung (``rung.stage``, P26 part B): ``product`` is its own stage's (refused ``WORLD-STAGE`` when the
    product names another stage), and ``base`` its ladder's baseline's product (the area's W0 for the construction
    ladder, the earthquake ladder's own PGA 0 stage for it), for ``base_ref_length_m`` (None without it), measured to
    the baseline stage's own zone; an episode whose start the baseline cannot stand at or whose goal it cannot reach
    is refused ``BASELINE_INVALID``: it cannot measure that ladder. A start the body cannot stand at in the rung's
    stage (its floor not built yet, debris on it), or a room whose zone holds no standable node there, is unreachable
    there, with its reason, never an error: the rung changed it."""
    import numpy as np
    from ..stage_truth import geometry as G, query as Q
    from ..stage_truth.field import FieldError
    usd = [o.name for layer in rung.layers if layer.kind != "boxes" for o in layer.objects]
    if usd:
        raise SimRefusal(TRUTH_UNSUPPORTED, f"rung {rung.rung} holds USD-layer objects {usd[:5]}, whose geometry the "
                         "stage truth does not have", "make its objects boxes, or wait for the stage rungs' support")
    if rung.stage is not None:
        made_of = (product.provenance.get("stage") or {}).get("stage_sha256")
        if made_of != rung.stage.stage_sha256:
            raise SimRefusal(BAD_STAGE, f"rung {rung.rung}: the geometry product is of stage {made_of}, the rung's "
                             f"stage is {rung.stage.stage_sha256}", "extract the rung's own stage")
    as_loaded = product
    product = door_states_product(rung, product)      # its doors block: its shut doors solid for the whole trip
    extra = [o.box for o in rung.ever_present() if o.box is not None]
    slabs = list(rung.barriers.slabs) if rung.barriers is not None else []
    with_rung = product
    if extra or slabs:
        tris = np.concatenate([product.triangles] + [G.box_triangles(b[0::2], b[1::2]).astype(np.float32)
                                                     for b in extra]
                              + [s.triangles().astype(np.float32) for s in slabs])
        owner = np.concatenate([product.owner] + [np.full(12, len(product.owners) + k, np.int32)
                                                  for k in range(len(extra) + len(slabs))])
        owners = product.owners + [{"path": f"rung/{rung.rung}/box/{k}", "type": "Cube", "approximation": "box"}
                                   for k in range(len(extra))]
        owners += [{"path": f"rung/{rung.rung}/barrier/{s.id}", "type": "Mesh", "approximation": "none"}
                   for s in slabs]
        objects = {"rung": rung.rung, "world_sha256": rung.sha256, "base_content_sha256": product.digest,
                   "boxes": len(extra)}
        if slabs:
            objects["barriers"] = len(slabs)
        prov = dict(product.provenance, rung_objects=objects)
        with_rung = G.GeometryProduct(tris, owner, owners, prov, doors=product.doors)   # its doors as they were

    def measure(prod, wf=None):            # one field per stage, measured to its own zone
        return zone_answer(Q.walkable_field(prod, carrier) if wf is None else wf, start, goal,
                           goal_radius_m=goal_radius_m)

    if rung.stage is not None:
        wf = Q.walkable_field(with_rung, carrier)
        try:
            mine = measure(with_rung, wf)
        except FieldError as exc:
            if exc.code != Q.START_NOT_STANDABLE:
                raise
            mine = {"reachable": False, "l_star_m": None, "reason": f"the start is not standable here: {exc}",
                    "provenance": wf.provenance}
        if base is not None:
            try:
                base = measure(base)
            except FieldError as exc:
                raise SimRefusal(BASELINE_INVALID, f"rung {rung.rung}: its ladder's baseline stage cannot serve this "
                                 f"episode ({exc})", "run the episode on a ladder whose baseline serves it") from None
            if not base["reachable"]:
                raise SimRefusal(BASELINE_INVALID, f"rung {rung.rung}: on its ladder's baseline stage the goal is not "
                                 f"reachable ({base['reason']})", "run the episode on a ladder whose baseline "
                                 "serves it")
    else:
        base = measure(as_loaded)
        mine = base if with_rung is as_loaded else measure(with_rung)
    if not mine["reachable"] and not rung.goal_may_be_unreachable:
        raise SimRefusal(UNREACHABLE, f"rung {rung.rung} cuts the goal off from the start",
                         "move the rung's objects, or declare goal_may_be_unreachable in the rung")
    out = {"rung": rung.rung, "world_sha256": rung.sha256, "ref_length_m": mine["l_star_m"],
           "base_ref_length_m": None if base is None else base["l_star_m"], "reachable": mine["reachable"],
           "grid_m": mine["provenance"]["cell_m"], "geometry_sha256": as_loaded.digest,
           "body_sha256": mine["provenance"]["body_sha256"], "method": "stage truth (mapnav_eval.stage_truth)"}
    if rung.stage is not None:
        out["unreachable_reason"] = mine.get("reason")
    if goal_zone_rule(goal) == ROOM_ZONE:
        out["goal_zone"] = ROOM_ZONE
    return out


__all__ = ["ACTIONS", "BAD_BARRIERS", "BARRIERS_KEYS", "SLAB_ID", "SLAB_KEYS", "SLAB_MIN_HEIGHT_M", "SLAB_MIN_LENGTH_M",
           "SLAB_THICKNESS_M", "WorldBarriers", "WorldSlab", "barriers_problem", "slab_faces",
           "BAD_DOORS", "BASELINE_INVALID", "DOORS_KEYS", "DOOR_KEYS", "PRIM_PATH", "WorldDoor",
           "WorldDoors", "capability_needs", "door_states_problem", "door_states_product", "with_doors_shut", "POINT_ZONE", "ROOM_ZONE", "goal_zone_rule", "room_zone_nodes", "truth_zone", "zone_answer", "BAD_RUNG", "BAD_STAGE", "BASE_RUNG", "BASE_SHA256", "KinematicStage", "LADDERS", "Layer",
           "STAGE_KEYS", "StagePin", "loaded_stage_problem", "stage_manifest_problem",
           "MAX_GRID_CELLS_PER_SIDE", "PxrStage", "TRUTH_UNSUPPORTED", "Region", "SCHEMA", "StageLike", "UNREACHABLE", "UsdStage",
           "WorldDriver", "WorldEvent", "WorldObject", "WorldRung", "WorldStage", "CarrierStage", "base_rung",
           "from_document", "load", "plan_truth", "relevant_bounds", "stage_for", "stage_truth"]
