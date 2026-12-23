"""The episodes of a MapLadder area, drawn from its truth (evaluation side): ``./mapnav area draw <A>`` (``areas``).

``draw(data)`` takes an area's prepared truth (``AreaData``: its spec ``area.json``, its ground-truth walkway graph G*,
its road graph R*, each level's warp and labels) and returns its episode rows and the draw's record. No GPU, no Isaac,
no model; the same truth always gives the same bytes.

The policy (the owner's, 26 Oct 2026, the Stage-1 episode policy of the plan, to-do 4; each constant names its source):
- 6 episodes per area: 3 length classes x 2 start classes. The length is the shortest walk on G* from the start to the
  goal (to its nearest target node); outdoors < 100 / 100-200 / > 200 m, indoors < 5 / 5-10 / > 10 m.
- Start class "landmark": the start lies within a 10 u walk on G* of the front node of a drawn top-K landmark other
  than the goal; otherwise "general".
- Goals: the top-K landmarks (their footprints and front node) and the hub (its L4 branch set) where every level's map
  names it: an unnamed hub cannot be asked for (pending review, D2). A hub is one area, the convex hull of its branch
  nodes' 0.5 m discs, as the scorer scores it (owner decision O89): the start rule and the frozen length measure that
  area, taken from the scorer's own ``goal_members`` (``hub_zone``).
- The whole route (its nodes and its edges' polylines) lies inside the frame less the edge margin: 10 m outdoors, 1 m
  indoors.
- The start rule (owner decision O26): the start lies more than its area's outer success zone plus the runner's
  settling tolerance from the goal's footprint (``mapnav_eval.score.success_zones``, ``episode.SETTLED_START_MAX_M``:
  more than 11 m outdoors, more than 3 m indoors), measured as the scorer measures it (``d_goal``; an area family's
  own ``AreaData.distance`` where it gives one: a BIM area's rooms by walking, fw-27 (4)).
- Where a start may lie: every G* node, unless the area family gives its own rule (``AreaData.no_start``: a BIM floor
  whose places file declares one, fw-31); a node the rule refuses is never a candidate start, the rows'
  ``start_rule.no_start`` and the record's ``no_start`` name the rule (its nodes left out, by reason), and an area
  without one draws as before.
- Spread (pending review), deterministic: every draw is SeedSequence output (NumPy keeps it stable across versions),
  depending only on ``SEED``, the dataset's area id and the slot, so an area whose files do not change keeps its
  episodes. The goals of an area's 6 episodes are as many different goals as the cells allow, then as evenly used as
  they allow; each cell's start is drawn among its candidates, never a start node used before in the area and at
  least 10 u from the starts already drawn where possible. An empty cell takes the other start class of its length
  class (so every length class keeps 2 episodes), recorded in its rows.
- Starts are G* nodes; the start's yaw is uniform in [0, 360) degrees (world yaw, counter-clockwise from +x), drawn
  from the episode's own stream, so it says nothing of the route (the rule of area C's rows).
- G*: where several edges join two nodes, a walk takes the shortest (``walk_edges``); a self-loop, an id named twice
  and an edge whose polyline does not run from its u to its v (the dataset's rule, which the runner's G* route reads,
  ``truth.gstar_route_polyline``) are refused.

Each episode is the same start, goal and walk at every map level: one row per level (``episode_id``
``area_<A>-<L>-<split>-<slot>``, ``ladder_episode`` ``area_<A>-<split>-<slot>`` naming the five), in the row format the
runner and the scorer read (``wg-episodes-2``'s fields), with per level its goal's label (``goal.name``) and the
setting-K start pose through that level's warp. The frozen length SPL divides by (R8) and the walk cap is set from
(O31), ``ref_length_m``, is the ideal walk into the headline zone (pending review, D5, ``ideal_walk``): the shortest
way from the start into the headline zone of the goal's footprint that walks on G* and leaves it only by a straight
step from one of the goal's target nodes to the footprint (the step D5 adds where the walk to the goal's front node
never enters the zone). ``reference_route.polyline`` is that way; ``reference_route.gt_*`` keep the shortest walk to
the goal's nearest target node, whose length gives the length class. Each episode records its route-decision bits on
that walk (``route_bits``) and its request sentence, or none while the area's sentences wait for their approval (owner
decision O27: ``area_requests``).

An indoor area whose manifest pins a free floor (owner decision O91, ``free_floor``) has each drawn episode placed on
it, the same at every level: the goal, the cell and the walk on G* as drawn; the start on the free floor, the frozen
length the walk on it into the zone and the bits along that walk (``free_floor.place_episodes``).

An area whose manifest pins slot fixes (owner decision O97, ``AreaData.slot_fixes``) has each fixed slot's goal and
start node named by the owner's decision in place of the policy's pick (``fix_slots``): the slot keeps its cell, the
pair must be one of that cell's candidates (so the start rule, the edge margin and both classes hold), its start no
other episode's, and its rows are built from that candidate by the same code as every other row (its walk, frozen
length, bits and every field). Every other slot keeps the policy's pick, so its rows keep their bytes.

A fixed slot may also carry the owner's start shift (owner decision O101, ``SLOT_FIX_SHIFT``), in the spirit of the
free floor's moved starts (O91): the slot keeps its cell, goal and start node, a candidate as above, and its start
moves from the node's point (the start the runner would reset at, to the millimetre) by the pinned offset
(``shifted_start``). The moved start must keep the start rule and the edge margin; its frozen length is measured again
from there (``SHIFT_RULE``: its straight step back to its start node, then that node's ideal walk), its bits on the
walk from there, and its rows record where it was drawn and how far it moved (``start_shift``). An area whose starts
and walks are not G*'s (a free floor, O91, or an area family's own reference walk) takes no shift.
"""
from __future__ import annotations

import collections
import copy
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

GENERATOR = "mapnav_runner.episode_draw/1"
ROW_SCHEMA = "mapladder-episode-1"       # the runner's row format (wg-episodes-2's fields) plus the draw's own
SEED = 20261026                          # the Stage-1 draw (26 Oct 2026); every stream below is derived from it
LEVELS = ("L0", "L1", "L2", "L3", "L4")
LENGTH_CUTS_M = {"outdoor": (100.0, 200.0), "indoor": (5.0, 10.0)}      # owner, 26 Oct 2026
LENGTH_CLASSES = ("short", "mid", "long")
START_CLASSES = ("landmark", "general")
CELLS = [(lc, sc) for lc in LENGTH_CLASSES for sc in START_CLASSES]    # the slot order 1..6
NEAR_LANDMARK_WALK_U = 10.0          # owner, 26 Oct 2026: within a 10 u walk of a drawn top-K landmark not the goal
EDGE_MARGIN_M = {"outdoor": 10.0, "indoor": 1.0}                        # owner, 26 Oct 2026: the route clear of the edge
POSITION_DISC_M = 0.5                # mapnav_eval.score.footprint_geometry: a member given by its position is this disc
SPREAD_MIN_U = 10.0                  # pending review: starts of one area at least this far apart where possible
HUB_GOAL = "named"                   # pending review (D2): the hub is a goal where every level's map names it
EDGE_END_TOL_M = 0.001               # a G* edge's polyline starts at its u and ends at its v (the dataset's own rule)
NO_START_SCREEN = "start where the area's own start rule allows none"   # AreaData.no_start's screen line
REF_STEP_M = 0.05                    # the reference route sampled this finely for its first point in the zone ...
REF_BISECT = 40                      # ... and that point found by bisection between two samples
YAW_RULE = ("uniform in [0, 360) deg, world yaw counter-clockwise from +x, from the episode stream "
            "SeedSequence([SEED, area key, 3, slot]): independent of the route")
# How a landmark goal's pieces become the zone the draw, the checks and the scorer measure (``goal_zone``), per area
# (``AreaData.goal_zone``, the manifest's ``goal_zone``; clean round W2, decided by the lead of the repair):
# - "footprint": each piece of the landmark its own member (the rule until the clean round; min over the members);
# - "one_area": one member: an object (a landmark with a roof family: a building, a shelter, a piece of furniture) the
#   convex hull of its pieces and of its walkway ends (its front nodes); an area (no roof family: a lawn, a car park)
#   its pieces in groups, pieces less than ``ZONE_GROUP_GAP_M`` apart (between their outlines, single linkage) one
#   group joined by their convex hull (a car park of two rows and the ground between them), each group a member of
#   its own (arriving at any counts), the group nearest each walkway end beyond it joined to it by a straight step
#   ``ZONE_STEP_HALF_M`` wide on each side (clean round W2 Q3: decided by the lead of the repair);
# - "convex_hull": one member, the convex hull of the pieces and the walkway ends, objects and areas alike.
# The member before the rule (its pieces and frozen reference) stays in the row as ``goal.before``: the second score.
GOAL_ZONE_RULES = ("footprint", "one_area", "convex_hull")
GOAL_ZONE_MEMBER = "zone"            # the member's id: <landmark id>#zone, of several groups <landmark id>#zone<k>
ZONE_GROUP_GAP_M = 15.0              # an area's pieces closer than this (outline to outline) are one group
ZONE_CLOSE_M = 7.5                   # a group of an area's pieces: their closing by this, out and back in (the
ZONE_CLOSE_SEGS = 8                  # coordinator, 18 Dec: no corners added), its round joins' segments a quarter
ZONE_GROUP_RULE = "a walkway end belongs to the one group nearest it: its member's front_nodes"
ZONE_STEP_HALF_M = 0.25              # the step that joins an area to a walkway end beyond it: half its width
ZONE_ROUND = 3                       # its footprint's coordinates rounded to the millimetre (as the row's other points)
NOT_SOUND = "not_sound"             # a row's mark, {why, decision}: its trip is kept as drawn and never run as it is
NOT_SOUND_KEYS = ("decision", "slot", "why")    # an entry of a manifest's list of such trips (``areas.NOT_SOUND_KEY``)
SLOT_FIXES_SCHEMA = "mapnav.slot_fixes/1"      # an area's slot fixes (owner decision O97): ``slot_fix_problems``
SLOT_FIX_KEYS = ("decision", "goal", "slot", "start")     # a fix: its slot, goal id, start node and DECISIONS id
SLOT_FIX_SHIFT = "start_shift"   # a fix's one optional key, the owner's start shift (O101): ``shift_problems``
SHIFT_KEYS = ("dx_m", "dy_m")    # its offset in the world frame, metres in x and y from the start node's point
SHIFT_RULE = ("O101: the owner's start shift: the start moved from its start node's point (to the millimetre, the "
              "start the runner would reset at) by the pinned offset; its walk from there is the straight step back "
              "to its start node, then that node's walk on G*, along which its frozen length and its bits are measured")
REF_DEFINITION = ("the ideal walk into the headline zone: the shortest way from the start to a point within the headline "
                  "zone of the goal's footprint that walks on G* and leaves it only by a straight step from one of the "
                  "goal's target nodes (its front node, or a node of the hub's branch set) to the footprint; measured "
                  "along the polyline (that walk, the step, then on to the footprint's nearest point) to its first "
                  "point in the zone")
SHIFT_REF_DEFINITION = "O101: from the shifted start, its straight step back to its start node, then " + REF_DEFINITION


class DrawRefused(ValueError):
    """The area's truth cannot give its episodes (a refusal in one line)."""


@dataclass
class AreaData:
    """What the draw reads of one prepared area."""
    area: str                    # the repository's id (mlA)
    split: str                   # dev | test
    scale: str                   # outdoor | indoor: its success zones' setting (the scorer config)
    dataset_area: str            # the dataset's id (area_A): the draws' key
    dataset: dict                # {name, version}
    spec: dict                   # area.json
    gstar: dict
    rstar: dict
    warps: Dict[str, object] = field(default_factory=dict)       # level -> an eval-side Warp (``truth.load_warp``)
    labels: Dict[str, dict] = field(default_factory=dict)        # level -> the level's labels document
    valid: Dict[str, bool] = field(default_factory=dict)         # level -> the dataset's validity flag
    requests: Optional[dict] = None                              # the approved request sentences (``area_requests``)
    # An area family other than MapLadder (``area_families``; a BIM area, P26) gives what MapLadder's spec holds:
    levels: Tuple[str, ...] = LEVELS                             # its map levels (one row per episode and level)
    goals: Optional[List[dict]] = None                           # its goals, in ``Walks._goals``'s form (its places)
    box: Optional[Tuple[float, float, float, float]] = None      # its frame (x0, x1, y0, y1), else the spec's square
    reference: Optional[Callable] = None                         # (walks, start node, goal, radius) -> its own L*
    # (goal, x, y, z) -> the start's distance from the goal as the scorer measures it (``score.goal_distance``: a room
    # goal walked, fw-27 (4)); None: from the goal's footprint (O25)
    distance: Optional[Callable] = None
    floor: Optional[object] = None       # an indoor area's free floor (``free_floor.FreeFloor``, O91), when it pins one
    # The family's own rule on where no start may lie: (its words, (x, y) -> why no start may lie there, truthy (a
    # reason string, or True), or falsy where one may); None: any G* node may be a start (a BIM floor's places file
    # declares its rule: ``bim_episodes.start_rule_of``)
    no_start: Optional[Tuple[str, Callable[[float, float], object]]] = None
    # The owner's fixes of single slots (owner decision O97): the area's pinned slot fixes (``SLOT_FIXES_SCHEMA``), each
    # a slot's goal and start node in place of the policy's pick (``fix_slots``), and where the owner moved its start,
    # its start shift (O101, ``SLOT_FIX_SHIFT``); None: the policy alone
    slot_fixes: Optional[dict] = None
    # Trips a record of the area gives beyond the policy's slots (``GIVEN_SCHEMA``, ``given_rows``): each its slot, start node,
    # goal, map levels beyond the area's own and fields its rows take; None: the policy's slots alone
    given: Optional[dict] = None
    # A level beyond the area's own that marks another level's drawing (a MapLadder silent level, M0^-:
    # ``mapladder_silent``) -> that level: a goal's name there is its name on that level (the same words, the same
    # picture frame); empty: none
    drawing_of: Dict[str, str] = field(default_factory=dict)
    # How a landmark goal's pieces become its zone (``GOAL_ZONE_RULES``): "footprint" (each piece a member) unless the
    # area's manifest pins another rule (``areas.GOAL_ZONE_KEY``)
    goal_zone: str = "footprint"
    # The walls rule indoors (clean round W2, ``mapnav_eval.score.walls``): the area's wall grid
    # (``walls_grid.WallGrid``) when its manifest pins one: an object's zone keeps its walkway end only where no wall
    # stands on the straight line from it to its pieces' nearest point (rule 6, ``walls_grid.wall_between``), each row
    # stores its goal's walls (``goal.walls``) and its frozen length ends where no wall stands between the walk and the
    # goal (on its free floor)
    walls: Optional[object] = None
    # An open area's ground classes (clean round W2): (the classes raster, its ``compliance.RasterFrame``, its pixels'
    # sha256), outdoors where the area's band raster exists: class 0 (inside a building, not walkable) is taken out of
    # the ground a goal zone's closing adds (``zone_shape``)
    ground: Optional[tuple] = None
    # level -> its drawn graph (truth/<L>/drawn_graph.json): each trip's drawn route (``walk_budgets``); empty: none
    drawn: Dict[str, dict] = field(default_factory=dict)
    # The trips the area's manifest marks not sound for use (``areas.NOT_SOUND_KEY``, clean round W2): slot -> {why,
    # decision}; each such trip's rows carry it (``NOT_SOUND``) and no run takes them (``episode.sound``); empty: none
    not_sound: Dict[int, dict] = field(default_factory=dict)


# ----- draws ------------------------------------------------------------------------------------------------------
def area_key(dataset_area: str) -> int:
    return int(hashlib.sha256(dataset_area.encode()).hexdigest()[:8], 16)


def draw_unit(dataset_area: str, *stream: int) -> float:
    """A number in [0, 1) of the stream SeedSequence([SEED, area key, *stream]): two 32-bit words of its
    generate_state, whose output NumPy keeps stable across versions (a Generator's methods are not kept stable)."""
    import numpy as np
    w = np.random.SeedSequence([SEED, area_key(dataset_area), *stream]).generate_state(2, dtype=np.uint32)
    return ((int(w[0]) << 32) | int(w[1])) / 2.0 ** 64


def draw_index(dataset_area: str, stream: Sequence[int], n: int) -> int:
    return min(int(draw_unit(dataset_area, *stream) * n), n - 1)


def episode_seed(dataset_area: str, slot: int) -> int:
    """The episode's seed (``public.seed``: the simulator's reset; the same at every level)."""
    import numpy as np
    return int(np.random.SeedSequence([SEED, area_key(dataset_area), 4, slot]).generate_state(1)[0])


def start_hash(x: float, y: float, yaw_deg: float, z: Optional[float] = None) -> str:
    """The start's identity, the rule of area C's rows: sha256 of the canonical JSON {x, y, yaw_deg, z} rounded to 3
    decimals, keys sorted, no spaces."""
    key = {"x": round(float(x), 3), "y": round(float(y), 3), "yaw_deg": round(float(yaw_deg), 3),
           "z": None if z is None else round(float(z), 3)}
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def start_more_than_m(scale: str) -> float:
    """The start rule's distance (owner decision O26): the setting's outer zone plus the runner's settling tolerance."""
    from mapnav_eval.score import ZONE_SCALES
    from .episode import SETTLED_START_MAX_M
    return ZONE_SCALES[scale]["outer_m"] + SETTLED_START_MAX_M


def headline_m(scale: str) -> float:
    from mapnav_eval.score import ZONE_SCALES
    return ZONE_SCALES[scale]["headline_m"]


def hub_zone(members: Sequence[dict]):
    """A hub goal's footprint as the scorer scores it (owner decision O89): one area, the convex hull of its branch
    nodes' 0.5 m discs, taken from the scorer's own ``goal_members`` on the members its rows hold, so the start rule's
    distance, the frozen length and the area check measure the same area as the scorer."""
    from mapnav_eval.score import goal_members
    return goal_members({"goal": {"goal_kind": "hub", "members": list(members)}})[0]["geom"]


def zone_shape(rule: str, polys: Sequence, fronts: Sequence[Tuple[float, float]], roofed: bool, walls=None,
               ground=None):
    """A landmark goal's zone (``GOAL_ZONE_RULES``) from its pieces ``polys`` and its walkway ends ``fronts`` (its
    front nodes' points): a list of (polygon, ring, the indices of ``fronts`` it holds), one per group, its coordinates
    rounded to the millimetre; the groups in the order of their first piece. Each walkway end belongs to one group, the
    nearest (``ZONE_GROUP_RULE``).

    An object (a landmark with a roof family, and any goal under "convex_hull") is one group: the convex hull of its
    pieces and its walkway ends; given ``walls`` (the area's ``walls_grid.WallGrid``, indoors), of the walkway ends
    with no wall between them and the pieces only (rule 6, ``walls_grid.wall_between``): with a wall between, the
    pieces alone (their hull). An area (lawn, car park; "one_area" without a roof family): its pieces less than
    ``ZONE_GROUP_GAP_M`` apart are one group, a group of several pieces their morphological closing by
    ``ZONE_CLOSE_M`` (out by it, back in by it: the ground between pieces that face each other, no corners added),
    less the ground ``ground`` codes class 0 (inside a building, not walkable: ``ground_cut``) that the closing added,
    where that does not cut the group in pieces; and a ``ZONE_STEP_HALF_M`` wide step from the nearest group to its
    walkway end beyond it."""
    from shapely.geometry import MultiPoint, Point, Polygon
    from shapely.ops import nearest_points, unary_union
    polys = list(polys)
    fronts = [tuple(p) for p in fronts]
    if rule == "convex_hull" or (rule == "one_area" and roofed):
        from .walls_grid import wall_between
        pieces = unary_union(polys)
        clear = [p for p in fronts if not wall_between(walls, p, pieces)]
        shapes = [unary_union([pieces, MultiPoint(clear)]).convex_hull if clear else pieces.convex_hull]
        steps = False
    elif rule == "one_area":
        group = list(range(len(polys)))               # single linkage: pieces closer than the gap, one group
        def root(k):
            while group[k] != k:
                k = group[k]
            return k
        for a in range(len(polys)):
            for b in range(a + 1, len(polys)):
                if polys[a].distance(polys[b]) < ZONE_GROUP_GAP_M:
                    group[root(b)] = root(a)
        ks = sorted({root(k) for k in range(len(polys))}, key=lambda r: min(k for k in range(len(polys)) if root(k) == r))
        shapes = []
        for r in ks:
            mine = [polys[k] for k in range(len(polys)) if root(k) == r]
            shapes += closing(mine, ground) if len(mine) > 1 else [unary_union(mine)]
        steps = True
    else:
        raise ValueError(f"no goal zone rule {rule!r} (one of {list(GOAL_ZONE_RULES)})")
    held = [[] for _ in shapes]
    for i, p in enumerate(fronts):
        pt = Point(*p)
        n = min(range(len(shapes)), key=lambda k: (shapes[k].distance(pt), k))   # the group nearest the end
        held[n].append(i)
        if steps and shapes[n].distance(pt) > 0:
            q = nearest_points(shapes[n], pt)[0]
            step = MultiPoint([(q.x, q.y), p]).convex_hull.buffer(ZONE_STEP_HALF_M, quad_segs=2)
            shapes[n] = unary_union([shapes[n], step])
    out = []
    for shape, mine in zip(shapes, held):
        if shape.geom_type != "Polygon":      # a piece of several parts: its hull joins them
            shape = shape.convex_hull
        ring = rounded_ring(shape)
        out.append((Polygon(ring), ring, mine))
    return out


def rounded_ring(shape) -> list:
    """A zone polygon's outline with its coordinates rounded to the millimetre (``ZONE_ROUND``); where the rounding
    makes it touch itself, the rounded outline mended (``buffer(0)``) where that is one polygon whose area is the
    shape's to a millimetre times its outline's length (no part of it dropped), rounded again and valid (a concavity
    the class 0 cut made stays cut), else the hull of the rounded points (exact)."""
    from shapely.geometry import MultiPoint, Polygon

    def rnd(poly):
        return [[round(float(x), ZONE_ROUND), round(float(y), ZONE_ROUND)] for x, y in poly.exterior.coords]
    ring = rnd(shape)
    if Polygon(ring).is_valid:
        return ring
    mended = Polygon(ring).buffer(0)
    if mended.geom_type == "Polygon" and not mended.is_empty \
            and abs(mended.area - shape.area) <= 1e-3 * shape.length:
        again = rnd(mended)
        if Polygon(again).is_valid:
            return again
    return [[float(x), float(y)] for x, y in MultiPoint([tuple(p) for p in ring]).convex_hull.exterior.coords]


def closing(pieces: Sequence, ground=None) -> list:
    """An area's group of pieces as one area (``zone_shape``): their morphological closing by ``ZONE_CLOSE_M`` (round
    joins; the pieces themselves always in it), each of its parts (pieces facing each other are joined, pieces end to
    end farther apart than the closing reaches stay parts of their own) in the order of the first piece it holds; given
    ``ground`` (``AreaData.ground``), a part less the class 0 ground the closing added where that leaves one part
    holding every piece of it (the parts that hold no piece, slivers, dropped); a hole the cut leaves is filled (a zone
    is one ring: its outline)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    pieces = list(pieces)
    joined = unary_union(pieces)
    shape = joined.buffer(ZONE_CLOSE_M, quad_segs=ZONE_CLOSE_SEGS).buffer(-ZONE_CLOSE_M, quad_segs=ZONE_CLOSE_SEGS)
    shape = unary_union([shape, joined])
    out = []
    for part in [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon"]:
        held = [k for k, p in enumerate(pieces) if part.buffer(1e-6).covers(p)]
        if not held:
            continue
        mine = unary_union([pieces[k] for k in held])
        if ground is not None:
            cut = part.difference(ground_cut(ground, part).difference(mine))
            kept = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "Polygon" and g.intersects(mine)]
            if len(kept) == 1 and all(kept[0].buffer(1e-6).covers(pieces[k]) for k in held):
                part = kept[0]
        out.append((min(held), Polygon(part.exterior)))
    return [p for _, p in sorted(out, key=lambda t: t[0])]


def ground_cut(ground, within):
    """The class 0 ground (inside a building, not walkable) of ``ground`` (``AreaData.ground``: the classes raster,
    its frame, its sha256) within ``within``'s bounds: the union of its pixels' squares in the world (each row's runs
    one rectangle), empty when none."""
    import numpy as np
    import shapely
    cls, frame, _ = ground
    x0, y0, x1, y1 = within.bounds
    rc = frame.world_to_rc(np.array([[x0, y0], [x1, y1], [x0, y1], [x1, y0]], float))
    r0, r1 = max(0, int(np.floor(rc[:, 0].min())) - 1), min(cls.shape[0], int(np.ceil(rc[:, 0].max())) + 2)
    c0, c1 = max(0, int(np.floor(rc[:, 1].min())) - 1), min(cls.shape[1], int(np.ceil(rc[:, 1].max())) + 2)
    boxes = []
    for r in range(r0, r1):
        row = np.concatenate([[False], cls[r, c0:c1] == 0, [False]]).astype(np.int8)
        starts, ends = np.nonzero(np.diff(row) == 1)[0], np.nonzero(np.diff(row) == -1)[0]
        for a, b in zip(starts.tolist(), ends.tolist()):
            corners = frame.px_to_world(np.array([[c0 + a, r], [c0 + b, r + 1]], float))
            boxes.append(shapely.box(*corners.min(0), *corners.max(0)))
    return shapely.union_all(boxes) if boxes else shapely.Polygon()


# ----- the reference route ----------------------------------------------------------------------------------------
def first_in_zone(pts: Sequence[Sequence[float]], goal_geom, radius: float, ok=None) -> Optional[float]:
    """The length along a polyline to its first point within ``radius`` of ``goal_geom`` (the union of the goal's
    footprints) and, given ``ok`` (a test of a point: the walls rule's, no wall between it and the goal), where ``ok``
    holds, None when it never comes there: the polyline sampled every ``REF_STEP_M``, the first point then found by
    bisection between the last sample outside and the first inside."""
    from shapely.geometry import Point

    def inside(p):
        return goal_geom.distance(Point(p)) <= radius and (ok is None or ok(p))
    if inside(pts[0]):
        return 0.0
    s = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = math.dist(a, b)
        n = max(1, int(math.ceil(seg / REF_STEP_M)))
        prev = 0.0
        for k in range(1, n + 1):
            t = k / n
            if inside((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)):
                lo, hi = prev, t
                for _ in range(REF_BISECT):
                    mid = (lo + hi) / 2
                    if inside((a[0] + (b[0] - a[0]) * mid, a[1] + (b[1] - a[1]) * mid)):
                        hi = mid
                    else:
                        lo = mid
                return s + seg * hi
            prev = t
        s += seg
    return None


def cut_at(pts: Sequence[Sequence[float]], s_cut: float) -> List[Tuple[float, float]]:
    """A polyline up to the point at length ``s_cut`` along it."""
    out = [tuple(pts[0])]
    s = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = math.dist(a, b)
        if s + seg >= s_cut:
            t = 0.0 if seg == 0 else (s_cut - s) / seg
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            return out
        out.append(tuple(b))
        s += seg
    return out


def ideal_walk(walks: "Walks", start: str, goal: dict, radius: float) -> dict:
    """The ideal walk into the headline zone (pending review, D5): the shortest way from the start into the zone
    (within ``radius`` of the goal's footprint) that walks on G* and leaves it only by a straight step from one of the
    goal's target nodes (its front node, or a node of the hub's branch set) to the footprint. Its candidates: every G*
    edge's first point in the zone, from either end, after the shortest walk to that end; and every target node after
    the shortest walk to it, with the step from it. Returns its route ({"nodes", "polyline": the walk, then the
    straight step to the footprint's nearest point, "via": "walk" | "step from a target node", "step_m"}); its length
    is measured along that polyline (``first_in_zone``)."""
    import networkx as nx
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points, unary_union
    geom = unary_union(goal["geoms"])
    dist, paths = nx.single_source_dijkstra(walks.G, start, weight="w")
    best = None
    for i, e in enumerate(walks.data.gstar["edges"]):
        pl = [tuple(p) for p in (e.get("polyline") or [walks.pos[e["u"]], walks.pos[e["v"]]])]
        if LineString(pl).distance(geom) > radius:          # no point of this edge lies in the zone
            continue
        if math.dist(pl[0], walks.pos[e["u"]]) > math.dist(pl[-1], walks.pos[e["u"]]):
            pl = pl[::-1]
        for j, (src, pts) in enumerate(((e["u"], pl), (e["v"], pl[::-1]))):
            if src not in dist:
                continue
            s = first_in_zone(pts, geom, radius)
            if s is not None:
                key = (dist[src] + s, 0, i, j)
                if best is None or key < best[0]:
                    best = (key, paths[src], cut_at(pts, s))
    for i, t in enumerate(goal["targets"]):
        if t in dist:
            d = float(geom.distance(Point(walks.pos[t])))
            key = (dist[t] + max(0.0, d - radius), 1, i, 0)
            if best is None or key < best[0]:
                best = (key, paths[t], [walks.pos[t]])
    if best is None:
        raise DrawRefused(f"{walks.data.area}: no walk from {start} reaches the goal {goal['id']}")
    (_, via, _, _), nodes, tail = best
    pts = walks.route_polyline(nodes) + [tuple(p) for p in tail[1:]]
    end = Point(pts[-1])
    q = nearest_points(geom, end)[0]
    step = max(0.0, float(geom.distance(end)) - radius) if via == 1 else 0.0
    if math.dist(pts[-1], (q.x, q.y)) > 1e-9:
        pts = pts + [(float(q.x), float(q.y))]          # on into the zone, to the footprint's nearest point
    length = first_in_zone(pts, geom, radius)
    if length is None:
        raise DrawRefused(f"{walks.data.area}: the ideal walk from {start} never enters the goal's zone")
    return {"nodes": list(nodes), "polyline": pts, "length_m": length, "step_m": step,
            "via": "step from a target node" if via == 1 else "walk"}


# ----- an area's walks ------------------------------------------------------------------------------------------------
def walk_edges(gstar: dict) -> Dict[frozenset, dict]:
    """{frozenset((u, v)): the G* edge a walk takes between u and v}: the shortest of the edges that join them, the
    first in the file of equal ones (G* may join two nodes by a straight walkway and a longer bent one)."""
    out: Dict[frozenset, dict] = {}
    for e in gstar["edges"]:
        k = frozenset((e["u"], e["v"]))
        if k not in out or e["length_m"] < out[k]["length_m"]:
            out[k] = e
    return out


class Walks:
    """An area's G*, goals and candidate (start, goal) pairs under the policy."""

    def __init__(self, data: AreaData):
        import networkx as nx
        from shapely.geometry import Point, Polygon
        from shapely.ops import unary_union
        from .route_bits import bits_rule
        self.data, self.scale = data, data.scale
        spec, gstar = data.spec, data.gstar
        self.u = float(spec["scale"]["unit_m"])
        f = spec["frame"]
        self.frame = (float(f["x0"]), float(f["y0"]), float(f["extent_m"]))
        x0, y0, side = self.frame
        self.box = tuple(float(v) for v in data.box) if data.box is not None else (x0, x0 + side, y0, y0 + side)
        self.pos = {n["id"]: (n["x"], n["y"]) for n in gstar["nodes"]}
        self.kind = {n["id"]: n.get("kind") for n in gstar["nodes"]}
        self.order = {n["id"]: i for i, n in enumerate(gstar["nodes"])}
        twice = [k for k, n in collections.Counter([*(f"node {n['id']}" for n in gstar["nodes"]),
                                                    *(f"edge {e['id']}" for e in gstar["edges"])]).items() if n > 1]
        if twice:
            raise DrawRefused(f"{data.area}: G* names {twice[:5]} more than once")
        loops = [e["id"] for e in gstar["edges"] if e["u"] == e["v"]]
        if loops:
            raise DrawRefused(f"{data.area}: G* edges {loops[:5]} are self-loops (a walk never takes one, and the room "
                              "graph would count one as two ways)")
        unrun = [e["id"] for e in gstar["edges"] if len(e.get("polyline") or []) < 2
                 or math.dist(e["polyline"][0], self.pos[e["u"]]) > EDGE_END_TOL_M
                 or math.dist(e["polyline"][-1], self.pos[e["v"]]) > EDGE_END_TOL_M]
        if unrun:
            raise DrawRefused(f"{data.area}: G* edges {unrun[:5]} have no polyline from their u to their v (the "
                              "runner's G* route reads every edge so: truth.gstar_route_polyline)")
        self.edge = walk_edges(gstar)       # two nodes joined by several edges: the walk takes the shortest
        self.G = nx.Graph()
        self.G.add_nodes_from(self.pos)
        for e in self.edge.values():
            self.G.add_edge(e["u"], e["v"], w=e["length_m"])
        self.bits = bits_rule(self.scale, spec, gstar, data.rstar)
        self._Point, self._Polygon, self._union = Point, Polygon, unary_union
        self.goals = self._goals()
        self.near_of = self._near_landmarks()

    # ---- goals
    def _goals(self) -> List[dict]:
        Point, Polygon, unary_union = self._Point, self._Polygon, self._union
        if self.data.goals is not None:                  # an area family's own goals (a BIM area's places)
            self.hub_excluded = None
            return [g for g in self.data.goals if all(t in self.G for t in g["targets"]) and g["targets"]]
        hub = self.data.spec["hub"]
        goals = []
        labels = hub.get("labels") or {}
        named = all(labels.get(L) for L in LEVELS)
        rep = hub.get("branch_representative")
        if rep in self.G and (HUB_GOAL == "always" or named):
            members = sorted(n for n in (hub.get("branch_set_L4") or [rep]) if n in self.G)
            docs = [{"id": n, "position": list(self.pos[n]), "front_nodes": [n],
                     "front_nodes_world": {n: list(self.pos[n])}} for n in members]
            goals.append({"key": "hub", "kind": "hub", "id": "hub", "labels": {L: labels.get(L) for L in LEVELS},
                          "hub_kind": hub.get("kind"), "targets": members, "fronts": [],
                          "geoms": [hub_zone(docs)],
                          "member_geoms": [Point(self.pos[n]).buffer(POSITION_DISC_M) for n in members],
                          "members": docs,
                          "source": "area.json hub: its L4 branch set, each node a 0.5 m disc"})
        self.hub_excluded = None if goals else {
            "reason": "the hub has no name on " + ", ".join(L for L in LEVELS if not labels.get(L)),
            "kind": hub.get("kind")}
        for lm in self.data.spec.get("landmarks") or []:
            if not lm.get("top_k") or lm.get("front_node") not in self.G:
                continue
            undrawn = [L for L in LEVELS if L not in (lm.get("levels") or [])]
            if undrawn:
                raise DrawRefused(f"{self.data.area}: top-K landmark {lm['id']} is not drawn at {undrawn}; \"near a "
                                  "drawn landmark\" would depend on the level")
            f = lm["front_node"]
            if any(g["targets"] == [f] for g in goals) or (goals and goals[0]["kind"] == "hub" and f in goals[0]["targets"]
                                                            and f == hub.get("branch_representative")):
                continue              # the study's rule: a front that is the hub's representative is the hub's goal
            rings = [r for r in (lm.get("footprint_world") or []) if len(r) >= 3]
            polys = [Polygon(r) if Polygon(r).is_valid else Polygon(r).buffer(0) for r in rings]
            members = [{"id": f"{lm['id']}#{i}", "footprint": [r], "front_nodes": [f],
                        "front_nodes_world": {f: list(self.pos[f])}} for i, r in enumerate(rings)]
            goal = {"key": f, "kind": "landmark", "id": lm["id"], "landmark_kind": lm.get("kind"),
                    "labels": {L: (lm.get("labels") or {}).get(L) for L in LEVELS}, "rank": lm.get("rank"),
                    "targets": [f], "fronts": [f],
                    "geoms": [unary_union(polys)] if polys else [Point(self.pos[f]).buffer(POSITION_DISC_M)],
                    "member_geoms": polys, "members": members,
                    "source": "area.json landmarks: a top-K landmark, its footprints and front node"}
            if self.data.goal_zone != "footprint" and polys:     # one area (GOAL_ZONE_RULES); its pieces kept
                zones = zone_shape(self.data.goal_zone, polys, [self.pos[f]], lm.get("roof_family") is not None,
                                   walls=self.data.walls, ground=self.data.ground)
                goal["before"] = {"rule": "footprint", "members": members, "geoms": goal["geoms"],
                                  "member_geoms": polys}
                tag = [GOAL_ZONE_MEMBER] if len(zones) == 1 else [f"{GOAL_ZONE_MEMBER}{k}" for k in range(len(zones))]
                goal.update(geoms=[unary_union([z for z, _, _ in zones])], member_geoms=[z for z, _, _ in zones],
                            members=[{"id": f"{lm['id']}#{t}", "footprint": [ring], "front_nodes": [f] if held else [],
                                      "front_nodes_world": {f: list(self.pos[f])} if held else {}}
                                     for t, (_, ring, held) in zip(tag, zones)],
                            source=f"area.json landmarks: a top-K landmark, its footprints and front node, made one "
                                   f"area by the goal zone rule {self.data.goal_zone!r}")
            goals.append(goal)
        return goals

    def _near_landmarks(self) -> Dict[str, set]:
        """node -> the top-K fronts within a 10 u walk (every goal landmark is top-K and drawn at every level)."""
        import networkx as nx
        near = collections.defaultdict(set)
        for lm in self.data.spec.get("landmarks") or []:
            if lm.get("top_k") and lm.get("front_node") in self.G:
                for n in nx.single_source_dijkstra_path_length(self.G, lm["front_node"],
                                                               cutoff=NEAR_LANDMARK_WALK_U * self.u, weight="w"):
                    near[n].add(lm["front_node"])
        return near

    # ---- geometry
    def inside(self, p) -> bool:
        x0, x1, y0, y1 = self.box
        m = EDGE_MARGIN_M[self.scale]
        return x0 + m <= p[0] <= x1 - m and y0 + m <= p[1] <= y1 - m

    def route_polyline(self, path: Sequence[str]) -> List[Tuple[float, float]]:
        pts = [self.pos[path[0]]]
        for i in range(len(path) - 1):
            e = self.edge[frozenset((path[i], path[i + 1]))]
            pl = [tuple(p) for p in (e.get("polyline") or [self.pos[e["u"]], self.pos[e["v"]]])]
            if math.dist(pl[0], self.pos[path[i]]) > math.dist(pl[-1], self.pos[path[i]]):
                pl = pl[::-1]
            pts += pl[1:]
        return pts

    def edge_ids(self, path: Sequence[str]) -> List[str]:
        return [self.edge[frozenset((path[i], path[i + 1]))]["id"] for i in range(len(path) - 1)]

    def start_distance(self, g: dict, x: float, y: float, z: Optional[float] = None) -> float:
        """The start rule's distance of (x, y[, z]) from goal ``g``: the family's (``AreaData.distance``), else the
        nearest of its footprints (``d_goal``)."""
        if self.data.distance is not None:
            return float(self.data.distance(g, x, y, z))
        return min(geo.distance(self._Point(x, y)) for geo in g["geoms"])

    def clearance(self, pts) -> float:
        """The smallest distance from a point of the route polyline to the frame's edge (m)."""
        x0, x1, y0, y1 = self.box
        return min(min(x - x0, x1 - x, y - y0, y1 - y) for x, y in pts)

    # ---- candidates
    def candidates(self) -> List[dict]:
        """Every (start node, goal) pair that passes the policy, with its classes and numbers."""
        import networkx as nx
        Point = self._Point
        more_than = start_more_than_m(self.scale)
        lo, hi = LENGTH_CUTS_M[self.scale]
        self.screen = collections.Counter()
        out = []
        for st in sorted(self.pos, key=self.order.get):
            dist, paths = nx.single_source_dijkstra(self.G, st, weight="w")
            no_start = self.data.no_start is not None and bool(self.data.no_start[1](*self.pos[st]))
            for g in self.goals:
                if st in g["targets"]:
                    continue
                if no_start:
                    self.screen[(NO_START_SCREEN, g["key"])] += 1
                    continue
                best = None
                for t in g["targets"]:                      # sorted targets, the first strict minimum
                    if t in dist and (best is None or dist[t] < best[0]):
                        best = (dist[t], paths[t], t)
                if best is None:
                    self.screen[("unreachable", g["key"])] += 1
                    continue
                length, path, t = best
                if not all(self.inside(self.pos[n]) for n in path):
                    self.screen[("route node within the margin", g["key"])] += 1
                    continue
                pts = self.route_polyline(path)
                if not all(self.inside(p) for p in pts):
                    self.screen[("route polyline within the margin (nodes inside)", g["key"])] += 1
                    continue
                # the policy draws on the goal's pieces (``goal.before``) under every goal zone rule, so that the rule
                # changes no pick by itself: a pick whose start lies within the start rule's distance of the new zone
                # is refused in its rows (``_slot_rows``) and moved by a slot fix or its given trip (O97's way)
                d = self.start_distance({**g, **g["before"]} if "before" in g else g, *self.pos[st],
                                        (self.data.gstar.get("node_levels") or {}).get(st))
                if not math.isfinite(d):                    # a room goal's: no walk from the start to its floor
                    self.screen[("no walk to the goal's room", g["key"])] += 1
                    continue
                if d <= more_than:
                    self.screen[("start within the start rule's distance", g["key"])] += 1
                    continue
                lc = LENGTH_CLASSES[0 if length < lo else (1 if length <= hi else 2)]
                near = sorted(self.near_of.get(st, set()) - set(g["fronts"]), key=self.order.get)
                out.append({"start": st, "goal": g["key"], "L": length, "path": path, "target": t, "d": d,
                            "length_class": lc, "start_class": "landmark" if near else "general",
                            "near_fronts": near, "polyline": pts, "xy": self.pos[st], "rank": self.order[st]})
                self.screen[("kept", g["key"])] += 1
        return out


# ----- selection --------------------------------------------------------------------------------------------------
def distinct_starts_possible(start_sets: Sequence[set]) -> bool:
    """Whether every slot can get a start node of its own: a matching of the slots into their candidate start nodes
    that covers every slot (Hopcroft-Karp on the bipartite graph)."""
    import networkx as nx
    B = nx.Graph()
    slots = [("slot", i) for i in range(len(start_sets))]
    B.add_nodes_from(slots)
    for i, s in enumerate(start_sets):
        B.add_edges_from((("slot", i), ("start", n)) for n in s)
    m = nx.bipartite.maximum_matching(B, top_nodes=slots)
    return all(s in m for s in slots)


def choose_goals(data: AreaData, by_cell, by_cell_goal):
    """One goal per slot: among the assignments that leave every slot a start node of its own, the most distinct
    goals, then the most even use; an empty cell takes its length class's other start class. Returns ([(requested
    cell, used cell, goal key)], how)."""
    slots = []
    for lc, sc in CELLS:
        used = (lc, sc) if by_cell.get((lc, sc)) else (lc, "general" if sc == "landmark" else "landmark")
        if not by_cell.get(used):
            raise DrawRefused(f"{data.area}: cell {lc}/{sc} and its fallback {used[0]}/{used[1]} are both empty")
        slots.append(((lc, sc), used))
    allowed = [sorted(by_cell[used], key=str) for _, used in slots]
    best, tuples, infeasible = None, [], 0
    for combo in itertools.product(*allowed):
        counts = collections.Counter(combo)
        score = (len(counts), -sum(v * v for v in counts.values()))   # most distinct goals, then the most even use
        if best is not None and score < best:
            continue
        if not distinct_starts_possible([{c["start"] for c in by_cell_goal[(used, g)]}
                                         for (_, used), g in zip(slots, combo)]):
            infeasible += 1
            continue
        if best is None or score > best:
            best, tuples = score, [combo]
        elif score == best:
            tuples.append(combo)
    if not tuples:
        raise DrawRefused(f"{data.area}: no goal assignment leaves every episode a start of its own")
    pick = tuples[draw_index(data.dataset_area, (1,), len(tuples))]
    return [(req, used, g) for (req, used), g in zip(slots, pick)], {
        "distinct_goals": best[0], "goal_uses": dict(sorted(collections.Counter(pick).items())),
        "rule": "among the assignments that leave every episode a start node of its own: the most distinct goals, then "
                "the most even use (least sum of squared uses); a random one of the best",
        "optimal_assignments": len(tuples), "assignments_without_distinct_starts_skipped": infeasible,
        "stream": "SeedSequence([SEED, area key, 1])"}


def choose_starts(data: AreaData, slots, by_cell_goal, u: float):
    """A start per slot: the most constrained slot first; never a start node used before in the area, nor one that
    would leave a later slot without a start of its own; at random among those at least SPREAD_MIN_U x u from the
    starts already drawn, else the farthest."""
    order = sorted(range(len(slots)), key=lambda i: (len(by_cell_goal[(slots[i][1], slots[i][2])]), i))
    chosen, picks = {}, {}
    for k, i in enumerate(order):
        _, used, g = slots[i]
        cands = by_cell_goal[(used, g)]
        taken = {p["start"] for p in picks.values()}
        later = [{c["start"] for c in by_cell_goal[(slots[j][1], slots[j][2])]} for j in order[k + 1:]]
        fresh = [c for c in cands if c["start"] not in taken
                 and distinct_starts_possible([s - taken - {c["start"]} for s in later])]
        if not fresh:
            raise DrawRefused(f"{data.area}: slot {i + 1} has no start of its own left")
        far = [c for c in fresh if all(math.dist(c["xy"], p["xy"]) >= SPREAD_MIN_U * u for p in picks.values())]
        if far:
            pick, how = far[draw_index(data.dataset_area, (2, i + 1), len(far))], "random among the spread candidates"
        else:
            pick = max(fresh, key=lambda c: (min(math.dist(c["xy"], p["xy"]) for p in picks.values()), -c["rank"]))
            how = "the farthest from the starts drawn (no candidate at the spread distance)"
        picks[i] = pick
        chosen[i] = {"how": how, "pool": len(cands), "pool_fresh": len(fresh), "pool_spread": len(far),
                     "stream": f"SeedSequence([SEED, area key, 2, {i + 1}])", "order": order.index(i) + 1}
    return picks, chosen


# ----- the owner's slot fixes (O97) -------------------------------------------------------------------------------
def slot_fix_problems(doc, area: str) -> List[str]:
    """What is wrong with an area's slot fixes (empty: nothing): ``{"schema_version": SLOT_FIXES_SCHEMA, "area": <the
    repository's id>, "fixes": [{"slot": <1-6>, "goal": <a goal id, a row's goal.destination_id>, "start": <a G* node
    id>, "decision": <the DECISIONS id that fixed it>}, ...]}``, at least one fix and each slot fixed once; a fix may
    also hold the owner's start shift (O101), ``"start_shift": {"dx_m": <metres>, "dy_m": <metres>}``
    (``shift_problems``)."""
    if not isinstance(doc, dict) or doc.get("schema_version") != SLOT_FIXES_SCHEMA:
        return [f"not a {SLOT_FIXES_SCHEMA} document"]
    if doc.get("area") != area:
        return [f"its area is {doc.get('area')!r}, not {area!r}"]
    fixes = doc.get("fixes")
    if sorted(doc) != ["area", "fixes", "schema_version"] or not isinstance(fixes, list) or not fixes:
        return ["it holds schema_version, area and fixes (a list of at least one fix) and nothing else"]
    out = []
    for k, f in enumerate(fixes):
        if not (isinstance(f, dict) and tuple(sorted(set(f) - {SLOT_FIX_SHIFT})) == SLOT_FIX_KEYS
                and isinstance(f["slot"], int) and not isinstance(f["slot"], bool) and 1 <= f["slot"] <= len(CELLS)
                and all(isinstance(f[key], str) and f[key] for key in ("goal", "start", "decision"))):
            out.append(f"fix {k + 1} is not {{slot: 1-{len(CELLS)}, goal, start, decision}} (and {SLOT_FIX_SHIFT} "
                       "where the owner moved its start)")
        elif SLOT_FIX_SHIFT in f:
            out += [f"fix {k + 1}'s {SLOT_FIX_SHIFT} {p}" for p in shift_problems(f[SLOT_FIX_SHIFT])]
    slots = [f["slot"] for f in fixes if isinstance(f, dict) and isinstance(f.get("slot"), int)]
    out += [f"slot {s} is fixed more than once" for s in sorted({s for s in slots if slots.count(s) > 1})]
    return out


def shift_problems(shift) -> List[str]:
    """What is wrong with a fix's start shift (owner decision O101; empty: nothing): ``{"dx_m": <metres>, "dy_m":
    <metres>}``, the offset of the slot's start from its start node's point in the world frame, each a finite number of
    metres to the millimetre (so the shifted start is that point plus the offset exactly, ``shifted_start``), not both
    zero."""
    if not isinstance(shift, dict) or tuple(sorted(shift)) != SHIFT_KEYS:
        return [f"is not {{{', '.join(SHIFT_KEYS)}}}"]
    values = [shift[k] for k in SHIFT_KEYS]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and round(v, 3) == v
               for v in values):
        return ["holds a value that is not a finite number of metres to the millimetre"]
    if not any(values):
        return ["moves the start by nothing"]
    return []


def shifted_start(drawn: Tuple[float, float], shift: dict) -> Tuple[float, float]:
    """A start moved by the owner's start shift (O101): the drawn start (its start node's point, to the millimetre)
    plus the pinned offset, to the millimetre (the offset is pinned to the millimetre, so nothing is rounded away)."""
    return round(drawn[0] + float(shift["dx_m"]), 3), round(drawn[1] + float(shift["dy_m"]), 3)


def fix_slots(data: AreaData, walks: "Walks", slots, picks, start_how, by_cell_goal):
    """The area's slot fixes (owner decision O97) on the policy's picks: a fixed slot keeps the cell the policy gave
    it and takes the named goal and start node, which must be a goal of the area's pool, a G* node and together one
    of that cell's candidates (the policy's own rules: the start rule, the edge margin, the length and start
    classes); with an approved request file, the goal must have its sentence there. No two episodes start at one node.
    A fix's start shift (O101) is refused where the area's starts and walks are not G*'s (a free floor, O91; an area
    family's own reference walk); the draw applies it (``shifted_start``). Every other slot keeps the policy's pick.
    The refusals name the slot only (a test area's, O24). Returns (slots, picks, start_how, the record's
    ``slot_fixes``: each fix with what the policy drew)."""
    from .area_requests import approved, request_of
    problems = slot_fix_problems(data.slot_fixes, data.area)
    if problems:
        raise DrawRefused(f"{data.area}: its slot fixes: " + "; ".join(problems))
    by_id = {g["id"]: g for g in walks.goals}
    by_key = {g["key"]: g for g in walks.goals}
    slots, picks, start_how, record = list(slots), dict(picks), dict(start_how), []
    for f in sorted(data.slot_fixes["fixes"], key=lambda f: f["slot"]):
        i = f["slot"] - 1
        req, used, drawn = slots[i]
        g = by_id.get(f["goal"])
        if g is None:
            raise DrawRefused(f"{data.area}: slot {f['slot']}'s fixed goal is not a goal of the area's pool")
        if f["start"] not in walks.pos:
            raise DrawRefused(f"{data.area}: slot {f['slot']}'s fixed start is not a G* node")
        cands = by_cell_goal.get((used, g["key"]), [])
        c = next((c for c in cands if c["start"] == f["start"]), None)
        if c is None:
            raise DrawRefused(f"{data.area}: slot {f['slot']}'s fixed start and goal are not a candidate of its cell "
                              f"{used[0]}/{used[1]} (the policy's rules: the start rule, the edge margin, the length "
                              "and start classes)")
        if approved(data.requests) and request_of(data.requests, g["id"])[0] is None:
            raise DrawRefused(f"{data.area}: slot {f['slot']}'s fixed goal has no sentence in the approved request "
                              "file")
        shift = f.get(SLOT_FIX_SHIFT)
        if shift is not None and (data.floor is not None or data.reference is not None):
            raise DrawRefused(f"{data.area}: slot {f['slot']}'s start shift (O101) moves a start whose walk is on G*, "
                              "and this area's starts and walks are its free floor's (O91) or its family's own")
        record.append({"slot": f["slot"], "goal": g["id"], "start": f["start"], "decision": f["decision"],
                       **({SLOT_FIX_SHIFT: dict(shift)} if shift is not None else {}),
                       "policy": {"goal": by_key[drawn]["id"], "start": picks[i]["start"]}})
        slots[i], picks[i] = (req, used, g["key"]), c
        how = f"fixed by the area's slot fixes ({f['decision']})"
        start_how[i] = {"goal": how, "how": how, "pool": len(cands), "decision": f["decision"]}
    starts = collections.Counter(p["start"] for p in picks.values())
    shared = sorted(i + 1 for i, p in picks.items() if starts[p["start"]] > 1)
    if shared:
        raise DrawRefused(f"{data.area}: with its slot fixes, slots {shared} start at one node")
    return slots, picks, start_how, record


# ----- the rows -----------------------------------------------------------------------------------------------------
def k_start_pose(warp, x: float, y: float, yaw_deg: float) -> dict:
    """The setting-K start pose on a level's map: the start's map fractions and its heading on the map (degrees
    clockwise from the map's up), through the level's evaluation-side warp."""
    import numpy as np
    xy = np.array([x, y], float)
    fx, fy = warp.world_to_frac(xy)
    d = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))]) * 0.5
    du, dv = warp.world_to_map(xy + d) - warp.world_to_map(xy)
    return {"fx": round(float(fx), 6), "fy": round(float(fy), 6),
            "heading_map_deg": round(math.degrees(math.atan2(float(du), -float(dv))) % 360.0, 3)}


def episode_id(area: str, level: str, split: str, slot: int) -> str:
    return f"area_{area}-{level}-{split}-{slot:04d}"


def ladder_episode(area: str, split: str, slot: int) -> str:
    return f"area_{area}-{split}-{slot:04d}"


def _r(p, nd=4):
    return [round(float(p[0]), nd), round(float(p[1]), nd)]


def _slot_rows(data: AreaData, walks: "Walks", c: dict, g: dict, slot: int, req, used, goal_stream: str, how: dict,
               fix: Optional[dict], levels: Sequence[str]) -> List[dict]:
    """The rows of one slot, one per level of ``levels`` in that order: the pick ``c`` (a candidate of ``Walks``) for
    the goal ``g``, its requested and used cells, how its goal and start were drawn (``goal_stream``, ``how``: the
    row's ``draw`` block) and the owner's start shift where its slot fix holds one (``fix``, O101)."""
    import networkx as nx
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from .area_requests import request_of
    radius, more_than = headline_m(data.scale), start_more_than_m(data.scale)
    rows = []
    x, y = (round(float(v), 3) for v in walks.pos[c["start"]])          # the start the runner resets at
    drawn = None
    if fix is not None:                       # the owner's start shift (O101): off its node by the pinned offset
        drawn = (x, y)
        x, y = shifted_start(drawn, fix[SLOT_FIX_SHIFT])
        if not walks.inside((x, y)):
            raise DrawRefused(f"{data.area}: episode {slot}'s shifted start lies within the area's "
                              f"{EDGE_MARGIN_M[data.scale]:g} m edge margin")
    z_of = (data.gstar.get("node_levels") or {}).get(c["start"])        # a floor's G* names each node's height
    start_z = None if z_of is None else round(float(z_of), 3)
    yaw = round(draw_unit(data.dataset_area, 3, slot) * 360.0, 3) % 360.0
    d_start = walks.start_distance(g, x, y, start_z)
    if data.floor is not None and "before" in g:      # an indoor area's start is placed on its free floor by the zone
        d_start = walks.start_distance({**g, **g["before"]}, x, y, start_z)     # (O91, ``free_floor.place_start``)
    if not math.isfinite(d_start):
        raise DrawRefused(f"{data.area}: episode {slot}'s start has no walk to its goal {g['id']}'s room")
    if not d_start > more_than:
        raise DrawRefused(f"{data.area}: episode {slot}'s start, to the millimetre, lies {d_start:.4f} m from its "
                          f"goal's footprint, not more than {more_than} m")
    if data.no_start is not None and data.no_start[1](*walks.pos[c["start"]]):
        raise DrawRefused(f"{data.area}: episode {slot}'s start, G* node {c['start']}, lies where the area's start "
                          f"rule allows none ({data.no_start[0]})")
    seed = episode_seed(data.dataset_area, slot)
    bits, places = walks.bits.bits(c["path"]) if drawn is None else walks.bits.bits(c["path"], start=(x, y))
    geom = unary_union(g["geoms"])
    ideal = (data.reference or ideal_walk)(walks, c["start"], g, radius)
    ref_pts, ref_m = ideal["polyline"], ideal["length_m"]
    walk_pts = c["polyline"]
    if drawn is not None:                     # O101: from the shifted start, its straight step to its node first
        ref_pts, walk_pts = [(x, y), *(tuple(p) for p in ref_pts)], [(x, y), *c["polyline"]]
        ref_m = first_in_zone(ref_pts, geom, radius)
        if ref_m is None:
            raise DrawRefused(f"{data.area}: episode {slot}'s walk from its shifted start never enters its goal's "
                              "zone")
    end_d = float(geom.distance(Point(c["polyline"][-1])))
    before = None
    if "before" in g:                     # the second score (GOAL_ZONE_RULES): the goal's pieces, its frozen length to them
        gb = {**g, **g["before"]}
        ideal_b = (data.reference or ideal_walk)(walks, c["start"], gb, radius)
        pts_b, ref_b = ideal_b["polyline"], ideal_b["length_m"]
        if drawn is not None:
            pts_b = [(x, y), *(tuple(p) for p in pts_b)]
            ref_b = first_in_zone(pts_b, unary_union(gb["geoms"]), radius)
        entry_b = _entry_point(pts_b, ref_b)
        k_b = min(range(len(gb["members"])), key=lambda k: (gb["member_geoms"][k].distance(Point(entry_b)), k))
        before = {"rule": "footprint", "members": gb["members"], "ref_length_m": round(ref_b, 3),
                  "ref_footprint_id": gb["members"][k_b]["id"], "ref_front_node": c["target"],
                  "use": "the second score: each piece of the goal a member, as scored before the goal zone rule"}
    entry = _entry_point(ref_pts, ref_m)
    member_geoms = g.get("member_geoms") or g["geoms"]
    k_member = min(range(len(g["members"])), key=lambda k: (member_geoms[k].distance(Point(entry)), k))
    member = g["members"][k_member]
    nearest_front = None
    walks_to = []
    for lm in data.spec.get("landmarks") or []:
        f = lm.get("front_node")
        if lm.get("top_k") and f in walks.G and f not in g["fronts"]:
            try:
                walks_to.append((nx.shortest_path_length(walks.G, c["start"], f, weight="w"), f))
            except nx.NetworkXNoPath:
                pass
    if walks_to:
        w, f = min(walks_to)
        nearest_front = {"front_node": f, "walk_m": round(w, 3)}
    fronts_world = {n: list(walks.pos[n]) for n in g["targets"]}
    request, request_source = request_of(data.requests, g["id"])     # None: the goal's sentence is pending
    common = {
        "schema_version": ROW_SCHEMA, "area": f"area_{data.area}", "split": data.split, "prereg_version": None,
        "ladder_episode": ladder_episode(data.area, data.split, slot), "slot": slot,
        "request": request, "request_source": request_source, "odom_seed": seed,
        "ref_length_m": round(ref_m, 3), "ref_footprint_id": member["id"], "ref_front_node": c["target"],
        "start": {"x": round(x, 3), "y": round(y, 3), "yaw_deg": round(yaw, 3), "z": start_z,
                  "hash": start_hash(x, y, yaw, start_z), "node": c["start"], "node_kind": walks.kind[c["start"]],
                  "yaw_rule": YAW_RULE},
        "reference_route": {
            "length_m": round(ref_m, 3),
            "definition": ideal.get("definition", REF_DEFINITION) if drawn is None else SHIFT_REF_DEFINITION,
            "success_radius_m": radius,
            "polyline": [_r(p) for p in ref_pts], "ideal_walk_nodes": ideal["nodes"], "via": ideal["via"],
            "step_off_walk_m": round(ideal["step_m"], 3), "member": member["id"],
            "leaves_frame": bool(walks.clearance(ref_pts) < 0),
            "route_class": used[0], "length_class_cuts_m": list(LENGTH_CUTS_M[data.scale]),
            "gt_length_m": round(c["L"], 3), "start_node": c["start"], "gt_nodes": c["path"][1:],
            "gt_edges": walks.edge_ids(c["path"]), "attach_edge": walks.edge_ids(c["path"])[0],
            "gt_end_to_footprint_m": round(end_d, 3),
            "edge_clearance_min_m": round(walks.clearance(walk_pts), 3),
            "edge_margin_m": EDGE_MARGIN_M[data.scale]},
        "cell": {"length_class": used[0], "start_class": used[1],
                 "requested": {"length_class": req[0], "start_class": req[1]},
                 "fallback": None if req == used else
                 f"cell {req[0]}/{req[1]} is empty: the episode takes {used[0]}/{used[1]}"},
        "iworld": {"bits": round(float(bits), 3), "places": len(places),
                   "decision_places": [{"place": p, "options": k} for p, k in places],
                   "basis": walks.bits.basis, "rule": "route_bits: " + _rule_words()},
        "start_class_evidence": {"near_fronts_within_10u": c["near_fronts"],
                                 "walk_limit_m": NEAR_LANDMARK_WALK_U * walks.u,
                                 "nearest_other_top_k_front": nearest_front},
        "start_rule": {"d_start_goal_footprint_m": round(d_start, 3), "more_than_m": more_than,
                       "margin_m": round(d_start - more_than, 3), "rule": "owner decision O26",
                       **({"measure": "walk"} if data.distance is not None else {}),
                       **({"no_start": data.no_start[0]} if data.no_start is not None else {})},
        **({"start_shift": {"decision": fix["decision"], "rule": SHIFT_RULE,
                            "drawn_start": {"x": drawn[0], "y": drawn[1]},
                            "start_moved_m": round(math.dist((x, y), drawn), 3)}} if drawn is not None else {}),
        "draw": {"seed": SEED, "area_key": area_key(data.dataset_area), "dataset_area": data.dataset_area,
                 "goal": goal_stream, **how,
                 "yaw_stream": f"SeedSequence([SEED, area key, 3, {slot}])",
                 "seed_stream": f"SeedSequence([SEED, area key, 4, {slot}]).generate_state(1)[0]"},
        "dataset": {"name": data.dataset.get("name"), "version": data.dataset.get("version"),
                    "area": data.dataset_area},
        "generator": {"name": GENERATOR, "policy": {
            "length_cuts_m": list(LENGTH_CUTS_M[data.scale]), "near_landmark_walk_u": NEAR_LANDMARK_WALK_U,
            "edge_margin_m": EDGE_MARGIN_M[data.scale], "start_more_than_m": more_than, "hub_goal": HUB_GOAL,
            "spread_min_u": SPREAD_MIN_U}},
    }
    for level in levels:
        eid = episode_id(data.area, level, data.split, slot)
        name = g["labels"].get(level)
        if not name and g.get("named_on_map", True):
            raise DrawRefused(f"{data.area}: goal {g['id']} has no label at {level}")
        row = {"episode_id": eid, "map_level": level, **common,
               "public": {"episode_id": eid, "request": request, "seed": seed, "setting": None,
                          "area": f"area_{data.area}", "map_level": level, "trip_sequence_id": None,
                          "trip_index": None, "prereg_version": None},
               "goal": {"destination_id": g["id"], "label_id": _label_id(data, g, level), "name": name,
                        "kind": g.get("landmark_kind") or g.get("hub_kind"), "goal_kind": g["kind"],
                        "labels": g["labels"], "source": g["source"],
                        "members": g["members"], "front_nodes": list(g["targets"]),
                        "front_nodes_world": fronts_world, "front_nodes_source": "gt_graph", "eligible": True,
                        "success_radius_m": radius, "target_nodes": list(g["targets"]),
                        **({"floor_level_m": g["level_m"]} if "level_m" in g else {}),
                        "reached_node": c["target"],
                        "nearest_member": {"id": member["id"], "index": k_member, "front_node": c["target"],
                                           "front_world": list(walks.pos[c["target"]]),
                                           "rule": "the member nearest the reference route's first point in "
                                                   "the headline zone"},
                        "oracle_goal": {"member": member["id"], "front_node": c["target"],
                                        "front_world": list(walks.pos[c["target"]]),
                                        "use": "labelled oracle rows only"},
                        **({"zone_rule": data.goal_zone, "before": before} if before is not None else {})},
               "settings": {"U": {"oracle_channels": []},
                            "K": {"oracle_channels": ["start_pose"],
                                  "start_pose_map": k_start_pose(data.warps[level], x, y, yaw),
                                  "start_pose_world": {"x": round(x, 3), "y": round(y, 3),
                                                       "yaw_deg": round(yaw, 3)},
                                  "note": None}}}
        rows.append(copy.deepcopy(row))           # every row its own objects, as read from its file
    return rows


def draw(data: AreaData) -> Tuple[List[dict], dict]:
    """(the area's episode rows, one per episode and level, in slot then level order; the draw's record: every
    cell's candidates per goal, the empty cells and why, the goal assignment and the starts' draws)."""
    import networkx as nx
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from .area_requests import request_of
    invalid = [L for L in data.levels if not data.valid.get(L)]
    if invalid:
        raise DrawRefused(f"{data.area} is not valid at every level in {data.dataset.get('name')} "
                          f"{data.dataset.get('version')}: {invalid}")
    missing = [L for L in data.levels if L not in data.warps]
    if missing:
        raise DrawRefused(f"{data.area}: no warp of {missing}")
    walks = Walks(data)
    cands = walks.candidates()
    if not cands:
        raise DrawRefused(f"{data.area}: no (start, goal) pair passes the policy")
    by_cell = collections.defaultdict(set)
    by_cell_goal = collections.defaultdict(list)
    for c in cands:
        by_cell[(c["length_class"], c["start_class"])].add(c["goal"])
        by_cell_goal[((c["length_class"], c["start_class"]), c["goal"])].append(c)
    slots, goal_how = choose_goals(data, by_cell, by_cell_goal)
    picks, start_how = choose_starts(data, slots, by_cell_goal, walks.u)
    fixed = None
    if data.slot_fixes is not None:               # the owner's fixes of single slots (O97): the others keep their picks
        slots, picks, start_how, fixed = fix_slots(data, walks, slots, picks, start_how, by_cell_goal)
    shifts = {f["slot"]: f for f in fixed or [] if SLOT_FIX_SHIFT in f}     # the owner's start shifts (O101)
    goal_of = {g["key"]: g for g in walks.goals}
    rows = []
    for i, (req, used, gkey) in enumerate(slots):
        rows += _slot_rows(data, walks, picks[i], goal_of[gkey], i + 1, req, used, goal_how["stream"], start_how[i],
                           shifts.get(i + 1), data.levels)
    given = None
    if data.given is not None:                    # the trips a record of the area gives, after the policy's slots
        more, given = given_rows(data, walks, cands, rows)
        rows += more
    record = _record(data, walks, cands, by_cell, by_cell_goal, goal_how)
    if fixed is not None:
        record["slot_fixes"] = fixed
    if given is not None:
        record["given"] = given
    if data.walls is not None and data.floor is None:
        raise DrawRefused(f"{data.area}: the walls rule (the manifest's walls) needs the area's free floor (O91)")
    if data.floor is not None:                    # an indoor area's free floor (O91): its starts, walks and bits
        from .free_floor import place_episodes
        rows, placed = place_episodes(rows, data)
        record["free_floor"] = {"sha256": data.floor.sha256, "episodes": placed}
    if data.drawn:
        rows = walk_budgets(rows, data)
    if data.not_sound:                            # the trips the manifest marks not sound for use: every row of each
        missing = sorted(set(data.not_sound) - {r["slot"] for r in rows})
        if missing:
            raise DrawRefused(f"{data.area}: the manifest marks slots {missing} not sound, and the draw has no such slot")
        rows = [{**r, NOT_SOUND: dict(data.not_sound[r["slot"]])} if r["slot"] in data.not_sound else r for r in rows]
    return rows, record


WALK_BUDGET_RULE = ("R: the longest over the trip's levels L0-L4 of its drawn route: from the start straight to the "
                    "nearest drawn way, then along the drawn ways' true chains (their G* lengths) to the nearest drawn "
                    "node that holds a front node of the goal, a drawn node of several G* nodes (a merged place, a "
                    "hub) crossed by the true walk between the two ways' ends in it, its G* length between them "
                    "(clean round W2 Q4: run_config.walk_cap_m)")


def drawn_route_m(drawing, start, fronts, gstar_m=None) -> Optional[float]:
    """The drawn route on one level (``WALK_BUDGET_RULE``): ``drawing`` a ``LevelDrawing``, ``start`` (x, y),
    ``fronts`` the goal's front nodes, ``gstar_m`` (a, b) -> the G* walk between two G* nodes (None: no walk); None
    when no front node is drawn or no drawn way is reached. The route runs between ports, a drawn node's G* member
    where a way's chain ends: a way from its u's port to its v's, and inside a drawn node from one of its members to
    another by their G* walk (``gstar_m``; without it, at no cost, the way a drawing reads a merged place)."""
    import heapq
    from shapely.geometry import LineString, Point
    ways = [e for e in drawing.ids if len(drawing.chains[e][1]) >= 2]
    goal = {(n, k) for n in drawing.uv for k in fronts if k in drawing.members[n]}
    if not goal or not ways:
        return None
    graph, ports = {}, {}
    for e in ways:
        (u, v), (mu, pts, mv) = drawing.ends[e], drawing.chains[e]
        ln = LineString(pts).length
        graph.setdefault((u, mu), []).append(((v, mv), ln))
        graph.setdefault((v, mv), []).append(((u, mu), ln))
        ports.setdefault(u, set()).add(mu)
        ports.setdefault(v, set()).add(mv)
    for n, mine in drawing.members.items():                 # a merged place: the walk inside it, member to member
        inside = sorted(set(mine) | ports.get(n, set()))
        for a in inside:
            for b in inside:
                if a != b:
                    w = 0.0 if gstar_m is None else gstar_m(a, b)
                    if w is not None:
                        graph.setdefault((n, a), []).append(((n, b), w))
    p = Point(*start)
    off, e = min((LineString(drawing.chains[e][1]).distance(p), i, e) for i, e in enumerate(ways))[0::2]
    (u, v), (mu, pts, mv) = drawing.ends[e], drawing.chains[e]
    line = LineString(pts)
    f = line.project(p)
    best, queue = {}, [(off + f, str((u, mu)), (u, mu)), (off + line.length - f, str((v, mv)), (v, mv))]
    heapq.heapify(queue)
    while queue:
        c, _, n = heapq.heappop(queue)
        if n in best:
            continue
        best[n] = c
        for m, ln in graph.get(n, []):
            if m not in best:
                heapq.heappush(queue, (c + ln, str(m), m))
    reach = [best[n] for n in goal if n in best]
    return round(min(reach), 3) if reach else None


def gstar_walk(gstar: dict):
    """(a, b) -> the length of the shortest walk on G* between two of its nodes (None when none), each node's walks
    found once (networkx's Dijkstra on ``walk_edges``)."""
    import networkx as nx
    G = nx.Graph()
    for e in walk_edges(gstar).values():
        G.add_edge(e["u"], e["v"], w=e["length_m"])
    memo = {}

    def walk(a, b):
        if a not in memo:
            memo[a] = nx.single_source_dijkstra_path_length(G, a, weight="w") if a in G else {}
        return memo[a].get(b)
    return walk


def walk_budgets(rows: Sequence[dict], data: AreaData) -> List[dict]:
    """Each row with its trip's drawn route (``walk_budget``: R, the route per level and the rule), the same for every
    row of a trip; R from the levels L0-L4 whose drawn graph the area pins (``WALK_BUDGET_RULE``)."""
    from mapnav_eval.score import LevelDrawing
    drawings = {L: LevelDrawing(data.warps[L], data.drawn[L], data.gstar) for L in LEVELS if L in data.drawn}
    walk = gstar_walk(data.gstar)
    by_slot = {}
    for r in rows:
        by_slot.setdefault(r["slot"], r)
    routes = {}
    for slot, r in by_slot.items():
        fronts = sorted({k for m in r["goal"].get("members") or [] for k in m.get("front_nodes") or []}
                        | set(r["goal"].get("front_nodes_world") or {}))
        per = {L: drawn_route_m(d, (r["start"]["x"], r["start"]["y"]), fronts, walk) for L, d in drawings.items()}
        got = [x for x in per.values() if x is not None]
        routes[slot] = {"route_m": max(got) if got else None, "route_by_level_m": per, "rule": WALK_BUDGET_RULE}
    return [{**r, "walk_budget": routes[r["slot"]]} for r in rows]


GIVEN_SCHEMA = "mapnav.given_trips/1"      # the trips a record of an area gives (``AreaData.given``)


def given_problems(doc, area: str) -> List[str]:
    """What is wrong with an area's given trips (empty: nothing): ``{"schema_version": GIVEN_SCHEMA, "area": <the
    repository's id>, "source": <the record they come from>, "trips": [{"slot": <a whole number over the policy's
    slots>, "start": <a G* node id>, "goal": <a goal id, a row's goal.destination_id>, "levels": [<map levels beyond the
    area's own, in order>], "row": {<fields the record adds to each of the trip's rows>}}, ...]}``, at least one trip,
    each slot given once and each start once."""
    if not isinstance(doc, dict) or doc.get("schema_version") != GIVEN_SCHEMA:
        return [f"not a {GIVEN_SCHEMA} document"]
    if doc.get("area") != area:
        return [f"its area is {doc.get('area')!r}, not {area!r}"]
    trips = doc.get("trips")
    if sorted(doc) != ["area", "schema_version", "source", "trips"] or not isinstance(trips, list) or not trips \
            or not isinstance(doc["source"], str) or not doc["source"]:
        return ["it holds schema_version, area, source (a non-empty text) and trips (a list of at least one trip) and "
                "nothing else"]
    out = []
    for k, t in enumerate(trips):
        if not (isinstance(t, dict) and sorted(t) == ["goal", "levels", "row", "slot", "start"]
                and isinstance(t["slot"], int) and not isinstance(t["slot"], bool) and len(CELLS) < t["slot"] <= 9999
                and all(isinstance(t[key], str) and t[key] for key in ("goal", "start"))
                and isinstance(t["levels"], list) and all(isinstance(L, str) and L for L in t["levels"])
                and len(set(t["levels"])) == len(t["levels"]) and isinstance(t["row"], dict)):
            out.append(f"trip {k + 1} is not {{slot: {len(CELLS) + 1}-9999, start, goal, levels, row}}")
    slots = [t.get("slot") for t in trips if isinstance(t, dict)]
    out += [f"slot {v} is given more than once" for v in sorted({v for v in slots if slots.count(v) > 1}, key=str)]
    pairs = [(t.get("start"), t.get("goal")) for t in trips if isinstance(t, dict)]   # a start may begin several trips
    out += [f"trip {s} to {g} is given more than once" for s, g in sorted({p for p in pairs if pairs.count(p) > 1},
                                                                          key=str)]
    return out


def given_rows(data: AreaData, walks: "Walks", cands: Sequence[dict], rows: Sequence[dict]) -> Tuple[List[dict], dict]:
    """(the rows of the trips the area's record gives, ``AreaData.given``; the draw record's ``given``): each trip's
    goal and start node must be a goal of the area's pool and a G* node, together one of the policy's candidates (its
    rules: the start rule, the edge margin; any length and start class), its slot one the policy's draw does not use;
    its rows are built by the policy's own row code (``_slot_rows``) at the area's levels and then its own
    (``levels``), its cell the candidate's own classes, and each row takes the record's fields (``row``) over it. A
    trip whose goal has no sentence in the area's request file keeps its rows pending (``area_requests.request_of``)."""
    problems = given_problems(data.given, data.area)
    if problems:
        raise DrawRefused(f"{data.area}: its given trips: " + "; ".join(problems))
    missing = [L for t in data.given["trips"] for L in t["levels"] if L not in data.warps or not data.valid.get(L)]
    if missing:
        raise DrawRefused(f"{data.area}: its given trips name levels it has no valid warp of: {sorted(set(missing))}")
    by_id = {g["id"]: g for g in walks.goals}
    used_slots = {r["slot"] for r in rows}
    source = data.given["source"]
    out, record = [], []
    for t in sorted(data.given["trips"], key=lambda t: t["slot"]):
        if t["slot"] in used_slots:
            raise DrawRefused(f"{data.area}: given slot {t['slot']} is a slot of the policy's draw")
        g = by_id.get(t["goal"])
        if g is None:
            raise DrawRefused(f"{data.area}: given slot {t['slot']}'s goal is not a goal of the area's pool")
        if t["start"] not in walks.pos:
            raise DrawRefused(f"{data.area}: given slot {t['slot']}'s start is not a G* node")
        c = next((c for c in cands if c["start"] == t["start"] and c["goal"] == g["key"]), None)
        if c is None:
            raise DrawRefused(f"{data.area}: given slot {t['slot']}'s start and goal are not a candidate of the policy "
                              "(its rules: the start rule, the edge margin)")
        cell = (c["length_class"], c["start_class"])
        how = {"goal": f"given by {source}", "how": f"given by {source}", "pool": 1}
        marks = {L: g["labels"].get(data.drawing_of[L]) for L in t["levels"]
                 if L in data.drawing_of and L not in g["labels"]}
        if marks:                                 # its silent levels: the goal's name on the drawing each marks
            g = {**g, "labels": {**g["labels"], **marks}}
        new = _slot_rows(data, walks, c, g, t["slot"], cell, cell, f"given by {source}", how, None,
                         (*data.levels, *t["levels"]))
        for r in new:
            r.update(copy.deepcopy(t["row"]))
        out += new
        record.append({"slot": t["slot"], "goal": g["id"], "start": t["start"], "levels": list(t["levels"]),
                       "cell": f"{cell[0]}/{cell[1]}", "ref_length_m": new[0]["ref_length_m"]})
    return out, {"schema_version": GIVEN_SCHEMA, "source": source, "trips": record}


def _entry_point(pts, s_target):
    """The point at arc length ``s_target`` along ``pts``."""
    s = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = math.dist(a, b)
        if s + seg >= s_target:
            t = 0.0 if seg == 0 else (s_target - s) / seg
            return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        s += seg
    return pts[-1]


def _rule_words() -> str:
    from .route_bits import RULE
    return RULE


def _label_id(data: AreaData, goal: dict, level: str) -> Optional[str]:
    """The label of the goal on the level's map (its labels file's ``label_id``), None when the labels hold none."""
    labels = (data.labels.get(level) or {}).get("labels") or []
    want = goal["id"] if goal["kind"] == "landmark" else None
    for lab in labels:
        if want is not None and lab.get("target") == want:
            return lab.get("label_id")
    return None


def _record(data: AreaData, walks: Walks, cands, by_cell, by_cell_goal, goal_how) -> dict:
    counts = {f"{lc}/{sc}": {g["key"]: len(by_cell_goal[((lc, sc), g["key"])]) for g in walks.goals}
              for lc, sc in CELLS}
    empty = []
    for lc, sc in CELLS:
        if not by_cell.get((lc, sc)):
            same = [c["L"] for c in cands if c["start_class"] == sc]
            empty.append({"cell": f"{lc}/{sc}", "candidates": 0,
                          "longest_clear_route_from_this_start_class_m": round(max(same), 1) if same else None,
                          "why": f"no {sc}-class start has a clear route in the {lc} class to any goal"})
    goals = []
    for g in walks.goals:
        screen = {why: n for (why, k), n in sorted(walks.screen.items()) if k == g["key"]}
        used = any(c["goal"] == g["key"] for c in cands)
        never = None
        if not used:
            never = (f"every target node lies within the {EDGE_MARGIN_M[data.scale]:g} m edge margin"
                     if all(not walks.inside(walks.pos[t]) for t in g["targets"])
                     else "every start fails: " + ", ".join(f"{why} {n}" for why, n in screen.items()))
        goals.append({"key": g["key"], "id": g["id"], "kind": g["kind"], "L1": g["labels"].get("L1"),
                      "target_clearance_from_frame_edge_m": round(max(walks.clearance([walks.pos[t]])
                                                                      for t in g["targets"]), 2),
                      "candidates": sum(1 for c in cands if c["goal"] == g["key"]), "screen": screen,
                      "never_a_goal_why": never})
    return {"generator": GENERATOR, "area": data.area, "split": data.split, "scale": data.scale, "seed": SEED,
            "dataset": dict(data.dataset), "dataset_area": data.dataset_area, "u_m": walks.u,
            "frame": list(walks.frame), "goals": goals, "hub_excluded": walks.hub_excluded,
            "screen": dict(collections.Counter(why for (why, _k) in walks.screen.elements())),
            "counts": counts, "empty_cells": empty, "goal_assignment": goal_how,
            "longest_clear_route_m": round(max(c["L"] for c in cands), 1), "libraries": libraries(),
            **({"box": list(walks.box)} if data.box is not None else {}),
            **({"no_start": _no_start_record(data, walks)} if data.no_start is not None else {}),
            **({"goal_zone": {"rule": data.goal_zone, "close_m": ZONE_CLOSE_M, "group_gap_m": ZONE_GROUP_GAP_M,
                              "fronts": ZONE_GROUP_RULE,
                              "ground_pixels_sha256": None if data.ground is None else data.ground[2],
                              "walls_sha256": None if data.walls is None else data.walls.sha256}}
               if data.goal_zone != "footprint" else {})}


def _no_start_record(data: AreaData, walks: Walks) -> dict:
    """The record's ``no_start``: the family's rule, how many G* nodes it leaves out as starts of how many, and by
    reason where the rule gives one (its answer a string: why no start may lie there)."""
    why = [data.no_start[1](*p) for p in walks.pos.values()]
    return {"rule": data.no_start[0], "nodes": sum(1 for w in why if w), "of_nodes": len(walks.pos),
            "by_reason": dict(sorted(collections.Counter(w for w in why if isinstance(w, str) and w).items()))}


def libraries() -> dict:
    """The versions of the libraries the drawn bytes depend on (the geometry, the graph searches, the streams), as the
    draw's record keeps them: a draw that no longer gives the pinned bytes is first compared on these."""
    import networkx
    import numpy
    import scipy
    import shapely
    return {"numpy": numpy.__version__, "scipy": scipy.__version__, "shapely": shapely.__version__,
            "geos": ".".join(str(v) for v in shapely.geos_version), "networkx": networkx.__version__}


def rows_bytes(rows: Sequence[dict]) -> bytes:
    """The episodes file: one row per line, keys sorted, UTF-8."""
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()


def summary(rows: Sequence[dict]) -> List[dict]:
    """One line per episode (its L1 row): what a development area's manifest shows of its episodes."""
    from mapnav_eval.run_config import row_walk_cap
    out = []
    for r in rows:
        if r["map_level"] != "L1":
            continue
        out.append({"ladder_episode": r["ladder_episode"], "cell": f"{r['cell']['length_class']}/"
                    f"{r['cell']['start_class']}" + (" (fallback)" if r["cell"]["fallback"] else ""),
                    "goal": r["goal"]["name"], "goal_kind": r["goal"]["goal_kind"],
                    "length_m": r["reference_route"]["gt_length_m"], "ref_length_m": r["ref_length_m"],
                    "walk_cap_m": row_walk_cap(r)[0], "bits": r["iworld"]["bits"],
                    "start_more_than_m": r["start_rule"]["more_than_m"],
                    "d_start_goal_footprint_m": r["start_rule"]["d_start_goal_footprint_m"],
                    **({"start_moved_m": r["free_floor"]["start_moved_m"]} if r.get("free_floor") else {}),
                    **({"start_moved_m": r["start_shift"]["start_moved_m"]} if r.get("start_shift") else {})})
    return out
