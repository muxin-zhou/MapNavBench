"""The point's terrain course: every class of ground it must walk or refuse, each a short lane walked by the shared
executor, on the CPU box world or in Isaac Sim. It is the point's minimal runnable demonstration and the offline suite's
terrain test (``framework/eval/tests/test_carrier_course.py``); nothing here takes part in a run.

    python -m mapnav_eval.sim.carrier.course [--body-config FILE]                    on the CPU, no simulator
    python -m mapnav_eval.sim.carrier.course --isaac --area-manifest MANIFEST        in Isaac Sim (holds the GPU lock)

A lane is its solids, its start and a script of ``walk`` and ``turn`` actions, in its own frame: it starts near (0, 0)
on a deck whose surface is at height 0 and walks +x. Its limits come from the carrier's parameters (a riser just under
and just over ``max_step_up_m``), so the course holds for any configuration. It prints a line per lane: what was
requested, what was executed, the height it ended at, why it was refused and by what, and whether that is what the lane
expects.

In Isaac Sim the same solids are triangle meshes, as the stage's are, far above the stage (``ISAAC_ORIGIN``) under a
prim of their own, so the point's queries see the real scene's kind of collider and nothing of the real scene; a solid
with no thickness is one quad, and a lane may author a solid with its faces turned inward. A lane has no ground plane: a
gap is a gap, and nothing lies under a deck unless the lane puts it there.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import sys
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .boxworld import BoxWorld, Solid
from .carrier import EXCESSIVE_DROP, LOW_CEILING, NO_SUPPORT, OBSTACLE, TOO_STEEP, CarrierParams

WALK, TURN = "walk", "turn"
WIDTH_M = 2.0                       # a lane's width
LANE_PITCH_M = 8.0                  # lanes' distance in Isaac Sim: far enough for their solids not to meet
ISAAC_ORIGIN = (0.0, 0.0, 900.0)    # the first lane's origin there: over the stage and above the backend's self-check
COURSE_PRIM = "/World/PointCourse"  # outside the backend's root prim (``ROOT``): the point's queries see it
SEED = 0                            # the executor's seed; the course runs with no odometry noise
FLIGHT = (0.17, 0.30)               # (rise, run) of an ordinary flight
STEEP_FLIGHT = (0.20, 0.25)         # (rise, run) of a steep one
KERB_M = 0.15
OVERSHOOT_M = 0.1                   # how far a walk that ends done may coast past its distance (its velocity response)
TOLERANCE_M = 0.05                  # how far the height it ends at may lie from what its lane expects


class Span(NamedTuple):
    """The range a measured value must fall in."""
    low: float
    high: float

    def holds(self, value: float) -> bool:
        return self.low <= value <= self.high


def about(value: float) -> Span:
    return Span(value - TOLERANCE_M, value + TOLERANCE_M)


@dataclass(frozen=True)
class Lane:
    name: str
    what: str                       # the class of ground, in plain words
    solids: Tuple[Solid, ...]
    script: Tuple[Tuple[str, float], ...]       # (WALK, metres) or (TURN, degrees, counter-clockwise +), in order
    walked_m: Span                  # the true path it must end with
    end_h: Span                     # the height of the surface it must end on
    reason: Optional[str] = None    # why its last walk must be refused (None: it never is)
    start: Tuple[float, float, float] = (0.0, 0.0, 0.0)     # x, y, yaw in degrees
    start_h: float = 0.0
    flipped: Tuple[str, ...] = ()   # the solids a mesh holds with its faces turned the wrong way (Isaac Sim)


@dataclass(frozen=True)
class Row:
    """What one lane came to: requested, executed, why refused, and whether that is what the lane expects."""
    lane: str
    what: str
    requested_m: float
    executed_m: float
    end_h: float
    endings: Tuple[str, ...]
    reason: Optional[str]
    collider: Optional[str]
    ok: bool


# --------------------------------------------------------------------------------------------- the solids of a lane
def _deck(name: str, x0: float, x1: float, h: float = 0.0, *, y0: float = -WIDTH_M / 2, y1: float = WIDTH_M / 2,
          thick: float = 0.5) -> Solid:
    """A slab from x0 to x1 whose surface is at ``h``."""
    return Solid(name, ((x0 + x1) / 2, (y0 + y1) / 2, h - thick / 2), ((x1 - x0) / 2, (y1 - y0) / 2, thick / 2))


def _sheet(name: str, x0: float, x1: float, h: float, *, deg: float = 0.0) -> Solid:
    """A sheet with no thickness across the lane from x0 to x1, at ``h`` in its middle, pitched by ``deg``."""
    return Solid(name, ((x0 + x1) / 2, 0.0, h), ((x1 - x0) / 2, WIDTH_M / 2, 0.0), pitch_deg=deg)


def _block(name: str, low: Sequence[float], high: Sequence[float]) -> Solid:
    """An axis-aligned solid between two corners."""
    return Solid(name, tuple((a + b) / 2 for a, b in zip(low, high)), tuple((b - a) / 2 for a, b in zip(low, high)))


def _ramp(name: str, x0: float, h0: float, rise: float, deg: float, *, thick: float = 0.3) -> Solid:
    """A ramp from height ``h0`` at x0, ``rise`` (negative: down) at ``deg`` degrees; its surface meets both ends."""
    pitch = math.copysign(math.radians(deg), rise)
    length = abs(rise) / math.sin(abs(pitch))
    c, s = math.cos(pitch), math.sin(pitch)
    center = (x0 + length / 2 * c + thick / 2 * s, 0.0, h0 + length / 2 * s - thick / 2 * c)
    return Solid(name, center, (length / 2, WIDTH_M / 2, thick / 2), pitch_deg=math.degrees(pitch))


def _flight(name: str, x0: float, h0: float, rise: float, run: float, count: int, *, axis: str = "x",
            y0: float = 0.0, width: float = WIDTH_M) -> List[Solid]:
    """A flight from (x0, y0) at height ``h0`` along +x or +y: ``count`` steps, each ``rise`` (negative: down) and
    ``run``, solid down to below its lowest end. It starts with its first riser."""
    bottom = min(h0, h0 + count * rise) - 0.5
    out = []
    for k in range(count):
        along0, along1 = k * run, (k + 1) * run
        top = h0 + (k + 1) * rise
        if axis == "x":
            low, high = (x0 + along0, y0 - width / 2, bottom), (x0 + along1, y0 + width / 2, top)
        else:
            low, high = (x0 - width / 2, y0 + along0, bottom), (x0 + width / 2, y0 + along1, top)
        out.append(_block(f"{name}{k}", low, high))
    return out


# --------------------------------------------------------------------------------------------- the lanes
def lanes(p: CarrierParams) -> Tuple[Lane, ...]:
    """Every class of ground, with its limits from ``p``."""
    r, c = p.radius_m, p.clearance_m
    touch = r + c                                              # how near the point's axis comes to a wall
    out: List[Lane] = []

    def lane(name, what, solids, walk, walked=None, end_h=0.0, reason=None, **kw):
        script = walk if isinstance(walk, tuple) else ((WALK, float(walk)),)
        requested = sum(v for kind, v in script if kind == WALK)
        walks = sum(kind == WALK for kind, _ in script)
        out.append(Lane(name, what, tuple(solids), script, walked or Span(requested, requested + walks * OVERSHOOT_M),
                        end_h if isinstance(end_h, Span) else about(end_h), reason, **kw))

    # Flat ground, walls, narrow passages.
    lane("flat", "flat ground", [_deck("floor", -1, 12)], 10)
    lane("wall", "a wall straight ahead stops it at its body", [
        _deck("floor", -1, 8), _block("wall", (4, -1, 0), (4.2, 1, 3))], 6, Span(4 - touch - 0.03, 4 - touch),
        reason=OBSTACLE)
    lane("wall_glancing", "a wall met at 20 degrees: it slides along", [
        _deck("floor", -1, 10, y0=-1.5, y1=1.5), _block("wall", (-1, 1, 0), (10, 1.2, 3))], 6, Span(6.0, 6.6),
        start=(0.0, 0.0, 20.0))
    lane("start_at_wall", "a start almost touching a wall: it turns and walks away", [
        _deck("floor", -1, 8), _block("wall", (-1, -1, 0), (-touch + 0.005, 1, 3))],
        ((TURN, 90.0), (TURN, -90.0), (WALK, 4.0)))
    gap = 2 * touch + 0.04
    lane("narrow_pass", f"a passage {gap:.2f} m wide: it fits", [
        _deck("floor", -1, 8), _block("left", (2, gap / 2, 0), (5, gap / 2 + 0.2, 3)),
        _block("right", (2, -gap / 2 - 0.2, 0), (5, -gap / 2, 3))], 6)
    gap = 2 * r - 0.04
    lane("narrow_refused", f"a passage {gap:.2f} m wide: it does not fit", [
        _deck("floor", -1, 8), _block("left", (2, gap / 2, 0), (5, gap / 2 + 0.2, 3)),
        _block("right", (2, -gap / 2 - 0.2, 0), (5, -gap / 2, 3))], 6, Span(1.5, 2.0), reason=OBSTACLE)
    lane("railing", "a railing across the way", [
        _deck("floor", -1, 8), _block("railing", (3, -1, 0), (3.05, 1, 1.0))], 6,
        Span(3 - touch - 0.03, 3 - touch), reason=OBSTACLE)

    # Ramps, up and down, to the limit of the slope.
    for name, deg in (("gentle", 10.0), ("steep", 30.0), ("limit", p.max_slope_deg - 5.0)):
        run = 1.0 / math.tan(math.radians(deg))
        lane(f"ramp_up_{name}", f"a ramp up at {deg:.0f} degrees", [
            _deck("floor", -1, 2), _ramp("ramp", 2, 0, 1.0, deg), _deck("top", 2 + run, 2 + run + 3, 1.0)], 3 + run,
            end_h=1.0)
        lane(f"ramp_down_{name}", f"a ramp down at {deg:.0f} degrees", [
            _deck("floor", -1, 2), _ramp("ramp", 2, 0, -1.0, deg), _deck("low", 2 + run, 2 + run + 3, -1.0)], 3 + run,
            end_h=-1.0)
    deg = p.max_slope_deg + 10.0
    lane("ramp_too_steep", f"a ramp up at {deg:.0f} degrees: too steep", [
        _deck("floor", -1, 2), _ramp("ramp", 2, 0, 2.0, deg)], 6, Span(2.0, 2.5),
        Span(0.0, p.max_step_up_m + r + TOLERANCE_M), TOO_STEEP)

    # Single steps, to the limit of each.
    lane("kerb_up", f"a kerb {KERB_M} m up", [_deck("floor", -1, 2), _deck("top", 2, 8, KERB_M)], 5, end_h=KERB_M)
    lane("kerb_down", f"a kerb {KERB_M} m down", [_deck("floor", -1, 2), _deck("low", 2, 8, -KERB_M)], 5, end_h=-KERB_M)
    lane("kerb_bevel", f"a kerb {KERB_M} m up with a steep bevel", [
        _deck("floor", -1, 2), _ramp("bevel", 2, 0, KERB_M, min(80.0, p.max_slope_deg + 25.0)),
        _deck("top", 2.06, 8, KERB_M)], 5, end_h=KERB_M)
    lane("low_bar", f"a bar {KERB_M} m high across the way: it steps over", [
        _deck("floor", -1, 8), _block("bar", (3, -1, 0), (3.1, 1, KERB_M))], 6)
    riser = p.max_step_up_m - 0.01
    lane("riser_at_limit", f"a riser {riser:.2f} m up", [_deck("floor", -1, 2), _deck("top", 2, 8, riser)], 5,
         end_h=riser)
    riser = p.max_step_up_m + 0.01
    lane("riser_over_limit", f"a riser {riser:.2f} m up: too high", [
        _deck("floor", -1, 2), _deck("top", 2, 8, riser)], 5, Span(2 - touch - 0.03, 2 - touch), 0.0, OBSTACLE)
    drop = p.max_step_down_m - 0.01
    lane("drop_at_limit", f"a drop of {drop:.2f} m", [_deck("floor", -1, 2), _deck("low", 2, 8, -drop)], 5, end_h=-drop)
    drop = p.max_step_down_m + 0.01
    lane("drop_over_limit", f"a drop of {drop:.2f} m: too deep", [_deck("floor", -1, 2), _deck("low", 2, 8, -drop)], 5,
         Span(1.9, 2.05), Span(-TOLERANCE_M, TOLERANCE_M), EXCESSIVE_DROP)
    both = min(p.max_step_up_m - 0.002, p.max_step_down_m - 0.001)      # the deepest step it walks either way
    there_and_back = ((WALK, 4.0), (TURN, 180.0), (WALK, 4.0))
    lane("ledge_and_back", f"a ledge {both:.3f} m down, and back up it", [
        _deck("floor", -2, 2), _deck("low", 2, 8, -both)], there_and_back)
    lane("riser_and_back", f"a riser {both:.3f} m up, and back down it", [
        _deck("floor", -2, 2), _deck("top", 2, 8, both)], there_and_back)

    # Stairs, both ways, with landings and turns.
    for name, (rise, run) in (("", FLIGHT), ("_steep", STEEP_FLIGHT)):
        n = 10
        up, down = rise * n, -rise * n
        end = 2 + n * run
        lane(f"stairs_up{name}", f"{n} steps up, {rise} m rise on {run} m run",
             [_deck("floor", -1, 2), *_flight("step", 2, 0, rise, run, n), _deck("top", end, end + 3, up)],
             3 + n * run, end_h=up)
        lane(f"stairs_down{name}", f"{n} steps down, {rise} m rise on {run} m run",
             [_deck("floor", -1, 2), *_flight("step", 2, 0, -rise, run, n), _deck("low", end, end + 3, down)],
             3 + n * run, end_h=down)
    rise, run = FLIGHT
    n = 6
    h1, x1 = rise * n, 2 + n * run
    middle = x1 + 1.0                                          # the middle of the landing, where it turns
    end = 1 + n * run                                          # where the second flight ends, along +y
    for name, sign, way in (("up", 1.0, "up"), ("down", -1.0, "down")):
        landing, last = sign * h1, 2 * sign * h1
        lane(f"stairs_landing_{name}", f"{way} a flight, a landing, a quarter turn, {way} a flight", [
            _deck("floor", -1, 2), *_flight("step", 2, 0, sign * rise, run, n),
            _deck("landing", x1, x1 + 2, landing, thick=1.5),
            *_flight("after", middle, landing, sign * rise, run, n, axis="y", y0=1.0),
            _deck("last", x1, x1 + 2, last, y0=end, y1=end + 2)],
            ((WALK, middle), (TURN, 90.0), (WALK, end + 1.0)), end_h=last)

    # Low ceilings.
    under = p.height_m - 0.02
    lane("low_ceiling_refused", f"a beam {under:.2f} m above the ground: it does not fit under", [
        _deck("floor", -1, 8), _block("beam", (3, -1, under), (3.3, 1, under + 0.3))], 6, Span(2.8, 3.0),
        reason=LOW_CEILING)
    under = p.height_m + c + 0.02
    lane("low_ceiling_pass", f"a beam {under:.2f} m above the ground: it fits under", [
        _deck("floor", -1, 8), _block("beam", (3, -1, under), (3.3, 1, under + 0.3))], 6)

    # Rising ground under a solid: it stops under it, touching nothing, and can walk back. It goes as far as it fits:
    # it rises by the room over it, then the ramp takes the clearance under it.
    room = c + 0.03
    under = p.height_m + c + room
    for name, deg, least in (("gentle", 3.0, 2.05), ("steep", 20.0, 1.7)):
        most = 2.0 + (room + c) / math.tan(math.radians(deg)) + r
        lane(f"wedge_{name}", f"ground rising at {deg:.0f} degrees under a solid: it stops under it", [
            _deck("floor", -1, 2), _ramp("ramp", 2, 0, 0.6, deg),
            _block("solid", (1.5, -1, under), (14, 1, under + 0.5))], 12, Span(least, most), Span(0.0, room),
            LOW_CEILING)

    # Faces turned the wrong way: a mesh's winding does not decide what is solid.
    lane("flipped_top", f"a planter {KERB_M} m high, its faces turned inward: it walks over it", [
        _deck("floor", -1, 8), _deck("planter", 3, 5, KERB_M, thick=KERB_M)], 6, flipped=("planter",))
    lane("flipped_floor", "a floor of one quad facing down, nothing under it: it walks on it", [
        _deck("floor", -1, 2), _sheet("sheet", 2, 8, 0.0)], 5, flipped=("sheet",))
    lane("flipped_wall", "a wall with its faces turned inward stops it at its body", [
        _deck("floor", -1, 8), _block("wall", (4, -1, 0), (4.2, 1, 3))], 6, Span(4 - touch - 0.03, 4 - touch),
        reason=OBSTACLE, flipped=("wall",))

    # Paint (``paint.py``): a decal's sheet is not there, wherever it floats; a sheet or a solid by any other rule is.
    lane("paint_high", "a decal's sheet where its top would meet it, tilted", [
        _deck("floor", -1, 8), _sheet("DecalTemplate_Inst1", 1, 7, p.height_m - 0.05, deg=3.0)], 6)
    lane("paint_low", "a decal's sheet where it would step onto it", [
        _deck("floor", -1, 8), _sheet("DecalTemplate_Inst2", 1, 7, p.max_step_up_m * 0.6)], 6)
    lane("sheet_upright", "a sheet of another name standing across the way: a wall", [
        _deck("floor", -1, 8), Solid("Plane", (3.0, 0.0, 1.0), (0.0, WIDTH_M / 2, 1.0))], 6,
        Span(3 - touch - 0.03, 3 - touch), reason=OBSTACLE)
    lane("decal_with_a_body", "a solid named a decal: a wall", [
        _deck("floor", -1, 8), _block("DecalBox", (3, -1, 0), (3.2, 1, 3))], 6, Span(3 - touch - 0.03, 3 - touch),
        reason=OBSTACLE)

    # Floors over floors: it keeps to the one it walks on.
    floor2 = 2.5
    lane("floors_under", "under an upper floor: it stays on the lower one", [
        _deck("floor", -1, 12), _deck("upper", 2, 9, floor2)], 10)
    lane("floors_over", "on an upper floor over a lower one: it stays on the upper one", [
        _deck("floor", -1, 12, -floor2), _deck("upper", -1, 12), _deck("ceiling", 4, 8, floor2)], 10)
    lane("floors_edge", "the edge of an upper floor: it refuses the drop, it does not snap to the lower floor", [
        _deck("upper", -1, 3), _deck("floor", -1, 8, -floor2)], 6, Span(2.9, 3.05),
        Span(-TOLERANCE_M, TOLERANCE_M), EXCESSIVE_DROP)
    lane("floors_close", "a floor just over its head and one just under its step: it stays on its own", [
        _deck("floor", -1, 12, thick=0.05), _deck("above", 3, 8, p.height_m + c + 0.05 + 0.5),
        _deck("under", -1, 12, -p.max_step_down_m - 0.05, thick=0.05)], 10)

    # Gaps and drops.
    gap = r * 2 / 3
    lane("crack_bridged", f"a crack {gap:.2f} m wide with nothing under it: its body spans it", [
        _deck("floor", -1, 2), _deck("far", 2 + gap, 8)], 5)
    gap = 2 * r + 0.1
    lane("gap_refused", f"a gap {gap:.2f} m wide with nothing under it", [
        _deck("floor", -1, 2), _deck("far", 2 + gap, 8)], 5, Span(1.9, 2.05),
        Span(-TOLERANCE_M, TOLERANCE_M), NO_SUPPORT)
    lane("gap_over_floor", f"a gap {gap:.2f} m wide with a floor 2 m under it", [
        _deck("floor", -1, 2), _deck("far", 2 + gap, 8), _deck("under", 1, 4, -2.0)], 5,
         Span(1.9, 2.05), Span(-TOLERANCE_M, TOLERANCE_M), EXCESSIVE_DROP)
    lane("edge_of_the_world", "the end of the ground, nothing beyond", [_deck("floor", -1, 3)], 6,
         Span(2.9, 3.05), Span(-TOLERANCE_M, TOLERANCE_M), NO_SUPPORT)
    return tuple(out)


# --------------------------------------------------------------------------------------------- walking a lane
def sim_config():
    """The executor as a run of the point has it (no depth stop), with no odometry noise and the point's rig."""
    from ..params import ExecutorParams, OdometryNoise, SimConfig
    from ..rig import load
    return SimConfig(executor=ExecutorParams(safety_enabled=False), odom_noise=OdometryNoise(enabled=False),
                     rig=load("centre"))


def walk_lane(sim, carrier, lane: Lane, origin: Sequence[float] = (0.0, 0.0, 0.0)) -> Row:
    """One lane through the shared executor ``sim`` (``BackendSim``), its origin at ``origin``."""
    from ..api import Pose2D
    refused: List[dict] = []
    logged = carrier.sink

    def sink(rec: dict) -> None:
        if rec.get("reason"):
            refused.append(rec)
        if logged:
            logged(rec)
    carrier.sink = sink
    x, y, yaw = lane.start
    sim.reset(Pose2D(origin[0] + x, origin[1] + y, yaw, origin[2] + lane.start_h), SEED)
    start = carrier.stats["path_m"]
    endings = []
    for kind, value in lane.script:
        report = sim.walk(value) if kind == WALK else sim.turn(value)
        endings.append(report.ending)
    carrier.sink = logged
    executed = carrier.stats["path_m"] - start
    end_h = carrier.pose.h - origin[2]
    reason = refused[-1]["reason"] if refused else None
    colliders = refused[-1].get("colliders") if refused else None
    ok = (reason == lane.reason and lane.walked_m.holds(executed) and lane.end_h.holds(end_h)
          and all(e == "done" for e in endings[:-1]) and endings[-1] == ("blocked" if lane.reason else "done"))
    return Row(lane.name, lane.what, sum(v for k, v in lane.script if k == WALK), round(executed, 3),
               round(end_h, 3) + 0.0, tuple(endings), reason, colliders[0] if colliders else None, ok)


def run_cpu(params: CarrierParams, only: Optional[Sequence[str]] = None) -> List[Row]:
    """The course on the CPU box world: each lane in a world of its own."""
    from ..backend_sim import BackendSim
    from .cpu_backend import CpuCarrierBackend
    rows = []
    for lane in lanes(params):
        if only and lane.name not in only:
            continue
        backend = CpuCarrierBackend(BoxWorld(list(lane.solids), ground_z0=None), params)
        sim = BackendSim(backend, sim_config())
        rows.append(walk_lane(sim, backend.carrier, lane))
        sim.close()
    return rows


# --------------------------------------------------------------------------------------------- in Isaac Sim
def _author_solid(stage, path: str, solid: Solid, origin: Sequence[float], flipped: bool) -> None:
    """A solid as the stage's colliders are: a box of six quads facing outward, or a sheet of one quad facing up its
    axis of no thickness; ``flipped``, the other way."""
    from .isaac_backend import BOX_FACES, author_mesh
    points = solid.corners() + np.array(origin)
    faces = BOX_FACES
    if 0.0 in solid.half:
        quad = BOX_FACES[2 * solid.half.index(0.0) + 1]
        points, faces = [points[i] for i in quad], [(0, 1, 2, 3)]
    author_mesh(stage, path, points, [tuple(reversed(f)) for f in faces] if flipped else faces)


def lane_origin(index: int) -> Tuple[float, float, float]:
    return (ISAAC_ORIGIN[0], ISAAC_ORIGIN[1] + index * LANE_PITCH_M, ISAAC_ORIGIN[2])


def run_isaac(params: CarrierParams, area_manifest: str, only: Optional[Sequence[str]] = None) -> List[Row]:
    """The course in Isaac Sim, every lane on the area's stage, far above it, through the point's own backend."""
    from ..backend_sim import BackendSim
    from .isaac_backend import IsaacCarrierBackend
    course = lanes(params)
    config = sim_config()

    class CourseBackend(IsaacCarrierBackend):
        """The point's backend with the course's meshes authored before physics starts, as every physics edit is, and
        before it looks for paint."""

        def _author_robot(self, stage) -> None:
            for k, lane in enumerate(course):
                for solid in lane.solids:
                    _author_solid(stage, f"{COURSE_PRIM}/lane{k}/{solid.name}", solid, lane_origin(k),
                                  solid.name in lane.flipped)
            super()._author_robot(stage)

    backend = CourseBackend(carrier=params, log_path=None, area_manifest=area_manifest, cameras=config.cameras)
    sim = BackendSim(backend, config)
    rows = []
    for k, lane in enumerate(course):
        if not only or lane.name in only:
            rows.append(walk_lane(sim, backend.carrier, lane, lane_origin(k)))
    return rows


def table(rows: Sequence[Row]) -> str:
    """The course's result, one line per lane."""
    width = max(len(row.lane) for row in rows)
    lines = [f"{'lane':<{width}}  requested  executed    end h  ending   refused because (of)  as expected"]
    for row in rows:
        why = "-" if row.reason is None else f"{row.reason} ({row.collider or 'nothing'})"
        lines.append(f"{row.lane:<{width}}  {row.requested_m:7.2f} m {row.executed_m:7.2f} m {row.end_h:+7.2f} m  "
                     f"{row.endings[-1]:<7}  {why:<20}  {'yes' if row.ok else 'NO'}")
    lines.append(f"{sum(row.ok for row in rows)} of {len(rows)} lanes as expected")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mapnav_eval.sim.carrier.course",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--body-config", help="a carrier configuration (default: point-carrier.json)")
    parser.add_argument("--isaac", action="store_true", help="in Isaac Sim, on the stage of --area-manifest")
    parser.add_argument("--area-manifest", help="the area's transplant_manifest.json (with --isaac)")
    parser.add_argument("--lane", action="append", help="only this lane (repeatable)")
    args = parser.parse_args(argv)
    from .config import DEFAULT_CONFIG, load_config
    params = load_config(args.body_config or DEFAULT_CONFIG)["params"]
    if not args.isaac:
        rows = run_cpu(params, args.lane)
        print(table(rows))
        return 0 if all(row.ok for row in rows) else 1
    if not args.area_manifest:
        parser.error("--isaac needs --area-manifest")
    import os
    from ..gpu import server_lock
    server_lock("isaac", info={"what": "the point's terrain course (no model)"})
    rows = run_isaac(params, args.area_manifest, args.lane)
    print(table(rows), flush=True)
    os._exit(0 if all(row.ok for row in rows) else 1)     # as the server ends: Kit's shutdown hangs on a live stage


if __name__ == "__main__":
    sys.exit(main())
