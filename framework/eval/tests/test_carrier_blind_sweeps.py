"""The point carrier where PhysX's sphere sweep is blind. ``Gu::sweepSphereVSTri`` (GuSweepSphereTriangle.cpp) answers
"no hit" for a triangle with |det| < 1e-5, det = 2 * area * (direction . normal): a level sheet met edge on, and from
every side a triangle of under 5 mm2, as the furniture scans are made of. Its overlap query sees both. A body that
trusts the sweep walks into them and is then in contact whichever way it turns: on 34 of the 336 Table II runs it never
moved again. ``SheetWorld`` has that sweep, so these tests fail on a carrier that asks nothing else.

The last tests are on the other two ways it was held, found by replaying those runs in Isaac Sim: under a low ceiling
it refused every step that rose by a rounding error, for want of its whole clearance, and beside a chair's foot it had
to rise out of its clearance into the seat; and no walk may end where the way it came is shut. No Isaac, no GPU."""
import json
import math

import numpy as np
import pytest

from mapnav_eval.sim.carrier.carrier import Carrier, Pose, Surface, SweepHit
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config

PARAMS = load_config(DEFAULT_CONFIG)["params"]
DT = 0.02
LOCAL_EPSILON = 1e-5                    # GuSweepSphereTriangle.cpp


def _nearest(p, tris):
    """The nearest point of each triangle to p: inside it, else on one of its edges."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    best, way = None, None
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        t = np.clip(((p - u) * e).sum(1) / (e * e).sum(1), 0.0, 1.0)
        q = u + e * t[:, None]
        d = np.linalg.norm(q - p, axis=1)
        best, way = (q, d) if best is None else (np.where((d < way)[:, None], q, best), np.minimum(d, way))
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n, axis=1)[:, None]
    q = p - n * ((p - a) * n).sum(1)[:, None]
    inside = np.ones(len(tris), bool)
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(v - u, q - u) * n).sum(1) >= 0.0
    return np.where(inside[:, None], q, best)


class SheetWorld:
    """Triangles with PhysX's answers: an exact overlap, a ray that sees all, a sweep blind below LOCAL_EPSILON."""

    def __init__(self, **groups):
        self.names = np.array([n for n, g in groups.items() for _ in g])
        self.tris = np.array([t for g in groups.values() for t in g], float)
        a, b, c = self.tris[:, 0], self.tris[:, 1], self.tris[:, 2]
        self.cross = np.cross(b - a, c - a)
        self.low, self.high = self.tris.min(1), self.tris.max(1)

    def _near(self, low, high):
        return np.where(((self.low <= high) & (self.high >= low)).all(1))[0]

    def overlap_sphere(self, center, radius):
        p = np.asarray(center, float)
        k = self._near(p - radius, p + radius)
        return sorted(set(self.names[k[np.linalg.norm(_nearest(p, self.tris[k]) - p, axis=1) <= radius]]))

    def ray_down(self, x, y, z_from, length):
        best = None
        for i in self._near(np.array([x, y, z_from - length]), np.array([x, y, z_from])):
            n, a = self.cross[i], self.tris[i, 0]
            if abs(n[2]) < 1e-12:
                continue
            z = a[2] - ((x - a[0]) * n[0] + (y - a[1]) * n[1]) / n[2]
            q = np.array([x, y, z])
            if np.linalg.norm(_nearest(q, self.tris[i:i + 1])[0] - q) < 1e-9 and z <= z_from - 1e-3 and (
                    best is None or z > best.z):
                best = Surface(float(z), abs(float(n[2])) / float(np.linalg.norm(n)), str(self.names[i]))
        return best

    def sweep_sphere(self, center, radius, direction, distance):
        o, d = np.asarray(center, float), np.asarray(direction, float)
        names = self.overlap_sphere(o, radius)
        if names:
            return SweepHit(0.0, tuple(-d), names[0])
        end = o + d * distance
        k = self._near(np.minimum(o, end) - radius, np.maximum(o, end) + radius)
        k = k[np.abs(self.cross[k] @ d) >= LOCAL_EPSILON]       # the blind spot: every other triangle is not there
        if not len(k):
            return None
        tris, t = self.tris[k], 0.0
        while t <= distance:                                    # sphere tracing: as far as the nearest one allows
            p = o + d * t
            q = _nearest(p, tris)
            way = np.linalg.norm(q - p, axis=1)
            i = int(way.argmin())
            if way[i] - radius < 1e-6:
                return SweepHit(t, tuple((p - q[i]) / way[i]), str(self.names[k[i]]))
            t += way[i] - radius
        return None


def _sheet(x0, x1, y0, y1, z, cell):
    """A level sheet of square cells, two triangles each."""
    out = []
    for i in range(round((x1 - x0) / cell)):
        for j in range(round((y1 - y0) / cell)):
            x, y = x0 + i * cell, y0 + j * cell
            a, b, c, d = (x, y, z), (x + cell, y, z), (x + cell, y + cell, z), (x, y + cell, z)
            out += [(a, b, c), (a, c, d)]
    return out


def _upright(x, y0, y1, z0, z1, cell):
    """The same standing at x: a wall."""
    return [tuple((x, p[0], p[1]) for p in t) for t in _sheet(y0, y1, z0, z1, 0.0, cell)]


FLOOR = _sheet(-3, 3, -3, 3, 0.0, 1)


def _walk(world, pose, seconds, vx=0.6):
    """The carrier after a walk from pose, having checked that the smaller body is never inside the scene."""
    c = Carrier(PARAMS, world)
    c.restore(pose)
    for _ in range(round(seconds / DT)):
        c.step(vx, 0.0, 0.0, DT)
        p = c.pose
        for offset in c._spheres:
            assert not world.overlap_sphere((p.x, p.y, p.h + offset), PARAMS.radius_m - PARAMS.clearance_m - 1e-6)
        if c.refusal:
            break
    return c


def _ways_out(world, pose):
    """How many of twelve headings take the carrier over 5 cm away from pose."""
    ends = [_walk(world, Pose(pose.x, pose.y, math.radians(h), pose.h), 0.4).pose for h in range(0, 360, 30)]
    return sum(math.hypot(e.x - pose.x, e.y - pose.y) > 0.05 for e in ends)


@pytest.mark.parametrize("deg", (0, 40))
@pytest.mark.parametrize("phase_mm", (0, 4, 8))
@pytest.mark.parametrize("height", (0.15, 0.25, 0.28, 0.30, 0.33, 0.36, 0.40, 0.44))
def test_a_level_sheet_met_edge_on_never_holds_the_body(height, phase_mm, deg):
    """The ground overlay of BUDAPEST_1: flat 1 m tiles at their own heights, no risers between them."""
    world = SheetWorld(road=FLOOR, tile=_sheet(1, 3, -3, 3, height, 1))
    c = _walk(world, Pose(0.3 + phase_mm / 1000, 0.37, math.radians(deg), 0.0), 2.4)
    assert _ways_out(world, c.pose) >= 5
    if height <= 0.33:
        assert c.refusal is None and c.pose.h == pytest.approx(height, abs=0.01)
    if height > PARAMS.max_step_up_m:
        assert c.refusal["colliders"] == ["tile"] and c.pose.x < 1.0 and c.pose.h == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("phase_mm", (0, 4, 8))
def test_a_surface_of_tiny_triangles_stops_the_body_and_lets_it_go(phase_mm):
    """The hospital's scanned furniture: three triangles in four near its traps are under 5 mm2."""
    cell = 0.003
    assert cell * cell < LOCAL_EPSILON
    world = SheetWorld(floor=FLOOR, chair=_upright(1.0, -0.1, 0.1, 0.0, 0.5, cell))
    c = _walk(world, Pose(0.7 + phase_mm / 1000, 0.0, 0.0, 0.0), 1.0)
    assert c.refusal["colliders"] == ["chair"]
    assert 1.0 - PARAMS.radius_m - 0.03 < c.pose.x < 1.0 - PARAMS.radius_m + PARAMS.clearance_m
    assert _ways_out(world, c.pose) >= 5


@pytest.mark.parametrize("height", (0.15, 0.25, 0.30, 0.33))
def test_a_thin_shelf_of_tiny_triangles_is_walked_up_like_any_other(height):
    """The sweep down onto it is longer than the sphere is wide: a look at its end alone finds the floor under it."""
    world = SheetWorld(floor=FLOOR, shelf=_sheet(1.0, 1.3, -0.18, 0.18, height, 0.003))
    c = _walk(world, Pose(0.7, 0.0, 0.0, 0.0), 0.9)
    assert c.refusal is None and c.pose.x > 1.1 and c.pose.h == pytest.approx(height, abs=0.01)


@pytest.mark.parametrize("below", (0.25, 0.32, 0.50))
def test_thin_ground_of_tiny_triangles_is_not_fallen_through_to_a_floor_below(below):
    world = SheetWorld(here=_sheet(-3, 1, -3, 3, 0.0, 1), thin=_sheet(1.0, 1.3, -0.18, 0.18, 0.0, 0.003),
                       under=_sheet(-3, 3, -3, 3, -below, 1))
    c = _walk(world, Pose(0.7, 0.0, 0.0, 0.0), 0.9)
    assert c.refusal is None and c.pose.x > 1.1 and c.pose.h == pytest.approx(0.0, abs=0.01)


def test_a_start_on_thin_ground_of_tiny_triangles_stands_on_it():
    world = SheetWorld(thin=_sheet(-0.18, 0.18, -0.18, 0.18, 0.0, 0.003), under=_sheet(-3, 3, -3, 3, -0.3, 1))
    c = Carrier(PARAMS, world)
    c.place(0.0, 0.0, 0.0, 0.0)
    assert c.pose.h == pytest.approx(0.0, abs=0.01)


def test_what_lies_behind_a_thing_does_not_lend_it_its_normal():
    """A post the sweep does not see, 1 cm before a slanting wall it sees: the wall's normal would turn it aside."""
    class PostBeforeWall:
        wall = (-0.5, math.sqrt(0.75), 0.0)

        def sweep_sphere(self, center, radius, direction, distance):
            return SweepHit(0.02, self.wall, "wall") if distance >= 0.02 else None

        def overlap_sphere(self, center, radius):
            return ["post"] if center[0] > 0.01 else []

    hit = Carrier(PARAMS, PostBeforeWall())._contact((0.0, 0.0, 0.16), PARAMS.radius_m, (1.0, 0.0, 0.0), 0.03)
    assert hit.collider == "post" and hit.normal == (-1.0, 0.0, 0.0) and 0.008 < hit.distance <= 0.01


def test_the_recorded_parameters_are_the_ones_these_heights_were_chosen_for():
    given = json.loads(DEFAULT_CONFIG.read_text())["params"]
    assert (given["radius_m"], given["height_m"], given["max_step_up_m"]) == (0.15, 0.45, 0.35)


# --------------------------------------------------------------------------------- low ceilings, and the way it came
TOP = PARAMS.clearance_m + PARAMS.height_m               # the body's top over the surface it stands on


def _quad(x0, x1, y0, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [(a, b, c), (a, c, d)]


@pytest.mark.parametrize("gap_mm", (0.5, 2, 5, 9))
def test_a_ceiling_nearer_than_its_clearance_over_level_ground_never_holds_it(gap_mm):
    """Under a parked car: the road's height differs by the rounding of a float a few hundred metres out."""
    rng = np.random.default_rng(1)
    road = [t for i in range(-30, 30) for j in range(-30, 30)
            for t in _quad(i / 20, (i + 1) / 20, j / 20, (j + 1) / 20, float(rng.choice([0.0, 1.5e-5, 3e-5])))]
    world = SheetWorld(road=road, car=_quad(-1.2, 1.2, -1.2, 1.2, TOP + 3e-5 + gap_mm / 1000))
    assert _ways_out(world, Pose(0.0, 0.0, 0.0, 0.0)) == 12


@pytest.mark.parametrize("seat_mm", (3, 6, 13, 20))
def test_beside_a_chairs_foot_and_under_its_seat_only_the_foot_stops_it(seat_mm):
    """The foot's edge is inside the body's clearance, under its side: to clear it the body would rise into the seat."""
    foot = _sheet(0.10, 0.13, -0.015, 0.015, 0.05, 0.003) + _upright(0.10, -0.015, 0.015, 0.0, 0.05, 0.005)
    world = SheetWorld(floor=FLOOR, chair=foot + _quad(-0.5, 0.5, -0.5, 0.5, TOP + seat_mm / 1000))
    bottom = (0.0, 0.0, PARAMS.clearance_m + PARAMS.radius_m)
    assert world.overlap_sphere(bottom, PARAMS.radius_m) and not world.overlap_sphere(bottom, PARAMS.radius_m - 0.01)
    assert _ways_out(world, Pose(0.0, 0.0, 0.0, 0.0)) == 9
    assert _walk(world, Pose(0.0, 0.0, 0.0, 0.0), 0.4).pose.x < 0.05


def _loft(seed):
    """Small steps under small drops of the ceiling, with room for the body only here and there."""
    rng, n, floor, roof = np.random.default_rng(seed), 0.15, [], []
    for i in range(-8, 8):
        for j in range(-8, 8):
            tile = i * n, (i + 1) * n, j * n, (j + 1) * n
            floor += _quad(*tile, float(rng.uniform(0.0, 0.02)))
            if max(abs(i + 0.5), abs(j + 0.5)) > 2:
                roof += _quad(*tile, TOP + float(rng.uniform(0.0, 0.05)))
    return SheetWorld(floor=floor, roof=roof)


def _wander(world, seed, ticks=150):
    """A carrier that turns at random wherever it is stopped, and the positions it took."""
    c, rng = Carrier(PARAMS, world), np.random.default_rng(seed)
    c.restore(Pose(0.0, 0.0, float(rng.uniform(-math.pi, math.pi)), 0.03))
    own = [c.pose]
    for _ in range(ticks):
        c.step(0.6, 0.0, 0.0, DT)
        own.append(c.pose)
        if c.refusal:
            c.pose = Pose(c.pose.x, c.pose.y, float(rng.uniform(-math.pi, math.pi)), c.pose.h)
        if max(abs(c.pose.x), abs(c.pose.y)) > 1.0:
            break
    return c, own


def _walk_back(c, own):
    """Walks it back along ``own``, its own positions from its start on, each time towards the next that is under 2 cm
    away. True when it is back at the first."""
    def way(q):
        return math.hypot(q.x - c.pose.x, q.y - c.pose.y)

    i = len(own) - 1
    for _ in range(4 * len(own)):
        while i > 0 and way(own[i - 1]) <= PARAMS.sample_spacing_m:
            i -= 1
        if i == 0 and way(own[0]) < 1e-3:
            return True
        c.pose = Pose(c.pose.x, c.pose.y, math.atan2(own[i].y - c.pose.y, own[i].x - c.pose.x), c.pose.h)
        c.v[:] = min(0.6, way(own[i]) / DT), 0.0, 0.0
        c.step(c.v[0], 0.0, 0.0, DT)
        if c.refusal:
            return False
    return False


@pytest.mark.parametrize("seed", (0, 1, 2, 3, 15, 16))
def test_any_walk_can_be_taken_back(seed):
    """Down a small step into a lower place, and back: refused for want of room to lift over it."""
    world = _loft(seed)
    for k in range(3):
        c, own = _wander(world, 10 * seed + k)
        assert _walk_back(c, own), (seed, k)


def test_it_does_not_go_back_through_what_stands_there_by_now():
    """A door shuts behind it, then one that cuts into it: it stops at the first with its clearance at most in the door,
    and stays where it is for the second."""
    c = _walk(SheetWorld(floor=FLOOR), Pose(0.0, 0.0, 0.0, 0.0), 1.0)
    for behind, moved in ((PARAMS.radius_m + 0.05, 0.06), (PARAMS.radius_m - 0.009, 0.0)):
        stood = c.pose
        c.world = SheetWorld(floor=FLOOR, door=_upright(stood.x - behind, -1, 1, 0.0, 1.0, 0.5))
        c.pose = Pose(stood.x, stood.y, math.pi, stood.h)
        for _ in range(50):
            c.step(0.6, 0.0, 0.0, DT)
            assert not c._inside(c.pose.x, c.pose.y, c.pose.h)
        assert c.refusal["colliders"] == ["door"] and stood.x - c.pose.x <= moved + 1e-3


def test_on_open_ground_and_along_walls_it_needs_no_way_back():
    world = SheetWorld(floor=FLOOR, wall=_upright(1.0, -3, 3, 0.0, 3.0, 1))
    for deg in range(0, 360, 15):
        c = Carrier(PARAMS, world)
        c.restore(Pose(0.4, 0.0, math.radians(deg), 0.0))
        for turn in (0.0, math.pi, math.pi / 2):
            c.pose = Pose(c.pose.x, c.pose.y, math.radians(deg) + turn, c.pose.h)
            for _ in range(60):
                c.step(0.6, 0.0, 0.0, DT)
        assert c.stats["back"] == 0
