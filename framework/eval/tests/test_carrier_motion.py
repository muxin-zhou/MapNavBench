"""The point carrier's motion core (``sim/carrier/carrier.py``) on CPU box worlds and through its CPU backend: an
upright capsule whose every increment is swept and landed, which walks ground and refuses solids, gaps and drops, and
the same velocity response as every run before it. The classes of ground, lane by lane: ``test_carrier_course.py``. No
Isaac, no GPU."""
import dataclasses
import json
import math

import pytest

from mapnav_eval.sim.carrier.boxworld import BoxWorld, Hole, Solid
from mapnav_eval.sim.carrier.carrier import EXCESSIVE_DROP, LOW_CEILING, NO_SUPPORT, OBSTACLE, TOO_STEEP, Carrier, \
    CarrierError, CarrierParams, Pose
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
from mapnav_eval.sim.carrier.evallog import EvalLog

PARAMS = load_config(DEFAULT_CONFIG)["params"]
DT = 0.02
TOUCH = PARAMS.radius_m + PARAMS.clearance_m                    # how near its axis comes to a wall
WALL = Solid("wall", (1.0, 0.0, 1.0), (0.05, 3.0, 1.0))         # 10 cm thick, 2 m high, near face at x = 0.95
KERB = Solid("kerb", (2.0, 0.0, 0.075), (1.0, 3.0, 0.075))      # top at 0.15 m, from x = 1 to x = 3


class Recording:
    """A world that records its queries."""

    def __init__(self, inner):
        self.inner, self.rays, self.sweeps, self.overlaps = inner, [], [], []

    def ray_down(self, x, y, z_from, length):
        self.rays.append((x, y, z_from, length))
        return self.inner.ray_down(x, y, z_from, length)

    def sweep_sphere(self, center, radius, direction, distance):
        self.sweeps.append((tuple(center), radius, tuple(direction), distance))
        return self.inner.sweep_sphere(center, radius, direction, distance)

    def overlap_sphere(self, center, radius):
        self.overlaps.append((tuple(center), radius))
        return self.inner.overlap_sphere(center, radius)


def _carrier(*solids, holes=(), x=0.0, y=0.0, yaw=0.0, z=0.0, params=PARAMS, sink=None):
    c = Carrier(params, BoxWorld(list(solids), holes=list(holes)), sink=sink)
    c.place(x, y, yaw, z)
    return c


def _walk(carrier, seconds, vx=0.5, vy=0.0, wz=0.0):
    rows = [carrier.step(vx, vy, wz, DT) for _ in range(int(round(seconds / DT)))]
    return carrier.pose, rows


# ----------------------------------------------------------------------------------------------- solids stop it
def test_a_wall_stops_the_point_at_its_body_and_keeps_it_there():
    c = _carrier(WALL)
    pose, rows = _walk(c, 6.0)
    near = WALL.center[0] - WALL.half[0]
    assert near - TOUCH - 0.5 * DT - 1e-9 <= pose.x <= near - TOUCH
    refused = [r for r in rows if not r["moved"]]
    assert refused and {r["reason"] for r in refused} == {OBSTACLE} and refused[0]["colliders"] == ["wall"]
    assert refused[0]["executed"] == {"dx_m": 0.0, "dy_m": 0.0, "dyaw_rad": 0.0}
    assert refused[0]["requested"]["dx_m"] > 0.0 and refused[0]["command"] == [0.5, 0.0, 0.0]
    assert c.stats["refused"][OBSTACLE] == len(refused) and c.stats["moved"] == len(rows) - len(refused)
    assert not c.overlaps_at(pose.x, pose.y, pose.h)


def test_a_refusal_says_why_for_one_step_and_stops_the_walking_velocity():
    c = _carrier(WALL)
    while c.refusal is None:
        c.step(0.6, 0.0, 0.0, DT)
    assert c.refusal == {"reason": OBSTACLE, "colliders": ["wall"]} and c.v[0] == 0.0
    c.step(0.0, 0.0, 0.0, DT)
    assert c.refusal is None


def test_a_turn_next_to_a_wall_asks_the_scene_nothing_and_is_never_refused():
    world = Recording(BoxWorld([WALL]))
    c = Carrier(PARAMS, world)
    x = WALL.center[0] - WALL.half[0] - TOUCH + 0.005           # inside its clearance, not touching
    c.place(x, 0.0, 0.0, 0.0)
    asked = len(world.sweeps), len(world.rays), len(world.overlaps)
    rows = [c.step(0.0, 0.0, 1.0, DT) for _ in range(int(round(2 * math.pi / DT)))]
    assert all(r["moved"] and not r["reason"] for r in rows) and c.pose.yaw > 4.0
    assert c.pose.yaw == pytest.approx(sum(r["executed"]["dyaw_rad"] for r in rows))
    assert (c.pose.x, c.pose.y, c.pose.h) == (x, 0.0, c.pose.h)
    assert (len(world.sweeps), len(world.rays), len(world.overlaps)) == asked


def test_a_turn_commanded_with_a_refused_move_still_turns():
    c = _carrier(WALL)
    _walk(c, 6.0)
    pose, rows = _walk(c, 1.0, vx=0.5, wz=1.0)
    assert any(r["reason"] == OBSTACLE and r["moved"] for r in rows) and pose.yaw > 0.5


def test_a_start_inside_its_clearance_walks_away():
    x = WALL.center[0] - WALL.half[0] - TOUCH + 0.005
    c = _carrier(WALL, x=x, yaw=math.pi)
    pose, rows = _walk(c, 2.0)
    assert pose.x < x - 0.5 and not any(r["reason"] for r in rows)


def test_rising_ground_under_a_solid_stops_it_and_it_can_walk_away():
    """The solid lies parallel to the sideways sweep, which never sees it: the rise brings the top to it, and then the
    ramp meets the bottom, with no room to lift."""
    room = PARAMS.height_m + PARAMS.clearance_m + 0.03
    ramp = Solid("ramp", (4.0, 0.0, 0.0), (3.0, 3.0, 0.1), pitch_deg=3.0)
    truck = Solid("truck", (4.0, 0.0, room + 0.25), (4.0, 3.0, 0.25))
    c = _carrier(ramp, truck, x=1.2, z=ramp.ray_down(1.2, 0.0, 1.0)[0] * -1.0 + 1.0)
    while c.refusal is None and c.pose.x < 6.0:
        c.step(0.6, 0.0, 0.0, DT)
    assert c.refusal == {"reason": LOW_CEILING, "colliders": ["ramp"]} and c.pose.x < 6.0
    assert not c.overlaps_at(c.pose.x, c.pose.y, c.pose.h)
    stopped = c.pose
    for heading in (math.pi, math.pi / 2, -math.pi / 2):        # back, and across the slope
        c.restore(dataclasses.replace(stopped, yaw=heading))
        pose, rows = _walk(c, 1.0)
        assert math.hypot(pose.x - stopped.x, pose.y - stopped.y) > 0.3, heading
        assert not c.overlaps_at(pose.x, pose.y, pose.h)


def test_a_body_in_contact_leaves_what_it_touches_and_goes_no_deeper():
    """A sweep that starts in contact reads distance 0 whatever its way: the body must not stick there."""
    near = WALL.center[0] - WALL.half[0]
    x = near - PARAMS.radius_m + PARAMS.clearance_m / 2         # half its clearance into the wall
    c = _carrier(x=x - 1.0)
    c.restore(Pose(x, 0.0, 0.0, 0.0))
    c.world = BoxWorld([WALL])
    assert c.overlaps_at(x, 0.0, 0.0) == ["wall"]
    pose, rows = _walk(c, 1.0)                                  # into it: refused where it is
    assert pose.x == x and rows[0]["reason"] == OBSTACLE
    c.restore(Pose(x, 0.0, math.pi / 2, 0.0))                   # along it: free, and on its own level
    pose, rows = _walk(c, 1.0)
    assert pose.y > 0.3 and pose.x == x and pose.h == pytest.approx(0.0, abs=1e-6)
    assert not any(r["reason"] for r in rows)
    c.restore(Pose(x, 0.0, math.pi, 0.0))                       # away: free
    pose, rows = _walk(c, 1.0)
    assert pose.x < x - 0.3 and not c.overlaps_at(pose.x, pose.y, pose.h)


def test_a_body_deep_in_a_solid_stays_refused():
    near = WALL.center[0] - WALL.half[0]
    c = _carrier(x=near - 2.0)
    c.world = BoxWorld([WALL])
    c.restore(Pose(near, 0.0, 0.0, 0.0))
    pose, rows = _walk(c, 1.0)
    assert pose.x == near and all(r["reason"] for r in rows)


def test_a_wall_reads_as_an_obstacle_whichever_sphere_the_float_noise_puts_first():
    class Noisy:
        """A wall all three spheres meet at once, but for a thousandth of a millimetre."""

        def __init__(self):
            self.inner, self.count = BoxWorld([WALL]), 0

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def sweep_sphere(self, center, radius, direction, distance):
            hit = self.inner.sweep_sphere(center, radius, direction, distance)
            if hit is None or hit.collider != "wall":
                return hit
            self.count += 1
            return hit._replace(distance=max(0.0, hit.distance - 1e-6 * (self.count % 3)))
    c = Carrier(PARAMS, Noisy())
    c.place(0.0, 0.0, 0.0, 0.0)
    pose, rows = _walk(c, 6.0)
    assert {r["reason"] for r in rows if r["reason"]} == {OBSTACLE}


def test_a_long_step_is_validated_piece_by_piece():
    thin = Solid("sheet", (0.3, 0.0, 0.5), (0.001, 3.0, 0.5))
    c = _carrier(thin)
    rec = c.step(0.6, 0.0, 0.0, 2.0)                            # 2 s in one step: over 1 m, past the sheet
    assert rec["reason"] == OBSTACLE and rec["colliders"] == ["sheet"] and rec["moved"]
    assert 0.0 < c.pose.x <= 0.299 - TOUCH and rec["requested"]["dx_m"] > 1.0


def test_no_increment_is_longer_than_the_spacing():
    world = Recording(BoxWorld())
    c = Carrier(PARAMS, world)
    c.place(0.0, 0.0, 0.0, 0.0)
    world.sweeps.clear()
    rec = c.step(0.6, 0.0, 0.0, 2.0)
    sideways = [s for s in world.sweeps if s[2][2] == 0.0]
    increments = math.ceil(rec["requested"]["dx_m"] / PARAMS.sample_spacing_m)
    assert len(sideways) == 3 * increments                      # the body's three spheres, each increment
    assert max(s[3] for s in sideways) <= PARAMS.sample_spacing_m + PARAMS.clearance_m + 1e-9
    assert {round(s[0][2] - c.pose.h, 6) for s in sideways} == {round(z, 6) for z in c._spheres}


# ------------------------------------------------------------------------------------------------ it slides
def test_it_slides_along_what_it_meets_at_a_glancing_angle():
    wall = Solid("wall", (5.0, 1.0, 1.0), (6.0, 0.1, 1.0))      # along +x, near face at y = 0.9
    pose, rows = _walk(_carrier(wall, yaw=math.radians(20.0)), 6.0)
    touching = 0.9 - PARAMS.radius_m
    assert touching - PARAMS.clearance_m <= pose.y < touching and pose.x > 2.5 and not any(r["reason"] for r in rows)
    assert any(r["support"]["slid"] for r in rows if "support" in r)


def test_it_slides_along_a_face_seen_from_behind_whichever_way_its_normal_reads():
    wall = Solid("wall", (5.0, 1.0, 1.0), (6.0, 0.1, 1.0))

    class FromBehind(BoxWorld):
        def sweep_sphere(self, center, radius, direction, distance):
            hit = super().sweep_sphere(center, radius, direction, distance)
            return None if hit is None else hit._replace(normal=tuple(-n for n in hit.normal))
    c = Carrier(PARAMS, FromBehind([wall]))
    c.place(0.0, 0.0, math.radians(20.0), 0.0)
    pose, rows = _walk(c, 6.0)
    assert pose.x > 2.5 and pose.y < 0.9 - PARAMS.radius_m and not any(r["reason"] for r in rows)


def test_it_stops_at_what_it_meets_head_on_or_with_sliding_off():
    assert _walk(_carrier(WALL, yaw=math.radians(30.0)), 4.0)[1][-1]["reason"] == OBSTACLE    # 30 off the normal
    wall = Solid("wall", (5.0, 1.0, 1.0), (6.0, 0.1, 1.0))
    never = dataclasses.replace(PARAMS, slide_limit_deg=0.0)
    assert _walk(_carrier(wall, yaw=math.radians(20.0), params=never), 6.0)[1][-1]["reason"] == OBSTACLE


# --------------------------------------------------------------------------------------- it follows the surface
def test_the_point_rises_on_a_kerb_and_comes_down_off_it():
    c = _carrier(KERB)
    pose, _ = _walk(c, 4.0)                                     # 2 m: onto the kerb
    assert 1.0 < pose.x < 3.0 and pose.h == pytest.approx(0.15, abs=1e-6)
    pose, rows = _walk(c, 4.0)                                  # 4 m: off it
    assert pose.x > 3.0 and pose.h == pytest.approx(0.0, abs=1e-6) and not any(r["reason"] for r in rows)
    assert c.base_position(pose)[2] == pytest.approx(PARAMS.base_height_m)
    assert c.stats["lifted"] > 0


def test_a_flight_is_walked_a_tread_at_a_time_with_no_jump():
    rise, run = 0.17, 0.30
    flight = [Solid(f"tread{i}", (1.0 + (i + 0.5) * run, 0.0, (i + 1) * rise / 2), (run / 2, 3.0, (i + 1) * rise / 2))
              for i in range(8)]
    c = _carrier(*flight)
    before, biggest = c.pose.h, 0.0
    while c.pose.x < 1.0 + 7.5 * run:
        rec = c.step(0.6, 0.0, 0.0, DT)
        assert rec["moved"] and not rec["reason"] and not c.overlaps_at(c.pose.x, c.pose.y, c.pose.h)
        biggest, before = max(biggest, abs(c.pose.h - before)), c.pose.h
    assert c.pose.h == pytest.approx(8 * rise, abs=1e-6) and biggest < rise
    heights = {round(c.pose.h, 6)}
    while c.pose.x > 0.5:                                       # and back down the way it came
        c.step(-0.6, 0.0, 0.0, DT)
        heights.add(round(c.pose.h, 6))
    assert c.pose.h == pytest.approx(0.0, abs=1e-6) and c.refusal is None and len(heights) > 16


def test_the_point_is_level_on_any_ground():
    backend = CpuCarrierBackend(BoxWorld([KERB]), PARAMS)
    backend.reset(0.5, 0.0, 0.3, 0.0)
    backend.set_command(0.5, 0.0, 0.1)
    for _ in range(100):
        backend.step()
        st = backend.true_state()
        assert st.roll_deg == 0.0 and st.pitch_deg == 0.0
    assert backend.carrier.rotation(backend.carrier.pose)[2].tolist() == [0.0, 0.0, 1.0]


def test_a_riser_over_the_limit_is_an_obstacle_at_any_distance_and_under_it_is_not():
    """The limit does not depend on where the walk met the riser: every distance within one increment of it."""
    limit = PARAMS.max_step_up_m
    for offset in (0.0, 0.002, 0.004, 0.006, 0.008, 0.010):
        over = Solid("riser", (2.0, 0.0, (limit + 0.005) / 2), (1.0, 3.0, (limit + 0.005) / 2))
        pose, rows = _walk(_carrier(over, x=offset), 4.0, vx=0.6)
        assert pose.x < 1.0 and pose.h == pytest.approx(0.0, abs=1e-6) and rows[-1]["reason"] == OBSTACLE
        under = Solid("riser", (2.0, 0.0, (limit - 0.005) / 2), (1.0, 3.0, (limit - 0.005) / 2))
        pose, _ = _walk(_carrier(under, x=offset), 4.0, vx=0.6)
        assert pose.x > 1.0 and pose.h == pytest.approx(limit - 0.005, abs=1e-6)


def test_a_ceiling_limits_the_lift():
    """A kerb under a beam: the body fits under the beam on the floor and not on the kerb; a higher beam lets it up."""
    kerb = Solid("kerb", (3.0, 0.0, 0.075), (1.0, 3.0, 0.075))
    low = PARAMS.height_m + 0.05
    beam = Solid("beam", (2.0, 0.0, low + 0.5), (2.0, 3.0, 0.5))
    pose, rows = _walk(_carrier(kerb, beam), 6.0, vx=0.6)
    assert 1.5 < pose.x < 2.0 and rows[-1]["reason"] == LOW_CEILING and rows[-1]["colliders"] == ["kerb"]
    high = Solid("beam", (2.0, 0.0, low + 0.2 + 0.5), (2.0, 3.0, 0.5))
    pose, rows = _walk(_carrier(kerb, high), 6.0, vx=0.6)
    assert pose.x > 2.5 and pose.h == pytest.approx(0.15, abs=1e-6)


def test_a_surface_too_steep_is_climbed_only_a_step_and_left_again():
    steep = Solid("slope", (2.0, 0.0, 0.5), (2.0, 3.0, 0.1), pitch_deg=PARAMS.max_slope_deg + 10.0)
    c = _carrier(steep, x=-1.0)
    pose, rows = _walk(c, 12.0, vx=0.6)
    assert rows[-1]["reason"] == TOO_STEEP and rows[-1]["colliders"] == ["slope"]
    assert rows[-1]["slope_deg"] == pytest.approx(PARAMS.max_slope_deg + 10.0, abs=0.01)
    assert 0.0 < pose.h <= PARAMS.max_step_up_m + PARAMS.radius_m
    pose, rows = _walk(c, 12.0, vx=-0.6)                        # back the way it came, down to the floor
    assert pose.h == pytest.approx(0.0, abs=1e-6) and not any(r["reason"] for r in rows)


def test_a_shallow_slope_is_followed_with_its_own_walkable_height():
    gentle = Solid("slope", (3.0, 0.0, 0.0), (2.0, 3.0, 0.3), pitch_deg=10.0)
    c = _carrier(gentle, x=0.0)
    pose, rows = _walk(c, 6.0, vx=0.6)
    assert pose.h > 0.1 and c.walkable_h == pose.h and not any(r["reason"] for r in rows)
    assert any(r["support"].get("slope_deg", 0.0) == pytest.approx(10.0, abs=0.01) for r in rows if "support" in r)


# ------------------------------------------------------------------------------------------- gaps, drops, floors
def test_a_hole_with_no_floor_refuses_the_walk_at_its_rim():
    pose, rows = _walk(_carrier(holes=[Hole("pit", 1.0, 2.0, -3.0, 3.0)]), 6.0)
    assert 0.98 <= pose.x <= 1.0 and rows[-1]["reason"] == NO_SUPPORT and rows[-1]["colliders"] == []


def test_a_ledge_refuses_the_walk_and_names_the_drop():
    deck = Solid("deck", (0.0, 0.0, 1.75), (1.0, 3.0, 0.25))    # surface at 2.0, edge at x = 1
    pose, rows = _walk(_carrier(deck, z=2.0), 6.0)
    assert 0.98 <= pose.x <= 1.0 and pose.h == pytest.approx(2.0, abs=1e-6)
    assert rows[-1]["reason"] == EXCESSIVE_DROP and rows[-1]["colliders"] == ["terrain"]
    assert rows[-1]["drop_m"] == pytest.approx(2.0, abs=0.01)


def test_a_crack_the_body_spans_is_crossed_and_a_wider_one_is_not():
    near = Solid("near", (0.0, 0.0, -0.25), (1.0, 3.0, 0.25))
    world = lambda gap: BoxWorld([near, Solid("far", (2.0 + gap, 0.0, -0.25), (1.0, 3.0, 0.25))], ground_z0=None)
    for gap, reason in ((0.1, None), (2 * PARAMS.radius_m + 0.05, NO_SUPPORT)):
        c = Carrier(PARAMS, world(gap))
        c.place(0.0, 0.0, 0.0, 0.0)
        pose, rows = _walk(c, 4.0, vx=0.6)
        assert rows[-1]["reason"] == reason and (pose.x > 1.5 if reason is None else pose.x <= 1.0)


def test_it_keeps_to_its_floor_under_and_over_another():
    upper = Solid("upper", (4.0, 0.0, 2.0), (3.0, 3.0, 0.25))   # surface at 2.25, underside at 1.75
    pose, rows = _walk(_carrier(upper), 10.0, vx=0.6)           # under it
    assert pose.x > 5.0 and pose.h == pytest.approx(0.0, abs=1e-6) and not any(r["reason"] for r in rows)
    c = _carrier(upper, x=2.0, z=2.25)                          # on it: the ground lies beyond its window
    pose, rows = _walk(c, 10.0, vx=0.6)
    assert 6.9 < pose.x <= 7.0 and pose.h == pytest.approx(2.25, abs=1e-6)
    assert rows[-1]["reason"] == EXCESSIVE_DROP


def test_the_settling_sweep_goes_no_further_than_the_step_down():
    world = Recording(BoxWorld())
    c = Carrier(PARAMS, world)
    c.place(0.0, 0.0, 0.0, 0.0)
    world.sweeps.clear()
    c.step(0.6, 0.0, 0.0, DT)
    down = [s for s in world.sweeps if s[2] == (0.0, 0.0, -1.0)]
    assert len(down) == 1 and down[0][3] == pytest.approx(PARAMS.clearance_m + PARAMS.max_step_down_m, abs=1e-5)


# ----------------------------------------------------------------------------------------- the velocity response
def test_the_velocity_response_and_the_limits_are_those_of_every_run_before():
    c = _carrier()
    rows = [c.step(0.6, 0.0, 0.0, DT) for _ in range(5)]
    a, v, x = 1.0 - math.exp(-DT / 0.1), 0.0, 0.0
    for r in rows:
        v += a * (0.6 - v)
        x += v * DT
        assert r["executed"]["dx_m"] == pytest.approx(v * DT)
    assert c.pose.x == pytest.approx(x)
    fast = _carrier()
    _walk(fast, 3.0, vx=2.0, wz=5.0)
    assert math.hypot(*fast.v[:2]) == pytest.approx(0.6) and fast.v[2] == pytest.approx(1.0)
    still = _carrier()
    assert not still.step(0.0, 0.0, 0.0, DT)["moved"] and still.stats["idle"] == 1


def test_a_walk_takes_the_time_a_walk_took():
    """0.6 m/s through the 0.1 s first-order lag: 10 m takes 0.1 s more than at full speed from the first step."""
    c = _carrier()
    t = 0.0
    while c.pose.x < 10.0:
        c.step(0.6, 0.0, 0.0, DT)
        t += DT
    assert t == pytest.approx(10.0 / 0.6 + 0.1, abs=2 * DT)


# ------------------------------------------------------------------------------------- placement and parameters
def test_a_start_with_no_ground_or_inside_a_solid_is_refused():
    with pytest.raises(CarrierError, match="no ground under the start"):
        _carrier(holes=[Hole("pit", -1.0, 1.0, -1.0, 1.0)])
    with pytest.raises(CarrierError, match="overlaps the scene at the start") as refused:
        _carrier(Solid("post", (0.0, 0.0, 1.0), (0.2, 0.2, 1.0)), z=0.0)
    assert refused.value.info == {"colliders": ["post"]}
    near = WALL.center[0] - WALL.half[0]
    with pytest.raises(CarrierError, match="overlaps the scene at the start"):
        _carrier(WALL, x=near - PARAMS.radius_m + 0.01)
    with pytest.raises(CarrierError, match="overlaps the scene at the start") as refused:    # its foot alone is free
        _carrier(Solid("beam", (0.0, 0.0, 0.45), (0.5, 0.5, 0.1)), z=0.0)
    assert refused.value.info == {"colliders": ["beam"]}
    assert Carrier(PARAMS, BoxWorld()).pose is None
    with pytest.raises(RuntimeError, match="place the point first"):
        Carrier(PARAMS, BoxWorld()).step(0.1, 0.0, 0.0, DT)


@pytest.mark.parametrize("given", [0.15, 0.1, 0.0], ids=["on_it", "a_little_low", "at_its_foot"])
def test_a_start_settles_on_the_surface_at_or_just_above_its_height(given):
    c = _carrier(KERB, x=2.0, z=given)
    assert c.pose.h == pytest.approx(0.15, abs=1e-6)
    assert c.base_position(c.pose).tolist() == pytest.approx([2.0, 0.0, 0.15 + PARAMS.base_height_m])


def test_a_start_lands_on_its_surface_from_a_little_above():
    c = _carrier(z=0.05)
    assert c.pose.h == pytest.approx(0.0, abs=1e-6)


NUMBERS = {k: v for k, v in PARAMS.as_dict().items() if k != "source"}


@pytest.mark.parametrize("change, why", [
    (dict(x_min_m=-0.05), "unknown carrier parameters"),              # what the point gave up
    (dict(top_m=0.42), "unknown carrier parameters"),
    (dict(drop_limit_m=None), "unknown carrier parameters"),
    (dict(probe_rows=5), "unknown carrier parameters"),
    (dict(radius_m=0.0), "radius_m must be positive"),
    (dict(height_m=0.2), "height_m >= 2 x radius_m"),
    (dict(height_m=1.8, base_height_m=1.6), "three spheres cover a body of height_m <= 4 x radius_m"),
    (dict(base_height_m=0.0), "base_height_m must be positive"),
    (dict(base_height_m=0.5), "base_height_m must lie inside the body"),
    (dict(max_step_up_m=-0.1), "max_step_up_m must be positive"),
    (dict(max_step_down_m=-0.1), "max_step_down_m must be non-negative"),
    (dict(max_slope_deg=90.0), "max_slope_deg must lie between"),
    (dict(clearance_m=0.0), "clearance_m must be positive"),
    (dict(slide_limit_deg=90.0), "slide_limit_deg must lie"),
    (dict(sample_spacing_m=0.0), "sample_spacing_m must be positive"),
    (dict(max_speed_m_s=True), "must be a finite number"),
    (dict(clearance_m=PARAMS.radius_m), "clearance_m must be under radius_m"),
    (dict(source=1), "source must be a string"),
], ids=["x_min", "top", "drop_limit", "probes", "radius", "height", "too_tall", "base", "base_high", "step_up",
        "step_down", "slope", "clearance", "slide", "spacing", "boolean", "clearance_over_radius", "source"])
def test_parameters_that_cannot_describe_the_point_are_refused(change, why):
    with pytest.raises(ValueError, match=why):
        CarrierParams.from_dict({**NUMBERS, **change})


def test_the_shipped_parameters():
    """The capsule and its limits, chosen from the real stage (``source``), and the camera height, response and speeds
    of every point before it."""
    assert (PARAMS.radius_m, PARAMS.height_m, PARAMS.clearance_m) == (0.15, 0.45, 0.01)
    assert (PARAMS.max_step_up_m, PARAMS.max_step_down_m, PARAMS.max_slope_deg) == (0.35, 0.345, 50.0)
    assert (PARAMS.slide_limit_deg, PARAMS.sample_spacing_m) == (45.0, 0.02)
    assert (PARAMS.base_height_m, PARAMS.velocity_tau_s, PARAMS.max_speed_m_s, PARAMS.max_yaw_rate_rad_s) == (
        0.325, 0.1, 0.6, 1.0)
    assert PARAMS.source


# ------------------------------------------------------------------------------------- a step, walked both ways
def _crosses(rise, heading_deg, up):
    """Whether the point, starting 0.25 m from a straight step ``rise`` m high (``up``: at its foot; else at its top),
    at this heading off the step's normal, walks over it, unrefused, to the other height."""
    side, yaw = (-1.0, math.radians(heading_deg)) if up else (1.0, math.pi - math.radians(heading_deg))
    step = BoxWorld([Solid("low", (-5.0, 0.0, -0.5), (5.0, 60.0, 0.5)),
                     Solid("high", (5.0, 0.0, rise - 0.5), (5.0, 60.0, 0.5))], ground_z0=None)
    c = Carrier(PARAMS, step)
    c.place(side * 0.25, 0.0, yaw, 0.0 if up else rise)
    for _ in range(int(0.5 / math.cos(math.radians(heading_deg)) / (PARAMS.max_speed_m_s * DT)) + 30):
        c.step(PARAMS.max_speed_m_s, 0.0, 0.0, DT)
        if c.refusal is not None:
            return False
        if side * c.pose.x < -0.2:
            return c.pose.h == pytest.approx(rise if up else 0.0, abs=1e-3)
    return False


FINE_STEPS = [k / 10000 for k in (*range(300, 3300, 300), *range(3305, 3605, 10), *range(3700, 4600, 100))]


@pytest.mark.parametrize("heading_deg", [0.0, 35.0])
def test_what_it_walks_down_it_walks_back_up_and_the_other_way_round(heading_deg):
    """Depth by depth, a millimetre apart around the limits (one check, the landing's, decides a step both ways)."""
    down = {rise for rise in FINE_STEPS if _crosses(rise, heading_deg, up=False)}
    up = {rise for rise in FINE_STEPS if _crosses(rise, heading_deg, up=True)}
    assert down == up and max(down) == 0.3445


@pytest.mark.parametrize("heading_deg", [0.0, 30.0, 60.0, 80.0])
def test_the_highest_step_is_the_same_at_every_heading(heading_deg):
    for up in (True, False):
        assert _crosses(PARAMS.max_step_down_m - 0.001, heading_deg, up)
        assert not _crosses(PARAMS.max_step_down_m + 0.001, heading_deg, up)


@pytest.mark.parametrize("rise", [0.347, 0.3495])
def test_a_riser_just_over_the_step_down_stops_it_on_its_edge_and_it_walks_back(rise):
    """Under what ``max_step_up_m``'s lift reaches: it rises on the edge until the foot behind it is a step below."""
    step = BoxWorld([Solid("low", (-5.0, 0.0, -0.5), (5.0, 60.0, 0.5)),
                     Solid("high", (5.0, 0.0, rise - 0.5), (5.0, 60.0, 0.5))], ground_z0=None)
    c = Carrier(PARAMS, step)
    c.place(-0.3, 0.0, 0.0, 0.0)
    while c.refusal is None:
        c.step(0.6, 0.0, 0.0, DT)
    assert c.refusal["reason"] == EXCESSIVE_DROP and -0.05 < c.pose.x < 0.0
    assert PARAMS.max_step_down_m - 0.01 < c.pose.h <= PARAMS.max_step_down_m
    c.place(c.pose.x, 0.0, math.pi, c.pose.h)
    _, rows = _walk(c, 1.0)
    assert not any(row["reason"] for row in rows) and c.pose.h == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------------------------- the records
def test_the_log_keeps_requested_executed_support_and_every_refusal(tmp_path):
    log = EvalLog(str(tmp_path / "log.jsonl"), sample_s=0.0)
    c = Carrier(PARAMS, BoxWorld([KERB, Solid("wall", (2.0, 0.0, 1.0), (0.05, 3.0, 1.0))]), sink=log.carrier_record)
    log.pose_of = lambda: c.pose
    c.place(0.0, 0.0, 0.0, 0.0)
    _, rows = _walk(c, 6.0)
    log.close()
    logged = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert logged[0]["op"] == "place"
    moved = [r for r in logged if r["op"] == "step" and r["moved"]]
    assert moved and all(set(r["executed"]) == {"dx_m", "dy_m", "dyaw_rad"} and "requested" in r and "pose" in r
                         for r in moved)
    assert any(r["support"]["collider"] == "kerb" and r["support"]["h"] == pytest.approx(0.15, abs=1e-6) for r in moved)
    refused = [r for r in logged if r.get("reason")]
    assert len(refused) == c.stats["refused"][OBSTACLE] > 0 and refused[0]["colliders"] == ["wall"]
    assert all(not r["moved"] for r in refused)
    assert len(rows) >= len(logged) - 1


def test_a_sampled_log_drops_moved_steps_never_a_refusal(tmp_path):
    log = EvalLog(str(tmp_path / "log.jsonl"), sample_s=100.0)
    c = Carrier(PARAMS, BoxWorld([WALL]), sink=log.carrier_record)
    log.pose_of = lambda: c.pose
    c.place(0.0, 0.0, 0.0, 0.0)
    _, rows = _walk(c, 6.0)
    log.close()
    logged = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert sum(1 for r in logged if r.get("reason")) == sum(1 for r in rows if r["reason"]) > 1
    assert sum(1 for r in logged if r["op"] == "step" and not r.get("reason")) == 1


# --------------------------------------------------------------------------------------------- the CPU backend
def test_the_cpu_backend_snapshot_restores_the_pose():
    backend = CpuCarrierBackend(BoxWorld(), PARAMS)
    backend.reset(0.0, 0.0, 0.0, 0.0)
    backend.set_command(0.5, 0.0, 0.0)
    for _ in range(50):
        backend.step()
    snap = backend.snapshot()
    assert set(snap) == {"pose"} and set(snap["pose"]) == {"x", "y", "yaw", "h"}
    for _ in range(50):
        backend.step()
    moved = backend.carrier.pose
    backend.restore(snap)
    assert backend.carrier.pose.x == snap["pose"]["x"] < moved.x and (backend.carrier.v == 0.0).all()


def test_the_cpu_backend_reports_a_refusal_for_the_executor_and_its_cameras_rise_with_the_point():
    from mapnav_eval.sim.params import CameraConfig
    backend = CpuCarrierBackend(BoxWorld([KERB, Solid("wall", (2.6, 0.0, 1.0), (0.05, 3.0, 1.0))]), PARAMS)
    backend.configure_camera(CameraConfig(width=32, height=18))
    backend.reset(0.0, 0.0, 0.0, 0.0)
    backend.set_command(0.6, 0.0, 0.0)
    assert backend.move_refusal() is None
    while backend.move_refusal() is None:
        backend.step()
    assert backend.move_refusal()["reason"] == OBSTACLE and backend.carrier.pose.h == pytest.approx(0.15, abs=1e-6)
    assert backend._view.render_floor_z == pytest.approx(0.15, abs=1e-6)
    assert backend.true_state().z == pytest.approx(0.15 + PARAMS.base_height_m, abs=1e-6)
