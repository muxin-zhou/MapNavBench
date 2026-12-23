"""The point's terrain course (``sim/carrier/course.py``) on the CPU: every class of ground through the shared executor,
with the default parameters and with others, and its demonstration's command. No Isaac, no GPU."""
import dataclasses
import math

import pytest

from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.carrier import course
from mapnav_eval.sim.carrier.boxworld import BoxWorld
from mapnav_eval.sim.carrier.carrier import REFUSALS
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend

PARAMS = load_config(DEFAULT_CONFIG)["params"]
LANES = course.lanes(PARAMS)
CLASSES = {  # the classes of ground the owner's specification lists, and the lanes that hold each
    "flat ground": ["flat"],
    "wall blocking": ["wall", "wall_glancing", "start_at_wall", "railing"],
    "narrow passages": ["narrow_pass", "narrow_refused"],
    "ramps": ["ramp_up_gentle", "ramp_down_gentle", "ramp_up_steep", "ramp_down_steep", "ramp_up_limit",
              "ramp_down_limit",
              "ramp_too_steep"],
    "step ascent and descent": ["kerb_up", "kerb_down", "kerb_bevel", "low_bar", "riser_at_limit", "riser_over_limit",
                                "drop_at_limit", "drop_over_limit", "ledge_and_back", "riser_and_back"],
    "staircases": ["stairs_up", "stairs_down", "stairs_up_steep", "stairs_down_steep"],
    "stair landings": ["stairs_landing_up", "stairs_landing_down"],
    "low ceilings": ["low_ceiling_refused", "low_ceiling_pass", "wedge_gentle", "wedge_steep"],
    "meshes facing the wrong way": ["flipped_top", "flipped_floor", "flipped_wall"],
    "paint": ["paint_high", "paint_low", "sheet_upright", "decal_with_a_body"],
    "overlapping floors": ["floors_under", "floors_over", "floors_edge", "floors_close"],
    "gaps and drops": ["crack_bridged", "gap_refused", "gap_over_floor", "edge_of_the_world"],
}


@pytest.fixture(scope="module")
def rows():
    return {row.lane: row for row in course.run_cpu(PARAMS)}


def test_the_course_covers_every_class_of_ground_and_every_refusal():
    assert {name for names in CLASSES.values() for name in names} == {lane.name for lane in LANES}
    assert {lane.reason for lane in LANES} - {None} == set(REFUSALS)


@pytest.mark.parametrize("lane", LANES, ids=[lane.name for lane in LANES])
def test_a_lane_ends_as_it_expects(rows, lane):
    assert rows[lane.name].ok, rows[lane.name]


@pytest.mark.parametrize("changed", [
    {"radius_m": 0.25, "height_m": 0.6, "base_height_m": 0.4},
    {"radius_m": 0.08, "height_m": 0.3, "base_height_m": 0.25},
    {"max_step_up_m": 0.22, "max_step_down_m": 0.25},
    {"max_step_up_m": 0.6, "max_step_down_m": 0.8},
    {"max_slope_deg": 38.0},
    {"clearance_m": 0.03},
], ids=["wide", "narrow", "short_steps", "long_steps", "gentle_slopes", "more_clearance"])
def test_the_limits_are_parameters(changed):
    """Every lane's limit comes from the parameters."""
    wrong = [row for row in course.run_cpu(dataclasses.replace(PARAMS, **changed)) if not row.ok]
    assert not wrong, wrong


def test_paint_is_out_of_the_cpu_world_and_of_its_cameras_and_nothing_else_is():
    paint = next(lane for lane in LANES if lane.name == "paint_high")
    world = BoxWorld(list(paint.solids), ground_z0=None)
    assert [solid.name for solid in world.solids] == ["floor"]
    backend = CpuCarrierBackend(world, PARAMS)
    assert len(backend._view.world.boxes) == 1
    for name in ("sheet_upright", "decal_with_a_body"):
        lane = next(lane for lane in LANES if lane.name == name)
        assert len(BoxWorld(list(lane.solids), ground_z0=None).solids) == len(lane.solids)


def test_the_body_never_overlaps_a_solid_on_any_lane():
    """Checked apart from the sweeps: at every position of every lane, the whole capsule is free of its solids."""
    for lane in LANES:
        backend = CpuCarrierBackend(BoxWorld(list(lane.solids), ground_z0=None), PARAMS)
        sim = BackendSim(backend, course.sim_config())
        carrier = backend.carrier
        seen = []

        def sink(rec, carrier=carrier, seen=seen):
            if rec.get("op") == "step" and rec["moved"]:
                pose = carrier.pose
                seen.append((pose.x, carrier.overlaps_at(pose.x, pose.y, pose.h)))
        carrier.sink = sink
        course.walk_lane(sim, carrier, lane)
        assert seen and not [where for where in seen if where[1]], lane.name
        sim.close()


def test_a_walk_along_a_wall_is_not_straight_and_takes_longer():
    """The slide (owner's to decide after route C-3, O73): 20 m asked, 44 degrees to a long wall's plane, is 20 m along
    the heading: over 27 m along the wall, in 63 s against 34 s on open ground, and not blocked."""
    def walk(*solids, yaw):
        backend = CpuCarrierBackend(BoxWorld([course._deck("floor", -2, 60, y0=-60, y1=60), *solids], ground_z0=None),
                                    PARAMS)
        sim = BackendSim(backend, course.sim_config())
        sim.reset(Pose2D(0.0, 0.0, yaw, None), 0)
        report = sim.walk(20.0)
        pose = backend.carrier.pose
        sim.close()
        return report, pose
    report, pose = walk(course._block("wall", (-2, 1, 0), (60, 1.2, 3)), yaw=44.0)
    assert report.ending == "done" and report.sim_time_s == pytest.approx(63.0, abs=0.5)
    assert pose.x == pytest.approx(27.0, abs=0.1) and pose.y == pytest.approx(1 - 0.16, abs=0.01)
    report, pose = walk(yaw=44.0)
    assert report.ending == "done" and report.sim_time_s == pytest.approx(34.0, abs=0.5)
    assert pose.x == pytest.approx(20.0 * math.cos(math.radians(44.0)), abs=0.1)


def test_a_lane_that_is_not_as_expected_says_so():
    wrong = dataclasses.replace(LANES[0], end_h=course.Span(1.0, 2.0))
    backend = CpuCarrierBackend(BoxWorld(list(wrong.solids), ground_z0=None), PARAMS)
    assert not course.walk_lane(BackendSim(backend, course.sim_config()), backend.carrier, wrong).ok


def test_a_refused_walk_comes_back_blocked_through_the_executor_at_its_stop():
    wall = next(lane for lane in LANES if lane.name == "wall")
    backend = CpuCarrierBackend(BoxWorld(list(wall.solids), ground_z0=None), PARAMS)
    sim = BackendSim(backend, course.sim_config())
    row = course.walk_lane(sim, backend.carrier, wall)
    assert row.endings == ("blocked",) and row.reason == "obstacle" and row.collider == "wall"
    assert row.executed_m == pytest.approx(backend.carrier.stats["path_m"], abs=1e-3)


def test_the_demonstration_prints_the_table_and_says_how_it_went(capsys):
    assert course.main(["--lane", "flat", "--lane", "wall"]) == 0
    out = capsys.readouterr().out
    assert "requested" in out and "obstacle (wall)" in out and "2 of 2 lanes as expected" in out


def test_the_isaac_path_needs_a_manifest(capsys):
    with pytest.raises(SystemExit):
        course.main(["--isaac"])
