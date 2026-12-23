"""Perception's terrain eligibility under a declared robot capability (offline).

Depth is rendered analytically for the unchanged native camera rig and the semantic records are deterministic
stand-ins. These tests establish implementation contracts, not the robot's real stepping ability.
"""
from dataclasses import replace
import math

import pytest

from analytic_depth import DECLARED_ROBOT, depth_frames, render_rig
from mapnav_toolkit.perception import CalibratedDepthProvider, DepthFrame, RobotGeometry
from mapnav_toolkit.robot import RobotCapability
from mapnav_toolkit.runtime import ContractError
from mapnav_toolkit.semantics import (CorridorGround, DetectedObject, FrameBinding, GroundComposition,
                                      LocalSemantics)

# Illustrative test-only values, not measured on any robot: a body band above
# the step limits (as a legged robot's ground clearance is) and a foot window.
TERRAIN_ROBOT = DECLARED_ROBOT | {"ground_clearance_m": 0.24, "foot_length_m": 0.06}
CAPABILITY = RobotCapability(max_step_up_m=0.15, max_step_down_m=0.16, body_length_m=0.8, body_width_m=0.4,
                             semantic_blocking={"water": ("lake-label",)}, source="test-only illustrative values")
GEOMETRY = RobotGeometry(**TERRAIN_ROBOT)


def provider(capability=CAPABILITY):
    return CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit", capability=capability)


def step_frames(height, edge_m=1.5):
    """Flat ground with a level change of ``height`` beginning ``edge_m`` ahead."""
    return depth_frames(render_rig(boxes=[(edge_m, 30, -30, 30, -1, height)]))


def assessment(perception, bearing, distance):
    return next(row for row in perception.assessments if (row.bearing_deg, row.distance_m) == (bearing, distance))


def semantic_record(observation_id, analysis, *, label="unknown", veto=False, objects=()):
    frames = tuple(FrameBinding(f.camera_id, f.t_s, "c" * 64, f.sha256) for f in analysis.frames)
    corridors = tuple(CorridorGround(c.bearing_deg, c.distance_m,
                                     GroundComposition(g.sample_count, **{label: g.sample_count}),
                                     (("water", 1),) if veto else ())
                      for c, g in zip(analysis.corridors, analysis.ground))
    return LocalSemantics(observation_id, frames, corridors,
                          GroundComposition(analysis.underfoot.sample_count, unknown=analysis.underfoot.sample_count),
                          tuple(objects), "e" * 64)


# -- terrain evidence ----------------------------------------------------------------


@pytest.mark.parametrize("height, traversable", [(0.10, True), (0.20, False)])
def test_level_change_within_capability_is_a_step_and_beyond_it_is_not(height, traversable):
    perception = provider().perception(provider().analyze("step", step_frames(height)))
    over_step = assessment(perception, 0, 2.0)
    assert over_step.max_rise_m == pytest.approx(height, abs=0.02)
    assert over_step.geometry_traversable is traversable and over_step.eligible is traversable
    assert over_step.terrain == ("step_within_capability" if traversable else "rise_beyond_capability")
    offered = {(c.bearing_deg, c.distance_m) for c in perception.candidates if c.kind == "move"}
    assert ((0, 2.0) in offered) is traversable
    # Moves that end before the level change stay eligible either way.
    assert (0, 1.0) in offered and assessment(perception, 0, 1.0).terrain == "level"
    # The step is an executive-side record: the corridor Jev reads keeps its fields.
    move = next(c for c in perception.candidates if c.kind == "move" and (c.bearing_deg, c.distance_m) == (0, 1.0))
    assert move.terrain.eligible and move.terrain.distance_to_step_m is None


def test_tilted_ground_plane_keeps_ground_observed():
    """IMU pitch 4 deg over ground parallel to the body: a slope in the levelled frame."""
    level = depth_frames(render_rig())
    for pitch in (4.0, -4.0):
        tilted = tuple(DepthFrame(f.camera_id, f.calibration, f.depth_f32, (0.0, pitch), f.t_s) for f in level)
        legacy = CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit").analyze("old", tilted)
        local = provider().analyze("new", tilted)
        reference = provider().analyze("flat", level)
        for old, new, flat in zip(legacy.corridors, local.corridors, reference.corridors):
            if new.bearing_deg != 0 or new.distance_m < 1.0:
                continue
            # The levelled support plane loses the sloped ground; the local plane keeps it.
            assert old.ground_observed_count <= 0.05 * flat.ground_observed_count
            assert new.ground_observed_count >= 0.9 * flat.ground_observed_count > 0
            assert new.status == "measured_clear"
        plane = next(row for row in local.terrain if row.bearing_deg == 0).plane
        assert math.degrees(math.atan(abs(plane[0]))) == pytest.approx(4.0, abs=0.3)


def test_unknown_semantics_keep_a_clear_candidate_and_structure_labels_never_veto_a_step():
    analysis = provider().analyze("unknown", depth_frames(render_rig()))
    perception = provider().perception(analysis, semantic_record("unknown", analysis))
    move = next(c for c in perception.candidates if c.kind == "move" and (c.bearing_deg, c.distance_m) == (0, 1.0))
    assert move.ground.unknown == move.ground.sample_count and move.terrain.eligible
    barrier = DetectedObject("barrier", 0.9, analysis.frames[0].camera_id, analysis.frames[0].t_s, 0.0, 1.6, 0.5, 30)
    stepped = provider().analyze("structure", step_frames(0.12))
    labelled = provider().perception(stepped, semantic_record("structure", stepped, label="other_surface",
                                                              objects=(barrier,)))
    over_step = assessment(labelled, 0, 2.0)
    assert over_step.terrain == "step_within_capability" and over_step.eligible
    assert over_step.max_rise_m == pytest.approx(0.12, abs=0.02)


def test_water_label_vetoes_flat_ground_and_capability_requires_foot_length():
    analysis = provider().analyze("water", depth_frames(render_rig()))
    perception = provider().perception(analysis, semantic_record("water", analysis, veto=True))
    flat = assessment(perception, 0, 1.0)
    assert flat.geometry_traversable and not flat.eligible and flat.semantic_veto == ("water",)
    assert not [c for c in perception.candidates if c.kind == "move"]
    with pytest.raises(ContractError, match="foot_length_m"):
        CalibratedDepthProvider(RobotGeometry(**DECLARED_ROBOT), capability=CAPABILITY)


# -- executive rules over a narrow runner stand-in -----------------------------------


def continuous_provider():
    # A body that follows the ground: no whole-body crossing rules.
    return provider(replace(CAPABILITY, step_crossing="continuous"))


@pytest.mark.parametrize("height", [0.10, 0.20])
def test_a_continuous_carrier_keeps_the_same_terrain_eligibility(height):
    whole, cont = provider(), continuous_provider()
    a = whole.perception(whole.analyze("step", step_frames(height)))
    b = cont.perception(cont.analyze("step", step_frames(height)))
    assert [(r.bearing_deg, r.distance_m, r.terrain, r.eligible) for r in a.assessments] == \
        [(r.bearing_deg, r.distance_m, r.terrain, r.eligible) for r in b.assessments]
