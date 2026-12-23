"""Measured obstacle evidence on calibrated rigs, from analytic depth; no simulator."""
from dataclasses import replace
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from analytic_depth import DECLARED_ROBOT, depth_frames, render_rig, small_config
from mapnav_toolkit.perception import (OBSTACLE_EVIDENCE_LIMIT, REFLEX_BOUNDARY, CalibratedDepthProvider,
    CorridorMeasurement, DepthFrame, DepthHarnessAdapter, LocalPerception, MotionCandidate,
    PerceptionCapabilityError, RobotGeometry, _FrameEvidence, load_sensory_provider, robot_geometry)
from mapnav_toolkit.runtime import CameraCalibration, ContractError, Ledger
from mapnav_toolkit.semantics import CorridorGround, DetectedObject, FrameBinding, GroundComposition, LocalSemantics


def provider(no_return="nothing_hit", **overrides):
    return CalibratedDepthProvider(RobotGeometry(**(DECLARED_ROBOT | overrides)), depth_no_return=no_return)


def corridors(perception):
    return {(c.bearing_deg, c.distance_m): c for c in perception.corridors}


def moves(perception):
    return {(c.bearing_deg, c.distance_m): c for c in perception.candidates if c.kind == "move"}


def test_unchanged_native_rig_and_production_defaults_measure_motion_on_open_ground():
    raw = render_rig()
    # The shared native rig, unchanged: four level 1280x720 HFOV-90 views.
    assert len(raw) == 4 and {(f.intrinsics.width, f.intrinsics.height) for f in raw} == {(1280, 720)}
    geometry = RobotGeometry(**DECLARED_ROBOT)
    assert geometry.bearings_deg == tuple(range(-150, 181, 30))
    assert geometry.distances_m == (0.5, 1.0, 2.0, 4.0)
    perception = CalibratedDepthProvider(geometry, depth_no_return="nothing_hit").measure("open", depth_frames(raw))
    rows = corridors(perception)
    assert all(row.status == "measured_clear" for row in perception.corridors)
    assert len(moves(perception)) == 48
    # The rig's near-body blind region stays unobserved and is reported.
    near, far = rows[(0, 0.5)], rows[(0, 4.0)]
    for row in (near, far):
        assert row.unobserved_count > 0 and row.unknown_count == 0
        assert row.free_count + row.unobserved_count == row.sample_count
    assert near.unobserved_fraction > far.unobserved_fraction > 0
    move = moves(perception)[(0, 4.0)]
    assert move.measured_free_fraction == pytest.approx(far.measured_free_fraction)
    assert move.unobserved_fraction == pytest.approx(far.unobserved_fraction)
    assert move.obstacle_ahead_m is None and move.ground is None
    assert perception.limitation == OBSTACLE_EVIDENCE_LIMIT
    assert perception.reflex_boundary == REFLEX_BOUNDARY
    assert perception.semantics is None
    assert perception.excluded_frames == 0


def test_robot_geometry_is_explicit_and_has_no_hardware_defaults():
    for missing in DECLARED_ROBOT:
        with pytest.raises(TypeError):
            RobotGeometry(**{key: value for key, value in DECLARED_ROBOT.items() if key != missing})
    with pytest.raises(ContractError, match="attitude_pivot_height_m"):
        robot_geometry(None)
    with pytest.raises(ContractError, match="invalid robot geometry"):
        robot_geometry({key: value for key, value in DECLARED_ROBOT.items() if key != "ground_clearance_m"})
    with pytest.raises(ContractError, match="below the body height"):
        RobotGeometry(**(DECLARED_ROBOT | {"ground_clearance_m": 0.5}))
    for name in ("footprint_radius_m", "body_height_m", "ground_clearance_m"):
        with pytest.raises(ContractError):
            RobotGeometry(**(DECLARED_ROBOT | {name: 0}))
    assert robot_geometry(dict(DECLARED_ROBOT)) == RobotGeometry(**DECLARED_ROBOT)


def test_no_return_is_free_only_when_declared_nothing_hit_and_the_ray_does_not_descend():
    frames = depth_frames(render_rig(config=small_config()))
    undeclared = provider("unknown").measure("undeclared", frames)
    assert not moves(undeclared)
    assert all(row.status == "unmeasured" and row.unknown_count > 0 for row in undeclared.corridors)
    # With finite returns everywhere both declarations measure the same space.
    enclosed = depth_frames(render_rig(config=small_config(), room_half_width_m=8))
    for no_return in ("unknown", "nothing_hit"):
        assert all(row.status == "measured_clear" for row in provider(no_return).measure("room", enclosed).corridors)
    # A descending ray without a return contradicts the ground it should meet.
    raw = render_rig(config=small_config())
    for frame in raw:
        frame.depth[:] = np.inf
    holes = provider("nothing_hit").measure("holes", depth_frames(raw))
    assert not moves(holes) and all(row.unknown_count > 0 for row in holes.corridors)
    with pytest.raises(ContractError, match="depth_no_return"):
        provider("assume_free")


@pytest.mark.parametrize("value", [np.nan, 0.0, -1.0])
def test_invalid_depth_never_becomes_free_space(value):
    raw = render_rig(config=small_config())
    for frame in raw:
        frame.depth[:] = value
    perception = provider().measure("invalid", depth_frames(raw))
    assert not moves(perception)
    assert all(row.free_count == 0 and row.status == "unmeasured" for row in perception.corridors)


def test_invalid_view_only_affects_corridors_whose_samples_it_covers():
    clear = corridors(provider().measure("valid", depth_frames(render_rig(config=small_config()))))
    raw = render_rig(config=small_config())
    left = next(frame for frame in raw if frame.camera_id.endswith("_b270"))
    left.depth[:] = np.nan  # the whole left view returns invalid depth
    rows = corridors(provider().measure("partial", depth_frames(raw)))
    for (bearing, distance), row in rows.items():
        if 0 < bearing < 180:  # rightward corridors never use the left view
            assert row == clear[(bearing, distance)] and row.status == "measured_clear"
        else:  # left view includes the flank of straight-ahead and straight-back corridors
            assert row.status == "unmeasured" and row.unknown_count > 0


def test_measured_obstacle_blocks_exactly_the_swept_corridors_it_occupies():
    box = (1.6, 1.9, -0.3, 0.3, 0.0, 0.8)
    perception = provider().measure("box", depth_frames(render_rig(config=small_config(), boxes=(box,))))
    rows, options = corridors(perception), moves(perception)
    for distance in (2.0, 4.0):
        assert rows[(0, distance)].status == "blocked"
        assert rows[(0, distance)].nearest_obstacle_m == pytest.approx(1.6, abs=0.03)
        assert (0, distance) not in options
    for distance in (0.5, 1.0):
        assert rows[(0, distance)].status == "measured_clear"
        assert options[(0, distance)].obstacle_ahead_m == pytest.approx(1.6, abs=0.03)
    assert rows[(-90, 4.0)].status == "measured_clear" and rows[(90, 4.0)].status == "measured_clear"


def test_obstacle_inside_the_start_disc_blocks_turning_but_not_straight_motion():
    pole = (-0.15, -0.05, -0.49, -0.45, 0.0, 0.6)  # beside the body, behind its centre
    perception = provider().measure("pole", depth_frames(render_rig(config=small_config(), boxes=(pole,))))
    rows = corridors(perception)
    for (bearing, distance), row in rows.items():
        if bearing == 0:
            assert row.obstacle_point_count == 0 and row.status != "blocked"
        else:
            assert row.status == "blocked"
        if bearing < 0:  # behind a left turn: an obstacle at the robot itself
            assert row.nearest_obstacle_m == 0
    assert all(option.bearing_deg == 0 for option in moves(perception).values())


def test_surfaces_below_the_body_band_are_reported_but_never_evaluated_as_passable():
    flat = provider().measure("flat", depth_frames(render_rig(config=small_config())))
    assert all(row.low_surface_point_count == 0 and row.below_plane_point_count == 0
               for row in flat.corridors)
    # A low surface under the body band is not a body obstacle; it is reported,
    # neither treated as step-over capability nor as certified terrain.
    relief = (1.2, 1.5, -3.0, 3.0, 0.0, 0.06)
    frames = depth_frames(render_rig(config=small_config(), boxes=(relief,)))
    low = provider().measure("relief", frames)
    ahead = corridors(low)[(0, 4.0)]
    assert ahead.status == "measured_clear" and ahead.obstacle_point_count == 0
    assert ahead.low_surface_point_count > 0 and ahead.below_plane_point_count == 0
    assert corridors(low)[(0, 0.5)].low_surface_point_count == 0
    assert low.limitation == OBSTACLE_EVIDENCE_LIMIT
    assert low.limitation.endswith("not_terrain_low_obstacle_or_blind_region_certification")
    # The same measured relief enters the body band of a robot declaring less clearance.
    assert corridors(provider(ground_clearance_m=0.03).measure("relief", frames))[(0, 4.0)].status == "blocked"
    # Body samples within the range margin of a measured low surface cannot be
    # confirmed free, so a relief just under the clearance leaves them unmeasured.
    closer = (1.2, 1.5, -3.0, 3.0, 0.0, 0.07)
    tight = provider().measure("tight", depth_frames(render_rig(config=small_config(), boxes=(closer,))))
    assert corridors(tight)[(0, 4.0)].status == "unmeasured" and (0, 4.0) not in moves(tight)
    # A step-down: the swept body band above it is measured clear, while the
    # surface below the support plane is counted and support beyond the edge
    # stays unobserved; nothing certifies that the robot can descend it.
    drop = provider().measure("drop", depth_frames(render_rig(config=small_config(), drop_off=(1.5, 0.2))))
    beyond, before = corridors(drop)[(0, 4.0)], corridors(drop)[(0, 0.5)]
    assert beyond.status == "measured_clear" and beyond.obstacle_point_count == 0
    assert beyond.below_plane_point_count > 0 and beyond.low_surface_point_count == 0
    assert beyond.ground_observed_count < corridors(flat)[(0, 4.0)].ground_observed_count
    assert before.below_plane_point_count == 0
    assert (0, 4.0) in moves(drop)
    # A deeper, farther drop is not even visible inside the corridor reach:
    # only the missing ground observation reports it. Blind terrain stays unknown.
    hidden = corridors(provider().measure("hidden", depth_frames(
        render_rig(config=small_config(), drop_off=(2.5, 0.5)))))[(0, 4.0)]
    assert hidden.status == "measured_clear" and hidden.below_plane_point_count == 0
    assert hidden.ground_observed_count < corridors(flat)[(0, 4.0)].ground_observed_count


def test_attitude_is_levelled_about_the_declared_pivot_with_the_harness_convention():
    attitude = (2.0, 6.0)  # roll, pitch nose-down
    raw = render_rig(config=small_config(), attitude=attitude)
    levelled = provider().measure("levelled", depth_frames(raw))
    assert all(row.status == "measured_clear" for row in levelled.corridors)
    assert corridors(levelled)[(0, 4.0)].ground_observed_count > 0
    # Ignoring the measured attitude misplaces the ground into the body band.
    unlevelled = provider().measure("unlevelled", tuple(replace(frame, attitude_rp_deg=(0.0, 0.0))
                                                       for frame in depth_frames(raw)))
    assert corridors(unlevelled)[(0, 4.0)].status == "blocked"
    # Beyond the sanity tilt bound a frame contributes no free evidence.
    steep = provider(maximum_tilt_deg=5).measure("steep", depth_frames(raw))
    assert steep.excluded_frames == 4 and not moves(steep)
    with pytest.raises(PerceptionCapabilityError, match="IMU"):
        provider().measure("none", tuple(replace(f, attitude_rp_deg=None) for f in depth_frames(raw)))


def tiny_calibration(width=9, height=9, *, focal=4.5):
    """A forward-looking test camera at the base origin, 1 m above the ground."""
    transform = ((0.0, 0.0, 1.0, 0.0), (-1.0, 0.0, 0.0, 0.0), (0.0, -1.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
    return CameraCalibration(width=width, height=height, fx=focal, fy=focal, cx=(width - 1) / 2,
                             cy=(height - 1) / 2, T_base_cam=transform, camera_height_m=1.0,
                             pitch_deg=0.0, yaw_offset_deg=0.0)


def evidence(depth, no_return="unknown", **overrides):
    calibration = tiny_calibration(depth.shape[1], depth.shape[0])
    frame = DepthFrame("tiny", calibration, depth.astype("<f4").tobytes(), (0.0, 0.0), 0.0)
    return _FrameEvidence(frame, RobotGeometry(**(DECLARED_ROBOT | overrides)), no_return)


def point_on_pixel(view, u, v, distance):
    """Base-frame point at Euclidean ``distance`` along the centre ray of pixel (u, v)."""
    ray = np.array([(u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0])
    optical = distance * ray / np.linalg.norm(ray)
    return (view.centre + view.rotation @ optical)[None, :]


def test_free_space_uses_euclidean_ray_range_not_optical_z():
    view = evidence(np.full((9, 9), 3.0))
    corner_range = 3.0 * math.sqrt(1 + (4 / 4.5) ** 2 * 2)
    assert view.range[8, 8] == pytest.approx(corner_range)
    bound = corner_range - 0.05 - 0.5 * (corner_range - view.range[7, 7])
    assert view.free(point_on_pixel(view, 8, 8, bound - 0.01))[1][0]
    assert not view.free(point_on_pixel(view, 8, 8, bound + 0.01))[1][0]
    assert not view.free(point_on_pixel(view, 8, 8, corner_range + 0.01))[1][0]
    # The optical-axis depth (3 m) understates the corner range; a sample just
    # beyond it but well in front of the wall is still demonstrably free.
    assert view.free(point_on_pixel(view, 8, 8, 3.2))[1][0]


def test_pixel_footprint_discounts_half_the_drop_to_a_nearer_neighbour():
    depth = np.full((9, 9), 3.0)
    depth[:, 4] = 1.0  # a thin near surface one pixel wide
    view = evidence(depth)
    allowance = 0.05 + 0.5 * (view.range[4, 5] - view.range[4, 4])
    beside = view.range[4, 5]
    assert view.free(point_on_pixel(view, 5, 4, beside - allowance - 0.01))[1][0]
    assert not view.free(point_on_pixel(view, 5, 4, beside - allowance + 0.01))[1][0]
    # An oblique surface also varies across a footprint: the same rule bounds it.
    neighbours = view.range[3:6, 6:9]
    bound = view.range[4, 7] - 0.05 - 0.5 * (view.range[4, 7] - np.nanmin(neighbours))
    assert view.free(point_on_pixel(view, 7, 4, bound - 0.01))[1][0]
    assert not view.free(point_on_pixel(view, 7, 4, bound + 0.01))[1][0]
    # Farther neighbours never shorten the free range, however large the jump.
    assert view.free(point_on_pixel(view, 4, 4, view.range[4, 4] - 0.06))[1][0]
    assert not view.free(point_on_pixel(view, 4, 4, view.range[4, 4] - 0.04))[1][0]
    # A no-return pixel beside a measured surface is free only before it.
    holes = np.full((9, 9), np.inf)
    holes[:, 4] = 1.0
    open_view = evidence(holes, "nothing_hit")
    top = 0  # the top row looks upward: non-descending rays
    assert open_view.free(point_on_pixel(open_view, 5, top, 0.9))[1][0]
    assert not open_view.free(point_on_pixel(open_view, 5, top, 1.2))[1][0]
    assert open_view.free(point_on_pixel(open_view, 8, top, 50.0))[1][0]


def test_rig_capability_is_assessed_from_calibration_alone():
    rig = tuple(frame.calibration for frame in depth_frames(render_rig(config=small_config())))
    report = provider().assess_rig(rig)
    assert report.supported and all(0 < row.fraction < 1 for row in report.candidates)
    summary = report.to_dict()
    assert summary["scope"] == "calibrated_projection_only_not_measured_visibility"
    assert len(summary["candidates"]) == 48
    views = [_FrameEvidence(NS(calibration=c, attitude_rp_deg=(0.0, 0.0)), RobotGeometry(**DECLARED_ROBOT),
                            "unknown", depth=False) for c in rig]

    def seen(bearing, distance, height=0.0):
        angle = -math.radians(bearing)
        point = np.array([[distance * math.cos(angle), distance * math.sin(angle), height]])
        return any(view.project(point)[0][0] for view in views)
    # Level ground on each camera axis enters view about 0.925 m from the base
    # origin: the 0.345 m mount offset plus 0.325 m / tan(half vertical FOV).
    for bearing in (0, 90, 180, -90):
        assert not seen(bearing, 0.90) and seen(bearing, 0.95)
    # Four outward-offset 90-degree views leave each diagonal strip unobserved.
    for bearing in (45, 135, -45, -135):
        for distance in (0.5, 1.5, 3.0, 10.0):
            assert not seen(bearing, distance) and not seen(bearing, distance, 0.325)
    # A rig that observes no candidate is a capability error, reported with coverage.
    upward = replace(rig[0], T_base_cam=((0.0, 1.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0),
                                         (0.0, 0.0, 1.0, 0.3), (0.0, 0.0, 0.0, 1.0)))
    assert not provider().assess_rig((upward,)).supported
    blank = DepthFrame("up", upward, np.full((upward.height, upward.width), 1.0, "<f4").tobytes(), (0.0, 0.0), 0.0)
    with pytest.raises(PerceptionCapabilityError, match="no calibrated view") as error:
        provider().measure("up", (blank,))
    assert error.value.coverage["supported"] is False


def test_typed_local_contracts_reject_unmeasured_motion_and_free_text():
    clear = CorridorMeasurement(0, 0.5, 8, 6, 0, 2, 0, None, 4, 4, "measured_clear")
    observe = MotionCandidate("observe", "o", "observe")
    escalate = MotionCandidate("escalate", "o", "escalate")
    move = MotionCandidate("candidate_2", "o", "move", 0, 0.5, 0.75, 0.25)
    assert LocalPerception("o", (observe, escalate, move), (clear,), ("a" * 64,), "b" * 64)
    with pytest.raises(ContractError, match="status does not match"):
        replace(clear, status="blocked")
    with pytest.raises(ContractError, match="status does not match"):
        CorridorMeasurement(0, 0.5, 8, 6, 2, 0, 0, None, 4, 4, "measured_clear")
    with pytest.raises(ContractError, match="obstacle range"):
        CorridorMeasurement(0, 0.5, 8, 6, 2, 0, 3, None, 4, 4, "blocked")
    with pytest.raises(ContractError, match="unsupported corridor status"):
        replace(clear, status="navigate to a named destination")
    with pytest.raises(ContractError, match="only measured-free and unobserved"):
        MotionCandidate("candidate_2", "o", "move", 0, 0.5, 0.5, 0.25)
    with pytest.raises(ContractError, match="opaque handles"):
        MotionCandidate("candidate_toward_the_named_place", "o", "move", 0, 0.5, 0.75, 0.25)
    for rows in ((), (replace(clear, bearing_deg=30),),
                 (CorridorMeasurement(0, 0.5, 8, 6, 2, 0, 0, None, 4, 4, "unmeasured"),)):
        with pytest.raises(ContractError, match="measured-clear corridor"):
            LocalPerception("o", (observe, escalate, move), rows, ("a" * 64,), "b" * 64)
    with pytest.raises(ContractError, match="misstates"):
        LocalPerception("o", (observe, escalate, replace(move, measured_free_fraction=1.0,
                                                         unobserved_fraction=0.0)),
                        (clear,), ("a" * 64,), "b" * 64)
    with pytest.raises(ContractError, match="observe and one escalate"):
        LocalPerception("o", (observe, move), (clear,), ("a" * 64,), "b" * 64)
    perception = LocalPerception("o", (observe, escalate, move), (clear,), ("a" * 64,), "b" * 64)
    with pytest.raises(ContractError, match="limitation"):
        replace(perception, limitation="a named scene")
    with pytest.raises(ContractError, match="limitation"):
        replace(perception, reflex_boundary="executor_certifies_blind_regions")
    with pytest.raises(ContractError, match="fingerprints"):
        replace(perception, depth_sha256=("a scene label",))


class StaticRig:
    """A native-shaped fake harness serving rendered frames at a public time."""

    def __init__(self, frames, *, t=0.0):
        from mapnav_eval.sim import api
        self.api, self.frames, self.t, self.calls = api, frames, t, []

    def capture_views(self, *, with_depth):
        self.calls.append(with_depth)
        pose = self.api.OdomPose(self.t, 0.0, 0.0, 0.0)
        frames = [replace(frame, t=self.t, odom_pose=pose) for frame in self.frames]
        return self.api.Views(frames, pose, self.t, self.t)

    def odometry(self):
        return self.api.OdomPose(self.t, 0.0, 0.0, 0.0)

    def turn(self, angle):
        raise AssertionError("no motion expected")

    def walk(self, distance):
        raise AssertionError("no motion expected")


def test_depth_adapter_keeps_depth_local_and_expires_perception_by_environment_time(tmp_path):
    sim = StaticRig(render_rig(config=small_config()))
    ledger = Ledger(record_dir=tmp_path)
    adapter = DepthHarnessAdapter(sim, ledger, geometry=RobotGeometry(**DECLARED_ROBOT))
    assert adapter.method_profile == "jev_geometry_local"
    assert adapter.maximum_candidate_distance_m == 4.0
    first = adapter.capture()
    assert moves(adapter.perception(first.id))
    assert "depth" not in json.dumps(first.policy_dict()) and not hasattr(first.frames[0], "depth")
    second = adapter.capture()
    with pytest.raises(ContractError, match="stale"):
        adapter.perception(first.id)
    sim.t = 121.0
    with pytest.raises(ContractError, match="expired"):
        adapter.perception(second.id)
    assert sim.calls == [True, True]
    assert ledger.summary()["counts"]["captures"] == 2
    recorded = next(event["data"] for event in ledger.events if event["kind"] == "local_perception")
    assert len(recorded["depth_metadata"]) == 4
    assert {path.name for path in (tmp_path / "sensors").glob("*.depth.npz")} == {
        f"{row['sha256']}.depth.npz" for row in recorded["depth_metadata"]}       # compressed, keyed on the content
    assert not list((tmp_path / "sensors").glob("*.depth.f32"))
    from mapnav_toolkit import depth_record
    for row in recorded["depth_metadata"]:            # each reads back bit for bit as the reading its key names
        depth_record.read(tmp_path / "sensors" / f"{row['sha256']}.depth.npz", row["sha256"])
    kinds = [event["kind"] for event in ledger.events]
    # Images are persisted before any local perception consumes them.
    assert kinds.index("capture_completed") < kinds.index("local_perception")


def test_failed_local_perception_is_recorded_and_leaves_no_usable_observation(tmp_path):
    class Failing:
        method_profile = "jev_geometry_local"
        maximum_candidate_distance_m = 4.0

        def measure(self, observation_id, frames, rgb_frames=(), accounting=None):
            raise RuntimeError("local model unavailable")

    ledger = Ledger(record_dir=tmp_path)
    sim = StaticRig(render_rig(config=small_config()))
    adapter = DepthHarnessAdapter(sim, ledger, geometry=RobotGeometry(**DECLARED_ROBOT), provider=Failing())
    with pytest.raises(RuntimeError):
        adapter.capture()
    failure = next(event["data"] for event in ledger.events if event["kind"] == "local_perception_failed")
    assert failure["error_type"] == "RuntimeError"
    assert ledger.summary()["counts"]["captures"] == 1
    assert len(list((tmp_path / "images").glob("*.png"))) == 1  # identical black views share one file
    with pytest.raises(ContractError):
        adapter.perception(failure["observation_id"])


def test_provider_profile_and_output_must_agree(tmp_path):
    base = provider()

    class ClaimsSemantics:
        method_profile = "jev_measured_local"
        maximum_candidate_distance_m = 4.0

        def measure(self, observation_id, frames, rgb_frames=(), accounting=None):
            return base.measure(observation_id, frames)

    adapter = DepthHarnessAdapter(StaticRig(render_rig(config=small_config())), Ledger(),
                                  geometry=base.geometry, provider=ClaimsSemantics())
    with pytest.raises(ContractError, match="declared profile"):
        adapter.capture()
    for bad in (NS(measure=None), NS(measure=lambda *a, **k: None, method_profile="rgb_visual_local",
                                     maximum_candidate_distance_m=4.0),
                NS(measure=lambda *a, **k: None, method_profile="jev_geometry_local")):
        with pytest.raises(ContractError):
            DepthHarnessAdapter(StaticRig(()), Ledger(), geometry=base.geometry, provider=bad)


def provider_factory(*, geometry, label):
    """Test-only installed provider factory; returns the calibrated geometry provider."""
    assert label == "explicit"
    return CalibratedDepthProvider(geometry, depth_no_return="nothing_hit")


NOT_A_PROVIDER_FACTORY = "named module attribute that is not callable"


def test_sensory_provider_selection_is_explicit_and_typed():
    shape = RobotGeometry(**DECLARED_ROBOT)
    default = load_sensory_provider(None, shape)
    assert isinstance(default, CalibratedDepthProvider) and default.method_profile == "jev_geometry_local"
    assert default.depth_no_return == "nothing_hit"
    with pytest.raises(ContractError, match="explicit provider"):
        load_sensory_provider(None, shape, {"label": "explicit"})
    selected = load_sensory_provider("test_perception_geometry:provider_factory", shape, {"label": "explicit"})
    assert isinstance(selected, CalibratedDepthProvider) and selected.geometry == shape
    for spec, options in (("missing-separator", None), ("module:nested.name", None),
                          ("test_perception_geometry:NOT_A_PROVIDER_FACTORY", None),
                          ("test_perception_geometry:provider_factory", {"geometry": {}})):
        with pytest.raises(ContractError):
            load_sensory_provider(spec, shape, options)
    with pytest.raises(ContractError, match="semantics"):
        load_sensory_provider("test_perception_geometry:provider_factory", shape, {"label": "explicit"},
                              semantics={"assets": "elsewhere"})


def semantic_record(observation_id, ground):
    frame = FrameBinding("front", 0.0, "c" * 64, "d" * 64)
    person = DetectedObject("person", 0.9, "front", 0.0, -20.0, 3.2, 0.5, 40)
    return LocalSemantics(observation_id, (frame,), (CorridorGround(0, 0.5, ground),),
                          GroundComposition(4, unknown=4), (person,), "e" * 64)


def simple_perception(observation_id="observation", *, motion=True, ground=None):
    candidates = [MotionCandidate("observe", observation_id, "observe"),
                  MotionCandidate("escalate", observation_id, "escalate")]
    if motion:
        candidates.append(MotionCandidate("candidate_2", observation_id, "move", 0, 0.5, 0.75, 0.25, 3.0, ground))
    corridor = CorridorMeasurement(0, 0.5, 8, 6, 0, 2, 0, None, 4, 3, "measured_clear", 5, 2)
    semantics = None if ground is None else semantic_record(observation_id, ground)
    return LocalPerception(observation_id, tuple(candidates), (corridor,), ("a" * 64,), "b" * 64, semantics)


def test_typed_local_enums_cannot_hide_destination_text():
    with pytest.raises(ContractError, match="status"):
        CorridorMeasurement(0, 1, 1, 1, 0, 0, 0, None, 1, 1, "navigate to a named destination")
    with pytest.raises(ContractError, match="limitation"):
        replace(simple_perception(), limitation="a named scene")
    with pytest.raises(ContractError, match="fingerprints"):
        replace(simple_perception(), depth_sha256=("a scene label",))

