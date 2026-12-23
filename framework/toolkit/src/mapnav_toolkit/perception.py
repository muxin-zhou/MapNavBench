"""Measured local sensing for the Jev profiles; depth never enters global observations.

The default provider reports *measured obstacle evidence* inside a robot's swept
body band (above the declared ground clearance, up to the body height) from
calibrated depth, levelled with the measured IMU attitude. Portions of a
candidate corridor that no calibrated view can see are reported as unobserved;
portions a view could see but that were occluded, invalid or ambiguous are
unmeasured. Neither is ever treated as free. Measured surfaces below the band
or below the levelled support plane are counted and reported, never evaluated:
low obstacles, kerbs, steps, holes, drop-offs, slopes and support are outside
this contract, so nothing here certifies terrain traversability or continuous
collision freedom. The primary profile additionally fuses learned RGB semantics
(``semantics``) through the same calibration. The shared executor's depth reflex
is stop-only; it is a declared boundary, not a certificate for regions this
provider did not observe.

When the robot geometry declares a locomotion ``capability`` (step limits and
body/foot dimensions from hardware configuration), the provider also measures
heights against a ground plane fitted to each bearing's nearest measured
support instead of the horizontal plane at the feet, and builds an
executive-side terrain profile per bearing (``TerrainProfile``). A level change
within the declared step limits, measured on both sides, is a step within
capability, not an obstacle. Moves are then offered by that executive-side
eligibility; the typed fields Jev receives keep their names and meaning.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib
import math
import re
from types import SimpleNamespace
from typing import Any, Mapping, Protocol
import uuid

from .adapter import HarnessAdapter, _frame, _odom, _turn
from .robot import RobotCapability
from . import depth_record
from .runtime import (CameraCalibration, ContractError, Ledger, Observation, PerceptionCapabilityError,
                      RGBFrame, finite, fingerprint)
from .semantics import GroundComposition, LocalSemantics

# A recorded depth frame (DepthHarnessAdapter): <SENSORS_DIR>/<its sha256><RECORDED_DEPTH_SUFFIX> in the run ledger's folder, written
# before anything reads it, lossless and compressed (depth_record: an old run's is the raw <sha256><DEPTH_SUFFIX>); the one home of its
# name (mapnav_agent.tool_inputs and the harnesses that hand it on read it here). DEPTH_SUFFIX is the raw form, which a look's tool data
# hands an outside tool.
SENSORS_DIR, DEPTH_SUFFIX, RECORDED_DEPTH_SUFFIX = "sensors", depth_record.RAW_SUFFIX, depth_record.SUFFIX

__all__ = ["PerceptionCapabilityError", "RobotGeometry", "DepthFrame", "MotionCandidate",
           "CorridorMeasurement", "TerrainProfile", "CandidateTerrain", "LocalPerception",
           "CalibratedDepthProvider", "DepthHarnessAdapter", "candidate_terrain",
           "robot_geometry", "load_sensory_provider", "connect_depth_harness"]

OBSTACLE_EVIDENCE_LIMIT = ("measured_obstacles_in_observed_swept_body_band_"
                           "not_terrain_low_obstacle_or_blind_region_certification")
REFLEX_BOUNDARY = "shared_executor_depth_reflex_is_stop_only_not_a_certificate"
DEPTH_NO_RETURN = ("unknown", "nothing_hit")
JEV_PROFILES = ("jev_measured_local", "jev_geometry_local")
# Refinement passes of the robust local ground fit: an algorithm budget, not a
# scene value. Each pass refits to returns within the declared range tolerance.
GROUND_FIT_PASSES = 4
# Why a bearing's free distance ends (executive-side terrain evidence).
TERRAIN_LIMITS = ("rise_beyond_capability", "drop_beyond_capability", "drop_unmeasured",
                  "last_covered_slice", "corridor_end", "no_ground_estimate")


@dataclass(frozen=True)
class RobotGeometry:
    """Explicit robot capability and sensing parameters, never selected from a map or scene.

    ``footprint_radius_m``, ``body_height_m`` and ``ground_clearance_m`` (and the
    attitude pivot) describe the physical robot. They have no defaults and must
    be supplied from the robot's measured hardware geometry; an executor reflex
    threshold, a kerb or any scene-tuned value is not a robot capability.
    ``ground_clearance_m`` is the underside of the body above the levelled support
    plane: it bounds the body-obstacle band ``(ground_clearance_m, body_height_m]``
    in which measured points block a corridor. It is not a locomotion step-over
    capability, which depends on wheels, legs and contact geometry: measured
    surfaces below the band are reported as unevaluated low surfaces, never as
    traversable. A carrier body's is its ``max_step_up_m`` (``mapnav_runner.robots``):
    what it steps over counts as no obstacle in its go-around's corridors (owner
    decision O73); no model sees it. Remaining fields are shared sensing parameters; ``range_margin_m``
    is also the declared tolerance for a measured point to deviate from the
    levelled support plane. ``foot_length_m`` (optional, measured like the
    footprint) sets the window of executive-side terrain profiles, which a
    provider builds only when a robot capability is declared.
    """
    footprint_radius_m: float
    body_height_m: float
    ground_clearance_m: float
    attitude_pivot_height_m: float
    safety_margin_m: float = 0.10
    range_margin_m: float = 0.05
    sample_spacing_m: float = 0.10
    maximum_tilt_deg: float = 30.0
    bearings_deg: tuple[float, ...] = (-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150, 180)
    distances_m: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    foot_length_m: float | None = None

    def __post_init__(self):
        if self.foot_length_m is not None and finite(self.foot_length_m, "foot_length_m", minimum=0) == 0:
            raise ContractError("foot_length_m must be positive")
        for name in ("footprint_radius_m", "body_height_m", "ground_clearance_m",
                     "range_margin_m", "sample_spacing_m", "maximum_tilt_deg"):
            if finite(getattr(self, name), name, minimum=0) == 0:
                raise ContractError(f"{name} must be positive")
        finite(self.safety_margin_m, "safety_margin_m", minimum=0)
        finite(self.attitude_pivot_height_m, "attitude_pivot_height_m", minimum=0)
        if self.ground_clearance_m >= self.body_height_m:
            raise ContractError("ground clearance must lie below the body height")
        if self.maximum_tilt_deg >= 90:
            raise ContractError("maximum_tilt_deg must be below 90 degrees")
        object.__setattr__(self, "bearings_deg", tuple(self.bearings_deg))
        object.__setattr__(self, "distances_m", tuple(self.distances_m))
        if not self.bearings_deg or not self.distances_m:
            raise ContractError("provide candidate bearings and distances")
        if len(self.bearings_deg) * len(self.distances_m) + 2 > 255:
            raise ContractError("local candidate count exceeds the choice API limit")
        if len(set(self.bearings_deg)) != len(self.bearings_deg) or len(set(self.distances_m)) != len(self.distances_m):
            raise ContractError("candidate directions and distances must be unique")
        for value in self.bearings_deg:
            if not -180 <= finite(value, "candidate bearing") <= 180:
                raise ContractError("candidate bearing outside [-180,180]")
        for value in self.distances_m:
            if finite(value, "candidate distance", minimum=0) == 0:
                raise ContractError("candidate distances must be positive")


@dataclass(frozen=True)
class DepthFrame:
    """Local-only immutable optical-z depths; nonfinite samples are not free space."""
    camera_id: str
    calibration: CameraCalibration
    depth_f32: bytes
    attitude_rp_deg: tuple[float, float] | None
    t_s: float

    def __post_init__(self):
        if not isinstance(self.camera_id, str) or not self.camera_id:
            raise ContractError("depth frame requires a camera id")
        if not isinstance(self.calibration, CameraCalibration):
            raise ContractError("depth frame requires typed calibration")
        if not isinstance(self.depth_f32, bytes):
            raise ContractError("immutable float32 depth bytes required")
        if len(self.depth_f32) != self.calibration.width * self.calibration.height * 4:
            raise ContractError("depth dimensions do not match calibration")
        finite(self.t_s, "depth frame time")
        if self.attitude_rp_deg is not None:
            attitude = tuple(finite(v, "attitude") for v in self.attitude_rp_deg)
            if len(attitude) != 2:
                raise ContractError("attitude must contain roll and pitch")
            object.__setattr__(self, "attitude_rp_deg", attitude)

    @property
    def sha256(self):
        return fingerprint(self.depth_f32)

    def array(self):
        import numpy as np
        return np.frombuffer(self.depth_f32, dtype="<f4").reshape(
            self.calibration.height, self.calibration.width)

    @classmethod
    def from_native(cls, raw: Any, calibration: CameraCalibration) -> "DepthFrame":
        import numpy as np
        depth = np.asarray(raw.depth)
        if depth.shape != (calibration.height, calibration.width) or depth.dtype.kind != "f":
            raise ContractError("native depth must be a floating H x W optical-z array")
        return cls(str(raw.camera_id), calibration, depth.astype("<f4").tobytes(),
                   getattr(raw, "attitude_rp_deg", None), float(raw.t))


_MOVE_HANDLE = re.compile(r"candidate_[0-9]{1,6}")


@dataclass(frozen=True)
class TerrainProfile:
    """Executive-side level-change evidence along one bearing's body-width corridor.

    Heights are measured against a ground plane fitted robustly to the nearest
    measured support in the corridor (one body length of returns within the
    declared step limits of the nominal support plane), never against the
    horizontal plane at the feet. The corridor is cut into slices one foot
    length long; ``coverage[i]`` is true when valid returns exist in both
    lateral halves of slice ``i`` (both foot tracks), and a covered slice's
    level is its highest return below the body height. From the first covered
    slice the walk stops at the first level change between adjacent covered
    slices that rises more than ``max_step_up_m`` or drops more than
    ``max_step_down_m``, or at the last covered slice. A covered surface beyond
    an uncovered gap that lies below the edge marks ``drop_unmeasured``.
    ``free_distance_m`` is the along-track distance to that stop. Smaller level
    changes measured on both sides are ``changes`` within capability. Slopes are
    not bounded: no slope capability is declared.
    """
    bearing_deg: float
    plane: tuple[float, float, float] | None
    plane_points: int
    slice_m: float
    first_covered_m: float | None
    free_distance_m: float
    free_limit: str
    limit_change_m: float | None
    changes: tuple[tuple[float, float], ...]
    coverage: tuple[bool, ...]

    def __post_init__(self):
        object.__setattr__(self, "changes", tuple(tuple(row) for row in self.changes))
        object.__setattr__(self, "coverage", tuple(bool(row) for row in self.coverage))
        if self.plane is not None:
            object.__setattr__(self, "plane", tuple(finite(v, "ground plane") for v in self.plane))
        if self.free_limit not in TERRAIN_LIMITS:
            raise ContractError("unsupported terrain limit")
        finite(self.free_distance_m, "free distance", minimum=0)
        if finite(self.slice_m, "terrain slice", minimum=0) == 0 or not self.coverage:
            raise ContractError("a terrain profile needs positive slices")
        if (self.plane is None) != (self.free_limit == "no_ground_estimate"):
            raise ContractError("only a profile without a ground estimate lacks a plane")


@dataclass(frozen=True)
class CandidateTerrain:
    """Executive-side eligibility of one move; the Jev request carries it with that move.

    ``extent_m`` is the move distance plus the footprint radius, so the whole
    body ends on terrain measured within the free distance. A move is
    ``geometry_traversable`` when its extent lies within the bearing's free
    distance (no return above ``max_step_up_m`` over the local ground estimate,
    no drop beyond ``max_step_down_m``, every slice covered from the first
    covered one). ``eligible`` additionally requires no semantic veto.
    """
    bearing_deg: float
    distance_m: float
    extent_m: float
    free_distance_m: float
    free_limit: str
    max_rise_m: float
    max_drop_m: float
    depth_coverage: float
    depth_clear: bool
    geometry_traversable: bool
    terrain: str
    distance_to_step_m: float | None
    semantic_veto: tuple[str, ...]
    eligible: bool

    def __post_init__(self):
        object.__setattr__(self, "semantic_veto", tuple(self.semantic_veto))
        if self.eligible != (self.geometry_traversable and not self.semantic_veto):
            raise ContractError("eligibility must equal traversable geometry without a semantic veto")
        if self.geometry_traversable and not self.depth_clear:
            raise ContractError("traversable geometry requires a clear depth profile")


def candidate_terrain(profile: TerrainProfile, distance_m: float, geometry: RobotGeometry,
                      capability: RobotCapability, semantic_veto: tuple[str, ...] = ()) -> CandidateTerrain:
    """Evaluate one bearing/distance move against its bearing's terrain profile."""
    if not isinstance(capability, RobotCapability):
        raise ContractError("terrain eligibility requires a declared robot capability")
    extent = distance_m + geometry.footprint_radius_m
    changes = [(along, height) for along, height in profile.changes if along <= extent]
    steps = [along for along, _ in changes]
    if profile.limit_change_m is not None and profile.free_distance_m <= extent:
        changes.append((profile.free_distance_m, profile.limit_change_m))
    max_rise = max([0.0] + [height for _, height in changes if height > 0])
    max_drop = max([0.0] + [-height for _, height in changes if height < 0])
    measured = profile.plane is not None and profile.first_covered_m is not None
    depth_clear = measured and not (profile.free_limit == "rise_beyond_capability"
                                    and profile.free_distance_m <= extent)
    traversable = (measured and depth_clear and extent <= profile.free_distance_m
                   and max_rise <= capability.max_step_up_m and max_drop <= capability.max_step_down_m)
    coverage = 0.0
    if profile.first_covered_m is not None:
        first = int(round(profile.first_covered_m / profile.slice_m))
        last = min(len(profile.coverage), math.ceil(extent / profile.slice_m))
        span = profile.coverage[first:last]
        coverage = sum(span) / len(span) if span else 0.0
    terrain = (("step_within_capability" if steps else "level") if traversable
               else profile.free_limit if profile.plane is not None and extent > profile.free_distance_m
               else "unmeasured" if not measured else "beyond_capability")
    return CandidateTerrain(profile.bearing_deg, distance_m, extent, profile.free_distance_m, profile.free_limit,
                            max_rise, max_drop, coverage, depth_clear, traversable, terrain,
                            steps[0] if steps and traversable else None, tuple(semantic_veto),
                            traversable and not semantic_veto)


@dataclass(frozen=True)
class MotionCandidate:
    """A Jev option. Moves describe only what was measured along their corridor.

    Under a declared capability a move also carries its executive-side
    ``terrain`` eligibility; its corridor fractions are then reported as
    measured (unknown samples allowed) instead of requiring a clear corridor.
    """
    id: str
    observation_id: str
    kind: str
    bearing_deg: float = 0.0
    distance_m: float = 0.0
    measured_free_fraction: float = 0.0
    unobserved_fraction: float = 0.0
    obstacle_ahead_m: float | None = None
    ground: GroundComposition | None = None
    terrain: CandidateTerrain | None = None

    def __post_init__(self):
        if not self.id or not self.observation_id or self.kind not in {"move", "observe", "escalate"}:
            raise ContractError("invalid local candidate identity or kind")
        # Candidate ids are Jev choice keys. Keep them opaque handles so no
        # provider can route free text (a place, label or route) through them.
        handle = (_MOVE_HANDLE.fullmatch(self.id) is not None if self.kind == "move"
                  else self.id == self.kind)
        if not handle:
            raise ContractError("local candidate ids must be opaque handles")
        if not -180 <= finite(self.bearing_deg, "candidate bearing") <= 180:
            raise ContractError("candidate bearing outside [-180,180]")
        finite(self.distance_m, "candidate distance", minimum=0)
        measured = finite(self.measured_free_fraction, "measured_free_fraction", minimum=0)
        unobserved = finite(self.unobserved_fraction, "unobserved_fraction", minimum=0)
        if self.obstacle_ahead_m is not None and finite(self.obstacle_ahead_m, "obstacle_ahead_m", minimum=0) == 0:
            raise ContractError("a measured obstacle ahead must lie beyond the robot")
        if self.ground is not None and not isinstance(self.ground, GroundComposition):
            raise ContractError("candidate ground evidence must be typed")
        if self.terrain is not None and not isinstance(self.terrain, CandidateTerrain):
            raise ContractError("candidate terrain evidence must be typed")
        if self.kind == "move" and self.terrain is not None:
            if (self.distance_m <= 0 or not self.terrain.eligible
                    or (self.terrain.bearing_deg, self.terrain.distance_m) != (self.bearing_deg, self.distance_m)):
                raise ContractError("a capability move requires its own eligible terrain evidence")
            if measured > 1 or measured + unobserved > 1 + 1e-9:
                raise ContractError("a move corridor's measured fractions exceed its samples")
        elif self.kind == "move":
            if self.distance_m <= 0 or not 0 < measured <= 1 or unobserved >= 1:
                raise ContractError("move requires positive distance and measured free evidence")
            if abs(measured + unobserved - 1) > 1e-9:
                raise ContractError("a move corridor may contain only measured-free and unobserved samples")
        elif (self.distance_m != 0 or self.bearing_deg != 0 or measured or unobserved
              or self.obstacle_ahead_m is not None or self.ground is not None or self.terrain is not None):
            raise ContractError("non-motion candidates cannot move or carry corridor evidence")


@dataclass(frozen=True)
class CorridorMeasurement:
    """Obstacle evidence for one swept candidate corridor.

    Body samples are free (a valid return lies beyond them along their pixel
    ray), unknown (inside a calibrated view without free evidence) or
    unobserved (outside every calibrated view). Obstacles are measured depth
    points inside the swept body band. Ground samples observed means a return
    consistent with the levelled ground plane, which grounds semantics; it is
    not support certification. Measured points in the swept footprint between
    the support plane tolerance and the ground clearance (low surfaces), or
    below the plane by more than that tolerance, are counted only: the contract
    neither blocks on nor certifies them.
    """
    bearing_deg: float
    distance_m: float
    sample_count: int
    free_count: int
    unknown_count: int
    unobserved_count: int
    obstacle_point_count: int
    nearest_obstacle_m: float | None
    ground_sample_count: int
    ground_observed_count: int
    status: str
    low_surface_point_count: int = 0
    below_plane_point_count: int = 0

    def __post_init__(self):
        if not -180 <= finite(self.bearing_deg, "corridor bearing") <= 180:
            raise ContractError("invalid corridor bearing")
        if finite(self.distance_m, "corridor distance", minimum=0) == 0:
            raise ContractError("corridor distance must be positive")
        for name in ("sample_count", "free_count", "unknown_count", "unobserved_count",
                     "obstacle_point_count", "ground_sample_count", "ground_observed_count",
                     "low_surface_point_count", "below_plane_point_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ContractError("corridor counts must be nonnegative integers")
        if self.free_count + self.unknown_count + self.unobserved_count != self.sample_count:
            raise ContractError("corridor sample counts disagree")
        if self.ground_observed_count > self.ground_sample_count:
            raise ContractError("observed ground exceeds sampled ground")
        if (self.nearest_obstacle_m is None) != (self.obstacle_point_count == 0):
            raise ContractError("an obstacle range requires measured obstacle points")
        if self.nearest_obstacle_m is not None:
            finite(self.nearest_obstacle_m, "nearest_obstacle_m", minimum=0)
        if self.status not in {"measured_clear", "blocked", "unmeasured"}:
            raise ContractError("unsupported corridor status")
        expected = ("blocked" if self.obstacle_point_count else
                    "measured_clear" if self.unknown_count == 0 and self.free_count > 0 else "unmeasured")
        if self.status != expected:
            raise ContractError("corridor status does not match its measured counts")

    @property
    def measured_free_fraction(self) -> float:
        return self.free_count / self.sample_count if self.sample_count else 0.0

    @property
    def unobserved_fraction(self) -> float:
        return self.unobserved_count / self.sample_count if self.sample_count else 0.0


@dataclass(frozen=True)
class LocalPerception:
    observation_id: str
    candidates: tuple[MotionCandidate, ...]
    corridors: tuple[CorridorMeasurement, ...]
    depth_sha256: tuple[str, ...]
    geometry_sha256: str
    semantics: LocalSemantics | None = None
    excluded_frames: int = 0
    limitation: str = OBSTACLE_EVIDENCE_LIMIT
    reflex_boundary: str = REFLEX_BOUNDARY
    capability: RobotCapability | None = None
    terrain: tuple[TerrainProfile, ...] = ()
    assessments: tuple[CandidateTerrain, ...] = ()

    def __post_init__(self):
        for name in ("candidates", "corridors", "depth_sha256", "terrain", "assessments"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.capability is not None and not isinstance(self.capability, RobotCapability):
            raise ContractError("perception capability must be typed")
        if (self.capability is None) != (not self.terrain) or (self.capability is None) != (not self.assessments):
            raise ContractError("terrain evidence exists exactly when a capability is declared")
        if any(not isinstance(row, TerrainProfile) for row in self.terrain) or any(
                not isinstance(row, CandidateTerrain) for row in self.assessments):
            raise ContractError("terrain evidence must be typed")
        if any(not isinstance(c, MotionCandidate) for c in self.candidates):
            raise ContractError("local candidates require typed options")
        if any(c.observation_id != self.observation_id for c in self.candidates):
            raise ContractError("candidate and perception observation differ")
        if len({c.id for c in self.candidates}) != len(self.candidates):
            raise ContractError("local candidate ids must be unique")
        if any(not isinstance(c, CorridorMeasurement) for c in self.corridors):
            raise ContractError("local corridors require typed measurements")
        if len({(c.bearing_deg, c.distance_m) for c in self.corridors}) != len(self.corridors):
            raise ContractError("corridor measurements must be unique")
        # Any provider must keep bounded recovery possible and may offer motion
        # only along a corridor it reports as measured clear, with the same
        # measured/unobserved decomposition.
        kinds = [c.kind for c in self.candidates]
        if kinds.count("observe") != 1 or kinds.count("escalate") != 1:
            raise ContractError("local perception must offer exactly one observe and one escalate option")
        if self.semantics is not None:
            if not isinstance(self.semantics, LocalSemantics) or self.semantics.observation_id != self.observation_id:
                raise ContractError("semantic record belongs to another observation")
        for candidate in self.candidates:
            if candidate.kind != "move":
                continue
            if (candidate.terrain is None) != (self.capability is None) or (
                    candidate.terrain is not None and candidate.terrain not in self.assessments):
                raise ContractError("capability moves must carry this perception's terrain assessment")
            # Under a declared capability, executive-side terrain eligibility
            # replaces the clear-corridor requirement; fractions stay measured.
            corridor = next((c for c in self.corridors
                             if (self.capability is not None or c.status == "measured_clear")
                             and c.bearing_deg == candidate.bearing_deg
                             and c.distance_m == candidate.distance_m), None)
            if corridor is None:
                raise ContractError("move candidate lacks a measured-clear corridor")
            if (abs(corridor.measured_free_fraction - candidate.measured_free_fraction) > 1e-9
                    or abs(corridor.unobserved_fraction - candidate.unobserved_fraction) > 1e-9):
                raise ContractError("move candidate misstates its corridor measurements")
            expected = (None if self.semantics is None else
                        self.semantics.corridor(candidate.bearing_deg, candidate.distance_m))
            if candidate.ground != expected or (self.semantics is not None and expected is None):
                raise ContractError("move candidate ground evidence differs from the semantic record")
        if not isinstance(self.excluded_frames, int) or isinstance(self.excluded_frames, bool) or self.excluded_frames < 0:
            raise ContractError("excluded frame count must be a nonnegative integer")
        if self.limitation != OBSTACLE_EVIDENCE_LIMIT or self.reflex_boundary != REFLEX_BOUNDARY:
            raise ContractError("unsupported sensory limitation enum")
        for digest in (*self.depth_sha256, self.geometry_sha256):
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ContractError("sensory fingerprints must be SHA-256 values")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class CandidateCoverage:
    """Required samples of one candidate that project into some calibrated view."""
    bearing_deg: float
    distance_m: float
    body_samples: int
    body_in_view: int
    ground_samples: int
    ground_in_view: int

    @property
    def measurable(self) -> bool:
        return self.body_in_view > 0

    @property
    def fraction(self) -> float:
        return self.body_in_view / self.body_samples if self.body_samples else 0.0


@dataclass(frozen=True)
class RigCoverage:
    """Calibration-only capability of a sensor rig for the configured candidates.

    Projection into a view is necessary, not sufficient: at measurement time a
    sample can still be occluded, invalid or contradicted. Samples outside every
    view remain unobserved and are reported as such. No depth, scene or
    simulator geometry is consulted.
    """
    geometry_sha256: str
    calibration_sha256: str
    candidates: tuple[CandidateCoverage, ...]

    @property
    def supported(self) -> bool:
        return any(candidate.measurable for candidate in self.candidates)

    def best(self) -> CandidateCoverage:
        return max(self.candidates, key=lambda candidate: candidate.fraction)

    def to_dict(self) -> dict:
        best = self.best()
        return {"supported": self.supported, "geometry_sha256": self.geometry_sha256,
                "calibration_sha256": self.calibration_sha256,
                "best_candidate": {"bearing_deg": best.bearing_deg, "distance_m": best.distance_m,
                                   "fraction_in_view": best.fraction},
                "candidates": [asdict(c) | {"measurable": c.measurable, "fraction_in_view": c.fraction}
                               for c in self.candidates],
                "scope": "calibrated_projection_only_not_measured_visibility"}


def _levelling(attitude_rp_deg, pivot_height_m: float):
    """Body->level rotation for IMU (roll, pitch down-positive), harness convention."""
    import numpy as np
    roll, pitch = (math.radians(a) for a in (attitude_rp_deg or (0.0, 0.0)))
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return ry @ rx, np.array([0.0, 0.0, pivot_height_m])


class _FrameEvidence:
    """Per-capture depth geometry of one calibrated view in the levelled base frame."""

    def __init__(self, frame: DepthFrame, geometry: RobotGeometry, no_return: str, *, depth=True):
        import numpy as np
        cal = frame.calibration
        self.frame, self.geometry, self.no_return = frame, geometry, no_return
        self.width, self.height = cal.width, cal.height
        self.fx, self.fy, self.cx, self.cy = cal.fx, cal.fy, cal.cx, cal.cy
        transform = np.asarray(cal.T_base_cam, dtype=float)
        level, pivot = _levelling(frame.attitude_rp_deg, geometry.attitude_pivot_height_m)
        # Optical -> levelled base: p = centre + M @ p_optical.
        self.rotation = level @ transform[:3, :3]
        self.centre = level @ (transform[:3, 3] - pivot) + pivot
        self.xn = (np.arange(self.width) - self.cx) / self.fx
        self.yn = (np.arange(self.height) - self.cy) / self.fy
        self.usable = (frame.attitude_rp_deg is not None and
                       max(abs(v) for v in frame.attitude_rp_deg) <= geometry.maximum_tilt_deg)
        if not depth:
            return
        z = frame.array().astype(float)
        norm = np.sqrt(self.xn[None, :] ** 2 + self.yn[:, None] ** 2 + 1.0)
        self.depth = z
        self.valid = np.isfinite(z) & (z > 0)
        self.no_return_mask = np.isposinf(z)
        self.range = np.where(self.valid, z * norm, np.nan)
        # Pixel footprint (cone): a sample projects within half a pixel of a
        # pixel centre, so the surface its own ray meets is bounded by the
        # measured ranges of the eight neighbours, not by the centre alone.
        padded = np.pad(self.range, 1, constant_values=np.nan)
        spread = np.zeros_like(self.range)
        nearest = np.full_like(self.range, np.nan)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    neighbour = padded[1 + dy:1 + dy + self.height, 1 + dx:1 + dx + self.width]
                    spread = np.fmax(spread, np.abs(neighbour - self.range))
                    nearest = np.fmin(nearest, neighbour)
        self.spread = spread
        margin = geometry.range_margin_m
        # Free range along a pixel: a nearer neighbour surface may reach half
        # way into this footprint, so half the drop toward it is discounted.
        drop = np.where(np.isfinite(nearest), np.maximum(self.range - nearest, 0.0), 0.0)
        free_range = np.where(self.valid, self.range - margin - 0.5 * drop, np.nan)
        if no_return == "nothing_hit":
            # A documented "nothing hit" pixel is free only up to any measured
            # neighbour surface that may extend into its footprint.
            free_range = np.where(self.no_return_mask,
                                  np.where(np.isfinite(nearest), nearest - margin, np.inf), free_range)
        self.free_range = free_range

    def project(self, points):
        """Calibrated projection: in-view mask, pixel indices and sample range."""
        import numpy as np
        optical = (points - self.centre) @ self.rotation
        z = optical[:, 2]
        front = z > 1e-9
        safe = np.where(front, z, 1.0)
        u = np.rint(self.fx * optical[:, 0] / safe + self.cx)
        v = np.rint(self.fy * optical[:, 1] / safe + self.cy)
        inside = front & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        ui = np.where(inside, u, 0).astype(int)
        vi = np.where(inside, v, 0).astype(int)
        ray = np.stack((self.xn[ui], self.yn[vi], np.ones(len(points))), axis=1)
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        # Euclidean range of the sample itself, compared with Euclidean ranges
        # along pixel rays (optical z is converted, never compared directly).
        along = np.linalg.norm(optical, axis=1)
        return inside, ui, vi, along, ray

    def free(self, points, normal=None):
        """Free evidence: the measured ray through a sample demonstrably passes it.

        ``normal`` is the unit normal of the local ground estimate the samples
        were lifted onto; without it the levelled support plane applies.
        """
        import numpy as np
        inside, ui, vi, along, ray = self.project(points)
        if not self.usable:
            return inside, np.zeros(len(points), dtype=bool)
        free = inside & (self.free_range[vi, ui] >= along)
        if self.no_return == "nothing_hit":
            # No return on a ray that descends toward the support plane
            # contradicts the ground it should meet; it stays unknown.
            levelled = ray @ self.rotation.T
            elevation = levelled[:, 2] if normal is None else levelled @ normal
            free &= ~(self.no_return_mask[vi, ui] & (elevation < 0))
        return inside, free

    def ground(self, points):
        """Ground evidence: a return consistent with the levelled ground point."""
        import numpy as np
        inside, ui, vi, along, _ = self.project(points)
        if not self.usable:
            return inside, np.zeros(len(points), dtype=bool), ui, vi
        allowance = self.geometry.range_margin_m + 0.5 * self.spread[vi, ui]
        observed = inside & self.valid[vi, ui] & (np.abs(self.range[vi, ui] - along) <= allowance)
        return inside, observed, ui, vi

    def points(self, mask=None):
        """Levelled base-frame points of valid returns (optionally within a pixel mask)."""
        import numpy as np
        valid = self.valid if mask is None else (self.valid & mask)
        rows, cols = np.nonzero(valid)
        directions = np.stack((self.xn[cols], self.yn[rows], np.ones(len(rows))), axis=1)
        return self.centre + (self.depth[rows, cols][:, None] * directions) @ self.rotation.T, rows, cols


@dataclass
class GroundObservation:
    """Internal: which sampled ground points a view observed, and where."""
    sample_count: int
    frame_index: Any
    pixel_u: Any
    pixel_v: Any

    @property
    def observed_count(self) -> int:
        return int((self.frame_index >= 0).sum())


@dataclass
class GeometryAnalysis:
    """Internal analysis shared by geometry and semantic fusion for one capture."""
    observation_id: str
    frames: tuple[DepthFrame, ...]
    evidence: tuple[_FrameEvidence, ...]
    corridors: tuple[CorridorMeasurement, ...]
    ground: tuple[GroundObservation, ...]
    underfoot: GroundObservation
    obstacle_ahead: dict
    excluded_frames: int
    geometry_sha256: str
    meta: dict = field(default_factory=dict)
    terrain: tuple[TerrainProfile, ...] = ()


def _plane_height(plane, points):
    a, b, c = plane
    return a * points[:, 0] + b * points[:, 1] + c


def _fit_ground_plane(points, tolerance_m: float, maximum_tilt_deg: float):
    """Robust ground plane z = a x + b y + c in the levelled base frame.

    It starts level at the median height and refits to the returns within the
    declared range tolerance for a bounded number of passes. Three points are
    the minimum that determine a plane; a plane steeper than the declared
    maximum tilt is not a ground estimate.
    """
    import numpy as np
    if len(points) < 3:
        return None, 0
    plane = (0.0, 0.0, float(np.median(points[:, 2])))
    for _ in range(GROUND_FIT_PASSES):
        inliers = np.abs(points[:, 2] - _plane_height(plane, points)) <= tolerance_m
        if inliers.sum() < 3:
            return None, 0
        design = np.column_stack((points[inliers, 0], points[inliers, 1], np.ones(int(inliers.sum()))))
        plane = tuple(float(v) for v in np.linalg.lstsq(design, points[inliers, 2], rcond=None)[0])
    inliers = int((np.abs(points[:, 2] - _plane_height(plane, points)) <= tolerance_m).sum())
    if inliers < 3 or math.degrees(math.atan(math.hypot(plane[0], plane[1]))) > maximum_tilt_deg:
        return None, 0
    return plane, inliers


class SensoryProvider(Protocol):
    method_profile: str
    maximum_candidate_distance_m: float

    def measure(self, observation_id: str, frames: tuple[DepthFrame, ...],
                rgb_frames: tuple[RGBFrame, ...] = (), accounting: Any = None) -> LocalPerception: ...


class CalibratedDepthProvider:
    """Measured obstacle evidence in the levelled base frame (geometry-only profile).

    Missing IMU attitude and a rig that cannot observe any candidate corridor are
    capability errors. Invalid returns never provide free evidence. A measured
    point above the declared ground clearance and within the body height inside
    a swept corridor blocks it. Samples no calibrated view can see stay
    unobserved and are reported per candidate; the executor's stop-only reflex
    is a declared boundary for them, not a certificate. No state survives a new
    capture, and nothing is remembered across captures.
    """
    method_profile = "jev_geometry_local"

    def __init__(self, geometry: RobotGeometry, *, depth_no_return: str = "unknown",
                 capability: RobotCapability | None = None):
        if not isinstance(geometry, RobotGeometry):
            raise ContractError("a measured provider requires typed robot geometry")
        if depth_no_return not in DEPTH_NO_RETURN:
            raise ContractError("depth_no_return must be 'unknown' or 'nothing_hit'")
        if capability is not None:
            if not isinstance(capability, RobotCapability):
                raise ContractError("a declared capability must be a validated RobotCapability")
            if geometry.foot_length_m is None:
                raise ContractError("terrain profiles under a declared capability need geometry.foot_length_m")
        self.geometry, self.depth_no_return, self.capability = geometry, depth_no_return, capability
        self._coverage: RigCoverage | None = None  # Latest calibration set only.
        self._samples: dict = {}

    @property
    def maximum_candidate_distance_m(self) -> float:
        return max(self.geometry.distances_m)

    def provenance(self) -> dict:
        record = {"provider": "calibrated_depth_obstacle_evidence", "geometry": asdict(self.geometry),
                  "depth_no_return": self.depth_no_return, "limitation": OBSTACLE_EVIDENCE_LIMIT,
                  "reflex_boundary": REFLEX_BOUNDARY}
        if self.capability is not None:
            record["capability"] = self.capability.to_dict()
            record["terrain"] = "local_ground_plane_foot_length_slices_executive_side"
        return record

    @property
    def geometry_sha256(self) -> str:
        return fingerprint(self.provenance())

    def _corridor_samples(self, bearing_deg: float, distance_m: float):
        """Newly swept body volume and ground of a turn-then-straight candidate."""
        import numpy as np
        key = (bearing_deg, distance_m)
        if key in self._samples:
            return self._samples[key]
        cfg = self.geometry
        radius = cfg.footprint_radius_m + cfg.safety_margin_m
        step = cfg.sample_spacing_m
        along = np.linspace(0.0, distance_m + radius, max(2, math.ceil((distance_m + radius) / step) + 1))
        lateral = np.linspace(-radius, radius, max(2, math.ceil(2 * radius / step) + 1))
        s, l = (grid.ravel() for grid in np.meshgrid(along, lateral, indexing="ij"))
        # Free-space evidence is required for the newly swept straight walk
        # and its end disc. The footprint interior is occupied by the robot
        # (and unobservable to an outward rig), so it is not required free;
        # measured obstacles there still block turning (see ``_in_volume``).
        keep = ((s * s + l * l > cfg.footprint_radius_m ** 2)
                & (((s <= distance_m) & (np.abs(l) <= radius + 1e-9))
                   | ((s - distance_m) ** 2 + l * l <= radius ** 2 + 1e-9)))
        s, l = s[keep], l[keep]
        angle = math.radians(bearing_deg)
        x = s * math.cos(angle) + l * math.sin(angle)
        y = -s * math.sin(angle) + l * math.cos(angle)
        ground = np.column_stack((x, y, np.zeros(len(x))))
        heights = np.linspace(cfg.ground_clearance_m, cfg.body_height_m,
                              max(2, math.ceil((cfg.body_height_m - cfg.ground_clearance_m) / step) + 1))
        body = np.array([(px, py, pz) for px, py in zip(x, y) for pz in heights], dtype=float)
        self._samples[key] = (body, ground)
        return body, ground

    def _terrain_profile(self, cloud, bearing_deg: float, views=()) -> TerrainProfile:
        """Executive-side level changes along the body-width corridor of one bearing.

        The walk starts at the first slice the calibrated views can see on the
        local ground estimate (the region nearer is the rig's blind zone, not
        evidence); that slice must itself be covered, so a drop hidden at the
        edge of view ends the free distance at the robot.
        """
        import numpy as np
        cfg, capability = self.geometry, self.capability
        step = cfg.foot_length_m
        angle = math.radians(bearing_deg)
        along = cloud[:, 0] * math.cos(angle) - cloud[:, 1] * math.sin(angle)
        lateral = cloud[:, 0] * math.sin(angle) + cloud[:, 1] * math.cos(angle)
        end = max(cfg.distances_m) + cfg.footprint_radius_m
        inside = (along > 0) & (along <= end) & (np.abs(lateral) <= capability.body_width_m / 2)
        points, along, lateral = cloud[inside], along[inside], lateral[inside]
        count = math.ceil(end / step)
        # The nearest measured support: one body length of returns within the
        # declared step limits of the nominal support plane.
        support = (points[:, 2] >= -capability.max_step_down_m) & (points[:, 2] <= capability.max_step_up_m)
        plane, used = None, 0
        if support.any():
            near = support & (along <= along[support].min() + capability.body_length_m)
            # Fit only foot-length cells (per lateral half) whose heights stay
            # within the declared range tolerance: a level-change face in the
            # near field would otherwise tilt the estimate toward it.
            cell = (along[near] / step).astype(int) * 2 + (lateral[near] >= 0)
            heights = points[near, 2]
            top = np.full(2 * count + 2, -np.inf)
            bottom = np.full(2 * count + 2, np.inf)
            np.maximum.at(top, cell, heights)
            np.minimum.at(bottom, cell, heights)
            flat = near.copy()
            flat[near] = (top - bottom)[cell] <= cfg.range_margin_m
            plane, used = _fit_ground_plane(points[flat] if flat.sum() >= 3 else points[near],
                                            cfg.range_margin_m, cfg.maximum_tilt_deg)
        if plane is None:
            return TerrainProfile(bearing_deg, None, 0, step, None, 0.0, "no_ground_estimate", None, (),
                                  (False,) * count)
        height = points[:, 2] - _plane_height(plane, points)
        # Returns above the body height pass overhead and do not set a level.
        keep = height <= cfg.body_height_m
        index = np.minimum((along[keep] / step).astype(int), count - 1)
        side = lateral[keep]
        covered = ((np.bincount(index[side < 0], minlength=count) > 0)
                   & (np.bincount(index[side >= 0], minlength=count) > 0))
        level = np.full(count, -np.inf)
        np.maximum.at(level, index, height[keep])
        # Calibrated visibility of each slice's two foot-track centres on the plane.
        centres = (np.arange(count) + 0.5) * step
        visible = np.ones(count, dtype=bool)
        for offset in (-capability.body_width_m / 4, capability.body_width_m / 4):
            x = centres * math.cos(angle) + offset * math.sin(angle)
            y = -centres * math.sin(angle) + offset * math.cos(angle)
            track = np.column_stack((x, y, np.zeros(count)))
            track[:, 2] = _plane_height(plane, track)
            seen = np.zeros(count, dtype=bool)
            for view in views:
                if view.usable:
                    seen |= view.project(track)[0]
            visible &= seen
        first_visible = next((i for i in range(count) if visible[i]), None)
        first = next((i for i in range(count) if covered[i]), None)
        if first is None or first_visible is None or first > first_visible:
            return TerrainProfile(bearing_deg, plane, used, step, None, 0.0, "last_covered_slice", None, (),
                                  tuple(covered))
        changes, limit, free, limit_change, previous = [], "corridor_end", end, None, first
        for i in range(first + 1, count):
            if not covered[i]:
                later = next((j for j in range(i + 1, count) if covered[j]), None)
                limit = ("drop_unmeasured" if later is not None
                         and level[later] < level[previous] - cfg.range_margin_m else "last_covered_slice")
                free = i * step
                break
            change = float(level[i] - level[previous])
            if change > capability.max_step_up_m or -change > capability.max_step_down_m:
                limit = "rise_beyond_capability" if change > 0 else "drop_beyond_capability"
                free, limit_change = i * step, change
                break
            if abs(change) > cfg.range_margin_m:
                changes.append((i * step, change))
            previous = i
        return TerrainProfile(bearing_deg, plane, used, step, first * step, free, limit, limit_change,
                              tuple(changes), tuple(covered))

    def _underfoot_samples(self):
        import numpy as np
        if "underfoot" not in self._samples:
            radius, step = self.geometry.footprint_radius_m, self.geometry.sample_spacing_m
            axis = np.linspace(-radius, radius, max(2, math.ceil(2 * radius / step) + 1))
            x, y = (grid.ravel() for grid in np.meshgrid(axis, axis, indexing="ij"))
            keep = x * x + y * y <= radius ** 2 + 1e-9
            self._samples["underfoot"] = np.column_stack((x[keep], y[keep], np.zeros(int(keep.sum()))))
        return self._samples["underfoot"]

    def _in_volume(self, points, bearing_deg: float, distance_m: float):
        """Measured points in the swept obstacle band; returns along-track distances.

        The volume is the straight walk and its end disc, plus the whole
        inflated start disc when the candidate turns in place first: a
        non-circular body inside the footprint circle sweeps that disc while
        turning, so any measured obstacle there blocks every turning candidate.
        """
        import numpy as np
        cfg = self.geometry
        radius = cfg.footprint_radius_m + cfg.safety_margin_m
        angle = math.radians(bearing_deg)
        s = points[:, 0] * math.cos(angle) - points[:, 1] * math.sin(angle)
        l = points[:, 0] * math.sin(angle) + points[:, 1] * math.cos(angle)
        inside = (((s >= 0) & (s <= distance_m) & (np.abs(l) <= radius))
                  | ((s - distance_m) ** 2 + l * l <= radius ** 2))
        if bearing_deg != 0:
            inside |= s * s + l * l <= radius ** 2
        return np.maximum(s[inside], 0.0)

    def assess_rig(self, calibrations: tuple[CameraCalibration, ...]) -> RigCoverage:
        """Report which candidate samples the calibrated views could observe at all.

        It needs no depth or attitude, so a rig can be assessed offline from
        calibration. A rig is supported when some candidate corridor has any
        observable sample; the observable fraction of each is reported.
        """
        calibrations = tuple(calibrations)
        if not calibrations or any(not isinstance(c, CameraCalibration) for c in calibrations):
            raise ContractError("rig assessment requires typed camera calibrations")
        key = fingerprint({"calibrations": [c.to_dict() for c in calibrations]})
        if self._coverage is None or self._coverage.calibration_sha256 != key:
            import numpy as np
            views = []
            for index, calibration in enumerate(calibrations):
                placeholder = SimpleNamespace(calibration=calibration, attitude_rp_deg=(0.0, 0.0))
                views.append(_FrameEvidence(placeholder, self.geometry, self.depth_no_return, depth=False))
            rows = []
            for bearing in self.geometry.bearings_deg:
                for distance in self.geometry.distances_m:
                    body, ground = self._corridor_samples(bearing, distance)
                    body_seen = np.zeros(len(body), dtype=bool)
                    ground_seen = np.zeros(len(ground), dtype=bool)
                    for view in views:
                        body_seen |= view.project(body)[0]
                        ground_seen |= view.project(ground)[0]
                    rows.append(CandidateCoverage(bearing, distance, len(body), int(body_seen.sum()),
                                                  len(ground), int(ground_seen.sum())))
            self._coverage = RigCoverage(self.geometry_sha256, key, tuple(rows))
        return self._coverage

    def validate_rig(self, frames: tuple[DepthFrame, ...]) -> None:
        """Separate missing capability from a genuinely obstructed corridor."""
        if any(f.attitude_rp_deg is None for f in frames):
            raise PerceptionCapabilityError("measured local sensing requires current IMU roll/pitch on every frame")
        coverage = self.assess_rig(tuple(f.calibration for f in frames))
        if coverage.supported:
            return
        error = PerceptionCapabilityError(
            "no calibrated view observes any part of any candidate corridor "
            f"(best candidate {coverage.best().fraction:.3f} of body samples in view); "
            "configure sensors that observe the candidate directions or another measured provider")
        error.coverage = coverage.to_dict()
        raise error

    def analyze(self, observation_id: str, frames: tuple[DepthFrame, ...]) -> GeometryAnalysis:
        import numpy as np
        frames = tuple(frames)
        if not frames or not observation_id or any(not isinstance(f, DepthFrame) for f in frames):
            raise ContractError("local perception needs current typed depth frames")
        if len({f.camera_id for f in frames}) != len(frames):
            raise ContractError("depth frames must have unique camera ids")
        self.validate_rig(frames)
        cfg = self.geometry
        evidence = tuple(_FrameEvidence(frame, cfg, self.depth_no_return) for frame in frames)
        reach = max(cfg.distances_m) + cfg.footprint_radius_m + cfg.safety_margin_m
        views = []
        for view in evidence:
            if view.usable:
                points = view.points()[0]
                views.append(points[np.hypot(points[:, 0], points[:, 1]) <= reach])
        cloud = np.concatenate(views) if views else np.zeros((0, 3))
        # Under a declared capability, heights are taken against each bearing's
        # local ground estimate; otherwise against the levelled support plane.
        terrain = (tuple(self._terrain_profile(cloud, bearing, evidence) for bearing in cfg.bearings_deg)
                   if self.capability is not None else ())
        planes = {row.bearing_deg: row.plane for row in terrain if row.plane is not None}

        def bands(height):
            # Body band blocks; below it: reported, never evaluated as passable.
            return (cloud[(height > cfg.ground_clearance_m) & (height <= cfg.body_height_m)],
                    cloud[(height > cfg.range_margin_m) & (height <= cfg.ground_clearance_m)],
                    cloud[height < -cfg.range_margin_m])
        levelled = bands(cloud[:, 2])

        def lifted(samples, plane):
            if plane is None:
                return samples
            return samples + np.column_stack((np.zeros((len(samples), 2)), _plane_height(plane, samples)))

        def observe_ground(points):
            index = np.full(len(points), -1)
            pixel_u = np.zeros(len(points), dtype=int)
            pixel_v = np.zeros(len(points), dtype=int)
            for number, view in enumerate(evidence):
                _, observed, ui, vi = view.ground(points)
                new = observed & (index < 0)
                index[new], pixel_u[new], pixel_v[new] = number, ui[new], vi[new]
            return GroundObservation(len(points), index, pixel_u, pixel_v)

        corridors, ground_rows, ahead = [], [], {}
        for bearing in cfg.bearings_deg:
            plane = planes.get(bearing)
            obstacles, low, below = levelled if plane is None else bands(cloud[:, 2] - _plane_height(plane, cloud))
            normal = None
            if plane is not None:
                normal = np.array([-plane[0], -plane[1], 1.0])
                normal /= np.linalg.norm(normal)
            longest = self._in_volume(obstacles, bearing, max(cfg.distances_m))
            ahead[bearing] = float(longest.min()) if len(longest) else None
            for distance in cfg.distances_m:
                body, ground = (lifted(samples, plane) for samples in self._corridor_samples(bearing, distance))
                observable = np.zeros(len(body), dtype=bool)
                free = np.zeros(len(body), dtype=bool)
                for view in evidence:
                    inside, evidence_free = view.free(body, normal)
                    observable |= inside
                    free |= evidence_free
                blocking = self._in_volume(obstacles, bearing, distance)
                unknown = int((observable & ~free).sum())
                ground_observation = observe_ground(ground)
                ground_rows.append(ground_observation)
                corridors.append(CorridorMeasurement(
                    bearing, distance, len(body), int(free.sum()), unknown, int((~observable).sum()),
                    int(len(blocking)), float(blocking.min()) if len(blocking) else None,
                    len(ground), ground_observation.observed_count,
                    "blocked" if len(blocking) else
                    "measured_clear" if unknown == 0 and free.any() else "unmeasured",
                    int(len(self._in_volume(low, bearing, distance))),
                    int(len(self._in_volume(below, bearing, distance)))))
        return GeometryAnalysis(observation_id, frames, evidence, tuple(corridors), tuple(ground_rows),
                                observe_ground(self._underfoot_samples()), ahead,
                                sum(not view.usable for view in evidence), self.geometry_sha256,
                                terrain=terrain)

    def perception(self, analysis: GeometryAnalysis, semantics: LocalSemantics | None = None) -> LocalPerception:
        candidates = [MotionCandidate("observe", analysis.observation_id, "observe"),
                      MotionCandidate("escalate", analysis.observation_id, "escalate")]
        profiles = {row.bearing_deg: row for row in analysis.terrain}
        assessments = []
        for corridor in analysis.corridors:
            terrain = None
            if self.capability is not None:
                # Executive-side eligibility replaces the clear-corridor rule;
                # only a semantic blocking class (what depth cannot see) vetoes.
                veto = (() if semantics is None
                        else semantics.vetoes(corridor.bearing_deg, corridor.distance_m))
                terrain = candidate_terrain(profiles[corridor.bearing_deg], corridor.distance_m,
                                            self.geometry, self.capability, veto)
                assessments.append(terrain)
            if terrain.eligible if terrain is not None else corridor.status == "measured_clear":
                candidates.append(MotionCandidate(
                    f"candidate_{len(candidates)}", analysis.observation_id, "move",
                    corridor.bearing_deg, corridor.distance_m, corridor.measured_free_fraction,
                    corridor.unobserved_fraction, analysis.obstacle_ahead[corridor.bearing_deg],
                    None if semantics is None else semantics.corridor(corridor.bearing_deg, corridor.distance_m),
                    terrain))
        return LocalPerception(analysis.observation_id, tuple(candidates), analysis.corridors,
                               tuple(f.sha256 for f in analysis.frames), analysis.geometry_sha256,
                               semantics, analysis.excluded_frames, capability=self.capability,
                               terrain=analysis.terrain, assessments=tuple(assessments))

    def measure(self, observation_id: str, frames: tuple[DepthFrame, ...],
                rgb_frames: tuple[RGBFrame, ...] = (), accounting: Any = None) -> LocalPerception:
        return self.perception(self.analyze(observation_id, frames))


class SemanticDepthProvider:
    """Primary profile: measured obstacle evidence plus learned RGB semantics.

    There is no depth-only fallback: a semantic preflight or inference failure
    is an error, and the geometry-only profile is a separately named ablation.
    """
    method_profile = "jev_measured_local"

    def __init__(self, geometry_provider: CalibratedDepthProvider, semantics: Any):
        if not isinstance(geometry_provider, CalibratedDepthProvider):
            raise ContractError("semantic fusion requires the calibrated geometry provider")
        if not callable(getattr(semantics, "fuse", None)):
            raise ContractError("semantic fusion requires a semantic perception component")
        self.geometry_provider, self.semantics = geometry_provider, semantics
        self.geometry = geometry_provider.geometry
        capability = geometry_provider.capability
        # A blocking class depth cannot see vetoes through the segmentation
        # model's own label names, listed in the declared capability.
        self.veto_labels = ({name: labels for name, labels in capability.semantic_blocking.items() if labels}
                            if capability is not None else {})
        if self.veto_labels:
            known = set(getattr(semantics, "class_names", ()))
            missing = sorted({label for labels in self.veto_labels.values() for label in labels} - known)
            if missing:
                raise PerceptionCapabilityError(f"capability semantic_blocking labels are not model classes: {missing}")

    @property
    def maximum_candidate_distance_m(self) -> float:
        return self.geometry_provider.maximum_candidate_distance_m

    def provenance(self) -> dict:
        return self.geometry_provider.provenance() | {"semantics": self.semantics.provenance}

    def assess_rig(self, calibrations):
        return self.geometry_provider.assess_rig(calibrations)

    def measure(self, observation_id: str, frames: tuple[DepthFrame, ...],
                rgb_frames: tuple[RGBFrame, ...] = (), accounting: Any = None) -> LocalPerception:
        analysis = self.geometry_provider.analyze(observation_id, frames)
        if self.veto_labels:
            semantics = self.semantics.fuse(analysis, tuple(rgb_frames), accounting, veto_labels=self.veto_labels)
        else:
            semantics = self.semantics.fuse(analysis, tuple(rgb_frames), accounting)
        return self.geometry_provider.perception(analysis, semantics)


class DepthHarnessAdapter(HarnessAdapter):
    """Measured Jev profiles: capture depth (and RGB) locally, export RGB globally.

    The adapter's information profile is its provider's: ``jev_measured_local``
    with learned RGB semantics, or the explicit ``jev_geometry_local`` ablation.
    """

    def __init__(self, sim: Any, ledger: Ledger, *, geometry: RobotGeometry,
                 provider: SensoryProvider | None = None, depth_no_return: str = "nothing_hit", **kwargs):
        super().__init__(sim, ledger, **kwargs)
        self.geometry = geometry
        # mapnav_eval documents depth as "inf where nothing is hit"; other
        # sensors must declare their own no-return semantics explicitly.
        self.provider = provider or CalibratedDepthProvider(geometry, depth_no_return=depth_no_return)
        if not callable(getattr(self.provider, "measure", None)):
            raise ContractError("a sensory provider must implement measure(observation_id, frames, ...)")
        profile = getattr(self.provider, "method_profile", None)
        if profile not in JEV_PROFILES:
            raise ContractError("a sensory provider must declare jev_measured_local or jev_geometry_local")
        self.method_profile = profile
        limit = getattr(self.provider, "maximum_candidate_distance_m", None)
        if limit is None or finite(limit, "maximum_candidate_distance_m", minimum=0) == 0:
            raise ContractError("a sensory provider must declare its maximum candidate distance")
        self.maximum_candidate_distance_m = float(limit)
        self._local_perception: LocalPerception | None = None
        provenance = getattr(self.provider, "provenance", None)
        self.ledger.record("sensor_profile_enabled", profile=self.method_profile,
                           geometry=asdict(geometry), global_inputs="RGB_calibration_relative_odometry",
                           provider=f"{type(self.provider).__module__}.{type(self.provider).__qualname__}",
                           provider_provenance=provenance() if callable(provenance) else None)

    def capture(self) -> Observation:
        self._ensure_open()
        self._latest = None
        self._local_perception = None
        operation_id = self.ledger.before_capture()
        received, completed = 0, False
        try:
            raw = self._capture(with_depth=True)
            received = len(raw.frames)
            if getattr(raw, "mode", None) != "rig" or getattr(raw, "turns", ()) or getattr(raw, "rescues", 0):
                self.ledger.unexpected_capture_motion(operation_id,
                    tuple(_turn(t) for t in getattr(raw, "turns", ())), rescues=int(getattr(raw, "rescues", 0)))
                raise ContractError("sensor capture requires stationary rig mode")
            start = finite(float(raw.t_start), "capture start time")
            end = finite(float(raw.t_end), "capture end time")
            if end < start or (self._last_sim_time is not None and start < self._last_sim_time - 1e-7):
                raise ContractError("capture time regressed")
            rgb_frames, depth_frames = [], []
            for native in raw.frames:
                # Build a fresh restricted wrapper: neither mutate a shared
                # native frame nor pass depth into the RGBFrame constructor.
                rgb = _frame(SimpleNamespace(camera_id=native.camera_id, t=native.t,
                    bearing_deg=native.bearing_deg, rgb=native.rgb, depth=None,
                    intrinsics=native.intrinsics, extrinsics=native.extrinsics, odom_pose=native.odom_pose))
                if not start - 1e-7 <= rgb.t_s <= end + 1e-7:
                    raise ContractError("frame timestamp outside capture interval")
                rgb_frames.append(rgb)
                depth_frames.append(DepthFrame.from_native(native, rgb.calibration))
            observation = Observation(uuid.uuid4().hex, tuple(rgb_frames), _odom(raw.odom_ref),
                                      end, self.ledger.clock())
            self.ledger.observe_environment_time(end)
            self._last_sim_time = end
            # Persist the images and depth before any local model consumes them,
            # so every perception inference is bound to recorded frames.
            for frame in depth_frames:
                if self.ledger.record_dir:
                    depth_record.write(self.ledger.record_dir / SENSORS_DIR, frame.depth_f32, frame.calibration.width,
                                       frame.calibration.height, frame.sha256)
            completed = True
            self.ledger.captured(operation_id, observation)
        except BaseException as exc:
            if not completed:
                self.ledger.capture_failed(operation_id, exc, views_received=received)
            raise
        try:
            perception = self.provider.measure(observation.id, tuple(depth_frames),
                                               rgb_frames=observation.frames, accounting=self.ledger)
            if not isinstance(perception, LocalPerception) or perception.observation_id != observation.id:
                raise ContractError("sensory provider returned a mismatched observation")
            if (perception.semantics is not None) != (self.method_profile == "jev_measured_local"):
                raise ContractError("sensory provider output does not match its declared profile")
        except BaseException as exc:
            # The capture stays recorded but unusable. Nothing is assumed clear;
            # there is no depth-only, RGB-controller or rig substitution.
            self.ledger.record("sensor_capability_rejected" if isinstance(exc, PerceptionCapabilityError)
                               else "local_perception_failed", operation_id=operation_id,
                               observation_id=observation.id, error_type=type(exc).__name__,
                               message=str(exc), coverage=getattr(exc, "coverage", None))
            raise
        self.ledger.record("local_perception", operation_id=operation_id, perception=perception.to_dict(),
                           depth_metadata=[{"camera_id": f.camera_id, "t_s": f.t_s, "sha256": f.sha256,
                                            "calibration": f.calibration.to_dict(),
                                            "attitude_rp_deg": f.attitude_rp_deg} for f in depth_frames])
        self._latest = observation
        self._local_perception = perception
        return observation

    def perception(self, observation_id: str) -> LocalPerception:
        if (self._local_perception is None or self._latest is None
                or self._local_perception.observation_id != observation_id
                or observation_id in self._consumed):
            raise ContractError("local perception is unavailable or stale")
        if self._stale_reason(self._latest, self.environment_time()) is not None:
            raise ContractError("local perception expired")
        return self._local_perception


def robot_geometry(geometry: Any) -> RobotGeometry:
    """Validate explicit robot/sensor geometry from configuration JSON."""
    if not isinstance(geometry, Mapping):
        raise ContractError("measured local sensing requires geometry with the robot's measured "
                            "footprint_radius_m, body_height_m, ground_clearance_m and "
                            "attitude_pivot_height_m")
    try:
        return RobotGeometry(**geometry)
    except TypeError as exc:
        raise ContractError(f"invalid robot geometry fields: {exc}") from None


def load_sensory_provider(spec: str | None, geometry: RobotGeometry,
                          options: Mapping[str, Any] | None = None, *,
                          semantics: Mapping[str, Any] | None = None,
                          depth_no_return: str = "nothing_hit",
                          capability: RobotCapability | None = None) -> SensoryProvider:
    """Default calibrated provider, or an explicitly named installed provider factory.

    With ``semantics`` configuration the default provider is the primary
    geometry-plus-RGB-semantics provider, preflighted here (assets, fingerprints,
    label metadata, dependencies and device) before any model or harness call.
    Without it, the provider is the explicit geometry-only ablation. A factory is
    called as ``factory(geometry=..., **options)``; it receives no simulator,
    map, route or evaluator handle and must declare its own profile. A declared
    ``capability`` enables the default provider's executive-side terrain
    evidence; an installed provider owns its perception and does not take it.
    """
    if spec is None:
        if options:
            raise ContractError("provider_options require an explicit provider")
        base = CalibratedDepthProvider(geometry, depth_no_return=depth_no_return, capability=capability)
        if semantics is None:
            return base
        from .semantics import load_semantic_perception
        return SemanticDepthProvider(base, load_semantic_perception(semantics, geometry=geometry))
    if semantics is not None or capability is not None:
        raise ContractError("an installed provider owns its own perception; do not pass semantics or a "
                            "capability with provider")
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise ContractError("sensory provider must be installed_module:function")
    module_name, function_name = spec.split(":")
    if not module_name or not function_name or "." in function_name:
        raise ContractError("sensory provider must name a top-level function")
    if options is not None and not isinstance(options, Mapping):
        raise ContractError("provider_options must be an object")
    if "geometry" in (options or {}):
        raise ContractError("provider_options cannot replace the robot geometry")
    factory = getattr(importlib.import_module(module_name), function_name)
    if not callable(factory):
        raise ContractError("sensory provider factory is not callable")
    provider = factory(geometry=geometry, **dict(options or {}))
    if not callable(getattr(provider, "measure", None)):
        raise ContractError("sensory provider factory did not return measure(observation_id, frames)")
    if getattr(provider, "method_profile", None) not in JEV_PROFILES:
        raise ContractError("an installed sensory provider must declare its Jev information profile")
    return provider


def connect_depth_harness(*, ledger: Ledger, socket_path: str, geometry: dict,
                          connect_timeout_s: float = 30, rpc_timeout_s: float = 120,
                          max_observation_age_s: float = 120,
                          max_observation_wall_age_s: float | None = None,
                          semantics: dict | None = None, depth_no_return: str = "nothing_hit",
                          provider: str | None = None,
                          provider_options: dict | None = None,
                          capability: RobotCapability | None = None) -> DepthHarnessAdapter:
    """Native connection for the measured Jev profiles.

    ``semantics`` selects the primary profile and is preflighted before the
    socket is opened; without it the adapter serves the geometry-only ablation.
    ``capability`` is the validated robot capability, passed explicitly by the
    caller (it is not an adapter-configuration option of this factory).
    """
    for value in (connect_timeout_s, rpc_timeout_s):
        if finite(value, "connection timeout", minimum=0) == 0:
            raise ContractError("connection timeouts must be positive")
    geometry_config = robot_geometry(geometry)
    if capability is not None and not isinstance(capability, RobotCapability):
        raise ContractError("pass the validated RobotCapability, not raw configuration")
    sensory_provider = load_sensory_provider(provider, geometry_config, provider_options,
                                             semantics=semantics, depth_no_return=depth_no_return,
                                             capability=capability)
    from mapnav_eval.sim.client import SimClient
    client = SimClient(socket_path, connect_timeout_s=connect_timeout_s, rpc_timeout_s=rpc_timeout_s)
    try:
        return DepthHarnessAdapter(client, ledger, geometry=geometry_config, own_client=True,
                                   provider=sensory_provider, max_observation_age_s=max_observation_age_s,
                                   max_observation_wall_age_s=max_observation_wall_age_s)
    except BaseException:
        client.close()
        raise
