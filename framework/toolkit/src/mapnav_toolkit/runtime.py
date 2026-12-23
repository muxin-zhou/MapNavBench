"""Immutable policy inputs, causal records and resource accounting.

No type in this module admits simulator placement, truth, depth or evaluation
metadata. Relative odometry uses REP-103 (radians, counter-clockwise positive);
camera and action bearings use degrees, clockwise positive.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .contracts import ContractError
from .records import atomic_bytes, write_json


class PerceptionCapabilityError(ContractError):
    """Configured sensing or local perception cannot provide its declared contract."""


class BudgetExceeded(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def finite(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ContractError(f"invalid {name}")
    return result


def fingerprint(data: bytes | Mapping[str, Any]) -> str:
    if not isinstance(data, bytes):
        data = json.dumps(data, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class OdomPose:
    t_s: float
    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self):
        for name in ("t_s", "x_m", "y_m", "yaw_rad"):
            finite(getattr(self, name), name)

    def distance_to(self, other: "OdomPose") -> float:
        return math.hypot(other.x_m - self.x_m, other.y_m - self.y_m)

    def to_dict(self) -> dict:
        return {**dataclasses.asdict(self), "frame": "relative_odometry",
                "yaw_convention": "radians, counter-clockwise positive"}


@dataclass(frozen=True)
class CameraCalibration:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_base_cam: tuple[tuple[float, ...], ...]
    camera_height_m: float
    pitch_deg: float
    yaw_offset_deg: float

    def __post_init__(self):
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContractError(f"invalid camera {name}")
        for name in ("fx", "fy", "camera_height_m"):
            if finite(getattr(self, name), name, minimum=0) == 0:
                raise ContractError(f"{name} must be positive")
        for name in ("cx", "cy", "pitch_deg", "yaw_offset_deg"):
            finite(getattr(self, name), name)
        matrix = tuple(tuple(finite(v, "T_base_cam") for v in row)
                       for row in self.T_base_cam)
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ContractError("T_base_cam must be a 4 by 4 matrix")
        if any(abs(a - b) > 1e-7 for a, b in zip(matrix[3], (0, 0, 0, 1))):
            raise ContractError("T_base_cam must be homogeneous")
        # A camera calibration must be a rigid transform, not a map warp.
        rotation = [row[:3] for row in matrix[:3]]
        for i in range(3):
            for j in range(3):
                dot = sum(rotation[k][i] * rotation[k][j] for k in range(3))
                if abs(dot - float(i == j)) > 1e-5:
                    raise ContractError("T_base_cam rotation is not orthonormal")
        r = rotation
        determinant = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                       - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                       + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
        if abs(determinant - 1) > 1e-5:
            raise ContractError("T_base_cam rotation changes orientation")
        object.__setattr__(self, "T_base_cam", matrix)

    def to_dict(self) -> dict:
        return {**dataclasses.asdict(self),
                "optical_frame": "x right, y down, z forward",
                "base_frame": "x forward, y left, z up",
                "pitch_convention": "degrees, down positive",
                "yaw_offset_convention": "degrees, counter-clockwise positive"}


@dataclass(frozen=True)
class RGBFrame:
    camera_id: str
    t_s: float
    bearing_deg: float
    rgb_png: bytes
    calibration: CameraCalibration
    odom: OdomPose

    def __post_init__(self):
        if not isinstance(self.camera_id, str) or not self.camera_id:
            raise ContractError("camera_id is required")
        if not isinstance(self.calibration, CameraCalibration) or not isinstance(self.odom, OdomPose):
            raise ContractError("frame requires typed calibration and relative odometry")
        finite(self.t_s, "frame time")
        finite(self.bearing_deg, "camera bearing")
        if not isinstance(self.rgb_png, bytes):
            raise ContractError("immutable RGB PNG bytes required")
        from PIL import Image
        try:
            with Image.open(io.BytesIO(self.rgb_png)) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise ContractError("RGBFrame requires RGB PNG content")
                if image.size != (self.calibration.width, self.calibration.height):
                    raise ContractError("RGB pixels and camera calibration differ")
                image.verify()
        except (OSError, SyntaxError) as exc:
            raise ContractError("invalid PNG content") from exc

    @property
    def sha256(self) -> str:
        return fingerprint(self.rgb_png)

    def policy_dict(self) -> dict:
        return {"camera_id": self.camera_id, "t_s": self.t_s,
                "bearing_deg": self.bearing_deg,
                "bearing_convention": "degrees, clockwise from capture heading",
                "image_sha256": self.sha256, "calibration": self.calibration.to_dict(),
                "odom": self.odom.to_dict()}


@dataclass(frozen=True)
class Observation:
    id: str
    frames: tuple[RGBFrame, ...]
    odom: OdomPose
    t_s: float
    captured_at: float

    def __post_init__(self):
        object.__setattr__(self, "frames", tuple(self.frames))
        if not self.id or not self.frames:
            raise ContractError("observation id and at least one view required")
        if not isinstance(self.odom, OdomPose) or any(not isinstance(f, RGBFrame) for f in self.frames):
            raise ContractError("observation requires RGBFrame and relative odometry types")
        if len({f.camera_id for f in self.frames}) != len(self.frames):
            raise ContractError("camera identifiers must be unique within a capture")
        finite(self.t_s, "observation time")
        finite(self.captured_at, "monotonic capture time")

    def policy_dict(self) -> dict:
        return {"id": self.id, "t_s": self.t_s, "odom": self.odom.to_dict(),
                "image_order": [f.camera_id for f in self.frames],
                "frames": [frame.policy_dict() for frame in self.frames]}


def wrap_deg(angle_deg: float, *, upper: bool = False) -> float:
    """An angle in degrees wrapped to [-180, 180), or to (-180, 180] with `upper` (half a turn is then +180, as the
    simulator's ``mapnav_eval.sim.api.wrap_deg`` gives; oracle_route's bearings use it). Kept beside that one: the
    method's recorded numbers were made with this arithmetic."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if upper and wrapped == -180.0 else wrapped


@dataclass(frozen=True)
class Action:
    bearing_deg: float
    distance_m: float
    observation_id: str

    def __post_init__(self):
        bearing = finite(self.bearing_deg, "action bearing")
        if not -180 <= bearing <= 180:
            raise ContractError("action bearing must be in [-180, 180] degrees")
        finite(self.distance_m, "action distance", minimum=0)
        if not isinstance(self.observation_id, str) or not self.observation_id:
            raise ContractError("an action requires its grounding observation id")


@dataclass(frozen=True)
class TurnResult:
    commanded_deg: float
    odom_turn_deg: float
    ending: str
    sim_time_s: float
    rescued: bool = False

    def __post_init__(self):
        for key in ("commanded_deg", "odom_turn_deg"):
            finite(getattr(self, key), key)
        finite(self.sim_time_s, "sim_time_s", minimum=0)
        if self.ending not in {"done", "timeout", "fell"}:
            raise ContractError("unrecognized turn ending")


@dataclass(frozen=True)
class WalkResult:
    commanded_m: float
    odom_distance_m: float
    net_turn_deg: float
    ending: str
    blocked_at_m: float | None
    rescued: bool
    sim_time_s: float

    def __post_init__(self):
        for key in ("commanded_m", "odom_distance_m", "sim_time_s"):
            finite(getattr(self, key), key, minimum=0)
        finite(self.net_turn_deg, "net_turn_deg")
        if self.blocked_at_m is not None:
            finite(self.blocked_at_m, "blocked_at_m", minimum=0)
        if self.ending not in {"done", "blocked", "stuck", "fell", "timeout"}:
            raise ContractError("unrecognized walk ending")


@dataclass(frozen=True)
class ExecutionResult:
    action: Action
    turn: TurnResult | None
    walk: WalkResult | None
    odom_before: OdomPose
    odom_after: OdomPose

    @property
    def distance_m(self) -> float:
        return self.odom_before.distance_to(self.odom_after)

    @property
    def ending(self) -> str:
        return self.walk.ending if self.walk else (self.turn.ending if self.turn else "done")

    def policy_dict(self) -> dict:
        result = dataclasses.asdict(self)
        result["body_displacement_m"] = self.distance_m
        result["turn_convention"] = "degrees, counter-clockwise positive"
        return result


@dataclass(frozen=True)
class BudgetLimits:
    """Shared computational/robot limits, never derived from drawing lengths.

    A run under the benchmark caps (the runner's ``--caps``) takes max_wall_s,
    max_distance_m (the cap max_walk_m), max_model_calls and max_cost_usd from
    them (``mapnav_agent.config.ledger_limits``); the other fields are the
    harness's (it may derive its action and capture counts from its budgets with
    these defaults as floors). max_distance_m None
    is no distance limit: the runner gives the walk cap null, as the episode's
    walk cap is the simulator's alone, never told the method. The defaults are
    the limits of a run without caps (a hand run). The wall time and the model
    calls restate the cap table (``mapnav_eval.run_config.COMPARISON_CAPS``,
    owner decision O42 and fw-70: 1.5 h, 600 calls; the runner's tests hold them equal, as
    the toolkit never imports the evaluation side); there is no cost default;
    the distance, 700 m, is a hand run's own bound (the protocol's walk cap is
    each episode's, owner decision O31). The action and capture counts are the
    structural maximum of the human-map-3 navigator's loops
    (``derive_budget_limits`` in
    ``git show 11f999b:human-map-3/src/human_map3/navigation.py``); no code here
    derives them. A smaller explicit value is a visible early-stop choice.
    max_model_calls counts the model calls charged on the ledger
    (``before_model_attempt``): every model call of a trip, the frontier
    calls (mapnav_agent.events.RecordedGateway) and the decision-model calls
    (``blocked_check``, hm_rd's step check; mapnav_agent.loop.charge_model_call).
    Environment (sensor) time is tracked separately from wall time and is
    limited only when configured.
    """
    max_actions: int = 1440
    max_captures: int = 776
    max_model_calls: int = 600
    max_wall_s: float = 5400.0
    max_distance_m: float | None = 700.0
    max_environment_s: float | None = None
    # Observed stop thresholds only. Tokens: unknown usage blocks the next model call. Cost: the sum of the priced
    # calls (those that report a cost) stops the trip at the threshold; an unpriced call (a decision model reports
    # tokens, not cost) is a gap in the usage, counted (summary ``calls_without_cost``), never a stop.
    max_tokens: int | None = None
    max_cost_usd: float | None = None

    def __post_init__(self):
        for name in ("max_actions", "max_captures", "max_model_calls", "max_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ContractError(f"{name} must be a positive integer")
        for name in ("max_wall_s", "max_distance_m", "max_environment_s", "max_cost_usd"):
            value = getattr(self, name)
            if value is not None and finite(value, name, minimum=0) == 0:
                raise ContractError(f"{name} must be positive")


class Ledger:
    """Charge attempts before effects; persist each event before returning.

    A directory contains independent atomic event documents and a replaceable
    summary. Events form a SHA-256 chain. The most recent summary can lag events
    after a process crash; events are authoritative. A new run never overwrites
    an existing record directory. This is an integrity trail, not a signature.
    """

    def __init__(self, limits: BudgetLimits | None = None,
                 record_dir: str | Path | None = None, *,
                 clock: Callable[[], float] = time.monotonic,
                 fingerprints: Mapping[str, str] | None = None):
        self.limits = limits or BudgetLimits()
        self.clock = clock
        self.started_at = clock()
        self.run_id = uuid.uuid4().hex
        self.record_dir = Path(record_dir) if record_dir is not None else None
        self._lock = threading.RLock()
        self._events: list[dict] = []
        self._tail = "0" * 64
        self._counts = {"actions": 0, "turns": 0, "walks": 0, "captures": 0,
                        "views": 0, "model_calls": 0, "model_failures": 0}
        self._unexpected_motion = False
        self._distance_m = 0.0
        self._commanded_distance_m = 0.0
        self._distance_unknown = False
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._cost_usd = 0.0
        self._unknown_tokens = False
        self._unknown_cost = False
        self._calls_without_cost = 0
        self._unknown_input = False
        self._unknown_output = False
        # Per-stage usage keeps differently priced/informed deciders separable,
        # e.g. global VLM stages versus the measured local Jev choice.
        self._stages: dict[str, dict[str, Any]] = {}
        self._inflight_models: dict[tuple[str, int], str] = {}
        # Local neural perception runs on the robot side. It is neither an API
        # call nor free: each inference, failure and latency is recorded, while
        # provider token/cost usage does not exist and stays null.
        self._perception: dict[str, dict[str, Any]] = {}
        self._perception_counts = {"inferences": 0, "failures": 0}
        self._inflight_perception: dict[str, str] = {}
        # Environment (sensor/simulator) time from public timestamps, distinct
        # from the monotonic wall clock used for inference and resources.
        self._environment_first: float | None = None
        self._environment_last: float | None = None
        self._termination: str | None = None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            if any(self.record_dir.iterdir()):
                raise ContractError("run record directory must be empty")
            try:
                (self.record_dir / "events").mkdir()
            except FileExistsError as exc:
                raise ContractError("record directory is already owned by another run") from exc
        self.record("run_started", limits=dataclasses.asdict(self.limits),
                    fingerprints=dict(fingerprints or {}))

    def _serializable(self, value: Any) -> Any:
        if dataclasses.is_dataclass(value):
            return self._serializable(dataclasses.asdict(value))
        if isinstance(value, bytes):
            return {"sha256": fingerprint(value), "byte_length": len(value)}
        if isinstance(value, Mapping):
            return {str(k): self._serializable(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [self._serializable(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        return value

    def record(self, kind: str, **data) -> dict:
        with self._lock:
            event = {"sequence": len(self._events), "run_id": self.run_id,
                     "kind": kind, "elapsed_s": self.clock() - self.started_at,
                     "previous_sha256": self._tail, "data": self._serializable(data)}
            event["sha256"] = fingerprint(event)
            if self.record_dir:
                write_json(self.record_dir / "events" / f"{event['sequence']:08d}.json", event, sort_keys=True,
                           strict=True)
            self._events.append(event)
            self._tail = event["sha256"]
            if self.record_dir:
                write_json(self.record_dir / "summary.json", self.summary(), sort_keys=True, strict=True)
            return json.loads(json.dumps(event))

    @property
    def events(self) -> tuple[dict, ...]:
        # Copy through JSON so callers cannot mutate the authoritative chain.
        return tuple(json.loads(json.dumps(event)) for event in self._events)

    def summary(self) -> dict:
        return {"run_id": self.run_id, "elapsed_s": self.clock() - self.started_at,
                "counts": dict(self._counts), "distance_m": None if self._distance_unknown else self._distance_m,
                "known_distance_m": self._distance_m,
                "distance_definition": "sum of reported per-walk odometry displacement; not path length",
                "commanded_distance_m": self._commanded_distance_m,
                "unexpected_capture_motion": self._unexpected_motion,
                "input_tokens": None if self._unknown_input else self._input_tokens,
                "output_tokens": None if self._unknown_output else self._output_tokens,
                "total_tokens": None if self._unknown_tokens else self._total_tokens,
                "known_total_tokens": self._total_tokens,
                "cost_usd": None if self._unknown_cost else self._cost_usd,
                "known_cost_usd": self._cost_usd,
                "calls_without_cost": self._calls_without_cost,
                "usage_unknown_stages": sorted(name for name, row in self._stages.items() if row["usage_unknown"]),
                "usage_pending": len(self._inflight_models),
                "model_usage_by_stage": self._stage_summary(),
                "perception": self._perception_summary(),
                "environment_elapsed_s": self._environment_elapsed(),
                "time_definition": "elapsed_s is monotonic wall time; environment_elapsed_s spans public "
                                   "sensor/odometry timestamps and excludes nothing it did not observe",
                "limits": dataclasses.asdict(self.limits),
                "threshold_semantics": "tokens and USD are reported-usage stop thresholds, not guaranteed caps; "
                                       "USD sums the priced calls, the unpriced ones are counted in "
                                       "calls_without_cost",
                "termination": self._termination, "event_count": len(self._events),
                "event_tail_sha256": self._tail}

    _STAGE_QUANTITIES = ("input_tokens", "output_tokens", "total_tokens", "cost_usd", "elapsed_s")

    def _stage(self, stage: str) -> dict[str, Any]:
        return self._stages.setdefault(stage, {
            "calls": 0, "failures": 0,
            **{name: 0.0 if name in ("cost_usd", "elapsed_s") else 0 for name in self._STAGE_QUANTITIES},
            "unknown": {name: False for name in self._STAGE_QUANTITIES}, "unpriced": 0, "usage_unknown": False})

    def _stage_summary(self) -> dict:
        # Unknown stays null; known partial sums are reported separately.
        return {stage: {"calls": row["calls"], "failures": row["failures"],
                        **{name: None if row["unknown"][name] else row[name]
                           for name in self._STAGE_QUANTITIES},
                        "known_total_tokens": row["total_tokens"], "known_cost_usd": row["cost_usd"]}
                for stage, row in self._stages.items()}

    def _perception_summary(self) -> dict:
        return {"inferences": self._perception_counts["inferences"],
                "failures": self._perception_counts["failures"],
                "pending": len(self._inflight_perception),
                "by_model": {key: {"role": row["role"], "calls": row["calls"], "failures": row["failures"],
                                   "elapsed_s": None if row["elapsed_unknown"] else row["elapsed_s"],
                                   "known_elapsed_s": row["elapsed_s"], "input_tokens": None,
                                   "output_tokens": None, "cost_usd": None}
                             for key, row in self._perception.items()},
                "usage_semantics": "local neural inference: measured wall latency per call; provider token "
                                   "and monetary usage are not reported and stay null"}

    def _environment_elapsed(self) -> float | None:
        if self._environment_first is None:
            return None
        return self._environment_last - self._environment_first

    def observe_environment_time(self, t_s: float) -> None:
        """Track public sensor/odometry time; regressions are contract errors."""
        t_s = finite(t_s, "environment time")
        with self._lock:
            if self._environment_last is not None and t_s < self._environment_last - 1e-7:
                raise ContractError("environment time moved backwards")
            if self._environment_first is None:
                self._environment_first = t_s
            self._environment_last = t_s if self._environment_last is None else max(self._environment_last, t_s)

    def check(self) -> None:
        if self._termination is not None:
            raise BudgetExceeded("run_already_finished")
        if self._unexpected_motion:
            raise BudgetExceeded("unpermitted_capture_motion")
        if self.clock() - self.started_at >= self.limits.max_wall_s:
            raise BudgetExceeded("wall_time_limit")
        elapsed = self._environment_elapsed()
        if (self.limits.max_environment_s is not None and elapsed is not None
                and elapsed >= self.limits.max_environment_s):
            raise BudgetExceeded("environment_time_limit")
        if self._distance_unknown:
            raise BudgetExceeded("distance_usage_unknown")
        if self.limits.max_distance_m is not None and self._distance_m > self.limits.max_distance_m:
            raise BudgetExceeded("distance_limit")
        if self.limits.max_tokens is not None:
            if self._unknown_tokens:
                raise BudgetExceeded("token_usage_unknown")
            if self._total_tokens >= self.limits.max_tokens:
                raise BudgetExceeded("token_threshold")
        if self.limits.max_cost_usd is not None and self._cost_usd >= self.limits.max_cost_usd:
            raise BudgetExceeded("cost_threshold")      # the priced calls' sum; an unpriced call is no stop

    def before_capture(self) -> str:
        with self._lock:
            self.check()
            if self._counts["captures"] >= self.limits.max_captures:
                raise BudgetExceeded("capture_limit")
            self._counts["captures"] += 1
            operation_id = uuid.uuid4().hex
            self.record("capture_started", operation_id=operation_id)
            return operation_id

    def captured(self, operation_id: str, observation: Observation) -> None:
        self._counts["views"] += len(observation.frames)
        if self.record_dir:
            for frame in observation.frames:
                atomic_bytes(self.record_dir / "images" / f"{frame.sha256}.png", frame.rgb_png)
        self.record("capture_completed", operation_id=operation_id,
                    observation=observation.policy_dict())
        self.check()

    def capture_failed(self, operation_id: str, error: BaseException, *, views_received: int = 0) -> None:
        self._counts["views"] += views_received
        self.record("capture_failed", operation_id=operation_id,
                    error_type=type(error).__name__, views_received=views_received)

    def unexpected_capture_motion(self, operation_id: str,
                                  turns: tuple[TurnResult, ...], *, rescues: int = 0) -> None:
        """Account a provider contract violation after receiving its reports.

        Rig capture must never move. If a provider violates that promise, retain
        the reported hidden primitives, mark the run unusable, and stop. This
        cannot retroactively reserve resources for an untrusted provider.
        """
        self._unexpected_motion = True
        self._counts["actions"] += len(turns)
        self._counts["turns"] += len(turns)
        self.record("unpermitted_capture_motion", operation_id=operation_id,
                    turns=turns, rescues=rescues,
                    complete_action_count=bool(turns) and not rescues)

    def before_action(self, kind: str, *, distance_m: float = 0.0, **details) -> str:
        if kind not in {"turn", "walk"}:
            raise ContractError("a primitive must be turn or walk")
        distance_m = finite(distance_m, "commanded distance", minimum=0)
        with self._lock:
            self.check()
            if self._counts["actions"] >= self.limits.max_actions:
                raise BudgetExceeded("action_limit")
            if (self.limits.max_distance_m is not None
                    and self._distance_m + distance_m > self.limits.max_distance_m):
                raise BudgetExceeded("distance_reservation")
            self._counts["actions"] += 1
            self._counts[kind + "s"] += 1
            self._commanded_distance_m += distance_m
            operation_id = uuid.uuid4().hex
            self.record("primitive_started", operation_id=operation_id,
                        primitive=kind, distance_m=distance_m, **details)
            return operation_id

    def action_completed(self, operation_id: str, report: TurnResult | WalkResult) -> None:
        if isinstance(report, WalkResult):
            self._distance_m += report.odom_distance_m
        self.record("primitive_completed", operation_id=operation_id, report=report)
        self.check()

    def action_failed(self, operation_id: str, error: BaseException, *,
                      distance_m: float | None = None, was_walk: bool = False) -> None:
        if was_walk:
            if distance_m is None:
                self._distance_unknown = True
            else:
                self._distance_m += finite(distance_m, "failed walk displacement", minimum=0)
        self.record("primitive_failed", operation_id=operation_id,
                    error_type=type(error).__name__, distance_m=distance_m)

    def before_model_attempt(self, stage: str, attempt: int, *, within: str | None = None) -> None:
        """Charge one model attempt before it is sent. One attempt is open at a time, except one made inside another
        stage's open call: ``within`` names that stage (a tool that asks a model while the call that asked for the tool
        is open, owner decision O85), and the attempt is then charged beside that one open attempt, never beside another."""
        with self._lock:
            self.check()
            if self._counts["model_calls"] >= self.limits.max_model_calls:
                raise BudgetExceeded("model_call_limit")
            open_stages = [open_stage for open_stage, _ in self._inflight_models]
            if open_stages and (within is None or within == stage or open_stages != [within]):
                raise ContractError("finish previous model attempt before another call")
            self._counts["model_calls"] += 1
            self._stage(stage)["calls"] += 1
            operation_id = uuid.uuid4().hex
            self._inflight_models[(stage, attempt)] = operation_id
            self.record("model_attempt_started", operation_id=operation_id,
                        stage=stage, attempt=attempt)

    def cancel_model_attempt(self, stage: str, attempt: int) -> None:
        """Roll back the charged attempt ``(stage, attempt)`` that was never sent (its caller failed between the
        charge and the request): its count is taken back and the cancellation is an event of the chain."""
        with self._lock:
            operation_id = self._inflight_models.pop((stage, attempt), None)
            if operation_id is None:
                raise ContractError("no charged model attempt to cancel")
            self._counts["model_calls"] -= 1
            self._stage(stage)["calls"] -= 1
            self.record("model_attempt_cancelled", operation_id=operation_id, stage=stage, attempt=attempt)

    @staticmethod
    def _usage_number(value: Any, key: str, *, integral: bool = False):
        if value is None:
            return None
        numeric = finite(value, key, minimum=0)
        if integral and numeric != int(numeric):
            raise ContractError(f"{key} must be an integer")
        return int(numeric) if integral else numeric

    def record_model_attempt(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            if len(self._inflight_models) == 1:
                key, operation_id = next(iter(self._inflight_models.items()))
                if record.get("stage", key[0]) != key[0] or record.get("attempt", key[1]) != key[1]:
                    raise ContractError("model result does not match charged attempt")
            elif self._inflight_models:     # one made inside another stage's open call (``within``): each names its own
                key = (record.get("stage"), record.get("attempt"))
                operation_id = self._inflight_models.get(key)
                if operation_id is None:
                    raise ContractError("model result does not match charged attempt")
            else:
                raise ContractError("model result has no unique charged attempt")
            usage = record.get("usage") or {}
            if dataclasses.is_dataclass(usage):
                usage = dataclasses.asdict(usage)
            i = self._usage_number(usage.get("input_tokens"), "input_tokens", integral=True)
            o = self._usage_number(usage.get("output_tokens"), "output_tokens", integral=True)
            total = self._usage_number(usage.get("total_tokens"), "total_tokens", integral=True)
            if total is None and i is not None and o is not None:
                total = i + o  # Cached input/reasoning, if supplied, are already included.
            cost = self._usage_number(usage.get("cost_usd"), "cost_usd")
            if self._stage(key[0])["usage_unknown"]:      # its stage's figures are not known (record_usage_unknown): never priced
                cost = None
            self._input_tokens += i or 0
            self._output_tokens += o or 0
            self._total_tokens += total or 0
            self._cost_usd += cost or 0.0
            self._unknown_input |= i is None
            self._unknown_output |= o is None
            self._unknown_tokens |= total is None
            self._unknown_cost |= cost is None
            self._calls_without_cost += cost is None
            self._counts["model_failures"] += int(bool(record.get("error")))
            elapsed = record.get("elapsed_s")
            if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                    or not math.isfinite(elapsed) or elapsed < 0):
                elapsed = None  # A missing latency report is unknown, not zero.
            row = self._stage(key[0])
            row["failures"] += int(bool(record.get("error")))
            row["unpriced"] += cost is None
            for name, value in (("input_tokens", i), ("output_tokens", o), ("total_tokens", total),
                                ("cost_usd", cost), ("elapsed_s", elapsed)):
                row[name] += value or 0
                row["unknown"][name] |= value is None
            del self._inflight_models[key]
            self.record("model_attempt_completed", operation_id=operation_id, record=dict(record))
            self.check()

    def record_session_rest(self, stage: str, usage: Mapping[str, Any]) -> None:
        """Charge what a model session spent that none of its calls took up: a client that tells its session's totals at the end
        (mip_nav's seats), above the sum of its calls'. Its tokens and cost go on the totals and on ``stage``'s row, and it counts
        no call; a value not told adds nothing. It is an event of the chain. The caller checks the caps after it."""
        with self._lock:
            i = self._usage_number(usage.get("input_tokens"), "input_tokens", integral=True)
            o = self._usage_number(usage.get("output_tokens"), "output_tokens", integral=True)
            cost = self._usage_number(usage.get("cost_usd"), "cost_usd")
            if self._stage(stage)["usage_unknown"]:       # its stage's figures are not known (record_usage_unknown): never priced
                cost = None
            total = (i or 0) + (o or 0)
            self._input_tokens += i or 0
            self._output_tokens += o or 0
            self._total_tokens += total
            self._cost_usd += cost or 0.0
            row = self._stage(stage)
            for name, value in (("input_tokens", i), ("output_tokens", o), ("total_tokens", total), ("cost_usd", cost)):
                row[name] += value or 0
            self.record("model_session_rest", stage=stage, usage=dict(usage))

    def record_usage_unknown(self, stage: str, reason: str) -> None:
        """What ``stage``'s calls used, as charged so far, is not known after all: the client whose figures they were keeps the
        real ones in a record of its own, and that record was not there (mip_nav's Claude seat without the CLI's session file). The
        totals' and the stage's tokens and cost become unknown (null); the stage's partial cost leaves the priced sum
        (``known_cost_usd``: the other stages' priced calls only; the stage's own stays in its ``known_cost_usd``); its priced calls
        join the calls without a cost; a later call or session rest of the stage is never priced; and the summary names the stage
        (``usage_unknown_stages``), which ``mapnav_runner.scoring.caps_check`` reads as an unknown cost. Once per stage. It is an
        event of the chain, with ``reason``."""
        with self._lock:
            row = self._stage(stage)
            if row["usage_unknown"]:
                return
            row["usage_unknown"] = True
            self._unknown_input = self._unknown_output = self._unknown_tokens = self._unknown_cost = True
            row["unknown"].update({name: True for name in ("input_tokens", "output_tokens", "total_tokens", "cost_usd")})
            self._cost_usd = max(self._cost_usd - row["cost_usd"], 0.0)     # float order never leaves it below zero
            self._calls_without_cost += row["calls"] - row["unpriced"]
            row["unpriced"] = row["calls"]
            self.record("model_usage_unknown", stage=stage, reason=reason)

    def before_perception_inference(self, role: str, model: str) -> str:
        """Charge one local perception inference before it runs."""
        if not isinstance(role, str) or not role or not isinstance(model, str) or not model:
            raise ContractError("perception inference requires a role and a model identity")
        with self._lock:
            self.check()
            if self._inflight_perception:
                raise ContractError("finish the previous perception inference before another")
            if model in self._perception and self._perception[model]["role"] != role:
                raise ContractError("one perception model identity cannot serve two roles")
            row = self._perception.setdefault(model, {"role": role, "calls": 0, "failures": 0,
                                                      "elapsed_s": 0.0, "elapsed_unknown": False})
            self._perception_counts["inferences"] += 1
            row["calls"] += 1
            operation_id = uuid.uuid4().hex
            self._inflight_perception[operation_id] = model
            self.record("perception_inference_started", operation_id=operation_id, role=role, model=model)
            return operation_id

    def record_perception_inference(self, operation_id: str, record: Mapping[str, Any]) -> None:
        with self._lock:
            model = self._inflight_perception.pop(operation_id, None)
            if model is None:
                raise ContractError("perception result has no charged inference")
            row = self._perception[model]
            failed = bool(record.get("error"))
            row["failures"] += int(failed)
            self._perception_counts["failures"] += int(failed)
            elapsed = record.get("elapsed_s")
            if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                    or not math.isfinite(elapsed) or elapsed < 0):
                row["elapsed_unknown"] = True
            else:
                row["elapsed_s"] += float(elapsed)
            self.record("perception_inference_completed", operation_id=operation_id, record=dict(record))

    def finish(self, reason: str, **data) -> dict:
        if self._termination is None:
            self._termination = reason
            # A crash or interrupted model invocation has unavailable usage.
            if self._inflight_models:
                self._unknown_input = self._unknown_output = True
                self._unknown_tokens = self._unknown_cost = True
                self._calls_without_cost += len(self._inflight_models)
                for stage, _ in self._inflight_models:
                    self._stage(stage)["unknown"].update(dict.fromkeys(self._STAGE_QUANTITIES, True))
            for model in self._inflight_perception.values():
                self._perception[model]["elapsed_unknown"] = True
            self.record("run_finished", reason=reason, **data)
        return self.summary()
