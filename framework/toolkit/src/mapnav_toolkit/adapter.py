"""RGB-only adapter for the native ``mapnav_eval`` method API.

The evaluator owns placement/reset and success scoring. Only bound method-side
operations are retained here. No world coordinates, environment metadata,
depth-derived distances, privileged paths or evaluator outputs are read.
"""
from __future__ import annotations

import io
import uuid
from dataclasses import asdict
from typing import Any, Callable

from .runtime import (Action, CameraCalibration, ContractError,
                      ExecutionResult, Ledger, Observation, OdomPose, RGBFrame,
                      TurnResult, WalkResult, finite)


def _odom(raw: Any) -> OdomPose:
    """Extract exactly the relative odometry fields of a harness reply; no ``asdict`` pass-through."""
    return OdomPose(float(raw.t), float(raw.x), float(raw.y), float(raw.yaw))


def _calibration(frame: Any) -> CameraCalibration:
    intr, extr = frame.intrinsics, frame.extrinsics
    return CameraCalibration(width=int(intr.width), height=int(intr.height),
                             fx=float(intr.fx), fy=float(intr.fy),
                             cx=float(intr.cx), cy=float(intr.cy),
                             T_base_cam=extr.T_base_cam,
                             camera_height_m=float(extr.camera_height_m),
                             pitch_deg=float(extr.pitch_deg),
                             yaw_offset_deg=float(extr.yaw_offset_deg))


def _frame(raw: Any) -> RGBFrame:
    # Refuse a misconfigured provider, even though dropping the field would also
    # prevent policy leakage. A provider must honor with_depth=False explicitly.
    if getattr(raw, "depth", None) is not None:
        raise ContractError("RGB-only capture returned forbidden depth")
    from PIL import Image
    rgb = raw.rgb
    if isinstance(rgb, Image.Image):
        image = rgb.copy()
        if image.mode != "RGB":
            raise ContractError("capture must return raw RGB, not labels or RGBA")
    else:
        if (getattr(rgb, "ndim", None) != 3 or len(rgb.shape) != 3
                or rgb.shape[2] != 3 or str(getattr(rgb, "dtype", None)) != "uint8"):
            raise ContractError("capture RGB must have H x W x 3 uint8 layout")
        image = Image.fromarray(rgb, mode="RGB")
    buffer = io.BytesIO()
    # Re-encode only RGB pixels; original PNG metadata/source paths never enter
    # the model attachment or policy envelope.
    image.save(buffer, format="PNG")
    return RGBFrame(str(raw.camera_id), float(raw.t), float(raw.bearing_deg),
                    buffer.getvalue(), _calibration(raw), _odom(raw.odom_pose))


def _turn(raw: Any) -> TurnResult:
    return TurnResult(float(raw.commanded_deg), float(raw.odom_turn_deg),
                      str(raw.ending), float(raw.sim_time_s), bool(raw.rescued))


def _walk(raw: Any) -> WalkResult:
    return WalkResult(float(raw.commanded_m), float(raw.odom_distance_m),
                      float(raw.net_turn_deg), str(raw.ending),
                      None if raw.blocked_at_m is None else float(raw.blocked_at_m),
                      bool(raw.rescued), float(raw.sim_time_s))


class HarnessAdapter:
    """Consume an already-reset harness client (``mapnav_eval.sim.client``) through its permitted calls only.

    The adapter is a guard against accidental information leakage, not a Python
    security sandbox. A caller-supplied simulator must uphold native relative
    odometry and unmodified RGB conventions. Local recovery belongs to policy,
    not to this adapter. Depth is used solely inside the common safety executor.
    This RGB-only information profile serves the explicit RGB-local comparison;
    the primary measured profile uses ``perception.DepthHarnessAdapter``.
    """
    method_profile = "rgb_visual_local"

    def __init__(self, sim: Any, ledger: Ledger, *, own_client: bool = False,
                 max_observation_age_s: float = 120.0,
                 max_observation_wall_age_s: float | None = None,
                 stop: Callable[[], None] | None = None):
        self.ledger = ledger
        # Freshness is measured in the environment's own public time base
        # (capture and odometry timestamps). A simulator that pauses during
        # inference therefore keeps its views fresh by measurement, not by
        # assumption; a real-time clock ages them. A wall-clock bound is a
        # separate, explicit option for deployments that require one.
        self.max_observation_age_s = finite(max_observation_age_s,
                                           "max_observation_age_s", minimum=0)
        if self.max_observation_age_s == 0:
            raise ContractError("observation age must be positive")
        self.max_observation_wall_age_s = (None if max_observation_wall_age_s is None else
                                           finite(max_observation_wall_age_s,
                                                  "max_observation_wall_age_s", minimum=0))
        if self.max_observation_wall_age_s == 0:
            raise ContractError("wall-clock observation age must be positive")
        # Deliberately retain only these bound methods; never retain sim itself,
        # a launch handle, reset, run_log, evaluator, oracle, or scene config.
        self._capture = sim.capture_views
        self._turn = sim.turn
        self._walk = sim.walk
        self._odometry = sim.odometry
        self._open_door = getattr(sim, "open_door", None)    # the door action, where the simulator offers it (fw-27)
        self._close_client = getattr(sim, "close", None) if own_client else None
        self._stop = stop
        self._closed = False
        self._latest: Observation | None = None
        self._last_sim_time: float | None = None
        self._consumed: set[str] = set()
        self.ledger.record("adapter_ready", adapter="mapnav_harness_c4",
                           input_profile="rgb_calibration_relative_odometry",
                           capture_mode="rig", owns_connection=own_client,
                           has_emergency_stop=stop is not None,
                           max_observation_age_s=self.max_observation_age_s,
                           observation_age_clock="environment_odometry_timestamps",
                           max_observation_wall_age_s=self.max_observation_wall_age_s)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ContractError("adapter is closed")
        self.ledger.check()

    def environment_time(self) -> float:
        """Current public environment time from the bound relative-odometry call."""
        self._ensure_open()
        now = _odom(self._odometry()).t_s
        self.ledger.observe_environment_time(now)
        return now

    def _stale_reason(self, observation: Observation, environment_now: float) -> str | None:
        age = environment_now - observation.t_s
        if age < -1e-7 or age > self.max_observation_age_s:
            return "environment_age"
        if (self.max_observation_wall_age_s is not None
                and self.ledger.clock() - observation.captured_at > self.max_observation_wall_age_s):
            return "wall_age"
        return None

    def capture(self) -> Observation:
        self._ensure_open()
        # Once a new capture is attempted, old visual evidence may no longer be
        # used after a failed or partial capture.
        self._latest = None
        operation_id = self.ledger.before_capture()
        received = 0
        completed = False
        try:
            raw = self._capture(with_depth=False)
            received = len(raw.frames)
            # The common experiment rig captures all cameras in one step. Turn
            # mode includes hidden primitive actions; refuse it explicitly.
            if getattr(raw, "mode", None) != "rig" or getattr(raw, "turns", ()) or getattr(raw, "rescues", 0):
                turns = tuple(_turn(report) for report in getattr(raw, "turns", ()))
                self.ledger.unexpected_capture_motion(operation_id, turns,
                                                      rescues=int(getattr(raw, "rescues", 0)))
                raise ContractError("capture performed unaccounted motion or rescue")
            start = finite(float(raw.t_start), "capture start time")
            end = finite(float(raw.t_end), "capture end time")
            if end < start or (self._last_sim_time is not None and start < self._last_sim_time - 1e-7):
                raise ContractError("capture time regressed")
            frames = tuple(_frame(frame) for frame in raw.frames)
            if any(not start - 1e-7 <= f.t_s <= end + 1e-7 for f in frames):
                raise ContractError("frame timestamp is outside capture interval")
            observation = Observation(uuid.uuid4().hex, frames, _odom(raw.odom_ref),
                                      end, self.ledger.clock())
            self._last_sim_time = end
            self.ledger.observe_environment_time(end)
            # Persist actual images and the complete safe metadata before any
            # model or policy consumes this observation.
            completed = True
            self.ledger.captured(operation_id, observation)
            self._latest = observation
            return observation
        except BaseException as exc:
            if not completed:
                self.ledger.capture_failed(operation_id, exc, views_received=received)
            raise

    def execute(self, action: Action) -> ExecutionResult:
        self._ensure_open()
        if not isinstance(action, Action):
            raise ContractError("execute requires an Action, not arbitrary simulator arguments")
        if (self._latest is None or action.observation_id != self._latest.id
                or action.observation_id in self._consumed):
            raise ContractError("action must use the latest unconsumed observation")
        before = _odom(self._odometry())
        self.ledger.observe_environment_time(before.t_s)
        stale = self._stale_reason(self._latest, before.t_s)
        if stale is not None:
            raise ContractError(f"action grounding observation is stale ({stale})")
        # Consume before any effect so failures cannot replay a grounded action.
        self._consumed.add(action.observation_id)
        self.ledger.record("action_selected", action=asdict(action), odom=before.to_dict())
        turn: TurnResult | None = None
        walk: WalkResult | None = None
        if action.bearing_deg != 0:
            operation_id = self.ledger.before_action(
                "turn", observation_id=action.observation_id,
                bearing_deg=action.bearing_deg, commanded_ccw_deg=-action.bearing_deg)
            completed = False
            try:
                # Native harness turns positive LEFT. Prompts use positive RIGHT.
                turn = _turn(self._turn(-action.bearing_deg))
                completed = True
                self.ledger.action_completed(operation_id, turn)
            except BaseException as exc:
                if not completed:
                    self.ledger.action_failed(operation_id, exc)
                raise
        if (turn is None or (turn.ending == "done" and not turn.rescued)) and action.distance_m > 0:
            walk_start = _odom(self._odometry())
            operation_id = self.ledger.before_action(
                "walk", distance_m=action.distance_m, observation_id=action.observation_id)
            completed = False
            try:
                walk = _walk(self._walk(action.distance_m))
                completed = True
                self.ledger.action_completed(operation_id, walk)
            except BaseException as exc:
                if not completed:
                    # A failed RPC may have moved. Record actual available
                    # odometry; never count a failed attempt as zero by default.
                    displacement = None
                    try:
                        displacement = walk_start.distance_to(_odom(self._odometry()))
                    except Exception:
                        pass
                    self.ledger.action_failed(operation_id, exc, distance_m=displacement,
                                              was_walk=True)
                raise
        after = _odom(self._odometry())
        self._last_sim_time = after.t_s
        self.ledger.observe_environment_time(after.t_s)
        result = ExecutionResult(action, turn, walk, before, after)
        self.ledger.record("action_completed", result=result.policy_dict())
        # A harness rescue breaks relative-odometry continuity. Policy must not
        # use a post-respawn continuation as a new chance at the same mission.
        if ((turn is not None and (turn.rescued or turn.ending == "fell"))
                or (walk is not None and (walk.rescued or walk.ending == "fell"))):
            raise ContractError("executor rescue or fall ended odometry continuity")
        self.ledger.check()
        return result

    def open_door(self) -> dict:
        """The door action (fw-27 (1)): the simulator's body runs its door policy; {"opened": bool, "reason": the
        refusal reason or None}. No motion: the run ledger records it (``door_action``) and counts it as no turn or
        walk. ContractError where the simulator offers none."""
        self._ensure_open()
        if self._open_door is None:
            raise ContractError("this simulator offers no door action (open_door)")
        report = self._open_door()
        out = {"opened": bool(report.opened), "reason": report.reason}
        self.ledger.record("door_action", **out)
        self.ledger.check()
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors = []
        for name, operation in (("stop", self._stop), ("disconnect", self._close_client)):
            if operation is not None:
                try:
                    operation()
                except Exception as exc:
                    errors.append({"operation": name, "error_type": type(exc).__name__})
        self.ledger.record("adapter_closed", cleanup_errors=errors,
                           emergency_stop_requested=self._stop is not None)
        if errors:
            raise ContractError("adapter cleanup failed; see causal record")

    def __enter__(self) -> "HarnessAdapter":
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


