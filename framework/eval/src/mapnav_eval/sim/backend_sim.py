"""``BackendSim``: the simulator API (``Sim`` and the extended calls, ``EXTENDED_API``) on top of any ``RobotBackend``.

It owns everything that must be identical for every harness: the executor primitives (turn in place, straight walk with
heading hold, the stop-only safety check, stuck, fell + rescue), the declared odometry noise, the views of a stop (the
camera rig, or turning in place), captures during walks, the run log. The true trajectory stays in memory: only the
eval side reads it (``_eval_*``, used by ``mapnav_eval.score.EvalChannel``) and only an enabled oracle channel reads
the true pose (``_oracle_*``, used by ``mapnav_eval.sim.oracle.OracleChannel``).
Give a method ``method_view(sim)`` (or ``SimClient``), never this object.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import __version__
from ..episode_end import END_OUT_OF_AREA
from ..run_config import EPISODE_CAP_NAMES, WALK_CAP_COUNTS
from .api import (END_RESCUE_LIMIT, EpisodeEnded, Frame, Intrinsics, Extrinsics, OdomPose, Pose2D, SegmentReport, TurnReport, Views,
                  WalkReport, corridor_min_depth, wrap_deg)
from .backend import RobotBackend, TrueState
from .odometry import NoisyOdometry
from .params import USER_DECISIONS, CameraConfig, SimConfig, params_hash, stop_camera_problems
from .rig import bearing_of
from . import public
from .runlog import RunLog
from ..hashing import pixels_sha256


def rgb_sha256(rgb) -> Optional[str]:
    """The pixel hash of a rendered RGB frame (``hashing.pixels_sha256`` of its H x W x 3 uint8 array), which the truth
    dump keeps per frame (eval side) so the runner can check a picture a model was sent against the frame it came
    from; None for a frame without RGB or not of that layout."""
    if rgb is None:
        return None
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        return None
    return pixels_sha256(array.shape[0], array.shape[1], np.ascontiguousarray(array).tobytes())


class BackendSim:
    def __init__(self, backend: RobotBackend, config: Optional[SimConfig] = None,
                 start_table: Optional[Dict[str, Pose2D]] = None, runs_root: Optional[Path] = None,
                 save_frames: bool = True, save_depth: bool = False, run_config=None,
                 spawn_legal=None, spawn_legal_source: Optional[str] = None, spawn_precheck=None,
                 area_frame: Optional[dict] = None,
                 session_meta: Optional[dict] = None, eval_dir: Optional[Path] = None):
        self.backend = backend
        self.cfg = config or SimConfig()
        self.run_config = run_config                   # run_config.RunConfig (or None for tests / trials)
        self.session_meta = dict(session_meta or {})
        problems = stop_camera_problems(self.cfg)
        if problems:
            raise ValueError("; ".join(problems))
        if run_config is not None and run_config.rig_sha256 != self.cfg.rig.sha256:
            raise ValueError(f"the simulator's rig ({self.cfg.rig.name}, {self.cfg.rig.sha256[:12]}) is not the run "
                             f"config's ({run_config.rig_sha256[:12]})")
        self.p = self.cfg.executor
        self._move_refusal = getattr(self.backend, "move_refusal", None)   # a body whose refused move ends a walk
        self._starts = dict(start_table or {})
        self.runs_root = None if runs_root is None else Path(runs_root)
        self._spawn_legal, self._spawn_legal_source = spawn_legal, spawn_legal_source
        self._heightmap = None                       # the stage height map (sim.spawn), lazily, once per process
        self._spawn_truth: Optional[dict] = None
        self._oob = None if area_frame is None else _AreaBounds(area_frame)   # EVAL SIDE: never exposed
        if run_config is not None and run_config.purpose == "comparison":
            if self._oob is None:
                raise ValueError("a comparison run enforces the out-of-area rule: the eval-side area frame is required")
            if self._oob.identity != run_config.area_rule_sha256:
                raise ValueError("the area frame given is not the run config's out-of-area rule (area_rule_sha256)")
        self._caps = (run_config.episode_caps() if run_config is not None    # the episode caps (the simulator enforces
                      else dict.fromkeys(EPISODE_CAP_NAMES))                  # max_walk_m and max_sim_time_s)
        self.eval_dir = None if eval_dir is None else Path(eval_dir)   # eval-only harness files go there
        self.spawn_precheck = spawn_precheck          # spawn_precheck.Precheck or None
        self.spawn_precheck_info = None if spawn_precheck is None else spawn_precheck.summary(self.loaded_identity())
        self.rescues = 0
        self.end_reason: Optional[str] = None
        self._run_full: Optional[dict] = None         # the last reset's full run record (eval side: ``_eval_run``)
        self._truth: List[dict] = []
        self._truth_events: List[dict] = []
        self.save_frames, self.save_depth = save_frames, save_depth
        self._cameras: Dict[str, CameraConfig] = {}
        for cam in self.cfg.cameras:                  # every camera of the rig
            self.backend.configure_camera(cam)
            self._cameras[cam.camera_id] = cam
        self.log = RunLog(None)
        self.run_id: Optional[str] = None
        self.odo: Optional[NoisyOdometry] = None
        self._reset_done = False
        self._walk_capture: Tuple[Optional[float], Tuple[str, ...]] = (None, self.cfg.rig.camera_ids[:1])
        self._walk_frames: List[Frame] = []
        self._log_records: List[dict] = []
        # the door policy slot (fw-27 (1), sim.doors): the body's policy (run.json session.body.door_policy, else the
        # placeholder) over the backend's doors, with the running body's step-up and a world rung's door states (its
        # doors block, fixed for the trip: sim.world.WorldDoors); run.json records them (session.doors)
        from . import doors as doors_mod
        from .world import WorldDriver
        policy = (self.session_meta.get("body") or {}).get("door_policy") or doors_mod.DEFAULT_DOOR_POLICY
        step_up, step_from = doors_mod.body_step_up(self.backend)
        world = self.backend.rung.doors if isinstance(self.backend, WorldDriver) else None
        self.doors = doors_mod.DoorSlot(doors_mod.get(policy), doors_mod.opener_for(self.backend, world), step_up,
                                        step_from, world=world)
        self._door_radius = doors_mod.body_radius(self.backend)
        self.session_meta["doors"] = self.doors.record()

    # ================================================================== lifecycle
    def reset(self, start, seed: int, run_id: Optional[str] = None, run_meta: Optional[dict] = None) -> None:
        """Fresh robot state at a start pose id (from the start table the eval side gave the simulator) or at an
        explicit world ``Pose2D`` (dev and tests). Starts a new run folder and a new odometry noise draw."""
        if isinstance(start, Pose2D):
            pose, start_id = start, None
        else:
            if start not in self._starts:
                raise KeyError(f"unknown start pose id {start!r} (the simulator was given {len(self._starts)} ids)")
            pose, start_id = self._starts[start], str(start)
        self.log.close()
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        self.log = RunLog(None if self.runs_root is None else self.runs_root / self.run_id, self.save_frames,
                          self.save_depth, eval_dir=None if self.eval_dir is None else self.eval_dir / self.run_id)
        self._log_records = []
        self._reset_done = False
        self.odo, self._truth, self._truth_events = None, [], []   # a failed spawn leaves no trace of the last episode
        self.rescues, self.end_reason = 0, None
        self.doors.reset()            # every door the policy opened closed again; a world's door states put back
        spawn_rec = self._spawn(pose, start_id)              # raises SpawnFailed (class D): the episode is not run
        st = self.backend.true_state()
        self.seed = int(seed)
        self.odo = NoisyOdometry(self.cfg.odom_noise, self.seed)
        self.odo.start(st.xy_yaw(), st.t)
        if self.cfg.odom_height_attitude:
            self.odo.set_height_attitude(st.z, st.roll_deg, st.pitch_deg)
        self._frame_index = 0
        self._odom_stream: List[OdomPose] = []
        self._next_odom_log = 0.0
        self._next_truth_log = 0.0
        self._snaps = collections.deque(maxlen=8)
        self._next_snap = 0.0
        self._walk_frames = []
        self._heading_target: Optional[float] = self.odo.yaw_unwrapped_deg   # odometry yaw the robot should face
        self._episode_t0, self._walked_true_m, self._true_prev = st.t, 0.0, (st.x, st.y)     # the binding caps
        self._reset_done = True
        self._record(st, force=True)
        self._take_snapshot(st)
        meta = {"harness_version": __version__, "run_id": self.run_id, "seed": self.seed,
                "start_pose_id": start_id, "start_given_as_pose": start_id is None,
                "sim_config": self.cfg.as_dict(), "sim_config_sha256": params_hash(self.cfg.executor, self.cfg.odom_noise,
                                                                                   self.cfg.rig.sha256),
                "backend": self.backend.describe(), "conventions": "mapnav_eval.sim.api module docstring",
                "user_decisions": USER_DECISIONS,
                "hardware": {"rig": self.cfg.rig.name, "rig_sha256": self.cfg.rig.sha256,
                             "rig_bearings_deg": self.cfg.rig.bearings(),
                             "stop_camera": self.cfg.rig.stop_camera.camera_id if self.p.safety_enabled else None},
                "run_config": None if self.run_config is None else self.run_config.to_dict(),   # run.json: method_visible
                "session": self.session_meta,
                "frames_saved": {"rgb": bool(self.save_frames), "depth": bool(self.save_frames and self.save_depth)},
                "spawn": spawn_rec, "loaded_identity": self.loaded_identity(),
                "spawn_precheck": self.spawn_precheck_info,
                "wall_start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if run_meta:
            meta["run_meta"] = run_meta
        self._run_full = meta                    # the full record: the evaluation side's (sim.public, T20)
        self.log.write_json("run.json", public.run_record(meta))
        self.log.write_eval_json(public.FULL_RUN_FILE, meta)
        self._sim_log({"op": "reset", "t": st.t, "start_pose_id": start_id, "seed": self.seed})

    # ================================================================== spawn (sim.spawn)
    @staticmethod
    def _spawn_public(plan: Optional[dict], checks: Optional[dict], z_given: bool) -> dict:
        """The spawn record without a world coordinate, an absolute height or a prim path: what the full run record
        (``public.FULL_RUN_FILE``) and a ``SpawnFailed``'s info (the reset's caller: the evaluation side) carry. The
        run folder gets less (``public.spawn``: no candidate count, no stance measurement)."""
        pub = None
        if checks is not None:
            pub = {k: checks[k] for k in ("base_above_spawn_m", "base_height_m", "base_ok", "roll_deg", "pitch_deg",
                                           "tilt_ok", "surface_ok", "overlap_ok", "headroom_m", "room_m", "ok")}
            pub["overlaps"] = len(checks.get("overlaps") or [])
            sb = checks.get("surface_below_z")
            pub["surface_below_minus_spawn_m"] = None if sb is None or plan is None or plan.get("chosen_z") is None \
                else round(sb - plan["chosen_z"], 4)
        return {"z_given": z_given, "n_candidates": None if plan is None else len(plan["candidates"]),
                "rule": None if plan is None else plan["rule"], "verification": pub,
                "details": "eval side: EvalChannel truth()['spawn'] / episode_truth.json"}

    def _spawn(self, pose, start_id) -> dict:
        """Put the robot on the walkable TOP surface at the start (when the start has no height), settle, and verify the
        stance. On failure raise ``SpawnFailed`` (class D: the episode is not run). The full record (candidates,
        chosen z, checks) is truth (``_eval_truth()['spawn']``); the run folder and the exception get no coordinate."""
        from . import spawn as sp
        from ..episode_end import SpawnDrift, SpawnFailed
        p = sp.SpawnParams(base_nominal_m=self.p.nominal_base_height_m)
        has_rays = all(hasattr(self.backend, k) for k in ("rays_down", "clearance_up", "surface_below", "overlaps"))
        plan, z, checks = None, pose.z, None
        self._spawn_truth = {"start_pose_id": start_id, "z_given": pose.z is not None, "plan": None,
                             "z_ground": None, "verification": None, "ok": None}
        try:
            if pose.z is None and has_rays:
                if self._heightmap is None:
                    self._heightmap = sp.HeightMap(self.backend, p, self._spawn_legal, self._spawn_legal_source)
                plan = sp.plan(self.backend, pose.x, pose.y, self._heightmap, p)
                z = plan["chosen_z"]
                if z is None:
                    raise SpawnFailed("no standable surface at the start: the episode is not run (class-D "
                                      "infrastructure failure)", {})
            self.backend.reset(pose.x, pose.y, math.radians(pose.yaw_deg), z_ground=z)
            if z is None:                                    # a backend without spawn rays chose its own ground
                z = (getattr(self.backend, "reset_info", None) or {}).get("z_ground")
            st = self.backend.true_state()
            if has_rays and z is not None:
                checks = sp.verify(st, z, p, surface_below=self.backend.surface_below(st.x, st.y, st.z),
                                   overlaps=self.backend.overlaps(), headroom_m=self.backend.clearance_up(st.x, st.y, st.z),
                                   room_m=self.backend.clearance_up(st.x, st.y, z))
                sp.require(checks, None, "the start")
        except SpawnFailed as e:
            pub = self._spawn_public(plan, checks, pose.z is not None)
            self._spawn_truth.update({"plan": plan, "z_ground": z, "verification": checks, "ok": False, "msg": e.msg})
            pre = None if self.spawn_precheck is None else self.spawn_precheck.lookup(pose.x, pose.y, pose.yaw_deg,
                                                                                         pose.z)
            if pre is not None and pre.get("pass") and not isinstance(e, SpawnDrift):
                e = SpawnDrift("a start that PASSED the spawn pre-check failed: the stage or the spawn code changed "
                               "since the pre-check (drift: the batch stops)", {})
            self._spawn_truth["precheck"] = None if pre is None else {"pass": pre.get("pass"),
                                                                      "file_sha256": self.spawn_precheck.sha256}
            e.info = {"failure_class": "D", **pub,                # the full failure: no coordinates (eval side)
                      "precheck": None if pre is None else {"pass": bool(pre.get("pass")),
                                                            "file_sha256": self.spawn_precheck.sha256}}
            self._spawn_truth["failure"] = e.as_dict()             # the full failure (eval side): EvalChannel's
            told = public.spawn_failed(e)                            # what the run folder and a tokenless reset get
            self.log.write_json("spawn_failed.json", {"start_pose_id": start_id, **told.as_dict()})
            self.log.write_eval_json("spawn_failed.json", {"start_pose_id": start_id, "msg": e.msg, "drift": e.drift,
                                                           **e.info})        # the measurements: eval side
            self.log.sim({"op": "spawn_failed", "start_pose_id": start_id, "msg": told.msg})
            raise e
        self._spawn_truth.update({"plan": plan, "z_ground": z, "verification": checks,
                                  "ok": None if checks is None else checks["ok"]})
        pub = self._spawn_public(plan, checks, pose.z is not None)
        self.log.sim({"op": "spawn", **public.spawn(pub)})
        return pub

    def close(self) -> None:
        self.log.close()
        self.backend.close()

    @property
    def run_dir(self) -> Optional[Path]:
        return self.log.dir

    def _sim_log(self, rec: dict) -> None:
        self._log_records.append(rec)
        self.log.sim(rec)

    def run_log(self) -> List[dict]:
        """The primitives of this run with their reports (no truth, no depth numbers)."""
        return list(self._log_records)

    # ================================================================== reading
    def odometry(self) -> OdomPose:
        self._need_reset()
        return self.odo.pose()

    def odometry_stream(self, since_t: Optional[float] = None) -> List[OdomPose]:
        self._need_reset()
        if since_t is None:
            return list(self._odom_stream)
        return [o for o in self._odom_stream if o.t > since_t]

    def sim_time(self) -> float:
        return self.backend.sim_time()

    def camera_rig(self) -> Dict[str, Tuple[Intrinsics, Extrinsics]]:
        """Calibration of the rig's cameras."""
        return {cid: self.backend.calibration(cid) for cid in self._cameras}

    # ================================================================== frames
    def _check_cams(self, camera_ids: Sequence[str]) -> None:
        for c in camera_ids:
            if c not in self._cameras:
                raise ValueError(f"unknown method camera {c!r} (have {sorted(self._cameras)})")

    def _render_many(self, camera_ids: Sequence[str]) -> dict:
        """All cameras in ONE simulator step (no physics between them)."""
        if hasattr(self.backend, "render_many"):
            return self.backend.render_many(list(camera_ids))
        return {c: self.backend.render(c, rgb=self._cameras[c].rgb, depth=self._cameras[c].depth) for c in camera_ids}

    def _make_frame(self, camera_id: str, raw, st, bearing: float, with_depth: bool = True) -> Frame:
        fr = Frame(camera_id=camera_id, t=self.backend.sim_time(), bearing_deg=float(bearing), rgb=raw.rgb,
                   depth=raw.depth if with_depth else None, intrinsics=raw.intrinsics, extrinsics=raw.extrinsics, odom_pose=self.odo.pose(),
                   index=self._frame_index, attitude_rp_deg=(round(st.roll_deg, 3), round(st.pitch_deg, 3)))
        self._frame_index += 1
        stem = self.log.frame(fr)
        self._sim_log({"op": "frame", "t": round(fr.t, 3), "index": fr.index, "camera_id": camera_id, "file": stem,
                       "odom": fr.odom_pose.as_dict(), "bearing_deg": fr.bearing_deg})
        ev = {"t": round(fr.t, 3), "event": "frame", "index": fr.index, "camera_id": camera_id,
              "rgb_sha256": rgb_sha256(raw.rgb), "true": self._true_dict(st)}
        if getattr(raw, "render_stamp", None) is not None:        # the render-time pose stamp (eval side)
            ev["render_stamp"] = raw.render_stamp
        self._truth_events.append(ev)
        return fr

    def capture_frame(self, camera_id: Optional[str] = None, *, with_depth: bool = True) -> Frame:
        """One camera's frame (default: the rig's first camera); its bearing is its mount's (``rig.bearing_of``)."""
        self._need_reset()
        camera_id = camera_id or self.cfg.rig.camera_ids[0]
        self._check_cams([camera_id])
        raw = self._render_many([camera_id])[camera_id]
        return self._make_frame(camera_id, raw, self.backend.true_state(), bearing_of(self._cameras[camera_id]),
                                with_depth)

    def capture_frames(self, camera_ids: Sequence[str], with_depth: bool = True) -> List[Frame]:
        """Several cameras in one simulator step (each frame's bearing = its camera's mount bearing)."""
        self._need_reset()
        self._check_cams(camera_ids)
        raws = self._render_many(camera_ids)
        st = self.backend.true_state()
        return [self._make_frame(c, raws[c], st, bearing_of(self._cameras[c]), with_depth) for c in camera_ids]

    def capture_views(self, with_depth: bool = True) -> Views:
        """The views of one stop: every camera of the run's rig (``sim.rig``, in its order) in ONE simulator step, no
        turning; each frame carries its camera's id, calibration and mount bearing. ``with_depth=False``: the frames
        carry no depth (an RGB-only method; nothing to send over the socket)."""
        self._need_reset()
        t0 = self.backend.sim_time()
        ref = self.odo.pose()
        frames = self.capture_frames(list(self.cfg.rig.camera_ids), with_depth=with_depth)
        v = Views(frames=frames, odom_ref=ref, t_start=t0, t_end=self.backend.sim_time(), mode="rig", rescues=0)
        self._sim_log({"op": "capture_views", "mode": "rig", "t0": round(t0, 3), "frames": [f.index for f in frames],
                       "bearings": [f.bearing_deg for f in frames], "with_depth": bool(with_depth)})
        return v

    def read_channels(self, channels: Sequence[str]) -> list:
        """One ``Payload`` per named method channel of the rig (``sim.sensors``), all read at this instant (no physics
        step between them), in the order asked (``_read_channels`` at the method's privilege)."""
        return self._read_channels(channels, "method")

    def _read_channels(self, channels: Sequence[str], privilege: str) -> list:
        """The channels at ``privilege`` (the method's: ``method``; the oracle token's: ``oracle``). Refused
        (``SimRefusal``): a channel the rig lacks, an eval channel, one above ``privilege``, or one the backend cannot
        render (``SENSOR-BACKEND``).

        A camera's channels come from one render of the asked cameras (``RawImage``: rgb, depth and the backend's
        ``extra`` data types), and each such render is recorded as a frame (``_make_frame``: the run log's frame and
        the eval-side truth event with its ``rgb_sha256``), so a picture read here is attributed as a captured one is.
        Every read is also an eval-side truth event (``channel_read``: its privilege and each payload's content
        sha256), which the runner's channel-read audit (``channel_reads``) reads; the run log gets the channel names only."""
        from .api import Payload
        from .capabilities import SimRefusal
        from .sensors import CAMERA, check_readable
        self._need_reset()
        wanted = check_readable(self.cfg.rig.channels, list(channels), privilege)
        by_sensor: Dict[str, list] = collections.OrderedDict()
        for ch in wanted:
            by_sensor.setdefault(ch.sensor, []).append(ch)
        sensors = {s.id: s for s in self.cfg.rig.sensors}
        cams = [sid for sid in by_sensor if sensors[sid].kind == CAMERA]
        raws = self._render_many(cams) if cams else {}
        st = self.backend.true_state()
        t = float(self.backend.sim_time())
        frames = {sid: self._make_frame(sid, raws[sid], st, bearing_of(self._cameras[sid]),
                                        with_depth=any(c.channel == "depth" for c in by_sensor[sid])).index
                  for sid in cams}
        arrays: Dict[str, np.ndarray] = {}
        for sid, chs in by_sensor.items():
            names = [c.channel for c in chs]
            if sid in raws:
                raw = raws[sid]
                got = {n: getattr(raw, n) if n in ("rgb", "depth") else (raw.extra or {}).get(n) for n in names}
            elif hasattr(self.backend, "read_sensor"):
                got = self.backend.read_sensor(sensors[sid], names)
            else:
                got = {}
            for c in chs:
                if got.get(c.channel) is None:
                    raise SimRefusal("SENSOR-BACKEND", f"backend {self.backend.describe().get('backend')!r} gives no "
                                                       f"{c.name!r}", "run the rig on a backend whose sensor_kinds "
                                                                      "flag holds it (sim.backends)")
                a = np.asarray(got[c.channel])
                if a.dtype.name != c.dtype or tuple(a.shape) != tuple(c.shape):
                    raise RuntimeError(f"channel {c.name}: the backend gave {a.dtype.name} {list(a.shape)}, the rig "
                                       f"declares {c.dtype} {list(c.shape)}")
                arrays[c.name] = a
        self._sim_log({"op": "read_channels", "t": round(t, 3), "privilege": privilege,
                       "channels": [c.name for c in wanted]})
        self._truth_events.append({"t": round(t, 3), "event": "channel_read", "privilege": privilege, "channels": [
            {"channel": c.name, "privilege": c.privilege, "frame_index": frames.get(c.sensor),
             "sha256": hashlib.sha256(np.ascontiguousarray(arrays[c.name]).tobytes()).hexdigest()} for c in wanted]})
        return [Payload(channel=c.name, kind=c.kind, dtype=c.dtype, shape=tuple(c.shape), frame_id=c.frame_id,
                        t_sim=t, data=arrays[c.name]) for c in wanted]

    def _oracle_read_channels(self, channels: Sequence[str]) -> list:
        """``read_channels`` at the oracle's privilege (segmentation, instance ids). Reached only with the oracle
        token (a labelled oracle row); every read is logged."""
        return self._read_channels(channels, "oracle")

    def set_walk_capture(self, every_s: Optional[float], camera_ids: Optional[Sequence[str]] = None) -> None:
        """Capture frames every ``every_s`` simulated seconds during walks (default: the rig's first camera); None =
        off."""
        camera_ids = tuple(camera_ids) if camera_ids else self.cfg.rig.camera_ids[:1]
        for c in camera_ids:
            if c not in self._cameras:
                raise ValueError(f"unknown method camera {c!r}")
        self._walk_capture = (None if not every_s else float(every_s), tuple(camera_ids))

    def drain_walk_frames(self) -> List[Frame]:
        out, self._walk_frames = self._walk_frames, []
        return out

    # ================================================================== primitives
    def turn(self, delta_yaw_deg: float) -> TurnReport:
        """Turn in place by ``delta_yaw_deg`` (counter-clockwise +), measured by odometry."""
        self._need_reset()
        t0 = self.backend.sim_time()
        try:
            rep = self._turn_to_unwrapped(self.odo.yaw_unwrapped_deg + float(delta_yaw_deg),
                                          commanded=float(delta_yaw_deg), tag="turn")
        finally:
            self._motion("turn", t0)
        self._sim_log({"op": "turn", "args": {"delta_yaw_deg": delta_yaw_deg}, "report": rep.as_dict()})
        return rep

    def turn_to(self, yaw_odo_deg: float) -> TurnReport:
        self._need_reset()
        t0 = self.backend.sim_time()
        delta = wrap_deg(float(yaw_odo_deg) - self.odo.pose().yaw_deg)
        try:
            rep = self._turn_to_unwrapped(self.odo.yaw_unwrapped_deg + delta, commanded=delta, tag="turn_to")
        finally:
            self._motion("turn_to", t0)
        self._sim_log({"op": "turn_to", "args": {"yaw_odo_deg": yaw_odo_deg}, "report": rep.as_dict()})
        return rep

    def walk(self, distance_m: float) -> WalkReport:
        self._need_reset()
        t0 = self.backend.sim_time()
        try:
            rep = self._walk(float(distance_m))
        finally:
            self._motion("walk", t0)
        self._sim_log({"op": "walk", "args": {"distance_m": distance_m}, "report": rep.as_dict()})
        return rep

    def open_door(self) -> "DoorReport":
        """The ``open_door`` action (fw-27 (1), ``sim.doors``): the body's door policy, given the robot's true pose, its
        radius and step-up, the doors still closed and the world's line of sight (the slot's), opens one or refuses;
        the method reads only whether it opened (``DoorReport``). An opening and a refusal (with why) are
        evaluation-side events (``_eval_truth()['doors']``)."""
        from .doors import DoorReport, DoorState
        self._need_reset()
        st = self.backend.true_state()
        z = st.z - (st.base_height_m or 0.0) if st.base_height_m is not None else st.z
        out = self.doors.open(DoorState(st.x, st.y, z, st.yaw, self._door_radius, self.doors.closed(), st.t,
                                        step_up_m=self.doors.step_up_m))
        rep = DoorReport(opened=out.door is not None, reason=out.reason, sim_time_s=0.0)
        self._sim_log({"op": "open_door", "report": rep.as_dict()})
        return rep

    def _motion(self, op: str, t0: float) -> None:
        """One primitive's sim-time span in the eval truth (the truth dump's ``motions``: the scorer's per-motion
        geodesic progress, ``score.geodesic``), recorded also when the episode's end cuts the primitive short."""
        self._truth_events.append({"t": round(self.backend.sim_time(), 3), "event": "motion", "op": op,
                                   "t0": round(t0, 3)})

    def follow_segments(self, segments: Sequence[Tuple[float, float]]) -> List[SegmentReport]:
        """Turn-then-walk pairs (dyaw_deg counter-clockwise, distance_m); stops at the first segment that does not end
        "done". A distance of 0 means turn only."""
        out: List[SegmentReport] = []
        for dyaw, dist in segments:
            tr = self.turn(dyaw) if abs(dyaw) > 1e-9 else TurnReport(0.0, 0.0, "done", 0.0, False)
            if tr.ending != "done":
                out.append(SegmentReport(tr, None))
                break
            if dist <= 0:
                out.append(SegmentReport(tr, None))
                continue
            wr = self.walk(dist)
            out.append(SegmentReport(tr, wr))
            if wr.ending != "done":
                break
        return out

    # ================================================================== executor internals
    def _turn_to_unwrapped(self, target_deg: float, commanded: float, tag: str) -> TurnReport:
        p = self.p
        t0 = self.backend.sim_time()
        y_start = self.odo.yaw_unwrapped_deg
        ending, rescued = None, False
        floor = p.turn_min_rate_rad_s
        stalls = 0
        last_sign = None
        while ending is None:
            prog_t, best = self.backend.sim_time(), abs(target_deg - self.odo.yaw_unwrapped_deg)
            while True:                                   # drive until the odometry error is inside the tolerance
                err = target_deg - self.odo.yaw_unwrapped_deg
                if abs(err) <= min(p.turn_stop_deg, p.turn_tol_deg):
                    break
                now = self.backend.sim_time()
                if now - t0 >= p.turn_timeout_s:
                    ending = "timeout"
                    break
                sign = 1.0 if err > 0 else -1.0
                if last_sign is not None and sign != last_sign:
                    floor = p.turn_min_rate_rad_s         # overshoot: back to the base floor
                last_sign = sign
                wz = max(-p.turn_max_rate_rad_s, min(p.turn_max_rate_rad_s, p.turn_gain_per_s * math.radians(err)))
                if abs(wz) < floor:
                    wz = sign * floor
                st = self._tick(0.0, 0.0, wz)
                if self._fell(st):
                    self._rescue(st, tag)
                    ending, rescued = "fell", True
                    break
                # stall: the policy ignores the command (it does at low rates after a fast turn): stand, then retry.
                # Progress = the best |error| so far shrinking by turn_stall_progress_deg (robust to stepping jitter)
                aerr = abs(target_deg - self.odo.yaw_unwrapped_deg)
                if aerr <= best - p.turn_stall_progress_deg:
                    prog_t, best = self.backend.sim_time(), aerr
                elif self.backend.sim_time() - prog_t >= p.turn_stall_s:
                    stalls += 1
                    self.log.executor({"t": round(self.backend.sim_time(), 3), "check": "turn_stall",
                                       "err_deg": round(err, 2), "floor_rad_s": round(floor, 3)})
                    if self._stand(p.turn_stall_rest_s, tag):
                        ending, rescued = "fell", True
                        break
                    floor = min(p.turn_max_rate_rad_s, floor + p.turn_stall_rate_step)
                    prog_t, best = self.backend.sim_time(), abs(target_deg - self.odo.yaw_unwrapped_deg)
            if ending is not None:
                break
            # Done when the odometry yaw error is <= tol. Then stand still for settle_s; the report gives the turn
            # achieved AFTER settling (the Go2 rotates back by a few degrees once a turn stops: real error).
            # turn_recheck (off by default) re-enters the loop if the settled error exceeds the tolerance; on the Go2
            # it limit-cycles (correct -> settle -> drift back) until the timeout (measured in Isaac).
            if self._settle(tag):
                ending, rescued = "fell", True
                break
            err = target_deg - self.odo.yaw_unwrapped_deg
            if not p.turn_recheck or abs(err) <= p.turn_tol_deg:
                ending = "done"
            elif self.backend.sim_time() - t0 >= p.turn_timeout_s:
                ending = "timeout"
        if ending == "timeout":
            self._settle(tag)
        self._heading_target = target_deg
        return TurnReport(commanded_deg=commanded, odom_turn_deg=self.odo.yaw_unwrapped_deg - y_start, ending=ending,
                          sim_time_s=self.backend.sim_time() - t0, rescued=rescued)

    def _walk(self, ell: float) -> WalkReport:
        p = self.p
        if not (p.walk_min_m - 1e-9 <= ell <= p.walk_max_m + 1e-9):
            raise ValueError(f"walk distance {ell} m outside [{p.walk_min_m}, {p.walk_max_m}] m")
        t0 = self.backend.sim_time()
        o0 = self.odo.pose()
        yaw_now = self.odo.yaw_unwrapped_deg
        # heading hold on the odometry yaw the robot was last turned to (the Go2 drifts back by a few degrees after a
        # turn stops); fall back to the current yaw if that target is implausibly far (e.g. after a rescue)
        tgt = self._heading_target
        yaw_ref = tgt if tgt is not None and abs(tgt - yaw_now) <= p.heading_target_max_dev_deg else yaw_now
        self._heading_target = yaw_ref
        c, s = math.cos(math.radians(yaw_ref)), math.sin(math.radians(yaw_ref))
        timeout = p.walk_timeout_s(ell)
        safety_dt = 1.0 / p.safety_rate_hz
        next_safety = t0
        consecutive = 0
        hist = collections.deque()
        every, cams = self._walk_capture
        next_cap = None if every is None else t0 + every
        ending, blocked_at, rescued = None, None, False
        while True:
            t = self.backend.sim_time()
            o = self.odo.pose()
            dx, dy = o.x - o0.x, o.y - o0.y
            along = dx * c + dy * s
            dist = math.hypot(dx, dy)
            if along >= ell:
                ending = "done"
                break
            if t - t0 >= timeout:
                ending = "timeout"
                break
            if p.safety_enabled and t >= next_safety - 1e-9:
                dmin = self._safety_min_depth()
                hit = dmin < p.safety_stop_depth_m
                consecutive = consecutive + 1 if hit else 0
                self.log.executor({"t": round(t, 3), "check": "safety",
                                   "min_depth_m": None if math.isinf(dmin) else round(dmin, 3), "hit": hit,
                                   "consecutive": consecutive})
                if consecutive >= p.safety_consecutive:
                    ending, blocked_at = "blocked", dist
                    break
                next_safety += safety_dt
            hist.append((t, o.x, o.y))
            while len(hist) > 1 and hist[1][0] <= t - p.stuck_window_s + 1e-9:
                hist.popleft()
            if t - t0 >= p.stuck_window_s - 1e-9 and hist[0][0] <= t - p.stuck_window_s + 1e-9:
                prog = math.hypot(o.x - hist[0][1], o.y - hist[0][2])
                if prog < p.stuck_min_progress_m:
                    self.log.executor({"t": round(t, 3), "check": "stuck", "progress_m": round(prog, 4)})
                    ending = "stuck"
                    break
            v = p.walk_speed_m_s
            if p.walk_slowdown_m > 0:
                v = max(0.15, min(v, p.walk_speed_m_s * (ell - along) / p.walk_slowdown_m))
            err = math.radians(yaw_ref - self.odo.yaw_unwrapped_deg)
            wz = max(-p.heading_hold_max_rate_rad_s, min(p.heading_hold_max_rate_rad_s, p.heading_hold_gain_per_s * err))
            st = self._tick(v, 0.0, wz)
            if self._fell(st):
                self._rescue(st, "walk")
                ending, rescued = "fell", True
                break
            refusal = None if self._move_refusal is None else self._move_refusal()
            if refusal is not None:                    # the body stops itself (bodies: the point), at once
                o = self.odo.pose()
                self.log.executor({"t": round(self.backend.sim_time(), 3), "check": "move_refused", **refusal})
                ending, blocked_at = "blocked", math.hypot(o.x - o0.x, o.y - o0.y)
                break
            if next_cap is not None and self.backend.sim_time() >= next_cap - 1e-9:
                self._walk_frames.extend(self.capture_frames(cams))       # all requested cameras in one step
                next_cap += every
        if ending != "fell" and self._settle("walk"):
            ending, rescued = "fell", True
        o1 = self.odo.pose()
        return WalkReport(commanded_m=ell, odom_distance_m=math.hypot(o1.x - o0.x, o1.y - o0.y),
                          net_turn_deg=self.odo.yaw_unwrapped_deg - yaw_ref, ending=ending, blocked_at_m=blocked_at,
                          rescued=rescued, sim_time_s=self.backend.sim_time() - t0)

    def _safety_min_depth(self) -> float:
        cam = self.cfg.rig.stop_camera                 # the rig's level forward camera (owner decision O69)
        raw = self.backend.render(cam.camera_id, rgb=False, depth=True)
        att = None
        if self.p.safety_attitude_correction:
            st = self.backend.true_state()                 # roll / pitch only: the IMU's attitude
            att = (st.roll_deg, st.pitch_deg)
        return corridor_min_depth(raw.depth, raw.intrinsics, raw.extrinsics, self.p.safety_corridor_width_m,
                                  self.p.safety_z_min_m, self.p.safety_z_max_m, attitude_rp_deg=att,
                                  pivot_height_m=self.p.nominal_base_height_m)

    def _settle(self, tag: str) -> bool:
        """Stand still (zero command) for settle_s. Returns True if the robot fell (and was rescued)."""
        return self._stand(self.p.settle_s, tag)

    def _stand(self, seconds: float, tag: str) -> bool:
        for _ in range(max(1, int(round(seconds / self.backend.control_dt)))):
            st = self._tick(0.0, 0.0, 0.0)
            if self._fell(st):
                self._rescue(st, tag + "_settle")
                return True
        return False

    def _tick(self, vx: float, vy: float, wz: float) -> TrueState:
        self.backend.set_command(vx, vy, wz)
        self.backend.step()
        st = self.backend.true_state()
        self.odo.update(st.xy_yaw(), st.t)
        if self.cfg.odom_height_attitude:
            self.odo.set_height_attitude(st.z, st.roll_deg, st.pitch_deg)
        self._record(st)
        if self._oob is not None and self.end_reason is None and self._oob.beyond(st.x, st.y, st.z) is not None:
            self._end_out_of_area(st)
        if self._reset_done:                             # the binding caps, from the true path (owner decision
            x0, y0 = self._true_prev                     # O68: WALK_CAP_COUNTS) and the simulated clock
            self._walked_true_m += math.hypot(st.x - x0, st.y - y0)
            self._true_prev = (st.x, st.y)
            if self.end_reason is None:
                if self._caps["max_walk_m"] is not None and self._walked_true_m >= self._caps["max_walk_m"]:
                    self._end_cap(st, "walk_m", self._walked_true_m, self._caps["max_walk_m"])
                if self._caps["max_sim_time_s"] is not None and st.t - self._episode_t0 >= self._caps["max_sim_time_s"]:
                    self._end_cap(st, "sim_time", st.t - self._episode_t0, self._caps["max_sim_time_s"])
        if st.t >= self._next_snap and self._stable(st):
            self._take_snapshot(st)
        return st

    def _run_rules(self) -> dict:
        """The rules of this run that pairing compares (eval side): executor and camera parameters, out of area, the
        binding episode caps, the rule the walk cap was set by (``RunConfig.walk_cap_rule``) and what it counts
        (``run_config.WALK_CAP_COUNTS``, owner decision O68), and the lights the run added to the stage
        (``run_lights_sha256``, ``sim.run_lights``), only when the scene named some, and the weather rung it composed
        (``weather_sha256``, ``sim.weather``: the condition, its catalogue and the values drawn for the run), only under
        one: a run without either keeps its rules."""
        loaded = self.loaded_identity() or {}
        lights, weather = loaded.get("run_lights_sha256"), loaded.get("weather_sha256")
        return {**self._base_run_rules(), **({"run_lights_sha256": lights} if lights else {}),
                **({"weather_sha256": weather} if weather else {})}

    def _base_run_rules(self) -> dict:
        return {"sim_config_sha256": params_hash(self.cfg.executor, self.cfg.odom_noise, self.cfg.rig.sha256),
                "executor_sha256": params_hash(self.cfg.executor), "odom_noise_sha256": params_hash(self.cfg.odom_noise),
                "camera_sha256": params_hash(self.cfg.rig.sha256),
                "area_rule_sha256": None if self._oob is None else self._oob.identity,
                "out_of_area_margin_m": None if self._oob is None else self._oob.margin,
                "episode_caps": dict(self._caps),
                "walk_cap_rule": None if self.run_config is None else self.run_config.walk_cap_rule,
                "walk_cap_counts": WALK_CAP_COUNTS}

    def _end_cap(self, st: TrueState, which: str, value: float, cap: float) -> None:
        """A BINDING per-episode cap reached (``which`` "walk_m": the true path since the reset, owner decision O68;
        "sim_time": the simulated time since the reset) ends the episode with ``EpisodeEnded("budget:<which>")``, the
        same code for every harness: a scored outcome, never a failure class."""
        self.backend.set_command(0.0, 0.0, 0.0)
        self.end_reason = f"budget:{which}"
        self._record(st, force=True)
        self._truth_events.append({"t": round(st.t, 3), "event": "episode_cap", "which": which,
                                   "value": round(float(value), 3), "cap": float(cap)})
        self._sim_log({"op": "episode_end", "t": round(st.t, 3), "end_reason": self.end_reason, "rescues": self.rescues})
        raise EpisodeEnded(self.end_reason, self.rescues, {"t": round(st.t, 3)},
                           msg=f"the episode ended: its {which} cap")

    def _end_out_of_area(self, st: TrueState) -> None:
        """Owner decision 2026-10-14: the TRUE position more than ``margin_m`` past the area frame ends the episode
        (``end_reason`` "out_of_area"), the same code for every harness. The frame is eval-side data: the method gets
        only the end reason; the run folder gets no coordinate; the truth records the pose and the distance."""
        self.backend.set_command(0.0, 0.0, 0.0)
        self.end_reason = END_OUT_OF_AREA
        self._record(st, force=True)
        self._truth_events.append({"t": round(st.t, 3), "event": "out_of_area", "true": self._true_dict(st),
                                   "beyond_frame_m": round(self._oob.beyond(st.x, st.y, st.z), 3),
                                   "margin_m": self._oob.margin})
        self._sim_log({"op": "episode_end", "t": round(st.t, 3), "end_reason": self.end_reason, "rescues": self.rescues})
        raise EpisodeEnded(END_OUT_OF_AREA, self.rescues, {"t": round(st.t, 3)},
                           msg="the episode ended: out of the area")

    def _record(self, st: TrueState, force: bool = False, rescue: bool = False) -> None:
        if force or st.t >= self._next_odom_log - 1e-9:
            o = self.odo.pose()
            self._odom_stream.append(o)
            self.log.odom(o.as_dict())
            self._next_odom_log = st.t + 1.0 / self.cfg.odom_log_hz
        if force or st.t >= self._next_truth_log - 1e-9:
            row = self._true_dict(st)
            if rescue:
                row["rescue"] = True        # the jump INTO this row is a rescue (same t as the row before it)
            self._truth.append(row)
            self._next_truth_log = st.t + 1.0 / self.cfg.truth_log_hz

    @staticmethod
    def _true_dict(st: TrueState) -> dict:
        return {"t": round(st.t, 3), "x": round(st.x, 4), "y": round(st.y, 4), "z": round(st.z, 4),
                "yaw_deg": round(math.degrees(st.yaw), 3), "roll_deg": round(st.roll_deg, 2),
                "pitch_deg": round(st.pitch_deg, 2),
                "base_h": None if st.base_height_m is None else round(st.base_height_m, 4),
                "cam_h": None if st.camera_height_m is None else round(st.camera_height_m, 4)}

    # ---------------------------------------------------------------- fell / rescue
    def _fell(self, st: TrueState) -> bool:
        p = self.p
        low = st.base_height_m is not None and st.base_height_m < p.fell_height_frac * p.nominal_base_height_m
        return bool(low or abs(st.roll_deg) > p.fell_tilt_deg or abs(st.pitch_deg) > p.fell_tilt_deg)

    def _stable(self, st: TrueState) -> bool:
        ok_h = st.base_height_m is None or st.base_height_m > 0.8 * self.p.nominal_base_height_m
        return ok_h and abs(st.roll_deg) < 15.0 and abs(st.pitch_deg) < 15.0

    def _take_snapshot(self, st: TrueState) -> None:
        self._snaps.append({"t": st.t, "backend": self.backend.snapshot(), "odo": self.odo.state()})
        self._next_snap = st.t + self.p.rescue_snapshot_period_s

    def _rescue(self, st: TrueState, tag: str) -> None:
        """Put the robot back to its last stable pose at least one snapshot period old; the run is marked rescued."""
        cands = [s for s in self._snaps if s["t"] <= st.t - self.p.rescue_snapshot_period_s]
        snap = cands[-1] if cands else self._snaps[0]
        self._record(st, force=True)                       # the fallen pose, then the jump (same t), flagged
        self.backend.restore(snap["backend"])
        st2 = self.backend.true_state()
        self.odo.restore(snap["odo"], st2.xy_yaw(), st2.t)
        self._true_prev = (st2.x, st2.y)                   # a rescue's jump is not walked (score: path_length)
        self._record(st2, force=True, rescue=True)
        self.rescues += 1
        self._truth_events.append({"t": round(st.t, 3), "event": "rescue", "during": tag,
                                   "fell_state": self._true_dict(st), "restored_to_t": round(snap["t"], 3),
                                   "restored_state": self._true_dict(st2)})
        self._sim_log({"op": "rescue", "t": round(st.t, 3), "during": tag, "rescues": self.rescues})
        self.log.executor({"t": round(st.t, 3), "check": "fell", "during": tag})
        for _ in range(max(1, int(round(self.p.rescue_stand_s / self.backend.control_dt)))):
            self._tick(0.0, 0.0, 0.0)
        if self.p.max_rescues and self.rescues >= self.p.max_rescues:
            self.end_reason = END_RESCUE_LIMIT
            self._sim_log({"op": "episode_end", "t": round(self.backend.sim_time(), 3), "end_reason": self.end_reason,
                           "rescues": self.rescues})
            raise EpisodeEnded(END_RESCUE_LIMIT, self.rescues, {"t": round(self.backend.sim_time(), 3), "during": tag},
                               msg=f"rescue {self.rescues} of {self.p.max_rescues}: the episode ends")

    def _need_reset(self) -> None:
        if not self._reset_done:
            raise RuntimeError("call reset(start, seed) first")
        if self.end_reason is not None:
            raise EpisodeEnded(self.end_reason, self.rescues, msg=f"the episode has ended ({self.end_reason})")

    # ================================================================== EVAL SIDE ONLY (mapnav_eval.score)
    def _eval_truth(self) -> dict:
        """True trajectory, frame/rescue events, the odometry noise draw and the spawn record (candidates, chosen
        height, stance check). For ``score.EvalChannel`` only."""
        return {"run_id": self.run_id, "trajectory": list(self._truth), "events": list(self._truth_events),
                "odom_noise": None if self.odo is None else self.odo.declared(), "rescues": self.rescues,
                "end_reason": self.end_reason,
                "backend": self.backend.describe(), "spawn": getattr(self, "_spawn_truth", None),
                "out_of_area_rule": None if self._oob is None else self._oob.as_dict(),
                "run_rules": self._run_rules(),
                "loaded_identity": self.loaded_identity(), "doors": self.doors.truth(),
                **({"world": self.backend.world_record()} if hasattr(self.backend, "world_record") else {})}

    def loaded_identity(self) -> Optional[dict]:
        """The stage and policy the backend LOADED (the full run record, ``public.FULL_RUN_FILE``; ``eval_info``; the
        truth). Never on the method side (``sim.public``)."""
        fn = getattr(self.backend, "loaded_identity", None)
        out = None if fn is None else dict(fn())
        if out is not None:
            out["area_rule_sha256"] = None if self._oob is None else self._oob.identity   # the out-of-area rule
            backend = (self.session_meta.get("backend") or {}).get("name")
            if backend:                                # the simulator release (sim.backends), which pairing compares
                out["sim_backend"] = backend
        return out

    def _eval_true_pose(self) -> dict:
        return self._true_dict(self.backend.true_state())

    def _eval_run(self) -> Optional[dict]:
        """The last reset's full run record (what ``public.FULL_RUN_FILE`` holds; None before a reset)."""
        return None if self._run_full is None else dict(self._run_full)

    def _eval_info(self, oracle_enabled: bool = False) -> dict:
        """The server's full description of itself (``eval_info``: the full backend description, the loaded
        identity, the spawn pre-check, the plug-ins, the GPU lock). ``info`` without a token answers
        ``public.info`` of it."""
        from .. import __version__
        return {"harness_version": __version__, "backend": self.backend.describe(), "config": self.cfg.as_dict(),
                "run_id": self.run_id, "oracle_enabled": bool(oracle_enabled), "loaded_identity": self.loaded_identity(),
                "spawn_precheck": self.spawn_precheck_info, "body": self.session_meta.get("body"),
                "follower": self.follower_info() if hasattr(self, "follower_info") else None,
                "plugins": self.session_meta.get("plugins", []), "gpu": self.session_meta.get("gpu"),
                "plugin_groups": self.session_meta.get("plugin_groups", {}),
                "sim_backend": self.session_meta.get("backend")}

    # ================================================================== ORACLE CHANNEL ONLY (sim.oracle.OracleChannel)
    def _oracle_true_pose(self) -> dict:
        """World pose now (x, y, yaw_deg), and in a world with doors the ids of the doors opened so far
        (``doors_opened``: what an oracle row's ``pose`` passes on, so oracle_route checks the door it opened is its
        route's). Reached only through an enabled, logged OracleChannel."""
        st = self.backend.true_state()
        rec = {"t": round(st.t, 3), "x": st.x, "y": st.y, "yaw_deg": math.degrees(st.yaw)}
        if self.doors.count() or self.doors.opened:      # a world with doors: the ids opened so far (fw-27 (1))
            rec["doors_opened"] = list(self.doors.opened)
        self._sim_log({"op": "oracle_read", "t": rec["t"], "what": "true_pose"})
        return rec


class _AreaBounds:
    """EVAL SIDE: the area frame (CARLA rectangle) + ``margin_m``, tested on TRUE world positions. Built from the eval
    side's ``area_frame``, read by THE parser ``provenance.parse_area_frame``: {"frame_carla": {x0, x1, y0, y1},
    "carla_to_isaac": {"M", "t"}, "margin_m": 20.0} (e.g. band_20m.json), or the band classes file
    (band_20m_classes.json: the frame derived from its grid); never given to a method."""

    def __init__(self, d):
        from ..provenance import DEFAULT_AREA_MARGIN_M, area_rule_identity, parse_area_frame
        if not isinstance(d, dict):                      # a FILE: its identity is the file's, as the server's
            ident = area_rule_identity(d)
            d = {**json.loads(Path(d).read_text()), "margin_m": ident["margin_m"], "identity": ident["area_rule_sha256"]}
        fr = parse_area_frame(d)                         # AreaFrameError (a ValueError) when it cannot be used
        f = fr["frame_carla"]
        self.x0, self.x1, self.y0, self.y1 = f["x0"], f["x1"], f["y0"], f["y1"]
        self.source = fr["source"]
        self.M = np.asarray(fr["carla_to_isaac"]["M"], float)
        self.t = np.asarray(fr["carla_to_isaac"]["t"], float)
        self.Minv = np.linalg.inv(self.M)
        self.margin = float(d["margin_m"] if d.get("margin_m") is not None else DEFAULT_AREA_MARGIN_M)
        if d.get("identity"):
            self.identity = str(d["identity"])           # the server's: the frame FILE's sha256 + margin
        else:
            self.identity = area_rule_identity(d)["area_rule_sha256"]

    def beyond(self, x: float, y: float, z: float = 0.0) -> Optional[float]:
        """Metres past frame + margin (None while inside)."""
        cx, cy, _ = self.Minv @ (np.array([x, y, z if z is not None else 0.0]) - self.t)
        dx = max(self.x0 - cx, cx - self.x1, 0.0)
        dy = max(self.y0 - cy, cy - self.y1, 0.0)
        d = math.hypot(dx, dy)
        return None if d <= self.margin else d - self.margin

    def as_dict(self) -> dict:
        return {"frame_carla": {"x0": self.x0, "x1": self.x1, "y0": self.y0, "y1": self.y1}, "margin_m": self.margin,
                "frame_source": self.source,
                "rule": "TRUE position more than margin_m past the frame (CARLA rectangle): end_reason out_of_area"}
