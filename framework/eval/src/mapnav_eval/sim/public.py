"""What the method side may read about its run (round 3 T20): allow-lists, in this one module.

The benchmark tests whether a method finds the gap between its map and the world from what it senses. So nothing a
method can read about its run may say which stage, world rung, weather condition, light, object or event the world
has. Two places held that before T20: the run folder's ``run.json`` (``BackendSim.reset``) and the server's ``info``
call (``sim.server.handle``), which needs no token. Each now carries a PUBLIC form built here:

- ``description(full)``: the backend's description (``RobotBackend.describe()``) cut to ``DESCRIPTION``, the robot-side
  keys (what a robot's own software knows: its cameras, its executor's and renderer's own settings, its policy and
  body). A key a backend adds to ``describe()`` is NOT public until it is added to ``DESCRIPTION`` (a test holds it).
- ``run_record(full)``: the method-visible ``run.json``: ``RUN`` of the full run record, its ``backend`` the public
  description, its ``session`` cut to ``SESSION``, its ``spawn`` to ``spawn(...)``.
- ``info(full)``: the answer of ``info`` without a token: ``INFO`` of the full answer, its ``backend`` the public
  description.
- ``error_reply(exc, method)``: the reply to a failed call of a caller without the eval token (round 3 T23):
  ``ERROR_REPLY`` of the full one, never its traceback or the exception's ``info``; the message only of a public error
  (the token rules' refusal, an ended episode's, the caller's own request refused: ``PUBLIC_REFUSAL_CODES``; the
  public spawn failure), with any path in it marked out (``scrub_paths``), else ``ERROR_WITHHELD``.

The full forms stay what they were, for the evaluation side only: the run record as ``FULL_RUN_FILE`` in the run's
eval-side folder (``<eval_dir>/<run_id>/``, beside ``executor.jsonl``), the full answer as ``eval_info`` (the eval
token, like every ``eval_*`` call), and a failed call's full reply (its message, ``info`` and traceback) to a caller
with the eval token and in the server's log, an ``ERROR_LOG_PREFIX`` entry per failed call (``sim.server.serve``). A
recorded run of before T20 has no ``FULL_RUN_FILE``: its ``run.json`` is the full record (``full_run_record`` reads
either).

Every list is recursive, a rule per key: ``True`` a plain value (a mapping there, or a list holding one, is left out,
never passed through); a mapping of rules, the value's own allowed sub-keys (so a sub-key added under a kept mapping
is hidden until it is listed); ``Each(rules)``, the same rules for every value of a mapping (the cameras, by id);
``WHOLE``, a value passed whole on purpose (a record that is the robot's or the method's own, named with its reason);
a function, the value's public form (the spawn record, the description).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

SCHEMA = "mapnav.public-run/1"          # what the public forms carry under ``public``: they were cut by this module
FULL_RUN_FILE = "run_full.json"         # the full run record, in the run's eval-side folder
WHOLE = "whole"                         # a rule: the value passed whole, on purpose


class Each:
    """A rule: ``rules`` for every value of a mapping (its keys are names, such as camera ids)."""

    def __init__(self, rules: Mapping):
        self.rules = rules


# One camera of the rig (``params.CameraConfig``'s fields; a test holds the two equal).
CAMERA = dict.fromkeys(("camera_id", "width", "height", "hfov_deg", "pitch_deg", "forward_m", "mount_up_m", "height_m",
                        "rgb", "depth", "near_clip_m", "far_clip_m", "yaw_offset_deg", "left_m", "roll_deg", "fx", "fy",
                        "cx", "cy"), True)
# The point carrier's parameters (``carrier.CarrierParams``' fields; a test holds the two equal).
CARRIER_PARAMS = dict.fromkeys(("radius_m", "height_m", "base_height_m", "max_step_up_m", "max_step_down_m",
                                "max_slope_deg", "clearance_m", "slide_limit_deg", "sample_spacing_m",
                                "velocity_tau_s", "max_speed_m_s", "max_yaw_rate_rad_s", "source"), True)
# The backend description's robot-side keys (``describe()`` of every backend: sim.isaac.backend, sim.carrier,
# sim.kinematic). Left out on purpose, as world-side: ``stage``, ``area_manifest``, ``mdl_search_paths`` (scene file
# paths); ``world``, ``world_sha256``, ``boxes``, ``surfaces`` (the world's identity and contents); ``weather``,
# ``run_lights``, ``scene_render_settings`` (the condition, the run's lights, the scene's exposure); ``physics_scene``,
# ``round_colliders``, ``terrain_friction`` (the stage's physics and colliders); ``timing`` (its stage load time);
# ``yaw_gain_err``, ``lateral_drift``, ``speed_gain_err`` (the CPU world's true motion errors); the carrier's
# ``stats`` (its true path), ``paint`` and ``scene_query_check`` (the stage's paint and colliders); ``barriers`` (the
# world's slabs, ``sim.barriers``).
DESCRIPTION = {
    "backend": True, "isaacsim": True, "kit_build": True, "control_dt": True, "physics_dt": True, "decimation": True,
    # the harness's own two renderer settings (``isaac.backend.ROBOT_RENDER_SETTINGS``), the same for every stage
    "render_settings": {"/rtx/post/histogram/enabled": True, "/rtx/post/motionblur/enabled": True},
    "render_warmup": True, "render_settle": True,
    "render_sync": {"rule": True, "max_render_updates": True, "tol_m": True, "tol_rot": True},
    "cameras": Each(CAMERA),
    # the harness's own physics setting as read back (``isaac.backend.PHYSICS_SETTINGS``), the same for every stage
    "physics_settings": {"/physics/collisionApproximateCylinders": True},
    "robot": True, "robot_usd": True, "robot_mass_kg": True, "robot_friction": True, "dof_order": True,
    "actuator": True, "policy": True, "policy_sha256": True,
    "policy_info": {"iter": True, "actor_layers": True, "obs_dim": True, "normaliser": True},
    "locomotion_inputs": True,
    "legged_policy": {"loaded": True, "used_for_locomotion": True},
    "tau_s": True,
    "locomotion": {"kind": True, "label": True, "params": CARRIER_PARAMS, "params_sha256": True},
}
# The run's body (``bodies.BodySpec.record``) and simulator release (``backends.BackendSpec.record``): the robot's own.
BODY = {"name": True, "backend_name": True, "label": True, "door_policy": True,
        "sim_config_requires": WHOLE,       # the simulator settings the body requires (its executor's)
        "config": WHOLE}                    # the identity of the body's own config file
SIM_BACKEND = {"name": True, "family": True, "release": True,
               "capabilities": WHOLE}       # the release's capability flags
# The server session (``sim.server.main``). Left out: ``world``, ``weather`` (the rung's and the condition's names and
# sha256), ``plugins``, ``plugin_groups`` (the evaluation side's plug-ins), ``gpu`` (the GPU lock's holder), and the
# door slot's ``doors`` (how many doors the stage has: a construction rung can have another number than the floor).
SESSION = {"server_pid": True, "episode_isolation": True, "episodes_served": True, "body": BODY,
           "backend": SIM_BACKEND,
           "doors": {"policy": True, "rule": True, "step_up_m": True, "step_up_source": True}}
# The spawn record's keys in the run folder (``BackendSim._spawn_public``). Left out: ``n_candidates`` (how many
# surfaces stand over the start) and ``verification`` (the stance check's measurements: heights, headroom, overlaps).
SPAWN = ("z_given", "rule", "details")


def _cut(value: Any, rule: Any) -> Any:
    """``value`` by ``rule`` (the module docstring's rules); ``_LEFT_OUT`` when nothing of it is public."""
    if rule is WHOLE:
        return value
    if callable(rule):
        return rule(value)
    if isinstance(rule, Each):
        if not isinstance(value, Mapping):
            return _LEFT_OUT
        return {k: v for k, v in ((k, _cut(v, rule.rules)) for k, v in value.items()) if v is not _LEFT_OUT}
    if isinstance(rule, Mapping):
        if not isinstance(value, Mapping):
            return _LEFT_OUT
        out = {}
        for key, sub in rule.items():
            if key in value:
                got = _cut(value[key], sub)
                if got is not _LEFT_OUT:
                    out[key] = got
        return out
    if isinstance(value, Mapping) or (isinstance(value, (list, tuple)) and any(isinstance(v, Mapping) for v in value)):
        return _LEFT_OUT                    # a plain value's rule, a mapping's value: never passed through
    return value


_LEFT_OUT = object()


def description(full: Optional[Mapping]) -> Optional[dict]:
    """The public description of a backend's full one (``DESCRIPTION``); None for None."""
    return None if full is None else _cut(full, DESCRIPTION)


def spawn(record: Optional[Mapping]) -> Optional[dict]:
    """The run folder's spawn record (``SPAWN``) of the one ``BackendSim._spawn_public`` makes, with ``ok`` the stance
    check's verdict (None: not checked); None for None."""
    if record is None:
        return None
    out = {k: record[k] for k in SPAWN if k in record}
    verification = record.get("verification")
    out["ok"] = None if not isinstance(verification, Mapping) else verification.get("ok")
    return out


# The run record's keys (``BackendSim.reset``). Left out: ``loaded_identity`` (the stage's and the world's sha256),
# ``spawn_precheck`` (the spawn pre-check's file and its verdict on the loaded stage).
RUN = {"harness_version": True, "run_id": True, "seed": True, "start_pose_id": True, "start_given_as_pose": True,
       "sim_config": WHOLE,                 # the executor, odometry noise and rig the method's robot runs with
       "sim_config_sha256": True, "backend": description, "conventions": True,
       "user_decisions": WHOLE,             # the owner's decisions on the executor (params.USER_DECISIONS)
       "hardware": WHOLE,                   # the rig and its stop camera
       "run_config": lambda rc: None if rc is None else _method_visible(rc),    # run_config.method_visible
       "session": SESSION, "frames_saved": WHOLE, "spawn": spawn, "wall_start": True,
       "run_meta": WHOLE}                   # the reset caller's own record (the follower of a non-default one)
# The ``info`` answer's keys without a token. Left out: ``loaded_identity``, ``spawn_precheck``, ``plugins``,
# ``plugin_groups``, ``gpu``.
INFO = {"harness_version": True, "backend": description,
        "config": WHOLE,                    # the simulator configuration: executor, odometry noise, rig
        "run_id": True, "oracle_enabled": True, "body": BODY,
        "follower": WHOLE,                  # the follower's name, resolved constants and code identity
        "sim_backend": SIM_BACKEND}


def _method_visible(run_config: Mapping) -> dict:
    from ..run_config import method_visible
    return method_visible(run_config)


def run_record(full: Mapping) -> dict:
    """The method-visible run.json of the full run record (``RUN``)."""
    return {**_cut(full, RUN), "public": SCHEMA}


def info(full: Mapping) -> dict:
    """The ``info`` answer without a token (``INFO``)."""
    return {**_cut(full, INFO), "public": SCHEMA}


SPAWN_FAILED_MSG = ("spawn failed: the robot could not be put standing at the start; the episode is not run "
                    "(class-D infrastructure failure)")


def spawn_failed(exc):
    """The ``SpawnFailed`` the reset's caller gets without a token (a ``SpawnDrift`` too): one message for every
    cause, its class and the public spawn record (``spawn``). The full one (its own message and type, the candidates,
    the stance check, the pre-check's verdict and file on the loaded stage) is the evaluation side's: ``eval_truth``'s
    ``spawn.failure`` (``EvalChannel.spawn_failure``) and ``spawn_failed.json`` in the run's eval-side folder."""
    from ..episode_end import SpawnFailed
    return SpawnFailed(SPAWN_FAILED_MSG, {"failure_class": "D", "spawn": spawn(exc.info)})


def full_run_record(run_dir: Union[str, Path], eval_dir: Union[str, Path, None] = None) -> Optional[dict]:
    """The full run record of one run for the evaluation side: ``<eval_dir>/FULL_RUN_FILE`` (the run's eval-side
    folder) when there is one, else the run folder's run.json when it is a full record (a run of before T20, which
    carries no ``public``); None when neither is there. A public run.json alone is never taken for the full record."""
    if eval_dir is not None and (Path(eval_dir) / FULL_RUN_FILE).is_file():
        return json.loads((Path(eval_dir) / FULL_RUN_FILE).read_text())
    path = Path(run_dir) / "run.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    return None if record.get("public") else record


# ----- a failed call's reply (round 3 T23) ----------------------------------------------------------------------------
# Before T23 the server answered every caller of a failed call, token or not, with the exception's message, its
# ``info`` and the last 3000 characters of its traceback: any of them can name a stage's file, a prim of the stage or a
# world rung. A caller without the eval token (the method, an oracle row's relay) now gets ``ERROR_REPLY``'s keys alone
# (``error_reply``); the client reads ``error``, ``episode_ended`` and ``spawn_failed``
# (``sim.client.Connection.call``), so nothing it uses is lost. The full reply goes to a caller with the eval token and
# to the server's log.
ERROR_REPLY = ("ok", "error", "type", "end_reason", "episode_ended", "spawn_failed")
# The errors whose message is public: the token rules' refusals (a PermissionError ``sim.server`` raises in its own
# words; one the operating system raised names a file, and is withheld) and an ended episode's (its end reason, public
# by design: ``backend_sim``); a spawn failure's is its public one (``spawn_failed``); a refusal (``SimRefusal``) by its
# code, the message only for the codes of the caller's own request: a channel the rig lacks, one its privilege does not
# reach (``sim.sensors``). Every other message is withheld (``ERROR_WITHHELD``): a refusal of the world's (``SIM-DOOR``
# names a prim of the stage) and any error from inside the simulator. A refusal's code (a constant's capitals) stays
# in the withheld message.
PUBLIC_REFUSAL_CODES = ("SENSOR-CHANNEL", "SENSOR-PRIVILEGE")
# An ended episode's ``info`` the method sees: when, during which call, the rescue total, the report of the primitive
# that ended it (the method's own call's report).
ENDED_INFO = ("t", "during", "rescues", "report")
ERROR_WITHHELD = ("the simulator could not answer {method}; what went wrong is kept on the evaluation side (the "
                  "server's log)")
# The lead of the server log's first line of a failed call's full reply: a marker with its space, as the server's
# "MAPNAV_SIM_READY " and "MAPNAV_SIM " lines are (a bare MAPNAV_* string is a variable a launch may carry: the
# remote plan's rules, test_remote_plan.py)
ERROR_LOG_PREFIX = "MAPNAV_SIM_ERROR "
PATH_MARK = "<path>"
_PATH = re.compile(r"""[^\s'"]*[/\\][^\s'"]*""")   # a word holding a slash or a backslash: a path, a URL, a prim
_CODE = re.compile(r"[A-Z][A-Z0-9]*(-[A-Z0-9]+)*")


def scrub_paths(text: Any) -> str:
    """``text`` with every word that holds a slash or a backslash (a file's path, a URL, a stage prim's path) replaced
    by ``PATH_MARK``; a word ends at a space or a quote, so a quoted path keeps its quotes."""
    return _PATH.sub(PATH_MARK, str(text))


def _token_refusal(exc: BaseException) -> bool:
    """Whether ``exc`` is a refusal of the token rules (``sim.server``): a PermissionError raised in words alone, never
    one the operating system raised (it carries an errno and names a file)."""
    return type(exc) is PermissionError and exc.errno is None and exc.filename is None


def _public_spawn_failed(exc):
    """``spawn_failed(exc)``; for one already public (``sim.server.handle``'s reset raises it) the same keys of it:
    ``SPAWN_FAILED_MSG``, class D and its public spawn record (``SPAWN`` and ``ok``)."""
    from ..episode_end import SpawnFailed
    if exc.msg != SPAWN_FAILED_MSG:
        return spawn_failed(exc)
    record = exc.info.get("spawn")
    kept = {k: record[k] for k in (*SPAWN, "ok") if k in record} if isinstance(record, Mapping) else None
    return SpawnFailed(SPAWN_FAILED_MSG, {"failure_class": "D", "spawn": kept})


def error_reply(exc: BaseException, method: Any) -> dict:
    """The reply to a failed call of ``method`` for a caller without the eval token (``ERROR_REPLY``'s keys; the
    module's T23 section): ``error`` "<type>: <message>", the message public only for a refusal of the token rules,
    an ended episode and a refusal of ``PUBLIC_REFUSAL_CODES`` (its paths marked out, ``scrub_paths``), else
    ``ERROR_WITHHELD``; an ended episode's
    ``end_reason`` and ``episode_ended`` (``ENDED_INFO`` of its ``info``); a spawn failure's public form
    (``spawn_failed``) in ``spawn_failed``. Never a traceback, never the exception's ``info``."""
    from ..episode_end import EpisodeEnded, SpawnFailed
    from .capabilities import SimRefusal
    kind, ended, failed = type(exc).__name__, None, None
    if isinstance(exc, EpisodeEnded):
        message = scrub_paths(exc)
        ended = {"end_reason": scrub_paths(exc.end_reason), "rescues": int(exc.rescues),
                 "info": {k: exc.info[k] for k in ENDED_INFO if k in exc.info}, "msg": scrub_paths(exc.msg)}
    elif isinstance(exc, SpawnFailed):                  # its public form, whichever it was raised as
        public = _public_spawn_failed(exc)
        failed, kind, message = public.as_dict(), type(public).__name__, public.msg
    elif _token_refusal(exc) or isinstance(exc, SimRefusal) and exc.code in PUBLIC_REFUSAL_CODES:
        message = scrub_paths(exc)
    else:
        message = ERROR_WITHHELD.format(method=repr(scrub_paths(method)[:80]))
        code = getattr(exc, "code", None) if isinstance(exc, SimRefusal) else None
        if isinstance(code, str) and _CODE.fullmatch(code):
            message = f"{code}: {message}"
    out = {"ok": False, "error": f"{kind}: {message}", "type": kind,
           "end_reason": None if ended is None else ended["end_reason"], "episode_ended": ended,
           "spawn_failed": failed}
    return {key: out[key] for key in ERROR_REPLY}
