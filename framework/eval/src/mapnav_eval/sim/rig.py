"""Camera rigs as data (``mapnav.rig/1``): which cameras the robot carries, as a strict JSON file, loaded and checked
here, built by every backend (one camera per rig camera, all captured in one simulator step) and recorded with every
run (owner request 2026-10-22: "freedom of adding multiple cameras").

A rig file::

    {"schema": "mapnav.rig/1", "name": "default", "description": "...",
     "cameras": [{"id": "front_b000", "width": 1280, "height": 720, "hfov_deg": 90.0,
                  "mount": {"forward_m": 0.345, "left_m": 0.0, "up_m": 0.0,
                            "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
                  "height_m": 0.325, "rgb": true, "depth": true, "near_clip_m": 0.02, "far_clip_m": 2000.0}, ...]}

- Unknown keys are refused at every level (owner rule), and so is a missing required key: ``schema``, ``name``,
  ``cameras``; per camera ``id``, ``width``, ``height``, exactly one of ``hfov_deg`` (a centred pinhole with square
  pixels) and ``intrinsics`` ({fx, fy, cx, cy} in pixels, pixel centres at integer coordinates), ``mount`` and
  ``height_m``. Optional, with these defaults: ``description`` "", each mount key 0.0, ``rgb`` and ``depth`` true,
  ``near_clip_m`` 0.02, ``far_clip_m`` 2000.0 (today's camera's).
- Camera ids are plain names (``[a-z][a-z0-9_]*``, at most 32 characters), unique. The order of ``cameras`` is the
  order of the frames of a capture.
- The walk's stop reads the depth of the rig's level forward camera (owner decision O69, ``Rig.stop_camera``): its first
  camera with yaw 0, pitch 0, roll 0 and depth, at that camera's own resolution. A run with the stop on refuses a rig
  without one (``params.stop_camera_problems``).
- The mount is the optical centre's pose on the body, relative to the TRUNK origin (the base link): ``forward_m`` +
  ahead, ``left_m`` + to the robot's left, ``up_m`` + up; ``yaw_deg`` counter-clockwise + seen from above (the
  simulator's yaw convention, ``Extrinsics.yaw_offset_deg``), ``pitch_deg`` + looking down, ``roll_deg`` + the image's
  right side down (a rotation about the optical axis), applied in that order (yaw, then pitch, then roll). A camera's
  BEARING, the angle prompts use, is clockwise: ``(-yaw_deg) mod 360`` (a camera at yaw -90 looks right, bearing 90).
- ``height_m``: the optical centre above level ground, the calibration the method gets (``Extrinsics.camera_height_m``):
  a measured number (today's 0.325 m: 0.326 m mean while walking, Isaac, area C, model_2298), or ``"derived"``: the
  executor's nominal trunk height (``ExecutorParams.nominal_base_height_m``, 0.31 m measured for model_2298) plus
  ``up_m``. A body that holds its trunk at a fixed height (the point carriers) refuses a camera whose ``height_m -
  up_m`` is not that height (``carrier.config.executor_problems``).
- Identity: ``rig_sha256`` = sha256 of the canonical JSON (sorted keys, no spaces) of ``{"schema", "cameras"}`` with
  every default filled in and a derived height resolved to its number. ``name`` and ``description`` are labels and do
  not enter it, so two files describing the same cameras share one identity. Runs on different rigs never share a
  result row (``mapnav_eval.score.check_row``) and never pair (the run rules' ``camera_sha256``).
- Shipped rigs (``rigs/`` beside this module): ``default`` (today's cameras, exactly: four 1280x720, HFOV 90, level,
  RGB-D cameras on the 0.345 m ring at bearings 0/90/180/270, ids ``front_b000`` .. ``front_b270``), ``centre`` (the
  same cameras on the point's axis: the point's own, ``data/robots/``), ``front_pair`` (two forward cameras 0.12 m apart
  with different intrinsics) and ``ring6_down`` (six cameras every 60 degrees plus a camera pitched 60 degrees down).
  Add a rig by adding a file there (or give any file by path).

The file's schema for readers outside this package is ``configs/schemas/rig/v1/rig.schema.json`` at the repository root;
the checks here are written out (no jsonschema at run time) and framework/eval's tests keep the two in agreement.

``mapnav.rig/2`` (fw-16, ``configs/schemas/rig/v2/rig.schema.json``): ``sensors`` in place of ``cameras``, each with an
``id``, a ``kind`` (``sim.sensors.KINDS``: camera, lidar, imu, contact, or a plug-in's), its ``channels`` (a camera's
are Isaac's data types: ``rgb``, ``depth``, ``normals``, ``semantic_segmentation``, ...), an optional ``privilege``
map that raises a channel's privilege and a reserved ``rate_hz`` (null: every read is on demand). A camera keeps every v1 camera field but ``rgb`` and
``depth`` (they are channels now, and it gives at least one of them, which is what the views and the walk's stop
read); any other kind has a ``mount`` and its kind's parameters. ``rig_sha256`` of a v2 rig covers ``{schema,
sensors}``; a v1 rig keeps its identity and reads through the v1 adapter (``sensors.v1_sensors``: each camera a camera
sensor with its rgb and depth), so every rig and record of before is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from . import sensors as _sensors
from .params import CameraConfig, ExecutorParams
from ..paths import resource

SCHEMA = "mapnav.rig/1"
SCHEMA_V2 = "mapnav.rig/2"
SCHEMAS = (SCHEMA, SCHEMA_V2)
RIG_V2_KEYS = ("schema", "name", "description", "sensors")
SENSOR_KEYS = ("id", "kind", "channels", "privilege", "rate_hz")
MAX_SENSORS = 64
RIGS_DIR = resource(__package__, "rigs")
DEFAULT_RIG = "default"
DERIVED = "derived"
RIG_KEYS = ("schema", "name", "description", "cameras")
CAMERA_KEYS = ("id", "width", "height", "hfov_deg", "intrinsics", "mount", "height_m", "rgb", "depth", "near_clip_m",
               "far_clip_m")
MOUNT_KEYS = ("forward_m", "left_m", "up_m", "yaw_deg", "pitch_deg", "roll_deg")
INTRINSICS_KEYS = ("fx", "fy", "cx", "cy")
CAMERA_DEFAULTS = {"rgb": True, "depth": True, "near_clip_m": 0.02, "far_clip_m": 2000.0}
ID_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_BEARING_SUFFIX = re.compile(r"_b\d{3}$")
MAX_CAMERAS = 32
MAX_SIDE_PX = 8192
MAX_OFFSET_M = 2.0                      # a mount farther than this from the trunk origin is a typo, not a robot


class RigError(ValueError):
    """A rig file the strict format refuses; the message names the key."""


@dataclass(frozen=True)
class Rig:
    """A loaded rig: its cameras (``CameraConfig``, in the file's order), its resolved document and identity."""
    name: str
    description: str
    cameras: Tuple[CameraConfig, ...]
    document: dict                      # the resolved rig (defaults filled, a derived height as its number)
    sha256: str                         # rig_sha256 (module text)
    source: str                         # "rigs/<name>.json" for a shipped rig, else the file's path
    sensors: Tuple[_sensors.Sensor, ...] = ()     # every sensor (a v1 rig: its cameras, sensors.v1_sensors)

    @property
    def channels(self) -> dict:
        """{``<sensor>.<channel>``: ``sensors.Channel``} of every sensor, in the rig's order."""
        return _sensors.channels_of(self.sensors)

    def channel_summary(self) -> dict:
        """{channel: {sensor, kind, channel, dtype, shape, privilege, frame_id, rate_hz}} (what a harness's declared
        reads are checked against, ``mapnav_agent.config.read_problems``)."""
        return _sensors.summary(self.channels)

    @property
    def camera_ids(self) -> Tuple[str, ...]:
        return tuple(c.camera_id for c in self.cameras)

    def camera(self, camera_id: str) -> CameraConfig:
        for c in self.cameras:
            if c.camera_id == camera_id:
                return c
        raise KeyError(f"rig {self.name!r} has no camera {camera_id!r} (its cameras: {list(self.camera_ids)})")

    @property
    def stop_camera(self) -> Optional[CameraConfig]:
        """The camera whose depth the walk's stop reads (owner decision O69): its first camera, in the file's order,
        that looks level and straight ahead (bearing 0, pitch 0, roll 0) with depth; None for a rig without one."""
        return next((c for c in self.cameras if c.depth and bearing_of(c) == 0.0 and c.pitch_deg == 0.0
                     and c.roll_deg == 0.0), None)

    def bearings(self) -> dict:
        """{camera id: its clockwise bearing in [0, 360)} (what a frame of that camera carries)."""
        return {c.camera_id: bearing_of(c) for c in self.cameras}

    def summary(self) -> dict:
        """What a role's camera choice is checked against (``mapnav_agent.config.camera_problems``): per camera its
        bearing and pitch."""
        return {c.camera_id: {"bearing_deg": bearing_of(c), "pitch_deg": float(c.pitch_deg)} for c in self.cameras}

    def as_dict(self) -> dict:
        """The resolved document with its identity (what run.json and report.json record)."""
        return {**self.document, "rig_sha256": self.sha256}


def bearing_of(camera: CameraConfig) -> float:
    """A camera's clockwise bearing in [0, 360) from its counter-clockwise yaw (0.0, never -0.0)."""
    return (0.0 - float(camera.yaw_offset_deg)) % 360.0


def _where(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _closed(obj: Any, allowed, where: str, required=()) -> None:
    if not isinstance(obj, Mapping):
        raise RigError(f"{where or 'the rig'} must be a JSON object")
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise RigError(f"{where or 'the rig'}: unknown keys {unknown} are refused (its keys: {list(allowed)})")
    missing = [k for k in required if k not in obj]
    if missing:
        raise RigError(f"{where or 'the rig'}: missing keys {missing}")


def _number(value: Any, where: str, *, lo: Optional[float] = None, hi: Optional[float] = None,
            lo_open: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RigError(f"{where} must be a finite number, not {json.dumps(value)}")
    v = float(value)
    if lo is not None and (v <= lo if lo_open else v < lo) or hi is not None and v > hi:
        raise RigError(f"{where} = {v:g} is outside {'(' if lo_open else '['}{lo}, {hi}]")
    return v


def _integer(value: Any, where: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise RigError(f"{where} must be a whole number in [{lo}, {hi}], not {json.dumps(value)}")
    return int(value)


def _flag(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise RigError(f"{where} must be true or false, not {json.dumps(value)}")
    return value


def _camera(raw: Any, where: str) -> dict:
    """One camera, checked and resolved (every default filled, a derived height as its number)."""
    _closed(raw, CAMERA_KEYS, where, required=("id", "width", "height", "mount", "height_m"))
    cid = raw["id"]
    if not isinstance(cid, str) or not ID_RE.fullmatch(cid):
        raise RigError(f"{where}.id must be a plain name ([a-z][a-z0-9_]*, at most 32 characters), not "
                       f"{json.dumps(cid)}")
    if cid == "all":
        raise RigError(f"{where}.id 'all' names every camera in a role's camera option (not a camera id)")
    width = _integer(raw["width"], f"{where}.width", 16, MAX_SIDE_PX)
    height = _integer(raw["height"], f"{where}.height", 16, MAX_SIDE_PX)
    out: dict = {"id": cid, "width": width, "height": height}
    if ("hfov_deg" in raw) == ("intrinsics" in raw):
        raise RigError(f"{where}: give exactly one of hfov_deg (a centred pinhole) and intrinsics ({{fx, fy, cx, cy}})")
    if "hfov_deg" in raw:
        out["hfov_deg"] = _number(raw["hfov_deg"], f"{where}.hfov_deg", lo=1.0, hi=179.0)
    else:
        intr = raw["intrinsics"]
        _closed(intr, INTRINSICS_KEYS, f"{where}.intrinsics", required=INTRINSICS_KEYS)
        out["intrinsics"] = {
            "fx": _number(intr["fx"], f"{where}.intrinsics.fx", lo=0.0, lo_open=True),
            "fy": _number(intr["fy"], f"{where}.intrinsics.fy", lo=0.0, lo_open=True),
            "cx": _number(intr["cx"], f"{where}.intrinsics.cx", lo=-0.5, hi=width - 0.5),
            "cy": _number(intr["cy"], f"{where}.intrinsics.cy", lo=-0.5, hi=height - 0.5)}
    mount = raw["mount"]
    out["mount"] = _mount(mount, where)
    h = raw["height_m"]
    if h == DERIVED:
        h = round(ExecutorParams().nominal_base_height_m + out["mount"]["up_m"], 9)
    out["height_m"] = _number(h, f"{where}.height_m (a measured number or {DERIVED!r})", lo=0.0, lo_open=True,
                              hi=MAX_OFFSET_M + 1.0)
    for k in ("rgb", "depth"):
        out[k] = _flag(raw.get(k, CAMERA_DEFAULTS[k]), f"{where}.{k}")
    if not (out["rgb"] or out["depth"]):
        raise RigError(f"{where}: a camera gives rgb, depth or both")
    out["near_clip_m"] = _number(raw.get("near_clip_m", CAMERA_DEFAULTS["near_clip_m"]), f"{where}.near_clip_m",
                                 lo=0.0, lo_open=True)
    out["far_clip_m"] = _number(raw.get("far_clip_m", CAMERA_DEFAULTS["far_clip_m"]), f"{where}.far_clip_m",
                                lo=out["near_clip_m"], lo_open=True)
    return out


MOUNT_LIMITS = {"forward_m": (-MAX_OFFSET_M, MAX_OFFSET_M), "left_m": (-MAX_OFFSET_M, MAX_OFFSET_M),
                "up_m": (-MAX_OFFSET_M, MAX_OFFSET_M), "yaw_deg": (-360.0, 360.0), "pitch_deg": (-90.0, 90.0),
                "roll_deg": (-180.0, 180.0)}


def _mount(mount: Any, where: str) -> dict:
    """A mount, checked and resolved (each key 0.0 unless given)."""
    _closed(mount, MOUNT_KEYS, f"{where}.mount")
    return {k: _number(mount.get(k, 0.0), f"{where}.mount.{k}", lo=MOUNT_LIMITS[k][0], hi=MOUNT_LIMITS[k][1])
            for k in MOUNT_KEYS}


def camera_config(cam: Mapping) -> CameraConfig:
    """The simulator's camera (``CameraConfig``) of one resolved rig camera."""
    m = cam["mount"]
    intr = cam.get("intrinsics")
    if intr is None:
        hfov = cam["hfov_deg"]
        fx = fy = cx = cy = None
    else:
        fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
        hfov = math.degrees(2.0 * math.atan((cam["width"] / 2.0) / fx))
    return CameraConfig(camera_id=cam["id"], width=cam["width"], height=cam["height"], hfov_deg=hfov,
                        pitch_deg=m["pitch_deg"], forward_m=m["forward_m"], left_m=m["left_m"], mount_up_m=m["up_m"],
                        height_m=cam["height_m"], rgb=cam["rgb"], depth=cam["depth"], near_clip_m=cam["near_clip_m"],
                        far_clip_m=cam["far_clip_m"], yaw_offset_deg=m["yaw_deg"], roll_deg=m["roll_deg"],
                        fx=fx, fy=fy, cx=cx, cy=cy)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def rig_sha256(document: Mapping) -> str:
    """The identity of a resolved rig document: its schema and cameras (v1) or sensors (v2) (module text)."""
    part = "sensors" if document["schema"] == SCHEMA_V2 else "cameras"
    return hashlib.sha256(canonical({"schema": document["schema"], part: document[part]}).encode()).hexdigest()


def _check_ids(ids, cameras) -> None:
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        cams_only = list(ids) == list(cameras)
        raise RigError(f"camera ids repeat: {dup}" if cams_only else f"sensor ids repeat: {dup}")
    for cid in cameras:  # a stored view's id is the camera id plus _bNNN unless the id ends so (memory.view_id_for)
        base = _BEARING_SUFFIX.sub("", cid)
        if base != cid and base in cameras:
            raise RigError(f"camera ids {base!r} and {cid!r}: a view of {base!r} could be named {cid!r}")


def _v2_sensor(raw: Any, where: str) -> Tuple[dict, Any]:
    """One v2 sensor, checked and resolved: (its resolved document, its camera's resolved v1 fields or None)."""
    if not isinstance(raw, Mapping):
        raise RigError(f"{where} must be a JSON object")
    kind_name = raw.get("kind")
    kind = _sensors.KINDS.get(kind_name) if isinstance(kind_name, str) else None
    if kind is None:
        raise RigError(f"{where}.kind must be one of {sorted(_sensors.KINDS)} (a plug-in adds a kind with "
                       f"sim.sensors.register_kind), not {json.dumps(kind_name)}")
    sid = raw.get("id")
    if not isinstance(sid, str) or not ID_RE.fullmatch(sid) or sid == "all":
        raise RigError(f"{where}.id must be a plain name ([a-z][a-z0-9_]*, at most 32 characters, not 'all'), not "
                       f"{json.dumps(sid)}")
    if kind_name == _sensors.CAMERA:
        own = [k for k in CAMERA_KEYS if k not in ("rgb", "depth")]
        _closed(raw, SENSOR_KEYS + tuple(own), where, required=("id", "kind", "channels"))
        chans = raw["channels"] if isinstance(raw["channels"], list) else []
        v1 = {k: raw[k] for k in own if k in raw}
        v1.update(rgb="rgb" in chans, depth="depth" in chans)
        if not (v1["rgb"] or v1["depth"]):
            raise RigError(f"{where}.channels: a camera gives rgb, depth or both (what the views and the walk's stop "
                           "read), and any other data types beside them")
        cam = _camera(v1, where)
        size, mount = (cam["height"], cam["width"]), cam["mount"]
    else:
        _closed(raw, SENSOR_KEYS + ("mount",) + kind.param_keys, where, required=("id", "kind", "channels"))
        cam, size = None, (0, 0)
        mount = _mount(raw.get("mount", {}), where)
    given = raw.get("privilege") if isinstance(raw.get("privilege"), Mapping) else {}
    raised = sorted(k for k, v in given.items() if k in ("rgb", "depth") and v != _sensors.METHOD) \
        if kind_name == _sensors.CAMERA else []
    if raised:
        raise RigError(f"{where}.privilege {raised}: a camera's rgb and depth are method channels (the views serve them "
                       "to the method); raise another data type's privilege, or leave the channel out")
    try:
        _sensor, part = _sensors.resolve_sensor(sid, kind_name, raw, where, size=size, mount=mount)
    except ValueError as exc:
        raise RigError(str(exc)) from None
    doc = {"id": sid, "kind": kind_name}
    if cam is not None:
        doc.update({k: v for k, v in cam.items() if k not in ("id", "rgb", "depth")})
    else:
        doc["mount"] = mount
    doc.update(part)
    return doc, cam


def _sensor_of(doc: Mapping) -> "_sensors.Sensor":
    """The Sensor of a resolved v2 sensor document."""
    size = (doc["height"], doc["width"]) if doc["kind"] == _sensors.CAMERA else (0, 0)
    params = {k: doc[k] for k in _sensors.kind_named(doc["kind"]).param_keys}
    return _sensors.Sensor(id=doc["id"], kind=doc["kind"], channels=tuple(doc["channels"]),
                           privilege=dict(doc["privilege"]), rate_hz=doc["rate_hz"], mount=dict(doc["mount"]),
                           params=params, size=size)


def _from_v2(raw: Mapping, name: str, description: str, recorded, source: str) -> "Rig":
    _closed(raw, RIG_V2_KEYS, "", required=("schema", "name", "sensors"))
    items = raw["sensors"]
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_SENSORS:
        raise RigError(f"sensors must be a list of 1 to {MAX_SENSORS} sensors")
    resolved = [_v2_sensor(x, f"sensors[{i}]") for i, x in enumerate(items)]
    cams = [cam for _doc, cam in resolved if cam is not None]
    if not cams:
        raise RigError("sensors: a rig carries at least one camera (the views and the walk's stop read one)")
    if len(cams) > MAX_CAMERAS:
        raise RigError(f"sensors: at most {MAX_CAMERAS} cameras")
    _check_ids([d["id"] for d, _c in resolved], [c["id"] for c in cams])
    document = {"schema": SCHEMA_V2, "name": name, "description": description, "sensors": [d for d, _c in resolved]}
    sha = rig_sha256(document)
    if recorded is not None and recorded != sha:
        raise RigError(f"the recorded rig_sha256 {recorded} is not its sensors' ({sha})")
    return Rig(name=name, description=description, cameras=tuple(camera_config(c) for c in cams), document=document,
               sha256=sha, source=source, sensors=tuple(_sensor_of(d) for d, _c in resolved))


def from_document(raw: Any, source: str = "<document>") -> Rig:
    """A rig from its JSON value (a file's content, or a recorded rig, which may carry its ``rig_sha256``: it must
    match); RigError names what is refused."""
    if isinstance(raw, Mapping) and "rig_sha256" in raw:
        recorded, raw = raw["rig_sha256"], {k: v for k, v in raw.items() if k != "rig_sha256"}
    else:
        recorded = None
    if not isinstance(raw, Mapping):
        raise RigError("the rig must be a JSON object")
    if raw.get("schema") not in SCHEMAS:
        raise RigError(f"schema must be {SCHEMA!r} or {SCHEMA_V2!r}, not {json.dumps(raw.get('schema'))}")
    _closed(raw, RIG_KEYS if raw["schema"] == SCHEMA else RIG_V2_KEYS, "",
            required=("schema", "name", "cameras" if raw["schema"] == SCHEMA else "sensors"))
    name = raw["name"]
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise RigError(f"name must be a plain name ([a-z0-9][a-z0-9_.-]*), not {json.dumps(name)}")
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise RigError("description must be a string")
    if raw["schema"] == SCHEMA_V2:
        return _from_v2(raw, name, description, recorded, source)
    cams = raw["cameras"]
    if not isinstance(cams, list) or not 1 <= len(cams) <= MAX_CAMERAS:
        raise RigError(f"cameras must be a list of 1 to {MAX_CAMERAS} cameras")
    resolved = [_camera(c, f"cameras[{i}]") for i, c in enumerate(cams)]
    ids = [c["id"] for c in resolved]
    _check_ids(ids, ids)
    document = {"schema": SCHEMA, "name": name, "description": description, "cameras": resolved}
    sha = rig_sha256(document)
    if recorded is not None and recorded != sha:
        raise RigError(f"the recorded rig_sha256 {recorded} is not its cameras' ({sha})")
    cameras = tuple(camera_config(c) for c in resolved)
    return Rig(name=name, description=description, cameras=cameras, document=document, sha256=sha, source=source,
               sensors=_sensors.v1_sensors(cameras))


def shipped() -> Tuple[str, ...]:
    """The names of the shipped rigs (``rigs/*.json``)."""
    return tuple(sorted(p.stem for p in RIGS_DIR.glob("*.json")))


def load(name_or_path: Optional[str] = None) -> Rig:
    """A shipped rig by name (None: ``default``), or a rig file by path (anything with a ``/`` or ending ``.json``)."""
    ref = DEFAULT_RIG if name_or_path is None else str(name_or_path)
    if "/" in ref or ref.endswith(".json"):
        path, source = Path(ref), str(ref)
    else:
        if not NAME_RE.fullmatch(ref) or not (RIGS_DIR / f"{ref}.json").is_file():
            raise RigError(f"no shipped rig {ref!r} (shipped: {list(shipped())}; or give a rig file's path)")
        path, source = RIGS_DIR / f"{ref}.json", f"rigs/{ref}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RigError(f"rig file {ref}: {exc.strerror or exc}") from None
    except json.JSONDecodeError as exc:
        raise RigError(f"rig file {ref} is not JSON ({exc.msg}, line {exc.lineno})") from None
    if isinstance(raw, Mapping) and "rig_sha256" in raw:
        raise RigError(f"rig file {ref}: rig_sha256 is computed, never written in a rig file")
    return from_document(raw, source)


def default_rig() -> Rig:
    return load(DEFAULT_RIG)


__all__ = ["CAMERA_KEYS", "DEFAULT_RIG", "DERIVED", "MOUNT_KEYS", "RIGS_DIR", "Rig", "RigError", "SCHEMA", "SCHEMA_V2",
           "bearing_of", "camera_config", "default_rig", "from_document", "load", "rig_sha256", "shipped"]
