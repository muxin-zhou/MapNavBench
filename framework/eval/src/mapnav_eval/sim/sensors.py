"""Sensors as declared channels (``mapnav.rig/2``, fw-16): any sensor kind Isaac Sim offers, each with named channels,
each channel with a dtype, a shape, a frame and a privilege, so a new sensor is data in a rig file and not an edit
to the frame type, the RPC and a table of inputs.

- A sensor KIND (``KINDS``) names the channels a sensor of that kind may give: ``camera`` (Isaac's camera data types,
  as Isaac Lab's ``CameraCfg.data_types`` names them: ``rgb``, ``depth``, ``normals``, ``semantic_segmentation``,
  ...), ``lidar`` (a ray caster or an RTX lidar: ``ranges``, ``points``), ``imu`` (``lin_acc``, ``ang_vel``,
  ``quat``) and ``contact`` (``net_forces``). ``register_kind`` adds one: an installed distribution's ``map2world.sensor_kinds`` entry point (a
  ``SensorKind``, ``mapnav_eval.extensions``), or a ``--plugin`` module for development.
- A CHANNEL is ``<sensor id>.<channel>`` (``front_b000.rgb``, ``lidar0.ranges``): its kind, dtype, shape, frame
  (the sensor's id: its mount on the trunk) and privilege.
- A PRIVILEGE says who may read a channel: ``method`` (rgb, depth, lidar, IMU: what a robot has), ``oracle``
  (segmentation and instance ids are ground-truth labels: only a labelled oracle row, through the oracle token),
  ``eval`` (refused on the simulator socket; no evaluation-side reader of such a channel exists yet). A channel's
  privilege is its kind's default for that channel; a rig may raise it (``"privilege": {"depth": "oracle"}``), never
  lower it.
- ``rate_hz`` is reserved: every read is on demand and no backend reads at a rate, so a rig that gives a number is
  refused (null or left out), rather than recording a rate that never happens.
- A mapnav.rig/1 rig reads through ``v1_sensors``: each camera is a camera sensor with its ``rgb`` and ``depth``
  channels (the adapter keeps every rig, record and identity of before).
- What crosses the socket is one ``Payload`` per channel read (``mapnav_eval.sim.api.Payload``).

Backends say what they render by their ``sensor_kinds`` flag (``sim.capabilities``): a camera data type by its name
(``rgb``, ``depth``, ...), any other kind by the kind (``lidar``). ``kinds_needed`` is what a rig asks of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Mapping, Optional, Tuple

from ..extensions import Group
from .capabilities import SimRefusal

METHOD, ORACLE, EVAL = "method", "oracle", "eval"
PRIVILEGES = (METHOD, ORACLE, EVAL)               # lowest first: a rig may only move a channel to the right
ON_SOCKET = (METHOD, ORACLE)                      # an eval channel never crosses the simulator socket
CAMERA = "camera"
UNKNOWN_CHANNEL = "SENSOR-CHANNEL"
PRIVILEGE_REFUSED = "SENSOR-PRIVILEGE"


@dataclass(frozen=True)
class ChannelType:
    """One channel a kind gives: its dtype on the wire, its shape (``"H"``/``"W"`` the camera's height and width,
    ``"N"`` a lidar's rays; numbers fixed), its default privilege and, for a camera, Isaac's annotator."""
    dtype: str
    shape: Tuple[object, ...]
    privilege: str = METHOD
    annotator: Optional[str] = None
    doc: str = ""


@dataclass(frozen=True)
class SensorKind:
    """A kind of sensor: its channels and the checker of its own parameters (``params(raw, where) -> dict``, the
    resolved parameters, every default filled; it raises ``ValueError`` naming the key)."""
    name: str
    channels: Mapping[str, ChannelType]
    params: Callable[[Mapping, str], dict]
    summary: str = ""
    param_keys: Tuple[str, ...] = ()                  # the keys of its parameters in a rig file


def _camera_params(raw: Mapping, where: str) -> dict:          # a camera's parameters are checked by sim.rig
    return {}


def _number(raw: Mapping, key: str, where: str, default: float, lo: float, hi: float) -> float:
    v = raw.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
        raise ValueError(f"{where}.{key} must be a number in [{lo}, {hi}], not {v!r}")
    return float(v)


def _lidar_params(raw: Mapping, where: str) -> dict:
    rays = raw.get("rays", 360)
    if isinstance(rays, bool) or not isinstance(rays, int) or not 1 <= rays <= 65536:
        raise ValueError(f"{where}.rays must be a whole number in [1, 65536], not {rays!r}")
    out = {"rays": rays, "hfov_deg": _number(raw, "hfov_deg", where, 360.0, 1.0, 360.0),
           "min_range_m": _number(raw, "min_range_m", where, 0.05, 0.0, 1000.0),
           "max_range_m": _number(raw, "max_range_m", where, 30.0, 0.01, 1000.0)}
    if out["max_range_m"] <= out["min_range_m"]:
        raise ValueError(f"{where}.max_range_m must be above min_range_m")
    return out


def _no_params(raw: Mapping, where: str) -> dict:
    return {}


H, W, N = "H", "W", "N"
KINDS: Dict[str, SensorKind] = {}


def register_kind(kind: SensorKind) -> None:
    """Add a sensor kind. Refused (ValueError): a name taken, an unknown privilege, a dtype the wire refuses."""
    from .rpc import ALLOWED_DTYPES
    if kind.name in KINDS:
        raise ValueError(f"sensor kind {kind.name!r} refused: the name is taken")
    for name, ct in kind.channels.items():
        if ct.privilege not in PRIVILEGES or ct.dtype not in ALLOWED_DTYPES:
            raise ValueError(f"sensor kind {kind.name!r}, channel {name!r}: privilege one of {PRIVILEGES} and a dtype "
                             f"the wire takes ({sorted(ALLOWED_DTYPES)})")
    KINDS[kind.name] = kind


_PLUGINS = Group("sensor_kinds", register_kind, lookup=lambda name: KINDS.get(name))


def kind_named(name: str) -> Optional[SensorKind]:
    """The sensor kind ``name`` (None: no such kind), after the installed ``map2world.sensor_kinds`` plug-ins join."""
    _PLUGINS.ensure()
    return KINDS.get(name)


# Isaac's camera data types (Isaac Lab's CameraCfg.data_types names; the Replicator annotator each reads).
register_kind(SensorKind(CAMERA, {
    "rgb": ChannelType("uint8", (H, W, 3), METHOD, "rgb", "colour, the annotator's RGBA without alpha"),
    "rgba": ChannelType("uint8", (H, W, 4), METHOD, "rgb", "colour with alpha"),
    "depth": ChannelType("float32", (H, W), METHOD, "distance_to_image_plane", "metres along the optical axis"),
    "distance_to_image_plane": ChannelType("float32", (H, W), METHOD, "distance_to_image_plane", "as depth"),
    "distance_to_camera": ChannelType("float32", (H, W), METHOD, "distance_to_camera", "metres along the ray"),
    "normals": ChannelType("float32", (H, W, 3), METHOD, "normals", "surface normals in the world frame"),
    "motion_vectors": ChannelType("float32", (H, W, 2), METHOD, "motion_vectors", "pixel motion since the last frame"),
    "semantic_segmentation": ChannelType("uint32", (H, W), ORACLE, "semantic_segmentation", "semantic class ids"),
    "instance_segmentation_fast": ChannelType("int32", (H, W), ORACLE, "instance_segmentation_fast",
                                              "instance ids"),
    "instance_id_segmentation_fast": ChannelType("int32", (H, W), ORACLE, "instance_id_segmentation_fast",
                                                 "prim instance ids"),
}, _camera_params, "a pinhole camera (sim.rig's camera fields)"))
register_kind(SensorKind("lidar", {
    "ranges": ChannelType("float32", (N,), METHOD, doc="metres per ray, counter-clockwise from the sensor's axis; "
                                                       "inf = no return"),
    "points": ChannelType("float32", (N, 3), METHOD, doc="the hits in the sensor's frame (x fwd, y left, z up)"),
}, _lidar_params, "a planar ray caster: rays over hfov_deg, centred on the sensor's axis",
    ("rays", "hfov_deg", "min_range_m", "max_range_m")))
register_kind(SensorKind("imu", {
    "lin_acc": ChannelType("float32", (3,), METHOD, doc="linear acceleration in the body frame, m/s^2"),
    "ang_vel": ChannelType("float32", (3,), METHOD, doc="angular velocity in the body frame, rad/s"),
    "quat": ChannelType("float32", (4,), METHOD, doc="orientation, w x y z"),
}, _no_params, "an inertial unit on the trunk"))
register_kind(SensorKind("contact", {
    "net_forces": ChannelType("float32", (3,), METHOD, doc="net contact force on the body, N"),
}, _no_params, "a contact sensor on the body"))


@dataclass(frozen=True)
class Channel:
    """One channel of a rig: ``name`` = ``<sensor>.<channel>``."""
    name: str
    sensor: str
    kind: str
    channel: str
    dtype: str
    shape: Tuple[int, ...]
    privilege: str
    frame_id: str
    rate_hz: Optional[float] = None

    def as_dict(self) -> dict:
        return {"sensor": self.sensor, "kind": self.kind, "channel": self.channel, "dtype": self.dtype,
                "shape": list(self.shape), "privilege": self.privilege, "frame_id": self.frame_id,
                "rate_hz": self.rate_hz}


@dataclass(frozen=True)
class Sensor:
    """One sensor of a rig, resolved: id, kind, channels (in the file's order), privileges, rate, mount and its
    kind's parameters (a camera's own fields stay in the rig's camera)."""
    id: str
    kind: str
    channels: Tuple[str, ...]
    privilege: Mapping[str, str]
    rate_hz: Optional[float] = None
    mount: Mapping[str, float] = field(default_factory=dict)
    params: Mapping[str, object] = field(default_factory=dict)
    size: Tuple[int, int] = (0, 0)                      # a camera's (height, width)

    def channel_specs(self) -> Tuple[Channel, ...]:
        kind = kind_named(self.kind)
        sub = {H: self.size[0], W: self.size[1], N: int(self.params.get("rays", 0))}
        return tuple(Channel(name=f"{self.id}.{c}", sensor=self.id, kind=self.kind, channel=c,
                             dtype=kind.channels[c].dtype,
                             shape=tuple(sub.get(d, d) for d in kind.channels[c].shape),
                             privilege=self.privilege[c], frame_id=self.id, rate_hz=self.rate_hz)
                     for c in self.channels)


def resolve_sensor(sid: str, kind_name: str, raw: Mapping, where: str, *, size: Tuple[int, int] = (0, 0),
                   mount: Optional[Mapping] = None) -> Tuple[Sensor, dict]:
    """A sensor's channels, privileges and rate checked against its kind (``raw``: ``channels``, optional
    ``privilege`` and ``rate_hz``, and the kind's own parameters). Returns the Sensor and its resolved document part
    ({channels, privilege, rate_hz, **params}). ValueError names the key."""
    kind = kind_named(kind_name)
    if kind is None:
        raise ValueError(f"{where}.kind {kind_name!r} is not a sensor kind (kinds: {sorted(KINDS)}; a plug-in adds one "
                         "by a map2world.sensor_kinds entry point, or sim.sensors.register_kind)")
    chans = raw.get("channels")
    if not isinstance(chans, list) or not chans or not all(isinstance(c, str) for c in chans):
        raise ValueError(f"{where}.channels must be a non-empty list of channel names")
    unknown = [c for c in chans if c not in kind.channels]
    if unknown:
        raise ValueError(f"{where}.channels {unknown}: a {kind_name} gives {sorted(kind.channels)}")
    if len(set(chans)) != len(chans):
        raise ValueError(f"{where}.channels repeat")
    given = raw.get("privilege", {})
    if not isinstance(given, Mapping) or set(given) - set(chans):
        raise ValueError(f"{where}.privilege maps some of its channels {chans} to one of {list(PRIVILEGES)}")
    privilege = {}
    for c in chans:
        default = kind.channels[c].privilege
        level = given.get(c, default)
        if level not in PRIVILEGES:
            raise ValueError(f"{where}.privilege.{c} must be one of {list(PRIVILEGES)}, not {level!r}")
        if PRIVILEGES.index(level) < PRIVILEGES.index(default):
            raise ValueError(f"{where}.privilege.{c}: {level!r} is below the channel's own {default!r}; a rig may "
                             "raise a privilege, never lower it")
        privilege[c] = level
    rate = raw.get("rate_hz")
    if rate is not None:
        raise ValueError(f"{where}.rate_hz {rate!r}: no backend reads a sensor at a rate yet (every read is on demand); "
                         "leave rate_hz out or null")
    params = kind.params(raw, where)
    sensor = Sensor(id=sid, kind=kind_name, channels=tuple(chans), privilege=privilege,
                    rate_hz=None, mount=dict(mount or {}), params=params, size=size)
    return sensor, {"channels": list(chans), "privilege": privilege, "rate_hz": sensor.rate_hz, **params}


def v1_sensors(cameras: Iterable) -> Tuple[Sensor, ...]:
    """The v1 adapter: each ``CameraConfig`` of a mapnav.rig/1 rig as a camera sensor with its rgb and depth."""
    out = []
    for c in cameras:
        chans = tuple(n for n, on in (("rgb", c.rgb), ("depth", c.depth)) if on)
        out.append(Sensor(id=c.camera_id, kind=CAMERA, channels=chans, privilege={n: METHOD for n in chans},
                          size=(c.height, c.width)))
    return tuple(out)


def channels_of(sensors: Iterable[Sensor]) -> Dict[str, Channel]:
    """{channel name: Channel} of these sensors, in their order."""
    return {ch.name: ch for s in sensors for ch in s.channel_specs()}


def kinds_needed(sensors: Iterable[Sensor]) -> set:
    """What a rig asks of a backend's ``sensor_kinds`` flag: each camera channel by its name, any other kind by its
    kind."""
    return {c for s in sensors for c in (s.channels if s.kind == CAMERA else (s.kind,))}


def check_readable(channels: Mapping[str, Channel], names: Iterable[str], privilege: str) -> Tuple[Channel, ...]:
    """The channels ``names`` names, readable at ``privilege`` over the socket; ``SimRefusal`` otherwise: an unknown
    channel (``SENSOR-CHANNEL``), an eval channel, or one above the reader's privilege (``SENSOR-PRIVILEGE``)."""
    out = []
    for name in names:
        ch = channels.get(name)
        if ch is None:
            raise SimRefusal(UNKNOWN_CHANNEL, f"the rig has no channel {name!r}",
                             f"read one of {sorted(channels)}, or add the sensor to the rig")
        if ch.privilege not in ON_SOCKET:
            raise SimRefusal(PRIVILEGE_REFUSED, f"channel {name!r} is eval-privileged: it never crosses the simulator "
                                                "socket", "do not read it from a method or an oracle row (no "
                                                          "evaluation-side reader of eval channels exists yet)")
        if PRIVILEGES.index(ch.privilege) > PRIVILEGES.index(privilege):
            raise SimRefusal(PRIVILEGE_REFUSED, f"channel {name!r} is {ch.privilege}-privileged and the reader is "
                                                f"{privilege}", "read it only in a labelled oracle row, through the "
                                                                "oracle channel")
        out.append(ch)
    return tuple(out)


def summary(channels: Mapping[str, Channel]) -> dict:
    """{channel: its record} (what run.json, report.json and the plan's check read: ``Rig.channel_summary``)."""
    return {name: ch.as_dict() for name, ch in channels.items()}


__all__ = ["CAMERA", "kind_named", "Channel", "ChannelType", "EVAL", "KINDS", "METHOD", "ON_SOCKET", "ORACLE", "PRIVILEGES",
           "PRIVILEGE_REFUSED", "Sensor", "SensorKind", "UNKNOWN_CHANNEL", "channels_of", "check_readable",
           "kinds_needed", "register_kind", "resolve_sensor", "summary", "v1_sensors"]
