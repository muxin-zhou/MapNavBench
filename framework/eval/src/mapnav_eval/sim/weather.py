"""Weather: the light and sky of one run, a named condition of the BIM-USD corpus's conditions catalogue composed in the
stage's session layer, chosen per run and recorded.

The corpus ships the conditions in its release v0.2.2 (``ladder_release/v02p2``, 17 Nov 2026; ``CONDITIONS.json`` of
schema ``bim-usd.light-conditions/1``, revision 3): one USD layer per condition that defines only
``/World/Condition/<name>`` (a sky ``DomeLight`` chosen by the variant set "sky", a sun ``DistantLight``; ``overcast``
has no sun, ``night`` neither), each layer and sky picture pinned by sha256, the ranges a run may draw from, one robot
lamp and the exposure. The framework chooses one per run, composes it without writing into a stage file, records the
condition and what was drawn, and measures the pictures. This module is the framework's ONE reader of that format
(``read_catalogue``): a key it does not know, at any depth it reads, is a refusal that names it, never ignored. The
keys it knows are in ``KEYS``, one entry per level: the keys it needs, the keys it reads when present, and the
documentation keys it accepts and does not use (README.md's key table of the release lists the same 137 key paths).

- ROOT: the folder that holds ``CONDITIONS.json`` (the release's ``paths_relative_to``; the machine profile's
  ``conditions``). Every ``layer`` and sky ``file`` is a POSIX path relative to ROOT, never absolute, never with
  ``..``, and its bytes are checked by its sha256. ``hdri_files`` lists every sky picture of the payload: only the
  pictures a condition names are read and hashed (the others, the sources of the sun-masked skies, are never shown to
  a run); every named one must be listed there with the same sha256 and as referenced.
- The sun's intensity at an elevation is the release's formula (``sun_intensity_rule.normative`` must be
  ``"formula"``): ``I(e) = I(e0) x DNI(e) / DNI(e0)``, ``DNI(e) = 1.353 x 0.7 ^ (AM ^ 0.678)``,
  ``AM = 1 / (sin(e) + 0.50572 x (e + 6.07995) ^ -1.6364)``, e in degrees, ``e0`` the condition's default elevation,
  ``I(e0)`` the sky's ``sun_intensity_at_default_elevation`` (``sun_intensity``). The sky's
  ``sun_intensity_by_elevation`` table is informative: read in shape, never used.
- The robot lamp is one top-level block (USD names) and, per condition, a policy: ``required`` (on, never off) or a
  text that begins with ``optional`` (the run's choice ``lamp=on`` / ``lamp=off``, off when not given, never drawn).
- The exposure: a condition's own mode and settings by default, its ``comparable_across_conditions`` mode when the
  run asks ``exposure=comparable``; every setting key one of ``EXPOSURE_SETTINGS``; all of a mode's settings set and
  read back with ``EXPOSURE_READ_BACK``.

The op stacks of a condition's layer are the maintainer's: the pivot ``/World/Condition/<name>``
``[xformOp:rotateZ:sun_azimuth]``; the sun ``[xformOp:rotateZ:to_x = -90, xformOp:rotateX:elevation,
xformOp:rotateX:horizon = -90]``; the dome ``[xformOp:rotateZ:hdri_sun_to_x]`` set by its sky variant. A run authors
only the two value attributes (``sun_azimuth``, ``elevation``), the sun's intensity and the sky variant, never an op
order or a fixed op, and ``compose`` checks that the composed sun points where the rung says. The layer's own sun
colour temperature (the condition's ``colour_temperature_k``, at its default elevation) is left as authored: the
release's ``per_run_overrides`` do not name it.

The draw is salted by the value's name, not by the condition: two conditions of one episode and repeat share their
azimuth and strength draws and sit at the same point of their elevation ranges (and pick the same position in their
sorted sky lists). A run's record keeps the values as drawn; the seed is the experiment file's (``weather_seed``), not
in the rung. Known limit: the rung names the catalogue's files by their local paths, so a remote site's server, which
lacks them, refuses the rung (it is never run under other bytes).

- ``read_catalogue(root)``: ``<root>/CONDITIONS.json``, every file a condition names checked by sha256 (``Catalogue``).
- ``parse_choice(text)``: ``COND[,elevation=..,azimuth=..,strength=..,sky=ID,lamp=on|off,exposure=comparable]``.
- ``values_for(condition, given)`` / ``draw(condition, seed, episode_id, repeat, fixed)``: a run's values (the sky id,
  the sun's elevation, azimuth and strength), each inside its range; ``draw`` takes each value not fixed from
  sha256(seed, episode, repeat, the value's name) and from nothing else, so every arm and harness of a comparison
  sees the same sky; the lamp and exposure choices are never drawn (only given).
- ``make_rung(catalogue, name, given)``: the weather rung of a run (``mapnav.weather/2``): the condition, the
  catalogue's sha256, the layer and sky files with their sha256, the values as drawn, the sun intensity computed from
  them, the robot lamp (its policy, its state and where the state came from) and the exposure (its source, mode and
  settings). Its ``sha256`` is its identity (its content without any file's location). ``write_rung`` /
  ``load_rung``: the rung as a file, read back by rebuilding it from the catalogue (a file that the catalogue would
  not give is refused). ``mapnav.weather/1`` (the draft's rung) is not read: no run was made under it.
- ``compose(stage, rung, own_sky_lights)``: on an open stage, the session layer only: the frame checked (``/World``
  an identity transform, Z up, metres), refused when the stage has a prim at ``/World/Condition``; the condition's
  layer inserted as a session sublayer; the sky variant, the sun's rotations and intensity authored as session
  opinions; the scene's own sky and sun (``own_sky_lights``, declared by its scene source) switched inactive, any other
  dome or distant light of the stage refused; the robot lamp, when on, authored through ``run_lights`` (kind
  ``robot_lamp``). The Isaac backend calls it after the stage opens and before the first render, and sets the exposure.
- ``scene_own_sky_lights(manifest)``: the stage's own sky and sun as its scene source declares them in code
  (``mapnav_eval.scenes.own_sky_lights``), checked in shape before the app starts.

Plain Python: ``pxr`` is imported only by the functions that read or author a stage.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "mapnav.weather/2"                       # the rung; /1 was the draft's (never run)
CATALOGUE_SCHEMA = "bim-usd.light-conditions/1"   # CONDITIONS.json of BIM-USD v0.2.2
CATALOGUE_FILE = "CONDITIONS.json"
DRAW_SALT = "mapnav.weather/1"                    # the draw's salt, kept from T19 so a draw is the same draw
CONDITION_ROOT = "/World/Condition"
WORLD = "/World"
SKY_VARIANT_SET = "sky"
AZIMUTH_ATTR = "xformOp:rotateZ:sun_azimuth"      # on /World/Condition/<name>: degrees, CCW from stage +X, to the sun
ELEVATION_ATTR = "xformOp:rotateX:elevation"      # on .../sun: degrees above the XY plane

# The keys of CONDITIONS.json this reader knows, by level: (needed, read when present, documentation: accepted and not
# used). Any other key is refused, naming it. ``derived_from`` (a sky's source picture and mask) and the documentation
# objects (``units``, ``prim_paths``, ``per_run_overrides``, ``inputs_sha256``, ``env_calib``) are taken whole, not read.
KEYS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = {
    "catalogue": (("schema", "sun_intensity_rule", "robot_lamp", "conditions", "hdri_files"), (),
                  ("spec", "paths_relative_to", "units", "frame", "azimuth_definition", "elevation_definition",
                   "prim_paths", "per_run_overrides", "composition_rule", "relative_path_rule", "inputs_sha256",
                   "model", "env_calib")),
    "sun_intensity_rule": (("normative",), (), ("formula", "table", "strength")),
    "robot_lamp": (("prim_type", "inputs:intensity", "inputs:radius", "inputs:normalize", "mount_offset_m"),
                   ("inputs:color", "inputs:enableColorTemperature", "shaping"),
                   ("mount_frame", "follows", "power_rule", "source")),
    "condition": (("layer", "layer_sha256", "sky", "sun", "robot_lamp", "exposure"), (), ("doc",)),
    "sky": (("default", "allowed"), (), ()),
    "sky.allowed": (("file", "sha256", "dome_intensity", "sun_intensity_at_default_elevation"),
                    ("dome_rotateZ_hdri_sun_to_x_deg", "sun_intensity_by_elevation"),
                    ("licence", "page", "derived_from", "weather_class", "hdri_sun_elevation_deg", "hdri_sun_u",
                     "hdri_sun_share", "hdri_E_sky", "hdri_E_sun", "sun_table_rule", "dome_unclipped")),
    "sun": (("elevation_deg", "azimuth_deg", "strength"),
            ("intensity_default", "intensity_per_sky_at_default_elevation", "colour_temperature_k", "angle_deg"),
            ("colour_temperature_by_elevation",)),
    "range": (("default", "range"), (), ()),
    "exposure": (("mode", "settings", "comparable_across_conditions"), (), ("status", "read_back", "never")),
    "comparable_across_conditions": (("mode", "settings"), (), ("use", "note")),
    "hdri_files": (("files",), (), ("note",)),
    "hdri_files.files": (("sha256",), ("referenced",), ("licence",)),
}

# The sun's intensity by elevation (``sun_intensity``): the Meinel clear-sky direct normal irradiance with the
# Kasten-Young air mass, as BIM-USD v0.2.2's CONDITIONS.json ``sun_intensity_rule.formula`` writes them.
DNI_SCALE, DNI_BASE, DNI_EXPONENT = 1.353, 0.7, 0.678
AIR_MASS_A, AIR_MASS_B, AIR_MASS_C = 0.50572, 6.07995, -1.6364
SUN_RULE = "formula"                              # sun_intensity_rule.normative: the only rule read

# The exposure: the render settings a catalogue may name (the eight the release names), the three a
# run reads back in any mode (the release's README, rule 4), the modes by the histogram's switch, and the mode a
# comparison across conditions uses. The draft's "unclamped" mode is gone (the release names it as one never to use).
HISTOGRAM = "/rtx/post/histogram/"
TONEMAP = "/rtx/post/tonemap/"
EXPOSURE_SETTINGS = (HISTOGRAM + "enabled", HISTOGRAM + "useExposureClamping", HISTOGRAM + "minEV",
                     TONEMAP + "op", TONEMAP + "filmIso", TONEMAP + "cameraShutter", TONEMAP + "fNumber",
                     TONEMAP + "whitepoint")
EXPOSURE_READ_BACK = (HISTOGRAM + "enabled", HISTOGRAM + "useExposureClamping", HISTOGRAM + "minEV")
EXPOSURE_MODES = {"on": True, "off": False}       # mode: its /rtx/post/histogram/enabled
COMPARABLE_MODE = "off"
EXPOSURE_SOURCES = ("condition", "comparable")    # the run's choice exposure=..: the condition's own, or comparable

# The robot lamp: what the lamp block may say (a SphereLight above the base, white, no shaping) and the policies.
LAMP_TYPE = "SphereLight"
LAMP_REQUIRED, LAMP_OPTIONAL = "required", "optional"
LAMP_STATES = ("on", "off")

# The values a run has: the file's and the flag's name of each (``parse_choice``: COND,elevation=..,azimuth=..); the
# choices it makes (never drawn).
VALUES = ("sky", "elevation_deg", "azimuth_deg", "strength")
FLAG_NAMES = {"sky": "sky", "elevation": "elevation_deg", "azimuth": "azimuth_deg", "strength": "strength"}
CHOICES = {"lamp": LAMP_STATES, "exposure": EXPOSURE_SOURCES}


# The conditions catalogues the repository pins (one per release): a comparison run's catalogue must be one of them.
# Read here (``pinned_catalogues``) by the runner and by the simulator server, as the server reads data/bim's other pins.
CONDITIONS_PIN = "data/bim/conditions.json"
CONDITIONS_PIN_SCHEMA = "mapnav.bim_conditions/1"


class WeatherRefused(ValueError):
    """A conditions catalogue, a run's values or a weather rung refused, in one sentence."""


def _refuse(why: str):
    raise WeatherRefused(f"refused: {why}")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# ------------------------------------------------------------------------------------------------- the catalogue
@dataclass(frozen=True)
class Range:
    default: float
    lo: float
    hi: float


@dataclass(frozen=True)
class Sky:
    id: str
    file: str                      # absolute (ROOT / its relative path), checked by sha256
    sha256: str
    dome_intensity: float
    rotate_deg: Optional[float]    # dome_rotateZ_hdri_sun_to_x_deg
    sun_at_default: Optional[float]    # sun_intensity_at_default_elevation: I(e0); None for a condition without a sun
    table: Optional[Tuple[Tuple[float, float], ...]]     # sun_intensity_by_elevation (informative, never used)


@dataclass(frozen=True)
class Sun:
    elevation: Range
    azimuth: Range
    strength: Range
    colour_temperature_k: Optional[float]
    angle_deg: Optional[float]


@dataclass(frozen=True)
class Condition:
    name: str
    layer: str                     # absolute (ROOT / its relative path), checked by sha256
    layer_sha256: str
    sky_default: Optional[str]
    skies: Dict[str, Sky]          # {} for no sky
    sun: Optional[Sun]
    exposure: dict                 # the condition's own: {mode, settings}
    comparable: dict               # comparable_across_conditions: {mode, settings}
    lamp_policy: str               # LAMP_REQUIRED or LAMP_OPTIONAL
    lamp: dict                     # the catalogue's robot lamp: {intensity, radius_m, normalize, above_base_m}


@dataclass(frozen=True)
class Catalogue:
    folder: str                    # ROOT, absolute
    sha256: str                    # of CONDITIONS.json's bytes
    conditions: Dict[str, Condition]
    robot_lamp: dict


def _keys(doc, where: str, level: str) -> dict:
    """``doc`` checked against ``KEYS[level]``: an object, no key outside the level's three lists, every needed key."""
    needed, read, documentation = KEYS[level]
    if not isinstance(doc, dict):
        _refuse(f"{where} is not an object: {str(doc)[:120]}")
    unknown = sorted(set(doc) - set(needed) - set(read) - set(documentation))
    if unknown:
        _refuse(f"{where} has the key(s) {unknown}, which this reader does not know (a key it does not know is "
                "refused, never ignored; mapnav_eval.sim.weather.KEYS)")
    missing = sorted(set(needed) - set(doc))
    if missing:
        _refuse(f"{where} lacks the key(s) {missing}")
    return doc


def _fields(doc, where: str, required: Sequence[str]) -> dict:
    """A rung file's object: exactly ``required``."""
    if not isinstance(doc, dict):
        _refuse(f"{where} is not an object")
    unknown, missing = sorted(set(doc) - set(required)), sorted(set(required) - set(doc))
    if unknown:
        _refuse(f"{where} has the field(s) {unknown}, which this reader does not know")
    if missing:
        _refuse(f"{where} lacks the field(s) {missing}")
    return doc


def _number(value, where: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _refuse(f"{where} is not a finite number: {value!r}")
    if positive and value <= 0:
        _refuse(f"{where} is not positive: {value!r}")
    if nonnegative and value < 0:
        _refuse(f"{where} is negative: {value!r}")
    return float(value)


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not value:
        _refuse(f"{where} is not a non-empty string: {value!r}")
    return value


def _sha(value, where: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        _refuse(f"{where} is not a sha256 (64 lower-case hex digits): {value!r}")
    return value


def root_path(root: Path, rel, where: str) -> Path:
    """``root / rel`` for a POSIX path relative to ROOT (the release's ``paths_relative_to``): refused when absolute,
    with a ``..`` or ``.`` part, an empty part or a backslash. Never resolved against the working directory."""
    rel = _text(rel, where)
    parts = rel.split("/")
    if rel.startswith("/") or "\\" in rel or any(p in ("", ".", "..") for p in parts):
        _refuse(f"{where} {rel!r} is not a POSIX path relative to the catalogue's ROOT (never absolute, never with "
                "'..', '.' or an empty part)")
    return Path(root).joinpath(*PurePosixPath(rel).parts)


def _pinned(root: Path, rel, sha, where: str) -> Tuple[str, str]:
    """(the absolute path, its sha256) of a file the catalogue names relative to ROOT, its bytes checked."""
    path, sha = root_path(root, rel, f"{where}'s file"), _sha(sha, f"{where}'s sha256")
    if not path.is_file():
        _refuse(f"{where}'s file {rel} is not under the catalogue's ROOT {root}")
    if not path.resolve().is_relative_to(Path(root).resolve()):
        _refuse(f"{where}'s file {rel} resolves to {path.resolve()}, outside the catalogue's ROOT {Path(root).resolve()} "
                "(a symbolic link out of ROOT)")
    got = sha256_file(path)
    if got != sha:
        _refuse(f"{where}'s file {rel} has sha256 {got}, the catalogue pins {sha}: its bytes are not the pinned ones")
    return str(path), sha


def _range(doc, where: str, *, nonnegative: bool = False) -> Range:
    doc = _keys(doc, where, "range")
    lohi = doc["range"]
    if not isinstance(lohi, list) or len(lohi) != 2:
        _refuse(f"{where}.range is not a list [low, high]: {lohi!r}")
    lo, hi = (_number(v, f"{where}.range", nonnegative=nonnegative) for v in lohi)
    if lo > hi:
        _refuse(f"{where}: the range is reversed ([{lo:g}, {hi:g}]: its low end above its high end)")
    default = _number(doc["default"], f"{where}.default", nonnegative=nonnegative)
    if not lo <= default <= hi:
        _refuse(f"{where}: its default {default:g} is outside its range [{lo:g}, {hi:g}]")
    return Range(default, lo, hi)


def _table(value, where: str) -> Tuple[Tuple[float, float], ...]:
    if not isinstance(value, list) or not value:
        _refuse(f"{where} is not a list of [elevation_deg, intensity] points")
    points = []
    for p in value:
        if not isinstance(p, list) or len(p) != 2:
            _refuse(f"{where} holds a point that is not [elevation_deg, intensity]: {p!r}")
        points.append((_number(p[0], where), _number(p[1], where, nonnegative=True)))
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        _refuse(f"{where}: its elevations do not rise strictly")
    return tuple(points)


def dni(elevation_deg: float) -> float:
    """The clear-sky direct normal irradiance at a sun elevation (degrees, 0 < e <= 90): ``1.353 x 0.7 ^ (AM ^
    0.678)``, ``AM = 1 / (sin(e) + 0.50572 x (e + 6.07995) ^ -1.6364)`` (the release's ``sun_intensity_rule``)."""
    e = float(elevation_deg)
    if not 0.0 < e <= 90.0:
        _refuse(f"the sun's elevation {e:g} is outside the formula's domain (0, 90] degrees")
    air_mass = 1.0 / (math.sin(math.radians(e)) + AIR_MASS_A * (e + AIR_MASS_B) ** AIR_MASS_C)
    return DNI_SCALE * DNI_BASE ** (air_mass ** DNI_EXPONENT)


def sun_intensity(at_default: float, default_elevation: float, elevation: float, strength: float) -> float:
    """The authored sun intensity: ``I(e) x strength``, ``I(e) = I(e0) x DNI(e) / DNI(e0)`` (``dni``), ``I(e0)`` the
    sky's intensity at the condition's default elevation ``e0``."""
    return at_default * dni(elevation) / dni(default_elevation) * strength


def _setting_value(value, where: str):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    if isinstance(value, list) and value and all(not isinstance(v, bool) and isinstance(v, (int, float))
                                                 and math.isfinite(v) for v in value):
        return list(value)
    _refuse(f"{where} is not true or false, a finite number or a list of numbers: {value!r}")


def _mode(mode, settings, where: str) -> dict:
    """An exposure mode: {mode, settings}, every setting key on ``EXPOSURE_SETTINGS``, its histogram switch its
    mode's."""
    if mode not in EXPOSURE_MODES:
        _refuse(f"{where}.mode {mode!r} is not one of {list(EXPOSURE_MODES)}")
    if not isinstance(settings, dict) or not settings:
        _refuse(f"{where}.settings is not a non-empty object of render settings")
    off = sorted(k for k in settings if k not in EXPOSURE_SETTINGS)
    if off:
        _refuse(f"{where}.settings names {off}, which are not render settings this reader sets "
                f"(mapnav_eval.sim.weather.EXPOSURE_SETTINGS)")
    out = {k: _setting_value(v, f"{where}.settings.{k}") for k, v in sorted(settings.items())}
    switch = out.get(HISTOGRAM + "enabled")
    if switch is not EXPOSURE_MODES[mode]:
        _refuse(f"{where}: mode {mode} has {HISTOGRAM}enabled {switch!r}, and the mode means "
                f"{EXPOSURE_MODES[mode]}")
    if mode == "on" and out.get(HISTOGRAM + "useExposureClamping") is False:
        _refuse(f"{where}: mode on with {HISTOGRAM}useExposureClamping false is the unclamped auto exposure, which "
                "the release names as a mode never to use (exposure.never)")
    return {"mode": mode, "settings": out}


def _exposure(doc, where: str) -> Tuple[dict, dict]:
    doc = _keys(doc, where, "exposure")
    own = _mode(doc["mode"], doc["settings"], where)
    cw = f"{where}.comparable_across_conditions"
    c = _keys(doc["comparable_across_conditions"], cw, "comparable_across_conditions")
    comparable = _mode(c["mode"], c["settings"], cw)
    if comparable["mode"] != COMPARABLE_MODE:
        _refuse(f"{where}.comparable_across_conditions.mode {comparable['mode']!r} is not {COMPARABLE_MODE!r}")
    return own, comparable


def _lamp(doc, where: str) -> dict:
    """The catalogue's robot lamp, refused for what ``run_lights`` does not author: another prim type, a colour other
    than white, a colour temperature, a shaping, an offset off the base's vertical."""
    doc = _keys(doc, where, "robot_lamp")
    if doc["prim_type"] != LAMP_TYPE:
        _refuse(f"{where}.prim_type {doc['prim_type']!r} is not {LAMP_TYPE} (no other lamp is built)")
    if not isinstance(doc["inputs:normalize"], bool):
        _refuse(f"{where}.inputs:normalize is not true or false: {doc['inputs:normalize']!r}")
    if doc.get("inputs:enableColorTemperature", False) is not False:
        _refuse(f"{where}.inputs:enableColorTemperature is {doc['inputs:enableColorTemperature']!r}: a lamp colour "
                "temperature is not built")
    color = doc.get("inputs:color", [1.0, 1.0, 1.0])
    if not isinstance(color, list) or len(color) != 3 or [_number(c, f"{where}.inputs:color") for c in color] \
            != [1.0, 1.0, 1.0]:
        _refuse(f"{where}.inputs:color {color!r} is not white [1, 1, 1]: a coloured lamp is not built")
    if doc.get("shaping") is not None:
        _refuse(f"{where}.shaping is {doc['shaping']!r}: a shaped lamp is not built")
    off = doc["mount_offset_m"]
    if not isinstance(off, list) or len(off) != 3:
        _refuse(f"{where}.mount_offset_m is not [x, y, z]: {off!r}")
    x, y, z = (_number(v, f"{where}.mount_offset_m") for v in off)
    if x != 0.0 or y != 0.0 or z <= 0.0:
        _refuse(f"{where}.mount_offset_m {off!r} is not straight above the base ([0, 0, z], z > 0): only a lamp "
                "above the base is built")
    return {"intensity": _number(doc["inputs:intensity"], f"{where}.inputs:intensity", positive=True),
            "radius_m": _number(doc["inputs:radius"], f"{where}.inputs:radius", positive=True),
            "normalize": doc["inputs:normalize"], "above_base_m": z}


def lamp_policy(value, where: str) -> str:
    """A condition's ``robot_lamp`` policy: ``required``; ``optional`` for ``optional`` itself or a text that begins
    with ``optional (`` (the release: ``"optional (on in rooms with no daylight)"``); anything else refused."""
    if value == LAMP_REQUIRED:
        return LAMP_REQUIRED
    if value == LAMP_OPTIONAL or (isinstance(value, str) and value.startswith(LAMP_OPTIONAL + " (")):
        return LAMP_OPTIONAL
    _refuse(f"{where} {value!r} is not a lamp policy (required, optional, or a text that begins with 'optional (')")


def _condition(root: Path, name: str, doc, lamp: dict) -> Condition:
    where = f"{CATALOGUE_FILE} conditions.{name}"
    doc = _keys(doc, where, "condition")
    layer, layer_sha = _pinned(root, doc["layer"], doc["layer_sha256"], f"{where}.layer")
    sun = None
    if doc["sun"] is not None:
        s = _keys(doc["sun"], f"{where}.sun", "sun")
        sun = Sun(_range(s["elevation_deg"], f"{where}.sun.elevation_deg"),
                  _range(s["azimuth_deg"], f"{where}.sun.azimuth_deg"),
                  _range(s["strength"], f"{where}.sun.strength", nonnegative=True),
                  None if s.get("colour_temperature_k") is None
                  else _number(s["colour_temperature_k"], f"{where}.sun.colour_temperature_k", positive=True),
                  None if s.get("angle_deg") is None else _number(s["angle_deg"], f"{where}.sun.angle_deg",
                                                                  nonnegative=True))
        if not (0.0 < sun.elevation.lo and sun.elevation.hi <= 90.0):
            _refuse(f"{where}.sun.elevation_deg: its range [{sun.elevation.lo:g}, {sun.elevation.hi:g}] is not inside "
                    "the sun formula's domain (0, 90]")
    skies, sky_default = {}, None
    if doc["sky"] is not None:
        sk = _keys(doc["sky"], f"{where}.sky", "sky")
        allowed = sk["allowed"]
        if not isinstance(allowed, dict) or not allowed:
            _refuse(f"{where}.sky.allowed is not a non-empty object of skies by id")
        for sid, entry in allowed.items():
            w = f"{where}.sky.allowed.{sid}"
            e = _keys(entry, w, "sky.allowed")
            path, sha = _pinned(root, e["file"], e["sha256"], w)
            table = None if e.get("sun_intensity_by_elevation") is None else _table(
                e["sun_intensity_by_elevation"], f"{w}.sun_intensity_by_elevation")
            at = e["sun_intensity_at_default_elevation"]
            if sun is None and (at is not None or table is not None):
                _refuse(f"{w} names a sun intensity, and the condition has no sun")
            if sun is not None:
                if at is None:
                    _refuse(f"{w} has no sun_intensity_at_default_elevation, and the condition has a sun")
                at = _number(at, f"{w}.sun_intensity_at_default_elevation", nonnegative=True)
            skies[_text(sid, f"{where}.sky.allowed's id")] = Sky(
                sid, path, sha, _number(e["dome_intensity"], f"{w}.dome_intensity", nonnegative=True),
                None if e.get("dome_rotateZ_hdri_sun_to_x_deg") is None
                else _number(e["dome_rotateZ_hdri_sun_to_x_deg"], f"{w}.dome_rotateZ_hdri_sun_to_x_deg"), at, table)
        sky_default = _text(sk["default"], f"{where}.sky.default")
        if sky_default not in skies:
            _refuse(f"{where}.sky.default {sky_default!r} is not one of its allowed skies ({', '.join(skies)})")
    elif sun is not None:
        _refuse(f"{where} has a sun and no sky, so no sky gives the sun's intensity at its default elevation")
    if sun is not None:                              # the sun block's own copies of I(e0) agree with the skies'
        s = doc["sun"]
        per = s.get("intensity_per_sky_at_default_elevation")
        if per is not None:
            if not isinstance(per, dict) or set(per) != set(skies) or any(
                    _number(per[k], f"{where}.sun.intensity_per_sky_at_default_elevation.{k}") != skies[k].sun_at_default
                    for k in skies):
                _refuse(f"{where}.sun.intensity_per_sky_at_default_elevation {per!r} is not its skies' "
                        "sun_intensity_at_default_elevation")
        if s.get("intensity_default") is not None and _number(s["intensity_default"], f"{where}.sun.intensity_default") \
                != skies[sky_default].sun_at_default:
            _refuse(f"{where}.sun.intensity_default {s['intensity_default']!r} is not its default sky's "
                    f"sun_intensity_at_default_elevation {skies[sky_default].sun_at_default!r}")
    own, comparable = _exposure(doc["exposure"], f"{where}.exposure")
    policy = lamp_policy(doc["robot_lamp"], f"{where}.robot_lamp")
    return Condition(name, layer, layer_sha, sky_default, skies, sun, own, comparable, policy, dict(lamp))


def _hdri_files(doc, conditions: Mapping[str, Condition]) -> None:
    """``hdri_files``: every entry in shape; every sky a condition names listed by its file name with the same sha256
    and as referenced, and every entry listed as referenced named by a condition."""
    where = f"{CATALOGUE_FILE} hdri_files"
    files = _keys(doc, where, "hdri_files")["files"]
    if not isinstance(files, dict):
        _refuse(f"{where}.files is not an object of files by name")
    listed = {}
    for fname, entry in files.items():
        w = f"{where}.files.{fname}"
        e = _keys(entry, w, "hdri_files.files")
        if not isinstance(fname, str) or not fname or "/" in fname or fname in (".", ".."):
            _refuse(f"{where}.files has the name {fname!r}, which is not a file name")
        if "referenced" in e and not isinstance(e["referenced"], bool):
            _refuse(f"{w}.referenced is not true or false: {e['referenced']!r}")
        listed[fname] = (_sha(e["sha256"], f"{w}.sha256"), e.get("referenced"))
    named = {}
    for cond in conditions.values():
        for sky in cond.skies.values():
            named[Path(sky.file).name] = (sky.sha256, f"conditions.{cond.name}.sky.allowed.{sky.id}")
    for fname, (sha, who) in sorted(named.items()):
        if fname not in listed:
            _refuse(f"{CATALOGUE_FILE} {who}'s file {fname} is not listed in hdri_files")
        if listed[fname][0] != sha:
            _refuse(f"{CATALOGUE_FILE} {who}'s sha256 {sha[:12]} is not hdri_files' {listed[fname][0][:12]} for {fname}")
        if listed[fname][1] is not True:
            _refuse(f"{where}.files.{fname} has referenced {listed[fname][1]!r} (missing: None), and {who} names it: "
                    "a named picture's entry must say referenced: true")
    stray = sorted(f for f, (_, ref) in listed.items() if ref is True and f not in named)
    if stray:
        _refuse(f"{where} lists {stray} as referenced, and no condition names them")


def read_catalogue(root) -> Catalogue:
    """``<root>/CONDITIONS.json`` read as the release's format (``KEYS``; schema ``CATALOGUE_SCHEMA``), every file a
    condition names checked by sha256 (relative to ``root``, ROOT). ``WeatherRefused`` in one sentence for anything
    else."""
    root = Path(root).expanduser().resolve()
    path = root / CATALOGUE_FILE
    try:
        data = path.read_bytes()
    except OSError as exc:
        _refuse(f"the conditions catalogue {path} cannot be read ({exc.strerror})")
    try:
        doc = json.loads(data)
    except ValueError:
        _refuse(f"the conditions catalogue {path} is not JSON")
    doc = _keys(doc, CATALOGUE_FILE, "catalogue")
    if doc["schema"] != CATALOGUE_SCHEMA:
        _refuse(f"{CATALOGUE_FILE} schema {doc['schema']!r} is not {CATALOGUE_SCHEMA!r}, the only format this reader "
                "reads")
    rule = _keys(doc["sun_intensity_rule"], f"{CATALOGUE_FILE} sun_intensity_rule", "sun_intensity_rule")
    if rule["normative"] != SUN_RULE:
        _refuse(f"{CATALOGUE_FILE} sun_intensity_rule.normative {rule['normative']!r} is not {SUN_RULE!r}: this "
                "reader computes the sun's intensity by the release's formula only")
    lamp = _lamp(doc["robot_lamp"], f"{CATALOGUE_FILE} robot_lamp")
    if not isinstance(doc["conditions"], dict) or not doc["conditions"]:
        _refuse(f"{CATALOGUE_FILE} conditions is not a non-empty object of conditions by name")
    conditions = {name: _condition(root, _text(name, "a condition's name"), entry, lamp)
                  for name, entry in doc["conditions"].items()}
    _hdri_files(doc["hdri_files"], conditions)
    return Catalogue(str(root), hashlib.sha256(data).hexdigest(), conditions, lamp)


def pinned_catalogues(repo) -> Dict[str, str]:
    """{catalogue sha256: the release's name} of the conditions catalogues ``repo`` pins (``CONDITIONS_PIN``).
    ValueError for a pin file that is not ``CONDITIONS_PIN_SCHEMA`` or a repository that is not known."""
    if repo is None:
        raise ValueError(f"the repository is unknown, so its {CONDITIONS_PIN} cannot be read")
    path = Path(repo) / CONDITIONS_PIN
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or doc.get("schema") != CONDITIONS_PIN_SCHEMA or not isinstance(doc.get("releases"),
                                                                                                  list):
        raise ValueError(f"{path} is not a {CONDITIONS_PIN_SCHEMA} file")
    return {_sha(r["catalogue_sha256"], f"{path}'s catalogue_sha256"): r["name"] for r in doc["releases"]}


def unpinned_words(sha256: str, where: str, pinned: Mapping[str, str]) -> Optional[str]:
    """Why a comparison run may not take a weather rung from the catalogue ``sha256`` (at ``where``): its whole
    sha256 is not one ``pinned`` holds; None when it is."""
    if sha256 in pinned:
        return None
    return (f"the conditions catalogue at {where} has sha256 {sha256}, which {CONDITIONS_PIN} does not pin (it pins "
            f"{', '.join(f'{v} {k[:12]}' for k, v in pinned.items()) or 'none'}): a comparison run takes its weather "
            "only from a pinned release")


def condition(catalogue: Catalogue, name: str) -> Condition:
    if name not in catalogue.conditions:
        _refuse(f"the conditions catalogue ({catalogue.sha256[:8]}) has no condition {name!r} (its conditions: "
                f"{', '.join(catalogue.conditions)})")
    return catalogue.conditions[name]


# ------------------------------------------------------------------------------------------------- a run's values
def parse_choice(text: str) -> Tuple[str, dict]:
    """``COND[,elevation=..,azimuth=..,strength=..,sky=ID,lamp=on|off,exposure=condition|comparable]`` (the run's and
    the probe's ``--weather``): (the name, {value or choice: given}); a key it does not know, a value that is not a
    number, a choice outside its words, or a key twice is refused."""
    name, *parts = str(text).split(",")
    if not name:
        _refuse(f"--weather {text!r} names no condition")
    given: dict = {}
    keys = [*FLAG_NAMES, *CHOICES]
    for part in parts:
        key, eq, value = part.partition("=")
        if not eq or key not in keys:
            _refuse(f"--weather {text!r}: {part!r} is not one of {', '.join(f'{k}=..' for k in keys)}")
        field = FLAG_NAMES.get(key, key)
        if field in given:
            _refuse(f"--weather {text!r} gives {key} twice")
        if field in CHOICES:
            if value not in CHOICES[field]:
                _refuse(f"--weather {text!r}: {key}={value} is not one of {', '.join(CHOICES[field])}")
            given[field] = value
        elif field == "sky":
            given[field] = value
        else:
            try:
                given[field] = float(value)
            except ValueError:
                _refuse(f"--weather {text!r}: {key}={value} is not a number")
    return name, given


def choice_text(name: str, given: Mapping) -> str:
    """The ``--weather`` text of a condition, its values and its choices (``parse_choice`` reads it back to the same
    floats and words)."""
    back = {v: k for k, v in FLAG_NAMES.items()}
    return ",".join([name] + [f"{back[k]}={given[k] if k == 'sky' else repr(float(given[k]))}"
                              for k in VALUES if k in given] + [f"{k}={given[k]}" for k in CHOICES if k in given])


def split_given(given: Optional[Mapping]) -> Tuple[dict, dict]:
    """(the values, the choices) of what a run gives (any key not a choice stays with the values, which refuse it)."""
    given = dict(given or {})
    return {k: v for k, v in given.items() if k not in CHOICES}, {k: v for k, v in given.items() if k in CHOICES}


def values_for(cond: Condition, given: Optional[Mapping] = None) -> dict:
    """A run's values of ``cond``: each given one checked (inside its range, an allowed sky; a value of a part the
    condition lacks, or of no part, refused), each other its default; only the parts the condition has."""
    given = dict(given or {})
    unknown = sorted(set(given) - set(VALUES))
    if unknown:
        _refuse(f"condition {cond.name}: {unknown} are not values a run has (its values: {list(VALUES)})")
    out: dict = {}
    if cond.skies:
        sky = given.pop("sky", cond.sky_default)
        if sky not in cond.skies:
            _refuse(f"condition {cond.name}: the sky {sky!r} is not one of its allowed skies ({', '.join(cond.skies)})")
        out["sky"] = sky
    elif "sky" in given:
        _refuse(f"condition {cond.name} has no sky, and the run gives one ({given['sky']!r})")
    for field in ("elevation_deg", "azimuth_deg", "strength"):
        if cond.sun is None:
            if field in given:
                _refuse(f"condition {cond.name} has no sun, and the run gives its {field} ({given[field]!r})")
            continue
        rng = {"elevation_deg": cond.sun.elevation, "azimuth_deg": cond.sun.azimuth,
               "strength": cond.sun.strength}[field]
        value = _number(given[field], f"condition {cond.name}'s {field}") if field in given else rng.default
        if not rng.lo <= value <= rng.hi:
            _refuse(f"condition {cond.name}: its {field} {value!r} is outside its range [{rng.lo:g}, {rng.hi:g}]")
        if field == "azimuth_deg":
            value = value % 360.0                 # 360 renders as 0: one direction, one value (and one rung)
        out[field] = value
    return out


def lamp_for(cond: Condition, choice: Optional[str] = None) -> dict:
    """The robot lamp of a run of ``cond``: {policy, state, from, lamp (the catalogue's lamp when on, else None)}.
    ``required``: on, from the policy (``lamp=off`` refused, naming the condition; ``lamp=on`` changes nothing);
    ``optional``: the run's choice (from "run"), off when not given (from "default"), never drawn."""
    if choice is not None and choice not in LAMP_STATES:
        _refuse(f"condition {cond.name}: lamp={choice} is not one of {', '.join(LAMP_STATES)}")
    if cond.lamp_policy == LAMP_REQUIRED:
        if choice == "off":
            _refuse(f"condition {cond.name} requires the robot lamp (its robot_lamp policy is required), and the run "
                    "asks lamp=off")
        state, source = "on", "policy"
    else:
        state, source = (choice, "run") if choice is not None else ("off", "default")
    return {"policy": cond.lamp_policy, "state": state, "from": source,
            "lamp": dict(cond.lamp) if state == "on" else None}


def exposure_for(cond: Condition, choice: Optional[str] = None) -> dict:
    """The exposure of a run of ``cond``: {source, mode, settings}: the condition's own (``condition``, the default)
    or its ``comparable_across_conditions`` mode (``exposure=comparable``)."""
    source = choice or "condition"
    if source not in EXPOSURE_SOURCES:
        _refuse(f"condition {cond.name}: exposure={source} is not one of {', '.join(EXPOSURE_SOURCES)}")
    mode = cond.exposure if source == "condition" else cond.comparable
    return {"source": source, "mode": mode["mode"], "settings": dict(mode["settings"])}


def check_given(cond: Condition, given: Optional[Mapping] = None) -> None:
    """What a run or a file gives a condition (values and choices), checked as ``make_rung`` checks it."""
    values, choices = split_given(given)
    values_for(cond, values)
    lamp_for(cond, choices.get("lamp"))
    exposure_for(cond, choices.get("exposure"))


def _unit(seed, episode_id: str, repeat: int, field: str) -> float:
    digest = hashlib.sha256(f"{DRAW_SALT}:{seed}:{episode_id}:{repeat}:{field}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def draw(cond: Condition, seed, episode_id: str, repeat: int, fixed: Optional[Mapping] = None) -> dict:
    """A run's values: each value of ``fixed`` as given, each other drawn from sha256(``seed``, ``episode_id``,
    ``repeat``, the value's name) and nothing else (the sky uniformly among the allowed ids in sorted order; a number
    uniformly in its range), then checked as ``values_for`` checks a given value; the choices of ``fixed`` (lamp,
    exposure) carried as given, never drawn."""
    fixed, choices = split_given(fixed)
    check_given(cond, choices)
    drawn: dict = {}
    if cond.skies and "sky" not in fixed:
        ids = sorted(cond.skies)
        drawn["sky"] = ids[min(int(_unit(seed, episode_id, repeat, "sky") * len(ids)), len(ids) - 1)]
    if cond.sun is not None:
        for field, rng in (("elevation_deg", cond.sun.elevation), ("azimuth_deg", cond.sun.azimuth),
                           ("strength", cond.sun.strength)):
            if field not in fixed:
                drawn[field] = rng.lo + _unit(seed, episode_id, repeat, field) * (rng.hi - rng.lo)
    return {**values_for(cond, {**drawn, **fixed}), **choices}


# ------------------------------------------------------------------------------------------------- the rung
RUNG_FIELDS = ("schema", "condition", "catalogue", "layer", "sky", "sun", "values", "robot_lamp", "exposure")


def row_part_of(record: Mapping) -> str:
    """The row label part of a run under a weather rung (its ``record``): "weather <condition>@<catalogue sha8>", and
    " lamp on" when the run chose the lamp on where it is optional, " exposure comparable" under the comparable
    exposure: a row is one condition of one catalogue with one lamp and one exposure (other drawn values: one row)."""
    part = f"weather {record['condition']}@{record['catalogue_sha256'][:8]}"
    lamp, exposure = record.get("robot_lamp") or {}, record.get("exposure") or {}
    if lamp.get("policy") == LAMP_OPTIONAL and lamp.get("state") == "on":
        part += " lamp on"
    if exposure.get("source") == "comparable":
        part += " exposure comparable"
    return part


@dataclass(frozen=True)
class WeatherRung:
    document: dict

    @property
    def condition(self) -> str:
        return self.document["condition"]

    @property
    def catalogue_sha256(self) -> str:
        return self.document["catalogue"]["sha256"]

    @property
    def values(self) -> dict:
        return dict(self.document["values"])

    @property
    def sha256(self) -> str:
        """The rung's identity: its document without any file's location (the files are named by their sha256)."""
        return hashlib.sha256(_canonical(identity_document(self.document)).encode()).hexdigest()

    @property
    def row_part(self) -> str:
        """The row label part of a run under it (``row_part_of``)."""
        return row_part_of(self.record())

    def lamp_entry(self) -> Optional[dict]:
        """The robot lamp as a ``run_lights`` entry of kind ``robot_lamp`` when it is on, else None."""
        lamp = self.document["robot_lamp"]["lamp"]
        if lamp is None:
            return None
        return {"kind": "robot_lamp", **{k: lamp[k] for k in ("intensity", "radius_m", "above_base_m", "normalize")}}

    def given(self) -> dict:
        """What a run gave to make this rung: its values and the choices it made (``make_rung`` remakes it)."""
        d = self.document
        out = dict(d["values"])
        if d["robot_lamp"]["from"] == "run":
            out["lamp"] = d["robot_lamp"]["state"]
        if d["exposure"]["source"] != "condition":
            out["exposure"] = d["exposure"]["source"]
        return out

    def record(self) -> dict:
        """What a run's record carries of it: the condition, the catalogue's sha256, the values as drawn, the sun's
        intensity, the lamp (policy, state, from, the lamp), the exposure asked (source, mode, settings) and the
        identity."""
        d = self.document
        return {"condition": d["condition"], "catalogue_sha256": d["catalogue"]["sha256"], "values": dict(d["values"]),
                "sun_intensity": None if d["sun"] is None else d["sun"]["intensity"],
                "robot_lamp": json.loads(json.dumps(d["robot_lamp"])),
                "exposure": json.loads(json.dumps(d["exposure"])), "sha256": self.sha256}


def identity_document(doc: Mapping) -> dict:
    """What renders, and nothing else: the rung without any file's location and without where the lamp's state came
    from (an explicit ``lamp=off`` under an optional lamp is the rung of no choice; the record keeps ``from``)."""
    out = json.loads(json.dumps(doc))
    out["catalogue"].pop("folder", None)
    out["robot_lamp"].pop("from", None)
    out["layer"].pop("file", None)
    if out.get("sky") is not None:
        out["sky"].pop("file", None)
    return out


def make_rung(catalogue: Catalogue, name: str, given: Optional[Mapping] = None) -> WeatherRung:
    """The weather rung of condition ``name`` of ``catalogue`` with what the run gives (``given``: values, checked,
    defaults for the rest; the choices ``lamp`` and ``exposure``)."""
    cond = condition(catalogue, name)
    values, choices = split_given(given)
    values = values_for(cond, values)
    lamp = lamp_for(cond, choices.get("lamp"))
    exposure = exposure_for(cond, choices.get("exposure"))
    sky = None
    if cond.skies:
        s = cond.skies[values["sky"]]
        sky = {"id": s.id, "file": s.file, "sha256": s.sha256, "dome_intensity": s.dome_intensity,
               "dome_rotateZ_hdri_sun_to_x_deg": s.rotate_deg}
    sun = None
    if cond.sun is not None:
        s = cond.skies[values["sky"]]
        sun = {"elevation_deg": values["elevation_deg"], "azimuth_deg": values["azimuth_deg"],
               "strength": values["strength"],
               "intensity": sun_intensity(s.sun_at_default, cond.sun.elevation.default, values["elevation_deg"],
                                          values["strength"]),
               "angle_deg": cond.sun.angle_deg, "colour_temperature_k": cond.sun.colour_temperature_k}
    return WeatherRung({"schema": SCHEMA, "condition": name,
                        "catalogue": {"folder": catalogue.folder, "sha256": catalogue.sha256},
                        "layer": {"file": cond.layer, "sha256": cond.layer_sha256}, "sky": sky, "sun": sun,
                        "values": values, "robot_lamp": lamp, "exposure": exposure})


def write_rung(rung: WeatherRung, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(rung.document, indent=2, sort_keys=True) + "\n")
    return path


def load_rung(path) -> WeatherRung:
    """A weather rung file, read back by rebuilding it from its catalogue (every file's sha256 checked again): a file
    whose content the catalogue, its values and its choices would not give is refused."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        _refuse(f"the weather rung {path} cannot be read as JSON ({type(exc).__name__})")
    doc = _fields(doc, f"the weather rung {path}", RUNG_FIELDS)
    if doc["schema"] != SCHEMA:
        _refuse(f"the weather rung {path} is not {SCHEMA}")
    cat = _fields(doc["catalogue"], f"the weather rung {path}'s catalogue", ("folder", "sha256"))
    catalogue = read_catalogue(cat["folder"])
    if catalogue.sha256 != cat["sha256"]:
        _refuse(f"the weather rung {path} names the catalogue {cat['sha256'][:12]}, and {cat['folder']} holds "
                f"{catalogue.sha256[:12]}")
    lamp = _fields(doc["robot_lamp"], f"the weather rung {path}'s robot_lamp", ("policy", "state", "from", "lamp"))
    exposure = _fields(doc["exposure"], f"the weather rung {path}'s exposure", ("source", "mode", "settings"))
    given = {**(doc["values"] if isinstance(doc["values"], dict) else {}),
             **({"lamp": lamp["state"]} if lamp["from"] == "run" else {}),
             **({"exposure": exposure["source"]} if exposure["source"] != "condition" else {})}
    rung = make_rung(catalogue, _text(doc["condition"], "the rung's condition"), given)
    if _canonical(rung.document) != _canonical(doc):
        _refuse(f"the weather rung {path} is not what its catalogue gives for condition {doc['condition']} and its "
                "values and choices")
    return rung


# ------------------------------------------------------------------------------------------------- the stage
def scene_own_sky_lights(manifest: Mapping) -> Tuple[str, ...]:
    """The prims of a stage's own sky and sun, declared in code by its scene source (``mapnav_eval.scenes.
    own_sky_lights``, by the prepared manifest's scene; none for a manifest that names no scene), checked in shape:
    distinct absolute prim paths. Whether each is a light is checked on the stage (``compose``). Asked only under a
    weather rung: no manifest holds them, so no prepared manifest changed for weather."""
    from ..scenes import own_sky_lights
    got = own_sky_lights(manifest)
    if len(set(got)) != len(got) or not all(isinstance(p, str) and p.startswith("/") and len(p) > 1 for p in got):
        _refuse(f"the scene source declares its own sky and sun as {list(got)[:5]}, not distinct absolute prim paths")
    return tuple(got)


def frame_problem(stage) -> Optional[str]:
    """Why ``stage`` is not the frame a condition assumes (``/World`` with an identity transform, Z up, metres), or
    None."""
    from pxr import Gf, UsdGeom
    up, mpu = UsdGeom.GetStageUpAxis(stage), UsdGeom.GetStageMetersPerUnit(stage)
    if up != UsdGeom.Tokens.z:
        return f"the stage's up axis is {up}, and a condition assumes Z up"
    if not math.isclose(mpu, 1.0, rel_tol=1e-9):
        return f"the stage has {mpu:g} metres per unit, and a condition assumes metres"
    world = stage.GetPrimAtPath(WORLD)
    if not world.IsValid():
        return f"the stage has no {WORLD}, under which a condition is placed"
    m = UsdGeom.XformCache().GetLocalToWorldTransform(world)
    if not Gf.IsClose(m, Gf.Matrix4d(1.0), 1e-9):
        return f"the stage's {WORLD} transform is not the identity, which a condition assumes"
    return None


def condition_path(name: str) -> str:
    return f"{CONDITION_ROOT}/{name}"


def _light_type(prim) -> Optional[str]:
    from pxr import UsdLux
    return prim.GetTypeName() if prim.HasAPI(UsdLux.LightAPI) else None


def compose(stage, rung: WeatherRung, own_sky_lights: Sequence[str] = ()) -> dict:
    """Compose ``rung`` on an open ``stage`` in its session layer only (module docstring); returns the record
    {layer, prims, own_sky_lights_inactive, follow (the lamp's translate op and height, for ``run_lights.place_lamp``),
    lamp_prim}. ``WeatherRefused`` in one sentence for a stage it refuses: the frame, the stage, its own lights and the
    layer's root prims before anything is written; what the composed layer then holds (its prims, the sky variant, the
    dome's intensity and picture) after it is inserted, the session layer then left as it is for the caller to discard
    (the server and the probe stop)."""
    from pxr import Sdf, Usd, UsdLux
    from . import run_lights
    doc = rung.document
    why = frame_problem(stage)
    if why:
        _refuse(f"weather {rung.condition}: {why}")
    if stage.GetPrimAtPath(CONDITION_ROOT).IsValid():
        _refuse(f"weather {rung.condition}: the stage already has a prim at {CONDITION_ROOT}, where a condition is "
                "composed; a condition never edits a stage's own prim")
    own = []
    for path in own_sky_lights:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid() or _light_type(prim) is None:
            _refuse(f"weather {rung.condition}: the scene's own sky or sun {path} (as its scene source declares "
                    "it) is not a light of the stage")
        own.append(path)
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)
    stray = [str(p.GetPath()) for p in stage.Traverse(pred)
             if _light_type(p) in ("DomeLight", "DistantLight", "DomeLight_1") and str(p.GetPath()) not in own]
    if stray:
        _refuse(f"weather {rung.condition}: the stage has its own sky or sun light(s) {stray[:5]} that its scene "
                "source does not declare as its own sky and sun, so they would shine beside the condition's")
    if rung.lamp_entry() is not None and stage.GetPrimAtPath(run_lights.ROOT).IsValid():
        _refuse(f"weather {rung.condition}: the stage already has a prim at {run_lights.ROOT}, where the robot lamp "
                "is authored; a run light never edits a stage's own prim")
    session = stage.GetSessionLayer()
    layer = doc["layer"]["file"]
    opened = Sdf.Layer.FindOrOpen(layer)
    if opened is None:
        _refuse(f"weather {rung.condition}: the condition's layer {layer} does not open")
    why = layer_shape_problem(opened, rung.condition)
    if why:
        _refuse(f"weather {rung.condition}: the condition's layer {Path(layer).name} {why}")
    # From here the stage's session layer is written; a refusal leaves it so, and the caller discards the stage
    # (the server does not go on).
    session.subLayerPaths.insert(0, layer)
    base = condition_path(rung.condition)
    cond = stage.GetPrimAtPath(base)
    sky, sun = stage.GetPrimAtPath(base + "/sky"), stage.GetPrimAtPath(base + "/sun")

    def bad(why_):
        _refuse(f"weather {rung.condition}: the condition's layer {Path(layer).name} {why_}")
    if not cond.IsValid():
        bad(f"defines no {base}")
    if (doc["sky"] is not None) != sky.IsValid() or (doc["sun"] is not None) != sun.IsValid():
        bad("does not hold the sky and sun the catalogue gives the condition")
    if sky.IsValid() and _light_type(sky) != "DomeLight":
        bad(f"has a {base}/sky that is not a DomeLight")
    if sun.IsValid() and (_light_type(sun) != "DistantLight" or not sun.GetAttribute(ELEVATION_ATTR).IsValid()
                          or not cond.GetAttribute(AZIMUTH_ATTR).IsValid()):
        bad(f"has no {base} {AZIMUTH_ATTR} and {base}/sun DistantLight with {ELEVATION_ATTR}")
    if doc["sky"] is not None:
        sets = cond.GetVariantSets()
        names = sets.GetVariantSet(SKY_VARIANT_SET).GetVariantNames() if sets.HasVariantSet(SKY_VARIANT_SET) else []
        if doc["sky"]["id"] not in names:
            bad(f"has no sky variant {doc['sky']['id']!r} (its variants: {list(names)})")
    with Usd.EditContext(stage, Usd.EditTarget(session)):
        if doc["sky"] is not None:
            cond.GetVariantSets().GetVariantSet(SKY_VARIANT_SET).SetVariantSelection(doc["sky"]["id"])
        if doc["sun"] is not None:
            cond.GetAttribute(AZIMUTH_ATTR).Set(float(doc["sun"]["azimuth_deg"]))
            sun.GetAttribute(ELEVATION_ATTR).Set(float(doc["sun"]["elevation_deg"]))
            UsdLux.DistantLight(sun).GetIntensityAttr().Set(float(doc["sun"]["intensity"]))
        for path in own:
            stage.GetPrimAtPath(path).SetActive(False)
    if doc["sky"] is not None:                      # what the variant gives the dome must be the catalogue's sky
        dome = UsdLux.DomeLight(stage.GetPrimAtPath(base + "/sky"))
        got = dome.GetIntensityAttr().Get()
        tex = dome.GetTextureFileAttr().Get()
        resolved = getattr(tex, "resolvedPath", "") or ""
        if got is None or not math.isclose(float(got), doc["sky"]["dome_intensity"], rel_tol=1e-6, abs_tol=1e-9):
            bad(f"gives the sky {doc['sky']['id']} the dome intensity {got}, the catalogue "
                f"{doc['sky']['dome_intensity']:g}")
        if not resolved or os.path.realpath(resolved) != os.path.realpath(doc["sky"]["file"]):
            bad(f"textures the sky {doc['sky']['id']} with {resolved or tex}, not the catalogue's pinned sky file "
                f"{Path(doc['sky']['file']).name}")
    if doc["sun"] is not None:                      # the sun must point where the record says
        why = sun_direction_problem(stage, base + "/sun", doc["sun"]["elevation_deg"], doc["sun"]["azimuth_deg"])
        if why:
            bad(why)
    lamp_follow, lamp_prim = [], None
    entry = rung.lamp_entry()
    if entry is not None:
        authored = run_lights.author(stage, [entry])
        lamp_follow, lamp_prim = authored["follow"], authored["prims"]["robot_lamp"]
    prims = {"condition": base, **({"sky": base + "/sky"} if doc["sky"] else {}),
             **({"sun": base + "/sun"} if doc["sun"] else {})}
    return {"layer": layer, "layer_in": "session", "prims": prims, "own_sky_lights_inactive": list(own),
            "lamp_prim": lamp_prim, "follow": lamp_follow}


def layer_shape_problem(layer, name: str) -> Optional[str]:
    """Why a condition layer is not the release's shape (``over "World"`` with no property, holding only the Scope
    ``Condition``, which holds only the Xform ``<name>``, whose children, in it and in each of its variants, are at
    most ``sky`` and ``sun``), or None."""
    roots = [p.name for p in layer.rootPrims]
    world = layer.GetPrimAtPath(WORLD)
    if roots != ["World"] or world is None:
        return f"defines root prims {roots}, not World alone"
    if world.properties:
        return f"authors properties on over World: {[p.name for p in world.properties][:5]}"
    if set(world.nameChildren.keys()) != {"Condition"}:
        return f"defines more than {CONDITION_ROOT} under /World: {sorted(world.nameChildren.keys())[:5]}"
    scope = layer.GetPrimAtPath(CONDITION_ROOT)
    if scope.properties or list(scope.nameChildren.keys()) != [name]:
        return (f"defines under {CONDITION_ROOT} {sorted(scope.nameChildren.keys())[:5]} (or properties on it), not "
                f"the condition's Xform {name} alone")
    cond = layer.GetPrimAtPath(condition_path(name))
    owners = [cond] + [v.primSpec for vs in cond.variantSets.values() for v in vs.variants.values()]
    extra = sorted({c for owner in owners for c in owner.nameChildren.keys()} - {"sky", "sun"})
    if extra:
        return f"defines under {condition_path(name)} {extra[:5]}, beyond its sky dome and sun"
    return None


SUN_TOLERANCE_DEG = 0.1


def sun_direction_problem(stage, sun_path: str, elevation_deg: float, azimuth_deg: float) -> Optional[str]:
    """Why the composed sun at ``sun_path`` does not point to the drawn elevation (above the XY plane) and azimuth
    (counter-clockwise from +X) within ``SUN_TOLERANCE_DEG``, or None: the direction TO the sun is its world
    transform's local +Z (a distant light shines along its local -Z). No rotation is added here: the layer's op stack
    must give the stated angles (the corpus's maintainer's stack, ``mapnav_eval.testing.write_condition_layer``)."""
    from pxr import Gf, Usd, UsdGeom
    m = UsdGeom.Xformable(stage.GetPrimAtPath(sun_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    d = m.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
    if d.GetLength() == 0:
        return f"gives the sun {sun_path} no direction"
    d = d.GetNormalized()
    e, a = math.radians(elevation_deg), math.radians(azimuth_deg)
    want = Gf.Vec3d(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))
    off = math.degrees(math.acos(max(-1.0, min(1.0, Gf.Dot(d, want)))))
    if off <= SUN_TOLERANCE_DEG:
        return None
    got_e = math.degrees(math.asin(max(-1.0, min(1.0, d[2]))))
    got_a = math.degrees(math.atan2(d[1], d[0])) % 360.0
    return (f"points the sun to elevation {got_e:.3f} and azimuth {got_a:.3f} degrees, and the rung records elevation "
            f"{elevation_deg:.3f} and azimuth {azimuth_deg:.3f} ({off:.3f} degrees apart, more than "
            f"{SUN_TOLERANCE_DEG:g})")


def exposure_settings(rung: Optional[WeatherRung]) -> Dict[str, object]:
    """The renderer settings of a rung's exposure, every one of its mode's (none: empty)."""
    return {} if rung is None else json.loads(json.dumps(rung.document["exposure"]["settings"]))


def exposure_read_keys(rung: Optional[WeatherRung]) -> List[str]:
    """The settings read back under a rung: its mode's settings and ``EXPOSURE_READ_BACK`` (in any mode)."""
    if rung is None:
        return []
    return list(dict.fromkeys([*rung.document["exposure"]["settings"], *EXPOSURE_READ_BACK]))


def exposure_record(rung: WeatherRung, read) -> dict:
    """The exposure as set and read back now (``read(key)``: carb's value, None when unknown): {mode, source, read:
    {key: {asked, read}}, not_as_set: [the keys set that read back otherwise]}."""
    settings = exposure_settings(rung)
    got = {k: {"asked": settings.get(k), "read": read(k)} for k in exposure_read_keys(rung)}
    wrong = [k for k, v in settings.items() if not _same(v, got[k]["read"])]
    return {"mode": rung.document["exposure"]["mode"], "source": rung.document["exposure"]["source"], "read": got,
            "not_as_set": wrong}


def _same(asked, read) -> bool:
    if isinstance(asked, bool) or isinstance(read, bool):
        return asked is read
    if isinstance(asked, (int, float)) and isinstance(read, (int, float)):
        return math.isclose(float(asked), float(read), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(asked, (list, tuple)) and isinstance(read, (list, tuple)):
        return len(asked) == len(read) and all(_same(a, b) for a, b in zip(asked, read))
    return asked == read
