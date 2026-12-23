"""Run lights: lights a scene manifest may name (``run_lights``) and the Isaac backend adds to the stage for the run.

No scene source declares any today. The scenes' maintainers own their light (the owner, 17 Nov 2026: a dark BIM stage
is its corpus's to fix, and the framework does not paper over it); a RUN chooses its light condition (sky, sun,
weather: ``sim.weather``, the weather axis of an experiment file, round 3 T19), whose robot lamp is authored by this
module's ``robot_lamp`` kind. This is the mechanism: a list of typed entries, each kind one row of ``KINDS`` (its fields, each a finite positive number, and how it
is authored; a field of ``Kind.switches`` is true or false instead), so a further kind (a sun as a distant light, a
sky dome with a texture) is one more row. Today's rows:

    {"kind": "dome", "intensity": 400.0}                                                  an untextured UsdLux.DomeLight
    {"kind": "robot_lamp", "intensity": 250000.0, "radius_m": 0.1, "above_base_m": 1.3, "normalize": false}
                                                                                          a UsdLux.SphereLight

(the BIM-USD corpus's own walk tool lights its stages with these values at run time). A row whose entry names
``above_base_m`` follows the robot: the backend moves it to the base position plus that much, straight up, before every
render. ``scene_run_lights`` checks a manifest's entries before the app starts; ``author`` adds them to the stage's
SESSION layer once it is open (never saved into a stage file) under ``ROOT``; ``place_lamp`` moves a following light.
When there are some, their identity (``run_lights_sha256``) is pinned with the run: the backend's ``describe`` and
``loaded_identity``, and the run's rules (``BackendSim._run_rules``), so runs under different run lights never pair. A
manifest without the key has none, and nothing of the backend's calls or records changes for it. No exposure setting
is touched here.

Plain Python: ``pxr`` is imported only by the functions that author or read a stage.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence

# Where the lights go: a root prim of ours. It cannot collide with a stage's prim: ``author`` refuses a stage that
# already composes any prim at ROOT (a collision is a refusal, never an edit of the stage's own prim), and the name
# carries the framework's prefix. It is not under the backend's robot root (``/World/Go2Root``), whose transform parks
# the robot 500 m up.
ROOT = "/World/MapnavRunLights"
FOLLOW_FIELD = "above_base_m"          # an entry with this field follows the robot's base (``place_lamp``)


def _dome(stage, path: str, entry: Mapping):
    from pxr import UsdLux
    light = UsdLux.DomeLight.Define(stage, path)
    light.CreateIntensityAttr(float(entry["intensity"]))
    return light


def _sphere(stage, path: str, entry: Mapping):
    from pxr import UsdLux
    light = UsdLux.SphereLight.Define(stage, path)
    light.CreateIntensityAttr(float(entry["intensity"]))
    light.CreateRadiusAttr(float(entry["radius_m"]))
    light.CreateNormalizeAttr(bool(entry["normalize"]))
    return light


@dataclass(frozen=True)
class Kind:
    """One kind of run light: its fields (each a finite positive number, in canonical order), its authoring
    function (stage, prim path, checked entry) -> the UsdLux light it defined, and its switches (fields that are true
    or false, after the numbers)."""
    fields: tuple
    define: Callable
    switches: tuple = ()


# The one table of kinds: a kind is checked, canonicalized, placed and authored by its row only.
KINDS: Dict[str, Kind] = {
    "dome": Kind(("intensity",), _dome),
    # normalize: UsdLux's inputs:normalize (false: the intensity is not divided by the light's area), the BIM-USD
    # corpus's draft robot-lamp spec of 17 Nov 2026 (T19); authored, never left to the renderer's default.
    "robot_lamp": Kind(("intensity", "radius_m", FOLLOW_FIELD), _sphere, ("normalize",)),
}


def prim_path(kind: str) -> str:
    """Where a kind's light is authored (one light per kind)."""
    return f"{ROOT}/{kind}"


class RunLightsRefused(ValueError):
    """A manifest's ``run_lights`` is not a list of typed entries of ``KINDS`` (``scene_run_lights``)."""


def _refuse(why: str):
    raise RunLightsRefused(f"refused: the scene manifest's run_lights {why}")


def _positive(kind: str, field: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        _refuse(f"entry {kind!r} has a {field} that is not a finite positive number: {value!r}")
    return float(value)


def scene_run_lights(manifest: Mapping) -> List[dict]:
    """A scene manifest's ``run_lights`` (no key: none, ``[]``), checked and in canonical form (the kinds in
    ``KINDS`` order, every number a float, each switch true or false). Refused in one sentence (``RunLightsRefused``)
    before the app starts: not
    a non-empty list, an entry that is not a map, an unknown kind, a missing or extra field, a number that is not finite
    and positive, a switch that is not a boolean, the same kind twice."""
    if "run_lights" not in manifest:
        return []
    got = manifest["run_lights"]
    if not isinstance(got, list) or not got:
        _refuse(f"is not a non-empty list of typed entries (leave the key out for none): {str(got)[:200]}")
    out: Dict[str, dict] = {}
    for entry in got:
        if not isinstance(entry, dict):
            _refuse(f"holds an entry that is not a map: {str(entry)[:200]}")
        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in KINDS:
            _refuse(f"holds an entry of unknown kind {kind!r} (known: {', '.join(KINDS)})")
        if kind in out:
            _refuse(f"names the kind {kind!r} twice")
        want, switches = KINDS[kind].fields, KINDS[kind].switches
        fields = set(entry) - {"kind"}
        if fields != set(want) | set(switches):
            missing, extra = sorted((set(want) | set(switches)) - fields), sorted(fields - set(want) - set(switches))
            _refuse(f"entry {kind!r} must have exactly the fields {[*want, *switches]}"
                    + (f"; missing {missing}" if missing else "") + (f"; extra {extra}" if extra else ""))
        for f in switches:
            if not isinstance(entry[f], bool):
                _refuse(f"entry {kind!r} has a {f} that is not true or false: {entry[f]!r}")
        out[kind] = {"kind": kind, **{f: _positive(kind, f, entry[f]) for f in want},
                     **{f: entry[f] for f in switches}}
    return [out[k] for k in KINDS if k in out]


def run_lights_sha256(lights: Sequence[Mapping]) -> Optional[str]:
    """The sha256 of checked run lights (``scene_run_lights``) as one canonical JSON text; None without any."""
    if not lights:
        return None
    return hashlib.sha256(json.dumps(list(lights), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def author(stage, lights: Sequence[Mapping]) -> dict:
    """Add checked run lights to ``stage``'s session layer under ``ROOT`` (each by its kind's row); nothing for none.
    Returns {"prims": {kind: path}, "follow": [(translate op, above_base_m)] of the lights that follow the base}.
    Refused (``RunLightsRefused``, one sentence) when the composed stage already holds a prim at ``ROOT``."""
    if not lights:
        return {"prims": {}, "follow": []}
    from pxr import Usd, UsdGeom
    if stage.GetPrimAtPath(ROOT).IsValid():
        raise RunLightsRefused(f"refused: the stage already holds a prim at {ROOT}, the run lights' root, and the run "
                               "lights never edit a stage's own prim")
    prims, follow = {}, []
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetSessionLayer())):
        UsdGeom.Xform.Define(stage, ROOT)
        for entry in lights:
            path = prim_path(entry["kind"])
            light = KINDS[entry["kind"]].define(stage, path, entry)
            if FOLLOW_FIELD in entry:
                follow.append((UsdGeom.Xformable(light.GetPrim()).AddTranslateOp(), float(entry[FOLLOW_FIELD])))
            prims[entry["kind"]] = path
    return {"prims": prims, "follow": follow}


def place_lamp(stage, op, base_xyz, above_base_m: float) -> List[float]:
    """Move a following light (its translate ``op`` on ``stage``) to ``base_xyz`` plus ``above_base_m`` up, written to
    the session layer whatever the stage's edit target is; returns where."""
    from pxr import Gf, Usd
    at = [float(base_xyz[0]), float(base_xyz[1]), float(base_xyz[2]) + float(above_base_m)]
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetSessionLayer())):
        op.Set(Gf.Vec3d(*at))
    return at


def light_counts(stage, exclude_root: Optional[str] = ROOT) -> Dict[str, int]:
    """The light prims of a composed stage (instance proxies included) counted by type, as ``grscenes_stage`` and
    ``isaac_envs_stage`` count them (``UsdLux.LightAPI``); prims at or under ``exclude_root`` (the run lights) left
    out."""
    from pxr import Usd, UsdLux
    out: Dict[str, int] = {}
    skip = None if exclude_root is None else exclude_root.rstrip("/")
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        path = str(prim.GetPath())
        if skip is not None and (path == skip or path.startswith(skip + "/")):
            continue
        if prim.HasAPI(UsdLux.LightAPI):
            out[prim.GetTypeName()] = out.get(prim.GetTypeName(), 0) + 1
    return dict(sorted(out.items()))
