"""Scenes by name, one registry for every scene source: the CARLA areas converted to Isaac, NavVerse's scenes,
GRScenes-100's scenes, the MapLadder areas of NavVerse's VC+ cities and NVIDIA Isaac Sim 5.1's environments.

A scene name is ``<source>:<id>``: ``carla:area_C``, ``carla:area_A``, ``navverse:grCommercial_scene1``,
``navverse:vcp_amsterdam``, ``navverse:innout_amsterdam``, ``grscenes:home_MV7J6NIKTKJZ2AABAAAAAEI8``,
``vcplus:BUDAPEST_1``, ``isaac_envs:office``, ... Every source ends in the one thing the harness reads, an area
manifest whose ``isaac_stage`` opens on this machine (the server's ``--area-manifest``); nothing else in the harness
depends on the source. ``fetch`` gets a source's data from where its owner keeps it, ``prepare`` makes a scene's
manifest from it (each source with its own code: the CARLA transfer bundle as packed, NavVerse's scenes through
NavVerse's own loader, GRScenes' navigation stages as their publisher finished them, in metres, a VC+ area as
MapLadder captured it, under NavVerse's own colliders, NVIDIA's environment stages as published, with the physics
scene the simulator needs and the doors a scene's openings list names opened), ``list_scenes`` and ``get`` say what
is ready and what is missing, ``run_probe`` puts the Go2 in a ready scene through the harness's Isaac backend.

Machine facts come only from the ``SceneEnv`` the caller gives (the runner builds it from its machine profile): this
package reads no environment variable and searches no folder for them. What runs Isaac on the GPU (a NavVerse export,
a probe) runs under the caller's GPU hold, ``gpu_hold(info) -> context manager`` (the runner gives its GPU lock).

Scene data never enters git; it lives in the store (``SceneEnv.store``, default ``~/.cache/mapnav/scenes``):

    carla/hm3-rtl-transfer@dbbbfd02/downloads/    the bundle's tars and their file and link lists (HF, pinned)
    carla/hm3-rtl-transfer@dbbbfd02/root/         the tars unpacked, unchanged
    carla/hm3-rtl-transfer@dbbbfd02/manifests/    <area>.json: the area manifest, its paths moved under root/
    navverse/navverse_v1_july23/_data             a link to the local NavVerse release
    navverse/navverse_v1_july23/<scene_id>/       stage.usdc, export.json (the build), prepared.json, manifest.json
    grscenes/4760b903/_data                       a link to the local GRScenes-100 release
    grscenes/4760b903/<scene_id>/                 stage/stage.usd (our layer, alone in its folder), stage.json,
                                                  prepared.json, manifest.json
    vcplus/navverse_v1_july23/_data, _overlays    links to the local NavVerse release and MapLadder's overlays
    vcplus/navverse_v1_july23/<scene_id>/         stage/stage.usd (our layer, alone in its folder), stage.json,
                                                  prepared.json, manifest.json
    isaac_envs/5.1/_data                          a link to the local Isaac Sim environments' data (the server's layout)
    isaac_envs/5.1/<scene_id>/                    stage/stage.usd (our layer, alone in its folder), stage.json,
                                                  prepared.json, manifest.json

A prepared manifest says what it was prepared from under the key ``mapnav_scene``.

A scene source is anything with the ``SceneSource`` members; the built-in ones are the modules ``carla``,
``navverse``, ``bim``, ``grscenes``, ``vcplus`` and ``isaac_envs``. Another source is added with ``register``, or by an
installed package through the entry-point group ``map2world.scene_sources`` (``mapnav_eval.extensions``; the entry
point's name is the source's ``SOURCE``; loaded on first use; one that fails to load is refused, never skipped).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from . import bim, carla, grscenes, isaac_envs, navverse, vcplus
from ..extensions import Group, PluginError
from ..paths import SRC
from ..root import resource
from .base import (DEFAULT_STORE, GO2_BODY_M, GO2_FEET_M, GpuHold, Scene, SceneEnv, SceneError, Start,
                   child_environment, read_json, run_held)

PROBE = resource("mapnav_eval.scenes", "probe.py")
EVAL_SRC = SRC                                        # the folder that holds this mapnav_eval package
PROBE_TIMEOUT_S = 1800.0                              # a guard, not a measurement: Isaac start, load, 3 short walks


class SceneSource(Protocol):
    """What a scene source gives. Optional: ``catalog_problems(env) -> [str]``, why ``scenes`` lists nothing here;
    ``own_sky_lights(scene_id) -> (prim path, ...)``, the scene's own sky and sun, which a weather condition switches
    inactive (``own_sky_lights`` below; asked only under a weather rung)."""
    SOURCE: str                                       # the name before the colon

    def scenes(self, env: SceneEnv) -> List[Scene]: ...

    def prepare(self, scene_id: str, env: SceneEnv, *, force: bool = False, gpu_hold: Optional[GpuHold] = None,
                log: Callable[[str], None] = print) -> Path: ...

    def starts(self, scene_id: str, env: SceneEnv, k: int = 3) -> List[Start]: ...

    def fetch(self, env: SceneEnv, **kw) -> dict: ...


SOURCES: Dict[str, SceneSource] = {}


def register(source) -> SceneSource:
    """Add a scene source (anything with the ``SceneSource`` members). A name taken by another source is refused."""
    name = getattr(source, "SOURCE", None)
    missing = [m for m in ("scenes", "prepare", "starts", "fetch") if not callable(getattr(source, m, None))]
    if not isinstance(name, str) or not name or ":" in name or missing:
        raise SceneError(f"not a scene source: {source!r} (SOURCE {name!r}, missing {missing})")
    if SOURCES.get(name, source) is not source:
        raise SceneError(f"refused: the scene source name {name!r} is taken by {SOURCES[name]!r}")
    SOURCES[name] = source
    return source


register(carla)
register(navverse)
register(bim)
register(grscenes)
register(vcplus)
register(isaac_envs)
_PLUGINS = Group("scene_sources", register, lookup=lambda name: SOURCES.get(name),
                 name_of=lambda source: getattr(source, "SOURCE", None))


def sources() -> Dict[str, SceneSource]:
    """Every scene source: the built-in ones, those added with ``register`` and the entry-point plug-ins."""
    try:
        _PLUGINS.ensure()
    except PluginError as exc:                   # a scene command refuses it as it refuses every scene request
        raise SceneError(str(exc)) from None
    return SOURCES


def own_sky_lights(manifest) -> Tuple[str, ...]:
    """The prims of a stage's own sky and sun, as its scene source declares them in code (its optional
    ``own_sky_lights(scene_id)``), found by the prepared manifest's scene (``mapnav_scene.scene``); () for a manifest
    that names no scene (a hand-made one, the profile's ``area_manifests``) or a source that declares none."""
    from .base import MANIFEST_KEY
    scene = ((manifest or {}).get(MANIFEST_KEY) or {}).get("scene") if isinstance(manifest, dict) else None
    if not isinstance(scene, str) or ":" not in scene:
        return ()
    source, scene_id = scene.split(":", 1)
    declare = getattr(sources().get(source), "own_sky_lights", None)
    return tuple(declare(scene_id)) if callable(declare) else ()


def parse(name: str) -> Tuple[str, str]:
    src, sep, sid = str(name).partition(":")
    known = sources()
    if not sep or src not in known or not sid:
        raise SceneError(f"a scene name is <source>:<id> with source one of {', '.join(known)}; got {name!r}")
    return src, sid


def list_scenes(env: SceneEnv, source: Optional[str] = None) -> List[Scene]:
    known = sources()
    out = []
    for s in ([source] if source else list(known)):
        if s not in known:
            raise SceneError(f"unknown scene source {s!r} (known: {', '.join(known)})")
        out += known[s].scenes(env)
    return out


def get(name: str, env: SceneEnv) -> Scene:
    src, sid = parse(name)
    source = sources()[src]
    for s in source.scenes(env):
        if s.id == sid:
            return s
    why = source.catalog_problems(env) if callable(getattr(source, "catalog_problems", None)) else []
    raise SceneError(f"unknown scene {name!r}" + (f": {'; '.join(why)}" if why else ""))


def prepare(name: str, env: SceneEnv, *, force: bool = False, gpu_hold: Optional[GpuHold] = None,
            log: Callable[[str], None] = print) -> Path:
    """The scene's manifest for this machine (see the source's ``prepare``; ``gpu_hold`` for what runs Isaac)."""
    src, sid = parse(name)
    return sources()[src].prepare(sid, env, force=force, gpu_hold=gpu_hold, log=log)


def manifest(name: str, env: SceneEnv) -> str:
    """The prepared manifest of a scene, what ``--area-manifest`` takes (refused unless the scene is ready)."""
    s = get(name, env)
    if s.state != "ready":
        raise SceneError(f"{name} is not ready: {'; '.join(s.problems)}")
    return s.manifest


def starts(name: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """The scene's first ``k`` starts as (x, y, z or None, yaw_deg), from the source's own episodes (a BIM floor's:
    its episodes' distinct starts, then its room points, ``bim.labelled_starts``)."""
    src, sid = parse(name)
    return sources()[src].starts(sid, env, k)


EPISODE_START = bim.EPISODE_START


def labelled_starts(name: str, env: SceneEnv, k: int = 3) -> List[Tuple[Start, str]]:
    """``starts`` with what each start is: a source's own labels where it gives them (optional member
    ``labelled_starts``: a BIM floor's ``bim.EPISODE_START`` or ``bim.ROOM_POINT``), else every start an episode
    start (``EPISODE_START``), as ``starts`` reads them from the source's episodes."""
    src, sid = parse(name)
    source = sources()[src]
    if callable(getattr(source, "labelled_starts", None)):
        return source.labelled_starts(sid, env, k)
    return [(s, EPISODE_START) for s in starts(name, env, k)]


def fetch(source: str, env: SceneEnv, **kw) -> dict:
    """A source's data from where its owner keeps it (see the source's ``fetch``)."""
    known = sources()
    if source not in known:
        raise SceneError(f"unknown scene source {source!r} (known: {', '.join(known)})")
    return known[source].fetch(env, **kw)


def _pair(value, what: str) -> str:
    try:
        length, width = (float(v) for v in value)
    except (TypeError, ValueError):
        raise SceneError(f"the {what} is a length and a width in m, not {value!r}") from None
    if not (length > 0 and width > 0):
        raise SceneError(f"the {what} needs a positive length and width, not {value!r}")
    return f"{length!r},{width!r}"


def run_probe(name: str, start_list: Sequence[Start], out: Path, env: SceneEnv, *, gpu_hold: Optional[GpuHold],
              walk_m: float = 2.0, frames: bool = False, scan_m: float = 0.0,
              feet_m: Tuple[float, float] = GO2_FEET_M, body_m: Tuple[float, float] = GO2_BODY_M,
              kinds: Optional[Sequence[str]] = None, weather: Optional[Path] = None,
              log: Callable[[str], None] = print) -> dict:
    """The Go2 in a ready scene through the harness's own Isaac backend (collision and the safety stop on), run by
    ``env.isaac_python`` under the caller's GPU hold: load time, the spawn at each start (with the stance check), the
    camera rig, a straight walk of ``walk_m``; with ``scan_m``, the floor around each start, reported at the corners
    of the feet rectangle ``feet_m`` and drawn with the body outline ``body_m`` (length, width in m). ``kinds``: what
    each start is (``labelled_starts``: an episode start, a room point; given ones), written into the report beside
    each start (``kind``) and as ``start_kinds``. ``weather``: a weather rung file (``sim.weather``) the pictures are
    made under. Writes ``out/probe.json`` (and ``probe.log``) and returns the
    report."""
    man = manifest(name, env)
    why = bim.run_refusal(man, env.repo)          # a BIM stage whose obstacles do not collide (fw-26)
    if why:
        raise SceneError(f"refused: {why}")
    missing = [f"{f} (the machine profile's {f})" for f, v in (("isaac_python", env.isaac_python),
                                                               ("go2_usd", env.go2_usd)) if not v]
    if missing:
        raise SceneError("the probe runs the Go2 in Isaac; not set: " + ", ".join(missing))
    if gpu_hold is None:
        raise SceneError(f"refused: the probe of {name} runs Isaac on the GPU, and no GPU hold was given")
    if not start_list:
        raise SceneError(f"no starts to probe in {name}")
    if kinds is not None and len(kinds) != len(start_list):
        raise SceneError(f"{len(kinds)} start kinds for {len(start_list)} starts of {name}")
    args = [env.isaac_python, "-B", str(PROBE), man, str(out), "--walk", str(walk_m),
            "--feet", _pair(feet_m, "feet rectangle"), "--body", _pair(body_m, "body outline")]
    for x, y, z, yaw in start_list:
        args.append(f"--start={x},{y},{'auto' if z is None else z},{yaw}")
    if frames:
        args.append("--frames")
    if scan_m > 0:
        args.append(f"--scan={scan_m}")
    if weather is not None:
        args.append(f"--weather={weather}")
    extra = {"PYTHONPATH": str(EVAL_SRC), "PYTHONDONTWRITEBYTECODE": "1", "MAPNAV_ISAAC_PYTHON": env.isaac_python,
             "MAPNAV_GO2_USD": str(env.go2_usd)}
    if env.repo is not None:
        extra["MAPNAV_REPO"] = str(env.repo)
    out = Path(out)
    (out / "probe.json").unlink(missing_ok=True)                 # the report read below is this run's, never an old one
    t0 = time.time()
    code = run_held(args, gpu_hold=gpu_hold, info={"what": f"scene probe {name}"}, log_path=out / "probe.log",
                    cwd=out, env=child_environment(extra), timeout_s=PROBE_TIMEOUT_S)
    rep = read_json(out / "probe.json")
    if code != 0 or rep is None:
        how = f"stopped after {PROBE_TIMEOUT_S:.0f} s" if code is None else f"exit {code}"
        raise SceneError(f"the probe of {name} failed ({how}); log {out / 'probe.log'}")
    rep["scene"], rep["wall_s"] = name, round(time.time() - t0, 1)
    if kinds is not None:                                          # the probe's rows are its starts, in order
        rep["start_kinds"] = list(kinds)
        for row, kind in zip(rep.get("starts") or [], kinds):
            row["kind"] = kind
    (out / "probe.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    log(f"{name}: probed {len(rep.get('starts') or [])} starts; report {out / 'probe.json'}")
    return rep


__all__ = ["DEFAULT_STORE", "EPISODE_START", "GO2_BODY_M", "GO2_FEET_M", "SOURCES", "Scene", "SceneEnv",
           "SceneError", "SceneSource", "carla", "fetch", "get", "grscenes", "isaac_envs", "labelled_starts",
           "list_scenes", "manifest", "navverse", "parse", "prepare", "register", "run_probe", "sources", "starts",
           "vcplus"]
