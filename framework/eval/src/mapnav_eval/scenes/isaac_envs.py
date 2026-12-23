"""NVIDIA Isaac Sim 5.1's environment stages (its assets on NVIDIA's public asset server): the publisher's stage as
published, each file it composes or names pinned by sha256, in one layer of ours that gives it the physics scene
the harness's simulator needs and opens its doors.

A scene is ``isaac_envs:<stem>``, the stem of the environment's stage under ``Isaac/Environments/`` of the Isaac Sim
5.1 assets, e.g. ``isaac_envs:office`` (``Isaac/Environments/Office/office.usd``, area N02's floor). Its inputs are
the server's files at their keys (``Assets/Isaac/5.1/...``) as they lie under this machine's ``isaac_envs_data`` (the
machine profile's ``isaac_envs.data``, a folder of the server's layout, filled by ``fetch``): the stage, every layer it
composes, every file an attribute of the composed stage names (textures, MDL materials, the dome light's sky, which
lies outside the environment's folder), every MDL module those materials import from beside them (``import .::X``)
and every other file an MDL material names in its body (``texture_2d("./...")``). ``isaac_envs_pins/<stem>.json``
pins each by sha256 and bytes with its role in the stage (``layer``, ``asset``, ``module``, ``texture``), and with
the server's own record of the object: its whole-object CRC-64/NVME
(``x-amz-checksum-crc64nvme``) and ETag, which every pin was checked against when it was made (``checked``); a scene
without pins is not offered, ``fetch`` checks every file it downloads against its pin, and every prepare checks every
input against its pin first. The server's layout has no links, so the stage names every file as it is: the composed
stage, opened as published, is checked to reach exactly the pinned files of each role
(``isaac_envs_stage.reach_problems``), and no golden beside the pins is needed.

The stage is published finished for simulation by its publisher's own convention (NVIDIA's ``isaac_envs`` stages:
metersPerUnit 1.0 authored, Z up, the default prim ``/Root``): its colliders are the publisher's (the Office: a static
triangle-mesh collider over each wall, door and piece of furniture, and its floor the ground plane's plane collider at
the floor's level, while the floor slabs, carpets and skinned elevator doors carry none), its doors are closed, its
lights are the stage's, and it holds no physics scene. Of ours there is one layer (``isaac_envs_stage.py``, its
``RULE``): the stage's default prim referenced unchanged at ``/World/scene``, with no transform, in a layer of metres
and Z up; one physics scene at ``/World/physicsScene`` when the published stage holds none (the harness's simulator
starts its physics on the stage's one physics scene); and every door the scene's openings list names
(``isaac_envs_openings/<stem>.json``) deactivated whole, leaf and frame, as GRScenes' publisher deactivates its
homes' doors, so that a doorway is open where the ground truth takes a door as an opening (the Office: its 47 door
objects, and one scene defect the same way, a cup's collider floating with no mesh under it, fw-62); nothing else. So the world frame is the publisher's, which is the frame of the MapLadder
export of the area that uses the scene (its export opened the same stage, no transplant). Where the published stage
differs from that area's ground truth otherwise (the Office: walls and columns its export did not show, most of its
lights authored off), it stays as published and is the owner's to decide (docs/DECISIONS.md, "Pending review"),
as the doors' opening is. A scene's renderer settings (``RENDER_SETTINGS``: the Office's ambient light, which its
publisher sets in its own root layer, where our layer's reference leaves it without effect) go to its manifest
(``render_settings``), which the Isaac backend sets after its own, and their sha256 is an input of the layer.

The store (``SceneEnv.store``)::

    isaac_envs/<version>/_data                   a link to this machine's isaac_envs data: the layer reaches the
                                                 publisher's files through it, relative to itself
    isaac_envs/<version>/<stem>/stage/stage.usd  the layer of ours, alone in its folder
    isaac_envs/<version>/<stem>/stage.json       its record (``isaac_envs_stage.py make``)
    isaac_envs/<version>/<stem>/prepared.json    the inputs checked, the stage checked from disk
    isaac_envs/<version>/<stem>/manifest.json    the area manifest the server reads (``isaac_stage``)

A run's stage identity (``provenance.stage_identity``) of the layer hashes the folder that holds it: the layer alone,
whose bytes name no path of this machine and no time and carry the pins' sha256, so two machines that prepare a scene
from the same inputs record the same identity, and it changes with any pinned file. The manifest's absolute path
(``isaac_stage``) is this machine's and enters no identity; a remote site's own manifest moves it under its copy of
``isaac_envs/<version>/`` (``scripts/remote/make_site_manifest.py``, which first checks the site's copy of the data
against the pins: ``site_problems``). Everything here runs on the CPU (the make and the check in any Python with pxr,
``isaac_envs_usd_python``) and the network (``fetch``, no credentials: the server is public); Isaac Sim first opens
the stage in a run.

Licence: the Isaac Sim assets' terms (NVIDIA); area N02's maps and captures stay private until the owner settles its
licence (owner decision O32).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from ..root import resource
from ..jsonl import jsonl_lines
from ..provenance import file_sha256
from .base import MANIFEST_KEY, GpuHold, Scene, SceneEnv, SceneError, Start, child_environment, read_json, write_json
from .isaac_envs_stage import OPENINGS_SCHEMA, RULE, ROLES, openings_of

SOURCE = "isaac_envs"
RELEASE = {"server": "https://omniverse-content-production.s3-us-west-2.amazonaws.com", "root": "Assets/Isaac/5.1",
           "version": "5.1", "assets": "NVIDIA Isaac Sim 5.1 assets (the public asset server)",
           "license": "the Isaac Sim assets' terms (NVIDIA); area N02 is not part of this release (O32)"}
# Whose convention the stages follow, and what the harness opens (read from the stages and checked by the maker).
PUBLISHER = {"by": "NVIDIA (Isaac Sim 5.1 assets, Isaac/Environments)",
             "convention": "metersPerUnit 1.0 authored, Z up, default prim /Root; the publisher's static colliders "
                           "(triangle meshes) and a ground plane's plane collider at the floor's level; no physics "
                           "scene; the stage's lights",
             "ours": "one physics scene, /World/physicsScene, when the published stage holds none; the doors the "
                     "scene's openings list names deactivated, leaf and frame"}
STAGE_ROOT = f"{RELEASE['root']}/Isaac/Environments/"     # where a scene's stage lies on the server
PINS = resource("mapnav_eval.scenes", "isaac_envs_pins")
PINS_SCHEMA = "mapnav.isaac_envs_pins/1"
OPENINGS = resource("mapnav_eval.scenes", "isaac_envs_openings")   # the doors a scene's layer deactivates
MAKER = resource("mapnav_eval.scenes", "isaac_envs_stage.py")
CHECK_TIMEOUT_S = 1800.0          # a guard, not a measurement (the Office's make and check take under a minute)
FETCH_TIMEOUT_S = 300.0           # one file's download, a guard
FETCH_ATTEMPTS = 4                # a download that fails is tried again this often (the network, not the file)
FETCH_WORKERS = 8
USER_AGENT = "mapnav-harness-scenes"
# How long the simulator server of a scene may take to become ready, and where the number comes from: the manifest's
# ``start_allowance``, which the runner waits for when it is longer than its SERVER_READY_TIMEOUT_S (docs/DECISIONS.md,
# "Pending review"). A scene not listed declares none.
START_ALLOWANCE: Dict[str, dict] = {}
# What a scene's cameras need of the renderer beyond the harness's own settings (``sim.isaac.backend``'s
# ROBOT_RENDER_SETTINGS): the manifest's ``render_settings``, which the Isaac backend sets after its own, and an input
# of the scene's layer (``render_settings_sha256``), so that a change of them is another stage identity
# (docs/DECISIONS.md, "Pending review"). The Office: its publisher lights the floor with the renderer's ambient light
# (its root layer's render setting rtx:sceneDb:ambientLightIntensity = 1; 116 of its 121 lights are authored
# invisible), and render settings take effect from the stage the app opens only, which is our layer, not the
# publisher's that it references: without the setting the cameras' frames came out near black (means of 0 to 27 of
# 255). A scene not listed has none.
RENDER_SETTINGS: Dict[str, Dict[str, object]] = {"office": {"/rtx/sceneDb/ambientLightIntensity": 1.0}}


def rule() -> str:
    """The rule's version, as the maker names it (its one home)."""
    return RULE


def data_root(env: SceneEnv) -> Optional[Path]:
    return env.isaac_envs_data


def start_allowance(scene_id: str) -> Optional[Dict]:
    """The start allowance a scene declares in its manifest (``START_ALLOWANCE``); None: none."""
    allowance = START_ALLOWANCE.get(scene_id)
    return dict(allowance) if allowance else None


def render_settings(scene_id: str) -> Optional[Dict[str, object]]:
    """The renderer settings a scene declares in its manifest (``RENDER_SETTINGS``); None: none."""
    settings = RENDER_SETTINGS.get(scene_id)
    return dict(settings) if settings else None


def render_settings_sha256(scene_id: str) -> str:
    """The sha256 of a scene's renderer settings as one canonical JSON text, "none" without any: an input of its
    layer, so the stage identity changes with them."""
    settings = render_settings(scene_id)
    if not settings:
        return "none"
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pinned_ids() -> List[str]:
    return sorted(p.stem for p in PINS.glob("*.json"))


def _valid_key(key) -> bool:
    return (isinstance(key, str) and key.startswith(f"{RELEASE['root']}/") and "\\" not in key
            and not any(part in ("", ".", "..") for part in key.split("/")))


def pins(scene_id: str) -> dict:
    """The scene's pins, checked for their form."""
    path = PINS / f"{scene_id}.json"
    doc = read_json(path) if "/" not in str(scene_id) and scene_id else None
    if doc is None:
        raise SceneError(f"{SOURCE}:{scene_id} has no pins in this checkout ({path.name}; pinned: "
                         f"{', '.join(pinned_ids()) or 'none'})")
    files, stage = doc.get("files"), doc.get("stage")
    if (doc.get("schema") != PINS_SCHEMA or doc.get("scene") != scene_id or not isinstance(files, dict)
            or not isinstance(stage, str) or not stage.startswith(STAGE_ROOT)
            or os.path.splitext(os.path.basename(stage))[0] != scene_id
            or (doc.get("release") or {}).get("server") != RELEASE["server"]
            or (files.get(stage) or {}).get("role") != "layer"
            or any(not _valid_key(k) or not isinstance(v, dict) or v.get("role") not in ROLES
                   or not isinstance(v.get("bytes"), int) or len(str(v.get("sha256"))) != 64
                   for k, v in files.items())):
        raise SceneError(f"{path.name} is not the pins of {SOURCE}:{scene_id} on {RELEASE['server']}")
    return doc


def openings(scene_id: str) -> Optional[dict]:
    """The scene's openings list (``isaac_envs_openings/<stem>.json``: the doors its layer deactivates, leaf and
    frame, with the rule and where the list comes from), checked for its form; None: the scene has none."""
    path = OPENINGS / f"{scene_id}.json"
    if not path.is_file():
        return None
    doc = read_json(path)
    try:
        prims = openings_of(doc)
    except SystemExit as exc:
        raise SceneError(f"{path.name}: {exc}") from None
    if doc.get("scene") != scene_id or not prims or not doc.get("rule") or not doc.get("source"):
        raise SceneError(f"{path.name} is not the openings list of {SOURCE}:{scene_id} ({OPENINGS_SCHEMA}: its "
                         "scene, rule, source and prims)")
    return doc


def release_dir(env: SceneEnv) -> Path:
    return env.store / SOURCE / RELEASE["version"]


def scene_dir(env: SceneEnv, scene_id: str) -> Path:
    return release_dir(env) / scene_id


def stage_path(env: SceneEnv, scene_id: str) -> Path:
    return scene_dir(env, scene_id) / "stage" / "stage.usd"


def data_problems(data: Optional[Path]) -> List[str]:
    if data is None:
        return ["no Isaac Sim environment data: isaac_envs_data is not set (the machine profile's isaac_envs.data: a "
                f"folder of the server's layout, {RELEASE['root']}/..., filled by ./mapnav scenes fetch {SOURCE})"]
    if not data.is_dir():
        return [f"{data} is not a folder (the machine profile's isaac_envs.data; ./mapnav scenes fetch {SOURCE} "
                "makes it)"]
    return []


def catalog_problems(env: SceneEnv) -> List[str]:
    """Why this source lists no scene on this machine (empty: its data is set)."""
    return data_problems(data_root(env))


def input_problems(data: Path, doc: dict, *, full: bool) -> List[str]:
    """The pinned files that are missing or differ under ``data`` (first 20): by bytes, and with ``full`` by sha256."""
    bad = []
    for key, pin in sorted(doc["files"].items()):
        p = data / key
        if not p.is_file():
            bad.append(f"missing {key}")
        elif p.stat().st_size != pin["bytes"]:
            bad.append(f"size differs {key}")
        elif full and file_sha256(p) != pin["sha256"]:
            bad.append(f"sha256 differs {key}")
        if len(bad) >= 20:
            break
    return bad


def ensure_link(env: SceneEnv, data: Path) -> Path:
    """The store's ``_data`` link to this machine's data (the layer's reference goes through it)."""
    link = release_dir(env) / "_data"
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if os.path.realpath(link) != os.path.realpath(data):
            raise SceneError(f"refused: {link} points at {os.readlink(link)}, not {data} (remove it to re-point)")
        return link
    if link.exists():
        raise SceneError(f"refused: {link} exists and is not a link")
    os.symlink(os.path.abspath(data), link)
    return link


def expected_inputs(scene_id: str) -> Dict:
    """What the stage is made from; it is made and checked again when one changes. The layer carries all but the
    maker's sha256 (``isaac_envs_stage.LAYER_INPUTS``): an edit of the maker that changes no layer makes the same bytes
    again, so the stage identity stays."""
    doc = pins(scene_id)
    opened = OPENINGS / f"{scene_id}.json"
    return {"scene": f"{SOURCE}:{scene_id}", "server": RELEASE["server"], "version": RELEASE["version"],
            "pins_sha256": file_sha256(PINS / f"{scene_id}.json"),
            "source_sha256": doc["files"][doc["stage"]]["sha256"],
            "openings_sha256": file_sha256(opened) if openings(scene_id) else "none",
            "render_settings_sha256": render_settings_sha256(scene_id), "rule": rule(),
            "maker_sha256": file_sha256(MAKER)}


def _stale(env: SceneEnv, scene_id: str) -> List[str]:
    """Why the stage in the store is not usable as it is (empty: usable once checked)."""
    rec = read_json(scene_dir(env, scene_id) / "stage.json")
    if rec is None or not stage_path(env, scene_id).is_file():
        return ["not made"]
    exp, got = expected_inputs(scene_id), {**(rec.get("inputs") or {}), "rule": rec.get("rule")}
    return [f"{k}: made with {str(got.get(k))[:12]}, now {str(exp[k])[:12]}" for k in exp if got.get(k) != exp[k]]


def _maker(env: SceneEnv, scene_id: str, *args) -> Dict:
    """``isaac_envs_stage.py`` in the Python with pxr: its last JSON line, refused on a failure."""
    py = env.isaac_envs_usd_python
    if not py:
        raise SceneError("no Python with pxr for the Isaac environment stage: isaac_envs_usd_python is not set (the "
                         "machine profile's isaac_envs.usd_python)")
    d = scene_dir(env, scene_id)
    opened = ["--openings", str(OPENINGS / f"{scene_id}.json")] if openings(scene_id) else []
    try:
        p = subprocess.run([py, "-I", "-B", str(MAKER), *args, "--data", str(release_dir(env) / "_data"),
                            "--pins", str(PINS / f"{scene_id}.json"), *opened],
                           capture_output=True, text=True, cwd=str(d), timeout=CHECK_TIMEOUT_S,
                           env=child_environment())
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SceneError(f"refused: {MAKER.name} {args[0]} of {SOURCE}:{scene_id} did not run: {e}") from None
    line = next((ln for ln in reversed(jsonl_lines(p.stdout)) if ln.startswith("{")), None)
    res = json.loads(line) if line else {}
    if p.returncode != 0 or (args[0] == "verify" and not res.get("ok")):
        why = res.get("problems") or [ln for ln in p.stderr.splitlines() if ln.startswith("refused")][-1:] or \
            [p.stderr.strip()[-400:] or "no output"]
        raise SceneError(f"refused: {SOURCE}:{scene_id} fails {MAKER.name} {args[0]}: {why}")
    return res


def prepare(scene_id: str, env: SceneEnv, *, force: bool = False, gpu_hold: Optional[GpuHold] = None,
            log=print) -> Path:
    """The scene's manifest for this machine: every pinned input checked (sha256), the layer made where its inputs
    changed (or with ``force``), the stage checked from disk, then the manifest the server reads. CPU only:
    ``gpu_hold`` is not used."""
    data = data_root(env)
    probs = data_problems(data)
    if probs:
        raise SceneError("; ".join(probs))
    doc = pins(scene_id)
    bad = input_problems(data, doc, full=True)
    if bad:
        raise SceneError(f"refused: {SOURCE}:{scene_id}'s files under {data} are not as pinned: {bad[:5]} "
                         f"(./mapnav scenes fetch {SOURCE} --scene {scene_id})")
    ensure_link(env, data)
    d = scene_dir(env, scene_id)
    d.mkdir(parents=True, exist_ok=True)
    stage = stage_path(env, scene_id)
    stale = ["forced"] if force else _stale(env, scene_id)
    if stale:
        log(f"{SOURCE}:{scene_id}: making its stage ({'; '.join(stale)})")
        inputs = expected_inputs(scene_id)
        (d / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n")
        source = os.path.relpath(release_dir(env) / "_data" / doc["stage"], stage.parent)
        _maker(env, scene_id, "make", "--source", source, "--out", str(stage), "--record", str(d / "stage.json"),
               "--inputs", str(d / "inputs.json"))
    res = _maker(env, scene_id, "verify", "--stage", str(stage), "--record", str(d / "stage.json"))
    rec = read_json(d / "stage.json")
    from ..provenance import stage_identity
    ident = stage_identity(stage, cache_dir=env.store / ".stage_identity_cache")
    st = stage.stat()
    allowance = start_allowance(scene_id)
    rendering = render_settings(scene_id)
    roles = {r: sum(1 for p in doc["files"].values() if p["role"] == r) for r in ROLES}
    write_json(d / "manifest.json", {
        "isaac_stage": str(stage),
        **({"start_allowance": allowance} if allowance else {}),
        **({"render_settings": rendering} if rendering else {}),
        MANIFEST_KEY: {"scene": f"{SOURCE}:{scene_id}",
                       "release": {k: RELEASE[k] for k in ("server", "root", "version", "license")},
                       "publisher": PUBLISHER, "rule": rec["rule"], "inputs": rec["inputs"],
                       "frame": rec["frame"], "stage_sha256": rec["stage"]["sha256"],
                       "stage_identity": ident["stage_sha256"], "composition": rec["check"]["composition"],
                       "colliders": rec["check"]["colliders"], "physics_scenes": rec["check"]["physics_scenes"],
                       "lights": rec["check"]["lights"],
                       # the doors the layer deactivated (the scene's openings list), and their colliders
                       "openings": rec["source"]["openings"],
                       # the folder this manifest's paths lie under, whose copy a remote site holds
                       # (scripts/remote/make_site_manifest.py moves them under the site's copy)
                       "relocated_to": f"{release_dir(env)}/"}})
    # the mark of a ready scene (``scenes``), written last
    write_json(d / "prepared.json", {**expected_inputs(scene_id), "start_allowance": allowance,
                                     "render_settings": rendering, "verified": res,
                                     "inputs_checked": {"files": len(doc["files"]), "by": "sha256",
                                                        "bytes": sum(p["bytes"] for p in doc["files"].values()),
                                                        "roles": roles},
                                     "stage_sha256": rec["stage"]["sha256"], "stage_stat": [st.st_size, st.st_mtime_ns],
                                     "stage_identity": ident["stage_sha256"]})
    log(f"{SOURCE}:{scene_id}: checked ({res['prims']} prims, {len(doc['files'])} pinned files); stage identity "
        f"{ident['stage_sha256'][:12]}; manifest {d / 'manifest.json'}")
    return d / "manifest.json"


def site_problems(manifest: dict, site_root: Path) -> List[str]:
    """Why a remote site's copy of a prepared scene is not the pinned one (empty: it is), for its own manifest
    (``scripts/remote/make_site_manifest.py``): ``site_root`` is the site's copy of the store's
    ``isaac_envs/<version>/`` folder, its ``_data`` the site's copy of the data, every pinned file checked by sha256,
    with this checkout's pins the ones the stage was made with. A site that never prepares is checked here, so its
    stage identity (the layer alone) still stands for these files."""
    scene = manifest.get(MANIFEST_KEY) or {}
    name = str(scene.get("scene") or "")
    if not name.startswith(f"{SOURCE}:"):
        return [f"{name or 'the manifest'} is not an {SOURCE} scene"]
    sid = name.split(":", 1)[1]
    try:
        doc = pins(sid)
    except SceneError as exc:
        return [str(exc)]
    made_with = (scene.get("inputs") or {}).get("pins_sha256")
    if file_sha256(PINS / f"{sid}.json") != made_with:
        return [f"this checkout's pins of {name} are not the ones its stage was made with ({str(made_with)[:12]})"]
    data = Path(site_root) / "_data"
    return [f"not as pinned under {data}: {b}" for b in input_problems(data, doc, full=True)]


def scenes(env: SceneEnv) -> List[Scene]:
    """The pinned scenes: ready (prepared, its stage as checked, made from today's inputs, its files there at their
    sizes), or what is missing."""
    data = data_root(env)
    probs = data_problems(data)
    out = []
    for sid in pinned_ids():
        p = list(probs)
        if not p:
            try:
                doc = pins(sid)
            except SceneError as exc:
                p = [str(exc)]
            else:
                bad = input_problems(data, doc, full=False)
                p = [f"not as pinned: {b}" for b in bad[:3]] + (
                    [f"(./mapnav scenes fetch {SOURCE} --scene {sid})"] if bad else [])
        link = release_dir(env) / "_data"           # the layer reaches the data through it
        if not p and link.is_symlink() and os.path.realpath(link) != os.path.realpath(data):
            p = [f"the store's {link} leads to {os.path.realpath(link)}, not to this machine's data {data} (remove "
                 f"the link, then ./mapnav scenes prepare {SOURCE}:{sid})"]
        d = scene_dir(env, sid)
        prep, man, stage = read_json(d / "prepared.json"), d / "manifest.json", stage_path(env, sid)
        stat = [stage.stat().st_size, stage.stat().st_mtime_ns] if stage.is_file() else None
        ready = (not p and prep is not None and man.is_file() and link.is_symlink() and prep.get("stage_stat") == stat
                 and all(prep.get(k) == v for k, v in expected_inputs(sid).items())
                 and prep.get("start_allowance") == start_allowance(sid)
                 and prep.get("render_settings") == render_settings(sid))
        if not p and not ready:
            again = f"./mapnav scenes prepare {SOURCE}:{sid}"
            p = [f"not prepared ({again})" if prep is None else f"changed since its check ({again})"]
        out.append(Scene(name=f"{SOURCE}:{sid}", source=SOURCE, id=sid, kind="NVIDIA Isaac Sim 5.1 environment",
                         state="ready" if ready else ("missing" if probs else "needs prepare"),
                         manifest=str(man) if ready else None, problems=p,
                         info={"stage_identity": (prep or {}).get("stage_identity") if ready else None,
                               "start_allowance": start_allowance(sid), "render_settings": render_settings(sid)}))
    return out


def starts(scene_id: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """NVIDIA's environment stages ship no episodes: a probe of one names its starts."""
    raise SceneError(f"{SOURCE}:{scene_id}: NVIDIA's environment stages ship no episodes; give the starts "
                     "(--start x,y,z|auto,yaw)")


def _download(url: str, dest: Path, pin: dict) -> int:
    """One file from the public server (no credentials), checked against its pin before it takes its place."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last = None
    for attempt in range(FETCH_ATTEMPTS):
        tmp = dest.with_name(dest.name + ".part")
        h, size = hashlib.sha256(), 0
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_S) as r, open(tmp, "wb") as out:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    h.update(chunk)
                    size += len(chunk)
                    out.write(chunk)
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            raise SceneError(f"refused: {url} answers HTTP {e.code}") from None
        except (urllib.error.URLError, OSError) as e:          # the network: tried again
            tmp.unlink(missing_ok=True)
            last = getattr(e, "reason", None) or e
            time.sleep(2.0 * (attempt + 1))
            continue
        if size != pin["bytes"] or h.hexdigest() != pin["sha256"]:
            tmp.unlink(missing_ok=True)
            raise SceneError(f"refused: {url} is not its pin ({size} bytes, sha256 {h.hexdigest()[:12]}; the pin "
                             f"{pin['bytes']} bytes, {pin['sha256'][:12]})")
        os.replace(tmp, dest)
        return size
    raise SceneError(f"refused: {url} did not download: {last}")


def fetch(env: SceneEnv, scene_ids: Optional[List[str]] = None, log=print, **kw) -> Dict:
    """The pinned files of the pinned scenes (``scene_ids``: some of them) from NVIDIA's public server into this
    machine's ``isaac_envs_data``, at their keys: a file already there as pinned is kept, one there with other bytes is
    refused (never overwritten), and each download is checked against its pin before it takes its place. Network only;
    no credentials."""
    data = data_root(env)
    if data is None:
        raise SceneError(data_problems(None)[0])
    ids = list(scene_ids or pinned_ids())
    files: Dict[str, dict] = {}
    for sid in ids:
        for key, pin in pins(sid)["files"].items():
            if files.setdefault(key, pin)["sha256"] != pin["sha256"]:
                raise SceneError(f"refused: two pinned scenes pin {key} differently")
    todo, kept, other = [], 0, []
    for key, pin in sorted(files.items()):
        p = data / key
        if not p.exists():
            todo.append(key)
        elif p.is_file() and p.stat().st_size == pin["bytes"] and file_sha256(p) == pin["sha256"]:
            kept += 1
        else:
            other.append(key)
    if other:
        raise SceneError(f"refused: {len(other)} files under {data} are not as pinned and are not overwritten: "
                         f"{other[:3]} (remove them, then fetch again)")
    t0 = time.time()
    log(f"{SOURCE}: {len(files)} pinned files of {', '.join(ids)}: {kept} there, {len(todo)} to fetch from "
        f"{RELEASE['server']}")
    with concurrent.futures.ThreadPoolExecutor(FETCH_WORKERS) as pool:
        sizes = list(pool.map(lambda k: _download(f"{RELEASE['server']}/{urllib.parse.quote(k)}", data / k,
                                                  files[k]), todo))
    return {"source": SOURCE, "scenes": ids, "data": str(data), "files": len(files), "kept": kept,
            "fetched": len(todo), "bytes_fetched": sum(sizes), "seconds": round(time.time() - t0, 1),
            "server": RELEASE["server"]}
