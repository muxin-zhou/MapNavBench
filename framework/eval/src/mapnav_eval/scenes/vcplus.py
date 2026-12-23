"""NavVerse's VC+ cities as MapLadder captured an area of one: the city stage as NavVerse publishes it, under the ground
MapLadder drew for the area, each file pinned by sha256, in one layer of ours that gives it NavVerse's own colliders.

A scene is ``vcplus:<CITY>_<n>``, MapLadder's id of the area without its ``area_`` (``area_BUDAPEST_1``, of
MapLadder's config ``outdoor_navverse_vcplus``: ``vcplus:BUDAPEST_1``). The area's maps were made from a capture of
NavVerse's city stage (``vc_plus/<CITY>/<CITY>_outdoor.usd``) under MapLadder's ground overlay of the area
(``vcplus_osm_ground.py``, outside this repository: MapLadder kit README, section 3): a drape of 1 m cells over the
area's frame and 30 m around it, one mesh per ground class taken from the city's OpenStreetMap vectors and textured
with the city's own ground material, which hides the city's own ground regions. Its inputs are the publisher's files as
this machine holds them: NavVerse's release as extracted (the machine profile's ``navverse.data``, the folder holding
``vc_plus`` and its release marker) and MapLadder's overlays (the profile's ``vcplus.overlays``, the folder holding
``area_<CITY>_<n>/`` as the overlay tool wrote it). ``vcplus_pins/<scene>.json`` pins every file the stage loads by
sha256 and bytes, each as the stage names it (``_data/...`` and ``_overlays/...``: through the store's two links), and
MapLadder's label layer of the area (``labels``: read, never loaded), the rule's targets (the prim paths the layer gives
a collider, which the composed stage must give again, and the class labels it gives prims, which the label layer must
give again, so the layer and its identity follow from the pins alone), and records the area's capture: MapLadder's
capture stage of the area, by the sha256 its capture recorded, its frame against the area's truth, and the check made
when the pins were made, on the machine where that stage composes, that the stage of ours shows a camera exactly what
it showed. A new area's pins: ``vcplus_stage.py pin`` (the files, the label layer and the targets) and
``vcplus_stage.py compare`` (that check). A scene without pins is not offered, and every prepare checks every input
against its pin first.

NavVerse publishes its cities with colliders on the storefronts alone and gives the rest theirs at every load by its
loader's rule for a VC+ city (``PUBLISHER``); the overlay's own files name this machine's paths (its label layer
reaches the city by an absolute path), so the stage composes neither them nor NavVerse's loader. Of ours there is one
layer (``vcplus_stage.py``, its ``RULE``): the drape over the city, each reached unchanged through the store's links;
what the overlay hides hidden and the class labels its label layer gives the city's buildings, water and props (the
drape labels its own meshes), so the comparison raster's band capture classes what it hits as MapLadder's capture did;
NavVerse's colliders (every mesh with faces under its physical subtrees); the drape as the ground walked on but its
water; one physics scene. So the world frame is the city's, in metres, which is the frame
of the area's maps and truth (MapLadder's ``world_frame`` "isaac"): no transform. The stage keeps the city's own lights
and sky, as the capture did (the capture alone turned its sun straight down).

The store (``SceneEnv.store``)::

    vcplus/<release id>/_data                    a link to this machine's NavVerse release (``navverse.data``)
    vcplus/<release id>/_overlays                a link to this machine's MapLadder overlays (``vcplus.overlays``)
    vcplus/<release id>/<scene>/stage/stage.usd  the layer of ours, alone in its folder
    vcplus/<release id>/<scene>/stage.json       its record (``vcplus_stage.py make``)
    vcplus/<release id>/<scene>/prepared.json    the inputs checked, the stage checked from disk
    vcplus/<release id>/<scene>/manifest.json    the area manifest the server reads (``isaac_stage``)

A run's stage identity (``provenance.stage_identity``) of the ``.usd`` layer hashes the folder that holds it: the layer
alone, whose bytes name no path of this machine and no time and carry the pins' sha256, so two machines that prepare a
scene from the same inputs record the same identity. Everything here runs on the CPU, in any Python with pxr
(``vcplus_usd_python``); Isaac Sim first opens the stage in a run.

Licences: NavVerse's code Apache-2.0 (none of it is copied or run here); the VC+ city data are NavVerse's under its
own terms ("other" in MapLadder's manifest): its files and captures stay out of any public release.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from ..root import resource
from ..jsonl import jsonl_lines
from ..provenance import file_sha256
from .base import MANIFEST_KEY, GpuHold, Scene, SceneEnv, SceneError, Start, child_environment, read_json, write_json
from .navverse import COMMIT as NAVVERSE_COMMIT, RELEASE as NAVVERSE_RELEASE
from .vcplus_stage import HIDDEN, NOT_GROUND, PHYSICAL, RULE

SOURCE = "vcplus"
ID_RE = re.compile(r"^([A-Z][A-Z0-9_]*)_([0-9]+)$")         # a MapLadder VC+ area id without its "area_"
RELEASE = {"id": NAVVERSE_RELEASE["id"], "archive": NAVVERSE_RELEASE["archive"],
           "marker": NAVVERSE_RELEASE["marker"], "release": "july23"}
# Who gives a VC+ city its colliders, and by which rule (read from the loader at the commit the NavVerse exports pin;
# the two files named by their sha256 as read on 2026-11-03).
PUBLISHER = {"by": "NavVerse-Benchmark (github.com/tccoin/NavVerse-Benchmark), Apache-2.0",
             "commit": NAVVERSE_COMMIT, "script": "navverse/vln_env_wrapper.py",
             "script_sha256": "3f7c2af3759fe7fbb2cb03897185e77cd500a67256c10b8b160942b334151de2",
             "config": "configs/vcp.yaml",
             "config_sha256": "8d2704c2b12485eba542919173005ebcaa973e496bf54cf8c4c1297a511264b1",
             "function": "VLNEnvWrapper._configure_terrain_collision",
             "rules": ["every mesh under the physical subtrees of a VC+ city (city, RoadObjects, store, Objaverse) "
                       "a collider (its default approximation, a triangle mesh, for a static collider)",
                       "no collider on the terrain's regions; a walkable surface built at load from the hidden "
                       "terrain's upward faces (NavVerseTerrainCollision)",
                       "the scene lowered so its ground lies at z = -20 and its own lights replaced by CloudySky"],
             "kept": "the colliders of the physical subtrees, as triangle meshes; not kept: the built surface (the "
                     "drape the maps show is the ground), the lowering (the maps' frame is the city's own) and the "
                     "lights (the capture's were the city's)"}
OVERLAY = {"tool": "vcplus_osm_ground.py (laddermap_select/tools, 2026-10-24; MapLadder kit README, section 3)",
           "hidden": list(HIDDEN), "not_ground": list(NOT_GROUND), "physical": list(PHYSICAL),
           "labels": "the class labels of its label layer (label_stage.py), carried by the layer of ours"}
PINS = resource("mapnav_eval.scenes", "vcplus_pins")
PINS_SCHEMA = "mapnav.vcplus_pins/2"
MAKER = resource("mapnav_eval.scenes", "vcplus_stage.py")
LINKS = ("_data", "_overlays")
CHECK_TIMEOUT_S = 1800.0          # a guard, not a measurement (BUDAPEST_1's make and check take about 2 s)
# How long the simulator server of such a stage may take to become ready, and where the number comes from: the
# manifest's ``start_allowance``, which the runner waits for when it is longer than its SERVER_READY_TIMEOUT_S
# (docs/DECISIONS.md, "Pending review"). None: the stage declares none.
START_ALLOWANCE: Optional[Dict] = None


def rule() -> str:
    """The rule's version, as the maker names it (its one home)."""
    return RULE


def data_root(env: SceneEnv) -> Optional[Path]:
    return env.navverse_data


def overlays_root(env: SceneEnv) -> Optional[Path]:
    return env.vcplus_overlays


def start_allowance(scene_id: str) -> Optional[Dict]:
    """The start allowance the scene's manifest declares (``START_ALLOWANCE``); None: none."""
    return dict(START_ALLOWANCE) if START_ALLOWANCE else None


def split_id(scene_id: str):
    """``BUDAPEST_1`` -> ("BUDAPEST", "1"): its city and MapLadder's number of the area in it."""
    m = ID_RE.match(str(scene_id))
    if not m:
        raise SceneError(f"a VC+ scene id is <CITY>_<n>, MapLadder's area id without its area_ (e.g. BUDAPEST_1); "
                         f"got {scene_id!r}")
    return m.group(1), m.group(2)


def pinned_ids() -> List[str]:
    return sorted(p.stem for p in PINS.glob("*.json"))


def pins(scene_id: str) -> dict:
    """The scene's pins, checked for their form."""
    city, _ = split_id(scene_id)
    path = PINS / f"{scene_id}.json"
    doc = read_json(path)
    if doc is None:
        raise SceneError(f"{SOURCE}:{scene_id} has no pins in this checkout ({path.name}; pinned: "
                         f"{', '.join(pinned_ids()) or 'none'})")
    files = doc.get("files") if isinstance(doc.get("files"), dict) else {}
    stage, drape = f"_data/vc_plus/{city}/{city}_outdoor.usd", doc.get("drape")
    tg = doc.get("targets") if isinstance(doc.get("targets"), dict) else {}
    lab = doc.get("labels") if isinstance(doc.get("labels"), dict) else {}
    if (doc.get("schema") != PINS_SCHEMA or doc.get("scene") != scene_id or doc.get("city") != stage
            or not str(lab.get("file", "")).startswith(f"_overlays/area_{scene_id}/") or ".." in str(lab.get("file"))
            or not str(lab.get("file", "")).endswith(".usda") or lab.get("file") in files
            or not isinstance(lab.get("sha256"), str) or not isinstance(lab.get("bytes"), int)
            or not isinstance(tg.get("labels"), dict) or not tg["labels"]
            or (doc.get("release") or {}).get("id") != RELEASE["id"] or stage not in files
            or not isinstance(drape, str) or not drape.startswith(f"_overlays/area_{scene_id}/") or drape not in files
            or any(rel.split("/", 1)[0] not in LINKS or ".." in rel.split("/") for rel in files)
            or not all(isinstance(tg.get(k), list) and tg[k] for k in ("colliders", "ground"))):
        raise SceneError(f"{path.name} is not the pins of {SOURCE}:{scene_id} in NavVerse's release {RELEASE['id']}")
    return doc


def release_dir(env: SceneEnv) -> Path:
    return env.store / SOURCE / RELEASE["id"]


def scene_dir(env: SceneEnv, scene_id: str) -> Path:
    return release_dir(env) / scene_id


def stage_path(env: SceneEnv, scene_id: str) -> Path:
    return scene_dir(env, scene_id) / "stage" / "stage.usd"


def data_problems(env: SceneEnv) -> List[str]:
    """What this machine lacks of the two inputs (empty: both are set and are what they say)."""
    data, overlays, out = data_root(env), overlays_root(env), []
    if data is None:
        out.append("no NavVerse release: navverse_data is not set (the machine profile's navverse.data: the folder "
                   f"holding vc_plus and {RELEASE['marker']}, NavVerse's {RELEASE['archive']} as extracted)")
    else:
        marker = read_json(data / RELEASE["marker"])
        if marker is None or marker.get("archive") != RELEASE["archive"] or marker.get("release") != RELEASE["release"]:
            out.append(f"{data} is not NavVerse's release {RELEASE['release']} (its {RELEASE['marker']} is missing or "
                       f"names another archive)")
    if overlays is None:
        out.append("no MapLadder overlays: vcplus_overlays is not set (the machine profile's vcplus.overlays: the "
                   "folder holding area_<CITY>_<n>/ as vcplus_osm_ground.py wrote them)")
    elif not overlays.is_dir():
        out.append(f"{overlays} is not a folder (the profile's vcplus.overlays)")
    return out


def catalog_problems(env: SceneEnv) -> List[str]:
    """Why this source lists no scene on this machine (empty: its inputs are set)."""
    return data_problems(env)


def input_problems(env: SceneEnv, doc: dict, *, full: bool) -> List[str]:
    """The pinned files that are missing or differ, each found as the stage names it, through the store's links to
    this machine's two inputs (first 20), the label layer too: by bytes, and with ``full`` by sha256."""
    roots = {"_data": data_root(env), "_overlays": overlays_root(env)}
    bad = []
    pinned = {**doc["files"], doc["labels"]["file"]: doc["labels"]}
    for rel, pin in sorted(pinned.items()):
        link, rest = rel.split("/", 1)
        p = roots[link] / rest
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif p.stat().st_size != pin["bytes"]:
            bad.append(f"size differs {rel}")
        elif full and file_sha256(p) != pin["sha256"]:
            bad.append(f"sha256 differs {rel}")
        if len(bad) >= 20:
            break
    return bad


def ensure_links(env: SceneEnv) -> Dict[str, Path]:
    """The store's two links, to this machine's NavVerse release and MapLadder overlays (the layer reaches the
    publisher's files through them, relative to itself); a link that leads elsewhere is never repointed silently."""
    out = {}
    for name, target in (("_data", data_root(env)), ("_overlays", overlays_root(env))):
        link = release_dir(env) / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if os.path.realpath(link) != os.path.realpath(target):
                raise SceneError(f"refused: {link} points at {os.readlink(link)}, not {target} (remove it to re-point)")
        elif link.exists():
            raise SceneError(f"refused: {link} exists and is not a link")
        else:
            os.symlink(os.path.abspath(target), link)
        out[name] = link
    return out


def links_problems(env: SceneEnv) -> List[str]:
    """Where a store link leads elsewhere than this machine's inputs (a scene made through it is not ready)."""
    out = []
    for name, target in (("_data", data_root(env)), ("_overlays", overlays_root(env))):
        link = release_dir(env) / name
        if link.is_symlink() and target is not None and os.path.realpath(link) != os.path.realpath(target):
            out.append(f"the store's {link} leads to {os.path.realpath(link)}, not to this machine's {target} "
                       f"(remove the link, then ./mapnav scenes prepare {SOURCE}:<scene>)")
    return out


def expected_inputs(scene_id: str) -> Dict:
    """What the stage is made from; it is made and checked again when one changes. The layer carries all but the
    maker's sha256 (``vcplus_stage.LAYER_INPUTS``): an edit of the maker that changes no layer makes the same bytes
    again, so the stage identity stays."""
    doc = pins(scene_id)
    return {"scene": f"{SOURCE}:{scene_id}", "release": RELEASE["id"],
            "pins_sha256": file_sha256(PINS / f"{scene_id}.json"), "city_sha256": doc["files"][doc["city"]]["sha256"],
            "drape_sha256": doc["files"][doc["drape"]]["sha256"], "labels_sha256": doc["labels"]["sha256"],
            "rule": rule(), "maker_sha256": file_sha256(MAKER)}


def _stale(env: SceneEnv, scene_id: str) -> List[str]:
    """Why the stage in the store is not usable as it is (empty: usable once checked)."""
    rec = read_json(scene_dir(env, scene_id) / "stage.json")
    if rec is None or not stage_path(env, scene_id).is_file():
        return ["not made"]
    exp, got = expected_inputs(scene_id), {**(rec.get("inputs") or {}), "rule": rec.get("rule")}
    return [f"{k}: made with {str(got.get(k))[:12]}, now {str(exp[k])[:12]}" for k in exp if got.get(k) != exp[k]]


def _maker(env: SceneEnv, scene_id: str, *args) -> Dict:
    """``vcplus_stage.py`` in the Python with pxr: its last JSON line, refused on a failure."""
    py = env.vcplus_usd_python
    if not py:
        raise SceneError("no Python with pxr for the VC+ stage: vcplus_usd_python is not set (the machine profile's "
                         "vcplus.usd_python)")
    d = scene_dir(env, scene_id)
    try:
        p = subprocess.run([py, "-I", "-B", str(MAKER), *args, "--release", str(release_dir(env)),
                            "--pins", str(PINS / f"{scene_id}.json")],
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
    probs = data_problems(env)
    if probs:
        raise SceneError("; ".join(probs))
    doc = pins(scene_id)
    bad = input_problems(env, doc, full=True)
    if bad:
        raise SceneError(f"refused: {SOURCE}:{scene_id}'s files are not as pinned: {bad[:5]}")
    ensure_links(env)
    d = scene_dir(env, scene_id)
    d.mkdir(parents=True, exist_ok=True)
    stage = stage_path(env, scene_id)
    stale = ["forced"] if force else _stale(env, scene_id)
    if stale:
        log(f"{SOURCE}:{scene_id}: making its stage ({'; '.join(stale)})")
        inputs = expected_inputs(scene_id)
        (d / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n")
        rel = {k: os.path.relpath(release_dir(env) / doc[k], stage.parent) for k in ("city", "drape")}
        labels = os.path.relpath(release_dir(env) / doc["labels"]["file"], stage.parent)
        _maker(env, scene_id, "make", "--city", rel["city"], "--drape", rel["drape"], "--labels", labels,
               "--out", str(stage), "--record", str(d / "stage.json"), "--inputs", str(d / "inputs.json"))
    res = _maker(env, scene_id, "verify", "--stage", str(stage), "--record", str(d / "stage.json"))
    rec = read_json(d / "stage.json")
    from ..provenance import stage_identity
    ident = stage_identity(stage, cache_dir=env.store / ".stage_identity_cache")
    st = stage.stat()
    allowance = start_allowance(scene_id)
    write_json(d / "manifest.json", {
        "isaac_stage": str(stage),
        **({"start_allowance": allowance} if allowance else {}),
        MANIFEST_KEY: {"scene": f"{SOURCE}:{scene_id}", "release": dict(RELEASE), "area": doc["area"],
                       "publisher_colliders": PUBLISHER, "overlay": OVERLAY, "capture": doc["capture"],
                       "rule": rec["rule"], "inputs": rec["inputs"], "frame": doc["capture"]["frame"],
                       "stage_sha256": rec["stage"]["sha256"], "stage_identity": ident["stage_sha256"],
                       "composition": rec["check"]["composition"], "colliders": rec["check"]["colliders"],
                       "physics_scenes": rec["check"]["physics_scenes"], "lights": rec["check"]["lights"],
                       # the folder this manifest's paths lie under, whose copy a remote site holds
                       # (scripts/remote/make_site_manifest.py moves them under the site's copy)
                       "relocated_to": f"{release_dir(env)}/"}})
    # the mark of a ready scene (``scenes``), written last
    write_json(d / "prepared.json", {**expected_inputs(scene_id), "start_allowance": allowance, "verified": res,
                                     "inputs_checked": {"files": len(doc["files"]) + 1, "by": "sha256",
                                                        "bytes": sum(p["bytes"] for p in doc["files"].values())
                                                        + doc["labels"]["bytes"]},
                                     "stage_sha256": rec["stage"]["sha256"], "stage_stat": [st.st_size, st.st_mtime_ns],
                                     "stage_identity": ident["stage_sha256"]})
    log(f"{SOURCE}:{scene_id}: checked ({res['prims']} prims, {len(doc['files']) + 1} pinned files); stage identity "
        f"{ident['stage_sha256'][:12]}; manifest {d / 'manifest.json'}")
    return d / "manifest.json"


def site_problems(manifest: dict, site_root: Path) -> List[str]:
    """Why a remote site's copy of a prepared scene is not the pinned one (empty: it is), for its own manifest
    (``scripts/remote/make_site_manifest.py``): ``site_root`` is the site's copy of the store's
    ``vcplus/<release id>/`` folder, its ``_data`` and ``_overlays`` links to the site's copies of the two inputs,
    every pinned file checked there by sha256, with this checkout's pins the ones the stage was made with."""
    scene = manifest.get(MANIFEST_KEY) or {}
    name = str(scene.get("scene") or "")
    if not name.startswith(f"{SOURCE}:"):
        return [f"{name or 'the manifest'} is not a {SOURCE} scene"]
    sid = name.split(":", 1)[1]
    try:
        doc = pins(sid)
    except SceneError as exc:
        return [str(exc)]
    made_with = (scene.get("inputs") or {}).get("pins_sha256")
    if file_sha256(PINS / f"{sid}.json") != made_with:
        return [f"this checkout's pins of {name} are not the ones its stage was made with ({str(made_with)[:12]})"]
    site = SceneEnv(store=Path("/nonexistent"), navverse_data=Path(site_root) / "_data",
                    vcplus_overlays=Path(site_root) / "_overlays")
    return [f"not as pinned under {site_root}: {b}" for b in input_problems(site, doc, full=True)]


def scenes(env: SceneEnv) -> List[Scene]:
    """The pinned scenes: ready (prepared, its stage as checked, made from today's inputs, its files there at their
    sizes), or what is missing."""
    probs = data_problems(env)
    out = []
    for sid in pinned_ids():
        p = list(probs)
        if not p:
            try:
                doc = pins(sid)
            except SceneError as exc:
                p = [str(exc)]
            else:
                p = [f"not as pinned: {b}" for b in input_problems(env, doc, full=False)[:3]] + links_problems(env)
        d = scene_dir(env, sid)
        prep, man, stage = read_json(d / "prepared.json"), d / "manifest.json", stage_path(env, sid)
        stat = [stage.stat().st_size, stage.stat().st_mtime_ns] if stage.is_file() else None
        links = all((release_dir(env) / name).is_symlink() for name in LINKS)
        ready = (not p and prep is not None and man.is_file() and links and prep.get("stage_stat") == stat
                 and all(prep.get(k) == v for k, v in expected_inputs(sid).items())
                 and prep.get("start_allowance") == start_allowance(sid))
        if not p and not ready:
            again = f"./mapnav scenes prepare {SOURCE}:{sid}"
            p = [f"not prepared ({again})" if prep is None else f"changed since its check ({again})"]
        out.append(Scene(name=f"{SOURCE}:{sid}", source=SOURCE, id=sid, kind="outdoor city (NavVerse VC+, MapLadder area)",
                         state="ready" if ready else ("missing" if probs else "needs prepare"),
                         manifest=str(man) if ready else None, problems=p,
                         info={"stage_identity": (prep or {}).get("stage_identity") if ready else None,
                               "start_allowance": start_allowance(sid)}))
    return out


def starts(scene_id: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """A MapLadder area's episodes are the runner's (``./mapnav area draw``): a probe of its scene names its starts."""
    raise SceneError(f"{SOURCE}:{scene_id}: a MapLadder area's episodes are the runner's, never a probe's; give the "
                     "starts (--start x,y,z|auto,yaw)")


def fetch(env: SceneEnv, **kw) -> Dict:
    """Not built: NavVerse's release comes from NavVerse (``./mapnav scenes fetch navverse``), the overlays from
    MapLadder's build of the areas."""
    raise SceneError(f"a fetch of the VC+ areas is not built: NavVerse's release ({RELEASE['archive']}) comes by "
                     "./mapnav scenes fetch navverse into the profile's navverse.data, and MapLadder's overlays "
                     "(area_<CITY>_<n>/ as vcplus_osm_ground.py wrote them) are copied into the profile's "
                     "vcplus.overlays; then ./mapnav scenes prepare checks every file against its pin")
