"""GRScenes-100's scenes (InternRobotics/GRScenes): the publisher's navigation stage as published, each of its files
pinned by sha256, in one layer of ours that puts it in metres (owner decision O90).

A scene is ``grscenes:<kind>_<id>``: the kind (``home`` or ``commercial``, ``KINDS``) and GRScenes-100's own scene
id, e.g. ``grscenes:home_MV7J6NIKTKJZ2AABAAAAAEI8``. Its inputs are the publisher's files at ``RELEASE``'s revision as
the release unpacks under this machine's ``grscenes_data`` (the machine profile's ``grscenes.data``): the scene's
navigation stage (``<kind>_scenes/scenes/<id>_usd/start_result_navigation.usd``), its ``metadata.json``, every file
metadata.json lists (its models and their materials) that the release holds and every MDL module those materials
import from beside them, each by its path under the release root once links are followed (a file metadata.json lists
and the release does not hold is named in the pins, ``listed_not_released``). ``grscenes_pins/<kind>_<id>.json`` pins
each by sha256 and bytes, with the release's own CRC-32 (every pin was checked against the release's central
directory at the revision when it was made); a scene without pins is not offered, and every prepare checks every
input against its pin first. The pins name each file as it is; the stage reaches most of them through the release's
own links (a scene folder's ``models`` and ``Materials``, each model's ``Materials``), which no pin covers. So
``grscenes_reached/<kind>_<id>.json``, committed, is the golden of what the stage reaches: its layers and the assets
its attributes name, each as the stage names it (relative to the stage's folder), and the asset paths the publisher's
stage names that its release does not hold (``unpublished``, as written, with how many values name each). Every
prepare, the listing and a remote site's check find each layer and asset, through the links, to be a pinned file
(``reach_problems``, no pxr), and the composed stage is checked to reach exactly these and every pinned layer, and to
name no other file that is not there (``grscenes_stage.reach_problems``).

The navigation stage is already finished for navigation by the publisher's own rules (``PUBLISHER``: InternUtopia's
``process_scene_for_navigation``, MIT): a static triangle-mesh collider over every model's meshes (only the stage's
sky sphere has none), the joints deactivated, every door but the main entrance deactivated (frame and leaf), one
physics scene; the lights are the stage's. Of ours there is one layer (``grscenes_stage.py``, its ``RULE``): the
stage referenced unchanged, scaled by its own metersPerUnit (USD's 0.01, as it authors none) in a layer of metres,
its one physics scene kept, nothing added. So the world frame is the publisher's, in metres. The renderer gets the MDL
search path the publisher's README asks for (``mdl_search_path``: the release's Materials folder, named in the
manifest's ``mdl_search_paths``; the Isaac backend starts its renderer with it). The manifest also declares how long
the scene's server may take to become ready (``start_allowance``: ``START_ALLOWANCE`` of its kind, a home's 600 s, a
commercial scene's 700 s),
which the runner waits when it is longer than its own SERVER_READY_TIMEOUT_S. Two differences from
the ground-truth walk graph of the area that uses a scene stay as the publisher made them and are the owner's to
decide (O90): the main entrance stays closed where a walk graph passes it, and a door the publisher deactivated is
open where no walk graph passes.

The store (``SceneEnv.store``)::

    grscenes/<revision[:8]>/_data                       a link to this machine's GRScenes data: the layer reaches the
                                                        publisher's files through it, relative to itself
    grscenes/<revision[:8]>/<scene>/stage/stage.usd     the layer of ours, alone in its folder
    grscenes/<revision[:8]>/<scene>/stage.json          its record (``grscenes_stage.py make``)
    grscenes/<revision[:8]>/<scene>/prepared.json       the inputs checked, the stage checked from disk
    grscenes/<revision[:8]>/<scene>/manifest.json       the area manifest the server reads (``isaac_stage``)

A run's stage identity (``provenance.stage_identity``) of a ``.usd`` layer, which it does not open, hashes the folder
that holds it: the layer alone, whose bytes name no path of this machine and no time and carry the pins' sha256. Two
machines that prepare a scene from the same inputs therefore record the same identity (the limit written in
``navverse.py`` does not apply), and the identity changes with any pinned file. The manifest's absolute paths
(``isaac_stage``, ``mdl_search_paths``) are this machine's and enter no identity; a remote site's own manifest moves
them under its copy of ``grscenes/<revision[:8]>/`` (``scripts/remote/make_site_manifest.py``, which first checks the
site's copy of the release against the pins and, through the copy's links, against the golden of what the stage
reaches: ``site_problems``). Since the hashed closure is the layer's folder, a run's loaded identity lists the
publisher's layers as composed outside it (``used_layers_outside_closure``, a record): the pins and the golden of what
the stage reaches, checked at every prepare, hold them. Everything here runs on the CPU, in any Python with pxr
(``grscenes_usd_python``); Isaac Sim first opens the stage in a run.

Licences: GRScenes-100's data CC BY-NC-SA 4.0 (non-commercial, share alike: its files and captures stay out of any
release that does not carry that licence); InternUtopia's code MIT (none of it is copied or run here).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..root import resource
from ..jsonl import jsonl_lines
from ..provenance import file_sha256
from .base import MANIFEST_KEY, GpuHold, Scene, SceneEnv, SceneError, Start, child_environment, read_json, write_json
from .grscenes_stage import LAYER_EXTS, RULE

SOURCE = "grscenes"
RELEASE = {"repo": "InternRobotics/GRScenes", "revision": "4760b9031881c985e3582075cb2d8dbde1530a68",
           "license": "CC BY-NC-SA 4.0",
           # the release's archives of the scenes (their Git LFS sha256 at the revision), whose central directories
           # every pin was checked against (size and CRC-32)
           "archives": {"home": {"scenes/GRScenes-100/home_scenes.z01":
                                 "72751592d02d2cb83965e50db2ec2a75f007537d77da0be19a8058648865b438",
                                 "scenes/GRScenes-100/home_scenes.z02":
                                 "6ff8b9e5b4d8235fc30747febdb7c33e859439a0b947338d2643c1509e36a86b",
                                 "scenes/GRScenes-100/home_scenes.zip":
                                 "6b53beca3aade98fc5679d7a520741b15738bdab46afebae5cb9a2def0eef9fb"},
                        "commercial": {"scenes/GRScenes-100/commercial_scenes.zip":
                                       "853f8d7fcb67d0db0f97c6c4a486d558220babb4b57f9f614295c362663e5205"}}}
# Who finished the navigation stage, and by which rules (read from the script; its commit was not obtainable on
# 2026-11-03, so the file is named by its sha256 as fetched from the repository's main branch that day).
PUBLISHER = {"by": "InternUtopia (github.com/InternRobotics/InternUtopia), MIT",
             "script": "toolkits/grscenes_scripts/preprocess.py", "function": "process_scene_for_navigation",
             "script_sha256": "4cdbba5e63ceab9ce6550049e2eded5848da946fd9697f2f91147eba2c99e3d8",
             "rules": ["each model's Instance prim a static collider, approximation 'none' (a triangle mesh), with "
                       "PhysX mesh-merge collision over its leaf meshes",
                       "every model of the category 'door' whose customData lacks is_main_door deactivated",
                       "every other model's joints deactivated",
                       "one physics scene, /Root/physicsScene (broadphase MBP, GPU dynamics off)",
                       "a class label on every model; lights untouched"],
             "settings": "its own runner sets /physics/cooking/ujitsoCollisionCooking false; the harness keeps Kit's "
                         "default (true), with which the colliders answer the point's queries (H2, 2026-11-03)"}
KINDS = {"home": "home_scenes", "commercial": "commercial_scenes"}    # a scene's kind -> its folder in the release
STAGE = "start_result_navigation.usd"                                  # the publisher's navigation stage of a scene
PINS = resource("mapnav_eval.scenes", "grscenes_pins")
PINS_SCHEMA = "mapnav.grscenes_pins/1"
REACHED = resource("mapnav_eval.scenes", "grscenes_reached")   # each pinned scene's golden of what its stage reaches
REACHED_SCHEMA = "mapnav.grscenes_reached/1"
MAKER = resource("mapnav_eval.scenes", "grscenes_stage.py")
CHECK_TIMEOUT_S = 1800.0          # a guard, not a measurement (H2's make and check take under 10 s)
# How long the simulator server of a scene of each kind may take to become ready, and where the number comes from:
# the manifest's ``start_allowance``, which the runner waits for when it is longer than its SERVER_READY_TIMEOUT_S
# (docs/DECISIONS.md, "Pending review"). A kind not listed declares none.
START_ALLOWANCE = {
    "home": {
        "server_ready_s": 600.0,
        "source": "area H2's home (home_MV7J6NIKTKJZ2AABAAAAAEI8) became ready in 260-412 s on desktop1's RTX 4090 "
                  "(3 Nov 2026; the longer ones under other jobs' load): its stage opened in 82-164 s, then its "
                  "physics start (the colliders' cooking) took 167-240 s, with Kit's and the publisher's cooking "
                  "settings alike; 600 s is about 1.5 times the slowest"},
    "commercial": {
        "server_ready_s": 700.0,
        "source": "area I13's hospital (commercial_MWF4WLIKTIFZIAABAAAAABY8) became ready in 335 s and 458 s on "
                  "desktop1's RTX 4090 (3 Nov 2026; the longer one beside another user's job holding the GPU at 100 %): "
                  "its stage opened in 106 s and 148 s, and the rest of its start took 224 s and 299 s; 700 s is "
                  "about 1.5 times the slowest"}}


def rule() -> str:
    """The rule's version, as the maker names it (its one home)."""
    return RULE


def data_root(env: SceneEnv) -> Optional[Path]:
    return env.grscenes_data


def start_allowance(scene_id: str) -> Optional[Dict]:
    """The start allowance of a scene's kind (``START_ALLOWANCE``), which its manifest declares; None: none."""
    allowance = START_ALLOWANCE.get(split_id(scene_id)[0])
    return dict(allowance) if allowance else None


def split_id(scene_id: str) -> Tuple[str, str]:
    """``home_MV7J...`` -> ("home", "MV7J..."): its kind and GRScenes-100's own id."""
    kind, sep, gid = str(scene_id).partition("_")
    if not sep or kind not in KINDS or not gid:
        raise SceneError(f"a GRScenes scene id is <kind>_<GRScenes id> with kind one of {', '.join(KINDS)}; "
                         f"got {scene_id!r}")
    return kind, gid


def scene_rel(scene_id: str) -> str:
    """The scene's folder in the release, relative to its root."""
    kind, gid = split_id(scene_id)
    return f"{KINDS[kind]}/scenes/{gid}_usd"


def pinned_ids() -> List[str]:
    return sorted(p.stem for p in PINS.glob("*.json"))


def pins(scene_id: str) -> dict:
    """The scene's pins, checked for their form."""
    split_id(scene_id)
    path = PINS / f"{scene_id}.json"
    doc = read_json(path)
    if doc is None:
        raise SceneError(f"{SOURCE}:{scene_id} has no pins in this checkout ({path.name}; pinned: "
                         f"{', '.join(pinned_ids()) or 'none'})")
    stage = f"{scene_rel(scene_id)}/{STAGE}"
    if (doc.get("schema") != PINS_SCHEMA or doc.get("scene") != scene_id or doc.get("stage") != stage
            or (doc.get("release") or {}).get("revision") != RELEASE["revision"] or stage not in doc.get("files", {})):
        raise SceneError(f"{path.name} is not the pins of {SOURCE}:{scene_id} at revision {RELEASE['revision'][:8]}")
    return doc


def reached(scene_id: str) -> Dict:
    """The golden of what the scene's stage reaches (``grscenes_reached/<scene>.json``), checked for its form: its
    layers and the assets its attributes name, each as the stage names it, as paths relative to the release root, and
    the asset paths, as written, that the publisher's stage names and its release does not hold (``unpublished``, with
    how many values name each; {} when it names none)."""
    path = REACHED / f"{scene_id}.json"
    doc = read_json(path)
    if doc is None:
        raise SceneError(f"{SOURCE}:{scene_id} has no golden of what its stage reaches in this checkout "
                         f"({REACHED.name}/{path.name}: the record of a stage made from a checked copy lists it, "
                         "check.reached)")
    base = os.path.dirname(pins(scene_id)["stage"])
    lists = [doc.get(kind) for kind in ("layers", "assets")]
    unpublished = doc.get("unpublished", {})
    if (doc.get("schema") != REACHED_SCHEMA or doc.get("scene") != scene_id or doc.get("relative_to") != base
            or not all(isinstance(x, list) for x in lists) or not lists[0]
            or any(not isinstance(p, str) or p.startswith("/") or ".." in p.split("/") for x in lists for p in x)
            or not isinstance(unpublished, dict)
            or any(not isinstance(p, str) or not p or type(n) is not int or n < 1 for p, n in unpublished.items())):
        raise SceneError(f"{path.name} is not the golden of what the stage of {SOURCE}:{scene_id} reaches")
    return {**{kind: [f"{base}/{p}" for p in x] for kind, x in zip(("layers", "assets"), lists)},
            "unpublished": dict(unpublished)}


def reach_problems(data: Path, doc: dict, golden: Dict) -> List[str]:
    """Where the stage would not reach the pinned files under ``data`` (first 20): each layer and asset of the golden,
    as the stage names it, must lead through the release's links to a pinned file, and the layers together to every
    pinned layer. A link left as a file, or not copied, leaves the files behind it unreached. (The golden's
    ``unpublished`` names no file: the maker checks it on the composed stage.)"""
    bad, hit, real_data = [], set(), os.path.realpath(data)
    for named in golden["layers"] + golden["assets"]:
        p = data / named
        if not p.is_file():
            bad.append(f"unreached {named}")
        else:
            rel = os.path.relpath(os.path.realpath(p), real_data)
            if rel in doc["files"]:
                hit.add(rel)
            else:
                bad.append(f"{named} leads to {rel}, not a pinned file")
        if len(bad) >= 20:
            return bad
    if not bad:
        lost = [rel for rel in sorted(doc["files"]) if rel.endswith(LAYER_EXTS) and rel not in hit]
        bad += [f"no layer of the golden reaches {rel}" for rel in lost[:20]]
    return bad


def release_dir(env: SceneEnv) -> Path:
    return env.store / SOURCE / RELEASE["revision"][:8]


def scene_dir(env: SceneEnv, scene_id: str) -> Path:
    return release_dir(env) / scene_id


def stage_path(env: SceneEnv, scene_id: str) -> Path:
    return scene_dir(env, scene_id) / "stage" / "stage.usd"


def mdl_search_path(env: SceneEnv, scene_id: str) -> Path:
    """The release's Materials folder of the scene's kind, through the store's link: the MDL search path the
    publisher's README asks for (its ``MDL_SYSTEM_PATH``), since the models' materials import modules that live only
    there (``::KooPbr``, ``::KooPbr_maps``). The manifest names it (``mdl_search_paths``) and the Isaac backend starts
    its renderer with it; without it 114 of H2's material files fail to compile."""
    return release_dir(env) / "_data" / KINDS[split_id(scene_id)[0]] / "Materials"


def data_problems(data: Optional[Path]) -> List[str]:
    if data is None:
        return ["no GRScenes data: grscenes_data is not set (the machine profile's grscenes.data: the folder holding "
                f"{' and '.join(KINDS.values())} as {RELEASE['repo']} at {RELEASE['revision'][:8]} unpacks)"]
    if not any((data / folder).is_dir() for folder in KINDS.values()):
        return [f"{data} holds neither {' nor '.join(KINDS.values())} (not GRScenes-100's release)"]
    return []


def catalog_problems(env: SceneEnv) -> List[str]:
    """Why this source lists no scene on this machine (empty: its data is set)."""
    return data_problems(data_root(env))


def input_problems(data: Path, doc: dict, *, full: bool) -> List[str]:
    """The pinned files that are missing or differ under ``data`` (first 20): by bytes, and with ``full`` by sha256."""
    bad = []
    for rel, pin in sorted(doc["files"].items()):
        p = data / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif p.stat().st_size != pin["bytes"]:
            bad.append(f"size differs {rel}")
        elif full and file_sha256(p) != pin["sha256"]:
            bad.append(f"sha256 differs {rel}")
        if len(bad) >= 20:
            break
    return bad


def ensure_link(env: SceneEnv, data: Path) -> Path:
    """The store's ``_data`` link to this machine's GRScenes data (the layer's asset path goes through it)."""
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
    maker's sha256 (``grscenes_stage.LAYER_INPUTS``): an edit of the maker that changes no layer makes the same
    bytes again, so the stage identity stays."""
    doc = pins(scene_id)
    return {"scene": f"{SOURCE}:{scene_id}", "repo": RELEASE["repo"], "revision": RELEASE["revision"],
            "pins_sha256": file_sha256(PINS / f"{scene_id}.json"), "source_sha256": doc["files"][doc["stage"]]["sha256"],
            "reached_sha256": file_sha256(REACHED / f"{scene_id}.json"), "rule": rule(),
            "maker_sha256": file_sha256(MAKER)}


def _stale(env: SceneEnv, scene_id: str) -> List[str]:
    """Why the stage in the store is not usable as it is (empty: usable once checked)."""
    rec = read_json(scene_dir(env, scene_id) / "stage.json")
    if rec is None or not stage_path(env, scene_id).is_file():
        return ["not made"]
    exp, got = expected_inputs(scene_id), {**(rec.get("inputs") or {}), "rule": rec.get("rule")}
    return [f"{k}: made with {str(got.get(k))[:12]}, now {str(exp[k])[:12]}" for k in exp if got.get(k) != exp[k]]


def _maker(env: SceneEnv, scene_id: str, *args) -> Dict:
    """``grscenes_stage.py`` in the Python with pxr: its last JSON line, refused on a failure."""
    py = env.grscenes_usd_python
    if not py:
        raise SceneError("no Python with pxr for the GRScenes stage: grscenes_usd_python is not set (the machine "
                         "profile's grscenes.usd_python)")
    d = scene_dir(env, scene_id)
    try:
        p = subprocess.run([py, "-I", "-B", str(MAKER), *args, "--data", str(release_dir(env) / "_data"),
                            "--pins", str(PINS / f"{scene_id}.json"), "--reached", str(REACHED / f"{scene_id}.json")],
                           capture_output=True, text=True, cwd=str(d),
                           timeout=CHECK_TIMEOUT_S, env=child_environment())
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
    doc, golden = pins(scene_id), reached(scene_id)
    bad = input_problems(data, doc, full=True) or reach_problems(data, doc, golden)
    if bad:
        raise SceneError(f"refused: {SOURCE}:{scene_id}'s files under {data} are not as pinned: {bad[:5]}")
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
    write_json(d / "manifest.json", {
        "isaac_stage": str(stage),
        "mdl_search_paths": [str(mdl_search_path(env, scene_id))],
        **({"start_allowance": allowance} if allowance else {}),
        MANIFEST_KEY: {"scene": f"{SOURCE}:{scene_id}",
                       "release": {k: RELEASE[k] for k in ("repo", "revision", "license")},
                       "publisher_finish": PUBLISHER, "rule": rec["rule"], "inputs": rec["inputs"],
                       "frame": rec["frame"], "stage_sha256": rec["stage"]["sha256"],
                       "stage_identity": ident["stage_sha256"], "composition": rec["check"]["composition"],
                       "colliders": rec["check"]["colliders"], "physics_scenes": rec["check"]["physics_scenes"],
                       "lights": rec["check"]["lights"],
                       # what the publisher's stage names and its release does not hold (the golden's, as checked)
                       "unpublished": golden["unpublished"],
                       # the folder this manifest's paths lie under, whose copy a remote site holds
                       # (scripts/remote/make_site_manifest.py moves them under the site's copy)
                       "relocated_to": f"{release_dir(env)}/"}})
    # the mark of a ready scene (``scenes``), written last
    write_json(d / "prepared.json", {**expected_inputs(scene_id), "start_allowance": allowance, "verified": res,
                                     "inputs_checked": {"files": len(doc["files"]), "by": "sha256",
                                                        "bytes": sum(p["bytes"] for p in doc["files"].values()),
                                                        "layers_reached": len(golden["layers"]),
                                                        "assets_reached": len(golden["assets"]),
                                                        "unpublished_values": sum(golden["unpublished"].values())},
                                     "stage_sha256": rec["stage"]["sha256"], "stage_stat": [st.st_size, st.st_mtime_ns],
                                     "stage_identity": ident["stage_sha256"]})
    log(f"{SOURCE}:{scene_id}: checked ({res['prims']} prims, {len(doc['files'])} pinned files); stage identity "
        f"{ident['stage_sha256'][:12]}; manifest {d / 'manifest.json'}")
    return d / "manifest.json"


def site_problems(manifest: dict, site_root: Path) -> List[str]:
    """Why a remote site's copy of a prepared scene is not the pinned one (empty: it is), for its own manifest
    (``scripts/remote/make_site_manifest.py``): ``site_root`` is the site's copy of the store's ``grscenes/<revision>/``
    folder, its ``_data`` the site's copy of the release, every pinned file checked by sha256, with this checkout's
    pins the ones the stage was made with. A site that never prepares is checked here, so its stage identity (the layer
    alone) still stands for these files."""
    scene = manifest.get(MANIFEST_KEY) or {}
    name = str(scene.get("scene") or "")
    if not name.startswith(f"{SOURCE}:"):
        return [f"{name or 'the manifest'} is not a {SOURCE} scene"]
    sid = name.split(":", 1)[1]
    try:
        doc, golden = pins(sid), reached(sid)
    except SceneError as exc:
        return [str(exc)]
    made_with = (scene.get("inputs") or {}).get("pins_sha256")
    if file_sha256(PINS / f"{sid}.json") != made_with:
        return [f"this checkout's pins of {name} are not the ones its stage was made with ({str(made_with)[:12]})"]
    checked_with = (scene.get("inputs") or {}).get("reached_sha256")
    if file_sha256(REACHED / f"{sid}.json") != checked_with:
        return [f"this checkout's golden of what the stage of {name} reaches is not the one it was checked with "
                f"({str(checked_with)[:12]})"]
    data = Path(site_root) / "_data"
    bad = input_problems(data, doc, full=True) or reach_problems(data, doc, golden)
    return [f"not as pinned under {data}: {b}" for b in bad]


def scenes(env: SceneEnv) -> List[Scene]:
    """The pinned scenes: ready (prepared, its stage as checked, made from today's inputs, its files there at their
    sizes), or what is missing."""
    data = data_root(env)
    probs = data_problems(data)
    out = []
    for sid in pinned_ids():
        kind, _ = split_id(sid)
        p = list(probs)
        if not p:
            try:
                doc, golden = pins(sid), reached(sid)
            except SceneError as exc:
                p = [str(exc)]
            else:
                bad = input_problems(data, doc, full=False) or reach_problems(data, doc, golden)
                p = [f"not as pinned: {b}" for b in bad[:3]]
        link = release_dir(env) / "_data"           # the layer reaches the data through it
        if not p and link.is_symlink() and os.path.realpath(link) != os.path.realpath(data):
            p = [f"the store's {link} leads to {os.path.realpath(link)}, not to this machine's data {data} (remove "
                 f"the link, then ./mapnav scenes prepare {SOURCE}:{sid})"]
        d = scene_dir(env, sid)
        prep, man, stage = read_json(d / "prepared.json"), d / "manifest.json", stage_path(env, sid)
        stat = [stage.stat().st_size, stage.stat().st_mtime_ns] if stage.is_file() else None
        ready = (not p and prep is not None and man.is_file() and link.is_symlink() and prep.get("stage_stat") == stat
                 and all(prep.get(k) == v for k, v in expected_inputs(sid).items())
                 and prep.get("start_allowance") == start_allowance(sid))
        if not p and not ready:
            again = f"./mapnav scenes prepare {SOURCE}:{sid}"
            p = [f"not prepared ({again})" if prep is None else f"changed since its check ({again})"]
        out.append(Scene(name=f"{SOURCE}:{sid}", source=SOURCE, id=sid, kind=f"{kind} (GRScenes-100, indoor)",
                         state="ready" if ready else ("missing" if probs else "needs prepare"),
                         manifest=str(man) if ready else None, problems=p,
                         info={"stage_identity": (prep or {}).get("stage_identity") if ready else None,
                               "start_allowance": start_allowance(sid)}))
    return out


def starts(scene_id: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """GRScenes-100 ships no episodes: a probe of one of its scenes names its starts."""
    raise SceneError(f"{SOURCE}:{scene_id}: GRScenes-100 ships no episodes; give the starts (--start x,y,z|auto,yaw)")


def fetch(env: SceneEnv, **kw) -> Dict:
    """Not built: the release comes as split zip archives (``RELEASE['archives']``), about 51 GB for the homes."""
    raise SceneError(f"a fetch of GRScenes is not built: get {RELEASE['repo']} at {RELEASE['revision'][:8]} "
                     f"({', '.join(RELEASE['archives']['home'])} for the homes, about 51 GB), unpack it under the "
                     "profile's grscenes.data, then ./mapnav scenes prepare checks every file against its pin")
