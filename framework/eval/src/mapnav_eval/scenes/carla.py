"""The CARLA areas converted to Isaac (the transplant): fetched from the transfer bundle, used as it was packed.

The bundle is the private HF dataset a private transfer dataset (not distributed in this release) at a pinned revision. Its scene tars hold paths
relative to ``/`` (``home/desktop1/...``, the tars' member prefix: data, not a path of this machine); here they are
unpacked under the store instead, unchanged:

- the stages compose through relative asset paths only (``area_C.usda`` -> ``area_C_edits.usda`` ->
  ``../../usd_export/Town15/Town15_wrapped.usda`` -> ``Town15.usd``), so no file is rewritten and the stage keeps its
  identity (``mapnav_eval.provenance.stage_identity`` hashes paths relative to the root layer's folder). Area C
  must give the pinned ``8fa50598...``, the identity the paper's records carry (``provenance.stage`` of
  ``data/truth/area_C/gt_graph/band_20m/band_20m.json``; ``loaded_identity`` of
  ``data/truth/area_C/episodes/dev/spawn_precheck_area_C_dev_final.json``), and every prepare checks it. An unpack that
  rewrote files would change that identity, so none does;
- area A composes Town15 from the area C tar (its own tar has no ``usd_export``): both are unpacked into one root;
- the bundle's two links (``carla_ref``) point at absolute ``/home/user/...`` targets that ARE in the tar: they are
  made again as relative links to those targets;
- the area manifest (``transplant_manifest.json``, the harness's ``--area-manifest``) holds absolute paths; the
  prepared copy has every absolute path that exists inside the bundle moved under the store root, nothing else
  changed, and ``mapnav_scene``: what it was prepared from. A scene is ready only when its manifest carries
  ``mapnav_scene`` with the pinned revision.

The source declares in code (``own_sky_lights``, not in any manifest, so no prepared manifest changes for it) the
stage's own sky and sun of area C (``OWN_SKY_LIGHTS``: the ``DistantLight`` "Sun" and ``DomeLight`` "Sky" of the
colleague's ``lighting_C.usda`` under ``/World/Lighting``), which a run under a weather condition switches inactive in
its session layer (``mapnav_eval.sim.weather.compose``, which checks that each is a light of the loaded stage); it is
asked only under a weather rung. Area A's lighting was not read: nothing is declared, so a condition there is refused.
"""
from __future__ import annotations

import json
import os
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional

from ..jsonl import jsonl_lines
from ..provenance import file_sha256
from .base import (MANIFEST_KEY, GpuHold, Scene, SceneEnv, SceneError, Start, check_sums, extract_regular, hf_download,
                   read_json, read_sums, safe_members, write_json)

SOURCE = "carla"
REPO = "UNSET_PRIVATE_SCENE_TRANSFER"
REVISION = "dbbbfd02dd0d5e7bae103bfbef60c1014080a705"
BUNDLE = f"hm3-rtl-transfer@{REVISION[:8]}"
TARS = {   # the bundle's TARS.sha256 at REVISION
    "desktop1_scene.tar": "d05297904cbe44416b18cd9334de54903158322b686b628be73703f70c8f5157",
    "desktop1_scene_A.tar": "b1d4025de48796338b7ae93a56c87767e2f5b04cb675981111c8a94b48dfffce",
}
TRANSPLANT = "home/desktop1/Documents/owner-given/carla/isaac_transplant_0915"   # the tars' member prefix
# The areas' own sky and sun, by area (``own_sky_lights``): area C's lighting layer (lighting_C.usda) was read.
OWN_SKY_LIGHTS = {"area_C": ("/World/Lighting/Sun", "/World/Lighting/Sky")}
AREAS = {
    "area_C": {"tars": ["desktop1_scene.tar"], "manifest": f"{TRANSPLANT}/C/transplant_manifest.json",
               # the area C stage of the paper's records (band_20m.json provenance.stage, 3053 files)
               "stage_sha256": "8fa505984f23f439d69b716315c232ab757637d518e6de0b826913bd8e95bec4",
               "kind": "city area (CARLA Town15, outdoor)"},
    "area_A": {"tars": ["desktop1_scene.tar", "desktop1_scene_A.tar"],
               "manifest": f"{TRANSPLANT}/A/transplant_manifest.json",
               "stage_sha256": None, "kind": "city area (CARLA Town15, outdoor)"},
}


def bundle_dir(env: SceneEnv) -> Path:
    return env.store / SOURCE / BUNDLE


def downloads(env: SceneEnv) -> Path:
    return bundle_dir(env) / "downloads"


def root(env: SceneEnv) -> Path:
    return bundle_dir(env) / "root"


def manifest_path(env: SceneEnv, area: str) -> Path:
    return bundle_dir(env) / "manifests" / f"{area}.json"


def _check_areas(areas) -> List[str]:
    areas = list(areas or AREAS)
    unknown = [a for a in areas if a not in AREAS]
    if unknown:
        raise SceneError(f"unknown CARLA area {unknown[0]!r} (known: {', '.join(AREAS)})")
    return areas


def _sidecars(tar: str) -> List[str]:
    stem = tar[:-4]
    return [f"{stem}.sha256", f"{stem}.links"]


def fetch(env: SceneEnv, areas: Optional[List[str]] = None, log=print) -> Dict:
    """The tars of ``areas`` (default: all) and their file and link lists, from the pinned revision, with
    ``env.hf_token``; each tar must have its pinned sha256. A tar already here with that sha256 is not fetched
    again."""
    tars = sorted({t for a in _check_areas(areas) for t in AREAS[a]["tars"]})
    dl = downloads(env)
    got = {}
    for name in ["TARS.sha256", "README.md"] + [s for t in tars for s in _sidecars(t)]:
        hf_download(REPO, name, dl / name, revision=REVISION, token=env.hf_token, endpoint=env.hf_endpoint)
    listed = read_sums(dl / "TARS.sha256")
    for t in tars:
        if listed.get(t) != TARS[t]:
            raise SceneError(f"refused: the bundle's TARS.sha256 gives {t} {str(listed.get(t))[:12]}, the pin is "
                             f"{TARS[t][:12]}")
        dest = dl / t
        if dest.is_file() and file_sha256(dest) == TARS[t]:
            got[t] = "already here"
            continue
        t0 = time.time()
        log(f"fetching {REPO}/{t} ...")
        hf_download(REPO, t, dest, revision=REVISION, token=env.hf_token, sha256=TARS[t], endpoint=env.hf_endpoint)
        got[t] = f"fetched in {time.time() - t0:.0f} s"
    return {"repo": REPO, "revision": REVISION, "tars": got}


def _links(env: SceneEnv, tar: str) -> List[tuple]:
    out = []
    for line in (downloads(env) / _sidecars(tar)[1]).read_text().splitlines():
        if " -> " in line:
            src, dst = line.split(" -> ", 1)
            out.append((src.strip(), dst.strip()))
    return out


def unpack(env: SceneEnv, areas: Optional[List[str]] = None, rehash: bool = False, log=print) -> Dict:
    """The fetched tars unpacked under ``root(env)``: every file checked against the bundle's own list, the links made
    again as relative links. A tar already unpacked from the same sha256 is only re-checked (sizes; every byte with
    ``rehash``)."""
    tars = sorted({t for a in _check_areas(areas) for t in AREAS[a]["tars"]})
    rec_path = bundle_dir(env) / "unpack.json"
    rec = read_json(rec_path) or {"tars": {}}
    r = root(env)
    for t in tars:
        src = downloads(env) / t
        if not src.is_file():
            raise SceneError(f"{t} is not fetched (./mapnav scenes fetch carla)")
        sums = read_sums(downloads(env) / _sidecars(t)[0])
        done = rec["tars"].get(t)
        if done and done.get("sha256") == TARS[t]:
            bad = check_sums(r, sums, sizes_only=None if rehash else done.get("sizes", {}))
            if not bad:
                continue
            log(f"{t}: unpacked files changed ({bad[:2]}): unpacking again")
        if file_sha256(src) != TARS[t]:
            raise SceneError(f"refused: {src} is not the pinned {t}")
        t0 = time.time()
        log(f"unpacking {t} ...")
        with tarfile.open(src) as tf:
            mem = safe_members(tf)
            res = extract_regular(tf, mem, r)
            sizes = {m.name: m.size for m in mem if m.isfile()}
        bad = check_sums(r, sums)
        if bad:
            raise SceneError(f"refused: {t} unpacked differs from its file list: {bad[:3]}")
        made = []
        for src_rel, dst in _links(env, t):
            if src_rel not in res["skipped"]:
                continue
            target = r / dst.lstrip("/") if dst.startswith("/") else (r / src_rel).parent / dst
            link = r / src_rel
            if not target.exists():
                made.append(f"{src_rel}: target {dst} is not in the bundle (not made)")
                continue
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(os.path.relpath(target, link.parent), link)
            made.append(f"{src_rel} -> {os.path.relpath(target, link.parent)}")
        rec["tars"][t] = {"sha256": TARS[t], "files": len(sums), "sizes": sizes, "links": made,
                          "unpack_s": round(time.time() - t0, 1)}
        write_json(rec_path, rec)
    return {"root": str(r), "tars": {t: {k: v for k, v in rec["tars"][t].items() if k != "sizes"} for t in tars}}


def _relocate(value, r: Path, moved: List[str]):
    """Every absolute path string that exists inside the unpacked bundle, moved under ``r``."""
    if isinstance(value, dict):
        return {k: _relocate(v, r, moved) for k, v in value.items()}
    if isinstance(value, list):
        return [_relocate(v, r, moved) for v in value]
    if isinstance(value, str) and value.startswith("/") and (r / value.lstrip("/")).exists():
        moved.append(value)
        return str(r / value.lstrip("/"))
    return value


def prepare(area: str, env: SceneEnv, *, force: bool = False, gpu_hold: Optional[GpuHold] = None,
            log=print) -> Path:
    """The area's manifest for this machine: the bundle's own manifest with its paths moved under the store, after
    the stage's closure is checked to lie inside the bundle and its identity against the pin (area C). ``force``
    re-checks every unpacked byte. CPU only: ``gpu_hold`` is not used."""
    if area not in AREAS:
        raise SceneError(f"unknown CARLA area {area!r} (known: {', '.join(AREAS)})")
    spec = AREAS[area]
    unpack(env, [area], rehash=force, log=log)
    r = root(env)
    src = r / spec["manifest"]
    man = read_json(src)
    if not man or "isaac_stage" not in man:
        raise SceneError(f"refused: {src} is not an area manifest")
    moved: List[str] = []
    local = _relocate(man, r, moved)
    stage = Path(local["isaac_stage"])
    if not stage.is_file() or not stage.resolve().is_relative_to(r.resolve()):
        raise SceneError(f"refused: the manifest's stage {man['isaac_stage']} is not in the bundle")
    from ..provenance import stage_files, stage_identity
    files, unresolved = stage_files(stage)
    outside = [str(f) for f in files if not Path(f).is_relative_to(r.resolve())]
    if outside:
        raise SceneError(f"refused: the stage composes files outside the bundle: {outside[:3]}")
    ident = stage_identity(stage, cache_dir=env.store / ".stage_identity_cache")
    if spec["stage_sha256"] and ident["stage_sha256"] != spec["stage_sha256"]:
        raise SceneError(f"refused: {area}'s stage identity is {ident['stage_sha256'][:12]}, the pin is "
                         f"{spec['stage_sha256'][:12]}")
    local[MANIFEST_KEY] = {
        "scene": f"{SOURCE}:{area}", "bundle": {"repo": REPO, "revision": REVISION, "tars": spec["tars"]},
        "source_manifest": spec["manifest"], "source_manifest_sha256": file_sha256(src),
        "relocated_from": "/", "relocated_to": str(r) + "/", "relocated_paths": moved,
        "stage_sha256": ident["stage_sha256"], "stage_pinned": bool(spec["stage_sha256"]),
        "stage_files": ident["files"], "unresolved_assets": unresolved[:20]}
    write_json(manifest_path(env, area), local)
    log(f"{SOURCE}:{area}: stage {ident['stage_sha256'][:12]} ({ident['files']} files"
        f"{', pinned' if spec['stage_sha256'] else ', no pin'}); manifest {manifest_path(env, area)}")
    return manifest_path(env, area)


def own_sky_lights(area: str) -> tuple:
    """The prims of the area's own sky and sun (``OWN_SKY_LIGHTS``), which a weather condition switches inactive;
    () for an area that declares none (a condition there is refused if its stage has a dome or distant light)."""
    return tuple(OWN_SKY_LIGHTS.get(area, ()))


def starts(area: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """The first ``k`` dev episode starts of the area from the repository's truth (``env.repo``), as
    (x, y, None, yaw_deg): the height is left to the harness's spawn rule, as in the area's own runs."""
    if area not in AREAS:
        raise SceneError(f"unknown CARLA area {area!r} (known: {', '.join(AREAS)})")
    if env.repo is None:
        raise SceneError("the CARLA starts come from the repository's truth: repo is not set in the scene environment")
    f = env.repo / "data" / "truth" / area / "episodes" / "dev" / "episodes.jsonl"
    if not f.is_file():
        raise SceneError(f"no episodes for {area} in this repository ({f}): give the starts")
    rows = [json.loads(ln) for ln in jsonl_lines(f.read_text()) if ln.strip()]
    return [(float(r["start"]["x"]), float(r["start"]["y"]), None, float(r["start"]["yaw_deg"])) for r in rows[:k]]


def scenes(env: SceneEnv) -> List[Scene]:
    out = []
    unpacked = (read_json(bundle_dir(env) / "unpack.json") or {}).get("tars", {})
    for area, spec in AREAS.items():
        problems = []
        missing_tars = [t for t in spec["tars"] if not (downloads(env) / t).is_file()]
        if missing_tars:
            problems.append(f"not fetched: {', '.join(missing_tars)} (./mapnav scenes fetch carla, with the HF token "
                            f"in HF_TOKEN for the private repo {REPO})")
        elif any(unpacked.get(t, {}).get("sha256") != TARS[t] for t in spec["tars"]):
            problems.append(f"fetched, not unpacked (./mapnav scenes prepare {SOURCE}:{area})")
        m = manifest_path(env, area)
        rec = read_json(m) or {}
        ready = (not problems and m.is_file() and Path(rec.get("isaac_stage", "")).is_file()
                 and rec.get(MANIFEST_KEY, {}).get("bundle", {}).get("revision") == REVISION)
        if not problems and not ready:
            problems.append(f"not prepared (./mapnav scenes prepare {SOURCE}:{area})")
        out.append(Scene(name=f"{SOURCE}:{area}", source=SOURCE, id=area, kind=spec["kind"],
                         state="ready" if ready else ("missing" if missing_tars else "fetched"),
                         manifest=str(m) if ready else None, problems=problems,
                         info={"stage_sha256_pin": spec["stage_sha256"], "tars": spec["tars"]}))
    return out
