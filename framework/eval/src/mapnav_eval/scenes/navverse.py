"""NavVerse's scenes: from NavVerse's own release, built by NavVerse's own loader, saved for the harness.

NavVerse finishes a scene in memory at every load (collision set up for the scene type, a walkable surface built for
the cities, ground alignment, its sky); ``navverse_export.py`` runs those steps with NavVerse's code, unchanged, in
NavVerse's environment, and saves the result as one stage file whose asset paths go through the store's ``_data``
link to the local NavVerse data. Each export is checked from disk with plain USD (its composed scene must be the one
NavVerse built), and the same inputs give the same bytes, so an export made on one machine can be checked and used
on another (``pack`` / ``unpack``).

``navverse_export.py`` is kept byte-identical (sha256 ``7fd45356e95831e2...``): its sha256 is an input of every export
(``expected_inputs``), so any edit, a comment included, makes every export stale and ``prepare`` rebuilds each one on
the GPU; its record schema string also stays as it was written (``verify`` compares it).

Inputs, from the ``SceneEnv`` (the runner fills them from the machine profile's ``navverse`` object):
- ``navverse_data``: the extracted release (NavVerse's SCENE_FOLDER);
- ``navverse_repo``: a NavVerse-Benchmark checkout at ``COMMIT`` (its loader is imported, never copied);
- ``navverse_python``: NavVerse's env (Isaac Lab, Isaac Sim 5.1);
- ``usd_python``: any Python with ``pxr`` for the check from disk (default: ``navverse_python``, which has usd-core).

Known limit (not fixed here): the harness's stage identity of a NavVerse scene depends on the machine.
``provenance.stage_identity`` lets a binary layer (``stage.usdc``) stand for its whole folder, and the scene folder
also holds ``export.json``, ``export.log``, ``prepared.json`` (with the stage's mtime) and ``manifest.json`` (with this
machine's store path). So the identity a run records for a NavVerse scene differs between machines and after a
re-prepare, and such runs never pair across machines. A folder holding the stage alone would fix it; the layout stays
as it is until the owner decides, since changing it moves every export.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from ..jsonl import jsonl_lines
from ..provenance import file_sha256
from ..root import resource
from .base import (MANIFEST_KEY, GpuHold, Scene, SceneEnv, SceneError, Start, child_environment, hf_download,
                   pack_bundle, read_json, read_sums, run_held, unpack_bundle, write_json)

SOURCE = "navverse"
COMMIT = "8b89bfee4f6d55de6e8e767516313b8c8941098b"     # the NavVerse loader the exports were checked against
RELEASE = {"id": "navverse_v1_july23", "marker": "NAVVERSE_DATA_RELEASE_july23.json",
           "archive": "navverse_v1_july23.tar.gz",
           "sha256": "902fcca6009f7a6c6099473dc5516adbdeaa32cd834950c912a9f340d427ce24"}
FAMILIES = {"grCommercial": "indoor (GRScenes commercial)", "vcp": "outdoor city (VC+)",
            "innout": "indoor-to-outdoor (VC+ city with a store)"}
EXPORTER = resource("mapnav_eval.scenes", "navverse_export.py")
# the exports as a transfer bundle in the HF dataset that carries the CARLA areas (``pull``); pinned once uploaded
EXPORTS = {"repo": "UNSET_PRIVATE_SCENE_TRANSFER", "revision": None, "folder": f"navverse_export_{COMMIT[:7]}",
           "transfer_sha256": None}
BUNDLE_NAME, BUNDLE_TITLE = f"navverse-export-{RELEASE['id']}-{COMMIT[:7]}", "NAVVERSE_EXPORT"
# guards, not measurements: the 128 exports on record took 3 to 18 s each after Isaac's start (export.json export_s)
EXPORT_TIMEOUT_S = 1800.0
VERIFY_TIMEOUT_S = 1800.0


def data_root(env: SceneEnv) -> Optional[Path]:
    return env.navverse_data


def repo_dir(env: SceneEnv) -> Optional[Path]:
    return env.navverse_repo


def python(env: SceneEnv) -> Optional[str]:
    return env.navverse_python


def usd_python(env: SceneEnv) -> Optional[str]:
    return env.usd_python or env.navverse_python


def release_dir(env: SceneEnv) -> Path:
    return env.store / SOURCE / RELEASE["id"]


def scene_dir(env: SceneEnv, scene_id: str) -> Path:
    return release_dir(env) / scene_id


def family(scene_id: str) -> str:
    fam = scene_id.split("_", 1)[0]
    if fam not in FAMILIES:
        raise SceneError(f"unknown NavVerse scene family in {scene_id!r} (known: {', '.join(FAMILIES)})")
    return fam


def release_problems(data: Optional[Path]) -> List[str]:
    if data is None:
        return ["no NavVerse data: navverse_data is not set (the machine profile's navverse.data), or get NavVerse's "
                "release (./mapnav scenes fetch navverse)"]
    m = read_json(data / RELEASE["marker"])
    if m is None:
        return [f"{data} has no release marker {RELEASE['marker']} (not NavVerse's july23 release)"]
    if m.get("archive") != RELEASE["archive"] or m.get("sha256") != RELEASE["sha256"]:
        return [f"{data} is release {m.get('archive')} {str(m.get('sha256'))[:12]}, the exports pin "
                f"{RELEASE['archive']} {RELEASE['sha256'][:12]}"]
    return []


def catalog_problems(env: SceneEnv) -> List[str]:
    """Why this source lists no scene on this machine (empty: the release is here)."""
    return release_problems(data_root(env))


def scene_ids(data: Optional[Path]) -> List[str]:
    if data is None or not (data / "episodes").is_dir():
        return []
    return sorted(p.stem for fam in FAMILIES for p in (data / "episodes" / fam).glob(f"{fam}_*.json"))


def episodes_file(data: Path, scene_id: str) -> Path:
    return data / "episodes" / family(scene_id) / f"{scene_id}.json"


def load_episodes(path: Path) -> List[dict]:
    doc = json.loads(Path(path).read_text())
    return doc["episodes"] if isinstance(doc, dict) else doc


def starts(scene_id: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """The first ``k`` episode starts of the scene as (x, y, z, yaw_deg) in the exported stage's frame (NavVerse's
    start position, its quaternion's yaw; z is the navmesh height NavVerse drops its robot onto)."""
    data = data_root(env)
    if data is None or not episodes_file(data, scene_id).is_file():
        raise SceneError("; ".join(release_problems(data)) or f"unknown NavVerse scene {scene_id!r}")
    out = []
    for e in load_episodes(episodes_file(data, scene_id))[:k]:
        x, y, z = (float(v) for v in e["start_position"])
        w, qx, qy, qz = (float(v) for v in e["start_rotation"])
        out.append((x, y, z, math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))))
    return out


def ensure_link(env: SceneEnv, data: Path) -> Path:
    """The store's ``_data`` link to the local NavVerse data (the exports' asset paths go through it)."""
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


def _git(repo: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          env=child_environment()).stdout.strip()


def expected_inputs(scene_id: str, data: Path) -> Dict:
    return {"release_sha256": RELEASE["sha256"], "navverse_commit": COMMIT,
            "exporter_sha256": file_sha256(EXPORTER), "episodes_sha256": file_sha256(episodes_file(data, scene_id))}


def _stale(env: SceneEnv, scene_id: str, data: Path) -> List[str]:
    """Why the export in the store is not usable as it is (empty: usable once checked)."""
    d = scene_dir(env, scene_id)
    rec = read_json(d / "export.json")
    if rec is None or not (d / "stage.usdc").is_file():
        return ["not exported"]
    exp = expected_inputs(scene_id, data)
    got = {"release_sha256": (rec.get("data_release") or {}).get("sha256"),
           "navverse_commit": rec["navverse"]["commit"], "exporter_sha256": rec.get("exporter_sha256"),
           "episodes_sha256": rec["episodes"]["sha256"]}
    return [f"{k}: export has {str(got[k])[:12]}, now {str(exp[k])[:12]}" for k in exp if got[k] != exp[k]]


def verify(env: SceneEnv, scene_id: str) -> Dict:
    """The export from disk with plain USD: its bytes, and its composed scene against the record."""
    py = usd_python(env)
    if not py:
        raise SceneError("no Python with pxr for the check: usd_python and navverse_python are not set (the machine "
                         "profile's navverse.usd_python or navverse.python)")
    d = scene_dir(env, scene_id)
    try:
        p = subprocess.run([py, "-I", "-B", str(EXPORTER), "verify", "--stage", str(d / "stage.usdc"), "--record",
                            str(d / "export.json")], capture_output=True, text=True, cwd=str(d),
                           timeout=VERIFY_TIMEOUT_S, env=child_environment())
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SceneError(f"refused: the check from disk of navverse:{scene_id} did not run: {e}") from None
    line = next((ln for ln in reversed(jsonl_lines(p.stdout)) if ln.startswith("{")), None)
    res = json.loads(line) if line else {"ok": False, "problems": [p.stderr.strip()[-400:] or "no output"]}
    if p.returncode != 0 or not res.get("ok"):
        raise SceneError(f"refused: navverse:{scene_id} fails its check from disk: {res.get('problems')}")
    return res


def export(env: SceneEnv, scene_id: str, data: Path, *, gpu_hold: Optional[GpuHold] = None, log=print) -> Dict:
    """NavVerse's loader on the scene, in NavVerse's env, under the caller's GPU hold."""
    repo, py = repo_dir(env), python(env)
    if repo is None or not (repo / "navverse" / "vln_env_wrapper.py").is_file():
        where = "not set" if repo is None else f"{repo}, which has no navverse/vln_env_wrapper.py"
        raise SceneError(f"no NavVerse checkout: navverse_repo is {where} (the machine profile's navverse.repo)")
    if not py:
        raise SceneError("no NavVerse env: navverse_python is not set (the machine profile's navverse.python)")
    if gpu_hold is None:
        raise SceneError(f"refused: navverse:{scene_id} needs NavVerse's loader, which runs Isaac on the GPU, and no "
                         "GPU hold was given")
    head, dirty = _git(repo, "rev-parse", "HEAD"), bool(_git(repo, "status", "--porcelain", "--untracked-files=no"))
    if head != COMMIT or dirty:
        raise SceneError(f"refused: the NavVerse checkout is at {head[:12]}{' with changes' if dirty else ''}; the "
                         f"exports are checked against {COMMIT[:12]} (check out that commit)")
    link = ensure_link(env, data)
    d = scene_dir(env, scene_id)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    code = run_held([py, "-I", "-B", str(EXPORTER), "export", "--navverse-repo", str(repo), "--data", str(link),
                     "--episodes", str(episodes_file(data, scene_id)), "--out", str(d / "stage.usdc"),
                     "--record", str(d / "export.json")],
                    gpu_hold=gpu_hold, info={"what": f"navverse scene export {scene_id}"}, log_path=d / "export.log",
                    cwd=d, env=child_environment({"OMNI_KIT_ACCEPT_EULA": "YES"}), timeout_s=EXPORT_TIMEOUT_S)
    if code != 0:
        tail = [ln for ln in (d / "export.log").read_text(errors="replace").splitlines()
                if ln.startswith("refused") or "Error" in ln][-3:]
        how = f"stopped after {EXPORT_TIMEOUT_S:.0f} s" if code is None else f"exit {code}"
        raise SceneError(f"navverse:{scene_id} export failed ({how}): {tail} (log {d / 'export.log'})")
    log(f"navverse:{scene_id}: exported in {time.time() - t0:.0f} s")
    return read_json(d / "export.json")


def prepare(scene_id: str, env: SceneEnv, *, force: bool = False, gpu_hold: Optional[GpuHold] = None,
            log=print) -> Path:
    """The scene's manifest for this machine: an export whose inputs are today's (else NavVerse's loader runs again,
    under ``gpu_hold``), checked from disk, then the manifest the harness reads. ``force`` rebuilds the export."""
    data = data_root(env)
    probs = release_problems(data)
    if probs:
        raise SceneError("; ".join(probs))
    if not episodes_file(data, scene_id).is_file():
        raise SceneError(f"unknown NavVerse scene {scene_id!r}: no {episodes_file(data, scene_id)}")
    ensure_link(env, data)
    stale = ["forced"] if force else _stale(env, scene_id, data)
    if stale:
        log(f"navverse:{scene_id}: building with NavVerse's loader ({'; '.join(stale)})")
        export(env, scene_id, data, gpu_hold=gpu_hold, log=log)
    res = verify(env, scene_id)
    d = scene_dir(env, scene_id)
    rec = read_json(d / "export.json")
    st = (d / "stage.usdc").stat()
    write_json(d / "prepared.json", {**expected_inputs(scene_id, data), "verified": res,
                                     "stage_sha256": rec["stage"]["sha256"],
                                     "stage_stat": [st.st_size, st.st_mtime_ns]})
    # The manifest sits in the stage's folder, which the harness's stage identity hashes whole (see the module's
    # known limit): kept so until the owner decides on the layout.
    write_json(d / "manifest.json", {
        "isaac_stage": str(d / "stage.usdc"),
        MANIFEST_KEY: {"scene": f"{SOURCE}:{scene_id}", "family": family(scene_id),
                       "release": RELEASE["id"], "navverse_commit": COMMIT,
                       "stage_sha256": rec["stage"]["sha256"], "composition_digest": res["digest"],
                       "load_settings": rec["load_settings"]}})
    log(f"navverse:{scene_id}: checked ({res['prims']} prims); manifest {d / 'manifest.json'}")
    return d / "manifest.json"


def scenes(env: SceneEnv) -> List[Scene]:
    data = data_root(env)
    probs = release_problems(data)
    out = []
    for sid in scene_ids(data):
        p = list(probs)
        if not p:
            p = _stale(env, sid, data)
        d = scene_dir(env, sid)
        prep, man, stage = read_json(d / "prepared.json"), d / "manifest.json", d / "stage.usdc"
        stat = [stage.stat().st_size, stage.stat().st_mtime_ns] if stage.is_file() else None
        ready = (not p and prep is not None and man.is_file() and prep.get("stage_stat") == stat
                 and prep.get("stage_sha256") == (read_json(d / "export.json") or {}).get("stage", {}).get("sha256"))
        if not p and not ready:
            again = f"./mapnav scenes prepare {SOURCE}:{sid}"
            p = [f"exported, not checked here ({again})" if prep is None or prep.get("stage_stat") == stat
                 else f"the stage changed since its check ({again})"]
        out.append(Scene(name=f"{SOURCE}:{sid}", source=SOURCE, id=sid, kind=FAMILIES[family(sid)],
                         state="ready" if ready else ("missing" if probs else "needs prepare"),
                         manifest=str(man) if ready else None, problems=p))
    return out


def pack(env: SceneEnv, out_dir: Path, scene_list: Optional[List[str]] = None) -> Dict:
    """The prepared exports as a transfer bundle (paths inside the tar are relative to the store root: unpack
    with ``unpack`` on another machine, then ``prepare`` checks them against that machine's NavVerse data)."""
    root = env.store
    sids = scene_list or [s.id for s in scenes(env) if s.state == "ready"]
    if not sids:
        raise SceneError("no prepared NavVerse scene to pack")
    rels = []
    for sid in sids:
        d = scene_dir(env, sid)
        if not (d / "prepared.json").is_file():
            raise SceneError(f"navverse:{sid} is not prepared")
        rels += [str((d / f).relative_to(root)) for f in ("stage.usdc", "export.json")]
    name, title = BUNDLE_NAME, BUNDLE_TITLE
    readme = f"""# NavVerse scenes built by NavVerse's own loader ({len(sids)} scenes)

`{name}.tar` holds, per scene, `navverse/{RELEASE['id']}/<scene_id>/stage.usdc` and `export.json`, by their path
under the harness's scene store (`mapnav_eval.scenes`; default `~/.cache/mapnav/scenes`).
`{name}.files.sha256` lists the sha256 of every file by its path inside the tar. The tar holds no links and no
absolute or `..` members.

- Built by `framework/eval/src/mapnav_eval/scenes/navverse_export.py` (map2world; sha256 `{file_sha256(EXPORTER)}`),
  which runs NavVerse-Benchmark `{COMMIT}`'s scene loading unchanged (TerrainImporter, lighting,
  `_configure_terrain_collision`, scale, ground alignment) and saves `/World/ground`, `/World/sky` and a plain physics
  scene.
- The stages hold no NavVerse asset file: they reference the NavVerse release through `../_data`, a link to
  `{RELEASE['archive']}` (sha256 `{RELEASE['sha256']}`), which each machine gets from NavVerse
  (`scripts/download_navverse_data.py`) under NavVerse's terms. They do hold what NavVerse's loader builds at load:
  the collision setup and, for the cities, the walkable surface it derives from the city terrain
  (`NavVerseTerrainCollision`, geometry derived from NavVerse's data): keep this bundle private.
- On another machine: `./mapnav scenes unpack <this folder>`, then `./mapnav scenes prepare navverse:<id>` checks each
  stage from disk against that machine's NavVerse data (the composed scene must equal the record's digest) and writes
  its harness manifest. Nothing is rebuilt unless an input differs.

Scenes: {', '.join(sids)}.

Nothing in these files is a credential.
"""
    return pack_bundle(root, rels, Path(out_dir) / f"navverse_export_{COMMIT[:7]}", name, title, readme)


def unpack(env: SceneEnv, bundle: Path) -> Dict:
    return unpack_bundle(Path(bundle), env.store)


def pull(env: SceneEnv, log=print) -> Dict:
    """The export bundle from the HF dataset at its pinned revision (its TRANSFER file pinned by sha256, which pins
    the rest), verified file by file and unpacked into the store, with ``env.hf_token``. Each scene still needs
    ``prepare`` (a check against this machine's NavVerse data, no rebuild)."""
    if not EXPORTS["revision"]:
        raise SceneError("no NavVerse export bundle is pinned yet (scenes pack, upload, then pin EXPORTS)")
    d = env.store / SOURCE / "downloads" / EXPORTS["folder"]
    t = f"{BUNDLE_TITLE}_TRANSFER.sha256"
    hf_download(EXPORTS["repo"], f"{EXPORTS['folder']}/{t}", d / t, revision=EXPORTS["revision"], token=env.hf_token,
                sha256=EXPORTS["transfer_sha256"], endpoint=env.hf_endpoint)
    sums = read_sums(d / t)
    for f in (f"README_{BUNDLE_TITLE}_TRANSFER.md", f"{BUNDLE_NAME}.files.sha256", f"{BUNDLE_NAME}.tar"):
        if f not in sums:
            raise SceneError(f"refused: the bundle's {t} does not list {f}")
        if (d / f).is_file() and file_sha256(d / f) == sums[f]:
            continue
        log(f"fetching {EXPORTS['repo']}/{EXPORTS['folder']}/{f} ...")
        hf_download(EXPORTS["repo"], f"{EXPORTS['folder']}/{f}", d / f, revision=EXPORTS["revision"],
                    token=env.hf_token, sha256=sums[f], endpoint=env.hf_endpoint)
    return unpack(env, d)


def fetch(env: SceneEnv, extra_args: Optional[List[str]] = None, log=print) -> Dict:
    """NavVerse's own downloader, in NavVerse's env, from its checkout, into ``navverse_data`` (the whole release:
    about 310 GB). The HF token reaches it only as ``env.hf_token`` (its ``HF_TOKEN``)."""
    repo, py, data = repo_dir(env), python(env), data_root(env)
    missing = [f"{field} (the machine profile's {key})" for field, key, value in (
        ("navverse_repo", "navverse.repo", repo), ("navverse_python", "navverse.python", py),
        ("navverse_data", "navverse.data", data)) if not value]
    if missing:
        raise SceneError("NavVerse's downloader runs in its env, from its checkout, into the data folder; not set: "
                         + ", ".join(missing))
    cmd = [py, "scripts/download_navverse_data.py", "--output-dir", str(data), "--no-update-env", *(extra_args or [])]
    log(f"running NavVerse's downloader: {' '.join(cmd)} (in {repo})")
    try:
        code = subprocess.run(cmd, cwd=str(repo), env=child_environment(
            {"HF_TOKEN": env.hf_token} if env.hf_token else None)).returncode
    except OSError as e:
        raise SceneError(f"refused: NavVerse's downloader could not start: {e}") from None
    return {"source": SOURCE, "downloader_exit": code, "data": str(data)}
