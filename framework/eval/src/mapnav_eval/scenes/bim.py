"""The BIM-USD corpus's building floors as Isaac stages (P26, fw-26): the scene source ``bim``.

A scene ``bim:<area>`` is the W0 stage of a BIM area (``mapnav_runner.bim_areas``): the finished-construction rung of
the floor's construction ladder (v0.2) of the private HF dataset a private HF dataset (not distributed in this release) at the pinned revision
``REVISION`` (BIM-USD v0.2.1), with its whole composition closure. Its root is the rung's root in v0.2.1's roots folder
(``ROOTS``, ``ladder_release/v02p1``: its ROOTS.tsv row of kind ``final``, ``stage_root``), a small text layer that
adds the corpus's collider layers and a physics scene over the rung's v0.2 root, which it composes unchanged: the pin
keeps that one as the W0's ``base_root`` and refuses a new root whose closure is not the base closure plus files
(``pin_on_base``, ``base_problems``). What a scene is made of is pinned in the repository, never looked up:
the area's manifest (``data/bim/area_<area>.json``, its ``stage`` block: the root, the rung, the archives the closure
comes from with their sha256, the stage identity) and its closure list (``data/bim/closure_<area>.tsv``: one row per
file of the stage, ``CLOSURE_COLUMNS``). ``pin_stage`` writes both from a local copy of the corpus (a maintainer's job,
once per area); ``prepare`` installs from them on any machine. Every step that needs ``pxr`` runs in this process
with the framework's own locked usd-core (``bim_usd``; one pxr for every step, DECISIONS fw-26).

The install (``prepare``), without running anything of the corpus's own (its tools are never executed):

- every file is taken from the Hub at ``REVISION`` (the ladder's loose files one by one; an asset release's files out
  of its ``tar.zst`` shards, streamed through the ``zstd`` binary and Python's ``tarfile``, only the members the
  closure names, no link or special member) or from a local copy of the corpus given as ``dataset`` (files at their
  repository paths), which is a cache and never trusted: every file, shard and member is checked against its pin;
- each file is placed at its LOGICAL lab-relative path (the path the scene names it by), under
  ``<store>/bim/bim-usd-corpus@<rev8>/<area>/root/``: the corpus's links (the ladder's SYMLINKS.tsv, the asset
  release's HOPS.tsv) are resolved at pin time, so the store holds regular files only (a file reached by two paths is
  hard-linked) and a relative path inside a layer anchors where the lab's file system anchored it;
- the absolute lab prefix ``LAB`` in a text layer's ``@...@`` asset paths is rewritten as a path relative to that
  layer (``remap_text``; the corpus's ``remap.py`` writes absolute paths of the machine instead): the installed stage
  is the same bytes on every machine, so its identity (``mapnav_eval.provenance.stage_identity``) is pinned and checked
  like CARLA's area C. A binary layer holding the prefix (one in sixty5's W0) is rewritten with pxr instead
  (``bim_usd.remap``, the same relative paths, saved as crate again): its bytes depend on the pxr version, so the
  pin records the version and an install under another pxr is refused, naming both;
- the corpus's truth trees (its own truth, principle T: not trusted), ``gt/`` and v0.2.1's ``GT_v02p1/``, are never
  installed: the one file of them a W0 root composes, its rung's ``gt/<rung>/roots/<rung>_final.usda`` (a scene layer
  the corpus files there), is the only truth-tree path a closure may hold (``gt_problems``); a closure row with an
  absolute path or ``..`` is refused too.

Then the checks that need no Isaac: plain reads of the root layer (``metersPerUnit = 1``, ``upAxis = "Z"``) and of
every text layer (``PhysicsScene`` and ``PhysicsCollisionAPI`` named anywhere), and ``bim_usd.check``: the stage
opened, its physics scenes, its colliders and, at each room's inner point on the plan, whether a collider's box tops
out at the floor there. A stage without a physics scene of its
own is reported, never given one silently (DECISIONS fw-26); a v0.2.1 stage authors its own (``/physicsScene``), which
the backend keeps and adds none (``mapnav_eval.sim.physics_scene``). The check also counts, per obstacle class (windows,
furniture, MEP, workers; ``mapnav_eval.stage_truth.census``, the truth's own definition), the elements without a
physics collider, which must equal the counts the manifest pins; a stage with any is refused for an Isaac run
(``run_refusal``: by the area's family or its root layer's pinned sha256, read by the simulator server, the runner and
the scene probe) until a stage with those colliders is pinned, since map2world's truth counts them as obstacles; and
a file of a pinned closure (a base root, an inner root, a layer) is an Isaac stage only as that pin's stage root
(``closure_refusal``). The prepared manifest (``manifest.json``, the server's
``--area-manifest``) holds ``isaac_stage`` and ``mapnav_scene`` (what it was prepared from, the stage identity and the
checks).

The scene probe's starts (``labelled_starts``, ``./mapnav scenes probe bim:<area>``): the distinct starts of the
floor's pinned episodes (truth, read through the reader the caller gives, ``SceneEnv.episode_starts``), then its room
points (``places.probes``), each checked against the floor's box; a world rung has its floor's.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..provenance import file_sha256, stage_identity
from ..root import resource
from .base import (MANIFEST_KEY, GpuHold, Scene, SceneEnv, SceneError, Start, hf_download,
                   read_json, write_json)

SOURCE = "bim"
HUB_REPO = "UNSET_PRIVATE_BIM_CORPUS"                         # private (it carries NVIDIA assets for internal use)
# BIM-USD v0.2.1 (the owner's "pull BIM-USD v0.2.1", 15 Nov 2026): it adds ladder_release/v02p1 (the roots with
# collider layers) and asset_release/v4p1. Every folder pinned before it (asset_release/v1..v4, ladder_release/v01,
# v02, eq_ladder_release/v01, MANIFEST.json) holds the same files there as at a1fb815b, the revision the P26 audit
# read (path, bytes, LFS sha256 or git blob id, compared on the Hub's listings of both revisions).
REVISION = "57ff21a6793bb30141e5cb049c5161b884cff563"
RELEASE = f"bim-usd-corpus@{REVISION[:8]}"
FAMILY = "bim-usd"
# A BIM stage's server start (DECISIONS fw-59, the coordinator's call of 23 Nov 2026 under the owner's delegation:
# fw-53's deferred fix): the runner waits this long for it in place of its own 300 s (``start_allowance``). A BIM
# stage's manifests are pinned and declare no ``start_allowance``, so the family's is taken by kind; a manifest's own
# declaration still comes first (``mapnav_runner.episode.stage_start_allowance``). It changes only how long the runner
# waits for a server to become ready, nothing the method or a model sees.
START_ALLOWANCE = {"server_ready_s": 900.0,
                   "source": ("DECISIONS fw-59: desktop1's BIM stages became ready in 160-290 s alone (21 Nov) and up "
                              "to 337 s beside another run (23 Nov); desktop2_pc's and the HPC lab's were not ready in "
                              "300 s (21 Nov, fw-53)")}
LAB = "/path/to/bim_usd_poc"                    # the absolute lab prefix the corpus's layers carry
LADDER = "ladder_release/v02"                                # construction ladder v0.2 (its INSTALL.md)
ROOTS = "ladder_release/v02p1"                               # v0.2.1: the construction rungs' roots with colliders
ROOTS_FILE = "ROOTS.tsv"
ROOTS_COLUMNS = ("rel_path", "kind", "rung")
W0_LOOSE = (LADDER, ROOTS)                                   # the W0 stages' loose folders: RUNGS.tsv from the first
ASSET_RELEASES = ("v1", "v2", "v3")                          # the asset releases the ladder installs on (INSTALL.md)
MANIFEST_DIR = Path("data") / "bim"                          # relative to the repository (``SceneEnv.repo``)
MANIFEST_SCHEMA = "mapnav.bim_area/1"
CLOSURE_COLUMNS = ("path", "source", "member", "source_sha256", "bytes", "remap", "sha256")
TOOL = resource("mapnav_eval.scenes", "bim_usd.py")
# The unresolved items a stage may keep: the MDL modules Kit ships (the asset release's gate rule, its README).
BUILTIN_MDL = re.compile(r"(^|/)(Omni[A-Za-z0-9_]*\.mdl|UsdPreviewSurface\.mdl|gltf/pbr\.mdl)$|(^|/)nvidia/")
_LAB_ASSET = re.compile(re.escape(b"@" + LAB.encode() + b"/") + rb"([^@\n]*)@")


# ----- the pinned records ---------------------------------------------------------------------------------------------
def manifest_dir(env: SceneEnv) -> Path:
    if env.repo is None:
        raise SceneError("the BIM scenes are pinned in the repository (data/bim/), and no repository was given")
    return Path(env.repo) / MANIFEST_DIR


def area_ids(env: SceneEnv) -> List[str]:
    if env.repo is None:
        return []
    return sorted(p.stem[len("area_"):] for p in manifest_dir(env).glob("area_*.json"))


def read_area(env: SceneEnv, area: str) -> dict:
    p = manifest_dir(env) / f"area_{area}.json"
    doc = read_json(p)
    if not isinstance(doc, dict) or doc.get("schema_version") != MANIFEST_SCHEMA or doc.get("area") != area:
        raise SceneError(f"unknown BIM scene {area!r}: no {MANIFEST_SCHEMA} manifest {p}")
    stage = doc.get("stage")
    if not isinstance(stage, dict) or not stage.get("closure"):
        raise SceneError(f"bim:{area}: its manifest pins no stage yet (./mapnav area prepare {area} --pin)")
    return doc


def read_closure(env: SceneEnv, doc: dict) -> List[dict]:
    """The closure rows a manifest pins (its file checked against the manifest's sha256)."""
    pin = doc["stage"]["closure"]
    p = Path(env.repo) / pin["file"]
    if not p.is_file():
        raise SceneError(f"bim:{doc['area']}: the closure list {pin['file']} is missing")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise SceneError(f"bim:{doc['area']}: {pin['file']} is not the closure list its manifest pins")
    rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    if not rows or tuple(rows[0]) != CLOSURE_COLUMNS or len(rows) != pin["rows"]:
        raise SceneError(f"bim:{doc['area']}: {pin['file']} must hold {pin['rows']} rows of {CLOSURE_COLUMNS}")
    bad = path_problems(rows)
    if bad:
        raise SceneError(f"bim:{doc['area']}: {pin['file']} names paths outside the store or the corpus: {bad[:3]}")
    return rows


def closure_bytes(rows: Iterable[dict]) -> bytes:
    out = io.StringIO()
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(CLOSURE_COLUMNS)
    for r in sorted(rows, key=lambda r: r["path"]):
        w.writerow([r[c] for c in CLOSURE_COLUMNS])
    return out.getvalue().encode()


def gt_problems(paths: Iterable[str], rung: str) -> List[str]:
    """Closure paths in the corpus's truth trees (a path component ``gt`` or ``GT_v02p1``, exactly: its ``gt`` trees,
    rasters, graphs, reach tables, metrics, twin roots, and v0.2.1's ``GT_v02p1`` tree; principle T: never installed),
    but the one scene layer the W0 root composes from a ``gt`` tree, its rung's ``.../gt/<rung>/roots/<rung>_final.usda``
    (exactly that name; the corpus files it there). A ``GT_v02p1`` path has no such exception."""
    final = re.compile(r"(^|/)gt/" + re.escape(rung) + r"/roots/" + re.escape(rung) + r"_final\.usda$")
    return sorted(p for p in paths if "GT_v02p1" in p.split("/") or ("gt" in p.split("/") and not final.search(p)))


def path_problems(rows: Iterable[dict]) -> List[str]:
    """Closure rows whose path, source or member is absolute, empty, or climbs with ``..`` (refused: every file
    stays inside the store's root and every source inside the corpus)."""
    out = []
    for r in rows:
        for key in ("path", "source", "member"):
            v = r.get(key) or ""
            if key == "member" and not v:
                continue
            if not v or v.startswith("/") or "\\" in v or ".." in v.split("/") or "" in v.split("/"):
                out.append(f"{key} {v!r}")
    return out


# ----- the remap ------------------------------------------------------------------------------------------------------
def remap_text(data: bytes, logical: str) -> Tuple[bytes, List[str]]:
    """A text layer's ``@<LAB>/<path>@`` asset paths rewritten relative to the layer's logical folder (``./`` or
    ``../`` first, so USD anchors them to the layer and never searches); returns the bytes and the lab paths found.
    A ``@@@`` asset path that holds the prefix is refused (not rewritten by this rule)."""
    if b"@@@" + LAB.encode() in data:
        raise SceneError(f"{logical}: a @@@-quoted asset path holds the lab prefix, which the remap does not rewrite")
    here = posixpath.dirname(logical)
    found = []

    def sub(m):
        target = posixpath.normpath(m.group(1).decode())
        found.append(LAB + "/" + m.group(1).decode())
        rel = posixpath.relpath(target, here or ".")
        return b"@" + (rel if rel.startswith("../") else "./" + rel).encode() + b"@"
    return _LAB_ASSET.sub(sub, data), found


# ----- reading archives -----------------------------------------------------------------------------------------------
def zstd_binary() -> Optional[str]:
    return shutil.which("zstd")


def extract_members(archive: Path, wanted: Dict[str, Path], sha: Dict[str, str]) -> None:
    """The members ``wanted`` (member -> destination) of a ``tar.zst`` archive, streamed (``zstd -dc`` into
    ``tarfile``'s stream mode), each a regular file checked against ``sha``; a member missing, of another kind, or of
    another sha256 is refused. Nothing else of the archive is written."""
    exe = zstd_binary()
    if exe is None:
        raise SceneError("the zstd binary is not on PATH (the corpus's archives are tar.zst)")
    left = dict(wanted)
    proc = subprocess.Popen([exe, "-dc", "--", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for m in tar:
                name = m.name[2:] if m.name.startswith("./") else m.name
                if name not in left:
                    continue
                if not m.isfile():
                    raise SceneError(f"{archive.name}: {name} is not a regular file in the archive")
                dest = left.pop(name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                h = hashlib.sha256()
                with tar.extractfile(m) as src, open(tmp, "wb") as out:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        h.update(chunk)
                        out.write(chunk)
                if h.hexdigest() != sha[name]:
                    tmp.unlink()
                    raise SceneError(f"refused: {archive.name}:{name} has sha256 {h.hexdigest()[:12]}, the pin is "
                                     f"{sha[name][:12]}")
                os.chmod(tmp, 0o644)
                os.replace(tmp, dest)
                if not left:
                    break
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if left:
        raise SceneError(f"refused: {archive.name} does not hold {sorted(left)[:3]} ({len(left)} members)")


class Fetcher:
    """Where the corpus's files come from: ``dataset`` (a local copy at repository paths, checked) first, then an
    earlier download in ``scratch``, else the Hub at ``REVISION`` with ``token`` (``hf_download``, checked). Downloads
    go to ``scratch`` and are counted; the install keeps them there (``<scene store>/bim/<release>/_downloads/``), so
    the floors that share a shard download it once (DECISIONS fw-26: delete the folder to free the space)."""

    def __init__(self, dataset: Optional[Path], token: Optional[str], scratch: Path, endpoint: Optional[str] = None,
                 log: Callable[[str], None] = print):
        self.dataset, self.token, self.scratch, self.log = dataset, token, Path(scratch), log
        self.endpoint = endpoint
        self.downloaded_bytes, self.downloaded_files, self.cached_files = 0, 0, 0

    def local(self, repo_path: str, sha256: str) -> Optional[Path]:
        """A checked copy in the local copy, else in ``scratch`` (an earlier download kept there), else None."""
        for base in ([Path(self.dataset)] if self.dataset is not None else []) + [self.scratch]:
            p = base / repo_path
            if p.is_file() and file_sha256(p) == sha256:
                return p
        return None

    def missing(self, items: Iterable[Tuple[str, str]]) -> List[str]:
        """The repository paths of ``items`` (path, sha256) the local copy does not hold with their pinned bytes."""
        return [p for p, sha in items if self.local(p, sha) is None]

    def get(self, repo_path: str, sha256: str) -> Tuple[Path, bool]:
        """(a checked file, True when it was downloaded into ``scratch`` and may be deleted after use)."""
        p = self.local(repo_path, sha256)
        if p is not None:
            self.cached_files += 1
            return p, False
        dest = self.scratch / repo_path
        kw = {"endpoint": self.endpoint} if self.endpoint else {}
        t0 = time.time()
        hf_download(HUB_REPO, repo_path, dest, revision=REVISION, token=self.token, sha256=sha256, **kw)
        size = dest.stat().st_size
        self.downloaded_bytes += size
        self.downloaded_files += 1
        if size > 50_000_000:
            self.log(f"bim: downloaded {repo_path} ({size / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
        return dest, True


# ----- the corpus's index (pin time) ----------------------------------------------------------------------------------
def index_files(loose: Tuple[str, ...] = (LADDER,), assets: Tuple[str, ...] = ASSET_RELEASES,
                roots: Optional[str] = None) -> Tuple[str, ...]:
    """The corpus files an index of ``loose`` folders (each with its SHA256SUMS and SYMLINKS.tsv; the first also with
    its RUNGS.tsv; the roots folder ``roots``, one of them, also with its ROOTS.tsv) over the asset releases ``assets``
    reads (``corpus_index``)."""
    return (*(f for d in loose[:1] for f in (f"{d}/SHA256SUMS", f"{d}/SYMLINKS.tsv", f"{d}/RUNGS.tsv")),
            *(f for d in loose[1:] for f in (f"{d}/SHA256SUMS", f"{d}/SYMLINKS.tsv")),
            *((f"{roots}/{ROOTS_FILE}",) if roots else ()),
            *(f"asset_release/{v}/SHARDS.json" for v in assets),
            f"asset_release/{assets[-1]}/MANIFEST.tsv", f"asset_release/{assets[-1]}/HOPS.tsv",
            "asset_release/v1/CLOSURE_SETS.tsv", *(f"asset_release/{v}/DELTA_ROWS.tsv" for v in assets[1:]),
            "MANIFEST.json")


# the W0 stages' index: construction ladder v0.2 and its v0.2.1 roots over asset releases v1-v3
INDEX_FILES = index_files(W0_LOOSE, ASSET_RELEASES, ROOTS)


def _tsv(path: Path) -> List[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text()), delimiter="\t"))


def corpus_index(dataset: Path, loose_dirs: Tuple[str, ...] = (LADDER,),
                 assets: Tuple[str, ...] = ASSET_RELEASES, roots: Optional[str] = None) -> dict:
    """What the pin reads of a local copy of the corpus: every loose ladder file's sha256 (and the folder it ships in,
    ``loose_from``), every asset file's sha256,
    size and shard (the last asset release's cumulative MANIFEST.tsv; the shard from v1's CLOSURE_SETS.tsv and the
    later releases' DELTA_ROWS.tsv), the shards' sha256 and size, the links (the ladder's SYMLINKS.tsv, the last asset
    release's HOPS.tsv), the ladder's rungs and the base corpus's archives (MANIFEST.json). A file of both the ladder
    and an asset release with two different sha256 is refused (the ladder's install is add-only over the assets).
    ``loose_dirs`` (default: the construction ladder v0.2) are the ladder folders whose loose files the stage takes,
    the first one's RUNGS.tsv read; a path two of them ship with two different sha256 is refused (each installs add-only
    over the next); ``assets`` the asset releases they install on (default v1-v3). ``roots``: the ladder's roots
    folder (one of ``loose_dirs``; ``ROOTS`` for the W0 stages and the construction ladder, none for the earthquake
    ladder), whose ROOTS.tsv rows and own SHA256SUMS lines are kept (``roots``; read by ``stage_root``); a ROOTS.tsv
    without the columns ``ROOTS_COLUMNS`` is refused."""
    dataset = Path(dataset)
    if roots is not None and roots not in loose_dirs:
        raise SceneError(f"the roots folder {roots} is not one of the ladder's loose folders {list(loose_dirs)}")
    files = index_files(tuple(loose_dirs), tuple(assets), roots)
    missing = [f for f in files if not (dataset / f).is_file()]
    if missing:
        raise SceneError(f"{dataset} is not a copy of {HUB_REPO}: it lacks {missing}")
    loose, loose_from, sums = {}, {}, {}
    for folder in loose_dirs:
        for line in (dataset / folder / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                sha, rel = line.split(None, 1)
                rel = rel.strip().lstrip("*")
                if "/" not in rel or rel.startswith("tools/"):
                    continue                     # the folder's own docs and tools: no payload (its INSTALL.md)
                sums.setdefault(folder, {})[rel] = sha
                if rel in loose:
                    if loose[rel] != sha:
                        raise SceneError(f"{loose_from[rel]} and {folder} ship {rel} with two different sha256")
                    continue
                loose[rel], loose_from[rel] = sha, folder
    shard_of = {}
    for r in _tsv(dataset / "asset_release/v1/CLOSURE_SETS.tsv"):
        shard_of[r["rel_path"]] = f"asset_release/v1/shards/{r['shard']}"
    for v in assets[1:]:
        for r in _tsv(dataset / f"asset_release/{v}/DELTA_ROWS.tsv"):
            if r["rel_path"] in shard_of:
                raise SceneError(f"asset release {v} adds {r['rel_path']} again (the releases are add-only)")
            shard_of[r["rel_path"]] = f"asset_release/{v}/shards/{r['shard']}"
    asset = {}
    for r in _tsv(dataset / f"asset_release/{assets[-1]}/MANIFEST.tsv"):
        asset[r["rel_path"]] = {"sha256": r["sha256"], "bytes": int(r["size"]), "shard": shard_of.get(r["rel_path"])}
    clash = [p for p in loose if p in asset and asset[p]["sha256"] != loose[p]]
    if clash:
        raise SceneError(f"the ladder and the asset releases disagree on {clash[:3]}")
    shards = {}
    for v in assets:
        doc = json.loads((dataset / f"asset_release/{v}/SHARDS.json").read_text())
        for name, s in doc["shards"].items():
            shards[f"asset_release/{v}/shards/{name}"] = {"sha256": s["sha256"], "bytes": int(s["bytes"])}
    links = {r["link_rel"]: r["target_rel"] for r in _tsv(dataset / f"asset_release/{assets[-1]}/HOPS.tsv")}
    ladder_links: Dict[str, Tuple[str, str]] = {}
    for folder in loose_dirs:
        for r in _tsv(dataset / folder / "SYMLINKS.tsv"):
            seen = ladder_links.get(r["path"])
            if seen is not None and seen[1] != r["target"]:
                raise SceneError(f"{seen[0]} and {folder} link {r['path']} to two targets ({seen[1]}, {r['target']})")
            ladder_links.setdefault(r["path"], (folder, r["target"]))
            links.setdefault(r["path"], r["target"])
    base = {f["path"]: {"sha256": f["sha256"], "bytes": int(f["bytes"])}
            for f in json.loads((dataset / "MANIFEST.json").read_text())["files"]}
    out = {"loose": loose, "loose_from": loose_from, "asset": asset, "shards": shards, "links": links,
           "rungs": _tsv(dataset / loose_dirs[0] / "RUNGS.tsv"), "base": base,
           "index_sha256": {f: file_sha256(dataset / f) for f in files}}
    if roots is not None:
        text = (dataset / roots / ROOTS_FILE).read_text()
        head = tuple(text.split("\n", 1)[0].rstrip("\r").split("\t"))
        if not set(ROOTS_COLUMNS) <= set(head):
            raise SceneError(f"{roots}/{ROOTS_FILE} has the columns {list(head)}, not {list(ROOTS_COLUMNS)}")
        out["roots"] = {"folder": roots, "rows": _tsv(dataset / roots / ROOTS_FILE), "sha256": sums.get(roots, {})}
    return out


def w0_index(dataset: Path) -> dict:
    """The index the W0 stages are pinned from: construction ladder v0.2 with its v0.2.1 roots folder over asset
    releases v1-v3 (``corpus_index``)."""
    return corpus_index(dataset, W0_LOOSE, ASSET_RELEASES, roots=ROOTS)


def stage_root(index: dict, rung: str) -> Tuple[str, str]:
    """(the logical path, the sha256) of a rung's stage root in the index's roots folder (``corpus_index``'s
    ``roots``): the one ROOTS.tsv row with the rung's name and kind ``final``, its sha256 that folder's own SHA256SUMS
    line. Refused, each naming the rung: no such row, two, a ``rel_path`` that is empty, absolute or climbs, one that
    folder's SHA256SUMS does not list. The kinds ``lit`` and ``eq`` are not read as stages here (not pinned: their
    rows are ignored)."""
    folder = index["roots"]["folder"]
    rows = [r for r in index["roots"]["rows"] if r.get("rung") == rung and r.get("kind") == "final"]
    if not rows:
        raise SceneError(f"{folder}/{ROOTS_FILE} has no final root of the rung {rung}")
    if len(rows) > 1:
        raise SceneError(f"{folder}/{ROOTS_FILE} has {len(rows)} final roots of the rung {rung}, not one")
    rel = rows[0]["rel_path"] or ""
    if not rel or rel.startswith("/") or "\\" in rel or ".." in rel.split("/") or "" in rel.split("/"):
        raise SceneError(f"{folder}/{ROOTS_FILE}: the final root of {rung}, {rel!r}, is not a path inside the corpus")
    sha = index["roots"]["sha256"].get(rel)
    if sha is None:
        raise SceneError(f"{folder}/{ROOTS_FILE}: the final root of {rung}, {rel}, is not in {folder}/SHA256SUMS")
    return rel, sha


def on_roots(index: dict, entry: dict, rung: str) -> dict:
    """``entry`` (a rung's ``root`` and ``root_sha256`` from RUNGS.tsv) with its stage root taken from the index's roots
    folder when it has one (``stage_root``): ``root`` and ``root_sha256`` the new root's, the RUNGS.tsv root kept as
    ``base_root`` and ``base_root_sha256`` (the scene the new root must compose unchanged, ``base_problems``). Without
    a roots folder (the earthquake ladder), ``entry`` as it is."""
    if not index.get("roots"):
        return entry
    root, sha = stage_root(index, rung)
    out = {k: v for k, v in entry.items() if k not in ("root", "root_sha256")}
    at = list(entry).index("root")
    items = list(out.items())
    items[at:at] = [("root", root), ("root_sha256", sha), ("base_root", entry["root"]),
                    ("base_root_sha256", entry["root_sha256"])]
    return dict(items)


def finished_rung(index: dict, building: str) -> dict:
    """The building's W0: its one construction-ladder rung of kind ``finished`` (refused unless exactly one)."""
    rows = [r for r in index["rungs"] if r["building"] == building and r["kind"] == "finished"]
    if len(rows) != 1:
        raise SceneError(f"the ladder has {len(rows)} finished rungs of {building}, not one")
    r = rows[0]
    if not r["final_root"].startswith(LAB + "/"):
        raise SceneError(f"{r['rung']}: its final root {r['final_root']} is not under the lab prefix")
    return on_roots(index, {"rung": r["rung"], "kind": r["kind"], "k": int(r["k"]), "storey": r["storey"],
                            "plan": r["plan"], "root": r["final_root"][len(LAB) + 1:],
                            "root_sha256": r["final_root_sha256"]}, r["rung"])


class MissingFiles(SceneError):
    """The pin needs corpus files the local copy lacks and no token was given: ``paths`` (repository paths)."""

    def __init__(self, paths: List[str]):
        self.paths = list(paths)
        super().__init__(f"the local copy lacks {len(self.paths)} corpus files the pin needs (first {self.paths[:3]}) "
                         "and no HF token was given")


def run_tool(command: str, job: dict) -> dict:
    """``bim_usd.<command>`` in this process, with the framework's own pxr (the locked usd-core; DECISIONS fw-26:
    one pxr for every step)."""
    from . import bim_usd
    try:
        return bim_usd.run(command, job)
    except ImportError as exc:
        raise SceneError(f"bim: {command} needs pxr, the framework's locked usd-core (uv sync): {exc}") from None
    except RuntimeError as exc:
        raise SceneError(f"bim: {command}: {exc}") from None


def tool_sha256() -> str:
    """sha256 over the code that decides a closure and a census: ``bim_usd.py`` and ``stage_truth/census.py``."""
    from ..stage_truth import census
    h = hashlib.sha256()
    for f in (TOOL, Path(census.__file__)):
        h.update(f.name.encode() + b"\n" + Path(f).read_bytes())
    return h.hexdigest()


def pin_stage(area: str, building: str, dataset: Path, work: Path, *,
              token: Optional[str] = None, extra_dirs: Iterable[Path] = (), index: Optional[dict] = None,
              log: Callable[[str], None] = print) -> Tuple[dict, List[dict]]:
    """The ``stage`` block and the closure rows of a BIM area, from a local copy of the corpus (``dataset``; a file it
    lacks comes from the Hub with ``token``): the building's finished rung (``finished_rung``), its stage root the
    v0.2.1 roots folder's (``w0_index``, ``stage_root``) on the RUNGS.tsv root as its base (``pin_on_base``), its
    closure crawled by ``bim_usd.crawl`` with the framework's own pxr (the files it needs extracted into ``work`` and
    the crawl run again until it needs none), each binary layer with the lab prefix rewritten by ``bim_usd.remap`` (its
    bytes and the pxr version pinned), each row's source, sha256 and remap. Refused: a file whose sha256 is not its
    index's, a path the corpus does not hold (but Kit's MDL modules, ``BUILTIN_MDL``; and what an MDL file names,
    recorded), a truth-tree path (``gt_problems``) other than the W0 rung's own final layer, a row outside the store or
    the corpus, a new root that does not hold its base unchanged (``base_problems``). ``stage_sha256`` stays None until
    a first install measures it. ``index``: the ``w0_index`` already read."""
    index = w0_index(dataset) if index is None else index
    w0 = finished_rung(index, building)
    stage, rows = pin_on_base(area, w0, (w0["rung"],), index, dataset, work, token=token, extra_dirs=extra_dirs,
                              log=log)
    return {"w0": w0, **stage}, rows


BASE_RULE = ("the new root's closure holds the base root at its logical path with its pinned sha256, and every row of "
             "the base root's own closure (crawled by the same rule from the same index) unchanged in every column: "
             "the new stage is the base stage plus files")


def base_problems(rows: List[dict], base_rows: List[dict], base_root: str, base_sha256: str) -> List[str]:
    """Why a new root's closure ``rows`` is not its base stage plus files (``BASE_RULE``), empty when it is: the base
    root missing or of another sha256, a row of the base closure ``base_rows`` missing (removed) or with another value
    in any column (replaced)."""
    new = {r["path"]: r for r in rows}
    out = []
    got = new.get(base_root)
    if got is None:
        out.append(f"it does not compose the base root {base_root}")
    elif got["source_sha256"] != base_sha256:
        out.append(f"its base root {base_root} has sha256 {got['source_sha256'][:12]}, the pin is {base_sha256[:12]}")
    removed = sorted(r["path"] for r in base_rows if r["path"] not in new)
    replaced = sorted(r["path"] for r in base_rows if r["path"] in new and new[r["path"]] != r)
    if removed:
        out.append(f"{len(removed)} file(s) of the base stage are not in it (first {removed[:3]})")
    if replaced:
        out.append(f"{len(replaced)} file(s) of the base stage are replaced in it (first {replaced[:3]})")
    return out


def pin_on_base(area: str, entry: dict, gt_rungs: Iterable[str], index: dict, dataset: Path, work: Path, *,
                token: Optional[str] = None, extra_dirs: Iterable[Path] = (),
                log: Callable[[str], None] = print) -> Tuple[dict, List[dict]]:
    """``pin_root`` of ``entry``'s root; for an entry on a roots folder (``on_roots``: it has ``base_root``), its base
    root is crawled too, by the same rule from the same index (the files already extracted are not extracted again),
    and the pin refused unless the new closure is the base closure plus files (``base_problems``). The stage block
    then records the comparison (``base``: the base root, its closure's row count and the sha256 of its closure list as
    ``closure_bytes`` writes it, so it can be set beside a closure list pinned before, and the paths added)."""
    gt_rungs = tuple(gt_rungs)
    stage, rows = pin_root(area, entry["root"], gt_rungs, index, dataset, work, token=token, extra_dirs=extra_dirs,
                           log=log)
    if "base_root" not in entry:
        return stage, rows
    _, base_rows = pin_root(area, entry["base_root"], gt_rungs, index, dataset, work, token=token,
                            extra_dirs=extra_dirs, log=log)
    bad = base_problems(rows, base_rows, entry["base_root"], entry["base_root_sha256"])
    if bad:
        raise SceneError(f"bim:{area}: the root {entry['root']} is not its base stage plus files ({BASE_RULE}): "
                         + "; ".join(bad))
    held = {r["path"] for r in base_rows}
    stage["base"] = {"root": entry["base_root"], "root_sha256": entry["base_root_sha256"], "rows": len(base_rows),
                     "closure_sha256": hashlib.sha256(closure_bytes(base_rows)).hexdigest(),
                     "added": sorted(r["path"] for r in rows if r["path"] not in held), "rule": BASE_RULE}
    return stage, rows


def pin_root(area: str, start: str, gt_rungs: Iterable[str], index: dict, dataset: Path, work: Path, *,
             token: Optional[str] = None, extra_dirs: Iterable[Path] = (),
             log: Callable[[str], None] = print) -> Tuple[dict, List[dict]]:
    """The closure of one root layer (``start``, its lab-relative logical path) over ``index`` (``corpus_index``):
    ``pin_stage``'s rule for any root of the corpus (a W0 stage, a world rung's stage, ``bim_rungs``). ``gt_rungs``:
    the rungs whose own final layer, exactly ``gt/<rung>/roots/<rung>_final.usda``, the root may compose (every other
    ``gt`` path refused). Returns the stage block without its ``w0`` and the closure rows."""
    gt_rungs = tuple(gt_rungs)
    loose_from = index.get("loose_from") or {}
    loose_dirs = sorted(set(loose_from.values())) or [LADDER]
    fetch = Fetcher(dataset, token, work / "downloads", log=log)
    files = work / "files"
    sha = {**index["loose"], **{p: a["sha256"] for p, a in index["asset"].items()}}
    dirs = [files, *(Path(dataset) / d for d in loose_dirs), *map(Path, extra_dirs)]
    job = {"lab": LAB, "links": index["links"], "sha": sha, "start": start, "dirs": [str(d) for d in dirs]}
    for round_ in range(1, 40):
        out = run_tool("crawl", job)
        if out["sha_mismatch"]:
            raise SceneError(f"bim:{area}: files of another sha256 than the corpus's index: {out['sha_mismatch'][:3]}")
        need = out["need"]
        log(f"bim:{area}: crawl round {round_}: {len(out['visited'])} paths, {len(need)} files to extract")
        if not need:
            break
        wanted_files = [(f"{loose_from.get(p, LADDER)}/{p}", index["loose"][p]) for p in need
                        if not (p in index["asset"] and index["asset"][p]["shard"]) and p in index["loose"]]
        wanted_files += sorted({(index["asset"][p]["shard"], index["shards"][index["asset"][p]["shard"]]["sha256"])
                                for p in need if p in index["asset"] and index["asset"][p]["shard"]})
        lacking = fetch.missing(wanted_files)
        if lacking and not token:
            raise MissingFiles(lacking)
        by_shard: Dict[str, Dict[str, Path]] = {}
        for phys in need:
            if phys in index["asset"] and index["asset"][phys]["shard"]:
                by_shard.setdefault(index["asset"][phys]["shard"], {})[phys] = files / phys
            elif phys in index["loose"]:
                src, _ = fetch.get(f"{loose_from.get(phys, LADDER)}/{phys}", index["loose"][phys])
                (files / phys).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, files / phys)
            else:
                raise SceneError(f"bim:{area}: {phys} is listed by the asset release but in no shard")
        for shard, wanted in sorted(by_shard.items()):
            src, _ = fetch.get(shard, index["shards"][shard]["sha256"])
            extract_members(src, wanted, sha)
    else:
        raise SceneError(f"bim:{area}: the crawl did not settle in 40 rounds")
    absent = [a for a in out["absent"] if not BUILTIN_MDL.search(a[1])]
    from_mdl = [a for a in absent if str(a[2] or "").endswith(".mdl")]
    hard = [a for a in absent if a not in from_mdl]
    if hard:
        raise SceneError(f"bim:{area}: the closure names paths the corpus does not hold: {hard[:3]} ({len(hard)})")
    binary = sorted(k for k, v in out["lab_assets"].items() if v["binary"])
    present = {lg: ph for lg, ph in out["visited"].items() if ph in sha}
    bad_gt = sorted(set.intersection(*(set(gt_problems(set(present) | set(present.values()), r)) for r in gt_rungs))
                    if gt_rungs else gt_problems(set(present) | set(present.values()), ""))
    if bad_gt:
        raise SceneError(f"bim:{area}: the closure reaches the corpus's gt/ trees: {bad_gt[:3]}")
    crates = {}
    if binary:                                         # rewritten with pxr (bim_usd.py remap), its bytes pinned
        jobs = [{"src": str(_pinned_path(present[lg], sha[present[lg]], dirs)),
                 "dest": str(work / "remapped" / lg), "logical": lg} for lg in binary]
        res = run_tool("remap", {"lab": LAB, "files": jobs})
        for f in res["files"]:
            if set(f["found"]) != set(out["lab_assets"][f["logical"]]["paths"]):
                raise SceneError(f"bim:{area}: {f['logical']}: the pxr remap rewrote other paths than the crawl found")
            crates[f["logical"]] = (work / "remapped" / f["logical"]).read_bytes()
    rows, shards = [], {}
    for logical, phys in sorted(present.items()):
        if phys in index["asset"] and index["asset"][phys]["shard"]:
            source, member = index["asset"][phys]["shard"], phys
            shards[source] = index["shards"][source]
        else:
            source, member = f"{loose_from.get(phys, LADDER)}/{phys}", ""
        data = _pinned_bytes(phys, sha[phys], dirs)
        remap = "pxr" if logical in crates else "1" if logical in out["lab_assets"] else "0"
        installed = crates.get(logical, data)
        if remap == "1":
            installed, found = remap_text(data, logical)
            if set(found) != set(out["lab_assets"][logical]["paths"]):
                raise SceneError(f"bim:{area}: {logical}: the text remap finds {len(set(found))} lab paths, pxr "
                                 f"{len(out['lab_assets'][logical]['paths'])}")
        rows.append({"path": logical, "source": source, "member": member, "source_sha256": sha[phys],
                     "bytes": str(len(installed)), "remap": remap,
                     "sha256": hashlib.sha256(installed).hexdigest()})
    bad = path_problems(rows)
    if bad:
        raise SceneError(f"bim:{area}: the closure names paths outside the store or the corpus: {bad[:3]}")
    stage = {"remap": {"prefix": LAB, "rule": "@<prefix>/<path>@ in a text layer -> the path relative to "
                                                       "the layer's logical folder (./ or ../ first)",
                                 "binary_layers": len(crates),
                                 "pxr_version": res["pxr_version"] if crates else None,
                                 "binary_rule": None if not crates else (
                                     "the same paths through UsdUtils.ModifyAssetPaths, saved as usdc by pxr "
                                     f"{out['pxr_version']} (bim_usd.py remap; other pxr versions may write other "
                                     "bytes, which the install refuses)")},
             "archives": dict(sorted(shards.items())),
             "loose_from": loose_dirs[0] if len(loose_dirs) == 1 else loose_dirs,
             "crawl": {"pxr_version": out["pxr_version"], "tool_sha256": tool_sha256(), "arcs": out["arcs"],
                       "builtin_unresolved": sorted({posixpath.basename(a[1]) for a in out["absent"]
                                                     if BUILTIN_MDL.search(a[1])}),
                       "mdl_named_absent": len(from_mdl), "unresolved": len(out["unresolved"]),
                       "index_sha256": index["index_sha256"]},
             "stage_sha256": None}
    return stage, rows


def _pinned_path(phys: str, sha256: str, dirs: Iterable[Path]) -> Path:
    for d in dirs:
        p = Path(d) / phys
        if p.is_file() and file_sha256(p) == sha256:
            return p
    raise SceneError(f"{phys}: no copy of sha256 {sha256[:12]} in {[str(d) for d in dirs]}")


def _pinned_bytes(phys: str, sha256: str, dirs: Iterable[Path]) -> bytes:
    return _pinned_path(phys, sha256, dirs).read_bytes()


# ----- the install ----------------------------------------------------------------------------------------------------
def scene_dir(env: SceneEnv, area: str) -> Path:
    return env.store / SOURCE / RELEASE / area


def install(env: SceneEnv, area: str, *, dataset: Optional[Path] = None, force: bool = False,
            log: Callable[[str], None] = print, endpoint: Optional[str] = None) -> dict:
    """The area's W0 stage installed under ``scene_dir`` (module docstring), built beside it and moved in place only
    once every file matched its pin; returns the install's record (sizes, times, sources)."""
    doc = read_area(env, area)
    rows = read_closure(env, doc)
    bad_gt = gt_problems((r["path"] for r in rows), doc["stage"]["w0"]["rung"])
    if bad_gt:
        raise SceneError(f"bim:{area}: its closure names the corpus's gt/ trees: {bad_gt[:3]}")
    d = scene_dir(env, area)
    root = d / "root"
    if root.exists() and not force:
        raise SceneError(f"{root} exists (use --force to install it again)")
    stage = doc["stage"]
    fetch = Fetcher(dataset, env.hf_token, d.parent / "_downloads", endpoint=endpoint, log=log)
    need = [(r["source"], r["source_sha256"]) for r in rows if not r["member"]]
    need += [(s, a["sha256"]) for s, a in stage["archives"].items()]
    lacking = fetch.missing(need)
    if lacking and not env.hf_token:
        raise SceneError(f"bim:{area}: {len(lacking)} of its files come from the private Hub dataset "
                         f"{HUB_REPO}, and the HF token is not given (HF_TOKEN; or give a local copy holding them)")
    if zstd_binary() is None and stage["archives"]:
        raise SceneError("the zstd binary is not on PATH (the corpus's archives are tar.zst)")
    pinned_pxr = (stage.get("remap") or {}).get("pxr_version")
    if any(r["remap"] == "pxr" for r in rows):
        from . import bim_usd
        here = bim_usd.pxr_version()
        if pinned_pxr != here:
            raise SceneError(f"bim:{area}: its binary layers were rewritten and pinned with pxr {pinned_pxr}; this "
                             f"framework's pxr is {here}, which may write other bytes: pin the area again with it "
                             f"(./mapnav area prepare {area} --pin) or install with pxr {pinned_pxr}")
    t0 = time.time()
    staging = d / ".installing"
    shutil.rmtree(staging, ignore_errors=True)
    phys_dir, new_root = staging / "_files", staging / "root"
    try:
        by_source: Dict[str, Dict[str, Path]] = {}
        member_sha: Dict[str, str] = {}
        for r in rows:
            if r["member"]:
                by_source.setdefault(r["source"], {})[r["member"]] = phys_dir / r["member"]
                member_sha[r["member"]] = r["source_sha256"]
        for r in rows:
            if not r["member"] and not (phys_dir / r["source"]).exists():
                src, _ = fetch.get(r["source"], r["source_sha256"])
                (phys_dir / r["source"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, phys_dir / r["source"])
        for source, wanted in sorted(by_source.items()):
            src, _ = fetch.get(source, stage["archives"][source]["sha256"])
            t1 = time.time()
            extract_members(src, wanted, member_sha)
            log(f"bim:{area}: {len(wanted)} files from {source} ({time.time() - t1:.0f} s)")
        crates = [r for r in rows if r["remap"] == "pxr"]
        if crates:
            run_tool("remap", {"lab": LAB, "files": [
                {"src": str(phys_dir / (r["member"] or r["source"])), "dest": str(new_root / r["path"]),
                 "logical": r["path"]} for r in crates]})
        for r in rows:
            src = phys_dir / (r["member"] or r["source"])
            dest = new_root / r["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if r["remap"] == "pxr":
                pass                                        # written by bim_usd.py remap above, checked below
            elif r["remap"] == "1":
                data, _ = remap_text(src.read_bytes(), r["path"])
                dest.write_bytes(data)
            else:
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copyfile(src, dest)
            if file_sha256(dest) != r["sha256"]:
                raise SceneError(f"refused: {r['path']} installs as sha256 {file_sha256(dest)[:12]}, the pin is "
                                 f"{r['sha256'][:12]}")
        shutil.rmtree(phys_dir)
        if root.exists():
            shutil.rmtree(root)
        new_root.rename(root)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    total = sum((root / r["path"]).stat().st_size for r in rows)
    record = {"area": area, "release": RELEASE, "files": len(rows), "bytes": total,
              "downloaded_files": fetch.downloaded_files, "downloaded_bytes": fetch.downloaded_bytes,
              "from_local_copy": fetch.cached_files, "seconds": round(time.time() - t0, 1),
              "dataset": None if dataset is None else str(dataset)}
    write_json(d / "installed.json", record)
    return record


# ----- the checks -----------------------------------------------------------------------------------------------------
def plain_checks(root_layer: Path, files: Iterable[Path]) -> dict:
    """What plain reads tell of an installed stage: the root layer's metres per unit and up axis (its header), and
    how many layers name ``PhysicsScene`` and ``PhysicsCollisionAPI`` (text, and the token tables of binary layers)."""
    head = root_layer.read_text(errors="replace")[:20000]
    mpu = re.search(r"\bmetersPerUnit\s*=\s*([0-9.eE+-]+)", head)
    up = re.search(r'\bupAxis\s*=\s*"([XYZ])"', head)
    scenes, colliders = [], 0
    for f in files:
        if f.suffix.lower() not in (".usda", ".usd", ".usdc"):
            continue
        b = f.read_bytes()
        if b"PhysicsScene" in b:
            scenes.append(str(f))
        colliders += b.count(b"PhysicsCollisionAPI")
    return {"meters_per_unit": float(mpu.group(1)) if mpu else None, "up_axis": up.group(1) if up else None,
            "layers_naming_physics_scene": len(scenes), "collision_api_mentions": colliders}


def check_problems(plain: dict, deep: Optional[dict]) -> List[str]:
    """What must hold of a stage before Isaac may open it (refused otherwise): metres, Z up, colliders; with the pxr
    check, the stage opens and its default prim is set. A missing physics scene is reported (``physics_scene``),
    not refused here (DECISIONS fw-26)."""
    out = []
    if plain["meters_per_unit"] != 1.0:
        out.append(f"metersPerUnit is {plain['meters_per_unit']}, not 1 (metres)")
    if plain["up_axis"] != "Z":
        out.append(f"upAxis is {plain['up_axis']!r}, not Z (the Isaac frame)")
    if not plain["collision_api_mentions"]:
        out.append("no layer applies PhysicsCollisionAPI: nothing to stand on")
    if deep is not None:
        if not deep.get("opened"):
            out.append("pxr cannot open the stage")
        else:
            if deep["meters_per_unit"] != 1.0 or deep["up_axis"] != "Z":
                out.append(f"the composed stage has metersPerUnit {deep['meters_per_unit']}, up {deep['up_axis']}")
            if not deep["colliders"]:
                out.append("the composed stage has no enabled collider")
    return out


def physics_scene(plain: dict, deep: Optional[dict]) -> str:
    if deep is not None and deep.get("opened"):
        top = [p for p in deep["physics_scenes"] if p.count("/") <= 2]
        if top:
            return f"authored: {top}"
        if deep["physics_scenes"]:
            return (f"none of its own: {len(deep['physics_scenes'])} nested inside referenced props "
                    f"({deep['physics_scenes'][:2]})")
        return "none"
    return ("unknown without pxr (plain reads: " + str(plain["layers_naming_physics_scene"]) +
            " layers name PhysicsScene)")


def probe_points(env: SceneEnv, doc: dict) -> List[Tuple[float, float, float]]:
    """One inner point per room of the area's plan (its manifest's ``places.probes``), at the floor's elevation."""
    return [tuple(p) for p in ((doc.get("places") or {}).get("probes") or [])]


OBSTACLE_RULE = ("the elements of the obstacle classes (windows, furniture, MEP, workers; "
                 "mapnav_eval.stage_truth.census) must each carry a physics collider (any purpose), since map2world's "
                 "truth counts them as obstacles")


def obstacle_problems(census: Optional[dict]) -> List[str]:
    """Why a stage's obstacles bar an Isaac run: classes whose elements lack a collider (a capsule would pass through
    what the truth says blocks it), or a census not measured. Empty: none."""
    if census is None:
        return ["its obstacle classes' colliders are not measured (./mapnav area prepare <area> --force)"]
    bad = {g: r for g, r in census.items() if r["without_collider"]}
    return [f"{r['without_collider']} of its {r['elements']} {g} elements have no physics collider (e.g. "
            f"{(r['examples'] or ['?'])[0]})" for g, r in sorted(bad.items())]


ELEMENTS_RULE = ("a stage pinned on a roots folder counts, in each obstacle class, the same number of elements as its "
                 "base stage (only how many lack a collider may differ): the new root adds files, never removes or "
                 "hides an element")


def census_elements(census: Optional[dict]) -> Optional[dict]:
    """A census's element counts alone ({class: elements}), or None for a census not measured."""
    return None if census is None else {g: r["elements"] for g, r in sorted(census.items())}


def base_elements(root_dir: Path, base_root: str) -> dict:
    """The element counts per obstacle class of a base stage, measured on its root as installed under ``root_dir``
    (the new stage's root folder holds the whole base closure, ``base_problems``) with the stage check's own tool
    (``bim_usd.check``, the census ``stage_truth.census``)."""
    deep = run_tool("check", {"root": str(Path(root_dir) / base_root), "probes": [], "tolerance_m": 0.3})
    return census_elements(deep["obstacle_colliders"])


def element_problems(census: Optional[dict], base: Optional[dict]) -> List[str]:
    """Why a new stage's census breaks ``ELEMENTS_RULE`` against its base stage's element counts ``base``: a class
    whose element count differs, named with both counts (``without_collider`` is not compared). Empty: none."""
    new = census_elements(census) or {}
    base = base or {}
    return [f"{g}: {new.get(g)} elements, its base stage {base.get(g)}" for g in sorted(set(new) | set(base))
            if new.get(g) != base.get(g)]


def census_counts(census: Optional[dict]) -> Optional[dict]:
    """A census's counts alone ({class: [elements, without_collider]}), as a prepare compares them with the pin."""
    return None if census is None else {g: [r["elements"], r["without_collider"]] for g, r in sorted(census.items())}


def pinned_files(repo) -> dict:
    """One read of every pinned BIM closure of ``repo`` (each W0's closure list and each area's rungs list once, and
    each plated world's, ``bim_plates``): ``stage_roots`` {sha256 of a stage root, as the corpus ships it and as
    installed: its scene id, ``<area>``, ``<area>@<rung>`` or ``<area>@<world>+plates``}; ``members`` {sha256 of any
    file of a pinned closure, shipped and installed: the scene ids whose closure holds it}; ``roots`` {scene id: (its
    stage root's logical path, its sha256 as installed)}. An area whose records do not read is left out (as before)."""
    out = {"stage_roots": {}, "members": {}, "roots": {}}
    if repo is None:
        return out
    env = SceneEnv(repo=Path(repo))

    def hold(scene_id: str, rows: Iterable[dict], root: str, root_sha256: str) -> None:
        out["stage_roots"].setdefault(root_sha256, scene_id)
        installed = None
        for r in rows:
            for sha in (r["source_sha256"], r["sha256"]):
                held = out["members"].setdefault(sha, [])
                if scene_id not in held:
                    held.append(scene_id)
            if r["path"] == root:
                installed = r["sha256"]
                out["stage_roots"].setdefault(r["sha256"], scene_id)
        out["roots"][scene_id] = (root, installed)
    for area in area_ids(env):
        try:
            doc = read_area(env, area)
            rows = read_closure(env, doc)
        except SceneError:
            continue
        hold(area, rows, doc["stage"]["w0"]["root"], doc["stage"]["w0"]["root_sha256"])
    from . import bim_rungs
    for area in bim_rungs.areas_with_rungs(repo):
        try:
            doc = bim_rungs.read_rungs(repo, area)
            rows = bim_rungs.read_rung_rows(repo, doc)
        except SceneError:
            continue
        for rid, (_, e) in bim_rungs.rungs_of(doc).items():
            hold(f"{area}{bim_rungs.SEP}{rid}", [r for r in rows if rid in r["rungs"].split(",")], e["root"],
                 e["root_sha256"])
    from . import bim_plates
    for sid, rows, root, root_sha256 in bim_plates.pinned_closures(repo):     # the plated worlds (fw-53 (4))
        hold(sid, rows, root, root_sha256)
    return out


def pinned_roots(repo) -> Dict[str, str]:
    """{sha256 of a BIM area's W0 root layer, as installed and as the corpus ships it: the area} over the pinned
    areas of ``repo`` (empty without one), and of each pinned world rung's root: ``<area>@<rung>`` (``bim_rungs``):
    the stage roots of ``pinned_files``."""
    return pinned_files(repo)["stage_roots"]


def closure_refusal(path, sha256: str, named: Optional[str], index: dict) -> Optional[str]:
    """Why a stage file is refused because it is not the pinned stage root it must be, or None. A file of a pinned BIM
    closure (the base root, an inner whole-floor root, a scene layer: each the scene without the rest of it, such as
    its collider layers) is an Isaac stage only as that pin's stage root. A manifest naming a pinned BIM scene
    (``named``, its ``mapnav_scene.scene``) must open that scene's stage root, as shipped or installed (a wrapper over
    a pinned file is refused too); one that names none may open any pin's stage root, which is then judged by the rule
    as before. A file of no pin, under a manifest that names no BIM scene, is not matched here. ``index``:
    ``pinned_files``."""
    scene = named[len(SOURCE) + 1:] if isinstance(named, str) and named.startswith(f"{SOURCE}:") else None
    owner = index["stage_roots"].get(sha256)
    held = index["members"].get(sha256, [])
    if scene is not None and (scene in index["roots"] or owner is not None):
        if owner == scene:
            return None
        target = scene if scene in index["roots"] else owner
    elif owner is not None or not held:
        return None
    else:
        target = held[0]
    if owner is not None:
        what = f"the stage root of {SOURCE}:{owner}, not of {SOURCE}:{scene}"
    elif held:
        what = (f"a file of the pinned stage {SOURCE}:{', '.join(held[:3])} that is not its stage root (a part of the "
                "scene without the rest of it, such as its collider layers)")
    else:
        what = f"not the stage root of {SOURCE}:{scene} (a file of no pin, under a manifest that names that scene)"
    return (f"{path}: this file is {what}, and is never an Isaac stage: open the pinned stage root "
            f"{index['roots'].get(target, (None,))[0]} of {SOURCE}:{target} instead (./mapnav area prepare)")


def pinned_identity(area_manifest, repo) -> Optional[Tuple[str, Optional[str]]]:
    """(the pinned BIM scene an area manifest runs, that scene's pinned stage identity from ``repo``'s records, None
    when not measured yet), or None for a manifest of no pinned BIM scene: the scene it names (``mapnav_scene.scene``
    ``bim:<area>`` or ``bim:<area>@<rung>``) when that scene is pinned, else the scene whose stage root its stage file
    is (``pinned_roots``). What the server checks the loaded stage against (``sim.world.loaded_stage_problem``)."""
    doc = read_json(area_manifest) if area_manifest else None
    if not isinstance(doc, dict) or repo is None:
        return None
    named = str((doc.get(MANIFEST_KEY) or {}).get("scene") or "")
    index = pinned_files(repo)
    scene = named[len(SOURCE) + 1:] if named.startswith(f"{SOURCE}:") else None
    if scene not in index["roots"]:
        scene = None
        stage = doc.get("isaac_stage")
        for p in ((Path(stage), Path(area_manifest).parent / stage) if stage else ()):
            if p.is_file():
                scene = index["stage_roots"].get(file_sha256(p))
                break
    if scene is None:
        return None
    from . import bim_plates, bim_rungs
    env = SceneEnv(repo=Path(repo))
    if bim_plates.split(scene) is not None:                     # a plated world (fw-53 (4)): its own pin
        return scene, bim_plates.stage_sha256(Path(repo), scene)
    if bim_rungs.SEP in scene:
        area, rid = bim_rungs.split_scene(scene)
        return scene, bim_rungs._entry(bim_rungs.read_rungs(Path(repo), area), rid)[1].get("stage_sha256")
    return scene, read_area(env, scene)["stage"].get("stage_sha256")


def prepared_manifest_problem(scene_id: str, area_manifest, env: SceneEnv) -> Optional[str]:
    """Why an area manifest is not the prepared manifest of the BIM scene ``scene_id`` in this machine's scene store
    (the same real file, links resolved), or None: a building floor runs on the stage its prepare installed."""
    want = scene_dir(env, scene_id) / "manifest.json"
    if area_manifest is not None and os.path.realpath(area_manifest) == os.path.realpath(want):
        return None
    return (f"a building floor runs on its pinned stage only: {area_manifest} is not the prepared manifest of "
            f"{SOURCE}:{scene_id} in this machine's scene store ({want}; ./mapnav area prepare)")


def pinned_stage_problem(scene_id: str, area_manifest, repo) -> Optional[str]:
    """Why an area manifest does not open the pinned stage root of the BIM scene ``scene_id`` (an area, or
    ``<area>@<rung>``) as installed, by its sha256, or None: a building floor runs on its pinned stage only (the
    runner's check of a profile's ``area_manifests`` entry and of a stage rung's manifest)."""
    root, installed = pinned_files(repo)["roots"].get(scene_id, (None, None))
    if root is None or installed is None:
        return f"{SOURCE}:{scene_id} pins no stage here (./mapnav area prepare)"
    doc = read_json(area_manifest) if area_manifest else None
    stage = doc.get("isaac_stage") if isinstance(doc, dict) else None
    found = None
    for p in ((Path(stage), Path(area_manifest).parent / stage) if stage else ()):
        if p.is_file():
            found = p
            break
    if found is not None and file_sha256(found) == installed:
        return None
    return (f"a building floor runs on its pinned stage only: {area_manifest} opens "
            f"{stage if found is None else found}, not the pinned stage root {root} of {SOURCE}:{scene_id} as "
            f"installed (sha256 {installed[:12]}; ./mapnav area prepare)")


def area_refusal(area: str, repo) -> Optional[str]:
    """Why an Isaac run of the BIM area ``area`` is refused (its pinned obstacle census), or None. ``area`` may name
    a world rung's stage, ``<area>@<rung>`` (``bim_rungs``): one rule for every BIM run, refused when the area's W0
    census or the rung's own has elements without a collider (or either was not measured), so a rung whose own census
    is clean is still refused while its area's W0 is not. A plated world, ``<area>@<world>+plates`` (``bim_plates``),
    is refused as its base is: its plates add no census element (its prepare checks its census is its base's)."""
    from . import bim_plates, bim_rungs
    try:
        plated = bim_plates.split(area)
    except SceneError as exc:
        return f"bim:{area}: {exc}"
    if plated is not None:
        return area_refusal(bim_plates.base_scene_id(*plated), repo)
    problems = []
    try:
        base = area
        if bim_rungs.SEP in area:
            base, rid = bim_rungs.split_scene(area)
            problems += [f"the rung's own: {p}" for p in obstacle_problems(
                bim_rungs._entry(bim_rungs.read_rungs(Path(repo), base), rid)[1].get("obstacle_colliders"))]
        w0 = obstacle_problems(read_area(SceneEnv(repo=Path(repo)), base)["stage"].get("obstacle_colliders"))
        problems = [f"its area's W0: {p}" for p in w0] + problems if base != area else w0
    except SceneError as exc:
        return f"bim:{area}: {exc}"
    if not problems:
        return None
    return (f"bim:{area}: its stage is refused for an Isaac run until a stage with those colliders is pinned "
            f"({OBSTACLE_RULE}): " + "; ".join(problems))


def start_allowance(manifest_doc) -> Optional[Dict]:
    """The start allowance of a BIM stage (``START_ALLOWANCE``, fw-59) when ``manifest_doc`` (an area manifest's JSON)
    is a stage of the family (its ``mapnav_scene`` names family bim-usd), else None."""
    if not isinstance(manifest_doc, dict):
        return None
    scene = manifest_doc.get(MANIFEST_KEY)
    if isinstance(scene, dict) and scene.get("family") == FAMILY:
        return dict(START_ALLOWANCE)
    return None


def run_refusal(area_manifest, repo=None) -> Optional[str]:
    """Why an Isaac run on this area manifest is refused, or None. A manifest is a BIM stage's when its provenance
    names the family (``mapnav_scene.family`` bim-usd) or when its ``isaac_stage`` is the root layer of a pinned BIM
    area (its sha256, as installed or as shipped: so a profile's ``area_manifests`` entry or a hand-written manifest
    pointing at a BIM root is caught too, ``repo`` the repository whose ``data/bim`` pins them). Such a stage whose
    obstacle classes lack colliders (its area's pinned census, and the manifest's own when it has one) or was never
    counted is refused until a stage with those colliders is pinned (DECISIONS fw-26). A manifest whose stage is a
    file of a pinned closure other than the stage root of the scene it names (``closure_refusal``: the base root, an
    inner root, a layer) is refused first, whatever it names or counts. Any other manifest: None."""
    doc = read_json(area_manifest) if area_manifest else None
    if not isinstance(doc, dict):
        return None
    scene = doc.get(MANIFEST_KEY) or {}
    area = None
    stage = doc.get("isaac_stage")
    if stage and repo is not None:                # as the backend opens it, or beside the manifest
        roots = None
        for path in (Path(stage), Path(area_manifest).parent / stage):
            if path.is_file():
                index = pinned_files(repo) if roots is None else index
                roots = index["stage_roots"]
                sha = file_sha256(path)
                part = closure_refusal(path, sha, scene.get("scene"), index)    # only a stage root is a stage
                if part:
                    return part
                area = area or roots.get(sha)
    named = scene.get("family") == FAMILY
    if area is None and not named:
        return None
    if area is None and repo is not None and str(scene.get("scene") or "").startswith(f"{SOURCE}:"):
        area = str(scene["scene"])[len(SOURCE) + 1:]       # named, its root not found here: the area (or rung) it names
    problems = []
    if area is not None:
        why = area_refusal(area, repo)
        if why:
            return why
    if named:
        problems = obstacle_problems((scene.get("checks") or {}).get("obstacle_colliders"))
    if not problems:
        return None
    return (f"{scene.get('scene') or area}: its stage is refused for an Isaac run until a stage with those colliders "
            f"is pinned ({OBSTACLE_RULE}): " + "; ".join(problems))


# ----- the scene source -----------------------------------------------------------------------------------------------
def prepare(scene_id: str, env: SceneEnv, *, force: bool = False, gpu_hold: Optional[GpuHold] = None,
            log=print, dataset: Optional[Path] = None, endpoint: Optional[str] = None) -> Path:
    """The scene's manifest for this machine: the stage installed (``install``; again only with ``force`` or when it is
    missing), its identity measured and checked against the pin, the checks run, then ``manifest.json``. No GPU."""
    from . import bim_plates, bim_rungs
    if bim_plates.split(scene_id) is not None:                   # a plated world (fw-53 (4)): its base prepared first
        return bim_plates.prepare(scene_id, env, force=force, log=log)
    if bim_rungs.split_scene(scene_id) is not None:              # a world rung's stage (P26 part B)
        return bim_rungs.prepare(scene_id, env, force=force, log=log, dataset=dataset, endpoint=endpoint)
    doc = read_area(env, scene_id)
    d = scene_dir(env, scene_id)
    root_layer = d / "root" / doc["stage"]["w0"]["root"]
    if force or not root_layer.is_file() or read_json(d / "installed.json") is None:
        install(env, scene_id, dataset=dataset, force=True, log=log, endpoint=endpoint)
    rows = read_closure(env, doc)
    pinned = doc["stage"].get("stage_sha256")
    ident, checks = measure(scene_id, d, root_layer, rows, pinned, doc["stage"].get("obstacle_colliders"),
                            probe_points(env, doc), doc["stage"]["closure"]["sha256"])
    write_json(d / "manifest.json", {
        "isaac_stage": str(root_layer),
        MANIFEST_KEY: {"scene": f"{SOURCE}:{scene_id}", "family": FAMILY, "release": RELEASE, "repo": HUB_REPO,
                       "revision": REVISION, "building": doc["corpus"]["building"], "storey": doc["corpus"]["storey"],
                       "rung": doc["stage"]["w0"]["rung"], "root_sha256": doc["stage"]["w0"]["root_sha256"],
                       "stage_sha256": ident["stage_sha256"], "stage_pinned": pinned is not None,
                       "closure_sha256": doc["stage"]["closure"]["sha256"], "checks": checks}})
    log(f"bim:{scene_id}: stage {ident['stage_sha256'][:12]} ({ident['files']} files); {checks['physics_scene']}")
    return d / "manifest.json"


def render_in_stack(root_layer: Path) -> dict:
    """Whether the root layer or any layer of its own stack holds a prim spec at or under /Render
    (``sim.doors.render_in_stack``): if one does, every ``open_door`` on Isaac would be refused ``no_geometry`` (the
    door policy's line of sight accepts Kit's render writes only where no layer of the stack holds /Render). Recorded in
    ``prepared.json`` (``checks.render_in_stack``) and reported by the area check."""
    from ..sim.doors import render_in_stack as held
    try:
        return held(root_layer)
    except (ImportError, OSError, RuntimeError) as exc:
        raise SceneError(f"bim: the /Render check of {root_layer}: {type(exc).__name__}: {exc}") from None


def measure(scene_id: str, d: Path, root_layer: Path, rows: List[dict], pinned: Optional[str],
            pinned_census: Optional[dict], probes, closure_sha256: str) -> Tuple[dict, dict]:
    """An installed stage's identity (checked against ``pinned`` when given) and its offline checks (``plain_checks``,
    ``bim_usd.check`` at ``probes``, the obstacle census, checked against ``pinned_census`` when given; whether a layer
    of the root's own stack holds /Render, ``render_in_stack``), written to
    ``d/prepared.json``; ``SceneError`` with every problem. One rule for a W0 stage and a world rung's (``bim_rungs``)."""
    t0 = time.time()
    ident = stage_identity(root_layer, cache_dir=d / "_cache")
    if pinned is not None and ident["stage_sha256"] != pinned:
        raise SceneError(f"bim:{scene_id}: the installed stage has identity {ident['stage_sha256'][:12]}, the manifest "
                         f"pins {pinned[:12]}")
    plain = plain_checks(root_layer, [d / "root" / r["path"] for r in rows])
    deep = run_tool("check", {"root": str(root_layer), "probes": probes, "tolerance_m": 0.3})
    problems = check_problems(plain, deep)
    if pinned_census is not None and census_counts(deep["obstacle_colliders"]) != census_counts(pinned_census):
        problems.append(f"its obstacle census {census_counts(deep['obstacle_colliders'])} is not the pinned "
                        f"{census_counts(pinned_census)}")
    if problems:
        raise SceneError(f"bim:{scene_id}: " + "; ".join(problems))
    covered = None if deep is None else sum(p["covered"] for p in deep["probes"])
    checks = {"plain": plain, "pxr": None if deep is None else {k: deep[k] for k in (
        "pxr_version", "meters_per_unit", "up_axis", "default_prim", "colliders", "colliders_disabled", "tolerance_m",
        "physics_scenes")} | {"composition_errors": len(deep["composition_errors"] or []),
                              "rooms_with_floor_collider": f"{covered} of {len(deep['probes'])}"},
              "physics_scene": physics_scene(plain, deep),
              "obstacle_colliders": None if deep is None else deep["obstacle_colliders"],
              "render_in_stack": render_in_stack(root_layer)}
    write_json(d / "prepared.json", {"stage_sha256": ident["stage_sha256"], "identity": ident, "checks": checks,
                                     "closure_sha256": closure_sha256,
                                     "seconds_identity_and_checks": round(time.time() - t0, 1)})
    return ident, checks


def _ready(env: SceneEnv, area: str, doc: dict) -> List[str]:
    d = scene_dir(env, area)
    man, prep = read_json(d / "manifest.json"), read_json(d / "prepared.json")
    if man is None or prep is None:
        return [f"not installed here (./mapnav area prepare {area})"]
    pinned = doc["stage"].get("stage_sha256")
    if prep.get("closure_sha256") != doc["stage"]["closure"]["sha256"]:
        return [f"installed from another closure (./mapnav area prepare {area} --force)"]
    if pinned is not None and prep.get("stage_sha256") != pinned:
        return [f"its stage is not the pinned one (./mapnav area prepare {area} --force)"]
    if not Path(man.get("isaac_stage", "")).is_file():
        return ["its root layer is missing"]
    return []


def scenes(env: SceneEnv) -> List[Scene]:
    out = []
    for area in area_ids(env):
        try:
            doc = read_area(env, area)
        except SceneError as exc:
            out.append(Scene(name=f"{SOURCE}:{area}", source=SOURCE, id=area, kind="BIM floor (not pinned)",
                             state="missing", problems=[str(exc)]))
            continue
        p = _ready(env, area, doc)
        out.append(Scene(name=f"{SOURCE}:{area}", source=SOURCE, id=area,
                         kind=f"BIM floor ({doc['corpus']['building']} {doc['corpus']['storey']}, indoor)",
                         state="ready" if not p else "needs prepare",
                         manifest=str(scene_dir(env, area) / "manifest.json") if not p else None, problems=p))
    from . import bim_plates, bim_rungs
    # the areas' world rungs (P26 part B) and their plated worlds (fw-53 (4))
    return out + bim_rungs.scenes(env) + bim_plates.scenes(env)


def catalog_problems(env: SceneEnv) -> List[str]:
    return [] if env.repo is not None else ["no repository given (its data/bim/ pins the BIM scenes)"]


EPISODE_START = "episode start"               # a start pose of one of the floor's pinned episodes
ROOM_POINT = "room point"                     # a room's inner point of the manifest (``places.probes``): no episode's
ROOM_POINT_YAW_DEG = 0.0                      # a room point faces along +x


def floor_box(doc: dict) -> Optional[Tuple[Tuple[float, float, float, float], Tuple[float, float]]]:
    """(region (xmin, xmax, ymin, ymax), band (zmin, zmax)) of a floor, as its manifest pins it with G*
    (``gstar.floor_box``: the plan picture's extent, the storey's elevation - 1 m to + 3 m;
    ``mapnav_runner.bim_episodes.floor_box``), or None when the manifest pins none."""
    box = (doc.get("gstar") or {}).get("floor_box") or {}
    region, band = box.get("region_xy"), box.get("band_z")
    if not (isinstance(region, list) and len(region) == 4 and isinstance(band, list) and len(band) == 2):
        return None
    return tuple(float(v) for v in region), tuple(float(v) for v in band)


def outside_box(start: Start, box) -> bool:
    """Whether a start lies outside a floor's box (``floor_box``): x, y outside its region, or a given z outside its
    band (a start without z is judged on x and y)."""
    (x0, x1, y0, y1), (z0, z1) = box
    x, y, z, _ = start
    return not (x0 <= x <= x1 and y0 <= y <= y1) or (z is not None and not z0 <= z <= z1)


def _coordinate(scene_id: str, kind: str, i: int, key: str, value, *, may_be_none: bool = False) -> Optional[float]:
    """One coordinate of start ``i`` of a kind, a finite number (``None`` only where ``may_be_none``: an episode
    start's z), else refused in one sentence naming the kind, the start's index and the fault (never the value)."""
    if value is None and may_be_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fault = "is missing" if value is None else "is not a number"
    elif not math.isfinite(value):
        fault = "is not finite"
    else:
        return float(value)
    raise SceneError(f"bim:{scene_id}: {kind} {i} of its floor: its {key} {fault}: refused")


def labelled_starts(scene_id: str, env: SceneEnv, k: int = 3) -> List[Tuple[Start, str]]:
    """Up to ``k`` starts of a BIM floor, each with what it is (``EPISODE_START`` or ``ROOM_POINT``):

    - first the distinct start poses (x, y, z) of the floor's pinned episodes, in the episodes' order, (x, y, z,
      yaw_deg) as the episode row gives them, z the height of the G* node the start stands on. They are evaluation-side
      truth: read through ``env.episode_starts`` (the runner gives its truth reader, which serves only the episode
      file the manifest pins, checked and not stale), never printed here and never handed to a method (the probe
      starts none); a floor that pins episodes without a reader given is refused, never served room points instead;
    - then, while fewer than ``k``, the room points of the manifest (``places.probes``: one inner point per room of the
      plan, at the storey's elevation), facing along +x (``ROOM_POINT_YAW_DEG``).

    A world rung, ``<area>@<rung>`` (``bim_rungs``), is its floor at another stage: it has its floor's starts (a start
    where the rung's stage has no floor is the probe's spawn check to report, never filtered here); so has a plated
    world, ``<area>@<world>+plates`` (``bim_plates``). Refused: a rung or plated world not pinned; a floor with neither
    episodes nor room points; a floor whose manifest pins no box (``floor_box``); a start outside its floor's box (the
    whole pin is checked, not only the first ``k``), named by its kind and count; a malformed start (an episode row's
    x, y or yaw_deg missing, not a number or not finite, its z not finite; a room point not three finite numbers),
    named by its kind, index and fault (``_coordinate``)."""
    from . import bim_plates, bim_rungs
    area = scene_id
    plated = bim_plates.split(scene_id)
    split = None if plated is not None else bim_rungs.split_scene(scene_id)
    if plated is not None:
        area, world = plated
        bim_plates.world_entry(bim_plates.read_record(env, area), world)  # refused unless the plated world is pinned
    elif split is not None:
        area, rid = split
        bim_rungs._entry(bim_rungs.read_rungs(env, area), rid)            # refused unless the rung is pinned
    doc = read_area(env, area)
    pinned = int((doc.get("episodes") or {}).get("rows") or 0)
    episodes: List[Start] = []
    if pinned:
        if env.episode_starts is None:
            raise SceneError(f"bim:{scene_id}: its floor {area} pins {pinned} episodes, whose starts only the "
                             "evaluation side's truth reader gives, and none was given (the runner's scene "
                             "environment gives it)")
        rows = list(env.episode_starts(area))
        if len(rows) != pinned:
            raise SceneError(f"bim:{scene_id}: the truth reader gives {len(rows)} episodes of {area}, its manifest "
                             f"pins {pinned}")
        seen = set()
        for i, r in enumerate(rows):
            r = r if isinstance(r, dict) else {}
            s = tuple(_coordinate(scene_id, EPISODE_START, i, key, r.get(key), may_be_none=key == "z")
                      for key in ("x", "y", "z", "yaw_deg"))
            if s[:3] not in seen:
                seen.add(s[:3])
                episodes.append(s)
    rooms = []
    for i, p in enumerate((doc.get("places") or {}).get("probes") or []):
        if not isinstance(p, (list, tuple)) or len(p) != 3:
            raise SceneError(f"bim:{scene_id}: {ROOM_POINT} {i} of its floor is not three numbers x, y, z: refused")
        rooms.append((*(_coordinate(scene_id, ROOM_POINT, i, key, v) for key, v in zip("xyz", p)),
                      ROOM_POINT_YAW_DEG))
    if not episodes and not rooms:
        raise SceneError(f"bim:{scene_id}: its floor {area} pins no episodes and no room points: no starts (give "
                         "them: --start x,y,z|auto,yaw)")
    box = floor_box(doc)
    if box is None:
        raise SceneError(f"bim:{scene_id}: its floor {area} pins no floor box (gstar.floor_box; ./mapnav area draw "
                         f"{area} --pin), so no start can be checked to lie on it")
    for kind, group in ((EPISODE_START, episodes), (ROOM_POINT, rooms)):
        out = sum(outside_box(s, box) for s in group)
        if out:
            raise SceneError(f"bim:{scene_id}: {out} of its floor's {len(group)} {kind}s lie outside the floor's box "
                             "(gstar.floor_box): refused, a start must lie on the floor it is for")
    labelled = [(s, EPISODE_START) for s in episodes] + [(s, ROOM_POINT) for s in rooms]
    return labelled[:max(0, int(k))]


def starts(scene_id: str, env: SceneEnv, k: int = 3) -> List[Start]:
    """Up to ``k`` starts of a BIM floor or of a world rung of it (``labelled_starts``: its episodes' distinct starts,
    then its room points)."""
    return [s for s, _ in labelled_starts(scene_id, env, k)]


def fetch(env: SceneEnv, **kw) -> dict:
    """Every pinned BIM stage installed (``prepare`` of each; the files from the Hub, HF token from ``HF_TOKEN``)."""
    return {area: str(prepare(area, env, log=kw.get("log", print))) for area in area_ids(env)}
