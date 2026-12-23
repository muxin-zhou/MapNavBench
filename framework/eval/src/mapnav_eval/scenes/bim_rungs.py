"""The world rungs of a BIM area as whole stages (P26 part B, fw-26): the scenes ``bim:<area>@<rung>``.

A BIM area's W0 is its finished, intact floor (``scenes.bim``). Its two ladders give the other rungs, each a whole
pinned stage of the same floor: the **construction** ladder (v0.2: the floor's other construction snapshots, earlier
and furnished, RUNGS.tsv ``t<k>``; rung id ``t<k>`` as the corpus spells it; each rung's stage root its v0.2.1 root,
``ladder_release/v02p1``, on its RUNGS.tsv root as its base, as the W0's: ``bim.on_roots``) and the **earthquake**
ladder (v0.1: the
finished floor at each shaking level the corpus ships, rung id ``pga<level>``, e.g. ``pga0.375``; it installs on
ladder_release v01 and asset releases v1-v4, its INSTALL.md). The map, the design plan, is the same at every rung.

What a rung's stage is made of is pinned in the repository, never looked up: ``data/bim/rungs_<area>.json``
(``mapnav.bim_rungs/1``: per ladder, per rung its corpus rung, root and root sha256, stage identity, obstacle census,
archives) and ``data/bim/rungs_<area>.tsv`` (``RUNG_COLUMNS``: the closure rows of all its rungs, one row per distinct
file, its ``rungs`` column naming the rungs that compose it). Both are written by ``pin`` (a maintainer's job, from a
local copy of the corpus) with ``scenes.bim.pin_on_base``, the W0 stage's own crawl, remap, pxr, truth-tree and
base rule.

The install shares files across stages (``install``): every installed file (after the remap) is stored once, by its
sha256, in the release's content store (``<store>/bim/<release>/_cas/<sha[:2]>/<sha256>``), and each rung's root
(``<store>/bim/<release>/<area>@<rung>/root/``, at the logical paths its layers name) holds hard links into it, so 49 +
19 stages of about 3 GB each take the disk of their distinct files only. The W0 installs seed the store by hard link
(each file checked against its pin first: a cache is never trusted). A file comes from the store, else a local copy
of the corpus (``dataset``, checked), else the Hub at the pinned revision (checked).

``prepare`` then measures what ``scenes.bim.measure`` measures of a W0 stage (identity against the pin, the offline
checks, the obstacle census against the pin) and writes the rung's Isaac area manifest; an Isaac run on it is refused
while its census elements lack colliders (``scenes.bim.run_refusal``: the manifest names the family; the rung roots are
among the pinned roots).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from ..provenance import file_sha256
from . import bim
from .base import MANIFEST_KEY, Scene, SceneEnv, SceneError, read_json, write_json

SCHEMA = "mapnav.bim_rungs/1"
RUNG_COLUMNS = bim.CLOSURE_COLUMNS + ("rungs",)
SEP = "@"                                            # bim:<area>@<rung>
CAS = "_cas"
_VERIFIED: set = set()       # store files checked in this process (an install of many stages hashes each file once)


@dataclass(frozen=True)
class Ladder:
    """Where a ladder's stages come from: its loose folders (the first one's RUNGS.tsv lists the rungs), the asset
    releases they install on (the ladder's INSTALL.md) and its roots folder (``roots``, one of the loose folders, or
    None): with one, a rung's stage root is that folder's ``final`` root of the rung, on the RUNGS.tsv root as its base
    (``bim.on_roots``, ``bim.pin_on_base``)."""
    name: str
    loose: Tuple[str, ...]
    assets: Tuple[str, ...]
    roots: Optional[str] = None


LADDERS = {
    "construction": Ladder("construction", bim.W0_LOOSE, bim.ASSET_RELEASES, bim.ROOTS),
    # unchanged by v0.2.1: its one eq root there (eq_lake_pga_0.65) is not pinned (docs/KNOWN_GAPS.md)
    "earthquake": Ladder("earthquake", ("eq_ladder_release/v01", "ladder_release/v01"), ("v1", "v2", "v3", "v4")),
}


# ----- the corpus's rungs ---------------------------------------------------------------------------------------------
def rung_id(ladder: str, row: dict) -> str:
    """A rung's id within its area: ``t<k>`` (construction, the corpus's own spelling) or ``pga<level>`` (earthquake,
    the level as RUNGS.tsv writes it)."""
    if ladder == "construction":
        rid = row["rung"].rsplit("_", 1)[-1]
        if not (rid.startswith("t") and rid[1:].isdigit()):
            raise SceneError(f"construction rung {row['rung']!r} does not end in t<k>")
        return rid
    pga = row["pga"].strip()
    try:
        if float(pga) < 0:
            raise ValueError
    except ValueError:
        raise SceneError(f"earthquake rung {row['rung']!r}: PGA {pga!r} is not a level") from None
    return "pga" + pga


def ladder_rungs(index: dict, ladder: str, building: str) -> List[dict]:
    """The rungs of ``building`` on ``ladder`` from its RUNGS.tsv (the construction ladder's finished rung, which is W0,
    left out), in the ladder's order: construction by k, earthquake by PGA. With a roots folder in the index (the
    construction ladder's), each rung's root is that folder's (``bim.on_roots``: the RUNGS.tsv root kept as its
    base)."""
    out = []
    for r in index["rungs"]:
        if r["building"] != building or (ladder == "construction" and r["kind"] == "finished"):
            continue
        if not r["final_root"].startswith(bim.LAB + "/"):
            raise SceneError(f"{r['rung']}: its final root {r['final_root']} is not under the lab prefix")
        entry = bim.on_roots(index, {"id": rung_id(ladder, r), "corpus_rung": r["rung"],
                                     "root": r["final_root"][len(bim.LAB) + 1:],
                                     "root_sha256": r["final_root_sha256"]}, r["rung"])
        if ladder == "construction":
            entry.update(kind=r["kind"], k=int(r["k"]))
        else:
            entry.update(kind="earthquake", pga=float(r["pga"]))
        out.append(entry)
    out.sort(key=lambda e: e["k"] if ladder == "construction" else e["pga"])
    ids = [e["id"] for e in out]
    if len(set(ids)) != len(ids):
        raise SceneError(f"{building}: two {ladder} rungs share an id ({ids})")
    return out


# ----- the pinned records ---------------------------------------------------------------------------------------------
def rungs_path(env_or_repo, area: str, suffix: str = ".json") -> Path:
    repo = env_or_repo.repo if isinstance(env_or_repo, SceneEnv) else env_or_repo
    if repo is None:
        raise SceneError("the BIM rungs are pinned in the repository (data/bim/), and no repository was given")
    return Path(repo) / bim.MANIFEST_DIR / f"rungs_{area}{suffix}"


def rungs_rel(area: str) -> str:
    return (bim.MANIFEST_DIR / f"rungs_{area}.tsv").as_posix()


def areas_with_rungs(env_or_repo) -> List[str]:
    repo = env_or_repo.repo if isinstance(env_or_repo, SceneEnv) else env_or_repo
    if repo is None:
        return []
    return sorted(p.stem[len("rungs_"):] for p in (Path(repo) / bim.MANIFEST_DIR).glob("rungs_*.json"))


def read_rungs(env_or_repo, area: str) -> dict:
    p = rungs_path(env_or_repo, area)
    doc = read_json(p)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("area") != area:
        raise SceneError(f"bim:{area}: no {SCHEMA} record {p}")
    return doc


def rungs_of(doc: dict) -> Dict[str, Tuple[str, dict]]:
    """{rung id: (ladder, entry)} of a rungs record."""
    out = {}
    for ladder, block in doc["ladders"].items():
        for e in block["rungs"]:
            if e["id"] in out:
                raise SceneError(f"bim:{doc['area']}: rung id {e['id']} is on two ladders")
            out[e["id"]] = (ladder, e)
    return out


def read_rung_rows(env_or_repo, doc: dict) -> List[dict]:
    """Every row of the area's rungs closure file (checked against the record's sha256)."""
    repo = env_or_repo.repo if isinstance(env_or_repo, SceneEnv) else env_or_repo
    pin = doc["closure"]
    p = Path(repo) / pin["file"]
    if not p.is_file():
        raise SceneError(f"bim:{doc['area']}: the rungs' closure list {pin['file']} is missing")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise SceneError(f"bim:{doc['area']}: {pin['file']} is not the closure list its rungs record pins")
    rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    if not rows or tuple(rows[0]) != RUNG_COLUMNS or len(rows) != pin["rows"]:
        raise SceneError(f"bim:{doc['area']}: {pin['file']} must hold {pin['rows']} rows of {RUNG_COLUMNS}")
    bad = bim.path_problems(rows)
    if bad:
        raise SceneError(f"bim:{doc['area']}: {pin['file']} names paths outside the store or the corpus: {bad[:3]}")
    return rows


def rung_rows(rows: Iterable[dict], rid: str) -> List[dict]:
    """The closure rows of one rung (``bim.CLOSURE_COLUMNS``), one per logical path (two refused)."""
    out, seen = [], set()
    for r in rows:
        if rid in r["rungs"].split(","):
            if r["path"] in seen:
                raise SceneError(f"rung {rid}: {r['path']} is named twice in its closure")
            seen.add(r["path"])
            out.append({c: r[c] for c in bim.CLOSURE_COLUMNS})
    return out


def merged_bytes(per_rung: Dict[str, List[dict]]) -> bytes:
    """The rungs' closure file: one row per distinct (path, file) with the rungs that compose it."""
    merged: Dict[tuple, set] = {}
    for rid, rows in per_rung.items():
        for r in rows:
            merged.setdefault(tuple(r[c] for c in bim.CLOSURE_COLUMNS), set()).add(rid)
    out = io.StringIO()
    w = csv.writer(out, delimiter="\t", lineterminator="\n")
    w.writerow(RUNG_COLUMNS)
    order = {rid: i for i, rid in enumerate(per_rung)}
    for key in sorted(merged, key=lambda k: (k[0], k[-1])):
        w.writerow([*key, ",".join(sorted(merged[key], key=order.get))])
    return out.getvalue().encode()


def split_scene(scene_id: str) -> Optional[Tuple[str, str]]:
    """(area, rung) of a rung's scene id ``<area>@<rung>``; None for a W0 scene id."""
    if SEP not in scene_id:
        return None
    area, rid = scene_id.split(SEP, 1)
    if not area or not rid or SEP in rid:
        raise SceneError(f"bim:{scene_id}: a rung's scene is bim:<area>@<rung>")
    return area, rid


def scene_name(area: str, rid: str) -> str:
    return f"{bim.SOURCE}:{area}{SEP}{rid}"


# ----- the pin --------------------------------------------------------------------------------------------------------
def pin(area: str, building: str, w0_rung: str, dataset: Path, work: Path, *, ladders: Iterable[str] = tuple(LADDERS),
        only: Optional[Iterable[str]] = None, token: Optional[str] = None,
        log: Callable[[str], None] = print) -> Tuple[dict, Dict[str, List[dict]]]:
    """The rungs record and each rung's closure rows of a BIM area, from a local copy of the corpus (``dataset``; a
    file it lacks from the Hub with ``token``, else ``bim.MissingFiles`` naming them): every rung of ``ladders`` (or the
    ids in ``only``), each root's closure by ``bim.pin_on_base`` (a construction rung's v0.2.1 root on its base, its
    ``base`` record kept in its entry; an earthquake rung's root as RUNGS.tsv names it; a construction rung may
    compose its own ``gt/<rung>/roots/<rung>_final.usda``; an earthquake rung the finished rung's, which its damage
    starts from, and its own). Stage identities and censuses stay None until a first prepare measures them. An id of
    ``only`` that no ladder of ``ladders`` has is refused before anything is crawled."""
    only = None if only is None else set(only)
    record = {"schema": SCHEMA, "area": area, "revision": bim.REVISION, "release": bim.RELEASE, "w0_rung": w0_rung,
              "ladders": {}, "archives": {}}
    per_rung: Dict[str, List[dict]] = {}
    found = {}
    for name in ladders:
        lad = LADDERS[name]
        index = bim.corpus_index(Path(dataset), lad.loose, lad.assets, roots=lad.roots)
        found[name] = (lad, index, ladder_rungs(index, name, building))
    unknown = sorted(only - {e["id"] for _, _, es in found.values() for e in es}) if only is not None else []
    if unknown:
        raise SceneError(f"bim:{area}: the ladders {list(ladders)} have no rung {unknown}")
    for name, (lad, index, every) in found.items():
        entries = [e for e in every if only is None or e["id"] in only]
        block = {"loose": list(lad.loose), "assets": list(lad.assets), **({"roots": lad.roots} if lad.roots else {}),
                 "index_sha256": index["index_sha256"], "rungs": []}
        for e in entries:
            t0 = time.time()
            stage, rows = bim.pin_on_base(area, e, (e["corpus_rung"], w0_rung), index, Path(dataset),
                                          Path(work) / name, token=token, log=log)
            per_rung[e["id"]] = rows
            record["archives"].update(stage["archives"])
            block["rungs"].append({**e, "files": len(rows), "bytes": sum(int(r["bytes"]) for r in rows),
                                   "archives": sorted(stage["archives"]), "remap": stage["remap"],
                                   "crawl": {k: stage["crawl"][k] for k in ("pxr_version", "tool_sha256", "arcs",
                                                                          "builtin_unresolved", "mdl_named_absent",
                                                                          "unresolved")},
                                   **({"base": stage["base"]} if "base" in stage else {}),
                                   "stage_sha256": None, "obstacle_colliders": None})
            log(f"bim:{area}{SEP}{e['id']}: {len(rows)} files pinned ({time.time() - t0:.0f} s)")
        record["ladders"][name] = block
    record["archives"] = dict(sorted(record["archives"].items()))
    return record, per_rung


def merge_pins(old: dict, old_rows: List[dict], record: dict,
               per_rung: Dict[str, List[dict]]) -> Tuple[dict, Dict[str, List[dict]]]:
    """A pin of some rungs (``record``, ``per_rung``: ``pin`` with ``only``) merged into the area's committed rungs
    record ``old`` and its closure rows ``old_rows``: each pinned rung's entry and rows replaced or added, every other
    rung's entry and rows kept as they are. Refused when the two do not share the revision, the release, the W0 rung,
    or, for each ladder pinned, its loose folders, asset releases, roots folder and index (the other rungs' pins would
    then mix inputs)."""
    for k in ("schema", "area", "revision", "release", "w0_rung"):
        if old.get(k) != record[k]:
            raise SceneError(f"bim:{record['area']}: the committed rungs record has {k} {old.get(k)!r}, this pin "
                             f"{record[k]!r}: pin every rung again (without --only)")
    out = json.loads(json.dumps(old))
    rows = {rid: rung_rows(old_rows, rid) for rid in rungs_of(old)}
    for name, block in record["ladders"].items():
        have = out["ladders"].get(name)
        if have is None:
            out["ladders"][name] = block
        else:
            keys = ("loose", "assets", "roots", "index_sha256")
            if any(have.get(k) != block.get(k) for k in keys):
                raise SceneError(f"bim:{record['area']}: the committed {name} ladder was pinned from other inputs "
                                 f"({', '.join(k for k in keys if have.get(k) != block.get(k))}): pin every rung "
                                 "again (without --only)")
            new = {e["id"]: e for e in block["rungs"]}
            kept = [new.pop(e["id"], e) for e in have["rungs"]]
            have["rungs"] = sorted(kept + list(new.values()),
                                   key=lambda e: e["k"] if name == "construction" else e["pga"])
    rows.update(per_rung)
    order = [rid for b in out["ladders"].values() for rid in (e["id"] for e in b["rungs"])]
    archives = {**old.get("archives", {}), **record["archives"]}
    used = {a for b in out["ladders"].values() for e in b["rungs"] for a in e.get("archives", [])}
    out["archives"] = {a: v for a, v in sorted(archives.items()) if a in used}
    out.pop("closure", None)
    return out, {rid: rows[rid] for rid in order}


def write_pins(repo: Path, record: dict, per_rung: Dict[str, List[dict]]) -> dict:
    """Write the area's rungs record and closure file into ``repo``'s data/bim/ (returns the record as written)."""
    area = record["area"]
    raw = merged_bytes(per_rung)
    (Path(repo) / rungs_rel(area)).write_bytes(raw)
    record = dict(record, closure={"file": rungs_rel(area), "sha256": hashlib.sha256(raw).hexdigest(),
                                   "rows": raw.count(b"\n") - 1,
                                   "distinct_bytes": _distinct_bytes(per_rung)})
    rungs_path(repo, area).write_text(json.dumps(record, indent=1, sort_keys=False) + "\n")
    return record


def _distinct_bytes(per_rung: Dict[str, List[dict]]) -> int:
    seen: Dict[str, int] = {}
    for rows in per_rung.values():
        for r in rows:
            seen[r["sha256"]] = int(r["bytes"])
    return sum(seen.values())


# ----- the content store ----------------------------------------------------------------------------------------------
def release_dir(env: SceneEnv) -> Path:
    return env.store / bim.SOURCE / bim.RELEASE


def cas_path(env: SceneEnv, sha256: str) -> Path:
    return release_dir(env) / CAS / sha256[:2] / sha256


def _into_store(env: SceneEnv, src: Path, sha256: str, *, link: bool) -> bool:
    """Put ``src`` (already checked to have ``sha256``) into the content store: a hard link when ``link`` (a W0 file
    or a file already on this disk), else moved in. False when the store holds it already."""
    dest = cas_path(env, sha256)
    if dest.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.part")
    try:
        if link:
            _link_or_copy(src, tmp, sha256)
        else:
            try:
                os.replace(src, tmp)
            except OSError:                          # another file system: copied, then checked
                _link_or_copy(src, tmp, sha256)
        os.chmod(tmp, STORE_MODE)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return True


STORE_MODE = 0o444          # a stored file is read only: every stage's root links to it, nothing may write through one


def _link_or_copy(src: Path, dest: Path, sha256: str) -> None:
    """``dest`` a hard link of ``src``, or (another file system) a copy checked against ``sha256``."""
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)
        if file_sha256(dest) != sha256:
            dest.unlink()
            raise SceneError(f"refused: the copy of {src} is not sha256 {sha256[:12]}")


def seed_from_w0(env: SceneEnv, log: Callable[[str], None] = print) -> dict:
    """Every installed W0 file the content store lacks, hard-linked into it after its sha256 is checked against its
    closure row (a W0 install is a cache here like any other: never trusted). Returns counts."""
    linked = checked = 0
    for area in bim.area_ids(env):
        try:
            doc = bim.read_area(env, area)
            rows = bim.read_closure(env, doc)
        except SceneError:
            continue
        root = bim.scene_dir(env, area) / "root"
        if not root.is_dir():
            continue
        for r in rows:
            p = root / r["path"]
            if cas_path(env, r["sha256"]).exists() or not p.is_file() or p.stat().st_size != int(r["bytes"]):
                continue
            checked += 1
            if file_sha256(p) == r["sha256"]:
                linked += _into_store(env, p, r["sha256"], link=True)
    log(f"bim: content store seeded from the W0 installs: {linked} files linked ({checked} checked)")
    return {"linked": linked, "checked": checked}


# ----- the install ----------------------------------------------------------------------------------------------------
def install(env: SceneEnv, scene_id: str, *, dataset: Optional[Path] = None, force: bool = False,
            log: Callable[[str], None] = print, endpoint: Optional[str] = None) -> dict:
    """The rung's stage installed under ``bim.scene_dir(env, '<area>@<rung>')/root`` from the content store (module
    docstring); every file the store lacks fetched and checked against its pin first. Returns the install record."""
    area, rid = split_scene(scene_id)
    doc = read_rungs(env, area)
    ladder, entry = _entry(doc, rid)
    rows = rung_rows(read_rung_rows(env, doc), rid)
    bad_gt = sorted(set.intersection(*(set(bim.gt_problems((r["path"] for r in rows), x))
                                      for x in (entry["corpus_rung"], doc["w0_rung"]))))
    if bad_gt:
        raise SceneError(f"bim:{scene_id}: its closure names the corpus's gt/ trees: {bad_gt[:3]}")
    d = bim.scene_dir(env, scene_id)
    root = d / "root"
    if root.exists() and not force:
        raise SceneError(f"{root} exists (use --force to install it again)")
    t0 = time.time()
    missing = [r for r in rows if not cas_path(env, r["sha256"]).is_file()]
    fetch = bim.Fetcher(dataset, env.hf_token, release_dir(env) / "_downloads", endpoint=endpoint, log=log)
    added = 0
    if missing:
        need = [(r["source"], r["source_sha256"]) for r in missing if not r["member"]]
        need += sorted({(r["source"], doc["archives"][r["source"]]["sha256"]) for r in missing if r["member"]})
        lacking = fetch.missing(need)
        if lacking and not env.hf_token:
            raise SceneError(f"bim:{scene_id}: {len(lacking)} of its files come from the private Hub dataset "
                             f"{bim.HUB_REPO}, and the HF token is not given (HF_TOKEN; or give a local copy)")
        staging = d.parent / f".{d.name}.installing"
        shutil.rmtree(staging, ignore_errors=True)
        phys_dir, out_dir = staging / "_files", staging / "out"
        try:
            by_source: Dict[str, Dict[str, Path]] = {}
            member_sha: Dict[str, str] = {}
            for r in missing:
                if r["member"]:
                    by_source.setdefault(r["source"], {})[r["member"]] = phys_dir / r["member"]
                    member_sha[r["member"]] = r["source_sha256"]
                elif not (phys_dir / r["source"]).exists():
                    src, _ = fetch.get(r["source"], r["source_sha256"])
                    (phys_dir / r["source"]).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, phys_dir / r["source"])
            for source, wanted in sorted(by_source.items()):
                src, _ = fetch.get(source, doc["archives"][source]["sha256"])
                bim.extract_members(src, wanted, member_sha)
            crates = [r for r in missing if r["remap"] == "pxr"]
            if crates:
                bim.run_tool("remap", {"lab": bim.LAB, "files": [
                    {"src": str(phys_dir / (r["member"] or r["source"])), "dest": str(out_dir / r["path"]),
                     "logical": r["path"]} for r in crates]})
            for r in missing:
                if cas_path(env, r["sha256"]).is_file():
                    continue
                src = phys_dir / (r["member"] or r["source"])
                out = out_dir / r["path"]
                out.parent.mkdir(parents=True, exist_ok=True)
                if r["remap"] == "1":
                    data, _ = bim.remap_text(src.read_bytes(), r["path"])
                    out.write_bytes(data)
                elif r["remap"] != "pxr":
                    out = src
                got = file_sha256(out)
                if got != r["sha256"]:
                    raise SceneError(f"refused: {r['path']} installs as sha256 {got[:12]}, the pin is "
                                     f"{r['sha256'][:12]}")
                os.chmod(out, 0o644)
                added += _into_store(env, out, r["sha256"], link=r["remap"] == "0")
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    new_root = d.parent / f".{d.name}.root"
    shutil.rmtree(new_root, ignore_errors=True)
    try:
        for r in rows:                    # the store is checked too: a file of other bytes is never linked
            src = cas_path(env, r["sha256"])
            if r["sha256"] not in _VERIFIED and file_sha256(src) != r["sha256"]:
                raise SceneError(f"refused: the content store's {src} is not sha256 {r['sha256'][:12]} (delete it "
                                 "and install again)")
            _VERIFIED.add(r["sha256"])
            dest = new_root / r["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(src, dest, r["sha256"])
        d.mkdir(parents=True, exist_ok=True)
        if root.exists():
            shutil.rmtree(root)
        new_root.rename(root)
    finally:
        shutil.rmtree(new_root, ignore_errors=True)
    record = {"scene": f"{bim.SOURCE}:{scene_id}", "area": area, "ladder": ladder, "rung": rid,
              "release": bim.RELEASE, "files": len(rows), "bytes": sum(int(r["bytes"]) for r in rows),
              "added_to_store": added, "downloaded_files": fetch.downloaded_files,
              "downloaded_bytes": fetch.downloaded_bytes, "from_local_copy": fetch.cached_files,
              "seconds": round(time.time() - t0, 1), "dataset": None if dataset is None else str(dataset),
              "rule": "every file once in the content store (_cas, by sha256), the root's files hard links into it"}
    write_json(d / "installed.json", record)
    return record


def _entry(doc: dict, rid: str) -> Tuple[str, dict]:
    found = rungs_of(doc).get(rid)
    if found is None:
        raise SceneError(f"bim:{doc['area']}{SEP}{rid}: no such rung (pinned: {sorted(rungs_of(doc))})")
    return found


def prepare(scene_id: str, env: SceneEnv, *, force: bool = False, log=print, dataset: Optional[Path] = None,
            endpoint: Optional[str] = None) -> Path:
    """The rung's Isaac area manifest for this machine: the stage installed (``install``; again only with ``force`` or
    when missing), its identity and checks measured (``bim.measure``, against the record's pins when set), then
    ``manifest.json`` with the rung named in its provenance (``mapnav_scene.world_rung``). No GPU."""
    area, rid = split_scene(scene_id)
    doc = read_rungs(env, area)
    ladder, entry = _entry(doc, rid)
    adoc = bim.read_area(env, area)
    d = bim.scene_dir(env, scene_id)
    root_layer = d / "root" / entry["root"]
    if force or not root_layer.is_file() or read_json(d / "installed.json") is None:
        install(env, scene_id, dataset=dataset, force=True, log=log, endpoint=endpoint)
    rows = rung_rows(read_rung_rows(env, doc), rid)
    ident, checks = bim.measure(scene_id, d, root_layer, rows, entry.get("stage_sha256"),
                                entry.get("obstacle_colliders"), bim.probe_points(env, adoc), doc["closure"]["sha256"])
    write_json(d / "manifest.json", {
        "isaac_stage": str(root_layer),
        MANIFEST_KEY: {"scene": f"{bim.SOURCE}:{scene_id}", "family": bim.FAMILY, "release": bim.RELEASE,
                       "repo": bim.HUB_REPO, "revision": bim.REVISION, "building": adoc["corpus"]["building"],
                       "storey": adoc["corpus"]["storey"], "rung": entry["corpus_rung"],
                       "root_sha256": entry["root_sha256"], "stage_sha256": ident["stage_sha256"],
                       "stage_pinned": entry.get("stage_sha256") is not None,
                       "closure_sha256": doc["closure"]["sha256"], "checks": checks,
                       "world_rung": {"area": area, "ladder": ladder, "rung": rid,
                                      "w0_stage_sha256": adoc["stage"].get("stage_sha256")}}})
    log(f"bim:{scene_id}: stage {ident['stage_sha256'][:12]} ({ident['files']} files); {checks['physics_scene']}")
    return d / "manifest.json"


# ----- what the rest of the framework asks ----------------------------------------------------------------------------
def scenes(env: SceneEnv) -> List[Scene]:
    out = []
    for area in areas_with_rungs(env):
        try:
            doc = read_rungs(env, area)
        except SceneError as exc:
            out.append(Scene(name=f"{bim.SOURCE}:{area}{SEP}?", source=bim.SOURCE, id=f"{area}{SEP}?",
                             kind="BIM world rung (not pinned)", state="missing", problems=[str(exc)]))
            continue
        for rid, (ladder, e) in rungs_of(doc).items():
            sid = f"{area}{SEP}{rid}"
            p = _ready(env, sid, doc, e)
            out.append(Scene(name=f"{bim.SOURCE}:{sid}", source=bim.SOURCE, id=sid,
                             kind=f"BIM world rung ({ladder} {e['corpus_rung']}, indoor)",
                             state="ready" if not p else "needs prepare",
                             manifest=str(bim.scene_dir(env, sid) / "manifest.json") if not p else None, problems=p,
                             info={"area": area, "ladder": ladder, "rung": rid}))
    return out


def _ready(env: SceneEnv, sid: str, doc: dict, entry: dict) -> List[str]:
    d = bim.scene_dir(env, sid)
    man, prep = read_json(d / "manifest.json"), read_json(d / "prepared.json")
    if man is None or prep is None:
        return [f"not installed here (./mapnav area rungs {doc['area']} --install)"]
    if prep.get("closure_sha256") != doc["closure"]["sha256"]:
        return ["installed from another closure (install it again)"]
    if entry.get("stage_sha256") is not None and prep.get("stage_sha256") != entry["stage_sha256"]:
        return ["its stage is not the pinned one (install it again)"]
    if not Path(man.get("isaac_stage", "")).is_file():
        return ["its root layer is missing"]
    return []


def pinned_roots(repo) -> Dict[str, str]:
    """{sha256 of a rung's root layer, as installed and as the corpus ships it: ``<area>@<rung>``} over every pinned
    rung (stage roots only)."""
    out: Dict[str, str] = {}
    if repo is None:
        return out
    for area in areas_with_rungs(repo):
        try:
            doc = read_rungs(repo, area)
            rows = read_rung_rows(repo, doc)
        except SceneError:
            continue
        roots = {}
        for rid, (_, e) in rungs_of(doc).items():
            out[e["root_sha256"]] = f"{area}{SEP}{rid}"
            roots[e["root"]] = rid
        for r in rows:
            if r["path"] in roots and roots[r["path"]] in r["rungs"].split(","):
                out[r["sha256"]] = f"{area}{SEP}{roots[r['path']]}"
    return out


def baseline_of(ladder: str, entries: Iterable[dict]) -> Optional[str]:
    """The rung id of a ladder's own baseline: the earthquake ladder's PGA 0 stage (the coordinator's decision,
    2026-11-09, DECISIONS fw-26 stage rungs: each ladder has its own baseline); None for the construction ladder,
    whose baseline is the area's W0."""
    if ladder != "earthquake":
        return None
    ids = [e["id"] for e in entries if e.get("pga") == 0.0]
    return ids[0] if len(ids) == 1 else None


def ladder_stages(repo) -> Dict[str, dict]:
    """{stage sha256: {area, ladder, rung, group, baseline}} of every pinned stage of every BIM area's ladders: its W0
    (ladder None, rung W0, the construction group's baseline) and each rung with a pinned identity (group its ladder;
    the earthquake ladder's PGA 0 stage that group's baseline); and each plated world with a pinned identity
    (``bim_plates.ladder_entries``: a group of their own, its baseline the plated W0, so a plated world pairs only
    with a plated world). What pairing asks of a stage (``score.pairing``)."""
    out: Dict[str, dict] = {}
    if repo is None:
        return out
    env = SceneEnv(repo=Path(repo))
    for area in bim.area_ids(env):
        try:
            sha = bim.read_area(env, area)["stage"].get("stage_sha256")
        except SceneError:
            continue
        if sha:
            out[sha] = {"area": area, "ladder": None, "rung": "W0", "group": "construction", "baseline": True}
    for area in areas_with_rungs(repo):
        try:
            doc = read_rungs(repo, area)
        except SceneError:
            continue
        base = {lad: baseline_of(lad, block["rungs"]) for lad, block in doc["ladders"].items()}
        for rid, (ladder, e) in rungs_of(doc).items():
            if e.get("stage_sha256"):
                if e["stage_sha256"] in out:
                    raise SceneError(f"stage {e['stage_sha256'][:12]} is pinned twice ({out[e['stage_sha256']]}, "
                                     f"{area} {rid})")
                out[e["stage_sha256"]] = {"area": area, "ladder": ladder, "rung": rid, "group": ladder,
                                          "baseline": rid == base.get(ladder)}
    from . import bim_plates
    for sha, entry in bim_plates.ladder_entries(repo).items():
        if sha in out:
            raise SceneError(f"stage {sha[:12]} is pinned twice ({out[sha]}, {entry})")
        out[sha] = entry
    return out


def referenced(env: SceneEnv) -> set:
    """Every sha256 a pinned closure of this checkout names (the W0 stages' and every rung's); SceneError naming the
    area when any of them cannot be read (what it names is unknown, so nothing may be collected)."""
    out = set()
    for area in bim.area_ids(env):
        try:
            out |= {r["sha256"] for r in bim.read_closure(env, bim.read_area(env, area))}
        except SceneError as exc:
            raise SceneError(f"refused: area {area}'s W0 closure cannot be read, so the store's files it names are "
                             f"unknown ({exc})") from None
    for area in areas_with_rungs(env):
        try:
            out |= {r["sha256"] for r in read_rung_rows(env, read_rungs(env, area))}
        except SceneError as exc:
            raise SceneError(f"refused: area {area}'s rungs closure cannot be read, so the store's files it names "
                             f"are unknown ({exc})") from None
    return out


def gc(env: SceneEnv, *, dry_run: bool = True) -> dict:
    """The content store's files no pinned closure of this checkout names (a superseded pin's), and the stray
    ``.part`` files of an interrupted install: listed, and removed unless ``dry_run``. A stage root still linking one
    keeps its own link (its bytes stay until the root is removed too)."""
    keep = referenced(env)
    gone, size = [], 0
    for p in sorted((release_dir(env) / CAS).glob("*/*")):
        if p.name.endswith(".part") or p.name not in keep:
            gone.append(p)
            size += p.stat().st_size
            if not dry_run:
                p.unlink()
    return {"files": len(gone), "bytes": size, "removed": not dry_run, "examples": [str(p) for p in gone[:5]]}


def disk_use(env: SceneEnv) -> dict:
    """The release folder's disk use, each hard-linked file counted once (what ``du`` reports), and its parts."""
    seen, total, distinct, logical = set(), 0, 0, 0
    for p in release_dir(env).rglob("*"):
        if p.is_file() and not p.is_symlink():
            st = p.stat()
            logical += st.st_size
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                total += st.st_blocks * 512
                distinct += st.st_size
    return {"bytes_on_disk": total, "bytes_distinct": distinct, "bytes_if_copied": logical, "inodes": len(seen)}


__all__ = ["CAS", "LADDERS", "Ladder", "RUNG_COLUMNS", "SCHEMA", "SEP", "areas_with_rungs", "cas_path",
           "disk_use",
           "install", "ladder_rungs", "ladder_stages", "merge_pins", "merged_bytes", "pin", "pinned_roots", "prepare", "read_rung_rows",
           "read_rungs", "rung_id", "rung_rows", "rungs_of", "rungs_path", "scene_name", "scenes", "seed_from_w0",
           "split_scene", "write_pins"]
