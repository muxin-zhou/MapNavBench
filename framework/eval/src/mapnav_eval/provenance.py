"""What a run runs on: the harness's code, the simulator stage (the area's root layer plus everything it composes), the
Go2 locomotion policy, and the out-of-area rule. Every full run record (``run_full.json``, eval side: ``sim.public``)
and truth dump records them, and pairing compares them
(``score.pairing``), so only runs on the same code, scene and rules are compared.

- ``harness_identity()``: ``__version__``, the exact git tag of HEAD (or None), the commit, and whether tracked files
  differ from it (then the commit string carries ``+dirty:<sha256 of the diff>``).
- ``stage_identity(stage_or_manifest)``: one sha256 over the stage's composed files. USDA layers are followed through
  their ``@asset@`` paths (sublayers, references, payloads, asset attributes); a binary crate layer (.usd / .usdc)
  stands for its whole folder (a superset of what it composes: e.g. the Town15 export with its materials and
  textures). The per-file hashes are cached by (size, mtime) in ``~/.cache/mapnav_eval/``.
- ``parse_area_frame`` / ``area_rule_identity``: THE parser of the eval-side area frame, and the identity of the
  out-of-area rule (the frame file's sha256 + the margin).
- ``package_identity(package)``: one package's folder, version, tree hash and installed distribution (the runner
  records the framework's packages in every report.json, ``packages``).
- ``loaded_identity``: what a simulator server LOADED (stage, policy, the layers USD composed).
- ``python_version()`` / ``interpreters_of(report)``: the interpreters a run used, report.json ``interpreters``
  ({runner, method}: each ``major.minor.micro``; the method's asked of the run's method interpreter, ``interpreter_version``,
  null in a run that starts no method or whose interpreter does not answer;
  an optional field: a report without it reads as not recorded). A record of what ran, never an identity: it enters
  no row identity, no pairing key and no hash.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from .hashing import DATA_DIRS, file_sha256, tree_sha256  # noqa: F401  (the one file and folder hashes; re-exported)
from .paths import SRC

HARNESS_ROOT = SRC.parent             # framework/eval: the folder git is asked about
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "mapnav_eval"
_ASSET = re.compile(r"@([^@\n]+)@")
_CRATE = (".usd", ".usdc", ".usdz")


def _git(*args) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", str(HARNESS_ROOT), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def harness_identity() -> dict:
    """The harness code this process runs: version, exact tag, commit (``+dirty:<diff sha>`` with local changes).
    Inside a repository that holds the harness as a folder (``<repo>/framework/eval``; ``<repo>/eval/core`` in older
    records) the identity is the folder's (``_folder_identity``); the prefix comes from git, never from a constant."""
    from . import __version__
    prefix = _git("rev-parse", "--show-prefix")
    if prefix:                                         # not the root of its own repository: a subtree
        return _folder_identity(__version__, prefix.rstrip("/"))
    commit = _git("rev-parse", "HEAD")
    tag = _git("describe", "--tags", "--exact-match", "HEAD") if commit else None
    dirty = None
    if commit:
        status = _git("status", "--porcelain", "--untracked-files=no")
        dirty = bool(status)
        if dirty:
            diff = _git("diff", "HEAD", "--binary") or ""
            commit = f"{commit}+dirty:{hashlib.sha256(diff.encode()).hexdigest()[:16]}"
    return {"version": __version__, "tag": tag, "commit": commit, "dirty": dirty, "root": str(HARNESS_ROOT)}


INTERPRETERS_FIELD = "interpreters"         # report.json <this>: {runner, method} (optional; old reports: none)
INTERPRETERS_NOT_RECORDED = {"recorded": False, "runner": None, "method": None}


def python_version(info=None) -> str:
    """``major.minor.micro`` of this interpreter (or of ``info``, a ``sys.version_info``-like tuple)."""
    return "%d.%d.%d" % tuple((info or sys.version_info)[:3])


VERSION_TIMEOUT_S = 15.0


def interpreter_version(python, timeout_s: float = VERSION_TIMEOUT_S) -> Optional[str]:
    """``major.minor.micro`` of the interpreter ``python``, asked once (``-I``: nothing of the checkout or of
    PYTHONPATH is imported); None when it does not start, does not answer within ``timeout_s``, or answers with
    something that is not a version (bytes that do not decode included): a run never fails for this record."""
    code = 'import sys; print("%d.%d.%d" % sys.version_info[:3])'
    try:
        done = subprocess.run([str(python), "-I", "-c", code], capture_output=True, text=True, timeout=timeout_s,
                              stdin=subprocess.DEVNULL)
    except (OSError, ValueError, subprocess.TimeoutExpired):     # ValueError: UnicodeDecodeError of its output
        return None
    out = done.stdout.strip()
    return out if done.returncode == 0 and re.fullmatch(r"\d+\.\d+\.\d+", out) else None


def interpreters_of(report) -> dict:
    """report.json's ``interpreters`` with ``recorded`` True, or ``INTERPRETERS_NOT_RECORDED`` for a report made
    before the field (or one whose field is no object): not known, never read as the reference interpreter."""
    found = report.get(INTERPRETERS_FIELD) if isinstance(report, dict) else None
    if not isinstance(found, dict):
        return dict(INTERPRETERS_NOT_RECORDED)
    return {"recorded": True, "runner": found.get("runner"), "method": found.get("method")}


# The release tag's marks, newest first: from 0.5.0 (the package mapnav_eval in framework/eval/) an evaluation release is
# tagged eval-v<version>; releases before it were tagged harness-v<version>, and old checkouts still read as theirs.
RELEASE_TAG_MARKS = ("eval-v", "harness-v")


def _folder_identity(version: str, prefix: str) -> dict:
    """The identity of the evaluation package as a folder of the repository (prefix ``framework/eval``). A release is tagged
    ``eval-v<version>`` (``harness-v<version>`` before 0.5.0, ``RELEASE_TAG_MARKS``) on a commit whose root tree is the
    folder's tree (``git subtree split``); when that commit's tree IS the folder's tree at HEAD, the identity is tag
    ``v<version>`` and that commit, so runs on the same release pair across later repository commits
    (``score.pairing`` compares the tag and the commit). Otherwise there is no tag and the commit is ``<HEAD>:<prefix>``. ``dirty`` counts local changes
    under the prefix only. ``subtree`` records the repository commit, the prefix and the tree."""
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", f"HEAD:{prefix}") if head else None
    mark, tagged, same = None, None, False
    for prefix_mark in RELEASE_TAG_MARKS:
        candidate = f"{prefix_mark}{version}"
        commit_of = _git("rev-parse", "--verify", "-q", f"refs/tags/{candidate}^{{commit}}")
        if commit_of and tree is not None and _git("rev-parse", f"{commit_of}^{{tree}}") == tree:
            mark, tagged, same = candidate, commit_of, True
            break
    commit, tag = (tagged, f"v{version}") if same else ((f"{head}:{prefix}" if head else None), None)
    dirty = None
    if head:
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", "."))
        if dirty:
            diff = _git("diff", "HEAD", "--binary", "--", ".") or ""
            commit = f"{commit}+dirty:{hashlib.sha256(diff.encode()).hexdigest()[:16]}"
    return {"version": version, "tag": tag, "commit": commit, "dirty": dirty, "root": str(HARNESS_ROOT),
            "subtree": {"repo_commit": head, "prefix": prefix, "tree": tree, "tag": mark if same else None}}


def package_identity(package: str) -> dict:
    """One importable package as this process would run it: the folder Python finds it in (located, not imported),
    its source ``__version__`` when it is imported, the tree hash of that folder (``hashing.tree_sha256``: local
    changes included, its data folders ``DATA_DIRS`` left out as ``code_sha256`` leaves them) and the installed distribution that ships it ({name, version, location} or None when none
    does, e.g. a checkout put first on the path). The provenance of the code is this version plus this hash; a copy
    from elsewhere shows as another folder and hash."""
    import importlib.util
    import sys
    from importlib import metadata
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        return {"package": package, "folder": None, "version": None, "tree_sha256": None, "distribution": None}
    folder = Path(spec.origin).resolve().parent
    module = sys.modules.get(package)
    dist = None
    for name in metadata.packages_distributions().get(package, []):
        try:
            found = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        text = found.read_text("direct_url.json")
        location = (json.loads(text).get("url") if text else None)
        dist = {"name": found.metadata["Name"], "version": found.version, "location": location}
        break
    return {"package": package, "folder": str(folder), "version": getattr(module, "__version__", None),
            "tree_sha256": tree_sha256(folder, skip=DATA_DIRS), "distribution": dist}


# ------------------------------------------------------------------------------------------------------------- stage
def stage_files(root_layer: Path) -> (List[Path], List[str]):
    """The files of the stage's composition closure (see ``stage_identity``) and the unresolved asset paths."""
    files, unresolved, dirs = set(), set(), set()
    queue = [root_layer.resolve()]
    while queue:
        f = queue.pop()
        if f in files:
            continue
        files.add(f)
        if f.suffix.lower() in _CRATE:
            dirs.add(f.parent)                        # binary layer: its folder stands for what it composes
            continue
        if f.suffix.lower() != ".usda":
            continue
        for ref in _ASSET.findall(f.read_text(errors="replace")):
            ref = ref.strip()
            if not ref or "://" in ref:
                unresolved.add(ref)
                continue
            p = (f.parent / ref).resolve() if not os.path.isabs(ref) else Path(ref).resolve()
            if p.is_file():
                queue.append(p)
            else:
                unresolved.add(ref)                    # e.g. an MDL shipped with Kit, not a file of the stage
    for d in dirs:
        for p in d.rglob("*"):
            if p.is_file():
                files.add(p.resolve())
    return sorted(files), sorted(unresolved)


def _write_cache(cpath: Path, cache: dict) -> None:
    """Write the file-hash cache whole: through a temporary file of its own in the same folder, then ``os.replace``, so
    two processes writing at once (two checkouts' suites share ``CACHE_DIR``) each replace the file with a whole one of
    theirs; a temporary name shared by both would let one move the other's file away and fail on its own. The cache
    is only a cache: the last writer's entries stand, and a missing entry is hashed again."""
    fd, tmp = tempfile.mkstemp(prefix=f".{cpath.name}.", suffix=".tmp", dir=cpath.parent)
    try:
        with os.fdopen(fd, "w") as out:
            out.write(json.dumps(cache))
        os.replace(tmp, cpath)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def stage_identity(stage_or_manifest, cache_dir: Path = CACHE_DIR) -> dict:
    """One sha256 over the stage's composed files (relative paths and contents)."""
    src = Path(stage_or_manifest)
    root = Path(json.loads(src.read_text())["isaac_stage"]) if src.suffix == ".json" else src
    files, unresolved = stage_files(root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / "file_sha256_cache.json"
    try:
        cache = json.loads(cpath.read_text())
    except (OSError, ValueError):
        cache = {}
    base = root.resolve().parent
    rows, total = [], 0
    for f in files:
        st = f.stat()
        key = str(f)
        hit = cache.get(key)
        if not hit or hit[0] != st.st_size or hit[1] != st.st_mtime_ns:
            hit = cache[key] = [st.st_size, st.st_mtime_ns, file_sha256(f)]
        total += st.st_size
        rows.append(f"{os.path.relpath(f, base)}\t{hit[2]}")
    _write_cache(cpath, cache)
    combined = hashlib.sha256("\n".join(rows).encode()).hexdigest()
    return {"root_layer": str(root), "stage_sha256": combined, "files": len(files), "bytes": total,
            "root_layer_sha256": file_sha256(root), "unresolved_assets": unresolved,
            "method": "usda @asset@ closure; a binary layer stands for its whole folder; sha256 of sorted "
                      "'relative path<TAB>file sha256' lines"}


# ------------------------------------------------------------------------------------------------------- area rule
DEFAULT_AREA_MARGIN_M = 20.0          # owner decision 2026-10-14 ("20 m band")
BAND_AREA_TOLERANCE_M2 = 1.0          # the classes file rounds its band areas to 0.1 m2 per class; one pixel row ~ 20 m2


class AreaFrameError(ValueError):
    """An eval-side area frame the out-of-area rule cannot use: neither ``frame_carla`` nor a usable band grid,
    no CARLA-to-Isaac transform, or a band that is not symmetric. A clear refusal, never a KeyError."""


def _png_size(path) -> Optional[tuple]:
    """(width, height) of a PNG from its header, or None (no image library needed)."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    import struct
    return tuple(int(v) for v in struct.unpack(">II", head[16:24]))


def parse_area_frame(src) -> Dict:
    """THE parser of the eval-side area frame of the out-of-area rule: the simulator server, ``BackendSim``,
    ``EpisodeServers`` and ``area_rule_identity`` all read the frame through it. ``src``: a JSON file or a dict, either
    - with an explicit ``frame_carla`` {x0, x1, y0, y1} (e.g. ``band_20m.json``), or
    - the band classes file (``band_20m_classes.json``, no ``frame_carla``): the frame is its ``grid`` minus
      ``frame_offset_px`` on every side (a symmetric band): x0 = grid.x0 + offset_col * m/px, x1 = grid.x0 + (shape_w -
      offset_col) * m/px, the same for y with rows (area C: 316 / 566 / 380 / 630, = band_20m.json's frame_carla). The
      symmetry is CHECKED: the file's ``band_area_m2_by_class`` must equal the grid's area minus the derived frame's,
      and, when ``src`` is a file under a ``data/truth/`` tree, the frame raster named by ``grid.same_grid_as`` must have
      the derived frame's size; a grid with neither check available is refused.
    The CARLA-to-Isaac transform is ``carla_to_isaac`` (top level or in ``grid``). Returns {"frame_carla",
    "carla_to_isaac": {"M", "t"}, "margin_m" (None when the file has none), "source", "checks"}; anything else raises
    ``AreaFrameError``."""
    path = None
    if isinstance(src, dict):
        d = src
    else:
        path = Path(src)
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            raise AreaFrameError(f"area frame {path}: unreadable ({e})") from None
    where = "" if path is None else f" {path}"
    if not isinstance(d, dict):
        raise AreaFrameError(f"area frame{where}: not a JSON object")
    grid = d.get("grid") if isinstance(d.get("grid"), dict) else {}
    tf = d.get("carla_to_isaac") or grid.get("carla_to_isaac")
    try:
        M = [[float(v) for v in row] for row in tf["M"]]
        t = [float(v) for v in tf["t"]]
        if len(M) != 3 or any(len(r) != 3 for r in M) or len(t) != 3:
            raise ValueError("shape")
    except (TypeError, KeyError, ValueError):
        raise AreaFrameError(f"area frame{where}: no usable carla_to_isaac {{M: 3x3, t: 3}} (top level or in grid)") \
            from None
    checks = []
    f = d.get("frame_carla")
    if f is not None:
        try:
            fc = {k: float(f[k]) for k in ("x0", "x1", "y0", "y1")}
        except (TypeError, KeyError, ValueError):
            raise AreaFrameError(f"area frame{where}: frame_carla needs numeric x0, x1, y0, y1") from None
        source = "frame_carla"
    else:
        need = ("x0", "y0", "metres_per_pixel", "shape_hw", "frame_offset_px")
        missing = [k for k in need if k not in grid]
        if missing:
            raise AreaFrameError(f"area frame{where}: neither frame_carla nor a usable grid (the grid lacks {missing})")
        try:
            gx0, gy0, mpp = float(grid["x0"]), float(grid["y0"]), float(grid["metres_per_pixel"])
            hh, ww = (int(v) for v in grid["shape_hw"])
            orow, ocol = (int(v) for v in grid["frame_offset_px"])
        except (TypeError, ValueError):
            raise AreaFrameError(f"area frame{where}: grid x0, y0, metres_per_pixel, shape_hw [h, w] and "
                                 "frame_offset_px [row, col] must be numbers") from None
        fh, fw = hh - 2 * orow, ww - 2 * ocol
        if mpp <= 0 or orow < 0 or ocol < 0 or fh <= 0 or fw <= 0:
            raise AreaFrameError(f"area frame{where}: grid shape {[hh, ww]} with frame_offset_px {[orow, ocol]} holds no "
                                 "frame inside a band")
        fc = {"x0": gx0 + ocol * mpp, "x1": gx0 + (ocol + fw) * mpp, "y0": gy0 + orow * mpp,
              "y1": gy0 + (orow + fh) * mpp}
        band = d.get("band_area_m2_by_class")
        if isinstance(band, dict) and band:
            got = sum(float(v) for v in band.values())
            want = (hh * ww - fh * fw) * mpp * mpp
            if abs(got - want) > BAND_AREA_TOLERANCE_M2:
                raise AreaFrameError(f"area frame{where}: the band is not symmetric: its area {got:.1f} m2 != the grid "
                                     f"minus the derived frame, {want:.1f} m2")
            checks.append(f"band area {got:.1f} m2 = grid minus the derived frame")
        sga = grid.get("same_grid_as")
        if path is not None and isinstance(sga, str) and sga.split():
            root = next((q.parent for q in path.resolve().parents if q.name == "truth"), None)
            raster = None if root is None else root / sga.split()[0]
            size = None if raster is None else _png_size(raster)
            if size is not None:
                if size != (fw, fh):
                    raise AreaFrameError(f"area frame{where}: the frame raster {raster} is {size[0]} x {size[1]} px, the "
                                         f"frame derived from the grid {fw} x {fh} px: the band is not symmetric")
                checks.append(f"frame raster {sga.split()[0]} is {fw} x {fh} px")
        if not checks:
            raise AreaFrameError(f"area frame{where}: the band's symmetry cannot be checked (no band_area_m2_by_class "
                                 "and no readable same_grid_as raster)")
        source = "grid (symmetric band, frame_offset_px)"
    if not (fc["x0"] < fc["x1"] and fc["y0"] < fc["y1"]):
        raise AreaFrameError(f"area frame{where}: empty frame {fc}")
    m = d.get("margin_m")
    return {"frame_carla": fc, "carla_to_isaac": {"M": M, "t": t}, "margin_m": None if m is None else float(m),
            "source": source, "checks": checks}


def area_rule_identity(frame, margin_m: Optional[float] = None) -> Dict:
    """The identity of the out-of-area rule a run enforces: the area frame FILE's sha256 (or, for an in-process dict,
    the sha256 of its canonical JSON) with the margin. ``area_rule_sha256`` is what RunConfig, the run rules and the
    loaded identity compare; it reveals nothing of the boundary. The frame must parse (``parse_area_frame``;
    ``AreaFrameError`` otherwise), so no unusable frame is ever pinned."""
    parse_area_frame(frame)
    if isinstance(frame, dict):
        body = {k: v for k, v in frame.items() if k not in ("identity", "margin_m")}
        fsha = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        m = frame.get("margin_m") if margin_m is None else margin_m
    else:
        raw = Path(frame).read_bytes()
        fsha = hashlib.sha256(raw).hexdigest()
        m = json.loads(raw).get("margin_m") if margin_m is None else margin_m
    m = float(DEFAULT_AREA_MARGIN_M if m is None else m)
    rule = hashlib.sha256(json.dumps({"frame_sha256": fsha, "margin_m": m}, sort_keys=True).encode()).hexdigest()
    return {"area_rule_sha256": rule, "frame_sha256": fsha, "margin_m": m}


def loaded_identity(stage_root_layer: str, policy_sha256: Optional[str], used_layers=(), **extra) -> Dict:
    """The identity of what a simulator server LOADED: the composed-stage sha256 of the root layer it opened (its
    files hashed at load), the policy sha256 it loaded, and whether every layer USD actually composed
    (``Usd.Stage.GetUsedLayers``) lies in the hashed closure."""
    si = stage_identity(stage_root_layer)
    closure = {str(f) for f in stage_files(Path(stage_root_layer))[0]}
    used = sorted({os.path.realpath(u) for u in used_layers if u})
    outside = [u for u in used if u not in closure]
    return {"stage_sha256": si["stage_sha256"], "stage_root_layer": str(stage_root_layer), "stage_files": si["files"],
            "used_layers": len(used), "used_layers_outside_closure": outside[:20],
            "policy_sha256": policy_sha256, **extra}
