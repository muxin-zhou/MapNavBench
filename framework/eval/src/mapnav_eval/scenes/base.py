"""What every scene source shares: this machine's facts (``SceneEnv``), the scene record and the refusal, file hashes,
safe tar extraction, the HF download, the child processes (their environment and the GPU hold) and the transfer
bundle.

The transfer bundle is the format of the private HF dataset that already carries the CARLA areas
(a private transfer dataset (not distributed in this release), its ``carrier_*`` folders): one folder holding ``<name>.tar`` (regular files only,
no links, no absolute or ``..`` members), ``<name>.files.sha256`` (every file by its path inside the tar), a README
and ``<TITLE>_TRANSFER.sha256`` (the sha256 of those three).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tarfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, ContextManager, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

from ..provenance import file_sha256

DEFAULT_STORE = Path("~/.cache/mapnav/scenes")         # owner decision 2026-10-19: the store's default folder
MANIFEST_KEY = "mapnav_scene"                          # what a prepared manifest was prepared from (owner, 2026-10-19)
HF_ENDPOINT = "https://huggingface.co"
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")   # the token variables huggingface_hub reads: never inherited
USER_AGENT = "mapnav-harness-scenes"

# The Go2's footprint for the probe's floor scan (length, width in m, centred on the base): an approximation, not a
# measurement, the value of every scene probe so far; the measured link bounds of the standing Go2 are in
# data/robots/bodies/go2/geometry-record.json.
GO2_FEET_M = (0.39, 0.30)          # the feet rectangle whose corners the scan reports
GO2_BODY_M = (0.70, 0.30)          # the body outline the scan picture draws

GpuHold = Callable[[dict], ContextManager]
Start = Tuple[float, float, Optional[float], float]   # x, y, z (None: the harness's spawn rule picks it), yaw_deg


class SceneError(RuntimeError):
    """A scene request refused, with the reason."""


@dataclass(frozen=True)
class SceneEnv:
    """This machine's facts the scene sources use, given by the caller (the runner builds it from its machine
    profile). The scene code reads no environment variable and searches no folder for them: a request that needs a
    fact this does not give is refused, naming it.

    - ``store``: where scene data lives (never in git); default ``~/.cache/mapnav/scenes``.
    - ``repo``: the repository whose ``data/truth/area_<A>/episodes/dev/episodes.jsonl`` gives a CARLA area's starts.
    - ``navverse_data``: NavVerse's extracted release (its SCENE_FOLDER); ``navverse_repo``: a NavVerse-Benchmark
      checkout at ``navverse.COMMIT`` (its loader is imported, never copied); ``navverse_python``: NavVerse's env
      (Isaac Lab, Isaac Sim 5.1); ``usd_python``: a Python with ``pxr`` for the check from disk (default:
      ``navverse_python``, which has usd-core).
    - ``grscenes_data``: GRScenes-100's release as it unpacks (the folder holding ``home_scenes`` and
      ``commercial_scenes``); ``grscenes_usd_python``: a Python with ``pxr`` that makes and checks a GRScenes
      scene's stage.
    - ``vcplus_overlays``: MapLadder's ground overlays of its VC+ areas (the folder holding ``area_<CITY>_<n>/``);
      ``vcplus_usd_python``: a Python with ``pxr`` that makes and checks a VC+ area's stage (the city itself comes
      from ``navverse_data``).
    - ``isaac_envs_data``: a folder of NVIDIA's asset server's layout (``Assets/Isaac/5.1/...``) that holds the
      Isaac Sim environments' pinned files (``fetch`` fills it); ``isaac_envs_usd_python``: a Python with ``pxr`` that
      makes and checks such a scene's stage.
    - ``isaac_python``, ``go2_usd``: the Isaac Sim 5.1 Python and the Go2 asset, for the probe.
    - ``episode_starts``: the evaluation side's reader of an area's pinned episode starts (an area id -> the ``start``
      of each of its episode rows, in file order: x, y, z or None, yaw_deg), which a BIM floor's starts come from
      (``bim.labelled_starts``); the runner gives its truth reader (this package imports nothing above it). Truth: never
      in a repr or a log. None: not given (a floor that pins episodes is then refused its starts).
    - ``hf_token``: the token of the private HF dataset. It goes to ``hf_endpoint`` only: never to a host a download
      redirects to, never into a child process's environment unless a request passes it on purpose (NavVerse's own
      downloader), never into a repr or a log.
    A ``~`` in a path is expanded; an empty value counts as not set."""
    store: Path = DEFAULT_STORE
    repo: Optional[Path] = None
    navverse_data: Optional[Path] = None
    navverse_repo: Optional[Path] = None
    navverse_python: Optional[str] = None
    usd_python: Optional[str] = None
    grscenes_data: Optional[Path] = None
    grscenes_usd_python: Optional[str] = None
    vcplus_overlays: Optional[Path] = None
    vcplus_usd_python: Optional[str] = None
    isaac_envs_data: Optional[Path] = None
    isaac_envs_usd_python: Optional[str] = None
    isaac_python: Optional[str] = None
    go2_usd: Optional[Path] = None
    hf_token: Optional[str] = field(default=None, repr=False)
    hf_endpoint: str = HF_ENDPOINT
    episode_starts: Optional[Callable[[str], List[dict]]] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.store in (None, ""):
            object.__setattr__(self, "store", DEFAULT_STORE)
        for name in ("store", "repo", "navverse_data", "navverse_repo", "grscenes_data", "vcplus_overlays",
                     "isaac_envs_data", "go2_usd"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value in (None, "") else Path(os.path.expanduser(str(value))))
        pythons = ("navverse_python", "usd_python", "grscenes_usd_python", "vcplus_usd_python",
                   "isaac_envs_usd_python", "isaac_python")
        for name in pythons + ("hf_token",):
            if getattr(self, name) == "":
                object.__setattr__(self, name, None)
        for name in pythons:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, os.path.expanduser(str(value)))

    def describe(self) -> dict:
        """What is set: every value as a string, the token and the episode reader only as "set"."""
        out = {k: (None if v is None else str(v)) for k, v in asdict(self).items()
               if k not in ("hf_token", "episode_starts")}
        out["hf_token"] = "set" if self.hf_token else None
        out["episode_starts"] = "set" if self.episode_starts is not None else None
        return out


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


@dataclass
class Scene:
    """One scene as the store sees it now. ``state``: ``ready`` (its manifest is prepared and checked), or what is
    missing before a ``prepare`` (``problems`` says why)."""
    name: str
    source: str
    id: str
    kind: str
    state: str
    manifest: Optional[str] = None
    problems: List[str] = field(default_factory=list)
    info: Dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def read_sums(path) -> Dict[str, str]:
    """A ``sha256sum`` file as {path: sha256}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            sha, rel = line.split(None, 1)
            out[rel.strip().lstrip("*")] = sha
    return out


def check_sums(root: Path, sums: Dict[str, str], *, sizes_only: Optional[Dict[str, int]] = None) -> List[str]:
    """The files of ``sums`` under ``root`` that are missing or differ (first 20)."""
    bad = []
    for rel, sha in sorted(sums.items()):
        p = root / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif sizes_only is not None:
            if rel in sizes_only and p.stat().st_size != sizes_only[rel]:
                bad.append(f"size differs {rel}")
        elif file_sha256(p) != sha:
            bad.append(f"sha256 differs {rel}")
        if len(bad) >= 20:
            break
    return bad


def safe_members(tar: tarfile.TarFile) -> List[tarfile.TarInfo]:
    """The tar's members, refused if any name is absolute or climbs out with ``..``."""
    mem = tar.getmembers()
    bad = [m.name for m in mem if m.name.startswith("/") or ".." in Path(m.name).parts]
    if bad:
        raise SceneError(f"refused: the tar has absolute or '..' members: {bad[:3]}")
    return mem


def extract_regular(tar: tarfile.TarFile, members: Iterable[tarfile.TarInfo], root: Path) -> Dict[str, List[str]]:
    """Extract directories and regular files under ``root``; links and special files are NOT extracted (returned, so
    the caller decides)."""
    skipped = []
    for m in members:
        dest = root / m.name
        if m.isdir():
            dest.mkdir(parents=True, exist_ok=True)
        elif m.isfile():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            with tar.extractfile(m) as src, open(tmp, "wb") as out:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    out.write(chunk)
            os.chmod(tmp, 0o755 if m.mode & 0o111 else 0o644)
            os.replace(tmp, dest)
        else:
            skipped.append(m.name)
    return {"skipped": skipped}


def hf_download(repo: str, filename: str, dest: Path, *, revision: str, repo_type: str = "dataset",
                token: Optional[str] = None, sha256: Optional[str] = None, endpoint: str = HF_ENDPOINT) -> Path:
    """One file of an HF repo at a pinned revision, streamed to ``dest`` (refused if its sha256 is not ``sha256``).
    The token goes to the HF host only (never to the storage host a large file redirects to), and nowhere else."""
    kind = {"dataset": "datasets/", "model": "", "space": "spaces/"}[repo_type]
    url = f"{endpoint.rstrip('/')}/{kind}{repo}/resolve/{revision}/{quote(filename)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as out:
            for chunk in iter(lambda: r.read(1 << 20), b""):
                h.update(chunk)
                out.write(chunk)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        hint = " (a private repo: give the HF token; the runner reads it from HF_TOKEN)" \
            if e.code in (401, 403, 404) and not token else ""
        raise SceneError(f"HF download of {repo}/{filename} failed: HTTP {e.code}{hint}") from None
    except (urllib.error.URLError, OSError) as e:
        tmp.unlink(missing_ok=True)
        raise SceneError(f"HF download of {repo}/{filename} failed: {getattr(e, 'reason', None) or e}") from None
    if sha256 and h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise SceneError(f"refused: {filename} has sha256 {h.hexdigest()[:12]}, the pin is {sha256[:12]}")
    os.replace(tmp, dest)
    return dest


def child_environment(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The environment of a child process (NavVerse's env, the USD check, Isaac): this process's, without any HF token
    variable, plus ``extra``. A token reaches a child only when the request puts it in ``extra``."""
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARIABLES}
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


def run_held(args: Sequence, *, gpu_hold: Optional[GpuHold], info: dict, log_path: Path, cwd: Path,
             env: Dict[str, str], timeout_s: float) -> Optional[int]:
    """``args`` run under the caller's GPU hold, the output into ``log_path``: the exit status, or None when the run
    passed ``timeout_s`` and was stopped. ``gpu_hold(info)`` is a context manager (the runner gives its GPU lock);
    what it yields may carry ``fd``, a locked descriptor the child inherits (so the child keeps the lock if the caller
    dies), and ``add_server(pid)``, which names the child in the lock's holder record. Without a hold this is refused:
    what runs here uses the GPU."""
    what = info.get("what") or "this run"
    if gpu_hold is None:
        raise SceneError(f"refused: {what} runs Isaac on the GPU, and no GPU hold was given")
    with gpu_hold(dict(info)) as hold:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)     # only once the GPU is ours: a busy GPU leaves none
        with open(log_path, "w") as stream:
            fd = getattr(hold, "fd", None)
            try:
                proc = subprocess.Popen([str(a) for a in args], stdout=stream, stderr=subprocess.STDOUT, cwd=str(cwd),
                                        env=env, pass_fds=(fd,) if isinstance(fd, int) else ())
            except OSError as e:
                raise SceneError(f"refused: {what} could not start {args[0]}: {e}") from None
            if callable(getattr(hold, "add_server", None)):
                hold.add_server(proc.pid)
            try:
                return proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                return None


def pack_bundle(root: Path, rels: List[str], out_dir: Path, name: str, title: str, readme: str) -> Dict[str, str]:
    """A transfer bundle of the files ``rels`` (paths under ``root``, kept as they are inside the tar)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rels = sorted(rels)
    for rel in rels:
        p = root / rel
        if p.is_symlink() or not p.is_file():
            raise SceneError(f"refused: {rel} is not a regular file")
    tar_path = out_dir / f"{name}.tar"
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as t:
        for rel in rels:
            info = t.gettarinfo(str(root / rel), arcname=rel)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0                                  # the same files make the same tar
            with open(root / rel, "rb") as f:
                t.addfile(info, f)
    files = out_dir / f"{name}.files.sha256"
    files.write_text("".join(f"{file_sha256(root / rel)}  {rel}\n" for rel in rels))
    rd = out_dir / f"README_{title}_TRANSFER.md"
    rd.write_text(readme)
    transfer = out_dir / f"{title}_TRANSFER.sha256"
    transfer.write_text("".join(f"{file_sha256(p)}  {p.name}\n" for p in (tar_path, files, rd)))
    return {"tar": str(tar_path), "files": str(files), "readme": str(rd), "transfer": str(transfer)}


def unpack_bundle(bundle_dir: Path, root: Path) -> Dict:
    """A transfer bundle verified (its TRANSFER sums, then every file) and extracted under ``root``."""
    transfers = sorted(bundle_dir.glob("*_TRANSFER.sha256"))
    if len(transfers) != 1:
        raise SceneError(f"refused: {bundle_dir} holds {len(transfers)} *_TRANSFER.sha256 files, expected 1")
    sums = read_sums(transfers[0])
    bad = check_sums(bundle_dir, sums)
    if bad:
        raise SceneError(f"refused: the bundle does not match its TRANSFER sums: {bad[:3]}")
    tar_name = next((n for n in sums if n.endswith(".tar")), None)
    files_name = next((n for n in sums if n.endswith(".files.sha256")), None)
    if not tar_name or not files_name:
        raise SceneError("refused: the TRANSFER sums name no .tar or no .files.sha256")
    file_sums = read_sums(bundle_dir / files_name)
    with tarfile.open(bundle_dir / tar_name) as t:
        mem = safe_members(t)
        if any(not (m.isfile() or m.isdir()) for m in mem):
            raise SceneError("refused: the bundle tar holds links or special files")
        names = {m.name for m in mem if m.isfile()}
        if names != set(file_sums):
            raise SceneError(f"refused: the tar and its file list disagree ({len(names ^ set(file_sums))} paths)")
        extract_regular(t, mem, root)
    bad = check_sums(root, file_sums)
    if bad:
        raise SceneError(f"refused: extracted files differ from the bundle's list: {bad[:3]}")
    return {"tar": tar_name, "files": len(file_sums), "root": str(root)}
