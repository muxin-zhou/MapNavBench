"""A BIM floor's worlds with number plates (DECISIONS fw-53 (4)): the scenes ``bim:<area>@<world>+plates``.

A plated world is a whole stage of its own, never a layer laid on a run (a world file's USD layer on a stage rung is
refused by the truth and on Isaac: ``sim.world``). Its root layer is ours, ``ROOT_NAME``, beside the world's own pinned
stage root (the area's W0 root, or a construction rung's, ``bim_rungs``), and composes the floor's plates layer over
that root, unchanged (``root_text``): the way the corpus's own rung roots lay an overlay over a root. The plates layer
is the same in every world of a floor; it is made by the runner (``mapnav_runner.bim_plates``: where each plate goes,
its board and its number) and committed in the repository (``data/bim/plates/<area>.usda``), so a machine installs it
from its checkout and makes nothing.

What a plated world is made of is pinned in the repository, never looked up: ``data/bim/plates_<area>.json``
(``SCHEMA``): the layer (its file, sha256 and bytes) and, per world (``W0`` or a construction rung's id), its base
scene, the base root's logical path and sha256 as installed, the plated root's logical path and sha256, and the plated
stage's identity once measured.

``install``: the base scene must be prepared here with its pinned identity; its installed tree is hard-linked under
the plated scene's folder (no byte copied), and the layer and the root are written beside the base root, each checked
against its pin. ``prepare``: the install, then ``bim.measure`` (the identity against the pin, the plain and pxr
checks, the obstacle census against the base's pinned census: a plate holds no class label and no collider, so the
census is the base's) and the manifest. Pairing (``ladder_entries``): the plated stages of a floor are one group of
their own (``GROUP``), its baseline the plated W0, so a plated world pairs only with a plated world.

**An edited world** (the world ladder's W2 built as an edit of W0, DECISIONS fw-61 DRAFT): a plated world whose id is
its base world's and an edit's name, ``<base>+<name>`` (``EDIT_SEP``; the base is ``W0``, ``EDIT_BASES``), so its scene
is ``bim:<area>@W0+<name>+plates``. It is the plated base with one more layer of ours, the edit (``EDIT_NAME`` beside
the base root; committed as ``data/bim/edits/<area>/<name>.usda``, made by the runner, ``mapnav_runner.bim_edits``):
its root composes the plates layer, the edit and the base root, unchanged (``root_text`` with the edit's sha256). An
edit adds copies of the base stage's own objects (internal references to its prims, moved), so it needs no file the
base's closure lacks, and its census is checked to be its base's, as a plated world's is (a copy of a site object
counts as its source does); the world's entry pins the edit (``edit``: its name, base, label, rule, file, sha256,
bytes and objects). A world without an ``edit`` is made, rooted, hashed and checked as before.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..provenance import file_sha256
from . import bim
from .base import MANIFEST_KEY, Scene, SceneEnv, SceneError, read_json, write_json

SCHEMA = "mapnav.bim_plates/1"
SUFFIX = "+plates"                      # bim:<area>@<world>+plates
W0 = "W0"                               # the area's own W0 stage as a plated world's base
LADDER = "construction"                 # the ladder a plated world belongs to (W0 is its baseline)
GROUP = f"{LADDER}{SUFFIX}"             # the pairing group of a floor's plated stages
LAYER_DIR = bim.MANIFEST_DIR / "plates"           # data/bim/plates/<area>.usda: the committed plates layers
LAYER_NAME = "mapnav_plates.usda"       # the layer's name beside the base root
ROOT_NAME = "mapnav_plated_root.usda"   # the plated root's name beside the base root
ROOT_SOURCE = "mapnav_eval.scenes.bim_plates.root_text"      # a closure row's source for the plated root
FILE_MODE = 0o444                       # our two files are read only, as the store's
EDIT_SEP = "+"                          # an edited world's id: <base world>+<edit name>
EDIT_DIR = bim.MANIFEST_DIR / "edits"   # data/bim/edits/<area>/<name>.usda: the committed edit layers
EDIT_NAME = "mapnav_edit.usda"          # an edit layer's name beside the base root
EDIT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
EDIT_BASES = (W0,)                      # the worlds an edit may change
BASE_INFO = ("customLayerData", "defaultPrim", "documentation", "metersPerUnit", "upAxis")
ROOT_TEMPLATE = """#usda 1.0
(
    customLayerData = {{
        string base_root = "{base}"
        string base_root_sha256 = "{base_sha}"
        string note = "map2world plated root: the floor's number plates over the world's unchanged stage root (DECISIONS fw-53 (4))"
        string plates = "{layer}"
        string plates_sha256 = "{layer_sha}"
    }}
    defaultPrim = "{default_prim}"
    metersPerUnit = 1
    subLayers = [
        @./{layer}@,
        @./{base}@
    ]
    upAxis = "Z"
)

"""
EDIT_ROOT_TEMPLATE = """#usda 1.0
(
    customLayerData = {{
        string base_root = "{base}"
        string base_root_sha256 = "{base_sha}"
        string edit = "{edit}"
        string edit_sha256 = "{edit_sha}"
        string note = "map2world edited root: the floor's number plates and an edit of ours over the world's unchanged stage root"
        string plates = "{layer}"
        string plates_sha256 = "{layer_sha}"
    }}
    defaultPrim = "{default_prim}"
    metersPerUnit = 1
    subLayers = [
        @./{layer}@,
        @./{edit}@,
        @./{base}@
    ]
    upAxis = "Z"
)

"""


# ----- names ----------------------------------------------------------------------------------------------------------
def split(scene_id: str) -> Optional[Tuple[str, str]]:
    """(area, world) of a plated world's scene id ``<area>@<world>+plates``; None for any other scene id."""
    if not isinstance(scene_id, str) or not scene_id.endswith(SUFFIX) or "@" not in scene_id:
        return None
    area, world = scene_id[:-len(SUFFIX)].split("@", 1)
    if not area or not world or "@" in world:
        raise SceneError(f"bim:{scene_id}: a plated world's scene is bim:<area>@<world>{SUFFIX}")
    return area, world


def scene_id(area: str, world: str) -> str:
    return f"{area}@{world}{SUFFIX}"


def base_world(world: str) -> str:
    """The world a plated world's stage is made over: the world itself, or an edited world's base (``<base>+<name>``)."""
    return world.split(EDIT_SEP, 1)[0]


def edit_name(world: str) -> Optional[str]:
    """An edited world's edit name, or None for a world without an edit."""
    return world.split(EDIT_SEP, 1)[1] if EDIT_SEP in world else None


def base_scene_id(area: str, world: str) -> str:
    """The scene a plated world lays its plates over: the area itself for ``W0`` (and an edit of it), else its rung's
    ``<area>@<rung>``."""
    base = base_world(world)
    return area if base == W0 else f"{area}@{base}"


def edit_rel(area: str, name: str) -> str:
    """An edit layer's repository path."""
    return (EDIT_DIR / area / f"{name}.usda").as_posix()


def layer_rel(area: str) -> str:
    """The plates layer's repository path."""
    return (LAYER_DIR / f"{area}.usda").as_posix()


# ----- the record -----------------------------------------------------------------------------------------------------
def _repo(env_or_repo) -> Optional[Path]:
    repo = env_or_repo.repo if isinstance(env_or_repo, SceneEnv) else env_or_repo
    return None if repo is None else Path(repo)


def record_path(env_or_repo, area: str) -> Path:
    repo = _repo(env_or_repo)
    if repo is None:
        raise SceneError("the plated worlds are pinned in the repository (data/bim/), and no repository was given")
    return repo / bim.MANIFEST_DIR / f"plates_{area}.json"


def areas_with_plates(env_or_repo) -> List[str]:
    repo = _repo(env_or_repo)
    if repo is None:
        return []
    return sorted(p.stem[len("plates_"):] for p in (repo / bim.MANIFEST_DIR).glob("plates_*.json"))


def read_record(env_or_repo, area: str) -> dict:
    p = record_path(env_or_repo, area)
    doc = read_json(p)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("area") != area:
        raise SceneError(f"bim:{area}: no {SCHEMA} record {p}")
    if not isinstance(doc.get("layer"), dict) or not isinstance(doc.get("worlds"), dict):
        raise SceneError(f"bim:{area}: {p} must pin its layer and its worlds")
    return doc


def world_entry(record: dict, world: str) -> dict:
    e = record["worlds"].get(world)
    if not isinstance(e, dict):
        raise SceneError(f"bim:{scene_id(record['area'], world)}: no such plated world (pinned: "
                         f"{sorted(record['worlds'])})")
    return e


def layer_bytes(env_or_repo, record: dict) -> bytes:
    """The plates layer's bytes from the repository, checked against the record's pin."""
    pin = record["layer"]
    p = _repo(env_or_repo) / pin["file"]
    if not p.is_file():
        raise SceneError(f"bim:{record['area']}: the plates layer {pin['file']} is missing")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise SceneError(f"bim:{record['area']}: {pin['file']} is not the plates layer its record pins")
    return raw


def edit_bytes(env_or_repo, record: dict, world: str) -> Optional[bytes]:
    """An edited world's edit layer from the repository, checked against its entry's pin; None for a world without an
    edit."""
    e = world_entry(record, world)
    pin = e.get("edit")
    if pin is None:
        return None
    p = _repo(env_or_repo) / pin["file"]
    if not p.is_file():
        raise SceneError(f"bim:{scene_id(record['area'], world)}: its edit layer {pin['file']} is missing")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise SceneError(f"bim:{scene_id(record['area'], world)}: {pin['file']} is not the edit layer its entry pins")
    return raw


# ----- the base -------------------------------------------------------------------------------------------------------
def base_of(env: SceneEnv, area: str, world: str) -> dict:
    """What a plated world lays its plates over, from the base's own pins: its closure rows, its root's logical path
    and sha256 as installed, its stage identity, its census and its closure's sha256 (an edited world's: its base
    world's)."""
    from . import bim_rungs
    adoc = bim.read_area(env, area)
    name, world = edit_name(world), base_world(world)
    if name is not None and (world not in EDIT_BASES or not EDIT_NAME_RE.match(name)):
        raise SceneError(f"bim:{scene_id(area, world + EDIT_SEP + name)}: an edited world is "
                         f"<{'|'.join(EDIT_BASES)}>{EDIT_SEP}<name> (the name {EDIT_NAME_RE.pattern})")
    if world == W0:
        rows = bim.read_closure(env, adoc)
        root, stage, census = adoc["stage"]["w0"]["root"], adoc["stage"].get("stage_sha256"), \
            adoc["stage"].get("obstacle_colliders")
        closure, corpus_rung = adoc["stage"]["closure"]["sha256"], adoc["stage"]["w0"]["rung"]
    else:
        doc = bim_rungs.read_rungs(env, area)
        ladder, e = bim_rungs._entry(doc, world)
        if ladder != LADDER:
            raise SceneError(f"bim:{scene_id(area, world)}: plates go on the {LADDER} ladder's worlds, {world} is on "
                             f"the {ladder} ladder")
        rows = bim_rungs.rung_rows(bim_rungs.read_rung_rows(env, doc), world)
        root, stage, census = e["root"], e.get("stage_sha256"), e.get("obstacle_colliders")
        closure, corpus_rung = doc["closure"]["sha256"], e["corpus_rung"]
    installed = next((r["sha256"] for r in rows if r["path"] == root), None)
    if installed is None:
        raise SceneError(f"bim:{base_scene_id(area, world)}: its closure does not hold its root {root}")
    folder = Path(root).parent
    clash = sorted(r["path"] for r in rows if Path(r["path"]).parent == folder and Path(r["path"]).name in
                   (LAYER_NAME, ROOT_NAME, EDIT_NAME))
    if clash:
        raise SceneError(f"bim:{base_scene_id(area, world)}: its closure already holds {clash}, the plated files' names")
    return {"scene": f"{bim.SOURCE}:{base_scene_id(area, world)}", "rows": rows, "root": root,
            "root_sha256": installed, "stage_sha256": stage, "census": census, "closure_sha256": closure,
            "corpus_rung": corpus_rung, "building": adoc["corpus"]["building"], "storey": adoc["corpus"]["storey"],
            "w0_stage_sha256": adoc["stage"].get("stage_sha256")}


def base_info(base_root: Path) -> dict:
    """The base root's layer metadata (pxr's Sdf, the layer alone: nothing is composed), refused unless it is in metres
    with Z up and holds nothing the plated root would drop: only ``BASE_INFO`` and its sublayers, and in its
    ``customLayerData`` only strings (a Kit setting is a dictionary there)."""
    try:
        from pxr import Sdf
    except ImportError as exc:
        raise SceneError(f"bim: a plated root reads its base root with pxr, the framework's locked usd-core: {exc}") \
            from None
    layer = Sdf.Layer.FindOrOpen(str(base_root))
    if layer is None:
        raise SceneError(f"bim: the base root {base_root} does not open")
    keys = set(layer.pseudoRoot.ListInfoKeys()) - {"subLayers", "subLayerOffsets"}
    extra = sorted(keys - set(BASE_INFO))
    if extra:
        raise SceneError(f"bim: the base root {base_root.name} holds layer metadata {extra} a plated root would not "
                         "carry: refused")
    data = dict(layer.customLayerData or {})
    odd = sorted(k for k, v in data.items() if not isinstance(v, str))
    if odd:
        raise SceneError(f"bim: the base root {base_root.name}'s customLayerData holds {odd}, not strings (a setting "
                         "a plated root would drop): refused")
    mpu =layer.pseudoRoot.GetInfo("metersPerUnit") if layer.pseudoRoot.HasInfo("metersPerUnit") else None
    up = layer.pseudoRoot.GetInfo("upAxis") if layer.pseudoRoot.HasInfo("upAxis") else None
    if mpu != 1.0 or up != "Z":
        raise SceneError(f"bim: the base root {base_root.name} is in metersPerUnit {mpu}, upAxis {up}: a plated root "
                         "needs metres and Z up")
    prim = layer.defaultPrim
    if not prim or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prim):
        raise SceneError(f"bim: the base root {base_root.name} names no default prim a plated root can name")
    return {"default_prim": prim}


def root_text(base_root: Path, layer_sha256: str, edit_sha256: Optional[str] = None) -> bytes:
    """The plated root's bytes (``ROOT_TEMPLATE``): the plates layer over the base root, the base root's default prim,
    metres, Z up, and the two files' names and sha256 in its ``customLayerData``. With ``edit_sha256`` (an edited
    world), ``EDIT_ROOT_TEMPLATE``: the plates layer, the edit and the base root, the three files' names and sha256."""
    info = base_info(base_root)
    if edit_sha256 is not None:
        return EDIT_ROOT_TEMPLATE.format(base=base_root.name, base_sha=file_sha256(base_root), layer=LAYER_NAME,
                                         layer_sha=layer_sha256, edit=EDIT_NAME, edit_sha=edit_sha256,
                                         default_prim=info["default_prim"]).encode()
    return ROOT_TEMPLATE.format(base=base_root.name, base_sha=file_sha256(base_root), layer=LAYER_NAME,
                                layer_sha=layer_sha256, default_prim=info["default_prim"]).encode()


def _row(path: str, source: str, raw: bytes) -> dict:
    sha = hashlib.sha256(raw).hexdigest()
    return {"path": path, "source": source, "member": "", "source_sha256": sha, "bytes": str(len(raw)), "remap": "0",
            "sha256": sha}


def plated_rows(base: dict, record: dict, world: str) -> List[dict]:
    """The plated world's closure rows (``bim.CLOSURE_COLUMNS``): its base's, the layer's (an edited world's edit
    layer's next) and the root's."""
    e = world_entry(record, world)
    folder = Path(base["root"]).parent
    lay = {"path": (folder / LAYER_NAME).as_posix(), "source": record["layer"]["file"], "member": "",
           "source_sha256": record["layer"]["sha256"], "bytes": str(record["layer"]["bytes"]), "remap": "0",
           "sha256": record["layer"]["sha256"]}
    edit = [] if e.get("edit") is None else [
        {"path": (folder / EDIT_NAME).as_posix(), "source": e["edit"]["file"], "member": "",
         "source_sha256": e["edit"]["sha256"], "bytes": str(e["edit"]["bytes"]), "remap": "0",
         "sha256": e["edit"]["sha256"]}]
    root = {"path": e["root"], "source": ROOT_SOURCE, "member": "", "source_sha256": e["root_sha256"],
            "bytes": str(e["root_bytes"]), "remap": "0", "sha256": e["root_sha256"]}
    return [*base["rows"], lay, *edit, root]


def closure_sha256(base: dict, record: dict, world: str) -> str:
    """One sha256 over what a plated world is installed from: its base's closure, the layer (an edited world's edit
    next) and the root."""
    e = world_entry(record, world)
    edit = "" if e.get("edit") is None else f"{e['edit']['sha256']}\n"
    return hashlib.sha256(f"{base['closure_sha256']}\n{record['layer']['sha256']}\n{edit}{e['root_sha256']}"
                          .encode()).hexdigest()


# ----- install and prepare --------------------------------------------------------------------------------------------
def _base_ready(env: SceneEnv, area: str, world: str, base: dict) -> Path:
    """The base scene's folder, refused unless it is prepared here with its pinned identity."""
    d = bim.scene_dir(env, base_scene_id(area, world))
    prep, man = read_json(d / "prepared.json"), read_json(d / "manifest.json")
    if prep is None or man is None:
        raise SceneError(f"{base['scene']} is not prepared here: prepare it first (./mapnav area prepare, or ./mapnav "
                         f"area rungs {area} --install)")
    if base["stage_sha256"] is None or prep.get("stage_sha256") != base["stage_sha256"]:
        raise SceneError(f"{base['scene']} is prepared here with stage {str(prep.get('stage_sha256'))[:12]}, its pin "
                         f"is {str(base['stage_sha256'])[:12]}: prepare it again first")
    return d


def install(env: SceneEnv, sid: str, *, record: Optional[dict] = None, layer: Optional[bytes] = None,
            edit: Optional[bytes] = None, force: bool = False, log=print) -> dict:
    """The plated world installed under ``bim.scene_dir(env, sid)/root`` (module docstring). ``record``, ``layer`` and
    ``edit``: a record, layer and edit layer not committed yet (the runner's pin), else the repository's."""
    area, world = split(sid)
    record = record if record is not None else read_record(env, area)
    layer = layer if layer is not None else layer_bytes(env, record)
    if hashlib.sha256(layer).hexdigest() != record["layer"]["sha256"]:
        raise SceneError(f"bim:{sid}: the plates layer given is not the one its record pins")
    e = world_entry(record, world)
    if e.get("edit") is not None:
        edit = edit if edit is not None else edit_bytes(env, record, world)
        if hashlib.sha256(edit).hexdigest() != e["edit"]["sha256"]:
            raise SceneError(f"bim:{sid}: the edit layer given is not the one its entry pins")
    elif edit is not None:
        raise SceneError(f"bim:{sid}: an edit layer is given for a world without an edit")
    base = base_of(env, area, world)
    if base["root"] != e["base_root"] or base["root_sha256"] != e["base_root_sha256"]:
        raise SceneError(f"bim:{sid}: its base root is pinned as {e['base_root']} ({e['base_root_sha256'][:12]}), the "
                         f"base scene's pins name {base['root']} ({base['root_sha256'][:12]}): pin the plates again")
    base_dir = _base_ready(env, area, world, base)
    d = bim.scene_dir(env, sid)
    root = d / "root"
    if root.exists() and not force:
        raise SceneError(f"{root} exists (install it again with force)")
    new_root = d.parent / f".{d.name}.root"
    shutil.rmtree(new_root, ignore_errors=True)
    try:
        for r in base["rows"]:
            src, dest = base_dir / "root" / r["path"], new_root / r["path"]
            if not src.is_file():
                raise SceneError(f"{base['scene']}'s installed tree lacks {r['path']}: prepare it again")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dest)
        folder = new_root / Path(base["root"]).parent
        (folder / LAYER_NAME).write_bytes(layer)
        if edit is not None:
            (folder / EDIT_NAME).write_bytes(edit)
        text = root_text(new_root / base["root"], record["layer"]["sha256"],
                         None if edit is None else e["edit"]["sha256"])
        got = hashlib.sha256(text).hexdigest()
        if got != e["root_sha256"]:
            raise SceneError(f"bim:{sid}: its root is made here with sha256 {got[:12]}, the record pins "
                             f"{e['root_sha256'][:12]} (the root's form or its base moved): pin the plates again")
        (folder / ROOT_NAME).write_bytes(text)
        for name in (LAYER_NAME, ROOT_NAME) + (() if edit is None else (EDIT_NAME,)):
            os.chmod(folder / name, FILE_MODE)
        d.mkdir(parents=True, exist_ok=True)
        if root.exists():
            shutil.rmtree(root)
        new_root.rename(root)
    finally:
        shutil.rmtree(new_root, ignore_errors=True)
    out = {"scene": f"{bim.SOURCE}:{sid}", "area": area, "world": world, "base": base["scene"],
           "files": len(base["rows"]) + 2 + (edit is not None), "linked": len(base["rows"]),
           "layer_sha256": record["layer"]["sha256"], "root_sha256": e["root_sha256"],
           "rule": "the base scene's installed tree hard-linked (no byte copied), the plates layer and the plated root "
                   "written beside the base root"}
    if edit is not None:
        out["edit_sha256"] = e["edit"]["sha256"]
        out["rule"] += ", and the edit layer beside them"
    write_json(d / "installed.json", out)
    log(f"bim:{sid}: installed over {base['scene']} ({len(base['rows'])} files linked)")
    return out


def prepare(sid: str, env: SceneEnv, *, record: Optional[dict] = None, layer: Optional[bytes] = None,
            edit: Optional[bytes] = None, force: bool = False, log=print) -> Path:
    """The plated world's Isaac area manifest for this machine: installed (again only with ``force`` or when missing),
    measured (``bim.measure``: its identity against the pin when pinned, the checks, its census against its base's
    pinned census, an edited world's too), then ``manifest.json``. No GPU."""
    area, world = split(sid)
    record = record if record is not None else read_record(env, area)
    e = world_entry(record, world)
    d = bim.scene_dir(env, sid)
    root_layer = d / "root" / e["root"]
    if force or not root_layer.is_file() or read_json(d / "installed.json") is None:
        install(env, sid, record=record, layer=layer, edit=edit, force=True, log=log)
    base = base_of(env, area, world)
    adoc = bim.read_area(env, area)
    ident, checks = bim.measure(sid, d, root_layer, plated_rows(base, record, world), e.get("stage_sha256"),
                                base["census"], bim.probe_points(env, adoc), closure_sha256(base, record, world))
    write_json(d / "manifest.json", {
        "isaac_stage": str(root_layer),
        MANIFEST_KEY: {"scene": f"{bim.SOURCE}:{sid}", "family": bim.FAMILY, "release": bim.RELEASE,
                       "repo": bim.HUB_REPO, "revision": bim.REVISION, "building": base["building"],
                       "storey": base["storey"], "rung": base["corpus_rung"], "root_sha256": e["root_sha256"],
                       "stage_sha256": ident["stage_sha256"], "stage_pinned": e.get("stage_sha256") is not None,
                       "closure_sha256": closure_sha256(base, record, world), "checks": checks,
                       "world_rung": {"area": area, "ladder": LADDER, "rung": world,
                                      "w0_stage_sha256": base["w0_stage_sha256"]},
                       "plates": {"layer_sha256": record["layer"]["sha256"], "base_scene": base["scene"],
                                  "base_stage_sha256": base["stage_sha256"]},
                       **({} if e.get("edit") is None else {"edit": {
                           "name": e["edit"]["name"], "base": e["edit"]["base"], "sha256": e["edit"]["sha256"],
                           "objects": len(e["edit"]["objects"])}})}})
    log(f"bim:{sid}: stage {ident['stage_sha256'][:12]} ({ident['files']} files); {checks['physics_scene']}")
    return d / "manifest.json"


# ----- what the rest of the framework asks ----------------------------------------------------------------------------
def _ready(env: SceneEnv, sid: str, record: dict, entry: dict) -> List[str]:
    d = bim.scene_dir(env, sid)
    man, prep = read_json(d / "manifest.json"), read_json(d / "prepared.json")
    if man is None or prep is None:
        return [f"not installed here (./mapnav area plates {record['area']} installs the plated worlds)"]
    if entry.get("stage_sha256") is None:
        return ["its stage identity is not pinned yet"]
    if prep.get("stage_sha256") != entry["stage_sha256"]:
        return ["its stage is not the pinned one (install it again)"]
    if (man.get(MANIFEST_KEY) or {}).get("root_sha256") != entry["root_sha256"]:
        return ["installed from another plated root (install it again)"]
    if not Path(man.get("isaac_stage", "")).is_file():
        return ["its root layer is missing"]
    return []


def scenes(env: SceneEnv) -> List[Scene]:
    out = []
    for area in areas_with_plates(env):
        try:
            rec = read_record(env, area)
        except SceneError as exc:
            out.append(Scene(name=f"{bim.SOURCE}:{area}@?{SUFFIX}", source=bim.SOURCE, id=f"{area}@?{SUFFIX}",
                             kind="BIM world with number plates (not pinned)", state="missing", problems=[str(exc)]))
            continue
        for world, e in sorted(rec["worlds"].items()):
            sid = scene_id(area, world)
            p = _ready(env, sid, rec, e)
            what = world if e.get("edit") is None else f"{base_world(world)} edited by {edit_name(world)}"
            out.append(Scene(name=f"{bim.SOURCE}:{sid}", source=bim.SOURCE, id=sid,
                             kind=f"BIM world with number plates ({what} of {area}, indoor)",
                             state="ready" if not p else "needs prepare",
                             manifest=str(bim.scene_dir(env, sid) / "manifest.json") if not p else None, problems=p,
                             info={"area": area, "ladder": LADDER, "rung": world, "plates": True}))
    return out


def pinned_closures(repo) -> Iterable[Tuple[str, List[dict], str, str]]:
    """(scene id, closure rows, root's logical path, root's sha256) of every plated world whose stage is pinned (what
    ``bim.pinned_files`` holds of them); a floor whose records do not read is left out (as ``pinned_files`` does)."""
    if repo is None:
        return
    env = SceneEnv(repo=Path(repo))
    for area in areas_with_plates(repo):
        try:
            rec = read_record(repo, area)
        except SceneError:
            continue
        for world, e in sorted(rec["worlds"].items()):
            if not e.get("stage_sha256"):
                continue
            try:
                base = base_of(env, area, world)
            except SceneError:
                continue
            yield scene_id(area, world), plated_rows(base, rec, world), e["root"], e["root_sha256"]


def stage_sha256(repo, sid: str) -> Optional[str]:
    """The pinned stage identity of a plated world (None while not measured); SceneError when it is not pinned."""
    area, world = split(sid)
    return world_entry(read_record(repo, area), world).get("stage_sha256")


def ladder_entries(repo) -> Dict[str, dict]:
    """{stage sha256: {area, ladder, rung, group, baseline, plates}} of every pinned plated world: one pairing group
    per floor (``GROUP``), its baseline the plated W0 (``bim_rungs.ladder_stages``)."""
    out: Dict[str, dict] = {}
    if repo is None:
        return out
    for area in areas_with_plates(repo):
        try:
            rec = read_record(repo, area)
        except SceneError:
            continue
        for world, e in rec["worlds"].items():
            if e.get("stage_sha256"):
                out[e["stage_sha256"]] = {"area": area, "ladder": None if world == W0 else LADDER, "rung": world,
                                          "group": GROUP, "baseline": world == W0, "plates": True}
    return out


__all__ = ["BASE_INFO", "EDIT_BASES", "EDIT_DIR", "EDIT_NAME", "EDIT_NAME_RE", "EDIT_ROOT_TEMPLATE", "EDIT_SEP",
           "GROUP", "LADDER", "LAYER_DIR", "LAYER_NAME", "ROOT_NAME", "ROOT_SOURCE", "ROOT_TEMPLATE",
           "SCHEMA", "SUFFIX", "W0", "areas_with_plates", "base_info", "base_of", "base_scene_id", "base_world",
           "closure_sha256", "edit_bytes", "edit_name", "edit_rel",
           "install", "ladder_entries", "layer_bytes", "layer_rel", "pinned_closures", "plated_rows", "prepare",
           "read_record", "record_path", "root_text", "scene_id", "scenes", "split", "stage_sha256", "world_entry"]
