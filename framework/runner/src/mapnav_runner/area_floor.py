"""An indoor MapLadder area's free floor in its store (owner decision O91): ``./mapnav area floor <A> [--pin]``.

The area's Isaac stage (the scene its manifest names, as this machine prepared it: ``Machine.area_stage``) has its
colliders read in the area's box by the scene source's Python with pxr (``mapnav_eval.scenes.colliders``: the CPU, no
GPU, no Isaac, a few seconds) and made into its free floor (``free_floor.make``) in ``<store>/area_<A>/truth/
free_floor/``. ``--pin``: the manifest pins no free floor yet, so the one made is pinned (``free_floor``: its record's
sha256, which pins its arrays); without it the free floor made must be the pinned one. A pinned free floor is changed on
purpose only: its pin set to null, then made with ``--pin`` (its episodes are drawn and pinned again after it). A test
area's command prints its pins only (O24). An outdoor area has none: MapLadder's walkable rule is a street's.

The area check's line (``status``): the free floor's files as pinned, made from the area's pinned truth (its frame and
G*: ``truth_problems``, as the draw refuses one that is not) and from this machine's stage where it has one; PENDING for
an indoor area that pins none yet.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Callable, List, Optional, Tuple

from . import free_floor
from .areas import (AreaRefused, FAIL, PASS, PENDING, _write, checked_file, current_machine, prepared_root,
                    read_manifest, shown, write_manifest)

COMMAND_WORDS = "./mapnav area floor"
RULE_WORDS = "O91: the point's free floor of the scene's colliders (mapnav_runner.free_floor)"
FILES = (free_floor.RECORD, *free_floor.ARRAYS.values())
GSTAR = "truth/gt_graph/gt_graph.json"


def floor_rel(name: str = free_floor.RECORD) -> str:
    return f"{free_floor.FOLDER}/{name}"


def gstar_pin(manifest: dict) -> str:
    """The sha256 the manifest pins G*'s file by (the store's file is checked against it where it is read)."""
    return manifest["files"][GSTAR]["sha256"]


def truth_problems(floor, manifest: dict, spec: dict) -> Optional[str]:
    """Why the free floor does not serve the area's pinned truth (``free_floor.truth_problems``); None: it does."""
    return free_floor.truth_problems(floor.record, spec["frame"], gstar_pin(manifest))


def is_indoor(manifest: dict) -> bool:
    """An indoor area (its dataset config's suite, as the area check reads it)."""
    return str(manifest["dataset"].get("config")).startswith("indoor")


def stage_of(area: str, machine) -> Tuple[Path, dict]:
    """(the area's Isaac stage, its scene and identity as its prepared manifest records them)."""
    found, why = machine.area_stage(area)
    if found is None:
        raise AreaRefused(f"area {area} has no Isaac stage on this machine: {why}")
    try:
        doc = json.loads(Path(found).read_text())
    except (OSError, ValueError) as exc:
        raise AreaRefused(f"the stage manifest {found} of {area} cannot be read: {exc}") from None
    scene = doc.get("mapnav_scene") or {}
    stage = Path(doc.get("isaac_stage") or "")
    if not stage.is_file():
        raise AreaRefused(f"the stage of {area} ({stage}) does not exist")
    return stage, {"scene": scene.get("scene"), "stage_sha256": scene.get("stage_sha256"),
                   "stage_identity": scene.get("stage_identity")}


def read_colliders(area: str, manifest: dict, machine, stage: Path, box, work: Path, log=print):
    """(triangles, the reader's record) of the stage's colliders in ``box``, read by the scene source's Python with pxr
    into ``work``."""
    from mapnav_eval.scenes import colliders
    from .scenes_cli import scene_env
    try:
        python = colliders.usd_python(manifest["scene"], scene_env(machine))
        colliders.run(stage, box, work, python, log)
        tri, _, record = colliders.load(work)
    except colliders.CollidersRefused as exc:
        raise AreaRefused(str(exc)) from None
    return tri, record


def make(area: str, machine=None, *, pin: bool = False,
         reader: Optional[Callable] = None, log=print) -> dict:
    """Make the area's free floor into its store (module text); ``reader(area, manifest, machine, stage, box, work,
    log)`` reads the colliders (default ``read_colliders``). Returns what the command prints."""
    machine = machine if machine is not None else current_machine()
    manifest = read_manifest(area)
    if not is_indoor(manifest):
        raise AreaRefused(f"area {area} is outdoors: a free floor is an indoor area's (O91)")
    pinned = manifest.get("free_floor")
    if pin and pinned:
        raise AreaRefused(f"the manifest of {area} pins a free floor already: --pin pins a new one (set free_floor to "
                          "null first to make it again on purpose, then draw and pin its episodes again)")
    if not pin and not pinned:
        raise AreaRefused(f"the manifest of {area} pins no free floor yet: {COMMAND_WORDS} {area} --pin")
    folder = prepared_root(area, machine)
    spec = json.loads(checked_file(folder, "truth/area.json", manifest).read_text())
    gstar = json.loads(checked_file(folder, GSTAR, manifest).read_text())
    stage, info = stage_of(area, machine)
    box = free_floor.box_of(spec["frame"])
    say = log if manifest["split"] == "dev" else (lambda *_: None)      # a test area's command: its pins only (O24)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f".{folder.name}.colliders-", dir=folder.parent) as work:
        tri, colliders = (reader or read_colliders)(area, manifest, machine, stage, box, Path(work), say)
        try:
            raw, record = free_floor.make(tri, spec["frame"], gstar, area=area, stage=info, colliders=colliders,
                                          gstar_sha256=gstar_pin(manifest), log=say)
        except free_floor.FloorRefused as exc:
            raise AreaRefused(str(exc)) from None
        del tri
    digest = hashlib.sha256(raw[free_floor.RECORD]).hexdigest()
    if pinned and pinned["sha256"] != digest:
        raise AreaRefused(f"the free floor made here has sha256 {digest}, the manifest of {area} pins "
                          f"{pinned['sha256']} (the stage, its colliders' reader or the rule changed: re-pin on "
                          "purpose by setting free_floor to null and making it with --pin)")
    for name in FILES:
        _write(folder, floor_rel(name), raw[name], manifest["split"])
    _write(folder, floor_rel(free_floor.MADE), free_floor.made_record(record, time.time() - t0, colliders),
           manifest["split"])
    if pin:
        manifest["free_floor"] = {"file": floor_rel(), "sha256": digest, "bytes": len(raw[free_floor.RECORD]),
                                  "rule": RULE_WORDS}
        write_manifest(area, manifest)
    out = {"area": area, "free_floor_sha256": digest, "written": str(folder / free_floor.FOLDER), "pinned": pin}
    if manifest["split"] == "dev":
        out["counts"] = record["counts"]
        out["stage"] = info
    return out


def kept(manifest: dict, folder: Path) -> List[str]:
    """The free floor's files a prepare keeps (``areas.prepare``): all of them when its record is the pinned one and
    each array the record's."""
    pin = manifest.get("free_floor")
    if not pin:
        return []
    try:
        free_floor.read(folder, pin)
    except free_floor.FloorRefused:
        return []
    return [floor_rel(name) for name in (*FILES, free_floor.MADE) if (folder / floor_rel(name)).is_file()]


def status(area: str, manifest: dict, folder: Optional[Path], machine=None) -> List[Tuple[str, str, str]]:
    """The area check's free-floor line (none outdoors): PENDING while an indoor area pins none; with the store
    (``folder``) its files against the pin, and its stage against this machine's where it has one."""
    if not is_indoor(manifest):
        return []
    pin = manifest.get("free_floor")
    if not pin:
        return [(PENDING, "free floor", f"not made yet: {COMMAND_WORDS} {area} --pin, then its episodes drawn and "
                                        "pinned again (O91)")]
    if folder is None:
        return []
    try:
        floor = free_floor.read(folder, pin)
        spec = json.loads(checked_file(folder, "truth/area.json", manifest).read_text())
    except (free_floor.FloorRefused, AreaRefused) as exc:
        return [(FAIL, "free floor", f"{exc}: {COMMAND_WORDS} {area}")]
    stale = truth_problems(floor, manifest, spec)
    if stale:
        return [(FAIL, "free floor", f"{stale}: made again on purpose (free_floor set to null, {COMMAND_WORDS} {area} "
                                     "--pin, then its episodes drawn and pinned again)")]
    machine = machine if machine is not None else current_machine()
    try:
        _, info = stage_of(area, machine)
    except AreaRefused:
        info = None
    made = floor.record.get("stage") or {}
    if info is not None and made.get("stage_identity") != info["stage_identity"]:
        return [(FAIL, "free floor", f"made from the stage of identity {str(made.get('stage_identity'))[:12]}, this "
                                     f"machine's is {str(info['stage_identity'])[:12]}: {COMMAND_WORDS} {area}")]
    c = floor.record["counts"]
    detail = f"{shown(Path(folder) / free_floor.FOLDER)} as pinned ({pin['sha256'][:12]}...)"
    if manifest["split"] == "dev":
        detail += (f": {c['free_floor_area_m2']} m2 of free floor, {c['start_cells']} start cells, "
                   f"{c['gstar_nodes_on_the_free_floor']} of G*'s {c['gstar_nodes']} nodes on it")
    detail += ("; made from this machine's stage" if info is not None else "; no stage here to compare")
    return [(PASS, "free floor", detail)]
