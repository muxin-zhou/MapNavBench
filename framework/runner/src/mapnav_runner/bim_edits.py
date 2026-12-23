"""A BIM floor's edited worlds (DECISIONS fw-61 DRAFT): its W0 changed by an edit of ours, each world a whole pinned stage
of its own, the plated W0 with one more layer (``mapnav_eval.scenes.bim_plates``: the scene ``bim:<A>@W0+<name>+plates``),
pinned in the floor's plates record beside its other worlds. Made for the world ladder's W2 (obstructed: the place
graph unchanged, a walked length of the trip longer by more than 1 m), which no construction time of the corpus gives
on the long trips' floors (fw-58).

    ./mapnav area plates <A> --pin --edits FILE   make each edit FILE names, install and measure its world here over
                                                  the floor's pinned plates and its prepared W0, and pin it: its edit
                                                  layer (``data/bim/edits/<A>/<name>.usda``), its world's entry in
                                                  ``data/bim/plates_<A>.json`` (added: every other entry stays as it
                                                  is) and its world file (``data/bim/worlds/<A>/plates/W0+<name>.json``)
    ./mapnav area plates <A>                      another machine (``bim_plates.make``): every pinned world installed
                                                  and measured here, an edited one with its edit layer from the checkout

AN EDIT (``FILE``, ``DRAFT_SCHEMA``: {"schema", "area", "edits": {<name>: {"base": "W0", "label": "W<n>", "rule":
words, "objects": [{"source", "translate", "rotate_z_deg"}, ...]}}}): each object a copy of a prim of the base stage
(``source``), taken whole by an internal reference (its geometry, looks, colliders and labels as the corpus authored
them, and the corpus's own opinions on it), its own transform replaced by a translation (``translate``, metres) and a
turn about z (``rotate_z_deg``): the layer (``edit_text``) is an ``over`` of the base's default prim holding one Xform
(``EDIT_PRIM``) with the copies (``Copy_<nn>``), nothing else. Where the copies stand is the caller's choice, named in
the edit's ``rule``; the label is the world file's (``W1`` or above, its level on the caller's ladder). Measured in
the installed stage before anything is written (``check_copies``): each source is a prim of the stage whose world
transform is a translation and a turn about z, and holds no rigid body (so a copy is its source moved, as static as
it); each copy's world transform is the one given and it holds as many prims as its source; the census is its base's
(``bim_plates.prepare``). Refused (``EditsRefused``): a draft of another form, schema or area; a name, base or label
of another form; an edit already pinned (re-pin on purpose: take its entry, layer and world file away first); a
floor with no plates pinned; any check above.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence

DRAFT_SCHEMA = "mapnav.bim_edits/1"
MADE_BY = "mapnav_runner.bim_edits/1"
EDIT_PRIM = "MapnavEdit"
LABEL_RE = re.compile(r"^W[1-9][0-9]*$")
EDIT_KEYS = ("base", "label", "rule", "objects")
OBJECT_KEYS = ("source", "translate", "rotate_z_deg")
MAX_OBJECTS = 64
TOLERANCE = 1e-6                 # a world transform as given, entry by entry


class EditsRefused(ValueError):
    """An edit cannot be pinned as given (a refusal in one line)."""


def _f(v: float) -> str:
    return repr(float(v))


def edit_text(area: str, name: str, objects: Sequence[dict], default_prim: str) -> bytes:
    """An edit layer's bytes: an ``over`` of the default prim holding ``EDIT_PRIM`` and one copy per object, each an
    internal reference to its source with its own translation (double3) and turn about z (float, as the corpus's)."""
    out = ["#usda 1.0", "(", f'    defaultPrim = "{default_prim}"',
           f'    doc = "map2world edit {name} of {area}: copies of the stage\'s own objects (DECISIONS fw-61)"',
           "    metersPerUnit = 1", '    upAxis = "Z"', ")", "", f'over "{default_prim}"', "{",
           f'    def Xform "{EDIT_PRIM}"', "    {"]
    for i, o in enumerate(objects):
        x, y, z = (_f(v) for v in o["translate"])
        out += ([""] if i else []) + [
            f'        def "Copy_{i:02d}" (', f"            prepend references = <{o['source']}>", "        )",
            "        {", f"            double3 xformOp:translate = ({x}, {y}, {z})",
            f"            float xformOp:rotateZ = {_f(o['rotate_z_deg'])}",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]', "        }"]
    out += ["    }", "}", ""]
    return "\n".join(out).encode()


def copy_path(default_prim: str, i: int) -> str:
    return f"/{default_prim}/{EDIT_PRIM}/Copy_{i:02d}"


def read_draft(path: Path, area: str) -> Dict[str, dict]:
    """A draft's edits ({name: edit}), checked (module docstring); EditsRefused else."""
    from mapnav_eval.scenes import bim_plates
    from mapnav_eval.sim.world import PRIM_PATH
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise EditsRefused(f"{path}: {type(exc).__name__}: {exc}") from None
    if not isinstance(doc, dict) or set(doc) != {"schema", "area", "edits"} or doc["schema"] != DRAFT_SCHEMA:
        raise EditsRefused(f"{path}: a draft is {{schema: {DRAFT_SCHEMA}, area, edits}}")
    if doc["area"] != area:
        raise EditsRefused(f"{path} is a draft of {doc['area']!r}, not of {area}")
    if not isinstance(doc["edits"], dict) or not doc["edits"]:
        raise EditsRefused(f"{path}: its edits are {{name: edit}}, at least one")
    for name, e in doc["edits"].items():
        at = f"{path}: edit {name!r}"
        if not bim_plates.EDIT_NAME_RE.match(name):
            raise EditsRefused(f"{at}: a name is {bim_plates.EDIT_NAME_RE.pattern}")
        if not isinstance(e, dict) or set(e) != set(EDIT_KEYS):
            raise EditsRefused(f"{at}: an edit is {{{', '.join(EDIT_KEYS)}}}")
        if e["base"] not in bim_plates.EDIT_BASES:
            raise EditsRefused(f"{at}: an edit changes {' or '.join(bim_plates.EDIT_BASES)}, not {e['base']!r}")
        if not isinstance(e["label"], str) or not LABEL_RE.match(e["label"]):
            raise EditsRefused(f"{at}: its label is its world file's, W1 or above, not {e['label']!r}")
        if not isinstance(e["rule"], str) or not e["rule"].strip():
            raise EditsRefused(f"{at}: its rule says in words where its copies stand and why")
        objs = e["objects"]
        if not isinstance(objs, list) or not 1 <= len(objs) <= MAX_OBJECTS:
            raise EditsRefused(f"{at}: its objects are a list of 1 to {MAX_OBJECTS}")
        for j, o in enumerate(objs):
            if not isinstance(o, dict) or set(o) != set(OBJECT_KEYS):
                raise EditsRefused(f"{at}, object {j}: an object is {{{', '.join(OBJECT_KEYS)}}}")
            if not isinstance(o["source"], str) or not PRIM_PATH.match(o["source"]):
                raise EditsRefused(f"{at}, object {j}: its source is an absolute prim path, not {o['source']!r}")
            nums = list(o["translate"]) if isinstance(o["translate"], list) and len(o["translate"]) == 3 else None
            nums = None if nums is None else nums + [o["rotate_z_deg"]]
            if nums is None or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                       for v in nums):
                raise EditsRefused(f"{at}, object {j}: translate is three finite numbers, rotate_z_deg one")
    return doc["edits"]


def check_copies(stage_root: Path, default_prim: str, objects: Sequence[dict]) -> List[dict]:
    """The installed edited stage's copies against their objects (module docstring), one row each ({copy, source,
    prims}); EditsRefused at the first that fails."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(stage_root), Usd.Stage.LoadAll)
    if stage is None:
        raise EditsRefused(f"{stage_root} does not open")
    xc = UsdGeom.XformCache()
    every = Usd.TraverseInstanceProxies()
    rows = []
    for i, o in enumerate(objects):
        src, path = stage.GetPrimAtPath(o["source"]), copy_path(default_prim, i)
        cp = stage.GetPrimAtPath(path)
        if not src.IsValid() or not src.IsActive():
            raise EditsRefused(f"copy {i}: its source {o['source']} is not an active prim of the base stage")
        if not cp.IsValid():
            raise EditsRefused(f"copy {i}: {path} does not compose")
        ms = np.array(xc.GetLocalToWorldTransform(src), float)
        rot = ms[:2, :2]
        if not (np.allclose(ms[2, :3], (0, 0, 1), atol=TOLERANCE) and np.allclose(ms[:2, 2], 0, atol=TOLERANCE)
                and np.allclose(rot @ rot.T, np.eye(2), atol=TOLERANCE) and np.linalg.det(rot) > 0):
            raise EditsRefused(f"copy {i}: its source {o['source']}'s world transform is not a translation and a turn "
                               "about z")
        a = math.radians(float(np.float32(o["rotate_z_deg"])))
        want = np.array([[math.cos(a), math.sin(a), 0, 0], [-math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0],
                         [*map(float, o["translate"]), 1]])
        got = np.array(xc.GetLocalToWorldTransform(cp), float)
        if not np.allclose(got, want, atol=TOLERANCE):
            raise EditsRefused(f"copy {i}: {path}'s world transform is not the one given")
        src_prims, cp_prims = list(Usd.PrimRange(src, every)), list(Usd.PrimRange(cp, every))
        if len(src_prims) != len(cp_prims):
            raise EditsRefused(f"copy {i}: {path} holds {len(cp_prims)} prims, its source {len(src_prims)}")
        if any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in src_prims):
            raise EditsRefused(f"copy {i}: its source {o['source']} holds a rigid body (a copy is static)")
        rows.append({"copy": path, "source": o["source"], "prims": len(cp_prims)})
    return rows


def pin(area: str, machine=None, *, source: Path, log=print) -> dict:
    """``./mapnav area plates <A> --pin --edits FILE`` (module docstring); returns what the command prints."""
    from mapnav_eval.scenes import SceneError, bim, bim_plates
    from mapnav_eval.scenes.base import read_json
    from . import bim_areas
    from .bim_plates import read_record, record_path, world_files
    from .paths import REPO
    from .scenes_cli import scene_env
    machine = machine if machine is not None else bim_areas._machine()
    record = read_record(area)
    if record is None:
        raise EditsRefused(f"{area} pins no plates yet: an edited world is a plated world (./mapnav area plates "
                           f"{area} --pin --worlds W0,...)")
    path = record_path(area)
    if path.read_text() != json.dumps(record, indent=1) + "\n":
        raise EditsRefused(f"{path} does not read back as written: refused, so that no other entry changes")
    edits = read_draft(source, area)
    for name in sorted(edits):
        world = f"{edits[name]['base']}{bim_plates.EDIT_SEP}{name}"
        if world in record["worlds"]:
            raise EditsRefused(f"{bim_plates.scene_id(area, world)} is pinned already: re-pin on purpose by taking its "
                               "entry, its edit layer and its world file away first")
    env = scene_env(machine)
    layer = bim_plates.layer_bytes(REPO, record)
    made: Dict[str, dict] = {}
    raws: Dict[str, bytes] = {}
    checked = {}
    for name in sorted(edits):
        e = edits[name]
        world = f"{e['base']}{bim_plates.EDIT_SEP}{name}"
        sid = bim_plates.scene_id(area, world)
        try:
            base = bim_plates.base_of(env, area, world)
            base_root = bim.scene_dir(env, bim_plates.base_scene_id(area, world)) / "root" / base["root"]
            prim = bim_plates.base_info(base_root)["default_prim"]
            raw = edit_text(area, name, e["objects"], prim)
            edit_sha = hashlib.sha256(raw).hexdigest()
            text = bim_plates.root_text(base_root, record["layer"]["sha256"], edit_sha)
        except SceneError as exc:
            raise EditsRefused(f"{sid}: {exc}") from None
        entry = {"base_scene": base["scene"], "base_root": base["root"], "base_root_sha256": base["root_sha256"],
                 "base_stage_sha256": base["stage_sha256"],
                 "root": (Path(base["root"]).parent / bim_plates.ROOT_NAME).as_posix(),
                 "root_sha256": hashlib.sha256(text).hexdigest(), "root_bytes": len(text), "stage_sha256": None,
                 "edit": {"name": name, "base": e["base"], "label": e["label"], "rule": e["rule"], "made_by": MADE_BY,
                          "file": bim_plates.edit_rel(area, name), "sha256": edit_sha, "bytes": len(raw),
                          "objects": [{k: o[k] for k in OBJECT_KEYS} for o in e["objects"]]}}
        draft = {**record, "worlds": {**record["worlds"], **made, world: entry}}
        try:
            bim_plates.prepare(sid, env, record=draft, layer=layer, edit=raw, force=True, log=log)
        except SceneError as exc:
            raise EditsRefused(f"{sid}: {exc}") from None
        d = bim.scene_dir(env, sid)
        checked[world] = check_copies(d / "root" / entry["root"], prim, e["objects"])
        prep = read_json(d / "prepared.json")
        entry["stage_sha256"] = prep["stage_sha256"]
        entry["obstacle_colliders"] = prep["checks"]["obstacle_colliders"]
        made[world], raws[world] = entry, raw
        n = len(e["objects"])
        log(f"{sid}: {n} {'copy' if n == 1 else 'copies'}, edit {edit_sha[:12]}, stage {entry['stage_sha256'][:12]}")
    record = {**record, "worlds": {**record["worlds"], **made}}
    for world, raw in raws.items():
        out = REPO / made[world]["edit"]["file"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
    path.write_text(json.dumps(record, indent=1) + "\n")
    for p, data in world_files(area, record).items():
        if not p.is_file() or p.read_bytes() != data:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    return {"area": area, "pinned": True,
            "edits": {w: {"stage_sha256": e["stage_sha256"], "edit_sha256": e["edit"]["sha256"],
                          "label": e["edit"]["label"], "copies": checked[w]} for w, e in made.items()}}


__all__ = ["DRAFT_SCHEMA", "EDIT_KEYS", "EDIT_PRIM", "EditsRefused", "LABEL_RE", "MADE_BY", "MAX_OBJECTS",
           "OBJECT_KEYS", "TOLERANCE", "check_copies", "copy_path", "edit_text", "pin", "read_draft"]
