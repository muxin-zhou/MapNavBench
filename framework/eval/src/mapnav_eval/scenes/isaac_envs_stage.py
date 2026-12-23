#!/usr/bin/env python3
"""The stage of one NVIDIA Isaac Sim environment for the harness: the publisher's stage as published.

NVIDIA publishes its environment stages (``Isaac/Environments/<Environment>/<stem>.usd`` of the Isaac Sim 5.1 assets)
in metres with Z up and the publisher's own colliders, with its doors closed, and with no physics scene, which the
harness's simulator needs to start its physics. So the rule of ours (``RULE``) is one layer and nothing else, the
same for every environment:

- the publisher's stage (its default prim) referenced unchanged at ``SCENE``, with no transform of ours, in a layer of
  metersPerUnit 1 and up axis Z (a stage whose metersPerUnit is not authored as 1, or whose up axis is not Z, is
  refused), so the stage's world frame is the publisher's;
- one physics scene at ``PHYSICS`` when the published stage's default prim holds none (one that holds one keeps it
  and gets none of ours; one that holds two is refused);
- every door the scene's openings list names (``--openings``: prims under the publisher's default prim, each
  carrying a collider) deactivated whole, leaf and frame, as GRScenes' publisher deactivates its homes' doors, so
  that a doorway is open where the ground truth takes a door as an opening;
- nothing else: no collider, light or prim of ours.

The layer is written from ``LAYER``, not by a USD writer, so its bytes depend only on its inputs (the scene, the
server, the assets' version, the pins' sha256, the publisher's stage's sha256, the openings list's sha256 and its
prims, the sha256 of the scene's renderer settings, this rule and whether the physics scene is ours), never on the USD
version or the machine: the publisher's stage is reached through the store's ``_data`` link, relative to the layer.
The renderer settings themselves are not in the layer (render settings take effect from the stage the app opens, and
the Isaac backend sets them from the scene's manifest); their sha256 is, so the stage identity changes with them
(rule /2; /1 had no such input).

    python -I -B isaac_envs_stage.py make --source REL --out stage.usd --record stage.json --inputs INPUTS.json \
        --data DATA --pins PINS.json [--openings OPENINGS.json]   # writes the layer, then checks it as verify does
    python -I -B isaac_envs_stage.py verify --stage stage.usd --record stage.json --data DATA --pins PINS.json \
        [--openings OPENINGS.json]

Both run in any Python with pxr (usd-core), on the CPU. The check: the layer is the rule's for its inputs, it names
no absolute asset, the composed stage is in metres with up axis Z and holds exactly one physics scene, it carries the
publisher's colliders (a stage with none is refused: the point could stand on nothing), every door of the openings
list is inactive in it, the publisher's stage, opened as published, reaches its files as pinned (``reach_problems``:
every layer it composes is a pinned layer, and every pinned layer is composed; every asset an attribute names
resolves to a pinned asset, and every pinned asset is named; every MDL module a pinned MDL file imports from beside
it is a pinned module, and every pinned module is so imported; every other file a pinned MDL file names in its body
is a pinned texture or asset, and every pinned texture is so named), and its composed scene (``composed_digest``) is
the record's. Our layer only deactivates and adds a physics scene, so the composed stage reaches nothing the
publisher's stage does not. The record also counts what
the check saw: colliders and their approximation, the plane colliders' heights, the meshes under no collider by kind,
joints, inactive prims, lights, asset values.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

RULE = "mapnav.isaac_envs_stage/2"
SCHEMA = "mapnav.isaac_envs_stage_record/1"
WORLD, SCENE, PHYSICS = "/World", "/World/scene", "/World/physicsScene"
LAYER_KEY = "mapnav_isaac_envs"
ROLES = ("layer", "asset", "module", "texture")     # what a pinned file is to the stage
OPENINGS_SCHEMA = "mapnav.isaac_envs_openings/1"
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")    # a prim name of an opening's path
DIGEST_ATTRS = ("physics:collisionEnabled", "physics:approximation", "visibility", "purpose")
LAYER = """#usda 1.0
(
    customLayerData = {{
        dictionary {key} = {{
{fields}
        }}
    }}
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def Xform "scene" (
        prepend references = @{source}@
    )
    {{
{overs}    }}
{physics}}}
"""
PHYSICS_PRIM = """
    def PhysicsScene "physicsScene"
    {
    }
"""
PLAIN = re.compile(r"^[A-Za-z0-9_.:/ -]*$")      # what a value of the layer may hold (no quote, no escape)
LAYER_INPUTS = ("scene", "server", "version", "pins_sha256", "source_sha256", "openings_sha256",
                "render_settings_sha256")
MDL_IMPORT = re.compile(r"^\s*(?:import|using)\s+\.::([A-Za-z_][A-Za-z0-9_]*)", re.M)   # a module beside the importer
MDL_TEXTURE = re.compile(r'texture_2d\(\s*"([^"]+)"')                 # a file an MDL material's body names


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def openings_of(doc) -> list:
    """The prims an openings list names (paths below the publisher's default prim, ``A`` or ``A/B``), checked for
    its form: plain prim names, none twice, none inside another. None: no list (an empty one)."""
    if doc is None:
        return []
    prims = doc.get("prims") if isinstance(doc, dict) else None
    if doc.get("schema") != OPENINGS_SCHEMA or not isinstance(prims, list) or not all(
            isinstance(p, str) and p and all(NAME.match(n) for n in p.split("/")) for p in prims):
        raise SystemExit(f"refused: an openings list is {OPENINGS_SCHEMA} with prims as paths of plain prim names")
    if len(set(prims)) != len(prims):
        raise SystemExit("refused: the openings list names a prim twice")
    nested = sorted(p for p in prims for q in prims if p != q and p.startswith(q + "/"))
    if nested:
        raise SystemExit(f"refused: the openings list names prims inside other ones it names: {nested[:3]}")
    return sorted(prims)


def overs_text(openings) -> str:
    """The overs that deactivate the openings, nested as their paths are, in their sorted order."""
    tree = {}
    for path in sorted(openings):
        node = tree
        for name in path.split("/"):
            node = node.setdefault(name, {})
        node[None] = True                                 # this prim is deactivated

    def emit(node, depth):
        pad, out = "    " * depth, []
        for name in sorted(k for k in node if k is not None):
            child = node[name]
            meta = f" (\n{pad}    active = false\n{pad})" if child.get(None) else ""
            out.append(f'{pad}over "{name}"{meta}\n{pad}{{\n{emit(child, depth + 1)}{pad}}}\n')
        return "".join(out)
    return emit(tree, 2)


def layer_text(source: str, inputs: dict, physics_scene: bool, openings=()) -> str:
    """The layer of the rule for these inputs: the same inputs give the same bytes."""
    values = {"rule": RULE, "physics_scene": "ours" if physics_scene else "the publisher",
              **{k: str(inputs[k]) for k in LAYER_INPUTS}}
    bad = [k for k, v in values.items() if not PLAIN.match(v)] + ([] if PLAIN.match(source) else ["source"])
    bad += [p for p in openings if not all(NAME.match(n) for n in p.split("/"))]
    if bad:
        raise SystemExit(f"refused: the layer's values must be plain text: {bad}")
    fields = "\n".join(f'            string {k} = "{values[k]}"' for k in sorted(values))
    return LAYER.format(key=LAYER_KEY, fields=fields, source=source, overs=overs_text(openings),
                        physics=PHYSICS_PRIM if physics_scene else "")


def composed_digest(stage):
    """sha256 over every prim under ``WORLD`` as composed (inactive prims and instance proxies included): path, type,
    active, whether it is a collider, the collision and visibility attributes and the local transform. Returns
    (digest, prim count)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    h, n = hashlib.sha256(), 0
    top = stage.GetPrimAtPath(WORLD)
    if not top:
        return hashlib.sha256(b"missing /World").hexdigest(), 0
    for p in Usd.PrimRange(top, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        vals = []
        for name in DIGEST_ATTRS:
            at = p.GetAttribute(name)
            vals.append(repr(at.Get()) if at and at.HasAuthoredValue() else "-")
        xf = UsdGeom.Xformable(p)
        m = xf.GetLocalTransformation() if xf else None
        mat = ",".join(f"{m[i][j]:.9g}" for i in range(4) for j in range(4)) if m is not None else "-"
        h.update(f"{p.GetPath()}|{p.GetTypeName()}|{int(p.IsActive())}|{int(p.HasAPI(UsdPhysics.CollisionAPI))}|"
                 f"{'|'.join(vals)}|{mat}\n".encode())
        n += 1
    return h.hexdigest(), n


def reach_problems(stage, stage_file: Optional[Path], data: Path, pins: dict, top_path: str = SCENE) -> tuple:
    """How a stage reaches the publisher's files, against the pins and their roles: the publisher's stage opened as
    published (``stage_file`` None, ``top_path`` its default prim), or our composed stage (``stage_file`` our layer,
    left out of the layers). The server's layout has no links, so each file is taken as it is, relative to ``data``.
    Returns (problems, the counts)."""
    from pxr import Sdf, Usd
    by_role = {r: {k for k, v in pins["files"].items() if v.get("role") == r} for r in ROLES}
    problems, real_data = [], os.path.realpath(data)
    own = os.path.realpath(stage_file) if stage_file is not None else None

    def as_is(path):
        return os.path.relpath(os.path.realpath(path), real_data)
    composed = set()
    for lyr in stage.GetUsedLayers():
        if not lyr.realPath or os.path.realpath(lyr.realPath) == own:
            continue
        composed.add(as_is(lyr.realPath))
    outside = sorted(composed - by_role["layer"])
    if outside:
        problems.append(f"{len(outside)} composed layers are not pinned layers: {outside[:3]}")
    absent = sorted(by_role["layer"] - composed)
    if absent:
        problems.append(f"{len(absent)} pinned layers are not composed: {absent[:3]}")
    values, files, unresolved, unpinned = 0, set(), [], []
    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    top = stage.GetPrimAtPath(top_path)
    for p in (Usd.PrimRange(top, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)) if top else []):
        for at in p.GetAttributes():
            if at.GetTypeName() not in asset_types:
                continue
            v = at.Get()
            for ap in (list(v) if at.GetTypeName() == Sdf.ValueTypeNames.AssetArray else [v]) if v is not None else []:
                if not ap.path:
                    continue
                values += 1
                if not ap.resolvedPath:
                    unresolved.append(f"{p.GetPath()}.{at.GetName()} {ap.path}")
                    continue
                rel = as_is(ap.resolvedPath)
                files.add(rel)
                if rel not in pins["files"]:
                    unpinned.append(f"{p.GetPath()}.{at.GetName()} {rel}")
    if unresolved:
        problems.append(f"{len(unresolved)} asset values resolve to no file: {unresolved[:3]}")
    if unpinned:
        problems.append(f"{len(unpinned)} asset values resolve to a file that is not pinned: {unpinned[:3]}")
    unnamed = sorted(by_role["asset"] - files)
    if unnamed:
        problems.append(f"{len(unnamed)} pinned assets are named by no attribute: {unnamed[:3]}")
    imported, missing, textures, untextured = set(), [], set(), []
    for key in sorted(k for k in pins["files"] if k.endswith(".mdl")):
        path = Path(data) / key
        text = path.read_text(errors="replace") if path.is_file() else ""
        for name in MDL_IMPORT.findall(text):
            module = f"{os.path.dirname(key)}/{name}.mdl"
            imported.add(module)
            if module not in by_role["module"]:
                missing.append(f"{key} imports {name}")
        for rel in MDL_TEXTURE.findall(text):
            target = rel if "://" in rel or rel.startswith("/") else os.path.normpath(
                os.path.join(os.path.dirname(key), rel))
            textures.add(target)
            if target not in by_role["texture"] | by_role["asset"]:
                untextured.append(f"{key} names {rel}")
    if missing:
        problems.append(f"{len(missing)} MDL imports are not pinned modules: {missing[:3]}")
    lone = sorted(by_role["module"] - imported)
    if lone:
        problems.append(f"{len(lone)} pinned modules are imported by no pinned MDL file: {lone[:3]}")
    if untextured:
        problems.append(f"{len(untextured)} files MDL materials name are not pinned: {untextured[:3]}")
    unused = sorted(by_role["texture"] - textures)
    if unused:
        problems.append(f"{len(unused)} pinned textures are named by no pinned MDL file: {unused[:3]}")
    return problems, {"layers": len(composed), "asset_values": values, "asset_files": len(files),
                      "modules": len(imported), "mdl_textures": len(textures)}


def check(stage_file: Path, data: Path, pins: dict, source_abs: str, openings=()) -> dict:
    """The composed stage's facts and problems (see the module's docstring); ``source_abs`` is the publisher's
    stage, whose reach is checked as published."""
    from collections import Counter
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUtils
    problems = []
    layer = Sdf.Layer.FindOrOpen(str(stage_file))
    found = []
    UsdUtils.ModifyAssetPaths(layer, lambda p: (found.append(p) if p.startswith("/") or "://" in p else None) or p)
    if found:
        problems.append(f"absolute asset paths in the layer: {sorted(set(found))[:3]}")
    stage = Usd.Stage.Open(str(stage_file))
    mpu, up = UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)
    if mpu != 1.0 or up != "Z":
        problems.append(f"the stage is in {mpu} m per unit with up axis {up}, not metres and Z")
    top = stage.GetPrimAtPath(WORLD)
    pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    prims = list(Usd.PrimRange(top, pred)) if top else []
    physics = [str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Scene)]
    if len(physics) != 1:
        problems.append(f"the composed stage holds {len(physics)} active physics scenes, not one: {physics[:3]}")
    published_stage = Usd.Stage.Open(source_abs)
    reach, counts = reach_problems(published_stage, None, data, pins,
                                   str(published_stage.GetDefaultPrim().GetPath()))
    problems += reach
    left = [p for p in openings if not stage.GetPrimAtPath(f"{SCENE}/{p}") or
            stage.GetPrimAtPath(f"{SCENE}/{p}").IsActive()]
    if left:
        problems.append(f"{len(left)} doors of the openings list are not inactive in the stage: {left[:3]}")
    colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    if not colliders:
        problems.append("the stage carries no collider: the point could stand on nothing")
    approx = Counter(str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get())
                     if p.HasAPI(UsdPhysics.MeshCollisionAPI) else f"({p.GetTypeName()})" for p in colliders)
    off = sum(1 for p in colliders if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False)
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    planes = sorted(round(xf.GetLocalToWorldTransform(p).ExtractTranslation()[2], 4)
                    for p in colliders if p.GetTypeName() == "Plane")
    covered = {str(p.GetPath()) for p in colliders}
    meshes, bare = 0, Counter()
    for p in prims:
        if not p.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if pts is None or not len(pts):
            continue
        meshes += 1
        parts = str(p.GetPath()).split("/")
        if not any("/".join(parts[:k]) in covered for k in range(2, len(parts) + 1)):
            child = parts[3] if len(parts) > 3 else parts[-1]            # /World/scene/<the publisher's object>/...
            bare[re.sub(r"(_?\d+)+$", "", child)] += 1
    all_prims = list(Usd.PrimRange(top, Usd.PrimAllPrimsPredicate)) if top else []
    joints = [p for p in all_prims if p.IsA(UsdPhysics.Joint)]
    lights = Counter(p.GetTypeName() for p in prims if p.HasAPI(UsdLux.LightAPI))
    digest, count = composed_digest(stage)
    return {"problems": problems, "meters_per_unit": mpu, "up_axis": up, "physics_scenes": physics,
            "layers": len(stage.GetUsedLayers()), "reached": counts, "openings_inactive": len(openings) - len(left),
            "colliders": {"prims": len(colliders), "approximations": dict(sorted(approx.items())),
                          "collision_disabled": off, "plane_heights_m": planes, "meshes": meshes,
                          "meshes_under_no_collider": sum(bare.values()),
                          "meshes_under_no_collider_by_kind": dict(sorted(bare.items()))},
            "joints": {"total": len(joints), "active": sum(1 for j in joints if j.IsActive())},
            "inactive_prims": sum(1 for p in all_prims if not p.IsActive()),
            "lights": dict(sorted(lights.items())), "composition": {"digest": digest, "prims": count},
            "usd": ".".join(map(str, Usd.GetVersion()))}


def published(source_abs: str, openings=()) -> dict:
    """What the rule reads of the publisher's stage before it writes the layer, refused where the rule does not hold:
    metersPerUnit authored as 1, up axis Z, a default prim, at most one physics scene under it, and every opening an
    active prim under the default prim that carries a collider (how many colliders each door takes out is counted)."""
    from pxr import Sdf, Usd, UsdPhysics
    src = Sdf.Layer.FindOrOpen(source_abs)
    if src is None:
        raise SystemExit(f"refused: {source_abs} does not open as a USD layer")
    root = src.pseudoRoot
    mpu = float(root.GetInfo("metersPerUnit")) if root.HasInfo("metersPerUnit") else None
    up = str(root.GetInfo("upAxis")) if root.HasInfo("upAxis") else None
    if mpu != 1.0 or up != "Z":
        raise SystemExit(f"refused: the publisher's stage authors metersPerUnit {mpu} and up axis {up}; the rule takes "
                         "a stage authored in metres (1) with up axis Z")
    if not src.defaultPrim:
        raise SystemExit("refused: the publisher's stage names no default prim to reference")
    stage = Usd.Stage.Open(source_abs)
    top = stage.GetDefaultPrim()
    scenes = [str(p.GetPath()) for p in Usd.PrimRange(top) if p.IsA(UsdPhysics.Scene)]
    if len(scenes) > 1:
        raise SystemExit(f"refused: the publisher's stage holds {len(scenes)} physics scenes: {scenes[:3]}")
    pred, taken, bad = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate), 0, []
    for path in openings:
        p = stage.GetPrimAtPath(f"{top.GetPath()}/{path}")
        n = sum(1 for q in Usd.PrimRange(p, pred) if q.HasAPI(UsdPhysics.CollisionAPI)) if p and p.IsActive() else 0
        if not n:
            bad.append(path)
        taken += n
    if bad:
        raise SystemExit(f"refused: {len(bad)} prims of the openings list are not active prims of the publisher's "
                         f"stage that carry a collider: {bad[:3]}")
    return {"meters_per_unit": mpu, "up_axis": up, "default_prim": str(src.defaultPrim), "physics_scenes": scenes,
            "openings": {"prims": len(openings), "colliders_taken_out": taken}}


def openings_list(a, inputs: dict) -> list:
    """The openings ``--openings`` names (none: []), refused unless its sha256 is the inputs' ``openings_sha256``."""
    if not a.openings:
        if inputs.get("openings_sha256") != "none":
            raise SystemExit("refused: the inputs name an openings list and none is given (--openings)")
        return []
    if sha256_file(a.openings) != inputs.get("openings_sha256"):
        raise SystemExit(f"refused: {a.openings} is not the openings list the inputs name")
    return openings_of(json.loads(Path(a.openings).read_text()))


def cmd_make(a) -> int:
    t0 = time.time()
    inputs = json.loads(Path(a.inputs).read_text())
    pins = json.loads(Path(a.pins).read_text())
    out = Path(os.path.abspath(a.out))
    source_abs = os.path.normpath(os.path.join(out.parent, a.source))
    if not os.path.isfile(source_abs):
        raise SystemExit(f"refused: the publisher's stage {a.source} is not there (from {out.parent})")
    openings = openings_list(a, inputs)
    src = published(source_abs, openings)
    ours = not src["physics_scenes"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent.parent / f".{out.name}.part"   # beside the layer's folder: the folder holds the layer alone
    tmp.write_text(layer_text(a.source, inputs, ours, openings))
    os.replace(tmp, out)
    facts = check(out, Path(a.data), pins, source_abs, openings)
    if facts["problems"]:
        raise SystemExit(f"refused: the stage fails its check: {facts['problems']}")
    record = {"schema": SCHEMA, "rule": RULE, "inputs": inputs,
              "source": {"stage": a.source, **src, "physics_scene_added": PHYSICS if ours else None},
              "frame": {"scene_prim": SCENE, "scale": 1.0, "note": "the publisher's world frame, in metres"},
              "stage": {"file": out.name, "sha256": sha256_file(out), "bytes": out.stat().st_size},
              "check": facts, "made_s": round(time.time() - t0, 1),
              "made_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(a.record).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage_sha256": record["stage"]["sha256"], "digest": facts["composition"]["digest"],
                      "prims": facts["composition"]["prims"], "colliders": facts["colliders"]["prims"]}), flush=True)
    return 0


def cmd_verify(a) -> int:
    rec = json.loads(Path(a.record).read_text())
    pins = json.loads(Path(a.pins).read_text())
    problems = []
    if rec.get("schema") != SCHEMA or rec.get("rule") != RULE:
        problems.append(f"record {rec.get('schema')!r} of rule {rec.get('rule')!r}, expected {SCHEMA!r}, {RULE!r}")
    stage = Path(a.stage)
    openings = openings_list(a, rec["inputs"])
    want = layer_text(rec["source"]["stage"], rec["inputs"], bool(rec["source"].get("physics_scene_added")), openings)
    if stage.read_text() != want:
        problems.append("the layer is not the rule's for its recorded inputs")
    if sha256_file(stage) != rec["stage"]["sha256"]:
        problems.append(f"stage sha256 {sha256_file(stage)[:12]} is not the record's {rec['stage']['sha256'][:12]}")
    source_abs = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(a.stage)), rec["source"]["stage"]))
    facts = check(stage, Path(a.data), pins, source_abs, openings)
    problems += facts["problems"]
    if facts["composition"] != rec["check"]["composition"]:
        problems.append(f"composes to {facts['composition']['prims']} prims {facts['composition']['digest'][:12]}, "
                        f"the record says {rec['check']['composition']['prims']} prims "
                        f"{rec['check']['composition']['digest'][:12]}")
    print(json.dumps({"ok": not problems, "problems": problems, "digest": facts["composition"]["digest"],
                      "prims": facts["composition"]["prims"], "layers": facts["layers"], "usd": facts["usd"]}),
          flush=True)
    return 0 if not problems else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("make", help="write the scene's layer and check it (plain pxr)")
    sp.add_argument("--source", required=True, help="the publisher's stage, relative to the layer's folder")
    sp.add_argument("--out", required=True, help="the layer to write (stage.usd)")
    sp.add_argument("--record", required=True, help="the record to write (JSON)")
    sp.add_argument("--inputs", required=True, help=f"the layer's inputs (JSON: {', '.join(LAYER_INPUTS)})")
    sp.add_argument("--data", required=True, help="the data root the stage reaches (the store's _data link)")
    sp.add_argument("--pins", required=True, help="the scene's pins")
    sp.add_argument("--openings", help="the scene's openings list (the doors the layer deactivates)")
    sp = sub.add_parser("verify", help="check a made stage against its record (plain pxr)")
    sp.add_argument("--stage", required=True)
    sp.add_argument("--record", required=True)
    sp.add_argument("--data", required=True)
    sp.add_argument("--pins", required=True)
    sp.add_argument("--openings")
    a = ap.parse_args(argv)
    return {"make": cmd_make, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
