#!/usr/bin/env python3
"""The stage of one GRScenes scene for the harness: the publisher's navigation stage as published, in metres.

GRScenes-100 publishes each scene's navigation stage already finished for navigation by its own platform's rules
(InternUtopia's ``process_scene_for_navigation``: a static triangle-mesh collider over each model's meshes, the
joints deactivated, the doors other than the main entrance deactivated, one physics scene; ``grscenes.PUBLISHER``).
Its one difference from a stage the harness opens is the unit: it is in centimetres (its metersPerUnit, unauthored,
is USD's 0.01) and the harness's simulator works in metres. So the rule of ours (``RULE``) is one layer and nothing
else, the same for every GRScenes scene:

- the publisher's navigation stage (its default prim) referenced unchanged at ``SCENE``, scaled by its own
  metersPerUnit, in a layer of metersPerUnit 1 and up axis Z (a stage with another up axis is refused), so the
  stage's world frame is the publisher's, in metres;
- its one physics scene kept (the composed stage must hold exactly one; nothing of ours adds another);
- nothing else: no collider, light or prim of ours.

The layer is written from ``LAYER``, not by a USD writer, so its bytes depend only on its inputs (the scene, the
release's revision, the pins' sha256, the publisher's stage's sha256 and this rule), never on the USD version or
the machine: the publisher's stage is reached through the store's ``_data`` link, relative to the layer. It is a
text layer named ``.usd``, which USD reads in either encoding.

    python -I -B grscenes_stage.py make --source REL --out stage.usd --record stage.json --inputs INPUTS.json \
        --data DATA --pins PINS.json        # writes the layer, then checks it as ``verify`` does
    python -I -B grscenes_stage.py verify --stage stage.usd --record stage.json --data DATA --pins PINS.json

Both run in any Python with pxr (usd-core), on the CPU. The check: the layer is the rule's for its inputs, it names
no absolute asset, the composed stage is in metres with up axis Z and holds exactly one physics scene, every mesh of
the scene's models lies at or under a collider prim (the publisher's finish; the stage's sky sphere is no model),
the stage reaches the publisher's files as published (``reach_problems``: every layer it composes is the layer or a
pinned file and every pinned layer is composed; every asset an attribute names resolves to a pinned file, but for the
paths the golden names unpublished, which the publisher's stage names and its release does not hold, exactly as many
values of each as the golden says; and the layers and assets, as the stage names them through the release's own
links, are the committed golden's, ``--reached``), and its composed scene (``composed_digest``) is the record's. The
record also lists what the stage reaches (``reached``) and counts what the check saw: colliders and their
approximation, joints, inactive prims, lights, asset values.

    ... make|verify ... --reached REACHED.json    # the golden of what the stage reaches (grscenes_reached/<scene>.json)
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

RULE = "mapnav.grscenes_stage/1"
SCHEMA = "mapnav.grscenes_stage_record/1"
WORLD, SCENE = "/World", "/World/scene"
LAYER_KEY = "mapnav_grscenes"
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
        double3 xformOp:scale = ({scale}, {scale}, {scale})
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }}
}}
"""
PLAIN = re.compile(r"^[A-Za-z0-9_.:/ -]*$")      # what a value of the layer may hold (no quote, no escape)
LAYER_INPUTS = ("scene", "repo", "revision", "pins_sha256", "source_sha256")
LAYER_EXTS = (".usd", ".usda", ".usdc", ".usdz")      # a pinned file that is a layer


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layer_text(source: str, scale: float, inputs: dict) -> str:
    """The layer of the rule for these inputs: the same inputs give the same bytes."""
    values = {"rule": RULE, **{k: str(inputs[k]) for k in LAYER_INPUTS}}
    bad = [k for k, v in values.items() if not PLAIN.match(v)] + ([] if PLAIN.match(source) else ["source"])
    if bad:
        raise SystemExit(f"refused: the layer's values must be plain text: {bad}")
    fields = "\n".join(f'            string {k} = "{values[k]}"' for k in sorted(values))
    return LAYER.format(key=LAYER_KEY, fields=fields, source=source, scale=repr(float(scale)))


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


def api_schemas(prim) -> list:
    """The API schema names applied in the prim's opinions, registered with this USD or not (PhysX's are Isaac
    Sim's own and unknown to usd-core)."""
    names = []
    for spec in prim.GetPrimStack():
        op = spec.GetInfo("apiSchemas") if spec.HasInfo("apiSchemas") else None
        if op is not None:
            names += [str(n) for n in op.GetAddedOrExplicitItems()]
    return sorted(set(names))


def reach_problems(stage, stage_file: Path, data: Path, pins: dict, golden=None) -> tuple:
    """How the composed stage reaches the publisher's files, against the pins and the golden of what it reaches
    (``golden``: {"layers", "assets"}, paths relative to ``data`` as the stage names them, and "unpublished", the asset
    paths as written that the publisher's stage names and its release does not hold, with how many values name each;
    None: no golden). Each file is taken as the stage names it (the path it opened, links not followed) and as it is
    (links followed), both relative to ``data``. An asset value that resolves to no file is a problem unless the
    golden names it unpublished, and the values the golden names unpublished must be exactly the stage's. Returns
    (problems, {"layers", "assets"} as named and "unpublished" as written, the asset counts)."""
    from collections import Counter
    from pxr import Sdf, Usd
    pinned, problems = set(pins["files"]), []
    own, real_data, named_root = os.path.realpath(stage_file), os.path.realpath(data), os.path.abspath(data)

    def as_named(path):
        return os.path.relpath(os.path.normpath(os.path.abspath(path)), named_root)

    def as_is(path):
        return os.path.relpath(os.path.realpath(path), real_data)
    layers, composed = set(), set()
    for lyr in stage.GetUsedLayers():
        if not lyr.realPath or os.path.realpath(lyr.realPath) == own:
            continue
        layers.add(as_named(lyr.realPath))
        composed.add(as_is(lyr.realPath))
    outside = sorted(composed - pinned)
    if outside:
        problems.append(f"{len(outside)} composed layers are not pinned files: {outside[:3]}")
    absent = sorted(rel for rel in pinned if rel.endswith(LAYER_EXTS) and rel not in composed)
    if absent:
        problems.append(f"{len(absent)} pinned layers are not composed: {absent[:3]}")
    values, assets, files, unresolved, unpinned = 0, set(), set(), [], []
    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    top = stage.GetPrimAtPath(SCENE)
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
                    unresolved.append((f"{p.GetPath()}.{at.GetName()}", ap.path))
                    continue
                assets.add(as_named(ap.resolvedPath))
                rel = as_is(ap.resolvedPath)
                files.add(rel)
                if rel not in pinned:
                    unpinned.append(f"{p.GetPath()}.{at.GetName()} {rel}")
    allowed = Counter((golden or {}).get("unpublished") or {})
    beyond = [f"{where} {path}" for where, path in unresolved if path not in allowed]
    if beyond:
        problems.append(f"{len(beyond)} asset values resolve to no file: {beyond[:3]}")
    unpublished = Counter(path for _, path in unresolved)
    named = Counter({path: n for path, n in unpublished.items() if path in allowed})
    if named != allowed:
        problems.append(f"the asset values the golden names unpublished are not the stage's: the golden "
                        f"{dict(sorted(allowed.items()))}, the stage {dict(sorted(named.items()))}")
    if unpinned:
        problems.append(f"{len(unpinned)} asset values resolve to a file that is not pinned: {unpinned[:3]}")
    for kind, got in (("layers", layers), ("assets", assets)):
        want = set(golden[kind]) if golden is not None else got
        if got != want:
            more, fewer = sorted(got - want), sorted(want - got)
            problems.append(f"the {kind} the stage reaches are not the golden's: {len(more)} not in it {more[:2]}, "
                            f"{len(fewer)} of it not reached {fewer[:2]}")
    reached = {"layers": sorted(layers), "assets": sorted(assets), "unpublished": dict(sorted(unpublished.items()))}
    return problems, reached, {"values": values, "files": len(files)}


def check(stage_file: Path, data: Path, pins: dict, golden=None) -> dict:
    """The composed stage's facts and problems (see the module's docstring); ``golden``: what the stage reaches
    (``reach_problems``)."""
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUtils
    problems = []
    layer = Sdf.Layer.FindOrOpen(str(stage_file))
    found = []
    UsdUtils.ModifyAssetPaths(layer, lambda p: (found.append(p) if p.startswith("/") else None) or p)
    if found:
        problems.append(f"absolute asset paths in the layer: {sorted(set(found))[:3]}")
    stage = Usd.Stage.Open(str(stage_file))
    mpu, up = UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)
    if mpu != 1.0 or up != "Z":
        problems.append(f"the stage is in {mpu} m per unit with up axis {up}, not metres and Z")
    scene_root = stage.GetPrimAtPath(SCENE)
    prims = list(Usd.PrimRange(scene_root)) if scene_root else []
    physics = [str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Scene)]
    if len(physics) != 1:
        problems.append(f"the composed stage holds {len(physics)} active physics scenes, not one: {physics[:3]}")
    reach, reached, asset_values = reach_problems(stage, stage_file, data, pins, golden)
    problems += reach
    colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    merged = [p for p in colliders if "PhysxMeshMergeCollisionAPI" in api_schemas(p)]
    approx = {}
    for p in colliders:
        a = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) \
            else None
        approx[str(a)] = approx.get(str(a), 0) + 1
    all_prims = list(Usd.PrimRange(scene_root, Usd.PrimAllPrimsPredicate)) if scene_root else []
    joints = [p for p in all_prims if p.IsA(UsdPhysics.Joint)]
    lights = {}
    for p in prims:
        if p.HasAPI(UsdLux.LightAPI):
            lights[p.GetTypeName()] = lights.get(p.GetTypeName(), 0) + 1
    # the geometry: every mesh with points (a Mesh prim may also be a model's empty container); which of it lies at or
    # under no collider prim (the publisher's colliders sit on each model's Instance prim)
    covered = {str(p.GetPath()) for p in colliders}
    geometry, bare = 0, []
    for p in prims:
        if not p.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if pts is None or not len(pts):
            continue
        geometry += 1
        parts = str(p.GetPath()).split("/")
        if not any("/".join(parts[:k]) in covered for k in range(2, len(parts) + 1)):
            bare.append(str(p.GetPath()))
    models = [b for b in bare if b.startswith(f"{SCENE}/Meshes/")]
    if models:
        problems.append(f"{len(models)} meshes of the scene's models have no collider (the publisher's finish "
                        f"gives every model one): {models[:3]}")
    digest, count = composed_digest(stage)
    return {"problems": problems, "meters_per_unit": mpu, "up_axis": up, "physics_scenes": physics,
            "layers": len(stage.GetUsedLayers()), "reached": reached, "assets": asset_values,
            "colliders": {"prims": len(colliders), "mesh_merge": len(merged), "approximations": approx,
                          "meshes": geometry, "meshes_under_no_collider": bare[:20],
                          "meshes_under_no_collider_count": len(bare)},
            "joints": {"total": len(joints), "active": sum(1 for j in joints if j.IsActive())},
            "inactive_prims": sum(1 for p in all_prims if not p.IsActive()),
            "lights": lights, "composition": {"digest": digest, "prims": count},
            "usd": ".".join(map(str, Usd.GetVersion()))}


def cmd_make(a) -> int:
    t0 = time.time()
    from pxr import Sdf, UsdGeom
    inputs = json.loads(Path(a.inputs).read_text())
    pins = json.loads(Path(a.pins).read_text())
    out = Path(os.path.abspath(a.out))
    source_abs = os.path.normpath(os.path.join(out.parent, a.source))
    if not os.path.isfile(source_abs):
        raise SystemExit(f"refused: the publisher's stage {a.source} is not there (from {out.parent})")
    src = Sdf.Layer.FindOrOpen(source_abs)
    if src is None:
        raise SystemExit(f"refused: {a.source} does not open as a USD layer")
    root = src.pseudoRoot
    authored = root.HasInfo("metersPerUnit")
    mpu = float(root.GetInfo("metersPerUnit")) if authored else float(UsdGeom.LinearUnits.centimeters)
    up = str(root.GetInfo("upAxis")) if root.HasInfo("upAxis") else str(UsdGeom.GetFallbackUpAxis())
    if up != "Z":
        raise SystemExit(f"refused: the publisher's stage has up axis {up}; the rule takes a Z-up stage")
    if not src.defaultPrim:
        raise SystemExit("refused: the publisher's stage names no default prim to reference")
    from pxr import Usd
    published = Usd.Stage.Open(source_abs, Usd.Stage.LoadNone)
    top = published.GetDefaultPrim()
    ops = [at.GetName() for at in top.GetAttributes() if at.GetName().startswith("xformOp") and at.HasAuthoredValue()]
    if ops:                               # the rule's scale on the referencing prim would replace them
        raise SystemExit(f"refused: the publisher's default prim {top.GetPath()} has a transform of its own {ops}; the "
                         "rule scales the prim that references it, which would replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent.parent / f".{out.name}.part"   # beside the layer's folder: the folder holds the layer alone
    tmp.write_text(layer_text(a.source, mpu, inputs))
    os.replace(tmp, out)
    facts = check(out, Path(a.data), pins, golden(a.reached))
    if facts["problems"]:
        raise SystemExit(f"refused: the stage fails its check: {facts['problems']}")
    record = {"schema": SCHEMA, "rule": RULE, "inputs": inputs,
              "source": {"stage": a.source, "meters_per_unit": mpu, "meters_per_unit_authored": authored,
                         "up_axis": up, "default_prim": str(src.defaultPrim)},
              "frame": {"scene_prim": SCENE, "scale": mpu, "note": "the publisher's world frame, in metres"},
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
    want = layer_text(rec["source"]["stage"], rec["source"]["meters_per_unit"], rec["inputs"])
    if stage.read_text() != want:
        problems.append("the layer is not the rule's for its recorded inputs")
    if sha256_file(stage) != rec["stage"]["sha256"]:
        problems.append(f"stage sha256 {sha256_file(stage)[:12]} is not the record's {rec['stage']['sha256'][:12]}")
    facts = check(stage, Path(a.data), pins, golden(a.reached))
    problems += facts["problems"]
    if facts["composition"] != rec["check"]["composition"]:
        problems.append(f"composes to {facts['composition']['prims']} prims {facts['composition']['digest'][:12]}, "
                        f"the record says {rec['check']['composition']['prims']} prims "
                        f"{rec['check']['composition']['digest'][:12]}")
    print(json.dumps({"ok": not problems, "problems": problems, "digest": facts["composition"]["digest"],
                      "prims": facts["composition"]["prims"], "layers": facts["layers"], "usd": facts["usd"]}),
          flush=True)
    return 0 if not problems else 1


def golden(path):
    """The golden of what the stage reaches (``grscenes_reached/<scene>.json``) as paths relative to the release root:
    {"layers", "assets"}, and "unpublished" as written ({} when it names none); None when no path is given."""
    if not path:
        return None
    doc = json.loads(Path(path).read_text())
    return {**{kind: [f"{doc['relative_to']}/{rel}" for rel in doc[kind]] for kind in ("layers", "assets")},
            "unpublished": dict(doc.get("unpublished") or {})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("make", help="write the scene's layer and check it (plain pxr)")
    sp.add_argument("--source", required=True, help="the publisher's stage, relative to the layer's folder")
    sp.add_argument("--out", required=True, help="the layer to write (stage.usd)")
    sp.add_argument("--record", required=True, help="the record to write (JSON)")
    sp.add_argument("--inputs", required=True, help=f"the layer's inputs (JSON: {', '.join(LAYER_INPUTS)})")
    sp.add_argument("--data", required=True, help="the release root the stage reaches (the store's _data link)")
    sp.add_argument("--pins", required=True, help="the scene's pins")
    sp.add_argument("--reached", help="the golden of what the stage reaches (grscenes_reached/<scene>.json)")
    sp = sub.add_parser("verify", help="check a made stage against its record (plain pxr)")
    sp.add_argument("--stage", required=True)
    sp.add_argument("--record", required=True)
    sp.add_argument("--data", required=True)
    sp.add_argument("--pins", required=True)
    sp.add_argument("--reached", help="the golden of what the stage reaches (grscenes_reached/<scene>.json)")
    a = ap.parse_args(argv)
    return {"make": cmd_make, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
