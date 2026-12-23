#!/usr/bin/env python3
"""The stage of one MapLadder area of a NavVerse VC+ city for the harness: the city as NavVerse publishes it, under
the ground MapLadder drew for the area, given colliders by NavVerse's own rule.

An area of MapLadder's config ``outdoor_navverse_vcplus`` was captured from NavVerse's city stage
(``vc_plus/<CITY>/<CITY>_outdoor.usd``) under MapLadder's ground overlay of the area (``vcplus_osm_ground.py``): a drape
of 1 m cells over the area's frame and 30 m around it, one mesh per ground class taken from the city's OpenStreetMap
vectors and textured with the city's own ground material, each mesh labelled with its class, and a label layer that
labels the city's buildings, water and props with their classes and hides the city's own ground regions. The world
frame is the city's, in metres, so the maps' frame is the stage's with no transform. NavVerse publishes its cities with
colliders on the storefronts alone and gives the rest theirs at every load (its loader's rule for a VC+ city,
``vcplus.PUBLISHER``). So the rule of ours (``RULE``) is one layer and nothing else, the same for every such area:

- the drape and the city stage as sublayers, the drape over the city as in the overlay, each reached unchanged
  through the store's links relative to the layer (``_overlays`` and ``_data``);
- what the overlay hides hidden (``HIDDEN``: MapLadder's rule of the overlay, its label layer's only effect on what a
  camera sees) and the label layer's class labels on the prims it labels (``semantics:labels:class``, its only other
  opinions, ``label_layer``), so a class camera (the comparison raster's band capture) sees the classes MapLadder's
  capture saw; the overlay's own files name this machine's paths (the label layer names the city by one), so the layer
  carries their opinions and composes neither;
- NavVerse's colliders: a static triangle-mesh collider on every mesh with faces under its physical subtrees of a VC+
  city (``PHYSICAL``), as its loader gives them;
- the ground the maps show is the ground walked on: a triangle-mesh collider on each of the drape's class meshes but
  ``NOT_GROUND`` (water: the maps' water is no ground), and on nothing else of the ground (NavVerse's own surface,
  built at load from the hidden terrain, is not built);
- one physics scene (gravity only), as the city has none;
- nothing else: no light, no transform, no other prim of ours.

The layer is written from ``LAYER``, not by a USD writer, so its bytes depend only on its inputs and on the rule's
targets, the prim paths it gives a collider and the class labels it gives prims, which the pins name (``targets``) and
the composed stage (the label layer, for the labels) must give again, never on the USD version or the machine. The
check: the layer is the rule's for its inputs and the pinned targets, the composed stage gives exactly those targets
and the label layer exactly those labels, every labelled prim is a prim of the drape over the city, the layer names no
absolute asset, the stage is in metres with up axis Z and holds exactly one physics scene, the hidden prims are
invisible, the colliders are exactly the rule's (every mesh with faces under the physical subtrees, the drape's ground
classes, and no other), each pinned label is the composed prim's, the stage reaches the pinned files as the pins name
them (every composed layer a pinned file and every pinned layer composed; every asset an attribute names resolves to a
pinned file, but the ones the publisher's release lists as missing, which resolve to none), and its composed scene
(``composed_digest``) is the record's.

    python -I -B vcplus_stage.py make --city REL --drape REL --labels REL --out stage.usd --record stage.json \
        --inputs IN.json --release DIR --pins PINS.json   # writes the layer, then checks it as ``verify`` does
    python -I -B vcplus_stage.py verify --stage stage.usd --record stage.json --release DIR --pins PINS.json
    python -I -B vcplus_stage.py pin --city REL --drape REL --labels REL --release DIR --out FILES.json
                                                  # the pins' files, the label layer, the targets
    python -I -B vcplus_stage.py compare --stage stage.usd --capture CAPTURE.usda   # against MapLadder's capture stage

``--release`` is the store's folder that holds the two links. All run in any Python with pxr (usd-core), on the CPU.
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

RULE = "mapnav.vcplus_stage/2"
SCHEMA = "mapnav.vcplus_stage_record/1"
WORLD = "/World"
LAYER_KEY = "mapnav_vcplus"
PHYSICS_SCENE = "/World/physicsScene"
# NavVerse's physical subtrees of a VC+ outdoor city (configs/vcp.yaml physical_subtrees_by_scene_type.vcp, and the
# loader's DEFAULT_PHYSICAL_COLLISION_SUBTREES, at navverse.COMMIT): every mesh under them gets a collider at load.
PHYSICAL = ("/World/city", "/World/RoadObjects", "/World/store", "/World/Objaverse")
# What MapLadder's overlay hides (its rules' "hide": the city's catch-all ground regions, which the drape replaces,
# and the stage's two cameras).
HIDDEN = ("/OmniverseKit_Persp", "/World/DefaultCamera", "/World/TerrainRegions/crosswalk",
          "/World/TerrainRegions/curb", "/World/TerrainRegions/green", "/World/TerrainRegions/road",
          "/World/TerrainRegions/sidewalk")
GROUND = "/World/osm_ground"          # the drape: one mesh per ground class (vcplus_osm_ground.py's root)
NOT_GROUND = ("water",)               # drape classes that are no ground: the maps' water (G.1 role water)
COLLIDER_APIS = ("PhysicsCollisionAPI", "PhysicsMeshCollisionAPI")
LABELS_API = "SemanticsLabelsAPI:class"           # a class label, as MapLadder's label layer authors it
LABEL_ATTR = "semantics:labels:class"
WORD = re.compile(r"^[A-Za-z0-9_]+$")              # a label's word, as the layer writes it
LAYER = """#usda 1.0
(
    customLayerData = {{
        dictionary {key} = {{
{fields}
        }}
    }}
    defaultPrim = "World"
    metersPerUnit = 1
    subLayers = [
        @{drape}@,
        @{city}@
    ]
    upAxis = "Z"
)
{overs}"""
PLAIN = re.compile(r"^[A-Za-z0-9_.:/ -]*$")      # what a value of the layer may hold (no quote, no escape)
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")    # a prim name, as the layer writes it
LAYER_INPUTS = ("scene", "release", "pins_sha256", "city_sha256", "drape_sha256", "labels_sha256")
LAYER_EXTS = (".usd", ".usda", ".usdc", ".usdz")
DIGEST_ATTRS = ("physics:collisionEnabled", "physics:approximation", "visibility", "purpose")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----- the layer ---------------------------------------------------------------------------------------------------
def _tree(paths_by_kind: dict, labels: Optional[dict] = None) -> dict:
    """{name: {"kinds": set, "children": {...}}} over every path of every kind; a labelled prim's words under
    ``label``."""
    root = {"kinds": set(), "children": {}}

    def node_of(path):
        node = root
        for name in str(path).strip("/").split("/"):
            if not NAME.match(name):
                raise SystemExit(f"refused: {path} holds a prim name the layer cannot write plainly: {name!r}")
            node = node["children"].setdefault(name, {"kinds": set(), "children": {}})
        return node
    for kind, paths in paths_by_kind.items():
        for path in paths:
            node_of(path)["kinds"].add(kind)
    for path, words in (labels or {}).items():
        if not words or not all(isinstance(w, str) and WORD.match(w) for w in words):
            raise SystemExit(f"refused: the label of {path} is not words the layer can write plainly: {words!r}")
        node = node_of(path)
        node["kinds"].add("label")
        node["label"] = list(words)
    return root


def _prim_text(name: str, node: dict, depth: int) -> str:
    pad = "    " * depth
    kinds = node["kinds"]
    if "physics_scene" in kinds:
        return (f'{pad}def PhysicsScene "{name}"\n{pad}{{\n'
                f'{pad}    vector3f physics:gravityDirection = (0, 0, -1)\n'
                f'{pad}    float physics:gravityMagnitude = 9.81\n{pad}}}\n')
    apis = (list(COLLIDER_APIS) if "collider" in kinds else []) + ([LABELS_API] if "label" in kinds else [])
    meta = ""
    if apis:
        meta = f' (\n{pad}    prepend apiSchemas = [{", ".join(f"{chr(34)}{a}{chr(34)}" for a in apis)}]\n{pad})'
    body = []
    if "collider" in kinds:
        body.append(f'{pad}    uniform token physics:approximation = "none"\n')
    if "label" in kinds:
        body.append(f'{pad}    token[] {LABEL_ATTR} = [{", ".join(f"{chr(34)}{w}{chr(34)}" for w in node["label"])}]\n')
    if "hidden" in kinds:
        body.append(f'{pad}    token visibility = "invisible"\n')
    children = [_prim_text(c, node["children"][c], depth + 1) for c in sorted(node["children"])]
    inner = "".join(body) + ("\n" if body and children else "") + "\n".join(children)
    return f'{pad}over "{name}"{meta}\n{pad}{{\n{inner}{pad}}}\n'


def layer_text(city: str, drape: str, inputs: dict, colliders, ground, labels: dict) -> str:
    """The layer of the rule for these inputs and targets (``labels``: {prim path: its class label's words}): the same
    inputs give the same bytes."""
    values = {"rule": RULE, **{k: str(inputs[k]) for k in LAYER_INPUTS}}
    bad = [k for k, v in values.items() if not PLAIN.match(v)] + [k for k, v in (("city", city), ("drape", drape))
                                                                   if not PLAIN.match(v)]
    if bad:
        raise SystemExit(f"refused: the layer's values must be plain text: {bad}")
    fields = "\n".join(f'            string {k} = "{values[k]}"' for k in sorted(values))
    tree = _tree({"collider": list(colliders) + list(ground), "hidden": HIDDEN, "physics_scene": [PHYSICS_SCENE]},
                 labels)
    overs = "".join("\n" + _prim_text(name, tree["children"][name], 0) for name in sorted(tree["children"]))
    return LAYER.format(key=LAYER_KEY, fields=fields, drape=drape, city=city, overs=overs)


# ----- the composed stage --------------------------------------------------------------------------------------------
def base_stage(layer_dir: Path, city: str, drape: str):
    """The drape over the city, composed as the layer composes them (no opinion of ours)."""
    from pxr import Sdf, Usd
    root = Sdf.Layer.CreateAnonymous("vcplus_base.usda")
    root.subLayerPaths = [os.path.normpath(os.path.join(str(layer_dir), p)) for p in (drape, city)]
    return Usd.Stage.Open(root)


def targets(stage) -> dict:
    """What the rule gives a collider in a composed stage: every mesh with faces under the physical subtrees, each
    of the drape's class meshes but the ones that are no ground; and what the stage holds of the rule's other
    targets."""
    from pxr import Usd, UsdGeom, UsdPhysics
    colliders, empty = [], []
    for top in PHYSICAL:
        prim = stage.GetPrimAtPath(top)
        if not prim:
            continue
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
            if not p.IsA(UsdGeom.Mesh):
                continue
            if p.IsInstanceProxy():
                raise SystemExit(f"refused: {p.GetPath()} is an instance proxy, which the layer cannot give a collider")
            counts = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
            (colliders if counts is not None and len(counts) else empty).append(str(p.GetPath()))
    ground_root = stage.GetPrimAtPath(GROUND)
    classes = sorted(c.GetName() for c in ground_root.GetChildren() if c.IsA(UsdGeom.Mesh)) if ground_root else []
    ground = [f"{GROUND}/{c}" for c in classes if c not in NOT_GROUND]
    physics = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    return {"colliders": sorted(colliders), "ground": ground, "drape_classes": classes, "empty_meshes": sorted(empty),
            "hidden_present": [h for h in HIDDEN if stage.GetPrimAtPath(h)], "physics_scenes": physics}


def composed_digest(stage):
    """sha256 over every prim as composed (inactive prims and instance proxies included): path, type, active,
    whether it is a collider, the collision and visibility attributes and the local transform. (digest, prims)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    h, n = hashlib.sha256(), 0
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if p.IsPseudoRoot():
            continue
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


def label_layer(path) -> dict:
    """MapLadder's label layer of an area (``<CITY>_outdoor_osm_labels_labels.usda`` of its overlay), read as plain
    opinions: {prim path: [words]} of every class label it authors (``semantics:labels:class``). Refused when it
    authors anything else than those labels with their API, the hides of ``HIDDEN`` and its one sublayer (the city, by
    the path of the machine it was made on): its every other effect would be lost, as the layer is not composed."""
    from pxr import Sdf
    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise SystemExit(f"refused: {path} is not a USD layer")
    labels, hidden, odd = {}, [], []

    def walk(spec):
        for child in spec.nameChildren:
            where = str(child.path)
            if child.specifier != Sdf.SpecifierOver or child.typeName:
                odd.append(f"{where} is a {child.specifier} {child.typeName!r}, not an over")
            if child.HasInfo("apiSchemas"):
                op = child.GetInfo("apiSchemas")
                if set(op.GetAddedOrExplicitItems()) - {LABELS_API} or op.deletedItems:
                    odd.append(f"{where} applies {list(op.GetAddedOrExplicitItems())}")
            for at in child.attributes:
                if at.name == LABEL_ATTR:
                    labels[where] = [str(w) for w in at.default]
                elif at.name == "visibility" and at.default == "invisible":
                    hidden.append(where)
                else:
                    odd.append(f"{where}.{at.name}")
            if child.relationships or child.variantSets or child.referenceList.GetAddedOrExplicitItems() \
                    or child.payloadList.GetAddedOrExplicitItems() or child.inheritPathList.GetAddedOrExplicitItems():
                odd.append(f"{where} composes or relates more than labels")
            walk(child)
    walk(layer.pseudoRoot)
    if len(layer.subLayerPaths) != 1:
        odd.append(f"{len(layer.subLayerPaths)} sublayers, not the city alone")
    if sorted(hidden) != sorted(HIDDEN):
        odd.append(f"it hides {sorted(hidden)}, not {sorted(HIDDEN)}")
    if odd:
        raise SystemExit(f"refused: the label layer {Path(path).name} authors more than class labels: {odd[:5]}")
    if not labels:
        raise SystemExit(f"refused: the label layer {Path(path).name} labels nothing")
    return dict(sorted(labels.items()))


def labels_problems(stage, labels: dict) -> list:
    """Where a labelled prim (``labels``) is no prim of the drape over the city (``stage``): a label of ours would
    then make a prim of its own."""
    absent = [path for path in labels if not stage.GetPrimAtPath(path) or not stage.GetPrimAtPath(path).IsDefined()]
    return [f"{len(absent)} labelled prims are no prims of the drape over the city: {absent[:3]}"] if absent else []


def label_of(stage, path: str) -> Optional[list]:
    """The composed class label of a prim (its words), None when it has none or is no prim."""
    prim = stage.GetPrimAtPath(path)
    at = prim.GetAttribute(LABEL_ATTR) if prim else None
    return [str(w) for w in at.Get()] if at and at.HasAuthoredValue() else None


def composed_labels(stage) -> dict:
    """{label: prims} of every composed prim's class label (instance proxies included)."""
    from pxr import Usd
    out = {}
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        at = p.GetAttribute(LABEL_ATTR)
        if at and at.HasAuthoredValue():
            key = ",".join(str(w) for w in at.Get())
            out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _named(path: str, release: Path) -> str:
    """A file the stage reached, as it names it: relative to the store's release folder, links not followed."""
    return os.path.relpath(os.path.normpath(os.path.abspath(path)), os.path.abspath(str(release)))


def reached(stage, own: str, release: Path) -> dict:
    """The layers the stage composes (but its own) and the assets its attributes name, each as named, and the asset
    values that resolve to no file."""
    from pxr import Sdf, Usd
    layers, assets, unresolved, values = set(), set(), {}, 0
    own_real = os.path.realpath(own) if own else None
    for lyr in stage.GetUsedLayers():
        if not lyr.realPath or (own_real and os.path.realpath(lyr.realPath) == own_real):
            continue
        layers.add(_named(lyr.realPath, release))
    kinds = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        for at in p.GetAttributes():
            if at.GetTypeName() not in kinds:
                continue
            v = at.Get()
            for ap in (list(v) if at.GetTypeName() == Sdf.ValueTypeNames.AssetArray else [v]) if v is not None else []:
                if not ap.path:
                    continue
                values += 1
                if not ap.resolvedPath:
                    unresolved[ap.path] = unresolved.get(ap.path, 0) + 1
                    continue
                assets.add(_named(ap.resolvedPath, release))
    return {"layers": sorted(layers), "assets": sorted(assets), "unresolved": unresolved, "values": values}


def reach_problems(got: dict, release: Path, pins: dict) -> list:
    """Where the composed stage does not reach exactly the pinned files (as named), or a named file leaves the
    folder its link leads to, or an asset value resolves to no file that the publisher does not list as missing."""
    problems, files = [], set(pins["files"])
    for kind in ("layers", "assets"):
        outside = [rel for rel in got[kind] if rel not in files]
        if outside:
            problems.append(f"{len(outside)} {kind} the stage reaches are not pinned files: {outside[:3]}")
    absent = sorted(rel for rel in files if rel.endswith(LAYER_EXTS) and rel not in got["layers"])
    if absent:
        problems.append(f"{len(absent)} pinned layers are not composed: {absent[:3]}")
    unused = sorted(rel for rel in files if not rel.endswith(LAYER_EXTS) and rel not in got["assets"])
    if unused:
        problems.append(f"{len(unused)} pinned assets are named by no attribute: {unused[:3]}")
    for rel in got["layers"] + got["assets"]:
        link = rel.split("/", 1)[0]
        real, base = os.path.realpath(release / rel), os.path.realpath(release / link)
        if not real.startswith(base + os.sep):
            problems.append(f"{rel} leads to {real}, outside the folder its link {link} leads to")
            break
    missing = {os.path.basename(m) for m in pins.get("known_missing", [])}
    odd = sorted(p for p in got["unresolved"] if os.path.basename(p) not in missing)
    if odd:
        problems.append(f"{len(odd)} asset values resolve to no file the publisher does not list as missing: {odd[:3]}")
    return problems


def check(stage_file: Path, release: Path, pins: dict, record_targets=None) -> dict:
    """The composed stage's facts and problems (see the module's docstring)."""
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
    physics = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if physics != [PHYSICS_SCENE]:
        problems.append(f"the composed stage holds the physics scenes {physics[:3]}, not {PHYSICS_SCENE} alone")
    shown = [h for h in HIDDEN if stage.GetPrimAtPath(h)
             and UsdGeom.Imageable(stage.GetPrimAtPath(h)).ComputeVisibility() != UsdGeom.Tokens.invisible]
    if shown:
        problems.append(f"what the overlay hides is not hidden: {shown}")
    want = record_targets
    colliders = []
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(str(p.GetPath()))
    expected = sorted(want["colliders"] + want["ground"]) if want is not None else None
    if expected is not None and sorted(colliders) != expected:
        more, fewer = sorted(set(colliders) - set(expected)), sorted(set(expected) - set(colliders))
        problems.append(f"the colliders are not the rule's: {len(more)} more {more[:3]}, {len(fewer)} fewer "
                        f"{fewer[:3]}")
    labels = (pins.get("targets") or {}).get("labels") or {}
    lost = [path for path, words in labels.items() if label_of(stage, path) != list(words)]
    if lost:
        problems.append(f"{len(lost)} pinned class labels are not the composed prims': {lost[:3]}")
    approx = {}
    for path in colliders:
        p = stage.GetPrimAtPath(path)
        a = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) \
            else None
        approx[str(a)] = approx.get(str(a), 0) + 1
    got = reached(stage, str(stage_file), release)
    problems += reach_problems(got, release, pins)
    lights = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdLux.LightAPI):
            lights[p.GetTypeName()] = lights.get(p.GetTypeName(), 0) + 1
    digest, count = composed_digest(stage)
    by_top = {}
    for path in colliders:
        top = "/".join(path.split("/")[:3])
        by_top[top] = by_top.get(top, 0) + 1
    return {"problems": problems, "meters_per_unit": mpu, "up_axis": up, "physics_scenes": physics,
            "layers": len(stage.GetUsedLayers()),
            "reached": {"layers": len(got["layers"]), "assets": len(got["assets"]), "asset_values": got["values"],
                        "unresolved": got["unresolved"]},
            "colliders": {"prims": len(colliders), "by_subtree": by_top, "approximations": approx},
            "labels": composed_labels(stage),
            "hidden": [h for h in HIDDEN if stage.GetPrimAtPath(h)], "lights": lights,
            "composition": {"digest": digest, "prims": count}, "usd": ".".join(map(str, Usd.GetVersion()))}


# ----- the commands --------------------------------------------------------------------------------------------------
def _base_problems(layer_dir: Path, city: str, drape: str, tg: dict) -> list:
    """Why the drape over the city cannot take the rule: each layer's own units (a sublayer's are not the stage's,
    so each is read from the file; one that names none is refused, as USD's fallbacks are centimetres and Y up),
    a physics scene already there, a missing target."""
    from pxr import Sdf
    out = []
    for what, rel, required in (("the city", city, True), ("the drape", drape, False)):
        info = Sdf.Layer.FindOrOpen(os.path.normpath(os.path.join(str(layer_dir), rel))).pseudoRoot
        mpu = info.GetInfo("metersPerUnit") if info.HasInfo("metersPerUnit") else None
        up = info.GetInfo("upAxis") if info.HasInfo("upAxis") else None
        if (required or mpu is not None or up is not None) and (mpu != 1.0 or up != "Z"):
            out.append(f"{what} is in {mpu} m per unit with up axis {up}; the rule takes layers in metres, Z up")
    if tg["physics_scenes"]:
        out.append(f"the city already holds a physics scene {tg['physics_scenes'][:2]}; the rule adds the one")
    if not tg["ground"]:
        out.append(f"the drape holds no ground class mesh under {GROUND}")
    if not tg["colliders"]:
        out.append(f"no mesh under the physical subtrees {list(PHYSICAL)}")
    absent = [h for h in HIDDEN if h not in tg["hidden_present"]]
    if absent:
        out.append(f"the city lacks prims the overlay hides: {absent}")
    return out


def pinned_labels_problems(base, labels_file, pins: dict) -> list:
    """Where the label layer's class labels are not the ones the pins name, or label what the drape over the city does
    not hold (the layer is written from the pins' labels, so a test rebuilds it from the pins alone)."""
    got = label_layer(labels_file)
    want = (pins.get("targets") or {}).get("labels") or {}
    out = []
    if got != want:
        more = sorted(set(got) - set(want))
        fewer = sorted(set(want) - set(got))
        changed = sorted(k for k in set(got) & set(want) if got[k] != want[k])
        out.append(f"the label layer's class labels are not the pinned ones: {len(more)} more {more[:2]}, "
                   f"{len(fewer)} fewer {fewer[:2]}, {len(changed)} changed {changed[:2]}")
    return out + labels_problems(base, got)


def pinned_targets_problems(tg: dict, pins: dict) -> list:
    """Where the rule's targets in the composed stage are not the ones the pins name (the layer is written from
    them, so a test rebuilds it from the pins alone)."""
    want = pins.get("targets") or {}
    out = []
    for kind in ("colliders", "ground"):
        if tg[kind] != want.get(kind):
            more = sorted(set(tg[kind]) - set(want.get(kind) or []))
            fewer = sorted(set(want.get(kind) or []) - set(tg[kind]))
            out.append(f"the composed stage's {kind} are not the pinned ones: {len(more)} more {more[:2]}, "
                       f"{len(fewer)} fewer {fewer[:2]}")
    return out


def cmd_make(a) -> int:
    t0 = time.time()
    inputs = json.loads(Path(a.inputs).read_text())
    pins = json.loads(Path(a.pins).read_text())
    out = Path(os.path.abspath(a.out))
    for rel in (a.city, a.drape, a.labels):
        if not os.path.isfile(os.path.normpath(os.path.join(str(out.parent), rel))):
            raise SystemExit(f"refused: {rel} is not there (from {out.parent})")
    base = base_stage(out.parent, a.city, a.drape)
    tg = targets(base)
    bad = _base_problems(out.parent, a.city, a.drape, tg) + pinned_targets_problems(tg, pins) + \
        pinned_labels_problems(base, os.path.normpath(os.path.join(str(out.parent), a.labels)), pins)
    if bad:
        raise SystemExit(f"refused: {bad}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent.parent / f".{out.name}.part"   # beside the layer's folder: the folder holds the layer alone
    tmp.write_text(layer_text(a.city, a.drape, inputs, tg["colliders"], tg["ground"], pins["targets"]["labels"]))
    os.replace(tmp, out)
    facts = check(out, Path(a.release), pins, tg)
    if facts["problems"]:
        raise SystemExit(f"refused: the stage fails its check: {facts['problems']}")
    record = {"schema": SCHEMA, "rule": RULE, "inputs": inputs,
              "source": {"city": a.city, "drape": a.drape, "labels": a.labels},
              "targets": {"colliders": len(tg["colliders"]), "ground": tg["ground"],
                          "drape_classes": tg["drape_classes"], "empty_meshes": tg["empty_meshes"],
                          "labels": len(pins["targets"]["labels"])},
              "frame": {"note": "the city's world frame, in metres: the frame MapLadder captured the area in"},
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
    stage = Path(os.path.abspath(a.stage))
    tg = targets(base_stage(stage.parent, rec["source"]["city"], rec["source"]["drape"]))
    problems += pinned_targets_problems(tg, pins)
    want = layer_text(rec["source"]["city"], rec["source"]["drape"], rec["inputs"], pins["targets"]["colliders"],
                      pins["targets"]["ground"], pins["targets"]["labels"])
    if stage.read_text() != want:
        problems.append("the layer is not the rule's for its recorded inputs")
    if sha256_file(stage) != rec["stage"]["sha256"]:
        problems.append(f"stage sha256 {sha256_file(stage)[:12]} is not the record's {rec['stage']['sha256'][:12]}")
    facts = check(stage, Path(a.release), pins, tg)
    problems += facts["problems"]
    if facts["composition"] != rec["check"]["composition"]:
        problems.append(f"composes to {facts['composition']['prims']} prims {facts['composition']['digest'][:12]}, "
                        f"the record says {rec['check']['composition']['prims']} prims "
                        f"{rec['check']['composition']['digest'][:12]}")
    print(json.dumps({"ok": not problems, "problems": problems, "digest": facts["composition"]["digest"],
                      "prims": facts["composition"]["prims"], "layers": facts["layers"], "usd": facts["usd"]}),
          flush=True)
    return 0 if not problems else 1


def cmd_pin(a) -> int:
    """What a pins file lists: every file the drape over the city reaches, as named, with its sha256 and bytes; the
    label layer (read, not composed) with its sha256 and bytes; and the rule's targets: in the composed stage, and the
    label layer's class labels."""
    release = Path(os.path.abspath(a.release))
    base = base_stage(release, a.city, a.drape)
    got = reached(base, "", release)
    tg = targets(base)
    labels = label_layer(release / a.labels)
    bad = _base_problems(release, a.city, a.drape, tg) + labels_problems(base, labels)
    if bad:
        raise SystemExit(f"refused: {bad}")
    files = {rel: {"sha256": sha256_file(release / rel), "bytes": (release / rel).stat().st_size}
             for rel in got["layers"] + got["assets"]}
    Path(a.out).write_text(json.dumps({"files": files, "unresolved": got["unresolved"],
                                       "labels": {"file": a.labels, "sha256": sha256_file(release / a.labels),
                                                  "bytes": (release / a.labels).stat().st_size},
                                       "targets": {**{k: tg[k] for k in ("colliders", "ground")}, "labels": labels}},
                                      indent=1, sort_keys=True) + "\n")
    words = {}
    for w in labels.values():
        words[",".join(w)] = words.get(",".join(w), 0) + 1
    print(json.dumps({"files": len(files), "bytes": sum(f["bytes"] for f in files.values()),
                      "unresolved": got["unresolved"], "colliders": len(tg["colliders"]), "ground": tg["ground"],
                      "labels": dict(sorted(words.items()))}), flush=True)
    return 0


def render_digest(stage, skip=()):
    """sha256 over what a camera and the colliders' meshes are made of, every prim as composed: path, type, active,
    visibility and purpose as computed, the local transform and the material bound; (digest, prims). What renders
    nothing (semantic labels, display names, physics schemas) is left out, as are the prims under ``skip``."""
    from pxr import Usd, UsdGeom, UsdShade
    h, n = hashlib.sha256(), 0
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        path = str(p.GetPath())
        if p.IsPseudoRoot() or any(path == s or path.startswith(s + "/") for s in skip):
            continue
        im = UsdGeom.Imageable(p)
        vis = im.ComputeVisibility() if im and p.IsActive() else "-"
        pur = im.ComputePurpose() if im and p.IsActive() else "-"
        xf = UsdGeom.Xformable(p)
        m = xf.GetLocalTransformation() if xf else None
        mat = ",".join(f"{m[i][j]:.9g}" for i in range(4) for j in range(4)) if m is not None else "-"
        bound = UsdShade.MaterialBindingAPI(p).GetDirectBindingRel()
        targets_ = ",".join(str(t) for t in bound.GetTargets()) if bound else "-"
        h.update(f"{path}|{p.GetTypeName()}|{int(p.IsActive())}|{vis}|{pur}|{mat}|{targets_}\n".encode())
        n += 1
    return h.hexdigest(), n


def cmd_compare(a) -> int:
    """The stage against MapLadder's capture stage of the area (the overlay as the capture composed it): what a camera
    sees must be the same, prim by prim; the physics scene of ours is left out."""
    from pxr import Usd
    ours = render_digest(Usd.Stage.Open(a.stage), skip=(PHYSICS_SCENE,))
    capture = render_digest(Usd.Stage.Open(a.capture))
    same = ours == capture
    print(json.dumps({"same": same, "ours": {"digest": ours[0], "prims": ours[1]},
                      "capture": {"digest": capture[0], "prims": capture[1]}}), flush=True)
    return 0 if same else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("make", help="write the area's layer and check it (plain pxr)")
    sp.add_argument("--city", required=True, help="the city stage, relative to the layer's folder")
    sp.add_argument("--drape", required=True, help="MapLadder's drape of the area, relative to the layer's folder")
    sp.add_argument("--labels", required=True, help="MapLadder's label layer of the area, relative to the layer's "
                                                    "folder (read, not composed)")
    sp.add_argument("--out", required=True, help="the layer to write (stage.usd)")
    sp.add_argument("--record", required=True, help="the record to write (JSON)")
    sp.add_argument("--inputs", required=True, help=f"the layer's inputs (JSON: {', '.join(LAYER_INPUTS)})")
    sp.add_argument("--release", required=True, help="the store's release folder that holds the two links")
    sp.add_argument("--pins", required=True, help="the area's pins")
    sp = sub.add_parser("verify", help="check a made stage against its record (plain pxr)")
    sp.add_argument("--stage", required=True)
    sp.add_argument("--record", required=True)
    sp.add_argument("--release", required=True)
    sp.add_argument("--pins", required=True)
    sp = sub.add_parser("pin", help="list every file the drape over the city reaches, with its sha256 (plain pxr)")
    sp.add_argument("--city", required=True, help="the city stage, relative to the release folder")
    sp.add_argument("--drape", required=True, help="the drape, relative to the release folder")
    sp.add_argument("--labels", required=True, help="the label layer, relative to the release folder")
    sp.add_argument("--release", required=True)
    sp.add_argument("--out", required=True)
    sp = sub.add_parser("compare", help="what a camera sees, against MapLadder's capture stage (plain pxr)")
    sp.add_argument("--stage", required=True)
    sp.add_argument("--capture", required=True, help="MapLadder's capture stage of the area (its overlay)")
    a = ap.parse_args(argv)
    return {"make": cmd_make, "verify": cmd_verify, "pin": cmd_pin, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
