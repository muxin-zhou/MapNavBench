"""A stage's collision geometry inside one floor's box, as PhysX would use it: the dataset-prep step (needs ``pxr``).

    python -m mapnav_eval.stage_truth.extract --stage S.usda --region XMIN XMAX YMIN YMAX --band ZMIN ZMAX --out G.npz

``pxr`` comes from the ``stage`` extra of map2world-eval (usd-core, in the lock), or from any Python with USD's library
(a declared environment such as Isaac Sim's); the product records the pxr version either way. Nothing here starts a
simulator, and nothing reads a corpus's own truth.

Which prims (one rule for every stage):

- **in**: every composed, active, loaded prim, instance proxies included (an instanceable reference's colliders are
  real colliders), that has ``UsdPhysics.CollisionAPI`` with ``physics:collisionEnabled`` true and is a shape PhysX
  cooks: Mesh, Cube, Sphere, Cylinder, Capsule, Cone, Plane. Visibility and purpose do not matter: PhysX collides with an
  invisible or ``guide`` collider (the usual form of a collision proxy), so both are counted in and recorded.
- **the obstacle census** (``CENSUS``, owner 2026-11-09; one definition with the BIM stage check, ``census``): an
  element is the nearest prim at or above a shape that holds a class label (``census.element_of``: every token it
  holds, and an IFC element's ``ifc:class`` with its ``ifc:category``); an element in a declared obstacle class
  (windows, furniture, MEP, workers, by class or by category; never a class ``census.NOT_PHYSICAL`` names) is *covered* when at least one shape inside it holds an enabled collider, and
  then it collides through its colliders alone (its shapes without one are counted ``no_collision_api``); an element
  not covered goes in whole, every shape of it (those with no collider and those whose collider is disabled), marked
  ``census`` with its class in the owners and counted per class in the provenance: the corpus gives those classes no
  collider, so truth and physics disagree for them until its fix ships (recorded, ``CENSUS_NOTE``).
- **operable elements** (``operable``, fw-27 (1)): a door element (``operable.operable_of``, asked before the census)
  whose colliders lie in the box collides like any collider, its triangles kept, each owner marked with its door
  (``door``: the element's path); the product lists it (``doors``: footprint, centre, level, ``geometry``) and the truth
  leaves it out (``GeometryProduct.truth_triangles``): every door can be opened. A door element with no enabled
  collider is no obstacle in physics either: it is counted (``doors_without_collider``) and not listed.
- **out**, each counted with examples: a shape with no CollisionAPI outside the census (``no_collision_api``: a
  render-only mesh, the corpus truth's defect 3), a collider with collision disabled (``collision_disabled``), CollisionAPI on a prim that is
  no shape (``not_a_shape``), a curve or point set (``not_a_physx_shape``: PhysX cooks none), a collider wholly outside
  the box (``outside_box``), and one with no area (``degenerate``). An inactive prim is not composed at all.
- **refused**: a stage not in metres or not z-up; a stage one of whose composed layers (a sublayer, reference or
  payload) does not resolve (other unresolved assets, such as Kit's built-in MDLs, are recorded); a collider under a
  PointInstancer or inside one of its prototypes (PhysX's instancer bodies are not read here yet); a collider whose
  transform or shape is time-sampled (one static scene, no time picked); a mesh approximation this module does not
  know; a Plane not facing straight up. A sphere, or a cylinder's, capsule's or cone's radius, scaled unevenly takes
  its largest scale (a superset of the scaled shape), counted with examples.

A mesh's ``physxCollision``/``physics:approximation`` decides its solid: ``none``, ``meshSimplification``, ``sdf`` and
``sphereFill`` keep its triangles; ``convexDecomposition`` keeps its triangles too (PhysX fills the pieces' insides,
which no body enters from outside); ``convexHull`` takes the hull of its points (PhysX keeps at most 64 hull vertices,
so its hull may be slightly smaller); ``boundingCube`` and ``boundingSphere`` take the box or sphere around its points
in its own frame. On a dynamic rigid body (enabled, not kinematic) a triangle mesh (``none``, ``meshSimplification``) is
taken as its convex hull, since PhysX simulates no triangle mesh there; a collider on a dynamic body is otherwise
taken where it is authored. Round shapes keep their shape under scale (the length along the axis takes the axis's
scale). Faces are fanned from their first vertex. A triangle is kept whole when it touches the box; the
raster clips it.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, Optional, Sequence

import numpy as np

from . import geometry as G

EXAMPLES = 20                   # example paths kept per exclusion reason
SHAPES = ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Plane")
NOT_PHYSX = ("BasisCurves", "NurbsCurves", "HermiteCurves", "Points", "NurbsPatch", "TetMesh")
MESH_AS_TRIANGLES = ("none", "meshSimplification", "sdf", "sphereFill", "convexDecomposition")
STAGE_REFUSED = "STAGE_TRUTH_REFUSED"
LAYER_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")    # an unresolved one of these refuses the stage
# The obstacle census (owner, relayed 2026-11-09): one definition shared with the BIM stage check, ``census`` (its
# classes ``CENSUS`` and ``CATEGORIES``, the classes that are no physical thing ``NOT_PHYSICAL``, ``element_of``,
# ``group_of``). An element that holds a collider of its own collides through it and adds nothing.
from .census import CATEGORIES, CENSUS, NOT_PHYSICAL, element_of, group_of  # noqa: E402,F401
from .operable import OPERABLE, OPERABLE_CATEGORIES, operable_of  # noqa: E402
CENSUS_NOTE = ("truth and physics disagree for the census classes until the corpus ships colliders for them: the "
               "truth counts such an element as solid where PhysX lets a body through it")


class ExtractError(RuntimeError):
    def __init__(self, msg: str):
        super().__init__(f"{STAGE_REFUSED}: {msg}")
        self.code = STAGE_REFUSED


def extractor_sha256() -> str:
    """sha256 over this module, the census, the operable rule and the product module: the code that decides what a
    product holds."""
    from . import census as C, operable as O
    h = hashlib.sha256()
    for mod in (Path(__file__), Path(C.__file__), Path(O.__file__), Path(G.__file__)):
        h.update(mod.name.encode() + b"\n" + mod.read_bytes())
    return h.hexdigest()


def _matrix(prim) -> np.ndarray:
    from pxr import Usd, UsdGeom
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float)


def _attr(prim, name, default):
    a = prim.GetAttribute(name)
    v = a.Get() if a and a.HasAuthoredValue() else None
    if v is None and a:
        v = a.Get()
    return default if v is None else v


def _placement(m: np.ndarray):
    """A row-vector matrix as (scales of its local axes, the rotation and translation alone)."""
    s = np.linalg.norm(m[:3, :3], axis=1)
    rt = np.eye(4)
    rt[:3, :3] = m[:3, :3] / s[:, None]
    rt[3, :3] = m[3, :3]
    return s, rt


UNEVEN = []                     # (path, what, scales) of round shapes scaled unevenly, filled by ``_uniform``


def _uniform(values, prim, what) -> float:
    """The scale a round shape takes: its scales' largest. PhysX keeps a sphere, a capsule's or a cylinder's radius
    round under an uneven scale; taking the largest scale (as PhysX's USD parser is understood to do; not checked
    against its source here) holds the shape whichever it takes. Each uneven one is recorded."""
    values = [abs(float(v)) for v in values]
    if max(values) - min(values) > 1e-6 * max(values):
        UNEVEN.append((str(prim.GetPath()), what, [round(v, 6) for v in values]))
    return max(values)


def shape_triangles(prim, region, band, dynamic: bool = False) -> (np.ndarray, str):
    """A collider prim's triangles in world metres and the approximation that made them. A round shape keeps its
    shape under its scale (a sphere and the radius of a cylinder, capsule or cone must be scaled evenly, else refused;
    the length along the axis takes the axis's scale), as PhysX's shapes stay round; an uneven scale takes its largest
    value, recorded (``UNEVEN``). On a dynamic rigid body
    (``dynamic``) a triangle mesh is taken as its convex hull: PhysX simulates no triangle mesh on a dynamic body."""
    from pxr import UsdPhysics
    t = prim.GetTypeName()
    m = _matrix(prim)
    if t == "Mesh":
        pts = _attr(prim, "points", None)
        counts = _attr(prim, "faceVertexCounts", None)
        idx = _attr(prim, "faceVertexIndices", None)
        if pts is None or counts is None or idx is None or len(pts) == 0:
            return np.zeros((0, 3, 3)), "none"
        pts = np.array(pts, dtype=float)
        approx = "none"
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            approx = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none")
        if dynamic and approx in ("none", "meshSimplification"):
            used = np.unique(np.array(idx, dtype=np.int64))
            used = used[(used >= 0) & (used < len(pts))]
            return G.convex_hull_triangles(G.transform(pts[used], m)), f"convexHull ({approx} on a dynamic body)"
        if approx in MESH_AS_TRIANGLES:
            local = G.polygon_mesh_triangles(pts, list(counts), list(idx))
            return G.transform(local.reshape(-1, 3), m).reshape(-1, 3, 3), approx
        if approx == "convexHull":
            used = np.unique(np.array(idx, dtype=np.int64))
            used = used[(used >= 0) & (used < len(pts))]
            return G.convex_hull_triangles(G.transform(pts[used], m)), approx
        if approx == "boundingCube":
            return G.box_triangles(pts.min(axis=0), pts.max(axis=0), m), approx
        if approx == "boundingSphere":
            s, rt = _placement(m)
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            c = (lo + hi) / 2
            r = float(np.linalg.norm(hi - lo) / 2) * _uniform(s, prim, "bounding sphere")
            at = np.eye(4)
            at[3, :3] = G.transform(c[None], m)[0]
            return G.sphere_triangles(r, at), approx
        raise ExtractError(f"{prim.GetPath()}: mesh approximation {approx!r} is not known here")
    if t == "Cube":
        h = float(_attr(prim, "size", 2.0)) / 2
        return G.box_triangles((-h, -h, -h), (h, h, h), m), "box"
    s, rt = _placement(m)
    if t == "Sphere":
        return G.sphere_triangles(float(_attr(prim, "radius", 1.0)) * _uniform(s, prim, "sphere"), rt), "sphere"
    if t in ("Cylinder", "Capsule", "Cone"):
        r, h, axis = float(_attr(prim, "radius", 1.0)), float(_attr(prim, "height", 2.0)), str(_attr(prim, "axis", "Z"))
        k = "XYZ".index(axis) if axis in "XYZ" else None
        if k is None:
            raise ExtractError(f"{prim.GetPath()}: axis {axis!r} is not X, Y or Z")
        radial = _uniform([s[q] for q in range(3) if q != k], prim, f"{t.lower()}'s radius")
        fn = {"Cylinder": G.cylinder_triangles, "Capsule": G.capsule_triangles, "Cone": G.cone_triangles}[t]
        return fn(r * radial, h * float(s[k]), axis, rt), t.lower()
    if t == "Plane":
        axis = str(_attr(prim, "axis", "Z"))
        normal = np.array({"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[axis], float) @ m[:3, :3]
        normal /= np.linalg.norm(normal)
        if normal[2] < 1 - 1e-9:
            raise ExtractError(f"{prim.GetPath()}: a collision Plane must face straight up (PhysX's plane is a "
                               f"half-space; this one's normal is {normal.round(6).tolist()})")
        z = float(m[3, 2])
        x0, x1, y0, y1 = region
        q = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        return np.stack([q[[0, 1, 2]], q[[0, 2, 3]]]), "plane (unbounded: the box's extent)"
    raise ExtractError(f"{prim.GetPath()}: {t} is not a shape this module reads")


SHAPE_ATTRS = ("points", "faceVertexCounts", "faceVertexIndices", "size", "radius", "height", "axis")


def time_varying(prim) -> Optional[str]:
    """What of a collider moves over time (its own or an ancestor's transform, its shape's attributes), or None:
    the truth reads one static scene and refuses to pick a time for it."""
    from pxr import UsdGeom
    for name in SHAPE_ATTRS:
        a = prim.GetAttribute(name)
        if a and a.GetNumTimeSamples() > 1:
            return f"its {name}"
    p = prim
    while p and not p.IsPseudoRoot():
        x = UsdGeom.Xformable(p)
        if x and x.TransformMightBeTimeVarying():
            return f"the transform of {p.GetPath()}"
        p = p.GetParent()
    return None


def on_dynamic_body(prim) -> bool:
    """True when the prim moves with a dynamic rigid body (the nearest RigidBodyAPI at or above it, enabled and not
    kinematic)."""
    from pxr import UsdPhysics
    p = prim
    while p and not p.IsPseudoRoot():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = UsdPhysics.RigidBodyAPI(p)
            enabled = rb.GetRigidBodyEnabledAttr().Get()
            kinematic = rb.GetKinematicEnabledAttr().Get()
            return bool(enabled is None or enabled) and not bool(kinematic)
        p = p.GetParent()
    return False


def class_label(prim, cache: dict):
    """The element a prim belongs to and its class labels (``census.element_of``, without the category)."""
    element, labels, _ = element_of(prim, cache)
    return element, labels


def census_group(labels: Sequence[str], census: Dict[str, Sequence[str]], category: Optional[str] = None
                 ) -> Optional[str]:
    """The obstacle class of an element (``census.group_of``)."""
    return group_of(labels, category, census)


def extract(stage_path, region: Sequence[float], band: Sequence[float], *, identity: bool = True,
            census: Optional[Dict[str, Sequence[str]]] = None) -> G.GeometryProduct:
    """The geometry product of ``stage_path`` inside ``region`` (xmin, xmax, ymin, ymax) and ``band`` (zmin, zmax):
    its physics colliders and the elements of the obstacle census (``census``, default ``CENSUS``; ``{}`` for
    physics alone) that have none (module docstring)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    census = CENSUS if census is None else census
    UNEVEN.clear()
    stage_path = Path(stage_path)
    stage = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadAll)
    if stage is None:
        raise ExtractError(f"{stage_path}: USD could not open it")
    mpu, up = UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)
    if abs(mpu - 1.0) > 1e-9 or up != UsdGeom.Tokens.z:
        raise ExtractError(f"{stage_path}: metersPerUnit {mpu} and upAxis {up}; the truth reads metres, z up")
    from pxr import UsdUtils
    _layers, _assets, unresolved = UsdUtils.ComputeAllDependencies(str(stage_path))
    missing_layers = sorted(str(u) for u in unresolved if Path(str(u)).suffix.lower() in LAYER_SUFFIXES)
    if missing_layers:
        raise ExtractError(f"{stage_path}: {len(missing_layers)} layer(s) it composes do not resolve "
                           f"({missing_layers[:3]}); its geometry would be incomplete")
    other_unresolved = sorted(str(u) for u in unresolved)
    instancers, prototypes = [], []
    for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if p.IsA(UsdGeom.PointInstancer):
            instancers.append(str(p.GetPath()))
            prototypes += [str(t) for t in UsdGeom.PointInstancer(p).GetPrototypesRel().GetTargets()]
    x0, x1, y0, y1 = (float(v) for v in region)
    z0, z1 = (float(v) for v in band)
    out = Counter()
    examples = defaultdict(list)
    counts = Counter()
    tris, owner, owners = [], [], []
    labels: dict = {}
    covered = set()                                  # census elements that hold an enabled collider of their own
    door_ids: dict = {}                              # door element path -> its IFC GlobalId (or None)
    doors_no_collider = set()                        # door elements with a shape and no enabled collider
    candidates = defaultdict(list)                   # census element -> its shapes without a collider

    def drop(reason, prim):
        out[reason] += 1
        if len(examples[reason]) < EXAMPLES:
            examples[reason].append(str(prim.GetPath()))

    def take(prim, t, why, group=None, door=None):
        t3, approx = shape_triangles(prim, (x0, x1, y0, y1), (z0, z1), dynamic=on_dynamic_body(prim))
        if not len(t3):
            drop("degenerate", prim)
            return False
        lo, hi = t3.min(axis=1), t3.max(axis=1)
        near = ((hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1) & (hi[:, 2] >= z0)
                & (lo[:, 2] <= z1))
        if not near.any():
            drop("outside_box" if why == "collider" else "census_outside_box", prim)
            return False
        img = UsdGeom.Imageable(prim)
        visible = img.ComputeVisibility() != UsdGeom.Tokens.invisible
        purpose = str(img.ComputePurpose())
        if why == "collider":
            counts["invisible_in"] += int(not visible)
            counts["guide_in"] += int(purpose == "guide")
            counts["instance_proxies_in"] += int(prim.IsInstanceProxy())
            counts[f"approximation:{approx}"] += 1
        rec = {"path": str(prim.GetPath()), "type": t, "approximation": approx, "triangles": int(near.sum()),
               "visible": bool(visible), "purpose": purpose, "instance_proxy": bool(prim.IsInstanceProxy())}
        if why == "census":
            rec["census"] = group
        if door is not None:
            rec["door"] = door
        owner.extend([len(owners)] * int(near.sum()))
        owners.append(rec)
        tris.append(t3[near])
        return True
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded & ~Usd.PrimIsAbstract)
    for prim in Usd.PrimRange.Stage(stage, pred):
        t = prim.GetTypeName()
        if t == "PhysicsCollisionGroup":
            counts["collision_groups"] += 1
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            counts["filtered_pairs"] += 1
        is_gprim = prim.IsA(UsdGeom.Gprim)
        has = prim.HasAPI(UsdPhysics.CollisionAPI)
        element, label, category = element_of(prim, labels) if (is_gprim or has) else (None, (), None)
        door = element if element and operable_of(label, category) is not None else None
        group = group_of(label, category, census) if element and door is None else None
        if not has:
            if is_gprim:
                if door is not None and t in SHAPES:
                    doors_no_collider.add(door)
                    drop("no_collision_api", prim)
                elif group is not None and t in SHAPES:
                    candidates[(group, element)].append(prim)
                else:
                    drop("no_collision_api", prim)
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            drop("collision_disabled", prim)
            if group is not None and t in SHAPES:
                candidates[(group, element)].append(prim)
            continue
        if t in NOT_PHYSX:
            drop("not_a_physx_shape", prim)
            continue
        if not is_gprim or t not in SHAPES:
            if is_gprim:
                raise ExtractError(f"{prim.GetPath()}: a collider of type {t} is not read here")
            drop("not_a_shape", prim)
            continue
        path = str(prim.GetPath())
        hit = [q for q in instancers + prototypes if path == q or path.startswith(q + "/")]
        if hit:
            raise ExtractError(f"{path}: a collider under a PointInstancer or in one of its prototypes ({hit[0]}) is "
                               "not read here (its instances would be missed or misplaced)")
        moving = time_varying(prim)
        if moving:
            raise ExtractError(f"{path}: {moving} is time-sampled; the truth reads one static scene and picks no time")
        if group is not None:
            covered.add((group, element))
        if door is not None:
            if take(prim, t, "collider", door=door):
                gid = st_prim_global_id(stage, door)
                door_ids[door] = gid
            continue
        take(prim, t, "collider")
    colliders_in = len(owners)
    added_elements, added_prims, outside = Counter(), Counter(), Counter()
    for (group, element), prims in sorted(candidates.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if (group, element) in covered:
            for p in prims:
                drop("no_collision_api", p)               # its element collides through its own collider
            continue
        n = sum(take(p, p.GetTypeName(), "census", group) for p in prims)
        if n:
            added_elements[group] += 1
            added_prims[group] += n
        else:
            outside[group] += 1
    covered_n = Counter(g for g, _ in covered)
    arr = (np.concatenate(tris) if tris else np.zeros((0, 3, 3))).astype(np.float32)
    own = np.asarray(owner, dtype=np.int32)
    doors = G.door_records(arr, own, owners, G.group_doors(owners, door_ids))   # one physical door, one door
    import pxr
    prov = {"source": "usd_stage", "region_xy": [x0, x1, y0, y1], "band_z": [z0, z1],
            "stage": _identity(stage_path) if identity else {"root_layer": stage_path.name, "stage_sha256": None},
            "pxr_version": ".".join(str(v) for v in Usd.GetVersion()), "pxr_module": getattr(pxr, "__version__", None),
            "extractor": {"module": "mapnav_eval.stage_truth.extract", "sha256": extractor_sha256()},
            "rule": "UsdPhysics.CollisionAPI with physics:collisionEnabled true on an active Mesh, Cube, Sphere, "
                    "Cylinder, Capsule, Cone or Plane, instance proxies included, visibility and purpose ignored "
                    "(a guide-purpose collision proxy collides); plus the obstacle census's elements without one",
            "census": {"classes": {k: list(v) for k, v in census.items()},
                       "categories": {k: list(v) for k, v in CATEGORIES.items() if k in census},
                       "not_physical": sorted(NOT_PHYSICAL),
                       "label_source": "semantics:labels:class (UsdSemantics LabelsAPI), semantic:*:params "
                                       "semanticType 'class' or ifc:class (with its ifc:category), on the shape or "
                                       "the nearest prim above it (stage_truth.census)",
                       "elements_added": dict(sorted(added_elements.items())),
                       "shapes_added": dict(sorted(added_prims.items())),
                       "elements_with_own_collider": dict(sorted(covered_n.items())),
                       "elements_outside_box": dict(sorted(outside.items())),
                       "disagrees_with_physics": bool(added_elements),
                       "note": CENSUS_NOTE},
            "unresolved_non_layer_assets": other_unresolved[:EXAMPLES], "unresolved_non_layer_count": len(other_unresolved),
            "uneven_round_shapes": len(UNEVEN), "uneven_round_examples": [list(u) for u in UNEVEN[:EXAMPLES]],
            "colliders_in": colliders_in, "census_shapes_in": len(owners) - colliders_in,
            "operable": {"classes": {k: list(v) for k, v in OPERABLE.items()},
                         "categories": {k: list(v) for k, v in OPERABLE_CATEGORIES.items()},
                         "doors": len(doors), "door_elements": sum(len(d["elements"]) for d in doors),
                         "door_colliders": sum(len(d["owners"]) for d in doors),
                         "doors_without_collider": len(doors_no_collider - set(door_ids)),
                         "grouping": "door elements sharing an IFC GlobalId are one door (stage_truth.geometry."
                                     "group_doors)",
                         "rule": "a door element's colliders stay in the triangles (the stage holds it, closed); the "
                                 "truth leaves them out: every door can be opened (fw-27 (1), stage_truth.operable)"},
            "excluded": dict(sorted(out.items())),
            "excluded_examples": {k: v for k, v in sorted(examples.items())}, "counts": dict(sorted(counts.items())),
            "round_sides": G.ROUND_SIDES, "time": "default"}
    return G.GeometryProduct(arr, own, owners, prov, doors=doors)


def st_prim_global_id(stage, path: str):
    """An element's ``ifc:globalId`` (None when it has none)."""
    a = stage.GetPrimAtPath(path).GetAttribute("ifc:globalId")
    return str(a.Get()) if a and a.HasAuthoredValue() and a.Get() else None


def _identity(stage_path: Path) -> dict:
    from ..provenance import stage_identity
    ident = stage_identity(stage_path)
    return {"root_layer": stage_path.name, "stage_sha256": ident["stage_sha256"], "files": ident["files"],
            "root_layer_sha256": ident["root_layer_sha256"], "unresolved_assets": ident["unresolved_assets"],
            "method": ident["method"]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mapnav_eval.stage_truth.extract", description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--region", type=float, nargs=4, required=True, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    ap.add_argument("--band", type=float, nargs=2, required=True, metavar=("ZMIN", "ZMAX"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-identity", action="store_true", help="skip the stage identity (tests only)")
    ap.add_argument("--physics-only", action="store_true",
                    help="no obstacle census: the physics colliders alone (a diagnostic; the default is the census)")
    args = ap.parse_args(argv)
    try:
        product = extract(args.stage, args.region, args.band, identity=not args.no_identity,
                          census={} if args.physics_only else None)
    except ExtractError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    product.save(args.out)
    prov = product.provenance
    print(json.dumps({**product.identity(), "colliders_in": prov["colliders_in"], "excluded": prov["excluded"],
                      "doors": prov["operable"]["doors"],
                      "census_elements_added": prov["census"]["elements_added"]}, sort_keys=True))
    return 0


if __name__ == "__main__":                    # pragma: no cover
    raise SystemExit(main())
